//! Native staged Candle execution for the shared LTX-2.3 window schedule.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use candle_gen::candle_core::safetensors;
use gen_core::ltx_continuity::LtxCarryStage;
use gen_core::video_windows::{
    VideoWindowConditioningObservation, VideoWindowEvaluationPhase, VideoWindowRequest,
    VideoWindowRun, VideoWindowSink,
};
use gen_core_ltx::ltx_continuity::LtxCarryWeightSeal;
use gen_core_ltx::ltx_windows::{
    run_windows, LtxWindow, LtxWindowBackend, LtxWindowDecoded, LtxWindowLatents, LtxWindowPlan,
    LtxWindowScene, LtxWindowStep,
};
use sha2::{Digest, Sha256};

use crate::drivers::CandleVideoTokenMask;
use crate::memory_strategy::carry::{self, CarryDemand, PhaseGeometry};
use crate::memory_strategy_2_5::TransformerExecution;

use super::*;

const SPILL_DIRECTORY: &str = "ltx-candle-conditioning-v1";
const ATTEMPT_PREFIX: &str = "attempt-";
const ATTEMPT_RANDOM_BYTES: usize = 12;
const AUDIO_VALUES: usize =
    config::AUDIO_LATENT_CHANNELS as usize * config::AUDIO_MEL_BINS as usize;

pub(super) fn with_window_execution<T>(work: impl FnOnce() -> T) -> T {
    // Window checkpoint identity assumes exact forwards and lives independently of an
    // enclosing ordinary generation whose callback may have started this job.
    let disabled =
        candle_gen::step_cache::is_active().then_some(gen_core::StepCacheConfig::default());
    candle_gen::execution::outside_attempt(|| {
        candle_gen::step_cache::with_step_cache(disabled, work).0
    })
}

struct Denoiser {
    dit: AvDiT,
    upsampler: LatentUpsampler,
    stats: LtxVideoVae,
}

struct NativeWindows<'a> {
    provider: &'a LtxGenerator,
    request: &'a GenerationRequest,
    plan: &'a LtxWindowPlan,
    pipe: Pipeline,
    execution: TransformerExecution,
    seal: Arc<LtxCarryWeightSeal>,
    device_binding: String,
    conditioning_count: usize,
    handoff_step: usize,
    spill_bytes: u64,
    workspace: Option<tempfile::TempDir>,
    conditioning_ready: bool,
    denoiser: Option<Denoiser>,
    progress: &'a mut dyn FnMut(Progress),
    clean_motion: (usize, usize),
    scene_applied: bool,
    conditioning: Option<VideoWindowConditioningObservation>,
}

fn device_binding(device: &Device) -> gen_core::Result<String> {
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        use candle_gen::candle_core::cuda_backend::{
            gemm_reduced_precision_bf16, gemm_reduced_precision_f16, gemm_reduced_precision_f32,
        };

        let cuda = device.as_cuda_device().map_err(CandleError::from)?;
        let stream = cuda.cuda_stream();
        let context = stream.context();
        let uuid = context
            .uuid()
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        let (major, minor) = context
            .compute_capability()
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        return Ok(format!(
            "cuda:{uuid:?}:sm_{major}{minor}:reduced_gemm={:?}",
            [
                gemm_reduced_precision_f32(),
                gemm_reduced_precision_f16(),
                gemm_reduced_precision_bf16(),
            ],
        ));
    }
    Ok(format!(
        "{:?}:{}",
        device.location(),
        std::env::consts::ARCH
    ))
}

fn checkpoint_identity(
    weights: [u8; 32],
    device: &str,
    execution: TransformerExecution,
    memory: Option<gen_core::GenerationMemory>,
) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-ltx23-candle-continuous-windows-v2");
    hash.update(weights);
    hash.update(format!(
        "{device}|{DIT_DTYPE:?}|{VAE_DTYPE:?}|{execution:?}|{memory:?}"
    ));
    hash.finalize().into()
}

fn job_spill(workspace: &Path) -> gen_core::Result<tempfile::TempDir> {
    let root = workspace.join(SPILL_DIRECTORY);
    match fs::symlink_metadata(&root) {
        Ok(metadata) if !metadata.is_dir() => {
            return Err(gen_core::Error::Msg(
                "LTX window conditioning storage must be a directory".into(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::create_dir(&root)?,
        Err(error) => return Err(error.into()),
    }
    // The scheduler holds the writer lock here. Reclaim only this provider's abandoned runs.
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let name = entry.file_name();
        if name
            .to_str()
            .and_then(|name| name.strip_prefix(ATTEMPT_PREFIX))
            .is_some_and(|suffix| {
                suffix.len() == ATTEMPT_RANDOM_BYTES
                    && suffix.bytes().all(|byte| byte.is_ascii_alphanumeric())
            })
            && entry.file_type()?.is_dir()
        {
            fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(tempfile::Builder::new()
        .prefix(ATTEMPT_PREFIX)
        .rand_bytes(ATTEMPT_RANDOM_BYTES)
        .tempdir_in(root)?)
}

fn store_encoded(
    map: &mut HashMap<String, Tensor>,
    kind: &str,
    entries: impl Iterator<Item = (Tensor, f32, f32)>,
) -> CResult<()> {
    for (index, (latent, position, strength)) in entries.enumerate() {
        map.insert(format!("{kind}-{index}"), latent);
        map.insert(
            format!("{kind}-{index}-placement"),
            Tensor::from_slice(&[position, strength], 2, &Device::Cpu)?,
        );
    }
    Ok(())
}

fn encoded(map: &mut HashMap<String, Tensor>, kind: &str) -> CResult<Vec<(Tensor, f32, f32)>> {
    let mut output = Vec::new();
    for index in 0.. {
        let key = format!("{kind}-{index}");
        let Some(latent) = map.remove(&key) else {
            break;
        };
        let placement = map
            .remove(&format!("{key}-placement"))
            .ok_or_else(|| CandleError::Msg("LTX window conditioning placement is missing".into()))?
            .to_vec1::<f32>()?;
        let &[position, strength] = placement.as_slice() else {
            return Err(CandleError::Msg(
                "LTX window conditioning placement is invalid".into(),
            ));
        };
        output.push((latent, position, strength));
    }
    Ok(output)
}

fn video_on_device(
    values: &[f32],
    rows: usize,
    plane: [usize; 3],
    device: &Device,
) -> CResult<Tensor> {
    let [channels, height, width] = plane;
    Ok(
        Tensor::from_slice(values, (rows, channels, height, width), device)?
            .transpose(0, 1)?
            .unsqueeze(0)?
            .contiguous()?,
    )
}

fn audio_on_device(values: &[f32], rows: usize, device: &Device) -> CResult<Tensor> {
    let tokens = Tensor::from_slice(values, (1, rows, AUDIO_VALUES), device)?;
    Ok(pipeline::unflatten_audio_latent(&tokens, rows)?)
}

fn video_to_host(video: &Tensor) -> CResult<Vec<f32>> {
    Ok(video
        .squeeze(0)?
        .transpose(0, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn audio_to_host(audio: &Tensor) -> CResult<Vec<f32>> {
    Ok(pipeline::flatten_audio_latent(audio)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn pin_prefix(base: &Tensor, dim: usize, clean: Option<&Tensor>) -> CResult<Tensor> {
    let Some(clean) = clean else {
        return Ok(base.clone());
    };
    Ok(continuity::replace_rows(
        base,
        dim,
        std::iter::once(Ok((0..clean.dim(dim)?, clean.clone()))),
    )?)
}

#[cfg(feature = "model-inference-proof")]
fn check_bits(expected: &[f32], actual: &[f32], label: &str) -> CResult<()> {
    if expected.len() != actual.len()
        || expected
            .iter()
            .zip(actual)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(CandleError::Msg(format!(
            "ltx window: {label} changed before native evaluation"
        )));
    }
    Ok(())
}

fn window_demand(
    provider: &LtxGenerator,
    pipe: &Pipeline,
    request: &GenerationRequest,
    plan: &LtxWindowPlan,
    execution: TransformerExecution,
) -> gen_core::Result<CarryDemand> {
    let allowance = plan.memory_allowance()?;
    // Phase asset inventory is shared across physical windows. For the native workspace,
    // price the largest physical grid with all authored media present simultaneously.
    let window = plan
        .windows()
        .iter()
        .max_by_key(|window| (window.frames, window.audio_latents.len()))
        .expect("nonempty window plan");
    carry::price_phases(
        pipe,
        request,
        PhaseGeometry {
            geometry: plan.geometry(window),
            // Upper bound the raw causal decode by the whole audio latent duration.
            audio_samples: plan
                .audio_enabled()
                .then_some(window.audio_latents.len() as u64 * (48_000 / 25)),
            extra_host_bytes: allowance.host_bytes,
            extra_device_bytes: allowance.device_bytes,
            host_output_in_extra: true,
        },
        execution,
        true,
        pipe.selected_decode_cap(request)?,
        &provider.adapters,
    )
}

impl NativeWindows<'_> {
    fn spill_path(&self, label: &str, window: usize) -> PathBuf {
        self.workspace
            .as_ref()
            .expect("locked window workspace")
            .path()
            .join(format!("{label}-{window}.safetensors"))
    }

    fn store_spill(
        &self,
        path: &Path,
        tensors: &HashMap<String, Tensor>,
        used: &mut u64,
    ) -> CResult<()> {
        safetensors::save(tensors, path)?;
        *used = used
            .checked_add(
                fs::metadata(path)
                    .map_err(candle_gen::candle_core::Error::from)?
                    .len(),
            )
            .ok_or_else(|| CandleError::Msg("ltx: conditioning spill size overflow".into()))?;
        if *used > self.spill_bytes {
            return Err(CandleError::Msg(
                "ltx: conditioning spill exceeded its admitted byte limit".into(),
            ));
        }
        Ok(())
    }

    fn release_warm_components(&self) -> CResult<()> {
        candle_gen::residency::check_cancel(&self.request.cancel)?;
        if candle_gen::lock_recover(&self.provider.components)
            .take()
            .is_some()
        {
            self.pipe.sync_device()?;
        }
        Ok(())
    }

    fn prepare_conditioning(&mut self) -> CResult<()> {
        self.release_warm_components()?;
        let windows = &self.plan.windows()[..self.conditioning_count];
        let mut used = 0u64;
        {
            let (te, tokenizer, _) = self.pipe.load_phase1_text_encoder()?;
            // Reuse exact matching prompts while keeping only the current context in memory.
            let mut prompts = HashMap::new();
            for window in windows {
                candle_gen::residency::check_cancel(&self.request.cancel)?;
                if let Some(&existing) = prompts.get(&window.prompt) {
                    let source = self.spill_path("text", existing);
                    let destination = self.spill_path("text", window.index);
                    // Both names are private to this unique spill directory.
                    if fs::hard_link(&source, &destination).is_err() {
                        let bytes = fs::copy(&source, &destination)
                            .map_err(candle_gen::candle_core::Error::from)?;
                        used = used.saturating_add(bytes);
                        if used > self.spill_bytes {
                            return Err(CandleError::Msg(
                                "ltx: prompt spill exceeded its admitted byte limit".into(),
                            ));
                        }
                    }
                    continue;
                }
                let (ids, mask) = self.pipe.tokenize(&tokenizer, &window.prompt)?;
                let (video, audio) =
                    gen_core::with_prompt_encoding(self.progress, || te.encode_both(&ids, &mask))?;
                self.store_spill(
                    &self.spill_path("text", window.index),
                    &HashMap::from([("video".to_owned(), video), ("audio".to_owned(), audio)]),
                    &mut used,
                )?;
                prompts.insert(&window.prompt, window.index);
            }
        }
        self.pipe.sync_device()?;
        STAGED_TEXT_ENCODER_DROPS.fetch_add(1, Ordering::Relaxed);

        if needs_ltx_vae_encoder(self.request) {
            let vae = self.pipe.load_phase1_vae_encoder()?;
            for window in windows {
                candle_gen::residency::check_cancel(&self.request.cancel)?;
                let local = self.plan.conditioning_for(self.request, window)?;
                if !needs_ltx_vae_encoder(&local) {
                    continue;
                }
                let g = self.plan.geometry(window);
                let t = window.video_latents.len();
                let mut map = HashMap::new();
                for (label, width, height) in [
                    ("stage1", g.width / 2, g.height / 2),
                    ("stage2", g.width, g.height),
                ] {
                    let keys = self.pipe.build_keyframes(&local, &vae, t, width, height)?;
                    store_encoded(
                        &mut map,
                        label,
                        keys.into_iter()
                            .map(|entry| (entry.latent, entry.frame_idx as f32, entry.strength)),
                    )?;
                }
                let clips = self
                    .pipe
                    .build_clips(&local, &vae, t, g.width / 2, g.height / 2)?;
                store_encoded(
                    &mut map,
                    "clip",
                    clips
                        .into_iter()
                        .map(|entry| (entry.latent, entry.frame_offset as f32, entry.strength)),
                )?;
                if !map.is_empty() {
                    self.store_spill(&self.spill_path("media", window.index), &map, &mut used)?;
                }
            }
        }
        self.pipe.sync_device()?;
        self.conditioning_ready = true;
        Ok(())
    }

    fn ensure_denoiser(&mut self) -> CResult<()> {
        candle_gen::residency::check_cancel(&self.request.cancel)?;
        self.verify_unchanged()?;
        if !self.conditioning_ready {
            self.prepare_conditioning()?;
        }
        if self.denoiser.is_none() {
            let (dit, upsampler, temporal, stats) = self.pipe.load_phase2_denoiser(
                &self.provider.adapters,
                self.execution,
                &self.request.cancel,
            )?;
            debug_assert!(temporal.is_none());
            self.denoiser = Some(Denoiser {
                dit,
                upsampler,
                stats,
            });
        }
        Ok(())
    }

    fn predict_window(
        &mut self,
        window: &LtxWindow,
        step: &LtxWindowStep,
        latents: &LtxWindowLatents,
        clean_motion: Option<&LtxWindowLatents>,
        scene: Option<&LtxWindowScene>,
    ) -> CResult<LtxWindowLatents> {
        self.ensure_denoiser()?;
        let model = self.denoiser.as_ref().expect("prepared native denoiser");
        let device = &self.pipe.device;
        let geometry = self.plan.geometry(window);
        let plane = geometry.video_plane_shape(step.stage);
        let [_, h, w] = plane;
        let video_rows = window.video_latents.len();
        let audio_rows = window.audio_latents.len();
        let vid_pos = rope::create_position_grid_at(
            video_rows,
            h,
            w,
            geometry.fps as f32,
            window.video_latents.start,
            device,
        )?;
        let aud_pos =
            rope::create_audio_position_grid_at(audio_rows, window.audio_latents.start, device)?;
        let noisy_video = video_on_device(&latents.video, video_rows, plane, device)?;
        let noisy_audio = audio_on_device(&latents.audio, audio_rows, device)?;

        let clean_video = clean_motion
            .filter(|_| step.held_video_latents != 0)
            .map(|motion| video_on_device(&motion.video, step.held_video_latents, plane, device))
            .transpose()?;
        let clean_audio = clean_motion
            .filter(|_| step.held_audio_latents != 0)
            .map(|motion| audio_on_device(&motion.audio, step.held_audio_latents, device))
            .transpose()?;
        let scene_video = scene
            .map(|scene| video_on_device(&scene.video, 1, plane, device))
            .transpose()?;

        let media_file = self.spill_path("media", window.index);
        let mut media = if media_file
            .try_exists()
            .map_err(candle_gen::candle_core::Error::from)?
        {
            safetensors::load(&media_file, device)?
        } else {
            HashMap::new()
        };
        let (stage, scales) = match step.stage {
            LtxCarryStage::Stage1 => ("stage1", &pipeline::BASE_DENOISE_SCALES),
            LtxCarryStage::Stage2 => ("stage2", &pipeline::REFINEMENT_DENOISE_SCALES),
        };
        let keys = encoded(&mut media, stage)?;
        let clips = if step.stage == LtxCarryStage::Stage1 {
            encoded(&mut media, "clip")?
        } else {
            Vec::new()
        };
        let condition_count = keys.len() + clips.len();
        let conditioning_task = if !clips.is_empty() {
            "video_clip"
        } else if !keys.is_empty() {
            "i2v"
        } else {
            "t2va"
        };
        drop(media);
        let scene_row =
            scene
                .zip(scene_video.as_ref())
                .map(|(scene, latent)| conditioning::Keyframe {
                    latent,
                    frame_idx: scene.target_row,
                    strength: scene.strength,
                });
        let scene_applied = scene_row.is_some();
        let borrowed: Vec<_> = keys
            .iter()
            .map(|(latent, row, strength)| conditioning::Keyframe {
                latent,
                frame_idx: *row as usize,
                strength: *strength,
            })
            .chain(scene_row)
            .chain(clean_video.iter().map(|latent| conditioning::Keyframe {
                latent,
                frame_idx: 0,
                strength: 1.0,
            }))
            .collect();
        let mut video = if borrowed.is_empty() {
            conditioning::VideoTokenState::base(&noisy_video, &vid_pos)?
        } else {
            let conditioning = conditioning::apply_keyframes(&noisy_video, &borrowed)?;
            // The portable solver retains its own trajectory. Modulate the view as native
            // keyframes, and install the held prefix without arithmetic for exact bit equality.
            let mut conditioning = conditioning.noised(&noisy_video, 1.0)?;
            conditioning.latent = pin_prefix(&conditioning.latent, 2, clean_video.as_ref())?;
            conditioning::VideoTokenState::from_i2v(&conditioning, &vid_pos)?
        };
        if !clips.is_empty() {
            if model.dit.ic_lora_effect.is_none() {
                return Err(CandleError::Msg(
                    "ltx: window decoded conditioning did not install native IC-LoRA projections"
                        .into(),
                ));
            }
            for (latent, offset, strength) in clips {
                video = conditioning::append_keyframe_clip_at(
                    &video,
                    &latent,
                    offset as i32,
                    strength,
                    geometry.fps as f32,
                    window.video_latents.start,
                )?;
            }
        }
        let audio = pin_prefix(&noisy_audio, 2, clean_audio.as_ref())?;
        let audio_tokens = pipeline::flatten_audio_latent(&audio)?;
        let audio_times = clean_audio
            .as_ref()
            .map(|_| {
                let mut times = vec![step.sigma; audio_rows];
                times[..step.held_audio_latents].fill(0.0);
                Tensor::from_vec(times, (1, audio_rows), device)
            })
            .transpose()?;

        let text = safetensors::load(self.spill_path("text", window.index), device)?;
        let video_ctx = text
            .get("video")
            .ok_or_else(|| CandleError::Msg("ltx: missing window video text context".into()))?;
        let audio_ctx = text
            .get("audio")
            .ok_or_else(|| CandleError::Msg("ltx: missing window audio text context".into()))?;
        let rope =
            model
                .dit
                .prepare_rope(&video.latent, &audio_tokens, &video.positions, &aud_pos)?;
        let mask = CandleVideoTokenMask {
            clean_latent: &video.clean_latent,
            denoise_mask: &video.denoise_mask,
        };
        let video_times = mask.token_timesteps(step.sigma)?;

        #[cfg(feature = "model-inference-proof")]
        {
            check_bits(
                &window.video_position_seconds(0),
                &vid_pos
                    .narrow(1, 0, 1)?
                    .narrow(2, 0, 1)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                "first absolute causal video interval",
            )?;
            check_bits(
                &window.audio_position_seconds(0),
                &aud_pos.narrow(2, 0, 1)?.flatten_all()?.to_vec1::<f32>()?,
                "first absolute causal audio interval",
            )?;
            if let Some(scene) = scene {
                let row = scene.target_row * h * w;
                let clean = pipeline::unflatten_latent(
                    &video.clean_latent.narrow(1, row, h * w)?,
                    1,
                    h,
                    w,
                )?;
                check_bits(&scene.video, &video_to_host(&clean)?, "inherited scene")?;
                if video_times
                    .narrow(1, row, h * w)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .any(|&sigma| sigma != step.sigma * (1.0 - scene.strength))
                {
                    return Err(CandleError::Msg(
                        "ltx: inherited scene sigma was not applied".into(),
                    ));
                }
            }
        }
        #[cfg(feature = "model-inference-proof")]
        if let Some(clean) = clean_motion {
            if step.held_video_latents != 0 {
                let held_tokens = step.held_video_latents * h * w;
                let held = pipeline::unflatten_latent(
                    &video.latent.narrow(1, 0, held_tokens)?,
                    step.held_video_latents,
                    h,
                    w,
                )?;
                check_bits(&clean.video, &video_to_host(&held)?, "held video")?;
                if video_times
                    .narrow(1, 0, held_tokens)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .any(|&sigma| sigma != 0.0)
                {
                    return Err(CandleError::Msg(
                        "ltx: held video sigma was not zero".into(),
                    ));
                }
            }
            if let Some(times) = audio_times.as_ref() {
                check_bits(
                    &clean.audio,
                    &audio_to_host(&audio.narrow(2, 0, step.held_audio_latents)?)?,
                    "held audio",
                )?;
                if times
                    .narrow(1, 0, step.held_audio_latents)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .any(|&sigma| sigma != 0.0)
                {
                    return Err(CandleError::Msg(
                        "ltx: held audio sigma was not zero".into(),
                    ));
                }
            }
        }

        let (v, a) = model.dit.forward_conditioned_prepared_timed(
            &video.latent,
            &audio_tokens,
            &video_times,
            f64::from(step.sigma),
            audio_times.as_ref(),
            video_ctx,
            audio_ctx,
            &video.positions,
            &aud_pos,
            video.keyframes_mask.as_ref(),
            &rope,
            &transformer::AvPerturbation::none(),
            scales,
        )?;
        let estimate = mask.video_denoised(&video.latent, &v, step.sigma)?;
        let video = pipeline::unflatten_latent(
            &estimate.narrow(1, 0, video.target_tokens)?,
            video_rows,
            h,
            w,
        )?;
        let audio = drivers::audio_denoised(&audio, &a, audio_rows, step.sigma)?;
        let result = LtxWindowLatents {
            video: video_to_host(&pin_prefix(&video, 2, clean_video.as_ref())?)?,
            audio: audio_to_host(&pin_prefix(&audio, 2, clean_audio.as_ref())?)?,
        };
        self.clean_motion = (
            clean_video.as_ref().map_or(0, |_| step.held_video_latents),
            clean_audio.as_ref().map_or(0, |_| step.held_audio_latents),
        );
        self.scene_applied = scene_applied;
        self.conditioning = Some(VideoWindowConditioningObservation {
            checkpoint: "distilled".into(),
            task: conditioning_task.into(),
            count: condition_count,
        });
        Ok(result)
    }
}

impl LtxWindowBackend for NativeWindows<'_> {
    fn begin(&mut self, workspace: &Path) -> gen_core::Result<()> {
        self.workspace = Some(job_spill(workspace)?);
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> gen_core::Result<u64> {
        Ok(self.spill_bytes)
    }

    fn verify_unchanged(&self) -> gen_core::Result<()> {
        if device_binding(&self.pipe.device)? != self.device_binding {
            return Err(gen_core::Error::Unsupported(
                "ltx: native device or CUDA GEMM precision changed during window execution".into(),
            ));
        }
        self.seal.verify_unchanged()
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        self.clean_motion
    }

    fn applied_scene_front(&self, _: &LtxWindowStep) -> bool {
        self.scene_applied
    }

    fn conditioning_observation(
        &self,
        _: &LtxWindow,
    ) -> Option<VideoWindowConditioningObservation> {
        self.conditioning.clone()
    }

    fn predict(
        &mut self,
        window: &LtxWindow,
        step: &LtxWindowStep,
        latents: &LtxWindowLatents,
        clean_motion: Option<&LtxWindowLatents>,
        scene: Option<&LtxWindowScene>,
    ) -> gen_core::Result<LtxWindowLatents> {
        let result = self.predict_window(window, step, latents, clean_motion, scene)?;
        let stage = match step.stage {
            LtxCarryStage::Stage1 => 1,
            LtxCarryStage::Stage2 => 2,
        };
        candle_gen::execution::policy(
            "ltx23_window_evaluation",
            serde_json::json!({
                "window": window.index, "stage": stage, "step": step.index, "phase": step.phase,
                "clean_motion_video_planes": self.clean_motion.0,
                "clean_motion_audio_latents": self.clean_motion.1,
                "scene_front_applied": self.scene_applied,
            }),
        );
        let offset = match step.stage {
            LtxCarryStage::Stage1 => 0,
            LtxCarryStage::Stage2 => config::STAGE1_SIGMAS.len() - 1,
        };
        let count = self.plan.windows().len();
        let handoff = match step.stage {
            LtxCarryStage::Stage1 => self.handoff_step,
            LtxCarryStage::Stage2 => self.handoff_step.min(2),
        };
        let position = match step.phase {
            VideoWindowEvaluationPhase::Early => {
                Some(offset * count + window.index * handoff + step.index + 1)
            }
            VideoWindowEvaluationPhase::Blend => {
                Some((offset + step.index) * count + window.index + 1)
            }
            _ => None,
        };
        if let Some(position) = position {
            (self.progress)(Progress::Step {
                current: position as u32,
                total: (count * (config::STAGE1_SIGMAS.len() + config::STAGE2_SIGMAS.len() - 2))
                    as u32,
            });
        }
        Ok(result)
    }

    fn upscale_video(
        &mut self,
        window: &LtxWindow,
        clean_video: &[f32],
    ) -> gen_core::Result<Vec<f32>> {
        self.ensure_denoiser()?;
        let d = self
            .denoiser
            .as_ref()
            .expect("prepared learned spatial upsampler");
        let g = self.plan.geometry(window);
        let clean = video_on_device(
            clean_video,
            window.video_latents.len(),
            g.video_plane_shape(LtxCarryStage::Stage1),
            &self.pipe.device,
        )?;
        let upsampled = pipeline::upsample_stage2_video(clean, &d.stats, &d.upsampler)?;
        Ok(video_to_host(&upsampled)?)
    }

    fn decode(
        &mut self,
        window: &LtxWindow,
        latents: &LtxWindowLatents,
    ) -> gen_core::Result<LtxWindowDecoded> {
        self.release_warm_components()?;
        if self.denoiser.take().is_some() {
            self.pipe.sync_device()?;
        }
        self.verify_unchanged()?;
        let g = self.plan.geometry(window);
        let video = video_on_device(
            &latents.video,
            window.video_latents.len(),
            g.video_plane_shape(LtxCarryStage::Stage2),
            &self.pipe.device,
        )?;
        let audio = audio_on_device(
            &latents.audio,
            window.audio_latents.len(),
            &self.pipe.device,
        )?;
        #[cfg(feature = "model-inference-proof")]
        if window.index == 0 {
            let plane = g
                .video_plane_shape(LtxCarryStage::Stage2)
                .iter()
                .product::<usize>();
            check_bits(
                &latents.video[..plane],
                &video_to_host(&video.narrow(2, 0, 1).map_err(CandleError::from)?)?,
                "clean origin at native decoder input",
            )?;
        }
        let (vae, diffusion, chain) = self
            .pipe
            .load_phase3_decoders(Some(self.plan.audio_enabled()))?;
        let (frames, audio) = self.pipe.decode_av_outputs(
            self.request,
            window.seed,
            &video,
            &audio,
            vae.as_ref(),
            diffusion.as_ref(),
            chain.as_ref(),
            self.progress,
        )?;
        drop((vae, diffusion, chain));
        self.pipe.sync_device()?;
        Ok(LtxWindowDecoded { frames, audio })
    }
}

impl LtxGenerator {
    pub(super) fn render_windows(
        &self,
        req: &GenerationRequest,
        job: &VideoWindowRequest,
        sink: &mut dyn VideoWindowSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<VideoWindowRun> {
        candle_gen::residency::check_cancel(&req.cancel)?;
        let mut plan = LtxWindowPlan::new(req, job)?;
        let conditioning_count = job
            .pause_after_window
            .map_or(plan.windows().len(), |index| index + 1);
        let mut pipe = Pipeline::load(
            &self.root,
            &self.device,
            self.gemma_override.clone(),
            self.upsampler_override.clone(),
        );
        let execution = memory_strategy_2_5::transformer_execution_for_provider(
            MODEL_ID,
            req,
            self.memory_strategy.as_ref(),
            false,
        )?;
        let mut spill_bytes = 0u64;
        for window in &plan.windows()[..conditioning_count] {
            let physical = plan.conditioning_for(req, window)?;
            self.validate_request(&physical)?;
            let g = plan.geometry(window);
            let text = config::TEXT_MAX_LENGTH as u64
                * (pipe.conn_cfg.inner_dim() + pipe.audio_conn_cfg.inner_dim()) as u64
                * 4;
            let keyframes = physical.conditioning.len() as u64;
            let clips = physical
                .video_clips()
                .iter()
                .map(|clip| {
                    clip.frames.len().saturating_sub(1) as u64 / config::TEMPORAL_SCALE as u64 + 1
                })
                .sum::<u64>();
            let plane = g
                .video_plane_shape(LtxCarryStage::Stage2)
                .iter()
                .product::<usize>() as u64;
            let media = (keyframes + clips).saturating_mul(2 * plane * 4 + 1024);
            spill_bytes = gen_core::checked_byte_total(
                MODEL_ID,
                "native window conditioning spill",
                [spill_bytes, text, media, 8192],
            )?;
        }
        plan.check_workspace(job, spill_bytes)?;
        let demand = window_demand(self, &pipe, req, &plan, execution)?;
        if let Err(error) = carry::check_live(demand, &self.device) {
            if candle_gen::lock_recover(&self.components).take().is_none() {
                return Err(error);
            }
            pipe.sync_device()?;
            carry::check_live(demand, &self.device)?;
        }
        candle_gen::residency::check_cancel(&req.cancel)?;
        let device_binding = device_binding(&self.device)?;
        plan.bind_conditioning(req)?;
        pipe.decoded_ic_lora = gen_core_ltx::clip_adapter::seal_clip_adapter_with_spec(
            req,
            &self.adapters,
            &self.load_spec,
        )?;
        let seal = self.continuity_weight_seal(&pipe, plan.audio_enabled(), &req.cancel)?;
        let identity = checkpoint_identity(seal.digest(), &device_binding, execution, req.memory);
        let mut backend = NativeWindows {
            provider: self,
            request: req,
            plan: &plan,
            pipe,
            execution,
            seal,
            device_binding,
            conditioning_count,
            handoff_step: job.handoff_step,
            spill_bytes,
            workspace: None,
            conditioning_ready: false,
            denoiser: None,
            progress: on_progress,
            clean_motion: (0, 0),
            scene_applied: false,
            conditioning: None,
        };
        run_windows(&plan, job, identity, &mut backend, sink, &req.cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ltx_window_checkpoint_rejects_different_device_and_gemm_bindings() {
        use gen_core::window_checkpoint::WindowCheckpointStore;

        let root = tempfile::tempdir().unwrap();
        let slot = "native-slot.bin";
        let counts = [2, 1];
        let key =
            |binding| checkpoint_identity([7; 32], binding, TransformerExecution::default(), None);
        let binding = "cuda:uuid-1:sm_120:reduced_gemm=[false, false, false]";
        let mut store = WindowCheckpointStore::open(
            root.path(),
            "ltx-device-binding-test",
            *b"LTXBIND1",
            |name| (name == slot).then_some(Some(counts)),
            None,
            false,
        )
        .unwrap();
        store
            .write(slot, key(binding), counts, [&[1.0, 2.0], &[3.0]])
            .unwrap();
        assert!(store.lookup(slot, key(binding), counts).unwrap().is_some());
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
    fn ltx_windows_isolate_outer_step_cache_and_execution_receipt() {
        use candle_gen::{execution, step_cache};

        let attempt = execution::Attempt::begin();
        let (result, telemetry) = step_cache::with_step_cache(
            Some(gen_core::StepCacheConfig::first_block_cache(0.2)),
            || {
                execution::policy("outer_before", serde_json::json!(true));
                assert!(step_cache::is_skipping_enabled());
                step_cache::record_uncached_eval();
                let result = with_window_execution(|| {
                    assert!(!step_cache::is_skipping_enabled());
                    step_cache::record_uncached_eval();
                    execution::policy("window_only", serde_json::json!(true));
                    let nested = execution::Attempt::begin();
                    execution::policy("explicit_child", serde_json::json!(true));
                    assert!(nested
                        .finish_probe_policies()
                        .contains_key("explicit_child"));
                    Err::<(), _>(gen_core::Error::Canceled)
                });
                assert!(step_cache::is_skipping_enabled());
                step_cache::record_uncached_eval();
                execution::policy("outer_after", serde_json::json!(true));
                result
            },
        );
        assert!(matches!(result, Err(gen_core::Error::Canceled)));
        assert_eq!(telemetry.unwrap().evaluated_steps, 2);
        let observed = attempt.finish_probe_policies();
        assert!(observed.contains_key("outer_before") && observed.contains_key("outer_after"));
        assert!(!observed.contains_key("window_only") && !observed.contains_key("explicit_child"));
        assert!(!step_cache::is_active());
    }

    #[test]
    fn window_spill_reclaims_only_owned_abandoned_attempts() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path().join(SPILL_DIRECTORY);
        fs::create_dir(&root).unwrap();
        let abandoned = root.join("attempt-0123456789AB");
        let unrelated = root.join("notes");
        let regular_file = root.join("attempt-0123456789CD");
        fs::create_dir(&abandoned).unwrap();
        fs::create_dir(&unrelated).unwrap();
        fs::write(abandoned.join("text-0.safetensors"), b"old native attempt").unwrap();
        fs::write(&regular_file, b"caller-owned file").unwrap();

        let attempt = job_spill(workspace.path()).unwrap();
        let active = attempt.path().to_path_buf();
        assert!(!abandoned.exists());
        assert!(unrelated.is_dir() && regular_file.is_file() && active.is_dir());
        drop(attempt);
        assert!(!active.exists());
        assert!(unrelated.is_dir() && regular_file.is_file());
    }

    #[test]
    fn ltx_window_transport_preserves_time_major_prefixes_and_unheld_rows() {
        let device = &Device::Cpu;
        let video: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let clean_video = [-0.0, -2.0, -3.0, -4.0];
        let audio: Vec<f32> = (1..=3 * AUDIO_VALUES).map(|v| v as f32).collect();
        let clean_audio: Vec<f32> = (0..AUDIO_VALUES).map(|v| -(v as f32)).collect();
        let shape = [2, 1, 2];
        let actual_video = video_to_host(
            &pin_prefix(
                &video_on_device(&video, 3, shape, device).unwrap(),
                2,
                Some(&video_on_device(&clean_video, 1, shape, device).unwrap()),
            )
            .unwrap(),
        )
        .unwrap();
        let actual_audio = audio_to_host(
            &pin_prefix(
                &audio_on_device(&audio, 3, device).unwrap(),
                2,
                Some(&audio_on_device(&clean_audio, 1, device).unwrap()),
            )
            .unwrap(),
        )
        .unwrap();
        for (actual, expected) in [
            (
                actual_video,
                [&clean_video[..], &video[clean_video.len()..]].concat(),
            ),
            (
                actual_audio,
                [&clean_audio[..], &audio[clean_audio.len()..]].concat(),
            ),
        ] {
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}
