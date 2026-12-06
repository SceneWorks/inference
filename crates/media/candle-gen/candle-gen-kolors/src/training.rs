//! Candle LoRA/LoKr training for Kolors. Kolors shares the SDXL U-Net adapter surface, but its
//! conditioning is deliberately not the SDXL dual-CLIP path: captions are encoded by the snapshot's
//! ChatGLM3 tokenizer/model, projected from 4096 to 2048, and paired with Kolors' 5632-wide pooled
//! plus size embedding.
//!
//! Each captioned image is decoded whole and resized onto its aspect-keeping canvas at every bucket
//! edge (about `edge²` pixels, never upscaled, sides multiples of `CANVAS_STRIDE` — never
//! centre-cropped to a square); its `time_ids` name that canvas, exactly as inference names the
//! render size.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_gen::candle_core::backprop::GradStore;
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::{linear, Module};
use candle_gen::diffusion_schedule::{
    KOLORS_BETA_END as BETA_END, KOLORS_BETA_START as BETA_START,
    KOLORS_TRAIN_STEPS as NUM_TRAIN_TIMESTEPS,
};
use candle_gen::gen_core::sampling::AlphaSchedule;
use candle_gen::gen_core::train::{
    Trainer, TrainerDescriptor, TrainingOutput, TrainingProgress, TrainingRequest,
};
use candle_gen::gen_core::{
    self, BucketSchedule, LoadSpec, Modality, NetworkType, Precision, WeightsSource,
};
use candle_gen::train::checkpoint::{checkpoint_filename, file_stem};
use candle_gen::train::dataset::{bucket_edges, canvas_image_tensor, decode_rgb, image_canvas};
use candle_gen::train::flow_match::{
    self, combine_terms, effective_weight_decay, noise_seed, prepared_subject_mask_weight,
    sample_noise, step_sample, step_terms, weighted_velocity_loss, AuxDriver, AuxStep, StepLosses,
    StepSample,
};
use candle_gen::train::lora::{
    adapter_optimizer_step, build_lokr_targets, build_lora_targets, save_lokr, save_lora_peft,
    AdapterKind, LoraSet, SDXL_ATTN_TARGETS, SDXL_PEFT_PREFIX,
};
use candle_gen::train::optim::{
    accumulate_grads, accumulation_divisor, scale_grads, TrainOptimizer,
};
use candle_gen::train::perceptual::{Parameterization, PerceptualPath};
use candle_gen::train::schedule::{lr_multiplier, schedule_updates};
use candle_gen::train::tae::TinyDecoderSpec;
use candle_gen::{CandleError, Result};
use candle_gen_perceptual::{AuxGeometry, AuxLossContext, DecoderSpec};
use candle_gen_sdxl::{sdxl_unet_config, UNet2DConditionModel, VaeMomentsEncoder};
use gen_core_train::canvas::canvas_crop;
use gen_core_train::subject_mask::PreparedSubjectMask;
use rand::{rngs::StdRng, Rng, SeedableRng};

use crate::chatglm3::ChatGlmModel;
use crate::common::build_time_ids;
use crate::config::ChatGlmConfig;
use crate::tokenizer::KolorsTokenizer;
use crate::MODEL_ID;

const LABEL: &str = "kolors trainer";
const VAE_SCALE: f64 = 0.13025;
const ADDITION_TIME_EMBED_DIM: usize = 256;
const PROJECTION_INPUT_DIM: usize = 5632;
const CONTEXT_DIM: usize = 4096;
const CROSS_ATTENTION_DIM: usize = 2048;
/// Every training canvas side is a multiple of this: the VAE's 8 px cell times the SDXL UNet's two
/// 2× downsamples (three blocks), so the latent grid halves twice and re-concatenates exactly on
/// the way up. Also the legacy square bucket floor ([`bucket_edges`]).
const CANVAS_STRIDE: u32 = 32;
/// No positional cap: the UNet has no positional table, so only the shared 4:1 aspect bound
/// applies.
const CANVAS_MAX_SIDE: Option<u32> = None;

pub fn trainer_descriptor() -> TrainerDescriptor {
    TrainerDescriptor {
        id: MODEL_ID,
        family: "kolors",
        backend: "candle",
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: true,
        supports_control: false,
        supports_full_finetune: false,
        max_reference_images: 0,
        // Epic 2123 S2 (sc-24827): weight noise + gradient noise at the adapter optimizer
        // update.
        // sc-2127 (epic 2123): multi-resolution buckets — one cached latent per (item, bucket).
        // sc-24828 (epic 2123): subject-masked loss.
        // sc-24830 (epic 2123): depth anchoring through the shared perceptual path (TAESDXL +
        // Depth-Anything-V2) on the trainer's one (dense) loss path.
        // sc-24833 (epic 2123): the VAE anchor (same family decoder → FLUX.2 encoder taps) and
        // E-LatentLPIPS (this latent family's published weights) through the shared aux-loss
        // builder this trainer already drives.
        techniques: gen_core::train::TrainingTechniques {
            resolution_buckets: true,
            subject_mask_loss: true,
            depth_anchoring: true,
            // sc-24831: the face losses ride the same shared builder arms + x0 decoder.
            identity_loss: true,
            face_landmark_loss: true,
            // sc-24832: the body losses ride the same builder arms as depth anchoring
            // (decoded-x0 pixel losses through this trainer's x0 decoder).
            body_proportion_loss: true,
            body_shape_loss: true,
            normal_loss: true,
            vae_anchor_loss: true,
            latent_lpips_loss: true,
            ..gen_core::train::TrainingTechniques::ADAPTER_NOISE
        },
    }
}

/// One item's cache entry at one bucket edge: the clean latent, its subject-mask loss weight
/// (`None` when masked loss is off) and the canvas `(width, height)` it was encoded at.
type BucketEntry = (Tensor, Option<Tensor>, (u32, u32));

/// One item's item-major cache entries (sc-2127 × sc-24828): the image at `image_path`, decoded
/// once whole ([`decode_rgb`]), resized onto its aspect-keeping canvas at each bucket edge and
/// encoded by `encode` (`[1, 3, h, w]` → clean latent), each paired with its subject-mask loss
/// weight on THAT bucket's latent grid (`None` when masked loss is off) and its canvas size. The
/// mask shares the image's dimensions, so it takes the canvas's own source box (the whole frame
/// unless the source is beyond 4:1).
fn encode_item_buckets(
    image_path: &Path,
    edges: &[u32],
    mask: Option<&PreparedSubjectMask>,
    device: &Device,
    mut encode: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Vec<BucketEntry>> {
    let rgb = decode_rgb(image_path)?;
    edges
        .iter()
        .map(|&edge| {
            let canvas = image_canvas(&rgb, edge, CANVAS_STRIDE, CANVAS_MAX_SIDE);
            let x0 = encode(&canvas_image_tensor(&rgb, &canvas, device)?)?;
            let mask_weight =
                prepared_subject_mask_weight(LABEL, mask, |_, _| canvas.crop, x0.dims(), device)?;
            Ok((x0, mask_weight, canvas.size()))
        })
        .collect()
}

/// One SDXL-style `time_ids` row per cache entry, at `dtype`: `[h, w, 0, 0, h, w]` of the canvas
/// `(width, height)` that entry's latent was encoded at. Inference conditions on `original ==
/// target == the render size` with no crop ([`build_time_ids`]); a training canvas is the whole
/// source frame resized (never cropped, bar the >4:1 bound), so naming the canvas as both sizes is
/// exactly the conditioning the adapter will meet at that render size — and a step always names the
/// size its latent really has, square or not.
fn canvas_time_ids(device: &Device, sizes: &[(u32, u32)], dtype: DType) -> Result<Vec<Tensor>> {
    sizes
        .iter()
        .map(|&(width, height)| Ok(build_time_ids(device, 1, height, width)?.to_dtype(dtype)?))
        .collect()
}

pub struct KolorsTrainer {
    descriptor: TrainerDescriptor,
    root: PathBuf,
    device: Device,
}

pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    let root = match &spec.weights {
        WeightsSource::Dir(path) => path.clone(),
        WeightsSource::File(_) => {
            return Err(CandleError::Msg(
                "kolors trainer expects a snapshot directory".into(),
            ))
        }
    };
    if spec.precision != Precision::Bf16
        || spec.quantize.is_some()
        || packed_component(&root, "unet")?
    {
        return Err(CandleError::Msg(
            "kolors trainer requires the dense bf16 base tier; packed/quantized weights are not trainable"
                .into(),
        ));
    }
    Ok(Box::new(KolorsTrainer {
        descriptor: trainer_descriptor(),
        root,
        device: candle_gen::default_device()?,
    }))
}

candle_gen::register_trainer! {
    pub(crate) const TRAINER_REGISTRATION = trainer_descriptor => load_trainer
}

impl Trainer for KolorsTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        gen_core_train::validate_control_request(self.descriptor(), req)?;
        gen_core_train::validate_full_finetune_request(self.descriptor(), req)?;
        // Shared training-technique floor (epic 2123 E3): a technique this trainer does not
        // declare (e.g. `weight_noise_sigma > 0`) is a typed refusal, never silently ignored.
        gen_core_train::validate_training_techniques(self.descriptor(), req)?;
        gen_core_train::validate_edit_request(self.descriptor(), req)?;
        validate_request(req).map_err(Into::into)
    }

    fn train(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        // Epic 2123 E3: refuse an unsupported technique at the `train` entry point too, before
        // any loading/caching — a caller that skips `validate` must not get it silently ignored.
        gen_core_train::validate_training_techniques(self.descriptor(), req)?;
        self.validate(req)?;
        let policy = candle_gen::train::policy::JobTrainingPolicy::resolve(
            self.descriptor.id,
            self.device.is_cuda(),
            req,
        )?;
        candle_gen::train::policy::with_job_policy(policy, || {
            let mut progress = |event| {
                candle_gen::train::policy::without_production_profile(|| on_progress(event));
            };
            self.train_impl(req, &mut progress)
        })
        .map_err(Into::into)
    }
}

fn validate_request(req: &TrainingRequest) -> Result<()> {
    if req.items.is_empty() {
        return Err(CandleError::Msg(format!("{LABEL}: dataset is empty")));
    }
    if req.config.rank == 0 || req.config.steps == 0 {
        return Err(CandleError::Msg(format!(
            "{LABEL}: rank and steps must be > 0"
        )));
    }
    if !TrainOptimizer::is_supported(&req.config.optimizer) {
        return Err(CandleError::Msg(format!(
            "{LABEL}: optimizer '{}' is not supported",
            req.config.optimizer
        )));
    }
    if req.config.resume {
        return Err(CandleError::Msg(format!(
            "{LABEL}: resume is not yet supported"
        )));
    }
    if req.config.sample_every > 0 && !req.config.sample_prompts.is_empty() {
        return Err(CandleError::Msg(format!(
            "{LABEL}: in-training previews are not yet supported"
        )));
    }
    if req
        .items
        .iter()
        .any(|item| item.control_image_path.is_some())
    {
        return Err(CandleError::Msg(format!(
            "{LABEL}: per-item control/source images are not consumed"
        )));
    }
    Ok(())
}

fn packed_component(root: &Path, component: &str) -> Result<bool> {
    let path = root.join(component).join("config.json");
    if !path.is_file() {
        return Ok(false);
    }
    let bytes = std::fs::read(&path)
        .map_err(|e| CandleError::Msg(format!("read {}: {e}", path.display())))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| CandleError::Msg(format!("parse {}: {e}", path.display())))?;
    Ok(value.get("quantization").is_some())
}

/// A narrow seam makes the conditioning provenance testable: production constructs only this
/// ChatGLM-backed implementation, so the U-Net trainer cannot accidentally substitute SDXL CLIP.
trait CaptionEncoder {
    fn encode(&self, caption: &str) -> Result<(Tensor, Tensor)>;
}

struct ChatGlmCaptionEncoder {
    tokenizer: KolorsTokenizer,
    model: ChatGlmModel,
}

impl CaptionEncoder for ChatGlmCaptionEncoder {
    fn encode(&self, caption: &str) -> Result<(Tensor, Tensor)> {
        Ok(self.model.encode_prompt(&self.tokenizer.encode(caption)?)?)
    }
}

fn cache_caption(encoder: &dyn CaptionEncoder, caption: &str) -> Result<(Tensor, Tensor)> {
    let (context, pooled) = encoder.encode(caption)?;
    Ok((context.detach(), pooled.detach()))
}

fn compute_dtype(name: &str) -> DType {
    if name.eq_ignore_ascii_case("bf16") || name.eq_ignore_ascii_case("bfloat16") {
        DType::BF16
    } else {
        DType::F32
    }
}

fn target_paths(unet: &mut UNet2DConditionModel, req: &TrainingRequest) -> Result<Vec<String>> {
    let suffixes = if req.config.lora_target_modules.is_empty() {
        SDXL_ATTN_TARGETS
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
    } else {
        req.config.lora_target_modules.clone()
    };
    let paths = unet
        .lora_target_paths()?
        .into_iter()
        .filter(|path| {
            suffixes
                .iter()
                .any(|suffix| path == suffix || path.ends_with(&format!(".{suffix}")))
        })
        .filter(|path| req.config.network_type != NetworkType::Lokr || !path.contains("mid_block"))
        .collect::<Vec<_>>();
    if paths.is_empty() {
        return Err(CandleError::Msg(format!(
            "{LABEL}: no adapter targets matched {suffixes:?}"
        )));
    }
    Ok(paths)
}

fn save_adapter(set: &LoraSet, path: &Path) -> Result<()> {
    match set.kind {
        AdapterKind::Lora => save_lora_peft(set, SDXL_PEFT_PREFIX, &HashMap::new(), path),
        AdapterKind::Lokr => save_lokr(set, &HashMap::new(), path),
    }
}

fn ddpm_noise(schedule: &AlphaSchedule, x0: &Tensor, noise: &Tensor, t: usize) -> Result<Tensor> {
    let alpha = schedule.alphas_cumprod[t] as f64;
    Ok(((x0 * alpha.sqrt())? + (noise * (1.0 - alpha).sqrt())?)?)
}

/// ε-prediction loss in f32. `weight` is the item's subject-mask loss weight (sc-24828), broadcast
/// to the latent shape: `None` is exactly `mean(ℓ)`, `Some(w)` is `mean(w ⊙ ℓ)`.
fn epsilon_loss(
    prediction: &Tensor,
    noise: &Tensor,
    weight: Option<&Tensor>,
    mae: bool,
) -> Result<Tensor> {
    Ok(weighted_velocity_loss(
        prediction,
        &noise.to_dtype(DType::F32)?,
        weight,
        mae,
    )?)
}

/// Kolors' latent family for the shared aux-loss builder (epic 2123 E8): the SDXL 4-channel VAE
/// latent (`mean × 0.13025`), decoded by TAESDXL (it decodes the scaled latent directly);
/// latent-LPIPS family SDXL.
fn aux_loss_context(device: &Device) -> AuxLossContext<'_> {
    AuxLossContext {
        label: LABEL,
        decoder: taesdxl_decoder(),
        latent_lpips: Some(gen_core::train::LatentLpipsFamily::Sdxl),
        device,
    }
}

fn taesdxl_decoder() -> DecoderSpec {
    DecoderSpec::Tiny {
        name: "TAESDXL",
        config: TinyDecoderSpec::taesdxl(),
    }
}

/// The epic-2123 perceptual path for `cfg`: `None` when no aux loss is enabled (nothing loads).
fn load_perceptual_path(
    cfg: &gen_core::train::TrainingConfig,
    device: &Device,
) -> Result<Option<PerceptualPath>> {
    candle_gen_perceptual::build_perceptual_path(cfg, &aux_loss_context(device))
}

/// Extra training memory (bytes) of the enabled perceptual losses for `items` items: TAESDXL + each
/// loss at the largest bucket edge, plus one reference per (item, bucket) entry (E7).
fn perceptual_footprint_bytes(cfg: &gen_core::train::TrainingConfig, items: usize) -> u64 {
    let edges = bucket_edges(cfg);
    let edge = edges.iter().copied().max().unwrap_or(0);
    candle_gen_perceptual::perceptual_footprint(
        cfg,
        &taesdxl_decoder(),
        AuxGeometry::image(edge, items * edges.len()),
    )
}

/// Epic 2123 E7 preflight: with a perceptual loss on, the UNet's resident weights (`unet/`
/// safetensors — the lower bound; this trainer has no fitted activation model and only a dense
/// path) plus the aux footprint must fit `budget_bytes`. Depth off ⇒ no check.
fn aux_memory_preflight(
    root: &Path,
    cfg: &gen_core::train::TrainingConfig,
    items: usize,
    budget_bytes: u64,
) -> Result<()> {
    let aux = perceptual_footprint_bytes(cfg, items);
    if aux == 0 {
        return Ok(());
    }
    let base = flow_match::component_bytes(root, "unet", LABEL)?;
    flow_match::check_aux_memory(LABEL, base, aux, budget_bytes)
}

/// The `[0, 1]` noise level of DDPM timestep `t` (`t / (T − 1)`, 1 = pure noise).
fn noise_level_of(t: usize) -> f32 {
    t as f32 / (NUM_TRAIN_TIMESTEPS - 1) as f32
}

/// The DDPM timestep training a `[0, 1]` noise level (`round(level · (T − 1))`).
fn timestep_at(level: f32) -> usize {
    ((level.clamp(0.0, 1.0) * (NUM_TRAIN_TIMESTEPS - 1) as f32).round() as usize)
        .min(NUM_TRAIN_TIMESTEPS - 1)
}

/// Epic 2123 E8: plan the step on timestep `t`'s noise level; an aux-only step trains at the
/// plan's remapped level (a diffusion step keeps `t` exactly). `(t, None)` without a perceptual path.
fn plan_timestep<'a>(sample: &StepSample<'a>, t: usize) -> Result<(usize, Option<AuxStep<'a>>)> {
    let level = noise_level_of(t);
    let aux = sample.plan(level)?;
    // Remapped iff the plan's level moved off the sampled one — an aux-only step, or one that
    // `StepPlan::without_skipped` reverted to diffusion (which still trains at the remapped level).
    let t = match aux.as_ref() {
        Some(a) if a.noise_level() != level => timestep_at(a.noise_level()),
        _ => t,
    };
    Ok((t, aux))
}

/// One micro-step's forward+backward (Kolors' only loss path, dense): DDPM-noise `x0` at
/// `timestep` with the trainer's [`AlphaSchedule`], predict ε through the add-embedding UNet,
/// regress ε→noise and — epic 2123 E8, when `aux` plans one — add the weighted perceptual term on
/// the ε-prediction's x0 `(x_t − √(1−ᾱ)·ε)/√ᾱ` (ᾱ = the same `alphas_cumprod[t]` the noising used).
/// On an aux-only step the diffusion term is not computed; `aux = None` is exactly the
/// pre-epic-2123 step. `projected` is the projected ChatGLM context at the compute dtype.
#[allow(clippy::too_many_arguments)]
fn kolors_step(
    unet: &UNet2DConditionModel,
    schedule: &AlphaSchedule,
    x0: &Tensor,
    projected: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    timestep: usize,
    noise: &Tensor,
    mask_weight: Option<&Tensor>,
    mae: bool,
    dtype: DType,
    aux: Option<&AuxStep<'_>>,
) -> Result<(StepLosses, GradStore)> {
    let noisy_f32 = ddpm_noise(schedule, x0, noise, timestep)?;
    let noisy = noisy_f32.to_dtype(dtype)?;
    let prediction = unet.forward_instantid(
        &noisy,
        timestep as f64,
        projected,
        &pooled.to_dtype(dtype)?,
        time_ids,
        None,
        None,
    )?;
    let (diffusion_on, aux_on) = step_terms(aux);
    let diffusion = if diffusion_on {
        Some(epsilon_loss(&prediction, noise, mask_weight, mae)?)
    } else {
        None
    };
    let aux_term = match aux {
        Some(a) if aux_on => {
            let alpha_bar = schedule.alphas_cumprod[timestep];
            let param = Parameterization::Epsilon { alpha_bar };
            let x0_hat = param.recover_x0(&noisy_f32, &prediction.to_dtype(DType::F32)?)?;
            // sc-2124: undo the ε Jacobian's σ_ve amplification (`Parameterization::aux_gain`).
            a.aux_loss_gained(&x0_hat, param.aux_gain())?
        }
        _ => None,
    };
    let (loss, losses) = combine_terms(diffusion, aux_term)?;
    let grads = loss.backward()?;
    Ok((losses, grads))
}

/// Checkpointed (and optionally 1-block-window streamed) Kolors micro-step (`SW-7433`).
#[allow(clippy::too_many_arguments)]
fn kolors_step_checkpointed(
    unet: &UNet2DConditionModel,
    schedule: &AlphaSchedule,
    x0: &Tensor,
    projected: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    timestep: usize,
    noise: &Tensor,
    mask_weight: Option<&Tensor>,
    mae: bool,
    dtype: DType,
    aux: Option<&AuxStep<'_>>,
    residency: gen_core_train::block_residency::ResolvedBlockResidency,
    vars: &[candle_gen::candle_core::Var],
) -> Result<(
    StepLosses,
    GradStore,
    candle_gen::train::block_swap::BlockSwapDiagnostics,
)> {
    let noisy_f32 = ddpm_noise(schedule, x0, noise, timestep)?;
    let noisy = noisy_f32.to_dtype(dtype)?;
    let emb = unet
        .added_time_embed(timestep as f64, &pooled.to_dtype(dtype)?, time_ids, &noisy)?
        .detach();
    let (diffusion_on, aux_on) = step_terms(aux);
    let parts = std::cell::Cell::new(None);
    let (_, grads, diag) = unet.checkpointed_backward_with_residency(
        &noisy,
        &emb,
        projected,
        residency,
        vars,
        |prediction| {
            let diffusion = if diffusion_on {
                Some(epsilon_loss(prediction, noise, mask_weight, mae)?)
            } else {
                None
            };
            let aux_term = match aux {
                Some(a) if aux_on => {
                    let alpha_bar = schedule.alphas_cumprod[timestep];
                    let param = Parameterization::Epsilon { alpha_bar };
                    let x0_hat = param.recover_x0(&noisy_f32, &prediction.to_dtype(DType::F32)?)?;
                    a.aux_loss_gained(&x0_hat, param.aux_gain())?
                }
                _ => None,
            };
            let (loss, losses) = combine_terms(diffusion, aux_term)?;
            parts.set(Some(losses));
            Ok(loss)
        },
    )?;
    let losses = parts.take().ok_or_else(|| {
        CandleError::Msg("kolors trainer: the checkpointed loss segment never ran".into())
    })?;
    Ok((losses, grads, diag))
}

impl KolorsTrainer {
    fn train_impl(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<TrainingOutput> {
        let cfg = &req.config;
        let device = &self.device;
        #[cfg(feature = "model-inference-proof")]
        if candle_gen::train::comparison::active_stage().is_some() {
            // Seed the actual native device before cache noise/adapters are constructed.
            device.set_seed(cfg.seed)?;
            assert!(
                !cfg.resume,
                "comparison stages require a fresh optimizer/run"
            );
            candle_gen::train::comparison::record_initialization(&serde_json::json!({
                "owner": "kolors-native-training",
                "training_config_debug": format!("{cfg:?}"),
                "seed": cfg.seed,
                "optimizer": cfg.optimizer,
                "learning_rate": cfg.learning_rate,
                "lr_scheduler": format!("{:?}", cfg.lr_scheduler),
                "lr_warmup_steps": cfg.lr_warmup_steps,
                "gradient_checkpointing": cfg.gradient_checkpointing,
                "cache_latents_requested": cfg.cache_latents,
                "cache_text_embeddings_requested": cfg.cache_text_embeddings,
                "actual_preexisting_cache": "native VAE latents and text-encoder outputs cached before updates; retained in every arm",
                "video_frames": 1,
                "audio_mode": "none",
                "model_source": self.root.display().to_string(),
                "captions": req.items.iter().map(|item| item.caption.as_str()).collect::<Vec<_>>(),
                "reset": "fresh native trainer/process; seeded native device; new optimizer/zero accumulation"
            }));
        }
        let dtype = compute_dtype(&cfg.train_dtype);
        // sc-2127 — one training edge per resolution bucket (just `[resolution]` when buckets are off).
        let edges = bucket_edges(cfg);
        on_progress(TrainingProgress::Preparing);
        // Epic 2123 E7 + E8: admit, then load the perceptual models BEFORE caching (a missing
        // checkpoint fails fast; `None` — nothing loaded — when no aux loss is on).
        aux_memory_preflight(
            &self.root,
            cfg,
            req.items.len(),
            flow_match::device_training_budget_bytes(device, LABEL),
        )?;
        let perceptual = load_perceptual_path(cfg, device)?;
        on_progress(TrainingProgress::LoadingModel);

        let vae = VaeMomentsEncoder::new(
            candle_gen::load_sorted_mmap(&self.root.join("vae"), DType::F32, device, LABEL)?,
            VAE_SCALE,
        )?;
        let caption_encoder = ChatGlmCaptionEncoder {
            tokenizer: KolorsTokenizer::from_dir(self.root.join("tokenizer"))?,
            model: ChatGlmModel::new(
                ChatGlmConfig::chatglm3_6b(),
                candle_gen::load_sorted_mmap(
                    &self.root.join("text_encoder"),
                    DType::BF16,
                    device,
                    LABEL,
                )?,
            )?,
        };
        // Item-major: `cache[item * edges.len() + bucket]` (sc-2127).
        let mut cache = Vec::with_capacity(req.items.len() * edges.len());
        // The canvas `(width, height)` of each cache entry (1:1 with `cache`) — its `time_ids`.
        let mut canvas_sizes = Vec::with_capacity(req.items.len() * edges.len());
        for (index, item) in req.items.iter().enumerate() {
            if req.cancel.is_cancelled() {
                break;
            }
            on_progress(TrainingProgress::Caching {
                current: index as u32 + 1,
                total: req.items.len() as u32,
            });
            let (context, pooled) = cache_caption(&caption_encoder, &item.caption)?;
            // The item's subject mask, read + checked once (None when masked loss is off); each
            // bucket's weight (sc-24828) is broadcast to that bucket's latent shape. The image is
            // decoded once, whole, and resized onto its aspect-keeping canvas per bucket edge; every
            // step trains ONE cached entry, so entries of different shapes never share a batch.
            let mask =
                PreparedSubjectMask::load_if_enabled(LABEL, item, cfg.subject_mask_loss.as_ref())?;
            let buckets =
                encode_item_buckets(&item.image_path, &edges, mask.as_ref(), device, |image| {
                    Ok(vae.encode_mean(image)?.detach())
                })?;
            for (x0, mask_weight, size) in buckets {
                cache.push((x0, context.clone(), pooled.clone(), mask_weight));
                canvas_sizes.push(size);
            }
        }
        drop(caption_encoder);
        drop(vae);
        if cache.is_empty() {
            return Err(if req.cancel.is_cancelled() {
                CandleError::Canceled
            } else {
                CandleError::Msg(format!("{LABEL}: no usable dataset items"))
            });
        }

        let vb = candle_gen::load_sorted_mmap(&self.root.join("unet"), dtype, device, LABEL)?;
        let context_projection =
            linear(CONTEXT_DIM, CROSS_ATTENTION_DIM, vb.pp("encoder_hid_proj"))?;
        let mut unet = UNet2DConditionModel::new(vb.clone(), 4, 4, false, sdxl_unet_config())?
            .with_add_embedding(vb, ADDITION_TIME_EMBED_DIM, PROJECTION_INPUT_DIM)?;
        let targets = target_paths(&mut unet, req)?;
        let set = match cfg.network_type {
            NetworkType::Lora => {
                build_lora_targets(&mut unet, &targets, cfg.rank, cfg.alpha, cfg.seed, device)?
            }
            NetworkType::Lokr => build_lokr_targets(
                &mut unet,
                &targets,
                cfg.rank,
                cfg.alpha,
                cfg.decompose_factor,
                cfg.seed,
                device,
            )?,
        };
        #[cfg(feature = "model-inference-proof")]
        if candle_gen::train::comparison::active_stage().is_some() {
            candle_gen::train::comparison::record_initialization(&serde_json::json!({
                "owner": "kolors-actual-raw-cache",
                "entries": cache.iter().map(|(latent, caption, pooled, _)| serde_json::json!({"latent":latent.dims(),"caption":caption.dims(),"pooled":pooled.dims()})).collect::<Vec<_>>()
            }));
        }
        let mut contexts = HashMap::<_, Tensor>::new();
        if candle_gen::train::policy::cache_enabled() {
            for (_, context, _, _) in &mut cache {
                let id = context.id();
                *context = match contexts.get(&id) {
                    Some(context) => context.clone(),
                    None => {
                        let projected = __model_proof_output!(
                            context_projection.forward(&context.to_dtype(dtype)?)
                        )?;
                        contexts.insert(id, projected.clone());
                        projected
                    }
                };
            }
        }
        // Legacy/E2-off evaluates the real Kolors encoder_hid_proj on every step.
        // Other arms release its weights after replacing the frozen cache entries.
        let uncached_context_projection =
            (!candle_gen::train::policy::cache_enabled()).then_some(context_projection);
        let contexts = contexts.into_values().collect::<Vec<_>>();
        let preparation_bytes = unet.training_preparation_bytes(&contexts)? as u64;
        flow_match::check_preparation_memory(
            LABEL,
            preparation_bytes,
            0,
            flow_match::device_training_budget_bytes(device, LABEL),
        )?;
        unet.prepare_training(&contexts)?;
        drop(contexts);
        let schedule = AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END);
        let accum = cfg.gradient_accumulation.max(1);
        let mut optimizer = TrainOptimizer::from_config(
            &cfg.optimizer,
            set.vars.clone(),
            cfg.learning_rate,
            effective_weight_decay(cfg),
        )?;
        let (updates, warmup) = schedule_updates(cfg.steps, accum, cfg.lr_warmup_steps);
        let mut accumulated = None;
        let mut update = 0;
        let mut steps_run = 0;
        let mut last_loss = 0.0;
        let time_ids = canvas_time_ids(device, &canvas_sizes, dtype)?;
        // sc-2127: which cached (item, bucket) latent each step trains on (round-robin over items
        // for a single bucket — the pre-bucket order; a seeded per-epoch shuffle otherwise).
        let sample_order =
            BucketSchedule::new(cache.len() / edges.len(), &cfg.training_buckets(), cfg.seed);
        let mae = matches!(cfg.loss_type.to_ascii_lowercase().as_str(), "mae" | "l1");
        let stem = file_stem(&req.file_name).to_string();
        let budget = flow_match::device_training_budget_bytes(device, LABEL);
        let aux_bytes = perceptual_footprint_bytes(cfg, req.items.len());
        let residency_plan = unet.block_residency_plan(cfg, aux_bytes, Some(budget))?;
        let residency = residency_plan.residency;
        if residency.is_streamed() {
            unet.offload_blocks_to_host()?;
        }
        // Epic 2123 E8: references per (item, bucket) entry once (the cached latent is already
        // TAESDXL's NCHW input), the alternation over the schedule's windows.
        // sc-24832: the job's subject masks (restricted normal loss) reach every reference,
        // cropped like the image and resampled onto its decoded size.
        let mut perceptual = perceptual;
        if let Some(path) = perceptual.as_mut() {
            path.attach_subject_masks(gen_core_train::subject_mask::PerceptualSubjectMasks::load(
                "kolors trainer",
                &req.items,
                cfg,
                edges.len(),
                canvas_crop,
            )?);
        }
        let mut aux_driver = match perceptual {
            Some(path) => Some(AuxDriver::prepare(
                path,
                cache.len(),
                |i| Ok(cache[i].0.clone()),
                &sample_order,
                accum,
                &req.cancel,
            )?),
            None => None,
        };

        for step in 1..=cfg.steps {
            if req.cancel.is_cancelled() {
                break;
            }
            candle_gen::train::profile::cohort_begin_step(device)?;
            let sample = step_sample(aux_driver.as_mut(), step, &sample_order);
            let index = sample.entry;
            let (x0, context, pooled, mask_weight) = &cache[index];
            let step_time_ids = &time_ids[index];
            let mut rng = StdRng::seed_from_u64(cfg.seed.wrapping_add(step as u64));
            let timestep = rng.random_range(0..NUM_TRAIN_TIMESTEPS);
            let noise = sample_noise(x0.dims(), noise_seed(cfg.seed, step), device)?;
            let (timestep, aux) = plan_timestep(&sample, timestep)?;
            let projected = uncached_context_projection
                .as_ref()
                .map(|projection| {
                    __model_proof_output!(projection.forward(&context.to_dtype(dtype)?))
                })
                .transpose()?;
            let projected = projected.as_ref().unwrap_or(context);
            let (losses, grads) = if cfg.gradient_checkpointing || residency.is_streamed() {
                let (losses, grads, _) = kolors_step_checkpointed(
                    &unet,
                    &schedule,
                    x0,
                    projected,
                    pooled,
                    step_time_ids,
                    timestep,
                    &noise,
                    mask_weight.as_ref(),
                    mae,
                    dtype,
                    aux.as_ref(),
                    residency,
                    &set.vars,
                )?;
                (losses, grads)
            } else {
                kolors_step(
                    &unet,
                    &schedule,
                    x0,
                    projected,
                    pooled,
                    step_time_ids,
                    timestep,
                    &noise,
                    mask_weight.as_ref(),
                    mae,
                    dtype,
                    aux.as_ref(),
                )?
            };
            last_loss = losses.total;
            accumulate_grads(&mut accumulated, grads, &set.vars)?;
            steps_run = step;

            if step % accum == 0 || step == cfg.steps {
                optimizer.set_lr_scaled(lr_multiplier(cfg.lr_scheduler, update, updates, warmup));
                let mut grads = accumulated
                    .take()
                    .expect("an update has accumulated gradients");
                let divisor = accumulation_divisor(step, accum);
                scale_grads(&mut grads, &set.vars, 1.0 / divisor as f64)?;
                // Epic 2123 (sc-24827): clip → gradient noise → step → weight noise.
                candle_gen::train::profile::cohort_before_update(&grads, &set.vars)?;
                adapter_optimizer_step(&mut optimizer, &mut grads, &set, cfg, update, cfg.seed)?;
                candle_gen::train::profile::cohort_after_update();
                update += 1;
            }
            candle_gen::train::profile::cohort_end_step(device, last_loss, &set.vars, "kolors")?;
            on_progress(TrainingProgress::Training {
                step,
                total: cfg.steps,
                loss: last_loss,
            });
            if cfg.save_every > 0 && step % cfg.save_every == 0 && step != cfg.steps {
                std::fs::create_dir_all(&req.output_dir).map_err(|e| {
                    CandleError::Msg(format!("create {}: {e}", req.output_dir.display()))
                })?;
                save_adapter(&set, &req.output_dir.join(checkpoint_filename(&stem, step)))?;
                on_progress(TrainingProgress::Checkpoint { step });
            }
        }
        if steps_run == 0 {
            return Err(CandleError::Canceled);
        }
        on_progress(TrainingProgress::Saving);
        std::fs::create_dir_all(&req.output_dir)
            .map_err(|e| CandleError::Msg(format!("create {}: {e}", req.output_dir.display())))?;
        let adapter_path = req.output_dir.join(&req.file_name);
        save_adapter(&set, &adapter_path)?;
        Ok(TrainingOutput {
            adapter_path,
            steps: steps_run,
            final_loss: last_loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use candle_gen::candle_core::Device;
    use candle_gen::gen_core::runtime::CancelFlag;
    use candle_gen::gen_core::train::{TrainingConfig, TrainingItem};

    use super::*;

    #[test]
    fn production_profile_binds_exact_cuda_descriptor() {
        use candle_gen::train::policy::{JobTrainingPolicy, TrainingProfile};

        let req = TrainingRequest {
            items: Vec::new(),
            config: TrainingConfig::default(),
            output_dir: PathBuf::from("unused-policy-output"),
            file_name: "adapter.safetensors".into(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };
        let id = trainer_descriptor().id;
        assert_eq!(
            JobTrainingPolicy::resolve(id, true, &req)
                .unwrap()
                .profile(),
            TrainingProfile::WithoutE3
        );
        assert_eq!(
            JobTrainingPolicy::resolve(id, false, &req)
                .unwrap()
                .profile(),
            TrainingProfile::Current
        );
    }

    struct SentinelChatGlm<'a> {
        called: &'a Cell<bool>,
    }

    impl CaptionEncoder for SentinelChatGlm<'_> {
        fn encode(&self, caption: &str) -> Result<(Tensor, Tensor)> {
            assert_eq!(caption, "ChatGLM conditioning");
            self.called.set(true);
            Ok((
                Tensor::new(&[[[7.0f32]]], &Device::Cpu)?,
                Tensor::new(&[[11.0f32]], &Device::Cpu)?,
            ))
        }
    }

    #[test]
    fn training_caption_route_is_chatglm_conditioning_not_sdxl_clip() {
        let called = Cell::new(false);
        let (context, pooled) =
            cache_caption(&SentinelChatGlm { called: &called }, "ChatGLM conditioning").unwrap();
        assert!(called.get());
        assert_eq!(context.to_vec3::<f32>().unwrap(), vec![vec![vec![7.0]]]);
        assert_eq!(pooled.to_vec2::<f32>().unwrap(), vec![vec![11.0]]);
        let _: fn(&ChatGlmCaptionEncoder, &str) -> Result<(Tensor, Tensor)> =
            <ChatGlmCaptionEncoder as CaptionEncoder>::encode;
    }

    #[test]
    fn kolors_ddpm_uses_direct_1100_step_alpha_index() {
        let schedule = AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END);
        let x0 = Tensor::new(&[2.0f32], &Device::Cpu).unwrap();
        let noise = Tensor::new(&[3.0f32], &Device::Cpu).unwrap();
        let t = 1099;
        let got = ddpm_noise(&schedule, &x0, &noise, t)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()[0];
        let alpha = schedule.alphas_cumprod[t];
        let expected = alpha.sqrt() * 2.0 + (1.0 - alpha).sqrt() * 3.0;
        assert!((got - expected).abs() < 1e-6);
    }

    /// sc-24828: the ε loss honours the subject-mask weight — an all-ones map is the unweighted
    /// loss, an all-zero map zeroes the loss and the prediction's gradient — and the trainer
    /// declares the technique.
    #[test]
    fn epsilon_loss_applies_the_subject_mask_weight() {
        use candle_gen::candle_core::Var;
        let dev = Device::Cpu;
        let shape = [1usize, 4, 2, 2];
        let pred = Var::from_tensor(&Tensor::randn(0f32, 1f32, &shape, &dev).unwrap()).unwrap();
        let noise = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let map = |w: &[f32]| {
            candle_gen::train::flow_match::subject_mask_weight(w, 2, 2, &shape, &dev).unwrap()
        };
        let loss = |w: Option<&Tensor>| epsilon_loss(pred.as_tensor(), &noise, w, false).unwrap();
        let plain = loss(None).to_scalar::<f32>().unwrap();
        let ones = loss(Some(&map(&[1.0; 4]))).to_scalar::<f32>().unwrap();
        assert!((ones - plain).abs() < 1e-6);
        let zero = loss(Some(&map(&[0.0; 4])));
        assert_eq!(zero.to_scalar::<f32>().unwrap(), 0.0);
        let g = zero.backward().unwrap();
        let g = g.get(pred.as_tensor()).unwrap().flatten_all().unwrap();
        assert!(g.to_vec1::<f32>().unwrap().iter().all(|x| *x == 0.0));
        let half = loss(Some(&map(&[1.0, 0.0, 1.0, 0.0])))
            .to_scalar::<f32>()
            .unwrap();
        assert!(half > 0.0 && half < plain);
        assert!(trainer_descriptor().techniques.subject_mask_loss);
    }

    /// sc-2127: the trainer declares buckets, every cache entry gets the `time_ids` of its own
    /// canvas — `(h, w, 0, 0, h, w)` in (height, width) order, so a portrait names its tall side
    /// first — and the item-major cache index a step samples maps (`index % n_buckets`) to the
    /// bucket the schedule chose, so the micro-conditioning never names a size the latent does not
    /// have.
    #[test]
    fn each_entry_conditions_on_its_own_canvas() {
        use candle_gen::gen_core::ResolutionBucket;
        use gen_core_train::subject_mask::CropBox;
        assert!(trainer_descriptor().techniques.resolution_buckets);
        let edges = [512u32, 1024];
        // A 1365×2048 portrait at both edges: 32-strided, aspect kept, area within edge².
        let sizes: Vec<(u32, u32)> = edges
            .iter()
            .map(|&edge| {
                gen_core_train::canvas::training_canvas(
                    (1365, 2048),
                    edge,
                    CANVAS_STRIDE,
                    CANVAS_MAX_SIDE,
                )
                .size()
            })
            .collect();
        assert_eq!(sizes, vec![(416, 608), (832, 1248)]);
        let rows = canvas_time_ids(&Device::Cpu, &sizes, DType::F32).unwrap();
        assert_eq!(rows.len(), 2);
        for (row, (w, h)) in rows.iter().zip(sizes) {
            let (w, h) = (w as f32, h as f32);
            assert_eq!(
                row.to_vec2::<f32>().unwrap(),
                vec![vec![h, w, 0.0, 0.0, h, w]]
            );
        }
        // Never upscaled: a 640×960 source at edge 1024 trains (and conditions) at its own size.
        let small = gen_core_train::canvas::training_canvas(
            (640, 960),
            1024,
            CANVAS_STRIDE,
            CANVAS_MAX_SIDE,
        );
        assert_eq!(small.size(), (640, 960));
        assert_eq!(small.crop, CropBox::full(640, 960));
        let buckets = [
            ResolutionBucket {
                resolution: 512,
                repeats: 4,
            },
            ResolutionBucket {
                resolution: 1024,
                repeats: 1,
            },
        ];
        let order = BucketSchedule::new(3, &buckets, 9);
        for k in 0..60 {
            assert_eq!(
                order.cache_index(k) % edges.len(),
                order.sample(k).1,
                "k {k}"
            );
        }
    }

    /// sc-24828 × sc-2127: with masked loss on and two buckets, each cached latent carries a weight
    /// of ITS OWN shape (built on that bucket's aspect-keeping grid), and the masked-out region is
    /// zero — the whole frame is kept, so the subject (the left half) stays the left half.
    #[test]
    fn subject_mask_weight_follows_each_buckets_latent() {
        use candle_gen::candle_core::IndexOp;
        use candle_gen::gen_core::SubjectMaskLoss;
        let dir = tempfile::tempdir().unwrap();
        // 192×128 (3:2) image; the subject is its left half (x < 96).
        let image_path = dir.path().join("img.png");
        image::RgbImage::from_pixel(192, 128, image::Rgb([128, 64, 32]))
            .save(&image_path)
            .unwrap();
        let mask_path = dir.path().join("mask.png");
        image::GrayImage::from_fn(192, 128, |x, _| image::Luma([if x < 96 { 255 } else { 0 }]))
            .save(&mask_path)
            .unwrap();
        let item = TrainingItem {
            image_path,
            caption: String::new(),
            control_image_path: None,
            model_options: Default::default(),
            reference_image_paths: Vec::new(),
            subject_mask_path: Some(mask_path),
        };
        let cfg = SubjectMaskLoss {
            background_weight: 0.0,
            subject_weight: 1.0,
        };
        let mask = PreparedSubjectMask::load("t", &item, &cfg).unwrap();
        let dev = Device::Cpu;
        // A stand-in /8 encoder: `[1, 3, h, w]` → `[1, 3, h/8, w/8]`.
        let encode = |img: &Tensor| Ok(img.avg_pool2d(8)?);
        let entries =
            encode_item_buckets(&item.image_path, &[64, 128], Some(&mask), &dev, encode).unwrap();
        assert_eq!(entries.len(), 2);
        // Edge 64 → 64×32 canvas (8×4 latent); edge 128 → 128×96 (16×12): landscape, 32-strided.
        for ((x0, w, size), (gw, gh)) in entries.iter().zip([(8usize, 4usize), (16, 12)]) {
            assert_eq!(x0.dims(), &[1, 3, gh, gw]);
            assert_eq!(*size, (gw as u32 * 8, gh as u32 * 8));
            let w = w.as_ref().expect("masked loss is on");
            assert_eq!(w.dims(), x0.dims(), "bucket {gw}x{gh}: weight shape");
            let rows = w.i((0, 0)).unwrap().to_vec2::<f32>().unwrap();
            for row in rows {
                for (x, v) in row.into_iter().enumerate() {
                    let want = if x < gw / 2 { 1.0 } else { 0.0 };
                    assert_eq!(v, want, "bucket {gw}x{gh}: column {x}");
                }
            }
        }
        let off = encode_item_buckets(&item.image_path, &[64, 128], None, &dev, encode).unwrap();
        assert!(off.iter().all(|(_, w, _)| w.is_none()));
    }

    #[test]
    fn nondivisible_accumulation_tail_uses_its_actual_micro_count() {
        assert_eq!(accumulation_divisor(4, 4), 4);
        assert_eq!(accumulation_divisor(5, 4), 1);
        assert_eq!(accumulation_divisor(7, 4), 3);
    }

    #[test]
    fn validate_rejects_per_item_control_or_source_images() {
        let request = |control_image_path| TrainingRequest {
            items: vec![TrainingItem {
                image_path: "/image.png".into(),
                caption: "caption".into(),
                control_image_path,
                model_options: Default::default(),
                reference_image_paths: Vec::new(),
                subject_mask_path: None,
            }],
            config: TrainingConfig::default(),
            output_dir: "/out".into(),
            file_name: "adapter.safetensors".into(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };
        assert!(validate_request(&request(None)).is_ok());
        assert!(validate_request(&request(Some("/control.png".into()))).is_err());
    }

    /// Epic 2123 depth anchoring (sc-24830) on the candle Kolors trainer: a tiny add-embedding
    /// SDXL-family UNet + a random-init tiny 4-channel decoder + tiny DA2, through [`kolors_step`].
    mod depth_anchoring {
        use super::*;
        use candle_gen::candle_core::Var;
        use candle_gen::candle_nn::{VarBuilder, VarMap};
        use candle_gen::gen_core::train::{AuxLossSchedule, DepthModelSize, TrainingConfig};
        use candle_gen_sdxl::{BlockConfig, UNet2DConditionModelConfig};

        fn schedule() -> AuxLossSchedule {
            AuxLossSchedule {
                weight: 0.5,
                t_min: 0.6,
                t_max: 0.9,
                every_n: 2,
            }
        }

        struct Fixture {
            unet: UNet2DConditionModel,
            vars: Vec<Var>,
            alphas: AlphaSchedule,
            x0: Tensor,
            projected: Tensor,
            pooled: Tensor,
            time_ids: Tensor,
            noise: Tensor,
        }

        /// A tiny Kolors-shaped UNet: the SDXL-family blocks + `add_embedding` over
        /// `cat[pooled(16), add_time_proj(time_ids)(6 × 8)]`.
        fn fixture() -> Fixture {
            let dev = Device::Cpu;
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let cfg = UNet2DConditionModelConfig {
                blocks: vec![
                    BlockConfig {
                        out_channels: 32,
                        use_cross_attn: Some(1),
                        attention_head_dim: 8,
                    },
                    BlockConfig {
                        out_channels: 64,
                        use_cross_attn: None,
                        attention_head_dim: 8,
                    },
                ],
                center_input_sample: false,
                cross_attention_dim: 64,
                downsample_padding: 1,
                flip_sin_to_cos: true,
                freq_shift: 0.,
                layers_per_block: 1,
                mid_block_scale_factor: 1.,
                norm_eps: 1e-5,
                norm_num_groups: 32,
                use_linear_projection: false,
            };
            let mut unet = UNet2DConditionModel::new(vb.clone(), 4, 4, false, cfg.clone())
                .unwrap()
                .with_add_embedding(vb, 8, 16 + 6 * 8)
                .unwrap();
            let paths: Vec<String> = unet
                .lora_target_paths()
                .unwrap()
                .into_iter()
                .filter(|p| {
                    SDXL_ATTN_TARGETS
                        .iter()
                        .any(|s| p.ends_with(&format!(".{s}")))
                })
                .collect();
            assert!(!paths.is_empty());
            // Deterministic: candle's CPU `randn` / VarMap init draw from an unseeded thread RNG, so
            // every random-init weight is redrawn from a seeded normal (constant inits — norm
            // scales, zero biases — are already deterministic and kept). Unseeded, the aux-only
            // gradient assertion failed ~1 run in 15.
            let seeded = |dims: &[usize], seed: u64, std: f32| {
                (sample_noise(dims, seed, &dev).unwrap() * f64::from(std)).unwrap()
            };
            {
                let data = candle_gen::lock_recover(vm.data());
                let mut names: Vec<&String> = data.keys().collect();
                names.sort();
                for (i, name) in names.into_iter().enumerate() {
                    let v = &data[name];
                    let t = v.as_tensor();
                    let flat = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    if flat.iter().all(|x| *x == flat[0]) {
                        continue;
                    }
                    let dims = t.dims().to_vec();
                    let fan_in = if dims.len() > 1 {
                        flat.len() / dims[0]
                    } else {
                        flat.len()
                    };
                    v.set(&seeded(
                        &dims,
                        1000 + i as u64,
                        (fan_in as f32).sqrt().recip(),
                    ))
                    .unwrap();
                }
            }
            let weights = vm
                .data()
                .lock()
                .unwrap()
                .iter()
                .map(|(name, value)| (name.clone(), value.as_tensor().detach()))
                .collect();
            let vb = VarBuilder::from_tensors(weights, DType::F32, &dev);
            let mut unet = UNet2DConditionModel::new(vb.clone(), 4, 4, false, cfg)
                .unwrap()
                .with_add_embedding(vb, 8, 16 + 6 * 8)
                .unwrap();
            let set = build_lora_targets(&mut unet, &paths, 4, 8.0, 7, &dev).unwrap();
            for (i, v) in set.vars.iter().enumerate() {
                v.set(&seeded(v.as_tensor().dims(), 100 + i as u64, 0.02))
                    .unwrap();
            }
            Fixture {
                unet,
                vars: set.vars,
                alphas: AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END),
                x0: seeded(&[1, 4, 8, 8], 1, 1.0),
                projected: seeded(&[1, 7, 64], 2, 1.0),
                pooled: seeded(&[1, 16], 3, 1.0),
                time_ids: build_time_ids(&dev, 1, 64, 64).unwrap(),
                noise: seeded(&[1, 4, 8, 8], 4, 1.0),
            }
        }

        /// Step 1 = diffusion step, step 2 = the item's 2nd window ⇒ aux-only.
        fn driver(f: &Fixture) -> (AuxDriver, BucketSchedule) {
            let path = candle_gen_perceptual::testing::tiny_depth_path(4, schedule(), &Device::Cpu)
                .unwrap();
            let sched = BucketSchedule::new(1, &[], 3);
            let x0 = f.x0.clone();
            let d = AuxDriver::prepare(path, 1, |_| Ok(x0.clone()), &sched, 1, &Default::default())
                .unwrap();
            (d, sched)
        }

        fn run(f: &Fixture, t: usize, aux: Option<&AuxStep<'_>>) -> (StepLosses, GradStore) {
            kolors_step(
                &f.unet,
                &f.alphas,
                &f.x0,
                &f.projected,
                &f.pooled,
                &f.time_ids,
                t,
                &f.noise,
                None,
                false,
                DType::F32,
                aux,
            )
            .unwrap()
        }

        fn grad_bits(g: &GradStore, v: &Var) -> Vec<u32> {
            g.get(v.as_tensor())
                .map(|t| {
                    t.flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect()
                })
                .unwrap_or_default()
        }

        /// The ε recovery uses the noising ᾱ (`alphas_cumprod[t]` of the 1100-step schedule): with
        /// ε = the true noise it returns x0; the level ↔ timestep mapping round-trips. Mutation:
        /// drop the `.round()` in `timestep_at` ⇒ red.
        #[test]
        fn epsilon_recovery_uses_the_noising_alpha_bar() {
            let f = fixture();
            for t in [10usize, 550, 1090] {
                let noisy = ddpm_noise(&f.alphas, &f.x0, &f.noise, t).unwrap();
                let rec = Parameterization::Epsilon {
                    alpha_bar: f.alphas.alphas_cumprod[t],
                }
                .recover_x0(&noisy, &f.noise)
                .unwrap();
                let err = (rec - &f.x0)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert!(err < 1e-3, "t={t}: x0 recovery error {err}");
                assert_eq!(timestep_at(noise_level_of(t)), t);
            }
            // Half-way rounds to the nearer index (0.5 · (T − 1) ends in .5).
            assert_eq!(timestep_at(0.5), 550);
        }

        /// (a)/(b): the diffusion step has no aux term; the aux-only step has no diffusion term,
        /// total == aux and a nonzero finite LoRA B gradient; the loop's timestep is the remapped
        /// one. Mutations: compute the diffusion term unconditionally ⇒ red; return the sampled `t`
        /// from `plan_timestep` on an aux step ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_only_step_trains_the_adapter_through_depth_alone() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let (t1, s1) = plan_timestep(&d.sample(1, &sched), 300).unwrap();
            let s1 = s1.unwrap();
            assert_eq!(t1, 300);
            assert!(s1.diffusion() && !s1.has_aux());
            let (l, _) = run(&f, t1, Some(&s1));
            assert!(l.diffusion.is_some() && l.aux.is_none(), "{l:?}");
            assert_eq!(l.total, l.diffusion.unwrap());
            let (t2, s2) = plan_timestep(&d.sample(2, &sched), 300).unwrap();
            let s2 = s2.unwrap();
            assert!(!s2.diffusion() && s2.has_aux());
            assert!((659..=990).contains(&t2), "remapped into the window: {t2}");
            let (l, g) = run(&f, t2, Some(&s2));
            assert!(l.diffusion.is_none(), "{l:?}");
            let aux = l.aux.expect("aux term");
            assert!(aux.is_finite() && aux > 0.0, "{aux}");
            assert_eq!(l.total, aux);
            let mut nonzero_b = false;
            for (i, v) in f.vars.iter().enumerate() {
                let gv: Vec<f32> = grad_bits(&g, v).into_iter().map(f32::from_bits).collect();
                assert!(gv.iter().all(|x| x.is_finite()), "var {i}");
                nonzero_b |= i % 2 == 1 && gv.iter().any(|x| *x != 0.0);
            }
            assert!(nonzero_b, "no LoRA B gradient from the depth term");
            assert_eq!(plan_timestep(&StepSample::plain(0, 0), 300).unwrap().0, 300);

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::aux_only_step_trains_the_adapter_through_depth_alone");
        }

        /// Epic 2123 E8: a step the alternation claims for a loss that skips the image (no usable
        /// reference) is reverted to diffusion by `StepPlan::without_skipped` — and still trains at the
        /// plan's remapped level, never the raw sampled one. Mutation: guard the remap on
        /// `!a.diffusion()` (the pre-fix code) ⇒ the reverted step trains at the raw level ⇒ red.
        #[test]
        fn a_reverted_aux_step_trains_at_the_remapped_level() {
            let path = candle_gen_perceptual::testing::skipping_path(AuxLossSchedule {
                weight: 0.5,
                t_min: 0.6,
                t_max: 0.9,
                every_n: 2,
            })
            .unwrap();
            let sched = BucketSchedule::new(1, &[], 3);
            let clean = Tensor::zeros((1, 4, 2, 2), DType::F32, &Device::Cpu).unwrap();
            let mut d = AuxDriver::prepare(
                path,
                1,
                |_| Ok(clean.clone()),
                &sched,
                1,
                &Default::default(),
            )
            .unwrap();
            let _ = d.sample(1, &sched);
            let (got, aux) = plan_timestep(&d.sample(2, &sched), 100).unwrap();
            let aux = aux.expect("a perceptual path plans the step");
            assert!(
                aux.diffusion() && !aux.has_aux(),
                "reverted to a diffusion step"
            );
            assert_eq!(got, timestep_at(aux.noise_level()));
            assert_ne!(got, 100, "the remapped level, not the sampled one");
        }

        /// The aux term is the depth loss of THE trainer's x0 estimate times the ε gain
        /// `min(1, √ᾱ/√(1−ᾱ))` (sc-2124): recomputed independently from the model output with the
        /// trainer's parameterisation, it matches the step's aux value at a high-σ timestep (gain
        /// < 1), and every adapter gradient is the ungained term's gradient times the gain. Mutations: recover with `alphas_cumprod[timestep - 1]` in `kolors_step` ⇒ red; drop
        /// the gain (`aux_loss` instead of `aux_loss_gained`) ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_term_is_the_gained_depth_loss_of_the_recovered_x0() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let _ = d.sample(1, &sched);
            let s2 = d.sample(2, &sched).plan(0.5).unwrap().unwrap();
            let t = timestep_at(s2.noise_level());
            let (l, g) = run(&f, t, Some(&s2));
            let noisy = ddpm_noise(&f.alphas, &f.x0, &f.noise, t).unwrap();
            let eps = f
                .unet
                .forward_instantid(
                    &noisy,
                    t as f64,
                    &f.projected,
                    &f.pooled,
                    &f.time_ids,
                    None,
                    None,
                )
                .unwrap();
            let ab = f.alphas.alphas_cumprod[t] as f64;
            let x0 = ((&noisy - (eps * (1.0 - ab).sqrt()).unwrap()).unwrap() / ab.sqrt()).unwrap();
            let gain = (ab.sqrt() / (1.0 - ab).sqrt()).min(1.0) as f32;
            assert!(gain < 0.9, "t={t}: a high-σ step (σ_ve > 1), gain {gain}");
            let ungained = s2.aux_loss(&x0).unwrap().unwrap();
            let want = ungained.to_scalar::<f32>().unwrap() * gain;
            let got = l.aux.unwrap();
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{got} vs {want}"
            );
            // The gradient reaching the adapter is the ungained one scaled by the gain (to f32
            // accumulation-order noise: 1e-3 of the largest gradient entry across the adapter).
            let g_ungained = ungained.backward().unwrap();
            let floats = |g: &GradStore, v: &Var| -> Vec<f32> {
                grad_bits(g, v).into_iter().map(f32::from_bits).collect()
            };
            let scale = f
                .vars
                .iter()
                .flat_map(|v| floats(&g_ungained, v))
                .fold(0f32, |m, y| m.max(y.abs()))
                * gain;
            assert!(scale > 0.0, "no nonzero aux gradient to compare");
            let mut checked = 0;
            for (i, v) in f.vars.iter().enumerate() {
                let (a, b) = (floats(&g, v), floats(&g_ungained, v));
                assert_eq!(a.len(), b.len(), "var {i}");
                for (x, y) in a.iter().zip(&b) {
                    let want = y * gain;
                    assert!((x - want).abs() <= 1e-3 * scale, "var {i}: {x} vs {want}");
                    checked += usize::from(want.abs() > 0.1 * scale);
                }
            }
            assert!(checked > 0, "no material aux gradient to compare");

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::aux_term_is_the_gained_depth_loss_of_the_recovered_x0");
        }

        /// (c) Depth off is bit-identical to the pre-epic-2123 step body (reproduced verbatim).
        /// Mutation: perturb the `None` combine ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn depth_off_is_bit_identical_to_the_legacy_step() {
            let mut f = fixture();
            let (l, g) = run(&f, 500, None);
            assert_eq!((l.diffusion, l.aux), (Some(l.total), None));
            assert!(
                f.unet
                    .training_preparation_bytes(&[f.projected.clone()])
                    .unwrap()
                    > 0
            );
            f.unet.prepare_training(&[f.projected.clone()]).unwrap();
            let (prepared, prepared_grads) = run(&f, 500, None);
            assert!(
                (prepared.total - l.total).abs() < 1e-4,
                "Kolors prepared KV loss"
            );
            for var in &f.vars {
                let a = g.get(var.as_tensor()).unwrap();
                let b = prepared_grads.get(var.as_tensor()).unwrap();
                let error = (a - b)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert!(error < 1e-4, "Kolors prepared/fused gradient {error}");
            }
            let noisy = ddpm_noise(&f.alphas, &f.x0, &f.noise, 500).unwrap();
            let prediction = f
                .unet
                .forward_instantid(
                    &noisy,
                    500.0,
                    &f.projected,
                    &f.pooled,
                    &f.time_ids,
                    None,
                    None,
                )
                .unwrap();
            let loss = epsilon_loss(&prediction, &f.noise, None, false).unwrap();
            let legacy = loss.to_scalar::<f32>().unwrap();
            let lg = loss.backward().unwrap();
            assert_eq!(prepared.total.to_bits(), legacy.to_bits());
            for v in &f.vars {
                assert_eq!(grad_bits(&prepared_grads, v), grad_bits(&lg, v));
            }

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::depth_off_is_bit_identical_to_the_legacy_step");
        }

        fn depth_on() -> TrainingConfig {
            let mut cfg = TrainingConfig::default();
            cfg.depth_anchoring.schedule = schedule();
            cfg
        }

        /// (d) E7: footprint 0 off, larger for Large DA2; the preflight refuses between base and
        /// base + aux (Kolors has only the dense path; checkpointing is refused by `validate`).
        /// Mutation: skip the guard ⇒ red.
        #[test]
        fn preflight_counts_the_perceptual_models() {
            assert_eq!(perceptual_footprint_bytes(&TrainingConfig::default(), 4), 0);
            let mut cfg = depth_on();
            let small = perceptual_footprint_bytes(&cfg, 4);
            assert!(small > 0);
            cfg.depth_anchoring.model_size = DepthModelSize::Large;
            assert!(perceptual_footprint_bytes(&cfg, 4) > small);
            cfg.depth_anchoring.model_size = DepthModelSize::Small;
            let tmp = tempfile::tempdir().unwrap();
            let udir = tmp.path().join("unet");
            std::fs::create_dir_all(&udir).unwrap();
            std::fs::write(udir.join("m.safetensors"), vec![0u8; 4096]).unwrap();
            let base = 4096u64;
            assert!(aux_memory_preflight(tmp.path(), &TrainingConfig::default(), 4, 1).is_ok());
            assert!(aux_memory_preflight(tmp.path(), &cfg, 4, base + small).is_ok());
            let e = aux_memory_preflight(tmp.path(), &cfg, 4, base + small - 1)
                .unwrap_err()
                .to_string();
            assert!(e.contains("perceptual"), "{e}");
        }

        /// (e) The descriptor declares depth anchoring; depth off builds no path; a missing decoder
        /// dir names TAESDXL. Mutation: `depth_anchoring: false` ⇒ red.
        #[test]
        fn descriptor_and_loader_errors() {
            assert!(trainer_descriptor().techniques.depth_anchoring);
            let dev = Device::Cpu;
            assert!(load_perceptual_path(&TrainingConfig::default(), &dev)
                .unwrap()
                .is_none());
            let tmp = tempfile::tempdir().unwrap();
            let mut cfg = depth_on();
            cfg.depth_anchoring.model_dir = Some(tmp.path().join("da2"));
            let e = load_perceptual_path(&cfg, &dev).err().unwrap().to_string();
            assert!(e.contains("TAESDXL"), "{e}");
            cfg.perceptual_decoder_dir = Some(tmp.path().join("no-taesdxl"));
            let e = load_perceptual_path(&cfg, &dev).err().unwrap().to_string();
            assert!(e.contains("TAESDXL"), "{e}");
        }
    }

    mod block_swap_tests {
        use super::*;
        use candle_gen::candle_nn::{VarBuilder, VarMap};
        use candle_gen::gen_core::TrainerBlockResidency;
        use candle_gen_sdxl::{BlockConfig, UNet2DConditionModelConfig};
        use gen_core_train::block_residency::{
            ResolvedBlockResidency, MODEL_OPTION_OPTIMIZED_COMPOSITION,
        };

        fn tiny_kolors_unet(vb: VarBuilder) -> UNet2DConditionModel {
            let cfg = UNet2DConditionModelConfig {
                center_input_sample: false,
                flip_sin_to_cos: true,
                freq_shift: 0.,
                blocks: vec![
                    BlockConfig {
                        out_channels: 32,
                        use_cross_attn: None,
                        attention_head_dim: 4,
                    },
                    BlockConfig {
                        out_channels: 64,
                        use_cross_attn: Some(1),
                        attention_head_dim: 4,
                    },
                ],
                layers_per_block: 1,
                downsample_padding: 1,
                mid_block_scale_factor: 1.,
                norm_num_groups: 32,
                norm_eps: 1e-5,
                cross_attention_dim: 16,
                use_linear_projection: true,
            };
            // Kolors micro-conditioning: pooled(16) + 6 * add_time_dim(4) = 40.
            UNet2DConditionModel::new(vb.clone(), 4, 4, false, cfg)
                .unwrap()
                .with_add_embedding(vb, 4, 40)
                .unwrap()
        }

        #[test]
        fn block_residency_planner_accounts_for_kolors_1_block_plus_trunk() {
            let dev = Device::Cpu;
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let unet = tiny_kolors_unet(vb);
            let trunk = unet.trunk_weight_bytes();
            assert!(trunk > 0);

            let mut cfg = TrainingConfig {
                gradient_checkpointing: true,
                block_residency: TrainerBlockResidency::Auto,
                ..Default::default()
            };
            let resident = unet
                .block_residency_plan(&cfg, 1024, Some(100_000_000))
                .unwrap();
            assert_eq!(resident.residency, ResolvedBlockResidency::Resident);
            assert_eq!(resident.window_blocks, unet.num_swappable_blocks());

            let tight = resident.resident_estimated_device_bytes.saturating_sub(1);
            let auto_streamed = unet.block_residency_plan(&cfg, 1024, Some(tight)).unwrap();
            assert_eq!(
                auto_streamed.residency,
                ResolvedBlockResidency::Streamed1Block
            );
            assert_eq!(auto_streamed.window_blocks, 1);
            assert_eq!(
                auto_streamed.peak_device_weight_bytes,
                trunk + auto_streamed.max_block_weight_bytes
            );

            cfg.model_options.insert(
                MODEL_OPTION_OPTIMIZED_COMPOSITION.into(),
                serde_json::Value::Bool(true),
            );
            let opt_streamed = unet
                .block_residency_plan(&cfg, 1024, Some(100_000_000))
                .unwrap();
            assert_eq!(
                opt_streamed.residency,
                ResolvedBlockResidency::Streamed1Block
            );
            assert_eq!(
                opt_streamed.peak_device_weight_bytes,
                trunk + opt_streamed.max_block_weight_bytes
            );
        }

        #[test]
        #[ignore = "model inference; explicit model-proof workflow"]
        fn streamed_1_block_matches_resident_checkpointed_grads() {
            let dev = Device::Cpu;
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let mut resident = tiny_kolors_unet(vb.clone());
            let mut streamed = tiny_kolors_unet(vb);

            let paths: Vec<String> = resident
                .lora_target_paths()
                .unwrap()
                .into_iter()
                .filter(|p| {
                    SDXL_ATTN_TARGETS
                        .iter()
                        .any(|s| p.ends_with(&format!(".{s}")))
                })
                .collect();
            let set_res = build_lora_targets(&mut resident, &paths, 4, 4.0, 42, &dev).unwrap();
            let set_str = build_lora_targets(&mut streamed, &paths, 4, 4.0, 42, &dev).unwrap();
            streamed.offload_blocks_to_host().unwrap();

            let schedule = AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END);
            let x0 = Tensor::randn(0f32, 0.5, (1, 4, 8, 8), &dev).unwrap();
            let noise = Tensor::randn(0f32, 0.5, (1, 4, 8, 8), &dev).unwrap();
            let projected = Tensor::randn(0f32, 0.5, (1, 4, 16), &dev).unwrap();
            let pooled = Tensor::randn(0f32, 0.5, (1, 16), &dev).unwrap();
            let time_ids =
                Tensor::from_vec(vec![64.0f32, 64.0, 0.0, 0.0, 64.0, 64.0], (1, 6), &dev).unwrap();

            let (loss_res, grads_res, diag_res) = kolors_step_checkpointed(
                &resident,
                &schedule,
                &x0,
                &projected,
                &pooled,
                &time_ids,
                300,
                &noise,
                None,
                false,
                DType::F32,
                None,
                ResolvedBlockResidency::Resident,
                &set_res.vars,
            )
            .unwrap();
            assert_eq!(diag_res.block_stages, 0);

            let (loss_str, grads_str, diag_str) = kolors_step_checkpointed(
                &streamed,
                &schedule,
                &x0,
                &projected,
                &pooled,
                &time_ids,
                300,
                &noise,
                None,
                false,
                DType::F32,
                None,
                ResolvedBlockResidency::Streamed1Block,
                &set_str.vars,
            )
            .unwrap();
            assert_eq!(diag_str.peak_live_blocks, 1);
            assert_eq!(diag_str.block_stages, 2 * streamed.num_swappable_blocks());
            assert_eq!(diag_str.teardown_syncs, 1);
            assert!(
                (loss_res.total - loss_str.total).abs() <= 1e-5,
                "loss mismatch: resident={} streamed={}",
                loss_res.total,
                loss_str.total
            );
            for ((name, vr), (_, vs)) in set_res.named_vars().into_iter().zip(set_str.named_vars())
            {
                let gr = grads_res
                    .get(vr.as_tensor())
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let gs = grads_str
                    .get(vs.as_tensor())
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_diff = gr
                    .iter()
                    .zip(&gs)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    max_diff <= 1e-5,
                    "grad mismatch for {name}: max_diff={max_diff}"
                );
            }
            #[cfg(feature = "model-inference-proof")]
            eprintln!(
                "MODEL_INFERENCE_BODY_COMPLETED training::tests::block_swap_tests::streamed_1_block_matches_resident_checkpointed_grads"
            );
        }
    }
}
