//! Dense Candle training for the SD3.5 Large and Medium MMDiTs. Caption conditioning and VAE
//! latents are cached first; the frozen encoders are then dropped before the dense transformer and
//! its trainable forward-time LoRA/LoKr residuals are loaded.
//!
//! Each captioned image is decoded whole and resized onto its aspect-keeping canvas at every bucket
//! edge ([`training_canvas`]: about `edge²` pixels, never upscaled, sides multiples of
//! `CANVAS_STRIDE`, scaled down at its aspect where the long side would pass the positional cap
//! `canvas_max_side`) — never centre-cropped to a square; the MMDiT crops its learned positional
//! table to each latent's own `(h, w)` patch grid.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::train::{
    Trainer, TrainerDescriptor, TrainingOutput, TrainingProgress, TrainingRequest,
};
use candle_gen::gen_core::{
    self, BucketSchedule, LoadSpec, Modality, NetworkType, Precision, WeightsSource,
};
use candle_gen::quant::AdaptLinear;
use candle_gen::train::dataset::{bucket_edges, canvas_image_tensor, decode_rgb};
use candle_gen::train::flow_match::{
    self, combine_terms, prepared_subject_mask_weight, step_sample, step_terms,
    weighted_velocity_loss, AuxDriver, AuxStep, StepLosses, StepSample,
};
use candle_gen::train::lora::{build_adapt_lokr_targets, build_adapt_lora_targets, AdaptLoraHost};
use candle_gen::train::optim::{accumulate_grads, TrainOptimizer};
use candle_gen::train::perceptual::{Parameterization, PerceptualPath};
use candle_gen::train::schedule::schedule_updates;
use candle_gen::train::tae::TinyDecoderSpec;
use candle_gen::{CandleError, Result};
use candle_gen_perceptual::{AuxGeometry, AuxLossContext, DecoderSpec};
use gen_core_train::canvas::{canvas_crop, training_canvas};
use gen_core_train::subject_mask::PreparedSubjectMask;

use crate::conditioning::{aggregate, Sd3Conditioning};
use crate::config::Sd3Config;
use crate::pipeline::{Pipeline, Variant};
use crate::transformer::Sd3Transformer;
use crate::vae::{encode_mean, SPATIAL_SCALE};
use crate::{MODEL_ID, MODEL_ID_MEDIUM};

const LABEL: &str = "sd3 trainer";
/// Every training canvas side is a multiple of this: one VAE cell (8 px) times the MMDiT's 2×2
/// patch, so the latent tiles the patch grid exactly.
const CANVAS_STRIDE: u32 = SPATIAL_SCALE * 2;

/// The longest canvas side (pixels) the MMDiT can position-encode: its learned positional table is
/// `pos_embed_max_size²` patches and is centre-cropped to each latent's patch grid, so a side past
/// `pos_embed_max_size · patch_size · 8` has no table rows (Large 192 → 3072 px, Medium 384 → 6144).
fn canvas_max_side(cfg: &Sd3Config) -> u32 {
    (cfg.pos_embed_max_size * cfg.patch_size) as u32 * SPATIAL_SCALE
}

const DEFAULT_TARGETS: [&str; 8] = [
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
];
const TIMESTEP_TYPES: [&str; 6] = [
    "logit_normal",
    "default",
    "sigmoid",
    "linear",
    "uniform",
    "weighted",
];

fn descriptor_for(variant: Variant) -> TrainerDescriptor {
    TrainerDescriptor {
        id: match variant {
            Variant::Large => MODEL_ID,
            Variant::Medium => MODEL_ID_MEDIUM,
            Variant::LargeTurbo => unreachable!("the distilled Large Turbo is not a training base"),
        },
        family: "sd3",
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
        // sc-24828 (epic 2123): subject-masked loss — a per-bucket weight map cached next to each
        // latent.
        // sc-24830 (epic 2123): depth anchoring through the shared perceptual path (TAESD3 +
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

fn large_descriptor() -> TrainerDescriptor {
    descriptor_for(Variant::Large)
}

fn medium_descriptor() -> TrainerDescriptor {
    descriptor_for(Variant::Medium)
}

pub struct Sd3Trainer {
    descriptor: TrainerDescriptor,
    root: PathBuf,
    device: Device,
    dtype: DType,
    variant: Variant,
    /// Optional on-load base quantization admitted under explicit QLoRA opt-in (`SW-7436`).
    quantize: Option<candle_gen::gen_core::Quant>,
    /// Whether `transformer/` on disk is a packed Q4/Q8 tier (requires explicit QLoRA opt-in).
    base_is_packed: bool,
}

fn load_trainer_for(spec: &LoadSpec, variant: Variant) -> Result<Sd3Trainer> {
    let root = match &spec.weights {
        WeightsSource::Dir(path) => path.clone(),
        WeightsSource::File(_) => {
            return Err(CandleError::Msg(
                "sd3 trainer expects a snapshot directory (transformer/ text_encoder{,_2,_3}/ \
                 tokenizer{,_2,_3}/ vae/), not a single .safetensors file"
                    .into(),
            ));
        }
    };
    let base_is_packed = packed_component(&root, "transformer")?;
    if !spec.allow_quantized_base && (spec.quantize.is_some() || base_is_packed) {
        return Err(CandleError::Msg(
            "sd3 trainer requires a dense transformer tier; quantized training is unsupported"
                .into(),
        ));
    }
    gen_core_train::validate_qlora_load_quant(descriptor_for(variant).id, spec)?;
    let dtype = match spec.precision {
        Precision::Bf16 => DType::BF16,
        Precision::Fp32 => DType::F32,
    };
    Ok(Sd3Trainer {
        descriptor: descriptor_for(variant),
        root,
        device: candle_gen::default_device()?,
        dtype,
        variant,
        quantize: spec.quantize,
        base_is_packed,
    })
}

fn load_for(spec: &LoadSpec, variant: Variant) -> Result<Box<dyn Trainer>> {
    Ok(Box::new(load_trainer_for(spec, variant)?))
}

fn packed_component(root: &Path, component: &str) -> Result<bool> {
    let path = root.join(component).join("config.json");
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(CandleError::Msg(format!(
                "{LABEL}: read {}: {error}",
                path.display()
            )))
        }
    };
    let config: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| CandleError::Msg(format!("{LABEL}: parse {}: {error}", path.display())))?;
    candle_gen::gen_core::__model_input_result!(
        Ok(candle_gen::quant::PackedConfig::from_config(&config).is_some()),
        "candle-gen-sd3::training::packed_component/configuration",
        Configuration,
        &[&path]
    )
}

fn load_large(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    load_for(spec, Variant::Large)
}

fn load_medium(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    load_for(spec, Variant::Medium)
}

candle_gen::register_trainer! {
    pub(crate) const LARGE_TRAINER_REGISTRATION = large_descriptor => load_large
}
candle_gen::register_trainer! {
    pub(crate) const MEDIUM_TRAINER_REGISTRATION = medium_descriptor => load_medium
}

impl Trainer for Sd3Trainer {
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
        gen_core_train::validate_qlora_request(
            self.descriptor.id,
            self.base_is_packed || self.quantize.is_some(),
            &req.config,
        )?;
        validate_request(req)?;
        let want_bf16 = {
            let dtype = req.config.train_dtype.trim();
            dtype.eq_ignore_ascii_case("bf16") || dtype.eq_ignore_ascii_case("bfloat16")
        };
        let loaded_bf16 = self.dtype == DType::BF16;
        if want_bf16 != loaded_bf16 {
            return Err(gen_core::Error::Msg(format!(
                "{LABEL}: train_dtype '{}' does not match loaded {} precision",
                req.config.train_dtype,
                if loaded_bf16 { "bf16" } else { "f32" }
            )));
        }
        Ok(())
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

impl AdaptLoraHost for Sd3Transformer {
    fn visit_adapt_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        self.visit_adaptable_mut(f)
    }
}

fn validate_request(req: &TrainingRequest) -> Result<()> {
    let cfg = &req.config;
    if req.items.is_empty() {
        return Err(CandleError::Msg(format!("{LABEL}: dataset is empty")));
    }
    if cfg.rank == 0 {
        return Err(CandleError::Msg(format!("{LABEL}: rank must be > 0")));
    }
    if cfg.steps == 0 {
        return Err(CandleError::Msg(format!("{LABEL}: steps must be > 0")));
    }
    if !TrainOptimizer::is_supported(&cfg.optimizer) {
        return Err(CandleError::Msg(format!(
            "{LABEL}: optimizer '{}' is not available (supported: adamw, adam, rose, prodigy)",
            cfg.optimizer
        )));
    }
    let timestep_type = flow_match::normalize_cfg(&cfg.timestep_type);
    if !TIMESTEP_TYPES.contains(&timestep_type.as_str()) {
        return Err(CandleError::Msg(format!(
            "{LABEL}: timestep_type '{}' is not recognized (supported: {})",
            cfg.timestep_type,
            TIMESTEP_TYPES.join(", ")
        )));
    }
    if !flow_match::TIMESTEP_BIASES
        .contains(&flow_match::normalize_cfg(&cfg.timestep_bias).as_str())
    {
        return Err(CandleError::Msg(format!(
            "{LABEL}: timestep_bias '{}' is not recognized (supported: {})",
            cfg.timestep_bias,
            flow_match::TIMESTEP_BIASES.join(", ")
        )));
    }
    if !flow_match::LOSS_TYPES.contains(&flow_match::normalize_cfg(&cfg.loss_type).as_str()) {
        return Err(CandleError::Msg(format!(
            "{LABEL}: loss_type '{}' is not recognized (supported: {})",
            cfg.loss_type,
            flow_match::LOSS_TYPES.join(", ")
        )));
    }
    if cfg.resume {
        return Err(CandleError::Msg(
            "sd3 candle trainer does not yet support resume".into(),
        ));
    }
    if cfg.sample_every > 0 && !cfg.sample_prompts.is_empty() {
        return Err(CandleError::Msg(
            "sd3 candle trainer does not yet support in-training previews".into(),
        ));
    }
    if req
        .items
        .iter()
        .any(|item| item.control_image_path.is_some())
    {
        return Err(CandleError::Msg(
            "sd3 candle trainer does not consume per-item control/source images".into(),
        ));
    }
    Ok(())
}

fn sample_sigma(req: &TrainingRequest, step: u32) -> f64 {
    let cfg = &req.config;
    let timestep_type = flow_match::normalize_cfg(&cfg.timestep_type);
    let sampler = if matches!(timestep_type.as_str(), "default" | "logit_normal") {
        "sigmoid"
    } else {
        timestep_type.as_str()
    };
    flow_match::sample_unit_timestep(
        sampler,
        &cfg.timestep_bias,
        flow_match::timestep_seed(cfg.seed, step),
    ) as f64
}

fn target_suffixes(req: &TrainingRequest) -> Vec<String> {
    if req.config.lora_target_modules.is_empty() {
        DEFAULT_TARGETS
            .iter()
            .map(|target| target.to_string())
            .collect()
    } else {
        req.config.lora_target_modules.clone()
    }
}

/// SD3's latent family for the shared aux-loss builder (epic 2123 E8): the SD3 16-channel VAE latent
/// (`(mean − shift)·scale`), decoded by TAESD3 (diffusers `scaling_factor 1.0`, no shift: it decodes
/// that normalized latent directly); latent-LPIPS family SD3.
fn aux_loss_context(device: &Device) -> AuxLossContext<'_> {
    AuxLossContext {
        label: LABEL,
        decoder: taesd3_decoder(),
        latent_lpips: Some(gen_core::train::LatentLpipsFamily::Sd3),
        device,
    }
}

fn taesd3_decoder() -> DecoderSpec {
    DecoderSpec::Tiny {
        name: "TAESD3",
        config: TinyDecoderSpec::taesd3(),
    }
}

/// The epic-2123 perceptual path for `cfg`: `None` when no aux loss is enabled (nothing loads).
fn load_perceptual_path(
    cfg: &gen_core::train::TrainingConfig,
    device: &Device,
) -> Result<Option<PerceptualPath>> {
    candle_gen_perceptual::build_perceptual_path(cfg, &aux_loss_context(device))
}

/// Extra training memory (bytes) of the enabled perceptual losses for `items` items: TAESD3 + each
/// loss at the largest bucket edge, plus one reference per (item, bucket) entry (E7).
fn perceptual_footprint_bytes(cfg: &gen_core::train::TrainingConfig, items: usize) -> u64 {
    let edges = bucket_edges(cfg);
    let edge = edges.iter().copied().max().unwrap_or(0);
    candle_gen_perceptual::perceptual_footprint(
        cfg,
        &taesd3_decoder(),
        AuxGeometry::image(edge, items * edges.len()),
    )
}

/// Epic 2123 E7 preflight: with a perceptual loss on, the MMDiT's resident weights (`transformer/`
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
    let base = flow_match::component_bytes(root, "transformer", LABEL)?;
    flow_match::check_aux_memory(LABEL, base, aux, budget_bytes)
}

/// Epic 2123 E8: plan the step on the sampled `σ` (SD3's flow-match noise level, 1 = pure noise); an
/// aux-only step trains at the plan's remapped `σ`. `(σ, None)` without a perceptual path.
fn plan_sigma<'a>(sample: &StepSample<'a>, sigma: f64) -> Result<(f64, Option<AuxStep<'a>>)> {
    let aux = sample.plan(sigma as f32)?;
    // Remapped iff the plan's level moved off the sampled one — an aux-only step, or one that
    // `StepPlan::without_skipped` reverted to diffusion (which still trains at the remapped level).
    let sigma = match aux.as_ref() {
        Some(a) if a.noise_level() != sigma as f32 => a.noise_level() as f64,
        _ => sigma,
    };
    Ok((sigma, aux))
}

/// One micro-step's flow-match loss: noise `x0` at `sigma`, predict the raw velocity through the
/// (adapter-carrying) MMDiT at timestep `σ·1000`, regress it toward `noise − x0`. `mask_weight` is the
/// optional subject-mask loss weight (sc-24828, broadcast to the latent shape; `None` ⇒ exactly the
/// unweighted `velocity_loss`). `aux` (epic 2123 E8) adds the planned perceptual term on the model's
/// x0 estimate `x_t − σ·v` (already TAESD3's NCHW layout); on an aux-only step the diffusion term
/// is not computed. `aux = None` is exactly the pre-epic-2123 loss.
#[allow(clippy::too_many_arguments)]
fn step_loss(
    transformer: &Sd3Transformer,
    x0: &Tensor,
    conditioning: &Sd3Conditioning,
    noise: &Tensor,
    sigma: f64,
    dtype: DType,
    mae: bool,
    mask_weight: Option<&Tensor>,
    aux: Option<&AuxStep<'_>>,
) -> Result<(Tensor, StepLosses)> {
    let device = x0.device();
    let (x_t, target) = flow_match::build_batch(x0, noise, sigma)?;
    let timestep = Tensor::new(&[(sigma * 1000.0) as f32], device)?.to_dtype(dtype)?;
    let prediction = transformer.forward(
        &x_t.to_dtype(dtype)?,
        &conditioning.context.to_dtype(dtype)?,
        &conditioning.pooled.to_dtype(dtype)?,
        &timestep,
    )?;
    let v = prediction.to_dtype(DType::F32)?;
    let (diffusion_on, aux_on) = step_terms(aux);
    let diffusion = if diffusion_on {
        Some(weighted_velocity_loss(&v, &target, mask_weight, mae)?)
    } else {
        None
    };
    let aux_term = match aux {
        Some(a) if aux_on => {
            let x0_hat = Parameterization::FlowNoiseMinusX0 {
                sigma: sigma as f32,
            }
            .recover_x0(&x_t, &v)?;
            a.aux_loss(&x0_hat)?
        }
        _ => None,
    };
    combine_terms(diffusion, aux_term)
}

/// Checkpointed (and optionally 1-block-window streamed) micro-step (`SW-7433`).
#[allow(clippy::too_many_arguments)]
fn step_loss_and_grads_checkpointed(
    transformer: &Sd3Transformer,
    x0: &Tensor,
    conditioning: &Sd3Conditioning,
    noise: &Tensor,
    sigma: f64,
    dtype: DType,
    mae: bool,
    mask_weight: Option<&Tensor>,
    aux: Option<&AuxStep<'_>>,
    residency: gen_core_train::block_residency::ResolvedBlockResidency,
    vars: &[candle_gen::candle_core::Var],
) -> Result<(
    f32,
    candle_gen::candle_core::backprop::GradStore,
    candle_gen::train::block_swap::BlockSwapDiagnostics,
)> {
    let device = x0.device();
    let (x_t, target) = flow_match::build_batch(x0, noise, sigma)?;
    let timestep = Tensor::new(&[(sigma * 1000.0) as f32], device)?.to_dtype(dtype)?;
    let (diffusion_on, aux_on) = step_terms(aux);
    let x_t_in = x_t.to_dtype(dtype)?;
    let ctx_in = conditioning.context.to_dtype(dtype)?;
    let pooled_in = conditioning.pooled.to_dtype(dtype)?;
    transformer.checkpointed_backward_with_residency(
        &x_t_in,
        &ctx_in,
        &pooled_in,
        &timestep,
        residency,
        vars,
        |prediction| {
            let v = prediction.to_dtype(DType::F32)?;
            let diffusion = if diffusion_on {
                Some(weighted_velocity_loss(&v, &target, mask_weight, mae)?)
            } else {
                None
            };
            let aux_term = match aux {
                Some(a) if aux_on => {
                    let x0_hat = Parameterization::FlowNoiseMinusX0 {
                        sigma: sigma as f32,
                    }
                    .recover_x0(&x_t, &v)?;
                    a.aux_loss(&x0_hat)?
                }
                _ => None,
            };
            let (loss, _) = combine_terms(diffusion, aux_term)?;
            Ok(loss)
        },
    )
}

impl Sd3Trainer {
    fn pipeline(&self) -> Pipeline {
        Pipeline::load(
            &self.root,
            &self.device,
            self.dtype,
            self.variant,
            self.quantize,
            &[],
        )
    }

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
                "owner": "sd3-native-training",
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

        let pipe = self.pipeline();
        let mut encoders = pipe.load_training_encoders()?;
        let vae_encoder = pipe.load_vae_encoder()?;
        let model_cfg = self.variant.config();
        // sc-2127 — one training edge per resolution bucket (just `[resolution]` when buckets are off).
        let edges = bucket_edges(cfg);
        let max_side = canvas_max_side(&model_cfg);
        let total = req.items.len() as u32;
        // Item-major: `cache[item * edges.len() + bucket]` (sc-2127) of `(x0, conditioning,
        // subject-mask loss weight)`; the weight (broadcast to that bucket's latent shape) is `None`
        // unless subject-masked loss is on (sc-24828).
        let mut cache: Vec<(Tensor, Sd3Conditioning, Option<Tensor>)> =
            Vec::with_capacity(req.items.len() * edges.len());
        for (index, item) in req.items.iter().enumerate() {
            if req.cancel.is_cancelled() {
                break;
            }
            on_progress(TrainingProgress::Caching {
                current: index as u32 + 1,
                total,
            });
            let conditioning = aggregate(&model_cfg, &encoders.encode(&item.caption)?)?;
            // sc-24828: the item's subject mask is read + checked once, then resampled per bucket
            // onto that bucket's latent grid (`None` when masked loss is off).
            let mask =
                PreparedSubjectMask::load_if_enabled(LABEL, item, cfg.subject_mask_loss.as_ref())?;
            // Decoded once, whole; resized onto its aspect-keeping canvas per bucket edge. Every
            // micro-step trains one cached entry, so entries of different shapes never share a batch.
            let rgb = decode_rgb(&item.image_path)?;
            for &edge in &edges {
                let canvas = training_canvas(rgb.dimensions(), edge, CANVAS_STRIDE, Some(max_side));
                let image = canvas_image_tensor(&rgb, &canvas, device)?;
                let x0 = encode_mean(&vae_encoder, &image, DType::F32)?; // (1, 16, h/8, w/8)
                                                                         // The mask (same dimensions as the image) takes the image's own source box.
                let mask_weight = prepared_subject_mask_weight(
                    LABEL,
                    mask.as_ref(),
                    |_, _| canvas.crop,
                    x0.dims(),
                    device,
                )?;
                cache.push((x0, conditioning.clone(), mask_weight));
            }
        }
        drop(vae_encoder);
        drop(encoders);
        if cache.is_empty() {
            return Err(if req.cancel.is_cancelled() {
                CandleError::Canceled
            } else {
                CandleError::Msg("sd3 trainer: no usable dataset items".into())
            });
        }

        let mut transformer = pipe.load_training_transformer()?;
        let suffixes = target_suffixes(req);
        let set = match cfg.network_type {
            NetworkType::Lora => build_adapt_lora_targets(
                &mut transformer,
                &suffixes,
                cfg.rank,
                cfg.alpha,
                cfg.seed,
                device,
            )?,
            NetworkType::Lokr => build_adapt_lokr_targets(
                &mut transformer,
                &suffixes,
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
                "owner": "sd3-actual-raw-cache",
                "entries": cache.iter().map(|(latent, conditioning, _)| serde_json::json!({"latent":latent.dims(),"caption":conditioning.context.dims(),"pooled":conditioning.pooled.dims()})).collect::<Vec<_>>()
            }));
        }
        transformer.prepare_training()?;
        let mut prepared_contexts = HashMap::<_, Tensor>::new();
        for (_, conditioning, _) in &mut cache {
            let id = conditioning.context.id();
            let projected = match prepared_contexts.get(&id) {
                Some(projected) => projected.clone(),
                None => {
                    let projected = transformer.prepare_training_context(&conditioning.context)?;
                    prepared_contexts.insert(id, projected.clone());
                    projected
                }
            };
            conditioning.context = projected;
        }
        drop(prepared_contexts);
        let budget = flow_match::device_training_budget_bytes(device, LABEL);
        let aux_bytes = perceptual_footprint_bytes(cfg, req.items.len());
        let residency_plan = transformer.block_residency_plan(cfg, aux_bytes, Some(budget))?;
        let residency = residency_plan.residency;
        if residency.is_streamed() {
            transformer.offload_blocks_to_host()?;
        }
        let accum = cfg.gradient_accumulation.max(1);
        let mut opt = flow_match::optimizer_from_config(cfg, set.vars.clone())?;
        let (total_updates, warmup_updates) =
            schedule_updates(cfg.steps, accum, cfg.lr_warmup_steps);
        let mut accumulated = None;
        let mut update_idx = 0;
        let mut last_loss = 0.0;
        let mut steps_run = 0;
        // sc-2127: which cached (item, bucket) latent each step trains on (round-robin over items
        // for a single bucket — the pre-bucket order; a seeded per-epoch shuffle otherwise).
        let schedule =
            BucketSchedule::new(cache.len() / edges.len(), &cfg.training_buckets(), cfg.seed);
        // Epic 2123 E8: references per (item, bucket) entry once (the cached latent is already
        // TAESD3's NCHW input), the alternation over the schedule's windows.
        // sc-24832: the job's subject masks (restricted normal loss) reach every reference,
        // cropped like the image and resampled onto its decoded size.
        let mut perceptual = perceptual;
        if let Some(path) = perceptual.as_mut() {
            path.attach_subject_masks(gen_core_train::subject_mask::PerceptualSubjectMasks::load(
                "sd3 trainer",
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
                &schedule,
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
            let sample = step_sample(aux_driver.as_mut(), step, &schedule);
            let (x0, conditioning, mask_weight) = &cache[sample.entry];
            let noise = flow_match::sample_noise(
                x0.dims(),
                flow_match::noise_seed(cfg.seed, step),
                device,
            )?;
            let (sigma, aux) = plan_sigma(&sample, sample_sigma(req, step))?;
            let grads = if cfg.gradient_checkpointing || residency.is_streamed() {
                let (loss_val, grads, _) = step_loss_and_grads_checkpointed(
                    &transformer,
                    x0,
                    conditioning,
                    &noise,
                    sigma,
                    self.dtype,
                    flow_match::is_mae(cfg),
                    mask_weight.as_ref(),
                    aux.as_ref(),
                    residency,
                    &set.vars,
                )?;
                last_loss = loss_val;
                grads
            } else {
                let (loss, losses) = step_loss(
                    &transformer,
                    x0,
                    conditioning,
                    &noise,
                    sigma,
                    self.dtype,
                    flow_match::is_mae(cfg),
                    mask_weight.as_ref(),
                    aux.as_ref(),
                )?;
                last_loss = losses.total;
                loss.backward()?
            };
            accumulate_grads(&mut accumulated, grads, &set.vars)?;
            if step.is_multiple_of(accum) {
                flow_match::apply_update(
                    &mut opt,
                    &mut accumulated,
                    &set,
                    accum,
                    cfg,
                    update_idx,
                    total_updates,
                    warmup_updates,
                    cfg.seed,
                )?;
                update_idx += 1;
            }
            steps_run = step;
            candle_gen::train::profile::cohort_end_step(device, last_loss, &set.vars, "sd3")?;
            on_progress(TrainingProgress::Training {
                step,
                total: cfg.steps,
                loss: last_loss,
            });
            if cfg.save_every > 0 && step.is_multiple_of(cfg.save_every) && step != cfg.steps {
                flow_match::create_output_dir(&req.output_dir)?;
                let name = format!(
                    "{}-step{step:06}.safetensors",
                    candle_gen::train::checkpoint::file_stem(&req.file_name)
                );
                flow_match::save_adapter(&set, &HashMap::new(), &req.output_dir.join(name))?;
                on_progress(TrainingProgress::Checkpoint { step });
            }
        }
        if steps_run == 0 {
            return Err(CandleError::Canceled);
        }
        if accumulated.is_some() {
            let window = steps_run % accum;
            flow_match::apply_update(
                &mut opt,
                &mut accumulated,
                &set,
                if window == 0 { accum } else { window },
                cfg,
                update_idx,
                total_updates,
                warmup_updates,
                cfg.seed,
            )?;
        }
        on_progress(TrainingProgress::Saving);
        flow_match::create_output_dir(&req.output_dir)?;
        let path = req.output_dir.join(&req.file_name);
        flow_match::save_adapter(&set, &HashMap::new(), &path)?;
        Ok(TrainingOutput {
            adapter_path: path,
            steps: steps_run,
            final_loss: last_loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Sd3Config;
    use candle_gen::candle_nn::{VarBuilder, VarMap};
    use candle_gen::gen_core::runtime::CancelFlag;
    use candle_gen::gen_core::train::{TrainingConfig, TrainingItem};
    use candle_gen::gen_core::Quant;
    use candle_gen::train::optim::TrainOptimizer;

    fn request() -> TrainingRequest {
        TrainingRequest {
            items: vec![TrainingItem::captioned(
                "/image.png".into(),
                "caption".into(),
            )],
            config: TrainingConfig::default(),
            output_dir: "/out".into(),
            file_name: "adapter.safetensors".into(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        }
    }

    #[test]
    fn production_profile_binds_only_measured_cuda_variant() {
        use candle_gen::train::policy::{JobTrainingPolicy, TrainingProfile};

        let req = request();
        for variant in [Variant::Medium, Variant::Large] {
            let id = descriptor_for(variant).id;
            let expected = if matches!(variant, Variant::Medium) {
                TrainingProfile::Legacy
            } else {
                TrainingProfile::Current
            };
            assert_eq!(
                JobTrainingPolicy::resolve(id, true, &req)
                    .unwrap()
                    .profile(),
                expected,
                "{id}"
            );
            assert_eq!(
                JobTrainingPolicy::resolve(id, false, &req)
                    .unwrap()
                    .profile(),
                TrainingProfile::Current,
                "CPU/Metal {id}"
            );
        }
    }

    fn trainer(dtype: DType) -> Sd3Trainer {
        Sd3Trainer {
            descriptor: large_descriptor(),
            root: "/unused".into(),
            device: Device::Cpu,
            dtype,
            variant: Variant::Large,
            quantize: None,
            base_is_packed: false,
        }
    }

    fn tiny_cfg() -> Sd3Config {
        Sd3Config {
            in_channels: 16,
            patch_size: 2,
            pos_embed_max_size: 8,
            inner_dim: 16,
            num_heads: 2,
            head_dim: 8,
            num_layers: 2,
            mlp_ratio: 2.0,
            qk_norm: true,
            context_pre_only_last: true,
            pooled_dim: 12,
            joint_attention_dim: 20,
            clip_l_dim: 4,
            clip_g_dim: 8,
            clip_concat_dim: 12,
            clip_seq_len: 3,
            t5_seq_len: 2,
            t5_dim: 20,
            timestep_channels: 16,
            dual_attention_layers: vec![0],
        }
    }

    /// A portrait keeps its aspect on the MMDiT's 16 px grid (no square crop, no upscale), and the
    /// canvas long side never passes the positional table the variant can crop (Large 3072 px).
    #[test]
    fn a_portrait_trains_on_its_own_aspect_canvas_within_the_pos_embed() {
        let large = canvas_max_side(&Variant::Large.config());
        assert_eq!(large, 3072);
        assert_eq!(canvas_max_side(&Variant::Medium.config()), 6144);
        let c = training_canvas((1365, 2048), 1024, CANVAS_STRIDE, Some(large));
        assert_eq!((c.width % 16, c.height % 16), (0, 0));
        assert!(c.height > c.width && c.area() <= 1024 * 1024);
        assert_eq!(c.crop, canvas_crop(1365, 2048));
        // Never upscaled past the source.
        let c = training_canvas((1365, 2048), 2048, CANVAS_STRIDE, Some(large));
        assert_eq!(c.size(), (1360, 2048));
        // A 4:1 strip at a 2048 edge would be 4096 long: scaled down at its aspect to the
        // positional cap, keeping the edge-independent 4:1 crop.
        let c = training_canvas((8000, 2000), 2048, CANVAS_STRIDE, Some(large));
        assert!(c.width <= large && c.width.is_multiple_of(16) && c.height.is_multiple_of(16));
        assert!(c.width > 3 * c.height);
        assert_eq!(c.crop, canvas_crop(8000, 2000));
        // The latent the MMDiT patchifies: an (h/8, w/8) grid that tiles the 2×2 patch exactly
        // and fits the 192-patch positional table on both axes.
        let (lh, lw) = (c.height / SPATIAL_SCALE, c.width / SPATIAL_SCALE);
        assert_eq!((lh % 2, lw % 2), (0, 0));
        assert!(lw / 2 <= 192 && lh / 2 <= 192);
    }

    #[test]
    fn descriptors_cover_large_and_medium_without_turbo() {
        for (descriptor, id) in [
            (large_descriptor(), MODEL_ID),
            (medium_descriptor(), MODEL_ID_MEDIUM),
        ] {
            assert_eq!(descriptor.id, id);
            assert_eq!(descriptor.backend, "candle");
            assert!(descriptor.supports_lora && descriptor.supports_lokr);
            assert!(!descriptor.supports_control && !descriptor.supports_full_finetune);
            assert!(descriptor.techniques.resolution_buckets, "sc-2127");
        }
    }

    /// sc-2127: one installed adapter set trains on latents of two bucket sizes through the real
    /// MMDiT (the positional table is cropped per forward, so no size is baked in at load).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn one_adapter_set_trains_on_two_bucket_sizes() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut transformer = Sd3Transformer::new(&cfg, vb).unwrap();
        let targets = vec!["attn2.to_out.0".to_string()];
        let set = build_adapt_lora_targets(&mut transformer, &targets, 2, 2.0, 7, &dev).unwrap();
        let context = Tensor::randn(
            0f32,
            1f32,
            (1, cfg.context_seq_len(), cfg.joint_attention_dim),
            &dev,
        )
        .unwrap();
        let pooled = Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &dev).unwrap();
        let timestep = Tensor::full(500f32, 1, &dev).unwrap();
        for side in [8usize, 16] {
            let latent = Tensor::randn(0f32, 1f32, (1, 16, side, side), &dev).unwrap();
            let prediction = transformer
                .forward(&latent, &context, &pooled, &timestep)
                .unwrap();
            assert_eq!(prediction.dims(), latent.dims(), "side {side}");
            let grads = prediction
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap()
                .backward()
                .unwrap();
            assert!(
                grads.get(set.vars[1].as_tensor()).is_some(),
                "side {side}: the bucket's step must reach the shared adapter"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::one_adapter_set_trains_on_two_bucket_sizes");
    }

    #[test]
    fn validate_rejects_checkpointing_item_conditioning_and_dtype_mismatch() {
        let bf16 = trainer(DType::BF16);
        assert!(bf16.validate(&request()).is_ok());

        let mut checkpointed = request();
        checkpointed.config.gradient_checkpointing = true;
        assert!(bf16.validate(&checkpointed).is_ok());

        let mut conditioned = request();
        conditioned.items[0].control_image_path = Some("/control.png".into());
        assert!(bf16.validate(&conditioned).is_err());

        let mut f32_request = request();
        f32_request.config.train_dtype = "f32".into();
        assert!(bf16.validate(&f32_request).is_err());
        assert!(trainer(DType::F32).validate(&request()).is_err());
        assert!(trainer(DType::F32).validate(&f32_request).is_ok());
    }

    #[test]
    fn load_rejects_explicit_and_physical_packed_transformer() {
        let root = tempfile::tempdir().unwrap();
        let transformer = root.path().join("transformer");
        std::fs::create_dir_all(&transformer).unwrap();
        std::fs::write(
            transformer.join("config.json"),
            r#"{"quantization":{"group_size":64,"bits":8}}"#,
        )
        .unwrap();
        let physical = LoadSpec::new(WeightsSource::Dir(root.path().into()));
        assert!(load_for(&physical, Variant::Large)
            .err()
            .expect("physical packed tier must be rejected")
            .to_string()
            .contains("dense"));

        let plain = tempfile::tempdir().unwrap();
        let mut explicit = LoadSpec::new(WeightsSource::Dir(plain.path().into()));
        explicit.quantize = Some(Quant::Q4);
        assert!(load_for(&explicit, Variant::Medium)
            .err()
            .expect("explicit packed tier must be rejected")
            .to_string()
            .contains("dense"));
    }

    #[test]
    fn scaled_timestep_and_raw_velocity_math_match_sd3_contract() {
        let dev = Device::Cpu;
        let x0 = Tensor::from_vec(vec![2.0f32, 4.0], (1, 2), &dev).unwrap();
        let noise = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2), &dev).unwrap();
        let (x_t, target) = flow_match::build_batch(&x0, &noise, 0.25).unwrap();
        assert_eq!(x_t.to_vec2::<f32>().unwrap(), vec![vec![1.75, 3.0]]);
        assert_eq!(target.to_vec2::<f32>().unwrap(), vec![vec![-1.0, -4.0]]);
        assert_eq!(0.25f32 * 1000.0, 250.0);
    }

    /// sc-24828: the subject-mask weight reaches the trainer's loss. An all-ones map is the unweighted
    /// loss; an all-zero map zeroes the loss AND every adapter gradient; a half map lands between.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn subject_mask_weight_reaches_the_step_loss() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut transformer = Sd3Transformer::new(&cfg, vb).unwrap();
        let targets = vec!["attn2.to_out.0".to_string()];
        let set = build_adapt_lora_targets(&mut transformer, &targets, 2, 2.0, 7, &dev).unwrap();
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        let shape = [1usize, 16, 4, 4];
        let x0 = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let conditioning = Sd3Conditioning {
            context: Tensor::randn(
                0f32,
                1f32,
                (1, cfg.context_seq_len(), cfg.joint_attention_dim),
                &dev,
            )
            .unwrap(),
            pooled: Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &dev).unwrap(),
        };
        let map = |w: &[f32]| flow_match::subject_mask_weight(w, 4, 4, &shape, &dev).unwrap();
        let run = |weight: Option<&Tensor>| {
            step_loss(
                &transformer,
                &x0,
                &conditioning,
                &noise,
                0.5,
                DType::F32,
                false,
                weight,
                None,
            )
            .unwrap()
            .0
        };
        let plain = run(None).to_scalar::<f32>().unwrap();
        let ones = run(Some(&map(&[1.0; 16]))).to_scalar::<f32>().unwrap();
        assert!((ones - plain).abs() < 1e-6);
        let zero = run(Some(&map(&[0.0; 16])));
        assert_eq!(zero.to_scalar::<f32>().unwrap(), 0.0);
        let grads = zero.backward().unwrap();
        for v in &set.vars {
            if let Some(g) = grads.get(v.as_tensor()) {
                let g = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert!(g.iter().all(|x| *x == 0.0), "nonzero adapter grad");
            }
        }
        let half: Vec<f32> = (0..16).map(|i| if i % 4 < 2 { 1.0 } else { 0.0 }).collect();
        let half = run(Some(&map(&half))).to_scalar::<f32>().unwrap();
        assert!(half > 0.0 && half < plain, "{half} vs {plain}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::subject_mask_weight_reaches_the_step_loss");
    }

    #[test]
    fn descriptors_declare_subject_mask_loss() {
        assert!(large_descriptor().techniques.subject_mask_loss);
        assert!(medium_descriptor().techniques.subject_mask_loss);
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn backward_reaches_real_mmdit_lora_residuals() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let _fixture = Sd3Transformer::new(&cfg, vb).unwrap();
        // The production loader owns frozen tensors, unlike a VarMap fixture. Rebuild
        // from detached storage-sharing tensors so this proof exercises actual packing.
        let weights = vm
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, value)| (name.clone(), value.as_tensor().detach()))
            .collect();
        let mut transformer =
            Sd3Transformer::new(&cfg, VarBuilder::from_tensors(weights, DType::F32, &dev)).unwrap();
        // Both joint image/text and the MMDiT-X image-only attention must propagate
        // through per-head RMS normalization into independent Q/K adapter factors.
        let targets = [
            "attn.to_q",
            "attn.to_k",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn2.to_q",
            "attn2.to_k",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        let set = build_adapt_lora_targets(&mut transformer, &targets, 2, 2.0, 7, &dev).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, 16, 8, 8), &dev).unwrap();
        let context = Tensor::randn(
            0f32,
            1f32,
            (1, cfg.context_seq_len(), cfg.joint_attention_dim),
            &dev,
        )
        .unwrap();
        let pooled = Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &dev).unwrap();
        let timestep = Tensor::full(500f32, 1, &dev).unwrap();
        let reference = transformer
            .forward(&latent, &context, &pooled, &timestep)
            .unwrap();
        transformer.prepare_training().unwrap();
        let prepared_context = transformer.prepare_training_context(&context).unwrap();
        let packed = transformer
            .forward(&latent, &prepared_context, &pooled, &timestep)
            .unwrap();
        let error = (&reference - &packed)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(error <= 1e-5, "packed/prepared SD3 parity {error}");
        let loss1 = transformer
            .forward(&latent, &prepared_context, &pooled, &timestep)
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap();
        let grads1 = loss1.backward().unwrap();
        let named = set.named_vars();
        assert_eq!(
            set.len(),
            10,
            "joint Q/K in both blocks plus image-only Q/K"
        );
        // The final context_pre_only block discards text attention output. Attention
        // is rowwise in Q, so its text-query factors are connected through cat/narrow
        // but have an exactly zero derivative. Text K remains live in image rows.
        let discarded_query = "transformer_blocks.1.attn.add_q_proj.lora_B.weight";
        assert_eq!(
            named.iter().filter(|(n, _)| n == discarded_query).count(),
            1
        );
        for factors in named.chunks_exact(2) {
            let (name, b) = &factors[1];
            let a_grad = grads1
                .get(factors[0].1.as_tensor())
                .unwrap_or_else(|| panic!("missing initial A gradient for {name}"));
            assert_eq!(
                a_grad
                    .abs()
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap(),
                0.0,
                "zero-initialized B must give zero initial A gradient: {name}"
            );
            let g = grads1
                .get(b.as_tensor())
                .unwrap_or_else(|| panic!("missing Q/K B gradient through RMSNorm: {name}"));
            let magnitude = g
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            if name == discarded_query {
                assert_eq!(magnitude, 0.0, "discarded final text-query rows: {name}");
            } else {
                assert!(
                    magnitude.is_finite() && magnitude > 0.0,
                    "live Q/K B gradient: {name} = {magnitude}"
                );
            }
        }
        let mut optimizer =
            TrainOptimizer::from_config("adam", set.vars.clone(), 0.05, 0.0).unwrap();
        optimizer.step(&grads1).unwrap();
        let loss2 = transformer
            .forward(&latent, &prepared_context, &pooled, &timestep)
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap();
        let grads2 = loss2.backward().unwrap();
        for factors in named.chunks_exact(2) {
            let (name, a) = &factors[0];
            let g = grads2
                .get(a.as_tensor())
                .unwrap_or_else(|| panic!("missing Q/K A gradient after B update: {name}"));
            let magnitude = g
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            if factors[1].0 == discarded_query {
                assert_eq!(magnitude, 0.0, "discarded final text-query rows: {name}");
            } else {
                assert!(
                    magnitude.is_finite() && magnitude > 0.0,
                    "live Q/K A gradient after B update: {name} = {magnitude}"
                );
            }
        }
        assert!(
            set.vars.len() >= 12,
            "joint image/text and dual Q/K factors"
        );

        // A newly targeted context embedder must invalidate the old prepared activation,
        // while raw inputs still carry its adapter gradients and are never cached.
        let context_set = build_adapt_lora_targets(
            &mut transformer,
            &["context_embedder".to_string()],
            2,
            2.0,
            9,
            &dev,
        )
        .unwrap();
        assert!(transformer
            .forward(&latent, &prepared_context, &pooled, &timestep)
            .is_err());
        let live_context = transformer.prepare_training_context(&context).unwrap();
        assert_eq!(live_context.id(), context.id());
        let live_grads = transformer
            .forward(&latent, &live_context, &pooled, &timestep)
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap()
            .backward()
            .unwrap();
        let g = live_grads
            .get(context_set.vars[1].as_tensor())
            .expect("live context adapter gradient");
        assert!(
            g.abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                > 0.0
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::backward_reaches_real_mmdit_lora_residuals");
    }

    /// Epic 2123 depth anchoring (sc-24830) on the candle SD3.5 trainer: the tiny MMDiT + a
    /// random-init tiny 16-channel decoder + tiny DA2, through the real `step_loss`.
    mod depth_anchoring {
        use super::*;
        use candle_gen::candle_core::backprop::GradStore;
        use candle_gen::candle_core::Var;
        use candle_gen::gen_core::train::{AuxLossSchedule, DepthModelSize};
        use rand::{rngs::StdRng, SeedableRng};

        fn schedule() -> AuxLossSchedule {
            AuxLossSchedule {
                weight: 0.5,
                t_min: 0.6,
                t_max: 0.9,
                every_n: 2,
            }
        }

        struct Fixture {
            transformer: Sd3Transformer,
            vars: Vec<Var>,
            x0: Tensor,
            conditioning: Sd3Conditioning,
            noise: Tensor,
        }

        /// `N(0, std²)` of shape `dims` from the seeded `rng`.
        fn randn_seeded(rng: &mut StdRng, std: f32, dims: &[usize]) -> Tensor {
            let n = dims.iter().product();
            let v: Vec<f32> = candle_gen::seeded_normal_vec(rng, n)
                .into_iter()
                .map(|x| x * std)
                .collect();
            Tensor::from_vec(v, dims, &Device::Cpu).unwrap()
        }

        /// Redraw every random-init var of `vm` from `rng`, in name order (the map is a `HashMap`),
        /// at candle-nn's own init scale: Kaiming-normal weights `√(2/fan_in)` and `±1/√fan_in`
        /// biases (std `1/√(3·fan_in)`). Constant-init vars (norm γ/β) are left as they are.
        fn reseed_varmap(vm: &VarMap, rng: &mut StdRng) {
            let data = vm.data().lock().unwrap();
            let fan_in = |dims: &[usize]| dims[1..].iter().product::<usize>() as f32;
            let mut names: Vec<&String> = data.keys().collect();
            names.sort();
            for name in names {
                let v = &data[name];
                let vals = v
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                if vals.iter().all(|x| *x == vals[0]) {
                    continue;
                }
                let std = if v.dims().len() >= 2 {
                    (2.0 / fan_in(v.dims())).sqrt()
                } else {
                    let w = name
                        .strip_suffix("bias")
                        .and_then(|stem| data.get(&format!("{stem}weight")))
                        .unwrap_or_else(|| panic!("random-init 1-D var {name} has no weight"));
                    (3.0 * fan_in(w.dims())).sqrt().recip()
                };
                v.set(&randn_seeded(rng, std, v.dims())).unwrap();
            }
        }

        /// Seeded: candle's CPU backend ignores `Device::set_seed`, so `Tensor::randn` and the
        /// `VarMap` init draw from the process-global RNG; a rare draw pushes the tiny random
        /// decoder's output outside `[0, 1]` at every pixel, its final clamp zeroes every adapter
        /// gradient, and the depth test fails intermittently (the SDXL / Lens fixtures' flake).
        /// Every tensor here comes from one `StdRng`.
        fn fixture() -> Fixture {
            let dev = Device::Cpu;
            let mut rng = StdRng::seed_from_u64(0x5d3d_2123);
            let cfg = tiny_cfg();
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let mut transformer = Sd3Transformer::new(&cfg, vb).unwrap();
            reseed_varmap(&vm, &mut rng);
            // Downstream of SDPA (as the other SD3 tests): exercises the MMDiT-X route.
            let targets = vec!["attn2.to_out.0".to_string()];
            let set =
                build_adapt_lora_targets(&mut transformer, &targets, 2, 2.0, 7, &dev).unwrap();
            for v in &set.vars {
                v.set(&randn_seeded(&mut rng, 0.02, v.as_tensor().dims()))
                    .unwrap();
            }
            let shape = [1usize, 16, 4, 4];
            Fixture {
                transformer,
                vars: set.vars,
                x0: randn_seeded(&mut rng, 1.0, &shape),
                conditioning: Sd3Conditioning {
                    context: randn_seeded(
                        &mut rng,
                        1.0,
                        &[1, cfg.context_seq_len(), cfg.joint_attention_dim],
                    ),
                    pooled: randn_seeded(&mut rng, 1.0, &[1, cfg.pooled_dim]),
                },
                noise: randn_seeded(&mut rng, 1.0, &shape),
            }
        }

        /// Step 1 = diffusion step, step 2 = the item's 2nd window ⇒ aux-only.
        fn driver(f: &Fixture) -> (AuxDriver, BucketSchedule) {
            let path =
                candle_gen_perceptual::testing::tiny_depth_path(16, schedule(), &Device::Cpu)
                    .unwrap();
            let sched = BucketSchedule::new(1, &[], 3);
            let x0 = f.x0.clone();
            let d = AuxDriver::prepare(path, 1, |_| Ok(x0.clone()), &sched, 1, &Default::default())
                .unwrap();
            (d, sched)
        }

        fn run(f: &Fixture, sigma: f64, aux: Option<&AuxStep<'_>>) -> (StepLosses, GradStore) {
            let (loss, losses) = step_loss(
                &f.transformer,
                &f.x0,
                &f.conditioning,
                &f.noise,
                sigma,
                DType::F32,
                false,
                None,
                aux,
            )
            .unwrap();
            (losses, loss.backward().unwrap())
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

        /// (a)/(b): the diffusion step has no aux term; the aux-only step trains at the remapped
        /// σ with no diffusion term, total == aux and a nonzero finite LoRA B gradient. Mutations:
        /// compute the diffusion term unconditionally ⇒ red; keep the sampled σ in `plan_sigma` on
        /// an aux step ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_only_step_trains_the_adapter_through_depth_alone() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let (sig1, s1) = plan_sigma(&d.sample(1, &sched), 0.3).unwrap();
            let s1 = s1.unwrap();
            assert_eq!(sig1, 0.3);
            assert!(s1.diffusion() && !s1.has_aux());
            let (l, _) = run(&f, sig1, Some(&s1));
            assert!(l.diffusion.is_some() && l.aux.is_none(), "{l:?}");
            assert_eq!(l.total, l.diffusion.unwrap());
            let (sig2, s2) = plan_sigma(&d.sample(2, &sched), 0.3).unwrap();
            let s2 = s2.unwrap();
            assert!(!s2.diffusion() && s2.has_aux());
            assert!(
                (0.6..=0.9).contains(&sig2),
                "remapped into the window: {sig2}"
            );
            let (l, g) = run(&f, sig2, Some(&s2));
            assert!(l.diffusion.is_none(), "{l:?}");
            let aux = l.aux.expect("aux term");
            assert!(aux.is_finite() && aux > 0.0, "{aux}");
            assert_eq!(l.total, aux);
            let gv: Vec<f32> = grad_bits(&g, &f.vars[1])
                .into_iter()
                .map(f32::from_bits)
                .collect();
            assert!(gv.iter().all(|x| x.is_finite()));
            assert!(
                gv.iter().any(|x| *x != 0.0),
                "no LoRA B gradient from the depth term"
            );
            assert_eq!(plan_sigma(&StepSample::plain(0, 0), 0.3).unwrap().0, 0.3);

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
            let (got, aux) = plan_sigma(&d.sample(2, &sched), 0.1).unwrap();
            let aux = aux.expect("a perceptual path plans the step");
            assert!(
                aux.diffusion() && !aux.has_aux(),
                "reverted to a diffusion step"
            );
            assert_eq!(got, aux.noise_level() as f64);
            assert_ne!(got, 0.1, "the remapped level, not the sampled one");
        }

        /// The aux term is the depth loss of THE trainer's x0 estimate `x_t − σ·v`, recomputed
        /// independently. Mutation: `FlowX0MinusNoise` in `step_loss` ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_term_is_the_depth_loss_of_the_recovered_x0() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let _ = d.sample(1, &sched);
            let s2 = d.sample(2, &sched).plan(0.3).unwrap().unwrap();
            let sigma = s2.noise_level() as f64;
            let (l, _) = run(&f, sigma, Some(&s2));
            let (x_t, _) = flow_match::build_batch(&f.x0, &f.noise, sigma).unwrap();
            let t = Tensor::new(&[(sigma * 1000.0) as f32], &Device::Cpu).unwrap();
            let v = f
                .transformer
                .forward(&x_t, &f.conditioning.context, &f.conditioning.pooled, &t)
                .unwrap();
            let x0 = (&x_t - (v * sigma as f32 as f64).unwrap()).unwrap();
            let want = s2
                .aux_loss(&x0)
                .unwrap()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(l.aux.unwrap().to_bits(), want.to_bits());

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::aux_term_is_the_depth_loss_of_the_recovered_x0");
        }

        /// (c) Depth off is bit-identical to the pre-epic-2123 step (reproduced verbatim).
        /// Mutation: perturb the `None` combine ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn depth_off_is_bit_identical_to_the_legacy_step() {
            let f = fixture();
            let (l, g) = run(&f, 0.5, None);
            assert_eq!((l.diffusion, l.aux), (Some(l.total), None));
            let (x_t, target) = flow_match::build_batch(&f.x0, &f.noise, 0.5).unwrap();
            let t = Tensor::new(&[500f32], &Device::Cpu).unwrap();
            let prediction = f
                .transformer
                .forward(&x_t, &f.conditioning.context, &f.conditioning.pooled, &t)
                .unwrap();
            let loss = weighted_velocity_loss(&prediction, &target, None, false).unwrap();
            let legacy = loss.to_scalar::<f32>().unwrap();
            let lg = loss.backward().unwrap();
            assert_eq!(l.total.to_bits(), legacy.to_bits());
            for v in &f.vars {
                assert_eq!(grad_bits(&g, v), grad_bits(&lg, v));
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
        /// base + aux (SD3 has only the dense path; checkpointing is refused by `validate`).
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
            let tdir = tmp.path().join("transformer");
            std::fs::create_dir_all(&tdir).unwrap();
            std::fs::write(tdir.join("m.safetensors"), vec![0u8; 4096]).unwrap();
            let base = 4096u64;
            assert!(aux_memory_preflight(tmp.path(), &TrainingConfig::default(), 4, 1).is_ok());
            assert!(aux_memory_preflight(tmp.path(), &cfg, 4, base + small).is_ok());
            let e = aux_memory_preflight(tmp.path(), &cfg, 4, base + small - 1)
                .unwrap_err()
                .to_string();
            assert!(e.contains("perceptual"), "{e}");
        }

        /// (e) Both SD3.5 descriptors declare depth anchoring; depth off builds no path; a missing
        /// decoder dir names TAESD3. Mutation: `depth_anchoring: false` ⇒ red.
        #[test]
        fn descriptor_and_loader_errors() {
            assert!(large_descriptor().techniques.depth_anchoring);
            assert!(medium_descriptor().techniques.depth_anchoring);
            let dev = Device::Cpu;
            assert!(load_perceptual_path(&TrainingConfig::default(), &dev)
                .unwrap()
                .is_none());
            let tmp = tempfile::tempdir().unwrap();
            let mut cfg = depth_on();
            cfg.depth_anchoring.model_dir = Some(tmp.path().join("da2"));
            let e = load_perceptual_path(&cfg, &dev).err().unwrap().to_string();
            assert!(e.contains("TAESD3"), "{e}");
            cfg.perceptual_decoder_dir = Some(tmp.path().join("no-taesd3"));
            let e = load_perceptual_path(&cfg, &dev).err().unwrap().to_string();
            assert!(e.contains("TAESD3"), "{e}");
        }
    }

    mod block_swap_tests {
        use super::*;
        use crate::config::Sd3Config;
        use candle_gen::candle_nn::{VarBuilder, VarMap};
        use candle_gen::gen_core::TrainerBlockResidency;
        use gen_core_train::block_residency::{
            ResolvedBlockResidency, MODEL_OPTION_OPTIMIZED_COMPOSITION,
        };

        fn tiny_sd3_cfg() -> Sd3Config {
            Sd3Config {
                in_channels: 4,
                patch_size: 2,
                pos_embed_max_size: 4,
                inner_dim: 16,
                num_heads: 2,
                head_dim: 8,
                num_layers: 3,
                mlp_ratio: 2.0,
                qk_norm: true,
                context_pre_only_last: true,
                pooled_dim: 16,
                joint_attention_dim: 16,
                clip_l_dim: 8,
                clip_g_dim: 8,
                clip_concat_dim: 16,
                clip_seq_len: 4,
                t5_seq_len: 4,
                t5_dim: 16,
                timestep_channels: 16,
                dual_attention_layers: vec![0],
            }
        }

        fn build_tiny_transformer(cfg: &Sd3Config) -> Sd3Transformer {
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
            Sd3Transformer::new(cfg, vb).unwrap()
        }

        #[test]
        fn block_residency_planner_accounts_for_sd3_1_block_plus_trunk() {
            let sd3_cfg = tiny_sd3_cfg();
            let model = build_tiny_transformer(&sd3_cfg);
            let trunk = model.trunk_weight_bytes();
            assert!(trunk > 0);

            let mut cfg = TrainingConfig {
                gradient_checkpointing: true,
                block_residency: TrainerBlockResidency::Auto,
                ..Default::default()
            };
            let resident = model
                .block_residency_plan(&cfg, 1024, Some(100_000_000))
                .unwrap();
            assert_eq!(resident.residency, ResolvedBlockResidency::Resident);
            assert_eq!(resident.window_blocks, sd3_cfg.num_layers);

            let tight = resident.resident_estimated_device_bytes.saturating_sub(1);
            let auto_streamed = model.block_residency_plan(&cfg, 1024, Some(tight)).unwrap();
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
            let opt_streamed = model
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
            let sd3_cfg = tiny_sd3_cfg();
            let dev = Device::Cpu;
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let mut resident = Sd3Transformer::new(&sd3_cfg, vb.clone()).unwrap();
            let mut streamed = Sd3Transformer::new(&sd3_cfg, vb).unwrap();

            let suffixes: Vec<String> = vec![
                "to_q".into(),
                "to_out.0".into(),
                "add_q_proj".into(),
                "context_embedder".into(),
                "proj_out".into(),
            ];
            let set_res =
                build_adapt_lora_targets(&mut resident, &suffixes, 4, 4.0, 42, &dev).unwrap();
            let set_str =
                build_adapt_lora_targets(&mut streamed, &suffixes, 4, 4.0, 42, &dev).unwrap();
            streamed.offload_blocks_to_host().unwrap();

            let x0 = Tensor::randn(0f32, 0.5, (1, sd3_cfg.in_channels, 4, 4), &dev).unwrap();
            let noise = Tensor::randn(0f32, 0.5, (1, sd3_cfg.in_channels, 4, 4), &dev).unwrap();
            let conditioning = Sd3Conditioning {
                context: Tensor::randn(0f32, 0.5, (1, 4, sd3_cfg.joint_attention_dim), &dev)
                    .unwrap(),
                pooled: Tensor::randn(0f32, 0.5, (1, sd3_cfg.pooled_dim), &dev).unwrap(),
            };

            let (loss_res, grads_res, diag_res) = step_loss_and_grads_checkpointed(
                &resident,
                &x0,
                &conditioning,
                &noise,
                0.4,
                DType::F32,
                false,
                None,
                None,
                ResolvedBlockResidency::Resident,
                &set_res.vars,
            )
            .unwrap();
            assert_eq!(diag_res.block_stages, 0);

            let (loss_str, grads_str, diag_str) = step_loss_and_grads_checkpointed(
                &streamed,
                &x0,
                &conditioning,
                &noise,
                0.4,
                DType::F32,
                false,
                None,
                None,
                ResolvedBlockResidency::Streamed1Block,
                &set_str.vars,
            )
            .unwrap();
            assert_eq!(diag_str.peak_live_blocks, 1);
            assert_eq!(diag_str.block_stages, 2 * sd3_cfg.num_layers);
            assert_eq!(diag_str.teardown_syncs, 1);
            assert!(
                (loss_res - loss_str).abs() <= 1e-5,
                "loss mismatch: resident={loss_res} streamed={loss_str}"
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

    #[test]
    fn opt9_sd3_load_trainer_refuses_quant_by_default_and_admits_qlora_opt_in() {
        let dir = tempfile::tempdir().unwrap();
        for q in [Quant::Q4, Quant::Q8] {
            let default_spec =
                LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf())).with_quant(q);
            assert!(
                load_large(&default_spec).is_err(),
                "default LoadSpec must refuse {q:?}"
            );
            let opt_in_spec = default_spec.with_allow_quantized_base(true);
            assert!(
                load_large(&opt_in_spec).is_ok(),
                "allow_quantized_base=true must admit {q:?}"
            );
        }
    }

    #[test]
    fn opt9_sd3_dense_snapshot_retains_and_applies_admitted_quantize_on_training_load() {
        let cfg = Sd3Config {
            in_channels: 8,
            patch_size: 2,
            pos_embed_max_size: 4,
            inner_dim: 32,
            num_heads: 2,
            head_dim: 16,
            num_layers: 1,
            mlp_ratio: 2.0,
            qk_norm: true,
            context_pre_only_last: true,
            pooled_dim: 32,
            joint_attention_dim: 32,
            clip_l_dim: 16,
            clip_g_dim: 16,
            clip_concat_dim: 32,
            clip_seq_len: 4,
            t5_seq_len: 4,
            t5_dim: 32,
            timestep_channels: 32,
            dual_attention_layers: vec![],
        };
        let dir = tempfile::tempdir().unwrap();
        let transformer_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&transformer_dir).unwrap();
        std::fs::write(transformer_dir.join("config.json"), b"{}").unwrap();

        // Populate and save a dense safetensors checkpoint (no `quantization` config block).
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
        let _template = Sd3Transformer::new(&cfg, vb).unwrap();
        vm.save(transformer_dir.join("model.safetensors")).unwrap();

        let total_adaptable_base_bytes = |model: &mut Sd3Transformer| -> (u64, usize, usize) {
            let mut bytes = 0u64;
            let mut packed_count = 0usize;
            let mut dense_count = 0usize;
            model
                .visit_adaptable_mut(&mut |_path, lin| {
                    bytes = bytes.saturating_add(lin.base_weight_bytes());
                    if lin.is_packed() {
                        packed_count += 1;
                    } else {
                        dense_count += 1;
                    }
                    Ok(())
                })
                .unwrap();
            (bytes, packed_count, dense_count)
        };

        let mut dense_spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
        dense_spec.precision = Precision::Fp32;
        let dense_trainer = load_trainer_for(&dense_spec, Variant::Large).unwrap();
        assert_eq!(dense_trainer.quantize, None);
        assert!(!dense_trainer.base_is_packed);
        let mut dense_model = dense_trainer
            .pipeline()
            .with_cfg(cfg.clone())
            .load_training_transformer()
            .unwrap();
        assert!(!dense_model.is_packed());
        let (dense_bytes, dense_packed_count, _) = total_adaptable_base_bytes(&mut dense_model);
        assert_eq!(dense_packed_count, 0);

        let mut bytes_by_quant = Vec::new();
        for q in [Quant::Q4, Quant::Q8] {
            let opt_in_spec = dense_spec
                .clone()
                .with_quant(q)
                .with_allow_quantized_base(true);
            let trainer = load_trainer_for(&opt_in_spec, Variant::Large).unwrap();
            assert_eq!(trainer.quantize, Some(q));
            assert!(!trainer.base_is_packed);

            // Request validation must require explicit `qlora_quantized_base = true` even when the
            // snapshot on disk is dense, because `spec.quantize` quantizes the loaded base.
            let mut req_no_qlora = request();
            req_no_qlora.config.train_dtype = "f32".into();
            assert!(
                trainer.validate(&req_no_qlora).is_err(),
                "validate must require qlora_quantized_base=true for admitted {q:?} load"
            );
            let mut req_qlora = req_no_qlora;
            req_qlora.config.qlora_quantized_base = true;
            trainer.validate(&req_qlora).unwrap();

            let mut loaded = trainer
                .pipeline()
                .with_cfg(cfg.clone())
                .load_training_transformer()
                .unwrap();
            assert!(
                loaded.is_packed(),
                "training transformer loaded with {q:?} must be quantized"
            );
            let (q_bytes, q_packed_count, _) = total_adaptable_base_bytes(&mut loaded);
            assert!(
                q_packed_count > 0,
                "expected quantized projections for {q:?}, got 0"
            );
            assert!(
                q_bytes < dense_bytes,
                "{q:?} base bytes ({q_bytes}) must be smaller than dense ({dense_bytes})"
            );
            bytes_by_quant.push((q, q_bytes));
        }
        assert!(
            bytes_by_quant[0].1 < bytes_by_quant[1].1,
            "Q4 base bytes ({}) must be smaller than Q8 ({})",
            bytes_by_quant[0].1,
            bytes_by_quant[1].1
        );
    }
}
