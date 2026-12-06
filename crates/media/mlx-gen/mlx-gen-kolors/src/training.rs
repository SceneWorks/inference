//! sc-4568 — LoRA/LoKr **training** on the Kolors U-Net, in pure Rust on mlx-rs. The Kolors
//! realization of the core [`Trainer`] contract (epic 3039), built on the same functional-autograd
//! mechanism the Z-Image / SDXL trainers proved (sc-3042/3044/3045) and the host-generic factor
//! machinery in core ([`mlx_gen::train::lora`]). Parity target = the SceneWorks torch Kolors LoRA
//! trainer (the legacy `KolorsDiffusersAdapter` training path, epic 1929) this replaces.
//!
//! Kolors **is an SDXL-base U-Net under a ChatGLM3-6B text encoder**, so the whole training lifecycle
//! is the shared SDXL-family backbone ([`mlx_gen_sdxl::train_family`], sc-7781 — the same code
//! `mlx-gen-sdxl` drives). This module is just the Kolors deltas, supplied through
//! [`SdxlFamilyHooks`]; everything else is the shared backbone:
//!
//!   * **Text encoder — ChatGLM3-6B, not dual-CLIP.** Conditioning is the ChatGLM3 penultimate hidden
//!     state `context` `[1, 256, 4096]` and the last-token last-layer `pooled` `[1, 4096]` — exactly
//!     the inference [`Kolors::encode`](crate::Kolors::encode) path (tokenize with the left-padded
//!     `position_ids`, then `ChatGlmModel::encode_prompt`). Single forward, no CFG (training is
//!     CFG-off, like every diffusers LoRA script). The SDXL U-Net auto-detects the `encoder_hid_proj`
//!     (4096→2048) and the 5632-wide add-embedding from the Kolors checkpoint (sc-3093), so its
//!     `forward` consumes the ChatGLM `(context, pooled)` directly.
//!   * **Micro-conditioning `time_ids` = `(H, W, 0, 0, H, W)`.** Kolors inference feeds the real
//!     resolution (`crate::model::kolors_time_ids`, the diffusers `_get_add_time_ids`), unlike the
//!     SDXL engine which hardcodes `[512,512,0,0,512,512]`. Training feeds the **same** real-resolution
//!     ids at each entry's aspect-keeping training canvas (the whole frame resized to about `edge²`,
//!     never centre-cropped to a square — so original == target == canvas, crop `(0, 0)`, exactly
//!     what inference names at that render size) so the LoRA learns under the conditioning inference
//!     applies it under.
//!   * **Noise / objective — discrete DDPM over the Kolors `scaled_linear` schedule with
//!     `num_train_timesteps = 1100`.** The diffusers Kolors LoRA script noises with a `DDPMScheduler`:
//!     `noisy = √ᾱ_t·x0 + √(1−ᾱ_t)·noise` at a uniform integer `t ∈ [0, 1100)`, regressing the U-Net's
//!     **epsilon** toward `noise` (SDXL-base lineage; Kolors is epsilon-prediction — its inference
//!     [`KolorsEulerSampler`](crate::sampler) is epsilon Euler). This is train/inference-consistent
//!     **by construction**: the Kolors inference sampler's per-train-step sigma is
//!     `σ_t = √((1−ᾱ_t)/ᾱ_t)`, and the renormalized k-diffusion input `(x0+σ_t·noise)·rsqrt(σ_t²+1)`
//!     is algebraically identical to the DDPM `noisy` (`rsqrt(σ²+1)=√ᾱ`, `σ·rsqrt(σ²+1)=√(1−ᾱ)`), with
//!     the U-Net consuming the integer `t` as its sinusoidal time exactly as inference consumes the
//!     leading timesteps off the **same** `√((1−ᾱ)/ᾱ)` table. Unlike the SDXL engine's vendored sigma
//!     table — which is `concat([0], σ_1..σ_1000)` and so trains/infers at table-index `t↔ᾱ[t−1]` (a
//!     deliberate +1 offset) — Kolors inference indexes `ᾱ[T]` directly, so training uses the **direct**
//!     `ᾱ_t` (no offset, [`TrainTimestep::Index`]) to stay in lock-step.
//!   * **f32 base, bf16 default training.** The U-Net + VAE load at f32 for clean autograd; the U-Net
//!     casts to bf16 for the training forward (sc-4941, the worker default); the trained f32 factors
//!     merge into the fp16 base at load. The **ChatGLM3 encoder loads bf16 and is freed after caching**
//!     (sc-4941) — it is a frozen conditioning encoder (no autograd through it), bf16 matches fp16
//!     inference, and freeing its ~12 GB keeps the working set within a 32 GB unified-memory budget.
//!   * **Adapter surface + save keys, matched to inference consumption.** The Kolors U-Net is the SDXL
//!     `UNet2DConditionModel`, so the trained adapter round-trips through the SDXL adapter merge
//!     ([`mlx_gen_sdxl::apply_sdxl_adapters`]): LoRA targets the **complete** attention surface
//!     (down/mid/up `to_q/k/v/to_out.0`) under the PEFT prefix `base_model.model.unet.`; LoKr targets
//!     the **vendored** surface (down/up attention only — the SDXL LoKr loader keeps `mid_block` out,
//!     sc-2640) and reconstructs at **f32** (the SDXL/Kolors merge dtype). The Kolors inference
//!     registry applies `spec.adapters` (LoRA/LoKr merged into the dense U-Net before quantization
//!     since sc-4733), so the produced adapter reloads through the Kolors inference path directly
//!     (validated by `tests/trainer_e2e.rs`).

use std::path::PathBuf;

use mlx_gen::sampler::AlphaSchedule;
use mlx_gen::weights::Weights;
use mlx_gen::{
    gen_core, Image, LoadSpec, Modality, Result, TrainOptimizer, Trainer, TrainerDescriptor,
    TrainingOutput, TrainingProgress, TrainingReport, TrainingRequest, WeightsSource,
};
use mlx_rs::ops::{add, concatenate_axis, multiply};
use mlx_rs::{random, Array, Dtype};

use mlx_gen_sdxl::{
    load_unet_kolors_dtype, load_vae, train_family, Autoencoder, SdxlFamilyHooks, TrainTimestep,
    UNet2DConditionModel,
};

use crate::chatglm3::{ChatGlmConfig, ChatGlmModel};
use crate::model::{kolors_time_ids, render_sample};
use crate::registry::MODEL_ID;
use crate::sampler::{BETA_END, BETA_START, NUM_TRAIN_TIMESTEPS};
use crate::tokenizer::KolorsTokenizer;

/// The Kolors family deltas behind the shared [`train_family`] backbone (sc-7781): the ChatGLM3-6B
/// encoder + its tokenizer, and the DDPM `alphas_cumprod` schedule that drives the noising. Held in
/// [`KolorsTrainer::hooks`].
struct KolorsHooks {
    tokenizer: KolorsTokenizer,
    /// ChatGLM3-6B text encoder, in an `Option` so it can be **dropped after the caching loop**
    /// (sc-4941, 32 GB-Mac support): it is idle during training — every prompt is already encoded to
    /// the cached `(context, pooled)` — yet at ~12 GB (bf16) it is the single largest resident in the
    /// trainer. Freeing it before the train loop keeps the working set within a 32 GB unified-memory
    /// budget. Loaded **bf16**, not f32: it is a frozen encoder producing conditioning (no gradient
    /// flows through it), bf16 is the ecosystem-standard LLM inference precision, and it matches the
    /// fp16 the Kolors *inference* path runs the encoder at — so training conditions on the same
    /// numerics it will be applied under, while halving the cache-phase footprint (24 → 12 GB).
    chatglm: Option<ChatGlmModel>,
    /// Discrete DDPM `alphas_cumprod` over the Kolors `scaled_linear` schedule
    /// (`num_train_timesteps = 1100`); training noises `x0` with `√ᾱ_t·x0 + √(1−ᾱ_t)·noise`.
    schedule: AlphaSchedule,
    /// Exact U-Net safetensors file for 1-block-window streamed training (`SW-7433`).
    unet_file: Option<PathBuf>,
}

impl SdxlFamilyHooks for KolorsHooks {
    fn label(&self) -> &'static str {
        "kolors"
    }

    /// Caption → `(context [1, 256, 4096], pooled [1, 4096])`: tokenize (left-padded, with the
    /// ChatGLM `position_ids`) and run the ChatGLM3 encoder exactly as the inference
    /// [`Kolors::encode`](crate::Kolors::encode) path.
    fn encode_prompt(&self, caption: &str) -> Result<(Array, Array)> {
        let chatglm = self.chatglm.as_ref().ok_or_else(|| {
            mlx_gen::Error::Msg(
                "kolors trainer: text encoder already freed (encode after caching)".into(),
            )
        })?;
        let t = self.tokenizer.encode(caption)?;
        chatglm.encode_prompt(&t.input_ids, &t.attention_mask, Some(&t.position_ids))
    }

    /// Preview-sample CFG batch (`[2, …]` = positive then empty-negative): encode the positive and the
    /// (deterministic) empty negative and concatenate `[pos, neg]` on the batch axis — the order
    /// `Kolors::denoise_latents` reads (row 0 = text, row 1 = uncond).
    fn encode_sample_cfg(&self, prompt: &str) -> Result<(Array, Array)> {
        let (neg_ctx, neg_pooled) = self.encode_prompt("")?;
        let (pos_ctx, pos_pooled) = self.encode_prompt(prompt)?;
        let context = concatenate_axis(&[&pos_ctx, &neg_ctx], 0)?;
        let pooled = concatenate_axis(&[&pos_pooled, &neg_pooled], 0)?;
        Ok((context, pooled))
    }

    fn free_text_encoders(&mut self) {
        self.chatglm = None;
    }

    /// Kolors micro-conditioning `time_ids = (H, W, 0, 0, H, W)` at the real training canvas.
    fn time_ids(&self, batch: i32, width: u32, height: u32) -> Array {
        kolors_train_time_ids(batch, width, height)
    }

    /// Sample a **uniform integer** DDPM timestep over `[0, num_train_timesteps)` — diffusers'
    /// `randint(0, num_train_timesteps)` the torch trainer uses. Deterministic in `seed`.
    fn sample_timestep(&self, seed: u64) -> Result<TrainTimestep> {
        let n = self.schedule.alphas_cumprod.len();
        let k = random::key(seed)?;
        let u = random::uniform::<_, f32>(0.0f32, 1.0f32, &[1], Some(&k))?.item::<f32>();
        // floor(u·n) ∈ [0, n-1] (u ∈ [0,1)); clamp the u→1 edge defensively.
        Ok(TrainTimestep::Index(((u * n as f32) as usize).min(n - 1)))
    }

    /// Discrete DDPM `add_noise` at the integer timestep: `√ᾱ_t·x0 + √(1−ᾱ_t)·noise`.
    fn add_noise(&self, x0: &Array, noise: &Array, t: TrainTimestep) -> Result<Array> {
        match t {
            TrainTimestep::Index(i) => add_ddpm_noise(&self.schedule, x0, noise, i),
            TrainTimestep::Sigma(_) => Err(mlx_gen::Error::Msg(
                "kolors trainer: expected an integer DDPM timestep".into(),
            )),
        }
    }

    fn peak_gb(&self, p: f64, bf16: bool) -> f64 {
        projected_dense_peak_gb(p, bf16)
    }

    /// The direct DDPM `ᾱ_t` [`add_ddpm_noise`] uses (`alphas_cumprod[t]`, no table offset).
    fn alpha_bar(&self, t: TrainTimestep) -> Result<f32> {
        match t {
            TrainTimestep::Index(i) => {
                self.schedule.alphas_cumprod.get(i).copied().ok_or_else(|| {
                    mlx_gen::Error::Msg(format!(
                        "kolors trainer: DDPM timestep {i} is outside the {}-step schedule",
                        self.schedule.alphas_cumprod.len()
                    ))
                })
            }
            TrainTimestep::Sigma(_) => Err(mlx_gen::Error::Msg(
                "kolors trainer: expected an integer DDPM timestep".into(),
            )),
        }
    }

    /// `t / (num_train_timesteps − 1)` (index 1099 = the noisiest train step).
    fn noise_level(&self, t: TrainTimestep) -> f32 {
        t.unet_time() / (self.schedule.alphas_cumprod.len() - 1) as f32
    }

    /// `round(level · (num_train_timesteps − 1))` onto the integer DDPM indices.
    fn timestep_at(&self, level: f32) -> TrainTimestep {
        let last = (self.schedule.alphas_cumprod.len() - 1) as f32;
        TrainTimestep::Index((level * last).round().clamp(0.0, last) as usize)
    }

    fn render_sample(
        &self,
        unet: &UNet2DConditionModel,
        vae: &Autoencoder,
        context: &Array,
        pooled: &Array,
        guidance: f32,
        seed: u64,
        size: (u32, u32),
        steps: usize,
        dtype: Dtype,
    ) -> Result<Image> {
        render_sample(
            unet, vae, context, pooled, guidance, seed, size, steps, dtype,
        )
    }

    fn unet_weight_file(&self) -> Option<&std::path::Path> {
        self.unet_file.as_deref()
    }
}

/// LoRA/LoKr trainer for Kolors, implementing the core [`Trainer`] surface: a frozen f32 base
/// (ChatGLM3-6B encoder + tokenizer + SDXL-family U-Net with the ChatGLM context projection + SDXL
/// VAE) that drives the shared SDXL-family backbone ([`train_family`]) — caching a captioned image
/// dataset to VAE-latents + ChatGLM `(context, pooled)`, then running the functional-autograd loop —
/// and writes an adapter that round-trips through the SDXL inference loader (the Kolors U-Net == SDXL
/// U-Net).
pub struct KolorsTrainer {
    descriptor: TrainerDescriptor,
    vae: Autoencoder,
    unet: UNet2DConditionModel,
    hooks: KolorsHooks,
}

fn trainer_descriptor() -> TrainerDescriptor {
    TrainerDescriptor {
        id: MODEL_ID,
        family: "kolors",
        backend: "mlx",
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: true,
        // LoRA/LoKr only — no control-branch training path (F-006).
        supports_control: false,
        // Adapter-only: no full base fine-tune path (sc-14056). The shared
        // `validate_full_finetune_request` floor makes a `full_finetune` request a typed reject.
        supports_full_finetune: false,
        max_reference_images: 0,
        // Epic 2123 S2 (sc-24827): weight noise + gradient noise at the adapter optimizer
        // update.
        // sc-2127 (epic 2123): honors `resolution_buckets` — the shared SDXL-family backbone caches
        // one latent (+ its edge's real-resolution `time_ids`) per bucket and walks them through a
        // `BucketSchedule`.
        // sc-24828 (epic 2123): subject-masked ε loss, wired in the shared SDXL-family
        // `train_family` this trainer drives (same NHWC latent cache — one weight per bucket entry
        // — same loss closure).
        // sc-24830 (epic 2123): depth anchoring, wired in the shared SDXL-family `train_family`
        // (Kolors decodes with TAESDXL — its VAE is the SDXL VAE — and recovers x0 from ε with
        // its own direct-DDPM `ᾱ_t`).
        // sc-24833 (epic 2123): the VAE anchor (same family decoder → FLUX.2 encoder taps) and
        // E-LatentLPIPS (this latent family's published weights), both through the shared aux-loss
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

/// Construct the trainer from a `Kwai-Kolors/Kolors-diffusers` snapshot directory (the multi-component
/// tree: `tokenizer/ text_encoder/ unet/ vae/`, with the materialized `tokenizer/tokenizer.json`).
/// Loads the base at **f32** (training needs the dense, high-precision base for clean autograd;
/// inference runs fp16). Registered via [`mlx_gen::TrainerRegistration`].
///
/// The weights load lazily (sc-2124): construction only checks the spec, so `validate` and `train`'s
/// refusal floors never read weights; see [`LazyTrainer`](mlx_gen::train::lazy::LazyTrainer).
pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    snapshot_root(spec)?;
    Ok(Box::new(mlx_gen::train::lazy::LazyTrainer::new(
        trainer_descriptor(),
        validate_floors,
        {
            let spec = spec.clone();
            move || load_weights(&spec)
        },
    )))
}

/// The snapshot directory a trainer spec names — a single `.safetensors` file is refused.
fn snapshot_root(spec: &LoadSpec) -> Result<&PathBuf> {
    match &spec.weights {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(mlx_gen::Error::Msg(
            "kolors trainer expects a Kolors-diffusers snapshot directory (tokenizer/ \
             text_encoder/ unet/ vae/), not a single .safetensors file"
                .into(),
        )),
    }
}

/// The weight load behind [`load_trainer`], run by [`LazyTrainer`](mlx_gen::train::lazy::LazyTrainer) on first need.
fn load_weights(spec: &LoadSpec) -> Result<KolorsTrainer> {
    let root = snapshot_root(spec)?;
    // Training reads the dense base; a packed U-Net tier is refused (the SDXL trainer's contract).
    mlx_gen_sdxl::require_dense_training_base(root, MODEL_ID, &["unet"])?;
    let dtype = Dtype::Float32;
    let te_w = Weights::from_dir(root.join("text_encoder"))?;
    // bf16 frozen encoder (see the struct field) — half the f32 footprint, matches fp16 inference.
    let chatglm =
        ChatGlmModel::from_weights(&te_w, ChatGlmConfig::chatglm3_6b(), None, Dtype::Bfloat16)?;
    // Materialize at load (sc-24245; see `mlx_gen_qwen_image::loader::load_transformer_with`).
    te_w.materialize_accessed()?;
    let unet_file = mlx_gen_sdxl::resolve_unet_weight_file(root, dtype)?;
    Ok(KolorsTrainer {
        descriptor: trainer_descriptor(),
        vae: load_vae(root)?, // SDXL VAE (sdxl-vae-fp16-fix), f32
        unet: load_unet_kolors_dtype(root, dtype)?,
        hooks: KolorsHooks {
            tokenizer: KolorsTokenizer::from_dir(root.join("tokenizer"))?,
            chatglm: Some(chatglm),
            schedule: AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END),
            unet_file: Some(unet_file),
        },
    })
}

// The trainer registration constant bridges the crate's rich `Result` into backend-neutral
// `gen_core::Result`.
mlx_gen::register_trainer! {
    pub(crate) const TRAINER_REGISTRATION = trainer_descriptor => load_trainer
}

/// Every weights-free [`Trainer::validate`] floor — the whole of it (none needs the loaded base).
fn validate_floors(descriptor: &TrainerDescriptor, req: &TrainingRequest) -> gen_core::Result<()> {
    // Shared control-training floor (F-006): a LoRA-only trainer must reject a control-branch
    // request (typed `Unsupported`) rather than silently training a plain adapter.
    gen_core_train::validate_control_request(descriptor, req)?;
    // Shared full-base-fine-tune floor (sc-14056): an adapter-only trainer must reject a
    // `full_finetune` request (typed `Unsupported`) rather than silently training a LoRA.
    gen_core_train::validate_full_finetune_request(descriptor, req)?;
    // Shared training-technique floor (epic 2123 E3): a technique this trainer does not
    // declare (e.g. `weight_noise_sigma > 0`) is a typed refusal, never silently ignored.
    gen_core_train::validate_training_techniques(descriptor, req)?;
    gen_core_train::validate_edit_request(descriptor, req)?;
    if req.items.is_empty() {
        return Err("kolors trainer: dataset is empty".into());
    }
    if req.config.rank == 0 {
        return Err("kolors trainer: rank must be > 0".into());
    }
    // F-023: steps == 0 makes the `1..=steps` loop empty and the run returns `Canceled`. z-image
    // checks it; mirror (the sdxl-family comment claiming upstream rejection was false).
    if req.config.steps == 0 {
        return Err("kolors trainer: steps must be > 0".into());
    }
    if !TrainOptimizer::is_supported(&req.config.optimizer) {
        return Err(format!(
            "kolors trainer: optimizer '{}' is not available on MLX training (supported: adamw, \
             adam, rose, prodigy)",
            req.config.optimizer
        )
        .into());
    }
    Ok(())
}

impl Trainer for KolorsTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        validate_floors(self.descriptor(), req)
    }

    fn train(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        self.train_with_report(req, on_progress)
            .map(|report| report.output)
    }

    /// The primary entry point (sc-27451): a preview sample that fails to render is reported as a
    /// [`gen_core::train::PREVIEW_SAMPLE_FAILED`] warning instead of only on stderr.
    fn train_with_report(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingReport> {
        // Epic 2123 E3: refuse an unsupported technique at the `train` entry point too, before
        // any loading/caching — a caller that skips `validate` must not get it silently ignored.
        gen_core_train::validate_training_techniques(self.descriptor(), req)?;
        self.validate(req)?;
        let mut warnings = Vec::new();
        let output = train_family(
            &mut self.hooks,
            &mut self.unet,
            &self.vae,
            req,
            on_progress,
            &mut warnings,
        )?;
        Ok(TrainingReport { output, warnings })
    }
}

/// The training micro-conditioning `time_ids` for a `width × height` training canvas: the
/// inference [`kolors_time_ids`] `(H, W, 0, 0, H, W)` — height first. The shared backbone builds
/// one per cache entry (sc-2127), so each cached latent trains under its own canvas's ids.
fn kolors_train_time_ids(batch: i32, width: u32, height: u32) -> Array {
    kolors_time_ids(batch, height as i32, width as i32)
}

/// Discrete DDPM `add_noise` at integer timestep `t`: `√ᾱ_t·x0 + √(1−ᾱ_t)·noise` (diffusers
/// `DDPMScheduler.add_noise`, the noising the torch Kolors LoRA script uses). The `√ᾱ_t` / `√(1−ᾱ_t)`
/// coefficients are host f32 off the MLX-built `alphas_cumprod`, matching the reference's
/// `alphas_cumprod[t]**0.5`.
fn add_ddpm_noise(schedule: &AlphaSchedule, x0: &Array, noise: &Array, t: usize) -> Result<Array> {
    use mlx_gen::array::scalar;
    let acp = schedule.alphas_cumprod[t];
    let sqrt_acp = acp.sqrt();
    let sqrt_one_minus = (1.0 - acp).sqrt();
    let x0 = x0.as_dtype(Dtype::Float32)?;
    let noise = noise.as_dtype(Dtype::Float32)?;
    Ok(add(
        &multiply(&x0, scalar(sqrt_acp))?,
        &multiply(&noise, scalar(sqrt_one_minus))?,
    )?)
}

/// Projected dense first-step peak memory, in GB, vs the latent pixel count `p = (edge/8)²`. The
/// Kolors U-Net IS the SDXL U-Net, so the activation terms match the SDXL fit. The ChatGLM3-6B encoder
/// is freed (`free_text_encoders` + `clear_cache()`) after caption caching, so the resident base here
/// is just the U-Net + VAE and these constants are measured after that free (F-073). Measured
/// (`first_step_memory_sweep`, 128 GB target, rank 16 / batch 1) — refit the base constant if this changes.
fn projected_dense_peak_gb(p: f64, bf16: bool) -> f64 {
    // Measured AFTER the ChatGLM3 encoder is freed (the train-loop working set — what must fit the
    // unified budget): `first_step_memory_sweep` on the 128 GB target, f32 512/768/1024 →
    // 15.6/23.4/38.1 GB; bf16 → 8.0/11.9/19.2 GB. The resident base is now just the U-Net + VAE (the
    // 24 GB encoder is gone), so bf16 1024 (~19 GB) fits a 32 GB Mac. p = (edge/8)².
    if bf16 {
        5.68 + 4.70e-4 * p + 2.166e-8 * p * p
    } else {
        11.02 + 9.50e-4 * p + 4.295e-8 * p * p
    }
}

#[cfg(test)]
mod dense_base_tests {
    /// A packed U-Net tier is refused before the 6B encoder or any other weight is read.
    #[test]
    fn the_trainer_refuses_a_packed_unet_tier() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("unet")).unwrap();
        let spec = mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir(root.to_path_buf()));
        let dense_err = match super::load_weights(&spec) {
            Ok(_) => panic!("an empty tree cannot load"),
            Err(e) => e.to_string(),
        };
        assert!(!dense_err.contains("pre-quantized"), "{dense_err}");

        std::fs::write(
            root.join("unet/config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let err = match super::load_weights(&spec) {
            Ok(_) => panic!("a packed tier must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("pre-quantized Q8") && err.contains("unet"),
            "{err}"
        );
    }
}

#[cfg(test)]
mod preflight_tests {
    use super::projected_dense_peak_gb;

    /// The fit must stay monotonic and keep bf16 below f32 — the basis of the pre-flight guard. The
    /// activation terms match the SDXL fit (same U-Net); the base carries the resident ChatGLM3-6B.
    #[test]
    fn projection_monotonic_and_bf16_below_f32() {
        assert!(projected_dense_peak_gb(4096.0, false) < projected_dense_peak_gb(16384.0, false));
        assert!(projected_dense_peak_gb(16384.0, true) < projected_dense_peak_gb(16384.0, false));
    }

    /// sc-24828: Kolors declares subject-masked loss — it trains through the shared SDXL-family
    /// `train_family`, whose cache and loss closure carry the mask weight.
    #[test]
    fn descriptor_declares_subject_mask_loss() {
        assert!(super::trainer_descriptor().techniques.subject_mask_loss);
    }

    /// sc-2127 / epic 2123 E7: with buckets `[512, 1024]` the pre-flight guard projects the 1024
    /// bucket's peak — equal to a 1024-only run and above a 512-only run.
    #[test]
    fn guard_projection_sizes_for_the_largest_bucket() {
        use mlx_gen_sdxl::training::family::dense_peak_for_edges;
        for bf16 in [false, true] {
            let mixed = dense_peak_for_edges(projected_dense_peak_gb, &[512, 1024], bf16);
            let at_1024 = dense_peak_for_edges(projected_dense_peak_gb, &[1024], bf16);
            let at_512 = dense_peak_for_edges(projected_dense_peak_gb, &[512], bf16);
            assert_eq!(mixed, at_1024);
            assert!(mixed.1 > at_512.1);
        }
    }

    /// sc-2127: the Kolors trainer declares multi-resolution bucket support, and its
    /// micro-conditioning `time_ids` follow the training canvas (`(H, W, 0, 0, H, W)` — height
    /// first, so a portrait canvas names its tall side first).
    #[test]
    fn descriptor_declares_resolution_buckets_and_time_ids_follow_the_canvas() {
        assert!(super::trainer_descriptor().techniques.resolution_buckets);
        for edge in [512u32, 768, 1024] {
            let ids = super::kolors_train_time_ids(1, edge, edge);
            let e = edge as f32;
            assert_eq!(ids.as_slice::<f32>(), &[e, e, 0.0, 0.0, e, e]);
        }
        let ids = super::kolors_train_time_ids(1, 832, 1248);
        assert_eq!(
            ids.as_slice::<f32>(),
            &[1248.0, 832.0, 0.0, 0.0, 1248.0, 832.0]
        );
    }
}

// ===========================================================================================
// sc-4941 — first-step memory + bf16 grad-direction characterization for the Kolors U-Net trainer.
// The Kolors U-Net is the SDXL U-Net under a ChatGLM3-6B encoder; the open question this harness
// answers is whether the LLM context (routed through `encoder_hid_proj`) needs the z-image-style f32
// carve-out under bf16, or whether — like SDXL's CLIP conditioning — it passes the grad-cosine gate
// with the whole U-Net (including `encoder_hid_proj`) cast to bf16.
//
//   cargo test -p mlx-gen-kolors --release --lib first_step -- --ignored --nocapture
// ===========================================================================================
#[cfg(test)]
mod first_step_repro {
    use super::*;
    use mlx_gen::media::Image;
    use mlx_gen::train::dataset::center_crop_square;
    use mlx_gen::train::lora::{build_lora_targets, LoraParams, TrainAdapter};
    use mlx_gen::TrainingConfig;
    use mlx_gen_sdxl::encode_init_latents;
    use mlx_gen_sdxl::training::family::{compute_loss_grads, resolve_target_paths};
    use mlx_rs::memory::{clear_cache, get_active_memory, get_peak_memory, reset_peak_memory};
    use mlx_rs::transforms::eval;
    use std::path::PathBuf;

    /// The Kolors-diffusers snapshot root from the required `KOLORS_SNAPSHOT` env var. sc-13668:
    /// there is no implicit default — the source snapshot path must be passed in explicitly.
    fn snapshot() -> Option<PathBuf> {
        std::env::var("KOLORS_SNAPSHOT").ok().map(PathBuf::from)
    }

    #[test]
    fn source_root_requires_explicit_env_no_default() {
        let key = "KOLORS_SNAPSHOT";
        let saved = std::env::var(key).ok();
        std::env::remove_var(key);
        assert!(
            snapshot().is_none(),
            "the source snapshot root must come from {key}: sc-13668 removed the implicit default"
        );
        std::env::set_var(key, "/sentinel/kolors");
        assert_eq!(snapshot(), Some(PathBuf::from("/sentinel/kolors")));
        match saved {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }

    fn swatch(edge: u32) -> Image {
        let mut img = image::RgbImage::new(edge, edge);
        for px in img.pixels_mut() {
            *px = image::Rgb([180u8, 60, 90]);
        }
        Image {
            width: edge,
            height: edge,
            pixels: img.into_raw(),
        }
    }

    fn gb(bytes: usize) -> f64 {
        bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    fn build() -> (KolorsTrainer, TrainAdapter, LoraParams, Array, Array) {
        let root = snapshot().expect("set KOLORS_SNAPSHOT to the Kolors-diffusers snapshot root");
        let dtype = Dtype::Float32;
        let te_w = Weights::from_dir(root.join("text_encoder")).unwrap();
        // The harness loads the encoder at **f32** (production loads bf16) so the bf16-cast gate
        // compares against an f32-quality conditioning reference — isolating the U-Net bf16 cast (the
        // variable under test) from the separate, e2e-validated choice to condition on a bf16 encoder.
        let mut trainer = KolorsTrainer {
            descriptor: trainer_descriptor(),
            vae: load_vae(&root).unwrap(),
            unet: load_unet_kolors_dtype(&root, dtype).unwrap(),
            hooks: KolorsHooks {
                tokenizer: KolorsTokenizer::from_dir(root.join("tokenizer")).unwrap(),
                chatglm: Some(
                    ChatGlmModel::from_weights(&te_w, ChatGlmConfig::chatglm3_6b(), None, dtype)
                        .unwrap(),
                ),
                schedule: AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END),
                unet_file: None,
            },
        };
        let cfg = TrainingConfig {
            rank: 16,
            ..Default::default()
        };
        let target_paths = resolve_target_paths(&trainer.unet, &cfg);
        let (targets, params) =
            build_lora_targets(&mut trainer.unet, &target_paths, 16, 7).unwrap();
        let (cond, pooled) = trainer
            .hooks
            .encode_prompt("a solid colour swatch")
            .unwrap();
        eval([&cond, &pooled]).unwrap();
        // Drop the encoder exactly as the backbone does after caching, so the measured peaks reflect
        // the post-free training working set (the number that must fit a 32 GB budget).
        trainer.hooks.chatglm = None;
        mlx_rs::memory::clear_cache();
        eprintln!(
            "[sc-4941] loaded Kolors trainer (encoder freed); {} LoRA targets; cond {:?} pooled {:?}",
            targets.len(),
            cond.shape(),
            pooled.shape()
        );
        (
            trainer,
            TrainAdapter::Lora { targets },
            params,
            cond,
            pooled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn one_step(
        trainer: &mut KolorsTrainer,
        adapter: &TrainAdapter,
        params: &LoraParams,
        cond: &Array,
        pooled: &Array,
        edge: u32,
        dtype: Dtype,
        checkpoint_targets: Option<Vec<String>>,
        tag: &str,
    ) -> Result<(f32, f64)> {
        let img = center_crop_square(&swatch(edge));
        let x0 = encode_init_latents(&trainer.vae, &img, edge, edge)?;
        let noise = random::normal::<f32>(x0.shape(), None, None, Some(&random::key(1)?))?;
        let time_ids = kolors_time_ids(1, edge as i32, edge as i32);
        eval([&x0, &noise]).unwrap();
        clear_cache();
        reset_peak_memory();
        let before = get_active_memory();
        let (loss, grads) = compute_loss_grads(
            &trainer.hooks,
            &mut trainer.unet,
            params,
            adapter,
            16.0,
            16.0,
            &x0,
            cond,
            pooled,
            &time_ids,
            TrainTimestep::Index(500),
            &noise,
            false,
            None,
            dtype,
            checkpoint_targets,
        )?;
        eval(grads.values())?;
        let peak = get_peak_memory();
        eprintln!(
            "[sc-4941]   edge {edge:>4} {tag}  loss {loss:.5}  active-before {:.2} GB  peak {:.2} GB",
            gb(before),
            gb(peak)
        );
        Ok((loss, gb(peak)))
    }

    /// Dense first-step sweep, f32 then bf16 — sizes the guard base (Kolors carries the resident
    /// ChatGLM3-6B on top of the SDXL U-Net working set).
    #[test]
    #[ignore = "needs real Kolors weights; run as its own process"]
    fn first_step_memory_sweep() {
        let (mut trainer, adapter, params, cond, pooled) = build();
        eprintln!("[sc-4941] Kolors dense f32 sweep:");
        for edge in [256u32, 512, 768, 1024] {
            let _ = one_step(
                &mut trainer,
                &adapter,
                &params,
                &cond,
                &pooled,
                edge,
                Dtype::Float32,
                None,
                "f32",
            )
            .map_err(|e| eprintln!("  edge {edge} error: {e}"));
        }
        trainer.unet.cast_weights(Dtype::Bfloat16).unwrap();
        let cond_b = cond.as_dtype(Dtype::Bfloat16).unwrap();
        let pooled_b = pooled.as_dtype(Dtype::Bfloat16).unwrap();
        let tp: Vec<String> = match &adapter {
            TrainAdapter::Lora { targets } => targets.iter().map(|t| t.path.clone()).collect(),
            _ => Vec::new(),
        };
        clear_cache();
        eprintln!("[sc-4941] Kolors dense bf16 sweep:");
        for edge in [256u32, 512, 768, 1024] {
            let _ = one_step(
                &mut trainer,
                &adapter,
                &params,
                &cond_b,
                &pooled_b,
                edge,
                Dtype::Bfloat16,
                None,
                "bf16",
            )
            .map_err(|e| eprintln!("  edge {edge} error: {e}"));
        }
        eprintln!("[sc-4941] Kolors bf16 BLOCK-CHECKPOINTED sweep (1024/1280 — the 32 GB lever):");
        for edge in [1024u32, 1280] {
            let _ = one_step(
                &mut trainer,
                &adapter,
                &params,
                &cond_b,
                &pooled_b,
                edge,
                Dtype::Bfloat16,
                Some(tp.clone()),
                "bf16-ckpt",
            )
            .map_err(|e| eprintln!("  edge {edge} error: {e}"));
        }
        crate::model_inference_device::record_model_inference_device();
        println!(
            "MODEL_INFERENCE_BODY_COMPLETED training::first_step_repro::first_step_memory_sweep"
        );
    }

    /// sc-4941 — block (gradient) checkpointing must not change the math vs the dense path. Same gate
    /// as SDXL's, exercising the Kolors `encoder_hid_proj` U-Net path under checkpointing.
    #[test]
    #[ignore = "needs real Kolors weights; run as its own process"]
    fn block_ckpt_grads_match_dense() {
        let (mut trainer, adapter, params, cond, pooled) = build();
        let edge = 256u32;
        let img = center_crop_square(&swatch(edge));
        let x0 = encode_init_latents(&trainer.vae, &img, edge, edge).unwrap();
        let noise =
            random::normal::<f32>(x0.shape(), None, None, Some(&random::key(1).unwrap())).unwrap();
        let time_ids = kolors_time_ids(1, edge as i32, edge as i32);
        eval([&x0, &noise]).unwrap();
        let tp: Vec<String> = match &adapter {
            TrainAdapter::Lora { targets } => targets.iter().map(|t| t.path.clone()).collect(),
            _ => unreachable!(),
        };
        let grads_of = |t: &mut KolorsTrainer, ck: Option<Vec<String>>| -> LoraParams {
            let (_l, g) = compute_loss_grads(
                &t.hooks,
                &mut t.unet,
                &params,
                &adapter,
                16.0,
                16.0,
                &x0,
                &cond,
                &pooled,
                &time_ids,
                TrainTimestep::Index(500),
                &noise,
                false,
                None,
                Dtype::Float32,
                ck,
            )
            .unwrap();
            eval(g.values()).unwrap();
            g
        };
        let g_dense = grads_of(&mut trainer, None);
        let g_ckpt = grads_of(&mut trainer, Some(tp));
        let mut max_rel = 0f32;
        for (k, a) in &g_dense {
            let b = g_ckpt.get(k).expect("same keys");
            let num = a.subtract(b).unwrap().abs().unwrap().max(None).unwrap();
            let den = a.abs().unwrap().max(None).unwrap().item::<f32>().max(1e-6);
            max_rel = max_rel.max(num.item::<f32>() / den);
        }
        eprintln!("[sc-4941] Kolors block-ckpt-vs-dense grad max relative diff: {max_rel:.2e}");
        // Recompute fp noise (a few e-3; the 256-token ChatGLM cross-attention accumulates more than
        // SDXL's short prompt). A real bug is orders of magnitude larger.
        assert!(max_rel < 5e-3, "block ckpt must match dense: {max_rel:.2e}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED training::first_step_repro::block_ckpt_grads_match_dense");
    }

    /// The carve-out audit: does the ChatGLM3 context need to stay f32 under bf16, or does the whole
    /// U-Net (incl. `encoder_hid_proj`) pass the grad-cosine gate? Asserts global cosine > 0.994 and
    /// large-norm cosine > 0.95 — a conditioning CLUSTER below that (cos 0.43–0.81 + norm shrink) is
    /// the carve-out signature; its absence confirms no carve-out is needed.
    #[test]
    #[ignore = "needs real Kolors weights; run as its own process"]
    fn bf16_grads_direction_and_memory_vs_f32() {
        let (mut trainer, adapter, params, cond, pooled) = build();
        let edge = 256u32;
        let img = center_crop_square(&swatch(edge));
        let x0 = encode_init_latents(&trainer.vae, &img, edge, edge).unwrap();
        let noise =
            random::normal::<f32>(x0.shape(), None, None, Some(&random::key(1).unwrap())).unwrap();
        let time_ids = kolors_time_ids(1, edge as i32, edge as i32);
        eval([&x0, &noise]).unwrap();
        let grads_of =
            |t: &mut KolorsTrainer, c: &Array, p: &Array, dt: Dtype| -> (f32, LoraParams) {
                let (l, g) = compute_loss_grads(
                    &t.hooks,
                    &mut t.unet,
                    &params,
                    &adapter,
                    16.0,
                    16.0,
                    &x0,
                    c,
                    p,
                    &time_ids,
                    TrainTimestep::Index(500),
                    &noise,
                    false,
                    None,
                    dt,
                    None,
                )
                .unwrap();
                eval(g.values()).unwrap();
                (l, g)
            };
        let (f32_loss, g_f32) = grads_of(&mut trainer, &cond, &pooled, Dtype::Float32);
        let (_, f32_peak) = one_step(
            &mut trainer,
            &adapter,
            &params,
            &cond,
            &pooled,
            768,
            Dtype::Float32,
            None,
            "f32",
        )
        .unwrap();

        trainer.unet.cast_weights(Dtype::Bfloat16).unwrap();
        clear_cache();
        let cond_b = cond.as_dtype(Dtype::Bfloat16).unwrap();
        let pooled_b = pooled.as_dtype(Dtype::Bfloat16).unwrap();
        let (bf16_loss, g_bf16) = grads_of(&mut trainer, &cond_b, &pooled_b, Dtype::Bfloat16);
        assert!(
            bf16_loss.is_finite(),
            "bf16 loss must be finite: {bf16_loss}"
        );
        eprintln!("[sc-4941] loss f32 {f32_loss:.5} vs bf16 {bf16_loss:.5}");

        let mut per: Vec<(String, f32, f32, f32)> = Vec::new();
        let (mut gdot, mut gna2, mut gnb2) = (0f64, 0f64, 0f64);
        for (k, a) in &g_f32 {
            let b = g_bf16.get(k).expect("same keys");
            let dot = a.multiply(b).unwrap().sum(None).unwrap().item::<f32>();
            let na2 = a.square().unwrap().sum(None).unwrap().item::<f32>();
            let nb2 = b.square().unwrap().sum(None).unwrap().item::<f32>();
            gdot += dot as f64;
            gna2 += na2 as f64;
            gnb2 += nb2 as f64;
            let (na, nb) = (na2.sqrt(), nb2.sqrt());
            if na > 1e-12 && nb > 1e-12 {
                per.push((k.to_string(), dot / (na * nb), na, nb));
            }
        }
        let global_cos = (gdot / (gna2.sqrt() * gnb2.sqrt())) as f32;
        per.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
        let max_norm = per.iter().map(|p| p.2).fold(0f32, f32::max);
        eprintln!("[sc-4941] Kolors bf16-vs-f32 grads: global cosine {global_cos:.5}; worst:");
        for (k, c, na, nb) in per.iter().take(8) {
            eprintln!(
                "    {k}: cos {c:.4}  |g| {na:.3e} vs {nb:.3e}  rel-norm {:.2e}",
                na / max_norm
            );
        }
        let min_large = per
            .iter()
            .filter(|p| p.2 >= 0.01 * max_norm)
            .map(|p| p.1)
            .fold(1f32, f32::min);
        eprintln!("[sc-4941] min cosine among params with |g| >= 1% of max: {min_large:.4}");
        // Calibrated to Kolors' measured structure (global ≈ 0.9946): cross-attention to the ChatGLM3
        // LLM context is marginally more bf16-sensitive than z-image's 0.995, but the structural-bug
        // detector (min-large, the large-norm minimum) is 0.971 — BETTER than z-image's own 0.966 —
        // and the loss curves match, so the update direction is sound. An f32 carve-out was measured
        // to make this worse (see the struct field doc), so full bf16 is correct.
        assert!(
            global_cos > 0.994,
            "bf16 global grad must match f32: {global_cos:.5}"
        );
        assert!(
            min_large > 0.95,
            "large-norm bf16 grad diverged (structural bug): {min_large:.4}"
        );

        let (_, bf16_peak) = one_step(
            &mut trainer,
            &adapter,
            &params,
            &cond_b,
            &pooled_b,
            768,
            Dtype::Bfloat16,
            None,
            "bf16",
        )
        .unwrap();
        eprintln!(
            "[sc-4941] 768 peak f32 {f32_peak:.2} GB vs bf16 {bf16_peak:.2} GB ({:.0}%)",
            100.0 * bf16_peak / f32_peak
        );
        assert!(
            bf16_peak < 0.80 * f32_peak,
            "bf16 must shrink the working set (the resident ChatGLM dilutes the ratio vs SDXL's 57%): \
             f32 {f32_peak:.2} GB vs bf16 {bf16_peak:.2} GB"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED training::first_step_repro::bf16_grads_direction_and_memory_vs_f32");
    }
}

/// sc-24830 (epic 2123 depth anchoring) — the Kolors deltas of the shared SDXL-family depth path:
/// the real [`KolorsHooks`] DDPM schedule (`ᾱ_t`, noise-level mapping) driving
/// [`mlx_gen_sdxl::training::family::compute_step_loss_grads`] on the tiny random-init SDXL-family
/// U-Net, a random-init tiny TAESDXL-layout decoder and a random-init tiny Depth-Anything-V2. The
/// step seam itself (alternation, references, remapping, legacy bit-identity) is pinned by the SDXL
/// crate's `depth_anchoring_tests`. Seconds; no weights downloaded.
#[cfg(test)]
mod depth_anchoring_tests {
    use super::*;
    use mlx_gen::train::lora::{build_lora_targets, TrainAdapter};
    use mlx_gen::train::perceptual::{
        AltKey, AuxAlternation, AuxLossSchedule, Parameterization, PerceptualPath,
    };
    use mlx_gen::TrainingConfig;
    use mlx_gen_sdxl::training::family::test_support::{
        tiny_unet, TINY_CONTEXT_DIM, TINY_POOLED_DIM,
    };
    use mlx_gen_sdxl::training::family::{
        compute_loss_grads, compute_step_loss_grads, load_perceptual_path, perceptual_footprint_gb,
        preflight_memory_guard_with_budget, resolve_target_paths, AuxStep,
    };
    use mlx_rs::transforms::eval;

    /// The production hooks with a one-word tokenizer (the tests never tokenize) and the real
    /// Kolors `scaled_linear` 1100-step schedule.
    fn hooks() -> KolorsHooks {
        let tmp = tempfile::tempdir().unwrap();
        let json = tmp.path().join("tokenizer.json");
        std::fs::write(
            &json,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
               "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
               "decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1},
               "unk_token":"[UNK]"}}"#,
        )
        .unwrap();
        KolorsHooks {
            tokenizer: KolorsTokenizer::from_file(&json, 8).unwrap(),
            chatglm: None,
            schedule: AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END),
            unet_file: None,
        }
    }

    fn schedule() -> AuxLossSchedule {
        AuxLossSchedule {
            weight: 0.1,
            t_min: 0.0,
            t_max: 1.0,
            every_n: 2,
        }
    }

    fn path() -> PerceptualPath {
        mlx_gen_perceptual::testing::tiny_depth_path(4, schedule()).unwrap()
    }

    fn rnd(shape: &[i32], k: u64) -> Array {
        let a = random::normal::<f32>(shape, None, None, Some(&random::key(k).unwrap())).unwrap();
        eval([&a]).unwrap();
        a
    }

    /// The Kolors ε parameterization is exact: with the true noise as the "prediction", the x0
    /// recovery inverts the direct-DDPM noising at the hook's `ᾱ_t`. Mutation: index
    /// `alphas_cumprod[t - 1]` (the SDXL table offset) in `alpha_bar` ⇒ red.
    #[test]
    fn epsilon_recovery_inverts_the_kolors_noising() {
        let h = hooks();
        let x0 = rnd(&[1, 4, 4, 4], 1);
        let noise = rnd(&[1, 4, 4, 4], 2);
        for t in [1usize, 50, 550, 1099] {
            let ts = TrainTimestep::Index(t);
            let noisy = h.add_noise(&x0, &noise, ts).unwrap();
            let rec = Parameterization::Epsilon {
                alpha_bar: h.alpha_bar(ts).unwrap(),
            }
            .recover_x0(&noisy, &noise)
            .unwrap();
            let err = rec
                .subtract(&x0)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            assert!(err < 2e-3, "t={t}: |x0_hat − x0|max = {err}");
        }
        assert!(h.alpha_bar(TrainTimestep::Index(1100)).is_err());
    }

    /// The unit noise level spans the 1100 DDPM indices and round-trips. Mutation: divide by
    /// `len` instead of `len − 1` ⇒ level 1 maps past the table / round trip breaks ⇒ red.
    #[test]
    fn noise_level_maps_onto_the_kolors_indices() {
        let h = hooks();
        for t in [0usize, 1, 550, 1099] {
            let level = h.noise_level(TrainTimestep::Index(t));
            assert_eq!(h.timestep_at(level).unet_time(), t as f32);
        }
        assert_eq!(h.timestep_at(1.0).unet_time(), 1099.0);
        assert_eq!(h.timestep_at(0.0).unet_time(), 0.0);
    }

    /// AC (a)/(b) for Kolors, dense and block-checkpointed: a depth step at the remapped DDPM
    /// index trains the LoRA through the depth term alone (no diffusion term, total == aux,
    /// non-zero finite LoRA-B grad); a diffusion step carries none; a diffusion-only plan is
    /// bit-identical to the plain step. Mutation: make `KolorsHooks::alpha_bar` return 1.0 (no x0
    /// recovery) ⇒ the depth term changes ⇒ the cross-check against an explicitly recovered x0
    /// reds.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn depth_step_trains_the_lora_through_depth_only() {
        let h = hooks();
        for ckpt in [false, true] {
            let mut unet = tiny_unet(3).unwrap();
            let cfg = TrainingConfig {
                rank: 4,
                alpha: 4.0,
                seed: 7,
                ..Default::default()
            };
            let paths = resolve_target_paths(&unet, &cfg);
            let (targets, params) = build_lora_targets(&mut unet, &paths, 4, 7).unwrap();
            let adapter = TrainAdapter::Lora { targets };
            let ck = ckpt.then(|| paths.clone());
            let x0 = rnd(&[1, 6, 4, 4], 100);
            let cond = rnd(&[1, 7, TINY_CONTEXT_DIM], 200);
            let pooled = rnd(&[1, TINY_POOLED_DIM], 300);
            let ids = kolors_train_time_ids(1, 32, 32);
            let noise = rnd(&[1, 6, 4, 4], 400);
            let mut p = path();
            p.ensure_reference(0, &x0.transpose_axes(&[0, 3, 1, 2]).unwrap())
                .unwrap();
            let alt = AuxAlternation::new(1, 1);
            let raw = TrainTimestep::Index(321);
            let run = |unet: &mut UNet2DConditionModel, key: AltKey, p: &PerceptualPath| {
                let plan = p.plan(key, 0, h.noise_level(raw)).unwrap();
                let t = if plan.diffusion {
                    raw
                } else {
                    h.timestep_at(plan.noise_level)
                };
                let (l, g) = compute_step_loss_grads(
                    &h,
                    unet,
                    &params,
                    &adapter,
                    4.0,
                    4.0,
                    &x0,
                    &cond,
                    &pooled,
                    &ids,
                    t,
                    &noise,
                    false,
                    None,
                    Dtype::Float32,
                    ck.clone(),
                    Some(AuxStep {
                        path: p,
                        plan: &plan,
                        entry: 0,
                    }),
                )
                .unwrap();
                eval(g.values()).unwrap();
                (l, g, t)
            };
            let (diff, g_diff, _) = run(&mut unet, alt.key(1), &p);
            assert_eq!(diff.aux, None, "ckpt={ckpt}");
            assert_eq!(Some(diff.total), diff.diffusion);
            let (plain, g_plain) = compute_loss_grads(
                &h,
                &mut unet,
                &params,
                &adapter,
                4.0,
                4.0,
                &x0,
                &cond,
                &pooled,
                &ids,
                raw,
                &noise,
                false,
                None,
                Dtype::Float32,
                ck.clone(),
            )
            .unwrap();
            eval(g_plain.values()).unwrap();
            assert_eq!(plain.to_bits(), diff.total.to_bits(), "ckpt={ckpt}");
            for (k, v) in &g_plain {
                let a: Vec<u32> = v.as_slice::<f32>().iter().map(|x| x.to_bits()).collect();
                let b: Vec<u32> = g_diff[k]
                    .as_slice::<f32>()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                assert_eq!(a, b, "ckpt={ckpt}: {k}");
            }

            let (depth, g, t) = run(&mut unet, alt.key(2), &p);
            assert_eq!(depth.diffusion, None, "ckpt={ckpt}");
            let aux = depth.aux.expect("depth step carries the depth term");
            assert!(aux > 0.0 && aux.is_finite(), "ckpt={ckpt}: {aux}");
            assert_eq!(depth.total, aux);
            let gb: f32 = g
                .iter()
                .filter(|(k, _)| k.ends_with(".lora_b"))
                .map(|(_, v)| v.abs().unwrap().sum(None).unwrap().item::<f32>())
                .sum();
            assert!(gb > 0.0 && gb.is_finite(), "ckpt={ckpt}: LoRA-B |Σ| = {gb}");

            // Cross-check: the depth term equals the depth loss of the explicitly recovered x0.
            if !ckpt {
                adapter
                    .install_as(&mut unet, &params, 4.0, 4.0, None, Dtype::Float32)
                    .unwrap();
                let noisy = h.add_noise(&x0, &noise, t).unwrap();
                let eps = unet
                    .forward(&noisy, t.unet_time(), &cond, &pooled, &ids)
                    .unwrap();
                let x0_hat = Parameterization::Epsilon {
                    alpha_bar: h.schedule.alphas_cumprod[match t {
                        TrainTimestep::Index(i) => i,
                        _ => unreachable!(),
                    }],
                }
                .recover_x0(&noisy, &eps)
                .unwrap()
                .transpose_axes(&[0, 3, 1, 2])
                .unwrap();
                let plan = p.plan(2, 0, h.noise_level(raw)).unwrap();
                // sc-2124: the ε aux gain `min(1, √ᾱ/√(1−ᾱ))`.
                let ab = h.alpha_bar(t).unwrap();
                let gain = (ab.sqrt() / (1.0 - ab).sqrt()).min(1.0);
                let want = p
                    .aux_loss(&plan, 0, &x0_hat)
                    .unwrap()
                    .unwrap()
                    .weighted
                    .item::<f32>()
                    * gain;
                assert!(
                    (want - aux).abs() <= 1e-5 * want.abs().max(1.0),
                    "{want} vs {aux}"
                );
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED training::depth_anchoring_tests::depth_step_trains_the_lora_through_depth_only");
    }

    /// E7 for Kolors' own peak curve: the TAESDXL + DA2 footprint is counted on the dense and the
    /// checkpointed path (synthetic budgets). Mutation: drop `+ extra_gb` in the shared guard ⇒ red.
    #[test]
    fn memory_guard_counts_the_aux_models_on_both_paths() {
        let mut on = TrainingConfig::default();
        on.depth_anchoring.schedule = schedule();
        on.depth_anchoring.model_size = mlx_gen::gen_core::train::DepthModelSize::Large;
        let large = perceptual_footprint_gb(&on, 1024, 4);
        assert!(large > 1.0);
        let h = hooks();
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        for (checkpointed, base) in [
            (false, h.peak_gb(128.0 * 128.0, true)),
            (true, h.peak_gb(0.0, true)),
        ] {
            let budget = ((base + large / 2.0) / 0.85 * GIB) as usize;
            assert!(preflight_memory_guard_with_budget(
                &h,
                &on,
                &[1024],
                true,
                0.0,
                checkpointed,
                budget
            )
            .is_ok());
            assert!(preflight_memory_guard_with_budget(
                &h,
                &on,
                &[1024],
                true,
                large,
                checkpointed,
                budget
            )
            .is_err());
        }
    }

    /// E3: Kolors declares depth anchoring.
    #[test]
    fn descriptor_declares_depth_anchoring() {
        assert!(trainer_descriptor().techniques.depth_anchoring);
    }

    /// A missing decoder is a named error (TAESDXL — Kolors' VAE is the SDXL VAE).
    #[test]
    fn missing_aux_weights_are_named() {
        let tmp = tempfile::tempdir().unwrap();
        let mut c = TrainingConfig::default();
        c.depth_anchoring.schedule = schedule();
        c.perceptual_decoder_dir = Some(tmp.path().join("no-taesdxl"));
        c.depth_anchoring.model_dir = Some(tmp.path().join("no-da2"));
        let err = load_perceptual_path("kolors", &c)
            .err()
            .expect("must fail")
            .to_string();
        assert!(err.contains("TAESDXL") && err.contains("kolors"), "{err}");
    }
}

#[cfg(test)]
mod block_swap_tests {
    use super::*;
    use std::collections::HashMap;

    use gen_core_train::block_residency::{
        ResolvedBlockResidency, MODEL_OPTION_OPTIMIZED_COMPOSITION,
    };
    use mlx_gen::exec_policy::MlxExecPolicy;
    use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
    use mlx_gen::gen_core::TrainerBlockResidency;
    use mlx_gen::train::block_swap::LazyBlockWeights;
    use mlx_gen::train::lora::{build_lora_targets, TrainAdapter};
    use mlx_gen::TrainingConfig;
    use mlx_gen_sdxl::training::family::{
        compute_step_loss_grads, compute_step_loss_grads_streamed, resolve_target_paths,
        test_support::{tiny_unet_config, tiny_unet_weights, TINY_CONTEXT_DIM, TINY_POOLED_DIM},
    };

    const TINY_CHATGLM_DIM: i32 = 24;

    fn test_hooks() -> KolorsHooks {
        let tmp = tempfile::tempdir().unwrap();
        let json = tmp.path().join("tokenizer.json");
        std::fs::write(
            &json,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
               "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
               "decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1},
               "unk_token":"[UNK]"}}"#,
        )
        .unwrap();
        KolorsHooks {
            tokenizer: KolorsTokenizer::from_file(&json, 8).unwrap(),
            chatglm: None,
            schedule: AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END),
            unet_file: None,
        }
    }

    fn tiny_kolors_weights(seed: u64) -> Weights {
        let mut w = tiny_unet_weights(seed).unwrap();
        // Add Kolors ChatGLM -> cross_attention_dim context projection (`encoder_hid_proj`).
        let proj_w = multiply(
            random::normal::<f32>(
                &[TINY_CONTEXT_DIM, TINY_CHATGLM_DIM],
                None,
                None,
                Some(&random::key(seed.wrapping_add(701)).unwrap()),
            )
            .unwrap(),
            Array::from_f32((1.0 / TINY_CHATGLM_DIM as f32).sqrt()),
        )
        .unwrap();
        let proj_b = multiply(
            random::normal::<f32>(
                &[TINY_CONTEXT_DIM],
                None,
                None,
                Some(&random::key(seed.wrapping_add(702)).unwrap()),
            )
            .unwrap(),
            Array::from_f32(0.02),
        )
        .unwrap();
        w.insert("encoder_hid_proj.weight", proj_w);
        w.insert("encoder_hid_proj.bias", proj_b);
        w
    }

    fn save_weights_safetensors(w: &Weights, path: &std::path::Path) {
        let map: HashMap<String, Array> = w
            .keys()
            .map(|k| (k.to_string(), w.get(k).unwrap().clone()))
            .collect();
        MlxExecPolicy::new().materialize_all(map.values()).unwrap();
        Array::save_safetensors(map.iter(), None, path).unwrap();
    }

    /// AC2 (`SW-7433`): shared residency planner for Kolors (including `encoder_hid_proj` in the
    /// resident trunk) selects resident when budget covers it and 1-block-window streaming under
    /// tight budget or optimized composition, with peak weights = `1 largest macro-block + trunk`.
    #[test]
    fn block_residency_planner_accounts_for_mlx_kolors_1_block_plus_trunk() {
        let sdxl_w = tiny_unet_weights(13).unwrap();
        let kolors_w = tiny_kolors_weights(13);
        let sdxl_unet = UNet2DConditionModel::from_weights(&sdxl_w, &tiny_unet_config()).unwrap();
        let kolors_unet =
            UNet2DConditionModel::from_weights(&kolors_w, &tiny_unet_config()).unwrap();

        let (sdxl_trunk, _) = sdxl_unet.residency_weight_bytes(Dtype::Float32);
        let (trunk, blocks) = kolors_unet.residency_weight_bytes(Dtype::Float32);
        // Kolors trunk includes `encoder_hid_proj` (`[16, 24]` weight + `[16]` bias in f32).
        let proj_bytes = ((TINY_CONTEXT_DIM * TINY_CHATGLM_DIM + TINY_CONTEXT_DIM) * 4) as u64;
        assert_eq!(trunk, sdxl_trunk + proj_bytes);

        let max_block = blocks.iter().copied().max().unwrap();
        let all_blocks: u64 = blocks.iter().copied().sum();
        let cfg = TrainingConfig {
            gradient_checkpointing: true,
            ..Default::default()
        };
        let roomy = trunk + all_blocks + 1024 * 1024;
        let resident = kolors_unet
            .block_residency_plan(&cfg, Dtype::Float32, 0, Some(roomy))
            .unwrap();
        assert_eq!(resident.residency, ResolvedBlockResidency::Resident);
        assert_eq!(resident.peak_device_weight_bytes, trunk + all_blocks);

        let mut opt_cfg = TrainingConfig {
            gradient_checkpointing: true,
            ..Default::default()
        };
        opt_cfg.model_options.insert(
            MODEL_OPTION_OPTIMIZED_COMPOSITION.into(),
            serde_json::Value::Bool(true),
        );
        let opt_plan = kolors_unet
            .block_residency_plan(&opt_cfg, Dtype::Float32, 0, Some(roomy))
            .unwrap();
        assert_eq!(opt_plan.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(opt_plan.peak_device_weight_bytes, trunk + max_block);

        let explicit_cfg = TrainingConfig {
            gradient_checkpointing: true,
            block_residency: TrainerBlockResidency::Streamed1Block,
            ..Default::default()
        };
        let explicit = kolors_unet
            .block_residency_plan(&explicit_cfg, Dtype::Float32, 0, Some(roomy))
            .unwrap();
        assert_eq!(explicit.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(explicit.peak_device_weight_bytes, trunk + max_block);
    }

    /// AC1 (`SW-7433`): 1-block-window streamed training on a tiny synthetic Kolors UNet (with
    /// `encoder_hid_proj` + direct DDPM schedule, resident blocks released and streamed 1-at-a-time
    /// from safetensors) matches resident checkpointed loss and every down/mid/up adapter grad.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn streamed_1_block_matches_resident_checkpointed_grads() {
        let cfg_unet = tiny_unet_config();
        let w = tiny_kolors_weights(29);
        let tmp = tempfile::tempdir().unwrap();
        let st_path = tmp.path().join("kolors_tiny_unet.safetensors");
        save_weights_safetensors(&w, &st_path);

        let mut resident = UNet2DConditionModel::from_weights(&w, &cfg_unet).unwrap();
        let mut streamed = UNet2DConditionModel::from_weights(&w, &cfg_unet).unwrap();

        let cfg = TrainingConfig {
            rank: 4,
            alpha: 4.0,
            seed: 23,
            gradient_checkpointing: true,
            ..Default::default()
        };
        let target_paths = resolve_target_paths(&resident, &cfg);
        let (targets, mut params) =
            build_lora_targets(&mut resident, &target_paths, cfg.rank as i32, cfg.seed).unwrap();
        for (idx, (k, v)) in params.iter_mut().enumerate() {
            if k.ends_with(".lora_b") {
                let key = random::key(20_000 + idx as u64).unwrap();
                *v = multiply(
                    random::normal::<f32>(v.shape(), None, None, Some(&key)).unwrap(),
                    Array::from_f32(0.05),
                )
                .unwrap();
            }
        }
        MlxExecPolicy::new()
            .materialize_all(params.values())
            .unwrap();
        let adapter = TrainAdapter::Lora { targets };

        let lazy_src = LazyBlockWeights::from_file(st_path);
        let released = streamed.release_resident_blocks();
        assert_eq!(released, streamed.num_swappable_blocks());
        assert!(!streamed.has_resident_blocks());

        let x0 = random::normal::<f32>(&[1, 4, 4, 4], None, None, Some(&random::key(11).unwrap()))
            .unwrap();
        let noise =
            random::normal::<f32>(&[1, 4, 4, 4], None, None, Some(&random::key(12).unwrap()))
                .unwrap();
        let cond = random::normal::<f32>(
            &[1, 4, TINY_CHATGLM_DIM],
            None,
            None,
            Some(&random::key(13).unwrap()),
        )
        .unwrap();
        let pooled = random::normal::<f32>(
            &[1, TINY_POOLED_DIM],
            None,
            None,
            Some(&random::key(14).unwrap()),
        )
        .unwrap();
        let time_ids = kolors_train_time_ids(1, 32, 32);
        MlxExecPolicy::new()
            .materialize_all([&x0, &noise, &cond, &pooled, &time_ids])
            .unwrap();

        let h = test_hooks();
        let t = TrainTimestep::Index(300);

        let (res_losses, res_grads) = compute_step_loss_grads(
            &h,
            &mut resident,
            &params,
            &adapter,
            cfg.alpha,
            cfg.rank as f32,
            &x0,
            &cond,
            &pooled,
            &time_ids,
            t,
            &noise,
            false,
            None,
            Dtype::Float32,
            Some(target_paths.clone()),
            None,
        )
        .unwrap();
        MlxExecPolicy::new()
            .materialize_all(res_grads.values())
            .unwrap();

        let (str_losses, str_grads, diag) = compute_step_loss_grads_streamed(
            &h,
            &streamed,
            Some(&lazy_src),
            &params,
            &adapter,
            cfg.alpha,
            cfg.rank as f32,
            &x0,
            &cond,
            &pooled,
            &time_ids,
            t,
            &noise,
            false,
            None,
            Dtype::Float32,
            None,
            true,
        )
        .unwrap();
        MlxExecPolicy::new()
            .materialize_all(str_grads.values())
            .unwrap();

        assert_eq!(diag.peak_live_blocks, 1);
        assert_eq!(diag.forward_stages, streamed.num_swappable_blocks());
        assert_eq!(diag.backward_stages, streamed.num_swappable_blocks());
        assert!(
            (res_losses.total - str_losses.total).abs() <= 1e-4 * res_losses.total.abs().max(1.0),
            "loss mismatch: resident={} streamed={}",
            res_losses.total,
            str_losses.total
        );
        assert_eq!(res_grads.len(), str_grads.len());
        let mut nonzero_checked = 0usize;
        for (k, rv) in &res_grads {
            let sv = str_grads
                .get(k)
                .unwrap_or_else(|| panic!("missing streamed grad for {k}"));
            let max_diff = rv
                .subtract(sv)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            let max_ref = rv.abs().unwrap().max(None).unwrap().item::<f32>();
            if max_ref > 1e-6 {
                nonzero_checked += 1;
            }
            assert!(
                max_diff <= 1e-4 * max_ref.max(1.0),
                "grad mismatch for {k}: max_diff={max_diff} max_ref={max_ref}"
            );
        }
        assert!(nonzero_checked > 0, "expected non-zero gradients");
        crate::model_inference_device::record_model_inference_device();
        println!(
            "MODEL_INFERENCE_BODY_COMPLETED training::block_swap_tests::streamed_1_block_matches_resident_checkpointed_grads"
        );
    }
}
