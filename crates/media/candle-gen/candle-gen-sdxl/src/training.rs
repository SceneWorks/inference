//! The candle **SDXL LoRA/LoKr trainer** (sc-5165) — the candle twin of `mlx-gen-sdxl`'s trainer,
//! implementing the backend-neutral [`gen_core::Trainer`](candle_gen::gen_core::train::Trainer) with
//! `backend = "candle"`. It retires the worker's Python torch `LoraTrainer` for SDXL (epic 5164, the
//! zero-Python north star).
//!
//! ## What it does, and the candle realities that shape it
//!
//! Cache → loop → save, mirroring the MLX trainer's lifecycle bands:
//!
//!  1. **Cache** — for each captioned image: decode it whole and resize it onto its aspect-keeping
//!     canvas at each bucket edge ([`decode_rgb`] + [`canvas_image_tensor`]: about `edge²` pixels,
//!     never upscaled, sides multiples of `CANVAS_STRIDE` — never centre-cropped to a square),
//!     encode the **deterministic latent mean** (`VaeMomentsEncoder::encode_mean` → `mean × 0.13025`, the user's `.mean` decision — candle's
//!     stock VAE hides the mean, hence the vendored encoder), and encode the caption through the dual
//!     CLIP into `[1, 77, 2048]`. The CLIP + VAE encoders are dropped after caching.
//!  2. **Loop** — sample a uniform integer DDPM timestep `t`, form `noisy = √ᾱ·x0 + √(1-ᾱ)·noise`
//!     (candle's DDIM `add_noise`), predict ε through the UNet, regress ε→noise (MSE/MAE), and step
//!     the adapter factors. Gradient accumulation, LR schedule, grad-norm clipping, and intermediate
//!     checkpoints all match the MLX twin.
//!  3. **Save** — a PEFT `.safetensors` (`save_lora_peft` / `save_lokr`).
//!
//! **Conditioning matches candle *inference*, not the MLX twin.** The candle SDXL UNet forward is
//! `(noisy, timestep, encoder_hidden_states)` — it wires **no** pooled embed and **no** `time_ids`
//! (the stock candle-transformers SDXL UNet has no `add_embedding`; see [`crate::pipeline`]). So the
//! trainer feeds exactly that 3-tensor surface — optimizing the adapter against the precise function
//! that will load it, not the MLX 5-arg forward. (Wiring true SDXL micro-conditioning into candle is a
//! separate inference-side change.)
//!
//! **The eager-`Var` simplification.** Unlike the MLX trainer (which re-installs the factor map into
//! the model inside every `value_and_grad`), candle's adapters are storage-sharing `Var`s installed
//! **once** ([`build_lora_targets`]/[`build_lokr_targets`]): each forward re-reads the current factor
//! storage and `loss.backward()` attributes grads straight to the `Var`s, so the per-step body is just
//! forward → backward → clip → step, with no re-install.
//!
//! **Gradient checkpointing** (`config.gradient_checkpointing`) routes the backward through
//! [`checkpointed_backward`] over the UNet's block segments ([`UNet2DConditionModel::block_segments`]),
//! recomputing each down/mid/up block instead of retaining its activations — numerically the dense
//! grads (a `tests` parity gate asserts this), at the cost of one extra forward.

use std::path::{Path, PathBuf};

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::Module;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tokenizers::Tokenizer;

use candle_gen::diffusion_schedule::SDXL_TRAIN_STEPS as NUM_TRAIN_TIMESTEPS;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::{
    schedule_sigmas, DiscreteModelSampling, Scheduler as SamplingScheduler,
};
use candle_gen::gen_core::train::{
    NetworkType, Trainer, TrainerDescriptor, TrainingConfig, TrainingOutput, TrainingProgress,
    TrainingReport, TrainingRequest,
};
use candle_gen::gen_core::{self, BucketSchedule, LoadSpec, Modality, WeightsSource};
use candle_gen::train::checkpoint::{checkpoint_filename, file_stem};
use candle_gen::train::dataset::{bucket_edges, canvas_image_tensor, decode_rgb, image_canvas};
use candle_gen::train::flow_match::{
    self, combine_terms, prepared_subject_mask_weight, step_sample, step_terms,
    weighted_velocity_loss, AuxDriver, AuxStep, StepLosses, StepSample,
};
use candle_gen::train::gradient_checkpoint::{checkpointed_backward, Segment};
use candle_gen::train::lora::{
    adapter_optimizer_step, build_lokr_targets, build_lora_targets, save_lokr, save_lora_peft,
    AdapterKind, LoraHost, LoraSet, SDXL_ATTN_TARGETS, SDXL_PEFT_PREFIX,
};
use candle_gen::train::optim::{
    accumulate_grads, accumulation_divisor, scale_grads, TrainOptimizer,
};
use candle_gen::train::perceptual::{Parameterization, PerceptualPath};
use candle_gen::train::schedule::{lr_multiplier, schedule_updates};
use candle_gen::train::tae::TinyDecoderSpec;
use candle_gen::{CandleError, Result};
use candle_gen_perceptual::{AuxGeometry, AuxLossContext, DecoderSpec};
use gen_core_train::canvas::canvas_crop;
use gen_core_train::subject_mask::PreparedSubjectMask;

use candle_transformers::models::stable_diffusion::ddim::DDIMSchedulerConfig;
use candle_transformers::models::stable_diffusion::schedulers::{Scheduler, SchedulerConfig};

use crate::clip;
use crate::SdxlVaeDecoder;

use crate::denoise::decode_image;
use crate::loaders::load_sdxl_vae;
// sc-20528: the shared CLIP long-prompt chunker, so an over-long caption/sample prompt windows the
// same way the inference path windows an over-long prompt.
use crate::long_prompt::ChunkPlan;
use crate::pipeline::{
    resolve_tokenizer_file, resolve_vae_file, sdxl_alpha_schedule, snapshot_file, Clip,
    SdxlComponents, VAE_SCALE,
};
use crate::unet::{sdxl_unet_config, UNet2DConditionModel, VaeMomentsEncoder};
use crate::MODEL_ID;

/// Cap on preview prompts rendered per [`TrainingConfig::sample_every`] cadence (sc-8650). Mirrors the
/// `SAMPLE_PROMPT_CAP` the FlowMatch driver applies to the flow-match families — a preview is a
/// best-effort progress signal, so a long `sample_prompts` list never blows the per-cadence cost up.
const SAMPLE_PROMPT_CAP: usize = 4;

/// Every training canvas side is a multiple of this: the VAE's 8 px cell times the UNet's two 2×
/// downsamples (three blocks), so the latent grid halves twice and re-concatenates exactly on the
/// way up. Also the legacy square bucket floor ([`bucket_edges`]).
const CANVAS_STRIDE: u32 = 32;
/// No positional cap: the SDXL UNet is fully convolutional + attention without a positional table,
/// so only the shared 4:1 aspect bound applies.
const CANVAS_MAX_SIDE: Option<u32> = None;

/// Freeze an inference-only encoder output before retaining it for the training loop. Candle's eager
/// graph keeps every input, activation, and weight reachable from an output tensor, so caching the
/// attached value grows VRAM with every dataset item and prevents the encoder drop from reclaiming
/// memory before the UNet loads (issue #2249).
fn cache_frozen_encoder_output(tensor: Tensor) -> Tensor {
    tensor.detach()
}

/// `"bf16"`/`"bfloat16"` → [`DType::BF16`]; anything else → [`DType::F32`] (the gen-core contract:
/// unrecognized = f32). The adapter factors / loss / grads stay f32 regardless (master weights).
fn parse_compute_dtype(s: &str) -> DType {
    let t = s.trim();
    if t.eq_ignore_ascii_case("bf16") || t.eq_ignore_ascii_case("bfloat16") {
        DType::BF16
    } else {
        DType::F32
    }
}

/// The two SDXL CLIP text encoders + their tokenizers, loaded f32 for clean cached embeddings.
struct DualClip {
    l: clip::ClipTextTransformer,
    g: clip::ClipTextTransformer,
    tok_l: Tokenizer,
    tok_g: Tokenizer,
    /// Per-encoder CLIP windowing (sc-20528) — pad id + `max_position_embeddings` + the BOS/EOS
    /// wrapper, so an over-long caption chunks exactly the way the inference path chunks a prompt.
    plan_l: ChunkPlan,
    plan_g: ChunkPlan,
    device: Device,
}

impl DualClip {
    /// Load CLIP-L (`text_encoder/`) + CLIP-bigG (`text_encoder_2/`) from the snapshot and their
    /// tokenizers from the caller-staged `tokenizer_clip_l` / `tokenizer_clip_bigg` components (epic
    /// 13657, sc-13663 — passed in, never self-fetched) — the same sources the inference
    /// [`crate::pipeline`] uses, at f32.
    fn load(
        root: &Path,
        device: &Device,
        tokenizer_clip_l: &WeightsSource,
        tokenizer_clip_bigg: &WeightsSource,
    ) -> Result<Self> {
        let l_cfg = clip::Config::sdxl();
        let g_cfg = clip::Config::sdxl2();
        let (_l_tok_repo, l_weights) = Clip::L.sources();
        let (_g_tok_repo, g_weights) = Clip::BigG.sources();
        let l_tok_file = resolve_tokenizer_file(tokenizer_clip_l);
        let g_tok_file = resolve_tokenizer_file(tokenizer_clip_bigg);
        let tok_l = Tokenizer::from_file(&l_tok_file).map_err(|e| {
            CandleError::Msg(format!(
                "sdxl: load CLIP-L tokenizer from {}: {e}",
                l_tok_file.display()
            ))
        })?;
        let tok_g = Tokenizer::from_file(&g_tok_file).map_err(|e| {
            CandleError::Msg(format!(
                "sdxl: load CLIP-bigG tokenizer from {}: {e}",
                g_tok_file.display()
            ))
        })?;
        #[cfg(feature = "model-inference-proof")]
        candle_gen::gen_core::model_input_proof::record_reader_paths(
            "candle-gen-sdxl::training::DualClip::load/tokenizers",
            candle_gen::gen_core::model_input_proof::InputRole::Tokenizer,
            &[&l_tok_file, &g_tok_file],
        );
        let l =
            crate::loaders::load_clip(&l_cfg, snapshot_file(root, l_weights)?, device, DType::F32)?;
        let g =
            crate::loaders::load_clip(&g_cfg, snapshot_file(root, g_weights)?, device, DType::F32)?;
        let plan_l = ChunkPlan::new(
            &tok_l,
            l_cfg.pad_with.as_deref(),
            l_cfg.max_position_embeddings,
        )?;
        let plan_g = ChunkPlan::new(
            &tok_g,
            g_cfg.pad_with.as_deref(),
            g_cfg.max_position_embeddings,
        )?;
        Ok(Self {
            l,
            g,
            tok_l,
            tok_g,
            plan_l,
            plan_g,
            device: device.clone(),
        })
    }

    /// The number of CLIP windows every text in `texts` must be encoded at so their conditionings
    /// share a sequence length (sc-20528) — the max over both encoders and every text. `1` whenever
    /// they all fit CLIP's context, which keeps the ordinary caption encoding unchanged.
    fn plan_chunks(&self, texts: &[&str]) -> Result<usize> {
        crate::long_prompt::common_chunks(
            &[(&self.plan_l, &self.tok_l), (&self.plan_g, &self.tok_g)],
            texts,
        )
    }

    /// Encode `caption` (no negative — training is CFG-off) to the SDXL dual-CLIP conditioning
    /// `[1, n·77, 2048]` = `cat([clip_L_hidden, clip_bigG_hidden], dim=-1)`, exactly the inference
    /// `text_embeddings` concat (minus the `[uncond, cond]` batch stack), at an explicit window count.
    ///
    /// Callers that later stack two encodings on the batch axis (the preview `[uncond, cond]` pair)
    /// must pass a `chunks` computed over BOTH texts via [`Self::plan_chunks`] — otherwise a long
    /// sample prompt and the empty negative would produce different sequence lengths.
    fn encode_at(&self, caption: &str, chunks: usize) -> Result<Tensor> {
        let rows_l = self.plan_l.rows_aligned(&self.tok_l, caption, chunks)?;
        let rows_g = self.plan_g.rows_aligned(&self.tok_g, caption, chunks)?;
        let mut windows: Vec<Tensor> = Vec::with_capacity(rows_l.len());
        for (row_l, row_g) in rows_l.iter().zip(rows_g.iter()) {
            let lt = Tensor::new(row_l.as_slice(), &self.device)?.unsqueeze(0)?;
            let gt = Tensor::new(row_g.as_slice(), &self.device)?.unsqueeze(0)?;
            let l = self.l.forward(&lt)?;
            let g = self.g.forward(&gt)?;
            windows.push(Tensor::cat(&[l, g], D::Minus1)?);
        }
        Ok(if windows.len() == 1 {
            windows.remove(0)
        } else {
            Tensor::cat(&windows, 1)?
        })
    }

    /// [`Self::encode_at`] at this caption's own natural window count — the dataset-caching path,
    /// where each cached conditioning is consumed on its own (batch 1) and never stacked with another.
    fn encode(&self, caption: &str) -> Result<Tensor> {
        self.encode_at(caption, self.plan_chunks(&[caption])?)
    }
}

/// A uniform integer DDPM timestep in `[0, NUM_TRAIN_TIMESTEPS)`, deterministic in `seed` (the
/// sc-3673 CPU-`StdRng` discipline, NOT candle's device RNG) — the candle analog of the MLX trainer's
/// `sample_timestep` and torch's `randint(0, num_train_timesteps)`.
fn sample_timestep(seed: u64) -> usize {
    StdRng::seed_from_u64(seed).random_range(0..NUM_TRAIN_TIMESTEPS)
}

/// Deterministic `N(0, 1)` noise of the given shape, drawn from a seeded CPU `StdRng` then moved to
/// `device` (sc-3673 launch-portable discipline). Used as both the diffusion noise and the ε target.
fn sample_noise(shape: &[usize], seed: u64, device: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut rng = StdRng::seed_from_u64(seed);
    let data = candle_gen::seeded_normal_vec(&mut rng, n);
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?.to_device(device)?)
}

/// ε-prediction loss in f32: `mean((eps - noise)²)` (MSE) or `mean|eps - noise|` (MAE). `eps` (the
/// UNet output, in the compute dtype) is promoted to f32 so the loss/grads stay f32 (master weights).
/// `weight` is the item's subject-mask loss weight (sc-24828), broadcast to the latent shape:
/// `None` is exactly the unweighted mean; `Some(w)` is `mean(w ⊙ ℓ)`.
fn eps_loss(
    eps: &Tensor,
    target_f32: &Tensor,
    weight: Option<&Tensor>,
    mae: bool,
) -> candle_core::Result<Tensor> {
    weighted_velocity_loss(eps, target_f32, weight, mae)
}

/// The resident preview state (sc-8650) pre-built in the cache phase, before the dual CLIP is dropped:
/// the per-prompt **CFG-batched** conditioning `[2, 77, 2048]` (`[uncond, cond]`, exactly the inference
/// `text_embeddings` layout) and a resident f16 VAE **decoder** (the cache pass only loaded the moments
/// *encoder*, which is dropped post-cache). `None` when sampling is disabled (`sample_every == 0` or no
/// `sample_prompts`). The conditioning lives at the compute dtype so the in-training UNet consumes it
/// directly; the prompt strings are carried alongside so the loop can label each `Sample` event.
struct SamplePreview {
    /// `[uncond, cond]` dual-CLIP conditioning per prompt, `[2, 77, 2048]` in the compute dtype.
    conds: Vec<Tensor>,
    /// The prompts (1:1 with `conds`), surfaced on each emitted [`TrainingProgress::Sample`].
    prompts: Vec<String>,
    /// The f16-stable SDXL VAE decoder (`madebyollin/sdxl-vae-fp16-fix`), resident for the run so each
    /// preview decodes its final latent without a per-cadence reload.
    vae: SdxlVaeDecoder,
}

/// Render one preview image (sc-8650) on the **in-training** UNet — adapters live as eager `Var`s, so
/// this denoise sees the partially-trained adapter exactly as a train step would.
///
/// **Curated sampler, not the native DDIM loop (sc-11173 / F-083).** This drives the SAME unified
/// [`candle_gen::run_curated_sampler`] path SDXL *inference* uses — a curated `ddim` solver over
/// [`DiscreteModelSampling::sdxl`] — mirroring [`crate::pipeline::Pipeline::denoise_curated`]. It
/// replaces the earlier native candle-transformers `DDIMScheduler` inference loop, which sc-10826 found
/// rendered a ghosted, translucent double-exposure (guidance-invariant) and deleted from the inference
/// `pipeline.rs` — but the preview kept driving that identical loop, so a healthy adapter looked broken
/// mid-run. The curated `ddim` is eta=0 / non-ancestral, so the sc-3673 launch-portable determinism the
/// native default targeted is preserved.
///
/// Seeded launch-portable noise (the sc-3673 CPU-`StdRng` discipline via [`sample_noise`]) is scaled
/// into VE σ-space by σ_max (`sigmas[0]`), the solver runs `cfg.sample_steps.max(1)` steps with
/// classifier-free guidance `cfg.sample_guidance_scale`, then a VAE decode to `gen_core::Image`. `cond`
/// is the `[uncond, cond]` `[2, 77, 2048]` batch ([`SamplePreview::conds`]); `(lat_h, lat_w)` are the
/// training latent dims (the cached `x0`'s /8 grid). Previews have no cancel/progress surface, so a
/// never-cancelled flag + a no-op progress sink are passed. Best-effort — any error propagates so the
/// loop logs and skips this preview (never aborts the run).
#[allow(clippy::too_many_arguments)]
fn render_one_preview(
    unet: &UNet2DConditionModel,
    vae: &SdxlVaeDecoder,
    cond: &Tensor,
    cfg: &TrainingConfig,
    lat_h: usize,
    lat_w: usize,
    compute_dtype: DType,
    seed: u64,
    device: &Device,
) -> Result<gen_core::Image> {
    let latents = preview_latents(unet, cond, cfg, lat_h, lat_w, compute_dtype, seed, device)?;
    // The shared decode expects compute-dtype latents (like the inference curated loop); un-scale +
    // `x/2 + 0.5` + clamp + ×255 → RGB8 `Image` lives in `crate::denoise::decode_image`.
    decode_image(vae, &latents, None, None)
}

/// The curated denoise behind [`render_one_preview`] (sc-11173 / F-083), returning the final
/// compute-dtype latent `[1, 4, lat_h, lat_w]` — factored out of the decode so the sampler wiring is
/// unit-testable against a tiny synthetic UNet (no real VAE). Drives the SAME unified
/// [`candle_gen::run_curated_sampler`] SDXL inference uses — the curated `ddim` solver over
/// [`DiscreteModelSampling::sdxl`] — with the closure mirroring
/// [`crate::pipeline::Pipeline::denoise_curated`]: σ-space prior, `1/√(σ²+1)` input scaling, CFG batch,
/// raw ε in f32.
#[allow(clippy::too_many_arguments)]
fn preview_latents(
    unet: &UNet2DConditionModel,
    cond: &Tensor,
    cfg: &TrainingConfig,
    lat_h: usize,
    lat_w: usize,
    compute_dtype: DType,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    let steps = (cfg.sample_steps as usize).max(1);
    let guidance = cfg.sample_guidance_scale as f64;
    // CFG fires only above 1.0 (parity with the inference path's `use_guide`); the conditioning is
    // already the `[uncond, cond]` batch, so a no-CFG preview narrows to the cond row.
    let use_guide = guidance > 1.0;

    // The SDXL ε-prediction ModelSampling + the native curated σ schedule (ComfyUI's `normal` default,
    // the same schedule `Pipeline::denoise_curated` resolves from when the request omits a scheduler).
    let sched = sdxl_alpha_schedule()?;
    let ms = DiscreteModelSampling::sdxl(&sched);
    let sigmas = schedule_sigmas(SamplingScheduler::Normal, &ms, steps);

    // sc-3673 launch-portable initial noise: N(0,1) from a seeded CPU `StdRng` moved to the device,
    // scaled into VE σ-space by σ_max (`sigmas[0]`). Kept f32 through the sampler (cast per eval).
    let init = sample_noise(&[1, 4, lat_h, lat_w], seed, device)?;
    let latents = (init * sigmas[0] as f64)?;

    let cond_c = cond.to_dtype(compute_dtype)?;
    let cond_only = cond_c.narrow(0, 1, 1)?;

    // A preview has no cancel/progress surface — a never-cancelled flag + a no-op progress sink.
    let cancel = CancelFlag::new();
    let mut on_progress = |_: gen_core::Progress| {};

    let out = candle_gen::run_curated_sampler(
        Some("ddim"),
        &ms,
        &sigmas,
        latents,
        seed,
        &cancel,
        &mut on_progress,
        // Deliberately dark (epic 16948, sc-16954): this is the TRAINER's periodic sample render,
        // driven from a synthetic request that carries no `PreviewSink` at all — its result is
        // delivered as a finished `TrainingProgress::Sample` image, not as a live denoise stream. The
        // sc-16951 catalog guard pins this as a `DarkSite` so blanking a *render* route later cannot
        // hide behind it. Same decision sc-16950 recorded for Krea's trainer.
        None,
        |x_in, timestep| -> Result<Tensor> {
            // `x_in` is already `1/√(σ²+1)`-scaled by the solver; CFG-batch the single row to
            // `[uncond, cond]` and cast to the UNet compute dtype (exactly the inference closure).
            let model_in = if use_guide {
                Tensor::cat(&[x_in, x_in], 0)?
            } else {
                x_in.clone()
            };
            let model_in = model_in.to_dtype(compute_dtype)?;
            let cond_in = if use_guide { &cond_c } else { &cond_only };
            let noise_pred = unet.forward(&model_in, timestep as f64, cond_in)?;
            let eps = if use_guide {
                let chunks = noise_pred.chunk(2, 0)?;
                let (uncond, cond) = (&chunks[0], &chunks[1]);
                (uncond + ((cond - uncond)? * guidance)?)?
            } else {
                noise_pred
            };
            // Raw ε in f32 so the `DiscreteModelSampling` x0 recombine + solver math stay f32.
            Ok(eps.to_dtype(DType::F32)?)
        },
    )?;
    Ok(out.to_dtype(compute_dtype)?)
}

/// ᾱ at integer DDPM timestep `t`, read from the trainer's OWN noising scheduler (`add_noise(1, 0,
/// t) = √ᾱ_t`), so the x0 recovery uses exactly the coefficients the batch was noised with.
fn alpha_bar_at(scheduler: &dyn Scheduler, t: usize) -> Result<f32> {
    let one = Tensor::ones((1,), DType::F64, &Device::Cpu)?;
    let sqrt_ab = scheduler
        .add_noise(&one, one.zeros_like()?, t)?
        .to_vec1::<f64>()?[0];
    Ok((sqrt_ab * sqrt_ab) as f32)
}

/// The `[0, 1]` noise level of integer timestep `t` (`t / (T − 1)`, 1 = pure noise) — what the
/// perceptual plan's loss windows are expressed in.
fn noise_level_of(t: usize) -> f32 {
    t as f32 / (NUM_TRAIN_TIMESTEPS - 1) as f32
}

/// The integer timestep training a `[0, 1]` noise level (`round(level · (T − 1))`).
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

/// The step's loss on the predicted ε: the ε→noise regression and — epic 2123 E8, when `aux` plans
/// one — the weighted perceptual term on the ε-prediction's x0 `(x_t − √(1−ᾱ)·ε)/√ᾱ` (the cached
/// latent is the scaled SDXL latent TAESDXL decodes directly). On an aux-only step the diffusion
/// term is not computed. `aux = None` is exactly the pre-epic-2123 loss.
#[allow(clippy::too_many_arguments)]
fn step_loss(
    eps: &Tensor,
    target: &Tensor,
    noisy_f32: &Tensor,
    alpha_bar: f32,
    mask_weight: Option<&Tensor>,
    mae: bool,
    aux: Option<&AuxStep<'_>>,
) -> Result<(Tensor, StepLosses)> {
    let (diffusion_on, aux_on) = step_terms(aux);
    let diffusion = if diffusion_on {
        Some(eps_loss(eps, target, mask_weight, mae)?)
    } else {
        None
    };
    let aux_term = match aux {
        Some(a) if aux_on => {
            let param = Parameterization::Epsilon { alpha_bar };
            let x0_hat = param.recover_x0(noisy_f32, &eps.to_dtype(DType::F32)?)?;
            // sc-2124: undo the ε Jacobian's σ_ve amplification (`Parameterization::aux_gain`).
            a.aux_loss_gained(&x0_hat, param.aux_gain())?
        }
        _ => None,
    };
    combine_terms(diffusion, aux_term)
}

/// One micro-step's forward+backward over the installed adapter `Var`s: build the noised latent at
/// timestep `t`, predict ε, regress it toward `noise` (plus, epic 2123 E8, the planned perceptual
/// term — [`step_loss`]), and return the step's [`StepLosses`] + grads keyed by the adapter `Var`s
/// (ready for [`clip_grad_norm`] + [`TrainOptimizer::step`]).
///
/// `use_checkpoint` selects the gradient-checkpointed backward (recompute each block) over the dense
/// `loss.backward()`; both yield the same grads (the `tests` parity gate). A free function (not a
/// method) so the parity test can drive it against a tiny synthetic UNet without real weights.
#[allow(clippy::too_many_arguments)]
fn compute_loss_grads(
    unet: &UNet2DConditionModel,
    scheduler: &dyn Scheduler,
    lora_vars: &[Var],
    x0: &Tensor,
    cond: &Tensor,
    t: usize,
    noise: &Tensor,
    mae: bool,
    mask_weight: Option<&Tensor>,
    compute_dtype: DType,
    use_checkpoint: bool,
    aux: Option<&AuxStep<'_>>,
) -> Result<(StepLosses, GradStore)> {
    let noisy_f32 = scheduler.add_noise(x0, noise.clone(), t)?;
    let noisy = noisy_f32.to_dtype(compute_dtype)?;
    let alpha_bar = match aux {
        Some(_) => alpha_bar_at(scheduler, t)?,
        None => 0.0,
    };
    let target = noise.to_dtype(DType::F32)?;
    let cond_c = cond.to_dtype(compute_dtype)?;
    let bsize = x0.dim(0)?;
    let device = x0.device();
    let t_f64 = t as f64;

    if use_checkpoint {
        // Frozen, constant time embedding shared across every block segment (detached so it is not
        // recomputed per segment-backward).
        let emb = unet
            .time_embed(t_f64, bsize, compute_dtype, device)?
            .detach();
        let h0 = unet.conv_in_forward(&noisy)?;
        // The final segment's loss breakdown is read back through `parts` (declared before the
        // segments, which borrow it).
        let parts = std::cell::Cell::new(None);
        let mut segs: Vec<Segment> = unet.block_segments(&emb, &cond_c);
        // Final segment: the frozen head + the ε→noise regression (+ the planned perceptual term),
        // mapping [final_hidden] → [loss].
        let target_owned = target.clone();
        let (noisy_ref, parts_ref) = (&noisy_f32, &parts);
        segs.push(Box::new(move |st: &[Tensor]| {
            let eps = unet.head_out(&st[0])?;
            let (loss, losses) = step_loss(
                &eps,
                &target_owned,
                noisy_ref,
                alpha_bar,
                mask_weight,
                mae,
                aux,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            parts_ref.set(Some(losses));
            Ok(vec![loss])
        }));
        // State seed: hidden = conv_in_out, res₀ = conv_in_out (the UNet's `down_block_res_xs[0]`).
        let inputs = [h0.clone(), h0];
        let (_, grads) = checkpointed_backward(&segs, &inputs, lora_vars)?;
        drop(segs);
        let losses = parts.take().ok_or_else(|| {
            CandleError::Msg("sdxl trainer: the checkpointed loss segment never ran".into())
        })?;
        Ok((losses, grads))
    } else {
        let eps = unet.forward(&noisy, t_f64, &cond_c)?;
        let (loss, losses) =
            step_loss(&eps, &target, &noisy_f32, alpha_bar, mask_weight, mae, aux)?;
        let grads = loss.backward()?;
        Ok((losses, grads))
    }
}

/// Checkpointed (and optionally 1-block-window streamed) micro-step (`SW-7433`).
#[allow(clippy::too_many_arguments)]
fn compute_loss_grads_with_residency(
    unet: &UNet2DConditionModel,
    scheduler: &dyn Scheduler,
    lora_vars: &[Var],
    x0: &Tensor,
    cond: &Tensor,
    t: usize,
    noise: &Tensor,
    mae: bool,
    mask_weight: Option<&Tensor>,
    compute_dtype: DType,
    residency: gen_core_train::block_residency::ResolvedBlockResidency,
    aux: Option<&AuxStep<'_>>,
) -> Result<(
    StepLosses,
    GradStore,
    candle_gen::train::block_swap::BlockSwapDiagnostics,
)> {
    let noisy_f32 = scheduler.add_noise(x0, noise.clone(), t)?;
    let noisy = noisy_f32.to_dtype(compute_dtype)?;
    let alpha_bar = match aux {
        Some(_) => alpha_bar_at(scheduler, t)?,
        None => 0.0,
    };
    let target = noise.to_dtype(DType::F32)?;
    let cond_c = cond.to_dtype(compute_dtype)?;
    let bsize = x0.dim(0)?;
    let device = x0.device();
    let emb = unet
        .time_embed(t as f64, bsize, compute_dtype, device)?
        .detach();
    let parts = std::cell::Cell::new(None);
    let (_, grads, diag) = unet.checkpointed_backward_with_residency(
        &noisy,
        &emb,
        &cond_c,
        residency,
        lora_vars,
        |eps| {
            let (loss, losses) =
                step_loss(eps, &target, &noisy_f32, alpha_bar, mask_weight, mae, aux)?;
            parts.set(Some(losses));
            Ok(loss)
        },
    )?;
    let losses = parts.take().ok_or_else(|| {
        CandleError::Msg("sdxl trainer: the checkpointed loss segment never ran".into())
    })?;
    Ok((losses, grads, diag))
}

/// Resolve the config's target-module suffixes (default [`SDXL_ATTN_TARGETS`]) to full UNet attention
/// paths, then prune for the adapter kind's inference surface: LoRA keeps the **complete** down/mid/up
/// surface; LoKr excludes `mid_block` (the SDXL LoKr inference loader skips it — sc-2640 — so a
/// mid_block LoKr factor would never load; keeping train/inference in lock-step). Returned paths are
/// full dotted paths, which [`build_lora_targets`] matches exactly.
fn resolve_target_paths(
    unet: &mut UNet2DConditionModel,
    cfg: &TrainingConfig,
) -> Result<Vec<String>> {
    let suffixes: Vec<String> = if cfg.lora_target_modules.is_empty() {
        SDXL_ATTN_TARGETS.iter().map(|s| s.to_string()).collect()
    } else {
        cfg.lora_target_modules.clone()
    };
    let paths: Vec<String> = unet
        .lora_target_paths()?
        .into_iter()
        .filter(|p| {
            suffixes
                .iter()
                .any(|s| p == s || p.ends_with(&format!(".{s}")))
        })
        .filter(|p| match cfg.network_type {
            NetworkType::Lokr => !p.contains("mid_block"),
            NetworkType::Lora => true,
        })
        .collect();
    if paths.is_empty() {
        return Err(CandleError::Msg(format!(
            "sdxl trainer: no adapter targets matched {suffixes:?}"
        )));
    }
    Ok(paths)
}

/// Build the vendored, trainable SDXL UNet from the snapshot `unet/` safetensors at `dtype`. Flash
/// attention is off (non-differentiable; training uses the materialized math attention).
fn build_unet(root: &Path, device: &Device, dtype: DType) -> Result<UNet2DConditionModel> {
    let path = snapshot_file(root, "unet/diffusion_pytorch_model.fp16.safetensors")?;
    let vb = candle_gen::mmap_var_builder(&[path], dtype, device)?;
    Ok(UNet2DConditionModel::new(
        vb,
        4,
        4,
        false,
        sdxl_unet_config(),
    )?)
}

/// Create the output directory, mapping the `io::Error` into the crate error (candle's `CandleError`
/// has no `From<io::Error>`).
fn create_output_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)
        .map_err(|e| CandleError::Msg(format!("create output dir {}: {e}", dir.display())))
}

/// Write the adapter as a PEFT `.safetensors`: LoRA under the SDXL key prefix, LoKr with bare keys.
fn save_adapter(set: &LoraSet, cfg: &TrainingConfig, path: &Path) -> Result<()> {
    let meta = std::collections::HashMap::new();
    match set.kind {
        AdapterKind::Lora => save_lora_peft(set, SDXL_PEFT_PREFIX, &meta, path),
        AdapterKind::Lokr => {
            let _ = cfg; // decompose factor already carried on the set
            save_lokr(set, &meta, path)
        }
    }
}

/// Error label of the SDXL trainer (aux-loss builder, preflight).
const LABEL: &str = "sdxl trainer";

/// SDXL's latent family for the shared aux-loss builder (epic 2123 E8): the 4-channel SDXL VAE
/// latent (`mean × 0.13025`), decoded by TAESDXL (diffusers `scaling_factor 1.0`: it decodes the
/// scaled latent directly); latent-LPIPS family SDXL.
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
fn load_perceptual_path(cfg: &TrainingConfig, device: &Device) -> Result<Option<PerceptualPath>> {
    candle_gen_perceptual::build_perceptual_path(cfg, &aux_loss_context(device))
}

/// Extra training memory (bytes) of the enabled perceptual losses for `items` items: TAESDXL + each
/// loss at the largest bucket edge, plus one reference per (item, bucket) entry (E7).
fn perceptual_footprint_bytes(cfg: &TrainingConfig, items: usize) -> u64 {
    let edges = bucket_edges(cfg);
    let edge = edges.iter().copied().max().unwrap_or(0);
    candle_gen_perceptual::perceptual_footprint(
        cfg,
        &taesdxl_decoder(),
        AuxGeometry::image(edge, items * edges.len()),
    )
}

/// Epic 2123 E7 preflight: with a perceptual loss on, the UNet's resident weights (the `unet/`
/// checkpoint — the lower bound; this trainer has no fitted activation model, so the same base
/// applies checkpointed or dense) plus the aux footprint must fit `budget_bytes`. Depth off ⇒ no
/// check.
fn aux_memory_preflight(
    root: &Path,
    cfg: &TrainingConfig,
    items: usize,
    budget_bytes: u64,
) -> Result<()> {
    let aux = perceptual_footprint_bytes(cfg, items);
    if aux == 0 {
        return Ok(());
    }
    let unet = snapshot_file(root, "unet/diffusion_pytorch_model.fp16.safetensors")?;
    let base = std::fs::metadata(&unet)
        .map_err(|e| CandleError::Msg(format!("{LABEL}: stat {}: {e}", unet.display())))?
        .len();
    flow_match::check_aux_memory(LABEL, base, aux, budget_bytes)
}

/// Identity + capabilities of the candle SDXL trainer: LoRA + LoKr, `backend = "candle"` (the two
/// backend-correct deviations from `mlx-gen-sdxl`'s descriptor are `backend` and the host platform).
pub fn trainer_descriptor() -> TrainerDescriptor {
    TrainerDescriptor {
        id: MODEL_ID,
        family: "sdxl",
        backend: "candle",
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: true,
        // sc-10894 lockstep catch-up: gen-core gained `TrainerDescriptor.supports_control` (mirrors
        // mlx-gen-sdxl's `false`).
        supports_control: false,
        // Adapter-only: no full base fine-tune path (sc-14056). The shared
        // `validate_full_finetune_request` floor makes a `full_finetune` request a typed reject.
        supports_full_finetune: false,
        max_reference_images: 0,
        // Epic 2123 S2 (sc-24827): weight noise + gradient noise at the adapter optimizer
        // update.
        // sc-2127 (epic 2123): multi-resolution buckets — one cached latent per (item, bucket).
        // sc-24828 (epic 2123): subject-masked loss.
        // sc-24830 (epic 2123): depth anchoring through the shared perceptual path (TAESDXL +
        // Depth-Anything-V2), dense and gradient-checkpointed.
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

/// One item's item-major cache entries (sc-2127 × sc-24828): the image at `image_path`, decoded
/// once whole ([`decode_rgb`]), resized onto its aspect-keeping canvas at each bucket edge and
/// encoded by `encode` (`[1, 3, h, w]` → clean latent), each paired with its subject-mask loss
/// weight on THAT bucket's latent grid (`None` when masked loss is off). The mask shares the image's dimensions, so it takes the canvas's own source
/// box (the whole frame unless the source is beyond 4:1).
fn encode_item_buckets(
    image_path: &Path,
    edges: &[u32],
    mask: Option<&PreparedSubjectMask>,
    device: &Device,
    mut encode: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Vec<(Tensor, Option<Tensor>)>> {
    let rgb = decode_rgb(image_path)?;
    edges
        .iter()
        .map(|&edge| {
            let canvas = image_canvas(&rgb, edge, CANVAS_STRIDE, CANVAS_MAX_SIDE);
            let x0 = encode(&canvas_image_tensor(&rgb, &canvas, device)?)?;
            let mask_weight = prepared_subject_mask_weight(
                "sdxl trainer",
                mask,
                |_, _| canvas.crop,
                x0.dims(),
                device,
            )?;
            Ok((x0, mask_weight))
        })
        .collect()
}

/// The bucket index of the largest training edge (the first one on a tie) — previews denoise at
/// this bucket's cached latent grid (epic 2123 E7: run-wide sizing follows the largest edge).
fn largest_bucket(edges: &[u32]) -> usize {
    edges
        .iter()
        .enumerate()
        .fold(0, |best, (i, &e)| if e > edges[best] { i } else { best })
}

/// A loaded candle SDXL trainer. Loading is **lazy** (no file I/O — mirrors [`crate::SdxlGenerator`]):
/// the heavy VAE/CLIP/UNet are built inside [`train`](Trainer::train) at the request's compute dtype.
pub struct SdxlTrainer {
    descriptor: TrainerDescriptor,
    root: PathBuf,
    device: Device,
    /// The three caller-staged SDXL components (epic 13657, sc-13663): the CLIP-L/bigG tokenizers +
    /// the fp16-fix VAE, validated at [`load_trainer`] and consumed in [`train`](Trainer::train) in
    /// place of the deleted render-path self-fetch. The trainer takes the same components through its
    /// spec as the registered generator.
    component_paths: SdxlComponents,
}

/// Construct the (lazy) candle SDXL trainer from a [`LoadSpec`] whose `weights` is the SDXL snapshot
/// directory (the diffusers multi-component tree: `text_encoder/ text_encoder_2/ unet/ …`).
pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => return Err(CandleError::Msg(
            "sdxl trainer expects a snapshot directory (text_encoder/ text_encoder_2/ unet/ …), \
                 not a single .safetensors file"
                .into(),
        )),
    };
    // epic 13657 (sc-13663) load gate: the trainer consumes the SAME three passed-in components as the
    // registered generator through its spec. Validate them up front (a missing one is a caller-
    // actionable load-time error; an unknown key is rejected); the paths are read lazily at `train`.
    let component_paths = SdxlComponents::from_spec(spec, MODEL_ID)?;
    Ok(Box::new(SdxlTrainer {
        descriptor: trainer_descriptor(),
        root,
        device: candle_gen::default_device()?,
        component_paths,
    }))
}

// `register_trainer!` defines the explicit trainer constant and bridges the crate's rich `Result`
// into `gen_core::Result` via `Into::into`.
candle_gen::register_trainer! {
    pub(crate) const TRAINER_REGISTRATION = trainer_descriptor => load_trainer
}

impl Trainer for SdxlTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        // Shared full-base-fine-tune floor (sc-14056): an adapter-only trainer must reject a
        // `full_finetune` request (typed `Unsupported`) rather than silently training a LoRA
        // adapter the caller did not ask for (F-006/F-055).
        gen_core_train::validate_full_finetune_request(self.descriptor(), req)?;
        // Shared control-training floor (F-006/F-055): no control branch, so a `control_type`
        // request is a typed reject, never silently trained as a plain adapter.
        gen_core_train::validate_control_request(self.descriptor(), req)?;
        // Shared training-technique floor (epic 2123 E3): a technique this trainer does not
        // declare (e.g. `weight_noise_sigma > 0`) is a typed refusal, never silently ignored.
        gen_core_train::validate_training_techniques(self.descriptor(), req)?;
        gen_core_train::validate_edit_request(self.descriptor(), req)?;
        self.validate_impl(req).map_err(Into::into)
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
        // Every other `validate` floor too (control / full fine-tune / edit), so a caller that
        // skips `validate` cannot train a request it would refuse.
        self.validate(req)?;
        let mut warnings = Vec::new();
        let output = self.train_impl(req, on_progress, &mut warnings)?;
        Ok(TrainingReport { output, warnings })
    }
}

impl SdxlTrainer {
    /// Reject a request before any expensive load (empty dataset, zero rank, unsupported optimizer).
    fn validate_impl(&self, req: &TrainingRequest) -> Result<()> {
        if req.items.is_empty() {
            return Err(CandleError::Msg("sdxl trainer: dataset is empty".into()));
        }
        if req.config.rank == 0 {
            return Err(CandleError::Msg("sdxl trainer: rank must be > 0".into()));
        }
        if !TrainOptimizer::is_supported(&req.config.optimizer) {
            return Err(CandleError::Msg(format!(
                "sdxl trainer: optimizer '{}' is not available (supported: adamw, adam, rose, prodigy)",
                req.config.optimizer
            )));
        }
        Ok(())
    }

    /// The rich-`Result` body behind [`Trainer::train`]; the trait wrapper bridges its tail into
    /// [`gen_core::Error`], keeping `?` on candle/family helpers transparent here.
    fn train_impl(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
        warnings: &mut Vec<gen_core::GenerationWarning>,
    ) -> Result<TrainingOutput> {
        self.validate_impl(req)?;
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
                "owner": "sdxl-native-training",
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
        // sc-2127 — one training edge per resolution bucket (just `[resolution]` when buckets are off).
        let edges = bucket_edges(cfg);
        let compute_dtype = parse_compute_dtype(&cfg.train_dtype);
        // Epic 2123 E7 + E8: admit the perceptual models, then load them BEFORE caching so a missing
        // checkpoint fails fast (`None` — nothing loaded — when no aux loss is on).
        aux_memory_preflight(
            &self.root,
            cfg,
            req.items.len(),
            flow_match::device_training_budget_bytes(device, LABEL),
        )?;
        let perceptual = load_perceptual_path(cfg, device)?;

        // --- load + cache: VAE latents (.mean × scale) + dual-CLIP conditioning ---
        on_progress(TrainingProgress::LoadingModel);
        let vae = {
            let vae_source = self.component_paths.vae_fp16_fix.as_ref().ok_or_else(|| {
                CandleError::Msg("sdxl trainer requires the fp16-fix VAE component".into())
            })?;
            let vb =
                candle_gen::mmap_var_builder(&[resolve_vae_file(vae_source)], DType::F32, device)?;
            VaeMomentsEncoder::new(vb, VAE_SCALE)?
        };
        let clip = DualClip::load(
            &self.root,
            device,
            &self.component_paths.tokenizer_clip_l,
            &self.component_paths.tokenizer_clip_bigg,
        )?;

        let total = req.items.len() as u32;
        // Item-major: `cache[item * edges.len() + bucket]` (sc-2127) of `(x0 latent, conditioning,
        // subject-mask loss weight)` — the weight (broadcast to that bucket's latent shape) is `None`
        // unless subject-masked loss is on (sc-24828).
        let mut cache: Vec<(Tensor, Tensor, Option<Tensor>)> =
            Vec::with_capacity(req.items.len() * edges.len());
        for (i, item) in req.items.iter().enumerate() {
            if req.cancel.is_cancelled() {
                break;
            }
            on_progress(TrainingProgress::Caching {
                current: i as u32 + 1,
                total,
            });
            let cond = cache_frozen_encoder_output(clip.encode(&item.caption)?);
            // Decoded once, whole; resized onto its aspect-keeping canvas per bucket edge
            // (`encode_item_buckets`). Every step trains ONE cached entry, so entries of different
            // shapes never share a batch.
            // The item's subject mask, read + checked once (None when masked loss is off).
            let mask = PreparedSubjectMask::load_if_enabled(
                "sdxl trainer",
                item,
                cfg.subject_mask_loss.as_ref(),
            )?;
            let buckets =
                encode_item_buckets(&item.image_path, &edges, mask.as_ref(), device, |img| {
                    Ok(cache_frozen_encoder_output(vae.encode_mean(img)?))
                })?;
            for (x0, mask_weight) in buckets {
                cache.push((x0, cond.clone(), mask_weight));
            }
        }

        // --- preview samples (sc-8650): pre-encode the prompts + load a resident VAE decoder ---
        // While the dual CLIP is still resident, encode up to SAMPLE_PROMPT_CAP sample prompts into the
        // CFG batch `[uncond, cond]` (`cat([empty-negative, positive])`, exactly the inference
        // `text_embeddings` layout) and load the f16 VAE *decoder* (the cache pass only built the moments
        // *encoder*). `None` when sampling is off, so the no-preview path keeps the prior footprint.
        let preview: Option<SamplePreview> =
            if cfg.sample_every > 0 && !cfg.sample_prompts.is_empty() {
                // sc-20528: the `[uncond, cond]` stack below is a batch-axis concat, so every row must
                // share a sequence length — encode the empty negative AND every sample prompt at one
                // window count computed over all of them (1 unless a sample prompt is over-long).
                let sample_texts: Vec<&str> = std::iter::once("")
                    .chain(
                        cfg.sample_prompts
                            .iter()
                            .take(SAMPLE_PROMPT_CAP)
                            .map(String::as_str),
                    )
                    .collect();
                let chunks = clip.plan_chunks(&sample_texts)?;
                // The empty-negative conditioning is prompt-independent — encode it once and reuse it
                // as the CFG `uncond` row for every preview prompt.
                let uncond = clip.encode_at("", chunks)?;
                let mut conds = Vec::new();
                let mut prompts = Vec::new();
                for prompt in cfg.sample_prompts.iter().take(SAMPLE_PROMPT_CAP) {
                    let cond = clip.encode_at(prompt, chunks)?;
                    conds.push(cache_frozen_encoder_output(
                        Tensor::cat(&[uncond.clone(), cond], 0)?.to_dtype(compute_dtype)?,
                    ));
                    prompts.push(prompt.clone());
                }
                let vae_source = self.component_paths.vae_fp16_fix.as_ref().ok_or_else(|| {
                    CandleError::Msg("sdxl trainer requires the fp16-fix VAE component".into())
                })?;
                let vae_decoder = load_sdxl_vae(vae_source, device, compute_dtype)?;
                Some(SamplePreview {
                    conds,
                    prompts,
                    vae: vae_decoder,
                })
            } else {
                None
            };

        // Encoders are dead weight once the dataset is cached — drop them before the UNet loads.
        drop(clip);
        drop(vae);
        if cache.is_empty() {
            if req.cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            return Err(CandleError::Msg(
                "sdxl trainer: no usable dataset items".into(),
            ));
        }

        // --- build UNet + install adapters ---
        let mut unet = build_unet(&self.root, device, compute_dtype)?;
        let target_paths = resolve_target_paths(&mut unet, cfg)?;
        let lora_set = match cfg.network_type {
            NetworkType::Lora => build_lora_targets(
                &mut unet,
                &target_paths,
                cfg.rank,
                cfg.alpha,
                cfg.seed,
                device,
            )?,
            NetworkType::Lokr => build_lokr_targets(
                &mut unet,
                &target_paths,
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
                "owner": "sdxl-actual-raw-cache",
                "entries": cache.iter().map(|(latent, caption, _)| serde_json::json!({"latent":latent.dims(),"caption":caption.dims()})).collect::<Vec<_>>()
            }));
        }
        let mut contexts = std::collections::HashMap::<_, Tensor>::new();
        for (_, context, _) in &mut cache {
            let id = context.id();
            *context = match contexts.get(&id) {
                Some(context) => context.clone(),
                None => {
                    let context = context.to_dtype(compute_dtype)?;
                    contexts.insert(id, context.clone());
                    context
                }
            };
        }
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
        let budget = flow_match::device_training_budget_bytes(device, LABEL);
        let aux_bytes = perceptual_footprint_bytes(cfg, req.items.len());
        let residency_plan = unet.block_residency_plan(
            cfg,
            preparation_bytes.saturating_add(aux_bytes),
            Some(budget),
        )?;
        let residency = residency_plan.residency;
        if residency.is_streamed() {
            unet.offload_blocks_to_host()?;
        }
        let use_checkpoint = cfg.gradient_checkpointing || residency.is_streamed();

        // --- scheduler + optimizer + schedule ---
        let scheduler = DDIMSchedulerConfig::default().build(NUM_TRAIN_TIMESTEPS)?;
        let mae = matches!(cfg.loss_type.to_ascii_lowercase().as_str(), "mae" | "l1");
        // AdamW with wd=0 ≡ Adam, so the one optimizer covers both choices.
        let weight_decay = if cfg.optimizer.eq_ignore_ascii_case("adam") {
            0.0
        } else {
            cfg.weight_decay
        };
        let mut opt = TrainOptimizer::from_config(
            &cfg.optimizer,
            lora_set.vars.clone(),
            cfg.learning_rate,
            weight_decay,
        )?;
        let accum = cfg.gradient_accumulation.max(1);
        let (total_updates, warmup_updates) =
            schedule_updates(cfg.steps, accum, cfg.lr_warmup_steps);
        let stem = file_stem(&req.file_name).to_string();

        // --- train loop ---
        // Preview latent grid (sc-8650): the cached `x0`'s spatial dims are the exact /8 latent grid the
        // dataset was encoded at, so a preview denoises at a shape the run trains at — item 0's
        // aspect-keeping canvas (non-square for a non-square item) at the LARGEST bucket edge
        // (sc-2127; item-major cache, so that is `cache[largest_bucket]`), within the `edge²` area
        // the memory preflight prices.
        let (lat_h, lat_w) = {
            let (_, _, h, w) = cache[largest_bucket(&edges)].0.dims4()?;
            (h, w)
        };
        // sc-2127: which cached (item, bucket) latent each step trains on (round-robin over items
        // for a single bucket — the pre-bucket order; a seeded per-epoch shuffle otherwise).
        let schedule =
            BucketSchedule::new(cache.len() / edges.len(), &cfg.training_buckets(), cfg.seed);
        // Epic 2123 E8: references per (item, bucket) entry once (the cached latent is already
        // TAESDXL's NCHW input), the alternation over the schedule's windows.
        // sc-24832: the job's subject masks (restricted normal loss) reach every reference,
        // cropped like the image and resampled onto its decoded size.
        let mut perceptual = perceptual;
        if let Some(path) = perceptual.as_mut() {
            path.attach_subject_masks(gen_core_train::subject_mask::PerceptualSubjectMasks::load(
                "sdxl trainer",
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
        let mut accumulated: Option<GradStore> = None;
        let mut update_idx = 0u32;
        let mut last_loss = 0.0f32;
        let mut steps_run = 0u32;
        for step in 1..=cfg.steps {
            if req.cancel.is_cancelled() {
                break;
            }
            candle_gen::train::profile::cohort_begin_step(device)?;
            let sample = step_sample(aux_driver.as_mut(), step, &schedule);
            let (x0, cond, mask_weight) = &cache[sample.entry];
            let t = sample_timestep(cfg.seed.wrapping_mul(0x9E37_79B9).wrapping_add(step as u64));
            let noise = sample_noise(
                x0.dims(),
                cfg.seed.wrapping_add(step as u64).wrapping_mul(2) + 1,
                device,
            )?;
            let (t, aux) = plan_timestep(&sample, t)?;
            let (losses, grads) = if residency.is_streamed() {
                let (losses, grads, _) = compute_loss_grads_with_residency(
                    &unet,
                    scheduler.as_ref(),
                    &lora_set.vars,
                    x0,
                    cond,
                    t,
                    &noise,
                    mae,
                    mask_weight.as_ref(),
                    compute_dtype,
                    residency,
                    aux.as_ref(),
                )?;
                (losses, grads)
            } else {
                compute_loss_grads(
                    &unet,
                    scheduler.as_ref(),
                    &lora_set.vars,
                    x0,
                    cond,
                    t,
                    &noise,
                    mae,
                    mask_weight.as_ref(),
                    compute_dtype,
                    use_checkpoint,
                    aux.as_ref(),
                )?
            };
            last_loss = losses.total;
            steps_run = step;
            accumulate_grads(&mut accumulated, grads, &lora_set.vars)?;

            if step % accum == 0 || step == cfg.steps {
                let mult =
                    lr_multiplier(cfg.lr_scheduler, update_idx, total_updates, warmup_updates);
                opt.set_lr_scaled(mult);
                let mut avg = accumulated
                    .take()
                    .expect("an update fires only after accumulation");
                // Average by the window's ACTUAL micro-step count (F-017): the final flush at
                // `step == cfg.steps` with `steps % accum != 0` holds fewer than `accum` grads, and
                // a `1/accum` scale would down-weight that tail update (and its gradient noise).
                let divisor = accumulation_divisor(step, accum);
                scale_grads(&mut avg, &lora_set.vars, 1.0 / divisor as f64)?;
                // Epic 2123 (sc-24827): clip → gradient noise → step → weight noise.
                candle_gen::train::profile::cohort_before_update(&avg, &lora_set.vars)?;
                adapter_optimizer_step(&mut opt, &mut avg, &lora_set, cfg, update_idx, cfg.seed)?;
                candle_gen::train::profile::cohort_after_update();
                update_idx += 1;
            }

            candle_gen::train::profile::cohort_end_step(device, last_loss, &lora_set.vars, "sdxl")?;
            on_progress(TrainingProgress::Training {
                step,
                total: cfg.steps,
                loss: last_loss,
            });

            // Preview samples (sc-8650): at each cadence render every pre-encoded prompt on the live,
            // partially-trained UNet (adapters are eager `Var`s — the denoise sees the current factors)
            // and emit a `Sample` event per image. Best-effort: a render error is logged and skipped so
            // a transient preview failure never aborts the training run.
            if cfg.sample_every > 0 && step % cfg.sample_every == 0 {
                if let Some(preview) = &preview {
                    if residency.is_streamed() {
                        unet.restore_blocks_to_device(device)?;
                    }
                    let total_previews = preview.prompts.len() as u32;
                    // Freeze adapters to detached snapshots so the preview denoise runs graph-free (the
                    // factor `Var`s are otherwise tracked → the forward's activations are retained →
                    // OOM at full resolution). Restored right after so training keeps its grads.
                    let _ = unet.visit_lora_mut(&mut |ll| {
                        ll.freeze_adapter();
                        Ok(())
                    });
                    for (i, prompt) in preview.prompts.iter().enumerate() {
                        let seed = candle_gen::train::flow_match::sample_seed(cfg.seed, step, i);
                        match render_one_preview(
                            &unet,
                            &preview.vae,
                            &preview.conds[i],
                            cfg,
                            lat_h,
                            lat_w,
                            compute_dtype,
                            seed,
                            device,
                        ) {
                            Ok(image) => on_progress(TrainingProgress::Sample {
                                step,
                                index: i as u32 + 1,
                                total: total_previews,
                                prompt: prompt.clone(),
                                image,
                            }),
                            Err(e) => {
                                eprintln!(
                                    "[sc-8650] sdxl: preview sample failed at step {step} \
                                     (prompt {}): {e} — skipping",
                                    i + 1
                                );
                                warnings.push(gen_core::train::preview_sample_failed(
                                    step,
                                    i as u32 + 1,
                                    &e,
                                ));
                            }
                        }
                    }
                    let _ = unet.visit_lora_mut(&mut |ll| {
                        ll.thaw_adapter();
                        Ok(())
                    });
                    if residency.is_streamed() {
                        unet.offload_blocks_to_host()?;
                    }
                }
            }

            if cfg.save_every > 0 && step % cfg.save_every == 0 && step != cfg.steps {
                create_output_dir(&req.output_dir)?;
                let ckpt = req.output_dir.join(checkpoint_filename(&stem, step));
                save_adapter(&lora_set, cfg, &ckpt)?;
                on_progress(TrainingProgress::Checkpoint { step });
            }
        }

        // Cancelled before a single step completed: the factors are still the no-op init (`B = 0`),
        // so surface the typed cancellation rather than shipping an identity adapter as a result.
        if steps_run == 0 {
            return Err(CandleError::Canceled);
        }

        // --- save final adapter ---
        on_progress(TrainingProgress::Saving);
        create_output_dir(&req.output_dir)?;
        let adapter_path = req.output_dir.join(&req.file_name);
        save_adapter(&lora_set, cfg, &adapter_path)?;
        Ok(TrainingOutput {
            adapter_path,
            steps: steps_run,
            final_loss: last_loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unet::{BlockConfig, UNet2DConditionModelConfig};
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};

    /// A lazy-loadable trainer spec: the given `weights` plus the three staged components (epic 13657,
    /// sc-13663) the trainer load gate now requires. Placeholder component paths are never read until
    /// `train`, so they are fine for the lazy-resolution + validate tests here.
    fn trainer_spec(weights: WeightsSource) -> LoadSpec {
        LoadSpec::new(weights)
            .with_component(
                "tokenizer_clip_l",
                WeightsSource::File("/nonexistent/clip_l/tokenizer.json".into()),
            )
            .with_component(
                "tokenizer_clip_bigg",
                WeightsSource::File("/nonexistent/clip_bigg/tokenizer.json".into()),
            )
            .with_component(
                "vae_fp16_fix",
                WeightsSource::File("/nonexistent/vae.safetensors".into()),
            )
    }

    /// A tiny SDXL-shaped UNet (one cross-attn down block + one basic block + cross-attn mid/up) that
    /// exercises the LoRA seam + the block-segment checkpointing cheaply on CPU, with random weights.
    fn tiny_unet(vb: VarBuilder) -> UNet2DConditionModel {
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
        UNet2DConditionModel::new(vb, 4, 4, false, cfg).unwrap()
    }

    /// The pre-epic-2123 call shape (no perceptual step) for the legacy tests.
    #[allow(clippy::too_many_arguments)]
    fn compute_loss_grads(
        unet: &UNet2DConditionModel,
        scheduler: &dyn Scheduler,
        lora_vars: &[Var],
        x0: &Tensor,
        cond: &Tensor,
        t: usize,
        noise: &Tensor,
        mae: bool,
        mask_weight: Option<&Tensor>,
        compute_dtype: DType,
        use_checkpoint: bool,
    ) -> Result<(f32, GradStore)> {
        super::compute_loss_grads(
            unet,
            scheduler,
            lora_vars,
            x0,
            cond,
            t,
            noise,
            mae,
            mask_weight,
            compute_dtype,
            use_checkpoint,
            None,
        )
        .map(|(l, g)| (l.total, g))
    }

    fn grad_vec(grads: &GradStore, v: &Var) -> Vec<f32> {
        grads
            .get(v.as_tensor())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    /// Issue #2249: cached VAE/CLIP outputs are constants for the optimizer loop. If their encoder
    /// graph remains attached, every dataset item retains its full CUDA graph and VRAM grows until
    /// the next item or the UNet load fails with CUDA_ERROR_OUT_OF_MEMORY.
    #[test]
    fn cached_encoder_outputs_are_detached_from_their_graph() {
        let source =
            Var::from_tensor(&Tensor::from_vec(vec![1.0f32, 2.0], (1, 2), &Device::Cpu).unwrap())
                .unwrap();
        let encoded = (source.as_tensor() * 2.0).unwrap();
        let cached = cache_frozen_encoder_output(encoded);
        let grads = cached.sqr().unwrap().sum_all().unwrap().backward().unwrap();

        assert!(
            grads.get(source.as_tensor()).is_none(),
            "a cached encoder output must not retain its source computation graph"
        );
    }

    /// The correctness gate for the `gradient_checkpointing` lever: the checkpointed backward
    /// (block-recompute) must reproduce the dense `loss.backward()` grads (mod float reassociation),
    /// over a real SDXL-shaped UNet with nonzero LoRA factors so every adapter `Var` carries signal.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn dense_and_checkpoint_grads_match() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let _fixture = tiny_unet(vb);
        let weights = vm
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, value)| (name.clone(), value.as_tensor().detach()))
            .collect();
        let mut unet = tiny_unet(VarBuilder::from_tensors(weights, DType::F32, &dev));
        // sc-11679 widened `visit_lora_mut` to the time-embedding heads, but the checkpoint backward
        // treats the time embedding as a detached per-step constant (compute_loss_grads), so a
        // `time_embedding` adapter carries a gradient in the dense forward but NOT the checkpoint one —
        // an intentional asymmetry that this dense-vs-checkpoint parity gate must not train. The resnet
        // `time_emb_proj` leaves stay in (they live inside the block forward, so both paths carry them).
        let paths: Vec<String> = unet
            .lora_target_paths()
            .unwrap()
            .into_iter()
            .filter(|p| !p.starts_with("time_embedding.") && !p.starts_with("add_embedding."))
            .collect();
        let set = build_lora_targets(&mut unet, &paths, 4, 8.0, 7, &dev).unwrap();
        // Move B off zero so both A and B grads are nonzero (a no-op-init adapter would zero A's grad).
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }

        let scheduler = DDIMSchedulerConfig::default()
            .build(NUM_TRAIN_TIMESTEPS)
            .unwrap();
        let x0 = Tensor::randn(0f32, 1f32, (1, 4, 16, 16), &dev).unwrap();
        let cond = Tensor::randn(0f32, 1f32, (1, 7, 64), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, 4, 16, 16), &dev).unwrap();

        let (loss_ref, g_ref) = compute_loss_grads(
            &unet,
            scheduler.as_ref(),
            &set.vars,
            &x0,
            &cond,
            500,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        assert!(
            unet.training_preparation_bytes(std::slice::from_ref(&cond))
                .unwrap()
                > 0
        );
        unet.prepare_training(std::slice::from_ref(&cond)).unwrap();
        let (loss_d, g_d) = compute_loss_grads(
            &unet,
            scheduler.as_ref(),
            &set.vars,
            &x0,
            &cond,
            500,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        let (loss_c, g_c) = compute_loss_grads(
            &unet,
            scheduler.as_ref(),
            &set.vars,
            &x0,
            &cond,
            500,
            &noise,
            false,
            None,
            DType::F32,
            true,
        )
        .unwrap();

        assert!(
            (loss_ref - loss_d).abs() < 1e-4,
            "prepared/fused UNet loss {loss_ref} vs {loss_d}"
        );
        assert!(
            (loss_d - loss_c).abs() < 1e-4,
            "loss: dense {loss_d} vs checkpoint {loss_c}"
        );
        let mut saw_nonzero = false;
        for (idx, v) in set.vars.iter().enumerate() {
            assert!(
                g_d.get(v.as_tensor()).is_some() && g_c.get(v.as_tensor()).is_some(),
                "var {idx} missing a gradient (dense or checkpoint)"
            );
            let a = grad_vec(&g_d, v);
            let b = grad_vec(&g_c, v);
            assert_eq!(a.len(), b.len());
            for (reference, cached) in grad_vec(&g_ref, v).iter().zip(&a) {
                assert!(
                    (reference - cached).abs() < 1e-4,
                    "prepared/fused UNet gradient {idx}: {reference} vs {cached}"
                );
            }
            for (x, y) in a.iter().zip(b.iter()) {
                assert!(
                    (x - y).abs() < 1e-4,
                    "grad mismatch (dense {x} vs checkpoint {y})"
                );
                if x.abs() > 1e-6 {
                    saw_nonzero = true;
                }
            }
        }
        assert!(saw_nonzero, "expected nonzero adapter grads to compare");

        // A cached frozen K/V base must still read the newly updated live residual.
        let (_, factor) = set
            .named_vars()
            .into_iter()
            .find(|(name, _)| name.contains("attn2.to_k.") && name.contains("lora_B"))
            .unwrap();
        factor.set(&(factor.as_tensor() + 0.02).unwrap()).unwrap();
        let (updated, _) = compute_loss_grads(
            &unet,
            scheduler.as_ref(),
            &set.vars,
            &x0,
            &cond,
            500,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        assert!(
            (updated - loss_d).abs() > 1e-9,
            "cached K/V swallowed a live adapter update"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED training::tests::dense_and_checkpoint_grads_match"
        );
    }

    /// sc-24828: subject-masked loss on both backward paths. An all-ones map is the unweighted loss;
    /// an all-zero map zeroes the loss AND every adapter gradient (dense and checkpointed — a path
    /// that dropped the weight would train on the background); a half map matches across paths.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn subject_mask_weight_reaches_both_backward_paths() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut unet = tiny_unet(vb);
        let paths: Vec<String> = unet
            .lora_target_paths()
            .unwrap()
            .into_iter()
            .filter(|p| !p.starts_with("time_embedding.") && !p.starts_with("add_embedding."))
            .collect();
        let set = build_lora_targets(&mut unet, &paths, 4, 8.0, 7, &dev).unwrap();
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        let scheduler = DDIMSchedulerConfig::default()
            .build(NUM_TRAIN_TIMESTEPS)
            .unwrap();
        let shape = [1usize, 4, 16, 16];
        let x0 = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let cond = Tensor::randn(0f32, 1f32, (1, 7, 64), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let map = |w: &[f32]| {
            candle_gen::train::flow_match::subject_mask_weight(w, 16, 16, &shape, &dev).unwrap()
        };
        let run = |weight: Option<&Tensor>, ckpt: bool| {
            compute_loss_grads(
                &unet,
                scheduler.as_ref(),
                &set.vars,
                &x0,
                &cond,
                500,
                &noise,
                false,
                weight,
                DType::F32,
                ckpt,
            )
            .unwrap()
        };
        let (plain, _) = run(None, false);
        let ones = map(&[1.0; 256]);
        assert!((run(Some(&ones), false).0 - plain).abs() < 1e-6);
        let zeros = map(&[0.0; 256]);
        for ckpt in [false, true] {
            let (loss, grads) = run(Some(&zeros), ckpt);
            assert_eq!(
                loss, 0.0,
                "ckpt={ckpt}: an all-background map must zero the loss"
            );
            for v in &set.vars {
                if let Some(g) = grads.get(v.as_tensor()) {
                    let g = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    assert!(
                        g.iter().all(|x| *x == 0.0),
                        "ckpt={ckpt}: nonzero adapter grad"
                    );
                }
            }
        }
        let half: Vec<f32> = (0..256)
            .map(|i| if i % 16 < 8 { 1.0 } else { 0.0 })
            .collect();
        let half = map(&half);
        let (dense, _) = run(Some(&half), false);
        let (ckpt, _) = run(Some(&half), true);
        assert!(dense > 0.0 && dense < plain, "{dense} vs {plain}");
        assert!(
            (dense - ckpt).abs() < 1e-4,
            "dense {dense} vs checkpoint {ckpt}"
        );
        assert!(trainer_descriptor().techniques.subject_mask_loss);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::subject_mask_weight_reaches_both_backward_paths");
    }

    /// sc-24828 × sc-2127: with masked loss on and two buckets, each cached latent carries a weight
    /// of ITS OWN shape (built on that bucket's aspect-keeping grid), and the masked-out region is
    /// zero — the whole frame is kept, so the subject (the left half) stays the left half.
    #[test]
    fn subject_mask_weight_follows_each_buckets_latent() {
        use candle_core::IndexOp;
        use candle_gen::gen_core::train::TrainingItem;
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
        for ((x0, w), (gw, gh)) in entries.iter().zip([(8usize, 4usize), (16, 12)]) {
            assert_eq!(x0.dims(), &[1, 3, gh, gw]);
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
        assert!(off.iter().all(|(_, w)| w.is_none()));
    }

    /// The training canvas keeps a portrait's aspect on the UNet's 32 px grid (no square crop, no
    /// upscale, area within the square `edge²` the preflight prices), and only a source beyond 4:1
    /// is cut — the same box the perceptual masks take.
    #[test]
    fn a_portrait_trains_on_its_own_32_strided_canvas() {
        use gen_core_train::subject_mask::CropBox;
        let c = gen_core_train::canvas::training_canvas(
            (1365, 2048),
            1024,
            CANVAS_STRIDE,
            CANVAS_MAX_SIDE,
        );
        assert_eq!(c.crop, CropBox::full(1365, 2048));
        assert_eq!(c.size(), (832, 1248));
        assert_eq!((c.width % 32, c.height % 32), (0, 0));
        assert!(c.area() <= 1024 * 1024);
        // Never upscaled: a 640×960 source at edge 1024 trains at its own size.
        let small = gen_core_train::canvas::training_canvas(
            (640, 960),
            1024,
            CANVAS_STRIDE,
            CANVAS_MAX_SIDE,
        );
        assert_eq!(small.size(), (640, 960));
        assert_eq!(canvas_crop(1365, 2048), CropBox::full(1365, 2048));
        let strip = canvas_crop(5000, 1000);
        assert_eq!((strip.x, strip.width, strip.height), (500, 4000, 1000));
    }

    /// F-083 / sc-11173: the trainer preview drives the SAME curated sampler SDXL inference uses, not
    /// the native candle-transformers `DDIMScheduler` loop that sc-10826 diagnosed as rendering a
    /// ghosted double-exposure. Two guards:
    ///  1. The hardcoded preview solver name `"ddim"` is a real advertised curated solver (so it takes
    ///     the curated `ddim` path, never the silent Euler fallback — mirrors the pipeline's
    ///     `DEFAULT_SAMPLER` gate).
    ///  2. `preview_latents` runs the curated sampler end-to-end over a tiny SDXL-shaped UNet (CFG on)
    ///     and returns a finite latent of the exact `[1, 4, lat_h, lat_w]` shape the decode expects.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn preview_uses_curated_sampler() {
        assert!(
            candle_gen::curated_sampler_names().contains(&"ddim"),
            "the preview's `ddim` solver must be an advertised curated sampler, not a Euler fallback"
        );

        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut unet = tiny_unet(vb);
        let paths = unet.lora_target_paths().unwrap();
        let set = build_lora_targets(&mut unet, &paths, 4, 8.0, 7, &dev).unwrap();
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }

        // `[uncond, cond]` dual-CLIP-shaped conditioning at the tiny cross-attention dim (64).
        let cond = Tensor::randn(0f32, 1f32, (2, 7, 64), &dev).unwrap();
        let cfg = TrainingConfig {
            sample_steps: 3,
            sample_guidance_scale: 5.0,
            ..TrainingConfig::default()
        };
        let (lat_h, lat_w) = (16, 16);
        let latents =
            preview_latents(&unet, &cond, &cfg, lat_h, lat_w, DType::F32, 42, &dev).unwrap();
        assert_eq!(latents.dims4().unwrap(), (1, 4, lat_h, lat_w));
        let flat = latents.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            flat.iter().all(|v| v.is_finite()),
            "curated preview latents must be finite"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::preview_uses_curated_sampler");
    }

    /// `sample_timestep` is deterministic in its seed and lands in `[0, NUM_TRAIN_TIMESTEPS)`.
    #[test]
    fn timestep_is_deterministic_and_in_range() {
        for seed in [0u64, 1, 42, 9999] {
            let a = sample_timestep(seed);
            let b = sample_timestep(seed);
            assert_eq!(a, b);
            assert!(a < NUM_TRAIN_TIMESTEPS);
        }
        // Distinct seeds generally differ (not a hard guarantee, but a sanity check on the mapping).
        assert_ne!(sample_timestep(1), sample_timestep(2));
    }

    /// F-061 / sc-9045: the trainer no longer carries a private UNet config — it builds `build_unet`
    /// from the single **exported** [`crate::unet::sdxl_unet_config`] the inference lanes share, so
    /// train-vs-inference config drift after a candle re-pin is structurally impossible. Pin the
    /// canonical SDXL values here so an accidental edit to the one source of truth is caught, not
    /// silently propagated.
    #[test]
    fn trainer_uses_exported_unet_config() {
        let c = sdxl_unet_config();
        assert_eq!(c.blocks.len(), 3);
        assert_eq!(c.blocks[0].out_channels, 320);
        assert_eq!(c.blocks[0].use_cross_attn, None);
        assert_eq!(c.blocks[0].attention_head_dim, 5);
        assert_eq!(c.blocks[1].out_channels, 640);
        assert_eq!(c.blocks[1].use_cross_attn, Some(2));
        assert_eq!(c.blocks[1].attention_head_dim, 10);
        assert_eq!(c.blocks[2].out_channels, 1280);
        assert_eq!(c.blocks[2].use_cross_attn, Some(10));
        assert_eq!(c.blocks[2].attention_head_dim, 20);
        assert_eq!(c.cross_attention_dim, 2048);
        assert_eq!(c.layers_per_block, 2);
        assert_eq!(c.norm_num_groups, 32);
        assert_eq!(c.downsample_padding, 1);
        assert!(c.use_linear_projection);
        assert!(!c.center_input_sample);
        assert!(c.flip_sin_to_cos);
    }

    /// The trainer resolves through the explicit family registry as the candle
    /// SDXL trainer; `load_trainer` is lazy, so a nonexistent weights dir still resolves.
    #[test]
    fn trainer_registers_and_resolves_as_candle() {
        let spec = trainer_spec(WeightsSource::Dir("/nonexistent".into()));
        let t = crate::provider_registry()
            .unwrap()
            .load_trainer("sdxl", &spec)
            .expect("candle sdxl trainer is registered");
        assert_eq!(t.descriptor().id, "sdxl");
        assert_eq!(t.descriptor().backend, "candle");
        assert!(t.descriptor().supports_lora);
        assert!(t.descriptor().supports_lokr);
    }

    /// sc-2127: the trainer declares resolution buckets, and previews size for the cache slot of
    /// the largest bucket edge (the first on a tie; slot 0 when buckets are off).
    #[test]
    fn descriptor_declares_buckets_and_previews_use_the_largest_edge() {
        assert!(trainer_descriptor().techniques.resolution_buckets);
        assert_eq!(largest_bucket(&[512]), 0);
        assert_eq!(largest_bucket(&[512, 1024, 768]), 1);
        assert_eq!(largest_bucket(&[1024, 512, 1024]), 0);
    }

    /// epic 13657 (sc-13663): the trainer takes the SAME three components as the registered generator
    /// through its spec, and its load gate rejects a missing or unknown one up front — a caller-
    /// actionable load-time error, not a mid-train fetch. Weights-free (the paths are never read here).
    #[test]
    fn trainer_load_gates_on_components() {
        // All three staged ⇒ resolves.
        let ok = trainer_spec(WeightsSource::Dir("/nonexistent".into()));
        assert!(load_trainer(&ok).is_ok());

        // Each required id removed in turn ⇒ a load error naming the missing id.
        for id in ["tokenizer_clip_l", "tokenizer_clip_bigg", "vae_fp16_fix"] {
            let mut spec = trainer_spec(WeightsSource::Dir("/nonexistent".into()));
            spec.components.remove(id);
            let err = load_trainer(&spec)
                .err()
                .unwrap_or_else(|| panic!("missing '{id}' must be a load error"))
                .to_string();
            assert!(
                err.contains(id),
                "the error must name the missing id '{id}': {err}"
            );
        }

        // An unrecognized component key ⇒ a load error (the reject-unknown guard).
        let mut bad = trainer_spec(WeightsSource::Dir("/nonexistent".into()));
        bad.components
            .insert("mystery".to_string(), WeightsSource::File("/m".into()));
        assert!(
            load_trainer(&bad).is_err(),
            "an unknown component key must be rejected at trainer load"
        );
    }

    /// `validate` rejects an empty dataset, zero rank, and an unsupported optimizer before any load.
    #[test]
    fn validate_rejects_bad_requests() {
        use candle_gen::gen_core::runtime::CancelFlag;
        let spec = trainer_spec(WeightsSource::Dir("/nonexistent".into()));
        let t = crate::provider_registry()
            .unwrap()
            .load_trainer("sdxl", &spec)
            .unwrap();

        let item = candle_gen::gen_core::train::TrainingItem {
            image_path: "/img.png".into(),
            caption: "x".into(),
            control_image_path: None,
            model_options: Default::default(),
            reference_image_paths: Vec::new(),
            subject_mask_path: None,
        };
        let base = TrainingRequest {
            items: vec![item.clone()],
            config: TrainingConfig::default(),
            output_dir: "/out".into(),
            file_name: "a.safetensors".into(),
            trigger_words: vec![],
            cancel: CancelFlag::new(),
        };
        assert!(t.validate(&base).is_ok());

        let empty = TrainingRequest {
            items: vec![],
            ..base.clone()
        };
        assert!(t.validate(&empty).is_err());

        let zero_rank = TrainingRequest {
            config: TrainingConfig {
                rank: 0,
                ..TrainingConfig::default()
            },
            ..base.clone()
        };
        assert!(t.validate(&zero_rank).is_err());

        let bad_opt = TrainingRequest {
            config: TrainingConfig {
                optimizer: "lion".into(),
                ..TrainingConfig::default()
            },
            ..base
        };
        assert!(t.validate(&bad_opt).is_err());
    }

    /// Epic 2123 depth anchoring (sc-24830) on the candle SDXL trainer: the tiny UNet + a random-init
    /// tiny 4-channel decoder + tiny DA2, through the real step.
    mod depth_anchoring {
        use super::*;
        use candle_gen::gen_core::train::{AuxLossSchedule, DepthModelSize};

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
            x0: Tensor,
            cond: Tensor,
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

        /// Seeded: candle's CPU backend ignores `Device::set_seed`, so `Tensor::randn` and the
        /// `VarMap` init draw from the process-global RNG. About 1 draw in 400 (macOS: 22 of 9,000)
        /// pushed the tiny random TAESDXL decoder's output outside `[0, 1]` at every pixel. Its
        /// final clamp then zeroed every adapter gradient, and the depth test failed
        /// intermittently in CI. Every tensor here now comes from one `StdRng`. Random-init base
        /// vars are redrawn in name order (the map is a `HashMap`) at candle-nn's own init scale:
        /// Kaiming-normal weights `√(2/fan_in)` and `±1/√fan_in` biases (std `1/√(3·fan_in)`).
        /// Constant-init vars (norm γ/β) are left as they are.
        fn fixture() -> Fixture {
            let dev = Device::Cpu;
            let mut rng = StdRng::seed_from_u64(0x5d71_2123);
            let vm = VarMap::new();
            let mut unet = tiny_unet(VarBuilder::from_varmap(&vm, DType::F32, &dev));
            {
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
                        let w = &data[&format!("{}weight", name.strip_suffix("bias").unwrap())];
                        (3.0 * fan_in(w.dims())).sqrt().recip()
                    };
                    v.set(&randn_seeded(&mut rng, std, v.dims())).unwrap();
                }
            }
            // Same target set as the dense-vs-checkpoint gate (the time embedding is a detached
            // per-step constant on the checkpointed path).
            let paths: Vec<String> = unet
                .lora_target_paths()
                .unwrap()
                .into_iter()
                .filter(|p| !p.starts_with("time_embedding.") && !p.starts_with("add_embedding."))
                .collect();
            let set = build_lora_targets(&mut unet, &paths, 4, 8.0, 7, &dev).unwrap();
            for v in &set.vars {
                v.set(&randn_seeded(&mut rng, 0.02, v.as_tensor().dims()))
                    .unwrap();
            }
            Fixture {
                unet,
                vars: set.vars,
                x0: randn_seeded(&mut rng, 1.0, &[1, 4, 8, 8]),
                cond: randn_seeded(&mut rng, 1.0, &[1, 7, 64]),
                noise: randn_seeded(&mut rng, 1.0, &[1, 4, 8, 8]),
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

        fn run(
            f: &Fixture,
            t: usize,
            ckpt: bool,
            aux: Option<&AuxStep<'_>>,
        ) -> (StepLosses, GradStore) {
            let scheduler = DDIMSchedulerConfig::default()
                .build(NUM_TRAIN_TIMESTEPS)
                .unwrap();
            super::super::compute_loss_grads(
                &f.unet,
                scheduler.as_ref(),
                &f.vars,
                &f.x0,
                &f.cond,
                t,
                &f.noise,
                false,
                None,
                DType::F32,
                ckpt,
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

        /// The ε recovery uses the trainer's own noising ᾱ: with ε = the true noise it returns the
        /// clean latent at low, mid and high t; the level ↔ timestep mapping round-trips. Mutation:
        /// return `1 − √ᾱ²` from `alpha_bar_at` ⇒ red.
        #[test]
        fn epsilon_recovery_uses_the_noising_alpha_bar() {
            let f = fixture();
            let scheduler = DDIMSchedulerConfig::default()
                .build(NUM_TRAIN_TIMESTEPS)
                .unwrap();
            for t in [10usize, 500, 990] {
                let noisy = scheduler.add_noise(&f.x0, f.noise.clone(), t).unwrap();
                let alpha_bar = alpha_bar_at(scheduler.as_ref(), t).unwrap();
                let rec = Parameterization::Epsilon { alpha_bar }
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
            assert_eq!(timestep_at(0.5), 500);
        }

        /// (a)/(b) on both backward paths: the diffusion step has no aux term; the aux-only step has
        /// no diffusion term, total == aux and a nonzero finite LoRA B gradient. Mutations: compute
        /// the diffusion term unconditionally ⇒ red; drop `aux` in the checkpointed segment ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_only_step_trains_the_adapter_through_depth_alone() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let s1 = d.sample(1, &sched).plan(0.5).unwrap().unwrap();
            assert!(s1.diffusion() && !s1.has_aux());
            for ckpt in [false, true] {
                let (l, _) = run(&f, 500, ckpt, Some(&s1));
                assert!(
                    l.diffusion.is_some() && l.aux.is_none(),
                    "ckpt={ckpt}: {l:?}"
                );
                assert_eq!(l.total, l.diffusion.unwrap());
            }
            let s2 = d.sample(2, &sched).plan(0.5).unwrap().unwrap();
            assert!(!s2.diffusion() && s2.has_aux());
            let t = timestep_at(s2.noise_level());
            assert!((599..=900).contains(&t), "remapped into the window: {t}");
            for ckpt in [false, true] {
                let (l, g) = run(&f, t, ckpt, Some(&s2));
                assert!(l.diffusion.is_none(), "ckpt={ckpt}: {l:?}");
                let aux = l.aux.expect("aux term");
                assert!(aux.is_finite() && aux > 0.0, "ckpt={ckpt}: {aux}");
                assert_eq!(l.total, aux);
                let mut nonzero_b = false;
                for (i, v) in f.vars.iter().enumerate() {
                    let gv: Vec<f32> = grad_bits(&g, v).into_iter().map(f32::from_bits).collect();
                    assert!(gv.iter().all(|x| x.is_finite()), "ckpt={ckpt} var {i}");
                    nonzero_b |= i % 2 == 1 && gv.iter().any(|x| *x != 0.0);
                }
                assert!(
                    nonzero_b,
                    "ckpt={ckpt}: no LoRA B gradient from the depth term"
                );
            }

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::aux_only_step_trains_the_adapter_through_depth_alone");
        }

        /// The loop trains an aux-only step at the plan's remapped timestep and keeps the sampled one
        /// on a diffusion step / without a path. Mutation: return the sampled `t` on an aux step ⇒
        /// red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_steps_train_at_the_planned_timestep() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let (t1, a1) = plan_timestep(&d.sample(1, &sched), 100).unwrap();
            assert_eq!(t1, 100);
            assert!(a1.unwrap().diffusion());
            let (t2, a2) = plan_timestep(&d.sample(2, &sched), 100).unwrap();
            assert!(!a2.unwrap().diffusion());
            assert!((599..=900).contains(&t2), "aux-only step at {t2}");
            assert_eq!(plan_timestep(&StepSample::plain(0, 0), 100).unwrap().0, 100);

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::aux_steps_train_at_the_planned_timestep");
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

        /// The aux term is the depth loss of THE trainer's x0 estimate, scaled by the ε gain
        /// `min(1, √ᾱ/√(1−ᾱ))` (sc-2124): recomputed independently from the model output with the
        /// trainer's parameterisation, the ungained depth loss times the gain matches the step's aux
        /// value, and the step's adapter gradients are the ungained term's gradients times the same
        /// gain. The aux-only step lands at a high-σ timestep (σ_ve > 1), so the gain is < 1.
        /// Mutations: swap the parameterisation in `step_loss` (e.g. `VPrediction`) ⇒ red; drop the
        /// gain (`aux_loss` instead of `aux_loss_gained`, or `aux_gain` → `1`) ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_term_is_the_gained_depth_loss_of_the_recovered_x0() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let _ = d.sample(1, &sched);
            let s2 = d.sample(2, &sched).plan(0.5).unwrap().unwrap();
            let t = timestep_at(s2.noise_level());
            let (l, g) = run(&f, t, false, Some(&s2));
            let scheduler = DDIMSchedulerConfig::default()
                .build(NUM_TRAIN_TIMESTEPS)
                .unwrap();
            let noisy = scheduler.add_noise(&f.x0, f.noise.clone(), t).unwrap();
            let eps = f.unet.forward(&noisy, t as f64, &f.cond).unwrap();
            let ab = alpha_bar_at(scheduler.as_ref(), t).unwrap() as f64;
            let x0 = ((&noisy - (eps * (1.0 - ab).sqrt()).unwrap()).unwrap() / ab.sqrt()).unwrap();
            let gain = (ab.sqrt() / (1.0 - ab).sqrt()).min(1.0);
            assert!(gain < 0.9, "t={t}: a high-σ step (σ_ve > 1), gain {gain}");
            let ungained = s2.aux_loss(&x0).unwrap().unwrap();
            let want = ungained.to_scalar::<f32>().unwrap() * gain as f32;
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
                * gain as f32;
            assert!(scale > 0.0, "no nonzero aux gradient to compare");
            let mut checked = 0;
            for (i, v) in f.vars.iter().enumerate() {
                let (a, b) = (floats(&g, v), floats(&g_ungained, v));
                assert_eq!(a.len(), b.len(), "var {i}");
                for (x, y) in a.iter().zip(&b) {
                    let want = y * gain as f32;
                    assert!((x - want).abs() <= 1e-3 * scale, "var {i}: {x} vs {want}");
                    checked += usize::from(want.abs() > 0.1 * scale);
                }
            }
            assert!(checked > 0, "no material aux gradient to compare");

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::aux_term_is_the_gained_depth_loss_of_the_recovered_x0");
        }

        /// (c) Depth off is bit-identical to the pre-epic-2123 dense step (reproduced verbatim).
        /// Mutation: perturb the `None` combine ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn depth_off_is_bit_identical_to_the_legacy_step() {
            let f = fixture();
            let (l, g) = run(&f, 500, false, None);
            assert_eq!((l.diffusion, l.aux), (Some(l.total), None));
            let scheduler = DDIMSchedulerConfig::default()
                .build(NUM_TRAIN_TIMESTEPS)
                .unwrap();
            let noisy = scheduler.add_noise(&f.x0, f.noise.clone(), 500).unwrap();
            let eps = f.unet.forward(&noisy, 500.0, &f.cond).unwrap();
            let loss = eps_loss(&eps, &f.noise, None, false).unwrap();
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
        /// base + aux, checkpointed or dense. Mutation: skip the guard ⇒ red.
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
            std::fs::write(
                udir.join("diffusion_pytorch_model.fp16.safetensors"),
                vec![0u8; 4096],
            )
            .unwrap();
            let base = 4096u64;
            assert!(aux_memory_preflight(tmp.path(), &TrainingConfig::default(), 4, 1).is_ok());
            for ckpt in [false, true] {
                cfg.gradient_checkpointing = ckpt;
                assert!(aux_memory_preflight(tmp.path(), &cfg, 4, base + small).is_ok());
                let e = aux_memory_preflight(tmp.path(), &cfg, 4, base + small - 1)
                    .unwrap_err()
                    .to_string();
                assert!(e.contains("perceptual"), "ckpt={ckpt}: {e}");
            }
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
        use candle_gen::gen_core::TrainerBlockResidency;
        use candle_nn::{VarBuilder, VarMap};
        use gen_core_train::block_residency::{
            ResolvedBlockResidency, MODEL_OPTION_OPTIMIZED_COMPOSITION,
        };

        fn tiny_sdxl_cfg() -> UNet2DConditionModelConfig {
            UNet2DConditionModelConfig {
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
            }
        }

        #[test]
        fn block_residency_planner_accounts_for_sdxl_1_block_plus_trunk() {
            let dev = Device::Cpu;
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let unet = UNet2DConditionModel::new(vb, 4, 4, false, tiny_sdxl_cfg()).unwrap();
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
            let ucfg = tiny_sdxl_cfg();
            let mut resident =
                UNet2DConditionModel::new(vb.clone(), 4, 4, false, ucfg.clone()).unwrap();
            let mut streamed = UNet2DConditionModel::new(vb, 4, 4, false, ucfg).unwrap();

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

            let scheduler = DDIMSchedulerConfig::default()
                .build(NUM_TRAIN_TIMESTEPS)
                .unwrap();
            let x0 = Tensor::randn(0f32, 0.5, (1, 4, 8, 8), &dev).unwrap();
            let noise = Tensor::randn(0f32, 0.5, (1, 4, 8, 8), &dev).unwrap();
            let cond = Tensor::randn(0f32, 0.5, (1, 4, 16), &dev).unwrap();

            let (loss_res, grads_res, diag_res) = compute_loss_grads_with_residency(
                &resident,
                scheduler.as_ref(),
                &set_res.vars,
                &x0,
                &cond,
                250,
                &noise,
                false,
                None,
                DType::F32,
                ResolvedBlockResidency::Resident,
                None,
            )
            .unwrap();
            assert_eq!(diag_res.block_stages, 0);

            let (loss_str, grads_str, diag_str) = compute_loss_grads_with_residency(
                &streamed,
                scheduler.as_ref(),
                &set_str.vars,
                &x0,
                &cond,
                250,
                &noise,
                false,
                None,
                DType::F32,
                ResolvedBlockResidency::Streamed1Block,
                None,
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
