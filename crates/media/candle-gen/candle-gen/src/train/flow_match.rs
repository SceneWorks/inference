//! The shared **flow-matching trainer** harness (sc-7787) — the common spine of the candle
//! rectified-flow LoRA/LoKr trainers (Z-Image, Lens, Wan, Krea), hoisted out of the four
//! near-identical `*/src/training.rs` clones.
//!
//! It comes in two tiers, both consumed off the same module:
//!
//!  * **Tier 1 — pure helpers** (this module's free functions + the recognized-knob tables): the
//!    flow-match math (`build_batch`/`velocity_loss`), the seeded `StdRng` samplers
//!    (`sample_unit_timestep`/`sample_noise`, `timestep_seed`/`noise_seed`), the snapshot/IO plumbing
//!    (`component_files`/`component_vb`/`save_adapter`/`create_output_dir`), the config plumbing
//!    (`parse_compute_dtype`/`normalize_cfg`/`is_mae`/`effective_weight_decay`/`resolve_target_suffixes`/
//!    `validate_flow_match_request`), and the optimizer step (`install_adapters`/`apply_update`). These
//!    were copy-pasted verbatim across all four trainers (~150 lines each); every adopter now calls the
//!    one copy. **All four flow-match trainers** consume Tier 1 (Wan included — its dual-expert loop
//!    stays bespoke but is built from these helpers).
//!
//!  * **Tier 2 — the single-model driver** ([`FlowMatchTrainer`] + [`run_flow_match_training`]): the
//!    cache → loop → save scaffolding (optimizer/schedule setup, gradient accumulation, periodic
//!    checkpoint save, cooperative cancel, the `steps_run == 0 ⇒ Canceled` guard, final flush + save).
//!    A trainer implements the small [`FlowMatchTrainer`] hook trait (cache the dataset, build the
//!    trainable DiT, run one micro-step) and the driver owns the loop. **Z-Image, Lens, and Krea**
//!    adopt the driver; each keeps its own `compute_loss_grads` (the parity-critical part — velocity
//!    sign, timestep convention, and the gradient-checkpoint split genuinely differ between them) as
//!    the [`FlowMatchTrainer::micro_step`] body.
//!
//! **Why Wan is driver-exempt.** The Wan A14B is a dual-expert MoE: it alternates a high-noise and a
//! low-noise expert, each with its own adapter set, optimizer, LR schedule, timestep band, and
//! accumulation buffer, and saves an expert-suffixed pair. That loop does not fit the single-model,
//! single-optimizer driver cleanly, so Wan keeps its bespoke loop and consumes only Tier 1 — exactly
//! the split sc-7787 sanctions ("hoist what's genuinely shared; don't force a 3-way abstraction").
//!
//! **Why `compute_loss_grads` stays per-crate.** A single shared loss/grad body would not be faithful:
//! Z-Image negates the DiT velocity, feeds timestep `1−σ`, and stitches grads through trainable
//! pre-main refiner/embedder adapters (`checkpointed_backward_with_input_grad`); Lens/Krea/Wan use the
//! raw velocity with timestep `t` / `σ` / `t·1000` respectively and a plain `checkpointed_backward`
//! over an adapter-free, detached pre-main. So each trainer supplies its own `compute_loss_grads` and
//! the driver only orchestrates around it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::VarBuilder;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

use crate::gen_core::train::{
    NetworkType, ResolutionBucket, TrainingConfig, TrainingOutput, TrainingProgress,
    TrainingRequest,
};
use crate::gen_core::{BucketSchedule, Image};
use crate::train::checkpoint::{
    checkpoint_filename, file_stem, find_latest_resume, load_resume, save_resume,
};
pub use crate::train::lora::TrainAdapterHostRef;
use crate::train::lora::{
    adapter_optimizer_step, build_adapt_lokr_targets_peft, build_adapt_lora_targets,
    build_lokr_targets, build_lora_targets, save_lokr, save_lora_peft, AdaptLoraHost, AdapterKind,
    LoraHost, LoraSet,
};
use crate::train::optim::{accumulate_grads, scale_grads, TrainOptimizer};
use crate::train::perceptual::{
    combine_step_loss, AltKey, AuxAlternation, PerceptualPath, StepPlan,
};
use crate::train::schedule::{lr_multiplier, schedule_updates};
use crate::{CandleError, Result};

/// Recognized `timestep_type` values — the noise-schedule samplers [`sample_unit_timestep`] branches
/// on (`linear`/`uniform`/`weighted`) plus the `sigmoid` default it falls back to. Validation rejects
/// anything else rather than silently sampling sigmoid (the MLX F-041 guard).
pub const TIMESTEP_TYPES: [&str; 4] = ["sigmoid", "linear", "uniform", "weighted"];
/// Recognized `timestep_bias` values — the high/low-noise tilts plus the neutral default.
pub const TIMESTEP_BIASES: [&str; 9] = [
    "balanced",
    "none",
    "neutral",
    "high",
    "high_noise",
    "favor_high_noise",
    "low",
    "low_noise",
    "favor_low_noise",
];
/// Recognized `loss_type` values — `mae`/`l1` select MAE, `mse`/`l2` the MSE default.
pub const LOSS_TYPES: [&str; 4] = ["mse", "l2", "mae", "l1"];

/// `"bf16"`/`"bfloat16"` → [`DType::BF16`]; anything else → [`DType::F32`] (the gen-core contract:
/// unrecognized = f32). The flow-match DiTs are bf16 models, but the adapter factors / loss / grads
/// stay f32 regardless (master weights).
pub fn parse_compute_dtype(s: &str) -> DType {
    let t = s.trim();
    if t.eq_ignore_ascii_case("bf16") || t.eq_ignore_ascii_case("bfloat16") {
        DType::BF16
    } else {
        DType::F32
    }
}

/// Normalize a free-form config string (trim, lowercase, `-`/space → `_`) so validation accepts
/// exactly the spellings [`sample_unit_timestep`] would.
pub fn normalize_cfg(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace([' ', '-'], "_")
}

/// `true` iff `loss_type` selects MAE (`mae`/`l1`), else MSE (the default). Normalized first so any
/// recognized spelling/casing resolves identically.
pub fn is_mae(cfg: &TrainingConfig) -> bool {
    matches!(normalize_cfg(&cfg.loss_type).as_str(), "mae" | "l1")
}

/// The effective weight decay: `0` for the `adam` choice (AdamW with `wd = 0` ≡ Adam, so one optimizer
/// covers both), else the config's value.
pub fn effective_weight_decay(cfg: &TrainingConfig) -> f32 {
    if cfg.optimizer.eq_ignore_ascii_case("adam") {
        0.0
    } else {
        cfg.weight_decay
    }
}

/// Construct [`TrainOptimizer`] from `cfg` honoring `cfg.optimizer_precision` (`Fp32` default;
/// explicit `Int8` selects 8-bit AdamW, `SW-7436`) and Prodigy's `d_coef` from
/// `model_options["optimizerDCoef"]` (`SW-7507`).
pub fn optimizer_from_config(cfg: &TrainingConfig, vars: Vec<Var>) -> Result<TrainOptimizer> {
    let precision = gen_core_train::optimizer_precision_from_config(cfg)
        .map_err(|e| CandleError::Msg(e.to_string()))?;
    let prodigy_d_coef = gen_core_train::prodigy_d_coef_from_config(cfg)
        .map_err(|e| CandleError::Msg(e.to_string()))?;
    TrainOptimizer::from_config_with_options(
        &cfg.optimizer,
        vars,
        cfg.learning_rate,
        effective_weight_decay(cfg),
        precision,
        prodigy_d_coef,
    )
}

/// Sample a **unit** flow-match timestep `t ∈ [1e-3, 1−1e-3]` — a faithful port of the MLX
/// `sample_training_timestep` / SceneWorks sampler: `sigmoid(randn)` by default, `uniform` for
/// `linear`/`uniform`, `(uniform + sigmoid(randn))/2` for `weighted`; bias `high` → `√t`, `low` → `t²`.
/// Deterministic in `seed` via the sc-3673 CPU `StdRng` discipline (NOT candle's device RNG).
/// Cross-framework numeric parity with MLX is a non-goal (different RNG algorithms); per-seed
/// determinism is what the worker relies on.
///
/// Each trainer adapts this unit value to its own convention: Z-Image consumes it as `σ` directly
/// (timestep `1−σ`), Krea as `σ` (timestep `σ`), Lens as `t` (cast to f64, fed directly), Wan affine-maps
/// it into the active expert's noise band.
pub fn sample_unit_timestep(timestep_type: &str, timestep_bias: &str, seed: u64) -> f32 {
    let mut rng = StdRng::seed_from_u64(seed);
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let t = match normalize_cfg(timestep_type).as_str() {
        "linear" | "uniform" => rng.random::<f32>(),
        "weighted" => {
            let base = rng.random::<f32>();
            let z: f32 = StandardNormal.sample(&mut rng);
            (base + sigmoid(z)) / 2.0
        }
        // "sigmoid" + any unrecognized value (validation rejects the latter up front).
        _ => {
            let z: f32 = StandardNormal.sample(&mut rng);
            sigmoid(z)
        }
    };
    let t = match normalize_cfg(timestep_bias).as_str() {
        "high" | "high_noise" | "favor_high_noise" => t.sqrt(),
        "low" | "low_noise" | "favor_low_noise" => t * t,
        _ => t,
    };
    t.clamp(1e-3, 1.0 - 1e-3)
}

/// Deterministic affine-uniform sample over `[lower, upper)`. Family wrappers can pass representable
/// inward bounds to implement a mathematically open interval without clamp-induced endpoint mass.
pub fn sample_uniform_range(seed: u64, lower: f32, upper: f32) -> f32 {
    debug_assert!(lower < upper);
    let mut rng = StdRng::seed_from_u64(seed);
    rng.random::<f32>().mul_add(upper - lower, lower)
}

/// Stable digest of every input that selects cached training data. Item order, captions, paths, file
/// contents, optional control inputs, ordered edit references, and resolution are length-delimited to
/// prevent ambiguity. The one backend-neutral implementation lives in
/// [`gen_core_train::resume::request_fingerprint`]
/// (sc-24163), shared with the MLX trainers; the digest is unchanged, so existing bundles resume.
pub fn request_fingerprint(req: &TrainingRequest) -> Result<String> {
    Ok(gen_core_train::resume::request_fingerprint(req)?)
}

/// The per-step timestep RNG seed: mixes the config `seed` with `step` via the golden-ratio constant —
/// the derivation every flow-match trainer uses so per-seed runs reproduce.
pub fn timestep_seed(seed: u64, step: u32) -> u64 {
    seed.wrapping_mul(0x9E37_79B9).wrapping_add(step as u64)
}

/// The per-step noise RNG seed (distinct from [`timestep_seed`] so the timestep and the prior draw
/// don't correlate) — the derivation every flow-match trainer uses.
pub fn noise_seed(seed: u64, step: u32) -> u64 {
    seed.wrapping_add(step as u64).wrapping_mul(2) + 1
}

/// `(x_t, target)` for one sample at flow-match `t`: `x_t = (1−t)·x0 + t·noise`, `target = noise − x0`
/// (the velocity the DiT output regresses toward). All in f32. The per-trainer velocity **sign** (raw vs
/// negated) and **timestep convention** (`t` vs `1−t` vs `t·1000`) are applied at the call site, not here.
pub fn build_batch(x0: &Tensor, noise: &Tensor, t: f64) -> Result<(Tensor, Tensor)> {
    let x_t = ((x0 * (1.0 - t))? + (noise * t)?)?;
    let target = (noise - x0)?;
    Ok((x_t, target))
}

/// Flow-match velocity loss in f32: `mean((v − target)²)` (MSE) or `mean|v − target|` (MAE). `v` (the
/// DiT velocity, in the compute dtype) is promoted to f32 so the loss/grads stay f32.
pub fn velocity_loss(v: &Tensor, target: &Tensor, mae: bool) -> candle_core::Result<Tensor> {
    let diff = (v.to_dtype(DType::F32)? - target)?;
    if mae {
        diff.abs()?.mean_all()
    } else {
        diff.sqr()?.mean_all()
    }
}

/// [`velocity_loss`] with optional **subject-mask loss weighting** (epic 2123, sc-24828): with
/// `weight = None` it IS [`velocity_loss`] (bit-identical); with a weight map `w` (broadcastable to
/// `v`, built at cache time by [`subject_mask_weight`]) the per-element loss is multiplied by `w`
/// **before** the mean — `mean(w ⊙ ℓ)`, the convention of
/// [`gen_core_train::subject_mask`] shared with the MLX
/// trainers — so an element with `w = 0` contributes zero loss and zero gradient. The same weighting
/// serves an ε-prediction loss (the "velocity" is then the predicted noise and `target` the noise).
pub fn weighted_velocity_loss(
    v: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    mae: bool,
) -> candle_core::Result<Tensor> {
    let Some(weight) = weight else {
        return velocity_loss(v, target, mae);
    };
    let diff = (v.to_dtype(DType::F32)? - target)?;
    let per = if mae { diff.abs()? } else { diff.sqr()? };
    per.broadcast_mul(weight)?.mean_all()
}

/// Turn a row-major `[grid_h, grid_w]` latent weight map (from
/// [`subject_mask_latent_weights`](gen_core_train::subject_mask::subject_mask_latent_weights))
/// into an f32 tensor on `device` broadcast to `latent_shape`, whose **last two axes** are the latent
/// `(H, W)` grid — the shape of the cached clean latent, so a trainer that packs its latent into
/// tokens packs this tensor with the very same function.
pub fn subject_mask_weight(
    weights: &[f32],
    grid_h: usize,
    grid_w: usize,
    latent_shape: &[usize],
    device: &Device,
) -> Result<Tensor> {
    let n = latent_shape.len();
    if n < 2
        || latent_shape[n - 2] != grid_h
        || latent_shape[n - 1] != grid_w
        || weights.len() != grid_h * grid_w
    {
        return Err(CandleError::Msg(format!(
            "subject mask weight map {grid_h}x{grid_w} ({} values) does not match latent shape \
             {latent_shape:?}",
            weights.len()
        )));
    }
    let mut lead = vec![1usize; n - 2];
    lead.extend([grid_h, grid_w]);
    let w = Tensor::from_vec(weights.to_vec(), lead, &Device::Cpu)?;
    Ok(w.broadcast_as(latent_shape)?
        .contiguous()?
        .to_device(device)?)
}

/// The cache-time entry point every candle trainer calls once per item (sc-24828): `None` when
/// subject-masked loss is off (no file is read), else the item's latent weight map — its mask
/// cropped with `crop_of(image_w, image_h)` (the trainer's own crop rule, e.g.
/// [`CropBox::center_square`](gen_core_train::subject_mask::CropBox::center_square)),
/// area-averaged onto the last two axes of `latent_shape` and broadcast to `latent_shape` on
/// `device` (see [`subject_mask_weight`]). Refusals (missing / mis-sized / empty mask) name the
/// image.
pub fn item_subject_mask_weight(
    label: &str,
    item: &crate::gen_core::TrainingItem,
    cfg: Option<&crate::gen_core::SubjectMaskLoss>,
    crop_of: impl FnOnce(u32, u32) -> gen_core_train::subject_mask::CropBox,
    latent_shape: &[usize],
    device: &Device,
) -> Result<Option<Tensor>> {
    let Some(cfg) = cfg else {
        return Ok(None);
    };
    let n = latent_shape.len();
    if n < 2 {
        return Err(CandleError::Msg(format!(
            "{label}: subject mask needs a latent with a spatial grid, got shape {latent_shape:?}"
        )));
    }
    let (grid_h, grid_w) = (latent_shape[n - 2], latent_shape[n - 1]);
    let weights = gen_core_train::subject_mask::subject_mask_latent_weights(
        label, item, cfg, crop_of, grid_w, grid_h,
    )?;
    subject_mask_weight(&weights, grid_h, grid_w, latent_shape, device).map(Some)
}

/// Per-bucket entry point (sc-24828 × sc-2127): the weight map of one cached latent from an item's
/// already-loaded [`PreparedSubjectMask`](gen_core_train::subject_mask::PreparedSubjectMask)
/// — load it once per item with
/// [`PreparedSubjectMask::load_if_enabled`](gen_core_train::subject_mask::PreparedSubjectMask::load_if_enabled),
/// then call this once per resolution bucket with that bucket's crop rule and clean-latent shape
/// (last two axes = the latent grid). `None` in, `None` out.
pub fn prepared_subject_mask_weight(
    label: &str,
    mask: Option<&gen_core_train::subject_mask::PreparedSubjectMask>,
    crop_of: impl FnOnce(u32, u32) -> gen_core_train::subject_mask::CropBox,
    latent_shape: &[usize],
    device: &Device,
) -> Result<Option<Tensor>> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    let n = latent_shape.len();
    if n < 2 {
        return Err(CandleError::Msg(format!(
            "{label}: subject mask needs a latent with a spatial grid, got shape {latent_shape:?}"
        )));
    }
    let (grid_h, grid_w) = (latent_shape[n - 2], latent_shape[n - 1]);
    let weights = mask.latent_weights(label, crop_of, grid_w, grid_h)?;
    subject_mask_weight(&weights, grid_h, grid_w, latent_shape, device).map(Some)
}

/// Deterministic `N(0, 1)` noise of the given shape, drawn from a seeded CPU `StdRng` then moved to
/// `device` (sc-3673 launch-portable discipline). The flow-match prior + the regression target.
pub fn sample_noise(shape: &[usize], seed: u64, device: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut rng = StdRng::seed_from_u64(seed);
    let data = crate::seeded_normal_vec(&mut rng, n);
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?.to_device(device)?)
}

/// Reject a [`TrainingRequest`] before any expensive load: empty dataset, zero rank/steps, unsupported
/// optimizer, and — rather than silently falling back to a default sampler/loss — an unrecognized
/// `timestep_type`/`timestep_bias`/`loss_type` (the MLX F-041 guard). `label` prefixes every message
/// (e.g. `"z_image trainer"`) so the per-crate error text is unchanged.
pub fn validate_flow_match_request(req: &TrainingRequest, label: &str) -> Result<()> {
    let cfg = &req.config;
    if req.items.is_empty() {
        return Err(CandleError::Msg(format!("{label}: dataset is empty")));
    }
    if cfg.rank == 0 {
        return Err(CandleError::Msg(format!("{label}: rank must be > 0")));
    }
    if cfg.steps == 0 {
        return Err(CandleError::Msg(format!("{label}: steps must be > 0")));
    }
    if !TrainOptimizer::is_supported(&cfg.optimizer) {
        return Err(CandleError::Msg(format!(
            "{label}: optimizer '{}' is not available (supported: adamw, adam, rose, prodigy)",
            cfg.optimizer
        )));
    }
    if !TIMESTEP_TYPES.contains(&normalize_cfg(&cfg.timestep_type).as_str()) {
        return Err(CandleError::Msg(format!(
            "{label}: timestep_type '{}' is not recognized (supported: {})",
            cfg.timestep_type,
            TIMESTEP_TYPES.join(", ")
        )));
    }
    if !TIMESTEP_BIASES.contains(&normalize_cfg(&cfg.timestep_bias).as_str()) {
        return Err(CandleError::Msg(format!(
            "{label}: timestep_bias '{}' is not recognized (supported: {})",
            cfg.timestep_bias,
            TIMESTEP_BIASES.join(", ")
        )));
    }
    if !LOSS_TYPES.contains(&normalize_cfg(&cfg.loss_type).as_str()) {
        return Err(CandleError::Msg(format!(
            "{label}: loss_type '{}' is not recognized (supported: {})",
            cfg.loss_type,
            LOSS_TYPES.join(", ")
        )));
    }
    Ok(())
}

/// Resolve the sorted `.safetensors` files in the snapshot component subdir `sub`. `label` prefixes the
/// error text (e.g. `"lens trainer"`). Thin wrapper over the shared [`crate::loader`] (sc-8999 /
/// F-019) that keeps the "missing component dir" check naming the snapshot root.
pub fn component_files(root: &Path, sub: &str, label: &str) -> Result<Vec<PathBuf>> {
    let dir = root.join(sub);
    if !dir.is_dir() {
        return Err(CandleError::Msg(format!(
            "{label}: snapshot missing the {sub}/ component directory (at {})",
            root.display()
        )));
    }
    crate::loader::sorted_safetensors(&dir, label)
}

/// Build a [`VarBuilder`] over the snapshot component subdir `sub` at `dtype`. `label` prefixes the
/// error text. Delegates to the shared [`crate::loader::component_vb`] (the audited unsafe-mmap
/// seam, sc-8999); the `(device, dtype)` arg order is kept for this trainer's existing
/// callers.
pub fn component_vb(
    root: &Path,
    sub: &str,
    device: &Device,
    dtype: DType,
    label: &str,
) -> Result<VarBuilder<'static>> {
    crate::loader::component_vb(root, sub, dtype, device, label)
}

/// Write the adapter as a `.safetensors`: LoRA with the DiT's **bare** dotted keys (empty prefix — the
/// SDXL `base_model.model.unet.` prefix is SDXL-specific), LoKr with bare keys + metadata. `extra_meta`
/// is merged into the header (e.g. Krea's `baseModel`/`family` provenance; the empty map for the others).
pub fn save_adapter(
    set: &LoraSet,
    extra_meta: &HashMap<String, String>,
    path: &Path,
) -> Result<()> {
    match set.kind {
        AdapterKind::Lora => save_lora_peft(set, "", extra_meta, path),
        AdapterKind::Lokr => save_lokr(set, extra_meta, path),
    }
}

/// Create the output directory, mapping the `io::Error` into the crate error.
pub fn create_output_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)
        .map_err(|e| CandleError::Msg(format!("create output dir {}: {e}", dir.display())))
}

/// The config's target-module suffixes, falling back to `default` (the family's attention surface) when
/// the request leaves `lora_target_modules` empty.
pub fn resolve_target_suffixes(cfg: &TrainingConfig, default: &[&str]) -> Vec<String> {
    if cfg.lora_target_modules.is_empty() {
        default.iter().map(|s| s.to_string()).collect()
    } else {
        cfg.lora_target_modules.clone()
    }
}

/// Install LoRA/LoKr adapters on `host` for the resolved `suffixes` (dispatching on
/// `cfg.network_type`). `seed` is taken explicitly (not from `cfg.seed`) so the Wan trainer can offset
/// it per expert; the single-model driver passes `cfg.seed`.
pub fn install_adapters(
    host: &mut dyn LoraHost,
    cfg: &TrainingConfig,
    suffixes: &[String],
    seed: u64,
    device: &Device,
) -> Result<LoraSet> {
    match cfg.network_type {
        NetworkType::Lora => build_lora_targets(host, suffixes, cfg.rank, cfg.alpha, seed, device),
        NetworkType::Lokr => build_lokr_targets(
            host,
            suffixes,
            cfg.rank,
            cfg.alpha,
            cfg.decompose_factor,
            seed,
            device,
        ),
    }
}

/// Install LoRA/LoKr adapters on an [`AdaptLoraHost`] using the PEFT LoKr factor surface
/// ([`build_adapt_lokr_targets_peft`]) so migrated trainers preserve exact factor names, shapes,
/// and RNG draws relative to [`install_adapters`].
pub fn install_adapt_adapters(
    host: &mut dyn AdaptLoraHost,
    cfg: &TrainingConfig,
    suffixes: &[String],
    seed: u64,
    device: &Device,
) -> Result<LoraSet> {
    match cfg.network_type {
        NetworkType::Lora => {
            build_adapt_lora_targets(host, suffixes, cfg.rank, cfg.alpha, seed, device)
        }
        NetworkType::Lokr => build_adapt_lokr_targets_peft(
            host,
            suffixes,
            cfg.rank,
            cfg.alpha,
            cfg.decompose_factor,
            seed,
            device,
        ),
    }
}

/// Install LoRA/LoKr adapters on either a [`LoraHost`] or an [`AdaptLoraHost`].
pub fn install_adapters_for_host(
    host: TrainAdapterHostRef<'_>,
    cfg: &TrainingConfig,
    suffixes: &[String],
    seed: u64,
    device: &Device,
) -> Result<LoraSet> {
    match host {
        TrainAdapterHostRef::Lora(h) => install_adapters(h, cfg, suffixes, seed, device),
        TrainAdapterHostRef::Adapt(h) => install_adapt_adapters(h, cfg, suffixes, seed, device),
    }
}

/// Fire one optimizer update: LR-schedule, average the accumulated grads by `1/micro_count`, then the
/// shared [`adapter_optimizer_step`] — grad-norm clip, epic 2123 gradient noise, step, weight noise
/// (sc-24827), seeded by `noise_seed` (the job seed; Wan passes its per-expert seed). `micro_count` is the ACTUAL number of micro-grads accumulated into this window — for a
/// full window that equals `gradient_accumulation`, but for the final partial flush (when
/// `steps % accum != 0`, or a mid-window cancel) it is the sub-`accum` remainder, so the tail update is
/// a true mean of the `k` grads it holds rather than a `k/accum`-scaled underweighted step (F-034,
/// sc-9018). Panics if called with no pending accumulation, or with `micro_count == 0` (the caller fires
/// it only on an accumulation boundary or the final flush, both with ≥1 pending micro).
#[allow(clippy::too_many_arguments)]
pub fn apply_update(
    opt: &mut TrainOptimizer,
    accumulated: &mut Option<GradStore>,
    set: &LoraSet,
    micro_count: u32,
    cfg: &TrainingConfig,
    update_idx: u32,
    total_updates: u32,
    warmup_updates: u32,
    noise_seed: u64,
) -> Result<()> {
    assert!(
        micro_count > 0,
        "apply_update called with micro_count == 0 (no grads to average)"
    );
    let mult = lr_multiplier(cfg.lr_scheduler, update_idx, total_updates, warmup_updates);
    opt.set_lr_scaled(mult);
    let mut avg = accumulated
        .take()
        .expect("apply_update called with a pending accumulation");
    scale_grads(&mut avg, &set.vars, 1.0 / micro_count as f64)?;
    super::profile::cohort_before_update(&avg, &set.vars)?;
    adapter_optimizer_step(opt, &mut avg, set, cfg, update_idx, noise_seed)?;
    super::profile::cohort_after_update();
    Ok(())
}

/// The preview-sample plan a [`FlowMatchTrainer::cache`] builds while the text encoder (and any VAE
/// decoder) are still resident (sc-8650 — the candle twin of the MLX sc-5637 preview samples). It holds
/// the prompt strings rendered at each [`TrainingConfig::sample_every`] cadence plus the family-defined
/// [`state`](Self::state) carrying everything [`FlowMatchTrainer::render_sample`] needs (the per-prompt
/// pre-encoded conditioning, a resident VAE **decoder**, the inference σ-schedule). `state` is `None`
/// when sampling is disabled (`sample_every == 0` / empty `sample_prompts`) or pre-encoding was skipped,
/// in which case the driver renders nothing.
pub struct SamplePlan<S> {
    /// The 1:1 prompts rendered each cadence (drives `index`/`total` on [`TrainingProgress::Sample`]).
    pub prompts: Vec<String>,
    /// Family state for rendering, or `None` to disable sampling for this run.
    pub state: Option<S>,
}

impl<S> SamplePlan<S> {
    /// A disabled plan — the driver renders no previews.
    pub fn disabled() -> Self {
        Self {
            prompts: Vec::new(),
            state: None,
        }
    }
}

impl<S> Default for SamplePlan<S> {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Per-preview render seed: mix the run seed with the micro-step and the prompt index so each preview is
/// deterministic yet distinct (mirrors the MLX sc-5637 mix). Distinct from the train-step
/// timestep/noise seeds so a preview never reuses a training noise draw.
pub fn sample_seed(base: u64, step: u32, index: usize) -> u64 {
    base.wrapping_add(step as u64)
        .wrapping_mul(0xA24B_AED4_4AC9_5F2D)
        .wrapping_add(index as u64)
}

// ---------------------------------------------------------------------------------------------
// Epic 2123 E8 — the step-level glue between a trainer loop and its `PerceptualPath`. Used by the
// driver below AND by the trainers with their own loop (SDXL, Kolors, SD3, Qwen-Image 2.1), so
// every Candle trainer drives the shared path the same way.
// ---------------------------------------------------------------------------------------------

/// A trainer's perceptual path plus its alternation, ready for the loop: every cache entry's
/// reference is built. The alternation is a pure function of the step, so a resumed run needs no
/// replay.
pub struct AuxDriver {
    path: PerceptualPath,
    alternation: AuxAlternation,
}

impl AuxDriver {
    /// Build each of the `n_entries` item-major cache entries' references from `clean(entry)` (the
    /// entry's clean latent in the path's NCHW model-space layout, once per entry, before the loop)
    /// and alternate over the `schedule`'s epochs with `accum` micro-steps per update. A tripped
    /// `cancel` stops the reference build between entries with `Canceled`.
    pub fn prepare(
        mut path: PerceptualPath,
        n_entries: usize,
        mut clean: impl FnMut(usize) -> Result<Tensor>,
        schedule: &BucketSchedule,
        accum: u32,
        cancel: &crate::gen_core::runtime::CancelFlag,
    ) -> Result<Self> {
        for entry in 0..n_entries {
            // A cancel during the (per-entry decode + frozen-model) reference build stops here,
            // before any DiT work.
            if cancel.is_cancelled() {
                return Err(crate::CandleError::Canceled);
            }
            path.ensure_reference(entry, &clean(entry)?)?;
        }
        Ok(Self {
            path,
            alternation: AuxAlternation::new(schedule.epoch_len(), accum),
        })
    }

    /// The shared path.
    pub fn path(&self) -> &PerceptualPath {
        &self.path
    }

    /// Micro-step `step`'s (1-based) [`StepSample`].
    pub fn sample(&mut self, step: u32, schedule: &BucketSchedule) -> StepSample<'_> {
        let k = (step - 1) as usize;
        let (item, _) = schedule.sample(k);
        let key = self.alternation.key(step);
        StepSample {
            item,
            entry: schedule.cache_index(k),
            perceptual: Some((&self.path, key)),
        }
    }
}

/// Micro-step `step`'s sample: its [`AuxDriver::sample`] when the trainer has a perceptual path,
/// else the plain (item, entry) of the bucket schedule.
pub fn step_sample<'a>(
    aux: Option<&'a mut AuxDriver>,
    step: u32,
    schedule: &BucketSchedule,
) -> StepSample<'a> {
    match aux {
        Some(a) => a.sample(step, schedule),
        None => {
            let k = (step - 1) as usize;
            StepSample::plain(schedule.sample(k).0, schedule.cache_index(k))
        }
    }
}

/// What one micro-step trains on: the real dataset item (alternation key), the item-major cache
/// entry (reference key), and — perceptual losses on — the shared path with the step's
/// alternation key.
#[derive(Clone, Copy)]
pub struct StepSample<'a> {
    /// The real dataset item index (`schedule.sample(k).0`).
    pub item: usize,
    /// The cache entry (`schedule.cache_index(k)`).
    pub entry: usize,
    perceptual: Option<(&'a PerceptualPath, AltKey)>,
}

impl<'a> StepSample<'a> {
    /// A sample with no perceptual path: every step is the plain diffusion step.
    pub fn plain(item: usize, entry: usize) -> Self {
        Self {
            item,
            entry,
            perceptual: None,
        }
    }

    /// Plan the step at the sampled noise level `raw_t` (the trainer's `σ`/`t ∈ [0, 1]`, `1` =
    /// pure noise). `None` without a perceptual path — the trainer then runs its legacy step.
    pub fn plan(&self, raw_t: f32) -> Result<Option<AuxStep<'a>>> {
        let Some((path, key)) = self.perceptual else {
            return Ok(None);
        };
        Ok(Some(AuxStep {
            path,
            plan: path.plan(key, self.entry, raw_t)?,
            entry: self.entry,
        }))
    }
}

/// One planned perceptual step: the [`StepPlan`] and the path to evaluate its aux term on.
pub struct AuxStep<'a> {
    path: &'a PerceptualPath,
    /// The step's plan (aux-only steps carry the remapped noise level).
    pub plan: StepPlan,
    entry: usize,
}

impl AuxStep<'_> {
    /// Whether the diffusion term contributes (`false` ⇒ aux-only step: do not compute it).
    pub fn diffusion(&self) -> bool {
        self.plan.diffusion
    }

    /// Whether any aux loss contributes.
    pub fn has_aux(&self) -> bool {
        !self.plan.aux.is_empty()
    }

    /// The noise level the step trains at, in the same `[0, 1]` convention as `raw_t`.
    pub fn noise_level(&self) -> f32 {
        self.plan.noise_level
    }

    /// The weighted aux term on the live x0 latent (NCHW, model space, f32), differentiable in
    /// `x0`; `None` when the plan has no aux loss.
    pub fn aux_loss(&self, x0: &Tensor) -> Result<Option<Tensor>> {
        Ok(self
            .path
            .aux_loss(&self.plan, self.entry, x0)?
            .map(|t| t.weighted))
    }

    /// [`aux_loss`](Self::aux_loss) scaled by the parameterisation's aux `gain`
    /// ([`Parameterization::aux_gain`](super::perceptual::Parameterization::aux_gain), sc-2124). A
    /// gain of exactly `1` returns the ungained term untouched.
    pub fn aux_loss_gained(&self, x0: &Tensor, gain: f32) -> Result<Option<Tensor>> {
        let term = self.aux_loss(x0)?;
        if gain == 1.0 {
            return Ok(term);
        }
        Ok(term.map(|t| t * f64::from(gain)).transpose()?)
    }
}

/// `(diffusion term contributes, aux term contributes)` for an optional planned step — `(true,
/// false)` without one (the legacy step).
pub fn step_terms(aux: Option<&AuxStep<'_>>) -> (bool, bool) {
    aux.map_or((true, false), |a| (a.diffusion(), a.has_aux()))
}

/// One step's loss breakdown (epic 2123 E8): the differentiated total, the diffusion term (`None`
/// on an aux-only step — it was not computed) and the weighted aux term (`None` when none
/// contributed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepLosses {
    pub total: f32,
    pub diffusion: Option<f32>,
    pub aux: Option<f32>,
}

/// Sum a step's terms ([`combine_step_loss`]) into the differentiated loss + its [`StepLosses`].
pub fn combine_terms(
    diffusion: Option<Tensor>,
    aux: Option<Tensor>,
) -> Result<(Tensor, StepLosses)> {
    let scalar = |t: &Tensor| -> Result<f32> { Ok(t.to_dtype(DType::F32)?.to_scalar::<f32>()?) };
    let d = diffusion.as_ref().map(scalar).transpose()?;
    let a = aux.as_ref().map(scalar).transpose()?;
    let total = combine_step_loss(diffusion, aux)?;
    let losses = StepLosses {
        total: scalar(&total)?,
        diffusion: d,
        aux: a,
    };
    Ok((total, losses))
}

/// The engine-wide safe fraction of a device's effective free memory a training run may plan for
/// (15 % headroom) — the `0.85` the candle decode tilers and the Qwen-Image 2.1 preflight use.
pub const TRAIN_SAFE_FRAC: f64 = 0.85;

/// This device's training memory budget in bytes: a CUDA device's effective free memory ×
/// [`TRAIN_SAFE_FRAC`]; `u64::MAX` (nothing to compare against) on CPU/Metal. Free memory
/// probe failure on CUDA yields zero: unknown headroom cannot admit new allocations.
pub fn device_training_budget_bytes(device: &Device, label: &str) -> u64 {
    if !device.is_cuda() {
        return u64::MAX;
    }
    match crate::gpu::rendered_effective_free_gib() {
        Some(free) => (free * TRAIN_SAFE_FRAC * 1024.0 * 1024.0 * 1024.0) as u64,
        None => {
            eprintln!(
                "{label}: could not read the device's free memory; the auxiliary-model memory \
                 preflight cannot admit additional allocations"
            );
            0
        }
    }
}

/// Admit upcoming allocations against CURRENT free memory after loading. Resident weights,
/// auxiliary models and existing cache entries are already excluded by the probe. A replacement
/// must include its entire new allocation, even when an old cache entry will later be dropped;
/// `workspace_bytes` covers extra temporary buffers overlapping those new allocations.
pub fn check_preparation_memory(
    label: &str,
    allocation_bytes: u64,
    workspace_bytes: u64,
    budget_bytes: u64,
) -> Result<()> {
    let need = allocation_bytes.saturating_add(workspace_bytes);
    if need <= budget_bytes {
        return Ok(());
    }
    Err(CandleError::Msg(format!(
        "{label}: preparation needs {allocation_bytes} additional bytes + {workspace_bytes} temporary bytes, exceeding current free training budget {budget_bytes} bytes"
    )))
}

/// On-disk bytes of a snapshot component's `.safetensors` (the trained model's resident weights —
/// the lower bound the training-time auxiliary models stack on when a trainer has no fitted
/// activation model).
pub fn component_bytes(root: &Path, sub: &str, label: &str) -> Result<u64> {
    component_files(root, sub, label)?
        .iter()
        .map(|f| {
            std::fs::metadata(f)
                .map(|m| m.len())
                .map_err(|e| CandleError::Msg(format!("{label}: stat {}: {e}", f.display())))
        })
        .sum()
}

/// Epic 2123 E7: refuse a run whose base estimate plus its training-time auxiliary models
/// (`aux_bytes`, e.g. `candle_gen_perceptual::perceptual_footprint`) exceeds `budget_bytes`, with
/// a catchable error naming both. A trainer calls this on every path (checkpointed or dense) when
/// `aux_bytes > 0`.
pub fn check_aux_memory(
    label: &str,
    base_bytes: u64,
    aux_bytes: u64,
    budget_bytes: u64,
) -> Result<()> {
    let need = base_bytes.saturating_add(aux_bytes);
    if need <= budget_bytes {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
    Err(CandleError::Msg(format!(
        "{label}: this run needs ~{:.1} GiB (trained model ~{:.1} GiB + perceptual auxiliary \
         models ~{:.1} GiB), which exceeds this device's ~{:.1} GiB training budget. Refusing \
         before training: lower the resolution, use the Small depth model, or turn off the \
         perceptual losses.",
        gib(need),
        gib(base_bytes),
        gib(aux_bytes),
        gib(budget_bytes)
    )))
}

/// The per-model hooks the single-model [`run_flow_match_training`] driver calls. A flow-match trainer
/// with one DiT, one optimizer, and one adapter set (Z-Image, Lens, Krea) implements this; the driver
/// owns the cache → loop → save scaffolding around it. (Wan's dual-expert loop does not use this — it
/// consumes only the Tier-1 helpers.)
pub trait FlowMatchTrainer {
    /// The trainable DiT — exposes its adaptable projections via [`adapter_host_mut`](Self::adapter_host_mut).
    type Dit;
    /// One dataset sample's cached latent + conditioning (e.g. `(x0, caption_embed)`).
    type Cached;
    /// Run-derived state shared across steps (e.g. Lens's latent grid `(h, w)`; `()` when unused).
    type Aux;
    /// Family-defined preview-sample state (resident VAE decoder + per-prompt pre-encoded conditioning +
    /// inference σ-schedule). `()` opts the family out of preview rendering (with the default
    /// [`render_sample`](Self::render_sample)). See [`SamplePlan`].
    type SampleState;

    /// Error-message prefix + the `no usable dataset items` label (e.g. `"z_image trainer"`).
    const LABEL: &'static str;

    /// Expose `dit` as either a [`LoraHost`] or an [`AdaptLoraHost`] for adapter install and preview freeze/thaw.
    fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_>;

    /// The compute device the trainer loads onto.
    fn device(&self) -> &Device;

    /// The family's default LoRA target suffixes (used when the request leaves the target list empty).
    fn default_targets(&self) -> &'static [&'static str];

    /// Cheap, pre-cache validation for family-specific resource guards. Called before any encoder or
    /// VAE is loaded so an unsafe dense-backward request fails catchably rather than OOM-killing the
    /// process after minutes of caching.
    fn preflight(&self, _req: &TrainingRequest) -> Result<()> {
        Ok(())
    }

    /// Epic 2123 E8: the trainer's auxiliary perceptual path (via `candle_gen_perceptual::
    /// build_perceptual_path`), built after [`preflight`](Self::preflight) and BEFORE caching so a
    /// missing checkpoint fails fast. `None` (the default, and whenever no aux loss is enabled)
    /// leaves every step the plain diffusion step.
    fn perceptual_path(
        &self,
        _req: &TrainingRequest,
        _device: &Device,
    ) -> Result<Option<PerceptualPath>> {
        Ok(None)
    }

    /// A cache entry's clean latent in the perceptual path's NCHW model-space layout (unpacked /
    /// un-patchified). Called once per entry, only when [`perceptual_path`](Self::perceptual_path)
    /// returned a path.
    fn reference_latent(&self, _cached: &Self::Cached, _aux: &Self::Aux) -> Result<Tensor> {
        Err(CandleError::Msg(format!(
            "{}: reference_latent not implemented",
            Self::LABEL
        )))
    }

    /// Cache the dataset: encode each item's latent + conditioning (reporting
    /// [`TrainingProgress::Caching`]) and return the per-sample cache plus any run-derived `Aux` and a
    /// [`SamplePlan`]. Honors `req.cancel` (a cancel mid-cache yields a short/empty cache; the driver maps
    /// an empty cache to `Canceled`). The heavy encoders are loaded and dropped inside this call.
    ///
    /// **Preview samples (sc-8650).** When `req.config.sample_every > 0` and `sample_prompts` is
    /// non-empty, pre-encode each sample prompt's conditioning here — while the text encoder is still
    /// resident, before it is dropped — and load a resident VAE **decoder** (the cache pass loads only
    /// the encoder), stashing both in the returned [`SamplePlan::state`] for
    /// [`render_sample`](Self::render_sample). Return [`SamplePlan::disabled`] when sampling is off.
    #[allow(clippy::type_complexity)] // the cache + aux + sample-plan tuple is the hook's natural return
    fn cache(
        &self,
        req: &TrainingRequest,
        device: &Device,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<(Vec<Self::Cached>, Self::Aux, SamplePlan<Self::SampleState>)>;

    /// Build the trainable DiT (no adapters installed — the driver installs them onto the returned
    /// host).
    fn build_dit(&self, req: &TrainingRequest, device: &Device) -> Result<Self::Dit>;

    /// Prepare run-owned invariant state after adapter installation and resume restoration.
    /// Implementations may replace raw cache entries to release their source buffers. Never
    /// detach a dependency owned by the optimizer; changing a target, weight, caption, mask,
    /// layout, dtype or device must invalidate the corresponding preparation.
    fn prepare_training(
        &self,
        _dit: &mut Self::Dit,
        _cache: &mut [Self::Cached],
        _aux: &mut Self::Aux,
        _req: &TrainingRequest,
        _device: &Device,
    ) -> Result<()> {
        Ok(())
    }

    /// One micro-step's forward+backward: build the noised latent for `cached` at the sampled timestep,
    /// predict + regress the velocity through `dit` (the per-model sign / timestep / checkpoint
    /// convention lives here), and return `(loss, grads)` keyed by `vars`. `sample` is the step's
    /// (item, entry) and — perceptual losses on — its [`StepSample::plan`]; a trainer without a
    /// perceptual path gets [`StepSample::plain`] (its `plan` is `None`).
    #[allow(clippy::too_many_arguments)]
    fn micro_step(
        &self,
        dit: &Self::Dit,
        vars: &[Var],
        cached: &Self::Cached,
        aux: &Self::Aux,
        cfg: &TrainingConfig,
        step: u32,
        sample: StepSample<'_>,
        device: &Device,
    ) -> Result<(f32, GradStore)>;

    /// Render preview prompt `index` of the [`SamplePlan`] into an RGB [`Image`] using the **in-progress
    /// adapter** (sc-8650). The adapters are already installed on `dit` as eager `Var`s, so a plain
    /// `dit.forward` runs the partially-trained LoRA — the trainer runs its own family inference denoise
    /// (the family velocity-sign / timestep convention, reusing [`run_flow_sampler`](crate::run_flow_sampler))
    /// over `state`'s pre-encoded conditioning for `index`, then VAE-decodes to RGB8. `seed` is the
    /// per-preview [`sample_seed`].
    ///
    /// The driver calls this only when [`cache`](Self::cache) returned a `state` and
    /// `cfg.sample_every > 0`. **Best-effort:** an `Err` is logged and skipped, never aborting the run —
    /// so a flaky preview never fails a training job. The default implementation errors (a family that
    /// returns no [`SamplePlan::state`] never reaches it).
    #[allow(unused_variables)]
    fn render_sample(
        &self,
        dit: &Self::Dit,
        state: &Self::SampleState,
        index: usize,
        cfg: &TrainingConfig,
        seed: u64,
    ) -> Result<Image> {
        Err(CandleError::Msg(format!(
            "{}: render_sample not implemented",
            Self::LABEL
        )))
    }

    /// Persist the adapter set to `path`. Defaults to the bare-key [`save_adapter`] with no extra
    /// metadata; override to inject provenance (e.g. Krea's `baseModel`/`family`).
    fn save(&self, set: &LoraSet, path: &Path) -> Result<()> {
        save_adapter(set, &HashMap::new(), path)
    }
}

fn validate_resume_step(label: &str, restored: u32, requested: u32) -> Result<()> {
    if restored > requested {
        return Err(CandleError::Msg(format!(
            "{label}: resume snapshot step {restored} exceeds requested total steps {requested}"
        )));
    }
    Ok(())
}

/// The sample schedule over an **item-major** cache of `cache_len` entries
/// (`cache[item * buckets.len() + bucket]`, buckets in
/// [`TrainingConfig::training_buckets`] order) — sc-2127. The cache must hold a whole number of
/// items; anything else is a typed error prefixed with `label`. For one bucket (the buckets-off
/// default, and every trainer that does not declare
/// [`resolution_buckets`](crate::gen_core::train::TrainingTechniques::resolution_buckets)) the
/// schedule's `cache_index(k)` is exactly the pre-bucket round-robin `k % cache_len`.
///
/// [`run_flow_match_training`] walks its cache through this; trainers with their own loop call it
/// with their cache length and `cfg.training_buckets()`.
pub fn item_major_schedule(
    label: &str,
    cache_len: usize,
    buckets: &[ResolutionBucket],
    seed: u64,
) -> Result<BucketSchedule> {
    let n_buckets = buckets.len().max(1);
    if !cache_len.is_multiple_of(n_buckets) {
        return Err(CandleError::Msg(format!(
            "{label}: cache holds {cache_len} entries, not a whole number of items over \
             {n_buckets} resolution buckets"
        )));
    }
    Ok(BucketSchedule::new(cache_len / n_buckets, buckets, seed))
}

/// Drive a single-model flow-match trainer end to end: cache → install adapters → train loop → save.
///
/// Owns the loop scaffolding every single-model trainer shared verbatim — optimizer + LR-schedule
/// setup, per-step gradient accumulation with the `1/accum` average applied on each accumulation
/// boundary (plus a final flush of any sub-`accum` remainder), periodic checkpoint save
/// (`save_every`), cooperative cancellation, the `steps_run == 0 ⇒ Canceled` guard (so a cancel before
/// any step ships no identity adapter, F-040), and the final adapter save. The per-model specifics —
/// caching, DiT construction, the loss/grad body, and adapter provenance — are the [`FlowMatchTrainer`]
/// hooks.
pub fn run_flow_match_training<T: FlowMatchTrainer>(
    model: &T,
    req: &TrainingRequest,
    on_progress: &mut dyn FnMut(TrainingProgress),
    warnings: &mut Vec<crate::gen_core::GenerationWarning>,
) -> Result<TrainingOutput> {
    // User callbacks may run unrelated generation synchronously. Never lend
    // them this training job's arithmetic/preparation selection.
    let mut progress = |event| super::policy::without_production_profile(|| on_progress(event));
    let on_progress: &mut dyn FnMut(TrainingProgress) = &mut progress;
    let cfg = &req.config;
    if cfg.steps == 0 {
        return Err(CandleError::Msg(format!("{}: steps must be > 0", T::LABEL)));
    }
    let device = model.device();
    let bounded_profile = super::profile::active();
    let recovery_profile = super::profile::recovery_active();
    let paired_profile = super::profile::paired_active();
    let profile_update_limit = if recovery_profile {
        6
    } else if paired_profile {
        12
    } else {
        18
    };
    if bounded_profile
        && (T::LABEL != "krea trainer"
            || cfg.steps != profile_update_limit
            || cfg.gradient_accumulation != 1
            || cfg.resume
            || cfg.gradient_checkpointing
            || cfg.rank != 16
            || cfg.resolution != 1024
            || !device.is_cuda()
            || cfg.sample_every < cfg.steps
            || cfg.save_every != 0)
    {
        return Err(CandleError::Msg("bounded Krea profile requires its exact source-owned update limit (18 default, 6 recovery or 12 paired), CUDA,rank16,1024px,accum1,checkpoint OFF,no resume/intermediate save,and existing preview cadence beyond the bounded run".into()));
    }
    if (recovery_profile || paired_profile)
        && (cfg.alpha != 16.
            || cfg.seed != 7
            || cfg.train_dtype != "bf16"
            || cfg.sample_every != 500
            || cfg.network_type != NetworkType::Lora
            || (paired_profile
                && (cfg.learning_rate != 0.001_f32
                    || cfg.batch_size != 1
                    || cfg.optimizer != "adamw"
                    || cfg.weight_decay != 0.
                    || cfg.lr_warmup_steps != 0
                    || cfg.lr_scheduler != crate::gen_core::train::LrSchedule::Constant)))
    {
        return Err(CandleError::Msg("bounded recovery/paired Krea requires the unchanged rank16/alpha16 BF16 seed7 LoRA recipe and preview cadence500".into()));
    }
    if paired_profile {
        let expected = TrainingConfig {
            steps: 12,
            learning_rate: 0.001_f32,
            save_every: 0,
            seed: 7,
            sample_every: 500,
            ..Default::default()
        };
        if cfg != &expected || req.items.len() != 2 {
            return Err(CandleError::Msg("paired Krea requires the complete canonical source recipe and two original swatches".into()));
        }
    }
    on_progress(TrainingProgress::Preparing);
    if super::comparison::active_stage().is_some() {
        device.set_seed(cfg.seed)?;
        super::comparison::record_initialization(&serde_json::json!({"owner":T::LABEL,
            "training_config_debug":format!("{cfg:?}"),"seed":cfg.seed,
            "optimizer":cfg.optimizer,"learning_rate_f32":cfg.learning_rate,
            "lr_scheduler":format!("{:?}",cfg.lr_scheduler),"lr_warmup_steps":cfg.lr_warmup_steps,
            "gradient_checkpointing":cfg.gradient_checkpointing,
            "cache_scope":"pre-existing encoder/VAE caching unchanged; only source-owned frozen-conditioning/geometry optimization is controlled",
            "factory":"fresh native flow-match child; actual device RNG seeded before cache and adapter construction"}));
    }
    model.preflight(req)?;
    if req.cancel.is_cancelled() {
        return Err(CandleError::Canceled);
    }
    let fingerprint = request_fingerprint(req)?;
    // Epic 2123 E8: the frozen perceptual models load before the (minutes-long) caching pass.
    let perceptual = model.perceptual_path(req, device)?;

    // --- cache (latents + conditioning); the encoders load and drop inside the hook ---
    on_progress(TrainingProgress::LoadingModel);
    super::profile::boundary("phase=cache-start")?;
    let (mut cache, mut aux, sample_plan) = model.cache(req, device, on_progress)?;
    super::profile::boundary("phase=cache-complete")?;
    if req.cancel.is_cancelled() {
        return Err(CandleError::Canceled);
    }
    if cache.is_empty() {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        return Err(CandleError::Msg(format!(
            "{}: no usable dataset items",
            T::LABEL
        )));
    }

    // --- build the trainable DiT + install adapters ---
    super::profile::boundary("phase=dit-build-start")?;
    let mut dit = model.build_dit(req, device)?;
    super::profile::boundary("phase=dit-build-complete")?;
    let suffixes = resolve_target_suffixes(cfg, model.default_targets());
    let set = install_adapters_for_host(
        T::adapter_host_mut(&mut dit),
        cfg,
        &suffixes,
        cfg.seed,
        device,
    )?;

    // --- optimizer + schedule ---
    let mut opt = optimizer_from_config(cfg, set.vars.clone())?;
    let accum = cfg.gradient_accumulation.max(1);
    let (total_updates, warmup_updates) = schedule_updates(
        if bounded_profile { 6 } else { cfg.steps },
        accum,
        cfg.lr_warmup_steps,
    );
    let stem = file_stem(&req.file_name).to_string();

    // --- optional full-state resume ---
    let mut start_step = 0u32;
    let mut update_idx = 0u32;
    if cfg.resume {
        if let Some((snapshot, _)) = find_latest_resume(&req.output_dir, &stem) {
            let restored = load_resume(&snapshot, &mut opt, &set, cfg, &fingerprint)?;
            validate_resume_step(T::LABEL, restored.step, cfg.steps)?;
            start_step = restored.step;
            update_idx = restored.update_idx;
            on_progress(TrainingProgress::Resuming {
                step: start_step,
                total: cfg.steps,
            });
        }
    }

    if !bounded_profile {
        model.prepare_training(&mut dit, &mut cache, &mut aux, req, device)?;
    }
    // Deep snapshots: Var clones share storage and would NOT restore initial
    // parameters. Fresh optimizer construction below restores moments/counters.
    let initial = if bounded_profile {
        set.vars
            .iter()
            .map(|v| v.as_tensor().detach().copy())
            .collect::<candle_core::Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let mut optimized_final = Vec::new();
    let mut profile_times: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
    let mut profile_losses: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
    let mut profile_candidates = [0u64; 3];
    let mut segment_cfg = cfg.clone();
    if bounded_profile {
        segment_cfg.steps = 6;
    }

    // --- train loop ---
    let mut accumulated: Option<GradStore> = None;
    // Micro-grads accumulated into the CURRENT (not-yet-flushed) window. Resets to 0 on each flush; at
    // a full boundary it equals `accum`, and whatever it holds when the loop ends is the sub-`accum`
    // remainder the final flush must divide by (F-034, sc-9018).
    let mut pending = 0u32;
    let mut last_loss = 0.0f32;
    let mut steps_run = start_step;
    // A PEFT checkpoint cadence may fall mid-accumulation. Delay the corresponding resume bundle
    // until the next completed optimizer boundary instead of snapshotting without pending grads.
    let mut resume_due = false;
    let mut terminal_checkpoint_saved = start_step == cfg.steps;
    let schedule = item_major_schedule(T::LABEL, cache.len(), &cfg.training_buckets(), cfg.seed)?;
    // Epic 2123 E8: references per (item, bucket) entry once, the alternation over the schedule's
    // windows. sc-24832: the job's subject masks (restricted normal loss) reach every reference,
    // cropped like the image and resampled onto its decoded size.
    let mut perceptual = perceptual;
    if let Some(path) = perceptual.as_mut() {
        path.attach_subject_masks(gen_core_train::subject_mask::PerceptualSubjectMasks::load(
            T::LABEL,
            &req.items,
            cfg,
            schedule.n_buckets(),
            // Every harness trainer cuts its images to the aspect-preserving canvas's source box.
            gen_core_train::canvas::canvas_crop,
        )?);
    }
    let mut aux_driver = match perceptual {
        Some(path) => Some(AuxDriver::prepare(
            path,
            cache.len(),
            |i| model.reference_latent(&cache[i], &aux),
            &schedule,
            accum,
            &req.cancel,
        )?),
        None => None,
    };
    for step in start_step.saturating_add(1)..=cfg.steps {
        if req.cancel.is_cancelled() {
            break;
        }
        super::profile::cohort_begin_step(device)?;
        let segment = if bounded_profile {
            if recovery_profile || (paired_profile && step > 6) {
                2
            } else {
                ((step - 1) / 6) as usize
            }
        } else {
            0
        };
        let logical_step = if bounded_profile {
            (step - 1) % 6 + 1
        } else {
            step
        };
        if bounded_profile {
            // Preparation is timed separately, never mixed into warmup's
            // operator attribution or the steady optimizer-step totals.
            super::profile::begin_step(segment, 0);
            if logical_step == 1 && segment > 0 {
                for (var, value) in set.vars.iter().zip(&initial) {
                    var.set(value)?;
                }
                opt = optimizer_from_config(cfg, set.vars.clone())?;
                update_idx = 0;
                if segment == 1 || recovery_profile || paired_profile {
                    device.synchronize()?;
                    let prepare_start = std::time::Instant::now();
                    model.prepare_training(&mut dit, &mut cache, &mut aux, req, device)?;
                    device.synchronize()?;
                    eprintln!(
                        "KREA_PROFILE_PREPARATION seconds={:.6}",
                        prepare_start.elapsed().as_secs_f64()
                    );
                }
            }
            if paired_profile && logical_step == 1 {
                if pending != 0 || accumulated.is_some() || update_idx != 0 || set.vars.len() != 224
                {
                    return Err(CandleError::Msg(
                        "paired initial optimizer/accumulation state mismatch".into(),
                    ));
                }
                for (var, value) in set.vars.iter().zip(&initial) {
                    let equal = var
                        .as_tensor()
                        .eq(value)?
                        .to_dtype(DType::F64)?
                        .sum_all()?
                        .to_scalar::<f64>()?;
                    if equal != var.as_tensor().elem_count() as f64 {
                        return Err(CandleError::Msg("paired initial adapter mismatch".into()));
                    }
                }
                eprintln!("KREA_PROFILE_PAIRED_STATE segment={segment} adapter_initial_equal=true parameters=224 optimizer=fresh-zero-moments update_idx=0 rng=stateless-seed7-logical1to6");
            }
            device.synchronize()?;
            crate::training_attention::take_training_attention_counts();
            super::profile::begin_step(segment, logical_step);
        }
        if bounded_profile {
            super::profile::boundary(&format!("phase=update-start physical_update={step} segment={segment} logical_step={logical_step}"))?;
        }
        let original_step_start =
            (bounded_profile && !paired_profile).then(std::time::Instant::now);
        let sample = step_sample(aux_driver.as_mut(), logical_step, &schedule);
        let cached = &cache[sample.entry];
        let mode = if bounded_profile && segment == 2 {
            crate::training_attention::TrainingAttentionMode::StreamingCandidate
        } else {
            crate::training_attention::TrainingAttentionMode::Reference
        };
        if paired_profile {
            let original_math = super::profile::reference_math();
            if original_math != (segment == 0) {
                return Err(CandleError::Msg(
                    "paired original/candidate math selector mismatch".into(),
                ));
            }
            eprintln!("KREA_PROFILE_PAIRED_PATH physical_update={step} segment={segment} reference_math={original_math} attention_mode={mode:?}");
        }
        let step_start =
            original_step_start.or_else(|| paired_profile.then(std::time::Instant::now));
        let compute = || {
            model.micro_step(
                &dit,
                &set.vars,
                cached,
                &aux,
                &segment_cfg,
                logical_step,
                sample,
                device,
            )
        };
        let (loss, grads) = if bounded_profile {
            crate::training_attention::with_training_attention_mode(mode, compute)?
        } else {
            compute()?
        };
        if bounded_profile && !loss.is_finite() {
            return Err(CandleError::Msg("non-finite bounded profile loss".into()));
        }
        // Hold the already-produced gradient buffers for verification AFTER the
        // timed update. No diagnostic kernels or scalar readbacks enter steady
        // timings; cloning these handles allocates no device storage.
        let gradient_witnesses = if bounded_profile {
            set.vars
                .iter()
                .map(|var| {
                    grads.get(var.as_tensor()).cloned().ok_or_else(|| {
                        CandleError::Msg("bounded profile missing adapter gradient".into())
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        last_loss = loss;
        steps_run = step;
        accumulate_grads(&mut accumulated, grads, &set.vars)?;
        pending += 1;
        // `step` counts every micro-step (loop runs `1..=cfg.steps`, one micro per iteration), so a full
        // accumulation window closes exactly when `step` is a multiple of `accum`. (Previously tracked by
        // a separate `micro` counter that was never reset and thus always equalled `step`.)
        let optimizer_start = if bounded_profile && logical_step == 1 {
            device.synchronize()?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        if logical_step.is_multiple_of(accum) {
            apply_update(
                &mut opt,
                &mut accumulated,
                &set,
                pending,
                &segment_cfg,
                update_idx,
                total_updates,
                warmup_updates,
                cfg.seed,
            )?;
            pending = 0;
            update_idx += 1;
        }

        if bounded_profile {
            device.synchronize()?;
            let elapsed = step_start.unwrap().elapsed().as_secs_f64();
            let optimizer_elapsed = optimizer_start.map(|start| start.elapsed().as_secs_f64());
            // The measured interval is closed before synchronous diagnostic I/O.
            super::profile::boundary(&format!("phase=update-committed physical_update={step} segment={segment} logical_step={logical_step}"))?;
            if let Some(seconds) = optimizer_elapsed {
                eprintln!(
                    "KREA_PROFILE_OPTIMIZER segment={segment} synchronized_seconds={:.6}",
                    seconds
                );
            }
            let (candidate, reference) =
                crate::training_attention::take_training_attention_counts();
            profile_candidates[segment] += candidate;
            profile_losses[segment].push(loss);
            if logical_step > 2 {
                profile_times[segment].push(elapsed);
            }
            eprintln!("KREA_PROFILE_STEP physical_update={step}/{profile_update_limit} segment={segment} logical_step={logical_step} warmup={} seconds={elapsed:.6} loss={loss} attention_candidate={candidate} attention_reference={reference}",logical_step<=2);
            super::profile::finish_attribution(segment);
            for grad in &gradient_witnesses {
                let maximum = grad
                    .to_dtype(DType::F32)?
                    .sqr()?
                    .sum_all()?
                    .to_scalar::<f32>()?;
                if !maximum.is_finite() {
                    return Err(CandleError::Msg(
                        "non-finite bounded profile gradient".into(),
                    ));
                }
            }
            eprintln!(
                "KREA_PROFILE_GRADIENTS physical_update={step}/{profile_update_limit} finite={} total={}",
                gradient_witnesses.len(),
                set.vars.len()
            );
            if logical_step == 6 {
                let mut changed = false;
                for (var, start) in set.vars.iter().zip(&initial) {
                    let delta = (var.as_tensor() - start)?
                        .to_dtype(DType::F32)?
                        .sqr()?
                        .sum_all()?
                        .to_scalar::<f32>()?;
                    if !delta.is_finite() {
                        return Err(CandleError::Msg(
                            "non-finite bounded profile adapter update".into(),
                        ));
                    }
                    changed |= delta > 0.;
                }
                if !changed {
                    return Err(CandleError::Msg(
                        "bounded profile produced no adapter update".into(),
                    ));
                }
                if recovery_profile {
                    eprintln!("KREA_PROFILE_RECOVERY_ADAPTER changed=true");
                }
                if paired_profile {
                    eprintln!("KREA_PROFILE_PAIRED_ADAPTER segment={segment} changed=true");
                }
                if segment == 1 {
                    optimized_final = set
                        .vars
                        .iter()
                        .map(|v| v.as_tensor().detach().copy())
                        .collect::<candle_core::Result<Vec<_>>>()?;
                }
            }
        }

        super::profile::cohort_end_step(device, last_loss, &set.vars, T::LABEL)?;
        on_progress(TrainingProgress::Training {
            step,
            total: cfg.steps,
            loss: last_loss,
        });

        // --- preview samples (sc-8650) — render from the in-progress adapter at the cadence ---
        // Best-effort: a render failure logs + skips, never aborting the run. Adapters are eager `Var`s
        // already installed on `dit`, so `render_sample` runs the partially-trained LoRA directly.
        if cfg.sample_every > 0 && step % cfg.sample_every == 0 {
            if let Some(state) = sample_plan.state.as_ref() {
                let total = sample_plan.prompts.len() as u32;
                // Freeze the adapters to detached snapshots so the multi-step preview denoise runs
                // graph-free (the factor `Var`s are otherwise tracked, retaining the whole forward's
                // activations → OOM at full resolution). Restored right after so training keeps its grads.
                //
                // Don't swallow the freeze/thaw visitor results (F-035, sc-9019): a `LoraHost` that fails
                // mid-walk must surface, not silently leave adapters detached (their grads would go `None`
                // — the same silent-grad failure class the fused-ops rule guards against). The invariant is
                // that the adapters are back in their training grad state after the preview even on the
                // freeze/render-error path, so THAW ALWAYS RUNS and is propagated; a freeze error is only
                // surfaced after the restore, and a per-prompt render error is already logged+skipped below.
                let freeze = T::adapter_host_mut(&mut dit).freeze_adapters();
                if freeze.is_ok() {
                    for (index, prompt) in sample_plan.prompts.iter().enumerate() {
                        if req.cancel.is_cancelled() {
                            break;
                        }
                        let seed = sample_seed(cfg.seed, step, index);
                        match super::policy::without_production_profile(|| {
                            model.render_sample(&dit, state, index, cfg, seed)
                        }) {
                            Ok(image) => on_progress(TrainingProgress::Sample {
                                step,
                                index: index as u32 + 1,
                                total,
                                prompt: prompt.clone(),
                                image,
                            }),
                            Err(e) => {
                                eprintln!(
                                    "[sc-8650] {}: preview sample failed at step {step} (prompt \
                                     {}): {e} — skipping this preview, training continues",
                                    T::LABEL,
                                    index + 1
                                );
                                warnings.push(crate::gen_core::train::preview_sample_failed(
                                    step,
                                    index as u32 + 1,
                                    &e,
                                ));
                            }
                        }
                    }
                }
                // Always thaw (even if freeze failed partway, or a render errored) so training never
                // resumes with detached adapters; propagate a thaw failure. Then surface any freeze error.
                T::adapter_host_mut(&mut dit).thaw_adapters()?;
                freeze?;
            }
        }

        if cfg.save_every > 0 && step % cfg.save_every == 0 && step != cfg.steps {
            create_output_dir(&req.output_dir)?;
            let ckpt = req.output_dir.join(checkpoint_filename(&stem, step));
            model.save(&set, &ckpt)?;
            resume_due = true;
            on_progress(TrainingProgress::Checkpoint { step });
        }
        // A resume bundle is exact only at a completed optimizer-update boundary. If its requested
        // cadence occurred mid-window, this fires at the first later boundary.
        if resume_due && pending == 0 {
            save_resume(
                &req.output_dir,
                &stem,
                step,
                update_idx,
                &opt,
                &set,
                cfg,
                &fingerprint,
            )?;
            resume_due = false;
            terminal_checkpoint_saved = step == cfg.steps;
        }
    }

    // Cancelled before a single step completed: the factors are still the no-op init (`B = 0`), so
    // surface the typed cancellation rather than shipping an identity adapter (F-040).
    if steps_run == 0 {
        return Err(CandleError::Canceled);
    }
    // Flush any pending (sub-`accum`) accumulation so the final partial step is applied. Average by the
    // ACTUAL `pending` micro-count, not the nominal `accum`, so this tail update is a true mean of the
    // grads it holds rather than a `pending/accum`-underweighted step (F-034, sc-9018).
    if accumulated.is_some() {
        apply_update(
            &mut opt,
            &mut accumulated,
            &set,
            pending,
            cfg,
            update_idx,
            total_updates,
            warmup_updates,
            cfg.seed,
        )?;
        update_idx += 1;
        if resume_due {
            save_resume(
                &req.output_dir,
                &stem,
                steps_run,
                update_idx,
                &opt,
                &set,
                cfg,
                &fingerprint,
            )?;
            terminal_checkpoint_saved = steps_run == cfg.steps;
        }
    }

    if recovery_profile {
        if steps_run != 6
            || profile_losses[2].len() != 6
            || profile_losses[..2].iter().any(|steps| !steps.is_empty())
        {
            return Err(CandleError::Msg(
                "six-update Krea recovery exceeded or failed its candidate-only budget".into(),
            ));
        }
        #[cfg(feature = "model-inference-proof")]
        super::profile::finish_krea_recovery(
            &profile_times[2],
            &profile_losses[2],
            profile_candidates[2],
        )?;
    } else if paired_profile {
        if steps_run != 12 || pending != 0 || accumulated.is_some() {
            return Err(CandleError::Msg(
                "paired comparison incomplete or hidden extra update".into(),
            ));
        }
        #[cfg(feature = "model-inference-proof")]
        super::profile::finish_krea_paired(&profile_times, &profile_losses, profile_candidates[2])?;
    } else if bounded_profile {
        if steps_run != 18 || profile_times.iter().any(|t| t.len() != 4) {
            return Err(CandleError::Msg(
                "bounded profile incomplete; no timing/adoption proof".into(),
            ));
        }
        let means: [f64; 3] = std::array::from_fn(|i| profile_times[i].iter().sum::<f64>() / 4.);
        let loss_parity = profile_losses[1]
            .iter()
            .zip(&profile_losses[2])
            .all(|(a, b)| (a - b).abs() <= 0.01 * a.abs().max(1.));
        let go = profile_candidates[2] > 0 && loss_parity && means[2] < means[1];
        if !go {
            for (var, value) in set.vars.iter().zip(&optimized_final) {
                var.set(value)?;
            }
            last_loss = *profile_losses[1].last().unwrap();
        }
        let selected = if go { 2 } else { 1 };
        eprintln!("KREA_PROFILE_RESULT updates=18 steady_updates_per_segment=4 reference_s={} optimized_s={} candidate_s={} candidate_dispatched={} loss_parity={} candidate_go={} selected_segment={} reduction={} target_met={}",means[0],means[1],means[2],profile_candidates[2],loss_parity,go,selected,1.-means[selected]/means[0],means[selected]<=0.75*means[0]);
    }
    // --- save final adapter ---
    create_output_dir(&req.output_dir)?;
    if steps_run == cfg.steps
        && !cfg.full_finetune
        && !terminal_checkpoint_saved
        && !bounded_profile
        && !paired_profile
        && !recovery_profile
    {
        save_resume(
            &req.output_dir,
            &stem,
            steps_run,
            update_idx,
            &opt,
            &set,
            cfg,
            &fingerprint,
        )?;
        on_progress(TrainingProgress::Checkpoint { step: steps_run });
    }
    on_progress(TrainingProgress::Saving);
    let adapter_path = req.output_dir.join(&req.file_name);
    model.save(&set, &adapter_path)?;
    Ok(TrainingOutput {
        adapter_path,
        steps: steps_run,
        final_loss: last_loss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen_core::runtime::CancelFlag;
    use crate::gen_core::train::{TrainingItem, TrainingRequest};
    use crate::train::lora::{LoraHost, LoraLinear};
    use candle_nn::Linear;
    use std::cell::Cell;
    use std::rc::Rc;
    use tempfile::TempDir;

    /// `sample_unit_timestep` is deterministic in its seed, lands in `[1e-3, 1−1e-3]`, and the bias
    /// tilts shift the mass the documented way (`low` ⇒ smaller t than neutral than `high`, on
    /// average) across all sampler types. This is the single home for the sampler test the four
    /// trainers previously each duplicated.
    #[test]
    fn sample_unit_timestep_deterministic_in_range_and_biased() {
        for seed in [0u64, 1, 42, 9999] {
            let a = sample_unit_timestep("sigmoid", "balanced", seed);
            let b = sample_unit_timestep("sigmoid", "balanced", seed);
            assert_eq!(a, b, "same seed must reproduce");
            assert!((1e-3..=1.0 - 1e-3).contains(&a), "t out of range: {a}");
        }
        for ttype in ["uniform", "linear", "weighted", "sigmoid"] {
            let s = sample_unit_timestep(ttype, "neutral", 7);
            assert!(
                (1e-3..=1.0 - 1e-3).contains(&s),
                "{ttype} t out of range: {s}"
            );
        }
        let mean = |bias: &str| {
            let s: f32 = (0..256)
                .map(|i| sample_unit_timestep("sigmoid", bias, i))
                .sum();
            s / 256.0
        };
        let (lo, mid, hi) = (mean("low"), mean("balanced"), mean("high"));
        assert!(
            lo < mid && mid < hi,
            "bias order low {lo} < mid {mid} < high {hi}"
        );
    }

    #[test]
    fn request_fingerprint_covers_resolution_order_caption_paths_and_contents() {
        let (_fixture, req) = mock_request(2, 1, 1, 0, CancelFlag::new());
        let original = request_fingerprint(&req).unwrap();
        assert_eq!(original, request_fingerprint(&req).unwrap());

        let mut changed = req.clone();
        changed.config.resolution += 64;
        assert_ne!(original, request_fingerprint(&changed).unwrap());

        let mut changed = req.clone();
        changed.items[0].caption.push_str(" changed");
        assert_ne!(original, request_fingerprint(&changed).unwrap());

        let mut changed = req.clone();
        changed.items.swap(0, 1);
        assert_ne!(original, request_fingerprint(&changed).unwrap());

        let same_contents = req.output_dir.join("same-contents.png");
        std::fs::copy(&req.items[0].image_path, &same_contents).unwrap();
        let mut changed = req.clone();
        changed.items[0].image_path = same_contents;
        assert_ne!(original, request_fingerprint(&changed).unwrap());

        std::fs::write(&req.items[0].image_path, b"mutated image bytes").unwrap();
        assert_ne!(original, request_fingerprint(&req).unwrap());

        let control = req.output_dir.join("control.png");
        std::fs::write(&control, b"control bytes").unwrap();
        let mut with_control = req.clone();
        with_control.items[0].control_image_path = Some(control.clone());
        let control_fingerprint = request_fingerprint(&with_control).unwrap();
        assert_ne!(request_fingerprint(&req).unwrap(), control_fingerprint);
        std::fs::write(&control, b"changed control bytes").unwrap();
        assert_ne!(
            control_fingerprint,
            request_fingerprint(&with_control).unwrap()
        );

        // sc-24161: ordered edit references are part of the cached data — their presence, order
        // and contents all change the fingerprint (a captioned request's is unchanged by the field).
        let (ra, rb) = (
            req.output_dir.join("ref_a.png"),
            req.output_dir.join("ref_b.png"),
        );
        std::fs::write(&ra, b"reference a").unwrap();
        std::fs::write(&rb, b"reference b").unwrap();
        let plain = request_fingerprint(&req).unwrap();
        let mut edit = req.clone();
        edit.items[0].reference_image_paths = vec![ra.clone(), rb.clone()];
        let edit_fingerprint = request_fingerprint(&edit).unwrap();
        assert_ne!(plain, edit_fingerprint);
        let mut swapped = edit.clone();
        swapped.items[0].reference_image_paths = vec![rb, ra.clone()];
        assert_ne!(edit_fingerprint, request_fingerprint(&swapped).unwrap());
        std::fs::write(&ra, b"changed reference a").unwrap();
        assert_ne!(edit_fingerprint, request_fingerprint(&edit).unwrap());
    }

    /// `build_batch`: `x_t = (1−t)x0 + t·noise`, `target = noise − x0`.
    #[test]
    fn build_batch_math() {
        let dev = Device::Cpu;
        let x0 = Tensor::from_vec(vec![2.0f32, 4.0], (1, 2), &dev).unwrap();
        let noise = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2), &dev).unwrap();
        let (x_t, target) = build_batch(&x0, &noise, 0.25).unwrap();
        // x_t = 0.75·[2,4] + 0.25·[1,0] = [1.75, 3.0]; target = [1-2, 0-4] = [-1, -4].
        assert_eq!(x_t.to_vec2::<f32>().unwrap(), vec![vec![1.75, 3.0]]);
        assert_eq!(target.to_vec2::<f32>().unwrap(), vec![vec![-1.0, -4.0]]);
    }

    /// `velocity_loss`: MSE vs MAE of `v − target`, promoted to f32.
    #[test]
    fn velocity_loss_mse_and_mae() {
        let dev = Device::Cpu;
        let v = Tensor::from_vec(vec![1.0f32, 2.0], (1, 2), &dev).unwrap();
        let target = Tensor::from_vec(vec![0.0f32, 0.0], (1, 2), &dev).unwrap();
        let mse = velocity_loss(&v, &target, false)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let mae = velocity_loss(&v, &target, true)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((mse - 2.5).abs() < 1e-6, "mse {mse}"); // (1+4)/2
        assert!((mae - 1.5).abs() < 1e-6, "mae {mae}"); // (1+2)/2
    }

    /// AC (sc-24828): with background weight 0, latent elements outside the mask contribute zero
    /// loss AND zero gradient w.r.t. the prediction (the gradient tensor is checked per element).
    #[test]
    fn zero_background_weight_zeroes_loss_and_gradient_outside_the_mask() {
        let dev = Device::Cpu;
        let (h, w) = (4usize, 4usize);
        let shape = [2usize, h, w];
        let weights: Vec<f32> = (0..h * w)
            .map(|i| if i % w < 2 { 1.0 } else { 0.0 })
            .collect();
        let wmap = subject_mask_weight(&weights, h, w, &shape, &dev).unwrap();
        let pred_data = sample_noise(&shape, 1, &dev).unwrap();
        let target = sample_noise(&shape, 2, &dev).unwrap();
        let p = pred_data.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let t = target.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for mae in [false, true] {
            let pred = candle_core::Var::from_tensor(&pred_data).unwrap();
            let loss = weighted_velocity_loss(pred.as_tensor(), &target, Some(&wmap), mae).unwrap();
            let grads = loss.backward().unwrap();
            let grad = grads
                .get(pred.as_tensor())
                .expect("prediction gradient")
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut expected = 0f32;
            for (i, g) in grad.iter().enumerate() {
                let d = p[i] - t[i];
                if i % w >= 2 {
                    assert_eq!(
                        *g, 0.0,
                        "mae={mae}: background element {i} has gradient {g}"
                    );
                } else {
                    assert_ne!(*g, 0.0, "mae={mae}: subject element {i} has no gradient");
                    expected += if mae { d.abs() } else { d * d };
                }
            }
            expected /= grad.len() as f32;
            let loss = loss.to_scalar::<f32>().unwrap();
            assert!(
                (loss - expected).abs() < 1e-5,
                "mae={mae}: {loss} != {expected}"
            );
        }
    }

    /// sc-24828 × sc-2127: with two resolution buckets and masked loss on, the item's mask is
    /// loaded once and resampled per bucket — each weight map has exactly that bucket's latent
    /// shape, and the masked-out region (the right half of the centre crop) is zero in each.
    #[test]
    fn prepared_subject_mask_weight_follows_each_bucket_latent() {
        use gen_core_train::subject_mask::{CropBox, PreparedSubjectMask};
        let dev = Device::Cpu;
        let dir = tempfile::tempdir().unwrap();
        // A 48x32 landscape image: centre crop x in [8, 40); subject = crop's left half [8, 24).
        let img = dir.path().join("img.png");
        image::RgbImage::new(48, 32).save(&img).unwrap();
        let mask = dir.path().join("mask.png");
        image::GrayImage::from_fn(48, 32, |x, _| {
            image::Luma([if (8..24).contains(&x) { 255 } else { 0 }])
        })
        .save(&mask)
        .unwrap();
        let mut item = crate::gen_core::TrainingItem::captioned(img, "c".into());
        item.subject_mask_path = Some(mask);
        let cfg = crate::gen_core::SubjectMaskLoss {
            background_weight: 0.0,
            subject_weight: 1.0,
        };
        let prepared = PreparedSubjectMask::load_if_enabled("t", &item, Some(&cfg))
            .unwrap()
            .expect("on");
        // Two buckets (e.g. edges 32 and 64 → latent grids 4 and 8 at an 8x VAE).
        for grid in [4usize, 8] {
            let shape = [1usize, 16, grid, grid];
            let w = prepared_subject_mask_weight(
                "t",
                Some(&prepared),
                CropBox::center_square,
                &shape,
                &dev,
            )
            .unwrap()
            .expect("weight");
            assert_eq!(w.dims(), &shape, "bucket grid {grid}");
            let v = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (i, x) in v.iter().enumerate() {
                let col = i % grid;
                if col < grid / 2 {
                    assert_eq!(*x, 1.0, "grid {grid}: subject cell {i}");
                } else {
                    assert_eq!(*x, 0.0, "grid {grid}: masked-out cell {i}");
                }
            }
        }
        assert!(prepared_subject_mask_weight(
            "t",
            None,
            CropBox::center_square,
            &[1, 16, 4, 4],
            &dev
        )
        .unwrap()
        .is_none());
    }

    /// Mask off ⇒ exactly `velocity_loss`; an all-ones map gives the same value.
    #[test]
    fn weighted_velocity_loss_without_weight_is_velocity_loss() {
        let dev = Device::Cpu;
        let v = sample_noise(&[3, 2, 5], 3, &dev).unwrap();
        let target = sample_noise(&[3, 2, 5], 4, &dev).unwrap();
        let ones = subject_mask_weight(&[1.0; 10], 2, 5, &[3, 2, 5], &dev).unwrap();
        for mae in [false, true] {
            let legacy = velocity_loss(&v, &target, mae)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let off = weighted_velocity_loss(&v, &target, None, mae)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(off.to_bits(), legacy.to_bits());
            let on = weighted_velocity_loss(&v, &target, Some(&ones), mae)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!((on - legacy).abs() < 1e-6);
        }
        assert!(subject_mask_weight(&[0.0; 4], 2, 2, &[3, 2, 3], &dev).is_err());
    }

    /// `sample_noise` is deterministic in its seed and shaped as requested.
    #[test]
    fn sample_noise_deterministic() {
        let dev = Device::Cpu;
        let a = sample_noise(&[2, 3], 7, &dev).unwrap();
        let b = sample_noise(&[2, 3], 7, &dev).unwrap();
        assert_eq!(a.dims(), &[2, 3]);
        assert_eq!(
            a.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            b.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    /// The seed derivations are distinct per step and don't collide between the timestep and noise
    /// draws (so the sampled `t` and prior aren't correlated through a shared seed).
    #[test]
    fn seed_derivations_are_distinct() {
        for step in 1..8u32 {
            assert_ne!(timestep_seed(42, step), noise_seed(42, step));
            assert_ne!(timestep_seed(42, step), timestep_seed(42, step + 1));
        }
    }

    #[test]
    fn resume_step_cannot_exceed_requested_schedule() {
        validate_resume_step("mock", 4, 4).unwrap();
        let err = validate_resume_step("mock", 5, 4).unwrap_err().to_string();
        assert!(err.contains("exceeds requested total steps"), "{err}");
    }

    /// sc-2127: with buckets off the driver's schedule is exactly the pre-bucket `(step-1) % len`
    /// round-robin; with buckets on, each item is visited at each bucket `repeats` times per epoch
    /// (item-major indices), and a cache that is not a whole number of items is refused.
    #[test]
    fn driver_cache_schedule_matches_round_robin_and_mixes_buckets() {
        let off = TrainingConfig::default();
        for len in [1usize, 2, 3, 7] {
            let s = item_major_schedule("mock", len, &off.training_buckets(), off.seed).unwrap();
            for step in 1u32..=50 {
                assert_eq!(
                    s.cache_index((step - 1) as usize),
                    ((step - 1) as usize) % len
                );
            }
        }

        let on = TrainingConfig {
            resolution_buckets: vec![
                ResolutionBucket {
                    resolution: 512,
                    repeats: 16,
                },
                ResolutionBucket {
                    resolution: 768,
                    repeats: 4,
                },
                ResolutionBucket {
                    resolution: 1024,
                    repeats: 1,
                },
            ],
            ..TrainingConfig::default()
        };
        // 2 items × 3 buckets = 6 cache entries; one epoch = 2 · (16+4+1) = 42 samples.
        let s = item_major_schedule("mock", 6, &on.training_buckets(), on.seed).unwrap();
        let mut counts = [0u32; 6];
        for k in 0..42 {
            counts[s.cache_index(k)] += 1;
        }
        assert_eq!(counts, [16, 4, 1, 16, 4, 1]);

        let err = item_major_schedule("mock", 7, &on.training_buckets(), on.seed)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a whole number of items"), "{err}");
    }

    // --- A mock single-model trainer exercising the Tier-2 driver (the loop scaffolding that had no
    //     unit coverage before sc-7787). The DiT is a single adaptable Linear; micro_step makes a loss
    //     out of the adapter factors directly so backprop reaches them with no real model. ---

    struct MockDit(LoraLinear);
    impl LoraHost for MockDit {
        fn visit_lora_mut(
            &mut self,
            f: &mut dyn FnMut(&mut LoraLinear) -> Result<()>,
        ) -> Result<()> {
            f(&mut self.0)
        }
    }

    struct MockTrainer {
        device: Device,
        steps_seen: Cell<u32>,
        saves: Cell<u32>,
        cache_len: usize,
    }

    struct PartialCacheCancelTrainer {
        device: Device,
        cancel: CancelFlag,
        built_dit: Rc<Cell<bool>>,
    }

    impl FlowMatchTrainer for PartialCacheCancelTrainer {
        type Dit = MockDit;
        type Cached = ();
        type Aux = ();
        type SampleState = ();
        const LABEL: &'static str = "partial-cache cancel trainer";

        fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_> {
            TrainAdapterHostRef::Lora(dit)
        }

        fn device(&self) -> &Device {
            &self.device
        }

        fn default_targets(&self) -> &'static [&'static str] {
            &["to_q"]
        }

        fn cache(
            &self,
            _req: &TrainingRequest,
            _device: &Device,
            _on_progress: &mut dyn FnMut(TrainingProgress),
        ) -> Result<(Vec<()>, (), SamplePlan<()>)> {
            self.cancel.cancel();
            Ok((vec![()], (), SamplePlan::disabled()))
        }

        fn build_dit(&self, _req: &TrainingRequest, device: &Device) -> Result<MockDit> {
            self.built_dit.set(true);
            let weight = Tensor::zeros((4, 4), DType::F32, device)?;
            Ok(MockDit(LoraLinear::from_linear(
                Linear::new(weight, None),
                4,
                4,
                "to_q".into(),
            )))
        }

        fn micro_step(
            &self,
            _dit: &MockDit,
            _vars: &[Var],
            _cached: &(),
            _aux: &(),
            _cfg: &TrainingConfig,
            _step: u32,
            _sample: StepSample<'_>,
            _device: &Device,
        ) -> Result<(f32, GradStore)> {
            unreachable!("the driver must stop before building or training the DiT")
        }
    }

    impl FlowMatchTrainer for MockTrainer {
        type Dit = MockDit;
        type Cached = ();
        type Aux = ();
        type SampleState = ();
        const LABEL: &'static str = "mock trainer";

        fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_> {
            TrainAdapterHostRef::Lora(dit)
        }

        fn device(&self) -> &Device {
            &self.device
        }
        fn default_targets(&self) -> &'static [&'static str] {
            &["to_q"]
        }
        fn cache(
            &self,
            _req: &TrainingRequest,
            _device: &Device,
            on_progress: &mut dyn FnMut(TrainingProgress),
        ) -> Result<(Vec<()>, (), SamplePlan<()>)> {
            for i in 0..self.cache_len {
                on_progress(TrainingProgress::Caching {
                    current: i as u32 + 1,
                    total: self.cache_len as u32,
                });
            }
            // The mock never exercises preview sampling (default `render_sample` would error if called);
            // the driver skips rendering when the plan has no state.
            Ok((vec![(); self.cache_len], (), SamplePlan::disabled()))
        }
        fn build_dit(&self, _req: &TrainingRequest, device: &Device) -> Result<MockDit> {
            let w = Tensor::zeros((4, 4), DType::F32, device)?;
            Ok(MockDit(LoraLinear::from_linear(
                Linear::new(w, None),
                4,
                4,
                "to_q".into(),
            )))
        }
        fn micro_step(
            &self,
            _dit: &MockDit,
            vars: &[Var],
            _cached: &(),
            _aux: &(),
            _cfg: &TrainingConfig,
            step: u32,
            _sample: StepSample<'_>,
            _device: &Device,
        ) -> Result<(f32, GradStore)> {
            self.steps_seen.set(step);
            // A loss built straight from the factor Vars: `Σ vᵢ²` → nonzero grad `2vᵢ` on each.
            let mut loss = vars[0].as_tensor().sqr()?.sum_all()?;
            for v in &vars[1..] {
                loss = (loss + v.as_tensor().sqr()?.sum_all()?)?;
            }
            let val = loss.to_scalar::<f32>()?;
            let grads = loss.backward()?;
            Ok((val, grads))
        }
        fn save(&self, _set: &LoraSet, _path: &Path) -> Result<()> {
            self.saves.set(self.saves.get() + 1);
            Ok(())
        }
    }

    /// A [`MockTrainer`] whose cache entries are their own indices, recording which entry each
    /// micro-step trains on (sc-2127 — the driver's bucket schedule).
    struct IndexRecordingTrainer {
        inner: MockTrainer,
        seen: std::cell::RefCell<Vec<usize>>,
    }

    impl FlowMatchTrainer for IndexRecordingTrainer {
        type Dit = MockDit;
        type Cached = usize;
        type Aux = ();
        type SampleState = ();
        const LABEL: &'static str = "index-recording trainer";

        fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_> {
            TrainAdapterHostRef::Lora(dit)
        }

        fn device(&self) -> &Device {
            self.inner.device()
        }
        fn default_targets(&self) -> &'static [&'static str] {
            self.inner.default_targets()
        }
        fn cache(
            &self,
            req: &TrainingRequest,
            device: &Device,
            on_progress: &mut dyn FnMut(TrainingProgress),
        ) -> Result<(Vec<usize>, (), SamplePlan<()>)> {
            let (cache, (), plan) = self.inner.cache(req, device, on_progress)?;
            Ok(((0..cache.len()).collect(), (), plan))
        }
        fn build_dit(&self, req: &TrainingRequest, device: &Device) -> Result<MockDit> {
            self.inner.build_dit(req, device)
        }
        fn micro_step(
            &self,
            dit: &MockDit,
            vars: &[Var],
            cached: &usize,
            aux: &(),
            cfg: &TrainingConfig,
            step: u32,
            sample: StepSample<'_>,
            device: &Device,
        ) -> Result<(f32, GradStore)> {
            self.seen.borrow_mut().push(*cached);
            self.inner
                .micro_step(dit, vars, &(), aux, cfg, step, sample, device)
        }
        fn save(&self, set: &LoraSet, path: &Path) -> Result<()> {
            self.inner.save(set, path)
        }
    }

    /// sc-2127: the driver walks its cache through the bucket schedule — the plain round-robin with
    /// buckets off, the item-major `(item, bucket)` mix with buckets on.
    #[test]
    fn driver_walks_the_cache_through_the_bucket_schedule() {
        let recording = |cache_len| IndexRecordingTrainer {
            inner: MockTrainer {
                device: Device::Cpu,
                steps_seen: Cell::new(0),
                saves: Cell::new(0),
                cache_len,
            },
            seen: Default::default(),
        };
        let model = recording(3);
        let (_fixture, req) = mock_request(3, 7, 1, 0, CancelFlag::new());
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        assert_eq!(*model.seen.borrow(), vec![0, 1, 2, 0, 1, 2, 0]);

        // 2 items × 2 buckets (repeats 3 and 1) = 4 entries; one epoch = 2 · (3 + 1) = 8 steps.
        let model = recording(4);
        let (_fixture, mut req) = mock_request(2, 8, 1, 0, CancelFlag::new());
        req.config.resolution_buckets = vec![
            ResolutionBucket {
                resolution: 512,
                repeats: 3,
            },
            ResolutionBucket {
                resolution: 1024,
                repeats: 1,
            },
        ];
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        let mut counts = [0u32; 4];
        for &i in model.seen.borrow().iter() {
            counts[i] += 1;
        }
        assert_eq!(counts, [3, 1, 3, 1]);
    }

    /// A latent-input toy aux loss (epic 2123 E8 driver tests): reference = the clean latent's mean.
    struct ToyLatentLoss;
    impl crate::train::perceptual::PerceptualLoss for ToyLatentLoss {
        fn name(&self) -> &'static str {
            "toy"
        }
        fn input(&self) -> crate::train::perceptual::PerceptualInput {
            crate::train::perceptual::PerceptualInput::Latents
        }
        fn reference(
            &self,
            clean: &Tensor,
        ) -> Result<Option<crate::train::perceptual::LossReference>> {
            Ok(Some(Box::new(clean.mean_all()?)))
        }
        fn loss(&self, live: &Tensor, r: &dyn std::any::Any) -> Result<Tensor> {
            let r = crate::train::perceptual::reference_as::<Tensor>("toy", r)?;
            Ok((live.mean_all()? - r)?.sqr()?)
        }
    }

    /// A toy path claiming every 2nd optimizer window of each item.
    fn toy_path() -> PerceptualPath {
        PerceptualPath::new(
            None,
            vec![crate::train::perceptual::AuxLoss {
                schedule: crate::train::perceptual::AuxLossSchedule {
                    weight: 1.0,
                    t_min: 0.0,
                    t_max: 1.0,
                    every_n: 2,
                },
                loss: Box::new(ToyLatentLoss),
            }],
        )
        .unwrap()
    }

    /// A [`MockTrainer`] with a perceptual path: records each step's (item, entry, aux-only) and
    /// counts reference builds.
    struct PerceptualTrainer {
        inner: MockTrainer,
        references: Cell<usize>,
        seen: std::cell::RefCell<Vec<(usize, usize, bool)>>,
    }

    impl FlowMatchTrainer for PerceptualTrainer {
        type Dit = MockDit;
        type Cached = usize;
        type Aux = ();
        type SampleState = ();
        const LABEL: &'static str = "perceptual trainer";

        fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_> {
            TrainAdapterHostRef::Lora(dit)
        }

        fn device(&self) -> &Device {
            self.inner.device()
        }
        fn default_targets(&self) -> &'static [&'static str] {
            self.inner.default_targets()
        }
        fn perceptual_path(
            &self,
            _req: &TrainingRequest,
            _device: &Device,
        ) -> Result<Option<PerceptualPath>> {
            Ok(Some(toy_path()))
        }
        fn reference_latent(&self, cached: &usize, _aux: &()) -> Result<Tensor> {
            self.references.set(self.references.get() + 1);
            Ok(Tensor::full(*cached as f32, (1, 1, 1, 1), &Device::Cpu)?)
        }
        fn cache(
            &self,
            req: &TrainingRequest,
            device: &Device,
            on_progress: &mut dyn FnMut(TrainingProgress),
        ) -> Result<(Vec<usize>, (), SamplePlan<()>)> {
            let (cache, (), plan) = self.inner.cache(req, device, on_progress)?;
            Ok(((0..cache.len()).collect(), (), plan))
        }
        fn build_dit(&self, req: &TrainingRequest, device: &Device) -> Result<MockDit> {
            self.inner.build_dit(req, device)
        }
        fn micro_step(
            &self,
            dit: &MockDit,
            vars: &[Var],
            cached: &usize,
            aux: &(),
            cfg: &TrainingConfig,
            step: u32,
            sample: StepSample<'_>,
            device: &Device,
        ) -> Result<(f32, GradStore)> {
            assert_eq!(*cached, sample.entry, "the driver hands the sampled entry");
            let planned = sample
                .plan(0.5)?
                .expect("a perceptual path plans every step");
            self.seen
                .borrow_mut()
                .push((sample.item, sample.entry, !planned.diffusion()));
            self.inner
                .micro_step(dit, vars, &(), aux, cfg, step, sample, device)
        }
        fn save(&self, set: &LoraSet, path: &Path) -> Result<()> {
            self.inner.save(set, path)
        }
    }

    /// Epic 2123 E8 through the driver: each (item, bucket) entry's reference is built exactly once,
    /// every step is planned with the gen-core alternation over the schedule's epochs (sc-2124: no
    /// two aux-only steps in a row, every item both kinds, an aux step on both buckets).
    /// Mutations: build the reference per step (count ≠ 4) ⇒ red; build the alternation over the
    /// item count instead of `schedule.epoch_len()` ⇒ the aux-only pattern diverges ⇒ red.
    #[test]
    fn driver_plans_interleaved_perceptual_steps_with_references_once() {
        let model = PerceptualTrainer {
            inner: MockTrainer {
                device: Device::Cpu,
                steps_seen: Cell::new(0),
                saves: Cell::new(0),
                cache_len: 4,
            },
            references: Cell::new(0),
            seen: Default::default(),
        };
        let (_fixture, mut req) = mock_request(2, 16, 1, 0, CancelFlag::new());
        req.config.resolution_buckets = vec![
            ResolutionBucket {
                resolution: 512,
                repeats: 1,
            },
            ResolutionBucket {
                resolution: 1024,
                repeats: 1,
            },
        ];
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        assert_eq!(model.references.get(), 4);
        let seen = model.seen.borrow();
        assert_eq!(seen.len(), 16);
        let expected = AuxAlternation::new(4, 1);
        let mut kinds = [Vec::new(), Vec::new()];
        let mut both_buckets_aux = false;
        for (k, &(item, entry, aux_only)) in seen.iter().enumerate() {
            assert_eq!(item, entry / 2, "item-major entry of the sampled item");
            let step = k as u32 + 1;
            assert_eq!(aux_only, expected.key(step).claims(2), "step {step}");
            kinds[item].push(aux_only);
            both_buckets_aux |= aux_only && entry % 2 == 1;
        }
        assert!(
            seen.windows(2).all(|w| !(w[0].2 && w[1].2)),
            "two aux-only steps in a row: {seen:?}"
        );
        for (item, k) in kinds.iter().enumerate() {
            assert!(
                k.contains(&true) && k.contains(&false),
                "item {item}: {k:?}"
            );
        }
        assert!(
            both_buckets_aux,
            "the alternation must span an item's buckets"
        );
    }

    /// A cancel tripped during the reference build stops it between entries with a typed
    /// `Canceled` — no further entry is decoded, so no DiT work follows (feature-end review round
    /// 2). Mutation: drop the per-entry `cancel` check ⇒ all 6 entries build and `prepare` succeeds
    /// ⇒ red.
    #[test]
    fn aux_driver_prepare_stops_on_cancel_between_entries() {
        let schedule = BucketSchedule::new(6, &[], 7);
        let cancel = CancelFlag::default();
        let calls = Cell::new(0);
        let result = AuxDriver::prepare(
            toy_path(),
            6,
            |i| {
                calls.set(calls.get() + 1);
                cancel.cancel();
                Ok(Tensor::full(i as f32, (1, 1, 1, 1), &Device::Cpu)?)
            },
            &schedule,
            1,
            &cancel,
        );
        assert!(
            matches!(result, Err(crate::CandleError::Canceled)),
            "{:?}",
            result.err().map(|e| e.to_string())
        );
        assert_eq!(calls.get(), 1, "the build stopped at the next entry");
    }

    /// Resume needs no replay (sc-2124): the alternation is a pure function of the step, so an
    /// [`AuxDriver`] first sampled at step 6 plans steps 6.. exactly as one walked from step 1.
    /// Mutation: make the key depend on how many steps were sampled ⇒ red.
    #[test]
    fn aux_driver_resume_plans_like_a_full_walk() {
        let buckets = [
            ResolutionBucket {
                resolution: 512,
                repeats: 1,
            },
            ResolutionBucket {
                resolution: 768,
                repeats: 2,
            },
        ];
        let schedule = BucketSchedule::new(3, &buckets, 7);
        let clean = |i: usize| Ok(Tensor::full(i as f32, (1, 1, 1, 1), &Device::Cpu)?);
        let plans = |start: u32| {
            let mut d = AuxDriver::prepare(toy_path(), 6, clean, &schedule, 2, &Default::default())
                .unwrap();
            (start + 1..=24)
                .map(|step| {
                    let s = d.sample(step, &schedule);
                    let p = s.plan(0.3).unwrap().unwrap();
                    (s.item, s.entry, p.plan.diffusion, p.plan.aux.clone())
                })
                .collect::<Vec<_>>()
        };
        let full = plans(0);
        assert!(full.iter().any(|p| !p.2) && full.iter().any(|p| p.2));
        assert_eq!(plans(5), full[5..].to_vec());
    }

    /// The aux-memory guard refuses only past the budget, naming both terms; the plain sample has no
    /// plan. Mutation: compare `base` alone ⇒ the in-between budget passes ⇒ red.
    #[test]
    fn aux_memory_guard_counts_the_aux_models() {
        let gib = 1u64 << 30;
        assert!(check_aux_memory("t", 10 * gib, 2 * gib, 12 * gib).is_ok());
        let e = check_aux_memory("t", 10 * gib, 2 * gib, 11 * gib)
            .unwrap_err()
            .to_string();
        assert!(e.contains("perceptual") && e.contains("~12.0 GiB"), "{e}");
        assert!(StepSample::plain(1, 2).plan(0.5).unwrap().is_none());
        assert_eq!(step_terms(None), (true, false));
    }

    /// Build a driver request over a throwaway on-disk dataset.
    ///
    /// Returns the fixture root's `TempDir` guard alongside the request: the request only holds
    /// *paths* into that root, and the driver reads them (fingerprint hashing, dataset load) and
    /// writes adapters back into `output_dir` well after this function returns — so the guard has to
    /// stay bound for the rest of the test. Callers do that with `let (_fixture, req) = …`.
    ///
    /// sc-17704: this used to `create_dir_all` a bare
    /// `temp_dir().join(format!("candle_flow_match_driver_{pid}_{n}"))` and never remove it, leaking a
    /// directory per call forever (hundreds had piled up on the CUDA box before this fix). `TempDir`
    /// removes the tree on `Drop`, including out of a panicking test — which is exactly the run whose
    /// leftovers used to accumulate — and names it with an OS-seeded random suffix made unique by an
    /// exclusive create-and-retry loop, rather than a PID a later run can be handed again. The
    /// process-local `AtomicU64` counter this replaced could not keep two runs apart once that happened.
    fn mock_request(
        items: usize,
        steps: u32,
        accum: u32,
        save_every: u32,
        cancel: CancelFlag,
    ) -> (TempDir, TrainingRequest) {
        let fixture = tempfile::Builder::new()
            .prefix("candle_flow_match_driver_")
            .tempdir()
            .expect("fixture temp dir");
        let fixture_dir = fixture.path().to_path_buf();
        let config = TrainingConfig {
            steps,
            gradient_accumulation: accum,
            save_every,
            ..TrainingConfig::default()
        };
        let request = TrainingRequest {
            items: (0..items)
                .map(|i| {
                    let image_path = fixture_dir.join(format!("img{i}.png"));
                    std::fs::write(&image_path, format!("fixture image {i}")).unwrap();
                    TrainingItem {
                        image_path,
                        caption: "x".into(),
                        control_image_path: None,
                        model_options: Default::default(),
                        reference_image_paths: Vec::new(),
                        subject_mask_path: None,
                    }
                })
                .collect(),
            config,
            output_dir: fixture_dir,
            file_name: "a.safetensors".into(),
            trigger_words: vec![],
            cancel,
        };
        (fixture, request)
    }

    /// Guards the sc-17704 fix itself: the fixture root (and the dataset files written into it) leave
    /// with the guard. Drop the `TempDir` back for a bare `create_dir_all` and this goes RED.
    #[test]
    fn mock_request_fixture_dir_is_removed_on_drop() {
        let (fixture, req) = mock_request(2, 1, 1, 0, CancelFlag::new());
        let dir = req.output_dir.clone();
        let image = req.items[0].image_path.clone();
        assert!(image.is_file(), "fixture dataset not written");
        drop(fixture);
        assert!(
            !image.exists(),
            "dataset file survived: {}",
            image.display()
        );
        assert!(!dir.exists(), "fixture root survived: {}", dir.display());
    }

    /// The same guarantee *after the driver has run*. `TempDir::drop` swallows its removal error, and
    /// on Windows a directory with any still-open handle cannot be removed — so a driver that leaked a
    /// dataset or checkpoint handle would silently resurrect the sc-17704 leak with
    /// [`mock_request_fixture_dir_is_removed_on_drop`] (which never runs the driver) still green.
    #[test]
    fn fixture_dir_is_removed_after_a_full_training_run() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        // `save_every = 2` so the run also writes intermediate checkpoints into `output_dir`, not just
        // the final adapter — the handles most likely to outlive the run.
        let (fixture, req) = mock_request(2, 5, 1, 2, CancelFlag::new());
        let dir = req.output_dir.clone();
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        drop(req);
        drop(fixture);
        assert!(
            !dir.exists(),
            "fixture root survived a completed training run: {}",
            dir.display()
        );
    }

    /// The driver runs all steps, reports the right `steps`, and saves exactly once (the final adapter)
    /// when `save_every == 0`.
    #[test]
    fn driver_runs_all_steps_and_saves_final() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 3,
        };
        let (_fixture, req) = mock_request(3, 5, 1, 0, CancelFlag::new());
        let out = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        assert_eq!(out.steps, 5);
        assert_eq!(model.steps_seen.get(), 5);
        assert_eq!(model.saves.get(), 1, "only the final save");
        assert!(out.final_loss.is_finite());
    }

    #[test]
    fn terminal_state_continues_in_an_independent_output_with_an_extended_cosine_schedule() {
        let model = || MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        let (_fixture, mut req) = mock_request(2, 4, 1, 0, CancelFlag::new());
        req.config.lr_scheduler = crate::gen_core::LrSchedule::Cosine;
        run_flow_match_training(&model(), &req, &mut |_| {}, &mut Vec::new()).unwrap();
        let snapshot = req.output_dir.join(format!(
            "{}-step000004.resume.safetensors",
            file_stem(&req.file_name)
        ));
        let original = std::fs::read(&snapshot).unwrap();
        let tensors = candle_core::safetensors::load(&snapshot, &Device::Cpu).unwrap();
        let mut metadata: HashMap<String, String> =
            crate::gen_core::safetensors_file_metadata(&snapshot)
                .unwrap()
                .into_iter()
                .collect();
        assert_eq!(metadata["step"], "4");
        assert_eq!(metadata["update_idx"], "4");
        let identity = metadata["training_config"].replacen("steps=4;", "steps=6;", 1);
        metadata.insert("training_config".into(), identity);
        let next = tempfile::tempdir().unwrap();
        let fork = next.path().join(snapshot.file_name().unwrap());
        safetensors::serialize_to_file(tensors.iter(), Some(metadata), &fork).unwrap();
        req.output_dir = next.path().to_path_buf();
        req.config.steps = 6;
        req.config.resume = true;
        let mut steps = Vec::new();
        let continued = model();
        run_flow_match_training(
            &continued,
            &req,
            &mut |event| {
                if let TrainingProgress::Training { step, .. } = event {
                    steps.push(step);
                }
            },
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(steps, [5, 6], "only the additional steps may run");
        assert_eq!(continued.steps_seen.get(), 6);
        let final_path = req.output_dir.join(format!(
            "{}-step000006.resume.safetensors",
            file_stem(&req.file_name)
        ));
        let final_meta = crate::gen_core::safetensors_file_metadata(&final_path).unwrap();
        assert_eq!(final_meta["update_idx"], "6");
        let final_tensors = candle_core::safetensors::load(final_path, &Device::Cpu).unwrap();
        assert!(
            tensors
                .iter()
                .filter(|(key, _)| key.starts_with("factor."))
                .any(|(key, value)| {
                    value.flatten_all().unwrap().to_vec1::<f32>().unwrap()
                        != final_tensors[key]
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap()
                }),
            "the extended cosine schedule must advance learned factors"
        );
        assert_eq!(std::fs::read(snapshot).unwrap(), original);
    }

    #[test]
    fn terminal_partial_window_is_saved_after_its_optimizer_flush() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        let (_fixture, req) = mock_request(2, 5, 3, 2, CancelFlag::new());
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        let snapshot = req.output_dir.join(format!(
            "{}-step000005.resume.safetensors",
            file_stem(&req.file_name)
        ));
        let metadata = crate::gen_core::safetensors_file_metadata(&snapshot).unwrap();
        assert_eq!(metadata["step"], "5");
        assert_eq!(metadata["update_idx"], "2");
    }

    #[test]
    fn terminal_boundary_checkpoint_due_from_mid_window_is_not_saved_twice() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        let (_fixture, req) = mock_request(2, 6, 3, 4, CancelFlag::new());
        let output = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        let snapshot = req.output_dir.join(format!(
            "{}-step000006.resume.safetensors",
            file_stem(&req.file_name)
        ));
        let metadata = crate::gen_core::safetensors_file_metadata(&snapshot).unwrap();
        assert_eq!(metadata["step"], "6");
        assert_eq!(metadata["update_idx"], "2");
        assert_eq!(output.steps, 6);
        assert_eq!(
            model.saves.get(),
            2,
            "one intermediate and the final export"
        );
    }

    #[test]
    fn terminal_resume_can_retry_export_without_republishing_the_checkpoint() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        let (_fixture, mut req) = mock_request(2, 4, 1, 0, CancelFlag::new());
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        let checkpoint = req.output_dir.join(format!(
            "{}-step000004.resume.safetensors",
            file_stem(&req.file_name)
        ));
        let before = std::fs::read(&checkpoint).unwrap();
        req.config.resume = true;
        let mut trained = false;
        run_flow_match_training(
            &model,
            &req,
            &mut |event| {
                trained |= matches!(event, TrainingProgress::Training { .. });
            },
            &mut Vec::new(),
        )
        .unwrap();
        assert!(!trained);
        assert_eq!(model.saves.get(), 2, "the terminal export is retried");
        assert_eq!(std::fs::read(checkpoint).unwrap(), before);
    }

    /// `save_every` writes intermediate checkpoints (at steps that are multiples below the last) plus
    /// the final adapter.
    #[test]
    fn driver_writes_periodic_checkpoints() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        // steps 1..=6, save_every 2 → checkpoints at 2 and 4 (6 is the final step, excluded) + 1 final.
        let (_fixture, req) = mock_request(2, 6, 1, 2, CancelFlag::new());
        let out = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        assert_eq!(out.steps, 6);
        assert_eq!(model.saves.get(), 3, "2 checkpoints + 1 final");
    }

    #[test]
    fn driver_rejects_zero_steps_before_work() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        let (_fixture, req) = mock_request(2, 0, 1, 0, CancelFlag::new());
        let err = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap_err();
        assert!(err.to_string().contains("steps must be > 0"));
        assert_eq!(model.steps_seen.get(), 0);
        assert_eq!(model.saves.get(), 0);
    }

    /// A cancel tripped before the first step yields the typed `Canceled` (no identity adapter shipped).
    #[test]
    fn driver_cancel_before_first_step_is_canceled() {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 2,
        };
        let (_fixture, mut req) = mock_request(2, 5, 1, 0, cancel);
        // Cancellation must win over fingerprint I/O: this deliberately missing path is never opened.
        req.items[0].image_path = req.output_dir.join("does-not-exist.png");
        let err = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap_err();
        assert!(
            matches!(err, CandleError::Canceled),
            "expected Canceled, got {err:?}"
        );
        assert_eq!(model.saves.get(), 0, "nothing saved");
    }

    #[test]
    fn driver_cancel_after_partial_cache_does_not_build_dit() {
        let cancel = CancelFlag::new();
        let built_dit = Rc::new(Cell::new(false));
        let model = PartialCacheCancelTrainer {
            device: Device::Cpu,
            cancel: cancel.clone(),
            built_dit: Rc::clone(&built_dit),
        };
        let (_fixture, req) = mock_request(2, 5, 1, 0, cancel);
        let err = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap_err();
        assert!(matches!(err, CandleError::Canceled), "{err:?}");
        assert!(
            !built_dit.get(),
            "a partial cache cancellation must stop before loading the DiT"
        );
    }

    // --- F-034 (sc-9018): the final partial gradient-accumulation flush must average by the ACTUAL
    //     micro-count it holds, not the nominal `gradient_accumulation`. ---

    /// The averaging math `apply_update` applies: `k` identical micro-grads summed by
    /// [`accumulate_grads`] then divided by the ACTUAL count `k` recover the single-micro grad exactly
    /// (a true mean), whereas dividing the same sum by a larger nominal `accum` under-scales it to
    /// `k/accum` of that mean — the F-034 mis-scaling. This is the load-bearing scaling decision, so it
    /// is asserted directly on the grad tensors (the optimizer magnitude-normalizes, masking the
    /// divisor downstream).
    #[test]
    fn final_partial_flush_averages_by_actual_micro_count() {
        let dev = Device::Cpu;
        let v = Var::from_tensor(&Tensor::zeros((1, 2), DType::F32, &dev).unwrap()).unwrap();
        let vars = std::slice::from_ref(&v);
        // One micro-step's gradient; `k` of these accumulate in the final (partial) window.
        let micro = Tensor::from_vec(vec![0.3f32, -0.6], (1, 2), &dev).unwrap();
        let (k, accum) = (3u32, 4u32); // steps % accum == 3 ≠ 0 → final window holds k=3 < accum=4.

        // Accumulate k identical micro-grads → sum == k * micro.
        let mut accumulated: Option<GradStore> = None;
        for _ in 0..k {
            let mut g = GradStore::default();
            g.insert(v.as_tensor(), micro.clone());
            accumulate_grads(&mut accumulated, g, vars).unwrap();
        }
        let summed = accumulated
            .as_ref()
            .unwrap()
            .get(v.as_tensor())
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(
            (summed[0][0] - 0.9).abs() < 1e-6 && (summed[0][1] + 1.8).abs() < 1e-6,
            "sum of k grads should be k*micro, got {summed:?}"
        );

        // Correct (F-034 fix): divide by the actual count k → the true mean == the single micro-grad.
        let mut correct = accumulated.take().unwrap();
        scale_grads(&mut correct, vars, 1.0 / k as f64).unwrap();
        let mean = correct
            .get(v.as_tensor())
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(
            (mean[0][0] - 0.3).abs() < 1e-6 && (mean[0][1] + 0.6).abs() < 1e-6,
            "1/k average must recover the per-micro grad, got {mean:?}"
        );

        // Buggy (pre-fix): dividing the same sum by the nominal `accum` under-scales to k/accum of the
        // mean — i.e. 3/4 of the correct step. Kept as a guard on what the fix specifically avoids.
        let mut buggy = GradStore::default();
        buggy.insert(
            v.as_tensor(),
            Tensor::from_vec(vec![0.9f32, -1.8], (1, 2), &dev).unwrap(),
        );
        scale_grads(&mut buggy, vars, 1.0 / accum as f64).unwrap();
        let under = buggy.get(v.as_tensor()).unwrap().to_vec2::<f32>().unwrap();
        let ratio = under[0][0] / mean[0][0];
        assert!(
            (ratio - k as f32 / accum as f32).abs() < 1e-6,
            "buggy divisor should be k/accum={} of the correct mean, got ratio {ratio}",
            k as f32 / accum as f32
        );
    }

    /// A full accumulation window is unchanged by the fix: `accum` identical micro-grads divided by the
    /// actual count (== `accum`) still yield the per-micro mean. Guards the common case.
    #[test]
    fn full_window_averaging_unchanged() {
        let dev = Device::Cpu;
        let v = Var::from_tensor(&Tensor::zeros((1, 2), DType::F32, &dev).unwrap()).unwrap();
        let vars = std::slice::from_ref(&v);
        let micro = Tensor::from_vec(vec![0.25f32, 0.5], (1, 2), &dev).unwrap();
        let accum = 4u32;
        let mut accumulated: Option<GradStore> = None;
        for _ in 0..accum {
            let mut g = GradStore::default();
            g.insert(v.as_tensor(), micro.clone());
            accumulate_grads(&mut accumulated, g, vars).unwrap();
        }
        let mut avg = accumulated.take().unwrap();
        // In a full window the actual micro-count == accum, so the fix passes `accum` here (unchanged).
        scale_grads(&mut avg, vars, 1.0 / accum as f64).unwrap();
        let mean = avg.get(v.as_tensor()).unwrap().to_vec2::<f32>().unwrap();
        assert!(
            (mean[0][0] - 0.25).abs() < 1e-6 && (mean[0][1] - 0.5).abs() < 1e-6,
            "full window must average to the per-micro grad, got {mean:?}"
        );
    }

    /// End-to-end: a run whose `steps` is NOT a multiple of `accum` exercises the final partial flush
    /// path (the F-034 site). It must complete without panicking on the new `micro_count > 0` assert and
    /// report all steps run.
    #[test]
    fn driver_partial_final_window_completes() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 3,
        };
        // steps=7, accum=4 → windows [1..4] full, [5..7] partial (3 micros) flushed at the end.
        let (_fixture, req) = mock_request(3, 7, 4, 0, CancelFlag::new());
        let out = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        assert_eq!(out.steps, 7);
        assert!(out.final_loss.is_finite());
    }

    /// An empty cache (no usable items, not cancelled) is a typed error, not a panic or a save.
    #[test]
    fn driver_empty_cache_errors() {
        let model = MockTrainer {
            device: Device::Cpu,
            steps_seen: Cell::new(0),
            saves: Cell::new(0),
            cache_len: 0,
        };
        let (_fixture, req) = mock_request(0, 5, 1, 0, CancelFlag::new());
        let err = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap_err();
        match err {
            CandleError::Msg(m) => assert!(m.contains("no usable dataset items"), "got {m}"),
            other => panic!("expected Msg, got {other:?}"),
        }
    }

    // --- F-035 (sc-9019): the freeze/thaw adapter visitor around preview rendering must NOT swallow its
    //     `Result`, and the adapters must be restored to their training grad state after a preview even
    //     when the render errors (so training never resumes with detached, silently-grad-`None` adapters).

    /// A preview-enabled mock DiT. Its `visit_lora_mut` toggles the real `LoraLinear` freeze/thaw AND
    /// records, into shared cells, (a) the adapter's `is_frozen()` after each visit pass — so a test can
    /// assert the final (post-thaw) grad state — and (b) a per-pass injectable failure so a test can force
    /// the thaw visitor to error and confirm the driver surfaces it instead of swallowing it with `let _`.
    struct PreviewDit {
        lin: LoraLinear,
        /// `is_frozen()` observed after the most recent visit pass (freeze or thaw).
        frozen_after: Rc<Cell<bool>>,
        /// Number of `visit_lora_mut` passes so far (freeze = odd, thaw = even within a cadence).
        passes: Rc<Cell<u32>>,
        /// If `Some(n)`, the `n`-th visit pass (1-based) returns `Err` before touching the adapter.
        fail_on_pass: Option<u32>,
    }
    impl LoraHost for PreviewDit {
        fn visit_lora_mut(
            &mut self,
            f: &mut dyn FnMut(&mut LoraLinear) -> Result<()>,
        ) -> Result<()> {
            let pass = self.passes.get() + 1;
            self.passes.set(pass);
            if self.fail_on_pass == Some(pass) {
                return Err(CandleError::Msg("injected visitor failure".into()));
            }
            let r = f(&mut self.lin);
            self.frozen_after.set(self.lin.is_frozen());
            r
        }
    }

    struct PreviewTrainer {
        device: Device,
        frozen_after: Rc<Cell<bool>>,
        passes: Rc<Cell<u32>>,
        fail_on_pass: Option<u32>,
        /// Whether `render_sample` should error (to exercise the render-error → still-thaw path).
        render_errors: bool,
    }
    impl FlowMatchTrainer for PreviewTrainer {
        type Dit = PreviewDit;
        type Cached = ();
        type Aux = ();
        // A present sample state (`Some(())`) turns the preview path on for this run.
        type SampleState = ();
        const LABEL: &'static str = "preview mock trainer";

        fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_> {
            TrainAdapterHostRef::Lora(dit)
        }

        fn device(&self) -> &Device {
            &self.device
        }
        fn default_targets(&self) -> &'static [&'static str] {
            &["to_q"]
        }
        fn cache(
            &self,
            _req: &TrainingRequest,
            _device: &Device,
            _on_progress: &mut dyn FnMut(TrainingProgress),
        ) -> Result<(Vec<()>, (), SamplePlan<()>)> {
            // One prompt + a present state ⇒ the driver runs the freeze → render → thaw preview block.
            Ok((
                vec![()],
                (),
                SamplePlan {
                    prompts: vec!["a preview".into()],
                    state: Some(()),
                },
            ))
        }
        fn build_dit(&self, _req: &TrainingRequest, device: &Device) -> Result<PreviewDit> {
            let w = Tensor::zeros((4, 4), DType::F32, device)?;
            Ok(PreviewDit {
                lin: LoraLinear::from_linear(Linear::new(w, None), 4, 4, "to_q".into()),
                frozen_after: self.frozen_after.clone(),
                passes: self.passes.clone(),
                fail_on_pass: self.fail_on_pass,
            })
        }
        fn micro_step(
            &self,
            _dit: &PreviewDit,
            vars: &[Var],
            _cached: &(),
            _aux: &(),
            _cfg: &TrainingConfig,
            _step: u32,
            _sample: StepSample<'_>,
            _device: &Device,
        ) -> Result<(f32, GradStore)> {
            let mut loss = vars[0].as_tensor().sqr()?.sum_all()?;
            for v in &vars[1..] {
                loss = (loss + v.as_tensor().sqr()?.sum_all()?)?;
            }
            let val = loss.to_scalar::<f32>()?;
            let grads = loss.backward()?;
            Ok((val, grads))
        }
        fn render_sample(
            &self,
            _dit: &PreviewDit,
            _state: &(),
            _index: usize,
            _cfg: &TrainingConfig,
            _seed: u64,
        ) -> Result<Image> {
            if self.render_errors {
                Err(CandleError::Msg("injected render failure".into()))
            } else {
                Ok(Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                })
            }
        }
    }

    /// Same guard contract as [`mock_request`]: the `TempDir` must outlive the returned request.
    fn preview_request(steps: u32, sample_every: u32) -> (TempDir, TrainingRequest) {
        let (fixture, mut req) = mock_request(1, steps, 1, 0, CancelFlag::new());
        req.config.sample_every = sample_every;
        req.config.sample_prompts = vec!["a preview".into()];
        (fixture, req)
    }

    /// After a preview whose render ERRORS, the thaw pass still runs, so the adapter is restored to its
    /// gradient-tracking (training) state — `is_frozen()` is `false`. Guards the invariant that a failed
    /// render never leaves training with detached, silently-grad-`None` adapters (F-035, sc-9019).
    #[test]
    fn preview_thaw_restores_grad_state_even_when_render_errors() {
        let frozen_after = Rc::new(Cell::new(false));
        let passes = Rc::new(Cell::new(0));
        let model = PreviewTrainer {
            device: Device::Cpu,
            frozen_after: frozen_after.clone(),
            passes: passes.clone(),
            fail_on_pass: None,
            render_errors: true, // render fails; the thaw must still run
        };
        // steps=2, sample_every=1 → the preview block runs each step (freeze + thaw = 2 passes/cadence).
        let (_fixture, req) = preview_request(2, 1);
        let mut warnings = Vec::new();
        let out = run_flow_match_training(&model, &req, &mut |_| {}, &mut warnings).unwrap();
        assert_eq!(out.steps, 2);
        // sc-27451: each skipped preview is reported, not only logged to stderr.
        assert_eq!(
            warnings,
            vec![
                crate::gen_core::train::preview_sample_failed(1, 1, &"injected render failure"),
                crate::gen_core::train::preview_sample_failed(2, 1, &"injected render failure"),
            ]
        );
        assert!(
            passes.get() >= 2,
            "the freeze + thaw visitor passes must have run, got {}",
            passes.get()
        );
        assert!(
            !frozen_after.get(),
            "adapters must be thawed (grad state restored) after a preview even when the render errors"
        );
    }

    /// A thaw-pass visitor failure is PROPAGATED, not swallowed with `let _`: the driver returns the
    /// error rather than silently resuming training with detached adapters (F-035, sc-9019).
    #[test]
    fn preview_thaw_visitor_error_is_propagated() {
        let frozen_after = Rc::new(Cell::new(false));
        let passes = Rc::new(Cell::new(0));
        let model = PreviewTrainer {
            device: Device::Cpu,
            frozen_after,
            passes,
            // Pass 1 = freeze (ok), pass 2 = thaw (fail) within the first cadence.
            fail_on_pass: Some(2),
            render_errors: false,
        };
        let (_fixture, req) = preview_request(1, 1);
        let err = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap_err();
        match err {
            CandleError::Msg(m) => {
                assert!(m.contains("injected visitor failure"), "got {m}")
            }
            other => panic!("expected the thaw visitor error to propagate, got {other:?}"),
        }
    }

    /// A freeze-pass visitor failure is PROPAGATED too — and because the thaw still runs on that path, the
    /// adapter is never left frozen (F-035, sc-9019).
    #[test]
    fn preview_freeze_visitor_error_is_propagated_and_thaws() {
        let frozen_after = Rc::new(Cell::new(false));
        let passes = Rc::new(Cell::new(0));
        let model = PreviewTrainer {
            device: Device::Cpu,
            frozen_after: frozen_after.clone(),
            passes,
            fail_on_pass: Some(1), // pass 1 = freeze fails
            render_errors: false,
        };
        let (_fixture, req) = preview_request(1, 1);
        let err = run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap_err();
        match err {
            CandleError::Msg(m) => {
                assert!(m.contains("injected visitor failure"), "got {m}")
            }
            other => panic!("expected the freeze visitor error to propagate, got {other:?}"),
        }
        assert!(
            !frozen_after.get(),
            "the thaw pass must still run after a freeze failure so no adapter is left frozen"
        );
    }

    /// Epic 2123 (sc-24827): a `MockTrainer` that snapshots the adapter factors at the final save,
    /// so a test can compare what the driver actually trained.
    struct CaptureTrainer {
        inner: MockTrainer,
        saved: std::cell::RefCell<Vec<(String, Vec<f32>)>>,
    }

    impl FlowMatchTrainer for CaptureTrainer {
        type Dit = MockDit;
        type Cached = ();
        type Aux = ();
        type SampleState = ();
        const LABEL: &'static str = "capture trainer";

        fn adapter_host_mut(dit: &mut Self::Dit) -> TrainAdapterHostRef<'_> {
            TrainAdapterHostRef::Lora(dit)
        }

        fn device(&self) -> &Device {
            self.inner.device()
        }
        fn default_targets(&self) -> &'static [&'static str] {
            self.inner.default_targets()
        }
        fn cache(
            &self,
            req: &TrainingRequest,
            device: &Device,
            on_progress: &mut dyn FnMut(TrainingProgress),
        ) -> Result<(Vec<()>, (), SamplePlan<()>)> {
            self.inner.cache(req, device, on_progress)
        }
        fn build_dit(&self, req: &TrainingRequest, device: &Device) -> Result<MockDit> {
            // A non-zero base so both LoRA factors receive gradients.
            let w = Tensor::from_vec(
                (0..16)
                    .map(|i| 0.1 * (i as f32 - 7.5))
                    .collect::<Vec<f32>>(),
                (4, 4),
                device,
            )?;
            let _ = req;
            Ok(MockDit(LoraLinear::from_linear(
                Linear::new(w, None),
                4,
                4,
                "to_q".into(),
            )))
        }
        fn micro_step(
            &self,
            dit: &MockDit,
            vars: &[Var],
            cached: &(),
            aux: &(),
            cfg: &TrainingConfig,
            step: u32,
            _sample: StepSample<'_>,
            device: &Device,
        ) -> Result<(f32, GradStore)> {
            // Loss through the adapted forward so B (zero-init) gets a gradient too.
            let x = Tensor::from_vec(vec![1.0f32, -2.0, 0.5, 3.0], (1, 4), device)?;
            let y = candle_core::Module::forward(&dit.0, &x)?;
            let target = Tensor::from_vec(vec![0.3f32, 0.1, -0.2, 0.4], (1, 4), device)?;
            let loss = (y - target)?.sqr()?.sum_all()?;
            let _ = (vars, cached, aux, cfg, step);
            self.inner.steps_seen.set(step);
            Ok((loss.to_scalar::<f32>()?, loss.backward()?))
        }
        fn save(&self, set: &LoraSet, _path: &Path) -> Result<()> {
            let mut named = set.named_vars();
            named.sort_by(|a, b| a.0.cmp(&b.0));
            *self.saved.borrow_mut() = named
                .into_iter()
                .map(|(k, v)| {
                    (
                        k,
                        v.as_tensor()
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap(),
                    )
                })
                .collect();
            Ok(())
        }
    }

    fn capture_run(
        weight_sigma: f32,
        grad_eta: f32,
        steps: u32,
        accum: u32,
    ) -> Vec<(String, Vec<f32>)> {
        let model = CaptureTrainer {
            inner: MockTrainer {
                device: Device::Cpu,
                steps_seen: Cell::new(0),
                saves: Cell::new(0),
                cache_len: 1,
            },
            saved: Default::default(),
        };
        let (_fixture, mut req) = mock_request(1, steps, accum, 0, CancelFlag::new());
        req.config.seed = 11;
        req.config.rank = 2;
        req.config.alpha = 2.0;
        req.config.weight_noise_sigma = weight_sigma;
        req.config.gradient_noise_eta = grad_eta;
        run_flow_match_training(&model, &req, &mut |_| {}, &mut Vec::new()).unwrap();
        let saved = model.saved.borrow().clone();
        assert!(!saved.is_empty());
        saved
    }

    /// Call site (epic 2123, sc-24827): the shared driver invokes weight noise exactly once per
    /// REAL optimizer update, after the step, with that update's index — never on the
    /// gradient-accumulation micro-steps. One update (steps = accum = 2): the noisy run's adapter is
    /// bit-identical to the clean run's adapter plus `apply_weight_noise(.., update 0)`. Noise on
    /// micro-step 1 would perturb micro-step 2's gradient (and add a second draw); a wrong index
    /// draws different noise — either breaks the equality.
    ///
    /// *Mutation that reds this:* calling the update (or the weight-noise kernel) on every
    /// micro-step, or `apply_update` dropping the noise call.
    #[test]
    fn driver_applies_weight_noise_once_per_real_update() {
        let sigma = 0.05f32;
        let clean = capture_run(0.0, 0.0, 2, 2);
        let noisy = capture_run(sigma, 0.0, 2, 2);
        assert_ne!(clean, noisy, "weight noise must reach the trained adapter");
        // Rebuild a set holding the clean factors and noise it as update 0 would.
        let mut host = MockDit(LoraLinear::from_linear(
            Linear::new(
                Tensor::zeros((4, 4), DType::F32, &Device::Cpu).unwrap(),
                None,
            ),
            4,
            4,
            "to_q".into(),
        ));
        let set =
            build_lora_targets(&mut host, &["to_q".to_string()], 2, 2.0, 0, &Device::Cpu).unwrap();
        let mut named = set.named_vars();
        named.sort_by(|a, b| a.0.cmp(&b.0));
        for ((name, var), (cname, values)) in named.iter().zip(&clean) {
            assert_eq!(name, cname);
            var.set(&Tensor::from_vec(values.clone(), var.dims(), &Device::Cpu).unwrap())
                .unwrap();
        }
        crate::train::lora::apply_weight_noise(&set, sigma, 11, 0).unwrap();
        let mut named = set.named_vars();
        named.sort_by(|a, b| a.0.cmp(&b.0));
        let expected: Vec<(String, Vec<f32>)> = named
            .into_iter()
            .map(|(k, v)| (k, v.as_tensor().flatten_all().unwrap().to_vec1().unwrap()))
            .collect();
        assert_eq!(noisy, expected);
    }

    /// Call site: gradient noise reaches the driver's optimizer step (the adapter differs from the
    /// clean run) and is seeded (two runs agree), including the final partial-window flush.
    #[test]
    fn driver_applies_gradient_noise_reproducibly() {
        let clean = capture_run(0.0, 0.0, 3, 2);
        let a = capture_run(0.0, 0.05, 3, 2);
        let b = capture_run(0.0, 0.05, 3, 2);
        assert_ne!(clean, a, "gradient noise must reach the trained adapter");
        assert_eq!(a, b, "seeded gradient noise must reproduce");
    }
}

#[cfg(test)]
mod preparation_admission_tests {
    use super::check_preparation_memory;

    #[test]
    fn current_free_admission_prices_new_allocations_and_replacement_overlap() {
        let gib = 1u64 << 30;
        // Ten GiB is already loaded; the six GiB free budget must not price it again.
        let budget = (6.0 * 0.85 * gib as f64) as u64;
        assert!(check_preparation_memory("near fit", gib / 10, 0, budget).is_ok());
        assert!(check_preparation_memory("too large", 6 * gib, 0, budget).is_err());
        // An existing two-GiB cache remains live during replacement. Its bytes are
        // already absent from free; neither add them again nor subtract them from need.
        assert!(check_preparation_memory("replace", 2 * gib, 0, 2 * gib).is_ok());
        assert!(check_preparation_memory("overlap", 2 * gib, 1, 2 * gib).is_err());
        assert!(check_preparation_memory("resident hit", 0, 0, 0).is_ok());
        assert!(check_preparation_memory("unknown", 1, 0, 0).is_err());
        assert!(check_preparation_memory("overflow", u64::MAX, 1, 12).is_err());
    }

    #[test]
    fn adapt_host_ref_installs_peft_lora_and_lokr_and_freezes_thaws() {
        use crate::gen_core::train::{NetworkType, TrainingConfig};
        use crate::quant::{AdaptLinear, DenseLinear, QLinear};
        use crate::train::lora::{AdaptLoraHost, LoraHost, LoraLinear};
        use candle_core::{DType, Device, Tensor};
        use candle_nn::Linear;

        struct SingleAdaptHost {
            path: String,
            lin: AdaptLinear,
        }
        impl AdaptLoraHost for SingleAdaptHost {
            fn visit_adapt_lora_mut(
                &mut self,
                f: &mut dyn FnMut(&str, &mut AdaptLinear) -> crate::Result<()>,
            ) -> crate::Result<()> {
                f(&self.path, &mut self.lin)
            }
        }
        struct SingleLoraHost(LoraLinear);
        impl LoraHost for SingleLoraHost {
            fn visit_lora_mut(
                &mut self,
                f: &mut dyn FnMut(&mut LoraLinear) -> crate::Result<()>,
            ) -> crate::Result<()> {
                f(&mut self.0)
            }
        }

        let dev = Device::Cpu;
        let suffixes = vec!["to_q".to_string()];
        for net in [NetworkType::Lora, NetworkType::Lokr] {
            let cfg = TrainingConfig {
                network_type: net,
                rank: 2,
                alpha: 4.0,
                ..Default::default()
            };
            let w = Tensor::zeros((16, 16), DType::F32, &dev).unwrap();
            let mut adapt_host = SingleAdaptHost {
                path: "blocks.0.attn.to_q".into(),
                lin: AdaptLinear::from_qlinear(
                    QLinear::from_dense(DenseLinear::Linear(Linear::new(w.clone(), None))),
                    16,
                    16,
                ),
            };
            let mut lora_host = SingleLoraHost(LoraLinear::from_linear(
                Linear::new(w, None),
                16,
                16,
                "blocks.0.attn.to_q".into(),
            ));

            let adapt_set = super::install_adapters_for_host(
                super::TrainAdapterHostRef::Adapt(&mut adapt_host),
                &cfg,
                &suffixes,
                17,
                &dev,
            )
            .unwrap();
            let lora_set = super::install_adapters_for_host(
                super::TrainAdapterHostRef::Lora(&mut lora_host),
                &cfg,
                &suffixes,
                17,
                &dev,
            )
            .unwrap();

            let adapt_names: Vec<String> =
                adapt_set.named_vars().into_iter().map(|(k, _)| k).collect();
            let lora_names: Vec<String> =
                lora_set.named_vars().into_iter().map(|(k, _)| k).collect();
            assert_eq!(
                adapt_names, lora_names,
                "factor surface must match for {net:?}"
            );
            for ((_, av), (_, lv)) in adapt_set
                .named_vars()
                .iter()
                .zip(lora_set.named_vars().iter())
            {
                assert_eq!(av.dims(), lv.dims());
                let a_vec = av
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let l_vec = lv
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_eq!(
                    a_vec, l_vec,
                    "seeded initial factors must match bit-for-bit for {net:?}"
                );
            }

            assert!(adapt_host.lin.has_trainable_adapter());
            assert!(!adapt_host.lin.is_trainable_frozen());
            super::TrainAdapterHostRef::Adapt(&mut adapt_host)
                .freeze_adapters()
                .unwrap();
            assert!(adapt_host.lin.is_trainable_frozen());
            super::TrainAdapterHostRef::Adapt(&mut adapt_host)
                .thaw_adapters()
                .unwrap();
            assert!(!adapt_host.lin.is_trainable_frozen());
        }
    }

    #[test]
    fn optimizer_from_config_honors_optimizer_precision_opt_in() {
        use super::{DType, Device, TrainOptimizer, TrainingConfig, Var};
        let v = Var::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
        let fp32 =
            super::optimizer_from_config(&TrainingConfig::default(), vec![v.clone()]).unwrap();
        assert!(matches!(fp32, TrainOptimizer::Adam(_)));

        let int8_cfg = TrainingConfig {
            optimizer_precision: crate::gen_core::train::OptimizerPrecision::Int8,
            ..Default::default()
        };
        let int8 = super::optimizer_from_config(&int8_cfg, vec![v.clone()]).unwrap();
        assert!(matches!(int8, TrainOptimizer::AdamW8Bit(_)));

        let prodigy_int8 = TrainingConfig {
            optimizer: "prodigy".into(),
            optimizer_precision: crate::gen_core::train::OptimizerPrecision::Int8,
            ..Default::default()
        };
        assert!(super::optimizer_from_config(&prodigy_int8, vec![v]).is_err());
    }

    /// SW-7507: the optimizer the shared builder makes from a request carries the request's
    /// `model_options.optimizerDCoef`, as the resume metadata records it.
    ///
    /// *Mutation that reds this:* `optimizer_from_config` passing `None` for the d_coef.
    #[test]
    fn optimizer_from_config_honors_the_prodigy_d_coef() {
        use super::{DType, Device, TrainingConfig, Var};
        let v = Var::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
        let fingerprint = |d_coef: Option<f64>| {
            let mut cfg = TrainingConfig {
                optimizer: "prodigyopt".into(),
                ..Default::default()
            };
            if let Some(d_coef) = d_coef {
                cfg.model_options
                    .insert("optimizerDCoef".into(), serde_json::json!(d_coef));
            }
            let optimizer = super::optimizer_from_config(&cfg, vec![v.clone()]).unwrap();
            optimizer.snapshot().unwrap().1["optimizer_config"].clone()
        };
        assert!(
            fingerprint(None).contains(";dcoef=1;"),
            "{}",
            fingerprint(None)
        );
        assert!(
            fingerprint(Some(0.5)).contains(";dcoef=0.5;"),
            "{}",
            fingerprint(Some(0.5))
        );
        let mut adamw = TrainingConfig::default();
        adamw
            .model_options
            .insert("optimizerDCoef".into(), serde_json::json!(0.5));
        assert!(super::optimizer_from_config(&adamw, vec![v]).is_err());
    }
}
