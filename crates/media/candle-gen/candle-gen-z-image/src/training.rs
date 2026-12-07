//! The candle **Z-Image LoRA/LoKr trainer** (sc-5166) — the candle twin of `mlx-gen-z-image`'s
//! trainer, implementing the backend-neutral [`gen_core::Trainer`](candle_gen::gen_core::train::Trainer)
//! with `backend = "candle"`. It retires the worker's Python torch `ZImageLoraTrainer` — the **base
//! class** of the whole LoRA-trainer hierarchy (epic 5164) — and reuses the shared
//! [`candle_gen::train`] harness the SDXL story established.
//!
//! Since sc-7787 the cache → loop → save scaffolding lives in the shared single-model flow-match
//! driver ([`candle_gen::train::flow_match`]); this module supplies the Z-Image-specific hooks via
//! [`FlowMatchTrainer`] — caching, DiT construction, and the one parity-critical piece that genuinely
//! differs per family: [`compute_loss_grads`].
//!
//! ## The Z-Image realities that shape the hooks (flow-match, not DDPM ε-prediction)
//!
//!  1. **Cache** — for each captioned image: decode it whole and resize it onto its aspect-keeping
//!     canvas at each bucket edge ([`decode_rgb`] + [`canvas_image_tensor`]: about `edge²` pixels,
//!     never upscaled, sides multiples of `CANVAS_STRIDE` — never centre-cropped to a square),
//!     encode the **deterministic latent mean** (the stock z_image
//!     [`Encoder`](VaeEncoder) → `(mean − shift)·scale`; the `reg` sampling is skipped so caching is
//!     reproducible), and encode the caption through the Qwen3 text encoder with the *exact* gen-core
//!     [`TokenizerConfig`](gen_core_tokenizer::TokenizerConfig) inference uses → `(L, 2560)`. The VAE + text encoder are dropped after
//!     caching.
//!  2. **Loop** (driver-owned) — sample a flow-match `σ ∈ [1e-3, 1−1e-3]`
//!     ([`sample_unit_timestep`](candle_gen::train::flow_match::sample_unit_timestep)), form
//!     `x_t = (1−σ)·x0 + σ·noise`, predict the velocity through the vendored trainable DiT, regress it
//!     toward `noise − x0`, and step the adapter factors.
//!  3. **Save** — a PEFT `.safetensors` (`save_lora_peft` with the DiT's **bare** key prefix /
//!     `save_lokr`), the exact on-disk format [`crate::adapters::merge_adapters`] reads back.
//!
//! **Velocity sign.** The Z-Image inference pipeline negates the DiT's raw output before the
//! flow-match Euler step (`noise_pred.neg()` — the Z-Image sign convention). The vendored
//! [`ZImageTransformer2DModel`] returns the **raw** velocity, so the trainer negates it and regresses
//! the negated velocity toward `noise − x0` — exactly optimizing the adapter against the function
//! inference will run (the MLX twin folds the negation into its `forward`; same target either way).
//! The timestep fed to the DiT is `1 − σ` (the `current_timestep_normalized` convention) — distinct
//! from Lens (`t`), Krea (`σ`), and Wan (`t·1000`), which is why [`compute_loss_grads`] stays local.
//!
//! **The eager-`Var` simplification** (inherited from the SDXL harness): the adapter factors are
//! storage-sharing `Var`s installed once ([`build_lora_targets`]/[`build_lokr_targets`]); each forward
//! re-reads the current factor storage and `loss.backward()` attributes grads straight to the `Var`s,
//! so the per-step body is forward → backward → clip → step, with no re-install.
//!
//! **Gradient checkpointing** (`config.gradient_checkpointing`, sc-5246 — the candle twin of the MLX
//! trainer's sc-4874 split) routes the backward through [`checkpointed_backward_with_input_grad`]
//! over the DiT's main `layers` stack ([`ZImageTransformer2DModel::main_layer_segments`]), recomputing
//! each layer instead of retaining its activations — numerically the dense grads (the
//! `dense_and_checkpoint_grads_match` gate asserts this), at the cost of one extra forward over the
//! main stack. The pre-main refiner/embedder forward is run *retained*, so those adapters train via
//! ordinary autograd and their grads are stitched in through the recovered `unified`-boundary
//! cotangent (see [`compute_loss_grads`]). On CUDA an OOM is a catchable error (not the uncatchable
//! Mac-unified-memory SIGKILL that forced the MLX work), so this is the lever for higher training
//! resolutions / smaller cards rather than a correctness requirement.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, IndexOp, Tensor, Var};

use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::train::{
    Trainer, TrainerDescriptor, TrainingConfig, TrainingOutput, TrainingProgress, TrainingReport,
    TrainingRequest,
};
use candle_gen::gen_core::{self, Image, LoadSpec, Modality, WeightsSource};
use candle_gen::train::dataset::{bucket_edges, canvas_image_tensor, decode_rgb, image_canvas};
use candle_gen::train::flow_match::{
    self, combine_terms, prepared_subject_mask_weight, run_flow_match_training, step_terms,
    validate_flow_match_request, weighted_velocity_loss, AuxStep, FlowMatchTrainer, SamplePlan,
    StepLosses, StepSample,
};
use candle_gen::train::gradient_checkpoint::checkpointed_backward_with_input_grad;
use candle_gen::train::perceptual::{Parameterization, PerceptualPath};
use candle_gen::train::tae::TinyDecoderSpec;
use candle_gen::{CandleError, Result};
use candle_gen_perceptual::{AuxGeometry, AuxLossContext, DecoderSpec};
use gen_core_tokenizer::TextTokenizer;
use gen_core_train::subject_mask::PreparedSubjectMask;

use crate::common::{AutoEncoderKL, VaeConfig, VaeEncoder};
use candle_transformers::models::z_image::preprocess::prepare_inputs;
use candle_transformers::models::z_image::sampling::postprocess_image;
use candle_transformers::models::z_image::scheduler::{
    calculate_shift, FlowMatchEulerDiscreteScheduler, SchedulerConfig, BASE_IMAGE_SEQ_LEN,
    BASE_SHIFT, MAX_IMAGE_SEQ_LEN, MAX_SHIFT,
};
use candle_transformers::models::z_image::transformer::Config as DitConfig;
use rand::{rngs::StdRng, SeedableRng};

use crate::dit::{ZImageTransformer2DModel, Z_IMAGE_ATTN_TARGETS};
use crate::pipeline::{LATENT_CHANNELS, PATCH_SIZE, SPATIAL_SCALE};
use crate::text_encoder::{TextEncoderConfig, ZImageTextEncoder};

/// Every training canvas side is a multiple of this: one VAE cell (8 px) times the DiT's 2×2 patch.
pub(crate) const CANVAS_STRIDE: u32 = SPATIAL_SCALE * PATCH_SIZE;
/// The longest canvas side the trainer keeps — the family's render cap (`Capabilities::max_size`,
/// 2048 on both Turbo and Base). The RoPE axes (`axes_lens`) reach well past it.
pub(crate) const CANVAS_MAX_SIDE: Option<u32> = Some(2048);
use crate::MODEL_ID;

/// Cap on preview prompts rendered per [`TrainingConfig::sample_every`] cadence (sc-8650) — the
/// candle twin of the MLX sc-5637 cap. Bounds per-cadence preview cost regardless of how many
/// `sample_prompts` the request carries.
const SAMPLE_PROMPT_CAP: usize = 4;

/// Error-message prefix shared by [`validate_flow_match_request`] and the driver's `no usable dataset
/// items` guard.
const LABEL: &str = "z_image trainer";

/// `(x_t, target, timestep)` for one sample at flow-match `σ`: delegates the latent mix
/// (`x_t = (1−σ)·x0 + σ·noise`, `target = noise − x0`) to the shared
/// [`flow_match::build_batch`](candle_gen::train::flow_match::build_batch) and appends Z-Image's
/// timestep convention `1 − σ` (the `current_timestep_normalized` the DiT's `t_embedder` consumes).
fn build_batch(x0: &Tensor, noise: &Tensor, sigma: f32) -> Result<(Tensor, Tensor, f32)> {
    let (x_t, target) = flow_match::build_batch(x0, noise, sigma as f64)?;
    Ok((x_t, target, 1.0 - sigma))
}

/// The step's loss on the (already-negated) velocity `v` (`(1, 16, h, w)`): the flow-match
/// regression toward `target` and — epic 2123 E8, when `aux` plans one — the weighted perceptual
/// term on the model's x0 estimate `x_t − σ·v` (Z-Image's latent is already the decoder's NCHW
/// model-space layout; TAEF1 decodes the normalized latent directly). On an aux-only step the
/// diffusion term is not computed. `aux = None` is exactly the pre-epic-2123 loss.
#[allow(clippy::too_many_arguments)]
fn step_loss(
    v: &Tensor,
    target: &Tensor,
    x_t_f32: &Tensor,
    sigma: f32,
    mask_weight: Option<&Tensor>,
    mae: bool,
    aux: Option<&AuxStep<'_>>,
) -> Result<(Tensor, StepLosses)> {
    let (diffusion_on, aux_on) = step_terms(aux);
    let diffusion = if diffusion_on {
        Some(weighted_velocity_loss(v, target, mask_weight, mae)?)
    } else {
        None
    };
    let aux_term = match aux {
        Some(a) if aux_on => {
            let x0_hat = Parameterization::FlowNoiseMinusX0 { sigma }
                .recover_x0(x_t_f32, &v.to_dtype(DType::F32)?)?;
            a.aux_loss(&x0_hat)?
        }
        _ => None,
    };
    combine_terms(diffusion, aux_term)
}

/// One micro-step's forward+backward over the installed adapter `Var`s: build the noised latent at
/// `sigma`, predict the velocity through the (raw-output) DiT, **negate** it (the Z-Image inference
/// sign convention), regress it toward `noise − x0`, and return the step's [`StepLosses`] + grads
/// keyed by the adapter `Var`s. A free function (not a method) so the parity test can drive it
/// against a tiny DiT.
///
/// `x0`/`noise` are the cached `[1, 16, h, w]` clean latent + the per-step noise (f32); `cap` is the
/// cached `(L, cap_feat_dim)` caption embedding. `prepare_inputs` adds the DiT's singleton frame axis
/// and pads the caption to `SEQ_MULTI_OF` (the same call inference makes), so train and infer feed the
/// DiT the identical tensor surface. `aux` (epic 2123 E8) is the step's planned perceptual step
/// ([`step_loss`]); `sigma` is then the plan's noise level.
///
/// `use_checkpoint` selects the gradient-checkpointed backward over the dense `loss.backward()`. The
/// Z-Image split (mirroring the MLX trainer): the **pre-main** forward
/// ([`forward_pre_main`](ZImageTransformer2DModel::forward_pre_main) — embed + refiners) is run
/// retained, so the refiner/embedder adapters train via ordinary autograd; only the main `layers`
/// stack (the activation-memory bulk) is checkpointed via
/// [`main_layer_segments`](ZImageTransformer2DModel::main_layer_segments) +
/// [`checkpointed_backward_with_input_grad`], recomputing each layer in the backward. The returned
/// boundary cotangent `dL/d unified` is then stitched back through the retained pre-main forward to
/// fold in those adapters' grads. Both paths yield the same grads — the `tests` parity gate
/// (`dense_and_checkpoint_grads_match`) pins this, exactly as the SDXL trainer does.
#[allow(clippy::too_many_arguments)]
fn compute_loss_grads(
    dit: &ZImageTransformer2DModel,
    lora_vars: &[Var],
    x0: &Tensor,
    cap: &Tensor,
    sigma: f32,
    noise: &Tensor,
    mae: bool,
    mask_weight: Option<&Tensor>,
    compute_dtype: DType,
    use_checkpoint: bool,
    aux: Option<&AuxStep<'_>>,
) -> Result<(StepLosses, GradStore)> {
    let device = x0.device();
    let (x_t_f32, target, timestep) = build_batch(x0, noise, sigma)?;
    let x_t = x_t_f32.to_dtype(compute_dtype)?;
    let prepared = dit.training_inputs(&x_t, cap)?;
    let cap_feats = prepared.cap_feats.to_dtype(compute_dtype)?;
    let t = Tensor::from_vec(vec![timestep], (1,), device)?;

    if use_checkpoint {
        // Retain the pre-main forward (refiner/embedder adapters train via ordinary autograd); only
        // the main `layers` stack is checkpointed (each layer recomputed in the backward).
        let (unified, ctx) =
            dit.forward_pre_main(&prepared.latents, &t, &cap_feats, &prepared.cap_mask)?;
        // The final segment's loss breakdown is read back through `parts` (declared before the
        // segments, which borrow it).
        let parts = std::cell::Cell::new(None);
        let target_owned = target.clone();
        let ctx_ref = &ctx;
        let (x_t_ref, parts_ref) = (&x_t_f32, &parts);
        // Seed the checkpointed chain with the detached `unified` boundary, recovering its cotangent.
        let unified_d = unified.detach();
        let (mut grads, input_cot) = if dit.is_block_swapped() {
            let window = dit.host_block_window(device);
            let mut segs = dit.main_layer_segments_windowed(&ctx, &window);
            segs.push(Box::new(move |st: &[Tensor]| {
                let v = dit.velocity_out(&st[0], ctx_ref)?.squeeze(2)?.neg()?;
                let (loss, losses) =
                    step_loss(&v, &target_owned, x_t_ref, sigma, mask_weight, mae, aux)
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                parts_ref.set(Some(losses));
                Ok(vec![loss])
            }));
            let (_, grads, input_cot, _diag) =
                candle_gen::train::block_swap::checkpointed_backward_with_block_swap(
                    &window,
                    &segs,
                    std::slice::from_ref(&unified_d),
                    lora_vars,
                )?;
            (grads, input_cot)
        } else {
            let mut segs = dit.main_layer_segments(&ctx);
            // Final segment: the post-main head + the negated-velocity flow-match regression (+ the
            // planned perceptual term) -> [loss]. (`squeeze(2)` drops the singleton frame axis:
            // (1, 16, 1, h, w) -> (1, 16, h, w).)
            segs.push(Box::new(move |st: &[Tensor]| {
                let v = dit.velocity_out(&st[0], ctx_ref)?.squeeze(2)?.neg()?;
                let (loss, losses) =
                    step_loss(&v, &target_owned, x_t_ref, sigma, mask_weight, mae, aux)
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                parts_ref.set(Some(losses));
                Ok(vec![loss])
            }));
            let (_, grads, input_cot) = checkpointed_backward_with_input_grad(
                &segs,
                std::slice::from_ref(&unified_d),
                lora_vars,
            )?;
            (grads, input_cot)
        };
        let losses = parts.take().ok_or_else(|| {
            CandleError::Msg(format!("{LABEL}: the checkpointed loss segment never ran"))
        })?;

        // Continue the chain rule into the retained pre-main: `s = ⟨unified, dL/d unified⟩` then
        // `s.backward()` delivers the refiner/embedder adapter grads (cotangent is a detached
        // constant). The main-layer grads are already accumulated in `grads`; the two `Var` sets are
        // disjoint (refiner blocks ≠ main blocks), so this is a union, not a sum — but accumulate
        // defensively in case a future layout shares a factor across the boundary.
        let cot = input_cot[0].to_dtype(DType::F32)?;
        let surrogate = (unified.to_dtype(DType::F32)? * cot)?.sum_all()?;
        let pre_grads = surrogate.backward()?;
        for v in lora_vars {
            if let Some(g) = pre_grads.get(v.as_tensor()) {
                let merged = match grads.get(v.as_tensor()) {
                    Some(prev) => (prev + g)?,
                    None => g.clone(),
                };
                grads.insert(v.as_tensor(), merged);
            }
        }
        Ok((losses, grads))
    } else {
        // Dense backward: one monolithic `loss.backward()` retains every layer's activations.
        // Raw DiT velocity, then negated to match the inference pipeline's `noise_pred.neg()`.
        let v = dit
            .forward(&prepared.latents, &t, &cap_feats, &prepared.cap_mask)?
            .squeeze(2)? // drop the singleton frame axis: (1, 16, 1, h, w) -> (1, 16, h, w)
            .neg()?;
        let (loss, losses) = step_loss(&v, &target, &x_t_f32, sigma, mask_weight, mae, aux)?;
        let grads = loss.backward()?;
        Ok((losses, grads))
    }
}

/// Encode the **deterministic latent mean** of a VAE-input image `[1, 3, h, w]` (range
/// `[-1, 1]`) to a clean latent `[1, 16, h/8, w/8]`: run the encoder, take the distribution
/// **mean** (the first channel half, skipping `DiagonalGaussian`'s sampling), then `(mean − shift)·
/// scale` — the same affine `AutoEncoderKL::encode` applies, minus the stochastic draw.
fn vae_encode_mean(encoder: &VaeEncoder, img: &Tensor, shift: f64, scale: f64) -> Result<Tensor> {
    let moments = img.to_dtype(DType::F32)?.apply(encoder)?; // (1, 32, h, w) = [mean; logvar]
    let mean = moments.chunk(2, 1)?[0].clone(); // (1, 16, h, w)
    Ok(((mean - shift)? * scale)?)
}

/// Tokenize `caption` with the Qwen chat template + encode it through the Qwen3 text encoder to the
/// cached conditioning `(L, cap_feat_dim)` at f32 — the exact [`TokenizerConfig`](gen_core_tokenizer::TokenizerConfig) / encoder the
/// inference [`crate::pipeline`] uses (parity), minus the device-dtype cast (caching keeps f32).
fn encode_caption(
    tok: &TextTokenizer,
    te: &ZImageTextEncoder,
    caption: &str,
    device: &Device,
) -> Result<Tensor> {
    let out = tok
        .tokenize(caption)
        .map_err(|e| CandleError::Msg(format!("z_image trainer: tokenize: {e}")))?;
    if out.ids.is_empty() {
        return Err(CandleError::Msg(
            "z_image trainer: empty caption tokenization".into(),
        ));
    }
    let ids: Vec<u32> = out.ids.iter().map(|&i| i as u32).collect();
    let len = ids.len();
    let input_ids = Tensor::from_vec(ids, (1, len), device)?;
    let enc = __model_proof_output!(te.forward(&input_ids))?; // (1, L, 2560)
    Ok(enc.squeeze(0)?.to_dtype(DType::F32)?) // (L, 2560)
}

/// The Z-Image preview-sample render state (sc-8650) — everything [`ZImageTrainer::render_sample`]
/// needs to run the family's CFG-free, guidance-distilled denoise on the **in-progress** trainable
/// DiT, built once in [`ZImageTrainer::cache`] while the text encoder is still resident:
///
///  * `caps` — the per-prompt pre-encoded Qwen3 conditioning, each `(L, 2560)` at f32 (exactly what
///    [`encode_caption`] returns and `prepare_inputs` consumes), 1:1 with [`SamplePlan::prompts`].
///  * `vae` — the resident `AutoEncoderKL` **decoder** (`Arc` as inference holds it); the cache pass
///    loads only the VAE `Encoder`, so the full VAE is loaded here for the preview decode path.
///  * `size` — the preview canvas `(width, height)`: item 0's training canvas at the largest
///    training-bucket edge ([`bucket_edges`]) — a shape the cached latents train at, within the
///    `edge²` area the memory preflight prices — the seeded preview noise + the `mu` shift are
///    shaped at.
pub struct ZImageSampleState {
    caps: Vec<Tensor>,
    vae: Arc<AutoEncoderKL>,
    size: (u32, u32),
}

/// Seeded initial Gaussian latent noise `[1, 16, height/8, width/8]` (f32) for a preview render — the
/// training-side twin of [`crate::pipeline::Pipeline::render`]'s noise init (sc-8650): a
/// fixed-algorithm CPU `StdRng` (sc-3673 launch-portable discipline) seeded by `seed`, built on CPU
/// then moved to `device`, exactly as inference draws its prior.
fn sample_noise_latent((width, height): (u32, u32), seed: u64, device: &Device) -> Result<Tensor> {
    let (lw, lh) = (
        (width / SPATIAL_SCALE) as usize,
        (height / SPATIAL_SCALE) as usize,
    );
    let n = LATENT_CHANNELS * lh * lw;
    let mut rng = StdRng::seed_from_u64(seed);
    let noise = candle_gen::seeded_normal_vec(&mut rng, n);
    Ok(Tensor::from_vec(noise, (1, LATENT_CHANNELS, lh, lw), &Device::Cpu)?.to_device(device)?)
}

/// The post-patchify image sequence length of a `(width, height)` canvas — the length the
/// resolution-dependent `mu` shift is computed from.
fn image_seq_len((width, height): (u32, u32)) -> usize {
    ((width / SPATIAL_SCALE / PATCH_SIZE) * (height / SPATIAL_SCALE / PATCH_SIZE)) as usize
}

/// VAE-decode a final preview latent `[1, 16, 1, h, w]` → RGB8 [`Image`] — the training-side twin of
/// [`crate::pipeline::Pipeline::decode`] (sc-8650): drop the singleton frame axis, `AutoEncoderKL::
/// decode` applies its own `/scaling + shift` un-scale internally and returns `[1, 3, H, W]` in
/// `[-1, 1]`, and `postprocess_image` maps that to `[0, 255]` u8.
fn decode_preview(vae: &AutoEncoderKL, latents: &Tensor) -> Result<Image> {
    // Drop the singleton frame axis: (1, 16, 1, h, w) -> (1, 16, h, w).
    let latents = latents.squeeze(2)?;
    let decoded = vae
        .decode_tiled(
            &latents,
            &candle_gen::gen_core::tiling::TilingConfig::spatial_only(1024, 0),
            None,
        )?
        .to_dtype(DType::F32)?; // (1, 3, H, W) in [-1, 1]
    let img = postprocess_image(&decoded)? // u8 (1, 3, H, W)
        .i(0)?
        .to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!(
            "z_image trainer: preview decode expected 3 channels, got {c}"
        )));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// Build the vendored, trainable DiT from the snapshot `transformer/` safetensors at `dtype`.
fn build_trainable_dit(
    root: &Path,
    device: &Device,
    dtype: DType,
    allow_quantized_base: bool,
    quantize: Option<candle_gen::gen_core::Quant>,
    req: &TrainingRequest,
) -> Result<ZImageTransformer2DModel> {
    let vb = flow_match::component_vb(root, "transformer", device, dtype, LABEL)?;
    let base_is_packed = vb.contains_tensor("layers.0.attention.to_q.scales")
        || vb.contains_tensor("all_x_embedder.2-1.scales")
        || candle_gen::quant::stored_ggml::stored_ggml_vb(&vb, "layers.0.attention.to_q")?
            .is_some()
        || candle_gen::quant::stored_ggml::stored_ggml_vb(&vb, "all_x_embedder.2-1")?.is_some();
    let qlora = gen_core_train::validate_qlora_request(
        LABEL,
        base_is_packed || quantize.is_some(),
        &req.config,
    )
    .map_err(|e| CandleError::Msg(e.to_string()))?;
    if (base_is_packed || quantize.is_some()) && !allow_quantized_base {
        return Err(CandleError::Msg(format!(
            "{LABEL}: packed Q4/Q8 base requires explicit LoadSpec::allow_quantized_base = true (QLoRA opt-in)"
        )));
    }
    if let Some(q) = quantize {
        if !base_is_packed {
            return Err(CandleError::Unsupported(format!(
                "{LABEL}: on-load {q:?} quantization of a dense snapshot is unsupported; \
                 select a prepacked Q4/Q8 tier for QLoRA"
            )));
        }
    }
    // The vendored DiT always runs the materialized math attention (the flash/SDPA paths have no
    // backward); the stock `use_accelerated_attn` knob is irrelevant to it. `z_image_turbo` config.
    if base_is_packed && qlora {
        Ok(ZImageTransformer2DModel::new_qlora(
            &DitConfig::z_image_turbo(),
            vb,
        )?)
    } else {
        Ok(ZImageTransformer2DModel::new(
            &DitConfig::z_image_turbo(),
            vb,
        )?)
    }
}

/// Z-Image's latent family for the shared aux-loss builder (epic 2123 E8): the FLUX.1 16-channel
/// VAE latent (`(mean − shift)·scale`), decoded by TAEF1 (its diffusers config has
/// `scaling_factor 1.0 / shift_factor 0.0`, i.e. it decodes that normalized latent directly).
fn aux_loss_context(device: &Device) -> AuxLossContext<'_> {
    AuxLossContext {
        label: LABEL,
        decoder: taef1_decoder(),
        latent_lpips: Some(gen_core::train::LatentLpipsFamily::Flux),
        device,
    }
}

fn taef1_decoder() -> DecoderSpec {
    DecoderSpec::Tiny {
        name: "TAEF1",
        config: TinyDecoderSpec::taef1(),
    }
}

/// The epic-2123 perceptual path for `cfg`: `None` when no aux loss is enabled (nothing loads).
fn load_perceptual_path(cfg: &TrainingConfig, device: &Device) -> Result<Option<PerceptualPath>> {
    candle_gen_perceptual::build_perceptual_path(cfg, &aux_loss_context(device))
}

/// Extra training memory (bytes) the enabled perceptual losses add for `items` dataset items: the
/// TAEF1 decoder + each loss at the largest bucket edge, plus one cached reference per (item,
/// bucket) entry (epic 2123 E7). `0` when no aux loss is on.
fn perceptual_footprint_bytes(cfg: &TrainingConfig, items: usize) -> u64 {
    let edges = bucket_edges(cfg);
    let edge = edges.iter().copied().max().unwrap_or(0);
    candle_gen_perceptual::perceptual_footprint(
        cfg,
        &taef1_decoder(),
        AuxGeometry::image(edge, items * edges.len()),
    )
}

/// Epic 2123 E7 preflight: when a perceptual loss or the training adapter (sc-25213) is on, the
/// trained DiT's resident weights (its `transformer/` safetensors — the lower bound; no fitted
/// activation model exists for this trainer, so the same base applies checkpointed or dense) plus
/// the training adapter's resident factors plus the aux footprint must fit `budget_bytes`. Both off
/// ⇒ no check (unchanged behavior).
fn aux_memory_preflight(
    root: &Path,
    cfg: &TrainingConfig,
    items: usize,
    budget_bytes: u64,
) -> Result<()> {
    let aux = perceptual_footprint_bytes(cfg, items);
    let adapter = crate::training_adapter::training_adapter_bytes(
        cfg.training_adapter.as_deref(),
        flow_match::parse_compute_dtype(&cfg.train_dtype),
    )?;
    if aux == 0 && adapter == 0 {
        return Ok(());
    }
    let base = flow_match::component_bytes(root, "transformer", LABEL)?;
    flow_match::check_aux_memory(LABEL, base + adapter, aux, budget_bytes)
}

/// Identity + capabilities of the candle Z-Image trainer: LoRA + LoKr, `backend = "candle"`.
pub fn trainer_descriptor() -> TrainerDescriptor {
    TrainerDescriptor {
        id: MODEL_ID,
        family: "z-image",
        backend: "candle",
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: true,
        // sc-10894 lockstep catch-up: gen-core gained `TrainerDescriptor.supports_control` (mirrors
        // mlx-gen-z-image's `false` — the base LoRA/LoKr trainer trains no control branch).
        supports_control: false,
        // Adapter-only: no full base fine-tune path (sc-14056). The shared
        // `validate_full_finetune_request` floor makes a `full_finetune` request a typed reject.
        supports_full_finetune: false,
        max_reference_images: 0,
        // Epic 2123 S2 (sc-24827): weight noise + gradient noise at the adapter optimizer
        // update.
        // sc-2127 (epic 2123): multi-resolution buckets — one cached latent per bucket edge, walked
        // by the shared driver's `BucketSchedule`.
        // sc-24828 (epic 2123): subject-masked loss — a per-bucket weight map cached next to each
        // latent.
        // sc-24830 (epic 2123): depth anchoring through the shared perceptual path (TAEF1 +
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
            // sc-25213: the de-distill training adapter, a frozen residual on every projection it
            // targets for training and switched off for previews (`crate::training_adapter`).
            training_adapter: true,
            ..gen_core::train::TrainingTechniques::ADAPTER_NOISE
        },
    }
}

/// A loaded candle Z-Image trainer. Loading is **lazy** (no file I/O — mirrors the candle SDXL
/// trainer): the heavy VAE / text-encoder / DiT are built inside [`train`](Trainer::train) at the
/// request's compute dtype.
pub struct ZImageTrainer {
    descriptor: TrainerDescriptor,
    root: PathBuf,
    device: Device,
    allow_quantized_base: bool,
    quantize: Option<candle_gen::gen_core::Quant>,
}

/// Construct the (lazy) candle Z-Image trainer from a [`LoadSpec`] whose `weights` is the Z-Image
/// snapshot directory (`tokenizer/ text_encoder/ transformer/ vae/`).
pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    gen_core_train::validate_qlora_load_quant(LABEL, spec)
        .map_err(|e| CandleError::Msg(e.to_string()))?;
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(CandleError::Msg(
                "z_image_turbo trainer expects a snapshot directory (tokenizer/ text_encoder/ \
                 transformer/ vae/), not a single .safetensors file"
                    .into(),
            ))
        }
    };
    Ok(Box::new(ZImageTrainer {
        descriptor: trainer_descriptor(),
        root,
        device: candle_gen::default_device()?,
        allow_quantized_base: spec.allow_quantized_base,
        quantize: spec.quantize,
    }))
}

// `register_trainer!` defines the explicit trainer constant and bridges the crate's rich `Result`
// into `gen_core::Result` via `Into::into`.
candle_gen::register_trainer! {
    pub(crate) const REGISTRATION = trainer_descriptor => load_trainer
}

impl Trainer for ZImageTrainer {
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
        let _ =
            gen_core_train::validate_qlora_request(LABEL, self.quantize.is_some(), &req.config)?;
        validate_flow_match_request(req, LABEL).map_err(Into::into)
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
        // Every other `validate` floor too (control / full fine-tune / edit / flow-match knobs), so
        // a caller that skips `validate` cannot train a request it would refuse.
        self.validate(req)?;
        let policy = candle_gen::train::policy::JobTrainingPolicy::resolve(
            self.descriptor.id,
            self.device.is_cuda(),
            req,
        )?;
        let mut warnings = Vec::new();
        let output = candle_gen::train::policy::with_job_policy(policy, || {
            run_flow_match_training(self, req, on_progress, &mut warnings)
        })?;
        Ok(TrainingReport { output, warnings })
    }
}

impl FlowMatchTrainer for ZImageTrainer {
    type Dit = ZImageTransformer2DModel;
    /// `(x0 latent [1,16,h,w], caption embed (L, 2560), subject-mask loss weight)`, all f32; the
    /// weight (broadcast to the latent shape) is `None` unless subject-masked loss is on (sc-24828).
    type Cached = (Tensor, Tensor, Option<Tensor>);
    type Aux = ();
    /// Preview-sample render state (sc-8650): per-prompt `(L, 2560)` conditioning + the resident VAE
    /// decoder + the training edge. See [`ZImageSampleState`].
    type SampleState = ZImageSampleState;
    const LABEL: &'static str = LABEL;

    fn adapter_host_mut(
        dit: &mut Self::Dit,
    ) -> candle_gen::train::flow_match::TrainAdapterHostRef<'_> {
        candle_gen::train::flow_match::TrainAdapterHostRef::Lora(dit)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn default_targets(&self) -> &'static [&'static str] {
        &Z_IMAGE_ATTN_TARGETS
    }

    /// Epic 2123 E7: with a perceptual loss on, refuse a run whose DiT weights + TAEF1/DA2
    /// footprint exceed the device budget (checkpointed or dense alike).
    fn preflight(&self, req: &TrainingRequest) -> Result<()> {
        aux_memory_preflight(
            &self.root,
            &req.config,
            req.items.len(),
            flow_match::device_training_budget_bytes(&self.device, LABEL),
        )
    }

    fn perceptual_path(
        &self,
        req: &TrainingRequest,
        device: &Device,
    ) -> Result<Option<PerceptualPath>> {
        load_perceptual_path(&req.config, device)
    }

    /// The cached `[1, 16, h, w]` latent is already TAEF1's NCHW model-space input.
    fn reference_latent(&self, cached: &Self::Cached, _aux: &()) -> Result<Tensor> {
        Ok(cached.0.clone())
    }

    fn cache(
        &self,
        req: &TrainingRequest,
        device: &Device,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<(Vec<Self::Cached>, (), SamplePlan<ZImageSampleState>)> {
        // sc-2127: one training edge per resolution bucket (just `[resolution]` when buckets are off);
        // previews render at the largest (epic 2123 E7).
        let edges = bucket_edges(&req.config);
        let edge = edges.iter().copied().max().unwrap_or(0);
        let vae_cfg = VaeConfig::z_image();
        let vae_encoder = VaeEncoder::new(
            &vae_cfg,
            flow_match::component_vb(&self.root, "vae", device, DType::F32, LABEL)?.pp("encoder"),
        )?;
        // F-133 (sc-11190): the trainer's caption encode is parity-critical with inference, so the
        // tokenizer policy lives in one home (`common::tokenizer_config`) — a policy change (sc-8646
        // class) now can't land in inference and silently miss the trainer.
        let tokenizer = crate::common::build_tokenizer_from_base(&self.root, "z_image trainer")?;
        let text_encoder = ZImageTextEncoder::new(
            &TextEncoderConfig::z_image(),
            flow_match::component_vb(&self.root, "text_encoder", device, DType::F32, LABEL)?,
        )?;

        let total = req.items.len() as u32;
        // Item-major over the bucket edges: `cache[item * edges.len() + bucket]` — the layout the
        // driver's `BucketSchedule` indexes (sc-2127).
        let mut cache: Vec<Self::Cached> = Vec::with_capacity(req.items.len() * edges.len());
        // The preview canvas: item 0's training canvas at the largest bucket edge (a shape the run
        // trains at); the square edge only if caching was cancelled before item 0.
        let mut preview_size = (edge, edge);
        for (i, item) in req.items.iter().enumerate() {
            if req.cancel.is_cancelled() {
                break;
            }
            on_progress(TrainingProgress::Caching {
                current: i as u32 + 1,
                total,
            });
            let cap = encode_caption(&tokenizer, &text_encoder, &item.caption, device)?;
            // sc-24828: the item's subject mask is read + checked once, then resampled per bucket
            // onto that bucket's latent grid (`None` when masked loss is off).
            let mask = PreparedSubjectMask::load_if_enabled(
                LABEL,
                item,
                req.config.subject_mask_loss.as_ref(),
            )?;
            // Decoded once, whole; resized onto its aspect-keeping canvas per bucket edge. Every
            // micro-step trains one cached entry (the shared flow-match driver never stacks
            // entries), so entries of different shapes never share a batch.
            let rgb = decode_rgb(&item.image_path)?;
            if i == 0 {
                preview_size = image_canvas(&rgb, edge, CANVAS_STRIDE, CANVAS_MAX_SIDE).size();
            }
            for &edge in &edges {
                let canvas = image_canvas(&rgb, edge, CANVAS_STRIDE, CANVAS_MAX_SIDE);
                let img = canvas_image_tensor(&rgb, &canvas, device)?;
                let x0 = vae_encode_mean(
                    &vae_encoder,
                    &img,
                    vae_cfg.shift_factor,
                    vae_cfg.scaling_factor,
                )?;
                // The mask (same dimensions as the image) takes the image's own source box.
                let mask_weight = prepared_subject_mask_weight(
                    LABEL,
                    mask.as_ref(),
                    |_, _| canvas.crop,
                    x0.dims(),
                    device,
                )?;
                cache.push((x0, cap.clone(), mask_weight));
            }
        }

        // Preview samples (sc-8650): while the text encoder is still resident, pre-encode up to
        // `SAMPLE_PROMPT_CAP` prompts with the SAME `encode_caption` the cache loop uses, and load a
        // resident VAE **decoder** (the cache pass only loaded the `Encoder`). The driver renders these
        // from the in-progress adapter at the `sample_every` cadence. Disabled (no state) when the
        // request opts out, so a non-sampling run loads no decoder and trains exactly as before.
        let cfg = &req.config;
        let sample_plan = if cfg.sample_every == 0 || cfg.sample_prompts.is_empty() {
            SamplePlan::disabled()
        } else {
            let mut prompts = Vec::new();
            let mut caps = Vec::new();
            for prompt in cfg.sample_prompts.iter().take(SAMPLE_PROMPT_CAP) {
                caps.push(encode_caption(&tokenizer, &text_encoder, prompt, device)?);
                prompts.push(prompt.clone());
            }
            // The full `AutoEncoderKL` (encoder + decoder); inference holds it `Arc`-shared.
            let vae = AutoEncoderKL::new(
                &vae_cfg,
                flow_match::component_vb(&self.root, "vae", device, DType::F32, LABEL)?,
            )?;
            SamplePlan {
                prompts,
                state: Some(ZImageSampleState {
                    caps,
                    vae: Arc::new(vae),
                    size: preview_size,
                }),
            }
        };

        // Encoders are dead weight once cached — drop them before the DiT (working set) loads.
        drop(text_encoder);
        drop(vae_encoder);
        Ok((cache, (), sample_plan))
    }

    fn prepare_training(
        &self,
        dit: &mut Self::Dit,
        cache: &mut [Self::Cached],
        _aux: &mut Self::Aux,
        req: &TrainingRequest,
        device: &Device,
    ) -> Result<()> {
        #[cfg(feature = "model-inference-proof")]
        if candle_gen::train::comparison::active_stage().is_some() {
            candle_gen::train::comparison::record_initialization(&serde_json::json!({
                "owner": "z-image-actual-raw-cache",
                "entries": cache.iter().map(|(latent, caption, _)| serde_json::json!({"latent":latent.dims(),"caption":caption.dims(),"video_frames":1,"audio_mode":"none"})).collect::<Vec<_>>()
            }));
        }
        let budget = flow_match::device_training_budget_bytes(device, LABEL);
        let plan = dit.plan_block_residency(&req.config, Some(budget))?;
        if req.config.gradient_checkpointing && plan.is_streamed() {
            let offloaded = dit.offload_blocks_for_training(device)?;
            eprintln!(
                "z_image training: 1-block-window streaming enabled ({offloaded} main layers on host; peak weights {} MiB vs resident {} MiB)",
                plan.peak_device_weight_bytes / (1024 * 1024),
                plan.resident_estimated_device_bytes / (1024 * 1024),
            );
        } else {
            dit.prepare_training_projections()?;
        }
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(());
        }
        let dtype = flow_match::parse_compute_dtype(&req.config.train_dtype);
        let mut captions = std::collections::HashMap::<_, Tensor>::new();
        for (x0, caption, _) in cache {
            let id = caption.id();
            *caption = match captions.get(&id) {
                Some(projected) => projected.clone(),
                None => {
                    let projected = dit.prepare_training_caption(x0, caption, dtype)?;
                    captions.insert(id, projected.clone());
                    projected
                }
            };
            dit.prepare_training_bucket(x0, caption)?;
        }
        Ok(())
    }

    fn build_dit(
        &self,
        req: &TrainingRequest,
        device: &Device,
    ) -> Result<ZImageTransformer2DModel> {
        let dtype = flow_match::parse_compute_dtype(&req.config.train_dtype);
        let mut dit = build_trainable_dit(
            &self.root,
            device,
            dtype,
            self.allow_quantized_base,
            self.quantize,
            req,
        )?;
        // sc-25213: the training adapter rides every projection it targets as a frozen residual for
        // the training forward/backward (off for previews, see `render_sample`). None ⇒ untouched.
        if let Some(file) = &req.config.training_adapter {
            crate::training_adapter::install_training_adapter(&mut dit, file, dtype, device)?;
        }
        Ok(dit)
    }

    fn micro_step(
        &self,
        dit: &ZImageTransformer2DModel,
        vars: &[Var],
        cached: &Self::Cached,
        _aux: &(),
        cfg: &TrainingConfig,
        step: u32,
        sample: StepSample<'_>,
        device: &Device,
    ) -> Result<(f32, GradStore)> {
        let (x0, cap, mask_weight) = cached;
        let mut sigma = flow_match::sample_unit_timestep(
            &cfg.timestep_type,
            &cfg.timestep_bias,
            flow_match::timestep_seed(cfg.seed, step),
        );
        let noise =
            flow_match::sample_noise(x0.dims(), flow_match::noise_seed(cfg.seed, step), device)?;
        // Epic 2123 E8: plan the step on the sampled σ (Z-Image's σ is the `[0, 1]` noise level,
        // 1 = pure noise); an aux-only step trains at σ remapped into the loss window.
        let aux = sample.plan(sigma)?;
        if let Some(a) = &aux {
            sigma = a.noise_level();
        }
        let (losses, grads) = compute_loss_grads(
            dit,
            vars,
            x0,
            cap,
            sigma,
            &noise,
            flow_match::is_mae(cfg),
            mask_weight.as_ref(),
            flow_match::parse_compute_dtype(&cfg.train_dtype),
            cfg.gradient_checkpointing,
            aux.as_ref(),
        )?;
        Ok((losses.total, grads))
    }

    /// Render preview prompt `index` from the **in-progress** trainable DiT (sc-8650). Mirrors the
    /// Z-Image inference denoise ([`crate::pipeline::Pipeline::render`]) on the trainable
    /// [`ZImageTransformer2DModel`] (adapters live as eager `Var`s, so its plain `forward` runs the
    /// partially-trained LoRA): seed the latent prior, drive the distilled flow-match Euler schedule
    /// with `set_timesteps(steps, Some(mu))` (the speckle-free arm), and step with the **Z-Image sign
    /// convention** — the DiT is fed the `1 − σ` timestep ([`TimestepConvention::OneMinusSigma`]) and
    /// its predicted velocity is **negated** before the Euler step, exactly as inference does. Z-Image-
    /// Turbo is guidance-distilled (CFG-free), so `cfg.sample_guidance_scale` is ignored. Best-effort:
    /// any error here is logged + skipped by the driver, never aborting the run.
    fn render_sample(
        &self,
        dit: &ZImageTransformer2DModel,
        state: &ZImageSampleState,
        index: usize,
        cfg: &TrainingConfig,
        seed: u64,
    ) -> Result<Image> {
        // sc-25213: previews render as the user will see the LoRA — on the bare distilled base — so
        // the training adapter's residual is switched off for the render and back on afterwards,
        // whether or not the render succeeded. A no-op without one.
        crate::training_adapter::set_training_adapter_pass(
            dit,
            crate::training_adapter::PREVIEW_PASS,
        );
        let image = render_preview(self.device(), dit, state, index, cfg, seed);
        crate::training_adapter::set_training_adapter_pass(
            dit,
            crate::training_adapter::TRAIN_PASS,
        );
        image
    }
}

/// The preview denoise + decode behind [`FlowMatchTrainer::render_sample`] (sc-8650), on whatever
/// residual pass the caller selected.
fn render_preview(
    device: &Device,
    dit: &ZImageTransformer2DModel,
    state: &ZImageSampleState,
    index: usize,
    cfg: &TrainingConfig,
    seed: u64,
) -> Result<Image> {
    let cap = state.caps.get(index).ok_or_else(|| {
        CandleError::Msg(format!(
            "z_image trainer: preview prompt index {index} out of range"
        ))
    })?;
    let steps = (cfg.sample_steps as usize).max(1);
    // The DiT is built at the bf16 compute dtype (`build_dit`); the inference forward does NOT cast
    // its inputs (unlike Krea's), so feed bf16 latents + conditioning — exactly as `compute_loss_grads`
    // does (`x_t`/`cap_feats` → `compute_dtype`) — or the first matmul hits an F32×BF16 mismatch.
    let compute_dtype = flow_match::parse_compute_dtype(&cfg.train_dtype);

    // Seeded launch-portable prior at the preview canvas (item 0's training canvas). `prepare_inputs`
    // pads `cap` to SEQ_MULTI_OF (+ mask) and adds the singleton frame axis to the latents →
    // (1, 16, 1, h/8, w/8) — the exact tensor surface train + infer feed the DiT.
    let noise = sample_noise_latent(state.size, seed, device)?;
    let prepared = prepare_inputs(&noise, std::slice::from_ref(cap), device)?;
    let cap_feats = prepared.cap_feats.to_dtype(compute_dtype)?;
    let cap_mask = prepared.cap_mask;

    // Distilled flow-match Euler schedule — pass `Some(mu)` (the resolution-dependent shift) so the
    // σ table stays consistent with the `1 − σ` conditioning (the `None` arm desyncs them and
    // speckles; see `pipeline::Pipeline::render`). `mu` is derived from the post-patchify seq len.
    let mu = calculate_shift(
        image_seq_len(state.size),
        BASE_IMAGE_SEQ_LEN,
        MAX_IMAGE_SEQ_LEN,
        BASE_SHIFT,
        MAX_SHIFT,
    );
    let mut scheduler = FlowMatchEulerDiscreteScheduler::new(SchedulerConfig::z_image_turbo());
    scheduler.set_timesteps(steps, Some(mu));
    // `TrainingConfig` carries no sampler/scheduler knob — preview uses the native distilled σ table
    // verbatim (`None` ⇒ the scheduler's own schedule) and the default `euler` sampler (the N1 no-op
    // = the legacy Euler step), exactly the Z-Image inference default.
    let native: Vec<f32> = scheduler.sigmas.iter().map(|&s| s as f32).collect();
    let sigmas = candle_gen::resolve_flow_schedule(None, 0.0, steps, &native);

    // A preview never honors mid-denoise cancel; a fresh never-cancelled token suffices.
    let nocancel = CancelFlag::new();
    let latents = candle_gen::run_flow_sampler(
        None,
        TimestepConvention::OneMinusSigma,
        &sigmas,
        prepared.latents.to_dtype(compute_dtype)?,
        seed,
        &nocancel,
        &mut |_| {},
        None,
        |latents, t| -> Result<Tensor> {
            // `t` is the `1 − σ` conditioning the DiT embeds; the raw velocity is NEGATED to match
            // inference's `noise_pred.neg()` (the Z-Image sign convention).
            let t_tensor = Tensor::from_vec(vec![t], (1,), device)?;
            let velocity = if dit.is_block_swapped() {
                dit.forward_windowed(latents, &t_tensor, &cap_feats, &cap_mask)?
                    .neg()?
            } else {
                dit.forward(latents, &t_tensor, &cap_feats, &cap_mask)?
                    .neg()?
            };
            Ok(velocity)
        },
    )?;

    // The denoise ran in `compute_dtype`; the resident VAE is F32 → cast back before decode.
    decode_preview(&state.vae, &latents.to_dtype(DType::F32)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::train::lora::build_lora_targets;
    use candle_gen::train::optim::{clip_grad_norm, TrainOptimizer};
    use candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::z_image::transformer::Config;

    #[test]
    fn production_profile_binds_exact_cuda_descriptor() {
        use candle_gen::gen_core::runtime::CancelFlag;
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

    /// The smallest valid Z-Image DiT (head_dim locked to 128 by `axes_dims`), 1 main layer + 1
    /// refiner each, tiny caption dim — exercises the real flow-match forward + backward on CPU.
    fn tiny_dit(vb: VarBuilder) -> (ZImageTransformer2DModel, Config) {
        let mut cfg = Config::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 1;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        let model = ZImageTransformer2DModel::new(&cfg, vb).unwrap();
        (model, cfg)
    }

    fn tiny_dit_layers(vb: VarBuilder, n_layers: usize) -> (ZImageTransformer2DModel, Config) {
        let mut cfg = Config::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = n_layers;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        let model = ZImageTransformer2DModel::new(&cfg, vb).unwrap();
        (model, cfg)
    }

    /// SW-7433 AC2: Z-Image residency planner selects Resident when budget fits all main layers +
    /// trunk (including refiners), and Streamed1Block (1 block + trunk) under tight budget.
    #[test]
    fn block_residency_planner_accounts_for_z_image_1_block_plus_trunk() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let (dit, _cfg) = tiny_dit_layers(vb, 2);
        let trunk = dit.trunk_weight_bytes();
        let blocks = dit.main_layer_weight_bytes();
        let max_blk = *blocks.iter().max().unwrap();
        let all_blks: u64 = blocks.iter().sum();
        assert_eq!(dit.main_layer_count(), 2);
        assert!(max_blk > 0 && all_blks > max_blk);

        let cfg = TrainingConfig {
            gradient_checkpointing: true,
            ..Default::default()
        };
        let resident = dit
            .plan_block_residency(&cfg, Some(trunk + all_blks + 1024))
            .unwrap();
        assert!(!resident.is_streamed());
        assert_eq!(resident.peak_device_weight_bytes, trunk + all_blks);

        let streamed = dit
            .plan_block_residency(&cfg, Some(trunk + max_blk + 1))
            .unwrap();
        assert!(streamed.is_streamed());
        assert_eq!(streamed.peak_device_weight_bytes, trunk + max_blk);
        assert_eq!(streamed.window_blocks, 1);
    }

    /// SW-7433 AC1: 1-block-window streaming over Z-Image main layers matches resident checkpointed
    /// loss and adapter gradients across BOTH main-layer AND pre-main refiner adapters.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn streamed_1_block_matches_resident_checkpointed_grads() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let (_fixture, cfg) = tiny_dit_layers(vb, 2);
        let weights = vm
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, value)| (name.clone(), value.as_tensor().detach()))
            .collect();
        let (mut dit, _) = tiny_dit_layers(VarBuilder::from_tensors(weights, DType::F32, &dev), 2);
        let suffixes: Vec<String> = Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let set = build_lora_targets(&mut dit, &suffixes, 4, 8.0, 7, &dev).unwrap();
        for (idx, v) in set.vars.iter().enumerate() {
            let n: usize = v.as_tensor().dims().iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|j| (((idx * 29 + j * 11) % 19) as f32 - 9.0) * 0.01)
                .collect();
            v.set(&Tensor::from_vec(vals, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        let x0 = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();

        let (loss_res, g_res) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            true,
        )
        .unwrap();

        let offloaded = dit.offload_blocks_for_training(&dev).unwrap();
        assert_eq!(offloaded, 2);
        let (loss_stream, g_stream) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            true,
        )
        .unwrap();

        assert!(
            (loss_res - loss_stream).abs() < 1e-5,
            "z-image loss parity: resident={loss_res} streamed={loss_stream}"
        );
        for (idx, v) in set.vars.iter().enumerate() {
            let diff = (g_res.get(v.as_tensor()).unwrap() - g_stream.get(v.as_tensor()).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                diff < 1e-5,
                "z-image streamed vs resident grad mismatch on var {idx}: {diff}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED training::tests::streamed_1_block_matches_resident_checkpointed_grads"
        );
    }

    /// The pre-epic-2123 call shape (no perceptual step) for the legacy tests.
    #[allow(clippy::too_many_arguments)]
    fn compute_loss_grads(
        dit: &ZImageTransformer2DModel,
        lora_vars: &[Var],
        x0: &Tensor,
        cap: &Tensor,
        sigma: f32,
        noise: &Tensor,
        mae: bool,
        mask_weight: Option<&Tensor>,
        compute_dtype: DType,
        use_checkpoint: bool,
    ) -> Result<(f32, GradStore)> {
        super::compute_loss_grads(
            dit,
            lora_vars,
            x0,
            cap,
            sigma,
            noise,
            mae,
            mask_weight,
            compute_dtype,
            use_checkpoint,
            None,
        )
        .map(|(l, g)| (l.total, g))
    }

    /// `build_batch`: `x_t = (1−σ)x0 + σ·noise`, `target = noise − x0`, `timestep = 1−σ` (the Z-Image
    /// convention layered over the shared `flow_match::build_batch`).
    /// The captioned-item canvas keeps the source aspect on the DiT's 16 px grid (no square crop,
    /// no upscale), and the preview noise + `mu` sequence length follow a non-square canvas.
    /// Pure arithmetic.
    #[test]
    fn a_portrait_trains_and_previews_on_its_own_aspect_canvas() {
        assert_eq!(CANVAS_STRIDE, 16);
        let c = gen_core_train::canvas::training_canvas(
            (1365, 2048),
            1024,
            CANVAS_STRIDE,
            CANVAS_MAX_SIDE,
        );
        assert_eq!(
            c.crop,
            gen_core_train::subject_mask::CropBox::full(1365, 2048)
        );
        assert_eq!(c.size(), (832, 1248));
        assert!(c.area() <= 1024 * 1024);
        assert_eq!(
            gen_core_train::canvas::training_canvas(
                (1365, 2048),
                2048,
                CANVAS_STRIDE,
                CANVAS_MAX_SIDE
            )
            .size(),
            (1360, 2048)
        );
        let noise = sample_noise_latent((1360, 2048), 7, &Device::Cpu).unwrap();
        assert_eq!(noise.dims(), &[1, LATENT_CHANNELS, 256, 170]);
        assert_eq!(image_seq_len((1360, 2048)), 128 * 85);
        assert_eq!(image_seq_len((1024, 1024)), 64 * 64);
    }

    #[test]
    fn build_batch_math() {
        let dev = Device::Cpu;
        let x0 = Tensor::from_vec(vec![2.0f32, 4.0], (1, 2), &dev).unwrap();
        let noise = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2), &dev).unwrap();
        let (x_t, target, timestep) = build_batch(&x0, &noise, 0.25).unwrap();
        // x_t = 0.75·[2,4] + 0.25·[1,0] = [1.75, 3.0]; target = [1-2, 0-4] = [-1, -4]; t = 0.75.
        assert_eq!(x_t.to_vec2::<f32>().unwrap(), vec![vec![1.75, 3.0]]);
        assert_eq!(target.to_vec2::<f32>().unwrap(), vec![vec![-1.0, -4.0]]);
        assert!((timestep - 0.75).abs() < 1e-6);
    }

    /// The keystone training gate: a real flow-match forward+backward over the tiny DiT with nonzero
    /// LoRA factors yields a finite loss and a gradient on **every** adapter `Var` (backprop reaches
    /// the LoRA seam through the negated-velocity loss).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn backward_reaches_lora_factors() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let (mut dit, cfg) = tiny_dit(vb);
        let suffixes: Vec<String> = Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let set = build_lora_targets(&mut dit, &suffixes, 4, 8.0, 7, &dev).unwrap();
        // Move B off zero so both A and B grads are nonzero (a no-op-init adapter zeros A's grad).
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }

        let x0 = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();

        let (loss, grads) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        assert!(loss.is_finite(), "loss must be finite, got {loss}");
        for (i, v) in set.vars.iter().enumerate() {
            let g = grads
                .get(v.as_tensor())
                .unwrap_or_else(|| panic!("adapter var {i} has no gradient"));
            assert!(
                g.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite()),
                "var {i} gradient has non-finite entries"
            );
        }
        // Sanity: the LoRA set covers every attention projection in the 1 refiner ×2 + 1 layer.
        let expected_targets = 4 * (cfg.n_refiner_layers * 2 + cfg.n_layers);
        assert_eq!(
            set.vars.len(),
            expected_targets * 2,
            "two factors per target"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::backward_reaches_lora_factors");
    }

    /// The correctness gate for the `gradient_checkpointing` lever: the checkpointed backward must
    /// reproduce the dense `loss.backward()` grads (mod float reassociation) over the tiny DiT with
    /// nonzero LoRA factors. The tiny config adapts BOTH refiner and main-layer blocks, so this
    /// comparison spans the two distinct checkpoint paths — the **retained** pre-main refiner/embedder
    /// adapters (grads stitched in through the recovered `unified`-boundary cotangent) AND the
    /// **checkpointed** main `layers` (grads from the segmented VJP). A break in either path surfaces
    /// here as a missing or mismatched grad. Mirrors the SDXL trainer's `dense_and_checkpoint_grads_match`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn dense_and_checkpoint_grads_match() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let (_fixture, cfg) = tiny_dit(vb);
        let weights = vm
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, value)| (name.clone(), value.as_tensor().detach()))
            .collect();
        let (mut dit, _) = tiny_dit(VarBuilder::from_tensors(weights, DType::F32, &dev));
        let suffixes: Vec<String> = Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let set = build_lora_targets(&mut dit, &suffixes, 4, 8.0, 7, &dev).unwrap();
        // Move B off zero so both A and B grads are nonzero (a no-op-init adapter zeros A's grad).
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        // Every projection in both refiner blocks AND the main layer is adapted, so the per-var
        // comparison below necessarily spans the retained (refiner) and checkpointed (main) paths.
        let expected_targets = 4 * (cfg.n_refiner_layers * 2 + cfg.n_layers);
        assert_eq!(
            set.vars.len(),
            expected_targets * 2,
            "two factors per target"
        );

        let x0 = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();

        let (loss_ref, g_ref) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        dit.prepare_training_projections().unwrap();
        let cap = dit.prepare_training_caption(&x0, &cap, DType::F32).unwrap();
        dit.prepare_training_bucket(&x0, &cap).unwrap();
        let inputs = dit.training_inputs(&x0, &cap).unwrap();
        assert_eq!(
            inputs.cap_feats.id(),
            cap.id(),
            "reuse only the frozen pre-refiner caption"
        );
        let (loss_d, g_d) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        let (loss_c, g_c) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            true,
        )
        .unwrap();

        assert!(
            (loss_ref - loss_d).abs() < 1e-4,
            "prepared/fused loss {loss_ref} vs {loss_d}"
        );
        assert!(
            (loss_d - loss_c).abs() < 1e-4,
            "loss: dense {loss_d} vs checkpoint {loss_c}"
        );
        let grad_vec = |g: &GradStore, v: &Var| {
            g.get(v.as_tensor())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let mut saw_nonzero = false;
        for (idx, v) in set.vars.iter().enumerate() {
            assert!(
                g_d.get(v.as_tensor()).is_some() && g_c.get(v.as_tensor()).is_some(),
                "var {idx} missing a gradient (dense or checkpoint)"
            );
            let reference = grad_vec(&g_ref, v);
            let a = grad_vec(&g_d, v);
            let b = grad_vec(&g_c, v);
            assert_eq!(a.len(), b.len());
            for (reference, packed) in reference.iter().zip(&a) {
                assert!(
                    (reference - packed).abs() < 1e-4,
                    "prepared/fused adapter grad {idx}: {reference} vs {packed}"
                );
            }
            for (x, y) in a.iter().zip(b.iter()) {
                assert!(
                    (x - y).abs() < 1e-4,
                    "grad mismatch for var {idx} (dense {x} vs checkpoint {y})"
                );
                if x.abs() > 1e-6 {
                    saw_nonzero = true;
                }
            }
        }
        assert!(saw_nonzero, "expected nonzero adapter grads to compare");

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
        let (mut dit, cfg) = tiny_dit(vb);
        let suffixes: Vec<String> = Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let set = build_lora_targets(&mut dit, &suffixes, 4, 8.0, 7, &dev).unwrap();
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        let shape = [1usize, cfg.in_channels, 4, 4];
        let x0 = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, &shape, &dev).unwrap();
        let map = |w: &[f32]| flow_match::subject_mask_weight(w, 4, 4, &shape, &dev).unwrap();
        let run = |weight: Option<&Tensor>, ckpt: bool| {
            compute_loss_grads(
                &dit,
                &set.vars,
                &x0,
                &cap,
                0.5,
                &noise,
                false,
                weight,
                DType::F32,
                ckpt,
            )
            .unwrap()
        };
        let (plain, _) = run(None, false);
        let ones = map(&[1.0; 16]);
        assert!((run(Some(&ones), false).0 - plain).abs() < 1e-6);
        let zeros = map(&[0.0; 16]);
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
        let half: Vec<f32> = (0..16).map(|i| if i % 4 < 2 { 1.0 } else { 0.0 }).collect();
        let half = map(&half);
        let (dense, _) = run(Some(&half), false);
        let (ckpt, _) = run(Some(&half), true);
        assert!(dense > 0.0 && dense < plain, "{dense} vs {plain}");
        assert!(
            (dense - ckpt).abs() < 1e-4,
            "dense {dense} vs checkpoint {ckpt}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::subject_mask_weight_reaches_both_backward_paths");
    }

    /// One optimizer step over the tiny DiT lowers (or holds) the loss on the same fixed batch — the
    /// step actually descends the flow-match objective, end to end through the harness.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn one_optimizer_step_descends() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let (mut dit, cfg) = tiny_dit(vb);
        let suffixes: Vec<String> = Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let set = build_lora_targets(&mut dit, &suffixes, 4, 8.0, 7, &dev).unwrap();
        for v in &set.vars {
            v.set(&Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        let x0 = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();

        let mut opt = TrainOptimizer::from_config("adamw", set.vars.clone(), 1e-2, 0.0).unwrap();
        let (loss0, grads) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        // A few steps on the same batch should reduce the loss (over-fit a single sample).
        let mut grads = grads;
        for _ in 0..5 {
            clip_grad_norm(&mut grads, &set.vars, 1.0).unwrap();
            opt.step(&grads).unwrap();
            let (_l, g) = compute_loss_grads(
                &dit,
                &set.vars,
                &x0,
                &cap,
                0.5,
                &noise,
                false,
                None,
                DType::F32,
                false,
            )
            .unwrap();
            grads = g;
        }
        let (loss1, _) = compute_loss_grads(
            &dit,
            &set.vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            false,
        )
        .unwrap();
        assert!(
            loss1 < loss0,
            "5 steps on a fixed batch should lower the loss: {loss0} -> {loss1}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::one_optimizer_step_descends");
    }

    /// The trainer resolves through the explicit family registry as the candle
    /// Z-Image trainer; `load_trainer` is lazy, so a nonexistent weights dir still resolves.
    #[test]
    fn trainer_registers_and_resolves_as_candle() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let t = crate::provider_registry()
            .unwrap()
            .load_trainer("z_image_turbo", &spec)
            .expect("candle z-image trainer is registered");
        assert_eq!(t.descriptor().id, "z_image_turbo");
        assert_eq!(t.descriptor().backend, "candle");
        assert!(t.descriptor().supports_lora);
        assert!(t.descriptor().supports_lokr);
        assert!(t.descriptor().techniques.resolution_buckets);
    }

    /// `validate` rejects an empty dataset, zero rank/steps, an unsupported optimizer, and an
    /// unrecognized timestep/loss knob — before any load (now via the shared
    /// `flow_match::validate_flow_match_request`).
    #[test]
    fn validate_rejects_bad_requests() {
        use candle_gen::gen_core::runtime::CancelFlag;
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let t = crate::provider_registry()
            .unwrap()
            .load_trainer("z_image_turbo", &spec)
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

        let bad = |mutate: &dyn Fn(&mut TrainingRequest)| {
            let mut r = base.clone();
            mutate(&mut r);
            assert!(t.validate(&r).is_err());
        };
        bad(&|r| r.items.clear());
        bad(&|r| r.config.rank = 0);
        bad(&|r| r.config.steps = 0);
        bad(&|r| r.config.optimizer = "lion".into());
        bad(&|r| r.config.timestep_type = "bogus".into());
        bad(&|r| r.config.timestep_bias = "bogus".into());
        bad(&|r| r.config.loss_type = "huber".into());
        // A `_`/case-normalized spelling of a recognized value is accepted.
        let mut ok = base.clone();
        ok.config.timestep_type = "Weighted".into();
        ok.config.timestep_bias = "high-noise".into();
        assert!(t.validate(&ok).is_ok());
    }

    /// Epic 2123 depth anchoring (sc-24830) on the candle Z-Image trainer: the tiny DiT + a
    /// random-init tiny TAEF1-shaped decoder + tiny DA2, driven through the real step.
    mod depth_anchoring {
        use super::*;
        use candle_gen::gen_core::train::{AuxLossSchedule, DepthModelSize};
        use candle_gen::train::flow_match::AuxDriver;

        /// Alternate every 2nd window, aux window [0.6, 0.9] so the remap is observable.
        fn schedule() -> AuxLossSchedule {
            AuxLossSchedule {
                weight: 0.5,
                t_min: 0.6,
                t_max: 0.9,
                every_n: 2,
            }
        }

        struct Fixture {
            dit: ZImageTransformer2DModel,
            vars: Vec<Var>,
            x0: Tensor,
            cap: Tensor,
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
            let mut rng = StdRng::seed_from_u64(0x5a1e_2123);
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let (mut dit, cfg) = tiny_dit(vb);
            reseed_varmap(&vm, &mut rng);
            let suffixes: Vec<String> =
                Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
            let set = build_lora_targets(&mut dit, &suffixes, 4, 8.0, 7, &dev).unwrap();
            for v in &set.vars {
                v.set(&randn_seeded(&mut rng, 0.02, v.as_tensor().dims()))
                    .unwrap();
            }
            let shape = [1, cfg.in_channels, 4, 4];
            Fixture {
                dit,
                vars: set.vars,
                x0: randn_seeded(&mut rng, 1.0, &shape),
                cap: randn_seeded(&mut rng, 1.0, &[3, cfg.cap_feat_dim]),
                noise: randn_seeded(&mut rng, 1.0, &shape),
            }
        }

        /// A one-item, one-bucket aux driver over the fixture latent: step 1 is a diffusion step,
        /// step 2 (the item's 2nd window) is aux-only.
        fn driver(f: &Fixture) -> (AuxDriver, gen_core::BucketSchedule) {
            let path =
                candle_gen_perceptual::testing::tiny_depth_path(16, schedule(), &Device::Cpu)
                    .unwrap();
            let sched = gen_core::BucketSchedule::new(1, &[], 3);
            let x0 = f.x0.clone();
            let d = AuxDriver::prepare(path, 1, |_| Ok(x0.clone()), &sched, 1, &Default::default())
                .unwrap();
            (d, sched)
        }

        fn run(
            f: &Fixture,
            sigma: f32,
            ckpt: bool,
            aux: Option<&AuxStep<'_>>,
        ) -> (StepLosses, GradStore) {
            super::super::compute_loss_grads(
                &f.dit,
                &f.vars,
                &f.x0,
                &f.cap,
                sigma,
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

        /// (a) An aux-only step on both backward paths: no diffusion term, total == aux, and the
        /// LoRA B factors get a nonzero finite gradient. (b) The diffusion step carries no aux
        /// term. Mutations: compute the diffusion term unconditionally in `step_loss` ⇒ (a) red;
        /// pass `None` as `aux` in the checkpointed segment ⇒ ckpt (a) red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_only_step_trains_the_adapter_through_depth_alone() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let s1 = d.sample(1, &sched).plan(0.5).unwrap().unwrap();
            assert!(s1.diffusion() && !s1.has_aux());
            for ckpt in [false, true] {
                let (l, _) = run(&f, 0.5, ckpt, Some(&s1));
                assert!(
                    l.diffusion.is_some() && l.aux.is_none(),
                    "ckpt={ckpt}: {l:?}"
                );
                assert_eq!(l.total, l.diffusion.unwrap());
            }
            let s2 = d.sample(2, &sched).plan(0.5).unwrap().unwrap();
            assert!(!s2.diffusion() && s2.has_aux());
            let t = s2.noise_level();
            assert!((0.6..=0.9).contains(&t), "remapped into the window: {t}");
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

        /// The aux term is the depth loss of THE trainer's x0 estimate: recomputed independently from
        /// the model output with the trainer's parameterisation, it matches the step's aux bits.
        /// Mutation: swap the parameterisation in `step_loss` (e.g. `FlowX0MinusNoise`) ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn aux_term_is_the_depth_loss_of_the_recovered_x0() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let _ = d.sample(1, &sched);
            let s2 = d.sample(2, &sched).plan(0.5).unwrap().unwrap();
            let sigma = s2.noise_level();
            let (l, _) = run(&f, sigma, false, Some(&s2));
            let (x_t, _, timestep) = build_batch(&f.x0, &f.noise, sigma).unwrap();
            let prepared =
                prepare_inputs(&x_t, std::slice::from_ref(&f.cap), &Device::Cpu).unwrap();
            let t = Tensor::from_vec(vec![timestep], (1,), &Device::Cpu).unwrap();
            let v = f
                .dit
                .forward(
                    &prepared.latents,
                    &t,
                    &prepared.cap_feats,
                    &prepared.cap_mask,
                )
                .unwrap()
                .squeeze(2)
                .unwrap()
                .neg()
                .unwrap();
            let x0 = (&x_t - (v * sigma as f64).unwrap()).unwrap();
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

        /// (c) Depth off is bit-identical to the pre-epic-2123 dense step (reproduced here
        /// verbatim): loss and every gradient. Mutation: route the `None` case through a scaled
        /// combine (e.g. `diffusion * 1.0000001`) ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn depth_off_is_bit_identical_to_the_legacy_step() {
            let f = fixture();
            let (l, g) = run(&f, 0.5, false, None);
            assert_eq!((l.diffusion, l.aux), (Some(l.total), None));
            // The legacy body.
            let (x_t, target, timestep) = build_batch(&f.x0, &f.noise, 0.5).unwrap();
            let prepared =
                prepare_inputs(&x_t, std::slice::from_ref(&f.cap), &Device::Cpu).unwrap();
            let t = Tensor::from_vec(vec![timestep], (1,), &Device::Cpu).unwrap();
            let v = f
                .dit
                .forward(
                    &prepared.latents,
                    &t,
                    &prepared.cap_feats,
                    &prepared.cap_mask,
                )
                .unwrap()
                .squeeze(2)
                .unwrap()
                .neg()
                .unwrap();
            let loss = weighted_velocity_loss(&v, &target, None, false).unwrap();
            let legacy = loss.to_scalar::<f32>().unwrap();
            let lg = loss.backward().unwrap();
            assert_eq!(l.total.to_bits(), legacy.to_bits());
            for v in &f.vars {
                assert_eq!(grad_bits(&g, v), grad_bits(&lg, v));
            }

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::depth_off_is_bit_identical_to_the_legacy_step");
        }

        /// The trainer's `micro_step` trains an aux-only step at the plan's REMAPPED σ (not the
        /// sampled one). Mutation: drop `sigma = a.noise_level()` ⇒ red.
        #[test]
        #[ignore = "model inference; explicit model workflow only"]
        fn micro_step_trains_at_the_planned_noise_level() {
            let f = fixture();
            let (mut d, sched) = driver(&f);
            let trainer = ZImageTrainer {
                descriptor: trainer_descriptor(),
                root: PathBuf::from("/nonexistent"),
                device: Device::Cpu,
                allow_quantized_base: false,
                quantize: None,
            };
            let cfg = TrainingConfig {
                train_dtype: "f32".into(),
                ..TrainingConfig::default()
            };
            let cached = (f.x0.clone(), f.cap.clone(), None);
            // Step 1 builds the alternation phase; step 2 is aux-only.
            let _ = d.sample(1, &sched);
            let sample = d.sample(2, &sched);
            let raw = flow_match::sample_unit_timestep(
                &cfg.timestep_type,
                &cfg.timestep_bias,
                flow_match::timestep_seed(cfg.seed, 2),
            );
            let planned = sample.plan(raw).unwrap().unwrap();
            assert!(!planned.diffusion());
            let noise = flow_match::sample_noise(
                f.x0.dims(),
                flow_match::noise_seed(cfg.seed, 2),
                &Device::Cpu,
            )
            .unwrap();
            let expect = super::super::compute_loss_grads(
                &f.dit,
                &f.vars,
                &f.x0,
                &f.cap,
                planned.noise_level(),
                &noise,
                false,
                None,
                DType::F32,
                false,
                Some(&planned),
            )
            .unwrap()
            .0
            .total;
            let (got, _) = trainer
                .micro_step(&f.dit, &f.vars, &cached, &(), &cfg, 2, sample, &Device::Cpu)
                .unwrap();
            assert_eq!(got.to_bits(), expect.to_bits());

            #[cfg(feature = "model-inference-proof")]
            println!("\nMODEL_INFERENCE_BODY_COMPLETED training::tests::depth_anchoring::micro_step_trains_at_the_planned_noise_level");
        }

        fn depth_on() -> TrainingConfig {
            let mut cfg = TrainingConfig::default();
            cfg.depth_anchoring.schedule = schedule();
            cfg
        }

        /// (d) E7: the aux footprint is 0 off, grows with Large DA2, and the preflight refuses at a
        /// budget between base and base + aux — checkpointed or dense (same base: the DiT weights).
        /// Mutation: skip the guard (`if aux == 0` ⇒ `if true`) ⇒ red.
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
            // Depth off never consults the budget.
            assert!(aux_memory_preflight(tmp.path(), &TrainingConfig::default(), 4, 1).is_ok());
            for ckpt in [false, true] {
                cfg.gradient_checkpointing = ckpt;
                assert!(aux_memory_preflight(tmp.path(), &cfg, 4, base + small).is_ok());
                let e = aux_memory_preflight(tmp.path(), &cfg, 4, base + small - 1)
                    .unwrap_err()
                    .to_string();
                assert!(e.contains("perceptual"), "ckpt={ckpt}: {e}");
                assert!(aux_memory_preflight(tmp.path(), &cfg, 4, base + small / 2).is_err());
            }
        }

        /// (e) The descriptor declares depth anchoring; depth off builds no path; a missing decoder
        /// dir is an error naming TAEF1. Mutation: `depth_anchoring: false` ⇒ red.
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
            assert!(e.contains("TAEF1"), "{e}");
            cfg.perceptual_decoder_dir = Some(tmp.path().join("no-taef1"));
            let e = load_perceptual_path(&cfg, &dev).err().unwrap().to_string();
            assert!(e.contains("TAEF1"), "{e}");
        }
    }
}

/// sc-25213 — the training adapter (ai-toolkit `assistant_lora_path`) on the tiny CPU DiT: a frozen
/// residual on exactly the projections it names for training, off for previews, never trainable or
/// saved, refused when it does not fit the DiT, and counted by the memory preflight.
#[cfg(test)]
mod training_adapter_tests {
    use super::*;
    use crate::training_adapter::{
        install_training_adapter, set_training_adapter_pass, training_adapter_bytes, PREVIEW_PASS,
        TRAIN_PASS,
    };
    use candle_gen::testkit::tensor_max_abs;
    use candle_gen::train::lora::build_lora_targets;
    use candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::z_image::transformer::Config;
    use std::collections::{BTreeMap, BTreeSet, HashMap};

    /// The ai-toolkit de-distill adapter's module families (main layer: attention, FFN, AdaLN) plus
    /// a refiner projection, spelled as the shipped files spell them.
    const TARGETS: [&str; 4] = [
        "layers.0.attention.to_k",
        "layers.0.feed_forward.w2",
        "layers.0.adaLN_modulation.0",
        "noise_refiner.0.attention.to_out.0",
    ];

    fn tiny_cfg() -> Config {
        let mut cfg = Config::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 1;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        cfg
    }

    /// Two DiTs over ONE set of base weights (the same `VarMap`), so any output difference between
    /// them is the training adapter.
    fn twin_dits() -> (ZImageTransformer2DModel, ZImageTransformer2DModel, Config) {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let cfg = tiny_cfg();
        let a = ZImageTransformer2DModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))
            .unwrap();
        let b = ZImageTransformer2DModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))
            .unwrap();
        (a, b, cfg)
    }

    fn shapes(dit: &ZImageTransformer2DModel) -> BTreeMap<String, (usize, usize)> {
        let mut out = BTreeMap::new();
        dit.visit_block_linears(&mut |l| {
            out.insert(l.path().to_string(), (l.in_features(), l.out_features()));
        });
        out
    }

    /// Write an ai-toolkit-format adapter (`diffusion_model.<path>.lora_{A,B}.weight`, no `.alpha`)
    /// over `targets`; returns the file and each target's `[out, in]` delta `B·A`.
    fn write_adapter(
        dir: &Path,
        dit: &ZImageTransformer2DModel,
        targets: &[&str],
        std: f32,
    ) -> (PathBuf, BTreeMap<String, Tensor>) {
        let dev = Device::Cpu;
        let shapes = shapes(dit);
        let mut tensors = HashMap::new();
        let mut deltas = BTreeMap::new();
        for t in targets {
            let (inp, out) = shapes[*t];
            let a = Tensor::randn(0f32, std, (4, inp), &dev).unwrap();
            let b = Tensor::randn(0f32, std, (out, 4), &dev).unwrap();
            deltas.insert(t.to_string(), b.matmul(&a).unwrap());
            tensors.insert(format!("diffusion_model.{t}.lora_A.weight"), a);
            tensors.insert(format!("diffusion_model.{t}.lora_B.weight"), b);
        }
        let path = dir.join("training_adapter.safetensors");
        candle_core::safetensors::save(&tensors, &path).unwrap();
        (path, deltas)
    }

    /// Every block projection's output on a fixed input.
    fn outputs(dit: &ZImageTransformer2DModel) -> BTreeMap<String, (Tensor, Tensor)> {
        let mut out = BTreeMap::new();
        dit.visit_block_linears(&mut |l| {
            let x = Tensor::ones((2, l.in_features()), DType::F32, &Device::Cpu)
                .unwrap()
                .affine(0.01, -0.3)
                .unwrap();
            let y = candle_core::Module::forward(l, &x).unwrap();
            out.insert(l.path().to_string(), (x, y));
        });
        out
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// (a) The effective weight of each targeted projection is base + `B·A` exactly (its output moves
    /// by `x·(B·A)ᵀ`), every other projection is bit-identical; the preview pass is bit-identical to
    /// the bare base on EVERY projection and the training pass comes back bit-for-bit.
    /// Mutations: install at strength 2 / swap `a`,`b` ⇒ the delta assert fails; skip a target ⇒ the
    /// count assert fails; preview scale 1.0 ⇒ the preview assert fails.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_adapter_adds_exactly_its_delta_and_the_preview_pass_removes_it() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut dit, bare, _) = twin_dits();
        let (file, deltas) = write_adapter(tmp.path(), &dit, &TARGETS, 0.05);
        let before = outputs(&bare);
        let n = install_training_adapter(&mut dit, &file, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(n, TARGETS.len());
        let trained = outputs(&dit);
        for (path, (x, y0)) in &before {
            let y = &trained[path].1;
            match deltas.get(path) {
                Some(delta) => {
                    let want = (y0 + x.matmul(&delta.t().unwrap()).unwrap()).unwrap();
                    let off = tensor_max_abs(&(y - &want).unwrap());
                    assert!(
                        off < 1e-5,
                        "{path}: effective weight is not base + B·A ({off})"
                    );
                    assert!(
                        tensor_max_abs(&(y - y0).unwrap()) > 1e-3,
                        "{path}: adapter inert"
                    );
                }
                None => assert_eq!(bits(y), bits(y0), "{path}: untargeted projection changed"),
            }
        }
        set_training_adapter_pass(&dit, PREVIEW_PASS);
        for (path, (_, y)) in outputs(&dit) {
            assert_eq!(
                bits(&y),
                bits(&before[&path].1),
                "{path}: preview is not the bare base"
            );
        }
        set_training_adapter_pass(&dit, TRAIN_PASS);
        for (path, (_, y)) in outputs(&dit) {
            assert_eq!(
                bits(&y),
                bits(&trained[&path].1),
                "{path}: training pass not restored"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::training_adapter_tests::the_adapter_adds_exactly_its_delta_and_the_preview_pass_removes_it");
    }

    /// (b) + training: the adapter adds no trainable `Var`, a training step on the adapted DiT runs
    /// against base + adapter (loss and grads differ from the bare DiT's), and the saved adapter holds
    /// only the trainable targets' keys.
    /// Mutations: skip the install ⇒ the loss assert fails; make the residual a `Var` collected into
    /// the set ⇒ the var-count assert fails.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn training_runs_against_the_adapter_and_saves_only_the_trainable_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let (mut dit, mut bare, cfg) = twin_dits();
        let (file, _) = write_adapter(tmp.path(), &dit, &TARGETS, 0.1);
        install_training_adapter(&mut dit, &file, DType::F32, &dev).unwrap();
        let suffixes: Vec<String> = Z_IMAGE_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let set = build_lora_targets(&mut dit, &suffixes, 4, 4.0, 7, &dev).unwrap();
        let set_bare = build_lora_targets(&mut bare, &suffixes, 4, 4.0, 7, &dev).unwrap();
        assert_eq!(set.vars.len(), set_bare.vars.len());
        for (v, w) in set.vars.iter().zip(&set_bare.vars) {
            let t = Tensor::randn(0f32, 0.02f32, v.as_tensor().dims(), &dev).unwrap();
            v.set(&t).unwrap();
            w.set(&t).unwrap();
        }
        let x0 = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let noise = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let step = |d: &ZImageTransformer2DModel, vars: &[Var]| {
            compute_loss_grads(
                d,
                vars,
                &x0,
                &cap,
                0.5,
                &noise,
                false,
                None,
                DType::F32,
                false,
                None,
            )
            .unwrap()
        };
        let (l, g) = step(&dit, &set.vars);
        let (l0, g0) = step(&bare, &set_bare.vars);
        assert_ne!(
            l.total.to_bits(),
            l0.total.to_bits(),
            "the step ignored the adapter"
        );
        let differs = set.vars.iter().zip(&set_bare.vars).any(|(v, w)| {
            bits(g.get(v.as_tensor()).unwrap()) != bits(g0.get(w.as_tensor()).unwrap())
        });
        assert!(differs, "the adapter did not reach the backward");

        let out = tmp.path().join("lora.safetensors");
        flow_match::save_adapter(&set, &HashMap::new(), &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let saved = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let keys: BTreeSet<String> = saved.names().into_iter().map(String::from).collect();
        let mut trainable = BTreeSet::new();
        dit.visit_block_linears(&mut |l| {
            if Z_IMAGE_ATTN_TARGETS.iter().any(|s| l.path().ends_with(s)) {
                for s in ["lora_A.weight", "lora_B.weight", "alpha"] {
                    trainable.insert(format!("{}.{s}", l.path()));
                }
            }
        });
        assert_eq!(keys, trainable);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::training_adapter_tests::training_runs_against_the_adapter_and_saves_only_the_trainable_keys");
    }

    /// Previews render as the user will see the LoRA: `render_sample` on the adapted DiT produces
    /// the very image the bare DiT does, and leaves the DiT on the training pass. The control render
    /// with the adapter left on proves the comparison can tell them apart.
    /// Mutation: drop the `PREVIEW_PASS` switch in `render_sample` ⇒ the image assert fails; drop
    /// the `TRAIN_PASS` restore ⇒ the restored assert fails.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn render_sample_renders_without_the_adapter_and_restores_it() {
        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let (mut dit, bare, cfg) = twin_dits();
        let (file, _) = write_adapter(tmp.path(), &dit, &TARGETS, 0.5);
        install_training_adapter(&mut dit, &file, DType::F32, &dev).unwrap();
        let trained = outputs(&dit);
        let vm = VarMap::new();
        let vae = AutoEncoderKL::new(
            &VaeConfig::z_image(),
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let state = ZImageSampleState {
            caps: vec![Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap()],
            vae: Arc::new(vae),
            size: (16, 16),
        };
        let tcfg = TrainingConfig {
            sample_steps: 2,
            train_dtype: "f32".into(),
            ..Default::default()
        };
        let trainer = ZImageTrainer {
            descriptor: trainer_descriptor(),
            root: PathBuf::new(),
            device: dev.clone(),
            allow_quantized_base: false,
            quantize: None,
        };
        let with_adapter = render_preview(&dev, &dit, &state, 0, &tcfg, 3).unwrap();
        let bare_img = trainer.render_sample(&bare, &state, 0, &tcfg, 3).unwrap();
        assert_ne!(
            with_adapter.pixels, bare_img.pixels,
            "control: adapter invisible"
        );
        let preview = trainer.render_sample(&dit, &state, 0, &tcfg, 3).unwrap();
        assert_eq!(
            preview.pixels, bare_img.pixels,
            "the preview rendered the adapter"
        );
        for (path, (_, y)) in outputs(&dit) {
            assert_eq!(
                bits(&y),
                bits(&trained[&path].1),
                "{path}: not back on the training pass"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED training::training_adapter_tests::render_sample_renders_without_the_adapter_and_restores_it");
    }

    /// A module the DiT does not have, a non-LoRA key, or a missing file is a named error — never a
    /// partial install or a bare-base run.
    #[test]
    fn a_bad_training_adapter_is_a_named_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let (mut dit, _, _) = twin_dits();
        let (file, _) = write_adapter(tmp.path(), &dit, &TARGETS, 0.05);
        let mut tensors = candle_core::safetensors::load(&file, &dev).unwrap();
        let a = tensors
            .remove("diffusion_model.layers.0.feed_forward.w2.lora_A.weight")
            .unwrap();
        let b = tensors
            .remove("diffusion_model.layers.0.feed_forward.w2.lora_B.weight")
            .unwrap();
        tensors.insert(
            "diffusion_model.layers.5.feed_forward.w2.lora_A.weight".into(),
            a,
        );
        tensors.insert(
            "diffusion_model.layers.5.feed_forward.w2.lora_B.weight".into(),
            b,
        );
        let unknown = tmp.path().join("unknown.safetensors");
        candle_core::safetensors::save(&tensors, &unknown).unwrap();
        let err = install_training_adapter(&mut dit, &unknown, DType::F32, &dev)
            .unwrap_err()
            .to_string();
        assert!(err.contains("layers.5.feed_forward.w2"), "{err}");

        let mut tensors = candle_core::safetensors::load(&file, &dev).unwrap();
        tensors.insert(
            "diffusion_model.layers.0.attention.norm_q.weight".into(),
            Tensor::ones(4, DType::F32, &dev).unwrap(),
        );
        let stray = tmp.path().join("stray.safetensors");
        candle_core::safetensors::save(&tensors, &stray).unwrap();
        let (mut fresh, _, _) = twin_dits();
        let err = install_training_adapter(&mut fresh, &stray, DType::F32, &dev)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("stray.safetensors") && err.contains("partial"),
            "{err}"
        );

        // Finding 4: one module keyed twice under two prefixes is a named error, never "last wins".
        let mut tensors = candle_core::safetensors::load(&file, &dev).unwrap();
        let dup = tensors["diffusion_model.layers.0.attention.to_k.lora_A.weight"].clone();
        tensors.insert(
            "transformer.layers.0.attention.to_k.lora_A.weight".into(),
            dup,
        );
        let twice = tmp.path().join("twice.safetensors");
        candle_core::safetensors::save(&tensors, &twice).unwrap();
        let err = install_training_adapter(&mut fresh, &twice, DType::F32, &dev)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("spelled twice") && err.contains("layers.0.attention.to_k"),
            "{err}"
        );

        let missing = tmp.path().join("missing.safetensors");
        let err = install_training_adapter(&mut fresh, &missing, DType::F32, &dev)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing.safetensors"), "{err}");
    }

    /// E7: the training adapter's resident factors join the memory preflight (in the compute dtype),
    /// so a budget that fits the DiT alone but not DiT + adapter is refused only with the adapter;
    /// no adapter and no aux loss ⇒ no check at all (unchanged behavior).
    /// Mutation: drop `adapter` from the preflight sum ⇒ the refusal assert fails.
    #[test]
    fn the_memory_preflight_counts_the_training_adapter() {
        let tmp = tempfile::tempdir().unwrap();
        let (dit, _, _) = twin_dits();
        let (file, _) = write_adapter(tmp.path(), &dit, &TARGETS, 0.05);
        let root = tmp.path().join("snapshot");
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer/diffusion_pytorch_model.safetensors"),
            vec![0u8; 4096],
        )
        .unwrap();
        let f32_bytes = training_adapter_bytes(Some(&file), DType::F32).unwrap();
        let bf16_bytes = training_adapter_bytes(Some(&file), DType::BF16).unwrap();
        assert!(f32_bytes > 0 && f32_bytes == 2 * bf16_bytes);
        assert_eq!(training_adapter_bytes(None, DType::F32).unwrap(), 0);

        let off = TrainingConfig {
            train_dtype: "f32".into(),
            ..Default::default()
        };
        let on = TrainingConfig {
            training_adapter: Some(file),
            ..off.clone()
        };
        let budget = 4096 + f32_bytes - 1;
        assert!(
            aux_memory_preflight(&root, &off, 1, 1).is_ok(),
            "off ⇒ no check"
        );
        assert!(aux_memory_preflight(&root, &on, 1, budget).is_err());
        assert!(aux_memory_preflight(&root, &on, 1, budget + 1).is_ok());
    }

    /// Key format of the shipped ostris adapters (`zimage_turbo_training_adapter_v{1,2}`, inspected
    /// at revision 654cd1bf: 480 keys = 30 main layers × these 8 modules × `lora_{A,B}.weight`, all
    /// with the `diffusion_model.` prefix and no `.alpha`): every module family installs on a layer.
    /// Mutation: leave the FFN or AdaLN projections out of `visit_block_linears` ⇒ red.
    #[test]
    fn every_module_family_of_the_shipped_ostris_adapters_installs() {
        const OSTRIS_MODULES: [&str; 8] = [
            "attention.to_q",
            "attention.to_k",
            "attention.to_v",
            "attention.to_out.0",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
            "adaLN_modulation.0",
        ];
        let tmp = tempfile::tempdir().unwrap();
        let (mut dit, _, _) = twin_dits();
        let targets: Vec<String> = OSTRIS_MODULES
            .iter()
            .map(|m| format!("layers.0.{m}"))
            .collect();
        let refs: Vec<&str> = targets.iter().map(String::as_str).collect();
        let (file, _) = write_adapter(tmp.path(), &dit, &refs, 0.05);
        let n = install_training_adapter(&mut dit, &file, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(n, OSTRIS_MODULES.len());
    }

    #[test]
    fn opt9_z_image_load_trainer_refuses_quant_by_default_and_admits_qlora_opt_in() {
        let dir = tempfile::tempdir().unwrap();
        for q in [
            candle_gen::gen_core::Quant::Q4,
            candle_gen::gen_core::Quant::Q8,
        ] {
            let default_spec =
                LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf())).with_quant(q);
            assert!(
                load_trainer(&default_spec).is_err(),
                "default LoadSpec must refuse {q:?}"
            );
            let opt_in_spec = default_spec.with_allow_quantized_base(true);
            let trainer =
                load_trainer(&opt_in_spec).expect("allow_quantized_base=true must admit Q4/Q8");
            let req_no_qlora = TrainingRequest {
                items: vec![candle_gen::gen_core::train::TrainingItem::captioned(
                    "/img.png".into(),
                    "caption".into(),
                )],
                config: TrainingConfig::default(),
                output_dir: "/out".into(),
                file_name: "adapter.safetensors".into(),
                trigger_words: Vec::new(),
                cancel: candle_gen::gen_core::runtime::CancelFlag::new(),
            };
            assert!(
                trainer.validate(&req_no_qlora).is_err(),
                "validate must require qlora_quantized_base=true when {q:?} is requested"
            );
        }
    }

    #[test]
    fn opt9_z_image_qlora_packed_q4_base_converges_and_exports_portable_lora() {
        use candle_gen::train::lora::{build_lora_targets, save_lora_peft};
        use candle_gen::train::optim::TrainOptimizer;
        use std::collections::HashMap;

        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb_dense = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut cfg = DitConfig::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 1;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        // Populate dense VarMap with every tensor required by the tiny Z-Image DiT.
        let _dense_probe = ZImageTransformer2DModel::new(&cfg, vb_dense).unwrap();

        // Build a synthetic MLX-packed Q4 safetensors file where every `layers.0` linear
        // projection is stored as packed `(weight: U32, scales: F32, biases: F32)` (group 64).
        let pack_q4 = |out_dim: usize, in_dim: usize, seed: u32| -> (Tensor, Tensor, Tensor) {
            let words_per_row = in_dim / 8;
            let groups = in_dim / 64;
            let mut wq = Vec::with_capacity(out_dim * words_per_row);
            for r in 0..out_dim {
                for w in 0..words_per_row {
                    let mut word = 0u32;
                    for n in 0..8 {
                        let nib = (r as u32 * 7 + w as u32 * 13 + n + seed) & 0xF;
                        word |= nib << (n * 4);
                    }
                    wq.push(word);
                }
            }
            let scales = vec![0.01f32; out_dim * groups];
            let biases = vec![-0.075f32; out_dim * groups];
            (
                Tensor::from_vec(wq, (out_dim, words_per_row), &dev).unwrap(),
                Tensor::from_vec(scales, (out_dim, groups), &dev).unwrap(),
                Tensor::from_vec(biases, (out_dim, groups), &dev).unwrap(),
            )
        };

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let data = vm.data().lock().unwrap();
        for (name, var) in data.iter() {
            let t = var.as_tensor().clone();
            if name.starts_with("layers.0.")
                && name.ends_with(".weight")
                && t.rank() == 2
                && t.dim(1).unwrap() % 64 == 0
            {
                let stem = name.strip_suffix(".weight").unwrap();
                let (out_dim, in_dim) = t.dims2().unwrap();
                let (wq, s, b) = pack_q4(out_dim, in_dim, name.len() as u32);
                tensors.insert(name.clone(), wq);
                tensors.insert(format!("{stem}.scales"), s);
                tensors.insert(format!("{stem}.biases"), b);
            } else {
                tensors.insert(name.clone(), t);
            }
        }
        drop(data);

        let tmp = tempfile::tempdir().unwrap();
        let packed_path = tmp.path().join("packed_z_image.safetensors");
        candle_gen::candle_core::safetensors::save(&tensors, &packed_path).unwrap();
        // SAFETY: freshly written tempdir file, single-reader.
        let vb_packed =
            unsafe { VarBuilder::from_mmaped_safetensors(&[&packed_path], DType::F32, &dev) }
                .unwrap();

        let mut dit = ZImageTransformer2DModel::new_qlora(&cfg, vb_packed).unwrap();
        assert!(
            dit.is_packed(),
            "new_qlora must keep packed Q4 base projections quantized"
        );

        let target_paths: Vec<String> = [
            "layers.0.attention.to_q",
            "layers.0.attention.to_k",
            "layers.0.attention.to_v",
            "layers.0.attention.to_out.0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let lora = build_lora_targets(&mut dit, &target_paths, 4, 4.0, 7, &dev).unwrap();
        let vars = lora.vars.clone();
        let mut opt = TrainOptimizer::from_config("adamw", vars.clone(), 1e-2, 0.0).unwrap();

        let x0 = Tensor::from_vec(
            (0..16 * 4 * 4)
                .map(|i| ((i as f32) * 0.17).sin() * 0.5)
                .collect::<Vec<_>>(),
            (1, 16, 4, 4),
            &dev,
        )
        .unwrap();
        let cap = Tensor::from_vec(
            (0..6 * cfg.cap_feat_dim)
                .map(|i| ((i as f32) * 0.29).cos() * 0.5)
                .collect::<Vec<_>>(),
            (6, cfg.cap_feat_dim),
            &dev,
        )
        .unwrap();
        let noise = Tensor::from_vec(
            (0..16 * 4 * 4)
                .map(|i| ((i as f32) * 0.37).cos() * 0.5)
                .collect::<Vec<_>>(),
            (1, 16, 4, 4),
            &dev,
        )
        .unwrap();

        let (first_losses, first_grads) = compute_loss_grads(
            &dit,
            &vars,
            &x0,
            &cap,
            0.5,
            &noise,
            false,
            None,
            DType::F32,
            false,
            None,
        )
        .unwrap();
        assert!(first_losses.total.is_finite());
        let nonzero = vars
            .iter()
            .filter(|v| {
                first_grads
                    .get(v.as_tensor())
                    .map(|g| {
                        let vals = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                        assert!(vals.iter().all(|x| x.is_finite()));
                        vals.iter().any(|x| x.abs() > 0.0)
                    })
                    .unwrap_or(false)
            })
            .count();
        assert!(
            nonzero > 0,
            "Z-Image QLoRA must produce finite non-zero grads"
        );
        opt.step(&first_grads).unwrap();

        let mut last_loss = first_losses.total;
        for _ in 0..8 {
            let (losses, grads) = compute_loss_grads(
                &dit,
                &vars,
                &x0,
                &cap,
                0.5,
                &noise,
                false,
                None,
                DType::F32,
                false,
                None,
            )
            .unwrap();
            assert!(losses.total.is_finite());
            opt.step(&grads).unwrap();
            last_loss = losses.total;
        }
        assert!(
            last_loss < first_losses.total,
            "Z-Image QLoRA loss must decrease: first={} last={}",
            first_losses.total,
            last_loss
        );

        let exported = tmp.path().join("z_image_qlora.safetensors");
        save_lora_peft(&lora, "diffusion_model", &HashMap::new(), &exported).unwrap();
        let loaded = candle_gen::candle_core::safetensors::load(&exported, &dev).unwrap();
        assert!(
            loaded.len() >= target_paths.len() * 2,
            "portable PEFT LoRA export must include A/B tensors for every target"
        );
        for t in loaded.values() {
            let vals = t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert!(vals.iter().all(|v| v.is_finite()));
        }
    }
}
