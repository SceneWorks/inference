//! Qwen-Image T2I sampling pipeline — ports of the fork's `FluxLatentCreator` (Qwen reuses it),
//! `LinearScheduler` sigma schedule, `QwenImage.compute_guided_noise` (true-CFG with norm
//! correction), the denoise loop (`variants/txt2img/qwen_image.py`), and `ImageUtil.to_image`.
//!
//! Latents live as a **packed** token sequence `[1, (h/16)·(w/16), 64]` throughout the loop
//! (the noise is created already packed, Flux-style), and are unpacked to the VAE's `[1, 16, h/8,
//! w/8]` only at decode. Conditioning runs **two** transformer forwards per step (positive +
//! negative) combined by classifier-free guidance.

use mlx_rs::ops::{add, concatenate_axis, divide, multiply, split_sections, subtract, sum_axes};
use mlx_rs::{random, Array, Dtype};

use mlx_gen::array::scalar;
use mlx_gen::attention::{AttentionBudget, AttentionPlan};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
// The img2img leaves (start-step / init-image preprocess / noise-interp blend) are shared in core;
// re-export so the crate's public surface and internal callers are unchanged.
use mlx_gen::gen_core::PagResolved;
pub use mlx_gen::img2img::{add_noise_by_interpolation, init_time_step, preprocess_init_image};
use mlx_gen::tiling::TilingConfig;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    curated_scheduler_names, default_seed, run_flow_sampler, CancelFlag, Error, FlowMatchEuler,
    GenerationRequest, Image, LatentDecoder, PreviewSink, Progress, Result, SamplerRun,
    TimestepConvention,
};

use crate::control_transformer::QwenFunControlBranch;
use crate::sampler::{lightning_sigmas, LIGHTNING_SHIFT};
use crate::text_encoder::QwenTextEncoder;
use crate::transformer::transformer::NagText;
use crate::transformer::QwenTransformer;
use crate::vae::QwenVae;

/// Default non-Lightning step count when a request omits `req.steps`. This mirrors the fork's
/// `qwen_image` *function-signature* default of 4 — NOT its recommended production usage: the fork's
/// own README runs 30 steps for every non-Lightning (non-distilled, true-CFG) example. 4 steps on
/// the true-CFG path is heavily under-denoised, so any caller relying on this default gets a quality
/// cliff that can look like an engine bug (F-123). Production callers (SceneWorks) pass an explicit
/// `req.steps` (~30) and never hit this. Kept at 4 to match the fork verbatim rather than silently
/// diverge; raising it to the fork's documented 30 is an owner decision (surfaced on sc-4139).
/// The distilled Lightning path uses [`LIGHTNING_DEFAULT_STEPS`] instead.
pub const DEFAULT_STEPS: u32 = 4;
/// Default true-CFG guidance scale.
pub const DEFAULT_GUIDANCE: f32 = 4.0;
/// Negative-prompt fallback (a single space) for the true-CFG branch when the request omits one.
pub const NEGATIVE_FALLBACK: &str = " ";
/// `req.sampler` value selecting the few-step Lightning recipe (sc-2909).
pub const LIGHTNING_SAMPLER: &str = "lightning";

/// The advertised sampler menu shared by all three Qwen generators (epic 7114 P3): the curated
/// unified-framework integrator menu (Euler / Heun / DPM++ 2M·SDE / UniPC / ancestral / LCM / DDIM)
/// plus the `lightning` few-step acceleration *profile* (sc-2909). The profile picks the schedule and
/// falls back to Euler as the integrator inside [`run_flow_sampler`]; a curated name selects that
/// solver over the production schedule.
pub fn qwen_samplers() -> Vec<&'static str> {
    let mut s = mlx_gen::curated_sampler_names();
    s.push(LIGHTNING_SAMPLER);
    s
}

/// The advertised scheduler menu shared by all three Qwen generators (epic 7114 scheduler axis): the
/// curated sigma-schedule menu (`normal` / `simple` / `karras` / `exponential` / `sgm_uniform` / `beta`
/// / `ddim_uniform`). An unset `req.scheduler` is the native resolution-shifted (production) or
/// static-shift (lightning) schedule — the byte-exact default.
pub fn qwen_schedulers() -> Vec<&'static str> {
    curated_scheduler_names()
}
/// Default step count for the Lightning recipe.
pub const LIGHTNING_DEFAULT_STEPS: u32 = 8;

/// Request-scoped memory-ladder controls shared by T2I, Edit, and Control.
pub(crate) struct RequestRungs {
    pub(crate) block_window: Option<usize>,
    pub(crate) attention_budget: AttentionBudget,
    pub(crate) decode_tiling: Option<TilingConfig>,
}

/// Resolve the family memory preamble once so no Qwen variant can omit a rung. The post-encode
/// calibration boundary is shared separately by [`finish_conditioning`]; preview cadence/state
/// remains a separate request concern.
pub(crate) fn resolve_request_rungs(
    req: &GenerationRequest,
    contract: &mlx_gen::gen_core::MemoryProviderContract,
) -> Result<RequestRungs> {
    let rungs = RequestRungs {
        block_window: crate::memory_strategy::resolve_window_size(req, contract)?,
        attention_budget: attention_budget(req),
        decode_tiling: decode_tiling(req),
    };
    mlx_gen::image_execution::policy_debug("qwen-image.block_window", &rungs.block_window);
    mlx_gen::image_execution::policy_debug("qwen-image.decode_tiling", &rungs.decode_tiling);
    Ok(rungs)
}

/// Complete Qwen's shared conditioning boundary by forcing a provider's prompt/reference graph and
/// only then checking the calibration fault. MLX arrays are lazy, so merely constructing the graph
/// is not evidence that base/control text conditioning or Edit's vision+LM conditioning ran.
/// [`mlx_gen::Residency`] still owns error cleanup and the next warm request.
pub(crate) fn finish_conditioning(
    req: &GenerationRequest,
    model_id: &str,
    materialize: impl FnOnce() -> Result<()>,
) -> Result<()> {
    materialize()?;
    calibration_fault(req, mlx_gen::gen_core::MemoryPhase::Conditioning, model_id)?;
    Ok(())
}

/// Per-run scalars shared by all three Qwen generators: the Lightning flag, resolved step count and
/// guidance, the per-batch base seed, the selected curated-solver name (epic 7114), and the
/// (seed-independent) flow-match sigma schedule. Extracted so the three `generate` paths can't drift
/// apart (F-117).
pub struct RunParams {
    pub is_lightning: bool,
    pub steps: usize,
    pub guidance: f32,
    pub base_seed: u64,
    /// The requested curated solver name (`req.sampler`), passed to [`run_flow_sampler`] — `lightning`
    /// is an acceleration *profile* (it picks the schedule below, and falls back to Euler as the
    /// integrator), a curated name (e.g. `dpmpp_2m`) selects that solver, and `None` is Euler.
    pub sampler_name: Option<String>,
    /// The flow-match schedule (length `num_steps + 1`, trailing `0.0`).
    pub sigmas: Vec<f32>,
}

/// CFG scale of a request that sets neither `true_cfg` nor `guidance`: CFG off (`1.0`) on the
/// CFG-distilled `lightning` sampler, else [`DEFAULT_GUIDANCE`]. The sampler and NAG both read it.
pub fn default_guidance(req: &GenerationRequest) -> f32 {
    if req.sampler.as_deref() == Some(LIGHTNING_SAMPLER) {
        1.0
    } else {
        DEFAULT_GUIDANCE
    }
}

/// Resolve the shared run parameters from a request: `sampler == "lightning"` selects the few-step
/// static-shift schedule + its step default; otherwise the production resolution-dependent
/// `qwen_scheduler`. The solver (integration method) is chosen separately by [`run_flow_sampler`]
/// from the same `req.sampler` name. Identical across T2I/Edit/Control (F-117).
pub fn resolve_run_params(req: &GenerationRequest, width: u32, height: u32) -> Result<RunParams> {
    let is_lightning = req.sampler.as_deref() == Some(LIGHTNING_SAMPLER);
    let default_steps = if is_lightning {
        LIGHTNING_DEFAULT_STEPS
    } else {
        DEFAULT_STEPS
    };
    let steps = req.steps.unwrap_or(default_steps) as usize;
    // Native schedule (the byte-exact default, epic 7114 N1): lightning's static-shift few-step
    // schedule, or the production resolution-shifted `qwen_scheduler`. A curated `req.scheduler` then
    // re-shapes σ over the SAME mu (lightning: `ln(3)`; production: the qwen area-fit `qwen_mu`).
    let native = if is_lightning {
        lightning_sigmas(steps)
    } else {
        qwen_scheduler(steps, width, height).sigmas
    };
    let mu = if is_lightning {
        LIGHTNING_SHIFT.ln()
    } else {
        qwen_mu(width, height)
    };
    let sigmas = mlx_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )?;
    Ok(RunParams {
        is_lightning,
        steps,
        // Qwen's CFG scale is real classifier-free guidance (an uncond/negative branch runs — see
        // `negative_or_fallback`), so `true_cfg` and `guidance` name the same knob here. The three
        // descriptors advertise `supports_true_cfg`, so honor a caller-supplied `true_cfg`, falling
        // back to `guidance`, then the default — instead of silently dropping `true_cfg` (F-103). The
        // default path (both unset → `DEFAULT_GUIDANCE`) is unchanged.
        guidance: req
            .true_cfg
            .or(req.guidance)
            .unwrap_or_else(|| default_guidance(req)),
        base_seed: req.seed.unwrap_or_else(default_seed),
        sampler_name: req.sampler.as_deref().map(str::to_owned),
        sigmas,
    })
}

/// The true-CFG negative prompt: the request's negative when non-blank, else [`NEGATIVE_FALLBACK`].
/// Shared by the T2I and Control generators (the Edit path conditions differently).
pub fn negative_or_fallback(req: &GenerationRequest) -> &str {
    match req.negative_prompt.as_deref() {
        Some(s) if !s.trim().is_empty() => s,
        _ => NEGATIVE_FALLBACK,
    }
}

/// `negative` when non-blank, else [`NEGATIVE_FALLBACK`].
pub fn nonblank_or_fallback(negative: &str) -> &str {
    if negative.trim().is_empty() {
        NEGATIVE_FALLBACK
    } else {
        negative
    }
}

/// Prompt → conditioning embeds (bf16): tokenize, run the text encoder, round to bf16 (the fork is
/// bf16-native on disk). Shared verbatim by the T2I and Control generators; `model_id` only labels
/// the empty-prompt error. The Edit generator uses its own vision-conditioned `encode_edit`.
pub fn encode_prompt(
    tokenizer: &TextTokenizer,
    text_encoder: &QwenTextEncoder,
    prompt: &str,
    model_id: &str,
) -> Result<Array> {
    let t = tokenizer.tokenize(prompt)?;
    if t.ids.is_empty() {
        return Err(Error::Msg(format!("{model_id}: empty prompt")));
    }
    let (input_ids, attention_mask) = mlx_gen::tokenizer::to_arrays(&t);
    // PARITY-BF16 (sc-2609): round embeds to bf16 to match the fork (Qwen is bf16-native on disk).
    let embeds = text_encoder.encode(&input_ids, &attention_mask)?;
    Ok(embeds.as_dtype(Dtype::Bfloat16)?)
}

/// The per-count seed → final-latents → decode → collect loop shared by all three generators
/// (F-117). `denoise_one(seed, on_progress)` runs the variant-specific denoise for one sample and
/// returns its packed final latents; this helper handles the seed sequence, the `Decoding` progress
/// tick, unpack + decode, and image collection identically for every variant.
///
/// `pid_decoder` is the optional latent→pixel decode seam (sc-7844). The native [`QwenVae`] implements
/// the same tiled trait entry point, so bounded decode no longer requires a concrete-type escape.
/// PiD inherits the forwarding default (and keeps its own tile policy). Its output may be larger than
/// VAE-native, so downstream size is taken from the decoded tensor, not assumed.
#[allow(clippy::too_many_arguments)] // One explicit, shared decode seam preserves all variant inputs.
pub fn decode_and_collect<F>(
    vae: &dyn LatentDecoder,
    pid_decoder: Option<&dyn LatentDecoder>,
    tiling: Option<&TilingConfig>,
    req: &GenerationRequest,
    model_id: &str,
    count: u32,
    base_seed: u64,
    width: u32,
    height: u32,
    on_progress: &mut dyn FnMut(Progress),
    denoise_one: F,
) -> Result<Vec<Image>>
where
    F: FnMut(u64, &mut dyn FnMut(Progress)) -> Result<Array>,
{
    decode_and_collect_with_run(
        vae,
        pid_decoder,
        tiling,
        req,
        model_id,
        count,
        base_seed,
        width,
        height,
        None,
        on_progress,
        denoise_one,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_and_collect_with_run<F>(
    vae: &dyn LatentDecoder,
    pid_decoder: Option<&dyn LatentDecoder>,
    tiling: Option<&TilingConfig>,
    req: &GenerationRequest,
    model_id: &str,
    count: u32,
    base_seed: u64,
    width: u32,
    height: u32,
    run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
    mut denoise_one: F,
) -> Result<Vec<Image>>
where
    F: FnMut(u64, &mut dyn FnMut(Progress)) -> Result<Array>,
{
    let decoder: &dyn LatentDecoder = pid_decoder.unwrap_or(vae);
    mlx_gen::ensure_decoder_compatible(
        Some(&mlx_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
        decoder,
    )?;
    let mut images = Vec::with_capacity(count as usize);
    for i in 0..count {
        let seed = base_seed.wrapping_add(i as u64);
        if let Some(run) = run {
            run.reset_image_denoise_phases();
        }
        let latents = denoise_one(seed, on_progress)?;
        if let Some(run) = run {
            run.finish_image_denoise_phases()?;
        }
        mlx_gen::diagnostics::record_phase_boundary(
            mlx_gen::diagnostics::BenchmarkPhaseBoundary::DecodeStart,
        );
        on_progress(Progress::Decoding);
        let decode_body = || -> Result<Image> {
            let unpacked = unpack_latents(&latents, width, height)?;
            let decoded = match tiling {
                Some(cfg) => decoder.decode_tiled(&unpacked, cfg, Some(&req.cancel))?,
                None => decoder.decode(&unpacked)?,
            }
            .as_dtype(Dtype::Float32)?;
            // Fire the conformance fault only after the selected decoder (including every native VAE
            // tile) has executed. This makes the propagated error exercise the same residency cleanup
            // path as a real decoder failure instead of failing before the rung begins.
            calibration_fault(req, mlx_gen::gen_core::MemoryPhase::Decode, model_id)?;
            decoded_to_image(&decoded)
        };
        let image = match run {
            Some(run) => run.decode_phase(decode_body)?,
            None => decode_body()?,
        };
        images.push(image);
    }
    Ok(images)
}

/// Request-local calibration fault at a completed physical phase boundary. Production requests
/// leave the hidden selector field unset; conformance runs call this only after the selected phase
/// has executed so the propagated error proves residency cleanup and a warm follow-up without a
/// process-global switch.
pub(crate) fn calibration_fault(
    req: &GenerationRequest,
    phase: mlx_gen::gen_core::MemoryPhase,
    model_id: &str,
) -> Result<()> {
    match req.memory {
        Some(memory) if memory.calibration_error_phase == Some(phase) => Err(Error::Msg(format!(
            "{model_id}: injected memory-strategy calibration error at {phase:?}"
        ))),
        _ => Ok(()),
    }
}

/// Resolve the native Qwen VAE tile geometry selected by the shared ladder.
///
/// This is intentionally request-scoped. A warm generator cannot inherit a prior request's tile
/// edge or overlap, and PiD remains a distinct decoder with its own geometry rather than silently
/// receiving a Qwen-VAE tile.
pub(crate) fn decode_tiling(req: &GenerationRequest) -> Option<TilingConfig> {
    if let Some(control) = mlx_gen::diagnostics::benchmark_decode_control() {
        return Some(control.tiling_config());
    }
    mlx_gen::request_scope::requested_optional_decode_tiling_with_law(
        &mlx_gen::gen_core::QWEN_IMAGE_TILING_LAW,
        req.memory,
        crate::memory_strategy::DECODE_TILE_EDGE,
        crate::memory_strategy::DECODE_OVERLAP,
    )
}

/// The request-scoped rung-3 budget. Unselected requests retain the historical one-call SDPA path.
pub(crate) fn attention_budget(req: &GenerationRequest) -> AttentionBudget {
    match req.memory {
        Some(memory) if memory.chunk_attention => AttentionBudget::CONSTRAINED,
        _ => AttentionBudget::UNBOUNDED,
    }
}

/// The PiD backbone (latent-space) tag for the Qwen-Image VAE — shared by all three Qwen generators
/// and by Krea (which reuses [`QwenVae`]). Resolves to the `qwenimage` `2kto4k` student + 4× SR
/// (`mlx_gen_pid::registry`).
pub const PID_BACKBONE: &str = "qwenimage";

/// VAE latent channel count.
pub const LATENT_CHANNELS: i32 = 16;
/// VAE spatial downscale (latent is image/8 per side).
pub const SPATIAL_SCALE: u32 = 8;
/// 2×2 patchify of the latent into the transformer's `in_channels = 16·4 = 64` token features.
pub const PATCH: u32 = 2;

// The decoded-tensor → Image step is identical across families and now lives in core (F-006);
// re-exported so `crate::pipeline::decoded_to_image` and the crate's public surface are unchanged.
pub use mlx_gen::image::decoded_to_image;

/// Seeded txt2img latent noise — shape `[1, (h/16)·(w/16), 64]`, f32. Port of
/// `FluxLatentCreator.create_noise` (`mx.random.normal` with `key(seed)`); the noise is created
/// *already packed*, so packing is a no-op for T2I. The fork casts to the model precision (bf16)
/// when the latents enter the loop; this returns the raw f32 sample for seeded-RNG parity.
pub fn create_noise(seed: u64, width: u32, height: u32) -> Result<Array> {
    let key = random::key(seed)?;
    let seq = ((height / 16) * (width / 16)) as i32;
    let shape = [1, seq, (LATENT_CHANNELS * (PATCH * PATCH) as i32)];
    Ok(random::normal::<f32>(&shape[..], None, None, Some(&key))?)
}

/// Port of `FluxLatentCreator.unpack_latents`: packed tokens `[1, seq, 64]` → VAE latent
/// `[1, 16, h/8, w/8]`. `reshape([1, h/16, w/16, 16, 2, 2]) → transpose(0,3,1,4,2,5) → reshape`.
pub fn unpack_latents(latents: &Array, width: u32, height: u32) -> Result<Array> {
    let (lh, lw) = ((height / 16) as i32, (width / 16) as i32);
    let c = LATENT_CHANNELS;
    let p = PATCH as i32;
    let x = latents.reshape(&[1, lh, lw, c, p, p])?;
    let x = x.transpose_axes(&[0, 3, 1, 4, 2, 5])?;
    Ok(x.reshape(&[1, c, lh * p, lw * p])?)
}

/// Port of `FluxLatentCreator.pack_latents` (inverse of [`unpack_latents`]): VAE latent
/// `[1, 16, h/8, w/8]` → packed tokens `[1, (h/16)·(w/16), 64]`. Used by the Qwen-Image-Edit
/// dual-latent path to fold the encoded reference into the transformer's token sequence.
pub fn pack_latents(latents: &Array, width: u32, height: u32) -> Result<Array> {
    let (lh, lw) = ((height / 16) as i32, (width / 16) as i32);
    let c = LATENT_CHANNELS;
    let p = PATCH as i32;
    let x = latents.reshape(&[1, c, lh, p, lw, p])?;
    let x = x.transpose_axes(&[0, 2, 4, 1, 3, 5])?;
    Ok(x.reshape(&[1, lh * lw, c * p * p])?)
}

/// img2img init image → packed clean latents `[1, (h/16)·(w/16), 64]` (f32). Port of the fork's
/// `LatentCreator.encode_image` ∘ `QwenLatentCreator.pack_latents`: PIL-LANCZOS scale to the target
/// dims, normalize `[0,255] → [-1,1]` NCHW, VAE-encode (causal-Conv3d → scaled 16-ch latent), drop
/// the temporal axis, and pack. Mirrors the Edit `encode_reference_latents` encode, minus the
/// dual-latent `cond_grid` (T2I img2img blends into the noise rather than concatenating).
pub fn encode_init_latents(vae: &QwenVae, image: &Image, width: u32, height: u32) -> Result<Array> {
    let image_nchw = preprocess_init_image(image, width, height)?; // [1, 3, H, W]
    let latent = vae.encode(&image_nchw)?.squeeze_axes(&[2])?; // [1, 16, 1, H/8, W/8] → [1, 16, H/8, W/8]
    pack_latents(&latent, width, height) // [1, (h/16)·(w/16), 64]
}

/// Pack an arbitrary-channel latent `[1, C, h/8, w/8]` → `[1, (h/16)·(w/16), C·4]` (the 2×2 patch
/// pack, generalized over the channel count). Port of the fork's `_pack_latents` used for the
/// 33-channel control context — `pack_latents` hardcodes `C = LATENT_CHANNELS`, this does not.
fn pack_latents_c(latents: &Array, channels: i32, width: u32, height: u32) -> Result<Array> {
    let (lh, lw) = ((height / 16) as i32, (width / 16) as i32);
    let p = PATCH as i32;
    let x = latents.reshape(&[1, channels, lh, p, lw, p])?;
    let x = x.transpose_axes(&[0, 2, 4, 1, 3, 5])?;
    Ok(x.reshape(&[1, lh * lw, channels * p * p])?)
}

/// Build the packed **2512-Fun** control context `[1, seq, 132]` from the pose/union control image —
/// the fork's `pipeline_qwenimage_control`: VAE-encode the control image → 16-ch latent, concatenated
/// (on the channel axis) with a 1-channel mask and a 16-channel inpaint latent, then 2×2-packed
/// (`33 · 4 = 132 = control_in_dim`). v1 is **pose-only** (no inpaint image / mask), where the fork's
/// `1 − ones` mask is `0` and the inpaint latent is `0`, so the layout reduces to
/// `[control_latents | 0(1) | 0(16)]`. The result is constant across denoise steps + the batch.
pub fn encode_fun_control_context(
    vae: &QwenVae,
    image: &Image,
    width: u32,
    height: u32,
) -> Result<Array> {
    let image_nchw = preprocess_init_image(image, width, height)?; // [1, 3, H, W]
    let control_latents = vae.encode(&image_nchw)?.squeeze_axes(&[2])?; // [1, 16, H/8, W/8]
    fun_control_context_from_latents(&control_latents, width, height)
}

/// Build the packed **2512-Fun** 132-ch control context from an already VAE-encoded control latent
/// `[1, 16, H/8, W/8]` — the channel-order/fill + 2×2 pack half of
/// [`encode_fun_control_context`], split out so the sc-8335 numeric golden can byte-confirm it
/// against the fork's `pipeline_qwenimage_control._pack_latents([control_latents | mask | inpaint])`
/// with a synthetic latent (no VAE). Pose-only: zero mask (1ch) + zero inpaint latent (16ch)
/// concatenated on the channel axis → 33 channels, then 2×2-packed → 132.
pub fn fun_control_context_from_latents(
    control_latents: &Array,
    width: u32,
    height: u32,
) -> Result<Array> {
    let (lh8, lw8) = ((height / 8) as i32, (width / 8) as i32);
    let mask = mlx_rs::ops::zeros::<f32>(&[1, 1, lh8, lw8])?;
    let inpaint = mlx_rs::ops::zeros::<f32>(&[1, LATENT_CHANNELS, lh8, lw8])?;
    let ctx = concatenate_axis(&[control_latents, &mask, &inpaint], 1)?; // [1, 33, H/8, W/8]
    pack_latents_c(&ctx, LATENT_CHANNELS * 2 + 1, width, height) // [1, seq, 132]
}

/// Qwen-Image's flow-match sigma schedule: `linspace(1, 1/n, n)` run through the exponential
/// time-shift (`mu` from image area) **and** the terminal-sigma rescale, with a trailing `0`.
/// Port of `LinearScheduler._get_sigmas` (the `requires_sigma_shift` + `sigma_shift_terminal`
/// path). The core [`FlowMatchEuler`] uses FLUX's empirical `mu` and no terminal shift, so we
/// build the Vec here and wrap it.
/// The Qwen-Image production time-shift `mu` — the resolution-dependent linear fit
/// `mu = m·(w·h/256) + b` (the fork's `ModelConfig.qwen_image` shift params). Exposed so the epic 7114
/// scheduler axis builds a curated schedule over Qwen's OWN mu; kept identical to [`qwen_sigmas`] so the
/// native production schedule stays byte-exact.
fn qwen_mu(width: u32, height: u32) -> f32 {
    mlx_gen::gen_core::sampling::qwen_mu(width, height)
}

pub fn qwen_scheduler(num_steps: usize, width: u32, height: u32) -> FlowMatchEuler {
    FlowMatchEuler {
        sigmas: qwen_sigmas(num_steps, width, height),
    }
}

fn qwen_sigmas(num_steps: usize, width: u32, height: u32) -> Vec<f32> {
    mlx_gen::gen_core::sampling::qwen_sigmas(num_steps, width, height)
}

/// True classifier-free guidance with norm correction. Port of `QwenImage.compute_guided_noise`:
/// `combined = neg + g·(pos − neg)`, then rescale `combined` to the L2 norm of the positive
/// prediction (over the channel axis). Keeps the guided velocity's magnitude matched to the
/// conditional one — prevents the over-saturation plain CFG would introduce at `g = 4`.
pub fn compute_guided_noise(pos: &Array, neg: &Array, guidance: f32) -> Result<Array> {
    let (_uncond_weight, diff_weight) = mlx_gen::gen_core::guidance::true_cfg_weights(guidance);
    let combined = add(neg, &multiply(&subtract(pos, neg)?, scalar(diff_weight))?)?;
    let cond_norm = l2_over_channels(pos)?;
    let comb_norm = l2_over_channels(&combined)?;
    Ok(multiply(&combined, &divide(&cond_norm, &comb_norm)?)?)
}

/// `sqrt(sum(x², axis=-1, keepdims) + 1e-12)` — per-token L2 norm over the channel axis.
fn l2_over_channels(x: &Array) -> Result<Array> {
    let last = (x.shape().len() - 1) as i32;
    let sq = sum_axes(&multiply(x, x)?, &[last], true)?;
    Ok(add(
        &sq,
        scalar(mlx_gen::gen_core::guidance::TRUE_CFG_L2_NORM_EPS),
    )?
    .sqrt()?)
}

/// Flow-match denoise loop driven by a [`mlx_gen::DiffusionSampler`] (the production
/// [`mlx_gen::FlowMatchSampler`]
/// wrapping `qwen_scheduler`, or the few-step Lightning schedule — sc-2909), with progress and
/// cooperative cancellation. The sampler owns the schedule (`num_steps`/`timestep`/`step`); Qwen
/// feeds the **raw sigma** ([`mlx_gen::DiffusionSampler::timestep`]) as the transformer timestep. Returns
/// the final packed latents.
///
/// `neg_embeds` selects the guidance mode:
/// - `Some(neg)` → **true CFG**: two forwards/step (positive + negative) combined via
///   [`compute_guided_noise`] at `guidance` (the production path).
/// - `None` → **CFG-off**: a single forward/step (the velocity *is* the positive prediction). This
///   is the Lightning fast path — the distillation LoRAs are CFG-distilled, so the negative forward
///   and norm-correction are skipped (a 2× saving on top of the few steps); `guidance` is ignored.
///
/// `start_step` is the fork's `Config.init_time_step`: `0` for txt2img (loop over every step), or
/// [`init_time_step`] for img2img (loop `range(init_time_step, steps)` so the blended init latents
/// are denoised from the matching sigma). Progress reports `steps - start_step` total steps.
#[allow(clippy::too_many_arguments)]
pub fn denoise_with_progress(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    start_step: usize,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_with_progress_windowed(
        transformer,
        sampler_name,
        sigmas,
        seed,
        latents,
        pos_embeds,
        neg_embeds,
        guidance,
        width,
        height,
        start_step,
        AttentionBudget::UNBOUNDED,
        None,
        cancel,
        preview,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_with_progress_windowed(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    start_step: usize,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_with_progress_windowed_pag(
        transformer,
        sampler_name,
        sigmas,
        seed,
        latents,
        pos_embeds,
        neg_embeds,
        guidance,
        width,
        height,
        start_step,
        attention_budget,
        window_size,
        None,
        cancel,
        preview,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_with_progress_windowed_pag(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    start_step: usize,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    pag: Option<&PagResolved>,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_with_progress_windowed_pag_and_run(
        transformer,
        sampler_name,
        sigmas,
        seed,
        latents,
        pos_embeds,
        neg_embeds,
        guidance,
        width,
        height,
        start_step,
        attention_budget,
        window_size,
        pag,
        None,
        None,
        cancel,
        preview,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_with_progress_windowed_pag_and_run(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    start_step: usize,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    pag: Option<&PagResolved>,
    nag: Option<&mlx_gen::gen_core::NagConfig>,
    run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    // sc-2963 (rollout of sc-2957): run the MMDiT's fusable elementwise glue (adaLN affine, gated
    // residual, tanh-GELU FFN, RoPE rotation) through `mx.compile` — bit-exact (`max|Δ|=0`,
    // compile_parity.rs) and a per-step win at production geometry. Scoped + restored on drop by the
    // RAII guard (F-006) instead of leaking the render thread's setting into later work.
    let _compile_glue = crate::transformer::CompileGlueGuard::enable();
    let (lh, lw) = ((height / 16) as usize, (width / 16) as usize);
    let sliced = match run {
        Some(run) => run.plan().denoise_sigmas(),
        None => &sigmas[start_step.min(sigmas.len().saturating_sub(1))..],
    };
    let total_steps = sliced.len().saturating_sub(1);
    let effective_sampler = match run {
        Some(run) => Some(run.plan().sampler()),
        None => sampler_name,
    };
    let canonical_solver =
        mlx_gen::gen_core::sampling::canonical_solver_or_euler(effective_sampler);
    let mut eval_idx = 0usize;
    let num_blocks = transformer.num_blocks();
    let block_window = transformer.block_window(window_size, cancel)?;
    let attention = AttentionPlan::budgeted(attention_budget).with_cancel(cancel);
    mlx_gen::image_execution::policy_debug("qwen-image.attention", &attention.budget);
    // Preview (`PreviewSink`): emitted from this closure rather than from the engine-agnostic
    // sampler core, because only the provider knows the packed latent layout to project. The
    // closure sees the PRE-step latent, so frame 1 is essentially pure noise — the develop starts
    // grainy by construction. Numbering is by schedule position, not evaluation count; see
    // `preview::PreviewCounter`.
    let previews = mlx_gen::preview::PreviewCounter::new(sliced);
    // `None` joint mask: the prompt embeds carry no padding into the transformer, so parity is
    // proven maskless (see `build_joint_mask`). Qwen is flow-match (FLOW prediction) and feeds the
    // raw schedule sigma as the transformer timestep (Sigma convention).
    let predict = |latents: &Array, sigma: f32| -> Result<Array> {
        let (step_w, step_h, step_lh, step_lw, is_phase0_latent) = match run {
            Some(run) => {
                let (p0_w, p0_h) = run.plan().phase_output_size(0);
                let (p0_lh, p0_lw) = ((p0_h / 16) as usize, (p0_w / 16) as usize);
                let is_p0 = (p0_w, p0_h) != (width, height)
                    && latents.shape().get(1).copied() == Some((p0_lh * p0_lw) as i32);
                if is_p0 {
                    (p0_w, p0_h, p0_lh, p0_lw, true)
                } else {
                    (width, height, lh, lw, false)
                }
            }
            None => (width, height, lh, lw, false),
        };
        crate::preview::emit_preview(preview, &previews, sliced, sigma, latents, step_w, step_h);
        if let Some(config) = nag {
            let negative = neg_embeds.ok_or_else(|| {
                Error::Msg("qwen_image: NAG negative conditioning is missing".into())
            })?;
            return transformer.forward_windowed_nag(
                latents,
                pos_embeds,
                NagText { negative, config },
                sigma,
                step_lh,
                step_lw,
                &[],
                attention,
                block_window,
            );
        }
        let pos = transformer.forward_windowed(
            latents,
            pos_embeds,
            None,
            sigma,
            step_lh,
            step_lw,
            &[],
            attention,
            block_window,
        )?;
        let guided = match neg_embeds {
            Some(neg) => {
                let neg = transformer.forward_windowed(
                    latents,
                    neg,
                    None,
                    sigma,
                    step_lh,
                    step_lw,
                    &[],
                    attention,
                    block_window,
                )?;
                compute_guided_noise(&pos, &neg, guidance)?
            }
            None => pos.clone(),
        };
        let candidate_step = mlx_gen::gen_core::sampling::step_index_for_eval(
            canonical_solver,
            eval_idx,
            total_steps,
        );
        let low_res_plan = run.and_then(|r| r.plan().low_res_start().copied());
        let is_boundary_endpoint_eval =
            low_res_plan.is_some_and(|lr| is_phase0_latent && candidate_step >= lr.k);
        let step_idx = if is_boundary_endpoint_eval {
            low_res_plan.map_or(candidate_step, |lr| lr.k)
        } else {
            eval_idx += 1;
            candidate_step
        };
        let pag_scale = pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
        if pag_scale > 0.0 {
            if let Some(perturb_mask) =
                pag_perturb_block_flags(pag, num_blocks, step_idx, total_steps)
            {
                // Materialize `cond`/`guided` before building the 60-block perturbed graph so MLX
                // never holds two 60-block lazy graphs simultaneously.
                if neg_embeds.is_some() {
                    MlxExecPolicy::new().materialize_all([&pos, &guided])?;
                } else {
                    MlxExecPolicy::new().materialize(&pos)?;
                }
                let perturbed = transformer.forward_windowed_pag(
                    latents,
                    pos_embeds,
                    None,
                    sigma,
                    step_lh,
                    step_lw,
                    &[],
                    attention,
                    block_window,
                    Some(&perturb_mask),
                )?;
                return combine_pag_guidance(&guided, &pos, &perturbed, pag_scale);
            }
        }
        Ok(guided)
    };
    // img2img loops `range(start_step, steps)`: slice the schedule from the matching sigma so the
    // blended init latents are denoised from there (the fork's `init_time_step`). Cancellation, the
    // per-step `eval` (F-119), and progress live in `run_flow_sampler` (epic 7114 P3).
    match run {
        Some(run) => mlx_gen::run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name: effective_sampler,
                sigmas: sliced,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            &run.plan().denoise_spans(),
            Some(run),
            |_, _| {},
            predict,
            None,
        ),
        None => run_flow_sampler(
            SamplerRun {
                sampler_name,
                sigmas: sliced,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            predict,
        ),
    }
}

/// Qwen-Image **2512-Fun-Controlnet-Union** (pose) denoise loop (sc-8267 — replaces the InstantX
/// loop). Like [`denoise_with_progress`], but each step runs the base transformer with the VACE
/// control branch threaded in ([`QwenTransformer::forward_control`]): the branch computes its 5
/// per-block hints from the post-embedder streams + the (constant) packed 132-ch control context,
/// which the base adds into its image stream at `control_layers` scaled by `control_scale`. Under
/// true CFG the control forward runs once per guidance branch (positive + negative); the Lightning
/// CFG-off path (`neg_embeds = None`) runs it once. `control_scale = 0` reproduces the base T2I
/// forward (the zero-init `after_proj` + `+0` injection).
#[allow(clippy::too_many_arguments)]
pub fn denoise_control_with_progress(
    transformer: &QwenTransformer,
    controlnet: &QwenFunControlBranch,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    control_cond: &Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    control_scale: f32,
    width: u32,
    height: u32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_control_with_progress_windowed(
        transformer,
        controlnet,
        sampler_name,
        sigmas,
        seed,
        latents,
        control_cond,
        pos_embeds,
        neg_embeds,
        guidance,
        control_scale,
        width,
        height,
        AttentionBudget::UNBOUNDED,
        None,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_control_with_progress_windowed(
    transformer: &QwenTransformer,
    controlnet: &QwenFunControlBranch,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    control_cond: &Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    control_scale: f32,
    width: u32,
    height: u32,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_control_with_progress_windowed_pag(
        transformer,
        controlnet,
        sampler_name,
        sigmas,
        seed,
        latents,
        control_cond,
        pos_embeds,
        neg_embeds,
        guidance,
        control_scale,
        width,
        height,
        attention_budget,
        window_size,
        None,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_control_with_progress_windowed_pag(
    transformer: &QwenTransformer,
    controlnet: &QwenFunControlBranch,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    control_cond: &Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    control_scale: f32,
    width: u32,
    height: u32,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    pag: Option<&PagResolved>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_control_with_progress_windowed_pag_and_run(
        transformer,
        controlnet,
        sampler_name,
        sigmas,
        seed,
        latents,
        control_cond,
        pos_embeds,
        neg_embeds,
        guidance,
        control_scale,
        width,
        height,
        attention_budget,
        window_size,
        pag,
        None,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_control_with_progress_windowed_pag_and_run(
    transformer: &QwenTransformer,
    controlnet: &QwenFunControlBranch,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    control_cond: &Array,
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    control_scale: f32,
    width: u32,
    height: u32,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    pag: Option<&PagResolved>,
    run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    // Compiled elementwise glue (sc-2963), as in `denoise_with_progress`. Scoped + restored on drop
    // by the RAII guard (F-006) instead of leaking the render thread's setting into later work.
    let _compile_glue = crate::transformer::CompileGlueGuard::enable();
    let (lh, lw) = ((height / 16) as usize, (width / 16) as usize);
    let total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver = mlx_gen::gen_core::sampling::canonical_solver_or_euler(sampler_name);
    let mut eval_idx = 0usize;
    let num_blocks = transformer.num_blocks();
    let block_window = transformer.block_window(window_size, cancel)?;
    let attention = AttentionPlan::budgeted(attention_budget).with_cancel(cancel);
    mlx_gen::image_execution::policy_debug("qwen-image.attention", &attention.budget);
    observe_control_scale(control_scale);
    // Each step runs the base forward with the VACE control branch + the (constant) 132-ch control
    // context injected, scaled by `control_scale` (`= 0` reproduces base T2I). Under true CFG the
    // control forward runs once per guidance branch. Control is pose-only T2I (no img2img-with-control
    // path; F-122).
    let predict = |latents: &Array, sigma: f32| -> Result<Array> {
        let pos = transformer.forward_control_windowed(
            latents,
            pos_embeds,
            None,
            sigma,
            lh,
            lw,
            &[],
            Some((controlnet, control_cond)),
            control_scale,
            attention,
            block_window,
        )?;
        let guided = match neg_embeds {
            Some(neg) => {
                let neg = transformer.forward_control_windowed(
                    latents,
                    neg,
                    None,
                    sigma,
                    lh,
                    lw,
                    &[],
                    Some((controlnet, control_cond)),
                    control_scale,
                    attention,
                    block_window,
                )?;
                compute_guided_noise(&pos, &neg, guidance)?
            }
            None => pos.clone(),
        };
        let current_eval = eval_idx;
        eval_idx += 1;
        let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
            canonical_solver,
            current_eval,
            total_steps,
        );
        let pag_scale = pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
        if pag_scale > 0.0 {
            if let Some(perturb_mask) =
                pag_perturb_block_flags(pag, num_blocks, step_idx, total_steps)
            {
                if neg_embeds.is_some() {
                    MlxExecPolicy::new().materialize_all([&pos, &guided])?;
                } else {
                    MlxExecPolicy::new().materialize(&pos)?;
                }
                let perturbed = transformer.forward_control_windowed_pag(
                    latents,
                    pos_embeds,
                    None,
                    sigma,
                    lh,
                    lw,
                    &[],
                    Some((controlnet, control_cond)),
                    control_scale,
                    attention,
                    block_window,
                    Some(&perturb_mask),
                )?;
                return combine_pag_guidance(&guided, &pos, &perturbed, pag_scale);
            }
        }
        Ok(guided)
    };
    // Cancellation, the per-step `eval` (F-119), and progress live in `run_flow_sampler` (epic 7114).
    match run {
        Some(run) => mlx_gen::run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name,
                sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            &run.plan().denoise_spans(),
            Some(run),
            |_, _| {},
            predict,
            None,
        ),
        None => run_flow_sampler(
            SamplerRun {
                sampler_name,
                sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            predict,
        ),
    }
}

/// Qwen-Image-**Edit** dual-latent denoise loop, driven by a [`mlx_gen::DiffusionSampler`] (sc-2909). Each
/// step concatenates the noise latents with the (static) packed reference latents over the sequence
/// axis, runs the transformer with the reference `cond_grids` so the RoPE spans `[noise] +
/// references`, slices the velocity back to the noise prefix, then takes an Euler step. Port of
/// `QwenImageEdit.generate_image`'s loop.
///
/// `neg_embeds` selects the guidance mode (as in [`denoise_with_progress`]): `Some(neg)` = true CFG
/// (two forwards/step), `None` = CFG-off single forward (the Lightning fast path — the velocity is
/// the positive prediction; `guidance` is ignored).
#[allow(clippy::too_many_arguments)]
pub fn denoise_edit_with_progress(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    static_image_latents: &Array,
    cond_grids: &[(usize, usize)],
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_edit_with_progress_windowed(
        transformer,
        sampler_name,
        sigmas,
        seed,
        latents,
        static_image_latents,
        cond_grids,
        pos_embeds,
        neg_embeds,
        guidance,
        width,
        height,
        AttentionBudget::UNBOUNDED,
        None,
        cancel,
        preview,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_edit_with_progress_windowed(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    static_image_latents: &Array,
    cond_grids: &[(usize, usize)],
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_edit_with_progress_windowed_pag(
        transformer,
        sampler_name,
        sigmas,
        seed,
        latents,
        static_image_latents,
        cond_grids,
        pos_embeds,
        neg_embeds,
        guidance,
        width,
        height,
        attention_budget,
        window_size,
        None,
        cancel,
        preview,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_edit_with_progress_windowed_pag(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    static_image_latents: &Array,
    cond_grids: &[(usize, usize)],
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    pag: Option<&PagResolved>,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_edit_with_progress_windowed_pag_and_run(
        transformer,
        sampler_name,
        sigmas,
        seed,
        latents,
        static_image_latents,
        cond_grids,
        pos_embeds,
        neg_embeds,
        guidance,
        width,
        height,
        attention_budget,
        window_size,
        pag,
        None,
        None,
        cancel,
        preview,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_edit_with_progress_windowed_pag_and_run(
    transformer: &QwenTransformer,
    sampler_name: Option<&str>,
    sigmas: &[f32],
    seed: u64,
    latents: Array,
    static_image_latents: &Array,
    cond_grids: &[(usize, usize)],
    pos_embeds: &Array,
    neg_embeds: Option<&Array>,
    guidance: f32,
    width: u32,
    height: u32,
    attention_budget: AttentionBudget,
    window_size: Option<usize>,
    pag: Option<&PagResolved>,
    nag: Option<&mlx_gen::gen_core::NagConfig>,
    run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    cancel: &CancelFlag,
    preview: &PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    // sc-2963 (rollout of sc-2957): compiled elementwise glue in the Edit denoise loop too — see
    // `denoise_with_progress`. Bit-exact; scoped + restored on drop by the RAII guard (F-006).
    let _compile_glue = crate::transformer::CompileGlueGuard::enable();
    let (lh, lw) = ((height / 16) as usize, (width / 16) as usize);
    let total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver = mlx_gen::gen_core::sampling::canonical_solver_or_euler(sampler_name);
    let mut eval_idx = 0usize;
    let num_blocks = transformer.num_blocks();
    let block_window = transformer.block_window(window_size, cancel)?;
    let attention = AttentionPlan::budgeted(attention_budget).with_cancel(cancel);
    mlx_gen::image_execution::policy_debug("qwen-image.attention", &attention.budget);
    // Preview: identical to `denoise_with_progress`. The noise-prefix latent handed to this closure
    // IS the developing image — the reference tail is static conditioning and is not projected.
    let previews = mlx_gen::preview::PreviewCounter::new(sigmas);
    // Each step concatenates the noise latents with the (static) packed reference latents so the RoPE
    // spans `[noise] + references`, then slices the velocity back to the noise prefix. `None` joint
    // mask (as in T2I): the spliced prompt embeds are full-valid.
    let predict = |latents: &Array, sigma: f32| -> Result<Array> {
        crate::preview::emit_preview(preview, &previews, sigmas, sigma, latents, width, height);
        let noise_seq = latents.shape()[1];
        let hidden = concatenate_axis(&[latents, static_image_latents], 1)?;
        if let Some(config) = nag {
            let negative = neg_embeds.ok_or_else(|| {
                Error::Msg("qwen_image_edit: NAG negative conditioning is missing".into())
            })?;
            return slice_seq(
                &transformer.forward_windowed_nag(
                    &hidden,
                    pos_embeds,
                    NagText { negative, config },
                    sigma,
                    lh,
                    lw,
                    cond_grids,
                    attention,
                    block_window,
                )?,
                noise_seq,
            );
        }
        let pos = slice_seq(
            &transformer.forward_windowed(
                &hidden,
                pos_embeds,
                None,
                sigma,
                lh,
                lw,
                cond_grids,
                attention,
                block_window,
            )?,
            noise_seq,
        )?;
        let guided = match neg_embeds {
            Some(neg) => {
                let neg = slice_seq(
                    &transformer.forward_windowed(
                        &hidden,
                        neg,
                        None,
                        sigma,
                        lh,
                        lw,
                        cond_grids,
                        attention,
                        block_window,
                    )?,
                    noise_seq,
                )?;
                compute_guided_noise(&pos, &neg, guidance)?
            }
            None => pos.clone(),
        };
        let current_eval = eval_idx;
        eval_idx += 1;
        let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
            canonical_solver,
            current_eval,
            total_steps,
        );
        let pag_scale = pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
        if pag_scale > 0.0 {
            if let Some(perturb_mask) =
                pag_perturb_block_flags(pag, num_blocks, step_idx, total_steps)
            {
                if neg_embeds.is_some() {
                    MlxExecPolicy::new().materialize_all([&pos, &guided])?;
                } else {
                    MlxExecPolicy::new().materialize(&pos)?;
                }
                let perturbed = slice_seq(
                    &transformer.forward_windowed_pag(
                        &hidden,
                        pos_embeds,
                        None,
                        sigma,
                        lh,
                        lw,
                        cond_grids,
                        attention,
                        block_window,
                        Some(&perturb_mask),
                    )?,
                    noise_seq,
                )?;
                return combine_pag_guidance(&guided, &pos, &perturbed, pag_scale);
            }
        }
        Ok(guided)
    };
    // Cancellation, the per-step `eval` (the command-buffer-watchdog boundary), and progress live in
    // `run_flow_sampler` (epic 7114 P3).
    match run {
        Some(run) => mlx_gen::run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name,
                sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            &run.plan().denoise_spans(),
            Some(run),
            |_, _| {},
            predict,
            None,
        ),
        None => run_flow_sampler(
            SamplerRun {
                sampler_name,
                sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            predict,
        ),
    }
}

/// Build the per-block perturbation mask for `(step_index, total_steps)` when PAG is active on this
/// step (`step_scale > 0.0`), or `None` when inactive.
pub(crate) fn pag_perturb_block_flags(
    pag: Option<&PagResolved>,
    num_blocks: usize,
    step_index: usize,
    total_steps: usize,
) -> Option<Vec<bool>> {
    let pag = pag?;
    if pag.step_scale(step_index, total_steps) <= 0.0 {
        return None;
    }
    Some(
        (0..num_blocks)
            .map(|idx| pag.perturbs_block(idx as u32, step_index, total_steps))
            .collect(),
    )
}

/// Combine True-CFG (or raw cond) velocity with PAG: `guided + step_pag_scale * (cond - perturbed)`.
pub(crate) fn combine_pag_guidance(
    guided: &Array,
    cond: &Array,
    perturbed: &Array,
    pag_scale: f32,
) -> Result<Array> {
    Ok(add(
        guided,
        &multiply(&subtract(cond, perturbed)?, scalar(pag_scale))?,
    )?)
}

/// Slice the transformer velocity `[1, full_seq, 64]` back to the noise prefix `[1, n, 64]`. A
/// zero-copy strided split at the static boundary, vs the old per-step arange `take_axis` gather
/// (F-114).
fn slice_seq(x: &Array, n: i32) -> Result<Array> {
    Ok(split_sections(x, &[n], 1)?.swap_remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct DecodeSpy {
        output: Array,
        calls: Cell<usize>,
    }

    impl DecodeSpy {
        fn new(output: Array) -> Self {
            Self {
                output,
                calls: Cell::new(0),
            }
        }
    }

    impl LatentDecoder for DecodeSpy {
        fn input_latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
            Some(&mlx_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE)
        }

        fn decode(&self, _latents: &Array) -> Result<Array> {
            self.calls.set(self.calls.get() + 1);
            Ok(self.output.clone())
        }
    }

    fn decode_fixture() -> (Array, Array) {
        let native_latent = Array::from_slice(
            &(0..(16 * 4 * 6)).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 16, 4, 6],
        );
        let packed = pack_latents(&native_latent, 48, 32).unwrap();
        // NCTHW output makes the singleton-frame drop and NCHW→RGB interleave observable.
        let decoded = Array::from_slice(
            &[
                -1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, // R
                1.0, 0.5, 0.0, -0.5, -1.0, -0.25, // G
                -0.75, -0.25, 0.25, 0.75, -1.0, 1.0, // B
            ],
            &[1, 3, 1, 2, 3],
        );
        (packed, decoded)
    }

    fn legacy_decode_one(decoder: &dyn LatentDecoder, packed: &Array) -> Image {
        let unpacked = unpack_latents(packed, 48, 32).unwrap();
        let decoded = decoder
            .decode(&unpacked)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        decoded_to_image(&decoded).unwrap()
    }

    /// SC-18309 N1: exercise the real Qwen engine's unpack→decoder→RGB route, comparing the exact
    /// pre-seam native/no-override expression with `decode_and_collect`. The asymmetric per-channel
    /// fixture catches a lost singleton frame, NCHW/NHWC swap, dtype/readback change, or accidental
    /// selection of an override. The second arm pins the historical PiD precedence even when a
    /// native tiling plan is present (PiD's trait default forwards to its own decode unchanged).
    #[test]
    fn decode_engine_keeps_default_and_override_bytes_exact() {
        let (packed, decoded) = decode_fixture();
        let legacy_native = DecodeSpy::new(decoded.clone());
        let expected = legacy_decode_one(&legacy_native, &packed);

        let native = DecodeSpy::new(decoded.clone());
        let req = GenerationRequest {
            prompt: "decode parity".into(),
            width: 48,
            height: 32,
            ..Default::default()
        };
        let got = decode_and_collect(
            &native,
            None,
            None,
            &req,
            "qwen-image-test",
            1,
            17,
            48,
            32,
            &mut |_| {},
            |seed, _| {
                assert_eq!(seed, 17);
                Ok(packed.clone())
            },
        )
        .unwrap();
        assert_eq!(got, vec![expected]);
        assert_eq!(native.calls.get(), 1, "native default must decode once");

        let native = DecodeSpy::new(Array::zeros::<f32>(&[1, 3, 1, 2, 3]).unwrap());
        let pid_output = Array::from_slice(&vec![1.0f32; 3 * 4 * 5], &[1, 3, 4, 5]);
        let legacy_pid = DecodeSpy::new(pid_output.clone());
        let expected_pid = legacy_decode_one(&legacy_pid, &packed);
        let pid = DecodeSpy::new(pid_output);
        let tiling = TilingConfig::spatial_only(16, 4);
        let got = decode_and_collect(
            &native,
            Some(&pid),
            Some(&tiling),
            &req,
            "qwen-image-test",
            1,
            17,
            48,
            32,
            &mut |_| {},
            |_, _| Ok(packed.clone()),
        )
        .unwrap();
        assert_eq!(got, vec![expected_pid]);
        assert_eq!(native.calls.get(), 0, "PiD override must bypass native VAE");
        assert_eq!(pid.calls.get(), 1, "PiD override must decode once");
    }

    #[test]
    fn every_variant_uses_the_canonical_preamble_and_conditioning_boundary() {
        for (name, source) in [
            ("t2i", include_str!("model.rs")),
            ("control", include_str!("model_control.rs")),
            ("edit", include_str!("model_edit.rs")),
        ] {
            assert_eq!(
                source
                    .matches("crate::pipeline::resolve_request_rungs(req")
                    .count(),
                1,
                "{name} must use the canonical preamble exactly once"
            );
            assert!(
                !source.contains("crate::memory_strategy::resolve_window_size(req"),
                "{name} bypassed the canonical preamble"
            );
            assert_eq!(
                source
                    .matches("crate::pipeline::finish_conditioning(req")
                    .count(),
                1,
                "{name} must finish its real encode before the shared conditioning fault"
            );
            assert!(
                !source.contains("MemoryPhase::Conditioning"),
                "{name} bypassed the shared post-encode conditioning boundary"
            );
        }
    }

    #[test]
    fn slice_seq_matches_arange_gather() {
        // F-114: the zero-copy split-at-boundary must return exactly what the old arange `take_axis`
        // gather did — the leading n tokens, same values.
        let x = Array::from_slice(
            &(0..(5 * 2)).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 5, 2],
        );
        let got = slice_seq(&x, 3).unwrap();
        assert_eq!(got.shape(), &[1, 3, 2]);
        let idx = Array::from_slice(&[0i32, 1, 2], &[3]);
        let want = x.take_axis(&idx, 1).unwrap();
        assert!(mlx_rs::ops::array_eq(&got, &want, None)
            .unwrap()
            .item::<bool>());
    }

    #[test]
    fn noise_shape_is_packed() {
        let n = create_noise(0, 1024, 1024).unwrap();
        assert_eq!(n.shape(), &[1, 4096, 64]);
    }

    #[test]
    fn unpack_inverts_to_vae_latent_shape() {
        let packed = create_noise(0, 512, 768).unwrap(); // h=768,w=512
        let lat = unpack_latents(&packed, 512, 768).unwrap();
        // [1, 16, h/8, w/8]
        assert_eq!(lat.shape(), &[1, 16, 96, 64]);
    }

    #[test]
    fn pack_is_inverse_of_unpack() {
        let packed = create_noise(7, 512, 768).unwrap(); // [1, 48*32, 64]
        let vae_latent = unpack_latents(&packed, 512, 768).unwrap(); // [1,16,96,64]
        let repacked = pack_latents(&vae_latent, 512, 768).unwrap();
        assert_eq!(repacked.shape(), packed.shape());
        let (a, b) = (repacked.as_slice::<f32>(), packed.as_slice::<f32>());
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6));
    }

    #[test]
    fn qwen_schedule_shape_and_terminal() {
        let s = qwen_sigmas(4, 1024, 1024);
        assert_eq!(s.len(), 5);
        assert_eq!(*s.last().unwrap(), 0.0);
        // strictly decreasing over the shifted part (1.0 → … → terminal).
        assert!(s[..4].windows(2).all(|w| w[0] > w[1]));
        // terminal rescale forces the last shifted sigma to the terminal `0.02`.
        assert!((s[3] - 0.02).abs() < 1e-4, "got {}", s[3]);
        // first sigma stays at 1.0 (linspace start, shift fixes 1.0 -> 1.0).
        assert!((s[0] - 1.0).abs() < 1e-4, "got {}", s[0]);
    }

    #[test]
    fn init_time_step_matches_fork() {
        // txt2img: no/zero strength → 0.
        assert_eq!(init_time_step(4, None), 0);
        assert_eq!(init_time_step(4, Some(0.0)), 0);
        // floor(steps·strength), clamped to >= 1.
        assert_eq!(init_time_step(4, Some(0.6)), 2); // floor(2.4)
        assert_eq!(init_time_step(8, Some(0.5)), 4);
        assert_eq!(init_time_step(4, Some(0.1)), 1); // floor(0.4)=0 → max(1)
        assert_eq!(init_time_step(4, Some(1.0)), 4);
        assert_eq!(init_time_step(4, Some(2.0)), 4); // strength clamps to 1.0
    }

    #[test]
    fn blend_endpoints() {
        let clean = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2]);
        let noise = Array::from_slice(&[10.0f32, 20.0, 30.0, 40.0], &[1, 2, 2]);
        // sigma=0 → all clean; sigma=1 → all noise.
        let c = add_noise_by_interpolation(&clean, &noise, 0.0).unwrap();
        let n = add_noise_by_interpolation(&clean, &noise, 1.0).unwrap();
        assert_eq!(c.as_slice::<f32>(), clean.as_slice::<f32>());
        assert_eq!(n.as_slice::<f32>(), noise.as_slice::<f32>());
    }

    #[test]
    fn preprocess_init_image_shape_and_range() {
        // 2×2 RGB, no resize (target == source): pixels map [0,255] → [-1,1] NCHW.
        let img = Image {
            width: 2,
            height: 2,
            pixels: vec![0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255],
        };
        let pre = preprocess_init_image(&img, 2, 2).unwrap();
        assert_eq!(pre.shape(), &[1, 3, 2, 2]);
        let v = pre.as_slice::<f32>();
        assert!(v.iter().all(|&x| (-1.0..=1.0).contains(&x)));
        // first pixel (0,0,0) → -1 across channels; channel-planar NCHW so index 0,4,8 are R,G,B@(0,0).
        assert!((v[0] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn resolve_run_params_true_cfg_consumption() {
        // F-103: `true_cfg` and `guidance` name the same real-CFG knob for Qwen, so a caller-supplied
        // `true_cfg` must reach `RunParams.guidance` (wins), fall back to `guidance` when absent, and
        // land on `DEFAULT_GUIDANCE` only when both are unset — never silently dropped.
        let base = GenerationRequest {
            prompt: "x".into(),
            ..Default::default()
        };

        // true_cfg present → wins, even alongside a different `guidance`.
        let rp = resolve_run_params(
            &GenerationRequest {
                true_cfg: Some(7.5),
                guidance: Some(2.0),
                ..base.clone()
            },
            1024,
            1024,
        )
        .unwrap();
        assert_eq!(rp.guidance, 7.5, "true_cfg must win over guidance");

        // true_cfg absent → guidance fallback.
        let rp = resolve_run_params(
            &GenerationRequest {
                true_cfg: None,
                guidance: Some(2.0),
                ..base.clone()
            },
            1024,
            1024,
        )
        .unwrap();
        assert_eq!(
            rp.guidance, 2.0,
            "guidance is the fallback when true_cfg is absent"
        );

        // both absent → default.
        let rp = resolve_run_params(
            &GenerationRequest {
                true_cfg: None,
                guidance: None,
                ..base.clone()
            },
            1024,
            1024,
        )
        .unwrap();
        assert_eq!(
            rp.guidance, DEFAULT_GUIDANCE,
            "both unset falls back to DEFAULT_GUIDANCE"
        );
    }

    #[test]
    fn lightning_defaults_to_cfg_off_but_accepts_advanced_overrides() {
        let mut request = GenerationRequest {
            sampler: Some(LIGHTNING_SAMPLER.into()),
            ..Default::default()
        };
        let defaults = resolve_run_params(&request, 1024, 1024).unwrap();
        assert_eq!(defaults.guidance, 1.0);
        assert_eq!(defaults.sigmas, lightning_sigmas(defaults.steps));
        request.guidance = Some(1.5);
        request.scheduler_shift = Some(18.375);
        let overridden = resolve_run_params(&request, 1024, 1024).unwrap();
        assert_eq!(overridden.guidance, 1.5);
        assert_ne!(overridden.sigmas, defaults.sigmas);
    }

    #[test]
    fn request_memory_selects_exact_native_decode_geometry() {
        let none = GenerationRequest::default();
        assert!(decode_tiling(&none).is_none());

        let selected = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(384),
                decode_overlap: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        };
        let spatial = decode_tiling(&selected).unwrap().spatial.unwrap();
        assert_eq!(spatial.tile_px, 384);
        assert_eq!(spatial.overlap_px, 64);

        let defaults = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                tile_vae_decode: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let spatial = decode_tiling(&defaults).unwrap().spatial.unwrap();
        assert_eq!(
            spatial.tile_px,
            crate::memory_strategy::DECODE_TILE_EDGE as i32
        );
        assert_eq!(
            spatial.overlap_px,
            crate::memory_strategy::DECODE_OVERLAP as i32
        );
    }

    #[test]
    fn benchmark_scope_overrides_request_decode_geometry_without_leaking() {
        let scope = mlx_gen::diagnostics::begin_benchmark_request(
            "qwen-fixed-tile",
            "image_dit",
            &[],
            Some(mlx_gen::diagnostics::BenchmarkDecodeControl {
                spatial_tile_px: 256,
                spatial_overlap_px: 64,
                temporal_tile_frames: None,
                temporal_overlap_frames: None,
            }),
            |_| {},
        )
        .unwrap();
        let tiling = decode_tiling(&GenerationRequest::default()).unwrap();
        let spatial = tiling.spatial.unwrap();
        assert_eq!((spatial.tile_px, spatial.overlap_px), (256, 64));
        assert!(tiling.temporal.is_none());
        scope.finish();

        assert!(decode_tiling(&GenerationRequest::default()).is_none());
    }

    #[test]
    fn attention_budget_is_request_scoped() {
        assert_eq!(
            attention_budget(&GenerationRequest::default()).max_score_elements(),
            u64::MAX
        );
        let selected = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                chunk_attention: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            attention_budget(&selected).max_score_elements(),
            mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET
        );
        assert!(attention_budget(&selected).eval_per_chunk());
    }

    #[test]
    fn calibration_fault_is_request_local_and_phase_exact() {
        let plain = GenerationRequest::default();
        for phase in [
            mlx_gen::gen_core::MemoryPhase::Conditioning,
            mlx_gen::gen_core::MemoryPhase::Denoise,
            mlx_gen::gen_core::MemoryPhase::Decode,
        ] {
            assert!(calibration_fault(&plain, phase, "qwen_image").is_ok());
        }

        let injected = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                calibration_error_phase: Some(mlx_gen::gen_core::MemoryPhase::Denoise),
                calibration_fault_harness_authorized: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(calibration_fault(
            &injected,
            mlx_gen::gen_core::MemoryPhase::Conditioning,
            "qwen_image"
        )
        .is_ok());
        let error = calibration_fault(
            &injected,
            mlx_gen::gen_core::MemoryPhase::Denoise,
            "qwen_image",
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("qwen_image"));
        assert!(error.contains("Denoise"));
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn conditioning_fault_runs_each_route_then_allows_cleanup_and_warm_follow_up() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct DropWitness(Arc<AtomicUsize>);
        impl Drop for DropWitness {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let fault = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                calibration_error_phase: Some(mlx_gen::gen_core::MemoryPhase::Conditioning),
                calibration_fault_harness_authorized: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let plain = GenerationRequest::default();

        let failed_materializations = AtomicUsize::new(0);
        let materialize_error = finish_conditioning(&fault, "qwen_image", || {
            failed_materializations.fetch_add(1, Ordering::SeqCst);
            Err(Error::Msg("injected materialization failure".into()))
        })
        .unwrap_err()
        .to_string();
        assert_eq!(failed_materializations.load(Ordering::SeqCst), 1);
        assert_eq!(materialize_error, "injected materialization failure");
        assert!(
            !materialize_error.contains("Conditioning"),
            "the calibration fault must not replace a real conditioning evaluation failure"
        );

        // Base and Control build prompt conditioning; Edit additionally consumes reference
        // conditioning. Mutating both counters inside `finish_conditioning`'s materialization
        // callback is the weight-free witness that the injected error is post-conditioning for
        // every provider route.
        for (model_id, references_per_encode) in [
            ("qwen_image", 0),
            ("qwen_image_edit", 2),
            ("qwen_image_control", 0),
        ] {
            let prompts = AtomicUsize::new(0);
            let references = AtomicUsize::new(0);
            let text_drops = Arc::new(AtomicUsize::new(0));
            let heavy_drops = Arc::new(AtomicUsize::new(0));
            let text_drop_loader = Arc::clone(&text_drops);
            let heavy_drop_loader = Arc::clone(&heavy_drops);
            let residency: mlx_gen::Residency<DropWitness, DropWitness> =
                mlx_gen::Residency::sequential(
                    move || Ok(DropWitness(Arc::clone(&text_drop_loader))),
                    move |_| Ok(DropWitness(Arc::clone(&heavy_drop_loader))),
                );

            let staged_lifetimes = mlx_gen::gen_core::ComponentLifetimes::for_staged_schedule(
                mlx_gen::gen_core::StagedWeightSchedule::TwoStage,
            );
            let injected: Result<()> = residency
                .stage_driver(None, staged_lifetimes.clone(), true, false)
                .unwrap()
                .run_two_phase(
                    &fault.cancel,
                    false,
                    &mut |_| {},
                    |_| {
                        finish_conditioning(&fault, model_id, || {
                            prompts.fetch_add(1, Ordering::SeqCst);
                            references.fetch_add(references_per_encode, Ordering::SeqCst);
                            Ok(())
                        })
                    },
                    |_| Ok(()),
                    |_, _, _| panic!("conditioning fault must stop before heavy rendering"),
                );
            assert!(injected.unwrap_err().to_string().contains("Conditioning"));
            assert_eq!(prompts.load(Ordering::SeqCst), 1);
            assert_eq!(references.load(Ordering::SeqCst), references_per_encode);
            assert_eq!(text_drops.load(Ordering::SeqCst), 1);
            assert_eq!(heavy_drops.load(Ordering::SeqCst), 0);

            residency
                .stage_driver(None, staged_lifetimes, true, false)
                .unwrap()
                .run_two_phase(
                    &plain.cancel,
                    false,
                    &mut |_| {},
                    |_| {
                        finish_conditioning(&plain, model_id, || {
                            prompts.fetch_add(1, Ordering::SeqCst);
                            references.fetch_add(references_per_encode, Ordering::SeqCst);
                            Ok(())
                        })
                    },
                    |_| Ok(()),
                    |_, _, _| Ok(()),
                )
                .expect("a clean follow-up must succeed after the injected conditioning error");
            assert_eq!(prompts.load(Ordering::SeqCst), 2);
            assert_eq!(references.load(Ordering::SeqCst), references_per_encode * 2);
            assert_eq!(text_drops.load(Ordering::SeqCst), 2);
            assert_eq!(heavy_drops.load(Ordering::SeqCst), 1);
        }

        // Resident providers keep one warm pair. The same injected fault must leave that pair usable
        // by the next request instead of poisoning or rebuilding it.
        let text_loads = Arc::new(AtomicUsize::new(0));
        let heavy_loads = Arc::new(AtomicUsize::new(0));
        let materializations = AtomicUsize::new(0);
        let text_loader = Arc::clone(&text_loads);
        let heavy_loader = Arc::clone(&heavy_loads);
        let warm: mlx_gen::Residency<u8, u8> = mlx_gen::Residency::request_scoped(
            move |_| {
                text_loader.fetch_add(1, Ordering::SeqCst);
                Ok(1)
            },
            move |_, _| {
                heavy_loader.fetch_add(1, Ordering::SeqCst);
                Ok(2)
            },
        );
        let warm_lifetimes = mlx_gen::gen_core::ComponentLifetimes::for_staged_schedule(
            mlx_gen::gen_core::StagedWeightSchedule::TwoStage,
        );
        let injected: Result<()> = warm
            .stage_driver(None, warm_lifetimes.clone(), false, false)
            .unwrap()
            .run_two_phase(
                &fault.cancel,
                false,
                &mut |_| {},
                |_| {
                    finish_conditioning(&fault, "qwen_image", || {
                        materializations.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    })
                },
                |_| Ok(()),
                |_, _, _| panic!("conditioning fault must stop before rendering"),
            );
        assert!(injected.is_err());
        warm.stage_driver(None, warm_lifetimes, false, false)
            .unwrap()
            .run_two_phase(
                &plain.cancel,
                false,
                &mut |_| {},
                |_| {
                    finish_conditioning(&plain, "qwen_image", || {
                        materializations.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    })
                },
                |_| Ok(()),
                |heavy, _, _| {
                    assert_eq!(*heavy, 2);
                    Ok(())
                },
            )
            .expect("the already-warm pair must serve the follow-up request");
        assert_eq!(text_loads.load(Ordering::SeqCst), 1);
        assert_eq!(heavy_loads.load(Ordering::SeqCst), 1);
        assert_eq!(materializations.load(Ordering::SeqCst), 2);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED pipeline::tests::conditioning_fault_runs_each_route_then_allows_cleanup_and_warm_follow_up");
    }

    #[test]
    fn guided_noise_matches_positive_norm() {
        // when pos == neg, guided == pos (combined == pos, norm ratio == 1).
        let pos = Array::from_slice(&[3.0f32, 4.0, 0.0, 0.0], &[1, 2, 2]);
        let g = compute_guided_noise(&pos, &pos, 4.0).unwrap();
        let got = g.as_slice::<f32>();
        let want = pos.as_slice::<f32>();
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}

fn observe_control_scale(control_scale: f32) {
    mlx_gen::image_execution::scalar("qwen-image.control_scale", control_scale);
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;

    fn capture(observe: impl FnOnce()) -> mlx_gen::gen_core::generator::ExecutionIdentity {
        let descriptor = crate::model_control::descriptor();
        mlx_gen::image_execution::complete_image_attempt(
            &descriptor,
            &mlx_gen::CancelFlag::new(),
            || {
                mlx_gen::image_execution::policy_debug("test.output", &"rgb8");
                observe();
                mlx_gen::image_execution::sampled_native(
                    "test-metadata",
                    "resolved-sigmas",
                    mlx_rs::Dtype::Float32,
                    &[1.0, 0.5, 0.0],
                    17,
                );
                Ok(mlx_gen::GenerationOutput::Images(vec![mlx_gen::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }]))
            },
        )
        .unwrap()
        .execution
    }

    #[test]
    fn execution_control_strength_distinguishes_same_seed_and_schedule() {
        let weak = capture(|| observe_control_scale(0.25));
        let strong = capture(|| observe_control_scale(0.75));
        let weak = weak.resolved().unwrap();
        let strong = strong.resolved().unwrap();
        assert_eq!(weak.randomness, strong.randomness);
        assert_eq!(weak.schedule, strong.schedule);
        assert_ne!(weak.provider_choices, strong.provider_choices);
    }

    #[test]
    fn pag_guidance_and_step_masks_behave_as_specified() {
        let cap = crate::model::pag_capability();
        let resolved = mlx_gen::gen_core::resolve_pag(
            Some(&cap),
            "qwen_image",
            Some(&mlx_gen::gen_core::PagConfig {
                scale: 1.5,
                start: Some(0.0),
                stop: Some(0.5),
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();

        use mlx_gen::gen_core::sampling::{canonical_solver_or_euler, step_index_for_eval};
        let euler = canonical_solver_or_euler(None);
        assert_eq!(step_index_for_eval(euler, 0, 4), 0);
        assert_eq!(step_index_for_eval(euler, 2, 4), 2);
        for solver_name in ["heun", "dpmpp_sde"] {
            let solver = canonical_solver_or_euler(Some(solver_name));
            let steps: Vec<usize> = (0..8)
                .map(|eval_idx| step_index_for_eval(solver, eval_idx, 4))
                .collect();
            assert_eq!(steps, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        }
        let flags_step0 = pag_perturb_block_flags(Some(&resolved), 60, 0, 4).unwrap();
        assert_eq!(flags_step0.len(), 60);
        assert!(flags_step0[30]);
        assert!(!flags_step0[0]);
        // step 2 is at progress 0.5 == stop -> inactive.
        assert!(pag_perturb_block_flags(Some(&resolved), 60, 2, 4).is_none());

        let guided = Array::from_slice(&[2.0f32, 4.0], &[1, 2]);
        let cond = Array::from_slice(&[3.0f32, 6.0], &[1, 2]);
        let perturbed = Array::from_slice(&[1.0f32, 2.0], &[1, 2]);
        let out = combine_pag_guidance(&guided, &cond, &perturbed, 1.5).unwrap();
        // guided + 1.5 * (cond - perturbed) = [2 + 3, 4 + 6] = [5, 10]
        assert_eq!(out.as_slice::<f32>(), &[5.0, 10.0]);
    }
}
