//! SD3.5 text-to-image sampling pipeline (E5, sc-7864): tokenization → triple-TE conditioning →
//! seeded latent noise → flow-match Euler denoise (with true-CFG) → VAE decode → RGB8.
//!
//! ## Sampler / shift / CFG
//!
//! * **Flow-match Euler with static shift 3.0.** SD3.5-Large's `scheduler/scheduler_config.json`
//!   pins `FlowMatchEulerDiscreteScheduler { shift: 3.0 }` with no dynamic shifting, so the schedule
//!   is [`FlowMatchEuler::for_static_shift(steps, 3.0)`] — identical to the Z-Image-Turbo path. An
//!   unset `req.scheduler` keeps that native schedule byte-exact; a curated name re-shapes σ over the
//!   same `mu = ln(3)` (epic 7114).
//! * **Timestep convention.** The MMDiT embeds the diffusers-scale timestep `sigma * 1000` (the
//!   scheduler's `num_train_timesteps`). The unified flow sampler hands the predict closure
//!   `ms.timestep(σ) = σ` (the `Sigma` convention); the closure scales it to `σ·1000` before the
//!   forward. The Euler update itself stays in σ-space (`x += (σ_{t+1}-σ_t)·v`).
//! * **True CFG.** SD3.5-Large is a true-CFG model: each step runs TWO forwards (cond + uncond) and
//!   combines `pred = uncond + scale·(cond − uncond)`. The uncond branch conditions on the
//!   (empty/negative) prompt's triple-TE embedding. `guidance_scale` defaults to 3.5.

use mlx_gen::gen_core::NagConfig;
use mlx_gen::img2img::{add_noise_by_interpolation, init_time_step, preprocess_init_image};
use mlx_gen::{
    run_flow_sampler_with_latent_hook, CancelFlag, Error, FlowMatchEuler, Image, PreviewSink,
    Progress, Result, SamplerRun, TimestepConvention,
};
use mlx_rs::ops::{add, concatenate_axis, multiply, subtract};
use mlx_rs::{random, Array, Dtype};

use mlx_gen_sdxl::tokenizer::ClipBpeTokenizer;
use mlx_gen_z_image::vae::Vae;

use crate::loader::{Sd3ClipPad, CLIP_MAX_LENGTH};
use crate::text::{Sd3Conditioning, Sd3TextEncoders};
use crate::transformer::{Sd3Nag, Sd3Transformer};

/// SD3.5 latent channel count.
pub const LATENT_CHANNELS: i32 = 16;
/// VAE spatial downsample (latent edge is image/8).
pub const SPATIAL_SCALE: u32 = 8;
/// diffusers `num_train_timesteps` — the MMDiT embeds `sigma * 1000`.
pub const NUM_TRAIN_TIMESTEPS: f32 = 1000.0;
/// SD3.5-Large static flow-match shift (`scheduler_config.json` `shift = 3.0`, no dynamic shifting).
pub const SCHEDULE_SHIFT: f32 = 3.0;

/// Resolve SD3.5's native or curated flow schedule over its static model shift.  The `normal`
/// endpoint is intentionally the same as the frozen native fixture; other curated names may
/// redistribute interior steps but must never lose the static shift.
pub(crate) fn resolve_sd3_sigmas(
    scheduler: Option<&str>,
    steps: usize,
    shift: Option<f32>,
) -> Result<Vec<f32>> {
    let native = mlx_gen::gen_core::sampling::sd3_sigmas(steps, SCHEDULE_SHIFT);
    Ok(mlx_gen::resolve_flow_schedule_with_shift(
        scheduler,
        shift,
        SCHEDULE_SHIFT.ln(),
        steps,
        &native,
    )?)
}

/// Seeded txt2img latent noise — shape `[1, 16, height/8, width/8]`, f32. diffusers
/// `randn_tensor([B, 16, H/8, W/8])`; we draw f32 via `mx.random.normal` keyed on `seed`.
pub fn create_noise(seed: u64, width: u32, height: u32) -> Result<Array> {
    let key = random::key(seed)?;
    let shape = [
        1,
        LATENT_CHANNELS,
        (height / SPATIAL_SCALE) as i32,
        (width / SPATIAL_SCALE) as i32,
    ];
    Ok(random::normal::<f32>(&shape[..], None, None, Some(&key))?)
}

/// Tokenize one prompt for CLIP into the raw (unpadded, capped-at-77) int32 id sequence. The
/// **empty** prompt is NOT special-cased: `ClipBpeTokenizer::tokenize("")` returns `[BOS, EOS]` (BOS
/// is always prepended, EOS always appended), which after padding is exactly diffusers
/// `tokenizer("", padding="max_length")`. This is load-bearing for the true-CFG uncond branch of
/// every default (unset-negative) render — an earlier `is_empty() → Vec::new()` shortcut produced
/// 77×EOS with NO BOS, changing every hidden state and shifting the pooled-at-argmax EOS selection
/// from index 1 to 0 (F-004; same bug family as z-image sc-8958).
///
/// An over-long prompt is **truncated** here, deliberately: SD3.5 carries its long-form prompt on
/// the 256-token T5 lane, and diffusers' `_get_clip_prompt_embeds` likewise tokenizes CLIP with
/// `truncation=True, max_length=77`. The two CLIP lanes (L and bigG) share this one id sequence.
fn clip_token_ids(tokenizer: &ClipBpeTokenizer, prompt: &str) -> Result<Vec<i32>> {
    let mut ids = tokenizer.tokenize(prompt)?;
    if ids.len() > CLIP_MAX_LENGTH {
        ids.truncate(CLIP_MAX_LENGTH);
        // sc-20528: restore the EOS the truncation just cut off. Until sc-20528,
        // `ClipBpeTokenizer::tokenize` capped at 77 itself and wrote eos into the last slot; it now
        // returns the full encoding (SDXL windows it instead), so a bare `truncate` would hand the
        // encoder `[BOS, 76 content]` with NO end-of-text token. `ClipTextEncoder::forward` pools
        // at `argmax(row)` — EOS is the highest CLIP id, so with no EOS present the pooled vector
        // (SD3's adaLN conditioning, and half of the 2048-wide pooled projection) would be gathered
        // at whichever content token happened to hold the largest id: silent quality loss on every
        // >77-token SD3.5 render and on SD3 LoRA training captions. Terminating the window keeps
        // the pre-sc-20528 ids byte-for-byte.
        ids[CLIP_MAX_LENGTH - 1] = tokenizer.eos_id();
    }
    Ok(ids)
}

/// Right-pad a raw CLIP id sequence to a fixed `[1, 77]` int32 row with `pad_id`
/// (diffusers `padding="max_length", max_length=77`). The pad token DIFFERS per encoder — CLIP-L
/// pads with eos (49407), OpenCLIP-bigG with `!` (0) — see [`Sd3ClipPad`] (sc-9581).
fn pad_clip_row(ids: &[i32], pad_id: i32) -> Array {
    let mut row = ids.to_vec();
    row.resize(CLIP_MAX_LENGTH, pad_id);
    Array::from_slice(&row, &[1, CLIP_MAX_LENGTH as i32])
}

/// Encode one prompt into SD3.5 conditioning (`pooled [1,2048]`, `context [1,333,4096]`) via the
/// triple-TE aggregator. CLIP ids are padded to 77; T5 ids to 256 (the gen-core T5 tokenizer's
/// `pad_to_max_length`). T5 runs unmasked (diffusers default).
///
/// CLIP-L and bigG share ONE BPE tokenizer (identical token sequence), but SD3.5 pads them with
/// DIFFERENT pad tokens: L with eos (49407), bigG with `!` (0). Tokenize once, then pad each row with
/// its encoder's pad id (`clip_pad`) — padding bigG with eos corrupts its penultimate hidden on every
/// pad slot and thus the joint context for any sub-77-token prompt (sc-9581, mirrors candle-gen-sd3).
pub fn encode_prompt(
    encoders: &Sd3TextEncoders,
    clip_tokenizer: &ClipBpeTokenizer,
    clip_pad: Sd3ClipPad,
    t5_tokenizer: &mlx_gen::tokenizer::TextTokenizer,
    prompt: &str,
) -> Result<Sd3Conditioning> {
    let clip_ids = clip_token_ids(clip_tokenizer, prompt)?;
    let clip_l_row = pad_clip_row(&clip_ids, clip_pad.pad_l);
    let clip_g_row = pad_clip_row(&clip_ids, clip_pad.pad_g);
    let t5 = t5_tokenizer.tokenize(prompt)?;
    let (t5_ids, _t5_mask) = mlx_gen::tokenizer::to_arrays(&t5);
    encoders.encode(&clip_l_row, &clip_g_row, &t5_ids, None)
}

/// The shared flow-match Euler denoise core over an explicit `sigmas` slice — the true-CFG predict
/// closure + the unified sampler. Runs the MMDiT once (cond) or twice (cond + uncond → `uncond +
/// scale·(cond − uncond)`) per step; the Euler step advances the latents in σ-space; the MMDiT
/// timestep is `σ·1000`. txt2img passes the full schedule ([`denoise_cfg`]); img2img passes the tail
/// `sigmas[start..]` from a noised init latent ([`denoise_img2img_cfg`]).
#[allow(clippy::too_many_arguments)]
fn denoise_over_sigmas(
    transformer: &Sd3Transformer,
    sigmas: &[f32],
    sampler_name: Option<&str>,
    seed: u64,
    latents: Array,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    attention: mlx_gen::attention::AttentionPlan<'_>,
    transformer_window: Option<usize>,
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let predict = |x: &Array, timestep: f32| -> Result<Array> {
        // The unified flow sampler hands `timestep = σ`; the MMDiT embeds `σ·1000`.
        let t = Array::from_slice(&[timestep * NUM_TRAIN_TIMESTEPS], &[1]);
        let window = transformer_window.map(|size| (size, cancel));
        let pred_cond =
            transformer.forward_inference(x, &cond.context, &cond.pooled, &t, attention, window)?;
        match uncond {
            Some(uc) if guidance_scale != 1.0 => {
                let pred_uncond = transformer.forward_inference(
                    x,
                    &uc.context,
                    &uc.pooled,
                    &t,
                    attention,
                    window,
                )?;
                // pred = uncond + scale·(cond − uncond).
                let delta = subtract(&pred_cond, &pred_uncond)?;
                Ok(add(
                    &pred_uncond,
                    &multiply(&delta, Array::from_slice(&[guidance_scale], &[1]))?,
                )?)
            }
            _ => Ok(pred_cond),
        }
    };
    let previews = mlx_gen::preview::PreviewCounter::new(sigmas);
    run_flow_sampler_with_latent_hook(
        SamplerRun {
            sampler_name,
            sigmas,
            seed,
            cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        latents,
        |latents, sigma| {
            crate::preview::emit_preview(preview, &previews, sigmas, sigma, latents);
        },
        predict,
    )
}

/// One flow-match Euler denoise with **true CFG** + progress + cooperative cancellation. Each step
/// runs the MMDiT twice (cond + uncond) and combines `uncond + scale·(cond − uncond)`; the Euler
/// step then advances the latents in σ-space. The MMDiT timestep is `σ·1000`.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    latents: Array,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_cfg_with_preview(
        transformer,
        scheduler,
        sampler_name,
        seed,
        latents,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        &PreviewSink::default(),
    )
}

/// [`denoise_cfg`] with an optional best-effort per-outer-step preview sink.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg_with_preview(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    latents: Array,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Array> {
    denoise_cfg_with_memory(
        transformer,
        scheduler,
        sampler_name,
        seed,
        latents,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        preview,
        mlx_gen::attention::AttentionPlan::UNBOUNDED,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_cfg_with_memory(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    latents: Array,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    attention: mlx_gen::attention::AttentionPlan<'_>,
    transformer_window: Option<usize>,
) -> Result<Array> {
    denoise_over_sigmas(
        transformer,
        &scheduler.sigmas,
        sampler_name,
        seed,
        latents,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        preview,
        attention,
        transformer_window,
    )
}

/// **img2img latent-init** (epic 8588 slice A4, sc-10189) — reference-guided generation on SD3.5.
/// VAE-encode `init` into the same normalized 16-ch latent space as [`create_noise`] (SD3.5's VAE
/// `encode` returns `(mean − shift)·scale`, matching diffusers' `StableDiffusion3Img2ImgPipeline`),
/// blend `(1 − σ_k)·clean + σ_k·noise` at the start sigma `σ_k = sigmas[k]`, and run the true-CFG
/// flow-match Euler sampler over the tail `sigmas[k..]`. `strength` is reference fidelity in the fork's
/// [`init_time_step`] convention (`k = max(1, ⌊num_steps·strength⌋)`): higher strength → later start →
/// fewer denoise steps → the output stays closer to the reference; `strength ≤ 0` degenerates to a full
/// txt2img (`k = 0`, identical to [`denoise_cfg`]). Unlike the packed Qwen-Image / Z-Image path, the
/// SD3.5 MMDiT patchifies internally, so the clean latent is used **unpacked** `[1, 16, H/8, W/8]`
/// (matching `create_noise`) — no pre-pack. Shares the true-CFG predict core with [`denoise_cfg`], so
/// Large/Medium run two forwards/step and the distilled Large-Turbo runs one (`guidance == 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn denoise_img2img_cfg(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    vae: &Vae,
    init: &Image,
    strength: f32,
    width: u32,
    height: u32,
    steps: usize,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_img2img_cfg_with_preview(
        transformer,
        scheduler,
        sampler_name,
        seed,
        vae,
        init,
        strength,
        width,
        height,
        steps,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        &PreviewSink::default(),
    )
}

/// [`denoise_img2img_cfg`] with an optional best-effort per-outer-step preview sink.
#[allow(clippy::too_many_arguments)]
pub fn denoise_img2img_cfg_with_preview(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    vae: &Vae,
    init: &Image,
    strength: f32,
    width: u32,
    height: u32,
    steps: usize,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Array> {
    denoise_img2img_cfg_with_memory(
        transformer,
        scheduler,
        sampler_name,
        seed,
        vae,
        init,
        strength,
        width,
        height,
        steps,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        preview,
        mlx_gen::attention::AttentionPlan::UNBOUNDED,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_img2img_cfg_with_memory(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    vae: &Vae,
    init: &Image,
    strength: f32,
    width: u32,
    height: u32,
    steps: usize,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    attention: mlx_gen::attention::AttentionPlan<'_>,
    transformer_window: Option<usize>,
) -> Result<Array> {
    let clean = encode_reference(vae, init, width, height)?;
    denoise_img2img_from_clean_cfg_with_memory(
        transformer,
        scheduler,
        sampler_name,
        seed,
        &clean,
        strength,
        width,
        height,
        steps,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        preview,
        attention,
        transformer_window,
    )
}

/// Encode the seed-independent SD3 img2img reference into its normalized clean latent. Callers
/// producing multiple outputs must materialize and reuse this value across their per-seed loop.
pub fn encode_reference(vae: &Vae, init: &Image, width: u32, height: u32) -> Result<Array> {
    // Reference → clean latent [1, 16, H/8, W/8]. `Vae::encode` returns the normalized `(mean−shift)·
    // scale` latent (the same space as `create_noise`); SD3.5's MMDiT patchifies internally, so keep it
    // unpacked.
    let image_nchw = preprocess_init_image(init, width, height)?;
    vae.encode(&image_nchw)
}

/// Per-seed img2img denoise from an already encoded clean reference latent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_img2img_from_clean_cfg_with_memory(
    transformer: &Sd3Transformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    seed: u64,
    clean: &Array,
    strength: f32,
    width: u32,
    height: u32,
    steps: usize,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    attention: mlx_gen::attention::AttentionPlan<'_>,
    transformer_window: Option<usize>,
) -> Result<Array> {
    let noise = create_noise(seed, width, height)?;

    // Start step from strength; blend clean⊕noise at σ_k, then denoise sigmas[k..]. The schedule has
    // `steps + 1` sigmas, so clamp the start index inside it (strength ≥ 1 → the last usable step).
    let start = init_time_step(steps, Some(strength)).min(scheduler.sigmas.len().saturating_sub(1));
    let x_start = add_noise_by_interpolation(clean, &noise, scheduler.sigmas[start])?;
    denoise_over_sigmas(
        transformer,
        &scheduler.sigmas[start..],
        sampler_name,
        seed,
        x_start,
        cond,
        uncond,
        guidance_scale,
        cancel,
        on_progress,
        preview,
        attention,
        transformer_window,
    )
}

/// Planned flow-match denoise over `run.plan().denoise_sigmas()` and `run.plan().denoise_spans()`,
/// driving phase transitions via `run_flow_sampler_with_phase_transition_spans` (`SW-6946`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_planned_with_memory(
    transformer: &Sd3Transformer,
    run: &mlx_gen::gen_core::RenderRun<'_, '_>,
    sampler_name: Option<&str>,
    seed: u64,
    latents: Array,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    nag: Option<&NagConfig>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    attention: mlx_gen::attention::AttentionPlan<'_>,
    transformer_window: Option<usize>,
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let sigmas = run.plan().denoise_sigmas();
    let spans = run.plan().denoise_spans();
    // NAG (SW-7519) runs with CFG off: one forward whose text stream carries `[positive ; negative]`
    // context rows, the negative riding the `uncond` encode.
    let nag_context = match (nag, uncond) {
        (Some(config), Some(negative)) => Some((
            config,
            concatenate_axis(&[&cond.context, &negative.context], 1)?,
        )),
        (Some(_), None) => {
            return Err(Error::Msg(
                "sd3: NAG needs the negative conditioning".into(),
            ))
        }
        (None, _) => None,
    };
    let predict = |x: &Array, timestep: f32| -> Result<Array> {
        let t = Array::from_slice(&[timestep * NUM_TRAIN_TIMESTEPS], &[1]);
        let window = transformer_window.map(|size| (size, cancel));
        if let Some((config, context)) = &nag_context {
            return transformer.forward_guided(
                x,
                context,
                &cond.pooled,
                &t,
                attention,
                window,
                Some(Sd3Nag {
                    config,
                    positive_rows: cond.context.shape()[1],
                }),
            );
        }
        let pred_cond =
            transformer.forward_inference(x, &cond.context, &cond.pooled, &t, attention, window)?;
        match uncond {
            Some(uc) if guidance_scale != 1.0 => {
                let pred_uncond = transformer.forward_inference(
                    x,
                    &uc.context,
                    &uc.pooled,
                    &t,
                    attention,
                    window,
                )?;
                let delta = subtract(&pred_cond, &pred_uncond)?;
                Ok(add(
                    &pred_uncond,
                    &multiply(&delta, Array::from_slice(&[guidance_scale], &[1]))?,
                )?)
            }
            _ => Ok(pred_cond),
        }
    };
    let previews = mlx_gen::preview::PreviewCounter::new(sigmas);
    mlx_gen::run_flow_sampler_with_phase_transition_spans(
        SamplerRun {
            sampler_name: sampler_name.or_else(|| Some(run.plan().sampler())),
            sigmas,
            seed,
            cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        latents,
        &spans,
        Some(run),
        |latents, sigma| {
            crate::preview::emit_preview_for_plan(
                preview,
                &previews,
                sigmas,
                sigma,
                latents,
                run.plan(),
            );
        },
        predict,
        None,
    )
}

/// Per-seed planned img2img denoise from an already encoded clean reference latent at the phase-0
/// spatial dimensions `(phase0_width, phase0_height)` (`§6.13`, `M3`, `SW-6946`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_img2img_from_clean_planned_with_memory(
    transformer: &Sd3Transformer,
    run: &mlx_gen::gen_core::RenderRun<'_, '_>,
    sampler_name: Option<&str>,
    seed: u64,
    clean: &Array,
    phase0_width: u32,
    phase0_height: u32,
    cond: &Sd3Conditioning,
    uncond: Option<&Sd3Conditioning>,
    guidance_scale: f32,
    nag: Option<&NagConfig>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    attention: mlx_gen::attention::AttentionPlan<'_>,
    transformer_window: Option<usize>,
) -> Result<Array> {
    let noise = create_noise(seed, phase0_width, phase0_height)?;
    let sigmas = run.plan().denoise_sigmas();
    let x_start = add_noise_by_interpolation(clean, &noise, sigmas[0])?;
    denoise_planned_with_memory(
        transformer,
        run,
        sampler_name,
        seed,
        x_start,
        cond,
        uncond,
        guidance_scale,
        nag,
        cancel,
        on_progress,
        preview,
        attention,
        transformer_window,
    )
}

/// VAE-decode the final `[1,16,H/8,W/8]` latent → an RGB8 [`Image`]. The de-norm (`z/scale + shift`)
/// is applied inside [`Vae::decode`] (the reused Z-Image VAE with SD3.5's factors), so the raw latent
/// is handed straight through.
pub fn decode_to_image(vae: &Vae, latents: &Array) -> Result<Image> {
    let decoded = vae.decode(latents)?.as_dtype(Dtype::Float32)?;
    mlx_gen::image::decoded_to_image(&decoded)
}

pub(crate) fn decode_to_image_tiled(
    vae: &Vae,
    latents: &Array,
    tiling: Option<&mlx_gen::tiling::TilingConfig>,
    cancel: &CancelFlag,
) -> Result<Image> {
    let decoded = match tiling {
        Some(config) => vae.decode_tiled(latents, config, Some(cancel))?,
        None => vae.decode(latents)?,
    }
    .as_dtype(Dtype::Float32)?;
    mlx_gen::image::decoded_to_image(&decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::transforms::eval;

    use crate::loader::{resolve_clip_pad_id, CLIP_EOS_ID};

    /// Build a tiny synthetic CLIP BPE tokenizer (no real weights) whose special tokens match the
    /// real CLIP vocab ids so [`CLIP_EOS_ID`] (= EOS = 49407) behaves identically. Enough vocab to
    /// tokenize a short ASCII prompt; the empty prompt needs only BOS/EOS. Also writes a `!` (0)
    /// entry + a `tokenizer_config.json` (`pad_token`) so [`resolve_clip_pad_id`] can be exercised.
    /// Written to a unique temp dir and loaded through the real [`ClipBpeTokenizer::from_dir`] path so
    /// this exercises production code (matching the crate's `std::env::temp_dir()` test convention).
    /// `pad_token` selects the config's pad string (`"!"` = bigG, `"<|endoftext|>"` = L).
    fn synthetic_clip_tokenizer_dir(
        tmp: &tempfile::TempDir,
        tag: &str,
        pad_token: &str,
    ) -> std::path::PathBuf {
        let dir = tmp.path().join(format!("mlx_gen_sd3_clip_tok_{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        // Vocab: the two specials at their real CLIP ids, `!` at 0 (bigG's pad), plus a few
        // SINGLE-character `</w>` word tokens. The synthetic `merges.txt` has NO merges, so the
        // char-level BPE leaves each word as its per-character sub-tokens; only single-char words
        // (which become one `<char></w>` unigram) map to a vocab entry. A multi-char word like
        // `"fox"` would BPE to `["f", "o", "x</w>"]` — none in this vocab — and error. So the
        // non-empty test prompt below uses only single-char words (`"a b"`).
        let vocab = serde_json::json!({
            "!": 0,
            "<|startoftext|>": 49406,
            "<|endoftext|>": 49407,
            "a</w>": 320,
            "b</w>": 321,
        });
        std::fs::write(dir.join("vocab.json"), vocab.to_string()).unwrap();
        // merges.txt: a header line + no merges (single-token words need none).
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({ "pad_token": pad_token }).to_string(),
        )
        .unwrap();
        dir
    }

    fn synthetic_clip_tokenizer(tmp: &tempfile::TempDir) -> ClipBpeTokenizer {
        ClipBpeTokenizer::from_dir(synthetic_clip_tokenizer_dir(tmp, "l", "<|endoftext|>")).unwrap()
    }

    #[test]
    fn empty_prompt_clip_ids_keep_bos_and_match_tokenize_path() {
        let tmp = tempfile::tempdir().unwrap();
        // F-004 (default-run, no real weights): the empty (uncond) prompt must NOT be special-cased.
        // The padded row must equal the padded `tokenize("")` path and begin with BOS (49406) then
        // EOS (49407) — NOT 77×EOS-with-no-BOS as the removed `is_empty() → Vec::new()` shortcut did.
        let tok = synthetic_clip_tokenizer(&tmp);

        // tokenize("") is [BOS, EOS].
        assert_eq!(tok.tokenize("").unwrap(), vec![49406, 49407]);

        // The L path pads with eos (49407).
        let ids = pad_clip_row(&clip_token_ids(&tok, "").unwrap(), CLIP_EOS_ID);
        eval([&ids]).unwrap();
        let row = ids.as_slice::<i32>();
        assert_eq!(row.len(), CLIP_MAX_LENGTH);
        // First slot is BOS, second is EOS, remainder padded with EOS/pad.
        assert_eq!(row[0], 49406, "empty-prompt uncond row must START with BOS");
        assert_eq!(row[1], CLIP_EOS_ID, "second id is EOS");
        assert!(
            row[2..].iter().all(|&x| x == CLIP_EOS_ID),
            "the tail is EOS/pad"
        );
        // The buggy path would have produced row[0] == EOS (no BOS) — assert we are NOT that.
        assert_ne!(
            row[0], CLIP_EOS_ID,
            "regression: empty-prompt row must not be 77×EOS (missing BOS)"
        );

        // Equivalence with the general tokenize(...) → pad path applied by hand.
        let mut expected = tok.tokenize("").unwrap();
        expected.resize(CLIP_MAX_LENGTH, CLIP_EOS_ID);
        assert_eq!(
            row,
            expected.as_slice(),
            "padded tokenize(\"\") matches by-hand"
        );
    }

    /// sc-20528: a prompt past CLIP's window must still END in EOS. `ClipBpeTokenizer::tokenize`
    /// used to cap at 77 and write eos into the last slot; it now returns the full encoding, so
    /// `clip_token_ids`' truncation has to re-terminate the window itself. Without that, the row is
    /// `[BOS, 76 content]` and `ClipTextEncoder::forward`'s `argmax` EOS-pooling gathers at an
    /// arbitrary content token — silently wrong adaLN conditioning on long SD3.5 prompts and on SD3
    /// LoRA training captions (`training.rs` → `encode_prompt`).
    #[test]
    fn over_long_prompt_truncates_to_an_eos_terminated_window() {
        let tmp = tempfile::tempdir().unwrap();
        let tok = synthetic_clip_tokenizer(&tmp);
        // The synthetic vocab holds only single-char words, so "a " x100 is a legal ~100-word prompt.
        let prompt = "a ".repeat(100);

        // The tokenizer itself no longer caps — that is what makes the re-termination load-bearing.
        assert_eq!(tok.tokenize(&prompt).unwrap().len(), 102, "BOS + 100 + EOS");
        assert_eq!(
            tok.eos_id(),
            CLIP_EOS_ID,
            "synthetic eos is the real CLIP eos"
        );

        let ids = clip_token_ids(&tok, &prompt).unwrap();
        assert_eq!(ids.len(), CLIP_MAX_LENGTH, "exactly one CLIP window");
        assert_eq!(ids[0], 49406, "the window still opens with BOS");
        assert_eq!(
            ids[CLIP_MAX_LENGTH - 1],
            CLIP_EOS_ID,
            "the truncated window must be EOS-terminated"
        );
        assert!(
            ids[1..CLIP_MAX_LENGTH - 1].iter().all(|&t| t == 320),
            "the surviving 75 slots are content"
        );
        // EOS appears exactly once, at the end — so `argmax` pools at the true end of text.
        assert_eq!(
            ids.iter().position(|&t| t == CLIP_EOS_ID),
            Some(CLIP_MAX_LENGTH - 1),
            "argmax EOS-pooling must land on the final slot"
        );
    }

    /// The other half of the contract: a prompt inside the window is passed through untouched, so
    /// every ≤77-token SD3.5 render keeps its pre-sc-20528 ids byte for byte.
    #[test]
    fn short_prompt_clip_ids_are_the_tokenizer_encoding_verbatim() {
        let tmp = tempfile::tempdir().unwrap();
        let tok = synthetic_clip_tokenizer(&tmp);
        for prompt in ["", "a", "a b", "a b a b a"] {
            assert_eq!(
                clip_token_ids(&tok, prompt).unwrap(),
                tok.tokenize(prompt).unwrap(),
                "{prompt:?} fits the window and must not be rewritten"
            );
        }
        assert_eq!(
            clip_token_ids(&tok, "a b").unwrap(),
            vec![49406, 320, 321, 49407]
        );
    }

    #[test]
    fn resolve_clip_pad_reads_per_encoder_pad_token() {
        let tmp = tempfile::tempdir().unwrap();
        // sc-9581: L resolves `<|endoftext|>` (49407); bigG resolves `!` (0). A `tokenizer_config.json`
        // with no `pad_token` (or an unknown token) falls back to eos.
        let l_dir = synthetic_clip_tokenizer_dir(&tmp, "padl", "<|endoftext|>");
        let g_dir = synthetic_clip_tokenizer_dir(&tmp, "padg", "!");
        assert_eq!(
            resolve_clip_pad_id(&l_dir).unwrap(),
            49407,
            "CLIP-L pad = eos"
        );
        assert_eq!(
            resolve_clip_pad_id(&g_dir).unwrap(),
            0,
            "CLIP-bigG pad = `!` = 0"
        );

        // Fallback: a dir whose config lacks `pad_token` -> eos.
        let f_dir_tmp = tempfile::tempdir().unwrap();
        let f_dir = f_dir_tmp.path().to_path_buf();
        std::fs::write(f_dir.join("tokenizer_config.json"), "{}").unwrap();
        assert_eq!(
            resolve_clip_pad_id(&f_dir).unwrap(),
            CLIP_EOS_ID,
            "missing pad_token -> eos fallback"
        );

        std::fs::remove_file(f_dir.join("tokenizer_config.json")).unwrap();
        assert_eq!(
            resolve_clip_pad_id(&f_dir).unwrap(),
            CLIP_EOS_ID,
            "absent config -> eos fallback"
        );

        std::fs::write(f_dir.join("tokenizer_config.json"), "{").unwrap();
        let error = resolve_clip_pad_id(&f_dir).unwrap_err();
        assert!(
            matches!(error, mlx_gen::Error::Msg(ref message) if
            message.contains("parse") && message.contains("tokenizer_config.json")),
            "corrupt config must return a contextual parse error, got: {error}"
        );

        std::fs::remove_file(f_dir.join("tokenizer_config.json")).unwrap();
        std::fs::create_dir(f_dir.join("tokenizer_config.json")).unwrap();
        assert!(
            matches!(resolve_clip_pad_id(&f_dir), Err(mlx_gen::Error::Io(_))),
            "a present unreadable config must preserve the typed IO error"
        );

        // sc-27443: once a pad token is configured, the vocab must resolve it — no eos fallback.
        let v_dir = synthetic_clip_tokenizer_dir(&tmp, "padv", "!");
        let vocab_error = |dir: &std::path::Path, needle: &str| {
            let error = resolve_clip_pad_id(dir).unwrap_err();
            assert!(
                matches!(error, mlx_gen::Error::Msg(ref message) if
                message.contains("vocab.json") && message.contains(needle)),
                "expected a contextual vocab error containing {needle:?}, got: {error}"
            );
        };
        std::fs::write(v_dir.join("vocab.json"), "{").unwrap();
        vocab_error(&v_dir, "parse");
        std::fs::write(v_dir.join("vocab.json"), r#"{"<|endoftext|>": 49407}"#).unwrap();
        vocab_error(&v_dir, "not in");
        std::fs::remove_file(v_dir.join("vocab.json")).unwrap();
        vocab_error(&v_dir, "read");
    }

    #[test]
    fn bigg_pads_with_bang_not_eos() {
        let tmp = tempfile::tempdir().unwrap();
        // sc-9581 core regression: with a sub-77-token prompt, the bigG row must be padded with `!`
        // (0), NOT eos (49407). The pre-fix code shared one eos-padded row for both encoders.
        let tok = synthetic_clip_tokenizer(&tmp);
        // Single-char words only (`"a b"` -> [BOS, 320, 321, EOS], len 4) so the no-merges synthetic
        // BPE tokenizes without an OOV error; still a sub-77 prompt with a real pad region.
        let ids = clip_token_ids(&tok, "a b").unwrap();
        assert_eq!(
            ids,
            vec![49406, 320, 321, 49407],
            "synthetic tokenize(\"a b\")"
        );
        let l_row = pad_clip_row(&ids, 49407);
        let g_row = pad_clip_row(&ids, 0);
        eval([&l_row, &g_row]).unwrap();
        let (l, g) = (l_row.as_slice::<i32>(), g_row.as_slice::<i32>());
        // Both share the leading content + BOS/EOS.
        assert_eq!(l[0], 49406);
        assert_eq!(g[0], 49406);
        // The pad region (after the real tokens) differs: L=eos, bigG=`!`(0).
        let pad_start = ids.len();
        assert!(
            pad_start < CLIP_MAX_LENGTH,
            "prompt must be shorter than 77"
        );
        assert!(
            l[pad_start..].iter().all(|&x| x == 49407),
            "L pads with eos"
        );
        assert!(g[pad_start..].iter().all(|&x| x == 0), "bigG pads with `!`");
        assert_ne!(l, g, "the two encoder rows must differ on the pad region");
    }

    #[test]
    fn noise_shape_is_batch1_16ch() {
        let n = create_noise(0, 1024, 1024).unwrap();
        assert_eq!(n.shape(), &[1, 16, 128, 128]);
        let n = create_noise(0, 512, 768).unwrap();
        assert_eq!(n.shape(), &[1, 16, 96, 64]);
    }

    #[test]
    fn noise_is_seed_deterministic() {
        let a = create_noise(42, 256, 256).unwrap();
        let b = create_noise(42, 256, 256).unwrap();
        let c = create_noise(43, 256, 256).unwrap();
        eval([&a, &b, &c]).unwrap();
        let av = a.as_slice::<f32>();
        let bv = b.as_slice::<f32>();
        let cv = c.as_slice::<f32>();
        assert_eq!(av, bv, "same seed must reproduce the same noise");
        assert_ne!(av, cv, "a different seed must differ");
    }

    #[test]
    fn static_shift_schedule_matches_diffusers() {
        // SD3.5-Large: FlowMatchEulerDiscreteScheduler shift=3.0, no dynamic shifting.
        let s = FlowMatchEuler::for_static_shift(4, SCHEDULE_SHIFT);
        let expected = [1.0_f32, 0.9, 0.75, 0.5, 0.0];
        assert_eq!(s.sigmas.len(), 5);
        for (got, want) in s.sigmas.iter().zip(expected) {
            assert!((got - want).abs() < 1e-5, "got {got} want {want}");
        }
    }

    #[test]
    fn native_and_curated_sd35_schedule_endpoints_match_frozen_fixture() {
        // Frozen from diffusers FlowMatchEulerDiscreteScheduler { shift: 3.0 } at four steps.
        let fixture = [1.0_f32, 0.9, 0.75, 0.5, 0.0];
        let native = resolve_sd3_sigmas(None, 4, None).unwrap();
        assert_eq!(native.len(), fixture.len());
        for (got, want) in native.iter().zip(fixture) {
            assert!((got - want).abs() < 1e-5, "native got {got} want {want}");
        }

        let curated = resolve_sd3_sigmas(Some("normal"), 4, None).unwrap();
        assert_eq!(curated.first(), Some(&fixture[0]));
        assert_eq!(curated.last(), Some(&fixture[4]));
        assert!(
            curated[1] > 0.8,
            "curated SD3.5 schedule lost static shift: {curated:?}"
        );
    }
}
