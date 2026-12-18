//! Mochi 1 text-to-video pipeline — the flow-match **true-CFG** denoise loop + AsymmVAE decode.
//!
//! [`denoise`] runs `MochiPipeline`'s sampling loop: at each step the seeded latent is doubled into a
//! `[neg, pos]` CFG batch, the AsymmDiT predicts the velocity for both branches, true CFG recombines
//! them (`uncond + g·(cond − uncond)`), and a 1st-order FlowMatchEuler step advances the latent.
//! `req.cancel` is honored at the top of every step and each step forces an `mlx_rs::eval`, so
//! cancellation lands promptly and the streamed [`Progress::Step`] reflects real (materialized) work
//! rather than a lazily-deferred graph.
//!
//! The 3-D RoPE / positions for the visual grid are built **inside** [`MochiTransformer3DModel::forward`]
//! from the geometry (`f`/`ph`/`pw`), so the pipeline only supplies the latent + conditioning.

use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};

use mlx_gen::gen_core::{GenerationRequest, NagConfig};
use mlx_gen::{CancelFlag, Error, Image, Progress, Result};

use crate::scheduler::{advance, cfg_combine};
use crate::text_encoder::MochiTextConditioning;
use crate::transformer::{MochiNagText, MochiTransformer3DModel};
use crate::vae::{MochiVaeDecoder, DEFAULT_DECODE_CHUNK_FRAMES};
use gen_core_family::mochi::{inverted_sigmas, MochiEuler};

/// N-step 1st-order FlowMatchEuler **true-CFG** denoise (Mochi is not distilled).
///
/// `init_latents [1, C, F, H, W]` are the seeded init noise (`init_noise_sigma = 1`, used unscaled).
/// `enc [2, L, 4096]` / `enc_mask [2, L]` carry the raw T5 conditioning for the **[neg, pos]** CFG
/// batch. `guidance` is the CFG scale; `shift` the flow-match resolution shift (Mochi = 1.0). Returns
/// the post-loop latents `[1, C, F, H, W]`.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    transformer: &MochiTransformer3DModel,
    init_latents: &Array,
    enc: &Array,
    enc_mask: &Array,
    steps: usize,
    guidance: f32,
    shift: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    let sigmas = inverted_sigmas(steps, shift);
    denoise_schedule(
        transformer,
        init_latents,
        enc,
        enc_mask,
        &sigmas,
        StepGuidance::Cfg(guidance),
        shift,
        cancel,
        on_progress,
    )
}

/// The encoded text of one render: the `[neg, pos]` CFG batch, or under active NAG the positive
/// caption alone plus the negative caption the joint attention guides with.
pub(crate) struct Conditioning {
    /// `[2, L, 4096]` (CFG, `[neg, pos]`) or `[1, L, 4096]` (NAG, positive) raw T5 embeddings.
    pub(crate) enc: Array,
    /// The 0/1 key masks of `enc`.
    pub(crate) enc_mask: Array,
    /// NAG only: the negative caption's `[1, Ln, 4096]` embeddings and `[1, Ln]` mask.
    pub(crate) nag_negative: Option<(Array, Array)>,
}

impl Conditioning {
    /// How every denoise step uses this conditioning: true CFG at `guidance`, or NAG with `nag`.
    pub(crate) fn step_guidance<'a>(
        &'a self,
        guidance: f32,
        nag: Option<&'a NagConfig>,
    ) -> Result<StepGuidance<'a>> {
        match (nag, &self.nag_negative) {
            (None, None) => Ok(StepGuidance::Cfg(guidance)),
            (Some(config), Some((embeds, mask))) => Ok(StepGuidance::Nag(MochiNagText {
                embeds,
                mask,
                config,
            })),
            _ => Err(Error::Msg(
                "mochi: NAG conditioning does not match the resolved NAG request".into(),
            )),
        }
    }

    /// Every array, for one materialization before the text encoder is dropped.
    pub(crate) fn arrays(&self) -> Vec<&Array> {
        let mut arrays = vec![&self.enc, &self.enc_mask];
        if let Some((embeds, mask)) = &self.nag_negative {
            arrays.extend([embeds, mask]);
        }
        arrays
    }
}

/// T5-encode the conditioning of `req` with `encode`. Without NAG: the positive prompt and the CFG
/// negative prompt as the `[neg, pos]` batch. With an active NAG (`nag`, from
/// `Capabilities::resolve_nag`, which already holds CFG off): the positive prompt and the NAG
/// negative prompt, never the CFG one.
pub(crate) fn conditioning_from(
    req: &GenerationRequest,
    nag: Option<&NagConfig>,
    mut encode: impl FnMut(&str) -> Result<MochiTextConditioning>,
) -> Result<Conditioning> {
    let pos = encode(&req.prompt)?;
    if let Some(nag) = nag {
        let neg = encode(&nag.negative_prompt)?;
        return Ok(Conditioning {
            enc: pos.prompt_embeds,
            enc_mask: pos.prompt_attention_mask,
            nag_negative: Some((neg.prompt_embeds, neg.prompt_attention_mask)),
        });
    }
    let neg_prompt = req.negative_prompt.as_deref().unwrap_or("");
    let neg = encode(neg_prompt)?;
    // CFG batch order [neg, pos] — matches `scheduler::cfg_combine` (uncond = half 0, cond = half 1).
    Ok(Conditioning {
        enc: concatenate_axis(&[&neg.prompt_embeds, &pos.prompt_embeds], 0)?,
        enc_mask: concatenate_axis(&[&neg.prompt_attention_mask, &pos.prompt_attention_mask], 0)?,
        nag_negative: None,
    })
}

/// How each denoise step turns AsymmDiT predictions into a velocity.
#[derive(Clone, Copy)]
pub(crate) enum StepGuidance<'a> {
    /// True classifier-free guidance at this scale over the `[neg, pos]` batch: two branches per
    /// step, recombined by [`cfg_combine`].
    Cfg(f32),
    /// Normalized Attention Guidance: one positive pass per step, the negative caption guiding the
    /// video tokens inside every joint attention. CFG is off.
    Nag(MochiNagText<'a>),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_schedule(
    transformer: &MochiTransformer3DModel,
    init_latents: &Array,
    enc: &Array,
    enc_mask: &Array,
    sigmas: &[f32],
    guidance: StepGuidance<'_>,
    shift: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let sampling = match guidance {
        StepGuidance::Cfg(guidance) => {
            serde_json::json!({"guidance_bits":guidance.to_bits(),"shift_bits":shift.to_bits()})
        }
        StepGuidance::Nag(_) => serde_json::json!({
            "guidance_bits": 1.0f32.to_bits(),
            "shift_bits": shift.to_bits(),
            "nag": true
        }),
    };
    mlx_gen::video_execution::sampling("mochi", "flow_euler", "velocity", sampling);
    mlx_gen::video_execution::schedule("mochi", sigmas);

    let mut latents = init_latents.clone();
    let total_steps = sigmas.len().saturating_sub(1);
    MochiEuler::run(
        sigmas,
        cancel,
        |step, t| -> Result<()> {
            mlx_gen::step_cache::begin_step(step.index, total_steps);
            let velocity = match guidance {
                StepGuidance::Cfg(guidance) => {
                    // latent_model_input = cat([latents, latents]) → [2, C, F, H, W] (the two CFG
                    // branches).
                    let lmi = concatenate_axis(&[&latents, &latents], 0)?;
                    // Same model timestep for both branches (`t.expand(batch)`).
                    let timestep = Array::from_slice(&[t, t], &[2]);
                    // AsymmDiT velocity for [neg, pos]; CFG recombine runs in f32 (matches the
                    // reference).
                    let noise_pred = transformer
                        .forward_cancellable(&lmi, enc, &timestep, enc_mask, cancel)?
                        .as_dtype(Dtype::Float32)?;
                    cfg_combine(&noise_pred, guidance)? // [1, C, F, H, W]
                }
                // One positive pass: NAG guides inside the joint attention, CFG is off.
                StepGuidance::Nag(negative) => transformer
                    .forward_guided(
                        &latents,
                        enc,
                        &Array::from_slice(&[t], &[1]),
                        enc_mask,
                        Some(negative),
                        cancel,
                    )?
                    .as_dtype(Dtype::Float32)?,
            };
            latents = advance(step, &velocity, &latents)?;
            // Force per-step materialization so the next cancel check is meaningful and progress is real.
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(())
        },
        on_progress,
    )?;
    Ok(latents)
}

/// De-normalize + AsymmVAE-decode the final latents into `(F, H, W, 3)` uint8 frames.
///
/// The decode is **chunked** ([`MochiVaeDecoder::decode_chunked`]): an untiled decode holds the
/// 128-channel `block_out` stage at full output resolution for the whole clip, which is what gated
/// Mochi to 96 GB-class Macs (sc-12291). Chunking is exact here — not a blended tiling — so the
/// decoded video is unchanged. `cancel` is honored before the decode and once per chunk.
pub fn decode_to_frames(
    vae: &MochiVaeDecoder,
    latents: &Array,
    cancel: &CancelFlag,
) -> Result<Array> {
    decode_to_frames_with_tiling(vae, latents, None, cancel)
}

/// De-normalize + AsymmVAE-decode with causal temporal chunking and optional spatial tiling
/// (`SW-7441` rung 2 bounded decode).
pub fn decode_to_frames_with_tiling(
    vae: &MochiVaeDecoder,
    latents: &Array,
    spatial_cap: Option<(u32, u32)>,
    cancel: &CancelFlag,
) -> Result<Array> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    // Drop whatever the denoise loop left in MLX's caching allocator before the decode's own peak
    // (the scail2 precedent — retained cache otherwise stacks on top of the decode high-water).
    mlx_rs::memory::clear_cache();
    let video = vae.decode_with_tiling(
        latents,
        DEFAULT_DECODE_CHUNK_FRAMES,
        spatial_cap,
        Some(cancel),
    )?;
    mlx_gen::video_execution::policy(
        "mochi_decode",
        serde_json::json!({
            "chunk_frames": DEFAULT_DECODE_CHUNK_FRAMES,
            "spatial_tiling": spatial_cap.is_some(),
            "latent_dtype": format!("{:?}", latents.dtype())
        }),
    );
    to_uint8_frames(&video)
}

/// `(1, 3, F, H, W)` video in ~[-1, 1] → `(F, H, W, 3)` uint8. Mirrors the reference
/// `((x + 1) / 2).clamp(0, 1)·255` + round. The body is the shared
/// [`mlx_gen::image::video_bcfhw_to_u8_frames`] (identical to LTX's; sc-27319).
pub fn to_uint8_frames(video: &Array) -> Result<Array> {
    mlx_gen::image::video_bcfhw_to_u8_frames(video, "mochi to_uint8_frames")
}

/// `(F, H, W, 3)` uint8 → one [`Image`] per frame, via the shared shape-checked, logical-order
/// [`mlx_gen::image::u8_frames_to_images`] (sc-27319).
pub fn frames_to_images(frames: &Array) -> Result<Vec<Image>> {
    mlx_gen::image::u8_frames_to_images(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-7522: the negative caption is encoded only for an active NAG, and then it is the NAG
    /// negative prompt, never the CFG one; phi or alpha 0 encodes exactly what NAG off encodes.
    #[test]
    fn conditioning_encodes_the_nag_negative_only_when_active() {
        let caps = crate::descriptor().capabilities;
        let request = |nag: Option<(f32, f32)>| GenerationRequest {
            prompt: "kitten".into(),
            negative_prompt: Some("cfg negative".into()),
            guidance: Some(1.0),
            features: mlx_gen::gen_core::FeatureParams {
                nag: nag.map(|(phi, alpha)| NagConfig {
                    negative_prompt: "nag negative".into(),
                    phi,
                    tau: 2.5,
                    alpha,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let fake = || -> Result<MochiTextConditioning> {
            Ok(MochiTextConditioning {
                prompt_embeds: Array::zeros::<f32>(&[1, 3, 4])?,
                prompt_attention_mask: Array::ones::<f32>(&[1, 3])?,
            })
        };
        let encode = |req: &GenerationRequest| {
            let nag = caps.resolve_nag(req).unwrap();
            let mut prompts = Vec::new();
            let conditioning = conditioning_from(req, nag, |prompt| {
                prompts.push(prompt.to_owned());
                fake()
            })
            .unwrap();
            let pass = match conditioning.step_guidance(1.0, nag).unwrap() {
                StepGuidance::Cfg(_) => "cfg",
                StepGuidance::Nag(_) => "nag",
            };
            (prompts, conditioning.enc.shape().to_vec(), pass)
        };
        let plain = encode(&request(None));
        assert_eq!(
            plain,
            (
                vec!["kitten".to_owned(), "cfg negative".to_owned()],
                vec![2, 3, 4],
                "cfg"
            )
        );
        for bypass in [(0.0, 0.25), (4.0, 0.0)] {
            assert_eq!(encode(&request(Some(bypass))), plain, "{bypass:?}");
        }
        assert_eq!(
            encode(&request(Some((4.0, 0.25)))),
            (
                vec!["kitten".to_owned(), "nag negative".to_owned()],
                vec![1, 3, 4],
                "nag"
            )
        );
        // A conditioning that disagrees with the resolved request is refused.
        let nag = NagConfig::default();
        let cfg_only = conditioning_from(&request(None), None, |_| fake()).unwrap();
        assert!(cfg_only.step_guidance(1.0, Some(&nag)).is_err());
    }

    /// `to_uint8_frames` clips to [0, 255] and lays frames out row-major `(F, H, W, 3)`.
    #[test]
    fn to_uint8_frames_clips_and_scales() {
        // 1 frame, 1×2 pixels, 3 channels: values chosen to hit clip low / mid / high.
        // pixel0 = (-2, -1, 0) → ((x+1)/2) = (-0.5, 0, 0.5) → nearest-even → (0, 0, 128)
        // pixel1 = ( 1,  2, 3) → (1, 1.5, 2)   → clip → (255, 255, 255)
        let v = Array::from_slice(&[-2.0f32, 1.0, -1.0, 2.0, 0.0, 3.0], &[1, 3, 1, 1, 2]);
        let out = to_uint8_frames(&v).unwrap();
        assert_eq!(out.shape(), &[1, 1, 2, 3]);
        let px: Vec<u8> = out.as_slice::<u8>().to_vec();
        assert_eq!(px, vec![0, 0, 128, 255, 255, 255]);
    }
}
