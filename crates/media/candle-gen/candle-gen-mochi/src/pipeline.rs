//! Mochi 1 text-to-video pipeline — component load + the flow-match **true-CFG** denoise loop +
//! AsymmVAE decode.
//!
//! [`denoise`] runs `MochiPipeline`'s sampling loop: at each step the seeded latent is doubled into a
//! `[neg, pos]` CFG batch, the AsymmDiT predicts the velocity for both branches, true CFG recombines
//! them (`uncond + g·(cond − uncond)`, inside the predict closure), and a 1st-order Euler step advances
//! the latent. `req.cancel` is honored at the top of every step and each Euler step forces a
//! materialization (candle is eager), so cancellation lands promptly and the streamed [`Progress::Step`]
//! reflects real work.
//!
//! The 3-D RoPE / positions are built **inside** [`MochiTransformer3DModel::forward`] from the geometry,
//! so the pipeline only supplies the latent + conditioning.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::{self, CancelFlag, GenerationRequest, Image, NagConfig, Progress};
use candle_gen::{CandleError, Result as CResult};
use rand::rngs::StdRng;
use rand::SeedableRng;
use tokenizers::Tokenizer;

use crate::config::{MochiConfig, MochiVaeConfig};
use crate::memory_strategy::MochiExecution;
use crate::scheduler::{advance, cfg_combine};
use crate::text_encoder::{encode_prompt, MochiT5, MochiTextConditioning};
use crate::transformer::{
    load_transformer_var_builder, MochiDitConfig, MochiNagText, MochiTransformer3DModel,
};
use crate::vae::{MochiVaeDecoder, DEFAULT_DECODE_CHUNK_FRAMES};
use crate::{DEFAULT_FPS, DEFAULT_GUIDANCE, DIT_DTYPE};
use gen_core_family::mochi::{inverted_sigmas, MochiEuler};
use gen_core_family::mochi::{MochiVideo, LATENT_CHANNELS};

static STAGED_TEXT_ENCODER_DROPS: AtomicU64 = AtomicU64::new(0);

/// Number of completed staged-residency T5 text-encoder drops performed before AsymmDiT allocation
/// (`SW-7441`, `OPT-14`).
pub fn staged_text_encoder_drops() -> u64 {
    STAGED_TEXT_ENCODER_DROPS.load(Ordering::Relaxed)
}

/// Reset the staged text-encoder drop counter prior to an observation.
pub fn reset_staged_text_encoder_drops() {
    STAGED_TEXT_ENCODER_DROPS.store(0, Ordering::Relaxed);
}

/// The loaded Mochi 1 model, held resident for the whole generation. `Arc`-wrapped so the lazy
/// component cache clones cheaply.
#[derive(Clone)]
pub struct Components {
    tokenizer: Arc<Tokenizer>,
    t5: Arc<MochiT5>,
    transformer: Arc<MochiTransformer3DModel>,
    vae: Arc<MochiVaeDecoder>,
    pub(crate) layout: Arc<ComponentLayout>,
}

/// Read the small configuration independently of resident tensors so phase admission
/// can use the checkpoint's temporal ratio before loading weights on a cold request.
pub(crate) struct ComponentLayout {
    dit_root: PathBuf,
    shared_root: PathBuf,
    pub(crate) vae_cfg: MochiVaeConfig,
}

/// The lazy pipeline handle (root + device); [`load_components`](Pipeline::load_components) assembles
/// the heavy components on first use.
pub struct Pipeline {
    root: PathBuf,
    device: Device,
}

impl Pipeline {
    pub fn new(root: &Path, device: &Device) -> Self {
        Self {
            root: root.to_path_buf(),
            device: device.clone(),
        }
    }

    /// Assemble the full Mochi model from a snapshot directory: the reused T5-XXL encoder + tokenizer
    /// (bf16), the AsymmDiT transformer (bf16-stored, f32-activation), and the AsymmVAE decoder (f32).
    pub fn load_components(&self) -> CResult<Components> {
        self.load_components_from(self.component_layout()?)
    }

    pub(crate) fn component_layout(&self) -> CResult<Arc<ComponentLayout>> {
        Self::read_layout(&self.root).map(Arc::new)
    }

    pub(crate) fn read_layout(root: &Path) -> CResult<ComponentLayout> {
        // A pre-quantized tier dir (`.../q4|q8|bf16`) holds only the packed/dense transformer +
        // `split_model.json`; its shared T5-XXL / AsymmVAE live in the parent (the `convert.rs` staged
        // layout). A raw diffusers snapshot has them all under one root (`detect` ⇒ `None`). Resolve the
        // DiT root and the shared (T5/VAE) root up front so both layouts load from the right place.
        let tier = crate::tier::MochiTierPaths::detect(root);
        let (dit_root, shared_root) = match &tier {
            Some(t) => {
                // Fail loudly if a quantized tier ever ships a non-64 group (the repack would mis-align).
                t.validate_group_size()?;
                (t.tier_dir.clone(), t.shared_root.clone())
            }
            None => (root.to_path_buf(), root.to_path_buf()),
        };

        // MochiConfig is currently config-as-code (the T5 geometry is fixed by the reused encoder); the
        // call keeps the snapshot-driven seam for symmetry with the VAE config.
        let _cfg = MochiConfig::from_model_dir(&shared_root)?;
        let vae_cfg = MochiVaeConfig::from_model_dir(&shared_root)?;
        Ok(ComponentLayout {
            dit_root,
            shared_root,
            vae_cfg,
        })
    }

    pub(crate) fn load_components_from(&self, layout: Arc<ComponentLayout>) -> CResult<Components> {
        self.load_components_with_execution(layout, MochiExecution::default())
    }

    pub(crate) fn load_components_with_execution(
        &self,
        layout: Arc<ComponentLayout>,
        execution: MochiExecution,
    ) -> CResult<Components> {
        let ComponentLayout {
            dit_root,
            shared_root,
            vae_cfg,
        } = layout.as_ref();

        let tokenizer = crate::tokenizer::load_tokenizer()?;
        let t5 = MochiT5::load_reference_regime(&shared_root.join("text_encoder"), &self.device)?;
        let transformer = self.load_transformer(dit_root, execution)?;
        let vae = MochiVaeDecoder::load_with_config(shared_root, vae_cfg, &self.device)?;

        Ok(Components {
            tokenizer: Arc::new(tokenizer),
            t5: Arc::new(t5),
            transformer: Arc::new(transformer),
            vae: Arc::new(vae),
            layout,
        })
    }

    fn load_transformer(
        &self,
        dit_root: &Path,
        execution: MochiExecution,
    ) -> CResult<MochiTransformer3DModel> {
        let dit_cfg = MochiDitConfig::default();
        // The DiT root is the tier dir (packed/dense `transformer/`) or the raw snapshot root; the packed
        // attn/ff Linears self-detect on their `.scales` siblings (`transformer::QLinear::linear_detect`).
        let dit_vb = load_transformer_var_builder(dit_root, DIT_DTYPE, &self.device)?;
        let mut transformer = if execution.is_streamed() {
            MochiTransformer3DModel::new_block_streamed(dit_vb, &dit_cfg, &self.device)?
        } else {
            MochiTransformer3DModel::new(dit_vb, &dit_cfg, &self.device)?
        };
        if let Some(chunk) = execution.attention_chunk_size {
            transformer.set_attention_budget(chunk as usize);
        }
        if let Some(window) = execution.transformer_window_size {
            transformer.set_transformer_window(window as usize)?;
        }
        Ok(transformer)
    }

    pub(crate) fn sync_device(&self) -> CResult<()> {
        let exec = candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone());
        gen_core::exec_policy::ExecPolicy::synchronize(&exec)
            .map_err(|error| CandleError::Msg(error.to_string()))
    }

    /// Render: T5-XXL masked encode (positive + CFG unconditional, or the NAG negative caption) →
    /// seeded latents → the flow-match denoise loop → VAE decode → per-frame `Image`s. Returns
    /// `(frames, fps)`.
    pub fn render(
        &self,
        req: &GenerationRequest,
        comps: &Components,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let nag = crate::descriptor().capabilities.resolve_nag(req)?;
        self.render_with_observer_and_decode_cap(
            req,
            nag,
            &comps.layout.vae_cfg,
            None,
            || Ok(comps.clone()),
            None,
            on_progress,
        )
    }

    #[cfg(test)]
    pub(crate) fn render_with_observer(
        &self,
        req: &GenerationRequest,
        vae_cfg: &MochiVaeConfig,
        components: impl FnOnce() -> CResult<Components>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        self.render_with_observer_and_decode_cap(
            req,
            None,
            vae_cfg,
            None,
            components,
            observer,
            on_progress,
        )
    }

    /// `nag` is the request's resolved active NAG (`Capabilities::resolve_nag`); `None` runs CFG.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_with_observer_and_decode_cap(
        &self,
        req: &GenerationRequest,
        nag: Option<&NagConfig>,
        vae_cfg: &MochiVaeConfig,
        decode_cap: Option<(u32, u32)>,
        components: impl FnOnce() -> CResult<Components>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let video = MochiVideo::new(
            req,
            &vae_cfg.temporal_expansions,
            &vae_cfg.spatial_expansions,
            req.seed.unwrap_or_else(gen_core::default_seed),
        )?;
        let phase = &video.phase;
        let active = candle_gen::execution::enter_video_phase(phase, &req.cancel, observer)?;
        let comps = acquire_components(&req.cancel, components)?;
        // T5-XXL masked encode (`_get_t5_prompt_embeds`): positive + the CFG-unconditional branch,
        // or positive + the NAG negative caption.
        let conditioning = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                encode_conditioning(&comps.tokenizer, &comps.t5, req, nag, &self.device)
            },
        )?;
        // Geometry: AsymmVAE 6× temporal / 8× spatial; the DiT sees the `[1, 12, F_lat, H/8, W/8]`
        // latent (frames already gated to `1 + 6·k`, size to multiple-of-16 by `validate`).
        let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE);

        // Seeded init noise `[1, 12, F_lat, H_lat, W_lat]` (FlowMatchEuler `init_noise_sigma = 1`, used
        // unscaled). The draw is CPU-`StdRng` (launch-portable); the reference's `torch.Generator` RNG is
        // not portable, so the e2e parity gate teacher-forces the init latents instead.
        let init = seeded_latents(
            phase.seed,
            phase.latent_frames as usize,
            video.latent_height as usize,
            video.latent_width as usize,
            &self.device,
        )?;

        let latents = denoise_schedule(
            &comps.transformer,
            &init,
            &conditioning.enc,
            &conditioning.enc_mask,
            &phase.sigmas,
            conditioning.step_guidance(guidance, nag)?,
            &req.cancel,
            on_progress,
        )?;

        drop((conditioning, init));
        active.finish()?;
        on_progress(Progress::Decoding);
        // Chunked decode + optional spatial tiling (`SW-7441`).
        candle_gen::execution::policy(
            "mochi_vae_decode",
            serde_json::json!({
                "chunk_frames": DEFAULT_DECODE_CHUNK_FRAMES,
                "spatial_tiling": decode_cap.is_some(),
                "temporal_compression": video.temporal_ratio,
                "spatial_compression": video.spatial_ratio
            }),
        );
        let video = comps.vae.decode_with_tiling(
            &latents,
            DEFAULT_DECODE_CHUNK_FRAMES,
            decode_cap,
            Some(&req.cancel),
        )?; // [1, 3, F, H, W], ~[-1, 1]
        drop(latents);
        let frames_arr = to_uint8_frames(&video)?; // [F, H, W, 3] u8
        let images = frames_to_images(&frames_arr)?;
        Ok((images, req.fps.unwrap_or(DEFAULT_FPS)))
    }

    /// 3-phase staged residency execution (`SW-7441`, `OPT-14`):
    /// Phase 1 loads ONLY T5-XXL + tokenizer → encodes `[neg, pos]` → drops T5 + syncs before
    /// AsymmDiT loads. Phase 2 loads ONLY AsymmDiT (resident or block-streamed) → denoises → drops
    /// AsymmDiT + syncs before VAE loads. Phase 3 loads ONLY AsymmVAE → decodes (chunked +
    /// optional spatial tiling) → drops VAE + syncs.
    pub(crate) fn render_staged_with_observer(
        &self,
        req: &GenerationRequest,
        nag: Option<&NagConfig>,
        layout: &ComponentLayout,
        execution: MochiExecution,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        let video = MochiVideo::new(
            req,
            &layout.vae_cfg.temporal_expansions,
            &layout.vae_cfg.spatial_expansions,
            req.seed.unwrap_or_else(gen_core::default_seed),
        )?;
        let phase = &video.phase;
        let active = candle_gen::execution::enter_video_phase(phase, &req.cancel, observer)?;
        candle_gen::check_cancel(&req.cancel)?;

        // Phase 1: T5-XXL only -> encode -> drop T5 -> synchronize.
        let conditioning = {
            let tokenizer = crate::tokenizer::load_tokenizer()?;
            let t5 = MochiT5::load_reference_regime(
                &layout.shared_root.join("text_encoder"),
                &self.device,
            )?;
            candle_gen::check_cancel(&req.cancel)?;
            let conditioning = candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    encode_conditioning(&tokenizer, &t5, req, nag, &self.device)
                },
            )?;
            drop(t5);
            drop(tokenizer);
            self.sync_device()?;
            STAGED_TEXT_ENCODER_DROPS.fetch_add(1, Ordering::Relaxed);
            conditioning
        };

        // Phase 2: AsymmDiT only -> denoise -> drop DiT -> synchronize.
        let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE);
        let init = seeded_latents(
            phase.seed,
            phase.latent_frames as usize,
            video.latent_height as usize,
            video.latent_width as usize,
            &self.device,
        )?;
        let latents = {
            let transformer = self.load_transformer(&layout.dit_root, execution)?;
            candle_gen::check_cancel(&req.cancel)?;
            let latents = denoise_schedule(
                &transformer,
                &init,
                &conditioning.enc,
                &conditioning.enc_mask,
                &phase.sigmas,
                conditioning.step_guidance(guidance, nag)?,
                &req.cancel,
                on_progress,
            )?;
            drop(transformer);
            self.sync_device()?;
            latents
        };
        drop((conditioning, init));
        active.finish()?;

        // Phase 3: AsymmVAE only -> decode -> drop VAE -> synchronize.
        on_progress(Progress::Decoding);
        candle_gen::execution::policy(
            "mochi_vae_decode",
            serde_json::json!({
                "chunk_frames": DEFAULT_DECODE_CHUNK_FRAMES,
                "spatial_tiling": execution.decode_cap.is_some(),
                "temporal_compression": video.temporal_ratio,
                "spatial_compression": video.spatial_ratio,
                "staged_residency": true
            }),
        );
        let video_out = {
            let vae = MochiVaeDecoder::load_with_config(
                &layout.shared_root,
                &layout.vae_cfg,
                &self.device,
            )?;
            let decoded = vae.decode_with_tiling(
                &latents,
                DEFAULT_DECODE_CHUNK_FRAMES,
                execution.decode_cap,
                Some(&req.cancel),
            )?;
            drop(vae);
            self.sync_device()?;
            decoded
        };
        drop(latents);
        let frames_arr = to_uint8_frames(&video_out)?;
        let images = frames_to_images(&frames_arr)?;
        Ok((images, req.fps.unwrap_or(DEFAULT_FPS)))
    }
}

/// A cold load can outlive a cancellation request. Check again before emitting
/// prompt progress or running either T5 branch, as the resident-only render did.
fn acquire_components<T>(cancel: &CancelFlag, load: impl FnOnce() -> CResult<T>) -> CResult<T> {
    let components = load()?;
    candle_gen::check_cancel(cancel)?;
    Ok(components)
}

/// Deterministic N(0,1) init latent `[1, 12, F_lat, H_lat, W_lat]` (f32) — CPU `StdRng`, launch-portable.
fn seeded_latents(seed: u64, lf: usize, lh: usize, lw: usize, device: &Device) -> CResult<Tensor> {
    let n = LATENT_CHANNELS as usize * lf * lh * lw;
    candle_gen::execution::draw("mochi_video_latents", seed, 0);
    candle_gen::execution::runtime(device, candle_gen::candle_core::DType::F32);
    let mut rng = StdRng::seed_from_u64(seed);
    let data = candle_gen::seeded_normal_vec(&mut rng, n);
    Ok(Tensor::from_vec(
        data,
        (1, LATENT_CHANNELS as usize, lf, lh, lw),
        device,
    )?)
}

/// N-step 1st-order Euler **true-CFG** denoise (Mochi is not distilled).
///
/// `init_latents [1, C, F, H, W]` are the seeded init noise. `enc [2, L, 4096]` / `enc_mask [2, L]`
/// carry the raw T5 conditioning for the **[neg, pos]** CFG batch. `guidance` is the CFG scale; `shift`
/// the flow-match resolution shift (Mochi = 1.0). Returns the post-loop latents `[1, C, F, H, W]`.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    transformer: &MochiTransformer3DModel,
    init_latents: &Tensor,
    enc: &Tensor,
    enc_mask: &Tensor,
    steps: usize,
    guidance: f32,
    shift: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Tensor> {
    let sigmas = inverted_sigmas(steps, shift);
    denoise_schedule(
        transformer,
        init_latents,
        enc,
        enc_mask,
        &sigmas,
        StepGuidance::Cfg(guidance),
        cancel,
        on_progress,
    )
}

/// The encoded text of one render: the `[neg, pos]` CFG batch, or under active NAG the positive
/// caption alone plus the negative caption the joint attention guides with.
pub(crate) struct Conditioning {
    /// `[2, L, 4096]` (CFG, `[neg, pos]`) or `[1, L, 4096]` (NAG, positive) raw T5 embeddings.
    pub(crate) enc: Tensor,
    /// The 0/1 key masks of `enc`.
    pub(crate) enc_mask: Tensor,
    /// NAG only: the negative caption's `[1, Ln, 4096]` embeddings and `[1, Ln]` mask.
    pub(crate) nag_negative: Option<(Tensor, Tensor)>,
}

impl Conditioning {
    /// How every denoise step uses this conditioning: true CFG at `guidance`, or NAG with `nag`.
    pub(crate) fn step_guidance<'a>(
        &'a self,
        guidance: f32,
        nag: Option<&'a NagConfig>,
    ) -> CResult<StepGuidance<'a>> {
        match (nag, &self.nag_negative) {
            (None, None) => Ok(StepGuidance::Cfg(guidance)),
            (Some(config), Some((embeds, mask))) => Ok(StepGuidance::Nag(MochiNagText {
                embeds,
                mask,
                config,
            })),
            _ => Err(CandleError::Msg(
                "mochi: NAG conditioning does not match the resolved NAG request".into(),
            )),
        }
    }
}

/// T5-encode the conditioning of `req`. Without NAG: the positive prompt and the CFG negative prompt
/// as the `[neg, pos]` batch. With an active NAG (`nag`, from `Capabilities::resolve_nag`, which
/// already holds CFG off): the positive prompt and the NAG negative prompt, never the CFG one.
pub(crate) fn encode_conditioning(
    tokenizer: &Tokenizer,
    t5: &MochiT5,
    req: &GenerationRequest,
    nag: Option<&NagConfig>,
    device: &Device,
) -> CResult<Conditioning> {
    conditioning_from(req, nag, |prompt| {
        encode_prompt(tokenizer, t5, prompt, device)
    })
}

/// [`encode_conditioning`] over any prompt encoder.
pub(crate) fn conditioning_from(
    req: &GenerationRequest,
    nag: Option<&NagConfig>,
    mut encode: impl FnMut(&str) -> CResult<MochiTextConditioning>,
) -> CResult<Conditioning> {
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
        enc: Tensor::cat(&[&neg.prompt_embeds, &pos.prompt_embeds], 0)?,
        enc_mask: Tensor::cat(&[&neg.prompt_attention_mask, &pos.prompt_attention_mask], 0)?,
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
    init_latents: &Tensor,
    enc: &Tensor,
    enc_mask: &Tensor,
    sigmas: &[f32],
    guidance: StepGuidance<'_>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> CResult<Tensor> {
    let device = init_latents.device();
    let mut latents = init_latents.clone();
    let total_steps = sigmas.len().saturating_sub(1);
    match guidance {
        StepGuidance::Cfg(guidance) => {
            candle_gen::execution::policy(
                "mochi_guidance",
                serde_json::json!({"f32_bits": guidance.to_bits()}),
            );
            MochiEuler::run(
                sigmas,
                cancel,
                |step, t| -> CResult<()> {
                    candle_gen::step_cache::begin_step(step.index, total_steps);
                    // latent_model_input = cat([latents, latents]) → [2, C, F, H, W] (the two CFG branches).
                    let lmi = Tensor::cat(&[&latents, &latents], 0)?;
                    // Same model timestep for both branches.
                    let timestep = Tensor::from_vec(vec![t, t], 2, device)?;
                    // AsymmDiT velocity for [neg, pos]; true-CFG recombine inside the predict step.
                    let noise_pred =
                        transformer.forward_cancellable(&lmi, enc, &timestep, enc_mask, cancel)?; // [2, C, F, H, W] f32
                    let velocity = cfg_combine(&noise_pred, guidance)?; // [1, C, F, H, W]
                    latents = advance(step, sigmas, &velocity, &latents)?;
                    Ok(())
                },
                on_progress,
            )?;
        }
        StepGuidance::Nag(negative) => {
            candle_gen::execution::policy(
                "mochi_guidance",
                serde_json::json!({"f32_bits": 1.0f32.to_bits(), "nag": true}),
            );
            MochiEuler::run(
                sigmas,
                cancel,
                |step, t| -> CResult<()> {
                    candle_gen::step_cache::begin_step(step.index, total_steps);
                    // One positive pass: NAG guides inside the joint attention, CFG is off.
                    let timestep = Tensor::from_vec(vec![t], 1, device)?;
                    let velocity = transformer.forward_guided(
                        &latents,
                        enc,
                        &timestep,
                        enc_mask,
                        Some(negative),
                        cancel,
                    )?; // [1, C, F, H, W] f32
                    latents = advance(step, sigmas, &velocity, &latents)?;
                    Ok(())
                },
                on_progress,
            )?;
        }
    }
    Ok(latents)
}

/// `(1, 3, F, H, W)` video in ~[-1, 1] → `(F, H, W, 3)` uint8. Mirrors the reference
/// `((x + 1) / 2).clamp(0, 1)·255` with a truncating cast.
pub fn to_uint8_frames(video: &Tensor) -> CResult<Tensor> {
    let (b, c, f, h, w) = video.dims5()?;
    if b != 1 {
        return Err(CandleError::Msg(format!(
            "mochi to_uint8_frames: batch size must be 1, got {b}"
        )));
    }
    // (1, 3, F, H, W) → (3, F, H, W) → (F, H, W, 3).
    let chw = video
        .reshape((c, f, h, w))?
        .permute((1, 2, 3, 0))?
        .contiguous()?;
    let half = chw.to_dtype(DType::F32)?.affine(0.5, 0.5)?; // (x + 1) / 2
    let clipped = half.clamp(0.0f32, 1.0f32)?;
    let scaled = clipped.affine(255.0, 0.0)?;
    Ok(candle_gen::round_rgb8(&scaled)?)
}

/// `(F, H, W, 3)` uint8 → one [`Image`] per frame.
pub fn frames_to_images(frames: &Tensor) -> CResult<Vec<Image>> {
    let dims = frames.dims();
    if dims.len() != 4 || dims[3] != 3 {
        return Err(CandleError::Msg(format!(
            "mochi frames_to_images: expected (F, H, W, 3) uint8, got {dims:?}"
        )));
    }
    let (fr, h, w) = (dims[0], dims[1], dims[2]);
    let data = frames.to_dtype(DType::U8)?.flatten_all()?.to_vec1::<u8>()?;
    let per = h * w * 3;
    Ok((0..fr)
        .map(|i| Image {
            width: w as u32,
            height: h as u32,
            pixels: data[i * per..(i + 1) * per].to_vec(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_during_component_acquisition_skips_prompt_encoding() {
        let cancel = CancelFlag::new();
        let mut prompts = Vec::new();
        let mut encoded = false;
        let result = acquire_components(&cancel, || {
            cancel.cancel();
            Ok(())
        })
        .and_then(|()| {
            gen_core::with_prompt_encoding(&mut |p| prompts.push(p), || {
                encoded = true;
                Ok(())
            })
        });
        assert!(matches!(result, Err(CandleError::Canceled)));
        assert!(prompts.is_empty());
        assert!(!encoded);
    }

    #[test]
    fn scoped_render_enters_physical_clip_once_before_requesting_components() {
        use gen_core::{render::RenderPhaseIdentity, MemoryGeometry, MemoryPhase, PhaseObserver};
        use std::cell::Cell;

        struct Observer<'a>(&'a Cell<usize>);
        impl PhaseObserver for Observer<'_> {
            fn on_enter_phase(
                &mut self,
                phase: MemoryPhase,
                id: &RenderPhaseIdentity,
            ) -> gen_core::Result<()> {
                assert_eq!(phase, MemoryPhase::Denoise);
                assert_eq!((id.pass, id.phase), (0, 0));
                assert_eq!(
                    id.geometry,
                    MemoryGeometry {
                        width: 64,
                        height: 48,
                        frames: 19,
                        batch: 1,
                        reference_count: 0
                    }
                );
                self.0.set(self.0.get() + 1);
                Ok(())
            }
            fn on_leave_phase(&mut self, _: MemoryPhase) -> gen_core::Result<()> {
                panic!("failed prepare cannot complete a phase")
            }
        }

        let entered = Cell::new(0);
        let mut observer = Observer(&entered);
        let request = GenerationRequest {
            width: 64,
            height: 48,
            frames: Some(19),
            steps: Some(2),
            seed: Some(37),
            ..Default::default()
        };
        let result = Pipeline::new(Path::new(""), &Device::Cpu).render_with_observer(
            &request,
            &MochiVaeConfig::default(),
            || {
                assert_eq!(entered.get(), 1);
                Err(CandleError::Msg("injected prepare failure".into()))
            },
            Some(&mut observer),
            &mut |_| panic!("progress before prepare"),
        );
        assert!(
            matches!(result, Err(CandleError::Msg(message)) if message == "injected prepare failure")
        );
        assert_eq!(entered.get(), 1);
    }

    /// SW-7522: the negative caption is encoded only for an active NAG, and then it is the NAG
    /// negative prompt, never the CFG one; phi or alpha 0 encodes exactly what NAG off encodes.
    #[test]
    fn conditioning_encodes_the_nag_negative_only_when_active() {
        let caps = crate::descriptor().capabilities;
        let request = |nag: Option<(f32, f32)>| GenerationRequest {
            prompt: "kitten".into(),
            negative_prompt: Some("cfg negative".into()),
            guidance: Some(1.0),
            features: gen_core::FeatureParams {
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
        let encode = |req: &GenerationRequest| {
            let nag = caps.resolve_nag(req).unwrap();
            let mut prompts = Vec::new();
            let conditioning = conditioning_from(req, nag, |prompt| {
                prompts.push(prompt.to_owned());
                Ok(MochiTextConditioning {
                    prompt_embeds: Tensor::zeros((1, 3, 4), DType::F32, &Device::Cpu)?,
                    prompt_attention_mask: Tensor::ones((1, 3), DType::F32, &Device::Cpu)?,
                })
            })
            .unwrap();
            let pass = match conditioning.step_guidance(1.0, nag).unwrap() {
                StepGuidance::Cfg(_) => "cfg",
                StepGuidance::Nag(_) => "nag",
            };
            (prompts, conditioning.enc.dims().to_vec(), pass)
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
        let cfg_only = conditioning_from(&request(None), None, |_| {
            Ok(MochiTextConditioning {
                prompt_embeds: Tensor::zeros((1, 3, 4), DType::F32, &Device::Cpu)?,
                prompt_attention_mask: Tensor::ones((1, 3), DType::F32, &Device::Cpu)?,
            })
        })
        .unwrap();
        assert!(cfg_only.step_guidance(1.0, Some(&nag)).is_err());
    }

    /// `to_uint8_frames` clips to [0, 255] and lays frames out row-major `(F, H, W, 3)`.
    #[test]
    fn to_uint8_frames_clips_and_scales() {
        let dev = Device::Cpu;
        // 1 frame, 1×2 pixels, 3 channels: pixel0=(-2,-1,0)→((x+1)/2)=(-0.5,0,0.5)→round→(0,0,128);
        // pixel1=(1,2,3)→(1,1.5,2)→clip→(255,255,255).
        let v = Tensor::from_vec(
            vec![-2.0f32, 1.0, -1.0, 2.0, 0.0, 3.0],
            (1, 3, 1, 1, 2),
            &dev,
        )
        .unwrap();
        let out = to_uint8_frames(&v).unwrap();
        assert_eq!(out.dims(), &[1, 1, 2, 3]);
        let px = out.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        assert_eq!(px, vec![0, 0, 128, 255, 255, 255]);
    }

    /// `frames_to_images` splits `(F, H, W, 3)` into per-frame RGB8 `Image`s.
    #[test]
    fn frames_to_images_splits_per_frame() {
        let dev = Device::Cpu;
        let f = Tensor::from_vec(vec![10u8, 20, 30, 40, 50, 60], (2, 1, 1, 3), &dev).unwrap();
        let imgs = frames_to_images(&f).unwrap();
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0].width, 1);
        assert_eq!(imgs[0].height, 1);
        assert_eq!(imgs[0].pixels, vec![10, 20, 30]);
        assert_eq!(imgs[1].pixels, vec![40, 50, 60]);
    }
}
