//! The **Wan-VACE** controllable-video provider (`wan_vace`, Wan2.1-VACE-14B) — the candle
//! (Windows/CUDA) sibling of `mlx-gen-wan`'s `wan_vace`. Registers as `backend = "candle"`,
//! [`Modality::Video`].
//!
//! VACE is **mode-agnostic at the engine boundary**, exactly like diffusers `WanVACEPipeline`: the
//! SceneWorks worker builds the per-mode control video + mask (replace_person = the person-region-
//! neutralized clip + the person mask; extend/bridge = the source frames at the kept positions + a
//! generated-span mask) and passes them as one [`Conditioning::ControlClip`]. This provider
//! VAE-encodes the inactive/reactive split + unfolds the mask into the 96-channel control latent
//! ([`crate::vace::prepare_video_latents`] / `prepare_masks`) and runs
//! the CFG VACE denoise loop (`denoise_vace`). Reference images (from
//! [`Conditioning::Reference`]) become leading latent frames and are dropped after denoise (diffusers
//! `latents[:, :, num_reference_images:]`).
//!
//! **Snapshot layout** (diffusers): `transformer/` (the VACE DiT, diffusers tensor names), `text_encoder/`
//! (UMT5-XXL), `vae/` (the z16 Wan VAE — needs the encoder for the control encode), `tokenizer/`.
//!
//! **Dtypes:** the VACE DiT runs **bf16** (norms/modulation upcast to f32); UMT5 runs **bf16**
//! (sc-12778 — halving the f32 encoder resident + its ENCODE-stage transient; the DiT `embed_text`
//! already casts the context to bf16, removing the old f32→bf16 boundary); the VAE runs **f32** — the
//! candle Wan regime. LoRA / on-the-fly quantization are **deferred** (rejected at load).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::{
    self, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, Modality, ModelDescriptor, Progress, Quant, WeightsSource,
};
use candle_gen::{CandleError, Result as CResult};

use crate::config::{
    TextEncoderConfig, Vae16Config, WanVaceConfig, DEFAULT_FPS_VACE, DEFAULT_GUIDANCE_VACE,
    DEFAULT_STEPS_VACE, MAX_AREA_14B, MODEL_ID_VACE, NEGATIVE_FALLBACK, SIZE_MULTIPLE_14B,
    VACE_FLOW_SHIFT,
};
use crate::pipeline::{create_noise, frames_to_images};
use crate::rope::WanRope;
use crate::scheduler::Sampler;
use crate::text_encoder::Umt5Encoder;
use crate::vace::{
    build_vace_control, denoise_vace, prepare_masks, prepare_video_latents, vace_control_scales,
    WanVaceTransformer,
};
/// Concrete z16 VAE assigned to the VACE route.
pub type ProviderVae = crate::vae16::WanVae16;

/// Resolve the VACE route's load-bearing VAE geometry.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    (provider_id == MODEL_ID_VACE).then_some(ProviderVae::VAE_TILING)
}
use crate::wan14b::preprocess_i2v_image;

const DIT_DTYPE: DType = DType::BF16;
// UMT5 runs bf16 (sc-12778 — halving the f32 encoder resident + its ENCODE-stage transient; the DiT
// `embed_text` already casts the context to bf16, so this removes the old f32→bf16 boundary).
const ENC_DTYPE: DType = DType::BF16;
const VAE_DTYPE: DType = DType::F32;
const Z_DIM: usize = 16;
const VAE_T: usize = ProviderVae::VAE_TILING.temporal_scale as usize;

#[derive(Clone)]
struct Components {
    te: Arc<Umt5Encoder>,
    dit: Arc<WanVaceTransformer>,
    vae: Arc<ProviderVae>,
    /// UMT5 tokenizer, loaded+parsed **once** at component load and reused across encodes (sc-8991 /
    /// F-011) instead of re-parsing `tokenizer.json` per prompt/branch.
    tok: Arc<gen_core_tokenizer::TextTokenizer>,
}

struct Pipeline {
    te_cfg: TextEncoderConfig,
    vace_cfg: WanVaceConfig,
    vae_cfg: Vae16Config,
    root: PathBuf,
    device: Device,
}

impl Pipeline {
    fn load(root: &Path, device: &Device) -> Self {
        Self {
            te_cfg: TextEncoderConfig::umt5_xxl(),
            vace_cfg: WanVaceConfig::vace_14b(),
            vae_cfg: Vae16Config::wan21(),
            root: root.to_path_buf(),
            device: device.clone(),
        }
    }

    fn component_vb(&self, sub: &str, dtype: DType) -> CResult<VarBuilder<'static>> {
        // Shared Wan component loader (sc-9000 / F-020); the crafted snapshot description stays local.
        crate::text_encode::component_vb(
            &self.root,
            sub,
            dtype,
            &self.device,
            "wan-vace",
            "Wan2.1-VACE-14B diffusers",
        )
    }

    fn load_components(&self) -> CResult<Components> {
        let te = Umt5Encoder::new(&self.te_cfg, self.component_vb("text_encoder", ENC_DTYPE)?)?;
        let dit =
            WanVaceTransformer::new(&self.vace_cfg, self.component_vb("transformer", DIT_DTYPE)?)?;
        // The control encode needs the VAE encoder.
        let vae =
            ProviderVae::new_with_encoder(&self.vae_cfg, self.component_vb("vae", VAE_DTYPE)?)?;
        let tok = crate::text_encode::build_umt5_tokenizer(&self.root, &self.te_cfg, "wan-vace")?;
        Ok(Components {
            te: Arc::new(te),
            dit: Arc::new(dit),
            vae: Arc::new(vae),
            tok: Arc::new(tok),
        })
    }

    /// Tokenize + UMT5-encode `prompt` → `[1, 512, 4096]` (bf16, sc-12778), zero-padded to `max_length`
    /// (the DiT cross-attends over the 512-padded context — the same rule as the base Wan). Shared Wan
    /// text-encode routine (sc-9000 / F-020).
    fn encode(&self, comps: &Components, prompt: &str) -> CResult<Tensor> {
        crate::text_encode::umt5_encode_padded(
            &comps.tok,
            &self.te_cfg,
            &comps.te,
            prompt,
            &self.device,
            ENC_DTYPE,
            "wan-vace",
        )
    }

    /// Stack a list of frame [`Image`]s → a `[1, 3, F, H, W]` clip in `[-1, 1]` (the Wan VAE input
    /// convention), via the per-frame cover-fit resize + center-crop.
    fn preprocess_clip(&self, frames: &[Image], width: u32, height: u32) -> CResult<Tensor> {
        if frames.is_empty() {
            return Err(CandleError::Msg(
                "wan-vace: control clip has no frames".into(),
            ));
        }
        let planes: Vec<Tensor> = frames
            .iter()
            .map(|im| preprocess_i2v_image(im, width, height, &self.device)) // [1,3,1,H,W]
            .collect::<CResult<_>>()?;
        let refs: Vec<&Tensor> = planes.iter().collect();
        Ok(Tensor::cat(&refs, 2)?) // [1,3,F,H,W]
    }

    fn render(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        comps: &Components,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        crate::sc20686_observer::observe("process-start", 0, 0, 0);
        let clip = req
            .control_clip()
            .ok_or_else(|| CandleError::Msg("wan-vace: requires a ControlClip".into()))?;
        let width = req.width;
        let height = req.height;
        let steps = req
            .steps
            .map(|s| s as usize)
            .unwrap_or(DEFAULT_STEPS_VACE as usize);
        let shift = req
            .scheduler_shift
            .map(|s| s as f64)
            .unwrap_or(VACE_FLOW_SHIFT);
        let sampler = Sampler::parse(req.sampler.as_deref());
        let seed = req.seed.unwrap_or_else(gen_core::default_seed);
        let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE_VACE) as f64;
        let cfg_disabled = guidance <= 1.0;
        let fps = req.fps.unwrap_or(DEFAULT_FPS_VACE);

        // Control video [-1,1] + mask [0,1] (diffusers `clamp((m+1)/2)`), each [1,3,F,H,W].
        let control_video = self.preprocess_clip(clip.frames, width, height)?;
        let mask = self.preprocess_clip(clip.mask, width, height)?;
        if let Some((persistent, transient, shape, dtype)) =
            crate::sc20686_observer::campaign_evidence(|| {
                (
                    (control_video.elem_count() as u64)
                        .saturating_mul(VAE_DTYPE.size_in_bytes() as u64),
                    (mask.elem_count() as u64).saturating_mul(VAE_DTYPE.size_in_bytes() as u64),
                    format!("{:?};{:?}", control_video.dims(), mask.dims()),
                    format!("{:?}", control_video.dtype()),
                )
            })
        {
            crate::sc20686_observer::observe_tensor(
                "prefill-peak",
                "control-mask-prepared",
                persistent,
                transient,
                0,
                shape,
                dtype,
                "control-mask",
                "applied",
            );
        }
        let mask = ((mask + 1.0)? * 0.5)?; // (m+1)/2 ∈ [0,1]

        // Reference images (optional) → [1,3,1,H,W] each.
        let references: Vec<Tensor> = req
            .conditioning
            .iter()
            .filter_map(|c| match c {
                Conditioning::Reference { image, .. } => Some(image),
                _ => None,
            })
            .map(|im| preprocess_i2v_image(im, width, height, &self.device))
            .collect::<CResult<_>>()?;
        let num_ref = references.len();

        // Stage 1: UMT5 text encode + project to the DiT context.
        let (ctx_pos, ctx_neg, ctx_nag) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let pos = self.encode(comps, &req.prompt)?;
                let ctx_pos = comps.dit.embed_text(&pos)?;
                let ctx_neg = if cfg_disabled {
                    None
                } else {
                    let neg = req.negative_prompt.as_deref().unwrap_or(NEGATIVE_FALLBACK);
                    Some(comps.dit.embed_text(&self.encode(comps, neg)?)?)
                };
                let ctx_nag = nag
                    .map(|config| -> CResult<Tensor> {
                        let raw = self.encode(comps, &config.negative_prompt)?;
                        Ok(comps.dit.embed_text(&raw)?)
                    })
                    .transpose()?;
                Ok((ctx_pos, ctx_neg, ctx_nag))
            },
        )?;
        // Stage 2: z16 VAE-encode the control + mask → the 96-ch control latent.
        let patch_h = self.vace_cfg.base.patch.1;
        let video_latents = prepare_video_latents(&comps.vae, &control_video, &mask, &references)?;
        let mask_latents = prepare_masks(&mask, patch_h, num_ref)?;
        let control = build_vace_control(&video_latents, &mask_latents)?;
        let (_, _, t_total, h_lat, w_lat) = control.dims5()?;

        // Per-vace-layer control scale (diffusers `conditioning_scale`); default 1.0. sc-20261:
        // VACE exposes ONE conditioning scale for the whole hint stack, so the requested
        // `masking_strength` weights the mask/video control by multiplying it — the mechanism the
        // dual-expert sibling (`model_vace_fun.rs`) already used, now shared via
        // [`vace_control_scales`] so the two routes cannot drift. `masking_strength = 1.0` (the
        // contract default) leaves this byte-identical to the pre-sc-20261 expression.
        //
        // The whole vector is resolved by the shared seam rather than being assembled here, so the
        // honor wiring has one testable definition; `render_binds_scales_to_the_shared_resolver`
        // pins this line to it (a call site that rebuilt the vec inline would silently un-honor the
        // knob while every unit test on the seam stayed green).
        let scales = vace_control_scales(req, self.vace_cfg.vace_layers.len());

        // RoPE for the (ref-extended) token grid.
        let (pt, ph, pw) = self.vace_cfg.base.patch;
        let (ppf, pph, ppw) = (t_total / pt, h_lat / ph, w_lat / pw);
        let (cos, sin) = WanRope::new(&self.vace_cfg.base).cos_sin(ppf, pph, ppw, &self.device)?;

        // Seeded init noise [1, 16, T_total, h, w].
        let init_noise = create_noise(seed, Z_DIM, t_total, h_lat, w_lat, &self.device)?;

        // Stage 3: CFG VACE denoise.
        let total = steps as u32;
        let mut on_step = |i: usize| {
            on_progress(Progress::Step {
                current: i as u32,
                total,
            })
        };
        let attn_budget = crate::i2v_memory_strategy::selected_attention_budget(req)?;
        let latents = crate::transformer::with_dit_attn_scores_budget(attn_budget, || {
            denoise_vace(
                &comps.dit,
                &control,
                &scales,
                sampler,
                steps,
                shift,
                guidance,
                &ctx_pos,
                ctx_neg.as_ref(),
                vace_nag(ctx_nag.as_ref(), nag, num_ref),
                &init_noise,
                &cos,
                &sin,
                &req.cancel,
                &mut on_step,
            )
        })?;

        // Drop the leading reference latent frames (diffusers `latents[:, :, num_reference_images:]`).
        let latents = if num_ref > 0 {
            latents.narrow(2, num_ref, t_total - num_ref)?
        } else {
            latents
        };

        // Stage 4: z16 VAE decode → RGB frames. VACE-14B decodes the SAME z16 `WanVae16` at up to
        // 1280×720 as the A14B render, so it needs the SAME memory-bounded + im2col-safe path
        // (sc-12758): `decode_budgeted` streams the temporal axis, adds budgeted **spatial** tiling so a
        // single high-res frame can't spike VRAM (48 GiB single-pass would OOM a 24 GB card), forces
        // tiling below the candle conv2d im2col-safe cap so the untiled decode can't silently corrupt,
        // and returns a catchable error rather than OOM-ing when over budget.
        let decode_cap = crate::i2v_memory_strategy::selected_decode_cap(req)?;
        let decoded = comps.vae.decode_budgeted_with_cancel_and_tile_cap(
            &latents,
            &req.cancel,
            decode_cap,
        )?;
        let images = frames_to_images(&decoded)?;
        crate::sc20686_observer::observe("post-run-release", 0, 0, 0);
        Ok((images, fps))
    }

    /// Staged S+D+A+T render (`SW-7440`): load TE+VAE-encoder -> drop -> load/stream VACE DiT ->
    /// drop -> reload VAE decoder, with explicit attention chunk budget and optional deferred
    /// main-block streaming.
    fn render_staged(
        &self,
        req: &GenerationRequest,
        nag: Option<&gen_core::NagConfig>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32)> {
        crate::sc20686_observer::observe("process-start", 0, 0, 0);
        let clip = req
            .control_clip()
            .ok_or_else(|| CandleError::Msg("wan-vace: requires a ControlClip".into()))?;
        let width = req.width;
        let height = req.height;
        let steps = req
            .steps
            .map(|s| s as usize)
            .unwrap_or(DEFAULT_STEPS_VACE as usize);
        let shift = req
            .scheduler_shift
            .map(|s| s as f64)
            .unwrap_or(VACE_FLOW_SHIFT);
        let sampler = Sampler::parse(req.sampler.as_deref());
        let seed = req.seed.unwrap_or_else(gen_core::default_seed);
        let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE_VACE) as f64;
        let cfg_disabled = guidance <= 1.0;
        let fps = req.fps.unwrap_or(DEFAULT_FPS_VACE);

        let control_video = self.preprocess_clip(clip.frames, width, height)?;
        let mask = ((self.preprocess_clip(clip.mask, width, height)? + 1.0)? * 0.5)?;
        let references: Vec<Tensor> = req
            .conditioning
            .iter()
            .filter_map(|c| match c {
                Conditioning::Reference { image, .. } => Some(image),
                _ => None,
            })
            .map(|im| preprocess_i2v_image(im, width, height, &self.device))
            .collect::<CResult<_>>()?;
        let num_ref = references.len();

        let sync = || -> CResult<()> {
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )
        };

        // Stage 1: UMT5 raw text encode, then drop TE.
        req.cancel.check_or(|| CandleError::Canceled)?;
        let (pos_raw, neg_raw, nag_raw) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let tok =
                    crate::text_encode::build_umt5_tokenizer(&self.root, &self.te_cfg, "wan-vace")?;
                let te =
                    Umt5Encoder::new(&self.te_cfg, self.component_vb("text_encoder", ENC_DTYPE)?)?;
                let pos = crate::text_encode::umt5_encode_padded(
                    &tok,
                    &self.te_cfg,
                    &te,
                    &req.prompt,
                    &self.device,
                    ENC_DTYPE,
                    "wan-vace",
                )?;
                let neg = if cfg_disabled {
                    None
                } else {
                    let neg_p = req.negative_prompt.as_deref().unwrap_or(NEGATIVE_FALLBACK);
                    Some(crate::text_encode::umt5_encode_padded(
                        &tok,
                        &self.te_cfg,
                        &te,
                        neg_p,
                        &self.device,
                        ENC_DTYPE,
                        "wan-vace",
                    )?)
                };
                let nag_raw = nag
                    .map(|config| {
                        crate::text_encode::umt5_encode_padded(
                            &tok,
                            &self.te_cfg,
                            &te,
                            &config.negative_prompt,
                            &self.device,
                            ENC_DTYPE,
                            "wan-vace",
                        )
                    })
                    .transpose()?;
                Ok((pos, neg, nag_raw))
            },
        )?;
        sync()?;

        // Stage 2: z16 VAE-encode control + mask, then drop VAE.
        req.cancel.check_or(|| CandleError::Canceled)?;
        let control = {
            let vae =
                ProviderVae::new_with_encoder(&self.vae_cfg, self.component_vb("vae", VAE_DTYPE)?)?;
            let patch_h = self.vace_cfg.base.patch.1;
            let video_latents = prepare_video_latents(&vae, &control_video, &mask, &references)?;
            let mask_latents = prepare_masks(&mask, patch_h, num_ref)?;
            build_vace_control(&video_latents, &mask_latents)?
        };
        sync()?;

        let (_, _, t_total, h_lat, w_lat) = control.dims5()?;
        let scales = vace_control_scales(req, self.vace_cfg.vace_layers.len());
        let (pt, ph, pw) = self.vace_cfg.base.patch;
        let (ppf, pph, ppw) = (t_total / pt, h_lat / ph, w_lat / pw);
        let (cos, sin) = WanRope::new(&self.vace_cfg.base).cos_sin(ppf, pph, ppw, &self.device)?;
        let init_noise = create_noise(seed, Z_DIM, t_total, h_lat, w_lat, &self.device)?;

        // Stage 3: load or stream VACE DiT -> denoise -> drop DiT.
        req.cancel.check_or(|| CandleError::Canceled)?;
        let attn_budget = crate::i2v_memory_strategy::selected_attention_budget(req)?;
        let block_window = crate::i2v_memory_strategy::selected_transformer_window(req)?;
        let latents = {
            let dit_vb = self.component_vb("transformer", DIT_DTYPE)?;
            let dit = if let Some(window) = block_window {
                WanVaceTransformer::new_deferred(
                    &self.vace_cfg,
                    dit_vb,
                    window,
                    req.cancel.clone(),
                )?
            } else {
                WanVaceTransformer::new(&self.vace_cfg, dit_vb)?
            };
            let ctx_pos = dit.embed_text(&pos_raw)?;
            let ctx_neg = neg_raw
                .as_ref()
                .map(|neg| dit.embed_text(neg))
                .transpose()?;
            let ctx_nag = nag_raw
                .as_ref()
                .map(|negative| dit.embed_text(negative))
                .transpose()?;
            let total = steps as u32;
            let mut on_step = |i: usize| {
                on_progress(Progress::Step {
                    current: i as u32,
                    total,
                })
            };
            crate::transformer::with_dit_attn_scores_budget(attn_budget, || {
                denoise_vace(
                    &dit,
                    &control,
                    &scales,
                    sampler,
                    steps,
                    shift,
                    guidance,
                    &ctx_pos,
                    ctx_neg.as_ref(),
                    vace_nag(ctx_nag.as_ref(), nag, num_ref),
                    &init_noise,
                    &cos,
                    &sin,
                    &req.cancel,
                    &mut on_step,
                )
            })?
        };
        sync()?;

        let latents = if num_ref > 0 {
            latents.narrow(2, num_ref, t_total - num_ref)?
        } else {
            latents
        };

        // Stage 4: reload z16 VAE decoder -> bounded decode.
        req.cancel.check_or(|| CandleError::Canceled)?;
        on_progress(Progress::Decoding);
        let vae = ProviderVae::new(&self.vae_cfg, self.component_vb("vae", VAE_DTYPE)?)?;
        let decode_cap = crate::i2v_memory_strategy::selected_decode_cap(req)?;
        let decoded =
            vae.decode_budgeted_with_cancel_and_tile_cap(&latents, &req.cancel, decode_cap)?;
        let images = frames_to_images(&decoded)?;
        crate::sc20686_observer::observe("post-run-release", 0, 0, 0);
        Ok((images, fps))
    }
}

/// A loaded Wan-VACE generator. Heavy components (UMT5, the VACE DiT, the z16 VAE) are loaded lazily on
/// the first `generate` and cached.
pub struct WanVaceGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    components: Mutex<Option<Components>>,
    i2v_memory: Option<crate::i2v_memory_strategy::PreparedWanI2vMemory>,
}

impl WanVaceGenerator {
    fn components(&self, pipe: &Pipeline) -> gen_core::Result<Components> {
        // `cached` recovers a poisoned lock (sc-9015) internally; `?` bridges the candle-side
        // `load_components` error into `gen_core::Error`.
        Ok(candle_gen::cached(&self.components, || {
            pipe.load_components()
        })?)
    }

    fn generate_inner(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        crate::sc20686_observer::observe("process-start", 0, 0, 0);
        self.validate(req)?;
        if let Some(prepared) = &self.i2v_memory {
            crate::i2v_memory_strategy::validate_active_request(prepared, req)?;
        }
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let frames = control_clip_frames(req)?;
        let (latent_frames, latent_height, latent_width) =
            crate::wan14b::latent_dims(frames, req.width, req.height);
        let reference_count = u32::try_from(
            req.conditioning
                .iter()
                .filter(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
                .count(),
        )
        .map_err(|_| gen_core::Error::Msg("too many reference images".into()))?;
        let _campaign = crate::sc20686_observer::activate_requested(
            &self.root,
            &req.cancel,
            MODEL_ID_VACE,
            1,
            frames,
            req.width,
            req.height,
            latent_frames as u32,
            latent_height as u32,
            latent_width as u32,
            &req.prompt,
            req.guidance,
            reference_count,
        )
        .map_err(|error| gen_core::Error::Msg(format!("campaign activation: {error}")))?;
        let pipe = Pipeline::load(&self.root, &self.device);
        let render_result = if crate::i2v_memory_strategy::staged(req) {
            {
                let mut cached = candle_gen::lock_recover(&self.components);
                if cached.is_some() {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )
                    .map_err(gen_core::Error::from)?;
                    drop(cached.take());
                }
            }
            pipe.render_staged(req, nag, on_progress)
        } else {
            let components = self.components(&pipe)?;
            pipe.render(req, nag, &components, on_progress)
        };
        let (frames, fps) = match render_result {
            Ok(result) => result,
            Err(error) => {
                crate::sc20686_observer::observe_cancelled();
                return Err(error.into());
            }
        };
        crate::sc20686_observer::observe("post-run-release", 0, 0, 0);
        Ok(GenerationOutput::Video {
            frames,
            fps,
            audio: None,
        })
    }
}

/// The clip length a VACE request renders: the ControlClip's frame count, never `req.frames`
/// (validation refuses a disagreeing `frames`). Both VACE routes' generate paths and NAG workspace
/// prices read this one value.
pub(crate) fn control_clip_frames(req: &GenerationRequest) -> gen_core::Result<u32> {
    req.control_clip()
        .map(|clip| clip.frames.len() as u32)
        .ok_or_else(|| gen_core::Error::Msg("missing control clip".into()))
}

/// Extra live bytes an active NAG request adds to a VACE route's render (SW-7522), priced at the
/// geometry the render runs: the validated canvas (exact, on the 14B lattice) and the clip length
/// [`control_clip_frames`] gives, so a request that omits `frames` (the clip drives the length) is
/// priced at its clip rather than refused. Reference images keep the shared reference law: one
/// latent frame at the canvas each, packed ahead of the guided clip. `validate` is the route's own
/// request contract; a request it refuses returns that error. `Ok(None)` without active NAG.
pub(crate) fn vace_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    validate: fn(&ModelDescriptor, &GenerationRequest) -> gen_core::Result<()>,
) -> gen_core::Result<Option<u64>> {
    if descriptor.capabilities.resolve_nag(req)?.is_none() {
        return Ok(None);
    }
    validate(descriptor, req)?;
    gen_core::nag_request_workspace_bytes(
        &descriptor.capabilities,
        req,
        gen_core::NagRequestShape::of(req).with_frames(control_clip_frames(req)?),
    )
}

/// The Wan-VACE request contract, shared by [`Generator::validate`] and the NAG workspace price.
fn validate_vace_request(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    descriptor
        .capabilities
        .validate_request(MODEL_ID_VACE, req)?;
    descriptor.capabilities.resolve_nag(req)?;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(
            "wan-vace: prompt must not be empty".into(),
        ));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg("wan-vace: steps must be >= 1".into()));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE_14B) || !req.height.is_multiple_of(SIZE_MULTIPLE_14B)
    {
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: width/height must be multiples of {SIZE_MULTIPLE_14B} (got {}x{})",
            req.width, req.height
        )));
    }
    // The 14B VACE DiT (14B params + a 96-ch control stream) fails opaquely (OOM) far over the
    // envelope. Reject past the shared A14B cap with an actionable message, mirroring the A14B
    // MoE lane (`wan14b.rs`, sc-9028 / F-044); the incident class F-090 (sc-11215) left open here.
    let area = req.width as usize * req.height as usize;
    if area > MAX_AREA_14B {
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: width×height ({}×{} = {area} px) exceeds the max area {MAX_AREA_14B} px \
             (1280×720); reduce the resolution",
            req.width, req.height
        )));
    }
    let clip = req.control_clip().ok_or_else(|| {
        gen_core::Error::Msg(
            "wan-vace: needs a ControlClip (the masked control video — the worker builds it per \
             mode: replace_person / extend / bridge)"
                .into(),
        )
    })?;
    // sc-20261 — `masking_strength` and `start_frame` were silently dropped on this route while
    // the dual-expert sibling (`model_vace_fun.rs`) already honored the first and refused the
    // second. These are that sibling's checks verbatim, so a request gets the same answer from
    // both candle VACE routes. `masking_strength` reaches the render through
    // [`weighted_control_scale`], and the range is load-bearing there: it multiplies the
    // per-vace-layer conditioning scale, so a negative or >1 value would invert or over-drive
    // every hint injection rather than weight it.
    if !clip.masking_strength.is_finite() || !(0.0..=1.0).contains(&clip.masking_strength) {
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: masking_strength must be finite and in [0,1] (got {})",
            clip.masking_strength
        )));
    }
    if clip.start_frame != 0 {
        return Err(gen_core::Error::Unsupported(
            "wan-vace currently applies ControlClip only at start_frame=0".into(),
        ));
    }
    // `mode` is already realized in the worker-rasterized control mask; all replacement modes
    // therefore use the same VACE mask path here (the sibling's rule, unchanged).
    if clip.frames.len() != clip.mask.len() {
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: control frames ({}) and mask frames ({}) length mismatch",
            clip.frames.len(),
            clip.mask.len()
        )));
    }
    // Control clip frame count must be 1 + 4·k (one z16 VAE temporal chunk + groups of 4).
    if clip.frames.len() % VAE_T != 1 {
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: control clip frame count must be 1 + 4·k (got {})",
            clip.frames.len()
        )));
    }
    if clip.frames.len() > crate::MAX_WAN_FRAMES {
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: control clip frame count {} exceeds the maximum {}",
            clip.frames.len(),
            crate::MAX_WAN_FRAMES
        )));
    }
    let reference_count = req
        .conditioning
        .iter()
        .filter(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
        .count();
    let combined = crate::combined_conditioning_latents(clip.frames.len(), reference_count)
        .ok_or_else(|| {
            gen_core::Error::Msg(
                "wan-vace: control/reference temporal conditioning size overflowed".into(),
            )
        })?;
    if combined > crate::MAX_WAN_CONDITIONING_LATENTS {
        let control_latents = 1 + (clip.frames.len() - 1) / VAE_T;
        return Err(gen_core::Error::Msg(format!(
            "wan-vace: control clip uses {control_latents} latent frames and {reference_count} \
             reference images, totaling {combined}; the maximum combined temporal conditioning \
             budget is {}",
            crate::MAX_WAN_CONDITIONING_LATENTS
        )));
    }
    // The VACE output frame count is driven solely by the ControlClip (`render` derives the
    // temporal length from `clip.frames`, never `req.frames`). A request carrying a `frames`
    // that disagrees with the clip would silently render the clip's length instead — the F-043
    // silently-ignored-input class (sc-9027). Reject the disagreement with an actionable error.
    if let Some(f) = req.frames {
        if f as usize != clip.frames.len() {
            return Err(gen_core::Error::Msg(format!(
                "wan-vace: req.frames ({f}) disagrees with the ControlClip frame count ({}); \
                 the VACE output length is driven by the control clip — omit `frames` or set it \
                 to {}",
                clip.frames.len(),
                clip.frames.len()
            )));
        }
    }
    Ok(())
}

impl Generator for WanVaceGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_vace_request(&self.descriptor, req)
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        vace_nag_workspace_bytes(&self.descriptor, req, validate_vace_request)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let (out, step_cache) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        });
        let mut report = gen_core::GenerationReport::from_output(out?);
        report.step_cache = step_cache;
        report.nag = crate::nag_execution_report(
            &self.descriptor,
            req,
            req.steps.unwrap_or(DEFAULT_STEPS_VACE),
        )?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture(self, req, on_progress)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        })
        .0
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.i2v_memory.as_ref().map(|prepared| &prepared.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.i2v_memory.as_ref().map_or_else(
            || gen_core::MemorySafetyDecision::Reject {
                reason: "wan_vace loaded route has no sealed memory contract".to_owned(),
            },
            |prepared| crate::i2v_memory_strategy::safety_check(prepared, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        match &self.i2v_memory {
            Some(prepared) => crate::i2v_memory_strategy::prepare_execution(
                prepared,
                self.device.clone(),
                context,
            ),
            None => Ok(None),
        }
    }
}

/// The NAG binding of a VACE render (SW-7522), from the projected negative prompt.
pub(crate) fn vace_nag<'a>(
    negative: Option<&'a Tensor>,
    config: Option<&'a gen_core::NagConfig>,
    reference_frames: usize,
) -> Option<crate::vace::VaceNag<'a>> {
    negative
        .zip(config)
        .map(|(negative, config)| crate::vace::VaceNag {
            negative,
            config,
            reference_frames,
        })
}

/// Primary typed route declaration for Candle Wan-VACE (`REG-1`, `AP5`).
pub(crate) fn route() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID_VACE,
        family: "wan",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("umt5_xxl", Some(512))],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::ControlClip, ConditioningKind::Reference],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec!["vace_control"],
                module_specs: vec![crate::vace::wan_vace_module_spec()],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec!["uni_pc", "euler", "dpmpp_2m", "unipc", "dpmpp2m"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("wan_vace_14b_dit")
                    .with_nag(gen_core_family::wan_nag::wan_vace_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("wan_z16_video_vae"),
                output_latent_space: Some(&candle_gen::gen_core::WAN_Z16_VIDEO_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::WAN_VAE16_CAUSAL_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["umt5_xxl"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["wan_vace_14b_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["wan_z16_video_vae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[] as &[Quant],
                plan: Some(crate::weight_plan::wan_vace_weight_plan()),
                ..Default::default()
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 16,
            max_size: 1280,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS_VACE),
            guidance: Some(DEFAULT_GUIDANCE_VACE),
            sampler: Some("uni_pc"),
            shift: Some(VACE_FLOW_SHIFT as f32),
            dimensions: Some((832, 480)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load),
    }
}

/// Wan-VACE descriptor — computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Construct a lazy candle Wan-VACE generator. `spec.weights` must be a [`WeightsSource::Dir`] pointing
/// at a Wan2.1-VACE-14B diffusers snapshot (`text_encoder/`, `transformer/`, `vae/`, `tokenizer/`).
/// LoRA / on-the-fly quantization are rejected (not wired).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "wan_vace expects a snapshot directory (text_encoder/ transformer/ vae/ tokenizer/), \
                 not a single .safetensors file"
                    .into(),
            ));
        }
    };
    if !spec.adapters.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "candle wan_vace does not support LoRA/LoKr yet".into(),
        ));
    }
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle wan_vace does not support on-the-fly Q4/Q8 quantization yet".into(),
        ));
    }
    let device = candle_gen::default_device()?;
    let i2v_memory = if spec.resolved_route.as_deref() == Some(MODEL_ID_VACE)
        && spec.prepared_file_pins().is_prepared()
    {
        Some(crate::i2v_memory_strategy::prepare(spec, MODEL_ID_VACE)?)
    } else {
        None
    };
    Ok(Box::new(WanVaceGenerator {
        descriptor: descriptor(),
        root,
        device,
        components: Mutex::new(None),
        i2v_memory,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vace::weighted_control_scale;
    use candle_gen::gen_core::ReplacementMode;

    /// SW-7522: the VACE NAG binding carries the render's reference-frame count to the denoise
    /// (the span the denoise leaves unguided), and is absent without a projected negative or an
    /// active config.
    #[test]
    fn vace_nag_binding_carries_the_reference_frame_count() {
        let negative = Tensor::zeros((1, 2, 4), DType::F32, &Device::Cpu).unwrap();
        let config = gen_core::NagConfig::default();
        for reference_frames in [0, 1, 3] {
            let nag = vace_nag(Some(&negative), Some(&config), reference_frames).unwrap();
            assert_eq!(nag.reference_frames, reference_frames);
        }
        assert!(vace_nag(None, Some(&config), 1).is_none());
        assert!(vace_nag(Some(&negative), None, 1).is_none());
    }

    #[test]
    fn descriptor_does_not_claim_staged_residency() {
        let caps = descriptor().capabilities;
        assert!(!caps.unconditionally_engages_staged_residency);
        assert!(!caps.supports_sequential_offload);
        assert_eq!(
            caps.staged_residency_availability(),
            candle_gen::gen_core::StagedResidencyAvailability::Absent
        );
    }

    fn control_req() -> GenerationRequest {
        let frame = Image {
            width: 64,
            height: 64,
            pixels: vec![0u8; 64 * 64 * 3],
        };
        GenerationRequest {
            prompt: "a person walking".into(),
            width: 64,
            height: 64,
            guidance: Some(5.0),
            conditioning: vec![Conditioning::ControlClip {
                frames: vec![
                    frame.clone(),
                    frame.clone(),
                    frame.clone(),
                    frame.clone(),
                    frame.clone(),
                ],
                mask: vec![
                    frame.clone(),
                    frame.clone(),
                    frame.clone(),
                    frame.clone(),
                    frame,
                ],
                masking_strength: 1.0,
                start_frame: 0,
                mode: ReplacementMode::default(),
            }],
            ..Default::default()
        }
    }

    fn control_req_with_counts(frames: usize, references: usize) -> GenerationRequest {
        let image = Image {
            width: 64,
            height: 64,
            pixels: vec![0u8; 64 * 64 * 3],
        };
        let mut req = control_req();
        req.conditioning = vec![Conditioning::ControlClip {
            frames: vec![image.clone(); frames],
            mask: vec![image.clone(); frames],
            masking_strength: 1.0,
            start_frame: 0,
            mode: ReplacementMode::default(),
        }];
        req.conditioning
            .extend((0..references).map(|_| Conditioning::Reference {
                image: image.clone(),
                strength: None,
            }));
        req
    }

    /// SW-7522 (Codex finding 1): an active NAG request on Wan-VACE is priced at the clip the
    /// ControlClip drives. Omitting `frames` prices exactly what `frames` = clip length prices (the
    /// shared default law refuses the omitted clip), the reference image stays on the shared
    /// reference law, a request `duration` changes nothing, inactive NAG costs nothing, and a request
    /// the route refuses (no clip, an off-grid canvas) is never priced. Pure arithmetic.
    #[test]
    fn vace_nag_workspace_prices_the_control_clip() {
        let descriptor = descriptor();
        let request = |frames: Option<u32>| {
            let mut req = control_req_with_counts(9, 1);
            req.count = 1;
            req.frames = frames;
            req.guidance = Some(1.0);
            req.features.nag = Some(gen_core::NagConfig {
                negative_prompt: "blurry, distorted".into(),
                ..Default::default()
            });
            req
        };
        let price = |req: &GenerationRequest| {
            vace_nag_workspace_bytes(&descriptor, req, validate_vace_request)
        };

        let omitted = price(&request(None)).expect("an omitted clip is priced");
        assert!(omitted.is_some_and(|bytes| bytes > 0));
        let explicit = request(Some(9));
        assert_eq!(omitted, price(&explicit).unwrap());
        assert_eq!(
            omitted,
            gen_core::nag_request_workspace_bytes(
                &descriptor.capabilities,
                &explicit,
                gen_core::NagRequestShape::of(&explicit),
            )
            .unwrap(),
            "the clip length and the shared reference law, nothing else"
        );
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID_VACE,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        assert_eq!(
            generator
                .request_nag_workspace_bytes(&request(None))
                .unwrap(),
            omitted,
            "the generator's override prices through the route's own resolver"
        );
        assert!(gen_core::nag_request_workspace_bytes(
            &descriptor.capabilities,
            &request(None),
            gen_core::NagRequestShape::of(&request(None)),
        )
        .is_err());

        let mut timed = request(None);
        timed.duration = Some(1.0);
        assert_eq!(price(&timed).unwrap(), omitted);

        for off in crate::tests::inactive_nag_requests(&request(None)) {
            assert_eq!(price(&off).unwrap(), None);
        }

        let mut no_clip = request(None);
        no_clip
            .conditioning
            .retain(|c| !matches!(c, Conditioning::ControlClip { .. }));
        assert!(!matches!(price(&no_clip), Ok(Some(_))));
        let mut off_grid = request(None);
        (off_grid.width, off_grid.height) = (70, 70);
        assert!(!matches!(price(&off_grid), Ok(Some(_))));
    }

    #[test]
    fn registers_as_candle_video() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .expect("wan_vace is registered");
        assert_eq!(g.descriptor().id, MODEL_ID_VACE);
        assert_eq!(g.descriptor().family, "wan");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Video);
        assert!(!g.descriptor().capabilities.mac_only);
    }

    #[test]
    fn descriptor_surface() {
        let d = descriptor();
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.accepts(ConditioningKind::ControlClip));
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.samplers.contains(&"uni_pc")); // curated spelling (sc-7296)
        assert!(d.capabilities.samplers.contains(&"unipc")); // legacy alias retained
        assert!(!d.capabilities.supports_lora);
    }

    #[test]
    fn validate_accepts_control_clip_and_rejects_bad_shapes() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();
        assert!(g.validate(&control_req()).is_ok());

        // No control clip.
        let mut no_clip = control_req();
        no_clip.conditioning.clear();
        assert!(g.validate(&no_clip).is_err());

        // Frame count not 1 + 4·k (4 frames).
        let frame = Image {
            width: 64,
            height: 64,
            pixels: vec![0u8; 64 * 64 * 3],
        };
        let mut bad_count = control_req();
        bad_count.conditioning = vec![Conditioning::ControlClip {
            frames: vec![frame.clone(), frame.clone(), frame.clone(), frame.clone()],
            mask: vec![frame.clone(), frame.clone(), frame.clone(), frame.clone()],
            masking_strength: 1.0,
            start_frame: 0,
            mode: ReplacementMode::default(),
        }];
        assert!(g.validate(&bad_count).is_err());

        // Size not a multiple of 16.
        let mut bad_size = control_req();
        bad_size.width = 70;
        assert!(g.validate(&bad_size).is_err());
    }

    #[test]
    fn validate_enforces_control_and_combined_conditioning_ceilings() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();

        assert!(g.validate(&control_req_with_counts(1025, 0)).is_ok());
        let error = g
            .validate(&control_req_with_counts(1029, 0))
            .expect_err("1029 control frames must fail");
        assert!(error.to_string().contains("maximum 1025"), "{error}");

        assert!(g.validate(&control_req_with_counts(5, 2)).is_ok());
        assert!(g.validate(&control_req_with_counts(5, 255)).is_ok());
        let error = g
            .validate(&control_req_with_counts(5, 256))
            .expect_err("258 combined conditioning latents must fail");
        assert!(
            error
                .to_string()
                .contains("maximum combined temporal conditioning budget is 257"),
            "{error}"
        );
    }

    /// sc-20261 — `masking_strength` is no longer silently dropped on the single-expert route: it
    /// reaches the render through the per-vace-layer conditioning scale, the same seam the
    /// dual-expert sibling uses.
    ///
    /// The assertion is deliberately made with a **non-default** strength on both halves of the
    /// seam. `masking_strength = 1.0` is the identity for this mechanism, so an assert at the
    /// default would pass against the old silently-dropping expression too — a false green.
    #[test]
    fn masking_strength_weights_the_control_scale() {
        // A non-default strength scales an explicit control_scale...
        assert!((weighted_control_scale(Some(0.5), 0.4) - 0.2).abs() < f32::EPSILON);
        // ...and, with no explicit control_scale, IS the scale (rather than the dropped 1.0).
        assert!((weighted_control_scale(None, 0.25) - 0.25).abs() < f32::EPSILON);
        // The pre-sc-20261 behaviour was `control_scale.unwrap_or(1.0)` alone; a non-default
        // strength must move the value away from it, or the knob is still inert.
        assert_ne!(weighted_control_scale(Some(0.5), 0.4), 0.5);
        assert_ne!(weighted_control_scale(None, 0.25), 1.0);
        // The contract default is the identity, so a default request is byte-identical.
        assert_eq!(weighted_control_scale(Some(0.75), 1.0), 0.75);
        assert_eq!(weighted_control_scale(None, 1.0), 1.0);

        // And the range the seam depends on is enforced at validate, not left to poison the hints.
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();
        let with_strength = |strength: f32| {
            let mut req = control_req();
            if let Conditioning::ControlClip {
                masking_strength, ..
            } = &mut req.conditioning[0]
            {
                *masking_strength = strength;
            }
            req
        };
        // A non-default but in-range strength validates (the knob is honored, not refused).
        assert!(g.validate(&with_strength(0.4)).is_ok());
        assert!(g.validate(&with_strength(0.0)).is_ok());
        for invalid in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            let err = g
                .validate(&with_strength(invalid))
                .expect_err("out-of-range masking_strength must be rejected");
            assert!(
                err.to_string().contains("masking_strength"),
                "names the field: {err}"
            );
        }
    }

    /// sc-20261 (adversarial-review follow-up) — the same claim asserted at the **resolution the
    /// render actually binds**: request in, per-vace-layer `scales` vector out. The scalar
    /// [`weighted_control_scale`] can be right while a call site bypasses it, so the seam under test
    /// is the whole vector.
    ///
    /// Non-default strengths throughout: at `masking_strength = 1.0` the resolved vector equals the
    /// pre-sc-20261 `req.control_scale.unwrap_or(1.0)` broadcast, so an assert at the default is a
    /// false green.
    #[test]
    fn resolved_control_scales_move_with_a_non_default_masking_strength() {
        let with = |control_scale: Option<f32>, strength: f32| {
            let mut req = control_req();
            req.control_scale = control_scale;
            if let Conditioning::ControlClip {
                masking_strength, ..
            } = &mut req.conditioning[0]
            {
                *masking_strength = strength;
            }
            req
        };
        // The pre-sc-20261 vector, for contrast — what a call site that dropped the knob resolves.
        let dropped =
            |req: &gen_core::GenerationRequest, n: usize| vec![req.control_scale.unwrap_or(1.0); n];

        // Explicit control_scale × non-default strength.
        let req = with(Some(0.5), 0.4);
        let got = vace_control_scales(&req, 3);
        assert_eq!(got.len(), 3, "one scale per vace layer");
        assert!(
            got.iter().all(|s| (s - 0.2).abs() < f32::EPSILON),
            "{got:?}"
        );
        assert_ne!(got, dropped(&req, 3), "the knob must move the whole vector");

        // No explicit control_scale: the strength IS the scale, not the dropped 1.0.
        let req = with(None, 0.25);
        let got = vace_control_scales(&req, 2);
        assert!(
            got.iter().all(|s| (s - 0.25).abs() < f32::EPSILON),
            "{got:?}"
        );
        assert_ne!(got, dropped(&req, 2));

        // The contract default is the identity — a default request resolves byte-identically to
        // the pre-sc-20261 expression, so nothing already rendering changes.
        for (cs, n) in [(Some(0.75_f32), 4_usize), (None, 4)] {
            let req = with(cs, 1.0);
            assert_eq!(vace_control_scales(&req, n), dropped(&req, n));
        }
        // A request with no ControlClip at all falls back to the default strength.
        let mut bare = control_req();
        bare.conditioning.clear();
        bare.control_scale = Some(0.6);
        assert_eq!(vace_control_scales(&bare, 2), vec![0.6, 0.6]);
    }

    /// sc-20261 (adversarial-review follow-up) — bind the two candle VACE **call sites** to
    /// [`vace_control_scales`].
    ///
    /// A unit test on the resolver cannot observe the call site: reverting either route's `scales`
    /// binding to the pre-sc-20261 `vec![req.control_scale.unwrap_or(1.0); n]` un-honors
    /// `masking_strength` while every arithmetic assertion above stays green. Neither route is
    /// drivable without real weights (the scales are resolved after the VAE encode), so the binding
    /// is pinned in the source instead — the same shape as `mlx-llm`'s
    /// `multi_frame_attention_has_no_quadratic_mask_allocation`.
    #[test]
    fn render_binds_scales_to_the_shared_resolver() {
        for (file, source) in [
            ("model_vace.rs", include_str!("model_vace.rs")),
            ("model_vace_fun.rs", include_str!("model_vace_fun.rs")),
        ] {
            let body = source
                .split("#[cfg(test)]")
                .next()
                .expect("production body precedes the test module");
            assert!(
                body.contains("vace_control_scales(req, self.vace_cfg.vace_layers.len())"),
                "{file}: `scales` must be resolved by the shared seam"
            );
            assert!(
                !body.contains("control_scale.unwrap_or("),
                "{file}: the pre-sc-20261 expression must not be reachable at the call site"
            );
        }
    }

    /// sc-20261 — `start_frame` was silently dropped here while the dual-expert sibling refused it.
    /// Mirror the sibling: a non-zero offset is the typed `Unsupported`, and `0` still validates.
    #[test]
    fn validate_refuses_non_zero_start_frame_like_the_sibling() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();
        // The default offset is unchanged.
        assert!(g.validate(&control_req()).is_ok());

        let mut offset = control_req();
        if let Conditioning::ControlClip { start_frame, .. } = &mut offset.conditioning[0] {
            *start_frame = 1;
        }
        let err = g
            .validate(&offset)
            .expect_err("start_frame != 0 must be refused");
        assert!(
            matches!(err, gen_core::Error::Unsupported(_)),
            "typed Unsupported, got {err:?}"
        );
        assert!(err.to_string().contains("start_frame"), "names it: {err}");
    }

    /// sc-20261 — `mode` is realized in the worker-rasterized mask, so every replacement mode keeps
    /// taking the same VACE mask path (the sibling's documented rule). Not a refusal.
    #[test]
    fn every_replacement_mode_still_validates() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();
        for m in [
            ReplacementMode::FaceOnly,
            ReplacementMode::FullPersonKeepOutfit,
            ReplacementMode::FullPersonReplaceOutfit,
        ] {
            let mut req = control_req();
            if let Conditioning::ControlClip { mode, .. } = &mut req.conditioning[0] {
                *mode = m;
            }
            assert!(g.validate(&req).is_ok(), "{m:?} must still validate");
        }
    }

    #[test]
    fn validate_rejects_whitespace_only_prompt() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();
        let mut req = control_req();
        req.prompt = " \t\n ".into();
        assert!(g.validate(&req).is_err());
    }

    /// F-124 (sc-11220): the VACE output length is driven solely by the ControlClip. A `req.frames`
    /// that agrees with the 5-frame clip passes; one that disagrees is rejected (rather than silently
    /// rendering the clip's length — the F-043 silently-ignored-input class).
    #[test]
    fn validate_rejects_frames_disagreeing_with_clip() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();

        // Agrees with the 5-frame control clip → accepted.
        let mut ok = control_req();
        ok.frames = Some(5);
        assert!(g.validate(&ok).is_ok());

        // Disagrees → rejected with a message that names both counts.
        let mut bad = control_req();
        bad.frames = Some(33);
        let err = g
            .validate(&bad)
            .expect_err("frames disagreeing with the clip must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("33") && msg.contains('5'),
            "names counts: {msg}"
        );
    }

    /// The shared A14B area cap is enforced on the VACE lane too (F-090 / sc-11215): an at-cap request
    /// passes and a grid-aligned over-cap request is rejected by the area check with an actionable
    /// message that names the cap — mirroring `wan14b.rs`'s `validate_enforces_max_area` (sc-9028).
    #[test]
    fn validate_enforces_max_area() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID_VACE, &spec)
            .unwrap();

        // Exactly at the cap (1280×720 = 921 600 px, both multiples of 16) is accepted. sc-12308:
        // upstream `Wan2.1` gives `vace-14B` the same `1280*720` bucket as the T2V/I2V 14B, so this
        // lane must render the canonical 720p rather than the TI2V-5B's `1280×704`.
        assert_eq!(1280 * 720, MAX_AREA_14B);
        let mut at_cap = control_req();
        at_cap.width = 1280;
        at_cap.height = 720;
        assert!(g.validate(&at_cap).is_ok());

        // Over the cap while both edges stay within `max_size` (1280×1280 = 1 638 400 px, both
        // grid-aligned and ≤ 1280) is rejected specifically by the area check, with an actionable
        // message naming the cap.
        let mut over = control_req();
        over.width = 1280;
        over.height = 1280;
        let err = g.validate(&over).expect_err("over-area must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("max area"), "message names the cap: {msg}");
    }

    #[test]
    fn load_rejects_adapters_quant_and_single_file() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let lora = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_adapters(vec![
            AdapterSpec::new("/lora.safetensors".into(), 1.0, AdapterKind::Lora),
        ]);
        assert!(matches!(
            load(&lora).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
        let quant = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(Quant::Q8);
        assert!(matches!(
            load(&quant).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
        let file = LoadSpec::new(WeightsSource::File("/w.safetensors".into()));
        assert!(load(&file).is_err());
    }
}
