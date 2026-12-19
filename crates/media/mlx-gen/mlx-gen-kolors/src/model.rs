//! Kolors T2I pipeline (sc-3094) — composes the ChatGLM3 conditioning, the leading-Euler scheduler,
//! the SDXL U-Net (with the ChatGLM context projection), real CFG, and the SDXL VAE decode.
//!
//! Mirrors diffusers `KolorsPipeline`: tokenize → ChatGLM3 `encode_prompt` (context = `hidden[-2]`,
//! pooled = `hidden[-1]` last token, with the left-padded `position_ids`) for the positive AND
//! negative prompt → CFG-batched U-Net denoise over `EulerDiscreteScheduler(leading)` → VAE decode
//! (latents / 0.13025). `time_ids` = `(H, W, 0, 0, H, W)` (the SDXL `_get_add_time_ids`).
//!
//! The whole pipeline is dtype-parametric; the parity gate (`tests/t2i_parity.rs`) runs f32.
//!
//! ## Component-residency split (epic 10834, sc-10840)
//!
//! For `OffloadPolicy::Sequential` (the shared `mlx_gen::Residency` seam) the 6B ChatGLM3 encoder is
//! the phase-A component dropped first: it is the dominant footprint, so encode → **drop** →
//! denoise/decode bounds peak unified memory to `max(ChatGLM3, U-Net+VAE)`. This module splits the
//! monolithic pipeline into a [`KolorsText`] (ChatGLM3 + tokenizer) phase and a [`KolorsHeavy`] (SDXL
//! U-Net + VAE) phase, both of which the composing [`Kolors`] struct holds and delegates to — so the
//! resident struct API (which the parity tests + trainer call) is byte-identical, while the registry
//! generator ([`crate::registry`]) holds the two phases separately in a `Residency` so it can drop the
//! encoder mid-job.

use mlx_rs::{random, Array, Dtype};

use mlx_gen::array::scalar;
use mlx_gen::gen_core::CfgBatching;
use mlx_gen::weights::Weights;
use mlx_gen::{
    schedule_sigmas, AdapterSpec, AlphaSchedule, CancelFlag, DiffusionSampler,
    DiscreteModelSampling, Error, GenerationRequest, Image, PreviewSink, Progress, Result,
    Scheduler,
};

use mlx_gen_sdxl::{
    apply_sdxl_adapters_with, decode_image, denoise,
    denoise_control_with_preview as denoise_control_registered, denoise_core_planned,
    denoise_curated_planned as denoise_curated_planned_registered,
    denoise_curated_with_preview as denoise_curated_registered,
    denoise_ip_control_with_preview as denoise_ip_control_registered,
    denoise_ip_with_preview as denoise_ip_registered, denoise_with_preview as denoise_registered,
    encode_init_latents, load_unet_with_config_streamed, load_vae, preprocess_control_image,
    Autoencoder, ControlContext, ControlNet, Denoiser, IpImageEncoder, LoraCoverage,
    SdxlForwardPlan, SdxlLoraReport, UNet2DConditionModel, UNetConfig,
};

use crate::chatglm3::{ChatGlmConfig, ChatGlmModel};
use crate::sampler::{KolorsEulerSampler, BETA_END, BETA_START, NUM_TRAIN_TIMESTEPS};
use crate::tokenizer::KolorsTokenizer;

/// VAE spatial downscale (latent is image/8 per side).
pub const SPATIAL_SCALE: i32 = 8;

/// The Kolors/SDXL U-Net has three resolution blocks and two exact downsample/upsample skip joins.
/// Combined with the `/8` VAE, each production image axis must be divisible by `8 * 2² = 32`.
pub const PRODUCTION_SPATIAL_MULTIPLE: i32 = SPATIAL_SCALE * 4;

/// Reject degenerate dimensions at the public struct-API boundary (F-020). The registered
/// `KolorsGenerator::generate_impl` runs `validate_request`, but the `pub fn generate*`/`img2img`
/// struct methods beneath it do not. A non-positive dimension, a non-multiple of the VAE scale, or
/// a VAE-valid dimension that becomes odd inside the U-Net would otherwise truncate or crash deep
/// in an MLX concatenate.
fn validate_dims(height: i32, width: i32) -> Result<()> {
    if height <= 0
        || width <= 0
        || height % PRODUCTION_SPATIAL_MULTIPLE != 0
        || width % PRODUCTION_SPATIAL_MULTIPLE != 0
    {
        return Err(Error::Msg(format!(
            "kolors: height and width must be positive multiples of {PRODUCTION_SPATIAL_MULTIPLE} (got {height}x{width})"
        )));
    }
    Ok(())
}

/// diffusers `KolorsImg2ImgPipeline` default `strength` (how much of the schedule to re-noise/denoise).
pub const DEFAULT_IMG2IMG_STRENGTH: f32 = 0.3;

/// The phase-A **text-encode** component (sc-10840): the 6B ChatGLM3 encoder + tokenizer. The
/// dominant Kolors footprint, so it is the one dropped first under `OffloadPolicy::Sequential`: encode
/// → **drop** → denoise/decode bounds peak unified memory to `max(ChatGLM3, U-Net+VAE)`.
pub struct KolorsText {
    chatglm: ChatGlmModel,
    tokenizer: KolorsTokenizer,
}

/// The phase-B **heavy render** component (sc-10840): the SDXL-family U-Net (with the ChatGLM context
/// projection) + the SDXL VAE, plus every `denoise_*_latents` assembly + the decode. Held after the
/// ChatGLM3 encoder is dropped under `Sequential`; both residencies run the identical denoise/decode
/// bodies, so a `Sequential` job is byte-identical to `Resident`.
pub struct KolorsHeavy {
    unet: UNet2DConditionModel,
    vae: Autoencoder,
    dtype: Dtype,
}

/// A loaded Kolors model: the [`KolorsText`] (ChatGLM3 + tokenizer) + [`KolorsHeavy`] (SDXL-family
/// U-Net + VAE) phases (sc-10840 split) held together, delegating the full struct API. This is the
/// direct API the parity tests + trainer call; the registry generator ([`crate::registry`]) holds the
/// two phases separately in a `Residency` so it can drop the encoder mid-job for `Sequential`.
pub struct Kolors {
    text: KolorsText,
    heavy: KolorsHeavy,
}

/// The SDXL-style micro-conditioning `time_ids` = `(H, W, 0, 0, H, W)` per row (the diffusers
/// `_get_add_time_ids` for `original_size == target_size`, no crop).
pub fn kolors_time_ids(batch: i32, height: i32, width: i32) -> Array {
    let (h, w) = (height as f32, width as f32);
    let row = [h, w, 0.0, 0.0, h, w];
    let mut v = Vec::with_capacity(batch as usize * 6);
    for _ in 0..batch {
        v.extend_from_slice(&row);
    }
    Array::from_slice(&v, &[batch, 6])
}

/// The CFG batching modes this family implements (sc-18317) — the doubled-batch single forward, and
/// nothing else. Published on every Kolors descriptor's `Capabilities::execution` so a request
/// selecting `Sequential` is a typed refusal at the shared floor instead of a silently batched run.
pub(crate) const CFG_BATCHING_MODES: [CfgBatching; 1] = [CfgBatching::Batched];

/// The mode one request runs: its explicit selection, or this family's own convention when unset.
///
/// `None` ⇒ [`CfgBatching::Batched`], which is exactly what every Kolors denoise did before
/// sc-18317 — so an untouched request is byte-for-byte unaffected. The value is already
/// domain-admitted by `Capabilities::validate_request`; this only resolves the default.
pub(crate) fn resolve_cfg_batching(req: &GenerationRequest) -> CfgBatching {
    req.memory
        .and_then(|memory| memory.cfg_batching)
        .unwrap_or(CfgBatching::Batched)
}

/// Fail closed on a batching mode this family does not implement.
fn require_batched_cfg(batching: CfgBatching) -> Result<()> {
    if batching.is_batched() {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "kolors: cfg_batching={} is not implemented — the ChatGLM3 conditioning assembly and the \
         shared SDXL denoise run guidance as one [cond, uncond] batch. Select \
         cfg_batching=batched, or leave memory.cfg_batching unset.",
        batching.label()
    )))
}

/// Assemble the U-Net conditioning batch (`context`, `pooled`, `time_ids`) so its batch dim matches
/// what `mlx_gen_sdxl::denoise*` feeds the U-Net latents (sc-9091, F-005). The shared engine only
/// CFG-batches the latents to B=2 when `cfg > 1.0` (`denoise_core`, sdxl pipeline.rs); with
/// `cfg <= 1.0` (guidance disabled, valid per capabilities) the latents stay B=1. Every Kolors mode
/// runs through this ONE helper so a single gate keeps all six denoise assemblies' batch dims correct:
///
/// - `cfg > 1.0` → `[positive, negative]` context/pooled (row 0 = cond, row 1 = uncond) + `time_ids(2)`;
///   `neg` **must** be `Some` (the caller encodes it).
/// - `cfg <= 1.0` → the positive row only + `time_ids(1)`; `neg` is ignored (the caller skips the whole
///   ChatGLM3-6B negative encode).
///
/// Before this gate the assemblies unconditionally built B=2 conditioning, so a CFG-off request handed
/// the U-Net B=1 latents with B=2 conditioning and the attention reshape failed mid-denoise.
///
/// `batching` is the request's resolved [`CfgBatching`] mode (sc-18317). Kolors implements
/// [`CfgBatching::Batched`] only — the doubled batch above is the whole guided path, and the shared
/// SDXL `denoise_core` this feeds reads row 0 / row 1 out of one forward. A `Sequential` mode is
/// refused **here**, at the deepest consumer, as well as at the shared request floor: the floor is
/// what makes the refusal reachable from every entry point, and this check is what makes it
/// impossible for a future caller to reach the assembly with a mode it does not implement.
fn cfg_conditioning(
    pos: &(Array, Array),
    neg: Option<&(Array, Array)>,
    cfg: f32,
    height: i32,
    width: i32,
    batching: CfgBatching,
) -> Result<(Array, Array, Array)> {
    use mlx_rs::ops::concatenate_axis;
    require_batched_cfg(batching)?;
    if cfg > 1.0 {
        // CFG batch order is [positive, negative] — `mlx_gen_sdxl::denoise*` reads row 0 as the text
        // (cond) and row 1 as the uncond.
        let neg = neg.ok_or_else(|| {
            Error::Msg(
                "kolors: CFG is on (guidance > 1.0) but no negative conditioning was supplied"
                    .into(),
            )
        })?;
        let conditioning = concatenate_axis(&[&pos.0, &neg.0], 0)?;
        let pooled = concatenate_axis(&[&pos.1, &neg.1], 0)?;
        Ok((conditioning, pooled, kolors_time_ids(2, height, width)))
    } else {
        // CFG off: B=1 conditioning to match the B=1 latents `denoise_core` keeps unbatched.
        Ok((
            pos.0.clone(),
            pos.1.clone(),
            kolors_time_ids(1, height, width),
        ))
    }
}

/// CFG-batch a preprocessed ControlNet control image to match the U-Net latents' batch dim (sc-9343,
/// follow-up to F-005). The Kolors ControlNet sees the SAME CFG-batched input as the U-Net:
///
/// - `cfg > 1.0` → duplicate the control image to `[cond, uncond]` (B=2), matching the CFG-batched
///   latents `denoise_core` builds;
/// - `cfg <= 1.0` → the single control image (B=1), matching the unbatched latents.
///
/// `cimg` is the already-preprocessed control image (`preprocess_control_image` → `[1, H, W, 3]`);
/// this is only the shape-preserving CFG duplication so it is a pure, synthetic-array-testable gate
/// shared by every control mode (`denoise_controlnet_latents`, `denoise_controlnet_ip_latents`, and
/// the curated path) — the per-mode branch that could silently regress the B=1/B=2 contract.
fn cfg_batch_control_image(cimg: &Array, cfg: f32, batching: CfgBatching) -> Result<Array> {
    use mlx_rs::ops::concatenate_axis;
    require_batched_cfg(batching)?;
    if cfg > 1.0 {
        Ok(concatenate_axis(&[cimg, cimg], 0)?)
    } else {
        Ok(cimg.clone())
    }
}

/// CFG-batch IP-Adapter image tokens to match the U-Net latents' batch dim (sc-9343, follow-up to
/// F-005). Mirrors [`cfg_batch_control_image`] but the uncond row gets **no** image conditioning:
///
/// - `cfg > 1.0` → `[image tokens, zeros]` (B=2) — the uncond half sees a zeroed token stream;
/// - `cfg <= 1.0` → the image tokens alone (B=1).
///
/// `ip_tokens` is `[1, N, 2048]` (from `IpImageEncoder::tokens`). Pure + synthetic-array-testable,
/// shared by every IP mode (`denoise_ip_latents`, `denoise_controlnet_ip_latents`, curated path).
fn cfg_batch_ip_tokens(ip_tokens: &Array, cfg: f32, batching: CfgBatching) -> Result<Array> {
    use mlx_rs::ops::{concatenate_axis, zeros};
    require_batched_cfg(batching)?;
    if cfg > 1.0 {
        let zero = zeros::<f32>(ip_tokens.shape())?.as_dtype(ip_tokens.dtype())?;
        Ok(concatenate_axis(&[ip_tokens, &zero], 0)?)
    } else {
        Ok(ip_tokens.clone())
    }
}

/// Render one preview sample (sc-5637) from the **in-progress training adapter** already installed
/// on `unet`: seeded prior → leading-Euler CFG denoise → VAE decode → [`Image`]. A stripped
/// [`KolorsHeavy::denoise_latents`] + [`KolorsHeavy::decode`] for the trainer (which holds the raw
/// components, not a `Kolors`). `context`/`pooled` are the pre-encoded **CFG batch** (`[2, …]` =
/// positive then empty-negative); `dtype` is the trainer compute dtype (the sampler scales the initial
/// noise in it). No progress/cancel plumbing — the caller drives the cadence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_sample(
    unet: &UNet2DConditionModel,
    vae: &Autoencoder,
    context: &Array,
    pooled: &Array,
    guidance: f32,
    seed: u64,
    (width, height): (u32, u32),
    steps: usize,
    dtype: Dtype,
) -> Result<Image> {
    let latents = mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
        random::seed(seed)?;
        let lh = (height as i32) / SPATIAL_SCALE;
        let lw = (width as i32) / SPATIAL_SCALE;
        let init_noise = random::normal::<f32>(&[1, lh, lw, 4], None, None, None)?;
        let sampler = KolorsEulerSampler::kolors(steps.max(1), dtype)?;
        // Match the time_ids batch to the conditioning batch the caller supplied (mirrors SDXL's
        // `render_sample`), so this stays correct if the preview ever runs a B=1 (CFG-off) batch.
        let time_ids = kolors_time_ids(pooled.shape()[0], height as i32, width as i32);
        let latents = sampler.scale_initial_noise(&init_noise)?;
        let d = Denoiser::new(unet, &sampler);
        let latents = denoise(
            &d,
            latents,
            context,
            pooled,
            &time_ids,
            guidance,
            &CancelFlag::default(),
            &mut |_| {},
        )?;
        mlx_gen::exec_policy::materialize(&latents)?;
        Ok(latents)
    })?;
    // Training preview — native VAE decode only (no PiD overlay in the trainer's render path).
    decode_image(vae, &latents, None)
}

impl KolorsText {
    /// Load the phase-A ChatGLM3 encoder + tokenizer from the `Kwai-Kolors/Kolors-diffusers` snapshot
    /// at `dtype`. `tokenizer/tokenizer.json` must already be materialized
    /// (`tools/build_kolors_tokenizer.py`). This is the component dropped first under `Sequential`.
    pub fn load(snapshot: &std::path::Path, dtype: Dtype) -> Result<Self> {
        Self::load_streamed(snapshot, dtype, false)
    }

    /// [`load`](Self::load) for a load that will [`arm_block_stream`](Self::arm_block_stream) when
    /// `streamed` is set.
    ///
    /// Materializes at load (sc-24245): left lazy, the first encode's command buffers wait on the
    /// safetensors reads — past the GPU watchdog on a cold page cache (see
    /// `mlx_gen_qwen_image::loader::load_transformer_with`). `streamed` leaves the
    /// `encoder.layers.*` bodies lazy: the block stream re-opens and materializes each block
    /// itself, so reading them here would defeat bounded residency.
    pub(crate) fn load_streamed(
        snapshot: &std::path::Path,
        dtype: Dtype,
        streamed: bool,
    ) -> Result<Self> {
        let te_dir = snapshot.join("text_encoder");
        let source = mlx_gen::WeightsSource::Dir(te_dir.clone());
        let plan = crate::weight_plan::chatglm_plan(
            mlx_gen_sdxl::weight_plan::planned_dtype_from_mlx(dtype),
        );
        let cancel = CancelFlag::new();
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let chatglm = mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
            &plan,
            "text_encoder",
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| Weights::from_dir(&te_dir),
            |_compiled, w| Ok(w),
            |_compiled, w| Ok(w),
            |_compiled, w| Ok(w),
            |_compiled, te_w| {
                let chatglm =
                    ChatGlmModel::from_weights(&te_w, ChatGlmConfig::chatglm3_6b(), None, dtype)?;
                if streamed {
                    let resident: Vec<(String, Array)> = te_w
                        .accessed_entries()
                        .into_iter()
                        .filter(|(key, _)| !key.starts_with("encoder.layers."))
                        .collect();
                    let mut named: Vec<(&str, &Array)> =
                        resident.iter().map(|(k, a)| (k.as_str(), a)).collect();
                    Weights::materialize_named(&mut named)?;
                } else {
                    te_w.materialize_accessed()?;
                }
                Ok(chatglm)
            },
            |_compiled, chatglm| Ok(chatglm),
            |chatglm, _receipt| Ok(chatglm),
        )?;
        let tokenizer = KolorsTokenizer::from_dir(snapshot.join("tokenizer"))?;
        Ok(Self { chatglm, tokenizer })
    }

    /// Load-time quantize the 6B ChatGLM3 encoder to `bits` (4 or 8) — the dominant footprint. The
    /// U-Net quantizes in the phase-B [`KolorsHeavy::quantize_unet`]; the VAE stays f32.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.chatglm.quantize(bits)
    }

    /// Encode one prompt → `(context [1, 256, 4096], pooled [1, 4096])`, threading the tokenizer's
    /// left-padded `position_ids` into the ChatGLM3 RoPE (as `KolorsPipeline.encode_prompt` does).
    pub fn encode(&self, prompt: &str) -> Result<(Array, Array)> {
        // Kolors tokenizes the raw prompt (no chat template).
        let t = self.tokenizer.encode(prompt)?;
        self.chatglm
            .encode_prompt(&t.input_ids, &t.attention_mask, Some(&t.position_ids))
    }

    /// Ladder rung 4, `TransformerComponent::TextEncoder` scope (SC-15521): the same encode with at
    /// most `window` consecutive GLM blocks materialized at once.
    ///
    /// Bit-identical to [`encode`](Self::encode) — the window re-materializes each block through the
    /// same constructor and replays the same tier, so only the residency differs.
    pub fn encode_windowed(
        &self,
        prompt: &str,
        window: usize,
        cancel: &CancelFlag,
    ) -> Result<(Array, Array)> {
        let t = self.tokenizer.encode(prompt)?;
        self.chatglm.encode_prompt_windowed(
            &t.input_ids,
            &t.attention_mask,
            Some(&t.position_ids),
            window,
            cancel,
        )
    }

    /// Arm ladder rung 4's text-encoder scope, recording where the 28 GLM blocks can be re-read
    /// from.
    ///
    /// `root` is the snapshot directory the resident tower was built from; the stream re-opens
    /// `root/text_encoder`, which is a **directory** because the `bf16` tier ships three shards plus
    /// an index and a single-file source could not resolve them.
    ///
    /// Must be called after [`quantize`](Self::quantize), so the recorded tier is the one the
    /// resident blocks actually carry.
    pub(crate) fn arm_block_stream(
        &mut self,
        root: &std::path::Path,
        quant_bits: Option<i32>,
    ) -> Result<()> {
        self.chatglm.arm_block_stream(
            &mlx_gen::WeightsSource::Dir(root.join("text_encoder")),
            quant_bits,
        );
        if !self.chatglm.can_stream_blocks() {
            return Err(Error::Msg(
                "kolors: arming the ChatGLM3 block stream left the tower unstreamable".into(),
            ));
        }
        Ok(())
    }
}

/// Shared untruncated curated schedule for initialization and VP capture.
pub(crate) fn curated_run_sigmas(
    ms: &DiscreteModelSampling,
    scheduler_name: Option<&str>,
    steps: usize,
    strength: Option<f32>,
) -> Vec<f32> {
    let scheduler = scheduler_name
        .and_then(Scheduler::from_name)
        .unwrap_or(Scheduler::Normal);
    let full = schedule_sigmas(scheduler, ms, steps);
    match strength {
        Some(strength) => {
            mlx_gen_sdxl::stages::curated_strength_tail(&full, steps, strength.clamp(0.0, 1.0))
        }
        None => full,
    }
}

/// Build the exact native sampler used by both render and its VP-capture planner.
pub(crate) fn native_sampler(
    steps: usize,
    strength: Option<f32>,
    dtype: Dtype,
) -> Result<KolorsEulerSampler> {
    match strength {
        Some(strength) => KolorsEulerSampler::kolors_img2img(steps, strength, dtype),
        None => KolorsEulerSampler::kolors(steps, dtype),
    }
}

impl KolorsHeavy {
    /// Load the phase-B SDXL-family U-Net + VAE from the `Kwai-Kolors/Kolors-diffusers` snapshot at
    /// `dtype`. The VAE always runs f32 (`sdxl-vae-fp16-fix`). Held after the ChatGLM3 encoder is
    /// dropped under `Sequential`.
    pub fn load(snapshot: &std::path::Path, dtype: Dtype) -> Result<Self> {
        Self::load_streamed(snapshot, dtype, false)
    }

    /// [`load`](Self::load) for a load that will [`arm_block_streams`](Self::arm_block_streams)
    /// when `streamed` is set: the U-Net materializes at load (sc-24245) except the streamed
    /// transformer-block bodies, which the block stream materializes per window.
    pub(crate) fn load_streamed(
        snapshot: &std::path::Path,
        dtype: Dtype,
        streamed: bool,
    ) -> Result<Self> {
        let unet =
            load_unet_with_config_streamed(snapshot, dtype, &UNetConfig::kolors(), streamed)?;
        let vae = load_vae(snapshot)?; // SDXL VAE (sdxl-vae-fp16-fix), f32
        Ok(Self { unet, vae, dtype })
    }

    /// Load-time quantize the SDXL-family U-Net to `bits` (4 or 8). The 6B ChatGLM3 encoder quantizes
    /// in the phase-A [`KolorsText::quantize`]; the VAE stays f32 (it overflows in low precision — the
    /// SDXL-family convention). Split so the registry can merge LoRA/LoKr into the dense base first,
    /// then quantize (the SDXL ordering — the f32 delta merges into the dense weights, then packed).
    pub fn quantize_unet(&mut self, bits: i32) -> Result<()> {
        self.unet.quantize(bits)
    }

    /// Merge LoRA / LoKr adapters into the dense U-Net weights at load (sc-4733) — the SDXL adapter
    /// merge ([`apply_sdxl_adapters_with`]) at **Complete** coverage. Must run **before**
    /// [`quantize_unet`](Self::quantize_unet) so the f32 delta lands in the dense base.
    pub fn apply_lora(&mut self, adapters: &[AdapterSpec]) -> Result<SdxlLoraReport> {
        if !adapters.is_empty() {
            let surface = crate::registry::route().structure.adapters;
            let _plan = mlx_gen::adapters::loader::enforce_adapter_install_policy(
                &surface,
                crate::MODEL_ID,
                adapters,
                false,
            )?;
        }
        apply_sdxl_adapters_with(&mut self.unet, adapters, LoraCoverage::Complete)
    }

    /// Install the IP-Adapter decoupled cross-attention K/V pairs into the U-Net's cross-attention
    /// layers (sc-3098). One-time setup; non-destructive to plain T2I.
    pub fn install_ip_adapter<P: Into<mlx_gen::adapters::AdaptableLinear>>(
        &mut self,
        pairs: Vec<(P, P)>,
    ) -> Result<()> {
        self.unet.install_ip_adapter(pairs)
    }

    /// Decode latents `[1, h, w, 4]` → an RGB [`Image`] (`vae.decode(latents / 0.13025)`). The
    /// lower-level struct API always uses the native VAE; the dispatchable `KolorsGenerator`
    /// (`registry.rs`) is where the optional PiD overlay (sc-7848) is threaded.
    pub fn decode(&self, latents: &Array) -> Result<Image> {
        decode_image(&self.vae, latents, None)
    }

    /// The loaded VAE (the registry VAE-encodes img2img inits + decodes around the per-mode denoise).
    ///
    /// `pub` since SC-15521: the ladder's rung-2 evidence has to drive `Autoencoder::decode_tiled`
    /// on **this bundle's** VAE rather than on a second instance, or the phase peak it reports
    /// carries two copies of the decoder.
    pub fn vae(&self) -> &Autoencoder {
        &self.vae
    }

    /// Arm ladder rung 4 (SC-15521) across every `Transformer2D` of the SDXL-family U-Net,
    /// recording where each sub-stack's blocks can be re-read from.
    ///
    /// Must be called **last** — after the LoRA merge, after `quantize_unet`, after
    /// `install_ip_adapter` — because each stream captures the installed IP-Adapter K/V projections
    /// and residual adapters off the finished resident blocks. Arming earlier would capture an empty
    /// state and silently render without the image prompt.
    ///
    /// `root` is the snapshot directory the resident stack was built from; the exact U-Net weight
    /// file is re-resolved through the loader's own fp16/f32-variant rule
    /// ([`mlx_gen_sdxl::resolve_unet_weight_file`]) rather than re-derived here, so a streamed block
    /// reads the same file the resident stack did.
    pub(crate) fn arm_block_streams(
        &mut self,
        root: &std::path::Path,
        quant_bits: Option<i32>,
    ) -> Result<()> {
        let file = mlx_gen_sdxl::resolve_unet_weight_file(root, self.dtype)?;
        self.unet
            .arm_block_streams(&mlx_gen::WeightsSource::File(file), self.dtype, quant_bits);
        // All-or-nothing, checked rather than assumed. A partially armed U-Net would window some
        // sub-stacks and leave others resident — neither the measured configuration nor a
        // describable one — and the failure would surface eleven layers deep in a denoise step
        // rather than at load. `arm_block_streams` is infallible by construction today; this is the
        // assertion that keeps it that way if the sub-stack walk ever gains a fallible arm.
        if !self.can_stream_blocks() {
            return Err(Error::Msg(
                "kolors: arming ladder rung 4 left at least one Transformer2D without a re-openable \
                 block stream — a partially armed U-Net is not a describable configuration"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Whether rung 4 can execute on this bundle's U-Net — every `Transformer2D` has a re-openable
    /// stream. All-or-nothing: a partially armed U-Net is neither the measured configuration nor a
    /// describable one.
    pub(crate) fn can_stream_blocks(&self) -> bool {
        self.unet.can_stream_blocks()
    }

    /// Compute dtype (used by the PiD `from_ldm` early-stop, sc-8049, to build the throwaway sampler).
    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Backward-compatible plain-T2I denoise with an inert preview sink.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents(
        &self,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_latents_with_preview(
            init_noise,
            pos,
            neg,
            num_steps,
            cfg,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
            &PreviewSink::default(),
            // The inert-preview wrappers are the pre-ladder struct API (the parity gates call
            // them); SC-15521 keeps them byte-identical by passing the unbounded plan
            // and this family's own batched-CFG convention (sc-18317).
            SdxlForwardPlan::UNBOUNDED,
            CfgBatching::Batched,
        )
    }

    /// Backward-compatible img2img denoise with an inert preview sink.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_img2img_latents(
        &self,
        init_latents: &Array,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_img2img_latents_with_preview(
            init_latents,
            noise,
            pos,
            neg,
            num_steps,
            strength,
            cfg,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
            &PreviewSink::default(),
            // The inert-preview wrappers are the pre-ladder struct API (the parity gates call
            // them); SC-15521 keeps them byte-identical by passing the unbounded plan
            // and this family's own batched-CFG convention (sc-18317).
            SdxlForwardPlan::UNBOUNDED,
            CfgBatching::Batched,
        )
    }

    /// Backward-compatible curated denoise with an inert preview sink.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_curated_latents(
        &self,
        sampler_name: Option<&str>,
        scheduler_name: Option<&str>,
        init_latents: Option<&Array>,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        seed: u64,
        height: i32,
        width: i32,
        control: Option<(&ControlNet, &Image, f32)>,
        ip_tokens: Option<(&Array, f32)>,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_curated_latents_with_preview(
            sampler_name,
            scheduler_name,
            init_latents,
            noise,
            pos,
            neg,
            num_steps,
            strength,
            cfg,
            seed,
            height,
            width,
            control,
            ip_tokens,
            run_steps,
            cancel,
            on_progress,
            &PreviewSink::default(),
            // The inert-preview wrappers are the pre-ladder struct API (the parity gates call
            // them); SC-15521 keeps them byte-identical by passing the unbounded plan
            // and this family's own batched-CFG convention (sc-18317).
            SdxlForwardPlan::UNBOUNDED,
            CfgBatching::Batched,
        )
    }

    /// Backward-compatible ControlNet denoise with an inert preview sink.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_controlnet_latents(
        &self,
        controlnet: &ControlNet,
        init_noise: &Array,
        control_image: &Image,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        control_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_controlnet_latents_with_preview(
            controlnet,
            init_noise,
            control_image,
            pos,
            neg,
            num_steps,
            cfg,
            control_scale,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
            &PreviewSink::default(),
            // The inert-preview wrappers are the pre-ladder struct API (the parity gates call
            // them); SC-15521 keeps them byte-identical by passing the unbounded plan
            // and this family's own batched-CFG convention (sc-18317).
            SdxlForwardPlan::UNBOUNDED,
            CfgBatching::Batched,
        )
    }

    /// Backward-compatible IP-Adapter denoise with an inert preview sink.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_ip_latents(
        &self,
        ip_tokens: &Array,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        ip_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_ip_latents_with_preview(
            ip_tokens,
            init_noise,
            pos,
            neg,
            num_steps,
            cfg,
            ip_scale,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
            &PreviewSink::default(),
            // The inert-preview wrappers are the pre-ladder struct API (the parity gates call
            // them); SC-15521 keeps them byte-identical by passing the unbounded plan
            // and this family's own batched-CFG convention (sc-18317).
            SdxlForwardPlan::UNBOUNDED,
            CfgBatching::Batched,
        )
    }

    /// Backward-compatible combined ControlNet + IP-Adapter denoise with an inert preview sink.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_controlnet_ip_latents(
        &self,
        controlnet: &ControlNet,
        ip_tokens: &Array,
        init_latents: &Array,
        noise: &Array,
        control_image: &Image,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        control_scale: f32,
        ip_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_controlnet_ip_latents_with_preview(
            controlnet,
            ip_tokens,
            init_latents,
            noise,
            control_image,
            pos,
            neg,
            num_steps,
            strength,
            cfg,
            control_scale,
            ip_scale,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
            &PreviewSink::default(),
            // The inert-preview wrappers are the pre-ladder struct API (the parity gates call
            // them); SC-15521 keeps them byte-identical by passing the unbounded plan
            // and this family's own batched-CFG convention (sc-18317).
            SdxlForwardPlan::UNBOUNDED,
            CfgBatching::Batched,
        )
    }

    /// Run the CFG denoise loop from a (raw, unit-normal) initial-noise tensor `init_noise`
    /// `[1, h, w, 4]`. The single denoise assembly for plain T2I: the parity gate feeds diffusers'
    /// exact noise with a no-op `cancel`/`on_progress`, and the registry's production count loop
    /// drives it with the real request `CancelFlag` + progress sink — so the two surfaces can't drift
    /// (F-146). `pos`/`neg` are the `(context, pooled)` from [`KolorsText::encode`]. Returns the
    /// final latents `[1, h, w, 4]`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents_with_preview(
        &self,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        // The request's resolved CFG batching mode (sc-18317). The plain non-preview
        // wrappers pass `CfgBatching::Batched`, this family's own pre-story convention, so
        // they stay byte-identical.
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        // PiD from_ldm early-stop (sc-8049): `run_steps = Some(keep-1)` truncates the schedule so the
        // solver stops at the VP-capture σ; `None` runs the full schedule byte-identically.
        let sampler = KolorsEulerSampler::kolors(num_steps, self.dtype)?;
        let sampler = match run_steps {
            Some(rs) => sampler.truncate_to(rs),
            None => sampler,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        let latents = sampler.scale_initial_noise(init_noise)?;

        let d = Denoiser::with_plan(&self.unet, &sampler, plan);
        denoise_registered(
            &d,
            latents,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            cancel,
            on_progress,
            preview,
        )
    }

    /// Run the img2img CFG denoise loop from pre-encoded init latents + a supplied noise tensor —
    /// split out (like [`denoise_latents`](Self::denoise_latents)) so the parity gate can feed
    /// diffusers' exact VAE-encoded init + noise. `init_latents` is the scaled VAE mean
    /// `[1, h, w, 4]`; the sampler is the strength-sliced schedule, the init is seeded via
    /// [`KolorsEulerSampler::add_noise`] (raw `x₀ + noise·σ_start`, no `scale_initial_noise`), and the
    /// loop runs the remaining `int(num_steps·strength)` steps. Returns the final latents.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_img2img_latents_with_preview(
        &self,
        init_latents: &Array,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        // The request's resolved CFG batching mode (sc-18317). The plain non-preview
        // wrappers pass `CfgBatching::Batched`, this family's own pre-story convention, so
        // they stay byte-identical.
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        // PiD from_ldm early-stop (sc-8049): truncate the (already strength-sliced) schedule to `keep-1`
        // steps when `run_steps = Some`; `None` runs the full sliced schedule byte-identically. The
        // init seed uses `start_sigma` (schedule slice start), unaffected by the trailing truncation.
        let sampler = KolorsEulerSampler::kolors_img2img(num_steps, strength, self.dtype)?;
        let sampler = match run_steps {
            Some(rs) => sampler.truncate_to(rs),
            None => sampler,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        // Seed the init: raw `x₀ + noise·σ_start` (diffusers EulerDiscrete add_noise at begin_index).
        let latents = sampler.add_noise(init_latents, noise)?;

        let d = Denoiser::with_plan(&self.unet, &sampler, plan);
        denoise_registered(
            &d,
            latents,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            cancel,
            on_progress,
            preview,
        )
    }

    /// Curated unified-sampler denoise (epic 7114, sc-7121) — the **additive** k-diffusion alternative
    /// to the native leading-Euler default, for txt2img + img2img. Drives any curated solver over a
    /// `DiscreteModelSampling` (the Kolors ε/DDPM schedule: `scaled_linear` betas over
    /// `NUM_TRAIN_TIMESTEPS=1100`) and an [`mlx_gen::Scheduler`]-built σ schedule, through the shared
    /// `mlx_gen_sdxl::denoise_curated`. The native `euler_discrete` default is left untouched (N1).
    ///
    /// `init_latents` is `Some` for img2img (the scaled VAE mean), `None` for txt2img. The latents live
    /// in raw k-diffusion σ-space: txt2img seeds `ε·σ_max`; img2img runs the strength-tail of the
    /// schedule, seeded `x₀ + ε·σ_start`.
    ///
    /// `control` / `ip_tokens` thread the conditioned sub-providers (sc-7297, epic 7114) through the
    /// SAME curated solver — the engine `denoise_curated` already supports ControlNet residuals + the
    /// IP-Adapter decoupled-attn tokens (it is the InstantID dual-conditioning path). `control` is
    /// `(controlnet, control_image, control_scale)`: the pose ControlNet, raw-preprocessed +
    /// CFG-batched here and run with its own `embed_cond`. `ip_tokens` is `([1,N,2048] image tokens,
    /// ip_scale)`, CFG-batched with a zeros uncond row. The Kolors ControlNet cross-attends to the
    /// **text** conditioning (`control_encoder = None` ⇒ `cn_enc = conditioning` in `denoise_curated`),
    /// matching the bespoke `denoise_controlnet*_latents`. Both `None` ⇒ plain txt2img / img2img.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_curated_latents_with_preview(
        &self,
        sampler_name: Option<&str>,
        scheduler_name: Option<&str>,
        init_latents: Option<&Array>,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        seed: u64,
        height: i32,
        width: i32,
        control: Option<(&ControlNet, &Image, f32)>,
        ip_tokens: Option<(&Array, f32)>,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        // The request's resolved CFG batching mode (sc-18317). The plain non-preview
        // wrappers pass `CfgBatching::Batched`, this family's own pre-story convention, so
        // they stay byte-identical.
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        use mlx_rs::ops::{add, multiply};
        // Kolors DDPM schedule: `scaled_linear` betas (β₀=0.00085, β₁=0.014) over 1100 train timesteps
        // — the same `EulerDiscreteScheduler` config the native sampler interpolates, here as the
        // discrete `ModelSampling` the curated solvers integrate over (ε-prediction, σ_data = 1).
        let sched = AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let run_sigmas = curated_run_sigmas(
            &ms,
            scheduler_name,
            num_steps,
            init_latents.map(|_| strength),
        );
        let noise = noise.as_dtype(Dtype::Float32)?;
        let init = if let Some(x0) = init_latents {
            mlx_gen::image_execution::scalar("kolors.strength", strength.clamp(0.0, 1.0));
            add(
                &x0.as_dtype(Dtype::Float32)?,
                &multiply(&noise, scalar(run_sigmas[0]))?,
            )?
        } else {
            multiply(&noise, scalar(run_sigmas[0]))?
        };
        // PiD from_ldm early-stop (sc-8049): truncate the curated k-diffusion schedule to the VP-capture
        // `keep = run_steps + 1` nodes so the solver stops at the achieved degrade σ; `None` runs the full
        // schedule byte-identically. (The curated `run_sigmas` — not a `KolorsEulerSampler` — is what this
        // path integrates over, so it is truncated in place, mirroring the SDXL curated anchor's
        // `run_sigmas[..keep]`.) `truncate` clamps, so a `keep` past the end is a no-op.
        let run_sigmas = match run_steps {
            Some(rs) => {
                let mut s = run_sigmas;
                s.truncate(rs + 1);
                s
            }
            None => run_sigmas,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;

        // ControlNet branch: preprocess + CFG-batch the control image, then embed it once (the
        // conditioning embedding is step-invariant, F-069) — exactly as `denoise_controlnet_latents`.
        let controls: Vec<ControlContext> = match control {
            Some((controlnet, control_image, scale)) => {
                let cimg = preprocess_control_image(control_image, width as u32, height as u32)?;
                let cimg = cfg_batch_control_image(&cimg, cfg, cfg_batching)?;
                vec![ControlContext {
                    cond_embed: controlnet.embed_cond(&cimg)?,
                    controlnet,
                    scale,
                }]
            }
            None => Vec::new(),
        };

        // IP-Adapter image tokens, batched to match the latents: CFG-batch with a zeros uncond row
        // (the uncond gets no image conditioning) when guidance is on; the image tokens alone when off
        // — exactly as `denoise_ip_latents`.
        let ip_batched = match ip_tokens {
            Some((tokens, scale)) => Some((cfg_batch_ip_tokens(tokens, cfg, cfg_batching)?, scale)),
            None => None,
        };

        denoise_curated_registered(
            &self.unet,
            sampler_name,
            &ms,
            &run_sigmas,
            init,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            seed,
            cancel,
            on_progress,
            preview,
            &controls,
            ip_batched.as_ref().map(|(tokens, scale)| (tokens, *scale)),
            // `control_encoder = None` ⇒ the Kolors ControlNet cross-attends to the text
            // `conditioning` (its own `encoder_hid_proj`), matching the bespoke combined-pose path.
            None,
            // Ladder rungs 3 and 4 (SC-15521). The curated route is a production denoise route, so a
            // bounded rung that reached only the native leading-Euler loop would be
            // declared-but-unreachable on it.
            plan,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_curated_latents_planned(
        &self,
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
        sampler_name: Option<&str>,
        scheduler_name: Option<&str>,
        init_latents: Option<&Array>,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        seed: u64,
        height: i32,
        width: i32,
        control: Option<(&ControlNet, &Image, f32)>,
        ip_tokens: Option<(&Array, f32)>,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        let Some(run) = run else {
            return self.denoise_curated_latents_with_preview(
                sampler_name,
                scheduler_name,
                init_latents,
                noise,
                pos,
                neg,
                num_steps,
                strength,
                cfg,
                seed,
                height,
                width,
                control,
                ip_tokens,
                run_steps,
                cancel,
                on_progress,
                preview,
                plan,
                cfg_batching,
            );
        };
        use mlx_rs::ops::{add, multiply};
        let sched = AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let noise = noise.as_dtype(Dtype::Float32)?;
        let run_sigmas = run.plan().denoise_sigmas();
        let spans = run.plan().denoise_spans();
        let init_sigma = run.effective_chained_start_sigma(&ms, run_sigmas)?;
        let init = if let Some(x0) = init_latents {
            let strength = strength.clamp(0.0, 1.0);
            mlx_gen::image_execution::scalar("kolors.strength", strength);
            add(
                &x0.as_dtype(Dtype::Float32)?,
                &multiply(&noise, scalar(init_sigma))?,
            )?
        } else {
            multiply(&noise, scalar(init_sigma))?
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        let controls: Vec<ControlContext> = match control {
            Some((controlnet, control_image, scale)) => {
                let cimg = preprocess_control_image(control_image, width as u32, height as u32)?;
                let cimg = cfg_batch_control_image(&cimg, cfg, cfg_batching)?;
                vec![ControlContext {
                    cond_embed: controlnet.embed_cond(&cimg)?,
                    controlnet,
                    scale,
                }]
            }
            None => Vec::new(),
        };
        let ip_batched = match ip_tokens {
            Some((tokens, scale)) => Some((cfg_batch_ip_tokens(tokens, cfg, cfg_batching)?, scale)),
            None => None,
        };
        denoise_curated_planned_registered(
            &self.unet,
            sampler_name,
            &ms,
            run_sigmas,
            &spans,
            Some(run),
            init,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            seed,
            cancel,
            on_progress,
            preview,
            &controls,
            ip_batched.as_ref().map(|(tokens, scale)| (tokens, *scale)),
            None,
            plan,
        )
    }

    /// Run the CFG denoise loop with a Kolors **ControlNet** branch injecting residuals each step
    /// (sc-3097) — split out (like [`denoise_latents`](Self::denoise_latents)) so the parity gate can
    /// feed diffusers' exact noise. The `controlnet` is loaded via `mlx_gen_sdxl::load_controlnet`
    /// (the Kolors ControlNet is a standard SDXL `ControlNetModel` whose only deltas — its own
    /// `encoder_hid_proj` 4096→2048 + the 5632 add-embedding — are auto-detected/shape-driven). It is
    /// conditioned with the **same ChatGLM3 context** as the U-Net (the branch projects it with its
    /// own `encoder_hid_proj`). `control_scale = 0` ⇒ the residuals vanish ⇒ identical to plain T2I.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_controlnet_latents_with_preview(
        &self,
        controlnet: &ControlNet,
        init_noise: &Array,
        control_image: &Image,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        control_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        // The request's resolved CFG batching mode (sc-18317). The plain non-preview
        // wrappers pass `CfgBatching::Batched`, this family's own pre-story convention, so
        // they stay byte-identical.
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        // PiD from_ldm early-stop (sc-8049): truncate to `keep-1` steps when `run_steps = Some`; `None`
        // runs the full schedule byte-identically.
        let sampler = KolorsEulerSampler::kolors(num_steps, self.dtype)?;
        let sampler = match run_steps {
            Some(rs) => sampler.truncate_to(rs),
            None => sampler,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        let latents = sampler.scale_initial_noise(init_noise)?;

        // The ControlNet sees the same CFG-batched input as the U-Net (cfg>1 ⇒ [cond, uncond]).
        let cimg = preprocess_control_image(control_image, width as u32, height as u32)?;
        let cimg = cfg_batch_control_image(&cimg, cfg, cfg_batching)?;
        let cc = ControlContext {
            // The conditioning embedding is step-invariant, computed once per denoise here (F-069).
            // Under the registry's count loop this runs once per image rather than once per run; the
            // cost is a single embed forward ≪ the count × N-step denoise, so it stays negligible
            // while keeping this the single denoise assembly shared with production (F-146).
            cond_embed: controlnet.embed_cond(&cimg)?,
            controlnet,
            scale: control_scale,
        };

        let d = Denoiser::with_plan(&self.unet, &sampler, plan);
        denoise_control_registered(
            &d,
            latents,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            cancel,
            on_progress,
            preview,
            &cc,
        )
    }

    /// Run the CFG denoise loop with IP-Adapter image tokens injected into every cross-attention at
    /// `ip_scale` (sc-3098) — split out (like [`denoise_latents`](Self::denoise_latents)) for the
    /// parity gate. `ip_tokens` is `[1, N, 2048]` (from [`IpImageEncoder::tokens`]); it is CFG-batched
    /// here with a zeros uncond row. The IP-Adapter pairs must already be installed
    /// ([`install_ip_adapter`](Self::install_ip_adapter)). `ip_scale = 0` ⇒ identical to plain T2I.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_ip_latents_with_preview(
        &self,
        ip_tokens: &Array,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        ip_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        // The request's resolved CFG batching mode (sc-18317). The plain non-preview
        // wrappers pass `CfgBatching::Batched`, this family's own pre-story convention, so
        // they stay byte-identical.
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        // PiD from_ldm early-stop (sc-8049): truncate to `keep-1` steps when `run_steps = Some`; `None`
        // runs the full schedule byte-identically.
        let sampler = KolorsEulerSampler::kolors(num_steps, self.dtype)?;
        let sampler = match run_steps {
            Some(rs) => sampler.truncate_to(rs),
            None => sampler,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        let latents = sampler.scale_initial_noise(init_noise)?;

        // IP-Adapter image tokens, batched to match the U-Net latents: [image tokens, zeros] under CFG
        // (the uncond row gets no image conditioning); the image tokens alone when guidance is off.
        let tokens = cfg_batch_ip_tokens(ip_tokens, cfg, cfg_batching)?;

        let d = Denoiser::with_plan(&self.unet, &sampler, plan);
        denoise_ip_registered(
            &d,
            latents,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            cancel,
            on_progress,
            preview,
            &tokens,
            ip_scale,
        )
    }

    /// Run the CFG denoise loop combining the Kolors **ControlNet** pose branch AND the
    /// **IP-Adapter** image tokens on an **img2img** init (sc-5012) — the SceneWorks strict-pose tier
    /// (Character Studio pose-locked character variations). One pose ControlNet (the rasterized
    /// skeleton) locks the pose, the IP-Adapter reference drives identity, and the **same** reference
    /// seeds the img2img init. Mirrors the vendored `StableDiffusionXLControlNetImg2ImgPipeline` with
    /// `ip_adapter_image` (the torch `KolorsDiffusersAdapter._run_pose`).
    ///
    /// Reuses the SDXL [`mlx_gen_sdxl::denoise_ip_control_with_preview`] primitive (built for
    /// InstantID, sc-3113/3114) — it runs the ControlNet branch and injects the IP tokens in the same
    /// step. The crucial Kolors-specific wiring: the ControlNet cross-attends to the **text**
    /// `conditioning` (`control_encoder = conditioning`), NOT the IP tokens — the Kolors ControlNet
    /// projects the ChatGLM3 context with its own `encoder_hid_proj`, unlike InstantID's IdentityNet
    /// which cross-attends to face tokens.
    ///
    /// `control_scale` (torch `controlnet_conditioning_scale` ≈ 0.7) and `ip_scale` (torch
    /// `ip_adapter_scale` ≈ 0.6) are independent; `strength` is the img2img init strength (torch
    /// default 1.0 — at full strength the init only seeds latent dimensions, identity comes from the
    /// IP-Adapter). `control_scale = 0` + `ip_scale = 0` ⇒ identical to plain img2img. `init_latents`
    /// is the VAE mean of the reference (`[1, h, w, 4]`); `ip_tokens` is `[1, N, 2048]`. The ControlNet
    /// must be loaded and the IP-Adapter pairs installed.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_controlnet_ip_latents_with_preview(
        &self,
        controlnet: &ControlNet,
        ip_tokens: &Array,
        init_latents: &Array,
        noise: &Array,
        control_image: &Image,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        control_scale: f32,
        ip_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        // The request's resolved CFG batching mode (sc-18317). The plain non-preview
        // wrappers pass `CfgBatching::Batched`, this family's own pre-story convention, so
        // they stay byte-identical.
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        // PiD from_ldm early-stop (sc-8049): truncate the (strength-sliced) schedule to `keep-1` steps
        // when `run_steps = Some`; `None` runs the full sliced schedule byte-identically.
        let sampler = KolorsEulerSampler::kolors_img2img(num_steps, strength, self.dtype)?;
        let sampler = match run_steps {
            Some(rs) => sampler.truncate_to(rs),
            None => sampler,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        // Seed the img2img init (raw `x₀ + noise·σ_start`), as in `denoise_img2img_latents`.
        let latents = sampler.add_noise(init_latents, noise)?;

        // The ControlNet sees the same CFG-batched control image as the U-Net (cfg>1 ⇒ [cond, uncond]).
        let cimg = preprocess_control_image(control_image, width as u32, height as u32)?;
        let cimg = cfg_batch_control_image(&cimg, cfg, cfg_batching)?;
        let cc = ControlContext {
            cond_embed: controlnet.embed_cond(&cimg)?,
            controlnet,
            scale: control_scale,
        };

        // Batch the IP tokens to match the latents: a zeros uncond row (the uncond gets no image
        // conditioning) under CFG; the image tokens alone when guidance is off — as in
        // `denoise_ip_latents`.
        let tokens = cfg_batch_ip_tokens(ip_tokens, cfg, cfg_batching)?;

        let d = Denoiser::with_plan(&self.unet, &sampler, plan);
        // `control_encoder = conditioning`: the Kolors ControlNet cross-attends to the ChatGLM3 text
        // context (its own `encoder_hid_proj`), NOT the IP tokens. `cn_enc = control_encoder
        // .unwrap_or(conditioning)` in `denoise_core`, so passing the text conditioning here is the
        // Kolors-correct override (the InstantID default would feed face tokens).
        denoise_ip_control_registered(
            &d,
            latents,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            cancel,
            on_progress,
            preview,
            &cc,
            &conditioning,
            &tokens,
            ip_scale,
        )
    }

    /// Planned native leading-Euler denoise that drives every compiled `RenderPlan::denoise_spans()`
    /// slice through [`denoise_core_planned`] so inert splits enter and finish every compiled phase
    /// (`SW-6966` / `SW-6971`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn denoise_native_planned(
        &self,
        init_latents: Option<&Array>,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: Option<f32>,
        cfg: f32,
        control: Option<(&ControlNet, &Image, f32)>,
        ip_tokens: Option<(&Array, f32)>,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: SdxlForwardPlan<'_>,
        cfg_batching: CfgBatching,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        let sampler = native_sampler(num_steps, init_latents.and(strength), self.dtype)?;
        let sampler = match run_steps {
            Some(rs) => sampler.truncate_to(rs),
            None => sampler,
        };
        let (conditioning, pooled, time_ids) =
            cfg_conditioning(pos, neg, cfg, height, width, cfg_batching)?;
        let latents = match (init_latents, strength) {
            (Some(init), Some(_)) => sampler.add_noise(init, init_noise)?,
            _ => sampler.scale_initial_noise(init_noise)?,
        };
        let controls: Vec<ControlContext> = match control {
            Some((controlnet, control_image, control_scale)) => {
                let cimg = preprocess_control_image(control_image, width as u32, height as u32)?;
                let cimg = cfg_batch_control_image(&cimg, cfg, cfg_batching)?;
                vec![ControlContext {
                    cond_embed: controlnet.embed_cond(&cimg)?,
                    controlnet,
                    scale: control_scale,
                }]
            }
            None => Vec::new(),
        };
        let ip_batched = match ip_tokens {
            Some((tokens, scale)) => Some((cfg_batch_ip_tokens(tokens, cfg, cfg_batching)?, scale)),
            None => None,
        };
        let control_encoder = if !controls.is_empty() && ip_batched.is_some() {
            Some(&conditioning)
        } else {
            None
        };
        let d = Denoiser::with_plan(&self.unet, &sampler, plan);
        denoise_core_planned(
            &d,
            run,
            latents,
            &conditioning,
            &pooled,
            &time_ids,
            cfg,
            cancel,
            on_progress,
            preview,
            None,
            &controls,
            ip_batched.as_ref().map(|(tokens, scale)| (tokens, *scale)),
            control_encoder,
        )
    }
}

impl Kolors {
    /// Load every Kolors component from the `Kwai-Kolors/Kolors-diffusers` snapshot at `dtype`.
    /// Composes the two per-phase loaders the sequential-residency seam uses ([`KolorsText::load`] +
    /// [`KolorsHeavy::load`], sc-10840), so the resident struct API and the staged generator build
    /// byte-identical components. `tokenizer/tokenizer.json` must already be materialized.
    pub fn load(snapshot: &std::path::Path, dtype: Dtype) -> Result<Self> {
        Ok(Self {
            text: KolorsText::load(snapshot, dtype)?,
            heavy: KolorsHeavy::load(snapshot, dtype)?,
        })
    }

    /// Load every Kolors component, then **load-time quantize** the memory drivers to `bits` (4 or 8)
    /// — the mlx-gen-sdxl sc-2641 path. Quantizes the 6B ChatGLM3 encoder (the dominant footprint)
    /// **and** the SDXL-family U-Net; the VAE stays f32. `bits` ∈ {4, 8}.
    pub fn load_quantized(snapshot: &std::path::Path, dtype: Dtype, bits: i32) -> Result<Self> {
        let mut m = Self::load(snapshot, dtype)?;
        m.quantize(bits)?;
        Ok(m)
    }

    /// Load-time quantize the memory drivers to `bits` (4 or 8) — the 6B ChatGLM3 encoder (phase A)
    /// **and** the SDXL-family U-Net (phase B); the VAE stays f32. Split out of
    /// [`load_quantized`](Self::load_quantized) so the registry can **merge LoRA/LoKr into the dense
    /// base first, then quantize** (the SDXL ordering). Idempotent per component.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.text.quantize(bits)?;
        self.heavy.quantize_unet(bits)?;
        Ok(())
    }

    /// Merge LoRA / LoKr adapters into the dense U-Net weights at load (sc-4733). Delegates to
    /// [`KolorsHeavy::apply_lora`]. Must run **before** [`quantize`](Self::quantize).
    pub fn apply_lora(&mut self, adapters: &[AdapterSpec]) -> Result<SdxlLoraReport> {
        self.heavy.apply_lora(adapters)
    }

    /// Encode one prompt → `(context [1, 256, 4096], pooled [1, 4096])`. Delegates to
    /// [`KolorsText::encode`].
    pub fn encode(&self, prompt: &str) -> Result<(Array, Array)> {
        self.text.encode(prompt)
    }

    /// Decode latents `[1, h, w, 4]` → an RGB [`Image`]. Delegates to [`KolorsHeavy::decode`].
    pub fn decode(&self, latents: &Array) -> Result<Image> {
        self.heavy.decode(latents)
    }

    /// Crate-internal VAE accessor for the registry [`Generator`](crate::registry) wrapper.
    pub(crate) fn vae(&self) -> &Autoencoder {
        self.heavy.vae()
    }

    /// Install the IP-Adapter decoupled cross-attention K/V pairs (sc-3098). Delegates to
    /// [`KolorsHeavy::install_ip_adapter`].
    pub fn install_ip_adapter<P: Into<mlx_gen::adapters::AdaptableLinear>>(
        &mut self,
        pairs: Vec<(P, P)>,
    ) -> Result<()> {
        self.heavy.install_ip_adapter(pairs)
    }

    /// Plain-T2I CFG denoise. Delegates to [`KolorsHeavy::denoise_latents`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents(
        &self,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.heavy.denoise_latents(
            init_noise,
            pos,
            neg,
            num_steps,
            cfg,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
        )
    }

    /// img2img CFG denoise. Delegates to [`KolorsHeavy::denoise_img2img_latents`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_img2img_latents(
        &self,
        init_latents: &Array,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.heavy.denoise_img2img_latents(
            init_latents,
            noise,
            pos,
            neg,
            num_steps,
            strength,
            cfg,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
        )
    }

    /// Curated unified-sampler denoise. Delegates to [`KolorsHeavy::denoise_curated_latents`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_curated_latents(
        &self,
        sampler_name: Option<&str>,
        scheduler_name: Option<&str>,
        init_latents: Option<&Array>,
        noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        seed: u64,
        height: i32,
        width: i32,
        control: Option<(&ControlNet, &Image, f32)>,
        ip_tokens: Option<(&Array, f32)>,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.heavy.denoise_curated_latents(
            sampler_name,
            scheduler_name,
            init_latents,
            noise,
            pos,
            neg,
            num_steps,
            strength,
            cfg,
            seed,
            height,
            width,
            control,
            ip_tokens,
            run_steps,
            cancel,
            on_progress,
        )
    }

    /// ControlNet CFG denoise. Delegates to [`KolorsHeavy::denoise_controlnet_latents`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_controlnet_latents(
        &self,
        controlnet: &ControlNet,
        init_noise: &Array,
        control_image: &Image,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        control_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.heavy.denoise_controlnet_latents(
            controlnet,
            init_noise,
            control_image,
            pos,
            neg,
            num_steps,
            cfg,
            control_scale,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
        )
    }

    /// IP-Adapter CFG denoise. Delegates to [`KolorsHeavy::denoise_ip_latents`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_ip_latents(
        &self,
        ip_tokens: &Array,
        init_noise: &Array,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        cfg: f32,
        ip_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.heavy.denoise_ip_latents(
            ip_tokens,
            init_noise,
            pos,
            neg,
            num_steps,
            cfg,
            ip_scale,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
        )
    }

    /// Combined ControlNet-pose + IP-Adapter img2img CFG denoise. Delegates to
    /// [`KolorsHeavy::denoise_controlnet_ip_latents`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_controlnet_ip_latents(
        &self,
        controlnet: &ControlNet,
        ip_tokens: &Array,
        init_latents: &Array,
        noise: &Array,
        control_image: &Image,
        pos: &(Array, Array),
        neg: Option<&(Array, Array)>,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        control_scale: f32,
        ip_scale: f32,
        height: i32,
        width: i32,
        run_steps: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.heavy.denoise_controlnet_ip_latents(
            controlnet,
            ip_tokens,
            init_latents,
            noise,
            control_image,
            pos,
            neg,
            num_steps,
            strength,
            cfg,
            control_scale,
            ip_scale,
            height,
            width,
            run_steps,
            cancel,
            on_progress,
        )
    }

    /// Full T2I: seed the RNG, draw the initial noise, encode the prompt + negative prompt, denoise,
    /// and VAE-decode. `height`/`width` are pixels (multiples of 32). `cfg` ≤ 1 disables guidance.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt: &str,
        negative: &str,
        num_steps: usize,
        cfg: f32,
        seed: u64,
        height: i32,
        width: i32,
    ) -> Result<Image> {
        validate_dims(height, width)?;
        let latents = mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
            random::seed(seed)?;
            let (lh, lw) = (height / SPATIAL_SCALE, width / SPATIAL_SCALE);
            let init_noise = random::normal::<f32>(&[1, lh, lw, 4], None, None, None)?;
            let pos = self.encode(prompt)?;
            // Skip the ChatGLM3-6B negative encode entirely when guidance is off (F-005) — the uncond row
            // is never used, so encoding it would be a large wasted forward.
            let neg = if cfg > 1.0 {
                Some(self.encode(negative)?)
            } else {
                None
            };
            let latents = self.denoise_latents(
                &init_noise,
                &pos,
                neg.as_ref(),
                num_steps,
                cfg,
                height,
                width,
                None,
                &CancelFlag::new(),
                &mut |_p| {},
            )?;
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(latents)
        })?;
        self.decode(&latents)
    }

    /// Full img2img: VAE-encode `image` (resized to `height`×`width`) → seed at the strength-derived
    /// start → encode the prompts → denoise the remaining steps → VAE-decode. Mirrors diffusers
    /// `KolorsImg2ImgPipeline` (using the VAE encoder **mean** as the init, consistent with the rest
    /// of mlx-gen-sdxl's img2img — the production fork convention; the diffusers default samples the
    /// latent dist, which is not reproducible cross-backend). `cfg` ≤ 1 disables guidance.
    #[allow(clippy::too_many_arguments)]
    pub fn img2img(
        &self,
        image: &Image,
        prompt: &str,
        negative: &str,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        seed: u64,
        height: i32,
        width: i32,
    ) -> Result<Image> {
        validate_dims(height, width)?;
        // VAE-encode the init (no RNG: mean, not a sample) so the first global-RNG draw is the
        // add_noise noise — matching the reference's `prepare_latents` order.
        let init_latents = encode_init_latents(self.vae(), image, width as u32, height as u32)?;
        let latents = mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
            random::seed(seed)?;
            let (lh, lw) = (height / SPATIAL_SCALE, width / SPATIAL_SCALE);
            let noise = random::normal::<f32>(&[1, lh, lw, 4], None, None, None)?;
            let pos = self.encode(prompt)?;
            let neg = if cfg > 1.0 {
                Some(self.encode(negative)?)
            } else {
                None
            };
            let latents = self.denoise_img2img_latents(
                &init_latents,
                &noise,
                &pos,
                neg.as_ref(),
                num_steps,
                strength,
                cfg,
                height,
                width,
                None,
                &CancelFlag::new(),
                &mut |_p| {},
            )?;
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(latents)
        })?;
        self.decode(&latents)
    }

    /// Full ControlNet T2I: seed the noise, encode the prompts, denoise with the `controlnet` branch
    /// injecting `control_image`-conditioned residuals (`control_scale`), and VAE-decode. The
    /// `control_image` is preprocessed (LANCZOS resize → `[0,1]` NHWC) by the SDXL primitive.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_controlnet(
        &self,
        controlnet: &ControlNet,
        control_image: &Image,
        prompt: &str,
        negative: &str,
        num_steps: usize,
        cfg: f32,
        control_scale: f32,
        seed: u64,
        height: i32,
        width: i32,
    ) -> Result<Image> {
        validate_dims(height, width)?;
        let latents = mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
            random::seed(seed)?;
            let (lh, lw) = (height / SPATIAL_SCALE, width / SPATIAL_SCALE);
            let init_noise = random::normal::<f32>(&[1, lh, lw, 4], None, None, None)?;
            let pos = self.encode(prompt)?;
            let neg = if cfg > 1.0 {
                Some(self.encode(negative)?)
            } else {
                None
            };
            let latents = self.denoise_controlnet_latents(
                controlnet,
                &init_noise,
                control_image,
                &pos,
                neg.as_ref(),
                num_steps,
                cfg,
                control_scale,
                height,
                width,
                None,
                &CancelFlag::new(),
                &mut |_p| {},
            )?;
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(latents)
        })?;
        self.decode(&latents)
    }

    /// Full combined ControlNet-pose + IP-Adapter img2img (sc-5012): encode the `reference_image` →
    /// IP image tokens + VAE init, seed the noise, encode the prompts, run the combined denoise, and
    /// VAE-decode. The `reference_image` drives **both** the IP-Adapter identity and the img2img init;
    /// `control_image` is the pose skeleton. The ControlNet must be loaded and the IP-Adapter pairs
    /// installed.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_controlnet_ip(
        &self,
        controlnet: &ControlNet,
        ip_encoder: &IpImageEncoder,
        control_image: &Image,
        reference_image: &Image,
        prompt: &str,
        negative: &str,
        num_steps: usize,
        strength: f32,
        cfg: f32,
        control_scale: f32,
        ip_scale: f32,
        seed: u64,
        height: i32,
        width: i32,
    ) -> Result<Image> {
        validate_dims(height, width)?;
        let ip_tokens = ip_encoder.tokens(reference_image)?;
        // VAE-encode the init (no RNG: mean) so the first global-RNG draw is the add_noise noise.
        let init_latents =
            encode_init_latents(self.vae(), reference_image, width as u32, height as u32)?;
        let latents = mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
            random::seed(seed)?;
            let (lh, lw) = (height / SPATIAL_SCALE, width / SPATIAL_SCALE);
            let noise = random::normal::<f32>(&[1, lh, lw, 4], None, None, None)?;
            let pos = self.encode(prompt)?;
            let neg = if cfg > 1.0 {
                Some(self.encode(negative)?)
            } else {
                None
            };
            let latents = self.denoise_controlnet_ip_latents(
                controlnet,
                &ip_tokens,
                &init_latents,
                &noise,
                control_image,
                &pos,
                neg.as_ref(),
                num_steps,
                strength,
                cfg,
                control_scale,
                ip_scale,
                height,
                width,
                None,
                &CancelFlag::new(),
                &mut |_p| {},
            )?;
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(latents)
        })?;
        self.decode(&latents)
    }

    /// Full IP-Adapter T2I: encode the `reference_image` → image tokens, seed the noise, encode the
    /// prompts, denoise with the IP tokens injected at `ip_scale`, and VAE-decode. The IP-Adapter
    /// pairs must already be installed via [`install_ip_adapter`](Self::install_ip_adapter).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_ip(
        &self,
        ip_encoder: &IpImageEncoder,
        reference_image: &Image,
        prompt: &str,
        negative: &str,
        num_steps: usize,
        cfg: f32,
        ip_scale: f32,
        seed: u64,
        height: i32,
        width: i32,
    ) -> Result<Image> {
        validate_dims(height, width)?;
        let ip_tokens = ip_encoder.tokens(reference_image)?;
        let latents = mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
            random::seed(seed)?;
            let (lh, lw) = (height / SPATIAL_SCALE, width / SPATIAL_SCALE);
            let init_noise = random::normal::<f32>(&[1, lh, lw, 4], None, None, None)?;
            let pos = self.encode(prompt)?;
            let neg = if cfg > 1.0 {
                Some(self.encode(negative)?)
            } else {
                None
            };
            let latents = self.denoise_ip_latents(
                &ip_tokens,
                &init_noise,
                &pos,
                neg.as_ref(),
                num_steps,
                cfg,
                ip_scale,
                height,
                width,
                None,
                &CancelFlag::new(),
                &mut |_p| {},
            )?;
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(latents)
        })?;
        self.decode(&latents)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shared_curated_schedule_keeps_the_native_strength_tail() {
        let alpha = AlphaSchedule::scaled_linear(NUM_TRAIN_TIMESTEPS, BETA_START, BETA_END);
        let model = DiscreteModelSampling::sdxl(&alpha);
        let steps = 10;
        let full = schedule_sigmas(Scheduler::Normal, &model, steps);
        assert_eq!(curated_run_sigmas(&model, None, steps, None), full);
        for strength in [0.0_f32, 0.36, 0.8, 1.0] {
            let len = (steps as f32 * strength) as usize;
            assert_eq!(
                curated_run_sigmas(&model, None, steps, Some(strength)),
                full[full.len().saturating_sub(1 + len)..]
            );
        }
    }

    use super::*;
    use mlx_rs::ops::indexing::IndexOp;

    /// F-020: the struct-API dim guard rejects non-positive and U-Net-invalid dimensions (which the
    /// registry validates but the `pub fn generate*` methods previously did not).
    #[test]
    fn validate_dims_rejects_degenerate_dimensions() {
        assert!(validate_dims(1024, 768).is_ok());
        assert!(validate_dims(32, 32).is_ok());
        assert!(
            validate_dims(520, 512).is_err(),
            "520 is VAE-valid but not a multiple of 32"
        );
        assert!(
            validate_dims(512, 520).is_err(),
            "520 is VAE-valid but not a multiple of 32"
        );
        assert!(validate_dims(0, 512).is_err(), "0 is non-positive");
        assert!(validate_dims(512, -8).is_err(), "negative width");
    }

    /// Tiny synthetic `(context, pooled)` in the Kolors conditioning shapes (`[1, T, D]` / `[1, D]`).
    fn synthetic_cond(tag: f32) -> (Array, Array) {
        // T=4 tokens, D=8 channels — dimension-parametric, not the real 256×4096.
        let ctx = mlx_rs::ops::full::<f32>(&[1, 4, 8], mlx_gen::array::scalar(tag)).unwrap();
        let pooled = mlx_rs::ops::full::<f32>(&[1, 8], mlx_gen::array::scalar(tag)).unwrap();
        (ctx, pooled)
    }

    /// sc-9091 (F-005): with CFG on (`cfg > 1.0`) the conditioning is the B=2 `[positive, negative]`
    /// batch and `time_ids` is B=2 — matching the B=2 latents `denoise_core` builds.
    #[test]
    fn cfg_conditioning_batches_two_when_guidance_on() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        let (ctx, pooled, time_ids) =
            cfg_conditioning(&pos, Some(&neg), 5.0, 1024, 768, CfgBatching::Batched)
                .expect("cfg-on assembly");
        assert_eq!(ctx.shape(), &[2, 4, 8], "context is the [pos, neg] batch");
        assert_eq!(pooled.shape(), &[2, 8], "pooled is the [pos, neg] batch");
        assert_eq!(time_ids.shape(), &[2, 6], "time_ids batches to 2 under CFG");
        // Row 0 must be the positive stream, row 1 the negative (the order denoise reads).
        assert_eq!(ctx.index(0).sum(None).unwrap().item::<f32>(), 32.0); // 4*8*1.0
        assert_eq!(ctx.index(1).sum(None).unwrap().item::<f32>(), -32.0); // 4*8*-1.0
    }

    /// sc-9091 (F-005): with CFG off (`cfg <= 1.0`) the conditioning is B=1 (positive only) and
    /// `time_ids` is B=1 — matching the B=1 latents `denoise_core` keeps unbatched. This is the batch
    /// the pre-fix code got wrong (it always built B=2), which is why the attention reshape failed.
    #[test]
    fn cfg_conditioning_batches_one_when_guidance_off() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in [1.0f32, 0.0, 0.5] {
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched)
                    .expect("cfg-off assembly");
            assert_eq!(
                ctx.shape(),
                &[1, 4, 8],
                "context is B=1 (positive only) at cfg={cfg}"
            );
            assert_eq!(pooled.shape(), &[1, 8], "pooled is B=1 at cfg={cfg}");
            assert_eq!(time_ids.shape(), &[1, 6], "time_ids is B=1 at cfg={cfg}");
            assert_eq!(
                ctx.index(0).sum(None).unwrap().item::<f32>(),
                32.0,
                "the positive stream"
            );
        }
    }

    /// sc-9091 (F-005): CFG-off must NOT require a negative conditioning — the caller skips the full
    /// ChatGLM3-6B negative encode and passes `None`, and the assembly still yields a valid B=1 batch.
    #[test]
    fn cfg_conditioning_off_needs_no_negative() {
        let pos = synthetic_cond(1.0);
        let (ctx, pooled, time_ids) =
            cfg_conditioning(&pos, None, 1.0, 512, 512, CfgBatching::Batched)
                .expect("cfg-off needs no negative");
        assert_eq!(ctx.shape(), &[1, 4, 8]);
        assert_eq!(pooled.shape(), &[1, 8]);
        assert_eq!(time_ids.shape(), &[1, 6]);
    }

    // --- sc-18317: the typed CFG-batching domain ------------------------------------------------

    /// **Default preservation.** An unset selection resolves to the family's own pre-story
    /// convention, so every existing render is byte-for-byte unaffected; an explicit selection is
    /// what the planner sets and is returned verbatim.
    #[test]
    fn unset_cfg_batching_resolves_to_this_families_own_convention() {
        let bare = GenerationRequest::default();
        assert_eq!(resolve_cfg_batching(&bare), CfgBatching::Batched);

        // A request carrying only ladder levers must not change the CFG mode either.
        let ladder = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(resolve_cfg_batching(&ladder), CfgBatching::Batched);

        for mode in CfgBatching::ALL {
            let selected = GenerationRequest {
                memory: Some(mlx_gen::gen_core::GenerationMemory {
                    cfg_batching: Some(mode),
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(
                resolve_cfg_batching(&selected),
                mode,
                "an explicit selection must survive resolution verbatim"
            );
        }
    }

    /// **Fail closed at the deepest consumer.** The shared floor already refuses an undeclared mode,
    /// but every one of the three batch assemblies must refuse it too — that is what makes it
    /// structurally impossible for a future caller to reach an assembly with a mode this family does
    /// not implement and get a silently batched run instead of an error.
    #[test]
    fn every_batch_assembly_refuses_an_unimplemented_cfg_mode() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        let unimplemented = CfgBatching::Sequential;
        assert!(
            !CFG_BATCHING_MODES.contains(&unimplemented),
            "this test's premise is that the mode is undeclared"
        );

        let errors = vec![
            cfg_conditioning(&pos, Some(&neg), 5.0, 1024, 768, unimplemented).unwrap_err(),
            cfg_batch_control_image(&synthetic_control_image(1.0), 5.0, unimplemented).unwrap_err(),
            cfg_batch_ip_tokens(&synthetic_ip_tokens(1.0), 5.0, unimplemented).unwrap_err(),
        ];
        for error in errors {
            let message = error.to_string();
            assert!(
                message.contains("cfg_batching=sequential"),
                "the refusal must name the rejected mode: {message}"
            );
            assert!(
                message.contains("cfg_batching=batched") || message.contains("unset"),
                "the refusal must name the remedy: {message}"
            );
        }

        // …and the declared mode still runs, so the guard is specific rather than a blanket refusal.
        cfg_conditioning(&pos, Some(&neg), 5.0, 1024, 768, CfgBatching::Batched)
            .expect("the declared mode must still assemble");
    }

    /// The declared descriptor domain and the assemblies' guard must be the same set — a declaration
    /// that admits a mode `require_batched_cfg` rejects is exactly the declaration-without-
    /// reachability defect this story exists to close.
    #[test]
    fn the_declared_cfg_domain_is_exactly_what_the_assemblies_accept() {
        for mode in CfgBatching::ALL {
            assert_eq!(
                CFG_BATCHING_MODES.contains(&mode),
                require_batched_cfg(mode).is_ok(),
                "{mode:?}: declaration and consumption disagree"
            );
        }
    }

    // --- sc-9343: per-mode control-image + IP-token batch-shape contract ------------------------
    //
    // Follow-up to sc-9091 (F-005). `cfg_conditioning` already has default-run tests, but the per-mode
    // control-image / IP-token gates (`cfg_batch_control_image`, `cfg_batch_ip_tokens`) that the six
    // denoise assemblies use to keep the ControlNet / IP token batch dim aligned with the latents were
    // only exercised end-to-end by the `#[ignore]`d real-weight smoke. These default-run tests assert
    // the B=1 (CFG-off, guidance ≤ 1.0) / B=2 (CFG-on, guidance > 1.0) contract for each of the six
    // modes using synthetic arrays (no ChatGLM3-6B / U-Net / VAE), so a future edit can't silently
    // regress it. The extraction is a pure refactor — these assemble exactly what the methods build.

    /// A tiny synthetic preprocessed control image (`preprocess_control_image` shape `[1, H, W, 3]`,
    /// here `[1, 2, 2, 3]`), tagged so the CFG-duplication order is checkable.
    fn synthetic_control_image(tag: f32) -> Array {
        mlx_rs::ops::full::<f32>(&[1, 2, 2, 3], mlx_gen::array::scalar(tag)).unwrap()
    }

    /// Tiny synthetic IP-Adapter image tokens (`IpImageEncoder::tokens` shape `[1, N, 2048]`, here
    /// `[1, 4, 8]`), tagged so the zeros-uncond row is checkable.
    fn synthetic_ip_tokens(tag: f32) -> Array {
        mlx_rs::ops::full::<f32>(&[1, 4, 8], mlx_gen::array::scalar(tag)).unwrap()
    }

    /// The expected batch dim per guidance setting: B=2 under CFG (guidance > 1.0), B=1 with it off.
    fn expected_batch(cfg: f32) -> i32 {
        if cfg > 1.0 {
            2
        } else {
            1
        }
    }

    /// The two CFG regimes to sweep: one CFG-on value and the CFG-off values (guidance ≤ 1.0, all of
    /// which disable the uncond stream and must produce B=1).
    const CFG_CASES: [f32; 4] = [5.0, 1.0, 0.5, 0.0];

    /// Mode: **base** (plain T2I) — conditioning only, no control / IP. `denoise_latents`.
    #[test]
    fn mode_base_batch_shape() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in CFG_CASES {
            let b = expected_batch(cfg);
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched).unwrap();
            assert_eq!(ctx.shape(), &[b, 4, 8], "base context B at cfg={cfg}");
            assert_eq!(pooled.shape(), &[b, 8], "base pooled B at cfg={cfg}");
            assert_eq!(time_ids.shape(), &[b, 6], "base time_ids B at cfg={cfg}");
        }
    }

    /// Mode: **img2img** — same conditioning-only assembly as base (the init latents don't affect the
    /// conditioning batch). `denoise_img2img_latents`.
    #[test]
    fn mode_img2img_batch_shape() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in CFG_CASES {
            let b = expected_batch(cfg);
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched).unwrap();
            assert_eq!(ctx.shape(), &[b, 4, 8], "img2img context B at cfg={cfg}");
            assert_eq!(pooled.shape(), &[b, 8], "img2img pooled B at cfg={cfg}");
            assert_eq!(time_ids.shape(), &[b, 6], "img2img time_ids B at cfg={cfg}");
        }
    }

    /// Mode: **controlnet** — conditioning + a CFG-batched control image. `denoise_controlnet_latents`.
    #[test]
    fn mode_controlnet_batch_shape() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in CFG_CASES {
            let b = expected_batch(cfg);
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched).unwrap();
            assert_eq!(ctx.shape(), &[b, 4, 8], "controlnet context B at cfg={cfg}");
            assert_eq!(pooled.shape(), &[b, 8], "controlnet pooled B at cfg={cfg}");
            assert_eq!(
                time_ids.shape(),
                &[b, 6],
                "controlnet time_ids B at cfg={cfg}"
            );

            let cimg =
                cfg_batch_control_image(&synthetic_control_image(1.0), cfg, CfgBatching::Batched)
                    .unwrap();
            assert_eq!(
                cimg.shape(),
                &[b, 2, 2, 3],
                "controlnet control image B at cfg={cfg}"
            );
        }
    }

    /// Mode: **ip** — conditioning + CFG-batched IP tokens (a zeros uncond row under CFG).
    /// `denoise_ip_latents`.
    #[test]
    fn mode_ip_batch_shape() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in CFG_CASES {
            let b = expected_batch(cfg);
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched).unwrap();
            assert_eq!(ctx.shape(), &[b, 4, 8], "ip context B at cfg={cfg}");
            assert_eq!(pooled.shape(), &[b, 8], "ip pooled B at cfg={cfg}");
            assert_eq!(time_ids.shape(), &[b, 6], "ip time_ids B at cfg={cfg}");

            let tokens =
                cfg_batch_ip_tokens(&synthetic_ip_tokens(1.0), cfg, CfgBatching::Batched).unwrap();
            assert_eq!(tokens.shape(), &[b, 4, 8], "ip tokens B at cfg={cfg}");
            if cfg > 1.0 {
                // Row 0 is the image tokens (tag 1.0 → 4*8), row 1 the zeros uncond (0.0).
                assert_eq!(tokens.index(0).sum(None).unwrap().item::<f32>(), 32.0);
                assert_eq!(
                    tokens.index(1).sum(None).unwrap().item::<f32>(),
                    0.0,
                    "the uncond IP row is zeroed"
                );
            }
        }
    }

    /// Mode: **controlnet_ip** (the combined strict-pose tier, sc-5012) — conditioning + a CFG-batched
    /// control image + CFG-batched IP tokens. `denoise_controlnet_ip_latents`.
    #[test]
    fn mode_controlnet_ip_batch_shape() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in CFG_CASES {
            let b = expected_batch(cfg);
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched).unwrap();
            assert_eq!(
                ctx.shape(),
                &[b, 4, 8],
                "controlnet_ip context B at cfg={cfg}"
            );
            assert_eq!(
                pooled.shape(),
                &[b, 8],
                "controlnet_ip pooled B at cfg={cfg}"
            );
            assert_eq!(
                time_ids.shape(),
                &[b, 6],
                "controlnet_ip time_ids B at cfg={cfg}"
            );

            let cimg =
                cfg_batch_control_image(&synthetic_control_image(1.0), cfg, CfgBatching::Batched)
                    .unwrap();
            assert_eq!(
                cimg.shape(),
                &[b, 2, 2, 3],
                "controlnet_ip control image B at cfg={cfg}"
            );
            let tokens =
                cfg_batch_ip_tokens(&synthetic_ip_tokens(1.0), cfg, CfgBatching::Batched).unwrap();
            assert_eq!(
                tokens.shape(),
                &[b, 4, 8],
                "controlnet_ip tokens B at cfg={cfg}"
            );
        }
    }

    /// Mode: **curated** (the additive unified-sampler path, sc-7121) — the same per-mode gates as the
    /// bespoke dispatch, threaded through `denoise_curated_latents`: conditioning always, plus the
    /// optional CFG-batched control image and IP tokens when the conditioned sub-providers are wired.
    #[test]
    fn mode_curated_batch_shape() {
        let pos = synthetic_cond(1.0);
        let neg = synthetic_cond(-1.0);
        for cfg in CFG_CASES {
            let b = expected_batch(cfg);
            let (ctx, pooled, time_ids) =
                cfg_conditioning(&pos, Some(&neg), cfg, 1024, 768, CfgBatching::Batched).unwrap();
            assert_eq!(ctx.shape(), &[b, 4, 8], "curated context B at cfg={cfg}");
            assert_eq!(pooled.shape(), &[b, 8], "curated pooled B at cfg={cfg}");
            assert_eq!(time_ids.shape(), &[b, 6], "curated time_ids B at cfg={cfg}");

            // The curated path threads control + IP through the SAME gates (sc-7297).
            let cimg =
                cfg_batch_control_image(&synthetic_control_image(1.0), cfg, CfgBatching::Batched)
                    .unwrap();
            assert_eq!(
                cimg.shape(),
                &[b, 2, 2, 3],
                "curated control image B at cfg={cfg}"
            );
            let tokens =
                cfg_batch_ip_tokens(&synthetic_ip_tokens(1.0), cfg, CfgBatching::Batched).unwrap();
            assert_eq!(tokens.shape(), &[b, 4, 8], "curated tokens B at cfg={cfg}");
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_tiled_vae_decode_parity() {
        use mlx_gen::tiling::TilingConfig;
        use mlx_gen_sdxl::config::VaeConfig;
        use mlx_gen_sdxl::vae::Autoencoder;
        use std::collections::HashMap;

        const CH: i32 = 32;
        fn synth(shape: &[i32], phase: f32, amp: f32) -> Array {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i as f32 + phase) * 0.37).sin()) * amp)
                .collect();
            Array::from_slice(&vals, shape)
        }
        fn put_conv(t: &mut HashMap<String, Array>, p: &str, cin: i32, cout: i32, k: i32, ph: f32) {
            t.insert(format!("{p}.weight"), synth(&[cout, cin, k, k], ph, 0.03));
            t.insert(format!("{p}.bias"), synth(&[cout], ph + 0.5, 0.01));
        }
        fn put_res(t: &mut HashMap<String, Array>, p: &str, ph: f32) {
            for (nm, off) in [("norm1", 0.0f32), ("norm2", 1.0)] {
                t.insert(
                    format!("{p}.{nm}.weight"),
                    Array::ones::<f32>(&[CH]).unwrap(),
                );
                t.insert(format!("{p}.{nm}.bias"), synth(&[CH], ph + off, 0.02));
            }
            put_conv(t, &format!("{p}.conv1"), CH, CH, 3, ph + 2.0);
            put_conv(t, &format!("{p}.conv2"), CH, CH, 3, ph + 3.0);
        }
        fn put_mid(t: &mut HashMap<String, Array>, p: &str, ph: f32) {
            put_res(t, &format!("{p}.resnets.0"), ph);
            let a = format!("{p}.attentions.0");
            t.insert(
                format!("{a}.group_norm.weight"),
                Array::ones::<f32>(&[CH]).unwrap(),
            );
            t.insert(format!("{a}.group_norm.bias"), synth(&[CH], ph + 5.0, 0.02));
            for (idx, nm) in ["to_q", "to_k", "to_v", "to_out.0"].iter().enumerate() {
                t.insert(
                    format!("{a}.{nm}.weight"),
                    synth(&[CH, CH], ph + 6.0 + idx as f32, 0.02),
                );
                t.insert(
                    format!("{a}.{nm}.bias"),
                    synth(&[CH], ph + 10.0 + idx as f32, 0.005),
                );
            }
            put_res(t, &format!("{p}.resnets.1"), ph + 20.0);
        }

        let cfg = VaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels_out: 8,
            latent_channels_in: 4,
            block_out_channels: vec![CH, CH],
            layers_per_block: 1,
            norm_num_groups: 32,
            scaling_factor: 0.13025,
        };
        let mut t = HashMap::new();
        put_conv(&mut t, "decoder.conv_in", 4, CH, 3, 1.0);
        put_mid(&mut t, "decoder.mid_block", 10.0);
        for b in 0..2 {
            for r in 0..2 {
                put_res(
                    &mut t,
                    &format!("decoder.up_blocks.{b}.resnets.{r}"),
                    40.0 + (b * 10 + r) as f32,
                );
            }
        }
        put_conv(
            &mut t,
            "decoder.up_blocks.0.upsamplers.0.conv",
            CH,
            CH,
            3,
            70.0,
        );
        t.insert(
            "decoder.conv_norm_out.weight".into(),
            Array::ones::<f32>(&[CH]).unwrap(),
        );
        t.insert(
            "decoder.conv_norm_out.bias".into(),
            synth(&[CH], 72.0, 0.02),
        );
        put_conv(&mut t, "decoder.conv_out", CH, 3, 3, 74.0);
        put_conv(&mut t, "encoder.conv_in", 3, CH, 3, 80.0);
        for b in 0..2 {
            put_res(
                &mut t,
                &format!("encoder.down_blocks.{b}.resnets.0"),
                90.0 + b as f32 * 10.0,
            );
        }
        put_conv(
            &mut t,
            "encoder.down_blocks.0.downsamplers.0.conv",
            CH,
            CH,
            3,
            112.0,
        );
        put_mid(&mut t, "encoder.mid_block", 120.0);
        t.insert(
            "encoder.conv_norm_out.weight".into(),
            Array::ones::<f32>(&[CH]).unwrap(),
        );
        t.insert(
            "encoder.conv_norm_out.bias".into(),
            synth(&[CH], 145.0, 0.02),
        );
        put_conv(&mut t, "encoder.conv_out", CH, 8, 3, 150.0);
        put_conv(&mut t, "quant_conv", 8, 8, 1, 160.0);
        put_conv(&mut t, "post_quant_conv", 4, 4, 1, 170.0);

        let vae = Autoencoder::from_weights(&mlx_gen::weights::Weights::from_map(t), &cfg).unwrap();
        let z = synth(&[1, 8, 8, 4], 3.0, 0.5);
        let full = vae.decode(&z).unwrap();
        let tiling = TilingConfig::spatial_only(8, 0);
        let tiled = vae.decode_tiled(&z, &tiling, None).unwrap();
        let max_diff = full
            .subtract(&tiled)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            max_diff < 1e-4,
            "mlx kolors full vs tiled VAE decode max_diff={max_diff}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::resident_vs_optimized_tiled_vae_decode_parity");
    }
}
