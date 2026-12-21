//! InstantID denoise loop + the SDXL conditioning/prior/control/decode helpers (sc-5491, epic 5480) —
//! the candle twin of the `denoise_ip_control` / `denoise_ip_multi_control` family in
//! `mlx-gen-sdxl::pipeline`. These tie the 2a–2d building blocks (the IP-Adapter cross-attn on the
//! UNet, the IdentityNet [`ControlNet`], the [`EulerAncestralSampler`]) into the per-step denoise the
//! `candle-gen-instantid` glue crate (phase 3) drives.
//!
//! **Two structural divergences from the MLX pipeline, both following the candle design already set in
//! the earlier phases:**
//!  1. **The IP face tokens live on the UNet, set once.** mlx threads `(tokens, scale)` into
//!     `forward_with_ip_control` every step; the candle UNet stores the decoupled K/V + tokens on each
//!     `CrossAttention` (2c) because the face tokens are constant across the denoise. So this loop's
//!     **precondition** is that the caller has called [`UNet2DConditionModel::set_ip_context`] once
//!     before it (and `install_ip_adapter` at load) — the loop itself only runs
//!     [`UNet2DConditionModel::forward_instantid`], which picks up whatever IP context is set (inert if
//!     cleared). One loop therefore serves IdentityNet-only, IdentityNet+OpenPose (multi-control), and
//!     (cleared IP + no controls) plain SDXL.
//!  2. **Determinism is a seeded CPU `StdRng`, threaded explicitly.** The caller seeds one `StdRng`
//!     per image and passes `&mut` it to [`seeded_prior`] (the init latents) and this loop (each
//!     ancestral step's noise) — one continuous stream, so generation is a pure function of
//!     `(seed, request)`, launch-portable (the sc-3673 contract the txt2img path already follows).
//!     mlx instead seeds its process-global RNG; see [`EulerAncestralSampler`].
//!
//! CFG batch convention matches the candle txt2img pipeline: **row 0 = uncond, row 1 = cond**, and
//! `eps = eps_uncond + cfg·(eps_cond − eps_uncond)` — so the caller must batch `conditioning` /
//! `pooled` / `time_ids` / the face tokens in that order.

use crate::SdxlVaeDecoder;
use candle_core::{DType, Device, IndexOp, Tensor};
use rand::rngs::StdRng;
use rand::SeedableRng;

use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::DiscreteModelSampling;
use candle_gen::gen_core::{self, Image, Progress};
use candle_gen::{CandleError, LatentDecoder, Result};

use candle_gen::gen_core::tiling::TilingConfig;

use crate::pipeline::SdxlLatentDecoder;
use crate::sampler::EulerAncestralSampler;
use crate::unet::{ControlNet, ControlResiduals, UNet2DConditionModel};

/// VAE spatial downscale (the latent is image/8 per side).
pub const SPATIAL_SCALE: u32 = 8;
/// Latent channel count.
pub const LATENT_CHANNELS: usize = 4;

/// The SDXL micro-conditioning `time_ids`, hardcoded `[512, 512, 0, 0, 512, 512]` per row — the
/// vendored `StableDiffusionXL.generate_latents` quirk InstantID inherits (it does NOT pass the real
/// original/crop/target sizes). `batch` rows, in `dtype` (so it concatenates with the f16 pooled text
/// embeds inside the UNet/ControlNet `add_embedding`).
pub fn text_time_ids(batch: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    text_time_ids_for_size(batch, 512, 512, device, dtype)
}

/// SDXL layout: original H/W, crop Y/X, target H/W. The plain canvas is uncropped.
pub(crate) fn text_time_ids_for_size(
    batch: usize,
    width: u32,
    height: u32,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let (h, w) = (height as f32, width as f32);
    let row = [h, w, 0.0, 0.0, h, w];
    let mut v = Vec::with_capacity(batch * 6);
    for _ in 0..batch {
        v.extend_from_slice(&row);
    }
    Ok(Tensor::from_vec(v, (batch, 6), device)?.to_dtype(dtype)?)
}

/// Draw `n` unit-normal f32 from the seeded `StdRng` stream and build an NCHW `[1, C, h, w]` tensor on
/// CPU (so the draw sequence is device- and launch-independent — sc-3673), then move to `device`. The
/// shared draw used by both the prior and each ancestral step.
fn draw_noise(rng: &mut StdRng, c: usize, h: usize, w: usize, device: &Device) -> Result<Tensor> {
    Ok(candle_gen::seeded_noise_nchw(rng, c, h, w, device)?)
}

/// Sample the prior latents `noise · σ_last · rsqrt(σ_last²+1)` for a `width × height` render: draw
/// unit-normal noise from the seeded `rng`, scale via [`EulerAncestralSampler::scale_prior_noise`], and
/// return NCHW `[1, 4, height/8, width/8]` cast to `dtype` (f16 for production). The caller seeds `rng`
/// once and reuses it for the per-step ancestral noise, so the whole render is a pure function of the
/// seed.
pub fn seeded_prior(
    sampler: &EulerAncestralSampler,
    rng: &mut StdRng,
    width: u32,
    height: u32,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let (lh, lw) = (
        (height / SPATIAL_SCALE) as usize,
        (width / SPATIAL_SCALE) as usize,
    );
    let noise = draw_noise(rng, LATENT_CHANNELS, lh, lw, device)?;
    Ok(sampler.scale_prior_noise(&noise)?.to_dtype(dtype)?)
}

/// Draw the curated **VE σ-space** prior latents `noise · σ_max` for a `width × height` render — the
/// launch-portable (sc-3673) seeded CPU draw the curated [`denoise_curated`] path starts from, vs the
/// ancestral [`seeded_prior`]'s `σ·rsqrt(σ²+1)` scaling. `seed` keys the draw; the result is f32 (the
/// σ-space math stays f32 — [`denoise_curated`] casts to the UNet compute dtype per eval). Returns NCHW
/// `[1, 4, height/8, width/8]` on `device`.
pub fn seeded_sigma_prior(
    seed: u64,
    width: u32,
    height: u32,
    sigma_max: f32,
    device: &Device,
) -> Result<Tensor> {
    let (lh, lw) = (
        (height / SPATIAL_SCALE) as usize,
        (width / SPATIAL_SCALE) as usize,
    );
    let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("sdxl/denoise", seed));
    let noise = draw_noise(&mut rng, LATENT_CHANNELS, lh, lw, device)?;
    Ok((noise * sigma_max as f64)?)
}

/// Preprocess a ControlNet control image (the InstantID kps / OpenPose skeleton) for the candle UNet:
/// normalize `[0,255] → [0,1]` (the diffusers control-image processor's `do_normalize=False`, NOT the
/// `[-1,1]` of a VAE init) and lay out **NCHW** `[1, 3, H, W]` f32 (candle conv order, vs mlx NHWC).
///
/// Requires the image already at the render size — the InstantID renderers (`draw_kps`,
/// `draw_bodypose`) emit at the target dims, so no resize is needed here; a general resizing
/// ControlNet preprocessor (arbitrary user control images) is the broader sc-5489 surface. A
/// mismatched size errors loudly rather than silently stretching.
pub fn preprocess_control_image(
    image: &Image,
    target_width: u32,
    target_height: u32,
    device: &Device,
) -> Result<Tensor> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    if image.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(iw, ih, 3).unwrap_or(usize::MAX)
    {
        return Err(CandleError::Msg(format!(
            "sdxl control image pixel buffer {} != {iw}x{ih}x3",
            image.pixels.len()
        )));
    }
    if (image.width, image.height) != (target_width, target_height) {
        return Err(CandleError::Msg(format!(
            "sdxl control image is {}x{} but the render is {target_width}x{target_height}; the \
             InstantID kps/pose renderers draw at the target size (resize is the sc-5489 general \
             ControlNet surface, not this path)",
            image.width, image.height
        )));
    }
    let data: Vec<f32> = image.pixels.iter().map(|&p| p as f32 / 255.0).collect();
    // HWC → CHW, batch 1.
    let hwc = Tensor::from_vec(data, (ih, iw, 3), device)?;
    Ok(hwc.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?)
}

/// Decode final latents `[1, 4, h, w]` to an RGB8 [`Image`], through the native VAE by default or —
/// when a `pid` decoder is supplied (epic 7840, sc-8373) — the super-resolving PiD student. Both
/// produce `[-1, 1]` pixels; the common tail is `x/2 + 0.5`, clamp, ×255 (the candle txt2img
/// post-process), reading the output size from the decoded tensor (never `latent·8`, since PiD emits a
/// larger `[1, 3, 4H, 4W]`).
///
/// **Latent convention (sc-7848 parity):** the seam receives the **0.13025-normalized** sampler
/// latent. [`SdxlLatentDecoder`] owns the native VAE's `1 / VAE_SCALE` de-normalization, while the
/// PiD `sdxl` student consumes the normalized latent unchanged. This mirrors
/// `crate::pipeline::Pipeline::decode` exactly.
///
/// The native VAE decode routes through the shared [`LatentDecoder::decode_tiled`] seam (F-061 /
/// sc-9045), so every bespoke lane that calls this — the trainer preview, the IP / edit / InstantID
/// providers — gets the same sc-4987 budgeted VAE tiling the registered
/// `crate::pipeline::Pipeline::decode` path uses. The tiling only bounds peak VRAM on large latents
/// (>512² output); ≤512² decodes are byte-identical to the prior monolithic path. `pid = None` is
/// byte-identical to the pre-sc-8373 signature.
pub fn decode_image(
    vae: &SdxlVaeDecoder,
    latents: &Tensor,
    pid: Option<&dyn LatentDecoder>,
    cancel: Option<&CancelFlag>,
) -> Result<Image> {
    decode_image_with_tiling(vae, latents, pid, cancel, decode_tiling(None)?)
}

/// Resolve the bounded-decode geometry for one request from its selected memory plan.
///
/// `None` means "decode monolithically" — either the process-global tiling gate is off, or the
/// selection did not engage the bounded-decode rung. Otherwise the tile edge and overlap are the
/// ones the selector chose from the contract's published ranges and qualified against
/// [`KL2D_SDXL_TILING_LAW`](gen_core::KL2D_SDXL_TILING_LAW), failing closed on out-of-domain or
/// misaligned coordinates instead of clamping (`sc-20799`, `SW-7000`).
pub fn decode_tiling(memory: Option<gen_core::GenerationMemory>) -> Result<Option<TilingConfig>> {
    let enabled = memory
        .map(|memory| memory.tile_vae_decode)
        .unwrap_or_else(crate::vae_tiling_enabled);
    if !enabled {
        return Ok(None);
    }
    crate::memory_strategy::decode_tiling_config(memory)
        .map(Some)
        .map_err(CandleError::from)
}

pub fn decode_image_with_tiling(
    vae: &SdxlVaeDecoder,
    latents: &Tensor,
    pid: Option<&dyn LatentDecoder>,
    cancel: Option<&CancelFlag>,
    tiling: Option<TilingConfig>,
) -> Result<Image> {
    decode_image_with_tiling_and_dtype(vae, latents, pid, cancel, tiling, None)
}

/// The edit provider can load a fused checkpoint's original VAE in f32 while its sampler
/// remains in f16. Only the native decoder receives that conversion; PiD keeps its normalized input.
pub(crate) fn decode_image_with_tiling_and_dtype(
    vae: &SdxlVaeDecoder,
    latents: &Tensor,
    pid: Option<&dyn LatentDecoder>,
    cancel: Option<&CancelFlag>,
    tiling: Option<TilingConfig>,
    native_decode_dtype: Option<DType>,
) -> Result<Image> {
    let native = match native_decode_dtype {
        Some(dtype) => SdxlLatentDecoder::with_decode_dtype(vae, dtype),
        None => SdxlLatentDecoder::new(vae),
    };
    let decoder: &dyn LatentDecoder = pid.unwrap_or(&native);
    if cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(CandleError::Canceled);
    }
    candle_gen::ensure_decoder_compatible(Some(&candle_gen::gen_core::SDXL_LATENT_SPACE), decoder)?;
    let img = match &tiling {
        // Native SDXL VAE tiling (512/64) belongs only to the native VAE; PiD resolves its own
        // S10 tile plan internally inside `PidDecoder::decode`.
        Some(tiling) if pid.is_none() => decoder.decode_tiled(latents, tiling, cancel)?,
        _ => decoder.decode(latents)?,
    };
    let img = ((img / 2.)? + 0.5)?.clamp(0f32, 1f32)?;
    let scaled = (img * 255.)?;
    let img = candle_gen::round_rgb8(&scaled)?
        .i(0)?
        .to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!("expected 3 channels, got {c}")));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// The UNet + sampler for one denoise run (borrowed from the loaded model).
pub struct Denoiser<'a> {
    /// The InstantID UNet — its IP face tokens must already be set
    /// ([`UNet2DConditionModel::set_ip_context`]) and the decoupled K/V installed
    /// ([`UNet2DConditionModel::install_ip_adapter`]).
    pub unet: &'a UNet2DConditionModel,
    /// The ancestral sampler (SDXL's `EulerAncestralSampler::sdxl()`).
    pub sampler: &'a EulerAncestralSampler,
}

/// One ControlNet branch for the denoise loop: the loaded branch + the precomputed (step-invariant)
/// conditioning embedding for its fixed control image ([`ControlNet::embed_cond`], computed once) + its
/// `conditioning_scale`. InstantID uses one (IdentityNet on the kps image) or two (+ OpenPose) of these.
///
/// **Batch contract:** `cond_embed` is added to `conv_in(x_unet)` inside [`ControlNet::forward`], so it
/// must be batched to match the UNet input — **batch 2 when CFG is on** (the same control replicated to
/// the uncond + cond rows; the IdentityNet conditions both). The caller CFG-replicates the control image
/// before [`ControlNet::embed_cond`]. `controlnet_encoder` (passed to the denoise fns) is likewise
/// CFG-batched.
pub struct ControlContext<'a> {
    pub controlnet: &'a ControlNet,
    pub cond_embed: Tensor,
    pub scale: f64,
}

/// Forward evaluation seam for Candle SDXL ancestral denoising (`SW-6966`, `PIPE-7`).
///
/// Generic over model prediction so Tier 0 `DriverSupport` conformance tests can drive
/// [`SdxlAncestralDriver`] without loading weights or executing a learned forward.
pub trait SdxlAncestralForward {
    /// Predict the (already CFG-combined when `cfg > 1.0`) noise residual ε for raw latent `x_t`
    /// at timestep `timestep` and 0-based `step_index`.
    fn predict_eps(&self, x_t: &Tensor, timestep: f64, step_index: usize) -> Result<Tensor>;
}

enum AncestralRngSource<'a> {
    Borrowed(std::cell::RefCell<&'a mut StdRng>),
    SeededPerTrajectory(u64),
}

enum AncestralScheduleOwner<'a> {
    Borrowed {
        sampler: &'a EulerAncestralSampler,
        steps: &'a [(f64, f64)],
    },
    Owned {
        sampler: EulerAncestralSampler,
        steps: Vec<(f64, f64)>,
    },
}

impl AncestralScheduleOwner<'_> {
    fn sampler(&self) -> &EulerAncestralSampler {
        match self {
            Self::Borrowed { sampler, .. } => sampler,
            Self::Owned { sampler, .. } => sampler,
        }
    }

    fn steps(&self) -> &[(f64, f64)] {
        match self {
            Self::Borrowed { steps, .. } => steps,
            Self::Owned { steps, .. } => steps,
        }
    }
}

/// Typed [`candle_gen::driver::FamilyDriver`] for Candle SDXL Euler-ancestral trajectories
/// (InstantID, multi-control, img2img, and inpaint edit) (`SW-6966`, `PIPE-7`).
pub struct SdxlAncestralDriver<'a, F> {
    schedule: AncestralScheduleOwner<'a>,
    forward: F,
    rng: AncestralRngSource<'a>,
    support: candle_gen::driver::DriverSupport,
}

impl<'a, F: SdxlAncestralForward> SdxlAncestralDriver<'a, F> {
    fn build_support(driver_id: &'static str) -> candle_gen::driver::DriverSupport {
        candle_gen::driver::DriverSupport {
            driver_id,
            arbitrary_slice: true,
            carry_history: true,
            reset_history: true,
            renoise_from_clean: false,
            geometry_change: false,
            read_only_boundary_estimate: false,
            previous_estimate_capture: false,
            uses_global_rng: false,
            refusal_reasons: candle_gen::driver::DriverRefusalReasons {
                renoise_from_clean:
                    "native Candle SDXL ancestral driver does not re-noise from clean estimates; use curated shared driver",
                geometry_change:
                    "native Candle SDXL ancestral driver does not support geometry-changing low-res start; use curated shared driver",
                read_only_boundary_estimate:
                    "native Candle SDXL ancestral driver does not expose read-only boundary clean estimates",
                ..candle_gen::driver::DriverRefusalReasons::default()
            },
        }
    }

    /// Construct a driver that continues an already-seeded caller `StdRng` stream (preserving
    /// exact launch-portable prior + ancestral draw continuity).
    pub fn with_borrowed_rng(
        driver_id: &'static str,
        sampler: &'a EulerAncestralSampler,
        steps: &'a [(f64, f64)],
        forward: F,
        rng: &'a mut StdRng,
    ) -> Self {
        Self {
            schedule: AncestralScheduleOwner::Borrowed { sampler, steps },
            forward,
            rng: AncestralRngSource::Borrowed(std::cell::RefCell::new(rng)),
            support: Self::build_support(driver_id),
        }
    }

    /// Construct an owned `'static` driver whose ancestral `StdRng` lives inside per-trajectory
    /// [`candle_gen::driver::DriverRunState`] cache (independent of numerical history resets, used
    /// by reusable multi-case Tier 0 conformance tests).
    pub fn with_owned_seeded_trajectory(
        driver_id: &'static str,
        sampler: EulerAncestralSampler,
        steps: Vec<(f64, f64)>,
        forward: F,
        seed: u64,
    ) -> SdxlAncestralDriver<'static, F> {
        SdxlAncestralDriver {
            schedule: AncestralScheduleOwner::Owned { sampler, steps },
            forward,
            rng: AncestralRngSource::SeededPerTrajectory(seed),
            support: SdxlAncestralDriver::<'static, F>::build_support(driver_id),
        }
    }
}

impl<F: SdxlAncestralForward> candle_gen::driver::FamilyDriver<Tensor>
    for SdxlAncestralDriver<'_, F>
{
    fn support(&self) -> &candle_gen::driver::DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: candle_gen::driver::SliceInput<'_, Tensor>,
        state: &mut candle_gen::driver::DriverRunState,
        hooks: &mut candle_gen::driver::StepHooks<'_, Tensor>,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        let steps = self.schedule.steps();
        let sampler = self.schedule.sampler();
        if input.span.end > steps.len() {
            return Err(gen_core::Error::Unsupported(format!(
                "sdxl ancestral driver '{}': slice span {:?} exceeds {} steps",
                self.support.driver_id,
                input.span,
                steps.len()
            )));
        }

        let mut latents = match input.state {
            gen_core::BoundaryState::XSigma(x)
            | gen_core::BoundaryState::CleanEstimate { latent: x, .. }
            | gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
        };
        let device = latents.device().clone();
        let (_, lat_c, lat_h, lat_w) = latents.dims4().map_err(CandleError::from)?;

        for global_step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            let (t, t_prev) = steps[global_step];
            let info = candle_gen::driver::DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: global_step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: candle_gen::driver::DriverEvaluationKind::Trajectory,
                sigma: sampler.sigma(t) as f32,
                next_sigma: sampler.sigma(t_prev) as f32,
            };
            hooks.observe(&info, &latents)?;
            let eps = self.forward.predict_eps(&latents, t, global_step)?;
            state.record_evaluation(candle_gen::driver::DriverEvaluationKind::Trajectory);

            let noise = match &self.rng {
                AncestralRngSource::Borrowed(rng) => {
                    draw_noise(&mut rng.borrow_mut(), lat_c, lat_h, lat_w, &device)?
                }
                AncestralRngSource::SeededPerTrajectory(seed) => {
                    if state.cache_ref::<StdRng>().is_none() {
                        state.set_cache(StdRng::seed_from_u64(*seed));
                    }
                    let rng = state
                        .cache_mut::<StdRng>()
                        .expect("seeded ancestral RNG cache initialized");
                    draw_noise(rng, lat_c, lat_h, lat_w, &device)?
                }
            };
            state.next_draw_index();

            latents = sampler.step(&eps, &latents, t, t_prev, &noise)?;
            latents = hooks.post_step(&info, latents)?;
            hooks.materialize(&info, &latents)?;
            state.record_outer_step(global_step);
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);
        Ok(gen_core::BoundaryState::XSigma(latents))
    }
}

struct ProductionAncestralForward<'a, O> {
    unet: &'a UNet2DConditionModel,
    conditioning: &'a Tensor,
    pooled: &'a Tensor,
    time_ids: &'a Tensor,
    cfg: f64,
    cfg_on: bool,
    controls: &'a [ControlContext<'a>],
    controlnet_encoder: &'a Tensor,
    nag: Option<&'a crate::NagText>,
    on_before_unet: O,
}

impl<O: Fn()> SdxlAncestralForward for ProductionAncestralForward<'_, O> {
    fn predict_eps(&self, x_t: &Tensor, t: f64, _step_index: usize) -> Result<Tensor> {
        let x_unet = if self.cfg_on {
            Tensor::cat(&[x_t, x_t], 0)?
        } else {
            x_t.clone()
        };

        let mut combined: Option<ControlResiduals> = None;
        for cc in self.controls {
            let res = cc.controlnet.forward(
                &x_unet,
                &cc.cond_embed,
                t,
                self.controlnet_encoder,
                self.pooled,
                self.time_ids,
                cc.scale,
            )?;
            combined = Some(match combined {
                None => res,
                Some(prev) => prev.add(&res)?,
            });
        }

        (self.on_before_unet)();
        let eps = match &combined {
            Some(r) => self.unet.forward_instantid_nag(
                &x_unet,
                t,
                self.conditioning,
                self.pooled,
                self.time_ids,
                Some(r.down.as_slice()),
                Some(&r.mid),
                self.nag,
            )?,
            None => self.unet.forward_instantid_nag(
                &x_unet,
                t,
                self.conditioning,
                self.pooled,
                self.time_ids,
                None,
                None,
                self.nag,
            )?,
        };

        // Classifier-free guidance: row 0 = uncond, row 1 = cond (`PIPE-8`).
        if self.cfg_on {
            let chunks = eps.chunk(2, 0)?;
            let (uncond, cond) = (&chunks[0], &chunks[1]);
            gen_core::guidance::cfg(&candle_gen::CandleLatentOps, cond, uncond, self.cfg as f32)
                .map_err(CandleError::from)
        } else {
            Ok(eps)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_ancestral_core(
    d: &Denoiser,
    latents: Tensor,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    cfg: f64,
    steps: &[(f64, f64)],
    rng: &mut StdRng,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &gen_core::PreviewSink,
    controls: &[ControlContext],
    controlnet_encoder: &Tensor,
    cfg_policy_key: &'static str,
    nag: Option<&crate::NagText>,
    on_before_unet: impl Fn(),
    mut post_step: impl FnMut(usize, Tensor) -> gen_core::Result<Tensor>,
) -> Result<Tensor> {
    // A zero-step schedule is a no-op (img2img at strength ≤ 1/steps) — return the init latents,
    // never invoking the σ=0 ancestral step that would NaN. (txt2img always has steps ≥ 1.)
    if steps.is_empty() {
        candle_gen::execution::without_schedule(
            "source_roundtrip",
            "strength selected zero denoise steps",
            "no denoiser evaluation",
        );
        candle_gen::execution::runtime(latents.device(), latents.dtype());
        return Ok(latents);
    }
    let cfg = candle_gen::execution::f64_policy("sdxl/consumed_cfg", cfg);
    for control in controls {
        candle_gen::execution::f64_policy("sdxl/control_scale", control.scale);
    }
    let cfg_on = cfg > 1.0;
    candle_gen::execution::policy(cfg_policy_key, format!("{cfg_on:?}").into());
    refuse_nag_with_cfg(nag, cfg_on)?;
    let preview_counter = candle_gen::preview::PreviewCounter::with_steps(steps.len());

    candle_gen::execution::schedule_f64(
        "sdxl-euler-ancestral",
        &steps
            .iter()
            .flat_map(|&(t, next)| [t, next])
            .collect::<Vec<_>>(),
        "epsilon",
    );
    candle_gen::execution::runtime(latents.device(), latents.dtype());

    let forward = ProductionAncestralForward {
        unet: d.unet,
        conditioning,
        pooled,
        time_ids,
        cfg,
        cfg_on,
        controls,
        controlnet_encoder,
        nag,
        on_before_unet,
    };
    let driver = SdxlAncestralDriver::with_borrowed_rng(
        "sdxl_candle_ancestral",
        d.sampler,
        steps,
        forward,
        rng,
    );
    let slices = [candle_gen::driver::SliceSpec::full(steps.len())];
    let mut observe = |info: &candle_gen::driver::DriverStepInfo, x: &Tensor| {
        candle_gen::preview::emit_preview_at(preview, &preview_counter, info.outer_step, || {
            crate::preview::project_spatial_latents(x)
        });
        Ok(())
    };
    let mut post_step_hook =
        |info: &candle_gen::driver::DriverStepInfo, x: Tensor| post_step(info.outer_step, x);
    let mut state = candle_gen::driver::DriverRunState::new();
    let mut hooks = candle_gen::driver::StepHooks::new(on_progress);
    hooks.on_observe = Some(&mut observe);
    hooks.on_post_step = Some(&mut post_step_hook);
    let out = candle_gen::run_candle_driver_slices(
        &driver,
        slices,
        gen_core::BoundaryState::XSigma(latents),
        steps.len(),
        0,
        cancel,
        None,
        &mut state,
        &mut hooks,
        |_phase, boundary, _state| Ok(boundary),
    )?;
    Ok(match out {
        gen_core::BoundaryState::XSigma(x)
        | gen_core::BoundaryState::CleanEstimate { latent: x, .. }
        | gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
    })
}

/// Run the InstantID denoise with CFG and **multiple** ControlNet branches whose residuals are summed
/// (the diffusers `MultiControlNetModel` rule) before injection — the engine for InstantID pose mode
/// (`controls = [IdentityNet(kps), OpenPose(skeleton)]`). A single-element `controls` is bit-identical
/// to [`denoise_ip_control`]; an empty `controls` runs plain IP (or, with the IP context cleared, plain
/// SDXL).
///
/// `steps` is the `(t, t_prev)` schedule ([`EulerAncestralSampler::timesteps`]); `controlnet_encoder` is
/// the cross-attention conditioning every branch shares (the face tokens for InstantID — the vendored
/// pipeline passes the same `prompt_image_emb` to every sub-ControlNet). The face IP tokens are NOT a
/// parameter: they are already set on `d.unet` (the precondition above). Progress is emitted per step;
/// `cancel` is checked between steps; the ancestral noise comes from `rng`.
#[allow(clippy::too_many_arguments)]
pub fn denoise_ip_multi_control(
    d: &Denoiser,
    latents: Tensor,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    cfg: f64,
    steps: &[(f64, f64)],
    rng: &mut StdRng,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &gen_core::PreviewSink,
    controls: &[ControlContext],
    controlnet_encoder: &Tensor,
) -> Result<Tensor> {
    denoise_ip_multi_control_nag(
        d,
        latents,
        conditioning,
        pooled,
        time_ids,
        cfg,
        steps,
        rng,
        cancel,
        on_progress,
        preview,
        controls,
        controlnet_encoder,
        None,
    )
}

/// [`denoise_ip_multi_control`] with the NAG negative text bound on the UNet's text
/// cross-attention ([`crate::NagText`]). NAG runs with CFG off (`cfg <= 1.0`): `conditioning`,
/// `pooled`, `time_ids` and each control are the single positive row. The IP tokens and the
/// ControlNets stay unguided.
#[allow(clippy::too_many_arguments)]
pub fn denoise_ip_multi_control_nag(
    d: &Denoiser,
    latents: Tensor,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    cfg: f64,
    steps: &[(f64, f64)],
    rng: &mut StdRng,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &gen_core::PreviewSink,
    controls: &[ControlContext],
    controlnet_encoder: &Tensor,
    nag: Option<&crate::NagText>,
) -> Result<Tensor> {
    denoise_ancestral_core(
        d,
        latents,
        conditioning,
        pooled,
        time_ids,
        cfg,
        steps,
        rng,
        cancel,
        on_progress,
        preview,
        controls,
        controlnet_encoder,
        "sdxl/denoise/cfg_on",
        nag,
        || {},
        |_step, x| Ok(x),
    )
}

/// NAG replaces classifier-free guidance; the uncond row it would need is not built.
fn refuse_nag_with_cfg(nag: Option<&crate::NagText>, cfg_on: bool) -> Result<()> {
    if nag.is_some() && cfg_on {
        return Err(CandleError::Unsupported(
            "sdxl: NAG requires CFG off (guidance 1.0)".into(),
        ));
    }
    Ok(())
}

/// Run the InstantID denoise with CFG and a **single** ControlNet branch (the IdentityNet on the kps
/// image) — the non-pose InstantID path. A thin wrapper over [`denoise_ip_multi_control`].
#[allow(clippy::too_many_arguments)]
pub fn denoise_ip_control(
    d: &Denoiser,
    latents: Tensor,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    cfg: f64,
    steps: &[(f64, f64)],
    rng: &mut StdRng,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &gen_core::PreviewSink,
    control: &ControlContext,
    controlnet_encoder: &Tensor,
) -> Result<Tensor> {
    denoise_ip_multi_control(
        d,
        latents,
        conditioning,
        pooled,
        time_ids,
        cfg,
        steps,
        rng,
        cancel,
        on_progress,
        preview,
        std::slice::from_ref(control),
        controlnet_encoder,
    )
}

/// Curated unified-sampler **conditioned** denoise (epic 7114, sc-7297) — the **additive** k-diffusion
/// alternative to InstantID's bespoke ancestral default and Kolors' bespoke leading-Euler default, the
/// candle twin of `mlx-gen-sdxl::denoise_curated`. Drives any curated `gen_core::sampling::Solver`
/// (`euler` / `euler_ancestral` / `heun` / `dpmpp_2m` / `dpmpp_sde` / `uni_pc` / `lcm` / `ddim`) over a
/// [`DiscreteModelSampling`] (ε-prediction) + a resolved σ schedule through the shared
/// [`candle_gen::run_curated_sampler`], threading the SAME dual conditioning the bespoke loops carry:
/// the summed ControlNet residuals (`controls`, the MultiControlNet rule) + the decoupled IP branch.
///
/// **The IP face/image tokens are NOT a parameter** — like [`denoise_ip_multi_control`], they are
/// preconditioned on `unet` ([`UNet2DConditionModel::set_ip_context`], set once before this call; inert
/// when cleared). The loop runs [`UNet2DConditionModel::forward_instantid`], which picks up whatever IP
/// context is set, so one function serves ControlNet-only, IP-only, dual (InstantID), and plain modes.
///
/// The latents live in raw k-diffusion VE σ-space (`x = ε·σ_max` at the start — built by the caller);
/// the UNet input is `x/√(σ²+1)` (`DiscreteModelSampling::input_scale`), cast to `dtype` (f16 for
/// InstantID, f32 for Kolors) inside the predict closure. The conditioning `timestep` is the nearest
/// training index (`DiscreteModelSampling::timestep`) — ComfyUI's behaviour for a discrete model under
/// a curated solver. The output is returned in `dtype`, ready for the caller's decode.
///
/// `conditioning` / `pooled` / `time_ids` / `controlnet_encoder` are already **CFG-batched** by the
/// caller (`[uncond, cond]`, the candle convention), as is each `ControlContext::cond_embed`; only the
/// single-row σ-space latent is CFG-replicated here. `controlnet_encoder` is the cross-attention
/// conditioning every branch shares (the face tokens for InstantID; the ControlNet's own text
/// projection for Kolors) — unused when `controls` is empty (`control_encoder=None` in mlx terms).
///
/// N1: selected only when the request names a curated sampler/scheduler; the bespoke ancestral /
/// leading-Euler defaults stay byte-exact (never entered here). Cancellation + progress route through
/// the driver's `denoise` callback; the ancestral / dpmpp_sde noise comes from the seeded `seed`.
#[allow(clippy::too_many_arguments)]
pub fn denoise_curated(
    unet: &UNet2DConditionModel,
    sampler_name: Option<&str>,
    ms: &DiscreteModelSampling,
    sigmas: &[f32],
    latents: Tensor,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    cfg: f64,
    dtype: DType,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&candle_gen::preview::PreviewHook<'_>>,
    controls: &[ControlContext],
    controlnet_encoder: &Tensor,
) -> Result<Tensor> {
    denoise_curated_nag(
        unet,
        sampler_name,
        ms,
        sigmas,
        latents,
        conditioning,
        pooled,
        time_ids,
        cfg,
        dtype,
        seed,
        cancel,
        on_progress,
        preview,
        controls,
        controlnet_encoder,
        None,
    )
}

/// [`denoise_curated`] with the NAG negative text bound on the UNet's text cross-attention
/// ([`crate::NagText`]); see [`denoise_ip_multi_control_nag`].
#[allow(clippy::too_many_arguments)]
pub fn denoise_curated_nag(
    unet: &UNet2DConditionModel,
    sampler_name: Option<&str>,
    ms: &DiscreteModelSampling,
    sigmas: &[f32],
    latents: Tensor,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    cfg: f64,
    dtype: DType,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&candle_gen::preview::PreviewHook<'_>>,
    controls: &[ControlContext],
    controlnet_encoder: &Tensor,
    nag: Option<&crate::NagText>,
) -> Result<Tensor> {
    let cfg = candle_gen::execution::f64_policy("sdxl/consumed_cfg", cfg);
    for control in controls {
        candle_gen::execution::f64_policy("sdxl/control_scale", control.scale);
    }
    let cfg_on = cfg > 1.0;
    candle_gen::execution::policy("sdxl/denoise/cfg_on", format!("{cfg_on:?}").into());
    refuse_nag_with_cfg(nag, cfg_on)?;
    let out = candle_gen::run_curated_sampler(
        sampler_name,
        ms,
        sigmas,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        |x_in, timestep| -> Result<Tensor> {
            // `x_in` is the `1/√(σ²+1)`-scaled latent (f32 from the solver); cast to the UNet compute
            // dtype, then CFG-batch the single row to [uncond, cond].
            let x = x_in.to_dtype(dtype)?;
            let evaluate = |row: Option<usize>| -> Result<Tensor> {
                let select_row = |tensor: &Tensor| -> Result<Tensor> {
                    match row {
                        Some(row) => Ok(tensor.narrow(0, row, 1)?.contiguous()?),
                        None => Ok(tensor.clone()),
                    }
                };
                let conditioning = select_row(conditioning)?;
                let pooled = select_row(pooled)?;
                let time_ids = select_row(time_ids)?;
                let controlnet_encoder = select_row(controlnet_encoder)?;
                let x_unet = if cfg_on && row.is_none() {
                    Tensor::cat(&[&x, &x], 0)?
                } else {
                    x.clone()
                };
                let t = timestep as f64;

                // Sum each branch's (already `scale`'d) residuals — the MultiControlNet rule. One branch ⇒
                // the single residual; zero ⇒ `None` (no injection). All branches share `controlnet_encoder`.
                let mut combined: Option<ControlResiduals> = None;
                for cc in controls {
                    let cond_embed = select_row(&cc.cond_embed)?;
                    let res = cc.controlnet.forward(
                        &x_unet,
                        &cond_embed,
                        t,
                        &controlnet_encoder,
                        &pooled,
                        &time_ids,
                        cc.scale,
                    )?;
                    combined = Some(match combined {
                        None => res,
                        Some(prev) => prev.add(&res)?,
                    });
                }

                // The micro-conditioning forward + the decoupled IP branch (from the set context) + the
                // (summed) control residuals.
                let eps = match &combined {
                    Some(r) => unet.forward_instantid_nag(
                        &x_unet,
                        t,
                        &conditioning,
                        &pooled,
                        &time_ids,
                        Some(r.down.as_slice()),
                        Some(&r.mid),
                        nag,
                    )?,
                    None => unet.forward_instantid_nag(
                        &x_unet,
                        t,
                        &conditioning,
                        &pooled,
                        &time_ids,
                        None,
                        None,
                        nag,
                    )?,
                };

                Ok(eps)
            };
            let sequential = cfg_on && crate::sequential_cfg_enabled();
            let eps = if sequential {
                let uncond = evaluate(Some(0))?;
                candle_gen::residency::check_cancel(cancel)?;
                let cond = evaluate(Some(1))?;
                gen_core::guidance::cfg(&candle_gen::CandleLatentOps, &cond, &uncond, cfg as f32)?
            } else {
                evaluate(None)?
            };

            // CFG combine: row 0 = uncond, row 1 = cond (the candle convention, `PIPE-8`). Raw ε
            // in f32 so the `DiscreteModelSampling` x0 recombine + solver math stay f32.
            let eps = if cfg_on && !sequential {
                let chunks = eps.chunk(2, 0)?;
                let (uncond, cond) = (&chunks[0], &chunks[1]);
                gen_core::guidance::cfg(&candle_gen::CandleLatentOps, cond, uncond, cfg as f32)?
            } else {
                eps
            };
            Ok(eps.to_dtype(DType::F32)?)
        },
    )?;
    // Return in the compute dtype, ready for the caller's decode (matches the bespoke loops' latents).
    Ok(out.to_dtype(dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unet::{BlockConfig, ControlNetConfig, UNet2DConditionModelConfig};
    use candle_core::Device;
    use candle_nn::{VarBuilder, VarMap};
    use rand::SeedableRng;

    /// A tiny SDXL-shaped UNet config: one basic + one cross-attn down block, cross-attn mid, mirrored
    /// up. Cross-attns: down1 (1) + mid (1) + up0 (2) = 4 (so the IP install consumes 4 pairs). Same
    /// shape the 2c `forward_instantid` test uses, so the InstantID forward is well-exercised here.
    fn unet_cfg() -> UNet2DConditionModelConfig {
        UNet2DConditionModelConfig {
            center_input_sample: false,
            flip_sin_to_cos: true,
            freq_shift: 0.,
            blocks: vec![
                BlockConfig {
                    out_channels: 32,
                    use_cross_attn: None,
                    attention_head_dim: 8,
                },
                BlockConfig {
                    out_channels: 64,
                    use_cross_attn: Some(1),
                    attention_head_dim: 8,
                },
            ],
            layers_per_block: 1,
            downsample_padding: 1,
            mid_block_scale_factor: 1.,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            cross_attention_dim: 16,
            use_linear_projection: false,
        }
    }

    /// addition_time_embed_dim = 8, projection_input_dim = pooled(16) + time_ids_len(2)·8 = 32.
    const ADD_TIME_DIM: usize = 8;
    const PROJ_DIM: usize = 32;
    const CROSS_DIM: usize = 16;

    /// Build a tiny InstantID UNet (add_embedding loaded, 4 IP K/V pairs installed). Returns it ready
    /// for `set_ip_context`.
    fn build_unet(vb: VarBuilder, dev: &Device) -> UNet2DConditionModel {
        let mut unet = UNet2DConditionModel::new(vb.clone(), 4, 4, false, unet_cfg())
            .unwrap()
            .with_add_embedding(vb, ADD_TIME_DIM, PROJ_DIM)
            .unwrap();
        // inner = 64 for every cross-attn in this config (all blocks at 64 channels); K/V map
        // cross_attention_dim(16) → inner(64).
        let pair = || {
            (
                Tensor::randn(0f32, 1f32, (64, CROSS_DIM), dev).unwrap(),
                Tensor::randn(0f32, 1f32, (64, CROSS_DIM), dev).unwrap(),
            )
        };
        unet.install_ip_adapter(vec![pair(), pair(), pair(), pair()])
            .unwrap();
        unet
    }

    /// CFG-batched ([uncond, cond]) conditioning for a `latent`-sized render: text `[2, S, 16]`, pooled
    /// `[2, 16]`, time_ids `[2, 6→2]`, IP tokens `[2, 3, 16]`.
    struct Cond {
        text: Tensor,
        pooled: Tensor,
        time_ids: Tensor,
        ip_tokens: Tensor,
    }
    fn cond(dev: &Device) -> Cond {
        Cond {
            text: Tensor::randn(0f32, 1f32, (2, 5, CROSS_DIM), dev).unwrap(),
            pooled: Tensor::randn(0f32, 1f32, (2, CROSS_DIM), dev).unwrap(),
            time_ids: Tensor::randn(0f32, 1f32, (2, 2), dev).unwrap(),
            ip_tokens: Tensor::randn(0f32, 1f32, (2, 3, CROSS_DIM), dev).unwrap(),
        }
    }

    fn finite(t: &Tensor) -> bool {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    }
    fn vals(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// `text_time_ids` lays out `[512,512,0,0,512,512]` per row at the requested dtype/shape.
    #[test]
    fn text_time_ids_layout() {
        let dev = Device::Cpu;
        let t = text_time_ids(2, &dev, DType::F32).unwrap();
        assert_eq!(t.dims(), &[2, 6]);
        let v = vals(&t);
        assert_eq!(&v[..6], &[512., 512., 0., 0., 512., 512.]);
        assert_eq!(&v[6..], &[512., 512., 0., 0., 512., 512.]);
    }

    /// `seeded_prior` shape = `[1, 4, h/8, w/8]`, finite, and the SAME seed reproduces it bit-for-bit
    /// (the launch-portable determinism) while a different seed changes it.
    #[test]
    fn seeded_prior_shape_and_determinism() {
        let dev = Device::Cpu;
        let s = EulerAncestralSampler::sdxl();
        let mut r1 = StdRng::seed_from_u64(7);
        let p1 = seeded_prior(&s, &mut r1, 64, 48, &dev, DType::F32).unwrap();
        assert_eq!(p1.dims(), &[1, 4, 6, 8]); // 48/8=6, 64/8=8
        assert!(finite(&p1));
        let mut r2 = StdRng::seed_from_u64(7);
        let p2 = seeded_prior(&s, &mut r2, 64, 48, &dev, DType::F32).unwrap();
        assert_eq!(vals(&p1), vals(&p2));
        let mut r3 = StdRng::seed_from_u64(8);
        let p3 = seeded_prior(&s, &mut r3, 64, 48, &dev, DType::F32).unwrap();
        assert_ne!(vals(&p1), vals(&p3));
    }

    /// `preprocess_control_image`: `[0,255]→[0,1]`, NCHW `[1,3,H,W]`, and a wrong-size image errors.
    #[test]
    fn preprocess_control_normalizes_and_checks_size() {
        let dev = Device::Cpu;
        // 2×1 RGB: (255,255,255), (0,0,0).
        let img = Image {
            width: 2,
            height: 1,
            pixels: vec![255, 255, 255, 0, 0, 0],
        };
        let t = preprocess_control_image(&img, 2, 1, &dev).unwrap();
        assert_eq!(t.dims(), &[1, 3, 1, 2]);
        // CHW: channel 0 = [px0_r, px1_r] = [1.0, 0.0].
        let v = vals(&t);
        assert_eq!(v[0], 1.0);
        assert_eq!(v[1], 0.0);
        // Mismatched target size errors (no silent stretch).
        assert!(preprocess_control_image(&img, 4, 4, &dev).is_err());
        // Wrong buffer length errors.
        let bad = Image {
            width: 4,
            height: 4,
            pixels: vec![0u8; 8],
        };
        assert!(preprocess_control_image(&bad, 4, 4, &dev).is_err());
    }

    /// The denoise loop (no ControlNet): runs a few ancestral steps on a tiny InstantID UNet, preserves
    /// the latent shape, stays finite, is deterministic for a fixed seed, differs with CFG on vs off,
    /// and honors a pre-cancelled flag.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn denoise_loop_no_control() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut unet = build_unet(vb, &dev);
        let c = cond(&dev);
        unet.set_ip_context(Some(&c.ip_tokens), 0.8).unwrap();

        let sampler = EulerAncestralSampler::sdxl();
        let steps = sampler.timesteps(3, sampler.max_time());
        let d = Denoiser {
            unet: &unet,
            sampler: &sampler,
        };
        let latent0 = Tensor::randn(0f32, 1f32, (1, 4, 8, 8), &dev).unwrap();

        let run = |seed: u64, cfg: f64| -> Tensor {
            let mut rng = StdRng::seed_from_u64(seed);
            let cancel = CancelFlag::new();
            let mut prog = |_p: Progress| {};
            denoise_ip_multi_control(
                &d,
                latent0.clone(),
                &c.text,
                &c.pooled,
                &c.time_ids,
                cfg,
                &steps,
                &mut rng,
                &cancel,
                &mut prog,
                &gen_core::PreviewSink::default(),
                &[],
                &c.text,
            )
            .unwrap()
        };

        let a = run(11, 5.0);
        assert_eq!(a.dims(), &[1, 4, 8, 8]);
        assert!(finite(&a));
        // Determinism: same seed ⇒ identical.
        let b = run(11, 5.0);
        assert_eq!(vals(&a), vals(&b));
        // A different CFG scale (both batched, the real InstantID path) changes the result — the
        // `eps_uncond + cfg·(eps_cond − eps_uncond)` combine is actually applied.
        let strong = run(11, 9.0);
        assert!(vals(&a)
            .iter()
            .zip(vals(&strong).iter())
            .any(|(x, y)| (x - y).abs() > 1e-4));

        // A pre-cancelled flag stops before any step.
        let mut rng = StdRng::seed_from_u64(11);
        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut prog = |_p: Progress| {};
        let err = denoise_ip_multi_control(
            &d,
            latent0.clone(),
            &c.text,
            &c.pooled,
            &c.time_ids,
            5.0,
            &steps,
            &mut rng,
            &cancel,
            &mut prog,
            &gen_core::PreviewSink::default(),
            &[],
            &c.text,
        );
        assert!(matches!(err, Err(CandleError::Canceled)));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED denoise::tests::denoise_loop_no_control");
    }

    /// The denoise loop WITH a single ControlNet branch whose geometry matches the UNet (same block
    /// config): the residual injection shapes line up (no error), and a positive `scale` changes the
    /// output vs `scale = 0` (the residuals actually reach the UNet). This is the CPU guard for the
    /// ControlNet→UNet residual integration before the GPU/real-weight validation (phase 5).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn denoise_loop_with_controlnet() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut unet = build_unet(vb.clone(), &dev);
        let c = cond(&dev);
        unet.set_ip_context(Some(&c.ip_tokens), 0.8).unwrap();

        // ControlNet over the SAME tiny UNet geometry, so its down residuals match the UNet's skips
        // 1:1. cond_block_out_channels length 4 ⇒ 3 stride-2 ⇒ 8× downsample (control 64² → latent 8²).
        let cn_cfg = ControlNetConfig {
            unet: unet_cfg(),
            addition_time_embed_dim: ADD_TIME_DIM,
            projection_class_embeddings_input_dim: PROJ_DIM,
            conditioning_channels: 3,
            cond_block_out_channels: vec![4, 8, 16, 32],
        };
        let cn = ControlNet::new(vb, &cn_cfg).unwrap();
        // A control image at the render size (64² for the 8² latent), CFG-batched (batch 2) to match
        // the CFG UNet input — the same kps control on both the uncond and cond rows.
        let control = Tensor::randn(0f32, 1f32, (2, 3, 64, 64), &dev).unwrap();
        let cond_embed = cn.embed_cond(&control).unwrap();

        let sampler = EulerAncestralSampler::sdxl();
        let steps = sampler.timesteps(2, sampler.max_time());
        let d = Denoiser {
            unet: &unet,
            sampler: &sampler,
        };
        let latent0 = Tensor::randn(0f32, 1f32, (1, 4, 8, 8), &dev).unwrap();

        let run = |scale: f64| -> Tensor {
            let cc = ControlContext {
                controlnet: &cn,
                cond_embed: cond_embed.clone(),
                scale,
            };
            let mut rng = StdRng::seed_from_u64(3);
            let cancel = CancelFlag::new();
            let mut prog = |_p: Progress| {};
            denoise_ip_control(
                &d,
                latent0.clone(),
                &c.text,
                &c.pooled,
                &c.time_ids,
                5.0,
                &steps,
                &mut rng,
                &cancel,
                &mut prog,
                &gen_core::PreviewSink::default(),
                &cc,
                &c.text, // the face tokens are the ControlNet cross-attn conditioning
            )
            .unwrap()
        };

        let active = run(0.9);
        assert_eq!(active.dims(), &[1, 4, 8, 8]);
        assert!(finite(&active));
        // scale = 0 ⇒ the zero-conv-scaled residuals vanish ⇒ the control has no effect.
        let inactive = run(0.0);
        assert!(
            vals(&active)
                .iter()
                .zip(vals(&inactive).iter())
                .any(|(x, y)| (x - y).abs() > 1e-4),
            "a positive ControlNet scale must change the denoise output"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED denoise::tests::denoise_loop_with_controlnet");
    }

    /// The curated conditioned denoise (sc-7297): drive a `DiscreteModelSampling` over a tiny σ schedule
    /// with a single ControlNet branch + the set IP context. Preserves the latent shape, stays finite,
    /// is deterministic for a fixed seed, and a positive ControlNet scale changes the output vs `0`
    /// (the residuals reach the UNet through the curated path too). The CPU guard for the
    /// `run_curated_sampler` wiring before the GPU/real-weight smoke (phase 5).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn denoise_curated_loop_with_controlnet() {
        use candle_gen::gen_core::sampling::{AlphaSchedule, DiscreteModelSampling};

        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut unet = build_unet(vb.clone(), &dev);
        let c = cond(&dev);
        unet.set_ip_context(Some(&c.ip_tokens), 0.8).unwrap();

        let cn_cfg = ControlNetConfig {
            unet: unet_cfg(),
            addition_time_embed_dim: ADD_TIME_DIM,
            projection_class_embeddings_input_dim: PROJ_DIM,
            conditioning_channels: 3,
            cond_block_out_channels: vec![4, 8, 16, 32],
        };
        let cn = ControlNet::new(vb, &cn_cfg).unwrap();
        let control = Tensor::randn(0f32, 1f32, (2, 3, 64, 64), &dev).unwrap();
        let cond_embed = cn.embed_cond(&control).unwrap();

        // A short discrete σ schedule (trailing 0) over the SDXL ε contract.
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.5, 0.0];
        // VE σ-space prior: unit noise · σ_max.
        let prior =
            (Tensor::randn(0f32, 1f32, (1, 4, 8, 8), &dev).unwrap() * sigmas[0] as f64).unwrap();

        let run = |scale: f64| -> Tensor {
            let cc = ControlContext {
                controlnet: &cn,
                cond_embed: cond_embed.clone(),
                scale,
            };
            let cancel = CancelFlag::new();
            let mut prog = |_p: Progress| {};
            denoise_curated(
                &unet,
                Some("euler"),
                &ms,
                &sigmas,
                prior.clone(),
                &c.text,
                &c.pooled,
                &c.time_ids,
                5.0,
                DType::F32,
                3,
                &cancel,
                &mut prog,
                None,
                std::slice::from_ref(&cc),
                &c.text, // the face/control cross-attn conditioning
            )
            .unwrap()
        };

        let active = run(0.9);
        assert_eq!(active.dims(), &[1, 4, 8, 8]);
        assert!(finite(&active));
        // Determinism: same seed ⇒ identical.
        assert_eq!(vals(&active), vals(&run(0.9)));
        // scale = 0 ⇒ the zero-conv-scaled residuals vanish ⇒ the control has no effect.
        let inactive = run(0.0);
        assert!(
            vals(&active)
                .iter()
                .zip(vals(&inactive).iter())
                .any(|(x, y)| (x - y).abs() > 1e-4),
            "a positive ControlNet scale must change the curated denoise output"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED denoise::tests::denoise_curated_loop_with_controlnet"
        );
    }

    /// A pre-cancelled flag stops the curated denoise before any model eval (the driver bridges
    /// `gen_core::Error::Canceled` ⇄ `CandleError::Canceled`).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn denoise_curated_honors_cancel() {
        use candle_gen::gen_core::sampling::{AlphaSchedule, DiscreteModelSampling};

        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut unet = build_unet(vb, &dev);
        let c = cond(&dev);
        unet.set_ip_context(Some(&c.ip_tokens), 0.8).unwrap();

        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 0.0];
        let prior = Tensor::randn(0f32, 1f32, (1, 4, 8, 8), &dev).unwrap();
        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut prog = |_p: Progress| {};
        let err = denoise_curated(
            &unet,
            Some("euler"),
            &ms,
            &sigmas,
            prior,
            &c.text,
            &c.pooled,
            &c.time_ids,
            5.0,
            DType::F32,
            3,
            &cancel,
            &mut prog,
            None,
            &[],
            &c.text,
        );
        assert!(matches!(err, Err(CandleError::Canceled)));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED denoise::tests::denoise_curated_honors_cancel");
    }

    #[test]
    fn sdxl_ancestral_driver_passes_tier0_conformance_without_weights() {
        use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        struct FakeLinearForward;
        impl SdxlAncestralForward for FakeLinearForward {
            fn predict_eps(
                &self,
                x_t: &Tensor,
                timestep: f64,
                step_index: usize,
            ) -> Result<Tensor> {
                let scale = 0.05 + 0.0001 * timestep + 0.01 * (step_index as f64);
                Ok(x_t.affine(scale, 0.0)?)
            }
        }

        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 6,
            split_at: 3,
            seed: 42,
            base_geometry: (1024, 1024),
            alt_geometry: (512, 512),
            make_driver: || {
                let sampler = EulerAncestralSampler::sdxl();
                let steps = sampler.timesteps(6, sampler.max_time());
                Box::new(SdxlAncestralDriver::with_owned_seeded_trajectory(
                    "sdxl_candle_ancestral_tier0",
                    sampler,
                    steps,
                    FakeLinearForward,
                    42,
                ))
            },
            make_initial: || {
                Tensor::from_vec(vec![0.5f32, -0.25, 0.75, -0.1], (1, 4, 1, 1), &Device::Cpu)
                    .unwrap()
            },
            latents_equal: |a, b| {
                a.flatten_all().unwrap().to_vec1::<f32>().unwrap()
                    == b.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            },
        })
        .expect("SdxlAncestralDriver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_carry_refusal_or_support);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_boundary_estimate_readonly_or_refusal);
        assert!(report.verified_renoise_and_resample_guards);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn decode_tiling_qualifies_kl2d_sdxl_domain_and_fails_closed_instead_of_clamping() {
        let disabled = gen_core::GenerationMemory {
            tile_vae_decode: false,
            decode_tile_edge: Some(128),
            decode_overlap: Some(64),
            ..Default::default()
        };
        assert!(decode_tiling(Some(disabled)).unwrap().is_none());

        for edge in [512_u32, 256] {
            let valid = gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(edge),
                decode_overlap: Some(64),
                ..Default::default()
            };
            let tiling = decode_tiling(Some(valid)).unwrap().unwrap();
            let spatial = tiling.spatial.expect("spatial tiling");
            assert_eq!(spatial.tile_px, edge as i32);
            assert_eq!(spatial.overlap_px, 64);
            assert!(tiling.temporal.is_none());
        }

        for (edge, overlap) in [
            (Some(128), Some(64)),
            (Some(515), Some(64)),
            (Some(512), Some(32)),
            (Some(512), Some(512)),
        ] {
            let bad = gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: edge,
                decode_overlap: overlap,
                ..Default::default()
            };
            assert!(
                matches!(decode_tiling(Some(bad)), Err(CandleError::Unsupported(_))),
                "out-of-domain decode tiling ({edge:?}/{overlap:?}) must fail closed rather than clamp"
            );
        }
    }
}
