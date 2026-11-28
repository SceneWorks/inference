//! The candle Z-Image **txt2img** pipeline (sc-3693) — the `candle-transformers` `z_image`
//! reference model (Qwen3 text encoder → DiT transformer → AutoencoderKL VAE, flow-match Euler)
//! driven through the backend-neutral [`gen_core::Generator`] contract, parity-matched to the
//! macOS `mlx-gen-z-image` provider.
//!
//! What this wires, and the deliberate parity choices (all grounded in the mlx provider's
//! `model.rs`/`pipeline.rs` and Z-Image's `scheduler_config.json`):
//!
//! - **Components**: the shared `ZImageTextEncoder`
//!   (Qwen3, hidden 2560, 36 layers; returns the second-to-last hidden state, no final norm),
//!   `ZImageTransformer2DModel` (the DiT, 16-channel latent, patch 2), and `AutoEncoderKL`
//!   (diffusers VAE, /8 spatial, scaling 0.3611 / shift 0.1159 applied **inside** `decode`). Loaded
//!   at **bf16** — Z-Image is a bf16 model (unlike the fp16 SDXL family), and candle's CUDA backend
//!   runs bf16 natively.
//! - **Prompt → cap_feats**: the Qwen chat-template wrapping + host-vec tokenization come from
//!   gen-core's [`TextTokenizer`] with [`ChatTemplate::QwenInstruct`] — the *exact* template the mlx
//!   provider uses ([`crate`] docs). This is the epic-3692 "carries over via gen-core" reuse: the
//!   parity-critical template is written once in gen-core, not re-derived here. The encoder output is
//!   padded to the DiT's `SEQ_MULTI_OF` with an attention mask by the reference `prepare_inputs`.
//! - **Distilled schedule (no CFG)**: Z-Image-Turbo is guidance-distilled — a fixed **4-step**
//!   flow-match Euler schedule, no classifier-free guidance and no negative prompt. The DiT is fed
//!   the **1−σ** timestep convention and its predicted velocity is **negated** before the Euler step
//!   (Z-Image sign convention). The scheduler is driven exactly as candle's own `z_image` example —
//!   `set_timesteps(steps, Some(mu))` — which under the `z_image_turbo` config keeps the σ schedule
//!   consistent with the DiT timestep (the `None`/static-shift path desyncs them and speckles; see
//!   [`Pipeline::render`]).
//! - **Deterministic seeding (sc-3673 parity)**: initial latent noise is drawn from a
//!   fixed-algorithm CPU RNG (`StdRng`, ChaCha) seeded by `seed` and moved to the device — NOT
//!   candle's CUDA `Tensor::randn`, whose seed→noise mapping is not launch-portable. The flow-match
//!   Euler step is non-stochastic, so the whole generation is a pure function of `(seed, request)` —
//!   which is what the gen-core-testkit seed-determinism check (sc-4481) requires.
//! - **CLI/PNG/sidecar removed**: progress is `on_progress(Progress::Step/Decoding)`, cancellation is
//!   `req.cancel` → typed [`gen_core::Error::Canceled`], and each image is returned as a
//!   `gen_core::Image` (RGB8) — the worker owns asset writes.
//!
//! **Packed Q4/Q8 tiers (sc-9408, sc-9089 umbrella).** [`Pipeline::load_components`] auto-detects a
//! pre-quantized MLX-packed tier (`SceneWorks/z-image-turbo-mlx`) by the `quantization` block in a
//! component's `config.json` ([`Pipeline::component_is_packed`]) and loads the TE + DiT + VAE **straight
//! from the packed parts** through the shared [`candle_gen::quant`] packed-detect (the vendored
//! [`crate::dit`] / [`crate::text_encoder`] models) — no dense bf16 CPU staging. A dense
//! `Tongyi-MAI/Z-Image-Turbo` snapshot uses the dense projections. The parity proofs compare the
//! encoder and both DiT execution policies against the pinned Candle reference. On-the-fly quant of a
//! *dense* tier is still
//! not done (only the pre-packed tier is a quantized path). Component caching across calls is handled by
//! the generator's `components` cache.

#[cfg(test)]
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::weight_plan::{NoopLifecycleHooks, WeightPlanReceipt};
use candle_gen::gen_core::{
    self, AdapterSpec, CancelFlag, Conditioning, GenerationRequest, Image, LoadPhase, PidWeights,
    PreparedFilePins, Progress, Quant, WeightsSource,
};
// Shared per-image batch seed (`base + index`) — one home in `candle-gen` (sc-9043 / F-059).
use candle_gen::{CandleError, Result};
use candle_gen_pid::{PidDecoder, PidEngine};

/// The PiD backbone (latent-space) tag for Z-Image (epic 7840 / sc-7853). Z-Image ships the FLUX.1
/// 16-ch VAE, so it aliases the `flux` latent space — resolved via the `zimage-turbo` tag (which the
/// PiD registry maps onto the shared `flux` student; no dedicated zimage checkpoint exists).
const PID_BACKBONE: &str = "zimage-turbo";
use candle_transformers::models::z_image::preprocess::prepare_inputs;
use candle_transformers::models::z_image::scheduler::{
    calculate_shift, FlowMatchEulerDiscreteScheduler, SchedulerConfig, BASE_IMAGE_SEQ_LEN,
    BASE_SHIFT, MAX_IMAGE_SEQ_LEN, MAX_SHIFT,
};
use candle_transformers::models::z_image::transformer::Config as DitConfig;
use candle_transformers::models::z_image::vae::{AutoEncoderKL, Encoder as VaeEncoder, VaeConfig};

use gen_core_tokenizer::TextTokenizer;

use crate::common::{self, ResizePolicy};
use crate::dit::PreparedConditioning as PreparedDiT;
pub(crate) use crate::dit::ZImageTransformer2DModel as DiT;
use crate::text_encoder::{TextEncoderConfig, ZImageTextEncoder};

/// Read a component's packed descriptor without constructing a pipeline. Registry admission and
/// lazy generators use this same source of truth as component loading, so a tier-specific snapshot
/// cannot be mislabeled from `LoadSpec::quantize` (which Z-Image deliberately forbids).
pub(crate) fn packed_config_at(
    root: &Path,
    sub: &str,
) -> Result<Option<candle_gen::quant::PackedConfig>> {
    let path = root.join(sub).join("config.json");
    let text = match candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(&path),
"crates/media/candle-gen/candle-gen-z-image/src/pipeline.rs::packed_config_at::std::fs::read_to_string@6340",
ArtifactInput,
&path,
|__model_input_path| std::fs::read_to_string(__model_input_path)
) {
        Ok(text) => text,
        Err(ref error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(CandleError::Msg(format!(
                "z-image: read {}: {error}",
                path.display()
            )))
        }
    };
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
        CandleError::Msg(format!(
            "z-image: parse {} (corrupt snapshot?): {error}",
            path.display()
        ))
    })?;
    Ok(candle_gen::quant::PackedConfig::from_config(&value))
}

pub(crate) type TextEnc = ZImageTextEncoder;

/// Z-Image-Turbo is guidance-distilled to a fixed 4-step schedule; used when a request omits
/// `steps`. Matches `mlx-gen-z-image`'s `DEFAULT_STEPS`.
pub(crate) const DEFAULT_STEPS: usize = 4;

/// The constrained-rung attention score budget for the sequential packed tier: 64 Mi elements. At 1024²
/// the normal 1e9-element i32-overflow guard is still a single pass; this lower quality-preserving
/// budget chunks independent query rows and releases roughly a gigabyte of transient CUDA storage.
///
/// **Derived, not declared** (SC-15796). The value is
/// [`candle_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET`], the shared rung-3 operating point that
/// this backend (SC-15256) and MLX (SC-15615) measured independently and both landed on; it used to be
/// written out once per backend with nothing tying the two together. The `as usize` is only the width
/// candle's `budget: usize` kernels take — gen-core owns the number.
const CONSTRAINED_ATTN_SCORES_BUDGET: usize =
    candle_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET as usize;

fn request_attention_plan(req: &GenerationRequest, max_score_elements: usize) -> AttentionPlan<'_> {
    request_attention_plan_with_cancel(&req.cancel, max_score_elements)
}

fn request_attention_plan_with_cancel(
    cancel: &CancelFlag,
    max_score_elements: usize,
) -> AttentionPlan<'_> {
    AttentionPlan::budgeted(AttentionBudget::from_score_elements(
        max_score_elements as u64,
        false,
    ))
    .with_cancel(cancel)
}

/// Evaluate the Z-Image DiT velocity at timestep `t` (`1 - sigma`) with optional classifier-free
/// guidance and Perturbed-Attention Guidance (PAG). Keeping this shared between `render`,
/// `render_base`, and the sequential variants guarantees identical CFG/PAG combination ordering and
/// zero extra passes when PAG is inactive or zero-scaled at the current step.
#[allow(clippy::too_many_arguments)]
fn predict_cfg_and_pag(
    device: &Device,
    transformer: &DiT,
    latents: &Tensor,
    t: f32,
    dit_prepared: &PreparedDiT,
    has_unconditional_conditioning: bool,
    uncond_prepared: Option<&PreparedDiT>,
    guidance: f32,
    pag: Option<&gen_core::PagResolved>,
    step_idx: usize,
    total_steps: usize,
    cancel: &CancelFlag,
    attention_budget: usize,
    transformer_window: usize,
) -> Result<Tensor> {
    let t_tensor = Tensor::from_vec(vec![t], (1,), device)?;
    let evaluate = |prepared: &PreparedDiT, pag| -> Result<Tensor> {
        let raw = transformer.forward_prepared_with_memory_and_pag(
            latents,
            &t_tensor,
            prepared,
            request_attention_plan_with_cancel(cancel, attention_budget),
            transformer_window,
            pag,
        )?;
        common::observe_component_output("dit", &raw);
        Ok(raw.neg()?)
    };
    let v_cond = evaluate(dit_prepared, None)?;
    let eps_base = match (has_unconditional_conditioning, uncond_prepared) {
        (true, Some(neg_prepared)) => {
            let v_uncond = evaluate(neg_prepared, None)?;
            let delta = (&v_cond - &v_uncond)?;
            (v_uncond + (delta * guidance as f64)?)?
        }
        (false, None) => v_cond.clone(),
        _ => {
            return Err(CandleError::Msg(
                "z-image: CFG conditioning preparation mismatch".into(),
            ))
        }
    };

    let Some(resolved_pag) = pag else {
        return Ok(eps_base);
    };
    let step_pag_scale = resolved_pag.step_scale(step_idx, total_steps);
    if step_pag_scale <= 0.0 {
        return Ok(eps_base);
    }

    let pag_ctx = common::PagStepContext {
        resolved: resolved_pag,
        step_idx,
        total_steps,
    };
    let v_perturbed = evaluate(dit_prepared, Some(pag_ctx))?;
    Ok(gen_core::guidance::pag_apply(
        &candle_gen::CandleLatentOps,
        &eps_base,
        &v_cond,
        &v_perturbed,
        step_pag_scale,
    )?)
}

fn check_decode(cancel: &CancelFlag) -> Result<()> {
    candle_gen::check_cancel(cancel)
}

/// Base (non-Turbo) Z-Image default steps — undistilled foundation model. The card recommends 28–50;
/// 50 matches the reference `ZImagePipeline` example (`num_inference_steps=50`) and the mlx base
/// provider (`mlx-gen-z-image::model_base::DEFAULT_STEPS`, sc-8320). Used when a base request omits
/// `steps`.
pub(crate) const BASE_DEFAULT_STEPS: usize = 50;

/// Flow-match time-shift for the **base** Z-Image: `scheduler/scheduler_config.json`
/// (`FlowMatchEulerDiscreteScheduler`, `shift=6.0`, `use_dynamic_shifting=false`) — static,
/// resolution-independent. **This is the sole scheduler delta vs Turbo (3.0).** Mirrors
/// `mlx-gen-z-image::model_base::SCHEDULE_SHIFT`.
pub(crate) const BASE_SCHEDULE_SHIFT: f64 = 6.0;

/// Default CFG scale for the base — the card recommends 3.0–5.0; 4.0 matches the reference
/// `ZImagePipeline` example (`guidance_scale=4`) and the mlx base provider. Used when a base request
/// omits `guidance`.
pub(crate) const BASE_DEFAULT_GUIDANCE: f32 = 4.0;

// The shared Z-Image geometry/tokenizer constants now live in [`crate::common`] (sc-9002 / F-022) —
// re-exported here at their historical `crate::pipeline::…` paths so the trainer's preview-sample path
// (sc-8650) keeps importing them from one place. Single source of truth: [`crate::common`].
pub(crate) use crate::common::{ENC_DTYPE, LATENT_CHANNELS, PATCH_SIZE, SPATIAL_SCALE};

/// img2img start step — the Z-Image "structure-preservation" convention (the fork's `init_time_step`,
/// mirrored from `mlx-gen`'s shared `img2img::init_time_step`): for a reference with `strength` in
/// `(0, 1]`, `max(1, floor(num_steps · strength))`; otherwise `0` (pure txt2img, no reference blend).
/// **Higher strength → later start → fewer denoise steps → output stays CLOSER to the reference** — the
/// inverse of the SDXL knob, matched here so the strength knob behaves identically on the Mac (MLX) and
/// Windows (candle) base lanes. `floor` because Python `int(steps · strength)` truncates toward zero for
/// `s ≥ 0`. Pure function so the cross-backend-parity law is unit-testable without a GPU.
pub(crate) use crate::common::init_time_step;

/// Resolve the single img2img init image + its effective strength from the request's conditioning
/// (sc-8646), mirroring `mlx-gen-z-image::pipeline::resolve_reference`. A per-reference `strength`
/// overrides `req.strength`. The base Z-Image conditions on exactly one init image, so more than one
/// [`Conditioning::Reference`] is an error (multi-image would be `MultiReference`, unadvertised here);
/// non-`Reference` conditioning kinds are already rejected by the capability floor in `validate`.
pub(crate) fn resolve_reference(req: &GenerationRequest) -> Result<Option<(&Image, Option<f32>)>> {
    let mut reference = None;
    for c in &req.conditioning {
        if let Conditioning::Reference { image, strength } = c {
            if reference.is_some() {
                return Err(CandleError::Msg(
                    "z_image: multiple reference images are not supported (single img2img init only)"
                        .into(),
                ));
            }
            reference = Some((image, strength.or(req.strength)));
        }
    }
    if reference.is_some() {
        if req.source_image.is_some() {
            return Err(CandleError::Msg(
                "z_image: specify img2img input via source_image or Conditioning::Reference, not both"
                    .into(),
            ));
        }
        return Ok(reference);
    }
    if let Some(image) = req.source_image.as_ref() {
        return Ok(Some((image, req.strength)));
    }
    Ok(None)
}

/// Resolve the full-pass Z-Image-Turbo sigma schedule for `req` and `steps`.
pub(crate) fn resolve_turbo_sigmas(req: &GenerationRequest, steps: usize) -> Result<Vec<f32>> {
    let lat_h = (req.height / SPATIAL_SCALE) as usize;
    let lat_w = (req.width / SPATIAL_SCALE) as usize;
    let image_seq_len = ((lat_h as u32 / PATCH_SIZE) * (lat_w as u32 / PATCH_SIZE)) as usize;
    let mu = calculate_shift(
        image_seq_len,
        BASE_IMAGE_SEQ_LEN,
        MAX_IMAGE_SEQ_LEN,
        BASE_SHIFT,
        MAX_SHIFT,
    );
    let mut scheduler = FlowMatchEulerDiscreteScheduler::new(SchedulerConfig::z_image_turbo());
    scheduler.set_timesteps(steps, Some(mu));
    let native: Vec<f32> = scheduler.sigmas.iter().map(|&s| s as f32).collect();
    Ok(candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        0.0,
        steps,
        &native,
    )?)
}

/// Resolve the full-pass base Z-Image (`shift = 6.0`) sigma schedule for `req` and `steps`.
pub(crate) fn resolve_base_sigmas(req: &GenerationRequest, steps: usize) -> Result<Vec<f32>> {
    let mut scheduler = FlowMatchEulerDiscreteScheduler::new(base_scheduler_config());
    scheduler.set_timesteps(steps, None);
    let native: Vec<f32> = scheduler.sigmas.iter().map(|&s| s as f32).collect();
    Ok(candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        (BASE_SCHEDULE_SHIFT as f32).ln(),
        steps,
        &native,
    )?)
}

/// The **base** (non-Turbo) Z-Image flow-match scheduler config: `shift = 6.0`,
/// `use_dynamic_shifting = false` (the base model's `scheduler/scheduler_config.json`). Distinct from
/// `SchedulerConfig::z_image_turbo()` (shift 3.0) — the sole scheduler delta the base introduces
/// (sc-8414). Built explicitly because candle-transformers only ships a `z_image_turbo()` constructor.
pub(crate) fn base_scheduler_config() -> SchedulerConfig {
    SchedulerConfig {
        num_train_timesteps: 1000,
        shift: BASE_SCHEDULE_SHIFT,
        use_dynamic_shifting: false,
    }
}

#[derive(Clone)]
enum TextEncoderSource {
    #[cfg(test)]
    Trusted(WeightsSource),
    Validated(Box<gen_core::ValidatedEncoderSource>),
}

impl TextEncoderSource {
    fn read_unchanged<T>(&self, read: impl FnOnce(&WeightsSource) -> Result<T>) -> Result<T> {
        match self {
            #[cfg(test)]
            Self::Trusted(source) => read(source),
            Self::Validated(source) => source
                .read_unchanged(read)
                .map_err(|error| CandleError::Msg(error.to_string())),
        }
    }
}

/// A txt2img pipeline handle: the snapshot `root` + the compute device/dtype (bf16) + any LoRA/LoKr
/// adapters to merge into the DiT at component-load time (sc-5166). Loading the heavy components is
/// done by [`load_components`](Self::load_components) and owned/cached by the generator, mirroring
/// the SDXL provider's lazy split.
pub(crate) struct Pipeline {
    root: PathBuf,
    /// Contract-validated external or snapshot encoder component. `None` is reserved for a fused
    /// ComfyUI checkpoint whose encoder tensors are split from the primary file in memory.
    text_encoder_source: Option<TextEncoderSource>,
    /// Exact base tokenizer identity retained across lazy/request-time component construction.
    tokenizer_source: Option<gen_core::ValidatedTokenizerSource>,
    device: Device,
    dtype: DType,
    /// Caller's requested quantization tier (from `LoadSpec::quantize` or verified snapshot tier),
    /// threaded into `WeightPlan` compilation so tier-integrity enforcement uses caller intent
    /// rather than trusting an artifact's own `config.json`.
    selected_tier: Option<Quant>,
    /// Optional caller-prepared lexical file pins validated during Stage 2 (`PinSeal`).
    prepared_pins: Option<PreparedFilePins>,
    /// Adapters merged into the DiT weights at load. Empty ⇒ the stock mmap build (zero regression).
    adapters: Vec<AdapterSpec>,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), built into the cached
    /// [`Components`] so the PiD engine loads once alongside the base model. `None` ⇒ native VAE decode.
    pid_spec: Option<PidWeights>,
    /// External ComfyUI component sources (epic 10451 Phase 2, sc-10668). `Some` ⇒ `load_components`
    /// builds the DiT/TE/VAE from the in-place ComfyUI files (DiT + VAE key-remapped in memory)
    /// instead of a diffusers snapshot dir. Integer-packed sources and PiD are unavailable; adapters
    /// select the existing adaptable dense DiT.
    comfyui: Option<std::sync::Arc<crate::comfyui::ComfyuiSources>>,
    /// Retained deterministic [`WeightPlanReceipt`]s emitted by every component load through the
    /// 10-stage weight lifecycle (`SW-6992`, `WGT-1`, `WGT-2`).
    weight_plan_receipts: Mutex<Vec<WeightPlanReceipt>>,
}

/// The loaded Z-Image components, `Arc`-shared so the generator can cache them across `generate`
/// calls and cheaply clone them out for a render. All three are resolution-agnostic (the DiT/VAE
/// read fixed configs; latent dims come from the request), so one set serves every request size.
#[derive(Clone)]
pub(crate) struct Components {
    text_encoder: Arc<TextEnc>,
    transformer: Arc<DiT>,
    vae: Arc<AutoEncoderKL>,
    /// Qwen tokenizer, loaded+parsed **once** at component load and reused across every prompt/uncond
    /// encode (sc-8991 / F-011) instead of re-parsing `tokenizer.json` per branch.
    tokenizer: Arc<TextTokenizer>,
    /// Optional NVIDIA PiD super-resolving decoder (epic 7840 / sc-7853); None ⇒ native VAE decode.
    pid: Option<Arc<PidEngine>>,
    /// Typed pre-GPU weight-plan receipts emitted while building this resident component bundle.
    weight_plan_receipts: Vec<WeightPlanReceipt>,
}

impl Components {
    pub(crate) fn weight_plan_receipts(&self) -> &[WeightPlanReceipt] {
        &self.weight_plan_receipts
    }
}

/// The prompt-encode phase kept physically separate on the sequential path. The tokenizer is small,
/// but owning it here gives the phase one unambiguous lifetime and avoids a process cache silently
/// retaining an encoder handle after its embeddings have been materialized.
pub(crate) struct TextPhase {
    pub(crate) text_encoder: TextEnc,
    pub(crate) tokenizer: TextTokenizer,
}

/// Execute the three accelerator-residency phases with explicit scopes. Synchronization happens
/// before every model drop, including error exits, so queued CUDA work cannot outlive the weights it
/// references or race the next phase's allocator reuse.
#[allow(clippy::too_many_arguments)]
fn run_three_stage<Text, Encoded, Renderer, Latents, Decoder, Output>(
    cancel: &CancelFlag,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
    load_text: impl FnOnce() -> Result<Text>,
    encode: impl FnOnce(&Text) -> Result<Encoded>,
    load_renderer: impl FnOnce() -> Result<Renderer>,
    denoise: impl FnOnce(&Renderer, Encoded, &mut dyn FnMut(Progress)) -> Result<Latents>,
    load_decoder: impl FnOnce() -> Result<Decoder>,
    decode: impl FnOnce(&Decoder, Latents, &mut dyn FnMut(Progress)) -> Result<Output>,
) -> Result<Output> {
    candle_gen::check_cancel(cancel)?;
    on_progress(Progress::Loading(LoadPhase::TextEncoder));
    let text = load_text()?;
    let encoded = candle_gen::gen_core::with_prompt_encoding(on_progress, || encode(&text));
    let text_sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    );
    drop(text);
    let encoded = encoded?;
    text_sync?;

    candle_gen::check_cancel(cancel)?;
    on_progress(Progress::Loading(LoadPhase::Renderer));
    let renderer = load_renderer()?;
    let latents = denoise(&renderer, encoded, on_progress);
    let renderer_sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    );
    drop(renderer);
    let latents = latents?;
    renderer_sync?;

    candle_gen::check_cancel(cancel)?;
    // `Renderer` is the stable public heavy-component phase. Emitting it again marks the physically
    // separate VAE load without expanding the exhaustive contract enum.
    on_progress(Progress::Loading(LoadPhase::Renderer));
    let decoder = load_decoder()?;
    let output = decode(&decoder, latents, on_progress);
    let decoder_sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    );
    drop(decoder);
    let output = output?;
    decoder_sync?;
    Ok(output)
}

fn bounded_host_latent_transfer(
    latents: &Tensor,
    cancel: &CancelFlag,
    tile_edge: u32,
    overlap: u32,
) -> Result<(Tensor, usize)> {
    let output_stride = tile_edge.checked_sub(overlap).ok_or_else(|| {
        CandleError::Msg(format!(
            "z-image bounded host decode requires overlap below tile edge, got {tile_edge}/{overlap}"
        ))
    })?;
    let latent_rows_per_transfer = usize::try_from(output_stride / 8).map_err(|_| {
        CandleError::Msg("z-image bounded host decode transfer stride overflowed".into())
    })?;
    if latent_rows_per_transfer == 0 {
        return Err(CandleError::Msg(
            "z-image bounded host decode transfer stride must cover at least one latent row".into(),
        ));
    }
    // Final Z-Image latents are (B,C,F,H,W); axis 2 is the singleton frame dimension and axis 3 is
    // the spatial row dimension that the output-space tile tuple bounds.
    let latent_height = latents.dim(3)?;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < latent_height {
        check_decode(cancel)?;
        let length = latent_rows_per_transfer.min(latent_height - start);
        chunks.push(
            latents
                .narrow(3, start, length)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?,
        );
        start += length;
    }
    let transfer_count = chunks.len();
    let chunk_refs = chunks.iter().collect::<Vec<_>>();
    Ok((Tensor::cat(&chunk_refs, 3)?, transfer_count))
}

impl Pipeline {
    pub(crate) fn observe_adapter_provenance(&self) {
        candle_gen::execution::unobserved_adapters(self.adapters.len(), "Z-Image loaded pipeline");
    }

    /// Build the (light) pipeline handle for the Z-Image snapshot `root` at the given device/dtype,
    /// with `adapters` to merge into the DiT. Does **no** weight I/O — components load lazily via
    /// [`load_components`](Self::load_components).
    #[cfg(test)]
    pub(crate) fn load(
        root: &Path,
        device: &Device,
        dtype: DType,
        adapters: &[AdapterSpec],
        pid_spec: Option<PidWeights>,
    ) -> Self {
        Self {
            root: root.to_path_buf(),
            text_encoder_source: Some(TextEncoderSource::Trusted(WeightsSource::Dir(
                root.join("text_encoder"),
            ))),
            tokenizer_source: None,
            device: device.clone(),
            dtype,
            selected_tier: None,
            prepared_pins: None,
            adapters: adapters.to_vec(),
            pid_spec,
            comfyui: None,
            weight_plan_receipts: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn load_with_text_encoder(
        root: &Path,
        text_encoder_source: gen_core::ValidatedEncoderSource,
        device: &Device,
        dtype: DType,
        adapters: &[AdapterSpec],
        pid_spec: Option<PidWeights>,
    ) -> Self {
        let tokenizer_source = text_encoder_source.tokenizer_source().cloned();
        Self {
            root: root.to_path_buf(),
            text_encoder_source: Some(TextEncoderSource::Validated(Box::new(text_encoder_source))),
            tokenizer_source,
            device: device.clone(),
            dtype,
            selected_tier: None,
            prepared_pins: None,
            adapters: adapters.to_vec(),
            pid_spec,
            comfyui: None,
            weight_plan_receipts: Mutex::new(Vec::new()),
        }
    }

    /// Build the (light) pipeline handle for an in-place **ComfyUI** Z-Image load (sc-10668): the DiT
    /// and VAE are key-remapped from the ComfyUI single-file components in memory and the Qwen3 encoder
    /// loads verbatim, all at first [`load_components`](Self::load_components). `root` is set to the
    /// sources' `tokenizer_dir` so [`common::build_tokenizer`] finds `tokenizer/tokenizer.json`. Does no
    /// weight I/O here. Integer-packed sources remain unavailable; adapters install additively on the
    /// remapped dense DiT, and a PiD overlay follows the retained `pid_spec`.
    pub(crate) fn load_comfyui_with_text_encoder(
        sources: std::sync::Arc<crate::comfyui::ComfyuiSources>,
        text_encoder_source: Option<gen_core::ValidatedEncoderSource>,
        tokenizer_source: gen_core::ValidatedTokenizerSource,
        device: &Device,
        dtype: DType,
        adapters: &[AdapterSpec],
        pid_spec: Option<PidWeights>,
    ) -> Self {
        Self {
            root: sources.tokenizer_dir.clone(),
            text_encoder_source: text_encoder_source
                .map(|source| TextEncoderSource::Validated(Box::new(source))),
            tokenizer_source: Some(tokenizer_source),
            device: device.clone(),
            dtype,
            selected_tier: None,
            prepared_pins: None,
            adapters: adapters.to_vec(),
            pid_spec,
            comfyui: Some(sources),
            weight_plan_receipts: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn with_selected_tier(mut self, selected_tier: Option<Quant>) -> Self {
        self.selected_tier = selected_tier;
        self
    }

    pub(crate) fn with_prepared_pins(mut self, prepared_pins: PreparedFilePins) -> Self {
        self.prepared_pins = Some(prepared_pins);
        self
    }

    pub(crate) fn weight_plan_receipts(&self) -> Vec<WeightPlanReceipt> {
        candle_gen::lock_recover(&self.weight_plan_receipts).clone()
    }

    fn record_receipt(&self, receipt: WeightPlanReceipt) {
        candle_gen::lock_recover(&self.weight_plan_receipts).push(receipt);
    }

    /// Return caller-prepared lexical file pins applicable to `source`.
    ///
    /// For a [`WeightsSource::File`], a prepared pin set is ALWAYS enforced (so an unpinned file
    /// fails closed with `ArtifactSealDrift`). For a [`WeightsSource::Dir`], a prepared pin set is
    /// forwarded whenever it pins members under `dir` (a Dir-only spec with no dir-member pins or
    /// only adapter File pins does not pin directory shards).
    fn pins_for_source(&self, source: &WeightsSource) -> Option<&PreparedFilePins> {
        let pins = self.prepared_pins.as_ref()?;
        if !pins.is_prepared() {
            return None;
        }
        match source {
            WeightsSource::File(_) => Some(pins),
            WeightsSource::Dir(dir) => {
                let abs_dir = std::path::absolute(dir).ok()?;
                pins.keys().any(|k| k.starts_with(&abs_dir)).then_some(pins)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn adapter_specs(&self) -> &[AdapterSpec] {
        &self.adapters
    }

    /// Load only the tokenizer + Qwen3 text encoder. This is the first sequential-residency phase and
    /// is also reused by the resident aggregate loader so both policies build identical components.
    pub(crate) fn load_text_phase(&self) -> Result<TextPhase> {
        self.load_text_phase_cancelable(&CancelFlag::default())
    }

    fn load_text_phase_cancelable(&self, cancel: &CancelFlag) -> Result<TextPhase> {
        let tokenizer_source = self.tokenizer_source.as_ref().ok_or_else(|| {
            CandleError::Msg(
                "z-image tokenizer parsing requires a retained validation receipt".into(),
            )
        })?;
        let tokenizer = common::build_tokenizer(tokenizer_source, "z-image")?;
        // Tokenizer identity is part of the selected encoder contract. Parse it before opening any
        // tensor payload so a post-validation tokenizer replacement fails at the cheap receipt gate.
        let text_encoder = self.load_text_encoder_component(cancel)?;
        Ok(TextPhase {
            text_encoder,
            tokenizer,
        })
    }

    /// Load only the DiT denoiser through the vendored implementation. Unlike the resident aggregate,
    /// the sequential ladder must use this path for both packed and dense tiers so its explicit
    /// attention-score budget is honored by bf16 as well as q4/q8.
    pub(crate) fn load_transformer(
        &self,
        use_accelerated_attn: bool,
        stream_transformer_blocks: bool,
    ) -> Result<DiT> {
        self.load_transformer_cancelable(
            use_accelerated_attn,
            stream_transformer_blocks,
            &CancelFlag::default(),
        )
    }

    fn load_transformer_cancelable(
        &self,
        use_accelerated_attn: bool,
        stream_transformer_blocks: bool,
        cancel: &CancelFlag,
    ) -> Result<DiT> {
        let mut dit_cfg = DitConfig::z_image_turbo();
        dit_cfg.set_use_accelerated_attn(use_accelerated_attn);
        self.load_transformer_with_cfg(&dit_cfg, stream_transformer_blocks, cancel)
    }

    pub(crate) fn load_transformer_with_cfg(
        &self,
        dit_cfg: &DitConfig,
        stream_transformer_blocks: bool,
        cancel: &CancelFlag,
    ) -> Result<DiT> {
        if let Some(sources) = &self.comfyui {
            if stream_transformer_blocks {
                return Err(CandleError::Msg(
                    "z-image imported File transformer streaming has no promoted File-source rung-4 measurement; the evidence matrix has no load-source axis"
                        .into(),
                ));
            }
            let (source, combined) =
                sources.component_source(crate::comfyui::CombinedComponent::Transformer)?;
            let plan = if combined {
                crate::weight_plan::transformer_plan_for_layers_fused(dit_cfg.n_layers)
            } else {
                crate::weight_plan::transformer_plan_for_layers(dit_cfg.n_layers)
            };
            let mut hooks = NoopLifecycleHooks;
            let (dit, receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &plan,
                "transformer",
                &source,
                self.selected_tier,
                self.pins_for_source(&source),
                cancel,
                &mut hooks,
                |_compiled| {
                    sources.builder(
                        crate::comfyui::CombinedComponent::Transformer,
                        self.dtype,
                        &self.device,
                    )
                },
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(DiT::new_inference(dit_cfg, vb)?),
                |_compiled, mut dit| {
                    if !self.adapters.is_empty() {
                        crate::adapters::install_additive(&mut dit, &self.adapters)?;
                    }
                    Ok(dit)
                },
                |dit, receipt| Ok((dit, receipt)),
            )?;
            self.record_receipt(receipt);
            return Ok(dit);
        }

        let dir = self.root.join("transformer");
        let source = WeightsSource::Dir(dir.clone());
        let plan = crate::weight_plan::transformer_plan_for_layers(dit_cfg.n_layers);
        let mut hooks = NoopLifecycleHooks;
        let (dit, receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "transformer",
            &source,
            self.selected_tier,
            self.pins_for_source(&source),
            cancel,
            &mut hooks,
            |_compiled| {
                let packed = self.component_packed_config("transformer")?;
                if stream_transformer_blocks {
                    if let Some(packed) = packed {
                        use candle_gen::quant::PackedWeightSidecars;

                        let files = self.component_files("transformer")?;
                        let prepared = PackedWeightSidecars::open_and_prepare_prefix_cancelable(
                            &files,
                            &dir,
                            packed,
                            &self.device,
                            cancel,
                            "layers.",
                        );
                        // The shared cache layer reports cancellation through candle-core because it is
                        // reusable below provider boundaries. Restore the provider's typed cancellation
                        // before `?` can erase it into a generic backend error.
                        if cancel.is_cancelled() {
                            return Err(CandleError::Canceled);
                        }
                        let (sidecar_src, sidecars) = prepared?;
                        let vb = VarBuilder::from_backend(
                            Box::new(sidecar_src),
                            self.dtype,
                            self.device.clone(),
                        );
                        Ok((vb, Some(Arc::new(sidecars))))
                    } else {
                        Ok((self.component_vb("transformer")?, None))
                    }
                } else {
                    Ok((self.component_vb("transformer")?, None))
                }
            },
            |_compiled, state| Ok(state),
            |_compiled, state| Ok(state),
            |_compiled, state| Ok(state),
            |_compiled, (vb, sidecars)| {
                let dit = if let Some(sidecars) = sidecars {
                    DiT::new_block_streamed_with_sidecars(dit_cfg, vb, sidecars)?
                } else if stream_transformer_blocks {
                    DiT::new_block_streamed(dit_cfg, vb)?
                } else {
                    DiT::new_inference(dit_cfg, vb)?
                };
                Ok(dit)
            },
            |_compiled, mut dit| {
                if !self.adapters.is_empty() {
                    crate::adapters::install_additive(&mut dit, &self.adapters)?;
                }
                Ok(dit)
            },
            |dit, receipt| Ok((dit, receipt)),
        )?;
        self.record_receipt(receipt);
        Ok(dit)
    }

    /// Load only the native AutoencoderKL decoder. Packed tiers dequantize their tiny mid-block
    /// attention projections exactly as the historical resident aggregate did.
    pub(crate) fn load_vae(&self) -> Result<AutoEncoderKL> {
        self.load_vae_on(self.dtype, &self.device, &CancelFlag::default())
    }

    /// Load the native decoder on host memory for the bounded-decode rung. Z-Image's VAE contains
    /// spatial group normalization, so independently decoded CUDA tiles can change normalization
    /// statistics and leave visible tile grids even after overlap blending. Whole-frame f32 host
    /// decode preserves the model's global statistics while bounding CUDA residency to the final
    /// latent transfer; this is slower, but it is the quality-preserving constrained path.
    pub(crate) fn load_vae_cpu(&self) -> Result<AutoEncoderKL> {
        self.load_vae_on(DType::F32, &Device::Cpu, &CancelFlag::default())
    }

    fn load_vae_on(
        &self,
        dtype: DType,
        device: &Device,
        cancel: &CancelFlag,
    ) -> Result<AutoEncoderKL> {
        let (source, plan) = if let Some(sources) = &self.comfyui {
            let (src, combined) =
                sources.component_source(crate::comfyui::CombinedComponent::Vae)?;
            let plan = if combined {
                crate::weight_plan::vae_plan_fused()
            } else {
                crate::weight_plan::vae_plan()
            };
            (src, plan)
        } else {
            (
                WeightsSource::Dir(self.root.join("vae")),
                crate::weight_plan::vae_plan(),
            )
        };
        let mut hooks = NoopLifecycleHooks;
        let (vae, receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "vae",
            &source,
            self.selected_tier,
            self.pins_for_source(&source),
            cancel,
            &mut hooks,
            |_compiled| {
                if let Some(sources) = &self.comfyui {
                    sources.builder(crate::comfyui::CombinedComponent::Vae, dtype, device)
                } else if self.component_is_packed("vae")? {
                    self.vae_vb_dequantized_on(dtype, device)
                } else {
                    self.component_vb_on("vae", dtype, device)
                }
            },
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(AutoEncoderKL::new(&VaeConfig::z_image(), vb)?),
            |_compiled, vae| Ok(vae),
            |vae, receipt| Ok((vae, receipt)),
        )?;
        self.record_receipt(receipt);
        Ok(vae)
    }

    pub(crate) fn decode_cpu(
        &self,
        vae: &AutoEncoderKL,
        latents: &Tensor,
        cancel: &CancelFlag,
        tile_edge: u32,
        overlap: u32,
    ) -> Result<Image> {
        if tile_edge != crate::memory_strategy::DECODE_TILE_EDGE
            || overlap != crate::memory_strategy::DECODE_OVERLAP
        {
            return Err(CandleError::Msg(format!(
                "z-image bounded host decode supports only the calibrated {}/{} tuple, got {tile_edge}/{overlap}",
                crate::memory_strategy::DECODE_TILE_EDGE,
                crate::memory_strategy::DECODE_OVERLAP,
            )));
        }
        check_decode(cancel)?;
        // The legacy tile tuple now bounds the CUDA->host latent transfer rather than independently
        // decoding VAE tiles. Both values are operational: their difference is the output-space
        // stride, converted to latent rows. The host VAE still sees one reassembled tensor, preserving
        // spatial group-normalization statistics and therefore output quality.
        let (latents, _) = bounded_host_latent_transfer(latents, cancel, tile_edge, overlap)?;
        common::decode(vae, None, &latents)
    }

    /// Load the three heavy components from the snapshot's diffusers component subdirs
    /// (`text_encoder/`, `transformer/`, `vae/`). `use_accelerated_attn` enables the DiT's fused
    /// attention dispatch (CUDA flash-attn / Metal SDPA); on a build without those features the
    /// reference falls back to the backend-agnostic manual path, so this is inert there.
    #[cfg(test)]
    pub(crate) fn load_components(&self, use_accelerated_attn: bool) -> Result<Components> {
        self.load_components_cancelable(use_accelerated_attn, &CancelFlag::default())
    }

    pub(crate) fn load_components_cancelable(
        &self,
        use_accelerated_attn: bool,
        cancel: &CancelFlag,
    ) -> Result<Components> {
        let receipt_start = candle_gen::lock_recover(&self.weight_plan_receipts).len();
        // sc-10668: an in-place ComfyUI load remaps the DiT/VAE and loads the Qwen3 TE verbatim from
        // the ComfyUI single-files — routed through the same 10-stage weight-plan lifecycle.
        if let Some(sources) = self.comfyui.clone() {
            return self.load_comfyui_components(
                &sources,
                use_accelerated_attn,
                cancel,
                receipt_start,
            );
        }
        // Every component routes through `execute_candle_weight_lifecycle` (header-only Stages 1–3
        // BEFORE any mmap/GPU read), preserving packed-detect, additive adapters, and dequantized
        // VAE mid-block attention behavior identically to the sequential path.
        let text_encoder = self.load_text_encoder_component(cancel)?;
        let transformer = self.load_transformer_cancelable(use_accelerated_attn, false, cancel)?;
        let vae = self.load_vae_on(self.dtype, &self.device, cancel)?;

        let tokenizer_source = self.tokenizer_source.as_ref().ok_or_else(|| {
            CandleError::Msg(
                "z-image tokenizer parsing requires a retained validation receipt".into(),
            )
        })?;
        let tokenizer = common::build_tokenizer(tokenizer_source, "z-image")?;
        // Load the optional PiD super-resolving decoder once (epic 7840 / sc-7853) when the caller
        // opted in via `LoadSpec::pid`; Z-Image aliases the FLUX.1 latent space (`zimage-turbo` → the
        // shared `flux` student).
        let pid = match self.pid_spec.as_ref() {
            Some(spec) => Some(Arc::new(PidEngine::from_spec(
                spec,
                PID_BACKBONE,
                &self.device,
            )?)),
            None => None,
        };
        let weight_plan_receipts =
            candle_gen::lock_recover(&self.weight_plan_receipts)[receipt_start..].to_vec();
        Ok(Components {
            text_encoder: Arc::new(text_encoder),
            transformer: Arc::new(transformer),
            vae: Arc::new(vae),
            tokenizer: Arc::new(tokenizer),
            pid,
            weight_plan_receipts,
        })
    }

    /// Load the three heavy components from an in-place ComfyUI install (sc-10668).
    /// The shared file reader remaps DiT and VAE keys lazily and keeps the standard Qwen3 text
    /// encoder layout. Dense BF16 and native FP8 use the same key mapping. The tokenizer comes
    /// from our shipped snapshot.
    fn load_comfyui_components(
        &self,
        sources: &crate::comfyui::ComfyuiSources,
        use_accelerated_attn: bool,
        cancel: &CancelFlag,
        receipt_start: usize,
    ) -> Result<Components> {
        // The component loaders below are ComfyUI-aware (`load_transformer_cancelable` remaps the
        // native keys and installs the ordered adapter stack. `load_text_encoder_component` reads
        // the sealed ComfyUI text encoder.
        sources.ensure_unchanged()?;
        let text = self.load_text_phase_cancelable(cancel)?;
        let transformer = self.load_transformer_cancelable(use_accelerated_attn, false, cancel)?;
        let vae = self.load_vae_on(self.dtype, &self.device, cancel)?;
        let pid = self
            .pid_spec
            .as_ref()
            .map(|spec| PidEngine::from_spec(spec, PID_BACKBONE, &self.device).map(Arc::new))
            .transpose()?;
        let weight_plan_receipts =
            candle_gen::lock_recover(&self.weight_plan_receipts)[receipt_start..].to_vec();
        Ok(Components {
            text_encoder: Arc::new(text.text_encoder),
            transformer: Arc::new(transformer),
            vae: Arc::new(vae),
            tokenizer: Arc::new(text.tokenizer),
            pid,
            weight_plan_receipts,
        })
    }

    fn load_text_encoder_component(&self, cancel: &CancelFlag) -> Result<TextEnc> {
        let Some(source) = self.text_encoder_source.as_ref() else {
            let sources = self.comfyui.as_ref().ok_or_else(|| {
                CandleError::Msg("z-image text encoder source is unavailable".into())
            })?;
            let (weight_src, combined) =
                sources.component_source(crate::comfyui::CombinedComponent::TextEncoder)?;
            let plan = if combined {
                crate::weight_plan::text_encoder_plan_fused()
            } else {
                crate::weight_plan::text_encoder_plan()
            };
            let mut hooks = NoopLifecycleHooks;
            let (te, receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &plan,
                "text_encoder",
                &weight_src,
                self.selected_tier,
                self.pins_for_source(&weight_src),
                cancel,
                &mut hooks,
                |_compiled| {
                    sources.builder(
                        crate::comfyui::CombinedComponent::TextEncoder,
                        self.dtype,
                        &self.device,
                    )
                },
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(vb),
                |_compiled, vb| Ok(ZImageTextEncoder::new(&TextEncoderConfig::z_image(), vb)?),
                |_compiled, te| Ok(te),
                |te, receipt| Ok((te, receipt)),
            )?;
            self.record_receipt(receipt);
            return Ok(te);
        };

        source.read_unchanged(|weight_src| self.load_text_encoder_from_source(weight_src, cancel))
    }

    fn load_text_encoder_from_source(
        &self,
        source: &WeightsSource,
        cancel: &CancelFlag,
    ) -> Result<TextEnc> {
        let plan = crate::weight_plan::text_encoder_plan();
        let mut hooks = NoopLifecycleHooks;
        let (te, receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "text_encoder",
            source,
            self.selected_tier,
            self.pins_for_source(source),
            cancel,
            &mut hooks,
            |_compiled| {
                let packed = self.text_encoder_is_packed(source)?;
                let vb = self.text_encoder_vb(source)?;
                Ok((vb, packed))
            },
            |_compiled, state| Ok(state),
            |_compiled, state| Ok(state),
            |_compiled, state| Ok(state),
            |_compiled, (vb, packed)| {
                if packed {
                    Ok(ZImageTextEncoder::new_packed(
                        &TextEncoderConfig::z_image(),
                        vb,
                    )?)
                } else {
                    Ok(ZImageTextEncoder::new(&TextEncoderConfig::z_image(), vb)?)
                }
            },
            |_compiled, te| Ok(te),
            |te, receipt| Ok((te, receipt)),
        )?;
        self.record_receipt(receipt);
        Ok(te)
    }

    fn text_encoder_is_packed(&self, source: &WeightsSource) -> Result<bool> {
        let config = match source {
            WeightsSource::Dir(path) => path.join("config.json"),
            WeightsSource::File(path) => path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("config.json"),
        };
        let text = match std::fs::read_to_string(&config) {
            Ok(text) => text,
            Err(ref error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => {
                return Err(CandleError::Msg(format!(
                    "z-image: read {}: {error}",
                    config.display()
                )))
            }
        };
        let value: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            CandleError::Msg(format!(
                "z-image: parse {} (corrupt encoder?): {error}",
                config.display()
            ))
        })?;
        Ok(candle_gen::quant::PackedConfig::from_config(&value).is_some())
    }

    fn text_encoder_vb(&self, source: &WeightsSource) -> Result<VarBuilder<'static>> {
        match source {
            WeightsSource::Dir(path) => {
                let files = candle_gen::sorted_safetensors(path, "z-image text encoder")?;
                candle_gen::mmap_var_builder(&files, self.dtype, &self.device)
            }
            WeightsSource::File(path) => {
                candle_gen::mmap_var_builder(std::slice::from_ref(path), self.dtype, &self.device)
            }
        }
    }

    /// Whether the snapshot component `sub/` is a **pre-quantized MLX-packed tier** — its `config.json`
    /// carries a `quantization` block ([`candle_gen::quant::PackedConfig`]) that the install-time convert
    /// job writes for a packed component. Mirrors flux2's `component_is_packed` (sc-9087).
    ///
    /// A **genuinely-absent** `config.json` (file NotFound) is a legitimate dense/fixture snapshot shape
    /// → `Ok(false)` (dense path), so a fixture with no `config.json` still loads. A config that **is
    /// present but corrupt** (I/O error or malformed JSON — e.g. a partial download) errors loudly naming
    /// the file rather than silently downgrading a packed component to the dense path (wrong tier /
    /// missing weights, no diagnostic). A well-formed config with no `quantization` block is a dense tier
    /// → `Ok(false)` (sc-9426, F-073 sibling).
    pub(crate) fn component_is_packed(&self, sub: &str) -> Result<bool> {
        Ok(self.component_packed_config(sub)?.is_some())
    }

    /// Read the full packed descriptor so sidecar preparation uses the tier's declared bit width and
    /// group size instead of re-inferring either from tensor shapes.
    fn component_packed_config(
        &self,
        sub: &str,
    ) -> Result<Option<candle_gen::quant::PackedConfig>> {
        packed_config_at(&self.root, sub)
    }

    /// Build a VAE [`VarBuilder`] for a **packed** tier by dequantizing the 8 packed mid-block attention
    /// projections (`{encoder,decoder}.mid_block.attentions.0.{to_q,to_k,to_v,to_out.0}`) to dense and
    /// passing every other (already-dense) tensor through unchanged — so the stock `AutoEncoderKL` loads
    /// without seeing a `.weight` u32/`.scales`/`.biases` triple it can't read. The dequant is ~2 MB of
    /// one-time work (the sc-9408 pragmatic VAE path — see [`candle_gen::quant::dequant_packed_to_dense`]).
    fn vae_vb_dequantized_on(&self, dtype: DType, device: &Device) -> Result<VarBuilder<'static>> {
        let files = self.component_files("vae")?;
        dequantized_vae_vb(&files, dtype, device)
    }

    fn vae_vb_dequantized(&self, dtype: DType) -> Result<VarBuilder<'static>> {
        self.vae_vb_dequantized_on(dtype, &self.device)
    }

    /// Resolve the sorted list of `.safetensors` files in the snapshot component subdir `sub`
    /// (single-file or sharded — diffusers ships both layouts), erroring if the dir or files are
    /// missing.
    fn component_files(&self, sub: &str) -> Result<Vec<PathBuf>> {
        let dir = self.root.join(sub);
        if !dir.is_dir() {
            return Err(CandleError::Msg(format!(
                "z-image snapshot is missing the {sub}/ component directory (expected a diffusers \
                 multi-component snapshot at {})",
                self.root.display()
            )));
        }
        // Shared sorted-`.safetensors` resolver (sc-8999 / F-019); the crafted "missing dir" message
        // above stays local (it names the expected diffusers snapshot).
        candle_gen::sorted_safetensors(&dir, "z-image")
    }

    /// Build a [`VarBuilder`] over every `.safetensors` in the snapshot component subdir `sub`, at
    /// this pipeline's dtype/device (the stock mmap path; no adapters).
    fn component_vb(&self, sub: &str) -> Result<VarBuilder<'static>> {
        let files = self.component_files(sub)?;
        candle_gen::mmap_var_builder(&files, self.dtype, &self.device)
    }

    fn component_vb_on(
        &self,
        sub: &str,
        dtype: DType,
        device: &Device,
    ) -> Result<VarBuilder<'static>> {
        let files = self.component_files(sub)?;
        candle_gen::mmap_var_builder(&files, dtype, device)
    }

    /// Build the standalone f32 VAE **encoder** for the base img2img / `Reference` path (sc-8646). The
    /// decode `AutoEncoderKL` holds an encoder too, but (a) it is private and (b) its `encode` samples
    /// the diagonal-gaussian via the *device* RNG (not launch-portable — breaks sc-3673), so — exactly
    /// like [`crate::edit`] and [`crate::control`] — the raw `Encoder` is run here to take the
    /// distribution **mean** deterministically. Only built on the first img2img request (cached by the
    /// generator), so the txt2img / Turbo path never pays for it.
    pub(crate) fn load_vae_encoder(&self) -> Result<VaeEncoder> {
        self.load_vae_encoder_cancelable(&CancelFlag::default())
    }

    fn load_vae_encoder_cancelable(&self, cancel: &CancelFlag) -> Result<VaeEncoder> {
        let (source, plan) = if let Some(sources) = &self.comfyui {
            let (src, combined) =
                sources.component_source(crate::comfyui::CombinedComponent::Vae)?;
            let plan = if combined {
                crate::weight_plan::vae_plan_fused()
            } else {
                crate::weight_plan::vae_plan()
            };
            (src, plan)
        } else {
            (
                WeightsSource::Dir(self.root.join("vae")),
                crate::weight_plan::vae_plan(),
            )
        };
        let mut hooks = NoopLifecycleHooks;
        let (encoder, receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "vae",
            &source,
            self.selected_tier,
            self.pins_for_source(&source),
            cancel,
            &mut hooks,
            |_compiled| {
                if let Some(sources) = &self.comfyui {
                    sources.builder(
                        crate::comfyui::CombinedComponent::Vae,
                        ENC_DTYPE,
                        &self.device,
                    )
                } else if self.component_is_packed("vae")? {
                    self.vae_vb_dequantized(ENC_DTYPE)
                } else {
                    let files = self.component_files("vae")?;
                    candle_gen::mmap_var_builder(&files, ENC_DTYPE, &self.device)
                }
            },
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(VaeEncoder::new(&VaeConfig::z_image(), vb.pp("encoder"))?),
            |_compiled, enc| Ok(enc),
            |enc, receipt| Ok((enc, receipt)),
        )?;
        self.record_receipt(receipt);
        Ok(encoder)
    }

    /// VAE-encode `source` (LANCZOS-resized to the render size, normalized to `[-1, 1]` NCHW) to the
    /// deterministic clean init latent `(1, 16, H/8, W/8)` at the compute dtype (bf16): the distribution
    /// **mean** (not a sampled draw), mapped to latent space as `(mean − shift) · scale` — the same
    /// deterministic encode [`crate::edit::ZImageEdit::encode_source`] uses. `encoder` is the f32 encoder
    /// from [`load_vae_encoder`](Self::load_vae_encoder).
    pub(crate) fn encode_reference(
        &self,
        encoder: &VaeEncoder,
        source: &Image,
        width: u32,
        height: u32,
    ) -> Result<Tensor> {
        let vae_cfg = VaeConfig::z_image();
        // `ResizeIfNeeded`: no-op when the reference is already at the render size (the base img2img
        // resize policy — see [`ResizePolicy`]).
        let img = common::preprocess_image(
            source,
            width,
            height,
            ResizePolicy::ResizeIfNeeded,
            &self.device,
            "z_image img2img",
        )?; // f32 (1,3,H,W) [-1,1]
        common::encode_mean(
            encoder,
            &img,
            vae_cfg.shift_factor,
            vae_cfg.scaling_factor,
            self.dtype,
        )
    }

    /// Token `ids` → `cap_feats` `(seq, 2560)` at the compute dtype: run the dense-or-packed Qwen3
    /// encoder and squeeze the batch axis via the shared [`common::encode_ids`]. The reference
    /// `prepare_inputs` does the SEQ_MULTI_OF padding + attention mask downstream, so every id here is a
    /// valid token.
    fn encode_cap(&self, te: &TextEnc, ids: &[i32]) -> Result<Tensor> {
        common::encode_ids(ids, &self.device, self.dtype, |input_ids| {
            te.forward(input_ids)
        })
    }

    /// Prompt → `cap_feats` `(seq, 2560)`. Tokenizes with the shared Qwen chat template
    /// ([`common::prompt_ids`]) and runs the Qwen3 encoder.
    pub(crate) fn text_embeddings(
        &self,
        te: &TextEnc,
        tok: &TextTokenizer,
        prompt: &str,
    ) -> Result<Tensor> {
        let ids = common::prompt_ids(tok, prompt, "z-image")?;
        self.encode_cap(te, &ids)
    }

    /// Negative prompt → `cap_feats` for the **unconditional** CFG branch of the base path (sc-8414).
    /// Delegates to the shared [`common::uncond_ids`], which routes the **empty string** through the
    /// QwenInstruct chat-template scaffolding rather than the empty-short-circuiting `tokenize` (the
    /// sc-8646 fix — a plain `tokenize("")` yields `(1, 0)` before the template and breaks the empty
    /// negative prompt). A non-empty negative prompt takes the ordinary conditional path.
    pub(crate) fn uncond_embeddings(
        &self,
        te: &TextEnc,
        tok: &TextTokenizer,
        negative_prompt: &str,
    ) -> Result<Tensor> {
        let ids = common::uncond_ids(tok, negative_prompt, "z-image")?;
        self.encode_cap(te, &ids)
    }

    /// Render the generic Turbo route under true three-stage sequential residency:
    /// Qwen3 encode/drop, DiT denoise/drop, then whole-frame f32 host VAE decode/drop. A reference
    /// request gets one additional, explicitly-scoped VAE-encoder phase before prompt encoding.
    pub(crate) fn render_sequential(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Vec<Image>, u32)> {
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("z-image/pipeline/memory", format!("{memory:?}").into());
        let steps = req.steps.map(|s| s as usize).unwrap_or(DEFAULT_STEPS);
        let reference = resolve_reference(req)?;
        let start_step = match &reference {
            Some((_, strength)) => {
                if req.features.low_res_start.is_some() {
                    gen_core::resolve_img2img_init_time_step(steps, *strength)?
                } else {
                    init_time_step(steps, *strength)
                }
            }
            None => 0,
        };
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => (req.width, req.height),
        };

        let clean = if start_step > 0 {
            candle_gen::check_cancel(&req.cancel)?;
            on_progress(Progress::Loading(LoadPhase::Renderer));
            let encoder = self.load_vae_encoder_cancelable(&req.cancel)?;
            let encoded = match reference {
                Some((image, _)) => self.encode_reference(&encoder, image, init_w, init_h),
                None => unreachable!("start_step > 0 implies a reference"),
            };
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            );
            drop(encoder);
            let encoded = encoded?;
            sync?;
            Some(encoded)
        } else {
            None
        };

        run_three_stage(
            &req.cancel,
            &self.device,
            on_progress,
            || self.load_text_phase_cancelable(&req.cancel),
            |text| match run {
                Some(run) => run.encode(|| {
                    self.text_embeddings(&text.text_encoder, &text.tokenizer, &req.prompt)
                }),
                None => self.text_embeddings(&text.text_encoder, &text.tokenizer, &req.prompt),
            },
            // sc-9032: accelerated attention is not currently wired; match the resident path's
            // effective false value exactly.
            || {
                self.load_transformer_cancelable(
                    false,
                    memory.stream_transformer_blocks,
                    &req.cancel,
                )
            },
            |transformer, cap, on_progress| {
                self.denoise_sequential(
                    req,
                    run,
                    transformer,
                    &cap,
                    clean.as_ref(),
                    start_step,
                    pag,
                    on_progress,
                )
            },
            || {
                if memory.tile_vae_decode {
                    self.load_vae_on(DType::F32, &Device::Cpu, &req.cancel)
                } else {
                    self.load_vae_on(self.dtype, &self.device, &req.cancel)
                }
            },
            |vae, (latents, actual_steps), on_progress| {
                let mut decode_all = || -> Result<Vec<Image>> {
                    latents
                        .iter()
                        .enumerate()
                        .map(|(output_index, latent)| {
                            candle_gen::execution::output_index(output_index);
                            candle_gen::check_cancel(&req.cancel)?;
                            on_progress(Progress::Decoding);
                            if memory.tile_vae_decode {
                                self.decode_cpu(
                                    vae,
                                    latent,
                                    &req.cancel,
                                    memory
                                        .decode_tile_edge
                                        .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE),
                                    memory
                                        .decode_overlap
                                        .unwrap_or(crate::memory_strategy::DECODE_OVERLAP),
                                )
                            } else {
                                self.decode(vae, None, latent)
                            }
                        })
                        .collect::<Result<Vec<_>>>()
                };
                let images = match run {
                    Some(run) => {
                        let imgs = run.decode_phase(decode_all)?;
                        run.finish_rendering();
                        imgs
                    }
                    None => decode_all()?,
                };
                Ok((images, actual_steps))
            },
        )
    }

    /// Base/full-CFG twin of [`Self::render_sequential`]. It preserves the base schedule and both
    /// conditional forwards while giving the same request-scoped memory controls authority over
    /// bounded host decode, attention chunking, and transformer windows.
    pub(crate) fn render_base_sequential(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Vec<Image>, u32)> {
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("z-image/pipeline/memory", format!("{memory:?}").into());
        let steps = req.steps.map(|s| s as usize).unwrap_or(BASE_DEFAULT_STEPS);
        let reference = resolve_reference(req)?;
        let start_step = match &reference {
            Some((_, strength)) => {
                if req.features.low_res_start.is_some() {
                    gen_core::resolve_img2img_init_time_step(steps, *strength)?
                } else {
                    init_time_step(steps, *strength)
                }
            }
            None => 0,
        };
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => (req.width, req.height),
        };

        let clean = if start_step > 0 {
            candle_gen::check_cancel(&req.cancel)?;
            on_progress(Progress::Loading(LoadPhase::Renderer));
            let encoder = self.load_vae_encoder_cancelable(&req.cancel)?;
            let encoded = match reference {
                Some((image, _)) => self.encode_reference(&encoder, image, init_w, init_h),
                None => unreachable!("start_step > 0 implies a reference"),
            };
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            );
            drop(encoder);
            let encoded = encoded?;
            sync?;
            Some(encoded)
        } else {
            None
        };

        run_three_stage(
            &req.cancel,
            &self.device,
            on_progress,
            || self.load_text_phase_cancelable(&req.cancel),
            |text| {
                let encode_both = || -> Result<(Tensor, Option<Tensor>)> {
                    let cap =
                        self.text_embeddings(&text.text_encoder, &text.tokenizer, &req.prompt)?;
                    let guidance = req.guidance.unwrap_or(BASE_DEFAULT_GUIDANCE);
                    candle_gen::execution::policy(
                        "z-image/pipeline/guidance",
                        format!("{guidance:?}").into(),
                    );
                    let neg_cap = if guidance != 1.0 {
                        Some(self.uncond_embeddings(
                            &text.text_encoder,
                            &text.tokenizer,
                            req.negative_prompt.as_deref().unwrap_or(""),
                        )?)
                    } else {
                        None
                    };
                    Ok((cap, neg_cap))
                };
                match run {
                    Some(run) => run.encode(encode_both),
                    None => encode_both(),
                }
            },
            || {
                self.load_transformer_cancelable(
                    false,
                    memory.stream_transformer_blocks,
                    &req.cancel,
                )
            },
            |transformer, (cap, neg_cap), on_progress| {
                self.denoise_base_sequential(
                    req,
                    run,
                    transformer,
                    &cap,
                    neg_cap.as_ref(),
                    clean.as_ref(),
                    start_step,
                    pag,
                    on_progress,
                )
            },
            || {
                if memory.tile_vae_decode {
                    self.load_vae_on(DType::F32, &Device::Cpu, &req.cancel)
                } else {
                    self.load_vae_on(self.dtype, &self.device, &req.cancel)
                }
            },
            |vae, (latents, actual_steps), on_progress| {
                let mut decode_all = || -> Result<Vec<Image>> {
                    latents
                        .iter()
                        .enumerate()
                        .map(|(output_index, latent)| {
                            candle_gen::execution::output_index(output_index);
                            candle_gen::check_cancel(&req.cancel)?;
                            on_progress(Progress::Decoding);
                            if memory.tile_vae_decode {
                                self.decode_cpu(
                                    vae,
                                    latent,
                                    &req.cancel,
                                    memory
                                        .decode_tile_edge
                                        .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE),
                                    memory
                                        .decode_overlap
                                        .unwrap_or(crate::memory_strategy::DECODE_OVERLAP),
                                )
                            } else {
                                self.decode(vae, None, latent)
                            }
                        })
                        .collect::<Result<Vec<_>>>()
                };
                let images = match run {
                    Some(run) => {
                        let imgs = run.decode_phase(decode_all)?;
                        run.finish_rendering();
                        imgs
                    }
                    None => decode_all()?,
                };
                Ok((images, actual_steps))
            },
        )
    }

    /// Denoise every requested seed while only the DiT and materialized prompt embedding are live.
    /// Final latents are tiny relative to model weights and survive into the VAE phase.
    #[allow(clippy::too_many_arguments)]
    fn denoise_sequential(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        transformer: &DiT,
        cap: &Tensor,
        clean: Option<&Tensor>,
        start_step: usize,
        pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Vec<Tensor>, u32)> {
        if let Some(run) = run {
            run.begin_rendering()?;
        }
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("z-image/pipeline/memory", format!("{memory:?}").into());
        let attention_budget = if memory.chunk_attention {
            CONSTRAINED_ATTN_SCORES_BUDGET
        } else {
            candle_gen::ATTN_SCORES_BUDGET
        };
        candle_gen::execution::policy(
            "z-image/pipeline/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW);
        candle_gen::execution::policy(
            "z-image/pipeline/transformer_window",
            format!("{transformer_window:?}").into(),
        );
        common::observe_pag_policy(pag);
        let steps = req.steps.map(|s| s as usize).unwrap_or(DEFAULT_STEPS);
        let base_seed = match run {
            Some(run) => run.plan().base_seed(),
            None => req.seed.unwrap_or_else(gen_core::default_seed),
        };
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => (req.width, req.height),
        };
        let lat_h = (init_h / SPATIAL_SCALE) as usize;
        let lat_w = (init_w / SPATIAL_SCALE) as usize;
        let mut actual_steps = 0u32;

        let mut latents = Vec::with_capacity(req.count as usize);
        for index in 0..req.count as usize {
            let seed = base_seed.wrapping_add(index as u64);
            if run.is_none() {
                candle_gen::execution::output_index(index);
                candle_gen::execution::draw("image_initial_noise", seed, index);
            }
            candle_gen::check_cancel(&req.cancel)?;
            if let Some(run) = run {
                run.reset_image_denoise_phases();
                run.begin_denoise_phase(0)?;
            }
            let noise = common::seed_noise(seed, lat_h, lat_w, &self.device, self.dtype)?;
            let owned_sigmas;
            let (run_sigmas, spans): (&[f32], Vec<std::ops::Range<usize>>) = match run {
                Some(run) => (run.plan().denoise_sigmas(), run.plan().denoise_spans()),
                None => {
                    owned_sigmas = resolve_turbo_sigmas(req, steps)?;
                    let start = start_step.min(owned_sigmas.len().saturating_sub(1));
                    let s = &owned_sigmas[start..];
                    (s, std::iter::once(0..s.len().saturating_sub(1)).collect())
                }
            };
            actual_steps = run_sigmas.len().saturating_sub(1) as u32;
            let x_t = match clean {
                Some(clean) => {
                    let sigma_start = run_sigmas[0] as f64;
                    (clean.affine(1.0 - sigma_start, 0.0)? + noise.affine(sigma_start, 0.0)?)?
                }
                None => noise,
            };
            let prepared = prepare_inputs(&x_t, std::slice::from_ref(cap), &self.device)?;
            let cap_feats = prepared.cap_feats;
            let cap_mask = prepared.cap_mask;
            let mut cached_dims = prepared.latents.dims().to_vec();
            let mut dit_prepared = transformer.prepare_conditioning(
                &prepared.latents,
                &cap_feats,
                &cap_mask,
                request_attention_plan(req, attention_budget),
            )?;
            let preview = match run {
                Some(run) => crate::preview::hook_for_plan(&req.preview, run.plan()),
                None => crate::preview::hook(&req.preview),
            };
            let canonical_solver =
                gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
            let total_steps = run_sigmas.len().saturating_sub(1);
            let low_res_plan = run.and_then(|r| r.plan().low_res_start().copied());
            let phase0_dims = prepared.latents.dims().to_vec();
            let mut eval_idx = 0usize;
            let out = candle_gen::run_flow_sampler_spans(
                req.sampler.as_deref(),
                TimestepConvention::OneMinusSigma,
                run_sigmas,
                &spans,
                run,
                run.is_some(),
                prepared.latents,
                seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                |latents, t| -> Result<Tensor> {
                    if latents.dims() != cached_dims.as_slice() {
                        dit_prepared = transformer.prepare_conditioning(
                            latents,
                            &cap_feats,
                            &cap_mask,
                            request_attention_plan(req, attention_budget),
                        )?;
                        cached_dims = latents.dims().to_vec();
                    }
                    let candidate_step = gen_core::sampling::step_index_for_eval(
                        canonical_solver,
                        eval_idx,
                        total_steps,
                    );
                    let is_boundary_endpoint_eval = low_res_plan.is_some_and(|lr| {
                        latents.dims() == phase0_dims.as_slice() && candidate_step >= lr.k
                    });
                    let step_idx = if is_boundary_endpoint_eval {
                        low_res_plan.map_or(candidate_step, |lr| lr.k)
                    } else {
                        eval_idx += 1;
                        candidate_step
                    };
                    predict_cfg_and_pag(
                        &self.device,
                        transformer,
                        latents,
                        t,
                        &dit_prepared,
                        false,
                        None,
                        1.0,
                        pag,
                        step_idx,
                        total_steps,
                        &req.cancel,
                        attention_budget,
                        transformer_window,
                    )
                },
            )?;
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }
            latents.push(out);
        }
        Ok((latents, actual_steps))
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_base_sequential(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        transformer: &DiT,
        cap: &Tensor,
        neg_cap: Option<&Tensor>,
        clean: Option<&Tensor>,
        start_step: usize,
        pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Vec<Tensor>, u32)> {
        if let Some(run) = run {
            run.begin_rendering()?;
        }
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("z-image/pipeline/memory", format!("{memory:?}").into());
        let attention_budget = if memory.chunk_attention {
            CONSTRAINED_ATTN_SCORES_BUDGET
        } else {
            candle_gen::ATTN_SCORES_BUDGET
        };
        candle_gen::execution::policy(
            "z-image/pipeline/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW);
        candle_gen::execution::policy(
            "z-image/pipeline/transformer_window",
            format!("{transformer_window:?}").into(),
        );
        common::observe_pag_policy(pag);
        let steps = req.steps.map(|s| s as usize).unwrap_or(BASE_DEFAULT_STEPS);
        let base_seed = match run {
            Some(run) => run.plan().base_seed(),
            None => req.seed.unwrap_or_else(gen_core::default_seed),
        };
        let guidance = req.guidance.unwrap_or(BASE_DEFAULT_GUIDANCE);
        candle_gen::execution::policy("z-image/pipeline/guidance", format!("{guidance:?}").into());
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => (req.width, req.height),
        };
        let lat_h = (init_h / SPATIAL_SCALE) as usize;
        let lat_w = (init_w / SPATIAL_SCALE) as usize;
        let mut actual_steps = 0u32;

        let mut latents = Vec::with_capacity(req.count as usize);
        for index in 0..req.count as usize {
            let seed = base_seed.wrapping_add(index as u64);
            if run.is_none() {
                candle_gen::execution::output_index(index);
                candle_gen::execution::draw("image_initial_noise", seed, index);
            }
            candle_gen::check_cancel(&req.cancel)?;
            if let Some(run) = run {
                run.reset_image_denoise_phases();
                run.begin_denoise_phase(0)?;
            }
            let noise = common::seed_noise(seed, lat_h, lat_w, &self.device, self.dtype)?;
            let owned_sigmas;
            let (run_sigmas, spans): (&[f32], Vec<std::ops::Range<usize>>) = match run {
                Some(run) => (run.plan().denoise_sigmas(), run.plan().denoise_spans()),
                None => {
                    owned_sigmas = resolve_base_sigmas(req, steps)?;
                    let start = start_step.min(owned_sigmas.len().saturating_sub(1));
                    let s = &owned_sigmas[start..];
                    (s, std::iter::once(0..s.len().saturating_sub(1)).collect())
                }
            };
            actual_steps = run_sigmas.len().saturating_sub(1) as u32;
            let x_t = match clean {
                Some(clean) => {
                    let sigma_start = run_sigmas[0] as f64;
                    (clean.affine(1.0 - sigma_start, 0.0)? + noise.affine(sigma_start, 0.0)?)?
                }
                None => noise,
            };
            let prepared = prepare_inputs(&x_t, std::slice::from_ref(cap), &self.device)?;
            let cap_feats = prepared.cap_feats;
            let cap_mask = prepared.cap_mask;
            let uncond = match neg_cap {
                Some(neg) => {
                    let prepared = prepare_inputs(&x_t, std::slice::from_ref(neg), &self.device)?;
                    Some((prepared.cap_feats, prepared.cap_mask))
                }
                None => None,
            };
            let mut cached_dims = prepared.latents.dims().to_vec();
            let mut dit_prepared = transformer.prepare_conditioning(
                &prepared.latents,
                &cap_feats,
                &cap_mask,
                request_attention_plan(req, attention_budget),
            )?;
            let mut uncond_prepared = match uncond.as_ref() {
                Some((neg_feats, neg_mask)) => Some(transformer.prepare_conditioning(
                    &prepared.latents,
                    neg_feats,
                    neg_mask,
                    request_attention_plan(req, attention_budget),
                )?),
                None => None,
            };

            let preview = match run {
                Some(run) => crate::preview::hook_for_plan(&req.preview, run.plan()),
                None => crate::preview::hook(&req.preview),
            };
            let canonical_solver =
                gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
            let total_steps = run_sigmas.len().saturating_sub(1);
            let low_res_plan = run.and_then(|r| r.plan().low_res_start().copied());
            let phase0_dims = prepared.latents.dims().to_vec();
            let mut eval_idx = 0usize;
            let out = candle_gen::run_flow_sampler_spans(
                req.sampler.as_deref(),
                TimestepConvention::OneMinusSigma,
                run_sigmas,
                &spans,
                run,
                run.is_some(),
                prepared.latents,
                seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                |latents, t| -> Result<Tensor> {
                    if latents.dims() != cached_dims.as_slice() {
                        dit_prepared = transformer.prepare_conditioning(
                            latents,
                            &cap_feats,
                            &cap_mask,
                            request_attention_plan(req, attention_budget),
                        )?;
                        if let Some((neg_feats, neg_mask)) = uncond.as_ref() {
                            uncond_prepared = Some(transformer.prepare_conditioning(
                                latents,
                                neg_feats,
                                neg_mask,
                                request_attention_plan(req, attention_budget),
                            )?);
                        }
                        cached_dims = latents.dims().to_vec();
                    }
                    let candidate_step = gen_core::sampling::step_index_for_eval(
                        canonical_solver,
                        eval_idx,
                        total_steps,
                    );
                    let is_boundary_endpoint_eval = low_res_plan.is_some_and(|lr| {
                        latents.dims() == phase0_dims.as_slice() && candidate_step >= lr.k
                    });
                    let step_idx = if is_boundary_endpoint_eval {
                        low_res_plan.map_or(candidate_step, |lr| lr.k)
                    } else {
                        eval_idx += 1;
                        candidate_step
                    };
                    predict_cfg_and_pag(
                        &self.device,
                        transformer,
                        latents,
                        t,
                        &dit_prepared,
                        uncond.is_some(),
                        uncond_prepared.as_ref(),
                        guidance,
                        pag,
                        step_idx,
                        total_steps,
                        &req.cancel,
                        attention_budget,
                        transformer_window,
                    )
                },
            )?;
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }
            latents.push(out);
        }
        Ok((latents, actual_steps))
    }

    /// Render `req` against pre-loaded `components`, emitting per-step progress and honoring
    /// `req.cancel`. Returns one `gen_core::Image` per `req.count` (each with seed `base_seed + index`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        components: &Components,
        clean: Option<&Tensor>,
        start_step: usize,
        pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Vec<Image>, u32)> {
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("z-image/pipeline/memory", format!("{memory:?}").into());
        let attention_budget = if memory.chunk_attention {
            CONSTRAINED_ATTN_SCORES_BUDGET
        } else {
            candle_gen::ATTN_SCORES_BUDGET
        };
        candle_gen::execution::policy(
            "z-image/pipeline/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW);
        candle_gen::execution::policy(
            "z-image/pipeline/transformer_window",
            format!("{transformer_window:?}").into(),
        );
        common::observe_pag_policy(pag);
        let steps = req.steps.map(|s| s as usize).unwrap_or(DEFAULT_STEPS);
        let base_seed = match run {
            Some(run) => run.plan().base_seed(),
            None => req.seed.unwrap_or_else(gen_core::default_seed),
        };
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => (req.width, req.height),
        };
        let lat_h = (init_h / SPATIAL_SCALE) as usize;
        let lat_w = (init_w / SPATIAL_SCALE) as usize;

        // Text embeddings are seed- and image-independent: encode once for the whole batch.
        let cap = match run {
            Some(run) => run.encode(|| {
                candle_gen::gen_core::with_prompt_encoding(on_progress, || {
                    self.text_embeddings(
                        &components.text_encoder,
                        &components.tokenizer,
                        &req.prompt,
                    )
                })
            })?,
            None => candle_gen::gen_core::with_prompt_encoding(on_progress, || {
                self.text_embeddings(&components.text_encoder, &components.tokenizer, &req.prompt)
            })?,
        };
        let pid_decoder = candle_gen_pid::resolve_pid_decoder(
            components.pid.as_deref(),
            req,
            base_seed,
            crate::MODEL_ID,
        )?;
        let mut actual_steps = 0u32;

        if let Some(run) = run {
            run.begin_rendering()?;
        }
        let mut images = Vec::with_capacity(req.count as usize);
        for index in 0..req.count as usize {
            let seed = base_seed.wrapping_add(index as u64);
            if run.is_none() {
                candle_gen::execution::output_index(index);
                candle_gen::execution::draw("image_initial_noise", seed, index);
            }
            candle_gen::check_cancel(&req.cancel)?;
            if let Some(run) = run {
                run.reset_image_denoise_phases();
                run.begin_denoise_phase(0)?;
            }
            let noise = common::seed_noise(seed, lat_h, lat_w, &self.device, self.dtype)?;
            let owned_sigmas;
            let (run_sigmas, spans): (&[f32], Vec<std::ops::Range<usize>>) = match run {
                Some(run) => (run.plan().denoise_sigmas(), run.plan().denoise_spans()),
                None => {
                    owned_sigmas = resolve_turbo_sigmas(req, steps)?;
                    let start = start_step.min(owned_sigmas.len().saturating_sub(1));
                    let s = &owned_sigmas[start..];
                    (s, std::iter::once(0..s.len().saturating_sub(1)).collect())
                }
            };
            actual_steps = run_sigmas.len().saturating_sub(1) as u32;
            let x_t = match clean {
                Some(clean) => {
                    let sigma_start = run_sigmas[0] as f64;
                    (clean.affine(1.0 - sigma_start, 0.0)? + noise.affine(sigma_start, 0.0)?)?
                }
                None => noise,
            };

            let prepared = prepare_inputs(&x_t, std::slice::from_ref(&cap), &self.device)?;
            let cap_feats = prepared.cap_feats;
            let cap_mask = prepared.cap_mask;
            let mut cached_dims = prepared.latents.dims().to_vec();
            let mut dit_prepared = components.transformer.prepare_conditioning(
                &prepared.latents,
                &cap_feats,
                &cap_mask,
                request_attention_plan(req, attention_budget),
            )?;

            let preview = match run {
                Some(run) => crate::preview::hook_for_plan(&req.preview, run.plan()),
                None => crate::preview::hook(&req.preview),
            };
            let canonical_solver =
                gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
            let total_steps = run_sigmas.len().saturating_sub(1);
            let low_res_plan = run.and_then(|r| r.plan().low_res_start().copied());
            let phase0_dims = prepared.latents.dims().to_vec();
            let mut eval_idx = 0usize;
            let latents = candle_gen::run_flow_sampler_spans(
                req.sampler.as_deref(),
                TimestepConvention::OneMinusSigma,
                run_sigmas,
                &spans,
                run,
                run.is_some(),
                prepared.latents,
                seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                |latents, t| -> Result<Tensor> {
                    if latents.dims() != cached_dims.as_slice() {
                        dit_prepared = components.transformer.prepare_conditioning(
                            latents,
                            &cap_feats,
                            &cap_mask,
                            request_attention_plan(req, attention_budget),
                        )?;
                        cached_dims = latents.dims().to_vec();
                    }
                    let candidate_step = gen_core::sampling::step_index_for_eval(
                        canonical_solver,
                        eval_idx,
                        total_steps,
                    );
                    let is_boundary_endpoint_eval = low_res_plan.is_some_and(|lr| {
                        latents.dims() == phase0_dims.as_slice() && candidate_step >= lr.k
                    });
                    let step_idx = if is_boundary_endpoint_eval {
                        low_res_plan.map_or(candidate_step, |lr| lr.k)
                    } else {
                        eval_idx += 1;
                        candidate_step
                    };
                    predict_cfg_and_pag(
                        &self.device,
                        &components.transformer,
                        latents,
                        t,
                        &dit_prepared,
                        false,
                        None,
                        1.0,
                        pag,
                        step_idx,
                        total_steps,
                        &req.cancel,
                        attention_budget,
                        transformer_window,
                    )
                },
            )?;
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }

            on_progress(Progress::Decoding);
            let img = match run {
                Some(run) => run.decode_phase(|| {
                    self.decode(&components.vae, pid_decoder.as_ref(), &latents)
                })?,
                None => self.decode(&components.vae, pid_decoder.as_ref(), &latents)?,
            };
            images.push(img);
        }
        if let Some(run) = run {
            run.finish_rendering();
        }
        Ok((images, actual_steps))
    }

    /// Render `req` against pre-loaded `components` on the **base** (non-Turbo) path: real
    /// classifier-free guidance over the static **shift=6.0** flow-match schedule (sc-8414, the candle
    /// sibling of `mlx-gen-z-image::model_base`). Emits per-step progress and honors `req.cancel`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_base(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        components: &Components,
        clean: Option<&Tensor>,
        start_step: usize,
        pag: Option<&gen_core::PagResolved>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Vec<Image>, u32)> {
        let memory = req.memory.unwrap_or_default();
        candle_gen::execution::policy("z-image/pipeline/memory", format!("{memory:?}").into());
        let attention_budget = if memory.chunk_attention {
            CONSTRAINED_ATTN_SCORES_BUDGET
        } else {
            candle_gen::ATTN_SCORES_BUDGET
        };
        candle_gen::execution::policy(
            "z-image/pipeline/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW);
        candle_gen::execution::policy(
            "z-image/pipeline/transformer_window",
            format!("{transformer_window:?}").into(),
        );
        common::observe_pag_policy(pag);
        let steps = req.steps.map(|s| s as usize).unwrap_or(BASE_DEFAULT_STEPS);
        let base_seed = match run {
            Some(run) => run.plan().base_seed(),
            None => req.seed.unwrap_or_else(gen_core::default_seed),
        };
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => (req.width, req.height),
        };
        let lat_h = (init_h / SPATIAL_SCALE) as usize;
        let lat_w = (init_w / SPATIAL_SCALE) as usize;

        let guidance = req.guidance.unwrap_or(BASE_DEFAULT_GUIDANCE);
        candle_gen::execution::policy("z-image/pipeline/guidance", format!("{guidance:?}").into());
        let cfg_on = guidance != 1.0;

        let mut encode_both = || -> Result<(Tensor, Option<Tensor>)> {
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let cap = self.text_embeddings(
                        &components.text_encoder,
                        &components.tokenizer,
                        &req.prompt,
                    )?;
                    let neg_cap = if cfg_on {
                        let neg = req.negative_prompt.as_deref().unwrap_or("");
                        Some(self.uncond_embeddings(
                            &components.text_encoder,
                            &components.tokenizer,
                            neg,
                        )?)
                    } else {
                        None
                    };
                    Ok((cap, neg_cap))
                },
            )
        };
        let (cap, neg_cap) = match run {
            Some(run) => run.encode(encode_both)?,
            None => encode_both()?,
        };
        let pid_decoder = candle_gen_pid::resolve_pid_decoder(
            components.pid.as_deref(),
            req,
            base_seed,
            crate::MODEL_ID,
        )?;
        let mut actual_steps = 0u32;

        if let Some(run) = run {
            run.begin_rendering()?;
        }
        let mut images = Vec::with_capacity(req.count as usize);
        for index in 0..req.count as usize {
            let seed = base_seed.wrapping_add(index as u64);
            if run.is_none() {
                candle_gen::execution::output_index(index);
                candle_gen::execution::draw("image_initial_noise", seed, index);
            }
            candle_gen::check_cancel(&req.cancel)?;
            if let Some(run) = run {
                run.reset_image_denoise_phases();
                run.begin_denoise_phase(0)?;
            }
            let noise = common::seed_noise(seed, lat_h, lat_w, &self.device, self.dtype)?;
            let owned_sigmas;
            let (run_sigmas, spans): (&[f32], Vec<std::ops::Range<usize>>) = match run {
                Some(run) => (run.plan().denoise_sigmas(), run.plan().denoise_spans()),
                None => {
                    owned_sigmas = resolve_base_sigmas(req, steps)?;
                    let start = start_step.min(owned_sigmas.len().saturating_sub(1));
                    let s = &owned_sigmas[start..];
                    (s, std::iter::once(0..s.len().saturating_sub(1)).collect())
                }
            };
            actual_steps = run_sigmas.len().saturating_sub(1) as u32;
            let x_t = match clean {
                Some(clean) => {
                    let sigma_start = run_sigmas[0] as f64;
                    (clean.affine(1.0 - sigma_start, 0.0)? + noise.affine(sigma_start, 0.0)?)?
                }
                None => noise,
            };

            let prepared = prepare_inputs(&x_t, std::slice::from_ref(&cap), &self.device)?;
            let cap_feats = prepared.cap_feats;
            let cap_mask = prepared.cap_mask;
            let uncond = match neg_cap.as_ref() {
                Some(neg) => {
                    let p = prepare_inputs(&x_t, std::slice::from_ref(neg), &self.device)?;
                    Some((p.cap_feats, p.cap_mask))
                }
                None => None,
            };
            let mut cached_dims = prepared.latents.dims().to_vec();
            let mut dit_prepared = components.transformer.prepare_conditioning(
                &prepared.latents,
                &cap_feats,
                &cap_mask,
                request_attention_plan(req, attention_budget),
            )?;
            let mut uncond_prepared = match uncond.as_ref() {
                Some((features, mask)) => Some(components.transformer.prepare_conditioning(
                    &prepared.latents,
                    features,
                    mask,
                    request_attention_plan(req, attention_budget),
                )?),
                None => None,
            };

            let preview = match run {
                Some(run) => crate::preview::hook_for_plan(&req.preview, run.plan()),
                None => crate::preview::hook(&req.preview),
            };
            let canonical_solver =
                gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
            let total_steps = run_sigmas.len().saturating_sub(1);
            let low_res_plan = run.and_then(|r| r.plan().low_res_start().copied());
            let phase0_dims = prepared.latents.dims().to_vec();
            let mut eval_idx = 0usize;
            let latents = candle_gen::run_flow_sampler_spans(
                req.sampler.as_deref(),
                TimestepConvention::OneMinusSigma,
                run_sigmas,
                &spans,
                run,
                run.is_some(),
                prepared.latents,
                seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                |latents, t| -> Result<Tensor> {
                    if latents.dims() != cached_dims.as_slice() {
                        dit_prepared = components.transformer.prepare_conditioning(
                            latents,
                            &cap_feats,
                            &cap_mask,
                            request_attention_plan(req, attention_budget),
                        )?;
                        if let Some((features, mask)) = uncond.as_ref() {
                            uncond_prepared = Some(components.transformer.prepare_conditioning(
                                latents,
                                features,
                                mask,
                                request_attention_plan(req, attention_budget),
                            )?);
                        }
                        cached_dims = latents.dims().to_vec();
                    }
                    let candidate_step = gen_core::sampling::step_index_for_eval(
                        canonical_solver,
                        eval_idx,
                        total_steps,
                    );
                    let is_boundary_endpoint_eval = low_res_plan.is_some_and(|lr| {
                        latents.dims() == phase0_dims.as_slice() && candidate_step >= lr.k
                    });
                    let step_idx = if is_boundary_endpoint_eval {
                        low_res_plan.map_or(candidate_step, |lr| lr.k)
                    } else {
                        eval_idx += 1;
                        candidate_step
                    };
                    predict_cfg_and_pag(
                        &self.device,
                        &components.transformer,
                        latents,
                        t,
                        &dit_prepared,
                        uncond.is_some(),
                        uncond_prepared.as_ref(),
                        guidance,
                        pag,
                        step_idx,
                        total_steps,
                        &req.cancel,
                        attention_budget,
                        transformer_window,
                    )
                },
            )?;
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }

            on_progress(Progress::Decoding);
            let img = match run {
                Some(run) => run.decode_phase(|| {
                    self.decode(&components.vae, pid_decoder.as_ref(), &latents)
                })?,
                None => self.decode(&components.vae, pid_decoder.as_ref(), &latents)?,
            };
            images.push(img);
        }
        if let Some(run) = run {
            run.finish_rendering();
        }
        Ok((images, actual_steps))
    }

    /// Decode the final latents `(1, 16, 1, h, w)` to an RGB8 [`Image`] via the shared [`common::decode`].
    /// The native VAE applies its own `/scaling_factor + shift_factor` un-scale inside `decode`; when a
    /// PiD decoder resolved (epic 7840 / sc-7853) it super-resolves the same squeezed NCHW latent
    /// instead. `postprocess_image` maps the `[-1, 1]` output to `[0, 255]` u8, reading the size from the
    /// tensor.
    fn decode(
        &self,
        vae: &AutoEncoderKL,
        pid: Option<&PidDecoder>,
        latents: &Tensor,
    ) -> Result<Image> {
        common::decode(vae, pid, latents)
    }
}

use candle_gen::loader::dequantized_vae_vb;

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-7284: every production render path builds the DiT's INFERENCE graph. The differentiable
    /// graph (`ZImageTransformer2DModel::new` / `DiT::new`) pins its attention to the materialized
    /// path, so a render built on it never takes FlashAttention. A source-structure check of the
    /// shipped halves of the two render modules: no tensor work.
    #[test]
    fn render_paths_build_the_inference_dit() {
        for (name, source) in [
            ("pipeline.rs", include_str!("pipeline.rs")),
            ("edit.rs", include_str!("edit.rs")),
        ] {
            let shipped = source
                .split("#[cfg(test)]\nmod tests")
                .next()
                .expect("the module has a shipped half");
            for training in ["DiT::new(", "ZImageTransformer2DModel::new("] {
                assert!(
                    !shipped.contains(training),
                    "{name} renders through the differentiable DiT constructor `{training}`"
                );
            }
            assert!(
                shipped.contains("::new_inference("),
                "{name} must build the inference DiT"
            );
        }
    }

    #[test]
    fn deferred_text_phase_rejects_tokenizer_replacement_before_encoder_open() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        gen_core_testkit::write_encoder_contract_fixture(
            &root.join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        let spec = gen_core::LoadSpec::new(WeightsSource::Dir(root.to_path_buf()));
        let source = crate::ENCODER_CONTRACT
            .source_for_load(&spec, root)
            .unwrap();
        let pipeline =
            Pipeline::load_with_text_encoder(root, source, &Device::Cpu, DType::F32, &[], None);
        let tokenizer = root.join("tokenizer/tokenizer.json");
        let replacement = root.join("tokenizer/replacement.json");
        std::fs::copy(&tokenizer, &replacement).unwrap();
        std::fs::rename(replacement, tokenizer).unwrap();

        let error = pipeline
            .load_text_phase()
            .err()
            .expect("request-time parse must reject the replaced tokenizer")
            .to_string();
        assert!(error.contains("pinned weights"), "{error}");
    }

    /// sc-18477: the ComfyUI route must retain the caller's adapter stack in EXACT order with each
    /// scale and kind intact. `load_transformer_cancelable` installs them additively in this order,
    /// so a reordering, a dropped scale, or a coerced kind silently renders a different image.
    #[test]
    fn comfyui_pipeline_preserves_ordered_adapter_stack() {
        use candle_gen::gen_core::{AdapterKind, PinnedWeightsFile};

        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        gen_core_testkit::write_encoder_contract_tokenizer_fixture(root, crate::ENCODER_CONTRACT)
            .unwrap();
        let transformer = root.join("transformer.safetensors");
        let text_encoder = root.join("text_encoder.safetensors");
        let vae = root.join("vae.safetensors");
        for path in [&transformer, &text_encoder, &vae] {
            std::fs::write(path, b"comfyui fixture").unwrap();
        }
        let sources = std::sync::Arc::new(
            crate::comfyui::ComfyuiSources::separate(
                PinnedWeightsFile::pin(&transformer).unwrap(),
                Some(PinnedWeightsFile::pin(&text_encoder).unwrap()),
                PinnedWeightsFile::pin(&vae).unwrap(),
                root.to_path_buf(),
            )
            .unwrap(),
        );
        let tokenizer_source = crate::ENCODER_CONTRACT.tokenizer_for_base(root).unwrap();
        let adapters = vec![
            AdapterSpec::new(PathBuf::from("first.safetensors"), 0.25, AdapterKind::Lora),
            AdapterSpec::new(PathBuf::from("second.safetensors"), 0.75, AdapterKind::Lokr),
        ];

        let pipeline = Pipeline::load_comfyui_with_text_encoder(
            sources,
            None,
            tokenizer_source,
            &Device::Cpu,
            DType::F32,
            &adapters,
            None,
        );
        assert_eq!(pipeline.adapter_specs().len(), 2);
        assert_eq!(pipeline.adapter_specs()[0].path, adapters[0].path);
        assert_eq!(pipeline.adapter_specs()[0].scale, 0.25);
        assert_eq!(pipeline.adapter_specs()[0].kind, AdapterKind::Lora);
        assert_eq!(pipeline.adapter_specs()[1].path, adapters[1].path);
        assert_eq!(pipeline.adapter_specs()[1].scale, 0.75);
        assert_eq!(pipeline.adapter_specs()[1].kind, AdapterKind::Lokr);
    }

    #[test]
    fn registered_reference_pipeline_preserves_adapter_stack_for_identity_init() {
        use candle_gen::gen_core::AdapterKind;

        let adapters = vec![AdapterSpec::new(
            PathBuf::from("identity-style.safetensors"),
            0.65,
            AdapterKind::Lora,
        )];
        let pipeline = Pipeline::load(
            Path::new("snapshot"),
            &Device::Cpu,
            DType::F32,
            &adapters,
            None,
        );
        let request = GenerationRequest {
            prompt: "same person in a new setting".into(),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: Some(0.7),
            }],
            ..Default::default()
        };

        let (_, strength) = resolve_reference(&request)
            .expect("registered Reference conditioning must resolve")
            .expect("identity init carries one reference");
        assert_eq!(strength, Some(0.7));
        assert_eq!(pipeline.adapter_specs().len(), 1);
        assert_eq!(pipeline.adapter_specs()[0].path, adapters[0].path);
        assert_eq!(pipeline.adapter_specs()[0].scale, 0.65);
        assert_eq!(pipeline.adapter_specs()[0].kind, AdapterKind::Lora);
    }

    #[test]
    fn bounded_host_transfer_uses_spatial_rows_and_reassembles_exactly() {
        let values = (0..256).map(|value| value as f32).collect::<Vec<_>>();
        let latents = Tensor::from_vec(values.clone(), (1, 1, 1, 128, 2), &Device::Cpu).unwrap();
        let cancel = CancelFlag::new();
        let (transferred, transfers) =
            bounded_host_latent_transfer(&latents, &cancel, 512, 128).unwrap();
        assert_eq!(transfers, 3, "128 latent rows at a 48-row stride");
        assert_eq!(transferred.dims(), latents.dims());
        assert_eq!(
            transferred.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            values
        );

        let canceled = CancelFlag::new();
        canceled.cancel();
        assert!(matches!(
            bounded_host_latent_transfer(&latents, &canceled, 512, 128),
            Err(CandleError::Canceled)
        ));
    }

    /// **The rung-3 budget is the shared one (SC-15796).** [`CONSTRAINED_ATTN_SCORES_BUDGET`] no longer
    /// declares 64 Mi here, so asserting its value would just restate an alias. What is worth pinning
    /// is that this backend's *production geometry* plans the boundary the shared cross-backend table
    /// declares — 1024² unified stack, B=1, H=30, Sq=Sk=4128 → 64 Mi / (30·4128) = **541 rows**, the
    /// same boundary the MLX lane's rung-3 evidence (SC-15615) was taken at. Move the shared planner or
    /// the shared budget and this goes red; that is what makes the two backends' calibration numbers
    /// comparable rather than two coincidentally-equal literals.
    #[test]
    fn the_production_geometry_plans_the_shared_rung3_boundary() {
        use candle_gen::attention::AttentionBudget;
        let (h, sq) = (30u64, 4128u64);
        let budget =
            AttentionBudget::from_score_elements(CONSTRAINED_ATTN_SCORES_BUDGET as u64, false);
        assert_eq!(budget.query_block_rows(h * sq, sq), 541);

        let declared = gen_core::attention_budget::CROSS_BACKEND_CHUNK_CASES
            .iter()
            .find(|c| {
                c.budget == candle_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET
                    && c.rows_per_query == h * sq
                    && c.sq == sq
            })
            .expect("the shared table must carry the production z-image 1024² geometry");
        assert_eq!(budget.query_block_rows(h * sq, sq), declared.expect_rows);

        // Below the threshold the rung is a no-op: an in-budget call stays one un-chunked pass.
        assert_eq!(budget.query_block_rows(h * 32, 32), 32);
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn constrained_request_pipeline_seam_returns_typed_canceled_without_output() {
        use candle_gen::candle_core::Device;
        use candle_gen::candle_nn::{VarBuilder, VarMap};

        let device = Device::Cpu;
        let mut cfg = DitConfig::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 2;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        cfg.set_use_accelerated_attn(false);
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
        let transformer = DiT::new_inference(&cfg, vb).unwrap();

        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &device).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &device).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &device).unwrap();
        let timestep = Tensor::from_vec(vec![0.5f32], (1,), &device).unwrap();

        let request = GenerationRequest::default();
        request.cancel.cancel();
        let output = transformer.forward_with_attention_plan(
            &prepared.latents,
            &timestep,
            &prepared.cap_feats,
            &prepared.cap_mask,
            request_attention_plan(&request, 2),
        );
        let error = output.expect_err("a canceled constrained request must produce no DiT output");
        assert!(matches!(error, CandleError::Canceled));
        let contract_error: gen_core::Error = error.into();
        assert!(matches!(contract_error, gen_core::Error::Canceled));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::tests::constrained_request_pipeline_seam_returns_typed_canceled_without_output");
    }

    struct DropTag {
        name: &'static str,
        events: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl Drop for DropTag {
        fn drop(&mut self) {
            candle_gen::lock_recover(&self.events).push(self.name);
        }
    }

    /// The custom Z-Image ladder has three physical model lifetimes, not the shared two-phase
    /// text/heavy aggregate. Lock the exact load/use/drop ordering and repeated heavy-phase progress
    /// marker without weights or a GPU.
    #[test]
    fn three_stage_runner_drops_each_model_before_loading_the_next() {
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut progress = Vec::new();
        let output = run_three_stage(
            &CancelFlag::default(),
            &Device::Cpu,
            &mut |p| progress.push(p),
            || {
                candle_gen::lock_recover(&events).push("load_text");
                Ok(DropTag {
                    name: "drop_text",
                    events: events.clone(),
                })
            },
            |_| {
                candle_gen::lock_recover(&events).push("encode");
                Ok(7usize)
            },
            || {
                candle_gen::lock_recover(&events).push("load_dit");
                Ok(DropTag {
                    name: "drop_dit",
                    events: events.clone(),
                })
            },
            |_, encoded, _| {
                assert_eq!(encoded, 7);
                candle_gen::lock_recover(&events).push("denoise");
                Ok(11usize)
            },
            || {
                candle_gen::lock_recover(&events).push("load_vae");
                Ok(DropTag {
                    name: "drop_vae",
                    events: events.clone(),
                })
            },
            |_, latents, _| {
                assert_eq!(latents, 11);
                candle_gen::lock_recover(&events).push("decode");
                Ok(13usize)
            },
        )
        .unwrap();
        assert_eq!(output, 13);
        assert_eq!(
            *candle_gen::lock_recover(&events),
            [
                "load_text",
                "encode",
                "drop_text",
                "load_dit",
                "denoise",
                "drop_dit",
                "load_vae",
                "decode",
                "drop_vae",
            ]
        );
        assert_eq!(
            progress,
            [
                Progress::Loading(LoadPhase::TextEncoder),
                Progress::Loading(LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete,
                Progress::Loading(LoadPhase::Renderer),
                Progress::Loading(LoadPhase::Renderer),
            ]
        );
    }

    /// An error inside a phase still drops that phase's model and never loads the next one. This is
    /// the cache-poisoning regression guard for cancellation/OOM/error exits.
    #[test]
    fn three_stage_runner_cleans_up_on_phase_error() {
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let result: Result<()> = run_three_stage(
            &CancelFlag::default(),
            &Device::Cpu,
            &mut |_| {},
            || {
                candle_gen::lock_recover(&events).push("load_text");
                Ok(DropTag {
                    name: "drop_text",
                    events: events.clone(),
                })
            },
            |_| Err(CandleError::Msg("encode failed".into())),
            || -> Result<DropTag> { panic!("DiT must not load after a text-phase error") },
            |_, (), _| Ok(()),
            || -> Result<DropTag> { panic!("VAE must not load after a text-phase error") },
            |_, (), _| Ok(()),
        );
        assert!(result.is_err());
        assert_eq!(
            *candle_gen::lock_recover(&events),
            ["load_text", "drop_text"],
            "the failed phase must be evicted and later phases must not start"
        );
    }

    /// Cancellation raised at the host-decode boundary must stop decode and still evict the active
    /// decoder. A convolution already running on the host is not interruptible, so the production
    /// route checks this boundary immediately before transferring and decoding the latent.
    #[test]
    fn three_stage_runner_cleans_up_when_decode_is_canceled() {
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let cancel = CancelFlag::default();
        let cancel_during_decode = cancel.clone();
        let result: Result<()> = run_three_stage(
            &cancel,
            &Device::Cpu,
            &mut |_| {},
            || {
                Ok(DropTag {
                    name: "drop_text",
                    events: events.clone(),
                })
            },
            |_| Ok(()),
            || {
                Ok(DropTag {
                    name: "drop_dit",
                    events: events.clone(),
                })
            },
            |_, (), _| Ok(()),
            || {
                candle_gen::lock_recover(&events).push("load_vae");
                Ok(DropTag {
                    name: "drop_vae",
                    events: events.clone(),
                })
            },
            |_, (), _| {
                cancel_during_decode.cancel();
                check_decode(&cancel_during_decode)?;
                candle_gen::lock_recover(&events).push("decode");
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(
            *candle_gen::lock_recover(&events),
            ["drop_text", "drop_dit", "load_vae", "drop_vae",],
            "cancel must prevent host decode and evict the decoder"
        );
    }

    /// `component_is_packed` detects the `quantization` block a packed MLX tier writes into a component
    /// `config.json` (sc-9408) and returns false for a dense config or a missing file — the seam that
    /// routes `load_components` to the packed vs stock models. A *present-but-corrupt* `config.json`
    /// (malformed JSON, e.g. a partial download) errors loudly naming the file rather than silently
    /// falling to the dense path (sc-9426, F-073 sibling). GPU-free (only reads a small JSON file).
    #[test]
    fn component_is_packed_detects_quantization_block() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let packed = dir.join("transformer");
        let dense = dir.join("vae");
        std::fs::create_dir_all(&packed).unwrap();
        std::fs::create_dir_all(&dense).unwrap();
        std::fs::write(
            packed.join("config.json"),
            r#"{"dim": 3840, "quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();
        std::fs::write(dense.join("config.json"), r#"{"latent_channels": 16}"#).unwrap();

        let pipe = Pipeline::load(&dir, &Device::Cpu, DType::F32, &[], None);
        assert!(
            pipe.component_is_packed("transformer").unwrap(),
            "a `quantization` block ⇒ packed tier"
        );
        assert!(
            !pipe.component_is_packed("vae").unwrap(),
            "no `quantization` block ⇒ dense"
        );
        assert!(
            !pipe.component_is_packed("text_encoder").unwrap(),
            "missing config.json ⇒ dense (fixture still loads)"
        );

        // A config.json that is *present but corrupt* (malformed JSON) must error naming the file, NOT
        // silently downgrade the packed component to the dense path (sc-9426 / F-073 sibling).
        let corrupt = dir.join("transformer_bad");
        std::fs::create_dir_all(&corrupt).unwrap();
        std::fs::write(corrupt.join("config.json"), b"{ not json").unwrap();
        let bad_pipe = Pipeline::load(&dir, &Device::Cpu, DType::F32, &[], None);
        let err = bad_pipe
            .component_is_packed("transformer_bad")
            .expect_err("corrupt config.json must error, not fall to dense");
        assert!(
            format!("{err}").contains("config.json"),
            "the error should name the offending file, got: {err}"
        );
    }

    #[test]
    fn streamed_sidecar_preparation_preserves_typed_cancellation() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let transformer = dir.join("transformer");
        std::fs::create_dir_all(&transformer).unwrap();
        std::fs::write(
            transformer.join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([(
                "fixture".to_owned(),
                Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
            )]),
            transformer.join("model.safetensors"),
        )
        .unwrap();

        let pipeline = Pipeline::load(&dir, &Device::Cpu, DType::F32, &[], None);
        let cancel = CancelFlag::new();
        cancel.cancel();
        let error = match pipeline.load_transformer_cancelable(false, true, &cancel) {
            Ok(_) => panic!("a canceled sidecar preparation must not construct a transformer"),
            Err(error) => error,
        };
        assert!(matches!(error, CandleError::Canceled));
        let contract_error: gen_core::Error = error.into();
        assert!(matches!(contract_error, gen_core::Error::Canceled));
        assert!(
            !transformer.join(".candle-device-format-v1").exists(),
            "pre-cancellation must stop before creating the cache"
        );
    }

    /// Parity anchors against `mlx-gen-z-image`: the distilled 4-step default and the /8 16-channel
    /// latent geometry. GPU-free (asserts constants directly).
    #[test]
    fn parity_defaults_match_mlx_provider() {
        assert_eq!(DEFAULT_STEPS, 4);
        assert_eq!(SPATIAL_SCALE, 8);
        assert_eq!(LATENT_CHANNELS, 16);
        assert_eq!(PATCH_SIZE, 2);
    }

    /// Base (non-Turbo) parity constants vs Turbo + the mlx base provider (sc-8414 / mlx sc-8320):
    /// shift 6.0 (Turbo's config is 3.0), default 50 steps (Turbo 4), default CFG 4.0. These are the
    /// load-bearing port values from the base `scheduler_config.json` + the model card. GPU-free.
    #[test]
    fn base_constants_match_the_model_card() {
        assert_eq!(BASE_SCHEDULE_SHIFT, 6.0);
        assert_eq!(BASE_DEFAULT_STEPS, 50);
        assert_eq!(BASE_DEFAULT_GUIDANCE, 4.0);
        // The base scheduler config differs from Turbo only in the static shift.
        let base = base_scheduler_config();
        let turbo = SchedulerConfig::z_image_turbo();
        assert_eq!(base.shift, 6.0);
        assert_eq!(turbo.shift, 3.0);
        assert!(!base.use_dynamic_shifting && !turbo.use_dynamic_shifting);
        assert_eq!(base.num_train_timesteps, turbo.num_train_timesteps);
    }

    /// sc-8646 root-cause guard at the tokenizer seam (no GPU / no model weights — only the snapshot's
    /// `tokenizer/tokenizer.json`): base CFG with an **unset** negative prompt must be able to build an
    /// unconditional embedding. gen-core's [`TextTokenizer::tokenize`] short-circuits an empty prompt to
    /// a `(1, 0)` sequence **before** the chat template is applied (`pad_to_max_length = false`) — which
    /// is why routing the empty uncond through `text_embeddings` errored `z-image: empty prompt`. The
    /// fix ([`Pipeline::uncond_embeddings`]) encodes it via `encode_chat_ids("", true)`, which renders
    /// the QwenInstruct scaffolding around `""` and yields a **non-empty** role-marker token sequence.
    /// Set `Z_IMAGE_SNAPSHOT` or `Z_IMAGE_BASE_SNAPSHOT` (both ship the same Qwen tokenizer).
    #[test]
    #[ignore = "needs Z_IMAGE_SNAPSHOT/Z_IMAGE_BASE_SNAPSHOT for tokenizer.json (no GPU); run with --ignored"]
    fn empty_uncond_tokenizes_via_chat_template() {
        let snap = std::env::var("Z_IMAGE_BASE_SNAPSHOT")
            .or_else(|_| std::env::var("Z_IMAGE_SNAPSHOT"))
            .expect("set Z_IMAGE_SNAPSHOT or Z_IMAGE_BASE_SNAPSHOT to a Z-Image snapshot dir");
        let root = std::path::Path::new(&snap);
        // The shared tokenizer (`common::build_tokenizer`) with the shared config — the same seam the
        // three entry points now use (sc-9002).
        let tok = common::build_tokenizer_from_base(root, "z-image").expect("load tokenizer.json");

        // The trap: an empty prompt short-circuits to (1, 0) BEFORE the chat template is applied.
        assert!(
            tok.tokenize("").unwrap().ids.is_empty(),
            "empty prompt must short-circuit before the chat template (the sc-8646 trap)"
        );
        // The fix now lives in the shared `common::uncond_ids`: an empty negative prompt tokenizes via
        // the QwenInstruct chat template to a non-empty sequence, distinct from a real prompt — while
        // `common::prompt_ids("")` still errors on the empty short-circuit (the trap is real).
        let uncond_ids = common::uncond_ids(&tok, "", "z-image").expect("encode empty uncond");
        assert!(
            !uncond_ids.is_empty(),
            "empty uncond must tokenize via the chat template to a non-empty sequence"
        );
        assert!(
            common::prompt_ids(&tok, "", "z-image").is_err(),
            "an empty prompt through the conditional path must still error"
        );
        let real_ids =
            common::uncond_ids(&tok, "a red fox", "z-image").expect("encode real prompt");
        assert_ne!(uncond_ids, real_ids, "uncond scaffolding != a real prompt");

        // sc-8991 / F-011: the cached tokenizer must yield the SAME ids as a fresh `from_file` load —
        // caching removes the re-parse, never changes tokenization. Cover a real prompt + empty uncond.
        let fresh = common::build_tokenizer_from_base(root, "z-image").expect("fresh tokenizer");
        assert_eq!(
            common::uncond_ids(&tok, "", "z-image").unwrap(),
            common::uncond_ids(&fresh, "", "z-image").unwrap(),
        );
        assert_eq!(
            common::prompt_ids(&tok, "a red fox", "z-image").unwrap(),
            common::prompt_ids(&fresh, "a red fox", "z-image").unwrap(),
        );
    }

    /// The base static **shift=6.0** schedule (built `set_timesteps(steps, None)`) must: have
    /// `num_steps + 1` sigmas, start at max-σ **1.0**, strictly decrease, terminate at 0 — and, the
    /// load-bearing delta vs Turbo, actually apply the shift so its σ table is NOT the linear ramp.
    /// The shift biases the schedule toward high-noise steps (σ at a given fraction is ≥ the linear
    /// value), which is what an undistilled CFG model needs. GPU-free.
    #[test]
    fn base_schedule_applies_shift_six() {
        let steps = 50usize;
        let mut s = FlowMatchEulerDiscreteScheduler::new(base_scheduler_config());
        s.set_timesteps(steps, None);
        assert_eq!(s.sigmas.len(), steps + 1);
        assert!(
            (s.sigmas[0] - 1.0).abs() < 1e-9,
            "max sigma: {}",
            s.sigmas[0]
        );
        assert!(s.sigmas[steps].abs() < 1e-9, "terminal sigma must be 0");
        for w in s.sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {:?}", s.sigmas);
        }
        // Shift actually applied: shift*x/(1+(shift-1)*x) > x for x in (0,1), so the shifted σ table
        // is strictly above the linear ramp at every interior node (and differs from Turbo's table).
        let mut turbo = FlowMatchEulerDiscreteScheduler::new(SchedulerConfig::z_image_turbo());
        turbo.set_timesteps(steps, None);
        for i in 1..steps {
            let linear = 1.0 - (i as f64) / (steps as f64);
            assert!(
                s.sigmas[i] > linear + 1e-9,
                "shift=6.0 must lift σ[{i}]={} above the linear ramp {linear}",
                s.sigmas[i]
            );
            assert!(
                s.sigmas[i] > turbo.sigmas[i] + 1e-9,
                "shift=6.0 σ[{i}]={} must exceed Turbo shift=3.0 σ={}",
                s.sigmas[i],
                turbo.sigmas[i]
            );
        }
        // The DiT timestep the base render feeds (1 − σ, OneMinusSigma) is derived from THIS σ table,
        // so it is consistent by construction — no `timesteps` desync (the Turbo `None`-path speckle
        // bug cannot occur on the base path).
    }

    /// The flow-match Euler schedule the pipeline drives (`set_timesteps(steps, Some(mu))`) must, for
    /// the distilled 4-step config: have `num_steps + 1` sigmas, start at max-σ **1.0**, be strictly
    /// decreasing, and terminate at 0.
    ///
    /// **Regression guard for the speckle bug:** at every step the timestep fed to the DiT
    /// (`(1000 − timesteps[i]) / 1000`, i.e. `current_timestep_normalized`) must equal `1 − σᵢ` (the σ
    /// the Euler step actually uses). The `Some(mu)` call keeps `timesteps` and `sigmas` consistent;
    /// the `None` call would shift `sigmas` without updating `timesteps`, breaking this identity and
    /// leaving residual high-frequency noise in the decode. GPU-free.
    #[test]
    fn flow_match_schedule_keeps_timestep_and_sigma_consistent() {
        // mu for a representative 1024² render: latent 128² → seq (128/2)² = 4096.
        let mu = calculate_shift(
            4096,
            BASE_IMAGE_SEQ_LEN,
            MAX_IMAGE_SEQ_LEN,
            BASE_SHIFT,
            MAX_SHIFT,
        );
        let mut s = FlowMatchEulerDiscreteScheduler::new(SchedulerConfig::z_image_turbo());
        s.set_timesteps(DEFAULT_STEPS, Some(mu));
        assert_eq!(s.sigmas.len(), DEFAULT_STEPS + 1);
        assert!(
            (s.sigmas[0] - 1.0).abs() < 1e-6,
            "max sigma: {}",
            s.sigmas[0]
        );
        assert!(
            (s.sigmas[DEFAULT_STEPS]).abs() < 1e-6,
            "terminal sigma must be 0"
        );
        for w in s.sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {:?}", s.sigmas);
        }
        // The correctness-critical identity: t fed to the DiT == 1 − σ at every step.
        for i in 0..DEFAULT_STEPS {
            let t = (1000.0 - s.timesteps[i]) / 1000.0;
            assert!(
                (t - (1.0 - s.sigmas[i])).abs() < 1e-9,
                "t/σ desync at step {i}: t={t}, 1-σ={}",
                1.0 - s.sigmas[i]
            );
        }
    }

    /// The base img2img start-step law (sc-8646, the fork's `init_time_step` over `Option<f32>`):
    /// `max(1, floor(steps·strength))` for a strength in `(0, 1]`, else `0` (pure txt2img). Higher
    /// strength → later start → fewer denoise steps (Z-Image structure preservation). Pure, no GPU —
    /// the cross-backend-parity contract with `mlx-gen`'s shared `img2img::init_time_step`.
    #[test]
    fn init_time_step_is_the_fork_convention() {
        // None / non-positive strength ⇒ pure txt2img (start 0, reference ignored).
        assert_eq!(init_time_step(50, None), 0);
        assert_eq!(init_time_step(50, Some(0.0)), 0);
        assert_eq!(init_time_step(50, Some(-1.0)), 0);
        // floor(steps·strength), min 1.
        assert_eq!(init_time_step(50, Some(0.6)), 30); // floor(30.0)
        assert_eq!(init_time_step(50, Some(0.01)), 1); // floor(0.5)=0 → max(1,0)=1
        assert_eq!(init_time_step(4, Some(0.6)), 2); // floor(2.4)
        assert_eq!(init_time_step(50, Some(1.0)), 50); // == steps ⇒ empty loop, source round-trip
        assert_eq!(init_time_step(50, Some(2.0)), 50); // clamped above 1
                                                       // Monotone: higher strength ⇒ later (or equal) start.
        let starts: Vec<usize> = [0.1, 0.3, 0.5, 0.7, 0.9]
            .iter()
            .map(|&s| init_time_step(50, Some(s)))
            .collect();
        assert!(starts.windows(2).all(|w| w[0] <= w[1]), "{starts:?}");
    }

    /// `resolve_reference` pulls the single img2img init image + its effective strength from the
    /// request's conditioning (sc-8646): the per-reference strength wins over `req.strength`, a bare
    /// `Reference` falls back to `req.strength`, no `Reference` is `None`, and >1 `Reference` errors.
    /// Pure, no GPU.
    #[test]
    fn resolve_reference_picks_single_ref_and_strength() {
        use candle_gen::gen_core::{Conditioning, Image};
        let img = || Image {
            width: 8,
            height: 8,
            pixels: vec![0u8; 8 * 8 * 3],
        };

        // No conditioning ⇒ txt2img.
        let none = GenerationRequest::default();
        assert!(resolve_reference(&none).unwrap().is_none());

        // Per-reference strength wins over req.strength.
        let per_ref = GenerationRequest {
            strength: Some(0.2),
            conditioning: vec![Conditioning::Reference {
                image: img(),
                strength: Some(0.75),
            }],
            ..Default::default()
        };
        assert_eq!(resolve_reference(&per_ref).unwrap().unwrap().1, Some(0.75));

        // A bare Reference falls back to req.strength.
        let fallback = GenerationRequest {
            strength: Some(0.3),
            conditioning: vec![Conditioning::Reference {
                image: img(),
                strength: None,
            }],
            ..Default::default()
        };
        assert_eq!(resolve_reference(&fallback).unwrap().unwrap().1, Some(0.3));

        // More than one Reference is an error (single img2img init only).
        let two = GenerationRequest {
            conditioning: vec![
                Conditioning::Reference {
                    image: img(),
                    strength: None,
                },
                Conditioning::Reference {
                    image: img(),
                    strength: None,
                },
            ],
            ..Default::default()
        };
        assert!(resolve_reference(&two).is_err());
    }

    /// The img2img blend + reduced-schedule indices the base render loop reads (sc-8646), asserted on
    /// the static shift=6.0 σ table. At start `k`: the loop runs the `sigmas[k..]` tail (so
    /// `steps − k + 1` σ nodes / `steps − k` steps), σ_start = sigmas[k] ∈ (0,1) for interior `k`, and
    /// the flow-match interpolation `x_t = (1−σ)·clean + σ·noise` seeds the loop. Max strength (k=steps)
    /// ⇒ σ_start = 0 ⇒ x_t = clean and a single-node (0-step) tail: the source VAE round-trip. GPU-free.
    #[test]
    fn img2img_reduced_schedule_indices() {
        let steps = 50usize;
        let mut s = FlowMatchEulerDiscreteScheduler::new(base_scheduler_config());
        s.set_timesteps(steps, None);
        let sigmas: Vec<f32> = s.sigmas.iter().map(|&x| x as f32).collect();
        assert_eq!(sigmas.len(), steps + 1);

        // Default strength 0.6 → start 30; the tail runs sigmas[30..] (21 nodes, 20 steps).
        let start = init_time_step(steps, Some(0.6));
        assert_eq!(start, 30);
        let tail = &sigmas[start..];
        assert_eq!(tail.len(), steps - start + 1);
        assert!(
            tail[0] > 0.0 && tail[0] < 1.0,
            "σ_start in (0,1): {}",
            tail[0]
        );
        assert!(tail[tail.len() - 1].abs() < 1e-6, "tail ends at 0");

        // Max strength → start == steps → single-node tail (0 steps), σ_start == 0 ⇒ x_t == clean.
        let full = init_time_step(steps, Some(1.0));
        assert_eq!(full, steps);
        assert_eq!(sigmas[full..].len(), 1);
        assert!(sigmas[full].abs() < 1e-6);
    }

    /// sc-27386: the packed-VAE dequant path maps its shards once and still folds every packed
    /// triple to dense, drops the `.scales`/`.biases` siblings, and passes dense tensors (from any
    /// shard) through cast to the compute dtype.
    #[test]
    fn dequantized_vae_vb_folds_packed_triples_from_one_mapping() -> Result<()> {
        let dev = Device::Cpu;
        let tmp = tempfile::tempdir().unwrap();
        let base = "decoder.mid_block.attentions.0.to_q";
        let weight = Tensor::randn(0f32, 1f32, (4, 64), &dev)?;
        let (wq, scales, biases) = candle_gen::quant::pack_mlx_affine(&weight, 4, 64)?;
        let packed_shard = tmp.path().join("a.safetensors");
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([
                (format!("{base}.weight"), wq),
                (format!("{base}.scales"), scales),
                (format!("{base}.biases"), biases),
            ]),
            &packed_shard,
        )?;
        let dense = Tensor::randn(0f32, 1f32, (3, 2), &dev)?;
        let dense_shard = tmp.path().join("b.safetensors");
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([
                ("decoder.conv_in.weight".to_string(), dense.clone()),
                (
                    "decoder.mid_block.attentions.0.to_v.weight".to_string(),
                    Tensor::from_slice(&[1f32, -2.], (1, 2), &dev)?.to_dtype(DType::F8E4M3)?,
                ),
                (
                    "decoder.mid_block.attentions.0.to_v.weight_scale".to_string(),
                    Tensor::new(3f32, &dev)?,
                ),
            ]),
            &dense_shard,
        )?;
        let files = vec![packed_shard.clone(), dense_shard];

        let vb = dequantized_vae_vb(&files, DType::F32, &dev)?;
        assert!(!vb.contains_tensor(&format!("{base}.scales")));
        assert!(!vb.contains_tensor(&format!("{base}.biases")));
        let reference = VarBuilder::from_backend(
            Box::new(candle_gen::mmap_safetensors(&packed_shard)?),
            DType::F32,
            dev.clone(),
        );
        let expected =
            candle_gen::quant::dequant_packed_to_dense(&reference, base, &dev, DType::F32)?;
        let got = vb.get_unchecked(&format!("{base}.weight"))?;
        assert_eq!(got.to_vec2::<f32>()?, expected.to_vec2::<f32>()?);
        let passed = vb.get_unchecked("decoder.conv_in.weight")?;
        assert_eq!(passed.to_vec2::<f32>()?, dense.to_vec2::<f32>()?);
        let scaled = vb.get_unchecked("decoder.mid_block.attentions.0.to_v.weight")?;
        assert_eq!(scaled.to_vec2::<f32>()?, [[3.0, -6.0]]);
        Ok(())
    }

    #[test]
    fn candle_latent_ops_pag_apply_handles_two_pass_three_pass_and_zero_scale() -> Result<()> {
        let dev = Device::Cpu;
        let ops = candle_gen::CandleLatentOps;
        let cond = Tensor::from_slice(&[2.0f32, 4.0], (1, 2), &dev)?;
        let eps_cfg = Tensor::from_slice(&[3.0f32, 5.0], (1, 2), &dev)?;
        let perturbed = Tensor::from_slice(&[1.0f32, 2.0], (1, 2), &dev)?;

        let two_pass = gen_core::guidance::pag_apply(&ops, &cond, &cond, &perturbed, 1.2)?;
        assert_eq!(two_pass.flatten_all()?.to_vec1::<f32>()?, [3.2f32, 6.4]);

        let three_pass = gen_core::guidance::pag_apply(&ops, &eps_cfg, &cond, &perturbed, 1.2)?;
        assert_eq!(three_pass.flatten_all()?.to_vec1::<f32>()?, [4.2f32, 7.4]);

        let zero_scale = gen_core::guidance::pag_apply(&ops, &eps_cfg, &cond, &perturbed, 0.0)?;
        assert_eq!(zero_scale.flatten_all()?.to_vec1::<f32>()?, [3.0f32, 5.0]);
        Ok(())
    }
}
