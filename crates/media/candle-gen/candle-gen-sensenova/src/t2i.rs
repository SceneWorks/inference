//! Image generation — the candle port of `mlx-gen-sensenova`'s T2I and it2i spines. The registered
//! `Generator` drives non-think text-to-image plus instruction-edit / Character-Studio reference
//! conditioning; VQA and mixed text/image interleave remain direct concrete-model APIs.
//!
//! The flow:
//! 1. Build the `neo1_0` query ([`build_neo1_query`] + [`SYSTEM_MESSAGE_FOR_GEN`] + the no-think
//!    `<think>\n\n</think>\n\n<img>` sentinel), tokenize, and **prefill** it into a KV cache on the
//!    understanding path. With CFG (`cfg_scale > 1`) a second, *uncondition* prefix (`<img>` after an
//!    empty prompt) is prefilled into its own cache.
//! 2. **Denoise** for `num_steps` over the standard flow-matching schedule
//!    ([`apply_time_schedule`]): each step embeds the current noisy image through the gen-path
//!    [`NeoVisionEmbedder`] (channel-first patches) + the timestep (and noise-scale) embedding, runs
//!    the **generation** path over `[cached prefix ++ image block]` use-only (`append=false`), maps
//!    the image hidden states through the [`FmHead`] to a patch latent `x_pred`, forms the
//!    [`velocity`], and takes an [`euler_step`]. CFG blends the condition/uncondition velocities.
//! 3. [`unpatchify`] the final latent → RGB `[1, 3, H, W]` (model space ≈ `[-1, 1]`).
//!
//! The running state of step 2 is therefore the **image itself**, in pixel space — SenseNova-U1 has no
//! VAE — which is what makes [`crate::preview`]'s fit a three-channel one and its per-step frame a
//! pooled view of the state rather than a decoded latent.
//!
//! Deterministic, launch-portable initial noise from a fixed-algorithm CPU RNG (`StdRng`, sc-3673) —
//! same-backend determinism only; cross-backend pixel-equality vs `mlx-gen-sensenova` is NOT a goal.

use std::cell::RefCell;

use candle_gen::candle_core::{Device, IndexOp, Result as CResult, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::driver::{
    run_candle_driver_slices, DriverEvaluationKind, DriverHistoryPolicy, DriverRefusalReasons,
    DriverRunState, DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec,
    SliceTransition, StepHooks,
};
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::render::conditional::{
    run_conditional, ConditionalCeilings, ConditionalExecutor, ConditionalInput, ConditionalPlan,
    ConditionalReceipt, PrefillModelShape, RolloutStop, SourceImageGeometry, TextRollout,
};
use candle_gen::gen_core::{BoundaryState, CancelFlag, GenerationOutput, Image, Progress};
use candle_gen::preview::{PreviewCounter, PreviewHook};
use candle_gen::{CandleError, Result};
use candle_llm::core_llm::token_execution as execution;
use rand::{rngs::StdRng, SeedableRng};

use crate::config::NeoChatConfig;
use crate::distill::DistillLora;
use crate::fm::{
    apply_time_schedule, euler_step, patchify, patchify_channel_first, unpatchify, velocity,
    FmHead, TimestepEmbedder,
};
use crate::qwen3::{KvCache, NagGuide, NegativePrefix, Path, Qwen3Backbone, RopeMask};
use crate::runtime::Sampler;
use crate::text::{
    build_neo1_query, image_indexes, text_indexes, tokens, SenseNovaTokenizer,
    SYSTEM_MESSAGE_FOR_GEN,
};
use crate::vision::NeoVisionEmbedder;

/// Classifier-free-guidance velocity-blend normalisation (`t2i_generate`'s `cfg_norm`). The T2I
/// `Generator` path always uses [`CfgNorm::None`]; the understanding it2i/interleave denoise honours
/// Global/Channel and rejects CFG-Zero* (a T2I-only blend mode), matching the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CfgNorm {
    /// Plain blend `v_uncond + cfg·(v_cond − v_uncond)`.
    #[default]
    None,
    /// Rescale the blended velocity to the condition velocity's global norm.
    Global,
    /// Per-token rescale to the condition velocity's per-token norm.
    Channel,
    /// CFG-Zero* (T2I-only; rejected on the it2i/interleave path).
    CfgZeroStar,
}

/// Knobs for the T2I and understanding (it2i / VQA / interleave) denoise paths (the `t2i_generate`
/// arguments). The T2I `Generator` path drives only `cfg_scale` + plain CFG; the it2i/interleave
/// surface adds `img_cfg_scale` (dual guidance), `cfg_norm`, and `think_mode`.
#[derive(Clone, Copy, Debug)]
pub struct T2iOptions {
    pub cfg_scale: f32,
    /// Image-guidance scale for it2i / interleave (`img_cfg_scale`): edit ≈ 1.0, character ≈ 1.5.
    /// Unused by plain T2I.
    pub img_cfg_scale: f32,
    pub cfg_norm: CfgNorm,
    pub cfg_interval: (f32, f32),
    pub num_steps: usize,
    pub timestep_shift: f32,
    pub enable_timestep_shift: bool,
    pub t_eps: f32,
    pub seed: u64,
    /// Think-mode: interleave reasons (and may emit images) inside a `<think>…</think>` block before
    /// the final answer. Off ⇒ the non-think sentinel is primed so the model answers directly.
    pub think_mode: bool,
    /// Request-selected maximum attention score elements. `None` retains the historical overflow
    /// guard; the memory ladder supplies its smaller measured bound.
    pub attention_score_budget: Option<u64>,
    /// Generation-path decoder blocks materialized together on a deferred load. Ignored by the
    /// understanding path and by eager loads.
    pub transformer_window_size: Option<usize>,
}

impl Default for T2iOptions {
    fn default() -> Self {
        Self {
            cfg_scale: 1.0,
            img_cfg_scale: 1.0,
            cfg_norm: CfgNorm::None,
            cfg_interval: (0.0, 1.0),
            num_steps: 30,
            timestep_shift: 1.0,
            enable_timestep_shift: true,
            t_eps: 0.02,
            seed: 0,
            think_mode: false,
            attention_score_budget: None,
            transformer_window_size: None,
        }
    }
}

/// The result of a [`T2iModel::interleave_gen`] run: the composed text (with `<image>` placeholders
/// where images were generated) and the generated model-space images `[1,3,H,W]` in order.
pub struct InterleaveOutput {
    pub text: String,
    pub images: Vec<Tensor>,
}

impl InterleaveOutput {
    /// Convert composed text and model-space `[1, 3, H, W]` images into typed
    /// [`GenerationOutput::Interleaved`].
    pub fn into_generation_output(self) -> Result<GenerationOutput> {
        let mut decoded = Vec::with_capacity(self.images.len());
        for image in &self.images {
            decoded.push(tensor_to_image(image)?);
        }
        Ok(GenerationOutput::Interleaved {
            text: self.text,
            images: decoded,
        })
    }
}

impl TryFrom<InterleaveOutput> for GenerationOutput {
    type Error = CandleError;

    fn try_from(output: InterleaveOutput) -> Result<Self> {
        output.into_generation_output()
    }
}

/// Guidance regime for [`SenseNovaFmDriver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SenseNovaCfgMode {
    /// Text-to-image: 2-cache CFG (condition / uncondition) with inclusive `[i0, i1]` gate.
    T2i,
    /// Image-conditioned / interleave: 3-cache dual CFG (condition / text-uncond / image-uncond)
    /// with exclusive `(i0, i1) || i0 == 0` gate and post-blend `Global`/`Channel` norm.
    It2i,
}

/// Weights-free velocity forward seam for [`SenseNovaFmDriver`] (`PIPE-7`, `SW-6974`).
pub trait SenseNovaVelocityForward {
    /// Prepare step latent `z` and conditioned token embedding from model-space `image` at `t`.
    fn prepare_step(&self, image: &Tensor, t: f32) -> Result<(Tensor, Tensor)>;
    /// Conditional velocity prediction.
    fn predict_cond(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor>;
    /// Image-conditioned / text-unconditioned velocity prediction (`cache_img` / `cache_tu`).
    fn predict_img(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor>;
    /// Unconditional velocity prediction (`cache_uncond` / `cache_iu`).
    fn predict_uncond(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor>;
    /// Unpatchify stepped latent `next_z` back to `[1, 3, H, W]` model space.
    fn unpatchify_step(&self, next_z: &Tensor) -> Result<Tensor>;
}

/// Typed [`FamilyDriver`] for Candle SenseNova-U1 flow-matching Euler denoising across both T2I and
/// IT2I / interleave passes (`PIPE-7`, `PIPE-14`, `B3`, `SW-6974`).
pub struct SenseNovaFmDriver<F> {
    timesteps: Vec<f32>,
    mode: SenseNovaCfgMode,
    cfg_scale: f32,
    img_cfg_scale: f32,
    has_uncond: bool,
    cfg_norm: CfgNorm,
    cfg_interval: (f32, f32),
    t_eps: f32,
    forward: F,
    support: DriverSupport,
}

impl<F: SenseNovaVelocityForward> SenseNovaFmDriver<F> {
    fn build_support(driver_id: &'static str) -> DriverSupport {
        DriverSupport {
            driver_id,
            arbitrary_slice: true,
            carry_history: true,
            reset_history: true,
            renoise_from_clean: false,
            geometry_change: false,
            read_only_boundary_estimate: false,
            previous_estimate_capture: false,
            // Candle SenseNova uses request-scoped explicit `StdRng` rather than global RNG state.
            uses_global_rng: false,
            refusal_reasons: DriverRefusalReasons {
                renoise_from_clean:
                    "native Candle SenseNova FM driver does not re-noise from clean boundary estimates",
                geometry_change:
                    "native Candle SenseNova FM driver does not support geometry-changing phase boundaries",
                read_only_boundary_estimate:
                    "native Candle SenseNova FM driver does not expose read-only boundary clean estimates",
                ..DriverRefusalReasons::default()
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        driver_id: &'static str,
        timesteps: Vec<f32>,
        mode: SenseNovaCfgMode,
        opts: &T2iOptions,
        has_img: bool,
        has_uncond: bool,
        forward: F,
    ) -> Result<Self> {
        if opts.num_steps == 0 || timesteps.len() != opts.num_steps + 1 {
            return Err(CandleError::Msg(format!(
                "{driver_id}: invalid SenseNova schedule len {} for num_steps={}",
                timesteps.len(),
                opts.num_steps
            )));
        }
        if mode == SenseNovaCfgMode::It2i {
            let (needs_img, needs_uncond) =
                it2i_cache_requirements(opts.cfg_scale, opts.img_cfg_scale);
            if needs_img && !has_img {
                return Err(img_cache_err());
            }
            if needs_uncond && !has_uncond {
                return Err(uncond_cache_err());
            }
            if opts.cfg_norm == CfgNorm::CfgZeroStar {
                return Err(cfg_zero_star_it2i_err());
            }
        }
        Ok(Self {
            timesteps,
            mode,
            cfg_scale: opts.cfg_scale,
            img_cfg_scale: opts.img_cfg_scale,
            has_uncond,
            cfg_norm: opts.cfg_norm,
            cfg_interval: opts.cfg_interval,
            t_eps: opts.t_eps,
            forward,
            support: Self::build_support(driver_id),
        })
    }

    pub fn total_steps(&self) -> usize {
        self.timesteps.len().saturating_sub(1)
    }

    fn guided_velocity(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
        let out_cond = self.forward.predict_cond(z, cond_emb, t)?;
        match self.mode {
            SenseNovaCfgMode::T2i => {
                let needs_cfg = self.cfg_scale > 1.0 && self.has_uncond;
                if needs_cfg && t >= self.cfg_interval.0 && t <= self.cfg_interval.1 {
                    let v_uncond = self.forward.predict_uncond(z, cond_emb, t)?;
                    Ok(cfg_blend(&out_cond, &v_uncond, self.cfg_scale)?)
                } else {
                    Ok(out_cond)
                }
            }
            SenseNovaCfgMode::It2i => {
                let (cfg, img_cfg) = (self.cfg_scale, self.img_cfg_scale);
                let (i0, i1) = self.cfg_interval;
                let use_cfg = (t > i0 && t < i1) || i0 == 0.0;
                candle_gen::execution::policy(
                    "sensenova/t2i/use_cfg",
                    format!("{use_cfg:?}").into(),
                );
                let mut v_pred = if !use_cfg || (cfg == 1.0 && img_cfg == 1.0) {
                    out_cond.clone()
                } else if img_cfg == 1.0 {
                    let oi = self.forward.predict_img(z, cond_emb, t)?;
                    (&oi + ((&out_cond - &oi)? * cfg as f64)?)?
                } else if cfg == img_cfg {
                    let ou = self.forward.predict_uncond(z, cond_emb, t)?;
                    (&ou + ((&out_cond - &ou)? * cfg as f64)?)?
                } else {
                    let oi = self.forward.predict_img(z, cond_emb, t)?;
                    let ou = self.forward.predict_uncond(z, cond_emb, t)?;
                    let a = ((&out_cond - &oi)? * cfg as f64)?;
                    let b = ((&oi - &ou)? * img_cfg as f64)?;
                    ((&ou + &a)? + &b)?
                };
                if (cfg > 1.0 || img_cfg > 1.0) && use_cfg {
                    v_pred = apply_cfg_norm(v_pred, &out_cond, self.cfg_norm)?;
                }
                Ok(v_pred)
            }
        }
    }
}

impl<F: SenseNovaVelocityForward> FamilyDriver<Tensor> for SenseNovaFmDriver<F> {
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Tensor>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Tensor>,
    ) -> candle_gen::gen_core::Result<BoundaryState<Tensor>> {
        let _ = self.t_eps;
        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        let total = self.total_steps();
        if input.span.end > total {
            return Err(candle_gen::gen_core::Error::Unsupported(format!(
                "{}: slice span {:?} exceeds {total} steps",
                self.support.driver_id, input.span
            )));
        }

        let mut image = match input.state {
            BoundaryState::XSigma(img)
            | BoundaryState::CleanEstimate { latent: img, .. }
            | BoundaryState::RouteSpecific { state: img, .. } => img,
        };

        for outer_step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(candle_gen::gen_core::Error::Canceled);
            }
            let t = self.timesteps[outer_step];
            let t_next = self.timesteps[outer_step + 1];
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: t,
                next_sigma: t_next,
            };
            hooks.observe(&info, &image)?;

            let (z, cond_emb) = self
                .forward
                .prepare_step(&image, t)
                .map_err(candle_gen::gen_core::Error::from)?;
            let v_pred = self
                .guided_velocity(&z, &cond_emb, t)
                .map_err(candle_gen::gen_core::Error::from)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);

            let next_z = euler_step(&v_pred, &z, t, t_next)
                .map_err(|e| candle_gen::gen_core::Error::from(CandleError::from(e)))?;
            image = self
                .forward
                .unpatchify_step(&next_z)
                .map_err(candle_gen::gen_core::Error::from)?;
            image = hooks.post_step(&info, image)?;
            hooks.materialize(&info, &image)?;
            state.record_outer_step(outer_step);
            hooks.emit_progress(&info);
        }

        state.finish_slice(input.span.end);
        Ok(BoundaryState::XSigma(image))
    }
}

#[derive(Clone, Copy)]
struct StepPreview<'a> {
    carrier: &'a PreviewHook<'a>,
    counter: &'a PreviewCounter,
}

struct ProductionSenseNovaForward<'a> {
    model: &'a T2iModel,
    grid_h: usize,
    grid_w: usize,
    l: usize,
    cell: usize,
    token_h: usize,
    token_w: usize,
    noise_embed: &'a Option<Tensor>,
    t_eps: f32,
    attention: AttentionPlan<'a>,
    transformer_window: Option<usize>,
    cache_cond: RefCell<&'a mut KvCache>,
    rm_cond: &'a RopeMask,
    cache_img: Option<(RefCell<&'a mut KvCache>, &'a RopeMask)>,
    cache_uncond: Option<(RefCell<&'a mut KvCache>, &'a RopeMask)>,
    nag: Option<NagGuide<'a>>,
}

impl SenseNovaVelocityForward for ProductionSenseNovaForward<'_> {
    fn prepare_step(&self, image: &Tensor, t: f32) -> Result<(Tensor, Tensor)> {
        Ok(self.model.step_cond_embeds(
            image,
            self.grid_h,
            self.grid_w,
            self.l,
            t,
            self.noise_embed,
        )?)
    }

    fn predict_cond(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
        let mut cache = self.cache_cond.borrow_mut();
        // NAG guides the conditional prediction only; it runs with every CFG branch off.
        self.model.predict_v(
            cond_emb,
            self.rm_cond,
            *cache,
            z,
            t,
            self.t_eps,
            self.attention,
            self.transformer_window,
            self.nag,
        )
    }

    fn predict_img(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
        let (cache_cell, rm) = self.cache_img.as_ref().ok_or_else(img_cache_err)?;
        let mut cache = cache_cell.borrow_mut();
        self.model.predict_v(
            cond_emb,
            rm,
            *cache,
            z,
            t,
            self.t_eps,
            self.attention,
            self.transformer_window,
            None,
        )
    }

    fn predict_uncond(&self, z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
        let (cache_cell, rm) = self.cache_uncond.as_ref().ok_or_else(uncond_cache_err)?;
        let mut cache = cache_cell.borrow_mut();
        self.model.predict_v(
            cond_emb,
            rm,
            *cache,
            z,
            t,
            self.t_eps,
            self.attention,
            self.transformer_window,
            None,
        )
    }

    fn unpatchify_step(&self, next_z: &Tensor) -> Result<Tensor> {
        Ok(unpatchify(next_z, self.cell, self.token_h, self.token_w)?)
    }
}

/// The interleave resolution buckets (`examples/interleave/inference.py::SUPPORTED_RESOLUTIONS`) —
/// `(width, height)` per aspect ratio. Document Studio picks one of these. Default `"16:9"`.
pub const INTERLEAVE_RESOLUTIONS: &[(&str, (i32, i32))] = &[
    ("1:1", (1536, 1536)),
    ("16:9", (2048, 1152)),
    ("9:16", (1152, 2048)),
    ("3:2", (1888, 1248)),
    ("2:3", (1248, 1888)),
    ("4:3", (1760, 1312)),
    ("3:4", (1312, 1760)),
    ("1:2", (1088, 2144)),
    ("2:1", (2144, 1088)),
    ("1:3", (864, 2592)),
    ("3:1", (2592, 864)),
];

/// Look up an interleave resolution bucket by aspect-ratio key (e.g. `"16:9"`).
pub fn interleave_resolution_for(ratio: &str) -> Option<(i32, i32)> {
    INTERLEAVE_RESOLUTIONS
        .iter()
        .find(|(r, _)| *r == ratio)
        .map(|(_, wh)| *wh)
}

/// The T2I model: the dual-path backbone plus the flow-matching generation modules.
pub struct T2iModel {
    backbone: Qwen3Backbone,
    gen_vision: NeoVisionEmbedder,
    /// The **understanding**-path vision embedder (`vision_model.embeddings`) used to embed source /
    /// reference / re-encoded generated images for the it2i / VQA / interleave surfaces. `None` for
    /// T2I-only fixtures that omit `vision_model.*` (the registry T2I path never touches it).
    und_vision: Option<NeoVisionEmbedder>,
    fm_head: FmHead,
    timestep_embedder: TimestepEmbedder,
    noise_scale_embedder: Option<TimestepEmbedder>,
    patch_size: usize,
    merge_size: usize,
    noise_scale: f32,
    noise_scale_mode: String,
    noise_scale_base_image_seq_len: f32,
    noise_scale_max_value: f32,
    /// `<IMG_CONTEXT>` / `<img>` / `</img>` ids (the checkpoint constants).
    img_context_id: i32,
    img_start_id: i32,
    img_end_id: i32,
    device: Device,
    prefill_shape: PrefillModelShape,
    cache_token_bytes: u64,
    resident_bytes_estimate: u64,
}

impl T2iModel {
    /// Build from a loaded checkpoint VarBuilder (`language_model.*` + `fm_modules.*`, all f32).
    pub fn from_weights(vb: &VarBuilder, cfg: &NeoChatConfig) -> Result<Self> {
        let backbone = Qwen3Backbone::from_weights(vb, cfg, "language_model")?;
        Self::from_weights_and_backbone(vb, cfg, backbone)
    }

    pub(crate) fn from_weights_with_deferred_gen(
        vb: &VarBuilder<'static>,
        cfg: &NeoChatConfig,
        inventory: crate::memory_strategy::CheckpointInventory,
    ) -> Result<Self> {
        let backbone =
            Qwen3Backbone::from_weights_with_deferred_gen(vb, cfg, "language_model", inventory)?;
        Self::from_weights_and_backbone(vb, cfg, backbone)
    }

    fn from_weights_and_backbone(
        vb: &VarBuilder,
        cfg: &NeoChatConfig,
        backbone: Qwen3Backbone,
    ) -> Result<Self> {
        // `noise_scale_embed` divides each step's conditioning by `noise_scale_max_value`; a
        // zero/negative value would inject NaN/Inf conditioning silently. Reject at load (F-012).
        if cfg.noise_scale_max_value <= 0.0 || cfg.noise_scale_max_value.is_nan() {
            return Err(CandleError::Msg(format!(
                "sensenova: noise_scale_max_value must be > 0 (got {})",
                cfg.noise_scale_max_value
            )));
        }
        let noise_scale_embedder = if cfg.add_noise_scale_embedding {
            Some(TimestepEmbedder::from_weights(
                vb,
                "fm_modules.noise_scale_embedder",
            )?)
        } else {
            None
        };
        // The understanding-path vision embedder is only needed by the it2i / VQA / interleave
        // surfaces; gate on its presence so T2I-only fixtures (no `vision_model.*`) still load.
        let und_vision = if vb.contains_tensor("vision_model.embeddings.patch_embedding.weight") {
            Some(NeoVisionEmbedder::from_weights(
                vb,
                cfg,
                "vision_model.embeddings",
            )?)
        } else {
            None
        };
        Ok(Self {
            backbone,
            gen_vision: NeoVisionEmbedder::from_weights(
                vb,
                cfg,
                "fm_modules.vision_model_mot_gen.embeddings",
            )?,
            und_vision,
            fm_head: FmHead::from_weights(vb, "fm_modules.fm_head")?,
            timestep_embedder: TimestepEmbedder::from_weights(vb, "fm_modules.timestep_embedder")?,
            noise_scale_embedder,
            img_context_id: tokens::IMG_CONTEXT,
            img_start_id: tokens::IMG_START,
            img_end_id: tokens::IMG_END,
            patch_size: cfg.patch_size,
            merge_size: (1.0 / cfg.downsample_ratio).round() as usize,
            noise_scale: cfg.noise_scale,
            noise_scale_mode: cfg.noise_scale_mode.clone(),
            noise_scale_base_image_seq_len: cfg.noise_scale_base_image_seq_len as f32,
            noise_scale_max_value: cfg.noise_scale_max_value,
            device: vb.device().clone(),
            prefill_shape: cfg.prefill_model_shape(),
            cache_token_bytes: cfg.cache_token_bytes_bound(),
            resident_bytes_estimate: cfg.estimated_resident_bytes(),
        })
    }

    /// Merge the 8-step distill LoRA (the `fast` variant): the backbone generation-path projections
    /// (`7 · layers`) + the two FM-head Linears. Returns the total Linears merged.
    pub fn merge_distill_lora(&mut self, lora: &DistillLora) -> Result<usize> {
        let n = self.backbone.merge_distill_lora(lora, "language_model")?;
        Ok(n + self
            .fm_head
            .merge_distill_lora(lora, "fm_modules.fm_head")?)
    }

    /// The patch·merge cell — every image side must be a multiple of this.
    pub fn cell(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Pre-load / loaded architectural shape used by [`ConditionalPlan`].
    pub fn prefill_model_shape(&self) -> PrefillModelShape {
        self.prefill_shape
    }

    fn attention_plan<'a>(
        &self,
        opts: &T2iOptions,
        cancel: Option<&'a CancelFlag>,
    ) -> AttentionPlan<'a> {
        let budget = opts
            .attention_score_budget
            .unwrap_or(candle_gen::ATTN_SCORES_BUDGET as u64)
            .min(candle_gen::ATTN_SCORES_BUDGET as u64);
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(budget, false));
        match cancel {
            Some(cancel) => plan.with_cancel(cancel),
            None => plan,
        }
    }

    /// The resolution-mode noise scale for a `grid_h × grid_w` patch grid (the `t2i_generate`
    /// formula), clamped to `noise_scale_max_value`.
    fn noise_scale_for(&self, grid_h: usize, grid_w: usize) -> f32 {
        let mut scale = self.noise_scale;
        if matches!(
            self.noise_scale_mode.as_str(),
            "resolution" | "dynamic" | "dynamic_sqrt"
        ) {
            let seq = (grid_h * grid_w) as f32 / (self.merge_size * self.merge_size) as f32;
            scale = (seq / self.noise_scale_base_image_seq_len).sqrt() * self.noise_scale;
            if self.noise_scale_mode == "dynamic_sqrt" {
                scale = scale.sqrt();
            }
        }
        scale.min(self.noise_scale_max_value)
    }

    /// Prefill a text query into a fresh understanding-path cache; returns the cache and prefix len.
    fn prefill(&self, ids: &[i32], attention: AttentionPlan<'_>) -> Result<(KvCache, usize)> {
        let embeds = self.backbone.embed(ids)?;
        let (t, h, w) = text_indexes(ids.len());
        let mut cache = self.backbone.new_cache();
        // The returned hidden state is unused (non-think → no logits); we only need the populated
        // cache for the denoise loop's gen-path forwards.
        self.backbone.forward_cached_planned(
            &embeds,
            &t,
            &h,
            &w,
            Path::Und,
            &mut cache,
            true,
            attention,
            None,
        )?;
        Ok((cache, ids.len()))
    }

    /// Build the gen-path [`RopeMask`] for the image block (`image_indexes` for a `token_h × token_w`
    /// grid after `text_len` prefix tokens, block mask at cache prefix `past`).
    fn prepare_gen(
        &self,
        token_h: usize,
        token_w: usize,
        text_len: usize,
        past: usize,
    ) -> CResult<RopeMask> {
        let (it, ih, iw) = image_indexes(token_h, token_w, text_len);
        self.backbone.prepare_rope_mask(&it, &ih, &iw, past)
    }

    /// Gen-path velocity prediction for one diffusion step against a prefilled cache: `forward_prepared`
    /// (Gen, use-only) over the conditioned image block, `fm_head` → `x_pred`, then the velocity.
    #[allow(clippy::too_many_arguments)]
    fn predict_v(
        &self,
        image_embeds: &Tensor,
        rm: &RopeMask,
        cache: &mut KvCache,
        z: &Tensor,
        t: f32,
        t_eps: f32,
        attention: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        nag: Option<NagGuide<'_>>,
    ) -> Result<Tensor> {
        let hidden = self.backbone.forward_prepared_guided(
            image_embeds,
            rm,
            Path::Gen,
            cache,
            false,
            attention,
            transformer_window,
            nag,
        )?;
        let x_pred = self.fm_head.forward(&hidden)?;
        Ok(velocity(&x_pred, z, t, t_eps)?)
    }

    /// Build one denoise step's latent `z` (channel-last patchify at `cell`) and the conditioned image
    /// block `cond = gen_vision(image) + timestep_embed(t) [+ noise_scale_embed]` `[1, L, hidden]`.
    fn step_cond_embeds(
        &self,
        image: &Tensor,
        grid_h: usize,
        grid_w: usize,
        l: usize,
        t: f32,
        noise_embed: &Option<Tensor>,
    ) -> CResult<(Tensor, Tensor)> {
        let cell = self.cell();
        let z = patchify(image, cell)?;
        let pdim = 3 * self.patch_size * self.patch_size;
        let image_input =
            patchify_channel_first(image, self.patch_size)?.reshape((grid_h * grid_w, pdim))?;
        let vis = self.gen_vision.forward(&image_input, &[(grid_h, grid_w)])?;
        let hidden = vis.dim(1)?;
        let vis = vis.reshape((1, l, hidden))?;
        let t_in = Tensor::from_vec(vec![t; l], (l,), &self.device)?;
        let t_tok = self
            .timestep_embedder
            .forward(&t_in)?
            .reshape((1, l, hidden))?;
        let mut cond = (vis + t_tok)?;
        if let Some(ne) = noise_embed {
            cond = (cond + ne)?;
        }
        Ok((z, cond))
    }

    /// The constant noise-scale conditioning token `[1, L, hidden]` (only when a `noise_scale_embedder`
    /// is present), added to every step's timestep embedding.
    fn noise_scale_embed(&self, noise_scale: f32, l: usize) -> CResult<Option<Tensor>> {
        let Some(emb) = &self.noise_scale_embedder else {
            return Ok(None);
        };
        let ns = vec![noise_scale / self.noise_scale_max_value; l];
        let out = emb.forward(&Tensor::from_vec(ns, (l,), &self.device)?)?;
        let hidden = out.dim(1)?;
        Ok(Some(out.reshape((1, l, hidden))?))
    }

    /// Generate an image for `prompt` at `width × height` (both multiples of `patch·merge`). Emits
    /// per-step [`Progress`] and aborts on `cancel`. Returns the model-space image `[1, 3, H, W]`.
    ///
    /// `preview` is the caller's per-step frame seam (epic 16948, sc-16960), taken by **non-`Option`
    /// reference** at every hop between [`crate::SenseNovaGenerator`]'s request and the loop below:
    /// an `Option` here would be blankable at a caller, and this crate drives no shared sampler whose
    /// argument `candle-gen-catalog`'s route inventory could classify instead. Build it with
    /// `crate::preview::t2i_hook` over the request's own sink; an inert sink costs one branch per
    /// step and leaves the render byte-identical.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        width: usize,
        height: usize,
        opts: &T2iOptions,
        nag: Option<NagGuide<'_>>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewHook<'_>,
    ) -> Result<Tensor> {
        let cell = self.cell();
        if !width.is_multiple_of(cell) || !height.is_multiple_of(cell) {
            return Err(CandleError::Msg(format!(
                "sensenova t2i: width/height must be multiples of {cell}, got {width}x{height}"
            )));
        }

        // ---- Condition prefix (no-think sentinel) ----
        let ids_cond = t2i_query_ids(tokenizer, prompt)?;
        check_nag(nag, opts, ids_cond.len())?;
        let attention = self.attention_plan(opts, Some(cancel));
        let (mut cache_cond, text_len, mut cache_uncond, uncond_text_len) =
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let (cache_cond, text_len) = self.prefill(&ids_cond, attention)?;

                    // ---- Uncondition prefix (CFG) ----
                    let needs_cfg = opts.cfg_scale > 1.0;
                    let mut cache_uncond: Option<KvCache> = None;
                    let mut uncond_text_len = 0;
                    if needs_cfg {
                        let query_uncond = format!("{}<img>", build_neo1_query("", ""));
                        let ids_uncond = tokenizer.encode_ids(&query_uncond, true)?;
                        let (cache, plen) = self.prefill(&ids_uncond, attention)?;
                        cache_uncond = Some(cache);
                        uncond_text_len = plen;
                    }
                    Ok((cache_cond, text_len, cache_uncond, uncond_text_len))
                },
            )?;
        let base_noise = gaussian((1, 3, height, width), opts.seed, &self.device)?;
        let image = self.denoise(
            &mut cache_cond,
            text_len,
            cache_uncond.as_mut(),
            uncond_text_len,
            width,
            height,
            &base_noise,
            opts,
            nag,
            cancel,
            on_progress,
            preview,
        )?;
        Ok(image)
    }

    /// Image-conditioned generation for instruction edit and Character Studio. Source images are
    /// decoded RGB tensors `[3,H,W]` in `[0,1]`, already smart-resized to the model's 32-pixel grid.
    /// Text guidance (`cfg_scale`) and image guidance (`img_cfg_scale`) use the same three-cache blend
    /// as the reference implementation and [`Self::interleave_gen`].
    #[allow(clippy::too_many_arguments)]
    pub fn it2i_generate(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        nag: Option<NagGuide<'_>>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewHook<'_>,
    ) -> Result<Tensor> {
        let cell = self.cell();
        if !width.is_multiple_of(cell) || !height.is_multiple_of(cell) {
            return Err(CandleError::Msg(format!(
                "sensenova it2i: width/height must be multiples of {cell}, got {width}x{height}"
            )));
        }
        if images.is_empty() {
            return Err(CandleError::Msg(
                "sensenova it2i requires at least one source image".into(),
            ));
        }
        if opts.think_mode {
            return Err(CandleError::Msg(
                "sensenova it2i: think mode is not available through the image Generator route"
                    .into(),
            ));
        }

        let (pixel_values, grids) = self.it2i_pixels(images)?;

        let (needs_img, needs_uncond) = it2i_cache_requirements(opts.cfg_scale, opts.img_cfg_scale);
        let attention = self.attention_plan(opts, Some(cancel));

        let cond_ids = self.it2i_query_ids(tokenizer, prompt, images.len(), &grids)?;
        let (cond_embeds, cond_t, cond_h, cond_w) =
            self.build_it2i_prefix(&cond_ids, Some(&pixel_values), &grids)?;
        check_nag(nag, opts, block_temporal(&cond_t))?;
        let (mut cache_cond, cond_temporal, mut cache_img, mut cache_uncond) =
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let (cache_cond, _, cond_temporal) =
                        self.prefill_prefix(&cond_embeds, &cond_t, &cond_h, &cond_w, attention)?;

                    let cache_img = if needs_img {
                        let query = format!(
                            "{}<img>",
                            build_neo1_query(&"<image>".repeat(images.len()), "")
                        );
                        let ids = self.build_it2i_query_ids(tokenizer, &query, &grids)?;
                        let (embeds, t, h, w) =
                            self.build_it2i_prefix(&ids, Some(&pixel_values), &grids)?;
                        let (cache, _, temporal) =
                            self.prefill_prefix(&embeds, &t, &h, &w, attention)?;
                        Some((cache, temporal))
                    } else {
                        None
                    };

                    let cache_uncond = if needs_uncond {
                        let query = format!("{}<img>", build_neo1_query("", ""));
                        let ids = tokenizer.encode_ids(&query, true)?;
                        let (embeds, t, h, w) = self.build_it2i_prefix(&ids, None, &[])?;
                        let (cache, _, temporal) =
                            self.prefill_prefix(&embeds, &t, &h, &w, attention)?;
                        Some((cache, temporal))
                    } else {
                        None
                    };
                    Ok((cache_cond, cond_temporal, cache_img, cache_uncond))
                },
            )?;
        let img_temporal = cache_img.as_ref().map_or(0, |(_, temporal)| *temporal);
        let uncond_temporal = cache_uncond.as_ref().map_or(0, |(_, temporal)| *temporal);
        let base_noise = gaussian((1, 3, height, width), opts.seed, &self.device)?;
        self.it2i_denoise(
            &mut cache_cond,
            cond_temporal,
            cache_img.as_mut().map(|(cache, _)| cache),
            img_temporal,
            cache_uncond.as_mut().map(|(cache, _)| cache),
            uncond_temporal,
            width,
            height,
            &base_noise,
            opts,
            nag,
            cancel,
            on_progress,
            preview,
        )
    }

    /// The flow-matching denoise loop, driven via [`SenseNovaFmDriver`] and [`run_candle_driver_slices`].
    /// Returns the final model-space image `[1,3,H,W]`.
    #[allow(clippy::too_many_arguments)]
    fn denoise(
        &self,
        cache_cond: &mut KvCache,
        text_len: usize,
        mut cache_uncond: Option<&mut KvCache>,
        uncond_text_len: usize,
        width: usize,
        height: usize,
        base_noise: &Tensor,
        opts: &T2iOptions,
        nag: Option<NagGuide<'_>>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewHook<'_>,
    ) -> Result<Tensor> {
        let cell = self.cell();
        let token_h = height / cell;
        let token_w = width / cell;
        let attention = self.attention_plan(opts, Some(cancel));
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        let l = token_h * token_w;

        let noise_scale = self.noise_scale_for(grid_h, grid_w);
        let init_image = (base_noise * noise_scale as f64)?;

        let steps = opts.num_steps;
        let timesteps = step_schedule(opts)?;
        candle_gen::execution::schedule("sensenova-euler", &timesteps, "pixel-velocity");
        candle_gen::execution::runtime(init_image.device(), init_image.dtype());
        candle_gen::execution::policy("sensenova_denoise", format!("{opts:?}").into());
        execution::observe_image_schedule(&timesteps);
        execution::observe_document_policy(
            serde_json::json!({"denoise_options":format!("{opts:?}"),"noise_scale_bits":noise_scale.to_bits(),"width":width,"height":height}),
        );
        let noise_embed = self.noise_scale_embed(noise_scale, l)?;

        let needs_cfg = opts.cfg_scale > 1.0 && cache_uncond.is_some();
        // RoPE tables + block mask are invariant across steps for a given cache — build once (F-139).
        let rm_cond = self.prepare_gen(token_h, token_w, text_len, cache_cond.len())?;
        let rm_uncond = match cache_uncond.as_deref() {
            Some(cu) => Some(self.prepare_gen(token_h, token_w, uncond_text_len, cu.len())?),
            None => None,
        };

        let preview_counter = PreviewCounter::with_steps(steps);
        let forward = ProductionSenseNovaForward {
            model: self,
            grid_h,
            grid_w,
            l,
            cell,
            token_h,
            token_w,
            noise_embed: &noise_embed,
            t_eps: opts.t_eps,
            attention,
            transformer_window: opts.transformer_window_size,
            cache_cond: RefCell::new(cache_cond),
            rm_cond: &rm_cond,
            cache_img: None,
            cache_uncond: cache_uncond
                .as_mut()
                .zip(rm_uncond.as_ref())
                .map(|(cu, rm)| (RefCell::new(&mut **cu), rm)),
            nag,
        };
        let driver = SenseNovaFmDriver::new(
            "sensenova_t2i_euler",
            timesteps,
            SenseNovaCfgMode::T2i,
            opts,
            false,
            needs_cfg,
            forward,
        )?;
        let mut state = DriverRunState::new();
        let mut hooks = StepHooks::new(on_progress);
        let mut on_observe = |info: &DriverStepInfo, image: &Tensor| {
            // Emitted BEFORE the step, matching the shared drivers' contract and Ideogram's bespoke
            // loop: the frame shows the state this step is about to advance.
            preview.emit_step(&preview_counter, info.outer_step, image);
            Ok(())
        };
        hooks.on_observe = Some(&mut on_observe);
        let out_state = run_candle_driver_slices(
            &driver,
            [SliceSpec {
                geometry: Some((width as u32, height as u32)),
                ..SliceSpec::full(steps)
            }],
            BoundaryState::XSigma(init_image),
            steps,
            opts.seed,
            cancel,
            None,
            &mut state,
            &mut hooks,
            |_, out, _| Ok(out),
        )?;
        Ok(match out_state {
            BoundaryState::XSigma(img)
            | BoundaryState::CleanEstimate { latent: img, .. }
            | BoundaryState::RouteSpecific { state: img, .. } => img,
        })
    }

    // ===================== understanding path (VQA + interleave) =====================

    /// ImageNet-normalise a source RGB image `[3, H, W]` (f32 in `[0, 1]`) and channel-first patchify
    /// to `[grid_h·grid_w, 3·ps²]` for the understanding vision embedder. Returns the patches and the
    /// `(grid_h, grid_w)` patch grid. `H`/`W` must be multiples of `patch·merge` (use
    /// [`smart_resize`] upstream). The input may live on any device — it is moved to the model's
    /// device first (the worker builds VQA / interleave inputs on CPU; candle treats every
    /// `Device::new_cuda(0)` handle as distinct, so mixing a foreign-device input with the model's
    /// tensors would otherwise error). Mirrors the reference `load_image_native` (ToTensor +
    /// Normalize) + `preprocess_pixel_values`.
    pub fn preprocess_image(&self, rgb: &Tensor) -> CResult<(Tensor, (usize, usize))> {
        let (c, h, w) = rgb.dims3()?;
        if c != 3 {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "sensenova: expected source image [3,H,W], got [{c},{h},{w}]"
            )));
        }
        let cell = self.cell();
        if !h.is_multiple_of(cell) || !w.is_multiple_of(cell) {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "sensenova: source image H/W must be multiples of {cell}, got {h}x{w}"
            )));
        }
        // Relocate to the model's device + dtype (a no-op for the on-device append path).
        let rgb = rgb
            .to_device(&self.device)?
            .to_dtype(candle_gen::candle_core::DType::F32)?;
        let mean = Tensor::from_vec(vec![0.485f32, 0.456, 0.406], (3, 1, 1), &self.device)?;
        let std = Tensor::from_vec(vec![0.229f32, 0.224, 0.225], (3, 1, 1), &self.device)?;
        let norm = rgb.broadcast_sub(&mean)?.broadcast_div(&std)?;
        let (gh, gw) = (h / self.patch_size, w / self.patch_size);
        let patches = patchify_channel_first(&norm.reshape((1, 3, h, w))?, self.patch_size)?
            .reshape((gh * gw, 3 * self.patch_size * self.patch_size))?;
        Ok((patches, (gh, gw)))
    }

    /// Understanding-path vision features for source-image patches `[Σ tokens, llm_hidden]`.
    pub fn und_vision_features(
        &self,
        pixel_values: &Tensor,
        grids: &[(usize, usize)],
    ) -> CResult<Tensor> {
        let und = self.und_vision.as_ref().ok_or_else(|| {
            candle_gen::candle_core::Error::Msg("sensenova: vision_model not loaded".into())
        })?;
        und.forward(pixel_values, grids)
    }

    /// (t, h, w) position rows for a prefix containing source-image blocks (the reference
    /// `get_thw_indexes`): text tokens advance temporal by one; an image-context block shares one
    /// temporal index and carries its **merged-grid** `(row, col)` as `(h, w)`. `grids` are the full
    /// patch grids `(grid_h, grid_w)` per image, in order.
    fn get_thw_indexes(
        &self,
        ids: &[i32],
        grids: &[(usize, usize)],
    ) -> CResult<(Vec<i32>, Vec<i32>, Vec<i32>)> {
        thw_indexes(
            ids,
            grids,
            self.img_start_id,
            self.img_context_id,
            self.merge_size,
        )
    }
}

/// Pure position builder shared by the production it2i prefix path and its token-level regressions.
/// It fails closed when tokenizer-produced image markers disagree with the supplied vision grids;
/// user text can otherwise introduce a reserved `<IMG_CONTEXT>` token before vision features exist.
fn thw_indexes(
    ids: &[i32],
    grids: &[(usize, usize)],
    img_start_id: i32,
    img_context_id: i32,
    merge_size: usize,
) -> CResult<(Vec<i32>, Vec<i32>, Vec<i32>)> {
    let n = ids.len();
    let mut t = Vec::with_capacity(n);
    let mut acc = 0i32;
    for i in 0..n {
        let shift = i32::from(i > 0 && ids[i - 1] == img_start_id);
        let not_img = i32::from(ids[i] != img_context_id);
        acc += shift + not_img;
        t.push(acc - 1);
    }
    // Merged-grid (row=y, col=x) coordinates, concatenated across images in order.
    let mut abs = Vec::new();
    for &(gh, gw) in grids {
        let (mh, mw) = (gh / merge_size, gw / merge_size);
        for idx in 0..(mh * mw) {
            abs.push(((idx / mw) as i32, (idx % mw) as i32));
        }
    }
    let context_count = ids.iter().filter(|&&id| id == img_context_id).count();
    if context_count != abs.len() {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "sensenova it2i: {context_count} <IMG_CONTEXT> tokens but {} merged-grid positions",
            abs.len()
        )));
    }
    let mut h = vec![0i32; n];
    let mut w = vec![0i32; n];
    let mut k = 0usize;
    for i in 0..n {
        if ids[i] == img_context_id {
            let (y, x) = abs.get(k).copied().ok_or_else(|| {
                candle_gen::candle_core::Error::Msg(format!(
                    "sensenova it2i: <IMG_CONTEXT> position {k} has no merged-grid coordinate"
                ))
            })?;
            h[i] = y;
            w[i] = x;
            k += 1;
        }
    }
    Ok((t, h, w))
}

impl T2iModel {
    /// Embed `ids` and splice the understanding vision features into the `<IMG_CONTEXT>` positions
    /// (the reference `_build_it2i_inputs`). Returns the prefix embeds `[1, S, hidden]` and its
    /// `(t, h, w)` rows. Scatter is a one-hot selection matmul (no in-place index assignment).
    #[allow(clippy::type_complexity)]
    fn build_it2i_prefix(
        &self,
        ids: &[i32],
        pixel_values: Option<&Tensor>,
        grids: &[(usize, usize)],
    ) -> CResult<(Tensor, Vec<i32>, Vec<i32>, Vec<i32>)> {
        let s = ids.len();
        let mut embeds = self.backbone.embed(ids)?; // [1, S, H]
        let (t, h, w) = self.get_thw_indexes(ids, grids)?;

        if let Some(pv) = pixel_values {
            let vit = self.und_vision_features(pv, grids)?; // [n_ctx, H]
            let hidden = embeds.dim(2)?;
            let ctx: Vec<usize> = ids
                .iter()
                .enumerate()
                .filter(|(_, &id)| id == self.img_context_id)
                .map(|(i, _)| i)
                .collect();
            let n_ctx = vit.dim(0)?;
            if ctx.len() != n_ctx {
                return Err(candle_gen::candle_core::Error::Msg(format!(
                    "sensenova it2i: {} <IMG_CONTEXT> tokens but {n_ctx} vision tokens",
                    ctx.len()
                )));
            }
            // P [S, n_ctx] one-hot: row = sequence position, col = vision-token index.
            let mut p = vec![0f32; s * n_ctx];
            let mut mask = vec![0f32; s];
            for (k, &pos) in ctx.iter().enumerate() {
                p[pos * n_ctx + k] = 1.0;
                mask[pos] = 1.0;
            }
            let p_arr = Tensor::from_vec(p, (s, n_ctx), &self.device)?;
            let vit_full = p_arr.matmul(&vit)?; // [S, H], 0 off-context
            let keep: Vec<f32> = mask.iter().map(|m| 1.0 - m).collect();
            let keep_mask = Tensor::from_vec(keep, (s, 1), &self.device)?;
            let e2d = embeds.reshape((s, hidden))?;
            embeds = (e2d.broadcast_mul(&keep_mask)? + vit_full)?.reshape((1, s, hidden))?;
        }
        Ok((embeds, t, h, w))
    }

    /// Prefill a prepared prefix (embeds + positions) on the understanding path. Returns the cache,
    /// the last-position logits, and the image-block temporal index (`max(t) + 1`). The last hidden
    /// row is sliced before `lm_head` so the projection materializes one `[1,1,vocab]` row, not the
    /// whole `[1,S,vocab]` prefix.
    fn prefill_prefix(
        &self,
        embeds: &Tensor,
        t: &[i32],
        h: &[i32],
        w: &[i32],
        attention: AttentionPlan<'_>,
    ) -> Result<(KvCache, Vec<f32>, usize)> {
        let mut cache = self.backbone.new_cache();
        let hidden = self.backbone.forward_cached_planned(
            embeds,
            t,
            h,
            w,
            Path::Und,
            &mut cache,
            true,
            attention,
            None,
        )?;
        let s = t.len();
        let last_hidden = hidden.narrow(1, s - 1, 1)?; // [1, 1, H]
        let logits = self.backbone.lm_head(&last_hidden)?; // [1, 1, vocab]
        let vocab = logits.dim(2)?;
        let last = logits.reshape((vocab,))?.to_vec1::<f32>()?;
        let img_temporal = (*t.iter().max().unwrap_or(&0) + 1) as usize;
        Ok((cache, last, img_temporal))
    }

    /// Build + prefill an it2i/VQA prefix (image-conditioned or text-only) and return the cache, the
    /// last-position logits, and the next-token temporal index (`max(t)` — decode starts at `+1`).
    pub fn prefill_it2i_logits(
        &self,
        ids: &[i32],
        pixel_values: Option<&Tensor>,
        grids: &[(usize, usize)],
    ) -> CResult<(KvCache, Vec<f32>, usize)> {
        self.prefill_it2i_logits_planned(
            ids,
            pixel_values,
            grids,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )),
        )
        .map_err(|error| match error {
            CandleError::Candle(error) => error,
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })
    }

    pub(crate) fn prefill_it2i_logits_planned(
        &self,
        ids: &[i32],
        pixel_values: Option<&Tensor>,
        grids: &[(usize, usize)],
        attention: AttentionPlan<'_>,
    ) -> Result<(KvCache, Vec<f32>, usize)> {
        let (embeds, t, h, w) = self.build_it2i_prefix(ids, pixel_values, grids)?;
        let (cache, last, img_temporal) = self.prefill_prefix(&embeds, &t, &h, &w, attention)?;
        Ok((cache, last, img_temporal - 1))
    }

    /// Preprocess it2i source images into the stacked understanding patches and their grids.
    fn it2i_pixels(&self, images: &[Tensor]) -> Result<(Tensor, Vec<(usize, usize)>)> {
        let mut pv_parts = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        for image in images {
            let (patches, grid) = self.preprocess_image(image)?;
            pv_parts.push(patches);
            grids.push(grid);
        }
        let pv_refs: Vec<&Tensor> = pv_parts.iter().collect();
        Ok((Tensor::cat(&pv_refs, 0)?, grids))
    }

    /// The it2i condition query ids for `prompt` over `count` source images: missing `<image>`
    /// markers are prepended (`Image-N:` labels for several unmarked images), then the no-think
    /// sentinel and the image-block opener.
    fn it2i_query_ids(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        count: usize,
        grids: &[(usize, usize)],
    ) -> Result<Vec<i32>> {
        let marker_count = prompt.matches("<image>").count();
        let mut question = prompt.to_owned();
        if count > marker_count {
            let missing = count - marker_count;
            let prefix = if marker_count == 0 && count > 1 {
                (0..count)
                    .map(|index| format!("Image-{}:<image>\n", index + 1))
                    .collect::<String>()
            } else {
                "<image>\n".repeat(missing)
            };
            question = format!("{prefix}{question}");
        }
        self.build_it2i_query_ids(tokenizer, &generation_query(&question), grids)
    }

    /// The NAG negative prefix of a render: `negative_prompt` (with the same source `images` for an
    /// edit) in the condition query, prefilled once into its own cache and laid out against the
    /// image block of `prompt`'s condition query. Every image and step of the render reads it.
    #[allow(clippy::too_many_arguments)]
    pub fn negative_prefix(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        negative_prompt: &str,
        images: &[Tensor],
        opts: &T2iOptions,
        cancel: &CancelFlag,
    ) -> Result<NegativePrefix> {
        let attention = self.attention_plan(opts, Some(cancel));
        if images.is_empty() {
            let positive_temporal = t2i_query_ids(tokenizer, prompt)?.len();
            let ids = t2i_query_ids(tokenizer, negative_prompt)?;
            let embeds = self.backbone.embed(&ids)?;
            let (t, h, w) = text_indexes(ids.len());
            return self.backbone.prefill_negative_prefix(
                &embeds,
                &t,
                &h,
                &w,
                positive_temporal,
                attention,
            );
        }
        let (pixel_values, grids) = self.it2i_pixels(images)?;
        let positive_ids = self.it2i_query_ids(tokenizer, prompt, images.len(), &grids)?;
        let (positive_t, _, _) = self.get_thw_indexes(&positive_ids, &grids)?;
        let ids = self.it2i_query_ids(tokenizer, negative_prompt, images.len(), &grids)?;
        let (embeds, t, h, w) = self.build_it2i_prefix(&ids, Some(&pixel_values), &grids)?;
        self.backbone.prefill_negative_prefix(
            &embeds,
            &t,
            &h,
            &w,
            block_temporal(&positive_t),
            attention,
        )
    }

    /// Build the it2i condition prefix from a `base_query` + per-image patch grids, replacing each
    /// `<image>` marker with `<img><IMG_CONTEXT>×n</img>` (n = merged-grid token count). Mirrors the
    /// reference `_build_it2i_query`.
    fn build_it2i_query_ids(
        &self,
        tokenizer: &SenseNovaTokenizer,
        base_query: &str,
        grids: &[(usize, usize)],
    ) -> Result<Vec<i32>> {
        let mut query = base_query.to_string();
        for &(gh, gw) in grids {
            let n = (gh / self.merge_size) * (gw / self.merge_size);
            let block = format!("<img>{}</img>", "<IMG_CONTEXT>".repeat(n));
            query = query.replacen("<image>", &block, 1);
        }
        tokenizer.encode_ids(&query, true)
    }

    /// Greedy/sampled understanding-path text decode from a prefilled cache. `first_logits` are the
    /// prefix's last-position logits; `t_idx` the prefix's max temporal index. Returns the generated
    /// token ids (stop ids excluded). `cancel`, when supplied, is checked before each decoded token
    /// (sc-9123); a trip surfaces the typed [`CandleError::Canceled`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_text(
        &self,
        first_logits: &[f32],
        cache: &mut KvCache,
        t_idx: usize,
        eos: &[i32],
        max_new_tokens: usize,
        sampler: Sampler,
        cancel: Option<&CancelFlag>,
    ) -> Result<Vec<i32>> {
        let attention = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
            candle_gen::ATTN_SCORES_BUDGET as u64,
            false,
        ));
        self.decode_text_planned(
            first_logits,
            cache,
            t_idx,
            eos,
            max_new_tokens,
            sampler,
            cancel,
            attention,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_text_planned(
        &self,
        first_logits: &[f32],
        cache: &mut KvCache,
        t_idx: usize,
        eos: &[i32],
        max_new_tokens: usize,
        sampler: Sampler,
        cancel: Option<&CancelFlag>,
        attention: AttentionPlan<'_>,
    ) -> Result<Vec<i32>> {
        self.backbone.generate_planned(
            first_logits,
            cache,
            t_idx as i32,
            eos,
            max_new_tokens,
            sampler,
            cancel,
            attention,
        )
    }

    /// VQA / understanding (`chat` / `answer_question`): image(s) + question → understanding-path AR
    /// text generation → answer. The question prefix (empty system message, `<image>` markers
    /// auto-prepended, no-think `<think></think>` primed) is built and prefilled exactly like the
    /// it2i condition prefix, then decoded to the `<|im_end|>` stop. `images` are decoded RGB
    /// `[3,H,W]` in `[0,1]` (sized to multiples of `patch·merge`); an empty slice gives a text-only
    /// question. Returns the decoded answer (special tokens stripped, trimmed).
    ///
    /// `cancel` is the request's cooperative cancellation handle (sc-9123, the candle sibling of
    /// mlx-gen's F-037/sc-9093 change): threaded into the AR decode so a long VQA / understanding
    /// rollout consumed directly by the worker is cancellable per token. Returns the typed
    /// [`CandleError::Canceled`] on trip.
    #[allow(clippy::too_many_arguments)]
    pub fn vqa(
        &self,
        tokenizer: &SenseNovaTokenizer,
        question: &str,
        images: &[Tensor],
        max_new_tokens: usize,
        sampler: Sampler,
        cancel: Option<&CancelFlag>,
    ) -> Result<String> {
        self.vqa_with_options(
            tokenizer,
            question,
            images,
            max_new_tokens,
            sampler,
            &T2iOptions::default(),
            cancel,
        )
    }

    /// Memory-aware VQA entry used by the worker's request-scoped direct runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn vqa_with_options(
        &self,
        tokenizer: &SenseNovaTokenizer,
        question: &str,
        images: &[Tensor],
        max_new_tokens: usize,
        sampler: Sampler,
        opts: &T2iOptions,
        cancel: Option<&CancelFlag>,
    ) -> Result<String> {
        self.vqa_with_options_and_progress(
            tokenizer,
            question,
            images,
            max_new_tokens,
            sampler,
            opts,
            cancel,
            &mut |_| {},
        )
    }

    /// Progress-capable sibling preserving the original entry point.
    #[allow(clippy::too_many_arguments)]
    pub fn vqa_with_options_and_progress(
        &self,
        tokenizer: &SenseNovaTokenizer,
        question: &str,
        images: &[Tensor],
        max_new_tokens: usize,
        sampler: Sampler,
        opts: &T2iOptions,
        cancel: Option<&CancelFlag>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<String> {
        execution::observe_document_policy(
            serde_json::json!({"effective_options":format!("{opts:?}"),"native_route":"sensenova_understanding"}),
        );
        let attention = self.attention_plan(opts, cancel);
        let mut pv_parts = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        for img in images {
            let (p, g) = self.preprocess_image(img)?;
            pv_parts.push(p);
            grids.push(g);
        }
        let pixel_values = if pv_parts.is_empty() {
            None
        } else {
            let refs: Vec<&Tensor> = pv_parts.iter().collect();
            Some(Tensor::cat(&refs, 0)?)
        };

        // Auto-prepend `<image>` markers (the reference `chat` prepends one per missing image).
        let count = question.matches("<image>").count();
        let mut q = question.to_string();
        if images.len() > count {
            let pre = "<image>\n".repeat(images.len() - count);
            q = format!("{pre}{q}");
        }
        // Empty system message + a primed empty `<think></think>` block so the model answers
        // directly without a chain-of-thought (the reference `chat(think=False)`).
        let base = format!("{}<think>\n\n</think>\n\n", build_neo1_query(&q, ""));
        let ids = if images.is_empty() {
            tokenizer.encode_ids(&base, true)?
        } else {
            self.build_it2i_query_ids(tokenizer, &base, &grids)?
        };

        let (mut cache, last_logits, t_idx) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let (cache, last_logits, t_idx) = self.prefill_it2i_logits_planned(
                    &ids,
                    pixel_values.as_ref(),
                    &grids,
                    attention,
                )?;
                Ok((cache, last_logits, t_idx))
            },
        )?;
        on_progress(Progress::ConditioningComplete);
        let toks = self.decode_text_planned(
            &last_logits,
            &mut cache,
            t_idx,
            &[tokens::IM_END],
            max_new_tokens,
            sampler,
            cancel,
            attention,
        )?;
        let u32s: Vec<u32> = toks.iter().map(|&i| i as u32).collect();
        Ok(tokenizer.decode(&u32s, true)?.trim().to_string())
    }

    /// Re-encode a generated image through the **understanding** vision embedder and append it (plus
    /// the `</img>` token) to a text cache, so subsequent text generation attends to it (the
    /// reference `interleave_gen`'s inner `append_image_to_cache`). The generated `image` `[1,3,H,W]`
    /// is mapped model-space→`[0,1]` (`·0.5+0.5`) then ImageNet-normalised. Image tokens take temporal
    /// `t_idx+1` with their merged-grid `(h,w)`; `</img>` takes `t_idx+2`. Returns the next-token
    /// logits and the advanced `t_idx` (`+2`).
    pub fn append_generated_image(
        &self,
        image: &Tensor,
        token_h: usize,
        token_w: usize,
        t_idx: usize,
        cache: &mut KvCache,
    ) -> CResult<(Vec<f32>, usize)> {
        self.append_generated_image_planned(
            image,
            token_h,
            token_w,
            t_idx,
            cache,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )),
        )
        .map_err(|error| match error {
            CandleError::Candle(error) => error,
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_generated_image_planned(
        &self,
        image: &Tensor,
        token_h: usize,
        token_w: usize,
        t_idx: usize,
        cache: &mut KvCache,
        attention: AttentionPlan<'_>,
    ) -> Result<(Vec<f32>, usize)> {
        let (_, _, h, w) = image.dims4()?;
        let raw = image.affine(0.5, 0.5)?.reshape((3, h, w))?; // model-space [-1,1] → [0,1]
        let (patches, (gh, gw)) = self.preprocess_image(&raw)?;
        let vit = self.und_vision_features(&patches, &[(gh, gw)])?; // [n_img, H]
        let n_img = vit.dim(0)?;
        let hidden = vit.dim(1)?;
        let end = self
            .backbone
            .embed(&[self.img_end_id])?
            .reshape((1, hidden))?;
        let embeds = Tensor::cat(&[&vit, &end], 0)?.reshape((1, n_img + 1, hidden))?;

        let ti = t_idx as i32;
        let mut t = vec![ti + 1; n_img];
        t.push(ti + 2);
        let (hh, ww) = merged_grid_position_ids(n_img, token_h, token_w)?;
        let hs = self.backbone.forward_cached_planned(
            &embeds,
            &t,
            &hh,
            &ww,
            Path::Und,
            cache,
            true,
            attention,
            None,
        )?;
        // Slice the kept `</img>` hidden row (index `n_img`) before `lm_head` (F-129).
        let last_hidden = hs.narrow(1, n_img, 1)?; // [1, 1, H]
        let logits = self.backbone.lm_head(&last_hidden)?;
        let vocab = logits.dim(2)?;
        let last = logits.reshape((vocab,))?.to_vec1::<f32>()?;
        Ok((last, t_idx + 2))
    }

    /// The dual-guidance denoise loop (`it2i_generate`'s body) driven via [`SenseNovaFmDriver`] and
    /// [`run_candle_driver_slices`]. `cache_img` / `cache_uncond` (with their image-block temporal
    /// indices) are the optional image-condition / uncondition caches. Returns the final image
    /// `[1,3,H,W]`. Aborts on `cancel` and reports per-step [`Progress`].
    #[allow(clippy::too_many_arguments)]
    fn it2i_denoise(
        &self,
        cache_cond: &mut KvCache,
        cond_t: usize,
        mut cache_img: Option<&mut KvCache>,
        img_t: usize,
        mut cache_uncond: Option<&mut KvCache>,
        uncond_t: usize,
        width: usize,
        height: usize,
        base_noise: &Tensor,
        opts: &T2iOptions,
        nag: Option<NagGuide<'_>>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewHook<'_>,
    ) -> Result<Tensor> {
        let cell = self.cell();
        let token_h = height / cell;
        let token_w = width / cell;
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        let l = token_h * token_w;

        // The denoise guard's cache requirements must match the caller's `needs_*` flags (F-126).
        let (needs_img, needs_uncond) = it2i_cache_requirements(opts.cfg_scale, opts.img_cfg_scale);
        if needs_img && cache_img.is_none() {
            return Err(img_cache_err());
        }
        if needs_uncond && cache_uncond.is_none() {
            return Err(uncond_cache_err());
        }
        // CFG-Zero* is a T2I-only blend mode; reject it on the it2i/interleave path (F-131).
        if opts.cfg_norm == CfgNorm::CfgZeroStar {
            return Err(cfg_zero_star_it2i_err());
        }

        let noise_scale = self.noise_scale_for(grid_h, grid_w);
        let init_image = (base_noise * noise_scale as f64)?;
        let steps = opts.num_steps;
        let timesteps = step_schedule(opts)?;
        candle_gen::execution::schedule("sensenova-euler", &timesteps, "pixel-velocity");
        candle_gen::execution::runtime(init_image.device(), init_image.dtype());
        candle_gen::execution::policy("sensenova_denoise", format!("{opts:?}").into());
        execution::observe_image_schedule(&timesteps);
        execution::observe_document_policy(
            serde_json::json!({"denoise_options":format!("{opts:?}"),"noise_scale_bits":noise_scale.to_bits(),"width":width,"height":height}),
        );
        let noise_embed = self.noise_scale_embed(noise_scale, l)?;

        // RoPE tables + block mask are invariant across steps for a given cache — build once (F-139).
        let rm_cond = self.prepare_gen(token_h, token_w, cond_t, cache_cond.len())?;
        let rm_img = match cache_img.as_deref() {
            Some(c) => Some(self.prepare_gen(token_h, token_w, img_t, c.len())?),
            None => None,
        };
        let rm_uncond = match cache_uncond.as_deref() {
            Some(c) => Some(self.prepare_gen(token_h, token_w, uncond_t, c.len())?),
            None => None,
        };
        let preview_counter = PreviewCounter::with_steps(steps);
        let step_preview = StepPreview {
            carrier: preview,
            counter: &preview_counter,
        };
        let mut driver_state = DriverRunState::new();
        self.run_it2i_driver_slice(
            cache_cond,
            &rm_cond,
            cache_img
                .as_mut()
                .zip(rm_img.as_ref())
                .map(|(c, rm)| (&mut **c, rm)),
            cache_uncond
                .as_mut()
                .zip(rm_uncond.as_ref())
                .map(|(c, rm)| (&mut **c, rm)),
            &noise_embed,
            timesteps,
            grid_h,
            grid_w,
            l,
            token_h,
            token_w,
            width,
            height,
            opts,
            SliceSpec::full(steps),
            steps,
            init_image,
            opts.seed,
            cancel,
            step_preview,
            &mut driver_state,
            nag,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_it2i_driver_slice(
        &self,
        cache_cond: &mut KvCache,
        rm_cond: &RopeMask,
        mut cache_img: Option<(&mut KvCache, &RopeMask)>,
        mut cache_uncond: Option<(&mut KvCache, &RopeMask)>,
        noise_embed: &Option<Tensor>,
        timesteps: Vec<f32>,
        grid_h: usize,
        grid_w: usize,
        l: usize,
        token_h: usize,
        token_w: usize,
        width: usize,
        height: usize,
        opts: &T2iOptions,
        slice: SliceSpec,
        total_steps: usize,
        init_image: Tensor,
        seed: u64,
        cancel: &CancelFlag,
        step_preview: StepPreview<'_>,
        driver_state: &mut DriverRunState,
        nag: Option<NagGuide<'_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Tensor> {
        let attention = self.attention_plan(opts, Some(cancel));
        let has_img = cache_img.is_some();
        let has_uncond = cache_uncond.is_some();
        let forward = ProductionSenseNovaForward {
            model: self,
            grid_h,
            grid_w,
            l,
            cell: self.cell(),
            token_h,
            token_w,
            noise_embed,
            t_eps: opts.t_eps,
            attention,
            transformer_window: opts.transformer_window_size,
            cache_cond: RefCell::new(cache_cond),
            rm_cond,
            cache_img: cache_img
                .as_mut()
                .map(|(c, rm)| (RefCell::new(&mut **c), *rm)),
            cache_uncond: cache_uncond
                .as_mut()
                .map(|(c, rm)| (RefCell::new(&mut **c), *rm)),
            nag,
        };
        let driver = SenseNovaFmDriver::new(
            "sensenova_it2i_euler",
            timesteps,
            SenseNovaCfgMode::It2i,
            opts,
            has_img,
            has_uncond,
            forward,
        )?;
        let preview = step_preview.carrier;
        let preview_counter = step_preview.counter;
        let mut on_observe = |info: &DriverStepInfo, image: &Tensor| {
            preview.emit_step(preview_counter, info.outer_step, image);
            Ok(())
        };
        let mut hooks = StepHooks::new(on_progress);
        hooks.on_observe = Some(&mut on_observe);
        let out_state = run_candle_driver_slices(
            &driver,
            [SliceSpec {
                geometry: Some((width as u32, height as u32)),
                ..slice
            }],
            BoundaryState::XSigma(init_image),
            total_steps,
            seed,
            cancel,
            None,
            driver_state,
            &mut hooks,
            |_, out, _| Ok(out),
        )?;
        Ok(match out_state {
            BoundaryState::XSigma(img)
            | BoundaryState::CleanEstimate { latent: img, .. }
            | BoundaryState::RouteSpecific { state: img, .. } => img,
        })
    }

    /// Interleaved text-image generation (`interleave_gen`) — the **Document Studio** deliverable. A
    /// single rollout that alternates understanding-path text generation and gen-path flow-matching
    /// image generation: text streams until the model emits `<img>`, an image is generated (3-cache
    /// CFG: condition / text-uncondition / image-uncondition) and re-encoded back into the text
    /// caches, then text resumes. `input_images` are optional source images (`[3,H,W]` in `[0,1]`,
    /// 32-aligned); `system_message` is normally `INTERLEAVE_SYSTEM_MESSAGE`. Returns the composed
    /// text (with `<image>` placeholders) and the generated images in order.
    #[allow(clippy::too_many_arguments)]
    pub fn interleave_gen(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        cancel: &CancelFlag,
    ) -> Result<InterleaveOutput> {
        crate::preview::with_inert_t2i_preview(self.cell(), |preview| {
            self.interleave_gen_with_preview(
                tokenizer,
                prompt,
                input_images,
                width,
                height,
                opts,
                system_message,
                max_new_tokens,
                max_images,
                cancel,
                preview,
            )
        })
    }

    /// Interleave with universal progress, preserving the preview-free API.
    #[allow(clippy::too_many_arguments)]
    pub fn interleave_gen_with_progress(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<InterleaveOutput> {
        crate::preview::with_inert_t2i_preview(self.cell(), |preview| {
            self.interleave_gen_with_preview_and_progress(
                tokenizer,
                prompt,
                input_images,
                width,
                height,
                opts,
                system_message,
                max_new_tokens,
                max_images,
                cancel,
                preview,
                on_progress,
            )
        })
    }

    /// Preview-aware sibling of [`Self::interleave_gen`]. The legacy method preserves the original
    /// public signature and delegates here with an inert hook; callers with a preview carrier use
    /// this method to receive frames from the same interleave denoise loop.
    #[allow(clippy::too_many_arguments)]
    pub fn interleave_gen_with_preview(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        cancel: &CancelFlag,
        preview: &PreviewHook<'_>,
    ) -> Result<InterleaveOutput> {
        self.interleave_gen_with_preview_and_progress(
            tokenizer,
            prompt,
            input_images,
            width,
            height,
            opts,
            system_message,
            max_new_tokens,
            max_images,
            cancel,
            preview,
            &mut |_| {},
        )
    }

    /// Progress-capable sibling preserving the original entry point.
    #[allow(clippy::too_many_arguments)]
    pub fn interleave_gen_with_preview_and_progress(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        cancel: &CancelFlag,
        preview: &PreviewHook<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<InterleaveOutput> {
        let (output, _receipt) = self
            .interleave_gen_for_provider_with_preview_and_conditional_receipt(
                crate::MODEL_ID,
                tokenizer,
                prompt,
                input_images,
                width,
                height,
                opts,
                system_message,
                max_new_tokens,
                max_images,
                cancel,
                preview,
                None,
                None,
                on_progress,
            )?;
        Ok(output)
    }

    /// Interleaved generation executed on an explicit pre-load [`ConditionalPlan`] and returning the
    /// realized [`ConditionalReceipt`] alongside [`InterleaveOutput`] (`§6.10`, `B2`, `SW-6974`).
    #[allow(clippy::too_many_arguments)]
    pub fn interleave_gen_with_conditional_receipt(
        &self,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        precompiled_plan: Option<(&ConditionalInput, &ConditionalPlan)>,
        ceilings: Option<ConditionalCeilings>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(InterleaveOutput, ConditionalReceipt)> {
        crate::preview::with_inert_t2i_preview(self.cell(), |carrier| {
            self.interleave_gen_for_provider_with_preview_and_conditional_receipt(
                crate::MODEL_ID,
                tokenizer,
                prompt,
                input_images,
                width,
                height,
                opts,
                system_message,
                max_new_tokens,
                max_images,
                cancel,
                carrier,
                precompiled_plan,
                ceilings,
                on_progress,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn interleave_gen_for_provider_with_conditional_receipt(
        &self,
        provider_id: &str,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        precompiled_plan: Option<(&ConditionalInput, &ConditionalPlan)>,
        ceilings: Option<ConditionalCeilings>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(InterleaveOutput, ConditionalReceipt)> {
        crate::preview::with_inert_t2i_preview(self.cell(), |carrier| {
            self.interleave_gen_for_provider_with_preview_and_conditional_receipt(
                provider_id,
                tokenizer,
                prompt,
                input_images,
                width,
                height,
                opts,
                system_message,
                max_new_tokens,
                max_images,
                cancel,
                carrier,
                precompiled_plan,
                ceilings,
                on_progress,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn interleave_gen_for_provider_with_preview_and_conditional_receipt(
        &self,
        provider_id: &str,
        tokenizer: &SenseNovaTokenizer,
        prompt: &str,
        input_images: &[Tensor],
        width: usize,
        height: usize,
        opts: &T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        cancel: &CancelFlag,
        carrier: &PreviewHook<'_>,
        precompiled_plan: Option<(&ConditionalInput, &ConditionalPlan)>,
        ceilings: Option<ConditionalCeilings>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(InterleaveOutput, ConditionalReceipt)> {
        execution::observe_document_policy(
            serde_json::json!({"effective_options":format!("{opts:?}"),"native_route":"sensenova_understanding"}),
        );
        if opts.cfg_norm == CfgNorm::CfgZeroStar {
            return Err(cfg_zero_star_it2i_err());
        }
        let cell = self.cell();
        if width == 0 || height == 0 || !width.is_multiple_of(cell) || !height.is_multiple_of(cell)
        {
            return Err(CandleError::Msg(format!(
                "sensenova interleave: width/height must be positive multiples of {cell}, got {width}x{height}"
            )));
        }
        let width_u32 = u32::try_from(width)
            .map_err(|_| CandleError::Msg("sensenova interleave: width overflow".into()))?;
        let height_u32 = u32::try_from(height)
            .map_err(|_| CandleError::Msg("sensenova interleave: height overflow".into()))?;
        if let Some(precompiled) = precompiled_plan {
            validate_precompiled_interleave_request(
                provider_id,
                width_u32,
                height_u32,
                opts.seed,
                input_images.len(),
                max_new_tokens,
                max_images,
                opts.num_steps,
                precompiled,
                ceilings.as_ref(),
            )?;
        }
        let mut source_geometries = Vec::with_capacity(input_images.len());
        for img in input_images {
            source_geometries.push(source_image_geometry(img, cell)?);
        }

        let token_h = height / cell;
        let token_w = width / cell;

        let grids_from_sources: Vec<(usize, usize)> = source_geometries
            .iter()
            .map(|g| {
                (
                    (g.height as usize) / self.patch_size,
                    (g.width as usize) / self.patch_size,
                )
            })
            .collect();
        let ([cond_ids, tu_ids, iu_ids], grids) = build_interleave_prefix_ids(
            tokenizer,
            prompt,
            system_message,
            opts.think_mode,
            &grids_from_sources,
            self.merge_size,
        )?;
        let prefill_tokens = [
            u32::try_from(cond_ids.len())
                .map_err(|_| CandleError::Msg("cond prefix overflow".into()))?,
            u32::try_from(tu_ids.len())
                .map_err(|_| CandleError::Msg("tu prefix overflow".into()))?,
            u32::try_from(iu_ids.len())
                .map_err(|_| CandleError::Msg("iu prefix overflow".into()))?,
        ];
        let (compiled_input, compiled_plan) = resolve_interleave_conditional_plan(
            provider_id,
            prompt,
            opts.seed,
            width_u32,
            height_u32,
            &source_geometries,
            prefill_tokens,
            self.prefill_shape,
            max_new_tokens,
            max_images,
            opts.num_steps,
            self.resident_bytes_estimate,
            self.cache_token_bytes,
            precompiled_plan,
            ceilings,
        )?;

        // Source images (optional) preprocessed only after the pre-load plan admits them.
        let mut pv_parts = Vec::with_capacity(input_images.len());
        let mut actual_grids = Vec::with_capacity(input_images.len());
        for img in input_images {
            let (p, g) = self.preprocess_image(img)?;
            pv_parts.push(p);
            actual_grids.push(g);
        }
        debug_assert_eq!(actual_grids, grids);
        let pixel_values = if pv_parts.is_empty() {
            None
        } else {
            let refs: Vec<&Tensor> = pv_parts.iter().collect();
            Some(Tensor::cat(&refs, 0)?)
        };

        let ops = ProductionInterleaveOps {
            model: self,
            tokenizer,
            opts,
            carrier,
            width,
            height,
            token_h,
            token_w,
            source_geometries,
            prefill_tokens,
            cond_ids,
            tu_ids,
            iu_ids,
            pixel_values,
            grids,
        };
        let mut executor = SenseNovaInterleaveExecutor::new(ops, cancel);
        let output = run_conditional(
            &compiled_plan,
            &compiled_input,
            cancel,
            &mut executor,
            on_progress,
        )
        .map_err(CandleError::from)?;
        Ok((
            InterleaveOutput {
                text: output.text,
                images: output.images,
            },
            output.receipt,
        ))
    }
}

/// Default conservative ceilings for unbounded standalone SenseNova interleave calls.
pub fn default_interleave_ceilings() -> ConditionalCeilings {
    ConditionalCeilings::sensenova_default()
}

/// Pre-load / admission source geometry extractor for `[3, H, W]` Candle tensors.
pub fn source_image_geometry(rgb: &Tensor, cell: usize) -> Result<SourceImageGeometry> {
    let (c, h, w) = rgb.dims3()?;
    if c != 3 {
        return Err(CandleError::Msg(format!(
            "sensenova: expected source image [3,H,W], got [{c},{h},{w}]"
        )));
    }
    if h == 0 || w == 0 || cell == 0 || !h.is_multiple_of(cell) || !w.is_multiple_of(cell) {
        return Err(CandleError::Msg(format!(
            "sensenova: source image H/W must be positive multiples of {cell}, got {h}x{w}"
        )));
    }
    let h_u32 =
        u32::try_from(h).map_err(|_| CandleError::Msg("source image height overflow".into()))?;
    let w_u32 =
        u32::try_from(w).map_err(|_| CandleError::Msg("source image width overflow".into()))?;
    let storage_bytes =
        (rgb.elem_count() as u64).saturating_mul(rgb.dtype().size_in_bytes() as u64);
    Ok(SourceImageGeometry {
        width: w_u32,
        height: h_u32,
        storage_bytes,
    })
}

fn build_interleave_query_ids(
    tokenizer: &SenseNovaTokenizer,
    base_query: &str,
    grids: &[(usize, usize)],
    merge_size: usize,
) -> Result<Vec<i32>> {
    if merge_size == 0 {
        return Err(CandleError::Msg(
            "sensenova interleave: merge_size must be > 0".into(),
        ));
    }
    let mut query = base_query.to_owned();
    for &(gh, gw) in grids {
        let n = (gh / merge_size) * (gw / merge_size);
        let block = format!("<img>{}</img>", "<IMG_CONTEXT>".repeat(n));
        query = query.replacen("<image>", &block, 1);
    }
    tokenizer.encode_ids(&query, true)
}

#[allow(clippy::type_complexity)]
fn build_interleave_prefix_ids(
    tokenizer: &SenseNovaTokenizer,
    prompt: &str,
    system_message: &str,
    think_mode: bool,
    grids: &[(usize, usize)],
    merge_size: usize,
) -> Result<([Vec<i32>; 3], Vec<(usize, usize)>)> {
    let mut cond_query = build_neo1_query(prompt, system_message);
    if !think_mode {
        cond_query.push_str("<think>\n\n</think>\n\n");
    }
    let cond_ids = if grids.is_empty() {
        tokenizer.encode_ids(&cond_query, true)?
    } else {
        build_interleave_query_ids(tokenizer, &cond_query, grids, merge_size)?
    };
    let tu_query = build_neo1_query(&"<image>".repeat(grids.len()), "");
    let tu_ids = if grids.is_empty() {
        tokenizer.encode_ids(&tu_query, true)?
    } else {
        build_interleave_query_ids(tokenizer, &tu_query, grids, merge_size)?
    };
    let iu_query = format!("{}<img>", build_neo1_query("", ""));
    let iu_ids = tokenizer.encode_ids(&iu_query, true)?;
    Ok(([cond_ids, tu_ids, iu_ids], grids.to_vec()))
}

/// Validate live request arguments that do not require tokenization against an explicit
/// precompiled `(input, plan)` before entering a runtime scope or preprocessing source images.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_precompiled_interleave_request(
    provider_id: &str,
    width: u32,
    height: u32,
    seed: u64,
    input_image_count: usize,
    max_new_tokens: usize,
    max_images: usize,
    steps_per_image: usize,
    precompiled_plan: (&ConditionalInput, &ConditionalPlan),
    ceilings: Option<&ConditionalCeilings>,
) -> Result<()> {
    let (compiled_input, plan) = precompiled_plan;
    plan.validate().map_err(CandleError::from)?;
    plan.check_input(compiled_input)
        .map_err(CandleError::from)?;
    if let Some(expected_ceilings) = ceilings {
        if plan.ceilings() != expected_ceilings {
            return Err(CandleError::Msg(
                "sensenova interleave: precompiled conditional plan ceilings differ from requested ceilings"
                    .into(),
            ));
        }
    }
    let expected = plan.input();
    let input_image_count = u32::try_from(input_image_count).map_err(|_| {
        CandleError::Msg("sensenova interleave: input_images count overflow".into())
    })?;
    let max_new_tokens = u32::try_from(max_new_tokens)
        .map_err(|_| CandleError::Msg("sensenova interleave: max_new_tokens overflow".into()))?;
    let max_images = u32::try_from(max_images)
        .map_err(|_| CandleError::Msg("sensenova interleave: max_images overflow".into()))?;
    let steps_per_image = u32::try_from(steps_per_image)
        .map_err(|_| CandleError::Msg("sensenova interleave: num_steps overflow".into()))?;
    if expected.provider_id != provider_id {
        return Err(CandleError::Msg(format!(
            "sensenova: precompiled conditional plan targets {:?}, loaded generator is {:?}",
            expected.provider_id, provider_id
        )));
    }
    if expected.width != width || expected.height != height {
        return Err(CandleError::Msg(format!(
            "sensenova interleave: live geometry {width}x{height} differs from precompiled plan {}x{}",
            expected.width, expected.height
        )));
    }
    if expected.seed != seed {
        return Err(CandleError::Msg(format!(
            "sensenova interleave: live seed {seed} differs from precompiled plan {}",
            expected.seed
        )));
    }
    if expected.input_images != input_image_count
        || expected.source_images.len() != input_image_count as usize
    {
        return Err(CandleError::Msg(format!(
            "sensenova interleave: live input_images count {input_image_count} differs from precompiled plan {}",
            expected.input_images
        )));
    }
    if expected.max_new_tokens != max_new_tokens {
        return Err(CandleError::Msg(format!(
            "sensenova interleave: live max_new_tokens {max_new_tokens} differs from precompiled plan {}",
            expected.max_new_tokens
        )));
    }
    if expected.max_images != max_images {
        return Err(CandleError::Msg(format!(
            "sensenova interleave: live max_images {max_images} differs from precompiled plan {}",
            expected.max_images
        )));
    }
    if expected.steps_per_image != steps_per_image {
        return Err(CandleError::Msg(format!(
            "sensenova interleave: live num_steps {steps_per_image} differs from precompiled plan {}",
            expected.steps_per_image
        )));
    }
    Ok(())
}

/// Resolve and admit the active `(ConditionalInput, ConditionalPlan)` for an interleave run
/// before source image tensor preprocessing or backbone execution.
#[allow(clippy::too_many_arguments)]
fn resolve_interleave_conditional_plan(
    provider_id: &str,
    prompt: &str,
    seed: u64,
    width: u32,
    height: u32,
    source_geometries: &[SourceImageGeometry],
    prefill_tokens: [u32; 3],
    shape: PrefillModelShape,
    max_new_tokens: usize,
    max_images: usize,
    steps_per_image: usize,
    model_resident_bytes: u64,
    cache_token_bytes: u64,
    precompiled_plan: Option<(&ConditionalInput, &ConditionalPlan)>,
    ceilings: Option<ConditionalCeilings>,
) -> Result<(ConditionalInput, ConditionalPlan)> {
    let (compiled_input, compiled_plan) = match precompiled_plan {
        Some((compiled_input, plan)) => {
            validate_precompiled_interleave_request(
                provider_id,
                width,
                height,
                seed,
                source_geometries.len(),
                max_new_tokens,
                max_images,
                steps_per_image,
                (compiled_input, plan),
                ceilings.as_ref(),
            )?;
            let (expected_input, _) = compile_interleave_conditional_plan_from_shape(
                provider_id,
                prompt,
                seed,
                width,
                height,
                source_geometries.to_vec(),
                prefill_tokens,
                shape,
                max_new_tokens,
                max_images,
                steps_per_image,
                model_resident_bytes,
                cache_token_bytes,
                Some(plan.ceilings().clone()),
            )?;
            plan.check_input(&expected_input)
                .map_err(CandleError::from)?;
            if compiled_input != &expected_input {
                return Err(CandleError::Msg(
                    "sensenova interleave: precompiled conditional input differs from live execution parameters"
                        .into(),
                ));
            }
            (expected_input, plan.clone())
        }
        None => compile_interleave_conditional_plan_from_shape(
            provider_id,
            prompt,
            seed,
            width,
            height,
            source_geometries.to_vec(),
            prefill_tokens,
            shape,
            max_new_tokens,
            max_images,
            steps_per_image,
            model_resident_bytes,
            cache_token_bytes,
            ceilings,
        )?,
    };
    compiled_plan
        .check_source_images(source_geometries)
        .map_err(CandleError::from)?;
    compiled_plan
        .check_prefill_shape(shape)
        .map_err(CandleError::from)?;
    compiled_plan
        .check_prefill_tokens(prefill_tokens)
        .map_err(CandleError::from)?;
    Ok((compiled_input, compiled_plan))
}

/// Compile a pre-load [`ConditionalPlan`] from pure geometry, token counts, and architectural shape
/// without loading model weights (`§6.10`, `B2`, `SW-6974`).
#[allow(clippy::too_many_arguments)]
pub fn compile_interleave_conditional_plan_from_shape(
    provider_id: &str,
    prompt: &str,
    seed: u64,
    width: u32,
    height: u32,
    source_images: Vec<SourceImageGeometry>,
    prefill_tokens: [u32; 3],
    shape: PrefillModelShape,
    max_new_tokens: usize,
    max_images: usize,
    steps_per_image: usize,
    model_resident_bytes: u64,
    cache_token_bytes: u64,
    ceilings: Option<ConditionalCeilings>,
) -> Result<(ConditionalInput, ConditionalPlan)> {
    ConditionalPlan::compile_sensenova_interleave(
        provider_id,
        prompt,
        seed,
        width,
        height,
        source_images,
        prefill_tokens,
        shape,
        max_new_tokens,
        max_images,
        steps_per_image,
        model_resident_bytes,
        cache_token_bytes,
        ceilings,
    )
    .map_err(CandleError::from)
}

/// Compile a pre-load [`ConditionalPlan`] from `NeoChatConfig` + `SenseNovaTokenizer` (zero
/// weights loaded).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn compile_interleave_conditional_plan(
    provider_id: &str,
    cfg: &NeoChatConfig,
    tokenizer: &SenseNovaTokenizer,
    prompt: &str,
    source_images: Vec<SourceImageGeometry>,
    width: u32,
    height: u32,
    opts: &T2iOptions,
    system_message: &str,
    max_new_tokens: usize,
    max_images: usize,
    model_resident_bytes: u64,
    ceilings: Option<ConditionalCeilings>,
) -> Result<(
    ConditionalInput,
    ConditionalPlan,
    [Vec<i32>; 3],
    Vec<(usize, usize)>,
)> {
    let cell = u32::try_from(cfg.cell())
        .map_err(|_| CandleError::Msg("sensenova interleave: config cell overflow".into()))?;
    for source in &source_images {
        if source.width == 0
            || source.height == 0
            || cell == 0
            || !source.width.is_multiple_of(cell)
            || !source.height.is_multiple_of(cell)
        {
            return Err(CandleError::Msg(format!(
                "sensenova interleave: source image geometry {}x{} must be multiples of {cell}",
                source.width, source.height
            )));
        }
    }
    let grids_in: Vec<(usize, usize)> = source_images
        .iter()
        .map(|s| {
            (
                s.height as usize / cfg.patch_size,
                s.width as usize / cfg.patch_size,
            )
        })
        .collect();
    let ([cond_ids, tu_ids, iu_ids], grids) = build_interleave_prefix_ids(
        tokenizer,
        prompt,
        system_message,
        opts.think_mode,
        &grids_in,
        cfg.merge_size(),
    )?;
    let prefill_tokens = [
        u32::try_from(cond_ids.len())
            .map_err(|_| CandleError::Msg("cond prefix overflow".into()))?,
        u32::try_from(tu_ids.len()).map_err(|_| CandleError::Msg("tu prefix overflow".into()))?,
        u32::try_from(iu_ids.len()).map_err(|_| CandleError::Msg("iu prefix overflow".into()))?,
    ];
    let resident = if model_resident_bytes > 0 {
        model_resident_bytes
    } else {
        cfg.estimated_resident_bytes()
    };
    let (input, plan) = compile_interleave_conditional_plan_from_shape(
        provider_id,
        prompt,
        opts.seed,
        width,
        height,
        source_images,
        prefill_tokens,
        cfg.prefill_model_shape(),
        max_new_tokens,
        max_images,
        opts.num_steps,
        resident,
        cfg.cache_token_bytes_bound(),
        ceilings,
    )?;
    Ok((input, plan, [cond_ids, tu_ids, iu_ids], grids))
}

/// Compile a pre-load [`ConditionalPlan`] directly from a SenseNova snapshot directory before
/// deserializing any `.safetensors` weights (`§6.10`). Reads only `config.json`, `tokenizer.json`,
/// and snapshot byte metadata.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn pre_load_interleave_conditional_plan(
    provider_id: &str,
    snapshot_dir: &std::path::Path,
    prompt: &str,
    source_images: Vec<SourceImageGeometry>,
    width: u32,
    height: u32,
    opts: &T2iOptions,
    system_message: &str,
    max_new_tokens: usize,
    max_images: usize,
    ceilings: Option<ConditionalCeilings>,
) -> Result<(
    ConditionalInput,
    ConditionalPlan,
    [Vec<i32>; 3],
    Vec<(usize, usize)>,
)> {
    let cfg = NeoChatConfig::from_dir(snapshot_dir)?;
    let tokenizer = SenseNovaTokenizer::from_dir(snapshot_dir)?;
    let resident = candle_gen::gen_core::weightsmeta::safetensors_dir_bytes(snapshot_dir);
    compile_interleave_conditional_plan(
        provider_id,
        &cfg,
        &tokenizer,
        prompt,
        source_images,
        width,
        height,
        opts,
        system_message,
        max_new_tokens,
        max_images,
        resident,
        ceilings,
    )
}

/// Prefilled 3-cache interleave state returned by [`SenseNovaInterleaveOps::prefill_all`].
pub struct InterleavePrefill<C> {
    pub caches: [C; 3],
    pub segment_logits: Vec<f32>,
    pub t_cond: usize,
    pub t_tu: usize,
    pub iu_max: usize,
}

/// Backend operation seam for [`SenseNovaInterleaveExecutor`] (`ConditionalExecutor` impl),
/// enabling both production [`T2iModel`] execution and weights-free Tier 0 runner verification
/// over the exact same state machine and [`SenseNovaFmDriver`] slice contract (`§6.10`, `B2`).
pub trait SenseNovaInterleaveOps {
    type Cache;
    type ImageState;

    fn source_images(&self) -> Result<Vec<SourceImageGeometry>>;
    fn prefill_model_shape(&self) -> Result<PrefillModelShape>;
    fn prefill_token_counts(&self) -> Result<[u32; 3]>;

    fn prefill_all(&mut self, cancel: &CancelFlag) -> Result<InterleavePrefill<Self::Cache>>;

    fn rollout_segment(
        &mut self,
        segment_logits: &[f32],
        cond_cache: &mut Self::Cache,
        t_cond: usize,
        granted_draws: u32,
        cancel: &CancelFlag,
    ) -> Result<(TextRollout, usize)>;

    #[allow(clippy::too_many_arguments)]
    fn begin_image(
        &mut self,
        caches: &mut [Self::Cache; 3],
        t_cond: &mut usize,
        t_tu: &mut usize,
        iu_max: usize,
        image_idx: u32,
        cancel: &CancelFlag,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Self::ImageState>;

    #[allow(clippy::too_many_arguments)]
    fn denoise_step(
        &mut self,
        caches: &mut [Self::Cache; 3],
        state: &mut Self::ImageState,
        image_idx: u32,
        step: u32,
        cancel: &CancelFlag,
    ) -> Result<()>;

    fn finish_image(&mut self, state: Self::ImageState) -> Result<Tensor>;

    fn append_feedback(
        &mut self,
        caches: &mut [Self::Cache; 3],
        t_cond: &mut usize,
        t_tu: &mut usize,
        output: &Tensor,
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>>;
}

pub struct InterleaveContext<ImageState> {
    segment_logits: Vec<f32>,
    t_cond: usize,
    t_tu: usize,
    iu_max: usize,
    active_image: Option<ImageState>,
}

pub struct SenseNovaInterleaveExecutor<'c, O> {
    ops: O,
    cancel: &'c CancelFlag,
}

impl<'c, O> SenseNovaInterleaveExecutor<'c, O> {
    pub fn new(ops: O, cancel: &'c CancelFlag) -> Self {
        Self { ops, cancel }
    }
}

impl<O: SenseNovaInterleaveOps> ConditionalExecutor for SenseNovaInterleaveExecutor<'_, O> {
    type Cache = O::Cache;
    type Context = InterleaveContext<O::ImageState>;
    type Image = Tensor;

    fn source_images(&self) -> candle_gen::gen_core::Result<Vec<SourceImageGeometry>> {
        self.ops.source_images().map_err(Into::into)
    }

    fn prefill_model_shape(&self) -> candle_gen::gen_core::Result<PrefillModelShape> {
        self.ops.prefill_model_shape().map_err(Into::into)
    }

    fn prefill_token_counts(&self) -> candle_gen::gen_core::Result<[u32; 3]> {
        self.ops.prefill_token_counts().map_err(Into::into)
    }

    fn image_placeholder(&self) -> &'static str {
        "<image>"
    }

    fn prefill(
        &mut self,
        plan: &ConditionalPlan,
    ) -> candle_gen::gen_core::Result<(Self::Context, [Self::Cache; 3])> {
        self.prefill_with_progress(plan, &mut |_| {})
    }

    fn prefill_with_progress(
        &mut self,
        _plan: &ConditionalPlan,
        progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<(Self::Context, [Self::Cache; 3])> {
        candle_gen::gen_core::with_prompt_encoding(progress, || {
            let prefill = self
                .ops
                .prefill_all(self.cancel)
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok((
                InterleaveContext {
                    segment_logits: prefill.segment_logits,
                    t_cond: prefill.t_cond,
                    t_tu: prefill.t_tu,
                    iu_max: prefill.iu_max,
                    active_image: None,
                },
                prefill.caches,
            ))
        })
    }

    fn rollout(
        &mut self,
        context: &mut Self::Context,
        caches: &mut [Self::Cache; 3],
        granted_draws: u32,
    ) -> candle_gen::gen_core::Result<TextRollout> {
        let (segment, next_t_cond) = self
            .ops
            .rollout_segment(
                &context.segment_logits,
                &mut caches[0],
                context.t_cond,
                granted_draws,
                self.cancel,
            )
            .map_err(candle_gen::gen_core::Error::from)?;
        context.t_cond = next_t_cond;
        Ok(segment)
    }

    fn denoise_step(
        &mut self,
        context: &mut Self::Context,
        caches: &mut [Self::Cache; 3],
        image: u32,
        step: u32,
    ) -> candle_gen::gen_core::Result<()> {
        self.denoise_step_with_progress(context, caches, image, step, &mut |_| {})
    }

    fn denoise_step_with_progress(
        &mut self,
        context: &mut Self::Context,
        caches: &mut [Self::Cache; 3],
        image: u32,
        step: u32,
        progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<()> {
        if step == 0 {
            let state = self
                .ops
                .begin_image(
                    caches,
                    &mut context.t_cond,
                    &mut context.t_tu,
                    context.iu_max,
                    image,
                    self.cancel,
                    progress,
                )
                .map_err(candle_gen::gen_core::Error::from)?;
            context.active_image = Some(state);
        }
        let active = context.active_image.as_mut().ok_or_else(|| {
            candle_gen::gen_core::Error::Msg(
                "sensenova interleave: missing active image state".into(),
            )
        })?;
        self.ops
            .denoise_step(caches, active, image, step, self.cancel)
            .map_err(candle_gen::gen_core::Error::from)
    }

    fn finish_image(
        &mut self,
        context: &mut Self::Context,
        _image: u32,
    ) -> candle_gen::gen_core::Result<Self::Image> {
        let active = context.active_image.take().ok_or_else(|| {
            candle_gen::gen_core::Error::Msg(
                "sensenova interleave: finish_image called before denoise".into(),
            )
        })?;
        self.ops
            .finish_image(active)
            .map_err(candle_gen::gen_core::Error::from)
    }

    fn feedback(
        &mut self,
        context: &mut Self::Context,
        caches: &mut [Self::Cache; 3],
        image: u32,
        output: &Self::Image,
    ) -> candle_gen::gen_core::Result<()> {
        self.feedback_with_progress(context, caches, image, output, &mut |_| {})
    }

    fn feedback_with_progress(
        &mut self,
        context: &mut Self::Context,
        caches: &mut [Self::Cache; 3],
        _image: u32,
        output: &Self::Image,
        progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<()> {
        candle_gen::gen_core::with_prompt_encoding(progress, || {
            context.segment_logits = self
                .ops
                .append_feedback(
                    caches,
                    &mut context.t_cond,
                    &mut context.t_tu,
                    output,
                    self.cancel,
                )
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(())
        })
    }
}

struct ProductionDenoiseState {
    image: Tensor,
    grid_h: usize,
    grid_w: usize,
    l: usize,
    timesteps: Vec<f32>,
    noise_embed: Option<Tensor>,
    rm_cond: RopeMask,
    rm_tu: RopeMask,
    rm_iu: RopeMask,
    driver_state: DriverRunState,
    counter: PreviewCounter,
}

struct ProductionInterleaveOps<'a> {
    model: &'a T2iModel,
    tokenizer: &'a SenseNovaTokenizer,
    opts: &'a T2iOptions,
    carrier: &'a PreviewHook<'a>,
    width: usize,
    height: usize,
    token_h: usize,
    token_w: usize,
    source_geometries: Vec<SourceImageGeometry>,
    prefill_tokens: [u32; 3],
    cond_ids: Vec<i32>,
    tu_ids: Vec<i32>,
    iu_ids: Vec<i32>,
    pixel_values: Option<Tensor>,
    grids: Vec<(usize, usize)>,
}

impl SenseNovaInterleaveOps for ProductionInterleaveOps<'_> {
    type Cache = KvCache;
    type ImageState = ProductionDenoiseState;

    fn source_images(&self) -> Result<Vec<SourceImageGeometry>> {
        Ok(self.source_geometries.clone())
    }

    fn prefill_model_shape(&self) -> Result<PrefillModelShape> {
        Ok(self.model.prefill_model_shape())
    }

    fn prefill_token_counts(&self) -> Result<[u32; 3]> {
        Ok(self.prefill_tokens)
    }

    fn prefill_all(&mut self, cancel: &CancelFlag) -> Result<InterleavePrefill<KvCache>> {
        let attention = self.model.attention_plan(self.opts, Some(cancel));
        let (cache_cond, cond_logits, t_cond) = self.model.prefill_it2i_logits_planned(
            &self.cond_ids,
            self.pixel_values.as_ref(),
            &self.grids,
            attention,
        )?;
        let (cache_tu, _, t_tu) = self.model.prefill_it2i_logits_planned(
            &self.tu_ids,
            self.pixel_values.as_ref(),
            &self.grids,
            attention,
        )?;
        let (cache_iu, _, iu_max) =
            self.model
                .prefill_it2i_logits_planned(&self.iu_ids, None, &[], attention)?;
        Ok(InterleavePrefill {
            caches: [cache_cond, cache_tu, cache_iu],
            segment_logits: cond_logits,
            t_cond,
            t_tu,
            iu_max,
        })
    }

    fn rollout_segment(
        &mut self,
        segment_logits: &[f32],
        cond_cache: &mut KvCache,
        t_cond: usize,
        granted_draws: u32,
        cancel: &CancelFlag,
    ) -> Result<(TextRollout, usize)> {
        let attention = self.model.attention_plan(self.opts, Some(cancel));
        let rollout = self.model.backbone.rollout_planned(
            segment_logits,
            cond_cache,
            t_cond as i32,
            &[tokens::IM_END, self.model.img_start_id],
            granted_draws as usize,
            Sampler::Greedy,
            Some(cancel),
            attention,
        )?;
        let gen_tokens = rollout.tokens;
        let emitted = u32::try_from(gen_tokens.len())
            .map_err(|_| CandleError::Msg("sensenova rollout token count overflow".into()))?;
        let text = if gen_tokens.is_empty() {
            String::new()
        } else {
            let u32s: Vec<u32> = gen_tokens.iter().map(|&i| i as u32).collect();
            self.tokenizer.decode(&u32s, true)?
        };
        let stop = if rollout.stop == Some(self.model.img_start_id) {
            RolloutStop::Image
        } else if rollout.stop.is_some() {
            RolloutStop::End
        } else {
            RolloutStop::Exhausted
        };
        Ok((
            TextRollout {
                text,
                emitted,
                stop,
            },
            t_cond + gen_tokens.len(),
        ))
    }

    fn begin_image(
        &mut self,
        caches: &mut [KvCache; 3],
        t_cond: &mut usize,
        t_tu: &mut usize,
        iu_max: usize,
        image_idx: u32,
        cancel: &CancelFlag,
        _progress: &mut dyn FnMut(Progress),
    ) -> Result<ProductionDenoiseState> {
        let attention = self.model.attention_plan(self.opts, Some(cancel));
        self.model.backbone.decode_logits_planned(
            self.model.img_start_id,
            (*t_cond + 1) as i32,
            &mut caches[0],
            attention,
        )?;
        *t_cond += 1;
        self.model.backbone.decode_logits_planned(
            self.model.img_start_id,
            (*t_tu + 1) as i32,
            &mut caches[1],
            attention,
        )?;
        *t_tu += 1;

        let idx = image_idx as usize;
        let base_noise = gaussian(
            (1, 3, self.height, self.width),
            self.opts.seed.wrapping_add(idx as u64),
            &self.model.device,
        )?;
        execution::observe_document_image(
            idx,
            "rand-StdRng-seeded-normal-v1",
            Some(self.opts.seed.wrapping_add(idx as u64)),
            None,
        );
        let grid_h = self.height / self.model.patch_size;
        let grid_w = self.width / self.model.patch_size;
        let l = self.token_h * self.token_w;
        let noise_scale = self.model.noise_scale_for(grid_h, grid_w);
        let image = (&base_noise * noise_scale as f64)?;
        let timesteps = step_schedule(self.opts)?;
        candle_gen::execution::schedule("sensenova-euler", &timesteps, "pixel-velocity");
        candle_gen::execution::runtime(image.device(), image.dtype());
        candle_gen::execution::policy("sensenova_denoise", format!("{:?}", self.opts).into());
        execution::observe_image_schedule(&timesteps);
        execution::observe_document_policy(
            serde_json::json!({"denoise_options":format!("{:?}", self.opts),"noise_scale_bits":noise_scale.to_bits(),"width":self.width,"height":self.height}),
        );
        let noise_embed = self.model.noise_scale_embed(noise_scale, l)?;
        let rm_cond =
            self.model
                .prepare_gen(self.token_h, self.token_w, *t_cond + 1, caches[0].len())?;
        let rm_tu =
            self.model
                .prepare_gen(self.token_h, self.token_w, *t_tu + 1, caches[1].len())?;
        let rm_iu =
            self.model
                .prepare_gen(self.token_h, self.token_w, iu_max + 1, caches[2].len())?;
        Ok(ProductionDenoiseState {
            image,
            grid_h,
            grid_w,
            l,
            timesteps,
            noise_embed,
            rm_cond,
            rm_tu,
            rm_iu,
            driver_state: DriverRunState::new(),
            counter: PreviewCounter::with_steps(self.opts.num_steps),
        })
    }

    fn denoise_step(
        &mut self,
        caches: &mut [KvCache; 3],
        state: &mut ProductionDenoiseState,
        image_idx: u32,
        step: u32,
        cancel: &CancelFlag,
    ) -> Result<()> {
        let [cache_cond, cache_tu, cache_iu] = caches;
        let current = std::mem::replace(
            &mut state.image,
            Tensor::zeros(
                (1,),
                candle_gen::candle_core::DType::F32,
                &self.model.device,
            )?,
        );
        let step_usize = step as usize;
        let slice = SliceSpec {
            pass: image_idx as usize,
            phase: 0,
            span: step_usize..step_usize + 1,
            transition: if step == 0 {
                SliceTransition::Start
            } else {
                SliceTransition::Continue
            },
            history: DriverHistoryPolicy::Carry,
            geometry: Some((self.width as u32, self.height as u32)),
            request_boundary_estimate: false,
        };
        let mut noop_progress = |_: Progress| {};
        state.image = self.model.run_it2i_driver_slice(
            cache_cond,
            &state.rm_cond,
            Some((cache_tu, &state.rm_tu)),
            Some((cache_iu, &state.rm_iu)),
            &state.noise_embed,
            state.timesteps.clone(),
            state.grid_h,
            state.grid_w,
            state.l,
            self.token_h,
            self.token_w,
            self.width,
            self.height,
            self.opts,
            slice,
            self.opts.num_steps,
            current,
            self.opts.seed.wrapping_add(u64::from(image_idx)),
            cancel,
            StepPreview {
                carrier: self.carrier,
                counter: &state.counter,
            },
            &mut state.driver_state,
            None,
            &mut noop_progress,
        )?;
        Ok(())
    }

    fn finish_image(&mut self, state: ProductionDenoiseState) -> Result<Tensor> {
        Ok(state.image)
    }

    fn append_feedback(
        &mut self,
        caches: &mut [KvCache; 3],
        t_cond: &mut usize,
        t_tu: &mut usize,
        output: &Tensor,
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let attention = self.model.attention_plan(self.opts, Some(cancel));
        let (cond_next, nt_cond) = self.model.append_generated_image_planned(
            output,
            self.token_h,
            self.token_w,
            *t_cond,
            &mut caches[0],
            attention,
        )?;
        *t_cond = nt_cond;
        if cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let (_, nt_tu) = self.model.append_generated_image_planned(
            output,
            self.token_h,
            self.token_w,
            *t_tu,
            &mut caches[1],
            attention,
        )?;
        *t_tu = nt_tu;
        Ok(cond_next)
    }
}

/// Drive any [`SenseNovaInterleaveOps`] implementation through the bounded `gen-core`
/// [`run_conditional`] contract (`§6.10`, `B2`, `SW-6974`).
pub fn run_sensenova_interleave_ops<O: SenseNovaInterleaveOps>(
    plan: &ConditionalPlan,
    input: &ConditionalInput,
    cancel: &CancelFlag,
    ops: O,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(InterleaveOutput, ConditionalReceipt)> {
    let mut executor = SenseNovaInterleaveExecutor::new(ops, cancel);
    let output = run_conditional(plan, input, cancel, &mut executor, on_progress)
        .map_err(CandleError::from)?;
    Ok((
        InterleaveOutput {
            text: output.text,
            images: output.images,
        },
        output.receipt,
    ))
}

fn cfg_zero_star_it2i_err() -> CandleError {
    CandleError::Msg(
        "sensenova it2i: cfg_norm=cfg_zero_star is T2I-only — the it2i/interleave path \
         supports only none/global/channel"
            .into(),
    )
}

/// `(needs_img, needs_uncond)`: which extra caches [`T2iModel::it2i_denoise`] requires for the given
/// guidance scales, so the denoise guard and the interleave cache construction agree (F-126).
fn it2i_cache_requirements(cfg_scale: f32, img_cfg_scale: f32) -> (bool, bool) {
    let needs_cfg = !(cfg_scale == 1.0 && img_cfg_scale == 1.0);
    let needs_img = needs_cfg && (img_cfg_scale == 1.0 || cfg_scale != img_cfg_scale);
    let needs_uncond = needs_cfg && img_cfg_scale != 1.0;
    (needs_img, needs_uncond)
}

/// The no-think generation query for `question` (the sentinel, then the image-block opener): the
/// condition query of both the T2I and the it2i route, the NAG negative included.
fn generation_query(question: &str) -> String {
    format!(
        "{}<think>\n\n</think>\n\n<img>",
        build_neo1_query(question, SYSTEM_MESSAGE_FOR_GEN)
    )
}

/// The T2I condition query (no-think sentinel, then the image-block opener) as ids.
fn t2i_query_ids(tokenizer: &SenseNovaTokenizer, prompt: &str) -> Result<Vec<i32>> {
    tokenizer.encode_ids(&generation_query(prompt), true)
}

/// The image block's temporal index after a prefix with temporal rows `temporal` (`max(t) + 1`).
fn block_temporal(temporal: &[i32]) -> usize {
    temporal.iter().max().map_or(0, |max| *max as usize + 1)
}

/// NAG is the only guidance of its render: text and image CFG must be off, and the negative prefix
/// must be laid out against this render's image block.
fn check_nag(nag: Option<NagGuide<'_>>, opts: &T2iOptions, positive_temporal: usize) -> Result<()> {
    let Some(nag) = nag else {
        return Ok(());
    };
    if opts.cfg_scale != 1.0 || opts.img_cfg_scale != 1.0 {
        return Err(CandleError::Unsupported(format!(
            "sensenova NAG requires text and image CFG off (1.0), got {} / {}",
            opts.cfg_scale, opts.img_cfg_scale
        )));
    }
    if nag.prefix.positive_temporal() != positive_temporal {
        return Err(CandleError::Msg(format!(
            "sensenova NAG: negative prefix is laid out against image block {}, this render's is {}",
            nag.prefix.positive_temporal(),
            positive_temporal
        )));
    }
    Ok(())
}

fn img_cache_err() -> CandleError {
    CandleError::Msg(
        "sensenova it2i: image-CFG guidance needs an image-conditioned cache, but none was supplied"
            .into(),
    )
}

fn uncond_cache_err() -> CandleError {
    CandleError::Msg("sensenova it2i: guidance needs an uncond cache, but none was supplied".into())
}

/// Apply the post-blend `cfg_norm` rescale (`it2i_generate`): clamp the guided velocity's norm to the
/// condition velocity's (global = whole-tensor, channel = per-token). `None` is a no-op; `CfgZeroStar`
/// is rejected (a T2I-only blend mode, not a post-rescale).
fn apply_cfg_norm(v: Tensor, out_cond: &Tensor, norm: CfgNorm) -> CResult<Tensor> {
    match norm {
        CfgNorm::None => Ok(v),
        CfgNorm::Global => {
            let nc = frobenius(out_cond)?;
            let nv = frobenius(&v)?;
            let s = (nc / (nv + 1e-8)).clamp(0.0, 1.0);
            v * s as f64
        }
        CfgNorm::Channel => {
            let nc = l2_last(out_cond)?;
            let nv = l2_last(&v)?;
            let ratio = nc.broadcast_div(&(nv + 1e-8)?)?;
            let s = ratio.clamp(0f32, 1f32)?;
            v.broadcast_mul(&s)
        }
        CfgNorm::CfgZeroStar => Err(candle_gen::candle_core::Error::Msg(
            "sensenova it2i: cfg_norm=cfg_zero_star is T2I-only".into(),
        )),
    }
}

/// `‖x‖₂` over the whole tensor (the reference `torch.norm(v, dim=(1,2))` for batch 1).
fn frobenius(x: &Tensor) -> CResult<f32> {
    Ok(x.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt())
}

/// Per-token L2 norm over the last axis, keeping dims: `[1,L,D] → [1,L,1]`.
fn l2_last(x: &Tensor) -> CResult<Tensor> {
    let last = x.rank() - 1;
    x.sqr()?.sum_keepdim(last)?.sqrt()
}

/// 2D position ids for an appended image's `n_img` merged-grid tokens followed by the trailing
/// `img_end` token: row-major `(i / token_w, i % token_w)` for the image rows, then `(0, 0)` for the
/// end token. Cross-checks the merged-grid token count against `token_h × token_w` (F-135).
fn merged_grid_position_ids(
    n_img: usize,
    token_h: usize,
    token_w: usize,
) -> CResult<(Vec<i32>, Vec<i32>)> {
    if n_img != token_h * token_w {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "sensenova append_generated_image: re-encoded image has {n_img} merged tokens but the \
             caller's grid is {token_h}×{token_w} ({} expected)",
            token_h * token_w
        )));
    }
    let mut hh = Vec::with_capacity(n_img + 1);
    let mut ww = Vec::with_capacity(n_img + 1);
    for i in 0..n_img {
        hh.push((i / token_w) as i32);
        ww.push((i % token_w) as i32);
    }
    hh.push(0);
    ww.push(0);
    Ok((hh, ww))
}

/// `smart_resize` (Qwen2.5-VL, the vendored `utils.smart_resize`), shared with the MLX provider and
/// the NAG pricing in `gen_core_family::sensenova_u1`, so the encode and the price read one law.
pub use gen_core_family::sensenova_u1::smart_resize;

/// The flow-matching step schedule: `linspace(0, 1, steps+1)`, optionally through
/// [`apply_time_schedule`]. The boundary grid is ascending `0 → 1` (length `steps + 1`).
fn step_schedule(opts: &T2iOptions) -> CResult<Vec<f32>> {
    let steps = opts.num_steps;
    if steps == 0 {
        return Err(candle_gen::candle_core::Error::Msg(
            "sensenova: num_steps must be >= 1".into(),
        ));
    }
    let lin: Vec<f32> = (0..=steps).map(|i| i as f32 / steps as f32).collect();
    if opts.enable_timestep_shift {
        let lin_t = Tensor::from_vec(lin, (steps + 1,), &Device::Cpu)?;
        apply_time_schedule(&lin_t, opts.timestep_shift)?.to_vec1::<f32>()
    } else {
        Ok(lin)
    }
}

/// Plain CFG velocity blend: `v_uncond + scale·(v_cond − v_uncond)` (`t2i_generate`'s `cfg_norm=none`,
/// the only mode the Generator path uses).
fn cfg_blend(v_cond: &Tensor, v_uncond: &Tensor, scale: f32) -> CResult<Tensor> {
    let diff = (v_cond - v_uncond)?;
    v_uncond + (diff * scale as f64)?
}

/// sc-3673 deterministic, launch-portable standard-normal noise: N(0,1) from a fixed-algorithm CPU
/// RNG (`StdRng`, ChaCha) seeded by `seed`, moved to the device. (The candle slice uses `StdRng`, not
/// the mlx `SplitMix64` Box–Muller — cross-backend pixel-equality is not a goal; per-seed
/// reproducibility within candle is.)
fn gaussian(shape: (usize, usize, usize, usize), seed: u64, device: &Device) -> CResult<Tensor> {
    let n = shape.0 * shape.1 * shape.2 * shape.3;
    let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("sensenova/t2i", seed));
    let v = candle_gen::seeded_normal_vec(&mut rng, n);
    Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(device)
}

/// Map a model-space image `[1,3,H,W]` (≈ `[-1,1]`) to an RGB8 [`Image`] (`x·0.5+0.5`, clamp, ×255).
pub fn tensor_to_image(img: &Tensor) -> CResult<Image> {
    let img = ((img * 0.5)? + 0.5)?.clamp(0f32, 1f32)?;
    let img = candle_gen::round_rgb8(&(img * 255.)?)?
        .i(0)?
        .to_device(&Device::Cpu)?;
    let (c, h, w) = img.dims3()?;
    if c != 3 {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "sensenova: expected 3 channels, got {c}"
        )));
    }
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// The NAG price reads the generation query's template through
    /// [`gen_core_family::sensenova_u1::QUERY_TEMPLATE_TOKENS`], measured on a template of
    /// `QUERY_TEMPLATE_BYTES` bytes. A template edit fails here until the tokens are re-measured.
    #[test]
    fn generation_query_template_is_the_priced_one() {
        use gen_core_family::sensenova_u1::QUERY_TEMPLATE_BYTES;
        assert_eq!(generation_query("").len(), QUERY_TEMPLATE_BYTES);
        let query = generation_query("a cat");
        assert!(query.contains("<|im_start|>user\na cat<|im_end|>"));
    }

    /// Re-measures [`gen_core_family::sensenova_u1::QUERY_TEMPLATE_TOKENS`] on the snapshot
    /// tokenizer and checks that real captions encode within the priced text rows. Run with
    /// `SENSENOVA_TOKENIZER_DIR=<tier dir holding tokenizer.json> cargo test -p
    /// candle-gen-sensenova --lib -- --ignored generation_query_tokens`.
    #[test]
    #[ignore = "needs the SenseNova-U1 tokenizer.json (SENSENOVA_TOKENIZER_DIR)"]
    fn generation_query_tokens_match_the_snapshot_tokenizer() {
        use gen_core_family::caption_bound::caption_text_token_bound;
        use gen_core_family::sensenova_u1::QUERY_TEMPLATE_TOKENS;
        let dir = std::env::var("SENSENOVA_TOKENIZER_DIR").expect("SENSENOVA_TOKENIZER_DIR");
        let tokenizer = SenseNovaTokenizer::from_dir(dir).unwrap();
        let empty = t2i_query_ids(&tokenizer, "").unwrap().len() as u64;
        eprintln!(
            "generation query: {empty} tokens, {} bytes",
            generation_query("").len()
        );
        assert_eq!(empty, QUERY_TEMPLATE_TOKENS);
        let long = "blurry, low quality, ".repeat(100);
        let captions = [
            "a cat",
            "\n\n  leading whitespace and newlines",
            " a leading space",
            "Image-1: trailing newline\n",
            "日本語のプロンプト、猫と犬",
            "emoji 🐱🐶 and accents éàü",
            "x <think> y </think> z",
            long.as_str(),
        ];
        for caption in captions {
            let ids = t2i_query_ids(&tokenizer, caption).unwrap().len() as u64;
            let priced = QUERY_TEMPLATE_TOKENS + caption_text_token_bound(caption);
            assert!(ids <= priced, "{caption:?}: {ids} tokens > {priced}");
        }
    }

    #[test]
    fn thw_indexes_rejects_token_grid_mismatch_without_panicking() {
        // These are the production tokenizer ids. A literal reserved marker in user text used to
        // add this context id without a vision grid and index past the empty coordinate vector.
        let injected = [tokens::IMG_START, tokens::IMG_CONTEXT, tokens::IMG_END];
        let err = thw_indexes(&injected, &[], tokens::IMG_START, tokens::IMG_CONTEXT, 2)
            .expect_err("a tokenizer marker without a vision grid must be a typed error");
        assert_eq!(
            err.to_string(),
            "sensenova it2i: 1 <IMG_CONTEXT> tokens but 0 merged-grid positions"
        );

        let exact = [
            tokens::IMG_START,
            tokens::IMG_CONTEXT,
            tokens::IMG_CONTEXT,
            tokens::IMG_CONTEXT,
            tokens::IMG_CONTEXT,
            tokens::IMG_END,
        ];
        let (_, h, w) =
            thw_indexes(&exact, &[(4, 4)], tokens::IMG_START, tokens::IMG_CONTEXT, 2).unwrap();
        assert_eq!(h, vec![0, 0, 0, 1, 1, 0]);
        assert_eq!(w, vec![0, 0, 1, 0, 1, 0]);
    }

    #[test]
    fn tensor_to_image_rounds_rgb8_half_up() {
        let channels = vec![-1.0f32, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
        let tensor = Tensor::from_vec(channels, (1, 3, 1, 3), &Device::Cpu).unwrap();
        let image = tensor_to_image(&tensor).unwrap();
        assert_eq!(image.pixels, vec![0, 0, 0, 128, 128, 128, 255, 255, 255]);
    }

    #[test]
    fn step_schedule_guards_zero_and_applies_shift() {
        let base = T2iOptions::default();
        assert!(step_schedule(&T2iOptions {
            num_steps: 0,
            ..base
        })
        .is_err());

        let linear = step_schedule(&T2iOptions {
            num_steps: 4,
            enable_timestep_shift: false,
            ..base
        })
        .unwrap();
        assert_eq!(linear, vec![0.0, 0.25, 0.5, 0.75, 1.0]);

        let shifted = step_schedule(&T2iOptions {
            num_steps: 4,
            enable_timestep_shift: true,
            timestep_shift: 3.0,
            ..base
        })
        .unwrap();
        assert_eq!(shifted.first(), Some(&0.0));
        assert_eq!(shifted.last(), Some(&1.0));
    }

    #[test]
    fn cfg_blend_is_linear_extrapolation() {
        let dev = Device::Cpu;
        let v_cond = Tensor::from_vec(vec![2.0f32, 4.0], (1, 1, 2), &dev).unwrap();
        let v_uncond = Tensor::from_vec(vec![1.0f32, 1.0], (1, 1, 2), &dev).unwrap();
        // v_uncond + 3·(v_cond − v_uncond): 1 + 3·(2−1) = 4 ; 1 + 3·(4−1) = 10
        let out = cfg_blend(&v_cond, &v_uncond, 3.0).unwrap();
        assert_eq!(flat(&out), vec![4.0, 10.0]);
    }

    #[test]
    fn gaussian_is_deterministic_per_seed() {
        let dev = Device::Cpu;
        let a = gaussian((1, 3, 4, 4), 42, &dev).unwrap();
        let b = gaussian((1, 3, 4, 4), 42, &dev).unwrap();
        let c = gaussian((1, 3, 4, 4), 43, &dev).unwrap();
        assert_eq!(flat(&a), flat(&b), "same seed → same noise");
        assert_ne!(flat(&a), flat(&c), "different seed → different noise");
        assert_eq!(a.dims(), &[1, 3, 4, 4]);
    }

    #[test]
    fn smart_resize_upscales_and_keeps_in_range() {
        // 100×100 rounds to 96×96 (< min) → upscaled to the 256² bucket.
        assert_eq!(
            smart_resize(100, 100, 32, 65536, 4_194_304).unwrap(),
            (256, 256)
        );
        // In-range stays put; non-multiples round to the nearest factor.
        assert_eq!(
            smart_resize(512, 512, 32, 65536, 4_194_304).unwrap(),
            (512, 512)
        );
        assert_eq!(
            smart_resize(500, 500, 32, 65536, 4_194_304).unwrap(),
            (512, 512)
        );
    }

    #[test]
    fn interleave_resolutions_are_32_aligned_and_looked_up() {
        assert_eq!(interleave_resolution_for("16:9"), Some((2048, 1152)));
        assert_eq!(interleave_resolution_for("1:1"), Some((1536, 1536)));
        assert_eq!(interleave_resolution_for("nope"), None);
        for (_, (w, h)) in INTERLEAVE_RESOLUTIONS {
            assert_eq!(w % 32, 0, "interleave bucket width not 32-aligned");
            assert_eq!(h % 32, 0, "interleave bucket height not 32-aligned");
        }
    }

    #[test]
    fn merged_grid_position_ids_rows_and_guard() {
        // Row-major (i/token_w, i%token_w) for the grid, then (0,0) for the trailing `img_end`.
        let (hh, ww) = merged_grid_position_ids(6, 2, 3).unwrap();
        assert_eq!(hh, vec![0, 0, 0, 1, 1, 1, 0]);
        assert_eq!(ww, vec![0, 1, 2, 0, 1, 2, 0]);
        // A token count that doesn't match the caller's grid is rejected (F-135).
        assert!(merged_grid_position_ids(5, 2, 3).is_err());
        assert!(merged_grid_position_ids(6, 3, 3).is_err());
    }

    #[test]
    fn it2i_cache_requirements_match_guidance_scales() {
        assert_eq!(it2i_cache_requirements(1.0, 1.0), (false, false)); // no guidance
        assert_eq!(it2i_cache_requirements(4.0, 1.0), (true, false)); // image-CFG only
        assert_eq!(it2i_cache_requirements(4.0, 4.0), (false, true)); // uncond only
        assert_eq!(it2i_cache_requirements(4.0, 2.0), (true, true)); // dual guidance
        assert!(img_cache_err().to_string().contains("image"));
        assert!(uncond_cache_err().to_string().contains("uncond"));
    }

    #[test]
    fn apply_cfg_norm_none_is_noop_and_global_never_amplifies() {
        let dev = Device::Cpu;
        let v = Tensor::from_vec(vec![2.0f32, 4.0], (1, 1, 2), &dev).unwrap();
        let cond = Tensor::from_vec(vec![1.0f32, 1.0], (1, 1, 2), &dev).unwrap();
        // None is a pass-through.
        assert_eq!(
            flat(&apply_cfg_norm(v.clone(), &cond, CfgNorm::None).unwrap()),
            vec![2.0, 4.0]
        );
        // Global clamps the blended velocity's norm to ≤ the condition velocity's norm.
        let g = apply_cfg_norm(v, &cond, CfgNorm::Global).unwrap();
        let gn = (flat(&g).iter().map(|x| x * x).sum::<f32>()).sqrt();
        let cn = (2.0f32).sqrt();
        assert!(
            gn <= cn + 1e-4,
            "global-norm output {gn} exceeds cond norm {cn}"
        );
        // CFG-Zero* is rejected on the it2i/interleave path (T2I-only blend mode).
        assert!(apply_cfg_norm(cond.clone(), &cond, CfgNorm::CfgZeroStar).is_err());
    }

    struct MockVelocityForward {
        cell: usize,
        token_h: usize,
        token_w: usize,
    }

    impl SenseNovaVelocityForward for MockVelocityForward {
        fn prepare_step(&self, image: &Tensor, t: f32) -> Result<(Tensor, Tensor)> {
            let z = patchify(image, self.cell)?;
            let cond_emb = (&z * (t as f64 + 1.0))?;
            Ok((z, cond_emb))
        }

        fn predict_cond(&self, _z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
            Ok((cond_emb + (0.1 * (1.0 + t as f64)))?)
        }

        fn predict_img(&self, _z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
            Ok((cond_emb + (0.05 * (1.0 + t as f64)))?)
        }

        fn predict_uncond(&self, _z: &Tensor, cond_emb: &Tensor, t: f32) -> Result<Tensor> {
            Ok((cond_emb - (0.02 * (1.0 + t as f64)))?)
        }

        fn unpatchify_step(&self, next_z: &Tensor) -> Result<Tensor> {
            Ok(unpatchify(next_z, self.cell, self.token_h, self.token_w)?)
        }
    }

    fn candle_tensors_bit_equal(a: &Tensor, b: &Tensor) -> bool {
        if a.dims() != b.dims() {
            return false;
        }
        let va = flat(a);
        let vb = flat(b);
        va.len() == vb.len()
            && va
                .iter()
                .zip(vb.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn sensenova_fm_driver_t2i_and_it2i_pass_tier0_conformance() {
        use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let opts_t2i = T2iOptions {
            cfg_scale: 4.0,
            img_cfg_scale: 1.0,
            cfg_norm: CfgNorm::None,
            num_steps: 4,
            enable_timestep_shift: false,
            ..T2iOptions::default()
        };
        let ts_t2i = step_schedule(&opts_t2i).unwrap();
        let report_t2i = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 19,
            base_geometry: (16, 16),
            alt_geometry: (32, 32),
            make_driver: || {
                Box::new(
                    SenseNovaFmDriver::new(
                        "sensenova_t2i_euler",
                        ts_t2i.clone(),
                        SenseNovaCfgMode::T2i,
                        &opts_t2i,
                        false,
                        true,
                        MockVelocityForward {
                            cell: 4,
                            token_h: 4,
                            token_w: 4,
                        },
                    )
                    .expect("valid T2I driver"),
                )
            },
            make_initial: || gaussian((1, 3, 16, 16), 19, &Device::Cpu).unwrap(),
            latents_equal: candle_tensors_bit_equal,
        })
        .expect("Candle SenseNova T2I driver passes Tier 0 conformance");
        assert!(report_t2i.verified_inert_split);
        assert!(report_t2i.verified_cancellation);
        assert!(report_t2i.verified_renoise_and_resample_guards);

        let opts_it2i = T2iOptions {
            cfg_scale: 4.0,
            img_cfg_scale: 2.0,
            cfg_norm: CfgNorm::Global,
            num_steps: 4,
            enable_timestep_shift: false,
            ..T2iOptions::default()
        };
        let ts_it2i = step_schedule(&opts_it2i).unwrap();
        let report_it2i = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 23,
            base_geometry: (16, 16),
            alt_geometry: (32, 32),
            make_driver: || {
                Box::new(
                    SenseNovaFmDriver::new(
                        "sensenova_it2i_euler",
                        ts_it2i.clone(),
                        SenseNovaCfgMode::It2i,
                        &opts_it2i,
                        true,
                        true,
                        MockVelocityForward {
                            cell: 4,
                            token_h: 4,
                            token_w: 4,
                        },
                    )
                    .expect("valid IT2I driver"),
                )
            },
            make_initial: || gaussian((1, 3, 16, 16), 23, &Device::Cpu).unwrap(),
            latents_equal: candle_tensors_bit_equal,
        })
        .expect("Candle SenseNova IT2I driver passes Tier 0 conformance");
        assert!(report_it2i.verified_inert_split);
        assert!(report_it2i.verified_cancellation);

        // Missing guidance caches and T2I-only CfgZeroStar must be refused on IT2I driver construction.
        assert!(SenseNovaFmDriver::new(
            "sensenova_it2i_euler",
            ts_it2i.clone(),
            SenseNovaCfgMode::It2i,
            &opts_it2i,
            false,
            true,
            MockVelocityForward {
                cell: 4,
                token_h: 4,
                token_w: 4,
            },
        )
        .is_err());
        let opts_zero = T2iOptions {
            cfg_norm: CfgNorm::CfgZeroStar,
            ..opts_it2i
        };
        assert!(SenseNovaFmDriver::new(
            "sensenova_it2i_euler",
            ts_it2i,
            SenseNovaCfgMode::It2i,
            &opts_zero,
            true,
            true,
            MockVelocityForward {
                cell: 4,
                token_h: 4,
                token_w: 4,
            },
        )
        .is_err());
    }

    #[derive(Default)]
    struct MockInterleaveTrace {
        drops: std::rc::Rc<std::cell::Cell<usize>>,
        prefill_count: usize,
        rollout_calls: Vec<u32>,
        denoise_steps: Vec<(u32, u32)>,
        feedback_calls: Vec<(u32, [bool; 3])>,
        cache_tokens: [usize; 3],
    }

    struct TrackingCache {
        slot: usize,
        tokens: usize,
        drops: std::rc::Rc<std::cell::Cell<usize>>,
    }

    impl Drop for TrackingCache {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    struct MockDenoiseImageState {
        image: Tensor,
        timesteps: Vec<f32>,
        driver_state: DriverRunState,
        counter: PreviewCounter,
    }

    struct MockInterleaveOps<'p> {
        segments: std::collections::VecDeque<TextRollout>,
        prefill_tokens: [u32; 3],
        source_geometries: Vec<SourceImageGeometry>,
        shape: PrefillModelShape,
        width: usize,
        height: usize,
        cell: usize,
        opts: T2iOptions,
        carrier: Option<&'p PreviewHook<'p>>,
        cancel_after_denoise_step: Option<(u32, u32)>,
        cancel_during_feedback: Option<u32>,
        trace: std::rc::Rc<RefCell<MockInterleaveTrace>>,
        feedback_idx: u32,
    }

    impl<'p> MockInterleaveOps<'p> {
        fn new(
            segments: Vec<TextRollout>,
            steps_per_image: usize,
            carrier: Option<&'p PreviewHook<'p>>,
            cancel_after_denoise_step: Option<(u32, u32)>,
            cancel_during_feedback: Option<u32>,
        ) -> (Self, std::rc::Rc<RefCell<MockInterleaveTrace>>) {
            let trace = std::rc::Rc::new(RefCell::new(MockInterleaveTrace::default()));
            let ops = Self {
                segments: segments.into(),
                prefill_tokens: [12, 6, 4],
                source_geometries: Vec::new(),
                shape: PrefillModelShape {
                    hidden_width: 128,
                    intermediate_width: 256,
                    vision_hidden_width: 64,
                    source_patch_size: 16,
                    source_merge_size: 2,
                    attention_heads: 4,
                    kv_heads: 2,
                    head_dim: 32,
                    layers: 2,
                    vocab_size: 64,
                },
                width: 64,
                height: 64,
                cell: 32,
                opts: T2iOptions {
                    cfg_scale: 3.0,
                    img_cfg_scale: 1.5,
                    cfg_norm: CfgNorm::Global,
                    num_steps: steps_per_image,
                    enable_timestep_shift: false,
                    ..T2iOptions::default()
                },
                carrier,
                cancel_after_denoise_step,
                cancel_during_feedback,
                trace: std::rc::Rc::clone(&trace),
                feedback_idx: 0,
            };
            (ops, trace)
        }
    }

    impl SenseNovaInterleaveOps for MockInterleaveOps<'_> {
        type Cache = TrackingCache;
        type ImageState = MockDenoiseImageState;

        fn source_images(&self) -> Result<Vec<SourceImageGeometry>> {
            Ok(self.source_geometries.clone())
        }

        fn prefill_model_shape(&self) -> Result<PrefillModelShape> {
            Ok(self.shape)
        }

        fn prefill_token_counts(&self) -> Result<[u32; 3]> {
            Ok(self.prefill_tokens)
        }

        fn prefill_all(&mut self, _cancel: &CancelFlag) -> Result<InterleavePrefill<Self::Cache>> {
            let mut tr = self.trace.borrow_mut();
            tr.prefill_count += 1;
            let drops = std::rc::Rc::clone(&tr.drops);
            tr.cache_tokens = [
                self.prefill_tokens[0] as usize,
                self.prefill_tokens[1] as usize,
                self.prefill_tokens[2] as usize,
            ];
            let caches = [
                TrackingCache {
                    slot: 0,
                    tokens: self.prefill_tokens[0] as usize,
                    drops: std::rc::Rc::clone(&drops),
                },
                TrackingCache {
                    slot: 1,
                    tokens: self.prefill_tokens[1] as usize,
                    drops: std::rc::Rc::clone(&drops),
                },
                TrackingCache {
                    slot: 2,
                    tokens: self.prefill_tokens[2] as usize,
                    drops,
                },
            ];
            Ok(InterleavePrefill {
                caches,
                segment_logits: vec![0.1, 0.2],
                t_cond: self.prefill_tokens[0] as usize,
                t_tu: self.prefill_tokens[1] as usize,
                iu_max: self.prefill_tokens[2] as usize,
            })
        }

        fn rollout_segment(
            &mut self,
            _segment_logits: &[f32],
            cond_cache: &mut Self::Cache,
            t_cond: usize,
            granted_draws: u32,
            _cancel: &CancelFlag,
        ) -> Result<(TextRollout, usize)> {
            let seg = self
                .segments
                .pop_front()
                .ok_or_else(|| CandleError::Msg("mock ran out of segments".into()))?;
            let draws = seg.emitted + u32::from(seg.stop != RolloutStop::Exhausted);
            cond_cache.tokens += draws as usize;
            let mut tr = self.trace.borrow_mut();
            tr.rollout_calls.push(granted_draws);
            tr.cache_tokens[cond_cache.slot] = cond_cache.tokens;
            Ok((seg, t_cond + draws as usize))
        }

        fn begin_image(
            &mut self,
            caches: &mut [Self::Cache; 3],
            t_cond: &mut usize,
            t_tu: &mut usize,
            _iu_max: usize,
            image_idx: u32,
            _cancel: &CancelFlag,
            _progress: &mut dyn FnMut(Progress),
        ) -> Result<Self::ImageState> {
            caches[0].tokens += 1;
            caches[1].tokens += 1;
            *t_cond += 1;
            *t_tu += 1;
            let image = gaussian(
                (1, 3, self.height, self.width),
                self.opts.seed.wrapping_add(u64::from(image_idx)),
                &Device::Cpu,
            )?;
            let timesteps = step_schedule(&self.opts)?;
            Ok(MockDenoiseImageState {
                image,
                timesteps,
                driver_state: DriverRunState::new(),
                counter: PreviewCounter::with_steps(self.opts.num_steps),
            })
        }

        fn denoise_step(
            &mut self,
            _caches: &mut [Self::Cache; 3],
            state: &mut Self::ImageState,
            image_idx: u32,
            step: u32,
            cancel: &CancelFlag,
        ) -> Result<()> {
            self.trace
                .borrow_mut()
                .denoise_steps
                .push((image_idx, step));
            let token_h = self.height / self.cell;
            let token_w = self.width / self.cell;
            let driver = SenseNovaFmDriver::new(
                "sensenova_it2i_euler",
                state.timesteps.clone(),
                SenseNovaCfgMode::It2i,
                &self.opts,
                true,
                true,
                MockVelocityForward {
                    cell: self.cell,
                    token_h,
                    token_w,
                },
            )?;
            let current = std::mem::replace(
                &mut state.image,
                Tensor::zeros((1,), candle_gen::candle_core::DType::F32, &Device::Cpu)?,
            );
            let step_us = step as usize;
            let mut noop = |_: Progress| {};
            let mut hooks = StepHooks::new(&mut noop);
            let mut on_observe = |info: &DriverStepInfo, image: &Tensor| {
                if let Some(hook) = self.carrier {
                    hook.emit_step(&state.counter, info.outer_step, image);
                }
                Ok(())
            };
            hooks.on_observe = Some(&mut on_observe);
            let out_state = run_candle_driver_slices(
                &driver,
                [SliceSpec {
                    pass: image_idx as usize,
                    phase: 0,
                    span: step_us..step_us + 1,
                    transition: if step == 0 {
                        SliceTransition::Start
                    } else {
                        SliceTransition::Continue
                    },
                    history: DriverHistoryPolicy::Carry,
                    geometry: Some((self.width as u32, self.height as u32)),
                    request_boundary_estimate: false,
                }],
                BoundaryState::XSigma(current),
                self.opts.num_steps,
                self.opts.seed,
                cancel,
                None,
                &mut state.driver_state,
                &mut hooks,
                |_, out, _| Ok(out),
            )?;
            state.image = match out_state {
                BoundaryState::XSigma(img)
                | BoundaryState::CleanEstimate { latent: img, .. }
                | BoundaryState::RouteSpecific { state: img, .. } => img,
            };
            if self.cancel_after_denoise_step == Some((image_idx, step)) {
                cancel.cancel();
            }
            Ok(())
        }

        fn finish_image(&mut self, state: Self::ImageState) -> Result<Tensor> {
            Ok(state.image)
        }

        fn append_feedback(
            &mut self,
            caches: &mut [Self::Cache; 3],
            t_cond: &mut usize,
            t_tu: &mut usize,
            _output: &Tensor,
            cancel: &CancelFlag,
        ) -> Result<Vec<f32>> {
            let idx = self.feedback_idx;
            self.feedback_idx += 1;
            if self.cancel_during_feedback == Some(idx) {
                cancel.cancel();
                return Err(CandleError::Canceled);
            }
            let n_img = (self.height / self.cell) * (self.width / self.cell);
            caches[0].tokens += n_img + 1;
            caches[1].tokens += n_img + 1;
            *t_cond += 2;
            *t_tu += 2;
            let mut tr = self.trace.borrow_mut();
            tr.cache_tokens = [caches[0].tokens, caches[1].tokens, caches[2].tokens];
            tr.feedback_calls.push((idx, [true, true, false]));
            Ok(vec![idx as f32, 0.5])
        }
    }

    fn mock_plan(
        ops: &MockInterleaveOps<'_>,
        max_new_tokens: usize,
        max_images: usize,
    ) -> (ConditionalInput, ConditionalPlan) {
        let mut c = default_interleave_ceilings();
        c.max_new_tokens = max_new_tokens as u32;
        c.max_images = max_images as u32;
        c.max_steps_per_image = ops.opts.num_steps as u32;
        compile_interleave_conditional_plan_from_shape(
            crate::MODEL_ID,
            "interleave test",
            ops.opts.seed,
            ops.width as u32,
            ops.height as u32,
            ops.source_geometries.clone(),
            ops.prefill_tokens,
            ops.shape,
            max_new_tokens,
            max_images,
            ops.opts.num_steps,
            1_024 * 1_024,
            2 * 2 * 2 * 32 * 4,
            Some(c),
        )
        .expect("mock plan compiles")
    }

    #[test]
    fn sensenova_interleave_executor_zero_images_no_bar_no_decode_and_drops_caches() {
        use candle_gen::gen_core::LoadPhase;

        let (ops, trace) = MockInterleaveOps::new(
            vec![TextRollout {
                text: "text only".into(),
                emitted: 4,
                stop: RolloutStop::End,
            }],
            4,
            None,
            None,
            None,
        );
        let (input, plan) = mock_plan(&ops, 32, 3);
        let cancel = CancelFlag::default();
        let mut events = Vec::new();
        let (out, receipt) =
            run_sensenova_interleave_ops(&plan, &input, &cancel, ops, &mut |e| events.push(e))
                .expect("zero-image interleave succeeds");
        assert_eq!(out.text, "text only");
        assert!(out.images.is_empty());
        assert_eq!(receipt.images, 0);
        assert_eq!(receipt.feedback_calls, 0);
        assert_eq!(receipt.actual_outer_steps, 0);
        assert_eq!(receipt.reported_final_steps, None);
        assert_eq!(
            receipt.terminal,
            candle_gen::gen_core::render::conditional::TerminalReason::EndToken
        );
        assert!(!events
            .iter()
            .any(|e| matches!(e, Progress::Step { .. } | Progress::Decoding)));
        assert!(events.contains(&Progress::Loading(LoadPhase::EncodingPrompt)));
        assert!(events.contains(&Progress::PromptEncodingComplete));
        assert!(events.contains(&Progress::ConditioningComplete));
        let tr = trace.borrow();
        assert_eq!(tr.drops.get(), 3, "all 3 caches must drop cleanly");
        assert!(tr.feedback_calls.is_empty());
    }

    #[test]
    fn sensenova_interleave_executor_two_of_three_images_fills_progress_caches_feedback_and_previews(
    ) {
        use candle_gen::gen_core::{PreviewFrame, PreviewSink};
        use std::sync::{Arc, Mutex};

        let frames = Arc::new(Mutex::new(Vec::<PreviewFrame>::new()));
        let captured = Arc::clone(&frames);
        let sink = PreviewSink::new(move |frame| candle_gen::lock_recover(&captured).push(frame));
        let hook = crate::preview::t2i_hook(&sink, 32);

        let (ops, trace) = MockInterleaveOps::new(
            vec![
                TextRollout {
                    text: "A".into(),
                    emitted: 2,
                    stop: RolloutStop::Image,
                },
                TextRollout {
                    text: "B".into(),
                    emitted: 2,
                    stop: RolloutStop::Image,
                },
                TextRollout {
                    text: "C".into(),
                    emitted: 2,
                    stop: RolloutStop::End,
                },
            ],
            4,
            Some(&hook),
            None,
            None,
        );
        let (input, plan) = mock_plan(&ops, 32, 3);
        let cancel = CancelFlag::default();
        let mut events = Vec::new();
        let (out, receipt) =
            run_sensenova_interleave_ops(&plan, &input, &cancel, ops, &mut |e| events.push(e))
                .expect("two-of-three interleave succeeds");

        assert_eq!(out.text, "A<image>B<image>C");
        assert_eq!(out.images.len(), 2);
        assert_eq!(receipt.images, 2);
        assert_eq!(receipt.feedback_calls, 2);
        assert_eq!(receipt.actual_outer_steps, 8);
        assert_eq!(receipt.reported_final_steps, Some(12));
        assert_eq!(
            receipt.terminal,
            candle_gen::gen_core::render::conditional::TerminalReason::EndToken
        );

        let steps: Vec<(u32, u32)> = events
            .iter()
            .filter_map(|e| match *e {
                Progress::Step { current, total } => Some((current, total)),
                _ => None,
            })
            .collect();
        assert_eq!(
            steps,
            vec![
                (1, 12),
                (2, 12),
                (3, 12),
                (4, 12),
                (5, 12),
                (6, 12),
                (7, 12),
                (8, 12),
                (12, 12),
            ]
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Progress::Decoding))
                .count(),
            1
        );
        assert!(matches!(events.last(), Some(Progress::Decoding)));

        // Both generated images emitted 1..=4 preview frames over the 2x2 token grid.
        let recorded_frames = candle_gen::lock_recover(&frames);
        assert_eq!(recorded_frames.len(), 8);
        assert_eq!(
            recorded_frames
                .iter()
                .map(|f| (f.current, f.total))
                .collect::<Vec<_>>(),
            vec![
                (1, 4),
                (2, 4),
                (3, 4),
                (4, 4),
                (1, 4),
                (2, 4),
                (3, 4),
                (4, 4),
            ]
        );
        assert_eq!(
            (
                recorded_frames[0].image.width,
                recorded_frames[0].image.height
            ),
            (2, 2)
        );

        let tr = trace.borrow();
        assert_eq!(tr.drops.get(), 3, "all 3 caches must drop cleanly");
        assert_eq!(
            tr.feedback_calls,
            vec![(0, [true, true, false]), (1, [true, true, false])]
        );
        assert_eq!(tr.cache_tokens, [12 + 9 + 2 + 10, 6 + 2 + 10, 4]);
    }

    #[test]
    fn sensenova_interleave_executor_cancel_mid_second_image_and_no_cache_bleed() {
        let (ops, trace) = MockInterleaveOps::new(
            vec![
                TextRollout {
                    text: "A".into(),
                    emitted: 1,
                    stop: RolloutStop::Image,
                },
                TextRollout {
                    text: "B".into(),
                    emitted: 1,
                    stop: RolloutStop::Image,
                },
                TextRollout {
                    text: "SHOULD_NOT_RUN".into(),
                    emitted: 1,
                    stop: RolloutStop::End,
                },
            ],
            4,
            None,
            Some((1, 1)),
            None,
        );
        let (input, plan) = mock_plan(&ops, 32, 3);
        let cancel = CancelFlag::default();
        let mut events = Vec::new();
        let err =
            run_sensenova_interleave_ops(&plan, &input, &cancel, ops, &mut |e| events.push(e))
                .err()
                .expect("cancel mid second image must fail closed");
        assert!(matches!(err, CandleError::Canceled));
        assert!(!events.iter().any(|e| matches!(e, Progress::Decoding)));
        {
            let tr = trace.borrow();
            assert_eq!(
                tr.drops.get(),
                3,
                "cancelled attempt must drop all 3 caches"
            );
            assert_eq!(
                tr.denoise_steps,
                vec![(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)],
                "cancellation during 2nd image must stop remaining steps"
            );
            assert_eq!(
                tr.feedback_calls.len(),
                1,
                "2nd image feedback must be suppressed after cancellation"
            );
        }

        // Subsequent clean run must see fresh caches with zero bleed from cancelled attempt.
        let (fresh_ops, fresh_trace) = MockInterleaveOps::new(
            vec![TextRollout {
                text: "clean".into(),
                emitted: 1,
                stop: RolloutStop::End,
            }],
            4,
            None,
            None,
            None,
        );
        let (fresh_input, fresh_plan) = mock_plan(&fresh_ops, 32, 3);
        let fresh_cancel = CancelFlag::default();
        let (out, receipt) = run_sensenova_interleave_ops(
            &fresh_plan,
            &fresh_input,
            &fresh_cancel,
            fresh_ops,
            &mut |_| {},
        )
        .expect("next request runs cleanly after canceled attempt");
        assert_eq!(out.text, "clean");
        assert_eq!(receipt.images, 0);
        assert_eq!(fresh_trace.borrow().cache_tokens, [12 + 2, 6, 4]);
    }

    #[test]
    fn sensenova_interleave_executor_cancel_mid_feedback_drops_caches() {
        let (ops, trace) = MockInterleaveOps::new(
            vec![
                TextRollout {
                    text: "A".into(),
                    emitted: 1,
                    stop: RolloutStop::Image,
                },
                TextRollout {
                    text: "NEVER".into(),
                    emitted: 1,
                    stop: RolloutStop::End,
                },
            ],
            4,
            None,
            None,
            Some(0),
        );
        let (input, plan) = mock_plan(&ops, 32, 3);
        let cancel = CancelFlag::default();
        let err = run_sensenova_interleave_ops(&plan, &input, &cancel, ops, &mut |_| {})
            .err()
            .expect("cancel during feedback must fail closed");
        assert!(matches!(err, CandleError::Canceled));
        let tr = trace.borrow();
        assert_eq!(tr.drops.get(), 3);
        assert_eq!(tr.rollout_calls.len(), 1);
    }

    #[test]
    fn preload_conditional_plan_from_dir_without_weights_and_invalid_bounds() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"llm_config":{},"vision_config":{}}"#,
        )
        .unwrap();
        let tok_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 151643, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151644, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151645, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151667, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151668, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151669, "content": "<IMG_CONTEXT>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151670, "content": "<img>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151671, "content": "</img>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2},
                "unk_token": "<unk>"
            }
        });
        std::fs::write(dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();

        let opts = T2iOptions {
            num_steps: 4,
            ..T2iOptions::default()
        };
        let (input, plan, _, _) = pre_load_interleave_conditional_plan(
            crate::MODEL_ID,
            dir.path(),
            "<image> hello world",
            vec![SourceImageGeometry {
                width: 64,
                height: 64,
                storage_bytes: 64 * 64 * 3 * 4,
            }],
            64,
            64,
            &opts,
            crate::INTERLEAVE_SYSTEM_MESSAGE,
            64,
            2,
            None,
        )
        .expect("pre-load conditional plan must compile with zero .safetensors weights");
        assert_eq!(input.provider_id, crate::MODEL_ID);
        assert!(plan.budget().peak_live_bytes > 0);

        let (_fast_in, fast_plan, _, _) = pre_load_interleave_conditional_plan(
            crate::MODEL_ID_FAST,
            dir.path(),
            "hello world",
            vec![],
            64,
            64,
            &opts,
            crate::INTERLEAVE_SYSTEM_MESSAGE,
            64,
            2,
            None,
        )
        .expect("fast variant pre-load conditional plan compiles");
        assert_eq!(fast_plan.input().provider_id, crate::MODEL_ID_FAST);

        assert!(pre_load_interleave_conditional_plan(
            crate::MODEL_ID,
            dir.path(),
            "hello",
            vec![],
            500,
            64,
            &opts,
            crate::INTERLEAVE_SYSTEM_MESSAGE,
            64,
            2,
            None,
        )
        .is_err());

        let mut tight = default_interleave_ceilings();
        tight.max_peak_bytes = fast_plan.budget().peak_live_bytes - 1;
        assert!(pre_load_interleave_conditional_plan(
            crate::MODEL_ID,
            dir.path(),
            "hello world",
            vec![],
            64,
            64,
            &opts,
            crate::INTERLEAVE_SYSTEM_MESSAGE,
            64,
            2,
            Some(tight),
        )
        .is_err());
    }

    #[test]
    fn precompiled_interleave_plan_rejects_live_parameter_and_ceiling_mismatches() {
        let shape = PrefillModelShape {
            hidden_width: 128,
            intermediate_width: 256,
            vision_hidden_width: 64,
            source_patch_size: 16,
            source_merge_size: 2,
            attention_heads: 4,
            kv_heads: 2,
            head_dim: 32,
            layers: 2,
            vocab_size: 64,
        };
        let source = vec![SourceImageGeometry {
            width: 64,
            height: 64,
            storage_bytes: 64 * 64 * 3 * 4,
        }];
        let prefill_tokens = [24, 12, 4];
        let resident_bytes = 1_024 * 1_024;
        let cache_token_bytes = shape.cache_token_bytes_bound();
        let mut ceilings = default_interleave_ceilings();
        ceilings.max_width = 256;
        ceilings.max_height = 256;
        ceilings.max_new_tokens = 128;
        ceilings.max_images = 4;
        ceilings.max_steps_per_image = 8;

        let (compiled_input, compiled_plan) = compile_interleave_conditional_plan_from_shape(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            source.clone(),
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some(ceilings.clone()),
        )
        .expect("precompiled plan compiles");

        // Matching live arguments pass with either `None` or matching `Some(ceilings)`.
        let (resolved_input, resolved_plan) = resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .expect("matching precompiled plan resolves");
        assert_eq!(resolved_input, compiled_input);
        assert_eq!(resolved_plan, compiled_plan);

        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            Some(ceilings.clone()),
        )
        .is_ok());

        // Mismatched `steps_per_image` vs `opts.num_steps` (still under max_steps_per_image=8).
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            6,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());

        // Mismatched width, height, and max_images (still within ceilings).
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            96,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            96,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            3,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());

        // Mismatched ceilings.
        let mut other_ceilings = ceilings.clone();
        other_ceilings.max_images = 2;
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            Some(other_ceilings.clone()),
        )
        .is_err());

        // Mismatched prompt, seed, provider_id, max_new_tokens, source geometry, prefill tokens, and shape.
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "other prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            99,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID_FAST,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            48,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &[SourceImageGeometry {
                width: 32,
                height: 32,
                storage_bytes: 32 * 32 * 3 * 4,
            }],
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            [25, 12, 4],
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        let mut wrong_shape = shape;
        wrong_shape.hidden_width = 256;
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            wrong_shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes + 1024,
            cache_token_bytes,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());
        assert!(resolve_interleave_conditional_plan(
            crate::MODEL_ID,
            "interleave prompt",
            42,
            64,
            64,
            &source,
            prefill_tokens,
            shape,
            32,
            2,
            4,
            resident_bytes,
            cache_token_bytes + 64,
            Some((&compiled_input, &compiled_plan)),
            None,
        )
        .is_err());

        // Mismatched `ConditionalInput` paired with `plan` is rejected by both request & full guards.
        let mut wrong_input = compiled_input.clone();
        wrong_input.steps_per_image = 6;
        assert!(validate_precompiled_interleave_request(
            crate::MODEL_ID,
            64,
            64,
            42,
            1,
            32,
            2,
            4,
            (&wrong_input, &compiled_plan),
            Some(&ceilings),
        )
        .is_err());
        assert!(validate_precompiled_interleave_request(
            crate::MODEL_ID,
            64,
            64,
            42,
            1,
            32,
            2,
            6,
            (&compiled_input, &compiled_plan),
            Some(&ceilings),
        )
        .is_err());
        assert!(validate_precompiled_interleave_request(
            crate::MODEL_ID,
            96,
            64,
            42,
            1,
            32,
            2,
            4,
            (&compiled_input, &compiled_plan),
            Some(&ceilings),
        )
        .is_err());
        assert!(validate_precompiled_interleave_request(
            crate::MODEL_ID,
            64,
            64,
            42,
            1,
            32,
            3,
            4,
            (&compiled_input, &compiled_plan),
            Some(&ceilings),
        )
        .is_err());
        assert!(validate_precompiled_interleave_request(
            crate::MODEL_ID,
            64,
            64,
            42,
            1,
            32,
            2,
            4,
            (&compiled_input, &compiled_plan),
            Some(&other_ceilings),
        )
        .is_err());
    }

    #[test]
    fn interleave_output_converts_to_generation_output_interleaved() {
        let out = InterleaveOutput {
            text: "one<image>two".into(),
            images: vec![Tensor::zeros(
                (1, 3, 2, 4),
                candle_gen::candle_core::DType::F32,
                &Device::Cpu,
            )
            .unwrap()],
        };
        let gen_out = GenerationOutput::try_from(out).expect("convert to GenerationOutput");
        match gen_out {
            GenerationOutput::Interleaved { text, images } => {
                assert_eq!(text, "one<image>two");
                assert_eq!(images.len(), 1);
                assert_eq!((images[0].width, images[0].height), (4, 2));
                assert_eq!(images[0].pixels.len(), 4 * 2 * 3);
            }
            other => panic!("expected Interleaved variant, got {other:?}"),
        }
    }
}
