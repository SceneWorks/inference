//! The Qwen-Image 2.1 text-to-image pipeline body — the port of `QwenImage21Pipeline.__call__`
//! for the text-only path: packed noise → resolution-shifted flow-match Euler denoise (optional
//! true CFG) → unpack → latent denormalisation → RGBA decode → RGB emission.
//!
//! Progress, cancellation, the per-step `eval` boundary and the curated-sampler axis all come from
//! the shared [`run_flow_sampler`](mlx_gen::sampler::run_flow_sampler) contract; this module only
//! supplies the velocity closure and the Qwen-Image 2.1 latent layout (unpatched `[1, h·w, 64]`,
//! `TimestepConvention::Sigma`).
//!
//! The velocity closure runs upstream's prefix KV cache when [`DenoiseInputs::kv_cache`] asks for
//! it ([`KvCacheMode`], sc-25903): the first model evaluation of each prompt branch prefills that
//! branch's [`PrefixKvCache`], every later one decodes the target tokens against it.

use gen_core_family::qwen_image_2_1::pag::{pag_perturb_block_flags, pag_step_index_for_eval};
use mlx_gen::attention::{AttentionBudget, AttentionPlan};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::sampling::TimestepConvention;
use mlx_gen::gen_core::PagResolved;
use mlx_gen::image::{decoded_to_image, decoded_to_rgba_image};
use mlx_gen::sampler::{
    run_flow_sampler_with_phase_transition_spans, MlxLatentOps, MlxPhaseTransitionFn, SamplerRun,
};
use mlx_gen::tiling::TilingConfig;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{CancelFlag, Error, GenerationRequest, Image, Progress, Result, RgbaImage};
use mlx_rs::ops::{add, multiply, subtract};
use mlx_rs::{random, Array, Dtype};

use crate::config::VAE_SCALE_FACTOR;
use crate::reference::{prepare_references, PreparedReference};
use crate::text_encoder::{QwenImage21TextEncoder, TextConditioning};
use crate::transformer::{
    JointLayout, NagGuide, PrefixKvCache, QwenImage21Transformer, Segment, Trace,
};
use crate::vae::QwenImage21Vae;

/// `_pack_latents`: 2.1 consumes latents unpatched, so packing is a plain spatial flatten —
/// `[1, C, h, w]` → `[1, h·w, C]`.
pub fn pack_latents(latents: &Array) -> Result<Array> {
    let shape = latents.shape().to_vec();
    if shape.len() != 4 {
        return Err(Error::Msg(format!(
            "qwen_image_2_1: pack_latents expects [B, C, h, w], got {shape:?}"
        )));
    }
    let (b, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
    Ok(latents
        .reshape(&[b, c, h * w])?
        .transpose_axes(&[0, 2, 1])?)
}

/// `_unpack_latents`: `[1, h·w, C]` → `[1, C, h, w]` for a `width × height` image.
pub fn unpack_latents(latents: &Array, width: u32, height: u32) -> Result<Array> {
    let (h, w) = latent_grid(width, height);
    let shape = latents.shape().to_vec();
    if shape.len() != 3 || shape[1] != h * w {
        return Err(Error::Msg(format!(
            "qwen_image_2_1: unpack_latents expects [B, {}, C] for {width}x{height}, got {shape:?}",
            h * w
        )));
    }
    let (b, c) = (shape[0], shape[2]);
    Ok(latents.transpose_axes(&[0, 2, 1])?.reshape(&[b, c, h, w])?)
}

/// The latent grid `(h, w)` of a `width × height` request: `2 · (size // 32)` per side.
pub fn latent_grid(width: u32, height: u32) -> (i32, i32) {
    let multiple = VAE_SCALE_FACTOR * 2;
    (
        (2 * (height / multiple)) as i32,
        (2 * (width / multiple)) as i32,
    )
}

/// Seeded packed Gaussian noise `[1, h·w, channels]` (f32) for a `width × height` request.
/// Seeded through MLX's own RNG, so a seed reproduces bit-for-bit on the engine and differs from
/// upstream's torch stream (seed parity across frameworks is not a goal).
pub fn create_noise(seed: u64, width: u32, height: u32, channels: usize) -> Result<Array> {
    let key = random::key(seed)?;
    let (h, w) = latent_grid(width, height);
    let shape = [1, h * w, channels as i32];
    Ok(random::normal::<f32>(&shape[..], None, None, Some(&key))?)
}

/// Prompt → conditioning `[1, L, hidden]` (f32) through the loaded tower; `drop` is
/// [`crate::system_prompt_drop_count`] for the loaded tokenizer.
pub fn encode_prompt(
    text_encoder: &QwenImage21TextEncoder,
    tokenizer: &TextTokenizer,
    prompt: &str,
    drop: usize,
) -> Result<Array> {
    text_encoder.encode_prompt(tokenizer, prompt, drop)
}

/// VAE-encode every prepared reference, in order, into the denoiser-space packed latents the
/// joint sequence prepends to the noise — `prepare_latents`' `images is not None` branch:
/// `_encode_vae_image` with `sample_mode="argmax"` (the posterior **mode**, not a sample), the
/// same `(z − mean) / std` normalisation the target latents use, then the unpatched
/// `[1, (h/16)·(w/16), 64]` flatten.
pub fn encode_references(
    vae: &QwenImage21Vae,
    references: &[PreparedReference],
) -> Result<Vec<Array>> {
    references
        .iter()
        .map(|reference| {
            let mode = vae.encode_mode(&reference.vae_input)?;
            pack_latents(&vae.normalize(&mode)?)
        })
        .collect()
}

/// The joint text/image layout for a conditioned request — the Rust form of upstream's
/// `image_pad_mask` expansion (`repeat_interleave(img_mask, where(img_mask, 4, 1))`) plus the
/// appended target block.
///
/// `image_pad_mask` marks the vision slots in the **VLM** sequence; each slot stands for a 2×2
/// group of latent tokens, so a run of `n` slots belonging to reference `k` becomes one
/// [`Segment::Image`] of that reference's `(h/16, w/16)` grid. Block boundaries come from the
/// per-reference slot counts, not from runs of `true`: two adjacent references with no text
/// between them stay two blocks, exactly as `build_token_metadata` insists.
pub fn joint_layout(
    image_pad_mask: &[bool],
    references: &[PreparedReference],
    width: u32,
    height: u32,
) -> Result<JointLayout> {
    let slots = image_pad_mask.iter().filter(|m| **m).count();
    let expected: usize = references.iter().map(PreparedReference::vision_slots).sum();
    if slots != expected {
        return Err(Error::Msg(format!(
            "qwen_image_2_1: the prompt reserved {slots} vision slots but the {} reference images \
             need {expected}",
            references.len()
        )));
    }
    let mut segments: Vec<Segment> = Vec::with_capacity(2 * references.len() + 2);
    let mut text_run = 0usize;
    let mut cursor = 0usize;
    let mut next_reference = 0usize;
    while cursor < image_pad_mask.len() {
        if !image_pad_mask[cursor] {
            text_run += 1;
            cursor += 1;
            continue;
        }
        if text_run > 0 {
            segments.push(Segment::Text { len: text_run });
            text_run = 0;
        }
        let reference = references.get(next_reference).ok_or_else(|| {
            Error::Msg(
                "qwen_image_2_1: the prompt carries more vision-slot runs than reference images"
                    .into(),
            )
        })?;
        let take = reference.vision_slots();
        for offset in 0..take {
            if !image_pad_mask
                .get(cursor + offset)
                .copied()
                .unwrap_or(false)
            {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1: reference image {next_reference} needs {take} contiguous \
                     vision slots but the prompt breaks the run after {offset}"
                )));
            }
        }
        let (h, w) = reference.latent_grid();
        segments.push(Segment::Image {
            height: h,
            width: w,
        });
        cursor += take;
        next_reference += 1;
    }
    if next_reference != references.len() {
        return Err(Error::Msg(format!(
            "qwen_image_2_1: only {next_reference} of {} reference images found a vision-slot run \
             in the prompt",
            references.len()
        )));
    }
    if text_run > 0 {
        segments.push(Segment::Text { len: text_run });
    }
    let (h, w) = latent_grid(width, height);
    segments.push(Segment::Image {
        height: h as usize,
        width: w as usize,
    });
    Ok(JointLayout { segments })
}

/// The text rows of a conditioning tensor — everything the DiT does **not** overwrite with a
/// condition latent. `txt_in` is row-wise, so selecting the rows before the projection is exactly
/// upstream's "project everything, then scatter the latents over the image rows".
pub fn text_rows(hidden: &Array, image_pad_mask: &[bool]) -> Result<Array> {
    if image_pad_mask.iter().all(|m| !*m) {
        return Ok(hidden.clone());
    }
    let keep: Vec<i32> = image_pad_mask
        .iter()
        .enumerate()
        .filter(|(_, m)| !**m)
        .map(|(i, _)| i as i32)
        .collect();
    let index = Array::from_slice(&keep, &[keep.len() as i32]);
    Ok(hidden.take_axis(&index, 1)?)
}

/// One prompt branch of the joint sequence, assembled for the DiT: the text rows `txt_in`
/// consumes ([`text_rows`]) and the interleaved layout ([`joint_layout`]) that the text and every
/// image block follow.
///
/// Built by [`joint_branch`] — the **single** assembly both the render path ([`crate::model`]) and
/// the edit trainer ([`crate::training`], sc-24161) run, so a trained edit adapter is fitted on
/// exactly the sequence it is later rendered with: the same image-conditioned template (vision
/// tokens included), the same reference order, block boundaries, positional ids and RoPE offsets
/// ([`JointLayout::position_ids`]). With no references it is the text-to-image layout
/// `[Text, Image(target)]` over the unmodified hidden states.
#[derive(Clone, Debug)]
pub struct JointBranch {
    /// `[1, text_len, hidden]` — the conditioning with the vision-slot rows removed.
    pub text: Array,
    /// The joint text/image layout, target block last.
    pub layout: JointLayout,
}

/// Assemble one prompt branch ([`JointBranch`]) from its encoded conditioning, the ordered
/// prepared references it was encoded with, and the target's `width × height`.
pub fn joint_branch(
    conditioning: &TextConditioning,
    references: &[PreparedReference],
    width: u32,
    height: u32,
) -> Result<JointBranch> {
    let layout = joint_layout(&conditioning.image_pad_mask, references, width, height)?;
    let text = text_rows(&conditioning.hidden, &conditioning.image_pad_mask)?;
    Ok(JointBranch { text, layout })
}

/// The ordered image stream [`QwenImage21Transformer::forward_joint`] consumes for a layout built
/// by [`joint_branch`]: every condition latent in reference order, then the target —
/// upstream's `latent_model_input = cat([*reference_latents, latents], dim=1)`. Shared by the
/// denoise loop and the edit trainer's forward.
pub fn joint_images<'a>(reference_latents: &'a [Array], target: &'a Array) -> Vec<&'a Array> {
    let mut images: Vec<&'a Array> = Vec::with_capacity(reference_latents.len() + 1);
    images.extend(reference_latents.iter());
    images.push(target);
    images
}

/// Host-preprocess an ordered reference list against the loaded tower's own Qwen3-VL processor
/// geometry ([`prepare_references`]). Empty ⇒ the text-to-image route (no vision tower needed); a
/// non-empty list on a snapshot that ships no vision tower is a typed refusal. Shared by the render
/// path and the edit trainer.
pub fn prepare_conditioning_references(
    text_encoder: &QwenImage21TextEncoder,
    images: &[RgbaImage],
) -> Result<Vec<PreparedReference>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let vision = text_encoder
        .vision_config()
        .ok_or_else(missing_vision_tower)?;
    prepare_references(images, vision)
}

/// The typed refusal for reference conditioning on a snapshot without a Qwen3-VL vision tower.
pub fn missing_vision_tower() -> Error {
    Error::Unsupported(
        "qwen_image_2_1: reference conditioning needs the snapshot's Qwen3-VL vision tower \
         (`text_encoder/config.json` `vision_config` + `model.visual.*`), which this snapshot \
         does not carry"
            .into(),
    )
}

/// The reference conditioning one denoise run carries: the packed condition latents (in order)
/// and the joint layout of each branch.
pub struct ReferenceConditioning<'a> {
    /// Packed `[1, tokens, 64]` latents, condition images first, in request order.
    pub latents: &'a [Array],
    /// Layout of the positive branch.
    pub layout: &'a JointLayout,
    /// Layout of the negative branch — a different prompt is a different text length, so true CFG
    /// needs its own.
    pub negative_layout: Option<&'a JointLayout>,
}

/// The prefix-KV-cache switch of one denoise run — upstream's `use_kv_cache` (default `True`).
///
/// The cache trades memory for time: it holds `2 · blocks · prefix_tokens · inner_dim` values per
/// prompt branch ([`PrefixKvCache::nbytes`]) for the length of the denoise loop, and in exchange
/// every model evaluation after the first runs the blocks over the target tokens only instead of
/// the whole joint sequence. Shedding it ([`Self::Off`]) is exactly the prefill path, unchanged.
///
/// There is deliberately **no `Default`**: the cache holds gigabytes nothing prices unless a
/// caller asked for it (sc-25905), so every call site states the mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheMode {
    /// Prefill once, decode from the cache afterwards (wherever the model allows it — see
    /// [`KvCachePath`]).
    On,
    /// Evaluate the full block-causal joint sequence at every model evaluation.
    Off,
}

/// Which path a denoise run took — the answer to "did the cache run?".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCachePath {
    /// Every model evaluation ran the full joint sequence: the cache was [`KvCacheMode::Off`], or
    /// the model is not `causal_condition` (the only configuration the cache is valid under — as
    /// upstream's `use_kv_cache and transformer.config.causal_condition`).
    #[default]
    Prefill,
    /// The first model evaluation of each branch prefilled its cache; every later one decoded the
    /// target tokens from it.
    Cached,
}

/// The prompt branch of one model evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptBranch {
    Positive,
    /// The true-CFG unconditional branch.
    Negative,
}

/// What one transformer forward did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationPath {
    /// Full joint sequence, no cache involved.
    Prefill,
    /// Full joint sequence, and the branch's prefix K/V were captured and materialized.
    Extract,
    /// Target tokens only, against the branch's cached prefix K/V.
    Cached,
}

/// One transformer forward of a denoise run, in the order they ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelEvaluation {
    pub branch: PromptBranch,
    pub path: EvaluationPath,
    /// Tokens the transformer blocks ran over. For [`EvaluationPath::Extract`] and
    /// [`EvaluationPath::Cached`] it is read off the block stack's own output; for
    /// [`EvaluationPath::Prefill`] it is the joint layout's length.
    pub block_tokens: usize,
}

/// What a denoise run did, filled in as it runs — so it is complete up to the point of a
/// cancellation or an error, not only on success.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DenoiseReport {
    /// The path the run took.
    pub kv_cache: KvCachePath,
    /// Bytes the run's prefix caches held (both branches), `0` on the prefill path.
    pub kv_cache_bytes: usize,
    /// Every transformer forward, in order. A solver that evaluates the model more than once per
    /// step contributes one entry per evaluation and branch.
    pub evaluations: Vec<ModelEvaluation>,
    /// Perturbed PAG forward passes, recorded separately so `evaluations` retains its exact
    /// unperturbed `Positive`/`Negative` branch count while proving read-only `Cached` reuse.
    pub perturbed_evaluations: Vec<ModelEvaluation>,
}

/// Everything one denoise run needs.
pub struct DenoiseInputs<'a> {
    pub transformer: &'a QwenImage21Transformer,
    /// Descending schedule, trailing `0.0` (see [`crate::scheduler`]).
    pub sigmas: &'a [f32],
    /// Initial packed latents `[1, h·w, C]`.
    pub latents: Array,
    pub prompt_embeds: &'a Array,
    /// The negative branch; `Some` enables true CFG with `true_cfg_scale`.
    pub negative_embeds: Option<&'a Array>,
    pub true_cfg_scale: f32,
    pub width: u32,
    pub height: u32,
    /// Curated solver name (`None` = Euler, the native path).
    pub sampler: Option<&'a str>,
    pub seed: u64,
    pub cancel: &'a CancelFlag,
    /// Ordered reference conditioning, or `None` for the text-to-image route.
    pub references: Option<ReferenceConditioning<'a>>,
    /// The prefix KV cache switch. [`KvCacheMode::Off`] is the prefill path, byte-for-byte.
    pub kv_cache: KvCacheMode,
}

/// One prompt branch of the velocity closure: its text rows, its reference layout (if any) and —
/// on the cached path — the prefix cache its first evaluation fills.
struct BranchRun<'a> {
    kind: PromptBranch,
    text: &'a Array,
    /// `Some` on the reference route: the condition latents and this branch's joint layout.
    conditioned: Option<(&'a [Array], &'a JointLayout)>,
    /// Filled by this branch's first evaluation and by nothing else; a cache never crosses
    /// branches (a different prompt is a different prefix).
    cache: Option<PrefixKvCache>,
}

impl BranchRun<'_> {
    /// One model evaluation of this branch at `sigma`.
    ///
    /// On the cached path the rule is per **model evaluation**, not per sampler step: whichever
    /// evaluation comes first prefills, every other one decodes. The cache is step-independent, so
    /// a solver that evaluates twice per step or off the schedule (Heun, DPM++ SDE) needs nothing
    /// more. The slot is filled only by a completed, materialized extract — an evaluation that
    /// fails or is cancelled leaves it empty, so no later evaluation can decode from a missing or
    /// partial cache.
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        transformer: &QwenImage21Transformer,
        cached: bool,
        latents: &Array,
        sigma: f32,
        grid: (usize, usize),
        nag: Option<NagGuide<'_>>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        report: &mut DenoiseReport,
    ) -> Result<Array> {
        let (h, w) = grid;
        let (velocity, path, block_tokens) = if !cached {
            match self.conditioned {
                Some((reference_latents, layout)) => (
                    transformer.run_joint_pag_planned(
                        self.text,
                        &joint_images(reference_latents, latents),
                        sigma,
                        layout,
                        None,
                        nag,
                        attention_plan,
                        transformer_window,
                        cancel,
                        Trace::none(),
                    )?,
                    EvaluationPath::Prefill,
                    layout.total_len(),
                ),
                None => {
                    let layout = JointLayout::text_to_image(self.text.shape()[1] as usize, h, w);
                    let total = layout.total_len();
                    (
                        transformer.run_joint_pag_planned(
                            self.text,
                            &[latents],
                            sigma,
                            &layout,
                            None,
                            nag,
                            attention_plan,
                            transformer_window,
                            cancel,
                            Trace::none(),
                        )?,
                        EvaluationPath::Prefill,
                        total,
                    )
                }
            }
        } else if let Some(cache) = &self.cache {
            let (velocity, block_tokens) = transformer.run_joint_cached_pag_planned(
                latents,
                sigma,
                cache,
                None,
                nag,
                attention_plan,
                transformer_window,
                cancel,
                Trace::none(),
            )?;
            (velocity, EvaluationPath::Cached, block_tokens)
        } else {
            let (velocity, cache, block_tokens) = match self.conditioned {
                Some((reference_latents, layout)) => transformer.run_joint_extract_planned(
                    self.text,
                    &joint_images(reference_latents, latents),
                    sigma,
                    layout,
                    nag,
                    attention_plan,
                    transformer_window,
                    cancel,
                    Trace::none(),
                )?,
                None => transformer.run_joint_extract_planned(
                    self.text,
                    &[latents],
                    sigma,
                    &JointLayout::text_to_image(self.text.shape()[1] as usize, h, w),
                    nag,
                    attention_plan,
                    transformer_window,
                    cancel,
                    Trace::none(),
                )?,
            };
            report.kv_cache_bytes += cache.nbytes();
            self.cache = Some(cache);
            (velocity, EvaluationPath::Extract, block_tokens)
        };
        report.evaluations.push(ModelEvaluation {
            branch: self.kind,
            path,
            block_tokens,
        });
        Ok(velocity)
    }

    /// Perturbed PAG evaluation of this branch at `sigma`.
    ///
    /// When `cached == true`, `self.evaluate` has already run on this step and populated
    /// `self.cache`, so the perturbed pass reuses `&PrefixKvCache` strictly read-only without
    /// recomputing the prefix or mutating the cache.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_perturbed(
        &self,
        transformer: &QwenImage21Transformer,
        cached: bool,
        latents: &Array,
        sigma: f32,
        grid: (usize, usize),
        perturb_blocks: &[bool],
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        report: &mut DenoiseReport,
    ) -> Result<Array> {
        let (h, w) = grid;
        let (velocity, path, block_tokens) = if !cached {
            match self.conditioned {
                Some((reference_latents, layout)) => (
                    transformer.run_joint_pag_planned(
                        self.text,
                        &joint_images(reference_latents, latents),
                        sigma,
                        layout,
                        Some(perturb_blocks),
                        None,
                        attention_plan,
                        transformer_window,
                        cancel,
                        Trace::none(),
                    )?,
                    EvaluationPath::Prefill,
                    layout.total_len(),
                ),
                None => {
                    let layout = JointLayout::text_to_image(self.text.shape()[1] as usize, h, w);
                    let total = layout.total_len();
                    (
                        transformer.run_joint_pag_planned(
                            self.text,
                            &[latents],
                            sigma,
                            &layout,
                            Some(perturb_blocks),
                            None,
                            attention_plan,
                            transformer_window,
                            cancel,
                            Trace::none(),
                        )?,
                        EvaluationPath::Prefill,
                        total,
                    )
                }
            }
        } else {
            let cache = self.cache.as_ref().ok_or_else(|| {
                Error::Msg(
                    "qwen_image_2_1 PAG: cached perturbed pass requires an extracted PrefixKvCache"
                        .into(),
                )
            })?;
            let (velocity, block_tokens) = transformer.run_joint_cached_pag_planned(
                latents,
                sigma,
                cache,
                Some(perturb_blocks),
                None,
                attention_plan,
                transformer_window,
                cancel,
                Trace::none(),
            )?;
            (velocity, EvaluationPath::Cached, block_tokens)
        };
        report.perturbed_evaluations.push(ModelEvaluation {
            branch: self.kind,
            path,
            block_tokens,
        });
        Ok(velocity)
    }
}

/// The denoise loop: with a negative branch each model evaluation applies `neg + s·(pos − neg)`.
/// Returns the final packed latents (f32). [`denoise_reported`] without the report.
///
/// With [`DenoiseInputs::references`] set, the condition latents are prepended to the target
/// latents (`latent_model_input = cat([*reference_latents, latents], dim=1)`) and the
/// transformer attends over the full interleaved layout; the velocity it returns is already
/// sliced to the target block.
pub fn denoise(inputs: DenoiseInputs<'_>, on_progress: &mut dyn FnMut(Progress)) -> Result<Array> {
    denoise_reported(inputs, &mut DenoiseReport::default(), on_progress)
}

/// [`denoise`], recording into `report` which path ran and every transformer forward it made.
///
/// With [`KvCacheMode::Off`] every evaluation runs the transformer over the full joint sequence —
/// the pre-cache loop, unchanged. With [`KvCacheMode::On`] (and a `causal_condition` model) the
/// first evaluation of each branch prefills that branch's [`PrefixKvCache`] and every later one
/// feeds the blocks the target tokens only. The caches live exactly as long as this call: they are
/// dropped before it returns, on success, cancellation and error alike, so nothing of them reaches
/// the VAE decode.
///
/// `report` is reset on entry and written as the loop runs, so after a cancellation it still says
/// what ran.
pub fn denoise_reported(
    inputs: DenoiseInputs<'_>,
    report: &mut DenoiseReport,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_reported_with_pag(inputs, None, report, on_progress)
}

/// [`denoise_reported`] with optional resolved Perturbed-Attention Guidance (`pag`).
///
/// When active on a step (`step_scale > 0.0`), evaluates `cond` (and `uncond` if True CFG is
/// enabled), materializes `cond` / `guided` via `mlx_rs::transforms::eval` before running the
/// perturbed pass so MLX never holds two 32-block lazy graphs simultaneously, and reuses the
/// positive branch's `PrefixKvCache` read-only when `KvCacheMode::On` is active.
pub fn denoise_reported_with_pag(
    inputs: DenoiseInputs<'_>,
    pag: Option<&PagResolved>,
    report: &mut DenoiseReport,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_reported_with_pag_and_run(inputs, pag, None, report, on_progress)
}

/// [`denoise_reported_with_pag`] with optional [`mlx_gen::gen_core::RenderRun`] for two-phase `low_res_start`.
pub fn denoise_reported_with_pag_and_run(
    inputs: DenoiseInputs<'_>,
    pag: Option<&PagResolved>,
    run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    report: &mut DenoiseReport,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_reported_with_pag_run_and_memory(
        inputs,
        pag,
        None,
        run,
        AttentionBudget::UNBOUNDED,
        None,
        report,
        on_progress,
    )
}

/// [`denoise_reported`] with Normalized Attention Guidance: every positive evaluation's target
/// rows also attend over `nag`'s negative prefix. NAG replaces CFG and PAG, so a negative branch
/// ([`DenoiseInputs::negative_embeds`]) is refused.
pub fn denoise_reported_with_nag(
    inputs: DenoiseInputs<'_>,
    nag: NagGuide<'_>,
    report: &mut DenoiseReport,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_reported_with_pag_run_and_memory(
        inputs,
        None,
        Some(nag),
        None,
        AttentionBudget::UNBOUNDED,
        None,
        report,
        on_progress,
    )
}

/// [`denoise_reported_with_pag_and_run`] with explicit rung-3 attention score budget and rung-4
/// transformer block window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_reported_with_pag_run_and_memory(
    inputs: DenoiseInputs<'_>,
    pag: Option<&PagResolved>,
    nag: Option<NagGuide<'_>>,
    run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    attention_budget: AttentionBudget,
    transformer_window: Option<usize>,
    report: &mut DenoiseReport,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    if nag.is_some() && (inputs.negative_embeds.is_some() || pag.is_some()) {
        return Err(Error::Unsupported(
            "qwen_image_2_1: NAG replaces true CFG and PAG; a render takes one of them".into(),
        ));
    }
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let attention_plan = AttentionPlan::budgeted(attention_budget).with_cancel(inputs.cancel);
    let cancel = inputs.cancel;
    let (h, w) = latent_grid(inputs.width, inputs.height);
    let grid = (h as usize, w as usize);
    let (p0_w, p0_h) = run
        .map(|r| r.plan().phase_output_size(0))
        .unwrap_or((inputs.width, inputs.height));
    let p0_grid = {
        let (lh, lw) = latent_grid(p0_w, p0_h);
        (lh as usize, lw as usize)
    };
    let transformer = inputs.transformer;
    let scale = inputs.true_cfg_scale;
    let references = inputs.references.as_ref();
    let total_steps = inputs.sigmas.len().saturating_sub(1);
    let num_blocks = transformer.num_blocks();
    let sampler_name = inputs.sampler;
    // `cache_enabled = use_kv_cache and self.transformer.config.causal_condition`.
    let cached = inputs.kv_cache == KvCacheMode::On && transformer.config().causal_condition;
    mlx_gen::image_execution::policy_debug("qwen-image-2-1.kv_cached", &cached);
    mlx_gen::image_execution::policy_debug(
        "qwen-image-2-1.negative_branch",
        &inputs.negative_embeds.is_some(),
    );
    mlx_gen::image_execution::scalar("qwen-image-2-1.effective_cfg_scale", scale);
    *report = DenoiseReport {
        kv_cache: if cached {
            KvCachePath::Cached
        } else {
            KvCachePath::Prefill
        },
        ..DenoiseReport::default()
    };
    struct SharedPredictState<'a, 'r> {
        positive: BranchRun<'a>,
        negative: Option<BranchRun<'a>>,
        eval_idx: usize,
        last_grid: Option<(usize, usize)>,
        report: &'r mut DenoiseReport,
    }
    let state_cell = std::cell::RefCell::new(SharedPredictState {
        positive: BranchRun {
            kind: PromptBranch::Positive,
            text: inputs.prompt_embeds,
            conditioned: references.map(|c| (c.latents, c.layout)),
            cache: None,
        },
        negative: inputs.negative_embeds.map(|text| BranchRun {
            kind: PromptBranch::Negative,
            text,
            conditioned: references
                .and_then(|c| c.negative_layout.map(|layout| (c.latents, layout))),
            cache: None,
        }),
        eval_idx: 0,
        last_grid: None,
        report,
    });
    let eval_step = |latents: &Array, sigma: f32, is_boundary: bool| -> Result<Array> {
        let mut st = state_cell.borrow_mut();
        let step_tokens = latents.shape().get(1).copied().unwrap_or(0) as usize;
        let step_grid = if step_tokens == p0_grid.0 * p0_grid.1 {
            p0_grid
        } else {
            grid
        };
        if st.last_grid != Some(step_grid) {
            st.positive.cache = None;
            if let Some(neg) = st.negative.as_mut() {
                neg.cache = None;
            }
            st.report.kv_cache_bytes = 0;
            st.last_grid = Some(step_grid);
        }
        let SharedPredictState {
            positive,
            negative,
            eval_idx,
            report,
            ..
        } = &mut *st;
        let velocity = positive.evaluate(
            transformer,
            cached,
            latents,
            sigma,
            step_grid,
            nag,
            attention_plan,
            transformer_window,
            cancel,
            report,
        )?;
        let has_negative = negative.is_some();
        let guided = match negative.as_mut() {
            Some(negative) => {
                let uncond = negative.evaluate(
                    transformer,
                    cached,
                    latents,
                    sigma,
                    step_grid,
                    None,
                    attention_plan,
                    transformer_window,
                    cancel,
                    report,
                )?;
                // `neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)`
                let diff = subtract(&velocity, &uncond)?;
                add(&uncond, &multiply(&diff, Array::from_f32(scale))?)?
            }
            None => velocity.clone(),
        };
        let current_eval = *eval_idx;
        if !is_boundary {
            *eval_idx += 1;
        }
        let step_idx = pag_step_index_for_eval(sampler_name, current_eval, total_steps);
        let pag_scale = pag.map_or(0.0, |p| p.step_scale(step_idx, total_steps));
        if pag_scale > 0.0 {
            if let Some(perturb_blocks) =
                pag_perturb_block_flags(pag, num_blocks, step_idx, total_steps)
            {
                if has_negative {
                    MlxExecPolicy::new().materialize_all([&velocity, &guided])?;
                } else {
                    MlxExecPolicy::new().materialize(&velocity)?;
                }
                let perturbed = positive.evaluate_perturbed(
                    transformer,
                    cached,
                    latents,
                    sigma,
                    step_grid,
                    &perturb_blocks,
                    attention_plan,
                    transformer_window,
                    cancel,
                    report,
                )?;
                let pag_diff = subtract(&velocity, &perturbed)?;
                return Ok(add(
                    &guided,
                    &multiply(&pag_diff, Array::from_f32(pag_scale))?,
                )?);
            }
        }
        Ok(guided)
    };
    let single_span = 0..total_steps;
    let plan_spans = run.map(|r| r.plan().denoise_spans());
    let spans = plan_spans
        .as_deref()
        .unwrap_or_else(|| std::slice::from_ref(&single_span));
    let seed = inputs.seed;
    let sigmas = inputs.sigmas;
    let cancel = inputs.cancel;
    let mut phase_transition =
        |_phase: usize,
         boundary_step: usize,
         ops: &MlxLatentOps,
         ms: &dyn mlx_gen::gen_core::sampling::ModelSampling,
         out: &Array,
         state: &mut mlx_gen::gen_core::sampling::SolverRunState<MlxLatentOps>|
         -> Result<Array> {
            let Some(run) = run else {
                return Ok(out.clone());
            };
            let Some(low_res_plan) = run.plan().low_res_start().copied() else {
                return Ok(out.clone());
            };
            if boundary_step != low_res_plan.k {
                return Ok(out.clone());
            }
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let sigma_k = sigmas[boundary_step];
            let boundary_state = match low_res_plan.estimate_source {
                mlx_gen::gen_core::EstimateSource::EndpointEvaluation => {
                    let x0_low =
                        mlx_gen::gen_core::sampling::denoise(ops, ms, out, sigma_k, |xin, t| {
                            eval_step(xin, t, true).map_err(mlx_gen::gen_core::Error::from)
                        })
                        .map_err(Error::from)?;
                    mlx_gen::gen_core::BoundaryState::CleanEstimate {
                        latent: x0_low,
                        source: mlx_gen::gen_core::EstimateSource::EndpointEvaluation,
                    }
                }
                mlx_gen::gen_core::EstimateSource::PreviousEvaluation => {
                    let captured = state
                        .take_captured_primary_estimate(boundary_step - 1)
                        .map_err(Error::from)?;
                    mlx_gen::gen_core::BoundaryState::CleanEstimate {
                        latent: captured.latent,
                        source: mlx_gen::gen_core::EstimateSource::PreviousEvaluation,
                    }
                }
            };
            let (x0_low, source) = boundary_state.into_clean_estimate().map_err(Error::from)?;
            let target_dtype = x0_low.dtype();
            let x0_f32 = mlx_gen::array::contiguous(&x0_low.as_dtype(Dtype::Float32)?)?;
            MlxExecPolicy::new().materialize(&x0_f32)?;
            let low_slice = x0_f32.as_slice::<f32>();
            let shape = x0_low.shape();
            let b_sz = shape.first().copied().unwrap_or(1) as usize;
            let packed_channels = shape.get(2).copied().unwrap_or(64) as usize;
            let base_seed = run.plan().base_seed();
            let output_index = seed.wrapping_sub(base_seed) as u32;
            let pass_index = run.plan().pass_index();
            let repacked = mlx_gen::gen_core::transition_packed_clean_estimate_f32(
                mlx_gen::gen_core::BoundaryState::CleanEstimate {
                    latent: low_slice,
                    source,
                },
                b_sz,
                packed_channels,
                1,
                VAE_SCALE_FACTOR,
                &low_res_plan,
                sigma_k,
                ms,
                base_seed,
                output_index,
                pass_index,
                0,
            )
            .map_err(Error::from)?;
            let (full_h, full_w) = latent_grid(low_res_plan.full_width, low_res_plan.full_height);
            let transitioned = Array::from_slice(
                &repacked,
                &[b_sz as i32, full_h * full_w, packed_channels as i32],
            );
            let next_out = if target_dtype == Dtype::Float32 {
                transitioned
            } else {
                transitioned.as_dtype(target_dtype)?
            };
            state.note_geometry_change(
                (low_res_plan.low_width, low_res_plan.low_height),
                (low_res_plan.full_width, low_res_plan.full_height),
            );
            state.note_renoise_transition();
            state
                .apply_phase_boundary(mlx_gen::gen_core::sampling::PhaseBoundary::Reset, true)
                .map_err(Error::from)?;
            Ok(next_out)
        };
    let on_phase_boundary: Option<&mut MlxPhaseTransitionFn<'_>> =
        if run.and_then(|r| r.plan().low_res_start()).is_some() {
            Some(&mut phase_transition)
        } else {
            None
        };
    run_flow_sampler_with_phase_transition_spans(
        SamplerRun {
            sampler_name: inputs.sampler,
            sigmas: inputs.sigmas,
            seed: inputs.seed,
            cancel: inputs.cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        inputs.latents,
        spans,
        run,
        |_, _| {},
        |latents, sigma| eval_step(latents, sigma, false),
        on_phase_boundary,
    )
}

/// Alpha-composite an RGBA NCHW tensor in `[-1, 1]` over white → RGB NCHW in `[-1, 1]` (f32).
/// The chosen RGB emission for the current gen-core image surface: a transparent region reads as
/// white, exactly as a viewer would show the RGBA result on a white page, rather than exposing
/// whatever the decoder painted behind the alpha.
pub fn rgba_to_rgb_over_white(rgba: &Array) -> Result<Array> {
    mlx_gen::codecs::wan_causal3d::rgba_to_rgb_over_white(rgba)
}

/// Default bounded-decode tile geometry (output pixels) when a request asks for tiling without
/// naming one — the sibling image VAEs' 512 px / 64 px.
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_OVERLAP: u32 = 64;

/// The bounded-decode tiling a request runs.
///
/// * `GenerationMemory::tile_vae_decode` **forces** the bounded decode at the request's own
///   edge/overlap (output pixels), defaulting to [`DECODE_TILE_EDGE`]/[`DECODE_OVERLAP`];
/// * otherwise the provider's **automatic threshold** applies — exactly what the shared field's
///   contract says (`tile_vae_decode` forces tiling "even below its automatic tiling threshold";
///   `false` and an absent block both mean "the provider decides"). The threshold is
///   [`crate::memory_strategy::default_decode_is_bounded`]: wherever the untiled decode's MLX
///   transient exceeds the bounded one that replaces it — every area above 512², so the fitted
///   1024² grid and every upstream preset decode bounded at 512/64 by default (sc-24114; tiling
///   is a preferred memory optimization, bitwise parity with candle is not required). At and
///   below 512² the decode is the exact single pass.
pub fn decode_tiling(req: &GenerationRequest) -> Option<TilingConfig> {
    if req.memory.is_some_and(|memory| memory.tile_vae_decode) {
        mlx_gen::request_scope::requested_optional_decode_tiling_with_law(
            &mlx_gen::gen_core::QWEN_IMAGE_2_1_TILING_LAW,
            req.memory,
            DECODE_TILE_EDGE,
            DECODE_OVERLAP,
        )
    } else {
        crate::memory_strategy::default_decode_is_bounded(req.width, req.height)
            .then(|| TilingConfig::spatial_only(DECODE_TILE_EDGE as i32, DECODE_OVERLAP as i32))
    }
}

/// Final packed latents → the VAE's four-channel decode, NCHW `[1, 4, H, W]` in `[-1, 1]`:
/// unpack, denormalise (`z·std + mean`), decode RGBA (tiled when `tiling` is given).
///
/// The single decode both emissions are built from. There is only ever ONE denoise and ONE decode
/// per image: upstream has no transparency flag and always decodes four channels (see
/// `UPSTREAM.md`), so [`decode_rgb`] and [`decode_rgba`] differ **only** in what they do with the
/// alpha the decoder already produced.
fn decode_to_rgba_tensor(
    vae: &QwenImage21Vae,
    latents: &Array,
    width: u32,
    height: u32,
    tiling: Option<&TilingConfig>,
    cancel: Option<&CancelFlag>,
) -> Result<Array> {
    let unpacked = unpack_latents(latents, width, height)?;
    let vae_space = vae.denormalize(&unpacked)?;
    match tiling {
        Some(cfg) => vae.decode_rgba_tiled(&vae_space, cfg, cancel),
        None => vae.decode_rgba(&vae_space),
    }
}

/// Final packed latents → RGB8 [`Image`]: `decode_to_rgba_tensor`, composite over white,
/// quantise. The `OutputChannels::Rgb` emission (the default), byte-for-byte unchanged by
/// sc-24111.
pub fn decode_rgb(
    vae: &QwenImage21Vae,
    latents: &Array,
    width: u32,
    height: u32,
    tiling: Option<&TilingConfig>,
    cancel: Option<&CancelFlag>,
) -> Result<Image> {
    let rgba = decode_to_rgba_tensor(vae, latents, width, height, tiling, cancel)?;
    let rgb = rgba_to_rgb_over_white(&rgba)?;
    decoded_to_image(&rgb)
}

/// Final packed latents → RGBA8 [`RgbaImage`] with **straight (un-premultiplied)** alpha
/// (sc-24111): `decode_to_rgba_tensor`, quantise. The `OutputChannels::Rgba` emission.
///
/// No compositing anywhere on this path — the alpha the VAE decoded reaches the caller, which is
/// the whole point of the opt-in. Quantisation is upstream's
/// `VaeImageProcessor.postprocess`: `clip(x·0.5 + 0.5, 0, 1)` per channel, `(v·255).round()`,
/// `uint8`, interleaved RGBA (see [`mlx_gen::image::decoded_to_rgba_image`]).
pub fn decode_rgba(
    vae: &QwenImage21Vae,
    latents: &Array,
    width: u32,
    height: u32,
    tiling: Option<&TilingConfig>,
    cancel: Option<&CancelFlag>,
) -> Result<RgbaImage> {
    let rgba = decode_to_rgba_tensor(vae, latents, width, height, tiling, cancel)?;
    decoded_to_rgba_image(&rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::indexing::IndexOp;

    #[test]
    fn pack_unpack_round_trip() {
        // A 32x64 request is a 2x4 latent grid; two channels.
        let x = Array::from_slice(
            &(0..2 * 2 * 4).map(|v| v as f32).collect::<Vec<_>>(),
            &[1, 2, 2, 4],
        );
        let packed = pack_latents(&x).unwrap();
        assert_eq!(packed.shape(), &[1, 8, 2]);
        // token (row 1, col 2) = index 6, channel 1 → original x[0, 1, 1, 2] = 8 + 4 + 2 = 14.
        assert_eq!(packed.index((0, 6, 1)).item::<f32>(), 14.0);
        let back = unpack_latents(&packed, 64, 32).unwrap();
        assert_eq!(back.shape(), &[1, 2, 2, 4]);
        assert_eq!(back.index((0, 1, 1, 2)).item::<f32>(), 14.0);
        assert!(
            unpack_latents(&packed, 64, 64).is_err(),
            "token count must match the grid"
        );
    }

    /// The trainer's preview render stays on the prefill path: it runs inside the trainer's
    /// memory envelope, which prices no cache.
    ///
    /// **A source pin, for the trainer's one call site only.** The trainer surfaces no report of
    /// the path its preview ran, and the two paths differ by ~1e-6 in the latents, so nothing
    /// downstream could tell a flipped call site. The generator's switch is request-driven
    /// (sc-25905) and held behaviourally, on the path its renders report, in
    /// `tests/kv_admission.rs`.
    #[test]
    fn the_trainer_preview_sheds_the_prefix_kv_cache() {
        let switches: Vec<&str> = include_str!("training.rs")
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("kv_cache:"))
            .collect();
        assert_eq!(
            switches,
            ["kv_cache: KvCacheMode::Off,"],
            "the trainer's one preview denoise call"
        );
    }

    #[test]
    fn noise_is_seeded_and_shaped() {
        let a = create_noise(7, 64, 32, 8).unwrap();
        let b = create_noise(7, 64, 32, 8).unwrap();
        let c = create_noise(8, 64, 32, 8).unwrap();
        assert_eq!(a.shape(), &[1, 8, 8]);
        assert!(a.all_close(&b, None, None, None).unwrap().item::<bool>());
        assert!(!a.all_close(&c, None, None, None).unwrap().item::<bool>());
    }

    /// The decode policy the pipeline runs (sc-24114): the provider's own area threshold applies
    /// whenever nothing forces tiling, and `tile_vae_decode` forces it at any size.
    ///
    /// *Mutation that reds this:* restoring the `req.memory.filter(..).map(..)` body, which
    /// decoded every preset untiled unless a memory block forced tiling.
    #[test]
    fn decode_tiling_applies_the_area_threshold_unless_tiling_is_forced() {
        use mlx_gen::gen_core::GenerationMemory;
        let request = |width, height, memory| GenerationRequest {
            prompt: "x".into(),
            width,
            height,
            memory,
            ..Default::default()
        };
        // Every upstream preset is above the threshold: bounded at the shipped 512/64.
        for preset in crate::config::PRESETS {
            let cfg = decode_tiling(&request(preset.width, preset.height, None))
                .unwrap_or_else(|| panic!("{} must decode bounded by default", preset.ratio));
            let spatial = cfg.spatial.expect("spatial tiling");
            assert_eq!(spatial.tile_px, DECODE_TILE_EDGE as i32, "{}", preset.ratio);
            assert_eq!(
                spatial.overlap_px, DECODE_OVERLAP as i32,
                "{}",
                preset.ratio
            );
        }
        // The fitted 1024² grid decodes bounded too (tiling saves memory there); at and below
        // 512² the decode is the exact single pass, with or without an explicit (non-forcing)
        // memory block — `tile_vae_decode: false` is "provider decides".
        assert!(decode_tiling(&request(1024, 1024, None)).is_some());
        assert!(decode_tiling(&request(512, 512, None)).is_none());
        assert!(decode_tiling(&request(512, 512, Some(GenerationMemory::default()))).is_none());
        // ...and the same non-forcing block above the threshold still decodes bounded.
        assert!(decode_tiling(&request(2048, 2048, Some(GenerationMemory::default()))).is_some());
        // Forcing tiles at any size, at the request's own geometry.
        let forced = decode_tiling(&request(
            512,
            512,
            Some(GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(256),
                decode_overlap: Some(64),
                ..Default::default()
            }),
        ))
        .unwrap();
        let forced = forced.spatial.expect("spatial tiling");
        assert_eq!((forced.tile_px, forced.overlap_px), (256, 64));
    }

    #[test]
    fn transparent_pixels_composite_to_white() {
        // Two pixels: an opaque red and a fully transparent black.
        let rgba = Array::from_slice(
            &[1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0],
            &[1, 4, 1, 2],
        );
        let rgb = rgba_to_rgb_over_white(&rgba).unwrap();
        let v: Vec<f32> = rgb.as_slice().to_vec();
        assert_eq!(v, vec![1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    }

    #[test]
    fn denoise_report_tracks_perturbed_evaluations_separately() {
        let report = DenoiseReport::default();
        assert!(report.evaluations.is_empty());
        assert!(report.perturbed_evaluations.is_empty());
        let range = gen_core_family::qwen_image_2_1::pag::pag_joint_target_range(128, 384).unwrap();
        assert_eq!(range, 128..384);
        assert!(gen_core_family::qwen_image_2_1::pag::pag_joint_target_range(384, 384).is_err());
    }
}
