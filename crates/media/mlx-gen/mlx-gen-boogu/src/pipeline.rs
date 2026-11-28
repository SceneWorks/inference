//! Boogu Base text-to-image pipeline (E5): tokenize → condition-encode → flow-match denoise with
//! true-CFG → VAE decode. Port of the core `BooguImagePipeline.__call__` path (T2I, no reference
//! images, no rewriter / boosted-orthogonal / image-guidance extras).
//!
//! Scheduler is the snapshot's `FlowMatchEulerDiscreteScheduler` in its **static v1** configuration
//! (`do_shift=true`, `dynamic_time_shift=false`, `time_shift_version="v1"`, `seq_len=4096`): the
//! `linspace(0,1,n+1)[:-1]` grid is logistic-shifted by a constant `mu = lin(seq_len) = 1.15`, then a
//! trailing `1.0` is appended; each Euler step is `x += (t_next − t)·v` (t ascending 0→1, latent
//! initialized as pure noise). True-CFG: `pred = cond + (scale − 1)·(cond − uncond)` with the uncond
//! pass run on the empty (drop) instruction. Per-sample `B=1` (the DiT runs once per condition).
//!
//! ## Component residency (epic 10834, sc-10840)
//!
//! The assembled model splits into two component bundles so a `Sequential`-offload generate can drop
//! the ~17.5 GB Qwen3-VL `mllm/` encoder before the ~20.6 GB DiT loads:
//!
//! * `BooguEncoders` — the phase-A **mllm** (Qwen3-VL condition encoder + its lazily-loaded vision
//!   tower). Turns a prompt/instruction (+ optional reference images) into DiT conditioning; dropped
//!   first under `Sequential`.
//! * `BooguHeavy` — the phase-B **render** bundle (mixed-stream DiT + FLUX.1 16-ch VAE). Loaded after
//!   the mllm is dropped; also VAE-encodes reference/init images (edit / img2img) and decodes the final
//!   latent — so the reference *latents* are produced in the render phase (like qwen-image's
//!   `encode_init_latents`, F-118), and only the mllm-derived conditioning has to persist across the
//!   drop.
//!
//! [`BooguPipeline`] holds both bundles resident and is the byte-exact warm path the real-weight tests
//! drive directly; the [`crate::model`] generator wires the two bundles onto the shared
//! [`mlx_gen::Residency`] seam.

use mlx_gen::exec_policy::{materialize, materialize_all};
use mlx_rs::ops::{add, multiply, subtract};
use mlx_rs::{random, Array, Dtype};

use mlx_gen::driver::{
    run_mlx_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use mlx_gen::gen_core::BoundaryState;
use mlx_gen::image::{decoded_to_image, validate_multiple_of};
use mlx_gen::img2img::{
    add_noise_by_interpolation, preprocess_init_image,
    resolve_reference as resolve_single_reference, resolve_strength,
};
use mlx_gen::media::Image;
use mlx_gen::{
    resolve_flow_schedule, run_flow_sampler, CancelFlag, Error, GenerationRequest, LatentDecoder,
    Progress, Result, SamplerRun, TimestepConvention,
};

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use crate::loader::{load_text_encoder, load_transformer, load_vae, load_vision_tower};
use crate::text_encoder::BooguTextEncoder;
use crate::tokenizer::{BooguTokenizer, EditTokenIds, TextTokenIds};
use crate::transformer::BooguTransformer;
use crate::vision::preprocess::{image_geometry, preprocess_image};
use crate::vision::VisionTower;
use mlx_gen_z_image::vae::Vae;

/// Qwen3-VL image placeholder token (`mllm/config.json::image_token_id`) — the position the vision
/// tower's merged embeds are spliced into for image-conditioned editing.
const IMAGE_TOKEN_ID: i32 = 151655;

/// Host-only admission result for one image-grounded edit. It is produced before residency enters
/// either heavy phase and then reused by the real vision/text encode, making the smart-resize grids,
/// placeholder counts, and exact checked token ids one canonical request contract.
pub(crate) struct EditPreflight {
    positive_text: Option<TextTokenIds>,
    positive_grounded: Option<EditTokenIds>,
    negative_text: Option<TextTokenIds>,
    negative_grounded: Option<EditTokenIds>,
    grids: Vec<[i32; 3]>,
    counts: Vec<usize>,
}

#[cfg(test)]
impl EditPreflight {
    pub(crate) fn admitted_legs(&self) -> (bool, bool, bool, bool) {
        (
            self.positive_text.is_some(),
            self.positive_grounded.is_some(),
            self.negative_text.is_some(),
            self.negative_grounded.is_some(),
        )
    }
}

/// Host-only admission for ordinary positive and optional CFG-negative text conditioning.
pub(crate) struct TextPreflight {
    positive: TextTokenIds,
    negative: Option<TextTokenIds>,
}

impl TextPreflight {
    pub(crate) fn with_negative_prompt(
        mut self,
        tok: &BooguTokenizer,
        prompt: Option<&str>,
    ) -> Result<Self> {
        if let Some(prompt) = prompt.filter(|prompt| !prompt.trim().is_empty()) {
            if self.negative.is_none() {
                return Err(Error::Msg("boogu: a negative prompt requires CFG".into()));
            }
            self.negative = Some(tok.preflight_t2i(prompt)?);
        }
        Ok(self)
    }
}
impl EditPreflight {
    pub(crate) fn with_negative_prompt(
        mut self,
        tok: &BooguTokenizer,
        prompt: Option<&str>,
    ) -> Result<Self> {
        if let Some(prompt) = prompt.filter(|prompt| !prompt.trim().is_empty()) {
            if self.negative_text.is_none() && self.negative_grounded.is_none() {
                return Err(Error::Msg(
                    "boogu edit: a negative prompt requires CFG".into(),
                ));
            }
            if self.negative_text.is_some() {
                self.negative_text = Some(tok.preflight_t2i(prompt)?);
            }
            if self.negative_grounded.is_some() {
                self.negative_grounded =
                    Some(tok.preflight_edit_with_images(prompt, &self.counts)?);
            }
        }
        Ok(self)
    }
}

/// Tokenize every ordinary 1280-limited leg before entering component residency.
pub(crate) fn preflight_text(
    tok: &BooguTokenizer,
    prompt: &str,
    do_cfg: bool,
) -> Result<TextPreflight> {
    let positive = tok.preflight_t2i(prompt)?;
    let negative = do_cfg.then(|| tok.preflight_negative()).transpose()?;
    Ok(TextPreflight { positive, negative })
}

/// Validate every raw reference, derive its exact smart-resize geometry, and tokenize/check the
/// combined edit before any allocation beyond the bounded five-reference host vectors or any
/// text/vision/VAE component entry. This owns the carrier boundary for both the registered generator
/// and direct resident [`BooguPipeline`] callers.
pub(crate) fn preflight_edit(
    tok: &BooguTokenizer,
    references: &[Image],
    instruction: &str,
    do_cfg: bool,
    condition_on_image: bool,
    image_conditioned_negative: bool,
) -> Result<EditPreflight> {
    crate::model::validate_raw_edit_references(references)?;
    if image_conditioned_negative && !condition_on_image {
        return Err(Error::Msg(
            "boogu edit: image-conditioned CFG-negative requires image-conditioned positive".into(),
        ));
    }
    let mut grids = Vec::with_capacity(references.len());
    let mut counts = Vec::with_capacity(references.len());
    for reference in references {
        let geometry = image_geometry(reference.height as i64, reference.width as i64)?;
        grids.push(geometry.grid);
        counts.push(geometry.merged_tokens);
    }
    let positive_text = (!condition_on_image)
        .then(|| tok.preflight_edit(instruction))
        .transpose()?;
    let positive_grounded = condition_on_image
        .then(|| tok.preflight_edit_with_images(instruction, &counts))
        .transpose()?;
    let negative_text = (do_cfg && !image_conditioned_negative)
        .then(|| tok.preflight_negative())
        .transpose()?;
    let negative_grounded = (do_cfg && image_conditioned_negative)
        .then(|| tok.preflight_edit_with_images("", &counts))
        .transpose()?;
    Ok(EditPreflight {
        positive_text,
        positive_grounded,
        negative_text,
        negative_grounded,
        grids,
        counts,
    })
}

/// Direct resident edit admission seam. The component closure is entered only after the same raw
/// carrier and token contracts as the registered generator have succeeded, and receives the exact
/// admitted IDs/grids for reuse by the text/vision encoder and VAE/render path.
pub(crate) fn with_resident_edit_preflight<T>(
    tok: &BooguTokenizer,
    references: &[Image],
    instruction: &str,
    opts: &EditOptions,
    enter_components: impl FnOnce(&EditPreflight) -> Result<T>,
) -> Result<T> {
    let preflight = preflight_edit(
        tok,
        references,
        instruction,
        opts.text_guidance_scale != 1.0,
        opts.condition_on_image,
        opts.condition_on_image && opts.use_input_images_4_neg_instruct,
    )?;
    enter_components(&preflight)
}

/// Static-v1 time-shift parameters from the snapshot `scheduler/scheduler_config.json`
/// (`base_shift 0.5`, `max_shift 1.15`, `seq_len 4096`). The linear map saturates at `seq_len=4096`,
/// so `mu` is the constant `max_shift`.
const SEQ_LEN: f64 = 4096.0;
const BASE_SHIFT: f64 = 0.5;
const MAX_SHIFT: f64 = 1.15;

/// Text-to-image generation knobs. Defaults mirror the reference `__call__`.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub height: u32,
    pub width: u32,
    pub steps: usize,
    pub text_guidance_scale: f32,
    pub seed: u64,
    /// Curated unified-framework integrator (epic 7114). `None` (or an unknown name) is the curated
    /// Euler — the legacy flow-match step within the N1 tolerance.
    pub sampler: Option<String>,
    /// Curated unified-framework scheduler (epic 7114). `None` keeps the native static-shift schedule
    /// (`mu = 1.15`) byte-exact; a curated name re-shapes σ over the same shift.
    pub scheduler: Option<String>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            height: 1024,
            width: 1024,
            steps: 50,
            text_guidance_scale: 4.0,
            seed: 0,
            sampler: None,
            scheduler: None,
        }
    }
}

/// Turbo (DMD few-step) generation knobs. Defaults mirror the standalone turbo pipeline.
#[derive(Debug, Clone)]
pub struct TurboOptions {
    pub height: u32,
    pub width: u32,
    pub steps: usize,
    pub seed: u64,
    /// Additional two-pass CFG strength; zero retains the distilled default.
    pub guidance: f32,
    pub scheduler_shift: Option<f32>,
    /// DMD conditioning sigma — the first (lowest) sigma in the schedule.
    pub conditioning_sigma: f32,
    /// Curated unified-framework integrator (epic 7114). `None` is the native DMD student loop
    /// (predict → flow-renoise with fresh noise), the byte-exact default. A curated name routes the
    /// few-step denoise through [`run_flow_sampler`] over the DMD σ grid instead — the experimental
    /// Turbo sampler axis (sc-7491): the DMD x0 estimate is identical, only the renoise
    /// differs (curated `lcm`/ancestral re-noise VE-additively, the deterministic solvers integrate).
    /// See sc-7491 for the real-weight survey behind the advertised subset.
    pub sampler: Option<String>,
    /// Curated unified-framework scheduler (epic 7114). `None` keeps the native DMD σ grid byte-exact.
    pub scheduler: Option<String>,
}

impl Default for TurboOptions {
    fn default() -> Self {
        Self {
            height: 1024,
            width: 1024,
            steps: 4,
            seed: 0,
            guidance: 0.0,
            scheduler_shift: None,
            conditioning_sigma: 0.001,
            sampler: None,
            scheduler: None,
        }
    }
}

/// Edit (single-reference text+image-to-image) generation knobs. The output resolution is
/// `height`/`width`; the reference image's own dimensions drive the reference latent (both must be
/// multiples of 16). Defaults mirror the Base `__call__` (true-CFG, 50 steps).
#[derive(Debug, Clone)]
pub struct EditOptions {
    pub height: u32,
    pub width: u32,
    pub steps: usize,
    pub text_guidance_scale: f32,
    pub seed: u64,
    /// Faithful Boogu edit (default): route the reference image through the Qwen3-VL vision tower so
    /// the MLLM "sees" it (image-conditioned instruction features). When `false`, the instruction is
    /// encoded text-only (the E7 fallback) — the DiT still gets the spatial reference latent either way.
    pub condition_on_image: bool,
    /// Reference `use_input_images_4_neg_instruct`: also condition the CFG-negative (empty-instruction)
    /// pass on the reference image. Default `false` (the reference default + inference script) — the
    /// negative is the text-only empty/drop instruction. Only meaningful when `condition_on_image`.
    pub use_input_images_4_neg_instruct: bool,
    /// Curated unified-framework integrator (epic 7114); `None` is the curated Euler. As the Base path.
    pub sampler: Option<String>,
    /// Curated unified-framework scheduler (epic 7114); `None` keeps the native static-shift schedule.
    pub scheduler: Option<String>,
}

impl Default for EditOptions {
    fn default() -> Self {
        Self {
            height: 1024,
            width: 1024,
            steps: 50,
            text_guidance_scale: 4.0,
            seed: 0,
            condition_on_image: true,
            use_input_images_4_neg_instruct: false,
            sampler: None,
            scheduler: None,
        }
    }
}

/// The phase-A **mllm** encoder bundle (epic 10834, sc-10840) — the Qwen3-VL condition encoder (`mllm/`
/// text tower, ~17.5 GB bf16) plus its lazily-loaded (f32) vision tower for image-conditioned editing.
/// Everything the mllm needs to turn a prompt/instruction (+ optional reference images) into DiT
/// conditioning lives here; nothing it produces references the DiT/VAE, so the whole bundle can be
/// dropped before the render bundle loads (`Sequential` offload).
pub(crate) struct BooguEncoders {
    te: BooguTextEncoder,
    /// Snapshot root — kept so the vision tower can be lazily loaded from `mllm/` on first edit.
    root: PathBuf,
    /// Lazily-loaded (f32) Qwen3-VL vision tower; `None` until the first image-conditioned edit.
    vision: RefCell<Option<VisionTower>>,
}

/// The phase-B **render** bundle: the mixed-stream DiT (~20.6 GB bf16) + the FLUX.1 16-ch VAE. Loaded
/// AFTER the mllm is dropped under `Sequential`, bounding peak unified memory to `max(mllm, DiT+VAE)`
/// instead of their sum. The VAE both encodes reference/init images (edit / img2img — [`Self::
/// encode_ref_latents`] / [`Self::encode_init_clean`]) and decodes the final latent, so it lives with
/// the DiT (never the mllm): the reference latents are produced in the render phase, and only the
/// mllm-derived conditioning has to persist across the drop.
pub(crate) struct BooguHeavy {
    dit: BooguTransformer,
    vae: Vae,
}

/// The materialized mllm conditioning for the true-CFG Base and instruction-Edit paths: the positive
/// instruction hidden states + mask, and (when CFG is active) the empty/drop-instruction uncond twin.
/// Produced in phase A; under `Sequential` [`Self::materialize`] `eval`s it before the mllm is dropped
/// so no un-evaluated output keeps the ~17.5 GB encoder referenced through MLX's lazy graph.
pub(crate) struct BooguBaseCond {
    cond: Array,
    cond_mask: Array,
    uncond: Option<(Array, Array)>,
}

impl BooguBaseCond {
    /// Force-evaluate the conditioning tensors (cond + mask + optional uncond twin) while the encoder
    /// is still alive — MLX is lazy, so an un-evaluated output would keep the encoder referenced and
    /// the `Sequential` drop would free nothing. No-op-equivalent under `Resident` (never called).
    pub(crate) fn materialize(&self) -> Result<()> {
        let mut arrays = vec![&self.cond, &self.cond_mask];
        if let Some((hidden, mask)) = &self.uncond {
            arrays.push(hidden);
            arrays.push(mask);
        }
        materialize_all(arrays)?;
        Ok(())
    }
}

impl BooguEncoders {
    /// Load the Qwen3-VL condition encoder from a snapshot's `mllm/`. The vision tower (edit-only)
    /// loads lazily on the first image-conditioned edit, so the text-to-image paths keep their footprint.
    pub(crate) fn load(root: &Path) -> Result<Self> {
        Ok(Self {
            te: load_text_encoder(root)?,
            root: root.to_path_buf(),
            vision: RefCell::new(None),
        })
    }

    /// Quantize the Qwen3-VL text tower (Q4/Q8) in place — the mllm half of the E8 quant scope. The
    /// lazily-loaded f32 vision tower stays dense (E7b-1 parity finding). No-op on an already-packed base.
    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.te.quantize(bits)
    }

    /// Base / img2img true-CFG conditioning: the positive instruction, plus (when `guidance > 1`) the
    /// empty/drop CFG-negative instruction. Byte-identical to the pre-split inline encode.
    pub(crate) fn encode_base_preflight(&self, preflight: &TextPreflight) -> Result<BooguBaseCond> {
        let (cond_ids, cond_mask) = preflight.positive.to_arrays()?;
        let cond = self.te.last_hidden(&cond_ids, &cond_mask)?;
        let uncond = if let Some(negative) = &preflight.negative {
            let (u_ids, u_mask) = negative.to_arrays()?;
            Some((self.te.last_hidden(&u_ids, &u_mask)?, u_mask))
        } else {
            None
        };
        Ok(BooguBaseCond {
            cond,
            cond_mask,
            uncond,
        })
    }

    /// Turbo (CFG-free DMD student) conditioning: the positive instruction only (no unconditional
    /// branch — the guided velocity is distilled into the weights).
    pub(crate) fn encode_turbo_preflight(
        &self,
        preflight: &TextPreflight,
    ) -> Result<BooguBaseCond> {
        self.encode_base_preflight(preflight)
    }

    /// Instruction-Edit conditioning (true-CFG). Faithful edit (`condition_on_image`) runs the
    /// references through the Qwen3-VL vision tower so the MLLM sees them (image-conditioned instruction
    /// features); otherwise the instruction is encoded text-only. The CFG-negative is the empty/drop
    /// instruction, optionally image-conditioned (`use_input_images_4_neg_instruct`).
    /// Consume a previously admitted image-grounded edit. The generator uses this entry so the
    /// preflight occurs before [`mlx_gen::Residency`] can load or call either tower/VAE phase.
    pub(crate) fn encode_edit_preflight(
        &self,
        references: &[Image],
        opts: &EditOptions,
        preflight: Option<&EditPreflight>,
    ) -> Result<BooguBaseCond> {
        let (cond, cond_mask) = if opts.condition_on_image {
            let preflight = preflight.ok_or_else(|| {
                Error::Msg("boogu edit: image conditioning omitted its preflight".into())
            })?;
            let tokens = preflight.positive_grounded.as_ref().ok_or_else(|| {
                Error::Msg("boogu edit: positive image conditioning was not admitted".into())
            })?;
            self.encode_image_instruction_preflight(references, preflight, tokens)?
        } else {
            let tokens = preflight
                .and_then(|preflight| preflight.positive_text.as_ref())
                .ok_or_else(|| {
                    Error::Msg("boogu edit: positive text conditioning was not admitted".into())
                })?;
            let (ids, mask) = tokens.to_arrays()?;
            (self.te.last_hidden(&ids, &mask)?, mask)
        };
        let uncond = if opts.text_guidance_scale != 1.0 {
            if opts.condition_on_image && opts.use_input_images_4_neg_instruct {
                let preflight = preflight.ok_or_else(|| {
                    Error::Msg(
                        "boogu edit: negative image conditioning omitted its preflight".into(),
                    )
                })?;
                let tokens = preflight.negative_grounded.as_ref().ok_or_else(|| {
                    Error::Msg("boogu edit: negative image conditioning was not admitted".into())
                })?;
                Some(self.encode_image_instruction_preflight(references, preflight, tokens)?)
            } else {
                let negative = preflight
                    .and_then(|preflight| preflight.negative_text.as_ref())
                    .ok_or_else(|| {
                        Error::Msg("boogu edit: CFG-negative conditioning was not admitted".into())
                    })?;
                let (u_ids, u_mask) = negative.to_arrays()?;
                Some((self.te.last_hidden(&u_ids, &u_mask)?, u_mask))
            }
        } else {
            None
        };
        Ok(BooguBaseCond {
            cond,
            cond_mask,
            uncond,
        })
    }

    /// Image-conditioned instruction features for the edit path: preprocess each reference, run the
    /// (lazily-loaded, f32) Qwen3-VL vision tower over each, build the chat template with one image
    /// block per reference, and run the multi-image-conditioned MLLM forward. Returns
    /// `(features [1, L, 4096], mask [1, L])` — the same `(hidden, mask)` shape the DiT
    /// `forward_edit_multi` consumes, but with each `<|image_pad|>` run carrying its reference's merged
    /// embeds + deepstack injections. A single reference is the `references.len() == 1` case.
    fn encode_image_instruction_preflight(
        &self,
        references: &[Image],
        preflight: &EditPreflight,
        tokens: &EditTokenIds,
    ) -> Result<(Array, Array)> {
        if references.len() != preflight.grids.len() || references.len() != preflight.counts.len() {
            return Err(Error::Msg(
                "boogu edit: reference set changed after preflight".into(),
            ));
        }
        self.ensure_vision()?;
        let vision = self.vision.borrow();
        let tower = vision
            .as_ref()
            .expect("vision tower loaded by ensure_vision");

        // Each reference → Qwen3-VL preprocessing (its own smart-resize / grid) → vision tower; collect
        // per-image embeds / deepstack / grid + the merged-token count that drives the chat template.
        let mut image_embeds: Vec<Array> = Vec::with_capacity(references.len());
        let mut deepstacks: Vec<Vec<Array>> = Vec::with_capacity(references.len());
        for (index, r) in references.iter().enumerate() {
            let rgb = image::RgbImage::from_raw(r.width, r.height, r.pixels.clone()).ok_or_else(
                || Error::Msg("boogu edit: reference pixels != width·height·3".into()),
            )?;
            let (pixel_values, grid) = preprocess_image(&rgb)?;
            if grid != preflight.grids[index] {
                return Err(Error::Msg(format!(
                    "boogu edit: reference {index} smart-resize grid changed after preflight"
                )));
            }
            let (embeds, deepstack) = tower.forward(&pixel_values, &[grid])?;
            let actual = embeds.shape()[0] as usize;
            if actual != preflight.counts[index] {
                return Err(Error::Msg(format!(
                    "boogu edit: reference {index} vision tower returned {actual} tokens; preflight admitted {}",
                    preflight.counts[index]
                )));
            }
            image_embeds.push(embeds);
            deepstacks.push(deepstack);
        }

        // Chat template with one `<|image_pad|>` block per reference, then the multi-image-conditioned
        // MLLM forward (per-image vision splice + 3-D MRoPE advancing per image + deepstack injection).
        let (ids, mask) = tokens.to_arrays()?;
        let feats = self.te.last_hidden_with_image_multi(
            &ids,
            &mask,
            &image_embeds,
            &deepstacks,
            &preflight.grids,
            IMAGE_TOKEN_ID,
        )?;
        Ok((feats, mask))
    }

    /// Ensure the Qwen3-VL vision tower is loaded (lazy, cached). Loaded from the snapshot's `mllm/`
    /// (f32 — see [`load_vision_tower`]) only on the first image-conditioned edit, so the T2I paths
    /// never pay for it.
    fn ensure_vision(&self) -> Result<()> {
        let needs_load = self.vision.borrow().is_none();
        if needs_load {
            let tower = load_vision_tower(&self.root)?;
            *self.vision.borrow_mut() = Some(tower);
        }
        Ok(())
    }
}

impl BooguHeavy {
    /// Load the DiT + FLUX.1 VAE from a standard Boogu snapshot (`transformer/`, `vae/`).
    pub(crate) fn load(root: &Path) -> Result<Self> {
        Ok(Self {
            dit: load_transformer(root)?,
            vae: load_vae(root)?,
        })
    }

    /// Quantize the DiT (~20.6 GB bf16) to Q4/Q8 in place — the render half of the E8 quant scope. The
    /// FLUX.1 VAE (decode-precision-sensitive) stays dense. No-op on an already-packed base.
    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.dit.quantize(bits)
    }

    /// VAE-encode a single init/reference image into a clean latent `[1, 16, H/8, W/8]` at the output
    /// resolution (img2img latent-init). `preprocess_init_image` LANCZOS-resizes to W×H and normalizes
    /// to `[-1,1]` NCHW. Seed-independent — the caller hoists it once across the `count` loop.
    pub(crate) fn encode_init_clean(&self, init: &Image, width: u32, height: u32) -> Result<Array> {
        self.vae
            .encode(&preprocess_init_image(init, width, height)?)
    }

    /// VAE-encode each edit reference into its own clean latent `[1, 16, rH/8, rW/8]` (packed into the
    /// DiT image sequence by `forward_edit_multi`). Validates the `1..` count + per-reference
    /// multiple-of-16 dims. Seed-independent — hoisted once across the `count` loop.
    pub(crate) fn encode_ref_latents(&self, references: &[Image]) -> Result<Vec<Array>> {
        if references.is_empty() {
            return Err(Error::Msg(
                "boogu edit: at least one reference image is required".into(),
            ));
        }
        references
            .iter()
            .map(|r| {
                validate_multiple_of(r.width, r.height, crate::RES_MULTIPLE, "boogu")?;
                self.vae.encode(&image_to_pixels(r)?)
            })
            .collect()
    }
}

/// Boogu residual classifier-free guidance combine (`PIPE-8`):
/// `cond + residual_weight·(cond − uncond)`, preserving Boogu's exact BF16/FP32 promotion order.
fn boogu_residual_cfg_combine(cond: &Array, uncond: &Array, residual_weight: f32) -> Result<Array> {
    Ok(add(
        cond,
        multiply(subtract(cond, uncond)?, Array::from_f32(residual_weight))?,
    )?)
}

/// Typed `FamilyDriver` for Boogu Turbo's native DMD predict-and-renoise loop (`SW-6969`).
///
/// Generic over its forward-prediction seam so weights-free Tier 0 conformance tests can verify
/// slicing, boundary clean estimates, cancellation, and typed refusals without loading weights.
pub struct BooguTurboDmdDriver<F> {
    support: DriverSupport,
    /// Ascending clean-fraction sigmas for the active pass (`len() == total_steps`).
    sigmas: Vec<f32>,
    /// Absolute schedule start offset (non-zero for img2img) so renoise keys `seed + step_offset + step + 1`
    /// match the unsplit img2img trajectory bit-for-bit.
    step_offset: usize,
    forward: F,
}

/// Primary [`DriverSupport`] declaration for Boogu Turbo DMD denoising.
pub(crate) fn boogu_turbo_driver_support() -> DriverSupport {
    DriverSupport {
        driver_id: "boogu_turbo_dmd",
        arbitrary_slice: true,
        carry_history: true,
        reset_history: true,
        renoise_from_clean: false,
        geometry_change: false,
        read_only_boundary_estimate: true,
        previous_estimate_capture: false,
        uses_global_rng: false,
        refusal_reasons: DriverRefusalReasons {
            renoise_from_clean: "Boogu Turbo DMD owns its internal clean-to-renoise step and refuses external Renoise transitions",
            geometry_change: "Boogu Turbo DMD does not support mid-trajectory spatial resampling",
            ..DriverRefusalReasons::default()
        },
    }
}

impl<F> BooguTurboDmdDriver<F>
where
    F: Fn(&Array, f32, usize) -> Result<Array>,
{
    /// Construct a Boogu Turbo DMD driver over the active clean-fraction `sigmas` and `forward` seam.
    pub fn new(sigmas: Vec<f32>, step_offset: usize, forward: F) -> Self {
        Self {
            support: boogu_turbo_driver_support(),
            sigmas,
            step_offset,
            forward,
        }
    }

    fn clean_estimate(&self, lat: &Array, pred: &Array, sigma: f32) -> Result<Array> {
        Ok(add(
            lat.as_dtype(Dtype::Float32)?,
            multiply(pred.as_dtype(Dtype::Float32)?, Array::from_f32(1.0 - sigma))?,
        )?)
    }
}

impl<F> FamilyDriver<Array> for BooguTurboDmdDriver<F>
where
    F: Fn(&Array, f32, usize) -> Result<Array>,
{
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Array>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Array>,
    ) -> mlx_gen::gen_core::Result<BoundaryState<Array>> {
        self.support.validate_slice(&input, state)?;
        if input.total_steps != self.sigmas.len() {
            return Err(mlx_gen::gen_core::Error::Unsupported(format!(
                "{}: total_steps={} does not match DMD sigma schedule len={}",
                self.support.driver_id,
                input.total_steps,
                self.sigmas.len()
            )));
        }
        state.enter_slice(&input)?;

        let mut lat = match input.state {
            BoundaryState::XSigma(x)
            | BoundaryState::CleanEstimate { latent: x, .. }
            | BoundaryState::RouteSpecific { state: x, .. } => x,
        };

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(mlx_gen::gen_core::Error::Canceled);
            }
            let sigma = self.sigmas[step];
            let next_sigma = self.sigmas.get(step + 1).copied().unwrap_or(1.0);
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma,
                next_sigma,
            };
            hooks.observe(&info, &lat)?;
            let pred = (self.forward)(&lat, sigma, step)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);
            // Predict (clean estimate): x += (1 − sigma)·v, in f32.
            lat = self.clean_estimate(&lat, &pred, sigma)?;
            // Renoise to the next sigma level with fresh keyed noise (all but the final step).
            if step + 1 < input.total_steps {
                let _draw = state.next_draw_index();
                let key = random::key(
                    input
                        .seed
                        .wrapping_add((self.step_offset + step + 1) as u64),
                )
                .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?;
                let noise = random::normal::<f32>(lat.shape(), None, None, Some(&key))
                    .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?;
                lat = add(
                    multiply(&noise, Array::from_f32(1.0 - next_sigma))
                        .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?,
                    multiply(&lat, Array::from_f32(next_sigma))
                        .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?,
                )
                .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?;
            }
            lat = hooks.post_step(&info, lat)?;
            hooks.materialize(&info, &lat)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);

        if input.request_boundary_estimate {
            if input.cancel.is_cancelled() {
                return Err(mlx_gen::gen_core::Error::Canceled);
            }
            let est = if input.span.end < self.sigmas.len() {
                let sigma = self.sigmas[input.span.end];
                let pred = (self.forward)(&lat, sigma, input.span.end)?;
                state.record_evaluation(DriverEvaluationKind::BoundaryEstimate);
                self.clean_estimate(&lat, &pred, sigma)?
            } else {
                state.record_evaluation(DriverEvaluationKind::BoundaryEstimate);
                lat.clone()
            };
            return Ok(BoundaryState::CleanEstimate {
                latent: est,
                source: mlx_gen::gen_core::EstimateSource::EndpointEvaluation,
            });
        }

        Ok(BoundaryState::XSigma(lat))
    }
}

impl BooguHeavy {
    /// True-CFG flow velocity for the Base / img2img paths: `pred = cond + (scale − 1)·(cond − uncond)`
    /// (or `cond` alone when CFG is off), negated into `run_flow_sampler`'s noise-fraction FLOW
    /// convention and cast to f32. Shared by [`Self::render_base_t2i`] and [`Self::render_base_img2img`].
    fn base_velocity(
        &self,
        x: &Array,
        timestep: f32,
        c: &BooguBaseCond,
        scale: f32,
    ) -> Result<Array> {
        let (residual_weight, negate_sign) =
            mlx_gen::gen_core::guidance::boogu_residual_cfg_weights(scale);
        let t = Array::from_slice(&[timestep], &[1]);
        let cond_v = self.dit.forward(x, &t, &c.cond, &c.cond_mask)?;
        let pred = match &c.uncond {
            Some((u_hidden, u_mask)) => {
                let uncond_v = self.dit.forward(x, &t, u_hidden, u_mask)?;
                boogu_residual_cfg_combine(&cond_v, &uncond_v, residual_weight)?
            }
            None => cond_v,
        };
        Ok(multiply(
            &pred.as_dtype(Dtype::Float32)?,
            Array::from_f32(negate_sign),
        )?)
    }

    /// True-CFG flow velocity for the Edit path — identical to [`Self::base_velocity`] but with the
    /// reference latents threaded through the DiT's `forward_edit_multi` (`[ref₀; …; ref_{N-1}; noise]`).
    fn edit_velocity(
        &self,
        x: &Array,
        ref_latents: &[Array],
        timestep: f32,
        c: &BooguBaseCond,
        scale: f32,
    ) -> Result<Array> {
        let (residual_weight, negate_sign) =
            mlx_gen::gen_core::guidance::boogu_residual_cfg_weights(scale);
        let t = Array::from_slice(&[timestep], &[1]);
        let cond_v = self
            .dit
            .forward_edit_multi(x, ref_latents, &t, &c.cond, &c.cond_mask)?;
        let pred = match &c.uncond {
            Some((u_hidden, u_mask)) => {
                let uncond_v = self
                    .dit
                    .forward_edit_multi(x, ref_latents, &t, u_hidden, u_mask)?;
                boogu_residual_cfg_combine(&cond_v, &uncond_v, residual_weight)?
            }
            None => cond_v,
        };
        Ok(multiply(
            &pred.as_dtype(Dtype::Float32)?,
            Array::from_f32(negate_sign),
        )?)
    }

    /// Render one Base (true-CFG) image from pure noise. `sigmas` is the (possibly `from_ldm`-truncated)
    /// schedule; `c` is the phase-A conditioning; the per-image seed lives on `opts.seed`.
    pub(crate) fn render_base_t2i(
        &self,
        c: &BooguBaseCond,
        opts: &GenerateOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.render_base_t2i_with_run(c, opts, sigmas, decoder, cancel, on_progress, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_base_t2i_with_run(
        &self,
        c: &BooguBaseCond,
        opts: &GenerateOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    ) -> Result<Image> {
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "boogu")?;
        let (init_w, init_h) =
            run.map_or((opts.width, opts.height), |r| r.plan().phase_output_size(0));
        let lat = init_noise(init_h, init_w, opts.seed, 0)?;
        let scale = opts.text_guidance_scale;
        let lat = match run {
            Some(run) => {
                run.reset_image_denoise_phases();
                let spans = run.plan().denoise_spans();
                let out = mlx_gen::sampler::run_flow_sampler_with_phase_transition_spans(
                    SamplerRun {
                        sampler_name: Some(run.plan().sampler()),
                        sigmas: run.plan().denoise_sigmas(),
                        seed: opts.seed,
                        cancel,
                        on_progress,
                    },
                    TimestepConvention::OneMinusSigma,
                    lat,
                    &spans,
                    Some(run),
                    |_, _| {},
                    |x, timestep| self.base_velocity(x, timestep, c, scale),
                    None,
                )?;
                run.finish_image_denoise_phases()?;
                out
            }
            None => run_flow_sampler(
                SamplerRun {
                    sampler_name: opts.sampler.as_deref(),
                    sigmas,
                    seed: opts.seed,
                    cancel,
                    on_progress,
                },
                TimestepConvention::OneMinusSigma,
                lat,
                |x, timestep| self.base_velocity(x, timestep, c, scale),
            )?,
        };
        on_progress(Progress::Decoding);
        match run {
            Some(run) => run.decode_phase(|| self.decode_latents(&lat, decoder)),
            None => self.decode_latents(&lat, decoder),
        }
    }

    /// Render one Base (true-CFG) **img2img** image: seed the denoise from the (pre-encoded) `clean`
    /// reference latent blended with noise at `σ_k = sigmas[start_step]` and run the true-CFG Euler over
    /// the tail `sigmas[start..]`. `clean` is hoisted by the caller (seed-independent). Byte-identical to
    /// the pre-split path — only the VAE-encode of the reference moved out to [`Self::encode_init_clean`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_base_img2img(
        &self,
        c: &BooguBaseCond,
        clean: &Array,
        start_step: usize,
        opts: &GenerateOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.render_base_img2img_with_run(
            c,
            clean,
            start_step,
            opts,
            sigmas,
            decoder,
            cancel,
            on_progress,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_base_img2img_with_run(
        &self,
        c: &BooguBaseCond,
        clean: &Array,
        start_step: usize,
        opts: &GenerateOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    ) -> Result<Image> {
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "boogu")?;
        let (init_w, init_h) =
            run.map_or((opts.width, opts.height), |r| r.plan().phase_output_size(0));
        let noise = init_noise(init_h, init_w, opts.seed, 0)?;
        let start = start_step.min(sigmas.len().saturating_sub(1));
        let start_sigma = match run {
            Some(run) => *run
                .plan()
                .denoise_sigmas()
                .first()
                .unwrap_or(&sigmas[start]),
            None => sigmas[start],
        };
        let lat = add_noise_by_interpolation(clean, &noise, start_sigma)?;
        let denoise_sigmas = &sigmas[start..];
        let scale = opts.text_guidance_scale;
        let lat = match run {
            Some(run) => {
                run.reset_image_denoise_phases();
                let spans = run.plan().denoise_spans();
                let out = mlx_gen::sampler::run_flow_sampler_with_phase_transition_spans(
                    SamplerRun {
                        sampler_name: Some(run.plan().sampler()),
                        sigmas: run.plan().denoise_sigmas(),
                        seed: opts.seed,
                        cancel,
                        on_progress,
                    },
                    TimestepConvention::OneMinusSigma,
                    lat,
                    &spans,
                    Some(run),
                    |_, _| {},
                    |x, timestep| self.base_velocity(x, timestep, c, scale),
                    None,
                )?;
                run.finish_image_denoise_phases()?;
                out
            }
            None => run_flow_sampler(
                SamplerRun {
                    sampler_name: opts.sampler.as_deref(),
                    sigmas: denoise_sigmas,
                    seed: opts.seed,
                    cancel,
                    on_progress,
                },
                TimestepConvention::OneMinusSigma,
                lat,
                |x, timestep| self.base_velocity(x, timestep, c, scale),
            )?,
        };
        on_progress(Progress::Decoding);
        match run {
            Some(run) => run.decode_phase(|| self.decode_latents(&lat, decoder)),
            None => self.decode_latents(&lat, decoder),
        }
    }

    /// Render one Turbo (DMD few-step, CFG-free) image from pure noise. A selected sampler/scheduler
    /// routes through the curated unified framework over the DMD σ grid; unset is the native DMD loop.
    pub(crate) fn render_turbo_t2i(
        &self,
        c: &BooguBaseCond,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "boogu")?;

        if turbo_uses_curated(opts.sampler.as_deref(), opts.scheduler.as_deref()) {
            // F-093 / sc-11122: a scheduler-only request defaults the sampler to `lcm` so the curated
            // branch never resolves to the excluded Euler on the DMD student.
            let sampler = turbo_curated_sampler(opts.sampler.as_deref());
            let lat = init_noise(opts.height, opts.width, opts.seed, 0)?;
            let native = turbo_native_sigmas(opts.conditioning_sigma, opts.steps);
            let sigmas = mlx_gen::resolve_flow_schedule_with_shift(
                opts.scheduler.as_deref(),
                opts.scheduler_shift,
                0.0,
                opts.steps,
                &native,
            )?;
            let lat = run_flow_sampler(
                SamplerRun {
                    sampler_name: Some(sampler),
                    sigmas: &sigmas,
                    seed: opts.seed,
                    cancel,
                    on_progress,
                },
                TimestepConvention::OneMinusSigma,
                lat,
                |x, timestep| self.base_velocity(x, timestep, c, 1.0 + opts.guidance),
            )?;
            on_progress(Progress::Decoding);
            return self.decode_latents(&lat, decoder);
        }

        let lat = init_noise(opts.height, opts.width, opts.seed, 0)?;
        let sigmas = mlx_gen::gen_core::sampling::boogu_dmd_shifted_sigmas(
            opts.conditioning_sigma,
            opts.steps,
            opts.scheduler_shift,
        )?;
        let lat = self.denoise_turbo_native(
            c,
            opts.guidance,
            lat,
            &sigmas,
            0,
            opts.height,
            opts.width,
            opts.seed,
            cancel,
            on_progress,
        )?;
        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder)
    }

    /// Render one Turbo **img2img** image: seed the few-step DMD denoise from the (pre-encoded) `clean`
    /// reference latent noise-blended at the start σ. Curated + native branches mirror the t2i path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_turbo_img2img(
        &self,
        c: &BooguBaseCond,
        clean: &Array,
        start_step: usize,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "boogu")?;

        let noise = init_noise(opts.height, opts.width, opts.seed, 0)?;

        if turbo_uses_curated(opts.sampler.as_deref(), opts.scheduler.as_deref()) {
            let sampler = turbo_curated_sampler(opts.sampler.as_deref());
            let native = turbo_native_sigmas(opts.conditioning_sigma, opts.steps);
            let full = mlx_gen::resolve_flow_schedule_with_shift(
                opts.scheduler.as_deref(),
                opts.scheduler_shift,
                0.0,
                opts.steps,
                &native,
            )?;
            let start = start_step.min(full.len().saturating_sub(1));
            let lat = add_noise_by_interpolation(clean, &noise, full[start])?;
            let sigmas = &full[start..];
            let lat = run_flow_sampler(
                SamplerRun {
                    sampler_name: Some(sampler),
                    sigmas,
                    seed: opts.seed,
                    cancel,
                    on_progress,
                },
                TimestepConvention::OneMinusSigma,
                lat,
                |x, timestep| self.base_velocity(x, timestep, c, 1.0 + opts.guidance),
            )?;
            on_progress(Progress::Decoding);
            return self.decode_latents(&lat, decoder);
        }

        // Native DMD student loop seeded from the noise-blended reference (see the pre-split note: the
        // native clean-fraction `c_k` → noise-fraction `1 − c_k` matches the curated blend byte-for-byte).
        let sigmas = mlx_gen::gen_core::sampling::boogu_dmd_shifted_sigmas(
            opts.conditioning_sigma,
            opts.steps,
            opts.scheduler_shift,
        )?;
        let start = start_step.min(sigmas.len().saturating_sub(1));
        let lat = add_noise_by_interpolation(clean, &noise, 1.0 - sigmas[start])?;
        let lat = self.denoise_turbo_native(
            c,
            opts.guidance,
            lat,
            &sigmas,
            start,
            opts.height,
            opts.width,
            opts.seed,
            cancel,
            on_progress,
        )?;
        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder)
    }

    /// Render one Edit (true-CFG) image: flow-match denoise from pure noise with the (pre-encoded)
    /// reference latents packed into the DiT image sequence. `c` is the phase-A (optionally
    /// image-conditioned) instruction conditioning; `ref_latents` is hoisted by the caller.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_edit(
        &self,
        c: &BooguBaseCond,
        ref_latents: &[Array],
        opts: &EditOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.render_edit_with_run(
            c,
            ref_latents,
            opts,
            sigmas,
            decoder,
            cancel,
            on_progress,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_edit_with_run(
        &self,
        c: &BooguBaseCond,
        ref_latents: &[Array],
        opts: &EditOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    ) -> Result<Image> {
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "boogu")?;
        let (init_w, init_h) =
            run.map_or((opts.width, opts.height), |r| r.plan().phase_output_size(0));
        let lat = init_noise(init_h, init_w, opts.seed, 0)?;
        let scale = opts.text_guidance_scale;
        let lat = match run {
            Some(run) => {
                run.reset_image_denoise_phases();
                let spans = run.plan().denoise_spans();
                let out = mlx_gen::sampler::run_flow_sampler_with_phase_transition_spans(
                    SamplerRun {
                        sampler_name: Some(run.plan().sampler()),
                        sigmas: run.plan().denoise_sigmas(),
                        seed: opts.seed,
                        cancel,
                        on_progress,
                    },
                    TimestepConvention::OneMinusSigma,
                    lat,
                    &spans,
                    Some(run),
                    |_, _| {},
                    |x, timestep| self.edit_velocity(x, ref_latents, timestep, c, scale),
                    None,
                )?;
                run.finish_image_denoise_phases()?;
                out
            }
            None => run_flow_sampler(
                SamplerRun {
                    sampler_name: opts.sampler.as_deref(),
                    sigmas,
                    seed: opts.seed,
                    cancel,
                    on_progress,
                },
                TimestepConvention::OneMinusSigma,
                lat,
                |x, timestep| self.edit_velocity(x, ref_latents, timestep, c, scale),
            )?,
        };
        on_progress(Progress::Decoding);
        match run {
            Some(run) => run.decode_phase(|| self.decode_latents(&lat, decoder)),
            None => self.decode_latents(&lat, decoder),
        }
    }

    /// The native DMD student few-step loop, shared by the Turbo t2i and img2img paths so the two never
    /// diverge (F-093 / sc-11122). Routed through [`BooguTurboDmdDriver`] under the typed `FamilyDriver`
    /// contract (`SW-6969`): each step predicts `x += (1 − σ)·v` (f32), then — except on the final entry —
    /// renoises to `x = (1 − σ_next)·noise + σ_next·x` with fresh keyed per-step noise.
    #[allow(clippy::too_many_arguments)]
    fn denoise_turbo_native(
        &self,
        c: &BooguBaseCond,
        guidance: f32,
        lat: Array,
        sigmas: &[f32],
        start: usize,
        height: u32,
        width: u32,
        seed: u64,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let run_sigmas = sigmas[start..].to_vec();
        let total_steps = run_sigmas.len();
        let driver = BooguTurboDmdDriver::new(run_sigmas, start, |lat, sigma, _step| {
            let t = Array::from_slice(&[sigma], &[1]);
            let pred = self.dit.forward(lat, &t, &c.cond, &c.cond_mask)?;
            if let Some((negative, mask)) = &c.uncond {
                let negative = self.dit.forward(lat, &t, negative, mask)?;
                let (residual_weight, _) =
                    mlx_gen::gen_core::guidance::boogu_turbo_residual_cfg_weights(guidance);
                boogu_residual_cfg_combine(&pred, &negative, residual_weight)
            } else {
                Ok(pred)
            }
        });
        let mut run_state = DriverRunState::new();
        let mut on_materialize = |_info: &DriverStepInfo, lat: &Array| {
            materialize(lat).map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))
        };
        let mut hooks = StepHooks::new(on_progress);
        hooks.on_materialize = Some(&mut on_materialize);
        let mut spec = SliceSpec::full(total_steps);
        spec.geometry = Some((width, height));
        let out = run_mlx_driver_slices(
            &driver,
            [spec],
            BoundaryState::XSigma(lat),
            total_steps,
            seed,
            cancel,
            None,
            &mut run_state,
            &mut hooks,
            |_, state, _| Ok(state),
        )?;
        let lat = match out {
            BoundaryState::XSigma(x)
            | BoundaryState::CleanEstimate { latent: x, .. }
            | BoundaryState::RouteSpecific { state: x, .. } => x,
        };
        mlx_gen::image_execution::sampled_native_with_rng(
            "boogu-dmd-predict-renoise-v1",
            "clean-fraction",
            lat.dtype(),
            &sigmas[start..],
            seed,
            "mlx-keyed-normal-v1;initial=seed;renoise=seed+step,wrapping-u64",
        );
        mlx_gen::image_execution::scalar("boogu.turbo_guidance", guidance);
        mlx_gen::image_execution::policy_debug("boogu.turbo_start", &start);
        Ok(lat)
    }

    /// VAE-decode (or PiD-decode) a final latent `[1, 16, H/8, W/8]` → RGB8 image. z-image `Vae::decode`
    /// de-normalizes (`z/scaling + shift`) internally, so the raw post-denoise latent is passed; PiD
    /// consumes that same normalized latent and additionally 4× super-resolves. `decoder` is `Some` only
    /// when the request set `use_pid` and a PiD overlay was loaded (epic 7840, sc-7846); else native VAE.
    fn decode_latents(&self, lat: &Array, decoder: Option<&dyn LatentDecoder>) -> Result<Image> {
        let decoder: &dyn LatentDecoder = decoder.unwrap_or(&self.vae);
        mlx_gen::ensure_decoder_compatible(Some(&mlx_gen::gen_core::FLUX1_LATENT_SPACE), decoder)?;
        let decoded = decoder.decode(lat)?.as_dtype(Dtype::Float32)?; // VAE [1,3,1,H,W]; PiD [1,3,4H,4W]
        decoded_to_image(&decoded)
    }
}

/// The assembled Boogu pipeline holding both component bundles resident: tokenizer + `BooguEncoders`
/// (Qwen3-VL condition encoder + lazy vision tower) + `BooguHeavy` (DiT + FLUX.1 VAE). This is the
/// byte-exact warm path the real-weight tests drive directly; the [`crate::model`] generator stages the
/// same two bundles onto the shared [`mlx_gen::Residency`] seam for `Sequential` offload.
pub struct BooguPipeline {
    tok: BooguTokenizer,
    enc: BooguEncoders,
    heavy: BooguHeavy,
}

impl BooguPipeline {
    /// Load the text-to-image components from a standard Boogu snapshot (`mllm/`, `transformer/`,
    /// `vae/`). The vision tower (edit-only) loads lazily on the first edit.
    pub fn from_snapshot(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        Ok(Self {
            tok: BooguTokenizer::from_snapshot(root)?,
            enc: BooguEncoders::load(root)?,
            heavy: BooguHeavy::load(root)?,
        })
    }

    /// Generate one RGB image from a text prompt. Convenience wrapper over
    /// [`Self::generate_with_progress`] with no cancellation and a no-op progress sink.
    pub fn generate(&self, prompt: &str, opts: &GenerateOptions) -> Result<Image> {
        let sigmas = base_flow_schedule(opts.steps, opts.scheduler.as_deref());
        self.generate_with_progress(prompt, opts, &sigmas, None, &CancelFlag::new(), &mut |_| {})
    }

    /// Generate one RGB image from a text prompt, streaming [`Progress`] and honoring `cancel` at
    /// each denoise step. A pre/mid-flight cancellation returns [`Error::Canceled`]; the per-step
    /// `eval` bounds the lazy MLX graph and lets the cancel check interrupt mid-render.
    ///
    /// The `RES_MIN`/`RES_MAX` (256–2048) resolution range and the multiple-of-`RES_MULTIPLE`
    /// constraint are a **Generator-layer guarantee** — enforced by `model::validate_request` before
    /// this pipeline runs. This entry trusts the already-validated [`GenerateOptions`] dims (sc-6983).
    pub fn generate_with_progress(
        &self,
        prompt: &str,
        opts: &GenerateOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let preflight = preflight_text(&self.tok, prompt, opts.text_guidance_scale != 1.0)?;
        let cond = self.enc.encode_base_preflight(&preflight)?;
        self.heavy
            .render_base_t2i(&cond, opts, sigmas, decoder, cancel, on_progress)
    }

    /// **img2img latent-init on the Base (true-CFG) path** (epic 8588 A4.3, sc-10191). Seed the
    /// flow-match denoise from a VAE-encoded `init` reference instead of pure noise. See
    /// `BooguHeavy::render_base_img2img` for the noise-blend detail; `sigmas` is the model layer's
    /// schedule already truncated for the PiD `from_ldm` early-stop (`[..keep]`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_base_img2img_with_progress(
        &self,
        prompt: &str,
        init: &Image,
        start_step: usize,
        opts: &GenerateOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let preflight = preflight_text(&self.tok, prompt, opts.text_guidance_scale != 1.0)?;
        let cond = self.enc.encode_base_preflight(&preflight)?;
        let clean = self
            .heavy
            .encode_init_clean(init, opts.width, opts.height)?;
        self.heavy.render_base_img2img(
            &cond,
            &clean,
            start_step,
            opts,
            sigmas,
            decoder,
            cancel,
            on_progress,
        )
    }

    /// Generate one RGB image via the **Turbo** DMD student few-step sampler (Boogu-Image-0.1-Turbo).
    /// Pure T2I, **no CFG**. Convenience wrapper over [`Self::generate_turbo_with_progress`].
    pub fn generate_turbo(&self, prompt: &str, opts: &TurboOptions) -> Result<Image> {
        self.generate_turbo_with_progress(prompt, opts, None, &CancelFlag::new(), &mut |_| {})
    }

    /// [`Self::generate_turbo`] with [`Progress`] streaming and per-step cooperative cancellation
    /// ([`Error::Canceled`]).
    pub fn generate_turbo_with_progress(
        &self,
        prompt: &str,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let preflight = preflight_text(&self.tok, prompt, opts.guidance != 0.0)?;
        let c = self.enc.encode_turbo_preflight(&preflight)?;
        self.heavy
            .render_turbo_t2i(&c, opts, decoder, cancel, on_progress)
    }

    /// **img2img latent-init on the Turbo (DMD few-step, CFG-free) path** (epic 8588 A4.3, sc-10191).
    /// The distilled analog of [`Self::generate_base_img2img_with_progress`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turbo_img2img_with_progress(
        &self,
        prompt: &str,
        init: &Image,
        start_step: usize,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let preflight = preflight_text(&self.tok, prompt, opts.guidance != 0.0)?;
        let c = self.enc.encode_turbo_preflight(&preflight)?;
        let clean = self
            .heavy
            .encode_init_clean(init, opts.width, opts.height)?;
        self.heavy
            .render_turbo_img2img(&c, &clean, start_step, opts, decoder, cancel, on_progress)
    }

    /// Generate one RGB image via the **Edit** path (single-reference convenience over
    /// [`Self::generate_edit_multi`]).
    pub fn generate_edit(
        &self,
        reference: &Image,
        instruction: &str,
        opts: &EditOptions,
    ) -> Result<Image> {
        self.generate_edit_multi(std::slice::from_ref(reference), instruction, opts)
    }

    /// Multi-reference Edit (`N ∈ [1, 5]`): VAE-encode each reference and pack them all into the DiT
    /// image sequence. `N = 1` is [`Self::generate_edit`].
    pub fn generate_edit_multi(
        &self,
        references: &[Image],
        instruction: &str,
        opts: &EditOptions,
    ) -> Result<Image> {
        with_resident_edit_preflight(&self.tok, references, instruction, opts, |preflight| {
            let sigmas = base_flow_schedule(opts.steps, opts.scheduler.as_deref());
            self.generate_edit_multi_admitted(
                references,
                opts,
                preflight,
                &sigmas,
                None,
                &CancelFlag::new(),
                &mut |_| {},
            )
        })
    }

    /// Multi-reference Edit with [`Progress`] + cancellation. VAE-encodes each of the `N ∈ [1, 5]`
    /// references into its own clean latent, optionally runs each through the Qwen3-VL vision tower
    /// (faithful semantic path), and flow-match denoises (true-CFG) with all references packed into the
    /// DiT image sequence. `N = 1` matches [`Self::generate_edit`]. The `sigmas` schedule is the model
    /// layer's, already truncated for the PiD `from_ldm` early-stop.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_edit_multi_with_progress(
        &self,
        references: &[Image],
        instruction: &str,
        opts: &EditOptions,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        with_resident_edit_preflight(&self.tok, references, instruction, opts, |preflight| {
            self.generate_edit_multi_admitted(
                references,
                opts,
                preflight,
                sigmas,
                decoder,
                cancel,
                on_progress,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_edit_multi_admitted(
        &self,
        references: &[Image],
        opts: &EditOptions,
        preflight: &EditPreflight,
        sigmas: &[f32],
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let cond = self
            .enc
            .encode_edit_preflight(references, opts, Some(preflight))?;
        let ref_latents = self.heavy.encode_ref_latents(references)?;
        self.heavy.render_edit(
            &cond,
            &ref_latents,
            opts,
            sigmas,
            decoder,
            cancel,
            on_progress,
        )
    }

    /// Quantize the two large weight stacks — the DiT (~20.6 GB bf16) and the Qwen3-VL TE (~17.5 GB
    /// bf16) — to Q4/Q8 in place (E8 / memory). The FLUX.1 VAE (0.34 GB, decode-precision-sensitive)
    /// and the lazily-loaded f32 vision tower (E7b-1 parity finding) stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.heavy.quantize(bits)?;
        self.enc.quantize(bits)?;
        Ok(())
    }
}

/// Seeded initial/renoise latent noise `[1, 16, H/8, W/8]` (f32). `step` derives a distinct RNG key
/// per renoise so successive renoise draws differ (mirroring the reference's advancing generator).
pub(crate) fn init_noise(height: u32, width: u32, seed: u64, step: u64) -> Result<Array> {
    let (hl, wl) = ((height / 8) as i32, (width / 8) as i32);
    let key = random::key(seed.wrapping_add(step))?;
    Ok(random::normal::<f32>(
        &[1, 16, hl, wl],
        None,
        None,
        Some(&key),
    )?)
}

/// Convert an RGB8 [`Image`] (NHWC, `[0, 255]`) into the VAE encoder's expected `[1, 3, H, W]` f32
/// tensor in `[-1, 1]` — the inverse of [`decoded_to_image`]'s `x·0.5 + 0.5` denormalize.
fn image_to_pixels(img: &Image) -> Result<Array> {
    let (h, w) = (img.height as i32, img.width as i32);
    // Reject a buffer that violates the `w·h·3` Image invariant before `Array::from_slice` panics on
    // the shape mismatch — mirrors ideogram's `image_to_pixels` guard (pipeline.rs ~109) (F-020/L-A).
    let expected = mlx_gen::gen_core::imageops::checked_image_buffer_len(
        img.width as usize,
        img.height as usize,
        3,
    )
    .unwrap_or(usize::MAX);
    if img.pixels.len() != expected {
        return Err(Error::Msg(format!(
            "boogu: reference pixel buffer {} bytes != {}x{}x3 ({expected})",
            img.pixels.len(),
            img.width,
            img.height
        )));
    }
    let f: Vec<f32> = img
        .pixels
        .iter()
        .map(|&p| (p as f32 / 255.0) * 2.0 - 1.0)
        .collect();
    let nhwc = Array::from_slice(&f, &[1, h, w, 3]);
    Ok(nhwc.transpose_axes(&[0, 3, 1, 2])?)
}

/// The single img2img reference for the Base/Turbo t2i path. The shared resolver owns counting and
/// per-reference/request precedence; Boogu alone applies its positive default strength.
pub(crate) fn resolve_reference<'a>(
    req: &'a GenerationRequest,
    id: &str,
) -> Result<Option<(&'a Image, f32)>> {
    Ok(resolve_single_reference(req, id)?
        .map(|(image, strength)| (image, resolve_strength(strength, None))))
}

#[cfg(test)]
fn dmd_sigmas(conditioning_sigma: f32, steps: usize) -> Vec<f32> {
    mlx_gen::gen_core::sampling::boogu_dmd_sigmas(conditioning_sigma, steps)
}

fn turbo_native_sigmas(conditioning_sigma: f32, steps: usize) -> Vec<f32> {
    mlx_gen::gen_core::sampling::boogu_turbo_sigmas(conditioning_sigma, steps)
}

/// Whether a Turbo request selects the curated unified-sampler framework (epic 7114): true when a
/// sampler **or** a scheduler name is set. `false` — the default — is the native DMD student loop
/// (predict → flow-renoise), the byte-exact baseline. Shared by the Turbo t2i **and** img2img paths so
/// neither silently falls through to `run_flow_sampler`, whose `None → Euler` mapping is the
/// deterministic solver `descriptor_turbo` deliberately excludes as out-of-regime for the few-step DMD
/// student (sc-7491). This shared predicate is the F-093 / sc-11122 guard: the img2img path used to
/// route the default request straight through Euler.
pub(crate) fn turbo_uses_curated(sampler: Option<&str>, scheduler: Option<&str>) -> bool {
    sampler.is_some() || scheduler.is_some()
}

/// The curated sampler to feed [`run_flow_sampler`] once a request has already routed into the curated
/// branch ([`turbo_uses_curated`]). A scheduler-only request (sampler unset) would otherwise pass `None`
/// to `run_flow_sampler`, whose `None → Euler` mapping is the deterministic solver `descriptor_turbo`
/// deliberately excludes as out-of-regime for the few-step DMD student (sc-7491). Default it instead to
/// `lcm` — the surveyed closest match (the curated few-step default per [`TURBO_SAMPLERS`]) — so the
/// curated branch never falls through to Euler on Turbo. This is the F-093 / sc-11122 fix.
pub(crate) fn turbo_curated_sampler(sampler: Option<&str>) -> &str {
    sampler.unwrap_or(TURBO_CURATED_DEFAULT_SAMPLER)
}

/// The curated few-step default sampler for the Turbo DMD student: `lcm` (sc-7491's surveyed closest
/// match to the re-noised distillation regime). Used when a Turbo request selects a scheduler without a
/// sampler so the curated branch resolves to `lcm` rather than the excluded Euler.
pub(crate) const TURBO_CURATED_DEFAULT_SAMPLER: &str = "lcm";

/// The Base/Edit static-shift `mu` — `lin_mu(SEQ_LEN) = 1.15` for the saturated `seq_len = 4096` (the
/// snapshot's `time_shift_version="v1"` static config). Fed to the epic 7114 scheduler axis so a curated
/// `normal` / `sgm_uniform` / … schedule re-shapes σ over the SAME shift the native schedule uses.
fn base_shift_mu() -> f32 {
    lin_mu(SEQ_LEN) as f32
}

/// The resolved Base/Edit flow-match σ schedule (native static-shift + optional curated re-shape),
/// exposed so the model-layer PiD `from_ldm` early-stop (sc-8048) can mint the decoder at the achieved
/// capture σ and truncate the denoise — the schedule must be known where the decoder is resolved. This
/// is the exact `sigmas` the Base/Edit `run_flow_sampler` runs over (noise-fraction, `vp_frame=false`,
/// so the schedule σ *is* the degrade σ).
pub(crate) fn base_request_schedule(
    req: &mlx_gen::GenerationRequest,
    steps: usize,
) -> Result<Vec<f32>> {
    let native = base_flow_schedule(steps, None);
    mlx_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        MAX_SHIFT as f32,
        steps,
        &native,
    )
    .map_err(Into::into)
}

pub fn base_flow_schedule(steps: usize, scheduler: Option<&str>) -> Vec<f32> {
    let native = base_native_sigmas(steps);
    resolve_flow_schedule(scheduler, base_shift_mu(), steps, &native)
}

fn base_native_sigmas(steps: usize) -> Vec<f32> {
    mlx_gen::gen_core::sampling::boogu_base_sigmas(steps)
}

#[cfg(test)]
#[allow(dead_code)]
fn build_timesteps_v1(steps: usize) -> Vec<f64> {
    let mu = lin_mu(SEQ_LEN);
    let mut ts: Vec<f64> = (0..steps)
        .map(|i| time_shift_v1(i as f64 / steps as f64, mu))
        .collect();
    ts.push(1.0);
    ts
}

fn lin_mu(seq_len: f64) -> f64 {
    let _ = (BASE_SHIFT, MAX_SHIFT);
    mlx_gen::gen_core::sampling::boogu_lin_mu(seq_len)
}

#[cfg(test)]
#[allow(dead_code)]
fn time_shift_v1(t: f64, mu: f64) -> f64 {
    mlx_gen::gen_core::sampling::time_shift_v1(t, mu)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F-093 / sc-11122: the default Turbo request (no sampler, no scheduler) must select the native
    /// DMD student loop on BOTH the t2i and img2img paths — never fall through to `run_flow_sampler`,
    /// whose `None → Euler` mapping is the deterministic solver `descriptor_turbo` deliberately
    /// excludes as out-of-regime for the few-step DMD student (sc-7491). A curated sampler OR scheduler
    /// still routes to the unified framework.
    #[test]
    fn turbo_default_request_selects_native_dmd_not_curated_euler() {
        let default = TurboOptions::default();
        assert!(
            default.sampler.is_none() && default.scheduler.is_none(),
            "the Turbo default must be sampler/scheduler-unset"
        );
        // The default (img2img OR t2i) takes the native DMD branch, not the curated Euler runner.
        assert!(!turbo_uses_curated(
            default.sampler.as_deref(),
            default.scheduler.as_deref()
        ));
        // A curated sampler routes to the unified framework.
        assert!(turbo_uses_curated(Some("lcm"), None));
        // A curated scheduler alone (the ComfyUI lcm/sgm_uniform combo half) also routes to it.
        assert!(turbo_uses_curated(None, Some("sgm_uniform")));
        assert!(turbo_uses_curated(
            Some("euler_ancestral"),
            Some("sgm_uniform")
        ));
    }

    /// F-093 / sc-11122 (the adversarial-review follow-up): once a request has routed into the curated
    /// branch, the sampler fed to `run_flow_sampler` must never be `None` — `None → Euler` is the
    /// deterministic solver `descriptor_turbo` deliberately excludes (sc-7491). A **scheduler-only**
    /// Turbo request (sampler unset, scheduler set) is exactly the case that used to fall through to
    /// Euler on both t2i and img2img; it must now default to `lcm`, the surveyed curated few-step
    /// default. This test is the guard against re-introducing the Euler fall-through.
    #[test]
    fn turbo_scheduler_only_request_defaults_to_lcm_not_euler() {
        // The curated default is `lcm` and is an advertised Turbo sampler (not the excluded Euler).
        assert_eq!(TURBO_CURATED_DEFAULT_SAMPLER, "lcm");
        assert!(crate::model::descriptor_turbo()
            .capabilities
            .samplers
            .contains(&TURBO_CURATED_DEFAULT_SAMPLER));

        // Scheduler-only (sampler=None): both the t2i and img2img curated branches resolve the sampler
        // via `turbo_curated_sampler` — it must default to `lcm`, never `None` (→ Euler) and never
        // `euler`/`ddim`/... .
        for scheduler in ["sgm_uniform", "normal", "karras"] {
            assert!(
                turbo_uses_curated(None, Some(scheduler)),
                "a scheduler-only request still routes into the curated framework"
            );
            let resolved = turbo_curated_sampler(None);
            assert_eq!(
                resolved, "lcm",
                "scheduler-only ({scheduler}) must default the sampler to lcm, not fall through to Euler"
            );
            assert_ne!(
                resolved, "euler",
                "must never resolve to the excluded Euler solver"
            );
        }

        // An explicit sampler is preserved (the default only fills an unset sampler).
        assert_eq!(
            turbo_curated_sampler(Some("euler_ancestral")),
            "euler_ancestral"
        );
        assert_eq!(turbo_curated_sampler(Some("dpmpp_sde")), "dpmpp_sde");
    }

    /// The native DMD img2img loop seeds the blended reference at the SAME noise level the curated
    /// path uses, so moving the default request off the excluded Euler solver does not shift the
    /// img2img start point: native clean-fraction `c_k` → noise-fraction `1 − c_k`, which equals the
    /// curated `turbo_native_sigmas[k]` fed to `add_noise_by_interpolation`. F-093 / sc-11122.
    #[test]
    fn turbo_img2img_native_seed_matches_curated_blend() {
        let (cs, steps) = (DEFAULT_TURBO_SIGMA_TEST, 4usize);
        let clean = dmd_sigmas(cs, steps); // native clean-fraction, ascending, len == steps
        let curated = turbo_native_sigmas(cs, steps); // noise-fraction, len == steps + 1 (trailing 0)
        assert_eq!(clean.len(), steps);
        assert_eq!(curated.len(), steps + 1);
        for k in 0..steps {
            assert!(
                (1.0 - clean[k] - curated[k]).abs() < 1e-6,
                "native seed noise-fraction (1 − c_{k}) must equal curated turbo_native_sigmas[{k}]"
            );
        }
    }

    /// The DMD clean-fraction grid is `linspace(conditioning_sigma, 1.0, steps+1)[:-1]` — `steps`
    /// ascending values starting at `conditioning_sigma`, strictly increasing toward (but excluding)
    /// `1.0`. Guards the native img2img loop's `start`-clamp assumption (`sigmas.len() == steps`).
    #[test]
    fn dmd_sigmas_are_ascending_clean_fractions() {
        let steps = 6usize;
        let s = dmd_sigmas(DEFAULT_TURBO_SIGMA_TEST, steps);
        assert_eq!(s.len(), steps);
        assert!((s[0] - DEFAULT_TURBO_SIGMA_TEST).abs() < 1e-6);
        for w in s.windows(2) {
            assert!(w[1] > w[0], "clean-fraction sigmas must ascend");
        }
        assert!(*s.last().unwrap() < 1.0, "the trailing 1.0 is excluded");
    }

    const DEFAULT_TURBO_SIGMA_TEST: f32 = 0.001;

    #[test]
    fn boogu_turbo_dmd_driver_passes_tier0_conformance() {
        use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let sigmas = mlx_gen::gen_core::sampling::boogu_dmd_shifted_sigmas(
            DEFAULT_TURBO_SIGMA_TEST,
            4,
            None,
        )
        .unwrap();
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 42,
            base_geometry: (512, 512),
            alt_geometry: (1024, 1024),
            make_driver: move || {
                Box::new(BooguTurboDmdDriver::new(
                    sigmas.clone(),
                    0,
                    |lat, sigma, step| {
                        let scale = Array::from_f32(0.15 + 0.05 * sigma + 0.02 * step as f32);
                        Ok(multiply(lat, &scale)?)
                    },
                ))
            },
            make_initial: || Array::from_slice(&[0.25f32, -0.5, 0.75, -0.125], &[1, 1, 2, 2]),
            latents_equal: |a, b| {
                a.eval().unwrap();
                b.eval().unwrap();
                a.as_slice::<f32>()
                    .iter()
                    .zip(b.as_slice::<f32>().iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            },
        })
        .expect("BooguTurboDmdDriver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_carry_refusal_or_support);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_boundary_estimate_readonly_or_refusal);
        assert!(report.verified_renoise_and_resample_guards);
        assert!(report.verified_cancellation);
        assert_eq!(report.unsplit_evaluations, 4);
        assert_eq!(report.unsplit_draws, 3);
    }
}
