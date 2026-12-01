//! The `RefModExtractor` provider contract and the backend-neutral extraction pipeline.
//!
//! An extractor is a **VAE-only** provider: it loads the H3 video VAE's encode half (no DiT, no
//! text encoder) and encodes each source's prepared pixels to its normalized latent. Everything
//! else is shared here, so the two backends cannot disagree about anything but the VAE arithmetic:
//!
//! * [`RefModExtractRequest::plan`] / [`super::plan_extraction`] — every geometric decision;
//! * [`run_extraction`] — the per-source loop (cancellation, progress), driving an engine's
//!   `encode_source` callback in plan order, with per-clip cancellation and progress
//!   ([`RefModClipProgress`]);
//! * [`RefModAssembler`] — per source: check the encoder's latent against the plan, apply the
//!   subject mask, then store the encode (`encode`) or pool and refine it (`training`), each
//!   rounded through F16 as upstream stores it; then stack, repeat, fit the token budget and write
//!   upstream's metadata plus the extraction record.

use super::artifact::{
    RefModArtifact, RefModExtractionRecord, RefModKind, RefModMeta, RefModProvenance,
};
use super::math::{
    fit_token_budget_indices_repeated, mask_latent, mask_to_latent_grid, pool_latent,
    refine_latent_observed, token_count,
};
use super::media::{
    RefModMask, RefModMaskInput, RefModMaskLayout, RefModSource, REFMOD_MAX_SOURCES,
};
use super::plan::{
    plan_extraction, RefModEncoderGeometry, RefModPlan, RefModPlanInput, RefModPlannedSource,
};
use super::recipe::auto_tags;
use super::{
    RefModError, RefModLatentTensor, RefModMode, RefModRecipe, RefModSourceDtype,
    REFMOD_LATENT_CHANNELS,
};
use crate::media::Image;
use crate::runtime::{CancelFlag, Progress};
use crate::Result;

/// One extraction job: ordered sources, an optional subject mask, the recipe.
#[derive(Clone, Debug)]
pub struct RefModExtractRequest {
    /// Sources, in the order their latent frames are stacked.
    pub sources: Vec<RefModSource>,
    /// Subject mask(s); `None` extracts unmasked.
    pub mask: Option<RefModMaskInput>,
    /// How to build the RefMod.
    pub recipe: RefModRecipe,
    /// Cooperative cancellation, checked before the VAE loads, before every encoder clip, between
    /// sources and between refinement steps.
    pub cancel: CancelFlag,
}

impl RefModExtractRequest {
    /// Ordered stills, unmasked.
    pub fn from_images(images: Vec<Image>, recipe: RefModRecipe) -> Self {
        Self {
            sources: images
                .into_iter()
                .enumerate()
                .map(|(i, img)| RefModSource::image(format!("image {i}"), img))
                .collect(),
            mask: None,
            recipe,
            cancel: CancelFlag::default(),
        }
    }

    /// The mask layout.
    pub fn mask_layout(&self) -> RefModMaskLayout {
        self.mask
            .as_ref()
            .map_or(RefModMaskLayout::None, RefModMaskInput::layout)
    }

    /// Check the decoded media and masks, then plan against `encoder`.
    pub fn plan(
        &self,
        encoder: RefModEncoderGeometry,
    ) -> std::result::Result<RefModPlan, RefModError> {
        self.recipe.validate()?;
        if self.sources.is_empty() {
            return Err(RefModError::Recipe(
                "a RefMod needs at least one source image or video".into(),
            ));
        }
        if self.sources.len() > REFMOD_MAX_SOURCES {
            return Err(RefModError::Recipe(format!(
                "{} sources exceeds the {REFMOD_MAX_SOURCES}-source bound",
                self.sources.len()
            )));
        }
        for (i, s) in self.sources.iter().enumerate() {
            s.validate(i)?;
        }
        match &self.mask {
            None => {}
            Some(RefModMaskInput::Broadcast(m)) => m.validate("the mask")?,
            Some(RefModMaskInput::PerSource(ms)) => {
                for (i, m) in ms.iter().enumerate() {
                    m.validate(&format!("mask {i}"))?;
                }
            }
        }
        let inputs: Vec<RefModPlanInput> = self
            .sources
            .iter()
            .map(|s| RefModPlanInput::Media(s.info()))
            .collect();
        plan_extraction(&inputs, self.mask_layout(), &self.recipe, encoder)
    }

    /// The checks every extractor runs before reading a weight: the media, the masks and a plan
    /// against the shipped H3 encoder geometry.
    pub fn validate(&self) -> std::result::Result<(), RefModError> {
        self.plan(RefModEncoderGeometry::MINIMAX_H3).map(drop)
    }
}

/// A RefMod extractor's identity and advertised surface, constructible without loading weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefModExtractorDescriptor {
    /// Stable id (e.g. `"minimax_h3_refmod"`).
    pub id: &'static str,
    /// Model family whose latents it produces (`"minimax_h3"`).
    pub family: &'static str,
    /// Tensor backend (`"mlx"` | `"candle"`).
    pub backend: &'static str,
    /// Extraction modes this build implements.
    pub modes: &'static [RefModMode],
    /// Latent channels produced.
    pub latent_channels: usize,
    /// Most sources per extraction.
    pub max_sources: usize,
    /// Whether this extractor only runs on macOS.
    pub mac_only: bool,
}

/// A VAE-only RefMod extraction provider.
///
/// No `Send`/`Sync` bound, matching [`crate::image_embed::ImageEmbedder`]: an MLX implementation
/// holds non-`Send` arrays.
///
/// # Encoder residency (SW-6061)
///
/// A loaded extractor loads its encoder on the first [`Self::extract`] (emitting
/// `Progress::Loading(Renderer)` then) and keeps it resident for every later call, so a caller
/// running several compatible extractions holds one extractor and pays one load. A failed load
/// leaves nothing resident and the next call loads again; a cancelled extraction or one ending in
/// a request-local failure ([`crate::ErrorClass::RequestLocal`]) keeps the encoder resident for the
/// next call, while a poisoned failure (`ProviderPoisoned` / `ProcessPoisoned`) or a panic evicts
/// it and the next call reloads. Dropping the extractor releases the encoder and its device
/// memory. A progress callback must not call [`Self::extract`] on the same extractor (a nested
/// call deadlocks). Implementations hold the encoder in a [`super::ResidentEncoder`].
pub trait RefModExtractor {
    /// Checkpoint execution and measured resident bytes for the primary source, when available.
    fn checkpoint_weight_facts(&self) -> Option<crate::CheckpointWeightFacts> {
        None
    }

    /// Measured checkpoints, including separately loaded components.
    fn checkpoint_weight_facts_by_source(&self) -> Vec<crate::CheckpointWeightFacts> {
        self.checkpoint_weight_facts().into_iter().collect()
    }

    /// Stable identity and advertised surface.
    fn descriptor(&self) -> &RefModExtractorDescriptor;

    /// Refuse a request this extractor cannot serve, before any encode.
    fn validate(&self, req: &RefModExtractRequest) -> Result<()> {
        req.validate().map_err(Into::into)
    }

    /// Extract a validated RefMod artifact from `req.sources`. Emits `Progress::Loading(Renderer)`
    /// while the VAE loads (only on a call that loads it; see the trait docs),
    /// `Progress::Step { current, total }` over the plan's work units — one per encoder clip plus,
    /// in `training` mode, one per refinement step, at most about [`REFMOD_PROGRESS_MAX_STEPS`]
    /// events between source boundaries, `current` ending at `total` (see [`RefModClipProgress`])
    /// — and `Progress::PostProcessing` while the stack is assembled; returns
    /// [`crate::Error::Canceled`] once `req.cancel` is set, checked before every clip and every
    /// refinement step.
    fn extract(
        &self,
        req: &RefModExtractRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<RefModArtifact>;
}

/// A latent as an encoder or a pipeline stage hands it over: `[C, T, H, W]` row-major `f32`, not
/// yet subject to the per-artifact token bound (a long video's full encode exceeds it before it is
/// pooled or fitted).
#[derive(Clone, Debug, PartialEq)]
pub struct RefModRawLatent {
    /// `[C, T, H, W]`.
    pub shape: [usize; 4],
    /// Values.
    pub data: Vec<f32>,
}

impl RefModRawLatent {
    /// Wrap, checking the payload length.
    pub fn new(shape: [usize; 4], data: Vec<f32>) -> std::result::Result<Self, RefModError> {
        let expected = shape.iter().product::<usize>();
        if data.len() != expected {
            return Err(RefModError::PayloadSize {
                bytes: data.len() * 4,
                expected: expected * 4,
            });
        }
        Ok(Self { shape, data })
    }

    /// Concatenate latents along `T` (every part shares `C x H x W`) — how a clip-by-clip encode
    /// is reassembled.
    pub fn concat_frames(parts: &[Self]) -> std::result::Result<Self, RefModError> {
        let (shape, data) =
            super::stack_frames_raw(parts.iter().map(|p| (p.shape, p.data.as_slice())))?;
        Ok(Self { shape, data })
    }

    /// Drop the last `frames` latent frames (the VAE's encoded-tail `token_drop`); refuses to
    /// drop every frame.
    pub fn drop_tail_frames(self, frames: usize) -> std::result::Result<Self, RefModError> {
        if frames == 0 {
            return Ok(self);
        }
        let [c, t, h, w] = self.shape;
        if t <= frames {
            return Err(RefModError::BadAxis {
                axis: "encoded latent frames (not more than the tail drop)",
                value: t,
            });
        }
        let keep: Vec<usize> = (0..t - frames).collect();
        let data = super::select_frames_raw(&self.data, self.shape, &keep)?;
        Ok(Self {
            shape: [c, t - frames, h, w],
            data,
        })
    }

    fn rounded_f16(mut self) -> Self {
        self.data
            .iter_mut()
            .for_each(|v| *v = crate::numeric::round_f16(*v));
        self
    }
}

impl From<RefModLatentTensor> for RefModRawLatent {
    fn from(l: RefModLatentTensor) -> Self {
        Self {
            shape: l.shape(),
            data: l.data().to_vec(),
        }
    }
}

/// Runs the per-source half of upstream's extract node (`nodes:1436-1452`) against a plan and
/// assembles the artifact (`nodes:1473-1511`).
pub struct RefModAssembler<'a> {
    plan: &'a RefModPlan,
    backend: &'static str,
    stored: Vec<RefModRawLatent>,
}

impl<'a> RefModAssembler<'a> {
    /// An assembler for `plan`; `backend` is recorded in the provenance.
    pub fn new(plan: &'a RefModPlan, backend: &'static str) -> Self {
        Self {
            plan,
            backend,
            stored: Vec::with_capacity(plan.sources.len()),
        }
    }

    /// Take the next source's **normalized** encoder latent (`[24, T, H, W]` exactly as planned):
    /// apply its mask, then keep the F16 encode (`encode`) or pool it to the planned grid and refine
    /// it against the full encode (`training`). `mask` is this source's mask when the plan is
    /// masked.
    pub fn push_source(
        &mut self,
        latent: RefModRawLatent,
        mask: Option<&RefModMask>,
        cancel: &CancelFlag,
    ) -> Result<()> {
        self.push_source_observed(latent, mask, cancel, &mut || {})
    }

    /// [`Self::push_source`], calling `on_refine_step` after every refinement step (SW-6062).
    pub fn push_source_observed(
        &mut self,
        latent: RefModRawLatent,
        mask: Option<&RefModMask>,
        cancel: &CancelFlag,
        on_refine_step: &mut dyn FnMut(),
    ) -> Result<()> {
        let i = self.stored.len();
        let Some(ps) = self.plan.sources.get(i) else {
            return Err(crate::Error::Msg(format!(
                "refmod: source {i} pushed but the plan has {} sources",
                self.plan.sources.len()
            )));
        };
        let [t, h, w] = ps.encoded_latent;
        let want = [REFMOD_LATENT_CHANNELS, t, h, w];
        if latent.shape != want || latent.data.len() != want.iter().product::<usize>() {
            return Err(crate::Error::Msg(format!(
                "refmod: the encoder produced a {:?} latent for source {i} ({:?}) but the plan \
                 predicted {want:?} — the VAE does not match the encoder geometry it was planned with",
                latent.shape, ps.label
            )));
        }
        if let Some(j) = latent.data.iter().position(|v| !v.is_finite()) {
            return Err(crate::Error::Msg(format!(
                "refmod: the encoder produced a non-finite value ({}) at {j} for source {i} ({:?})",
                latent.data[j], ps.label
            )));
        }
        let recipe = &self.plan.recipe;
        let full = if ps.masked {
            let m = mask.ok_or_else(|| {
                crate::Error::Msg(format!(
                    "refmod: the plan masks source {i} ({:?}) but no mask was supplied",
                    ps.label
                ))
            })?;
            m.validate(&format!("mask for source {i}"))?;
            let grid = mask_to_latent_grid(
                &m.values,
                (m.height as usize, m.width as usize),
                (ps.pixel_height as usize, ps.pixel_width as usize),
                (h, w),
            );
            RefModRawLatent {
                shape: want,
                data: mask_latent(
                    &latent.data,
                    want,
                    &grid,
                    recipe.background_retention as f32,
                ),
            }
        } else {
            latent
        };
        let stored = match recipe.mode {
            RefModMode::Encode => full.rounded_f16(),
            RefModMode::Training => {
                let [pt, gh, gw] = ps.stored_latent;
                let small_shape = [REFMOD_LATENT_CHANNELS, pt, gh, gw];
                let pooled = RefModRawLatent {
                    shape: small_shape,
                    data: pool_latent(&full.data, want, ps.stored_latent)?,
                }
                .rounded_f16();
                match recipe.effective_refine_steps() {
                    0 => pooled,
                    steps => RefModRawLatent {
                        shape: small_shape,
                        data: refine_latent_observed(
                            &pooled.data,
                            small_shape,
                            &full.data,
                            want,
                            steps,
                            recipe.refine_lr,
                            cancel,
                            on_refine_step,
                        )?,
                    }
                    .rounded_f16(),
                }
            }
        };
        self.stored.push(stored);
        Ok(())
    }

    /// Stack every pushed source, repeat, fit the budget and write the artifact. Emits
    /// `Progress::PostProcessing`.
    pub fn finish(self, on_progress: &mut dyn FnMut(Progress)) -> Result<RefModArtifact> {
        let plan = self.plan;
        if self.stored.len() != plan.sources.len() {
            return Err(crate::Error::Msg(format!(
                "refmod: {} of the plan's {} sources were encoded",
                self.stored.len(),
                plan.sources.len()
            )));
        }
        let artifact = finish_artifact(
            &plan.recipe,
            self.stored,
            FinishMeta {
                source: plan.source.clone(),
                source_shape: plan.source_shape.clone(),
                tags: plan.tags.clone(),
                pool_note: &|t| plan.pool_note(t),
                backend: Some(self.backend),
            },
            on_progress,
        )?;
        let shape = artifact.latent.shape();
        let agrees = if plan.exact {
            shape == plan.latent_shape
        } else {
            shape[0] == plan.latent_shape[0]
                && shape[2..] == plan.latent_shape[2..]
                && shape[1] <= plan.latent_shape[1]
        };
        if !agrees {
            return Err(crate::Error::Msg(format!(
                "refmod: assembled a {shape:?} latent but the plan predicted {:?}{}",
                plan.latent_shape,
                if plan.exact { "" } else { " (at most)" }
            )));
        }
        Ok(artifact)
    }
}

/// The metadata the stack tail needs beyond the recipe.
struct FinishMeta<'a> {
    source: String,
    source_shape: String,
    tags: Vec<String>,
    pool_note: &'a dyn Fn(usize) -> String,
    backend: Option<&'static str>,
}

/// Stack (`torch.cat(dim=2)`), repeat the whole stack `multiplier` times along time
/// (`[a, b, a, b, …]`), fit the token budget, then validate and describe the result. Every input is
/// already rounded through F16.
fn finish_artifact(
    recipe: &RefModRecipe,
    stored: Vec<RefModRawLatent>,
    meta: FinishMeta<'_>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<RefModArtifact> {
    on_progress(Progress::PostProcessing);
    let sources = stored.len();
    let (stacked_shape, stacked) =
        super::stack_frames_raw(stored.iter().map(|l| (l.shape, l.data.as_slice())))?;
    drop(stored);
    let [c, t, h, w] = stacked_shape;
    let m = recipe.multiplier.max(1) as usize;
    // The fit runs over the stack repeated `m` times (`[a, b, a, b, …]`) without materializing
    // it: kept index `k` is stored frame `k % t`, and only kept frames are copied.
    let kept = fit_token_budget_indices_repeated(
        &stacked,
        stacked_shape,
        m,
        recipe.token_budget(),
        recipe.dedup_threshold as f32,
    );
    let data = if m == 1 && kept.len() == t {
        stacked
    } else {
        let stored: Vec<usize> = kept.iter().map(|&k| k % t).collect();
        super::select_frames_raw(&stacked, stacked_shape, &stored)?
    };
    let rep_shape = [c, t * m, h, w];
    let latent = RefModLatentTensor::new([c, kept.len(), h, w], data, RefModSourceDtype::F16)?;
    let frames = latent.frames();
    let record = RefModExtractionRecord {
        latent_shape: latent.shape().to_vec(),
        tokens: latent.token_count(),
        sources,
        stacked_frames: rep_shape[1],
        kept_frames: kept,
    };
    let meta = RefModMeta {
        name: recipe.sanitized_name()?,
        kind: RefModKind::for_frames(frames),
        latent_h: h,
        latent_w: w,
        latent_t: frames,
        mode: recipe.mode.as_str().to_string(),
        source: meta.source,
        source_shape: meta.source_shape,
        pool: (meta.pool_note)(frames),
        optimize_steps: u64::from(recipe.effective_refine_steps()),
        tags: meta.tags,
        description: recipe.description.trim().to_string(),
        concept_type: recipe.concept_type.as_str().to_string(),
        format_version: Some(super::REFMOD_FORMAT_VERSION),
        provenance: Some(RefModProvenance {
            recipe: Some(serde_json::to_value(recipe).map_err(|e| {
                crate::Error::Msg(format!("refmod: the recipe does not serialize: {e}"))
            })?),
            backend: meta.backend.map(str::to_string),
            extraction: Some(record),
            ..Default::default()
        }),
        extra: Default::default(),
    };
    debug_assert_eq!(meta.token_count(), token_count(frames, h, w));
    Ok(RefModArtifact::new(latent, meta)?)
}

/// The most `Progress::Step` events one extraction emits between source boundaries: a long
/// refinement reports at most about this many steps, not one per Adam step.
pub const REFMOD_PROGRESS_MAX_STEPS: u32 = 256;

/// Cancellation and progress for an extraction (SW-6062), handed to an engine's `encode_source`
/// callback and driven by the shared pipeline.
///
/// **Step semantics.** `Progress::Step { current, total }` counts **work units over the whole
/// plan** ([`planned_work`]): one per **encoder clip** ([`RefModEncoderGeometry::clip_spans`]; a
/// still is one clip, a training-mode video of 4 800 frames is 283) plus, in `training` mode, one per
/// **refinement step** of every source. `current` only grows and ends at `total`. Every source
/// ends on a step; otherwise a step is emitted every `ceil(total / 256)` units
/// ([`REFMOD_PROGRESS_MAX_STEPS`]), so a short plan reports every unit and a long refinement does
/// not flood the caller.
///
/// The engine calls [`Self::begin_clip`] before each clip — it returns [`crate::Error::Canceled`]
/// once the request's cancel flag is set, so a long video stops within one clip — and
/// [`Self::clip_done`] after it. Refinement reports itself through the pipeline.
pub struct RefModClipProgress<'a> {
    cancel: &'a CancelFlag,
    on_progress: &'a mut dyn FnMut(Progress),
    done: u32,
    reported: u32,
    total: u32,
}

impl<'a> RefModClipProgress<'a> {
    /// Progress over `total` work units, cancelled by `cancel`.
    pub fn new(
        cancel: &'a CancelFlag,
        total: u32,
        on_progress: &'a mut dyn FnMut(Progress),
    ) -> Self {
        Self {
            cancel,
            on_progress,
            done: 0,
            reported: 0,
            total,
        }
    }

    /// Check cancellation before encoding the next clip.
    pub fn begin_clip(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(crate::Error::Canceled);
        }
        Ok(())
    }

    /// One clip finished.
    pub fn clip_done(&mut self) {
        self.advance();
    }

    /// Units finished so far (reported or not yet).
    pub fn done(&self) -> u32 {
        self.done
    }

    /// One unit finished: report it when the stride is reached or it is the last unit.
    fn advance(&mut self) {
        if self.done >= self.total {
            return;
        }
        self.done += 1;
        let stride = self.total.div_ceil(REFMOD_PROGRESS_MAX_STEPS).max(1);
        if self.done - self.reported >= stride || self.done == self.total {
            self.report();
        }
    }

    fn report(&mut self) {
        self.reported = self.done;
        (self.on_progress)(Progress::Step {
            current: self.done,
            total: self.total,
        });
    }

    /// A source boundary at `through` units: advance there if the engine reported fewer, and make
    /// sure the boundary is reported, so a source always ends on a step.
    fn complete_through(&mut self, through: u32) {
        let through = through.min(self.total);
        if self.done < through {
            self.done = through;
        }
        if self.reported < self.done {
            self.report();
        }
    }
}

/// The work units `plan` runs, per source in plan order: `(encoder clips, refinement steps)`.
pub fn planned_work(plan: &RefModPlan) -> Vec<(u32, u32)> {
    let refine = match plan.recipe.mode {
        RefModMode::Training => plan.recipe.effective_refine_steps(),
        RefModMode::Encode => 0,
    };
    plan.sources
        .iter()
        .map(|ps| {
            (
                plan.encoder.clip_spans(ps.frame_indices.len()).len() as u32,
                refine,
            )
        })
        .collect()
}

/// The encoder clips `plan` runs, per source in plan order.
pub fn planned_clips(plan: &RefModPlan) -> Vec<u32> {
    planned_work(plan).into_iter().map(|(c, _)| c).collect()
}

/// The shared extraction loop: plan `req` against `encoder`, then for each planned source in order
/// check cancellation, call `encode_source` (the engine prepares that source's pixels per the plan,
/// clip by clip through the [`RefModClipProgress`] it is handed, and returns its normalized VAE
/// latent), and hand the latent to the [`RefModAssembler`] (masking, pooling and refinement);
/// finally assemble.
///
/// `Progress::Step { current, total }` counts work units — encoder clips plus training-mode
/// refinement steps — over the whole plan (see [`RefModClipProgress`]); a stills-only `encode`
/// extraction still reports one step per source.
pub fn run_extraction(
    req: &RefModExtractRequest,
    encoder: RefModEncoderGeometry,
    backend: &'static str,
    encode_source: &mut dyn FnMut(
        &RefModPlannedSource,
        &RefModSource,
        &mut RefModClipProgress<'_>,
    ) -> Result<RefModRawLatent>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<RefModArtifact> {
    let plan = req.plan(encoder)?;
    let mut assembler = RefModAssembler::new(&plan, backend);
    let work = planned_work(&plan);
    let total = work
        .iter()
        .fold(0u32, |n, &(c, r)| n.saturating_add(c).saturating_add(r));
    let mut through = 0u32;
    {
        let mut progress = RefModClipProgress::new(&req.cancel, total, on_progress);
        for (i, ps) in plan.sources.iter().enumerate() {
            if req.cancel.is_cancelled() {
                return Err(crate::Error::Canceled);
            }
            let latent = encode_source(ps, &req.sources[ps.input_index], &mut progress)?;
            progress.complete_through(through.saturating_add(work[i].0));
            let mask = req.mask.as_ref().and_then(|m| m.mask_for(i));
            assembler
                .push_source_observed(latent, mask, &req.cancel, &mut || progress.advance())?;
            through = through.saturating_add(work[i].0).saturating_add(work[i].1);
            progress.complete_through(through);
        }
    }
    if req.cancel.is_cancelled() {
        return Err(crate::Error::Canceled);
    }
    assembler.finish(on_progress)
}

/// Assemble an `encode`-mode artifact from already-encoded, **normalized** single-source latents
/// (stills, in order) without a pixel plan: round each through F16, stack, repeat, fit the budget
/// and write upstream's metadata — the same tail [`RefModAssembler::finish`] runs.
pub fn assemble_encode_artifact(
    recipe: &RefModRecipe,
    per_source: &[RefModLatentTensor],
    on_progress: &mut dyn FnMut(Progress),
) -> Result<RefModArtifact> {
    recipe.validate()?;
    if recipe.mode != RefModMode::Encode {
        return Err(RefModError::Recipe(
            "assembling pre-encoded latents is an \"encode\"-mode operation".into(),
        )
        .into());
    }
    let Some(first) = per_source.first() else {
        return Err(RefModError::Recipe("no encoded sources to assemble".into()).into());
    };
    let (h, w) = (first.height(), first.width());
    let stored: Vec<RefModRawLatent> = per_source
        .iter()
        .map(|l| RefModRawLatent::from(l.clone()).rounded_f16())
        .collect();
    let source_shape = per_source
        .iter()
        .map(|l| format!("{}x{}x{}", l.frames(), l.height(), l.width()))
        .collect::<Vec<_>>()
        .join(" +");
    let mut tags = auto_tags(per_source.len(), 0, recipe.multiplier, None);
    tags.extend(recipe.user_tags());
    let px = super::REFMOD_PIXELS_PER_LATENT as usize;
    finish_artifact(
        recipe,
        stored,
        FinishMeta {
            source: if per_source.len() > 1 {
                "stack"
            } else {
                "image"
            }
            .to_string(),
            source_shape,
            tags,
            pool_note: &|_| {
                format!(
                    "full-res {}x{}px (short-edge cap {}px)",
                    w * px,
                    h * px,
                    recipe.short_edge
                )
            },
            backend: None,
        },
        on_progress,
    )
}
