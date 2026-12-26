//! Krea 2 **Turbo** text-to-image pipeline (sc-7571) — the vertical that makes Krea 2 runnable:
//! tokenize → Qwen3-VL-4B condition-encode (the 12-layer select stack) → DiT (text_fusion aggregator +
//! single-stream denoise) → Qwen-Image VAE decode. Port of the reference `sampling.py::sample` Turbo
//! path.
//!
//! **CFG-free.** The TDM distillation baked the guided velocity into the weights, so there is no
//! unconditional branch (`guidance == 0` in the reference) — one DiT forward per step. Per-sample
//! `B = 1`: one prompt → no padding → `mask = None` (the DiT runs the full valid context).
//!
//! **Rectified-flow v-param Euler.** The DiT consumes the raw sigma as its timestep
//! ([`TimestepConvention::Sigma`]; it scales ×1000 internally) and predicts the flow velocity
//! directly, so the core [`run_flow_sampler`] Euler step `x + v·(σ_{i+1} − σ_i)` is exactly the
//! reference `img += (tprev − tcurr)·v`. The native exponential-mu schedule ([`turbo_sigmas`]) is the
//! byte-exact default; a per-generation curated sampler/scheduler (epic 7114) reshapes over the same
//! mu. The `clamp(-1,1)` + denormalize the reference applies after decode lives in `decoded_to_image`
//! (`clip(x·0.5 + 0.5, 0, 1)`, the algebraic equal).
//!
//! **Component residency (epic 10834 Phase 1, sc-11101).** The pipeline is split into a [`KreaText`]
//! phase (tokenizer + Qwen3-VL-4B condition encoder + vision tower) and a [`KreaHeavy`] phase
//! (single-stream DiT + Qwen-Image VAE). Each render body takes a *pre-encoded* DiT context Array, so
//! the `Sequential` residency in [`crate::model`] / [`crate::model_control`] can encode → drop the
//! text phase → load the heavy phase → render, bounding peak unified memory to `max(text, DiT+VAE)`
//! instead of the sum. [`KreaPipeline`] stays a thin composition (`text` + `heavy`) whose delegators
//! preserve the byte-exact monolithic behaviour for the trainer-adjacent tests + the `Resident` path.

use mlx_rs::ops::{add, multiply, subtract};
use mlx_rs::{random, Array, Dtype};

use mlx_gen::adapters::loader::PhaseAdapterSource;
use mlx_gen::array::scalar;
use mlx_gen::gen_core::phase::{
    prepare_phases, PhaseArguments, PhasePreparationCache, PrepareArguments, PreparedPhase,
};
use mlx_gen::gen_core::{MemoryGeometry, RenderRun};
use mlx_gen::image::{decoded_to_image, validate_multiple_of};
use mlx_gen::img2img::{add_noise_by_interpolation, init_time_step, preprocess_init_image};
use mlx_gen::media::Image;
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::tiling::TilingConfig;
use mlx_gen::{
    resolve_flow_schedule, run_flow_sampler, run_flow_sampler_with_phase_transition_spans,
    CancelFlag, Error, LatentDecoder, PreviewSink, Progress, Result, SamplerRun,
    TimestepConvention, WeightsSource,
};

use std::collections::{btree_map::Entry, BTreeMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use std::cell::{Cell, RefCell};

use crate::control::Krea2ControlBranch;
use crate::loader::{
    load_text_encoder_from_source, load_transformer_with_stream, load_vision_tower_from_source,
};
use crate::multiphase::{PhaseSlice, ResolvedPhase};
use crate::schedule::{dynamic_mu, krea_sigmas, turbo_sigmas, TURBO_MU};
use crate::text_encoder::{
    encode_grounded_from_vision, run_vision, GroundedVision, KreaTextEncoder, KreaTokenizer,
};
use crate::transformer::{EditPrep, JointPrep, Krea2Transformer};
use crate::vae::{load_vae, QwenVae};
use mlx_llm::models::Qwen3VLVisionModel as VisionTower;

/// One Krea denoise trajectory's preview state. The Qwen provider owns the fitted projection;
/// Krea owns schedule slicing and therefore the counter that numbers frames across this route.
pub(crate) struct KreaPreview<'a> {
    sink: &'a PreviewSink,
    counter: mlx_gen::preview::PreviewCounter,
    sigmas: &'a [f32],
}

impl<'a> KreaPreview<'a> {
    pub(crate) fn new(sink: &'a PreviewSink, sigmas: &'a [f32]) -> Self {
        Self {
            sink,
            counter: mlx_gen::preview::PreviewCounter::new(sigmas),
            sigmas,
        }
    }

    pub(crate) fn emit(&self, sigma: f32, latents: &Array) {
        mlx_gen_qwen_image::preview::emit_spatial_preview(
            self.sink,
            &self.counter,
            self.sigmas,
            sigma,
            latents,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_krea_sampler<F>(
    sampler: Option<&str>,
    sigmas: &[f32],
    latents: Array,
    seed: u64,
    phase_scope: Option<&RenderRun<'_, '_>>,
    cancel: &CancelFlag,
    preview: &KreaPreview<'_>,
    on_progress: &mut dyn FnMut(Progress),
    mut predict: F,
) -> Result<Array>
where
    F: FnMut(&Array, f32) -> Result<Array>,
{
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    if let Some(run) = phase_scope {
        let spans = run.plan().denoise_spans();
        return run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name: sampler,
                sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            &spans,
            Some(run),
            |x, sigma| preview.emit(sigma, x),
            predict,
            None,
        );
    }
    run_flow_sampler(
        SamplerRun {
            sampler_name: sampler,
            sigmas,
            seed,
            cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        latents,
        |x, timestep| {
            preview.emit(timestep, x);
            predict(x, timestep)
        },
    )
}

/// Turbo text-to-image knobs, resolved from the [`crate::model`] request. Dimensions are validated at
/// the Generator layer (multiple-of-16, in the resolution range) before the pipeline runs.
#[derive(Clone)]
pub struct TurboOptions {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub seed: u64,
    /// Curated sampler override (epic 7114). `None` = the native byte-exact rectified-flow Euler.
    pub sampler: Option<String>,
    /// Curated scheduler override. `None` = the native exponential-mu schedule.
    pub scheduler: Option<String>,
    /// MLX DiT blocks held at once. `None` keeps the resident straight-through path.
    pub transformer_window_size: Option<usize>,
    /// Request-scoped shared-ladder levers. The default preserves the historical unbounded paths.
    pub memory: mlx_gen::gen_core::GenerationMemory,
    /// Descriptor id of the provider driving this render. Names the provider in the decode-boundary
    /// calibration fault (sc-22738), where the model layer's descriptor is out of scope.
    pub provider_id: &'static str,
}

impl TurboOptions {
    pub(crate) fn attention_plan<'a>(
        &self,
        cancel: &'a CancelFlag,
    ) -> mlx_gen::attention::AttentionPlan<'a> {
        if self.memory.chunk_attention {
            mlx_gen::attention::AttentionPlan::budgeted(
                mlx_gen::attention::AttentionBudget::from_score_elements(
                    self.memory
                        .attention_chunk_size
                        .unwrap_or(mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET as u32)
                        as u64,
                    true,
                ),
            )
            .with_cancel(cancel)
        } else {
            mlx_gen::attention::AttentionPlan::UNBOUNDED
        }
    }

    pub(crate) fn decode_tiling(&self, pid_override: bool) -> Result<Option<TilingConfig>> {
        if pid_override {
            let pid_edges = mlx_gen_pid::DecodeRoutes::pid_edges();
            let pid_overlap = [mlx_gen_pid::DecodeRoutes::pid_overlap()];
            mlx_gen::request_scope::explicit_decode_tiling_with_law(
                self.provider_id,
                &mlx_gen::gen_core::PID_OVERRIDE_TILING_LAW,
                Some(self.memory),
                &pid_edges,
                &pid_overlap,
                |_, _| Ok(()),
            )
        } else {
            mlx_gen::request_scope::explicit_decode_tiling_with_law(
                self.provider_id,
                &mlx_gen::gen_core::QWEN_IMAGE_TILING_LAW,
                Some(self.memory),
                &crate::memory_strategy::DECODE_TILE_EDGES,
                &[crate::memory_strategy::DECODE_OVERLAP],
                |_, _| Ok(()),
            )
        }
    }
}

/// The **text-encode phase** of a Krea 2 pipeline (epic 10834 Phase 1, sc-11101): tokenizer +
/// Qwen3-VL-4B condition encoder + the Qwen3-VL vision tower (image-grounded edit encoding). This is
/// the component dropped first under `Sequential` residency — it produces the DiT text context
/// Array(s) and holds no DiT/VAE, so once the contexts are materialized (`eval`) it can be freed
/// before the heavy phase loads. The `Resident` path holds it warm for the whole job.
pub struct KreaText {
    tok: KreaTokenizer,
    te: KreaTextEncoder,
    /// The checkpoint-coupled visual tower remains on the builtin multimodal source when the
    /// language tower is substituted.
    vision_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
    /// Qwen3-VL vision tower for image-grounded (edit) encoding (epic 10871 P2). LAZY (F-072): `None`
    /// until the first `encode_grounded`/`run_vision`, so the Turbo/Raw t2i, img2img, and pose-control
    /// paths — which never ground on an image — pay neither its ~0.6 GB residency nor its load time,
    /// and a vision-less snapshot stays loadable for those paths. `RefCell` because grounding happens
    /// behind `&self` (the `Resident` borrow + the `Sequential` re-load), mirroring boogu's pattern.
    vision: RefCell<Option<VisionTower>>,
}

impl KreaText {
    /// Load the tokenizer + Qwen3-VL-4B condition encoder from a Krea 2 snapshot's `tokenizer/` +
    /// `text_encoder/` dirs. The vision tower is NOT loaded here (F-072) — it is loaded lazily on the
    /// first grounded (edit) encode via [`Self::ensure_vision`].
    pub fn from_snapshot(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        let selected = crate::model::runtime_encoder_contract().source_for_load(
            &mlx_gen::LoadSpec::new(WeightsSource::Dir(root.to_path_buf())),
            root,
        )?;
        Self::from_snapshot_with_text_encoder(root, &selected)
    }

    pub(crate) fn from_snapshot_with_text_encoder(
        root: &Path,
        text_encoder_source: &mlx_gen::gen_core::ValidatedEncoderSource,
    ) -> Result<Self> {
        let vision_encoder_source = resolve_vision_encoder_source(root)?;
        Ok(Self {
            tok: KreaTokenizer::from_validated_source(text_encoder_source)?,
            te: text_encoder_source
                .read_unchanged(|source| load_text_encoder_from_source(root, source))?,
            vision_encoder_source,
            vision: RefCell::new(None),
        })
    }

    /// Quantize the text-encoder Linears in place (group-wise affine Q4/Q8). The DiT is quantized on the
    /// heavy side ([`KreaHeavy::quantize`]); the VAE + vision tower stay dense (matching the converter's
    /// quant-target set — the monolithic `KreaPipeline::quantize` did `te` + `dit`, not the VAE/vision).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.te.quantize(bits)
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        self.te.materialize_weights()
    }

    /// Encode a plain text prompt → the DiT text context `[1, n_tok, 12, 2560]` (the 12 selected
    /// Qwen3-VL hidden layers, stacked + prefix-dropped). Used by the Turbo/Raw/control/img2img paths.
    /// Deterministic (no RNG), so encoding once and reusing across a `count` loop is byte-identical to a
    /// per-image re-encode.
    pub fn encode(&self, prompt: &str) -> Result<Array> {
        let (ids, attn) = self.tok.encode_prompt(prompt)?;
        self.te.forward(&ids, &attn)
    }

    /// Ensure the Qwen3-VL vision tower is loaded (lazy, cached — F-072). Loaded from the snapshot's
    /// `text_encoder/` (f32) only on the first image-grounded edit, so the T2I / img2img / control paths
    /// never pay for it. Idempotent.
    pub fn ensure_vision(&self) -> Result<()> {
        if self.vision.borrow().is_none() {
            let tower = read_validated_vision_source(
                &self.vision_encoder_source,
                load_vision_tower_from_source,
            )?;
            *self.vision.borrow_mut() = Some(tower);
        }
        Ok(())
    }

    /// Run the vision tower over every edit source ONCE (F-071/F-073), returning the shared
    /// [`GroundedVision`] the positive/negative grounded encodes both consume. Lazily loads the tower.
    pub fn run_vision(&self, sources: &[&Image]) -> Result<GroundedVision> {
        self.ensure_vision()?;
        let vision = self.vision.borrow();
        let tower = vision
            .as_ref()
            .expect("vision tower loaded by ensure_vision");
        run_vision(tower, sources)
    }

    /// Build a grounded edit context for one instruction from a pre-computed [`GroundedVision`]
    /// (F-073) — the vision-independent half, so a CFG edit runs the tower once and calls this for both
    /// the positive and negative instruction.
    pub fn encode_grounded_from_vision(
        &self,
        gv: &GroundedVision,
        instruction: &str,
    ) -> Result<Array> {
        encode_grounded_from_vision(gv, &self.tok, &self.te, instruction)
    }

    /// Image-grounded edit context (epic 10871 P2.3, F-071): the `sources` feed the Qwen3-VL vision
    /// tower alongside the instruction text, replacing the text-only encode for the Kontext edit path.
    /// Grounds on ALL sources (scene + person), not just the first. Convenience for a single grounded
    /// context; a CFG edit should prefer [`run_vision`](Self::run_vision) +
    /// [`encode_grounded_from_vision`](Self::encode_grounded_from_vision) to share the tower forward.
    pub fn encode_grounded(&self, sources: &[&Image], prompt: &str) -> Result<Array> {
        let gv = self.run_vision(sources)?;
        self.encode_grounded_from_vision(&gv, prompt)
    }
}

fn resolve_vision_encoder_source(root: &Path) -> Result<mlx_gen::gen_core::ValidatedEncoderSource> {
    crate::model::runtime_encoder_contract()
        .validate_source(&WeightsSource::Dir(root.join("text_encoder")))
        .map_err(Into::into)
}

/// Validate the edit-only vision config/header contract immediately before the lazy backend read.
fn read_validated_vision_source<T>(
    source: &mlx_gen::gen_core::ValidatedEncoderSource,
    read: impl FnOnce(&WeightsSource) -> Result<T>,
) -> Result<T> {
    source.validate_vision(
        &crate::model::runtime_vision_encoder_contract(),
        &crate::model::runtime_encoder_contract(),
    )?;
    source.read_unchanged(read)
}

/// The **heavy render phase** of a Krea 2 pipeline (epic 10834 Phase 1, sc-11101): the single-stream
/// DiT + the Qwen-Image VAE — everything but the text encoder. Each `render_*` body takes a pre-encoded
/// context Array (from [`KreaText`]), so both the `Resident` and `Sequential` residencies drive the
/// exact same render code. Owned by the `Resident` components or loaded per-generate by `Sequential`.
pub struct KreaHeavy {
    dit: Krea2Transformer,
    vae: QwenVae,
}

/// Count-invariant t2i render state (F-073): the step-invariant prep(s) — the positive prep and, on the
/// Raw CFG path, the unconditional one. Built once per request by [`KreaHeavy::prepare_t2i`], reused for
/// every seed in the count loop.
#[derive(Clone)]
pub struct T2iPlan {
    pub(crate) sigmas: Option<Vec<f32>>,
    pub(crate) guidance: f32,
    pub(crate) pag: Option<mlx_gen::gen_core::PagResolved>,
    pub(crate) nag: Option<mlx_gen::gen_core::NagConfig>,
    prep_pos: JointPrep,
    prep_neg: Option<JointPrep>,
}

/// One phase's job-local render state for a multi-phase Raw job (epic 13879, sc-13884): the phase's
/// adapted DiT (a shallow clone that shares the resident weight tensors), the step-invariant
/// [`T2iPlan`] built from it, and the phase arguments and schedule slice. Built once per request by
/// [`KreaHeavy::prepare_multiphase`] and reused across the seed/count loop; [`KreaHeavy::render_multiphase`]
/// drives the phases in order, threading the latent across the shared-boundary sigmas.
pub struct MultiPhasePlan {
    bank: Arc<Mutex<Krea2Transformer>>,
    prepared: PreparedPhase<T2iPlan>,
    pub(crate) pag: Option<mlx_gen::gen_core::PagResolved>,
    slice: PhaseSlice,
}

/// Owner-local immutable residual bank and conditioning for one compiled request.
pub(crate) struct MultiPhaseRun {
    dit: Krea2Transformer,
    phases: Vec<PreparedPhase<T2iPlan>>,
}

// Preserve the public plan's ability to move to a new owner by value.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<MultiPhasePlan>();
};

#[cfg(test)]
fn phase_arguments_for_test(guidance: f32) -> PhaseArguments {
    ResolvedPhase {
        guidance,
        slice: PhaseSlice { start: 0, end: 1 },
        adapters: Vec::new(),
    }
    .arguments(&[])
}

/// Count-invariant img2img render state (F-073): the seed-independent clean reference latent (VAE-encoded
/// once) plus the step-invariant prep(s). Built once by [`KreaHeavy::prepare_img2img`].
pub struct Img2ImgPlan {
    pub(crate) denoise: T2iPlan,
    clean: Array,
}

/// Count-invariant Kontext-edit render state (F-073): the grounded prep(s), which already embed the
/// VAE-encoded in-context reference tokens + the reference-frame RoPE. Built once by
/// [`KreaHeavy::prepare_edit_plan`].
pub struct EditPlan {
    pub(crate) sigmas: Option<Vec<f32>>,
    pub(crate) pag: Option<mlx_gen::gen_core::PagResolved>,
    pub(crate) nag: Option<mlx_gen::gen_core::NagConfig>,
    prep_pos: EditPrep,
    prep_neg: Option<EditPrep>,
    /// The first source's clean latent on the target grid.
    source_latent: Array,
}

impl EditPlan {
    /// The sigma trajectory this edit denoises on.
    pub(crate) fn schedule(&self, distilled: bool, opts: &TurboOptions) -> Vec<f32> {
        self.sigmas.clone().unwrap_or_else(|| {
            if distilled {
                turbo_schedule(opts.steps, opts.scheduler.as_deref())
            } else {
                base_schedule(
                    opts.steps,
                    opts.width,
                    opts.height,
                    opts.scheduler.as_deref(),
                )
            }
        })
    }

    pub(crate) fn source_latent(&self) -> &Array {
        &self.source_latent
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        dit: &Krea2Transformer,
        positive: &Array,
        negative: Option<&Array>,
        mut references: Vec<Array>,
    ) -> Result<Self> {
        let prep_pos = dit.prepare_edit(positive, None, &references[0], &references)?;
        Ok(Self {
            sigmas: None,
            pag: None,
            nag: None,
            prep_neg: negative
                .map(|context| dit.prepare_edit_negative(context, &prep_pos))
                .transpose()?,
            prep_pos,
            source_latent: references.swap_remove(0),
        })
    }

    /// This edit's conditioning for finishing on `latent`, a crop of the whole-frame latent: the same
    /// instructions and guidance with the region's own references.
    pub(crate) fn for_region(
        &self,
        dit: &Krea2Transformer,
        latent: &Array,
        references: &[Array],
    ) -> Result<Self> {
        let source_latent = references.first().cloned().ok_or_else(|| {
            Error::Msg("krea_2 edit: at least one source image is required".into())
        })?;
        let size = (latent.shape()[2], latent.shape()[3]);
        let prep_pos = dit.prepare_edit_region(&self.prep_pos, size, references)?;
        let prep_neg = self
            .prep_neg
            .as_ref()
            .map(|whole| dit.prepare_edit_region_negative(whole, &prep_pos));
        Ok(Self {
            sigmas: self.sigmas.clone(),
            pag: self.pag.clone(),
            nag: self.nag.clone(),
            prep_pos,
            prep_neg,
            source_latent,
        })
    }
}

/// Active per-step Perturbed-Attention Guidance parameters resolved against the executed schedule
/// (SW-7176). `None` outside `[start, stop)` or when `pag` is unset / `scale == 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PagStep<'a> {
    pub(crate) scale: f32,
    pub(crate) layers: &'a [u32],
}

impl<'a> PagStep<'a> {
    pub(crate) fn for_step(
        pag: Option<&'a mlx_gen::gen_core::PagResolved>,
        step_index: usize,
        total_steps: usize,
    ) -> Option<Self> {
        let pag = pag?;
        if total_steps == 0 {
            return None;
        }
        let scale = pag.step_scale(step_index, total_steps);
        if scale <= 0.0 {
            return None;
        }
        let layers = pag.step_layers(step_index, total_steps);
        if layers.is_empty() {
            return None;
        }
        Some(Self { scale, layers })
    }
}

/// Count-invariant pose-control render state (F-073): the step-invariant text prep + the pose skeleton
/// embedded once through the frozen base `img_in`. Built once by [`KreaHeavy::prepare_control`].
pub struct ControlPlan {
    prep: JointPrep,
    negative: Option<JointPrep>,
    guidance: f32,
    sigmas: Option<Vec<f32>>,
    ctrl_tokens: Array,
}

fn load_phase_adapter_sources<'a>(
    sources: &mut BTreeMap<PathBuf, PhaseAdapterSource>,
    specs: &[AdapterSpec],
    phases: impl IntoIterator<Item = &'a PhaseArguments>,
    mut pin: impl FnMut(&Path) -> mlx_gen::gen_core::Result<mlx_gen::PinnedWeightsFile>,
) -> Result<()> {
    for key in phases.into_iter().flat_map(PhaseArguments::adapters) {
        let spec = specs.get(key.slot()).ok_or_else(|| {
            Error::Unsupported(format!(
                "krea: phase adapter slot {} is outside the installed stack",
                key.slot()
            ))
        })?;
        if let Entry::Vacant(entry) = sources.entry(spec.path.clone()) {
            entry.insert(PhaseAdapterSource::load(pin(&spec.path)?)?);
        }
    }
    Ok(())
}

impl KreaHeavy {
    #[allow(clippy::too_many_arguments)]
    fn prepared_cfg_velocity(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        positive: &JointPrep,
        negative: Option<&JointPrep>,
        nag: Option<&mlx_gen::gen_core::NagConfig>,
        guidance: f32,
        pag_step: Option<PagStep<'_>>,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        if let Some(config) = nag {
            let negative = negative.ok_or_else(|| {
                Error::Msg("Krea NAG requires prepared negative conditioning".into())
            })?;
            return dit.forward_nag(
                latent, timestep, positive, negative, config, window, attention,
            );
        }
        match (negative, pag_step) {
            (Some(negative), Some(pag)) => {
                let (cond, uncond, perturbed) = dit.forward_prepared_cfg_pag_windowed_budgeted(
                    latent, timestep, positive, negative, pag.layers, window, attention,
                )?;
                let cfg_out = krea_cfg_combine(&cond, &uncond, guidance)?;
                krea_pag_combine(&cfg_out, &cond, &perturbed, pag.scale)
            }
            (None, Some(pag)) => {
                let (cond, perturbed) = dit.forward_prepared_pag_pair_windowed_budgeted(
                    latent, timestep, positive, pag.layers, window, attention,
                )?;
                krea_pag_combine(&cond, &cond, &perturbed, pag.scale)
            }
            (Some(negative), None) => {
                let (positive, negative) = dit.forward_prepared_pair_windowed_budgeted(
                    latent, timestep, positive, negative, window, attention,
                )?;
                krea_cfg_combine(&positive, &negative, guidance)
            }
            (None, None) => dit
                .forward_prepared_windowed_budgeted(latent, timestep, positive, window, attention),
        }
    }

    #[cfg(test)]
    fn base_t2i_velocity(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &T2iPlan,
        guidance: f32,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        Self::base_t2i_velocity_budgeted(
            dit,
            latent,
            timestep,
            plan,
            guidance,
            None,
            window,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn base_t2i_velocity_budgeted(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &T2iPlan,
        guidance: f32,
        pag_step: Option<PagStep<'_>>,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        Self::prepared_cfg_velocity(
            dit,
            latent,
            timestep,
            &plan.prep_pos,
            plan.prep_neg.as_ref(),
            plan.nag.as_ref(),
            guidance,
            pag_step,
            window,
            attention,
        )
    }

    #[cfg(test)]
    fn multiphase_velocity(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &T2iPlan,
        guidance: f32,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        Self::multiphase_velocity_budgeted(
            dit,
            latent,
            timestep,
            plan,
            &phase_arguments_for_test(guidance),
            None,
            window,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn multiphase_velocity_budgeted(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &T2iPlan,
        arguments: &PhaseArguments,
        pag_step: Option<PagStep<'_>>,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        let negative = if plan.nag.is_some() || arguments.uses_classifier_free_guidance() {
            Some(plan.prep_neg.as_ref().ok_or_else(|| {
                mlx_gen::Error::Msg(
                    "krea_2 multi-phase: a CFG phase requires the \
                     unconditional prep, but the plan was built without one"
                        .into(),
                )
            })?)
        } else {
            None
        };
        Self::prepared_cfg_velocity(
            dit,
            latent,
            timestep,
            &plan.prep_pos,
            negative,
            plan.nag.as_ref(),
            arguments.guidance(),
            pag_step,
            window,
            attention,
        )
    }

    #[cfg(test)]
    fn base_img2img_velocity(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &Img2ImgPlan,
        guidance: f32,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        Self::base_img2img_velocity_budgeted(
            dit,
            latent,
            timestep,
            plan,
            guidance,
            None,
            window,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn base_img2img_velocity_budgeted(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &Img2ImgPlan,
        guidance: f32,
        pag_step: Option<PagStep<'_>>,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        Self::prepared_cfg_velocity(
            dit,
            latent,
            timestep,
            &plan.denoise.prep_pos,
            plan.denoise.prep_neg.as_ref(),
            plan.denoise.nag.as_ref(),
            guidance,
            pag_step,
            window,
            attention,
        )
    }

    #[cfg(test)]
    fn edit_velocity(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &EditPlan,
        guidance: f32,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        Self::edit_velocity_budgeted(
            dit,
            latent,
            timestep,
            plan,
            guidance,
            None,
            window,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn edit_velocity_budgeted(
        dit: &Krea2Transformer,
        latent: &Array,
        timestep: &Array,
        plan: &EditPlan,
        guidance: f32,
        pag_step: Option<PagStep<'_>>,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        if let Some(config) = &plan.nag {
            let neg = plan.prep_neg.as_ref().ok_or_else(|| {
                Error::Msg("Krea edit NAG requires grounded negative conditioning".into())
            })?;
            return dit.forward_edit_nag(
                latent,
                timestep,
                &plan.prep_pos,
                neg,
                config,
                window,
                attention,
            );
        }
        match (&plan.prep_neg, pag_step) {
            (Some(negative), Some(pag)) => {
                let (cond, uncond, perturbed) = dit
                    .forward_prepared_edit_cfg_pag_windowed_budgeted(
                        latent,
                        timestep,
                        &plan.prep_pos,
                        negative,
                        pag.layers,
                        window,
                        attention,
                    )?;
                let cfg_out = krea_cfg_combine(&cond, &uncond, guidance)?;
                krea_pag_combine(&cfg_out, &cond, &perturbed, pag.scale)
            }
            (None, Some(pag)) => {
                let (cond, perturbed) = dit.forward_prepared_edit_pag_pair_windowed_budgeted(
                    latent,
                    timestep,
                    &plan.prep_pos,
                    pag.layers,
                    window,
                    attention,
                )?;
                krea_pag_combine(&cond, &cond, &perturbed, pag.scale)
            }
            (Some(negative), None) => {
                let (positive, negative) = dit.forward_prepared_edit_pair_windowed_budgeted(
                    latent,
                    timestep,
                    &plan.prep_pos,
                    negative,
                    window,
                    attention,
                )?;
                krea_cfg_combine(&positive, &negative, guidance)
            }
            (None, None) => dit.forward_prepared_edit_windowed_budgeted(
                latent,
                timestep,
                &plan.prep_pos,
                window,
                attention,
            ),
        }
    }

    /// Load the single-stream DiT + Qwen-Image VAE from a Krea 2 snapshot's `transformer/` + `vae/`
    /// dirs.
    pub fn from_snapshot(root: impl AsRef<Path>) -> Result<Self> {
        Self::from_snapshot_with_stream(root, false)
    }

    pub(crate) fn from_snapshot_with_stream(
        root: impl AsRef<Path>,
        streamable: bool,
    ) -> Result<Self> {
        let root = root.as_ref();
        Ok(Self {
            dit: load_transformer_with_stream(root, streamable)?,
            vae: load_vae(root)?,
        })
    }

    /// Assemble the heavy phase from a pre-built DiT + VAE — the seam for the community single-file load
    /// (epic 14015, sc-14017 S0b), where the DiT comes from a native-keyed single file
    /// ([`crate::loader::load_transformer_from_native_file`]) while the VAE is sourced from the resident
    /// base snapshot. Byte-identical to [`from_snapshot`](Self::from_snapshot) once the two components
    /// exist; it only relaxes *where each half is loaded from*.
    pub(crate) fn from_parts(dit: Krea2Transformer, vae: QwenVae) -> Self {
        Self { dit, vae }
    }

    /// Quantize the DiT Linears in place (group-wise affine Q4/Q8); the VAE stays dense (the published
    /// `vae/` is f32), matching the converter's quant-target set. A no-op on an already-packed snapshot
    /// (`AdaptableLinear::quantize` skips quantized bases).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.dit.quantize(bits)
    }

    /// Install Raw-trained LoRA/LoKr adapters onto the single-stream DiT (sc-7911). The shared
    /// [`mlx_gen::adapters::loader::apply_adapters_strict_with_diff_patch`] parses
    /// PEFT/diffusers/kohya/LoKr files, folds
    /// alpha/rank, and pushes a residual onto each matched `AdaptableLinear` — erroring (never silently
    /// dropping) on an adapter target that matches no module. The `Krea2Transformer` adapter host routes
    /// the trained `transformer_blocks.{i}.attn.{to_q,to_k,to_v,to_out.0}` paths (+ `text_fusion` +
    /// globals); the residual stacks over the (possibly already-quantized) base, so it composes with the
    /// Q8/Q4 turnkey. Multiple + mixed LoRA/LoKr adapters stack by construction.
    ///
    /// It **also** folds a ComfyUI/lightx2v `<module>.diff`/`.diff_b` **diff-patch** (a full-weight/bias
    /// delta, e.g. the community `text_fusion.projector` filter-bypass) into the matched dense base
    /// weights first (sc-13825, MLX parity for candle sc-13726) — disjoint by key suffix from the
    /// low-rank residual pass, and dense on every tier (the projector is never quantized), so the fold
    /// survives the subsequent `quantize`.
    pub fn apply_adapters(&mut self, specs: &[AdapterSpec]) -> Result<()> {
        self.dit.apply_adapters_strict(specs, true)
    }

    /// A **geometry-only** target latent `[1, 16, H/8, W/8]` of zeros (F-073). The step-invariant
    /// `prepare`/`prepare_edit` read only the latent's *shape* (never its values — see their docs), so a
    /// plan can be built once per request from this cheap zeros latent instead of from a per-seed noise
    /// draw. Byte-identical to building the prep from the real noise, and shape-identical to
    /// `init_noise` (pinned by [`tests::geom_latent_shape_matches_init_noise`]).
    fn geom_latent(width: u32, height: u32) -> Result<Array> {
        let (hl, wl) = ((height / 8) as i32, (width / 8) as i32);
        Ok(Array::zeros::<f32>(&[1, 16, hl, wl])?)
    }

    /// Build the **count-invariant** t2i plan (F-073): the step-invariant prep(s) — positive, plus the
    /// unconditional prep when `ctx_neg` is `Some` (Raw CFG). Built ONCE per request from the geometry
    /// latent; every seed in the count loop reuses it via [`Self::render_turbo_from`] /
    /// [`Self::render_base_from`], hoisting the 12-layer text fusion + host RoPE out of the per-image
    /// loop as well as the per-step loop.
    pub fn prepare_t2i(
        &self,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        width: u32,
        height: u32,
    ) -> Result<T2iPlan> {
        let geom = Self::geom_latent(width, height)?;
        let prep_pos = self.dit.prepare(ctx_pos, None, &geom)?;
        let prep_neg = match ctx_neg {
            Some(nc) => Some(self.dit.prepare(nc, None, &geom)?),
            None => None,
        };
        Ok(T2iPlan {
            sigmas: None,
            guidance: 0.0,
            pag: None,
            nag: None,
            prep_pos,
            prep_neg,
        })
    }

    /// **Turbo t2i render from a hoisted plan** (F-073) — one image at `opts.seed`, reusing the
    /// [`T2iPlan`] built once per request. Byte-identical to the pre-hoist [`Self::render_turbo`] (the
    /// prep only depended on the latent geometry, not the noise values).
    #[allow(clippy::too_many_arguments)]
    pub fn render_turbo_from(
        &self,
        plan: &T2iPlan,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let noise = init_noise(opts.height, opts.width, opts.seed)?;
        let full = turbo_schedule(opts.steps, opts.scheduler.as_deref());
        let full = plan.sigmas.as_ref().cloned().unwrap_or(full);
        let sigmas = &full[..keep.min(full.len())];
        let lat = self.denoise_turbo_from(
            plan,
            sigmas,
            noise,
            opts,
            opts.seed,
            None,
            cancel,
            preview,
            on_progress,
        )?;
        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder, opts, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_turbo_from(
        &self,
        plan: &T2iPlan,
        sigmas: &[f32],
        latent: Array,
        opts: &TurboOptions,
        seed: u64,
        phase_scope: Option<&RenderRun<'_, '_>>,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let block_window = self
            .dit
            .block_window(opts.transformer_window_size, cancel)?;
        let attention = opts.attention_plan(cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);
        let previews = KreaPreview::new(preview, sigmas);
        let total_steps = sigmas.len().saturating_sub(1);
        let canonical_solver =
            mlx_gen::gen_core::sampling::canonical_solver_or_euler(opts.sampler.as_deref());
        let mut eval_idx = 0usize;
        run_krea_sampler(
            opts.sampler.as_deref(),
            sigmas,
            latent,
            seed,
            phase_scope,
            cancel,
            &previews,
            on_progress,
            |x, timestep| {
                let t = Array::from_slice(&[timestep], &[1]);
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let pag_step = PagStep::for_step(plan.pag.as_ref(), step_idx, total_steps);
                let v = Self::prepared_cfg_velocity(
                    &self.dit,
                    x,
                    &t,
                    &plan.prep_pos,
                    plan.prep_neg.as_ref(),
                    plan.nag.as_ref(),
                    plan.guidance,
                    pag_step,
                    block_window,
                    attention,
                )?;
                Ok(v.as_dtype(Dtype::Float32)?)
            },
        )
    }

    /// Run the ordinary Turbo body with the compiled schedule and seed sequence. Reference
    /// encoding and text prep are shared across the count loop, including a zero-step reference.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_turbo_planned(
        &self,
        run: &RenderRun<'_, '_>,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        reference: Option<&Image>,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        pag: Option<&mlx_gen::gen_core::PagResolved>,
        nag: Option<&mlx_gen::gen_core::NagConfig>,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let (mut prep, clean) = match reference {
            Some(image) => {
                let Img2ImgPlan { denoise, clean } =
                    self.prepare_img2img(ctx_pos, ctx_neg, image, opts.width, opts.height)?;
                (denoise, Some(clean))
            }
            None => (
                self.prepare_t2i(ctx_pos, ctx_neg, opts.width, opts.height)?,
                None,
            ),
        };
        prep.guidance = run.plan().guidance();
        prep.pag = pag.cloned();
        prep.nag = nag.cloned();
        let denoise = run.plan().executed_steps() > 0;
        if denoise {
            mlx_gen::exec_policy::materialize_all(
                prep.prep_pos
                    .conditioning_arrays()
                    .into_iter()
                    .chain(
                        prep.prep_neg
                            .iter()
                            .flat_map(JointPrep::conditioning_arrays),
                    )
                    .chain(clean.iter()),
            )?;
        } else if let Some(clean) = &clean {
            // A terminal reference pass still encodes the source and skips unused DiT text fusion.
            mlx_gen::exec_policy::materialize(clean)?;
        }
        run.end_conditioning()?;

        let sigmas = run.plan().denoise_sigmas();
        let output_index = Cell::new(0usize);
        if denoise && run.plan().chained_denoise_passes().is_some() {
            return self.render_turbo_planned_chained(
                run,
                &prep,
                clean.as_ref(),
                sigmas,
                opts,
                decoder,
                req,
                on_progress,
            );
        }
        run.images(
            on_progress,
            |seed| {
                let noise = init_noise(opts.height, opts.width, seed)?;
                match &clean {
                    Some(clean) => add_noise_by_interpolation(clean, &noise, sigmas[0]),
                    None => Ok(noise),
                }
            },
            |seed, initial, progress| {
                if !denoise {
                    return Ok(initial);
                }
                mlx_gen::image_execution::with_output_index(output_index.get(), || {
                    let latent = self.denoise_turbo_from(
                        &prep,
                        sigmas,
                        initial,
                        opts,
                        seed,
                        None,
                        &req.cancel,
                        &req.preview,
                        progress,
                    )?;
                    run.with_active_observer(|_| {
                        mlx_gen::exec_policy::materialize(&latent)?;
                        Ok(())
                    })?;
                    denoise_exit_fault(&latent, opts)?;
                    Ok(latent)
                })
            },
            |_, latent, progress| {
                let index = output_index.get();
                output_index.set(index + 1);
                mlx_gen::image_execution::with_output_index(index, || {
                    progress(Progress::Decoding);
                    let image = self.decode_latents_with_tiling(
                        &latent,
                        decoder,
                        opts.decode_tiling(
                            req.use_pid() || decoder.is_some_and(LatentDecoder::is_pid_override),
                        )?
                        .as_ref(),
                        &req.cancel,
                    )?;
                    decode_exit_fault(opts)?;
                    Ok(image)
                })
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_turbo_planned_chained(
        &self,
        run: &RenderRun<'_, '_>,
        prep: &T2iPlan,
        clean: Option<&Array>,
        sigmas: &[f32],
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let output_index = Cell::new(0usize);
        run.images_with_denoise_phases(
            on_progress,
            |seed| {
                let noise = init_noise(opts.height, opts.width, seed)?;
                match clean {
                    Some(clean) => {
                        let flow_ms = mlx_gen::gen_core::sampling::FlowModelSampling::new(
                            mlx_gen::gen_core::sampling::TimestepConvention::Sigma,
                        );
                        let init_sigma = run
                            .effective_chained_start_sigma(&flow_ms, sigmas)
                            .map_err(mlx_gen::Error::from)?;
                        add_noise_by_interpolation(clean, &noise, init_sigma)
                    }
                    None => Ok(noise),
                }
            },
            |seed, initial, progress| {
                mlx_gen::image_execution::with_output_index(output_index.get(), || {
                    let latent = self.denoise_turbo_from(
                        prep,
                        sigmas,
                        initial,
                        opts,
                        seed,
                        Some(run),
                        &req.cancel,
                        &req.preview,
                        progress,
                    )?;
                    run.with_active_observer(|_| {
                        mlx_gen::exec_policy::materialize(&latent)?;
                        Ok(())
                    })?;
                    denoise_exit_fault(&latent, opts)?;
                    Ok(latent)
                })
            },
            |_, latent, progress| {
                let index = output_index.get();
                output_index.set(index + 1);
                mlx_gen::image_execution::with_output_index(index, || {
                    progress(Progress::Decoding);
                    let image = self.decode_latents_with_tiling(
                        &latent,
                        decoder,
                        opts.decode_tiling(
                            req.use_pid() || decoder.is_some_and(LatentDecoder::is_pid_override),
                        )?
                        .as_ref(),
                        &req.cancel,
                    )?;
                    decode_exit_fault(opts)?;
                    Ok(image)
                })
            },
        )
    }

    /// **Turbo t2i render** — the denoise/decode body of [`KreaPipeline::generate_turbo_with_progress`]
    /// with the text encode hoisted out (`context`, pre-encoded by [`KreaText::encode`]). CFG-free, B=1
    /// → mask = None. `keep` (from_ldm early-stop) truncates the schedule; `usize::MAX` runs it all.
    pub fn render_turbo(
        &self,
        context: &Array,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Single-image convenience: build the count-invariant plan (F-073) then render one seed. The
        // count loop in [`crate::model`] calls `prepare_t2i` + `render_turbo_from` directly so the plan
        // is shared across seeds.
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "krea_2_turbo")?;
        let plan = self.prepare_t2i(context, None, opts.width, opts.height)?;
        self.render_turbo_from(
            &plan,
            opts,
            decoder,
            keep,
            cancel,
            &PreviewSink::default(),
            on_progress,
        )
    }

    /// **Pose-ControlNet Turbo render** (sc-8465, epic 8459 S5) — the denoise/decode body of
    /// [`KreaPipeline::generate_turbo_control_with_progress`] with the text encode hoisted out. The
    /// VAE-encoded pose skeleton is embedded once through the frozen base `img_in` and injected as a
    /// `control_scale`-scaled, RMS-clamped residual on every CFG-free Turbo step via the
    /// [`Krea2ControlBranch`]. `control_scale == 0` is a bit-exact base passthrough (the branch is never
    /// run). The PiD decode / `from_ldm` early-stop and img2img seams are intentionally NOT wired on the
    /// control lane (matching the candle `Krea2Control` provider, sc-8464).
    #[allow(clippy::too_many_arguments)]
    pub fn render_turbo_control(
        &self,
        context: &Array,
        branch: &Krea2ControlBranch,
        control_image: &Image,
        control_scale: f32,
        opts: &TurboOptions,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Single-image convenience; the count loop in [`crate::model_control`] calls `prepare_control`
        // + `render_control_from` directly so the pose encode + prep are shared across seeds (F-073).
        // This convenience path (KreaPipeline delegator + weight-gated tests) always decodes single-pass
        // (`None`); a worker-selected bounded decode is threaded by the `Generator` seam
        // (`model_control`).
        let plan = self.prepare_control(context, control_image, opts.width, opts.height)?;
        self.render_control_from(
            &plan,
            branch,
            control_scale,
            None,
            None,
            opts,
            cancel,
            &PreviewSink::default(),
            on_progress,
        )
    }

    /// Build the **count-invariant** pose-control plan (F-073): the step-invariant text prep AND the
    /// pose skeleton VAE-encoded + embedded once through the frozen base `img_in` (`ctrl_tokens`).
    /// Neither depends on the seed, so an N-image control job builds this ONCE.
    pub fn prepare_control(
        &self,
        context: &Array,
        control_image: &Image,
        width: u32,
        height: u32,
    ) -> Result<ControlPlan> {
        validate_multiple_of(width, height, crate::RES_MULTIPLE, "krea_2_turbo_control")?;

        // Pose skeleton → control latent [1, 16, H/8, W/8] (`QwenVae::encode` returns the normalized
        // `(e − mean)/std` latent, the same space as `init_noise`; drop the singleton temporal axis).
        // Embed once through the frozen base `img_in` — the pose is fixed across steps AND seeds.
        let image_nchw = preprocess_init_image(control_image, width, height)?;
        let ctrl_latent = self.vae.encode(&image_nchw)?.squeeze_axes(&[2])?;
        let ctrl_tokens = self.dit.embed_latent(&ctrl_latent)?;

        // Hoist the step-invariant text fusion + joint RoPE (F-079), as the plain Turbo path.
        let prep = self
            .dit
            .prepare(context, None, &Self::geom_latent(width, height)?)?;
        Ok(ControlPlan {
            prep,
            ctrl_tokens,
            negative: None,
            guidance: 0.0,
            sigmas: None,
        })
    }

    pub(crate) fn apply_control_sampling(
        &self,
        plan: &mut ControlPlan,
        negative: Option<&Array>,
        req: &mlx_gen::GenerationRequest,
        steps: usize,
    ) -> Result<()> {
        plan.negative = negative
            .map(|context| {
                self.dit
                    .prepare(context, None, &Self::geom_latent(req.width, req.height)?)
            })
            .transpose()?;
        plan.guidance = req.guidance.unwrap_or(0.0);
        let native = turbo_schedule(steps, req.scheduler.as_deref());
        plan.sigmas = Some(mlx_gen::resolve_flow_schedule_with_shift(
            req.scheduler.as_deref(),
            req.scheduler_shift,
            TURBO_MU as f32,
            steps,
            &native,
        )?);
        Ok(())
    }

    /// **Pose-control render from a hoisted plan** (F-073) — one image at `opts.seed`, reusing the
    /// [`ControlPlan`]. Byte-identical to the pre-hoist [`Self::render_turbo_control`] on the denoise
    /// path; `decode_tiling` (sc-11747) selects the decode: `Some(cfg)` runs the memory-bounded tiled
    /// Qwen-VAE decode (the 32 GB-Mac lever), `None` the single-pass decode (a machine with headroom, or
    /// the convenience/test path). The tiled decode reconstructs the untiled image within blend
    /// tolerance, so the pose-locked output is unchanged — only the decode peak drops.
    #[allow(clippy::too_many_arguments)]
    pub fn render_control_from(
        &self,
        plan: &ControlPlan,
        branch: &Krea2ControlBranch,
        control_scale: f32,
        decoder: Option<&dyn LatentDecoder>,
        decode_tiling: Option<&TilingConfig>,
        opts: &TurboOptions,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let noise = init_noise(opts.height, opts.width, opts.seed)?;
        let sigmas = plan
            .sigmas
            .clone()
            .unwrap_or_else(|| turbo_schedule(opts.steps, opts.scheduler.as_deref()));
        let block_window = self
            .dit
            .block_window(opts.transformer_window_size, cancel)?;
        let attention = opts.attention_plan(cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);
        observe_control_policy(control_scale, plan.guidance);
        let previews = KreaPreview::new(preview, &sigmas);
        let lat = run_krea_sampler(
            opts.sampler.as_deref(),
            &sigmas,
            noise,
            opts.seed,
            None,
            cancel,
            &previews,
            on_progress,
            |x, timestep| {
                let t = Array::from_slice(&[timestep], &[1]);
                let v = branch.forward(
                    &self.dit,
                    x,
                    &t,
                    &plan.prep,
                    &plan.ctrl_tokens,
                    control_scale,
                    block_window,
                    attention,
                )?;
                let positive = v.as_dtype(Dtype::Float32)?;
                match &plan.negative {
                    Some(negative) => {
                        let negative = branch
                            .forward(
                                &self.dit,
                                x,
                                &t,
                                negative,
                                &plan.ctrl_tokens,
                                control_scale,
                                block_window,
                                attention,
                            )?
                            .as_dtype(Dtype::Float32)?;
                        Ok(mlx_rs::ops::add(
                            &positive,
                            &mlx_rs::ops::multiply(
                                &mlx_rs::ops::subtract(&positive, &negative)?,
                                Array::from_f32(plan.guidance),
                            )?,
                        )?)
                    }
                    None => Ok(positive),
                }
            },
        )?;

        // SC-15449/sc-22738: the pose-control denoise exit — `lat` is this image's produced latent —
        // through the same authorized gate as every other Krea route (the former literal here
        // honoured the phase without the harness authorization conjunct, so an unauthorized phase
        // selection could refuse a real render).
        denoise_exit_fault(&lat, opts)?;
        on_progress(Progress::Decoding);
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let image = self.decode_latents_with_tiling(&lat, decoder, decode_tiling, cancel)?;
        decode_exit_fault(opts)?;
        Ok(image)
    }

    /// **img2img latent-init Turbo render** (epic 8588 slice A; sc-8589/sc-8590) — the denoise/decode
    /// body of [`KreaPipeline::generate_turbo_img2img_with_progress`] with the text encode hoisted out.
    /// VAE-encode the reference into the same normalized latent space as `init_noise`, blend
    /// `(1 − σ_k)·clean + σ_k·noise` at the start sigma `σ_k = sigmas[k]`, and run the rectified-flow
    /// Euler sampler over `sigmas[k..]`. Distilled Turbo is CFG-free → one DiT forward per step.
    #[allow(clippy::too_many_arguments)]
    pub fn render_turbo_img2img(
        &self,
        context: &Array,
        init: &Image,
        strength: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Single-image convenience; the count loop calls `prepare_img2img` + `render_turbo_img2img_from`
        // directly so the clean-latent VAE encode + prep are shared across seeds (F-073).
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "krea_2_turbo")?;
        let plan = self.prepare_img2img(context, None, init, opts.width, opts.height)?;
        // `usize::MAX` = the clean σ=0 default (no from_ldm capture); the Generator (`model.rs`) resolves
        // and threads a real `keep` when a PiD capture is requested (sc-10121).
        self.render_turbo_img2img_from(
            &plan,
            strength,
            opts,
            decoder,
            usize::MAX,
            cancel,
            &PreviewSink::default(),
            on_progress,
        )
    }

    /// Build the **count-invariant** img2img plan (F-073): the seed-independent clean reference latent
    /// (VAE-encoded once) + the step-invariant prep(s). Neither depends on the seed (the prep only reads
    /// the latent geometry), so an N-image img2img job builds this ONCE. `ctx_neg` is `Some` for the Raw
    /// CFG path, `None` for CFG-free Turbo.
    pub fn prepare_img2img(
        &self,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        init: &Image,
        width: u32,
        height: u32,
    ) -> Result<Img2ImgPlan> {
        // Reference → clean latent [1, 16, H/8, W/8]. `QwenVae::encode` already returns the normalized
        // `(e − mean)/std` latent (the same space as `init_noise`); drop the singleton temporal axis.
        let image_nchw = preprocess_init_image(init, width, height)?;
        let clean = self.vae.encode(&image_nchw)?.squeeze_axes(&[2])?;
        Ok(Img2ImgPlan {
            denoise: self.prepare_t2i(ctx_pos, ctx_neg, width, height)?,
            clean,
        })
    }

    /// **CFG-free Turbo img2img render from a hoisted plan** (F-073) — one image at `opts.seed`, reusing
    /// the [`Img2ImgPlan`]. `keep` (sc-10121) is the PiD `from_ldm` early-stop truncation resolved by the
    /// caller against the full schedule + this img2img `start` (`usize::MAX` = the clean σ=0 default).
    /// With `keep == full.len()` it is byte-identical to the pre-sc-10121 [`Self::render_turbo_img2img`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_turbo_img2img_from(
        &self,
        plan: &Img2ImgPlan,
        strength: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let noise = init_noise(opts.height, opts.width, opts.seed)?;
        // Start step from strength; blend the clean latent with noise at σ_k, then denoise the window.
        let full = turbo_schedule(opts.steps, opts.scheduler.as_deref());
        let full = plan.denoise.sigmas.as_ref().cloned().unwrap_or(full);
        let start = init_time_step(opts.steps, Some(strength)).min(full.len().saturating_sub(1));
        // PiD `from_ldm` early-stop (sc-10121): the caller resolved `keep` against THIS full schedule
        // with THIS `start` (via `flow_capture_for_request`'s `start_step`), so truncating the img2img
        // window to `full[start..keep]` exits at exactly `full[keep-1]` — the degrade σ the PiD decoder
        // was built at. `keep == full.len()` (the clean default / no capture) runs the whole `[start..]`
        // tail to σ=0, byte-identical to the pre-sc-10121 img2img path.
        let end = keep.min(full.len());
        let sigmas = &full[start..end];
        let x_start = add_noise_by_interpolation(&plan.clean, &noise, full[start])?;
        let lat = self.denoise_turbo_from(
            &plan.denoise,
            sigmas,
            x_start,
            opts,
            opts.seed,
            None,
            cancel,
            preview,
            on_progress,
        )?;
        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder, opts, cancel)
    }

    /// **Raw true-CFG t2i render** (`krea_2_raw`) — the denoise/decode body of
    /// [`KreaPipeline::generate_base_with_progress`] with the text encodes hoisted out. `ctx_pos` is the
    /// conditional context; `ctx_neg` (`Some` only when `guidance > 0`) the unconditional one. Two DiT
    /// forwards/step combined by the reference `v = cond + guidance·(cond − uncond)`
    /// (`krea_cfg_combine`); `ctx_neg == None` collapses to a single conditional forward. Both preps
    /// are hoisted ONCE (the F-079 hoist) against the shared noise.
    #[allow(clippy::too_many_arguments)]
    pub fn render_base(
        &self,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        guidance: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Single-image convenience; the count loop in [`crate::model`] calls `prepare_t2i` +
        // `render_base_from` directly so the preps are shared across seeds (F-073).
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "krea_2_raw")?;
        let plan = self.prepare_t2i(ctx_pos, ctx_neg, opts.width, opts.height)?;
        self.render_base_from(
            &plan,
            guidance,
            opts,
            decoder,
            keep,
            cancel,
            &PreviewSink::default(),
            on_progress,
        )
    }

    /// **Raw true-CFG t2i render from a hoisted plan** (F-073) — one image at `opts.seed`, reusing the
    /// [`T2iPlan`]. Byte-identical to the pre-hoist [`Self::render_base`]. `plan.prep_neg` is `Some` iff
    /// CFG is active (the caller passed `ctx_neg`), collapsing to a single conditional forward otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn render_base_from(
        &self,
        plan: &T2iPlan,
        guidance: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let noise = init_noise(opts.height, opts.width, opts.seed)?;

        // Resolution-dynamic Raw schedule (mu from image-token count), truncated to `keep` for a PiD
        // `from_ldm` early-stop (σ=0 clean path runs them all).
        let full = base_schedule(
            opts.steps,
            opts.width,
            opts.height,
            opts.scheduler.as_deref(),
        );
        let full = plan.sigmas.as_ref().cloned().unwrap_or(full);
        let sigmas = &full[..keep.min(full.len())];
        let block_window = self
            .dit
            .block_window(opts.transformer_window_size, cancel)?;
        let attention = opts.attention_plan(cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);
        let previews = KreaPreview::new(preview, sigmas);
        let total_steps = sigmas.len().saturating_sub(1);
        let canonical_solver =
            mlx_gen::gen_core::sampling::canonical_solver_or_euler(opts.sampler.as_deref());
        let mut eval_idx = 0usize;
        let lat = run_krea_sampler(
            opts.sampler.as_deref(),
            sigmas,
            noise,
            opts.seed,
            None,
            cancel,
            &previews,
            on_progress,
            |x, timestep| {
                let t = Array::from_slice(&[timestep], &[1]);
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let pag_step = PagStep::for_step(plan.pag.as_ref(), step_idx, total_steps);
                let v = Self::base_t2i_velocity_budgeted(
                    &self.dit,
                    x,
                    &t,
                    plan,
                    guidance,
                    pag_step,
                    block_window,
                    attention,
                )?;
                Ok(v.as_dtype(Dtype::Float32)?)
            },
        )?;

        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder, opts, cancel)
    }

    /// **Denoise ONE phase** of a multi-phase trajectory (epic 13879, sc-13884) — the reusable
    /// primitive: run the rectified-flow Euler sampler over a **contiguous sub-slice** of the ONE
    /// shared global sigma schedule, forwarding through `dit` (this phase's job-local DiT, whose adapter
    /// stack has been set to the phase's adapters), starting from the RUNNING `latent` (the prior
    /// phase's output, or the initial noise for phase 0), and return the resulting latent — **no
    /// decode**. This is exactly the [`Self::render_base_from`] denoise body factored out of its
    /// schedule-build/decode, so a phase is just "resume the schedule from here for this window". Per-phase
    /// `guidance > 0` runs the true-CFG two-forward path (`plan.prep_neg` must be present — it is,
    /// whenever any phase uses CFG); `guidance == 0` collapses to a single conditional forward, identical
    /// to the Raw path's own CFG branch. `sub_sigmas` is `full[phase.start..=phase.end]`; because the
    /// phases share boundary indices, `sub_sigmas[0]` is the sigma the prior phase reached — the latent
    /// and trajectory continue seamlessly, never resetting.
    #[allow(clippy::too_many_arguments)]
    fn denoise_phase_from(
        dit: &Krea2Transformer,
        plan: &T2iPlan,
        arguments: &PhaseArguments,
        pag: Option<&mlx_gen::gen_core::PagResolved>,
        phase_step_offset: usize,
        full_total_steps: usize,
        sub_sigmas: &[f32],
        sampler: Option<&str>,
        transformer_window_size: Option<usize>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
        latent: Array,
        seed: u64,
        cancel: &CancelFlag,
        previews: &KreaPreview<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let block_window = dit.block_window(transformer_window_size, cancel)?;
        let phase_steps = sub_sigmas.len().saturating_sub(1);
        let canonical_solver = mlx_gen::gen_core::sampling::canonical_solver_or_euler(sampler);
        let mut eval_idx = 0usize;
        run_krea_sampler(
            sampler,
            sub_sigmas,
            latent,
            seed,
            None,
            cancel,
            previews,
            on_progress,
            |x, timestep| {
                let t = Array::from_slice(&[timestep], &[1]);
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = phase_step_offset
                    + mlx_gen::gen_core::sampling::step_index_for_eval(
                        canonical_solver,
                        current_eval,
                        phase_steps,
                    );
                let pag_step = PagStep::for_step(pag, step_idx, full_total_steps);
                let v = Self::multiphase_velocity_budgeted(
                    dit,
                    x,
                    &t,
                    plan,
                    arguments,
                    pag_step,
                    block_window,
                    attention,
                )?;
                Ok(v.as_dtype(Dtype::Float32)?)
            },
        )
    }

    /// Prepare the public phase helpers over a single request-local factor bank. Callers can move
    /// an exclusive phase handle to another owner. The shared bank is Send but not Sync.
    pub fn prepare_multiphase(
        &self,
        phases: &[ResolvedPhase],
        all_specs: &[AdapterSpec],
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        width: u32,
        height: u32,
    ) -> Result<Vec<MultiPhasePlan>> {
        let run = self.prepare_phased_render(
            phases
                .iter()
                .map(|phase| phase.arguments(all_specs))
                .collect(),
            all_specs,
            ctx_pos,
            ctx_neg,
            width,
            height,
        )?;
        let bank = Arc::new(Mutex::new(run.dit));
        Ok(phases
            .iter()
            .zip(run.phases)
            .map(|(phase, prepared)| MultiPhasePlan {
                bank: Arc::clone(&bank),
                prepared,
                pag: None,
                slice: phase.slice,
            })
            .collect())
    }

    /// Materialize phase-selected factors once and prepare conditioning using the same selection
    /// each DiT evaluation reads from its prepared branch. No shared resident weights are changed.
    pub(crate) fn prepare_phased_render(
        &self,
        arguments: Vec<PhaseArguments>,
        all_specs: &[AdapterSpec],
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        width: u32,
        height: u32,
    ) -> Result<MultiPhaseRun> {
        validate_multiple_of(width, height, crate::RES_MULTIPLE, "krea_2_raw")?;
        let mut sources = BTreeMap::new();
        load_phase_adapter_sources(&mut sources, all_specs, arguments.iter(), |path| {
            mlx_gen::PinnedWeightsFile::pin(path)
        })?;
        let dit = self
            .dit
            .clone_for_phase_adapters(all_specs, &sources, arguments.iter())?;
        let geometry = MemoryGeometry {
            width,
            height,
            batch: 1,
            frames: 1,
            reference_count: 0,
        };
        let phases = prepare_phases(
            arguments.into_iter().map(|arguments| (arguments, geometry)),
            |arguments, geometry| {
                Self::prepare_phase_conditioning(&dit, arguments, geometry, ctx_pos, ctx_neg, None)
            },
        )?;
        Ok(MultiPhaseRun { dit, phases })
    }

    fn prepare_phase_conditioning(
        dit: &Krea2Transformer,
        arguments: PrepareArguments<'_>,
        geometry: MemoryGeometry,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        nag: Option<&mlx_gen::gen_core::NagConfig>,
    ) -> Result<T2iPlan> {
        let geom = Self::geom_latent(geometry.width, geometry.height)?;
        let adapters: Arc<[_]> = Arc::from(arguments.adapters());
        let prep_pos = dit.prepare_with_phase(ctx_pos, None, &geom, Some(adapters.clone()))?;
        let prep_neg = if nag.is_some() || arguments.uses_classifier_free_guidance() {
            let neg = ctx_neg.ok_or_else(|| {
                Error::Msg(
                    "krea_2 multi-phase: a CFG phase needs a negative context, \
                     but none was encoded"
                        .into(),
                )
            })?;
            Some(dit.prepare_with_phase(neg, None, &geom, Some(adapters))?)
        } else {
            None
        };
        Ok(T2iPlan {
            sigmas: None,
            guidance: 0.0,
            pag: None,
            nag: nag.cloned(),
            prep_pos,
            prep_neg,
        })
    }

    /// Execute the shared phase runner with the existing Krea sampler, guidance and preview.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_multiphase_planned(
        &self,
        run: &RenderRun<'_, '_>,
        file_pin_spec: &mlx_gen::LoadSpec,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        pag: Option<&mlx_gen::gen_core::PagResolved>,
        nag: Option<&mlx_gen::gen_core::NagConfig>,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let plan = run.plan();
        let all_specs = &file_pin_spec.adapters;
        let mut sources = BTreeMap::new();
        let image_index = Cell::new(0usize);
        let geometry = MemoryGeometry {
            width: opts.width,
            height: opts.height,
            batch: 1,
            frames: 1,
            reference_count: 0,
        };
        let attention = opts.attention_plan(&req.cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);
        run.images_with_denoise_phases(
            on_progress,
            |seed| init_noise(opts.height, opts.width, seed),
            |seed, latent, progress| {
                mlx_gen::image_execution::with_output_index(image_index.get(), || {
                    let previews = KreaPreview::new(&req.preview, plan.sigmas());
                    run.denoise_adapter_phases(seed, latent, |phase, sigmas, seed, latent| {
                        load_phase_adapter_sources(
                            &mut sources,
                            all_specs,
                            [phase.arguments()],
                            |path| file_pin_spec.file_pin_for(path),
                        )?;
                        let dit = self.dit.clone_for_phase_adapters(
                            all_specs,
                            &sources,
                            [phase.arguments()],
                        )?;
                        // Do not extend the live-set reservation with stored fused conditioning.
                        // Prepare under the active Denoise scope and release it at phase exit.
                        let mut preparation = PhasePreparationCache::new();
                        let conditioning = preparation.get_or_prepare(
                            phase.arguments(),
                            geometry,
                            |arguments, geometry| {
                                Self::prepare_phase_conditioning(
                                    &dit, arguments, geometry, ctx_pos, ctx_neg, nag,
                                )
                            },
                        )?;
                        let latent = Self::denoise_phase_from(
                            &dit,
                            conditioning,
                            phase.arguments(),
                            pag,
                            phase.span().start,
                            plan.sigmas().len().saturating_sub(1),
                            sigmas,
                            opts.sampler.as_deref(),
                            opts.transformer_window_size,
                            attention,
                            latent,
                            seed,
                            &req.cancel,
                            &previews,
                            progress,
                        )?;
                        mlx_gen::exec_policy::materialize(&latent)?;
                        if phase.index() + 1 == plan.adapter_phases().len() {
                            denoise_exit_fault(&latent, opts)?;
                            if image_index.get() + 1 == plan.image_count() as usize {
                                sources.clear();
                            }
                        }
                        Ok(latent)
                    })
                })
            },
            |seed, latent, progress| {
                let mut opts = opts.clone();
                opts.seed = seed;
                let index = image_index.get();
                image_index.set(index + 1);
                mlx_gen::image_execution::with_output_index(index, || {
                    progress(Progress::Decoding);
                    let image = self.decode_latents_with_tiling(
                        &latent,
                        decoder,
                        opts.decode_tiling(
                            req.use_pid() || decoder.is_some_and(LatentDecoder::is_pid_override),
                        )?
                        .as_ref(),
                        &req.cancel,
                    )?;
                    decode_exit_fault(&opts)?;
                    Ok(image)
                })
            },
        )
    }

    /// **Multi-phase Raw render** (epic 13879, sc-13884) — drive the ordered per-phase plans (from
    /// [`Self::prepare_multiphase`]) within ONE denoise trajectory over ONE coherent global schedule,
    /// then decode once. The `full` schedule is built ONCE for the TOTAL step budget (the sum of the
    /// phases' steps); each phase runs `denoise_phase_from` through its matching residual selection
    /// over its contiguous slice `full[start..=end]` from the
    /// running latent — so the latent and sigma flow continuously across every boundary (the crux: no
    /// per-phase schedule, hence no seam/reset), while the ACTIVE ADAPTERS and GUIDANCE change per phase.
    /// This is the full "*N* steps Raw (CFG on) + *M* steps Raw+turbo-LoRA (CFG off)" workflow.
    #[allow(clippy::too_many_arguments)]
    pub fn render_multiphase(
        &self,
        plans: &[MultiPhasePlan],
        full: &[f32],
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Phase 0 starts from the initial noise at full[0]; each subsequent phase resumes from the
        // prior phase's output latent at the SHARED boundary sigma.
        let mut latent = init_noise(opts.height, opts.width, opts.seed)?;
        let previews = KreaPreview::new(preview, full);
        let attention = opts.attention_plan(cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);
        let full_total_steps = full.len().saturating_sub(1);
        for mp in plans {
            let end = mp.slice.end.min(full.len().saturating_sub(1));
            let start = mp.slice.start.min(end);
            let sub = &full[start..=end];
            let (arguments, plan) = mp.prepared.parts();
            let dit = mp.bank.lock().map_err(|_| {
                Error::ProcessPoisoned("krea: phase adapter bank owner panicked".into())
            })?;
            latent = Self::denoise_phase_from(
                &dit,
                plan,
                arguments,
                mp.pag.as_ref(),
                start,
                full_total_steps,
                sub,
                opts.sampler.as_deref(),
                opts.transformer_window_size,
                attention,
                latent,
                opts.seed,
                cancel,
                &previews,
                on_progress,
            )?;
        }
        on_progress(Progress::Decoding);
        self.decode_latents(&latent, decoder, opts, cancel)
    }

    /// **img2img latent-init Raw true-CFG render** (`krea_2_raw`, epic 8588 slice A / sc-10224) — the
    /// denoise/decode body of [`KreaPipeline::generate_base_img2img_with_progress`] with the text
    /// encodes hoisted out. Seed the denoise from a VAE-encoded `init` reference (strength-derived start
    /// step + noise-blend) instead of pure noise, then run the full-CFG Raw sampler over the tail of the
    /// resolution-dynamic [`base_schedule`]. Both preps are hoisted ONCE against the blended `x_start`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_base_img2img(
        &self,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        guidance: f32,
        init: &Image,
        strength: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Single-image convenience; the count loop calls `prepare_img2img` + `render_base_img2img_from`
        // directly so the clean-latent VAE encode + preps are shared across seeds (F-073).
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "krea_2_raw")?;
        let plan = self.prepare_img2img(ctx_pos, ctx_neg, init, opts.width, opts.height)?;
        // `usize::MAX` = the clean σ=0 default (no from_ldm capture); the Generator (`model.rs`) resolves
        // and threads a real `keep` when a PiD capture is requested (sc-10121).
        self.render_base_img2img_from(
            &plan,
            guidance,
            strength,
            opts,
            decoder,
            usize::MAX,
            cancel,
            &PreviewSink::default(),
            on_progress,
        )
    }

    /// **Raw true-CFG img2img render from a hoisted plan** (F-073) — one image at `opts.seed`, reusing
    /// the [`Img2ImgPlan`]. `keep` (sc-10121) is the PiD `from_ldm` early-stop truncation resolved by the
    /// caller against the full [`base_schedule`] + this img2img `start` (`usize::MAX` = the clean σ=0
    /// default). With `keep == full.len()` it is byte-identical to the pre-sc-10121 img2img path.
    #[allow(clippy::too_many_arguments)]
    pub fn render_base_img2img_from(
        &self,
        plan: &Img2ImgPlan,
        guidance: f32,
        strength: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let noise = init_noise(opts.height, opts.width, opts.seed)?;

        // Start step from strength on the resolution-dynamic Raw schedule; blend the clean latent with
        // noise at σ_k, then denoise the window. (Turbo uses `turbo_schedule`; Raw's mu is dynamic.)
        let full = base_schedule(
            opts.steps,
            opts.width,
            opts.height,
            opts.scheduler.as_deref(),
        );
        let full = plan.denoise.sigmas.as_ref().cloned().unwrap_or(full);
        let start = init_time_step(opts.steps, Some(strength)).min(full.len().saturating_sub(1));
        // PiD `from_ldm` early-stop (sc-10121): `keep` was resolved against THIS schedule + `start`, so
        // `full[start..keep]` exits at `full[keep-1]` — the decoder's degrade σ. `keep == full.len()`
        // (the clean default / no capture) runs the whole `[start..]` tail to σ=0.
        let end = keep.min(full.len());
        let sigmas = &full[start..end];
        let x_start = add_noise_by_interpolation(&plan.clean, &noise, full[start])?;
        let block_window = self
            .dit
            .block_window(opts.transformer_window_size, cancel)?;
        let attention = opts.attention_plan(cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);

        let previews = KreaPreview::new(preview, sigmas);
        let total_steps = sigmas.len().saturating_sub(1);
        let canonical_solver =
            mlx_gen::gen_core::sampling::canonical_solver_or_euler(opts.sampler.as_deref());
        let mut eval_idx = 0usize;
        let lat = run_krea_sampler(
            opts.sampler.as_deref(),
            sigmas,
            x_start,
            opts.seed,
            None,
            cancel,
            &previews,
            on_progress,
            |x, timestep| {
                let t = Array::from_slice(&[timestep], &[1]);
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let pag_step = PagStep::for_step(plan.denoise.pag.as_ref(), step_idx, total_steps);
                let v = Self::base_img2img_velocity_budgeted(
                    &self.dit,
                    x,
                    &t,
                    plan,
                    guidance,
                    pag_step,
                    block_window,
                    attention,
                )?;
                Ok(v.as_dtype(Dtype::Float32)?)
            },
        )?;

        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder, opts, cancel)
    }

    /// **Kontext-style edit render** on the Krea 2 (true-CFG Raw or CFG-free Turbo) path (epic 10871,
    /// sc-10876) — the denoise/decode body of [`KreaPipeline::generate_edit_with_progress`] with the
    /// grounded text encodes hoisted out. `ctx_pos` / `ctx_neg` are the *grounded* contexts (source
    /// image + text) from [`KreaText::encode_grounded`]; `sources` are the reference image(s) VAE-encoded
    /// here at the TARGET resolution as in-context tokens (`prepare_edit`). Denoises from PURE NOISE.
    /// `keep` (F-069) truncates the schedule for a PiD `from_ldm` early-stop capture — `usize::MAX` runs
    /// the whole schedule (the σ=0 clean-decode default).
    #[allow(clippy::too_many_arguments)]
    pub fn render_edit(
        &self,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        guidance: f32,
        // `true` = the CFG-free distilled Turbo edit (`krea_2_turbo_edit`, sc-11640): denoise on the
        // few-step `turbo_schedule` (fixed mu) the distilled student was trained on. `false` = the Raw
        // edit (`krea_2_edit`, epic 10871): the resolution-dynamic `base_schedule`. Both denoise the
        // whole schedule from pure noise; only the sigma trajectory (and, via the caller, the CFG
        // branching) differ.
        distilled: bool,
        sources: &[&Image],
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Single-image convenience; the count loop in [`crate::model`] calls `prepare_edit_plan` +
        // `render_edit_from` directly so the reference VAE encodes + preps are shared across seeds
        // (F-073).
        validate_multiple_of(opts.width, opts.height, crate::RES_MULTIPLE, "krea_2_raw")?;
        let plan = self.prepare_edit_plan(ctx_pos, ctx_neg, sources, opts.width, opts.height)?;
        self.render_edit_from(
            &plan,
            guidance,
            distilled,
            opts,
            decoder,
            keep,
            cancel,
            &PreviewSink::default(),
            on_progress,
        )
    }

    /// Build the **count-invariant** edit plan (F-073): VAE-encode every reference ONCE into in-context
    /// clean latents, then build the grounded prep(s) — which embed those reference tokens + the
    /// reference-frame RoPE. Neither depends on the seed (the prep reads only the target geometry), so a
    /// two-source, N-image edit builds this ONCE instead of `N × (2 VAE encodes + 2 preps)`.
    pub fn prepare_edit_plan(
        &self,
        ctx_pos: &Array,
        ctx_neg: Option<&Array>,
        sources: &[&Image],
        width: u32,
        height: u32,
    ) -> Result<EditPlan> {
        validate_multiple_of(width, height, crate::RES_MULTIPLE, "krea_2_raw")?;
        if sources.is_empty() {
            return Err(mlx_gen::Error::Msg(
                "krea_2 edit: at least one source image is required".into(),
            ));
        }

        // Source reference(s) → clean latents `[1, 16, H/8, W/8]` at the TARGET resolution (references
        // share the target grid). `QwenVae::encode` returns the normalized `(e − mean)/std` latent; drop
        // the singleton temporal axis (same front matter as img2img).
        let mut ref_latents: Vec<Array> = Vec::with_capacity(sources.len());
        for &src in sources {
            ref_latents.push(self.encode_reference(src, width, height)?);
        }

        // DUAL CONDITIONING (epic 10871 P2.3): the source images feed BOTH the in-context VAE tokens
        // (`ref_latents`) AND the Qwen3-VL grounded context (`ctx_pos`/`ctx_neg`, hoisted by the
        // caller). Each prep carries the clean reference tokens + the reference-frame RoPE; built from
        // the geometry latent (shape-identical to the per-seed noise — the edit denoises from noise).
        let geom = Self::geom_latent(width, height)?;
        let prep_pos = self.dit.prepare_edit(ctx_pos, None, &geom, &ref_latents)?;
        let prep_neg = match ctx_neg {
            Some(nc) => Some(self.dit.prepare_edit_negative(nc, &prep_pos)?),
            None => None,
        };
        Ok(EditPlan {
            sigmas: None,
            pag: None,
            nag: None,
            prep_pos,
            prep_neg,
            source_latent: ref_latents.swap_remove(0),
        })
    }

    pub(crate) fn dit(&self) -> &Krea2Transformer {
        &self.dit
    }

    /// One reference's clean latent `[1, 16, H/8, W/8]` at `width × height`.
    pub(crate) fn encode_reference(&self, image: &Image, width: u32, height: u32) -> Result<Array> {
        let image_nchw = preprocess_init_image(image, width, height)?;
        Ok(self.vae.encode(&image_nchw)?.squeeze_axes(&[2])?)
    }

    /// **Kontext edit render from a hoisted plan** (F-073) — one image at `opts.seed`, reusing the
    /// [`EditPlan`]. Byte-identical to the pre-hoist per-seed build. `keep` (F-069) truncates the
    /// schedule for a PiD `from_ldm` early-stop, exactly as the t2i paths do.
    #[allow(clippy::too_many_arguments)]
    pub fn render_edit_from(
        &self,
        plan: &EditPlan,
        guidance: f32,
        distilled: bool,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Edit denoises from PURE NOISE — the source is in-context conditioning, not a noised init.
        let noise = init_noise(opts.height, opts.width, opts.seed)?;

        // The edit runs the schedule from noise (like t2i). Turbo edit uses the distilled few-step
        // `turbo_schedule` (fixed mu) the CFG-free student expects; Raw edit uses the resolution-dynamic
        // `base_schedule`. This must match `generate_impl`'s capture-σ schedule selector (`is_raw`).
        // `keep` truncates it for a PiD `from_ldm` early-stop capture (F-069) — the σ=0 clean path runs
        // them all (`keep == full.len()`, or `usize::MAX`).
        let full = plan.schedule(distilled, opts);
        let sigmas = &full[..keep.min(full.len())];
        let block_window = self
            .dit
            .block_window(opts.transformer_window_size, cancel)?;
        let attention = opts.attention_plan(cancel);
        mlx_gen::image_execution::policy_debug("krea.attention", &attention.budget);
        let previews = KreaPreview::new(preview, sigmas);
        let total_steps = sigmas.len().saturating_sub(1);
        let canonical_solver =
            mlx_gen::gen_core::sampling::canonical_solver_or_euler(opts.sampler.as_deref());
        let mut eval_idx = 0usize;
        let lat = run_krea_sampler(
            opts.sampler.as_deref(),
            sigmas,
            noise,
            opts.seed,
            None,
            cancel,
            &previews,
            on_progress,
            |x, timestep| {
                let t = Array::from_slice(&[timestep], &[1]);
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let pag_step = PagStep::for_step(plan.pag.as_ref(), step_idx, total_steps);
                let v = Self::edit_velocity_budgeted(
                    &self.dit,
                    x,
                    &t,
                    plan,
                    guidance,
                    pag_step,
                    block_window,
                    attention,
                )?;
                Ok(v.as_dtype(Dtype::Float32)?)
            },
        )?;

        on_progress(Progress::Decoding);
        self.decode_latents(&lat, decoder, opts, cancel)
    }

    /// Decode a latent to an RGB image through the seam. `decoded_to_image` applies
    /// `clip(x·0.5 + 0.5, 0, 1)` — the algebraic equal of the reference `img.clamp(-1,1)·0.5 + 0.5` —
    /// and drops the singleton temporal axis when present (`QwenVae::decode` is NCTHW with T=1; PiD
    /// returns NCHW at 4× resolution). `decoder` is the native VAE when `None`.
    pub(crate) fn decode_latents(
        &self,
        lat: &Array,
        decoder: Option<&dyn LatentDecoder>,
        opts: &TurboOptions,
        cancel: &CancelFlag,
    ) -> Result<Image> {
        // SC-15449/sc-22738: both phase EXITS for every t2i/img2img/edit/multi-phase route. `lat` is
        // the denoise phase's produced tensor and every route calls this immediately after its
        // `run_krea_sampler`, so this is the denoise exit; the decode exit follows the VAE below.
        denoise_exit_fault(lat, opts)?;
        let image = self.decode_latents_with_tiling(
            lat,
            decoder,
            opts.decode_tiling(decoder.is_some_and(LatentDecoder::is_pid_override))?
                .as_ref(),
            cancel,
        )?;
        decode_exit_fault(opts)?;
        Ok(image)
    }

    /// Decode through the shared trait seam. The native Qwen VAE implements tiled decode; PiD inherits
    /// the forwarding default and therefore does not accidentally consume native-VAE tile geometry.
    /// The control lane passes no decoder override and reaches the native implementation through the
    /// same seam.
    pub(crate) fn decode_latents_with_tiling(
        &self,
        lat: &Array,
        decoder: Option<&dyn LatentDecoder>,
        decode_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
    ) -> Result<Image> {
        decode_latents_via_seam(&self.vae, decoder, lat, decode_tiling, cancel)
    }
}

/// **Denoise phase EXIT** (sc-22738): the sampler has produced `lat`; materialize it and then raise
/// an authorized calibration fault for [`mlx_gen::gen_core::MemoryPhase::Denoise`].
///
/// The exit convention is the FLUX/Chroma/Qwen one, not the entry convention. The SceneWorks memory
/// adapter certifies an anchor's lifecycle by injecting an authorized fault at a phase boundary and
/// then reading the engine's retained bytes, so the phase's real allocation must already exist when
/// the fault is returned; faulting on the phase's *entry* would hand the adapter a pre-denoise heap
/// and certify nothing. Mirrors the retired Chroma crate (`eval` of `final_latents`, then the
/// `Denoise` fault).
///
/// The `eval` is armed-only, mirroring `mlx-gen-flux/src/model.rs`'s guarded force-eval of its lazy
/// decode: an ordinary render (both controls unset) keeps its laziness byte-for-byte untouched.
///
/// `opts.memory` / `opts.provider_id` are the request-scoped selection threaded down from
/// `model.rs`'s and `model_control.rs`'s `TurboOptions` construction — this is the only place the
/// base-Krea render body reads them, so a request that loses its memory scope stops faulting.
fn denoise_exit_fault(lat: &Array, opts: &TurboOptions) -> Result<()> {
    if crate::memory_strategy::calibration_fault_armed(
        Some(opts.memory),
        mlx_gen::gen_core::MemoryPhase::Denoise,
    ) {
        mlx_gen::exec_policy::materialize(lat)?;
    }
    crate::memory_strategy::calibration_fault_for_memory(
        Some(opts.memory),
        mlx_gen::gen_core::MemoryPhase::Denoise,
        opts.provider_id,
    )
}

/// **Decode phase EXIT** (sc-22738): the VAE decode has completed and `decoded_to_image` has read it
/// back into a host RGB [`Image`], so the decode's allocation is already materialized — there is no
/// lazy array left to force. Same convention and rationale as [`denoise_exit_fault`].
fn decode_exit_fault(opts: &TurboOptions) -> Result<()> {
    crate::memory_strategy::calibration_fault_for_memory(
        Some(opts.memory),
        mlx_gen::gen_core::MemoryPhase::Decode,
        opts.provider_id,
    )
}

/// Engine-level decode route shared by Krea's resident, sequential, control, img2img, and edit
/// entry points. Kept independent of `KreaHeavy` so its dispatch and byte-preserving post-process can
/// be regression-tested without constructing the multi-gigabyte model aggregate.
fn decode_latents_via_seam(
    native: &dyn LatentDecoder,
    decoder: Option<&dyn LatentDecoder>,
    lat: &Array,
    decode_tiling: Option<&TilingConfig>,
    cancel: &CancelFlag,
) -> Result<Image> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    observe_decode_policy(decode_tiling, decoder.is_some());
    let decoder = decoder.unwrap_or(native);
    mlx_gen::ensure_decoder_compatible(
        Some(&mlx_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
        decoder,
    )?;
    let decoded = match decode_tiling {
        Some(cfg) => decoder.decode_tiled(lat, cfg, Some(cancel))?,
        None => decoder.decode(lat)?,
    }
    .as_dtype(Dtype::Float32)?;
    decoded_to_image(&decoded)
}

/// The assembled Krea 2 Turbo pipeline: the [`KreaText`] encode phase + the [`KreaHeavy`] render phase.
/// A thin composition (epic 10834 Phase 1, sc-11101) — the delegators below reproduce the byte-exact
/// monolithic behaviour (encode + render inline) for the `Resident` path and the weight-gated tests,
/// while [`crate::model`] / [`crate::model_control`] drive the two phases directly for `Sequential`.
pub struct KreaPipeline {
    text: KreaText,
    heavy: KreaHeavy,
}

impl KreaPipeline {
    /// Load all Turbo components from a Krea 2 snapshot (`tokenizer/ text_encoder/ transformer/ vae/`).
    pub fn from_snapshot(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        Ok(Self {
            text: KreaText::from_snapshot(root)?,
            heavy: KreaHeavy::from_snapshot(root)?,
        })
    }

    /// Quantize the DiT + text-encoder Linears in place (group-wise affine Q4/Q8); the VAE stays dense
    /// (the published `vae/` is f32), matching the converter's quant-target set. A no-op on an
    /// already-packed snapshot (`AdaptableLinear::quantize` skips quantized bases).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.text.quantize(bits)?;
        self.heavy.quantize(bits)?;
        Ok(())
    }

    /// Install Raw-trained LoRA/LoKr adapters onto the single-stream DiT (sc-7911). See
    /// [`KreaHeavy::apply_adapters`].
    pub fn apply_adapters(&mut self, specs: &[AdapterSpec]) -> Result<()> {
        self.heavy.apply_adapters(specs)
    }

    /// Generate one RGB image from a text prompt. Convenience wrapper over
    /// [`Self::generate_turbo_with_progress`] with no cancellation, a no-op progress sink, and the
    /// native VAE decode (no PiD).
    pub fn generate_turbo(&self, prompt: &str, opts: &TurboOptions) -> Result<Image> {
        // `keep = usize::MAX` → the full schedule (clean σ=0 decode; no from_ldm early-stop).
        self.generate_turbo_with_progress(
            prompt,
            opts,
            None,
            usize::MAX,
            &CancelFlag::new(),
            &mut |_| {},
        )
    }

    /// Generate one RGB image, streaming [`Progress`] and honoring `cancel` at each denoise step. A
    /// pre/mid-flight cancellation returns [`mlx_gen::Error::Canceled`]; the per-step `eval` (inside
    /// [`run_flow_sampler`]) bounds the lazy MLX graph so the cancel check can interrupt mid-render.
    /// `decoder` (epic 7840, sc-7845): the latent→pixel decode seam — `None` uses the native
    /// [`QwenVae`] (the byte-exact default), `Some` routes through a PiD super-resolving decoder
    /// (built per-generation from the prompt by the caller). `keep` (epic 7840, sc-7993) is the PiD
    /// `from_ldm` early-stop truncation (`usize::MAX` runs the full schedule).
    pub fn generate_turbo_with_progress(
        &self,
        prompt: &str,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let context = self.text.encode(prompt)?;
        self.heavy
            .render_turbo(&context, opts, decoder, keep, cancel, on_progress)
    }

    /// **Pose-ControlNet on Turbo** (sc-8465, epic 8459 S5). See [`KreaHeavy::render_turbo_control`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turbo_control_with_progress(
        &self,
        prompt: &str,
        branch: &Krea2ControlBranch,
        control_image: &Image,
        control_scale: f32,
        opts: &TurboOptions,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let context = self.text.encode(prompt)?;
        self.heavy.render_turbo_control(
            &context,
            branch,
            control_image,
            control_scale,
            opts,
            cancel,
            on_progress,
        )
    }

    /// Generate one RGB image seeded from a reference `init` image at the given `strength` (img2img,
    /// slice A / sc-8590). Convenience wrapper over [`Self::generate_turbo_img2img_with_progress`].
    pub fn generate_turbo_img2img(
        &self,
        prompt: &str,
        init: &Image,
        strength: f32,
        opts: &TurboOptions,
    ) -> Result<Image> {
        self.generate_turbo_img2img_with_progress(
            prompt,
            init,
            strength,
            opts,
            None,
            &CancelFlag::new(),
            &mut |_| {},
        )
    }

    /// **img2img latent-init on Turbo** (epic 8588 slice A). See [`KreaHeavy::render_turbo_img2img`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turbo_img2img_with_progress(
        &self,
        prompt: &str,
        init: &Image,
        strength: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let context = self.text.encode(prompt)?;
        self.heavy.render_turbo_img2img(
            &context,
            init,
            strength,
            opts,
            decoder,
            cancel,
            on_progress,
        )
    }

    /// Generate one RGB image through the **Raw** classifier-free-guidance path with no cancellation, a
    /// no-op progress sink, and the native VAE decode (no PiD). Convenience wrapper over
    /// [`Self::generate_base_with_progress`].
    pub fn generate_base(
        &self,
        prompt: &str,
        negative_prompt: &str,
        guidance: f32,
        opts: &TurboOptions,
    ) -> Result<Image> {
        self.generate_base_with_progress(
            prompt,
            negative_prompt,
            guidance,
            opts,
            None,
            usize::MAX,
            &CancelFlag::new(),
            &mut |_| {},
        )
    }

    /// Generate one RGB image through the **Raw** classifier-free-guidance path (`krea_2_raw`). See
    /// [`KreaHeavy::render_base`]. The unconditional context is encoded ONLY when `guidance > 0`
    /// (reference `cfg = guidance > 0`); the negative prompt defaults to `""` at the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_base_with_progress(
        &self,
        prompt: &str,
        negative_prompt: &str,
        guidance: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let ctx_pos = self.text.encode(prompt)?;
        let ctx_neg = if krea_uses_cfg(guidance) {
            Some(self.text.encode(negative_prompt)?)
        } else {
            None
        };
        self.heavy.render_base(
            &ctx_pos,
            ctx_neg.as_ref(),
            guidance,
            opts,
            decoder,
            keep,
            cancel,
            on_progress,
        )
    }

    /// Generate one RGB image seeded from a reference `init` at `strength` through the **Raw**
    /// true-CFG path, with no cancellation, a no-op progress sink, and the native VAE decode (no PiD).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_base_img2img(
        &self,
        prompt: &str,
        negative_prompt: &str,
        guidance: f32,
        init: &Image,
        strength: f32,
        opts: &TurboOptions,
    ) -> Result<Image> {
        self.generate_base_img2img_with_progress(
            prompt,
            negative_prompt,
            guidance,
            init,
            strength,
            opts,
            None,
            &CancelFlag::new(),
            &mut |_| {},
        )
    }

    /// **img2img latent-init on the Raw (true-CFG) path** (`krea_2_raw`, epic 8588 slice A / sc-10224).
    /// See [`KreaHeavy::render_base_img2img`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_base_img2img_with_progress(
        &self,
        prompt: &str,
        negative_prompt: &str,
        guidance: f32,
        init: &Image,
        strength: f32,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let ctx_pos = self.text.encode(prompt)?;
        let ctx_neg = if krea_uses_cfg(guidance) {
            Some(self.text.encode(negative_prompt)?)
        } else {
            None
        };
        self.heavy.render_base_img2img(
            &ctx_pos,
            ctx_neg.as_ref(),
            guidance,
            init,
            strength,
            opts,
            decoder,
            cancel,
            on_progress,
        )
    }

    /// Generate one edited RGB image from a source image + an instruction, with no cancellation, a
    /// no-op progress sink, and the native VAE decode. Convenience wrapper over
    /// [`Self::generate_edit_with_progress`] for a single reference.
    pub fn generate_edit(
        &self,
        prompt: &str,
        negative_prompt: &str,
        guidance: f32,
        source: &Image,
        opts: &TurboOptions,
    ) -> Result<Image> {
        self.generate_edit_with_progress(
            prompt,
            negative_prompt,
            guidance,
            &[source],
            opts,
            None,
            &CancelFlag::new(),
            &mut |_| {},
        )
    }

    /// **Kontext-style image edit** on the Krea 2 Raw (true-CFG) path (epic 10871, sc-10876). See
    /// [`KreaHeavy::render_edit`]. The grounded context (`encode_grounded` over ALL `sources`, F-071)
    /// replaces the text-only encode; the unconditional grounded context is built ONLY when
    /// `guidance > 0`, reusing the single shared vision-tower forward (F-073).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_edit_with_progress(
        &self,
        prompt: &str,
        negative_prompt: &str,
        guidance: f32,
        sources: &[&Image],
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if sources.is_empty() {
            return Err(mlx_gen::Error::Msg(
                "krea_2 edit: at least one source image is required".into(),
            ));
        }
        // Ground on ALL sources (scene + person), not just the first (F-071), and run the vision tower
        // ONCE — the grounded context sits in both CFG branches, only the instruction text differs
        // (F-073).
        let gv = self.text.run_vision(sources)?;
        let ctx_pos = self.text.encode_grounded_from_vision(&gv, prompt)?;
        let ctx_neg = if krea_uses_cfg(guidance) {
            Some(
                self.text
                    .encode_grounded_from_vision(&gv, negative_prompt)?,
            )
        } else {
            None
        };
        self.heavy.render_edit(
            &ctx_pos,
            ctx_neg.as_ref(),
            guidance,
            // The KreaPipeline delegator is the Raw-edit (`krea_2_edit`) helper — full-CFG base schedule.
            // The distilled Turbo edit is driven through the `Generator` seam (`generate_impl`), not here.
            false,
            sources,
            opts,
            decoder,
            // The delegator has no `from_ldm` capture resolution — run the whole schedule (σ=0 clean
            // decode). The request-reachable early-stop is wired on the `generate_impl` edit path (F-069).
            usize::MAX,
            cancel,
            on_progress,
        )
    }
}

/// The Turbo flow-match sigma schedule for `steps` (native exponential-mu by default, or a curated
/// scheduler over the same mu). Length `steps + 1`, strictly descending with a trailing `0.0`. Exposed
/// so the caller can resolve a PiD `from_ldm` early-stop capture (sc-7993, via
/// `mlx_gen_pid::flow_capture_for_request`) before building the decoder — the same schedule
/// [`KreaHeavy::render_turbo`] then runs (the build is pure host math).
pub fn turbo_schedule(steps: usize, scheduler: Option<&str>) -> Vec<f32> {
    let native = turbo_sigmas(steps);
    resolve_flow_schedule(scheduler, TURBO_MU as f32, steps, &native)
}

/// The **Raw** flow-match sigma schedule for `steps` at a given resolution: the exponential-mu shift
/// with a resolution-**dynamic** `mu` interpolated in image-token count ([`dynamic_mu`]), unlike the
/// Turbo fixed `mu = 1.15`. Length `steps + 1`, descending with a trailing `0.0`; a curated scheduler
/// (epic 7114) reshapes over the same dynamic mu. Exposed so the caller can resolve a PiD `from_ldm`
/// early-stop capture from the same schedule [`KreaHeavy::render_base`] runs.
pub fn base_schedule(steps: usize, width: u32, height: u32, scheduler: Option<&str>) -> Vec<f32> {
    // Image token count = (W/16)·(H/16) (latent /8 then patch /2) — the reference `x.shape[1]`.
    let seq_len = (width as f64 / 16.0) * (height as f64 / 16.0);
    let mu = dynamic_mu(seq_len);
    let native = krea_sigmas(steps, mu);
    resolve_flow_schedule(scheduler, mu as f32, steps, &native)
}

/// Whether classifier-free guidance (an unconditional branch) is active for Krea 2 (SW-7176).
///
/// Krea's CFG formula `v = v_cond + guidance·(v_cond − v_uncond)` is offset by one from standard
/// CFG, so `guidance == 0.0` is CFG-off (`v = v_cond`, 1-pass baseline / 2-pass PAG), whereas
/// `guidance != 0.0` (including `guidance == 1.0`, `v = 2·v_cond − v_uncond`) runs active true CFG
/// (2-pass baseline / 3-pass CFG + PAG), matching [`gen_core_family::krea_multiphase::phase_uses_cfg`].
pub fn krea_uses_cfg(guidance: f32) -> bool {
    gen_core_family::krea_multiphase::phase_uses_cfg(guidance)
}

/// Krea's classifier-free-guidance velocity combine — the reference `sampling.py:129`
/// `v = v_cond + guidance·(v_cond − v_uncond)`, **NOT** the standard `v_uncond + g·Δ`. Krea's guidance
/// is offset by one: the standard form applies one full step LESS guidance, and at `guidance = 1.0`
/// collapses to exactly `v_cond` (zero effective CFG). Single source of truth so the Raw inference path
/// and the trainer preview (`training::render_sample`) can never drift again (sc-10009). The caller runs
/// this only when [`krea_uses_cfg`] holds (a single conditional forward otherwise).
pub(crate) fn krea_cfg_combine(v_cond: &Array, v_uncond: &Array, guidance: f32) -> Result<Array> {
    let guidance = mlx_gen::resolve_active_chained_pass_guidance(guidance);
    Ok(add(
        v_cond,
        &multiply(&subtract(v_cond, v_uncond)?, scalar(guidance))?,
    )?)
}

/// Perturbed-Attention Guidance velocity combine (`v_base + pag_scale · (v_cond − v_perturbed)`,
/// SW-7176), delegating to the shared [`mlx_gen::gen_core::guidance::pag_apply`] contract.
pub(crate) fn krea_pag_combine(
    v_base: &Array,
    v_cond: &Array,
    v_perturbed: &Array,
    pag_scale: f32,
) -> Result<Array> {
    mlx_gen::gen_core::guidance::pag_apply(
        &mlx_gen::sampler::MlxLatentOps,
        v_base,
        v_cond,
        v_perturbed,
        pag_scale,
    )
    .map_err(Into::into)
}

/// The GPU-validated-safe range for [`gen_core::GenerationRequest::text_style_gain`] — the sc-8596 A/B
/// swept `[0.25, 1.75]` and every point stayed coherent. The engine clamps to this rather than trusting a
/// caller/UI to bound it. Mirrors candle-gen-krea's `TEXT_STYLE_GAIN_RANGE` (sc-11878 Mac parity); the
/// SceneWorks worker also clamps to the same range, so this is defense-in-depth, not the only guard.
const TEXT_STYLE_GAIN_RANGE: (f32, f32) = (0.25, 1.75);

/// SPIKE (sc-8596) — scale each of the stacked Qwen3-VL select-layer taps of a Krea text context
/// `[b, n_tok, num_layers, hidden]` by `weights[i]` along the layer axis (axis 2): a
/// `[1, 1, num_layers, 1]` broadcast multiply applied **before** the DiT's `TextFusionTransformer`
/// aggregates the taps (layerwise-attn → `projector` num_layers→1 → refiner). An "IP-Adapter-LIKE"
/// steering knob on the *text-only* weights — no new model weights. All-ones reproduces the input
/// bit-for-bit; a mis-sized vector is rejected loudly so a bad sweep fails rather than silently
/// broadcasting/truncating. Krea/Qwen-Image-family specific (depends on the multi-tap structure); it does
/// NOT generalize to CLIP/T5 encoders. The candle-gen-krea twin of the same name (sc-11878).
pub fn apply_tap_weights(context: &Array, weights: &[f32]) -> Result<Array> {
    let n = context.shape()[2] as usize;
    if weights.len() != n {
        return Err(mlx_gen::Error::Msg(format!(
            "krea tap reweight: {} weights but the context has {n} select layers",
            weights.len()
        )));
    }
    let w = Array::from_slice(weights, &[1, 1, n as i32, 1]).as_dtype(context.dtype())?;
    Ok(multiply(context, &w)?)
}

/// Map the single "text style" gain scalar `g` to the per-layer tap ramp `w[i] = g + (2−2g)·i/(n−1)`
/// (sc-11878 — the shipped control over the sc-8596 spike mechanism). `g` is clamped to
/// [`TEXT_STYLE_GAIN_RANGE`]. `g = 1` yields all-ones (a no-op); `g > 1` emphasizes the early (low-level)
/// taps (`w[0] = g`, tapering to `w[n−1] = 2−g`), `g < 1` biases the late (semantic) taps. At `g = 1.75`
/// this reproduces the spike's `early_ramp` (1.75→0.25). `n = 1` degenerates to `[g]`. Byte-for-byte the
/// candle-gen-krea `tap_gain_weights` (same clamp, same ramp) so the two backends agree at every `g`.
fn tap_gain_weights(gain: f32, n: usize) -> Vec<f32> {
    let g = gain.clamp(TEXT_STYLE_GAIN_RANGE.0, TEXT_STYLE_GAIN_RANGE.1);
    if n <= 1 {
        return vec![g; n];
    }
    (0..n)
        .map(|i| g + (2.0 - 2.0 * g) * (i as f32) / ((n - 1) as f32))
        .collect()
}

/// Apply the request's optional [`gen_core::GenerationRequest::text_style_gain`] to a freshly-encoded
/// **positive** Krea text context (sc-11878). `None` — or a gain within 1e-4 of 1.0 — returns the context
/// untouched (the no-op fast path), so a plain request pays nothing. The caller encodes the CFG-negative
/// context WITHOUT the gain, so the knob steers only the conditional prediction (matching the sc-8596
/// spike and candle-gen-krea's `maybe_apply_style_gain`). Reached only from the txt2img/img2img encode
/// seam ([`crate::model::Krea::encode_contexts`]); the grounded-edit and pose-control paths do not pass a
/// gain (the worker only wires it through the generic Turbo/Raw entry point).
pub(crate) fn maybe_apply_style_gain(context: Array, gain: Option<f32>) -> Result<Array> {
    match gain {
        Some(g) if (g - 1.0).abs() > 1e-4 => {
            let n = context.shape()[2] as usize;
            apply_tap_weights(&context, &tap_gain_weights(g, n))
        }
        _ => Ok(context),
    }
}

/// Seeded initial Gaussian latent noise `[1, 16, H/8, W/8]` (f32; the VAE's 8× spatial compression).
/// The model layer offsets `seed` per image in a batch, mirroring the reference `seed + i`.
pub(crate) fn init_noise(height: u32, width: u32, seed: u64) -> Result<Array> {
    let (hl, wl) = ((height / 8) as i32, (width / 8) as i32);
    let key = random::key(seed)?;
    Ok(random::normal::<f32>(
        &[1, 16, hl, wl],
        None,
        None,
        Some(&key),
    )?)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn language_only_snapshot_is_admitted_until_the_edit_only_vision_read() {
        let fixture = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &fixture.path().join("text_encoder"),
            crate::model::test_encoder_contract(),
        )
        .unwrap();

        let source = resolve_vision_encoder_source(fixture.path())
            .expect("ordinary text construction must admit a language-valid vision-less snapshot");
        let opened = Cell::new(false);
        let error = read_validated_vision_source::<()>(&source, |_| {
            opened.set(true);
            Err(mlx_gen::Error::Msg(
                "vision payload unexpectedly opened".into(),
            ))
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("vision_config"), "{error}");
        assert!(
            !opened.get(),
            "edit admission must fail before the vision payload loader runs"
        );
    }

    struct DecodeSpy {
        output: Array,
        calls: Cell<usize>,
    }

    impl DecodeSpy {
        fn new(output: Array) -> Self {
            Self {
                output,
                calls: Cell::new(0),
            }
        }
    }

    impl LatentDecoder for DecodeSpy {
        fn input_latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
            Some(&mlx_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE)
        }

        fn decode(&self, _latents: &Array) -> Result<Array> {
            self.calls.set(self.calls.get() + 1);
            Ok(self.output.clone())
        }
    }

    fn legacy_decode_latents(decoder: &dyn LatentDecoder, latents: &Array) -> Image {
        let decoded = decoder
            .decode(latents)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        decoded_to_image(&decoded).unwrap()
    }

    /// SC-18309 N1: compare Krea's exact historical no-override decode expression with the engine
    /// helper now used by every resident/sequential/base/control/edit route. Distinct channel/frame
    /// values make the NCTHW singleton drop and RGB interleave observable. The PiD arm proves an
    /// override still wins and ignores native tile geometry through the trait forwarding default.
    #[test]
    fn decode_engine_keeps_native_and_pid_dispatch_byte_exact() {
        let latents = Array::from_slice(&[0.0f32; 16 * 2 * 3], &[1, 16, 2, 3]);
        let native_output = Array::from_slice(
            &[
                -1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, 1.0, 0.5, 0.0, -0.5, -1.0, -0.25, -0.75, -0.25,
                0.25, 0.75, -1.0, 1.0,
            ],
            &[1, 3, 1, 2, 3],
        );
        let legacy = DecodeSpy::new(native_output.clone());
        let expected = legacy_decode_latents(&legacy, &latents);
        let native = DecodeSpy::new(native_output);
        let cancel = CancelFlag::new();
        let got = decode_latents_via_seam(&native, None, &latents, None, &cancel).unwrap();
        assert_eq!(got, expected);
        assert_eq!(native.calls.get(), 1);

        let native = DecodeSpy::new(Array::zeros::<f32>(&[1, 3, 1, 2, 3]).unwrap());
        let pid_output = Array::from_slice(&vec![1.0f32; 3 * 4 * 5], &[1, 3, 4, 5]);
        let legacy_pid = DecodeSpy::new(pid_output.clone());
        let expected_pid = legacy_decode_latents(&legacy_pid, &latents);
        let pid = DecodeSpy::new(pid_output);
        let cfg = TilingConfig::spatial_only(16, 4);
        let got =
            decode_latents_via_seam(&native, Some(&pid), &latents, Some(&cfg), &cancel).unwrap();
        assert_eq!(got, expected_pid);
        assert_eq!(native.calls.get(), 0);
        assert_eq!(pid.calls.get(), 1);
    }

    struct PidOverrideSpy;

    impl LatentDecoder for PidOverrideSpy {
        fn input_latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
            Some(&mlx_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE)
        }

        fn decode(&self, latents: &Array) -> Result<Array> {
            Ok(latents.clone())
        }

        fn is_pid_override(&self) -> bool {
            true
        }
    }

    #[test]
    fn turbo_options_decode_tiling_qualifies_native_and_pid_domains_and_rejects_out_of_domain() {
        let base_opts = |memory| TurboOptions {
            width: 1024,
            height: 1024,
            steps: 1,
            seed: 0,
            sampler: None,
            scheduler: None,
            transformer_window_size: None,
            memory,
            provider_id: crate::KREA_2_TURBO_ID,
        };
        let off = base_opts(mlx_gen::gen_core::GenerationMemory::default());
        assert!(off.decode_tiling(false).unwrap().is_none());
        assert!(off.decode_tiling(true).unwrap().is_none());

        let native_cfg = mlx_gen::gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(crate::memory_strategy::DECODE_TILE_EDGE),
            decode_overlap: Some(crate::memory_strategy::DECODE_OVERLAP),
            ..Default::default()
        };
        let native_opts = base_opts(native_cfg);
        let native_spy = DecodeSpy::new(Array::zeros::<f32>(&[1, 3, 1, 2, 2]).unwrap());
        let pid_spy = PidOverrideSpy;
        assert!(!LatentDecoder::is_pid_override(&native_spy));
        assert!(LatentDecoder::is_pid_override(&pid_spy));

        let native_tiling = native_opts
            .decode_tiling(
                Some(&native_spy as &dyn LatentDecoder).is_some_and(LatentDecoder::is_pid_override),
            )
            .unwrap()
            .unwrap();
        let native_spatial = native_tiling.spatial.expect("spatial tiling");
        assert_eq!(
            native_spatial.tile_px,
            crate::memory_strategy::DECODE_TILE_EDGE as i32
        );
        assert_eq!(
            native_spatial.overlap_px,
            crate::memory_strategy::DECODE_OVERLAP as i32
        );
        assert!(native_tiling.temporal.is_none());
        assert!(matches!(
            native_opts.decode_tiling(
                Some(&pid_spy as &dyn LatentDecoder).is_some_and(LatentDecoder::is_pid_override),
            ),
            Err(Error::Unsupported(_))
        ));

        let pid_edge = mlx_gen_pid::DecodeRoutes::pid_edges()[0];
        let pid_overlap = mlx_gen_pid::DecodeRoutes::pid_overlap();
        let pid_opts = base_opts(mlx_gen::gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(pid_edge),
            decode_overlap: Some(pid_overlap),
            ..Default::default()
        });
        let pid_tiling = pid_opts
            .decode_tiling(
                Some(&pid_spy as &dyn LatentDecoder).is_some_and(LatentDecoder::is_pid_override),
            )
            .unwrap()
            .unwrap();
        let pid_spatial = pid_tiling.spatial.expect("spatial tiling");
        assert_eq!(pid_spatial.tile_px, pid_edge as i32);
        assert_eq!(pid_spatial.overlap_px, pid_overlap as i32);
        assert!(pid_tiling.temporal.is_none());
        assert!(matches!(
            pid_opts.decode_tiling(
                Some(&native_spy as &dyn LatentDecoder).is_some_and(LatentDecoder::is_pid_override),
            ),
            Err(Error::Unsupported(_))
        ));

        for (pid_override, edge, overlap) in [
            (false, Some(384), Some(64)),
            (false, Some(512), Some(32)),
            (false, None, Some(64)),
            (false, Some(512), None),
            (true, Some(1536), Some(256)),
            (true, Some(2048), Some(128)),
        ] {
            let bad = base_opts(mlx_gen::gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: edge,
                decode_overlap: overlap,
                ..Default::default()
            });
            assert!(
                matches!(bad.decode_tiling(pid_override), Err(Error::Unsupported(_))),
                "out-of-domain decode tiling (pid={pid_override}, edge={edge:?}, overlap={overlap:?}) must refuse"
            );
        }
    }

    fn zero_velocity(x: &Array, _sigma: f32) -> Result<Array> {
        Ok(Array::zeros::<f32>(x.shape())?)
    }

    #[test]
    fn public_snapshot_text_phase_rejects_the_wrong_encoder_before_tokenizer_open() {
        let fixture = tempfile::tempdir().unwrap();
        let contract = crate::model::test_encoder_contract();
        gen_core_testkit::write_encoder_contract_fixture(
            &fixture.path().join("text_encoder"),
            mlx_gen::gen_core::EncoderContract {
                hidden_size: contract.hidden_size + 1,
                ..contract
            },
        )
        .unwrap();

        let error = KreaText::from_snapshot(fixture.path())
            .err()
            .expect("an incompatible public snapshot must fail before loading the tokenizer")
            .to_string();
        assert!(error.contains("field hidden_size"), "{error}");
        assert!(!error.contains("tokenizer"), "{error}");
    }

    #[test]
    fn edit_vision_contract_rejects_missing_and_wrong_visual_surface_at_admission() {
        let vision_contract = crate::model::test_vision_encoder_contract();
        let mut headers = vision_contract
            .expected_headers()
            .unwrap()
            .into_iter()
            .map(|(name, shape)| mlx_gen::gen_core::SafetensorsTensorHeader {
                data_bytes: shape.iter().product::<usize>() as u64 * 2,
                name,
                dtype: mlx_gen::gen_core::weightsmeta::Dtype::F16,
                shape,
            })
            .collect::<Vec<_>>();
        headers.remove(0);
        let error = vision_contract
            .validate_tensor_headers(&headers, std::path::Path::new("missing-visual"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("visual.patch_embed.proj.weight"), "{error}");

        let missing = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &missing.path().join("text_encoder"),
            crate::model::test_encoder_contract(),
        )
        .unwrap();
        let language_contract = crate::model::test_encoder_contract();
        let source = language_contract
            .validate_source(&WeightsSource::Dir(missing.path().join("text_encoder")))
            .unwrap();
        let error = source
            .validate_vision(&vision_contract, &language_contract)
            .unwrap_err()
            .to_string();
        assert!(error.contains("vision_config"), "{error}");

        let wrong = tempfile::tempdir().unwrap();
        let component = wrong.path().join("text_encoder");
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &component,
            language_contract,
            vision_contract,
        )
        .unwrap();
        let config_path = component.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["vision_config"]["out_hidden_size"] =
            serde_json::json!(language_contract.hidden_size + 1);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let source = language_contract
            .validate_source(&WeightsSource::Dir(component))
            .unwrap();
        let error = source
            .validate_vision(&vision_contract, &language_contract)
            .unwrap_err()
            .to_string();
        assert!(error.contains("out_hidden_size"), "{error}");
    }

    /// sc-22738 (coordinator decision): both render-side faults fire at their phase's EXIT — the
    /// Denoise fault after the sampler produced the latent, the Decode fault after the VAE produced
    /// the image — the FLUX/Chroma/Qwen convention (the retired Chroma crate evals
    /// `final_latents` then faults; `mlx-gen-flux/src/model.rs` force-evals its lazy decode then
    /// faults). `decode_latents` is the one denoise-exit/decode-exit pair for the
    /// t2i/img2img/edit/multi-phase routes; the pose-control route decodes through
    /// `decode_latents_with_tiling` directly and carries its own pair.
    #[test]
    fn both_render_faults_fire_at_their_phase_exit_on_every_route() {
        let source = include_str!("pipeline.rs");
        for (route, start, end) in [
            (
                "base routes",
                "    pub(crate) fn decode_latents(\n",
                "    /// Decode through the shared trait seam.",
            ),
            (
                "pose control",
                "    pub fn render_control_from(",
                "    /// **img2img latent-init Turbo render**",
            ),
        ] {
            let body = source
                .split_once(start)
                .unwrap_or_else(|| panic!("missing {route} start"))
                .1
                .split_once(end)
                .unwrap_or_else(|| panic!("missing {route} end"))
                .0;
            let denoise = body
                .find("denoise_exit_fault(")
                .unwrap_or_else(|| panic!("{route} has no Denoise exit fault"));
            let decode = body
                .find("self.decode_latents_with_tiling(")
                .unwrap_or_else(|| panic!("{route} has no decode call"));
            let decode_fault = body
                .find("decode_exit_fault(")
                .unwrap_or_else(|| panic!("{route} has no Decode exit fault"));
            assert!(
                denoise < decode,
                "{route}: the Denoise fault must precede the VAE decode"
            );
            assert!(
                decode < decode_fault,
                "{route}: the Decode fault must FOLLOW the VAE decode, not precede it"
            );
        }
        // The pose-control route's Denoise fault must also FOLLOW its own sampler.
        let control = source
            .split_once("    pub fn render_control_from(")
            .expect("render_control_from")
            .1
            .split_once("    /// **img2img latent-init Turbo render**")
            .expect("render_control_from end")
            .0;
        assert!(
            control
                .find(concat!("run_krea_sampler", "("))
                .expect("sampler")
                < control.find("denoise_exit_fault(").expect("denoise exit"),
            "pose control: the Denoise fault must FOLLOW the sampler, not precede it"
        );
    }

    #[test]
    fn planned_turbo_prepares_reference_and_records_actual_phase_exits() {
        let (_, body) = include_str!("pipeline.rs")
            .split_once("    pub(crate) fn render_turbo_planned(")
            .expect("planned Turbo production route");
        let (body, _) = body.split_once("\n    }\n").expect("function end");
        let offset = |token: &str| {
            body.find(token)
                .unwrap_or_else(|| panic!("missing {token}"))
        };
        let active = offset("if denoise {");
        assert!(offset("let denoise = run.plan().executed_steps() > 0;") < active);
        let zero = offset("else if let Some(clean) = &clean");
        let end_conditioning = offset("run.end_conditioning()");
        assert!(offset("self.prepare_img2img(") < active);
        assert!(offset("self.prepare_t2i(") < active);
        for prepared in [
            "exec_policy::materialize_all(",
            "prep.prep_pos",
            "prep.prep_neg",
            ".chain(clean.iter())",
        ] {
            assert!((active..zero).contains(&offset(prepared)));
        }
        assert!((zero..end_conditioning).contains(&offset("exec_policy::materialize(clean)")));
        let run_images = offset("run.images(");
        let identity = offset("if !denoise {\n                    return Ok(initial);");
        let sample = offset("self.denoise_turbo_from(");
        assert!(end_conditioning < run_images);
        assert!(run_images < identity && identity < sample);
        assert!(sample < offset("denoise_exit_fault("));
        assert!(offset("self.decode_latents_with_tiling(") < offset("decode_exit_fault("));
    }

    /// sc-22738: every non-control route reaches the exit pair, because each one calls the sampler
    /// and then hands the produced latent straight to `decode_latents` — nothing between them.
    #[test]
    fn every_sampler_route_hands_its_latent_to_the_exit_pair() {
        let source = include_str!("pipeline.rs");
        for route in [
            "    pub fn render_turbo_from(",
            "    pub fn render_turbo_img2img_from(",
            "    pub fn render_base_from(",
            "    pub fn render_base_img2img_from(",
            "    pub fn render_edit_from(",
            "    pub fn render_multiphase(",
        ] {
            let body = source
                .split_once(route)
                .unwrap_or_else(|| panic!("missing {route}"))
                .1
                .split_once("\n    }\n")
                .expect("function end")
                .0;
            let decode = body
                .find("self.decode_latents(")
                .unwrap_or_else(|| panic!("{route} must decode through `decode_latents`"));
            // Split literals: `every_krea_sampler_site_flows_through_preview_wrapper` pins the exact
            // occurrence count of the sampler call in this file, so these probes must not add to it.
            let sampler = concat!("run_krea_sampler", "(");
            let phase = concat!("Self::denoise_phase_from", "(");
            let turbo = concat!("self.denoise_turbo_from", "(");
            assert!(
                [sampler, phase, turbo]
                    .iter()
                    .any(|seam| body[..decode].contains(seam)),
                "{route} must denoise before it reaches the exit pair"
            );
        }
    }

    /// sc-22738: the denoise exit helper materializes the produced latent before it raises the fault,
    /// so the adapter reads a real allocation. The `eval` is armed-only (flux's guarded force-eval),
    /// so an ordinary render keeps its laziness untouched.
    #[test]
    fn the_denoise_exit_fault_evaluates_the_latent_before_refusing() {
        let source = include_str!("pipeline.rs");
        let body = source
            .split_once("fn denoise_exit_fault(")
            .expect("denoise_exit_fault")
            .1
            .split_once("\n}\n")
            .expect("function end")
            .0;
        let armed = body
            .find("calibration_fault_armed(")
            .expect("armed-only guard");
        let eval = body
            .find("exec_policy::materialize(lat)")
            .expect("latent materialization");
        let fault = body
            .rfind("calibration_fault_for_memory(")
            .expect("the fault itself");
        assert!(armed < eval, "the eval must be gated on an armed fault");
        assert!(
            eval < fault,
            "the latent must be evaluated before the fault"
        );
    }

    #[test]
    fn every_cfg_route_delegates_to_its_executable_velocity_seam() {
        let source = include_str!("pipeline.rs");
        let cases = [
            (
                "base t2i",
                "    pub fn render_base_from(",
                "    fn denoise_phase_from(",
                "Self::base_t2i_velocity_budgeted(",
            ),
            (
                "multi-phase CFG",
                "    fn denoise_phase_from(",
                "    pub fn prepare_multiphase(",
                "Self::multiphase_velocity_budgeted(",
            ),
            (
                "base img2img",
                "    pub fn render_base_img2img_from(",
                "    pub fn render_edit(",
                "Self::base_img2img_velocity_budgeted(",
            ),
            (
                "edit",
                "    pub fn render_edit_from(",
                "    fn decode_latents(",
                "Self::edit_velocity_budgeted(",
            ),
        ];

        for (route, start, end, seam) in cases {
            let body = source
                .split_once(start)
                .unwrap_or_else(|| panic!("missing {route} start"))
                .1
                .split_once(end)
                .unwrap_or_else(|| panic!("missing {route} end"))
                .0;
            assert_eq!(
                body.matches(seam).count(),
                1,
                "{route} must call its tested velocity seam exactly once"
            );
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn all_four_velocity_seams_execute_cfg_and_non_cfg_in_resident_and_windowed_modes() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let materializations = Arc::new(AtomicUsize::new(0));
        let dit =
            crate::transformer::executable_test_fixture(Arc::clone(&materializations)).unwrap();
        let latent = Array::from_slice(
            &(0..64)
                .map(|index| index as f32 * 0.01 - 0.3)
                .collect::<Vec<_>>(),
            &[1, 16, 2, 2],
        );
        let timestep = Array::from_slice(&[0.37_f32], &[1]);
        let positive_context = Array::from_slice(
            &(0..16)
                .map(|index| index as f32 * 0.025 - 0.2)
                .collect::<Vec<_>>(),
            &[1, 2, 1, 8],
        );
        let negative_context = Array::from_slice(
            &(0..8)
                .map(|index| 0.4 - index as f32 * 0.03)
                .collect::<Vec<_>>(),
            &[1, 1, 1, 8],
        );
        let t2i_plan = |with_negative: bool| -> Result<T2iPlan> {
            Ok(T2iPlan {
                sigmas: None,
                guidance: 0.0,
                pag: None,
                nag: None,
                prep_pos: dit.prepare(&positive_context, None, &latent)?,
                prep_neg: with_negative
                    .then(|| dit.prepare(&negative_context, None, &latent))
                    .transpose()?,
            })
        };
        let cfg_t2i = t2i_plan(true).unwrap();
        let plain_t2i = t2i_plan(false).unwrap();
        let cfg_img2img = Img2ImgPlan {
            denoise: cfg_t2i.clone(),
            clean: latent.clone(),
        };
        let plain_img2img = Img2ImgPlan {
            denoise: plain_t2i.clone(),
            clean: latent.clone(),
        };
        let reference = Array::from_slice(
            &(0..64)
                .map(|index| 0.15 - index as f32 * 0.004)
                .collect::<Vec<_>>(),
            &[1, 16, 2, 2],
        );
        let cfg_edit = EditPlan {
            sigmas: None,
            pag: None,
            nag: None,
            prep_pos: dit
                .prepare_edit(
                    &positive_context,
                    None,
                    &latent,
                    std::slice::from_ref(&reference),
                )
                .unwrap(),
            prep_neg: Some(
                dit.prepare_edit(
                    &negative_context,
                    None,
                    &latent,
                    std::slice::from_ref(&reference),
                )
                .unwrap(),
            ),
            source_latent: reference.clone(),
        };
        let plain_edit = EditPlan {
            sigmas: None,
            pag: None,
            nag: None,
            prep_pos: dit
                .prepare_edit(
                    &positive_context,
                    None,
                    &latent,
                    std::slice::from_ref(&reference),
                )
                .unwrap(),
            prep_neg: None,
            source_latent: reference,
        };
        let expected_positive = dit
            .forward_prepared_windowed(&latent, &timestep, &cfg_t2i.prep_pos, None)
            .unwrap();
        let expected_negative = dit
            .forward_prepared_windowed(&latent, &timestep, cfg_t2i.prep_neg.as_ref().unwrap(), None)
            .unwrap();
        let guidance = 0.75;
        let expected_cfg =
            krea_cfg_combine(&expected_positive, &expected_negative, guidance).unwrap();
        let expected_edit_positive = dit
            .forward_prepared_edit_windowed(&latent, &timestep, &cfg_edit.prep_pos, None)
            .unwrap();
        let expected_edit_negative = dit
            .forward_prepared_edit_windowed(
                &latent,
                &timestep,
                cfg_edit.prep_neg.as_ref().unwrap(),
                None,
            )
            .unwrap();
        let expected_edit_cfg =
            krea_cfg_combine(&expected_edit_positive, &expected_edit_negative, guidance).unwrap();
        let cancel = CancelFlag::new();
        let window = dit.block_window(Some(1), &cancel).unwrap();

        macro_rules! assert_route {
            ($label:literal, $expected:expr, $resident:expr, $windowed:expr) => {{
                materializations.store(0, Ordering::Relaxed);
                let resident = $resident.unwrap();
                mlx_rs::transforms::eval([&resident, $expected]).unwrap();
                assert_eq!(
                    resident.as_slice::<f32>(),
                    $expected.as_slice::<f32>(),
                    "{} resident parity",
                    $label
                );
                assert_eq!(materializations.load(Ordering::Relaxed), 0);

                materializations.store(0, Ordering::Relaxed);
                let windowed = $windowed.unwrap();
                mlx_rs::transforms::eval([&windowed, $expected]).unwrap();
                assert_eq!(
                    windowed.as_slice::<f32>(),
                    $expected.as_slice::<f32>(),
                    "{} windowed parity",
                    $label
                );
                assert_eq!(
                    materializations.load(Ordering::Relaxed),
                    dit.num_blocks(),
                    "{} must materialize every block exactly once",
                    $label
                );
            }};
        }

        assert_route!(
            "base t2i CFG",
            &expected_cfg,
            KreaHeavy::base_t2i_velocity(&dit, &latent, &timestep, &cfg_t2i, guidance, None),
            KreaHeavy::base_t2i_velocity(&dit, &latent, &timestep, &cfg_t2i, guidance, window)
        );
        assert_route!(
            "base t2i non-CFG",
            &expected_positive,
            KreaHeavy::base_t2i_velocity(&dit, &latent, &timestep, &plain_t2i, guidance, None),
            KreaHeavy::base_t2i_velocity(&dit, &latent, &timestep, &plain_t2i, guidance, window)
        );
        assert_route!(
            "multi-phase CFG",
            &expected_cfg,
            KreaHeavy::multiphase_velocity(&dit, &latent, &timestep, &cfg_t2i, guidance, None),
            KreaHeavy::multiphase_velocity(&dit, &latent, &timestep, &cfg_t2i, guidance, window)
        );
        assert_route!(
            "multi-phase non-CFG",
            &expected_positive,
            KreaHeavy::multiphase_velocity(&dit, &latent, &timestep, &plain_t2i, 0.0, None),
            KreaHeavy::multiphase_velocity(&dit, &latent, &timestep, &plain_t2i, 0.0, window)
        );
        assert_route!(
            "base img2img CFG",
            &expected_cfg,
            KreaHeavy::base_img2img_velocity(
                &dit,
                &latent,
                &timestep,
                &cfg_img2img,
                guidance,
                None
            ),
            KreaHeavy::base_img2img_velocity(
                &dit,
                &latent,
                &timestep,
                &cfg_img2img,
                guidance,
                window
            )
        );
        assert_route!(
            "base img2img non-CFG",
            &expected_positive,
            KreaHeavy::base_img2img_velocity(
                &dit,
                &latent,
                &timestep,
                &plain_img2img,
                guidance,
                None
            ),
            KreaHeavy::base_img2img_velocity(
                &dit,
                &latent,
                &timestep,
                &plain_img2img,
                guidance,
                window
            )
        );
        assert_route!(
            "edit CFG",
            &expected_edit_cfg,
            KreaHeavy::edit_velocity(&dit, &latent, &timestep, &cfg_edit, guidance, None),
            KreaHeavy::edit_velocity(&dit, &latent, &timestep, &cfg_edit, guidance, window)
        );
        assert_route!(
            "edit non-CFG",
            &expected_edit_positive,
            KreaHeavy::edit_velocity(&dit, &latent, &timestep, &plain_edit, guidance, None),
            KreaHeavy::edit_velocity(&dit, &latent, &timestep, &plain_edit, guidance, window)
        );

        let pag_layers = [1_u32];
        let pag_step = Some(PagStep {
            scale: 1.5,
            layers: &pag_layers,
        });
        let (cond_pag, pert_pag) = dit
            .forward_prepared_pag_pair_windowed_budgeted(
                &latent,
                &timestep,
                &plain_t2i.prep_pos,
                &pag_layers,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
            .unwrap();
        let expected_t2i_pag_2pass =
            krea_pag_combine(&cond_pag, &cond_pag, &pert_pag, 1.5).unwrap();
        let expected_t2i_pag_3pass =
            krea_pag_combine(&expected_cfg, &expected_positive, &pert_pag, 1.5).unwrap();
        let (edit_cond_pag, edit_pert_pag) = dit
            .forward_prepared_edit_pag_pair_windowed_budgeted(
                &latent,
                &timestep,
                &plain_edit.prep_pos,
                &pag_layers,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
            .unwrap();
        let expected_edit_pag_2pass =
            krea_pag_combine(&edit_cond_pag, &edit_cond_pag, &edit_pert_pag, 1.5).unwrap();
        let expected_edit_pag_3pass = krea_pag_combine(
            &expected_edit_cfg,
            &expected_edit_positive,
            &edit_pert_pag,
            1.5,
        )
        .unwrap();
        let expected_cfg_one =
            krea_cfg_combine(&expected_positive, &expected_negative, 1.0).unwrap();
        let expected_t2i_pag_3pass_one =
            krea_pag_combine(&expected_cfg_one, &expected_positive, &pert_pag, 1.5).unwrap();
        let expected_edit_cfg_one =
            krea_cfg_combine(&expected_edit_positive, &expected_edit_negative, 1.0).unwrap();
        let expected_edit_pag_3pass_one = krea_pag_combine(
            &expected_edit_cfg_one,
            &expected_edit_positive,
            &edit_pert_pag,
            1.5,
        )
        .unwrap();
        assert_route!(
            "base t2i 2-pass PAG",
            &expected_t2i_pag_2pass,
            KreaHeavy::base_t2i_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_t2i,
                0.0,
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::base_t2i_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_t2i,
                0.0,
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );
        assert_route!(
            "multi-phase 2-pass PAG (g=0.0)",
            &expected_t2i_pag_2pass,
            KreaHeavy::multiphase_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                &phase_arguments_for_test(0.0),
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::multiphase_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                &phase_arguments_for_test(0.0),
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );
        assert_route!(
            "base t2i 3-pass CFG+PAG",
            &expected_t2i_pag_3pass,
            KreaHeavy::base_t2i_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                guidance,
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::base_t2i_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                guidance,
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );
        assert_route!(
            "multi-phase 3-pass CFG+PAG (g=1.0)",
            &expected_t2i_pag_3pass_one,
            KreaHeavy::multiphase_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                &phase_arguments_for_test(1.0),
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::multiphase_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                &phase_arguments_for_test(1.0),
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );
        assert_route!(
            "edit 2-pass PAG",
            &expected_edit_pag_2pass,
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_edit,
                0.0,
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_edit,
                0.0,
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );
        assert_route!(
            "edit 3-pass CFG+PAG",
            &expected_edit_pag_3pass,
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_edit,
                guidance,
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_edit,
                guidance,
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );
        assert_route!(
            "edit 3-pass CFG+PAG (g=1.0)",
            &expected_edit_pag_3pass_one,
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_edit,
                1.0,
                pag_step,
                None,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            ),
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_edit,
                1.0,
                pag_step,
                window,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
            )
        );

        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let bounded_attention = || {
            mlx_gen::attention::AttentionPlan::budgeted(
                mlx_gen::attention::AttentionBudget::from_score_elements(1, false),
            )
            .with_cancel(&cancelled)
        };
        macro_rules! assert_bounded_route_cancels {
            ($label:literal, $route:expr) => {
                assert!(
                    matches!($route, Err(mlx_gen::Error::Canceled)),
                    "{} must propagate the request-scoped bounded-attention cancellation boundary",
                    $label
                );
            };
        }

        assert_bounded_route_cancels!(
            "base t2i CFG",
            KreaHeavy::base_t2i_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                guidance,
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "base t2i non-CFG",
            KreaHeavy::base_t2i_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_t2i,
                guidance,
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "multi-phase CFG",
            KreaHeavy::multiphase_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_t2i,
                &phase_arguments_for_test(guidance),
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "multi-phase non-CFG",
            KreaHeavy::multiphase_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_t2i,
                &phase_arguments_for_test(0.0),
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "base img2img CFG",
            KreaHeavy::base_img2img_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_img2img,
                guidance,
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "base img2img non-CFG",
            KreaHeavy::base_img2img_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_img2img,
                guidance,
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "edit CFG",
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &cfg_edit,
                guidance,
                None,
                None,
                bounded_attention(),
            )
        );
        assert_bounded_route_cancels!(
            "edit non-CFG",
            KreaHeavy::edit_velocity_budgeted(
                &dit,
                &latent,
                &timestep,
                &plain_edit,
                guidance,
                None,
                None,
                bounded_attention(),
            )
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED pipeline::tests::all_four_velocity_seams_execute_cfg_and_non_cfg_in_resident_and_windowed_modes");
    }

    #[test]
    fn active_preview_emits_one_numbered_frame_per_euler_step() {
        let sigmas = [1.0_f32, 0.7, 0.3, 0.0];
        let frames = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&frames);
        let sink = PreviewSink::new(move |frame| captured.lock().unwrap().push(frame));
        let previews = KreaPreview::new(&sink, &sigmas);
        let latent = Array::zeros::<f32>(&[1, 16, 2, 2]).unwrap();

        run_krea_sampler(
            None,
            &sigmas,
            latent,
            7,
            None,
            &CancelFlag::new(),
            &previews,
            &mut |_| {},
            zero_velocity,
        )
        .unwrap();

        let frames = frames.lock().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(
            frames
                .iter()
                .map(|frame| (frame.current, frame.total))
                .collect::<Vec<_>>(),
            [(1, 3), (2, 3), (3, 3)]
        );
        assert!(frames
            .iter()
            .all(|frame| (frame.image.width, frame.image.height) == (2, 2)));
    }

    #[test]
    fn active_preview_deduplicates_multieval_heun_steps() {
        let sigmas = [1.0_f32, 0.7, 0.3, 0.0];
        let frames = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&frames);
        let sink = PreviewSink::new(move |frame| captured.lock().unwrap().push(frame));
        let previews = KreaPreview::new(&sink, &sigmas);

        run_krea_sampler(
            Some("heun"),
            &sigmas,
            Array::zeros::<f32>(&[1, 16, 2, 2]).unwrap(),
            7,
            None,
            &CancelFlag::new(),
            &previews,
            &mut |_| {},
            zero_velocity,
        )
        .unwrap();

        let frames = frames.lock().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames.last().map(|frame| frame.current), Some(3));
        assert!(frames.iter().all(|frame| frame.total == 3));
    }

    #[test]
    fn multiphase_preview_keeps_one_global_counter_across_slices() {
        let full = [1.0_f32, 0.75, 0.5, 0.25, 0.0];
        let frames = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&frames);
        let sink = PreviewSink::new(move |frame| captured.lock().unwrap().push(frame));
        let previews = KreaPreview::new(&sink, &full);
        let cancel = CancelFlag::new();
        let latent = Array::zeros::<f32>(&[1, 16, 2, 2]).unwrap();
        let latent = run_krea_sampler(
            None,
            &full[..=2],
            latent,
            7,
            None,
            &cancel,
            &previews,
            &mut |_| {},
            zero_velocity,
        )
        .unwrap();
        run_krea_sampler(
            None,
            &full[2..],
            latent,
            7,
            None,
            &cancel,
            &previews,
            &mut |_| {},
            zero_velocity,
        )
        .unwrap();

        let frames = frames.lock().unwrap();
        assert_eq!(
            frames
                .iter()
                .map(|frame| (frame.current, frame.total))
                .collect::<Vec<_>>(),
            [(1, 4), (2, 4), (3, 4), (4, 4)]
        );
    }

    #[test]
    fn inert_preview_preserves_fixed_seed_sampler_bytes() {
        let sigmas = [1.0_f32, 0.6, 0.0];
        let seed = 42;
        let direct = run_flow_sampler(
            SamplerRun {
                sampler_name: None,
                sigmas: &sigmas,
                seed,
                cancel: &CancelFlag::new(),
                on_progress: &mut |_| {},
            },
            TimestepConvention::Sigma,
            init_noise(16, 16, seed).unwrap(),
            zero_velocity,
        )
        .unwrap();
        let sink = PreviewSink::default();
        let previews = KreaPreview::new(&sink, &sigmas);
        let wrapped = run_krea_sampler(
            None,
            &sigmas,
            init_noise(16, 16, seed).unwrap(),
            seed,
            None,
            &CancelFlag::new(),
            &previews,
            &mut |_| {},
            zero_velocity,
        )
        .unwrap();
        assert_eq!(direct.as_slice::<f32>(), wrapped.as_slice::<f32>());
        assert_eq!(previews.counter.next(&sigmas, sigmas[0]), Some(1));
    }

    #[test]
    fn every_krea_sampler_site_flows_through_preview_wrapper() {
        let source = include_str!("pipeline.rs");
        assert_eq!(
            source.matches("run_flow_sampler(").count(),
            3,
            "only the wrapper and inert identity oracle may call the raw sampler (plus this literal)"
        );
        assert_eq!(
            source.matches("run_krea_sampler(").count(),
            12,
            "six production sites, five weight-free test calls, and this literal"
        );
    }

    /// The Krea CFG combine is the reference `cond + g·(cond − uncond)`, not the standard
    /// `uncond + g·Δ`. With cond = 2, uncond = 1 (Δ = 1): g = 1 → 3 (the standard form would give 2 —
    /// exactly `cond` — which is why the default `sample_guidance_scale = 1.0` washed previews out); a
    /// larger g pushes further from cond, away from uncond.
    #[test]
    fn cfg_combine_is_reference_offset_by_one() {
        let cond = Array::from_slice(&[2.0f32], &[1]);
        let uncond = Array::from_slice(&[1.0f32], &[1]);
        for (g, want) in [(1.0f32, 3.0f32), (3.5, 5.5), (0.0, 2.0)] {
            let v = krea_cfg_combine(&cond, &uncond, g).unwrap();
            assert!(
                (v.item::<f32>() - want).abs() < 1e-5,
                "g={g}: got {}, want {want}",
                v.item::<f32>()
            );
        }
    }

    /// SPIKE (sc-8596): all-ones tap weights are an identity reweight (byte-exact), and a per-layer
    /// scalar scales exactly its select-layer slice along axis 2 (a `[1,1,num_layers,1]` broadcast).
    #[test]
    fn apply_tap_weights_scales_layer_axis() {
        // context [b=1, n_tok=2, num_layers=3, hidden=2], all ones.
        let ctx = Array::ones::<f32>(&[1, 2, 3, 2]).unwrap();

        // Identity: all-ones weights reproduce the input.
        let id = apply_tap_weights(&ctx, &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(id.as_slice::<f32>(), ctx.as_slice::<f32>());

        // Per-layer scale: layer 0 → 2, layer 1 → 0, layer 2 → 0.5, along axis 2 only. Row-major layout
        // is [b, n_tok, layer, hidden]; for all-ones input each element equals its layer's weight.
        let out = apply_tap_weights(&ctx, &[2.0, 0.0, 0.5]).unwrap();
        let v = out.as_slice::<f32>();
        // Two n_tok rows, each: layer0 (2 elems) | layer1 (2) | layer2 (2).
        let want = [2.0, 2.0, 0.0, 0.0, 0.5, 0.5, 2.0, 2.0, 0.0, 0.0, 0.5, 0.5];
        assert_eq!(v.len(), want.len());
        for (got, w) in v.iter().zip(want.iter()) {
            assert!((got - w).abs() < 1e-6, "got {got}, want {w}");
        }
    }

    /// sc-11878: the single "text style" gain scalar maps to the validated tap ramp — g=1 is a no-op
    /// (all ones), g=1.75 reproduces the spike's early_ramp (1.75→0.25), and out-of-range clamps.
    /// Byte-identical mapping to candle-gen-krea's `tap_gain_weights`.
    #[test]
    fn tap_gain_weights_maps_scalar_to_ramp() {
        // g = 1 → all ones (no-op).
        assert_eq!(tap_gain_weights(1.0, 12), vec![1.0; 12]);

        // g = 1.75 → linear ramp 1.75 → 0.25 across 12 taps (the spike's early_ramp).
        let w = tap_gain_weights(1.75, 12);
        assert!((w[0] - 1.75).abs() < 1e-6);
        assert!((w[11] - 0.25).abs() < 1e-6);
        // Monotonically decreasing, symmetric about 1.0 at the midpoint.
        assert!(w.windows(2).all(|p| p[0] > p[1]));
        assert!((w[0] + w[11] - 2.0).abs() < 1e-6);

        // g = 0.5 → mirror ramp 0.5 → 1.5 (late emphasis).
        let lo = tap_gain_weights(0.5, 12);
        assert!((lo[0] - 0.5).abs() < 1e-6);
        assert!((lo[11] - 1.5).abs() < 1e-6);

        // Clamp: 3.0 → 1.75, 0.0 → 0.25.
        assert!((tap_gain_weights(3.0, 12)[0] - 1.75).abs() < 1e-6);
        assert!((tap_gain_weights(0.0, 12)[0] - 0.25).abs() < 1e-6);

        // Degenerate n.
        assert_eq!(tap_gain_weights(1.5, 1), vec![1.5]);
    }

    /// `maybe_apply_style_gain` is a no-op for `None` and for a gain within 1e-4 of 1.0, and reweights
    /// otherwise (byte-identical to the explicit `apply_tap_weights` with the mapped ramp).
    #[test]
    fn maybe_apply_style_gain_noop_and_apply() {
        let ctx = Array::ones::<f32>(&[1, 2, 12, 4]).unwrap();

        // None → untouched.
        assert_eq!(
            maybe_apply_style_gain(ctx.clone(), None)
                .unwrap()
                .as_slice::<f32>(),
            ctx.as_slice::<f32>()
        );

        // g ≈ 1 → untouched (no-op fast path).
        assert_eq!(
            maybe_apply_style_gain(ctx.clone(), Some(1.00005))
                .unwrap()
                .as_slice::<f32>(),
            ctx.as_slice::<f32>()
        );

        // g = 1.5 → equals the explicit ramp apply.
        let got = maybe_apply_style_gain(ctx.clone(), Some(1.5)).unwrap();
        let want = apply_tap_weights(&ctx, &tap_gain_weights(1.5, 12)).unwrap();
        assert_eq!(got.as_slice::<f32>(), want.as_slice::<f32>());
    }

    /// A mis-sized weight vector must fail loudly (not silently truncate/broadcast).
    #[test]
    fn apply_tap_weights_rejects_wrong_len() {
        let ctx = Array::ones::<f32>(&[1, 2, 3, 2]).unwrap();
        assert!(apply_tap_weights(&ctx, &[1.0, 1.0]).is_err());
        assert!(apply_tap_weights(&ctx, &[1.0; 4]).is_err());
    }

    /// F-073 parity invariant: the count-invariant plan is built from [`KreaHeavy::geom_latent`], which
    /// MUST be shape-identical to the per-seed [`init_noise`] the render then draws. The whole
    /// "byte-identical after the hoist" argument rests on `dit.prepare*` reading only the latent *shape*
    /// — so if these shapes ever diverged, the hoisted prep would silently differ from the per-step one.
    #[test]
    fn geom_latent_shape_matches_init_noise() {
        for (w, h) in [(1024u32, 1024u32), (1536, 1024), (512, 768)] {
            let geom = KreaHeavy::geom_latent(w, h).unwrap();
            let noise = init_noise(h, w, 7).unwrap();
            assert_eq!(
                geom.shape(),
                noise.shape(),
                "{w}x{h}: geom {:?} != noise {:?}",
                geom.shape(),
                noise.shape()
            );
        }
    }

    /// sc-13884 — the concurrency-safety FOUNDATION of the multi-phase per-phase DiT clone: a job-local
    /// clone of an adapter host toggles its OWN adapter stack (clear for a base-only phase, re-install
    /// for a LoRA phase) WITHOUT mutating the shared resident host. `Krea2Transformer::clone` is a
    /// shallow refcounted copy whose adapter stacks are independent `Vec`s (proven here at the
    /// `AdaptableLinear` grain the DiT is built from — building a full `Krea2Transformer` needs real
    /// weights, so the tensor-level render is the on-device follow-on). Without this isolation, mutating
    /// the clone would race concurrent generates on a `Resident` model.
    #[test]
    fn job_local_clone_adapter_toggle_does_not_touch_resident() {
        use mlx_gen::adapters::{AdaptableLinear, Adapter};
        let lora = || Adapter::Lora {
            a: Array::ones::<f32>(&[4, 2]).unwrap(),
            b: Array::ones::<f32>(&[2, 4]).unwrap(),
            scale: 1.0,
        };
        // The "resident" DiT module with one baked LoRA.
        let mut resident = AdaptableLinear::dense(Array::ones::<f32>(&[4, 4]).unwrap(), None);
        resident.push(lora());
        assert_eq!(resident.adapters().len(), 1);

        // Phase 1 (base-only): clear the CLONE's stack — the resident keeps its adapter.
        let mut job_local = resident.clone();
        job_local.set_adapters(Vec::new());
        assert!(job_local.adapters().is_empty());
        assert_eq!(
            resident.adapters().len(),
            1,
            "clearing the job-local clone must not affect the shared resident"
        );

        // Phase 2 (base + LoRA): re-install on a fresh clone — still no effect on the resident.
        let mut job_local2 = resident.clone();
        job_local2.set_adapters(Vec::new());
        job_local2.push(lora());
        assert_eq!(job_local2.adapters().len(), 1);
        assert_eq!(resident.adapters().len(), 1);
    }

    #[test]
    fn pag_step_window_and_combine_cover_noop_2pass_3pass_and_multiphase() {
        use mlx_gen::gen_core::sampling::{canonical_solver_or_euler, step_index_for_eval};
        use mlx_gen::gen_core::PagConfig;

        // 8-step Turbo schedule with default window [0.0, 0.75): steps 0..6 active (2-pass),
        // steps 6..8 inactive (1-pass), across both Euler and two-stage solvers (`heun`, `dpmpp_sde`).
        let turbo_cap = crate::model::turbo_pag_capability();
        let turbo_pag = turbo_cap
            .resolve(Some(&PagConfig {
                scale: 1.2,
                ..Default::default()
            }))
            .unwrap();
        let euler = canonical_solver_or_euler(None);
        let active_turbo: Vec<usize> = (0..8)
            .filter(|&eval_idx| {
                let step_idx = step_index_for_eval(euler, eval_idx, 8);
                PagStep::for_step(Some(&turbo_pag), step_idx, 8).is_some()
            })
            .collect();
        assert_eq!(active_turbo, vec![0, 1, 2, 3, 4, 5]);
        for solver_name in ["heun", "dpmpp_sde"] {
            let solver = canonical_solver_or_euler(Some(solver_name));
            let active_evals: Vec<usize> = (0..16)
                .filter(|&eval_idx| {
                    let step_idx = step_index_for_eval(solver, eval_idx, 8);
                    PagStep::for_step(Some(&turbo_pag), step_idx, 8).is_some()
                })
                .collect();
            assert_eq!(active_evals, (0..12).collect::<Vec<_>>());
        }
        assert_eq!(PagStep::for_step(None, 0, 8), None);
        let turbo_report = turbo_pag.execution_report(8);
        assert_eq!(turbo_report.active_steps, 6);
        assert_eq!(turbo_report.total_steps, 8);
        assert_eq!(turbo_report.layers, vec![14]);

        // `krea_uses_cfg` follows `phase_uses_cfg` (guidance != 0.0): 0.0 is CFG-off (2-pass PAG),
        // whereas 1.0 and 3.5 both run active true CFG (3-pass CFG + PAG).
        assert!(!krea_uses_cfg(0.0));
        assert!(krea_uses_cfg(1.0));
        assert!(krea_uses_cfg(3.5));

        // 2-pass (`cond + scale * (cond - perturbed)`) vs 3-pass (`cfg + scale * (cond - perturbed)`).
        let cond = Array::from_slice(&[3.0f32, -1.0], &[2]);
        let uncond = Array::from_slice(&[1.0f32, 0.5], &[2]);
        let perturbed = Array::from_slice(&[2.0f32, -2.0], &[2]);
        let two_pass = krea_pag_combine(&cond, &cond, &perturbed, 1.5).unwrap();
        // [3 + 1.5*(3-2), -1 + 1.5*(-1 - -2)] = [4.5, 0.5]
        assert_eq!(two_pass.as_slice::<f32>(), &[4.5, 0.5]);

        // At guidance == 1.0, Krea CFG is active: cond + 1.0*(cond - uncond) = [5.0, -2.5],
        // and 3-pass PAG adds 1.5*(cond - perturbed) = [1.5, 1.5] -> [6.5, -1.0].
        let cfg_one = krea_cfg_combine(&cond, &uncond, 1.0).unwrap();
        let three_pass_one = krea_pag_combine(&cfg_one, &cond, &perturbed, 1.5).unwrap();
        assert_eq!(three_pass_one.as_slice::<f32>(), &[6.5, -1.0]);

        let cfg = krea_cfg_combine(&cond, &uncond, 3.5).unwrap();
        // Krea CFG: cond + 3.5*(cond - uncond) = [3 + 7.0, -1 + 3.5*(-1.5)] = [10.0, -6.25]
        let three_pass = krea_pag_combine(&cfg, &cond, &perturbed, 1.5).unwrap();
        // [10.0 + 1.5*1.0, -6.25 + 1.5*1.0] = [11.5, -4.75]
        assert_eq!(three_pass.as_slice::<f32>(), &[11.5, -4.75]);

        // Zero scale is an exact identity no-op.
        let noop = krea_pag_combine(&cfg, &cond, &perturbed, 0.0).unwrap();
        assert_eq!(noop.as_slice::<f32>(), cfg.as_slice::<f32>());

        // Multiphase global schedule [4 + 4 = 8 steps] with PAG window [0.25, 0.75):
        // phase 0 runs steps 0..4 (active at 2, 3), phase 1 runs steps 4..8 (active at 4, 5).
        let raw_cap = crate::model::raw_pag_capability();
        let mp_pag = raw_cap
            .resolve(Some(&PagConfig {
                scale: 1.5,
                start: Some(0.25),
                stop: Some(0.75),
                ..Default::default()
            }))
            .unwrap();
        let heun = canonical_solver_or_euler(Some("heun"));
        let p0_active: Vec<usize> = (0..8)
            .filter(|&eval_idx| {
                let step_idx = step_index_for_eval(heun, eval_idx, 4);
                PagStep::for_step(Some(&mp_pag), step_idx, 8).is_some()
            })
            .collect();
        let p1_active: Vec<usize> = (0..8)
            .filter(|&eval_idx| {
                let step_idx = 4 + step_index_for_eval(heun, eval_idx, 4);
                PagStep::for_step(Some(&mp_pag), step_idx, 8).is_some()
            })
            .collect();
        assert_eq!(p0_active, vec![4, 5, 6, 7]); // phase-0 steps 2, 3 (both Heun evals)
        assert_eq!(p1_active, vec![0, 1, 2, 3]); // global steps 4, 5 (both Heun evals)
        assert_eq!(mp_pag.execution_report(8).active_steps, 4);
    }
}

fn observe_control_policy(control_scale: f32, guidance: f32) {
    mlx_gen::image_execution::scalar("krea.control_scale", control_scale);
    mlx_gen::image_execution::scalar("krea.control_guidance", guidance);
}

fn observe_decode_policy(decode_tiling: Option<&TilingConfig>, decoder_override: bool) {
    mlx_gen::image_execution::policy_debug("krea.actual_decode_tiling", &decode_tiling);
    mlx_gen::image_execution::policy_debug("krea.decoder_override", &decoder_override);
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;

    fn capture(observe: impl FnOnce()) -> mlx_gen::gen_core::generator::ExecutionIdentity {
        let descriptor = crate::model::descriptor();
        mlx_gen::image_execution::complete_image_attempt(
            &descriptor,
            &mlx_gen::CancelFlag::new(),
            || {
                mlx_gen::image_execution::policy_debug("test.output", &"rgb8");
                observe();
                mlx_gen::image_execution::sampled_native(
                    "test-metadata",
                    "resolved-sigmas",
                    mlx_rs::Dtype::Float32,
                    &[1.0, 0.5, 0.0],
                    17,
                );
                Ok(mlx_gen::GenerationOutput::Images(vec![mlx_gen::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }]))
            },
        )
        .unwrap()
        .execution
    }

    #[test]
    fn execution_control_strength_and_guidance_are_independent_facts() {
        let base = capture(|| observe_control_policy(0.25, 1.0));
        let strength = capture(|| observe_control_policy(0.75, 1.0));
        let guidance = capture(|| observe_control_policy(0.25, 2.0));
        assert_ne!(
            base.resolved().unwrap().provider_choices,
            strength.resolved().unwrap().provider_choices
        );
        assert_ne!(
            base.resolved().unwrap().provider_choices,
            guidance.resolved().unwrap().provider_choices
        );
    }

    #[test]
    fn execution_decode_seam_distinguishes_tiling_and_decoder_override() {
        let native = capture(|| observe_decode_policy(None, false));
        let tiled = capture(|| observe_decode_policy(Some(&TilingConfig::default_preset()), false));
        let aggressive =
            capture(|| observe_decode_policy(Some(&TilingConfig::aggressive()), false));
        let overlay = capture(|| observe_decode_policy(None, true));
        let quality = |report: &mlx_gen::gen_core::generator::ExecutionIdentity| {
            report.resolved().unwrap().quality_policy.clone()
        };
        assert_ne!(quality(&native), quality(&tiled));
        assert_ne!(quality(&tiled), quality(&aggressive));
        assert_ne!(quality(&native), quality(&overlay));
    }
}
