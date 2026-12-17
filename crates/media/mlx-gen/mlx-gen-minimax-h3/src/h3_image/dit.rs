//! `MiniMaxH3ImageTransformer2DModel` on MLX: H3's DiT layers in image mode.
//!
//! ```text
//! proj_in(image rows) ─────────────┐
//! context_embedder ─► token_refiner ┴─► [text | image] ─► 50 × DitBlock ─► norm_out ─► pdd_proj_out[i] ─► velocity
//! ```
//!
//! Everything the graph runs is H3's: [`DitBlock`] (attention, SwiGLU FFN, AdaLN modulation),
//! [`TokenRefiner`], [`MmRope`], and the [`LinearBias`](crate::dit::LinearBias) /
//! [`TimestepEmbedder`](crate::dit::TimestepEmbedder) / [`AdaLayerNormOut`] input and output
//! layers. Three things differ from the video DiT, each a property of the checkpoint:
//!
//! * **No audio stream.** The checkpoint carries no `audio_proj_in` / `audio_proj_out`, so the
//!   input/output set is [`ImageDitProjections`] (644 published tensors, not 638). H3's
//!   [`crate::dit::DitProjections`], which requires the audio pair at load, is unchanged.
//! * **One output head per step.** Step `i` projects with `pdd_proj_out.{i}` on the published grid;
//!   a ComfyUI scheduler step that crosses grid points takes the `dt`-weighted mix of the heads it
//!   spans ([`crate::dit::heads::PddHeads::forward_mix`], SW-7224). The step index is an argument
//!   of [`ImageDenoiser::velocity`] rather than a property of the model, so it reaches the head
//!   application on every call.
//! * **At most two row classes.** Every text and generated row sits at the step's timestep
//!   (upstream `row_timestep_plan`); an edit's reference rows sit at `0.999` for every step. The
//!   gather index is `global_timestep · 3 + tag`. The six timesteps are enumerated up front,
//!   which lets the whole run's modulation be projected once and `adaln_proj` evicted — H3's own
//!   [`AdaLnCache::precompute_and_evict`].
//!
//! **NAG (SW-7517).** `ImageDenoiser::bind_negative` appends the negative caption's rows to the
//! packed sequence, `[text | image | negative text]`, and every block runs the shared attention
//! guidance over the layout [`gen_core_h3::h3_image_nag`] declares. Rows already packed keep their
//! index, position and modulation.
//!
//! The sampler is the H3-Image checkpoint's: the [`SigmaSchedule::h3_image_distilled`] grid (or a
//! ComfyUI scheduler's grid, [`SigmaSchedule::h3_image`], SW-7224), and the `velocity` Euler form
//! its scheduler config selects ([`ImageDenoiser::step`]), or ComfyUI's stochastic LCM or ancestral
//! Euler on the same grid ([`ImageDenoiser::step_with`], SW-7106 / SW-7224).
//!
//! **Rung 4 (SW-7094).** [`MiniMaxH3ImageDit::load_dir_deferred`] keeps only the non-block tensors
//! (the I/O projections, the six heads, the refiner) and hands the 50 blocks to H3's
//! [`DitBlockStream`]; [`ImageDenoiser::new_windowed`] projects the modulation through H3's
//! windowed precompute and rebuilds the block bodies a window at a time on every step.

use std::path::Path;

use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{AttentionBudget, AttentionChunkAxis, AttentionPlan, BoundedAttention};
use mlx_gen::block_residency::BlockPlan;
use mlx_gen::block_stack::{BlockStackConfig, NoopBlockHooks};
use mlx_gen::gen_core::h3_image::{H3ImageSampler, REFERENCE_NOISE_AUG};
use mlx_gen::gen_core::nag::{AttnNag, NagLayout};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};

use crate::residency::{precompute_adaln_windowed, DitBlockStream};

use crate::denoise::schedule::SigmaSchedule;
use crate::dit::adaln::{AdaLnCache, AdaLnResidency, TimestepSchedule};
use crate::dit::block::{AdaLnModulation, BlockGuidance, DitBlock};
use crate::dit::config::MiniMaxH3ImageDitConfig;
use crate::dit::heads::{AdaLayerNormOut, ImageDitProjections, NormOutModulation};
use crate::dit::model::UnverifiedSources;
use crate::dit::positions::to_array;
use crate::dit::refiner::TokenRefiner;
use crate::dit::rope::{MmRope, MmRopeTables};
use crate::h3_image::layout::ImageLayout;
use crate::tensor::slice_axis;

/// The published component directory the image DiT loads from. `transformer/` is the native
/// (non-diffusers) layout and is never read.
pub const IMAGE_DIT_COMPONENT: &str = "transformer_diffusers";

/// Tensors the published `transformer_diffusers/` index carries: `50 · 12 + 21 + 11 + 2 · 6`.
pub const PUBLISHED_IMAGE_DIT_TENSORS: usize = 644;

/// The whole image DiT.
#[derive(Debug, Clone)]
pub struct MiniMaxH3ImageDit {
    cfg: MiniMaxH3ImageDitConfig,
    projections: ImageDitProjections,
    refiner: TokenRefiner,
    /// Empty under a deferred load (SW-7094, rung 4) — the blocks live in `stream` instead.
    blocks: Vec<DitBlock>,
    /// `Some` under [`mlx_gen::gen_core::LoadShape::DeferredMaterialization`]: H3's
    /// [`DitBlockStream`] over this DiT's 50 blocks (bodies per step, `adaln_proj` once per request).
    stream: Option<DitBlockStream>,
    rope: MmRope,
    dtype: Dtype,
    /// Source tensors not yet GPU-verified, grouped by first consumer (H3's sc-23402 scheme).
    unverified: UnverifiedSources,
}

impl MiniMaxH3ImageDit {
    /// Build from an already-populated [`Weights`] map. `dtype` is the block stack's precision;
    /// the input/output tensors keep their published dtypes (four of them ship float32).
    pub fn from_weights(
        w: &mut Weights,
        cfg: &MiniMaxH3ImageDitConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        cfg.validate()?;
        let projections = ImageDitProjections::from_weights(w, cfg)?;
        let refiner = TokenRefiner::from_weights(w, "token_refiner", &cfg.base, dtype)?;
        let blocks = (0..cfg.base.num_layers)
            .map(|i| {
                DitBlock::from_weights(w, &format!("transformer_blocks.{i}"), &cfg.base, dtype)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg: cfg.clone(),
            projections,
            refiner,
            blocks,
            stream: None,
            rope: MmRope::new(cfg.base.rope_freq_dim, cfg.base.rope_theta)?,
            dtype,
            unverified: UnverifiedSources::partition(w.accessed_entries()),
        })
    }

    /// Load **only** the non-block tensors — the I/O projections, the six per-step output heads
    /// (`pdd_proj_out.{0..6}`) and the token refiner — and describe the 600 block tensors as an H3
    /// [`DitBlockStream`]: rung 4's [`mlx_gen::gen_core::LoadShape::DeferredMaterialization`] loader
    /// (SW-7094).
    ///
    /// The heads stay resident because each one is used once per request and together they are
    /// `6 · 5376 · 96` float32 weights (12.4 MB): windowing them would re-read a head per step to
    /// bound bytes one block window already exceeds 60-fold. Everything under `transformer_blocks.`
    /// is left unread; the map is dropped before returning so no retained handle keeps a block
    /// tensor reachable across windows (the hazard `run_windowed` documents).
    pub fn load_dir_deferred(dir: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = Self::read_config(dir)?;
        cfg.validate()?;
        let stream = DitBlockStream::new(dir, dtype, cfg.base.clone())?;
        let (projections, refiner, unverified) = {
            let mut w = crate::dit::heads::open_dit_weights(dir)?;
            let projections = ImageDitProjections::from_weights(&mut w, &cfg)?;
            let refiner = TokenRefiner::from_weights(&mut w, "token_refiner", &cfg.base, dtype)?;
            // Only the head tensors were read, so only the `head` group is populated.
            (
                projections,
                refiner,
                UnverifiedSources::partition(w.accessed_entries()),
            )
        };
        Ok(Self {
            cfg: cfg.clone(),
            projections,
            refiner,
            blocks: Vec::new(),
            stream: Some(stream),
            rope: MmRope::new(cfg.base.rope_freq_dim, cfg.base.rope_theta)?,
            dtype,
            unverified,
        })
    }

    /// The block stream backing a deferred load, `None` for a resident one.
    pub fn stream(&self) -> Option<&DitBlockStream> {
        self.stream.as_ref()
    }

    /// Whether this load defers block materialization (rung 4).
    pub fn is_deferred(&self) -> bool {
        self.stream.is_some()
    }

    /// Evaluate the adapter residuals a deferred load holds for its streamed blocks, once, so no
    /// window pulls a lazy adapter-file read into its per-block eval. A no-op on a resident load.
    pub fn materialize_streamed_adapters(&self) -> Result<()> {
        match &self.stream {
            Some(stream) => stream.adapters().materialize(),
            None => Ok(()),
        }
    }

    fn read_config(dir: &Path) -> Result<MiniMaxH3ImageDitConfig> {
        let config_path = dir.join("config.json");
        let text = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&config_path),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&config_path)
        )
        .map_err(|e| {
            Error::Msg(format!(
                "minimax-h3-image dit: reading {}: {e}",
                config_path.display()
            ))
        })?;
        MiniMaxH3ImageDitConfig::from_diffusers_json(&text)
    }

    /// Load `transformer_diffusers/` from a snapshot root.
    pub fn load(root: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        Self::load_dir(root.as_ref().join(IMAGE_DIT_COMPONENT), dtype)
    }

    /// Load from a resolved component directory: its `config.json` and its shards.
    pub fn load_dir(dir: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = Self::read_config(dir)?;
        let mut w = crate::dit::heads::open_dit_weights(dir)?;
        Self::from_weights(&mut w, &cfg, dtype)
    }

    /// [`Self::load_dir`], with every tensor the DiT holds forced and GPU-verified before return —
    /// for a caller that builds one whole-graph transform over the resident DiT (the trainer's
    /// resident backward, SW-7097), so no source tensor is first read inside that graph (the
    /// sc-24245 class: a lazy weight read inside a large evaluation can come back silently wrong).
    pub(crate) fn load_dir_materialized(dir: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = Self::read_config(dir)?;
        let mut w = crate::dit::heads::open_dit_weights(dir)?;
        let dit = Self::from_weights(&mut w, &cfg, dtype)?;
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Every tensor name the image DiT consumes — the published 644 at the shipped geometry.
    pub fn names(cfg: &MiniMaxH3ImageDitConfig) -> Vec<String> {
        let mut v = ImageDitProjections::names(cfg);
        v.extend(TokenRefiner::names("token_refiner", &cfg.base));
        for i in 0..cfg.base.num_layers {
            v.extend(DitBlock::names(&format!("transformer_blocks.{i}")));
        }
        v
    }

    /// The resident blocks, in order — empty under a deferred load.
    pub fn blocks(&self) -> &[DitBlock] {
        &self.blocks
    }

    /// The geometry in force.
    pub fn config(&self) -> &MiniMaxH3ImageDitConfig {
        &self.cfg
    }

    /// The block stack's precision.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The input/output projections.
    pub fn projections(&self) -> &ImageDitProjections {
        &self.projections
    }

    /// Blocks in the stack — the streamed depth under a deferred load.
    pub fn num_layers(&self) -> usize {
        match &self.stream {
            Some(stream) => stream.n_blocks(),
            None => self.blocks.len(),
        }
    }

    /// H3's multimodal rotary — the trainer's per-step forward reuses it (SW-7097).
    pub(crate) fn rope(&self) -> &MmRope {
        &self.rope
    }

    /// The trainer's modulation (SW-7097): the published six-step schedule projected once, exactly
    /// as [`ImageDenoiser::new`] (resident) or [`ImageDenoiser::new_windowed`] (deferred, `window`
    /// blocks at a time) projects it for a render — with the reference row class when the run is
    /// an edit. Every training step gathers its rows from these tables.
    pub(crate) fn training_modulation(
        &mut self,
        has_references: bool,
        window: Option<(usize, &CancelFlag)>,
    ) -> Result<Modulation> {
        let schedule = adaln_schedule(&SigmaSchedule::h3_image_distilled()?, has_references)?;
        match window {
            None => project_modulation(self, schedule, None),
            Some((window, cancel)) => {
                let plan = self
                    .stream()
                    .ok_or_else(|| {
                        Error::Msg(
                            "minimax-h3-image dit: a windowed modulation needs a deferred load"
                                .into(),
                        )
                    })?
                    .plan(window)?;
                project_modulation(self, schedule, Some((&plan, cancel)))
            }
        }
    }

    /// `context_embedder` then the token refiner: the text rows of the packed sequence.
    /// `context` is `[1, num_text_tokens, text_dim]`, the text encoder's layer-50 hidden state.
    pub fn embed_context(&self, context: &Array) -> Result<Array> {
        self.refine_text(&self.embed_context_rows(context)?)
    }

    /// `context_embedder` alone, cast to the stream dtype — the first half of
    /// [`Self::embed_context`]. A trainer that differentiates the token refiner (SW-F369) computes
    /// these frozen rows once per step and runs [`Self::refine_text`] under the trace.
    pub(crate) fn embed_context_rows(&self, context: &Array) -> Result<Array> {
        let s = context.shape();
        if s.len() != 3 || s[0] != 1 || s[2] != self.cfg.base.text_dim {
            return Err(Error::Msg(format!(
                "minimax-h3-image dit: the text context must be [1, num_text_tokens, {}], got {s:?}",
                self.cfg.base.text_dim
            )));
        }
        Ok(self
            .projections
            .context_embedder
            .forward(context)?
            .as_dtype(self.dtype)?)
    }

    /// The token refiner over [`Self::embed_context_rows`]'s output — the second half of
    /// [`Self::embed_context`].
    pub(crate) fn refine_text(&self, embedded: &Array) -> Result<Array> {
        self.refiner.forward(embedded)
    }
}

/// `sigma_i - sigma_{i+1}` of the released sampler, each sigma recovered from its float32 timestep
/// (`sigma = 1 - t`, the terminal one 0), as `MiniMaxH3ImageSetTimestepsStep` builds the scheduler
/// grid. Below 0.5 that round trip moves a sigma by an ulp, so it is recomputed from the timesteps
/// rather than read off the unrounded grid.
pub fn velocity_euler_delta(timesteps: &[f32], step: usize) -> Result<f32> {
    if step >= timesteps.len() {
        return Err(Error::Msg(format!(
            "minimax-h3-image sampler: step {step} is outside the {}-step schedule",
            timesteps.len()
        )));
    }
    let sigma = |i: usize| timesteps.get(i).map_or(0.0, |&t| 1.0 - t);
    Ok(sigma(step) - sigma(step + 1))
}

/// Per sequence row, its AdaLN row class: `1` for an edit's reference rows (held at
/// [`REFERENCE_NOISE_AUG`]), `0` for every text and generated row (the step's timestep).
pub fn image_row_classes(layout: &ImageLayout) -> Vec<i32> {
    let mut classes = vec![0i32; layout.seq_len() as usize];
    let start = layout.num_text_tokens() as usize;
    let end = start + layout.num_reference_rows() as usize;
    classes[start..end].fill(1);
    classes
}

/// The image DiT's LoRA target surface (SW-7096): **every linear layer it has**, under the
/// `MiniMaxH3ImageTransformer2DModel` (diffusers) module names a PEFT/diffusers LoRA uses:
///
/// | path | module |
/// | --- | --- |
/// | `transformer_blocks.{i}.attn.{to_q,to_k,to_v,to_out.0}`, `….ff.net.{0.proj,2}` | block leaves |
/// | `transformer_blocks.{i}.adaln_proj.linear` | the block's AdaLN projection |
/// | `token_refiner.refiner_blocks.{i}.…` | refiner leaves (its only linears) |
/// | `proj_in`, `context_embedder` | input projections |
/// | `time_embedder.linear_1`, `time_embedder.linear_2` | the timestep MLP |
/// | `norm_out.linear` | the final AdaLN projection |
/// | `pdd_proj_out.{i}` | per-step output head `i` |
///
/// `pdd_proj_out` is an `nn.ModuleList` in the reference, so PEFT addresses each head on its own
/// and a LoRA on head `i` changes only step `i`'s output; there is no `proj_out` module, so a
/// `proj_out` target names no module and is refused, as PEFT would fail to inject it.
///
/// **The AdaLN cache stays exact.** The image denoiser enumerates its six timesteps up front and
/// precomputes every block's modulation (and `norm_out`'s) from `time_embedder` once, then evicts
/// `adaln_proj`. Adapters are installed when the DiT is mapped for a render, before
/// [`ImageDenoiser::new`] runs that precompute, so the tables are computed **with** every
/// `time_embedder` / `adaln_proj` / `norm_out` residual applied; a new adapter set means a new
/// load and therefore a new precompute.
impl AdaptableHost for MiniMaxH3ImageDit {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // SW-7094: a deferred load holds no blocks; every block residual (the AdaLN projection
            // included — this surface admits it) lands in the stream's overlay, which re-applies
            // it to each block a window rebuilds.
            ["transformer_blocks", ..] if self.stream.is_some() => {
                self.stream.as_mut()?.adaptable_mut(path)
            }
            ["transformer_blocks", i, "adaln_proj", "linear"] => {
                let idx: usize = i.parse().ok()?;
                self.blocks.get_mut(idx)?.adaln_linear_mut()
            }
            ["transformer_blocks", i, rest @ ..] => {
                let idx: usize = i.parse().ok()?;
                self.blocks.get_mut(idx)?.adaptable_mut(rest)
            }
            ["token_refiner", rest @ ..] => self.refiner.adaptable_mut(rest),
            ["proj_in"] => self.projections.proj_in.adaptable_mut(),
            ["context_embedder"] => self.projections.context_embedder.adaptable_mut(),
            ["time_embedder", linear] => self
                .projections
                .time_embedder
                .linear_mut(linear)?
                .adaptable_mut(),
            ["norm_out", "linear"] => self.projections.norm_out.linear_mut()?.adaptable_mut(),
            ["pdd_proj_out", i] => {
                let idx: usize = i.parse().ok()?;
                self.projections.pdd_heads.head_mut(idx)?.adaptable_mut()
            }
            _ => None,
        }
    }
}

/// The intermediate stages one [`ImageDenoiser::velocity_traced`] records: the residual stream after
/// each of [`Self::layers`] (`[1, seq_len, hidden_size]`, in layer order) and `norm_out`'s output
/// over the whole packed sequence. Diagnostic only — the real-weight parity gate compares each
/// against the reference's own tensors so a miss names the stage it enters at.
#[derive(Debug, Default)]
pub struct ImageDitTrace {
    /// Layers whose output to record.
    pub layers: Vec<usize>,
    /// `(layer, residual stream after it)` for every recorded layer.
    pub hidden: Vec<(usize, Array)>,
    /// `norm_out`'s output — the step head's input — once the forward has run.
    pub pre_head: Option<Array>,
}

impl ImageDitTrace {
    /// A trace recording the residual stream after each of `layers`.
    pub fn new(layers: &[usize]) -> Self {
        Self {
            layers: layers.to_vec(),
            ..Self::default()
        }
    }
}

/// Every linear of the image DiT is addressable, so an unmatched target is reported as naming no
/// module (see [`crate::adapters::AdaLnSurface::ImageAllLinears`]).
impl crate::adapters::MiniMaxH3AdapterHost for MiniMaxH3ImageDit {
    fn adapter_surface(&self) -> crate::adapters::AdaLnSurface {
        crate::adapters::AdaLnSurface::ImageAllLinears
    }
}

/// Every module path an adapter can address on the image DiT at `cfg` (SW-7096).
pub fn image_adapter_target_paths(cfg: &MiniMaxH3ImageDitConfig) -> Vec<String> {
    let mut v = crate::adapters::adapter_target_paths(&cfg.base);
    v.extend((0..cfg.base.num_layers).map(|i| format!("transformer_blocks.{i}.adaln_proj.linear")));
    v.extend(
        [
            "proj_in",
            "context_embedder",
            "time_embedder.linear_1",
            "time_embedder.linear_2",
            "norm_out.linear",
        ]
        .map(String::from),
    );
    v.extend((0..cfg.num_pdd_heads).map(|i| format!("pdd_proj_out.{i}")));
    v
}

/// The negative caption of an active NAG request, as [`ImageDenoiser::bind_negative`] takes it.
pub(crate) struct NegativeText {
    /// `[1, rows, text_dim]`, the whole negative caption.
    pub(crate) context: Array,
    /// One modality tag per context row.
    pub(crate) tags: Vec<i32>,
    /// Leading rows that are refined with this caption but not packed again: both branches read the
    /// positive caption's.
    pub(crate) shared_rows: usize,
}

/// [`NegativeText`] as the blocks read it.
struct BoundNegative {
    /// Refined rows, appended after the image rows.
    rows: Array,
    config: NagConfig,
    layout: NagLayout,
}

/// The image DiT as the fixed 6-step sampler's velocity model: everything constant across a
/// request (refined text rows, rotary tables, the whole run's modulation and the per-step gather
/// indices) built once, so a step is "project, concat, 50 blocks, norm, head `i`".
pub struct ImageDenoiser {
    dit: MiniMaxH3ImageDit,
    layout: ImageLayout,
    tables: MmRopeTables,
    text_rows: Array,
    cache: AdaLnCache,
    norm_out: NormOutModulation,
    /// `[num_distinct_timesteps, time_embed_dim]` — what `cache` and `norm_out` were projected from.
    temb: Array,
    schedule: SigmaSchedule,
    /// Per step: `[seq_len]` `global_timestep · 3 + tag`, what the blocks gather with.
    adaln_indices: Vec<Array>,
    /// Per step: `[seq_len]` bare timestep index, what `norm_out` gathers with.
    timestep_indices: Vec<Array>,
    released_bytes: usize,
    /// Rung 4 (SW-7094): `Some` over a deferred DiT — the 50 blocks are rebuilt from the staged
    /// tier one window at a time on every step. Set by [`Self::new_windowed`] only.
    block_window: Option<BlockPlan>,
    window_cancel: CancelFlag,
    /// Rung 3 (SW-7094): `UNBOUNDED` (byte-identical to the pre-rung forward) unless the request
    /// engages the rung, when the generator sets the whole-head plan
    /// ([`crate::h3_image::memory::requested_bounded_attention`]).
    attention_budget: AttentionBudget,
    attention_axis: AttentionChunkAxis,
    /// `Some` while NAG is active.
    negative: Option<BoundNegative>,
    /// DiT forward passes evaluated so far (`1` per unperturbed step, `2` per active PAG step).
    forwards: std::cell::Cell<usize>,
}

/// What [`ImageDenoiser`] shares between its resident and windowed constructors — and the trainer
/// (SW-7097) builds per cached item: the checks, the text rows, the rotary tables and the per-step
/// gather indices.
pub(crate) struct DenoiserParts {
    pub(crate) text_rows: Array,
    pub(crate) tables: MmRopeTables,
    pub(crate) adaln_schedule: TimestepSchedule,
    pub(crate) adaln_indices: Vec<Array>,
    pub(crate) timestep_indices: Vec<Array>,
}

/// The AdaLN schedule of a run over `schedule`: per step, the step's timestep for every text and
/// generated row and, with references, [`REFERENCE_NOISE_AUG`] for theirs
/// (`MiniMaxH3ImageSetTimestepsStep.row_timestep_plan`).
fn adaln_schedule(schedule: &SigmaSchedule, has_references: bool) -> Result<TimestepSchedule> {
    TimestepSchedule::new(
        schedule
            .timesteps()
            .iter()
            .map(|&t| {
                if has_references {
                    vec![t, REFERENCE_NOISE_AUG]
                } else {
                    vec![t]
                }
            })
            .collect(),
    )
}

/// The whole run's projected modulation: every block's tables, `norm_out`'s, the timestep
/// embedding they came from, and the `adaln_proj` bytes a resident projection released.
pub(crate) struct Modulation {
    pub(crate) cache: AdaLnCache,
    pub(crate) norm_out: NormOutModulation,
    pub(crate) temb: Array,
    pub(crate) released_bytes: usize,
}

/// Project `schedule`'s modulation once: resident, through H3's
/// [`AdaLnCache::precompute_and_evict`] (which releases `adaln_proj`); deferred, through
/// [`precompute_adaln_windowed`] at `window`. `norm_out` reads the SAME `temb` the blocks were
/// projected from.
fn project_modulation(
    dit: &mut MiniMaxH3ImageDit,
    schedule: TimestepSchedule,
    window: Option<(&BlockPlan, &CancelFlag)>,
) -> Result<Modulation> {
    match (window, dit.stream.clone()) {
        (None, None) => {
            UnverifiedSources::verify(&mut dit.unverified.adaln)?;
            let embedder = dit.projections.time_embedder.clone();
            let mut captured: Option<Array> = None;
            let (cache, released_bytes) = AdaLnCache::precompute_and_evict(
                &mut dit.blocks,
                schedule,
                AdaLnResidency::PrecomputeAndEvict,
                |ts| {
                    let temb = embedder.forward(ts)?;
                    captured = Some(temb.clone());
                    Ok(temb)
                },
            )?;
            let temb = captured.ok_or_else(|| {
                Error::Msg(
                    "minimax-h3-image dit: the AdaLN precompute did not embed the timesteps".into(),
                )
            })?;
            let norm_out = dit.projections.norm_out.modulation(&temb)?;
            mlx_gen::exec_policy::materialize_all([&norm_out.shift, &norm_out.scale, &temb])?;
            UnverifiedSources::verify(&mut dit.unverified.body)?;
            Ok(Modulation {
                cache,
                norm_out,
                temb,
                released_bytes,
            })
        }
        (Some((plan, cancel)), Some(stream)) => {
            let temb = dit
                .projections
                .time_embedder
                .forward(schedule.distinct_timesteps())?;
            mlx_gen::exec_policy::materialize(&temb)?;
            let cache = precompute_adaln_windowed(&stream, plan, cancel, schedule, &temb)?;
            let norm_out = dit.projections.norm_out.modulation(&temb)?;
            mlx_gen::exec_policy::materialize_all([&norm_out.shift, &norm_out.scale])?;
            // Nothing was released, because nothing was ever resident.
            Ok(Modulation {
                cache,
                norm_out,
                temb,
                released_bytes: 0,
            })
        }
        _ => Err(Error::Msg(
            "minimax-h3-image dit: the block window and the DiT's residency disagree — a window \
             over a resident load, or a deferred load with no window"
                .into(),
        )),
    }
}

pub(crate) fn denoiser_parts(
    dit: &mut MiniMaxH3ImageDit,
    layout: &ImageLayout,
    context: &Array,
    schedule: &SigmaSchedule,
) -> Result<DenoiserParts> {
    let steps = schedule.num_evals();
    if steps != dit.projections.pdd_heads.len() {
        return Err(Error::Msg(format!(
            "minimax-h3-image dit: a {steps}-step schedule against a checkpoint distilled to {} \
             steps (one output head per step)",
            dit.projections.pdd_heads.len()
        )));
    }
    if layout.patch() != dit.cfg.base.patch_size {
        return Err(Error::Msg(format!(
            "minimax-h3-image dit: the layout was packed with patch {:?}, the DiT expects {:?}",
            layout.patch(),
            dit.cfg.base.patch_size
        )));
    }
    UnverifiedSources::verify(&mut dit.unverified.head)?;
    let text_rows = dit.embed_context(context)?;
    if text_rows.shape()[1] != layout.num_text_tokens() {
        return Err(Error::Msg(format!(
            "minimax-h3-image dit: the context carries {} rows but the layout declares {} text \
             rows",
            text_rows.shape()[1],
            layout.num_text_tokens()
        )));
    }
    let tables = dit.rope.tables(layout.position_ids())?;

    // Row class 0 is the step's timestep, which every text and generated row sits at; an
    // edit's reference rows are class 1, held at `REFERENCE_NOISE_AUG` for every step.
    let adaln_schedule = adaln_schedule(schedule, layout.num_reference_rows() > 0)?;
    let row_classes = Array::from_slice(&image_row_classes(layout), &[layout.seq_len()]);
    let mut adaln_indices = Vec::with_capacity(steps);
    let mut timestep_indices = Vec::with_capacity(steps);
    for step in 0..steps {
        let idx = adaln_schedule.adaln_indices(step, &row_classes, layout.token_tags())?;
        timestep_indices.push(AdaLayerNormOut::timestep_indices_from_adaln(&idx)?);
        adaln_indices.push(idx);
    }
    Ok(DenoiserParts {
        text_rows,
        tables,
        adaln_schedule,
        adaln_indices,
        timestep_indices,
    })
}

impl ImageDenoiser {
    /// Build the velocity model for one request. Consumes the DiT because the AdaLN eviction
    /// mutates it irreversibly.
    ///
    /// `schedule` is the sampler's grid — [`SigmaSchedule::h3_image_distilled`] for the shipped
    /// checkpoint. Its step count must equal the number of PDD heads: a head per step is the
    /// checkpoint's contract, and a mismatch would either run a step with no head or leave heads
    /// the distillation trained unused.
    pub fn new(
        mut dit: MiniMaxH3ImageDit,
        layout: ImageLayout,
        context: &Array,
        schedule: SigmaSchedule,
    ) -> Result<Self> {
        if dit.is_deferred() {
            return Err(Error::Msg(
                "minimax-h3-image dit: ImageDenoiser::new needs a resident load; a deferred \
                 (rung 4) DiT is driven through ImageDenoiser::new_windowed"
                    .into(),
            ));
        }
        let parts = denoiser_parts(&mut dit, &layout, context, &schedule)?;
        // Project the whole run's modulation once, then release `adaln_proj`.
        let modulation = project_modulation(&mut dit, parts.adaln_schedule, None)?;
        Ok(Self {
            dit,
            layout,
            tables: parts.tables,
            text_rows: parts.text_rows,
            cache: modulation.cache,
            norm_out: modulation.norm_out,
            temb: modulation.temb,
            schedule,
            adaln_indices: parts.adaln_indices,
            timestep_indices: parts.timestep_indices,
            released_bytes: modulation.released_bytes,
            block_window: None,
            window_cancel: CancelFlag::default(),
            attention_budget: AttentionBudget::UNBOUNDED,
            attention_axis: AttentionChunkAxis::Heads,
            negative: None,
            forwards: std::cell::Cell::new(0),
        })
    }

    /// The velocity model over a **deferred** DiT with a bounded block window — rung 4 (SW-7094).
    ///
    /// The two differences from [`Self::new`] are forced by the residency:
    ///
    /// * the AdaLN modulation is projected through H3's
    ///   [`crate::residency::precompute_adaln_windowed`], holding `window` projections at a time,
    ///   instead of `AdaLnCache::precompute_and_evict` — a deferred load never held the projections,
    ///   so nothing is evicted and [`Self::released_adaln_bytes`] is `0`;
    /// * every step rebuilds the blocks from the staged tier, `window` at a time, through
    ///   [`DitBlockStream::materialize`], which re-applies the configured LoRA residuals to each
    ///   rebuilt block (SW-7096).
    ///
    /// The per-step heads, `norm_out`, `proj_in`, `context_embedder`, `time_embedder` and the
    /// refiner stay resident (see [`MiniMaxH3ImageDit::load_dir_deferred`]).
    pub fn new_windowed(
        mut dit: MiniMaxH3ImageDit,
        layout: ImageLayout,
        context: &Array,
        schedule: SigmaSchedule,
        window: usize,
        cancel: CancelFlag,
    ) -> Result<Self> {
        let stream = dit
            .stream()
            .ok_or_else(|| {
                Error::Msg(
                    "minimax-h3-image dit: ImageDenoiser::new_windowed needs a deferred load; use \
                     MiniMaxH3ImageDit::load_dir_deferred"
                        .into(),
                )
            })?
            .clone();
        let plan = stream.plan(window)?;
        let parts = denoiser_parts(&mut dit, &layout, context, &schedule)?;
        let modulation =
            project_modulation(&mut dit, parts.adaln_schedule, Some((&plan, &cancel)))?;
        Ok(Self {
            dit,
            layout,
            tables: parts.tables,
            text_rows: parts.text_rows,
            cache: modulation.cache,
            norm_out: modulation.norm_out,
            temb: modulation.temb,
            schedule,
            adaln_indices: parts.adaln_indices,
            timestep_indices: parts.timestep_indices,
            released_bytes: modulation.released_bytes,
            block_window: Some(plan),
            window_cancel: cancel,
            attention_budget: AttentionBudget::UNBOUNDED,
            attention_axis: AttentionChunkAxis::Heads,
            negative: None,
            forwards: std::cell::Cell::new(0),
        })
    }

    /// Run NAG on every step: append `negative`'s rows to the packed sequence, with their positions
    /// and the step's own modulation. Call it once, before the first step.
    pub(crate) fn bind_negative(
        &mut self,
        negative: &NegativeText,
        config: &NagConfig,
    ) -> Result<()> {
        if self.negative.is_some() {
            return Err(Error::Msg(
                "minimax-h3-image dit: a negative caption is already bound".into(),
            ));
        }
        let NegativeText {
            context,
            tags,
            shared_rows,
        } = negative;
        let refined = self.dit.embed_context(context)?;
        let caption_rows = refined.shape()[1];
        if tags.len() != caption_rows as usize {
            return Err(Error::Msg(format!(
                "minimax-h3-image dit: the negative context has {caption_rows} rows but {} \
                 modality tags",
                tags.len()
            )));
        }
        let (positions, layout) = gen_core_h3::h3_image_nag::negative_rows(
            self.layout.num_text_tokens() as usize,
            tags.len(),
            *shared_rows,
            self.layout.num_reference_rows() as usize,
            self.layout.num_image_rows() as usize,
        )?;
        let rows = slice_axis(&refined, 1, *shared_rows as i32, caption_rows)?;
        let tables = self.dit.rope.tables(&to_array(&positions)?)?;
        let append = |to: &mut Array, rows: &Array| -> Result<()> {
            *to = concatenate_axis(&[&*to, rows], 0)?;
            Ok(())
        };
        append(&mut self.tables.cos, &tables.cos)?;
        append(&mut self.tables.sin, &tables.sin)?;
        // Row class 0, the step's timestep, like every other text row.
        let added = positions.len() as i32;
        let classes = Array::from_slice(&vec![0i32; positions.len()], &[added]);
        let tags = Array::from_slice(&tags[*shared_rows..], &[added]);
        for step in 0..self.adaln_indices.len() {
            let indices = self.cache.schedule().adaln_indices(step, &classes, &tags)?;
            append(
                &mut self.timestep_indices[step],
                &AdaLayerNormOut::timestep_indices_from_adaln(&indices)?,
            )?;
            append(&mut self.adaln_indices[step], &indices)?;
        }
        // Forced now, so that the caller can release the context.
        mlx_gen::exec_policy::materialize_all([&rows, &self.tables.cos, &self.tables.sin])?;
        self.negative = Some(BoundNegative {
            rows,
            config: config.clone(),
            layout,
        });
        Ok(())
    }

    fn attn_nag(&self) -> Option<AttnNag<'_>> {
        self.negative.as_ref().map(|negative| AttnNag {
            layout: &negative.layout,
            config: &negative.config,
        })
    }

    /// Rows every block runs over: the layout's, then a bound negative caption's.
    pub(crate) fn packed_rows(&self) -> i32 {
        self.tables.cos.shape()[0]
    }

    /// Rung 3: the attention plan every block runs under, resident and windowed. The generator
    /// sets it when a request engages the rung; the default `UNBOUNDED` plan is the pre-rung
    /// forward byte for byte.
    pub fn set_bounded_attention(&mut self, budget: AttentionBudget, axis: AttentionChunkAxis) {
        self.attention_budget = budget;
        self.attention_axis = axis;
    }

    /// The block window in force: `Some` under rung 4.
    pub fn block_window(&self) -> Option<&BlockPlan> {
        self.block_window.as_ref()
    }

    fn bounded_attention(&self) -> BoundedAttention<'_> {
        // The shipped path is the literal pre-rung forward, not a plan that happens to be unbounded.
        if self.attention_budget == AttentionBudget::UNBOUNDED {
            return BoundedAttention::UNBOUNDED;
        }
        BoundedAttention::new(
            AttentionPlan::budgeted(self.attention_budget),
            self.attention_axis,
        )
    }

    /// The packed layout this denoiser was built for.
    pub fn layout(&self) -> &ImageLayout {
        &self.layout
    }

    /// The sampler grid.
    pub fn schedule(&self) -> &SigmaSchedule {
        &self.schedule
    }

    /// Steps the sampler runs.
    pub fn num_steps(&self) -> usize {
        self.schedule.num_evals()
    }

    /// DiT forward evaluations executed so far (`1` per unperturbed step, `2` per active PAG step).
    pub fn forwards(&self) -> usize {
        self.forwards.get()
    }

    /// Bytes of `adaln_proj` released by the eviction.
    pub fn released_adaln_bytes(&self) -> usize {
        self.released_bytes
    }

    /// The timestep embedding the whole run's modulation was projected from —
    /// `[num_distinct_timesteps, time_embed_dim]`, rows in the AdaLN schedule's distinct-timestep
    /// order.
    pub fn temb(&self) -> &Array {
        &self.temb
    }

    /// The block stack's precomputed modulation (and the schedule it is keyed on).
    pub fn adaln_cache(&self) -> &AdaLnCache {
        &self.cache
    }

    /// `norm_out`'s per-timestep `(shift, scale)` table.
    pub fn norm_out_modulation(&self) -> &NormOutModulation {
        &self.norm_out
    }

    /// Block `layer` alone at sampling step `step`, over a packed residual stream `hidden`
    /// (`[1, seq_len, hidden_size]`, the stream dtype) — the diagnostic the real-weight edit gate
    /// runs from the reference's own block input, to separate the block's compute from the error
    /// it inherits (SW-7092). `modulation` defaults to the block's cached tables; a caller may hand
    /// in tables of the cache's shape instead (the reference's own projection). Resident loads
    /// only.
    pub fn block_forward(
        &self,
        step: usize,
        layer: usize,
        hidden: &Array,
        modulation: Option<&AdaLnModulation>,
    ) -> Result<Array> {
        let block = self.dit.blocks.get(layer).ok_or_else(|| {
            Error::Msg(format!(
                "minimax-h3-image dit: block {layer} is not resident (a {}-block resident stack)",
                self.dit.blocks.len()
            ))
        })?;
        let adaln = self.adaln_indices.get(step).ok_or_else(|| {
            Error::Msg(format!(
                "minimax-h3-image dit: step {step} is outside the {}-step schedule",
                self.adaln_indices.len()
            ))
        })?;
        let modulation = match modulation {
            Some(m) => m,
            None => self.cache.modulation(layer)?,
        };
        block.forward_bounded_guided(
            hidden,
            modulation,
            adaln,
            &self.dit.rope,
            &self.tables,
            self.bounded_attention(),
            None,
            self.attn_nag()
                .map_or(BlockGuidance::Ordinary(None), BlockGuidance::Nag),
        )
    }

    /// The DiT velocity of every image row at sampling step `step`, through the step's PDD head mix
    /// (head `step` on the published grid; [`mlx_gen::gen_core::h3_image::pdd_head_mix`]).
    ///
    /// `image_rows` is `[1, num_packed_image_rows, in_channels · prod(patch)]` — an edit's
    /// reference rows first, then the generated rows; the result has the same shape, float32 (the
    /// heads are float32), exactly what the reference transformer returns.
    pub fn velocity(&self, step: usize, image_rows: &Array) -> Result<Array> {
        self.velocity_inner(step, image_rows, &[], None)
    }

    /// Perturbed-Attention Guidance (PAG, SW-7175) velocity at sampling step `step`, projected
    /// through the identical `pdd_proj_out.{step}` head while perturbing only the trailing target
    /// `generated` image tokens at `perturbed_layers` and keeping Qwen3-VL text/vision plus
    /// `1..=16` `<Picture N>` reference latent rows unperturbed.
    pub fn velocity_perturbed(
        &self,
        step: usize,
        image_rows: &Array,
        perturbed_layers: &[u32],
    ) -> Result<Array> {
        self.velocity_inner(step, image_rows, perturbed_layers, None)
    }

    /// [`Self::velocity`], also recording the stages `trace` asks for — the diagnostic twin the
    /// real-weight parity gate reports with.
    pub fn velocity_traced(
        &self,
        step: usize,
        image_rows: &Array,
        trace: &mut ImageDitTrace,
    ) -> Result<Array> {
        self.velocity_inner(step, image_rows, &[], Some(trace))
    }

    fn velocity_inner(
        &self,
        step: usize,
        image_rows: &Array,
        perturbed_layers: &[u32],
        mut trace: Option<&mut ImageDitTrace>,
    ) -> Result<Array> {
        let num_layers = self.dit.num_layers();
        if let Some(&bad) = perturbed_layers
            .iter()
            .find(|&&idx| idx as usize >= num_layers)
        {
            return Err(Error::Msg(format!(
                "minimax-h3-image dit: PAG layer {bad} is outside 0..{num_layers}"
            )));
        }
        if self.negative.is_some() && !perturbed_layers.is_empty() {
            return Err(Error::Unsupported(
                "minimax-h3-image dit: NAG cannot be combined with PAG".into(),
            ));
        }
        // The step's output heads: head `step` on the published grid, ComfyUI's dt-weighted mix of
        // the spanned heads when a scheduler's step crosses grid points (SW-7224). Checked before
        // the 50 blocks run.
        let heads = mlx_gen::gen_core::h3_image::pdd_head_mix(self.schedule.sigmas(), step)?;
        self.dit.projections.pdd_heads.check_mix(&heads)?;
        let adaln = self.adaln_indices.get(step).ok_or_else(|| {
            Error::Msg(format!(
                "minimax-h3-image dit: step {step} is outside the {}-step schedule",
                self.adaln_indices.len()
            ))
        })?;
        let rows = self.layout.num_packed_image_rows();
        let want = [1, rows, self.dit.cfg.base.video_patch_dim()];
        if image_rows.shape() != want {
            return Err(Error::Msg(format!(
                "minimax-h3-image dit: expected image rows {want:?}, got {:?}",
                image_rows.shape()
            )));
        }
        self.forwards.set(self.forwards.get() + 1);
        let prefix_len = self.layout.num_conditioning_rows();
        // The text stream sets the packed sequence's dtype, as in the reference.
        let stream = self.text_rows.dtype();
        let image = self
            .dit
            .projections
            .proj_in
            .forward(image_rows)?
            .as_dtype(stream)?;
        let mut packed = vec![&self.text_rows, &image];
        packed.extend(self.negative.as_ref().map(|negative| &negative.rows));
        let x = concatenate_axis(&packed, 1)?;
        let guidance = |layer: usize| match self.attn_nag() {
            Some(nag) => BlockGuidance::Nag(nag),
            None => BlockGuidance::Ordinary(
                perturbed_layers
                    .contains(&(layer as u32))
                    .then_some(prefix_len),
            ),
        };
        let x =
            match (&self.block_window, self.dit.stream()) {
                (None, None) => {
                    let mut x = x;
                    for (layer, block) in self.dit.blocks.iter().enumerate() {
                        x = block.forward_bounded_guided(
                            &x,
                            self.cache.modulation(layer)?,
                            adaln,
                            &self.dit.rope,
                            &self.tables,
                            self.bounded_attention(),
                            None,
                            guidance(layer),
                        )?;
                        if let Some(trace) = trace.as_deref_mut() {
                            if trace.layers.contains(&layer) {
                                trace.hidden.push((layer, x.clone()));
                            }
                        }
                    }
                    x
                }
                (Some(plan), Some(stream)) => {
                    let stack = stream.block_stack()?;
                    let config = BlockStackConfig::windowed(plan.window());
                    let (hidden, _diag) = stack.run_streamed(
                        0,
                        &config,
                        &self.window_cancel,
                        x,
                        &mut NoopBlockHooks,
                        || stream.open(),
                        |view, layer| stream.materialize(view, layer),
                        // LOAD-BEARING: the carried activation references this window's weights until it
                        // is forced (H3's `run_windowed_stack` measured 8.0 MiB with against 238.4 MiB
                        // without).
                        |hidden: &Array| mlx_gen::exec_policy::materialize(hidden),
                        |block, hidden, _kv, ctx| {
                            let layer = ctx.local_index;
                            let next = block.forward_bounded_guided(
                                &hidden,
                                self.cache.modulation(layer)?,
                                adaln,
                                &self.dit.rope,
                                &self.tables,
                                self.bounded_attention(),
                                None,
                                guidance(layer),
                            )?;
                            if let Some(trace) = trace.as_deref_mut() {
                                if trace.layers.contains(&layer) {
                                    trace.hidden.push((layer, next.clone()));
                                }
                            }
                            Ok(next)
                        },
                    )?;
                    hidden
                }
                _ => return Err(Error::Msg(
                    "minimax-h3-image dit: the block window and the DiT's residency disagree — a \
                     window over a resident load, or a deferred load with no window"
                        .into(),
                )),
            };
        let x = self.dit.projections.norm_out.apply(
            &x,
            &self.norm_out,
            &self.timestep_indices[step],
        )?;
        if let Some(trace) = trace {
            trace.pre_head = Some(x.clone());
        }
        let text = self.layout.num_text_tokens();
        let image = slice_axis(&x, 1, text, text + rows)?;
        self.dit.projections.pdd_heads.forward_mix(&heads, &image)
    }

    /// One sampler step: the velocity at step `step` through head `step`, then the checkpoint's
    /// `euler_update_form = "velocity"` update `x_next = x_t + (sigma - sigma_next) · v`, in float32
    /// (`scheduler/scheduler_config.json`; `MiniMaxH3Scheduler.step`).
    ///
    /// Only the generated rows are written: an edit's reference rows ride through every step
    /// unchanged (`MiniMaxH3ImageLoopSchedulerStep`).
    pub fn step(&self, step: usize, image_rows: &Array) -> Result<Array> {
        self.step_with(&H3ImageSampler::Euler, 0, step, image_rows)
    }

    /// One step of `sampler` (SW-7106): the velocity at step `step` through head `step`, then
    /// gen-core's [`mlx_gen::gen_core::h3_image::sampler_step`] over the generated rows, in float32. The sigmas are the ones
    /// [`velocity_euler_delta`] steps between (`1 - t`, the terminal one 0), so
    /// [`H3ImageSampler::Euler`] is exactly [`Self::step`]. `image_seed` seeds the LCM noise
    /// ([`mlx_gen::gen_core::h3_image::lcm_noise_seed`]); Euler ignores it.
    ///
    /// Only the generated rows are written: an edit's reference rows ride through every step
    /// unchanged, under either sampler.
    pub fn step_with(
        &self,
        sampler: &H3ImageSampler,
        image_seed: u64,
        step: usize,
        image_rows: &Array,
    ) -> Result<Array> {
        self.step_with_pag(sampler, None, image_seed, step, image_rows)
    }

    /// [`Self::step_with`] with optional Perturbed-Attention Guidance (PAG, SW-7175).
    ///
    /// When `pag` yields `step_scale > 0.0` at `(step, num_steps)`, executes a 2-pass step (`cond`
    /// then `perturbed`) through the identical `pdd_proj_out.{step}` head, combines the generated
    /// velocity via [`mlx_gen::gen_core::pag_apply`], and advances [`mlx_gen::gen_core::h3_image::sampler_step`] once (so LCM's
    /// RNG draw count is identical to the 1-pass baseline). When `pag` is `None` or
    /// `step_scale == 0.0`, runs a single conditional pass identically to [`Self::step_with`].
    pub fn step_with_pag(
        &self,
        sampler: &H3ImageSampler,
        pag: Option<&mlx_gen::gen_core::PagResolved>,
        image_seed: u64,
        step: usize,
        image_rows: &Array,
    ) -> Result<Array> {
        let mut model = self;
        crate::drivers::step_packed_image_rows(
            &mut model, sampler, pag, image_seed, step, image_rows, None,
        )
    }

    /// The generated rows of a packed `[1, num_packed_image_rows, ·]` image stream.
    pub fn generated_rows(&self, packed: &Array) -> Result<Array> {
        slice_axis(
            packed,
            1,
            self.layout.num_reference_rows(),
            self.layout.num_packed_image_rows(),
        )
    }

    /// The whole fixed-step loop over the packed image rows (an edit's reference rows first),
    /// forcing each step and checking `cancel` between steps. Returns the packed rows.
    pub fn denoise(
        &self,
        noise_rows: &Array,
        cancel: &mlx_gen::CancelFlag,
        on_step: &mut dyn FnMut(usize),
    ) -> Result<Array> {
        self.denoise_with(&H3ImageSampler::Euler, 0, noise_rows, cancel, on_step)
    }

    /// [`Self::denoise`] under `sampler` ([`Self::step_with`]); `image_seed` seeds its noise.
    pub fn denoise_with(
        &self,
        sampler: &H3ImageSampler,
        image_seed: u64,
        noise_rows: &Array,
        cancel: &mlx_gen::CancelFlag,
        on_step: &mut dyn FnMut(usize),
    ) -> Result<Array> {
        self.denoise_with_pag(sampler, None, image_seed, noise_rows, cancel, on_step)
    }

    /// [`Self::denoise_with`] with optional Perturbed-Attention Guidance (PAG, SW-7175).
    pub fn denoise_with_pag(
        &self,
        sampler: &H3ImageSampler,
        pag: Option<&mlx_gen::gen_core::PagResolved>,
        image_seed: u64,
        noise_rows: &Array,
        cancel: &mlx_gen::CancelFlag,
        on_step: &mut dyn FnMut(usize),
    ) -> Result<Array> {
        self.denoise_with_step_curve(sampler, pag, image_seed, noise_rows, None, cancel, on_step)
    }

    /// [`Self::denoise_with_pag`] under a denoising-step curve (SW-7368): every evaluation packs the
    /// reference rows `step_rows` gives its step in place of `noise_rows`' own. `None` packs those.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_step_curve(
        &self,
        sampler: &H3ImageSampler,
        pag: Option<&mlx_gen::gen_core::PagResolved>,
        image_seed: u64,
        noise_rows: &Array,
        step_rows: Option<gen_core_h3::h3_image_refmod::H3ImageStepRows<Array>>,
        cancel: &mlx_gen::CancelFlag,
        on_step: &mut dyn FnMut(usize),
    ) -> Result<Array> {
        let num_steps = self.num_steps();
        let driver = crate::drivers::MlxH3ImageDriver::new(
            "mlx_h3_image",
            crate::step_curve::StepCurveImageForward::new(self, step_rows),
            *sampler,
            pag.map(std::borrow::Cow::Borrowed),
            image_seed,
        )?;
        let mut state = mlx_gen::driver::DriverRunState::new();
        let mut progress = |event: mlx_gen::gen_core::Progress| {
            if let mlx_gen::gen_core::Progress::Step { current, .. } = event {
                on_step(current as usize);
            }
        };
        let mut hooks = mlx_gen::driver::StepHooks::new(&mut progress);
        let out = mlx_gen::run_mlx_driver_slices(
            &driver,
            [mlx_gen::driver::SliceSpec::full(num_steps)],
            mlx_gen::gen_core::BoundaryState::XSigma(noise_rows.as_dtype(Dtype::Float32)?),
            num_steps,
            image_seed,
            cancel,
            None,
            &mut state,
            &mut hooks,
            |_, s, _| Ok(s),
        )?;
        match out {
            mlx_gen::gen_core::BoundaryState::XSigma(x)
            | mlx_gen::gen_core::BoundaryState::CleanEstimate { latent: x, .. }
            | mlx_gen::gen_core::BoundaryState::RouteSpecific { state: x, .. } => Ok(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The declared name set partitions the published `transformer_diffusers` index exactly: 644
    /// names, no audio tensor, no H3 `proj_out`, and `pdd_proj_out.{0..6}`.
    #[test]
    fn the_image_dit_names_are_the_published_644() {
        let cfg = MiniMaxH3ImageDitConfig::default();
        let names = MiniMaxH3ImageDit::names(&cfg);
        assert_eq!(names.len(), PUBLISHED_IMAGE_DIT_TENSORS);
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "duplicate names");
        assert!(!names.iter().any(|n| n.contains("audio")));
        assert!(names.iter().any(|n| n == "pdd_proj_out.5.weight"));
        assert!(names
            .iter()
            .any(|n| n == "transformer_blocks.49.adaln_proj.linear.weight"));
    }

    /// The six deltas sum to the whole unit interval, and step 0 starts at sigma 1.
    #[test]
    fn velocity_euler_deltas_walk_the_published_grid() {
        let sch = SigmaSchedule::h3_image_distilled().unwrap();
        let t = sch.timesteps();
        let deltas: Vec<f32> = (0..6)
            .map(|i| velocity_euler_delta(t, i).unwrap())
            .collect();
        assert!(deltas.iter().all(|d| *d > 0.0));
        assert!((deltas.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((deltas[0] - (1.0 - 0.967_523_7)).abs() < 1e-6);
        assert!((deltas[5] - 0.232_008_88).abs() < 1e-6);
        assert!(velocity_euler_delta(t, 6).is_err());
    }

    /// H3 video's published set is untouched: still 638, still including both audio heads.
    #[test]
    fn the_video_dit_name_set_is_unchanged() {
        let names = crate::dit::MiniMaxH3Dit::names(&crate::dit::MiniMaxH3DitConfig::default());
        assert_eq!(names.len(), crate::dit::PUBLISHED_DIT_TENSORS);
        assert!(names.iter().any(|n| n == "audio_proj_out.weight"));
    }

    /// An edit's reference rows are the only class-1 rows.
    #[test]
    fn reference_rows_are_the_held_row_class() {
        let layout = ImageLayout::edit(&[1, 0, 1], &[(2, 4)], 2, 2, [1, 2, 2]).unwrap();
        assert_eq!(image_row_classes(&layout), vec![0, 0, 0, 1, 1, 0]);
        let t2i = ImageLayout::t2i(2, 2, 2, [1, 2, 2]).unwrap();
        assert_eq!(image_row_classes(&t2i), vec![0, 0, 0]);
    }

    fn save(path: &Path, tensors: Vec<(String, Array)>, meta: &[(&str, &str)]) {
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let meta: std::collections::HashMap<String, String> = meta
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        Array::save_safetensors(refs, Some(&meta), path).unwrap();
    }

    /// A LoRA and a LoKr on block 0's `to_q`.
    fn lora_and_lokr(dir: &Path) -> Vec<mlx_gen::gen_core::AdapterSpec> {
        use mlx_gen::gen_core::{AdapterKind, AdapterSpec};
        let lora_path = dir.join("pag_lora.safetensors");
        save(
            &lora_path,
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    Array::full::<f32>(&[2, 64], &Array::from_f32(0.01)).unwrap(),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    Array::full::<f32>(&[96, 2], &Array::from_f32(0.02)).unwrap(),
                ),
            ],
            &[("alpha", "2")],
        );
        let lokr_path = dir.join("pag_lokr.safetensors");
        save(
            &lokr_path,
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_q.lokr_w1".into(),
                    Array::full::<f32>(&[12, 8], &Array::from_f32(0.01)).unwrap(),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lokr_w2".into(),
                    Array::full::<f32>(&[8, 8], &Array::from_f32(0.02)).unwrap(),
                ),
            ],
            &[("networkType", "lokr")],
        );
        vec![
            AdapterSpec::new(lora_path, 0.5, AdapterKind::Lora),
            AdapterSpec::new(lokr_path, 0.25, AdapterKind::Lokr),
        ]
    }

    /// A synthetic 2-block, 6-head DiT over the committed fixture weights. `zero_ffn` silences the
    /// feed-forwards, which leaves every block linear in its attention output.
    fn stage_dir(dir: &Path, bits: Option<i32>, zero_ffn: bool) -> std::path::PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let fixture = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/dit_block.safetensors"
        ));
        let loaded = Array::load_safetensors(fixture).unwrap();
        let mut tensors: Vec<(String, Array)> = loaded.into_iter().collect();
        if zero_ffn {
            for (name, tensor) in &mut tensors {
                if name.starts_with("transformer_blocks.") && name.ends_with(".ff.net.2.weight") {
                    *tensor = Array::zeros::<f32>(tensor.shape()).unwrap();
                }
            }
        }
        if let Some(bits) = bits {
            let pos = tensors
                .iter()
                .position(|(k, _)| k == "transformer_blocks.0.attn.to_q.weight")
                .unwrap();
            let dense = tensors.swap_remove(pos).1;
            let (wq, scales, biases) = mlx_rs::ops::quantize(&dense, Some(64), Some(bits)).unwrap();
            tensors.push(("transformer_blocks.0.attn.to_q.weight".into(), wq));
            tensors.push(("transformer_blocks.0.attn.to_q.scales".into(), scales));
            tensors.push(("transformer_blocks.0.attn.to_q.biases".into(), biases));
        }
        for head in 0..6 {
            let vals: Vec<f32> = (0..96 * 64)
                .map(|i| ((i as f32 * 0.13 + head as f32 * 0.7).sin()) * 0.02)
                .collect();
            let bias: Vec<f32> = (0..96)
                .map(|i| ((i + head) as f32 * 0.05).cos() * 0.005)
                .collect();
            tensors.push((
                format!("pdd_proj_out.{head}.weight"),
                Array::from_slice(&vals, &[96, 64]),
            ));
            tensors.push((
                format!("pdd_proj_out.{head}.bias"),
                Array::from_slice(&bias, &[96]),
            ));
        }
        save(&dir.join("model.safetensors"), tensors, &[]);
        let mut cfg_json = serde_json::json!({
            "_class_name": "MiniMaxH3ImageTransformer2DModel",
            "num_attention_heads": 4,
            "attention_head_dim": 24,
            "hidden_size": 64,
            "num_layers": 2,
            "num_refiner_layers": 2,
            "ffn_dim": 32,
            "in_channels": 24,
            "patch_size": [1, 2, 2],
            "text_dim": 40,
            "freq_dim": 16,
            "time_embed_hidden_dim": 64,
            "time_embed_dim": 48,
            "rope_freq_dim": 2,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "qk_norm_eps": 1e-5,
            "final_norm_eps": 1e-5,
            "num_pdd_heads": 6
        });
        if let Some(bits) = bits {
            cfg_json["quantization"] = serde_json::json!({
                "bits": bits,
                "group_size": 64
            });
        }
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json).unwrap(),
        )
        .unwrap();
        dir.to_path_buf()
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn image_denoiser_pag_perturbs_only_generated_suffix_across_tiers_adapters_adaln_and_stream() {
        use mlx_gen::gen_core::h3_image::minimax_h3_image_pag_capability;
        use mlx_gen::gen_core::PagConfig;

        let scratch = tempfile::tempdir().unwrap();
        let adapters = lora_and_lokr(scratch.path());

        let stage_dir = |name: &str, bits| stage_dir(&scratch.path().join(name), bits, false);

        let schedule = SigmaSchedule::h3_image_distilled().unwrap();
        let cap = minimax_h3_image_pag_capability();
        let active_pag = cap
            .resolve(Some(&PagConfig {
                scale: 1.2,
                layers: Some(vec![0]),
                ..Default::default()
            }))
            .unwrap();
        let zero_pag = cap
            .resolve(Some(&PagConfig {
                scale: 0.0,
                layers: Some(vec![0]),
                ..Default::default()
            }))
            .unwrap();

        let context = Array::from_slice(
            &(0..3 * 40)
                .map(|i| (i as f32 * 0.19).sin() * 0.4)
                .collect::<Vec<_>>(),
            &[1, 3, 40],
        );
        let edit_layout = ImageLayout::edit(&[1, 0, 1], &[(2, 2); 16], 4, 4, [1, 2, 2]).unwrap();
        let edit_rows = Array::from_slice(
            &(0..20 * 96)
                .map(|i| (i as f32 * 0.31).cos() * 0.5)
                .collect::<Vec<_>>(),
            &[1, 20, 96],
        );

        // 1. Block-0 prefix preservation on 16-reference edit (`[text(3) | refs(16) | gen(4)]`).
        let q4_dir = stage_dir("q4", Some(4));
        let mut dit_q4 = MiniMaxH3ImageDit::load_dir(&q4_dir, Dtype::Float32).unwrap();
        crate::adapters::apply_minimax_h3_image_adapters(&mut dit_q4, &adapters).unwrap();
        let denoiser_edit =
            ImageDenoiser::new(dit_q4, edit_layout.clone(), &context, schedule.clone()).unwrap();
        assert!(denoiser_edit.released_adaln_bytes() > 0);
        let mut trace_cond = ImageDitTrace {
            layers: vec![0],
            ..Default::default()
        };
        let mut trace_pert = ImageDitTrace {
            layers: vec![0],
            ..Default::default()
        };
        let _ = denoiser_edit
            .velocity_traced(0, &edit_rows, &mut trace_cond)
            .unwrap();
        let _ = denoiser_edit
            .velocity_inner(0, &edit_rows, &[0], Some(&mut trace_pert))
            .unwrap();
        let prefix = edit_layout.num_conditioning_rows();
        let seq = edit_layout.seq_len();
        let h_cond = &trace_cond.hidden[0].1;
        let h_pert = &trace_pert.hidden[0].1;
        let prefix_diff = mlx_gen::testing::max_abs_diff_f32(
            &slice_axis(h_cond, 1, 0, prefix).unwrap(),
            &slice_axis(h_pert, 1, 0, prefix).unwrap(),
        );
        let gen_diff = mlx_gen::testing::max_abs_diff_f32(
            &slice_axis(h_cond, 1, prefix, seq).unwrap(),
            &slice_axis(h_pert, 1, prefix, seq).unwrap(),
        );
        assert!(
            prefix_diff < 1e-5,
            "prefix (text + 16 refs) moved: {prefix_diff}"
        );
        assert!(
            gen_diff > 1e-4,
            "generated suffix was not perturbed: {gen_diff}"
        );

        // 2. Full 6-step denoise across dense / Q8 / Q4, LoRA + LoKr, AdaLN eviction, and rung-4
        // `DitBlockStream` windowed execution on T2I and 16-reference edit.
        let t2i_layout = ImageLayout::t2i(3, 4, 4, [1, 2, 2]).unwrap();
        let x0_t2i = Array::from_slice(
            &(0..4 * 96)
                .map(|i| (i as f32 * 0.23).sin() * 0.5)
                .collect::<Vec<_>>(),
            &[1, 4, 96],
        );
        for (label, bits) in [("dense", None), ("q8", Some(8)), ("q4", Some(4))] {
            let dir = stage_dir(&format!("tier_{label}"), bits);
            let run_t2i = |windowed: bool, pag: Option<&mlx_gen::gen_core::PagResolved>| {
                let mut dit = if windowed {
                    MiniMaxH3ImageDit::load_dir_deferred(&dir, Dtype::Float32).unwrap()
                } else {
                    MiniMaxH3ImageDit::load_dir(&dir, Dtype::Float32).unwrap()
                };
                crate::adapters::apply_minimax_h3_image_adapters(&mut dit, &adapters).unwrap();
                dit.materialize_streamed_adapters().unwrap();
                let denoiser = if windowed {
                    ImageDenoiser::new_windowed(
                        dit,
                        t2i_layout.clone(),
                        &context,
                        schedule.clone(),
                        1,
                        CancelFlag::new(),
                    )
                    .unwrap()
                } else {
                    let d = ImageDenoiser::new(dit, t2i_layout.clone(), &context, schedule.clone())
                        .unwrap();
                    assert!(d.released_adaln_bytes() > 0);
                    d
                };
                let out = denoiser
                    .denoise_with_pag(
                        &H3ImageSampler::Lcm {
                            s_noise: 1.1,
                            s_noise_end: 0.9,
                            noise_clip_std: 0.0,
                        },
                        pag,
                        17,
                        &x0_t2i,
                        &CancelFlag::new(),
                        &mut |_| {},
                    )
                    .unwrap();
                mlx_rs::transforms::eval([&out]).unwrap();
                (denoiser.forwards(), out.as_slice::<f32>().to_vec())
            };
            let (f_none, out_none) = run_t2i(false, None);
            let (f_zero, out_zero) = run_t2i(false, Some(&zero_pag));
            assert_eq!(f_none, 6);
            assert_eq!(f_zero, 6);
            assert_eq!(out_none, out_zero);

            let (f_res, out_res) = run_t2i(false, Some(&active_pag));
            let (f_win, out_win) = run_t2i(true, Some(&active_pag));
            assert_eq!(f_res, 10);
            assert_eq!(f_win, 10);
            assert_ne!(out_res, out_none);
            let max_diff = out_res
                .iter()
                .zip(&out_win)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "{label}: resident vs windowed PAG diff {max_diff}"
            );
        }

        // Also run 6-step 16-reference edit on windowed Q8, verifying reference rows never move.
        {
            let q8_dir = stage_dir("edit_q8", Some(8));
            let mut dit = MiniMaxH3ImageDit::load_dir_deferred(&q8_dir, Dtype::Float32).unwrap();
            crate::adapters::apply_minimax_h3_image_adapters(&mut dit, &adapters).unwrap();
            dit.materialize_streamed_adapters().unwrap();
            let denoiser = ImageDenoiser::new_windowed(
                dit,
                edit_layout,
                &context,
                schedule,
                1,
                CancelFlag::new(),
            )
            .unwrap();
            let packed_out = denoiser
                .denoise_with_pag(
                    &H3ImageSampler::Euler,
                    Some(&active_pag),
                    23,
                    &edit_rows,
                    &CancelFlag::new(),
                    &mut |_| {},
                )
                .unwrap();
            assert_eq!(denoiser.forwards(), 10);
            let ref_diff = mlx_gen::testing::max_abs_diff_f32(
                &slice_axis(&edit_rows, 1, 0, 16).unwrap(),
                &slice_axis(&packed_out, 1, 0, 16).unwrap(),
            );
            assert_eq!(ref_diff, 0.0, "16 reference rows must ride unchanged");
        }

        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED h3_image::dit::tests::image_denoiser_pag_perturbs_only_generated_suffix_across_tiers_adapters_adaln_and_stream");
    }

    /// `[1, rows, width]` deterministic values.
    fn wave(rows: i32, width: i32, phase: f32) -> Array {
        let values: Vec<f32> = (0..rows * width)
            .map(|i| (i as f32 * 0.19 + phase).sin() * 0.4)
            .collect();
        Array::from_slice(&values, &[1, rows, width])
    }

    /// One prompt pair of a NAG request and the ordinary runs its two branches must equal.
    struct NagCase {
        label: &'static str,
        positive: ImageLayout,
        /// The layout of a separate run with the negative caption.
        separate: ImageLayout,
        context: Array,
        negative: NegativeText,
    }

    /// Text-to-image, and an edit whose negative caption shares the positive vision rows. A separate
    /// run has the shared rows at the same positions only when both captions have the same length,
    /// so the edit keeps them equal.
    fn nag_cases() -> Vec<NagCase> {
        let t2i = |rows| ImageLayout::t2i(rows, 4, 4, [1, 2, 2]).unwrap();
        let edit =
            |tags: &[i32]| ImageLayout::edit(tags, &[(2, 2), (4, 2)], 4, 4, [1, 2, 2]).unwrap();
        let grounded = wave(5, 40, 0.0);
        let reused = concatenate_axis(
            &[&slice_axis(&grounded, 1, 0, 3).unwrap(), &wave(2, 40, 2.0)],
            1,
        )
        .unwrap();
        let case =
            |label, positive, separate, context, negative, tags: &[i32], shared_rows| NagCase {
                label,
                positive,
                separate,
                context,
                negative: NegativeText {
                    context: negative,
                    tags: tags.to_vec(),
                    shared_rows,
                },
            };
        let edit_tags = [1, 0, 0, 1, 1];
        vec![
            case(
                "t2i",
                t2i(3),
                t2i(5),
                wave(3, 40, 0.0),
                wave(5, 40, 2.0),
                &[1; 5],
                0,
            ),
            case(
                "edit",
                edit(&edit_tags),
                edit(&edit_tags),
                grounded,
                reused,
                &edit_tags,
                3,
            ),
        ]
    }

    /// Every block of a NAG step against two ordinary denoisers, one per caption, built without any
    /// NAG code: one with the positive caption, one with the negative caption in its place. `load`
    /// must give a DiT with silent feed-forwards: a block is then linear in its attention output,
    /// and an unclamped `pos + phi * (pos - neg)` can be checked on its result. The swapped
    /// `neg + phi * (neg - pos)` is refused, so captions that trade roles cannot pass.
    fn assert_nag_blocks_match_two_ordinary_runs(tier: &str, load: &dyn Fn() -> MiniMaxH3ImageDit) {
        let schedule = SigmaSchedule::h3_image_distilled().unwrap();
        let config = NagConfig {
            negative_prompt: "x".into(),
            phi: 2.0,
            tau: 20.0,
            alpha: 1.0,
        };
        let step = 2;
        for case in nag_cases() {
            let run = |layout: &ImageLayout, context: &Array| {
                ImageDenoiser::new(load(), layout.clone(), context, schedule.clone()).unwrap()
            };
            let positive = run(&case.positive, &case.context);
            let separate = run(&case.separate, &case.negative.context);
            let mut guided = run(&case.positive, &case.context);
            guided.bind_negative(&case.negative, &config).unwrap();

            let text = case.positive.num_text_tokens();
            let target = case.positive.num_conditioning_rows();
            let end = case.positive.seq_len();
            let shared = case.negative.shared_rows as i32;
            let total = end + case.separate.num_text_tokens() - shared;
            assert_eq!(guided.packed_rows(), total);
            let part = |x: &Array, from, to| slice_axis(x, 1, from, to).unwrap();
            let join = |parts: &[&Array]| concatenate_axis(parts, 1).unwrap();

            let image = wave(case.positive.num_packed_image_rows(), 96, 1.0);
            let mut trace = ImageDitTrace::new(&[0, 1]);
            guided.velocity_traced(step, &image, &mut trace).unwrap();
            let own = part(&separate.text_rows, shared, separate.text_rows.shape()[1]);
            let projected = guided.dit.projections.proj_in.forward(&image).unwrap();
            let mut hidden = join(&[&positive.text_rows, &projected, &own]);
            for (layer, got) in trace.hidden {
                assert_eq!(got.shape()[1], total);
                let p = positive
                    .block_forward(step, layer, &part(&hidden, 0, end), None)
                    .unwrap();
                let caption = join(&[&part(&hidden, 0, shared), &part(&hidden, end, total)]);
                let n = separate
                    .block_forward(
                        step,
                        layer,
                        &join(&[&caption, &part(&hidden, text, end)]),
                        None,
                    )
                    .unwrap();
                let (p_target, n_target) = (
                    part(&p, target, end),
                    part(&n, n.shape()[1] - (end - target), n.shape()[1]),
                );
                // `a + phi * (a - b)`.
                let guide = |a: &Array, b: &Array| {
                    let push = mlx_rs::ops::subtract(a, b).unwrap();
                    let push = mlx_rs::ops::multiply(&push, Array::from_f32(config.phi)).unwrap();
                    mlx_rs::ops::add(a, &push).unwrap()
                };
                let want = join(&[
                    &part(&p, 0, target),
                    &guide(&p_target, &n_target),
                    &part(&n, shared, shared + total - end),
                ]);
                let diff = mlx_gen::testing::max_abs_diff_f32(&got, &want);
                assert!(diff < 1e-4, "{tier} {} block {layer}: {diff}", case.label);
                let moved = mlx_gen::testing::max_abs_diff_f32(&p_target, &n_target);
                assert!(moved > 1e-2, "{tier} {} block {layer}: {moved}", case.label);
                let got_target = part(&got, target, end);
                let (oriented, reversed) = (
                    mlx_gen::testing::max_abs_diff_f32(&got_target, &guide(&p_target, &n_target)),
                    mlx_gen::testing::max_abs_diff_f32(&got_target, &guide(&n_target, &p_target)),
                );
                println!(
                    "{tier} {} block {layer}: target |NAG - (P + phi(P - N))| = {oriented:.3e}, \
                     |NAG - (N + phi(N - P))| = {reversed:.3e}, |P - N| = {moved:.3e}",
                    case.label
                );
                assert!(
                    reversed > 1e-2,
                    "{tier} {} block {layer}: the target follows the swapped branches",
                    case.label
                );
                // The per-block diagnostic runs the same guided block as the whole forward.
                let direct = guided.block_forward(step, layer, &hidden, None).unwrap();
                let diff = mlx_gen::testing::max_abs_diff_f32(&direct, &got);
                assert!(
                    diff < 1e-5,
                    "{tier} {} block_forward {layer}: {diff}",
                    case.label
                );
                hidden = got;
            }

            let e = guided.velocity_perturbed(step, &image, &[0]).unwrap_err();
            assert!(matches!(e, Error::Unsupported(_)), "{e}");
            assert!(guided.bind_negative(&case.negative, &config).is_err());
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn image_denoiser_nag_matches_a_two_branch_oracle_across_tiers_adapters_and_stream() {
        let scratch = tempfile::tempdir().unwrap();
        let adapters = lora_and_lokr(scratch.path());
        let schedule = SigmaSchedule::h3_image_distilled().unwrap();
        let config = NagConfig {
            negative_prompt: "x".into(),
            ..Default::default()
        };
        for (tier, bits) in [("dense", None), ("q8", Some(8)), ("q4", Some(4))] {
            let load = |dir: &Path, windowed: bool| {
                let load = if windowed {
                    MiniMaxH3ImageDit::load_dir_deferred
                } else {
                    MiniMaxH3ImageDit::load_dir
                };
                let mut dit = load(dir, Dtype::Float32).unwrap();
                crate::adapters::apply_minimax_h3_image_adapters(&mut dit, &adapters).unwrap();
                dit.materialize_streamed_adapters().unwrap();
                dit
            };
            let linear = stage_dir(&scratch.path().join(format!("{tier}_linear")), bits, true);
            assert_nag_blocks_match_two_ordinary_runs(tier, &|| load(&linear, false));

            // Six whole steps: block streaming and head chunks give the resident result, and an
            // edit's reference rows ride unchanged.
            let dir = stage_dir(&scratch.path().join(tier), bits, false);
            for case in nag_cases() {
                let image = wave(case.positive.num_packed_image_rows(), 96, 1.0);
                let run = |nag: bool, windowed: bool, budget: Option<AttentionBudget>| {
                    let (dit, layout) = (load(&dir, windowed), case.positive.clone());
                    let mut denoiser = if windowed {
                        ImageDenoiser::new_windowed(
                            dit,
                            layout,
                            &case.context,
                            schedule.clone(),
                            1,
                            CancelFlag::new(),
                        )
                    } else {
                        ImageDenoiser::new(dit, layout, &case.context, schedule.clone())
                    }
                    .unwrap();
                    if nag {
                        denoiser.bind_negative(&case.negative, &config).unwrap();
                    }
                    if let Some(budget) = budget {
                        denoiser.set_bounded_attention(budget, AttentionChunkAxis::Heads);
                    }
                    let out = denoiser
                        .denoise(&image, &CancelFlag::new(), &mut |_| {})
                        .unwrap();
                    assert_eq!(denoiser.forwards(), 6);
                    out
                };
                let off = run(false, false, None);
                let on = run(true, false, None);
                let diff = mlx_gen::testing::max_abs_diff_f32;
                let label = case.label;
                assert!(
                    diff(&on, &off) > 1e-3,
                    "{tier} {label}: NAG changed nothing"
                );
                let one_head = AttentionBudget::from_score_elements(1024, true);
                for (windowed, budget) in [(true, None), (false, Some(one_head))] {
                    let moved = diff(&run(true, windowed, budget), &on);
                    assert!(moved < 1e-4, "{tier} {label} windowed={windowed}: {moved}");
                }
                let references = case.positive.num_reference_rows();
                if references > 0 {
                    let rows = |x: &Array| slice_axis(x, 1, 0, references).unwrap();
                    assert_eq!(diff(&rows(&on), &rows(&image)), 0.0);
                }
            }
        }

        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED h3_image::dit::tests::image_denoiser_nag_matches_a_two_branch_oracle_across_tiers_adapters_and_stream");
    }

    /// SW-F405 E2 on H3 Image: `phi = 0` or `alpha = 0` is the ordinary run. Each request goes
    /// through `generate_impl`'s own NAG step ([`crate::h3_image::model::RequestNag`]) under the
    /// generator's descriptor, then on to the denoiser as `generate_impl` drives it. An inactive
    /// config names no negative caption to encode, binds nothing, reports nothing and prices no
    /// negative rows, and the denoiser runs the same six forwards over the same rows to an output
    /// bit-identical to the request without a config. An active config on the same request is the
    /// control: it encodes, binds and moves the output. A negative caption bound with an inactive
    /// config anyway is refused by the shared attention (the E2 backstop), never attended as a
    /// second branch.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn image_denoiser_inactive_nag_is_bit_identical_to_nag_off() {
        use crate::h3_image::admission::ImageRequestShape;
        use crate::h3_image::model::RequestNag;

        let scratch = tempfile::tempdir().unwrap();
        let schedule = SigmaSchedule::h3_image_distilled().unwrap();
        let steps = schedule.num_evals() as u32;
        let dir = stage_dir(&scratch.path().join("dense"), None, false);
        let load = || MiniMaxH3ImageDit::load_dir(&dir, Dtype::Float32).unwrap();
        let capabilities = crate::h3_image::model::descriptor().capabilities;
        // Every other field is valid, so the bypass is the only reason a config is not NAG.
        let config = |phi: f32, alpha: f32| NagConfig {
            negative_prompt: "x".into(),
            phi,
            tau: 2.5,
            alpha,
        };
        let request = |nag: Option<NagConfig>| {
            let mut req = mlx_gen::GenerationRequest {
                prompt: "a lighthouse at dusk".into(),
                width: 1024,
                height: 1024,
                count: 1,
                ..Default::default()
            };
            req.features.nag = nag;
            req
        };
        // An inactive config is NAG off whatever its other fields hold (the shared policy only
        // refuses non-finite numbers there), so a blank negative or an out-of-range tau beside a
        // zero strength is the ordinary run too.
        let inactive = [
            ("phi 0", config(0.0, 0.25)),
            ("alpha 0", config(4.0, 0.0)),
            ("phi 0 and alpha 0", config(0.0, 0.0)),
            (
                "phi 0, blank negative",
                NagConfig {
                    negative_prompt: String::new(),
                    ..config(0.0, 0.25)
                },
            ),
            (
                "alpha 0, tau out of range",
                NagConfig {
                    tau: 25.0,
                    ..config(4.0, 0.0)
                },
            ),
        ];
        let off_request = request(None);
        let active_request = request(Some(config(4.0, 0.25)));
        let off_shape = ImageRequestShape::from_request(&off_request).unwrap();
        assert!(off_shape.nag_prompt_tokens.is_none());
        assert!(ImageRequestShape::from_request(&active_request)
            .unwrap()
            .nag_prompt_tokens
            .is_some());
        let bits = |a: &Array| -> Vec<u32> {
            let a = a.as_dtype(Dtype::Float32).unwrap();
            a.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
        };

        for case in nag_cases() {
            let label = case.label;
            let image = wave(case.positive.num_packed_image_rows(), 96, 1.0);
            let denoiser = || {
                ImageDenoiser::new(
                    load(),
                    case.positive.clone(),
                    &case.context,
                    schedule.clone(),
                )
                .unwrap()
            };
            // `generate_impl` from its NAG step on: resolve, encode the negative caption it names
            // (the case's caption stands in for the text encoder's), bind, denoise and report. The
            // work is (encoded caption, reported NAG, packed rows, DiT forwards).
            let run = |req: &mlx_gen::GenerationRequest| {
                let nag = RequestNag::resolve(&capabilities, req).unwrap();
                let negative = nag.negative_prompt().map(|_| &case.negative);
                let mut denoiser = denoiser();
                nag.bind(&mut denoiser, negative).unwrap();
                let rows = denoiser.packed_rows();
                let out = denoiser.denoise(&image, &CancelFlag::new(), &mut |_| {});
                let work = (
                    nag.negative_prompt().map(str::to_owned),
                    nag.execution_report(steps).is_some(),
                    rows,
                    denoiser.forwards(),
                );
                (out, work)
            };

            let (off, off_work) = run(&off_request);
            let off = off.unwrap();
            assert_eq!(
                off_work,
                (None, false, case.positive.seq_len(), 6),
                "{label}"
            );
            let off_bits = bits(&off);

            for (what, nag) in &inactive {
                let req = request(Some(nag.clone()));
                assert_eq!(
                    ImageRequestShape::from_request(&req).unwrap(),
                    off_shape,
                    "{label} {what}: admission priced NAG"
                );
                let (out, work) = run(&req);
                assert_eq!(
                    work, off_work,
                    "{label} {what}: inactive NAG encoded, bound or reported a negative caption, \
                     or did extra work"
                );
                let out = out.unwrap_or_else(|e| panic!("{label} {what}: {e}"));
                assert!(
                    bits(&out) == off_bits,
                    "{label} {what}: the output is not bit-identical to NAG off"
                );
            }

            // The control: the same request with active NAG encodes and binds the negative caption
            // inside the same forwards, and moves the output.
            let (on, (encoded, reported, rows, forwards)) = run(&active_request);
            let on = on.unwrap();
            assert_eq!(encoded.as_deref(), Some("x"), "{label}");
            assert!(reported, "{label}");
            assert!(rows > off_work.2, "{label}");
            assert_eq!(forwards, off_work.3, "{label}");
            let moved = mlx_gen::testing::max_abs_diff_f32(&on, &off);
            println!(
                "{label}: inactive NAG bit-identical to NAG off; active NAG moved {moved:.3e}"
            );
            assert!(moved > 1e-3, "{label}: active NAG changed nothing");

            // The E2 backstop: an inactive config bound anyway is refused at the first attention,
            // never attended as a second branch.
            for (what, nag) in &inactive {
                let mut denoiser = denoiser();
                denoiser.bind_negative(&case.negative, nag).unwrap();
                let refused = denoiser.denoise(&image, &CancelFlag::new(), &mut |_| {});
                let refused = refused.map(|_| ()).map_err(|e| e.to_string());
                assert!(
                    matches!(&refused, Err(e) if e.contains("inactive NAG must be resolved before attention")),
                    "{label} {what}: {refused:?}"
                );
            }
        }

        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED h3_image::dit::tests::image_denoiser_inactive_nag_is_bit_identical_to_nag_off");
    }
}
