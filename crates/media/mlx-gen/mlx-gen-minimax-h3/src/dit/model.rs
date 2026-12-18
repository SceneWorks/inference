//! The **whole** `MiniMaxH3Transformer3DModel` (sc-17147): the 17 input/output projections of
//! [`crate::dit::heads`] wrapped around the block stack, the token refiner and the MM-RoPE, plus the
//! [`crate::denoise::JointVelocity`] implementation the joint loop drives.
//!
//! ```text
//! proj_in(video rows) ─┐
//! audio_proj_in(audio) ─┼─► PackedLayout::scatter ─► 50 × DitBlock ─► norm_out ─┬─► proj_out       ─► video velocity
//! context_embedder ─►   │                                                        └─► audio_proj_out ─► audio velocity
//!   token_refiner ─────┘
//! ```
//!
//! # The text stream is projected once per request, not once per step
//!
//! The reference runs `context_embedder` and the token refiner inside every `forward`, but both are
//! pure functions of the text context, which is constant across the whole denoise. [`JointDit`]
//! therefore evaluates them at construction and reuses the rows — identical arithmetic, 2 refiner
//! blocks × `num_evals` fewer. It is recorded here rather than left implicit because the reference's
//! call site makes it *look* per-step.
//!
//! # Two index tensors, not one
//!
//! The block stack gathers its modulation with `timestep_index · MODALITY_NUM + token_tag`;
//! `norm_out` gathers its shift/scale with the **bare timestep index**. Both are derived here from
//! the single `adaln_indices` the loop supplies (see
//! [`crate::dit::heads::AdaLayerNormOut::timestep_indices_from_adaln`]), so no caller can hand the
//! two halves of the model inconsistent row addressing.
//!
//! # Gather-then-project, and why that is the same model
//!
//! The reference runs both output heads over **every** row of the packed sequence and then
//! `index_select`s each modality's rows out. Both heads are row-wise affine maps, so selecting first
//! and projecting second is bit-identical arithmetic on the rows that survive and simply does not
//! compute the text rows' outputs, which the reference discards. At the shipped geometry that is a
//! few hundred rows of 5376 → 96 saved, not a numerical change.

use std::path::Path;

use mlx_rs::{Array, Dtype};

use crate::continuity::protection::{ProtectedVideo, ProtectionExecution};
use crate::residency::DitBlockStream;
use gen_core_h3::pruned_adaln::PruningIdentity;
use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{AttentionBudget, AttentionChunkAxis, AttentionPlan, BoundedAttention};
use mlx_gen::block_residency::BlockPlan;
use mlx_gen::block_stack::{BlockStackConfig, NoopBlockHooks};
use mlx_gen::gen_core::nag::{AttnNag, NagLayout};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};

use crate::denoise::{JointStep, JointVelocity, PackedLayout};
use crate::dit::adaln::{AdaLnCache, AdaLnResidency, TimestepSchedule};
use crate::dit::block::DitBlock;
use crate::dit::config::{MiniMaxH3DitConfig, MODALITY_NUM};
use crate::dit::heads::{AdaLayerNormOut, DitProjections, NormOutModulation};
use crate::dit::pruned_adaln::PrunedAdaLnRuntime;
use crate::dit::refiner::TokenRefiner;
use crate::dit::rope::{MmRope, MmRopeTables};

/// Tensors the published `transformer/` partition carries: `50 · 12 + 21 + 17`.
pub const PUBLISHED_DIT_TENSORS: usize = 638;

/// Source handles a load still owes the sc-22414 GPU-view verification (sc-23402), grouped by the
/// point in a request's residency schedule at which each group can be verified **without raising
/// the phase peak**.
///
/// A resident DiT cannot simply `materialize` its map at load: the AdaLN precompute runs over
/// `adaln_proj` alone (26.02 GB bf16) and evicts it before the block bodies (38.7 GB) are ever
/// touched, so forcing all 62 GB up front would stack the two phases the residency design keeps
/// apart. Each group is instead verified exactly where the shipped schedule first consumes it —
/// see [`JointDit::new`] — which changes *when* the bytes land, never *which* bytes are resident.
/// The handles are refcounted copies of the arrays the built modules hold, so keeping them costs
/// nothing; each group is dropped once verified.
#[derive(Debug, Clone, Default)]
pub(crate) struct UnverifiedSources {
    /// The 17 projections and the 21 refiner tensors: resident for the whole request, first
    /// consumed by [`MiniMaxH3Dit::embed_context`].
    pub(crate) head: Vec<(String, Array)>,
    /// `transformer_blocks.{i}.adaln_proj.*`: first consumed by the AdaLN precompute (or, under
    /// [`AdaLnResidency::Resident`], per step), and evicted right after the precompute.
    pub(crate) adaln: Vec<(String, Array)>,
    /// The ten body tensors of every block: first consumed by denoise step 1.
    pub(crate) body: Vec<(String, Array)>,
}

impl UnverifiedSources {
    pub(crate) fn partition(entries: Vec<(String, Array)>) -> Self {
        let mut groups = Self::default();
        for (key, array) in entries {
            let group = if key.contains(".adaln_proj.") {
                &mut groups.adaln
            } else if key.starts_with("transformer_blocks.") {
                &mut groups.body
            } else {
                &mut groups.head
            };
            group.push((key, array));
        }
        groups
    }

    /// Evaluate + verify one group and release its handles.
    pub(crate) fn verify(group: &mut Vec<(String, Array)>) -> Result<()> {
        {
            let mut named: Vec<(&str, &Array)> = group
                .iter()
                .map(|(key, array)| (key.as_str(), array))
                .collect();
            Weights::materialize_named(&mut named)?;
        }
        group.clear();
        Ok(())
    }
}

/// The full DiT — every tensor of `transformer/`.
#[derive(Debug, Clone)]
pub struct MiniMaxH3Dit {
    cfg: MiniMaxH3DitConfig,
    projections: DitProjections,
    refiner: TokenRefiner,
    /// Empty under [`LoadShape::DeferredMaterialization`] — the blocks live in `stream` instead.
    blocks: Vec<DitBlock>,
    /// `Some` under a deferred load (sc-18662, rung 4). Mutually exclusive with a populated
    /// `blocks`, which [`Self::assert_one_residency_mode`] holds.
    stream: Option<DitBlockStream>,
    rope: MmRope,
    dtype: Dtype,
    /// Source tensors not yet GPU-verified (sc-23402). Empty once [`JointDit`] has consumed the
    /// model; a deferred load only ever holds the `head` group here, its blocks being verified
    /// per window by [`DitBlockStream::materialize`].
    /// The reduced coordinate-table topology, when this checkpoint is modulation-pruned. `None`
    /// is the full timestep-MLP path.
    pruned: Option<PrunedAdaLnRuntime>,
    unverified: UnverifiedSources,
}

impl MiniMaxH3Dit {
    /// Build from an already-populated [`Weights`] map.
    ///
    /// `dtype` is the **block stack's** precision. The 17 input/output tensors are loaded at their
    /// own published dtypes instead — twelve of them ship float32 — see [`crate::dit::heads`].
    pub fn from_weights(w: &mut Weights, cfg: &MiniMaxH3DitConfig, dtype: Dtype) -> Result<Self> {
        cfg.validate()?;
        let pruned = match crate::dit::pruned_adaln::inspect(&*w, cfg)? {
            None => None,
            Some(topology) => Some(PrunedAdaLnRuntime::from_weights(&*w, &topology, cfg)?),
        };
        let (projections, refiner, blocks) = match pruned.is_some() {
            false => {
                let projections = DitProjections::from_weights(w, cfg)?;
                let refiner = TokenRefiner::from_weights(w, "token_refiner", cfg, dtype)?;
                let blocks = (0..cfg.num_layers)
                    .map(|i| {
                        DitBlock::from_weights(w, &format!("transformer_blocks.{i}"), cfg, dtype)
                    })
                    .collect::<Result<Vec<_>>>()?;
                (projections, refiner, blocks)
            }
            true => {
                let projections = DitProjections::from_weights_pruned(w, cfg)?;
                let refiner = TokenRefiner::from_weights(w, "token_refiner", cfg, dtype)?;
                // Pruned blocks are body-only: the reduced projection lives in `pruned`, not on the
                // block, and is projected from coordinates (no SiLU).
                let blocks = (0..cfg.num_layers)
                    .map(|i| {
                        DitBlock::from_weights_body_only(
                            w,
                            &format!("transformer_blocks.{i}"),
                            cfg,
                            dtype,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                (projections, refiner, blocks)
            }
        };
        Ok(Self {
            cfg: cfg.clone(),
            projections,
            refiner,
            blocks,
            stream: None,
            rope: MmRope::new(cfg.rope_freq_dim, cfg.rope_theta)?,
            dtype,
            pruned,
            // Every tensor read above, still lazy — verified group by group from `JointDit::new`.
            unverified: UnverifiedSources::partition(w.accessed_entries()),
        })
    }

    /// Evaluate + GPU-verify (sc-22414) the resident head — projections and refiner — if it has
    /// not been yet. Idempotent; called before the first consumer, [`Self::embed_context`].
    pub fn verify_head_sources(&mut self) -> Result<()> {
        UnverifiedSources::verify(&mut self.unverified.head)
    }

    /// Evaluate + GPU-verify the `adaln_proj` sources if they have not been yet — before the
    /// precompute that consumes (and then evicts) them. Peak-neutral: the precompute materializes
    /// exactly these next.
    pub fn verify_adaln_sources(&mut self) -> Result<()> {
        UnverifiedSources::verify(&mut self.unverified.adaln)
    }

    /// Evaluate + GPU-verify the block bodies if they have not been yet — after the AdaLN
    /// eviction, before step 1. Peak-neutral: step 1 holds every body tensor at once regardless.
    pub fn verify_body_sources(&mut self) -> Result<()> {
        UnverifiedSources::verify(&mut self.unverified.body)
    }

    /// Source tensors still awaiting verification, as `[head, adaln, body]` counts — the
    /// observable the sc-23402 accounting test pins (`tests/dit_io.rs`).
    pub fn unverified_source_counts(&self) -> [usize; 3] {
        [
            self.unverified.head.len(),
            self.unverified.adaln.len(),
            self.unverified.body.len(),
        ]
    }

    /// Load **only** the 38 non-block tensors and describe the 600 block ones — rung 4's
    /// [`LoadShape::DeferredMaterialization`](mlx_gen::gen_core::LoadShape::DeferredMaterialization)
    /// loader (sc-18662).
    ///
    /// The 17 input/output projections and the 21-tensor token refiner stay resident for the whole
    /// request; see [`crate::residency`] for why windowing them would cost more than it bounds.
    /// Everything under `transformer_blocks.` is left unread, so a `bf16` install that would map
    /// 66.28 GB resident maps the projections and the refiner instead.
    ///
    /// The [`Weights`] map is dropped before returning. It is only lazily-mapped handles, but a
    /// retained one would keep every block tensor reachable and make the first window's release
    /// free nothing — the exact failure `run_windowed`'s contract names.
    pub fn load_dir_deferred(dir: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let text = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&config_path),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&config_path)
        )
        .map_err(|e| {
            Error::Msg(format!(
                "minimax-h3 dit: reading {}: {e}",
                config_path.display()
            ))
        })?;
        let cfg = MiniMaxH3DitConfig::from_diffusers_json(&text)?;
        cfg.validate()?;
        let stream = DitBlockStream::new(dir, dtype, cfg.clone())?;

        let (projections, refiner, pruned, unverified) = {
            let mut w = crate::dit::heads::open_dit_weights(dir)?;
            let pruned = match crate::dit::pruned_adaln::inspect(&w, &cfg)? {
                None => None,
                Some(topology) => Some(PrunedAdaLnRuntime::from_weights(&w, &topology, &cfg)?),
            };
            let projections = if pruned.is_some() {
                DitProjections::from_weights_pruned(&mut w, &cfg)?
            } else {
                DitProjections::from_weights(&mut w, &cfg)?
            };
            let refiner = TokenRefiner::from_weights(&mut w, "token_refiner", &cfg, dtype)?;
            // The head tensors only: nothing under `transformer_blocks.` was read (the pruned
            // reduced projections are tiny and load eagerly alongside the head).
            let unverified = UnverifiedSources::partition(w.accessed_entries());
            (projections, refiner, pruned, unverified)
        };

        Ok(Self {
            cfg: cfg.clone(),
            projections,
            refiner,
            blocks: Vec::new(),
            stream: Some(stream),
            rope: MmRope::new(cfg.rope_freq_dim, cfg.rope_theta)?,
            dtype,
            pruned,
            unverified,
        })
    }

    /// The block stream backing a deferred load, or `None` for a resident one.
    pub fn stream(&self) -> Option<&DitBlockStream> {
        self.stream.as_ref()
    }

    /// Whether this load defers block materialization.
    pub fn is_deferred(&self) -> bool {
        self.stream.is_some()
    }

    /// Evaluate the adapter residuals a deferred load holds for its streamed blocks (SW-7096).
    /// A no-op on a resident load, whose residuals live on its blocks.
    pub fn materialize_streamed_adapters(&self) -> Result<()> {
        match &self.stream {
            Some(stream) => stream.adapters().materialize(),
            None => Ok(()),
        }
    }

    /// The two residency modes are mutually exclusive, and a load that satisfied both would bound
    /// nothing while reporting that it did.
    fn assert_one_residency_mode(&self) -> Result<()> {
        match (&self.stream, self.blocks.is_empty()) {
            (Some(_), true) | (None, false) => Ok(()),
            (Some(_), false) => Err(Error::Msg(
                "minimax-h3 dit: a deferred load is holding resident blocks; rung 4 would bound                  nothing"
                    .into(),
            )),
            (None, true) => Err(Error::Msg(
                "minimax-h3 dit: a resident load has no blocks and no stream".into(),
            )),
        }
    }

    /// Load `transformer/` (or `transformer_ref/`) from a snapshot root: its `config.json` and its
    /// shards.
    pub fn load(root: impl AsRef<Path>, partition: &str, dtype: Dtype) -> Result<Self> {
        Self::load_dir(root.as_ref().join(partition), dtype)
    }

    /// Load from an already-resolved component directory.
    ///
    /// The seam a **tiered** install needs (sc-17150): a `q4` / `q8` DiT is staged from the
    /// `SceneWorks/minimax-h3-mlx` mirror and does not sit under the snapshot root at all, so there
    /// is no `(root, partition)` pair that names it. Packed tensors are detected per-Linear on
    /// `{base}.scales` ([`crate::quant`]), so this one call loads every tier with no branch.
    pub fn load_dir(dir: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let text = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&config_path),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&config_path)
        )
        .map_err(|e| {
            Error::Msg(format!(
                "minimax-h3 dit: reading {}: {e}",
                config_path.display()
            ))
        })?;
        let cfg = MiniMaxH3DitConfig::from_diffusers_json(&text)?;
        let mut w = crate::dit::heads::open_dit_weights(dir)?;
        Self::from_weights(&mut w, &cfg, dtype)
    }

    /// Every tensor name the DiT consumes — the published 638 at the shipped geometry.
    ///
    /// The exhaustive mapping: any `transformer/` tensor outside this set would be silently ignored,
    /// which is the failure mode this list exists to make testable.
    pub fn names(cfg: &MiniMaxH3DitConfig) -> Vec<String> {
        let mut v = DitProjections::names();
        v.extend(TokenRefiner::names("token_refiner", cfg));
        for i in 0..cfg.num_layers {
            v.extend(DitBlock::names(&format!("transformer_blocks.{i}")));
        }
        v
    }

    /// The geometry in force.
    pub fn config(&self) -> &MiniMaxH3DitConfig {
        &self.cfg
    }

    /// The block stack's precision.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The 17 input/output projections.
    pub fn projections(&self) -> &DitProjections {
        &self.projections
    }

    /// Blocks the forward will run — the resident stack's length, or the streamed stack's declared
    /// depth. A deferred load runs all 50 without ever holding them.
    pub fn num_layers(&self) -> usize {
        match &self.stream {
            Some(stream) => stream.n_blocks(),
            None => self.blocks.len(),
        }
    }

    /// Blocks currently materialized. `0` under a deferred load, which is the residency claim.
    pub fn resident_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The materialized block stack — empty under a deferred load.
    ///
    /// Exposed for the rung-4 residency harness, which needs to walk the resident arm through the
    /// **same** per-block call the windowed arm walks so the two differ in one variable only.
    pub fn blocks(&self) -> &[DitBlock] {
        &self.blocks
    }

    /// Whether every block still holds its AdaLN projection.
    ///
    /// **`false` under a deferred load**, and that is the honest answer rather than a vacuous
    /// `all()` over an empty stack: a streamed block is materialized body-only, so no block holds a
    /// projection at any instant. `[].iter().all(..)` returns `true`, which would report a deferred
    /// load as pre-eviction.
    pub fn holds_adaln(&self) -> bool {
        !self.blocks.is_empty() && self.blocks.iter().all(DitBlock::holds_adaln)
    }

    /// `context_embedder` then the token refiner — the text rows of the packed sequence.
    ///
    /// `context` is `[1, num_text_tokens, text_dim]`, the text encoder's select-layer hidden state.
    pub fn embed_context(&self, context: &Array) -> Result<Array> {
        let s = context.shape();
        if s.len() != 3 || s[0] != 1 || s[2] != self.cfg.text_dim {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the text context must be [1, num_text_tokens, {}], got {s:?}",
                self.cfg.text_dim
            )));
        }
        let embedded = self.projections.context_embedder.forward(context)?;
        self.refiner.forward(&embedded.as_dtype(self.dtype)?)
    }

    /// The timestep embedding, as the closure [`AdaLnCache::precompute`] consumes — the full MLP on
    /// the unpruned path, interpolated table coordinates on a pruned one.
    pub fn embed_timesteps(&self, timesteps: &[f32]) -> Result<Array> {
        match (&self.projections.time_embedder, &self.pruned) {
            (Some(embedder), _) => embedder.forward(timesteps),
            (None, Some(pruned)) => pruned.coords(timesteps),
            (None, None) => Err(Error::Msg(
                "minimax-h3 dit: no timestep embedding is present".into(),
            )),
        }
    }

    /// The content identity of this checkpoint's pruning operands, or `None` on the unpruned path.
    pub fn pruning_identity(&self) -> Option<PruningIdentity> {
        self.pruned.as_ref().map(PrunedAdaLnRuntime::identity)
    }

    /// Which AdaLN modulation topology this checkpoint presents — the axis the strict adapter
    /// install ([`crate::adapters`]) classifies unmatched targets against.
    pub fn adapter_surface(&self) -> crate::adapters::AdaLnSurface {
        match self.pruned {
            Some(_) => crate::adapters::AdaLnSurface::PrunedCurve,
            None => crate::adapters::AdaLnSurface::FullTimestepMlp,
        }
    }

    /// Refuse a compatibility mismatch: `Err` when this DiT is not pruned, or when its pruning
    /// identity differs from `expected`.
    pub fn ensure_pruning_identity(&self, expected: &PruningIdentity) -> Result<()> {
        match self.pruning_identity() {
            Some(identity) if &identity == expected => Ok(()),
            Some(identity) => Err(Error::Msg(format!(
                "minimax-h3 dit: pruning identity mismatch (got {identity:?}, expected {expected:?})"
            ))),
            None => Err(Error::Msg(
                "minimax-h3 dit: this DiT is not a pruned topology".into(),
            )),
        }
    }

    /// **One whole model evaluation**, in the reference's own argument shape.
    ///
    /// This is `MiniMaxH3Transformer3DModel.forward` minus the parts a caller already owns: the text
    /// rows arrive already embedded and refined ([`Self::embed_context`], constant across a run) and
    /// the modulation arrives already projected. Everything else — the two patch projections, the
    /// scatter, the 50 blocks, `norm_out` and the two output heads — happens here, so
    /// `tests/dit_io.rs` can compare it against the reference's own whole-model golden and
    /// [`JointDit`] is a thin adapter over it rather than a second implementation.
    ///
    /// Taking the three index tensors as slices rather than a [`PackedLayout`] is what makes that
    /// comparison possible at all: the reference's fixture is dumped at a tiny geometry that
    /// [`crate::denoise::JointGeometry`] correctly refuses to build (3 latent frames is not `5n + 2`).
    pub fn forward_packed(
        &self,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
    ) -> Result<(Array, Array)> {
        self.forward_packed_bounded(packed, blocks, norm_out, BoundedAttention::UNBOUNDED)
    }

    /// [`Self::forward_packed`] under an explicit [`BoundedAttention`] — the rung-3 seam (sc-18661).
    ///
    /// The plan reaches all 50 blocks and nothing else. The **token refiner is deliberately not on
    /// this path**, and that is arithmetic rather than an omission: it runs once per request over the
    /// text rows alone, so its score domain is `B·H·Sq·Sk = 1·56·N²` for a prompt of `N` tokens, which
    /// stays under [`mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET`]'s 64 Mi for every prompt
    /// below 1 090 tokens and is 0.4 % of one block's domain at the shipped 19 574-row sequence. A
    /// bounded plan there would never engage; threading it would publish a lever with an empty domain.
    pub fn forward_packed_bounded(
        &self,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        bounded: BoundedAttention<'_>,
    ) -> Result<(Array, Array)> {
        self.forward_packed_windowed(packed, blocks, norm_out, bounded, None)
    }

    /// [`Self::forward_packed_bounded`] over a **windowed** block schedule — rung 4 (sc-18662).
    ///
    /// `window` is `Some((plan, cancel))` under a deferred load and `None` under a resident one.
    /// Identical arithmetic either way: the same `DitBlock::forward_bounded` on the same modulation
    /// in the same order, with the only difference being when each block's weights exist. That is
    /// what lets `tests/block_window.rs` compare the two arms against each other rather than against
    /// a golden.
    ///
    /// Passing a plan to a resident load, or omitting one on a deferred load, is a typed error
    /// rather than a silent fallback: both mean the caller believes a residency mode the model is
    /// not in, and the wrong one bounds nothing while reporting that it does.
    pub fn forward_packed_windowed(
        &self,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        bounded: BoundedAttention<'_>,
        window: Option<(&BlockPlan, &CancelFlag)>,
    ) -> Result<(Array, Array)> {
        self.forward_packed_windowed_with_attention(
            packed,
            blocks,
            norm_out,
            bounded,
            window,
            BlockAttention::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_packed_windowed_with_attention(
        &self,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        bounded: BoundedAttention<'_>,
        window: Option<(&BlockPlan, &CancelFlag)>,
        attention: BlockAttention<'_>,
        mut trace: Option<&mut Vec<(usize, Array)>>,
    ) -> Result<(Array, Array)> {
        if attention.nag.is_some() && attention.veda.is_some() {
            return Err(Error::Unsupported(
                "minimax-h3: NAG cannot be combined with Veda sparse attention".into(),
            ));
        }
        if let BlockModulation::Cached(cache) = blocks {
            if cache.pruning_identity() != self.pruning_identity() {
                return Err(Error::Msg(
                    "minimax-h3: cached modulation pruning identity mismatch".into(),
                ));
            }
        }
        // 1. Per-modality input projections. The two patch projections are float32 in the published
        //    checkpoint; the text stream sets the packed sequence's dtype, as in the reference.
        let stream = packed.text_rows.dtype();
        let video = self
            .projections
            .proj_in
            .forward(packed.video_rows)?
            .as_dtype(stream)?;
        let audio = self
            .projections
            .audio_proj_in
            .forward(packed.audio_rows)?
            .as_dtype(stream)?;
        let mut x = scatter_rows(
            packed.text_rows,
            &video,
            &audio,
            packed.text_indices,
            packed.video_indices,
            packed.audio_indices,
        )?;

        // 2. The stack.
        x = match window {
            None => {
                self.assert_one_residency_mode()?;
                let mut x = x;
                for (layer, block) in self.blocks.iter().enumerate() {
                    x = self.run_block(block, layer, x, packed, blocks, bounded, attention)?;
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.push((layer, x.clone()));
                    }
                }
                x
            }
            Some(_) if trace.is_some() => {
                return Err(Error::Msg(
                    "minimax-h3 dit: a block trace needs a resident stack".into(),
                ))
            }
            Some((plan, cancel)) => {
                self.run_windowed_stack(x, packed, blocks, bounded, plan, cancel, attention)?
            }
        };

        // 3. The shared output norm, then the two heads over their own rows. Gathering before
        //    projecting is bit-identical to the reference's project-then-gather (both heads are
        //    row-wise affine maps) and skips the text rows' outputs, which it discards.
        let x = self
            .projections
            .norm_out
            .apply(&x, norm_out, packed.timestep_indices)?;
        let seq_len = x.shape()[1];
        let video_out =
            self.projections
                .proj_out
                .forward(&gather_rows(&x, packed.video_indices, seq_len)?)?;
        let audio_out = self.projections.audio_proj_out.forward(&gather_rows(
            &x,
            packed.audio_indices,
            seq_len,
        )?)?;
        Ok((video_out, audio_out))
    }
}

#[derive(Clone, Copy)]
struct ProtectionAttention<'a> {
    plan: &'a gen_core_h3::h3_protection::H3ProtectionPlan,
    step: usize,
    first_target: usize,
    trailing_start: Option<usize>,
    applied: &'a std::cell::RefCell<ProtectionExecution>,
}

#[derive(Clone, Copy, Default)]
struct BlockAttention<'a> {
    veda: Option<(&'a crate::veda::VedaRuntime, usize)>,
    protection: Option<ProtectionAttention<'a>>,
    nag: Option<AttnNag<'a>>,
}

impl MiniMaxH3Dit {
    /// One block of the stack, under either residency mode.
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        block: &DitBlock,
        layer: usize,
        x: Array,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        bounded: BoundedAttention<'_>,
        attention: BlockAttention<'_>,
    ) -> Result<Array> {
        let scene = attention
            .protection
            .map(|scope| {
                scope.plan.attention_layout(
                    scope.step,
                    layer,
                    scope.first_target,
                    scope.trailing_start,
                )
            })
            .transpose()?
            .flatten();
        let effects = super::layers::AttentionEffects {
            veda: attention.veda.map(|(v, step)| (v, layer, step)),
            protection: scene.as_ref(),
            pag_prefix_len: None,
            nag: attention.nag,
        };
        let output = match blocks {
            BlockModulation::Cached(cache) => block.forward_effects(
                &x,
                cache.modulation(layer)?,
                packed.adaln_indices,
                &self.rope,
                packed.tables,
                bounded,
                effects,
            ),
            BlockModulation::Temb(temb) => {
                let modulation = if let Some(pruned) = &self.pruned {
                    pruned.block_modulation(layer, temb)?
                } else {
                    block.modulation(temb)?
                };
                block.forward_effects(
                    &x,
                    &modulation,
                    packed.adaln_indices,
                    &self.rope,
                    packed.tables,
                    bounded,
                    effects,
                )
            }
        }?;
        if let (Some(_), Some(scope)) = (scene, attention.protection) {
            scope.applied.borrow_mut().balanced_layers_by_step[scope.step].push(layer);
        }
        Ok(output)
    }

    /// The 50 blocks over a bounded window, through the shared driver.
    ///
    /// [`BlockModulation::Temb`] is **refused** here, and that is the rung's shape rather than an
    /// omission: the `Temb` arm calls `DitBlock::modulation`, which needs `adaln_proj`, and a window
    /// that materialized `adaln_proj` would re-read 39.3 % of the DiT every step for a table the
    /// precompute already holds (see [`crate::residency`]). A deferred load projects its
    /// modulation once through `block_stream::precompute_adaln_windowed` and denoises from the
    /// cache.
    #[allow(clippy::too_many_arguments)]
    fn run_windowed_stack(
        &self,
        x: Array,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        bounded: BoundedAttention<'_>,
        plan: &BlockPlan,
        cancel: &CancelFlag,
        attention: BlockAttention<'_>,
    ) -> Result<Array> {
        let stream = self.stream.as_ref().ok_or_else(|| {
            Error::Msg(
                "minimax-h3 dit: a block window was supplied to a RESIDENT load. Load with                  `load_dir_deferred` for rung 4, or drop the window."
                    .into(),
            )
        })?;
        self.assert_one_residency_mode()?;
        let BlockModulation::Cached(cache) = blocks else {
            return Err(Error::Msg(
                "minimax-h3 dit: a windowed stack needs the precomputed AdaLN cache; the resident                  `Temb` arm projects per block and would pull adaln_proj into every window"
                    .into(),
            ));
        };
        if plan.n_blocks() != stream.n_blocks() {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the block plan covers {} blocks, the streamed stack has {}",
                plan.n_blocks(),
                stream.n_blocks()
            )));
        }
        if cache.num_layers() != stream.n_blocks() {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the AdaLN cache carries {} layers, the streamed stack has {}",
                cache.num_layers(),
                stream.n_blocks()
            )));
        }

        let stack = stream.block_stack()?;
        let config = BlockStackConfig::windowed(plan.window());
        let (hidden, _diag) = stack.run_streamed(
            0,
            &config,
            cancel,
            x,
            &mut NoopBlockHooks,
            || stream.open(),
            |view, layer| stream.materialize(view, layer),
            // LOAD-BEARING: MLX is lazy, so the carried activation still references this window's
            // weights until it is forced. Measured elsewhere at 8.0 MiB with the guard against
            // 238.4 MiB without, with correct output either way — silent, not loud.
            |hidden: &Array| mlx_gen::exec_policy::materialize(hidden),
            |block, hidden, _kv, ctx| {
                self.run_block(
                    block,
                    ctx.local_index,
                    hidden,
                    packed,
                    BlockModulation::Cached(cache),
                    bounded,
                    attention,
                )
            },
        )?;
        Ok(hidden)
    }
}

/// The DiT's LoRA target surface (sc-18724): `transformer_blocks.{i}.…` and `token_refiner.…`,
/// spelled exactly as the published diffusers checkpoint — and therefore exactly as the lightx2v
/// turbo LoRAs key their 624 factors.
///
/// **The 17 input/output projections of [`DitProjections`] are not on this surface.** They are
/// [`crate::dit::heads::LinearBias`], a raw weight/bias pair rather than an
/// [`AdaptableLinear`], because they are the mixed-precision half of the checkpoint (twelve ship
/// float32) and [`crate::dit::heads`] reads them with a bare `Weights::require` precisely so a
/// packed tensor cannot be loaded as floats (sc-14980). No published MiniMax-H3 adapter targets
/// them; one that did would surface in `unmatched_paths` and fail the strict install rather than
/// fold onto nothing. See [`crate::adapters`].
impl AdaptableHost for MiniMaxH3Dit {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["transformer_blocks", i, rest @ ..] => {
                // SW-7096: a deferred load holds no blocks; its residuals go to the stream, which
                // re-applies them to each block a window rebuilds.
                if let Some(stream) = self.stream.as_mut() {
                    // The video surface keeps `adaln_proj` non-addressable (sc-26688), on both
                    // residency modes, so a deferred load must not admit what a resident one
                    // refuses.
                    if rest.first() == Some(&"adaln_proj") {
                        return None;
                    }
                    return stream.adaptable_mut(path);
                }
                let idx: usize = i.parse().ok()?;
                self.blocks.get_mut(idx)?.adaptable_mut(rest)
            }
            ["token_refiner", rest @ ..] => self.refiner.adaptable_mut(rest),
            _ => None,
        }
    }
}

/// Everything one [`MiniMaxH3Dit::forward_packed`] needs besides the weights and the modulation.
#[derive(Debug)]
pub struct PackedForward<'a> {
    /// `[1, video_indices.len(), in_channels · prod(patch)]`, conditioning rows first.
    pub video_rows: &'a Array,
    /// `[1, audio_indices.len(), audio_in_channels]`, channel-major.
    pub audio_rows: &'a Array,
    /// `[1, text_indices.len(), hidden_size]` — already `context_embedder` + `token_refiner`.
    pub text_rows: &'a Array,
    /// `[seq_len]` — `timestep_index · MODALITY_NUM + token_tag`, what the blocks gather with.
    pub adaln_indices: &'a Array,
    /// `[seq_len]` — the **bare** timestep index, what `norm_out` gathers with.
    pub timestep_indices: &'a Array,
    /// MM-RoPE tables over the packed sequence's position grid.
    pub tables: &'a MmRopeTables,
    /// Rows the text condition occupies.
    pub text_indices: &'a [i32],
    /// Rows the video stream occupies — conditioning rows first, and **discontiguous**.
    pub video_indices: &'a [i32],
    /// Rows the audio stream occupies.
    pub audio_indices: &'a [i32],
}

/// Where a [`MiniMaxH3Dit::forward_packed`] takes its per-block modulation from.
#[derive(Debug, Clone, Copy)]
pub enum BlockModulation<'a> {
    /// The precomputed table sc-17145's eviction leaves behind.
    Cached(&'a AdaLnCache),
    /// A live timestep embedding or pruned coordinates, projected per block — the resident path.
    Temb(&'a Array),
}

/// Scatter `concat(text, video, audio)` into one `[1, seq_len, F]` packed sequence.
///
/// The same single-gather-through-an-inverse-permutation
/// [`PackedLayout::scatter`] performs, expressed over the three index **slices** so a fixture
/// geometry that [`crate::denoise::JointGeometry`] refuses to build can still be driven. The
/// duplicate/coverage checks are kept: a row claimed twice, or not at all, is an error rather than
/// a sequence with a stale value in it.
fn scatter_rows(
    text: &Array,
    video: &Array,
    audio: &Array,
    text_indices: &[i32],
    video_indices: &[i32],
    audio_indices: &[i32],
) -> Result<Array> {
    let seq_len = (text_indices.len() + video_indices.len() + audio_indices.len()) as i32;
    let mut inverse = vec![-1i32; seq_len as usize];
    for (source, &dest) in text_indices
        .iter()
        .chain(video_indices)
        .chain(audio_indices)
        .enumerate()
    {
        if dest < 0 || dest >= seq_len {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: row {dest} is outside [0, {seq_len}); MLX scatters out of bounds \
                 silently"
            )));
        }
        if inverse[dest as usize] != -1 {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: row {dest} is claimed by two index tensors"
            )));
        }
        inverse[dest as usize] = source as i32;
    }
    for (block, rows, what) in [
        (text, text_indices.len(), "text"),
        (video, video_indices.len(), "video"),
        (audio, audio_indices.len(), "audio"),
    ] {
        let s = block.shape();
        if s.len() != 3 || s[0] != 1 || s[1] != rows as i32 {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the {what} block must be [1, {rows}, hidden], got {s:?}"
            )));
        }
    }
    let sources = mlx_rs::ops::concatenate_axis(&[text.clone(), video.clone(), audio.clone()], 1)?;
    let perm = Array::from_slice(&inverse, &[seq_len]);
    Ok(sources.take_axis(&perm, 1)?)
}

/// Gather one modality's rows out of the packed sequence, bounds-checked on the host because MLX
/// gathers out of bounds silently.
fn gather_rows(packed: &Array, rows: &[i32], seq_len: i32) -> Result<Array> {
    if rows.is_empty() {
        return Err(Error::Msg("minimax-h3 dit: cannot gather zero rows".into()));
    }
    if let Some(bad) = rows.iter().find(|&&r| r < 0 || r >= seq_len) {
        return Err(Error::Msg(format!(
            "minimax-h3 dit: row {bad} is outside [0, {seq_len}); MLX gathers out of bounds \
             silently rather than failing"
        )));
    }
    let idx = Array::from_slice(rows, &[rows.len() as i32]);
    Ok(packed.take_axis(&idx, 1)?)
}

/// How a [`JointDit`] sources its per-block modulation.
#[derive(Debug, Clone)]
enum Modulation {
    /// The whole schedule projected up front and `adaln_proj` released — sc-17145's 26.02 GB lever.
    Cached(Box<AdaLnCache>),
    /// The projections kept loaded and re-run per step from the four row-class timesteps.
    Resident,
}

/// The DiT as the joint denoise loop's velocity model.
///
/// Holds everything that is constant across a request — the rotary tables, the refined text rows,
/// the modulation source and the two per-row index tensors — so a step is exactly "project, scatter,
/// 50 blocks, norm, two heads".
pub struct JointDit {
    protected_video: Option<ProtectedVideo>,
    veda_report: Option<crate::veda::ReportSink>,
    veda: Option<crate::veda::VedaRuntime>,
    dit: MiniMaxH3Dit,
    layout: PackedLayout,
    tables: MmRopeTables,
    text_rows: Array,
    modulation: Modulation,
    /// `Some` under [`Modulation::Cached`] — the whole schedule's `norm_out` shift/scale, projected
    /// from the same `temb` the block stack's table was. `None` under [`Modulation::Resident`],
    /// where the table moves every step and is rebuilt inside `forward`.
    norm_out_modulation: Option<NormOutModulation>,
    /// Non-`None` only in [`Modulation::Resident`]: the per-request local AdaLN index, which is
    /// `row_class · MODALITY_NUM + token_tag` rather than the global schedule's row.
    resident_adaln_indices: Option<Array>,
    /// Bytes of `adaln_proj` weight released by the eviction, 0 when resident.
    released_bytes: usize,
    /// `adaln_proj` source tensors still awaiting their sc-22414 GPU-view verification **at the
    /// moment the residency branch ran** — read inside the branch, before the precompute and its
    /// eviction. See [`Self::adaln_unverified_at_eviction`].
    adaln_unverified_at_eviction: usize,
    forwards: usize,
    /// The rung-3 plan every step's block stack runs under (sc-18661).
    ///
    /// Stored decomposed rather than as a [`BoundedAttention`] because that type borrows the cancel
    /// flag, and a self-referential borrow is not expressible on this struct. Reassembled per step.
    attention_budget: AttentionBudget,
    attention_axis: AttentionChunkAxis,
    attention_cancel: Option<CancelFlag>,
    /// `Some` under rung 4 (sc-18662): the per-step block window the stack runs over. `None` is the
    /// resident stack. Set by [`JointDit::new_windowed`] and never afterwards — a residency mode
    /// that could change mid-request would leave half a render bounded.
    block_window: Option<BlockPlan>,
    /// The cancel flag `run_windowed` checks at every window boundary. Rung 4 is the *other* place
    /// (with rung 3's chunk boundaries) a cancel can land inside a single DiT forward.
    window_cancel: CancelFlag,
    /// The negative caption of an active NAG request ([`Self::bind_negative`], SW-7522).
    nag: Option<VideoNag>,
}

/// What [`JointDit::bind_negative`] adds to a request: the NAG settings, the packed-row roles, and
/// the rows the negative caption appends after the generated video.
struct VideoNag {
    config: NagConfig,
    layout: NagLayout,
    /// The layout's text rows, then the appended caption rows `seq_len..`.
    text_indices: Vec<i32>,
    /// `[added]` row class of every appended row: the text rows' class,
    /// [`crate::denoise::RowClass::Video`].
    classes: Array,
    /// `[added]` modality tag of every appended row.
    tags: Array,
}

impl JointDit {
    /// Build the velocity model for one request.
    ///
    /// * `context` — `[1, num_text_tokens, text_dim]` from the text encoder;
    /// * `schedule` — the run's [`TimestepSchedule`], from
    ///   [`crate::denoise::adaln_schedule`];
    /// * `residency` — [`AdaLnResidency::PrecomputeAndEvict`] projects the whole schedule up front
    ///   and releases 26.02 GB of `adaln_proj`; [`AdaLnResidency::Resident`] keeps them and projects
    ///   the four row-class timesteps per step.
    ///
    /// Consumes the model because the eviction mutates it irreversibly.
    ///
    /// # Where the load is GPU-verified (sc-23402)
    ///
    /// A resident load's source tensors are verified against the sc-22414 stale-view defect in
    /// three groups, each immediately before the shipped schedule first consumes it, so the check
    /// moves no residency: the head before [`MiniMaxH3Dit::embed_context`], `adaln_proj` before the
    /// precompute that reads and evicts it, and the block bodies after that eviction — the first
    /// point at which they are the whole of what step 1 holds. See
    /// [`MiniMaxH3Dit::verify_body_sources`].
    pub fn new(
        mut dit: MiniMaxH3Dit,
        layout: PackedLayout,
        context: &Array,
        schedule: TimestepSchedule,
        residency: AdaLnResidency,
    ) -> Result<Self> {
        if schedule.num_row_classes() != crate::denoise::NUM_ROW_CLASSES {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the schedule declares {} row classes, expected {}",
                schedule.num_row_classes(),
                crate::denoise::NUM_ROW_CLASSES
            )));
        }
        dit.verify_head_sources()?;
        let (text_rows, tables) = Self::embed_layout(&dit, &layout, context)?;

        // Both residencies consume `adaln_proj` next: the precompute reads all of it at once, the
        // resident sampler reads it per step. Verify it here, once, before either.
        dit.verify_adaln_sources()?;
        let (modulation, norm_out_modulation, resident_adaln_indices, released_bytes, unverified) =
            if let Some(pruned) = dit
                .pruned
                .as_ref()
                .filter(|_| residency == AdaLnResidency::PrecomputeAndEvict)
            {
                // Preserve the requested residency: state-dependent samplers still use the
                // Resident arm below and interpolate their actual per-evaluation timesteps.
                let unverified = dit.unverified_source_counts()[1];
                let coords = pruned.coords(schedule.distinct_timesteps())?;
                let norm_out = pruned.final_projection().modulation(&coords)?;
                // Force it before the first step; the same lazy-eval discipline as the full path.
                mlx_gen::exec_policy::materialize_all([&norm_out.shift, &norm_out.scale])?;
                let cache = pruned.precompute(schedule, dit.num_layers())?;
                (
                    Modulation::Cached(Box::new(cache)),
                    Some(norm_out),
                    None,
                    0,
                    unverified,
                )
            } else {
                match residency {
                    AdaLnResidency::PrecomputeAndEvict => {
                        // Read INSIDE the branch, before the eviction: `unverified.adaln` holds
                        // refcounted handles on the very buffers `precompute_and_evict` is about to
                        // release, so verifying them afterwards would force 26 GB the eviction had
                        // just freed back into residency. The ordering is the invariant, not the
                        // call.
                        let unverified = dit.unverified_source_counts()[1];
                        // The timestep embedding is captured out of the closure so `norm_out`'s own
                        // table is projected from the SAME `temb` the block stack's was — a second
                        // `embed_timesteps` call would be a second chance to bind the wrong
                        // timesteps.
                        let mut captured: Option<Array> = None;
                        let embedder = dit.projections.time_embedder.clone();
                        let (cache, released) = AdaLnCache::precompute_and_evict(
                            &mut dit.blocks,
                            schedule,
                            residency,
                            |timesteps| {
                                let temb = embedder
                                    .as_ref()
                                    .ok_or_else(|| {
                                        Error::Msg(
                                            "minimax-h3 dit: the precompute needs the timestep MLP"
                                                .into(),
                                        )
                                    })?
                                    .forward(timesteps)?;
                                captured = Some(temb.clone());
                                Ok(temb)
                            },
                        )?;
                        let temb = captured.ok_or_else(|| {
                            Error::Msg(
                                "minimax-h3 dit: the AdaLN precompute did not evaluate the \
                                 timestep embedding"
                                    .into(),
                            )
                        })?;
                        let norm_out = dit.projections.norm_out.modulation(&temb)?;
                        // Force it, for the same reason the AdaLN precompute forces its own tables:
                        // an unevaluated node would defer this work into the first step's timing and
                        // hold `temb` alive for the whole run.
                        mlx_gen::exec_policy::materialize_all([&norm_out.shift, &norm_out.scale])?;
                        (
                            Modulation::Cached(Box::new(cache)),
                            Some(norm_out),
                            None,
                            released,
                            unverified,
                        )
                    }
                    AdaLnResidency::Resident => {
                        // The same reading, on the branch that never evicts: the resident sampler
                        // reads `adaln_proj` per step, so it too must be verified before this point.
                        let unverified = dit.unverified_source_counts()[1];
                        // One temb row per ROW CLASS, rebuilt per step; the index tensors are
                        // therefore the local `row_class · MODALITY_NUM + tag`, which is constant
                        // across steps because neither the class nor the tag of a row ever moves.
                        let classes = layout.row_classes().as_dtype(Dtype::Int32)?;
                        let tags = layout.token_tags().as_dtype(Dtype::Int32)?;
                        let local = mlx_rs::ops::add(
                            &mlx_rs::ops::multiply(&classes, Array::from_int(MODALITY_NUM))?,
                            &tags,
                        )?;
                        (Modulation::Resident, None, Some(local), 0, unverified)
                    }
                }
            };
        // After the eviction: the bodies are now exactly what step 1 will hold, so forcing and
        // verifying them here is peak-neutral and takes the cold reads out of the step-1 graph.
        dit.verify_body_sources()?;

        Ok(Self {
            protected_video: None,
            veda: None,
            veda_report: None,
            dit,
            layout,
            tables,
            text_rows,
            modulation,
            norm_out_modulation,
            resident_adaln_indices,
            released_bytes,
            adaln_unverified_at_eviction: unverified,
            forwards: 0,
            // Unbounded until a measured rung selects otherwise — the ladder's rule everywhere.
            attention_budget: AttentionBudget::UNBOUNDED,
            attention_axis: AttentionChunkAxis::Heads,
            attention_cancel: None,
            block_window: None,
            window_cancel: CancelFlag::default(),
            nag: None,
        })
    }

    /// Build the velocity model over a **deferred** DiT with a bounded block window — rung 4
    /// (sc-18662).
    ///
    /// The two differences from [`Self::new`] are both forced by the residency, not chosen:
    ///
    /// * the AdaLN modulation is projected through
    ///   [`crate::residency::precompute_adaln_windowed`] rather than
    ///   `AdaLnCache::precompute_and_evict`, because there is no resident stack to evict *from* —
    ///   the deferred load never held the projections. `released_bytes` is therefore `0`, and that
    ///   is the honest figure: reporting a release that did not happen is the over-declared-saving
    ///   direction the contract refuses;
    /// * [`AdaLnResidency::Resident`] is refused. Its whole shape is keeping `adaln_proj` loaded so
    ///   a run-state-dependent sampler can project per step, which is precisely the residency rung 4
    ///   removes.
    pub fn new_windowed(
        mut dit: MiniMaxH3Dit,
        layout: PackedLayout,
        context: &Array,
        schedule: TimestepSchedule,
        residency: AdaLnResidency,
        window: usize,
        cancel: CancelFlag,
    ) -> Result<Self> {
        if residency != AdaLnResidency::PrecomputeAndEvict {
            return Err(Error::Msg(
                "minimax-h3 dit: a windowed load cannot use AdaLnResidency::Resident — keeping                  adaln_proj loaded is exactly the residency rung 4 removes"
                    .into(),
            ));
        }
        let stream = dit
            .stream()
            .ok_or_else(|| {
                Error::Msg(
                    "minimax-h3 dit: JointDit::new_windowed needs a deferred load; use                      MiniMaxH3Dit::load_dir_deferred"
                        .into(),
                )
            })?
            .clone();
        let plan = stream.plan(window)?;

        // The resident head is all a deferred load holds; its blocks are verified per window by
        // `DitBlockStream::materialize` / `materialize_adaln` (sc-23402).
        dit.verify_head_sources()?;
        let (text_rows, tables) = Self::embed_layout(&dit, &layout, context)?;
        if dit.pruned.is_some() {
            dit.verify_adaln_sources()?;
        }

        // One modulation + norm_out per run. The full path captures a single `temb` for both; the
        // pruned path projects its (eager) reduced weights from one coordinate table.
        let (cache, norm_out) = if let Some(pruned) = dit.pruned.as_ref() {
            let coords = pruned.coords(schedule.distinct_timesteps())?;
            let norm_out = pruned.final_projection().modulation(&coords)?;
            mlx_gen::exec_policy::materialize_all([&norm_out.shift, &norm_out.scale])?;
            let cache = pruned.precompute(schedule, dit.num_layers())?;
            (cache, norm_out)
        } else {
            let temb = dit.embed_timesteps(schedule.distinct_timesteps())?;
            let cache = crate::residency::precompute_adaln_windowed(
                &stream, &plan, &cancel, schedule, &temb,
            )?;
            let norm_out = dit.projections.norm_out.modulation(&temb)?;
            mlx_gen::exec_policy::materialize_all([&norm_out.shift, &norm_out.scale])?;
            (cache, norm_out)
        };

        Ok(Self {
            protected_video: None,
            veda: None,
            veda_report: None,
            dit,
            layout,
            tables,
            text_rows,
            modulation: Modulation::Cached(Box::new(cache)),
            norm_out_modulation: Some(norm_out),
            resident_adaln_indices: None,
            // Nothing was released, because nothing was ever resident.
            released_bytes: 0,
            // A deferred load never holds `adaln_proj` in the map at all: each window's projection
            // is verified by `DitBlockStream::materialize_adaln`, so there is nothing owed here.
            adaln_unverified_at_eviction: 0,
            forwards: 0,
            attention_budget: AttentionBudget::UNBOUNDED,
            attention_axis: AttentionChunkAxis::Heads,
            attention_cancel: None,
            block_window: Some(plan),
            window_cancel: cancel,
            nag: None,
        })
    }

    /// Swap the active packed window while retaining the checkpoint and its unchanged AdaLN
    /// schedule. No context, RoPE table or predictor tensors from the previous window are kept.
    pub(crate) fn bind_window(&mut self, layout: PackedLayout, context: &Array) -> Result<()> {
        if !matches!(self.modulation, Modulation::Cached(_)) {
            return Err(Error::Msg(
                "minimax-h3 windows require the precomputed AdaLN schedule".into(),
            ));
        }
        let (text_rows, tables) = Self::embed_layout(&self.dit, &layout, context)?;
        self.protected_video = None;
        self.veda = None;
        self.nag = None;
        self.layout = layout;
        self.text_rows = text_rows;
        self.tables = tables;
        Ok(())
    }

    pub(crate) fn prepare_window_protection(
        &mut self,
        plan: Option<&gen_core_h3::h3_protection::H3ProtectionPlan>,
        layout: &PackedLayout,
        video_features: i32,
        prefix_noise: Option<Array>,
        schedule: &crate::denoise::JointSchedule,
        cancel: &CancelFlag,
    ) -> Result<()> {
        self.protected_video = match plan {
            Some(plan) => ProtectedVideo::prepare_for_plan(
                plan,
                layout,
                &self.dit.rope,
                video_features,
                prefix_noise,
                schedule,
            )?,
            None => None,
        };
        if plan.is_some_and(|plan| plan.has_selective_attention()) {
            self.set_attention_cancel(cancel.clone());
        }
        Ok(())
    }

    fn embed_layout(
        dit: &MiniMaxH3Dit,
        layout: &PackedLayout,
        context: &Array,
    ) -> Result<(Array, MmRopeTables)> {
        let text_rows = dit.embed_context(context)?;
        if text_rows.shape()[1] != layout.num_text_tokens() {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the context carries {} rows but the layout declares {} text rows",
                text_rows.shape()[1],
                layout.num_text_tokens()
            )));
        }
        let tables = dit.rope.tables(layout.position_ids())?;
        Ok((text_rows, tables))
    }

    /// Install a separate model-call layout only for opt-in protection.
    pub(crate) fn prepare_protection(
        &mut self,
        carry: Option<&gen_core_h3::h3_continuity::H3CarryPlan>,
        video: &Array,
        schedule: &crate::denoise::JointSchedule,
        cancel: &CancelFlag,
    ) -> Result<()> {
        self.protected_video =
            ProtectedVideo::prepare(carry, &self.layout, &self.dit.rope, video, schedule)?;
        if self
            .protected_video
            .as_ref()
            .is_some_and(|protection| protection.plan.has_selective_attention())
        {
            self.set_attention_cancel(cancel.clone());
        }
        Ok(())
    }

    pub(crate) fn applied_scene_front(&self, step: usize) -> bool {
        self.protected_video
            .as_ref()
            .is_some_and(|protection| protection.applied.borrow().front_steps.contains(&step))
    }

    pub(crate) fn record_protection(
        &self,
        carry: Option<&gen_core_h3::h3_continuity::H3CarryPlan>,
    ) {
        let reset = carry
            .and_then(gen_core_h3::h3_continuity::H3CarryPlan::protection)
            .is_some_and(gen_core_h3::h3_protection::H3ProtectionPlan::resets_scene);
        let record = |applied: &ProtectionExecution| {
            mlx_gen::video_execution::policy(
                "h3_scene_protection",
                serde_json::json!({
                    "front_evaluations": applied.front_steps.len(),
                    "trailing_evaluations": applied.trailing_steps.len(),
                    "noised_evaluations": applied.noised_steps.len(),
                    "balanced_blocks": applied.balanced_layers_by_step.iter().map(Vec::len).sum::<usize>(),
                    "front_steps": applied.front_steps,
                    "trailing_steps": applied.trailing_steps,
                    "noised_steps": applied.noised_steps,
                    "balanced_layers_by_step": applied.balanced_layers_by_step,
                }),
            );
        };
        if let Some(protection) = &self.protected_video {
            record(&protection.applied.borrow());
        } else if reset {
            // Reset affects captured lineage and deliberately does not alter model calls.
            record(&ProtectionExecution::new(self.forwards));
        }
    }

    fn veda_prepared_layout(&self) -> &PackedLayout {
        self.protected_video
            .as_ref()
            .and_then(ProtectedVideo::layout_for_initial_trailing)
            .unwrap_or(&self.layout)
    }

    /// Enable request-scoped learned attention only after the dense model is established.
    #[cfg(test)]
    pub(crate) fn veda_calls(&self) -> Vec<(usize, usize, mlx_gen::gen_core::VedaRequest)> {
        self.veda
            .as_ref()
            .map(|v| v.calls.borrow().clone())
            .unwrap_or_default()
    }

    /// Append the negative caption's own rows after the generated video, so every step is guided by
    /// Normalized Attention Guidance (SW-7522). The rows already packed do not change; only the
    /// generated video rows are guided ([`gen_core_h3::h3_image_nag::video_negative_rows`]).
    ///
    /// Call it once, before the first step. An inactive `config` is refused: NAG off is the
    /// ordinary request, with nothing bound.
    pub(crate) fn bind_negative(
        &mut self,
        negative: &crate::h3_image::dit::NegativeText,
        config: &NagConfig,
    ) -> Result<()> {
        if self.nag.is_some() {
            return Err(Error::Msg(
                "minimax-h3 dit: the request already has a negative caption".into(),
            ));
        }
        if !config.is_active() {
            return Err(Error::Msg(
                "minimax-h3 dit: an inactive NAG config binds no negative caption".into(),
            ));
        }
        if self.veda.is_some() {
            return Err(Error::Unsupported(
                "minimax-h3: NAG cannot be combined with Veda sparse attention".into(),
            ));
        }
        let refined = self.dit.embed_context(&negative.context)?;
        let caption_rows = refined.shape()[1];
        if negative.tags.len() != caption_rows as usize {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: the negative context carries {caption_rows} rows but {} modality \
                 tags",
                negative.tags.len()
            )));
        }
        let seq = self.layout.seq_len();
        let (positions, layout) = gen_core_h3::h3_image_nag::video_negative_rows(
            self.layout.num_text_tokens() as usize,
            caption_rows as usize,
            negative.shared_rows,
            seq as usize,
            self.layout.generated_video_rows(),
        )?;
        let added = positions.len() as i32;
        let own_tags = &negative.tags[negative.shared_rows..];
        if let Some(bad) = own_tags.iter().find(|&&t| !(0..MODALITY_NUM).contains(&t)) {
            return Err(Error::Msg(format!(
                "minimax-h3 dit: negative caption tag {bad} is outside [0, {MODALITY_NUM})"
            )));
        }
        let rows =
            crate::tensor::slice_axis(&refined, 1, negative.shared_rows as i32, caption_rows)?;
        let text_rows = mlx_rs::ops::concatenate_axis(&[&self.text_rows, &rows], 1)?;
        let appended = self
            .dit
            .rope
            .tables(&crate::dit::positions::to_array(&positions)?)?;
        let cos = mlx_rs::ops::concatenate_axis(&[&self.tables.cos, &appended.cos], 0)?;
        let sin = mlx_rs::ops::concatenate_axis(&[&self.tables.sin, &appended.sin], 0)?;
        let class = crate::denoise::RowClass::Video as i32;
        let classes = Array::from_slice(&vec![class; added as usize], &[added]);
        let tags = Array::from_slice(own_tags, &[added]);
        // Forced now, so that the caller can release the context.
        mlx_gen::exec_policy::materialize_all([&text_rows, &cos, &sin])?;
        let mut text_indices = self.layout.text_indices().to_vec();
        text_indices.extend(seq..seq + added);
        self.text_rows = text_rows;
        self.tables.cos = cos;
        self.tables.sin = sin;
        self.nag = Some(VideoNag {
            config: config.clone(),
            layout,
            text_indices,
            classes,
            tags,
        });
        Ok(())
    }

    fn attn_nag(&self) -> Option<AttnNag<'_>> {
        self.nag.as_ref().map(|nag| AttnNag {
            layout: &nag.layout,
            config: &nag.config,
        })
    }

    pub fn prepare_veda(
        &mut self,
        request: &mlx_gen::gen_core::VedaRequest,
        path: Option<&std::path::Path>,
        report: crate::veda::ReportSink,
    ) {
        self.veda_report = Some(report.clone());
        let cfg = self.dit.config();
        self.veda = crate::veda::VedaRuntime::prepare(
            request,
            path,
            self.veda_prepared_layout(),
            cfg.num_layers as usize,
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
            report,
        );
    }

    #[cfg(test)]
    pub(crate) fn prepare_veda_fixture(
        &mut self,
        request: &mlx_gen::gen_core::VedaRequest,
        report: crate::veda::ReportSink,
        fail: bool,
    ) {
        self.veda_report = Some(report.clone());
        self.veda = crate::veda::VedaRuntime::prepare_fixture(
            request,
            self.veda_prepared_layout(),
            report,
            fail,
        );
    }

    /// The block window in force, or `None` on a resident stack.
    pub fn block_window(&self) -> Option<&BlockPlan> {
        self.block_window.as_ref()
    }

    /// Select the rung-3 bounded-attention plan for every subsequent step (sc-18661).
    ///
    /// [`AttentionBudget::UNBOUNDED`] restores the byte-identical un-chunked forward, so this is
    /// reversible on a live model — which is what lets one loaded 50-block DiT serve both arms of a
    /// peak comparison.
    pub fn set_bounded_attention(&mut self, budget: AttentionBudget, axis: AttentionChunkAxis) {
        self.attention_budget = budget;
        self.attention_axis = axis;
    }

    /// Attach the request's cancel flag, checked **between attention chunks** — the only cancellation
    /// point that exists inside a single DiT forward (`gen_core::attention_budget::AttentionPlan`).
    ///
    /// Inert on the unbounded path, which has no chunk boundary to check at.
    pub fn set_attention_cancel(&mut self, cancel: CancelFlag) {
        self.attention_cancel = Some(cancel);
    }

    /// The plan in force, as the block stack will see it.
    pub fn bounded_attention(&self) -> BoundedAttention<'_> {
        let plan = match &self.attention_cancel {
            Some(cancel) => AttentionPlan::budgeted(self.attention_budget).with_cancel(cancel),
            None => AttentionPlan::budgeted(self.attention_budget),
        };
        BoundedAttention::new(plan, self.attention_axis)
    }

    /// `adaln_proj` source tensors that were still unverified when the residency branch executed —
    /// **0 is the sc-23402 ordering invariant**, and the observable for it.
    ///
    /// `released_bytes` is the eviction's own bookkeeping and cannot say whether the verification
    /// preceded it. This can: the count is read inside the branch, immediately before
    /// `AdaLnCache::precompute_and_evict`. Non-zero means the check would run *after* the eviction
    /// and force 26 GB of just-released `adaln_proj` weight back into residency — a phase-peak
    /// regression with no error of its own.
    pub fn adaln_unverified_at_eviction(&self) -> usize {
        self.adaln_unverified_at_eviction
    }

    /// Bytes of `adaln_proj` weight the eviction released — 0 under
    /// [`AdaLnResidency::Resident`].
    pub fn released_bytes(&self) -> usize {
        self.released_bytes
    }

    /// Model evaluations run so far. The loop must call [`JointVelocity::forward`] exactly once per
    /// step — the checkpoint is guidance-distilled and has no unconditional pass.
    pub fn forwards(&self) -> usize {
        self.forwards
    }

    /// The layout this model was built for.
    pub fn layout(&self) -> &PackedLayout {
        &self.layout
    }

    /// The DiT itself.
    pub fn dit(&self) -> &MiniMaxH3Dit {
        &self.dit
    }
}

impl JointVelocity for JointDit {
    fn forward(&mut self, step: &JointStep<'_>) -> Result<(Array, Array)> {
        self.forward_traced(step, None)
    }
}

impl JointDit {
    /// [`JointVelocity::forward`], also recording the residual stream after every block into
    /// `trace` (resident stacks only) — the diagnostic twin a block-level oracle reads.
    pub(crate) fn forward_traced(
        &mut self,
        step: &JointStep<'_>,
        trace: Option<&mut Vec<(usize, Array)>>,
    ) -> Result<(Array, Array)> {
        self.forwards += 1;
        let protected = self
            .protected_video
            .as_ref()
            .map(|video| video.model_call(step, step.layout, &self.tables))
            .transpose()?;
        let layout = protected.as_ref().map_or(step.layout, |call| call.layout);
        if self.veda.is_none() {
            if let Some(report) = &self.veda_report {
                let mut report = report.borrow_mut();
                let calls = self.dit.config().num_layers as u64;
                let pairs = calls
                    * self.dit.config().num_attention_heads as u64
                    * layout.seq_len() as u64
                    * layout.seq_len() as u64;
                report.dense_calls += calls;
                report.selected_token_pairs += pairs;
                report.dense_token_pairs += pairs;
            }
        }

        // The two row-addressing tensors. `timestep_indices` is DERIVED from `adaln_indices` rather
        // than rebuilt, so the block stack and `norm_out` cannot be handed inconsistent rows.
        let (adaln_indices, timestep_indices, resident_temb) = match &self.modulation {
            Modulation::Cached(cache) => {
                let indices = match protected.as_ref() {
                    Some(call) => cache.schedule().adaln_indices(
                        step.index,
                        &call.classes,
                        layout.token_tags(),
                    )?,
                    None => step.adaln_indices.clone(),
                };
                let indices = match &self.nag {
                    Some(nag) => insert_negative_rows(
                        &indices,
                        &cache
                            .schedule()
                            .adaln_indices(step.index, &nag.classes, &nag.tags)?,
                        self.layout.seq_len(),
                    )?,
                    None => indices,
                };
                let timestep_indices = AdaLayerNormOut::timestep_indices_from_adaln(&indices)?;
                (indices, timestep_indices, None)
            }
            Modulation::Resident => {
                let (local, classes) = match protected.as_ref() {
                    Some(call) => (
                        mlx_rs::ops::add(
                            &mlx_rs::ops::multiply(&call.classes, Array::from_int(crate::dit::config::MODALITY_NUM))?,
                            layout.token_tags(),
                        )?,
                        call.classes.clone(),
                    ),
                    None => (
                        self.resident_adaln_indices.as_ref().ok_or_else(|| {
                            Error::Msg("minimax-h3 dit: resident residency without its local AdaLN index".into())
                        })?.clone(),
                        layout.row_classes().as_dtype(Dtype::Int32)?,
                    ),
                };
                let (local, classes) = match &self.nag {
                    Some(nag) => {
                        let extra = mlx_rs::ops::add(
                            &mlx_rs::ops::multiply(&nag.classes, Array::from_int(MODALITY_NUM))?,
                            &nag.tags,
                        )?;
                        (
                            insert_negative_rows(&local, &extra, self.layout.seq_len())?,
                            insert_negative_rows(&classes, &nag.classes, self.layout.seq_len())?,
                        )
                    }
                    None => (local, classes),
                };
                (
                    local,
                    classes,
                    Some(self.dit.embed_timesteps(&step.row_timesteps)?),
                )
            }
        };
        // `norm_out`'s table is per-timestep, so under the resident residency it moves every step
        // and is rebuilt from that step's own four row-class timesteps.
        let norm_out = match (&resident_temb, &self.norm_out_modulation) {
            (Some(temb), _) => {
                if let Some(pruned) = &self.dit.pruned {
                    pruned.final_projection().modulation(temb)?
                } else {
                    self.dit.projections.norm_out.modulation(temb)?
                }
            }
            (None, Some(cached)) => cached.clone(),
            (None, None) => {
                return Err(Error::Msg(
                    "minimax-h3 dit: the cached residency has no norm_out modulation".into(),
                ))
            }
        };

        let scene_with_nag = protected
            .as_ref()
            .filter(|call| call.trailing_start.is_some())
            .zip(self.attn_nag());
        let trailing_nag_layout = scene_with_nag
            .map(|(call, nag)| {
                nag.layout
                    .with_shared_suffix((call.layout.seq_len() - self.layout.seq_len()) as usize)
            })
            .transpose()?;
        let video_nag = self.attn_nag().map(|nag| AttnNag {
            layout: trailing_nag_layout.as_ref().unwrap_or(nag.layout),
            config: nag.config,
        });
        // An active trailing scene uses the native scene position, after the negative caption.
        // Existing video and audio destinations stay fixed, so gathering still returns the
        // protection path's original video order for the subsequent scene-row strip.
        let trailing_indices = scene_with_nag.map(|(call, _)| {
            let base = self.layout.seq_len();
            let negative_rows = self.tables.cos.shape()[0] - base;
            call.layout
                .video_indices()
                .iter()
                .map(|&index| {
                    if index < base {
                        index
                    } else {
                        index + negative_rows
                    }
                })
                .collect::<Vec<_>>()
        });
        let trailing_tables = scene_with_nag
            .map(|(call, _)| -> Result<MmRopeTables> {
                let append = |guided: &Array, scene: &Array| -> Result<Array> {
                    let tail = crate::tensor::slice_axis(
                        scene,
                        0,
                        self.layout.seq_len(),
                        call.layout.seq_len(),
                    )?;
                    Ok(mlx_rs::ops::concatenate_axis(&[guided, &tail], 0)?)
                };
                Ok(MmRopeTables {
                    cos: append(&self.tables.cos, &call.tables.cos)?,
                    sin: append(&self.tables.sin, &call.tables.sin)?,
                })
            })
            .transpose()?;
        let packed = PackedForward {
            video_rows: protected
                .as_ref()
                .map_or(step.video_rows, |call| &call.video),
            audio_rows: step.audio_rows,
            text_rows: &self.text_rows,
            adaln_indices: &adaln_indices,
            timestep_indices: &timestep_indices,
            tables: trailing_tables
                .as_ref()
                .unwrap_or_else(|| protected.as_ref().map_or(&self.tables, |call| call.tables)),
            // The layout's OWN index tensors drive the scatter, so a wrong one produces a wrong
            // sequence rather than a coincidentally-right concatenation.
            text_indices: self
                .nag
                .as_ref()
                .map_or(layout.text_indices(), |nag| nag.text_indices.as_slice()),
            video_indices: trailing_indices
                .as_deref()
                .unwrap_or(layout.video_indices()),
            audio_indices: layout.audio_indices(),
        };
        let blocks = match (&self.modulation, &resident_temb) {
            (Modulation::Cached(cache), _) => BlockModulation::Cached(cache),
            (Modulation::Resident, Some(temb)) => BlockModulation::Temb(temb),
            (Modulation::Resident, None) => {
                return Err(Error::Msg(
                    "minimax-h3 dit: resident residency without a timestep embedding".into(),
                ))
            }
        };
        let protection = self.protected_video.as_ref().zip(protected.as_ref());
        let (video, audio) = self.dit.forward_packed_windowed_with_attention(
            &packed,
            blocks,
            &norm_out,
            self.bounded_attention(),
            self.block_window
                .as_ref()
                .map(|plan| (plan, &self.window_cancel)),
            BlockAttention {
                veda: self.veda.as_ref().map(|v| (v, step.index)),
                nag: video_nag,
                protection: protection.map(|(protection, call)| ProtectionAttention {
                    plan: &protection.plan,
                    step: step.index,
                    first_target: layout.generated_video_rows()[0] as usize,
                    trailing_start: call.trailing_start,
                    applied: &protection.applied,
                }),
            },
            trace,
        )?;
        if let Some((protection, call)) = protection {
            let mut applied = protection.applied.borrow_mut();
            if call.front_applied {
                applied.front_steps.push(step.index);
            }
            if call.trailing_start.is_some() {
                applied.trailing_steps.push(step.index);
            }
            if call.context_noised {
                applied.noised_steps.push(step.index);
            }
            return Ok((call.strip_trailing(video, step.layout)?, audio));
        }
        Ok((video, audio))
    }
}

// Rows on the base placement precede the negative caption. A model-only trailing scene follows it.
fn insert_negative_rows(rows: &Array, negative: &Array, base: i32) -> Result<Array> {
    let count = rows.shape()[0];
    if count == base {
        return Ok(mlx_rs::ops::concatenate_axis(&[rows, negative], 0)?);
    }
    let original = crate::tensor::slice_axis(rows, 0, 0, base)?;
    let trailing = crate::tensor::slice_axis(rows, 0, base, count)?;
    Ok(mlx_rs::ops::concatenate_axis(
        &[&original, negative, &trailing],
        0,
    )?)
}

#[cfg(test)]
#[path = "video_nag_tests.rs"]
mod video_nag_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The declared name set is the published 638, partitioned into the three groups with nothing
    /// double-counted.
    #[test]
    fn the_declared_names_are_the_published_six_hundred_and_thirty_eight() {
        let cfg = MiniMaxH3DitConfig::default();
        let names = MiniMaxH3Dit::names(&cfg);
        assert_eq!(names.len(), PUBLISHED_DIT_TENSORS);
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "no name is declared twice");

        let top = names
            .iter()
            .filter(|n| !n.starts_with("transformer_blocks.") && !n.starts_with("token_refiner."))
            .count();
        let refiner = names
            .iter()
            .filter(|n| n.starts_with("token_refiner."))
            .count();
        let blocks = names
            .iter()
            .filter(|n| n.starts_with("transformer_blocks."))
            .count();
        assert_eq!((top, refiner, blocks), (17, 21, 600));
    }
}
