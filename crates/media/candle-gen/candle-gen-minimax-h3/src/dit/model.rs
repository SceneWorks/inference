//! The **whole** `MiniMaxH3Transformer3DModel`: the 17 input/output projections of
//! [`crate::dit::heads`] wrapped around the block stack, the token refiner and the MM-RoPE, plus the
//! [`crate::denoise::JointVelocity`] implementation the joint loop drives.
//!
//! ```text
//! proj_in(video rows) ─┐
//! audio_proj_in(audio) ─┼─► scatter ─► 50 × DitBlock ─► norm_out ─┬─► proj_out       ─► video velocity
//! context_embedder ─►   │                                          └─► audio_proj_out ─► audio velocity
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
//!
//! # Memory discipline on the load path
//!
//! [`MiniMaxH3Dit::load`] reads `transformer/` at the **stored** dtype and casts only the block
//! stack, because twelve of the 17 top-level tensors ship float32 and a uniform cast would round the
//! timestep MLP every AdaLN projection in the model reads. The consequence for a caller is that the
//! `Weights` map and the built model are alive at the same time, and candle tensors share storage
//! through an `Arc` — so the map must be **dropped before** the AdaLN eviction, or the 26.02 GB does
//! not go anywhere. [`crate::dit::adaln`] documents that trap; `load` closes it by construction, by
//! owning the map and dropping it before returning.

use std::collections::HashMap;
use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::nag::{AttnNag, NagLayout};
use candle_gen::gen_core::{CancelFlag, NagConfig};
use candle_gen::{CandleError, Result, Weights};

use crate::denoise::{JointStep, JointVelocity, PackedLayout};
use crate::dit::adaln::{AdaLnCache, AdaLnResidency, TimestepSchedule};
use crate::dit::block::{AdaLnModulation, BlockGuidance, DitBlock};
use crate::dit::config::{MiniMaxH3DitConfig, MODALITY_NUM};
use crate::dit::curve::CurveAdaLn;
use crate::dit::heads::{AdaLayerNormOut, DitProjections, NormOutModulation};
use crate::dit::layers::LinearNoBias;
use crate::dit::refiner::TokenRefiner;
use crate::dit::rope::{MmRope, MmRopeTables};

/// Tensors the published `transformer/` partition carries: `50 · 12 + 21 + 17`.
pub const PUBLISHED_DIT_TENSORS: usize = 638;

/// The full DiT — every tensor of `transformer/`.
#[derive(Debug, Clone)]
pub struct MiniMaxH3Dit {
    cfg: MiniMaxH3DitConfig,
    projections: DitProjections,
    refiner: TokenRefiner,
    blocks: Vec<DitBlock>,
    stream_window: Option<usize>,
    rope: MmRope,
    /// The direct, centered-curve AdaLN of a pruned (sc-26684) checkpoint; `None` on the stock
    /// path, where the timestep MLP in [`DitProjections`] drives the projections instead.
    curve: Option<CurveAdaLn>,
    dtype: DType,
    device: Device,
}

impl MiniMaxH3Dit {
    /// Move only shared/root modules after the host stack and its residuals are prepared.
    /// Block bases are already in runtime format: window execution transfers bytes, never repacks.
    /// Rung 4's DiT step: the generator calls it inside a [`crate::StreamedRequestScope`] on a
    /// host-loaded DiT with its adapters installed.
    pub fn prepare_streamed(&mut self, device: &Device, window: usize) -> Result<()> {
        let _ = candle_gen::block_window::BlockPlan::new(self.blocks.len(), window)?;
        self.projections = self.projections.copy_to_device(device)?;
        self.refiner = self.refiner.copy_to_device(device)?;
        self.curve = self
            .curve
            .as_ref()
            .map(|c| c.copy_to_device(device))
            .transpose()?;
        self.device = device.clone();
        self.stream_window = Some(window);
        tracing::info!(
            event = "h3_transformer_stream_prepared",
            component = "dit",
            window,
            host_blocks = self.blocks.len(),
            "Prepared host-resident runtime-format DiT blocks"
        );
        Ok(())
    }

    /// Build from an already-populated [`Weights`] map.
    ///
    /// `dtype` is the **block stack's** precision. The 17 input/output tensors are loaded at their
    /// own stored dtypes instead — twelve of them ship float32 — see [`crate::dit::heads`].
    ///
    /// **The caller keeps the map alive.** If the eviction is going to run, drop it first; see the
    /// module docs.
    pub fn from_weights(
        w: &Weights,
        cfg: &MiniMaxH3DitConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        cfg.validate()?;
        // The direct-curve inspection runs FIRST and refuses before anything loads: a pruned
        // checkpoint has no timestep MLP, and loading one of its reduced projections through the
        // stock path would fail with a shape error that says nothing about why. The map must
        // carry the curve operands at their stored dtypes — a loader that coerced the F32 table
        // or the F16 folded biases is refused here (`table must be finite F32`), not silently
        // rebuilt from the rounded bytes.
        if let Some(topology) = CurveAdaLn::inspect(w, cfg)? {
            // The curve is assembled from THIS map — its projections are bound to the identity
            // hashed from these very bytes — so there is no constructor accepting a curve from
            // elsewhere: a caller cannot pair a `CurveAdaLn` with an unrelated weight map.
            let operands = topology
                .operands()
                .iter()
                .map(|o| Ok((o.name.clone(), w.require(&o.name)?)))
                .collect::<Result<HashMap<String, Tensor>>>()?;
            let curve = CurveAdaLn::assemble(topology, operands, cfg, device)?;
            let projections = DitProjections::from_weights_curve(w, cfg)?;
            let refiner = TokenRefiner::from_weights(w, "token_refiner", cfg, dtype)?;
            let blocks = (0..cfg.num_layers)
                .map(|i| {
                    DitBlock::from_weights_curve(
                        w,
                        &format!("transformer_blocks.{i}"),
                        cfg,
                        dtype,
                        curve.block_projection(i)?,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Self {
                cfg: cfg.clone(),
                projections,
                refiner,
                blocks,
                stream_window: None,
                rope: MmRope::new(cfg.rope_freq_dim, cfg.rope_theta)?,
                curve: Some(curve),
                dtype,
                device: device.clone(),
            });
        }
        let projections = DitProjections::from_weights(w, cfg)?;
        let refiner = TokenRefiner::from_weights(w, "token_refiner", cfg, dtype)?;
        let blocks = (0..cfg.num_layers)
            .map(|i| DitBlock::from_weights(w, &format!("transformer_blocks.{i}"), cfg, dtype))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg: cfg.clone(),
            projections,
            refiner,
            blocks,
            stream_window: None,
            rope: MmRope::new(cfg.rope_freq_dim, cfg.rope_theta)?,
            curve: None,
            dtype,
            device: device.clone(),
        })
    }

    /// Load `transformer/` (or `transformer_ref/`) from a snapshot root: its `config.json` and its
    /// shards.
    ///
    /// The shards are read at their **stored** dtype (`DType::F32` is not forced on the mixed
    /// float32/bfloat16 top-level tensors), and the loader map is dropped before returning so that
    /// no storage-sharing clone outlives this call — the precondition
    /// [`AdaLnCache::precompute_and_evict`] needs.
    /// **Flat-layout convenience.** A staged tier's partition is not under the snapshot root
    /// (sc-20267 — `crate::tier` resolves it from the caller's component override), so the render path
    /// goes through [`Self::load_from_dir`] with the directory it resolved. This wrapper is the
    /// `root` + `partition` join for callers that genuinely hold a flat snapshot.
    pub fn load(
        root: impl AsRef<Path>,
        partition: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::load_from_dir(root.as_ref().join(partition), device, dtype)
    }

    /// Load a **resolved** DiT partition directory: its `config.json` and its shards.
    ///
    /// The tier-aware entry point. `dir` is whatever `crate::tier::MiniMaxH3TierPaths` resolved for
    /// this partition, which on a split install is outside the snapshot root entirely. Whether the
    /// weights inside are packed or dense is *not* a parameter — `crate::quant::lin` auto-detects it
    /// per tensor from the `{base}.scales` sibling, so one loader serves every tier.
    pub fn load_from_dir(dir: impl AsRef<Path>, device: &Device, dtype: DType) -> Result<Self> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let text = std::fs::read_to_string(&config_path).map_err(|e| {
            CandleError::Msg(format!(
                "minimax-h3 dit: reading {}: {e}",
                config_path.display()
            ))
        })?;
        // `_class_name` decides the variant: MiniMax-H3-Image's `transformer_diffusers/` parses as
        // the image transformer (no audio, per-step heads), everything else as H3 video.
        let cfg = MiniMaxH3DitConfig::from_partition_json(&text)?;
        let shards = candle_gen::loader::sorted_safetensors(dir, "minimax-h3 dit")?;
        // Header-only scan first: a pruned (sc-26684) checkpoint is refused here, from the
        // safetensors headers alone, if its reduced topology is incomplete or inconsistent —
        // before any tensor of a ~62 GB checkpoint is materialized. The full topology and value
        // validation then runs again inside `from_weights` over the loaded map, which is where
        // the identity is hashed, so the early scan is a load-boundary gate, not a second
        // authority.
        let scan = crate::dit::curve::CurveScan::read(&shards)?;
        if scan.has_curve() {
            gen_core_h3::pruned_adaln::PrunedAdaLn::inspect(
                cfg.hidden_size,
                cfg.num_layers,
                cfg.time_embed_dim,
                |name| scan.lookup(name),
            )
            .map_err(CandleError::Msg)?
            .ok_or_else(|| {
                CandleError::Msg(
                    "minimax-h3 dit: the shards carry `adaln_t_table` but the curve topology \
                     inspect found nothing — an internally inconsistent scan"
                        .into(),
                )
            })?;
        }
        // One load, at stored precision: the native loader keeps every float tensor's own dtype
        // (the F32 table, the BF16 reduced weights, the F16 folded biases included), so
        // `from_weights`'s curve inspection sees the checkpoint's actual bytes and no curve
        // operand is ever re-read or re-cast.
        let mut w = Weights::from_files_native_int8(&shards, device)?;
        if let Some(policy) = crate::residency::current() {
            w.stage_projection_windows(&policy.device);
        }
        let model = Self::from_weights(&w, &cfg, device, dtype)?;
        // Drop the map here rather than at the call site: every tensor in it shares storage with
        // the model's, and a surviving clone is exactly what makes an eviction free nothing.
        drop(w);
        candle_gen::gen_core::__model_input_result!(
            Ok(model),
            "candle-gen-minimax-h3::dit::MiniMaxH3Dit::load_from_dir/configuration",
            Configuration,
            &[&config_path]
        )
    }

    /// Every tensor name the DiT consumes — the published 638 at the shipped geometry.
    ///
    /// The exhaustive mapping: any `transformer/` tensor outside this set would be silently ignored,
    /// which is the failure mode this list exists to make testable.
    /// On the image transformer ([`crate::dit::DitVariant::Image`]) the top-level set is
    /// [`DitProjections::names_image`] — 644 names at the shipped geometry.
    pub fn names(cfg: &MiniMaxH3DitConfig) -> Vec<String> {
        let mut v = match cfg.num_pdd_heads() {
            Some(heads) => DitProjections::names_image(heads),
            None => DitProjections::names(),
        };
        v.extend(TokenRefiner::names("token_refiner", cfg));
        for i in 0..cfg.num_layers {
            v.extend(DitBlock::names(&format!("transformer_blocks.{i}")));
        }
        v
    }

    /// Every tensor name the DiT consumes on the **pruned** (sc-26684) path: the published set
    /// minus the four `time_embedder` tensors, plus `adaln_t_table` — `50 · 12 + 21 + 14`.
    pub fn names_curve(cfg: &MiniMaxH3DitConfig) -> Vec<String> {
        let mut v = DitProjections::names_curve();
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
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The device this model lives on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The 17 input/output projections.
    pub fn projections(&self) -> &DitProjections {
        &self.projections
    }

    /// The rotary this model was built with.
    pub fn rope(&self) -> &MmRope {
        &self.rope
    }

    /// Blocks loaded.
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Read-only diagnostic access to the actual canonically loaded/adapted block.
    #[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
    #[cfg(test)]
    pub(crate) fn proof_block(&self, index: usize) -> Option<&DitBlock> {
        self.blocks.get(index)
    }

    /// Whether every block still holds its AdaLN projection.
    pub fn holds_adaln(&self) -> bool {
        self.blocks.iter().all(DitBlock::holds_adaln)
    }

    /// The direct, centered-curve AdaLN this pruned checkpoint carries, or `None` on the stock
    /// path.
    pub fn curve(&self) -> Option<&CurveAdaLn> {
        self.curve.as_ref()
    }

    /// **The model's pruning identity** — the content hash of the direct curve's table, every
    /// reduced projection and every folded bias at their stored dtypes. `None` on the stock path.
    ///
    /// This is what a consumer compatibility check or a held-AdaLnCache reuse decision keys on:
    /// two same-shaped checkpoints with different bases hash differently, and no body weight,
    /// quant code or filesystem path takes part in the digest. See
    /// [`crate::dit::curve::CurveAdaLn::identity`] and
    /// [`AdaLnCache::is_current_for_pruning`].
    pub fn pruning_identity(&self) -> Option<gen_core_h3::pruned_adaln::PruningIdentity> {
        self.curve.as_ref().map(CurveAdaLn::identity)
    }

    /// Which AdaLN modulation topology this checkpoint presents — the axis the strict adapter
    /// install ([`crate::adapters`]) classifies unmatched targets against (sc-26688).
    pub fn adapter_surface(&self) -> crate::adapters::AdaLnSurface {
        match self.curve {
            Some(_) => crate::adapters::AdaLnSurface::PrunedCurve,
            // SW-7096: the image transformer addresses every linear it has.
            None if !self.cfg.has_audio() => crate::adapters::AdaLnSurface::ImageAllLinears,
            None => crate::adapters::AdaLnSurface::FullTimestepMlp,
        }
    }

    /// Refuse an unpruned model or a different table/basis before serving an expected source.
    pub fn ensure_pruning_identity(
        &self,
        expected: &gen_core_h3::pruned_adaln::PruningIdentity,
    ) -> Result<()> {
        match self.pruning_identity() {
            Some(identity) if &identity == expected => Ok(()),
            actual => Err(CandleError::Msg(format!(
                "minimax-h3 pruning identity mismatch: expected {expected:?}, got {actual:?}"
            ))),
        }
    }

    /// **The adapter addressing seam** (sc-18728) — resolve a dotted module path, pre-split into
    /// segments, to the projection a LoRA residual attaches to.
    ///
    /// The candle twin of `mlx_gen::adapters::AdaptableHost::adaptable_mut`. It takes a segment
    /// slice rather than a dotted string because `to_out.0` and `ff.net.0.proj` carry
    /// `nn.Sequential` indices that are genuine path segments, so a naive rsplit on `.` would
    /// mis-parse them.
    ///
    /// Reachable: `transformer_blocks.{i}.{attn.to_q|attn.to_k|attn.to_v|attn.to_out.0|
    /// ff.net.0.proj|ff.net.2}` and the same six under `token_refiner.refiner_blocks.{i}`. Nothing
    /// else — in particular not `adaln_proj`, not the 17 input/output projections, and not any norm.
    /// See [`crate::adapters::adapter_target_paths`], which enumerates exactly this set from the
    /// config and is asserted to resolve here.
    ///
    /// **The image transformer adds every other linear it has** (SW-7096): each block's
    /// `adaln_proj.linear`, `proj_in`, `context_embedder`, `time_embedder.linear_{1,2}`,
    /// `norm_out.linear` and every `pdd_proj_out.{i}` head (a PEFT `nn.ModuleList`, one module per
    /// head). The image denoiser precomputes its six timesteps' modulation from `time_embedder`
    /// once, after the install, so those tables carry the residuals. The video transformer keeps
    /// the sc-26688 surface above unchanged.
    pub fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut LinearNoBias> {
        let image = !self.cfg.has_audio() && self.curve.is_none();
        match path {
            ["transformer_blocks", idx, "adaln_proj", "linear"] if image => {
                let i: usize = idx.parse().ok()?;
                let device = self.device.clone();
                self.blocks.get_mut(i)?.adaln_adaptable_mut(&device)
            }
            ["transformer_blocks", idx, rest @ ..] => {
                let i: usize = idx.parse().ok()?;
                self.blocks.get_mut(i)?.adaptable_mut(rest)
            }
            ["token_refiner", rest @ ..] => self.refiner.adaptable_mut(rest),
            ["proj_in"] if image => self.projections.proj_in.adaptable_mut(),
            ["context_embedder"] if image => self.projections.context_embedder.adaptable_mut(),
            ["time_embedder", linear] if image => self
                .projections
                .time_embedder
                .as_mut()?
                .linear_mut(linear)?
                .adaptable_mut(),
            ["norm_out", "linear"] if image => {
                self.projections.norm_out.linear_mut()?.adaptable_mut()
            }
            ["pdd_proj_out", idx] if image => {
                let i: usize = idx.parse().ok()?;
                self.projections.pdd_proj_out.get_mut(i)?.adaptable_mut()
            }
            _ => None,
        }
    }

    /// Drop every LoRA residual installed anywhere in the model, reverting it to the bare
    /// checkpoint.
    pub fn clear_adapters(&mut self) {
        for b in &mut self.blocks {
            b.clear_adapters();
        }
        self.refiner.clear_adapters();
        let p = &mut self.projections;
        p.proj_in.clear_adapters();
        p.context_embedder.clear_adapters();
        if let Some(t) = p.time_embedder.as_mut() {
            t.clear_adapters();
        }
        if let Some(l) = p.norm_out.linear_mut() {
            l.clear_adapters();
        }
        for head in &mut p.pdd_proj_out {
            head.clear_adapters();
        }
    }

    /// How many projections currently carry at least one residual — the count a caller checks
    /// against [`crate::adapters::MiniMaxH3LoraReport::applied`].
    pub fn adapted_module_count(&mut self) -> usize {
        let cfg = self.cfg.clone();
        crate::adapters::adapter_target_paths(&cfg)
            .iter()
            .filter(|p| {
                let segs: Vec<&str> = p.split('.').collect();
                self.adaptable_mut(&segs).is_some_and(|l| l.is_adapted())
            })
            .count()
    }

    /// Resident AdaLN bytes: full block projections, or the pruned table and F32 compute operands.
    pub fn adaln_nbytes(&self) -> usize {
        if let Some(curve) = &self.curve {
            return curve.nbytes();
        }
        self.blocks
            .iter()
            .filter_map(DitBlock::adaln_proj)
            .map(|p| p.nbytes())
            .sum()
    }

    /// `context_embedder` then the token refiner — the text rows of the packed sequence.
    ///
    /// `context` is `[1, num_text_tokens, text_dim]`, the text encoder's select-layer hidden state.
    pub fn embed_context(&self, context: &Tensor) -> Result<Tensor> {
        self.refine_text(&self.embed_context_rows(context)?)
    }

    /// `context_embedder` alone, cast to the stream dtype — the first half of
    /// [`Self::embed_context`]. A trainer that differentiates the token refiner (SW-F369) caches
    /// these frozen rows once per item and runs [`Self::refine_text`] every step.
    pub(crate) fn embed_context_rows(&self, context: &Tensor) -> Result<Tensor> {
        let s = context.dims();
        if s.len() != 3 || s[0] != 1 || s[2] != self.cfg.text_dim {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: the text context must be [1, num_text_tokens, {}], got {s:?}",
                self.cfg.text_dim
            )));
        }
        Ok(self
            .projections
            .context_embedder
            .forward(context)?
            .to_dtype(self.dtype)?)
    }

    /// The token refiner over [`Self::embed_context_rows`]'s output — the second half of
    /// [`Self::embed_context`].
    pub(crate) fn refine_text(&self, embedded: &Tensor) -> Result<Tensor> {
        self.refiner.forward(embedded)
    }

    /// The timestep MLP, as the closure [`AdaLnCache::precompute`] consumes.
    pub fn embed_timesteps(&self, timesteps: &[f32]) -> Result<Tensor> {
        let embedder = self.projections.time_embedder.as_ref().ok_or_else(|| {
            CandleError::Msg(
                "minimax-h3 dit: this checkpoint is modulation-pruned (sc-26684); there is no \
                 timestep MLP — the direct curve table replaces it, and the coordinates come from \
                 `curve_coordinates`"
                    .into(),
            )
        })?;
        embedder.forward(timesteps, &self.device)
    }

    /// Interpolate the direct curve table at `timesteps` — the pruned (sc-26684) counterpart of
    /// [`Self::embed_timesteps`], producing `[num_timesteps, rank]` F32 coordinates with **no**
    /// activation. Errors on the stock path: the two embedding sources must never be mixed on one
    /// model.
    pub fn curve_coordinates(&self, timesteps: &[f32]) -> Result<Tensor> {
        self.curve
            .as_ref()
            .ok_or_else(|| {
                CandleError::Msg(
                    "minimax-h3 dit: this checkpoint carries the full timestep MLP, not a curve \
                     table — `embed_timesteps` is the embedding source here"
                        .into(),
                )
            })?
            .coordinates(timesteps, &self.device)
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
    ) -> Result<(Tensor, Tensor)> {
        self.forward_packed_veda(packed, blocks, norm_out, None, None, None, None, None)
    }

    /// [`Self::forward_packed`] with the Veda runtime and the request's cancel flag.
    ///
    /// With `cancel` attached the flag is honored **between layers** as well as inside the
    /// attention (sc-26691): before each block the loop checks it, and on a sequence of at least
    /// [`LAYER_CANCEL_SYNC_ROWS`] rows it first synchronizes the device so the check reflects the
    /// GPU's progress rather than how far ahead the CPU has queued — candle's CUDA launches are
    /// stream-async, and without the synchronize all 50 layers would already be enqueued by the
    /// time the first check ran. At those lengths one layer costs seconds, so the per-layer
    /// synchronize is noise; below them the per-step synchronize in the denoise loop already
    /// bounds the latency.
    ///
    /// `nag`, when given, declares the packed rows of an active NAG request (SW-7522): the text
    /// rows then hold the negative caption's own rows after the generated video, and every block
    /// attends through the shared NAG op. `observe` sees the residual stream after every layer.
    #[allow(clippy::too_many_arguments)]
    fn forward_packed_veda(
        &self,
        packed: &PackedForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        veda: Option<(&crate::veda::VedaRuntime, usize)>,
        cancel: Option<&CancelFlag>,
        nag: Option<AttnNag<'_>>,
        protection: Option<crate::protection::ProtectionAttention<'_>>,
        observe: Option<&mut LayerObserver<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        if nag.is_some() && veda.is_some() {
            return Err(CandleError::Unsupported(
                "minimax-h3: NAG cannot be combined with Veda sparse attention".into(),
            ));
        }
        if let BlockModulation::Cached(cache) = blocks {
            if cache.pruning_identity() != self.pruning_identity() {
                return Err(CandleError::Msg(
                    "minimax-h3: cached modulation pruning identity mismatch".into(),
                ));
            }
        }
        // 1. Per-modality input projections. The two patch projections are float32 in the published
        //    checkpoint; the text stream sets the packed sequence's dtype, as in the reference.
        let stream = packed.text_rows.dtype();
        candle_gen::execution::runtime(&self.device, self.dtype);
        candle_gen::execution::runtime(packed.text_rows.device(), stream);
        let video = self
            .projections
            .proj_in
            .forward(packed.video_rows)?
            .to_dtype(stream)?;
        let audio = self
            .projections
            .audio_proj_in
            .as_ref()
            .ok_or_else(|| {
                CandleError::Msg(
                    "minimax-h3 dit: this transformer has no audio stream (MiniMax-H3-Image); \
                     drive it through `forward_image`"
                        .into(),
                )
            })?
            .forward(packed.audio_rows)?
            .to_dtype(stream)?;
        let x = scatter_rows(
            packed.text_rows,
            &video,
            &audio,
            packed.text_indices,
            packed.video_indices,
            packed.audio_indices,
        )?;
        if self.stream_window.is_some() && self.device.is_cuda() {
            // scatter_rows cats then index_selects into independent packed storage. These
            // per-modality projections are not inputs to any later body/output operation.
            drop(video);
            drop(audio);
        }

        // 2. The stack.
        let x = self.run_stack(
            x,
            packed.adaln_indices,
            packed.tables,
            blocks,
            veda,
            cancel,
            nag,
            None,
            protection,
            observe,
        )?;
        // 3. The shared output norm, then the two heads over their own rows. Gathering before
        //    projecting is bit-identical to the reference's project-then-gather (both heads are
        //    row-wise affine maps) and skips the text rows' outputs, which it discards.
        let x = self
            .projections
            .norm_out
            .apply(&x, norm_out, packed.timestep_indices)?;
        let seq_len = x.dims()[1];
        let video_out =
            self.projections
                .output_head(None)?
                .forward(&crate::denoise::packing::gather_rows(
                    &x,
                    packed.video_indices,
                    seq_len,
                )?)?;
        let audio_out = self
            .projections
            .audio_proj_out
            .as_ref()
            .ok_or_else(|| {
                CandleError::Msg("minimax-h3 dit: this transformer has no audio_proj_out".into())
            })?
            .forward(&crate::denoise::packing::gather_rows(
                &x,
                packed.audio_indices,
                seq_len,
            )?)?;
        Ok((video_out, audio_out))
    }

    /// The 50-block stack over an already-scattered packed sequence `x` — the one block loop both
    /// [`Self::forward_packed`] (H3 video) and [`Self::forward_image`] (MiniMax-H3-Image) run.
    ///
    /// `observe`, when given, sees the residual stream after every layer (`layer`, output) — the
    /// stage taps the image DiT's real-weight parity gate reports with.
    #[allow(clippy::too_many_arguments)]
    fn run_stack(
        &self,
        x: Tensor,
        adaln_indices: &Tensor,
        tables: &MmRopeTables,
        blocks: BlockModulation<'_>,
        veda: Option<(&crate::veda::VedaRuntime, usize)>,
        cancel: Option<&CancelFlag>,
        nag: Option<AttnNag<'_>>,
        pag_perturbation: Option<(&[u32], usize)>,
        protection: Option<crate::protection::ProtectionAttention<'_>>,
        mut observe: Option<&mut LayerObserver<'_>>,
    ) -> Result<Tensor> {
        // The AdaLN index bounds-check runs ONCE here rather than per block: it is a blocking D2H
        // readback, and all 50 blocks gather with the same index tensor against same-shaped
        // tables, so the per-block placement repeated the stall 50× per step for one answer.
        let modulation_rows = match blocks {
            BlockModulation::Cached(cache) => cache.modulation(0)?.scale_msa.dims()[0],
            // One table row block per timestep row of `temb` — `AdaLnProjection::forward` rejects
            // a non-rank-2 `temb` later, so a missing first dim here just defers to that error.
            BlockModulation::Temb(temb) => temb.dims().first().copied().unwrap_or(0) * MODALITY_NUM,
            BlockModulation::CurveCoords(coords) => {
                coords.dims().first().copied().unwrap_or(0) * MODALITY_NUM
            }
        };
        crate::dit::block::check_adaln_indices(adaln_indices, modulation_rows)?;
        let sync_between_layers = layer_cancel_needs_sync(x.dims()[1]);
        let mut apply = |mut x: Tensor, range: std::ops::Range<usize>| -> Result<Tensor> {
            for layer in range {
                let block = self.window_block(layer)?;
                if let Some(cancel) = cancel {
                    if sync_between_layers {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )?;
                    }
                    if cancel.is_cancelled() {
                        return Err(CandleError::Canceled);
                    }
                }
                let protected = protection
                    .map(|active| {
                        active.plan.attention_layout(
                            active.step,
                            layer,
                            active.first_video,
                            active.trailing_start,
                        )
                    })
                    .transpose()?
                    .flatten();
                let guidance = match (nag, protected.as_ref()) {
                    (Some(nag), None) => BlockGuidance::Nag(nag),
                    (None, Some(protected)) => BlockGuidance::Protected(protected),
                    (Some(_), Some(_)) => {
                        return Err(CandleError::Unsupported(
                            "minimax-h3: NAG cannot rebalance selective scene attention".into(),
                        ))
                    }
                    (None, None) => BlockGuidance::Ordinary(pag_perturbation.and_then(
                        |(layers, prefix_len)| {
                            layers.contains(&(layer as u32)).then_some(prefix_len)
                        },
                    )),
                };
                x = match blocks {
                    BlockModulation::Cached(cache) => block.forward_guided(
                        &x,
                        cache.modulation(layer)?,
                        adaln_indices,
                        &self.rope,
                        tables,
                        veda.map(|(runtime, step)| (runtime, layer, step)),
                        cancel,
                        guidance,
                    )?,
                    BlockModulation::Temb(temb) => block.forward_guided(
                        &x,
                        &block.modulation(temb)?,
                        adaln_indices,
                        &self.rope,
                        tables,
                        veda.map(|(runtime, step)| (runtime, layer, step)),
                        cancel,
                        guidance,
                    )?,
                    BlockModulation::CurveCoords(coords) => block.forward_guided(
                        &x,
                        &block.curve_modulation(coords)?,
                        adaln_indices,
                        &self.rope,
                        tables,
                        veda.map(|(runtime, step)| (runtime, layer, step)),
                        cancel,
                        guidance,
                    )?,
                };
                if let Some(active) = protection.filter(|_| protected.is_some()) {
                    active.record_balanced_layer(layer);
                }
                if let Some(observe) = observe.as_mut() {
                    observe(layer, &x)?;
                }
            }
            Ok(x)
        };
        let x = if let Some(window) = self.stream_window {
            let stack = crate::residency::dit_block_stack(self.blocks.len())?;
            let config = candle_gen::block_stack::BlockStackConfig::windowed(window);
            let default_cancel = CancelFlag::default();
            let (x, _diag) = candle_gen::block_stack::run_streamed_windows(
                &stack,
                &self.device,
                0,
                &config,
                cancel.unwrap_or(&default_cancel),
                x,
                &mut candle_gen::block_stack::NoopBlockHooks,
                || Ok(()),
                |_v, range| Ok(range.collect::<Vec<_>>()),
                |&layer, x, _kv, _ctx| apply(x, layer..layer + 1),
            )?;
            x
        } else {
            apply(x, 0..self.blocks.len())?
        };
        Ok(x)
    }

    /// Block `layer` as one forward runs it: the resident block, or — streamed (rung 4) — a device
    /// copy of the host-resident block and its adapter factors, dropped by the caller after use.
    pub(crate) fn window_block(&self, layer: usize) -> Result<std::borrow::Cow<'_, DitBlock>> {
        let block = self.blocks.get(layer).ok_or_else(|| {
            CandleError::Msg(format!(
                "minimax-h3 dit: block {layer} is outside the {}-block stack",
                self.blocks.len()
            ))
        })?;
        if self.stream_window.is_none() {
            return Ok(std::borrow::Cow::Borrowed(block));
        }
        let transferred = block.copy_to_device(&self.device)?;
        tracing::trace!(event="h3_transformer_window_materialized", component="dit",
            first_block=layer, block_count=1, base_bytes=transferred.body_nbytes(),
            device=?self.device.location(), "Materialized prepared DiT body window");
        Ok(std::borrow::Cow::Owned(transferred))
    }

    /// Whether the blocks stay on the host and run through a device window (rung 4).
    pub(crate) fn is_streamed(&self) -> bool {
        self.stream_window.is_some()
    }

    /// Promote a streamed DiT's host block stack to the device, one block at a time, ending the
    /// stream: every later [`Self::window_block`] borrows the resident block. Each host block is
    /// released as its device copy replaces it, so the host stack drains as the device fills. Runs
    /// after the streamed AdaLN precompute (the copies carry no `adaln_proj`); an installed adapter's
    /// factors keep their identity, exactly as a window copy carries them. The trainer's resident +
    /// checkpointed mode (SW-F369): one host→device transfer per run instead of two per step.
    /// Returns the body bytes moved. A no-op on a DiT that is already resident.
    pub(crate) fn promote_streamed_blocks(&mut self) -> Result<usize> {
        if self.stream_window.is_none() {
            return Ok(0);
        }
        let mut moved = 0usize;
        for block in &mut self.blocks {
            let resident = block.copy_to_device(&self.device)?;
            moved += resident.body_nbytes();
            *block = resident;
        }
        self.stream_window = None;
        tracing::info!(
            event = "h3_transformer_blocks_promoted",
            component = "dit",
            blocks = self.blocks.len(),
            body_bytes = moved,
            device = ?self.device.location(),
            "Promoted host-resident DiT blocks to the device"
        );
        Ok(moved)
    }

    /// The image transformer's stack input: `proj_in` over the packed image rows, cast to the text
    /// stream's dtype, scattered with the refined text rows into one `[1, seq_len, hidden]`
    /// sequence — the first stage of [`Self::forward_image`], shared with the trainer (SW-7098).
    pub(crate) fn image_stack_input(
        &self,
        image_rows: &Tensor,
        text_rows: &Tensor,
        text_indices: &[u32],
        image_indices: &[u32],
    ) -> Result<Tensor> {
        let image = self
            .projections
            .proj_in
            .forward(image_rows)?
            .to_dtype(text_rows.dtype())?;
        scatter_blocks(&[
            (text_rows, text_indices, "text"),
            (&image, image_indices, "image"),
        ])
    }

    /// **One MiniMax-H3-Image evaluation** (SW-7091): `MiniMaxH3ImageTransformer2DModel.forward`
    /// over the `[text | image]` packed sequence, with the output projection of sampling step
    /// `pdd_step` — `pdd_proj_out.{pdd_step}`.
    ///
    /// The same modules as [`Self::forward_packed`], minus the audio stream: `proj_in` (float32)
    /// on the image rows cast to the text stream's dtype, the scatter, the shared block stack,
    /// `norm_out`, then the step's head over the image rows only (gather-then-project, the same
    /// identity the video path documents). Returns the `[1, image_rows, patch_dim]` velocity at the
    /// head's float32.
    pub fn forward_image(
        &self,
        packed: &ImageForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        pdd_step: usize,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.forward_image_traced(packed, blocks, norm_out, pdd_step, cancel, None)
    }

    /// [`Self::forward_image`], also recording the stages `trace` asks for (the residual stream
    /// after its listed layers, and `norm_out`'s output — the head's input).
    pub fn forward_image_traced(
        &self,
        packed: &ImageForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        pdd_step: usize,
        cancel: Option<&CancelFlag>,
        trace: Option<&mut ImageDitTrace>,
    ) -> Result<Tensor> {
        self.forward_image_pag_traced(packed, blocks, norm_out, pdd_step, cancel, trace, None)
    }

    /// [`Self::forward_image_traced`] with optional PAG perturbation `(perturbed_layers, prefix_len)`
    /// (SW-7175), applying the exact same `pdd_proj_out.{pdd_step}` head while perturbing only
    /// target-image self-attention (`prefix_len..seq_len`) on `perturbed_layers`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_image_pag_traced(
        &self,
        packed: &ImageForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        pdd_step: usize,
        cancel: Option<&CancelFlag>,
        trace: Option<&mut ImageDitTrace>,
        pag_perturbation: Option<(&[u32], usize)>,
    ) -> Result<Tensor> {
        self.forward_image_heads_traced(
            packed,
            blocks,
            norm_out,
            &[(pdd_step, 1.0)],
            cancel,
            trace,
            pag_perturbation,
        )
    }

    /// [`Self::forward_image_pag_traced`] projecting through a weighted mix of PDD heads,
    /// `Σ wₖ · pdd_proj_out.{k}(x)` over `heads` — the step's
    /// [`candle_gen::gen_core::h3_image::pdd_head_mix`] (SW-7224). A single head at weight `1` is
    /// that head's forward exactly, so the published grid's output is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_image_heads_traced(
        &self,
        packed: &ImageForward<'_>,
        blocks: BlockModulation<'_>,
        norm_out: &NormOutModulation,
        heads: &[(usize, f32)],
        cancel: Option<&CancelFlag>,
        mut trace: Option<&mut ImageDitTrace>,
        pag_perturbation: Option<(&[u32], usize)>,
    ) -> Result<Tensor> {
        if self.cfg.has_audio() {
            return Err(CandleError::Msg(
                "minimax-h3 dit: forward_image needs the image transformer; this is the \
                 audio+video one"
                    .into(),
            ));
        }
        if let Some((layers, prefix_len)) = pag_perturbation {
            if packed.nag.is_some() {
                return Err(CandleError::Unsupported(
                    "minimax-h3 dit: NAG cannot be combined with PAG".into(),
                ));
            }
            let num_blocks = self.blocks.len();
            if let Some(&bad) = layers.iter().find(|&&l| (l as usize) >= num_blocks) {
                return Err(CandleError::Msg(format!(
                    "minimax-h3 dit: PAG layer {bad} is outside 0..{num_blocks}"
                )));
            }
            let seq_len = packed.text_indices.len() + packed.image_indices.len();
            if prefix_len > seq_len {
                return Err(CandleError::Msg(format!(
                    "minimax-h3 dit: PAG prefix_len {prefix_len} exceeds packed seq_len {seq_len}"
                )));
            }
        }
        // Resolve the heads FIRST: a step past the last head is refused before 50 blocks run.
        if heads.is_empty() {
            return Err(CandleError::Msg(
                "minimax-h3-image dit: a forward needs at least one output head".into(),
            ));
        }
        let heads = heads
            .iter()
            .map(|&(k, w)| Ok((self.projections.output_head(Some(k))?, w)))
            .collect::<Result<Vec<_>>>()?;
        candle_gen::execution::runtime(&self.device, self.dtype);
        candle_gen::execution::runtime(packed.text_rows.device(), packed.text_rows.dtype());
        let x = self.image_stack_input(
            packed.image_rows,
            packed.text_rows,
            packed.text_indices,
            packed.image_indices,
        )?;
        let mut record = |layer: usize, x: &Tensor| -> Result<()> {
            if let Some(trace) = trace.as_deref_mut() {
                if trace.layers.contains(&layer) {
                    trace.hidden.push((layer, x.clone()));
                }
            }
            Ok(())
        };
        let x = self.run_stack(
            x,
            packed.adaln_indices,
            packed.tables,
            blocks,
            None,
            cancel,
            packed.nag,
            pag_perturbation,
            None,
            Some(&mut record),
        )?;
        let x = self
            .projections
            .norm_out
            .apply(&x, norm_out, packed.timestep_indices)?;
        if let Some(trace) = trace {
            trace.pre_head = Some(x.clone());
        }
        let seq_len = x.dims()[1];
        let rows = crate::denoise::packing::gather_rows(&x, packed.image_indices, seq_len)?;
        DitProjections::mix_output_heads(&heads, &rows)
    }
}

/// What [`MiniMaxH3Dit`]'s block loop calls after every layer when observed: `(layer, output)`.
type LayerObserver<'a> = dyn FnMut(usize, &Tensor) -> Result<()> + 'a;

/// The intermediate stages one [`MiniMaxH3Dit::forward_image_traced`] records: the residual stream
/// after each of [`Self::layers`] (`[1, seq_len, hidden_size]`, in layer order) and `norm_out`'s
/// output over the whole packed sequence. Diagnostic only — the real-weight parity gate compares
/// each against the reference's own tensors so a miss names the stage it enters at.
#[derive(Debug, Default)]
pub struct ImageDitTrace {
    /// Layers whose output to record.
    pub layers: Vec<usize>,
    /// `(layer, residual stream after it)` for every recorded layer.
    pub hidden: Vec<(usize, Tensor)>,
    /// `norm_out`'s output — the step head's input — once the forward has run.
    pub pre_head: Option<Tensor>,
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

/// Everything one [`MiniMaxH3Dit::forward_image`] needs besides the weights and the modulation.
#[derive(Debug)]
pub struct ImageForward<'a> {
    /// `[1, image_indices.len(), in_channels · prod(patch)]` patchified image rows (float32).
    pub image_rows: &'a Tensor,
    /// `[1, text_indices.len(), hidden_size]` — already `context_embedder` + `token_refiner`.
    pub text_rows: &'a Tensor,
    /// `[seq_len]` — `timestep_index · MODALITY_NUM + token_tag`, what the blocks gather with.
    pub adaln_indices: &'a Tensor,
    /// `[seq_len]` — the **bare** timestep index, what `norm_out` gathers with.
    pub timestep_indices: &'a Tensor,
    /// MM-RoPE tables over the packed sequence's position grid.
    pub tables: &'a MmRopeTables,
    /// Rows the text condition occupies.
    pub text_indices: &'a [u32],
    /// Rows the image occupies.
    pub image_indices: &'a [u32],
    /// Roles of the packed rows when they hold a NAG request's negative prompt as well.
    pub nag: Option<AttnNag<'a>>,
}

/// Everything one [`MiniMaxH3Dit::forward_packed`] needs besides the weights and the modulation.
#[derive(Debug)]
pub struct PackedForward<'a> {
    /// `[1, video_indices.len(), in_channels · prod(patch)]`, conditioning rows first.
    pub video_rows: &'a Tensor,
    /// `[1, audio_indices.len(), audio_in_channels]`, channel-major.
    pub audio_rows: &'a Tensor,
    /// `[1, text_indices.len(), hidden_size]` — already `context_embedder` + `token_refiner`.
    pub text_rows: &'a Tensor,
    /// `[seq_len]` — `timestep_index · MODALITY_NUM + token_tag`, what the blocks gather with.
    pub adaln_indices: &'a Tensor,
    /// `[seq_len]` — the **bare** timestep index, what `norm_out` gathers with.
    pub timestep_indices: &'a Tensor,
    /// MM-RoPE tables over the packed sequence's position grid.
    pub tables: &'a MmRopeTables,
    /// Rows the text condition occupies.
    pub text_indices: &'a [u32],
    /// Rows the video stream occupies — conditioning rows first, and **discontiguous**.
    pub video_indices: &'a [u32],
    /// Rows the audio stream occupies.
    pub audio_indices: &'a [u32],
}

/// The resident path's per-row AdaLN index (`row_class · MODALITY_NUM + token_tag`) and its
/// per-row bare row-class index (`norm_out` gathers with), both constant across steps because
/// neither the class nor the tag of a row ever moves.
fn resident_local_indices(
    classes: &[u32],
    tags: &[u32],
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let local: Vec<u32> = classes
        .iter()
        .zip(tags)
        .map(|(&c, &t)| c * MODALITY_NUM as u32 + t)
        .collect();
    let seq = local.len();
    let local = Tensor::from_vec(local, (seq,), device)?;
    let classes = Tensor::from_slice(classes, (seq,), device)?;
    Ok((local, classes))
}

/// Where a [`MiniMaxH3Dit::forward_packed`] takes its per-block modulation from.
#[derive(Debug, Clone, Copy)]
pub enum BlockModulation<'a> {
    /// The precomputed table the eviction leaves behind.
    Cached(&'a AdaLnCache),
    /// A live timestep embedding, projected per block — the resident path.
    Temb(&'a Tensor),
    /// Live curve coordinates `[row_classes, rank]` — the resident path of a pruned (sc-26684)
    /// checkpoint, projected per block through the reduced projections with no activation.
    CurveCoords(&'a Tensor),
}

/// Scatter `concat(text, video, audio)` into one `[1, seq_len, F]` packed sequence.
///
/// The same single-gather-through-an-inverse-permutation [`PackedLayout::scatter`] performs,
/// expressed over the three index **slices** so a fixture geometry that
/// [`crate::denoise::JointGeometry`] refuses to build can still be driven. The duplicate/coverage
/// checks are kept: a row claimed twice, or not at all, is an error rather than a sequence with a
/// stale value in it.
fn scatter_rows(
    text: &Tensor,
    video: &Tensor,
    audio: &Tensor,
    text_indices: &[u32],
    video_indices: &[u32],
    audio_indices: &[u32],
) -> Result<Tensor> {
    scatter_blocks(&[
        (text, text_indices, "text"),
        (video, video_indices, "video"),
        (audio, audio_indices, "audio"),
    ])
}

/// [`scatter_rows`] over any number of `(rows, indices, name)` blocks, concatenated in order — the
/// single gather through an inverse permutation both the three-stream H3 video sequence and the
/// two-stream MiniMax-H3-Image sequence are built with.
fn scatter_blocks(blocks: &[(&Tensor, &[u32], &str)]) -> Result<Tensor> {
    let seq_len: usize = blocks.iter().map(|(_, idx, _)| idx.len()).sum();
    let mut inverse = vec![u32::MAX; seq_len];
    for (source, &dest) in blocks.iter().flat_map(|(_, idx, _)| idx.iter()).enumerate() {
        if dest as usize >= seq_len {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: row {dest} is outside [0, {seq_len})"
            )));
        }
        if inverse[dest as usize] != u32::MAX {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: row {dest} is claimed by two index tensors"
            )));
        }
        inverse[dest as usize] = source as u32;
    }
    if inverse.contains(&u32::MAX) {
        return Err(CandleError::Msg(
            "minimax-h3 dit: the index tensors do not cover every row".into(),
        ));
    }
    for &(block, idx, what) in blocks {
        let rows = idx.len();
        let s = block.dims();
        if s.len() != 3 || s[0] != 1 || s[1] != rows {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: the {what} block must be [1, {rows}, hidden], got {s:?}"
            )));
        }
    }
    let parts: Vec<&Tensor> = blocks.iter().map(|(t, _, _)| *t).collect();
    let sources = Tensor::cat(&parts, 1)?.contiguous()?;
    let perm = Tensor::from_vec(inverse, (seq_len,), parts[0].device())?;
    Ok(sources.index_select(&perm, 1)?)
}

/// How a [`JointDit`] sources its per-block modulation.
#[derive(Debug, Clone)]
enum Modulation {
    /// The whole schedule projected up front and `adaln_proj` released — the 26.02 GB lever.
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
    dit: MiniMaxH3Dit,
    layout: PackedLayout,
    tables: MmRopeTables,
    text_rows: Tensor,
    modulation: Modulation,
    /// `Some` under [`Modulation::Cached`] — the whole schedule's `norm_out` shift/scale, projected
    /// from the same `temb` the block stack's table was. `None` under [`Modulation::Resident`],
    /// where the table moves every step and is rebuilt inside `forward`.
    norm_out_modulation: Option<NormOutModulation>,
    /// Non-`None` only in [`Modulation::Resident`]: the per-request local AdaLN index, which is
    /// `row_class · MODALITY_NUM + token_tag` rather than the global schedule's row.
    resident_adaln_indices: Option<Tensor>,
    /// Non-`None` only in [`Modulation::Resident`]: the per-row class index `norm_out` gathers with.
    resident_timestep_indices: Option<Tensor>,
    /// Bytes of `adaln_proj` weight released by the eviction, 0 when resident.
    released_bytes: usize,
    /// The run's schedule, kept so [`Self::into_prepared`] can key the warm modulation on it.
    schedule: TimestepSchedule,
    forwards: usize,
    veda: Option<crate::veda::VedaRuntime>,
    protection: Option<crate::protection::JointProtection>,
    /// The request's cancel flag, observed between layers and inside the attention
    /// ([`Self::set_cancel`], sc-26691). `None` keeps the step-boundary check only.
    cancel: Option<CancelFlag>,
    /// The negative caption of an active NAG request ([`Self::bind_negative`], SW-7522).
    nag: Option<VideoNag>,
}

/// What [`JointDit::bind_negative`] adds to a request: the NAG settings, the packed-row roles, and
/// the rows the negative caption appends after the generated video.
struct VideoNag {
    config: NagConfig,
    layout: NagLayout,
    /// The layout's text rows, then the appended caption rows `seq_len..`.
    text_indices: Vec<u32>,
    /// The modality tag of every appended row. They sit at the text rows' class,
    /// [`crate::denoise::RowClass::Video`].
    tags: Vec<u32>,
}

/// The request-independent half of a [`JointDit`]: the DiT after the AdaLN precompute-and-evict,
/// with the whole schedule's modulation and `norm_out` table. The modulation depends only on the
/// run's [`TimestepSchedule`] (step count and the two sigma shifts), so a resident generator keeps
/// one of these warm between requests ([`JointDit::from_prepared`], [`JointDit::into_prepared`])
/// instead of re-reading the DiT and re-projecting the 26 GB `adaln_proj` stack every render.
pub struct PreparedJointDit {
    dit: MiniMaxH3Dit,
    cache: Box<AdaLnCache>,
    norm_out: NormOutModulation,
    released_bytes: usize,
    schedule: TimestepSchedule,
}

/// The joint loop's row classes are fixed; a schedule declaring another count would address the
/// wrong table rows.
fn check_row_classes(schedule: &TimestepSchedule) -> Result<()> {
    if schedule.num_row_classes() != crate::denoise::NUM_ROW_CLASSES {
        return Err(CandleError::Msg(format!(
            "minimax-h3 dit: the schedule declares {} row classes, expected {}",
            schedule.num_row_classes(),
            crate::denoise::NUM_ROW_CLASSES
        )));
    }
    Ok(())
}

impl PreparedJointDit {
    /// Project the whole `schedule`'s modulation and evict `adaln_proj` — resident, by the
    /// precompute-and-evict lever; streamed (rung 4), one host block at a time through the device
    /// window; on a modulation-pruned (sc-26684) checkpoint, by interpolating its curve, which
    /// releases nothing. Consumes the model because the eviction mutates it irreversibly.
    pub fn prepare(mut dit: MiniMaxH3Dit, schedule: TimestepSchedule) -> Result<Self> {
        check_row_classes(&schedule)?;
        let device = dit.device.clone();
        let (cache, norm_out, released_bytes) = if let Some(window) = dit.stream_window {
            let policy = crate::residency::current().ok_or_else(|| {
                CandleError::Msg("streamed AdaLN requires an active request".into())
            })?;
            let input = if let Some(curve) = &dit.curve {
                curve.coordinates(schedule.distinct_timesteps(), &device)?
            } else {
                dit.embed_timesteps(schedule.distinct_timesteps())?
            };
            let norm_out = if let Some(curve) = &dit.curve {
                curve.norm_out_modulation(&input)?
            } else {
                dit.projections.norm_out.modulation(&input)?
            };
            let stack = crate::residency::dit_block_stack(dit.blocks.len())?;
            let config = candle_gen::block_stack::BlockStackConfig::windowed(window);
            let (layers, _diag) = candle_gen::block_stack::run_streamed_windows(
                &stack,
                &device,
                0,
                &config,
                &policy.cancel,
                Vec::with_capacity(dit.blocks.len()),
                &mut candle_gen::block_stack::NoopBlockHooks,
                || Ok(()),
                |_v, range| Ok(range.collect::<Vec<_>>()),
                |&layer, mut layers, _kv, _ctx| {
                    layers.push(dit.blocks[layer].modulation_for_window(&input, &device)?);
                    Ok(layers)
                },
            )?;
            let cache = AdaLnCache::assemble(schedule.clone(), layers, dit.pruning_identity())?;
            for block in &mut dit.blocks {
                block.evict_adaln();
            }
            // Host projections were dropped; no GPU eviction saving is claimed.
            (cache, norm_out, 0)
        } else if let Some(curve) = &dit.curve {
            // The pruned (sc-26684) path. There is no 26.02 GB to evict — the curve operands are
            // ~175 MB of F32 compute buffers — so the precompute releases zero and touches no
            // timestep MLP (there is none to call).
            let (cache, norm_out) = curve.precompute(&dit.blocks, &schedule)?;
            (cache, norm_out, 0)
        } else {
            // The timestep embedding is captured out of the closure so `norm_out`'s own table is
            // projected from the SAME `temb` the block stack's was — a second `embed_timesteps`
            // call would be a second chance to bind the wrong timesteps.
            let mut captured: Option<Tensor> = None;
            let embedder = dit.projections.time_embedder.clone();
            let embed_device = device.clone();
            let (cache, released) = AdaLnCache::precompute_and_evict(
                &mut dit.blocks,
                schedule.clone(),
                AdaLnResidency::PrecomputeAndEvict,
                &device,
                |timesteps| {
                    let temb = embedder
                        .as_ref()
                        .ok_or_else(|| {
                            CandleError::Msg(
                                "minimax-h3 dit: the AdaLN precompute had no timestep embedding \
                                 to evaluate"
                                    .into(),
                            )
                        })?
                        .forward(timesteps, &embed_device)?;
                    captured = Some(temb.clone());
                    Ok(temb)
                },
            )?;
            let temb = captured.ok_or_else(|| {
                CandleError::Msg(
                    "minimax-h3 dit: the AdaLN precompute did not evaluate the timestep embedding"
                        .into(),
                )
            })?;
            let norm_out = dit.projections.norm_out.modulation(&temb)?;
            (cache, norm_out, released)
        };
        Ok(Self {
            dit,
            cache: Box::new(cache),
            norm_out,
            released_bytes,
            schedule,
        })
    }

    /// The evicted DiT.
    pub fn dit(&self) -> &MiniMaxH3Dit {
        &self.dit
    }

    /// Whether this modulation serves a run with `schedule` — the only request input it was
    /// projected from.
    pub fn serves(&self, schedule: &TimestepSchedule) -> bool {
        &self.schedule == schedule
    }
}

impl JointDit {
    /// Build the velocity model for one request.
    ///
    /// * `context` — `[1, num_text_tokens, text_dim]` from the text encoder;
    /// * `schedule` — the run's [`TimestepSchedule`], from [`crate::denoise::adaln_schedule`];
    /// * `residency` — [`AdaLnResidency::PrecomputeAndEvict`] projects the whole schedule up front
    ///   and releases 26.02 GB of `adaln_proj`; [`AdaLnResidency::Resident`] keeps them and projects
    ///   the four row-class timesteps per step.
    ///
    /// Consumes the model because the eviction mutates it irreversibly.
    pub fn new(
        dit: MiniMaxH3Dit,
        layout: PackedLayout,
        context: &Tensor,
        schedule: TimestepSchedule,
        residency: AdaLnResidency,
    ) -> Result<Self> {
        match residency {
            AdaLnResidency::PrecomputeAndEvict => {
                Self::from_prepared(PreparedJointDit::prepare(dit, schedule)?, layout, context)
            }
            AdaLnResidency::Resident => Self::resident(dit, layout, context, schedule),
        }
    }

    /// [`AdaLnResidency::Resident`]: keep `adaln_proj` and project the four row-class timesteps
    /// per step. A streamed DiT has no resident projections, so it always precomputes.
    fn resident(
        dit: MiniMaxH3Dit,
        layout: PackedLayout,
        context: &Tensor,
        schedule: TimestepSchedule,
    ) -> Result<Self> {
        if dit.stream_window.is_some() {
            return Self::from_prepared(PreparedJointDit::prepare(dit, schedule)?, layout, context);
        }
        check_row_classes(&schedule)?;
        let (text_rows, tables) = Self::request_rows(&dit, &layout, context)?;
        // One temb row per ROW CLASS, rebuilt per step; the index tensors are therefore the local
        // `row_class · MODALITY_NUM + tag`, which is constant across steps because neither the
        // class nor the tag of a row ever moves. The pruned (sc-26684) path re-interpolates its
        // curve per step the same way.
        let (local, classes) =
            resident_local_indices(layout.row_classes(), layout.token_tags(), &dit.device)?;
        Ok(Self {
            dit,
            layout,
            tables,
            text_rows,
            modulation: Modulation::Resident,
            norm_out_modulation: None,
            resident_adaln_indices: Some(local),
            resident_timestep_indices: Some(classes),
            released_bytes: 0,
            schedule,
            forwards: 0,
            veda: None,
            protection: None,
            cancel: None,
            nag: None,
        })
    }

    /// The request's refined text rows and rotary tables, checked against `layout`.
    fn request_rows(
        dit: &MiniMaxH3Dit,
        layout: &PackedLayout,
        context: &Tensor,
    ) -> Result<(Tensor, MmRopeTables)> {
        let text_rows = dit.embed_context(context)?;
        if text_rows.dims()[1] != layout.num_text_tokens() {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: the context carries {} rows but the layout declares {} text rows",
                text_rows.dims()[1],
                layout.num_text_tokens()
            )));
        }
        let tables = dit.rope.tables(layout.position_ids())?;
        Ok((text_rows, tables))
    }

    /// Build the velocity model for one request from a DiT whose whole-schedule modulation is
    /// already projected ([`PreparedJointDit::prepare`]) — freshly, or kept warm from an earlier
    /// request with the same schedule.
    pub fn from_prepared(
        prepared: PreparedJointDit,
        layout: PackedLayout,
        context: &Tensor,
    ) -> Result<Self> {
        let PreparedJointDit {
            dit,
            cache,
            norm_out,
            released_bytes,
            schedule,
        } = prepared;
        let (text_rows, tables) = Self::request_rows(&dit, &layout, context)?;
        Ok(Self {
            dit,
            layout,
            tables,
            text_rows,
            modulation: Modulation::Cached(cache),
            norm_out_modulation: Some(norm_out),
            resident_adaln_indices: None,
            resident_timestep_indices: None,
            released_bytes,
            schedule,
            forwards: 0,
            veda: None,
            protection: None,
            cancel: None,
            nag: None,
        })
    }

    /// Release this request's rows, tables, sparse-attention state and cancel flag and return the
    /// prepared DiT for the next request with the same schedule. `None` under
    /// [`AdaLnResidency::Resident`], which has no precomputed modulation to keep.
    pub fn into_prepared(self) -> Option<PreparedJointDit> {
        let Modulation::Cached(cache) = self.modulation else {
            return None;
        };
        Some(PreparedJointDit {
            dit: self.dit,
            cache,
            norm_out: self.norm_out_modulation?,
            released_bytes: self.released_bytes,
            schedule: self.schedule,
        })
    }

    pub(crate) fn set_protection(
        &mut self,
        plan: &gen_core_h3::h3_continuity::H3CarryPlan,
        initial_video: &Tensor,
        evaluations: usize,
    ) -> Result<()> {
        self.protection = crate::protection::JointProtection::new(
            plan,
            &self.layout,
            initial_video,
            evaluations,
            |positions| self.dit.rope.tables(positions),
        )?;
        Ok(())
    }

    pub(crate) fn set_window_protection(
        &mut self,
        protection: &gen_core_h3::h3_protection::H3ProtectionPlan,
        held_video_latents: usize,
        initial_video: &Tensor,
        evaluations: usize,
    ) -> Result<()> {
        self.protection = Some(crate::protection::JointProtection::from_plan(
            protection,
            0..held_video_latents,
            &self.layout,
            initial_video,
            evaluations,
            |positions| self.dit.rope.tables(positions),
        )?);
        Ok(())
    }

    pub(crate) fn window_front_applied(&self, step: usize) -> bool {
        self.protection
            .as_ref()
            .is_some_and(|protection| protection.front_applied(step))
    }

    pub(crate) fn record_protection_execution(&self) {
        if let Some(protection) = self.protection.as_ref() {
            protection.record_execution();
        }
    }

    /// Attach the request's cancel flag so a cancel or stall stop lands within one layer (or one
    /// attention chunk on the budgeted fallback) instead of at the end of a minutes-long forward.
    pub fn set_cancel(&mut self, cancel: &CancelFlag) {
        self.cancel = Some(cancel.clone());
    }

    /// Append the negative caption's own rows after the generated video, so every step is guided by
    /// Normalized Attention Guidance (SW-7522). The rows already packed do not change; only the
    /// generated video rows are guided ([`gen_core_h3::h3_image_nag::video_negative_rows`]).
    ///
    /// Call it once, before the first step. An inactive `config` is refused: NAG off is the
    /// ordinary request, with nothing bound.
    pub(crate) fn bind_negative(
        &mut self,
        negative: &NegativeText,
        config: &NagConfig,
    ) -> Result<()> {
        if self.nag.is_some() {
            return Err(CandleError::Msg(
                "minimax-h3 dit: the request already has a negative caption".into(),
            ));
        }
        if !config.is_active() {
            return Err(CandleError::Msg(
                "minimax-h3 dit: an inactive NAG config binds no negative caption".into(),
            ));
        }
        if self.veda.is_some() {
            return Err(CandleError::Unsupported(
                "minimax-h3: NAG cannot be combined with Veda sparse attention".into(),
            ));
        }
        let caption = self.dit.embed_context(&negative.context)?;
        let caption_rows = caption.dim(1)?;
        if caption_rows != negative.tags.len() {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: the negative context carries {caption_rows} rows but {} modality \
                 tags",
                negative.tags.len()
            )));
        }
        let seq = self.layout.seq_len();
        let (positions, layout) = gen_core_h3::h3_image_nag::video_negative_rows(
            self.layout.num_text_tokens(),
            caption_rows,
            negative.shared_rows,
            seq,
            self.layout.generated_video_rows(),
        )?;
        let added = positions.len();
        let tags = negative.tags[negative.shared_rows..].to_vec();
        if let Some(bad) = tags.iter().find(|&&t| t as usize >= MODALITY_NUM) {
            return Err(CandleError::Msg(format!(
                "minimax-h3 dit: negative caption tag {bad} is outside [0, {MODALITY_NUM})"
            )));
        }
        let text_rows = Tensor::cat(
            &[
                &self.text_rows,
                &caption.narrow(1, negative.shared_rows, added)?,
            ],
            1,
        )?;
        let appended = self
            .dit
            .rope
            .tables_from_rows(&positions, &self.dit.device)?;
        let tables = MmRopeTables {
            cos: Tensor::cat(&[&self.tables.cos, &appended.cos], 0)?,
            sin: Tensor::cat(&[&self.tables.sin, &appended.sin], 0)?,
        };
        // The resident residency's per-row indices are local: class · MODALITY_NUM + tag.
        let class = crate::denoise::RowClass::Video as u32;
        let resident = match (
            &self.resident_adaln_indices,
            &self.resident_timestep_indices,
        ) {
            (Some(local), Some(classes)) => {
                let device = local.device();
                let extra: Vec<u32> = tags
                    .iter()
                    .map(|&tag| class * MODALITY_NUM as u32 + tag)
                    .collect();
                Some((
                    Tensor::cat(&[local, &Tensor::from_vec(extra, (added,), device)?], 0)?,
                    Tensor::cat(
                        &[
                            classes,
                            &Tensor::from_vec(vec![class; added], (added,), device)?,
                        ],
                        0,
                    )?,
                ))
            }
            _ => None,
        };
        let mut text_indices = self.layout.text_indices().to_vec();
        text_indices.extend(seq as u32..(seq + added) as u32);
        self.text_rows = text_rows;
        self.tables = tables;
        if let Some((local, classes)) = resident {
            self.resident_adaln_indices = Some(local);
            self.resident_timestep_indices = Some(classes);
        }
        self.nag = Some(VideoNag {
            config: config.clone(),
            layout,
            text_indices,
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

    /// The step's AdaLN rows for the blocks: the layout's, then a bound negative caption's at the
    /// step's own text-row timestep.
    fn packed_adaln_indices(&self, index: usize, base: &Tensor) -> Result<Tensor> {
        let (Some(nag), Modulation::Cached(cache)) = (&self.nag, &self.modulation) else {
            return Ok(base.clone());
        };
        let class = crate::denoise::RowClass::Video as u32;
        let appended = cache.schedule().adaln_indices(
            index,
            &vec![class; nag.tags.len()],
            &nag.tags,
            base.device(),
        )?;
        self.insert_negative_before_trailing(base, &appended)
    }

    fn insert_negative_before_trailing(&self, base: &Tensor, negative: &Tensor) -> Result<Tensor> {
        let original = self.layout.seq_len();
        let total = base.dim(0)?;
        if total == original {
            return Ok(Tensor::cat(&[base, negative], 0)?);
        }
        Ok(Tensor::cat(
            &[
                &base.narrow(0, 0, original)?,
                negative,
                &base.narrow(0, original, total - original)?,
            ],
            0,
        )?)
    }

    pub fn prepare_veda(
        &mut self,
        request: &candle_gen::gen_core::VedaRequest,
        predictor: Option<&std::path::Path>,
        report: crate::veda::ReportSink,
    ) {
        let cfg = self.dit.config();
        let layout = self
            .protection
            .as_ref()
            .and_then(|p| p.trailing_at(0))
            .map_or(&self.layout, |scene| &scene.layout);
        self.veda = crate::veda::VedaRuntime::prepare(
            request,
            predictor,
            layout,
            cfg.num_layers,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            &self.dit.device,
            report,
        );
    }

    /// Bytes of `adaln_proj` weight the eviction released — 0 under [`AdaLnResidency::Resident`].
    pub fn released_bytes(&self) -> usize {
        self.released_bytes
    }

    /// The loaded checkpoint's pruning identity, `None` on the stock path — the compatibility key
    /// a consumer checks a held [`AdaLnCache`] against ([`AdaLnCache::is_current_for_pruning`]).
    pub fn pruning_identity(&self) -> Option<gen_core_h3::pruned_adaln::PruningIdentity> {
        self.dit.pruning_identity()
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
    fn forward(&mut self, step: &JointStep<'_>) -> Result<(Tensor, Tensor)> {
        self.forward_observed(step, None)
    }
}

impl JointDit {
    /// [`JointVelocity::forward`], with `observe` seeing the residual stream after every layer.
    fn forward_observed(
        &mut self,
        step: &JointStep<'_>,
        observe: Option<&mut LayerObserver<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        self.forwards += 1;

        let trailing = self
            .protection
            .as_ref()
            .and_then(|p| p.trailing_at(step.index));
        let (layout, tables) = trailing.map_or((&self.layout, &self.tables), |scene| {
            (&scene.layout, &scene.tables)
        });
        // Keep the bound negative caption at its original packed indices. A temporary trailing
        // scene follows it as shared K/V context and keeps the existing generated rows as targets.
        let original = self.layout.seq_len();
        let trailing_rows = layout.seq_len() - original;
        let trailing_nag = self.nag.as_ref().filter(|_| trailing_rows != 0);
        let extended_tables = trailing_nag
            .map(|_| -> Result<MmRopeTables> {
                Ok(MmRopeTables {
                    cos: Tensor::cat(
                        &[
                            &self.tables.cos,
                            &tables.cos.narrow(0, original, trailing_rows)?,
                        ],
                        0,
                    )?,
                    sin: Tensor::cat(
                        &[
                            &self.tables.sin,
                            &tables.sin.narrow(0, original, trailing_rows)?,
                        ],
                        0,
                    )?,
                })
            })
            .transpose()?;
        let tables = extended_tables.as_ref().unwrap_or(tables);
        let extended_nag = trailing_nag
            .map(|nag| nag.layout.with_shared_suffix(trailing_rows))
            .transpose()?;
        let nag_attention = self.attn_nag().map(|mut nag| {
            if let Some(layout) = &extended_nag {
                nag.layout = layout;
            }
            nag
        });
        let video_indices = trailing_nag.map(|nag| {
            let mut indices = layout.video_indices().to_vec();
            let first_trailing = indices.len() - trailing_rows;
            for i in &mut indices[first_trailing..] {
                *i += nag.tags.len() as u32;
            }
            indices
        });
        let inputs = self
            .protection
            .as_ref()
            .map(|p| p.prepare_step(step, layout, trailing))
            .transpose()?;
        let attention = self
            .protection
            .as_ref()
            .map(|p| p.attention_at(step.index, &self.layout, trailing));

        // The two row-addressing tensors. `timestep_indices` is DERIVED from `adaln_indices` rather
        // than rebuilt, so the block stack and `norm_out` cannot be handed inconsistent rows.
        let (adaln_indices, timestep_indices, resident_temb) = match &self.modulation {
            Modulation::Cached(_) => {
                let indices = match &inputs {
                    Some(inputs) => self.schedule.adaln_indices(
                        step.index,
                        &inputs.classes,
                        layout.token_tags(),
                        &self.dit.device,
                    )?,
                    None => step.adaln_indices.clone(),
                };
                let indices = self.packed_adaln_indices(step.index, &indices)?;
                let timesteps = AdaLayerNormOut::timestep_indices_from_adaln(&indices)?;
                (indices, timesteps, None)
            }
            Modulation::Resident => {
                let (local, classes) = match &inputs {
                    Some(inputs) => resident_local_indices(
                        &inputs.classes,
                        layout.token_tags(),
                        &self.dit.device,
                    )?,
                    None => self
                        .resident_adaln_indices
                        .clone()
                        .zip(self.resident_timestep_indices.clone())
                        .ok_or_else(|| {
                            CandleError::Msg("minimax-h3 dit: resident row indices missing".into())
                        })?,
                };
                let (local, classes) =
                    if let Some(nag) = self.nag.as_ref().filter(|_| inputs.is_some()) {
                        let negative_indices = |resident: &Option<Tensor>| -> Result<Tensor> {
                            let rows = resident.as_ref().ok_or_else(|| {
                                CandleError::Msg(
                                    "minimax-h3 dit: resident negative rows missing".into(),
                                )
                            })?;
                            Ok(rows.narrow(0, original, nag.tags.len())?)
                        };
                        (
                            self.insert_negative_before_trailing(
                                &local,
                                &negative_indices(&self.resident_adaln_indices)?,
                            )?,
                            self.insert_negative_before_trailing(
                                &classes,
                                &negative_indices(&self.resident_timestep_indices)?,
                            )?,
                        )
                    } else {
                        (local, classes)
                    };
                (
                    local,
                    classes,
                    Some(if self.dit.curve.is_some() {
                        self.dit.curve_coordinates(&step.row_timesteps)?
                    } else {
                        self.dit.embed_timesteps(&step.row_timesteps)?
                    }),
                )
            }
        };

        // `norm_out`'s table is per-timestep, so under the resident residency it moves every step
        // and is rebuilt from that step's own four row-class timesteps.
        let norm_out = match (&resident_temb, &self.norm_out_modulation) {
            (Some(temb), _) => {
                if let Some(curve) = &self.dit.curve {
                    curve.norm_out_modulation(temb)?
                } else {
                    self.dit.projections.norm_out.modulation(temb)?
                }
            }
            (None, Some(cached)) => cached.clone(),
            (None, None) => {
                return Err(CandleError::Msg(
                    "minimax-h3 dit: the cached residency has no norm_out modulation".into(),
                ))
            }
        };

        let packed = PackedForward {
            video_rows: inputs
                .as_ref()
                .map_or(step.video_rows, |inputs| &inputs.video),
            audio_rows: step.audio_rows,
            text_rows: &self.text_rows,
            adaln_indices: &adaln_indices,
            timestep_indices: &timestep_indices,
            tables,
            // The layout's OWN index tensors drive the scatter, so a wrong one produces a wrong
            // sequence rather than a coincidentally-right concatenation. A bound negative caption's
            // rows follow the layout's text rows.
            text_indices: self
                .nag
                .as_ref()
                .map_or(layout.text_indices(), |nag| nag.text_indices.as_slice()),
            video_indices: video_indices
                .as_deref()
                .unwrap_or_else(|| layout.video_indices()),
            audio_indices: layout.audio_indices(),
        };
        let blocks = match (&self.modulation, &resident_temb) {
            (Modulation::Cached(cache), _) => BlockModulation::Cached(cache),
            (Modulation::Resident, Some(temb)) => {
                if self.dit.curve.is_some() {
                    BlockModulation::CurveCoords(temb)
                } else {
                    BlockModulation::Temb(temb)
                }
            }
            (Modulation::Resident, None) => {
                return Err(CandleError::Msg(
                    "minimax-h3 dit: resident residency without a timestep embedding".into(),
                ))
            }
        };
        let (video, audio) = self.dit.forward_packed_veda(
            &packed,
            blocks,
            &norm_out,
            self.veda.as_ref().map(|v| (v, step.index)),
            self.cancel.as_ref(),
            nag_attention,
            attention,
            observe,
        )?;
        let has_trailing = trailing.is_some();
        let video = if has_trailing {
            video.narrow(1, 0, self.layout.video_indices().len())?
        } else {
            video
        };
        if let Some((protection, inputs)) = self.protection.as_mut().zip(inputs.as_ref()) {
            protection.record_evaluation(step.index, inputs, has_trailing);
        }
        Ok((video, audio))
    }
}

/// Tensors the published MiniMax-H3-Image `transformer_diffusers/` partition carries:
/// `50 · 12 + 21 + 23` — the H3 block stack and refiner plus [`DitProjections::names_image`].
pub const PUBLISHED_IMAGE_DIT_TENSORS: usize = 644;

/// **MiniMax-H3-Image's DiT as the six-step loop's velocity model** (SW-7091).
///
/// The [`JointDit`] counterpart for one `text2image` request: the refined text rows, the rotary
/// tables and the whole schedule's modulation are built once, and a step is "project, scatter, 50
/// blocks, norm, the step's head".
///
/// The fixed schedule enumerates every timestep the run evaluates at (six, plus an edit's
/// reference rows' constant `0.999`), so construction always takes the precompute-and-evict
/// lever: [`AdaLnCache::precompute_and_evict`] projects the six timesteps' modulation for every
/// block and releases `adaln_proj` (26.02 GB at the shipped geometry, the same tensors H3 video
/// evicts).
pub struct ImageDit {
    dit: MiniMaxH3Dit,
    tables: MmRopeTables,
    text_rows: Tensor,
    cache: AdaLnCache,
    norm_out: NormOutModulation,
    temb: Tensor,
    row_classes: Vec<u32>,
    token_tags: Vec<u32>,
    text_indices: Vec<u32>,
    image_indices: Vec<u32>,
    conditioning_rows: usize,
    nag: Option<PreparedNag>,
    released_bytes: usize,
    timesteps: Vec<f32>,
    has_references: bool,
    forwards: usize,
    cancel: Option<CancelFlag>,
}

/// The NAG settings and packed-row roles of one request, set by [`ImageDit::bind_negative`].
struct PreparedNag {
    config: NagConfig,
    layout: NagLayout,
}

/// The negative caption of an active NAG request.
pub(crate) struct NegativeText {
    /// `[1, rows, text_dim]`, the conditioner's layer-50 hidden state of the whole caption.
    pub(crate) context: Tensor,
    /// The modality tag of every row.
    pub(crate) tags: Vec<u32>,
    /// Leading rows that the caption shares with the positive one: they are refined with it, and the
    /// blocks read the positive rows ([`gen_core_h3::h3_image_nag::negative_rows`]).
    pub(crate) shared_rows: usize,
}

impl NegativeText {
    /// The caption made of the first `shared_rows` rows of the positive one and then `own`.
    pub(crate) fn after_shared(
        (positive, positive_tags): (&Tensor, &[u32]),
        shared_rows: usize,
        own: Tensor,
        own_tags: &[u32],
    ) -> Result<Self> {
        Ok(Self {
            context: match shared_rows {
                0 => own,
                rows => Tensor::cat(&[&positive.narrow(1, 0, rows)?, &own], 1)?,
            },
            tags: [&positive_tags[..shared_rows], own_tags].concat(),
            shared_rows,
        })
    }
}

/// The request-independent half of an [`ImageDit`]: the DiT after the AdaLN precompute-and-evict,
/// with the whole schedule's modulation. The modulation depends only on the fixed timesteps and on
/// whether reference rows are present, so a resident generator keeps one of these warm between
/// requests ([`ImageDit::from_prepared`], [`ImageDit::into_prepared`]) instead of re-reading the
/// DiT and re-projecting the 26 GB `adaln_proj` stack every render.
///
/// Tables projected with the reference rows' `0.999` timestep also serve a request without
/// references: its rows gather only the steps' own entries.
pub struct PreparedImageDit {
    dit: MiniMaxH3Dit,
    cache: AdaLnCache,
    norm_out: NormOutModulation,
    temb: Tensor,
    released_bytes: usize,
    timesteps: Vec<f32>,
    has_references: bool,
}

impl PreparedImageDit {
    /// Precompute the modulation of `timesteps` (plus the reference rows' constant `0.999` when
    /// `has_references`) and evict `adaln_proj`. Consumes the model because the eviction mutates
    /// it irreversibly.
    pub fn prepare(mut dit: MiniMaxH3Dit, timesteps: &[f32], has_references: bool) -> Result<Self> {
        // SW-7095, rung 4: the streamed precompute observes the active request's cancel flag.
        let cancel = if dit.stream_window.is_some() {
            crate::residency::current()
                .ok_or_else(|| {
                    CandleError::Msg(
                        "minimax-h3-image dit: streamed AdaLN requires an active request".into(),
                    )
                })?
                .cancel
        } else {
            CancelFlag::default()
        };
        let ImageModulation {
            cache,
            norm_out,
            temb,
            released_bytes,
        } = image_modulation(&mut dit, timesteps, has_references, &cancel)?;
        Ok(Self {
            dit,
            cache,
            norm_out,
            temb,
            released_bytes,
            timesteps: timesteps.to_vec(),
            has_references,
        })
    }

    /// The evicted DiT.
    pub fn dit(&self) -> &MiniMaxH3Dit {
        &self.dit
    }

    /// Whether this modulation serves a request with `timesteps` and (or without) references —
    /// the only request inputs it was projected from.
    pub fn serves(&self, timesteps: &[f32], has_references: bool) -> bool {
        (self.has_references || !has_references) && self.timesteps.as_slice() == timesteps
    }

    /// Exchange the installed adapter stack for `specs`, keeping the base weights and the
    /// modulation tables. Every H3-Image adapter is a forward-time residual over its projection,
    /// never a merged weight, so the result is the DiT a cold load with `specs` prepares, provided
    /// neither stack adapts a projection the AdaLN precompute reads
    /// (`crate::adapters::is_modulation_path`); the caller checks that. On an error the DiT holds
    /// a partial stack and must be dropped.
    pub fn replace_adapters(&mut self, specs: &[candle_gen::gen_core::AdapterSpec]) -> Result<()> {
        self.dit.clear_adapters();
        if !specs.is_empty() {
            crate::adapters::apply_minimax_h3_image_adapters(&mut self.dit, specs)?;
        }
        Ok(())
    }

    /// Remove the installed adapter stack; see [`Self::replace_adapters`].
    pub fn clear_adapters(&mut self) {
        self.dit.clear_adapters();
    }
}

impl ImageDit {
    /// Build the velocity model for one request.
    ///
    /// * `context` — `[1, num_text_tokens, text_dim]`, the conditioner's layer-50 hidden state;
    /// * `timesteps` — the schedule's `t = 1 − σ` per step
    ///   ([`gen_core_h3::h3_schedule::SigmaSchedule::timesteps`]); step `i` is evaluated at
    ///   `timesteps[i]` through head `i`, so there must be no more steps than heads.
    ///
    /// Consumes the model because the eviction mutates it irreversibly.
    pub fn new(
        dit: MiniMaxH3Dit,
        layout: &crate::image_pipeline::ImageLayout,
        context: &Tensor,
        timesteps: &[f32],
    ) -> Result<Self> {
        let prepared = PreparedImageDit::prepare(dit, timesteps, layout.num_reference_rows() > 0)?;
        Self::from_prepared(prepared, layout, context)
    }

    /// Build the velocity model for one request from an already-prepared DiT, which must have
    /// been prepared with the reference rows' timestep when this layout has reference rows.
    pub fn from_prepared(
        prepared: PreparedImageDit,
        layout: &crate::image_pipeline::ImageLayout,
        context: &Tensor,
    ) -> Result<Self> {
        let PreparedImageDit {
            dit,
            cache,
            norm_out,
            temb,
            released_bytes,
            timesteps,
            has_references,
        } = prepared;
        if !has_references && layout.num_reference_rows() > 0 {
            return Err(CandleError::Msg(
                "minimax-h3-image dit: the modulation was prepared without reference rows but \
                 the layout has them"
                    .into(),
            ));
        }
        let text_rows = dit.embed_context(context)?;
        if text_rows.dims()[1] != layout.num_text_tokens() {
            return Err(CandleError::Msg(format!(
                "minimax-h3-image dit: the context carries {} rows but the layout declares {} \
                 text rows",
                text_rows.dims()[1],
                layout.num_text_tokens()
            )));
        }
        let device = dit.device.clone();
        let tables = dit.rope.tables_from_rows(layout.position_ids(), &device)?;
        debug_assert!(
            layout
                .text_indices()
                .iter()
                .copied()
                .eq(0..layout.num_text_tokens() as u32)
                && layout
                    .image_indices()
                    .iter()
                    .copied()
                    .eq(layout.num_text_tokens() as u32..layout.seq_len() as u32),
            "ImageLayout must pack [text | references | generated] contiguously"
        );
        Ok(Self {
            dit,
            tables,
            text_rows,
            cache,
            norm_out,
            temb,
            row_classes: layout.row_classes(),
            token_tags: layout.token_tags().to_vec(),
            text_indices: layout.text_indices().to_vec(),
            image_indices: layout.image_indices().to_vec(),
            conditioning_rows: layout.num_conditioning_rows(),
            nag: None,
            released_bytes,
            timesteps,
            has_references,
            forwards: 0,
            cancel: None,
        })
    }

    /// Append the negative caption's rows to the packed sequence, so every step is guided by
    /// Normalized Attention Guidance. The rows already packed do not change.
    pub(crate) fn bind_negative(
        &mut self,
        negative: &NegativeText,
        config: &NagConfig,
    ) -> Result<()> {
        if self.nag.is_some() {
            return Err(CandleError::Msg(
                "minimax-h3-image dit: the request already has a negative caption".into(),
            ));
        }
        let caption = self.dit.embed_context(&negative.context)?;
        let caption_rows = caption.dim(1)?;
        if caption_rows != negative.tags.len() {
            return Err(CandleError::Msg(format!(
                "minimax-h3-image dit: the negative context carries {caption_rows} rows but {} \
                 modality tags",
                negative.tags.len()
            )));
        }
        let text = self.text_indices.len();
        let seq = text + self.image_indices.len();
        let (positions, layout) = gen_core_h3::h3_image_nag::negative_rows(
            text,
            caption_rows,
            negative.shared_rows,
            self.conditioning_rows - text,
            seq - self.conditioning_rows,
        )?;
        let added = positions.len();
        self.text_rows = Tensor::cat(
            &[
                &self.text_rows,
                &caption.narrow(1, negative.shared_rows, added)?,
            ],
            1,
        )?;
        let tables = self
            .dit
            .rope
            .tables_from_rows(&positions, &self.dit.device)?;
        self.tables = MmRopeTables {
            cos: Tensor::cat(&[&self.tables.cos, &tables.cos], 0)?,
            sin: Tensor::cat(&[&self.tables.sin, &tables.sin], 0)?,
        };
        self.text_indices.extend(seq as u32..(seq + added) as u32);
        self.token_tags
            .extend_from_slice(&negative.tags[negative.shared_rows..]);
        // Caption rows sit at the step's own timestep.
        self.row_classes.resize(seq + added, 0);
        self.nag = Some(PreparedNag {
            config: config.clone(),
            layout,
        });
        Ok(())
    }

    fn attn_nag(&self) -> Option<AttnNag<'_>> {
        self.nag.as_ref().map(|nag| AttnNag {
            layout: &nag.layout,
            config: &nag.config,
        })
    }

    /// Release this request's rows, tables and cancel flag and return the prepared DiT for the
    /// next request.
    pub fn into_prepared(self) -> PreparedImageDit {
        PreparedImageDit {
            dit: self.dit,
            cache: self.cache,
            norm_out: self.norm_out,
            temb: self.temb,
            released_bytes: self.released_bytes,
            timesteps: self.timesteps,
            has_references: self.has_references,
        }
    }

    /// Attach the request's cancel flag, observed between layers as on [`JointDit`].
    pub fn set_cancel(&mut self, cancel: &CancelFlag) {
        self.cancel = Some(cancel.clone());
    }

    /// Bytes of `adaln_proj` weight the eviction released.
    pub fn released_bytes(&self) -> usize {
        self.released_bytes
    }

    /// Model evaluations run so far — exactly one per step.
    pub fn forwards(&self) -> usize {
        self.forwards
    }

    /// The DiT itself.
    pub fn dit(&self) -> &MiniMaxH3Dit {
        &self.dit
    }

    /// The timestep embedding the whole run's modulation was projected from —
    /// `[num_distinct_timesteps, time_embed_dim]`, rows in
    /// [`TimestepSchedule::distinct_timesteps`] order.
    pub fn temb(&self) -> &Tensor {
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
    /// in tables of the cache's shape instead (the reference's own projection). Not counted as a
    /// forward.
    pub fn block_forward(
        &self,
        step: usize,
        layer: usize,
        hidden: &Tensor,
        modulation: Option<&AdaLnModulation>,
    ) -> Result<Tensor> {
        let block = self.dit.blocks.get(layer).ok_or_else(|| {
            CandleError::Msg(format!(
                "minimax-h3-image dit: block {layer} is outside the {}-block stack",
                self.dit.blocks.len()
            ))
        })?;
        let device = self.dit.device.clone();
        let adaln_indices = self.cache.schedule().adaln_indices(
            step,
            &self.row_classes,
            &self.token_tags,
            &device,
        )?;
        let modulation = match modulation {
            Some(m) => m,
            None => self.cache.modulation(layer)?,
        };
        crate::dit::block::check_adaln_indices(&adaln_indices, modulation.scale_msa.dims()[0])?;
        let transferred;
        let block = if self.dit.stream_window.is_some() {
            transferred = block.copy_to_device(&device)?;
            &transferred
        } else {
            block
        };
        block.forward_guided(
            hidden,
            modulation,
            &adaln_indices,
            &self.dit.rope,
            &self.tables,
            None,
            None,
            self.attn_nag()
                .map_or(BlockGuidance::Ordinary(None), BlockGuidance::Nag),
        )
    }

    /// One step's velocity, also recording the stages `trace` asks for — the diagnostic twin of
    /// [`crate::image_pipeline::ImageVelocity::forward`], counted as a forward the same way.
    pub fn forward_traced(
        &mut self,
        step: usize,
        image_rows: &Tensor,
        trace: &mut ImageDitTrace,
    ) -> Result<Tensor> {
        self.forward_inner(step, image_rows, Some(trace), None)
    }

    /// Second conditional velocity pass for Perturbed-Attention Guidance (SW-7175) at sampling step
    /// `step`: projects through the exact same `pdd_proj_out.{step}` head while perturbing only
    /// target-image self-attention (`self.conditioning_rows..seq_len`) on `perturbed_layers`.
    pub fn forward_perturbed(
        &mut self,
        step: usize,
        image_rows: &Tensor,
        perturbed_layers: &[u32],
    ) -> Result<Tensor> {
        self.forward_inner(
            step,
            image_rows,
            None,
            Some((perturbed_layers, self.conditioning_rows)),
        )
    }

    fn forward_inner(
        &mut self,
        step: usize,
        image_rows: &Tensor,
        trace: Option<&mut ImageDitTrace>,
        pag_perturbation: Option<(&[u32], usize)>,
    ) -> Result<Tensor> {
        self.forward_inner_heads(step, &[(step, 1.0)], image_rows, trace, pag_perturbation)
    }

    /// One evaluation at sampling step `step` (its AdaLN row), projected through the PDD head mix
    /// `heads` (SW-7224).
    fn forward_inner_heads(
        &mut self,
        step: usize,
        heads: &[(usize, f32)],
        image_rows: &Tensor,
        trace: Option<&mut ImageDitTrace>,
        pag_perturbation: Option<(&[u32], usize)>,
    ) -> Result<Tensor> {
        self.forwards += 1;
        let device = self.dit.device.clone();
        let adaln_indices = self.cache.schedule().adaln_indices(
            step,
            &self.row_classes,
            &self.token_tags,
            &device,
        )?;
        let timestep_indices = AdaLayerNormOut::timestep_indices_from_adaln(&adaln_indices)?;
        let packed = ImageForward {
            image_rows,
            text_rows: &self.text_rows,
            adaln_indices: &adaln_indices,
            timestep_indices: &timestep_indices,
            tables: &self.tables,
            text_indices: &self.text_indices,
            image_indices: &self.image_indices,
            nag: self.attn_nag(),
        };
        self.dit.forward_image_heads_traced(
            &packed,
            BlockModulation::Cached(&self.cache),
            &self.norm_out,
            heads,
            self.cancel.as_ref(),
            trace,
            pag_perturbation,
        )
    }
}

/// One image request's whole-schedule modulation: the block stack's AdaLN tables over every
/// distinct timestep the run evaluates at (the six steps, plus an edit's reference rows' constant
/// `0.999`), `norm_out`'s table from the same timestep embedding, and the bytes the precompute
/// released. Every block's `adaln_proj` is evicted afterwards — resident, by the
/// precompute-and-evict lever; streamed (rung 4), one host block at a time through the device
/// window, observing `cancel`. Shared by [`ImageDit::new`] and the trainer (SW-7098), so a training
/// step gathers the modulation the render does.
pub(crate) struct ImageModulation {
    pub(crate) cache: AdaLnCache,
    pub(crate) norm_out: NormOutModulation,
    pub(crate) temb: Tensor,
    pub(crate) released_bytes: usize,
}

/// See [`ImageModulation`]. `timesteps` are the schedule's `t = 1 − σ`, one per step, at most one
/// per output head.
pub(crate) fn image_modulation(
    dit: &mut MiniMaxH3Dit,
    timesteps: &[f32],
    has_references: bool,
    cancel: &CancelFlag,
) -> Result<ImageModulation> {
    let heads = dit.cfg.num_pdd_heads().ok_or_else(|| {
        CandleError::Msg(
            "minimax-h3-image dit: ImageDit needs the image transformer; this is the \
                 audio+video one"
                .into(),
        )
    })?;
    if timesteps.is_empty() || timesteps.len() > heads {
        return Err(CandleError::Msg(format!(
            "minimax-h3-image dit: {} sampling steps for a checkpoint with {heads} per-step \
                 heads",
            timesteps.len()
        )));
    }
    if dit.curve.is_some() {
        return Err(CandleError::Msg(
            "minimax-h3-image dit: the modulation-pruned DiT path is not wired for the image \
                 transformer"
                .into(),
        ));
    }
    // Row class 0 is the step's timestep, which every text and generated row sits at; an
    // edit's reference rows are class 1, held at `REFERENCE_NOISE_AUG` for every step
    // (`MiniMaxH3ImageSetTimestepsStep.row_timestep_plan`). One step per head.
    let schedule = TimestepSchedule::new(
        timesteps
            .iter()
            .map(|&t| {
                if has_references {
                    vec![t, candle_gen::gen_core::h3_image::REFERENCE_NOISE_AUG]
                } else {
                    vec![t]
                }
            })
            .collect(),
    )?;
    let device = dit.device.clone();
    let (cache, released_bytes, norm_out, temb) = if let Some(window) = dit.stream_window {
        // SW-7095, rung 4: the blocks stay on the host in runtime format. Each block's
        // `adaln_proj` is copied to the device, projected over the whole schedule and dropped
        // — one block at a time, exactly as H3 video's `JointDit` streamed precompute — then
        // every host projection is released. The device never held the 26 GB, so no device
        // eviction saving is claimed.
        let temb = dit.embed_timesteps(schedule.distinct_timesteps())?;
        let norm_out = dit.projections.norm_out.modulation(&temb)?;
        let stack = crate::residency::dit_block_stack(dit.blocks.len())?;
        let config = candle_gen::block_stack::BlockStackConfig::windowed(window);
        let (layers, _diag) = candle_gen::block_stack::run_streamed_windows(
            &stack,
            &device,
            0,
            &config,
            cancel,
            Vec::with_capacity(dit.blocks.len()),
            &mut candle_gen::block_stack::NoopBlockHooks,
            || Ok(()),
            |_v, range| Ok(range.collect::<Vec<_>>()),
            |&layer, mut layers, _kv, _ctx| {
                layers.push(dit.blocks[layer].modulation_for_window(&temb, &device)?);
                Ok(layers)
            },
        )?;
        let cache = AdaLnCache::assemble(schedule, layers, dit.pruning_identity())?;
        for block in &mut dit.blocks {
            block.evict_adaln();
        }
        (cache, 0, norm_out, temb)
    } else {
        let mut captured: Option<Tensor> = None;
        let embedder = dit.projections.time_embedder.clone().ok_or_else(|| {
            CandleError::Msg("minimax-h3-image dit: the checkpoint has no timestep MLP".into())
        })?;
        let (cache, released_bytes) = AdaLnCache::precompute_and_evict(
            &mut dit.blocks,
            schedule,
            AdaLnResidency::PrecomputeAndEvict,
            &device,
            |ts| {
                let temb = embedder.forward(ts, &device)?;
                captured = Some(temb.clone());
                Ok(temb)
            },
        )?;
        let temb = captured.ok_or_else(|| {
            CandleError::Msg(
                "minimax-h3-image dit: the AdaLN precompute did not evaluate the timestep \
                     embedding"
                    .into(),
            )
        })?;
        // `norm_out`'s table from the SAME `temb` the block stack's was projected from.
        let norm_out = dit.projections.norm_out.modulation(&temb)?;
        (cache, released_bytes, norm_out, temb)
    };
    Ok(ImageModulation {
        cache,
        norm_out,
        temb,
        released_bytes,
    })
}

impl crate::image_pipeline::ImageVelocity for ImageDit {
    fn forward(&mut self, step: usize, image_rows: &Tensor) -> Result<Tensor> {
        self.forward_inner(step, image_rows, None, None)
    }

    fn forward_heads(
        &mut self,
        step: usize,
        heads: &[(usize, f32)],
        image_rows: &Tensor,
    ) -> Result<Tensor> {
        self.forward_inner_heads(step, heads, image_rows, None, None)
    }

    fn forward_perturbed_heads(
        &mut self,
        step: usize,
        heads: &[(usize, f32)],
        image_rows: &Tensor,
        perturbed_layers: &[u32],
    ) -> Result<Tensor> {
        let prefix = self.conditioning_rows;
        self.forward_inner_heads(
            step,
            heads,
            image_rows,
            None,
            Some((perturbed_layers, prefix)),
        )
    }

    fn forward_perturbed(
        &mut self,
        step: usize,
        image_rows: &Tensor,
        perturbed_layers: &[u32],
    ) -> Result<Tensor> {
        ImageDit::forward_perturbed(self, step, image_rows, perturbed_layers)
    }
}

/// Packed-sequence length from which [`MiniMaxH3Dit`]'s per-layer cancel check synchronizes the
/// device first. Below it a whole forward is short enough that the denoise loop's per-step
/// synchronize already bounds cancel latency; at and above it (every multi-second canvas, and the
/// ~141k-row reference renders sc-26691 diagnosed) one layer costs far more than a synchronize, so
/// cancels are observed per layer. Unit-sized fixtures never pay a synchronize.
pub const LAYER_CANCEL_SYNC_ROWS: usize = 16_384;

/// Whether the per-layer cancel check must synchronize first (see [`LAYER_CANCEL_SYNC_ROWS`]).
pub fn layer_cancel_needs_sync(seq_len: usize) -> bool {
    seq_len >= LAYER_CANCEL_SYNC_ROWS
}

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

    /// SW-7091: the image transformer's declared set is the published 644 of
    /// `transformer_diffusers/` — the same 21 refiner and 600 block names, and 23 top-level ones
    /// with no audio tensor and no `proj_out`.
    #[test]
    fn the_declared_image_names_are_the_published_six_hundred_and_forty_four() {
        let cfg = MiniMaxH3DitConfig::image();
        let names = MiniMaxH3Dit::names(&cfg);
        assert_eq!(names.len(), PUBLISHED_IMAGE_DIT_TENSORS);
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "no name is declared twice");
        let top: Vec<&String> = names
            .iter()
            .filter(|n| !n.starts_with("transformer_blocks.") && !n.starts_with("token_refiner."))
            .collect();
        assert_eq!(top.len(), 23);
        assert!(top
            .iter()
            .all(|n| !n.contains("audio") && !n.starts_with("proj_out.")));
        assert!(names.contains(&"pdd_proj_out.5.weight".to_string()));
        assert!(!names.contains(&"pdd_proj_out.6.weight".to_string()));
        let video = MiniMaxH3Dit::names(&MiniMaxH3DitConfig::default());
        let shared = |v: &[String]| -> Vec<String> {
            v.iter()
                .filter(|n| n.starts_with("transformer_blocks.") || n.starts_with("token_refiner."))
                .cloned()
                .collect()
        };
        assert_eq!(
            shared(&names),
            shared(&video),
            "the stack is H3's, name for name"
        );
    }
}

#[cfg(test)]
mod veda_controls_tests {
    use super::*;
    use crate::denoise::{
        adaln_schedule, denoise_av, JointGeometry, JointSchedule, NUM_ROW_CLASSES, TEXT_TAG,
    };
    use crate::dit::positions::{KeyframeAnchor, ReferenceLatentGeometry};
    use crate::reference::ReferenceKind;
    use candle_gen::gen_core::{CancelFlag, VedaBudget, VedaRequest};

    fn config() -> MiniMaxH3DitConfig {
        MiniMaxH3DitConfig {
            num_attention_heads: 4,
            attention_head_dim: 24,
            hidden_size: 64,
            num_layers: 2,
            num_refiner_layers: 2,
            ffn_dim: 32,
            text_dim: 40,
            freq_dim: 16,
            time_embed_hidden_dim: 64,
            time_embed_dim: 48,
            rope_freq_dim: 2,
            ..Default::default()
        }
    }
    fn proof_device() -> Device {
        match std::env::var("SCENEWORKS_H3_STREAM_PROOF_DEVICE")
            .ok()
            .as_deref()
        {
            None => Device::Cpu,
            Some("cuda:0") => {
                Device::new_cuda(0).expect("explicit CUDA proof requires logical GPU0")
            }
            Some(other) => panic!("unsupported explicit H3 proof device: {other}"),
        }
    }
    fn weights_on(bits: Option<usize>, device: &Device) -> Weights {
        let mut map = candle_gen::candle_core::safetensors::load(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/dit_block.safetensors"
            ),
            device,
        )
        .unwrap();
        if let Some(bits) = bits {
            // Native q4/q8 attention projection loaders, not a fake enum standing in for a tier.
            let lanes = 32 / bits;
            let mask = (1u32 << bits) - 1;
            let codes: Vec<u32> = (0..96 * 64 / lanes)
                .map(|i| (0..lanes).fold(0, |w, j| w | (((i + j) as u32 & mask) << (j * bits))))
                .collect();
            map.insert(
                "transformer_blocks.0.attn.to_q.weight".into(),
                Tensor::from_vec(codes, (96, 64 / lanes), device).unwrap(),
            );
            map.insert(
                "transformer_blocks.0.attn.to_q.scales".into(),
                Tensor::full(0.002f32, (96, 1), device).unwrap(),
            );
            map.insert(
                "transformer_blocks.0.attn.to_q.biases".into(),
                Tensor::full(-0.01f32, (96, 1), device).unwrap(),
            );
        }
        Weights::from_map(map)
    }

    /// SW-7096 AC1 at every tier: the diffusers/PEFT, kohya `lora_unet_` and ComfyUI (fused
    /// `qkv_proj`) spellings of one `to_q` factor pair install through the production installer
    /// onto a dense, a q8 and a q4 `to_q`, fold to the same `[in, out]` delta, and stacked together
    /// keep their own scales in file order. Nothing is executed: the residuals are read back as
    /// installed, so this holds without a forward.
    #[test]
    #[ignore = "constructs complete synthetic DiTs to install adapters; dispatched only by the manual H3 native suite"]
    fn three_layouts_install_on_every_tier_with_their_own_scales() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let dir = tempfile::tempdir().unwrap();
        let (inner, hidden, rank) = (96usize, 64usize, 2usize);
        let seeded = |shape: &[usize], seed: u32| {
            let n: usize = shape.iter().product();
            let values: Vec<f32> = (0..n as u32)
                .map(|i| ((i.wrapping_mul(2_654_435_761) ^ seed) % 997) as f32 / 997.0 - 0.5)
                .collect();
            Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
        };
        let write = |name: &str, tensors: Vec<(String, Tensor)>, meta: &[(&str, &str)]| {
            let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
                .iter()
                .map(|(k, t)| {
                    let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    (
                        k.clone(),
                        t.dims().to_vec(),
                        v.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                })
                .collect();
            let views: Vec<(String, safetensors::tensor::TensorView)> = bytes
                .iter()
                .map(|(k, shape, raw)| {
                    let view = safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        shape.clone(),
                        raw,
                    )
                    .unwrap();
                    (k.clone(), view)
                })
                .collect();
            let meta: std::collections::HashMap<String, String> = meta
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            let path = dir.path().join(name);
            safetensors::serialize_to_file(views, &Some(meta), &path).unwrap();
            path
        };
        let scalar = |v: f32| Tensor::new(&[v], &Device::Cpu).unwrap();
        let qkv: Vec<(Tensor, Tensor)> = (0..3)
            .map(|i| {
                (
                    seeded(&[rank, hidden], 10 * i),
                    seeded(&[inner, rank], 10 * i + 1),
                )
            })
            .collect();
        let (down, up) = qkv[0].clone();
        let r = rank.to_string();
        let peft = write(
            "peft.safetensors",
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    down.clone(),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    up.clone(),
                ),
            ],
            &[("alpha", &r)],
        );
        let stem = "lora_unet_transformer_blocks_0_attn_to_q";
        let kohya = write(
            "kohya.safetensors",
            vec![
                (format!("{stem}.lora_down.weight"), down),
                (format!("{stem}.lora_up.weight"), up),
                (format!("{stem}.alpha"), scalar(rank as f32)),
            ],
            &[("ss_network_module", "networks.lora")],
        );
        // ComfyUI's fused projection: concatenated downs, a block-diagonal up, alpha x 3.
        let fused_down = Tensor::cat(&[&qkv[0].0, &qkv[1].0, &qkv[2].0], 0).unwrap();
        let zero = Tensor::zeros((inner, rank), DType::F32, &Device::Cpu).unwrap();
        let rows: Vec<Tensor> = (0..3)
            .map(|i| {
                let parts: Vec<&Tensor> = (0..3)
                    .map(|j| if i == j { &qkv[i].1 } else { &zero })
                    .collect();
                Tensor::cat(&parts, 1).unwrap()
            })
            .collect();
        let fused_up = Tensor::cat(&rows.iter().collect::<Vec<_>>(), 0).unwrap();
        let comfy = write(
            "comfyui.safetensors",
            vec![
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight".into(),
                    fused_down,
                ),
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight".into(),
                    fused_up,
                ),
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.alpha".into(),
                    scalar(3.0 * rank as f32),
                ),
            ],
            &[],
        );
        let spec = |path: &std::path::PathBuf, scale: f32| {
            AdapterSpec::new(path.clone(), scale, AdapterKind::Lora)
        };
        let to_q = ["transformer_blocks", "0", "attn", "to_q"];
        let installed = |dit: &mut MiniMaxH3Dit, path: &[&str]| -> Vec<(f64, Vec<f32>)> {
            dit.adaptable_mut(path)
                .unwrap()
                .adapters()
                .iter()
                .map(|r| {
                    let d = __model_proof_output!(r.delta())
                        .unwrap()
                        .flatten_all()
                        .unwrap();
                    (r.scale(), d.to_vec1::<f32>().unwrap())
                })
                .collect()
        };
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        for bits in [None, Some(8), Some(4)] {
            let fresh = || {
                let w = weights_on(bits, &Device::Cpu);
                MiniMaxH3Dit::from_weights(&w, &config(), &Device::Cpu, DType::F32).unwrap()
            };
            let mut folds = Vec::new();
            for path in [&peft, &kohya, &comfy] {
                let mut dit = fresh();
                assert_eq!(
                    dit.adaptable_mut(&to_q).unwrap().is_packed(),
                    bits.is_some()
                );
                crate::adapters::apply_minimax_h3_adapters(&mut dit, &[spec(path, 1.0)])
                    .unwrap_or_else(|e| panic!("{bits:?} {}: {e}", path.display()));
                let mut got = installed(&mut dit, &to_q);
                assert_eq!(got.len(), 1, "{bits:?} {}", path.display());
                folds.push(got.remove(0).1);
            }
            let peak = folds[0].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(peak > 0.0);
            for (name, fold) in [("kohya", &folds[1]), ("comfyui", &folds[2])] {
                assert!(
                    max_diff(fold, &folds[0]) <= 1e-6 * peak,
                    "{bits:?}: {name} folds unlike PEFT"
                );
            }

            let mut dit = fresh();
            let scales = [0.25f32, 0.5, 1.5];
            let specs: Vec<AdapterSpec> = [&peft, &kohya, &comfy]
                .into_iter()
                .zip(scales)
                .map(|(path, scale)| spec(path, scale))
                .collect();
            crate::adapters::apply_minimax_h3_adapters(&mut dit, &specs).unwrap();
            let stacked = installed(&mut dit, &to_q);
            let want: Vec<f64> = scales.iter().map(|&s| f64::from(s)).collect();
            assert_eq!(
                stacked.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
                want,
                "{bits:?}: every file at its own scale, in order"
            );
            for (_, fold) in &stacked {
                assert!(max_diff(fold, &folds[0]) <= 1e-6 * peak, "{bits:?}");
            }
            // Only the fused file reaches to_k, at its own scale.
            let to_k = installed(&mut dit, &["transformer_blocks", "0", "attn", "to_k"]);
            assert_eq!(to_k.iter().map(|(s, _)| *s).collect::<Vec<_>>(), vec![1.5]);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::veda_controls_tests::three_layouts_install_on_every_tier_with_their_own_scales");
    }

    fn layout_on(mode: usize, channels: usize, dev: &Device) -> PackedLayout {
        let geometry = JointGeometry::new(5, 2, 2).unwrap();
        let anchors = match mode {
            1 => vec![KeyframeAnchor::First],
            2 => vec![KeyframeAnchor::Last],
            3 => vec![KeyframeAnchor::First, KeyframeAnchor::Last],
            _ => vec![],
        };
        if mode < 4 {
            return PackedLayout::build(
                geometry,
                [1, 2, 2],
                &[TEXT_TAG; 5],
                channels,
                &anchors,
                dev,
            )
            .unwrap();
        }
        // Image + clip with soundtrack + standalone audio: the normal R2VA packing mechanisms.
        let refs = [
            ReferenceLatentGeometry {
                kind: ReferenceKind::Image,
                num_latent_frames: 1,
                latent_height: 2,
                latent_width: 2,
                num_audio_latents: 0,
            },
            ReferenceLatentGeometry {
                kind: ReferenceKind::Video,
                num_latent_frames: 7,
                latent_height: 2,
                latent_width: 2,
                num_audio_latents: 37,
            },
            ReferenceLatentGeometry {
                kind: ReferenceKind::Audio,
                num_latent_frames: 0,
                latent_height: 0,
                latent_width: 0,
                num_audio_latents: 3,
            },
        ];
        PackedLayout::build_ref2va(geometry, [1, 2, 2], &[TEXT_TAG; 5], channels, &refs, dev)
            .unwrap()
    }
    fn run(
        mode: usize,
        channels: usize,
        bits: Option<usize>,
        evals: usize,
        shift: f32,
        enabled: bool,
    ) -> (
        Vec<u32>,
        Vec<crate::veda::AttentionCall>,
        candle_gen::gen_core::VedaExecutionReport,
    ) {
        run_inner(mode, channels, bits, evals, shift, enabled, false)
    }
    fn run_inner(
        mode: usize,
        channels: usize,
        bits: Option<usize>,
        evals: usize,
        shift: f32,
        enabled: bool,
        streamed: bool,
    ) -> (
        Vec<u32>,
        Vec<crate::veda::AttentionCall>,
        candle_gen::gen_core::VedaExecutionReport,
    ) {
        let device = proof_device();
        let source_device = if streamed {
            Device::Cpu
        } else {
            device.clone()
        };
        let request = crate::residency::tests::request();
        let _guard = streamed.then(|| {
            crate::residency::RequestGuard::enter(
                &request,
                candle_gen::gen_core::LoadShape::DeferredMaterialization,
                &device,
            )
            .unwrap()
        });
        let w = weights_on(bits, &source_device);
        // CPU Candle does not implement BF16 matmul; dense fixture arithmetic is F32.
        // BF16 request/tier admission is tested at the native loader; device numerics stay gated.
        let mut dit =
            MiniMaxH3Dit::from_weights(&w, &config(), &source_device, DType::F32).unwrap();
        // Turbo then style: two additive factors on the actual native adaptable projection.
        let projection = dit
            .adaptable_mut(&["transformer_blocks", "0", "attn", "to_q"])
            .unwrap();
        assert_eq!(projection.is_packed(), bits.is_some());
        for strength in [0.0625, 0.5] {
            projection
                .push_lora(
                    Tensor::full(0.01f32, (64, 2), &source_device).unwrap(),
                    Tensor::full(0.02f32, (2, 96), &source_device).unwrap(),
                    strength,
                )
                .unwrap();
        }
        // Structured LoKr uses a separate frozen preparation cache. Exercise its transfer
        // alongside both LoRAs, on the same dense/packed resident and streamed routes.
        let lokr_left = Tensor::full(0.01f32, (12, 8), &source_device).unwrap();
        let lokr_right = Tensor::full(0.02f32, (8, 8), &source_device).unwrap();
        let lokr = candle_gen::quant::LokrFactors::build(
            0.125,
            (96, 64),
            Some(&lokr_left),
            None,
            None,
            Some(&lokr_right),
            None,
            None,
            None,
        )
        .unwrap()
        .expect("the native projection has a structured LoKr factorization");
        let before_lokr = projection.nbytes();
        let lokr_bytes = lokr.nbytes();
        projection.push_lokr(lokr, false, 0.125);
        assert_eq!(projection.nbytes(), before_lokr + lokr_bytes);
        assert_eq!(projection.adapters().len(), 2);
        if streamed {
            dit.prepare_streamed(&device, 1).unwrap();
        }

        let layout = layout_on(mode, channels, &device);
        let schedule = JointSchedule::with_shifts(evals + 1, shift, 3.0).unwrap();
        let adaln = adaln_schedule(&schedule).unwrap();
        assert_eq!(adaln.num_row_classes(), NUM_ROW_CLASSES);
        let context = w
            .require("in.refiner.context")
            .unwrap()
            .to_device(&device)
            .unwrap();
        let mut model = JointDit::new(
            dit,
            layout.clone(),
            &context,
            adaln.clone(),
            AdaLnResidency::PrecomputeAndEvict,
        )
        .unwrap();
        let controls = VedaRequest {
            enabled,
            generated: VedaBudget::KeyTiles(2),
            reference: VedaBudget::SparsityPercent(0.0),
            full_attention_layers: vec![1],
            full_attention_steps: vec![0, evals - 1],
        };
        controls.validate(2, evals).unwrap();
        let report = crate::veda::ReportSink::default();
        // Keep the original unsupported-device control on CPU. CUDA reaches predictor
        // loading, so use an explicitly absent component rather than a machine-dependent
        // nonexistent path. Both configurations must report the intended dense fallback.
        let unavailable_predictor = if matches!(device, Device::Cuda(_)) {
            None
        } else {
            Some(std::path::Path::new("/managed/predictor.safetensors"))
        };
        model.prepare_veda(&controls, unavailable_predictor, report.clone());
        let video = Tensor::full(0.02f32, (1, layout.video_indices().len(), 96), &device).unwrap();
        let audio = Tensor::full(0.03f32, (1, layout.audio_indices().len(), 32), &device).unwrap();
        let (outv, outa) = denoise_av(
            &mut model,
            &layout,
            &schedule,
            &adaln,
            &video,
            &audio,
            &device,
            &CancelFlag::new(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(outv.dims(), video.dims());
        assert_eq!(outa.dims(), audio.dims());
        for (input, output, rows) in [
            (&video, &outv, layout.num_condition_video_rows()),
            (&audio, &outa, layout.num_condition_audio_rows()),
        ] {
            if rows > 0 {
                assert_eq!(
                    input
                        .narrow(1, 0, rows)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    output
                        .narrow(1, 0, rows)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                );
            }
        }
        let bits = Tensor::cat(
            &[outv.flatten_all().unwrap(), outa.flatten_all().unwrap()],
            0,
        )
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
        let calls = model
            .veda
            .as_ref()
            .map(|v| v.calls.borrow().clone())
            .unwrap_or_default();
        let observed = report.borrow().clone();
        if enabled {
            assert_eq!(calls.len(), evals * 2);
            for (index, call) in calls.iter().enumerate() {
                assert_eq!((call.layer, call.step), (index % 2, index / 2));
                assert_eq!(call.request, controls);
                assert_eq!(
                    call.full_attention,
                    call.layer == 1 || call.step == 0 || call.step == evals - 1
                );
                assert_eq!(call.shape, [1, 4, layout.seq_len(), 24]);
            }
            assert_eq!(observed.sparse_calls, 0);
            assert_eq!(observed.dense_calls, (evals * 2) as u64);
            assert_eq!(observed.selected_token_pairs, observed.dense_token_pairs);
            let reason = observed.fallback_reason.as_deref().unwrap();
            if matches!(device, Device::Cuda(_)) {
                assert_eq!(reason, "Veda predictor component is missing; repair/install the managed component; dense attention executed");
            } else {
                assert!(reason.contains("unavailable"), "{reason}");
            }
            assert_eq!(observed.predictor_load_attempts, 0);
        } else {
            assert!(model.veda.is_none());
            assert_eq!(observed, Default::default());
        }
        (bits, calls, observed)
    }
    /// sc-26691: an attached cancel flag is observed **inside** the forward, before the first
    /// block — not only at the denoise loop's step boundary. Called through `JointVelocity`
    /// directly, so the loop's own check cannot be what answers. No block executes.
    ///
    /// A control of the gated [`native_controls_capture_every_mode_packed_tier_and_adapter_stack`]
    /// rather than its own `#[test]`: it constructs a complete synthetic `JointDit`, which the H3
    /// ordinary-execution policy keeps out of ordinary CI.
    fn assert_attached_cancel_stops_the_forward_before_the_first_block() {
        let device = proof_device();
        let w = weights_on(None, &device);
        let dit = MiniMaxH3Dit::from_weights(&w, &config(), &device, DType::F32).unwrap();
        let layout = layout_on(0, 1, &device);
        let schedule = JointSchedule::with_shifts(3, 12.0, 3.0).unwrap();
        let adaln = adaln_schedule(&schedule).unwrap();
        let context = w.require("in.refiner.context").unwrap();
        let mut model = JointDit::new(
            dit,
            layout.clone(),
            &context,
            adaln.clone(),
            AdaLnResidency::PrecomputeAndEvict,
        )
        .unwrap();
        let cancel = CancelFlag::new();
        model.set_cancel(&cancel);
        cancel.cancel();
        let video = Tensor::full(0.02f32, (1, layout.video_indices().len(), 96), &device).unwrap();
        let audio = Tensor::full(0.03f32, (1, layout.audio_indices().len(), 32), &device).unwrap();
        let indices = adaln
            .adaln_indices(0, layout.row_classes(), layout.token_tags(), &device)
            .unwrap();
        let err = model
            .forward(&JointStep {
                index: 0,
                layout: &layout,
                video_rows: &video,
                audio_rows: &audio,
                adaln_indices: &indices,
                row_timesteps: PackedLayout::row_timesteps(
                    schedule.video().timesteps()[0],
                    schedule.audio().timesteps()[0],
                ),
            })
            .unwrap_err();
        assert!(matches!(err, CandleError::Canceled), "{err:?}");
    }

    #[test]
    fn only_long_sequences_synchronize_before_the_per_layer_cancel_check() {
        assert!(!layer_cancel_needs_sync(0));
        assert!(!layer_cancel_needs_sync(LAYER_CANCEL_SYNC_ROWS - 1));
        assert!(layer_cancel_needs_sync(LAYER_CANCEL_SYNC_ROWS));
        // The diagnosed sc-26691 reference render.
        assert!(layer_cancel_needs_sync(141_000));
    }

    /// Reuses the existing ignored learned case and its actual device witness. Complete
    /// 128-channel head vectors, B>1, strided rows and a ragged tail compare against the
    /// unchanged RMS/rotary formula; observed counts prove multiple chunks really ran.
    fn assert_bounded_qk_preconditioning_matches_resident() {
        let device = proof_device();
        let (batch, sequence, heads, dim) = (2, 9, 3, 128);
        let rope = MmRope::new(16, 10_000.0).unwrap();
        let positions: Vec<_> = (0..sequence).map(|s| [s as f64 * 0.5, 2.0, -1.0]).collect();
        let tables = rope.tables_from_rows(&positions, &device).unwrap();
        let values: Vec<f32> = (0..batch * (sequence + 2) * heads * dim)
            .map(|i| (i as f32 * 0.17).sin() * 1.3)
            .collect();
        let weights: Vec<f32> = (0..dim).map(|i| 0.5 + i as f32 / dim as f32).collect();
        let budget = candle_gen::attention::AttentionBudget::from_score_elements(1536, false);
        let mut observations = Vec::new();
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let input =
                Tensor::from_vec(values.clone(), (batch, sequence + 2, heads, dim), &device)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .narrow(1, 1, sequence)
                    .unwrap();
            assert!(
                !input.is_contiguous(),
                "fixture must retain batch-strided rows"
            );
            let weight = Tensor::from_vec(weights.clone(), dim, &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let expected = rope
                .apply(
                    &crate::nn::rms_weighted(&input, &weight, 1e-6).unwrap(),
                    &tables,
                )
                .unwrap();
            let (actual, report) = crate::dit::layers::precondition_projected_qk(
                input.clone(),
                &weight,
                1e-6,
                Some((&rope, &tables)),
                budget,
                None,
            )
            .unwrap();
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(actual.dims(), input.dims());
            assert_eq!((report.norm_chunks, report.rotary_chunks), (5, 5));
            assert_eq!(report.maximum_chunk_elements, 1536);
            assert_eq!(
                actual
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                expected
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                "per-head RMS then partial rotary must preserve every row/channel for {dtype:?}"
            );
            // Slicing must not silently truncate an oversized table accepted by neither
            // the resident nor bounded geometry. Validate the entire tables before RMS.
            let oversized_tables = rope
                .tables_from_rows(&vec![[0.0; 3]; sequence + 1], &device)
                .unwrap();
            assert!(rope.apply(&input, &oversized_tables).is_err());
            assert!(crate::dit::layers::precondition_projected_qk(
                input.clone(),
                &weight,
                1e-6,
                Some((&rope, &oversized_tables)),
                budget,
                None,
            )
            .is_err());
            let cancel = CancelFlag::new();
            cancel.cancel();
            assert!(matches!(
                crate::dit::layers::precondition_projected_qk(
                    input,
                    &weight,
                    1e-6,
                    Some((&rope, &tables)),
                    budget,
                    Some(&cancel),
                ),
                Err(CandleError::Canceled)
            ));
            observations.push((
                dtype,
                report.norm_chunks,
                report.rotary_chunks,
                report.maximum_chunk_elements,
            ));
        }
        println!("H3_BOUNDED_QK_PROOF actual(dtype,norm_chunks,rotary_chunks,max_elements)={observations:?}; B2 strided9rows head128 chunk2 tail1 exact values; oversized tables and cancellation refused");
    }

    #[test]
    #[ignore = "complete synthetic DiT/JointDit forward; dispatched only by the manual H3 native suite"]
    fn native_controls_capture_every_mode_packed_tier_and_adapter_stack() {
        let forced_materialized = std::env::var("SCENEWORKS_H3_ATTENTION_ROUTE")
            .ok()
            .as_deref()
            == Some("materialized");
        crate::nn::reset_attention_execution_report();
        for mode in 0..5 {
            for tier in [None, Some(4), Some(8)] {
                for channels in [1, 2] {
                    let off = run(mode, channels, tier, 4, 12.0, false);
                    let on = run(mode, channels, tier, 4, 12.0, true);
                    assert_eq!(on.0, off.0, "unavailable sparse must preserve dense output: mode={mode} tier={tier:?} channels={channels}");
                }
            }
        }
        // Both task partitions and every conditioning/audio mode reach actual window
        // execution, each with dense/q4/q8 bases and stacked LoRA/LoKr residuals.
        for mode in 0..5 {
            for tier in [None, Some(4), Some(8)] {
                for veda in [false, true] {
                    let resident = run_inner(mode, 2, tier, 4, 12.0, veda, false);
                    let streamed = run_inner(mode, 2, tier, 4, 12.0, veda, true);
                    let scale = resident
                        .0
                        .iter()
                        .map(|v| f32::from_bits(*v).abs())
                        .fold(1e-12f32, f32::max);
                    let error = resident
                        .0
                        .iter()
                        .zip(&streamed.0)
                        .map(|(a, b)| (f32::from_bits(*a) - f32::from_bits(*b)).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        error / scale <= 1e-5,
                        "streamed/resident {tier:?} Veda={veda}: {error}/{scale}"
                    );
                    assert_eq!(resident.1, streamed.1);
                    assert_eq!(resident.2, streamed.2);
                }
            }
        }
        assert_attached_cancel_stops_the_forward_before_the_first_block();
        assert_bounded_qk_preconditioning_matches_resident();

        if forced_materialized {
            let report = crate::nn::attention_execution_report();
            assert!(
                report.materialized_calls > 0,
                "materializing route must execute"
            );
            assert_eq!(
                report.flash_calls, 0,
                "forced materializing route cannot dispatch fused attention"
            );
            assert!(
                report.maximum_materialized_score_elements
                    <= candle_gen::gen_core::veda::workspace::CUDA_DENSE_SCORE_ELEMENTS
            );
            println!("H3_MATERIALIZED_ATTENTION_PROOF {report:?}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::veda_controls_tests::native_controls_capture_every_mode_packed_tier_and_adapter_stack");
    }
    #[test]
    #[ignore = "complete synthetic DiT/block-stack execution; dispatched only by the manual H3 native suite"]
    fn native_base_and_all_published_turbo_steps_reach_attention() {
        for (name, steps, shift, mode) in [
            ("base", 50, 12.0, 0),
            ("4step_768p", 4, 6.0, 1),
            ("8step", 8, 12.0, 2),
            ("4step_v01", 4, 12.0, 3),
            ("ref2v_4step", 4, 12.0, 4),
        ] {
            let (_, calls, _) = run(mode, 2, None, steps, shift, true);
            assert_eq!(calls.last().unwrap().step, steps - 1, "{name}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::veda_controls_tests::native_base_and_all_published_turbo_steps_reach_attention");
    }
}

#[cfg(test)]
#[path = "nag_tests.rs"]
mod nag_tests;

#[cfg(test)]
#[path = "video_nag_tests.rs"]
mod video_nag_tests;

#[cfg(test)]
#[path = "pag_tests.rs"]
mod pag_tests;

#[cfg(test)]
#[path = "warm_tests.rs"]
mod warm_tests;
