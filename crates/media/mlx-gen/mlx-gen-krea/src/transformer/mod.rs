//! The Krea 2 dense single-stream DiT (`Krea2Transformer2DModel` / reference `mmdit.py`
//! `SingleStreamDiT`) forward.
//!
//! ```text
//!   img_in:        img tokens = Linear(patchify(latent, p=2))          [b, img_len, 6144]
//!   time_embed:    t   = Linear(GELU(Linear(sinusoid(timestep))))      [b, 1, 6144]
//!   time_mod_proj: tvec = Linear(GELU(t))                              [b, 1, 6·6144]   (shared modulation)
//!   text_fusion:   ctx = aggregate(stacked 12 Qwen3-VL layers)         [b, cap, 2560]
//!   txt_in:        ctx = Linear(GELU(Linear(RMSNorm(ctx))))            [b, cap, 6144]
//!   combined = [ctx ; img]                                            [b, cap+img_len, 6144]
//!   28× transformer_blocks (gated single-stream, DoubleSharedModulation, 3-axis RoPE)
//!   final_layer:   (1+scale)·RMSNorm(x) + shift → Linear(6144→64)      [b, cap+img_len, 64]
//!   slice image tokens → unpatchify                                   → velocity [b, 16, H, W]
//! ```
//!
//! Per-sample `B = 1`: the text stream is trimmed to its valid length (the encoder's padding mask) and
//! the whole sequence runs **unmasked** — numerically exact for the image-velocity output (the
//! reference's pad-to-256 + key/query mask only zeroes tokens that are then discarded).

pub mod block;
pub mod rope;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::ops::{concatenate_axis, split, sum};
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};

use mlx_gen::nn::gelu_tanh;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use crate::config::Krea2Config;
use crate::quant::lin;
use block::{RmsScale, SingleStreamBlock, TextFusionTransformer};
use mlx_gen::adapters::loader::PhaseAdapterSource;
use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear, Adapter};
use mlx_gen::attention::AttentionPlan;
use mlx_gen::block_stack::{
    BlockCheckpointPolicy, BlockGroupKind, BlockGroupLayout, BlockHookContext,
    BlockPerturbationAction, BlockPerturbationPolicy, BlockStackConfig, BlockStackDiagnostics,
    BlockStackHooks, BlockStackLayout, BranchKind, BranchSet, MlxBlockStack, MlxPreBlockHook,
    NoopBlockHooks,
};
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use mlx_gen::gen_core::phase::{PhaseAdapterScale, PhaseArguments};
use mlx_gen::gen_core::AttnPerturbationSerde;
use mlx_gen::train::lora::LoraParams;
use rope::RopeTables;

/// Row roles of a guided pass over `[positive text, reference images, generated image, negative text]`.
fn nag_layout(
    positive: usize,
    references: usize,
    target: usize,
    negative: usize,
) -> Result<NagLayout> {
    Ok(NagLayout::joint([
        NagSpan::positive(positive),
        NagSpan::shared(references),
        NagSpan::target(target),
        NagSpan::negative(negative),
    ])?)
}

/// Extract the Krea `perturb_after_prefix` token offset from a resolved [`BlockPerturbationAction`].
///
/// Honors [`AttnPerturbationSerde::PagPrefix`] (returning `Some(prefix_len)`) and
/// [`AttnPerturbationSerde::StgBypass`] (returning `Some(0)`, identity bypass for all tokens),
/// while leaving unperturbed or non-attention actions as `None`.
fn krea_perturb_after_prefix(action: BlockPerturbationAction) -> Result<Option<i32>> {
    // Block actions carry only the serializable perturbations (`PagPrefix`, `StgBypass`).
    match action {
        BlockPerturbationAction::Attention(AttnPerturbationSerde::PagPrefix { prefix_len }) => {
            i32::try_from(prefix_len).map(Some).map_err(|_| {
                mlx_gen::Error::Msg(format!(
                    "krea: PAG prefix_len {prefix_len} exceeds i32::MAX"
                ))
            })
        }
        BlockPerturbationAction::Attention(AttnPerturbationSerde::StgBypass) => Ok(Some(0)),
        _ => Ok(None),
    }
}

/// The Krea 2 single-stream DiT.
///
/// `Clone` shares the weight storage. Multi-phase requests build a phase-local residual bank
/// over the same base, and training can clone a block for checkpoint recomputation.
#[derive(Clone)]
pub struct Krea2Transformer {
    cfg: Krea2Config,
    dtype: Dtype,
    native_training_modulation: bool,
    img_in: AdaptableLinear,
    time_embed_l1: AdaptableLinear,
    time_embed_l2: AdaptableLinear,
    time_mod_proj: AdaptableLinear,
    txt_in_norm: RmsScale,
    txt_in_l1: AdaptableLinear,
    txt_in_l2: AdaptableLinear,
    text_fusion: TextFusionTransformer,
    blocks: Vec<SingleStreamBlock>,
    /// Re-openable description of `transformer_blocks`, present only for deferred snapshot loads.
    block_stream: Option<crate::residency::KreaBlockStream>,
    /// Whether the snapshot loaded pre-quantized Q4/Q8 weights (`SW-7436`); retained across
    /// [`Self::release_resident_blocks`] so `is_quantized()` stays truthful during 1-block streaming.
    prequantized: bool,
    /// Runtime Q4/Q8 bit-width applied in-memory to a dense snapshot (`SW-7436`), replayed by
    /// [`Self::load_train_block`] on streamed dense blocks before `cast_weights`.
    pub(crate) runtime_quant_bits: Option<i32>,
    final_norm: RmsScale,
    final_linear: AdaptableLinear,
    final_sstable: Array, // [1, 2, hidden]
}

fn resident_block_slots(cfg: &Krea2Config, resident_blocks: bool) -> usize {
    if resident_blocks {
        cfg.num_layers
    } else {
        0
    }
}

fn clone_for_multiphase_with<T: Clone>(
    source: &T,
    clear: impl FnOnce(&mut T),
    apply: impl FnOnce(&mut T) -> Result<()>,
) -> Result<T> {
    let mut phase = source.clone();
    clear(&mut phase);
    apply(&mut phase)?;
    Ok(phase)
}

impl Krea2Transformer {
    /// Build from a loaded `transformer/` weight set (already validated by [`crate::convert`]).
    pub fn from_weights(w: &Weights, cfg: &Krea2Config) -> Result<Self> {
        Self::from_weights_with_block_residency(w, cfg, true)
    }

    /// Build only the tensors that remain resident around a deferred transformer-block stream.
    ///
    /// The 28 uniform `transformer_blocks` are deliberately not assembled here. Their source arrays
    /// therefore never enter the resident object (and are not part of the constructor's pin-bound
    /// `materialize_accessed` set); each denoise window reopens and consumes only its exact blocks.
    pub(crate) fn from_weights_deferred(w: &Weights, cfg: &Krea2Config) -> Result<Self> {
        Self::from_weights_with_block_residency(w, cfg, false)
    }

    fn from_weights_with_block_residency(
        w: &Weights,
        cfg: &Krea2Config,
        resident_blocks: bool,
    ) -> Result<Self> {
        let (heads, kv, hd, eps) = (
            cfg.num_attention_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.attention_head_dim as i32,
            cfg.norm_eps,
        );
        let (theads, tkv) = (
            cfg.text_num_attention_heads as i32,
            cfg.text_num_kv_heads as i32,
        );
        let hidden = cfg.hidden_size as i32;

        // The dense `img_in.bias` is always present and in the compute dtype (bf16 real / f32 fixture);
        // the quantized snapshot only packs the attn/FFN Linears, so this never reads u32 codes.
        let dtype = w.require("img_in.bias")?.dtype();

        let final_sstable = w
            .require("final_layer.scale_shift_table")?
            .reshape(&[1, 2, hidden])?;

        let img_in = lin(w, "img_in", true)?;
        let blocks: Vec<SingleStreamBlock> = (0..resident_block_slots(cfg, resident_blocks))
            .map(|i| {
                SingleStreamBlock::from_weights(
                    w,
                    &format!("transformer_blocks.{i}"),
                    heads,
                    kv,
                    hd,
                    hidden,
                    eps,
                )
            })
            .collect::<Result<_>>()?;
        let prequantized =
            img_in.is_quantized() || blocks.first().is_some_and(SingleStreamBlock::is_quantized);

        Ok(Self {
            cfg: cfg.clone(),
            dtype,
            native_training_modulation: false,
            img_in,
            time_embed_l1: lin(w, "time_embed.linear_1", true)?,
            time_embed_l2: lin(w, "time_embed.linear_2", true)?,
            time_mod_proj: lin(w, "time_mod_proj", true)?,
            txt_in_norm: RmsScale::from_weights(w, "txt_in.norm.weight", eps)?,
            txt_in_l1: lin(w, "txt_in.linear_1", true)?,
            txt_in_l2: lin(w, "txt_in.linear_2", true)?,
            text_fusion: TextFusionTransformer::from_weights(
                w,
                cfg.num_layerwise_text_blocks,
                cfg.num_refiner_text_blocks,
                theads,
                tkv,
                hd,
                eps,
            )?,
            blocks,
            block_stream: None,
            prequantized,
            runtime_quant_bits: None,
            final_norm: RmsScale::from_weights(w, "final_layer.norm.weight", eps)?,
            final_linear: lin(w, "final_layer.linear", true)?,
            final_sstable,
        })
    }

    /// Arm bounded transformer residency for a re-openable transformer snapshot.
    pub(crate) fn with_block_stream(mut self, source: mlx_gen::WeightsSource) -> Self {
        self.block_stream = Some(crate::residency::KreaBlockStream::new(
            source,
            self.cfg.clone(),
        ));
        self
    }

    /// Arm bounded residency from a native/ComfyUI single-file DiT. The pinned source is reopened
    /// and native-key-normalized for every block window; the extension-bearing loader path is kept
    /// verbatim rather than canonicalized to an extensionless cache blob.
    pub(crate) fn with_native_block_stream(mut self, source: mlx_gen::PinnedWeightsFile) -> Self {
        self.block_stream = Some(crate::residency::KreaBlockStream::new_native(
            source,
            self.cfg.clone(),
        ));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_block_stream(
        mut self,
        materializations: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        self.block_stream = Some(crate::residency::KreaBlockStream::for_test(
            self.cfg.clone(),
            self.blocks.clone(),
            materializations,
        ));
        self
    }

    pub(crate) fn block_window<'a>(
        &self,
        window_size: Option<usize>,
        cancel: &'a mlx_gen::CancelFlag,
    ) -> Result<Option<crate::residency::BlockWindow<'a>>> {
        let size = match window_size {
            Some(size) => size,
            // A genuinely deferred transformer has no resident block fallback. Even when an older
            // caller omitted the request-level rung-4 flag, keep execution correct and physically
            // bounded by using the family-calibrated window rather than traversing an empty stack.
            None if self.blocks.is_empty() && self.block_stream.is_some() => {
                crate::block_memory_strategy::TRANSFORMER_WINDOW_SIZE as usize
            }
            // An armed load whose resident blocks were built but never read at load (sc-24245)
            // must not forward them lazily: route through the stream with one all-covering window.
            None if self.block_stream.is_some() => self.cfg.num_layers,
            None => return Ok(None),
        };
        if self.block_stream.is_none() {
            return Err(mlx_gen::Error::Unsupported(
                "krea: bounded transformer residency needs a deferred, re-openable snapshot load"
                    .to_owned(),
            ));
        }
        Ok(Some(crate::residency::BlockWindow {
            plan: mlx_gen::block_residency::BlockPlan::new(self.cfg.num_layers, size)?,
            cancel,
        }))
    }

    /// Re-snapshot the forward-time adapter stacks after a load or a job-local multi-phase reapply.
    pub(crate) fn capture_block_adapters(&mut self) {
        if !self.blocks.is_empty() {
            if let Some(stream) = self.block_stream.as_mut() {
                stream.capture_adapters(&mut self.blocks);
            }
        }
    }

    /// Apply load-time adapters while preserving a genuinely deferred block stack.
    ///
    /// A resident transformer routes directly through its real blocks. A deferred transformer opens
    /// a lazy, non-evaluated adapter proxy surface, runs the same strict loader, snapshots only the
    /// resulting residual stacks into [`KreaBlockStream`], and immediately drops every proxy base.
    pub(crate) fn apply_adapters_strict(
        &mut self,
        specs: &[mlx_gen::AdapterSpec],
        with_diff_patch: bool,
    ) -> Result<()> {
        let deferred = self.blocks.is_empty() && self.block_stream.is_some();
        if deferred {
            self.blocks = self
                .block_stream
                .as_ref()
                .expect("checked above")
                .adapter_proxy_blocks()?;
        }

        let surface = crate::model::route_turbo().structure.adapters;
        let plan = if specs.is_empty() {
            None
        } else {
            Some(mlx_gen::adapters::loader::enforce_adapter_install_policy(
                &surface, "krea_2", specs, false,
            )?)
        };

        let result = if plan
            .as_ref()
            .is_some_and(|p| p.ordered_fold.requires_strict_order)
        {
            mlx_gen::adapters::loader::apply_adapters_with_policy(
                self, &surface, "krea_2", specs, false,
            )
            .map(|_| ())
        } else if with_diff_patch {
            mlx_gen::adapters::loader::apply_adapters_strict_with_diff_patch(self, specs, "krea_2")
                .map(|_| ())
        } else {
            mlx_gen::adapters::loader::apply_adapters_strict(self, specs, "krea_2").map(|_| ())
        }
        .and_then(|()| self.materialize_adapter_payloads());

        if result.is_ok() {
            self.capture_block_adapters();
        }
        if deferred {
            // Proxy blocks contain only lazy base handles plus adapter stacks. The stream now owns
            // the latter; retaining the former would recreate whole-stack residency by accident.
            self.blocks.clear();
        }
        result
    }

    /// Build an immutable bank for the selected phase arguments over the same frozen base.
    /// The production caller releases this derived bank at phase exit and keeps only raw sources.
    pub(crate) fn clone_for_phase_adapters<'a>(
        &self,
        specs: &[mlx_gen::AdapterSpec],
        sources: &BTreeMap<PathBuf, PhaseAdapterSource>,
        phases: impl IntoIterator<Item = &'a PhaseArguments>,
    ) -> Result<Self> {
        let phases: Vec<_> = phases.into_iter().collect();
        let mut variants = vec![Vec::new(); specs.len()];
        let mut seen = HashSet::new();
        for key in phases.iter().flat_map(|phase| phase.adapters()) {
            let slot = variants.get_mut(key.slot()).ok_or_else(|| {
                mlx_gen::Error::Unsupported(format!(
                    "krea: phase adapter slot {} is outside the installed stack",
                    key.slot()
                ))
            })?;
            if seen.insert(*key) {
                slot.push(*key);
            }
        }
        clone_for_multiphase_with(self, Krea2Transformer::clear_adapters, |dit| {
            if seen.is_empty() {
                return Ok(());
            }
            let deferred = dit.blocks.is_empty() && dit.block_stream.is_some();
            if deferred {
                dit.blocks = dit
                    .block_stream
                    .as_ref()
                    .expect("checked above")
                    .adapter_proxy_blocks()?;
            }
            let paths = dit.residual_projection_paths();
            let mut applied_by_key = HashMap::new();
            for (spec, variants) in specs
                .iter()
                .zip(&variants)
                .filter(|(_, variants)| !variants.is_empty())
            {
                let source = sources.get(&spec.path).ok_or_else(|| {
                    mlx_gen::Error::Unsupported(format!(
                        "krea: missing pinned phase adapter source {}",
                        spec.path.display()
                    ))
                })?;
                let applied =
                    source.install_variants(dit, spec, variants, "krea_2", |dit, key| {
                        for path in &paths {
                            let parts: Vec<_> = path.split('.').collect();
                            if let Some(linear) = dit.adaptable_mut(&parts) {
                                linear.bind_phase_adapters(key);
                            }
                        }
                    })?;
                applied_by_key.extend(variants.iter().copied().zip(applied));
            }
            for phase in phases {
                if !phase.adapters().is_empty()
                    && !phase.adapters().iter().any(|key| applied_by_key[key] > 0)
                {
                    return Err(mlx_gen::Error::Msg(
                        "krea_2 adapters: no target modules matched across the phase adapter selection".into(),
                    ));
                }
            }
            dit.materialize_adapter_payloads()?;
            dit.capture_block_adapters();
            if deferred {
                dit.blocks.clear();
            }
            Ok(())
        })
    }

    fn materialize_adapter_payloads(&mut self) -> Result<()> {
        for linear in [
            &self.img_in,
            &self.time_embed_l1,
            &self.time_embed_l2,
            &self.time_mod_proj,
            &self.txt_in_l1,
            &self.txt_in_l2,
            &self.final_linear,
        ] {
            linear.materialize_adapters()?;
        }
        self.text_fusion.materialize_adapters()?;
        for block in &mut self.blocks {
            block.materialize_adapters()?;
        }

        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn resident_block_count(&self) -> usize {
        self.blocks.len()
    }

    fn disarm_block_stream(&mut self) {
        self.block_stream = None;
    }

    /// Velocity prediction.
    ///
    /// - `latent`: `[b, 16, H, W]` (H, W multiples of `patch_size`),
    /// - `timestep`: `[b]` f32 (raw flow time in `[0, 1]`),
    /// - `context`: `[b, n_tokens, num_text_layers, text_hidden]` — the stacked Qwen3-VL select-layer
    ///   hidden states (sc-7569),
    /// - `mask`: `Some([b, n_tokens])` to trim the text stream to its valid length (B = 1), or `None`
    ///   (all tokens valid).
    ///
    /// Returns the velocity `[b, 16, H, W]`.
    pub fn forward(
        &self,
        latent: &Array,
        timestep: &Array,
        context: &Array,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let prep = self.prepare(context, mask, latent)?;
        self.forward_prepared(latent, timestep, &prep)
    }

    /// Hook-accepting forward pass through [`MlxBlockStack`] (`SW-7007` / `COMP-3`),
    /// returning `(velocity, diagnostics)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_hooks<H>(
        &self,
        latent: &Array,
        timestep: &Array,
        context: &Array,
        mask: Option<&Array>,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
    ) -> Result<(Array, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Array>,
    {
        let prep = self.prepare(context, mask, latent)?;
        let j = self.joint_inputs(latent, timestep, &prep)?;
        let (combined, diag) = self.run_blocks_with_hooks(
            j.combined.clone(),
            &j.tvec,
            &j.rcos,
            &j.rsin,
            None,
            AttentionPlan::UNBOUNDED,
            prep.adapters.as_deref(),
            None,
            stack_config,
            hooks,
        )?;
        let out = self.finalize(&combined, &j.t, &j)?;
        Ok((out, diag))
    }

    /// Build the **step-invariant** conditioning ([`JointPrep`]): the fused + projected text stream
    /// and the joint RoPE tables. Neither depends on the noise latent's *values* or the timestep —
    /// only on `context`/`mask` and the latent *shape* — so a denoise loop builds this ONCE and reuses
    /// it across every step (F-079, the qwen F-115 precedent), instead of re-running the 12-layer text
    /// fusion + text-in projection + `RopeTables::build_t2i` (~1M host trig ops) on every forward.
    pub fn prepare(
        &self,
        context: &Array,
        mask: Option<&Array>,
        latent: &Array,
    ) -> Result<JointPrep> {
        self.prepare_with_phase(context, mask, latent, None)
    }

    pub(crate) fn prepare_with_phase(
        &self,
        context: &Array,
        mask: Option<&Array>,
        latent: &Array,
        adapters: Option<Arc<[PhaseAdapterScale]>>,
    ) -> Result<JointPrep> {
        let cfg = &self.cfg;
        let p = cfg.patch_size as i32;
        let sh = latent.shape();
        let (h, w) = (sh[2], sh[3]);
        let (ht, wt) = (h / p, w / p);
        let latent_ch = cfg.in_channels as i32 / (p * p);

        // Trim + fuse + project the text stream (step-invariant), shared with the edit path.
        let (ctx, cap_len) = self.text_stream(context, mask, adapters.as_deref())?;

        // Joint RoPE tables (also step-invariant: depend only on cap_len + image grid).
        let rope = RopeTables::build_t2i(
            cap_len as usize,
            ht as usize,
            wt as usize,
            cfg.axes_dims_rope,
            cfg.rope_theta as f64,
        );
        let (rcos, rsin) = rope.joint();
        Ok(JointPrep {
            adapters,
            ctx,
            rcos,
            rsin,
            cap_len,
            ht,
            wt,
            latent_ch,
            p,
        })
    }

    /// Trim the (B = 1) text stream to its valid `cap_len` (the encoder's padding mask), then run the
    /// 12-layer text fusion + the text-input projection → `([b, cap, hidden], cap_len)`. Step-invariant
    /// (depends only on `context`/`mask`), so both [`prepare`](Self::prepare) and
    /// [`prepare_edit`](Self::prepare_edit) hoist it out of the denoise loop. Factored out so the two
    /// paths share one text-stream implementation.
    fn text_stream(
        &self,
        context: &Array,
        mask: Option<&Array>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<(Array, i32)> {
        let dt = self.dtype;
        let n_tok = context.shape()[1];
        let cap_len = match mask {
            Some(m) => sum(&m.as_dtype(Dtype::Float32)?, false)?.item::<f32>() as i32,
            None => n_tok,
        };
        // Contiguous head slice `[0, cap_len)` via a split boundary, not an arange-gather (F-114).
        let context = split_axis1(context, cap_len)?.swap_remove(0).as_dtype(dt)?;
        let ctx = self.text_fusion.forward_with_phase(&context, adapters)?; // [b, cap, text_hidden]
        let ctx = self.txt_in_norm.forward(&ctx)?;
        let ctx = self.txt_in_l2.forward_with_phase(
            &gelu_tanh(&self.txt_in_l1.forward_with_phase(&ctx, adapters)?)?,
            adapters,
        )?; // [b, cap, hidden]
        Ok((ctx, cap_len))
    }

    /// Build the **step-invariant** conditioning for a Kontext-style **edit** forward ([`EditPrep`]): the
    /// fused text stream, the CLEAN in-context reference tokens embedded through the (adapter-carrying)
    /// `img_in`, and the joint 3-axis RoPE laid out `[text ; refs… ; target]` with each reference at its
    /// own frame (see [`rope::RopeTables::build_edit`]). `noise_latent` supplies only the target grid
    /// geometry (its *values* are not read). Each entry of `ref_latents` is a `[b, 16, H, W]` VAE latent
    /// at the SAME resolution as `noise_latent` (the references share the target grid), in the fixed
    /// source order (scene, then subject). Like [`prepare`](Self::prepare), this runs ONCE per denoise —
    /// the reference tokens are clean (timestep-independent), so they are hoisted here, not re-embedded
    /// per step.
    pub fn prepare_edit(
        &self,
        context: &Array,
        mask: Option<&Array>,
        noise_latent: &Array,
        ref_latents: &[Array],
    ) -> Result<EditPrep> {
        let (ctx, cap_len) = self.text_stream(context, mask, None)?;
        let sh = noise_latent.shape();
        self.edit_prep(ctx, cap_len, (sh[2], sh[3]), ref_latents)
    }

    /// Rebuild `whole`'s conditioning for another target size and references, keeping its fused text:
    /// an edit that finishes on a region keeps the prompt encoded from the full pictures. A reference
    /// smaller than the `(height, width)` latent target is centred on it.
    pub(crate) fn prepare_edit_region(
        &self,
        whole: &EditPrep,
        latent_size: (i32, i32),
        ref_latents: &[Array],
    ) -> Result<EditPrep> {
        self.edit_prep(whole.ctx.clone(), whole.cap_len, latent_size, ref_latents)
    }

    fn edit_prep(
        &self,
        ctx: Array,
        cap_len: i32,
        (h, w): (i32, i32),
        ref_latents: &[Array],
    ) -> Result<EditPrep> {
        let cfg = &self.cfg;
        let p = cfg.patch_size as i32;
        let dt = self.dtype;
        let (ht, wt) = (h / p, w / p);
        let latent_ch = cfg.in_channels as i32 / (p * p);

        // Embed each clean reference latent through the SAME `img_in` as the noise (adapters included);
        // the reference tokens are step-invariant, so this hoist mirrors the text-stream one.
        let ref_tokens = if ref_latents.is_empty() {
            None
        } else {
            let embedded: Vec<Array> = ref_latents
                .iter()
                .map(|r| self.img_in.forward(&patchify(&r.as_dtype(dt)?, p)?))
                .collect::<Result<_>>()?;
            let refs: Vec<&Array> = embedded.iter().collect();
            Some(concatenate_axis(&refs, 1)?) // [b, ref_len, hidden]
        };
        let ref_grids: Vec<(usize, usize)> = ref_latents
            .iter()
            .map(|r| ((r.shape()[2] / p) as usize, (r.shape()[3] / p) as usize))
            .collect();

        // Joint RoPE with the reference frames inserted between text and target (Kontext layout).
        let (rcos, rsin) = self.edit_rope(cap_len, ht, wt, &ref_grids);
        Ok(EditPrep {
            ctx,
            ref_tokens,
            rcos,
            rsin,
            cap_len,
            ht,
            wt,
            latent_ch,
            p,
            ref_len: ref_grids.iter().map(|(h, w)| (h * w) as i32).sum(),
            ref_grids,
        })
    }

    fn edit_rope(
        &self,
        cap_len: i32,
        ht: i32,
        wt: i32,
        ref_grids: &[(usize, usize)],
    ) -> (Array, Array) {
        RopeTables::build_edit(
            cap_len as usize,
            ht as usize,
            wt as usize,
            ref_grids,
            self.cfg.axes_dims_rope,
            self.cfg.rope_theta as f64,
        )
        .joint()
    }

    /// Both instructions use the same reference embeddings. Text lengths can differ.
    pub(crate) fn prepare_edit_negative(
        &self,
        context: &Array,
        pos: &EditPrep,
    ) -> Result<EditPrep> {
        let (ctx, cap_len) = self.text_stream(context, None, None)?;
        Ok(self.with_edit_text(ctx, cap_len, pos))
    }

    /// [`prepare_edit_region`](Self::prepare_edit_region) for the negative instruction: `whole`'s
    /// text with the region's references.
    pub(crate) fn prepare_edit_region_negative(
        &self,
        whole: &EditPrep,
        region: &EditPrep,
    ) -> EditPrep {
        self.with_edit_text(whole.ctx.clone(), whole.cap_len, region)
    }

    fn with_edit_text(&self, ctx: Array, cap_len: i32, pos: &EditPrep) -> EditPrep {
        let (rcos, rsin) = self.edit_rope(cap_len, pos.ht, pos.wt, &pos.ref_grids);
        EditPrep {
            ctx,
            cap_len,
            rcos,
            rsin,
            ref_tokens: pos.ref_tokens.clone(),
            ref_grids: pos.ref_grids.clone(),
            ..*pos
        }
    }

    /// Velocity prediction for the **edit** path from a precomputed [`EditPrep`]: patch-embed the noise
    /// target, assemble the joint sequence `[ctx ; refs ; noise]`, run the block stack under the same
    /// shared modulation `tvec`, then the final layer — and slice back ONLY the noise (target) tokens,
    /// the contiguous tail after `cap_len + ref_len`. Numerically the text-to-image
    /// [`forward_prepared`](Self::forward_prepared) with the reference tokens spliced in and the RoPE
    /// carrying their frame offset; `in_channels` is unchanged (sequence concat, not channel concat).
    pub fn forward_prepared_edit(
        &self,
        noise_latent: &Array,
        timestep: &Array,
        prep: &EditPrep,
    ) -> Result<Array> {
        self.forward_prepared_edit_windowed_budgeted(
            noise_latent,
            timestep,
            prep,
            None,
            AttentionPlan::UNBOUNDED,
        )
    }

    fn edit_joint_inputs(
        &self,
        noise_latent: &Array,
        timestep: &Array,
        prep: &EditPrep,
    ) -> Result<(Array, Array, Array)> {
        let cfg = &self.cfg;
        let dt = self.dtype;

        // Noise (target) patch embed.
        let img = self
            .img_in
            .forward(&patchify(&noise_latent.as_dtype(dt)?, prep.p)?)?; // [b, img_len, hidden]

        // Timestep embed → `t`; shared modulation `tvec` — identical to `joint_inputs` (one timestep
        // broadcasts over the whole sequence; the reference tokens' "clean" role is carried by their
        // RoPE frame + the LoRA, not a per-token timestep).
        let t_sin = temb(timestep, cfg.timestep_embed_dim as i32)?.as_dtype(dt)?; // [b, 1, tdim]
        let t = self
            .time_embed_l2
            .forward(&gelu_tanh(&self.time_embed_l1.forward(&t_sin)?)?)?; // [b, 1, hidden]
        let tvec = self.time_mod_proj.forward(&gelu_tanh(&t)?)?; // [b, 1, 6·hidden]

        // Joint sequence `[ctx ; refs ; noise]` (references present only when there are any).
        let mut parts: Vec<&Array> = Vec::with_capacity(3);
        parts.push(&prep.ctx);
        if let Some(rt) = &prep.ref_tokens {
            parts.push(rt);
        }
        parts.push(&img);
        Ok((concatenate_axis(&parts, 1)?, t, tvec))
    }

    /// Velocity prediction from a precomputed [`JointPrep`] — runs the per-step compute only: image
    /// patch embed, timestep embed + shared modulation, joint-sequence assembly, the block stack, and
    /// the final layer. Numerically identical to [`forward`](Self::forward) given the same prep.
    pub fn forward_prepared(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &JointPrep,
    ) -> Result<Array> {
        let j = self.joint_inputs(latent, timestep, prep)?;
        self.forward_prepared_joint(&j)
    }

    /// Execute the shared resident block stack from prepared joint inputs.
    pub(crate) fn forward_prepared_joint(&self, j: &JointInputs) -> Result<Array> {
        let combined = self.run_blocks(
            j.combined.clone(),
            &j.tvec,
            &j.rcos,
            &j.rsin,
            None,
            AttentionPlan::UNBOUNDED,
            j.adapters.as_deref(),
        )?;
        self.finalize(&combined, &j.t, j)
    }

    /// Prepared text-to-image/img2img forward with an optional shared block-residency window.
    #[cfg(test)]
    pub(crate) fn forward_prepared_windowed(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &JointPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        self.forward_prepared_windowed_budgeted(
            latent,
            timestep,
            prep,
            window,
            AttentionPlan::UNBOUNDED,
        )
    }

    pub(crate) fn forward_prepared_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &JointPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        let j = self.joint_inputs(latent, timestep, prep)?;
        let combined = self.run_blocks(
            j.combined.clone(),
            &j.tvec,
            &j.rcos,
            &j.rsin,
            window,
            attention,
            j.adapters.as_deref(),
        )?;
        self.finalize(&combined, &j.t, &j)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nag_stack(
        &self,
        positive: &Array,
        tvec: &Array,
        cos: &Array,
        sin: &Array,
        neg_text: &Array,
        pos_text: i32,
        target_len: i32,
        config: &mlx_gen::gen_core::NagConfig,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        let target_end = positive.shape()[1];
        let combined = concatenate_axis(&[positive, neg_text], 1)?;
        // All Krea text has identity RoPE, including a grounded edit instruction.
        let shape = [1, neg_text.shape()[1], cos.shape()[2]];
        let cos = concatenate_axis(&[cos, &mlx_rs::ops::ones::<f32>(&shape)?], 1)?;
        let sin = concatenate_axis(&[sin, &mlx_rs::ops::zeros::<f32>(&shape)?], 1)?;
        let layout = nag_layout(
            pos_text as usize,
            (target_end - target_len - pos_text) as usize,
            target_len as usize,
            neg_text.shape()[1] as usize,
        )?;
        let output = self.run_blocks_guided(
            combined,
            tvec,
            &cos,
            &sin,
            window,
            attention,
            adapters,
            Some(AttnNag {
                layout: &layout,
                config,
            }),
        )?;
        mlx_gen::attention::slice_axis(&output, 1, 0, target_end)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_nag(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &JointPrep,
        negative: &JointPrep,
        config: &mlx_gen::gen_core::NagConfig,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        let j = self.joint_inputs(latent, timestep, positive)?;
        let out = self.run_nag_stack(
            &j.combined,
            &j.tvec,
            &j.rcos,
            &j.rsin,
            &negative.ctx,
            j.cap_len,
            j.ht * j.wt,
            config,
            window,
            attention,
            j.adapters.as_deref(),
        )?;
        self.finalize(&out, &j.t, &j)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_edit_nag(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &EditPrep,
        negative: &EditPrep,
        config: &mlx_gen::gen_core::NagConfig,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        let (combined, t, tvec) = self.edit_joint_inputs(latent, timestep, positive)?;
        let img_len = positive.ht * positive.wt;
        let output = self.run_nag_stack(
            &combined,
            &tvec,
            &positive.rcos,
            &positive.rsin,
            &negative.ctx,
            positive.cap_len,
            img_len,
            config,
            window,
            attention,
            None,
        )?;
        let target = mlx_gen::attention::slice_axis(
            &output,
            1,
            positive.cap_len + positive.ref_len,
            img_len,
        )?;
        unpatchify(
            &self.final_layer(&target, &t, None)?,
            positive.ht,
            positive.wt,
            positive.p,
            positive.latent_ch,
        )
    }

    /// Run conditional and unconditional prepared states through one block traversal. Under bounded
    /// residency each block is reconstructed once, then applied to both independent carries before
    /// both are evaluated and the window is released.
    #[cfg(test)]
    pub(crate) fn forward_prepared_pair_windowed(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &JointPrep,
        negative: &JointPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<(Array, Array)> {
        self.forward_prepared_pair_windowed_budgeted(
            latent,
            timestep,
            positive,
            negative,
            window,
            AttentionPlan::UNBOUNDED,
        )
    }

    pub(crate) fn forward_prepared_pair_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &JointPrep,
        negative: &JointPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        if positive.adapters != negative.adapters {
            return Err(mlx_gen::Error::Unsupported(
                "krea: CFG branches must share the same phase adapters".into(),
            ));
        }
        let positive = self.joint_inputs(latent, timestep, positive)?;
        let negative = self.joint_inputs(latent, timestep, negative)?;
        let (positive_combined, negative_combined) = self.run_blocks_paired(
            (positive.combined.clone(), negative.combined.clone()),
            (&positive.tvec, &positive.rcos, &positive.rsin),
            (&negative.tvec, &negative.rcos, &negative.rsin),
            window,
            attention,
            positive.adapters.as_deref(),
        )?;
        Ok((
            self.finalize(&positive_combined, &positive.t, &positive)?,
            self.finalize(&negative_combined, &negative.t, &negative)?,
        ))
    }

    /// Run conditional and PAG-perturbed prepared states through one block traversal (2-pass PAG,
    /// SW-7176). Target image tokens start at `positive.cap_len`; prefix text tokens retain normal
    /// attention on every block.
    pub(crate) fn forward_prepared_pag_pair_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &JointPrep,
        perturbed_layers: &[u32],
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        let positive = self.joint_inputs(latent, timestep, positive)?;
        let (cond_combined, pag_combined) = self.run_blocks_cond_and_perturbed(
            (positive.combined.clone(), positive.combined.clone()),
            (&positive.tvec, &positive.rcos, &positive.rsin),
            positive.cap_len,
            perturbed_layers,
            window,
            attention,
            positive.adapters.as_deref(),
        )?;
        Ok((
            self.finalize(&cond_combined, &positive.t, &positive)?,
            self.finalize(&pag_combined, &positive.t, &positive)?,
        ))
    }

    /// Run conditional, unconditional, and PAG-perturbed prepared states through one block
    /// traversal (3-pass CFG + PAG, SW-7176).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_cfg_pag_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &JointPrep,
        negative: &JointPrep,
        perturbed_layers: &[u32],
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<(Array, Array, Array)> {
        if positive.adapters != negative.adapters {
            return Err(mlx_gen::Error::Unsupported(
                "krea: CFG branches must share the same phase adapters".into(),
            ));
        }
        let positive = self.joint_inputs(latent, timestep, positive)?;
        let negative = self.joint_inputs(latent, timestep, negative)?;
        let (cond_combined, uncond_combined, pag_combined) = self.run_blocks_cfg_and_perturbed(
            (
                positive.combined.clone(),
                negative.combined.clone(),
                positive.combined.clone(),
            ),
            (&positive.tvec, &positive.rcos, &positive.rsin),
            (&negative.tvec, &negative.rcos, &negative.rsin),
            positive.cap_len,
            perturbed_layers,
            window,
            attention,
            positive.adapters.as_deref(),
        )?;
        Ok((
            self.finalize(&cond_combined, &positive.t, &positive)?,
            self.finalize(&uncond_combined, &negative.t, &negative)?,
            self.finalize(&pag_combined, &positive.t, &positive)?,
        ))
    }

    /// Prepared edit forward with the same windowing semantics as the ordinary prepared forward.
    #[cfg(test)]
    pub(crate) fn forward_prepared_edit_windowed(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &EditPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        self.forward_prepared_edit_windowed_budgeted(
            latent,
            timestep,
            prep,
            window,
            AttentionPlan::UNBOUNDED,
        )
    }

    pub(crate) fn forward_prepared_edit_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &EditPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        let (mut combined, t, tvec) = self.edit_joint_inputs(latent, timestep, prep)?;
        combined = self.run_blocks(
            combined, &tvec, &prep.rcos, &prep.rsin, window, attention, None,
        )?;
        let out = self.final_layer(&combined, &t, None)?;
        let head = prep.cap_len + prep.ref_len;
        let img_out = split_axis1(&out, head)?.swap_remove(1);
        unpatchify(&img_out, prep.ht, prep.wt, prep.p, prep.latent_ch)
    }

    /// Paired conditional/unconditional edit forward with one block-window traversal.
    #[cfg(test)]
    pub(crate) fn forward_prepared_edit_pair_windowed(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &EditPrep,
        negative: &EditPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<(Array, Array)> {
        self.forward_prepared_edit_pair_windowed_budgeted(
            latent,
            timestep,
            positive,
            negative,
            window,
            AttentionPlan::UNBOUNDED,
        )
    }

    pub(crate) fn forward_prepared_edit_pair_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &EditPrep,
        negative: &EditPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        let (positive_combined, positive_t, positive_tvec) =
            self.edit_joint_inputs(latent, timestep, positive)?;
        let (negative_combined, negative_t, negative_tvec) =
            self.edit_joint_inputs(latent, timestep, negative)?;
        let (positive_combined, negative_combined) = self.run_blocks_paired(
            (positive_combined, negative_combined),
            (&positive_tvec, &positive.rcos, &positive.rsin),
            (&negative_tvec, &negative.rcos, &negative.rsin),
            window,
            attention,
            None,
        )?;
        let finish = |combined: &Array, t: &Array, prep: &EditPrep| -> Result<Array> {
            let out = self.final_layer(combined, t, None)?;
            let head = prep.cap_len + prep.ref_len;
            let img_out = split_axis1(&out, head)?.swap_remove(1);
            unpatchify(&img_out, prep.ht, prep.wt, prep.p, prep.latent_ch)
        };
        Ok((
            finish(&positive_combined, &positive_t, positive)?,
            finish(&negative_combined, &negative_t, negative)?,
        ))
    }

    /// Paired conditional + PAG-perturbed Kontext edit forward with one block-window traversal
    /// (2-pass edit PAG, SW-7176). Both `[ctx]` and `[ref_latents…]` lie inside `0..head` and keep
    /// normal unperturbed attention; only target tokens `head..seq_len` receive `V_target`.
    pub(crate) fn forward_prepared_edit_pag_pair_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &EditPrep,
        perturbed_layers: &[u32],
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        let (positive_combined, positive_t, positive_tvec) =
            self.edit_joint_inputs(latent, timestep, positive)?;
        let head = positive.cap_len + positive.ref_len;
        let (cond_combined, pag_combined) = self.run_blocks_cond_and_perturbed(
            (positive_combined.clone(), positive_combined),
            (&positive_tvec, &positive.rcos, &positive.rsin),
            head,
            perturbed_layers,
            window,
            attention,
            None,
        )?;
        let finish = |combined: &Array| -> Result<Array> {
            let out = self.final_layer(combined, &positive_t, None)?;
            let img_out = split_axis1(&out, head)?.swap_remove(1);
            unpatchify(
                &img_out,
                positive.ht,
                positive.wt,
                positive.p,
                positive.latent_ch,
            )
        };
        Ok((finish(&cond_combined)?, finish(&pag_combined)?))
    }

    /// Triple conditional + unconditional + PAG-perturbed Kontext edit forward with one
    /// block-window traversal (3-pass edit CFG + PAG, SW-7176).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_edit_cfg_pag_windowed_budgeted(
        &self,
        latent: &Array,
        timestep: &Array,
        positive: &EditPrep,
        negative: &EditPrep,
        perturbed_layers: &[u32],
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
    ) -> Result<(Array, Array, Array)> {
        let (positive_combined, positive_t, positive_tvec) =
            self.edit_joint_inputs(latent, timestep, positive)?;
        let (negative_combined, negative_t, negative_tvec) =
            self.edit_joint_inputs(latent, timestep, negative)?;
        let pos_head = positive.cap_len + positive.ref_len;
        let (cond_combined, uncond_combined, pag_combined) = self.run_blocks_cfg_and_perturbed(
            (
                positive_combined.clone(),
                negative_combined,
                positive_combined,
            ),
            (&positive_tvec, &positive.rcos, &positive.rsin),
            (&negative_tvec, &negative.rcos, &negative.rsin),
            pos_head,
            perturbed_layers,
            window,
            attention,
            None,
        )?;
        let finish = |combined: &Array, t: &Array, prep: &EditPrep| -> Result<Array> {
            let out = self.final_layer(combined, t, None)?;
            let head = prep.cap_len + prep.ref_len;
            let img_out = split_axis1(&out, head)?.swap_remove(1);
            unpatchify(&img_out, prep.ht, prep.wt, prep.p, prep.latent_ch)
        };
        Ok((
            finish(&cond_combined, &positive_t, positive)?,
            finish(&uncond_combined, &negative_t, negative)?,
            finish(&pag_combined, &positive_t, positive)?,
        ))
    }

    /// Pose-control forward over the same request-scoped base-block window as the ordinary routes.
    /// The control branch remains a separately-accounted resident overlay; `inject` applies its
    /// precomputed residual immediately before each matching frozen base block.
    pub(crate) fn forward_prepared_injected_windowed(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &JointPrep,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        mut inject: impl FnMut(usize, Array, i32) -> Result<Array>,
    ) -> Result<Array> {
        let j = self.joint_inputs(latent, timestep, prep)?;
        let combined = self.run_blocks_injected(
            j.combined.clone(),
            &j.tvec,
            &j.rcos,
            &j.rsin,
            window,
            attention,
            j.cap_len,
            &mut inject,
        )?;
        self.finalize(&combined, &j.t, &j)
    }

    /// Declarative [`BlockStackLayout`] for Krea 2 given layer count and streamability.
    pub fn block_stack_layout_for(num_layers: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "krea_2",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::SingleStream,
                num_layers,
            )
            .with_streamable(streamable)
            .with_default_window_size(Some(
                crate::block_memory_strategy::TRANSFORMER_WINDOW_SIZE as usize,
            ))
            .with_checkpoint(true)
            .with_perturbation(true),
        )
    }

    /// Declarative [`BlockStackLayout`] describing Krea 2's single-stream DiT block stack
    /// (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(self.cfg.num_layers, self.block_stream.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_paired(
        &self,
        states: (Array, Array),
        positive: (&Array, &Array, &Array),
        negative: (&Array, &Array, &Array),
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<(Array, Array)> {
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let Some(window) = window else {
            self.require_resident_blocks()?;
            let config = BlockStackConfig::resident_default().with_branches(BranchSet::CFG);
            let cancel = mlx_gen::CancelFlag::default();
            let (out, _) = stack.run_resident(
                0,
                &self.blocks,
                &config,
                &cancel,
                states,
                &mut NoopBlockHooks,
                |block, mut states, _kv, _ctx| {
                    states.0 = block.forward_with_phase(
                        &states.0, positive.0, positive.1, positive.2, attention, None, adapters,
                    )?;
                    states.1 = block.forward_with_phase(
                        &states.1, negative.0, negative.1, negative.2, attention, None, adapters,
                    )?;
                    Ok(states)
                },
            )?;
            return Ok(out);
        };
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "krea: bounded transformer residency was requested without a re-openable block stream"
                    .to_owned(),
            )
        })?;
        if window.plan.n_blocks() != self.cfg.num_layers || stream.n_blocks() != self.cfg.num_layers
        {
            return Err(mlx_gen::Error::Msg(format!(
                "krea: block plan covers {} blocks and the stream {}, but the DiT has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.cfg.num_layers
            )));
        }
        let config = BlockStackConfig::windowed(window.plan.window())
            .with_branches(BranchSet::CFG)
            .with_cancel_per_block(false);
        let (out, _) = stack.run_streamed_state(
            0,
            &config,
            window.cancel,
            states,
            &mut NoopBlockHooks,
            || stream.open(),
            |view, index| stream.materialize(view, index),
            |block, mut states, _kv, _ctx| {
                states.0 = block.forward_with_phase(
                    &states.0, positive.0, positive.1, positive.2, attention, None, adapters,
                )?;
                states.1 = block.forward_with_phase(
                    &states.1, negative.0, negative.1, negative.2, attention, None, adapters,
                )?;
                Ok(states)
            },
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_cond_and_perturbed(
        &self,
        mut states: (Array, Array),
        positive: (&Array, &Array, &Array),
        prefix_len: i32,
        perturbed_layers: &[u32],
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<(Array, Array)> {
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let pag_policy = BlockPerturbationPolicy::pag_layers(
            perturbed_layers,
            prefix_len.max(0) as usize,
            BranchSet::PAG,
        );
        let Some(window) = window else {
            self.require_resident_blocks()?;
            let cancel = mlx_gen::CancelFlag::default();
            let cond_cfg = BlockStackConfig::resident_default().with_branch(BranchKind::Cond);
            let (cond, _) = stack.run_resident(
                0,
                &self.blocks,
                &cond_cfg,
                &cancel,
                states.0,
                &mut NoopBlockHooks,
                |block, s, _kv, _ctx| {
                    block.forward_with_phase(
                        &s, positive.0, positive.1, positive.2, attention, None, adapters,
                    )
                },
            )?;
            states.0 = cond;
            // Materialize the conditional pass before constructing the 28-block perturbed graph
            // so two full-trunk lazy MLX graphs are never retained simultaneously in GPU memory.
            mlx_gen::exec_policy::materialize(&states.0)?;
            let pag_cfg = BlockStackConfig::resident_default()
                .with_branch(BranchKind::Pag)
                .with_perturbation(pag_policy);
            let (pag, _) = stack.run_resident(
                0,
                &self.blocks,
                &pag_cfg,
                &cancel,
                states.1,
                &mut NoopBlockHooks,
                |block, s, _kv, ctx| {
                    let perturb = krea_perturb_after_prefix(ctx.perturbation)?;
                    block.forward_with_phase(
                        &s, positive.0, positive.1, positive.2, attention, perturb, adapters,
                    )
                },
            )?;
            states.1 = pag;
            return Ok(states);
        };
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "krea: bounded transformer residency was requested without a re-openable block stream"
                    .to_owned(),
            )
        })?;
        if window.plan.n_blocks() != self.cfg.num_layers || stream.n_blocks() != self.cfg.num_layers
        {
            return Err(mlx_gen::Error::Msg(format!(
                "krea: block plan covers {} blocks and the stream {}, but the DiT has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.cfg.num_layers
            )));
        }
        let config = BlockStackConfig::windowed(window.plan.window())
            .with_branch(BranchKind::Pag)
            .with_branches(BranchSet::COND_PAG)
            .with_perturbation(pag_policy)
            .with_cancel_per_block(false);
        let (out, _) = stack.run_streamed_state(
            0,
            &config,
            window.cancel,
            states,
            &mut NoopBlockHooks,
            || stream.open(),
            |view, index| stream.materialize(view, index),
            |block, mut states, _kv, ctx| {
                states.0 = block.forward_with_phase(
                    &states.0, positive.0, positive.1, positive.2, attention, None, adapters,
                )?;
                let perturb = krea_perturb_after_prefix(ctx.perturbation)?;
                states.1 = block.forward_with_phase(
                    &states.1, positive.0, positive.1, positive.2, attention, perturb, adapters,
                )?;
                Ok(states)
            },
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_cfg_and_perturbed(
        &self,
        mut states: (Array, Array, Array),
        positive: (&Array, &Array, &Array),
        negative: (&Array, &Array, &Array),
        prefix_len: i32,
        perturbed_layers: &[u32],
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<(Array, Array, Array)> {
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let pag_policy = BlockPerturbationPolicy::pag_layers(
            perturbed_layers,
            prefix_len.max(0) as usize,
            BranchSet::PAG,
        );
        let Some(window) = window else {
            self.require_resident_blocks()?;
            let cancel = mlx_gen::CancelFlag::default();
            let cond_cfg = BlockStackConfig::resident_default().with_branch(BranchKind::Cond);
            let (cond, _) = stack.run_resident(
                0,
                &self.blocks,
                &cond_cfg,
                &cancel,
                states.0,
                &mut NoopBlockHooks,
                |block, s, _kv, _ctx| {
                    block.forward_with_phase(
                        &s, positive.0, positive.1, positive.2, attention, None, adapters,
                    )
                },
            )?;
            states.0 = cond;
            // Materialize each 28-block pass before constructing the next so multiple full-trunk
            // lazy MLX graphs are never retained simultaneously in GPU memory.
            mlx_gen::exec_policy::materialize(&states.0)?;
            let uncond_cfg = BlockStackConfig::resident_default().with_branch(BranchKind::Uncond);
            let (uncond, _) = stack.run_resident(
                0,
                &self.blocks,
                &uncond_cfg,
                &cancel,
                states.1,
                &mut NoopBlockHooks,
                |block, s, _kv, _ctx| {
                    block.forward_with_phase(
                        &s, negative.0, negative.1, negative.2, attention, None, adapters,
                    )
                },
            )?;
            states.1 = uncond;
            mlx_gen::exec_policy::materialize(&states.1)?;
            let pag_cfg = BlockStackConfig::resident_default()
                .with_branch(BranchKind::Pag)
                .with_perturbation(pag_policy);
            let (pag, _) = stack.run_resident(
                0,
                &self.blocks,
                &pag_cfg,
                &cancel,
                states.2,
                &mut NoopBlockHooks,
                |block, s, _kv, ctx| {
                    let perturb = krea_perturb_after_prefix(ctx.perturbation)?;
                    block.forward_with_phase(
                        &s, positive.0, positive.1, positive.2, attention, perturb, adapters,
                    )
                },
            )?;
            states.2 = pag;
            return Ok(states);
        };
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "krea: bounded transformer residency was requested without a re-openable block stream"
                    .to_owned(),
            )
        })?;
        if window.plan.n_blocks() != self.cfg.num_layers || stream.n_blocks() != self.cfg.num_layers
        {
            return Err(mlx_gen::Error::Msg(format!(
                "krea: block plan covers {} blocks and the stream {}, but the DiT has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.cfg.num_layers
            )));
        }
        let config = BlockStackConfig::windowed(window.plan.window())
            .with_branch(BranchKind::Pag)
            .with_branches(BranchSet::CFG_PAG)
            .with_perturbation(pag_policy)
            .with_cancel_per_block(false);
        let (out, _) = stack.run_streamed_state(
            0,
            &config,
            window.cancel,
            states,
            &mut NoopBlockHooks,
            || stream.open(),
            |view, index| stream.materialize(view, index),
            |block, mut states, _kv, ctx| {
                states.0 = block.forward_with_phase(
                    &states.0, positive.0, positive.1, positive.2, attention, None, adapters,
                )?;
                states.1 = block.forward_with_phase(
                    &states.1, negative.0, negative.1, negative.2, attention, None, adapters,
                )?;
                let perturb = krea_perturb_after_prefix(ctx.perturbation)?;
                states.2 = block.forward_with_phase(
                    &states.2, positive.0, positive.1, positive.2, attention, perturb, adapters,
                )?;
                Ok(states)
            },
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks(
        &self,
        combined: Array,
        tvec: &Array,
        rcos: &Array,
        rsin: &Array,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        self.run_blocks_guided(
            combined, tvec, rcos, rsin, window, attention, adapters, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_guided(
        &self,
        combined: Array,
        tvec: &Array,
        rcos: &Array,
        rsin: &Array,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Array> {
        let (out, _) = self.run_blocks_with_hooks(
            combined,
            tvec,
            rcos,
            rsin,
            window,
            attention,
            adapters,
            nag,
            None,
            &mut NoopBlockHooks,
        )?;
        Ok(out)
    }

    /// Hook-accepting block-stack execution through [`MlxBlockStack`] so callers can attach
    /// `observe`, `perturb`, `checkpoint`, `extra_kv`, and window lifecycle hooks across both
    /// resident and streamed Krea 2 trunks.
    #[allow(clippy::too_many_arguments)]
    fn run_blocks_with_hooks<H>(
        &self,
        combined: Array,
        tvec: &Array,
        rcos: &Array,
        rsin: &Array,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        adapters: Option<&[PhaseAdapterScale]>,
        nag: Option<AttnNag<'_>>,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
    ) -> Result<(Array, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Array>,
    {
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let Some(window) = window else {
            self.require_resident_blocks()?;
            let config = stack_config.unwrap_or_else(BlockStackConfig::resident_default);
            let cancel = mlx_gen::CancelFlag::default();
            return stack.run_resident(
                0,
                &self.blocks,
                &config,
                &cancel,
                combined,
                hooks,
                |block, current, _kv, ctx| {
                    let perturb = krea_perturb_after_prefix(ctx.perturbation)?;
                    block.forward_guided(
                        &current, tvec, rcos, rsin, attention, perturb, adapters, nag,
                    )
                },
            );
        };
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "krea: bounded transformer residency was requested without a re-openable block stream"
                    .to_owned(),
            )
        })?;
        if window.plan.n_blocks() != self.cfg.num_layers || stream.n_blocks() != self.cfg.num_layers
        {
            return Err(mlx_gen::Error::Msg(format!(
                "krea: block plan covers {} blocks and the stream {}, but the DiT has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.cfg.num_layers
            )));
        }
        let config = stack_config
            .unwrap_or_else(|| BlockStackConfig::windowed(window.plan.window()))
            .with_window(Some(window.plan.window()))
            .with_cancel_per_block(false);
        stack.run_streamed_state(
            0,
            &config,
            window.cancel,
            combined,
            hooks,
            || stream.open(),
            |view, index| stream.materialize(view, index),
            |block, current, _kv, ctx| {
                let perturb = krea_perturb_after_prefix(ctx.perturbation)?;
                block.forward_guided(
                    &current, tvec, rcos, rsin, attention, perturb, adapters, nag,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_injected(
        &self,
        combined: Array,
        tvec: &Array,
        rcos: &Array,
        rsin: &Array,
        window: Option<crate::residency::BlockWindow<'_>>,
        attention: AttentionPlan<'_>,
        cap_len: i32,
        inject: &mut impl FnMut(usize, Array, i32) -> Result<Array>,
    ) -> Result<Array> {
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let mut pre_hook =
            MlxPreBlockHook::new(|state: Array, ctx| inject(ctx.local_index, state, cap_len));
        let Some(window) = window else {
            self.require_resident_blocks()?;
            let config = BlockStackConfig::resident_default();
            let cancel = mlx_gen::CancelFlag::default();
            let (out, _) = stack.run_resident(
                0,
                &self.blocks,
                &config,
                &cancel,
                combined,
                &mut pre_hook,
                |block, current, _kv, _ctx| {
                    block.forward_budgeted(&current, tvec, rcos, rsin, attention)
                },
            )?;
            return Ok(out);
        };
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "krea: bounded transformer residency was requested without a re-openable block stream"
                    .to_owned(),
            )
        })?;
        if window.plan.n_blocks() != self.cfg.num_layers || stream.n_blocks() != self.cfg.num_layers
        {
            return Err(mlx_gen::Error::Msg(format!(
                "krea: block plan covers {} blocks and the stream {}, but the DiT has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.cfg.num_layers
            )));
        }
        let config = BlockStackConfig::windowed(window.plan.window()).with_cancel_per_block(false);
        let (out, _) = stack.run_streamed_state(
            0,
            &config,
            window.cancel,
            combined,
            &mut pre_hook,
            || stream.open(),
            |view, index| stream.materialize(view, index),
            |block, current, _kv, _ctx| {
                block.forward_budgeted(&current, tvec, rcos, rsin, attention)
            },
        )?;
        Ok(out)
    }

    fn require_resident_blocks(&self) -> Result<()> {
        if self.blocks.len() == self.cfg.num_layers {
            return Ok(());
        }
        Err(mlx_gen::Error::Unsupported(format!(
            "krea: resident execution requires {} transformer blocks, but this deferred model holds {}",
            self.cfg.num_layers,
            self.blocks.len()
        )))
    }

    /// Velocity prediction with **per-single-stream-block gradient checkpointing** (sc-7577, training
    /// only). Numerically identical to [`forward`](Self::forward), but each of the `num_layers` blocks
    /// runs inside an `mlx::checkpoint` segment whose explicit inputs are the joint hidden state plus
    /// that block's trainable LoRA factors — so the backward recomputes the block instead of retaining
    /// its activations (bounding the first-step working set), while gradients still flow to the LoRA
    /// params. The pre-block embedders / text-fusion and the final layer run normally (any LoRA on them
    /// is installed on `self` by the caller and trains through ordinary autograd).
    ///
    /// `params` is the live trainable factor map; `block_local_targets[i]` lists the adapter-routable
    /// LOCAL paths (e.g. `"attn.to_q"`) trained on single-stream block `i`, in the order their factors
    /// are threaded as checkpoint inputs. Blocks with no trained targets still run checkpointed.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_blocks_checkpointed(
        &self,
        latent: &Array,
        timestep: &Array,
        context: &Array,
        mask: Option<&Array>,
        params: &LoraParams,
        block_local_targets: &[Vec<String>],
        alpha: f32,
    ) -> Result<Array> {
        let prep = self.prepare(context, mask, latent)?;
        let j = self.joint_inputs(latent, timestep, &prep)?;
        struct KreaCheckpointHook<'a> {
            blocks: &'a [SingleStreamBlock],
            tvec: &'a Array,
            rcos: &'a Array,
            rsin: &'a Array,
            params: &'a LoraParams,
            block_local_targets: &'a [Vec<String>],
            alpha: f32,
        }

        impl BlockStackHooks<Array> for KreaCheckpointHook<'_> {
            type ExtraKv = ();

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn checkpoint<F>(
                &mut self,
                state: Array,
                ctx: &BlockHookContext<'_>,
                _run_block: F,
            ) -> mlx_gen::gen_core::Result<Array>
            where
                F: FnMut(Array) -> mlx_gen::gen_core::Result<Array>,
            {
                let i = ctx.local_index;
                // Cheap clone (Arrays are refcounted): the closure must OWN its state because the
                // backward recompute runs after this frame is gone. `set_adapters` inside the
                // closure replaces whatever the clone carried with the explicit-input LoRA, so any
                // caller-installed block adapters are moot here.
                let mut b = self.blocks[i].clone();
                let locals = self.block_local_targets.get(i).cloned().unwrap_or_default();
                let tvec = self.tvec.clone();
                let rcos = self.rcos.clone();
                let rsin = self.rsin.clone();

                // Threaded inputs: [hidden, a_0, b_0, a_1, b_1, …] (raw `[r,in]`/`[out,r]` factors).
                let mut inputs: Vec<Array> = Vec::with_capacity(1 + 2 * locals.len());
                inputs.push(state);
                for local in &locals {
                    let ak = format!("transformer_blocks.{i}.{local}.lora_a");
                    let bk = format!("transformer_blocks.{i}.{local}.lora_b");
                    inputs.push(
                        self.params
                            .get(ak.as_str())
                            .ok_or_else(|| {
                                mlx_gen::gen_core::Error::Msg(format!("LoRA param missing: {ak}"))
                            })?
                            .clone(),
                    );
                    inputs.push(
                        self.params
                            .get(bk.as_str())
                            .ok_or_else(|| {
                                mlx_gen::gen_core::Error::Msg(format!("LoRA param missing: {bk}"))
                            })?
                            .clone(),
                    );
                }

                let alpha_c = self.alpha;
                let mut seg = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                    // Reinstall the explicit-input factors with the SAME `(transpose, alpha/rank
                    // fold, scale = 1)` `install_training_lora` applies, so the checkpointed block
                    // forward is numerically identical to the installed-adapter path and grads
                    // route to `inp`. Dtype-following on the hidden state (bf16 training): the f32
                    // factors join the bf16 stream so the adapted Linear stays bf16; no-op in f32.
                    // Grads flow back through astype.
                    let dt = inp[0].dtype();
                    for (k, local) in locals.iter().enumerate() {
                        let a = inp[1 + 2 * k].t().as_dtype(dt)?; // [r,in] -> [in,r]
                        let rank = a.shape()[1] as f32;
                        let bb = inp[2 + 2 * k]
                            .t() // [out,r] -> [r,out]
                            .multiply(Array::from_slice(&[alpha_c / rank], &[1]))?
                            .as_dtype(dt)?;
                        let segs: Vec<&str> = local.split('.').collect();
                        b.adaptable_mut(&segs)
                            .ok_or_else(|| {
                                Exception::custom(format!(
                                    "checkpoint LoRA target not found: {local}"
                                ))
                            })?
                            .set_training_adapters(vec![Adapter::Lora {
                                a,
                                b: bb,
                                scale: 1.0,
                            }]);
                    }
                    let out = b
                        .forward(&inp[0], &tvec, &rcos, &rsin)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    Ok(vec![out])
                });
                let outputs = seg(&inputs)
                    .map_err(mlx_gen::Error::from)
                    .map_err(mlx_gen::gen_core::Error::from)?;
                outputs.into_iter().next().ok_or_else(|| {
                    mlx_gen::gen_core::Error::Msg(
                        "krea: checkpoint block produced no output".into(),
                    )
                })
            }
        }

        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let config =
            BlockStackConfig::resident_default().with_checkpoint(BlockCheckpointPolicy::EveryBlock);
        let cancel = mlx_gen::CancelFlag::default();
        let mut checkpoint_hook = KreaCheckpointHook {
            blocks: &self.blocks,
            tvec: &j.tvec,
            rcos: &j.rcos,
            rsin: &j.rsin,
            params,
            block_local_targets,
            alpha,
        };
        let (combined, _diag) = stack.run_resident(
            0,
            &self.blocks,
            &config,
            &cancel,
            j.combined.clone(),
            &mut checkpoint_hook,
            |blk, combined, _kv, _ctx| blk.forward(&combined, &j.tvec, &j.rcos, &j.rsin),
        )?;
        self.finalize(&combined, &j.t, &j)
    }

    /// Release all resident single-stream blocks after switching to 1-block-window training
    /// streaming (`SW-7433`), freeing their device allocations before the training loop begins.
    pub(crate) fn release_resident_blocks(&mut self) -> usize {
        let count = self.blocks.len();
        self.blocks.clear();
        self.blocks.shrink_to_fit();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Run the pre-block preamble (`prepare` + `joint_inputs`) for 1-block-window streaming
    /// training (`SW-7433`).
    pub(crate) fn train_prepare(
        &self,
        latent: &Array,
        timestep: &Array,
        context: &Array,
    ) -> Result<JointInputs> {
        let prep = self.prepare(context, None, latent)?;
        self.joint_inputs(latent, timestep, &prep)
    }

    /// Run the final output head after the block stack (`SW-7433`).
    pub(crate) fn train_finalize(&self, combined: &Array, j: &JointInputs) -> Result<Array> {
        self.finalize(combined, &j.t, j)
    }

    /// Load a single Krea 2 block on demand for 1-block-window streaming (`SW-7433`).
    pub(crate) fn load_train_block(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        index: usize,
    ) -> Result<SingleStreamBlock> {
        if let Some(src) = source {
            let mut view = src.open_view()?;
            let mut block = SingleStreamBlock::from_weights(
                &view,
                &format!("transformer_blocks.{index}"),
                self.cfg.num_attention_heads as i32,
                self.cfg.num_kv_heads as i32,
                self.cfg.attention_head_dim as i32,
                self.cfg.hidden_size as i32,
                self.cfg.norm_eps,
            )?;
            if let Some(bits) = self.runtime_quant_bits {
                block.quantize(bits)?;
            }
            block.cast_weights(self.dtype)?;
            block.set_native_training_modulation(self.native_training_modulation);
            view.materialize_accessed()?;
            view.remove_accessed();
            return Ok(block);
        }
        if let Some(stream) = &self.block_stream {
            let mut view = stream.open()?;
            let mut block = stream.materialize(&mut view, index)?;
            if let Some(bits) = self.runtime_quant_bits {
                block.quantize(bits)?;
            }
            block.cast_weights(self.dtype)?;
            block.set_native_training_modulation(self.native_training_modulation);
            return Ok(block);
        }
        self.blocks.get(index).cloned().ok_or_else(|| {
            mlx_gen::Error::Msg(format!(
                "krea block swap: block {index} is neither streamed nor resident"
            ))
        })
    }

    /// Run one Krea 2 single-stream block with explicit trainable LoRA factors (`SW-7433`).
    pub(crate) fn forward_train_block(
        index: usize,
        block: &mut SingleStreamBlock,
        state: &[Array],
        j: &JointInputs,
        locals: &[String],
        block_params: &LoraParams,
        alpha: f32,
    ) -> MlxResult<Vec<Array>> {
        let dt = state[0].dtype();
        for local in locals {
            let ak = format!("transformer_blocks.{index}.{local}.lora_a");
            let bk = format!("transformer_blocks.{index}.{local}.lora_b");
            let a_raw = block_params
                .get(ak.as_str())
                .ok_or_else(|| Exception::custom(format!("LoRA param missing: {ak}")))?;
            let b_raw = block_params
                .get(bk.as_str())
                .ok_or_else(|| Exception::custom(format!("LoRA param missing: {bk}")))?;
            let a = a_raw.t().as_dtype(dt)?;
            let rank = a.shape()[1] as f32;
            let bb = b_raw
                .t()
                .multiply(Array::from_slice(&[alpha / rank], &[1]))?
                .as_dtype(dt)?;
            let segs: Vec<&str> = local.split('.').collect();
            block
                .adaptable_mut(&segs)
                .ok_or_else(|| {
                    Exception::custom(format!("checkpoint LoRA target not found: {local}"))
                })?
                .set_training_adapters(vec![Adapter::Lora {
                    a,
                    b: bb,
                    scale: 1.0,
                }]);
        }
        let out = block
            .forward(&state[0], &j.tvec, &j.rcos, &j.rsin)
            .map_err(|e| Exception::custom(e.to_string()))?;
        Ok(vec![out])
    }

    /// Inference/preview forward staging 1 block at a time while resident blocks are released
    /// (`SW-7433`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_streamed_train(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        latent: &Array,
        timestep: &Array,
        context: &Array,
        params: &LoraParams,
        block_locals: &[Vec<String>],
        alpha: f32,
    ) -> Result<Array> {
        let j = self.train_prepare(latent, timestep, context)?;
        let mut h = j.combined.clone();
        for i in 0..self.cfg.num_layers {
            let mut blk = self.load_train_block(source, i)?;
            let locals = block_locals.get(i).map(Vec::as_slice).unwrap_or(&[]);
            let out = Self::forward_train_block(i, &mut blk, &[h], &j, locals, params, alpha)?;
            h = out.into_iter().next().ok_or_else(|| {
                mlx_gen::Error::Msg("krea streamed preview block produced no output".into())
            })?;
            mlx_gen::exec_policy::materialize(&h)?;
            drop(blk);
            mlx_rs::memory::clear_cache();
        }
        self.train_finalize(&h, &j)
    }

    /// The step-invariant + value-dependent embed/fuse preamble shared by [`forward`](Self::forward)
    /// and [`forward_with_blocks_checkpointed`](Self::forward_with_blocks_checkpointed): image patch
    /// embed, timestep + shared modulation, text-fusion + text-in projection, the joint `[ctx; img]`
    /// sequence, and the joint RoPE tables. Returns everything the block stack + final layer consume.
    /// The per-step embed/assemble stage: image patch embed + timestep embed/modulation, fused with
    /// the step-invariant text stream + RoPE from [`prep`](JointPrep) into the joint inputs the block
    /// stack + final layer consume.
    pub(crate) fn joint_inputs(
        &self,
        latent: &Array,
        timestep: &Array,
        prep: &JointPrep,
    ) -> Result<JointInputs> {
        let cfg = &self.cfg;
        let dt = self.dtype;
        let adapters = prep.adapters.as_deref();

        // Image patch embed.
        let img = self
            .img_in
            .forward_with_phase(&patchify(&latent.as_dtype(dt)?, prep.p)?, adapters)?; // [b, img_len, hidden]

        // Timestep embed → `t`; shared modulation `tvec = time_mod_proj(GELU(t))`.
        let t_sin = temb(timestep, cfg.timestep_embed_dim as i32)?.as_dtype(dt)?; // [b, 1, tdim]
        let t = self.time_embed_l2.forward_with_phase(
            &gelu_tanh(&self.time_embed_l1.forward_with_phase(&t_sin, adapters)?)?,
            adapters,
        )?; // [b, 1, hidden]
        let tvec = self
            .time_mod_proj
            .forward_with_phase(&gelu_tanh(&t)?, adapters)?; // [b, 1, 6·hidden]

        // Fuse the (precomputed) text stream to the joint sequence.
        let combined = concatenate_axis(&[&prep.ctx, &img], 1)?; // [b, cap+img_len, hidden]
        Ok(JointInputs {
            adapters: prep.adapters.clone(),
            combined,
            t,
            tvec,
            rcos: prep.rcos.clone(),
            rsin: prep.rsin.clone(),
            cap_len: prep.cap_len,
            ht: prep.ht,
            wt: prep.wt,
            latent_ch: prep.latent_ch,
            p: prep.p,
        })
    }

    /// Continuous-AdaLN output (SimpleModulation on `t`), then slice the image tokens + unpatchify.
    pub(crate) fn finalize(&self, combined: &Array, t: &Array, j: &JointInputs) -> Result<Array> {
        let out = self.final_layer(combined, t, j.adapters.as_deref())?; // [b, cap+img_len, in_channels]
                                                                         // The image tokens are the contiguous tail `[cap_len, cap_len+img_len)` — split at the caption
                                                                         // boundary rather than gathering an arange (F-114). `out` has length exactly `cap+img_len`.
        let img_out = split_axis1(&out, j.cap_len)?.swap_remove(1);
        unpatchify(&img_out, j.ht, j.wt, j.p, j.latent_ch)
    }

    /// Toggle SDPA-segment gradient checkpointing on every single-stream + text-fusion block (sc-7577,
    /// training only). Numerically identical to the retained backward; the trainer turns it OFF when
    /// whole-block checkpointing is on (the block recompute already covers attention). Inference never
    /// calls it (attention stays the un-checkpointed fused SDPA).
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.disarm_block_stream();
        for b in &mut self.blocks {
            b.set_sdpa_checkpoint(on);
        }
        self.text_fusion.set_sdpa_checkpoint(on);
    }

    /// Configure the explicit training path. The published Krea reference uses Python integer
    /// `1` in its modulation, which preserves the floating tensor dtype; the legacy inference
    /// affine uses a strong f32 literal. Keep training at the selected compute dtype without
    /// changing existing inference numerics. The attention checkpoint setting is independent.
    pub(crate) fn configure_training_execution(&mut self, checkpoint_attention: bool) {
        self.set_sdpa_checkpoint(checkpoint_attention);
        self.native_training_modulation = true;
        for block in &mut self.blocks {
            block.set_native_training_modulation(true);
        }
    }

    /// The DiT's current compute dtype (probed from `img_in.bias`, set at load from the snapshot).
    pub fn compute_dtype(&self) -> Dtype {
        self.dtype
    }

    /// Whether the DiT carries a packed Q4/Q8 quantized base (`SW-7436`).
    pub fn is_quantized(&self) -> bool {
        self.prequantized
            || self.runtime_quant_bits.is_some()
            || self.img_in.is_quantized()
            || self
                .blocks
                .first()
                .is_some_and(SingleStreamBlock::is_quantized)
    }

    /// Number of single-stream `transformer_blocks` (`num_layers`) — the trainer's gradient-checkpoint
    /// bookkeeping indexes per block.
    pub fn num_blocks(&self) -> usize {
        self.cfg.num_layers
    }

    /// Patch-embed a latent through the frozen base `img_in` (the SAME embedder the noisy image latent
    /// uses in [`Self::joint_inputs`]), producing image tokens `[b, img_len, hidden]`. The pose-control
    /// branch (sc-8465) embeds the VAE-encoded pose latent through this so its control tokens live in
    /// the base image-token space before they are added onto the branch input.
    pub(crate) fn embed_latent(&self, latent: &Array) -> Result<Array> {
        self.img_in.forward(&patchify(
            &latent.as_dtype(self.dtype)?,
            self.cfg.patch_size as i32,
        )?)
    }

    /// Cast the whole DiT to the training compute `dtype` in place (sc-7577). The `RmsScale` norms
    /// always reduce in f32 (kept precise); everything else — embedders, modulation, text-fusion,
    /// single-stream blocks, final layer, scale-shift tables — is cast. Destructive for a narrowing
    /// cast (f32→bf16); reload for f32. Inference never calls this.
    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.disarm_block_stream();
        for l in [
            &mut self.img_in,
            &mut self.time_embed_l1,
            &mut self.time_embed_l2,
            &mut self.time_mod_proj,
            &mut self.txt_in_l1,
            &mut self.txt_in_l2,
            &mut self.final_linear,
        ] {
            l.cast_weights(dtype)?;
        }
        self.text_fusion.cast_weights(dtype)?;
        for b in &mut self.blocks {
            b.cast_weights(dtype)?;
        }
        if self.final_sstable.dtype() != dtype {
            self.final_sstable = self.final_sstable.as_dtype(dtype)?;
        }
        self.dtype = dtype;
        Ok(())
    }

    /// Reference `LastLayer`: `SimpleModulation(t) = t + scale_shift_table` → `(scale, shift)`;
    /// `Linear((1+scale)·RMSNorm(x) + shift)`.
    fn final_layer(
        &self,
        x: &Array,
        t: &Array,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        let m = mlx_rs::ops::add(t, &self.final_sstable)?; // [b, 2, hidden] (t broadcasts 1→2)
        let parts = split(&m, 2, 1)?;
        let (scale, shift) = (&parts[0], &parts[1]); // each [b, 1, hidden]
        let normed = mlx_gen::nn::modulate(
            &self.final_norm.forward(x)?,
            scale,
            shift,
            self.native_training_modulation,
        )?;
        self.final_linear.forward_with_phase(&normed, adapters)
    }

    /// Quantize the DiT's Linear projections — the attn/FFN of every single-stream and text-fusion
    /// block (the 256 targets [`crate::convert::transformer_quant_targets`] packs). The embedders,
    /// `time_mod_proj`, `txt_in`, `projector`, and `final_layer` stay dense, matching the converter.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let was_quantized = self.is_quantized();
        if let Some(stream) = self.block_stream.as_mut() {
            stream.set_quant_bits(bits);
        }
        self.text_fusion.quantize(bits)?;
        for b in &mut self.blocks {
            b.quantize(bits)?;
        }
        if !was_quantized {
            self.runtime_quant_bits = Some(bits);
        }
        Ok(())
    }

    /// Materialize retained weights projection-by-projection.  When called after `quantize`, each
    /// projection evaluates its packed representation and releases the dense file-backed graph
    /// before the next projection, avoiding a full-dense imported-DiT peak.
    pub(crate) fn materialize_weights(&self) -> Result<()> {
        for projection in [
            &self.img_in,
            &self.time_embed_l1,
            &self.time_embed_l2,
            &self.time_mod_proj,
            &self.txt_in_l1,
            &self.txt_in_l2,
            &self.final_linear,
        ] {
            projection.materialize_weights()?;
        }
        self.txt_in_norm.materialize_weights()?;
        self.text_fusion.materialize_weights()?;
        for block in &self.blocks {
            block.materialize_weights()?;
        }
        self.final_norm.materialize_weights()?;
        mlx_gen::exec_policy::materialize(&self.final_sstable)?;
        Ok(())
    }

    fn residual_projection_paths(&self) -> Vec<String> {
        let mut paths = self.adaptable_paths();
        paths.extend(
            [
                "img_in",
                "time_embed.linear_1",
                "time_embed.linear_2",
                "time_mod_proj",
                "txt_in.linear_1",
                "txt_in.linear_2",
                "text_fusion.projector",
                "final_layer.linear",
            ]
            .map(str::to_owned),
        );
        paths
    }

    /// Clear every forward-time residual while leaving the frozen base weights intact.
    pub fn clear_adapters(&mut self) {
        if let Some(stream) = self.block_stream.as_mut() {
            stream.clear_adapters();
        }
        for path in self.residual_projection_paths() {
            let parts: Vec<_> = path.split('.').collect();
            if let Some(linear) = self.adaptable_mut(&parts) {
                linear.clear_adapters();
            }
        }
    }
}

#[cfg(test)]
fn executable_test_weights() -> (Weights, Krea2Config) {
    let mut cfg = Krea2Config::turbo();
    cfg.hidden_size = 8;
    cfg.num_attention_heads = 1;
    cfg.num_kv_heads = 1;
    cfg.attention_head_dim = 8;
    cfg.num_layers = 2;
    cfg.intermediate_size = 16;
    cfg.axes_dims_rope = [2, 2, 4];
    cfg.timestep_embed_dim = 8;
    cfg.num_text_layers = 1;
    cfg.num_layerwise_text_blocks = 0;
    cfg.num_refiner_text_blocks = 0;
    cfg.text_hidden_dim = 8;
    cfg.text_intermediate_size = 16;
    cfg.text_num_attention_heads = 1;
    cfg.text_num_kv_heads = 1;

    let mut weights = Weights::empty();
    let values = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|index| (((index + seed) % 19) as f32 - 9.0) * 0.0075)
            .collect()
    };
    {
        let mut linear = |base: &str, out: i32, input: i32, bias: bool, seed: usize| {
            weights.insert(
                format!("{base}.weight"),
                Array::from_slice(&values((out * input) as usize, seed), &[out, input]),
            );
            if bias {
                weights.insert(
                    format!("{base}.bias"),
                    Array::from_slice(&values(out as usize, seed + 3), &[out]),
                );
            }
        };
        linear("img_in", 8, 64, true, 1);
        linear("time_embed.linear_1", 8, 8, true, 2);
        linear("time_embed.linear_2", 8, 8, true, 3);
        linear("time_mod_proj", 48, 8, true, 4);
        linear("txt_in.linear_1", 8, 8, true, 5);
        linear("txt_in.linear_2", 8, 8, true, 6);
        linear("final_layer.linear", 64, 8, true, 7);
        linear("text_fusion.projector", 1, 1, false, 8);
    }
    for key in ["txt_in.norm.weight", "final_layer.norm.weight"] {
        weights.insert(key, Array::from_slice(&[0.0_f32; 8], &[8]));
    }
    weights.insert(
        "final_layer.scale_shift_table",
        Array::from_slice(&values(16, 9), &[2, 8]),
    );

    for block in 0..cfg.num_layers {
        let prefix = format!("transformer_blocks.{block}");
        weights.insert(
            format!("{prefix}.scale_shift_table"),
            Array::from_slice(&values(48, 10 + block), &[6, 8]),
        );
        for key in ["norm1.weight", "norm2.weight"] {
            weights.insert(
                format!("{prefix}.{key}"),
                Array::from_slice(&[0.0_f32; 8], &[8]),
            );
        }
        for key in ["attn.norm_q.weight", "attn.norm_k.weight"] {
            weights.insert(
                format!("{prefix}.{key}"),
                Array::from_slice(&[0.0_f32; 8], &[8]),
            );
        }
        for (name, out, input, seed) in [
            ("attn.to_q", 8, 8, 20),
            ("attn.to_k", 8, 8, 21),
            ("attn.to_v", 8, 8, 22),
            ("attn.to_gate", 8, 8, 23),
            ("attn.to_out.0", 8, 8, 24),
            ("ff.gate", 16, 8, 25),
            ("ff.up", 16, 8, 26),
            ("ff.down", 8, 16, 27),
        ] {
            weights.insert(
                format!("{prefix}.{name}.weight"),
                Array::from_slice(&values((out * input) as usize, seed + block), &[out, input]),
            );
        }
    }

    (weights, cfg)
}

#[cfg(test)]
pub(crate) fn executable_test_fixture(
    materializations: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) -> Result<Krea2Transformer> {
    let (weights, cfg) = executable_test_weights();
    Ok(Krea2Transformer::from_weights(&weights, &cfg)?.with_test_block_stream(materializations))
}

#[cfg(test)]
fn run_paired_range<S, B>(
    mut states: (S, S),
    range: std::ops::Range<usize>,
    mut materialize: impl FnMut(usize) -> Result<B>,
    mut apply_positive: impl FnMut(&B, S) -> Result<S>,
    mut apply_negative: impl FnMut(&B, S) -> Result<S>,
) -> Result<(S, S)> {
    for index in range {
        let block = materialize(index)?;
        states.0 = apply_positive(&block, states.0)?;
        states.1 = apply_negative(&block, states.1)?;
    }
    Ok(states)
}

/// The embed/fuse preamble outputs shared by the dense and checkpointed forwards: the joint hidden
/// state, the timestep embedding `t`, the shared modulation `tvec`, the joint RoPE tables, and the
/// patchify/slice geometry the final layer needs.
///
/// `pub(crate)` (with `pub(crate)` fields) so the pose-control branch (sc-8465, [`crate::control`]) can
/// run the frozen block stack itself — injecting a residual before selected blocks — instead of the
/// straight-through [`Krea2Transformer::forward_prepared`] loop.
pub(crate) struct JointInputs {
    adapters: Option<Arc<[PhaseAdapterScale]>>,
    pub(crate) combined: Array,
    pub(crate) t: Array,
    pub(crate) tvec: Array,
    pub(crate) rcos: Array,
    pub(crate) rsin: Array,
    pub(crate) cap_len: i32,
    pub(crate) ht: i32,
    pub(crate) wt: i32,
    pub(crate) latent_ch: i32,
    pub(crate) p: i32,
}

/// The **step-invariant** conditioning built once per denoise ([`Krea2Transformer::prepare`]): the
/// fused + projected text stream (`ctx`), the joint RoPE tables, and the patchify/slice geometry.
/// None of it depends on the noise-latent values or the timestep, so it is reused across every step
/// (F-079).
#[derive(Clone)]
pub struct JointPrep {
    adapters: Option<Arc<[PhaseAdapterScale]>>,
    ctx: Array,
    rcos: Array,
    rsin: Array,
    cap_len: i32,
    ht: i32,
    wt: i32,
    latent_ch: i32,
    p: i32,
}

impl JointPrep {
    /// Arrays that must be evaluated before the conditioning scope can leave.
    pub(crate) fn conditioning_arrays(&self) -> [&Array; 3] {
        [&self.ctx, &self.rcos, &self.rsin]
    }
}

/// The **step-invariant** conditioning for a Kontext-style edit forward ([`Krea2Transformer::prepare_edit`]):
/// the fused text stream (`ctx`), the CLEAN in-context reference tokens (`ref_tokens`, `None` when there
/// are no references — then the edit forward reduces to plain text-to-image), the joint RoPE tables laid
/// out `[text ; refs ; target]`, the target patchify/slice geometry, and `ref_len` (how many reference
/// tokens precede the noise tokens, so [`Krea2Transformer::forward_prepared_edit`] can slice the target
/// tail). Reused across every denoise step (F-079).
pub struct EditPrep {
    ctx: Array,
    ref_tokens: Option<Array>,
    rcos: Array,
    rsin: Array,
    cap_len: i32,
    ht: i32,
    wt: i32,
    latent_ch: i32,
    p: i32,
    /// Reference tokens between the text and the target.
    ref_len: i32,
    ref_grids: Vec<(usize, usize)>,
}

/// LoRA/LoKr target routing for the Krea single-stream DiT (sc-7577 trainer / sc-7578 inference apply):
/// the per-block attention + FFN of the `transformer_blocks` and the `text_fusion` aggregator, plus the
/// global projections (`img_in`, `txt_in.linear_{1,2}`, `time_embed.linear_{1,2}`, `time_mod_proj`,
/// `final_layer.linear`). Adapter files address modules by their diffusers (trained-file) path; this
/// routes those paths to the module tree. The default training target set is the single-stream block
/// attention (`to_q`/`to_k`/`to_v`/`to_out.0`).
///
/// Both dialects resolve: the diffusers names our converter/trainer emit AND the native-mmdit names
/// ai-toolkit (ostris) keys its LoRAs to — `blocks`/`txtfusion`/`wq`…/`mlp` for the block stack
/// (sc-8185) and `first`/`tmlp.{0,2}`/`tproj.1`/`txtmlp.{1,3}`/`last.linear` for the global projections
/// (sc-14163). The turbo LoRA (epic 13879) targets the globals in the native dialect.
impl AdaptableHost for Krea2Transformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // `transformer_blocks` is the diffusers name our own converter/trainer emit; `blocks` is
            // the native Krea-2 checkpoint name that ai-toolkit (ostris) keys its LoRAs to (sc-8185).
            ["transformer_blocks" | "blocks", n, rest @ ..] => self
                .blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            // `text_fusion` (diffusers) ≡ `txtfusion` (native ai-toolkit) (sc-8185).
            ["text_fusion" | "txtfusion", rest @ ..] => self.text_fusion.adaptable_mut(rest),
            // The global/head/embed projections carry BOTH the diffusers names our converter/trainer
            // emit AND the native-mmdit names ai-toolkit (ostris) keys its LoRAs to — the
            // global-projection twin of the block/txtfusion aliases above (sc-14163, previously only
            // the block dialect was aliased). The native↔diffusers correspondence is this crate's own
            // `native_remap` map at the module-path level (i.e. minus the `.weight`/`.bias` leaf):
            // `first`→`img_in`, `tmlp.{0,2}`→`time_embed.linear_{1,2}`, `tproj.1`→`time_mod_proj`,
            // `txtmlp.{1,3}`→`txt_in.linear_{1,2}`, `last.linear`→`final_layer.linear`. The epic-13879
            // turbo LoRA targets these 7 in the native dialect (carrying both low-rank + `.diff_b`
            // deltas); without the aliases the strict apply cannot resolve them and fails the LoRA load.
            ["img_in"] | ["first"] => Some(&mut self.img_in),
            ["txt_in", "linear_1"] | ["txtmlp", "1"] => Some(&mut self.txt_in_l1),
            ["txt_in", "linear_2"] | ["txtmlp", "3"] => Some(&mut self.txt_in_l2),
            ["time_embed", "linear_1"] | ["tmlp", "0"] => Some(&mut self.time_embed_l1),
            ["time_embed", "linear_2"] | ["tmlp", "2"] => Some(&mut self.time_embed_l2),
            ["time_mod_proj"] | ["tproj", "1"] => Some(&mut self.time_mod_proj),
            ["final_layer", "linear"] | ["last", "linear"] => Some(&mut self.final_linear),
            _ => None,
        }
    }

    /// Enumerate the per-block adapter targets (single-stream `transformer_blocks` + the `text_fusion`
    /// aggregator). The global projections stay reachable via [`adaptable_mut`](Self::adaptable_mut)
    /// but are excluded here — they are not part of the default training surface, and the suffix-match
    /// the trainer applies (`to_q`/…) would not select them anyway.
    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            out.extend(prefixed_paths(&format!("transformer_blocks.{i}"), b));
        }
        out.extend(prefixed_paths("text_fusion", &self.text_fusion));
        out
    }
}

// ── Shared helpers ──────────────────────────────────────────────────────────────────────────

// The `{prefix}.{leaf}` key builder is the shared core helper (sc-27429).
pub(crate) use mlx_gen::weights::join;

/// Split `[b, L, ...]` at the sequence-axis (axis 1) boundary `at`, returning `[x[..at], x[at..]]` —
/// a contiguous split (`split_axis`), not an arange-gather (F-114). `at` must satisfy `0 ≤ at ≤ L`.
pub(crate) fn split_axis1(x: &Array, at: i32) -> Result<Vec<Array>> {
    Ok(x.split_axis(&[at], 1)?)
}

// F-078: the GQA kv-head expansion was open-coded identically here and in the two Qwen3-VL text
// encoders; re-export the shared `mlx_gen::nn::repeat_kv` (byte-identical `repeat_interleave` over
// the head axis, matching the reference's `enable_gqa`).
pub(crate) use mlx_gen::nn::repeat_kv;

/// Reference `temb`: `freqs = exp(−ln(1e4)·arange(half)/half)`, `args = (timestep·1e3)·freqs`,
/// `concat([cos, sin], −1)` (cos-first). `timestep`: `[b]` → `[b, 1, dim]` (a per-sample vector that
/// broadcasts over the sequence). Built in f32 (the reference upcasts).
fn temb(timestep: &Array, dim: i32) -> Result<Array> {
    let spec = mlx_gen::timestep::SinusoidSpec::flux_device().with_scale(1000.0);
    Ok(
        mlx_gen::timestep::timestep_sincos_with_spec(timestep, dim as usize, &spec)?
            .expand_dims(1)?,
    )
}

/// Reference `rearrange("b c (h ph) (w pw) -> b (h w) (c ph pw)")`: `[b, C, H, W] →
/// [b, (H/p)(W/p), C·p·p]` with **channel-major** patch flattening (NOT boogu's `(ph pw c)`).
fn patchify(latent: &Array, p: i32) -> Result<Array> {
    mlx_gen::patchify::patchify_2d(
        latent,
        p as usize,
        mlx_gen::patchify::PatchOrder::ChannelFirst,
    )
}

/// Inverse of [`patchify`] (`"b (h w) (c ph pw) -> b c (h ph) (w pw)"`): `[b, (h)(w), C·p·p] →
/// [b, C, h·p, w·p]`.
fn unpatchify(tokens: &Array, ht: i32, wt: i32, p: i32, c: i32) -> Result<Array> {
    mlx_gen::patchify::unpatchify_2d(
        tokens,
        ht as usize,
        wt as usize,
        p as usize,
        c as usize,
        mlx_gen::patchify::PatchOrder::ChannelFirst,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::nag::{NagBranch, NagOutput};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn assert_exact(left: &Array, right: &Array) {
        mlx_rs::transforms::eval([left, right]).unwrap();
        assert_eq!(left.as_slice::<f32>(), right.as_slice::<f32>());
    }

    #[test]
    fn nag_layout_labels_references_as_shared() {
        let edit = nag_layout(5, 8, 4, 3).unwrap();
        assert_eq!((edit.query_rows(), edit.key_rows()), (20, 20));
        assert_eq!(
            edit.outputs(),
            [
                (NagOutput::Positive, 0..13),
                (NagOutput::Guided, 13..17),
                (NagOutput::Negative, 17..20),
            ]
        );
        assert_eq!(edit.key_ranges(NagBranch::Positive), vec![0..17]);
        assert_eq!(edit.key_ranges(NagBranch::Negative), vec![5..20]);

        let plain = nag_layout(5, 0, 4, 3).unwrap();
        assert_eq!(plain.outputs()[1], (NagOutput::Guided, 5..9));
        assert_eq!(plain.key_ranges(NagBranch::Negative), vec![5..12]);
    }

    #[test]
    fn deferred_storage_plan_has_zero_resident_block_slots() {
        let cfg = Krea2Config::turbo();
        assert_eq!(resident_block_slots(&cfg, false), 0);
        assert_eq!(resident_block_slots(&cfg, true), cfg.num_layers);
    }

    #[derive(Clone, Debug, Default)]
    struct MockMultiphaseClone {
        cleared: bool,
    }

    fn write_lazy_lora_payload(path: &std::path::Path, value: f32) {
        let mut header = br#"{"a":{"dtype":"F32","shape":[8,2],"data_offsets":[0,64]},"b":{"dtype":"F32","shape":[2,8],"data_offsets":[64,128]}}"#.to_vec();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = Vec::with_capacity(8 + header.len() + 128);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        for _ in 0..32 {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn multiphase_replay_materializes_lora_before_the_prepared_pin_postcheck() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("phase-lora.safetensors");
        let replacement = dir.path().join("phase-lora-replacement.safetensors");
        write_lazy_lora_payload(&source, 0.25);
        write_lazy_lora_payload(&replacement, -0.75);
        let mut spec =
            mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir(dir.path().join("unused-base")))
                .with_adapters(vec![mlx_gen::AdapterSpec::new(
                    source.clone(),
                    1.0,
                    mlx_gen::AdapterKind::Lora,
                )]);
        spec.prepare_file_sources().unwrap();

        let result: mlx_gen::Result<MockMultiphaseClone> =
            spec.read_files_unchanged(spec.adapters.iter().map(|adapter| &adapter.path), || {
                clone_for_multiphase_with(
                    &MockMultiphaseClone::default(),
                    |phase| phase.cleared = true,
                    |phase| {
                        assert!(phase.cleared, "phase adapters must replay after clear");
                        let weights = Weights::from_file(&spec.adapters[0].path)?;
                        let adapter = Adapter::Lora {
                            a: weights.require("a")?.clone(),
                            b: weights.require("b")?.clone(),
                            scale: 1.0,
                        };
                        std::fs::rename(&replacement, &source)?;
                        adapter.materialize()
                    },
                )
            });
        let error = result.expect_err("A to B phase adapter replacement must invalidate its pin");
        match error {
            mlx_gen::Error::Unsupported(reason)
                if reason.starts_with("artifact seal mismatch after load: ") => {}
            mlx_gen::Error::Unsupported(reason) => {
                panic!("unexpected artifact-seal reason: {reason}")
            }
            other => panic!("expected a typed artifact-seal rejection, got: {other:?}"),
        }
    }

    #[test]
    #[ignore = "requires an accessible Apple Metal device to build the executable transformer fixture"]
    fn deferred_construction_retains_no_base_blocks() {
        let (weights, cfg) = executable_test_weights();
        let resident = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let source_blocks = resident.blocks.clone();
        assert_eq!(source_blocks.len(), cfg.num_layers);

        let materializations = Arc::new(AtomicUsize::new(0));
        let mut deferred = Krea2Transformer::from_weights_deferred(&weights, &cfg).unwrap();
        deferred.block_stream = Some(crate::residency::KreaBlockStream::for_test(
            cfg.clone(),
            source_blocks,
            Arc::clone(&materializations),
        ));

        assert_eq!(
            deferred.resident_block_count(),
            0,
            "the deferred constructor must not retain the uniform base block stack"
        );
        assert_eq!(deferred.num_blocks(), cfg.num_layers);
        assert!(
            deferred
                .block_window(None, &mlx_gen::CancelFlag::new())
                .unwrap()
                .is_some(),
            "a deferred model must never fall through to an empty resident traversal"
        );
        assert_eq!(
            materializations.load(Ordering::Relaxed),
            0,
            "construction must not materialize any streamed block"
        );
    }

    #[test]
    #[ignore = "requires an accessible Apple Metal device to serialize and reload adapter tensors"]
    fn deferred_adapter_proxy_is_dropped_and_replays_exact_block_lora() {
        let (weights, cfg) = executable_test_weights();
        let resident = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let materializations = Arc::new(AtomicUsize::new(0));
        let mut deferred = Krea2Transformer::from_weights_deferred(&weights, &cfg).unwrap();
        deferred.block_stream = Some(crate::residency::KreaBlockStream::for_test(
            cfg.clone(),
            resident.blocks.clone(),
            Arc::clone(&materializations),
        ));

        let dir = tempfile::tempdir().unwrap();
        let adapter_path = dir.path().join("block-lora.safetensors");
        let down = Array::from_slice(&[0.01_f32; 16], &[2, 8]);
        let up = Array::from_slice(&[0.02_f32; 16], &[8, 2]);
        Array::save_safetensors(
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    &down,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    &up,
                ),
            ],
            None,
            &adapter_path,
        )
        .unwrap();
        deferred
            .apply_adapters_strict(
                &[mlx_gen::AdapterSpec::new(
                    adapter_path,
                    1.0,
                    mlx_gen::AdapterKind::Lora,
                )],
                false,
            )
            .unwrap();
        assert_eq!(
            deferred.resident_block_count(),
            0,
            "adapter routing proxies must be dropped after their residuals are captured"
        );
        assert_eq!(materializations.load(Ordering::Relaxed), 0);

        let stream = deferred.block_stream.as_ref().unwrap();
        let mut empty = Weights::empty();
        let mut block0 = stream.materialize(&mut empty, 0).unwrap();
        assert_eq!(
            block0
                .adaptable_mut(&["attn", "to_q"])
                .unwrap()
                .adapters()
                .len(),
            1,
            "the exact block LoRA must be replayed on window materialization"
        );
        let mut block1 = stream.materialize(&mut empty, 1).unwrap();
        assert!(block1
            .adaptable_mut(&["attn", "to_q"])
            .unwrap()
            .adapters()
            .is_empty());
    }

    #[test]
    fn deferred_block_stream_preserves_ordered_lora_dora_fold_and_matches_resident() {
        let write_f32_st = |path: &std::path::Path, tensors: &[(&str, &[usize], &[f32])]| {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::new();
            for (name, shape, data) in tensors {
                let start = payload.len();
                for &v in *data {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                let end = payload.len();
                header.insert(
                    (*name).to_owned(),
                    serde_json::json!({
                        "dtype": "F32",
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
            let hb = serde_json::to_vec(&header).unwrap();
            let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(&hb);
            out.extend_from_slice(&payload);
            std::fs::write(path, out).unwrap();
        };

        let (weights, cfg) = executable_test_weights();
        let pristine = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let mut resident_ld = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let mut resident_dl = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let materializations = Arc::new(AtomicUsize::new(0));
        let mut deferred_ld = Krea2Transformer::from_weights_deferred(&weights, &cfg).unwrap();
        deferred_ld.block_stream = Some(crate::residency::KreaBlockStream::for_test(
            cfg.clone(),
            pristine.blocks.clone(),
            Arc::clone(&materializations),
        ));

        let dir = tempfile::tempdir().unwrap();
        let lora_path = dir.path().join("block-lora.safetensors");
        let dora_path = dir.path().join("block-dora.safetensors");
        // Non-uniform low-rank factors + non-unit DoRA magnitude so [LoRA, DoRA] != [DoRA, LoRA].
        let lora_a: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let lora_b: Vec<f32> = (0..16)
            .map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
            .collect();
        write_f32_st(
            &lora_path,
            &[
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    &[2, 8],
                    &lora_a,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    &[8, 2],
                    &lora_b,
                ),
            ],
        );
        let dora_a: Vec<f32> = (0..16).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect();
        let dora_b: Vec<f32> = (0..16).map(|i| ((i % 3) as f32 + 0.5) * 0.08).collect();
        let dora_mag: Vec<f32> = (0..8).map(|i| 1.5 + i as f32 * 0.25).collect();
        write_f32_st(
            &dora_path,
            &[
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    &[2, 8],
                    &dora_a,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    &[8, 2],
                    &dora_b,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_magnitude_vector",
                    &[8],
                    &dora_mag,
                ),
            ],
        );

        let stack_ld = [
            mlx_gen::AdapterSpec::new(lora_path.clone(), 0.75, mlx_gen::AdapterKind::Lora),
            mlx_gen::AdapterSpec::new(dora_path.clone(), 0.6, mlx_gen::AdapterKind::Lora),
        ];
        let stack_dl = [
            mlx_gen::AdapterSpec::new(dora_path, 0.6, mlx_gen::AdapterKind::Lora),
            mlx_gen::AdapterSpec::new(lora_path, 0.75, mlx_gen::AdapterKind::Lora),
        ];

        resident_ld.apply_adapters_strict(&stack_ld, false).unwrap();
        resident_dl.apply_adapters_strict(&stack_dl, false).unwrap();
        deferred_ld.apply_adapters_strict(&stack_ld, false).unwrap();

        assert_eq!(
            deferred_ld.resident_block_count(),
            0,
            "deferred proxies must be cleared after capturing ordered folds"
        );
        assert_eq!(materializations.load(Ordering::Relaxed), 0);

        let weight_vec = |block: &mut crate::transformer::block::SingleStreamBlock| -> Vec<f32> {
            let (w, _) = block
                .adaptable_mut(&["attn", "to_q"])
                .unwrap()
                .dense_weight()
                .unwrap();
            let w_f32 = w.as_dtype(mlx_rs::Dtype::Float32).unwrap();
            mlx_rs::transforms::eval([&w_f32]).unwrap();
            w_f32.as_slice::<f32>().to_vec()
        };

        let stream = deferred_ld.block_stream.as_ref().unwrap();
        let mut empty = Weights::empty();
        // Reopen block 0 twice across separate windows to prove replay is repeatable.
        let mut streamed_b0_win1 = stream.materialize(&mut empty, 0).unwrap();
        let mut streamed_b0_win2 = stream.materialize(&mut empty, 0).unwrap();
        let mut streamed_b1 = stream.materialize(&mut empty, 1).unwrap();
        assert_eq!(materializations.load(Ordering::Relaxed), 3);

        let mut pristine_b0 = pristine.blocks[0].clone();
        let mut pristine_b1 = pristine.blocks[1].clone();
        let got_win1 = weight_vec(&mut streamed_b0_win1);
        let got_win2 = weight_vec(&mut streamed_b0_win2);
        let exp_ld = weight_vec(&mut resident_ld.blocks[0]);
        let exp_dl = weight_vec(&mut resident_dl.blocks[0]);
        let base_b0 = weight_vec(&mut pristine_b0);
        let got_b1 = weight_vec(&mut streamed_b1);
        let base_b1 = weight_vec(&mut pristine_b1);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_diff(&got_win1, &exp_ld) < 1e-5,
            "streamed window 1 [LoRA, DoRA] must match resident bit-for-bit, max_diff={}",
            max_diff(&got_win1, &exp_ld)
        );
        assert!(
            max_diff(&got_win2, &exp_ld) < 1e-5,
            "streamed window 2 [LoRA, DoRA] must replay identically, max_diff={}",
            max_diff(&got_win2, &exp_ld)
        );
        assert!(
            max_diff(&got_win1, &base_b0) > 1e-2,
            "reopened streamed block 0 must not revert to pristine base weight"
        );
        assert!(
            max_diff(&exp_ld, &exp_dl) > 1e-3,
            "reversed [DoRA, LoRA] must diverge from [LoRA, DoRA] to prove order sensitivity"
        );
        assert!(
            max_diff(&got_b1, &base_b1) < 1e-6,
            "untargeted block 1 must remain identical to pristine base"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn actual_prepared_entrypoints_preserve_cfg_order_parity_and_materialization_counts() {
        let materializations = Arc::new(AtomicUsize::new(0));
        let transformer = executable_test_fixture(Arc::clone(&materializations)).unwrap();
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
        let positive = transformer
            .prepare(&positive_context, None, &latent)
            .unwrap();
        let negative = transformer
            .prepare(&negative_context, None, &latent)
            .unwrap();
        let expected_positive = transformer
            .forward_prepared_windowed(&latent, &timestep, &positive, None)
            .unwrap();
        let expected_negative = transformer
            .forward_prepared_windowed(&latent, &timestep, &negative, None)
            .unwrap();
        mlx_rs::transforms::eval([&expected_positive, &expected_negative]).unwrap();
        assert_ne!(
            expected_positive.as_slice::<f32>(),
            expected_negative.as_slice::<f32>(),
            "the fixture must distinguish positive and negative routing"
        );

        let (resident_positive, resident_negative) = transformer
            .forward_prepared_pair_windowed(&latent, &timestep, &positive, &negative, None)
            .unwrap();
        assert_exact(&resident_positive, &expected_positive);
        assert_exact(&resident_negative, &expected_negative);
        assert_eq!(materializations.load(Ordering::Relaxed), 0);

        let attention = mlx_gen::attention::AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(1, false),
        );
        let bounded_positive = transformer
            .forward_prepared_windowed_budgeted(&latent, &timestep, &positive, None, attention)
            .unwrap();
        mlx_rs::transforms::eval([&bounded_positive, &expected_positive]).unwrap();
        let expected = expected_positive.as_slice::<f32>();
        let bounded = bounded_positive.as_slice::<f32>();
        let peak = expected
            .iter()
            .fold(0.0_f32, |value, item| value.max(item.abs()))
            .max(1e-12);
        let delta = expected
            .iter()
            .zip(bounded)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max)
            / peak;
        assert!(
            delta <= 2e-3,
            "bounded Krea attention changed the prepared DiT output: peak-relative delta {delta:e}"
        );
        let cancelled = mlx_gen::CancelFlag::new();
        cancelled.cancel();
        let result = transformer.forward_prepared_windowed_budgeted(
            &latent,
            &timestep,
            &positive,
            None,
            attention.with_cancel(&cancelled),
        );
        assert!(
            matches!(result, Err(mlx_gen::Error::Canceled)),
            "a pre-cancelled bounded plan must cross a physical query-chunk boundary"
        );

        materializations.store(0, Ordering::Relaxed);
        let cancel = mlx_gen::CancelFlag::new();
        let window = transformer.block_window(Some(1), &cancel).unwrap();
        let (windowed_positive, windowed_negative) = transformer
            .forward_prepared_pair_windowed(&latent, &timestep, &positive, &negative, window)
            .unwrap();
        assert_exact(&windowed_positive, &expected_positive);
        assert_exact(&windowed_negative, &expected_negative);
        assert_eq!(
            materializations.load(Ordering::Relaxed),
            transformer.num_blocks(),
            "paired CFG must materialize each block once"
        );

        materializations.store(0, Ordering::Relaxed);
        let single = transformer
            .forward_prepared_windowed(&latent, &timestep, &positive, window)
            .unwrap();
        assert_exact(&single, &expected_positive);
        assert_eq!(
            materializations.load(Ordering::Relaxed),
            transformer.num_blocks(),
            "the non-CFG path must retain one traversal"
        );

        let reference = Array::from_slice(
            &(0..64)
                .map(|index| 0.15 - index as f32 * 0.004)
                .collect::<Vec<_>>(),
            &[1, 16, 2, 2],
        );
        let edit_positive = transformer
            .prepare_edit(
                &positive_context,
                None,
                &latent,
                std::slice::from_ref(&reference),
            )
            .unwrap();
        let edit_negative = transformer
            .prepare_edit(&negative_context, None, &latent, &[reference])
            .unwrap();
        let expected_edit_positive = transformer
            .forward_prepared_edit_windowed(&latent, &timestep, &edit_positive, None)
            .unwrap();
        let expected_edit_negative = transformer
            .forward_prepared_edit_windowed(&latent, &timestep, &edit_negative, None)
            .unwrap();
        let (resident_edit_positive, resident_edit_negative) = transformer
            .forward_prepared_edit_pair_windowed(
                &latent,
                &timestep,
                &edit_positive,
                &edit_negative,
                None,
            )
            .unwrap();
        assert_exact(&resident_edit_positive, &expected_edit_positive);
        assert_exact(&resident_edit_negative, &expected_edit_negative);

        materializations.store(0, Ordering::Relaxed);
        let (windowed_edit_positive, windowed_edit_negative) = transformer
            .forward_prepared_edit_pair_windowed(
                &latent,
                &timestep,
                &edit_positive,
                &edit_negative,
                window,
            )
            .unwrap();
        assert_exact(&windowed_edit_positive, &expected_edit_positive);
        assert_exact(&windowed_edit_negative, &expected_edit_negative);
        assert_eq!(
            materializations.load(Ordering::Relaxed),
            transformer.num_blocks()
        );

        materializations.store(0, Ordering::Relaxed);
        let single_edit = transformer
            .forward_prepared_edit_windowed(&latent, &timestep, &edit_positive, window)
            .unwrap();
        assert_exact(&single_edit, &expected_edit_positive);
        assert_eq!(
            materializations.load(Ordering::Relaxed),
            transformer.num_blocks()
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::actual_prepared_entrypoints_preserve_cfg_order_parity_and_materialization_counts");
    }

    #[test]
    fn paired_range_matches_two_legacy_states_and_materializes_each_block_once() {
        let blocks = [2_i32, 3, 5];
        let legacy_materializations = Cell::new(0usize);
        let legacy = |mut state: i32| {
            for block in blocks {
                legacy_materializations.set(legacy_materializations.get() + 1);
                state = state * block + 1;
            }
            state
        };
        let expected = (legacy(1), legacy(7));

        let paired_materializations = Cell::new(0usize);
        let actual = run_paired_range(
            (1_i32, 7_i32),
            0..blocks.len(),
            |index| {
                paired_materializations.set(paired_materializations.get() + 1);
                Ok(blocks[index])
            },
            |block, state| Ok(state * block + 1),
            |block, state| Ok(state * block + 1),
        )
        .unwrap();

        assert_eq!(
            actual, expected,
            "paired traversal must preserve both outputs"
        );
        assert_eq!(legacy_materializations.get(), blocks.len() * 2);
        assert_eq!(paired_materializations.get(), blocks.len());
    }

    #[test]
    fn paired_carry_preserves_typed_cancellation_at_window_boundaries() {
        let cancel = mlx_gen::CancelFlag::new();
        let opened = Cell::new(0usize);
        let materialized_blocks = Cell::new(0usize);
        let error = mlx_gen::block_residency::run_windowed(
            &mlx_gen::block_residency::BlockPlan::new(4, 2).unwrap(),
            &cancel,
            (0usize, 10usize),
            || {
                opened.set(opened.get() + 1);
                Ok(Weights::empty())
            },
            |states, _view, range| {
                run_paired_range(
                    states,
                    range,
                    |index| {
                        materialized_blocks.set(materialized_blocks.get() + 1);
                        Ok(index)
                    },
                    |block, state| Ok(state + block + 1),
                    |block, state| Ok(state + block + 1),
                )
            },
            |_| {
                cancel.cancel();
                Ok(())
            },
        )
        .unwrap_err();

        assert!(matches!(error, mlx_gen::Error::Canceled));
        assert_eq!(opened.get(), 1, "cancellation must prevent the next window");
        assert_eq!(materialized_blocks.get(), 2);
    }

    /// A dense `[out, in]` weight (+ its `[out]` bias) at `base` — values are irrelevant (these tests
    /// route by shape, never forward), so each global projection gets a distinct `out` we can match on.
    fn put_lin(w: &mut Weights, base: &str, out: i32, in_: i32) {
        w.insert(
            format!("{base}.weight"),
            Array::from_slice(&vec![0f32; (out * in_) as usize], &[out, in_]),
        );
        w.insert(
            format!("{base}.bias"),
            Array::from_slice(&vec![0f32; out as usize], &[out]),
        );
    }

    /// A minimal `Krea2Transformer` (zero single-stream + text-fusion blocks) whose seven global/head/
    /// embed projections have DISTINCT output dims, so `AdaptableLinear::base_shape()[0]` identifies
    /// exactly which projection a target path resolved to (the sc-8185 block-alias test's precedent,
    /// lifted to the transformer level).
    fn tiny_transformer() -> Krea2Transformer {
        let mut cfg = Krea2Config::turbo();
        cfg.num_attention_heads = 2;
        cfg.attention_head_dim = 4;
        cfg.axes_dims_rope = [1, 1, 2];
        cfg.hidden_size = 8;
        cfg.num_kv_heads = 1;
        cfg.num_layers = 0;
        cfg.num_layerwise_text_blocks = 0;
        cfg.num_refiner_text_blocks = 0;
        cfg.text_num_attention_heads = 2;
        cfg.text_hidden_dim = 8;
        cfg.timestep_embed_dim = 4;
        cfg.in_channels = 8;

        let mut w = Weights::empty();
        // Distinct out dims 101..=107, one per global projection.
        put_lin(&mut w, "img_in", 101, 8);
        put_lin(&mut w, "time_embed.linear_1", 102, 8);
        put_lin(&mut w, "time_embed.linear_2", 103, 8);
        put_lin(&mut w, "time_mod_proj", 104, 8);
        put_lin(&mut w, "txt_in.linear_1", 105, 8);
        put_lin(&mut w, "txt_in.linear_2", 106, 8);
        put_lin(&mut w, "final_layer.linear", 107, 8);
        // Norms + the text-fusion projector (no bias) + the final modulation table (reshapes to
        // `[1, 2, hidden]` = 16 elements) — the remaining fields `from_weights` requires.
        w.insert("txt_in.norm.weight", Array::from_slice(&[0f32; 8], &[8]));
        w.insert(
            "final_layer.norm.weight",
            Array::from_slice(&[0f32; 8], &[8]),
        );
        w.insert(
            "text_fusion.projector.weight",
            Array::from_slice(&[0f32; 12], &[1, 12]),
        );
        w.insert(
            "final_layer.scale_shift_table",
            Array::from_slice(&[0f32; 16], &[2, 8]),
        );

        Krea2Transformer::from_weights(&w, &cfg).unwrap()
    }

    /// sc-14163: the seven native-mmdit (ai-toolkit / ostris) GLOBAL-projection target paths the turbo
    /// LoRA (epic 13879) keys — `first`, `tmlp.0`/`tmlp.2`, `tproj.1`, `txtmlp.1`/`txtmlp.3`,
    /// `last.linear` — must now RESOLVE via `adaptable_mut` (they returned `None` before this fix, so the
    /// strict apply failed the whole LoRA), AND each must route to the SAME projection as its diffusers
    /// counterpart. Distinct output dims (101..=107) prove correct routing, not just a non-`None` match.
    #[test]
    fn adaptable_mut_resolves_native_global_projection_aliases() {
        // (diffusers path, native path, the projection's distinct out dim).
        let cases: [(&[&str], &[&str], i32); 7] = [
            (&["img_in"], &["first"], 101),
            (&["time_embed", "linear_1"], &["tmlp", "0"], 102),
            (&["time_embed", "linear_2"], &["tmlp", "2"], 103),
            (&["time_mod_proj"], &["tproj", "1"], 104),
            (&["txt_in", "linear_1"], &["txtmlp", "1"], 105),
            (&["txt_in", "linear_2"], &["txtmlp", "3"], 106),
            (&["final_layer", "linear"], &["last", "linear"], 107),
        ];
        for (diffusers, native, out) in cases {
            let mut t = tiny_transformer();
            // The diffusers name routes to the expected projection.
            assert_eq!(
                t.adaptable_mut(diffusers)
                    .unwrap_or_else(|| panic!("diffusers path {diffusers:?} must resolve"))
                    .base_shape()[0],
                out,
                "diffusers {diffusers:?} routed to the wrong projection"
            );
            // The native alias resolves (it did NOT before sc-14163) and routes to the SAME projection.
            assert_eq!(
                t.adaptable_mut(native)
                    .unwrap_or_else(|| panic!("native path {native:?} must resolve (sc-14163)"))
                    .base_shape()[0],
                out,
                "native {native:?} must route to the same projection as {diffusers:?}"
            );
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn phase_projector_and_sparse_adapters_match_independent_oracles() {
        use mlx_gen::gen_core::phase::ConditioningBranches;
        use mlx_gen::{AdapterKind, AdapterSpec, PinnedWeightsFile};

        let (weights, cfg) = executable_test_weights();
        let raw = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let projector_path = dir.path().join("projector.safetensors");
        let block_path = dir.path().join("block.safetensors");
        let projector_factor = Array::from_slice(&[1.0_f32], &[1, 1]);
        Array::save_safetensors(
            vec![
                ("text_fusion.projector.lora_A.weight", &projector_factor),
                ("text_fusion.projector.lora_B.weight", &projector_factor),
            ],
            None,
            &projector_path,
        )
        .unwrap();
        let down = Array::from_slice(&[0.6_f32, -0.4, 0.3, 0.1, 0.7, -0.5, 0.2, 0.8], &[1, 8]);
        let up = Array::from_slice(&[0.3_f32, 0.6, -0.8, 0.7, 0.1, 0.4, -0.2, 0.5], &[8, 1]);
        let alpha = Array::from_slice(&[0.5_f32], &[1]);
        Array::save_safetensors(
            vec![
                ("transformer_blocks.0.attn.to_v.lora_A.weight", &down),
                ("transformer_blocks.0.attn.to_v.lora_B.weight", &up),
                ("transformer_blocks.0.attn.to_v.alpha", &alpha),
            ],
            None,
            &block_path,
        )
        .unwrap();
        let specs = [
            AdapterSpec::new(projector_path, 0.5, AdapterKind::Lora),
            AdapterSpec::new(block_path, 0.25, AdapterKind::Lora),
        ];
        let sources = specs
            .iter()
            .map(|spec| {
                let pin = PinnedWeightsFile::pin(&spec.path).unwrap();
                (spec.path.clone(), PhaseAdapterSource::load(pin).unwrap())
            })
            .collect();
        let install_legacy = |specs: &[AdapterSpec]| {
            let mut model = raw.clone();
            model.apply_adapters_strict(specs, false).unwrap();
            model
        };
        // The resident model starts with active defaults, including the routable projector.
        let resident = install_legacy(&specs);
        let context = Array::from_slice(
            &(0..16)
                .map(|index| index as f32 * 0.025 - 0.2)
                .collect::<Vec<_>>(),
            &[1, 2, 1, 8],
        );
        let latent = Array::from_slice(
            &(0..64)
                .map(|index| index as f32 * 0.01 - 0.3)
                .collect::<Vec<_>>(),
            &[1, 16, 2, 2],
        );
        let timestep = Array::from_slice(&[0.37_f32], &[1]);
        let evaluate = |model: &Krea2Transformer, args: Option<&PhaseArguments>| {
            let prep = model
                .prepare_with_phase(
                    &context,
                    None,
                    &latent,
                    args.map(|args| Arc::from(args.adapters())),
                )
                .unwrap();
            let output = model.forward_prepared(&latent, &timestep, &prep).unwrap();
            mlx_rs::transforms::eval([&prep.ctx, &output]).unwrap();
            (prep.ctx, output)
        };
        let phase = |keys| PhaseArguments::new(keys, 1.0, ConditioningBranches::Positive);
        let bare = phase(vec![]);
        let block_only = phase(vec![PhaseAdapterScale::new(1, 0.625)]);
        let ordered = [
            PhaseAdapterScale::new(1, 0.625),
            PhaseAdapterScale::new(0, 0.75),
            PhaseAdapterScale::new(1, -0.375),
            PhaseAdapterScale::new(1, 0.625),
        ];
        let selected = phase(ordered.to_vec());
        let evaluate_phase = |args: &PhaseArguments| {
            let model = resident
                .clone_for_phase_adapters(&specs, &sources, [args])
                .unwrap();
            evaluate(&model, Some(args))
        };
        let expected = |order: &[PhaseAdapterScale]| {
            let phased: Vec<_> = order
                .iter()
                .map(|key| {
                    let mut spec = specs[key.slot()].clone();
                    spec.scale = key.scale();
                    spec
                })
                .collect();
            evaluate(&install_legacy(&phased), None)
        };
        let assert_pair = |actual: &(Array, Array), expected: &(Array, Array)| {
            assert_exact(&actual.0, &expected.0);
            assert_exact(&actual.1, &expected.1);
        };

        let raw_base = evaluate(&raw, None);
        assert_ne!(
            evaluate(&resident, None).0.as_slice::<f32>(),
            raw_base.0.as_slice::<f32>()
        );
        assert_pair(&evaluate_phase(&bare), &raw_base);

        let actual = evaluate_phase(&selected);
        assert_pair(&actual, &expected(&ordered));
        assert_ne!(actual.0.as_slice::<f32>(), raw_base.0.as_slice::<f32>());
        assert_ne!(actual.1.as_slice::<f32>(), raw_base.1.as_slice::<f32>());
        let without_repeat = expected(&ordered[..3]);
        assert_exact(&actual.0, &without_repeat.0);
        assert_ne!(
            actual.1.as_slice::<f32>(),
            without_repeat.1.as_slice::<f32>()
        );
        let mut with_default = ordered;
        with_default[2] = PhaseAdapterScale::new(1, specs[1].scale);
        assert_ne!(
            actual.1.as_slice::<f32>(),
            expected(&with_default).1.as_slice::<f32>()
        );

        // A cancelling pair makes the original left-to-right rounding observable on the projector.
        let mut cancelling = [
            PhaseAdapterScale::new(0, 1.0e8),
            PhaseAdapterScale::new(0, -1.0e8),
            PhaseAdapterScale::new(0, 0.75),
        ];
        let in_order = evaluate_phase(&phase(cancelling.to_vec()));
        assert_pair(&in_order, &expected(&cancelling));
        cancelling.rotate_right(1);
        let reordered = evaluate_phase(&phase(cancelling.to_vec()));
        assert_pair(&reordered, &expected(&cancelling));
        assert_ne!(in_order.0.as_slice::<f32>(), reordered.0.as_slice::<f32>());

        let sparse = evaluate_phase(&block_only);
        assert_pair(&sparse, &expected(block_only.adapters()));
        assert_exact(&sparse.0, &raw_base.0);
        assert_ne!(sparse.1.as_slice::<f32>(), raw_base.1.as_slice::<f32>());
        assert_pair(&evaluate_phase(&bare), &raw_base);
        assert_pair(&evaluate_phase(&selected), &actual);

        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::phase_projector_and_sparse_adapters_match_independent_oracles");
    }

    #[test]
    fn phase_bank_clears_the_routable_projector_even_outside_training_targets() {
        let (weights, cfg) = executable_test_weights();
        let mut dit = Krea2Transformer::from_weights(&weights, &cfg).unwrap();
        let path = ["text_fusion", "projector"];
        assert!(!dit
            .adaptable_paths()
            .iter()
            .any(|name| name == "text_fusion.projector"));
        assert!(dit
            .residual_projection_paths()
            .iter()
            .any(|name| name == "text_fusion.projector"));
        dit.adaptable_mut(&path).unwrap().push(Adapter::Lora {
            a: Array::from_slice(&[1.0f32], &[1, 1]),
            b: Array::from_slice(&[1.0f32], &[1, 1]),
            scale: 1.0,
        });
        assert!(dit.adaptable_mut(&path).unwrap().has_adapters());
        dit.clear_adapters();
        assert!(!dit.adaptable_mut(&path).unwrap().has_adapters());
    }

    /// Native aliases are exact. Unrelated paths must not resolve to an adaptable projection.
    #[test]
    fn adaptable_mut_rejects_unknown_native_global_path() {
        let mut t = tiny_transformer();
        assert!(t.adaptable_mut(&["tmlp", "1"]).is_none()); // `tmlp.1` is a GELU, not a Linear
        assert!(t.adaptable_mut(&["last", "norm"]).is_none()); // the final RMSNorm is not adaptable
        assert!(t.adaptable_mut(&["nope"]).is_none());
    }

    #[test]
    fn block_stack_layout_declares_krea_single_stream_group() {
        let layout =
            Krea2Transformer::block_stack_layout_for(Krea2Config::turbo().num_layers, true);
        layout.validate().expect("valid Krea 2 layout");
        assert_eq!(layout.architecture_id, "krea_2");
        assert_eq!(layout.groups.len(), 1);
        assert_eq!(layout.groups[0].kind, BlockGroupKind::SingleStream);
        assert_eq!(layout.groups[0].weight_prefix, "transformer_blocks.");
        assert!(layout.groups[0].supports_checkpoint);
        assert!(layout.groups[0].supports_perturbation);
        assert!(layout.is_streamable());
    }

    #[test]
    fn block_stack_krea_mlx_executes_stream_checkpoint_perturb_extra_kv_and_observe() {
        use mlx_gen::block_stack::{
            BlockObservationPolicy, BlockObservationTap, BlockPerturbationAction, ExtraKvPayload,
        };
        use mlx_gen::CancelFlag;

        struct MlxKreaContractHooks {
            events: Vec<String>,
            recomputes: usize,
        }

        impl BlockStackHooks<usize> for MlxKreaContractHooks {
            type ExtraKv = usize;

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn on_window_open(
                &mut self,
                _group_index: usize,
                range: std::ops::Range<usize>,
            ) -> mlx_gen::gen_core::Result<()> {
                self.events
                    .push(format!("open:{}..{}", range.start, range.end));
                Ok(())
            }

            fn on_window_evict(&mut self, _group_index: usize, range: std::ops::Range<usize>) {
                self.events
                    .push(format!("evict:{}..{}", range.start, range.end));
            }

            fn perturb(
                &mut self,
                _ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                policy_action
            }

            fn extra_kv(
                &mut self,
                _state: &usize,
                ctx: &BlockHookContext<'_>,
            ) -> mlx_gen::gen_core::Result<Option<ExtraKvPayload<usize>>> {
                Ok((ctx.local_index == 1).then(|| ExtraKvPayload::new(ctx.global_index, 12)))
            }

            fn checkpoint<F>(
                &mut self,
                state: usize,
                _ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> mlx_gen::gen_core::Result<usize>
            where
                F: FnMut(usize) -> mlx_gen::gen_core::Result<usize>,
            {
                let _ = run_block(state)?;
                self.recomputes += 1;
                run_block(state)
            }

            fn observe(
                &mut self,
                tap: BlockObservationTap<'_, usize>,
            ) -> mlx_gen::gen_core::Result<()> {
                self.events
                    .push(format!("observe:{}:{}", tap.ctx.local_index, tap.state));
                Ok(())
            }
        }

        let stack = MlxBlockStack::new(Krea2Transformer::block_stack_layout_for(4, true)).unwrap();
        let cfg = BlockStackConfig::windowed(2)
            .with_branch(BranchKind::Pag)
            .with_perturbation(BlockPerturbationPolicy::pag_layers(&[2], 8, BranchSet::PAG))
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![1]))
            .with_observation(BlockObservationPolicy::Layers(vec![0, 3]));
        let mut hooks = MlxKreaContractHooks {
            events: Vec::new(),
            recomputes: 0,
        };
        let mut perturbed_layers = Vec::new();
        let (out, diag) = stack
            .run_streamed_with_release(
                0,
                &cfg,
                &CancelFlag::default(),
                0usize,
                &mut hooks,
                || Ok(()),
                |_v, idx| Ok(idx + 1),
                |_| Ok(()),
                || {},
                |blk, state, kv, ctx| {
                    if ctx.perturbation.is_active() {
                        perturbed_layers.push(ctx.local_index);
                    }
                    Ok(state + *blk + kv.map_or(0, |p| p.payload))
                },
            )
            .unwrap();

        assert_eq!(out, 22); // (1+2+3+4) + 12 extra_kv
        assert_eq!(hooks.recomputes, 1);
        assert_eq!(perturbed_layers, vec![2]);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.evictions, 2);
        assert_eq!(diag.checkpoints_applied, 1);
        assert_eq!(diag.perturbations_applied, 1);
        assert_eq!(diag.extra_kv_injections, 1);
        assert_eq!(diag.observations_emitted, 2);
        assert!(hooks.events.contains(&"open:0..2".to_string()));
        assert!(hooks.events.contains(&"evict:2..4".to_string()));
        assert!(hooks.events.contains(&"observe:0:1".to_string()));
        assert!(hooks.events.contains(&"observe:3:22".to_string()));
    }

    #[test]
    fn block_stack_krea_mlx_perturbation_extracts_pag_prefix_for_resident_and_streamed_hooks() {
        use mlx_gen::CancelFlag;

        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::None).unwrap(),
            None
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::pag_prefix(42)).unwrap(),
            Some(42)
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::stg_bypass()).unwrap(),
            Some(0)
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::SkipSelfAttention).unwrap(),
            None
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::SkipBlock).unwrap(),
            None
        );
        assert!(
            krea_perturb_after_prefix(BlockPerturbationAction::pag_prefix(usize::MAX)).is_err()
        );

        struct DynamicPagHook;

        impl BlockStackHooks<usize> for DynamicPagHook {
            type ExtraKv = ();

            fn perturb(
                &mut self,
                ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                if ctx.local_index == 2 {
                    BlockPerturbationAction::pag_prefix(37)
                } else {
                    policy_action
                }
            }
        }

        let stack = MlxBlockStack::new(Krea2Transformer::block_stack_layout_for(4, true)).unwrap();
        let cfg = BlockStackConfig::resident_default()
            .with_branch(BranchKind::Pag)
            .with_perturbation(BlockPerturbationPolicy::pag_layers(
                &[1],
                19,
                BranchSet::PAG,
            ));

        let blocks = [0usize, 1, 2, 3];
        let mut resident_prefixes = Vec::new();
        let (_, resident_diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &CancelFlag::default(),
                0usize,
                &mut DynamicPagHook,
                |_blk, state, _kv, ctx| {
                    resident_prefixes.push(krea_perturb_after_prefix(ctx.perturbation)?);
                    Ok(state + 1)
                },
            )
            .unwrap();
        assert_eq!(resident_prefixes, vec![None, Some(19), Some(37), None]);
        assert_eq!(resident_diag.perturbations_applied, 2);

        let streamed_cfg = cfg.with_window(Some(2));
        let mut streamed_prefixes = Vec::new();
        let (_, streamed_diag) = stack
            .run_streamed_with_release(
                0,
                &streamed_cfg,
                &CancelFlag::default(),
                0usize,
                &mut DynamicPagHook,
                || Ok(()),
                |_view, idx| Ok(idx),
                |_| Ok(()),
                || {},
                |_blk, state, _kv, ctx| {
                    streamed_prefixes.push(krea_perturb_after_prefix(ctx.perturbation)?);
                    Ok(state + 1)
                },
            )
            .unwrap();
        assert_eq!(streamed_prefixes, vec![None, Some(19), Some(37), None]);
        assert_eq!(streamed_diag.perturbations_applied, 2);
    }

    /// SW-7436: runtime `quantize(4)` on a dense Krea directory records `runtime_quant_bits =
    /// Some(4)` and quantizes streamed blocks loaded from that dense directory before `cast_weights`.
    #[test]
    fn runtime_quantize_dense_dir_quantizes_streamed_block() {
        let mut cfg = Krea2Config::turbo();
        cfg.hidden_size = 64;
        cfg.num_attention_heads = 2;
        cfg.num_kv_heads = 2;
        cfg.attention_head_dim = 32;
        cfg.num_layers = 1;
        cfg.intermediate_size = 64;
        cfg.axes_dims_rope = [8, 12, 12];
        cfg.timestep_embed_dim = 64;
        cfg.num_text_layers = 1;
        cfg.num_layerwise_text_blocks = 0;
        cfg.num_refiner_text_blocks = 0;
        cfg.text_hidden_dim = 64;
        cfg.text_intermediate_size = 64;
        cfg.text_num_attention_heads = 2;
        cfg.text_num_kv_heads = 2;

        let mut named: Vec<(String, Array)> = Vec::new();
        fn push_lin(named: &mut Vec<(String, Array)>, base: &str, out: i32, inp: i32, bias: bool) {
            named.push((
                format!("{base}.weight"),
                Array::zeros::<f32>(&[out, inp]).unwrap(),
            ));
            if bias {
                named.push((format!("{base}.bias"), Array::zeros::<f32>(&[out]).unwrap()));
            }
        }
        push_lin(&mut named, "img_in", 64, 64, true);
        push_lin(&mut named, "time_embed.linear_1", 64, 64, true);
        push_lin(&mut named, "time_embed.linear_2", 64, 64, true);
        push_lin(&mut named, "time_mod_proj", 384, 64, true);
        push_lin(&mut named, "txt_in.linear_1", 64, 64, true);
        push_lin(&mut named, "txt_in.linear_2", 64, 64, true);
        push_lin(&mut named, "final_layer.linear", 64, 64, true);
        push_lin(&mut named, "text_fusion.projector", 1, 1, false);
        for key in ["txt_in.norm.weight", "final_layer.norm.weight"] {
            named.push((key.into(), Array::zeros::<f32>(&[64]).unwrap()));
        }
        named.push((
            "final_layer.scale_shift_table".into(),
            Array::zeros::<f32>(&[2, 64]).unwrap(),
        ));
        let prefix = "transformer_blocks.0";
        named.push((
            format!("{prefix}.scale_shift_table"),
            Array::zeros::<f32>(&[6, 64]).unwrap(),
        ));
        for key in ["norm1.weight", "norm2.weight"] {
            named.push((
                format!("{prefix}.{key}"),
                Array::zeros::<f32>(&[64]).unwrap(),
            ));
        }
        for key in ["attn.norm_q.weight", "attn.norm_k.weight"] {
            named.push((
                format!("{prefix}.{key}"),
                Array::zeros::<f32>(&[32]).unwrap(),
            ));
        }
        for name in [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_gate",
            "attn.to_out.0",
            "ff.gate",
            "ff.up",
            "ff.down",
        ] {
            push_lin(&mut named, &format!("{prefix}.{name}"), 64, 64, false);
        }

        let tmp = tempfile::tempdir().unwrap();
        let refs: Vec<(&str, &Array)> = named.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(refs, None, tmp.path().join("model.safetensors")).unwrap();

        let w = Weights::from_dir(tmp.path()).unwrap();
        let mut dit = Krea2Transformer::from_weights(&w, &cfg).unwrap();
        assert!(!dit.is_quantized());
        dit.quantize(4).unwrap();
        assert_eq!(dit.runtime_quant_bits, Some(4));
        assert!(dit.is_quantized());
        dit.cast_weights(Dtype::Float32).unwrap();
        assert_eq!(dit.release_resident_blocks(), 1);
        assert!(dit.is_quantized());

        let src = mlx_gen::train::block_swap::LazyBlockWeights::from_dir(tmp.path()).unwrap();
        let mut blk = dit.load_train_block(Some(&src), 0).unwrap();
        assert!(
            blk.is_quantized(),
            "streamed dense Krea block must be quantized when runtime_quant_bits = Some(4)"
        );
        assert_eq!(
            blk.adaptable_mut(&["attn", "to_q"])
                .unwrap()
                .compute_dtype(),
            Some(Dtype::Float32)
        );
    }
}
