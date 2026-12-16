//! FLUX.1 MMDiT transformer. Ports the fork's `flux_transformer` modules:
//! dual-stream joint blocks, single-stream blocks, FLUX RoPE, time/text/guidance embedding, and
//! output AdaLayerNorm.

use mlx_gen::adapters::loader::BflTarget;
use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{
    sdpa_budgeted_bhsd, AttentionOp, AttentionPlan, AttnInputs, AttnPerturbation, AttnPolicy,
    AttnScale,
};
use mlx_gen::block_stack::{
    BlockHookContext, BlockPerturbationPolicy, BlockPostResult, BlockStackConfig, BlockStackHooks,
    BlockStackLayout, BranchKind, BranchSet, ExtraKvPayload, MlxBlockStack, MlxPostBlockHook,
    NoopBlockHooks,
};
use mlx_gen::conditioning::{
    attend_decoupled_bhsd, ControlNetResidualInjector, ControlResidualSchedule,
    DecoupledExtraKvInjector, DecoupledKvPayload,
};
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::nn::{gelu_tanh, gelu_tanh_ffn_impl, silu};
use mlx_gen::weights::{join, Weights};
use mlx_gen::Result;
use mlx_rs::error::Exception;
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::nn::gelu;
use mlx_rs::ops::{add, concatenate_axis};
use mlx_rs::transforms::compile::{compile, compile_retained};
use mlx_rs::{Array, Dtype};
use std::cell::Cell;

use crate::config::FluxVariant;

const DIM: i32 = 3072;
pub(crate) const HEADS: i32 = 24;
pub(crate) const HEAD_DIM: i32 = 128;
const LN_EPS: f32 = 1e-6;
// QK-norm epsilon. The fork builds these as `nn.RMSNorm(128)` with MLX's *default* eps (1e-5) —
// NOT 1e-6 (which is the AdaLayerNorm's explicit LayerNorm eps). A 1e-6 here is a small uniform
// bias in every attention block that compounds across the 19 joint + 38 single blocks.
const RMS_EPS: f32 = 1e-5;

// sc-2963 compiled-glue toggle + the `modulate`/`gated`/`rope_rotate` helpers are hoisted into core
// (F-101) so FLUX.1/FLUX.2 share one implementation. Re-export the toggle as this crate's public API;
// the per-family dtype policy (FLUX.1 casts the modulate `1` to scale's dtype, sc-2787) is the
// `one_matches_scale = true` argument below. The tanh-GELU FFN glue (`gelu_ffn`) keeps its own
// retained handle and site name; its body is the shared `mlx_gen::nn::gelu_tanh_ffn_impl`.
use mlx_gen::nn::compile_glue;
pub use mlx_gen::nn::{set_compile_glue, CompileGlueGuard};

const SITE_GELU_FFN: &str = "flux::transformer::gelu_ffn";

thread_local! {
    static RETAINED_GELU_FFN: std::cell::RefCell<Option<mlx_gen::nn::RetainedUnary>> =
        const { std::cell::RefCell::new(None) };
}

fn retained_gelu_ffn(x: &Array) -> std::result::Result<Array, Exception> {
    mlx_gen::nn::prepare_retained_compilation_thread();
    RETAINED_GELU_FFN.with(|slot| {
        slot.borrow_mut()
            .get_or_insert_with(|| {
                mlx_gen::nn::RetainedUnary::new(compile_retained(gelu_tanh_ffn_impl, true))
            })
            .call(SITE_GELU_FFN, x)
    })
}

/// Exercise this crate's production retained handle once for the release memory audit.
#[doc(hidden)]
pub fn exercise_retained_compile_inventory(input: &Array) -> Result<()> {
    let output = retained_gelu_ffn(input)?;
    mlx_gen::exec_policy::materialize(&output)?;
    drop(output);
    Ok(())
}

/// adaLN affine `normed·(1+scale)+shift` — FLUX.1 casts the `1` to `scale`'s dtype (bf16-coarse,
/// sc-2787). Forwards to the shared [`mlx_gen::nn::modulate`].
fn modulate(normed: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    mlx_gen::nn::modulate(normed, scale, shift, true)
}

/// Gated residual `x + gate·y`. Forwards to the shared [`mlx_gen::nn::gated`].
fn gated(x: &Array, gate: &Array, y: &Array) -> Result<Array> {
    mlx_gen::nn::gated(x, gate, y)
}

/// The tanh-GELU FFN activation. Body mirrors [`mlx_gen::nn::gelu_tanh`] exactly (dtype-preserving,
/// f64-host `√(2/π)` — NOT mlx-rs's 1-ULP f32 const, sc-2779); when the sc-2963 glue toggle is on,
/// MLX fuses its ~8 elementwise ops into one kernel. Off ⇒ defers to the core `gelu_tanh`.
fn gelu_ffn(x: &Array) -> Result<Array> {
    if !compile_glue() {
        mlx_gen::diagnostics::record_fallback(SITE_GELU_FFN, "compiled_glue_disabled");
        return gelu_tanh(x);
    }
    if mlx_gen::nn::retained_compilation_requested() {
        Ok(retained_gelu_ffn(x)?)
    } else {
        mlx_gen::diagnostics::record_compile(
            SITE_GELU_FFN,
            mlx_gen::diagnostics::CompileDisposition::OneShot,
        );
        Ok(compile(gelu_tanh_ffn_impl, true)(x)?)
    }
}

pub struct FluxTransformerConfig {
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub supports_guidance: bool,
}

impl FluxTransformerConfig {
    pub fn for_variant(variant: FluxVariant) -> Self {
        Self {
            num_layers: 19,
            num_single_layers: 38,
            supports_guidance: variant.supports_guidance(),
        }
    }

    /// Declarative MMDiT [`BlockStackLayout`] for this FLUX.1 configuration (19 double + 38 single
    /// blocks for standard variants).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        BlockStackLayout::mmdit(
            "flux1",
            "transformer_blocks.",
            self.num_layers,
            "single_transformer_blocks.",
            self.num_single_layers,
            true,
        )
    }
}

/// A per-block additive residual injector for the FLUX DiT **image** stream — the generic seam the
/// PuLID-FLUX id cross-attn (sc-3072, `mlx-gen-pulid`) plugs into. Kept model-agnostic so this crate
/// carries no PuLID-specific code: the DiT just asks "is there a residual to add to the image tokens
/// after block N?" and the injector (which owns the id_embedding + cross-attn modules) answers.
///
/// `after_double` sees the image hidden stream directly; `after_single` sees the image-token tail of
/// the joint stream (the DiT slices it out and writes the residual back). Returning `None` (e.g. at a
/// non-injection block index, or when the id weight is 0) leaves the stream untouched.
pub trait DitImageInjector {
    /// Residual to add to the image stream after double block `block_idx`, or `None`.
    fn after_double(&self, block_idx: usize, img_hidden: &Array) -> Result<Option<Array>>;
    /// Cheap gate so the DiT skips the image-token slice on single blocks with no injection.
    fn injects_after_single(&self, block_idx: usize) -> bool;
    /// Residual to add to the image-token tail after single block `block_idx`, or `None`.
    fn after_single(&self, block_idx: usize, img_tokens: &Array) -> Result<Option<Array>>;

    /// Decoupled IP-Adapter cross-attention residual added to the image **attention output** of
    /// double block `block_idx` (before the block's `gate_msa`/FF), given the block's RMS-normed,
    /// **pre-RoPE** per-head image query `img_q` `[B, HEADS, img_seq, HEAD_DIM]`. Returns the residual
    /// `[B, img_seq, DIM]`, or `None`. Default `None`: this seam is the XLabs FLUX IP-Adapter
    /// (sc-3623); injectors like PuLID-FLUX that use only the post-block residuals above don't
    /// implement it, so the DiT skips the mid-attention image-query slice for them.
    fn double_block_ip(&self, _block_idx: usize, _img_q: &Array) -> Result<Option<Array>> {
        Ok(None)
    }

    /// Optional pre-projected decoupled cross-attention K/V hook delivered through
    /// [`BlockStackHooks::extra_kv`] (`SW-7008` / `COMP-5`). When `Some`, [`FluxTransformer`]
    /// injects IP-Adapter K/V through `MlxBlockStack`'s `extra_kv` seam rather than calling
    /// `double_block_ip` per block.
    fn double_block_extra_kv(&self) -> Result<Option<DecoupledExtraKvInjector>> {
        Ok(None)
    }
}

/// Source for double-block IP-Adapter decoupled cross-attention: either an `extra_kv` payload
/// delivered by [`DecoupledExtraKvInjector`] via [`BlockStackHooks::extra_kv`], or a legacy
/// per-block [`DitImageInjector::double_block_ip`] callback.
#[derive(Clone, Copy)]
enum DoubleBlockIp<'a> {
    ExtraKv(&'a DecoupledKvPayload),
    Injector(&'a dyn DitImageInjector, usize),
}

/// Composed `MlxBlockStack` hook for FLUX.1 double blocks: delivers IP-Adapter K/V through
/// `extra_kv` via [`DecoupledExtraKvInjector`] and applies post-block identity / ControlNet
/// residuals (`SW-7008` / `COMP-3` / `COMP-5`).
struct FluxDoubleBlockHooks<'a> {
    ip_kv: Option<DecoupledExtraKvInjector>,
    injector: Option<&'a dyn DitImageInjector>,
    scaled_control: Option<ControlNetResidualInjector>,
}

impl BlockStackHooks<(Array, Array)> for FluxDoubleBlockHooks<'_> {
    type ExtraKv = DecoupledKvPayload;

    #[inline]
    fn is_inert(&self) -> bool {
        self.ip_kv
            .as_ref()
            .is_none_or(DecoupledExtraKvInjector::is_inert)
            && self.injector.is_none()
            && self
                .scaled_control
                .as_ref()
                .is_none_or(ControlNetResidualInjector::is_inert)
    }

    fn extra_kv(
        &mut self,
        state: &(Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> mlx_gen::gen_core::Result<Option<ExtraKvPayload<Self::ExtraKv>>> {
        match &mut self.ip_kv {
            Some(ip_kv) => ip_kv.extra_kv(state, ctx),
            None => Ok(None),
        }
    }

    fn post_block(
        &mut self,
        (encoder, mut hidden): (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> mlx_gen::gen_core::Result<BlockPostResult<(Array, Array)>> {
        let i = ctx.local_index;
        hidden = inject_after_double(self.injector, i, hidden)
            .map_err(mlx_gen::gen_core::Error::from)?;
        if let Some(ctrl) = &self.scaled_control {
            hidden = ctrl
                .apply_to_hidden(i, hidden)
                .map_err(mlx_gen::gen_core::Error::from)?;
        }
        Ok(BlockPostResult::Continue((encoder, hidden)))
    }
}

pub struct FluxTransformer {
    x_embedder: AdaptableLinear,
    context_embedder: AdaptableLinear,
    time_text_embed: TimeTextEmbed,
    blocks: Vec<JointBlock>,
    single_blocks: Vec<SingleBlock>,
    norm_out: AdaLayerNormContinuous,
    proj_out: AdaptableLinear,
    pos_embed: FluxRope,
    block_stream: Option<crate::residency::FluxBlockStream>,
}

impl FluxTransformer {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &FluxTransformerConfig) -> Result<Self> {
        let p = |s: &str| join(prefix, s);
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(JointBlock::from_weights(
                w,
                &p(&format!("transformer_blocks.{i}")),
            )?);
        }
        let mut single_blocks = Vec::with_capacity(cfg.num_single_layers);
        for i in 0..cfg.num_single_layers {
            single_blocks.push(SingleBlock::from_weights(
                w,
                &p(&format!("single_transformer_blocks.{i}")),
            )?);
        }
        Ok(Self {
            x_embedder: linear_from(w, &p("x_embedder"), true)?,
            context_embedder: linear_from(w, &p("context_embedder"), true)?,
            time_text_embed: TimeTextEmbed::from_weights(
                w,
                &p("time_text_embed"),
                cfg.supports_guidance,
            )?,
            blocks,
            single_blocks,
            norm_out: AdaLayerNormContinuous::from_weights(w, &p("norm_out"))?,
            proj_out: linear_from(w, &p("proj_out"), true)?,
            pos_embed: FluxRope::new(),
            block_stream: None,
        })
    }

    /// Arm exact snapshot-backed reconstruction for both FLUX.1 block stacks. The caller must run
    /// [`Self::finalize_block_stream`] after all load-time transformations have completed.
    pub(crate) fn with_block_stream(
        mut self,
        inventory: crate::artifact_inventory::PackedArtifactInventory,
        quant_bits: Option<i32>,
    ) -> Self {
        self.block_stream = Some(crate::residency::FluxBlockStream::new(
            inventory,
            self.blocks.len(),
            self.single_blocks.len(),
            quant_bits,
        ));
        self
    }

    /// Evict both resident block stacks after the deferred stream has captured their exact shape.
    /// The global embedders, conditioning trunk, RoPE, norm, and output projection remain resident.
    pub(crate) fn finalize_block_stream(&mut self) -> Result<()> {
        let Some(stream) = self.block_stream.as_ref() else {
            return Ok(());
        };
        crate::residency::evict_resident_blocks(
            &mut self.blocks,
            &mut self.single_blocks,
            stream.joint_blocks(),
            stream.single_blocks(),
        )
    }

    pub(crate) fn resident_block_counts(&self) -> (usize, usize) {
        (self.blocks.len(), self.single_blocks.len())
    }

    pub(crate) fn block_window<'a>(
        &self,
        size: Option<usize>,
        cancel: &'a mlx_gen::CancelFlag,
        calibration_stream_fault: bool,
    ) -> Result<Option<crate::residency::FluxBlockWindow<'a>>> {
        let Some(size) = size else { return Ok(None) };
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "flux1: bounded transformer residency needs a verified packed stream".to_owned(),
            )
        })?;
        Ok(Some(crate::residency::FluxBlockWindow::new(
            stream.joint_blocks(),
            stream.single_blocks(),
            size,
            cancel,
            calibration_stream_fault,
        )?))
    }

    /// Number of base double (joint) blocks (FLUX.1 = 19). Drives the ControlNet residual injection
    /// interval `ceil(num_double_blocks / num_residuals)` in the control branch (sc-8238).
    pub fn num_double_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Declarative [`BlockStackLayout`] describing this transformer's joint (double) and single
    /// block stacks (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        let (double_count, single_count) = self
            .block_stream
            .as_ref()
            .map_or((self.blocks.len(), self.single_blocks.len()), |s| {
                (s.joint_blocks(), s.single_blocks())
            });
        BlockStackLayout::mmdit(
            "flux1",
            "transformer_blocks.",
            double_count,
            "single_transformer_blocks.",
            single_count,
            self.block_stream.is_some(),
        )
    }

    /// Quantize every transformer Linear to Q4/Q8 in place (group_size 64), matching the
    /// quantizable FLUX transformer leaves hit by the fork's generic `nn.quantize` predicate.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.x_embedder.quantize(bits, None)?;
        self.context_embedder.quantize(bits, None)?;
        self.time_text_embed.quantize(bits)?;
        for block in &mut self.blocks {
            block.quantize(bits)?;
        }
        for block in &mut self.single_blocks {
            block.quantize(bits)?;
        }
        self.norm_out.quantize(bits)?;
        self.proj_out.quantize(bits, None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
    ) -> Result<Array> {
        self.forward_injected(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            None,
        )
    }

    /// As [`Self::forward`], but with an optional per-block image-stream residual injector — the seam the
    /// PuLID-FLUX id cross-attn (sc-3072) hooks into. `injector = None` is byte-identical to
    /// [`Self::forward`] (it IS the same path), so the plain FLUX render carries zero overhead.
    ///
    /// The injector is consulted after every double block (the image stream `hidden`) and after the
    /// single blocks it opts into (the image-token tail of `joint = cat(encoder, hidden)`), matching
    /// the reference `flux/model.py` PuLID injection points (every 2nd double, every 4th single).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_injected(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
    ) -> Result<Array> {
        self.forward_injected_memory(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            injector,
            AttentionPlan::UNBOUNDED,
        )
    }

    /// Request-scoped bounded-attention variant used by the shared memory ladder.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_injected_memory(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_injected_memory_windowed(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            injector,
            attention,
            None,
        )
    }

    /// Clean-base request-scoped forward with optional independent joint/single block windows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_injected_memory_windowed(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
        attention: AttentionPlan<'_>,
        window: Option<crate::residency::FluxBlockWindow<'_>>,
    ) -> Result<Array> {
        self.forward_injected_memory_windowed_pag(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            injector,
            attention,
            window,
            None,
            None,
        )
    }

    /// Clean-base request-scoped forward with optional block windows and sorted PAG block indices.
    /// `nag` is the negative caption of active NAG, which refuses active PAG.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_injected_memory_windowed_pag(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
        attention: AttentionPlan<'_>,
        window: Option<crate::residency::FluxBlockWindow<'_>>,
        pag_layers: Option<&[u32]>,
        nag: Option<NegativeCaption<'_>>,
    ) -> Result<Array> {
        self.forward_inner(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            injector,
            None,
            attention,
            window,
            pag_layers,
            nag,
        )
    }

    /// As [`Self::forward_injected`], but ALSO threading the Fun-Controlnet-Union per-double-block residuals
    /// (sc-8238) — the Shakker FLUX.1-dev ControlNet-Union-Pro-2.0 path. `control = (residuals, scale)`
    /// is the (already-computed, pre-injection) control-branch output: one residual per control double
    /// block, added to the base **image** stream after base double block `i` at the diffusers interval
    /// `ceil(num_double_blocks / num_residuals)`, scaled by `scale`. With `control = None` this is
    /// byte-identical to [`Self::forward_injected`].
    ///
    /// Crucially this is **compose-ready** (constraint 2): the per-block `injector` seam (PuLID /
    /// XLabs IP-Adapter) is consulted at the SAME points it is in [`Self::forward_injected`], so a future
    /// epic can stack identity + control in one denoise (`injector = Some(..)` AND `control = Some(..)`).
    /// The control residual is added AFTER the injector's `after_double` residual, matching the
    /// diffusers FLUX ControlNet order (the controlnet sample is added to the post-block hidden state).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_control(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
        control: Option<(&[Array], f32)>,
    ) -> Result<Array> {
        self.forward_control_pag(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            injector,
            control,
            None,
            None,
        )
    }

    /// [`Self::forward_control`] with sorted PAG block indices, or the negative caption of active
    /// NAG (which refuses active PAG).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_control_pag(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
        control: Option<(&[Array], f32)>,
        pag_layers: Option<&[u32]>,
        nag: Option<NegativeCaption<'_>>,
    ) -> Result<Array> {
        self.forward_inner(
            hidden_states,
            prompt_embeds,
            pooled_prompt_embeds,
            sigma,
            guidance,
            width,
            height,
            injector,
            control,
            AttentionPlan::UNBOUNDED,
            None,
            pag_layers,
            nag,
        )
    }

    /// Shared body behind [`forward_injected`] and [`forward_control`]. `injector` is the per-block
    /// identity seam (PuLID/IP-Adapter); `control = (double_residuals, scale)` is the FLUX.1 ControlNet
    /// per-double-block residual injection. Both are independently optional — `injector = None,
    /// control = None` is byte-identical to the plain `forward`; `Some`/`Some` composes them.
    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
        injector: Option<&dyn DitImageInjector>,
        control: Option<(&[Array], f32)>,
        attention: AttentionPlan<'_>,
        window: Option<crate::residency::FluxBlockWindow<'_>>,
        pag_layers: Option<&[u32]>,
        nag: Option<NegativeCaption<'_>>,
    ) -> Result<Array> {
        if nag.is_some() && pag_layers.is_some_and(|layers| !layers.is_empty()) {
            return Err(mlx_gen::Error::Unsupported(
                "flux1: NAG cannot be combined with active PAG".to_owned(),
            ));
        }
        let hidden = self.x_embedder.forward(hidden_states)?;
        // The text stream carries both captions as `[positive, negative]`; pooled CLIP and the
        // timestep modulation below stay the positive prompt's.
        let text = match nag {
            Some(nag) => nag.pack_after(prompt_embeds)?,
            None => prompt_embeds.clone(),
        };
        let encoder = self.context_embedder.forward(&text)?;
        let text_embeddings = self.time_text_embed.forward(
            sigma * 1000.0,
            pooled_prompt_embeds,
            guidance * 1000.0,
        )?;
        let rows = JointRows {
            positive: prompt_embeds.shape()[1],
            image: hidden.shape()[1],
            negative: nag.map_or(0, |nag| nag.embeds.shape()[1]),
        };
        let rope =
            self.pos_embed
                .forward_rows(rows, (height / 16) as usize, (width / 16) as usize)?;
        let layout = nag.map(|_| rows.nag_layout()).transpose()?;
        let scaled_control = self.scale_control(control)?;
        let stage = BlockStage {
            text_embeddings: &text_embeddings,
            rope: &rope,
            injector,
            attention,
            pag_layers,
            txt_seq: rows.positive,
            rows,
            nag: layout.as_ref().zip(nag).map(|(layout, nag)| AttnNag {
                layout,
                config: nag.config,
            }),
        };

        let (encoder, hidden) = match window {
            None => self.joint_blocks_resident(&stage, encoder, hidden, scaled_control.as_ref())?,
            Some(window) => {
                if scaled_control.is_some() {
                    return Err(mlx_gen::Error::Unsupported(
                        "flux1: block streaming does not support control residual stacks"
                            .to_owned(),
                    ));
                }
                self.joint_blocks_streamed(&stage, window, encoder, hidden)?
            }
        };

        let txt_seq = rows.positive;
        let img_seq = hidden.shape()[1];
        let img_idx = Array::from_slice(
            &(txt_seq..txt_seq + img_seq).collect::<Vec<i32>>(),
            &[img_seq],
        );
        // Both gather indices are loop-invariant (txt_seq/img_seq are fixed), so hoist `txt_idx`
        // out of the single-block loop alongside `img_idx` (F-017) instead of rebuilding it per
        // injected block. Under NAG the text rows are both captions, in `[positive, negative]` order.
        let text_rows: Vec<i32> = (0..txt_seq)
            .chain(txt_seq + img_seq..txt_seq + img_seq + rows.negative)
            .collect();
        let txt_idx = Array::from_slice(&text_rows, &[text_rows.len() as i32]);
        let joint = rows.pack(&encoder, &hidden, 1)?;
        // The Shakker Union-Pro-2.0 checkpoint has 0 control SINGLE blocks, so there is no
        // single-stream control residual (diffusers `controlnet_single_block_samples = None`); the
        // single-block injector seam is the identity path, unchanged.
        let idx = (&img_idx, &txt_idx);
        let joint = match window {
            None => self.single_blocks_resident(&stage, joint, idx)?,
            Some(window) => self.single_blocks_streamed(&stage, window, joint, idx)?,
        };
        let hidden = joint.take_axis(&img_idx, 1)?;
        let hidden = self.norm_out.forward(&hidden, &text_embeddings)?;
        self.proj_out.forward(&hidden)
    }

    /// ControlNet residual injection interval (diffusers `FluxTransformer2DModel`):
    /// `interval = ceil(num_double_blocks / num_control_residuals)`, and after base double block `i`
    /// we add `controlnet_block_samples[i / interval]` (scaled) via the shared
    /// [`ControlNetResidualInjector`] (`SW-7008` / `COMP-5`). The Shakker Union-Pro-2.0 ships 6
    /// control double blocks → interval `ceil(19/6) = 4`. An empty residual slice is treated as "no
    /// control".
    fn scale_control(
        &self,
        control: Option<(&[Array], f32)>,
    ) -> Result<Option<ControlNetResidualInjector>> {
        let control = control.filter(|(res, _)| !res.is_empty());
        match control {
            Some((res, scale)) => {
                let num_double = self
                    .block_stream
                    .as_ref()
                    .map_or(self.blocks.len(), |st| st.joint_blocks());
                let schedule = ControlResidualSchedule::Interval {
                    num_blocks: num_double,
                    num_residuals: res.len(),
                };
                Ok(Some(ControlNetResidualInjector::pre_scale(
                    res, schedule, scale,
                )?))
            }
            None => Ok(None),
        }
    }

    /// The resident joint (double) blocks, with the per-block identity seam and the
    /// Fun-Controlnet-Union residual (sc-8238), executed through the shared [`MlxBlockStack`]
    /// driver (`SW-7007` / `COMP-3`) and [`ControlNetResidualInjector`] (`SW-7008` / `COMP-5`).
    fn joint_blocks_resident(
        &self,
        stage: &BlockStage<'_>,
        encoder: Array,
        hidden: Array,
        scaled_control: Option<&ControlNetResidualInjector>,
    ) -> Result<(Array, Array)> {
        if self.block_stream.is_some() && self.blocks.is_empty() {
            return Err(mlx_gen::Error::Unsupported(
                "flux1: a deferred transformer requires an explicit block window".to_owned(),
            ));
        }
        if self.blocks.is_empty() {
            return Ok((encoder, hidden));
        }
        let stack = if !self.single_blocks.is_empty() {
            MlxBlockStack::new(self.block_stack_layout())?
        } else {
            MlxBlockStack::new(BlockStackLayout::single_group(
                "flux1",
                mlx_gen::block_stack::BlockGroupLayout::new(
                    "double_blocks",
                    "transformer_blocks.",
                    mlx_gen::block_stack::BlockGroupKind::DoubleStream,
                    self.blocks.len(),
                )
                .with_streamable(self.block_stream.is_some())
                .with_perturbation(true),
            ))?
        };
        let config = stage.stack_config(None);
        let cancel = mlx_gen::CancelFlag::default();
        let has_active_control = scaled_control.is_some_and(|ctrl| !ctrl.is_inert());
        let (out, _) = if stage.injector.is_none() && !has_active_control {
            stack.run_resident(
                0,
                &self.blocks,
                &config,
                &cancel,
                (encoder, hidden),
                &mut NoopBlockHooks,
                |block, (encoder, hidden), _kv, ctx| {
                    block.forward_with_ip(
                        &hidden,
                        &encoder,
                        stage.text_embeddings,
                        stage.rope,
                        None,
                        stage.attention,
                        stage.rows,
                        stage.guidance(ctx.perturbation.is_active()),
                    )
                },
            )?
        } else if stage.injector.is_none() {
            let mut ctrl_hook = scaled_control
                .expect("checked has_active_control above")
                .clone();
            stack.run_resident(
                0,
                &self.blocks,
                &config,
                &cancel,
                (encoder, hidden),
                &mut ctrl_hook,
                |block, (encoder, hidden), _kv, ctx| {
                    block.forward_with_ip(
                        &hidden,
                        &encoder,
                        stage.text_embeddings,
                        stage.rope,
                        None,
                        stage.attention,
                        stage.rows,
                        stage.guidance(ctx.perturbation.is_active()),
                    )
                },
            )?
        } else {
            let ip_kv = stage
                .injector
                .and_then(|inj| inj.double_block_extra_kv().transpose())
                .transpose()?
                .filter(|kv| !kv.is_inert());
            let uses_extra_kv = ip_kv.is_some();
            let mut hook = FluxDoubleBlockHooks {
                ip_kv,
                injector: stage.injector,
                scaled_control: scaled_control.cloned(),
            };
            stack.run_resident(
                0,
                &self.blocks,
                &config,
                &cancel,
                (encoder, hidden),
                &mut hook,
                |block, (encoder, hidden), kv, ctx| {
                    let i = ctx.local_index;
                    let ip_source = match kv {
                        Some(payload) => Some(DoubleBlockIp::ExtraKv(&payload.payload)),
                        None if !uses_extra_kv => {
                            stage.injector.map(|inj| DoubleBlockIp::Injector(inj, i))
                        }
                        None => None,
                    };
                    block.forward_with_ip(
                        &hidden,
                        &encoder,
                        stage.text_embeddings,
                        stage.rope,
                        ip_source,
                        stage.attention,
                        stage.rows,
                        stage.guidance(ctx.perturbation.is_active()),
                    )
                },
            )?
        };
        Ok(out)
    }

    /// The joint (double) blocks streamed from the verified snapshot one window at a time via
    /// [`MlxBlockStack::run_streamed`].
    fn joint_blocks_streamed(
        &self,
        stage: &BlockStage<'_>,
        window: crate::residency::FluxBlockWindow<'_>,
        encoder: Array,
        hidden: Array,
    ) -> Result<(Array, Array)> {
        if !self.blocks.is_empty() || !self.single_blocks.is_empty() {
            return Err(mlx_gen::Error::Msg(
                "flux1: deferred transformer retained resident blocks".to_owned(),
            ));
        }
        let source = self.verified_block_stream()?;
        if window.joint.n_blocks() != source.joint_blocks()
            || window.single.n_blocks() != source.single_blocks()
        {
            return Err(mlx_gen::Error::Msg(
                "flux1: joint/single block plan depth mismatch".to_owned(),
            ));
        }
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let config = stage
            .stack_config(Some(window.joint.window()))
            .with_cancel_per_block(false);
        let active_joint_window = Cell::new((0usize, 0usize));
        let ip_kv = stage
            .injector
            .and_then(|inj| inj.double_block_extra_kv().transpose())
            .transpose()?
            .filter(|kv| !kv.is_inert());
        let uses_extra_kv = ip_kv.is_some();
        let mut hook = FluxDoubleBlockHooks {
            ip_kv,
            injector: stage.injector,
            scaled_control: None,
        };
        let result = stack
            .run_streamed(
                0,
                &config,
                window.cancel,
                (encoder, hidden),
                &mut hook,
                || source.open(),
                |view, i| {
                    let block = source.materialize_joint(view, i)?;
                    crate::residency::calibration_stream_fault(
                        window.calibration_stream_fault,
                        i,
                    )?;
                    Ok(block)
                },
                |(encoder, hidden)| {
                    let (start, end) = active_joint_window.get();
                    mlx_gen::exec_policy::materialize_all([encoder, hidden]).map_err(|error| {
                        mlx_gen::Error::Msg(format!(
                            "flux1 block stream: joint window {start}..{end} eval: {error}"
                        ))
                    })?;
                    source.verify_materialized_window()
                },
                |block, (encoder, hidden), kv, ctx| {
                    let (start, end) = ctx.window_range.unwrap_or((0, 0));
                    active_joint_window.set((start, end));
                    let i = ctx.local_index;
                    let ip_source = match kv {
                        Some(payload) => Some(DoubleBlockIp::ExtraKv(&payload.payload)),
                        None if !uses_extra_kv => {
                            stage.injector.map(|inj| DoubleBlockIp::Injector(inj, i))
                        }
                        None => None,
                    };
                    block
                        .forward_with_ip(
                            &hidden,
                            &encoder,
                            stage.text_embeddings,
                            stage.rope,
                            ip_source,
                            stage.attention,
                            stage.rows,
                            stage.guidance(ctx.perturbation.is_active()),
                        )
                        .map_err(|error| {
                            mlx_gen::Error::Msg(format!(
                                "flux1 block stream: joint window {start}..{end} block {i} forward: {error}"
                            ))
                        })
                },
            )
            .map(|(state, _)| state);
        // `run_streamed` has already released the active view and cleared MLX's allocator cache on
        // every success/error/cancel edge before this final integrity check.
        source.verify_materialized_window()?;
        result
    }

    /// The resident single-stream blocks over the joint `[txt, img]` sequence, executed through
    /// [`MlxBlockStack`].
    fn single_blocks_resident(
        &self,
        stage: &BlockStage<'_>,
        joint: Array,
        idx: (&Array, &Array),
    ) -> Result<Array> {
        if self.single_blocks.is_empty() {
            return Ok(joint);
        }
        let (stack, group_idx) = if !self.blocks.is_empty() {
            (MlxBlockStack::new(self.block_stack_layout())?, 1)
        } else {
            (
                MlxBlockStack::new(BlockStackLayout::single_group(
                    "flux1",
                    mlx_gen::block_stack::BlockGroupLayout::new(
                        "single_blocks",
                        "single_transformer_blocks.",
                        mlx_gen::block_stack::BlockGroupKind::SingleStream,
                        self.single_blocks.len(),
                    )
                    .with_streamable(self.block_stream.is_some())
                    .with_perturbation(true),
                ))?,
                0,
            )
        };
        let config = stage.stack_config(None);
        let cancel = mlx_gen::CancelFlag::default();
        let run_block = |block: &SingleBlock,
                         joint: Array,
                         _kv: Option<&mlx_gen::block_stack::ExtraKvPayload<()>>,
                         ctx: &mlx_gen::block_stack::BlockHookContext<'_>|
         -> Result<Array> {
            block.forward_pag(
                &joint,
                stage.text_embeddings,
                stage.rope,
                stage.attention,
                stage.guidance(ctx.perturbation.is_active()),
            )
        };
        let (out, _) = if stage.injector.is_none() {
            stack.run_resident(
                group_idx,
                &self.single_blocks,
                &config,
                &cancel,
                joint,
                &mut NoopBlockHooks,
                run_block,
            )?
        } else {
            let mut hook = MlxPostBlockHook::new(|joint: Array, ctx| {
                inject_after_single(stage.injector, ctx.local_index, joint, idx, stage.rows)
            });
            stack.run_resident(
                group_idx,
                &self.single_blocks,
                &config,
                &cancel,
                joint,
                &mut hook,
                run_block,
            )?
        };
        Ok(out)
    }

    /// The single-stream blocks streamed from the verified snapshot one window at a time via
    /// [`MlxBlockStack::run_streamed`].
    fn single_blocks_streamed(
        &self,
        stage: &BlockStage<'_>,
        window: crate::residency::FluxBlockWindow<'_>,
        joint: Array,
        idx: (&Array, &Array),
    ) -> Result<Array> {
        let source = self.verified_block_stream()?;
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let config = stage
            .stack_config(Some(window.single.window()))
            .with_cancel_per_block(false);
        let active_single_window = Cell::new((0usize, 0usize));
        let mut hook = MlxPostBlockHook::new(|joint: Array, ctx| {
            inject_after_single(stage.injector, ctx.local_index, joint, idx, stage.rows)
        });
        let result = stack
            .run_streamed(
                1,
                &config,
                window.cancel,
                joint,
                &mut hook,
                || source.open(),
                |view, i| source.materialize_single(view, i),
                |joint: &Array| {
                    let (start, end) = active_single_window.get();
                    mlx_gen::exec_policy::materialize(joint).map_err(|error| {
                        mlx_gen::Error::Msg(format!(
                            "flux1 block stream: single window {start}..{end} eval: {error}"
                        ))
                    })?;
                    source.verify_materialized_window()
                },
                |block, joint, _kv, ctx| {
                    let (start, end) = ctx.window_range.unwrap_or((0, 0));
                    active_single_window.set((start, end));
                    let i = ctx.local_index;
                    block
                        .forward_pag(
                            &joint,
                            stage.text_embeddings,
                            stage.rope,
                            stage.attention,
                            stage.guidance(ctx.perturbation.is_active()),
                        )
                        .map_err(|error| {
                            mlx_gen::Error::Msg(format!(
                                "flux1 block stream: single window {start}..{end} block {i} forward: {error}"
                            ))
                        })
                },
            )
            .map(|(state, _)| state);
        source.verify_materialized_window()?;
        result
    }

    /// The snapshot-backed block stream a windowed forward reads, or the typed refusal.
    fn verified_block_stream(&self) -> Result<&crate::residency::FluxBlockStream> {
        self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "flux1: no verified snapshot-backed block stream".to_owned(),
            )
        })
    }

    /// Bisection helper (sc-2345 parity): capture the embedding-stage and first-joint-block
    /// intermediates so the Rust transformer can be diffed against the fork golden stage-by-stage.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_capture(
        &self,
        hidden_states: &Array,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sigma: f32,
        guidance: f32,
        width: u32,
        height: u32,
    ) -> Result<Vec<(String, Array)>> {
        let mut out = Vec::new();
        let hidden = self.x_embedder.forward(hidden_states)?;
        let encoder = self.context_embedder.forward(prompt_embeds)?;
        let text_embeddings = self.time_text_embed.forward(
            sigma * 1000.0,
            pooled_prompt_embeds,
            guidance * 1000.0,
        )?;
        out.push(("hidden0".into(), hidden.clone()));
        out.push(("encoder0".into(), encoder.clone()));
        out.push(("text_embeddings0".into(), text_embeddings.clone()));
        let rope = self.pos_embed.forward(
            prompt_embeds.shape()[1] as usize,
            (height / 16) as usize,
            (width / 16) as usize,
        )?;
        let mut hidden = hidden;
        let mut encoder = encoder;
        // Capture block 0's output inside the loop (at i==0) rather than via a standalone pre-call
        // that recomputed it — the loop already runs every block from the embedder output (F-065).
        for (i, block) in self.blocks.iter().enumerate() {
            let (e, h) = block.forward(&hidden, &encoder, &text_embeddings, &rope)?;
            encoder = e;
            hidden = h;
            if i == 0 {
                out.push(("block0_encoder".into(), encoder.clone()));
                out.push(("block0_hidden".into(), hidden.clone()));
            }
        }
        out.push(("joint_hidden".into(), hidden.clone()));
        out.push(("encoder_joint".into(), encoder.clone()));

        let txt_seq = encoder.shape()[1];
        let img_seq = hidden.shape()[1];
        let mut joint = concatenate_axis(&[&encoder, &hidden], 1)?;
        for block in &self.single_blocks {
            joint = block.forward(&joint, &text_embeddings, &rope, AttentionPlan::UNBOUNDED)?;
        }
        let idx = Array::from_slice(
            &(txt_seq..txt_seq + img_seq).collect::<Vec<i32>>(),
            &[img_seq],
        );
        out.push(("single_img".into(), joint.take_axis(&idx, 1)?));
        Ok(out)
    }

    /// Stage-injection (sc-2345): run ONLY the single-block stack on externally supplied
    /// post-joint tensors, isolating it from upstream accumulation. Returns the img-token slice.
    #[doc(hidden)]
    pub fn debug_single_stack(
        &self,
        encoder: &Array,
        hidden: &Array,
        text_embeddings: &Array,
        latent_h: usize,
        latent_w: usize,
        num_blocks: usize,
    ) -> Result<Array> {
        let txt_seq = encoder.shape()[1];
        let img_seq = hidden.shape()[1];
        let rope = self
            .pos_embed
            .forward(txt_seq as usize, latent_h, latent_w)?;
        let mut joint = concatenate_axis(&[encoder, hidden], 1)?;
        let n = if num_blocks == 0 {
            self.single_blocks.len()
        } else {
            num_blocks
        };
        for block in self.single_blocks.iter().take(n) {
            joint = block.forward(&joint, text_embeddings, &rope, AttentionPlan::UNBOUNDED)?;
        }
        let idx = Array::from_slice(
            &(txt_seq..txt_seq + img_seq).collect::<Vec<i32>>(),
            &[img_seq],
        );
        Ok(joint.take_axis(&idx, 1)?)
    }

    /// Expose the RoPE cos/sin table for a given (txt_seq, latent_h, latent_w) — to diff against
    /// the fork's `EmbedND` output.
    #[doc(hidden)]
    pub fn debug_rope(
        &self,
        txt_seq: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<(Array, Array)> {
        let r = self.pos_embed.forward(txt_seq, latent_h, latent_w)?;
        Ok((r.cos, r.sin))
    }

    /// Decompose single block 0 into its sub-ops (norm / attn / ff) on injected joint output.
    #[doc(hidden)]
    pub fn debug_single_block0(
        &self,
        encoder: &Array,
        hidden: &Array,
        text_embeddings: &Array,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<Vec<(String, Array)>> {
        let txt_seq = encoder.shape()[1];
        let rope = self
            .pos_embed
            .forward(txt_seq as usize, latent_h, latent_w)?;
        let joint = concatenate_axis(&[encoder, hidden], 1)?;
        let b = &self.single_blocks[0];
        let (normed, _gate) = b.norm.forward_three(&joint, text_embeddings)?;
        let attn = b.attn.forward(&normed, &rope, AttentionPlan::UNBOUNDED)?;
        let ff = gelu_tanh(&b.proj_mlp.forward(&normed)?)?;
        Ok(vec![
            ("sb0_norm".into(), normed),
            ("sb0_attn".into(), attn),
            ("sb0_ff".into(), ff),
        ])
    }
}

pub(crate) struct TimeTextEmbed {
    timestep: MlpEmbedder,
    text: MlpEmbedder,
    guidance: Option<MlpEmbedder>,
}

impl TimeTextEmbed {
    pub(crate) fn from_weights(w: &Weights, prefix: &str, supports_guidance: bool) -> Result<Self> {
        Ok(Self {
            timestep: MlpEmbedder::from_weights(w, &join(prefix, "timestep_embedder"))?,
            text: MlpEmbedder::from_weights(w, &join(prefix, "text_embedder"))?,
            guidance: if supports_guidance {
                Some(MlpEmbedder::from_weights(
                    w,
                    &join(prefix, "guidance_embedder"),
                )?)
            } else {
                None
            },
        })
    }

    pub(crate) fn forward(&self, sigma_step: f32, pooled: &Array, guidance: f32) -> Result<Array> {
        // Match the fork's bf16 conditioning path (sc-2787). `time_step`/`guidance` are cast to the
        // model precision (bf16) BEFORE the sinusoidal `time_proj` (so they carry bf16 rounding —
        // `Transformer.compute_text_embeddings` does `.astype(config.precision)`); the pooled CLIP
        // embedding enters as bf16; and the summed conditioning is cast back to bf16
        // (`conditioning.astype(ModelConfig.precision)`). `time_proj` then upcasts to f32 for sin/cos,
        // exactly like the fork. The transformer's main residual stream stays f32 (fork latents +
        // prompt_embeds are f32), so only the modulation path is bf16.
        let bf16 = Dtype::Bfloat16;
        let t = Array::from_slice(&[sigma_step], &[1]).as_dtype(bf16)?;
        let mut out = self.timestep.forward(&time_proj(&t)?)?;
        if let Some(g) = &self.guidance {
            let gstep = Array::from_slice(&[guidance], &[1]).as_dtype(bf16)?;
            out = add(&out, &g.forward(&time_proj(&gstep)?)?)?;
        }
        out = add(&out, &self.text.forward(&pooled.as_dtype(bf16)?)?)?;
        Ok(out.as_dtype(bf16)?)
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.timestep.quantize(bits)?;
        self.text.quantize(bits)?;
        if let Some(guidance) = self.guidance.as_mut() {
            guidance.quantize(bits)?;
        }
        Ok(())
    }
}

struct MlpEmbedder {
    linear_1: AdaptableLinear,
    linear_2: AdaptableLinear,
}

impl MlpEmbedder {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear_1: linear_from(w, &join(prefix, "linear_1"), true)?,
            linear_2: linear_from(w, &join(prefix, "linear_2"), true)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        self.linear_2.forward(&silu(&self.linear_1.forward(x)?)?)
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.linear_1.quantize(bits, None)?;
        self.linear_2.quantize(bits, None)?;
        Ok(())
    }
}

pub(crate) struct JointBlock {
    norm1: AdaLayerNormZero,
    norm1_context: AdaLayerNormZero,
    attn: JointAttention,
    ff: FeedForward,
    ff_context: FeedForward,
}

impl JointBlock {
    pub(crate) fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm1: AdaLayerNormZero::from_weights(w, &join(prefix, "norm1"), 6)?,
            norm1_context: AdaLayerNormZero::from_weights(w, &join(prefix, "norm1_context"), 6)?,
            attn: JointAttention::from_weights(w, &join(prefix, "attn"))?,
            ff: FeedForward::from_weights(
                w,
                &join(prefix, "ff"),
                "net.0.proj",
                "net.2",
                Activation::Gelu,
            )?,
            ff_context: FeedForward::from_weights(
                w,
                &join(prefix, "ff_context"),
                "net.0.proj",
                "net.2",
                Activation::GeluApprox,
            )?,
        })
    }

    pub(crate) fn forward(
        &self,
        hidden: &Array,
        encoder: &Array,
        emb: &Array,
        rope: &RopeTable,
    ) -> Result<(Array, Array)> {
        self.forward_with_ip(
            hidden,
            encoder,
            emb,
            rope,
            None,
            AttentionPlan::UNBOUNDED,
            JointRows::plain(encoder.shape()[1], hidden.shape()[1]),
            JointGuidance::Ordinary,
        )
    }

    /// As [`forward`], but consulting the XLabs IP-Adapter image-query seam
    /// ([`DitImageInjector::double_block_ip`]) inside the joint attention. `ip = None` is identical
    /// to [`forward`].
    #[allow(clippy::too_many_arguments)]
    fn forward_with_ip(
        &self,
        hidden: &Array,
        encoder: &Array,
        emb: &Array,
        rope: &RopeTable,
        ip: Option<DoubleBlockIp<'_>>,
        plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> Result<(Array, Array)> {
        let (norm_hidden, gate_msa, shift_mlp, scale_mlp, gate_mlp) =
            self.norm1.forward_six(hidden, emb)?;
        let (norm_encoder, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp) =
            self.norm1_context.forward_six(encoder, emb)?;
        let (attn_hidden, attn_context, ip_residual) = self.attn.forward_with_ip(
            &norm_hidden,
            &norm_encoder,
            rope,
            ip,
            plan,
            rows,
            guidance,
        )?;
        let hidden = apply_norm_ff(
            hidden,
            &attn_hidden,
            &gate_msa,
            &shift_mlp,
            &scale_mlp,
            &gate_mlp,
            &self.ff,
        )?;
        // XLabs IP-Adapter: add the decoupled-cross-attention residual RAW (ungated) to the final
        // block output, after the FF residual — diffusers `hidden_states = hidden_states +
        // ip_attn_output` (transformer_flux.py:477). It bypasses `gate_msa` and the FF input.
        let hidden = match ip_residual {
            Some(r) => add(&hidden, &r.as_dtype(hidden.dtype())?)?,
            None => hidden,
        };
        let encoder = apply_norm_ff(
            encoder,
            &attn_context,
            &c_gate_msa,
            &c_shift_mlp,
            &c_scale_mlp,
            &c_gate_mlp,
            &self.ff_context,
        )?;
        Ok((encoder, hidden))
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.norm1.quantize(bits)?;
        self.norm1_context.quantize(bits)?;
        self.attn.quantize(bits)?;
        self.ff.quantize(bits)?;
        self.ff_context.quantize(bits)?;
        Ok(())
    }
}

pub(crate) struct SingleBlock {
    norm: AdaLayerNormZero,
    attn: SingleAttention,
    proj_mlp: AdaptableLinear,
    proj_out: AdaptableLinear,
}

impl SingleBlock {
    pub(crate) fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm: AdaLayerNormZero::from_weights(w, &join(prefix, "norm"), 3)?,
            attn: SingleAttention::from_weights(w, &join(prefix, "attn"))?,
            proj_mlp: linear_from(w, &join(prefix, "proj_mlp"), true)?,
            proj_out: linear_from(w, &join(prefix, "proj_out"), true)?,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        emb: &Array,
        rope: &RopeTable,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_pag(hidden, emb, rope, plan, JointGuidance::Ordinary)
    }

    fn forward_pag(
        &self,
        hidden: &Array,
        emb: &Array,
        rope: &RopeTable,
        plan: AttentionPlan<'_>,
        guidance: JointGuidance<'_>,
    ) -> Result<Array> {
        let residual = hidden;
        let (normed, gate) = self.norm.forward_three(hidden, emb)?;
        let attn = self.attn.forward_pag(&normed, rope, plan, guidance)?;
        let ff = gelu_ffn(&self.proj_mlp.forward(&normed)?)?;
        let out = concatenate_axis(&[&attn, &ff], 2)?;
        let proj = self.proj_out.forward(&out)?;
        gated(residual, &gate.expand_dims(1)?, &proj)
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.norm.quantize(bits)?;
        self.attn.quantize(bits)?;
        self.proj_mlp.quantize(bits, None)?;
        self.proj_out.quantize(bits, None)?;
        Ok(())
    }
}

struct JointAttention {
    to_q: AdaptableLinear,
    to_k: AdaptableLinear,
    to_v: AdaptableLinear,
    to_out: AdaptableLinear,
    add_q: AdaptableLinear,
    add_k: AdaptableLinear,
    add_v: AdaptableLinear,
    to_add_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    norm_added_q: Array,
    norm_added_k: Array,
}

impl JointAttention {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            to_q: linear_from(w, &join(prefix, "to_q"), true)?,
            to_k: linear_from(w, &join(prefix, "to_k"), true)?,
            to_v: linear_from(w, &join(prefix, "to_v"), true)?,
            to_out: linear_from(w, &join(prefix, "to_out.0"), true)?,
            add_q: linear_from(w, &join(prefix, "add_q_proj"), true)?,
            add_k: linear_from(w, &join(prefix, "add_k_proj"), true)?,
            add_v: linear_from(w, &join(prefix, "add_v_proj"), true)?,
            to_add_out: linear_from(w, &join(prefix, "to_add_out"), true)?,
            norm_q: w.require(&join(prefix, "norm_q.weight"))?.clone(),
            norm_k: w.require(&join(prefix, "norm_k.weight"))?.clone(),
            norm_added_q: w.require(&join(prefix, "norm_added_q.weight"))?.clone(),
            norm_added_k: w.require(&join(prefix, "norm_added_k.weight"))?.clone(),
        })
    }

    /// When `ip = Some((injector, block_idx))` computes the XLabs IP-Adapter
    /// decoupled-cross-attention residual for the image stream and returns it as the third tuple
    /// element (it is **not** folded into the image attention output here). The IP query is the
    /// image stream's **RMS-normed, pre-RoPE** query (`norm_q(to_q(img))`, before the text concat +
    /// RoPE) — matching diffusers' `FluxIPAdapterAttnProcessor` (`ip_query = query` captured
    /// *before* `apply_rotary_emb`; the position-less IP keys are attended by the un-rotated query).
    /// The caller adds the residual **raw (ungated), after the FF residual**, to the block output —
    /// diffusers' `hidden_states = hidden_states + ip_attn_output` (the IP term bypasses `gate_msa`
    /// and the FF input entirely). `ip = None` returns `None` and is byte-identical to the plain
    /// joint attention.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_ip(
        &self,
        hidden: &Array,
        encoder: &Array,
        rope: &RopeTable,
        ip: Option<DoubleBlockIp<'_>>,
        plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> Result<(Array, Array, Option<Array>)> {
        let (q, k, v) = process_qkv(
            hidden,
            &self.to_q,
            &self.to_k,
            &self.to_v,
            &self.norm_q,
            &self.norm_k,
        )?;
        // Pre-RoPE, pre-concat image query — diffusers' `ip_query` (captured before RoPE). Cloned
        // only when an IP injector is present (otherwise zero overhead).
        let ip_img_q = ip.map(|_| q.clone());
        let (eq, ek, ev) = process_qkv(
            encoder,
            &self.add_q,
            &self.add_k,
            &self.add_v,
            &self.norm_added_q,
            &self.norm_added_k,
        )?;
        let q = rows.pack(&eq, &q, 2)?;
        let k = rows.pack(&ek, &k, 2)?;
        let v = rows.pack(&ev, &v, 2)?;
        let (q, k) = apply_rope(&q, &k, rope)?;
        // `out` is `[txt ; img]` (`[positive ; img ; negative]` under NAG) along the sequence axis,
        // split by contiguous slices (F-111). `out_txt` is consumed by `to_add_out` below.
        let out = joint_attention(&q, &k, &v, plan, guidance)?;
        let (out_txt, out_img) = rows.unpack(&out, 1)?;
        let attn_img = self.to_out.forward(&out_img)?;
        // The IP residual is computed here but returned separately — the block adds it raw to the
        // final output (after gate_msa + FF), per diffusers. Folding it into `attn_img` (which is
        // then gated by `gate_msa` and fed into the FF input) would both suppress it where the gate
        // is small and distort the velocity, breaking resemblance + saturating true_cfg.
        let ip_residual = match ip {
            Some(DoubleBlockIp::ExtraKv(payload)) => {
                let img_q = ip_img_q
                    .as_ref()
                    .expect("ip_img_q captured when ip present");
                let dtype = img_q.dtype();
                let k = payload.k.as_dtype(dtype)?;
                let v = payload.v.as_dtype(dtype)?;
                Some(attend_decoupled_bhsd(
                    img_q,
                    &k,
                    &v,
                    (HEAD_DIM as f32).powf(-0.5),
                    payload.scale,
                    AttnPolicy::dense(),
                )?)
            }
            Some(DoubleBlockIp::Injector(inj, block_idx)) => inj.double_block_ip(
                block_idx,
                ip_img_q
                    .as_ref()
                    .expect("ip_img_q captured when ip present"),
            )?,
            None => None,
        };
        Ok((attn_img, self.to_add_out.forward(&out_txt)?, ip_residual))
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.to_q.quantize(bits, None)?;
        self.to_k.quantize(bits, None)?;
        self.to_v.quantize(bits, None)?;
        self.to_out.quantize(bits, None)?;
        self.add_q.quantize(bits, None)?;
        self.add_k.quantize(bits, None)?;
        self.add_v.quantize(bits, None)?;
        self.to_add_out.quantize(bits, None)?;
        Ok(())
    }
}

struct SingleAttention {
    to_q: AdaptableLinear,
    to_k: AdaptableLinear,
    to_v: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
}

impl SingleAttention {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            to_q: linear_from(w, &join(prefix, "to_q"), true)?,
            to_k: linear_from(w, &join(prefix, "to_k"), true)?,
            to_v: linear_from(w, &join(prefix, "to_v"), true)?,
            norm_q: w.require(&join(prefix, "norm_q.weight"))?.clone(),
            norm_k: w.require(&join(prefix, "norm_k.weight"))?.clone(),
        })
    }

    fn forward(&self, hidden: &Array, rope: &RopeTable, plan: AttentionPlan<'_>) -> Result<Array> {
        self.forward_pag(hidden, rope, plan, JointGuidance::Ordinary)
    }

    fn forward_pag(
        &self,
        hidden: &Array,
        rope: &RopeTable,
        plan: AttentionPlan<'_>,
        guidance: JointGuidance<'_>,
    ) -> Result<Array> {
        let (q, k, v) = process_qkv(
            hidden,
            &self.to_q,
            &self.to_k,
            &self.to_v,
            &self.norm_q,
            &self.norm_k,
        )?;
        let (q, k) = apply_rope(&q, &k, rope)?;
        joint_attention(&q, &k, &v, plan, guidance)
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.to_q.quantize(bits, None)?;
        self.to_k.quantize(bits, None)?;
        self.to_v.quantize(bits, None)?;
        Ok(())
    }
}

struct AdaLayerNormZero {
    inner: mlx_gen::adaln::AdaLayerNormZero,
    chunks: usize,
}

impl AdaLayerNormZero {
    fn from_weights(w: &Weights, prefix: &str, chunks: usize) -> Result<Self> {
        Ok(Self {
            inner: mlx_gen::adaln::AdaLayerNormZero::new(
                linear_from(w, &join(prefix, "linear"), true)?,
                LN_EPS,
            ),
            chunks,
        })
    }

    fn forward_six(
        &self,
        hidden: &Array,
        emb: &Array,
    ) -> Result<(Array, Array, Array, Array, Array)> {
        debug_assert_eq!(self.chunks, 6);
        self.inner.forward_six(hidden, emb)
    }

    fn forward_three(&self, hidden: &Array, emb: &Array) -> Result<(Array, Array)> {
        debug_assert_eq!(self.chunks, 3);
        self.inner.forward_three(hidden, emb)
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits, None)
    }

    fn linear_mut(&mut self) -> &mut AdaptableLinear {
        self.inner.linear_mut()
    }
}

struct AdaLayerNormContinuous {
    inner: mlx_gen::adaln::AdaLayerNormContinuous,
}

impl AdaLayerNormContinuous {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            inner: mlx_gen::adaln::AdaLayerNormContinuous::new(
                linear_from(w, &join(prefix, "linear"), false)?,
                LN_EPS,
            ),
        })
    }

    fn forward(&self, x: &Array, emb: &Array) -> Result<Array> {
        self.inner.forward(x, emb)
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits, None)
    }

    fn linear_mut(&mut self) -> &mut AdaptableLinear {
        self.inner.linear_mut()
    }
}

enum Activation {
    Gelu,
    GeluApprox,
}

struct FeedForward {
    linear1: AdaptableLinear,
    linear2: AdaptableLinear,
    activation: Activation,
}

impl FeedForward {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        in_name: &str,
        out_name: &str,
        activation: Activation,
    ) -> Result<Self> {
        Ok(Self {
            linear1: linear_from(w, &join(prefix, in_name), true)?,
            linear2: linear_from(w, &join(prefix, out_name), true)?,
            activation,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let x = self.linear1.forward(x)?;
        let x = match self.activation {
            // mlx-rs's exact `gelu` is itself `mx.compile`'d internally (`compiled_gelu`) — already
            // a single fused kernel, so the sc-2963 glue toggle leaves it alone.
            Activation::Gelu => gelu(x)?,
            // Dtype-preserving, golden-bit-exact tanh-GELU (sc-2779), replacing
            // `mlx_rs::nn::gelu_approximate` (1-ULP f32 `√(2/π)` + bf16→f32 promotion). sc-2963
            // fuses its ~8 ops into one kernel when the glue toggle is on.
            Activation::GeluApprox => gelu_ffn(&x)?,
        };
        self.linear2.forward(&x)
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.linear1.quantize(bits, None)?;
        self.linear2.quantize(bits, None)?;
        Ok(())
    }
}

pub(crate) struct FluxRope {
    theta: f32,
    axes_dim: [i32; 3],
}

pub(crate) struct RopeTable {
    pub(crate) cos: Array,
    pub(crate) sin: Array,
}

impl FluxRope {
    pub(crate) fn new() -> Self {
        Self {
            theta: 10000.0,
            axes_dim: [16, 56, 56],
        }
    }

    pub(crate) fn forward(
        &self,
        txt_seq: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<RopeTable> {
        self.forward_rows(JointRows::plain(txt_seq as i32, 0), latent_h, latent_w)
    }

    /// The table of `rows`: positive text, the `latent_h x latent_w` image, then negative text. Text
    /// rows of either caption sit at position 0 on every axis.
    pub(crate) fn forward_rows(
        &self,
        rows: JointRows,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<RopeTable> {
        let txt_seq = rows.positive.max(0) as usize;
        let total = (txt_seq + latent_h * latent_w + rows.negative.max(0) as usize) as i32;
        // Per-axis positions (the fork's `ids[..., i]`): axis 0 is all-zero; axis 1 = latent row (h),
        // axis 2 = latent col (w); text tokens sit at position 0 on every axis.
        let mut pos1 = vec![0f32; total as usize];
        let mut pos2 = vec![0f32; total as usize];
        for h in 0..latent_h {
            for w in 0..latent_w {
                let row = txt_seq + h * latent_w + w;
                pos1[row] = h as f32;
                pos2[row] = w as f32;
            }
        }
        // Build the [N,3] position ids (axis 0 = all-zero, axis 1 = h, axis 2 = w) and delegate to the
        // shared on-device sinusoid builder (F-015): `omega = 1/(theta**scale)`, `out = pos·omega`,
        // then `mx.cos`/`mx.sin`. Kept on-device (not host `libm`) — the ~4e-7 host trig gap is what the
        // chaotic 57-block stack amplifies into the only remaining transformer parity gap; the shared
        // builder uses the identical MLX op sequence so this stays bit-exact.
        let mut ids = vec![0f32; total as usize * 3];
        for (row, (&p1, &p2)) in pos1.iter().zip(pos2.iter()).enumerate() {
            ids[row * 3 + 1] = p1;
            ids[row * 3 + 2] = p2;
        }
        let ids = Array::from_slice(&ids, &[total, 3]);
        let (cos, sin) = mlx_gen::nn::rope_sincos_from_ids(&ids, &self.axes_dim, self.theta)?;
        Ok(RopeTable { cos, sin })
    }
}

fn process_qkv(
    x: &Array,
    q: &AdaptableLinear,
    k: &AdaptableLinear,
    v: &AdaptableLinear,
    norm_q: &Array,
    norm_k: &Array,
) -> Result<(Array, Array, Array)> {
    let b = x.shape()[0];
    let s = x.shape()[1];
    let q = q
        .forward(x)?
        .reshape(&[b, s, HEADS, HEAD_DIM])?
        .transpose_axes(&[0, 2, 1, 3])?;
    let k = k
        .forward(x)?
        .reshape(&[b, s, HEADS, HEAD_DIM])?
        .transpose_axes(&[0, 2, 1, 3])?;
    let v = v
        .forward(x)?
        .reshape(&[b, s, HEADS, HEAD_DIM])?
        .transpose_axes(&[0, 2, 1, 3])?;
    let q_dtype = q.dtype();
    let k_dtype = k.dtype();
    let q = rms_norm(&q.as_dtype(Dtype::Float32)?, norm_q, RMS_EPS)?.as_dtype(q_dtype)?;
    let k = rms_norm(&k.as_dtype(Dtype::Float32)?, norm_k, RMS_EPS)?.as_dtype(k_dtype)?;
    Ok((q, k, v))
}

fn attention(q: &Array, k: &Array, v: &Array, plan: AttentionPlan<'_>) -> Result<Array> {
    let b = q.shape()[0];
    let y = sdpa_budgeted_bhsd(q, k, v, (HEAD_DIM as f32).powf(-0.5), None, plan)?;
    Ok(y.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, -1, DIM])?)
}

/// How one FLUX.1 joint attention call treats its rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum JointGuidance<'a> {
    /// Ordinary joint attention.
    Ordinary,
    /// Perturbed-attention guidance through the shared op: the leading `text_rows` keep attention,
    /// the image rows after them take their own `V` ([`AttnPerturbation::PagPrefix`]).
    Pag { text_rows: i32 },
    /// Normalized attention guidance over `[positive text, image, negative text]` rows, as the
    /// layout declares them.
    Nag(AttnNag<'a>),
}

/// Joint attention over post-RoPE `[B, H, S, D]` rows, returning `[B, S, H*D]`.
pub(crate) fn joint_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    plan: AttentionPlan<'_>,
    guidance: JointGuidance<'_>,
) -> Result<Array> {
    let shared = || {
        AttnPolicy::dense()
            .with_plan(plan)
            .with_scale(AttnScale::Explicit((HEAD_DIM as f32).powf(-0.5)))
    };
    let out = match guidance {
        JointGuidance::Ordinary => return attention(q, k, v, plan),
        JointGuidance::Pag { text_rows } => AttentionOp::attend(
            AttnInputs::new(q, k, v),
            shared().with_perturbation(AttnPerturbation::PagPrefix {
                prefix_len: text_rows.max(0) as usize,
            }),
        )?,
        JointGuidance::Nag(nag) => {
            mlx_gen::nag::attend(AttnInputs::new(q, k, v).with_nag(nag), shared())?
        }
    };
    let b = q.shape()[0];
    Ok(out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, -1, DIM])?)
}

/// The rows of one joint FLUX.1 sequence: positive text, then the image, then the negative text NAG
/// appends. Without NAG the negative span is empty and the order is the stock `[text, image]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JointRows {
    /// Positive caption rows.
    pub(crate) positive: i32,
    /// Generated image rows.
    pub(crate) image: i32,
    /// Negative caption rows (0 without NAG).
    pub(crate) negative: i32,
}

impl JointRows {
    /// The stock `[text, image]` rows.
    pub(crate) const fn plain(text: i32, image: i32) -> Self {
        Self {
            positive: text,
            image,
            negative: 0,
        }
    }

    /// The NAG declaration of these rows. Pooled text and timestep modulation stay positive.
    pub(crate) fn nag_layout(self) -> Result<NagLayout> {
        Ok(NagLayout::joint([
            NagSpan::positive(self.positive.max(0) as usize),
            NagSpan::target(self.image.max(0) as usize),
            NagSpan::negative(self.negative.max(0) as usize),
        ])?)
    }

    /// `[text, image]` -> `[positive text, image, negative text]` along `axis`. The text stream keeps
    /// both captions as `[positive, negative]`.
    pub(crate) fn pack(self, text: &Array, image: &Array, axis: i32) -> Result<Array> {
        if self.negative == 0 {
            return Ok(concatenate_axis(&[text, image], axis)?);
        }
        let parts = text.split_axis(&[self.positive], axis)?;
        Ok(concatenate_axis(&[&parts[0], image, &parts[1]], axis)?)
    }

    /// Inverse of [`Self::pack`]: `(text, image)`.
    pub(crate) fn unpack(self, joint: &Array, axis: i32) -> Result<(Array, Array)> {
        if self.negative == 0 {
            let mut parts = joint.split_axis(&[self.positive], axis)?;
            let image = parts.swap_remove(1);
            return Ok((parts.swap_remove(0), image));
        }
        let parts = joint.split_axis(&[self.positive, self.positive + self.image], axis)?;
        let text = concatenate_axis(&[&parts[0], &parts[2]], axis)?;
        Ok((text, parts[1].clone()))
    }
}

/// The negative caption of active NAG for one FLUX.1 forward: its raw T5 rows `[1 | B, Ln, 4096]`.
#[derive(Clone, Copy, Debug)]
pub struct NegativeCaption<'a> {
    /// Raw negative T5 rows, projected with the positive caption.
    pub embeds: &'a Array,
    /// The request's NAG settings.
    pub config: &'a NagConfig,
}

impl NegativeCaption<'_> {
    /// `[positive, negative]` caption rows, the negative broadcast over the positive batch.
    fn pack_after(self, positive: &Array) -> Result<Array> {
        let shape = self.embeds.shape();
        let negative = if shape[0] == positive.shape()[0] {
            self.embeds.clone()
        } else {
            mlx_rs::ops::broadcast_to(self.embeds, &[positive.shape()[0], shape[1], shape[2]])?
        };
        Ok(concatenate_axis(
            &[positive, &negative.as_dtype(positive.dtype())?],
            1,
        )?)
    }
}

fn apply_rope(q: &Array, k: &Array, rope: &RopeTable) -> Result<(Array, Array)> {
    Ok((apply_rope_one(q, rope)?, apply_rope_one(k, rope)?))
}

/// Interleaved (adjacent-pair) RoPE over a head-major `[B, H, S, D]` stream, rotated in f32 and
/// left f32: the shared [`mlx_gen::qkv::apply_rope`] (SW-6140) — the same `nn::rope_rotate`
/// glue kernel over the same `[1, 1, S, D/2]` table broadcast this crate's private copy ran. The
/// stream is cast to f32 first (FLUX.1's rotation always runs, and stays, in f32), so the
/// `Promoted` policy is the identity on its output dtype.
fn apply_rope_one(x: &Array, rope: &RopeTable) -> Result<Array> {
    mlx_gen::qkv::apply_rope(
        &x.as_dtype(Dtype::Float32)?,
        mlx_gen::qkv::RopeTables::new(&rope.cos, &rope.sin),
        mlx_gen::qkv::RopeStyle::AdjacentPair,
        mlx_gen::qkv::RotationAxes::HeadMajor,
        None,
        mlx_gen::qkv::RopeDtype::Promoted,
    )
}

fn apply_norm_ff(
    hidden: &Array,
    attn: &Array,
    gate_msa: &Array,
    shift_mlp: &Array,
    scale_mlp: &Array,
    gate_mlp: &Array,
    ff: &FeedForward,
) -> Result<Array> {
    let hidden = gated(hidden, &gate_msa.expand_dims(1)?, attn)?;
    let norm = layer_norm(&hidden, None, None, LN_EPS)?;
    let norm = modulate(
        &norm,
        &scale_mlp.expand_dims(1)?,
        &shift_mlp.expand_dims(1)?,
    )?;
    let ff_out = ff.forward(&norm)?;
    gated(&hidden, &gate_mlp.expand_dims(1)?, &ff_out)
}

fn time_proj(time_steps: &Array) -> Result<Array> {
    // diffusers `_time_proj`: `dim=256` (half=128), `max_period=10000`, `downscale_freq_shift=0`,
    // `flip_sin_to_cos=True`. Delegates to the shared on-device builder (F-016) — bit-exact to the
    // prior open-coded form (identical MLX op sequence). The MLX-op exponent is load-bearing: the host
    // path differs by ~1e-7, flipping a bf16 conditioning ULP that the joint stack amplifies.
    mlx_gen::nn::timestep_sincos(time_steps, 256, 10000.0, 0.0)
}

/// Load `{prefix}` into an [`AdaptableLinear`], routed through [`mlx_gen::quant::lin`] so a
/// pre-quantized (packed) snapshot auto-detects via `{prefix}.scales` and loads packed with no dense
/// transient (sc-8669); a dense snapshot loads dense as before. Every transformer Linear is built
/// here, so this one edit covers the whole DiT.
pub(crate) fn linear_from(w: &Weights, prefix: &str, has_bias: bool) -> Result<AdaptableLinear> {
    mlx_gen::quant::lin(w, prefix, has_bias, mlx_gen::quant::DEFAULT_GROUP_SIZE)
}

/// ControlNet residual injection interval (diffusers `FluxTransformer2DModel`):
/// `interval = ceil(num_double_blocks / num_residuals)`. After base double block `i` the controlnet
/// residual `controlnet_block_samples[i / interval]` is added. For FLUX.1 (19 double blocks) and the
/// Shakker Union-Pro-2.0 (6 control residuals) this is `ceil(19/6) = 4` (sc-8238). `num_residuals = 0`
/// would never reach here (the caller filters an empty residual slice), so it is clamped to 1.
#[cfg(test)]
pub(crate) fn control_residual_interval(num_double_blocks: usize, num_residuals: usize) -> usize {
    num_double_blocks.div_ceil(num_residuals.max(1))
}

// ---- LoRA/LoKr adapter routing (sc-2657) ------------------------------------------------------
//
// The Rust analog of the fork's `FluxLoRAMapping`: map trained-file module paths to the crate's
// `AdaptableLinear` fields. Joint (`transformer_blocks`) and single (`single_transformer_blocks`) block
// linears — INCLUDING the adaLN modulation linears (`norm1.linear`, `norm1_context.linear`, single-block
// `norm.linear`), which `FluxLoRAMapping` targets and a real kohya FLUX LoRA carries
// (`*_mod_lin`/`modulation_lin`) — PLUS the top-level global projections: `x_embedder`,
// `context_embedder`, `proj_out`, `norm_out.linear`, and the three `time_text_embed.*_embedder.linear_{1,2}`.
// The fork's `FluxLoRAMapping` omits those globals, but the production few-step acceleration LoRAs (e.g.
// ByteDance Hyper-FLUX, PEFT/diffusers format) DO train them — so covering them makes the Rust strictly
// more capable than the fork, the same correctness-over-parity call as SDXL Complete coverage (sc-2671);
// under the strict no-silent-drop policy a Hyper-FLUX file would otherwise error on the unmatched global
// keys (sc-2908). The VAE + T5/CLIP text encoders are not adapter targets. `adaptable_mut` accepts the
// diffusers checkpoint spelling AND the fork's renamed `model_path` spelling where they differ
// (`ff.net.0.proj` ≡ `ff.linear1`, `to_out.0` ≡ `to_out`), since the fork's `possible_*_patterns` list
// both. Per-file LoKr/LoRA dispatch, prefix detection, kohya flattening, BFL fused→split, stacking, and
// the strict no-silent-drop policy are the shared core seam (sc-2534/2618/2743), exactly as Z-Image
// (sc-2602), Qwen (sc-2528), and FLUX.2 (sc-2646) use it.

impl AdaptableHost for FeedForward {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // diffusers checkpoint naming (`ff.net.0.proj`/`ff.net.2`) AND the fork's renamed
            // `linear1`/`linear2` `model_path` spelling both address these Linears (the fork lists both).
            ["net", "0", "proj"] | ["linear1"] => Some(&mut self.linear1),
            ["net", "2"] | ["linear2"] => Some(&mut self.linear2),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        // The diffusers spelling — what a kohya file flattening a diffusers checkpoint contains.
        ["net.0.proj", "net.2"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl AdaptableHost for JointAttention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        // Image stream `to_q/k/v`/`to_out.0`; text stream `add_{q,k,v}_proj` → `add_{q,k,v}` and
        // `to_add_out`. The fork accepts both the bare `to_out` and the HF `to_out.0` (diffusers wraps
        // the output projection in a `Sequential[Linear, Dropout]`); both address this Linear.
        match path {
            ["to_q"] => Some(&mut self.to_q),
            ["to_k"] => Some(&mut self.to_k),
            ["to_v"] => Some(&mut self.to_v),
            ["to_out"] | ["to_out", "0"] => Some(&mut self.to_out),
            ["add_q_proj"] => Some(&mut self.add_q),
            ["add_k_proj"] => Some(&mut self.add_k),
            ["add_v_proj"] => Some(&mut self.add_v),
            ["to_add_out"] => Some(&mut self.to_add_out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        [
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }
}

impl AdaptableHost for SingleAttention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["to_q"] => Some(&mut self.to_q),
            ["to_k"] => Some(&mut self.to_k),
            ["to_v"] => Some(&mut self.to_v),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["to_q", "to_k", "to_v"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl AdaptableHost for JointBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            ["ff", rest @ ..] => self.ff.adaptable_mut(rest),
            ["ff_context", rest @ ..] => self.ff_context.adaptable_mut(rest),
            ["norm1", "linear"] => Some(self.norm1.linear_mut()),
            ["norm1_context", "linear"] => Some(self.norm1_context.linear_mut()),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        out.extend(prefixed_paths("ff", &self.ff));
        out.extend(prefixed_paths("ff_context", &self.ff_context));
        out.push("norm1.linear".into());
        out.push("norm1_context.linear".into());
        out
    }
}

impl AdaptableHost for SingleBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            ["proj_mlp"] => Some(&mut self.proj_mlp),
            ["proj_out"] => Some(&mut self.proj_out),
            ["norm", "linear"] => Some(self.norm.linear_mut()),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        out.push("proj_mlp".into());
        out.push("proj_out".into());
        out.push("norm.linear".into());
        out
    }
}

impl AdaptableHost for MlpEmbedder {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["linear_1"] => Some(&mut self.linear_1),
            ["linear_2"] => Some(&mut self.linear_2),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["linear_1", "linear_2"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl AdaptableHost for TimeTextEmbed {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["timestep_embedder", rest @ ..] => self.timestep.adaptable_mut(rest),
            ["text_embedder", rest @ ..] => self.text.adaptable_mut(rest),
            // `guidance_embedder` exists only on dev (Hyper-FLUX is a dev LoRA); on schnell it is
            // absent, so a guidance_embedder key correctly fails to resolve.
            ["guidance_embedder", rest @ ..] => self.guidance.as_mut()?.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("timestep_embedder", &self.timestep);
        out.extend(prefixed_paths("text_embedder", &self.text));
        if let Some(g) = &self.guidance {
            out.extend(prefixed_paths("guidance_embedder", g));
        }
        out
    }
}

/// The per-forward inputs every joint / single block stage reads.
struct BlockStage<'a> {
    text_embeddings: &'a Array,
    rope: &'a RopeTable,
    injector: Option<&'a dyn DitImageInjector>,
    attention: AttentionPlan<'a>,
    pag_layers: Option<&'a [u32]>,
    txt_seq: i32,
    rows: JointRows,
    nag: Option<AttnNag<'a>>,
}

impl<'a> BlockStage<'a> {
    /// The attention of one block: NAG when bound, otherwise PAG when the stack perturbs the block.
    fn guidance(&self, perturb: bool) -> JointGuidance<'a> {
        match (self.nag, perturb) {
            (Some(nag), _) => JointGuidance::Nag(nag),
            (None, true) => JointGuidance::Pag {
                text_rows: self.txt_seq,
            },
            (None, false) => JointGuidance::Ordinary,
        }
    }

    fn stack_config(&self, window: Option<usize>) -> BlockStackConfig {
        let mut cfg = BlockStackConfig::resident_default().with_window(window);
        if let Some(layers) = self.pag_layers {
            if !layers.is_empty() {
                cfg = cfg.with_branch(BranchKind::Pag).with_perturbation(
                    BlockPerturbationPolicy::pag_layers(
                        layers,
                        self.txt_seq.max(0) as usize,
                        BranchSet::PAG,
                    ),
                );
            }
        }
        cfg
    }
}

/// The post-double-block residual seam (PuLID): `hidden + r` when the injector returns one.
fn inject_after_double(
    injector: Option<&dyn DitImageInjector>,
    i: usize,
    hidden: Array,
) -> Result<Array> {
    if let Some(inj) = injector {
        if let Some(r) = inj.after_double(i, &hidden)? {
            return Ok(add(&hidden, &r)?);
        }
    }
    Ok(hidden)
}

/// The post-single-block residual seam: the image rows of the joint sequence plus the injector's
/// residual, re-joined to the text rows.
fn inject_after_single(
    injector: Option<&dyn DitImageInjector>,
    i: usize,
    joint: Array,
    (img_idx, txt_idx): (&Array, &Array),
    rows: JointRows,
) -> Result<Array> {
    if let Some(inj) = injector {
        if inj.injects_after_single(i) {
            let img = joint.take_axis(img_idx, 1)?;
            if let Some(r) = inj.after_single(i, &img)? {
                let txt = joint.take_axis(txt_idx, 1)?;
                return rows.pack(&txt, &add(&img, &r)?, 1);
            }
        }
    }
    Ok(joint)
}

impl AdaptableHost for FluxTransformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["transformer_blocks", n, rest @ ..] => self
                .blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["single_transformer_blocks", n, rest @ ..] => self
                .single_blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            // Top-level global projections — fork-omitted but trained by PEFT acceleration LoRAs
            // (Hyper-FLUX), sc-2908. `norm_out` is the final adaLN-continuous modulation linear.
            ["x_embedder"] => Some(&mut self.x_embedder),
            ["context_embedder"] => Some(&mut self.context_embedder),
            ["proj_out"] => Some(&mut self.proj_out),
            ["norm_out", "linear"] => Some(self.norm_out.linear_mut()),
            ["time_text_embed", rest @ ..] => self.time_text_embed.adaptable_mut(rest),
            _ => None,
        }
    }

    /// kohya-reachable targets (sc-2618): the diffusers-named joint + single block linears (incl. the
    /// adaLN modulation linears) plus the top-level global projections (sc-2908). The fork's
    /// `FluxLoRAMapping` itself lists no diffusers-flattened
    /// `lora_unet_transformer_blocks_*` pattern (its kohya `lora_unet_` patterns are all the BFL fused
    /// form below), so this is the core's cross-family diffusers-flattened-kohya superset — proven
    /// generically by the core `kohya_equiv_to_peft_bit_exact` gate + the drift/collision tests, and
    /// consistent with Z-Image/Qwen/FLUX.2. A real FLUX kohya/ComfyUI file uses the BFL naming and is
    /// dispatched to [`bfl_targets`](Self::bfl_targets) first (precise), never here.
    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            out.extend(prefixed_paths(&format!("transformer_blocks.{i}"), b));
        }
        for (i, b) in self.single_blocks.iter().enumerate() {
            out.extend(prefixed_paths(&format!("single_transformer_blocks.{i}"), b));
        }
        // Top-level global projections (sc-2908): fork-omitted, trained by PEFT acceleration LoRAs.
        out.push("x_embedder".into());
        out.push("context_embedder".into());
        out.push("proj_out".into());
        out.push("norm_out.linear".into());
        out.extend(prefixed_paths("time_text_embed", &self.time_text_embed));
        out
    }

    /// BFL / ComfyUI fused→split targets (sc-2743), the Rust analog of the fork's
    /// `FluxLoRAMapping._get_bfl_{transformer,single_transformer}_block_targets`. Unlike FLUX.2, the
    /// fork's FLUX.1 BFL patterns use ONLY the kohya `lora_unet_<flat>` spelling (no `diffusion_model.`/
    /// `base_model.model.` BFL variants). Two fused→split shapes:
    /// - joint `double_blocks.{n}.{img,txt}_attn.qkv` → 3-way EQUAL split into `attn.to_q/to_k/to_v`
    ///   (img) / `add_{q,k,v}_proj` (txt), via `Chunk{n:3}` (up) / `ChunkIfDivisible{n:3}` (down).
    /// - single `single_blocks.{n}.linear1` → **4-way** split into `attn.to_q/to_k/to_v` + `proj_mlp`,
    ///   via `Dims{[q,k,v,mlp]}` (up) / `ChunkIfDivisible{n:4}` (down). The dims are config-derived
    ///   (`[DIM, DIM, DIM, 4·DIM]` = `[3072,3072,3072,12288]`), matching the fork `_split_qkv_mlp_*`.
    ///
    /// Everything else is a plain rename (no slice), including the adaLN modulation linears
    /// (`*_mod_lin`/`modulation_lin` → `norm1.linear`/`norm1_context.linear`/`norm.linear`). Byte-faithful
    /// to the fork `LoraTransforms` (guarded by tests). Full surface = 19×14 + 38×6 = 494 targets.
    fn bfl_targets(&self) -> Vec<BflTarget> {
        let table = mlx_gen::gen_core::adapter_routing::families::flux1_mlx_alias_table();
        mlx_gen::adapters::loader::bfl_targets_from_alias_table(
            &table,
            &[
                ("double_blocks", self.blocks.len()),
                ("single_blocks", self.single_blocks.len()),
            ],
            &[],
            &[],
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::adapters::loader::LoraRowSlice;
    use mlx_gen::adapters::{install_adapter, Adapter};
    use mlx_gen::runtime::{AdapterKind, AdapterSpec};
    use mlx_gen::testing::max_abs_diff;
    use mlx_rs::ops::array_eq;
    use std::collections::HashMap;
    use std::path::PathBuf;

    #[test]
    fn flux_rope_shapes_include_text_and_image_tokens() {
        let r = FluxRope::new().forward(5, 4, 3).unwrap();
        assert_eq!(r.cos.shape(), &[17, 64]);
        assert_eq!(r.sin.shape(), &[17, 64]);
    }

    // ---- sc-8238: FLUX.1 Fun-Controlnet-Union residual injection interval --------------------------

    #[test]
    fn control_residual_interval_matches_diffusers_ceil() {
        // FLUX.1 = 19 double blocks; Shakker Union-Pro-2.0 = 6 control residuals → ceil(19/6) = 4.
        assert_eq!(control_residual_interval(19, 6), 4);
        // The injected residual index `i / interval` for the 19 base blocks lands in [0, 5] (the 6
        // residuals) with the last group covering the tail — never out of range.
        let interval = control_residual_interval(19, 6);
        for i in 0..19usize {
            let idx = (i / interval).min(6 - 1);
            assert!(idx < 6, "block {i} -> residual {idx} out of range");
        }
        // Block 18 (last) maps to residual 18/4 = 4 (clamped within 6) — exercises the tail.
        assert_eq!((18usize / interval).min(5), 4);
        // Degenerate guards: a single residual covers all blocks; 0 residuals clamps to interval = N.
        assert_eq!(control_residual_interval(19, 1), 19);
        assert_eq!(control_residual_interval(19, 0), 19);
        // num_double_blocks accessor reports the canonical FLUX.1 count via a dummy transformer.
        assert_eq!(test_transformer(19, 38).num_double_blocks(), 19);
    }

    // ---- sc-2963: the compiled elementwise glue is bit-identical to the eager glue ---------------
    //
    // FLUX.1's transformer has a fixed inner dim (no tiny config) and no committed forward fixture,
    // so the compiled-vs-eager `max|Δ|=0` invariant is gated directly on the private glue helpers the
    // forward composes (`modulate` / `gated` / `gelu_ffn` / `rope_rotate`) at the production dtypes
    // (f32 main stream, bf16 modulation/gate conditioning, sc-2787). `mx.compile` must not perturb the
    // result. Run: `cargo test -p mlx-gen-flux --lib compiled_glue`.
    fn rnd(shape: &[i32], dt: mlx_rs::Dtype) -> Array {
        let k = mlx_rs::random::key(0).unwrap();
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&k)).unwrap();
        let x = if dt == mlx_rs::Dtype::Float32 {
            x
        } else {
            x.as_dtype(dt).unwrap()
        };
        mlx_rs::transforms::eval([&x]).unwrap();
        x
    }

    #[test]
    fn compiled_glue_bit_identical_to_eager() {
        use mlx_rs::Dtype::{Bfloat16, Float32};
        let d = 256i32; // narrower than the real DIM — bit-exactness is dim-independent
        let (b, s) = (2i32, 16i32);

        // modulate: f32 normed × bf16 (1+scale) + bf16 shift (the bf16-conditioning path).
        let normed = rnd(&[b, s, d], Float32);
        let scale = rnd(&[b, 1, d], Bfloat16);
        let shift = rnd(&[b, 1, d], Bfloat16);
        set_compile_glue(false);
        let e = modulate(&normed, &scale, &shift).unwrap();
        set_compile_glue(true);
        let c = modulate(&normed, &scale, &shift).unwrap();
        set_compile_glue(false);
        assert_eq!(max_abs_diff(&c, &e), 0.0, "modulate compiled vs eager");

        // gated: f32 x + (bf16 gate · f32 y).
        let x = rnd(&[b, s, d], Float32);
        let gate = rnd(&[b, 1, d], Bfloat16);
        let y = rnd(&[b, s, d], Float32);
        set_compile_glue(false);
        let e = gated(&x, &gate, &y).unwrap();
        set_compile_glue(true);
        let c = gated(&x, &gate, &y).unwrap();
        set_compile_glue(false);
        assert_eq!(max_abs_diff(&c, &e), 0.0, "gated compiled vs eager");

        // gelu_ffn: f32 FFN activation (the FLUX main-stream dtype). Eager branch defers to the core
        // `gelu_tanh`, so this also proves the compiled body matches the core op exactly.
        let h = rnd(&[b, s, 4 * d], Float32);
        set_compile_glue(false);
        let e = gelu_ffn(&h).unwrap();
        set_compile_glue(true);
        let c = gelu_ffn(&h).unwrap();
        set_compile_glue(false);
        // sc-12747: under MLX 0.32.0 the compiled tanh-GELU FFN rounds ~1 ULP-f32 differently from
        // eager (0-ULP on the prior 0.31.2 pin). This is the FLUX main-stream dtype (f32) with no
        // fp16/bf16 exact path, so it takes the shared re-baselined f32 tolerance.
        let rel = mlx_gen::nn::max_rel_diff(&c, &e);
        assert!(
            rel <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL,
            "gelu_ffn compiled vs eager: rel|Δ|={rel:e} exceeds {:e}",
            mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );

        // rope_rotate: f32 complex rotation (RoPE runs in f32).
        let half = 64i32;
        let real = rnd(&[b, HEADS, s, half], Float32);
        let imag = rnd(&[b, HEADS, s, half], Float32);
        let cos = rnd(&[1, 1, s, half], Float32);
        let sin = rnd(&[1, 1, s, half], Float32);
        set_compile_glue(false);
        let (e0, e1) = mlx_gen::nn::rope_rotate(&real, &imag, &cos, &sin).unwrap();
        set_compile_glue(true);
        let (c0, c1) = mlx_gen::nn::rope_rotate(&real, &imag, &cos, &sin).unwrap();
        set_compile_glue(false);
        assert_eq!(
            max_abs_diff(&c0, &e0),
            0.0,
            "rope_rotate real compiled vs eager"
        );
        assert_eq!(
            max_abs_diff(&c1, &e1),
            0.0,
            "rope_rotate imag compiled vs eager"
        );
    }

    // ---- sc-2657 adapter routing (FluxLoRAMapping → field translation) ------------------------

    fn dummy_lin() -> AdaptableLinear {
        AdaptableLinear::dense(Array::from_slice(&[0.0f32], &[1, 1]), None)
    }
    fn dummy_arr() -> Array {
        Array::from_slice(&[1.0f32], &[1])
    }
    fn ada_zero(chunks: usize) -> AdaLayerNormZero {
        AdaLayerNormZero {
            inner: mlx_gen::adaln::AdaLayerNormZero::new(dummy_lin(), LN_EPS),
            chunks,
        }
    }
    fn joint_attn() -> JointAttention {
        JointAttention {
            to_q: dummy_lin(),
            to_k: dummy_lin(),
            to_v: dummy_lin(),
            to_out: dummy_lin(),
            add_q: dummy_lin(),
            add_k: dummy_lin(),
            add_v: dummy_lin(),
            to_add_out: dummy_lin(),
            norm_q: dummy_arr(),
            norm_k: dummy_arr(),
            norm_added_q: dummy_arr(),
            norm_added_k: dummy_arr(),
        }
    }
    fn feed_forward() -> FeedForward {
        FeedForward {
            linear1: dummy_lin(),
            linear2: dummy_lin(),
            activation: Activation::Gelu,
        }
    }
    fn joint_block() -> JointBlock {
        JointBlock {
            norm1: ada_zero(6),
            norm1_context: ada_zero(6),
            attn: joint_attn(),
            ff: feed_forward(),
            ff_context: feed_forward(),
        }
    }
    fn single_block() -> SingleBlock {
        SingleBlock {
            norm: ada_zero(3),
            attn: SingleAttention {
                to_q: dummy_lin(),
                to_k: dummy_lin(),
                to_v: dummy_lin(),
                norm_q: dummy_arr(),
                norm_k: dummy_arr(),
            },
            proj_mlp: dummy_lin(),
            proj_out: dummy_lin(),
        }
    }
    fn mlp_embedder() -> MlpEmbedder {
        MlpEmbedder {
            linear_1: dummy_lin(),
            linear_2: dummy_lin(),
        }
    }
    /// A FLUX.1 transformer of dummy 1×1 linears with `n_double` joint + `n_single` single blocks —
    /// enough to exercise routing/BFL/kohya enumeration without weights (forward is never called).
    fn test_transformer(n_double: usize, n_single: usize) -> FluxTransformer {
        FluxTransformer {
            x_embedder: dummy_lin(),
            context_embedder: dummy_lin(),
            time_text_embed: TimeTextEmbed {
                timestep: mlp_embedder(),
                text: mlp_embedder(),
                guidance: Some(mlp_embedder()),
            },
            blocks: (0..n_double).map(|_| joint_block()).collect(),
            single_blocks: (0..n_single).map(|_| single_block()).collect(),
            norm_out: AdaLayerNormContinuous {
                inner: mlx_gen::adaln::AdaLayerNormContinuous::new(dummy_lin(), LN_EPS),
            },
            proj_out: dummy_lin(),
            pos_embed: FluxRope::new(),
            block_stream: None,
        }
    }

    fn resolves(host: &mut impl AdaptableHost, path: &str) -> bool {
        let segs: Vec<&str> = path.split('.').collect();
        // SC-18319 — reachability is a probe question.
        host.adaptable_facts(&segs).is_some()
    }

    /// The full fork `FluxLoRAMapping` surface — joint + single block linears INCLUDING the adaLN
    /// modulation linears (the diffusers AND fork-renamed spellings) — resolves; off-surface rejects.
    #[test]
    fn routing_covers_full_fork_surface() {
        let mut t = test_transformer(19, 38);
        let double = [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.net.0.proj", // diffusers spelling
            "ff.net.2",
            "ff.linear1", // fork model_path spelling (both resolve)
            "ff.linear2",
            "ff_context.net.0.proj",
            "ff_context.net.2",
            "norm1.linear",
            "norm1_context.linear",
        ];
        for i in [0usize, 9, 18] {
            for tgt in double {
                let p = format!("transformer_blocks.{i}.{tgt}");
                assert!(resolves(&mut t, &p), "expected {p} to resolve");
            }
        }
        let single = [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "proj_mlp",
            "proj_out",
            "norm.linear",
        ];
        for i in [0usize, 19, 37] {
            for tgt in single {
                let p = format!("single_transformer_blocks.{i}.{tgt}");
                assert!(resolves(&mut t, &p), "expected {p} to resolve");
            }
        }
        // sc-2908: the top-level global projections now resolve (fork-omitted, trained by PEFT
        // acceleration LoRAs like Hyper-FLUX). The file path uses the `*_embedder` spelling.
        for p in [
            "x_embedder",
            "context_embedder",
            "proj_out",
            "norm_out.linear",
            "time_text_embed.timestep_embedder.linear_1",
            "time_text_embed.timestep_embedder.linear_2",
            "time_text_embed.text_embedder.linear_1",
            "time_text_embed.text_embedder.linear_2",
            "time_text_embed.guidance_embedder.linear_1",
            "time_text_embed.guidance_embedder.linear_2",
        ] {
            assert!(
                resolves(&mut t, p),
                "expected global {p} to resolve (sc-2908)"
            );
        }
        for p in [
            "time_text_embed.timestep.linear_1", // internal field name, not the file's *_embedder
            "transformer_blocks.19.attn.to_q",   // out of range (19 joint blocks: 0..18)
            "single_transformer_blocks.38.proj_out", // out of range (38 single blocks: 0..37)
            "transformer_blocks.0.attn.add_q",   // internal field, not the file's add_q_proj
            "transformer_blocks.0.attn.qkv",     // fused name — FLUX.1 model is split
            "single_transformer_blocks.0.attn.to_out", // single attn has no separate output proj
        ] {
            assert!(!resolves(&mut t, p), "expected {p} NOT to resolve");
        }
    }

    /// `adaptable_paths()` (the kohya-reachable surface) drift guard: every enumerated path resolves,
    /// flattens to a collision-free stem, and the count matches the full surface — 19×14 + 38×6 = 494
    /// block linears + 10 top-level globals (x_embedder, context_embedder, proj_out, norm_out.linear,
    /// and the 3 `time_text_embed.*_embedder.linear_{1,2}` pairs), sc-2908.
    #[test]
    fn adaptable_paths_resolve_and_flatten_uniquely() {
        let t = test_transformer(19, 38);
        let paths = t.adaptable_paths();
        assert_eq!(
            paths.len(),
            19 * 14 + 38 * 6 + 10,
            "full kohya surface count (blocks + globals)"
        );
        let mut probe = test_transformer(19, 38);
        for p in &paths {
            assert!(
                resolves(&mut probe, p),
                "enumerated {p} does not resolve via adaptable_mut"
            );
        }
        let flat: std::collections::BTreeSet<String> =
            paths.iter().map(|p| p.replace('.', "_")).collect();
        assert_eq!(
            flat.len(),
            paths.len(),
            "two enumerated paths collide when flattened to a kohya stem"
        );
    }

    /// The full `bfl_targets()` surface (sc-2743): count = 494, every target resolves on the tree,
    /// target paths are unique, and the single-block `linear1` uses the 4-way `Dims` split while the
    /// double-block qkv uses the 3-way `Chunk`/`ChunkIfDivisible`.
    #[test]
    fn bfl_targets_full_surface() {
        let mut t = test_transformer(19, 38);
        let targets = t.bfl_targets();
        assert_eq!(targets.len(), 19 * 14 + 38 * 6, "full BFL surface count");
        let mut paths = std::collections::BTreeSet::new();
        for tg in &targets {
            assert!(paths.insert(tg.target_path.clone()), "duplicate BFL target");
            assert!(
                resolves(&mut t, &tg.target_path),
                "BFL target {} does not resolve",
                tg.target_path
            );
        }
        // Single-block to_q: 4-way Dims split with FLUX.1's [DIM,DIM,DIM,4·DIM] dims, index 0.
        let sq = targets
            .iter()
            .find(|tg| tg.target_path == "single_transformer_blocks.0.attn.to_q")
            .unwrap();
        match &sq.up_slice {
            Some(LoraRowSlice::Dims { dims, index }) => {
                assert_eq!(dims, &vec![DIM, DIM, DIM, 4 * DIM]);
                assert_eq!(*index, 0);
            }
            other => panic!("single to_q up_slice should be Dims, got {other:?}"),
        }
        // proj_mlp is the 4th (index 3) slice of the same fused linear1.
        let pm = targets
            .iter()
            .find(|tg| tg.target_path == "single_transformer_blocks.0.proj_mlp")
            .unwrap();
        assert!(matches!(
            &pm.up_slice,
            Some(LoraRowSlice::Dims { index: 3, .. })
        ));
        // Double-block img qkv → to_k: 3-way Chunk (up) / ChunkIfDivisible (down), index 1.
        let dk = targets
            .iter()
            .find(|tg| tg.target_path == "transformer_blocks.0.attn.to_k")
            .unwrap();
        assert!(matches!(
            &dk.up_slice,
            Some(LoraRowSlice::Chunk { n: 3, index: 1 })
        ));
        assert!(matches!(
            &dk.down_slice,
            Some(LoraRowSlice::ChunkIfDivisible { n: 3, index: 1 })
        ));
    }

    fn scratch_file(tmp: &tempfile::TempDir, name: &str) -> PathBuf {
        // Per-process scratch dir — a fixed `$TMPDIR` name races a second concurrent `cargo test`.
        let dir = tmp.path().join("mlx_gen_flux_adapter_test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn lora_ab(adapters: &[Adapter]) -> (Array, Array) {
        match adapters {
            [Adapter::Lora { a, b, .. }] => (a.clone(), b.clone()),
            _ => panic!("expected exactly one LoRA adapter, got {}", adapters.len()),
        }
    }

    /// sc-2743: a BFL *fused* `img_attn.qkv` LoRA reconstructs the BYTE-IDENTICAL `to_q/to_k/to_v`
    /// adapters as the equivalent diffusers split-target file — the 3-way split. No weights needed
    /// (the row-slice operates on the source factors, not the base), so this is a CI gate.
    #[test]
    fn bfl_fused_qkv_matches_diffusers_split() {
        let tmp = tempfile::tempdir().unwrap();
        let none = None as Option<&HashMap<String, String>>;
        let (inner, inp, r) = (3072i32, 8i32, 2i32);
        let head = |seed: i32| -> Vec<f32> {
            (0..inner * r)
                .map(|i| (((i + seed) % 17) as f32 - 8.0) * 0.001)
                .collect()
        };
        let (hq, hk, hv) = (head(0), head(5), head(11));
        let mut fused = hq.clone();
        fused.extend_from_slice(&hk);
        fused.extend_from_slice(&hv);
        let up_fused = Array::from_slice(&fused, &[3 * inner, r]);
        let up_q = Array::from_slice(&hq, &[inner, r]);
        let up_k = Array::from_slice(&hk, &[inner, r]);
        let up_v = Array::from_slice(&hv, &[inner, r]);
        // Shared down (rank 2 not divisible by 3 → ChunkIfDivisible returns the whole tensor).
        let down = Array::from_slice(
            &(0..r * inp)
                .map(|i| (i as f32 - 4.0) * 0.002)
                .collect::<Vec<_>>(),
            &[r, inp],
        );
        let alpha = Array::from_slice(&[4.0f32], &[1]);

        let bfl_path = scratch_file(&tmp, "bfl_qkv.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight",
                    &up_fused,
                ),
                (
                    "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight",
                    &down,
                ),
                ("lora_unet_double_blocks_0_img_attn_qkv.alpha", &alpha),
            ],
            none,
            &bfl_path,
        )
        .unwrap();
        let peft_path = scratch_file(&tmp, "bfl_qkv_split_peft.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    &up_q,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    &down,
                ),
                ("transformer.transformer_blocks.0.attn.to_q.alpha", &alpha),
                (
                    "transformer.transformer_blocks.0.attn.to_k.lora_B.weight",
                    &up_k,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_k.lora_A.weight",
                    &down,
                ),
                ("transformer.transformer_blocks.0.attn.to_k.alpha", &alpha),
                (
                    "transformer.transformer_blocks.0.attn.to_v.lora_B.weight",
                    &up_v,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_v.lora_A.weight",
                    &down,
                ),
                ("transformer.transformer_blocks.0.attn.to_v.alpha", &alpha),
            ],
            none,
            &peft_path,
        )
        .unwrap();

        let mut tb = test_transformer(1, 0);
        let rb = crate::adapters::apply_flux_adapters(
            &mut tb,
            &[AdapterSpec {
                path: bfl_path,
                scale: 0.8,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(rb.applied, 3, "fused qkv → 3 split targets");
        assert!(rb.unmatched_paths.is_empty());

        let mut tp = test_transformer(1, 0);
        crate::adapters::apply_flux_adapters(
            &mut tp,
            &[AdapterSpec {
                path: peft_path,
                scale: 0.8,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();

        for tgt in ["to_q", "to_k", "to_v"] {
            let segs = ["transformer_blocks", "0", "attn", tgt];
            let (ba, bb) = lora_ab(tb.adaptable_mut(&segs).unwrap().adapters());
            let (pa, pb) = lora_ab(tp.adaptable_mut(&segs).unwrap().adapters());
            assert!(
                array_eq(&ba, &pa, false).unwrap().item::<bool>()
                    && array_eq(&bb, &pb, false).unwrap().item::<bool>(),
                "BFL split ≠ diffusers split at {tgt}"
            );
        }
    }

    /// sc-2743: the FLUX.1-specific 4-way `single_blocks.{n}.linear1` → `to_q/to_k/to_v` + `proj_mlp`
    /// split reconstructs byte-identically to the diffusers split-target file (the `Dims` boundaries).
    #[test]
    fn bfl_fused_single_linear1_matches_diffusers_split() {
        let tmp = tempfile::tempdir().unwrap();
        let none = None as Option<&HashMap<String, String>>;
        let (r, inp) = (2i32, 8i32);
        let dims = [DIM, DIM, DIM, 4 * DIM]; // q,k,v,mlp
        let block = |rows: i32, seed: i32| -> Vec<f32> {
            (0..rows * r)
                .map(|i| (((i + seed) % 19) as f32 - 9.0) * 0.001)
                .collect()
        };
        let parts: Vec<Vec<f32>> = dims
            .iter()
            .enumerate()
            .map(|(j, &d)| block(d, j as i32 * 7))
            .collect();
        let mut fused = Vec::new();
        for p in &parts {
            fused.extend_from_slice(p);
        }
        let up_fused = Array::from_slice(&fused, &[dims.iter().sum::<i32>(), r]);
        let down = Array::from_slice(
            &(0..r * inp)
                .map(|i| (i as f32 - 4.0) * 0.002)
                .collect::<Vec<_>>(),
            &[r, inp],
        );
        let alpha = Array::from_slice(&[8.0f32], &[1]);

        let bfl_path = scratch_file(&tmp, "bfl_single.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "lora_unet_single_blocks_0_linear1.lora_up.weight",
                    &up_fused,
                ),
                ("lora_unet_single_blocks_0_linear1.lora_down.weight", &down),
                ("lora_unet_single_blocks_0_linear1.alpha", &alpha),
            ],
            none,
            &bfl_path,
        )
        .unwrap();

        let split_targets = ["attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"];
        let mut peft: Vec<(String, Array)> = Vec::new();
        for (j, tgt) in split_targets.iter().enumerate() {
            let up = Array::from_slice(&parts[j], &[dims[j], r]);
            peft.push((
                format!("transformer.single_transformer_blocks.0.{tgt}.lora_B.weight"),
                up,
            ));
            peft.push((
                format!("transformer.single_transformer_blocks.0.{tgt}.lora_A.weight"),
                down.clone(),
            ));
            peft.push((
                format!("transformer.single_transformer_blocks.0.{tgt}.alpha"),
                alpha.clone(),
            ));
        }
        let peft_path = scratch_file(&tmp, "bfl_single_split_peft.safetensors");
        Array::save_safetensors(
            peft.iter()
                .map(|(k, v)| (k.as_str(), v))
                .collect::<Vec<_>>(),
            none,
            &peft_path,
        )
        .unwrap();

        let mut tb = test_transformer(0, 1);
        let rb = crate::adapters::apply_flux_adapters(
            &mut tb,
            &[AdapterSpec {
                path: bfl_path,
                scale: 0.8,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(rb.applied, 4, "fused linear1 → 4 split targets");
        assert!(rb.unmatched_paths.is_empty());

        let mut tp = test_transformer(0, 1);
        crate::adapters::apply_flux_adapters(
            &mut tp,
            &[AdapterSpec {
                path: peft_path,
                scale: 0.8,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();

        for tgt in split_targets {
            let path = format!("single_transformer_blocks.0.{tgt}");
            let segs: Vec<&str> = path.split('.').collect();
            let (ba, bb) = lora_ab(tb.adaptable_mut(&segs).unwrap().adapters());
            let (pa, pb) = lora_ab(tp.adaptable_mut(&segs).unwrap().adapters());
            assert!(
                array_eq(&ba, &pa, false).unwrap().item::<bool>()
                    && array_eq(&bb, &pb, false).unwrap().item::<bool>(),
                "BFL 4-way split ≠ diffusers split at {tgt}"
            );
        }
    }

    /// scale-0 application is a bit-exact no-op at a resolved Linear, and a mixed LoRA+LoKr spec list
    /// installs both; an off-surface target errors (strict no-silent-drop).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn scale_zero_noop_mixed_stack_and_strict() {
        let tmp = tempfile::tempdir().unwrap();
        // scale-0: a no-op adapter installed on a resolved linear leaves its forward unchanged.
        let mut t = test_transformer(1, 0);
        let x = Array::from_slice(&[1.0f32], &[1, 1]);
        let base = t
            .adaptable_mut(&["transformer_blocks", "0", "attn", "to_q"])
            .unwrap()
            .forward(&x)
            .unwrap();
        install_adapter(
            &mut t,
            "transformer_blocks.0.attn.to_q",
            Adapter::Lora {
                a: Array::from_slice(&[0.0f32], &[1, 1]),
                b: Array::from_slice(&[0.0f32], &[1, 1]),
                scale: 0.0,
            },
        )
        .unwrap();
        let after = t
            .adaptable_mut(&["transformer_blocks", "0", "attn", "to_q"])
            .unwrap()
            .forward(&x)
            .unwrap();
        assert!(
            array_eq(&base, &after, false).unwrap().item::<bool>(),
            "scale-0 adapter must be a bit-exact no-op"
        );

        // Mixed LoRA + LoKr spec list targeting two distinct FLUX.1 modules applies both.
        let lora_path = scratch_file(&tmp, "mix_lora.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_v.lora_A.weight",
                    &Array::from_slice(&[0.1f32], &[1, 1]),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_v.lora_B.weight",
                    &Array::from_slice(&[0.2f32], &[1, 1]),
                ),
            ],
            None as Option<&HashMap<String, String>>,
            &lora_path,
        )
        .unwrap();
        let mut meta = HashMap::new();
        meta.insert("networkType".to_string(), "lokr".to_string());
        meta.insert("alpha".to_string(), "1.0".to_string());
        meta.insert("rank".to_string(), "1".to_string());
        let lokr_path = scratch_file(&tmp, "mix_lokr.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "transformer_blocks.0.ff.linear1.lokr_w1",
                    &Array::from_slice(&[0.5f32], &[1, 1]),
                ),
                (
                    "transformer_blocks.0.ff.linear1.lokr_w2",
                    &Array::from_slice(&[0.3f32], &[1, 1]),
                ),
            ],
            Some(&meta),
            &lokr_path,
        )
        .unwrap();
        let mut t2 = test_transformer(1, 0);
        let report = crate::adapters::apply_flux_adapters(
            &mut t2,
            &[
                AdapterSpec {
                    path: lora_path,
                    scale: 1.0,
                    kind: AdapterKind::Lora,
                    pass_scales: None,
                    moe_expert: None,
                },
                AdapterSpec {
                    path: lokr_path,
                    scale: 1.0,
                    kind: AdapterKind::Lokr,
                    pass_scales: None,
                    moe_expert: None,
                },
            ],
        )
        .unwrap();
        assert_eq!(report.applied, 2, "mixed LoRA + LoKr both apply");
        assert!(report.unmatched_paths.is_empty());

        // Strict no-silent-drop: an off-surface target errors.
        let miss = scratch_file(&tmp, "miss.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "transformer.transformer_blocks.0.nope.lora_A.weight",
                    &Array::from_slice(&[0.1f32], &[1, 1]),
                ),
                (
                    "transformer.transformer_blocks.0.nope.lora_B.weight",
                    &Array::from_slice(&[0.2f32], &[1, 1]),
                ),
            ],
            None as Option<&HashMap<String, String>>,
            &miss,
        )
        .unwrap();
        let mut t3 = test_transformer(1, 0);
        assert!(crate::adapters::apply_flux_adapters(
            &mut t3,
            &[AdapterSpec {
                path: miss,
                scale: 1.0,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .is_err());
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::scale_zero_noop_mixed_stack_and_strict");
    }

    /// The private FLUX.1 PAG split this crate carried before SW-7518, kept as the oracle of the
    /// shared [`AttnPerturbation::PagPrefix`] that replaced it.
    fn retired_pag_split(
        q: &Array,
        k: &Array,
        v: &Array,
        txt_seq: i32,
        plan: AttentionPlan<'_>,
    ) -> Array {
        let sh = v.shape();
        let (b, heads, _, head_dim) = (sh[0], sh[1], sh[2], sh[3]);
        let q_parts = q.split_axis(&[txt_seq], 2).unwrap();
        let v_parts = v.split_axis(&[txt_seq], 2).unwrap();
        let out_txt =
            sdpa_budgeted_bhsd(&q_parts[0], k, v, (head_dim as f32).powf(-0.5), None, plan)
                .unwrap()
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap()
                .reshape(&[b, txt_seq, heads * head_dim])
                .unwrap();
        let out_img = v_parts[1]
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap()
            .reshape(&[b, -1, heads * head_dim])
            .unwrap()
            .as_dtype(out_txt.dtype())
            .unwrap();
        concatenate_axis(&[&out_txt, &out_img], 1).unwrap()
    }

    /// Deterministic `[b, HEADS, rows, HEAD_DIM]` values.
    fn joint_values(b: i32, rows: i32, phase: f32) -> Array {
        let elems = (b * HEADS * rows * HEAD_DIM) as usize;
        let vals: Vec<f32> = (0..elems)
            .map(|i| (i as f32 * 0.013 + phase).sin())
            .collect();
        Array::from_slice(&vals, &[b, HEADS, rows, HEAD_DIM])
    }

    #[test]
    fn shared_pag_prefix_is_bit_identical_to_the_retired_private_split() {
        for (b, txt_seq, img_seq) in [(1, 3, 4), (2, 5, 9)] {
            let total = txt_seq + img_seq;
            for dtype in [Dtype::Float32, Dtype::Bfloat16] {
                let q = joint_values(b, total, 0.1).as_dtype(dtype).unwrap();
                let k = joint_values(b, total, -0.3).as_dtype(dtype).unwrap();
                let v = joint_values(b, total, 1.0).as_dtype(dtype).unwrap();
                let retired = retired_pag_split(&q, &k, &v, txt_seq, AttentionPlan::UNBOUNDED);
                let shared = joint_attention(
                    &q,
                    &k,
                    &v,
                    AttentionPlan::UNBOUNDED,
                    JointGuidance::Pag { text_rows: txt_seq },
                )
                .unwrap();
                assert_eq!(retired.shape(), shared.shape());
                assert_eq!(retired.dtype(), shared.dtype());
                assert!(
                    array_eq(&retired, &shared, false).unwrap().item::<bool>(),
                    "shared PagPrefix must reproduce the retired split bit for bit"
                );
            }
        }
    }

    #[test]
    fn joint_rows_declare_only_the_image_as_target_and_pack_both_captions() {
        let rows = JointRows {
            positive: 3,
            image: 5,
            negative: 2,
        };
        assert_eq!(rows.nag_layout().unwrap().target_rows(), 5);
        let text = Array::from_slice(&(0..5).map(|i| i as f32).collect::<Vec<_>>(), &[1, 5, 1]);
        let image = Array::from_slice(&(10..15).map(|i| i as f32).collect::<Vec<_>>(), &[1, 5, 1]);
        let joint = rows.pack(&text, &image, 1).unwrap();
        assert_eq!(
            joint.as_slice::<f32>(),
            &[0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 13.0, 14.0, 3.0, 4.0]
        );
        let (text_back, image_back) = rows.unpack(&joint, 1).unwrap();
        assert!(array_eq(&text_back, &text, false).unwrap().item::<bool>());
        assert!(array_eq(&image_back, &image, false).unwrap().item::<bool>());
        let plain = JointRows::plain(5, 5);
        let stock = concatenate_axis(&[&text, &image], 1).unwrap();
        assert!(
            array_eq(plain.pack(&text, &image, 1).unwrap(), &stock, false)
                .unwrap()
                .item::<bool>()
        );
        // The RoPE table of NAG rows is the stock table with the negative text rows (position 0)
        // appended after the image.
        let stock_rope = FluxRope::new().forward(3, 2, 2).unwrap();
        let nag_rope = FluxRope::new()
            .forward_rows(
                JointRows {
                    positive: 3,
                    image: 4,
                    negative: 2,
                },
                2,
                2,
            )
            .unwrap();
        assert_eq!(nag_rope.cos.shape(), &[9, 64]);
        let head = nag_rope.cos.split_axis(&[7], 0).unwrap();
        assert!(array_eq(&head[0], &stock_rope.cos, false)
            .unwrap()
            .item::<bool>());
        let text_row = stock_rope.cos.split_axis(&[1], 0).unwrap();
        for row in head[1].split_axis(&[1], 0).unwrap() {
            assert!(array_eq(&row, &text_row[0], false).unwrap().item::<bool>());
        }
    }

    #[test]
    fn nag_attention_guides_only_image_rows_and_each_caption_sees_its_own_branch() {
        let rows = JointRows {
            positive: 3,
            image: 5,
            negative: 2,
        };
        let total = rows.positive + rows.image + rows.negative;
        let q = joint_values(1, total, 0.2);
        let k = joint_values(1, total, -0.7);
        let v = joint_values(1, total, 1.3);
        let layout = rows.nag_layout().unwrap();
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let plan = AttentionPlan::UNBOUNDED;
        let guided = joint_attention(
            &q,
            &k,
            &v,
            plan,
            JointGuidance::Nag(AttnNag {
                layout: &layout,
                config: &config,
            }),
        )
        .unwrap();
        assert_eq!(guided.shape(), &[1, total, DIM]);
        let rows_of = |t: &Array, start: i32, len: i32| {
            mlx_gen::attention::slice_axis(t, 1, start, len).unwrap()
        };
        let branch = |start: i32, len: i32| {
            let narrow = |t: &Array| mlx_gen::attention::slice_axis(t, 2, start, len).unwrap();
            joint_attention(
                &narrow(&q),
                &narrow(&k),
                &narrow(&v),
                plan,
                JointGuidance::Ordinary,
            )
            .unwrap()
        };
        let positive = branch(0, rows.positive + rows.image);
        assert!(
            max_abs_diff(
                &rows_of(&guided, 0, rows.positive),
                &rows_of(&positive, 0, rows.positive)
            ) < 1e-5
        );
        let negative = branch(rows.positive, rows.image + rows.negative);
        assert!(
            max_abs_diff(
                &rows_of(&guided, rows.positive + rows.image, rows.negative),
                &rows_of(&negative, rows.image, rows.negative)
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &rows_of(&guided, rows.positive, rows.image),
                &rows_of(&positive, rows.positive, rows.image)
            ) > 1e-4
        );
    }

    /// Seeded full-width FLUX.1 linears for the NAG proof (the head geometry is fixed).
    struct RandomLinears(u64);

    impl RandomLinears {
        fn array(&mut self, shape: &[i32]) -> Array {
            self.0 += 1;
            let key = mlx_rs::random::key(self.0).unwrap();
            mlx_rs::random::normal::<f32>(shape, None, Some(0.02), &key).unwrap()
        }

        fn lin(&mut self, out: i32, inp: i32) -> AdaptableLinear {
            AdaptableLinear::dense(self.array(&[out, inp]), Some(self.array(&[out])))
        }

        fn ada_zero(&mut self, chunks: usize) -> AdaLayerNormZero {
            AdaLayerNormZero {
                inner: mlx_gen::adaln::AdaLayerNormZero::new(
                    self.lin(DIM * chunks as i32, DIM),
                    LN_EPS,
                ),
                chunks,
            }
        }

        fn ff(&mut self, activation: Activation) -> FeedForward {
            FeedForward {
                linear1: self.lin(4 * DIM, DIM),
                linear2: self.lin(DIM, 4 * DIM),
                activation,
            }
        }

        fn mlp(&mut self, inp: i32) -> MlpEmbedder {
            MlpEmbedder {
                linear_1: self.lin(DIM, inp),
                linear_2: self.lin(DIM, DIM),
            }
        }

        /// One joint and one single block over FLUX.1's real widths.
        fn transformer(&mut self) -> FluxTransformer {
            let ones = || Array::ones::<f32>(&[HEAD_DIM]).unwrap();
            let joint = JointBlock {
                norm1: self.ada_zero(6),
                norm1_context: self.ada_zero(6),
                attn: JointAttention {
                    to_q: self.lin(DIM, DIM),
                    to_k: self.lin(DIM, DIM),
                    to_v: self.lin(DIM, DIM),
                    to_out: self.lin(DIM, DIM),
                    add_q: self.lin(DIM, DIM),
                    add_k: self.lin(DIM, DIM),
                    add_v: self.lin(DIM, DIM),
                    to_add_out: self.lin(DIM, DIM),
                    norm_q: ones(),
                    norm_k: ones(),
                    norm_added_q: ones(),
                    norm_added_k: ones(),
                },
                ff: self.ff(Activation::Gelu),
                ff_context: self.ff(Activation::GeluApprox),
            };
            let single = SingleBlock {
                norm: self.ada_zero(3),
                attn: SingleAttention {
                    to_q: self.lin(DIM, DIM),
                    to_k: self.lin(DIM, DIM),
                    to_v: self.lin(DIM, DIM),
                    norm_q: ones(),
                    norm_k: ones(),
                },
                proj_mlp: self.lin(4 * DIM, DIM),
                proj_out: self.lin(DIM, 5 * DIM),
            };
            FluxTransformer {
                x_embedder: self.lin(DIM, 64),
                context_embedder: self.lin(DIM, 4096),
                time_text_embed: TimeTextEmbed {
                    timestep: self.mlp(256),
                    text: self.mlp(768),
                    guidance: Some(self.mlp(256)),
                },
                blocks: vec![joint],
                single_blocks: vec![single],
                norm_out: AdaLayerNormContinuous {
                    inner: mlx_gen::adaln::AdaLayerNormContinuous::new(
                        self.lin(2 * DIM, DIM),
                        LN_EPS,
                    ),
                },
                proj_out: self.lin(64, DIM),
                pos_embed: FluxRope::new(),
                block_stream: None,
            }
        }
    }

    /// NAG through the whole FLUX.1 DiT (SW-7518): a negative caption equal to the prompt reproduces
    /// the unguided render, a distinct one moves it, and NAG with active PAG is refused.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_identical_caption_reproduces_the_unguided_render_and_a_distinct_one_guides() {
        let mut rng = RandomLinears(0x5EED);
        let t = rng.transformer();
        let latents = rng.array(&[1, 4, 64]);
        let prompt = rng.array(&[1, 3, 4096]);
        let negative = rng.array(&[1, 2, 4096]);
        let pooled = rng.array(&[1, 768]);
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let run = |pag: Option<&[u32]>, nag: Option<NegativeCaption<'_>>| {
            t.forward_injected_memory_windowed_pag(
                &latents,
                &prompt,
                &pooled,
                0.5,
                3.5,
                32,
                32,
                None,
                AttentionPlan::UNBOUNDED,
                None,
                pag,
                nag,
            )
        };
        let unguided = run(None, None).unwrap();
        let identical = run(
            None,
            Some(NegativeCaption {
                embeds: &prompt,
                config: &config,
            }),
        )
        .unwrap();
        let drift = max_abs_diff(&identical, &unguided);
        assert!(drift < 1e-4, "identical negative caption drifted {drift}");
        let caption = NegativeCaption {
            embeds: &negative,
            config: &config,
        };
        let guided = run(None, Some(caption)).unwrap();
        assert_eq!(guided.shape(), unguided.shape());
        let moved = max_abs_diff(&guided, &unguided);
        assert!(
            moved > 100.0 * drift.max(f32::EPSILON),
            "a distinct negative caption must guide: moved {moved}, identical drift {drift}"
        );
        assert!(run(Some(&[0]), Some(caption)).is_err());
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_identical_caption_reproduces_the_unguided_render_and_a_distinct_one_guides");
    }

    #[test]
    fn block_stack_layout_declares_flux1_mmdit_groups() {
        let layout = FluxTransformerConfig::for_variant(FluxVariant::Dev).block_stack_layout();
        layout.validate().expect("valid FLUX.1 MMDiT layout");
        assert_eq!(layout.architecture_id, "flux1");
        assert_eq!(layout.total_blocks(), 57);
        assert_eq!(layout.groups.len(), 2);
        assert_eq!(layout.groups[0].group_id, "double_blocks");
        assert_eq!(layout.groups[0].weight_prefix, "transformer_blocks.");
        assert_eq!(layout.groups[0].count, 19);
        assert_eq!(layout.groups[1].group_id, "single_blocks");
        assert_eq!(layout.groups[1].weight_prefix, "single_transformer_blocks.");
        assert_eq!(layout.groups[1].count, 38);
        assert!(layout.is_streamable());
        let loc = layout.locate(20).unwrap();
        assert_eq!(loc.group_id, "single_blocks");
        assert_eq!(loc.local_index, 1);
    }
}
