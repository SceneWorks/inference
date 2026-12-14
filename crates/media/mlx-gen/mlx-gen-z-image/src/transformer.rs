//! Z-Image DiT denoiser. Port of `ZImageTransformer.__call__`: patchify image + caption
//! (pad each to a multiple of 32, with 3-D position ids) → embed → noise/context refiners →
//! unify → main transformer stack → final layer → unpatchify, returning the negated velocity.
//!
//! Attention is full-valid everywhere (the fork builds all-ones masks), so the blocks run
//! `mask=None`. Padded token positions are set to the **learned** `x_pad_token` / `cap_pad_token`
//! embeddings (the fork's `where(pad_mask, pad_token, ·)`) — NOT zero. With no attention mask the
//! padded tokens mix into the real tokens, so their value matters; a fresh model zero-inits the
//! pad tokens (which is why a tiny random fixture can't tell zeroing from pad-token), but the
//! trained checkpoint's pad tokens are non-zero. Position ids / coord grids are computed in plain
//! Rust and asserted exact in the parity test.

#[cfg(feature = "training")]
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::fast::rms_norm;
use mlx_rs::ops::{add, concatenate_axis, multiply, subtract};
#[cfg(feature = "training")]
use mlx_rs::transforms::checkpoint;
use mlx_rs::Array;

use super::context_block::ZImageContextBlock;
use super::final_layer::FinalLayer;
use super::rope_embedder::RopeEmbedder;
use super::timestep_embedder::TimestepEmbedder;
use super::transformer_block::{ZImageBlockConfig, ZImageTransformerBlock};
use crate::attention::{DistinctPad, NagInputs};
#[cfg(feature = "training")]
use mlx_gen::adapters::Adapter;
use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::attention::AttentionPlan;
use mlx_gen::block_stack::{
    AttnPerturbationSerde, BlockGroupKind, BlockGroupLayout, BlockPerturbationAction,
    BlockStackConfig, BlockStackDiagnostics, BlockStackHooks, BlockStackLayout, MlxBlockStack,
    NoopBlockHooks,
};
#[cfg(feature = "training")]
use mlx_gen::block_stack::{BlockCheckpointPolicy, BlockHookContext};
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan, NagTextShift};
#[cfg(feature = "training")]
use mlx_gen::train::lora::LoraParams;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

/// Shape/hyperparameters of a Z-Image transformer.
#[derive(Debug, Clone)]
pub struct ZImageTransformerConfig {
    pub patch_size: i32,
    pub f_patch_size: i32,
    pub in_channels: i32,
    pub dim: i32,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: i32,
    pub norm_eps: f32,
    pub cap_feat_dim: i32,
    pub rope_theta: f32,
    pub t_scale: f32,
    pub axes_dims: Vec<i32>,
    pub axes_lens: Vec<i32>,
    pub frequency_embedding_size: i32,
}

impl ZImageTransformerConfig {
    /// The production Z-Image-turbo config (dim 3840, 30 layers).
    pub fn turbo() -> Self {
        Self {
            patch_size: 2,
            f_patch_size: 1,
            in_channels: 16,
            dim: 3840,
            n_layers: 30,
            n_refiner_layers: 2,
            n_heads: 30,
            norm_eps: 1e-5,
            cap_feat_dim: 2560,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: vec![32, 48, 48],
            axes_lens: vec![1024, 512, 512],
            frequency_embedding_size: 256,
        }
    }

    pub(crate) fn block_cfg(&self) -> ZImageBlockConfig {
        ZImageBlockConfig {
            dim: self.dim,
            n_heads: self.n_heads,
            norm_eps: self.norm_eps,
        }
    }
    pub(crate) fn embed_key(&self) -> String {
        format!("{}-{}", self.patch_size, self.f_patch_size)
    }

    /// Declarative [`BlockStackLayout`] describing Z-Image's refiner and unified main stacks
    /// (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self, streamable: bool) -> BlockStackLayout {
        let mut groups = Vec::with_capacity(3);
        if self.n_refiner_layers > 0 {
            groups.push(
                BlockGroupLayout::new(
                    "noise_refiner",
                    "noise_refiner.",
                    BlockGroupKind::Refiner,
                    self.n_refiner_layers,
                )
                .with_checkpoint(true),
            );
            groups.push(
                BlockGroupLayout::new(
                    "context_refiner",
                    "context_refiner.",
                    BlockGroupKind::Refiner,
                    self.n_refiner_layers,
                )
                .with_checkpoint(true),
            );
        }
        if self.n_layers > 0 {
            groups.push(
                BlockGroupLayout::new(
                    "layers",
                    "layers.",
                    BlockGroupKind::SingleStream,
                    self.n_layers,
                )
                .with_streamable(streamable)
                .with_checkpoint(true)
                .with_perturbation(true),
            );
        }
        BlockStackLayout::new("z_image", groups)
    }
}

pub struct ZImageTransformer {
    // Fields are `pub(crate)` so the ControlNet variant ([`crate::control_transformer`]) can
    // compose the base submodules into its dual-injection forward without forking the
    // parity-proven base `forward` (mirrors the fork's `ZImageControlTransformer(ZImageTransformer)`
    // inheritance).
    pub(crate) cfg: ZImageTransformerConfig,
    pub(crate) x_embedder: AdaptableLinear,
    pub(crate) cap_norm_w: Array,
    pub(crate) cap_linear: AdaptableLinear,
    pub(crate) t_embedder: TimestepEmbedder,
    pub(crate) noise_refiner: Vec<ZImageTransformerBlock>,
    pub(crate) context_refiner: Vec<ZImageContextBlock>,
    pub(crate) layers: Vec<ZImageTransformerBlock>,
    pub(crate) rope: RopeEmbedder,
    pub(crate) final_layer: FinalLayer,
    pub(crate) x_pad_token: Array,
    pub(crate) cap_pad_token: Array,
    /// sc-4887 — when `Some(dt)` (set only by [`cast_weights`](Self::cast_weights), i.e. only in
    /// training), the caption stream joins the unified stack cast to `dt` after the context
    /// refiners. The caption ENTRY (cap norm/linear + context refiners, 32 tokens) deliberately
    /// stays f32: the Qwen embeddings carry outlier dims whose bf16 rounding measurably scrambles
    /// the tiny context-refiner LoRA grads (per-param cosine vs f32 as low as 0.43), while costing
    /// nothing to keep precise. `None` (every inference path) = zero behavior change.
    pub(crate) train_unify_dtype: Option<mlx_rs::Dtype>,
    /// Whether the snapshot loaded pre-quantized Q4/Q8 weights (`SW-7436`); retained across
    /// [`Self::release_resident_layers`] so `is_quantized()` stays truthful during 1-block streaming.
    prequantized: bool,
    /// Runtime Q4/Q8 bit-width applied in-memory to a dense snapshot (`SW-7436`), replayed by
    /// [`Self::load_train_layer`] on streamed dense blocks before `cast_weights`.
    pub(crate) runtime_quant_bits: Option<i32>,
    /// Ladder rung 4 (SC-15754): how to rebuild the 30 unified `layers` from the snapshot one window
    /// at a time. `Some` only for a re-openable source (a snapshot dir / single `.safetensors`);
    /// `None` for an in-memory or ComfyUI-normalized load, where rung 4 is declared unavailable in the
    /// contract rather than faked. See [`crate::residency`].
    pub(crate) block_stream: Option<crate::residency::ZImageBlockStream>,
}

/// `where(keep == 1, emb, pad)` for `emb` `[N, dim]`, `keep` `[N, 1]` (1 = real, 0 = padded),
/// `pad` `[1, dim]` — set padded token positions to the learned pad-token embedding.
/// Dtype-following on the PAD TOKEN (sc-4887), the weight-derived operand: the keep mask and the
/// constant are built f32, which under the bf16 training cast (pad token bf16) would promote both
/// token streams back to f32 right at entry. Keying off `pad` — NOT `emb` — keeps every inference
/// config bit-identical: pad tokens are f32 in all of them (KEEP-F32; `quantize` never touches
/// them), including the Q8/Q4 path whose `emb` arrives bf16 and must keep promoting to f32 exactly
/// as the parity goldens were dumped. A 0/1 mask is exact in bf16.
pub(crate) fn apply_pad(emb: &Array, keep: &Array, pad: &Array) -> Result<Array> {
    let dt = pad.dtype();
    let keep = keep.as_dtype(dt)?;
    let one = Array::from_slice(&[1.0f32], &[1]).as_dtype(dt)?;
    let inv = subtract(&one, &keep)?; // 1 - keep
    Ok(add(&multiply(emb, &keep)?, &multiply(pad, &inv)?)?)
}

impl ZImageTransformer {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: ZImageTransformerConfig) -> Result<Self> {
        // Tolerate an empty prefix (real checkpoints are un-prefixed) without a leading dot.
        let p = |s: &str| {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{prefix}.{s}")
            }
        };
        let key = cfg.embed_key();
        let bcfg = cfg.block_cfg();

        let block_vec = |base: &str, n: usize| -> Result<Vec<ZImageTransformerBlock>> {
            (0..n)
                .map(|i| ZImageTransformerBlock::from_weights(w, &p(&format!("{base}.{i}")), bcfg))
                .collect()
        };
        let context_vec = |base: &str, n: usize| -> Result<Vec<ZImageContextBlock>> {
            (0..n)
                .map(|i| {
                    ZImageContextBlock::from_weights(
                        w,
                        &p(&format!("{base}.{i}")),
                        cfg.dim,
                        cfg.n_heads,
                        cfg.norm_eps,
                    )
                })
                .collect()
        };

        let x_embedder = crate::quant::lin(w, &p(&format!("all_x_embedder.{key}")), true)?;
        let cap_linear = crate::quant::lin(w, &p("cap_embedder.1"), true)?;
        let layers = block_vec("layers", cfg.n_layers)?;
        let prequantized = x_embedder.is_quantized()
            || cap_linear.is_quantized()
            || layers
                .first()
                .is_some_and(|b| b.feed_forward.w1.is_quantized());

        Ok(Self {
            // Packed-detect (sc-8670): the image patch embedder + caption projection load packed
            // from a pre-quantized snapshot or dense otherwise; both carry a bias. `cap_embedder.0`
            // is the caption RMSNorm scale (1-D) and stays a raw dense `Array`.
            x_embedder,
            cap_norm_w: w.require(&p("cap_embedder.0.weight"))?.clone(),
            cap_linear,
            t_embedder: TimestepEmbedder::from_weights(
                w,
                &p("t_embedder"),
                cfg.frequency_embedding_size,
            )?,
            noise_refiner: block_vec("noise_refiner", cfg.n_refiner_layers)?,
            context_refiner: context_vec("context_refiner", cfg.n_refiner_layers)?,
            layers,
            rope: RopeEmbedder::new(cfg.rope_theta, &cfg.axes_dims, &cfg.axes_lens),
            final_layer: FinalLayer::from_weights(w, &p(&format!("all_final_layer.{key}")))?,
            x_pad_token: w.require(&p("x_pad_token"))?.reshape(&[1, cfg.dim])?,
            cap_pad_token: w.require(&p("cap_pad_token"))?.reshape(&[1, cfg.dim])?,
            train_unify_dtype: None,
            prequantized,
            runtime_quant_bits: None,
            block_stream: None,
            cfg,
        })
    }

    /// Arm ladder rung 4 (SC-15754) by recording where the unified `layers` can be re-read from.
    ///
    /// Called by [`crate::loader`] for a real snapshot; deliberately NOT called for a ComfyUI /
    /// in-memory build, whose `Weights` has no re-openable source. `prefix` mirrors
    /// [`Self::from_weights`]'s, so the streamed keys are the same keys the resident load used.
    pub fn with_block_stream(mut self, source: mlx_gen::WeightsSource, prefix: &str) -> Self {
        let base = if prefix.is_empty() {
            "layers".to_owned()
        } else {
            format!("{prefix}.layers")
        };
        self.block_stream = Some(crate::residency::ZImageBlockStream::new(
            source,
            base,
            self.cfg.block_cfg(),
            self.cfg.n_layers,
            false,
        ));
        self
    }

    /// Whether rung 4 can execute on this transformer (a re-openable weights source was recorded).
    pub(crate) fn can_stream_blocks(&self) -> bool {
        self.block_stream.is_some()
    }

    /// Declarative [`BlockStackLayout`] for this Z-Image transformer (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        self.cfg.block_stack_layout(self.can_stream_blocks())
    }

    /// Turn a request's window size into the plan the windowed forward runs under, or `None` for the
    /// historical resident stack. Errors when a window is asked for but the transformer has no
    /// re-openable source, so a rung-4 request can never silently execute the resident path.
    pub(crate) fn block_window<'a>(
        &self,
        window_size: Option<usize>,
        cancel: &'a mlx_gen::CancelFlag,
    ) -> Result<Option<crate::residency::BlockWindow<'a>>> {
        let Some(size) = window_size else {
            return Ok(None);
        };
        if self.block_stream.is_none() {
            return Err(mlx_gen::Error::Unsupported(
                "z-image: bounded transformer residency needs a re-openable snapshot; this \
                 generator was built from in-memory weights (ComfyUI / fixture)"
                    .to_owned(),
            ));
        }
        Ok(Some(crate::residency::BlockWindow {
            plan: mlx_gen::block_residency::BlockPlan::new(self.layers.len(), size)?,
            cancel,
        }))
    }

    /// Disarm ladder rung 4 after an in-place mutation a re-materialized block could not reproduce.
    ///
    /// The stream's contract is that a materialized block is byte-identical to its resident twin, and
    /// it keeps that promise by replaying the load-time quantization and the captured adapters. The
    /// two **training-only** mutations — the bf16 compute cast and the SDPA-checkpoint flag — are not
    /// replayable: the cast is applied to the live arrays, and the flag is per-block state with no
    /// on-disk representation. A streamed forward after either would silently run *different* weights
    /// or a different backward, so the rung is turned off instead.
    ///
    /// Turning it off is safe rather than surprising: `block_window` then returns a typed error for a
    /// window request, and no training path asks for one. Inference never calls either mutator
    /// (KEEP-F32, sc-2609), so this is inert on every render.
    fn disarm_block_stream(&mut self) {
        self.block_stream = None;
    }

    /// Capture the adapters installed on the unified `layers` so a streamed block reproduces them.
    /// A no-op when rung 4 is not armed. Called by the heavy loader *after*
    /// [`crate::adapters::apply_z_image_adapters`], so the two paths cannot disagree about which
    /// adapters landed where.
    pub fn capture_block_adapters(&mut self) {
        if let Some(stream) = self.block_stream.as_mut() {
            stream.capture_adapters(&mut self.layers);
        }
    }

    /// Quantize every Linear in the DiT to Q4/Q8 (group_size 64), the mlx-rs equivalent of the
    /// fork's `nn.quantize(transformer, bits=…)`. That predicate (`hasattr(module,"to_quantized")`)
    /// matches *every* `nn.Linear` — here the image/caption embedders, the timestep + final
    /// layers, and every block/context-block attention, FFN, and adaLN projection. RMSNorm /
    /// LayerNorm scales and the learned pad tokens are not Linears, so they stay dense.
    ///
    /// The fork's full `nn.quantize` also covers the text encoder + VAE; the whole-model quant is
    /// wired in `model.rs::load` (sc-2532). The quantization is byte-identical to the fork's
    /// `mx.quantize` **because `AdaptableLinear::quantize` casts the weight to bf16 first** (the
    /// fork's compute dtype). Z-Image-Turbo ships an f32 transformer checkpoint; quantizing it
    /// as-loaded (f32) yields group scales ~0.13% off the fork's bf16 scales and a ~0.78% px>8
    /// base-Q8 residual (sc-2604, once misread as "source-MLX-vs-wheel toolchain"). With the bf16
    /// cast the Q8/Q4 e2e collapses to the dense floor (~0.03% px>8 @1024²) — see
    /// `tests/e2e_real_weights.rs` and `tests/q8_xemb_diag.rs`.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let was_quantized = self.is_quantized();
        for lin in [&mut self.x_embedder, &mut self.cap_linear] {
            lin.quantize(bits, None)?;
        }
        self.t_embedder.quantize(bits)?;
        self.final_layer.quantize(bits)?;
        for block in &mut self.noise_refiner {
            block.quantize(bits)?;
        }
        for block in &mut self.context_refiner {
            block.quantize(bits)?;
        }
        for block in &mut self.layers {
            block.quantize(bits)?;
        }
        if !was_quantized {
            self.runtime_quant_bits = Some(bits);
        }
        // Rung 4 replays the identical quantization on every materialized block, so a streamed window
        // is byte-identical to its resident twin. Recorded unconditionally: on a pre-quantized
        // (packed) snapshot `quantize` is a documented no-op, and replaying that same no-op is
        // exactly right — it is the resident path's behaviour, reproduced.
        if let Some(stream) = self.block_stream.as_mut() {
            stream.set_quant_bits(bits);
        }
        Ok(())
    }

    /// Diagnostic accessor (sc-2604 Q8 root-cause): the image patch embedder, so a test can
    /// byte-compare its loaded quantization and run its forward in isolation against the fork.
    pub fn x_embedder(&self) -> &AdaptableLinear {
        &self.x_embedder
    }

    /// Toggle SDPA-segment gradient checkpointing (sc-4886) — `main` for the 30-block unified
    /// stack, `refiners` for the noise/context refiners. Training-only knob: the trainer enables it
    /// unconditionally (it is numerically identical to the dense backward and bounds the seq²
    /// attention retention to one layer's transient); when whole-block checkpointing (sc-4874) is
    /// on, the trainer turns the MAIN flag off — the block recompute already covers attention, and
    /// nesting would recompute it twice for no memory win.
    pub fn set_sdpa_checkpoint(&mut self, main: bool, refiners: bool) {
        // SC-15754: a training-only per-block flag a re-materialized block would not carry, so the
        // rung-4 stream is disarmed rather than left able to produce a *different* forward. See
        // `disarm_block_stream`.
        self.disarm_block_stream();
        for b in &mut self.layers {
            b.set_sdpa_checkpoint(main);
        }
        for b in &mut self.noise_refiner {
            b.set_sdpa_checkpoint(refiners);
        }
        for b in &mut self.context_refiner {
            b.set_sdpa_checkpoint(refiners);
        }
    }

    /// Cast the DiT to the `dtype` training compute precision in place — the sc-4887 bf16 switch.
    /// Covers the image/unified path (x embedder, t embedder, noise refiners, main stack, final
    /// layer, x pad token); the caption ENTRY (cap norm/linear, context refiners, cap pad token)
    /// deliberately stays f32 and the caption stream is cast to `dtype` only where it joins the
    /// unified stack (see `train_unify_dtype`) — the Qwen embeddings' outlier dims make the tiny
    /// context-refiner LoRA grads precision-sensitive, and 32 caption tokens cost nothing in f32.
    /// Destructive for a narrowing cast (f32→bf16): reload for f32. Inference never calls this
    /// (KEEP-F32, sc-2609 — the f32 render is the preferred output).
    pub fn cast_weights(&mut self, dtype: mlx_rs::Dtype) -> Result<()> {
        // SC-15754: same reason as `set_sdpa_checkpoint` — a streamed block would be re-read at the
        // on-disk dtype, not this cast one.
        self.disarm_block_stream();
        self.x_embedder.cast_weights(dtype)?;
        self.t_embedder.cast_weights(dtype)?;
        self.final_layer.cast_weights(dtype)?;
        for block in &mut self.noise_refiner {
            block.cast_weights(dtype)?;
        }
        for block in &mut self.layers {
            block.cast_weights(dtype)?;
        }
        if self.x_pad_token.dtype() != dtype {
            self.x_pad_token = self.x_pad_token.as_dtype(dtype)?;
        }
        self.train_unify_dtype = (dtype != mlx_rs::Dtype::Float32).then_some(dtype);
        Ok(())
    }

    /// The DiT's current compute dtype, probed from the image embedder's dense weight (`None` if
    /// quantized). Lets the trainer detect a prior [`cast_weights`](Self::cast_weights) — the cast
    /// is destructive, so a trainer asked for f32 after a bf16 cast must reload, not proceed.
    pub fn compute_dtype(&self) -> Option<mlx_rs::Dtype> {
        self.x_embedder.weight_dtype()
    }

    /// Whether the DiT carries a packed Q4/Q8 quantized base (`SW-7436`).
    pub fn is_quantized(&self) -> bool {
        self.prequantized
            || self.runtime_quant_bits.is_some()
            || self.x_embedder.is_quantized()
            || self.cap_linear.is_quantized()
            || self
                .layers
                .first()
                .is_some_and(|b| b.feed_forward.w1.is_quantized())
    }

    /// Build the [`Prepared`] step-invariant inputs (patchify metadata + RoPE freqs) for a latent of
    /// shape `dims = (C, F, H, W)` and caption `cap_feats`. These depend only on the dims and caption,
    /// so a denoise loop builds this once and reuses it for every step's [`forward_with`](Self::forward_with),
    /// avoiding the per-step host-side Vec rebuilds and the `host_i32` RoPE-gather readbacks (F-042).
    pub(crate) fn prepare(
        &self,
        dims: (i32, i32, i32, i32),
        cap_feats: &Array,
    ) -> Result<Prepared> {
        let quanta = mlx_gen::ios_quantum::enabled();
        if quanta {
            mlx_gen::ios_quantum::before(
                crate::quantum::DIT_PREPARE,
                self.prepare_bytes(dims, cap_feats),
            )?;
        }
        let meta = self.patchify_meta(dims, cap_feats)?;
        let x_freqs = self.rope.forward(&meta.x_pos_ids)?;
        let cap_freqs = self.rope.forward(&meta.cap_pos_ids)?;
        let unified_freqs = concatenate_axis(&[&x_freqs, &cap_freqs], 0)?;
        let prep = Prepared {
            cap_tokens: meta.cap_tokens,
            x_size: meta.x_size,
            x_keep: meta.x_keep,
            cap_keep: meta.cap_keep,
            img_pad: meta.img_pad,
            x_freqs,
            cap_freqs,
            unified_freqs,
        };
        if quanta {
            mlx_gen::ios_quantum::finish(
                crate::quantum::DIT_PREPARE,
                &[
                    &prep.cap_tokens,
                    &prep.x_keep,
                    &prep.cap_keep,
                    &prep.x_freqs,
                    &prep.cap_freqs,
                    &prep.unified_freqs,
                ],
            )?;
        }
        Ok(prep)
    }

    /// Shift both branches into the same temporal RoPE frame. This keeps the original
    /// caption-to-image relative positions while allowing every real image Q and K to be shared.
    pub(crate) fn prepare_nag(
        &self,
        dims: (i32, i32, i32, i32),
        pos: &Prepared,
        cap: &Array,
    ) -> Result<NagPrepared> {
        use mlx_gen::attention::slice_axis;
        let neg = self.prepare(dims, cap)?;
        let p = pos.cap_tokens.shape()[0];
        let n = neg.cap_tokens.shape()[0];
        let shift = NagTextShift::later_origin(p as usize, n as usize);
        let (p_shift, n_shift) = (shift.positive as i32, shift.negative as i32);
        let image = pos.x_freqs.shape()[0];
        let real = image - pos.img_pad;
        let positions = |count, start, step| -> Result<Array> {
            let ids: Vec<i32> = (0..count).flat_map(|i| [start + i * step, 0, 0]).collect();
            self.rope.forward(&Array::from_slice(&ids, &[count, 3]))
        };
        let common_image = if p_shift > 0 {
            &neg.x_freqs
        } else {
            &pos.x_freqs
        };
        let mut parts = vec![slice_axis(common_image, 0, 0, real)?];
        let mut negative_pad_freqs = None;
        if pos.img_pad > 0 {
            parts.push(positions(pos.img_pad, p_shift, 0)?);
            if p_shift != n_shift {
                negative_pad_freqs = Some(positions(pos.img_pad, n_shift, 0)?);
            }
        }
        parts.push(if p_shift == 0 {
            pos.cap_freqs.clone()
        } else {
            positions(p, 1 + p_shift, 1)?
        });
        parts.push(if n_shift == 0 {
            neg.cap_freqs.clone()
        } else {
            positions(n, 1 + n_shift, 1)?
        });
        let freqs = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 0)?;
        Ok(NagPrepared {
            cap_tokens: neg.cap_tokens,
            cap_keep: neg.cap_keep,
            cap_freqs: neg.cap_freqs,
            freqs,
            layout: nag_layout(real as usize, pos.img_pad as usize, p as usize, n as usize)?,
            negative_pad_freqs,
        })
    }

    /// [`Self::prepare`]'s counted price for latent `dims` and caption `cap_feats`, new buffers
    /// (each page-rounded as allocated): the caption's zero padding and padded copy (`[C, cap_dim]`,
    /// f32); the position ids and keep masks; for the image rows and for the caption rows, each axis's
    /// RoPE gather index and table gather (`[rows, axis_dim/2, 2]` f32) and their concatenation
    /// (`[rows, head_dim]`); the unified concatenation.
    pub(crate) fn prepare_bytes(&self, dims: (i32, i32, i32, i32), cap_feats: &Array) -> u64 {
        use crate::quantum::{ab, u};
        let (_c, f, h, w) = dims;
        let n0 =
            (f / self.cfg.f_patch_size) * (h / self.cfg.patch_size) * (w / self.cfg.patch_size);
        let n = u(n0 + (-(n0 as i64)).rem_euclid(32) as i32);
        let c0 = cap_feats.shape()[0];
        let c = u(c0 + (-(c0 as i64)).rem_euclid(32) as i32);
        let cap_dim = u(cap_feats.shape()[1]);
        let head_dim: u64 = self.cfg.axes_dims.iter().map(|&d| u(d)).sum();
        // Per axis: the gather's index array and the gathered `[rows, axis_dim/2, 2]` table.
        let rope = |rows: u64| {
            self.cfg
                .axes_dims
                .iter()
                .map(|&d| ab(4, &[rows]) + ab(4, &[rows, u(d)]))
                .sum::<u64>()
                + ab(4, &[rows, head_dim])
        };
        ab(4, &[c - u(c0), cap_dim])
            .saturating_add(ab(4, &[c, cap_dim]))
            .saturating_add(ab(4, &[n, 3]) + ab(4, &[c, 3]) + ab(4, &[n, 1]) + ab(4, &[c, 1]))
            .saturating_add(rope(n) + rope(c))
            .saturating_add(ab(4, &[n + c, head_dim]))
    }

    /// Run the DiT for one denoise step against a cached [`Prepared`]. `x` is the current latent
    /// `(C, F, H, W)` (same dims as `prep` was built for) and `timestep` ∈ [0,1]; only the latent
    /// values and timestep vary across steps. Returns the latent-shaped velocity `(C, F, H, W)`.
    #[cfg(feature = "training")]
    pub(crate) fn forward_with(&self, prep: &Prepared, x: &Array, timestep: f32) -> Result<Array> {
        self.forward_with_budgeted(prep, x, timestep, AttentionPlan::UNBOUNDED)
    }

    /// [`forward_with`](Self::forward_with) with an explicit attention-score budget — ladder rung 3
    /// (SC-15615), the MLX twin of `candle_gen_z_image`'s
    /// `ZImageTransformer::forward_with_attention_budget`.
    ///
    /// The budget is applied to **every** attention in the DiT (both noise refiners, both context
    /// refiners, and all 30 unified blocks), so no stack is silently left unbounded. Everything else —
    /// patchify, embedders, pad tokens, RoPE, adaLN, FFN, final layer, unpatchify, and the output
    /// negation — is untouched, so precision, sampling, seed, conditioning, and the output contract are
    /// preserved exactly; only the number of query rows attended per call changes.
    pub(crate) fn forward_with_budgeted(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_with_rungs(prep, x, timestep, plan, None)
    }

    /// [`forward_with_budgeted`](Self::forward_with_budgeted) with ladder rung 4 layered on top
    /// (SC-15754): when `window` is `Some`, the 30 unified blocks are **not** taken from the resident
    /// `self.layers` but rebuilt from the snapshot one window at a time through the shared
    /// [`mlx_gen::block_residency::run_windowed`].
    ///
    /// Everything outside the unified stack — patchify, embedders, pad tokens, RoPE, the noise and
    /// context refiners, the final layer, unpatchify and the output negation — is byte-for-byte the
    /// resident path, and each streamed block is quantized and adapted identically to its resident
    /// twin (see [`crate::residency`]). So the two forwards compute the same arithmetic in the same
    /// order; only *when the weights exist* differs. `window = None` is the historical path and does
    /// not so much as look at the stream.
    pub(crate) fn forward_with_rungs(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
        plan: AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        self.forward_with_rungs_with_pag(prep, x, timestep, plan, window, None)
    }

    pub(crate) fn forward_with_rungs_with_pag(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
        plan: AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
        pag: Option<crate::attention::PagStepContext<'_>>,
    ) -> Result<Array> {
        self.forward_guided(prep, x, timestep, plan, window, pag, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
        plan: AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
        pag: Option<crate::attention::PagStepContext<'_>>,
        nag: Option<(&NagPrepared, &mlx_gen::gen_core::NagConfig)>,
    ) -> Result<Array> {
        let (out, _) = self.forward_guided_with_hooks(
            prep,
            x,
            timestep,
            plan,
            window,
            pag,
            nag,
            None,
            &mut NoopBlockHooks,
        )?;
        Ok(out)
    }

    /// Hook-accepting guided forward through [`MlxBlockStack`] so callers can attach `observe`,
    /// `perturb`, `checkpoint`, `extra_kv`, and window lifecycle hooks across Z-Image's refiner
    /// and main block stacks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided_with_hooks<H>(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
        plan: AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
        pag: Option<crate::attention::PagStepContext<'_>>,
        nag: Option<(&NagPrepared, &mlx_gen::gen_core::NagConfig)>,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
    ) -> Result<(Array, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Array>,
    {
        // iOS: every stage below is one bounded quantum (checked against live headroom before its
        // graph is built, materialized before the next); off device each guard is a pass-through,
        // so the op sequence is exactly the historical forward.
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let (t_emb, x_emb) = self.embed_quantum(prep, x, timestep)?;
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let cancel = mlx_gen::CancelFlag::default();
        let mut total_diag = BlockStackDiagnostics::default();
        let refiner_cfg = stack_config
            .clone()
            .unwrap_or_else(BlockStackConfig::resident_default);
        let x_emb = if self.noise_refiner.is_empty() {
            x_emb
        } else {
            let group_idx = stack
                .layout()
                .group_index("noise_refiner")
                .expect("z_image layout declares noise_refiner group");
            let (out, diag) = stack.run_resident(
                group_idx,
                &self.noise_refiner,
                &refiner_cfg,
                &cancel,
                x_emb,
                hooks,
                |layer, state, _kv, _ctx| {
                    layer.forward_quantum(&state, &prep.x_freqs, &t_emb, plan, 0, Ok)
                },
            )?;
            total_diag.merge(diag);
            out
        };

        // Caption stream: RMSNorm -> linear -> set padded to cap_pad_token -> context refiner.
        let mut refine_caption = |tokens: &Array, keep: &Array, freqs: &Array| -> Result<Array> {
            let cap = self.caption_quantum_parts(tokens, keep)?;
            if self.context_refiner.is_empty() {
                return Ok(cap);
            }
            let group_idx = stack
                .layout()
                .group_index("context_refiner")
                .expect("z_image layout declares context_refiner group");
            let (out, diag) = stack.run_resident(
                group_idx,
                &self.context_refiner,
                &refiner_cfg,
                &cancel,
                cap,
                hooks,
                |layer, state, _kv, _ctx| layer.forward_quantum(&state, freqs, plan),
            )?;
            total_diag.merge(diag);
            Ok(out)
        };
        let positive = refine_caption(&prep.cap_tokens, &prep.cap_keep, &prep.cap_freqs)?;
        let cap_emb = match nag {
            None => positive,
            Some((n, _)) => concatenate_axis(
                &[
                    &positive,
                    &refine_caption(&n.cap_tokens, &n.cap_keep, &n.cap_freqs)?,
                ],
                1,
            )?,
        };

        // Unify and run the main stack. In bf16 training the f32 caption stream joins cast to the
        // training dtype here (see `train_unify_dtype`); inference: None, no-op.
        let x_len = x_emb.shape()[1];
        let unified = self.unify_quantum(&x_emb, &cap_emb)?;
        let freqs = nag.map_or(&prep.unified_freqs, |(n, _)| &n.freqs);
        let nag = nag.map(|(n, config)| NagInputs {
            nag: AttnNag {
                layout: &n.layout,
                config,
            },
            distinct_pad: n.negative_pad_freqs.as_ref().map(|freqs| DistinctPad {
                freqs,
                start: x_len - prep.img_pad,
                rows: prep.img_pad,
                insert_at: x_len + prep.cap_tokens.shape()[0],
            }),
        });
        let unified = match window {
            None => {
                if self.layers.is_empty() {
                    unified
                } else {
                    let main_group = stack
                        .layout()
                        .group_index("layers")
                        .expect("z_image layout declares layers group");
                    let main_offset = stack
                        .layout()
                        .group_offset(main_group)
                        .expect("layers group offset");
                    let config = match stack_config {
                        Some(cfg) => cfg,
                        None => {
                            let mut cfg = BlockStackConfig::resident_default();
                            if let Some((branch, policy)) = pag.and_then(|p| {
                                p.to_block_stack_policy(self.cfg.n_layers, main_offset, x_len)
                            }) {
                                cfg = cfg.with_branch(branch).with_perturbation(policy);
                            }
                            cfg
                        }
                    };
                    let (out, diag) = stack.run_resident(
                        main_group,
                        &self.layers,
                        &config,
                        &cancel,
                        unified,
                        hooks,
                        |layer, state, _kv, ctx| {
                            let pag_x_len = match ctx.perturbation {
                                BlockPerturbationAction::Attention(
                                    AttnPerturbationSerde::PagPrefix { prefix_len },
                                ) => Some(prefix_len as i32),
                                _ => None,
                            };
                            layer.forward_quantum_guided(
                                &state, freqs, &t_emb, plan, pag_x_len, nag, 0, Ok,
                            )
                        },
                    )?;
                    total_diag.merge(diag);
                    out
                }
            }
            Some(window) => {
                let (out, diag) = self.run_windowed_layers_guided_with_hooks(
                    unified,
                    freqs,
                    &t_emb,
                    x_len,
                    plan,
                    pag,
                    nag,
                    window,
                    stack_config,
                    hooks,
                    &|_, _| 0,
                    &mut |state, _| Ok(state.clone()),
                )?;
                total_diag.merge(diag);
                out
            }
        };

        // Final layer + unpatchify (only the real image tokens survive).
        let vel = self.output_quantum(&unified, &t_emb, x_len, prep.x_size)?;
        Ok((vel, total_diag))
    }

    /// The timestep embedding and the image stream's patchify / `x_embedder` / pad tokens, as one
    /// iOS quantum (priced by [`Self::embed_bytes`]). Returns `(t_emb, x_emb [1, N, D])`.
    pub(crate) fn embed_quantum(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
    ) -> Result<(Array, Array)> {
        if mlx_gen::ios_quantum::enabled() {
            mlx_gen::ios_quantum::before(
                crate::quantum::DIT_EMBED,
                self.embed_bytes(x, prep.img_pad, mlx_gen::ios_quantum::Backend::current()),
            )?;
        }
        let t = Array::from_slice(&[timestep * self.cfg.t_scale], &[1]);
        let t_emb = self.t_embedder.forward(&t)?;

        // Image stream: patchify (the only value-dependent step) -> embed -> pad.
        let x_tokens = self.patchify_image_tokens(x, prep.img_pad)?;
        let mut x_emb = self.x_embedder.forward(&x_tokens)?;
        x_emb = apply_pad(&x_emb, &prep.x_keep, &self.x_pad_token)?;
        let x_emb = x_emb.expand_dims(0)?;
        if mlx_gen::ios_quantum::enabled() {
            mlx_gen::ios_quantum::finish(crate::quantum::DIT_EMBED, &[&t_emb, &x_emb])?;
        }
        Ok((t_emb, x_emb))
    }

    /// [`Self::embed_quantum`]'s counted price over latent `x` (`[C, F, H, W]`), new buffers (each
    /// page-rounded as allocated):
    /// * the timestep MLP's small vectors (sinusoid args, cos, sin, concat, `linear1`, SiLU,
    ///   `linear2`: 7 rows of the widest of them, f32);
    /// * the patch tokens' transposed copy (`[N, p²C]` at the latent's width) and, when the token
    ///   count pads, the f32 zero rows and the padded concatenation;
    /// * `x_embedder`'s output (`[N, D]` at its promoted width) and the pad merge's two products
    ///   (at the pad token's promoted width; the sum donates);
    /// * the dense `x_embedder` weight's stream-width copy and any adapter residuals on it.
    pub(crate) fn embed_bytes(
        &self,
        x: &Array,
        img_pad: i32,
        _backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        use crate::quantum::{ab, u};
        let sh = x.shape();
        let (pf, ph, pw) = (
            self.cfg.f_patch_size,
            self.cfg.patch_size,
            self.cfg.patch_size,
        );
        let n0 = u((sh[1] / pf) * (sh[2] / ph) * (sh[3] / pw));
        let n = n0 + u(img_pad);
        let patch = u(pf * ph * pw * sh[0]);
        let dim = u(self.cfg.dim);
        let widest = self
            .t_embedder
            .widths()
            .into_iter()
            .chain([u(self.cfg.frequency_embedding_size)])
            .max()
            .unwrap_or(0);
        let xw = x.item_size() as u64;
        let tokens = ab(xw, &[n0, patch])
            + if img_pad > 0 {
                ab(4, &[u(img_pad), patch]) + ab(4, &[n, patch])
            } else {
                0
            };
        let token_dtype = if img_pad > 0 {
            mlx_rs::Dtype::Float32
        } else {
            x.dtype()
        };
        let emb = crate::quantum::linear_out_dtype(&self.x_embedder, token_dtype);
        let lin = [&self.x_embedder];
        (7 * ab(4, &[1, widest]))
            .saturating_add(tokens)
            .saturating_add(ab(mlx_gen::ios_quantum::dtype_bytes(emb), &[n, dim]))
            .saturating_add(2 * ab(crate::quantum::pad_width(emb, &self.x_pad_token), &[n, dim]))
            .saturating_add(crate::quantum::promoted_weight_bytes(
                &lin,
                mlx_gen::ios_quantum::dtype_bytes(token_dtype),
            ))
            .saturating_add(crate::quantum::adapter_bytes(
                &lin,
                n,
                mlx_gen::ios_quantum::dtype_bytes(token_dtype),
            ))
    }

    /// Convenience for the macOS quantum proof's complete prepared caption.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn caption_quantum(&self, prep: &Prepared) -> Result<Array> {
        self.caption_quantum_parts(&prep.cap_tokens, &prep.cap_keep)
    }

    /// The caption stream's RMSNorm / `cap_embedder` / pad tokens, as one iOS quantum (priced by
    /// [`Self::caption_bytes`]). Returns `cap_emb [1, C, D]`.
    pub(crate) fn caption_quantum_parts(
        &self,
        cap_tokens: &Array,
        cap_keep: &Array,
    ) -> Result<Array> {
        let scratch = if mlx_gen::ios_quantum::enabled() {
            self.caption_bytes(cap_tokens, mlx_gen::ios_quantum::Backend::current())
        } else {
            0
        };
        mlx_gen::ios_quantum::run(crate::quantum::DIT_CAPTION, scratch, || {
            let cap_normed = rms_norm(cap_tokens, &self.cap_norm_w, self.cfg.norm_eps)?;
            let mut cap_emb = self.cap_linear.forward(&cap_normed)?;
            cap_emb = apply_pad(&cap_emb, cap_keep, &self.cap_pad_token)?;
            Ok(cap_emb.expand_dims(0)?)
        })
    }

    /// [`Self::caption_quantum_parts`]'s counted price over `cap_tokens` (`[C, cap_dim]`, f32): the
    /// RMSNorm ([`crate::quantum::rms_units`]); `cap_linear`'s output and the pad merge's two
    /// products (`[C, D]` at their promoted widths); the dense projection's copy and any adapter
    /// residuals.
    pub(crate) fn caption_bytes(
        &self,
        cap_tokens: &Array,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        use crate::quantum::{ab, u};
        let sh = cap_tokens.shape();
        let (c, cap_dim, dim) = (u(sh[0]), u(sh[1]), u(self.cfg.dim));
        let cw = cap_tokens.item_size() as u64;
        let emb = crate::quantum::linear_out_dtype(&self.cap_linear, cap_tokens.dtype());
        let lin = [&self.cap_linear];
        crate::quantum::rms_units(backend)
            .saturating_mul(ab(cw, &[c, cap_dim]))
            .saturating_add(ab(mlx_gen::ios_quantum::dtype_bytes(emb), &[c, dim]))
            .saturating_add(
                2 * ab(
                    crate::quantum::pad_width(emb, &self.cap_pad_token),
                    &[c, dim],
                ),
            )
            .saturating_add(crate::quantum::promoted_weight_bytes(&lin, cw))
            .saturating_add(crate::quantum::adapter_bytes(&lin, c, cw))
    }

    /// The image + caption concatenation into the unified stream (+ the training-only caption cast),
    /// as one iOS quantum ([`unify_bytes`]).
    pub(crate) fn unify_quantum(&self, x_emb: &Array, cap_emb: &Array) -> Result<Array> {
        mlx_gen::ios_quantum::run(
            crate::quantum::DIT_UNIFY,
            unify_bytes(x_emb, cap_emb),
            || {
                let cap_emb = match self.train_unify_dtype {
                    Some(dt) => cap_emb.as_dtype(dt)?,
                    None => cap_emb.clone(),
                };
                Ok(concatenate_axis(&[x_emb, &cap_emb], 1)?)
            },
        )
    }

    /// The final layer, unpatchify and velocity negation, as one iOS quantum (priced by
    /// [`Self::output_bytes`]).
    pub(crate) fn output_quantum(
        &self,
        unified: &Array,
        t_emb: &Array,
        x_len: i32,
        x_size: (i32, i32, i32),
    ) -> Result<Array> {
        let scratch = if mlx_gen::ios_quantum::enabled() {
            self.output_bytes(unified, mlx_gen::ios_quantum::Backend::current())
        } else {
            0
        };
        mlx_gen::ios_quantum::run(crate::quantum::DIT_OUTPUT, scratch, || {
            let unified = self.final_layer.forward(unified, t_emb)?;
            let embed_dim = unified.shape()[2];
            let head = unified
                .reshape(&[unified.shape()[1], embed_dim])? // drop batch dim (size 1)
                .take_axis(row_indices(x_len), 0)?; // (x_len, embed_dim)
            let out = self.unpatchify(&head, x_size)?;
            Ok(out.multiply(Array::from_slice(&[-1.0f32], &[1]))?)
        })
    }

    /// [`Self::output_quantum`]'s counted price over `unified` (`[1, L, D]`): the final LayerNorm
    /// ([`crate::quantum::rms_units`]: one fused kernel, its composed buffers on the CPU) and the
    /// scale product (`[1, L, D]` at the stream width); the projection, the image-row gather, the
    /// unpatchify gather's transposed copy and the negation (`[L, p²C]`, f32); the adaLN modulation's
    /// small vectors; the dense projections' largest copy and adapter residuals.
    pub(crate) fn output_bytes(
        &self,
        unified: &Array,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        use crate::quantum::{ab, u};
        let sh = unified.shape();
        let (l, d) = (u(sh[1]), u(sh[2]));
        let eb = (unified.item_size() as u64).max(4);
        let patch = u(self.cfg.f_patch_size
            * self.cfg.patch_size
            * self.cfg.patch_size
            * self.cfg.in_channels);
        let lins = self.final_layer.projections();
        (crate::quantum::rms_units(backend) + 1)
            .saturating_mul(ab(eb, &[1, l, d]))
            .saturating_add(4 * ab(4, &[l, patch]))
            .saturating_add(4 * ab(4, &[1, d]))
            .saturating_add(crate::quantum::promoted_weight_bytes(&lins, eb))
            .saturating_add(crate::quantum::adapter_bytes(&lins, l, eb))
    }

    /// Rung 4's unified stack: walk the 30 blocks in windows, materializing each window's weights from
    /// the snapshot, running them, and releasing them before advancing.
    ///
    /// The lifecycle (open → apply → **materialize the carried state** → drop → release cache, with a
    /// cancellation check at every window boundary) belongs entirely to
    /// [`mlx_gen::block_residency::run_windowed`]. Nothing here re-implements it: SC-15750 measured
    /// that hand-rolling the drop-before-eval order frees *nothing* while still producing correct
    /// images (238.4 MiB vs 8.0 MiB at window = 1), so a family-local copy of this loop is a silent
    /// failure waiting to happen.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_windowed_layers_with_hints_and_pag(
        &self,
        unified: Array,
        unified_freqs: &Array,
        t_emb: &Array,
        x_len: i32,
        plan: AttentionPlan<'_>,
        pag: Option<crate::attention::PagStepContext<'_>>,
        window: crate::residency::BlockWindow<'_>,
        after_bytes: &dyn Fn(usize, &Array) -> u64,
        after_block: &mut dyn FnMut(&Array, usize) -> Result<Array>,
    ) -> Result<Array> {
        self.run_windowed_layers_guided(
            unified,
            unified_freqs,
            t_emb,
            x_len,
            plan,
            pag,
            None,
            window,
            after_bytes,
            after_block,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_windowed_layers_guided(
        &self,
        unified: Array,
        unified_freqs: &Array,
        t_emb: &Array,
        x_len: i32,
        plan: AttentionPlan<'_>,
        pag: Option<crate::attention::PagStepContext<'_>>,
        nag: Option<NagInputs<'_>>,
        window: crate::residency::BlockWindow<'_>,
        after_bytes: &dyn Fn(usize, &Array) -> u64,
        after_block: &mut dyn FnMut(&Array, usize) -> Result<Array>,
    ) -> Result<Array> {
        let (out, _) = self.run_windowed_layers_guided_with_hooks(
            unified,
            unified_freqs,
            t_emb,
            x_len,
            plan,
            pag,
            nag,
            window,
            None,
            &mut NoopBlockHooks,
            after_bytes,
            after_block,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_windowed_layers_guided_with_hooks<H>(
        &self,
        unified: Array,
        unified_freqs: &Array,
        t_emb: &Array,
        x_len: i32,
        plan: AttentionPlan<'_>,
        pag: Option<crate::attention::PagStepContext<'_>>,
        nag: Option<NagInputs<'_>>,
        window: crate::residency::BlockWindow<'_>,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
        after_bytes: &dyn Fn(usize, &Array) -> u64,
        after_block: &mut dyn FnMut(&Array, usize) -> Result<Array>,
    ) -> Result<(Array, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Array>,
    {
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Msg(
                "z-image: bounded transformer residency was requested but this transformer has no \
                 re-openable weights source (a ComfyUI / in-memory load); the contract declares rung \
                 4 unavailable for such a load"
                    .to_owned(),
            )
        })?;
        // The plan, the resident stack and the stream must all describe the same 30 blocks. A
        // disagreement would silently skip or double-run layers, so it is an error rather than a
        // clamp.
        if window.plan.n_blocks() != self.layers.len() || stream.n_blocks() != self.layers.len() {
            return Err(mlx_gen::Error::Msg(format!(
                "z-image: block plan covers {} blocks and the stream {}, but the unified stack has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.layers.len()
            )));
        }
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let main_group = stack
            .layout()
            .group_index("layers")
            .expect("z_image layout declares layers group");
        let main_offset = stack
            .layout()
            .group_offset(main_group)
            .expect("layers group offset");
        let config = match stack_config {
            Some(cfg) => cfg
                .with_window(Some(window.plan.window()))
                .with_cancel_per_block(false),
            None => {
                let mut cfg =
                    BlockStackConfig::windowed(window.plan.window()).with_cancel_per_block(false);
                if let Some((branch, policy)) =
                    pag.and_then(|p| p.to_block_stack_policy(self.cfg.n_layers, main_offset, x_len))
                {
                    cfg = cfg.with_branch(branch).with_perturbation(policy);
                }
                cfg
            }
        };
        stack.run_streamed_state(
            main_group,
            &config,
            window.cancel,
            unified,
            hooks,
            || stream.open(),
            |view, i| stream.materialize_counted(view, i),
            |(block, read_bytes), cur, _kv, ctx| {
                let i = ctx.local_index;
                let extra = read_bytes.saturating_add(after_bytes(i, &cur));
                let pag_x_len = match ctx.perturbation {
                    BlockPerturbationAction::Attention(AttnPerturbationSerde::PagPrefix {
                        prefix_len,
                    }) => Some(prefix_len as i32),
                    _ => None,
                };
                block.forward_quantum_guided(
                    &cur,
                    unified_freqs,
                    t_emb,
                    plan,
                    pag_x_len,
                    nag,
                    extra,
                    |out| after_block(&out, i),
                )
            },
        )
    }

    /// Training forward with **per-main-block gradient checkpointing** (sc-4874). Identical compute
    /// to [`forward_with`](Self::forward_with), but each of the main `layers` runs inside an
    /// `mlx::checkpoint` segment whose explicit inputs are the block hidden state plus that block's
    /// trainable LoRA factors — so the reverse pass recomputes the block instead of retaining its
    /// activations (bounding the first-step working set), while gradients still flow to the LoRA
    /// params. The pre-main embedders/refiners and the final layer run normally (their LoRA, if any,
    /// is installed on `self` by the caller and trains through ordinary autograd); the long unified
    /// stack is where the activation memory concentrates, so that is what is checkpointed.
    ///
    /// `params` is the live trainable factor map; `main_block_local_targets[i]` lists the
    /// adapter-routable LOCAL paths (e.g. `"attention.to_q"`) trained on main block `i`, in the order
    /// their factors are threaded as checkpoint inputs. Blocks with no trained targets still run
    /// checkpointed (hidden-only input) so the whole stack is uniformly recompute-on-backward.
    #[cfg(feature = "training")]
    pub(crate) fn forward_with_main_checkpointed(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
        params: &LoraParams,
        main_block_local_targets: &[Vec<String>],
        alpha: f32,
    ) -> Result<Array> {
        struct ZImageCheckpointHook<'a> {
            layers: &'a [ZImageTransformerBlock],
            freqs: &'a Array,
            t_emb: &'a Array,
            params: &'a LoraParams,
            main_block_local_targets: &'a [Vec<String>],
            alpha: f32,
        }

        impl BlockStackHooks<Array> for ZImageCheckpointHook<'_> {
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
                // backward recompute runs after this method's frame is gone; a borrow of `self`
                // would dangle. `set_adapters` inside the closure replaces whatever the clone
                // carried with the explicit-input LoRA, so any adapters the caller installed on
                // `self.layers` are moot.
                let mut blk = self.layers[i].clone();
                let locals = self
                    .main_block_local_targets
                    .get(i)
                    .cloned()
                    .unwrap_or_default();
                let freqs = self.freqs.clone();
                let te = self.t_emb.clone();

                // Threaded inputs: [hidden, a_0, b_0, a_1, b_1, ...] (raw `[r,in]`/`[out,r]` factors).
                let mut inputs: Vec<Array> = Vec::with_capacity(1 + 2 * locals.len());
                inputs.push(state);
                for local in &locals {
                    let ak = format!("layers.{i}.{local}.lora_a");
                    let bk = format!("layers.{i}.{local}.lora_b");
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
                    // fold, scale=1)` `install_training_lora` applies — so the checkpointed block
                    // forward is numerically identical to the installed-adapter path, and grads
                    // route to `inp`. Dtype-following on the hidden state (sc-4887): under the bf16
                    // training cast the f32 factors must join the bf16 stream or every adapted
                    // Linear re-promotes the block to f32. No-op in f32 mode; grads flow back f32
                    // through the astype VJP.
                    let dt = inp[0].dtype();
                    for (j, local) in locals.iter().enumerate() {
                        let a = inp[1 + 2 * j].t().as_dtype(dt)?; // [r,in] -> [in,r]
                        let rank = a.shape()[1] as f32;
                        let b = inp[2 + 2 * j]
                            .t() // [out,r] -> [r,out]
                            .multiply(Array::from_slice(&[alpha_c / rank], &[1]))?
                            .as_dtype(dt)?;
                        let segs: Vec<&str> = local.split('.').collect();
                        blk.adaptable_mut(&segs)
                            .ok_or_else(|| {
                                Exception::custom(format!(
                                    "checkpoint LoRA target not found: {local}"
                                ))
                            })?
                            .set_training_adapters(vec![Adapter::Lora { a, b, scale: 1.0 }]);
                    }
                    let out = blk
                        .forward(&inp[0], &freqs, &te)
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    Ok(vec![out])
                });
                let outputs = seg(&inputs)
                    .map_err(mlx_gen::Error::from)
                    .map_err(mlx_gen::gen_core::Error::from)?;
                outputs.into_iter().next().ok_or_else(|| {
                    mlx_gen::gen_core::Error::Msg(
                        "z-image: checkpoint block produced no output".into(),
                    )
                })
            }
        }

        let t = Array::from_slice(&[timestep * self.cfg.t_scale], &[1]);
        let t_emb = self.t_embedder.forward(&t)?;
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let cancel = mlx_gen::CancelFlag::default();
        let resident_cfg = BlockStackConfig::resident_default();

        // Image + caption streams + refiners — identical to `forward_with` (not checkpointed).
        let x_tokens = self.patchify_image_tokens(x, prep.img_pad)?;
        let mut x_emb = self.x_embedder.forward(&x_tokens)?;
        x_emb = apply_pad(&x_emb, &prep.x_keep, &self.x_pad_token)?;
        let x_emb = x_emb.expand_dims(0)?;
        let x_emb = if self.noise_refiner.is_empty() {
            x_emb
        } else {
            let group_idx = stack
                .layout()
                .group_index("noise_refiner")
                .expect("z_image layout declares noise_refiner group");
            let (out, _) = stack.run_resident(
                group_idx,
                &self.noise_refiner,
                &resident_cfg,
                &cancel,
                x_emb,
                &mut NoopBlockHooks,
                |layer, state, _kv, _ctx| layer.forward(&state, &prep.x_freqs, &t_emb),
            )?;
            out
        };
        let cap_normed = rms_norm(&prep.cap_tokens, &self.cap_norm_w, self.cfg.norm_eps)?;
        let mut cap_emb = self.cap_linear.forward(&cap_normed)?;
        cap_emb = apply_pad(&cap_emb, &prep.cap_keep, &self.cap_pad_token)?;
        let cap_emb = cap_emb.expand_dims(0)?;
        let cap_emb = if self.context_refiner.is_empty() {
            cap_emb
        } else {
            let group_idx = stack
                .layout()
                .group_index("context_refiner")
                .expect("z_image layout declares context_refiner group");
            let (out, _) = stack.run_resident(
                group_idx,
                &self.context_refiner,
                &resident_cfg,
                &cancel,
                cap_emb,
                &mut NoopBlockHooks,
                |layer, state, _kv, _ctx| layer.forward(&state, &prep.cap_freqs),
            )?;
            out
        };

        let cap_emb = match self.train_unify_dtype {
            Some(dt) => cap_emb.as_dtype(dt)?,
            None => cap_emb,
        };
        let x_len = x_emb.shape()[1];
        let unified = concatenate_axis(&[&x_emb, &cap_emb], 1)?;

        // Main stack — each block checkpointed through `BlockStackHooks::checkpoint`.
        let unified = if self.layers.is_empty() {
            unified
        } else {
            let main_group = stack
                .layout()
                .group_index("layers")
                .expect("z_image layout declares layers group");
            let ckpt_cfg = BlockStackConfig::resident_default()
                .with_checkpoint(BlockCheckpointPolicy::EveryBlock);
            let mut ckpt_hook = ZImageCheckpointHook {
                layers: &self.layers,
                freqs: &prep.unified_freqs,
                t_emb: &t_emb,
                params,
                main_block_local_targets,
                alpha,
            };
            let (out, _) = stack.run_resident(
                main_group,
                &self.layers,
                &ckpt_cfg,
                &cancel,
                unified,
                &mut ckpt_hook,
                |layer, state, _kv, _ctx| layer.forward(&state, &prep.unified_freqs, &t_emb),
            )?;
            out
        };

        // Final layer + unpatchify — identical to `forward_with`.
        let unified = self.final_layer.forward(&unified, &t_emb)?;
        let embed_dim = unified.shape()[2];
        let head = unified
            .reshape(&[unified.shape()[1], embed_dim])?
            .take_axis(row_indices(x_len), 0)?;
        let out = self.unpatchify(&head, prep.x_size)?;
        Ok(out.multiply(Array::from_slice(&[-1.0f32], &[1]))?)
    }

    /// Number of main transformer layers in the config (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn num_main_layers(&self) -> usize {
        self.cfg.n_layers
    }

    /// Release all resident main `layers` once 1-block-window training streaming is armed
    /// (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn release_resident_layers(&mut self) -> usize {
        let count = self.layers.len();
        self.layers.clear();
        self.layers.shrink_to_fit();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Re-materialize resident main `layers` from `source` (used around periodic preview rendering
    /// while 1-block-window streaming is enabled, `SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn restore_layers_from_source(
        &mut self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
        weight_prefix: &str,
    ) -> Result<()> {
        let n = self.num_main_layers();
        if self.layers.len() == n {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(n);
        for layer in 0..n {
            layers.push(self.load_train_layer(Some(source), weight_prefix, layer)?);
        }
        self.layers = layers;
        Ok(())
    }

    /// Run pre-main embedders + `noise_refiner` + `context_refiner`, returning
    /// `(unified, t_emb, x_len)` (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn train_pre_main(
        &self,
        prep: &Prepared,
        x: &Array,
        timestep: f32,
    ) -> Result<(Array, Array, i32)> {
        let t = Array::from_slice(&[timestep * self.cfg.t_scale], &[1]);
        let t_emb = self.t_embedder.forward(&t)?;
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let cancel = mlx_gen::CancelFlag::default();
        let resident_cfg = BlockStackConfig::resident_default();

        let x_tokens = self.patchify_image_tokens(x, prep.img_pad)?;
        let mut x_emb = self.x_embedder.forward(&x_tokens)?;
        x_emb = apply_pad(&x_emb, &prep.x_keep, &self.x_pad_token)?;
        let x_emb = x_emb.expand_dims(0)?;
        let x_emb = if self.noise_refiner.is_empty() {
            x_emb
        } else {
            let group_idx = stack
                .layout()
                .group_index("noise_refiner")
                .expect("z_image layout declares noise_refiner group");
            let (out, _) = stack.run_resident(
                group_idx,
                &self.noise_refiner,
                &resident_cfg,
                &cancel,
                x_emb,
                &mut NoopBlockHooks,
                |layer, state, _kv, _ctx| layer.forward(&state, &prep.x_freqs, &t_emb),
            )?;
            out
        };
        let cap_normed = rms_norm(&prep.cap_tokens, &self.cap_norm_w, self.cfg.norm_eps)?;
        let mut cap_emb = self.cap_linear.forward(&cap_normed)?;
        cap_emb = apply_pad(&cap_emb, &prep.cap_keep, &self.cap_pad_token)?;
        let cap_emb = cap_emb.expand_dims(0)?;
        let cap_emb = if self.context_refiner.is_empty() {
            cap_emb
        } else {
            let group_idx = stack
                .layout()
                .group_index("context_refiner")
                .expect("z_image layout declares context_refiner group");
            let (out, _) = stack.run_resident(
                group_idx,
                &self.context_refiner,
                &resident_cfg,
                &cancel,
                cap_emb,
                &mut NoopBlockHooks,
                |layer, state, _kv, _ctx| layer.forward(&state, &prep.cap_freqs),
            )?;
            out
        };
        let cap_emb = match self.train_unify_dtype {
            Some(dt) => cap_emb.as_dtype(dt)?,
            None => cap_emb,
        };
        let x_len = x_emb.shape()[1];
        let unified = concatenate_axis(&[&x_emb, &cap_emb], 1)?;
        Ok((unified, t_emb, x_len))
    }

    /// Run post-main `final_layer` + unpatchify + negate (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn train_post_main(
        &self,
        unified: &Array,
        t_emb: &Array,
        x_len: i32,
        prep: &Prepared,
    ) -> Result<Array> {
        let unified = self.final_layer.forward(unified, t_emb)?;
        let embed_dim = unified.shape()[2];
        let head = unified
            .reshape(&[unified.shape()[1], embed_dim])?
            .take_axis(row_indices(x_len), 0)?;
        let out = self.unpatchify(&head, prep.x_size)?;
        Ok(out.multiply(Array::from_slice(&[-1.0f32], &[1]))?)
    }

    /// Load a single Z-Image main layer on demand for 1-block-window streaming (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn load_train_layer(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        weight_prefix: &str,
        index: usize,
    ) -> Result<ZImageTransformerBlock> {
        if let Some(src) = source {
            let mut view = src.open_view()?;
            let key = if weight_prefix.is_empty() {
                format!("layers.{index}")
            } else {
                format!("{weight_prefix}.layers.{index}")
            };
            let mut blk = ZImageTransformerBlock::from_weights(&view, &key, self.cfg.block_cfg())?;
            if let Some(bits) = self.runtime_quant_bits {
                blk.quantize(bits)?;
            }
            if self.train_unify_dtype.is_some() || self.is_quantized() {
                blk.cast_weights(self.train_unify_dtype.unwrap_or(mlx_rs::Dtype::Float32))?;
            }
            view.materialize_accessed()?;
            view.remove_accessed();
            return Ok(blk);
        }
        self.layers.get(index).cloned().ok_or_else(|| {
            mlx_gen::Error::Msg(format!(
                "z-image block swap: layer {index} is neither streamed nor resident"
            ))
        })
    }

    /// Run one Z-Image main layer with explicit trainable LoRA factors (`SW-7433`).
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_train_layer(
        index: usize,
        blk: &mut ZImageTransformerBlock,
        state: &[Array],
        freqs: &Array,
        t_emb: &Array,
        locals: &[String],
        bparams: &LoraParams,
        alpha: f32,
    ) -> MlxResult<Vec<Array>> {
        let dt = state[0].dtype();
        for local in locals {
            let ak = format!("layers.{index}.{local}.lora_a");
            let bk = format!("layers.{index}.{local}.lora_b");
            let a_raw = bparams
                .get(ak.as_str())
                .ok_or_else(|| Exception::custom(format!("LoRA param missing: {ak}")))?;
            let b_raw = bparams
                .get(bk.as_str())
                .ok_or_else(|| Exception::custom(format!("LoRA param missing: {bk}")))?;
            let a = a_raw.t().as_dtype(dt)?;
            let rank = a.shape()[1] as f32;
            let b = b_raw
                .t()
                .multiply(Array::from_slice(&[alpha / rank], &[1]))?
                .as_dtype(dt)?;
            let segs: Vec<&str> = local.split('.').collect();
            blk.adaptable_mut(&segs)
                .ok_or_else(|| {
                    Exception::custom(format!("checkpoint LoRA target not found: {local}"))
                })?
                .set_training_adapters(vec![Adapter::Lora { a, b, scale: 1.0 }]);
        }
        let out = blk
            .forward(&state[0], freqs, t_emb)
            .map_err(|e| Exception::custom(e.to_string()))?;
        Ok(vec![out])
    }

    /// `x`: latent `(C, F, H, W)`; `cap_feats`: `(cap_len, cap_feat_dim)`; `timestep` in `[0,1]`.
    /// Returns the latent-shaped velocity `(C, F, H, W)`. Single-shot convenience: builds the
    /// `Prepared` and runs one `forward_with` — bit-identical to caching
    /// `prepare` across steps, since the prep depends only on the (loop-constant) dims + caption.
    pub fn forward(&self, x: &Array, timestep: f32, cap_feats: &Array) -> Result<Array> {
        self.forward_budgeted(x, timestep, cap_feats, AttentionPlan::UNBOUNDED)
    }

    /// [`forward`](Self::forward) under an explicit [`AttentionPlan`] — the public, DiT-level entry for
    /// ladder rung 3 (SC-15615) and the direct analog of `candle_gen_z_image`'s public
    /// `ZImageTransformer::forward_with_attention_budget`.
    ///
    /// Exists as a public surface (rather than only the `pub(crate)`
    /// `forward_with_budgeted`) so the equivalence and
    /// plan-threading tests can drive one whole DiT forward without standing up a denoise loop —
    /// mirroring the CUDA twin's `attention_query_chunking_matches_the_unbounded_forward`.
    pub fn forward_budgeted(
        &self,
        x: &Array,
        timestep: f32,
        cap_feats: &Array,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        let sh = x.shape();
        let prep = self.prepare((sh[0], sh[1], sh[2], sh[3]), cap_feats)?;
        self.forward_with_budgeted(&prep, x, timestep, plan)
    }

    /// [`forward_budgeted`](Self::forward_budgeted) with a bounded transformer-residency window —
    /// the public, DiT-level entry for ladder rung 4 (SC-15754).
    ///
    /// `window_size` is the number of consecutive unified blocks held materialized at once; a size at
    /// or above the stack degenerates to one all-covering window, which is the resident schedule run
    /// through the same code path (that is deliberately available, so a parity test compares the
    /// windowed forward against the *same* driver rather than a second implementation).
    ///
    /// Exists as a public surface — rather than only the `pub(crate)` windowed forward — so the
    /// equivalence, adapter-identity and cancellation tests can drive one whole DiT forward without
    /// standing up a denoise loop, mirroring the rung-3 `forward_budgeted` entry.
    pub fn forward_windowed(
        &self,
        x: &Array,
        timestep: f32,
        cap_feats: &Array,
        plan: AttentionPlan<'_>,
        window_size: usize,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<Array> {
        let sh = x.shape();
        let prep = self.prepare((sh[0], sh[1], sh[2], sh[3]), cap_feats)?;
        let block_plan = mlx_gen::block_residency::BlockPlan::new(self.layers.len(), window_size)?;
        self.forward_with_rungs(
            &prep,
            x,
            timestep,
            plan,
            Some(crate::residency::BlockWindow {
                plan: block_plan,
                cancel,
            }),
        )
    }

    /// Step-invariant half of [`patchify`](Self::patchify): the caption + image position-ids, keep
    /// masks, padded caption tokens, and image-token padding — everything derived from the latent
    /// *dims* and the caption, but not the latent *values*. Hoisted so a denoise loop can build it
    /// once (F-042); [`patchify`](Self::patchify) and [`prepare`](Self::prepare) both call it.
    pub(crate) fn patchify_meta(
        &self,
        dims: (i32, i32, i32, i32),
        cap_feats: &Array,
    ) -> Result<PatchMeta> {
        let (pf, ph, pw) = (
            self.cfg.f_patch_size,
            self.cfg.patch_size,
            self.cfg.patch_size,
        );
        let (_c, f, h, w) = dims;
        let (ft, ht, wt) = (f / pf, h / ph, w / pw);

        // Caption: pad to a multiple of 32; pos ids = [(1+i), 0, 0]; keep-mask zeros padding.
        let cap_ori = cap_feats.shape()[0];
        let (cap_pos, cap_keep, cap_pad) = caption_pos_keep(cap_ori);
        let cap_total = cap_ori + cap_pad;
        let cap_tokens = pad_rows(cap_feats, cap_pad)?;

        // Image: pos ids start after the caption block; pad the token count to a multiple of 32.
        let (img_pos, img_keep, img_pad) = image_pos_keep(ft, ht, wt, cap_total);
        let img_total = ft * ht * wt + img_pad;

        Ok(PatchMeta {
            cap_tokens,
            x_size: (f, h, w),
            x_pos_ids: Array::from_slice(&img_pos, &[img_total, 3]),
            cap_pos_ids: Array::from_slice(&cap_pos, &[cap_total, 3]),
            x_keep: Array::from_slice(&img_keep, &[img_total, 1]),
            cap_keep: Array::from_slice(&cap_keep, &[cap_total, 1]),
            img_pad,
        })
    }

    /// Per-step half of [`patchify`](Self::patchify): reshape the latent `(C,F,H,W)` into patch
    /// tokens `(ft·ht·wt, pF·pH·pW·C)` and pad to the multiple-of-32 count from `patchify_meta`.
    /// This is the only part of patchify that depends on the latent *values*.
    pub(crate) fn patchify_image_tokens(&self, image: &Array, img_pad: i32) -> Result<Array> {
        let (pf, ph, pw) = (
            self.cfg.f_patch_size,
            self.cfg.patch_size,
            self.cfg.patch_size,
        );
        let sh = image.shape();
        let (c, f, h, w) = (sh[0], sh[1], sh[2], sh[3]);
        let (ft, ht, wt) = (f / pf, h / ph, w / pw);
        let tokens = image
            .reshape(&[c, ft, pf, ht, ph, wt, pw])
            .and_then(|t| t.transpose_axes(&[1, 3, 5, 2, 4, 6, 0]))
            .and_then(|t| t.reshape(&[ft * ht * wt, pf * ph * pw * c]))?;
        pad_rows(&tokens, img_pad)
    }

    pub(crate) fn unpatchify(&self, x: &Array, size: (i32, i32, i32)) -> Result<Array> {
        let (pf, ph, pw) = (
            self.cfg.f_patch_size,
            self.cfg.patch_size,
            self.cfg.patch_size,
        );
        let (f, h, w) = size;
        let oc = self.cfg.in_channels;
        let ori = (f / pf) * (h / ph) * (w / pw);
        Ok(x.take_axis(row_indices(ori), 0)? // drop any padding tokens
            .reshape(&[f / pf, h / ph, w / pw, pf, ph, pw, oc])?
            .transpose_axes(&[6, 0, 3, 1, 4, 2, 5])?
            .reshape(&[oc, f, h, w])?)
    }
}

/// The step-invariant patchify metadata produced by `patchify_meta` — the caption/image position
/// ids, keep masks, padded caption tokens, and output size; everything except the value-dependent
/// `x_tokens` (which `patchify_image_tokens` produces per step). `img_pad` is the count of padding
/// image tokens, threaded to `patchify_image_tokens` so the per-step path pads identically.
pub(crate) struct PatchMeta {
    pub(crate) cap_tokens: Array,
    pub(crate) x_size: (i32, i32, i32),
    pub(crate) x_pos_ids: Array,
    pub(crate) cap_pos_ids: Array,
    pub(crate) x_keep: Array,
    pub(crate) cap_keep: Array,
    pub(crate) img_pad: i32,
}

pub(crate) struct NagPrepared {
    cap_tokens: Array,
    cap_keep: Array,
    cap_freqs: Array,
    freqs: Array,
    layout: NagLayout,
    /// Set when the layout counts the image pad twice.
    negative_pad_freqs: Option<Array>,
}

/// Row roles of `[real image, image pad, positive caption, negative caption]`.
///
/// Pad rows follow positive attention. Captions of different length rotate them differently, so the
/// negative branch then gets its own copy of their keys, in front of its caption.
fn nag_layout(image: usize, pad: usize, positive: usize, negative: usize) -> Result<NagLayout> {
    Ok(if pad > 0 && positive != negative {
        NagLayout::new(
            [
                NagSpan::target(image),
                NagSpan::positive(pad + positive),
                NagSpan::negative(negative),
            ],
            [
                NagSpan::target(image),
                NagSpan::positive(pad + positive),
                NagSpan::negative(pad + negative),
            ],
        )
    } else {
        NagLayout::joint([
            NagSpan::target(image),
            NagSpan::shared(pad),
            NagSpan::positive(positive),
            NagSpan::negative(negative),
        ])
    }?)
}

/// Cached step-invariant forward inputs — the patchify metadata plus the gathered RoPE freqs — that
/// [`ZImageTransformer::forward_with`] reuses for every denoise step (F-042).
pub(crate) struct Prepared {
    pub(crate) cap_tokens: Array,
    pub(crate) x_size: (i32, i32, i32),
    pub(crate) x_keep: Array,
    pub(crate) cap_keep: Array,
    pub(crate) img_pad: i32,
    pub(crate) x_freqs: Array,
    pub(crate) cap_freqs: Array,
    pub(crate) unified_freqs: Array,
}

impl Prepared {
    /// Cast the image/unified-side float inputs (x + unified RoPE freqs) to `dtype` — the sc-4887
    /// bf16 training entry cast. The caption side (`cap_tokens`, `cap_freqs`) deliberately stays
    /// f32 — the caption entry runs full precision and joins the unified stack cast (see
    /// `ZImageTransformer::train_unify_dtype`). The keep masks are handled dtype-following inside
    /// `apply_pad`. Inference never calls this (its `Prepared` stays f32, KEEP-F32 / sc-2609).
    #[cfg(feature = "training")]
    pub(crate) fn cast_floats(&self, dtype: mlx_rs::Dtype) -> Result<Prepared> {
        Ok(Prepared {
            cap_tokens: self.cap_tokens.clone(),
            x_size: self.x_size,
            x_keep: self.x_keep.clone(),
            cap_keep: self.cap_keep.clone(),
            img_pad: self.img_pad,
            x_freqs: self.x_freqs.as_dtype(dtype)?,
            cap_freqs: self.cap_freqs.clone(),
            unified_freqs: self.unified_freqs.as_dtype(dtype)?,
        })
    }
}

/// Caption position-ids `[(1+i), 0, 0]` and keep-mask (1 for real tokens, 0 for padding), with the
/// pad count that rounds `cap_ori` up to a multiple of 32. Pure (no MLX) so the metadata arithmetic
/// is unit-testable.
pub(crate) fn caption_pos_keep(cap_ori: i32) -> (Vec<i32>, Vec<f32>, i32) {
    let cap_pad = (-(cap_ori as i64)).rem_euclid(32) as i32;
    let cap_total = cap_ori + cap_pad;
    let pos: Vec<i32> = (0..cap_total).flat_map(|i| [1 + i, 0, 0]).collect();
    let keep: Vec<f32> = (0..cap_total)
        .map(|i| if i < cap_ori { 1.0 } else { 0.0 })
        .collect();
    (pos, keep, cap_pad)
}

/// Image patch position-ids `[s0 + fi, hi, wi]` (raster `f,h,w` order, `s0 = cap_total + 1` so image
/// positions follow the caption block) and keep-mask, with the pad count rounding `ft·ht·wt` up to a
/// multiple of 32. Padding rows get pos id `[0,0,0]` and keep 0. Pure so it is unit-testable.
pub(crate) fn image_pos_keep(
    ft: i32,
    ht: i32,
    wt: i32,
    cap_total: i32,
) -> (Vec<i32>, Vec<f32>, i32) {
    let img_ori = ft * ht * wt;
    let img_pad = (-(img_ori as i64)).rem_euclid(32) as i32;
    let img_total = img_ori + img_pad;
    let s0 = cap_total + 1;
    let mut pos: Vec<i32> = Vec::with_capacity((img_total as i64 * 3) as usize);
    for fi in 0..ft {
        for hi in 0..ht {
            for wi in 0..wt {
                pos.extend_from_slice(&[s0 + fi, hi, wi]);
            }
        }
    }
    pos.extend(std::iter::repeat_n(0, (img_pad * 3) as usize));
    let keep: Vec<f32> = (0..img_total)
        .map(|i| if i < img_ori { 1.0 } else { 0.0 })
        .collect();
    (pos, keep, img_pad)
}

/// The unify quantum's counted price: the `[1, N + C, D]` concatenation at the wider stream's width,
/// plus the cast copy of the narrower stream when the two widths differ.
pub(crate) fn unify_bytes(x_emb: &Array, cap_emb: &Array) -> u64 {
    let width = x_emb.item_size().max(cap_emb.item_size()) as u64;
    let rows = (x_emb.shape()[1] + cap_emb.shape()[1]).max(0) as u64;
    let dim = x_emb.shape()[2].max(0) as u64;
    let units = 1 + u64::from(x_emb.dtype() != cap_emb.dtype());
    units * crate::quantum::ab(width, &[1, rows, dim])
}

/// `[0, 1, …, n-1]` as an int32 index array for `take_axis`.
pub(crate) fn row_indices(n: i32) -> Array {
    Array::from_slice(&(0..n).collect::<Vec<i32>>(), &[n])
}

/// Append `pad` zero rows to a 2-D `(N, D)` array. The pre-embed value of the padded rows is
/// irrelevant: after patch-embed, `apply_pad` overwrites their embeddings with the **learned** pad
/// token — NOT zero (see the module header) — so these appended rows are just placeholders. Zeros
/// match the fork's repeat-then-pad-token construction.
pub(crate) fn pad_rows(a: &Array, pad: i32) -> Result<Array> {
    if pad <= 0 {
        return Ok(a.clone());
    }
    let d = a.shape()[1];
    let zeros = Array::from_slice(&vec![0f32; (pad * d) as usize], &[pad, d]);
    Ok(concatenate_axis(&[a, &zeros], 0)?)
}

/// The Z-Image adapter key→module map — the Rust analog of the fork's `ZImageLoRAMapping`. Adapter
/// files address modules by their **trained (diffusers) path**; this routes those paths to the
/// crate's module tree, covering the full fork target surface: the three per-layer stacks
/// (`layers` / `noise_refiner` / `context_refiner`) and the six global targets. Per-block routing
/// is delegated to the block hosts (`attention.to_q/k/v`, `attention.to_out.0`,
/// `feed_forward.w1/w2/w3`, `adaLN_modulation.0`). Trained-file vs internal naming differences are
/// reconciled here (`all_x_embedder.{p}-{pf}`→`x_embedder`, `cap_embedder.1`→`cap_linear`,
/// `t_embedder.mlp.{0,2}`→`linear{1,2}`, `all_final_layer.{p}-{pf}.{linear,adaLN_modulation.1}`).
/// Pure target schema shared with the executable adapter host. Checkpoint aliases (notably final
/// adaLN adapter index 1 -> stored index 0) come from the same leaf resolver used by mutation.
pub(crate) fn adapter_header_targets(
    cfg: &ZImageTransformerConfig,
    include_globals: bool,
) -> Vec<(String, String)> {
    adapter_header_targets_for_counts(
        cfg,
        cfg.n_layers,
        cfg.n_refiner_layers,
        cfg.n_refiner_layers,
        include_globals,
    )
}
fn adapter_header_targets_for_counts(
    cfg: &ZImageTransformerConfig,
    layers: usize,
    noise: usize,
    context: usize,
    include_globals: bool,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (prefix, count, is_context) in [
        ("layers", layers, false),
        ("noise_refiner", noise, false),
        ("context_refiner", context, true),
    ] {
        let paths = if is_context {
            crate::context_block::adapter_target_paths()
        } else {
            crate::transformer_block::adapter_target_paths()
        };
        for index in 0..count {
            for path in &paths {
                let path = format!("{prefix}.{index}.{path}");
                out.push((path.clone(), path));
            }
        }
    }
    if include_globals {
        let embed = cfg.embed_key();
        let x = format!("all_x_embedder.{embed}");
        out.push((x.clone(), x));
        out.push(("cap_embedder.1".into(), "cap_embedder.1".into()));
        for path in crate::timestep_embedder::ADAPTER_TARGET_PATHS {
            let parts = path.split('.').collect::<Vec<_>>();
            let header = crate::timestep_embedder::adapter_header_path(&parts)
                .expect("native global schema");
            out.push((format!("t_embedder.{path}"), format!("t_embedder.{header}")));
        }
        for path in crate::final_layer::ADAPTER_TARGET_PATHS {
            let parts = path.split('.').collect::<Vec<_>>();
            let header =
                crate::final_layer::adapter_header_path(&parts).expect("native final schema");
            out.push((
                format!("all_final_layer.{embed}.{path}"),
                format!("all_final_layer.{embed}.{header}"),
            ));
        }
    }
    out
}

pub(crate) fn canonical_adapter_path(cfg: &ZImageTransformerConfig, path: &str) -> Option<String> {
    canonical_adapter_path_for_counts(
        cfg,
        cfg.n_layers,
        cfg.n_refiner_layers,
        cfg.n_refiner_layers,
        path,
    )
}
fn canonical_adapter_path_for_counts(
    cfg: &ZImageTransformerConfig,
    layers: usize,
    noise: usize,
    context: usize,
    path: &str,
) -> Option<String> {
    let parts = path.split('.').collect::<Vec<_>>();
    match parts.as_slice() {
        [kind @ ("layers" | "noise_refiner" | "context_refiner"), index, rest @ ..] => {
            let index = index.parse::<usize>().ok()?;
            let count = match *kind {
                "layers" => layers,
                "noise_refiner" => noise,
                _ => context,
            };
            if index >= count {
                return None;
            }
            let leaf = rest.join(".");
            let paths = if *kind == "context_refiner" {
                crate::context_block::adapter_target_paths()
            } else {
                crate::transformer_block::adapter_target_paths()
            };
            paths
                .iter()
                .any(|path| path == &leaf)
                .then(|| format!("{kind}.{index}.{leaf}"))
        }
        ["all_x_embedder", _] => Some(format!("all_x_embedder.{}", cfg.embed_key())),
        ["cap_embedder", "1"] => Some("cap_embedder.1".into()),
        ["t_embedder", rest @ ..] => crate::timestep_embedder::adapter_header_path(rest)
            .map(|_| format!("t_embedder.{}", rest.join("."))),
        ["all_final_layer", _, rest @ ..] => crate::final_layer::adapter_header_path(rest)
            .map(|_| format!("all_final_layer.{}.{}", cfg.embed_key(), rest.join("."))),
        _ => None,
    }
}

impl AdaptableHost for ZImageTransformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        let canonical = canonical_adapter_path_for_counts(
            &self.cfg,
            self.layers.len(),
            self.noise_refiner.len(),
            self.context_refiner.len(),
            &path.join("."),
        )?;
        let segments = canonical.split('.').collect::<Vec<_>>();
        let path = segments.as_slice();
        match path {
            ["layers", n, rest @ ..] => self
                .layers
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["noise_refiner", n, rest @ ..] => self
                .noise_refiner
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["context_refiner", n, rest @ ..] => self
                .context_refiner
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            // Global targets. The `all_x_embedder` / `all_final_layer` patch-size suffix (e.g.
            // `2-1`) is matched as a wildcard segment.
            ["all_x_embedder", _] => Some(&mut self.x_embedder),
            ["cap_embedder", "1"] => Some(&mut self.cap_linear),
            ["t_embedder", rest @ ..] => self.t_embedder.adaptable_mut(rest),
            ["all_final_layer", _, rest @ ..] => self.final_layer.adaptable_mut(rest),
            _ => None,
        }
    }

    /// kohya-reachable targets (sc-2618): the block-indexed layer targets across all three layer
    /// types, in trained-file naming. Globals (`all_x_embedder`/`cap_embedder`/`t_embedder`/
    /// `all_final_layer`) are excluded — the fork's `ZImageLoRAMapping` carries no `lora_unet_`
    /// pattern for them (and the patch-size wildcard would make the flattening ambiguous); they stay
    /// reachable via the dotted diffusers/peft form.
    fn adaptable_paths(&self) -> Vec<String> {
        adapter_header_targets_for_counts(
            &self.cfg,
            self.layers.len(),
            self.noise_refiner.len(),
            self.context_refiner.len(),
            false,
        )
        .into_iter()
        .map(|(path, _)| path)
        .collect()
    }
}

#[cfg(test)]
mod patch_meta_tests {
    use super::{caption_pos_keep, image_pos_keep};

    #[test]
    fn caption_pos_keep_pads_to_32_and_masks() {
        let (pos, keep, pad) = caption_pos_keep(3);
        assert_eq!(pad, 29); // 3 -> 32
        assert_eq!(pos.len(), 32 * 3);
        assert_eq!(keep.len(), 32);
        assert_eq!(&pos[0..6], &[1, 0, 0, 2, 0, 0]); // pos id = (1 + i, 0, 0)
        assert_eq!(keep[2], 1.0);
        assert_eq!(keep[3], 0.0); // first padding row
                                  // An exact multiple of 32 needs no padding.
        assert_eq!(caption_pos_keep(32).2, 0);
    }

    #[test]
    fn image_pos_keep_rasters_fhw_after_caption_and_pads() {
        // cap_total = 33, dims ft=1 ht=2 wt=2 -> 4 real tokens, padded to 32.
        let (pos, keep, pad) = image_pos_keep(1, 2, 2, 33);
        assert_eq!(pad, 28); // 4 -> 32
        assert_eq!(pos.len(), 32 * 3);
        assert_eq!(keep.len(), 32);
        // s0 = cap_total + 1 = 34; raster order (f, h, w).
        assert_eq!(&pos[0..12], &[34, 0, 0, 34, 0, 1, 34, 1, 0, 34, 1, 1]);
        assert_eq!(&pos[12..15], &[0, 0, 0]); // first padding row -> zeroed pos id
        assert_eq!(keep[3], 1.0);
        assert_eq!(keep[4], 0.0);
    }

    #[test]
    fn nag_layout_labels_caption_branches() {
        use mlx_gen::gen_core::nag::{NagBranch, NagOutput};

        // Captions of one length share the image pad.
        let shared = super::nag_layout(7, 1, 4, 4).unwrap();
        assert_eq!((shared.query_rows(), shared.key_rows()), (16, 16));
        assert_eq!(shared.key_ranges(NagBranch::Positive), vec![0..12]);
        assert_eq!(shared.key_ranges(NagBranch::Negative), vec![0..8, 12..16]);

        // Otherwise the negative branch reads its own pad keys, in front of its caption.
        let distinct = super::nag_layout(7, 1, 4, 2).unwrap();
        assert_eq!((distinct.query_rows(), distinct.key_rows()), (14, 15));
        assert_eq!(distinct.key_ranges(NagBranch::Positive), vec![0..12]);
        assert_eq!(distinct.key_ranges(NagBranch::Negative), vec![0..7, 12..15]);
        for (layout, end) in [(&shared, 16), (&distinct, 14)] {
            assert_eq!(
                layout.outputs(),
                [
                    (NagOutput::Guided, 0..7),
                    (NagOutput::Positive, 7..12),
                    (NagOutput::Negative, 12..end),
                ]
            );
        }

        let unpadded = super::nag_layout(7, 0, 4, 2).unwrap();
        assert_eq!(unpadded.key_rows(), 13);
        assert_eq!(unpadded.key_ranges(NagBranch::Negative), vec![0..7, 11..13]);
    }

    #[test]
    fn block_stack_layout_declares_z_image_refiner_and_main_groups() {
        let layout = super::ZImageTransformerConfig::turbo().block_stack_layout(true);
        layout.validate().expect("valid Z-Image layout");
        assert_eq!(layout.architecture_id, "z_image");
        assert_eq!(layout.groups.len(), 3);
        assert_eq!(layout.groups[0].group_id, "noise_refiner");
        assert!(!layout.groups[0].streamable);
        assert_eq!(layout.groups[1].group_id, "context_refiner");
        assert!(!layout.groups[1].streamable);
        assert_eq!(layout.groups[2].group_id, "layers");
        assert!(layout.groups[2].streamable);
        assert!(layout.groups[2].supports_perturbation);
    }

    #[test]
    fn block_stack_z_image_mlx_routes_refiners_pag_and_all_hooks() {
        use mlx_gen::block_stack::{
            AttnPerturbationSerde, BlockCheckpointPolicy, BlockHookContext, BlockObservationPolicy,
            BlockObservationTap, BlockPerturbationAction, BlockStackConfig, BlockStackHooks,
            ExtraKvPayload, MlxBlockStack,
        };
        use mlx_gen::gen_core::PagResolved;
        use mlx_gen::CancelFlag;

        struct MlxZImageContractHooks {
            events: Vec<String>,
            recomputes: usize,
        }

        impl BlockStackHooks<usize> for MlxZImageContractHooks {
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

            fn extra_kv(
                &mut self,
                _state: &usize,
                ctx: &BlockHookContext<'_>,
            ) -> mlx_gen::gen_core::Result<Option<ExtraKvPayload<usize>>> {
                Ok((ctx.local_index == 2).then(|| ExtraKvPayload::new(ctx.global_index, 6)))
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
                self.events.push(format!(
                    "observe:{}:{}:{}",
                    tap.ctx.group_id, tap.ctx.local_index, tap.state
                ));
                Ok(())
            }
        }

        let mut cfg = super::ZImageTransformerConfig::turbo();
        cfg.n_refiner_layers = 2;
        cfg.n_layers = 4;
        let stack = MlxBlockStack::new(cfg.block_stack_layout(true)).unwrap();
        let main_group = stack.layout().group_index("layers").unwrap();
        let main_offset = stack.layout().group_offset(main_group).unwrap();
        assert_eq!(main_offset, 4);

        let resolved = PagResolved {
            scale: 1.5,
            adaptive_scale: 0.0,
            layers: vec![1, 3],
            start: 0.0,
            stop: 1.0,
        };
        let pag_ctx = crate::attention::PagStepContext {
            resolved: &resolved,
            step_idx: 0,
            total_steps: 4,
        };
        let (branch, policy) = pag_ctx
            .to_block_stack_policy(cfg.n_layers, main_offset, 12)
            .expect("PAG policy active");
        let stack_cfg = BlockStackConfig::windowed(2)
            .with_branch(branch)
            .with_perturbation(policy)
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![main_offset + 2]))
            .with_observation(BlockObservationPolicy::Layers(vec![
                0,
                main_offset + 1,
                main_offset + 3,
            ]));
        let mut hooks = MlxZImageContractHooks {
            events: Vec::new(),
            recomputes: 0,
        };
        let cancel = CancelFlag::default();

        let (r0, _) = stack
            .run_resident(
                0,
                &[1usize, 1],
                &BlockStackConfig::resident_default()
                    .with_observation(BlockObservationPolicy::Layers(vec![0])),
                &cancel,
                0usize,
                &mut hooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        let (r1, _) = stack
            .run_resident(
                1,
                &[1usize, 1],
                &BlockStackConfig::resident_default(),
                &cancel,
                r0,
                &mut hooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();

        let mut pag_layers_seen = Vec::new();
        let (out, diag) = stack
            .run_streamed_with_release(
                main_group,
                &stack_cfg,
                &cancel,
                r1,
                &mut hooks,
                || Ok(()),
                |_v, idx| Ok(idx + 1),
                |_| Ok(()),
                || {},
                |b, s, kv, ctx| {
                    if let BlockPerturbationAction::Attention(AttnPerturbationSerde::PagPrefix {
                        prefix_len,
                    }) = ctx.perturbation
                    {
                        pag_layers_seen.push((ctx.local_index, prefix_len));
                    }
                    Ok(s + *b + kv.map_or(0, |p| p.payload))
                },
            )
            .unwrap();

        assert_eq!(out, 20); // 4 refiner + (1+2+3+4) main + 6 extra_kv
        assert_eq!(pag_layers_seen, vec![(1, 12), (3, 12)]);
        assert_eq!(hooks.recomputes, 1);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.evictions, 2);
        assert_eq!(diag.checkpoints_applied, 1);
        assert_eq!(diag.perturbations_applied, 2);
        assert_eq!(diag.extra_kv_injections, 1);
        assert_eq!(diag.observations_emitted, 2);
        assert!(hooks
            .events
            .iter()
            .any(|e| e.starts_with("observe:noise_refiner:0:")));
        assert!(hooks
            .events
            .iter()
            .any(|e| e.starts_with("observe:layers:1:")));
        assert!(hooks.events.contains(&"open:0..2".to_string()));
        assert!(hooks.events.contains(&"evict:2..4".to_string()));
    }
}

#[cfg(test)]
mod sw7436_qlora_streaming_tests {
    use super::*;
    use mlx_rs::Dtype;

    fn tiny_cfg() -> ZImageTransformerConfig {
        ZImageTransformerConfig {
            patch_size: 2,
            f_patch_size: 1,
            in_channels: 16,
            dim: 64,
            n_layers: 1,
            n_refiner_layers: 0,
            n_heads: 2,
            norm_eps: 1e-5,
            cap_feat_dim: 64,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: vec![16, 8, 8],
            axes_lens: vec![64, 64, 64],
            frequency_embedding_size: 64,
        }
    }

    fn write_tiny_z_image_dir(
        dir: &std::path::Path,
        cfg: &ZImageTransformerConfig,
        prequant_bf16_layer: bool,
    ) {
        std::fs::create_dir_all(dir).unwrap();
        let dim = cfg.dim;
        let patch_in = cfg.in_channels * cfg.patch_size * cfg.patch_size;
        let embed_key = cfg.embed_key();
        let mut named: Vec<(String, Array)> = Vec::new();
        fn push_lin(
            named: &mut Vec<(String, Array)>,
            prefix: &str,
            out: i32,
            inp: i32,
            bias: bool,
            dt: Dtype,
            quant: bool,
        ) {
            let w = Array::zeros::<f32>(&[out, inp])
                .unwrap()
                .as_dtype(dt)
                .unwrap();
            if quant {
                let (wq, scales, biases) = mlx_rs::ops::quantize(&w, Some(64), Some(4)).unwrap();
                named.push((format!("{prefix}.weight"), wq));
                named.push((format!("{prefix}.scales"), scales));
                named.push((format!("{prefix}.biases"), biases));
            } else {
                named.push((format!("{prefix}.weight"), w));
            }
            if bias {
                named.push((
                    format!("{prefix}.bias"),
                    Array::zeros::<f32>(&[out]).unwrap().as_dtype(dt).unwrap(),
                ));
            }
        }
        let dt = if prequant_bf16_layer {
            Dtype::Bfloat16
        } else {
            Dtype::Float32
        };
        // Keep `x_embedder` dense at `dt` (BF16 in prequant_bf16_layer) to mirror BF16-scale
        // pre-quantized snapshots where `compute_dtype() == Some(Dtype::Bfloat16)`.
        push_lin(
            &mut named,
            &format!("all_x_embedder.{embed_key}"),
            dim,
            patch_in,
            true,
            dt,
            false,
        );
        named.push((
            "cap_embedder.0.weight".into(),
            Array::ones::<f32>(&[cfg.cap_feat_dim]).unwrap(),
        ));
        push_lin(
            &mut named,
            "cap_embedder.1",
            dim,
            cfg.cap_feat_dim,
            true,
            Dtype::Float32,
            false,
        );
        push_lin(
            &mut named,
            "t_embedder.linear1",
            dim,
            cfg.frequency_embedding_size,
            true,
            dt,
            false,
        );
        push_lin(&mut named, "t_embedder.linear2", dim, dim, true, dt, false);
        push_lin(
            &mut named,
            &format!("all_final_layer.{embed_key}.linear"),
            patch_in,
            dim,
            true,
            dt,
            false,
        );
        push_lin(
            &mut named,
            &format!("all_final_layer.{embed_key}.adaLN_modulation.0"),
            dim,
            dim,
            true,
            dt,
            false,
        );
        named.push((
            "x_pad_token".into(),
            Array::zeros::<f32>(&[dim]).unwrap().as_dtype(dt).unwrap(),
        ));
        named.push(("cap_pad_token".into(), Array::zeros::<f32>(&[dim]).unwrap()));

        for i in 0..cfg.n_layers {
            for (leaf, out, inp, has_bias) in [
                ("attention.to_q", dim, dim, false),
                ("attention.to_k", dim, dim, false),
                ("attention.to_v", dim, dim, false),
                ("attention.to_out.0", dim, dim, false),
                ("feed_forward.w1", dim, dim, false),
                ("feed_forward.w2", dim, dim, false),
                ("feed_forward.w3", dim, dim, false),
                ("adaLN_modulation.0", 4 * dim, dim, false),
            ] {
                push_lin(
                    &mut named,
                    &format!("layers.{i}.{leaf}"),
                    out,
                    inp,
                    has_bias,
                    dt,
                    prequant_bf16_layer,
                );
            }
            for (leaf, len) in [
                ("attention.norm_q.weight", dim / cfg.n_heads),
                ("attention.norm_k.weight", dim / cfg.n_heads),
                ("attention_norm1.weight", dim),
                ("attention_norm2.weight", dim),
                ("ffn_norm1.weight", dim),
                ("ffn_norm2.weight", dim),
            ] {
                named.push((
                    format!("layers.{i}.{leaf}"),
                    Array::ones::<f32>(&[len]).unwrap().as_dtype(dt).unwrap(),
                ));
            }
        }
        let refs: Vec<(&str, &Array)> = named.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(refs, None, dir.join("model.safetensors")).unwrap();
    }

    /// SW-7436: pre-quantized BF16-scale Z-Image snapshot with `train_dtype = "f32"` + 1-block
    /// streaming must cast streamed quantized layers to F32 even when `train_unify_dtype` is `None`.
    #[test]
    fn prequantized_bf16_scale_f32_streaming_casts_streamed_layer_to_f32() {
        let cfg = tiny_cfg();
        let tmp = tempfile::tempdir().unwrap();
        write_tiny_z_image_dir(tmp.path(), &cfg, true);

        let w = Weights::from_dir(tmp.path()).unwrap();
        let mut dit = ZImageTransformer::from_weights(&w, "", cfg).unwrap();
        assert!(dit.is_quantized());
        assert_eq!(dit.compute_dtype(), Some(Dtype::Bfloat16));
        assert_eq!(dit.runtime_quant_bits, None);

        // Casting to F32 leaves `train_unify_dtype = None`, yet streamed layers from the BF16-scale
        // directory MUST still be cast to F32 even after resident layers are released.
        dit.cast_weights(Dtype::Float32).unwrap();
        assert_eq!(dit.train_unify_dtype, None);
        assert_eq!(dit.release_resident_layers(), 1);
        assert!(
            dit.is_quantized(),
            "pre-quantized Z-Image must remain quantized after release_resident_layers"
        );
        let src = mlx_gen::train::block_swap::LazyBlockWeights::from_dir(tmp.path()).unwrap();
        let blk = dit.load_train_layer(Some(&src), "", 0).unwrap();
        assert!(blk.feed_forward.w1.is_quantized());
        assert_eq!(blk.feed_forward.w1.compute_dtype(), Some(Dtype::Float32));
    }

    /// SW-7436: runtime `quantize(4)` on a dense Z-Image directory records `runtime_quant_bits =
    /// Some(4)` and quantizes streamed blocks loaded from that dense directory.
    #[test]
    fn runtime_quantize_dense_dir_quantizes_streamed_layer() {
        let cfg = tiny_cfg();
        let tmp = tempfile::tempdir().unwrap();
        write_tiny_z_image_dir(tmp.path(), &cfg, false);

        let w = Weights::from_dir(tmp.path()).unwrap();
        let mut dit = ZImageTransformer::from_weights(&w, "", cfg).unwrap();
        assert!(!dit.is_quantized());
        dit.quantize(4).unwrap();
        assert_eq!(dit.runtime_quant_bits, Some(4));
        assert!(dit.is_quantized());

        dit.cast_weights(Dtype::Float32).unwrap();
        assert_eq!(dit.release_resident_layers(), 1);
        assert!(dit.is_quantized());

        let src = mlx_gen::train::block_swap::LazyBlockWeights::from_dir(tmp.path()).unwrap();
        let blk = dit.load_train_layer(Some(&src), "", 0).unwrap();
        assert!(
            blk.feed_forward.w1.is_quantized(),
            "streamed dense layer must be quantized when runtime_quant_bits = Some(4)"
        );
        assert_eq!(blk.feed_forward.w1.compute_dtype(), Some(Dtype::Float32));
    }
}
