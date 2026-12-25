//! Generic Llama-family causal decoder, config-dispatched across architectures.
//!
//! One block shape covers the family (Llama / Mistral / Qwen2 / Qwen3 / Phi-3 / Qwen2-MoE / Gemma-2 /
//! GLM-4 / DeepSeek-V2 / Gemma 4): self-attention is either grouped-query attention (with optional
//! per-head q/k RMSNorm for Qwen3 and Gemma 4, q/k/v bias for Qwen2 / GLM-4, a packed `qkv_proj` for
//! Phi-3, Gemma-2 score soft-cap) or Multi-head Latent Attention (DeepSeek's low-rank KV path); the
//! FFN is a dense gated MLP (SwiGLU, or GeGLU for Gemma) or a sparse Mixture-of-Experts bank; norms
//! are the Llama pre-norm or the Gemma-2 / GLM-4 / Gemma 4 4-norm "sandwich". Projections are held
//! behind [`Projection`] so a model can be quantized on load. The forward is `&self`; the KV cache is
//! the only mutable state, threaded in as `&mut dyn KvCache`. Ported alongside candle-llm's
//! `models/llama.rs` (the cross-backend blueprint).
//!
//! Shapes are batch-capable (`[batch, seq, …]`). `head_dim` is taken from config and may differ from
//! `hidden_size / num_heads`. Cached decode runs in bf16.
//!
//! # Gemma 4 (sc-18760)
//!
//! Every architecture above this one is **uniform**: one `head_dim`, one KV-head count, one RoPE
//! schedule, one mask, for all layers. Gemma 4 is not. Its `layer_types` table alternates two
//! genuinely different attention shapes (`ModelConfig::layer_attention`), and the decoder resolves
//! per layer rather than per model:
//!
//! | | `sliding_attention` (40 layers) | `full_attention` (8 layers) |
//! |---|---|---|
//! | `head_dim` | 256 | `global_head_dim` 512 |
//! | KV heads | `num_key_value_heads` 8 | `num_global_key_value_heads` 1 |
//! | RoPE | `default`, θ = 10 000 | `proportional`, θ = 1 000 000, `partial_rotary_factor` 0.25 |
//! | mask | causal ∩ `sliding_window` 1024 | plain causal |
//! | K/V projections | separate `k_proj` + `v_proj` | **one** shared `k_proj` (`attention_k_eq_v`) |
//!
//! Because the two head dims differ, one `(cos, sin)` pair cannot serve both — the stack builds one
//! pair per layer type (`RopeTables`), and each layer reads its own. The rest of the Gemma 4
//! block is the Gemma-2 shape it inherits (√hidden embedding scale, GeGLU, 4-norm sandwich, tied
//! embeddings, `final_logit_softcapping`) plus three things no earlier architecture has:
//!
//! * **`attention_k_eq_v`** — the value heads are the **raw** shared key-projection output, taken
//!   *before* `k_norm` and *before* RoPE, then passed through a scale-free `v_norm`. K and V remain
//!   different tensors; only the matmul and the stored weight are shared ([`KvProjection`]).
//! * **`v_norm`** — a per-head RMSNorm with no learned weight (`with_scale=False`), so there is no
//!   `v_norm.weight` in the checkpoint ([`rms_norm_unscaled`]).
//! * **`layer_scalar`** — a per-layer `[1]` buffer multiplying the **whole block output**, after
//!   both residual adds. It is a persistent buffer in the reference, so the shipped checkpoint
//!   carries trained values; assuming `1.0` silently mis-scales every layer.
//!
//! Attention is scaled by a literal `1.0` (not `head_dim^-0.5`) — the learned q/k norms absorb it —
//! and the norms multiply by the stored weight directly, *not* Gemma-2's `(1 + weight)` fold.

use std::collections::HashMap;

use core_llm::glimmer;
use core_llm::{
    CancelFlag, ComputePrecision, EncoderLoadOptions, TapCombine, TapMaskMode, TapPolicy, TapSlot,
};
use mlx_rs::ops::{add, broadcast_to, concatenate_axis, multiply, split_sections, stack_axis};
use mlx_rs::{Array, Dtype};

use crate::config::{
    Architecture, BidirectionalAttention, LayerAttentionType, LayerRope, ModelConfig,
};
use crate::error::{Error, Result};
use crate::models::deepstack::{add_visual_features, deepstack_fused_decoder_layers};
use crate::primitives::activation::{gelu_precision, ActivationRole, GeluPrecision};
use crate::primitives::attention::{
    sdpa_capped, sliding_bidirectional_mask, sliding_causal_mask, AttnMask, SDPA_EVAL_GROUP_QLEN,
};
use crate::primitives::kv_cache::{KvCache, PackedAttentionMask, PackedCacheEvidence};
use crate::primitives::moe::{
    GateUp as MoeGateUp, GateUpActivation, Gemma4Moe, Gemma4RouterTrace, MoeRouting, SparseMoe,
    SwiGlu, SwitchLinear,
};
use crate::primitives::nn::{
    embed, gelu_tanh, rms_norm, rms_norm_unscaled, silu, silu_times_fp32, soft_cap,
};
use crate::primitives::paged_packed_kv::paged_attention_batch;
use crate::primitives::projection::{
    infer_mlx_affine_geometry, KvProjection, Projection, QuantSpec,
};
use crate::primitives::quant::{QuantizedEmbedding, QuantizedLinear};
use crate::primitives::rope::{apply_glimmer_rope, apply_rope, Rope};
use crate::primitives::{
    select_decoder_cache, select_decoder_cache_with_reader, CompiledKernelHandle,
    ContiguousKvCache, DecoderCacheSelection, PackedCacheRequest, PagedCacheRequest,
    PagedCacheSelection, PagedKvCache, PagedPackedKvCache, Weights, PACKED_METAL_QUANT_GROUP_SIZE,
};
use crate::residency::WeightsSource;

#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_components;
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_q8_diagnostic;
#[cfg(all(test, feature = "model-inference-proof"))]
use crate::provider::glimmer_draft_proof::q8_parity::{self, geometry};
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_q8_equations;
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_rms_diagnostic;
#[cfg(all(test, feature = "model-inference-proof"))]
use glimmer_rms_diagnostic::{observe as observe_rms, Site as RmsSite};
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_rope_diagnostic;
#[cfg(test)]
pub(crate) mod glimmer_row_choice;

pub(crate) mod glimmer_training_attention;

/// The dense BF16 model uses MLX's native FP32 RMS reduction. For packed
/// projections, match the full-row reduction order of the independent
/// decoder before applying the stored codes and scales. W4A8 further
/// quantizes normalized projection inputs into dynamic activation codes.
/// Both paths apply any learned scale in FP32 before narrowing.
fn glimmer_vector_rms(
    mode: Option<glimmer::source::Mode>,
    width: usize,
    dtype: Dtype,
    training: bool,
) -> bool {
    use glimmer::source::Mode;
    !training
        && matches!(mode, Some(Mode::Int4 { .. } | Mode::MlxQ8))
        && dtype == Dtype::Bfloat16
        && matches!(width, glimmer::HIDDEN_SIZE | glimmer::HEAD_DIM)
}

fn glimmer_text_rms(
    x: &Array,
    weight: Option<&Array>,
    eps: f32,
    mode: Option<glimmer::source::Mode>,
    training: bool,
) -> Result<Array> {
    #[cfg(all(test, feature = "model-inference-proof"))]
    if training {
        if let Some(y) =
            mlx_layers::strict_training::diagnostic_rms::normalize(x, weight, eps, false)?
        {
            return Ok(y);
        }
    }
    let width = x.shape().last().copied().unwrap_or_default() as usize;
    if glimmer_vector_rms(mode, width, x.dtype(), training) {
        return crate::primitives::nn::rms_norm_vector(x, weight, eps);
    }
    match weight {
        Some(w) => Ok(mlx_layers::norm::rms_norm_f32(x, w, eps)?),
        None => rms_norm_unscaled(x, eps),
    }
}

/// Cached decode runs in bf16 (matching the reference engines).
const COMPUTE_DTYPE: Dtype = Dtype::Bfloat16;

/// The decoder layer stack.
///
/// Two shapes, and the enum rather than an `Option` is deliberate (sc-18798): a sequentially
/// resident model has **no** resident `Vec` at all, so "the layers are all streamed out" and "the
/// layer vector happens to be empty" are not the same value. An empty `Vec<LlamaLayer>` would run
/// every stack pass silently — returning the bare token embeddings as if they were conditioning —
/// which is precisely the fault a streaming loader can introduce. Here that state is
/// unrepresentable, and every path that needs resident layers has to say so
/// ([`CausalLm::resident_layers`]) and gets a typed refusal instead.
#[derive(Debug)]
enum Stack {
    /// Every layer built at load time and held for the model's lifetime.
    Resident(Vec<LlamaLayer>),
    /// Layers materialized one at a time from a re-openable source, then dropped.
    Sequential(Box<crate::residency::SequentialStack>),
}

/// Token embeddings may arrive dense (the engine-native snapshot invariant) or already packed by
/// an MLX community checkpoint. Packed rows stay packed at rest and are dequantized only after the
/// requested token ids have been gathered. When `cpu_pinned` is set (32B text encoders such as
/// MiniMax-H3), row gather + dequantization execute on the MLX CPU stream so the full vocabulary
/// table stays off the GPU stream.
#[derive(Debug)]
enum TokenEmbedding {
    Dense {
        weight: Array,
        cpu_pinned: bool,
    },
    Native(mlx_layers::NativeProjection),
    Quantized {
        inner: QuantizedEmbedding,
        cpu_pinned: bool,
    },
}

impl TokenEmbedding {
    fn forward(&self, input_ids: &Array) -> Result<Array> {
        match self {
            Self::Dense {
                weight,
                cpu_pinned: false,
            } => embed(weight, input_ids),
            Self::Dense {
                weight,
                cpu_pinned: true,
            } => {
                let ids_shape = input_ids.shape();
                let hidden = weight.shape()[1];
                let cpu = mlx_rs::StreamOrDevice::cpu();
                let flat = input_ids.reshape(&[-1])?;
                let rows = weight.take_axis_device(&flat, 0, &cpu)?;
                let mut out_shape = ids_shape.to_vec();
                out_shape.push(hidden);
                Ok(rows.reshape(&out_shape)?)
            }
            Self::Native(p) => Ok(p.rows(input_ids)?),
            Self::Quantized {
                inner,
                cpu_pinned: false,
            } => inner.forward(input_ids),
            Self::Quantized {
                inner,
                cpu_pinned: true,
            } => inner.forward_on_cpu(input_ids),
        }
    }

    /// The arrays the embedding holds, for load-time materialization (sc-24446).
    fn push_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::Dense { weight, .. } => out.push(weight.clone()),
            Self::Native(p) => p.push_arrays(out),
            Self::Quantized { inner: q, .. } => {
                out.extend([q.weight.clone(), q.scales.clone(), q.biases.clone()])
            }
        }
    }

    fn tied_projection(&self) -> Projection {
        match self {
            Self::Native(p) => Projection::Native(p.clone()),
            Self::Dense { weight, .. } => Projection::Dense {
                weight: weight.clone(),
                bias: None,
            },
            Self::Quantized { inner: weight, .. } => Projection::Quantized(weight.tied_linear()),
        }
    }

    fn forward_on_cpu_f32(&self, input_ids: &Array) -> Result<Array> {
        let cpu = mlx_rs::StreamOrDevice::cpu();
        let rows = match self {
            Self::Dense { weight, .. } => {
                let ids_shape = input_ids.shape();
                let hidden = weight.shape()[1];
                let flat = input_ids.reshape(&[-1])?;
                let r = weight.take_axis_device(&flat, 0, &cpu)?;
                let mut out_shape = ids_shape.to_vec();
                out_shape.push(hidden);
                r.reshape(&out_shape)?
            }
            Self::Native(p) => {
                mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || p.rows(input_ids))?
            }
            Self::Quantized { inner, .. } => inner.forward_on_cpu(input_ids)?,
        };
        Ok(rows.as_dtype_device(Dtype::Float32, &cpu)?)
    }

    fn sources(&self) -> Vec<(&'static str, &Array)> {
        match self {
            Self::Dense { weight, .. } => vec![("embed_tokens.weight", weight)],
            Self::Native(_) => Vec::new(),
            Self::Quantized { inner, .. } => vec![
                ("embed_tokens.weight", &inner.weight),
                ("embed_tokens.scales", &inner.scales),
                ("embed_tokens.biases", &inner.biases),
            ],
        }
    }

    fn probe_quant(&self) -> Option<(&Array, &Array, &Array, i32, i32)> {
        match self {
            Self::Quantized { inner, .. } => Some((
                &inner.weight,
                &inner.scales,
                &inner.biases,
                inner.group_size,
                inner.bits,
            )),
            Self::Dense { .. } | Self::Native(_) => None,
        }
    }

    fn quantize(&mut self, spec: QuantSpec, cast_to_bf16: bool, scale_dtype: Dtype) -> Result<()> {
        if let Self::Dense { weight, cpu_pinned } = self {
            let src = if cast_to_bf16 {
                weight.as_dtype(Dtype::Bfloat16)?
            } else {
                weight.clone()
            };
            let (wq, scales, biases) =
                mlx_rs::ops::quantize(&src, Some(spec.group_size), Some(spec.bits))?;
            let inner = QuantizedEmbedding::from_quantized(
                wq,
                scales,
                biases,
                spec.group_size,
                spec.bits,
                scale_dtype,
            )?;
            *self = Self::Quantized {
                inner,
                cpu_pinned: *cpu_pinned,
            };
        }
        Ok(())
    }

    fn nbytes(&self) -> usize {
        let mut out = Vec::new();
        self.push_arrays(&mut out);
        out.iter().map(|a| a.nbytes()).sum()
    }
}

/// Output produced by [`CausalLm::encode_taps*`](CausalLm::encode_taps) according to
/// [`TapPolicy::combine`].
#[derive(Debug)]
pub enum TapOutput {
    /// A single combined or single-tap tensor (`Single`, `ConcatLastDim`, `Stack`,
    /// `InterleaveLastDim`).
    Single(Array),
    /// Ordered list of tapped tensors (`TapCombine::List`).
    List(Vec<Array>),
}

impl TapOutput {
    /// Extract the single tensor when [`TapCombine`] produced [`TapOutput::Single`].
    pub fn into_single(self) -> Result<Array> {
        match self {
            Self::Single(a) => Ok(a),
            Self::List(v) => Err(Error::Msg(format!(
                "expected TapOutput::Single, got TapOutput::List of {} tensors",
                v.len()
            ))),
        }
    }

    /// Extract the ordered tensor list when [`TapCombine`] produced [`TapOutput::List`].
    pub fn into_list(self) -> Result<Vec<Array>> {
        match self {
            Self::List(v) => Ok(v),
            Self::Single(_) => Err(Error::Msg(
                "expected TapOutput::List, got TapOutput::Single".into(),
            )),
        }
    }

    /// Borrow the single tensor if this is [`TapOutput::Single`].
    pub fn as_single(&self) -> Option<&Array> {
        match self {
            Self::Single(a) => Some(a),
            Self::List(_) => None,
        }
    }

    /// Borrow the tensor slice if this is [`TapOutput::List`].
    pub fn as_list(&self) -> Option<&[Array]> {
        match self {
            Self::List(v) => Some(v),
            Self::Single(_) => None,
        }
    }
}

/// Rotary position specification for [`CausalLm::encode_taps_from_embeds`].
#[derive(Debug, Clone, Copy)]
pub enum TapPositions<'a> {
    /// Contiguous positions `offset..offset + seq` shared across the batch.
    Contiguous { offset: i32 },
    /// Explicit row-major `[batch, seq]` absolute positions (1-D for `B=1`, 2-D grid for `B>=1`).
    Explicit(&'a [i32]),
    /// 3-D interleaved M-RoPE `(t, h, w)` position rows (Qwen3-VL / Qwen3.6, `B=1`).
    /// Uses `cfg.mrope_section_resolved()` when `sections` is `None`.
    MropeInterleaved {
        positions: [&'a [i32]; 3],
        sections: Option<[usize; 3]>,
    },
    /// 3-D chunked M-RoPE `(t, h, w)` position rows (Qwen2.5-VL, `B=1`).
    /// Uses `cfg.mrope_section_resolved()` when `sections` is `None`.
    MropeChunked {
        positions: [&'a [i32]; 3],
        sections: Option<[usize; 3]>,
    },
    /// Precomputed uniform `(cos, sin)` tables (e.g. built in an earlier execution quantum via
    /// [`CausalLm::rope_tables_seq`] or [`CausalLm::rope_tables`]). Uniform architectures only.
    Precomputed { cos: &'a Array, sin: &'a Array },
}

/// Optional DeepStack visual-feature fusion inputs for [`CausalLm::encode_taps_from_embeds`].
#[derive(Debug, Clone, Copy)]
pub struct DeepStackFeatures<'a> {
    /// Per-token mask (`len == seq`) marking visual-token rows (`true`).
    pub visual_pos_mask: &'a [bool],
    /// Visual feature tensors fused after decoder layer `i` for `i < features.len()`.
    pub features: &'a [Array],
}

/// How a sliding-window attention layer narrows an incoming [`AttnMask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaskNarrowing {
    /// Standard causal sliding window (default for decode and `CausalWithPadding` encoder taps).
    Causal,
    /// Symmetric bidirectional sliding window (no causal triangle injected).
    Bidirectional,
    /// Caller owns the complete explicit mask (do not inject a causal sliding triangle).
    Explicit,
    /// [`Self::Causal`] over a verified block of drafted tokens, or one token of each sequence in a
    /// group, whose every row takes the products of an ordinary one-token step (see [`row_narrowing`]).
    CausalByRow,
}

thread_local! {
    static PREFILL_PIECE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, the target passes of this thread are one piece of a prompt that Glimmer's
/// runtime cut by position. On MLX Q8 their packed products take MLX's kernel for several rows.
/// Only the runtime can say so: a piece of one token has the shape of a decode step.
pub(crate) struct PrefillPiece {
    before: bool,
}

impl PrefillPiece {
    pub(crate) fn begin() -> Self {
        Self {
            before: PREFILL_PIECE.replace(true),
        }
    }

    fn active() -> bool {
        PREFILL_PIECE.get()
    }
}

impl Drop for PrefillPiece {
    fn drop(&mut self) {
        PREFILL_PIECE.set(self.before);
    }
}

fn materialize_piece(x: &Array) -> Result<()> {
    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
    Ok(mlx_layers::exec_policy::MlxExecPolicy::new().materialize(x)?)
}

/// One embedded piece of a prefill and its first position.
pub(crate) type Tile = (Array, usize);

/// Consecutive pieces with at most [`shared_rows`] rows between them.
pub(crate) fn together(tiles: &[Tile]) -> Vec<std::ops::Range<usize>> {
    let most = shared_rows() as i32;
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut rows = 0;
    for (n, (x, _)) in tiles.iter().enumerate() {
        rows += x.shape()[1];
        match groups.last_mut() {
            Some(group) if rows <= most => group.end = n + 1,
            _ => {
                rows = x.shape()[1];
                groups.push(n..n + 1);
            }
        }
    }
    groups
}

/// The layers whose output rows a pass keeps, and how many of its last rows (all by default).
type Taps<'a> = Option<(&'a [usize], Option<usize>)>;

fn record_tap(taps: Taps<'_>, layer: usize, h: &Array, slots: &mut [Option<Array>]) -> Result<()> {
    let Some((layers, keep)) = taps else {
        return Ok(());
    };
    if !layers.contains(&layer) {
        return Ok(());
    }
    let s = h.shape()[1];
    let slice = match keep {
        Some(k) if s > k as i32 => {
            let idx = Array::arange::<i32, i32>(s - k as i32, s, None)?;
            h.take_axis(&idx, 1)?
        }
        _ => h.clone(),
    };
    for (slot, &want) in slots.iter_mut().zip(layers) {
        if want == layer {
            *slot = Some(slice.clone());
        }
    }
    Ok(())
}

/// How a pass over `[batch, rows, ..]` treats its rows after `cached` positions.
///
/// Several rows after cached history are a verified draft, and one row of each of several sequences
/// is a group's decode step. MLX chooses a kernel, and with it a rounding order, from the row count
/// (it folds a batch into rows), so in every MLX build every such row must take the
/// kernels of ordinary decode, or its K/V and its greedy token drift from it. A cold pass stays
/// batched, and so do the other modes, which have the same exposure.
fn row_narrowing(mode: Option<glimmer::source::Mode>, cached: i32, shape: &[i32]) -> MaskNarrowing {
    let by_row = match *shape {
        [1, rows, ..] => cached > 0 && rows > 1,
        [_, 1, ..] => true,
        _ => false,
    };
    if by_row && glimmer_decodes_by_row(mode) {
        MaskNarrowing::CausalByRow
    } else {
        MaskNarrowing::Causal
    }
}

/// The Glimmer build whose arithmetic a decoder takes. A packed build names itself in its plan. The
/// BF16 build is loaded without one, because its tensors need no preparation, so its config does.
fn glimmer_build(
    plan: Option<&glimmer::source::Plan>,
    cfg: &ModelConfig,
    quant: Option<QuantSpec>,
    weight_dtype: Dtype,
) -> Option<glimmer::source::Mode> {
    let dense = cfg.architecture == Architecture::Glimmer
        && cfg.quantization.is_none()
        && quant.is_none()
        && weight_dtype == Dtype::Bfloat16;
    plan.map(glimmer::source::Plan::mode)
        .or(dense.then_some(glimmer::source::Mode::Bf16))
}

/// A loaded causal decoder.
#[derive(Debug)]
pub struct CausalLm {
    embed_tokens: TokenEmbedding,
    stack: Stack,
    norm: Option<Array>,
    lm_head: Option<Projection>,
    /// The model-level RoPE for a uniform architecture; Gemma 4's `sliding_attention` schedule.
    rope: Rope,
    /// Gemma 4's `full_attention` schedule — a different head dim *and* a different frequency
    /// table, so it cannot share [`CausalLm::rope`]'s cos/sin. `None` for every uniform
    /// architecture, which is what keeps their stack pass byte-identical.
    full_rope: Option<Rope>,
    cfg: ModelConfig,
    /// Activation/norm compute precision. Legacy constructors retain BF16.
    compute_dtype: Dtype,
    /// RoPE `(cos, sin)` table dtype. Defaults to `compute_dtype`; callers that preserve legacy
    /// F32-RoPE mixed-precision promotion (such as Anima's BF16-weight Qwen3 tower) override this
    /// via [`Self::with_rope_dtype`].
    rope_dtype: Dtype,
    /// When `true` (`compute_dtype != weight_dtype`), projections keep compact resident storage
    /// (BF16 / packed) and upcast transiently per matmul (`Projection::forward_upcast`).
    upcast_projections: bool,
    /// HF training's buffer-value rounding, separate from phase arithmetic precision.
    training_frequency_storage: Option<Dtype>,
    pub(crate) native_projections: bool,
    /// The load-time quantization the projections were built with (`None` for none): its bits
    /// and group size shape the K/V as much as the config does.
    load_quant: Option<QuantSpec>,
    /// The identity of the weight files this decoder was loaded from ([`Self::with_weights_identity`];
    /// empty when the caller named none).
    weights_identity: String,
    // Keep the seal through lazy materialization even after the source map drops.
    glimmer_plan: Option<std::sync::Arc<glimmer::source::Plan>>,
    /// See [`glimmer_build`]. The layers hold the same mode.
    glimmer_mode: Option<glimmer::source::Mode>,
    glimmer_adapter: Option<Box<(String, core_llm::adapter::glimmer::Base)>>,
    /// Gemma scales token embeddings by √hidden; `None` ⇒ no scaling.
    embed_scale: Option<f32>,
    /// Gemma-2 final-logit soft-cap; `None` ⇒ no cap.
    final_softcap: Option<f32>,
}

/// The RoPE `(cos, sin)` tables one decoder-stack pass needs — one pair per layer type present in
/// the model.
///
/// A uniform architecture fills only `primary` and every layer reads it, so the pass is exactly the
/// single-table pass it always was. Gemma 4 also fills `full`, because its `full_attention` layers
/// rotate a 512-wide head on a proportional schedule while its `sliding_attention` layers rotate a
/// 256-wide head on the default one.
#[derive(Debug)]
pub(crate) struct RopeTables {
    /// The uniform schedule, or Gemma 4's `sliding_attention` schedule.
    primary: (Array, Array),
    /// Gemma 4's `full_attention` schedule.
    full: Option<(Array, Array)>,
}

impl RopeTables {
    /// A single shared table for every layer — the uniform-architecture pass.
    pub(crate) fn uniform(cos: Array, sin: Array) -> Self {
        Self {
            primary: (cos, sin),
            full: None,
        }
    }

    /// The `(cos, sin)` the given slot rotates with.
    ///
    /// A [`RopeSlot::Full`] layer in a model that never built a `full` table is a construction bug
    /// (the loader assigns the slot exactly when it also builds the table), so this falls back to
    /// `primary` rather than failing.
    fn get(&self, slot: RopeSlot) -> (&Array, &Array) {
        match (slot, &self.full) {
            (RopeSlot::Full, Some((cos, sin))) => (cos, sin),
            _ => (&self.primary.0, &self.primary.1),
        }
    }
}

/// Which of a model's [`RopeTables`] a decoder layer rotates with.
///
/// Every layer of a uniform architecture is [`RopeSlot::Primary`]. Gemma 4 assigns `Full` to its
/// `full_attention` layers and `Primary` to its `sliding_attention` ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RopeSlot {
    Primary,
    Full,
}

/// One K/V slot per Gemma 4 layer type — the `num_kv_shared_layers` scratch.
///
/// The trailing `num_kv_shared_layers` layers project no keys or values of their own; each reuses
/// the K/V of the **last** earlier layer *of its own type*, which is why a single slot is not
/// enough. Upstream keeps this in a `shared_kv_states` dict threaded through the stack, and reads
/// it rather than the KV cache even when a cache is present: a sliding layer's cache is not
/// guaranteed to still hold the full-length keys.
///
/// Left entirely empty — and never read — by every model without KV sharing, which is all of them
/// except a Gemma 4 config that sets `num_kv_shared_layers > 0`.
#[derive(Debug, Default)]
pub(crate) struct SharedKv {
    sliding: Option<(Array, Array)>,
    full: Option<(Array, Array)>,
}

impl SharedKv {
    fn get(&self, kind: LayerAttentionType) -> Option<&(Array, Array)> {
        match kind {
            LayerAttentionType::Sliding => self.sliding.as_ref(),
            LayerAttentionType::Full => self.full.as_ref(),
        }
    }

    fn set(&mut self, kind: LayerAttentionType, kv: (Array, Array)) {
        match kind {
            LayerAttentionType::Sliding => self.sliding = Some(kv),
            LayerAttentionType::Full => self.full = Some(kv),
        }
    }
}

impl CausalLm {
    /// Build from a loaded checkpoint (dense). `prefix` is the weight-key prefix (`""` for a plain
    /// `*ForCausalLM`, e.g. `"language_model"` for a VLM-nested decoder).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: ModelConfig) -> Result<Self> {
        Self::from_weights_with(w, prefix, cfg, None)
    }

    /// Explicit compute precision for the dense Qwen3-VL training teacher. Ordinary
    /// constructors keep their historical BF16 policy. Quantized or other-family
    /// inputs are refused before materializing any parameter; this is not a new
    /// serving/quantization precision matrix.
    ///
    /// Cast on the CPU stream and evaluate there BEFORE constructing GPU graphs.
    /// In MLX's unified memory this is CPU-cast-before-GPU-eval, not a discrete upload.
    pub fn from_weights_dtype(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
            || !cfg.architecture.is_qwen3_vl()
            || cfg.quantization.is_some()
        {
            return Err(Error::Unsupported(
                "explicit teacher precision requires dense Qwen3-VL and F32/F16/BF16 compute"
                    .into(),
            ));
        }
        let mut keys = w
            .keys()
            .filter(|key| key.starts_with("model.language_model.") || key.starts_with("lm_head."))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        keys.sort();
        // Inspect every selected header/type before allocating casts. Packed weights
        // must never be reinterpreted as a dense floating checkpoint.
        for key in &keys {
            if key.ends_with(".scales") || key.ends_with(".biases") {
                return Err(Error::Unsupported(
                    "explicit teacher precision does not support packed/quantized weights".into(),
                ));
            }
            let array = w.require(key)?;
            if (key.ends_with(".weight") || key.ends_with(".bias"))
                && !matches!(
                    array.dtype(),
                    Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
                )
            {
                return Err(Error::Unsupported(format!(
                    "explicit teacher precision requires floating dense parameter {key}"
                )));
            }
        }
        let mut typed = std::collections::HashMap::new();
        for key in keys {
            let array = w
                .require(&key)?
                .as_dtype_device(dtype, mlx_rs::StreamOrDevice::cpu())?;
            {
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                let policy = mlx_layers::exec_policy::MlxExecPolicy::new();
                policy.materialize_pending_loads([&array])?;
                policy.materialize(&array)?;
            }
            typed.insert(key, array);
        }
        let typed = Weights::from_map(typed);
        let model = Self::build_with_options(
            &typed,
            prefix,
            cfg,
            None,
            None,
            dtype,
            dtype,
            &EncoderLoadOptions::full(),
        )?;
        typed.verify_accessed_gpu_view()?;
        crate::primitives::weights::eval_groups(&model.param_groups())?;
        Ok(model)
    }

    /// Build from a loaded checkpoint, optionally quantizing the attention/MLP projections on load.
    /// Embeddings, the LM head, and norms always stay dense.
    pub fn from_weights_with(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::from_weights_with_options(w, prefix, cfg, quant, &EncoderLoadOptions::full())
    }

    /// Build from a loaded checkpoint under explicit [`EncoderLoadOptions`] (skipping unused
    /// `lm_head` / `norm` weights, capping loaded layers at `max_layers`, and honoring
    /// [`ComputePrecision`] / `cpu_pinned_embeddings`).
    pub fn from_weights_with_options(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        Self::from_weights_with_options_and_cancel(w, prefix, cfg, quant, options, None)
    }

    /// Construct and materialize the same caller-owned weight map with cooperative cancellation.
    pub fn from_weights_with_options_and_cancel(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        options: &EncoderLoadOptions,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        use crate::primitives::weights::{check_cancel, eval_groups_with_cancel};
        check_cancel(cancel)?;
        let (weight_dtype, compute_dtype) = resolve_mlx_dtypes(options.compute_precision);
        let model = Self::build_with_options(
            w,
            prefix,
            cfg,
            quant,
            None,
            weight_dtype,
            compute_dtype,
            options,
        )?;
        // The caller-owned-map load boundary: every source verified resident (sc-22414), then
        // every derived array evaluated (sc-24446), so no forward reads a weight or builds one
        // inside its command stream (sc-24245).
        w.verify_accessed_gpu_view_with_cancel(cancel)?;
        eval_groups_with_cancel(&model.param_groups(), cancel)?;
        Ok(model)
    }

    /// Build from a loaded checkpoint (dense or packed, any architecture) with an explicit
    /// activation/norm/RoPE `compute_dtype` while preserving compact resident weight storage
    /// (BF16 dense weights or packed Q4/Q8 weights upcast transiently per matmul via
    /// [`Projection::forward_upcast`] when `compute_dtype == Dtype::Float32`).
    pub fn from_weights_with_compute_dtype(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        compute_dtype: Dtype,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        if !matches!(
            compute_dtype,
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        ) {
            return Err(Error::Unsupported(format!(
                "from_weights_with_compute_dtype requires Float32, Float16, or Bfloat16, got {compute_dtype:?}"
            )));
        }
        let weight_dtype = if compute_dtype == Dtype::Float32 {
            COMPUTE_DTYPE
        } else {
            compute_dtype
        };
        let model = Self::build_with_options(
            w,
            prefix,
            cfg,
            quant,
            None,
            weight_dtype,
            compute_dtype,
            options,
        )?;
        w.verify_accessed_gpu_view()?;
        crate::primitives::weights::eval_groups(&model.param_groups())?;
        Ok(model)
    }

    /// Build from a loaded checkpoint with explicit resident `weight_dtype` and activation
    /// `compute_dtype` (for media encoders whose callers or fixtures need exact F32/F16/BF16
    /// resident storage parity).
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights_with_dtypes(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let model = Self::build_lazy_with_dtypes(
            w,
            prefix,
            cfg,
            quant,
            weight_dtype,
            compute_dtype,
            options,
        )?;
        w.verify_accessed_gpu_view()?;
        crate::primitives::weights::eval_groups(&model.param_groups())?;
        Ok(model)
    }

    /// Build a lazy decoder with explicit resident `weight_dtype` and activation `compute_dtype`
    /// without forcing parameter materialization (for callers that defer layer reads until a
    /// streaming/windowed pass takes over or build header-only placeholder pricing).
    #[allow(clippy::too_many_arguments)]
    pub fn build_lazy_with_dtypes(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        Self::build_with_options(
            w,
            prefix,
            cfg,
            quant,
            None,
            weight_dtype,
            compute_dtype,
            options,
        )
    }

    /// Build an encoder-only decoder loading only the weights required by `policy` (no `lm_head`,
    /// `norm` only when needed by `policy`, and only layers `0..plan.max_layers_executed`).
    pub fn from_weights_encoder(
        w: &Weights,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        policy: &TapPolicy,
    ) -> Result<Self> {
        let options = EncoderLoadOptions::for_tap_policy(policy, cfg.num_layers)
            .map_err(|e| Error::Config(e.to_string()))?;
        Self::from_weights_with_options(w, "", cfg, quant, &options)
    }

    /// [`CausalLm::from_weights_with`] without evaluating anything: every array is a lazy graph
    /// over `w`'s sources, for the provider to materialize group by group with
    /// [`Weights::materialize_groups`], releasing each group's consumed sources (sc-24446).
    pub fn build_lazy(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::build_lazy_with_options(w, prefix, cfg, quant, &EncoderLoadOptions::full())
    }

    /// [`CausalLm::build_lazy`] under explicit [`EncoderLoadOptions`].
    pub fn build_lazy_with_options(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let (weight_dtype, compute_dtype) = resolve_mlx_dtypes(options.compute_precision);
        Self::build_lazy_with_dtypes(w, prefix, cfg, quant, weight_dtype, compute_dtype, options)
    }

    /// Build a lazy sequentially streamed decoder from an already-opened non-layer [`Weights`]
    /// view `w` (embeddings, norm, LM head) plus `source` for per-pass layer streaming (`SW-7428`).
    pub fn build_sequential_lazy(
        w: &Weights,
        source: WeightsSource,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        window_size: usize,
    ) -> Result<Self> {
        let options = EncoderLoadOptions::full();
        let (weight_dtype, compute_dtype) = resolve_mlx_dtypes(options.compute_precision);
        Self::build_with_options(
            w,
            prefix,
            cfg,
            quant,
            Some((source, window_size)),
            weight_dtype,
            compute_dtype,
            &options,
        )
    }

    /// Evaluate every parameter group currently resident in this decoder.
    pub fn materialize_weights(&self) -> Result<()> {
        let check_source = || {
            if let Some((_, base)) = self.glimmer_adapter.as_deref() {
                base.ensure_unchanged()
                    .map_err(|e| Error::Config(e.to_string()))?;
            }
            Ok(())
        };
        check_source()?;
        crate::primitives::weights::eval_groups(&self.param_groups())?;
        check_source()
    }

    /// Whether a forward's activations are wider than its weights: a Gemma GeGLU whose role the
    /// activation-dtype policy keeps on the `f32` path ([`crate::primitives::activation`]) — its
    /// residual stream, every later projection's input and the final hidden state are `f32`
    /// (sc-24446). An LLM decoder's GeGLU and every SwiGLU decoder keep BF16 throughout.
    pub fn activations_promote(&self) -> bool {
        self.cfg.architecture.is_gemma()
            && gelu_precision(self.cfg.activation_role) == GeluPrecision::F32
    }

    /// When [`CausalLm::activations_promote`]: the LM head's elements, and the most elements any
    /// one decoder projection promotes ([`Projection::promoted_elements`]) — what a forward
    /// materializes as `f32` copies of BF16 weights, priced by request admission. `None`
    /// otherwise.
    pub fn promoted_weight_elements(&self) -> Option<(u64, u64)> {
        if !self.activations_promote() {
            return None;
        }
        let mut largest = 0u64;
        if let Stack::Resident(layers) = &self.stack {
            for layer in layers {
                layer.for_each_projection(&mut |p| largest = largest.max(p.promoted_elements()));
            }
        }
        let head_elements = self
            .lm_head
            .as_ref()
            .map_or(0, Projection::promoted_elements);
        Some((head_elements, largest))
    }

    /// The model's resident arrays in build order, grouped as load admission prices them
    /// (sc-24446): the arrays outside the layer stack, then one group per resident layer (a
    /// streamed stack holds none).
    pub fn param_groups(&self) -> Vec<Vec<Array>> {
        let mut outside = Vec::new();
        self.embed_tokens.push_arrays(&mut outside);
        if let Some(norm) = &self.norm {
            outside.push(norm.clone());
        }
        if let Some(lm_head) = &self.lm_head {
            lm_head.push_arrays(&mut outside);
        }
        let mut groups = vec![outside];
        if let Stack::Resident(layers) = &self.stack {
            groups.extend(layers.iter().map(LlamaLayer::arrays));
        }
        groups
    }

    /// Number of decoder blocks loaded (or available to stream). Equals `cfg.num_layers` for a
    /// full load and `max_layers` for a partial encoder load.
    pub fn loaded_layers(&self) -> usize {
        match &self.stack {
            Stack::Resident(layers) => layers.len(),
            Stack::Sequential(stream) => stream.max_layers(),
        }
    }

    /// Whether the final RMSNorm (`model.norm`) was loaded.
    pub fn has_final_norm(&self) -> bool {
        self.norm.is_some()
    }

    /// Whether the output LM head (`lm_head`) was loaded.
    pub fn has_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    fn require_norm(&self) -> Result<&Array> {
        self.norm.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "final RMSNorm (`model.norm`) was not loaded (EncoderLoadOptions::load_final_norm = false)"
                    .into(),
            )
        })
    }

    fn require_lm_head(&self) -> Result<&Projection> {
        self.lm_head.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "output head (`lm_head`) was not loaded (EncoderLoadOptions::load_lm_head = false)"
                    .into(),
            )
        })
    }

    fn require_causal_capable(&self, entrypoint: &str) -> Result<()> {
        check_causal_entrypoint_for_config(&self.cfg, entrypoint)
    }

    /// The one constructor. `stream_source` selects the layer stack's shape: `None` builds every
    /// layer here and holds it ([`Stack::Resident`]); `Some((source, window_size))` builds **no**
    /// layer here and hands the plan to a [`Stack::Sequential`] stream that materializes them per
    /// forward.
    ///
    /// Everything outside the layer stack is loaded identically either way, which is what lets the
    /// residency parity test assert a streamed pass reproduces a resident one exactly.
    #[allow(clippy::too_many_arguments)]
    fn build_with_options(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        stream_source: Option<(WeightsSource, usize)>,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let num_layers_to_load = options
            .resolve_num_layers(cfg.num_layers)
            .map_err(|e| Error::Config(e.to_string()))?;

        if let Some(plan) = &w.glimmer_plan {
            plan.base()
                .ensure_unchanged()
                .map_err(|e| Error::Config(e.to_string()))?;
            if cfg.architecture != Architecture::Glimmer
                || num_layers_to_load != glimmer::NUM_LAYERS
                || !prefix.is_empty()
                || options != &EncoderLoadOptions::full()
                || quant.is_some()
                || weight_dtype != Dtype::Bfloat16
                || compute_dtype != Dtype::Bfloat16
                || w.has_peft_bindings()
            {
                return Err(Error::Unsupported(
                    "packed Glimmer requires its complete sealed BF16-compute decoder".into(),
                ));
            }
        }
        if let Some(factors) = w.glimmer_lora.as_ref() {
            factors.ensure_unchanged()?;
            if cfg.architecture != Architecture::Glimmer
                || num_layers_to_load != glimmer::NUM_LAYERS
                || !prefix.is_empty()
                || options != &EncoderLoadOptions::full()
                || quant.is_some()
                || weight_dtype != Dtype::Bfloat16
                || compute_dtype != Dtype::Bfloat16
                || w.has_peft_bindings()
                || stream_source.as_ref().map(|(source, _)| source) != factors.source()
            {
                return Err(Error::Unsupported("Glimmer adapter requires the matching full frozen decoder and sealed layer source".into()));
            }
        }
        let bindings_before = w.native_bindings();
        let layout = resolve_checkpoint_layout(w, prefix, &cfg, options);
        let upcast_projections = compute_dtype != weight_dtype;
        let cast_if_needed = |a: &Array, target: Dtype| -> Result<Array> {
            if a.dtype() == target {
                Ok(a.clone())
            } else {
                Ok(a.as_dtype(target)?)
            }
        };
        let req_weight =
            |key: &str| -> Result<Array> { cast_if_needed(w.require(key)?, weight_dtype) };
        let req_compute =
            |key: &str| -> Result<Array> { cast_if_needed(w.require(key)?, compute_dtype) };

        // **Gemma-2 / Gemma-3** norms are `(1 + weight)`; fold the +1 into the stored weight so the
        // standard `rms_norm` applies it. (Llama / Qwen3 / Qwen3-VL / Qwen2.5-VL / GLM-4 / ChatGLM3
        // norm weights are standard RMSNorm — used verbatim. **Gemma 4** is also verbatim:
        // `Gemma4UnifiedRMSNorm` multiplies by the stored weight, whose initializer is ones, so
        // folding +1 in would corrupt every norm — hence `norm_unit_offset` rather than `is_gemma`.)
        let norm_offset = cfg.architecture.norm_unit_offset();
        // Every Gemma generation shares the √hidden embedding scale and the GeGLU
        // (`gelu_pytorch_tanh`) MLP.
        let gemma = cfg.architecture.is_gemma();
        let norm_w = |key: &str| -> Result<Array> {
            let t = req_compute(key)?;
            if norm_offset {
                Ok(add(&t, &Array::from_f32(1.0).as_dtype(t.dtype())?)?)
            } else {
                Ok(t)
            }
        };

        let embed_key = &layout.embed_key;
        let embed_base = embed_key.strip_suffix(".weight").unwrap_or(embed_key);
        let embed_scales_key = format!("{embed_base}.scales");
        let cpu_pinned = options.cpu_pinned_embeddings;
        let embed_tokens = if let Some(plan) = &w.glimmer_plan {
            let invalid = || Error::Config("missing native Glimmer embedding".into());
            match plan.weights() {
                glimmer::source::Weights::Q8(q) => {
                    let matrix = q.matrix(embed_base).ok_or_else(invalid)?;
                    let mlx_layers::glimmer_q8::Weight::Embedding(inner) =
                        mlx_layers::glimmer_q8::load(matrix, w)?
                    else {
                        return Err(invalid());
                    };
                    TokenEmbedding::Quantized {
                        inner,
                        cpu_pinned: false,
                    }
                }
                glimmer::source::Weights::Int4(_) => {
                    let Some(Projection::Native(p @ mlx_layers::NativeProjection::GlimmerInt4(_))) =
                        Projection::native(w, embed_key, false)?
                    else {
                        return Err(invalid());
                    };
                    TokenEmbedding::Native(p)
                }
                _ => return Err(invalid()),
            }
        } else if let Some(Projection::Native(p)) = Projection::native(w, embed_key, false)? {
            TokenEmbedding::Native(p)
        } else if w.contains(&embed_scales_key) {
            let weight = w.require(embed_key)?;
            let scales = w.require(&embed_scales_key)?;
            let biases = w.require(&format!("{embed_base}.biases"))?;
            let spec = resolve_mlx_quant_spec(
                embed_key,
                weight,
                scales,
                biases,
                Some(cfg.hidden_size),
                cfg.tensor_quant(embed_key, cfg.quantization),
            )?;
            TokenEmbedding::Quantized {
                inner: QuantizedEmbedding::from_quantized(
                    weight.clone(),
                    scales.clone(),
                    biases.clone(),
                    spec.group_size,
                    spec.bits,
                    weight_dtype,
                )?,
                cpu_pinned,
            }
        } else {
            TokenEmbedding::Dense {
                weight: req_weight(embed_key)?,
                cpu_pinned,
            }
        };
        let norm = if !options.load_final_norm
            || (layout.final_norm_optional && !w.contains(&layout.final_norm_key))
        {
            None
        } else {
            Some(norm_w(&layout.final_norm_key)?)
        };
        let lm_head = if !options.load_lm_head {
            None
        } else if cfg.tie_word_embeddings {
            Some(embed_tokens.tied_projection())
        } else {
            let head_key = &layout.head_key;
            let head_base = head_key.strip_suffix(".weight").unwrap_or(head_key);
            let head_scales_key = format!("{head_base}.scales");
            if let Some(plan) = &w.glimmer_plan {
                Some(crate::primitives::weights::glimmer_projection(
                    plan, w, head_key,
                )?)
            } else if let Some(native) = Projection::native(w, head_key, false)? {
                Some(native)
            } else if w.contains(&head_scales_key) {
                let weight = w.require(head_key)?;
                let scales = w.require(&head_scales_key)?;
                let biases = w.require(&format!("{head_base}.biases"))?;
                let spec = resolve_mlx_quant_spec(
                    head_key,
                    weight,
                    scales,
                    biases,
                    Some(cfg.hidden_size),
                    cfg.tensor_quant(head_key, cfg.quantization),
                )?;
                Some(Projection::from_quantized(
                    weight.clone(),
                    scales.clone(),
                    biases.clone(),
                    spec,
                    weight_dtype,
                )?)
            } else {
                Some(Projection::Dense {
                    weight: req_weight(head_key)?,
                    bias: None,
                })
            }
        };

        let mut plan = LayerPlan::new(
            &cfg,
            layout.layers_root,
            weight_dtype,
            compute_dtype,
            upcast_projections,
        );
        plan.glimmer_lora = w.glimmer_lora.clone();
        plan.glimmer_plan = w.glimmer_plan.clone();
        let glimmer_mode = glimmer_build(w.glimmer_plan.as_deref(), &cfg, quant, weight_dtype);
        plan.glimmer_mode = glimmer_mode;
        let (stack, sequential_native_projections) = match stream_source {
            None => {
                let mut layers = Vec::with_capacity(num_layers_to_load);
                for i in 0..num_layers_to_load {
                    layers.push(plan.load(w, &cfg, quant, i)?);
                }
                (Stack::Resident(layers), false)
            }
            // No layer is built here — that is the whole point. The plan travels to the stream and
            // each layer is materialized, run and dropped inside the forward.
            Some((source, window_size)) => {
                let mut shard_plan = source.resolve_shard_plan()?;
                shard_plan.glimmer = w.glimmer_plan.clone();
                let has_native = match &shard_plan.glimmer {
                    Some(p) => matches!(p.weights(), glimmer::source::Weights::Int4(_)),
                    None => shard_plan.has_native_decoder_projections(num_layers_to_load)?,
                };
                (
                    Stack::Sequential(Box::new(crate::residency::SequentialStack::new(
                        shard_plan,
                        plan,
                        quant,
                        num_layers_to_load,
                        window_size,
                    ))),
                    has_native,
                )
            }
        };

        // Gemma 3 & Gemma 4 resolve their RoPE per layer type; every uniform architecture builds
        // one table and leaves `full_rope` `None`, which keeps its stack pass exactly what it was.
        let (rope, full_rope) = match &cfg.gemma4 {
            Some(g) => (
                g.for_type(LayerAttentionType::Sliding).build_rope(),
                Some(g.for_type(LayerAttentionType::Full).build_rope()),
            ),
            None if cfg.architecture == Architecture::Glimmer
                && cfg.rope_scaling.is_none()
                && cfg.rotary_dim() == cfg.head_dim =>
            {
                (Rope::glimmer(cfg.head_dim, cfg.rope_theta)?, None)
            }
            None => (cfg.build_rope(), None),
        };
        // Only the weight-free Glimmer frequency table is evaluated above. The checkpoint buffers
        // have GPU views that can lag the CPU's (sc-22414); the callers force them resident and verified
        // *before* any forward builds a graph over them — `from_weights_with` /
        // `from_file_sequential` / `from_source_sequential` up front, the provider group by group
        // (`Weights::materialize_groups`). Under `Stack::Sequential` that is the resident set
        // (embeddings, final norm, LM head) — the streamed layers are verified per pass in
        // `crate::residency::SequentialStack::run_layer_in_window`.
        Ok(Self {
            embed_tokens,
            stack,
            norm,
            lm_head,
            rope,
            full_rope,
            native_projections: w.native_bindings() != bindings_before
                || sequential_native_projections,
            load_quant: quant,
            weights_identity: String::new(),
            glimmer_plan: w.glimmer_plan.clone(),
            glimmer_mode,
            glimmer_adapter: w
                .glimmer_lora
                .as_ref()
                .map(|f| Box::new((f.bank.cache_identity(), f.base.clone()))),
            embed_scale: gemma.then(|| (cfg.hidden_size as f32).sqrt()),
            final_softcap: cfg.final_logit_softcap,
            compute_dtype,
            rope_dtype: if cfg.architecture == Architecture::Glimmer {
                Dtype::Float32
            } else {
                compute_dtype
            },
            upcast_projections,
            training_frequency_storage: None,
            cfg,
        })
    }

    /// Build a decoder whose layers are **streamed** — materialized one at a time from `path` and
    /// dropped after each one runs — instead of held resident (sc-18798).
    ///
    /// `path` must be the same single `.safetensors` file [`Weights::from_file`] would read, because
    /// the stream re-opens it on every forward. Everything outside the layer stack (embeddings, the
    /// final norm, the LM head) is loaded once and stays resident: it is a few percent of the
    /// weights and the whole point is to bound the 48-layer stack.
    ///
    /// See [`crate::residency`] for the policy seam, what this does and does not bound, and the two
    /// hazards (evaluate before dropping; drain the view) that make it a real release rather than a
    /// resident pass with extra steps.
    pub fn from_file_sequential(
        path: impl AsRef<std::path::Path>,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::from_file_sequential_with_options(
            path,
            prefix,
            cfg,
            quant,
            &EncoderLoadOptions::full(),
        )
    }

    /// [`CausalLm::from_file_sequential`] under explicit [`EncoderLoadOptions`].
    pub fn from_file_sequential_with_options(
        path: impl AsRef<std::path::Path>,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        Self::from_source_sequential(
            WeightsSource::File(path.as_ref().to_path_buf()),
            prefix,
            cfg,
            quant,
            1,
            options,
        )
    }

    /// Build a decoder whose layers are streamed in `window_size`-layer windows from either a
    /// single `.safetensors` file or a sharded directory ([`WeightsSource`]).
    ///
    /// Non-layer weights (embeddings, final norm, LM head) are loaded once from
    /// `WeightsSource::open_non_layer` (so layer-only shards in a sharded snapshot are not
    /// touched at load time); per-pass execution opens only shards required for
    /// `0..plan.max_layers_executed` and flushes + clears the MLX buffer cache every `window_size`
    /// layers.
    pub fn from_source_sequential(
        source: WeightsSource,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        window_size: usize,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let (weight_dtype, compute_dtype) = resolve_mlx_dtypes(options.compute_precision);
        Self::from_source_sequential_with_dtypes(
            source,
            prefix,
            cfg,
            quant,
            window_size,
            weight_dtype,
            compute_dtype,
            options,
        )
    }

    /// [`CausalLm::from_source_sequential`] with explicit resident `weight_dtype` and activation
    /// `compute_dtype`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_source_sequential_with_dtypes(
        source: WeightsSource,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        window_size: usize,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let w = source.open_non_layer()?;
        let model = Self::build_with_options(
            &w,
            prefix,
            cfg,
            quant,
            Some((source, window_size)),
            weight_dtype,
            compute_dtype,
            options,
        )?;
        w.verify_accessed_gpu_view()?;
        crate::primitives::weights::eval_groups(&model.param_groups())?;
        Ok(model)
    }

    /// The streaming window size when loaded under `Stack::Sequential`, or `None` when resident.
    pub fn stream_window_size(&self) -> Option<usize> {
        match &self.stack {
            Stack::Resident(_) => None,
            Stack::Sequential(s) => Some(s.window_size()),
        }
    }

    /// Update the layer streaming window size when loaded under `Stack::Sequential`. No-op on a
    /// resident stack.
    pub fn set_stream_window_size(&self, window: usize) {
        if let Stack::Sequential(s) = &self.stack {
            s.set_window_size(window);
        }
    }

    /// Quantize dense decoder-layer projections (and optionally dense token embeddings) in place
    /// at `spec`, leaving already-quantized and native projections untouched. Under
    /// `Stack::Sequential`, records `spec` on the stream so layers materialized on subsequent
    /// forwards are quantized identically to their resident twins.
    pub fn quantize_in_place(
        &mut self,
        spec: QuantSpec,
        quantize_embeddings: bool,
        cast_embed_to_bf16: bool,
    ) -> Result<()> {
        if self.glimmer_adapter.is_some() || self.glimmer_mode.is_some() {
            return Err(Error::Unsupported(
                "cannot requantize a Glimmer decoder".into(),
            ));
        }
        if quantize_embeddings {
            let scale_dtype = if cast_embed_to_bf16 {
                Dtype::Bfloat16
            } else {
                match &self.embed_tokens {
                    TokenEmbedding::Dense { weight, .. } => weight.dtype(),
                    _ => self.compute_dtype,
                }
            };
            self.embed_tokens
                .quantize(spec, cast_embed_to_bf16, scale_dtype)?;
        }
        match &mut self.stack {
            Stack::Resident(layers) => {
                for layer in layers {
                    layer.quantize_projections(spec)?;
                }
            }
            Stack::Sequential(stream) => {
                stream.set_quant(Some(spec));
            }
        }
        if self.cfg.quantization.is_none() {
            self.load_quant = Some(spec);
        }
        Ok(())
    }

    /// Attach or reload the final RMSNorm (`{parent_prefix}.model.norm.weight`) and output head
    /// (`{parent_prefix}.lm_head.weight`) onto an encoder-only decoder so it can also drive
    /// autoregressive KV-cached decode (e.g. FLUX.2-dev caption upsampling).
    pub fn attach_generation_head(
        &mut self,
        w: &Weights,
        parent_prefix: &str,
        quant: Option<QuantSpec>,
    ) -> Result<()> {
        let join_p = |suffix: &str| {
            if parent_prefix.is_empty() {
                suffix.to_string()
            } else {
                format!("{parent_prefix}.{suffix}")
            }
        };
        let norm_key = join_p("model.norm.weight");
        let norm = w.require(&norm_key)?.as_dtype(self.compute_dtype)?;
        let norm = if self.cfg.architecture.norm_unit_offset() {
            add(&norm, &Array::from_f32(1.0).as_dtype(norm.dtype())?)?
        } else {
            norm
        };
        let head_key = join_p("lm_head.weight");
        let head_base = head_key.strip_suffix(".weight").unwrap_or(&head_key);
        let head_scales_key = format!("{head_base}.scales");
        let weight_dtype = if self.upcast_projections {
            COMPUTE_DTYPE
        } else {
            self.compute_dtype
        };
        let lm_head = if let Some(native) = Projection::native(w, &head_key, false)? {
            native
        } else if w.contains(&head_scales_key) {
            let weight = w.require(&head_key)?;
            let scales = w.require(&head_scales_key)?;
            let biases = w.require(&format!("{head_base}.biases"))?;
            let spec = resolve_mlx_quant_spec(
                &head_key,
                weight,
                scales,
                biases,
                Some(self.cfg.hidden_size),
                quant.or(self.cfg.quantization),
            )?;
            Projection::from_quantized(
                weight.clone(),
                scales.clone(),
                biases.clone(),
                spec,
                weight_dtype,
            )?
        } else {
            Projection::Dense {
                weight: w.require(&head_key)?.as_dtype(weight_dtype)?,
                bias: None,
            }
        };
        w.verify_accessed_gpu_view()?;
        let mut group = vec![norm.clone()];
        lm_head.push_arrays(&mut group);
        crate::primitives::weights::eval_groups(&[group])?;
        self.norm = Some(norm);
        self.lm_head = Some(lm_head);
        Ok(())
    }

    /// Gather token embeddings for `input_ids` on the MLX CPU stream as `Float32` (for host-side
    /// conditioning degeneracy screening without depending on GPU weight visibility).
    pub fn embed_on_cpu(&self, input_ids: &Array) -> Result<Array> {
        self.embed_tokens.forward_on_cpu_f32(input_ids)
    }

    /// Source weight arrays backing the token embedding table (for GPU coherence verification).
    pub fn token_embedding_sources(&self) -> Vec<(&'static str, &Array)> {
        self.embed_tokens.sources()
    }

    /// Inspect packed `(wq, scales, biases, group_size, bits)` of the token embedding table, or
    /// `None` if dense or native.
    pub fn probe_quant_embed(&self) -> Option<(&Array, &Array, &Array, i32, i32)> {
        self.embed_tokens.probe_quant()
    }

    /// Total byte size of currently resident arrays (embeddings, optional norm/lm_head, and any
    /// resident layers; streamed stacks contribute only their non-layer resident tensors).
    pub fn resident_nbytes(&self) -> usize {
        let mut total = self.embed_tokens.nbytes();
        if let Some(norm) = &self.norm {
            total += norm.nbytes();
        }
        if let Some(head) = &self.lm_head {
            let mut out = Vec::new();
            head.push_arrays(&mut out);
            total += out.iter().map(|a| a.nbytes()).sum::<usize>();
        }
        if let Stack::Resident(layers) = &self.stack {
            for layer in layers {
                total += layer.arrays().iter().map(|a| a.nbytes()).sum::<usize>();
            }
        }
        total
    }

    /// References to each resident layer's `input_layernorm.weight` array, for storage-identity
    /// witnesses in iOS residency proofs (empty when streamed).
    pub fn layer_input_norm_witnesses(&self) -> Vec<&Array> {
        match &self.stack {
            Stack::Resident(layers) => layers.iter().map(|layer| &layer.input_ln).collect(),
            Stack::Sequential(_) => Vec::new(),
        }
    }

    /// The resident layer stack, or a typed refusal when this model streams its layers.
    ///
    /// Every decode path other than the hidden-state forward goes through here. A sequential model
    /// reaching one of them is a wiring bug, and the refusal says so rather than running a stack
    /// pass that would quietly produce embedding-shaped nonsense.
    fn resident_layers(&self) -> Result<&[LlamaLayer]> {
        match &self.stack {
            Stack::Resident(layers) => Ok(layers),
            Stack::Sequential(_) => Err(Error::Unsupported(
                "this decode path needs the resident layer stack, but the model was loaded under \
                 sequential residency (CausalLm::from_file_sequential). Only the hidden-state \
                 forward — the text-encoder path — is wired to stream."
                    .to_string(),
            )),
        }
    }

    /// The streaming loader's observation record, or `None` when this model holds its layers
    /// resident.
    ///
    /// This is the **loader identity**, and it is `Option` rather than a counter that reads zero on
    /// purpose: under [`crate::residency::EncoderResidency::Resident`] the streaming loader is not
    /// constructed at all, so there is nothing to report — which is a different claim from "the
    /// streaming loader ran and happened to materialize nothing". Output comparison cannot tell
    /// those apart, or tell either of them from a streamed pass; this can.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match &self.stack {
            Stack::Resident(_) => None,
            Stack::Sequential(s) => Some(s.observation()),
        }
    }

    /// The model config.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Whether the decoder holds native or affine quantized projections.
    pub fn is_quantized(&self) -> bool {
        self.native_projections
            || self.resident_quant().is_some()
            || match &self.stack {
                Stack::Resident(layers) => layers.iter().any(LlamaLayer::has_quantized_projections),
                Stack::Sequential(_) => false,
            }
    }

    /// Inspect each resident Gemma 4 MoE layer's routed expert banks (`(&GateUp, &SwitchLinear)`).
    pub fn gemma4_moe_banks(&self) -> Result<Vec<(&MoeGateUp, &SwitchLinear)>> {
        let layers = self.resident_layers()?;
        Ok(layers
            .iter()
            .filter_map(|layer| match &layer.ffn {
                Ffn::Gemma4Moe(g4) => Some((g4.moe.gate_up(), g4.moe.down())),
                _ => None,
            })
            .collect())
    }

    /// The affine spec the quantized projections hold — the snapshot's stored one, which its
    /// projections load as stored, else the load-time spec — or `None` for dense projections.
    pub fn resident_quant(&self) -> Option<QuantSpec> {
        self.cfg.quantization.or(self.load_quant)
    }

    /// The generic source census omits Glimmer affine and fractional matrices.
    /// Inspect the resident decoder operands (including adapted bases) without
    /// materializing a tensor or counting transient staged layers.
    pub(crate) fn glimmer_projection_report(&self) -> Vec<core_llm::ProjectionReport> {
        use mlx_layers::{adapters::LinearBase, NativeProjection};
        let (Stack::Resident(layers), Some(plan), Some(head)) =
            (&self.stack, &self.glimmer_plan, &self.lm_head)
        else {
            return Vec::new();
        };
        let mut dense = core_llm::ProjectionReport::default();
        let mut packed = core_llm::ProjectionReport::default();
        let mut valid = true;
        let mut count = |projection: &Projection| {
            let retained = |weight: &Array| {
                (matches!(plan.weights(), glimmer::source::Weights::Q8(_))
                    && weight.dtype() == Dtype::Bfloat16)
                    .then(|| ("dense", weight.size() as u64, weight.nbytes()))
            };
            let affine = |w: &Array, scales: &Array, biases: &Array| {
                (
                    "mlx_q8",
                    w.size() as u64 * 4,
                    w.nbytes() + scales.nbytes() + biases.nbytes(),
                )
            };
            let int4 = |p: &mlx_layers::glimmer_int4::Packed| {
                let [rows, cols] = p.shape();
                (p.format_id(), rows as u64 * cols as u64, p.nbytes())
            };
            let entry = match projection {
                Projection::Dense { weight, bias: None } => retained(weight),
                Projection::Quantized(q)
                    if q.bits == 8 && q.group_size == mlx_layers::glimmer_q8::GROUP_SIZE =>
                {
                    Some(affine(&q.weight, &q.scales, &q.biases))
                }
                Projection::Native(NativeProjection::GlimmerInt4(p)) => Some(int4(p)),
                Projection::Adapted(a) => match &a.base {
                    LinearBase::Dense(l) if l.bias.value.is_none() => retained(&l.weight.value),
                    LinearBase::GlimmerInt4(p) => Some(int4(p)),
                    LinearBase::Quantized(q)
                        if q.bits == 8 && q.group_size == mlx_layers::glimmer_q8::GROUP_SIZE =>
                    {
                        Some(affine(
                            &q.inner.weight.value,
                            &q.scales.value,
                            &q.biases.value,
                        ))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((kind, params, bytes)) = entry {
                let report = if kind == "dense" {
                    &mut dense
                } else {
                    &mut packed
                };
                if report.count == 0 {
                    report.kind = kind.into();
                }
                valid &= report.kind == kind;
                report.count += 1;
                report.params += params;
                report.resident_bytes += bytes as u64;
            } else {
                valid = false;
            }
        };
        for layer in layers {
            layer.for_each_projection(&mut count);
        }
        count(head);
        [dense, packed]
            .into_iter()
            .filter(|report| valid && report.count > 0)
            .collect()
    }

    pub(crate) fn glimmer_int4(&self) -> bool {
        self.glimmer_plan
            .as_ref()
            .is_some_and(|p| matches!(p.weights(), glimmer::source::Weights::Int4(_)))
    }

    fn check_glimmer_cache(&self, cache: &mut dyn KvCache) -> Result<()> {
        if let Some(plan) = &self.glimmer_plan {
            let q4 = plan.mode().kv(glimmer::Attention::Global) == glimmer::source::Kv::Int4;
            if cache
                .as_any_mut()
                .downcast_mut::<ContiguousKvCache>()
                .is_none_or(|c| {
                    !c.matches_windows(
                        (0..self.loaded_layers()).map(|i| self.cfg.layer_sliding_window(i)),
                    ) || c.is_glimmer_int4() != q4
                })
            {
                return Err(Error::Config(
                    "Glimmer cache does not match the selected package mode".into(),
                ));
            }
        }
        Ok(())
    }

    /// A fresh contiguous KV cache sized for this model.
    pub fn new_cache(&self) -> ContiguousKvCache {
        if self.cfg.architecture == Architecture::Glimmer {
            if let Some(plan) = &self.glimmer_plan {
                if plan.mode().kv(glimmer::Attention::Global) == glimmer::source::Kv::Int4 {
                    return ContiguousKvCache::glimmer_int4(plan.config())
                        .expect("validated INT4 Glimmer plan");
                }
            }
            return ContiguousKvCache::with_windows(
                (0..self.loaded_layers())
                    .map(|i| self.cfg.layer_sliding_window(i))
                    .collect(),
            );
        }
        ContiguousKvCache::new(self.loaded_layers())
    }

    /// A fresh single-sequence **paged** KV cache (story 7169) sized for this model, with
    /// `block_size`-token blocks.
    pub fn new_paged_cache(&self, block_size: usize) -> PagedKvCache {
        PagedKvCache::new(self.loaded_layers(), block_size)
    }

    /// A single-sequence paged cache under the compressed-KV policy (sc-20680; crate-internal since
    /// the sc-20688 review, so no external caller can arm per-sequence paged compression): with the
    /// qualified opt-in, a request the qualification table admits runs on K8V8 pages of
    /// `request.packed_pool` read in place by the fused paged reader; every other request runs the
    /// established dense [`PagedKvCache`] on `request.dense_pool`, with its reason in
    /// [`PagedCacheSelection::report`].
    pub(crate) fn select_paged_cache(&self, request: PagedCacheRequest<'_>) -> PagedCacheSelection {
        crate::kv_policy::select_paged_cache(self, request)
    }

    /// The engine's cached-decode compute dtype (bf16): activations, logits and the K/V cache.
    pub const COMPUTE_DTYPE: Dtype = COMPUTE_DTYPE;

    /// The instance's compute/cache dtype. Legacy constructors default to BF16.
    pub const fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    /// Override the dtype used to build RoPE `(cos, sin)` tables (defaults to [`Self::compute_dtype`]).
    ///
    /// Setting `Dtype::Float32` on a `Bfloat16` decoder preserves mixed-precision F32-RoPE
    /// promotion: embeddings, initial layer-0 norms/projections, and weights stay `Bfloat16`, while
    /// `Float32` RoPE tables promote rotated Q/K, SDPA, subsequent layer outputs, and the final
    /// norm to `Float32`.
    pub fn with_rope_dtype(mut self, dtype: Dtype) -> Result<Self> {
        if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
            return Err(Error::Unsupported(format!(
                "with_rope_dtype requires Float32, Float16, or Bfloat16, got {dtype:?}"
            )));
        }
        self.rope_dtype = dtype;
        Ok(self)
    }

    /// The dtype used to build RoPE `(cos, sin)` tables (defaults to [`Self::compute_dtype`]).
    pub const fn rope_dtype(&self) -> Dtype {
        self.rope_dtype
    }

    /// Enable ONLY the pinned HF training teacher's Module.to(dtype) buffer-value
    /// rounding, on a fresh model before any forward/cache. Generic explicit-dtype
    /// constructors deliberately retain legacy F32-frequency inference semantics.
    pub fn with_training_frequency_storage(mut self) -> Result<Self> {
        if !self.cfg.architecture.is_qwen3_vl() || self.is_quantized() {
            return Err(Error::Unsupported(
                "training frequency profile requires a dense Qwen3-VL teacher".into(),
            ));
        }
        if self.training_frequency_storage == Some(self.compute_dtype) {
            return Ok(self);
        }
        self.rope = self
            .rope
            .with_training_frequency_storage(self.compute_dtype)?;
        self.full_rope = self
            .full_rope
            .as_ref()
            .map(|r| r.with_training_frequency_storage(self.compute_dtype))
            .transpose()?;
        self.training_frequency_storage = Some(self.compute_dtype);
        Ok(self)
    }

    pub fn training_frequency_storage_dtype(&self) -> Option<Dtype> {
        self.training_frequency_storage
    }

    /// Name the weight files this decoder was loaded from (for example each file's name, size
    /// and modification time), so its [`Self::cache_fingerprint`] changes when they are replaced.
    pub fn with_weights_identity(mut self, identity: impl Into<String>) -> Self {
        self.weights_identity = identity.into();
        self
    }

    /// SHA-256 (hex) of everything in the loaded decoder that shapes its K/V (sc-20681): the whole
    /// parsed config (geometry, vocabulary, RoPE theta and scaling, attention variants, a
    /// pre-quantized checkpoint's quantization spec), the cached K/V dtype, the load-time
    /// quantization (its bits and group size, so Q4 and Q8 loads of the same weights differ) and
    /// the weights' identity ([`Self::with_weights_identity`], so replaced weights at the same
    /// path differ; sc-20688 review). Paged prefix stores and snapshots key on it next to the
    /// caller's model name, so decoders named alike but configured or weighted differently never
    /// share pages.
    pub fn cache_fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut described = format!(
            "{:?}|kv={:?}|quantized={}|load_quant={:?}|weights={}",
            self.cfg,
            self.compute_dtype,
            self.is_quantized(),
            self.load_quant,
            self.weights_identity
        );
        if let Some(plan) = &self.glimmer_plan {
            described.push_str(&format!(
                "|glimmer={:?}@{}",
                plan.mode(),
                plan.base().revision()
            ));
        } else if let Some(mode) = self.glimmer_mode {
            described.push_str(&format!("|glimmer={mode:?}"));
        }
        if let Some((identity, _)) = self.glimmer_adapter.as_deref() {
            described.push_str(&format!("|glimmer_lora={identity}"));
        }
        // Preserve the exact legacy fingerprint when the frequency values are F32.
        if let Some(storage) = self.training_frequency_storage {
            if storage != Dtype::Float32 {
                described.push_str(&format!("|hf_training_frequency={storage:?}"));
            }
        }
        if self.rope_dtype != self.compute_dtype {
            described.push_str(&format!("|rope={:?}", self.rope_dtype));
        }
        format!("{:x}", Sha256::digest(described.as_bytes()))
    }

    /// Build per-row RoPE `(cos, sin)` tables for a `[rows, cols]` grid of absolute positions
    /// (row-major flat `positions`, length `rows * cols`). Each is `[rows, cols, rope_dim]` in
    /// [`Self::rope_dtype`].
    ///
    /// This is the **primary** schedule only. A Gemma 4 model also has a `full_attention` schedule
    /// at a different head dim, which no single pair can carry — see
    /// [`CausalLm::decode_logits_masked_at`], which builds both from the same positions.
    pub fn rope_tables(&self, positions: &[i32], rows: i32, cols: i32) -> Result<(Array, Array)> {
        Self::grid(&self.rope, positions, rows, cols, self.rope_dtype)
    }

    /// Build contiguous primary RoPE `(cos, sin)` tables `[1, seq_len, rope_dim]` for positions
    /// `offset..offset + seq_len` in [`Self::rope_dtype`].
    pub fn rope_tables_seq(&self, seq_len: i32, offset: i32) -> Result<(Array, Array)> {
        self.rope.cos_sin(seq_len, offset, self.rope_dtype)
    }

    /// One `rope`'s `(cos, sin)` reshaped to a `[rows, cols, rope_dim]` grid.
    fn grid(
        rope: &Rope,
        positions: &[i32],
        rows: i32,
        cols: i32,
        dtype: Dtype,
    ) -> Result<(Array, Array)> {
        let (cos, sin) = rope.cos_sin_at(positions, dtype)?; // [1, rows*cols, rope_dim]
        let hd = rope.dim();
        Ok((
            cos.reshape(&[rows, cols, hd])?,
            sin.reshape(&[rows, cols, hd])?,
        ))
    }

    /// The RoPE tables a stack pass over `s` contiguous positions starting at `offset` needs — one
    /// pair per layer type the model has.
    fn stack_rope(&self, s: i32, offset: i32) -> Result<RopeTables> {
        Ok(RopeTables {
            primary: self.rope.cos_sin(s, offset, self.rope_dtype)?,
            full: match &self.full_rope {
                Some(r) => Some(r.cos_sin(s, offset, self.rope_dtype)?),
                None => None,
            },
        })
    }

    /// The RoPE tables for an explicit `[rows, cols]` grid of absolute positions — the batched
    /// (per-sequence positions) form of [`CausalLm::stack_rope`].
    fn stack_rope_at(&self, positions: &[i32], rows: i32, cols: i32) -> Result<RopeTables> {
        Ok(RopeTables {
            primary: Self::grid(&self.rope, positions, rows, cols, self.rope_dtype)?,
            full: match &self.full_rope {
                Some(r) => Some(Self::grid(r, positions, rows, cols, self.rope_dtype)?),
                None => None,
            },
        })
    }

    /// Whether this model resolves attention **per layer type** rather than uniformly (Gemma 4).
    /// The entry points that take caller-built `(cos, sin)` cannot serve such a model — one pair
    /// cannot span two head dims — and refuse it rather than rotating half the stack wrongly.
    fn needs_per_type_rope(&self) -> bool {
        self.full_rope.is_some()
    }

    /// Embed token ids `[batch, seq]` → `[batch, seq, hidden]` (bf16). Gemma scales by √hidden.
    pub fn embed(&self, input_ids: &Array) -> Result<Array> {
        let e = self.embed_raw(input_ids)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_q8_equations::embedding(&self.embed_tokens, input_ids, &e)?;
        if self.cfg.architecture == Architecture::Glimmer {
            let y = glimmer_text_rms(&e, None, self.cfg.rms_norm_eps, self.glimmer_mode, false)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            let y = observe_rms(RmsSite::Embed, &e, None, self.cfg.rms_norm_eps, y)?;
            return Ok(y);
        }
        match self.embed_scale {
            Some(s) => Ok(multiply(&e, &Array::from_f32(s).as_dtype(e.dtype())?)?),
            None => Ok(e),
        }
    }

    /// Raw unscaled token embeddings `[batch, seq]` → `[batch, seq, hidden]` (no Gemma `√hidden`
    /// scaling). RedHat's Gemma 4 DFlash2 block draft consumes raw `embed_tokens.weight`.
    pub fn embed_raw(&self, input_ids: &Array) -> Result<Array> {
        Ok(self
            .embed_tokens
            .forward(input_ids)?
            .as_dtype(self.compute_dtype)?)
    }

    /// Project already-normalized hidden rows `[.., hidden]` through `lm_head` WITHOUT applying
    /// `final_logit_softcapping`. RedHat's Gemma 4 DFlash2 draft computes unary logits from the
    /// raw linear projection.
    pub fn lm_head_raw(&self, normed_rows: &Array) -> Result<Array> {
        let lm_head = self.require_lm_head()?;
        if self.upcast_projections {
            lm_head.forward_upcast(normed_rows)
        } else if let (Some(glimmer::source::Mode::Int4 { .. }), [_, _]) =
            (self.glimmer_mode, normed_rows.shape())
        {
            // A draft's rows. The packed head is read in place, as for the target's own rows.
            let logits = mlx_layers::block_gemv::projection(lm_head, &normed_rows.expand_dims(0)?)?;
            Ok(logits.reshape(&[normed_rows.shape()[0], -1])?)
        } else {
            lm_head.forward(normed_rows)
        }
    }

    /// Gather dense rows of `lm_head` by token id (used by DSpine if ever attached; DFlash2 only
    /// calls [`Self::lm_head_raw`]).
    pub fn lm_head_rows(&self, ids: &Array) -> Result<Array> {
        self.require_lm_head()?.rows(ids)
    }

    /// Build a quantized draft-only shadow `lm_head` over a dense BF16 `CausalLm` head (respecting
    /// `tie_word_embeddings`), returning `Ok(None)` when the decoder is already quantized. Target
    /// verification continues to use the unmodified dense `lm_head` (SW-7353 AC2 / SW-7413).
    pub(crate) fn build_draft_shadow_lm_head(
        &self,
        precision: core_llm::BlockDraftPrecision,
    ) -> Result<Option<Projection>> {
        if self.is_quantized() || self.native_projections {
            return Ok(None);
        }
        crate::models::block_draft::build_draft_shadow_lm_head(self.require_lm_head()?, precision)
    }

    /// Run a forward step over token ids and return logits for the **last** position only,
    /// `[batch, vocab]`. `offset` is the position of the first input token (number of cached
    /// positions).
    pub fn decode_logits(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        if self.cfg.architecture == Architecture::Glimmer {
            use crate::models::qwen35::qwen4;
            let n = input_ids.shape()[1];
            glimmer::check_positions(offset as usize, n as usize)
                .map_err(|e| Error::Config(e.to_string()))?;
            // Slice before embedding so even a million-token prompt never constructs
            // a prompt-length hidden state.
            if n > qwen4::prefill_tokens() {
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                use mlx_rs::ops::indexing::TryIndexOp as _;
                for piece in qwen4::prefill_pieces(n) {
                    let x = self.embed(&input_ids.try_index((.., piece.clone()))?)?;
                    let ropes = self.stack_rope(piece.end - piece.start, offset + piece.start)?;
                    if piece.end == n {
                        return self.forward_to_last_logits(&x, cache, &ropes, AttnMask::Causal);
                    }
                    let h = self.run_decoder_stack(&x, cache, &ropes, AttnMask::Causal)?;
                    mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&h)?;
                    drop(h);
                    qwen4::between_pieces()?;
                }
            }
        }
        let embeds = self.embed(input_ids)?;
        self.decode_logits_from_embeds(&embeds, cache, offset)
    }

    /// Like [`CausalLm::decode_logits`] but from pre-computed input embeddings — the VLM splice hook.
    pub fn decode_logits_from_embeds(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        let s = input_embeds.shape()[1];
        if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_tokens() {
            if s > chunk {
                use mlx_layers::exec_policy::MlxExecPolicy;
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                let mut last_logits = None;
                for piece in crate::models::qwen35::qwen4::prefill_pieces(s) {
                    let piece_embeds =
                        crate::models::qwen35::qwen4::prefill_piece(input_embeds, &piece)?;
                    let piece_len = piece.end - piece.start;
                    let ropes = self.stack_rope(piece_len, offset + piece.start)?;
                    if piece.end < s {
                        let h =
                            self.run_decoder_stack(&piece_embeds, cache, &ropes, AttnMask::Causal)?;
                        MlxExecPolicy::new()
                            .materialize(&h)
                            .map_err(|e| Error::Msg(format!("small_pieces prefill eval: {e}")))?;
                        drop(h);
                        crate::models::qwen35::qwen4::between_pieces()?;
                    } else {
                        last_logits = Some(self.forward_to_last_logits(
                            &piece_embeds,
                            cache,
                            &ropes,
                            AttnMask::Causal,
                        )?);
                    }
                }
                return last_logits.ok_or_else(|| {
                    Error::Msg("decode_logits_from_embeds: empty prefill sequence".into())
                });
            }
        }
        let ropes = self.stack_rope(s, offset)?;
        self.forward_to_last_logits(input_embeds, cache, &ropes, AttnMask::Causal)
    }

    /// Last non-KV-shared `(sliding_attention, full_attention)` decoder layer indices whose cached
    /// `(K, V)` states form Gemma 4's `shared_kv_states` for an assistant draft, or `None` when
    /// this decoder is not a Gemma 4 model.
    pub fn gemma4_shared_kv_layers(&self) -> Option<(Option<usize>, Option<usize>)> {
        let g = self.cfg.gemma4.as_ref()?;
        let first = g.first_kv_shared_layer().unwrap_or(self.cfg.num_layers);
        let mut sliding = None;
        let mut full = None;
        for i in 0..first {
            match g.layer_type(i) {
                LayerAttentionType::Sliding => sliding = Some(i),
                LayerAttentionType::Full => full = Some(i),
            }
        }
        Some((sliding, full))
    }

    /// Forward `input_ids` and return `(last_normed_hidden: [B, 1, H], last_logits: [B, vocab])`.
    pub fn decode_hidden_and_last_logits(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<(Array, Array)> {
        let embeds = self.embed(input_ids)?;
        let s = embeds.shape()[1];
        let ropes = self.stack_rope(s, offset)?;
        self.forward_to_last_hidden_and_logits(&embeds, cache, &ropes, AttnMask::Causal)
    }

    fn gemma4_sliding_window(&self, fallback: usize) -> isize {
        self.cfg
            .gemma4
            .as_ref()
            .and_then(|g| g.sliding.sliding_window)
            .unwrap_or(fallback as i32) as isize
    }

    /// Build Gemma 4's `[1, 1, s, s]` additive mask for `sliding_attention` layers in
    /// `self.compute_dtype`: causal OR same contiguous vision span (`block_id >= 0`), intersected
    /// with the asymmetric sliding window (`q - kv < window`), matching `transformers`
    /// `create_masks_for_vision_model`.
    pub fn build_gemma4_vision_sliding_mask(&self, block_ids: &[i32]) -> Result<Array> {
        let s = block_ids.len();
        let window = self.gemma4_sliding_window(s);
        let mut data = vec![f32::NEG_INFINITY; s * s];
        for q in 0..s {
            let bq = block_ids[q];
            let row_base = q * s;
            for kv in 0..s {
                let bkv = block_ids[kv];
                let same_vision = bq >= 0 && bq == bkv;
                // Matches `transformers` `create_masks_for_vision_model`: unidirectional sliding
                // window (`q - kv < window`) OR same contiguous vision span, intersected with window.
                let in_window = (q as isize - kv as isize) < window;
                if (kv <= q || same_vision) && in_window {
                    data[row_base + kv] = 0.0;
                }
            }
        }
        let arr = Array::from_slice(&data, &[1, 1, s as i32, s as i32]);
        Ok(if arr.dtype() != self.compute_dtype {
            arr.as_dtype(self.compute_dtype)?
        } else {
            arr
        })
    }

    /// Build Gemma 4 left-padded batched prefill `(positions, full_mask, sliding_mask)` for a
    /// mixed batch of multimodal and text sequences. `full_mask` is strictly causal + left-pad;
    /// `sliding_mask` overlays per-span vision bidirectionality and `sliding_window`. Both masks
    /// keep the diagonal unmasked on left-padding rows to avoid NaN softmax.
    pub fn build_gemma4_batched_prefill_masks(
        &self,
        seq_lens: &[usize],
        block_ids_per_row: &[Option<Vec<i32>>],
    ) -> Result<(Vec<i32>, Array, Array)> {
        let b = seq_lens.len();
        if b == 0 || b != block_ids_per_row.len() {
            return Err(Error::Msg(
                "build_gemma4_batched_prefill_masks: mismatched batch sizes".into(),
            ));
        }
        let width = *seq_lens.iter().max().unwrap_or(&0);
        let window = self.gemma4_sliding_window(width);
        let mut positions = Vec::with_capacity(b * width);
        let mut full_data = vec![f32::NEG_INFINITY; b * width * width];
        let mut sliding_data = vec![f32::NEG_INFINITY; b * width * width];
        for (row, &len) in seq_lens.iter().enumerate() {
            let pad = width - len;
            let row_blocks = block_ids_per_row[row].as_deref();
            if let Some(blks) = row_blocks {
                if blks.len() != len {
                    return Err(Error::Msg(format!(
                        "build_gemma4_batched_prefill_masks: block_ids len {} != seq len {len}",
                        blks.len()
                    )));
                }
            }
            for c in 0..width {
                positions.push(if c < pad { 0 } else { (c - pad) as i32 });
            }
            let row_off = row * width * width;
            for q in 0..width {
                let bq = if q >= pad {
                    row_blocks.map_or(-1, |blks| blks[q - pad])
                } else {
                    -1
                };
                for kv in 0..width {
                    let ok_full = kv <= q && (kv >= pad || kv == q);
                    if ok_full {
                        full_data[row_off + q * width + kv] = 0.0;
                    }
                    let ok_sliding = if q < pad {
                        kv == q
                    } else if kv < pad {
                        false
                    } else {
                        let bkv = row_blocks.map_or(-1, |blks| blks[kv - pad]);
                        let same_vision = bq >= 0 && bq == bkv;
                        // Exact match to `transformers` `create_masks_for_vision_model`:
                        // `(kv <= q || same_vision) && (q - kv < window)`.
                        let in_window = (q as isize - kv as isize) < window;
                        (kv <= q || same_vision) && in_window
                    };
                    if ok_sliding {
                        sliding_data[row_off + q * width + kv] = 0.0;
                    }
                }
            }
        }
        let full_mask = Array::from_slice(&full_data, &[b as i32, 1, width as i32, width as i32])
            .as_dtype(self.compute_dtype)?;
        let sliding_mask =
            Array::from_slice(&sliding_data, &[b as i32, 1, width as i32, width as i32])
                .as_dtype(self.compute_dtype)?;
        Ok((positions, full_mask, sliding_mask))
    }

    /// Build per-layer-type `(full_mask, sliding_mask)` `[B, 1, 1, k_len]` for one batched `q_len=1`
    /// decode step after a left-padded prefill of `prefill_width` + `steps_taken` steps.
    pub fn build_gemma4_batched_decode_masks(
        &self,
        seq_lens: &[usize],
        prefill_width: usize,
        steps_taken: usize,
    ) -> Result<(Array, Array)> {
        let b = seq_lens.len();
        let k_len = prefill_width + steps_taken + 1;
        let q_pos = k_len - 1;
        let window = self.gemma4_sliding_window(k_len);
        let mut full_data = vec![f32::NEG_INFINITY; b * k_len];
        let mut sliding_data = vec![f32::NEG_INFINITY; b * k_len];
        for (row, &len) in seq_lens.iter().enumerate() {
            let pad = prefill_width - len;
            let row_off = row * k_len;
            for kv in pad..k_len {
                full_data[row_off + kv] = 0.0;
                if (q_pos as isize - kv as isize) < window {
                    sliding_data[row_off + kv] = 0.0;
                }
            }
        }
        let full_mask = Array::from_slice(&full_data, &[b as i32, 1, 1, k_len as i32])
            .as_dtype(self.compute_dtype)?;
        let sliding_mask = Array::from_slice(&sliding_data, &[b as i32, 1, 1, k_len as i32])
            .as_dtype(self.compute_dtype)?;
        Ok((full_mask, sliding_mask))
    }

    /// Multimodal Gemma 4 prefill returning `(taps: [1, kept, layers*H], last_logits: [1, vocab])`
    /// where `taps` concatenates the pre-final-norm decoder layer outputs at `layers` (0-based),
    /// keeping at most the last `keep` rows along axis 1 (SW-7413).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tapped_from_embeds_mm(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        cache: &mut dyn KvCache,
        offset: i32,
        layers: &[usize],
        keep: Option<usize>,
    ) -> Result<(Array, Array)> {
        let s = input_embeds.shape()[1];
        let (h, taps) = self.gemma4_mm_stack_hidden_tapped(
            input_embeds,
            input_ids,
            image_token_id,
            video_token_id,
            cache,
            offset,
            Some((layers, keep)),
        )?;
        let taps = taps.ok_or_else(|| {
            Error::Msg("prefill_tapped_from_embeds_mm: missing tapped rows".into())
        })?;
        let last_h = take_last(&h, s)?;
        let logits = self
            .project_logits(&last_h)?
            .reshape(&[1, self.cfg.vocab_size])?;
        Ok((taps, logits))
    }

    /// Forward `input_ids` `[batch, seq]` returning `(taps, logits)` where `taps` concatenates
    /// the pre-final-norm outputs of `layers` (0-based), keeping at most the last `keep` rows
    /// along axis 1 (SW-7413).
    pub fn forward_tapped(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
        layers: &[usize],
        keep: Option<usize>,
        all_logits: bool,
    ) -> Result<(Array, Array)> {
        self.require_causal_capable("forward_tapped")?;
        let embeds = self.embed(input_ids)?;
        self.forward_tapped_embeds(&embeds, cache, offset, layers, keep, all_logits)
    }

    /// Same tap coordinates for an embedded tile containing visual tokens.
    pub(crate) fn forward_tapped_embeds(
        &self,
        embeds: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
        layers: &[usize],
        keep: Option<usize>,
        all_logits: bool,
    ) -> Result<(Array, Array)> {
        let ropes = self.stack_rope(embeds.shape()[1], offset)?;
        let narrowing = if all_logits {
            self.verify_narrowing(cache, embeds)
        } else {
            MaskNarrowing::Causal
        };
        let (h, taps) = self.run_decoder_stack_tapped_with_policy(
            embeds,
            cache,
            &ropes,
            StackMaskPolicy::Uniform {
                mask: AttnMask::Causal,
                narrowing,
            },
            None,
            Some((layers, keep)),
        )?;
        let taps = taps.ok_or_else(|| Error::Msg("forward_tapped: missing tapped rows".into()))?;
        let logits = if all_logits {
            self.project_rows(&h, narrowing)?.1
        } else {
            self.last_logits(&h)?
        };
        Ok((taps, logits))
    }

    fn gemma4_mm_stack_hidden(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        self.gemma4_mm_stack_hidden_tapped(
            input_embeds,
            input_ids,
            image_token_id,
            video_token_id,
            cache,
            offset,
            None,
        )
        .map(|(h, _)| h)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemma4_mm_stack_hidden_tapped(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        cache: &mut dyn KvCache,
        offset: i32,
        taps: Option<(&[usize], Option<usize>)>,
    ) -> Result<(Array, Option<Array>)> {
        self.require_causal_capable("decode_logits_from_embeds_mm")?;
        let sh = input_embeds.shape();
        let (b, s) = (sh[0], sh[1]);
        if b != 1 {
            return Err(Error::Msg(format!(
                "decode_logits_from_embeds_mm expects batch 1, got {b}"
            )));
        }
        if input_ids.len() != s as usize {
            return Err(Error::Msg(format!(
                "decode_logits_from_embeds_mm: input_ids len {} != embeds seq len {s}",
                input_ids.len()
            )));
        }
        let ropes = self.stack_rope(s, offset)?;
        let uses_bidir_vision = self
            .cfg
            .gemma4
            .as_ref()
            .is_some_and(|g| g.bidirectional == Some(BidirectionalAttention::Vision));
        let blocks = uses_bidir_vision
            .then(|| gemma4_vision_block_ids(input_ids, image_token_id, video_token_id))
            .flatten();
        if let Some(block_ids) = blocks {
            if offset != 0 {
                return Err(Error::Msg(
                    "decode_logits_from_embeds_mm with vision bidirectional spans requires offset == 0"
                        .to_string(),
                ));
            }
            let sliding_mask = self.build_gemma4_vision_sliding_mask(&block_ids)?;
            return self.run_decoder_stack_tapped_with_policy(
                input_embeds,
                cache,
                &ropes,
                StackMaskPolicy::PerLayerType {
                    full: AttnMask::Causal,
                    full_narrowing: MaskNarrowing::Causal,
                    sliding: AttnMask::Additive(&sliding_mask),
                    sliding_narrowing: MaskNarrowing::Explicit,
                },
                None,
                taps,
            );
        }
        self.run_decoder_stack_tapped_with_policy(
            input_embeds,
            cache,
            &ropes,
            StackMaskPolicy::Uniform {
                mask: AttnMask::Causal,
                narrowing: MaskNarrowing::Causal,
            },
            None,
            taps,
        )
    }

    /// Multimodal Gemma 4 prefill over spliced `input_embeds` `[1, S, hidden]`: keeps
    /// `full_attention` layers strictly causal and applies per-span bidirectional vision
    /// attention on `sliding_attention` layers when `use_bidirectional_attention == "vision"`.
    pub fn decode_logits_from_embeds_mm(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        self.decode_hidden_and_last_logits_from_embeds_mm(
            input_embeds,
            input_ids,
            image_token_id,
            video_token_id,
            cache,
            offset,
        )
        .map(|(_, logits)| logits)
    }

    /// Multimodal Gemma 4 prefill returning `(last_normed_hidden: [1, 1, H], last_logits: [1, vocab])`.
    pub fn decode_hidden_and_last_logits_from_embeds_mm(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<(Array, Array)> {
        let s = input_embeds.shape()[1];
        let h = self.gemma4_mm_stack_hidden(
            input_embeds,
            input_ids,
            image_token_id,
            video_token_id,
            cache,
            offset,
        )?;
        let last_h = take_last(&h, s)?;
        let (normed, logits) = self.project_hidden_and_logits(&last_h)?;
        Ok((normed, logits.reshape(&[1, self.cfg.vocab_size])?))
    }

    /// All-position counterpart of [`CausalLm::decode_logits_from_embeds_mm`] (`[1, S, vocab]`).
    pub fn decode_logits_all_from_embeds_mm(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        let h = self.gemma4_mm_stack_hidden(
            input_embeds,
            input_ids,
            image_token_id,
            video_token_id,
            cache,
            offset,
        )?;
        self.project_logits(&h)
    }

    /// Run `input_embeds` (`[1, S, hidden]`) through the Gemma 4 / causal decoder from an empty
    /// cache and project each position's logits in small chunks so large vocabularies (e.g. Gemma
    /// 4's 262k vocab) never materialize `[1, S, vocab]` all at once.
    pub(crate) fn each_logits_from_embeds_mm(
        &self,
        input_embeds: &Array,
        input_ids: &[i32],
        image_token_id: Option<i32>,
        video_token_id: Option<i32>,
        on_row: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        let s = input_embeds.shape()[1];
        let h = {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            let mut cache = self.new_cache();
            let hidden = self.gemma4_mm_stack_hidden(
                input_embeds,
                input_ids,
                image_token_id,
                video_token_id,
                &mut cache,
                0,
            )?;
            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&hidden)?;
            hidden
        };
        self.each_projected_row(&h, s, on_row)
    }

    /// Score consecutive causal prefill tiles, projecting the final row of each
    /// on its own exactly as generation does before the first draw.
    pub(crate) fn each_logits_causal_tile(
        &self,
        tiles: Vec<Tile>,
        cache: &mut dyn KvCache,
        on_row: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
        for (h, _) in self.run_tiles(tiles, cache, None)? {
            let n = h.shape()[1];
            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&h)?;
            self.each_projected_row(&h, n - 1, on_row)?;
            let logits = self.project_logits(&take_last(&h, n)?)?;
            on_row(&crate::primitives::nn::to_f32_host(&logits)?);
        }
        Ok(())
    }

    pub(crate) const SCORE_ROWS: i32 = 16;

    fn each_projected_row(&self, h: &Array, s: i32, on_row: &mut dyn FnMut(&[f32])) -> Result<()> {
        use mlx_rs::ops::indexing::TryIndexOp;
        let chunk = Self::SCORE_ROWS;
        let vocab = self.cfg.vocab_size as usize;
        for start in (0..s).step_by(chunk as usize) {
            let end = s.min(start + chunk);
            let slice = h.try_index((.., start..end, ..))?;
            let logits = self.project_logits(&slice)?;
            let flat = crate::primitives::nn::to_f32_host(&logits)?;
            for row in flat.chunks_exact(vocab) {
                on_row(row);
            }
        }
        Ok(())
    }

    fn forward_embeds_masked_split_hidden(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        full_mask: &Array,
        sliding_mask: &Array,
    ) -> Result<Array> {
        self.require_causal_capable("forward_embeds_masked_split_hidden")?;
        let sh = input_embeds.shape();
        let (b, s) = (sh[0], sh[1]);
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "forward_embeds_masked_split_hidden: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        let ropes = self.stack_rope_at(positions, b, s)?;
        self.run_decoder_stack_with_policy(
            input_embeds,
            cache,
            &ropes,
            StackMaskPolicy::PerLayerType {
                full: AttnMask::Additive(full_mask),
                full_narrowing: MaskNarrowing::Explicit,
                sliding: AttnMask::Additive(sliding_mask),
                sliding_narrowing: MaskNarrowing::Explicit,
            },
        )
    }

    /// Batched masked prefill / decode over precomputed `input_embeds` `[batch, seq, hidden]`
    /// with per-sequence RoPE `positions` and separate `full_attention` / `sliding_attention`
    /// additive masks (both using `MaskNarrowing::Explicit` so `LlamaAttention::windowed` keeps
    /// `sliding_mask` verbatim).
    pub fn decode_logits_from_embeds_masked_split(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        full_mask: &Array,
        sliding_mask: &Array,
    ) -> Result<Array> {
        self.decode_hidden_and_last_logits_from_embeds_masked_split(
            input_embeds,
            cache,
            positions,
            full_mask,
            sliding_mask,
        )
        .map(|(_, logits)| logits)
    }

    /// Batched masked prefill / decode over precomputed `input_embeds`, returning
    /// `(last_normed_hidden: [B, 1, H], last_logits: [B, vocab])`.
    pub fn decode_hidden_and_last_logits_from_embeds_masked_split(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        full_mask: &Array,
        sliding_mask: &Array,
    ) -> Result<(Array, Array)> {
        let sh = input_embeds.shape();
        let (b, s) = (sh[0], sh[1]);
        let h = self.forward_embeds_masked_split_hidden(
            input_embeds,
            cache,
            positions,
            full_mask,
            sliding_mask,
        )?;
        let last_h = take_last(&h, s)?;
        let (normed, logits) = self.project_hidden_and_logits(&last_h)?;
        Ok((normed, logits.reshape(&[b, self.cfg.vocab_size])?))
    }

    /// All-position batched masked forward returning `(normed_hidden: [B, S, H], logits: [B, S, vocab])`.
    pub fn decode_hidden_and_logits_all_masked_split(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        full_mask: &Array,
        sliding_mask: &Array,
    ) -> Result<(Array, Array)> {
        let h = self.forward_embeds_masked_split_hidden(
            input_embeds,
            cache,
            positions,
            full_mask,
            sliding_mask,
        )?;
        self.project_hidden_and_logits(&h)
    }

    /// Embed token ids `[1, S]` → `[1, S, hidden]` in the compute dtype — the Qwen3-VL multimodal
    /// splice point (image-token rows are overwritten with the vision tower's merged patch features).
    pub fn embed_input_ids(&self, input_ids: &Array) -> Result<Array> {
        Ok(self.embed(input_ids)?.as_dtype(self.compute_dtype)?)
    }

    /// Replace the `image_token_id` rows of `embeds` `[1, S, hidden]` with the vision tower's merged
    /// patch features `[num_image_tokens, hidden]`, in sequence order (the Qwen3-VL splice).
    pub fn splice_image_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        image_features: &Array,
        image_token_id: i32,
    ) -> Result<Array> {
        crate::models::deepstack::splice_image_features(
            embeds,
            input_ids,
            image_features,
            image_token_id,
            self.cfg.hidden_size,
            self.compute_dtype,
        )
    }

    /// Replace every row whose id is any of `placeholder_tokens` (`<|image_pad|>` and/or
    /// `<|video_pad|>`) with the next vision-feature row, in sequence order — the multimodal splice for
    /// a mixed image+video prompt. Reduces to [`Self::splice_image_features`] for a single token.
    pub fn splice_vision_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        vision_features: &Array,
        placeholder_tokens: &[i32],
    ) -> Result<Array> {
        crate::models::deepstack::splice_vision_features(
            embeds,
            input_ids,
            vision_features,
            placeholder_tokens,
            self.cfg.hidden_size,
            self.compute_dtype,
        )
    }

    /// Compute the interleaved M-RoPE 3-D position rows (`get_rope_index`, B=1) for `input_ids`
    /// containing `image_grid_thw`-described `image_token_id` runs, plus the `mrope_delta`. The
    /// image-only entry point; see the private `deepstack::mrope_positions_mm` helper for
    /// image+video.
    pub fn mrope_positions(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<crate::models::deepstack::MropePositions> {
        crate::models::deepstack::mrope_positions_mm(
            input_ids,
            image_grid_thw,
            image_token_id,
            &[],
            image_token_id,
            spatial_merge_size,
        )
    }

    /// The full image **and** video interleaved-M-RoPE entry: `input_ids` with `image_token_id` runs
    /// (one per `image_grid_thw` entry) and `video_token_id` runs (one per frame; each `[t, h, w]`
    /// video grid is split into `t` per-frame `[1, h, w]` blocks by the synthetic time axis). See
    /// the private `deepstack::mrope_positions_mm` helper.
    #[allow(clippy::too_many_arguments)]
    pub fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<crate::models::deepstack::MropePositions> {
        crate::models::deepstack::mrope_positions_mm(
            input_ids,
            image_grid_thw,
            image_token_id,
            video_grid_thw,
            video_token_id,
            spatial_merge_size,
        )
    }

    /// Run the decoder over precomputed input `embeds` `[1, S, hidden]` (text embeds with image
    /// features spliced in) using **interleaved multimodal RoPE** from explicit 3-D `positions`
    /// (temporal/height/width rows, each length `S`) **and DeepStack feature fusion**: after decoder
    /// layer `i`, for `i < deepstack.len()`, the `i`-th tapped/merged ViT feature set is added to the
    /// visual-token rows (`visual_pos_mask[p]` marks an image-token position). Returns last-position
    /// logits `[1, vocab]`. This is the Qwen3-VL prefill seam (`Qwen3VLTextModel.forward` +
    /// `_deepstack_process`); with all three position rows equal and an empty `deepstack` it is
    /// bit-identical to a plain 1-D-RoPE prefill.
    pub fn decode_logits_from_embeds_mrope_deepstack(
        &self,
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array> {
        self.require_causal_capable("decode_logits_from_embeds_mrope_deepstack")?;
        // Interleaved M-RoPE is a Qwen3-VL schedule; no Gemma 4 model reaches this entry (it has no
        // `mrope_section`), so the single-table pass is the whole model.
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            self.rope_dtype,
        )?;
        let ropes = RopeTables::uniform(cos, sin);
        let h0 = embeds.as_dtype(self.compute_dtype)?;
        let s = h0.shape()[1];
        if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_tokens() {
            if s > chunk {
                use mlx_layers::exec_policy::MlxExecPolicy;
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                use mlx_rs::ops::indexing::TryIndexOp;
                let mut vis_offset = 0i32;
                let mut last_h = None;
                for piece in crate::models::qwen35::qwen4::prefill_pieces(s) {
                    let h_in = crate::models::qwen35::qwen4::prefill_piece(&h0, &piece)?;
                    let cos_p =
                        crate::models::qwen35::qwen4::prefill_piece(&ropes.primary.0, &piece)?;
                    let sin_p =
                        crate::models::qwen35::qwen4::prefill_piece(&ropes.primary.1, &piece)?;
                    let piece_ropes = RopeTables::uniform(cos_p, sin_p);
                    let mask_piece = &visual_pos_mask[piece.start as usize..piece.end as usize];
                    let vis_count = mask_piece.iter().filter(|&&m| m).count() as i32;
                    let deepstack_piece: Vec<Array> = if vis_count == 0 || deepstack.is_empty() {
                        Vec::new()
                    } else {
                        deepstack
                            .iter()
                            .map(|f| {
                                f.try_index((vis_offset..vis_offset + vis_count, ..))
                                    .map_err(Error::from)
                            })
                            .collect::<Result<Vec<_>>>()?
                    };
                    vis_offset += vis_count;
                    let h = self.run_deepstack_decoder_stack(
                        &h_in,
                        &piece_ropes,
                        cache,
                        mask_piece,
                        &deepstack_piece,
                    )?;
                    if piece.end < s {
                        MlxExecPolicy::new()
                            .materialize(&h)
                            .map_err(|e| Error::Msg(format!("small_pieces deepstack eval: {e}")))?;
                        drop(h);
                        crate::models::qwen35::qwen4::between_pieces()?;
                    } else {
                        last_h = Some(take_last(&h, piece.end - piece.start)?);
                    }
                }
                let last_h = last_h.ok_or_else(|| {
                    Error::Msg("decode_logits_from_embeds_mrope_deepstack: empty prefill".into())
                })?;
                let logits = self.project_logits(&last_h)?;
                return Ok(logits.reshape(&[logits.shape()[0], self.cfg.vocab_size])?);
            }
        }
        let h = self.run_deepstack_decoder_stack(&h0, &ropes, cache, visual_pos_mask, deepstack)?;
        let last_h = take_last(&h, s)?;
        let logits = self.project_logits(&last_h)?;
        Ok(logits.reshape(&[logits.shape()[0], self.cfg.vocab_size])?)
    }

    fn run_deepstack_decoder_stack(
        &self,
        h0: &Array,
        ropes: &RopeTables,
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array> {
        let mut shared = SharedKv::default();
        match &self.stack {
            Stack::Resident(layers) => deepstack_fused_decoder_layers(
                h0,
                visual_pos_mask,
                deepstack,
                layers.len(),
                |i, h| {
                    layers[i].forward(
                        h,
                        ropes,
                        AttnMask::Causal,
                        MaskNarrowing::Causal,
                        Some(cache),
                        i,
                        &mut shared,
                    )
                },
            ),
            Stack::Sequential(stream) => {
                let n_layers = stream.max_layers();
                let window = stream.window_size();
                let mut pass = stream.open_pass(n_layers)?;
                let mut h = h0.clone();
                for i in 0..n_layers {
                    crate::layer_gate::before_layer(i)?;
                    let flush_window = (i + 1) % window == 0 || i + 1 == n_layers;
                    h = stream.run_layer_in_pass(
                        &mut pass,
                        &self.cfg,
                        i,
                        &h,
                        ropes,
                        AttnMask::Causal,
                        MaskNarrowing::Causal,
                        Some(cache),
                        &mut shared,
                        flush_window,
                    )?;
                    if let Some(feature) = deepstack.get(i) {
                        h = add_visual_features(&h, visual_pos_mask, feature)?;
                        if flush_window {
                            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&h)?;
                        }
                    }
                }
                stream.observation().record_pass(n_layers);
                Ok(h)
            }
        }
    }

    /// Run a forward step over token ids and return logits for **every** position,
    /// `[batch, seq, vocab]` — the all-position output speculative decoding (story 7171) verifies K
    /// proposed tokens in one pass.
    pub fn decode_logits_all(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        self.decode_hidden_and_logits_all(input_ids, cache, offset)
            .map(|(_, logits)| logits)
    }

    /// All-position forward returning `(normed_hidden: [B, S, H], logits: [B, S, vocab])`.
    pub fn decode_hidden_and_logits_all(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<(Array, Array)> {
        self.require_causal_capable("decode_hidden_and_logits_all")?;
        let embeds = self.embed(input_ids)?;
        let s = embeds.shape()[1];
        let ropes = self.stack_rope(s, offset)?;
        let narrowing = self.verify_narrowing(cache, &embeds);
        let h = self.run_decoder_stack_with_policy(
            &embeds,
            cache,
            &ropes,
            StackMaskPolicy::Uniform {
                mask: AttnMask::Causal,
                narrowing,
            },
        )?;
        self.project_rows(&h, narrowing)
    }

    fn verify_narrowing(&self, cache: &dyn KvCache, embeds: &Array) -> MaskNarrowing {
        row_narrowing(self.glimmer_kernels(), cache.offset(), embeds.shape())
    }

    /// Keep the buffers that decode steps leave behind inside the request's price. A prefill piece
    /// has its own price and release.
    fn before_step(&self, rows: i32, cached: impl IntoIterator<Item = i32>) -> Result<()> {
        if PrefillPiece::active() || !self.decodes_by_row() {
            return Ok(());
        }
        let keys: Vec<_> = cached.into_iter().map(|n| (n + rows) as u64).collect();
        crate::decode::step_memory::before_step(rows as u64, &keys)
    }

    pub(crate) fn glimmer_kernels(&self) -> Option<glimmer::source::Mode> {
        self.glimmer_mode
    }

    /// Whether resident layers gain from several prompt pieces in one pass ([`Self::run_tiles`]).
    pub(crate) fn shares_prefill(&self) -> bool {
        shares_unpacking(self.glimmer_mode)
    }

    /// Whether a decode step gives a sequence the same bits alone and in a group (every MLX
    /// build of Glimmer).
    pub(crate) fn decodes_by_row(&self) -> bool {
        glimmer_decodes_by_row(self.glimmer_kernels())
    }

    /// Verify a candidate tree in one forward (feature SW-F328): `input_ids` `[1, rows]` are the
    /// anchor then the candidates in row order, `positions` each row's RoPE position (the
    /// anchor's plus its depth) and `mask` the additive ancestor-only mask over
    /// `[cache ‖ rows]` (`[1, 1, rows, offset + rows]`). Every row is appended to `cache`; the
    /// caller keeps the accepted branch with [`KvCache::compact_tail`]. Returns every row's
    /// logits `[1, rows, vocab]`. A model [`tree_unsupported`](Self::tree_unsupported) names is
    /// refused.
    pub fn decode_logits_tree(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        mask: &Array,
    ) -> Result<Array> {
        self.require_causal_capable("decode_logits_tree")?;
        if let Some(why) = self.tree_unsupported() {
            return Err(Error::Unsupported(why.into()));
        }
        let embeds = self.embed(input_ids)?;
        let s = embeds.shape()[1];
        let ropes = self.stack_rope_at(positions, 1, s)?;
        let h = self.run_decoder_stack(&embeds, cache, &ropes, AttnMask::Additive(mask))?;
        self.project_logits(&h)
    }

    /// Why this decoder cannot verify a candidate tree, or `None` when it can (feature SW-F328).
    /// Gemma 4's sliding-window layers bound their keys by packing offset, not by a row's depth
    /// on its branch, and its KV-sharing tail layers read another layer's whole cache — neither
    /// keeps ancestor-only visibility exact.
    pub fn tree_unsupported(&self) -> Option<&'static str> {
        if self
            .cfg
            .gemma4
            .as_deref()
            .is_some_and(|g| g.num_kv_shared_layers > 0)
        {
            return Some("KV-sharing layers cannot verify a tree exactly");
        }
        if (0..self.cfg.num_layers).any(|i| self.cfg.layer_sliding_window(i).is_some()) {
            return Some("sliding-window attention layers cannot verify a tree exactly");
        }
        self.cfg
            .gemma4
            .is_some()
            .then_some("per-layer attention tables cannot verify a tree exactly")
    }

    /// Batched forward over a **left-padded** `[batch, seq]` step with **per-sequence** RoPE positions
    /// and an explicit additive attention mask — the dynamic-batch scheduler decode primitive.
    ///
    /// The caller supplies one `(cos, sin)` pair, which is every uniform architecture's whole RoPE.
    /// A Gemma 4 model needs two (its layer types rotate different head dims) and is refused here —
    /// use [`CausalLm::decode_logits_masked_at`], which takes the positions and builds both.
    pub fn decode_logits_masked(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        cos: &Array,
        sin: &Array,
        mask: &Array,
    ) -> Result<Array> {
        if self.needs_per_type_rope() {
            return Err(Error::Msg(
                "decode_logits_masked takes one caller-built (cos, sin) pair, which cannot cover \
                 Gemma 4's two per-layer-type RoPE schedules; call decode_logits_masked_at with \
                 the positions instead"
                    .into(),
            ));
        }
        let embeds = self.embed(input_ids)?;
        let ropes = RopeTables::uniform(cos.clone(), sin.clone());
        self.forward_to_last_logits(&embeds, cache, &ropes, AttnMask::Additive(mask))
    }

    /// [`CausalLm::decode_logits_masked`] from the **positions** rather than pre-built RoPE tables,
    /// so it can serve a per-layer-type model: `positions` is a row-major `[batch, seq]` grid of
    /// absolute positions, and every layer type's tables are built from it.
    ///
    /// For a uniform architecture this is exactly `rope_tables` + `decode_logits_masked`.
    pub fn decode_logits_masked_at(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        mask: &Array,
    ) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "decode_logits_masked_at: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        let embeds = self.embed(input_ids)?;
        let ropes = self.stack_rope_at(positions, b, s)?;
        self.forward_to_last_logits(&embeds, cache, &ropes, AttnMask::Additive(mask))
    }

    /// Throughput-mode batched decode forward for iteration-level continuous batching (story 7281):
    /// batched embed / projections / MLP / lm_head over a `[batch, seq]` step, attention per-sequence.
    pub fn decode_logits_per_seq(
        &self,
        input_ids: &Array,
        caches: &mut [&mut PagedKvCache],
        positions: &[i32],
    ) -> Result<Array> {
        let mut caches = caches
            .iter_mut()
            .map(|cache| &mut **cache as &mut dyn KvCache)
            .collect::<Vec<_>>();
        self.decode_logits_per_seq_dyn(input_ids, &mut caches, positions)
    }

    /// [`CausalLm::decode_logits_per_seq`] over any per-sequence caches (sc-20681): a batch may mix
    /// dense paged sequences with paged compressed ones. The compressed sequences of one page pool
    /// attend through one fused paged dispatch per layer (a page table and per-sequence lengths,
    /// no padding mask); every other sequence attends on its own as before.
    ///
    /// Generation feeds one token per sequence. Only such a step repeats a lone step's bits on MLX
    /// Q8 Glimmer; several tokens of several sequences share a batched product.
    pub fn decode_logits_per_seq_dyn(
        &self,
        input_ids: &Array,
        caches: &mut [&mut dyn KvCache],
        positions: &[i32],
    ) -> Result<Array> {
        self.require_causal_capable("decode_logits_per_seq")?;
        for cache in caches.iter_mut() {
            self.check_glimmer_cache(*cache)?;
        }
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        if caches.len() != b as usize {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: {} caches for a batch of {b}",
                caches.len()
            )));
        }
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        self.before_step(s, caches.iter().map(|c| c.offset()))?;
        let ropes = self.stack_rope_at(positions, b, s)?;
        let mut h = self.embed(input_ids)?;
        let mut ahead = LayersAhead::new(self.glimmer_mode, &h);
        match &self.stack {
            Stack::Resident(layers) => {
                for (i, layer) in layers.iter().enumerate() {
                    h = layer.forward_per_seq(&h, &ropes, caches, i)?;
                    ahead.submit(&h)?;
                }
            }
            Stack::Sequential(stream) => {
                let n_layers = stream.max_layers();
                let window = stream.window_size();
                let mut pass = stream.open_pass(n_layers)?;
                for i in 0..n_layers {
                    let flush_window = (i + 1) % window == 0 || i + 1 == n_layers;
                    h = stream.run_layer_per_seq_in_pass(
                        &mut pass,
                        &self.cfg,
                        i,
                        &h,
                        &ropes,
                        caches,
                        flush_window,
                    )?;
                    ahead.submit(&h)?;
                }
                stream.observation().record_pass(n_layers);
            }
        }
        let last_h = take_last(&h, s)?; // [b, 1, hidden]
        let logits = self.project_logits(&last_h)?; // [b, 1, vocab]
        Ok(logits.reshape(&[b, self.cfg.vocab_size])?)
    }

    /// Run a forward step over token ids and return **every layer's** hidden states rather than
    /// logits — the `output_hidden_states=True` stack a *text encoder* consumes (LTX-2.5 stacks all
    /// of them into its feature extractor; only a language-model head wants logits).
    ///
    /// See [`CausalLm::hidden_states_from_embeds`] for the returned layout.
    ///
    /// Masks purely causally. A caller whose batch is **padded** must use
    /// [`CausalLm::hidden_states_with_mask`] instead — see its docs for why causal-only masking is
    /// silently wrong there.
    pub fn hidden_states(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Vec<Array>> {
        self.hidden_states_with_mask(input_ids, cache, offset, AttnMask::Causal)
    }

    /// [`CausalLm::hidden_states`] under an explicit attention `mask`.
    ///
    /// The reason this exists: a *text encoder* runs a **padded** sequence, and
    /// [`AttnMask::Causal`] alone does not mask padding. Under causal-only masking every valid
    /// token attends the pad run, so every returned hidden state — and every feature built from
    /// them — is wrong, while staying finite, non-zero and correctly shaped. Pass
    /// [`AttnMask::Additive`] carrying `valid(i, j) = j <= i && mask01[j] != 0` (LTX's
    /// `causal_padding_mask`) to mask both at once; a `sliding_attention` layer still narrows it to
    /// its own window on top (see `LlamaLayer::windowed`).
    ///
    /// The mask must be in the model's [`CausalLm::compute_dtype`] — MLX's fused kernel requires
    /// the mask type to promote to the output type, and f32 does not promote to bf16.
    pub fn hidden_states_with_mask(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
        mask: AttnMask<'_>,
    ) -> Result<Vec<Array>> {
        let embeds = self.embed(input_ids)?;
        self.hidden_states_from_embeds_with_mask(&embeds, cache, offset, mask)
    }

    /// [`CausalLm::hidden_states_with_mask`] from **explicit absolute positions** rather than the
    /// contiguous `offset..offset + seq` run — the text-encoder twin of
    /// [`CausalLm::decode_logits_masked_at`]. `positions` is a row-major `[batch, seq]` grid, so
    /// a right-padded window whose pads all sit at one position (FLUX 3's
    /// `positions.masked_fill(mask == 0, 1)`) rotates exactly as upstream's `position_ids`, and
    /// the additive `mask` keeps the pads out of every query's keys. Every layer type's RoPE
    /// tables are built from the same grid, so a per-layer-type model (Gemma 4) is served too.
    ///
    /// Returns the same `num_layers + 1` HF-ordered stack as [`CausalLm::hidden_states`], with the
    /// same evaluate-in-order guidance.
    pub fn hidden_states_with_mask_at(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        positions: &[i32],
        mask: AttnMask<'_>,
    ) -> Result<Vec<Array>> {
        if matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }) {
            self.require_causal_capable("hidden_states_with_mask_at")?;
        }
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "hidden_states_with_mask_at: {} positions for a {b}x{s} window",
                positions.len()
            )));
        }
        let norm = self.require_norm()?;
        let embeds = self.embed(input_ids)?;
        let ropes = self.stack_rope_at(positions, b, s)?;
        let mut out = Vec::with_capacity(self.loaded_layers() + 1);
        self.run_decoder_stack_collecting(&embeds, cache, &ropes, mask, Some(&mut out))?;
        if let Some(last) = out.last_mut() {
            *last = self.final_norm(last, norm)?;
        }
        Ok(out)
    }

    /// Like [`CausalLm::hidden_states`] but from pre-computed input embeddings.
    ///
    /// Returns `num_layers + 1` tensors, each `[batch, seq, hidden]`, in Hugging Face's
    /// `output_hidden_states` layout:
    ///
    /// * `[0]` — the input embeddings (post embedding-scale), i.e. the first layer's input.
    /// * `[i]` for `1 <= i < num_layers` — the output of decoder layer `i - 1`.
    /// * `[num_layers]` — the **final-normed** output of the last layer (HF ties the last entry to
    ///   `last_hidden_state`, which is post-`model.norm`), *not* the raw layer output.
    ///
    /// Getting that last entry wrong is invisible in a decode smoke test — logits go through the
    /// same norm either way — but silently shifts every feature an encoder consumer builds.
    ///
    /// # Evaluate the returned states in order
    ///
    /// MLX is lazy: these are `num_layers + 1` handles onto **one** unevaluated graph. Forcing only
    /// the last (or all of them at once) submits the entire stack — every weight page-in and every
    /// layer's matmuls — as a single Metal command buffer. On a large model that exceeds what the
    /// GPU accepts and comes back as `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`, which
    /// reads like a driver fault rather than "the batch was too big": measured on the real 48-layer
    /// LTX-2.5 text encoder (26.3 GB), where a 64-token forward fails outright that way.
    ///
    /// Walking the returned slice in order and evaluating each entry splits the work into one
    /// command buffer per layer and runs cleanly (52.8 s, 24.9 GB peak for that same forward). A
    /// consumer that streams the states — which is what a feature extractor does anyway — gets this
    /// for free; one that grabs `states.last()` does not.
    ///
    /// Masks purely causally; see [`CausalLm::hidden_states_from_embeds_with_mask`] for the padded
    /// (text-encoder) case.
    pub fn hidden_states_from_embeds(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Vec<Array>> {
        self.hidden_states_from_embeds_with_mask(input_embeds, cache, offset, AttnMask::Causal)
    }

    /// [`CausalLm::hidden_states_from_embeds`] under an explicit attention `mask` — the
    /// pre-computed-embeddings twin of [`CausalLm::hidden_states_with_mask`], whose docs carry the
    /// padded-sequence rationale and the dtype requirement.
    pub fn hidden_states_from_embeds_with_mask(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
        mask: AttnMask<'_>,
    ) -> Result<Vec<Array>> {
        if matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }) {
            self.require_causal_capable("hidden_states_from_embeds_with_mask")?;
        }
        let norm = self.require_norm()?;
        let s = input_embeds.shape()[1];
        let ropes = self.stack_rope(s, offset)?;
        let mut out = Vec::with_capacity(self.loaded_layers() + 1);
        self.run_decoder_stack_collecting(input_embeds, cache, &ropes, mask, Some(&mut out))?;
        if let Some(last) = out.last_mut() {
            *last = self.final_norm(last, norm)?;
        }
        Ok(out)
    }

    /// Bounded, cache-free encoder forward over token ids `[batch, seq]` at contiguous positions
    /// `0..seq`, returning only the hidden states selected by `policy` with early exit after
    /// `plan.deepest_block`.
    pub fn encode_taps(
        &self,
        input_ids: &Array,
        mask: AttnMask<'_>,
        policy: &TapPolicy,
    ) -> Result<TapOutput> {
        let embeds = self.embed(input_ids)?;
        self.encode_taps_from_embeds(
            &embeds,
            TapPositions::Contiguous { offset: 0 },
            mask,
            None,
            None,
            policy,
        )
    }

    /// Bounded, cache-free encoder forward over token ids `[batch, seq]` at explicit row-major
    /// `[batch, seq]` absolute `positions`, returning only the hidden states selected by `policy`.
    pub fn encode_taps_at(
        &self,
        input_ids: &Array,
        positions: &[i32],
        mask: AttnMask<'_>,
        policy: &TapPolicy,
    ) -> Result<TapOutput> {
        let sh = input_ids.shape();
        if sh.len() != 2 {
            return Err(Error::Msg(format!(
                "encode_taps_at expects 2-D [batch, seq] input_ids, got {sh:?}"
            )));
        }
        let (b, s) = (sh[0], sh[1]);
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "encode_taps_at: {} positions for a {b}x{s} window",
                positions.len()
            )));
        }
        let embeds = self.embed(input_ids)?;
        self.encode_taps_from_embeds(
            &embeds,
            TapPositions::Explicit(positions),
            mask,
            None,
            None,
            policy,
        )
    }

    /// Bounded, cache-free encoder forward from pre-computed `embeds` `[batch, seq, hidden]`,
    /// supporting 1-D/2-D/3-D M-RoPE `positions`, optional DeepStack visual fusion, cooperative
    /// cancellation between layers, early exit after `plan.deepest_block`, and bounded hidden-state
    /// retention.
    pub fn encode_taps_from_embeds(
        &self,
        embeds: &Array,
        positions: TapPositions<'_>,
        mask: AttnMask<'_>,
        deepstack: Option<DeepStackFeatures<'_>>,
        cancel: Option<&CancelFlag>,
        policy: &TapPolicy,
    ) -> Result<TapOutput> {
        if let Some(flag) = cancel {
            flag.check_or(|| Error::Canceled)?;
        }
        let plan = policy
            .resolve(self.cfg.num_layers)
            .map_err(|e| Error::Config(e.to_string()))?;
        if plan.max_layers_executed > self.loaded_layers() {
            return Err(Error::Config(format!(
                "tap policy requires {} decoder layers, but only {} were loaded",
                plan.max_layers_executed,
                self.loaded_layers()
            )));
        }
        let final_norm = if plan.needs_final_norm() {
            Some(self.require_norm()?)
        } else {
            None
        };

        let sh = embeds.shape();
        if sh.len() != 3 {
            return Err(Error::Msg(format!(
                "encode_taps_from_embeds expects 3-D [batch, seq, hidden] embeds, got {sh:?}"
            )));
        }
        let (b, s, hidden) = (sh[0], sh[1], sh[2]);
        let seq_out = plan
            .validate_seq_len(s as usize)
            .map_err(|e| Error::Config(e.to_string()))? as i32;

        validate_tap_mask(&self.cfg, plan.mask_mode, mask)?;
        let narrowing = match plan.mask_mode {
            TapMaskMode::Causal | TapMaskMode::CausalWithPadding => MaskNarrowing::Causal,
            TapMaskMode::Bidirectional | TapMaskMode::BidirectionalWithPadding => {
                MaskNarrowing::Bidirectional
            }
            TapMaskMode::Explicit => MaskNarrowing::Explicit,
        };

        let ropes = match positions {
            TapPositions::Contiguous { offset } => self.stack_rope(s, offset)?,
            TapPositions::Explicit(pos) => {
                if pos.len() != (b * s) as usize {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: {} positions for a {b}x{s} window",
                        pos.len()
                    )));
                }
                self.stack_rope_at(pos, b, s)?
            }
            TapPositions::MropeInterleaved {
                positions: pos,
                sections,
            } => {
                if b != 1 {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: 3-D M-RoPE expects batch 1, got {b}"
                    )));
                }
                if pos.iter().any(|row| row.len() != s as usize) {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: M-RoPE position rows {:?} must each have length {s}",
                        pos.map(<[i32]>::len)
                    )));
                }
                if self.needs_per_type_rope() {
                    return Err(Error::Unsupported(
                        "interleaved M-RoPE is a whole-model schedule; per-layer-type RoPE \
                         (Gemma 4) is not supported"
                            .into(),
                    ));
                }
                let sections = sections.unwrap_or_else(|| self.cfg.mrope_section_resolved());
                let (cos, sin) =
                    self.rope
                        .mrope_interleaved_cos_sin(pos, sections, self.rope_dtype)?;
                RopeTables::uniform(cos, sin)
            }
            TapPositions::MropeChunked {
                positions: pos,
                sections,
            } => {
                if b != 1 {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: 3-D M-RoPE expects batch 1, got {b}"
                    )));
                }
                if pos.iter().any(|row| row.len() != s as usize) {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: M-RoPE position rows {:?} must each have length {s}",
                        pos.map(<[i32]>::len)
                    )));
                }
                if self.needs_per_type_rope() {
                    return Err(Error::Unsupported(
                        "chunked M-RoPE is a whole-model schedule; per-layer-type RoPE \
                         (Gemma 4) is not supported"
                            .into(),
                    ));
                }
                let sections = sections.unwrap_or_else(|| self.cfg.mrope_section_resolved());
                let (cos, sin) = self.rope.mrope_cos_sin(pos, sections, self.rope_dtype)?;
                RopeTables::uniform(cos, sin)
            }
            TapPositions::Precomputed { cos, sin } => {
                if self.needs_per_type_rope() {
                    return Err(Error::Unsupported(
                        "TapPositions::Precomputed takes one (cos, sin) pair, which cannot cover \
                         Gemma 4's two per-layer-type RoPE schedules"
                            .into(),
                    ));
                }
                if cos.shape() != sin.shape() {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: precomputed cos {:?} and sin {:?} shapes differ",
                        cos.shape(),
                        sin.shape()
                    )));
                }
                RopeTables::uniform(cos.clone(), sin.clone())
            }
        };

        let mut h = embeds.as_dtype(self.compute_dtype)?;
        let composable = mlx_layers::op_mode::is_composable_mode();
        let captured_embed = if plan.include_embeddings {
            Some(h.clone())
        } else {
            None
        };
        let mut captured_blocks: HashMap<usize, Array> = HashMap::with_capacity(
            plan.retained_count
                .saturating_sub(usize::from(plan.include_embeddings)),
        );

        if let Some(deepest) = plan.deepest_block {
            let mut shared = SharedKv::default();
            match &self.stack {
                Stack::Resident(layers) => {
                    for (i, layer) in layers.iter().enumerate().take(deepest + 1) {
                        if let Some(flag) = cancel {
                            flag.check_or(|| Error::Canceled)?;
                        }
                        crate::layer_gate::before_layer(i)?;
                        h = layer.forward(&h, &ropes, mask, narrowing, None, i, &mut shared)?;
                        if let Some(ds) = deepstack {
                            if let Some(feat) = ds.features.get(i) {
                                h = add_visual_features(&h, ds.visual_pos_mask, feat)?;
                            }
                        }
                        if crate::layer_gate::has_after_layer() {
                            crate::layer_gate::after_layer(i, &h)?;
                        } else if !composable {
                            // Evaluate each layer into its own Metal command buffer so large
                            // encoders never trip command-buffer submission limits and non-tapped
                            // intermediate graphs release immediately.
                            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&h)?;
                        }
                        if plan.captures_block(i) {
                            captured_blocks.insert(i, h.clone());
                        }
                    }
                }
                Stack::Sequential(stream) => {
                    let layers_executed = deepest + 1;
                    let window = stream.window_size();
                    let mut view = stream.open_for(layers_executed)?;
                    for i in 0..=deepest {
                        if let Some(flag) = cancel {
                            flag.check_or(|| Error::Canceled)?;
                        }
                        crate::layer_gate::before_layer(i)?;
                        let flush_window = (i + 1) % window == 0 || i == deepest;
                        h = stream.run_layer_in_window(
                            &mut view,
                            &self.cfg,
                            i,
                            &h,
                            &ropes,
                            mask,
                            narrowing,
                            None,
                            &mut shared,
                            flush_window,
                        )?;
                        if let Some(ds) = deepstack {
                            if let Some(feat) = ds.features.get(i) {
                                h = add_visual_features(&h, ds.visual_pos_mask, feat)?;
                                if flush_window
                                    && !composable
                                    && !crate::layer_gate::has_after_layer()
                                {
                                    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                                    mlx_layers::exec_policy::MlxExecPolicy::new()
                                        .materialize(&h)?;
                                }
                            }
                        }
                        if crate::layer_gate::has_after_layer() {
                            crate::layer_gate::after_layer(i, &h)?;
                        }
                        if plan.captures_block(i) {
                            captured_blocks.insert(i, h.clone());
                        }
                    }
                    stream.observation().record_pass(layers_executed);
                }
            }
        }
        drop(h);

        if let Some(flag) = cancel {
            flag.check_or(|| Error::Canceled)?;
        }

        let drop_prefix = plan.drop_prefix as i32;
        let mut outputs = Vec::with_capacity(plan.taps.len());
        for slot in &plan.taps {
            let mut state = match *slot {
                TapSlot::Embedding => captured_embed
                    .as_ref()
                    .ok_or_else(|| Error::Msg("tap plan missed embedding state".into()))?
                    .clone(),
                TapSlot::Block { index, .. } => captured_blocks
                    .get(&index)
                    .ok_or_else(|| Error::Msg(format!("tap plan missed block {index}")))?
                    .clone(),
            };
            if drop_prefix > 0 {
                state = mlx_layers::slice_axis(&state, 1, drop_prefix, seq_out)?;
            }
            if matches!(
                slot,
                TapSlot::Block {
                    apply_final_norm: true,
                    ..
                }
            ) {
                let norm = final_norm.ok_or_else(|| {
                    Error::Msg("tap plan requested final norm without loaded norm weight".into())
                })?;
                state = self.final_norm(&state, norm)?;
            }
            outputs.push(state);
        }

        match plan.combine {
            TapCombine::List => Ok(TapOutput::List(outputs)),
            TapCombine::Single => {
                Ok(TapOutput::Single(outputs.into_iter().next().ok_or_else(
                    || Error::Msg("TapCombine::Single produced no output".into()),
                )?))
            }
            TapCombine::ConcatLastDim => {
                if outputs.len() == 1 {
                    Ok(TapOutput::Single(outputs.into_iter().next().unwrap()))
                } else {
                    let refs: Vec<&Array> = outputs.iter().collect();
                    Ok(TapOutput::Single(concatenate_axis(&refs, 2)?))
                }
            }
            TapCombine::Stack { axis } => {
                let refs: Vec<&Array> = outputs.iter().collect();
                Ok(TapOutput::Single(stack_axis(&refs, axis as i32)?))
            }
            TapCombine::InterleaveLastDim => {
                if outputs.len() == 1 {
                    Ok(TapOutput::Single(outputs.into_iter().next().unwrap()))
                } else {
                    let k = outputs.len() as i32;
                    let refs: Vec<&Array> = outputs.iter().collect();
                    let interleaved = stack_axis(&refs, 3)?.reshape(&[b, seq_out, hidden * k])?;
                    Ok(TapOutput::Single(interleaved))
                }
            }
        }
    }

    /// Run the decoder stack over `input_embeds` with the given RoPE tables and attention mask, and
    /// project the **last column** to logits `[batch, vocab]`.
    fn forward_to_last_logits(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        self.forward_to_last_hidden_and_logits(input_embeds, cache, ropes, mask)
            .map(|(_, logits)| logits)
    }

    fn forward_to_last_hidden_and_logits(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
    ) -> Result<(Array, Array)> {
        self.require_causal_capable("forward_to_last_hidden_and_logits")?;
        let sh = input_embeds.shape();
        let (b, s) = (sh[0], sh[1]);
        let h = self.run_decoder_stack(input_embeds, cache, ropes, mask)?;
        let last_h = take_last(&h, s)?; // [b, 1, hidden]
        let (normed, logits) = self.project_hidden_and_logits(&last_h)?;
        Ok((normed, logits.reshape(&[b, self.cfg.vocab_size])?))
    }

    /// Run every decoder layer, returning the final hidden states `[batch, seq, hidden]`.
    fn run_decoder_stack(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        self.run_decoder_stack_with_policy(
            input_embeds,
            cache,
            ropes,
            StackMaskPolicy::Uniform {
                mask,
                narrowing: MaskNarrowing::Causal,
            },
        )
    }

    fn run_decoder_stack_with_policy(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        masks: StackMaskPolicy<'_>,
    ) -> Result<Array> {
        self.run_decoder_stack_collecting_with_policy(input_embeds, cache, ropes, masks, None)
    }

    /// [`CausalLm::run_decoder_stack`] with an optional sink for **every** layer's output — one
    /// loop, so the hidden-state-stack forward cannot drift from the logits forward. Gemma 4's
    /// per-layer-type attention (sc-18760) resolves *inside* this loop — each layer picks its RoPE
    /// table, narrows the mask to its own window, and reads or stores shared K/V — so there is
    /// still exactly one stack pass to keep correct. Mirrors candle-llm's
    /// `run_decoder_stack_collecting`.
    fn run_decoder_stack_collecting(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
        collect: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        self.run_decoder_stack_collecting_with_policy(
            input_embeds,
            cache,
            ropes,
            StackMaskPolicy::Uniform {
                mask,
                narrowing: MaskNarrowing::Causal,
            },
            collect,
        )
    }

    fn run_decoder_stack_collecting_with_policy(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        masks: StackMaskPolicy<'_>,
        collect: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        self.run_decoder_stack_tapped_with_policy(input_embeds, cache, ropes, masks, collect, None)
            .map(|(h, _)| h)
    }

    fn run_decoder_stack_tapped_with_policy(
        &self,
        input_embeds: &Array,
        cache: &mut dyn KvCache,
        ropes: &RopeTables,
        masks: StackMaskPolicy<'_>,
        mut collect: Option<&mut Vec<Array>>,
        taps: Option<(&[usize], Option<usize>)>,
    ) -> Result<(Array, Option<Array>)> {
        self.check_glimmer_cache(cache)?;
        self.before_step(input_embeds.shape()[1], [cache.offset()])?;
        let mut h = input_embeds.clone();
        if let Some(sink) = collect.as_deref_mut() {
            sink.push(h.clone());
        }
        let mut tapped_slots: Vec<Option<Array>> =
            taps.map_or_else(Vec::new, |(l, _)| vec![None; l.len()]);
        let mask_for = |i: usize| -> (AttnMask<'_>, MaskNarrowing) {
            match masks {
                StackMaskPolicy::Uniform { mask, narrowing } => (mask, narrowing),
                StackMaskPolicy::PerLayerType {
                    full,
                    full_narrowing,
                    sliding,
                    sliding_narrowing,
                } => match self.cfg.gemma4.as_ref().map(|g| g.layer_type(i)) {
                    Some(LayerAttentionType::Sliding) => (sliding, sliding_narrowing),
                    Some(LayerAttentionType::Full) | None => (full, full_narrowing),
                },
            }
        };
        let mut shared = SharedKv::default();
        let mut ahead = LayersAhead::new(self.glimmer_mode, &h);
        match &self.stack {
            Stack::Resident(layers) => {
                let checkpoint_prefill = input_embeds.shape()[1] > SDPA_EVAL_GROUP_QLEN;
                for (i, layer) in layers.iter().enumerate() {
                    crate::layer_gate::before_layer(i)?;
                    crate::decode::cancel::check_prefill()?;
                    let (layer_mask, layer_narrowing) = mask_for(i);
                    h = layer.forward(
                        &h,
                        ropes,
                        layer_mask,
                        layer_narrowing,
                        Some(cache),
                        i,
                        &mut shared,
                    )?;
                    if checkpoint_prefill {
                        // The sequential stack already evaluates its carry per layer. Do the
                        // same for a long resident prefill: evaluating h also materializes this
                        // layer's K/V ancestors (residency.rs), then the previous layer's graph
                        // can be released before the next one is constructed. Decode and short
                        // prefills keep the existing lazy execution path.
                        {
                            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&h)?;
                        }
                    }
                    ahead.submit(&h)?;
                    if let Some(sink) = collect.as_deref_mut() {
                        sink.push(h.clone());
                    }
                    record_tap(taps, i, &h, &mut tapped_slots)?;
                }
            }
            Stack::Sequential(stream) => {
                // One pass view for the stack; indexed sharded dirs open only the shard(s) for
                // each layer, while single-file sources open one lazy view and drain per layer,
                // flushing the carry + allocator cache every `window_size` layers.
                let n_layers = stream.max_layers();
                let window = stream.window_size();
                let mut pass = stream.open_pass(n_layers)?;
                for i in 0..n_layers {
                    crate::layer_gate::before_layer(i)?;
                    crate::decode::cancel::check_prefill()?;
                    let (layer_mask, layer_narrowing) = mask_for(i);
                    let flush_window = (i + 1) % window == 0 || i + 1 == n_layers;
                    h = stream.run_layer_in_pass(
                        &mut pass,
                        &self.cfg,
                        i,
                        &h,
                        ropes,
                        layer_mask,
                        layer_narrowing,
                        Some(cache),
                        &mut shared,
                        flush_window,
                    )?;
                    ahead.submit(&h)?;
                    if let Some(sink) = collect.as_deref_mut() {
                        sink.push(h.clone());
                    }
                    record_tap(taps, i, &h, &mut tapped_slots)?;
                }
                stream.observation().record_pass(n_layers);
            }
        }
        let tapped = self.join_taps(taps, tapped_slots)?;
        Ok((h, tapped))
    }

    /// The tapped rows of every layer in `taps`, side by side.
    fn join_taps(&self, taps: Taps<'_>, slots: Vec<Option<Array>>) -> Result<Option<Array>> {
        let Some((layers, _)) = taps else {
            return Ok(None);
        };
        let picked = slots
            .into_iter()
            .zip(layers)
            .map(|(slot, layer)| {
                slot.ok_or_else(|| {
                    Error::Config(format!(
                        "tapped layer {layer} out of range for {}-layer CausalLm",
                        self.cfg.num_layers
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&Array> = picked.iter().collect();
        Ok(Some(concatenate_axis(&refs, -1)?))
    }

    /// The decoder stack over consecutive pieces of one causal prefill, each an embedded piece and
    /// its first position. Returns each piece's rows and its taps.
    ///
    /// Streamed layers read their weights from disk in every pass, so several pieces share one: a
    /// loaded layer runs all of them, in order, before the next layer loads. A piece still computes
    /// alone, over the K/V that the pieces before it left in that layer, so its bits are those of a
    /// pass of its own. The rows of every piece stay alive between two layers, and the caller bounds
    /// them.
    ///
    /// An INT4 layer, streamed or resident, unpacks its weights once for as many consecutive pieces
    /// as [`shared_rows`] holds. Resident layers of the other builds have nothing to share and take
    /// one piece at a time.
    fn run_tiles(
        &self,
        tiles: Vec<Tile>,
        cache: &mut dyn KvCache,
        taps: Taps<'_>,
    ) -> Result<Vec<(Array, Option<Array>)>> {
        if let [(x, left)] = tiles.as_slice() {
            let ropes = self.stack_rope(x.shape()[1], *left as i32)?;
            let masks = StackMaskPolicy::Uniform {
                mask: AttnMask::Causal,
                narrowing: MaskNarrowing::Causal,
            };
            return self
                .run_decoder_stack_tapped_with_policy(x, cache, &ropes, masks, None, taps)
                .map(|out| vec![out]);
        }
        self.check_glimmer_cache(cache)?;
        let ropes = tiles
            .iter()
            .map(|(x, left)| self.stack_rope(x.shape()[1], *left as i32))
            .collect::<Result<Vec<_>>>()?;
        let mut slots = vec![vec![None; taps.map_or(0, |(l, _)| l.len())]; tiles.len()];
        let groups = together(&tiles);
        let mut hs: Vec<_> = tiles.into_iter().map(|(x, _)| x).collect();
        let mut run = |layer: &LlamaLayer, i: usize| -> Result<()> {
            for (n, group) in groups.iter().enumerate() {
                if n > 0 {
                    mlx_rs::memory::clear_cache();
                }
                let (pieces, ropes) = (&hs[group.clone()], &ropes[group.clone()]);
                let out = layer.forward_pieces(pieces, ropes, &mut *cache, i)?;
                for (n, h) in group.clone().zip(out) {
                    record_tap(taps, i, &h, &mut slots[n])?;
                    hs[n] = h;
                }
            }
            Ok(())
        };
        match &self.stack {
            Stack::Resident(layers) if self.shares_prefill() => {
                for (i, layer) in layers.iter().enumerate() {
                    crate::layer_gate::before_layer(i)?;
                    crate::decode::cancel::check_prefill()?;
                    run(layer, i)?;
                }
            }
            Stack::Resident(_) => {
                return Err(Error::Msg(
                    "resident layers of this build take one prefill piece at a time".into(),
                ))
            }
            Stack::Sequential(stream) => {
                let n_layers = stream.max_layers();
                let window = stream.window_size();
                let mut pass = stream.open_pass(n_layers)?;
                for i in 0..n_layers {
                    crate::layer_gate::before_layer(i)?;
                    crate::decode::cancel::check_prefill()?;
                    let flush_window = (i + 1) % window == 0 || i + 1 == n_layers;
                    stream.run_tiles_in_pass(&mut pass, &self.cfg, i, flush_window, |layer| {
                        run(layer, i)
                    })?;
                }
                stream.observation().record_pass(n_layers);
            }
        }
        hs.into_iter()
            .zip(slots)
            .map(|(h, slots)| Ok((h, self.join_taps(taps, slots)?)))
            .collect()
    }

    /// [`Self::decode_logits_from_embeds`] over consecutive pieces of a prefill: the logits after
    /// the last one.
    pub(crate) fn decode_logits_from_tiles(
        &self,
        tiles: Vec<Tile>,
        cache: &mut dyn KvCache,
    ) -> Result<Array> {
        if let [(x, left)] = tiles.as_slice() {
            return self.decode_logits_from_embeds(x, cache, *left as i32);
        }
        let (h, _) = self
            .run_tiles(tiles, cache, None)?
            .pop()
            .ok_or_else(|| Error::Msg("empty prefill".into()))?;
        self.last_logits(&h)
    }

    /// [`Self::forward_tapped_embeds`] over consecutive pieces of a prefill: each one's taps and
    /// the logits after it.
    pub(crate) fn forward_tapped_tiles(
        &self,
        tiles: Vec<Tile>,
        cache: &mut dyn KvCache,
        layers: &[usize],
        keep: Option<usize>,
    ) -> Result<Vec<(Array, Array)>> {
        self.run_tiles(tiles, cache, Some((layers, keep)))?
            .into_iter()
            .map(|(h, taps)| {
                let taps = taps.ok_or_else(|| Error::Msg("missing tapped rows".into()))?;
                Ok((taps, self.last_logits(&h)?))
            })
            .collect()
    }

    /// The logits `[batch, vocab]` after the last of the rows `h`.
    fn last_logits(&self, h: &Array) -> Result<Array> {
        let (b, s) = (h.shape()[0], h.shape()[1]);
        Ok(self
            .project_logits(&take_last(h, s)?)?
            .reshape(&[b, self.cfg.vocab_size])?)
    }

    /// Run a single resident decoder layer `layer_idx` cache-free over `hidden`
    /// `[batch, seq, hidden]` with precomputed uniform RoPE `(cos, sin)` tables and attention
    /// `mask`.
    ///
    /// Preserves `hidden.dtype()` on entry (does not narrow promoted `Float32` activations back to
    /// [`Self::compute_dtype`]) and refuses per-layer-type (Gemma 4) or sequential-residency
    /// stacks.
    pub fn forward_layer_stateless(
        &self,
        layer_idx: usize,
        hidden: &Array,
        cos: &Array,
        sin: &Array,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let layers = self.resident_layers()?;
        if self.needs_per_type_rope() {
            return Err(Error::Unsupported(
                "forward_layer_stateless takes one caller-built (cos, sin) pair, which cannot \
                 cover Gemma 4's two per-layer-type RoPE schedules"
                    .into(),
            ));
        }
        if cos.shape() != sin.shape() {
            return Err(Error::Msg(format!(
                "forward_layer_stateless: cos {:?} and sin {:?} shapes differ",
                cos.shape(),
                sin.shape()
            )));
        }
        let layer = layers.get(layer_idx).ok_or_else(|| {
            Error::Config(format!(
                "forward_layer_stateless: layer index {layer_idx} out of range (loaded {})",
                layers.len()
            ))
        })?;
        let ropes = RopeTables::uniform(cos.clone(), sin.clone());
        let mut shared = SharedKv::default();
        layer.forward(
            hidden,
            &ropes,
            mask,
            MaskNarrowing::Causal,
            None,
            layer_idx,
            &mut shared,
        )
    }

    fn final_norm(&self, hidden: &Array, weight: &Array) -> Result<Array> {
        if self.cfg.architecture == Architecture::Glimmer {
            #[cfg(all(test, feature = "model-inference-proof"))]
            if let Some(y) = mlx_layers::strict_training::diagnostic_rms::normalize(
                hidden,
                Some(weight),
                self.cfg.rms_norm_eps,
                false,
            )? {
                return Ok(y);
            }
            // The output scale is learned directly. Apply it in FP32 before
            // narrowing, without the four block norms' unit offset.
            Ok(mlx_layers::norm::rms_norm_f32(
                hidden,
                weight,
                self.cfg.rms_norm_eps,
            )?)
        } else {
            rms_norm(hidden, weight, self.cfg.rms_norm_eps)
        }
    }

    /// Apply the loaded final RMSNorm (`model.norm`) to `hidden` `[batch, seq, hidden]`.
    pub fn apply_final_norm(&self, hidden: &Array) -> Result<Array> {
        let norm = self.require_norm()?;
        self.final_norm(hidden, norm)
    }

    /// Cache-free forward pass capturing layer-0 Gemma 4 MoE routing & branch intermediates
    /// alongside final logits `[batch, seq, vocab]` for parity verification.
    pub fn trace_gemma4_layer0_and_logits(
        &self,
        input_ids: &Array,
    ) -> Result<(Gemma4LayerTrace, Array)> {
        self.require_causal_capable("trace_gemma4_layer0_and_logits")?;
        let layers = self.resident_layers()?;
        if layers.is_empty() {
            return Err(Error::Config(
                "trace_gemma4_layer0_and_logits requires at least one decoder layer".into(),
            ));
        }
        let embeds = self.embed(input_ids)?;
        let s = embeds.shape()[1];
        let ropes = self.stack_rope(s, 0)?;
        let mut shared = SharedKv::default();
        let (mut h, trace) = layers[0].forward_with_gemma4_probe(
            &embeds,
            &ropes,
            AttnMask::Causal,
            MaskNarrowing::Causal,
            0,
            &mut shared,
        )?;
        for (i, layer) in layers.iter().enumerate().skip(1) {
            h = layer.forward(
                &h,
                &ropes,
                AttnMask::Causal,
                MaskNarrowing::Causal,
                None,
                i,
                &mut shared,
            )?;
        }
        let logits = self.project_logits(&h)?;
        Ok((trace, logits))
    }

    /// Keep the resident BF16 weights and run FP32 activations, as
    /// [`ComputePrecision::F32`] resolves. Only the training proof calls this,
    /// and its session streams the decoder layers through its own [`LayerPlan`].
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn widen_glimmer_activations(&mut self) {
        assert!(self.cfg.architecture == Architecture::Glimmer);
        let (weights, compute) = resolve_mlx_dtypes(ComputePrecision::F32);
        self.compute_dtype = compute;
        self.upcast_projections = compute != weights;
    }

    /// Final RMSNorm + `lm_head` (+ Gemma-2 logit soft-cap) over hidden states `[batch, n, hidden]`.
    fn project_hidden_and_logits(&self, h: &Array) -> Result<(Array, Array)> {
        self.project_rows(h, row_narrowing(self.glimmer_kernels(), 0, h.shape()))
    }

    /// [`Self::project_hidden_and_logits`] with one head product per row of a
    /// [`MaskNarrowing::CausalByRow`] block.
    fn project_rows(&self, h: &Array, narrowing: MaskNarrowing) -> Result<(Array, Array)> {
        let block = glimmer_decodes_by_row(self.glimmer_kernels()) && !self.upcast_projections;
        self.project_rows_by(h, narrowing, block)
    }

    /// `block` takes the fixed-order head product, which gives each row its own bits however many
    /// rows share it. It has no gradient.
    fn project_rows_by(
        &self,
        h: &Array,
        narrowing: MaskNarrowing,
        block: bool,
    ) -> Result<(Array, Array)> {
        let norm = self.require_norm()?;
        let lm_head = self.require_lm_head()?;
        let normed = self.final_norm(h, norm)?;
        let narrowing = if block {
            MaskNarrowing::Causal
        } else {
            narrowing
        };
        let logits = head_logits(&normed, narrowing, |x| {
            #[cfg(all(test, feature = "model-inference-proof"))]
            if let Some(y) = geometry::projection(lm_head, x)? {
                return Ok(y);
            }
            if block {
                Ok(mlx_layers::block_gemv::projection(lm_head, x)?)
            } else if self.upcast_projections {
                lm_head.forward_upcast(x)
            } else {
                lm_head.forward(x)
            }
        })?;
        let logits = if self.cfg.architecture == Architecture::Glimmer {
            multiply(
                &logits.as_dtype(Dtype::Float32)?,
                Array::from_f32(glimmer::OUTPUT_MULTIPLIER as f32),
            )?
        } else {
            logits
        };
        let logits = match self.final_softcap {
            // Soft-cap in f32 for precision (the cap denominator matters near the extremes).
            Some(c) => soft_cap(&logits.as_dtype(Dtype::Float32)?, c)?,
            None => logits,
        };
        Ok((normed, logits))
    }

    /// [`Self::project_logits`] through MLX's own product, which has a gradient.
    pub(crate) fn project_training_logits(&self, h: &Array) -> Result<Array> {
        self.project_rows_by(h, MaskNarrowing::Causal, false)
            .map(|(_, logits)| logits)
    }

    pub(crate) fn project_logits(&self, h: &Array) -> Result<Array> {
        self.project_hidden_and_logits(h).map(|(_, logits)| logits)
    }
}

/// Head products of `normed` `[batch, rows, hidden]`, one row at a time for a verified block or a
/// group's decode step.
pub(crate) fn head_logits(
    normed: &Array,
    narrowing: MaskNarrowing,
    project: impl Fn(&Array) -> Result<Array>,
) -> Result<Array> {
    if narrowing != MaskNarrowing::CausalByRow {
        return project(normed);
    }
    mlx_layers::glimmer_q8::each_row(normed, |_, row| project(row))
}

/// Resolve `(weight_dtype, compute_dtype)` from [`ComputePrecision`].
///
/// `ComputePrecision::F32` preserves compact BF16 (or packed Q4/Q8) weight storage and runs
/// activations, norms, RoPE, and SDPA in F32 with per-matmul projection upcasting
/// (`Projection::forward_upcast`).
pub(crate) fn resolve_mlx_dtypes(precision: ComputePrecision) -> (Dtype, Dtype) {
    match precision {
        ComputePrecision::Default => (COMPUTE_DTYPE, COMPUTE_DTYPE),
        ComputePrecision::F32 => (COMPUTE_DTYPE, Dtype::Float32),
        ComputePrecision::BF16 => (Dtype::Bfloat16, Dtype::Bfloat16),
        ComputePrecision::F16 => (Dtype::Float16, Dtype::Float16),
    }
}

/// Resolved checkpoint key layout for embeddings, layer stack, optional final norm, and LM head.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CheckpointLayout {
    embed_key: String,
    layers_root: String,
    final_norm_key: String,
    final_norm_optional: bool,
    head_key: String,
}

fn resolve_checkpoint_layout_from_keys(
    has_key: impl Fn(&str) -> bool,
    prefix: &str,
    cfg: &ModelConfig,
    options: &EncoderLoadOptions,
) -> CheckpointLayout {
    if cfg.architecture.is_chatglm3() {
        let root = if let Some(wp) = &options.weight_prefix {
            if has_key(&join(wp, "embedding.word_embeddings.weight"))
                || has_key(&join(wp, "encoder.layers.0.input_layernorm.weight"))
            {
                wp.clone()
            } else {
                join(wp, "transformer")
            }
        } else {
            let tf_root = join(prefix, "transformer");
            if has_key(&join(&tf_root, "embedding.word_embeddings.weight"))
                || has_key(&join(&tf_root, "encoder.layers.0.input_layernorm.weight"))
            {
                tf_root
            } else {
                prefix.to_string()
            }
        };
        let layers_root = join(&root, "encoder");
        let final_norm_key = join(&layers_root, "final_layernorm.weight");
        let head_key = {
            let candidate = join(&root, "output_layer.weight");
            if has_key(&candidate) {
                candidate
            } else if has_key("output_layer.weight") {
                "output_layer.weight".to_string()
            } else {
                candidate
            }
        };
        return CheckpointLayout {
            embed_key: join(&root, "embedding.word_embeddings.weight"),
            layers_root,
            final_norm_key,
            final_norm_optional: true,
            head_key,
        };
    }

    let (decoder_root, head_key) = if let Some(wp) = &options.weight_prefix {
        let resolve_head = |wp: &str| {
            let prefixed = join(wp, "lm_head.weight");
            if has_key(&prefixed) {
                return prefixed;
            }
            if let Some(stripped) = wp
                .strip_suffix(".model.language_model")
                .or_else(|| wp.strip_suffix(".language_model.model"))
                .or_else(|| wp.strip_suffix(".language_model"))
                .or_else(|| wp.strip_suffix(".model"))
            {
                let parent_head = join(stripped, "lm_head.weight");
                if has_key(&parent_head) {
                    return parent_head;
                }
            }
            if has_key("lm_head.weight") {
                "lm_head.weight".to_string()
            } else {
                prefixed
            }
        };
        let head = resolve_head(wp);
        if has_key(&join(wp, "embed_tokens.weight")) {
            (wp.clone(), head)
        } else if has_key(&join(wp, "model.language_model.embed_tokens.weight")) {
            (join(wp, "model.language_model"), head)
        } else if has_key(&join(wp, "language_model.model.embed_tokens.weight")) {
            (join(wp, "language_model.model"), head)
        } else {
            (join(wp, "model"), head)
        }
    } else if cfg.architecture.is_gemma3() {
        let lm_model = join(prefix, "language_model.model");
        let model_lm = join(prefix, "model.language_model");
        if has_key(&join(&lm_model, "embed_tokens.weight")) {
            let lm_head = join(prefix, "language_model.lm_head.weight");
            let head = if has_key(&lm_head) {
                lm_head
            } else {
                join(prefix, "lm_head.weight")
            };
            (lm_model, head)
        } else if has_key(&join(&model_lm, "embed_tokens.weight")) {
            (model_lm, join(prefix, "lm_head.weight"))
        } else {
            (join(prefix, "model"), join(prefix, "lm_head.weight"))
        }
    } else if cfg.architecture.is_qwen25_vl() {
        let model_lm = join(prefix, "model.language_model");
        if has_key(&join(&model_lm, "embed_tokens.weight")) {
            (model_lm, join(prefix, "lm_head.weight"))
        } else {
            (join(prefix, "model"), join(prefix, "lm_head.weight"))
        }
    } else {
        let gemma4_nested =
            cfg.architecture.is_gemma4() && has_key("model.language_model.embed_tokens.weight");
        let vlm_nested = cfg.architecture.is_qwen3_vl()
            || cfg.architecture == Architecture::Glimmer
            || gemma4_nested;
        let root = if vlm_nested {
            "model.language_model".to_string()
        } else {
            join(prefix, "model")
        };
        let head = if has_key("model.language_model.lm_head.weight") {
            "model.language_model.lm_head.weight".to_string()
        } else if vlm_nested {
            "lm_head.weight".to_string()
        } else {
            join(prefix, "lm_head.weight")
        };
        (root, head)
    };
    CheckpointLayout {
        embed_key: join(&decoder_root, "embed_tokens.weight"),
        final_norm_key: join(&decoder_root, "norm.weight"),
        final_norm_optional: false,
        layers_root: decoder_root,
        head_key,
    }
}

fn resolve_checkpoint_layout(
    w: &Weights,
    prefix: &str,
    cfg: &ModelConfig,
    options: &EncoderLoadOptions,
) -> CheckpointLayout {
    resolve_checkpoint_layout_from_keys(|k| w.contains(k), prefix, cfg, options)
}

fn resolve_mlx_quant_spec(
    key: &str,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    expected_in_dim: Option<i32>,
    hint: Option<QuantSpec>,
) -> Result<QuantSpec> {
    infer_mlx_affine_geometry(
        weight.shape(),
        scales.shape(),
        biases.shape(),
        expected_in_dim,
        hint,
    )
    .ok_or_else(|| {
        Error::Config(format!(
            "cannot infer MLX affine quantization geometry for `{key}`: \
             weight={:?}, scales={:?}, biases={:?}, expected_in_dim={expected_in_dim:?}, hint={hint:?}",
            weight.shape(),
            scales.shape(),
            biases.shape()
        ))
    })
}

fn is_bidirectional_all_config(cfg: &ModelConfig) -> bool {
    cfg.gemma4
        .as_ref()
        .is_some_and(|g| g.bidirectional == Some(BidirectionalAttention::All))
}

fn check_causal_entrypoint_for_config(cfg: &ModelConfig, entrypoint: &str) -> Result<()> {
    if is_bidirectional_all_config(cfg) {
        return Err(Error::Unsupported(format!(
            "{entrypoint}: Gemma 4 `use_bidirectional_attention: \"all\"` is a bidirectional \
             encoder configuration and cannot run through a causal decode/mask entrypoint; use \
             `encode_taps*` with `TapMaskMode::Bidirectional`, `BidirectionalWithPadding`, or \
             `Explicit` with a non-causal mask"
        )));
    }
    Ok(())
}

fn validate_tap_mask(cfg: &ModelConfig, mode: TapMaskMode, mask: AttnMask<'_>) -> Result<()> {
    if is_bidirectional_all_config(cfg)
        && (mode.is_causal() || matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }))
    {
        return Err(Error::Unsupported(format!(
            "encode_taps: Gemma 4 `use_bidirectional_attention: \"all\"` refuses causal mask mode \
             `TapMaskMode::{mode:?}` / mask `{mask:?}`; use `TapMaskMode::Bidirectional`, \
             `BidirectionalWithPadding`, or `Explicit` with a non-causal mask"
        )));
    }
    let ok = match mode {
        TapMaskMode::Causal => matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }),
        TapMaskMode::CausalWithPadding | TapMaskMode::BidirectionalWithPadding => {
            matches!(mask, AttnMask::Additive(_))
        }
        TapMaskMode::Bidirectional => matches!(mask, AttnMask::None),
        TapMaskMode::Explicit => true,
    };
    if ok {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "TapMaskMode::{mode:?} is incompatible with attention mask {mask:?}"
        )))
    }
}

impl crate::decode::Decode for CausalLm {
    fn make_cache(&self) -> Box<dyn KvCache> {
        // Every decoder now crosses the experimental cache factory before its first mutation.
        // The explicit override remains off by default, so this returns the identical established
        // contiguous cache while preserving a single, testable future selection seam.
        if self.cfg.architecture == Architecture::Glimmer {
            return Box::new(self.new_cache());
        }
        select_decoder_cache(PackedCacheRequest::disabled(self.loaded_layers())).into_cache()
    }

    fn step(&self, input_ids: &Array, cache: &mut dyn KvCache, offset: i32) -> Result<Array> {
        self.decode_logits(input_ids, cache, offset)
    }
}

impl CausalLm {
    /// Explicit opt-in construction for the retained packed reader.  Normal `Decode::make_cache`
    /// remains unchanged; callers must provide a reader that was compiled for this model's
    /// identity and pass the real batch/query geometry discovered at the model boundary.
    pub fn make_cache_with_packed_reader(
        &self,
        handle: CompiledKernelHandle,
        batch: usize,
        query_length: usize,
        has_mask: bool,
    ) -> Box<dyn KvCache> {
        self.select_cache_with_packed_reader(handle, batch, query_length, has_mask)
            .into_cache()
    }

    /// Preflight-preserving variant for sealed harnesses. The caller can record the exact route or
    /// fallback reason before taking ownership of the decoder cache.
    pub fn select_cache_with_packed_reader(
        &self,
        handle: CompiledKernelHandle,
        batch: usize,
        query_length: usize,
        has_mask: bool,
    ) -> DecoderCacheSelection {
        select_decoder_cache_with_reader(
            PackedCacheRequest {
                enabled: true,
                backend: "mlx-metal".into(),
                identity: handle.cache_identity().to_owned(),
                layers: self.loaded_layers(),
                batch,
                kv_heads: self.cfg.num_kv_heads as usize,
                head_dimension: self.cfg.head_dim as usize,
                group_size: PACKED_METAL_QUANT_GROUP_SIZE,
                bits: handle.code_bits(),
                query_length,
                has_mask,
            },
            handle,
        )
    }

    /// Immutable compressed-domain evidence at the public model/cache boundary. A sealed model
    /// receipt can call this without downcasting to the experimental storage implementation.
    pub fn packed_cache_evidence(&self, cache: &dyn KvCache) -> Option<PackedCacheEvidence> {
        cache.packed_evidence()
    }
}

impl crate::models::VlmDecode for CausalLm {
    fn embed_input_ids(&self, input_ids: &Array) -> Result<Array> {
        CausalLm::embed_input_ids(self, input_ids)
    }

    fn splice_vision_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        vision_features: &Array,
        placeholder_tokens: &[i32],
    ) -> Result<Array> {
        CausalLm::splice_vision_features(
            self,
            embeds,
            input_ids,
            vision_features,
            placeholder_tokens,
        )
    }

    fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<crate::models::deepstack::MropePositions> {
        CausalLm::mrope_positions_mm(
            self,
            input_ids,
            image_grid_thw,
            image_token_id,
            video_grid_thw,
            video_token_id,
            spatial_merge_size,
        )
    }

    fn prefill_with_deepstack(
        &self,
        _input_ids: &[i32],
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array> {
        // The generic decoder's cache is already the trait-object form — no downcast needed.
        self.decode_logits_from_embeds_mrope_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
        )
    }
}

/// Assign a distinct non-negative block id (`0, 1, 2, ...`) to each contiguous span of vision
/// soft-token placeholders (`image_token_id` or `video_token_id`), and `-1` to every other token
/// (text, BOI, EOI, padding). Returns `None` when the prompt contains no vision tokens.
pub fn gemma4_vision_block_ids(
    input_ids: &[i32],
    image_token_id: Option<i32>,
    video_token_id: Option<i32>,
) -> Option<Vec<i32>> {
    let mut block_ids = Vec::with_capacity(input_ids.len());
    let mut current_block = -1i32;
    let mut prev_is_vis = false;
    for &id in input_ids {
        let is_vis = image_token_id == Some(id) || video_token_id == Some(id);
        if is_vis {
            if !prev_is_vis {
                current_block += 1;
            }
            block_ids.push(current_block);
        } else {
            block_ids.push(-1);
        }
        prev_is_vis = is_vis;
    }
    (current_block >= 0).then_some(block_ids)
}

#[derive(Clone, Copy)]
enum StackMaskPolicy<'a> {
    Uniform {
        mask: AttnMask<'a>,
        narrowing: MaskNarrowing,
    },
    PerLayerType {
        full: AttnMask<'a>,
        full_narrowing: MaskNarrowing,
        sliding: AttnMask<'a>,
        sliding_narrowing: MaskNarrowing,
    },
}

/// Slice the last position off the seq axis, keeping the axis (`[b, 1, hidden]`).
fn take_last(h: &Array, s: i32) -> Result<Array> {
    let last_idx = Array::from_slice(&[s - 1], &[1]);
    Ok(h.take_axis(&last_idx, 1)?)
}

/// One transformer block. Pre-norm by default (Llama / Qwen / Phi); Gemma-2 / GLM-4 / Gemma 4 add
/// the post-attention and post-feedforward norms (`pre_ff_ln` / `post_ff_ln` are `Some`) for the
/// 4-norm "sandwich" residual.
#[derive(Debug)]
pub(crate) struct LlamaLayer {
    /// Pre-attention norm.
    input_ln: Array,
    /// Llama: the MLP pre-norm. Sandwich: the post-attention norm.
    post_ln: Array,
    /// Sandwich only: the MLP pre-norm.
    pre_ff_ln: Option<Array>,
    /// Sandwich only: the post-feedforward norm applied to the MLP output before the residual add.
    post_ff_ln: Option<Array>,
    attn: Attention,
    ffn: Ffn,
    eps: f32,
    post_eps: f32,
    /// Gemma 4's `layer_scalar` `[1]` buffer, multiplying the block output **after** both residual
    /// adds. `None` ⇒ no scaling (every architecture before Gemma 4).
    layer_scalar: Option<Array>,
    /// Which of the stack's [`RopeTables`] this layer rotates with.
    rope_slot: RopeSlot,
}

impl LlamaLayer {
    /// Quantize every dense attention and FFN projection of this layer in place to `spec`
    /// (idempotent on already-quantized or native projections).
    fn quantize_projections(&mut self, spec: QuantSpec) -> Result<()> {
        let q_proj = |p: &mut Projection| -> Result<()> {
            if let Projection::Dense { weight, bias } = p {
                *p = Projection::load_with_bias(weight.clone(), bias.take(), Some(spec))?;
            }
            Ok(())
        };
        match &mut self.attn {
            Attention::Gqa(a) => {
                match &mut a.qkv {
                    QkvWeights::Separate { q, kv } => {
                        q_proj(q)?;
                        if let Some(kv_slot) = kv {
                            q_proj(kv_slot.key_mut())?;
                            if let Some(v_slot) = kv_slot.value_mut() {
                                q_proj(v_slot)?;
                            }
                        }
                    }
                    QkvWeights::Fused(qkv) => q_proj(qkv)?,
                }
                if let Some(gate) = &mut a.glimmer_gate {
                    q_proj(gate)?;
                }
                q_proj(&mut a.o)?;
            }
            Attention::Mla(a) => {
                for p in [&mut a.q_proj, &mut a.q_a_proj, &mut a.q_b_proj]
                    .into_iter()
                    .flatten()
                {
                    q_proj(p)?;
                }
                q_proj(&mut a.kv_a_proj)?;
                q_proj(&mut a.kv_b_proj)?;
                q_proj(&mut a.o_proj)?;
            }
        }
        match &mut self.ffn {
            Ffn::Dense(m) => {
                match &mut m.gate_up {
                    GateUp::Separate { gate, up } => {
                        q_proj(gate)?;
                        q_proj(up)?;
                    }
                    GateUp::Fused(gu) => q_proj(gu)?,
                }
                q_proj(&mut m.down)?;
            }
            Ffn::Moe(_) | Ffn::Gemma4Moe(_) => {
                return Err(Error::Unsupported(
                    "quantize_in_place is not supported for MoE layers".into(),
                ));
            }
        }
        Ok(())
    }

    fn has_quantized_projections(&self) -> bool {
        let proj_quant = |p: &Projection| {
            matches!(
                p,
                Projection::Quantized(_) | Projection::Native(_) | Projection::Prism(_)
            )
        };
        let mut any = false;
        self.for_each_projection(&mut |p| {
            if proj_quant(p) {
                any = true;
            }
        });
        any || match &self.ffn {
            Ffn::Dense(_) => false,
            Ffn::Moe(m) => m.is_quantized(),
            Ffn::Gemma4Moe(g4) => g4.moe.is_quantized(),
        }
    }

    /// Every projection of the layer (attention and FFN; a sparse-MoE block's shared expert).
    fn for_each_projection(&self, f: &mut dyn FnMut(&Projection)) {
        match &self.attn {
            Attention::Gqa(a) => {
                match &a.qkv {
                    QkvWeights::Separate { q, kv } => {
                        f(q);
                        if let Some(kv) = kv {
                            f(kv.key());
                            if let Some(v) = kv.value() {
                                f(v);
                            }
                        }
                    }
                    QkvWeights::Fused(qkv) => f(qkv),
                }
                if let Some(gate) = &a.glimmer_gate {
                    f(gate);
                }
                f(&a.o);
            }
            Attention::Mla(a) => {
                for p in [&a.q_proj, &a.q_a_proj, &a.q_b_proj].into_iter().flatten() {
                    f(p);
                }
                for p in [&a.kv_a_proj, &a.kv_b_proj, &a.o_proj] {
                    f(p);
                }
            }
        }
        match &self.ffn {
            Ffn::Dense(m) => m.for_each_projection(f),
            Ffn::Moe(m) => m.for_each_shared_projection(f),
            Ffn::Gemma4Moe(m) => m.for_each_projection(f),
        }
    }

    /// Every array the layer holds, for load-time materialization (sc-24446).
    pub(crate) fn arrays(&self) -> Vec<Array> {
        let mut out = vec![self.input_ln.clone(), self.post_ln.clone()];
        out.extend(self.pre_ff_ln.iter().cloned());
        out.extend(self.post_ff_ln.iter().cloned());
        out.extend(self.layer_scalar.iter().cloned());
        match &self.attn {
            Attention::Gqa(a) => {
                match &a.qkv {
                    QkvWeights::Separate { q, kv } => {
                        q.push_arrays(&mut out);
                        if let Some(kv) = kv {
                            kv.push_arrays(&mut out);
                        }
                    }
                    QkvWeights::Fused(qkv) => qkv.push_arrays(&mut out),
                }
                if let Some(gate) = &a.glimmer_gate {
                    gate.push_arrays(&mut out);
                }
                a.o.push_arrays(&mut out);
                out.extend(a.q_norm.iter().cloned());
                out.extend(a.k_norm.iter().cloned());
            }
            Attention::Mla(a) => {
                for p in [&a.q_proj, &a.q_a_proj, &a.q_b_proj].into_iter().flatten() {
                    p.push_arrays(&mut out);
                }
                out.extend(a.q_a_layernorm.iter().cloned());
                for p in [&a.kv_a_proj, &a.kv_b_proj, &a.o_proj] {
                    p.push_arrays(&mut out);
                }
                out.push(a.kv_a_layernorm.clone());
            }
        }
        match &self.ffn {
            Ffn::Dense(m) => m.push_arrays(&mut out),
            Ffn::Moe(m) => m.push_arrays(&mut out),
            Ffn::Gemma4Moe(m) => m.push_arrays(&mut out),
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        x: &Array,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        layer_idx: usize,
        shared: &mut SharedKv,
    ) -> Result<Array> {
        let (out, _) =
            self.forward_inner(x, ropes, mask, narrowing, cache, layer_idx, shared, false)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_gemma4_probe(
        &self,
        x: &Array,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        layer_idx: usize,
        shared: &mut SharedKv,
    ) -> Result<(Array, Gemma4LayerTrace)> {
        if !matches!(self.ffn, Ffn::Gemma4Moe(_)) {
            return Err(Error::Config(
                "trace_gemma4_layer0_and_logits requires a Gemma 4 MoE layer (`enable_moe_block: true`)"
                    .into(),
            ));
        }
        let (out, trace) =
            self.forward_inner(x, ropes, mask, narrowing, None, layer_idx, shared, true)?;
        Ok((out, trace.expect("gemma4 probe captured")))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        x: &Array,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        layer_idx: usize,
        shared: &mut SharedKv,
        capture_gemma4: bool,
    ) -> Result<(Array, Option<Gemma4LayerTrace>)> {
        let (cos, sin) = ropes.get(self.rope_slot);
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::enter(layer_idx, x);
        let normed = self.block_norm(x, &self.input_ln, self.eps)?;
        let attn = self
            .attn
            .forward(&normed, cos, sin, mask, narrowing, cache, layer_idx, shared)?;
        let by_row = narrowing == MaskNarrowing::CausalByRow;
        self.combine_ffn_inner(x, &attn, by_row, capture_gemma4)
    }

    /// [`Self::forward`] for consecutive pieces of one prompt, each with the rows' positions in
    /// `ropes`. Every piece leaves with the bits, and the K/V, of a pass of its own. The matrices of
    /// an INT4 layer take the pieces together; other layers take them one by one.
    fn forward_pieces(
        &self,
        xs: &[Array],
        ropes: &[RopeTables],
        cache: &mut dyn KvCache,
        layer_idx: usize,
    ) -> Result<Vec<Array>> {
        let parts = match (&self.attn, &self.ffn, &self.pre_ff_ln, &self.post_ff_ln) {
            (Attention::Gqa(attn), Ffn::Dense(mlp), Some(pre_ff), Some(post_ff))
                if xs.len() > 1
                    && attn.glimmer_gate.is_some()
                    && self.layer_scalar.is_none()
                    && shares_unpacking(attn.product_mode()) =>
            {
                Some((attn, mlp, pre_ff, post_ff))
            }
            _ => None,
        };
        // Its trace follows one piece through a layer.
        #[cfg(all(test, feature = "model-inference-proof"))]
        let parts = parts.filter(|_| !glimmer_components::tracing());
        let Some((attn, mlp, pre_ff, post_ff)) = parts else {
            let mut out = Vec::with_capacity(xs.len());
            for (n, (x, ropes)) in xs.iter().zip(ropes).enumerate() {
                // A piece returns its scratch before the next one runs, as between two passes.
                if n > 0 {
                    mlx_rs::memory::clear_cache();
                }
                crate::decode::cancel::check_prefill()?;
                let y = self.forward(
                    x,
                    ropes,
                    AttnMask::Causal,
                    MaskNarrowing::Causal,
                    Some(&mut *cache),
                    layer_idx,
                    &mut SharedKv::default(),
                )?;
                materialize_piece(&y)?;
                out.push(y);
            }
            return Ok(out);
        };
        let norm = |xs: &[Array], weight, eps| -> Result<Vec<Array>> {
            xs.iter().map(|x| self.block_norm(x, weight, eps)).collect()
        };
        let sum = |xs: &[Array], ys: Vec<Array>| -> Result<Vec<Array>> {
            xs.iter().zip(&ys).map(|(x, y)| Ok(add(x, y)?)).collect()
        };
        let ropes: Vec<_> = ropes.iter().map(|r| r.get(self.rope_slot)).collect();
        let normed = norm(xs, &self.input_ln, self.eps)?;
        let ys = attn.forward_pieces(&normed, &ropes, cache, layer_idx)?;
        let hs = sum(xs, norm(&ys, &self.post_ln, self.post_eps)?)?;
        let ys = mlp.forward_pieces(&norm(&hs, pre_ff, self.eps)?)?;
        let out = sum(&hs, norm(&ys, post_ff, self.post_eps)?)?;
        for y in &out {
            materialize_piece(y)?;
        }
        Ok(out)
    }

    pub(crate) fn forward_per_seq(
        &self,
        x: &Array,
        ropes: &RopeTables,
        caches: &mut [&mut dyn KvCache],
        layer_idx: usize,
    ) -> Result<Array> {
        let (cos, sin) = ropes.get(self.rope_slot);
        let normed = self.block_norm(x, &self.input_ln, self.eps)?;
        let attn = self
            .attn
            .forward_per_seq(&normed, cos, sin, caches, layer_idx)?;
        let (out, _) = self.combine_ffn_inner(x, &attn, false, false)?;
        Ok(out)
    }

    /// Glimmer stores the four (1 + weight) scales in FP32. Round only
    /// after the multiply so the residual stream remains BF16.
    fn block_norm(&self, x: &Array, weight: &Array, eps: f32) -> Result<Array> {
        let attention = match &self.attn {
            Attention::Gqa(a) if a.glimmer_gate.is_some() => a,
            _ => return rms_norm(x, weight, eps),
        };
        let y = glimmer_text_rms(
            x,
            Some(weight),
            eps,
            attention.glimmer_mode,
            attention.glimmer_training,
        )?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::norm(x, weight, eps, &y);
        #[cfg(all(test, feature = "model-inference-proof"))]
        let y = observe_rms(RmsSite::Block, x, Some(weight), eps, y)?;
        Ok(y)
    }

    /// The residual + MLP half shared by both forwards: the Llama pre-norm, or the 4-norm sandwich
    /// when `pre_ff_ln`/`post_ff_ln` are set. `x` is the block input, `attn` the attention output.
    ///
    /// Gemma 4's `layer_scalar` multiplies the result of *whichever* shape ran, after the final
    /// residual add — it scales the block's whole contribution, residual stream included.
    fn combine_ffn_inner(
        &self,
        x: &Array,
        attn: &Array,
        by_row: bool,
        capture_gemma4: bool,
    ) -> Result<(Array, Option<Gemma4LayerTrace>)> {
        let mut trace: Option<Gemma4LayerTrace> = None;
        let out = match (&self.pre_ff_ln, &self.post_ff_ln, &self.ffn) {
            (Some(pre_ff), Some(post_ff), Ffn::Gemma4Moe(g4)) => {
                let attn = rms_norm(attn, &self.post_ln, self.post_eps)?;
                let r = add(x, &attn)?;
                let h1 = rms_norm(
                    &g4.dense.forward(&rms_norm(&r, pre_ff, self.eps)?, false)?,
                    &g4.post_ff_ln_1,
                    self.eps,
                )?;
                let sh = r.shape();
                let r_flat = r.reshape(&[sh[0] * sh[1], sh[2]])?;
                let x_e = rms_norm(&r_flat, &g4.pre_ff_ln_2, self.eps)?.reshape(sh)?;
                let (moe_raw, router_trace) = if capture_gemma4 {
                    let (raw, rt) = g4.moe.forward_with_trace(&r, &x_e, self.eps)?;
                    (raw, Some(rt))
                } else {
                    (g4.moe.forward(&r, &x_e, self.eps)?, None)
                };
                let h2 = rms_norm(&moe_raw, &g4.post_ff_ln_2, self.eps)?;
                let ffn = rms_norm(&add(&h1, &h2)?, post_ff, self.eps)?;
                let out = add(&r, &ffn)?;
                if let Some(router) = router_trace {
                    trace = Some(Gemma4LayerTrace {
                        layer_input: x.clone(),
                        residual_before_ffn: r,
                        router,
                        mlp_branch_out: h1,
                        moe_branch_out: h2,
                        layer_output: out.clone(),
                    });
                }
                out
            }
            // Sandwich (Gemma-2 / GLM-4 / Gemma 4 dense): post-norm the attention and MLP outputs
            // before each add.
            (Some(pre_ff), Some(post_ff), _) => {
                let attn = self.block_norm(attn, &self.post_ln, self.post_eps)?;
                let h = add(x, &attn)?;
                #[cfg(all(test, feature = "model-inference-proof"))]
                glimmer_q8_equations::residual(&h, false)?;
                let ffn = self
                    .ffn
                    .forward(&self.block_norm(&h, pre_ff, self.eps)?, by_row)?;
                let ffn = self.block_norm(&ffn, post_ff, self.post_eps)?;
                add(&h, &ffn)?
            }
            // Llama pre-norm: `post_ln` is the MLP pre-norm.
            _ => {
                let h = add(x, attn)?;
                let ffn = self
                    .ffn
                    .forward(&rms_norm(&h, &self.post_ln, self.eps)?, by_row)?;
                add(&h, &ffn)?
            }
        };
        let out = match &self.layer_scalar {
            Some(s) => multiply(&out, &s.as_dtype(out.dtype())?)?,
            None => out,
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::exit(&out);
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_q8_equations::residual(&out, true)?;
        if let Some(ref mut t) = trace {
            t.layer_output = out.clone();
        }
        Ok((out, trace))
    }
}

/// Single cache-free decoder layer loaded from any [`mlx_layers::MlxWeightSource`], for callers
/// that drive their own windowed layer streaming (e.g. iOS quantum-priced streaming in
/// `mlx-gen-iris`) without duplicating transformer block math.
#[derive(Debug)]
pub struct DecoderLayer(LlamaLayer);

impl DecoderLayer {
    /// Load decoder layer `layer_idx` at `decoder_root` (e.g. `"model.language_model"`) from `w`.
    pub fn load_from_source(
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        decoder_root: &str,
        cfg: &ModelConfig,
        layer_idx: usize,
    ) -> Result<Self> {
        let plan = LayerPlan::new(
            cfg,
            decoder_root.to_owned(),
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            false,
        );
        Ok(Self(plan.load(w, cfg, None, layer_idx)?))
    }

    /// Run a cache-free causal forward pass with precomputed uniform RoPE `(cos, sin)` tables.
    pub fn forward_causal_stateless(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        layer_idx: usize,
    ) -> Result<Array> {
        let ropes = RopeTables::uniform(cos.clone(), sin.clone());
        let mut shared = SharedKv::default();
        self.0.forward(
            x,
            &ropes,
            AttnMask::Causal,
            MaskNarrowing::Causal,
            None,
            layer_idx,
            &mut shared,
        )
    }

    /// Every array owned by this layer (for load-time materialization and memory inspection).
    pub fn arrays(&self) -> Vec<Array> {
        self.0.arrays()
    }
}

/// A layer's self-attention: grouped-query attention (Llama family) or Multi-head Latent Attention
/// (DeepSeek-V2).
#[derive(Debug)]
enum Attention {
    Gqa(LlamaAttention),
    Mla(MlaAttention),
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        layer_idx: usize,
        shared: &mut SharedKv,
    ) -> Result<Array> {
        match self {
            Attention::Gqa(a) => a.forward(x, cos, sin, mask, narrowing, cache, layer_idx, shared),
            Attention::Mla(a) => a.forward(x, cos, sin, mask, cache, layer_idx),
        }
    }

    pub(crate) fn forward_per_seq(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        caches: &mut [&mut dyn KvCache],
        layer_idx: usize,
    ) -> Result<Array> {
        match self {
            Attention::Gqa(a) => a.forward_per_seq(x, cos, sin, caches, layer_idx),
            Attention::Mla(_) => Err(Error::Msg(
                "continuous-batching Throughput mode is not supported for MLA (DeepSeek-V2); use the \
                 Exact mode"
                    .into(),
            )),
        }
    }
}

/// Q/K/V projection storage: separate projections (with optional Gemma 4 shared KV) or a single
/// fused `[qd + 2*kvd, hidden]` linear (ChatGLM3 `self_attention.query_key_value`, or quantized
/// fused `qkv_proj`).
#[derive(Debug)]
enum QkvWeights {
    Separate {
        q: Projection,
        /// The key **and** value projections, which Gemma 4's `attention_k_eq_v` layers share.
        /// `None` ⇒ a Gemma 4 KV-sharing tail layer, which projects neither and reads [`SharedKv`].
        kv: Option<KvProjection>,
    },
    Fused(Projection),
}

/// Grouped-query attention with RoPE, optional per-head q/k RMSNorm (Qwen3 / Gemma 3 / Gemma 4),
/// optional q/k/v bias (Qwen2 / Qwen2.5-VL / GLM-4 / ChatGLM3), interleaved RoPE (GLM-4 /
/// ChatGLM3), Gemma-2 score soft-cap, and Gemma 3 / Gemma 4's per-layer-type shape (its own
/// `head_dim` / KV-head count, sliding window, shared K/V projection, and scale-free value norm).
#[derive(Debug)]
struct LlamaAttention {
    qkv: QkvWeights,
    /// Muse gates the attended channels with the normalized block input.
    glimmer_gate: Option<Box<Projection>>,
    // The decoder's, also for a layer that is loaded later.
    glimmer_mode: Option<glimmer::source::Mode>,
    glimmer_training: bool,
    o: Projection,
    q_norm: Option<Array>,
    /// `None` for an architecture without q/k norm, and for a KV-sharing tail layer (which
    /// normalizes nothing because it projects nothing).
    k_norm: Option<Array>,
    /// Gemma 4's `v_norm`: a per-head RMSNorm with **no learned weight** applied to the value
    /// heads. `false` for every earlier architecture, which leaves V un-normed.
    v_norm: bool,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
    /// Gemma-2 attention-score soft-cap; `None` ⇒ no cap.
    softcap: Option<f32>,
    /// Whether RoPE uses the interleaved (GPT-J) pairing (GLM-4 / ChatGLM3).
    rope_interleaved: bool,
    /// Gemma 3 / Gemma 4 `sliding_attention` layers: attend only the `w` most recent keys
    /// (inclusive of the query's own position, or symmetric `|q - j| < w` when
    /// `bidirectional_sliding`). `None` ⇒ the full prefix.
    sliding_window: Option<i32>,
    /// Gemma 4 `use_bidirectional_attention: "all"` — sliding windows are symmetric
    /// (`|q - j| < window`) rather than causal.
    bidirectional_sliding: bool,
    /// This layer's Gemma 3 / Gemma 4 layer type — the [`SharedKv`] slot it stores into or reads
    /// from.
    kind: LayerAttentionType,
    /// Whether this layer's post-cache K/V is the one the KV-sharing tail reuses
    /// (`store_full_length_kv`). Always `false` without KV sharing.
    stores_kv: bool,
    /// When `true`, upcast compact weights/scales transiently to `x.dtype()` per matmul.
    upcast: bool,
}

fn strict_glimmer_q8(mode: Option<glimmer::source::Mode>) -> bool {
    let strict = mode == Some(glimmer::source::Mode::MlxQ8);
    // The historical diagnostics compare against earlier source-bound kernels.
    // Ordinary serving and qualification always use production arithmetic.
    #[cfg(all(test, feature = "model-inference-proof"))]
    let strict = strict && !glimmer_q8_diagnostic::active() && !q8_parity::historical();
    strict
}

/// Whether the build's one-row passes take the fixed-order products of [`mlx_layers::block_gemv`]
/// by their shape alone. MLX Q8 takes them for every pass that is not a [`PrefillPiece`].
fn fixed_order(mode: Option<glimmer::source::Mode>) -> bool {
    use glimmer::source::Mode;
    matches!(mode, Some(Mode::Bf16 | Mode::Int4 { .. }))
}

/// What a price holds for the tiles of an INT4 prefill's matrix, and for the layers of an INT4 step.
pub(crate) const INT4_SCRATCH: u64 = 128 << 20;
/// A row's scratch in one INT4 layer: 1.4 MB for the eight W4A8 products, 0.9 MB for their LoRAs.
const INT4_LAYER_ROW: u64 = 5 << 19;
const INT4_LAYERS_AHEAD: u64 = 2;

/// The layers of an INT4 forward of `rows` rows that may be unfinished while the next one is built.
/// Their scratch and that layer's stay inside [`INT4_SCRATCH`]. The other builds submit whole steps
/// and are priced for that.
pub(crate) fn int4_layers_ahead(mode: Option<glimmer::source::Mode>, rows: i32) -> Option<usize> {
    matches!(mode, Some(glimmer::source::Mode::Int4 { .. })).then(|| {
        let fit = INT4_SCRATCH / (INT4_LAYER_ROW * rows.max(1) as u64);
        fit.saturating_sub(1).min(INT4_LAYERS_AHEAD) as usize
    })
}

/// Another way of submitting an INT4 step's layers, for the timing probe only.
#[cfg(all(test, feature = "model-inference-proof"))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum LayersAheadChoice {
    /// Submit each layer and wait for none.
    Unlimited,
    /// Submit the step at once, as the other builds do.
    Whole,
}

#[cfg(all(test, feature = "model-inference-proof"))]
thread_local! {
    static LAYERS_AHEAD: std::cell::Cell<Option<LayersAheadChoice>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with that way of submitting. `None` is the product's.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) fn with_layers_ahead<T>(choice: Option<LayersAheadChoice>, f: impl FnOnce() -> T) -> T {
    let before = LAYERS_AHEAD.replace(choice);
    let result = f();
    LAYERS_AHEAD.set(before);
    result
}

/// Submits the layers of an INT4 forward as they are built.
struct LayersAhead(Option<mlx_layers::exec_policy::Unfinished>);

impl LayersAhead {
    fn new(mode: Option<glimmer::source::Mode>, x: &Array) -> Self {
        let rows = x.shape()[0] * x.shape()[1];
        let most = int4_layers_ahead(mode, rows);
        #[cfg(all(test, feature = "model-inference-proof"))]
        let most = match LAYERS_AHEAD.get() {
            None => most,
            Some(LayersAheadChoice::Unlimited) => most.map(|_| glimmer::NUM_LAYERS),
            Some(LayersAheadChoice::Whole) => None,
        };
        Self(most.map(mlx_layers::exec_policy::Unfinished::new))
    }

    fn submit(&mut self, h: &Array) -> Result<()> {
        if let Some(unfinished) = &mut self.0 {
            unfinished.submit([h], h)?;
        }
        Ok(())
    }
}

/// An ordinary step takes the product its row has in a block or a group. A longer piece of a prompt
/// keeps MLX's batched kernel.
fn takes_fixed_order(mode: Option<glimmer::source::Mode>, by_row: bool, rows: i32) -> bool {
    fixed_order(mode) && (by_row || rows == 1)
}

fn glimmer_decodes_by_row(mode: Option<glimmer::source::Mode>) -> bool {
    strict_glimmer_q8(mode) || fixed_order(mode)
}

/// One attention or MLP product. Every row of a group's step gets the bits it has alone, whatever
/// `by_row` says, so no caller in between can drop that choice.
fn project(
    mode: Option<glimmer::source::Mode>,
    upcast: bool,
    p: &Projection,
    x: &Array,
    by_row: bool,
) -> Result<Array> {
    let by_row = by_row || row_narrowing(mode, 0, x.shape()) == MaskNarrowing::CausalByRow;
    #[cfg(test)]
    if glimmer_row_choice::note(by_row) {
        return glimmer_row_choice::zeros(p, x);
    }
    #[cfg(all(test, feature = "model-inference-proof"))]
    if let Some(y) = geometry::projection(p, x)? {
        return Ok(y);
    }
    #[cfg(all(test, feature = "model-inference-proof"))]
    if let Some(y) = glimmer_q8_diagnostic::project(p, x)? {
        return Ok(y);
    }
    if strict_glimmer_q8(mode) {
        // A verified block or a group's step inside a prompt's piece would leave its one-row bits.
        return Ok(match (PrefillPiece::active(), by_row) {
            (true, true) => {
                return Err(Error::Msg(
                    "a Glimmer block or group ran inside a prefill piece".into(),
                ))
            }
            (true, false) => mlx_layers::glimmer_q8::prefill_projection(p, x)?,
            (false, _) => mlx_layers::glimmer_q8::decoder_projection(p, x)?,
        });
    }
    if upcast {
        return if by_row {
            mlx_layers::glimmer_q8::each_row(x, |_, row| p.forward_upcast(row))
        } else {
            p.forward_upcast(x)
        };
    }
    if takes_fixed_order(mode, by_row, x.shape()[1]) {
        return Ok(mlx_layers::block_gemv::projection(p, x)?);
    }
    p.forward(x)
}

/// [`project`] for several pieces of one prompt. An INT4 matrix unpacks its weights once for all of
/// them, and every piece keeps a product of its own, so its bits are those of a call of its own. A
/// piece of one row takes the kernel of one row, which has nothing to share.
fn project_each(
    mode: Option<glimmer::source::Mode>,
    upcast: bool,
    p: &Projection,
    xs: &[Array],
) -> Result<Vec<Array>> {
    crate::decode::cancel::check_prefill()?;
    let alone = |x: &Array| project(mode, upcast, p, x, false);
    let (long, short): (Vec<_>, Vec<_>) = xs.iter().cloned().partition(|x| x.shape()[1] > 1);
    if long.len() < 2 || !shares_unpacking(mode) || upcast {
        return xs.iter().map(alone).collect();
    }
    let Some(long) = mlx_layers::block_gemv::projection_each(p, &long)? else {
        return xs.iter().map(alone).collect();
    };
    let (mut long, mut short) = (long.into_iter(), short.iter());
    xs.iter()
        .map(|x| match x.shape()[1] {
            1 => short.next().map(alone),
            _ => long.next().map(Ok),
        })
        .map(|y| y.ok_or_else(|| Error::Msg("a prompt piece lost its product".into()))?)
        .collect()
}

/// Whether resident layers of this build take several prompt pieces together ([`project_each`]).
fn shares_unpacking(mode: Option<glimmer::source::Mode>) -> bool {
    matches!(mode, Some(glimmer::source::Mode::Int4 { .. }))
}

/// The rows of the prompt pieces that go through a layer together. The request's price counts the
/// scratch of a forward of this many rows, and a request short of memory is priced for one piece.
pub(crate) fn shared_rows() -> usize {
    let rows = crate::models::qwen35::qwen4::prefill_tokens() as usize;
    #[cfg(test)]
    if let Some(most) = glimmer_row_choice::shared_rows() {
        return rows.min(most);
    }
    rows
}

impl LlamaAttention {
    fn attend(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        mask: AttnMask<'_>,
        by_row: bool,
    ) -> Result<Array> {
        #[cfg(test)]
        if glimmer_row_choice::note(by_row) {
            return Ok(q.clone());
        }
        if strict_glimmer_q8(self.glimmer_mode) {
            use mlx_layers::attention::AttentionOp;
            let check = || crate::decode::cancel::check_prefill().map_err(Into::into);
            let mask = mask.to_layers();
            // A piece of a prompt is cut by position, so every prefill of it has the same rows. A row
            // of a decode step has none, and a row count would not tell the two apart.
            return Ok(if PrefillPiece::active() {
                AttentionOp::attend_prompt(q, k, v, self.scale, mask, check)?
            } else {
                AttentionOp::attend_grouped_fp32(q, k, v, self.scale, mask, by_row, check)?
            });
        }
        let rows = q.shape()[2];
        if !by_row || rows == 1 {
            return sdpa_capped(q, k, v, self.scale, self.softcap, mask);
        }
        // Each row of a block attends as its ordinary step does, over the keys that step has.
        if !matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }) {
            return Err(Error::Msg("a row of a block needs a causal mask".into()));
        }
        use mlx_rs::ops::indexing::TryIndexOp as _;
        let cached = k.shape()[2] - rows;
        let out = (0..rows)
            .map(|row| {
                let q = q.try_index((.., .., row..row + 1, ..))?;
                let seen = |a: &Array| a.try_index((.., .., ..cached + row + 1, ..));
                sdpa_capped(&q, &seen(k)?, &seen(v)?, self.scale, self.softcap, mask)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(concatenate_axis(&out.iter().collect::<Vec<_>>(), 2)?)
    }

    /// The build whose decode products this layer takes. Training needs MLX's, which have gradients.
    fn product_mode(&self) -> Option<glimmer::source::Mode> {
        self.glimmer_mode.filter(|_| !self.glimmer_training)
    }

    fn proj_forward(&self, p: &Projection, x: &Array, by_row: bool) -> Result<Array> {
        project(self.product_mode(), self.upcast, p, x, by_row)
    }

    fn kv_forward(&self, kv: &KvProjection, x: &Array, by_row: bool) -> Result<(Array, Array)> {
        let separate = glimmer_decodes_by_row(self.product_mode());
        #[cfg(all(test, feature = "model-inference-proof"))]
        let separate = separate || glimmer_q8_diagnostic::active() || geometry::active();
        if separate {
            return Ok((
                self.proj_forward(kv.key(), x, by_row)?,
                self.proj_forward(
                    kv.value()
                        .ok_or_else(|| Error::Config("missing Glimmer value projection".into()))?,
                    x,
                    by_row,
                )?,
            ));
        }
        if self.upcast {
            kv.forward_upcast(x)
        } else {
            kv.forward(x)
        }
    }

    fn project_q_raw(
        &self,
        raw_q: Array,
        b: i32,
        s: i32,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let mut q = raw_q.reshape(&[b, s, self.num_heads, self.head_dim])?;
        if let Some(qn) = &self.q_norm {
            q = rms_norm(&q, qn, self.eps)?;
        }
        if self.glimmer_gate.is_some() {
            let y = glimmer_text_rms(&q, None, self.eps, self.glimmer_mode, self.glimmer_training)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            let y = observe_rms(RmsSite::Query, &q, None, self.eps, y)?;
            q = y;
            #[cfg(all(test, feature = "model-inference-proof"))]
            glimmer_components::heads("q_norm", &q);
            q = multiply(
                q.as_dtype(Dtype::Float32)?,
                Array::from_f32(glimmer::QK_SCALE_FACTOR as f32),
            )?
            .as_dtype(raw_q.dtype())?;
        }
        self.rotate(&q, cos, sin)
    }

    fn rotate(&self, x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        if self.glimmer_gate.is_some() {
            // Full attention is NoPE. A local layer rotates in FP32 then
            // rounds once, before its keys enter the BF16 cache.
            let rotated = if self.sliding_window.is_some() {
                apply_glimmer_rope(x, cos, sin)?
            } else {
                x.clone()
            };
            return Ok(rotated.transpose_axes(&[0, 2, 1, 3])?);
        }
        Ok(apply_rope(x, cos, sin, self.rope_interleaved)?.transpose_axes(&[0, 2, 1, 3])?)
    }

    /// **The K and V paths diverge before the first norm.** V is built from the *raw* projection
    /// output and takes only the scale-free `v_norm`; K takes the learned `k_norm` **and** RoPE.
    fn project_kv_raw(
        &self,
        raw_k: Array,
        raw_v: Array,
        b: i32,
        s: i32,
        cos: &Array,
        sin: &Array,
    ) -> Result<(Array, Array)> {
        let shape = [b, s, self.num_kv_heads, self.head_dim];
        let mut k = raw_k.reshape(&shape)?;
        let mut v = raw_v.reshape(&shape)?;

        if self.v_norm {
            v = rms_norm_unscaled(&v, self.eps)?;
        }
        if let Some(kn) = &self.k_norm {
            k = rms_norm(&k, kn, self.eps)?;
        }

        if self.glimmer_gate.is_some() {
            let y = glimmer_text_rms(&k, None, self.eps, self.glimmer_mode, self.glimmer_training)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            let y = observe_rms(RmsSite::Key, &k, None, self.eps, y)?;
            k = y;
            #[cfg(all(test, feature = "model-inference-proof"))]
            glimmer_components::heads("k_norm", &k);
        }
        let k = self.rotate(&k, cos, sin)?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        Ok((k, v))
    }

    /// Project `x` `[b, s, hidden]` into `(q, Option<(k, v)>)`. Returns `None` for `(k, v)` on a
    /// Gemma 4 KV-sharing tail layer.
    fn project_qkv(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        by_row: bool,
    ) -> Result<(Array, Option<(Array, Array)>)> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        match &self.qkv {
            QkvWeights::Separate { q, kv } => {
                let raw_q = self.proj_forward(q, x, by_row)?;
                let q = self.project_q_raw(raw_q, b, s, cos, sin)?;
                let kv = match kv {
                    Some(kv) => {
                        let (raw_k, raw_v) = self.kv_forward(kv, x, by_row)?;
                        Some(self.project_kv_raw(raw_k, raw_v, b, s, cos, sin)?)
                    }
                    None => None,
                };
                Ok((q, kv))
            }
            QkvWeights::Fused(qkv) => {
                let qd = self.num_heads * self.head_dim;
                let kvd = self.num_kv_heads * self.head_dim;
                let fused = self.proj_forward(qkv, x, by_row)?;
                let parts = split_sections(&fused, &[qd, qd + kvd], 2)?;
                let q = self.project_q_raw(parts[0].clone(), b, s, cos, sin)?;
                let kv = self.project_kv_raw(parts[1].clone(), parts[2].clone(), b, s, cos, sin)?;
                Ok((q, Some(kv)))
            }
        }
    }

    /// This layer's effective mask: the caller's, narrowed to the layer's sliding window when it
    /// has one. `buf` owns the combined mask when the two must be intersected.
    ///
    /// A window and an explicit per-sequence mask are both "0 keeps, a large negative blocks", so
    /// their intersection is their **sum** — which is how a left-padded batched decode step keeps
    /// its padding masked while a `sliding_attention` layer also bounds how far back it sees.
    ///
    /// When bidirectional narrowing is active (`self.bidirectional_sliding` or
    /// [`MaskNarrowing::Bidirectional`]), the sliding window is symmetric (`|q - j| < window`) and
    /// never injects a causal triangle. On [`AttnMask::None`] without bidirectional sliding, the
    /// mask stays unmasked (bidirectional) rather than forcing causality.
    fn windowed<'m>(
        &self,
        mask: AttnMask<'m>,
        narrowing: MaskNarrowing,
        q_len: i32,
        k_len: i32,
        dtype: Dtype,
        buf: &'m mut Option<Array>,
    ) -> Result<AttnMask<'m>> {
        let Some(window) = self.sliding_window else {
            return Ok(mask);
        };
        let symmetric = self.bidirectional_sliding || narrowing == MaskNarrowing::Bidirectional;
        Ok(match mask {
            AttnMask::None => {
                if symmetric {
                    let m = sliding_bidirectional_mask(q_len, k_len, window)?.as_dtype(dtype)?;
                    *buf = Some(m);
                    match buf.as_ref() {
                        Some(m) => AttnMask::Additive(m),
                        None => AttnMask::None,
                    }
                } else {
                    AttnMask::None
                }
            }
            AttnMask::Causal => AttnMask::SlidingCausal { window },
            AttnMask::SlidingCausal { window: outer } => AttnMask::SlidingCausal {
                window: outer.min(window),
            },
            AttnMask::Additive(a) => {
                if !symmetric && narrowing == MaskNarrowing::Explicit {
                    AttnMask::Additive(a)
                } else {
                    // Back to the caller's dtype: the window is built in f32, and the fused kernel
                    // needs a mask that promotes to the (bf16) output type.
                    let band = if symmetric {
                        sliding_bidirectional_mask(q_len, k_len, window)?
                    } else {
                        sliding_causal_mask(q_len, k_len, window)?
                    };
                    // A bounded cache exposes a suffix of the absolute mask.
                    use mlx_rs::ops::indexing::TryIndexOp as _;
                    let cols = a.shape().last().copied().unwrap_or(0);
                    let cropped;
                    let slice = if self.glimmer_gate.is_some() && cols > k_len {
                        cropped = a.try_index((mlx_rs::ops::indexing::Ellipsis, cols - k_len..))?;
                        &cropped
                    } else {
                        a
                    };
                    let combined = add(slice, &band)?;
                    *buf = Some(combined.as_dtype(a.dtype())?);
                    match buf.as_ref() {
                        Some(m) => AttnMask::Additive(m),
                        // Just assigned above; unreachable.
                        None => AttnMask::Additive(a),
                    }
                }
            }
        })
    }

    /// Resolve the cache reader's mask using the same causal window intersection as `windowed`.
    /// An additive or symmetric band has no direct packed representation and must fall back.
    fn packed_attention_mask(
        &self,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
    ) -> PackedAttentionMask {
        match mask {
            AttnMask::Causal => self
                .sliding_window
                .map_or(PackedAttentionMask::Causal, |window| {
                    PackedAttentionMask::SlidingWindow(window.max(0) as usize)
                }),
            AttnMask::SlidingCausal { window } => PackedAttentionMask::SlidingWindow(
                self.sliding_window
                    .map_or(window, |local| window.min(local))
                    .max(0) as usize,
            ),
            AttnMask::None
                if self.sliding_window.is_some()
                    && (self.bidirectional_sliding
                        || narrowing == MaskNarrowing::Bidirectional) =>
            {
                PackedAttentionMask::Additive
            }
            AttnMask::None => PackedAttentionMask::None,
            AttnMask::Additive(_) => PackedAttentionMask::Additive,
        }
    }

    /// Project the attended output `[b, heads, s, head_dim]` back to `[b, s, hidden]` through `o`.
    fn output(&self, attn: &Array, x: &Array, by_row: bool) -> Result<Array> {
        let merged = self.merge_heads(attn)?;
        let merged = if let Some(gate) = &self.glimmer_gate {
            self.gated(&merged, &self.proj_forward(gate, x, by_row)?)?
        } else {
            merged
        };
        self.proj_forward(&self.o, &merged, by_row)
    }

    fn merge_heads(&self, attn: &Array) -> Result<Array> {
        let sh = attn.shape(); // [b, heads, s, head_dim]
        let (b, s) = (sh[0], sh[2]);
        Ok(attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, self.num_heads * self.head_dim])?)
    }

    fn gated(&self, merged: &Array, g: &Array) -> Result<Array> {
        let gate = if self.glimmer_training {
            mlx_layers::strict_training::sigmoid_bf16(g)?
        } else {
            crate::primitives::nn::sigmoid_fp32(g)?
        };
        Ok(multiply(merged, gate)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        layer_idx: usize,
        shared: &mut SharedKv,
    ) -> Result<Array> {
        let by_row = narrowing == MaskNarrowing::CausalByRow;
        let (q, kv) = self.project_qkv(x, cos, sin, by_row)?;
        let out = self.attended(q, kv, mask, narrowing, cache, layer_idx, shared)?;
        self.output(&out, x, by_row)
    }

    /// The attention of projected rows, `[b, heads, s, head_dim]`. It adds their K/V to `cache`.
    #[allow(clippy::too_many_arguments)]
    fn attended(
        &self,
        q: Array,
        kv_opt: Option<(Array, Array)>,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        layer_idx: usize,
        shared: &mut SharedKv,
    ) -> Result<Array> {
        let by_row = narrowing == MaskNarrowing::CausalByRow;
        if self.glimmer_training {
            if cache.is_some() || !matches!(mask, AttnMask::Causal) || self.stores_kv {
                return Err(Error::Config(
                    "Glimmer training attention requires stateless causal Q/K/V".into(),
                ));
            }
            let (k, v) =
                kv_opt.ok_or_else(|| Error::Config("missing Glimmer training Q/K/V".into()))?;
            let out = glimmer_training_attention::attend(&q, &k, &v, self.sliding_window)?;
            return Ok(out);
        }
        // A KV-sharing tail layer neither projects nor caches K/V — it reads the full-length K/V the
        // last earlier layer of its type stored. Everything else projects and optionally updates
        // its cache (when `cache` is `None` — encoder tap forwards — K/V caching is skipped
        // completely).
        let (k_all, v_all) = match kv_opt {
            Some((k, v)) => {
                let both = match cache {
                    Some(cache) => {
                        // The packed route is an explicit opt-in on the cache. It is attempted
                        // before `update`, so an accepted result cannot accidentally materialize
                        // full K/V and then fall through to dense SDPA. Shared-K/V and
                        // score-softcap layers stay on the established path because the retained
                        // reader cannot preserve those extra semantics without a dense shared
                        // tensor.
                        if self.softcap.is_none() {
                            let packed_mask = self.packed_attention_mask(mask, narrowing);
                            // The generic mask enum describes neither the padding of an additive
                            // mask nor the rows of a block. Packed Glimmer needs both.
                            if self.glimmer_gate.is_some() {
                                let bias = match mask {
                                    AttnMask::Additive(bias) => Some(bias),
                                    _ => None,
                                };
                                if let Some(rows) =
                                    cache.as_any_mut().downcast_mut::<ContiguousKvCache>()
                                {
                                    if let Some(out) = rows.glimmer_attention(
                                        layer_idx,
                                        &q,
                                        &k,
                                        &v,
                                        packed_mask,
                                        bias,
                                        by_row,
                                        self.scale,
                                        self.stores_kv,
                                    )? {
                                        return Ok(out);
                                    }
                                }
                            }
                            if let Some(out) = cache.try_packed_attention(
                                layer_idx,
                                &q,
                                &k,
                                &v,
                                packed_mask,
                                self.scale,
                                self.stores_kv,
                            )? {
                                return Ok(out);
                            }
                        } else if let Some(softcap) = self.softcap {
                            let reason = format!(
                                "attention score softcap c={softcap} requires tanh before softmax; the packed reader implements uncapped scaled dot-product attention"
                            );
                            cache.prepare_dense_fallback("score-softcap", &reason)?;
                        }
                        cache.update(layer_idx, &k, &v)?
                    }
                    None => (k, v),
                };
                if self.stores_kv {
                    shared.set(self.kind, both.clone());
                }
                both
            }
            None => shared.get(self.kind).cloned().ok_or_else(|| {
                Error::Msg(format!(
                    "layer {layer_idx} shares K/V with an earlier {} layer, but none stored any \
                     (internal invariant: `store_full_length_kv` marks one per layer type)",
                    self.kind.as_str()
                ))
            })?,
        };
        let mut buf = None;
        let mask = self.windowed(
            mask,
            narrowing,
            q.shape()[2],
            k_all.shape()[2],
            q.dtype(),
            &mut buf,
        )?;
        // GQA-shaped K/V go straight to the fused kernel (native GQA); Gemma-2's score soft-cap forces
        // the eager path. `sdpa_capped` dispatches on `softcap` + head dims.
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(result) = geometry::attention(&q, &k_all, &v_all, self.scale, mask, layer_idx)?
        {
            return Ok(result);
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(result) = glimmer_q8_equations::attention(&q, &k_all, &v_all, mask, layer_idx)?
        {
            return Ok(result);
        }
        let out = self.attend(&q, &k_all, &v_all, mask, by_row)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::attention(&q, &k_all, &v_all, &out);
        Ok(out)
    }

    /// [`Self::forward`] for consecutive pieces of one prompt. The matrices take them together and
    /// each piece attends alone, in order, over the K/V that the pieces before it left.
    fn forward_pieces(
        &self,
        xs: &[Array],
        ropes: &[(&Array, &Array)],
        cache: &mut dyn KvCache,
        layer_idx: usize,
    ) -> Result<Vec<Array>> {
        let QkvWeights::Separate { q, kv: Some(kv) } = &self.qkv else {
            return Err(Error::Config("missing Glimmer Q/K/V projections".into()));
        };
        let value = kv
            .value()
            .ok_or_else(|| Error::Config("missing Glimmer value projection".into()))?;
        let [q, k, v] = [
            self.project_pieces(q, xs)?,
            self.project_pieces(kv.key(), xs)?,
            self.project_pieces(value, xs)?,
        ];
        let mut merged = Vec::with_capacity(xs.len());
        for ((((x, q), k), v), &(cos, sin)) in xs.iter().zip(q).zip(k).zip(v).zip(ropes) {
            crate::decode::cancel::check_prefill()?;
            let (b, s) = (x.shape()[0], x.shape()[1]);
            let q = self.project_q_raw(q, b, s, cos, sin)?;
            let kv = self.project_kv_raw(k, v, b, s, cos, sin)?;
            let out = self.attended(
                q,
                Some(kv),
                AttnMask::Causal,
                MaskNarrowing::Causal,
                Some(&mut *cache),
                layer_idx,
                &mut SharedKv::default(),
            )?;
            let out = self.merge_heads(&out)?;
            // The next piece extends this layer's K/V, so this one must have read them.
            materialize_piece(&out)?;
            merged.push(out);
        }
        if let Some(gate) = &self.glimmer_gate {
            let gates = self.project_pieces(gate, xs)?;
            for (merged, gate) in merged.iter_mut().zip(gates) {
                *merged = self.gated(merged, &gate)?;
            }
        }
        self.project_pieces(&self.o, &merged)
    }

    fn project_pieces(&self, p: &Projection, xs: &[Array]) -> Result<Vec<Array>> {
        project_each(self.product_mode(), self.upcast, p, xs)
    }

    pub(crate) fn forward_per_seq(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        caches: &mut [&mut dyn KvCache],
        layer_idx: usize,
    ) -> Result<Array> {
        let (q, kv_opt) = self.project_qkv(x, cos, sin, false)?;
        let (k, v) = kv_opt.ok_or_else(|| {
            Error::Msg(
                "continuous-batching Throughput mode is not supported for Gemma 4's KV-sharing \
                 tail layers (`num_kv_shared_layers`); use the Exact mode"
                    .into(),
            )
        })?;
        let mut outs: Vec<Option<Array>> = (0..caches.len()).map(|_| None).collect();
        let packed_mask = self.packed_attention_mask(AttnMask::Causal, MaskNarrowing::Causal);
        // The paged compressed sequences of one pool attend in one fused dispatch (sc-20681).
        if self.softcap.is_none() && !self.stores_kv {
            let mut group = caches
                .iter_mut()
                .enumerate()
                .filter_map(|(i, cache)| {
                    cache
                        .as_any_mut()
                        .downcast_mut::<PagedPackedKvCache>()
                        .map(|cache| (i, cache))
                })
                .collect::<Vec<_>>();
            if group.len() > 1 {
                let rows = group.iter().map(|(i, _)| *i as i32).collect::<Vec<_>>();
                let rows = Array::from_slice(&rows, &[rows.len() as i32]);
                let (qg, kg, vg) = (
                    q.take_axis(&rows, 0)?,
                    k.take_axis(&rows, 0)?,
                    v.take_axis(&rows, 0)?,
                );
                let batched = {
                    let mut members = group
                        .iter_mut()
                        .map(|(_, cache)| &mut **cache)
                        .collect::<Vec<_>>();
                    paged_attention_batch(
                        &mut members,
                        layer_idx,
                        &qg,
                        &kg,
                        &vg,
                        packed_mask,
                        self.scale,
                    )?
                };
                if let Some(out) = batched {
                    for (j, (i, _)) in group.iter().enumerate() {
                        outs[*i] = Some(row_axis0(&out, j as i32)?);
                    }
                }
            }
        }
        for (i, cache) in caches.iter_mut().enumerate() {
            if outs[i].is_some() {
                continue;
            }
            let row = i as i32;
            let (qi, ki, vi) = (
                row_axis0(&q, row)?,
                row_axis0(&k, row)?,
                row_axis0(&v, row)?,
            );
            if self.softcap.is_none() {
                if let Some(out) = cache.try_packed_attention(
                    layer_idx,
                    &qi,
                    &ki,
                    &vi,
                    packed_mask,
                    self.scale,
                    self.stores_kv,
                )? {
                    outs[i] = Some(out);
                    continue;
                }
            } else if let Some(softcap) = self.softcap {
                let reason = format!(
                    "attention score softcap c={softcap} requires tanh before softmax; the packed \
                     reader implements uncapped scaled dot-product attention"
                );
                cache.prepare_dense_fallback("score-softcap", &reason)?;
            }
            let (k_all, v_all) = cache.update(layer_idx, &ki, &vi)?;
            let mut buf = None;
            let mask = self.windowed(
                AttnMask::Causal,
                MaskNarrowing::Causal,
                qi.shape()[2],
                k_all.shape()[2],
                qi.dtype(),
                &mut buf,
            )?;
            outs[i] = Some(self.attend(&qi, &k_all, &v_all, mask, false)?);
        }
        let outs = outs
            .into_iter()
            .map(|out| out.ok_or_else(|| Error::Msg("a sequence produced no attention".into())))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&Array> = outs.iter().collect();
        let out = concatenate_axis(&refs, 0)?; // [b, heads, s, head_dim]
        self.output(&out, x, false)
    }
}

/// Multi-head Latent Attention (DeepSeek-V2).
///
/// MLA down-projects the input to a small shared KV latent (`kv_a_proj_with_mqa` → `kv_a_layernorm`,
/// width `kv_lora_rank`) plus a single shared rotary key sub-vector (`k_pe`, MQA-style). The latent is
/// up-projected (`kv_b_proj`) to per-head content keys (`k_nope`) and values. Queries split the same
/// way — a content part (`q_nope`) and a rotary part (`q_pe`), from a full `q_proj` or a low-rank
/// `q_a → norm → q_b`. RoPE rotates only the `qk_rope_head_dim` sub-vectors; the per-head key is
/// `[k_nope ‖ k_pe]` and the query `[q_nope ‖ q_pe]`, attended at `q_head_dim = qk_nope + qk_rope`.
///
/// This is the **correctness-first** materialized form: it reconstructs full per-head K (`q_head_dim`)
/// and V (`v_head_dim`) and caches them like ordinary attention, so the existing [`KvCache`] and
/// [`sdpa_capped`] are reused (the latent-caching "absorbed" optimization is a later throughput
/// concern). Heads are full MHA (no GQA expansion).
#[derive(Debug)]
struct MlaAttention {
    q_proj: Option<Projection>,
    q_a_proj: Option<Projection>,
    q_a_layernorm: Option<Array>,
    q_b_proj: Option<Projection>,
    kv_a_proj: Projection,
    kv_a_layernorm: Array,
    kv_b_proj: Projection,
    o_proj: Projection,
    num_heads: i32,
    qk_nope_head_dim: i32,
    qk_rope_head_dim: i32,
    v_head_dim: i32,
    kv_lora_rank: i32,
    scale: f32,
    eps: f32,
    upcast: bool,
}

type LoadProjFn<'a> = dyn Fn(&str, Option<Array>, Option<i32>) -> Result<Projection> + 'a;

impl MlaAttention {
    fn proj_forward(&self, p: &Projection, x: &Array) -> Result<Array> {
        if self.upcast {
            p.forward_upcast(x)
        } else {
            p.forward(x)
        }
    }

    fn load(
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        lp: &dyn Fn(&str) -> String,
        cfg: &ModelConfig,
        load_proj: &LoadProjFn<'_>,
        req_compute: &dyn Fn(String) -> Result<Array>,
        upcast: bool,
    ) -> Result<Self> {
        let mla = cfg
            .mla
            .expect("MLA config present for a DeepSeek-V2 decoder");
        // Query: a low-rank `q_a → norm → q_b` when the model has a query LoRA, else a full `q_proj`.
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) =
            if w.peek(&lp("self_attn.q_a_proj.weight")).is_some() {
                (
                    None,
                    Some(load_proj(
                        &lp("self_attn.q_a_proj.weight"),
                        None,
                        Some(cfg.hidden_size),
                    )?),
                    Some(req_compute(lp("self_attn.q_a_layernorm.weight"))?),
                    Some(load_proj(
                        &lp("self_attn.q_b_proj.weight"),
                        None,
                        mla.q_lora_rank,
                    )?),
                )
            } else {
                (
                    Some(load_proj(
                        &lp("self_attn.q_proj.weight"),
                        None,
                        Some(cfg.hidden_size),
                    )?),
                    None,
                    None,
                    None,
                )
            };
        Ok(Self {
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj: load_proj(
                &lp("self_attn.kv_a_proj_with_mqa.weight"),
                None,
                Some(cfg.hidden_size),
            )?,
            kv_a_layernorm: req_compute(lp("self_attn.kv_a_layernorm.weight"))?,
            kv_b_proj: load_proj(
                &lp("self_attn.kv_b_proj.weight"),
                None,
                Some(mla.kv_lora_rank),
            )?,
            o_proj: load_proj(
                &lp("self_attn.o_proj.weight"),
                None,
                Some(cfg.num_heads * mla.v_head_dim),
            )?,
            num_heads: cfg.num_heads,
            qk_nope_head_dim: mla.qk_nope_head_dim,
            qk_rope_head_dim: mla.qk_rope_head_dim,
            v_head_dim: mla.v_head_dim,
            kv_lora_rank: mla.kv_lora_rank,
            scale: cfg.attn_scale(),
            eps: cfg.rms_norm_eps,
            upcast,
        })
    }

    fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: AttnMask<'_>,
        cache: Option<&mut dyn KvCache>,
        layer_idx: usize,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        let nh = self.num_heads;
        let (nope, rope, vhd) = (
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        );
        let qhd = nope + rope; // per-head q/k dim attended over

        // Query → [b, s, nh, qhd], split into content (nope) and rotary (rope) parts.
        let q = match (&self.q_proj, &self.q_a_proj) {
            (Some(qp), _) => self.proj_forward(qp, x)?,
            (None, Some(qa)) => {
                let c = self.proj_forward(qa, x)?;
                let c = rms_norm(&c, self.q_a_layernorm.as_ref().unwrap(), self.eps)?;
                self.proj_forward(self.q_b_proj.as_ref().unwrap(), &c)?
            }
            _ => unreachable!("MLA query has either q_proj or q_a/q_b"),
        };
        let q = q.reshape(&[b, s, nh, qhd])?;
        let q_parts = split_sections(&q, &[nope], 3)?; // [q_nope, q_pe]
        let q_nope = &q_parts[0];
        let q_pe = &q_parts[1];

        // Shared KV latent + the single MQA rotary key.
        let kv = self.proj_forward(&self.kv_a_proj, x)?; // [b, s, kv_lora_rank + rope]
        let kv_parts = split_sections(&kv, &[self.kv_lora_rank], 2)?; // [compressed, k_pe_flat]
        let compressed = rms_norm(&kv_parts[0], &self.kv_a_layernorm, self.eps)?;
        let k_pe = kv_parts[1].reshape(&[b, s, 1, rope])?; // shared across heads

        // Up-project to per-head content keys and values: [b, s, nh, nope + vhd].
        let kv_b =
            self.proj_forward(&self.kv_b_proj, &compressed)?
                .reshape(&[b, s, nh, nope + vhd])?;
        let kv_b_parts = split_sections(&kv_b, &[nope], 3)?; // [k_nope, value]
        let k_nope = &kv_b_parts[0];
        let value = &kv_b_parts[1];

        // RoPE the rotary sub-vectors (interleaved); broadcast the shared key over heads.
        let q_pe = apply_rope(q_pe, cos, sin, true)?;
        let k_pe = apply_rope(&k_pe, cos, sin, true)?;
        let k_pe = broadcast_to(&k_pe, &[b, s, nh, rope])?;

        // Assemble full per-head q/k, then [b, nh, s, *] for attention.
        let q = concatenate_axis(&[q_nope, &q_pe], 3)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = concatenate_axis(&[k_nope, &k_pe], 3)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = value.transpose_axes(&[0, 2, 1, 3])?;

        let (k_all, v_all) = match cache {
            Some(cache) => cache.update(layer_idx, &k, &v)?,
            None => (k, v),
        };
        // q/k head dim (qhd) ≠ v head dim (vhd) → `sdpa_capped` takes the eager path.
        let out = sdpa_capped(&q, &k_all, &v_all, self.scale, None, mask)?; // [b, nh, s, vhd]
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, nh * vhd])?;
        self.proj_forward(&self.o_proj, &out)
    }
}

/// Slice row `i` off the batch axis, keeping the axis (`[1, …]`).
fn row_axis0(a: &Array, i: i32) -> Result<Array> {
    let idx = Array::from_slice(&[i], &[1]);
    Ok(a.take_axis(&idx, 0)?)
}

/// Layer-0 intermediates captured by [`CausalLm::trace_gemma4_layer0_and_logits`].
#[derive(Debug, Clone)]
pub struct Gemma4LayerTrace {
    pub layer_input: Array,
    pub residual_before_ffn: Array,
    pub router: Gemma4RouterTrace,
    pub mlp_branch_out: Array,
    pub moe_branch_out: Array,
    pub layer_output: Array,
}

/// Gemma 4 `enable_moe_block: true` combined feed-forward block: always-on dense GeGLU branch
/// (`post_feedforward_layernorm_1`) in parallel with routed GeGLU experts
/// (`pre_feedforward_layernorm_2` → `experts` → `post_feedforward_layernorm_2`).
#[derive(Debug)]
struct Gemma4MoeBlock {
    dense: LlamaMlp,
    post_ff_ln_1: Array,
    pre_ff_ln_2: Array,
    post_ff_ln_2: Array,
    moe: Gemma4Moe,
}

impl Gemma4MoeBlock {
    fn for_each_projection(&self, f: &mut dyn FnMut(&Projection)) {
        self.dense.for_each_projection(f);
        f(self.moe.router_proj());
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        self.dense.push_arrays(out);
        out.push(self.post_ff_ln_1.clone());
        out.push(self.pre_ff_ln_2.clone());
        out.push(self.post_ff_ln_2.clone());
        self.moe.push_arrays(out);
    }
}

/// A layer's feed-forward network: a dense gated MLP, a sparse Mixture-of-Experts bank (the shared
/// [`SparseMoe`] block — Qwen2-MoE, DeepSeek-V2), or Gemma 4's parallel dense+MoE block.
#[derive(Debug)]
enum Ffn {
    Dense(LlamaMlp),
    Moe(SparseMoe),
    Gemma4Moe(Box<Gemma4MoeBlock>),
}

impl Ffn {
    fn forward(&self, x: &Array, by_row: bool) -> Result<Array> {
        match self {
            Ffn::Dense(m) => m.forward(x, by_row),
            Ffn::Moe(m) => m.forward(x),
            Ffn::Gemma4Moe(_) => Err(Error::Config(
                "Gemma 4 MoE block requires pre-normed residual routing inside `LlamaLayer::combine_ffn_inner`"
                    .into(),
            )),
        }
    }
}

/// Gate + up projections: separate (`gate_proj`, `up_proj`) or fused (`dense_h_to_4h` /
/// `gate_up_proj`) where the output splits evenly into `[gate, up]` along the last axis.
#[derive(Debug)]
enum GateUp {
    Separate { gate: Projection, up: Projection },
    Fused(Projection),
}

#[derive(Debug)]
enum DenseActivation {
    Silu,
    SiluFp32,
    Gelu(ActivationRole),
}
#[derive(Debug)]
struct LlamaMlp {
    glimmer_mode: Option<glimmer::source::Mode>,
    gate_up: GateUp,
    down: Projection,
    activation: DenseActivation,
    /// When `true`, upcast compact weights/scales transiently to `x.dtype()` per matmul.
    upcast: bool,
}

impl LlamaMlp {
    fn for_each_projection(&self, f: &mut dyn FnMut(&Projection)) {
        match &self.gate_up {
            GateUp::Separate { gate, up } => {
                f(gate);
                f(up);
            }
            GateUp::Fused(gu) => f(gu),
        }
        f(&self.down);
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        match &self.gate_up {
            GateUp::Separate { gate, up } => {
                gate.push_arrays(out);
                up.push_arrays(out);
            }
            GateUp::Fused(gu) => gu.push_arrays(out),
        }
        self.down.push_arrays(out);
    }

    fn proj_forward(&self, p: &Projection, x: &Array, by_row: bool) -> Result<Array> {
        project(self.glimmer_mode, self.upcast, p, x, by_row)
    }

    fn forward(&self, x: &Array, by_row: bool) -> Result<Array> {
        let (g, up) = match &self.gate_up {
            GateUp::Separate { gate, up } => (
                self.proj_forward(gate, x, by_row)?,
                self.proj_forward(up, x, by_row)?,
            ),
            GateUp::Fused(gu) => {
                let fused = self.proj_forward(gu, x, by_row)?;
                let half = fused.shape()[2] / 2;
                let parts = split_sections(&fused, &[half], 2)?;
                (parts[0].clone(), parts[1].clone())
            }
        };
        self.proj_forward(&self.down, &self.gated(&g, &up)?, by_row)
    }

    fn gated(&self, g: &Array, up: &Array) -> Result<Array> {
        Ok(match self.activation {
            DenseActivation::Gelu(role) => multiply(&gelu_tanh(g, role)?, up)?,
            DenseActivation::Silu => multiply(&silu(g)?, up)?,
            DenseActivation::SiluFp32 => silu_times_fp32(g, up)?,
        })
    }

    /// [`Self::forward`] for several pieces of one prompt ([`project_each`]).
    fn forward_pieces(&self, xs: &[Array]) -> Result<Vec<Array>> {
        let GateUp::Separate { gate, up } = &self.gate_up else {
            return xs.iter().map(|x| self.forward(x, false)).collect();
        };
        let each = |p, xs: &[Array]| project_each(self.glimmer_mode, self.upcast, p, xs);
        let gated = each(gate, xs)?
            .iter()
            .zip(&each(up, xs)?)
            .map(|(g, up)| self.gated(g, up))
            .collect::<Result<Vec<_>>>()?;
        each(&self.down, &gated)
    }
}

/// A layer type's index into the loader's two-slot `store_full_length_kv` table.
fn kind_slot(kind: LayerAttentionType) -> usize {
    match kind {
        LayerAttentionType::Sliding => 0,
        LayerAttentionType::Full => 1,
    }
}

/// Join a key prefix and suffix (`""` prefix ⇒ the suffix verbatim).
fn join(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        suffix.to_string()
    } else {
        format!("{prefix}.{suffix}")
    }
}

/// Everything `CausalLm::from_weights_with` derives from the config *before* it reads any layer —
/// i.e. every input to building decoder layer `i` other than the weights themselves.
///
/// Extracted (sc-18798) so a layer can be built **on demand**, against a `Weights` view opened long
/// after the model was constructed, which is what a sequential-residency stack
/// ([`crate::residency`]) needs. The resident path loops over it exactly as it looped inline
/// before, and a streamed layer replays the identical `quant`, so the two are byte-identical —
/// the property `residency`'s parity test pins.
pub(crate) struct LayerPlan {
    glimmer_lora: Option<Box<crate::primitives::glimmer_lora::Factors>>,
    glimmer_plan: Option<std::sync::Arc<glimmer::source::Plan>>,
    /// The decoder's ([`glimmer_build`]). `None` for a plan that a caller makes for its own layers,
    /// as training does: it needs MLX's products, which have gradients.
    pub(crate) glimmer_mode: Option<glimmer::source::Mode>,
    weight_dtype: Dtype,
    compute_dtype: Dtype,
    upcast: bool,
    /// `model` / `{prefix}.model` / `model.language_model` / `encoder` — the stem every layer key hangs off.
    decoder_root: String,
    num_heads: i32,
    scale: f32,
    eps: f32,
    inter: i32,
    qk_norm: bool,
    v_norm: bool,
    /// First layer index whose K/V is *shared* from an earlier layer (Gemma 4).
    kv_shared_from: Option<usize>,
    /// Per layer type, the layer whose K/V the sharing tail reuses.
    kv_store_at: [Option<usize>; 2],
}

impl LayerPlan {
    pub(crate) fn new(
        cfg: &ModelConfig,
        decoder_root: String,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
        upcast: bool,
    ) -> Self {
        // `num_kv_shared_layers`: the trailing layers project no K/V of their own and instead reuse
        // the K/V of the **last** earlier layer of their own type — the shared upstream rule
        // ([`Gemma4Config::first_kv_shared_layer`](crate::config::Gemma4Config::first_kv_shared_layer),
        // sc-27308), `> 0` guard included.
        let kv_shared_from = cfg.gemma4.as_ref().and_then(|g| g.first_kv_shared_layer());
        // `store_full_length_kv`: the **last** layer of each type before the sharing tail is the one
        // whose K/V the tail reuses. Walking forward and overwriting leaves exactly that layer.
        let mut kv_store_at: [Option<usize>; 2] = [None, None];
        if let (Some(first), Some(g)) = (kv_shared_from, cfg.gemma4.as_ref()) {
            for i in 0..first {
                kv_store_at[kind_slot(g.layer_type(i))] = Some(i);
            }
        }
        Self {
            glimmer_lora: None,
            glimmer_plan: None,
            glimmer_mode: None,
            weight_dtype,
            compute_dtype,
            upcast,
            decoder_root,
            num_heads: cfg.num_heads,
            scale: cfg.attn_scale(),
            eps: cfg.rms_norm_eps,
            inter: cfg.intermediate_size,
            qk_norm: cfg.has_qk_norm(),
            // Gemma 4's scale-free per-head value norm; every earlier architecture leaves V un-normed.
            v_norm: cfg.architecture.has_v_norm(),
            kv_shared_from,
            kv_store_at,
        }
    }

    pub(crate) fn check_adapter_source(&self) -> Result<()> {
        if let Some(plan) = &self.glimmer_plan {
            plan.base()
                .ensure_unchanged()
                .map_err(|e| Error::Config(e.to_string()))?;
        }
        if let Some(factors) = &self.glimmer_lora {
            factors.ensure_unchanged()?;
        }
        Ok(())
    }

    pub(crate) fn check_adapter_shards(
        &self,
        plan: &crate::residency::ShardPlan,
        i: usize,
    ) -> Result<()> {
        if let Some(p) = &self.glimmer_plan {
            crate::primitives::glimmer_lora::check_shards(
                p.base().seals(),
                plan.shards_for_layer(i)?,
            )?;
        } else if let Some(factors) = &self.glimmer_lora {
            crate::primitives::glimmer_lora::check_shards(
                factors.base.seals(),
                plan.shards_for_layer(i)?,
            )?;
        }
        Ok(())
    }

    /// Build decoder layer `i` out of `w`.
    ///
    /// `quant` is the load-time quantization request; a streaming stack replays the same value so a
    /// streamed layer is byte-identical to its resident twin.
    pub(crate) fn load(
        &self,
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        cfg: &ModelConfig,
        quant: Option<QuantSpec>,
        i: usize,
    ) -> Result<LlamaLayer> {
        let bindings = self
            .glimmer_lora
            .as_ref()
            .map(|f| f.bank.for_layer(i))
            .transpose()?;
        self.load_with_bindings(w, cfg, quant, i, bindings)
    }

    pub(crate) fn load_with_bindings(
        &self,
        w: &(impl mlx_layers::MlxWeightSource + ?Sized),
        cfg: &ModelConfig,
        quant: Option<QuantSpec>,
        i: usize,
        bindings: Option<crate::primitives::glimmer_lora::Bindings<'_>>,
    ) -> Result<LlamaLayer> {
        let decoder_root: &str = self.decoder_root.as_str();
        let num_heads = self.num_heads;
        let scale = self.scale;
        let eps = self.eps;
        let inter = self.inter;
        let qk_norm = self.qk_norm;
        let v_norm = self.v_norm;
        let kv_shared_from = self.kv_shared_from;
        let kv_store_at = self.kv_store_at;
        let stored_quant = cfg.quantization;
        let weight_dtype = self.weight_dtype;
        let compute_dtype = self.compute_dtype;
        let upcast = self.upcast;
        let req = |key: &str| -> Result<&Array> {
            w.get(key)
                .ok_or_else(|| Error::MissingTensor(key.to_owned()))
        };
        let cast_if_needed = |a: &Array, target: Dtype| -> Result<Array> {
            if a.dtype() == target {
                Ok(a.clone())
            } else {
                Ok(a.as_dtype(target)?)
            }
        };
        let req_weight =
            |key: String| -> Result<Array> { cast_if_needed(req(&key)?, weight_dtype) };
        let req_compute =
            |key: String| -> Result<Array> { cast_if_needed(req(&key)?, compute_dtype) };

        // A snapshot may store pre-quantized projections (MLX affine packed triples); those are
        // loaded from `weight`/`scales`/`biases` as-is (inferring `(bits, group_size)` from tensor
        // shapes whenever `config.json` omits `quantization`). Otherwise the dense weight is loaded
        // in `weight_dtype` (and quantized on the fly if `quantize_on_load` is `Some`).
        let bind = |projection: Projection, key: &str| match &bindings {
            Some(layer) => layer.bind(key, projection),
            None => projection.with_source_peft_lora(w, key),
        };
        let load_proj_opt = |key: &str,
                             bias: Option<Array>,
                             expected_in_dim: Option<i32>,
                             quantize_on_load: Option<QuantSpec>|
         -> Result<Projection> {
            if let Some(plan) = &self.glimmer_plan {
                return bind(
                    crate::primitives::weights::glimmer_projection(plan, w, key)?,
                    key,
                );
            }
            if let Some(native) = Projection::native(w, key, bias.is_some())? {
                return bind(native, key);
            }
            let base = key.strip_suffix(".weight").unwrap_or(key);
            let scales_key = format!("{base}.scales");
            let projection = if w.peek(&scales_key).is_some() {
                let weight = req(key)?;
                let scales = req(&scales_key)?;
                let biases = req(&format!("{base}.biases"))?;
                let spec = resolve_mlx_quant_spec(
                    key,
                    weight,
                    scales,
                    biases,
                    expected_in_dim,
                    cfg.tensor_quant(key, stored_quant),
                )?;
                Projection::Quantized(QuantizedLinear::from_stored(
                    weight.clone(),
                    scales.clone(),
                    biases.clone(),
                    spec.group_size,
                    spec.bits,
                    bias,
                    weight_dtype,
                )?)
            } else {
                Projection::load_with_bias(
                    cast_if_needed(req(key)?, weight_dtype)?,
                    bias,
                    quantize_on_load,
                )?
            };
            bind(projection, key)
        };
        let load_proj =
            |key: &str, bias: Option<Array>, expected_in_dim: Option<i32>| -> Result<Projection> {
                load_proj_opt(key, bias, expected_in_dim, quant)
            };
        let proj = |key: String, expected_in_dim: Option<i32>| -> Result<Projection> {
            load_proj(&key, None, expected_in_dim)
        };
        let proj_dense_or_stored =
            |key: String, expected_in_dim: Option<i32>| -> Result<Projection> {
                load_proj_opt(&key, None, expected_in_dim, None)
            };
        // Like `proj`, but also loads a sibling `.bias` when present (Qwen2 / Qwen2.5-VL / GLM-4 /
        // ChatGLM3 attention).
        let proj_b = |wkey: String, expected_in_dim: Option<i32>| -> Result<Projection> {
            let base = wkey.strip_suffix(".weight").unwrap_or(&wkey);
            let bkey = format!("{base}.bias");
            let bias = if w.peek(&bkey).is_some() {
                Some(req_weight(bkey)?)
            } else {
                None
            };
            load_proj(&wkey, bias, expected_in_dim)
        };
        // **Gemma-2 / Gemma-3** norms are `(1 + weight)`; fold the +1 into the stored weight so the
        // standard `rms_norm` applies it. (Llama / Qwen3 / Qwen3-VL / Qwen2.5-VL / GLM-4 / ChatGLM3
        // and Gemma 4 norm weights are standard RMSNorm — used verbatim.)
        let glimmer = cfg.architecture == Architecture::Glimmer;
        let glimmer_training = bindings.as_ref().is_some_and(|b| b.is_training());
        if glimmer_training && !glimmer {
            return Err(Error::Config(
                "Glimmer training factors require a Glimmer layer".into(),
            ));
        }
        let norm_offset = cfg.architecture.norm_unit_offset();
        let gemma = cfg.architecture.is_gemma();
        let norm_w = |key: String| -> Result<Array> {
            let t = req_compute(key)?;
            if glimmer {
                Ok(add(t.as_dtype(Dtype::Float32)?, Array::from_f32(1.))?)
            } else if norm_offset {
                Ok(add(&t, &Array::from_f32(1.0).as_dtype(t.dtype())?)?)
            } else {
                Ok(t)
            }
        };
        let lp = |suffix: &str| join(decoder_root, &format!("layers.{i}.{suffix}"));
        let la = cfg.layer_attention(i);
        let kind = cfg
            .gemma4
            .as_ref()
            .map_or(LayerAttentionType::Full, |g| g.layer_type(i));
        let rope_slot = match (&cfg.gemma4, kind) {
            (Some(_), LayerAttentionType::Full) => RopeSlot::Full,
            _ => RopeSlot::Primary,
        };
        let head_dim = la.head_dim;
        let num_kv_heads = la.num_kv_heads;
        let qd = num_heads * head_dim;
        let kvd = num_kv_heads * head_dim;
        let kv_shared = kv_shared_from.is_some_and(|first| i >= first);
        let stores_kv = kv_store_at[kind_slot(kind)] == Some(i);

        // Attention: Multi-head Latent Attention (DeepSeek-V2), ChatGLM3 fused MQA, or standard GQA.
        let attn = if cfg.architecture.is_mla() {
            Attention::Mla(MlaAttention::load(
                w,
                &lp,
                cfg,
                &load_proj,
                &req_compute,
                upcast,
            )?)
        } else if cfg.architecture.is_chatglm3() {
            let qkv = QkvWeights::Fused(proj_b(
                lp("self_attention.query_key_value.weight"),
                Some(cfg.hidden_size),
            )?);
            let o = proj_b(lp("self_attention.dense.weight"), Some(qd))?;
            Attention::Gqa(LlamaAttention {
                qkv,
                glimmer_gate: None,
                glimmer_mode: None,
                glimmer_training: false,
                o,
                q_norm: None,
                k_norm: None,
                v_norm: false,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                eps,
                softcap: None,
                rope_interleaved: cfg.architecture.rope_interleaved(),
                sliding_window: None,
                bidirectional_sliding: false,
                kind,
                stores_kv: false,
                upcast,
            })
        } else {
            // A KV-sharing tail layer (Gemma 4's `num_kv_shared_layers`) projects no keys or
            // values of its own. Using `norm_w` ensures Gemma-3 applies its `(1 + w)` offset on
            // `q_norm` and `k_norm` while Qwen3 / Qwen3-VL / Gemma 4 stay verbatim.
            let q_norm = qk_norm
                .then(|| norm_w(lp("self_attn.q_norm.weight")))
                .transpose()?;
            let k_norm = (qk_norm && !kv_shared)
                .then(|| norm_w(lp("self_attn.k_norm.weight")))
                .transpose()?;
            // A packed `qkv_proj` (Phi-3, dense or MLX-quantized, with optional bias) is split
            // into q/k/v along axis 0; otherwise separate q/k/v projections are loaded.
            let packed = lp("self_attn.qkv_proj.weight");
            let qkv = if w.peek(&packed).is_some() {
                let parts = Projection::load_split_with_stored(
                    w,
                    &packed,
                    &[qd, qd + kvd],
                    weight_dtype,
                    quant,
                    stored_quant,
                    Some(cfg.hidden_size),
                )?;
                let [q, k, v]: [Projection; 3] = parts
                    .try_into()
                    .map_err(|_| Error::Config("expected three QKV projections".into()))?;
                QkvWeights::Separate {
                    q,
                    kv: Some(KvProjection::separate(k, v)),
                }
            } else {
                let q = proj_b(lp("self_attn.q_proj.weight"), Some(cfg.hidden_size))?;
                let kv = if kv_shared {
                    None
                } else {
                    let k = proj_b(lp("self_attn.k_proj.weight"), Some(cfg.hidden_size))?;
                    Some(match la.k_eq_v {
                        true => KvProjection::shared(k),
                        false => KvProjection::separate(
                            k,
                            proj_b(lp("self_attn.v_proj.weight"), Some(cfg.hidden_size))?,
                        ),
                    })
                };
                QkvWeights::Separate { q, kv }
            };
            Attention::Gqa(LlamaAttention {
                qkv,
                glimmer_gate: glimmer
                    .then(|| proj_b(lp("self_attn.gate_proj.weight"), Some(cfg.hidden_size)))
                    .transpose()?
                    .map(Box::new),
                glimmer_mode: self.glimmer_mode,
                glimmer_training,
                o: proj_b(lp("self_attn.o_proj.weight"), Some(qd))?,
                q_norm,
                k_norm,
                v_norm,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                eps,
                softcap: cfg.attn_logit_softcap,
                rope_interleaved: cfg.architecture.rope_interleaved(),
                sliding_window: la.sliding_window,
                bidirectional_sliding: cfg
                    .gemma4
                    .as_ref()
                    .is_some_and(|g| g.bidirectional == Some(BidirectionalAttention::All)),
                kind,
                stores_kv,
                upcast,
            })
        };

        let build_dense_mlp = || -> Result<LlamaMlp> {
            // Dense MLP; Phi-3 fuses gate‖up into one weight, split along axis 0.
            let gate_up = {
                let packed = lp("mlp.gate_up_proj.weight");
                if w.peek(&packed).is_some() {
                    let parts = Projection::load_split_with_stored(
                        w,
                        &packed,
                        &[inter],
                        weight_dtype,
                        quant,
                        stored_quant,
                        Some(cfg.hidden_size),
                    )?;
                    let [gate, up]: [Projection; 2] = parts
                        .try_into()
                        .map_err(|_| Error::Config("expected two gate/up projections".into()))?;
                    GateUp::Separate { gate, up }
                } else {
                    GateUp::Separate {
                        gate: proj(lp("mlp.gate_proj.weight"), Some(cfg.hidden_size))?,
                        up: proj(lp("mlp.up_proj.weight"), Some(cfg.hidden_size))?,
                    }
                }
            };
            let down_in = if cfg
                .gemma4
                .as_ref()
                .is_some_and(|g| g.use_double_wide_mlp && kv_shared)
            {
                inter * 2
            } else {
                inter
            };
            Ok(LlamaMlp {
                // Training needs MLX's products, which have gradients.
                glimmer_mode: self.glimmer_mode.filter(|_| !glimmer_training),
                gate_up,
                down: proj(lp("mlp.down_proj.weight"), Some(down_in))?,
                activation: if glimmer {
                    DenseActivation::SiluFp32
                } else if gemma {
                    DenseActivation::Gelu(cfg.activation_role)
                } else {
                    DenseActivation::Silu
                },
                upcast,
            })
        };

        // Feed-forward: a sparse Mixture-of-Experts bank, Gemma 4 MoE + parallel dense MLP,
        // ChatGLM3 fused SwiGLU, or a dense MLP.
        let moe_layer = cfg.moe.filter(|m| i >= m.first_k_dense_replace);
        let ffn = if let Some(moe) = moe_layer {
            let (mut gate, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
            for e in 0..moe.num_experts {
                let ep = |s: &str| lp(&format!("mlp.experts.{e}.{s}"));
                gate.push(proj(ep("gate_proj.weight"), Some(cfg.hidden_size))?);
                up.push(proj(ep("up_proj.weight"), Some(cfg.hidden_size))?);
                down.push(proj(ep("down_proj.weight"), None)?);
            }
            let shared_stem = if w.peek(&lp("mlp.shared_experts.gate_proj.weight")).is_some() {
                "mlp.shared_experts"
            } else {
                "mlp.shared_expert"
            };
            let shared_gate_key = lp("mlp.shared_expert_gate.weight");
            Ffn::Moe(SparseMoe::new(
                req_compute(lp("mlp.gate.weight"))?, // [num_experts, hidden]
                SwitchLinear::stack(gate)?,
                SwitchLinear::stack(up)?,
                SwitchLinear::stack(down)?,
                SwiGlu {
                    gate: proj(
                        lp(&format!("{shared_stem}.gate_proj.weight")),
                        Some(cfg.hidden_size),
                    )?,
                    up: proj(
                        lp(&format!("{shared_stem}.up_proj.weight")),
                        Some(cfg.hidden_size),
                    )?,
                    down: proj(lp(&format!("{shared_stem}.down_proj.weight")), None)?,
                },
                if w.peek(&shared_gate_key).is_some() {
                    Some(req_compute(shared_gate_key)?) // [1, hidden]
                } else {
                    None
                },
                MoeRouting {
                    experts_per_tok: moe.num_experts_per_tok,
                    norm_topk_prob: moe.norm_topk_prob,
                    routed_scaling_factor: moe.routed_scaling_factor,
                },
            )?)
        } else if let Some(g4_moe) = cfg.gemma4_moe() {
            let e = i32::try_from(g4_moe.num_experts)
                .map_err(|_| Error::Config("gemma4 num_experts exceeds i32".into()))?;
            let mi = g4_moe.moe_intermediate_size;
            let h = cfg.hidden_size;
            let dense = build_dense_mlp()?;
            let post_ff_ln_1 = norm_w(lp("post_feedforward_layernorm_1.weight"))?;
            let pre_ff_ln_2 = norm_w(lp("pre_feedforward_layernorm_2.weight"))?;
            let post_ff_ln_2 = norm_w(lp("post_feedforward_layernorm_2.weight"))?;
            let router_proj = proj_dense_or_stored(lp("router.proj.weight"), Some(h))?;
            let router_scale = req_compute(lp("router.scale"))?;
            let per_expert_scale = req_compute(lp("router.per_expert_scale"))?;
            let gate_up_key = lp("experts.gate_up_proj");
            let gate_up_bank = SwitchLinear::from_bank(
                w,
                &gate_up_key,
                [e, 2 * mi, h],
                weight_dtype,
                quant,
                cfg.tensor_quant(&gate_up_key, stored_quant),
            )?;
            let down_key = lp("experts.down_proj");
            let down_bank = SwitchLinear::from_bank(
                w,
                &down_key,
                [e, h, mi],
                weight_dtype,
                quant,
                cfg.tensor_quant(&down_key, stored_quant),
            )?;
            let moe = Gemma4Moe::new(
                router_proj,
                router_scale,
                per_expert_scale,
                MoeGateUp::Fused(gate_up_bank),
                down_bank,
                h,
                g4_moe.top_k_experts,
                GateUpActivation::GeluApprox(cfg.activation_role),
                upcast,
            )?;
            Ffn::Gemma4Moe(Box::new(Gemma4MoeBlock {
                dense,
                post_ff_ln_1,
                pre_ff_ln_2,
                post_ff_ln_2,
                moe,
            }))
        } else if cfg.architecture.is_chatglm3() {
            let gate_up = GateUp::Fused(proj_b(
                lp("mlp.dense_h_to_4h.weight"),
                Some(cfg.hidden_size),
            )?);
            let down = proj_b(lp("mlp.dense_4h_to_h.weight"), Some(inter))?;
            Ffn::Dense(LlamaMlp {
                glimmer_mode: None,
                gate_up,
                down,
                activation: DenseActivation::Silu,
                upcast,
            })
        } else {
            Ffn::Dense(build_dense_mlp()?)
        };

        // Gemma-2 / Gemma-3 / GLM-4 / Gemma 4 wrap the block in a 4-norm "sandwich" (pre+post for
        // both attn and MLP); Llama / Qwen / ChatGLM3 have only the two pre-norms.
        let (post_attn_key, pre_ff_key, post_ff_key) = match cfg.architecture {
            Architecture::Glm4 => (
                "post_self_attn_layernorm",
                "post_attention_layernorm",
                "post_mlp_layernorm",
            ),
            _ => (
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ),
        };
        let (pre_ff_ln, post_ff_ln) = if cfg.architecture.is_sandwich() {
            (
                Some(norm_w(lp(&format!("{pre_ff_key}.weight")))?),
                Some(norm_w(lp(&format!("{post_ff_key}.weight")))?),
            )
        } else {
            (None, None)
        };

        let scalar_key = lp("layer_scalar");
        let layer_scalar = w
            .peek(&scalar_key)
            .is_some()
            .then(|| req_compute(scalar_key))
            .transpose()?;

        if let Some(layer) = bindings {
            layer.finish()?;
        }
        Ok(LlamaLayer {
            input_ln: norm_w(lp("input_layernorm.weight"))?,
            post_ln: norm_w(lp(&format!("{post_attn_key}.weight")))?,
            pre_ff_ln,
            post_ff_ln,
            attn,
            ffn,
            eps,
            post_eps: if glimmer {
                glimmer::POST_NORM_EPS as f32
            } else {
                eps
            },
            layer_scalar,
            rope_slot,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_blocks_and_groups_take_their_row_choice_from_the_mode() {
        use glimmer::{
            int4::Execution::{W4A16, W4A8},
            source::{Kv, Mode},
        };
        let choice = |mode, cached, shape: &[i32]| {
            row_narrowing(mode, cached, shape) == MaskNarrowing::CausalByRow
        };
        let mut builds = vec![Some(Mode::MlxQ8), Some(Mode::Bf16)];
        for activation in [W4A8, W4A16] {
            for kv in [Kv::Int4, Kv::Bf16] {
                builds.push(Some(Mode::Int4 { activation, kv }));
            }
        }
        for mode in builds {
            for rows in [2, 4, 13] {
                assert!(choice(mode, 1, &[1, rows, 8]));
            }
            for group in [2, 3, 4] {
                assert!(choice(mode, 0, &[group, 1, 8]));
            }
            // An ordinary step, a cold pass and a batched prefill keep their products.
            assert!(!choice(mode, 9, &[1, 1, 8]));
            assert!(!choice(mode, 0, &[1, 2, 8]));
            assert!(!choice(mode, 9, &[2, 2, 8]));
        }
        let nvfp4 = Some(Mode::Nvfp4 { kv: Kv::Bf16 });
        for mode in [None, Some(Mode::CandleQ8W8A16), nvfp4] {
            assert!(!choice(mode, 9, &[1, 2, 8]), "{mode:?}");
            assert!(!choice(mode, 9, &[2, 1, 8]), "{mode:?}");
        }
    }

    /// Every product is a recorder that returns unevaluated zeros.
    #[test]
    fn glimmer_group_products_take_one_row_whatever_the_caller_says() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            use glimmer::source::Mode;
            let unread = Array::ones::<f32>(&[1])?;
            let q8 = glimmer_row_choice::lazy_layer(Mode::MlxQ8)?;
            let bf16 = glimmer_row_choice::lazy_layer(Mode::Bf16)?;
            let int4 = glimmer_row_choice::lazy_layer(Mode::Int4 {
                activation: glimmer::int4::Execution::W4A8,
                kv: glimmer::source::Kv::Int4,
            })?;
            let layers = [&q8, &bf16, &int4].into_iter();
            for (layer, ([b, s], by_row, expected)) in layers.flat_map(|layer| {
                [
                    ([1, 1], false, false),
                    ([1, 2], false, false),
                    ([1, 2], true, true),
                    ([2, 1], false, true),
                    ([3, 1], false, true),
                    ([4, 1], false, true),
                    ([2, 2], false, false),
                ]
                .map(|case| (layer, case))
            }) {
                let (Attention::Gqa(attention), Ffn::Dense(mlp)) = (&layer.attn, &layer.ffn) else {
                    unreachable!()
                };
                let x = Array::zeros::<half::bf16>(&[b, s, 8])?;
                let attended = Array::zeros::<half::bf16>(&[b, 2, s, 4])?;
                let (out, seen) = glimmer_row_choice::record(|| {
                    attention.project_qkv(&x, &unread, &unread, by_row)?;
                    attention.output(&attended, &x, by_row)
                });
                assert_eq!(out?.shape(), [b, s, 8]);
                assert_eq!(seen, [expected; 5], "[{b}, {s}] by_row={by_row}");
                let x = Array::zeros::<half::bf16>(&[b, s, 16])?;
                let (out, seen) =
                    glimmer_row_choice::record(|| mlp.proj_forward(&mlp.down, &x, by_row));
                assert_eq!(out?.shape(), [b, s, 8]);
                assert_eq!(seen, [expected], "[{b}, {s}] by_row={by_row}");
            }
            Ok(())
        })
    }

    /// The products are recorders; the CPU reads a few keys of zeros. The rows of a block decode the
    /// keys of their own steps, so the tiles show whether the packed attention got the choice. A lone
    /// step, a block and a group choose the kernel that reads packed keys in place, a prompt does not.
    #[test]
    fn glimmer_int4_global_attention_takes_the_row_choice_of_its_layer() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let (heads, kv_heads) = (glimmer::NUM_HEADS as i32, glimmer::KV_HEADS as i32);
            let dim = glimmer::HEAD_DIM as i32;
            let layer = glimmer_row_choice::lazy_layer_of(
                glimmer::source::Mode::Int4 {
                    activation: glimmer::int4::Execution::W4A8,
                    kv: glimmer::source::Kv::Int4,
                },
                [heads, kv_heads, dim],
            )?;
            let Attention::Gqa(attention) = &layer.attn else {
                unreachable!()
            };
            let unread = Array::ones::<f32>(&[1])?;
            let x = Array::zeros::<half::bf16>(&[1, 3, 8])?;
            for (narrowing, tiles) in [
                (MaskNarrowing::CausalByRow, vec![0..255, 0..256, 256..257]),
                (MaskNarrowing::Causal, vec![0..256, 256..257]),
            ] {
                crate::primitives::kv_cache::take_in_place();
                let mut cache = ContiguousKvCache::glimmer_int4_windows(vec![None]);
                let prompt = Array::zeros::<half::bf16>(&[1, kv_heads, 254, dim])?;
                cache.append_glimmer_global(0, &prompt, &prompt)?;
                ContiguousKvCache::take_decoded_tiles();
                let (out, _) = glimmer_row_choice::record(|| {
                    attention.forward(
                        &x,
                        &unread,
                        &unread,
                        AttnMask::Causal,
                        narrowing,
                        Some(&mut cache),
                        0,
                        &mut SharedKv::default(),
                    )
                });
                assert_eq!(out?.shape(), x.shape());
                let decoded = ContiguousKvCache::take_decoded_tiles();
                assert_eq!(decoded, tiles, "{narrowing:?}");
                let block = narrowing == MaskNarrowing::CausalByRow;
                assert_eq!(crate::primitives::kv_cache::take_in_place(), [block]);
            }
            let ropes = RopeTables::uniform(unread.clone(), unread.clone());
            for group in 1..=3 {
                let cache = || ContiguousKvCache::glimmer_int4_windows(vec![None]);
                let mut caches: Vec<_> = (0..group).map(|_| cache()).collect();
                let mut caches: Vec<_> = caches.iter_mut().map(|c| c as &mut dyn KvCache).collect();
                let x = Array::zeros::<half::bf16>(&[group, 1, 8])?;
                let (out, _) = glimmer_row_choice::record(|| {
                    layer.forward_per_seq(&x, &ropes, &mut caches, 0)
                });
                assert_eq!(out?.shape(), x.shape());
                let chosen = crate::primitives::kv_cache::take_in_place();
                assert_eq!(chosen, vec![true; group as usize]);
            }
            let mut cache = ContiguousKvCache::glimmer_int4_windows(vec![None]);
            let row = Array::zeros::<half::bf16>(&[1, 1, 8])?;
            for step in 0..2 {
                let (out, _) = glimmer_row_choice::record(|| {
                    attention.forward(
                        &row,
                        &unread,
                        &unread,
                        AttnMask::Causal,
                        MaskNarrowing::Causal,
                        Some(&mut cache),
                        0,
                        &mut SharedKv::default(),
                    )
                });
                assert_eq!(out?.shape(), row.shape());
                let chosen = crate::primitives::kv_cache::take_in_place();
                assert_eq!(chosen, [true], "step {step}");
            }
            Ok(())
        })
    }

    /// The CPU computes two small products of zeros, a step's and a block's. Inside a piece nothing
    /// is computed: the prefill product refuses more rows than a piece can have, which a step's
    /// product would take.
    #[test]
    fn glimmer_q8_packed_products_follow_the_prefill_scope() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let bf = |shape: &[i32]| Array::zeros::<half::bf16>(shape);
            let packed = Projection::Quantized(mlx_layers::QuantizedLinear::from_stored(
                Array::zeros::<u32>(&[8, 128])?,
                bf(&[8, 16])?,
                bf(&[8, 16])?,
                32,
                8,
                None,
                Dtype::Bfloat16,
            )?);
            let q8 = Some(glimmer::source::Mode::MlxQ8);
            let run = |rows: i32, by_row: bool| {
                project(q8, false, &packed, &bf(&[1, rows, 512])?, by_row)
            };
            assert_eq!(run(2, false)?.shape(), [1, 2, 8]);
            assert_eq!(run(2, true)?.shape(), [1, 2, 8]);
            {
                let _piece = PrefillPiece::begin();
                let long = run(mlx_layers::glimmer_q8::VECTOR_ROWS + 1, false);
                assert!(long.unwrap_err().to_string().contains("too long"));
                let block = run(2, true);
                assert!(block.unwrap_err().to_string().contains("inside a prefill"));
            }
            assert!(!PrefillPiece::active());
            Ok(())
        })
    }

    /// A step's submitted layers and the one being built stay inside the scratch that is priced.
    #[test]
    fn int4_steps_submit_few_layers_ahead() {
        use glimmer::{
            int4::Execution::W4A8,
            source::{Kv, Mode},
        };
        let mode = Some(Mode::Int4 {
            activation: W4A8,
            kv: Kv::Int4,
        });
        for (rows, ahead) in [
            (1, 2),
            (13, 2),
            (17, 2),
            (18, 1),
            (25, 1),
            (26, 0),
            (512, 0),
        ] {
            assert_eq!(int4_layers_ahead(mode, rows), Some(ahead), "{rows}");
            let layers = ahead as u64 + 1;
            assert!(ahead == 0 || layers * rows as u64 * INT4_LAYER_ROW <= INT4_SCRATCH);
        }
        for other in [None, Some(Mode::Bf16), Some(Mode::MlxQ8)] {
            assert_eq!(int4_layers_ahead(other, 1), None);
        }
    }

    /// The fixed-order product has no gradient, so a training layer must never take it, not even
    /// for a sequence of one token.
    #[test]
    fn only_bf16_and_int4_glimmer_builds_take_the_fixed_order_product_by_row_count() -> Result<()> {
        use glimmer::{
            int4::Execution::{W4A16, W4A8},
            source::{Kv, Mode},
        };
        let bf16 = Some(Mode::Bf16);
        let int4 = [W4A8, W4A16].map(|activation| {
            let kv = Kv::Int4;
            Some(Mode::Int4 { activation, kv })
        });
        for (by_row, rows, expected) in [
            (false, 1, true),
            (true, 1, true),
            (true, 4, true),
            (false, 4, false),
            (false, 512, false),
        ] {
            for mode in [bf16, int4[0], int4[1]] {
                assert_eq!(takes_fixed_order(mode, by_row, rows), expected);
            }
            for other in [None, Some(Mode::MlxQ8), Some(Mode::CandleQ8W8A16)] {
                assert!(!takes_fixed_order(other, by_row, rows));
            }
        }
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let mut layer = glimmer_row_choice::lazy_layer(Mode::Bf16)?;
            let Attention::Gqa(attention) = &mut layer.attn else {
                unreachable!()
            };
            assert_eq!(attention.product_mode(), bf16);
            attention.glimmer_training = true;
            assert_eq!(attention.product_mode(), None);
            Ok(())
        })
    }

    #[test]
    fn glimmer_block_and_group_heads_project_one_row_at_a_time() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            for [b, s] in [[1, 3], [3, 1]] {
                let h = Array::zeros::<half::bf16>(&[b, s, 8])?;
                for (narrowing, expected) in [
                    (MaskNarrowing::Causal, vec![[b, s]]),
                    (MaskNarrowing::CausalByRow, vec![[1, 1]; 3]),
                ] {
                    let seen = std::cell::RefCell::new(Vec::new());
                    let logits = head_logits(&h, narrowing, |x| {
                        let lead = [x.shape()[0], x.shape()[1]];
                        seen.borrow_mut().push(lead);
                        Ok(Array::zeros::<half::bf16>(&[lead[0], lead[1], 5])?)
                    })?;
                    assert_eq!(logits.shape(), [b, s, 5]);
                    assert_eq!(seen.into_inner(), expected);
                }
            }
            Ok(())
        })
    }

    /// Nothing is computed. Only the fixed-order kernel refuses rows of another type than BF16, so a
    /// refusal shows that it got the head's rows.
    #[test]
    fn glimmer_q8_head_takes_the_fixed_order_product_for_every_row_count() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let model = crate::provider::tests::synthetic_causal_model(8, 1, 2, 1, 4);
            let mut model = glimmer_row_choice::lazy_model(model, glimmer::source::Mode::MlxQ8)?;
            model.lm_head = Some(Projection::Dense {
                weight: Array::zeros::<half::bf16>(&[32, 8])?,
                bias: None,
            });
            for [b, s] in [[1, 1], [1, 2], [1, 13], [3, 1]] {
                let rows = Array::zeros::<half::bf16>(&[b, s, 8])?;
                assert_eq!(model.project_logits(&rows)?.shape(), [b, s, 32]);
                let wide = rows.as_dtype(Dtype::Float32)?;
                let refused = model.project_logits(&wide).unwrap_err().to_string();
                assert!(refused.contains("fixed-order"), "{refused}");
            }
            Ok(())
        })
    }

    /// As above, for the rows of a draft: only an INT4 head takes the fixed-order product.
    #[test]
    fn a_draft_reads_an_int4_head_in_place() -> Result<()> {
        use glimmer::{
            int4::Execution::{W4A16, W4A8},
            source::{Kv, Mode},
        };
        let int4 = |activation| Mode::Int4 {
            activation,
            kv: Kv::Int4,
        };
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            for (mode, fixed) in [
                (int4(W4A8), true),
                (int4(W4A16), true),
                (Mode::Bf16, false),
                (Mode::MlxQ8, false),
            ] {
                let model = crate::provider::tests::synthetic_causal_model(8, 1, 2, 1, 4);
                let mut model = glimmer_row_choice::lazy_model(model, mode)?;
                model.lm_head = Some(Projection::Dense {
                    weight: Array::zeros::<half::bf16>(&[32, 8])?,
                    bias: None,
                });
                for n in [1, 4, 12] {
                    let rows = Array::zeros::<half::bf16>(&[n, 8])?;
                    assert_eq!(model.lm_head_raw(&rows)?.shape(), [n, 32]);
                    let wide = model.lm_head_raw(&rows.as_dtype(Dtype::Float32)?);
                    let refused = wide.is_err_and(|e| e.to_string().contains("fixed-order"));
                    assert_eq!(refused, fixed, "{mode:?}");
                }
            }
            Ok(())
        })
    }

    #[test]
    fn glimmer_vector_rms_follows_the_packed_source() {
        use glimmer::{
            int4::Execution,
            source::{Kv, Mode},
        };
        for width in [glimmer::HEAD_DIM, glimmer::HIDDEN_SIZE] {
            for mode in [
                None,
                Some(Mode::Bf16),
                Some(Mode::CandleQ8W8A16),
                Some(Mode::Nvfp4 { kv: Kv::Bf16 }),
            ] {
                assert!(!glimmer_vector_rms(mode, width, Dtype::Bfloat16, false));
            }
            assert!(glimmer_vector_rms(
                Some(Mode::MlxQ8),
                width,
                Dtype::Bfloat16,
                false
            ));
            for activation in [Execution::W4A8, Execution::W4A16] {
                for kv in [Kv::Int4, Kv::Bf16] {
                    assert!(glimmer_vector_rms(
                        Some(Mode::Int4 { activation, kv }),
                        width,
                        Dtype::Bfloat16,
                        false
                    ));
                }
            }
        }
    }

    #[test]
    fn glimmer_vector_rms_keeps_tiny_and_training_paths() {
        let mode = Some(glimmer::source::Mode::MlxQ8);
        for width in [glimmer::HEAD_DIM, glimmer::HIDDEN_SIZE] {
            assert!(!glimmer_vector_rms(mode, width, Dtype::Bfloat16, true));
            for dtype in [Dtype::Float16, Dtype::Float32] {
                assert!(!glimmer_vector_rms(mode, width, dtype, false));
            }
        }
        for width in [16, 96] {
            assert!(!glimmer_vector_rms(mode, width, Dtype::Bfloat16, false));
        }
    }

    /// sc-24442 AC2: every `CausalLm` fixture emits the same greedy tokens under the new `sdpa`
    /// routing as under the pre-sc-24442 one (8-row tiles for multi-head power-of-2 head dims, one
    /// call otherwise), compared in-process — Llama and Qwen3 (q/k-norm) wiring × every head dim
    /// class (vector-only 96/256, full-kernel 64/80/128, unserved 8/32/72/512) × MHA / GQA 4 / GQA 8
    /// × prompts inside one vector tile, across tiles, and across many tiles.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn greedy_tokens_match_pre_sc24442_sdpa_routing() {
        use crate::primitives::attention::route_override::{
            assert_greedy_matches_pre_sc24442, GreedyComparison,
        };
        use crate::primitives::sampler::{SplitMix64, TokenRng};
        use serde_json::json;
        use std::collections::HashMap;

        const HIDDEN: i32 = 32;
        const VOCAB: i32 = 48;
        const INTER: i32 = 64;
        let mut seen = GreedyComparison::default();
        for (family, qk_norm) in [("llama", false), ("qwen3", true)] {
            for hd in [8, 32, 64, 72, 80, 96, 128, 256, 512] {
                for (nh, nkv) in [(4, 4), (4, 1), (8, 1)] {
                    let mut rng = SplitMix64::new(0x2444_2000 + (hd * 16 + nh + nkv) as u64);
                    let mut randn = |shape: &[i32]| {
                        let n: i32 = shape.iter().product();
                        let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
                        Array::from_slice(&data, shape)
                    };
                    let ones = |d: i32| Array::ones::<f32>(&[d]).unwrap();
                    let mut m = HashMap::new();
                    m.insert("model.embed_tokens.weight".into(), randn(&[VOCAB, HIDDEN]));
                    m.insert("model.norm.weight".into(), ones(HIDDEN));
                    m.insert("lm_head.weight".into(), randn(&[VOCAB, HIDDEN]));
                    for i in 0..2 {
                        let p = |s: &str| format!("model.layers.{i}.{s}");
                        m.insert(p("input_layernorm.weight"), ones(HIDDEN));
                        m.insert(p("post_attention_layernorm.weight"), ones(HIDDEN));
                        m.insert(p("self_attn.q_proj.weight"), randn(&[nh * hd, HIDDEN]));
                        m.insert(p("self_attn.k_proj.weight"), randn(&[nkv * hd, HIDDEN]));
                        m.insert(p("self_attn.v_proj.weight"), randn(&[nkv * hd, HIDDEN]));
                        m.insert(p("self_attn.o_proj.weight"), randn(&[HIDDEN, nh * hd]));
                        if qk_norm {
                            m.insert(p("self_attn.q_norm.weight"), randn(&[hd]));
                            m.insert(p("self_attn.k_norm.weight"), randn(&[hd]));
                        }
                        m.insert(p("mlp.gate_proj.weight"), randn(&[INTER, HIDDEN]));
                        m.insert(p("mlp.up_proj.weight"), randn(&[INTER, HIDDEN]));
                        m.insert(p("mlp.down_proj.weight"), randn(&[HIDDEN, INTER]));
                    }
                    let arch = if qk_norm {
                        "Qwen3ForCausalLM"
                    } else {
                        "LlamaForCausalLM"
                    };
                    let cfg = ModelConfig::from_json(&json!({
                        "architectures": [arch], "model_type": family,
                        "hidden_size": HIDDEN, "intermediate_size": INTER, "num_hidden_layers": 2,
                        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
                        "vocab_size": VOCAB, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
                        "tie_word_embeddings": false
                    }))
                    .unwrap();
                    let model = CausalLm::from_weights(&Weights::from_map(m), "", cfg).unwrap();
                    for prompt_len in [5, 20, 70] {
                        let prompt: Vec<i32> =
                            (0..prompt_len).map(|i| (i * 7 + 3) % VOCAB).collect();
                        seen += assert_greedy_matches_pre_sc24442(
                            &format!("{family} hd {hd} {nh}/{nkv} prompt {prompt_len}"),
                            &prompt,
                            6,
                            || model.new_cache(),
                            |ids, cache, offset| model.decode_logits(ids, cache, offset).unwrap(),
                        );
                    }
                }
            }
        }
        assert!(
            seen.differing_calls > 0,
            "no fixture exercised a routing change"
        );
        assert!(
            seen.compared_steps > seen.tie_steps,
            "most greedy steps must be decisive enough to compare: {seen:?}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::llama::tests::greedy_tokens_match_pre_sc24442_sdpa_routing");
    }

    /// sc-24446 parity gate for the Gemma decoders' GeGLU in the activation dtype: Gemma 2 on a
    /// random BF16 fixture (soft-capped attention and logits, sandwich norms, `1 + w`) and Gemma 4
    /// on the decoder-golden fixture (sliding / full alternation, layer scalars, k = v), each held
    /// to the gate's logit budget and greedy-margin rule against its own `f32` path
    /// ([`crate::primitives::activation::parity`]).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn gemma_geglu_activation_dtype_parity() {
        use crate::primitives::activation::parity::{assert_geglu_parity, random_bf16};
        use serde_json::json;
        // Gemma 2.
        let (v, h, inter, layers, heads, kv, hd) = (64, 64, 128, 2, 4, 2, 16);
        let mut shapes: Vec<(String, Vec<i32>)> = vec![
            ("model.embed_tokens.weight".into(), vec![v, h]),
            ("model.norm.weight".into(), vec![h]),
        ];
        for i in 0..layers {
            let l = |s: &str| format!("model.layers.{i}.{s}");
            for (key, shape) in [
                ("input_layernorm.weight", vec![h]),
                ("post_attention_layernorm.weight", vec![h]),
                ("pre_feedforward_layernorm.weight", vec![h]),
                ("post_feedforward_layernorm.weight", vec![h]),
                ("self_attn.q_proj.weight", vec![heads * hd, h]),
                ("self_attn.k_proj.weight", vec![kv * hd, h]),
                ("self_attn.v_proj.weight", vec![kv * hd, h]),
                ("self_attn.o_proj.weight", vec![h, heads * hd]),
                ("mlp.gate_proj.weight", vec![inter, h]),
                ("mlp.up_proj.weight", vec![inter, h]),
                ("mlp.down_proj.weight", vec![h, inter]),
            ] {
                shapes.push((l(key), shape));
            }
        }
        let cfg = ModelConfig::from_json(&json!({
            "architectures": ["Gemma2ForCausalLM"], "model_type": "gemma2",
            "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd,
            "vocab_size": v, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
            "query_pre_attn_scalar": hd, "sliding_window": 4096,
            "max_position_embeddings": 8192
        }))
        .unwrap();
        let gemma2 = CausalLm::from_weights(
            &Weights::from_map(random_bf16(&shapes, 0x2444_6603)),
            "",
            cfg,
        )
        .unwrap();
        let report = assert_geglu_parity("gemma2", &gemma2, &[3, 17, 5, 40, 9], 16);
        eprintln!("gemma2 GeGLU parity: {report:?}");

        // Gemma 4, on the decoder-golden fixture.
        let g: serde_json::Value = serde_json::from_str(include_str!(
            "../../../testdata/gemma4/gemma4_decoder_goldens.json"
        ))
        .unwrap();
        let floats = |v: &serde_json::Value| -> Vec<f32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let mut map = std::collections::HashMap::new();
        for (key, entry) in g["weights"].as_object().unwrap() {
            let shape: Vec<i32> = floats(&entry["shape"]).iter().map(|&x| x as i32).collect();
            map.insert(
                key.clone(),
                Array::from_slice(&floats(&entry["data"]), &shape),
            );
        }
        let cfg = ModelConfig::from_json(&g["config"]).unwrap();
        let gemma4 = CausalLm::from_weights(&Weights::from_map(map), "", cfg).unwrap();
        let prompt: Vec<i32> = floats(&g["prompt"]).iter().map(|&x| x as i32).collect();
        let report = assert_geglu_parity("gemma4", &gemma4, &prompt, 16);
        eprintln!("gemma4 GeGLU parity: {report:?}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::llama::tests::gemma_geglu_activation_dtype_parity");
    }

    #[test]
    fn join_handles_empty_prefix() {
        assert_eq!(join("", "model.norm.weight"), "model.norm.weight");
        assert_eq!(
            join("language_model", "model.norm.weight"),
            "language_model.model.norm.weight"
        );
    }

    #[test]
    fn gemma4_bidirectional_all_refuses_causal_entrypoints_and_allows_bidirectional_taps() {
        let cfg = ModelConfig::from_json(&serde_json::json!({
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "global_head_dim": 16,
                "num_global_key_value_heads": 1,
                "vocab_size": 64,
                "max_position_embeddings": 128,
                "sliding_window": 16,
                "use_bidirectional_attention": "all"
            }
        }))
        .unwrap();

        assert!(matches!(
            check_causal_entrypoint_for_config(&cfg, "decode_logits"),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            validate_tap_mask(&cfg, TapMaskMode::Causal, AttnMask::Causal),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            validate_tap_mask(&cfg, TapMaskMode::Explicit, AttnMask::Causal),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            validate_tap_mask(
                &cfg,
                TapMaskMode::Explicit,
                AttnMask::SlidingCausal { window: 4 }
            ),
            Err(Error::Unsupported(_))
        ));
        assert!(validate_tap_mask(&cfg, TapMaskMode::Bidirectional, AttnMask::None).is_ok());
        assert!(validate_tap_mask(&cfg, TapMaskMode::Explicit, AttnMask::None).is_ok());

        let dummy_mask = Array::from_slice(&[0.0f32; 4], &[1, 1, 2, 2]);
        assert!(matches!(
            validate_tap_mask(
                &cfg,
                TapMaskMode::CausalWithPadding,
                AttnMask::Additive(&dummy_mask)
            ),
            Err(Error::Unsupported(_))
        ));
        assert!(validate_tap_mask(
            &cfg,
            TapMaskMode::BidirectionalWithPadding,
            AttnMask::Additive(&dummy_mask)
        )
        .is_ok());
        assert!(
            validate_tap_mask(&cfg, TapMaskMode::Explicit, AttnMask::Additive(&dummy_mask)).is_ok()
        );
    }

    #[test]
    fn resolve_mlx_dtypes_preserves_compact_weights_for_f32_compute() {
        assert_eq!(
            resolve_mlx_dtypes(ComputePrecision::Default),
            (Dtype::Bfloat16, Dtype::Bfloat16)
        );
        assert_eq!(
            resolve_mlx_dtypes(ComputePrecision::F32),
            (Dtype::Bfloat16, Dtype::Float32)
        );
        assert_eq!(
            resolve_mlx_dtypes(ComputePrecision::BF16),
            (Dtype::Bfloat16, Dtype::Bfloat16)
        );
        assert_eq!(
            resolve_mlx_dtypes(ComputePrecision::F16),
            (Dtype::Float16, Dtype::Float16)
        );
    }

    #[test]
    fn checkpoint_layout_resolves_gemma3_qwen25vl_and_chatglm3() {
        let gemma3_cfg = ModelConfig::from_json(&serde_json::json!({
            "model_type": "gemma3",
            "text_config": {
                "model_type": "gemma3_text",
                "hidden_size": 3840,
                "intermediate_size": 15360,
                "num_hidden_layers": 48,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 256,
                "vocab_size": 262208
            }
        }))
        .unwrap();
        let lm_nested = resolve_checkpoint_layout_from_keys(
            |k| {
                k == "language_model.model.embed_tokens.weight"
                    || k == "language_model.lm_head.weight"
            },
            "",
            &gemma3_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(lm_nested.layers_root, "language_model.model");
        assert_eq!(
            lm_nested.embed_key,
            "language_model.model.embed_tokens.weight"
        );
        assert_eq!(lm_nested.head_key, "language_model.lm_head.weight");

        let model_lm = resolve_checkpoint_layout_from_keys(
            |k| k == "model.language_model.embed_tokens.weight",
            "",
            &gemma3_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(model_lm.layers_root, "model.language_model");

        let flat_gemma3 = resolve_checkpoint_layout_from_keys(
            |k| k == "model.embed_tokens.weight",
            "",
            &gemma3_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(flat_gemma3.layers_root, "model");

        let qwen25_cfg = ModelConfig::from_json(&serde_json::json!({
            "model_type": "qwen2_5_vl",
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_hidden_layers": 28,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "vocab_size": 152064
        }))
        .unwrap();
        let q25_flat = resolve_checkpoint_layout_from_keys(
            |k| k == "model.embed_tokens.weight",
            "",
            &qwen25_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(q25_flat.layers_root, "model");
        let q25_nested = resolve_checkpoint_layout_from_keys(
            |k| k == "model.language_model.embed_tokens.weight",
            "",
            &qwen25_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(q25_nested.layers_root, "model.language_model");

        let glm3_cfg = ModelConfig::from_json(&serde_json::json!({
            "model_type": "chatglm",
            "architectures": ["ChatGLMModel"],
            "hidden_size": 4096,
            "ffn_hidden_size": 13696,
            "num_layers": 28,
            "num_attention_heads": 32,
            "multi_query_group_num": 2,
            "padded_vocab_size": 65024
        }))
        .unwrap();
        let glm3_tf = resolve_checkpoint_layout_from_keys(
            |k| k == "transformer.embedding.word_embeddings.weight",
            "",
            &glm3_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(
            glm3_tf.embed_key,
            "transformer.embedding.word_embeddings.weight"
        );
        assert_eq!(glm3_tf.layers_root, "transformer.encoder");
        assert_eq!(
            glm3_tf.final_norm_key,
            "transformer.encoder.final_layernorm.weight"
        );
        assert!(glm3_tf.final_norm_optional);

        let glm3_root = resolve_checkpoint_layout_from_keys(
            |k| k == "embedding.word_embeddings.weight",
            "",
            &glm3_cfg,
            &EncoderLoadOptions::full(),
        );
        assert_eq!(glm3_root.embed_key, "embedding.word_embeddings.weight");
        assert_eq!(glm3_root.layers_root, "encoder");
        assert_eq!(glm3_root.final_norm_key, "encoder.final_layernorm.weight");
    }

    #[test]
    fn with_rope_dtype_overrides_rope_tables_and_updates_fingerprint() {
        let cfg = ModelConfig::from_json(&serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 16,
            "intermediate_size": 48,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": false
        }))
        .unwrap();
        let mut map = HashMap::new();
        let bf16 = |shape: &[i32]| {
            Array::zeros::<f32>(shape)
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap()
        };
        map.insert("model.embed_tokens.weight".into(), bf16(&[32, 16]));
        map.insert("model.norm.weight".into(), bf16(&[16]));
        map.insert("model.layers.0.input_layernorm.weight".into(), bf16(&[16]));
        map.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            bf16(&[16]),
        );
        map.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            bf16(&[32, 16]),
        );
        map.insert(
            "model.layers.0.self_attn.k_proj.weight".into(),
            bf16(&[16, 16]),
        );
        map.insert(
            "model.layers.0.self_attn.v_proj.weight".into(),
            bf16(&[16, 16]),
        );
        map.insert(
            "model.layers.0.self_attn.o_proj.weight".into(),
            bf16(&[16, 32]),
        );
        map.insert("model.layers.0.self_attn.q_norm.weight".into(), bf16(&[8]));
        map.insert("model.layers.0.self_attn.k_norm.weight".into(), bf16(&[8]));
        map.insert(
            "model.layers.0.mlp.gate_proj.weight".into(),
            bf16(&[48, 16]),
        );
        map.insert("model.layers.0.mlp.up_proj.weight".into(), bf16(&[48, 16]));
        map.insert(
            "model.layers.0.mlp.down_proj.weight".into(),
            bf16(&[16, 48]),
        );
        let w = Weights::from_map(map);
        let opts = EncoderLoadOptions::encoder_only();

        let default_lm = CausalLm::build_lazy_with_dtypes(
            &w,
            "",
            cfg.clone(),
            None,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            &opts,
        )
        .unwrap();
        assert_eq!(default_lm.compute_dtype(), Dtype::Bfloat16);
        assert_eq!(default_lm.rope_dtype(), Dtype::Bfloat16);
        let (c_bf16, s_bf16) = default_lm.rope_tables_seq(4, 0).unwrap();
        assert_eq!(c_bf16.dtype(), Dtype::Bfloat16);
        assert_eq!(s_bf16.dtype(), Dtype::Bfloat16);
        assert_eq!(c_bf16.shape(), &[1, 4, 8]);
        let default_fp = default_lm.cache_fingerprint();

        let f32_rope_lm = default_lm.with_rope_dtype(Dtype::Float32).unwrap();
        assert_eq!(f32_rope_lm.compute_dtype(), Dtype::Bfloat16);
        assert_eq!(f32_rope_lm.rope_dtype(), Dtype::Float32);
        let (c_f32, s_f32) = f32_rope_lm.rope_tables_seq(4, 0).unwrap();
        assert_eq!(c_f32.dtype(), Dtype::Float32);
        assert_eq!(s_f32.dtype(), Dtype::Float32);
        assert_eq!(c_f32.shape(), &[1, 4, 8]);
        assert_ne!(
            f32_rope_lm.cache_fingerprint(),
            default_fp,
            "overriding rope_dtype must distinguish cache fingerprints"
        );

        let hidden = Array::zeros::<f32>(&[1, 4, 16]).unwrap();
        assert!(matches!(
            f32_rope_lm.forward_layer_stateless(99, &hidden, &c_f32, &s_f32, AttnMask::Causal),
            Err(Error::Config(_))
        ));
        let bad_sin = Array::zeros::<f32>(&[1, 3, 8]).unwrap();
        assert!(matches!(
            f32_rope_lm.forward_layer_stateless(0, &hidden, &c_f32, &bad_sin, AttnMask::Causal),
            Err(Error::Msg(_))
        ));
        assert!(matches!(
            f32_rope_lm.with_rope_dtype(Dtype::Int32),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn gemma4_vision_block_ids_assigns_separate_spans() {
        // Text-only returns None.
        assert!(gemma4_vision_block_ids(&[2, 10, 11], Some(250), Some(252)).is_none());

        // BOI (249), 2x image (250), EOI (251), text (40), BOI (249), 2x video (252), EOI (251)
        let ids = [2, 249, 250, 250, 251, 40, 249, 252, 252, 251, 41];
        let blocks = gemma4_vision_block_ids(&ids, Some(250), Some(252)).unwrap();
        assert_eq!(blocks, vec![-1, -1, 0, 0, -1, -1, -1, 1, 1, -1, -1]);
    }
}

#[cfg(test)]
#[path = "llama/precision_tests.rs"]
mod precision_tests;
