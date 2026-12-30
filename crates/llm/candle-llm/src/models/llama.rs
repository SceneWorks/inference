//! Generic Llama-family causal decoder, config-dispatched across architectures (Llama / Mistral,
//! Qwen3, Phi-3, Qwen2-MoE, Gemma-2, GLM-4, DeepSeek-V2, Gemma 4).
//!
//! The Candle port of `mlx-llm`'s `CausalLm`, modelled alongside `candle-gen-sensenova`'s
//! hand-rolled Qwen3 stack. One block shape covers the family: self-attention is either grouped-query
//! attention (with optional per-head q/k RMSNorm for Qwen3) or Multi-head Latent Attention (DeepSeek's
//! low-rank KV path); the FFN is a dense gated MLP or a sparse Mixture-of-Experts bank; norms are the
//! Llama pre-norm or the Gemma-2/GLM-4 4-norm sandwich. Projections are held behind [`Projection`] so
//! a model can be quantized on load. The forward is `&self`; the KV cache is the only mutable state,
//! threaded in as `&mut dyn KvCache`.
//!
//! Shapes are batch-capable (`[batch, seq, …]`). `head_dim` is taken from config and may differ from
//! `hidden_size / num_heads` (e.g. Qwen3-0.6B: hidden 1024, 16 heads, head_dim 128). Compute runs in
//! the device's [`compute_dtype`] (bf16 on GPU, f32 on CPU).
//!
//! # Per-layer-type attention (Gemma 4)
//!
//! Every architecture before Gemma 4 is *uniform*: one head dim, one KV-head count, one RoPE
//! schedule, one mask, for the whole stack. Gemma 4 is not — its `layer_types` alternates
//! `sliding_attention` and `full_attention` layers that disagree on all four (sc-18761). The block
//! therefore reads [`ModelConfig::layer_attention`] **per layer** rather than the scalar
//! `head_dim` / `num_kv_heads` / `rope_theta` triple, and the model carries one RoPE per layer
//! *type* ([`RopeTables`]). A uniform architecture resolves every layer to the same descriptor built
//! from exactly the scalars it read before, so nothing about its forward changes.
//!
//! The Gemma 4 deltas the block itself implements: the sliding-window mask on `sliding_attention`
//! layers, the `attention_k_eq_v` shared key/value projection ([`KvProjection`]) on
//! `full_attention` layers, and the **scale-free** per-head value norm applied to the raw
//! projection output on every layer.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_layers::attention::MASK_NEG;
use candle_layers::quant::QEmbedding;
use core_llm::{
    CancelFlag, ComputePrecision, EncoderLoadOptions, TapCombine, TapMaskMode, TapPolicy, TapSlot,
};

use crate::config::{
    Architecture, BidirectionalAttention, LayerAttentionType, LayerRope, ModelConfig,
};
use crate::decode::step::{
    LogitsScope, StepModel, StepOutput, StepRequest, TreeOutput, TreeVerify,
};
use crate::device::compute_dtype;
use crate::error::{Error, Result};
use crate::models::deepstack::{self, add_visual_features, MropePositions};
use crate::models::gemma4_assistant::{gemma4_shared_kv_donor_layers, Gemma4SharedKv};
use crate::primitives::attention::{
    sdpa, sdpa_gqa, sdpa_gqa_causal, sliding_bidirectional_mask, AttnFormulation, AttnMask,
};
use crate::primitives::decode_cache::DecodeCache;
use crate::primitives::device_positions::{DevicePositions, DeviceRope, MAX_DEVICE_STEP_TOKENS};
use crate::primitives::kv_cache::{KvCache, KvCacheKind};
#[cfg(test)]
use crate::primitives::moe::Gemma4MoeTrace;
use crate::primitives::moe::{ExpertBank, Gemma4Moe, MoeRouting, SparseMoe, SwiGlu};
use crate::primitives::nn::{embed, gelu, rms_norm_residual, soft_cap, swiglu, swiglu_round_once};
use crate::primitives::paged_kv_cache::ThroughputGather;
use crate::primitives::projection::{
    infer_mlx_affine_geometry, KvProjection, Products, Projection, ProjectionFormat, QuantSpec,
    QuantizedMode, WeightCensus,
};
use crate::primitives::quant::{from_ggml_block_tensor, is_ggml_block_tensor};
use crate::primitives::rope::{apply_glimmer_rope, apply_rope, rms_norm_rope, Rope};
use crate::primitives::step_kv_cache::{
    GlimmerPackedKv, KvLayout, LayerKvShape, StepKvCache, PROMPT_KV_TILE,
};
use crate::primitives::{repeat_kv, ContiguousKvCache, PagedKvCache, StoredKv, Weights};
use candle_layers::attention::HeldColumns;

use crate::primitives::nn::{rms_norm, rms_norm_unscaled};
mod glimmer_rms;
mod glimmer_sigmoid;
#[cfg(not(all(test, feature = "model-inference-proof")))]
use glimmer_rms::{apply as glimmer_norm, apply as glimmer_unscaled};
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_components;
#[cfg(all(test, feature = "model-inference-proof"))]
use glimmer_components::{rms_norm as glimmer_norm, rms_norm_unscaled as glimmer_unscaled};
mod glimmer_lora;
pub mod glimmer_training;
use core_llm::adapter::glimmer::Projection as GlimmerProjection;
use core_llm::glimmer::{
    self as glimmer,
    source::{Kv as GlimmerKv, Mode as GlimmerMode},
};

/// One prefill tile and the longest rollback that a local KV backing admits.
pub(crate) const GLIMMER_BLOCK: usize = candle_layers::attention::EAGER_ATTN_QUERY_CHUNK_SIZE;

// The causal continuation of a populated cache: one-token decoding, GraphRunner's
// eager verifier and accepted-prefix replay. Prompt tiles keep their own entry
// points; an explicit padded or vision mask is never a continuation.
fn glimmer_continuation(
    architecture: Architecture,
    cached: i32,
    prefill: bool,
    rows: usize,
) -> bool {
    architecture == Architecture::Glimmer
        && cached > 0
        && !prefill
        && (1..=GLIMMER_BLOCK).contains(&rows)
}

// The cache returned by a local layer is the chronological retained suffix of
// the provisional block. Even after ring wrap or a rejected prior block, only
// W legal keys may influence the singleton products. Full/packed global layers
// must still expose the whole prefix. Derive each row's absolute interval first
// and translate into the retained view; fail if any legal predecessor was lost.
fn glimmer_verify_keys(
    base: usize,
    rows: usize,
    retained: usize,
    row: usize,
    window: Option<usize>,
) -> Result<std::ops::Range<usize>> {
    let end = base
        .checked_add(rows)
        .ok_or_else(|| Error::Msg("Glimmer verification position overflow".into()))?;
    let first = end
        .checked_sub(retained)
        .ok_or_else(|| Error::Msg("invalid Glimmer retained cache extent".into()))?;
    if row >= rows || window == Some(0) {
        return Err(Error::Msg(
            "invalid Glimmer verification query geometry".into(),
        ));
    }
    let query_end = base + row + 1;
    let query_first = window.map_or(0, |w| query_end.saturating_sub(w));
    if query_first < first {
        return Err(Error::Msg(
            "Glimmer verification cache omitted legal predecessors".into(),
        ));
    }
    Ok(query_first - first..query_end - first)
}

// cuBLAS picks a kernel, and with it a rounding order, from the row count of a
// GEMM, so a block verified that way does not repeat one-token decoding. Every
// mode therefore runs every continuation, one token, a block or one token of each
// sequence of a wave, through products and an attention whose rows cannot affect each
// other's bits. Prompts keep their own products, so each sequence of a wave prefills
// alone, with the row counts of its single request (`decode::batch::PrefilledWave`).
//
// The W4A4 products of NVFP4 are the exception to "by construction". They run in cuBLASLt, whose
// order is not ours to fix. Their launches always have 16 rows, padded with zeros, and a row kept
// its bits at each of the 16 places beside any neighbours in the GPU probe (`tile_positions` all
// zero, run 51650171823). That is a measurement of one cuBLASLt version, not a proof for others.
fn glimmer_products() -> Products {
    // The arithmetic diagnostics read and replace the ordinary products and attention.
    #[cfg(feature = "model-inference-proof")]
    if candle_layers::attention::gqa_diagnostic::active()
        || candle_layers::attention::glimmer_q4_proof::active()
        || candle_layers::glimmer_int4::w4a16_proof::active()
    {
        return Products::Ordinary;
    }
    Products::FixedOrder
}

/// How a Glimmer continuation multiplies its weights and which keys it may see.
#[derive(Clone, Copy)]
struct GlimmerStep<'a> {
    products: Products,
    /// `[batch]` cache columns of left padding before each sequence of a wave.
    /// Only fixed-order attention takes it.
    pads: Option<&'a Tensor>,
}

/// Most queries, over all sequences, one fixed-order attention launch serves. It bounds
/// the launch's workspace; a query's bits do not depend on it.
const GLIMMER_ATTENTION_ROWS: usize = candle_quant_kernels::block_gemv::MAX_ROWS;

/// How many sequences with `rows` queries each share an attention launch.
fn glimmer_attention_sequences(rows: usize) -> usize {
    (GLIMMER_ATTENTION_ROWS / rows).max(1)
}

/// The first cache column of each attention launch over `rows` queries from `base` on.
fn glimmer_attention_starts(base: usize, rows: usize, device: &Device) -> Result<Tensor> {
    let starts = (base..base + rows)
        .step_by(GLIMMER_ATTENTION_ROWS)
        .map(|at| {
            u32::try_from(at).map_err(|_| Error::Msg("Glimmer decode position overflow".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::new(starts, device)?)
}

fn dense_tensor(
    w: &Weights,
    key: &str,
    dtype: DType,
    target_device: Option<&Device>,
) -> Result<Tensor> {
    let dtype = w.parameter_dtype(key, dtype);
    if let Some(dense) = w.encoded_dense(key, dtype, target_device)? {
        return Ok(dense);
    }
    let source = w.require(key)?;
    if source.dtype() == DType::U8 && source.rank() >= 3 {
        return Err(Error::Config(format!(
            "stored GGML block tensor `{key}` cannot be interpreted as a dense weight; only a \
             separate layer projection may be stored quantized"
        )));
    }
    if source.dtype() == DType::U32 {
        return Err(Error::Config(format!(
            "packed U32 tensor `{key}` cannot be interpreted as a dense weight; its affine .scales/.biases sidecars are missing or this packed layout is unsupported"
        )));
    }
    let target = target_device.unwrap_or_else(|| source.device());
    Ok(source.to_device(target)?.to_dtype(dtype)?)
}

/// Whether a [`CausalLm`] load stores the decoder-layer tensor `suffix` (its key after
/// `{decoder_root}.layers.{i}.`, see [`split_layer_key`](super::split_layer_key)) in a requested
/// projection format rather than dense: the attention projections (q/k/v/o, Phi-3's fused
/// `qkv_proj`, MLA's low-rank q/kv), the MLP projections (and Phi-3's fused `gate_up_proj`) and
/// every MoE expert / shared-expert projection. Norms, MoE routers and the shared-expert gate stay
/// dense; the LM head is a projection only under NVFP4 (see `from_weights_format`).
///
/// This is the rule load admission prices the quantized copy by (sc-24140). Every loader site
/// that quantizes a layer tensor debug-asserts it, so the pricing and the loader cannot drift
/// apart unnoticed.
pub(crate) fn quantizes_layer_tensor(suffix: &str) -> bool {
    const PROJECTIONS: [&str; 26] = [
        "self_attn.gate_proj.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.qkv_proj.weight",
        "self_attn.q_a_proj.weight",
        "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_b_proj.weight",
        "self_attention.query_key_value.weight",
        "self_attention.dense.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "mlp.gate_up_proj.weight",
        "mlp.dense_h_to_4h.weight",
        "mlp.dense_4h_to_h.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_experts.gate_proj.weight",
        "mlp.shared_experts.up_proj.weight",
        "mlp.shared_experts.down_proj.weight",
        "experts.gate_up_proj",
        "experts.down_proj",
    ];
    if PROJECTIONS.contains(&suffix) {
        return true;
    }
    // `mlp.experts.{e}.{gate,up,down}_proj.weight` or Gemma 4 `experts.{e}.{gate,up,down}_proj.weight`
    suffix
        .strip_prefix("mlp.experts.")
        .or_else(|| suffix.strip_prefix("experts."))
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(expert, projection)| {
            expert.parse::<usize>().is_ok()
                && matches!(
                    projection,
                    "gate_proj.weight" | "up_proj.weight" | "down_proj.weight"
                )
        })
}

/// The debug half of [`quantizes_layer_tensor`]'s contract: a layer tensor the loader stores in a
/// requested `format` must be one admission priced. The head is no layer tensor: admission prices
/// it by [`head_source_key`].
fn debug_assert_priced(key: &str, format: Option<&ProjectionFormat>) {
    debug_assert!(
        format.is_none()
            || super::split_layer_key(key)
                .is_none_or(|(_, _, suffix)| quantizes_layer_tensor(suffix)),
        "`{key}` is quantized on load but `quantizes_layer_tensor` does not price it"
    );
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
                "lm_head.weight".to_owned()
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
            || gemma4_nested
            || cfg.architecture == Architecture::Glimmer;
        let root = if vlm_nested {
            "model.language_model".to_string()
        } else {
            join(prefix, "model")
        };
        let head = if vlm_nested {
            "lm_head.weight".to_owned()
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

/// The root the decoder's layer keys hang off (`{root}.layers.{i}.…`) — shared by the loader
/// and load admission (sc-24140).
pub(crate) fn decoder_root(
    cfg: &ModelConfig,
    prefix: &str,
    has_key: impl Fn(&str) -> bool,
) -> String {
    resolve_checkpoint_layout_from_keys(has_key, prefix, cfg, &EncoderLoadOptions::full())
        .layers_root
}

/// The checkpoint tensor a full load builds the embedding from — by the loader's own layout, for
/// load admission.
pub(crate) fn embed_source_key(cfg: &ModelConfig, has_key: impl Fn(&str) -> bool) -> String {
    resolve_checkpoint_layout_from_keys(has_key, "", cfg, &EncoderLoadOptions::full()).embed_key
}

/// The checkpoint tensor a full load builds the LM head from — the embedding under a tied head —
/// by the loader's own layout, for load admission.
pub(crate) fn head_source_key(cfg: &ModelConfig, has_key: impl Fn(&str) -> bool) -> String {
    let layout = resolve_checkpoint_layout_from_keys(has_key, "", cfg, &EncoderLoadOptions::full());
    if cfg.tie_word_embeddings {
        layout.embed_key
    } else {
        layout.head_key
    }
}

/// Resolve `(weight_dtype, compute_dtype)` from `base_dtype` and [`ComputePrecision`].
///
/// `ComputePrecision::F32` preserves compact `base_dtype` weights (e.g. BF16 on GPU) and runs
/// activations, norms, RoPE, and SDPA in F32 with per-matmul projection upcasting
/// (`Projection::forward_upcast`).
fn resolve_candle_dtypes(base_dtype: DType, precision: ComputePrecision) -> (DType, DType) {
    match precision {
        ComputePrecision::Default => (base_dtype, base_dtype),
        ComputePrecision::F32 => (base_dtype, DType::F32),
        ComputePrecision::BF16 => (DType::BF16, DType::BF16),
        ComputePrecision::F16 => (DType::F16, DType::F16),
    }
}

/// Whether a [`CausalLm`] load of a snapshot with this config stores the checkpoint tensor `key`
/// in a requested projection format: a [`quantizes_layer_tensor`] suffix of a layer the loader
/// builds (`layer < num_layers`) under the snapshot's [`decoder_root`] `root`. The one rule both
/// load admission prices the quantized copy by and the snapshot preparer stores GGML blocks for
/// (sc-19375), so a prepared tier never stores a tensor admission does not price, or the loader
/// does not read as a projection.
pub(crate) fn loads_quantized(cfg: &ModelConfig, root: &str, key: &str) -> bool {
    super::split_layer_key(key).is_some_and(|(key_root, layer, suffix)| {
        key_root == root && layer < cfg.num_layers && quantizes_layer_tensor(suffix)
    })
}

/// The device a projection read from `source` is built on: the load's target, else where the
/// source lives — except a stored GGML block tensor (sc-19375) or host-staged MLX affine triple,
/// which stay on the host until repacked once as a `QTensor` directly onto `w.device()`.
fn load_target<'a>(
    w: &'a Weights,
    source: &'a Tensor,
    scales_key: &str,
    target: Option<&'a Device>,
) -> &'a Device {
    target.unwrap_or_else(|| {
        if source.device().is_cpu() && (is_ggml_block_tensor(source) || w.contains(scales_key)) {
            w.device()
        } else {
            source.device()
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn projection_from_weights(
    w: &Weights,
    wkey: &str,
    with_bias: bool,
    dtype: DType,
    format: Option<&ProjectionFormat>,
    quant_mode: QuantizedMode,
    expected_in_dim: Option<usize>,
    target_device: Option<&Device>,
) -> Result<Projection> {
    debug_assert_priced(wkey, format);
    let stem = wkey.strip_suffix(".weight").unwrap_or(wkey);
    let scales_key = format!("{stem}.scales");
    let target = match w.plain(wkey)? {
        Some(t) => load_target(w, t, &scales_key, target_device),
        None => target_device.unwrap_or(w.tensor_device(wkey)?),
    };
    let bias = if with_bias {
        let bias_key = format!("{stem}.bias");
        w.contains(&bias_key)
            .then(|| dense_tensor(w, &bias_key, dtype, Some(target)))
            .transpose()?
    } else {
        None
    };

    if let Some(p) = w.checkpoint_projection(wkey, dtype, target, bias.clone())? {
        return Ok(p);
    }
    let source = w.require(wkey)?;

    // A prepared Q4 / Q8 snapshot's stored GGML blocks (sc-19375), used as stored (allowing
    // `format == None` and honoring `QuantizedMode::Dequant` for media text encoders).
    if is_ggml_block_tensor(source) {
        return Projection::load_stored_blocks_with_mode(
            stem, source, bias, format, quant_mode, target,
        );
    }
    if w.contains(&scales_key) {
        if matches!(format, Some(ProjectionFormat::Nvfp4(_))) {
            return Err(Error::Unsupported(format!(
                "nvfp4: packed projection `{stem}` is an MLX affine triple; NVFP4 projections \
                 are quantized from a dense snapshot"
            )));
        }
        let biases_key = format!("{stem}.biases");
        if quant_mode == QuantizedMode::Dequant {
            return Projection::load_mlx_packed(
                source,
                w.require(&scales_key)?,
                w.require(&biases_key)?,
                bias,
                format.and_then(ProjectionFormat::ggml),
                expected_in_dim,
                target,
            );
        }
        let quant = match format {
            Some(ProjectionFormat::Ggml(q)) => *q,
            Some(ProjectionFormat::Nvfp4(_)) => unreachable!("checked above"),
            None => {
                return Err(Error::Config(format!(
                    "packed projection `{stem}` has affine sidecars but the model config has no \
                     quantization block"
                )));
            }
        };
        return Projection::load_mlx_affine_q8(
            source,
            w.require(&scales_key)?,
            w.require(&biases_key)?,
            bias,
            quant,
            target,
        );
    }
    // Dense (none), GGML Q4/Q8, or NVFP4 — where a shape the FP4 GEMM cannot serve stays dense and
    // is counted under `dense` by the load census (sc-24140).
    let dense = dense_tensor(w, wkey, dtype, Some(target))?;
    if quant_mode == QuantizedMode::Dequant {
        if let Some(ProjectionFormat::Ggml(q)) = format {
            let deq = ProjectionFormat::Ggml(q.with_dequantized_forward());
            return Projection::load_eligible(dense, bias, Some(&deq));
        }
    }
    Projection::load_eligible(dense, bias, format)
}

/// Output produced by [`CausalLm::encode_taps`](CausalLm::encode_taps) and its siblings according
/// to [`TapPolicy::combine`].
#[derive(Debug)]
pub enum TapOutput {
    /// A single combined or single-tap tensor (`Single`, `ConcatLastDim`, `Stack`,
    /// `InterleaveLastDim`).
    Single(Tensor),
    /// Ordered list of tapped tensors (`TapCombine::List`).
    List(Vec<Tensor>),
}

impl TapOutput {
    /// Extract the single tensor when [`TapCombine`] produced [`TapOutput::Single`].
    pub fn into_single(self) -> Result<Tensor> {
        match self {
            Self::Single(t) => Ok(t),
            Self::List(v) => Err(Error::Msg(format!(
                "expected TapOutput::Single, got TapOutput::List of {} tensors",
                v.len()
            ))),
        }
    }

    /// Extract the ordered tensor list when [`TapCombine`] produced [`TapOutput::List`].
    pub fn into_list(self) -> Result<Vec<Tensor>> {
        match self {
            Self::List(v) => Ok(v),
            Self::Single(_) => Err(Error::Msg(
                "expected TapOutput::List, got TapOutput::Single".into(),
            )),
        }
    }

    /// Borrow the single tensor if this is [`TapOutput::Single`].
    pub fn as_single(&self) -> Option<&Tensor> {
        match self {
            Self::Single(t) => Some(t),
            Self::List(_) => None,
        }
    }

    /// Borrow the tensor slice if this is [`TapOutput::List`].
    pub fn as_list(&self) -> Option<&[Tensor]> {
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
}

/// Optional DeepStack visual-feature fusion inputs for [`CausalLm::encode_taps_from_embeds`].
#[derive(Debug, Clone, Copy)]
pub struct DeepStackFeatures<'a> {
    /// Per-token mask (`len == seq`) marking visual-token rows (`true`).
    pub visual_pos_mask: &'a [bool],
    /// Visual feature tensors fused after decoder layer `i` for `i < features.len()`.
    pub features: &'a [Tensor],
}

/// How a sliding-window attention layer narrows an incoming [`AttnMask`].
/// Compute Gemma 4 vision block sequence IDs (`-1` for text / BOI / EOI, and `0, 1, 2, ...` for
/// each contiguous visual token span). Matches HF `Gemma4TextModel`'s `block_sequence_ids` when
/// `use_bidirectional_attention == "vision"`.
pub fn gemma4_vision_block_ids(
    token_ids: &[i32],
    image_token_id: i32,
    video_token_id: Option<i32>,
) -> Vec<i32> {
    let mut blocks = Vec::with_capacity(token_ids.len());
    let mut next_id = 0i32;
    let mut in_span = false;
    for &tok in token_ids {
        let is_vision = tok == image_token_id || video_token_id.is_some_and(|v| tok == v);
        if is_vision {
            if !in_span {
                blocks.push(next_id);
                next_id += 1;
                in_span = true;
            } else {
                blocks.push(next_id - 1);
            }
        } else {
            in_span = false;
            blocks.push(-1);
        }
    }
    blocks
}

/// Whether any token in `block_ids` belongs to a bidirectional vision block.
pub fn has_gemma4_vision_blocks(block_ids: &[i32]) -> bool {
    block_ids.iter().any(|&b| b >= 0)
}

/// Build the `[B, 1, max_len, max_len]` additive attention mask for Gemma 4 `sliding_attention`
/// layers under `use_bidirectional_attention: "vision"`:
/// `AND(kv > q - sliding_window, OR(kv <= q, block_id[q] >= 0 && block_id[q] == block_id[kv]))`
/// intersected with left-padding removal (`kv >= pad_len`; diagonal self-attention kept for pure
/// padding rows to avoid all-`-inf` NaNs).
pub fn build_gemma4_sliding_vision_mask(
    block_ids_rows: &[&[i32]],
    pad_lens: &[usize],
    max_len: usize,
    sliding_window: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let b = block_ids_rows.len();
    if b == 0 || pad_lens.len() != b {
        return Err(Error::Msg(format!(
            "gemma4 sliding vision mask: mismatched rows {b} vs pad_lens {}",
            pad_lens.len()
        )));
    }
    let window = sliding_window as isize;
    let mut data = vec![MASK_NEG; b * max_len * max_len];
    for (row, (&bids, &pad)) in block_ids_rows.iter().zip(pad_lens.iter()).enumerate() {
        if pad + bids.len() != max_len {
            return Err(Error::Msg(format!(
                "gemma4 sliding vision mask: row {row} pad({pad}) + len({}) != max_len({max_len})",
                bids.len()
            )));
        }
        let base = row * max_len * max_len;
        for q in 0..max_len {
            if q < pad {
                data[base + q * max_len + q] = 0.0;
                continue;
            }
            let q_bid = bids[q - pad];
            let min_kv = ((q as isize) - window + 1).max(pad as isize) as usize;
            // Causal portion inside the sliding window: [min_kv..=q].
            for kv in min_kv..=q {
                data[base + q * max_len + kv] = 0.0;
            }
            // Bidirectional suffix within the exact same vision block: (q..max_len).
            if q_bid >= 0 {
                for kv in (q + 1)..max_len {
                    if bids[kv - pad] == q_bid {
                        data[base + q * max_len + kv] = 0.0;
                    }
                }
            }
        }
    }
    Ok(Tensor::from_vec(data, (b, 1, max_len, max_len), device)?.to_dtype(dtype)?)
}

#[derive(Clone, Copy)]
enum StackMask<'a> {
    Uniform {
        mask: AttnMask<'a>,
        narrowing: MaskNarrowing,
    },
    Gemma4Vision {
        full: AttnMask<'a>,
        sliding: &'a Tensor,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskNarrowing {
    /// Standard causal sliding window (default for decode and `CausalWithPadding` encoder taps).
    Causal,
    /// Symmetric bidirectional sliding window (no causal triangle injected).
    Bidirectional,
    /// Caller owns the complete explicit mask (do not inject a causal sliding triangle).
    Explicit,
}

/// Token embeddings held either dense (resident on device or CPU-pinned), device-resident Q8_0
/// row-quantized ([`Q8RowEmbedding`], CUDA-graph capturable with zero host copy), or host-resident
/// quantized via [`QEmbedding`] (gathering and dequantizing only unique requested rows per forward).
enum TokenEmbedding {
    Native(std::sync::Arc<dyn candle_nn::linear::NativeLinearWeight>),
    Dense(Tensor),
    Q8 {
        inner: crate::primitives::quant::Q8RowEmbedding,
        params: u64,
    },
    Quantized {
        inner: QEmbedding,
        params: u64,
    },
}

impl TokenEmbedding {
    fn forward(
        &self,
        input_ids: &Tensor,
        compute_dtype: DType,
        target_device: &Device,
    ) -> Result<Tensor> {
        match self {
            Self::Native(op) => Ok(op
                .embedding_lookup(&input_ids.to_device(op.device())?, compute_dtype)?
                .to_device(target_device)?),
            Self::Dense(weight) => {
                let mut e = if input_ids.device().same_device(weight.device()) {
                    __model_proof_output!(embed(weight, input_ids))?
                } else {
                    let ids_on_w = input_ids.to_device(weight.device())?;
                    __model_proof_output!(embed(weight, &ids_on_w))?
                };
                if !e.device().same_device(target_device) {
                    e = e.to_device(target_device)?;
                }
                if e.dtype() != compute_dtype {
                    e = e.to_dtype(compute_dtype)?;
                }
                Ok(e)
            }
            Self::Q8 { inner, .. } => {
                let mut e = if input_ids.device().same_device(inner.device()) {
                    __model_proof_output!(inner.forward(input_ids))?
                } else {
                    let ids_on_w = input_ids.to_device(inner.device())?;
                    __model_proof_output!(inner.forward(&ids_on_w))?
                };
                if !e.device().same_device(target_device) {
                    e = e.to_device(target_device)?;
                }
                if e.dtype() != compute_dtype {
                    e = e.to_dtype(compute_dtype)?;
                }
                Ok(e)
            }
            Self::Quantized { inner, .. } => {
                let mut e = inner.forward(input_ids)?;
                if !e.device().same_device(target_device) {
                    e = e.to_device(target_device)?;
                }
                if e.dtype() != compute_dtype {
                    e = e.to_dtype(compute_dtype)?;
                }
                Ok(e)
            }
        }
    }

    fn device(&self, _fallback: &Device) -> Device {
        match self {
            Self::Native(op) => op.device().clone(),
            Self::Dense(t) => t.device().clone(),
            Self::Q8 { inner, .. } => inner.device().clone(),
            Self::Quantized { .. } => Device::Cpu,
        }
    }

    fn is_device_resident(&self, execution_device: &Device) -> bool {
        match self {
            Self::Native(op) => op.device().same_device(execution_device),
            Self::Dense(t) => t.device().same_device(execution_device),
            Self::Q8 { inner, .. } => inner.device().same_device(execution_device),
            Self::Quantized { .. } => false,
        }
    }

    fn record_census(&self, census: &mut WeightCensus) {
        match self {
            Self::Native(op) => {
                census.record_packed(op.dims().0 as u64 * op.dims().1 as u64, op.resident_bytes())
            }
            Self::Dense(t) => census.record_tensor(t),
            Self::Q8 { inner, params } => {
                census.record_packed(*params, inner.resident_bytes());
            }
            Self::Quantized { inner, params } => {
                if let Some(st) = inner.resident_storage() {
                    census.record_packed(*params, st.host_packed_bytes as u64);
                } else {
                    census.record_unmeasured(*params);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_llama_layer(
    w: &Weights,
    decoder_root: &str,
    cfg: &ModelConfig,
    weight_dtype: DType,
    dtype: DType,
    format: Option<&ProjectionFormat>,
    quant_mode: QuantizedMode,
    layer_target: Option<&Device>,
    glimmer_qk_unit: Option<&Tensor>,
    upcast_projections: bool,
    i: usize,
    loaded_any_quantized: &mut bool,
    mut consumed: Option<&mut Vec<String>>,
) -> Result<LlamaLayer> {
    let req_compute =
        |key: &str, dev: Option<&Device>| -> Result<Tensor> { dense_tensor(w, key, dtype, dev) };
    let req_layer_compute =
        |key: String| -> Result<Tensor> { dense_tensor(w, &key, dtype, layer_target) };
    let req_layer_weight =
        |key: String| -> Result<Tensor> { dense_tensor(w, &key, weight_dtype, layer_target) };
    let proj = |key: String, expected_in_dim: Option<usize>| -> Result<Projection> {
        let eff_format = cfg.tensor_format(&key, format);
        projection_from_weights(
            w,
            &key,
            false,
            weight_dtype,
            eff_format.as_ref(),
            quant_mode,
            expected_in_dim,
            layer_target,
        )
    };
    let proj_b = |key: String, expected_in_dim: Option<usize>| -> Result<Projection> {
        let eff_format = cfg.tensor_format(&key, format);
        projection_from_weights(
            w,
            &key,
            true,
            weight_dtype,
            eff_format.as_ref(),
            quant_mode,
            expected_in_dim,
            layer_target,
        )
    };
    let glimmer = cfg.architecture == Architecture::Glimmer;
    let norm_offset = cfg.architecture.norm_unit_offset();
    let norm_w = |key: String| -> Result<Tensor> {
        let t = req_compute(&key, layer_target)?;
        if glimmer {
            // GemmaRMSNorm folds the offset in FP32 before weighting the FP32 activation.
            Ok(t.to_dtype(DType::F32)?.affine(1., 1.)?)
        } else if norm_offset {
            Ok(t.affine(1.0, 1.0)?)
        } else {
            Ok(t)
        }
    };

    let qk_norm = cfg.has_qk_norm();
    let num_heads = cfg.num_heads as usize;
    let scale = cfg.attn_scale();
    let eps = cfg.rms_norm_eps as f64;
    let inter = cfg.intermediate_size as usize;
    let v_norm = cfg.architecture.has_v_norm();

    let lp = |suffix: &str| join(decoder_root, &format!("layers.{i}.{suffix}"));

    let la = cfg.layer_attention(i);
    let head_dim = la.head_dim as usize;
    let num_kv_heads = la.num_kv_heads as usize;
    let groups = la.groups(cfg.num_heads) as usize;
    let qd = num_heads * head_dim;
    let kvd = num_kv_heads * head_dim;
    let kv_share = cfg.gemma4.as_deref().and_then(|g| {
        g.kv_donor(i).map(|donor| KvShare {
            donor_kind: g.layer_type(donor),
        })
    });
    let stores_shared_kv = cfg.gemma4.as_deref().is_some_and(|g| g.stores_shared_kv(i));

    // Attention: Multi-head Latent Attention (DeepSeek-V2), ChatGLM3 fused MQA, or GQA.
    let attn = if cfg.architecture.is_mla() {
        Attention::Mla(MlaAttention::load(
            w,
            lp,
            cfg,
            weight_dtype,
            dtype,
            format,
            quant_mode,
            layer_target,
            upcast_projections,
        )?)
    } else if cfg.architecture.is_chatglm3() {
        let qkv = QkvWeights::Fused(proj_b(
            lp("self_attention.query_key_value.weight"),
            Some(cfg.hidden_size as usize),
        )?);
        let o = proj_b(lp("self_attention.dense.weight"), Some(qd))?;
        if matches!(&qkv, QkvWeights::Fused(Projection::Quantized(_))) {
            *loaded_any_quantized = true;
        }
        Attention::Gqa(LlamaAttention {
            glimmer_lora: Default::default(),
            qkv,
            o,
            glimmer_gate: None,
            glimmer_qk_unit: None,
            q_norm: None,
            k_norm: None,
            v_norm: false,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            groups,
            eps,
            softcap: None,
            rope_interleaved: cfg.architecture.rope_interleaved(),
            sliding_window: None,
            bidirectional_sliding: false,
            kv_share: None,
            stores_shared_kv: false,
            layer_kind: cfg.layer_type(i),
            upcast: upcast_projections,
        })
    } else {
        let q_norm = qk_norm
            .then(|| norm_w(lp("self_attn.q_norm.weight")))
            .transpose()?;
        let k_norm = (qk_norm && kv_share.is_none())
            .then(|| norm_w(lp("self_attn.k_norm.weight")))
            .transpose()?;
        let qkv = {
            let packed = lp("self_attn.qkv_proj.weight");
            if let Some(fused) = w.checkpoint_projection(
                &packed,
                weight_dtype,
                layer_target
                    .or_else(|| w.encoded_device(&packed))
                    .unwrap_or(w.device()),
                None,
            )? {
                if fused.dims() != (qd + 2 * kvd, cfg.hidden_size as usize) {
                    return Err(Error::Config(format!(
                        "{packed}: incompatible fused QKV geometry {:?}",
                        fused.dims()
                    )));
                }
                QkvWeights::Fused(fused)
            } else if w.contains(&packed) {
                debug_assert_priced(&packed, format);
                let stem = packed.strip_suffix(".weight").unwrap_or(&packed);
                let has_scales = w.contains(&format!("{stem}.scales"));
                let has_bias = w.contains(&format!("{stem}.bias"));
                if has_scales || has_bias {
                    if has_scales {
                        *loaded_any_quantized = true;
                    }
                    QkvWeights::Fused(proj_b(packed, Some(cfg.hidden_size as usize))?)
                } else {
                    let source = w.require(&packed)?;
                    let stored = is_ggml_block_tensor(source);
                    if stored {
                        *loaded_any_quantized = true;
                    }
                    let target = load_target(w, source, &format!("{stem}.scales"), layer_target);
                    let qkv = match stored {
                        true => source.clone(),
                        false => req_layer_weight(packed.clone())?,
                    };
                    let split = |start: usize, len: usize| -> Result<Projection> {
                        let part = qkv.narrow(0, start, len)?;
                        if stored {
                            return Projection::load_stored_blocks_with_mode(
                                stem, &part, None, format, quant_mode, target,
                            );
                        }
                        if quant_mode == QuantizedMode::Dequant {
                            if let Some(ProjectionFormat::Ggml(q)) = format {
                                let deq = ProjectionFormat::Ggml(q.with_dequantized_forward());
                                return Projection::load_eligible(
                                    part.contiguous()?,
                                    None,
                                    Some(&deq),
                                );
                            }
                        }
                        Projection::load_eligible(part.contiguous()?, None, format)
                    };
                    let res = QkvWeights::Separate(
                        split(0, qd)?,
                        Some(KvProjection::separate(
                            split(qd, kvd)?,
                            split(qd + kvd, kvd)?,
                        )),
                    );
                    if let Some(c) = consumed.as_deref_mut() {
                        c.push(packed);
                    }
                    res
                }
            } else {
                let q = proj_b(
                    lp("self_attn.q_proj.weight"),
                    Some(cfg.hidden_size as usize),
                )?;
                if matches!(q, Projection::Quantized(_)) {
                    *loaded_any_quantized = true;
                }
                let kv = match kv_share.is_some() {
                    true => None,
                    false => {
                        let k = proj_b(
                            lp("self_attn.k_proj.weight"),
                            Some(cfg.hidden_size as usize),
                        )?;
                        Some(if la.k_eq_v {
                            KvProjection::shared(k)
                        } else {
                            KvProjection::separate(
                                k,
                                proj_b(
                                    lp("self_attn.v_proj.weight"),
                                    Some(cfg.hidden_size as usize),
                                )?,
                            )
                        })
                    }
                };
                QkvWeights::Separate(q, kv)
            }
        };
        Attention::Gqa(LlamaAttention {
            glimmer_lora: Default::default(),
            qkv,
            o: proj_b(lp("self_attn.o_proj.weight"), Some(qd))?,
            glimmer_qk_unit: glimmer_qk_unit.cloned(),
            glimmer_gate: glimmer
                .then(|| {
                    proj(
                        lp("self_attn.gate_proj.weight"),
                        Some(cfg.hidden_size as usize),
                    )
                })
                .transpose()?,
            q_norm,
            k_norm,
            v_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            groups,
            eps,
            softcap: cfg.attn_logit_softcap,
            rope_interleaved: cfg.architecture.rope_interleaved(),
            sliding_window: la.sliding_window,
            bidirectional_sliding: cfg
                .gemma4
                .as_deref()
                .is_some_and(|g| g.bidirectional == Some(BidirectionalAttention::All)),
            kv_share,
            stores_shared_kv,
            layer_kind: cfg.layer_type(i),
            upcast: upcast_projections,
        })
    };

    let load_dense_mlp = |consumed: &mut Option<&mut Vec<String>>,
                          loaded_any_quantized: &mut bool|
     -> Result<LlamaMlp> {
        let inter = match cfg.gemma4.as_deref() {
            Some(g) => g.layer_intermediate_size(i, cfg.intermediate_size) as usize,
            None => inter,
        };
        let gate_up = {
            let packed = lp("mlp.gate_up_proj.weight");
            if let Some(fused) = w.checkpoint_projection(
                &packed,
                weight_dtype,
                layer_target
                    .or_else(|| w.encoded_device(&packed))
                    .unwrap_or(w.device()),
                None,
            )? {
                if fused.dims() != (2 * inter, cfg.hidden_size as usize) {
                    return Err(Error::Config(format!(
                        "{packed}: incompatible fused gate/up geometry {:?}",
                        fused.dims()
                    )));
                }
                GateUp::Fused(fused)
            } else if w.contains(&packed) {
                debug_assert_priced(&packed, format);
                let stem = packed.strip_suffix(".weight").unwrap_or(&packed);
                let has_scales = w.contains(&format!("{stem}.scales"));
                let has_bias = w.contains(&format!("{stem}.bias"));
                if has_scales || has_bias {
                    if has_scales {
                        *loaded_any_quantized = true;
                    }
                    GateUp::Fused(proj_b(packed, Some(cfg.hidden_size as usize))?)
                } else {
                    let source = w.require(&packed)?;
                    let stored = is_ggml_block_tensor(source);
                    if stored {
                        *loaded_any_quantized = true;
                    }
                    let target = load_target(w, source, &format!("{stem}.scales"), layer_target);
                    let gu = match stored {
                        true => source.clone(),
                        false => req_layer_weight(packed.clone())?,
                    };
                    let split = |start: usize| -> Result<Projection> {
                        let part = gu.narrow(0, start, inter)?;
                        if stored {
                            return Projection::load_stored_blocks_with_mode(
                                stem, &part, None, format, quant_mode, target,
                            );
                        }
                        if quant_mode == QuantizedMode::Dequant {
                            if let Some(ProjectionFormat::Ggml(q)) = format {
                                let deq = ProjectionFormat::Ggml(q.with_dequantized_forward());
                                return Projection::load_eligible(
                                    part.contiguous()?,
                                    None,
                                    Some(&deq),
                                );
                            }
                        }
                        Projection::load_eligible(part.contiguous()?, None, format)
                    };
                    let res = GateUp::Separate(split(0)?, split(inter)?);
                    if let Some(c) = consumed.as_deref_mut() {
                        c.push(packed);
                    }
                    res
                }
            } else {
                GateUp::Separate(
                    proj(lp("mlp.gate_proj.weight"), Some(cfg.hidden_size as usize))?,
                    proj(lp("mlp.up_proj.weight"), Some(cfg.hidden_size as usize))?,
                )
            }
        };
        Ok(LlamaMlp {
            glimmer_lora: Default::default(),
            gate_up,
            down: proj(lp("mlp.down_proj.weight"), Some(inter))?,
            architecture: cfg.architecture,
            upcast: upcast_projections,
        })
    };

    // Feed-forward: sparse MoE, Gemma 4 MoE (`enable_moe_block`), ChatGLM3 fused SwiGLU, or dense MLP.
    let moe_layer = cfg.moe.filter(|m| i >= m.first_k_dense_replace);
    let ffn = if let Some(moe) = moe_layer {
        let mut experts = Vec::with_capacity(moe.num_experts);
        for e in 0..moe.num_experts {
            let ep = |s: &str| lp(&format!("mlp.experts.{e}.{s}"));
            experts.push(SwiGlu {
                gate: proj(ep("gate_proj.weight"), Some(cfg.hidden_size as usize))?,
                up: proj(ep("up_proj.weight"), Some(cfg.hidden_size as usize))?,
                down: proj(ep("down_proj.weight"), None)?,
            });
        }
        let shared_stem = if w.contains(&lp("mlp.shared_experts.gate_proj.weight")) {
            "mlp.shared_experts"
        } else {
            "mlp.shared_expert"
        };
        let shared_gate_key = lp("mlp.shared_expert_gate.weight");
        Ffn::Moe(SparseMoe::from_projections(
            w.linear(&lp("mlp.gate.weight"), dtype, None)?,
            dtype,
            experts,
            SwiGlu {
                gate: proj(
                    lp(&format!("{shared_stem}.gate_proj.weight")),
                    Some(cfg.hidden_size as usize),
                )?,
                up: proj(
                    lp(&format!("{shared_stem}.up_proj.weight")),
                    Some(cfg.hidden_size as usize),
                )?,
                down: proj(lp(&format!("{shared_stem}.down_proj.weight")), None)?,
            },
            if w.contains(&shared_gate_key) {
                Some(w.linear(&shared_gate_key, dtype, None)?)
            } else {
                None
            },
            MoeRouting {
                experts_per_tok: moe.num_experts_per_tok,
                norm_topk_prob: moe.norm_topk_prob,
                routed_scaling_factor: moe.routed_scaling_factor,
            },
        )?)
    } else if cfg.architecture.is_chatglm3() {
        let gate_up = GateUp::Fused(proj_b(
            lp("mlp.dense_h_to_4h.weight"),
            Some(cfg.hidden_size as usize),
        )?);
        let down = proj_b(lp("mlp.dense_4h_to_h.weight"), Some(inter))?;
        Ffn::Dense(LlamaMlp {
            glimmer_lora: Default::default(),
            gate_up,
            down,
            architecture: cfg.architecture,
            upcast: upcast_projections,
        })
    } else if let Some(g4_moe) = cfg.gemma4_moe().copied() {
        let dense = Box::new(load_dense_mlp(&mut consumed, loaded_any_quantized)?);
        let post_ff_ln_1 = norm_w(lp("post_feedforward_layernorm_1.weight"))?;
        let ne = g4_moe.num_experts;
        let mi = usize::try_from(g4_moe.moe_intermediate_size).map_err(|_| {
            Error::Config(format!(
                "invalid Gemma 4 moe_intermediate_size {}",
                g4_moe.moe_intermediate_size
            ))
        })?;
        let hidden = cfg.hidden_size as usize;
        let expert_dev = layer_target.unwrap_or_else(|| w.device());
        let per_expert_probe = lp("experts.0.gate_proj.weight");
        let gu_key = lp("experts.gate_up_proj");
        let down_key = lp("experts.down_proj");
        let bank = if w.contains(&per_expert_probe) {
            let load_part = |suffix: &str,
                             expected_in: Option<usize>,
                             consumed: &mut Option<&mut Vec<String>>,
                             loaded_any_quantized: &mut bool|
             -> Result<Vec<Projection>> {
                let keys: Vec<String> = (0..ne)
                    .map(|e| lp(&format!("experts.{e}.{suffix}")))
                    .collect();
                let blocks = keys
                    .iter()
                    .map(|key| Ok(w.plain(key)?.filter(|t| is_ggml_block_tensor(t))))
                    .collect::<Result<Option<Vec<_>>>>()?;
                if let Some(blocks) = blocks.filter(|b| b.iter().all(|t| t.dims() == b[0].dims())) {
                    *loaded_any_quantized = true;
                    debug_assert_priced(&keys[0], format);
                    if let Some(c) = consumed.as_deref_mut() {
                        c.extend(keys.iter().cloned());
                    }
                    return Projection::load_stored_block_parts(
                        &keys[0],
                        &Tensor::cat(&blocks, 0)?,
                        keys.len(),
                        format,
                        expert_dev,
                    );
                }
                keys.into_iter()
                    .map(|key| {
                        if format.is_some() {
                            if let Some(c) = consumed.as_deref_mut() {
                                c.push(key.clone());
                            }
                        }
                        proj(key, expected_in)
                    })
                    .collect()
            };
            let (gate, up, down) = (
                load_part(
                    "gate_proj.weight",
                    Some(hidden),
                    &mut consumed,
                    loaded_any_quantized,
                )?,
                load_part(
                    "up_proj.weight",
                    Some(hidden),
                    &mut consumed,
                    loaded_any_quantized,
                )?,
                load_part(
                    "down_proj.weight",
                    Some(mi),
                    &mut consumed,
                    loaded_any_quantized,
                )?,
            );
            let mut experts = Vec::with_capacity(ne);
            for ((gate, up), down) in gate.into_iter().zip(up).zip(down) {
                if matches!(gate, Projection::Quantized(_) | Projection::Nvfp4(_))
                    || matches!(up, Projection::Quantized(_) | Projection::Nvfp4(_))
                    || matches!(down, Projection::Quantized(_) | Projection::Nvfp4(_))
                {
                    *loaded_any_quantized = true;
                }
                experts.push(SwiGlu { gate, up, down });
            }
            ExpertBank::new(experts)?
        } else {
            let gu_encoded = w.encoded_device(&gu_key).is_some();
            let down_encoded = w.encoded_device(&down_key).is_some();
            let gu_stored = w.plain(&gu_key)?.is_some_and(is_ggml_block_tensor);
            let down_stored = w.plain(&down_key)?.is_some_and(is_ggml_block_tensor);
            let gu_affine = w.contains(&format!("{gu_key}.scales"));
            let down_affine = w.contains(&format!("{down_key}.scales"));
            if format.is_some()
                || gu_encoded
                || down_encoded
                || gu_stored
                || down_stored
                || gu_affine
                || down_affine
            {
                debug_assert_priced(&gu_key, format);
                debug_assert_priced(&down_key, format);
                let gu_format = cfg.tensor_format(&gu_key, format);
                let down_format = cfg.tensor_format(&down_key, format);
                let gate_up = super::qwen35::stacked_expert_projections(
                    w,
                    &gu_key,
                    weight_dtype,
                    expert_dev,
                    gu_format.as_ref(),
                    quant_mode,
                    [ne, 2 * mi, hidden],
                    2,
                )?;
                let down = super::qwen35::stacked_expert_projections(
                    w,
                    &down_key,
                    weight_dtype,
                    expert_dev,
                    down_format.as_ref(),
                    quant_mode,
                    [ne, hidden, mi],
                    1,
                )?;
                if let Some(c) = consumed.as_deref_mut() {
                    c.push(gu_key);
                    c.push(down_key);
                }
                let experts = super::qwen35::assemble_stacked_experts(gate_up, down);
                if experts.iter().any(|e| {
                    matches!(e.gate, Projection::Quantized(_) | Projection::Nvfp4(_))
                        || matches!(e.up, Projection::Quantized(_) | Projection::Nvfp4(_))
                        || matches!(e.down, Projection::Quantized(_) | Projection::Nvfp4(_))
                }) {
                    *loaded_any_quantized = true;
                }
                ExpertBank::new(experts)?
            } else {
                let (gate, up, down) = {
                    let gu = req_layer_compute(gu_key.clone())?;
                    let down = req_layer_compute(down_key.clone())?.contiguous()?;
                    if gu.dims() != [ne, 2 * mi, hidden] {
                        return Err(Error::Config(format!(
                            "Gemma 4 `experts.gate_up_proj` has shape {:?}, expected [{ne}, {}, {hidden}]",
                            gu.dims(),
                            2 * mi
                        )));
                    }
                    if down.dims() != [ne, hidden, mi] {
                        return Err(Error::Config(format!(
                            "Gemma 4 `experts.down_proj` has shape {:?}, expected [{ne}, {hidden}, {mi}]",
                            down.dims()
                        )));
                    }
                    let gate = gu.narrow(1, 0, mi)?.contiguous()?;
                    let up = gu.narrow(1, mi, mi)?.contiguous()?;
                    (gate, up, down)
                };
                if let Some(c) = consumed.as_deref_mut() {
                    c.push(gu_key);
                    c.push(down_key);
                }
                ExpertBank::from_dense_stacks(gate, up, down)?
            }
        };
        let router = Projection::load(req_layer_compute(lp("router.proj.weight"))?, None)?;
        let router_scale = req_layer_compute(lp("router.scale"))?;
        let per_expert_scale = req_layer_compute(lp("router.per_expert_scale"))?;
        let pre_ff_ln_2 = norm_w(lp("pre_feedforward_layernorm_2.weight"))?;
        let post_ff_ln_2 = norm_w(lp("post_feedforward_layernorm_2.weight"))?;
        let moe = Box::new(Gemma4Moe::from_bank(
            router,
            router_scale,
            per_expert_scale,
            pre_ff_ln_2,
            post_ff_ln_2,
            bank,
            g4_moe.top_k_experts,
            eps,
            dtype,
        )?);
        Ffn::Gemma4Moe {
            dense,
            post_ff_ln_1,
            moe,
        }
    } else {
        Ffn::Dense(load_dense_mlp(&mut consumed, loaded_any_quantized)?)
    };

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

    let layer_scalar = cfg
        .is_gemma4()
        .then(|| req_layer_compute(lp("layer_scalar")))
        .transpose()?;

    Ok(LlamaLayer {
        input_ln: norm_w(lp("input_layernorm.weight"))?,
        post_ln: norm_w(lp(&format!("{post_attn_key}.weight")))?,
        pre_ff_ln,
        post_ff_ln,
        attn,
        ffn,
        eps,
        post_eps: if glimmer {
            core_llm::glimmer::POST_NORM_EPS
        } else {
            eps
        },
        layer_scalar,
    })
}

/// Decoder layer residency mode: all layers resident on device(s), kept on CPU and streamed to the
/// execution device in bounded windows (`HostStreamed`), or streamed directly from a re-openable
/// safetensors source in bounded windows without holding the full stack resident (`Sequential`,
/// `SW-7428` / `OPT-1`).
enum Stack {
    Resident(Vec<LlamaLayer>),
    HostStreamed {
        layers: Vec<LlamaLayer>,
        window: usize,
    },
    Sequential(Box<LlamaSequentialStack>),
}

struct LlamaSequentialStack {
    glimmer_qk_unit: Option<Tensor>,
    glimmer_lora: Vec<glimmer_lora::Layer>,
    shard_plan: crate::residency::ShardPlan,
    decoder_root: String,
    num_layers: usize,
    weight_dtype: DType,
    dtype: DType,
    format: Option<ProjectionFormat>,
    quant_mode: QuantizedMode,
    upcast_projections: bool,
    device: Device,
    window_size: std::sync::atomic::AtomicUsize,
    observation: std::sync::Arc<crate::residency::StreamObservation>,
}

impl LlamaSequentialStack {
    fn window_size(&self) -> usize {
        self.window_size.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_window_size(&self, window: usize) {
        self.window_size
            .store(window.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    fn observation(&self) -> &std::sync::Arc<crate::residency::StreamObservation> {
        &self.observation
    }

    fn build_layer(
        &self,
        view: &Weights,
        cfg: &ModelConfig,
        layer_idx: usize,
    ) -> Result<LlamaLayer> {
        let mut loaded_any_quantized = false;
        let mut layer = build_llama_layer(
            view,
            &self.decoder_root,
            cfg,
            self.weight_dtype,
            self.dtype,
            self.format.as_ref(),
            self.quant_mode,
            Some(&self.device),
            self.glimmer_qk_unit.as_ref(),
            self.upcast_projections,
            layer_idx,
            &mut loaded_any_quantized,
            None,
        )?;
        if let Some(factors) = self.glimmer_lora.get(layer_idx) {
            let (attention, mlp) = layer.glimmer_slots()?;
            *attention = factors.clone();
            *mlp = factors.clone();
        }
        Ok(layer)
    }
}

impl Stack {
    fn resident_layers(&self) -> Option<&[LlamaLayer]> {
        match self {
            Self::Resident(layers) | Self::HostStreamed { layers, .. } => Some(layers),
            Self::Sequential(_) => None,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Resident(layers) | Self::HostStreamed { layers, .. } => layers.len(),
            Self::Sequential(s) => s.num_layers,
        }
    }

    fn is_host_streamed(&self) -> bool {
        matches!(self, Self::HostStreamed { .. })
    }

    fn is_sequential(&self) -> bool {
        matches!(self, Self::Sequential(_))
    }

    fn window(&self) -> Option<usize> {
        match self {
            Self::Resident(_) => None,
            Self::HostStreamed { window, .. } => Some(*window),
            Self::Sequential(s) => Some(s.window_size()),
        }
    }

    fn run_range(
        &self,
        total: usize,
        cfg: &ModelConfig,
        device: &Device,
        layer_devices: &[Device],
        cancel: Option<&crate::decode::cancel::CancelFlag>,
        mut body: impl FnMut(usize, &LlamaLayer) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Resident(layers) => {
                for (i, layer) in layers.iter().enumerate().take(total) {
                    if let Some(flag) = cancel {
                        flag.check_or(|| Error::Canceled)?;
                    }
                    body(i, layer)?;
                }
                Ok(())
            }
            Self::HostStreamed { layers, window } => {
                let teardown = StreamTeardown::new(device);
                let mut start = 0;
                while start < total {
                    let end = (start + *window).min(total);
                    let mut staged = Vec::with_capacity(end - start);
                    for (layer, dev) in layers[start..end].iter().zip(&layer_devices[start..end]) {
                        if let Some(flag) = cancel {
                            flag.check_or(|| Error::Canceled)?;
                        }
                        staged.push(layer.copy_to_device(dev)?);
                    }
                    for (offset, layer) in staged.iter().enumerate() {
                        if let Some(flag) = cancel {
                            flag.check_or(|| Error::Canceled)?;
                        }
                        body(start + offset, layer)?;
                    }
                    drop(staged);
                    start = end;
                }
                teardown.finish()
            }
            Self::Sequential(stream) => {
                let window = stream.window_size();
                let sync = crate::residency::PassSyncGuard::new(&stream.device);
                for i in 0..total {
                    if let Some(flag) = cancel {
                        flag.check_or(|| Error::Canceled)?;
                    }
                    let flush_window = (i + 1) % window == 0 || i + 1 == total;
                    crate::residency::run_streamed_layer(
                        &stream.shard_plan,
                        &stream.device,
                        i,
                        &stream.observation,
                        &sync,
                        flush_window,
                        |view| stream.build_layer(view, cfg, i),
                        |layer| body(i, layer),
                    )?;
                }
                stream.observation.record_pass(total);
                sync.finish()
            }
        }
    }
}

/// Sees the rows `[1, rows, hidden]` that a layer made of a tile, and the cache with that layer's
/// K/V up to the end of the tile: `(layer, tile, rows, cache)`.
pub(crate) type AfterTile<'a> =
    &'a mut dyn FnMut(usize, usize, &Tensor, &StepKvCache) -> Result<()>;

/// The next tiles of one prompt in [`CausalLm::prefill_tiles`], as embeddings `[1, rows, hidden]`.
pub(crate) struct PromptTiles<'a> {
    pub(crate) tiles: Vec<Tensor>,
    pub(crate) cache: &'a mut StepKvCache,
    pub(crate) cancel: &'a CancelFlag,
    pub(crate) after: Option<AfterTile<'a>>,
}

/// A loaded causal decoder.
pub struct CausalLm {
    glimmer_embedding_unit: Option<Tensor>,
    glimmer: Option<(glimmer::Config, GlimmerMode)>,
    pub(crate) glimmer_scratch: u64,
    pub(crate) glimmer_lora_workspace_per_row: u64,
    embed_tokens: TokenEmbedding,
    stack: Stack,
    norm: Option<Tensor>,
    /// The LM head (dense, or NVFP4 under an NVFP4 load — sc-24140) and the device its weight
    /// lives on. Boxed: a projection plus a CUDA device handle would otherwise grow the provider's
    /// decoder enum past its other variant. `None` for encoder-only loads.
    lm_head: Option<Box<LmHead>>,
    /// The RoPE every layer uses on a uniform model — and Gemma 3 / Gemma 4's `sliding_attention`
    /// schedule.
    rope: Rope,
    /// Gemma 3 / Gemma 4's `full_attention` RoPE; `None` for every uniform architecture, whose
    /// layers all share [`CausalLm::rope`].
    rope_full: Option<Rope>,
    cfg: ModelConfig,
    dtype: DType,
    /// When `true` (`compute_dtype != weight_dtype`), projections preserve compact resident weight
    /// storage and upcast transiently per matmul via [`Projection::forward_upcast`].
    upcast_projections: bool,
    /// Explicit HF training buffer rounding; None preserves generation's F32 frequencies.
    training_frequency_storage: Option<DType>,
    device: Device,
    /// Per-layer compute device — every entry equals `device` for a single-device model, and differs
    /// when the model is **pipeline-sharded** across GPUs (contiguous layer blocks per device). Drives
    /// the cross-device hidden-state hand-off in the decoder loop; `Tensor::to_device` is a no-op clone
    /// when a layer already sits on the running device, so the single-device path stays zero-cost.
    layer_devices: Vec<Device>,
    quantized: bool,
    /// Gemma scales token embeddings by √hidden; `None` ⇒ no scaling.
    embed_scale: Option<f64>,
    /// Gemma-2 final-logit soft-cap; `None` ⇒ no cap.
    final_softcap: Option<f32>,
    /// Whether any layer reads its keys/values from an earlier one (Gemma 4 `num_kv_shared_layers`).
    /// Those are published per forward, so a continued (cached) generation is refused.
    kv_sharing: bool,
    /// How grouped-query attention is computed on the reference paths and on a growing step cache
    /// (story sc-24138): [`AttnFormulation::Gqa`] by default — the un-expanded `sdpa_gqa_causal`
    /// the static cache runs, so the reference loop and the fast path are the same arithmetic and
    /// token-identical by construction (as S4 made the Qwen3.5 hybrid's reference) — or
    /// [`AttnFormulation::Expanded`], the pre-migration `repeat_kv` + `sdpa` arithmetic, selected
    /// explicitly for a labelled comparison: it reproduces the pre-migration tree's numerics bit for
    /// bit (the sc-24138 goldens). The two differ by at most one bf16 ULP at attention-GEMM
    /// knife-edges (see sc-24132). A static step cache always attends un-expanded wherever the
    /// layer can; a layer that cannot (soft-cap, sliding window, MLA) keeps the expanded
    /// arithmetic whatever is selected.
    attn_formulation: AttnFormulation,
    /// Which KV cache [`StepModel::new_cache_for`] builds: [`KvCacheKind::Static`] (the default) or
    /// [`KvCacheKind::Growing`] (the reference concat, through the same seam).
    step_kv_cache: KvCacheKind,
    /// [`CausalLm::rope`] / [`CausalLm::rope_full`] with their inverse frequencies on the device:
    /// the device-positions path builds a step's RoPE tables from the staged positions with them
    /// (sc-24441).
    device_rope: DeviceRope,
    device_rope_full: Option<DeviceRope>,
    /// Whether a static step cache stages its positions on the device (sc-24441; see
    /// [`CausalLm::set_device_positions`]). Built from the process default
    /// ([`device_positions_default`](crate::primitives::device_positions_default)): on CUDA, where
    /// it is what makes the step capturable as a CUDA graph; off on the CPU, where the host path
    /// serves.
    device_positions: bool,
}

/// The LM head and the device its weight lives on (the last shard's, or the embedding's when
/// tied).
struct LmHead {
    projection: Projection,
    device: Device,
}

enum WeightsAccess<'a> {
    Shared(&'a Weights),
    Consuming(&'a mut Weights),
}

impl WeightsAccess<'_> {
    fn as_ref(&self) -> &Weights {
        match self {
            Self::Shared(w) => w,
            Self::Consuming(w) => w,
        }
    }
}

impl CausalLm {
    /// Build from a loaded checkpoint (dense). `prefix` is the weight-key prefix (`""` for a plain
    /// `*ForCausalLM`, e.g. `"language_model"` for a VLM-nested decoder).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: ModelConfig) -> Result<Self> {
        Self::from_weights_with(w, prefix, cfg, None)
    }

    /// Build from a loaded checkpoint, optionally quantizing the attention/MLP projections on load
    /// (GGML Q4/Q8). Embeddings, the LM head, and norms always stay dense. The compute dtype is the
    /// device default ([`compute_dtype`] — bf16 on GPU, f32 on CPU); use
    /// [`CausalLm::from_weights_dtype`] to pick it, [`CausalLm::from_weights_format`] for NVFP4.
    pub fn from_weights_with(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::from_weights_dtype(w, prefix, cfg, quant, compute_dtype(w.device()))
    }

    /// Build from a loaded checkpoint with its projections stored in `format` (sc-24140) — the
    /// one entry point for every [`ProjectionFormat`]: `None` keeps them dense, a GGML format
    /// quantizes the attention/MLP projections exactly as [`CausalLm::from_weights_with`] does
    /// (embeddings, head and norms dense), and **NVFP4** — whose format already proves the device
    /// is sm_120 — quantizes every attention (q/k/v/o, MLA's low-rank projections), MLP and
    /// MoE-expert projection **and the LM head** through [`Projection::load_eligible`], the shared
    /// NVFP4 loader: a projection whose shape the FP4 GEMM cannot serve (`N % 16 != 0`) stays
    /// dense and is reported under `dense` by [`CausalLm::weight_census`]. The decode GEMV
    /// (sc-24136) serves the ≤ 8-row decode forwards automatically. Embeddings, norms and MoE
    /// routers stay dense; a tied head is quantized from a copy of the embedding, which stays dense
    /// for the lookup.
    pub fn from_weights_format(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format,
            compute_dtype(w.device()),
            None,
            None,
            &EncoderLoadOptions::full(),
        )
    }

    /// Consuming variant of [`Self::from_weights_format`] that removes split/quantized layer
    /// source tensors from `w` immediately after building each layer so peak memory never retains
    /// all layers' unfused source weights alongside split copies (SW-7409).
    pub(crate) fn from_weights_format_consuming(
        w: &mut Weights,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        let dtype = compute_dtype(w.device());
        Self::from_weights_dtype_impl(
            WeightsAccess::Consuming(w),
            prefix,
            cfg,
            format,
            dtype,
            None,
            None,
            &EncoderLoadOptions::full(),
        )
    }

    /// Build from host-staged weights while materializing the resulting decoder on `device`.
    ///
    /// Packed MLX-affine checkpoints use this path so their source triples never occupy device
    /// memory alongside the resident QTensor representation. Dense tensors are copied to `device`
    /// once as they are installed; packed triples remain on their source device (normally CPU) and
    /// are repacked directly onto `device`.
    pub fn from_weights_on_device(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        device: &Device,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            compute_dtype(device),
            Some(device),
            None,
            &EncoderLoadOptions::full(),
        )
    }

    /// [`CausalLm::from_weights_on_device`] with an explicit compute `dtype` (sc-26266): host-staged
    /// weights are installed on `device` one tensor at a time — a projection quantized under
    /// `quant` lands there in its resident GGML form, so the dense checkpoint never occupies
    /// `device` beside it — and run in `dtype` rather than the device default.
    pub fn from_weights_on_device_dtype(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            Some(device),
            None,
            &EncoderLoadOptions::full(),
        )
    }

    /// Like [`CausalLm::from_weights_with`] but with an explicit dense compute `dtype` — the
    /// f16-vs-bf16 knob for CUDA dtype perf tuning (story 7263). Dequantized projections accumulate in
    /// this dtype too. Passing a dtype the backend can't run (e.g. f16 on CPU) surfaces at forward time.
    pub fn from_weights_dtype(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            None,
            None,
            &EncoderLoadOptions::full(),
        )
    }

    /// Build from a loaded checkpoint under explicit [`EncoderLoadOptions`] (skipping unused
    /// `lm_head` / `norm` weights and capping loaded layers at `max_layers` when requested).
    pub fn from_weights_with_options(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        Self::from_weights_dtype_with_options(
            w,
            prefix,
            cfg,
            quant,
            compute_dtype(w.device()),
            options,
        )
    }

    /// [`CausalLm::from_weights_dtype`] under explicit [`EncoderLoadOptions`].
    pub fn from_weights_dtype_with_options(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            None,
            None,
            options,
        )
    }

    /// [`CausalLm::from_weights_on_device_dtype`] under explicit [`EncoderLoadOptions`].
    pub fn from_weights_on_device_with_options(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
        device: &Device,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            Some(device),
            None,
            options,
        )
    }

    /// Build a host-streamed decoder for large text encoders (e.g. 32B MiniMax-H3, Z-Image) on
    /// memory-constrained GPUs: decoder layers stay on `Device::Cpu` (including packed `QTensor`
    /// blocks), embeddings stay host-resident (dense CPU or host-row [`QEmbedding`]), and each
    /// forward streams `window.max(1)` layers at a time to `device` via
    /// `LlamaLayer::copy_to_device`, drops the GPU copy after each window, and runs one teardown
    /// `device.synchronize()` at the end of the forward.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights_host_streamed(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
        device: &Device,
        window: usize,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        if cfg.moe.is_some() || cfg.gemma4_moe().is_some() {
            return Err(Error::Unsupported(
                "from_weights_host_streamed is not supported for Mixture-of-Experts models".into(),
            ));
        }
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            Some(device),
            Some(window.max(1)),
            options,
        )
    }

    /// Build a sequentially streamed decoder whose trunk (`embed_tokens`, final `norm`, optional
    /// `lm_head`) stays resident while decoder layers stream from `source` in `window_size`-layer
    /// windows (`SW-7428` / `OPT-1`).
    pub fn from_source_sequential(
        trunk: &Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
        window_size: usize,
    ) -> Result<Self> {
        Self::from_source_sequential_dtype(
            trunk,
            source,
            prefix,
            cfg,
            format,
            compute_dtype(trunk.device()),
            None,
            window_size,
            &EncoderLoadOptions::full(),
        )
    }

    /// [`CausalLm::from_source_sequential`] with explicit compute `dtype`, target device, and
    /// [`EncoderLoadOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_source_sequential_dtype(
        trunk: &Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
        base_dtype: DType,
        target_device: Option<&Device>,
        window_size: usize,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        Self::from_weights_dtype_impl_with_residency(
            WeightsAccess::Shared(trunk),
            prefix,
            cfg,
            format,
            base_dtype,
            target_device,
            None,
            Some((source, window_size.max(1))),
            options,
        )
    }

    /// Observation handle when loaded in sequential layer-streaming mode (`SW-7428` / `OPT-1`),
    /// or `None` for resident / host-streamed stacks.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match &self.stack {
            Stack::Sequential(s) => Some(s.observation()),
            Stack::Resident(_) | Stack::HostStreamed { .. } => None,
        }
    }

    /// Whether this decoder streams its layers sequentially from disk (`SW-7428` / `OPT-1`).
    pub fn is_sequential(&self) -> bool {
        self.stack.is_sequential()
    }

    pub(crate) fn bind_glimmer(
        &mut self,
        source: &std::sync::Arc<super::glimmer_source::Source>,
    ) -> Result<()> {
        let cfg = source.plan.config();
        let mode = source.plan.mode();
        let layout = self.kv_layout();
        match mode.kv(glimmer::Attention::Global) {
            GlimmerKv::Int4 => {
                layout.glimmer_int4_static_bytes(cfg, 1, 1)?;
            }
            GlimmerKv::Nvfp4 => {
                layout.glimmer_nvfp4_static_bytes(cfg, 1, 1)?;
            }
            GlimmerKv::Bf16 => {}
        }
        self.glimmer = Some((cfg, mode));
        self.glimmer_scratch = match source.plan.weights() {
            glimmer::source::Weights::Nvfp4(map) => map
                .matrices()
                .map(|(_, m)| {
                    crate::modelopt::glimmer::scratch_bytes(
                        m,
                        crate::modelopt::glimmer::MAX_ACTIVATION_ROWS,
                    ) as u64
                })
                .max()
                .unwrap_or(0),
            // A 64 MiB weight tile of a prompt's product, or the 16 MiB FP32 temporaries of a
            // vision or embedding tile, with their casts and outputs.
            glimmer::source::Weights::Int4(_) => 12 * (16 << 20),
            glimmer::source::Weights::Q8(_) => {
                // Vocabulary and the tiled gate/up GEMMs execute serially.
                let block =
                    GLIMMER_BLOCK * (4 * glimmer::VOCAB_SIZE + 8 * glimmer::INTERMEDIATE_SIZE);
                (block as u64).max(candle_layers::glimmer_q8::W8A16_WORKSPACE_BYTES)
            }
            _ => 0,
        };
        if let Stack::Sequential(stack) = &mut self.stack {
            stack.shard_plan.glimmer = Some(source.clone());
        }
        Ok(())
    }

    pub(crate) fn glimmer_mode(&self) -> GlimmerMode {
        self.glimmer.map_or(GlimmerMode::Bf16, |(_, mode)| mode)
    }

    /// The first decoder layer's query, key, output, gate and down products and the head: one
    /// per shape and format. The kernel probe multiplies them alone.
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn glimmer_probe_products(&self) -> [&Projection; 6] {
        let (Stack::Resident(layers), Some(head)) = (&self.stack, &self.lm_head) else {
            panic!("the kernel probe needs resident layers and their head")
        };
        let (Attention::Gqa(attention), Ffn::Dense(mlp)) = (&layers[0].attn, &layers[0].ffn) else {
            panic!("the kernel probe needs Glimmer layers")
        };
        let (QkvWeights::Separate(q, Some(kv)), GateUp::Separate(gate, _)) =
            (&attention.qkv, &mlp.gate_up)
        else {
            panic!("the kernel probe needs separate projections")
        };
        [q, kv.key(), &attention.o, gate, &mlp.down, &head.projection]
    }

    pub(crate) fn packed_glimmer_cache(&self) -> Option<glimmer::Config> {
        self.glimmer
            .filter(|(_, mode)| mode.kv(glimmer::Attention::Global) != GlimmerKv::Bf16)
            .map(|(cfg, _)| cfg)
    }

    pub(crate) fn bind_streamed_seals(&mut self, seals: &[core_llm::SourceSeal]) -> Result<()> {
        let Stack::Sequential(stack) = &mut self.stack else {
            return Err(Error::Config(
                "source pins require a sequential stack".into(),
            ));
        };
        stack.shard_plan.bind_seals(seals)
    }

    /// Active layer-streaming window size for a sequential decoder, or `None` when not sequential.
    pub fn stream_window_size(&self) -> Option<usize> {
        match &self.stack {
            Stack::Sequential(s) => Some(s.window_size()),
            Stack::Resident(_) | Stack::HostStreamed { .. } => None,
        }
    }

    /// Update the active streaming window size (clamped to `>= 1`) for a sequential decoder.
    pub fn set_stream_window_size(&self, window: usize) {
        if let Stack::Sequential(s) = &self.stack {
            s.set_window_size(window);
        }
    }

    /// The layer streaming window size when loaded via [`CausalLm::from_weights_host_streamed`],
    /// or `None` when layers are resident on device(s).
    pub fn host_stream_window(&self) -> Option<usize> {
        self.stack.window()
    }

    /// Update the layer streaming window size when loaded via
    /// [`CausalLm::from_weights_host_streamed`]. No-op on a resident stack.
    pub fn set_host_stream_window(&mut self, window: usize) {
        if let Stack::HostStreamed { window: w, .. } = &mut self.stack {
            *w = window.max(1);
        } else if let Stack::Sequential(s) = &self.stack {
            s.set_window_size(window);
        }
    }

    // Both device transitions below use one execution device. Rebind all
    // layers to the same view so streaming never transfers a unit per layer.
    fn move_glimmer_units(&mut self, device: &Device) -> Result<()> {
        let Some(unit) = &self.glimmer_embedding_unit else {
            return Ok(());
        };
        let embedding = unit.to_device(device)?;
        let qk = glimmer_rms::head_unit(&embedding, self.cfg.head_dim as usize, device)?;
        match &mut self.stack {
            Stack::Resident(layers) | Stack::HostStreamed { layers, .. } => {
                for layer in layers {
                    if let Attention::Gqa(a) = &mut layer.attn {
                        a.glimmer_qk_unit = Some(qk.clone());
                    }
                }
            }
            Stack::Sequential(stack) => stack.glimmer_qk_unit = Some(qk),
        }
        self.glimmer_embedding_unit = Some(embedding);
        Ok(())
    }

    /// Transition a CPU-loaded stack into host-streamed mode targeting `device` with the given
    /// layer window, rebuilding device RoPE caches and migrating final norm / optional `lm_head`
    /// onto `device` while keeping layers host-resident.
    pub fn prepare_host_streamed(&mut self, device: &Device, window: usize) -> Result<()> {
        if self.glimmer_lora_workspace_per_row != 0 && !self.device.same_device(device) {
            return Err(Error::Unsupported(
                "cannot move a Glimmer adapter to a different device".into(),
            ));
        }
        let layers = match std::mem::replace(&mut self.stack, Stack::Resident(Vec::new())) {
            Stack::Resident(layers) | Stack::HostStreamed { layers, .. } => layers,
            Stack::Sequential(s) => {
                self.stack = Stack::Sequential(s);
                return Err(Error::Unsupported(
                    "prepare_host_streamed is not supported for sequential disk-streamed stacks"
                        .into(),
                ));
            }
        };
        let n = layers.len();
        self.stack = Stack::HostStreamed {
            layers,
            window: window.max(1),
        };
        if let Some(norm) = &mut self.norm {
            *norm = norm.to_device(device)?;
        }
        if let Some(head) = &mut self.lm_head {
            head.projection = head.projection.copy_to_device(device)?;
            head.device = device.clone();
        }
        self.move_glimmer_units(device)?;
        self.device = device.clone();
        self.layer_devices = vec![device.clone(); n];
        self.device_rope = DeviceRope::new(&self.rope, device)?;
        self.device_rope_full = self
            .rope_full
            .as_ref()
            .map(|r| DeviceRope::new(r, device))
            .transpose()?;
        self.device_positions = false;
        Ok(())
    }

    /// `true` when the token embedding table is stored quantized (host-row `QEmbedding`).
    pub fn is_embedding_quantized(&self) -> bool {
        matches!(self.embed_tokens, TokenEmbedding::Quantized { .. })
    }

    /// Quantize every dense decoder-layer projection to `quant` (GGML `Q4_0`/`Q8_0`) onto
    /// `device` and move embeddings, norms, already-quantized projections, and optional `lm_head`
    /// onto `device` (CPU-staged quantize-onto-GPU path, e.g. FLUX.2).
    pub fn quantize_onto(&mut self, quant: QuantSpec, device: &Device) -> Result<()> {
        if self.glimmer_lora_workspace_per_row != 0 {
            return Err(Error::Unsupported(
                "cannot requantize an adapted Glimmer base".into(),
            ));
        }
        if let TokenEmbedding::Dense(w) = &mut self.embed_tokens {
            *w = w.to_device(device)?;
        }
        if let Some(norm) = &mut self.norm {
            *norm = norm.to_device(device)?;
        }
        if let Some(head) = &mut self.lm_head {
            head.projection = head.projection.copy_to_device(device)?;
            head.device = device.clone();
        }
        let layers = match &mut self.stack {
            Stack::Resident(layers) => layers,
            Stack::HostStreamed { .. } | Stack::Sequential(_) => {
                return Err(Error::Unsupported(
                    "quantize_onto is not supported for streamed stacks".into(),
                ));
            }
        };
        for layer in layers.iter_mut() {
            layer.quantize_onto(quant, device)?;
        }
        self.move_glimmer_units(device)?;
        self.device = device.clone();
        self.layer_devices.fill(device.clone());
        self.device_rope = DeviceRope::new(&self.rope, device)?;
        self.device_rope_full = self
            .rope_full
            .as_ref()
            .map(|r| DeviceRope::new(r, device))
            .transpose()?;
        self.device_positions = crate::primitives::device_positions_default(device);
        self.quantized = true;
        Ok(())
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

    /// [`CausalLm::from_weights_encoder`] with an explicit compute `dtype`.
    pub fn from_weights_encoder_dtype(
        w: &Weights,
        cfg: ModelConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
        policy: &TapPolicy,
    ) -> Result<Self> {
        let options = EncoderLoadOptions::for_tap_policy(policy, cfg.num_layers)
            .map_err(|e| Error::Config(e.to_string()))?;
        Self::from_weights_dtype_with_options(w, "", cfg, quant, dtype, &options)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights_dtype_impl(
        w_access: WeightsAccess<'_>,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
        base_dtype: DType,
        target_device: Option<&Device>,
        host_stream_window: Option<usize>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        Self::from_weights_dtype_impl_with_residency(
            w_access,
            prefix,
            cfg,
            format,
            base_dtype,
            target_device,
            host_stream_window,
            None,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights_dtype_impl_with_residency(
        mut w_access: WeightsAccess<'_>,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
        base_dtype: DType,
        target_device: Option<&Device>,
        host_stream_window: Option<usize>,
        sequential_source: Option<(crate::residency::StreamedWeightsSource, usize)>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let num_layers_to_load = options
            .resolve_num_layers(cfg.num_layers)
            .map_err(|e| Error::Config(e.to_string()))?;

        let (weight_dtype, dtype) = resolve_candle_dtypes(base_dtype, options.compute_precision);
        let upcast_projections = dtype != weight_dtype;
        let quant_mode = if options.prefer_dequant_forward {
            QuantizedMode::Dequant
        } else {
            QuantizedMode::Matmul
        };
        let host_streamed = host_stream_window.is_some();
        let sequential = sequential_source.is_some();

        // NVFP4 also quantizes the LM head (sc-24140); a GGML format keeps it dense, as before.
        let nvfp4 = format.filter(|f| f.is_nvfp4());
        // Host-streamed layers are built on CPU (including packed `QTensor` blocks) and copied onto
        // `device` per window during forward; resident layers target `target_device`.
        let layer_target: Option<&Device> = if host_streamed {
            Some(&Device::Cpu)
        } else {
            target_device
        };

        let header_keys = match &sequential_source {
            Some((source, _)) => Some(source.header_keys()?),
            None => None,
        };
        // **Gemma-2 / Gemma-3** norms are `(1 + weight)`; fold the +1 into the stored weight so the
        // standard `rms_norm` applies it. (Llama / Qwen3 / Qwen2.5-VL / GLM-4 / ChatGLM3 and
        // **Gemma 4** norm weights are standard RMSNorm — used verbatim.)
        let norm_offset = cfg.architecture.norm_unit_offset();
        // Every Gemma generation shares the sqrt(hidden) embedding scale and the GeGLU MLP.
        let gemma = cfg.architecture.is_gemma();

        let (device, layout, embed_tokens, norm, lm_head, mut loaded_any_quantized) = {
            let w = w_access.as_ref();
            let device = target_device.cloned().unwrap_or_else(|| w.device().clone());
            let layout = resolve_checkpoint_layout_from_keys(
                |k| w.contains(k) || header_keys.as_ref().is_some_and(|keys| keys.contains(k)),
                prefix,
                &cfg,
                options,
            );
            let head_key = &layout.head_key;
            let req_compute = |key: &str, dev: Option<&Device>| -> Result<Tensor> {
                dense_tensor(w, key, dtype, dev)
            };
            let norm_w_dev = |key: &str, dev: Option<&Device>| -> Result<Tensor> {
                let t = req_compute(key, dev)?;
                if norm_offset {
                    Ok(t.affine(1.0, 1.0)?)
                } else {
                    Ok(t)
                }
            };

            let embed_key = &layout.embed_key;
            let embed_base = embed_key.strip_suffix(".weight").unwrap_or(embed_key);
            let embed_scales_key = format!("{embed_base}.scales");
            let embed_device = if options.cpu_pinned_embeddings || host_streamed {
                Some(&Device::Cpu)
            } else {
                target_device
            };
            let embed_params =
                (cfg.vocab_size.max(0) as u64).saturating_mul(cfg.hidden_size.max(0) as u64);
            let mut loaded_any_quantized = format.is_some()
                || cfg.quantization.is_some()
                || header_keys.as_ref().is_some_and(|keys| {
                    keys.iter()
                        .any(|k| k.ends_with(".scales") || k.ends_with(".weight_scale"))
                });
            let embed_tokens = if let Some(op) = w.native_embedding_weight(embed_key, dtype)? {
                if op.dims() != (cfg.vocab_size as usize, cfg.hidden_size as usize) {
                    return Err(Error::Config(format!(
                        "{embed_key}: unexpected native embedding shape {:?}",
                        op.dims()
                    )));
                }
                loaded_any_quantized = true;
                TokenEmbedding::Native(op)
            } else if let Some(source) = w.plain(embed_key)? {
                if is_ggml_block_tensor(source) {
                    loaded_any_quantized = true;
                    let is_q8_stored = crate::primitives::quant::ggml_block_storage(
                        source.dtype() == DType::U8,
                        source.dims(),
                    )
                    .is_some_and(|(dt, _, _)| dt == candle_core::quantized::GgmlDType::Q8_0);
                    if is_q8_stored {
                        TokenEmbedding::Q8 {
                            inner: crate::primitives::quant::Q8RowEmbedding::from_stored(
                                embed_key,
                                source,
                                embed_device.unwrap_or(&device),
                            )?,
                            params: embed_params,
                        }
                    } else {
                        let qt = from_ggml_block_tensor(source, &Device::Cpu)?;
                        TokenEmbedding::Quantized {
                            inner: QEmbedding::from_qtensor(qt, dtype)?,
                            params: embed_params,
                        }
                    }
                } else if w.contains(&embed_scales_key) {
                    loaded_any_quantized = true;
                    let scales = w.require(&embed_scales_key)?;
                    let biases = w.require(&format!("{embed_base}.biases"))?;
                    let Some((_, group_size)) = infer_mlx_affine_geometry(
                        source.dtype() == DType::U32,
                        source.dims2()?,
                        scales.dims2()?,
                        biases.dims2()?,
                        Some(cfg.hidden_size as usize),
                        format
                            .and_then(ProjectionFormat::ggml)
                            .map(|q| (q.bits() as usize, q.group_size())),
                    ) else {
                        return Err(Error::Config(format!(
                            "cannot infer MLX affine geometry for embedding `{embed_key}`: \
                             weight={:?}, scales={:?}, biases={:?}",
                            source.shape(),
                            scales.shape(),
                            biases.shape()
                        )));
                    };
                    TokenEmbedding::Quantized {
                        inner: QEmbedding::from_packed_dtype_gs(
                            source,
                            scales,
                            biases,
                            &Device::Cpu,
                            dtype,
                            group_size,
                        )?,
                        params: embed_params,
                    }
                } else {
                    TokenEmbedding::Dense(dense_tensor(w, embed_key, weight_dtype, embed_device)?)
                }
            } else {
                TokenEmbedding::Dense(dense_tensor(w, embed_key, weight_dtype, embed_device)?)
            };

            let norm = if !options.load_final_norm
                || (layout.final_norm_optional && !w.contains(&layout.final_norm_key))
            {
                None
            } else {
                Some(norm_w_dev(&layout.final_norm_key, target_device)?)
            };
            let lm_head = if !options.load_lm_head {
                None
            } else {
                let (head_projection, head_device) = if cfg.tie_word_embeddings {
                    let head_dev = embed_tokens.device(&device);
                    let proj_head =
                        match w.native_projection(embed_key, weight_dtype, &head_dev, None)? {
                            Some(op) => op,
                            None => match &embed_tokens {
                                TokenEmbedding::Native(_) => {
                                    return Err(Error::Config(format!(
                                        "{embed_key}: missing tied native head"
                                    )))
                                }
                                TokenEmbedding::Dense(t) => {
                                    Projection::load_eligible(t.clone(), None, nvfp4)?
                                }
                                TokenEmbedding::Q8 { .. } | TokenEmbedding::Quantized { .. } => {
                                    let head_format = cfg.tensor_format(embed_key, format);
                                    projection_from_weights(
                                        w,
                                        embed_key,
                                        false,
                                        weight_dtype,
                                        head_format.as_ref(),
                                        quant_mode,
                                        Some(cfg.hidden_size as usize),
                                        Some(&device),
                                    )?
                                }
                            },
                        };
                    let dev = if matches!(
                        embed_tokens,
                        TokenEmbedding::Native(_)
                            | TokenEmbedding::Q8 { .. }
                            | TokenEmbedding::Quantized { .. }
                    ) {
                        device.clone()
                    } else {
                        head_dev
                    };
                    (proj_head, dev)
                } else {
                    let head_dev = target_device.unwrap_or(w.tensor_device(head_key)?);
                    let head_base = head_key.strip_suffix(".weight").unwrap_or(head_key);
                    let head_scales = format!("{head_base}.scales");
                    let head_is_quant = w.contains(&head_scales)
                        || w.plain(head_key)?.is_some_and(is_ggml_block_tensor);
                    let projection = if head_is_quant {
                        loaded_any_quantized = true;
                        let head_format = cfg.tensor_format(head_key, format);
                        projection_from_weights(
                            w,
                            head_key,
                            false,
                            weight_dtype,
                            head_format.as_ref(),
                            quant_mode,
                            Some(cfg.hidden_size as usize),
                            Some(head_dev),
                        )?
                    } else if let Some(p) =
                        w.checkpoint_projection(head_key, weight_dtype, head_dev, None)?
                    {
                        p
                    } else {
                        Projection::load_eligible(
                            dense_tensor(w, head_key, weight_dtype, Some(head_dev))?,
                            None,
                            nvfp4,
                        )?
                    };
                    (projection, head_dev.clone())
                };
                Some(Box::new(LmHead {
                    device: head_device,
                    projection: head_projection,
                }))
            };
            Ok::<_, Error>((
                device,
                layout,
                embed_tokens,
                norm,
                lm_head,
                loaded_any_quantized,
            ))
        }?;
        if let WeightsAccess::Consuming(wm) = &mut w_access {
            if matches!(
                embed_tokens,
                TokenEmbedding::Native(_)
                    | TokenEmbedding::Q8 { .. }
                    | TokenEmbedding::Quantized { .. }
            ) {
                wm.remove_tensor(&layout.embed_key);
            }
            if !cfg.tie_word_embeddings {
                wm.remove_tensor(&layout.head_key);
            }
            wm.release_blocks();
        }
        let decoder_root = layout.layers_root.clone();

        // Share one FP32 unit vector across embedding and every decoder layer,
        // including sequential windows. No per-step scale allocations.
        let glimmer_embedding_unit = (cfg.architecture == Architecture::Glimmer)
            .then(|| Tensor::ones(cfg.hidden_size as usize, DType::F32, &device))
            .transpose()?;
        let glimmer_qk_unit = glimmer_embedding_unit
            .as_ref()
            .map(|u| glimmer_rms::head_unit(u, cfg.head_dim as usize, &device))
            .transpose()?;
        let (stack, layer_devices) = if let Some((source, window_size)) = sequential_source {
            let shard_plan = source.resolve_shard_plan()?;
            let stack = Stack::Sequential(Box::new(LlamaSequentialStack {
                glimmer_qk_unit,
                glimmer_lora: Vec::new(),
                shard_plan,
                decoder_root,
                num_layers: num_layers_to_load,
                weight_dtype,
                dtype,
                format: format.cloned(),
                quant_mode,
                upcast_projections,
                device: device.clone(),
                window_size: std::sync::atomic::AtomicUsize::new(window_size.max(1)),
                observation: std::sync::Arc::new(crate::residency::StreamObservation::default()),
            }));
            (stack, vec![device.clone(); num_layers_to_load])
        } else {
            let mut layers = Vec::with_capacity(num_layers_to_load);
            for i in 0..num_layers_to_load {
                let mut consumed = Vec::new();
                let mut layer = build_llama_layer(
                    w_access.as_ref(),
                    &decoder_root,
                    &cfg,
                    weight_dtype,
                    dtype,
                    format,
                    quant_mode,
                    layer_target,
                    glimmer_qk_unit.as_ref(),
                    upcast_projections,
                    i,
                    &mut loaded_any_quantized,
                    Some(&mut consumed),
                )?;
                // Direct sharded loads inherit each tensor's own device.
                if layer_target.is_none() {
                    if let (Some(unit), Attention::Gqa(a)) =
                        (&glimmer_embedding_unit, &mut layer.attn)
                    {
                        a.glimmer_qk_unit = Some(glimmer_rms::head_unit(
                            unit,
                            a.head_dim,
                            layer.input_ln.device(),
                        )?);
                    }
                }
                layers.push(layer);
                if let WeightsAccess::Consuming(wm) = &mut w_access {
                    for key in consumed {
                        wm.remove_tensor(&key);
                    }
                    wm.release_blocks();
                }
            }
            let layer_devices: Vec<Device> = if host_streamed {
                vec![device.clone(); layers.len()]
            } else {
                layers.iter().map(|l| l.input_ln.device().clone()).collect()
            };
            let stack = match host_stream_window {
                Some(window) => Stack::HostStreamed { layers, window },
                None => Stack::Resident(layers),
            };
            (stack, layer_devices)
        };

        let (rope, rope_full) = match cfg.gemma4.as_deref() {
            Some(g) => (
                g.for_type(LayerAttentionType::Sliding).build_rope(),
                Some(g.for_type(LayerAttentionType::Full).build_rope()),
            ),
            None if cfg.architecture == Architecture::Glimmer => (
                Rope::glimmer(cfg.head_dim as usize, cfg.rope_theta, &device)?,
                None,
            ),
            None => (cfg.build_rope(), None),
        };
        let device_rope = DeviceRope::new(&rope, &device)?;
        let device_rope_full = rope_full
            .as_ref()
            .map(|r| DeviceRope::new(r, &device))
            .transpose()?;
        let device_positions =
            !host_streamed && !sequential && crate::primitives::device_positions_default(&device);
        Ok(Self {
            glimmer_embedding_unit,
            glimmer_lora_workspace_per_row: 0,
            glimmer: None,
            glimmer_scratch: 0,
            embed_tokens,
            stack,
            norm,
            lm_head,
            rope,
            rope_full,
            dtype,
            upcast_projections,
            training_frequency_storage: None,
            device,
            layer_devices,
            quantized: loaded_any_quantized,
            embed_scale: gemma.then(|| (cfg.hidden_size as f64).sqrt()),
            final_softcap: cfg.final_logit_softcap,
            kv_sharing: cfg
                .gemma4
                .as_deref()
                .is_some_and(|g| g.first_kv_shared_layer().is_some()),
            cfg,
            attn_formulation: AttnFormulation::Gqa,
            step_kv_cache: KvCacheKind::Static,
            device_rope,
            device_rope_full,
            device_positions,
        })
    }

    /// Load a plain (`*ForCausalLM`) decoder from `dir`, **pipeline-sharded** across `devices` in
    /// contiguous layer blocks, computing in `dtype` — for a model too large to fit on any single GPU
    /// (e.g. splitting across 2×24GB cards). Layer block `b` of `L` layers goes on `devices[b]`, the
    /// token embeddings + first input on `devices[0]`, the final norm + LM head on the last device, and
    /// the decoder hands the hidden state across each boundary. The sharded [`Weights`] loader streams
    /// each file through host memory, so no single GPU ever holds more than its own shard. Dense only —
    /// quantize-on-load is not combined with sharding (use one *or* the other to fit). `devices` must be
    /// non-empty; a single-element slice is an ordinary single-GPU load.
    pub fn from_dir_sharded(
        dir: impl AsRef<std::path::Path>,
        cfg: ModelConfig,
        dtype: DType,
        devices: &[Device],
    ) -> Result<Self> {
        if devices.is_empty() {
            return Err(crate::error::Error::Msg(
                "from_dir_sharded: needs at least one device".into(),
            ));
        }
        let plan = shard_plan(devices, cfg.num_layers);
        let w = Weights::from_dir_sharded(dir, devices[0].clone(), plan)?;
        Self::from_weights_dtype(&w, "", cfg, None, dtype)
    }

    /// The devices this model's layers live on, in layer order (all equal unless pipeline-sharded).
    pub fn layer_devices(&self) -> &[Device] {
        &self.layer_devices
    }

    /// The resident device of every layer projection and optional LM head whose storage exposes a
    /// direct device handle (dense, quantized `QTensor`, and checkpoint-native projections).
    pub fn projection_devices(&self) -> Vec<Device> {
        fn push_proj(out: &mut Vec<Device>, p: &Projection) {
            if let Some(dev) = p.device() {
                out.push(dev);
            }
        }
        let mut out = Vec::new();
        if let Some(lm_head) = &self.lm_head {
            push_proj(&mut out, &lm_head.projection);
        }
        if let Some(layers) = self.stack.resident_layers() {
            for layer in layers {
                match &layer.attn {
                    Attention::Gqa(a) => {
                        match &a.qkv {
                            QkvWeights::Separate(q, kv) => {
                                push_proj(&mut out, q);
                                if let Some(kv) = kv {
                                    push_proj(&mut out, kv.key());
                                    if let Some(v) = kv.value() {
                                        push_proj(&mut out, v);
                                    }
                                }
                            }
                            QkvWeights::Fused(qkv) => push_proj(&mut out, qkv),
                        }
                        push_proj(&mut out, &a.o);
                        if let Some(gate) = &a.glimmer_gate {
                            push_proj(&mut out, gate);
                        }
                    }
                    Attention::Mla(a) => {
                        for p in [&a.q_proj, &a.q_a_proj, &a.q_b_proj].into_iter().flatten() {
                            push_proj(&mut out, p);
                        }
                        for p in [&a.kv_a_proj, &a.kv_b_proj, &a.o_proj] {
                            push_proj(&mut out, p);
                        }
                    }
                }
                let push_mlp = |out: &mut Vec<Device>, mlp: &LlamaMlp| {
                    match &mlp.gate_up {
                        GateUp::Separate(g, u) => {
                            push_proj(out, g);
                            push_proj(out, u);
                        }
                        GateUp::Fused(gu) => push_proj(out, gu),
                    }
                    push_proj(out, &mlp.down);
                };
                match &layer.ffn {
                    Ffn::Dense(mlp) => push_mlp(&mut out, mlp),
                    Ffn::Gemma4Moe { dense, moe, .. } => {
                        push_mlp(&mut out, dense);
                        moe.push_devices(&mut out);
                    }
                    Ffn::Moe(_) => {}
                }
            }
        }
        out
    }

    /// The model config.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Whether the projections were quantized on load.
    pub fn is_quantized(&self) -> bool {
        self.quantized
    }

    /// The loaded model's resident weight set (sc-24140): every projection by the kind it actually
    /// became — attention, MLP, MoE experts and the LM head — plus every other resident weight
    /// tensor (embeddings, norms, routers, Gemma 4's layer scalars) under `other`. Under an NVFP4
    /// load a projection whose shape the FP4 GEMM cannot serve is counted under `dense`, never
    /// under `nvfp4`. A dense tied head *is* the embedding tensor, so its storage is counted once.
    pub fn weight_census(&self) -> WeightCensus {
        let mut census = WeightCensus::default();
        let head_is_embedding = self.cfg.tie_word_embeddings
            && matches!(self.embed_tokens, TokenEmbedding::Dense(_))
            && self
                .lm_head
                .as_ref()
                .is_some_and(|head| matches!(head.projection, Projection::Dense(_)));
        if !head_is_embedding {
            self.embed_tokens.record_census(&mut census);
        }
        if let Some(lm_head) = &self.lm_head {
            census.projections.record(&lm_head.projection);
        }
        if let Some(norm) = &self.norm {
            census.record_tensor(norm);
        }
        if let Some(layers) = self.stack.resident_layers() {
            for layer in layers {
                layer.record(&mut census);
            }
        } else if let Stack::Sequential(stack) = &self.stack {
            for factors in &stack.glimmer_lora {
                factors.record(&mut census);
            }
        }
        census
    }

    /// The body tier's quantization (excluding a prepared Gemma 4 tier's 8-bit vocabulary head).
    pub(crate) fn resident_quantization(&self) -> core_llm::ResidentQuantization {
        let mut projections = self.weight_census().projections;
        if self.cfg.is_gemma4() {
            if let Some(lm_head) = &self.lm_head {
                if !self.cfg.stored_overrides.is_empty()
                    || matches!(
                        self.embed_tokens,
                        TokenEmbedding::Native(_)
                            | TokenEmbedding::Q8 { .. }
                            | TokenEmbedding::Quantized { .. }
                    )
                {
                    let mut own = crate::primitives::projection::ProjectionCensus::default();
                    own.record(&lm_head.projection);
                    if own.ggml.count > 0 && projections.ggml.count > own.ggml.count {
                        projections.ggml.count -= own.ggml.count;
                        projections.ggml_8bit = projections.ggml_8bit.saturating_sub(own.ggml_8bit);
                        projections.ggml_4bit = projections.ggml_4bit.saturating_sub(own.ggml_4bit);
                    }
                }
            }
        }
        projections.resident_quantization()
    }

    /// Whether the token embedding stays resident on this decoder's execution device (zero DtoH copy).
    pub(crate) fn embedding_on_device(&self) -> bool {
        self.embed_tokens.is_device_resident(&self.device)
    }

    /// Number of decoder layers actually loaded (`cfg.num_layers` for a full load, or `max_layers`
    /// for a partial encoder load).
    pub fn loaded_layers(&self) -> usize {
        self.stack.len()
    }

    /// Whether the final RMSNorm (`model.norm`) was loaded.
    pub fn has_final_norm(&self) -> bool {
        self.norm.is_some()
    }

    /// Whether the output LM head (`lm_head`) was loaded.
    pub fn has_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    fn require_norm(&self) -> Result<&Tensor> {
        self.norm.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "final RMSNorm (`model.norm`) was not loaded (EncoderLoadOptions::load_final_norm = false)"
                    .into(),
            )
        })
    }

    fn require_lm_head(&self) -> Result<&LmHead> {
        self.lm_head.as_deref().ok_or_else(|| {
            Error::Unsupported(
                "output head (`lm_head`) was not loaded (EncoderLoadOptions::load_lm_head = false)"
                    .into(),
            )
        })
    }

    fn require_causal_capable(&self, entrypoint: &str) -> Result<()> {
        check_causal_entrypoint_for_config(&self.cfg, entrypoint)
    }

    /// Whether this decoder uses `num_kv_shared_layers` (tail layers sharing donor K/V within one
    /// forward).
    pub fn uses_kv_sharing(&self) -> bool {
        self.kv_sharing
    }

    /// Whether this decoder supports [`Self::decode_logits_per_seq`] continuous batching.
    pub fn is_continuous_capable(&self) -> bool {
        let Stack::Resident(layers) = &self.stack else {
            return false;
        };
        self.lm_head.is_some()
            && !self.cfg.is_gemma4()
            && !self.cfg.architecture.is_gemma3()
            && !self.kv_sharing
            && !is_bidirectional_all_config(&self.cfg)
            && !self.cfg.is_mla()
            && layers
                .iter()
                .all(|l| matches!(&l.attn, Attention::Gqa(a) if a.sliding_window.is_none()))
    }

    /// The device the model lives on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn prefill_chunk(&self) -> Option<usize> {
        if self.cfg.architecture == Architecture::Glimmer {
            Some(GLIMMER_BLOCK)
        } else {
            crate::models::qwen35::qwen4::small_prefill_chunk()
        }
    }

    /// A fresh contiguous KV cache sized for this model.
    pub fn new_cache(&self) -> ContiguousKvCache {
        ContiguousKvCache::with_layout(&self.kv_layout())
    }

    /// A fresh single-sequence [`PagedKvCache`] sized for this model, backed by its own
    /// `block_size`-token block pool — the ragged-batch / prefix-sharing cache (story 7257). Drive it
    /// through [`generate_with_cache`](crate::decode::generate_with_cache); pack concurrent sequences
    /// as separate caches over a shared [`BlockPool`](crate::primitives::BlockPool).
    pub fn new_paged_cache(&self, block_size: usize) -> PagedKvCache {
        PagedKvCache::new(self.loaded_layers(), block_size)
    }

    /// The per-layer KV geometry the step seam allocates and admission prices (sc-24138): each
    /// layer's own KV-head count and head widths (Gemma 4's layer types disagree on both;
    /// DeepSeek-V2's materialized MLA caches full-head `qk_nope + qk_rope` keys beside
    /// `v_head_dim` values), on the layer's own device; `None` for a Gemma 4 KV-shared tail layer,
    /// which caches nothing.
    pub fn kv_layout(&self) -> KvLayout {
        kv_layout_for_config(
            &self.cfg,
            self.dtype,
            &self.layer_devices[..self.loaded_layers()],
        )
    }

    /// The most bytes the routed experts of any layer allocate for a forward of up to `rows` token
    /// rows ([`SparseMoe::forward_bytes`](crate::primitives::moe::SparseMoe::forward_bytes);
    /// sc-24440) — `0` for a dense model.
    pub(crate) fn moe_forward_bytes(&self, rows: usize) -> u64 {
        match &self.stack {
            Stack::Resident(layers) | Stack::HostStreamed { layers, .. } => layers
                .iter()
                .filter_map(|l| match &l.ffn {
                    Ffn::Moe(m) => Some(m.forward_bytes(rows)),
                    Ffn::Gemma4Moe { moe, .. } => Some(moe.forward_bytes(rows)),
                    Ffn::Dense(_) => None,
                })
                .max()
                .unwrap_or(0),
            Stack::Sequential(stream) => {
                if let Some(moe) = self
                    .cfg
                    .moe
                    .filter(|m| stream.num_layers > m.first_k_dense_replace)
                {
                    let hidden = self.cfg.hidden_size.max(0) as u64;
                    let inter = moe.moe_intermediate_size.max(0) as u64;
                    let top_k = moe.num_experts_per_tok.max(1) as u64;
                    let elem = self.dtype.size_in_bytes() as u64;
                    (rows as u64)
                        .saturating_mul(top_k)
                        .saturating_mul(inter.saturating_mul(2).saturating_add(hidden))
                        .saturating_mul(elem)
                } else if let Some(moe) = self.cfg.gemma4_moe().filter(|_| stream.num_layers > 0) {
                    let hidden = self.cfg.hidden_size.max(0) as u64;
                    let inter = moe.moe_intermediate_size.max(0) as u64;
                    let top_k = moe.top_k_experts.max(1) as u64;
                    let elem = self.dtype.size_in_bytes() as u64;
                    (rows as u64)
                        .saturating_mul(top_k)
                        .saturating_mul(inter.saturating_mul(2).saturating_add(hidden))
                        .saturating_mul(elem)
                } else {
                    0
                }
            }
        }
    }

    /// Bytes [`new_static_cache`](Self::new_static_cache) preallocates for `capacity` positions —
    /// the term admission charges for the static KV cache (E6). Saturating.
    pub fn static_kv_bytes(&self, capacity: usize) -> usize {
        let layout = self.kv_layout();
        match self.glimmer {
            Some((
                cfg,
                GlimmerMode::Int4 {
                    kv: GlimmerKv::Int4,
                    ..
                },
            )) => layout
                .glimmer_int4_static_bytes(cfg, 1, capacity)
                .unwrap_or(usize::MAX),
            Some((
                cfg,
                GlimmerMode::Nvfp4 {
                    kv: GlimmerKv::Nvfp4,
                },
            )) => layout
                .glimmer_nvfp4_static_bytes(cfg, 1, capacity)
                .unwrap_or(usize::MAX),
            _ => layout.static_bytes(capacity),
        }
    }

    /// A step-seam cache whose caching layers are **preallocated** static KV buffers holding
    /// `capacity` positions (story sc-24132's cache, per layer). A `capacity` of zero is
    /// [`Error::Msg`]; one past `max_position_embeddings` is [`Error::KvCapacityExceeded`] — both
    /// refused before anything is allocated.
    pub fn new_static_cache(&self, capacity: usize) -> Result<StepKvCache> {
        self.new_static_cache_batched(1, capacity)
    }

    /// [`Self::new_static_cache`] for `batch` uniform sequences sharing one preallocated static
    /// cache (e.g. YuE Stage 2 teacher-forced chunk groups).
    pub fn new_static_cache_batched(&self, batch: usize, capacity: usize) -> Result<StepKvCache> {
        let max_positions = usize::try_from(self.cfg.max_position_embeddings).unwrap_or(0);
        if max_positions > 0 && capacity > max_positions {
            return Err(Error::KvCapacityExceeded {
                requested: capacity,
                capacity: max_positions,
            });
        }
        let layout = self.kv_layout();
        let cache = match self.glimmer {
            Some((
                cfg,
                GlimmerMode::Int4 {
                    kv: GlimmerKv::Int4,
                    ..
                },
            )) => StepKvCache::glimmer_int4_preallocated(cfg, &layout, batch, capacity),
            Some((
                cfg,
                GlimmerMode::Nvfp4 {
                    kv: GlimmerKv::Nvfp4,
                },
            )) => StepKvCache::glimmer_nvfp4_preallocated(cfg, &layout, batch, capacity),
            _ => StepKvCache::preallocated_batched(&layout, batch, capacity),
        }?;
        if self.device_positions_active() {
            cache.with_device_positions()
        } else {
            Ok(cache)
        }
    }

    /// Select whether a static step cache stages its positions on the device (sc-24441): the
    /// RoPE tables built from device positions, the K/V written at a device-held index and
    /// attention through the length-aware [`candle_quant_kernels::decode_attention()`] — the path
    /// a CUDA graph can replay, and the one the eager static path runs too, so graphs on and off
    /// are the same arithmetic. The process default ([`crate::primitives::DEVICE_POSITIONS_DEFAULT`])
    /// turns it on on CUDA; on the CPU it is off by default (the host
    /// path serves) and can be switched on to exercise the same logic. Applies to caches built
    /// afterwards, and only when the model supports it ([`CausalLm::device_positions_support`]).
    pub fn set_device_positions(&mut self, on: bool) {
        self.device_positions = on;
    }

    /// Whether static step caches are asked to stage device positions (the setting).
    pub fn device_positions(&self) -> bool {
        self.device_positions
    }

    /// Why this decoder's step cannot run on device positions, as a stable label (`Ok` when it
    /// can): a Gemma 4 KV-sharing tail cannot continue a cached generation at all
    /// (`kv_shared_layers`), a pipeline-sharded stack spans devices one position buffer cannot
    /// serve (`pipeline_sharded`), and the length-aware attention takes F32/BF16 operands no wider
    /// than [`candle_quant_kernels::DECODE_ATTN_MAX_HEAD_DIM`] and must compile on the device
    /// (`decode_attention_dtype`, `decode_attention_head_dim`, `decode_attention_unavailable`).
    pub fn device_positions_support(&self) -> std::result::Result<(), &'static str> {
        if self.cfg.architecture == Architecture::Glimmer {
            return Err("windowed_kv");
        }
        if self.stack.is_host_streamed() {
            return Err("host_streamed");
        }
        if self.stack.is_sequential() {
            return Err("sequential_layer_residency");
        }
        if self.kv_sharing {
            return Err("kv_shared_layers");
        }
        if self
            .layer_devices
            .iter()
            .any(|d| !d.same_device(&self.device))
        {
            return Err("pipeline_sharded");
        }
        if !candle_quant_kernels::decode_attention::served_dtype(self.dtype) {
            return Err("decode_attention_dtype");
        }
        let widest = self
            .kv_layout()
            .layers
            .iter()
            .flatten()
            .map(|l| l.key_dim.max(l.value_dim))
            .max()
            .unwrap_or(0);
        if widest > candle_quant_kernels::DECODE_ATTN_MAX_HEAD_DIM {
            return Err("decode_attention_head_dim");
        }
        if candle_quant_kernels::decode_attention::available(&self.device).is_err() {
            return Err("decode_attention_unavailable");
        }
        Ok(())
    }

    /// Whether a static step cache built now stages device positions (the setting, and the
    /// model supports it).
    pub fn device_positions_active(&self) -> bool {
        self.device_positions && self.device_positions_support().is_ok()
    }

    /// The step's RoPE tables from the staged device positions (one pair per layer type).
    fn device_rope_tables(&self, positions: &DevicePositions, s: usize) -> Result<RopeTables> {
        let pos = positions.rope_positions(s)?;
        Ok(RopeTables {
            primary: self.device_rope.cos_sin(&pos, self.dtype)?,
            full: self
                .device_rope_full
                .as_ref()
                .map(|r| r.cos_sin(&pos, self.dtype))
                .transpose()?,
        })
    }

    /// A step-seam cache on the growing backing — the reference concat, through the seam.
    pub fn new_step_cache(&self) -> StepKvCache {
        let layout = self.kv_layout();
        match self.packed_glimmer_cache() {
            Some(cfg) => StepKvCache::growing_glimmer_validated(cfg, &layout),
            None => StepKvCache::growing(&layout),
        }
    }

    /// A step-seam cache on a fresh `block_size`-token paged backing (the continuous-batching /
    /// prefix-sharing cache, kept behind the seam rather than replaced).
    pub fn new_paged_step_cache(&self, block_size: usize) -> StepKvCache {
        StepKvCache::paged(self.new_paged_cache(block_size), &self.kv_layout())
    }

    /// Select how the reference paths and a growing step cache attend (see the field docs):
    /// [`AttnFormulation::Gqa`] is the default; [`AttnFormulation::Expanded`] reproduces the
    /// pre-migration arithmetic for a labelled comparison. The static cache attends un-expanded
    /// regardless.
    pub fn set_attn_formulation(&mut self, formulation: AttnFormulation) {
        self.attn_formulation = formulation.selector();
    }

    /// The selected formulation (what the reference paths request).
    pub fn attn_formulation(&self) -> AttnFormulation {
        self.attn_formulation
    }

    /// Select which KV cache [`StepModel::new_cache_for`] builds.
    pub fn set_step_kv_cache(&mut self, kind: KvCacheKind) {
        self.step_kv_cache = kind;
    }

    /// Which KV cache [`StepModel::new_cache_for`] builds.
    pub fn step_kv_cache(&self) -> KvCacheKind {
        self.step_kv_cache
    }

    /// What actually ran when `requested` was asked for: [`AttnFormulation::Gqa`] only when every
    /// attention layer can express it — grouped-query attention with no score soft-cap (Gemma 2),
    /// no sliding window (Gemma 4) and not MLA; a layer that cannot keeps the `repeat_kv` + `sdpa`
    /// arithmetic, and one such layer makes the request's label [`AttnFormulation::Expanded`].
    pub fn effective_attn_formulation(&self, requested: AttnFormulation) -> AttnFormulation {
        if self.cfg.architecture == Architecture::Glimmer {
            return AttnFormulation::Gqa;
        }
        let gqa_ok = match &self.stack {
            Stack::Resident(layers) | Stack::HostStreamed { layers, .. } => {
                layers.iter().all(|l| l.attn.gqa_expressible())
            }
            Stack::Sequential(_) => {
                !self.cfg.architecture.is_mla()
                    && self.cfg.attn_logit_softcap.is_none()
                    && (0..self.loaded_layers())
                        .all(|i| self.cfg.layer_attention(i).sliding_window.is_none())
            }
        };
        match requested.selector() {
            AttnFormulation::Gqa if gqa_ok => AttnFormulation::Gqa,
            _ => AttnFormulation::Expanded,
        }
    }

    /// What a request asking for `requested` reports (sc-24441):
    /// [`AttnFormulation::DecodeAttention`] when its cached decode / verify steps attend with the
    /// length-aware decode attention — the model's device positions are active and the request
    /// attends un-expanded, the condition `run_decoder_stack_collecting` takes that attention on
    /// (its prompt prefill still attends [`AttnFormulation::Gqa`]); else
    /// [`effective_attn_formulation`](Self::effective_attn_formulation). The reference loop's
    /// report reads this with the model's selector.
    pub fn decode_attention_formulation(&self, requested: AttnFormulation) -> AttnFormulation {
        if requested.selector() == AttnFormulation::Gqa && self.device_positions_active() {
            AttnFormulation::DecodeAttention
        } else {
            self.effective_attn_formulation(requested)
        }
    }

    /// The formulation a request on `cache` asks for: un-expanded on a static cache, the model's
    /// selector otherwise.
    fn cache_formulation(&self, cache: &StepKvCache) -> AttnFormulation {
        match cache.kv_kind() {
            KvCacheKind::Static => AttnFormulation::Gqa,
            KvCacheKind::Growing => self.attn_formulation,
        }
    }

    /// Prefill precomputed `embeds` `[1, S, hidden]` into a step-seam cache at its current length
    /// (plus its RoPE delta) and return the last-position logits `[1, vocab]` — the multimodal
    /// splice point (LLaVA, the Gemma 4 soft tokens) for a request that then decodes through the
    /// seam. Attends in the cache's formulation, exactly as [`StepModel::forward_step`] would.
    pub fn step_prefill_from_embeds(
        &self,
        embeds: &Tensor,
        cache: &mut StepKvCache,
    ) -> Result<Tensor> {
        self.step_prefill_from_embeds_vision(embeds, cache, None)
    }

    /// Donor `(sliding_layer, full_layer)` indices for Google Gemma 4 assistant shared-KV capture.
    pub fn gemma4_shared_kv_donors(&self) -> Option<(usize, usize)> {
        self.cfg
            .gemma4
            .as_deref()
            .and_then(gemma4_shared_kv_donor_layers)
    }

    /// Capture post-RoPE/post-`k_norm` `K` and post-`v_norm` `V` from the target's last caching
    /// `sliding_attention` and `full_attention` layers stored in `cache`.
    pub fn gemma4_shared_kv_from_step_cache(
        &self,
        cache: &StepKvCache,
    ) -> Result<Option<Gemma4SharedKv>> {
        let Some((sliding_layer, full_layer)) = self.gemma4_shared_kv_donors() else {
            return Ok(None);
        };
        let (Some((sliding_k, sliding_v)), Some((full_k, full_v))) =
            (cache.layer_kv(sliding_layer)?, cache.layer_kv(full_layer)?)
        else {
            return Ok(None);
        };
        Ok(Some(Gemma4SharedKv {
            sliding_k,
            sliding_v,
            full_k,
            full_v,
        }))
    }

    /// Batched variant of [`gemma4_shared_kv_from_step_cache`](Self::gemma4_shared_kv_from_step_cache)
    /// reading the full padded `[B, Hkv, cache_width, D]` donor tensors from a contiguous cache.
    pub fn gemma4_shared_kv_from_cache(&self, cache: &ContiguousKvCache) -> Option<Gemma4SharedKv> {
        let (sliding_layer, full_layer) = self.gemma4_shared_kv_donors()?;
        let (sliding_k, sliding_v) = cache.peek(sliding_layer)?.clone();
        let (full_k, full_v) = cache.peek(full_layer)?.clone();
        Some(Gemma4SharedKv {
            sliding_k,
            sliding_v,
            full_k,
            full_v,
        })
    }

    /// Prefill precomputed `embeds` `[1, S, hidden]` into a step-seam cache with an optional Gemma 4
    /// bidirectional-vision additive mask applied **only** to `sliding_attention` layers (`full_attention`
    /// layers stay strictly causal), returning the last-position logits `[1, vocab]`.
    pub fn step_prefill_from_embeds_vision(
        &self,
        embeds: &Tensor,
        cache: &mut StepKvCache,
        sliding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.step_prefill_from_embeds_vision_with_hidden(embeds, cache, sliding_mask, false)
            .map(|(logits, _)| logits)
    }

    /// Same as [`step_prefill_from_embeds_vision`](Self::step_prefill_from_embeds_vision), also
    /// returning post-`model.norm` hidden states `[1, S, hidden]` when `want_hidden` is true.
    pub fn step_prefill_from_embeds_vision_with_hidden(
        &self,
        embeds: &Tensor,
        cache: &mut StepKvCache,
        sliding_mask: Option<&Tensor>,
        want_hidden: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, s, _) = embeds.dims3()?;
        let _prefill = crate::primitives::prefill_scope(true);
        let h = match sliding_mask {
            Some(sliding) => {
                self.require_causal_capable("step_prefill_from_embeds_vision")?;
                let offset = DecodeCache::len(cache) + cache.rope_delta();
                let tables = self.rope_tables_seq(s as i32, offset)?;
                let formulation = self.cache_formulation(cache);
                self.run_decoder_stack_with_mask(
                    embeds,
                    cache,
                    &tables,
                    StackMask::Gemma4Vision {
                        full: AttnMask::Causal,
                        sliding,
                    },
                    None,
                    formulation,
                    false,
                    false,
                )?
            }
            None => {
                if !self.kv_sharing {
                    if let Some(chunk) = self.prefill_chunk() {
                        if s > chunk {
                            let mut last_h = None;
                            let mut collected = if want_hidden {
                                Some(Vec::with_capacity(s.div_ceil(chunk)))
                            } else {
                                None
                            };
                            for start in (0..s).step_by(chunk) {
                                if start > 0 {
                                    crate::decode::cancel::check_canceled()?;
                                }
                                let len = (s - start).min(chunk);
                                let piece = embeds.narrow(1, start, len)?;
                                let piece_h = self.step_hidden(&piece, cache)?;
                                if let Some(chunks) = collected.as_mut() {
                                    chunks.push(piece_h.clone());
                                }
                                last_h = Some(piece_h);
                            }
                            let last_chunk = last_h.ok_or_else(|| {
                                Error::Msg("CausalLm::step_prefill_from_embeds: empty".into())
                            })?;
                            let last_len = last_chunk.dim(1)?;
                            let last_row = last_chunk.narrow(1, last_len - 1, 1)?.contiguous()?;
                            let logits = self
                                .project_logits(&last_row)?
                                .reshape((b, self.cfg.vocab_size as usize))?;
                            let hidden = if let Some(chunks) = collected {
                                let norm = self.require_norm()?;
                                let full_h = Tensor::cat(&chunks, 1)?;
                                Some(self.final_norm(&full_h, norm)?)
                            } else {
                                None
                            };
                            return Ok((logits, hidden));
                        }
                    }
                }
                self.step_hidden(embeds, cache)?
            }
        };
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
        let logits = self
            .project_logits(&last_h)?
            .reshape((b, self.cfg.vocab_size as usize))?;
        let hidden = if want_hidden {
            let norm = self.require_norm()?;
            Some(self.final_norm(&h, norm)?)
        } else {
            None
        };
        Ok((logits, hidden))
    }

    /// Multimodal Gemma 4 prefill returning `(last_logits: [1, vocab], tapped_hidden: [1, kept, layers*H])`
    /// where `tapped_hidden` concatenates pre-final-norm decoder layer outputs at `layers`
    /// (0-based), capped to at most the last `keep` rows along dim 1 (SW-7413).
    pub fn step_prefill_from_embeds_vision_tapped(
        &self,
        embeds: &Tensor,
        cache: &mut StepKvCache,
        sliding_mask: Option<&Tensor>,
        layers: &[usize],
        keep: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, s, _) = embeds.dims3()?;
        let _prefill = crate::primitives::prefill_scope(true);
        let (h, taps) = match sliding_mask {
            Some(sliding) => {
                self.require_causal_capable("step_prefill_from_embeds_vision_tapped")?;
                let offset = DecodeCache::len(cache) + cache.rope_delta();
                let tables = self.rope_tables_seq(s as i32, offset)?;
                let formulation = self.cache_formulation(cache);
                self.run_decoder_stack_tapped_with_mask(
                    embeds,
                    cache,
                    &tables,
                    StackMask::Gemma4Vision {
                        full: AttnMask::Causal,
                        sliding,
                    },
                    None,
                    Some((layers, keep)),
                    formulation,
                    false,
                    false,
                    None,
                )?
            }
            None => self.step_hidden_tapped(embeds, cache, Some((layers, keep)), None)?,
        };
        let taps = taps.ok_or_else(|| {
            Error::Msg("step_prefill_from_embeds_vision_tapped: missing tapped rows".into())
        })?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
        let logits = self
            .project_logits(&last_h)?
            .reshape((b, self.cfg.vocab_size as usize))?;
        Ok((logits, taps))
    }

    /// One tile of a prompt's prefill: its hidden states before the final norm.
    pub(crate) fn prefill_tile(&self, embeds: &Tensor, cache: &mut StepKvCache) -> Result<Tensor> {
        let _prefill = crate::primitives::prefill_scope(true);
        self.step_hidden(embeds, cache)
    }

    /// One pass over the layers for the next tiles of one or more Glimmer prompts, so that
    /// [`LayerResidency::Sequential`](core_llm::LayerResidency) reads each layer once for all.
    /// A layer runs a prompt's tiles in order, each as a call of its own on the K/V of the tiles
    /// before it, with the operands of a pass of its own. The other tiles and prompts therefore do
    /// not change its bits. A prompt that fails or is canceled ends there alone.
    pub(crate) fn prefill_tiles(
        &self,
        prompts: Vec<PromptTiles<'_>>,
    ) -> Result<Vec<Result<Vec<Tensor>>>> {
        self.require_causal_capable("prefill_tiles")?;
        let _prefill = crate::primitives::prefill_scope(true);
        let mut running = Vec::with_capacity(prompts.len());
        for mut prompt in prompts {
            let formulation = self.cache_formulation(prompt.cache);
            let mut offset = DecodeCache::len(prompt.cache) + prompt.cache.rope_delta();
            let mut tables = Vec::with_capacity(prompt.tiles.len());
            for tile in &prompt.tiles {
                let rows = tile.dim(1)? as i32;
                tables.push(self.rope_tables_seq(rows, offset)?);
                offset += rows;
            }
            let hidden = Ok(std::mem::take(&mut prompt.tiles));
            running.push((hidden, prompt, tables, formulation));
        }
        let pass = self.stack.run_range(
            self.loaded_layers(),
            &self.cfg,
            &self.device,
            &self.layer_devices,
            None,
            |i, layer| {
                for (hidden, prompt, tables, formulation) in &mut running {
                    let Ok(tiles) = hidden else { continue };
                    let _scope = crate::decode::cancel::cancel_scope(prompt.cancel);
                    let mut run = tiles.iter_mut().zip(&*tables).enumerate();
                    let ran = run.try_for_each(|(t, (h, tables))| {
                        crate::decode::cancel::check_canceled()?;
                        let x = h.to_device(&self.layer_devices[i])?;
                        let tables = tables.to_device(&self.layer_devices[i])?;
                        let (cos, sin) = tables.for_type(self.cfg.layer_type(i));
                        let mut state = LayerState {
                            glimmer_mode: self.glimmer_mode(),
                            cache: Some(&mut *prompt.cache),
                            layer_idx: i,
                            shared_kv: &mut SharedKv::default(),
                            formulation: *formulation,
                            additive_gqa: false,
                            step: StepAttention::Reference,
                            narrowing: MaskNarrowing::Causal,
                        };
                        *h = layer.forward(&x, cos, sin, AttnMask::Causal, &mut state)?;
                        match &mut prompt.after {
                            Some(after) => after(i, t, h, prompt.cache),
                            None => Ok(()),
                        }
                    });
                    if let Err(error) = ran {
                        *hidden = Err(error);
                    }
                }
                // A prompt may be canceled after its last check in this layer.
                for (hidden, prompt, ..) in &mut running {
                    if hidden.is_ok() && prompt.cancel.is_cancelled() {
                        *hidden = Err(Error::Canceled);
                    }
                }
                // No prompt needs the layers that are left.
                if running.iter().all(|(hidden, ..)| hidden.is_err()) {
                    return Err(Error::Canceled);
                }
                Ok(())
            },
        );
        let ended = running.iter().all(|(hidden, ..)| hidden.is_err());
        if !ended {
            pass?;
        }
        Ok(running.into_iter().map(|(hidden, ..)| hidden).collect())
    }

    /// Hidden states of a prefill tile after the final norm.
    pub(crate) fn normed_hidden(&self, h: &Tensor) -> Result<Tensor> {
        self.final_norm(h, self.require_norm()?)
    }

    /// [`Self::prefill_tile`] with the rows that a draft reads: the tile's hidden states before
    /// the final norm, and the outputs of `layers` side by side.
    pub(crate) fn prefill_tapped_tile(
        &self,
        embeds: &Tensor,
        cache: &mut StepKvCache,
        layers: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let _prefill = crate::primitives::prefill_scope(true);
        let (h, taps) = self.step_hidden_tapped(embeds, cache, Some((layers, None)), None)?;
        let taps = taps.ok_or_else(|| Error::Msg("missing target prefill taps".into()))?;
        Ok((h, taps))
    }

    /// The decoder stack over `embeds` at the cache's position (length + RoPE delta), in the
    /// cache's formulation: final hidden states `[b, s, hidden]` (pre-norm).
    fn step_hidden(&self, embeds: &Tensor, cache: &mut StepKvCache) -> Result<Tensor> {
        self.step_hidden_tapped(embeds, cache, None, None)
            .map(|(h, _)| h)
    }

    fn step_hidden_tapped(
        &self,
        embeds: &Tensor,
        cache: &mut StepKvCache,
        taps: Option<(&[usize], Option<usize>)>,
        glimmer: Option<GlimmerStep<'_>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.require_causal_capable("step_hidden")?;
        let s = embeds.dim(1)?;
        // The device-positions path (sc-24441): a cached decode / verify step on a static cache
        // that stages its positions reads every position from the device — RoPE, KV write,
        // attention length and mask — so the step is replayable as a CUDA graph. The prompt
        // prefill (from an empty cache, whatever its length) and any longer step take the host
        // path below, as does a prefill segment from a non-empty cache (a prefix-cache hit's
        // suffix: `StepRequest::prefill`), so a restored prompt attends as a cold prefill does;
        // both keep the cache's host length in step.
        if s <= MAX_DEVICE_STEP_TOKENS
            && DecodeCache::len(cache) > 0
            && cache.device_positions().is_some()
            && !crate::primitives::in_prefill()
        {
            cache.stage_positions()?;
            let tables = match cache.device_positions() {
                Some(positions) => self.device_rope_tables(positions, s)?,
                None => unreachable!("checked above"),
            };
            return self.run_decoder_stack_tapped_with_mask(
                embeds,
                cache,
                &tables,
                StackMask::Uniform {
                    mask: AttnMask::Causal,
                    narrowing: MaskNarrowing::Causal,
                },
                None,
                taps,
                AttnFormulation::Gqa,
                false,
                true,
                glimmer,
            );
        }
        let offset = DecodeCache::len(cache) + cache.rope_delta();
        let tables = self.rope_tables_seq(s as i32, offset)?;
        let formulation = self.cache_formulation(cache);
        self.run_decoder_stack_tapped_with_mask(
            embeds,
            cache,
            &tables,
            StackMask::Uniform {
                mask: AttnMask::Causal,
                narrowing: MaskNarrowing::Causal,
            },
            None,
            taps,
            formulation,
            false,
            false,
            glimmer,
        )
    }

    /// [`StepModel::forward_step`] whose hidden rows, when asked for, are the concatenated
    /// pre-final-norm outputs of `taps`' layers (at most the last `keep` rows) instead of the
    /// final-normalized rows (SW-7413). `None` is the ordinary step.
    pub fn forward_step_tapped(
        &self,
        cache: &mut StepKvCache,
        request: StepRequest<'_>,
        taps: Option<(&[usize], Option<usize>)>,
    ) -> Result<StepOutput> {
        let rows = request.len()?;
        let glimmer = glimmer_continuation(
            self.cfg.architecture,
            DecodeCache::len(cache),
            request.prefill,
            rows,
        )
        .then(|| GlimmerStep {
            products: glimmer_products(),
            pads: None,
        });
        if glimmer.is_some() && rows > 1 {
            // GraphRunner's eager path also enters here for Glimmer. Reserve the complete
            // provisional span and restore the start if any layer/query/head fails.
            return crate::decode::step::with_provisional_rows(cache, rows, |cache| {
                self.forward_step_tapped_inner(cache, request, taps, glimmer)
            });
        }
        self.forward_step_tapped_inner(cache, request, taps, glimmer)
    }

    fn forward_step_tapped_inner(
        &self,
        cache: &mut StepKvCache,
        request: StepRequest<'_>,
        taps: Option<(&[usize], Option<usize>)>,
        glimmer: Option<GlimmerStep<'_>>,
    ) -> Result<StepOutput> {
        if request.is_empty()? {
            return Err(Error::Msg(
                "CausalLm::forward_step_tapped: empty token slice".into(),
            ));
        }
        let ids = request.tokens.ids(&self.device)?;
        let embeds = self.embed(&ids)?;
        let (b, s, _) = embeds.dims3()?;
        let _prefill = crate::primitives::prefill_scope(request.prefill);
        let want_taps = request.want_hidden.then_some(taps).flatten();
        let (h, tapped) = self.step_hidden_tapped(&embeds, cache, want_taps, glimmer)?;
        let products = glimmer.map_or(Products::Ordinary, |step| step.products);
        let logits = match request.scope {
            LogitsScope::Last => {
                let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
                self.project_logits_with(&last_h, products)?
                    .reshape((b, self.cfg.vocab_size as usize))?
            }
            LogitsScope::All => self.project_logits_with(&h, products)?,
        };
        let hidden = if request.want_hidden {
            if let Some(tapped) = tapped {
                Some(tapped)
            } else {
                let norm = self.require_norm()?;
                Some(self.final_norm(&h, norm)?)
            }
        } else {
            None
        };
        Ok(StepOutput { logits, hidden })
    }

    /// The engine's compute dtype for this model (bf16 on GPU, f32 on CPU) — the batched decode reads
    /// it to match its additive attention mask to the score dtype.
    pub fn compute_dtype(&self) -> DType {
        self.dtype
    }

    /// Whether this decoder has a Gemma 4 KV-sharing tail (`num_kv_shared_layers > 0`), which
    /// requires a single unchunked prefill from an empty cache.
    pub fn kv_sharing(&self) -> bool {
        self.kv_sharing
    }

    /// Enable the pinned HF teacher's explicit Module.to(dtype) frequency-buffer
    /// rounding. Call only on a fresh dense Qwen3-VL teacher BEFORE any forward/cache.
    /// Ordinary constructors and generation keep their existing schedule unchanged.
    pub fn with_training_frequency_storage(mut self) -> Result<Self> {
        if !self.cfg.architecture.is_qwen3_vl() || self.quantized {
            return Err(Error::Unsupported(
                "training frequency profile requires a dense Qwen3-VL teacher".into(),
            ));
        }
        if self.training_frequency_storage == Some(self.dtype) {
            return Ok(self);
        }
        self.rope = self.rope.with_training_frequency_storage(self.dtype)?;
        self.rope_full = self
            .rope_full
            .as_ref()
            .map(|r| r.with_training_frequency_storage(self.dtype))
            .transpose()?;
        // The staged-device-position path must use the SAME rounded frequencies.
        self.device_rope = DeviceRope::new(&self.rope, &self.device)?;
        self.device_rope_full = self
            .rope_full
            .as_ref()
            .map(|r| DeviceRope::new(r, &self.device))
            .transpose()?;
        self.training_frequency_storage = Some(self.dtype);
        Ok(self)
    }

    pub fn training_frequency_storage_dtype(&self) -> Option<DType> {
        self.training_frequency_storage
    }

    /// Training hidden-state cache identities must bind both compute and frequency policy.
    pub fn precision_profile_key(&self) -> String {
        format!(
            "compute={:?};hf_training_frequency={:?}",
            self.dtype, self.training_frequency_storage
        )
    }

    /// Build per-row RoPE tables for a `[rows, cols]` grid of absolute positions (row-major flat
    /// `positions`, length `rows * cols`) — the **per-sequence** position tables the batched decode
    /// (story 7255) feeds [`CausalLm::decode_logits_masked`]. Each `(cos, sin)` is
    /// `[rows, cols, head_dim]` in the compute dtype.
    ///
    /// Returns a [`RopeTables`] rather than one pair because a Gemma 4 stack needs **two** — its
    /// layer types have different head dims, so their tables are different widths. A uniform model's
    /// `RopeTables` holds exactly the single pair this returned before.
    pub fn rope_tables(&self, positions: &[i32], rows: i32, cols: i32) -> Result<RopeTables> {
        let grid = |rope: &Rope| -> Result<(Tensor, Tensor)> {
            let (cos, sin) = rope.cos_sin_at(positions, self.rope_dtype(), &self.device)?; // [1, rows*cols, hd]
            let hd = rope.dim();
            Ok((
                cos.reshape((rows as usize, cols as usize, hd))?,
                sin.reshape((rows as usize, cols as usize, hd))?,
            ))
        };
        Ok(RopeTables {
            primary: grid(&self.rope)?,
            full: self.rope_full.as_ref().map(grid).transpose()?,
        })
    }

    fn rope_dtype(&self) -> DType {
        if self.cfg.architecture == Architecture::Glimmer {
            DType::F32
        } else {
            self.dtype
        }
    }

    /// The RoPE tables for `seq_len` contiguous positions starting at `offset` — the single-sequence
    /// forward's tables, one pair per layer type.
    fn rope_tables_seq(&self, seq_len: i32, offset: i32) -> Result<RopeTables> {
        let at = |rope: &Rope| rope.cos_sin(seq_len, offset, self.rope_dtype(), &self.device);
        Ok(RopeTables {
            primary: at(&self.rope)?,
            full: self.rope_full.as_ref().map(at).transpose()?,
        })
    }

    /// Embed token ids `[batch, seq]` (u32) → `[batch, seq, hidden]`. Gemma scales the embeddings by
    /// √hidden.
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let e = self.embed_raw(input_ids)?;
        if let Some(unit) = &self.glimmer_embedding_unit {
            return glimmer_unscaled(&e, unit, core_llm::glimmer::RMS_NORM_EPS);
        }
        match self.embed_scale {
            Some(s) => Ok(e.affine(s, 0.0)?),
            None => Ok(e),
        }
    }

    /// Raw unscaled token embeddings `[batch, seq]` (u32) → `[batch, seq, hidden]` (NO Gemma
    /// `√hidden` scaling). RedHatAI's Gemma 4 DFlash2 draft consumes raw `embed_tokens.weight`.
    pub fn embed_raw(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens
            .forward(input_ids, self.dtype, &self.device)
    }

    /// Project already-normalized hidden rows `[.., hidden]` through `lm_head` WITHOUT applying
    /// `final_logit_softcapping`. RedHatAI's Gemma 4 DFlash2 draft computes unary logits from the
    /// raw linear projection.
    pub fn lm_head_raw(&self, normed_rows: &Tensor) -> Result<Tensor> {
        let lm_head = self.require_lm_head()?;
        let normed = normed_rows.to_device(&lm_head.device)?;
        if self.upcast_projections {
            lm_head.projection.forward_upcast(&normed)
        } else {
            lm_head.projection.forward(&normed)
        }
    }

    /// Build a quantized draft-only shadow `lm_head` at `precision` when the target is a dense
    /// unquantized `CausalLm`, leaving `self.lm_head`, `self.quantized`, and target verification
    /// untouched (`None` for quantized targets; SW-7353 AC2 / SW-7413).
    pub fn build_draft_shadow_lm_head(
        &self,
        precision: core_llm::BlockDraftPrecision,
    ) -> Result<Option<crate::models::block_draft::DraftShadowHead>> {
        if self.quantized {
            return Ok(None);
        }
        let Some(lm_head) = self.lm_head.as_deref() else {
            return Ok(None);
        };
        let (weight, bias) = match &lm_head.projection {
            Projection::Dense(linear) => (linear.weight().clone(), linear.bias().cloned()),
            Projection::Adapted(adapted) => match adapted.dense_base() {
                Some(linear) => (linear.weight().clone(), linear.bias().cloned()),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        crate::models::block_draft::DraftShadowHead::from_dense_weight(
            &weight,
            bias.as_ref(),
            precision,
            &lm_head.device,
        )
        .map(Some)
    }

    /// Run a forward step over token ids and return logits for the **last** position only,
    /// `[batch, vocab]`. `offset` is the position of the first input token (number of cached
    /// positions).
    pub fn decode_logits(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Tensor> {
        let embeds = self.embed(input_ids)?;
        self.decode_logits_from_embeds(&embeds, cache, offset)
    }

    /// Like [`CausalLm::decode_logits`] but from pre-computed input embeddings — the hook the VLM
    /// path uses to splice image features before the decoder.
    pub fn decode_logits_from_embeds(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Tensor> {
        let s = input_embeds.dim(1)?;
        if !self.kv_sharing {
            if let Some(chunk) = self.prefill_chunk() {
                if s > chunk {
                    for start in (0..s).step_by(chunk) {
                        if start > 0 {
                            crate::decode::cancel::check_canceled()?;
                        }
                        let len = (s - start).min(chunk);
                        let piece = input_embeds.narrow(1, start, len)?;
                        let tables = self.rope_tables_seq(len as i32, offset + start as i32)?;
                        if start + len == s {
                            return self.forward_to_last_logits(
                                &piece,
                                cache,
                                &tables,
                                AttnMask::Causal,
                                false,
                            );
                        }
                        let _ = self.run_decoder_stack(
                            &piece,
                            cache,
                            &tables,
                            AttnMask::Causal,
                            false,
                        )?;
                    }
                }
            }
        }
        // Single-sequence / uniform batch: positions [offset, offset+s) shared across the batch, with
        // an implicit bottom-right causal mask; cos/sin `[1, s, head_dim]` broadcast over the batch.
        let tables = self.rope_tables_seq(s as i32, offset)?;
        self.forward_to_last_logits(input_embeds, cache, &tables, AttnMask::Causal, false)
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
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Vec<Tensor>> {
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
    /// its own window on top (see `LlamaLayer::layer_mask`).
    ///
    /// The mask must be in the model's [`CausalLm::compute_dtype`]: the eager kernel adds it to the
    /// scores, and candle does not implicitly promote across dtypes.
    pub fn hidden_states_with_mask(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
        mask: AttnMask<'_>,
    ) -> Result<Vec<Tensor>> {
        let embeds = self.embed(input_ids)?;
        self.hidden_states_from_embeds_with_mask(&embeds, cache, offset, mask)
    }

    /// [`CausalLm::hidden_states_with_mask`] from **explicit absolute positions** rather than the
    /// contiguous `offset..offset + seq` run — the text-encoder twin of
    /// [`CausalLm::decode_logits_masked`] over [`CausalLm::rope_tables`]. `positions` is a
    /// row-major `[batch, seq]` grid, so a right-padded window whose pads all sit at one position
    /// (FLUX 3's `positions.masked_fill(mask == 0, 1)`) rotates exactly as upstream's
    /// `position_ids`, and the additive `mask` keeps the pads out of every query's keys. Every
    /// layer type's RoPE tables are built from the same grid, so a per-layer-type model (Gemma 4)
    /// is served too.
    ///
    /// Returns the same `num_layers + 1` HF-ordered stack as [`CausalLm::hidden_states`].
    pub fn hidden_states_with_mask_at(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        positions: &[i32],
        mask: AttnMask<'_>,
    ) -> Result<Vec<Tensor>> {
        if matches!(
            mask,
            AttnMask::Causal | AttnMask::SlidingCausal { .. } | AttnMask::AdditiveSliding { .. }
        ) {
            self.require_causal_capable("hidden_states_with_mask_at")?;
        }
        let (b, s) = input_ids.dims2()?;
        if positions.len() != b * s {
            return Err(Error::Msg(format!(
                "hidden_states_with_mask_at: {} positions for a {b}x{s} window",
                positions.len()
            )));
        }
        let norm = self.require_norm()?;
        let embeds = self.embed(input_ids)?;
        let tables = self.rope_tables(positions, b as i32, s as i32)?;
        let mut out = Vec::with_capacity(self.loaded_layers() + 1);
        self.run_decoder_stack_collecting(
            &embeds,
            cache,
            &tables,
            mask,
            Some(&mut out),
            self.attn_formulation,
            false,
            false,
        )?;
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
    /// Masks purely causally; see [`CausalLm::hidden_states_from_embeds_with_mask`] for the padded
    /// (text-encoder) case.
    pub fn hidden_states_from_embeds(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Vec<Tensor>> {
        self.hidden_states_from_embeds_with_mask(input_embeds, cache, offset, AttnMask::Causal)
    }

    /// [`CausalLm::hidden_states_from_embeds`] under an explicit attention `mask` — the
    /// pre-computed-embeddings twin of [`CausalLm::hidden_states_with_mask`], whose docs carry the
    /// padded-sequence rationale and the dtype requirement.
    pub fn hidden_states_from_embeds_with_mask(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
        mask: AttnMask<'_>,
    ) -> Result<Vec<Tensor>> {
        if matches!(
            mask,
            AttnMask::Causal | AttnMask::SlidingCausal { .. } | AttnMask::AdditiveSliding { .. }
        ) {
            self.require_causal_capable("hidden_states_from_embeds_with_mask")?;
        }
        let norm = self.require_norm()?;
        let s = input_embeds.dim(1)? as i32;
        let tables = self.rope_tables_seq(s, offset)?;
        let mut out = Vec::with_capacity(self.loaded_layers() + 1);
        self.run_decoder_stack_collecting(
            input_embeds,
            cache,
            &tables,
            mask,
            Some(&mut out),
            self.attn_formulation,
            false,
            false,
        )?;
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
        input_ids: &Tensor,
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
        input_ids: &Tensor,
        positions: &[i32],
        mask: AttnMask<'_>,
        policy: &TapPolicy,
    ) -> Result<TapOutput> {
        let (b, s) = input_ids.dims2()?;
        if positions.len() != b * s {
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
        embeds: &Tensor,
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

        let (b, s, hidden) = embeds.dims3()?;
        let seq_out = plan
            .validate_seq_len(s)
            .map_err(|e| Error::Config(e.to_string()))?;

        validate_tap_mask(&self.cfg, plan.mask_mode, mask)?;
        let narrowing = match plan.mask_mode {
            TapMaskMode::Causal | TapMaskMode::CausalWithPadding => MaskNarrowing::Causal,
            TapMaskMode::Bidirectional | TapMaskMode::BidirectionalWithPadding => {
                MaskNarrowing::Bidirectional
            }
            TapMaskMode::Explicit => MaskNarrowing::Explicit,
        };

        let tables = match positions {
            TapPositions::Contiguous { offset } => self.rope_tables_seq(s as i32, offset)?,
            TapPositions::Explicit(pos) => {
                if pos.len() != b * s {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: {} positions for a {b}x{s} window",
                        pos.len()
                    )));
                }
                self.rope_tables(pos, b as i32, s as i32)?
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
                if pos.iter().any(|row| row.len() != s) {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: M-RoPE position rows {:?} must each have length {s}",
                        pos.map(<[i32]>::len)
                    )));
                }
                if self.rope_full.is_some() {
                    return Err(Error::Unsupported(
                        "interleaved M-RoPE is a whole-model schedule; per-layer-type RoPE \
                         (Gemma 4) is not supported"
                            .into(),
                    ));
                }
                let sections = sections.unwrap_or_else(|| self.cfg.mrope_section_resolved());
                let (cos, sin) =
                    self.rope
                        .mrope_interleaved_cos_sin(pos, sections, self.dtype, &self.device)?;
                RopeTables {
                    primary: (cos, sin),
                    full: None,
                }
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
                if pos.iter().any(|row| row.len() != s) {
                    return Err(Error::Msg(format!(
                        "encode_taps_from_embeds: M-RoPE position rows {:?} must each have length {s}",
                        pos.map(<[i32]>::len)
                    )));
                }
                if self.rope_full.is_some() {
                    return Err(Error::Unsupported(
                        "chunked M-RoPE is a whole-model schedule; per-layer-type RoPE \
                         (Gemma 4) is not supported"
                            .into(),
                    ));
                }
                let sections = sections.unwrap_or_else(|| self.cfg.mrope_section_resolved());
                let (cos, sin) =
                    self.rope
                        .mrope_cos_sin(pos, sections, self.dtype, &self.device)?;
                RopeTables {
                    primary: (cos, sin),
                    full: None,
                }
            }
        };

        let mut h = embeds.to_dtype(self.dtype)?;
        let captured_embed = if plan.include_embeddings {
            Some(h.clone())
        } else {
            None
        };
        let mut captured_blocks: HashMap<usize, Tensor> = HashMap::with_capacity(
            plan.retained_count
                .saturating_sub(usize::from(plan.include_embeddings)),
        );

        if let Some(deepest) = plan.deepest_block {
            let mut cur = h.device().clone();
            let mut tables_d = tables.clone();
            let mut shared_kv = SharedKv::default();
            let mut mask_d: Option<Tensor> = match mask {
                AttnMask::Additive(m) | AttnMask::AdditiveSliding { additive: m, .. } => {
                    Some(m.clone())
                }
                _ => None,
            };

            let run_one = |i: usize,
                           layer: &LlamaLayer,
                           h: &mut Tensor,
                           cur: &mut Device,
                           tables_d: &mut RopeTables,
                           mask_d: &mut Option<Tensor>,
                           shared_kv: &mut SharedKv,
                           captured_blocks: &mut HashMap<usize, Tensor>|
             -> Result<()> {
                if let Some(flag) = cancel {
                    flag.check_or(|| Error::Canceled)?;
                }
                let dev = &self.layer_devices[i];
                if !cur.same_device(dev) {
                    *h = h.to_device(dev)?;
                    *tables_d = tables.to_device(dev)?;
                    if let Some(m) = mask_d.as_ref() {
                        *mask_d = Some(m.to_device(dev)?);
                    }
                    *cur = dev.clone();
                }
                let layer_mask = match mask {
                    AttnMask::Causal => AttnMask::Causal,
                    AttnMask::None => AttnMask::None,
                    AttnMask::Additive(_) => AttnMask::Additive(mask_d.as_ref().unwrap()),
                    AttnMask::AdditiveSliding { window, .. } => AttnMask::AdditiveSliding {
                        additive: mask_d.as_ref().unwrap(),
                        window,
                    },
                    AttnMask::SlidingCausal { window } => AttnMask::SlidingCausal { window },
                };
                let (cos_d, sin_d) = tables_d.for_type(self.cfg.layer_type(i));
                let mut state = LayerState {
                    glimmer_mode: self.glimmer_mode(),
                    cache: None,
                    layer_idx: i,
                    shared_kv,
                    formulation: self.attn_formulation,
                    additive_gqa: false,
                    step: StepAttention::Reference,
                    narrowing,
                };
                *h = layer.forward(h, cos_d, sin_d, layer_mask, &mut state)?;
                if let Some(ds) = deepstack {
                    if let Some(feat) = ds.features.get(i) {
                        *h = add_visual_features(h, ds.visual_pos_mask, feat)?;
                    }
                }
                if plan.captures_block(i) {
                    captured_blocks.insert(i, h.clone());
                }
                Ok(())
            };

            self.stack.run_range(
                deepest + 1,
                &self.cfg,
                &self.device,
                &self.layer_devices,
                cancel,
                |i, layer| {
                    run_one(
                        i,
                        layer,
                        &mut h,
                        &mut cur,
                        &mut tables_d,
                        &mut mask_d,
                        &mut shared_kv,
                        &mut captured_blocks,
                    )
                },
            )?;
        }
        drop(h);

        if let Some(flag) = cancel {
            flag.check_or(|| Error::Canceled)?;
        }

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
            if plan.drop_prefix > 0 {
                state = state.narrow(1, plan.drop_prefix, seq_out)?.contiguous()?;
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
                if !state.device().same_device(norm.device()) {
                    state = state.to_device(norm.device())?;
                }
                state = self.final_norm(&state, norm)?;
            }
            outputs.push(state);
        }

        // For pipeline-sharded models, align tensors onto one device before combining.
        let align_for_combine = |items: Vec<Tensor>| -> Result<Vec<Tensor>> {
            let Some(first_dev) = items.first().map(Tensor::device).cloned() else {
                return Ok(items);
            };
            items
                .into_iter()
                .map(|t| {
                    if t.device().same_device(&first_dev) {
                        Ok(t)
                    } else {
                        Ok(t.to_device(&first_dev)?)
                    }
                })
                .collect()
        };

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
                    let aligned = align_for_combine(outputs)?;
                    let refs: Vec<&Tensor> = aligned.iter().collect();
                    Ok(TapOutput::Single(Tensor::cat(&refs, 2)?))
                }
            }
            TapCombine::Stack { axis } => {
                let aligned = align_for_combine(outputs)?;
                let refs: Vec<&Tensor> = aligned.iter().collect();
                Ok(TapOutput::Single(Tensor::stack(&refs, axis)?))
            }
            TapCombine::InterleaveLastDim => {
                if outputs.len() == 1 {
                    Ok(TapOutput::Single(outputs.into_iter().next().unwrap()))
                } else {
                    let k = outputs.len();
                    let aligned = align_for_combine(outputs)?;
                    let refs: Vec<&Tensor> = aligned.iter().collect();
                    let interleaved =
                        Tensor::stack(&refs, 3)?
                            .contiguous()?
                            .reshape((b, seq_out, hidden * k))?;
                    Ok(TapOutput::Single(interleaved))
                }
            }
        }
    }

    /// Embed token ids `[1, S]` → `[1, S, hidden]` in the compute dtype — the Qwen3-VL multimodal
    /// splice point (image/video-token rows are overwritten with the vision tower's merged features).
    pub fn embed_input_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        Ok(self.embed(input_ids)?.to_dtype(self.dtype)?)
    }

    /// Replace every row of `embeds` `[1, S, hidden]` whose id is any of `placeholder_tokens` with the
    /// next `vision_features` row, in sequence order — the mixed image+video splice (delegates to the
    /// shared `deepstack::splice_vision_features`).
    pub fn splice_vision_features(
        &self,
        embeds: &Tensor,
        input_ids: &[i32],
        vision_features: &Tensor,
        placeholder_tokens: &[i32],
    ) -> Result<Tensor> {
        deepstack::splice_vision_features(embeds, input_ids, vision_features, placeholder_tokens)
    }

    /// Interleaved-M-RoPE 3-D position rows + `mrope_delta` for an image-only prompt (the
    /// `get_rope_index` port, B=1); see [`Self::mrope_positions_mm`] for image+video.
    pub fn mrope_positions(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions> {
        deepstack::mrope_positions_mm(
            input_ids,
            image_grid_thw,
            image_token_id,
            &[],
            image_token_id,
            spatial_merge_size,
        )
    }

    /// The full image **and** video interleaved-M-RoPE entry (see the shared
    /// `deepstack::mrope_positions_mm`).
    #[allow(clippy::too_many_arguments)]
    pub fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions> {
        deepstack::mrope_positions_mm(
            input_ids,
            image_grid_thw,
            image_token_id,
            video_grid_thw,
            video_token_id,
            spatial_merge_size,
        )
    }

    /// Prefill precomputed `embeds` `[1, S, hidden]` (text embeds with vision features spliced in)
    /// using **interleaved M-RoPE** from the explicit 3-D `positions` (temporal/height/width rows,
    /// each length `S`) **and DeepStack feature fusion**: after decoder layer `i` (for
    /// `i < deepstack.len()`) the `i`-th tapped/merged ViT feature set is added to the visual-token
    /// rows (`visual_pos_mask`). Returns last-position logits `[1, vocab]`. The Qwen3-VL prefill seam
    /// (`Qwen3VLTextModel.forward` + `_deepstack_process`); with all three position rows equal and an
    /// empty `deepstack` it is bit-identical to a plain 1-D-RoPE prefill.
    pub fn decode_logits_from_embeds_mrope_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<Tensor> {
        let h = self.mrope_deepstack_hidden(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
            self.attn_formulation,
        )?;
        self.last_position_logits(&h)
    }

    /// [`decode_logits_from_embeds_mrope_deepstack`](Self::decode_logits_from_embeds_mrope_deepstack)
    /// into a step-seam cache — the Qwen3-VL multimodal prefill of a request that then decodes
    /// through the engine (sc-24446): the same interleaved-M-RoPE / DeepStack stack, attending in
    /// the cache's formulation exactly as [`StepModel::forward_step`] would. The caller sets the
    /// cache's RoPE delta (`mrope_delta`) afterwards, so the continuation's text positions follow
    /// the compressed visual positions.
    pub fn step_prefill_mrope_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut StepKvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<Tensor> {
        let formulation = self.cache_formulation(cache);
        let h = self.mrope_deepstack_hidden(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
            formulation,
        )?;
        self.last_position_logits(&h)
    }

    /// Logits `[b, vocab]` of the last position of final hidden states `h` `[b, s, hidden]`
    /// (pre-norm).
    pub(crate) fn last_position_logits(&self, h: &Tensor) -> Result<Tensor> {
        let (b, s, _) = h.dims3()?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
        let logits = self.project_logits(&last_h)?;
        Ok(logits.reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// The interleaved-M-RoPE / DeepStack decoder stack over `embeds` into `cache`, attending in
    /// `formulation`: final hidden states `[b, s, hidden]` (pre-norm). The one body behind both
    /// the reference and the step-seam Qwen3-VL prefill.
    fn mrope_deepstack_hidden(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
        formulation: AttnFormulation,
    ) -> Result<Tensor> {
        self.require_causal_capable("mrope_deepstack_hidden")?;
        // Interleaved M-RoPE is Qwen3-VL's whole-model schedule; a per-layer-type table (Gemma 4)
        // has no M-RoPE form, and running the sliding schedule on every layer would be silently
        // wrong rather than an error.
        if self.rope_full.is_some() {
            return Err(Error::Unsupported(
                "interleaved multimodal RoPE is a whole-model schedule; this decoder has one RoPE \
                 per layer type (Gemma 4), which M-RoPE does not describe"
                    .to_string(),
            ));
        }
        let h0 = embeds.to_dtype(self.dtype)?;
        let s = h0.dim(1)?;
        if let Some(chunk) = self.prefill_chunk() {
            if s > chunk {
                if self.stack.is_host_streamed() {
                    return Err(Error::Unsupported(
                        "mrope_deepstack_hidden requires resident or sequential layers; use \
                         encode_taps_from_embeds for host-streamed encoders"
                            .into(),
                    ));
                }
                let mut vis_offset = 0usize;
                let mut last_h = None;
                for start in (0..s).step_by(chunk) {
                    if start > 0 {
                        crate::decode::cancel::check_canceled()?;
                    }
                    let len = (s - start).min(chunk);
                    let end = start + len;
                    let pos_piece = [
                        &positions[0][start..end],
                        &positions[1][start..end],
                        &positions[2][start..end],
                    ];
                    let mask_piece = &visual_pos_mask[start..end];
                    let vis_count = mask_piece.iter().filter(|&&m| m).count();
                    let deepstack_piece: Vec<Tensor> = if vis_count == 0 {
                        Vec::new()
                    } else {
                        deepstack
                            .iter()
                            .map(|f| f.narrow(0, vis_offset, vis_count))
                            .collect::<candle_core::Result<Vec<_>>>()?
                    };
                    vis_offset += vis_count;
                    let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
                        pos_piece,
                        self.cfg.mrope_section_resolved(),
                        self.dtype,
                        &self.device,
                    )?;
                    let mut h_piece = h0.narrow(1, start, len)?;
                    let mut cur = h_piece.device().clone();
                    let mut cos_d = cos.clone();
                    let mut sin_d = sin.clone();
                    let mut shared_kv = SharedKv::default();
                    self.stack.run_range(
                        self.loaded_layers(),
                        &self.cfg,
                        &self.device,
                        &self.layer_devices,
                        None,
                        |i, layer| {
                            crate::decode::cancel::check_canceled()?;
                            let dev = &self.layer_devices[i];
                            if !cur.same_device(dev) {
                                cos_d = cos.to_device(dev)?;
                                sin_d = sin.to_device(dev)?;
                                cur = dev.clone();
                                h_piece = h_piece.to_device(dev)?;
                            }
                            let mut state = LayerState {
                                glimmer_mode: self.glimmer_mode(),
                                cache: Some(&mut *cache),
                                layer_idx: i,
                                shared_kv: &mut shared_kv,
                                formulation,
                                additive_gqa: false,
                                step: StepAttention::Reference,
                                narrowing: MaskNarrowing::Causal,
                            };
                            h_piece = layer.forward(
                                &h_piece,
                                &cos_d,
                                &sin_d,
                                AttnMask::Causal,
                                &mut state,
                            )?;
                            if let Some(feature) = deepstack_piece.get(i) {
                                h_piece = add_visual_features(&h_piece, mask_piece, feature)?;
                            }
                            Ok(())
                        },
                    )?;
                    if end == s {
                        last_h = Some(h_piece);
                    }
                }
                return last_h
                    .ok_or_else(|| Error::Msg("mrope_deepstack_hidden: empty prompt".into()));
            }
        }
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            self.dtype,
            &self.device,
        )?;
        // The hidden state + RoPE tables follow each layer onto its device (a no-op clone for a
        // single-device model); DeepStack features are moved onto the running device by the fusion.
        let mut cur = h0.device().clone();
        let mut cos_d = cos.clone();
        let mut sin_d = sin.clone();
        // Qwen3-VL only (Gemma 4 is refused above), so no layer ever reads or writes this.
        let mut shared_kv = SharedKv::default();
        if self.stack.is_host_streamed() {
            return Err(Error::Unsupported(
                "mrope_deepstack_hidden requires resident or sequential layers; use \
                 encode_taps_from_embeds for host-streamed encoders"
                    .into(),
            ));
        }
        let mut h = h0;
        self.stack.run_range(
            self.loaded_layers(),
            &self.cfg,
            &self.device,
            &self.layer_devices,
            None,
            |i, layer| {
                crate::decode::cancel::check_canceled()?;
                let dev = &self.layer_devices[i];
                if !cur.same_device(dev) {
                    cos_d = cos.to_device(dev)?;
                    sin_d = sin.to_device(dev)?;
                    cur = dev.clone();
                    h = h.to_device(dev)?;
                }
                let mut state = LayerState {
                    glimmer_mode: self.glimmer_mode(),
                    cache: Some(&mut *cache),
                    layer_idx: i,
                    shared_kv: &mut shared_kv,
                    formulation,
                    additive_gqa: false,
                    step: StepAttention::Reference,
                    narrowing: MaskNarrowing::Causal,
                };
                h = layer.forward(&h, &cos_d, &sin_d, AttnMask::Causal, &mut state)?;
                if let Some(feature) = deepstack.get(i) {
                    h = add_visual_features(&h, visual_pos_mask, feature)?;
                }
                Ok(())
            },
        )?;
        Ok(h)
    }

    /// Batched forward over a **left-padded** `[batch, seq]` step with **per-sequence** RoPE positions
    /// and an explicit additive attention mask — the decode primitive the dynamic-batch scheduler
    /// (story 7255) runs each step.
    ///
    /// `input_ids` is `[batch, seq]` (u32); `tables` holds the `[batch, seq, head_dim]` per-row
    /// position tables (from [`CausalLm::rope_tables`]); `mask` is an additive
    /// `[batch, 1, seq, k_total]` score mask (`0` keep, large-negative block) covering left-padding +
    /// causality. Returns logits for the **last column** `[batch, vocab]` — left-padding right-aligns
    /// every row's last real token to that column, so one slice serves the whole batch.
    ///
    /// A Gemma 4 stack's `sliding_attention` layers narrow this mask further, adding their window
    /// band to whatever the caller supplied — so left-padding and the window both hold.
    pub fn decode_logits_masked(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let embeds = self.embed(input_ids)?;
        self.forward_to_last_logits(&embeds, cache, tables, AttnMask::Additive(mask), false)
    }

    /// Whether a left-padded wave decodes through [`Self::decode_logits_left_padded`].
    pub(crate) fn decodes_waves_in_fixed_order(&self) -> bool {
        self.cfg.architecture == Architecture::Glimmer
    }

    /// Active kernel and tiling settings for Glimmer CUDA Q8 W8A16 diagnostics (SW-7711).
    #[allow(dead_code)]
    pub(crate) fn glimmer_w8a16_kernel_settings(&self) -> Option<GlimmerW8A16KernelSettings> {
        glimmer_w8a16_kernel_settings_for(self.glimmer_mode(), self.decodes_waves_in_fixed_order())
    }

    /// Next-token logits `[batch, vocab]` for one token per sequence of a wave whose sequence
    /// `i` starts at cache column `pads[i]`, through the products and attention of one-token
    /// decoding ([`Self::decodes_waves_in_fixed_order`]).
    ///
    /// Given the same cached keys and values, a sequence gets the bits of its own step outside
    /// the wave. Prefilling each sequence alone gives it the same keys and values.
    pub(crate) fn decode_logits_left_padded(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        pads: &[u32],
    ) -> Result<Tensor> {
        let (batch, rows) = input_ids.dims2()?;
        let base = cache.offset();
        if rows != 1
            || base <= 0
            || pads.len() != batch
            || pads.iter().any(|&pad| i64::from(pad) >= i64::from(base))
        {
            return Err(Error::Msg(format!(
                "a wave step needs one token and one prompt start before column {base} for each \
                 of its {batch} sequences, got {rows} tokens and starts {pads:?}"
            )));
        }
        let pads = Tensor::new(pads, &self.device)?;
        let step = GlimmerStep {
            products: Products::FixedOrder,
            pads: Some(&pads),
        };
        let (h, _) = self.run_decoder_stack_tapped_with_mask(
            &self.embed(input_ids)?,
            cache,
            tables,
            StackMask::Uniform {
                mask: AttnMask::Causal,
                narrowing: MaskNarrowing::Causal,
            },
            None,
            None,
            self.attn_formulation,
            false,
            false,
            Some(step),
        )?;
        let logits = self.project_logits_with(&h, Products::FixedOrder)?;
        Ok(logits.reshape((batch, self.cfg.vocab_size as usize))?)
    }

    /// [`CausalLm::decode_logits_masked`] attending the additive `mask` **un-expanded**: every
    /// grouped-query layer that can express it (no score soft-cap, no sliding window, not MLA)
    /// attends through [`sdpa_gqa`] — the query groups folded onto the sequence axis over the
    /// cache's K/V as handed back, so a static cache's narrowed views are read in place and no
    /// [`repeat_kv`] expansion (nor a transposed-key copy)
    /// is made per step. The mask may itself be a strided view (a narrowed, preallocated mask).
    ///
    /// Opt-in rather than the [`decode_logits_masked`](Self::decode_logits_masked) default because
    /// the folded GEMMs differ from the expanded ones by the backend's reduction order (see
    /// [`AttnFormulation`]); existing masked callers keep the arithmetic their parity evidence was
    /// measured on. A layer that cannot express it keeps the expanded path.
    pub fn decode_logits_masked_gqa(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let embeds = self.embed(input_ids)?;
        self.forward_to_last_logits(&embeds, cache, tables, AttnMask::Additive(mask), true)
    }

    /// CUDA-graph-capturable batched `B=2` CFG single-token decode step over two separate `B=1`
    /// device-positions [`StepKvCache`]s (`pos_cache` = row 0 / conditional, `neg_cache` = row 1 /
    /// unconditional).
    ///
    /// Batches `[2, 1, hidden]` across embeddings, Q/K/V, O, MLP, and `lm_head` (reading every
    /// weight matrix once per token), while each branch writes and attends its own static KV cache
    /// via device-staged positions (`DeviceRope` + `update_indexed` + `attend_decode_cuda`) with
    /// zero host reads or host uploads.
    pub fn decode_logits_cfg_device_step(
        &self,
        input_ids: &Tensor,
        pos_cache: &mut StepKvCache,
        neg_cache: &mut StepKvCache,
        cfg_rope_pos: &Tensor,
    ) -> Result<Tensor> {
        self.require_causal_capable("decode_logits_cfg_device_step")?;
        if let Err(reason) = self.device_positions_support() {
            return Err(Error::Unsupported(format!(
                "decode_logits_cfg_device_step: {reason}"
            )));
        }
        let (b, s) = input_ids.dims2()?;
        if b != 2 || s != 1 {
            return Err(Error::Msg(format!(
                "decode_logits_cfg_device_step expects [2, 1] input ids, got [{b}, {s}]"
            )));
        }
        if cfg_rope_pos.dims() != [2] || cfg_rope_pos.dtype() != DType::F32 {
            return Err(Error::Msg(format!(
                "decode_logits_cfg_device_step expects [2] f32 cfg_rope_pos, got {:?} {:?}",
                cfg_rope_pos.dims(),
                cfg_rope_pos.dtype()
            )));
        }
        if pos_cache.device_positions().is_none() || neg_cache.device_positions().is_none() {
            return Err(Error::Unsupported(
                "decode_logits_cfg_device_step requires static caches with device positions".into(),
            ));
        }
        let Stack::Resident(layers) = &self.stack else {
            return Err(Error::Unsupported(
                "decode_logits_cfg_device_step requires resident layers".into(),
            ));
        };
        pos_cache.stage_positions()?;
        neg_cache.stage_positions()?;
        let (cos, sin) = self.device_rope.cos_sin(cfg_rope_pos, self.dtype)?;
        let rotary_dim = cos.dim(2)?;
        let primary = (
            cos.reshape((2, 1, rotary_dim))?,
            sin.reshape((2, 1, rotary_dim))?,
        );
        let full = match &self.device_rope_full {
            Some(r) => {
                let (fc, fs) = r.cos_sin(cfg_rope_pos, self.dtype)?;
                let fd = fc.dim(2)?;
                Some((fc.reshape((2, 1, fd))?, fs.reshape((2, 1, fd))?))
            }
            None => None,
        };
        let tables = RopeTables { primary, full };
        let mut h = self.embed(input_ids)?;
        for (i, layer) in layers.iter().enumerate() {
            let (cos, sin) = tables.for_type(self.cfg.layer_type(i));
            h = layer.forward_cfg_device_step(&h, cos, sin, pos_cache, neg_cache, i)?;
        }
        let logits = self.project_logits(&h)?;
        Ok(logits.reshape((2, self.cfg.vocab_size as usize))?)
    }

    /// **Per-sequence** batched decode step for iteration-level continuous batching (story 7347,
    /// `Throughput` mode): the embeddings / projections / MLP / lm_head are **batched** over the active
    /// sequences, but attention runs **per-sequence** — each row attends only its own sequence's real
    /// KV in `caches[i]` (its own paged cache, gathered to true length), with no padding mask. Returns
    /// the **last column** logits `[batch, vocab]`.
    ///
    /// `input_ids` is `[batch, seq]` (u32); `positions` are the per-row absolute RoPE positions (length
    /// `batch * seq`, row-major — for a decode step `seq == 1`, one position per sequence at its own
    /// offset). `caches.len()` must equal the batch. Unlike [`CausalLm::decode_logits`] run per row,
    /// the batched projections here are **not** bit-identical to the batch-1 logits — the batched matmul
    /// is not M-invariant on a GPU, so a row *tracks* its batch-1 run only to sub-ULP (the documented
    /// Throughput tradeoff that buys the weight-read amortization). The bit-exact continuous path runs
    /// each sequence through [`CausalLm::decode_logits`] on its own cache instead.
    ///
    /// **Not available for Gemma 4.** The shared block pool is sized once from a single
    /// `(n_kv_heads, head_dim)`, and Gemma 4's layer types disagree on both (8×256 vs 1×512), so one
    /// pool cannot hold the stack. Refused by name for the same reason MLA is — the bit-exact
    /// `Exact` continuous mode serves it instead.
    pub fn decode_logits_per_seq(
        &self,
        input_ids: &Tensor,
        caches: &mut [&mut PagedKvCache],
        positions: &[i32],
    ) -> Result<Tensor> {
        self.require_causal_capable("decode_logits_per_seq")?;
        if self.cfg.is_gemma4() {
            return Err(Error::Unsupported(
                "continuous-batching Throughput mode is not supported for Gemma 4: its layer types \
                 have different KV-head counts and head dims, which the single-shape paged block \
                 pool cannot hold. Use the Exact mode."
                    .to_string(),
            ));
        }
        let (b, s) = input_ids.dims2()?;
        if caches.len() != b {
            return Err(crate::error::Error::Msg(format!(
                "decode_logits_per_seq: {} caches for a batch of {b}",
                caches.len()
            )));
        }
        if positions.len() != b * s {
            return Err(crate::error::Error::Msg(format!(
                "decode_logits_per_seq: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        // Story 7485: a batched **prefill** wave's caches are fresh (never written), so `reserve_step`
        // would fail for lack of a pool store; seed it from the model's cfg head shape + compute dtype
        // + device (idempotent — a no-op on every decode step, where the lanes already prefilled). The
        // shared pool means seeding via any one cache initializes it for the whole wave.
        if let Some(c) = caches.first() {
            c.ensure_pool_store(
                self.cfg.num_kv_heads as usize,
                self.cfg.head_dim as usize,
                self.dtype,
                &self.device,
            )?;
        }
        // Story 7453: reserve this step's positions for every sequence (advance the block tables), then
        // build the **one** gather index spanning all sequences' pooled token slots — the per-layer
        // attention does a single `index_select`, not an O(N) per-sequence gather.
        for c in caches.iter_mut() {
            c.reserve_step(s)?;
        }
        let plan = ThroughputGather::build(
            caches,
            self.cfg.num_kv_heads as usize,
            self.cfg.head_dim as usize,
            &self.device,
        )?;
        let tables = self.rope_tables(positions, b as i32, s as i32)?;
        let (cos, sin) = tables.uniform();
        if self.stack.is_host_streamed() {
            return Err(Error::Unsupported(
                "decode_logits_per_seq requires resident or sequential layers; host-streamed \
                 models do not support continuous-batching Throughput mode"
                    .into(),
            ));
        }
        let mut h = self.embed(input_ids)?;
        self.stack.run_range(
            self.loaded_layers(),
            &self.cfg,
            &self.device,
            &self.layer_devices,
            None,
            |i, layer| {
                h = layer.forward_per_seq(&h, cos, sin, caches, &plan, i)?;
                Ok(())
            },
        )?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?; // [b, 1, hidden]
        let logits = self.project_logits(&last_h)?; // [b, 1, vocab]
        Ok(logits.reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// Compute Gemma 4 per-layer-type sliding vision mask (`[B, 1, seq_len, seq_len]`) when the
    /// checkpoint uses `use_bidirectional_attention: "vision"` and at least one batch item carries
    /// visual spans. Returns `None` when plain causal sliding attention suffices.
    pub fn gemma4_sliding_mask(
        &self,
        block_ids_rows: &[&[i32]],
        pad_lens: &[usize],
        seq_len: usize,
    ) -> Result<Option<Tensor>> {
        let Some(g) = self.cfg.gemma4.as_deref() else {
            return Ok(None);
        };
        if g.bidirectional != Some(BidirectionalAttention::Vision) {
            return Ok(None);
        }
        let Some(window) = g.sliding.sliding_window else {
            return Ok(None);
        };
        if !block_ids_rows.iter().any(|r| has_gemma4_vision_blocks(r)) {
            return Ok(None);
        }
        let m = build_gemma4_sliding_vision_mask(
            block_ids_rows,
            pad_lens,
            seq_len,
            window as usize,
            self.dtype,
            &self.device,
        )?;
        Ok(Some(m))
    }

    /// Forward precomputed `embeds` `[B, S, hidden]` under per-sequence `tables` and Gemma 4
    /// per-layer-type prefill masks (`full_mask` on `full_attention` layers, optional bidirectional
    /// `sliding_mask` on `sliding_attention` layers), returning last-position logits `[B, vocab]`.
    fn decode_stack_from_embeds_vision(
        &self,
        embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        full_mask: AttnMask<'_>,
        sliding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.require_causal_capable("decode_logits_from_embeds_vision")?;
        let stack_mask = match sliding_mask {
            Some(sliding) => StackMask::Gemma4Vision {
                full: full_mask,
                sliding,
            },
            None => StackMask::Uniform {
                mask: full_mask,
                narrowing: MaskNarrowing::Causal,
            },
        };
        self.run_decoder_stack_with_mask(
            embeds,
            cache,
            tables,
            stack_mask,
            None,
            self.attn_formulation,
            false,
            false,
        )
    }

    pub fn decode_logits_from_embeds_vision(
        &self,
        embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        full_mask: AttnMask<'_>,
        sliding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, s, _) = embeds.dims3()?;
        let h =
            self.decode_stack_from_embeds_vision(embeds, cache, tables, full_mask, sliding_mask)?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
        Ok(self
            .project_logits(&last_h)?
            .reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// Same as [`decode_logits_from_embeds_vision`](Self::decode_logits_from_embeds_vision), also
    /// returning post-`model.norm` hidden states `[B, S, hidden]` when `want_hidden` is true.
    pub fn decode_logits_from_embeds_vision_with_hidden(
        &self,
        embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        full_mask: AttnMask<'_>,
        sliding_mask: Option<&Tensor>,
        want_hidden: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, s, _) = embeds.dims3()?;
        let h =
            self.decode_stack_from_embeds_vision(embeds, cache, tables, full_mask, sliding_mask)?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
        let logits = self
            .project_logits(&last_h)?
            .reshape((b, self.cfg.vocab_size as usize))?;
        let hidden = if want_hidden {
            let norm = self.require_norm()?;
            Some(self.final_norm(&h, norm)?)
        } else {
            None
        };
        Ok((logits, hidden))
    }

    /// Batched all-position verify forward `[B, S, vocab]` from token ids with explicit full and
    /// sliding additive masks and optional post-norm hidden states `[B, S, hidden]`.
    pub fn decode_logits_verify_explicit(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        positions: &[i32],
        full_mask: AttnMask<'_>,
        sliding_mask: Option<&Tensor>,
        want_hidden: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.require_causal_capable("decode_logits_verify_explicit")?;
        let (b, s) = input_ids.dims2()?;
        let embeds = self.embed(input_ids)?;
        let tables = self.rope_tables(positions, b as i32, s as i32)?;
        let h =
            self.decode_stack_from_embeds_vision(&embeds, cache, &tables, full_mask, sliding_mask)?;
        let logits = self.project_logits(&h)?;
        let hidden = if want_hidden {
            let norm = self.require_norm()?;
            Some(self.final_norm(&h, norm)?)
        } else {
            None
        };
        Ok((logits, hidden))
    }

    /// All-position logits `[1, S, vocab]` from precomputed `embeds` with optional Gemma 4
    /// `sliding_mask` on `sliding_attention` layers (strictly causal on `full_attention` layers).
    pub fn decode_logits_all_from_embeds_vision(
        &self,
        embeds: &Tensor,
        cache: &mut dyn KvCache,
        sliding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.require_causal_capable("decode_logits_all_from_embeds_vision")?;
        let s = embeds.dim(1)? as i32;
        let tables = self.rope_tables_seq(s, cache.offset())?;
        let stack_mask = match sliding_mask {
            Some(sliding) => StackMask::Gemma4Vision {
                full: AttnMask::Causal,
                sliding,
            },
            None => StackMask::Uniform {
                mask: AttnMask::Causal,
                narrowing: MaskNarrowing::Causal,
            },
        };
        let h = self.run_decoder_stack_with_mask(
            embeds,
            cache,
            &tables,
            stack_mask,
            None,
            self.attn_formulation,
            false,
            false,
        )?;
        self.project_logits(&h)
    }

    /// Run `embeds` (`[1, S, hidden]`) through the decoder from an empty cache with optional Gemma 4
    /// `sliding_mask` and project each position's logits in small chunks so large vocabularies
    /// (e.g. Gemma 4's 262k vocab) never materialize `[1, S, vocab]` all at once.
    pub(crate) fn each_logits_from_embeds_vision(
        &self,
        embeds: &Tensor,
        sliding_mask: Option<&Tensor>,
        on_row: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        const CHUNK: usize = 16;
        self.require_causal_capable("each_logits_from_embeds_vision")?;
        let (_, s, _) = embeds.dims3()?;
        let tables = self.rope_tables_seq(s as i32, 0)?;
        let h = {
            let mut cache = self.new_cache();
            self.decode_stack_from_embeds_vision(
                embeds,
                &mut cache,
                &tables,
                AttnMask::Causal,
                sliding_mask,
            )?
        };
        let vocab = self.cfg.vocab_size as usize;
        for start in (0..s).step_by(CHUNK) {
            let len = (s - start).min(CHUNK);
            let slice = h.narrow(1, start, len)?.contiguous()?;
            let logits = self.project_logits(&slice)?.to_dtype(DType::F32)?;
            let flat = logits.flatten_all()?.to_vec1::<f32>()?;
            for row in flat.chunks_exact(vocab) {
                on_row(row);
            }
        }
        Ok(())
    }

    /// Single-sequence / uniform-batch last-position logits from precomputed `embeds` with optional
    /// Gemma 4 `sliding_mask` on `sliding_attention` layers.
    pub fn decode_logits_from_embeds_vision_seq(
        &self,
        embeds: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
        sliding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let s = embeds.dim(1)? as i32;
        let tables = self.rope_tables_seq(s, offset)?;
        self.decode_logits_from_embeds_vision(
            embeds,
            cache,
            &tables,
            AttnMask::Causal,
            sliding_mask,
        )
    }

    /// Run a forward step over token ids and return logits for **every** position, `[batch, seq,
    /// vocab]`. The all-positions forward speculative decoding (stories 7259 / 7260) runs to verify
    /// `[cur, draft₁ … draftₖ]` in one pass — `logits[.., i, ..]` predicts the token after position
    /// `i`. `offset` is the position of the first input token (number of cached positions); the mask
    /// is the implicit bottom-right causal one.
    pub fn decode_logits_all(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Tensor> {
        self.require_causal_capable("decode_logits_all")?;
        let embeds = self.embed(input_ids)?;
        let s = embeds.dim(1)? as i32;
        let tables = self.rope_tables_seq(s, offset)?;
        let h = self.run_decoder_stack(&embeds, cache, &tables, AttnMask::Causal, false)?;
        self.project_logits(&h) // [b, s, vocab]
    }

    /// Run the decoder stack over `input_embeds` with the given RoPE tables and attention mask, and
    /// project the **last column** to logits `[batch, vocab]`. The shared core of the single and
    /// batched forwards: they differ only in how the tables and `mask` are built.
    fn forward_to_last_logits(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        mask: AttnMask<'_>,
        additive_gqa: bool,
    ) -> Result<Tensor> {
        self.require_causal_capable("forward_to_last_logits")?;
        let (b, s, _) = input_embeds.dims3()?;
        let h = self.run_decoder_stack(input_embeds, cache, tables, mask, additive_gqa)?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?; // [b, 1, hidden]
        let logits = self.project_logits(&last_h)?; // [b, 1, vocab]
        Ok(logits.reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// Run the decoder stack, returning the final hidden states `[batch, seq, hidden]` (pre-norm /
    /// pre-`lm_head`). Shared by the last-position and all-position projections.
    fn run_decoder_stack(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        mask: AttnMask<'_>,
        additive_gqa: bool,
    ) -> Result<Tensor> {
        self.run_decoder_stack_collecting(
            input_embeds,
            cache,
            tables,
            mask,
            None,
            self.attn_formulation,
            additive_gqa,
            false,
        )
    }

    /// [`CausalLm::run_decoder_stack`] with an optional sink for **every** layer's output — the one
    /// loop, so the hidden-state-stack forward cannot drift from the logits forward (device hops,
    /// mask carrying, and RoPE-table placement included).
    #[allow(clippy::too_many_arguments)]
    fn run_decoder_stack_collecting(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        mask: AttnMask<'_>,
        collect: Option<&mut Vec<Tensor>>,
        formulation: AttnFormulation,
        additive_gqa: bool,
        indexed: bool,
    ) -> Result<Tensor> {
        self.run_decoder_stack_with_mask(
            input_embeds,
            cache,
            tables,
            StackMask::Uniform {
                mask,
                narrowing: MaskNarrowing::Causal,
            },
            collect,
            formulation,
            additive_gqa,
            indexed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_stack_with_mask(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        stack_mask: StackMask<'_>,
        collect: Option<&mut Vec<Tensor>>,
        formulation: AttnFormulation,
        additive_gqa: bool,
        indexed: bool,
    ) -> Result<Tensor> {
        self.run_decoder_stack_tapped_with_mask(
            input_embeds,
            cache,
            tables,
            stack_mask,
            collect,
            None,
            formulation,
            additive_gqa,
            indexed,
            None,
        )
        .map(|(h, _)| h)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_stack_tapped_with_mask(
        &self,
        input_embeds: &Tensor,
        cache: &mut dyn KvCache,
        tables: &RopeTables,
        stack_mask: StackMask<'_>,
        mut collect: Option<&mut Vec<Tensor>>,
        taps: Option<(&[usize], Option<usize>)>,
        formulation: AttnFormulation,
        additive_gqa: bool,
        indexed: bool,
        glimmer: Option<GlimmerStep<'_>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if self.cfg.architecture == Architecture::Glimmer {
            let expected = self.packed_glimmer_cache().map(|cfg| cfg.tier());
            let actual = cache
                .as_any_mut()
                .downcast_mut::<StepKvCache>()
                .and_then(|c| c.glimmer_packed_tier());
            if expected != actual || (expected.is_some() && indexed) {
                return Err(Error::Config(
                    "Glimmer cache does not match the bound execution mode".into(),
                ));
            }
        }
        // A short cached causal step on a model whose static caches stage device positions
        // attends with the length-aware decode attention on every cache (see
        // `StepAttention::Decode`), from the cache's length before the step. A forward from an
        // empty cache (a prompt prefill, a text encoder) keeps the reference attention.
        let decode_start = (!indexed
            && cache.offset() > 0
            && formulation.selector() == AttnFormulation::Gqa
            && !additive_gqa
            && matches!(
                stack_mask,
                StackMask::Uniform {
                    mask: AttnMask::Causal,
                    ..
                }
            )
            && input_embeds.dim(1)? <= MAX_DEVICE_STEP_TOKENS
            && !crate::primitives::in_prefill()
            && self.device_positions_active())
        .then(|| {
            let start = u32::try_from(cache.offset())
                .map_err(|_| Error::Msg(format!("negative cache length {}", cache.offset())))?;
            Ok::<_, Error>(Tensor::new(&[start], &self.device)?)
        })
        .transpose()?;
        let glimmer_starts;
        let step = if let Some(GlimmerStep { products, pads }) = glimmer {
            if self.cfg.architecture != Architecture::Glimmer
                || indexed
                || decode_start.is_some()
                || crate::primitives::in_prefill()
                || !matches!(
                    stack_mask,
                    StackMask::Uniform {
                        mask: AttnMask::Causal,
                        ..
                    }
                )
            {
                return Err(Error::Config(
                    "a Glimmer continuation requires a host-position causal step".into(),
                ));
            }
            let base = usize::try_from(cache.offset())
                .map_err(|_| Error::Msg("negative Glimmer cache position".into()))?;
            let rows = input_embeds.dim(1)?;
            match products {
                Products::FixedOrder => {
                    glimmer_starts = glimmer_attention_starts(base, rows, &self.device)?;
                    StepAttention::GlimmerFixed {
                        base,
                        starts: &glimmer_starts,
                        pads,
                    }
                }
                Products::Ordinary => StepAttention::Reference,
            }
        } else {
            match (indexed, &decode_start) {
                (true, _) => StepAttention::Indexed,
                (false, Some(start)) => StepAttention::Decode(start),
                (false, None) => StepAttention::Reference,
            }
        };
        // Gemma 4's KV-sharing tail reads keys/values published **within one forward**. Upstream
        // keeps `shared_kv_states` alive across decode steps (they are the prefill's full-length
        // keys); this decoder does not carry them in the cache, so a continued generation would
        // hand the tail only the current step's keys — a different model, silently. A single
        // forward from an empty cache, which is what a text encoder runs, is exact.
        if self.kv_sharing && cache.offset() > 0 {
            return Err(Error::Unsupported(format!(
                "num_kv_shared_layers needs the donor layers' full-length keys, which this decoder \
                 publishes per forward rather than storing across steps; continuing from a cache \
                 of {} positions would attend only this step's keys. Run the sequence as one \
                 forward from an empty cache.",
                cache.offset()
            )));
        }
        let mut h = input_embeds.clone();
        if let Some(sink) = collect.as_deref_mut() {
            sink.push(h.clone());
        }
        // The hidden state and the RoPE tables follow each layer onto its device; an explicit additive
        // mask (batched decode) is carried across too. All `to_device`s are no-op clones for a model
        // whose layers share one device, so the common path pays nothing.
        let mut cur = h.device().clone();
        let mut tables_d = tables.clone();
        // Gemma 4's KV-sharing tail reads the keys/values published earlier in **this** forward.
        // Untouched (and never allocated into) by every model without a sharing tail.
        let mut shared_kv = SharedKv::default();
        let (full_template, mut full_mask_d, mut sliding_mask_d) = match stack_mask {
            StackMask::Uniform { mask, .. } => {
                let d = match mask {
                    AttnMask::Additive(m) | AttnMask::AdditiveSliding { additive: m, .. } => {
                        Some(m.clone())
                    }
                    _ => None,
                };
                (mask, d, None)
            }
            StackMask::Gemma4Vision { full, sliding } => {
                let d = match full {
                    AttnMask::Additive(m) | AttnMask::AdditiveSliding { additive: m, .. } => {
                        Some(m.clone())
                    }
                    _ => None,
                };
                (full, d, Some(sliding.clone()))
            }
        };
        let uniform_narrowing = match stack_mask {
            StackMask::Uniform { narrowing, .. } => narrowing,
            StackMask::Gemma4Vision { .. } => MaskNarrowing::Causal,
        };
        let mut tapped_slots: Vec<Option<Tensor>> =
            taps.map_or_else(Vec::new, |(l, _)| vec![None; l.len()]);
        let mut run_one = |i: usize, layer: &LlamaLayer| -> Result<()> {
            let dev = &self.layer_devices[i];
            if !cur.same_device(dev) {
                h = h.to_device(dev)?;
                tables_d = tables.to_device(dev)?;
                if let Some(m) = &full_mask_d {
                    full_mask_d = Some(m.to_device(dev)?);
                }
                if let Some(m) = &sliding_mask_d {
                    sliding_mask_d = Some(m.to_device(dev)?);
                }
                cur = dev.clone();
            }
            let layer_kind = self.cfg.layer_type(i);
            let (layer_mask, narrowing) = match (&sliding_mask_d, layer_kind) {
                (Some(s_mask), LayerAttentionType::Sliding) => {
                    (AttnMask::Additive(s_mask), MaskNarrowing::Explicit)
                }
                _ => {
                    let lm = match full_template {
                        AttnMask::Causal => AttnMask::Causal,
                        AttnMask::None => AttnMask::None,
                        AttnMask::Additive(_) => AttnMask::Additive(full_mask_d.as_ref().unwrap()),
                        AttnMask::AdditiveSliding { window, .. } => AttnMask::AdditiveSliding {
                            additive: full_mask_d.as_ref().unwrap(),
                            window,
                        },
                        AttnMask::SlidingCausal { window } => AttnMask::SlidingCausal { window },
                    };
                    (lm, uniform_narrowing)
                }
            };
            let (cos_d, sin_d) = tables_d.for_type(layer_kind);
            let mut state = LayerState {
                glimmer_mode: self.glimmer_mode(),
                cache: Some(&mut *cache),
                layer_idx: i,
                shared_kv: &mut shared_kv,
                formulation,
                additive_gqa,
                step,
                narrowing,
            };
            #[cfg(all(test, feature = "model-inference-proof"))]
            glimmer_components::start(i);
            h = layer.forward(&h, cos_d, sin_d, layer_mask, &mut state)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            glimmer_components::end(&h);
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::glimmer_parity::layer(i, &h);
            if let Some(sink) = collect.as_deref_mut() {
                sink.push(h.clone());
            }
            if let Some((tap_layers, keep)) = taps {
                if tap_layers.contains(&i) {
                    let s = h.dim(1)?;
                    let slice = match keep {
                        Some(k) if s > k => h.narrow(1, s - k, k)?,
                        _ => h.clone(),
                    };
                    let slice = if slice.device().same_device(&self.device) {
                        slice
                    } else {
                        slice.to_device(&self.device)?
                    };
                    for (slot_idx, &want) in tap_layers.iter().enumerate() {
                        if want == i {
                            tapped_slots[slot_idx] = Some(slice.clone());
                        }
                    }
                }
            }
            Ok(())
        };
        // A canceled prefill owns an unfinished cache and must stop at the next layer.
        // Ordinary token decode keeps its existing completed-token cancellation semantics.
        let cancel = if crate::primitives::in_prefill() {
            crate::decode::cancel::current_cancel()
        } else {
            None
        };
        self.stack.run_range(
            self.loaded_layers(),
            &self.cfg,
            &self.device,
            &self.layer_devices,
            cancel.as_ref(),
            |i, layer| run_one(i, layer),
        )?;
        let tapped = if let Some((tap_layers, _)) = taps {
            let mut picked = Vec::with_capacity(tap_layers.len());
            for (slot_idx, slot) in tapped_slots.into_iter().enumerate() {
                picked.push(slot.ok_or_else(|| {
                    Error::Config(format!(
                        "tapped layer {} out of range for {}-layer CausalLm",
                        tap_layers[slot_idx], self.cfg.num_layers
                    ))
                })?);
            }
            Some(Tensor::cat(&picked, 2)?)
        } else {
            None
        };
        Ok((h, tapped))
    }

    fn final_norm(&self, x: &Tensor, norm: &Tensor) -> Result<Tensor> {
        let eps = f64::from(self.cfg.rms_norm_eps);
        if self.cfg.architecture == Architecture::Glimmer {
            glimmer_norm(x, norm, eps)
        } else {
            rms_norm(x, norm, eps)
        }
    }

    /// Final RMSNorm + `lm_head` (+ Gemma-2 logit soft-cap) over hidden states `[batch, n, hidden]`,
    /// giving logits `[batch, n, vocab]`. `n` is `1` for the last-position forward, `seq` for the
    /// all-positions one.
    fn project_logits(&self, h: &Tensor) -> Result<Tensor> {
        self.project_logits_with(h, Products::Ordinary)
    }

    fn project_logits_with(&self, h: &Tensor, products: Products) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Head);
        let norm = self.require_norm()?;
        let lm_head = self.require_lm_head()?;
        let normed = self.final_norm(h, norm)?;
        // When sharded, the final norm sits on the last shard but the LM head may live elsewhere
        // (tied embeddings stay on the first shard); move the small hidden state to the head's device.
        let normed = normed.to_device(&lm_head.device)?;
        let logits = if products == Products::FixedOrder {
            lm_head.projection.forward_fixed_order(&normed)?
        } else if self.upcast_projections {
            lm_head.projection.forward_upcast(&normed)?
        } else {
            lm_head.projection.forward(&normed)?
        };
        let logits = if self.cfg.architecture == Architecture::Glimmer {
            #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
            glimmer_training::forward::head(&normed, &logits);
            logits
                .to_dtype(DType::F32)?
                .affine(core_llm::glimmer::OUTPUT_MULTIPLIER, 0.)?
        } else {
            logits
        };
        // Gemma-2 soft-caps the final logits.
        match self.final_softcap {
            Some(c) => Ok(soft_cap(&logits, c)?),
            None => Ok(logits),
        }
    }
}

impl crate::models::block_draft::TargetHead for CausalLm {
    fn logits(&self, rows: &Tensor) -> Result<Tensor> {
        // CRITICAL (SW-7413): Gemma 4 DFlash2 applies NO `final_logit_softcapping`.
        self.lm_head_raw(rows)
    }

    fn scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let (groups, senders, hidden) = rows.dims3()?;
        let flat = rows.reshape((groups * senders, hidden))?;
        let full = self
            .lm_head_raw(&flat)?
            .to_dtype(DType::F32)?
            .reshape((groups, senders, ()))?;
        let k = ids.dim(1)?;
        let idx = ids
            .to_device(full.device())?
            .unsqueeze(1)?
            .broadcast_as((groups, senders, k))?
            .contiguous()?;
        Ok(full.gather(&idx, 2)?)
    }
}

#[cfg(test)]
pub(crate) struct Gemma4Layer0BatchTrace {
    pub(crate) input: Tensor,
    pub(crate) residual_before_ffn: Tensor,
    pub(crate) router_logits: Tensor,
    pub(crate) router_probs: Tensor,
    pub(crate) topk_indices: Tensor,
    pub(crate) topk_weights: Tensor,
    pub(crate) mlp_branch_out: Tensor,
    pub(crate) moe_branch_out: Tensor,
    pub(crate) output: Tensor,
    pub(crate) all_logits: Tensor,
}

#[cfg(test)]
impl CausalLm {
    pub(crate) fn gemma4_moe_expert_kind(
        &self,
        layer_idx: usize,
        expert: usize,
        part: crate::primitives::moe::ExpertPart,
    ) -> Option<crate::primitives::projection::ProjectionKind> {
        let layer = self.stack.resident_layers()?.get(layer_idx)?;
        match &layer.ffn {
            Ffn::Gemma4Moe { moe, .. } => Some(moe.expert_kind(expert, part)),
            Ffn::Moe(m) => Some(m.expert_kind(expert, part)),
            Ffn::Dense(_) => None,
        }
    }

    pub(crate) fn gemma4_moe_num_experts(&self, layer_idx: usize) -> Option<usize> {
        let layer = self.stack.resident_layers()?.get(layer_idx)?;
        match &layer.ffn {
            Ffn::Gemma4Moe { moe, .. } => Some(moe.num_experts()),
            Ffn::Moe(m) => Some(m.num_experts()),
            Ffn::Dense(_) => None,
        }
    }

    pub(crate) fn debug_gemma4_layer0_batch_trace(
        &self,
        input_ids: &Tensor,
    ) -> Result<Gemma4Layer0BatchTrace> {
        let layers = self
            .stack
            .resident_layers()
            .ok_or_else(|| Error::Msg("sequential stack has no resident layers".into()))?;
        let layer0 = layers
            .first()
            .ok_or_else(|| Error::Msg("model has zero layers".into()))?;
        let embeds = self.embed(input_ids)?;
        let s = embeds.dim(1)? as i32;
        let tables = self.rope_tables_seq(s, 0)?;
        let mut cache = self.new_cache();
        let mut shared_kv = SharedKv::default();

        let trace0 = {
            let kind0 = self.cfg.layer_type(0);
            let (cos0, sin0) = tables.for_type(kind0);
            let mut state0 = LayerState {
                glimmer_mode: self.glimmer_mode(),
                cache: Some(&mut cache),
                layer_idx: 0,
                shared_kv: &mut shared_kv,
                formulation: self.attn_formulation,
                additive_gqa: false,
                step: StepAttention::Reference,
                narrowing: MaskNarrowing::Causal,
            };
            layer0.forward_gemma4_traced(&embeds, cos0, sin0, AttnMask::Causal, &mut state0)?
        };
        let mut h = trace0.output.clone();
        for (i, layer) in layers.iter().enumerate().skip(1) {
            let kind = self.cfg.layer_type(i);
            let (cos_i, sin_i) = tables.for_type(kind);
            let mut state = LayerState {
                glimmer_mode: self.glimmer_mode(),
                cache: Some(&mut cache),
                layer_idx: i,
                shared_kv: &mut shared_kv,
                formulation: self.attn_formulation,
                additive_gqa: false,
                step: StepAttention::Reference,
                narrowing: MaskNarrowing::Causal,
            };
            h = layer.forward(&h, cos_i, sin_i, AttnMask::Causal, &mut state)?;
        }
        let all_logits = self.project_logits(&h)?;
        Ok(Gemma4Layer0BatchTrace {
            input: trace0.input,
            residual_before_ffn: trace0.residual_before_ffn,
            router_logits: trace0.moe.router_logits,
            router_probs: trace0.moe.router_probs,
            topk_indices: trace0.moe.topk_indices,
            topk_weights: trace0.moe.topk_weights,
            mlp_branch_out: trace0.mlp_branch_out,
            moe_branch_out: trace0.moe.moe_branch_out,
            output: trace0.output,
            all_logits,
        })
    }
}

/// Ensures one teardown `device.synchronize()` executes at the end of a host-streamed forward
/// (propagating errors on normal exit, and still synchronizing on early cancellation or error).
struct StreamTeardown<'a> {
    device: &'a Device,
    done: bool,
}

impl<'a> StreamTeardown<'a> {
    fn new(device: &'a Device) -> Self {
        Self {
            device,
            done: false,
        }
    }

    fn finish(mut self) -> Result<()> {
        use candle_layers::gen_core::exec_policy::ExecPolicy as _;
        self.done = true;
        candle_layers::exec_policy::CandleExecPolicy::new(self.device.clone())
            .synchronize()
            .map_err(|e| Error::Msg(e.to_string()))?;
        Ok(())
    }
}

impl Drop for StreamTeardown<'_> {
    fn drop(&mut self) {
        if !self.done {
            use candle_layers::gen_core::exec_policy::ExecPolicy as _;
            let _ = candle_layers::exec_policy::CandleExecPolicy::new(self.device.clone())
                .synchronize();
        }
    }
}

fn is_bidirectional_all_config(cfg: &ModelConfig) -> bool {
    cfg.gemma4
        .as_deref()
        .is_some_and(|g| g.bidirectional == Some(BidirectionalAttention::All))
}

/// Build a decoder's per-layer [`KvLayout`] directly from its [`ModelConfig`], compute [`DType`],
/// and per-layer devices. Shared by [`CausalLm::kv_layout`] and weightless admission-pricing tests.
pub(crate) fn kv_layout_for_config(
    cfg: &ModelConfig,
    dtype: DType,
    layer_devices: &[Device],
) -> KvLayout {
    let layers = layer_devices
        .iter()
        .enumerate()
        .map(|(i, dev)| {
            let device = dev.clone();
            if let Some(mla) = cfg.mla.filter(|_| cfg.is_mla()) {
                return Some(LayerKvShape {
                    retention: None,
                    kv_heads: cfg.num_heads.max(0) as usize,
                    key_dim: mla.q_head_dim().max(0) as usize,
                    value_dim: mla.v_head_dim.max(0) as usize,
                    device,
                });
            }
            if cfg.gemma4.as_deref().is_some_and(|g| g.is_kv_shared(i)) {
                return None;
            }
            let la = cfg.layer_attention(i);
            Some(LayerKvShape {
                retention: la
                    .sliding_window
                    .filter(|_| cfg.architecture == Architecture::Glimmer)
                    .map(|window| (window as usize, GLIMMER_BLOCK)),
                kv_heads: la.num_kv_heads.max(0) as usize,
                key_dim: la.head_dim.max(0) as usize,
                value_dim: la.head_dim.max(0) as usize,
                device,
            })
        })
        .collect();
    KvLayout { layers, dtype }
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
        && (mode.is_causal()
            || matches!(
                mask,
                AttnMask::Causal
                    | AttnMask::SlidingCausal { .. }
                    | AttnMask::AdditiveSliding { .. }
            ))
    {
        return Err(Error::Unsupported(format!(
            "encode_taps: Gemma 4 `use_bidirectional_attention: \"all\"` refuses causal mask mode \
             `TapMaskMode::{mode:?}` / mask `{mask:?}`; use `TapMaskMode::Bidirectional`, \
             `BidirectionalWithPadding`, or `Explicit` with a non-causal mask"
        )));
    }
    let ok = match mode {
        TapMaskMode::Causal => matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }),
        TapMaskMode::CausalWithPadding => {
            matches!(
                mask,
                AttnMask::Additive(_) | AttnMask::AdditiveSliding { .. }
            )
        }
        TapMaskMode::Bidirectional => matches!(mask, AttnMask::None),
        TapMaskMode::BidirectionalWithPadding => matches!(mask, AttnMask::Additive(_)),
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

/// The RoPE `(cos, sin)` tables one forward feeds its decoder layers.
///
/// A uniform architecture has exactly one pair, shared by every layer — which is what this held
/// implicitly before Gemma 4. Gemma 4 needs one per layer *type*: its `sliding_attention` layers
/// rotate a 256-wide head on the `default` θ=10 000 schedule and its `full_attention` layers a
/// 512-wide head on the `proportional` θ=1 000 000 one, so the two tables are not even the same
/// shape and cannot be reduced to one.
///
/// Built by [`CausalLm::rope_tables`] (per-row positions) or the single-sequence forwards.
#[derive(Clone, Debug)]
pub struct RopeTables {
    /// Every layer's table on a uniform model; the `sliding_attention` table on Gemma 4.
    primary: (Tensor, Tensor),
    /// Gemma 4's `full_attention` table; `None` ⇒ uniform, everything uses `primary`.
    full: Option<(Tensor, Tensor)>,
}

impl RopeTables {
    /// The tables for a layer of the given type.
    fn for_type(&self, kind: LayerAttentionType) -> (&Tensor, &Tensor) {
        let (cos, sin) = match (kind, &self.full) {
            (LayerAttentionType::Full, Some(t)) => t,
            _ => &self.primary,
        };
        (cos, sin)
    }

    /// The single `(cos, sin)` pair of a **uniform** model — every layer's table.
    ///
    /// Public so callers that build their own position grids (the batched decode's tests and
    /// benches) can still reach the tensors. On a Gemma 4 model this is the `sliding_attention`
    /// pair, which is why the paths that use it refuse Gemma 4 by name rather than reading it.
    pub fn uniform(&self) -> (&Tensor, &Tensor) {
        (&self.primary.0, &self.primary.1)
    }

    /// Whether this carries a second, `full_attention` table (i.e. the model is Gemma 4).
    pub fn is_per_layer_type(&self) -> bool {
        self.full.is_some()
    }

    /// Move every table onto `device` (a no-op clone when they are already there).
    fn to_device(&self, device: &Device) -> Result<Self> {
        let mv = |(cos, sin): &(Tensor, Tensor)| -> Result<(Tensor, Tensor)> {
            Ok((cos.to_device(device)?, sin.to_device(device)?))
        };
        Ok(Self {
            primary: mv(&self.primary)?,
            full: self.full.as_ref().map(mv).transpose()?,
        })
    }
}

/// Which shard a given layer index belongs to when `num_layers` are split into `num_shards`
/// **contiguous** blocks: layer `i` → `min(i·num_shards/num_layers, num_shards-1)`. Pure integer math
/// (no devices) so the split is unit-testable; [`shard_plan`] uses it to place layer weights.
fn shard_for_layer(layer: usize, num_shards: usize, num_layers: usize) -> usize {
    (layer * num_shards / num_layers.max(1)).min(num_shards.saturating_sub(1))
}

/// A key→device placement that splits a plain decoder's `num_layers` transformer blocks contiguously
/// across `devices` (see `shard_for_layer`), with the token embeddings (and any other non-layer
/// weight) on `devices[0]` and the final norm + LM head on the last device. This is the layout
/// [`CausalLm::from_dir_sharded`] feeds to [`Weights::from_dir_sharded`]. `devices` must be non-empty.
pub fn shard_plan(devices: &[Device], num_layers: usize) -> impl Fn(&str) -> Device + '_ {
    let last = devices.len() - 1;
    move |key: &str| -> Device {
        if let Some(rest) = key.strip_prefix("model.layers.") {
            if let Some(idx) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok()) {
                return devices[shard_for_layer(idx, devices.len(), num_layers)].clone();
            }
        }
        if key.starts_with("model.norm") || key.starts_with("lm_head") {
            return devices[last].clone();
        }
        // Token embeddings and anything else start on the home device.
        devices[0].clone()
    }
}

impl crate::decode::Decode for CausalLm {
    fn make_cache(&self) -> Box<dyn KvCache> {
        Box::new(self.new_cache())
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn step(&self, input_ids: &Tensor, cache: &mut dyn KvCache, offset: i32) -> Result<Tensor> {
        self.decode_logits(input_ids, cache, offset)
    }
}

impl StepModel for CausalLm {
    type Cache = StepKvCache;

    /// A step-seam cache on the growing backing.
    fn new_cache(&self) -> StepKvCache {
        self.new_step_cache()
    }

    /// The static cache sized for `capacity + overshoot` positions (or the growing backing when
    /// [`set_step_kv_cache`](CausalLm::set_step_kv_cache) selected it).
    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<StepKvCache> {
        match self.step_kv_cache {
            KvCacheKind::Static => self.new_static_cache(capacity.saturating_add(overshoot)),
            KvCacheKind::Growing => Ok(self.new_step_cache()),
        }
    }

    /// [`AttnFormulation::DecodeAttention`] when the request's cached steps attend with the
    /// length-aware decode attention (sc-24441) — a cache that stages device positions, or an
    /// un-expanded cache of a model whose device positions are active
    /// ([`CausalLm::decode_attention_formulation`]); otherwise un-expanded on a static cache where
    /// every layer can express it, else the selector's effective formulation (see
    /// [`CausalLm::effective_attn_formulation`]).
    fn attn_formulation(&self, cache: &StepKvCache) -> AttnFormulation {
        if cache.device_positions().is_some() {
            return AttnFormulation::DecodeAttention;
        }
        self.decode_attention_formulation(self.cache_formulation(cache))
    }

    /// Replayable as a CUDA graph (stories sc-24134, sc-24441) when every per-step position is
    /// device data: with device positions on (the CUDA default) a step reads its RoPE positions,
    /// KV write index and attention length from the cache's staged buffers. Still declared
    /// uncapturable, so the runner refuses before any capture: a Mixture-of-Experts layer whose
    /// experts no indexed kernel serves — Prism-packed, a mixed or biased bank, NVFP4 with the
    /// decode GEMV off, a kernel that does not compile, any bank off CUDA — dispatches them from
    /// host-read routes (`moe_expert_host_dispatch:<cause>`, sc-24440; dense, GGML, MLX-affine Q8
    /// and NVFP4 banks are dispatched on the device and capture);
    /// with device positions off the positions are Rust-side scalars (`positions_host_scalar`);
    /// and a stack the device path does not serve says why
    /// ([`CausalLm::device_positions_support`]).
    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        if self.stack.is_host_streamed() {
            return Err("host_streamed");
        }
        if self.stack.is_sequential() {
            return Err("sequential_layer_residency");
        }
        if !self.embed_tokens.is_device_resident(&self.device) {
            return Err("embedding_not_on_device");
        }
        if let Some(layers) = self.stack.resident_layers() {
            if let Some(reason) = layers.iter().find_map(|l| match &l.ffn {
                Ffn::Moe(m) => m.graph_refusal(),
                Ffn::Gemma4Moe { moe, .. } => moe.graph_refusal(),
                Ffn::Dense(_) => None,
            }) {
                return Err(reason);
            }
        }
        if !self.device_positions {
            return Err("positions_host_scalar");
        }
        self.device_positions_support()
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size as usize
    }

    fn forward_step(
        &self,
        cache: &mut StepKvCache,
        request: StepRequest<'_>,
    ) -> Result<StepOutput> {
        if request.is_empty()? {
            return Err(Error::Msg(
                "CausalLm::forward_step: empty token slice".into(),
            ));
        }
        if glimmer_continuation(
            self.cfg.architecture,
            DecodeCache::len(cache),
            request.prefill,
            request.len()?,
        ) {
            return self.forward_step_tapped(cache, request, None);
        }
        let ids = request.tokens.ids(&self.device)?;
        let (b, s) = ids.dims2()?;
        let _prefill = crate::primitives::prefill_scope(request.prefill);
        let chunk = if !self.kv_sharing
            && (request.prefill || self.cfg.architecture == Architecture::Glimmer)
        {
            self.prefill_chunk().unwrap_or(s)
        } else {
            s
        };
        // Slice before the embedding gather. For last-logit prefill the earlier
        // chunks only populate KV and never remain resident across a chunk.
        let keep = request.want_hidden || request.scope == LogitsScope::All;
        let mut pieces = Vec::new();
        for start in (0..s).step_by(chunk) {
            if start > 0 {
                crate::decode::cancel::check_canceled()?;
            }
            let len = chunk.min(s - start);
            let embeds = self.embed(&ids.narrow(1, start, len)?.contiguous()?)?;
            let h = self.step_hidden(&embeds, cache)?;
            if keep || start + len == s {
                pieces.push(h);
            }
        }
        let h = if pieces.len() == 1 {
            pieces.pop().expect("nonempty step")
        } else {
            Tensor::cat(&pieces, 1)?
        };
        let s = h.dim(1)?;
        let logits = match request.scope {
            LogitsScope::Last => {
                let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
                self.project_logits(&last_h)?
                    .reshape((b, self.cfg.vocab_size as usize))?
            }
            LogitsScope::All => self.project_logits(&h)?,
        };
        let hidden = if request.want_hidden {
            let norm = self.require_norm()?;
            Some(self.final_norm(&h, norm)?)
        } else {
            None
        };
        Ok(StepOutput { logits, hidden })
    }

    /// The decoder's own refusal ([`CausalLm::tree_unsupported`]), then the cache's (a paged
    /// backing cannot keep a branch).
    fn tree_unsupported(&self, cache: &StepKvCache) -> Option<&'static str> {
        CausalLm::tree_unsupported(self).or_else(|| DecodeCache::tree_unsupported(cache))
    }

    /// The tree rows appended at the cache's position on the host path, each at the RoPE
    /// position of its depth (the cache's length plus its RoPE delta) and attending through the
    /// ancestor-only additive mask — un-expanded where the layer can express it, as the static
    /// cache's linear verify does.
    fn forward_tree(&self, cache: &mut StepKvCache, tree: &TreeVerify<'_>) -> Result<TreeOutput> {
        self.require_causal_capable("forward_tree")?;
        if let Some(why) = StepModel::tree_unsupported(self, cache) {
            return Err(Error::Unsupported(why.into()));
        }
        let base = DecodeCache::len(cache);
        let ids = tree.ids(&self.device)?;
        let embeds = self.embed(&ids)?;
        let rows = tree.tree.rows();
        let positions = tree.positions(base + cache.rope_delta());
        let tables = self.rope_tables(&positions, 1, rows as i32)?;
        let mask = tree.mask(base as usize, self.dtype, &self.device)?;
        let mask_bytes = mask.elem_count() * mask.dtype().size_in_bytes();
        let formulation = self.cache_formulation(cache);
        let h = self.run_decoder_stack_collecting(
            &embeds,
            cache,
            &tables,
            AttnMask::Additive(&mask),
            None,
            formulation,
            true,
            false,
        )?;
        let logits = self.project_logits(&h)?;
        let hidden = if tree.want_hidden {
            let norm = self.require_norm()?;
            Some(self.final_norm(&h, norm)?)
        } else {
            None
        };
        Ok(TreeOutput {
            step: StepOutput { logits, hidden },
            mask_bytes,
        })
    }

    fn shared_kv(&self, cache: &StepKvCache) -> Result<Option<Gemma4SharedKv>> {
        self.gemma4_shared_kv_from_step_cache(cache)
    }
}

impl CausalLm {
    /// Why this decoder cannot verify a candidate tree, or `None` when it can (feature SW-F328).
    /// A sliding-window layer bounds its keys by packed row offset, not by a row's depth on its
    /// branch, and a KV-sharing tail reads another layer's whole forward — neither keeps
    /// ancestor-only visibility exact (MLX refuses the same Gemma 4 layers).
    pub fn tree_unsupported(&self) -> Option<&'static str> {
        if self.kv_sharing {
            return Some("KV-sharing layers cannot verify a tree exactly");
        }
        let has_sliding = match &self.stack {
            Stack::Resident(layers) | Stack::HostStreamed { layers, .. } => layers
                .iter()
                .any(|l| matches!(&l.attn, Attention::Gqa(a) if a.sliding_window.is_some())),
            Stack::Sequential(_) => (0..self.loaded_layers())
                .any(|i| self.cfg.layer_attention(i).sliding_window.is_some()),
        };
        has_sliding.then_some("sliding-window attention layers cannot verify a tree exactly")
    }
}

impl crate::models::VlmDecode for CausalLm {
    fn embed_input_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        CausalLm::embed_input_ids(self, input_ids)
    }

    fn splice_vision_features(
        &self,
        embeds: &Tensor,
        input_ids: &[i32],
        vision_features: &Tensor,
        placeholder_tokens: &[i32],
    ) -> Result<Tensor> {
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
    ) -> Result<MropePositions> {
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
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<Tensor> {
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

/// One transformer block. Pre-norm by default (Llama / Qwen / Phi); Gemma-2 adds the post-attention
/// and post-feedforward norms ([`LlamaLayer::pre_ff_ln`] / [`LlamaLayer::post_ff_ln`] are `Some`) for
/// its 4-norm "sandwich" residual.
struct LlamaLayer {
    /// Pre-attention norm.
    input_ln: Tensor,
    /// Llama: the MLP pre-norm. Gemma-2: the post-attention norm.
    post_ln: Tensor,
    /// Gemma-2 only: the MLP pre-norm (the post-attention residual is normed by `input`/`post_ln`).
    pre_ff_ln: Option<Tensor>,
    /// Gemma-2 only: the post-feedforward norm applied to the MLP output before the residual add.
    post_ff_ln: Option<Tensor>,
    attn: Attention,
    ffn: Ffn,
    eps: f64,
    post_eps: f64,
    /// Gemma 4's `layer_scalar` (`[1]`): multiplies the block's whole output, residual stream
    /// included, after both residual adds. `None` for every other architecture.
    layer_scalar: Option<Tensor>,
}

/// The keys/values a Gemma 4 forward publishes for its `num_kv_shared_layers` tail.
///
/// The tail layers project no K/V of their own; each attends the K/V of the last earlier layer of
/// its **own type** (`Gemma4Config::kv_donor`), which is why this is keyed by layer type rather
/// than by layer index. Empty — and never touched — for every model without a sharing tail.
///
/// Deliberately *not* the [`KvCache`]: the reference reads its stored `shared_kv_states` even when
/// a cache exists, because a sliding donor's cache may no longer hold the full-length keys.
#[derive(Default)]
struct SharedKv {
    sliding: Option<(Tensor, Tensor)>,
    full: Option<(Tensor, Tensor)>,
}

impl SharedKv {
    fn get(&self, kind: LayerAttentionType) -> Option<&(Tensor, Tensor)> {
        match kind {
            LayerAttentionType::Sliding => self.sliding.as_ref(),
            LayerAttentionType::Full => self.full.as_ref(),
        }
    }

    fn put(&mut self, kind: LayerAttentionType, kv: (Tensor, Tensor)) {
        match kind {
            LayerAttentionType::Sliding => self.sliding = Some(kv),
            LayerAttentionType::Full => self.full = Some(kv),
        }
    }
}

/// A layer that reuses another layer's published keys/values (Gemma 4 `num_kv_shared_layers`).
#[derive(Clone, Copy)]
struct KvShare {
    /// The donor's layer type — the [`SharedKv`] slot to read.
    donor_kind: LayerAttentionType,
}

/// The mutable per-forward state a decoder layer threads through: the KV cache, which layer it is,
/// and the keys/values Gemma 4's sharing tail reads. Bundled rather than passed as three more
/// parameters — they always travel together, and the layer/attention forwards were at the argument
/// limit already.
struct LayerState<'a> {
    /// Sealed Glimmer text arithmetic, carried across resident and staged layers.
    glimmer_mode: GlimmerMode,
    cache: Option<&'a mut dyn KvCache>,
    layer_idx: usize,
    shared_kv: &'a mut SharedKv,
    /// How a grouped-query layer attends (see [`CausalLm::effective_attn_formulation`]).
    formulation: AttnFormulation,
    /// Attend an [`AttnMask::Additive`] mask un-expanded through [`sdpa_gqa`] too (the opt-in
    /// [`CausalLm::decode_logits_masked_gqa`]); `false` keeps every other masked caller on the
    /// `repeat_kv` + [`sdpa`] arithmetic it has always run.
    additive_gqa: bool,
    /// How a short causal step attends (sc-24441; see [`StepAttention`]).
    step: StepAttention<'a>,
    /// How sliding-window layers narrow the incoming mask.
    narrowing: MaskNarrowing,
}

/// How a layer attends on one forward (sc-24441).
#[derive(Clone, Copy)]
enum StepAttention<'a> {
    /// The formulation's `sdpa_gqa` / `repeat_kv` + `sdpa` over the cache's K/V — every prefill,
    /// every masked batch, and every step where the device-positions path is off.
    Reference,
    /// The device-positions step: K/V written through [`KvCache::update_indexed`] at the start the
    /// cache staged on the device, attention by the length-aware
    /// [`candle_quant_kernels::decode_attention()`] over the layer's whole static buffers. Set by
    /// [`CausalLm::step_hidden`] on a cache that stages positions; the mask is causal.
    Indexed,
    /// The same length-aware attention over the K/V an ordinary cache returns (a growing cache,
    /// the reference loop), from the step start `start` (`[1]` `u32`): short causal steps of a
    /// model whose static caches stage device positions attend with one arithmetic on every
    /// cache, so the reference loop and the static path stay token-identical by construction.
    Decode(&'a Tensor),
    /// A Glimmer continuation of one or more tokens from cache position `base` whose
    /// rows cannot affect each other's bits (see [`glimmer_products`]): fixed-order
    /// weight products, and the length-aware decode attention over each query's own
    /// keys. `starts` holds the first position of each attention launch.
    /// `pads` holds the left padding of each sequence of a wave.
    GlimmerFixed {
        base: usize,
        starts: &'a Tensor,
        pads: Option<&'a Tensor>,
    },
}

impl StepAttention<'_> {
    /// The weight products of this step's layers.
    fn products(self) -> Products {
        match self {
            Self::GlimmerFixed { .. } => Products::FixedOrder,
            _ => Products::Ordinary,
        }
    }
}

impl LlamaLayer {
    fn norm(&self, x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
        if matches!(&self.attn, Attention::Gqa(a) if a.glimmer_gate.is_some()) {
            glimmer_norm(x, weight, eps)
        } else {
            rms_norm(x, weight, eps)
        }
    }

    fn quantize_onto(&mut self, quant: QuantSpec, device: &Device) -> Result<()> {
        let q_proj = |p: &Projection| -> Result<Projection> { p.quantize_onto(quant, device) };
        self.input_ln = self.input_ln.to_device(device)?;
        self.post_ln = self.post_ln.to_device(device)?;
        if let Some(t) = &mut self.pre_ff_ln {
            *t = t.to_device(device)?;
        }
        if let Some(t) = &mut self.post_ff_ln {
            *t = t.to_device(device)?;
        }
        if let Some(t) = &mut self.layer_scalar {
            *t = t.to_device(device)?;
        }
        match &mut self.attn {
            Attention::Gqa(a) => {
                a.qkv = match &a.qkv {
                    QkvWeights::Separate(q, kv) => {
                        let new_q = q_proj(q)?;
                        let new_kv = match kv {
                            Some(kv) => {
                                let k = q_proj(kv.key())?;
                                Some(match kv.value() {
                                    Some(v) => KvProjection::separate(k, q_proj(v)?),
                                    None => KvProjection::shared(k),
                                })
                            }
                            None => None,
                        };
                        QkvWeights::Separate(new_q, new_kv)
                    }
                    QkvWeights::Fused(qkv) => QkvWeights::Fused(q_proj(qkv)?),
                };
                a.o = q_proj(&a.o)?;
                a.glimmer_gate = a.glimmer_gate.as_ref().map(q_proj).transpose()?;
                if let Some(t) = &mut a.q_norm {
                    *t = t.to_device(device)?;
                }
                if let Some(t) = &mut a.k_norm {
                    *t = t.to_device(device)?;
                }
            }
            Attention::Mla(_) => {
                return Err(Error::Unsupported(
                    "quantize_onto is not supported for MLA layers".into(),
                ));
            }
        }
        match &mut self.ffn {
            Ffn::Dense(m) => {
                m.gate_up = match &m.gate_up {
                    GateUp::Separate(g, u) => GateUp::Separate(q_proj(g)?, q_proj(u)?),
                    GateUp::Fused(gu) => GateUp::Fused(q_proj(gu)?),
                };
                m.down = q_proj(&m.down)?;
            }
            Ffn::Moe(_) | Ffn::Gemma4Moe { .. } => {
                return Err(Error::Unsupported(
                    "quantize_onto is not supported for MoE layers".into(),
                ));
            }
        }
        Ok(())
    }

    /// Copy all tensors and quantized projections of this layer to `device` — used by
    /// [`Stack::HostStreamed`] to stage a bounded window of CPU-resident layers onto the execution
    /// device without repacking or dequantizing `QTensor` blocks.
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            input_ln: self.input_ln.to_device(device)?,
            post_ln: self.post_ln.to_device(device)?,
            pre_ff_ln: self
                .pre_ff_ln
                .as_ref()
                .map(|t| t.to_device(device))
                .transpose()?,
            post_ff_ln: self
                .post_ff_ln
                .as_ref()
                .map(|t| t.to_device(device))
                .transpose()?,
            attn: self.attn.copy_to_device(device)?,
            ffn: self.ffn.copy_to_device(device)?,
            post_eps: self.post_eps,
            eps: self.eps,
            layer_scalar: self
                .layer_scalar
                .as_ref()
                .map(|t| t.to_device(device))
                .transpose()?,
        })
    }

    /// Add this layer's projections and weight tensors to a load census.
    fn record(&self, census: &mut WeightCensus) {
        for t in [&self.input_ln, &self.post_ln]
            .into_iter()
            .chain(self.pre_ff_ln.as_ref())
            .chain(self.post_ff_ln.as_ref())
            .chain(self.layer_scalar.as_ref())
        {
            census.record_tensor(t);
        }
        match &self.attn {
            Attention::Gqa(a) => {
                match &a.qkv {
                    QkvWeights::Separate(q, kv) => {
                        census.projections.record(q);
                        if let Some(kv) = kv {
                            kv.record(&mut census.projections);
                        }
                    }
                    QkvWeights::Fused(qkv) => census.projections.record(qkv),
                }
                // Attention and MLP share the same per-layer factor allocation.
                a.glimmer_lora.record(census);
                census.projections.record(&a.o);
                if let Some(gate) = &a.glimmer_gate {
                    census.projections.record(gate);
                }
                for t in a.q_norm.iter().chain(a.k_norm.iter()) {
                    census.record_tensor(t);
                }
            }
            Attention::Mla(a) => {
                for p in [&a.q_proj, &a.q_a_proj, &a.q_b_proj].into_iter().flatten() {
                    census.projections.record(p);
                }
                for p in [&a.kv_a_proj, &a.kv_b_proj, &a.o_proj] {
                    census.projections.record(p);
                }
                for t in a.q_a_layernorm.iter().chain([&a.kv_a_layernorm]) {
                    census.record_tensor(t);
                }
            }
        }
        match &self.ffn {
            Ffn::Dense(m) => m.record(census),
            Ffn::Moe(m) => m.record(census),
            Ffn::Gemma4Moe {
                dense,
                post_ff_ln_1,
                moe,
            } => {
                dense.record(census);
                census.record_tensor(post_ff_ln_1);
                moe.record(census);
            }
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: AttnMask<'_>,
        state: &mut LayerState<'_>,
    ) -> Result<Tensor> {
        let attn = self.attn.forward(
            &self.norm(x, &self.input_ln, self.eps)?,
            cos,
            sin,
            mask,
            state,
        )?;
        self.combine_ffn_with(x, &attn, state.step.products())
    }

    /// Per-sequence attention variant of [`LlamaLayer::forward`] (stories 7347 + 7453): the norms and
    /// MLP are batched as usual, but attention runs over each sequence's own paged cache — gathered for
    /// the whole batch in one `index_select` per the `gather` plan.
    fn forward_per_seq(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        caches: &[&mut PagedKvCache],
        gather: &ThroughputGather,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let attn = self.attn.forward_per_seq(
            &self.norm(x, &self.input_ln, self.eps)?,
            cos,
            sin,
            caches,
            gather,
            layer_idx,
        )?;
        self.combine_ffn(x, &attn)
    }

    fn forward_cfg_device_step(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        pos_cache: &mut StepKvCache,
        neg_cache: &mut StepKvCache,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let Attention::Gqa(attn) = &self.attn else {
            return Err(Error::Unsupported(
                "decode_logits_cfg_device_step requires GQA attention layers".into(),
            ));
        };
        let normed = self.norm(x, &self.input_ln, self.eps)?;
        let (q, k, v) = attn.project(&normed, cos, sin)?;
        let spec = candle_layers::attention::DecodeAttnSpec {
            scale: attn.scale,
            softcap: attn.softcap,
            window: attn.sliding_window.map(|w| w.max(1) as usize),
        };
        let q_pos = q.narrow(0, 0, 1)?.contiguous()?;
        let k_pos = k.narrow(0, 0, 1)?;
        let v_pos = v.narrow(0, 0, 1)?;
        let pos_kv = pos_cache
            .update_indexed(layer_idx, &k_pos, &v_pos)?
            .ok_or_else(|| {
                Error::Msg(
                    "CFG device-positions step on a positive cache without device positions".into(),
                )
            })?;
        let attn_pos = candle_layers::attention::AttentionOp::attend_decode_cuda(
            &q_pos,
            &pos_kv.keys,
            &pos_kv.values,
            &pos_kv.start,
            spec,
        )?;
        let q_neg = q.narrow(0, 1, 1)?.contiguous()?;
        let k_neg = k.narrow(0, 1, 1)?;
        let v_neg = v.narrow(0, 1, 1)?;
        let neg_kv = neg_cache
            .update_indexed(layer_idx, &k_neg, &v_neg)?
            .ok_or_else(|| {
                Error::Msg(
                    "CFG device-positions step on a negative cache without device positions".into(),
                )
            })?;
        let attn_neg = candle_layers::attention::AttentionOp::attend_decode_cuda(
            &q_neg,
            &neg_kv.keys,
            &neg_kv.values,
            &neg_kv.start,
            spec,
        )?;
        let attended = Tensor::cat(&[&attn_pos, &attn_neg], 0)?;
        let out = attn.output(&normed, &attended)?;
        self.combine_ffn(x, &out)
    }

    /// The residual + MLP half shared by both forwards: the Llama pre-norm, the Gemma-2 4-norm
    /// sandwich when `pre_ff_ln`/`post_ff_ln` are set, or Gemma 4's parallel dense + routed-MoE
    /// branch (`Ffn::Gemma4Moe`). `x` is the block input, `attn` the attention out.
    fn combine_ffn(&self, x: &Tensor, attn: &Tensor) -> Result<Tensor> {
        self.combine_ffn_with(x, attn, Products::Ordinary)
    }

    /// [`Self::combine_ffn`] with a dense MLP's weights multiplied by `products`.
    fn combine_ffn_with(&self, x: &Tensor, attn: &Tensor, products: Products) -> Result<Tensor> {
        let h = match (&self.pre_ff_ln, &self.post_ff_ln, &self.ffn) {
            (
                Some(pre_ff),
                Some(post_ff),
                Ffn::Gemma4Moe {
                    dense,
                    post_ff_ln_1,
                    moe,
                },
            ) => {
                let attn = rms_norm(attn, &self.post_ln, self.post_eps)?;
                let r = x.broadcast_add(&attn)?;
                let h1 = rms_norm(
                    &dense.forward(&rms_norm(&r, pre_ff, self.eps)?, products)?,
                    post_ff_ln_1,
                    self.eps,
                )?;
                let h2 = moe.forward(&r)?;
                let ffn = rms_norm(&(h1 + h2)?, post_ff, self.eps)?;
                r.broadcast_add(&ffn)?
            }
            // Gemma-2 / Gemma-3 / GLM-4 / dense Gemma 4 sandwich: post-norm attention & MLP.
            (Some(pre_ff), Some(post_ff), _) => {
                let attn = self.norm(attn, &self.post_ln, self.post_eps)?;
                let h = x.broadcast_add(&attn)?;
                let ffn = self
                    .ffn
                    .forward(&self.norm(&h, pre_ff, self.eps)?, products)?;
                let ffn = self.norm(&ffn, post_ff, self.post_eps)?;
                h.broadcast_add(&ffn)?
            }
            // Llama pre-norm: `post_ln` is the MLP pre-norm. The residual add and the norm are one
            // fused launch on the fused path (sc-24137), bit-identical to the two ops.
            _ => {
                let (h, normed) = rms_norm_residual(x, attn, &self.post_ln, self.eps)?;
                let ffn = self.ffn.forward(&normed, products)?;
                h.broadcast_add(&ffn)?
            }
        };
        self.apply_layer_scalar(h)
    }

    fn apply_layer_scalar(&self, h: Tensor) -> Result<Tensor> {
        // Gemma 4: `hidden_states *= self.layer_scalar`, after **both** residual adds — it scales
        // the block's whole contribution, residual stream included, not just the MLP branch.
        match &self.layer_scalar {
            Some(s) => Ok(h.broadcast_mul(&s.to_dtype(h.dtype())?)?),
            None => Ok(h),
        }
    }

    #[cfg(test)]
    fn forward_gemma4_traced(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: AttnMask<'_>,
        state: &mut LayerState<'_>,
    ) -> Result<LlamaGemma4LayerTrace> {
        let (
            Some(pre_ff),
            Some(post_ff),
            Ffn::Gemma4Moe {
                dense,
                post_ff_ln_1,
                moe,
            },
        ) = (&self.pre_ff_ln, &self.post_ff_ln, &self.ffn)
        else {
            return Err(Error::Msg(
                "forward_gemma4_traced called on non-Gemma4Moe layer".into(),
            ));
        };
        let attn = self.attn.forward(
            &rms_norm(x, &self.input_ln, self.eps)?,
            cos,
            sin,
            mask,
            state,
        )?;
        let attn = rms_norm(&attn, &self.post_ln, self.eps)?;
        let r = x.broadcast_add(&attn)?;
        let h1 = rms_norm(
            &dense.forward(&rms_norm(&r, pre_ff, self.eps)?, Products::Ordinary)?,
            post_ff_ln_1,
            self.eps,
        )?;
        let moe_trace = moe.forward_with_trace(&r)?;
        let ffn = rms_norm(
            &(h1.clone() + &moe_trace.moe_branch_out)?,
            post_ff,
            self.eps,
        )?;
        let output = self.apply_layer_scalar(r.broadcast_add(&ffn)?)?;
        Ok(LlamaGemma4LayerTrace {
            input: x.clone(),
            residual_before_ffn: r,
            mlp_branch_out: h1,
            moe: moe_trace,
            output,
        })
    }
}

#[cfg(test)]
struct LlamaGemma4LayerTrace {
    input: Tensor,
    residual_before_ffn: Tensor,
    mlp_branch_out: Tensor,
    moe: Gemma4MoeTrace,
    output: Tensor,
}

/// A layer's feed-forward network: a dense SwiGLU MLP, a sparse Mixture-of-Experts bank
/// ([`SparseMoe`] — Qwen2-MoE, DeepSeek-V2), or Gemma 4's parallel dense + routed-MoE block.
enum Ffn {
    Dense(LlamaMlp),
    Moe(SparseMoe),
    Gemma4Moe {
        dense: Box<LlamaMlp>,
        post_ff_ln_1: Tensor,
        moe: Box<Gemma4Moe>,
    },
}

impl Ffn {
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        match self {
            Ffn::Dense(m) => Ok(Ffn::Dense(m.copy_to_device(device)?)),
            Ffn::Moe(_) | Ffn::Gemma4Moe { .. } => Err(Error::Unsupported(
                "host-streamed copy_to_device is not supported for MoE layers".into(),
            )),
        }
    }

    fn forward(&self, x: &Tensor, products: Products) -> Result<Tensor> {
        match self {
            Ffn::Dense(m) => m.forward(x, products),
            Ffn::Moe(m) => m.forward(x),
            Ffn::Gemma4Moe { .. } => Err(Error::Msg(
                "Gemma4Moe layer forward must run through combine_ffn".into(),
            )),
        }
    }
}

/// A layer's self-attention: grouped-query attention (Llama family) or Multi-head Latent Attention
/// (DeepSeek-V2). Both consume the same RoPE tables and additive mask and write into the same
/// [`KvCache`] seam, so the surrounding block is identical.
enum Attention {
    Gqa(LlamaAttention),
    Mla(MlaAttention),
}

impl Attention {
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        match self {
            Attention::Gqa(a) => Ok(Attention::Gqa(a.copy_to_device(device)?)),
            Attention::Mla(a) => Ok(Attention::Mla(a.copy_to_device(device)?)),
        }
    }
    /// Whether this layer can attend through [`sdpa_gqa_causal`] (see
    /// [`CausalLm::effective_attn_formulation`]).
    fn gqa_expressible(&self) -> bool {
        match self {
            Attention::Gqa(a) => a.softcap.is_none() && a.sliding_window.is_none(),
            Attention::Mla(_) => false,
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: AttnMask<'_>,
        state: &mut LayerState<'_>,
    ) -> Result<Tensor> {
        match self {
            Attention::Gqa(a) => a.forward(x, cos, sin, mask, state),
            Attention::Mla(a) => a.forward(x, cos, sin, mask, state),
        }
    }

    /// Per-sequence (paged) attention for the continuous-batching Throughput path (story 7347).
    /// Implemented for grouped-query attention; MLA (DeepSeek-V2) has no per-sequence variant yet, so
    /// the Throughput mode is unavailable for it — the bit-exact `Exact` mode covers MLA (it runs each
    /// sequence through the ordinary `forward`).
    fn forward_per_seq(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        caches: &[&mut PagedKvCache],
        gather: &ThroughputGather,
        layer_idx: usize,
    ) -> Result<Tensor> {
        match self {
            // A windowed layer's per-sequence attention would need the window band folded into the
            // ragged varlen/eager path, and the pool cannot hold its head shape anyway — refused up
            // front in `decode_logits_per_seq`; this arm is the belt to that braces.
            Attention::Gqa(a) if a.sliding_window.is_some() => Err(crate::error::Error::Msg(
                "continuous-batching Throughput mode is not supported for sliding-window layers \
                 (Gemma 4); use the Exact mode"
                    .into(),
            )),
            Attention::Gqa(a) => a.forward_per_seq(x, cos, sin, caches, gather, layer_idx),
            Attention::Mla(_) => Err(crate::error::Error::Msg(
                "continuous-batching Throughput mode is not supported for MLA (DeepSeek-V2); use the \
                 Exact mode"
                    .into(),
            )),
        }
    }
}

/// Grouped-query attention with RoPE and optional per-head q/k RMSNorm (Qwen3, Gemma 4).
///
/// `num_kv_heads` / `head_dim` / `groups` / `sliding_window` are this **layer's** — equal across the
/// stack for every uniform architecture, and different per layer type on Gemma 4.
enum QkvWeights {
    Separate(Projection, Option<KvProjection>),
    Fused(Projection),
}

impl QkvWeights {
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        match self {
            Self::Separate(q, kv) => Ok(Self::Separate(
                q.copy_to_device(device)?,
                kv.as_ref()
                    .map(|kv| kv.copy_to_device(device))
                    .transpose()?,
            )),
            Self::Fused(qkv) => Ok(Self::Fused(qkv.copy_to_device(device)?)),
        }
    }
}

/// The publisher scales the already-rounded Q RMSNorm result. An affine
/// directly on BF16 would first round the CUDA scalar from 3.87 to 3.875.
fn glimmer_scale_query(normalized: &Tensor) -> Result<Tensor> {
    Ok(normalized
        .to_dtype(DType::F32)?
        .affine(glimmer::QK_SCALE_FACTOR, 0.)?
        .to_dtype(normalized.dtype())?)
}

/// The copies that a decode step made of K and V before SW-7689: a wrapped ring in the order of its
/// positions, and then the columns from `skipped` on. Only a probe makes them.
#[cfg(all(test, feature = "model-inference-proof"))]
fn ordered_copy(kv: &StoredKv, skipped: usize) -> Result<StoredKv> {
    let HeldColumns { at, len } = kv.held;
    let part = |buffer: &Tensor| -> Result<Tensor> {
        let to_end = len.min(buffer.dim(2)? - at);
        let mut held = buffer.narrow(2, at, to_end)?;
        if to_end < len {
            held = Tensor::cat(&[&held, &buffer.narrow(2, 0, len - to_end)?], 2)?;
        }
        Ok(held.narrow(2, skipped, len - skipped)?.contiguous()?)
    };
    StoredKv::whole(&part(&kv.keys)?, &part(&kv.values)?)
}

/// Normalize Q and K, scale Q and rotate both, one operation at a time. Training differentiates
/// these, and `glimmer_rms::arrange` repeats their bits on CUDA.
fn glimmer_separate_qk(
    q: &Tensor,
    k: &Tensor,
    unit: &Tensor,
    tables: Option<(&Tensor, &Tensor)>,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let q = glimmer_scale_query(&glimmer_unscaled(q, unit, eps)?)?;
    #[cfg(all(test, feature = "model-inference-proof"))]
    crate::glimmer_parity::components::observe(&[("q_scaled", &q)]);
    let k = glimmer_unscaled(k, unit, eps)?;
    Ok(match tables {
        Some((cos, sin)) => (
            apply_glimmer_rope(&q, cos, sin)?,
            apply_glimmer_rope(&k, cos, sin)?,
        ),
        None => (q, k),
    })
}

struct LlamaAttention {
    glimmer_lora: glimmer_lora::Layer,
    qkv: QkvWeights,
    glimmer_gate: Option<Projection>,
    glimmer_qk_unit: Option<Tensor>,
    o: Projection,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    /// Gemma 4's **scale-free** per-head value RMSNorm (`with_scale=False`), applied to the raw
    /// value projection output — shared with the key's or not. `false` for every other architecture.
    v_norm: bool,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    groups: usize,
    eps: f64,
    /// Gemma-2 attention-score soft-cap; `None` ⇒ no cap.
    softcap: Option<f32>,
    /// Whether RoPE uses the interleaved (GPT-J) pairing (GLM-4 / ChatGLM3).
    rope_interleaved: bool,
    /// `Some(w)` ⇒ this layer attends only the `w` most recent keys (Gemma 3 / Gemma 4
    /// `sliding_attention`, or symmetric `|q - j| < w` when `bidirectional_sliding`); `None` ⇒ the
    /// full prefix.
    sliding_window: Option<i32>,
    /// Gemma 4 `use_bidirectional_attention: "all"` — sliding windows are symmetric
    /// (`|q - j| < window`) rather than causal.
    bidirectional_sliding: bool,
    /// `Some` ⇒ this layer reads its keys/values from [`SharedKv`] instead of projecting them
    /// (Gemma 4's `num_kv_shared_layers` tail).
    kv_share: Option<KvShare>,
    /// Whether this layer must **publish** its keys/values for the sharing tail
    /// (`store_full_length_kv`: the last layer of each type before the tail).
    stores_shared_kv: bool,
    /// This layer's type — the [`SharedKv`] slot it publishes into.
    layer_kind: LayerAttentionType,
    /// When `true`, upcast compact weights/dequantized blocks transiently to `x.dtype()` per matmul.
    upcast: bool,
}

impl LlamaAttention {
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            glimmer_lora: self.glimmer_lora.clone(),
            qkv: self.qkv.copy_to_device(device)?,
            glimmer_qk_unit: self
                .glimmer_qk_unit
                .as_ref()
                .map(|u| u.to_device(device))
                .transpose()?,
            glimmer_gate: self
                .glimmer_gate
                .as_ref()
                .map(|p| p.copy_to_device(device))
                .transpose()?,
            o: self.o.copy_to_device(device)?,
            q_norm: self
                .q_norm
                .as_ref()
                .map(|t| t.to_device(device))
                .transpose()?,
            k_norm: self
                .k_norm
                .as_ref()
                .map(|t| t.to_device(device))
                .transpose()?,
            v_norm: self.v_norm,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            groups: self.groups,
            eps: self.eps,
            softcap: self.softcap,
            rope_interleaved: self.rope_interleaved,
            sliding_window: self.sliding_window,
            bidirectional_sliding: self.bidirectional_sliding,
            kv_share: self.kv_share,
            stores_shared_kv: self.stores_shared_kv,
            layer_kind: self.layer_kind,
            upcast: self.upcast,
        })
    }

    fn proj_forward(&self, p: &Projection, x: &Tensor) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Projections);
        if self.upcast {
            p.forward_upcast(x)
        } else {
            p.forward(x)
        }
    }

    fn kv_forward(&self, kv: &KvProjection, x: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Projections);
        if self.upcast {
            kv.forward_upcast(x)
        } else {
            kv.forward(x)
        }
    }

    fn proj_forward_with(&self, p: &Projection, x: &Tensor, products: Products) -> Result<Tensor> {
        match products {
            Products::Ordinary => self.proj_forward(p, x),
            Products::FixedOrder => fixed_order_projection(p, x),
        }
    }

    fn kv_forward_with(
        &self,
        kv: &KvProjection,
        x: &Tensor,
        products: Products,
    ) -> Result<(Tensor, Tensor)> {
        match products {
            Products::Ordinary => self.kv_forward(kv, x),
            Products::FixedOrder => {
                #[cfg(all(test, feature = "model-inference-proof"))]
                let _phase =
                    crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Projections);
                kv.forward_fixed_order(x)
            }
        }
    }

    /// Project `x` `[b, s, hidden]` into attention-layout `(q, k, v)` — `q` `[b, heads, s, head_dim]`,
    /// `k`/`v` `[b, kv_heads, s, head_dim]` — applying the qkv projections, optional Qwen3 / Gemma-3 /
    /// Gemma-4 per-head q/k RMSNorm, RoPE, and the transpose into head-major layout. The shared front
    /// half of both the masked (batched) and per-sequence attention paths; nothing here touches the
    /// cache or attends.
    fn project(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        self.project_with(x, cos, sin, Products::Ordinary)
    }

    fn project_with(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        products: Products,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        self.arrange_qkv(self.raw_qkv(x, products)?, cos, sin)
    }

    /// The q/k/v matrix products of [`Self::project`], adapter residuals included.
    fn raw_qkv(&self, x: &Tensor, products: Products) -> Result<[Tensor; 3]> {
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);

        let (q, raw_k, raw_v) = match &self.qkv {
            QkvWeights::Separate(q, kv) => {
                let kv = kv.as_ref().ok_or_else(|| {
                    Error::Msg("attention layer has no key/value projection to run".into())
                })?;
                let (k, v) = self.kv_forward_with(kv, x, products)?;
                (self.proj_forward_with(q, x, products)?, k, v)
            }
            QkvWeights::Fused(qkv) => {
                let values = self.proj_forward_with(qkv, x, products)?;
                let (q, k) = (nh * hd, nkv * hd);
                (
                    values.narrow(2, 0, q)?,
                    values.narrow(2, q, k)?,
                    values.narrow(2, q + k, k)?,
                )
            }
        };
        let q = self
            .glimmer_lora
            .add(GlimmerProjection::SelfAttnQProj, x, q, products)?;
        let raw_k = self
            .glimmer_lora
            .add(GlimmerProjection::SelfAttnKProj, x, raw_k, products)?;
        let raw_v = self
            .glimmer_lora
            .add(GlimmerProjection::SelfAttnVProj, x, raw_v, products)?;
        Ok([q, raw_k, raw_v])
    }

    /// The row-local half of [`Self::project`]: head split, norms, RoPE and layout.
    fn arrange_qkv(
        &self,
        [q, raw_k, raw_v]: [Tensor; 3],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, s, _) = q.dims3()?;
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let mut q = q.reshape((b, s, nh, hd))?;
        let mut k = raw_k.reshape((b, s, nkv, hd))?;
        let v = raw_v.reshape((b, s, nkv, hd))?;

        let v = if self.v_norm {
            rms_norm_unscaled(&v, self.eps)?
        } else {
            v
        };

        if let Some(unit) = &self.glimmer_qk_unit {
            let tables = self.sliding_window.is_some().then_some((cos, sin));
            (q, k) = if glimmer_rms::one_launch(&[&q, &k, unit, cos, sin]) {
                glimmer_rms::arrange(&q, &k, unit, tables, self.eps)?
            } else {
                #[cfg(all(test, feature = "model-inference-proof"))]
                crate::glimmer_phases::note_separate_qk();
                glimmer_separate_qk(&q, &k, unit, tables, self.eps)?
            };
        } else {
            q = self.norm_rope(&q, self.q_norm.as_ref(), cos, sin)?;
            k = self.norm_rope(&k, self.k_norm.as_ref(), cos, sin)?;
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::observe(&[("q_rope", &q), ("k_rope", &k), ("v", &v)]);
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        Ok((q, k, v))
    }

    /// Project and rotate **only** the queries — the half a KV-sharing layer still computes for
    /// itself. Returns `[b, heads, s, head_dim]`.
    fn project_queries(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let QkvWeights::Separate(q, _) = &self.qkv else {
            return Err(Error::Config(
                "a shared-KV tail layer cannot use a fused QKV projection".into(),
            ));
        };
        let q = self
            .proj_forward(q, x)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        Ok(self
            .norm_rope(&q, self.q_norm.as_ref(), cos, sin)?
            .transpose(1, 2)?
            .contiguous()?)
    }

    /// The optional per-head RMSNorm (`norm`) followed by RoPE, over `[b, s, heads, head_dim]`.
    fn norm_rope(
        &self,
        x: &Tensor,
        norm: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        match norm {
            Some(w) => rms_norm_rope(x, w, self.eps, cos, sin, self.rope_interleaved),
            None => apply_rope(x, cos, sin, self.rope_interleaved),
        }
    }

    /// The mask this layer actually attends under: the forward's mask, narrowed by the layer's
    /// sliding window when it has one. `buf` owns any newly constructed symmetric sliding mask.
    fn layer_mask<'m>(
        &self,
        mask: AttnMask<'m>,
        narrowing: MaskNarrowing,
        q: &Tensor,
        k_len: usize,
        buf: &'m mut Option<Tensor>,
    ) -> Result<AttnMask<'m>> {
        let Some(window) = self.sliding_window else {
            return Ok(mask);
        };
        let q_len = q.dim(2)?;
        let symmetric = self.bidirectional_sliding || narrowing == MaskNarrowing::Bidirectional;
        Ok(match mask {
            AttnMask::None => {
                if symmetric {
                    let m =
                        sliding_bidirectional_mask(q_len, k_len, window, q.dtype(), q.device())?;
                    *buf = Some(m);
                    match buf.as_ref() {
                        Some(m) => AttnMask::Additive(m),
                        None => AttnMask::None,
                    }
                } else {
                    AttnMask::None
                }
            }
            AttnMask::Additive(additive) => {
                // The provider masks absolute padded positions. A local KV
                // ring exposes only its chronological suffix.
                if self.glimmer_gate.is_some() && additive.dim(3)? > k_len {
                    *buf = Some(additive.narrow(3, additive.dim(3)? - k_len, k_len)?);
                    return Ok(AttnMask::AdditiveSliding {
                        additive: buf.as_ref().unwrap(),
                        window,
                    });
                }
                if symmetric {
                    let band = sliding_bidirectional_mask(
                        q_len,
                        k_len,
                        window,
                        additive.dtype(),
                        additive.device(),
                    )?;
                    *buf = Some(additive.broadcast_add(&band)?);
                    match buf.as_ref() {
                        Some(m) => AttnMask::Additive(m),
                        None => AttnMask::Additive(additive),
                    }
                } else if narrowing == MaskNarrowing::Explicit {
                    AttnMask::Additive(additive)
                } else {
                    AttnMask::AdditiveSliding { additive, window }
                }
            }
            AttnMask::AdditiveSliding {
                additive,
                window: outer,
            } => AttnMask::AdditiveSliding {
                additive,
                window: outer.min(window),
            },
            AttnMask::Causal => AttnMask::SlidingCausal { window },
            // Already windowed by the caller: take the tighter of the two.
            AttnMask::SlidingCausal { window: w } => AttnMask::SlidingCausal {
                window: w.min(window),
            },
        })
    }

    fn attend_glimmer_dense(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        mode: GlimmerMode,
    ) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Attention);
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::steps::attended("dense");
        let mut mask_buf = None;
        let mask = self.layer_mask(mask, narrowing, q, k.dim(2)?, &mut mask_buf)?;
        if let AttnMask::SlidingCausal { window } = mask {
            // Rollback can discard already overwritten, masked ring rows.
            // Attend the exact same legal suffix in each ordinary singleton
            // and verifier row, regardless of physical retention.
            let keys = k.dim(2)?;
            let count = window.max(1) as usize;
            if q.dim(2)? == 1 && !crate::primitives::in_prefill() && keys > count {
                #[cfg(all(test, feature = "model-inference-proof"))]
                if glimmer_components::physical_mask() {
                    assert_eq!(mode, GlimmerMode::CandleQ8W8A16);
                    return crate::primitives::attention::sdpa_gqa_f32(
                        q, k, v, self.scale, mask, mode,
                    );
                }
                let start = keys - count;
                let k = k.narrow(2, start, count)?;
                let v = v.narrow(2, start, count)?;
                return crate::primitives::attention::sdpa_gqa_f32(
                    q, &k, &v, self.scale, mask, mode,
                );
            }
        }
        crate::primitives::attention::sdpa_gqa_f32(q, k, v, self.scale, mask, mode)
    }

    /// Attend queries at cache columns `base..` over the retained cache `kv`, read where it is
    /// stored. The launch shares the cache's stream, so it ends before any later write, rollback
    /// or free of the cache takes effect.
    ///
    /// The kernel bounds each query to its own causal keys within the window, past its
    /// sequence's left padding, and sums them in chunks aligned to the sequence's own
    /// positions. A query therefore gets the bits of its one-token step, however many keys
    /// the cache retains and whichever queries and sequences join it.
    fn attend_glimmer_fixed(
        &self,
        q: &Tensor,
        kv: &StoredKv,
        base: usize,
        starts: &Tensor,
        pads: Option<&Tensor>,
    ) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Attention);
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::steps::attended("stored");
        let (rows, retained) = (q.dim(2)?, kv.held.len);
        if rows > 1 {
            // A verified block can stop between its layers. The caller takes back its rows.
            crate::decode::cancel::check_canceled()?;
        }
        let window = self.sliding_window.map(|w| w.max(1) as usize);
        // The first query sees the earliest key of the block.
        let skipped = glimmer_verify_keys(base, rows, retained, 0, window)?.start;
        let held = HeldColumns {
            at: (kv.held.at + skipped) % kv.keys.dim(2)?,
            len: retained - skipped,
        };
        let first = base + rows - retained + skipped;
        let spec = candle_layers::attention::DecodeAttnSpec {
            scale: self.scale,
            softcap: None,
            window,
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        if crate::glimmer_phases::copies_kv() {
            let kv = ordered_copy(kv, skipped)?;
            return self.launch_glimmer_fixed(q, &kv, starts, pads, |q, k, v, start, pads| {
                candle_layers::attention::AttentionOp::attend_decode_from(
                    q, k, v, start, first, pads, spec,
                )
            });
        }
        self.launch_glimmer_fixed(q, kv, starts, pads, |q, k, v, start, pads| {
            candle_layers::attention::AttentionOp::attend_decode_stored(
                q,
                (k, v),
                held,
                start,
                first,
                pads,
                spec,
            )
        })
    }

    /// [`Self::attend_glimmer_fixed`] over a packed global cache. The kernel unpacks the rows as
    /// it reads them, to the BF16 keys and values that the prompt's tiles decode to.
    fn attend_glimmer_packed(
        &self,
        q: &Tensor,
        kv: &GlimmerPackedKv<'_>,
        base: usize,
        starts: &Tensor,
        pads: Option<&Tensor>,
    ) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Attention);
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::steps::attended_packed("stored");
        if q.dim(2)? > 1 {
            crate::decode::cancel::check_canceled()?;
        }
        // A packed cache holds every position from the first on.
        glimmer_verify_keys(base, q.dim(2)?, kv.positions(), 0, None)?;
        let spec = candle_layers::attention::DecodeAttnSpec {
            scale: self.scale,
            softcap: None,
            window: None,
        };
        let stored = kv.stored();
        #[cfg(all(test, feature = "model-inference-proof"))]
        let copy = crate::glimmer_phases::copies_kv()
            .then(|| ordered_copy(stored, 0))
            .transpose()?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        let stored = copy.as_ref().unwrap_or(stored);
        let held = stored.held;
        self.launch_glimmer_fixed(
            q,
            stored,
            starts,
            pads,
            |q, codes, metadata, start, pads| {
                candle_layers::attention::AttentionOp::attend_decode_packed(
                    q,
                    (codes, metadata),
                    held,
                    start,
                    pads,
                    spec,
                )
            },
        )
    }

    /// Run `launch` over at most [`GLIMMER_ATTENTION_ROWS`] queries at a time, each with its own
    /// sequences of the two cache buffers.
    fn launch_glimmer_fixed(
        &self,
        q: &Tensor,
        kv: &StoredKv,
        starts: &Tensor,
        pads: Option<&Tensor>,
        launch: impl Fn(
            &Tensor,
            &Tensor,
            &Tensor,
            &Tensor,
            Option<&Tensor>,
        ) -> candle_core::Result<Tensor>,
    ) -> Result<Tensor> {
        let (sequences, rows) = (q.dim(0)?, q.dim(2)?);
        let starts = starts.to_device(q.device())?;
        let pads = pads.map(|p| p.to_device(q.device())).transpose()?;
        let together = glimmer_attention_sequences(rows);
        let attended = (0..sequences)
            .step_by(together)
            .map(|sequence| {
                let count = together.min(sequences - sequence);
                let part = |t: &Tensor| t.narrow(0, sequence, count);
                let (q, k, v) = (part(q)?, part(&kv.keys)?, part(&kv.values)?);
                let pads = pads.as_ref().map(part).transpose()?;
                let tiles = (0..rows)
                    .step_by(GLIMMER_ATTENTION_ROWS)
                    .enumerate()
                    .map(|(tile, row)| {
                        let count = GLIMMER_ATTENTION_ROWS.min(rows - row);
                        Ok(launch(
                            &q.narrow(2, row, count)?.contiguous()?,
                            &k,
                            &v,
                            &starts.narrow(0, tile, 1)?,
                            pads.as_ref(),
                        )?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Tensor::cat(&tiles, 2)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&attended, 0)?)
    }

    /// Project the attended output `[b, heads, s, head_dim]` back to `[b, s, hidden]` through `o`. The
    /// shared back half of both attention paths.
    fn output(&self, x: &Tensor, attn: &Tensor) -> Result<Tensor> {
        self.output_with(x, attn, Products::Ordinary)
    }

    fn output_with(&self, x: &Tensor, attn: &Tensor, products: Products) -> Result<Tensor> {
        let (b, _nh, s, _hd) = attn.dims4()?;
        let out =
            attn.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, self.num_heads * self.head_dim))?;
        let out = if let Some(gate) = &self.glimmer_gate {
            let gate = self.glimmer_lora.add(
                GlimmerProjection::SelfAttnGateProj,
                x,
                self.proj_forward_with(gate, x, products)?,
                products,
            )?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            glimmer_components::observe(&[("attention", &out), ("gate", &gate)]);
            let gate = glimmer_sigmoid::apply(&gate)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::glimmer_parity::components::observe(&[("gate_sigmoid", &gate)]);
            (gate * out)?
        } else {
            out
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::observe(&[("o_in", &out)]);
        self.glimmer_lora.add(
            GlimmerProjection::SelfAttnOProj,
            &out,
            self.proj_forward_with(&self.o, &out, products)?,
            products,
        )
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: AttnMask<'_>,
        state: &mut LayerState<'_>,
    ) -> Result<Tensor> {
        // A `num_kv_shared_layers` tail layer projects only its queries; K/V come from the donor
        // layer's published tensors, whole and already normed/rotated. The reference reads
        // `shared_kv_states` rather than the cache precisely because a sliding donor's cache may no
        // longer hold the full-length keys, so this bypasses `cache.update` entirely — the tail
        // layer contributes nothing to the cache and reads nothing from it.
        let (q, k_all, v_all) = match self.kv_share {
            Some(share) => {
                let q = self.project_queries(x, cos, sin)?;
                let (k, v) = state
                    .shared_kv
                    .get(share.donor_kind)
                    .cloned()
                    .ok_or_else(|| {
                        Error::Msg(format!(
                            "layer {} shares keys/values with an earlier {} layer that has not \
                         published them; a KV-sharing forward must run the whole stack in order",
                            state.layer_idx,
                            share.donor_kind.as_str()
                        ))
                    })?;
                (q, k, v)
            }
            None if matches!(state.step, StepAttention::Indexed) => {
                // The device-positions step (sc-24441): K/V written at the staged device start,
                // attention over the layer's whole static buffers bounded on the device — causal,
                // this layer's sliding window and soft-cap included. (A KV-sharing stack never
                // takes this path: `device_positions_support` refuses it.)
                let (q, k, v) = self.project(x, cos, sin)?;
                let cache = state.cache.as_deref_mut().ok_or_else(|| {
                    Error::Msg("device-positions step requires a KV cache".into())
                })?;
                let kv = cache
                    .update_indexed(state.layer_idx, &k, &v)?
                    .ok_or_else(|| {
                        Error::Msg(
                            "device-positions step on a cache without device positions".into(),
                        )
                    })?;
                let out = candle_layers::attention::AttentionOp::attend_decode_cuda(
                    &q,
                    &kv.keys,
                    &kv.values,
                    &kv.start,
                    candle_layers::attention::DecodeAttnSpec {
                        scale: self.scale,
                        softcap: self.softcap,
                        window: self.sliding_window.map(|w| w.max(1) as usize),
                    },
                )?;
                return self.output(x, &out);
            }
            None => {
                let (q, k, v) = self.project_with(x, cos, sin, state.step.products())?;
                if self.glimmer_gate.is_some() && self.sliding_window.is_none() {
                    if let Some(cache) = state
                        .cache
                        .as_deref_mut()
                        .and_then(|c| c.as_any_mut().downcast_mut::<StepKvCache>())
                        .filter(|c| c.glimmer_packed_tier().is_some())
                    {
                        // project() returned normalized NoPE keys and raw projected values.
                        let kv = cache.append_glimmer_global(state.layer_idx, &k, &v)?;
                        if let StepAttention::GlimmerFixed { base, starts, pads } = state.step {
                            let out = self.attend_glimmer_packed(&q, &kv, base, starts, pads)?;
                            return self.output_with(x, &out, Products::FixedOrder);
                        }
                        let attend = || -> Result<Tensor> {
                            #[cfg(all(test, feature = "model-inference-proof"))]
                            let _phase = crate::glimmer_phases::scope(
                                crate::glimmer_phases::Phase::Attention,
                            );
                            #[cfg(all(test, feature = "model-inference-proof"))]
                            glimmer_components::steps::attended_packed("tiled");
                            Ok(candle_layers::attention::AttentionOp::attend_llm_gqa_tiled(
                                &q,
                                self.num_kv_heads,
                                kv.positions(),
                                self.scale,
                                mask,
                                (GLIMMER_BLOCK, PROMPT_KV_TILE),
                                |range| {
                                    crate::decode::cancel::check_canceled()?;
                                    Ok(kv.decode_tile(range)?)
                                },
                            )?)
                        };
                        return self.output(x, &attend()?);
                    }
                }
                if self.stores_shared_kv {
                    // Publish **this forward's** full-length K/V for the sharing tail, before the
                    // GQA expansion (the tail layer expands with its own group count).
                    state.shared_kv.put(self.layer_kind, (k.clone(), v.clone()));
                }
                if let StepAttention::GlimmerFixed { base, starts, pads } = state.step {
                    if self.glimmer_gate.is_none() {
                        return Err(Error::Config(
                            "continuation layer is not Glimmer attention".into(),
                        ));
                    }
                    let kv = match state.cache.as_deref_mut() {
                        Some(cache) => cache.update_stored(state.layer_idx, &k, &v)?,
                        None => StoredKv::whole(&k, &v)?,
                    };
                    let out = self.attend_glimmer_fixed(&q, &kv, base, starts, pads)?;
                    return self.output_with(x, &out, Products::FixedOrder);
                }
                let (k_all, v_all) = match state.cache.as_deref_mut() {
                    Some(cache) => cache.update(state.layer_idx, &k, &v)?,
                    None => (k, v),
                };
                (q, k_all, v_all)
            }
        };
        if let StepAttention::Decode(start) = state.step {
            let out = candle_layers::attention::AttentionOp::attend_decode_cuda(
                &q,
                &k_all.contiguous()?,
                &v_all.contiguous()?,
                start,
                candle_layers::attention::DecodeAttnSpec {
                    scale: self.scale,
                    softcap: self.softcap,
                    window: self.sliding_window.map(|w| w.max(1) as usize),
                },
            )?;
            return self.output(x, &out);
        }
        if self.glimmer_gate.is_some() {
            let out = self.attend_glimmer_dense(
                &q,
                &k_all,
                &v_all,
                mask,
                state.narrowing,
                state.glimmer_mode,
            )?;
            return self.output(x, &out);
        }
        let mut mask_buf = None;
        let mask = self.layer_mask(mask, state.narrowing, &q, k_all.dim(2)?, &mut mask_buf)?;
        // [b, heads, s, head_dim]. Un-expanded where the formulation asks for it and the layer can
        // express it (plain causal, no soft-cap — a sliding layer's mask is `SlidingCausal` here);
        // otherwise the `repeat_kv` expansion through `sdpa`, the pre-migration arithmetic. An
        // additive mask joins the un-expanded path only on the opt-in `decode_logits_masked_gqa`
        // (a sliding layer's additive mask is `AdditiveSliding` here, so it never matches).
        let out = match (state.formulation.selector(), mask) {
            (AttnFormulation::Gqa, AttnMask::Causal) if self.softcap.is_none() => {
                sdpa_gqa_causal(&q, &k_all, &v_all, self.scale)?
            }
            (AttnFormulation::Gqa, AttnMask::Additive(_))
                if state.additive_gqa && self.softcap.is_none() =>
            {
                sdpa_gqa(&q, &k_all, &v_all, self.scale, mask)?
            }
            _ => {
                let k_all = repeat_kv(&k_all, self.groups)?;
                let v_all = repeat_kv(&v_all, self.groups)?;
                sdpa(&q, &k_all, &v_all, self.scale, self.softcap, mask)?
            }
        };
        self.output(x, &out)
    }

    /// Per-sequence attention (stories 7347 + 7351 + 7453): the projection is **batched** over all
    /// rows, then each row attends only its own sequence's real KV in `caches[i]` — no padding mask, no
    /// cross-row mixing. `caches.len()` must equal the batch. The projections / MLP / lm_head around
    /// this stay batched, which is where the throughput comes from (and why the surrounding logits only
    /// *track* batch-1 to sub-ULP — the batched matmul isn't M-invariant).
    ///
    /// Stories 7453 + 7467 make both the write and the gather batched: this step's new keys/values are
    /// scattered into the shared pool with **one** in-place `scatter_set` per side (the `gather` plan's
    /// `write_index`, no per-sequence loop), then **every** active sequence's KV is gathered in **one**
    /// `index_select` over the pool's per-layer tensor (the `gather` plan's index), already in the varlen
    /// kernel's `[Σ lₖ, kvh, hd]` layout — no per-sequence `squeeze`/`transpose`/`cat`. With
    /// `--features flash-attn` that ragged KV feeds **one**
    /// [`try_flash_attn_varlen`](crate::primitives::attention::try_flash_attn_varlen) call (one kernel
    /// launch instead of N). The eager per-sequence SDPA loop is the fallback for everything varlen
    /// cannot serve (CPU/f32, Gemma-2 soft-cap, or the feature off), splitting the same ragged gather
    /// per sequence — byte-identical to each sequence's batch-1 attention.
    fn forward_per_seq(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        caches: &[&mut PagedKvCache],
        gather: &ThroughputGather,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (q, k, v) = self.project(x, cos, sin)?; // [b,H,s,hd], [b,kvh,s,hd], [b,kvh,s,hd]
        let (b, _h, s, _hd) = q.dims4()?;
        let (kvh, hd) = (self.num_kv_heads, self.head_dim);

        // Story 7467: reshape this step's new K/V to token-major `[Σ s, kvh, hd]` (batch order) and
        // scatter every sequence's tokens into their pooled slots with **one** in-place `scatter_set`
        // per side — replacing the `O(N)` per-sequence `slice_set` loop (the residual launch-latency
        // cost sc-7453 left). The `write_index` (built once per step) maps each token-major row to its
        // physical pool slot.
        let total_new = b * s;
        let k_tm = k
            .transpose(1, 2)?
            .contiguous()?
            .reshape((total_new, kvh, hd))?;
        let v_tm = v
            .transpose(1, 2)?
            .contiguous()?
            .reshape((total_new, kvh, hd))?;
        caches[0]
            .pool()
            .borrow()
            .scatter_write(layer_idx, &gather.write_index, &k_tm, &v_tm)?;

        // One gather over every sequence's pooled token slots → ragged [Σ lₖ, kvh, hd] for K and V.
        let (k_rag, v_rag) = caches[0].pool().borrow().gather(layer_idx, &gather.index)?;

        // Batched attention over all sequences in one ragged varlen kernel when eligible; otherwise
        // the eager per-sequence SDPA loop (CPU/f32, soft-cap, or no `flash-attn` feature).
        #[cfg(feature = "flash-attn")]
        if let Some(out) = crate::primitives::attention::try_flash_attn_varlen(
            &q,
            &k_rag,
            &v_rag,
            &gather.cu_k,
            gather.max_k,
            self.scale,
            self.softcap,
        )? {
            return self.output(x, &out);
        }

        // Eager fallback: slice each sequence's rows out of the ragged gather, rebuild head-major
        // [1, kvh, lₖ, hd], GQA-expand, and run the stock causal SDPA — identical to its batch-1 path.
        let mut outs = Vec::with_capacity(b);
        for i in 0..b {
            let start = gather.cu_k[i] as usize;
            let li = gather.cu_k[i + 1] as usize - start;
            let to_hm = |t: &Tensor| -> Result<Tensor> {
                Ok(t.narrow(0, start, li)?
                    .reshape((1, li, kvh, hd))?
                    .transpose(1, 2)?
                    .contiguous()?)
            };
            let k_all = repeat_kv(&to_hm(&k_rag)?, self.groups)?;
            let v_all = repeat_kv(&to_hm(&v_rag)?, self.groups)?;
            let qi = q.narrow(0, i, 1)?; // [1, H, s, hd]
            outs.push(sdpa(
                &qi,
                &k_all,
                &v_all,
                self.scale,
                self.softcap,
                AttnMask::Causal,
            )?);
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        let out = Tensor::cat(&refs, 0)?; // [b, heads, s, head_dim]
        self.output(x, &out)
    }
}

/// Multi-head Latent Attention (DeepSeek-V2).
///
/// Instead of projecting full per-head keys/values, MLA down-projects the input to a small shared
/// latent (`kv_a_proj_with_mqa` → `kv_a_layernorm`, width `kv_lora_rank`) plus a single shared rotary
/// key sub-vector (`k_pe`, MQA-style). The latent is up-projected (`kv_b_proj`) to per-head content
/// keys (`k_nope`) and values. Queries split the same way: a content part (`q_nope`) and a rotary
/// part (`q_pe`) — from a full `q_proj`, or a low-rank `q_a_proj` → norm → `q_b_proj` when the model
/// has a query LoRA. RoPE rotates only the `qk_rope_head_dim` sub-vectors; the per-head key is
/// `[k_nope ‖ k_pe]` and the query `[q_nope ‖ q_pe]`, attended at `q_head_dim = qk_nope + qk_rope`.
///
/// This is the **correctness-first** materialized form: it reconstructs full per-head K (`q_head_dim`)
/// and V (`v_head_dim`) and caches them like ordinary attention, so the existing [`KvCache`] and
/// [`sdpa`] are reused unchanged (the latent-caching "absorbed" optimization is a later throughput
/// concern). Heads are full MHA here (no GQA expansion).
struct MlaAttention {
    /// Full query projection (when there is no query LoRA — DeepSeek-V2-Lite).
    q_proj: Option<Projection>,
    /// Query LoRA down-projection (`q_a_proj`), present iff `q_lora_rank` is set.
    q_a_proj: Option<Projection>,
    /// RMSNorm over the query latent (`q_a_layernorm`).
    q_a_layernorm: Option<Tensor>,
    /// Query LoRA up-projection (`q_b_proj`).
    q_b_proj: Option<Projection>,
    /// Shared KV down-projection with the MQA rotary key (`kv_a_proj_with_mqa`) →
    /// `[kv_lora_rank ‖ qk_rope_head_dim]`.
    kv_a_proj: Projection,
    /// RMSNorm over the KV latent (`kv_a_layernorm`).
    kv_a_layernorm: Tensor,
    /// KV up-projection (`kv_b_proj`) → per-head `[qk_nope_head_dim ‖ v_head_dim]`.
    kv_b_proj: Projection,
    /// Output projection over the concatenated per-head values.
    o_proj: Projection,
    num_heads: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
    scale: f32,
    eps: f64,
    upcast: bool,
}

impl MlaAttention {
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            q_proj: self
                .q_proj
                .as_ref()
                .map(|p| p.copy_to_device(device))
                .transpose()?,
            q_a_proj: self
                .q_a_proj
                .as_ref()
                .map(|p| p.copy_to_device(device))
                .transpose()?,
            q_a_layernorm: self
                .q_a_layernorm
                .as_ref()
                .map(|t| t.to_device(device))
                .transpose()?,
            q_b_proj: self
                .q_b_proj
                .as_ref()
                .map(|p| p.copy_to_device(device))
                .transpose()?,
            kv_a_proj: self.kv_a_proj.copy_to_device(device)?,
            kv_a_layernorm: self.kv_a_layernorm.to_device(device)?,
            kv_b_proj: self.kv_b_proj.copy_to_device(device)?,
            o_proj: self.o_proj.copy_to_device(device)?,
            num_heads: self.num_heads,
            qk_nope_head_dim: self.qk_nope_head_dim,
            qk_rope_head_dim: self.qk_rope_head_dim,
            v_head_dim: self.v_head_dim,
            kv_lora_rank: self.kv_lora_rank,
            scale: self.scale,
            eps: self.eps,
            upcast: self.upcast,
        })
    }

    fn proj_forward(&self, p: &Projection, x: &Tensor) -> Result<Tensor> {
        if self.upcast {
            p.forward_upcast(x)
        } else {
            p.forward(x)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &Weights,
        lp: impl Fn(&str) -> String,
        cfg: &ModelConfig,
        weight_dtype: DType,
        compute_dtype: DType,
        format: Option<&ProjectionFormat>,
        quant_mode: QuantizedMode,
        target_device: Option<&Device>,
        upcast: bool,
    ) -> Result<Self> {
        let mla = cfg.mla.ok_or_else(|| {
            Error::Config("DeepSeek-V2 config missing integer `kv_lora_rank`".into())
        })?;
        let req =
            |key: String| -> Result<Tensor> { dense_tensor(w, &key, compute_dtype, target_device) };
        let proj = |key: String, expected_in_dim: Option<usize>| -> Result<Projection> {
            projection_from_weights(
                w,
                &key,
                false,
                weight_dtype,
                format,
                quant_mode,
                expected_in_dim,
                target_device,
            )
        };

        // Query: a low-rank `q_a → norm → q_b` when the model has a query LoRA, else a full `q_proj`.
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) =
            if w.contains(&lp("self_attn.q_a_proj.weight")) {
                (
                    None,
                    Some(proj(
                        lp("self_attn.q_a_proj.weight"),
                        Some(cfg.hidden_size as usize),
                    )?),
                    Some(req(lp("self_attn.q_a_layernorm.weight"))?),
                    Some(proj(
                        lp("self_attn.q_b_proj.weight"),
                        mla.q_lora_rank.map(|r| r as usize),
                    )?),
                )
            } else {
                (
                    Some(proj(
                        lp("self_attn.q_proj.weight"),
                        Some(cfg.hidden_size as usize),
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
            kv_a_proj: proj(
                lp("self_attn.kv_a_proj_with_mqa.weight"),
                Some(cfg.hidden_size as usize),
            )?,
            kv_a_layernorm: req(lp("self_attn.kv_a_layernorm.weight"))?,
            kv_b_proj: proj(
                lp("self_attn.kv_b_proj.weight"),
                Some(mla.kv_lora_rank as usize),
            )?,
            o_proj: proj(
                lp("self_attn.o_proj.weight"),
                Some((cfg.num_heads * mla.v_head_dim) as usize),
            )?,
            num_heads: cfg.num_heads as usize,
            qk_nope_head_dim: mla.qk_nope_head_dim as usize,
            qk_rope_head_dim: mla.qk_rope_head_dim as usize,
            v_head_dim: mla.v_head_dim as usize,
            kv_lora_rank: mla.kv_lora_rank as usize,
            scale: cfg.attn_scale(),
            eps: cfg.rms_norm_eps as f64,
            upcast,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: AttnMask<'_>,
        state: &mut LayerState<'_>,
    ) -> Result<Tensor> {
        let (layer_idx, step) = (state.layer_idx, state.step);
        let (b, s, _) = x.dims3()?;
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
        let q = q.reshape((b, s, nh, qhd))?;
        let q_nope = q.narrow(3, 0, nope)?.contiguous()?;
        let q_pe = q.narrow(3, nope, rope)?.contiguous()?;

        // Shared KV latent + the single MQA rotary key.
        let kv = self.proj_forward(&self.kv_a_proj, x)?; // [b, s, kv_lora_rank + rope]
        let compressed = kv.narrow(2, 0, self.kv_lora_rank)?.contiguous()?;
        let k_pe = kv
            .narrow(2, self.kv_lora_rank, rope)?
            .reshape((b, s, 1, rope))?
            .contiguous()?; // shared across heads
        let compressed = rms_norm(&compressed, &self.kv_a_layernorm, self.eps)?;
        // Up-project to per-head content keys and values: [b, s, nh, nope + vhd].
        let kv =
            self.proj_forward(&self.kv_b_proj, &compressed)?
                .reshape((b, s, nh, nope + vhd))?;
        let k_nope = kv.narrow(3, 0, nope)?.contiguous()?;
        let value = kv.narrow(3, nope, vhd)?.contiguous()?;

        // RoPE the rotary sub-vectors (interleaved); broadcast the shared key over heads.
        let q_pe = apply_rope(&q_pe, cos, sin, true)?;
        let k_pe = apply_rope(&k_pe, cos, sin, true)?;
        let k_pe = k_pe.broadcast_as((b, s, nh, rope))?.contiguous()?;

        // Assemble full per-head q/k, then [b, nh, s, *] for attention.
        let q = Tensor::cat(&[&q_nope, &q_pe], 3)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = Tensor::cat(&[&k_nope, &k_pe], 3)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = value.transpose(1, 2)?.contiguous()?;

        // The device-positions step (sc-24441): the same write and length-aware attention as the
        // grouped-query layers, with keys (`qk_nope + qk_rope`) wider than values.
        let spec = candle_layers::attention::DecodeAttnSpec {
            scale: self.scale,
            softcap: None,
            window: None,
        };
        let out = match step {
            StepAttention::Indexed => {
                let cache = state.cache.as_deref_mut().ok_or_else(|| {
                    Error::Msg("device-positions step requires a KV cache".into())
                })?;
                let kv = cache.update_indexed(layer_idx, &k, &v)?.ok_or_else(|| {
                    Error::Msg("device-positions step on a cache without device positions".into())
                })?;
                candle_layers::attention::AttentionOp::attend_decode_cuda(
                    &q, &kv.keys, &kv.values, &kv.start, spec,
                )?
            }
            StepAttention::Decode(start) => {
                let cache = state.cache.as_deref_mut().ok_or_else(|| {
                    Error::Msg("decode attention step requires a KV cache".into())
                })?;
                let (k_all, v_all) = cache.update(layer_idx, &k, &v)?;
                candle_layers::attention::AttentionOp::attend_decode_cuda(
                    &q,
                    &k_all.contiguous()?,
                    &v_all.contiguous()?,
                    start,
                    spec,
                )?
            }
            StepAttention::GlimmerFixed { .. } => {
                return Err(Error::Config(
                    "a Glimmer continuation cannot use MLA".into(),
                ));
            }
            StepAttention::Reference => {
                let (k_all, v_all) = match state.cache.as_deref_mut() {
                    Some(cache) => cache.update(layer_idx, &k, &v)?,
                    None => (k, v),
                };
                sdpa(&q, &k_all, &v_all, self.scale, None, mask)? // [b, nh, s, v_head_dim]
            }
        };
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, nh * vhd))?;
        self.proj_forward(&self.o_proj, &out)
    }
}

/// The gate and up projections of a dense MLP.
enum GateUp {
    Separate(Projection, Projection),
    Fused(Projection),
}

impl GateUp {
    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        match self {
            Self::Separate(gate, up) => Ok(Self::Separate(
                gate.copy_to_device(device)?,
                up.copy_to_device(device)?,
            )),
            Self::Fused(gu) => Ok(Self::Fused(gu.copy_to_device(device)?)),
        }
    }
}

struct LlamaMlp {
    glimmer_lora: glimmer_lora::Layer,
    gate_up: GateUp,
    down: Projection,
    architecture: Architecture,
    upcast: bool,
}

impl LlamaMlp {
    fn gated(architecture: Architecture, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        if architecture == Architecture::Glimmer {
            // F.silu evaluates in FP32, then rounds before the BF16 up product.
            swiglu_round_once(gate, up)
        } else if architecture.is_gemma() {
            Ok((gelu(gate)? * up)?)
        } else {
            swiglu(gate, up)
        }
    }

    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            glimmer_lora: self.glimmer_lora.clone(),
            gate_up: self.gate_up.copy_to_device(device)?,
            down: self.down.copy_to_device(device)?,
            architecture: self.architecture,
            upcast: self.upcast,
        })
    }

    fn proj_forward(&self, p: &Projection, x: &Tensor) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Projections);
        if self.upcast {
            p.forward_upcast(x)
        } else {
            p.forward(x)
        }
    }

    fn proj_forward_with(&self, p: &Projection, x: &Tensor, products: Products) -> Result<Tensor> {
        match products {
            Products::Ordinary => self.proj_forward(p, x),
            Products::FixedOrder => fixed_order_projection(p, x),
        }
    }

    fn record(&self, census: &mut WeightCensus) {
        match &self.gate_up {
            GateUp::Separate(gate, up) => {
                census.projections.record(gate);
                census.projections.record(up);
            }
            GateUp::Fused(gu) => census.projections.record(gu),
        }
        census.projections.record(&self.down);
    }

    fn forward(&self, x: &Tensor, products: Products) -> Result<Tensor> {
        let (g, up) = match &self.gate_up {
            GateUp::Separate(gate, up) => (
                self.proj_forward_with(gate, x, products)?,
                self.proj_forward_with(up, x, products)?,
            ),
            GateUp::Fused(gu) => {
                let values = self.proj_forward_with(gu, x, products)?;
                let k = gu.dims().0 / 2;
                (
                    values.narrow(candle_core::D::Minus1, 0, k)?,
                    values.narrow(candle_core::D::Minus1, k, k)?,
                )
            }
        };
        let g = self
            .glimmer_lora
            .add(GlimmerProjection::MlpGateProj, x, g, products)?;
        let up = self
            .glimmer_lora
            .add(GlimmerProjection::MlpUpProj, x, up, products)?;
        let gated = Self::gated(self.architecture, &g, &up)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_components::observe(&[("mlp_gate", &g), ("up", &up), ("down_in", &gated)]);
        self.glimmer_lora.add(
            GlimmerProjection::MlpDownProj,
            &gated,
            self.proj_forward_with(&self.down, &gated, products)?,
            products,
        )
    }
}

/// A decoder layer's fixed-order weight product, timed with its other projections.
fn fixed_order_projection(p: &Projection, x: &Tensor) -> Result<Tensor> {
    #[cfg(all(test, feature = "model-inference-proof"))]
    let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Projections);
    p.forward_fixed_order(x)
}

/// Join a key prefix and suffix (`""` prefix ⇒ the suffix verbatim).
fn join(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        suffix.to_string()
    } else {
        format!("{prefix}.{suffix}")
    }
}

#[cfg(test)]
#[path = "llama/training_precision_tests.rs"]
mod training_precision_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    mod glimmer_fp64;

    #[test]
    fn glimmer_continuations_are_short_causal_steps_on_a_filled_cache() {
        let step = |cached, prefill, rows| {
            glimmer_continuation(Architecture::Glimmer, cached, prefill, rows)
        };
        assert!(step(159, false, 1));
        assert!(step(159, false, 4));
        assert!(step(159, false, GLIMMER_BLOCK));
        assert!(!step(159, false, GLIMMER_BLOCK + 1));
        assert!(!step(159, true, 4));
        assert!(!step(159, true, 1));
        assert!(!step(0, false, 4));
        assert!(!glimmer_continuation(Architecture::Llama, 159, false, 4));
    }

    /// Every Candle mode with a BF16 cache. A packed cache needs the shipped layer layout.
    const GLIMMER_MODES: [GlimmerMode; 5] = [
        GlimmerMode::Bf16,
        GlimmerMode::CandleQ8W8A16,
        GlimmerMode::Nvfp4 {
            kv: GlimmerKv::Bf16,
        },
        GlimmerMode::Int4 {
            activation: glimmer::int4::Execution::W4A8,
            kv: GlimmerKv::Bf16,
        },
        GlimmerMode::Int4 {
            activation: glimmer::int4::Execution::W4A16,
            kv: GlimmerKv::Bf16,
        },
    ];

    /// The diagnostics that read or replace ordinary arithmetic keep it.
    #[cfg(feature = "model-inference-proof")]
    #[test]
    fn glimmer_diagnostics_keep_the_ordinary_products() {
        use candle_layers::{
            attention::{glimmer_q4_proof, gqa_diagnostic},
            glimmer_int4::w4a16_proof,
        };
        let ordinary = || assert_eq!(glimmer_products(), Products::Ordinary);
        assert_eq!(glimmer_products(), Products::FixedOrder);
        gqa_diagnostic::run(|_, p| p.clone(), ordinary);
        glimmer_q4_proof::run(false, || false, |_| {}, ordinary);
        w4a16_proof::run(w4a16_proof::Arm::Stock, |_, _, _, _, _| {}, ordinary);
        assert_eq!(glimmer_products(), Products::FixedOrder);
    }

    #[test]
    fn glimmer_attention_launches_start_every_eight_rows() -> Result<()> {
        for (rows, expected) in [(1, vec![100]), (8, vec![100]), (17, vec![100, 108, 116])] {
            let starts = glimmer_attention_starts(100, rows, &Device::Cpu)?;
            assert_eq!(starts.to_vec1::<u32>()?, expected, "{rows} rows");
        }
        assert!(glimmer_attention_starts(u32::MAX as usize, 2, &Device::Cpu).is_ok());
        assert!(glimmer_attention_starts(u32::MAX as usize + 1, 1, &Device::Cpu).is_err());
        Ok(())
    }

    pub(crate) type Calls = std::sync::Arc<std::sync::Mutex<Vec<(&'static str, usize)>>>;

    /// An operand without weights: it notes the row count each product was asked
    /// for and returns zeros.
    fn recorder(name: &'static str, out: usize, input: usize, calls: &Calls) -> Result<Projection> {
        struct Recorder(&'static str, (usize, usize), Calls);
        impl candle_nn::linear::NativeLinearWeight for Recorder {
            fn forward(&self, x: &Tensor, _: Option<&Tensor>) -> candle_core::Result<Tensor> {
                let (b, rows, _) = x.dims3()?;
                self.2.lock().unwrap().push((self.0, rows));
                Tensor::zeros((b, rows, self.1 .0), x.dtype(), x.device())
            }
            fn dense_weight(&self) -> candle_core::Result<Tensor> {
                unreachable!()
            }
            fn format_id(&self) -> &'static str {
                "glimmer-q8-0-w8a16"
            }
            fn resident_bytes(&self) -> u64 {
                0
            }
            fn dims(&self) -> (usize, usize) {
                self.1
            }
            fn device(&self) -> &Device {
                &Device::Cpu
            }
        }
        Projection::from_native(candle_nn::Linear::from_native(
            std::sync::Arc::new(Recorder(name, (out, input), calls.clone())),
            None,
        ))
    }

    /// A decoder layer whose projections are [`recorder`]s.
    fn recorder_layer(
        [heads, kv_heads, head_dim, hidden, inter]: [usize; 5],
        calls: &Calls,
    ) -> Result<LlamaLayer> {
        let op = |name, out, input| recorder(name, out, input, calls);
        let unit = Tensor::ones(hidden, DType::F32, &Device::Cpu)?;
        Ok(LlamaLayer {
            input_ln: unit.clone(),
            post_ln: unit.clone(),
            pre_ff_ln: Some(unit.clone()),
            post_ff_ln: Some(unit.clone()),
            attn: Attention::Gqa(LlamaAttention {
                glimmer_lora: Default::default(),
                qkv: QkvWeights::Separate(
                    op("q", heads * head_dim, hidden)?,
                    Some(KvProjection::separate(
                        op("k", kv_heads * head_dim, hidden)?,
                        op("v", kv_heads * head_dim, hidden)?,
                    )),
                ),
                glimmer_gate: Some(op("gate", heads * head_dim, hidden)?),
                glimmer_qk_unit: Some(Tensor::ones(head_dim, DType::F32, &Device::Cpu)?),
                o: op("o", hidden, heads * head_dim)?,
                q_norm: None,
                k_norm: None,
                v_norm: false,
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                scale: 1.,
                groups: heads / kv_heads,
                eps: 1e-5,
                softcap: None,
                rope_interleaved: false,
                sliding_window: None,
                bidirectional_sliding: false,
                kv_share: None,
                stores_shared_kv: false,
                layer_kind: LayerAttentionType::Full,
                upcast: false,
            }),
            ffn: Ffn::Dense(LlamaMlp {
                glimmer_lora: Default::default(),
                gate_up: GateUp::Separate(op("mlp_gate", inter, hidden)?, op("up", inter, hidden)?),
                down: op("down", hidden, inter)?,
                architecture: Architecture::Glimmer,
                upcast: false,
            }),
            eps: 1e-5,
            post_eps: 1e-5,
            layer_scalar: None,
        })
    }

    /// A `vocab`-id target of `layers` [`recorder_layer`]s. Their zero outputs leave
    /// every tapped row the row's input embedding, `[.., 64]`.
    pub(crate) fn recorder_target(vocab: usize, layers: usize) -> Result<CausalLm> {
        let (weights, mut cfg) = tiny_qwen3(vocab, false, &Device::Cpu);
        let mut model = CausalLm::from_weights(&weights, "", cfg.clone())?;
        cfg.num_layers = layers;
        model.stack = Stack::Resident(
            (0..layers)
                .map(|_| recorder_layer([4, 2, 16, 64, 96], &Calls::default()))
                .collect::<Result<_>>()?,
        );
        model.layer_devices = vec![Device::Cpu; layers];
        model.cfg = cfg;
        Ok(model)
    }

    /// The row counts each of a Glimmer layer's products was asked for, and the head's.
    pub(crate) fn recorded_rows(calls: &Calls) -> Vec<(&'static str, Vec<usize>)> {
        let calls = std::mem::take(&mut *calls.lock().unwrap());
        ["q", "k", "v", "gate", "o", "mlp_gate", "up", "down", "head"]
            .into_iter()
            .map(|name| {
                let rows = calls.iter().filter(|(n, _)| *n == name);
                (name, rows.map(|(_, rows)| *rows).collect())
            })
            .collect()
    }

    /// Plain decoding and a verified block take the same route: every product, the head
    /// included, is asked for all rows at once, at most eight per launch, in every mode. A
    /// prompt keeps the ordinary products.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn glimmer_continuations_multiply_every_matrix_once_per_eight_rows() -> Result<()> {
        let calls = Calls::default();
        let mut model = glimmer_recorder(&calls, 1)?;
        for mode in GLIMMER_MODES {
            model.glimmer.as_mut().unwrap().1 = mode;
            let mut cache = StepKvCache::growing(&model.kv_layout());
            let mut run = |rows: usize, prefill: bool| -> Result<Vec<usize>> {
                let ids = vec![1; rows];
                let request = StepRequest {
                    prefill,
                    ..StepRequest::all(&ids)
                };
                let out = model.forward_step(&mut cache, request)?;
                assert_eq!(out.logits.dims(), [1, rows, 32]);
                let seen = recorded_rows(&calls);
                for (name, rows) in &seen {
                    assert_eq!(rows, &seen[0].1, "{name}");
                }
                Ok(seen[0].1.clone())
            };
            assert_eq!(run(9, true)?, [9], "{mode:?} prompt");
            assert_eq!(run(1, false)?, [1], "{mode:?} token");
            assert_eq!(run(4, false)?, [4], "{mode:?} block");
            assert_eq!(run(9, false)?, [8, 1], "{mode:?} nine rows");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::glimmer_continuations_multiply_every_matrix_once_per_eight_rows");
        Ok(())
    }

    /// A Glimmer model of `layers` [`recorder_layer`]s and a recorded head.
    pub(crate) fn glimmer_recorder(calls: &Calls, layers: usize) -> Result<CausalLm> {
        let mut model = recorder_target(32, layers)?;
        model.cfg.architecture = Architecture::Glimmer;
        let layer = |_| recorder_layer([4, 2, 16, 64, 96], calls);
        model.stack = Stack::Resident((0..layers).map(layer).collect::<Result<_>>()?);
        model.lm_head = Some(Box::new(LmHead {
            projection: recorder("head", 32, 64, calls)?,
            device: Device::Cpu,
        }));
        let (config, _) = crate::primitives::step_kv_cache::glimmer_int4_fixture();
        model.glimmer = Some((config, GlimmerMode::Bf16));
        Ok(model)
    }

    /// A streamed Glimmer model without layers. Its passes over the layers are counted, and none
    /// computes anything.
    pub(crate) fn streamed_without_layers() -> Result<CausalLm> {
        let mut model = glimmer_recorder(&Calls::default(), 0)?;
        model.cfg.max_position_embeddings = 0; // unlimited
        let file = crate::residency::StreamedWeightsSource::File("no.safetensors".into());
        model.stack = Stack::Sequential(Box::new(LlamaSequentialStack {
            glimmer_qk_unit: None,
            glimmer_lora: Vec::new(),
            shard_plan: file.resolve_shard_plan()?,
            decoder_root: String::new(),
            num_layers: 0,
            weight_dtype: DType::F32,
            dtype: DType::F32,
            format: None,
            quant_mode: QuantizedMode::default(),
            upcast_projections: false,
            device: Device::Cpu,
            window_size: 1.into(),
            observation: Default::default(),
        }));
        Ok(model)
    }

    #[cfg(feature = "cuda")]
    pub(crate) use super::glimmer_lora::attach_random_glimmer_lora;

    /// Let `model` keep its K/V as `mode` does. Its weights stay as they are.
    #[cfg(feature = "cuda")]
    pub(crate) fn set_glimmer_mode(model: &mut CausalLm, mode: GlimmerMode) {
        let config = match mode {
            GlimmerMode::Nvfp4 { .. } => crate::primitives::step_kv_cache::glimmer_nvfp4_config(),
            _ => crate::primitives::step_kv_cache::glimmer_int4_fixture().0,
        };
        model.glimmer = Some((config, mode));
    }

    /// Every sequence of a left-padded wave of ten prefills with the products of its single
    /// request, and attends in every tile and decode step with the bits of that request's
    /// [`CausalLm::forward_step`]. A decode product takes at most eight sequences.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn glimmer_waves_run_each_sequence_like_its_own_request() -> Result<()> {
        use crate::decode::batch::{
            generate_batch, generate_embeds_batch, BatchRequest, EmbedsBatchRequest, LanePrompts,
            PrefilledWave,
        };
        type Seen = std::sync::Arc<std::sync::Mutex<Vec<Vec<Vec<f32>>>>>;
        /// `q`, `k` and `v` copy their input, so that they differ by token. `o` notes what the
        /// layer attended to and returns zeros.
        struct Copy(Option<Seen>, usize);
        impl candle_nn::linear::NativeLinearWeight for Copy {
            fn forward(&self, x: &Tensor, _: Option<&Tensor>) -> candle_core::Result<Tensor> {
                let Some(seen) = &self.0 else {
                    return x.narrow(candle_core::D::Minus1, 0, self.1)?.contiguous();
                };
                let rows = x.to_dtype(DType::F32)?.reshape(((), 64))?.to_vec2()?;
                seen.lock().unwrap().push(rows);
                x.zeros_like()
            }
            fn dense_weight(&self) -> candle_core::Result<Tensor> {
                unreachable!()
            }
            fn format_id(&self) -> &'static str {
                "glimmer-q8-0-w8a16"
            }
            fn resident_bytes(&self) -> u64 {
                0
            }
            fn dims(&self) -> (usize, usize) {
                (self.1, 64)
            }
            fn device(&self) -> &Device {
                &Device::Cpu
            }
        }
        let native = |op: Copy| {
            Projection::from_native(candle_nn::Linear::from_native(
                std::sync::Arc::new(op),
                None,
            ))
        };
        let (calls, seen) = (Calls::default(), Seen::default());
        let mut model = glimmer_recorder(&calls, 1)?;
        // A local layer and a global one, as in the shipped model.
        let schedule = serde_json::json!({
            "sliding_window": 40,
            "layer_types": ["sliding_attention", "full_attention"],
        });
        model.cfg.num_layers = 2;
        model.cfg.max_position_embeddings = 640;
        model.cfg.uniform_sliding = core_llm::model_config::UniformSlidingAttention::from_json(
            &schedule,
            Architecture::Glimmer,
            2,
        )?
        .map(Box::new);
        model.layer_devices = vec![Device::Cpu; 2];
        let layers = (0..2).map(|i| {
            let mut layer = recorder_layer([4, 2, 16, 64, 96], &calls)?;
            let Attention::Gqa(attention) = &mut layer.attn else {
                unreachable!("a grouped-query layer")
            };
            let QkvWeights::Separate(q, Some(kv)) = &mut attention.qkv else {
                unreachable!("separate projections")
            };
            *q = native(Copy(None, 64))?;
            *kv = KvProjection::separate(native(Copy(None, 32))?, native(Copy(None, 32))?);
            attention.o = native(Copy(Some(seen.clone()), 64))?;
            attention.sliding_window = model.cfg.layer_sliding_window(i);
            Ok(layer)
        });
        model.stack = Stack::Resident(layers.collect::<Result<_>>()?);

        // Prompts of 3 to 99 tokens, so padding crosses a key chunk, and one of three tiles,
        // which wraps the local layer's cache. Sequences also retire after different numbers
        // of tokens.
        let requests = (0..10)
            .map(|i| {
                let tokens = if i == 9 { 600 } else { 3 + 12 * i };
                let prompt: Vec<_> = (0..tokens).map(|j| ((7 * j + i) % 32) as i32).collect();
                let ids = Tensor::from_iter(prompt.iter().map(|&id| id as u32), &Device::Cpu)?;
                Ok(EmbedsBatchRequest {
                    request: BatchRequest {
                        prompt_ids: prompt,
                        sampling: Default::default(),
                        seed: Some(1),
                        max_new_tokens: 3 + i % 2,
                        stop_tokens: Vec::new(),
                    },
                    embeds: model.embed(&ids.unsqueeze(0)?)?.squeeze(0)?,
                    block_ids: vec![-1; tokens],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let prefill = |model: &CausalLm, request: &EmbedsBatchRequest| -> Result<_> {
            let mut cache = model.new_static_cache_batched(1, 640)?;
            let prompt = StepRequest::last(&request.request.prompt_ids).as_prefill();
            model.forward_step(&mut cache, prompt)?;
            Ok(cache)
        };
        // The tokens, what each layer attended to in every step, and the head's calls.
        let run = |model: &CausalLm| -> Result<_> {
            // The prefills of the single requests, one after the other.
            for request in &requests {
                prefill(model, request)?;
            }
            let alone = recorded_rows(&calls);
            // A wave runs these tiles in as many passes as the longest prompt has, and each
            // pass takes a layer for every sequence before the next layer.
            let mut tiles = std::mem::take(&mut *seen.lock().unwrap()).into_iter();
            let mut passes = std::collections::BTreeMap::new();
            for (i, request) in requests.iter().enumerate() {
                for pass in 0..request.block_ids.len().div_ceil(GLIMMER_BLOCK) {
                    for layer in 0..2 {
                        passes.insert((pass, layer, i), tiles.next().unwrap());
                    }
                }
            }
            assert!(tiles.next().is_none());
            let attended: Vec<_> = passes.into_values().collect();

            let cancel = crate::decode::CancelFlag::new();
            let ids: Vec<_> = requests.iter().map(|r| r.request.clone()).collect();
            let from_ids = generate_batch(model, &ids, &cancel, &mut |_, _| {})?;
            let by_ids = (
                recorded_rows(&calls),
                std::mem::take(&mut *seen.lock().unwrap()),
            );
            let outputs = generate_embeds_batch(model, &requests, &cancel, &mut |_, _| {})?;
            // The same wave from token ids: every product and all that a layer attends to.
            assert!(from_ids
                .iter()
                .zip(&outputs)
                .all(|(a, b)| a.tokens == b.tokens));
            let by_embeds = recorded_rows(&calls);
            assert_eq!(by_ids.0, by_embeds);
            assert!(by_ids.1 == *seen.lock().unwrap());
            let mut products = by_embeds;
            for ((name, rows), (_, alone)) in products.iter_mut().zip(&alone) {
                let mut prefill: Vec<_> = rows.drain(..alone.len()).collect();
                let mut alone = alone.clone();
                prefill.sort();
                alone.sort();
                assert_eq!(prefill, alone, "{name}");
            }
            let head = products.pop().unwrap().1;
            for (name, mut rows) in products.into_iter().filter(|(_, rows)| !rows.is_empty()) {
                // Each of the two layers multiplies as the head does.
                let mut twice = [&head[..], &head[..]].concat();
                rows.sort();
                twice.sort();
                assert_eq!(rows, twice, "{name}");
            }
            let seen = std::mem::take(&mut *seen.lock().unwrap());
            assert!(seen.starts_with(&attended), "another prefill");
            let seen = seen.concat();
            let mut at = attended.concat().len();
            let mut steps = vec![Vec::new(); 2];
            for step in 1.. {
                let live = |r: &&EmbedsBatchRequest| r.request.max_new_tokens > step;
                let width = requests.iter().filter(live).count();
                if width == 0 {
                    break;
                }
                for layer in &mut steps {
                    layer.push(seen[at..at + width].to_vec());
                    at += width;
                }
            }
            assert_eq!(at, seen.len());
            Ok((outputs, steps, head))
        };
        for mode in GLIMMER_MODES {
            model.glimmer.as_mut().unwrap().1 = mode;
            let (outputs, wave, rows) = run(&model)?;
            // Two steps of ten sequences, then one of the five that remain.
            assert_eq!(rows, [8, 2, 8, 2, 5], "{mode:?}");
            for (i, request) in requests.iter().enumerate() {
                let mut cache = prefill(&model, request)?;
                seen.lock().unwrap().clear();
                let fed = &outputs[i].tokens;
                assert_eq!(fed.len(), request.request.max_new_tokens);
                for (step, token) in fed[..fed.len() - 1].iter().enumerate() {
                    model.forward_step(&mut cache, StepRequest::all(&[*token]))?;
                    let alone = std::mem::take(&mut *seen.lock().unwrap()).concat();
                    assert_eq!(alone.len(), 2);
                    // Even sequences retire before the third step.
                    let row = if step == 2 { i / 2 } else { i };
                    for (layer, want) in alone.iter().enumerate() {
                        assert!(want.iter().any(|v| *v != 0.));
                        let got = &wave[layer][step][row];
                        assert_eq!(got, want, "sequence {i}, layer {layer}, step {step}");
                    }
                }
            }
            calls.lock().unwrap().clear();
        }
        // A sequence canceled during its prefill leaves the next one alone.
        model.glimmer.as_mut().unwrap().1 = GlimmerMode::Bf16;
        let pair: Vec<_> = [9, 4].map(|i| requests[i].request.clone()).into();
        let flags = [(); 2].map(|()| crate::decode::CancelFlag::new());
        let cancel = crate::decode::CancelFlag::new();
        let wave = |lanes: &mut dyn LanePrompts| {
            PrefilledWave::new(&model, &pair, lanes, &flags, &cancel)?.decode(
                &model,
                &flags,
                &cancel,
                &mut |_, _| {},
                &mut [],
            )
        };
        let embed = |i: usize| -> Result<Option<Tensor>> {
            let ids = crate::primitives::input_ids(&pair[i].prompt_ids, &Device::Cpu)?;
            Ok(Some(model.embed(&ids)?))
        };
        let canceled = wave(&mut |i: usize, _: usize| {
            if i == 0 {
                flags[0].cancel();
            }
            embed(i)
        })?;
        let [first, second] = &canceled.outputs[..] else {
            unreachable!("two sequences")
        };
        assert_eq!(first.finish_reason, crate::decode::FinishReason::Cancelled);
        assert!(first.tokens.is_empty());
        assert_eq!(second.tokens.len(), pair[1].max_new_tokens);
        // The canceled one ran no layer to its end. The other prefills 51 rows in both,
        // then takes two steps.
        let (name, rows) = recorded_rows(&calls).remove(5);
        assert_eq!((name, &rows[..]), ("mlp_gate", &[51, 51, 1, 1, 1, 1][..]));
        // Once canceled, it is not asked for another tile.
        let later = wave(&mut |i: usize, _: usize| {
            assert_eq!(i, 1);
            embed(i)
        })?;
        assert_eq!(later.outputs[1].tokens, second.tokens);
        calls.lock().unwrap().clear();
        // So does one that fails in a layer. Its error reaches its own request.
        struct Failing<'a>(&'a dyn Fn(usize) -> Result<Option<Tensor>>, Vec<usize>);
        impl LanePrompts for Failing<'_> {
            fn next_tile(&mut self, i: usize, _: usize) -> Result<Option<Tensor>> {
                let tile = (self.0)(i)?;
                let cut = |t: Tensor| t.narrow(2, 0, if i == 0 { 32 } else { 64 });
                Ok(tile.map(cut).transpose()?)
            }
            fn end(&mut self, i: usize, error: Error) -> Result<()> {
                assert!(!matches!(error, Error::Canceled), "{error}");
                self.1.push(i);
                Ok(())
            }
        }
        let flags = [(); 2].map(|()| crate::decode::CancelFlag::new());
        let mut failing = Failing(&embed, Vec::new());
        let failed = PrefilledWave::new(&model, &pair, &mut failing, &flags, &cancel)?.decode(
            &model,
            &flags,
            &cancel,
            &mut |_, _| {},
            &mut [],
        )?;
        assert_eq!(failing.1, [0]);
        assert!(failed.outputs[0].tokens.is_empty());
        assert_eq!(failed.outputs[1].tokens, canceled.outputs[1].tokens);
        // Without a handler of its own, the error ends the wave.
        let narrow = |i: usize, _: usize| Ok(embed(i)?.map(|t| t.narrow(2, 0, 32)).transpose()?);
        assert!(PrefilledWave::new(&model, &pair, &mut { narrow }, &flags, &cancel).is_err());

        // A sequence must start before the column its token lands in.
        let mut cache = model.new_static_cache_batched(2, 8)?;
        let kv = Tensor::zeros((2, 2, 4, 16), DType::F32, &Device::Cpu)?;
        let kv = kv.to_dtype(model.compute_dtype())?;
        KvCache::update(&mut cache, 0, &kv, &kv)?;
        let ids = Tensor::zeros((2, 1), DType::U32, &Device::Cpu)?;
        let tables = model.rope_tables(&[4, 1], 2, 1)?;
        for pads in [&[0, 4][..], &[0]] {
            let refused = model.decode_logits_left_padded(&ids, &mut cache, &tables, pads);
            let refused = refused.expect_err("refused padding").to_string();
            assert!(refused.contains("a wave step needs"), "{pads:?}: {refused}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::glimmer_waves_run_each_sequence_like_its_own_request");
        Ok(())
    }

    /// An attention launch never serves more than eight queries, nor less than a sequence.
    #[test]
    fn glimmer_attention_launches_share_eight_queries() {
        let sequences = [1, 2, 4, 5, 8, 9].map(glimmer_attention_sequences);
        assert_eq!(sequences, [8, 4, 2, 1, 1, 1]);
    }

    /// A canceled request stops a drafted block inside its layers and takes back every
    /// row. An ordinary token still finishes, as in the other modes.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_canceled_glimmer_block_stops_in_its_layer_and_restores_the_cache() -> Result<()> {
        use crate::decode::cancel::{cancel_scope, CancelFlag};
        let calls = Calls::default();
        let model = glimmer_recorder(&calls, 1)?;
        let mut cache = model.new_static_cache_batched(1, 32)?;
        let prompt = StepRequest {
            prefill: true,
            ..StepRequest::all(&[1; 9])
        };
        model.forward_step(&mut cache, prompt)?;
        recorded_rows(&calls);
        let cancel = CancelFlag::new();
        let scope = cancel_scope(&cancel);
        cancel.cancel();
        let block = model.forward_step(&mut cache, StepRequest::all(&[1; 4]));
        assert!(matches!(block, Err(Error::Canceled)));
        let seen = recorded_rows(&calls);
        assert_eq!((&seen[0], &seen[4]), (&("q", vec![4]), &("o", vec![])));
        assert_eq!(DecodeCache::len(&cache), 9);
        model.forward_step(&mut cache, StepRequest::all(&[1]))?;
        assert_eq!(DecodeCache::len(&cache), 10);
        drop(scope);
        model.forward_step(&mut cache, StepRequest::all(&[1; 4]))?;
        assert_eq!(DecodeCache::len(&cache), 14);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::a_canceled_glimmer_block_stops_in_its_layer_and_restores_the_cache");
        Ok(())
    }

    /// Fixed-order attention gives a query the same bits in a block and in its own
    /// one-token step, over a whole cache and over a wrapped window of any retention.
    #[test]
    fn glimmer_fixed_attention_does_not_depend_on_the_block() -> Result<()> {
        let layer = recorder_layer([4, 2, 16, 64, 96], &Calls::default())?;
        let Attention::Gqa(mut a) = layer.attn else {
            unreachable!("a grouped-query layer")
        };
        let (base, rows, window) = (150, 11, 70);
        let end = base + rows;
        let ramp = |heads: usize, positions: usize, seed: usize| -> Result<Tensor> {
            let n = heads * positions * 16;
            let values = (0..n).map(|i| ((i * seed) % 1009) as f32 / 504.5 - 1.);
            let t = Tensor::from_iter(values, &Device::Cpu)?;
            Ok(t.reshape((1, heads, positions, 16))?
                .to_dtype(DType::BF16)?)
        };
        let q = (ramp(4, rows, 607)? * 3.)?;
        let (k, v) = (ramp(2, end, 211)?, ramp(2, end, 401)?);
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            let values = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        for (sliding, firsts) in [
            (None, &[0][..]),
            (Some(window), &[0, 5, base + 1 - window as usize]),
        ] {
            a.sliding_window = sliding;
            // `held` positions of the cache end at `end`.
            let attend = |q: &Tensor, base: usize, held: std::ops::Range<usize>| {
                let part = |t: &Tensor| t.narrow(2, held.start, held.len());
                let starts = glimmer_attention_starts(base, q.dim(2)?, &Device::Cpu)?;
                a.attend_glimmer_fixed(
                    q,
                    &StoredKv::whole(&part(&k)?, &part(&v)?)?,
                    base,
                    &starts,
                    None,
                )
            };
            for &first in firsts {
                let block = attend(&q, base, first..end)?;
                assert_eq!(block.dims(), q.dims());
                // The same columns in a ring whose oldest one lies in the middle.
                let held = end - first;
                for (at, size) in [(held / 2, held), (held - 3, held + 4)] {
                    let columns = (0..size).map(|row| {
                        let column = (row + size - at) % size;
                        (first + column.min(held - 1)) as u32
                    });
                    let columns = Tensor::from_iter(columns, &Device::Cpu)?;
                    let ring = StoredKv {
                        keys: k.index_select(&columns, 2)?,
                        values: v.index_select(&columns, 2)?,
                        held: HeldColumns { at, len: held },
                    };
                    let starts = glimmer_attention_starts(base, rows, &Device::Cpu)?;
                    let wrapped = a.attend_glimmer_fixed(&q, &ring, base, &starts, None)?;
                    assert_eq!(bits(&wrapped)?, bits(&block)?, "row {at} of {size} first");
                    // The probe's copies, as every step made them before.
                    #[cfg(feature = "model-inference-proof")]
                    {
                        use crate::glimmer_phases as phases;
                        let work = vec![phases::Work::Before; 2];
                        let (copied, clock) = phases::capture_work(&Device::Cpu, work, || {
                            phases::first_token();
                            phases::step_start();
                            let copied = a.attend_glimmer_fixed(&q, &ring, base, &starts, None);
                            phases::step_end(rows, 0);
                            copied
                        });
                        assert_eq!(bits(&copied?)?, bits(&block)?);
                        assert_eq!(clock["steps"][0]["copied_kv"], 1);
                    }
                }
                for row in 0..rows {
                    let at = base + row;
                    let one = attend(&q.narrow(2, row, 1)?, at, 0..at + 1)?;
                    assert_eq!(
                        bits(&block.narrow(2, row, 1)?)?,
                        bits(&one)?,
                        "row {row}, window {sliding:?}, first {first}"
                    );
                }
            }
            if sliding.is_some() {
                // The first query's earliest key is gone.
                assert!(attend(&q, base, base + 2 - window as usize..end).is_err());
            }
        }
        Ok(())
    }

    /// Over a packed global cache, a query of a block, or of a padded wave whose sequences each
    /// wrote their own view, has the bits of its lone one-token step over the decoded BF16 rows.
    #[test]
    fn glimmer_packed_attention_does_not_depend_on_the_block_or_wave() -> Result<()> {
        let layer = recorder_layer([32, 2, 128, 64, 96], &Calls::default())?;
        let Attention::Gqa(a) = layer.attn else {
            unreachable!("a grouped-query layer")
        };
        let (config, layout) = crate::primitives::step_kv_cache::glimmer_int4_fixture();
        let (rows, end, pads) = (11, 90, [0usize, 7]);
        let ramp = |heads: usize, positions: usize, seed: usize| -> Result<Tensor> {
            let values =
                (0..heads * positions * 128).map(|i| (i * seed % 1009) as f32 / 504.5 - 1.);
            let t = Tensor::from_iter(values, &Device::Cpu)?;
            Ok(t.reshape((1, heads, positions, 128))?
                .to_dtype(DType::BF16)?)
        };
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            let values = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        let kv =
            |lane: usize| Ok::<_, Error>((ramp(2, end, 211 + lane)?, ramp(2, end, 401 + lane)?));
        let mut wave = StepKvCache::glimmer_int4_preallocated(config, &layout, 2, end)?;
        for (lane, &pad) in pads.iter().enumerate() {
            let (k, v) = kv(lane)?;
            let own = |t: &Tensor| t.narrow(2, pad, end - rows - pad);
            let mut view = wave.lane(lane, pad)?;
            assert!(view.is_glimmer_int4());
            let written = view.append_glimmer_global(3, &own(&k)?, &own(&v)?)?;
            assert_eq!(written.positions(), end - rows - pad);
            // A prompt's tiles count from the sequence's own first position too.
            let mut own_cache = StepKvCache::glimmer_int4_growing(config, &layout)?;
            let alone = own_cache.append_glimmer_global(3, &own(&k)?, &own(&v)?)?;
            let (tile, expected) = (written.decode_tile(3..40)?, alone.decode_tile(3..40)?);
            assert_eq!(bits(&tile.0)?, bits(&expected.0)?);
            assert_eq!(bits(&tile.1)?, bits(&expected.1)?);
        }
        wave.lanes_written(end - rows)?;
        // The block's rows arrive for both sequences together.
        let (first, second) = (kv(0)?, kv(1)?);
        let block = |a: &Tensor, b: &Tensor| -> Result<Tensor> {
            Ok(Tensor::cat(&[a, b], 0)?.narrow(2, end - rows, rows)?)
        };
        let packed = wave.append_glimmer_global(
            3,
            &block(&first.0, &second.0)?,
            &block(&first.1, &second.1)?,
        )?;
        // Small queries, so that every key keeps a weight.
        let q = (Tensor::cat(&[ramp(32, rows, 607)?, ramp(32, rows, 613)?], 0)? * 0.05)?;
        let base = end - rows;
        let starts = |base, rows| glimmer_attention_starts(base, rows, &Device::Cpu);
        let padding = Tensor::new(&pads.map(|p| p as u32), &Device::Cpu)?;
        let attended =
            a.attend_glimmer_packed(&q, &packed, base, &starts(base, rows)?, Some(&padding))?;
        assert_eq!(attended.dims(), q.dims());
        for (lane, &pad) in pads.iter().enumerate() {
            let (k, v) = kv(lane)?;
            for row in 0..rows {
                let len = base + row + 1 - pad;
                let own = |t: &Tensor| t.narrow(2, pad, len);
                let mut cache = StepKvCache::glimmer_int4_growing(config, &layout)?;
                let alone = cache.append_glimmer_global(3, &own(&k)?, &own(&v)?)?;
                let query = q.narrow(0, lane, 1)?.narrow(2, row, 1)?;
                let start = starts(len - 1, 1)?;
                let one = a.attend_glimmer_packed(&query, &alone, len - 1, &start, None)?;
                let (dense_k, dense_v) = alone.decode_tile(0..len)?;
                let dense = a.attend_glimmer_fixed(
                    &query,
                    &StoredKv::whole(&dense_k, &dense_v)?,
                    len - 1,
                    &start,
                    None,
                )?;
                let got = bits(&attended.narrow(0, lane, 1)?.narrow(2, row, 1)?)?;
                assert_eq!(got, bits(&one)?, "sequence {lane}, row {row}");
                assert_eq!(
                    got,
                    bits(&dense)?,
                    "sequence {lane}, row {row} over BF16 rows"
                );
            }
        }
        // The cache must end at the block's last row.
        let start = starts(base, 1)?;
        let query = q.narrow(2, 0, 1)?;
        assert!(a
            .attend_glimmer_packed(&query, &packed, base, &start, Some(&padding))
            .is_err());
        Ok(())
    }

    /// A continuation over a packed cache takes the fixed-order products and attention, which
    /// refuses a cache that does not end at the block. A prompt takes neither.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn glimmer_packed_layers_continue_in_fixed_order() -> Result<()> {
        let (base, rows, hidden) = (20, 9, 8);
        let calls = Calls::default();
        let layer = recorder_layer([32, 2, 128, hidden, 16], &calls)?;
        let unit = Tensor::ones(hidden, DType::F32, &Device::Cpu)?;
        let (config, layout) = crate::primitives::step_kv_cache::glimmer_int4_fixture();
        let prefix = Tensor::ones((1, 2, base, 128), DType::BF16, &Device::Cpu)?;
        let x = Tensor::ones((1, rows, hidden), DType::BF16, &Device::Cpu)?;
        let starts = glimmer_attention_starts(base, rows, &Device::Cpu)?;
        let run = |step| -> Result<Vec<usize>> {
            let mut cache = StepKvCache::glimmer_int4_growing(config, &layout)?;
            cache.append_glimmer_global(3, &prefix, &prefix)?;
            let mut state = LayerState {
                glimmer_mode: GlimmerMode::Int4 {
                    activation: glimmer::int4::Execution::W4A16,
                    kv: GlimmerKv::Int4,
                },
                cache: Some(&mut cache),
                layer_idx: 3,
                shared_kv: &mut SharedKv::default(),
                formulation: AttnFormulation::Gqa,
                additive_gqa: false,
                step,
                narrowing: MaskNarrowing::Causal,
            };
            layer.forward(&x, &unit, &unit, AttnMask::Causal, &mut state)?;
            let seen = recorded_rows(&calls);
            Ok(seen.into_iter().find(|(name, _)| *name == "o").unwrap().1)
        };
        let fixed = |base| StepAttention::GlimmerFixed {
            base,
            starts: &starts,
            pads: None,
        };
        assert_eq!(run(fixed(base))?, [8, 1]);
        assert_eq!(run(StepAttention::Reference)?, [rows]);
        assert!(run(fixed(base + 1)).is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::glimmer_packed_layers_continue_in_fixed_order");
        Ok(())
    }

    #[test]
    fn glimmer_verification_uses_each_global_prefix_and_final_tile() -> Result<()> {
        let base = 2 * glimmer::int4::KV_TILE - 2;
        let rows = 4;
        for row in 0..rows {
            assert_eq!(
                glimmer_verify_keys(base, rows, base + rows, row, None)?,
                0..base + row + 1,
            );
        }
        assert!(glimmer_verify_keys(base, rows, base + rows - 1, 0, None).is_err());
        assert!(glimmer_verify_keys(base, rows, base + rows, rows, None).is_err());
        assert!(glimmer_verify_keys(usize::MAX, rows, rows, 0, None).is_err());
        Ok(())
    }

    #[test]
    fn glimmer_verification_local_ring_preserves_legal_rows_after_wrap_and_rejection() -> Result<()>
    {
        let window = glimmer::SLIDING_WINDOW;
        let capacity = window - 1 + GLIMMER_BLOCK;
        for base in [
            0,
            159,
            window - 2,
            window,
            capacity - 2,
            capacity + 10,
            3 * capacity,
        ] {
            let rows = 4;
            // Absolute physical first cursor before and after the provisional
            // block, including a prior rejection which advanced the cursor.
            for rejected in [0, 3, GLIMMER_BLOCK - 1] {
                let first_before = (base + rejected).saturating_sub(capacity);
                let end = base + rows;
                let first_after = first_before.max(end.saturating_sub(capacity));
                for row in 0..rows {
                    let keys =
                        glimmer_verify_keys(base, rows, end - first_after, row, Some(window))?;
                    let absolute_end = base + row + 1;
                    assert_eq!(
                        first_after + keys.start,
                        absolute_end.saturating_sub(window)
                    );
                    assert_eq!(first_after + keys.end, absolute_end);
                }
                // Keep the anchor alone and discard the remaining candidates.
                // The physical first cursor stays advanced after rollback, but
                // the next ordinary singleton and a fresh serial cache see the
                // same W legal keys despite their different storage extents.
                let committed = base + 1;
                let next_end = committed + 1;
                let retained_first = first_after.max(next_end.saturating_sub(capacity));
                let fresh_first = next_end.saturating_sub(capacity);
                let retained =
                    glimmer_verify_keys(committed, 1, next_end - retained_first, 0, Some(window))?;
                let fresh =
                    glimmer_verify_keys(committed, 1, next_end - fresh_first, 0, Some(window))?;
                assert_eq!(retained_first + retained.start, fresh_first + fresh.start);
                assert_eq!(retained_first + retained.end, fresh_first + fresh.end);
                assert_eq!(retained.len(), (next_end - retained_first).min(window));
                assert_eq!(fresh.len(), (next_end - fresh_first).min(window));
            }
        }
        assert!(glimmer_verify_keys(window, 4, window + 2, 0, Some(window)).is_err());
        Ok(())
    }

    #[test]
    fn glimmer_opmath_query_scales_after_rms_rounding() -> Result<()> {
        let normalized = Tensor::new(&[1.125f32, -3.25], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let scaled = glimmer_scale_query(&normalized)?;
        assert_eq!(scaled.dtype(), DType::BF16);
        // Rounding the scalar first would instead give [4.375, -12.625].
        assert_eq!(
            scaled.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            [4.34375, -12.5625]
        );
        Ok(())
    }

    #[test]
    fn glimmer_opmath_silu_rounds_before_the_up_product() -> Result<()> {
        let gate = Tensor::new(&[0.75f32, 1.5, -2.], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let up = Tensor::new(&[0.625f32, 0.75, 0.625], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let out = LlamaMlp::gated(Architecture::Glimmer, &gate, &up)?;
        assert_eq!(out.dtype(), DType::BF16);
        // The first product is 0.3203125 with BF16 exp/add/div and
        // 0.318359375 if SiLU remains FP32 through the product.
        assert_eq!(
            out.to_dtype(DType::F32)?.to_vec1::<f32>()?,
            [0.31640625, 0.921875, -0.1484375]
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn assert_moved_embedding_gather(
        embedding: TokenEmbedding,
        ids: &Tensor,
        target: &Device,
        expected: &[f32],
    ) {
        let gathered = embedding.forward(ids, DType::F32, target).unwrap();
        assert!(gathered.device().same_device(target));
        assert_eq!(
            gathered
                .flatten_all()
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            expected
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn dense_embedding_moved_ids_report_the_actual_gather_device() {
        let cuda = crate::device::new_cuda_for_test().expect("CUDA proof requires CUDA device");
        let table = Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &Device::Cpu).unwrap();
        let cpu_ids = Tensor::from_vec(vec![1u32], (1, 1), &Device::Cpu).unwrap();
        let cuda_ids = cpu_ids.to_device(&cuda).unwrap();
        assert_moved_embedding_gather(
            TokenEmbedding::Dense(table.clone()),
            &cuda_ids,
            &cuda,
            &[3., 4.],
        );
        assert_moved_embedding_gather(
            TokenEmbedding::Dense(table.to_device(&cuda).unwrap()),
            &cpu_ids,
            &Device::Cpu,
            &[3., 4.],
        );
        #[cfg(feature = "model-inference-proof")]
        println!("MODEL_INFERENCE_BODY_COMPLETED models::llama::tests::dense_embedding_moved_ids_report_the_actual_gather_device");
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q8_embedding_moved_ids_report_the_actual_gather_device() {
        use crate::primitives::quant::{to_ggml_block_tensor, Q8RowEmbedding};
        use candle_core::quantized::{GgmlDType, QTensor};
        let cuda = crate::device::new_cuda_for_test().expect("CUDA proof requires CUDA device");
        let table = Tensor::from_vec(
            (0..64).map(|i| i as f32 / 64.).collect::<Vec<_>>(),
            (2, 32),
            &Device::Cpu,
        )
        .unwrap();
        let qt = QTensor::quantize(&table, GgmlDType::Q8_0).unwrap();
        let stored = to_ggml_block_tensor(&qt).unwrap();
        let cpu_ids = Tensor::from_vec(vec![1u32], (1, 1), &Device::Cpu).unwrap();
        let cuda_ids = cpu_ids.to_device(&cuda).unwrap();
        let expected = qt
            .dequantize(&Device::Cpu)
            .unwrap()
            .get(1)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (weight_device, ids, target) in [
            (&Device::Cpu, &cuda_ids, &cuda),
            (&cuda, &cpu_ids, &Device::Cpu),
        ] {
            let embedding = TokenEmbedding::Q8 {
                inner: Q8RowEmbedding::from_stored("fixture", &stored, weight_device).unwrap(),
                params: 64,
            };
            assert_moved_embedding_gather(embedding, ids, target, &expected);
        }
        #[cfg(feature = "model-inference-proof")]
        println!("MODEL_INFERENCE_BODY_COMPLETED models::llama::tests::q8_embedding_moved_ids_report_the_actual_gather_device");
    }

    /// sc-24441: a request's record names the attention its cached steps ran — the length-aware
    /// decode attention whenever the model's device positions are active (the static cache that
    /// stages them, and an un-expanded growing cache alike), `gqa` / `expanded` otherwise.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn records_report_the_decode_attention_when_device_positions_run_it() {
        use crate::decode::{generate_step, CancelFlag, GenerationConfig};
        let (weights, cfg) = tiny_qwen3(64, true, &Device::Cpu);
        let mut model = CausalLm::from_weights(&weights, "", cfg).unwrap();
        let config = GenerationConfig {
            max_new_tokens: 6,
            seed: Some(5),
            ..Default::default()
        };
        let attention = |model: &CausalLm| {
            let (_, record) = generate_step(
                model,
                &[1, 7, 3, 42, 9],
                &config,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            record.report(false).attention
        };
        assert!(!model.device_positions(), "off on the CPU by default");
        assert_eq!(attention(&model), "gqa");
        model.set_device_positions(true);
        assert_eq!(attention(&model), "decode_attention");
        model.set_step_kv_cache(KvCacheKind::Growing);
        assert_eq!(attention(&model), "decode_attention");
        model.set_attn_formulation(AttnFormulation::Expanded);
        assert_eq!(
            attention(&model),
            "expanded",
            "the expanded selector keeps sdpa"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::records_report_the_decode_attention_when_device_positions_run_it");
    }

    #[test]
    fn prefill_cancellation_stops_between_resident_decoder_layers() {
        use crate::decode::cancel::{cancel_scope, current_cancel, CancelFlag};
        let (weights, cfg) = tiny_qwen3(32, false, &Device::Cpu);
        let model = CausalLm::from_weights(&weights, "", cfg).unwrap();
        let cancel = CancelFlag::new();
        let _scope = cancel_scope(&cancel);
        let mut visited = Vec::new();
        let result = model.stack.run_range(
            model.loaded_layers(),
            &model.cfg,
            &model.device,
            &model.layer_devices,
            current_cancel().as_ref(),
            |index, _| {
                visited.push(index);
                cancel.cancel();
                Ok(())
            },
        );
        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(visited, vec![0]);

        // Enter through the actual multimodal step prefill with the same canceled scope.
        // No layer may commit a key/value to a newly owned request cache.
        let embeds = Tensor::zeros(
            (1, 2, model.cfg.hidden_size as usize),
            model.compute_dtype(),
            &Device::Cpu,
        )
        .unwrap();
        let mut cache = model.new_step_cache();
        assert!(matches!(
            model.step_prefill_from_embeds(&embeds, &mut cache),
            Err(Error::Canceled)
        ));
        assert_eq!(DecodeCache::len(&cache), 0);
        assert!(cache.layer_kv(0).unwrap().is_none());
        drop(_scope);
        assert!(current_cancel().is_none());
    }

    /// A tiny `Qwen3ForCausalLM` (the Qwen3-8B block shape: explicit head_dim, per-head q/k
    /// RMSNorm, GQA) with `vocab` rows, deterministic weights on `device` (sc-24140).
    pub(crate) fn tiny_qwen3(vocab: usize, tie: bool, device: &Device) -> (Weights, ModelConfig) {
        const HIDDEN: usize = 64;
        const INTER: usize = 96;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 16;
        const LAYERS: usize = 2;
        let cfg = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "hidden_size": HIDDEN, "intermediate_size": INTER, "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
            "vocab_size": vocab, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0,
            "max_position_embeddings": 128, "tie_word_embeddings": tie
        });
        let mut state = 0x5c24_1400u64 + vocab as u64;
        let mut rand = |dims: &[usize], scale: f32| -> Tensor {
            let n: usize = dims.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
                })
                .collect();
            Tensor::from_vec(data, dims, device).unwrap()
        };
        let mut w = std::collections::HashMap::new();
        w.insert(
            "model.embed_tokens.weight".to_string(),
            rand(&[vocab, HIDDEN], 1.0),
        );
        w.insert(
            "model.norm.weight".to_string(),
            (rand(&[HIDDEN], 0.1) + 1.0).unwrap(),
        );
        if !tie {
            w.insert("lm_head.weight".to_string(), rand(&[vocab, HIDDEN], 0.2));
        }
        let (qd, kvd) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        for i in 0..LAYERS {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            for key in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                w.insert(p(key), (rand(&[HIDDEN], 0.1) + 1.0).unwrap());
            }
            for key in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                w.insert(p(key), (rand(&[HEAD_DIM], 0.1) + 1.0).unwrap());
            }
            w.insert(p("self_attn.q_proj.weight"), rand(&[qd, HIDDEN], 0.2));
            w.insert(p("self_attn.k_proj.weight"), rand(&[kvd, HIDDEN], 0.2));
            w.insert(p("self_attn.v_proj.weight"), rand(&[kvd, HIDDEN], 0.2));
            w.insert(p("self_attn.o_proj.weight"), rand(&[HIDDEN, qd], 0.2));
            w.insert(p("mlp.gate_proj.weight"), rand(&[INTER, HIDDEN], 0.2));
            w.insert(p("mlp.up_proj.weight"), rand(&[INTER, HIDDEN], 0.2));
            w.insert(p("mlp.down_proj.weight"), rand(&[HIDDEN, INTER], 0.2));
        }
        (
            Weights::from_map(w, device.clone()),
            ModelConfig::from_json(&cfg).unwrap(),
        )
    }

    /// sc-19373: `decode_logits_masked_gqa` over a static cache computes the same batched masked
    /// forward as `decode_logits_masked` over the growing cache (a batch of two with one row
    /// restricted to a suffix of the columns, as classifier-free guidance runs it) — to reduction
    /// order — while a decode step copies no cached K/V: no `cat`, no `repeat_kv`, no transposed-key
    /// copy, with the step's mask a narrowed view of a preallocated one.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn masked_gqa_matches_the_expanded_masked_forward_without_copying_kv() {
        use crate::primitives::kv_cache::{kv_materialize_count, StaticKvCache};
        let (w, cfg) = tiny_qwen3(40, false, &Device::Cpu);
        let model = CausalLm::from_weights_format(&w, "", cfg, None).unwrap();
        let c = model.config().clone();
        let dt = model.compute_dtype();
        let cap = 16usize;
        let mut growing = model.new_cache();
        let mut fixed = StaticKvCache::new(
            c.num_layers,
            2,
            c.num_kv_heads as usize,
            c.head_dim as usize,
            cap,
            dt,
            &Device::Cpu,
        )
        .unwrap();
        let blocked = 2usize; // row 1 attends only columns >= 2
        let mask_for = |start: usize, n: usize| -> Tensor {
            let keys = start + n;
            let mut m = vec![-1e30f32; 2 * n * keys];
            for q in 0..n {
                for k in 0..=start + q {
                    m[q * keys + k] = 0.0;
                    if k >= blocked {
                        m[(n + q) * keys + k] = 0.0;
                    }
                }
            }
            Tensor::from_vec(m, (2, 1, n, keys), &Device::Cpu).unwrap()
        };
        let mut step_mask = vec![0f32; 2 * cap];
        step_mask[cap..cap + blocked].fill(-1e30);
        let step_mask = Tensor::from_vec(step_mask, (2, 1, 1, cap), &Device::Cpu).unwrap();
        let forward = |tokens: &[u32], start: usize| {
            let n = tokens.len();
            let ids: Vec<u32> = tokens.iter().chain(tokens).copied().collect();
            let ids = Tensor::from_vec(ids, (2, n), &Device::Cpu).unwrap();
            let mut pos: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
            pos.extend((start..start + n).map(|p| p.saturating_sub(blocked) as i32));
            (ids, model.rope_tables(&pos, 2, n as i32).unwrap())
        };
        // Prefill 5 columns, then 4 single-token decode steps.
        let mut start = 0usize;
        for (i, tokens) in [&[3u32, 9, 1, 7, 12][..], &[5], &[8], &[2], &[30]]
            .into_iter()
            .enumerate()
        {
            let n = tokens.len();
            let (ids, tables) = forward(tokens, start);
            let want = model
                .decode_logits_masked(&ids, &mut growing, &tables, &mask_for(start, n))
                .unwrap();
            let mask = if n == 1 {
                step_mask.narrow(3, 0, start + 1).unwrap()
            } else {
                mask_for(start, n)
            };
            let before = kv_materialize_count();
            let got = model
                .decode_logits_masked_gqa(&ids, &mut fixed, &tables, &mask)
                .unwrap();
            if i > 0 {
                assert_eq!(
                    kv_materialize_count(),
                    before,
                    "step {i}: the masked GQA decode step copied cached K/V"
                );
            }
            let diff = (got - &want)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(diff <= 1e-5, "step {i}: max|delta| = {diff}");
            start += n;
        }
        assert_eq!(fixed.offset(), 9);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::masked_gqa_matches_the_expanded_masked_forward_without_copying_kv");
    }

    /// sc-24140: the llama-family load census names every projection's kind — the 7 attention/MLP
    /// projections per layer plus the LM head — and every other resident tensor; a dense tied head
    /// is the embedding and is counted once. GGML Q8 quantizes the layer projections and keeps the
    /// head dense, exactly as `from_weights_with` always did.
    #[test]
    fn weight_census_counts_projections_by_kind_and_every_other_tensor() {
        let (w, cfg) = tiny_qwen3(40, false, &Device::Cpu);
        let layers = cfg.num_layers as u64;
        let dense = CausalLm::from_weights_format(&w, "", cfg.clone(), None).unwrap();
        let census = dense.weight_census();
        let untied = census;
        assert_eq!(census.projections.dense.count, 7 * layers + 1);
        assert_eq!(census.projections.total().count, 7 * layers + 1);
        // embed + final norm + (2 layer norms + q/k norm) per layer.
        assert_eq!(census.other.count, 2 + 4 * layers);
        let total = census.total();
        assert_eq!(total.unmeasured, 0);
        assert_eq!(total.resident_bytes, total.params * 4, "f32 on CPU");
        let head_params = (cfg.vocab_size * cfg.hidden_size) as u64;
        assert!(
            census.other.params >= head_params,
            "the embedding is resident"
        );

        let q8 = ProjectionFormat::from(QuantSpec::q8());
        let quantized = CausalLm::from_weights_format(&w, "", cfg.clone(), Some(&q8)).unwrap();
        assert!(quantized.is_quantized());
        let census = quantized.weight_census();
        assert_eq!(census.projections.ggml.count, 7 * layers);
        assert_eq!(
            census.projections.dense.count, 1,
            "GGML keeps the head dense"
        );
        assert_eq!(census.projections.dense.params, head_params);
        // `from_weights_with` is the same load.
        let with = CausalLm::from_weights_with(&w, "", cfg, Some(QuantSpec::q8())).unwrap();
        assert_eq!(with.weight_census(), census);

        let (w, cfg) = tiny_qwen3(40, true, &Device::Cpu);
        let tied = CausalLm::from_weights_format(&w, "", cfg.clone(), None)
            .unwrap()
            .weight_census();
        assert_eq!(
            tied.other.count,
            1 + 4 * layers,
            "a dense tied head is the embedding"
        );
        assert_eq!(tied.projections.dense.count, 7 * layers + 1);
        assert_eq!(
            tied.total().params + head_params,
            untied.total().params,
            "the tied head's storage is counted once"
        );
    }

    /// sc-24140 (epic AT2 / E0): an NVFP4 load of the llama family stores every attention and MLP
    /// projection **and the LM head** as NVFP4 through the shared loader, keeps a projection whose
    /// shape the FP4 GEMM cannot serve (a 40-row head: `N % 16 != 0`) dense — visible under
    /// `dense` in the census, never under `nvfp4` — refuses to repack an MLX affine triple, and
    /// the decoder's logits track the dense model's.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn nvfp4_format_loads_every_eligible_projection_and_the_head_as_nvfp4() {
        use crate::primitives::projection::ProjectionKind;
        let Ok(device) = crate::device::new_cuda_for_test() else {
            candle_quant_kernels::skip_without_sm120("no CUDA device");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/llama.rs:3261 (nvfp4_format_loads_every_eligible_projection_and_the_head_as_nvfp4): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let Ok(format) = ProjectionFormat::nvfp4(&device) else {
            candle_quant_kernels::skip_without_sm120("CUDA device below the NVFP4 floor");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/llama.rs:3265 (nvfp4_format_loads_every_eligible_projection_and_the_head_as_nvfp4): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let (w, cfg) = tiny_qwen3(64, false, &device);
        let layers = cfg.num_layers as u64;
        let dense = CausalLm::from_weights_format(&w, "", cfg.clone(), None).unwrap();
        let nvfp4 = CausalLm::from_weights_format(&w, "", cfg.clone(), Some(&format)).unwrap();
        assert!(nvfp4.is_quantized());
        assert_eq!(
            nvfp4
                .lm_head
                .as_deref()
                .expect("full load has lm_head")
                .projection
                .kind(),
            ProjectionKind::Nvfp4
        );
        let census = nvfp4.weight_census();
        assert_eq!(census.projections.nvfp4.count, 7 * layers + 1);
        assert_eq!(census.projections.dense.count, 0);
        assert_eq!(census.projections.ggml.count, 0);
        let bits = census.projections.nvfp4.bits_per_param().unwrap();
        assert!(
            bits < 8.0,
            "NVFP4 projections are ~4.5 bits/param, got {bits}"
        );

        let prompt = [1i32, 5, 9, 2, 33, 17];
        let ids = crate::primitives::input_ids(&prompt, &device).unwrap();
        let row = |m: &CausalLm| -> Vec<f32> {
            let mut cache = m.new_cache();
            m.decode_logits(&ids, &mut cache, 0)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let (want, got) = (row(&dense), row(&nvfp4));
        assert!(got.iter().all(|v| v.is_finite()));
        let dot: f64 = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum();
        let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let cosine = dot / (norm(&got) * norm(&want)).max(1e-30);
        let err: f64 = got
            .iter()
            .zip(&want)
            .map(|(a, b)| ((*a - *b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel = err / norm(&want).max(1e-30);
        eprintln!("[llama nvfp4] logits vs dense: cosine {cosine:.4}, rel-RMS {rel:.4}");
        // The W4A4 error of a tiny random model through two layers and a quantized head: measured
        // cosine 0.950 / rel-RMS 0.360 on sm_120 (the qwen3_5 twin: 0.961 / 0.290). Cosine is
        // scale-invariant; the relative RMS also pins the magnitude (a head mis-scaled by 2 reads
        // ~0.8).
        assert!(
            cosine > 0.9,
            "NVFP4 logits diverged from dense: cosine {cosine}"
        );
        assert!(rel < 0.5, "NVFP4 logits must track dense: rel-RMS {rel}");

        // A 40-row head cannot be served by the FP4 GEMM: it stays dense and says so.
        let (w, cfg) = tiny_qwen3(40, false, &device);
        let odd = CausalLm::from_weights_format(&w, "", cfg.clone(), Some(&format)).unwrap();
        assert_eq!(
            odd.lm_head
                .as_deref()
                .expect("full load has lm_head")
                .projection
                .kind(),
            ProjectionKind::Dense
        );
        let census = odd.weight_census();
        assert_eq!(census.projections.nvfp4.count, 7 * layers);
        assert_eq!(census.projections.dense.count, 1);
        assert_eq!(
            census.projections.dense.params,
            (cfg.vocab_size * cfg.hidden_size) as u64
        );

        // An MLX affine triple is already quantized: NVFP4 refuses it by name.
        let mut packed: std::collections::HashMap<String, Tensor> = w
            .keys()
            .map(|k| (k.to_string(), w.require(k).unwrap().clone()))
            .collect();
        let stem = "model.layers.0.mlp.up_proj";
        packed.insert(
            format!("{stem}.weight"),
            Tensor::zeros((96, 16), DType::U32, &device).unwrap(),
        );
        packed.insert(
            format!("{stem}.scales"),
            Tensor::zeros((96, 1), DType::BF16, &device).unwrap(),
        );
        packed.insert(
            format!("{stem}.biases"),
            Tensor::zeros((96, 1), DType::BF16, &device).unwrap(),
        );
        match CausalLm::from_weights_format(
            &Weights::from_map(packed, device.clone()),
            "",
            cfg,
            Some(&format),
        ) {
            Err(Error::Unsupported(msg)) => {
                assert!(msg.starts_with("nvfp4: "), "{msg}");
                assert!(msg.contains(stem), "names the projection: {msg}");
                // One sentence: a line continuation that lost its `\` leaves a run of spaces.
                assert!(!msg.contains("  "), "{msg:?}");
            }
            Err(other) => panic!("expected the typed refusal, got {other}"),
            Ok(_) => panic!("an MLX affine triple loaded under NVFP4"),
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::nvfp4_format_loads_every_eligible_projection_and_the_head_as_nvfp4");
    }

    /// A tiny `Phi3ForCausalLM` (fused `qkv_proj` / `gate_up_proj`) 256 wide, so Q4_K can quantize
    /// every projection, with f32 weights on the host.
    fn tiny_phi3() -> (Weights, ModelConfig) {
        const HIDDEN: usize = 256;
        const INTER: usize = 256;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 64;
        const VOCAB: usize = 48;
        let cfg = serde_json::json!({
            "architectures": ["Phi3ForCausalLM"], "model_type": "phi3",
            "hidden_size": HIDDEN, "intermediate_size": INTER, "num_hidden_layers": 2,
            "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "vocab_size": VOCAB,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 128,
            "tie_word_embeddings": false
        });
        let mut rng = crate::primitives::SplitMix64::new(0x9_4133);
        let mut rand = |dims: &[usize]| -> Tensor {
            use crate::primitives::TokenRng;
            let n: usize = dims.iter().product();
            let data: Vec<f32> = (0..n).map(|_| rng.next_f32() - 0.5).collect();
            Tensor::from_vec(data, dims, &Device::Cpu).unwrap()
        };
        let (qd, kvd) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        let mut w = std::collections::HashMap::new();
        w.insert("model.embed_tokens.weight".into(), rand(&[VOCAB, HIDDEN]));
        w.insert(
            "model.norm.weight".into(),
            Tensor::ones(HIDDEN, DType::F32, &Device::Cpu).unwrap(),
        );
        w.insert("lm_head.weight".into(), rand(&[VOCAB, HIDDEN]));
        for i in 0..2 {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            for key in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                w.insert(
                    p(key),
                    Tensor::ones(HIDDEN, DType::F32, &Device::Cpu).unwrap(),
                );
            }
            w.insert(
                p("self_attn.qkv_proj.weight"),
                rand(&[qd + 2 * kvd, HIDDEN]),
            );
            w.insert(p("self_attn.o_proj.weight"), rand(&[HIDDEN, qd]));
            w.insert(p("mlp.gate_up_proj.weight"), rand(&[2 * INTER, HIDDEN]));
            w.insert(p("mlp.down_proj.weight"), rand(&[HIDDEN, INTER]));
        }
        (
            Weights::from_map(w, Device::Cpu),
            ModelConfig::from_json(&cfg).unwrap(),
        )
    }

    /// sc-24140 review: Phi-3's fused `qkv_proj` / `gate_up_proj` are split into narrowed views
    /// before they are quantized, and on a host device (f32 compute) those views reach the GGML
    /// quantizer as they are. Candle's quantizer reads a source's storage from its start, so each
    /// part must be compacted first or k / v / up would be quantized from q's / gate's rows (a
    /// size-check panic in a debug build, silently wrong weights in a release one). Every part's
    /// Q8_0 and Q4_K projection tracks its dense twin on the same input.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn ggml_quantizes_each_fused_part_from_its_own_rows() {
        let (w, cfg) = tiny_phi3();
        let dense = CausalLm::from_weights_format(&w, "", cfg.clone(), None).unwrap();
        let x = {
            let data: Vec<f32> = (0..3 * 256)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            Tensor::from_vec(data, (3, 256), &Device::Cpu).unwrap()
        };
        let parts = |m: &CausalLm| -> Vec<Tensor> {
            let mut out = Vec::new();
            for layer in m.stack.resident_layers().expect("resident test stack") {
                let Attention::Gqa(a) = &layer.attn else {
                    panic!("GQA")
                };
                let QkvWeights::Separate(q, Some(kv)) = &a.qkv else {
                    panic!("expected split QKV");
                };
                let Ffn::Dense(mlp) = &layer.ffn else {
                    panic!("dense MLP")
                };
                let GateUp::Separate(gate, up) = &mlp.gate_up else {
                    panic!("expected split MLP");
                };
                for p in [q, kv.key(), kv.value().unwrap(), gate, up] {
                    out.push(p.forward(&x).unwrap());
                }
            }
            out
        };
        let want = parts(&dense);
        for (quant, tolerance) in [(QuantSpec::q8(), 0.02f32), (QuantSpec::q4(), 0.1)] {
            let format = ProjectionFormat::from(quant);
            let model = CausalLm::from_weights_format(&w, "", cfg.clone(), Some(&format)).unwrap();
            assert_eq!(model.weight_census().projections.ggml.count, 2 * 7);
            for (i, (got, want)) in parts(&model).iter().zip(&want).enumerate() {
                let err = (got - want)
                    .unwrap()
                    .sqr()
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
                    .sqrt();
                let norm = want
                    .sqr()
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
                    .sqrt();
                assert!(
                    err / norm < tolerance,
                    "{quant:?} part {i} (layer {}, {}): relative error {}",
                    i / 5,
                    ["q", "k", "v", "gate", "up"][i % 5],
                    err / norm
                );
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::ggml_quantizes_each_fused_part_from_its_own_rows");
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
    fn shard_split_is_contiguous_and_balanced() {
        // 28 layers across 2 shards: a clean 14 / 14 split, monotonic, last layer on the last shard.
        let s = |i| shard_for_layer(i, 2, 28);
        assert_eq!(
            (0..28)
                .map(s)
                .collect::<Vec<_>>()
                .iter()
                .filter(|&&x| x == 0)
                .count(),
            14
        );
        assert_eq!(s(0), 0);
        assert_eq!(s(13), 0);
        assert_eq!(s(14), 1);
        assert_eq!(s(27), 1);
        // Monotonic non-decreasing (contiguous blocks, never interleaved).
        assert!((1..28).all(|i| s(i) >= s(i - 1)));
        // Uneven split (3 shards, 10 layers) still lands every layer in range and the last on shard 2.
        assert!((0..10).all(|i| shard_for_layer(i, 3, 10) < 3));
        assert_eq!(shard_for_layer(9, 3, 10), 2);
    }

    #[test]
    fn shard_plan_places_embeddings_layers_and_head() {
        let devs = [Device::Cpu, Device::Cpu];
        let plan = shard_plan(&devs, 28);
        // Pure routing check: every key resolves without panicking, layer keys parse the index.
        assert!(plan("model.embed_tokens.weight").is_cpu());
        assert!(plan("model.layers.0.self_attn.q_proj.weight").is_cpu());
        assert!(plan("model.layers.27.mlp.gate_proj.weight").is_cpu());
        assert!(plan("model.norm.weight").is_cpu());
        assert!(plan("lm_head.weight").is_cpu());
    }

    /// **sc-7477 per-step decode phase decomposition.** Reconstructs **one** decode step for both the
    /// continuous `Throughput` path ([`CausalLm::decode_logits_per_seq`]) and the `generate_batch`
    /// decode path ([`CausalLm::decode_logits_masked`]) at batch `N`, over a uniform cached context of
    /// length `L`, and sync-brackets every phase — embed, RoPE-table build, the per-step index/mask
    /// **build**, and per layer: input-norm, q/k/v projection, the attention core (scatter-write +
    /// gather + varlen kernel for continuous; cache-cat + masked SDPA for the batch path), o-projection,
    /// MLP — plus the final norm + lm_head. The non-attention phases are the **same batched ops on the
    /// same shapes** in both paths, so the per-step gap must live in the attention core + the index/mask
    /// build; this attributes it, and the `attention / total` ratio per model explains the
    /// SmolLM2-vs-Qwen3 asymmetry.
    ///
    /// Calls the **real** layer methods (`project`/`output`/`combine_ffn`/`scatter_write`/`gather`/the
    /// varlen kernel / `sdpa`) in the real forwards' order, so the breakdown does not drift from the
    /// production path. Each phase is `synchronize()`-bracketed, so the columns are
    /// launch-latency-attributed and the *sum* over-counts the real pipelined step (the realized
    /// end-to-end throughput is `attention_bottleneck_bound`); the cross-path *comparison* is the signal.
    /// Needs `--features flash-attn` + CUDA + `CANDLE_LLM_TEST_MODEL` / `CANDLE_LLM_QWEN3_MODEL`.
    #[cfg(feature = "flash-attn")]
    #[test]
    #[ignore = "sc-7477 phase bench; needs CUDA + CANDLE_LLM_TEST_MODEL / CANDLE_LLM_QWEN3_MODEL"]
    fn decode_step_phase_breakdown_on_cuda() {
        use crate::config::ModelConfig;
        use crate::primitives::attention::{repeat_kv, sdpa, try_flash_attn_varlen};
        use crate::primitives::kv_cache::KvCache;
        use crate::primitives::{BlockPool, PagedKvCache, Weights};
        use std::time::Instant;

        let device = match crate::device::new_cuda_for_test() {
            Ok(d) => d,
            Err(_) => {
                eprintln!("skip: no CUDA device");
                #[cfg(feature = "model-inference-proof")]
                crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/llama.rs:3565 (decode_step_phase_breakdown_on_cuda): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
                return;
            }
        };
        const N: usize = 16; // occupancy where the gap is largest
        const L: usize = 60; // prior cached length (uniform); the step attends L+1
        let iters = 30usize;
        let warmup = 8usize;

        for env in ["CANDLE_LLM_TEST_MODEL", "CANDLE_LLM_QWEN3_MODEL"] {
            let Ok(dir) = std::env::var(env) else {
                eprintln!("skip {env}: unset");
                #[cfg(feature = "model-inference-proof")]
                crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/llama.rs:3576 (decode_step_phase_breakdown_on_cuda): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
                continue;
            };
            if dir.is_empty() {
                eprintln!("skip {env}: empty");
                #[cfg(feature = "model-inference-proof")]
                crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/llama.rs:3580 (decode_step_phase_breakdown_on_cuda): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
                continue;
            }
            let cfg = ModelConfig::from_dir(&dir).unwrap();
            let model = CausalLm::from_weights(&Weights::from_dir(&dir, &device).unwrap(), "", cfg)
                .unwrap();
            let dt = model.dtype;
            let nkv = model.cfg.num_kv_heads as usize;
            let hd = model.cfg.head_dim as usize;
            let nl = model.cfg.num_layers;
            println!(
                "\n[{env}] N={N} L={L} (attends {}), layers={nl}, H={} KVH={nkv} D={hd}, dtype={dt:?}",
                L + 1,
                model.cfg.num_heads
            );

            // Bounded bf16/f16 dummy of arbitrary shape (values irrelevant to kernel timing).
            let mk = |dims: &[usize], phase: f64| -> Tensor {
                let n: usize = dims.iter().product();
                Tensor::arange(0f32, n as f32, &device)
                    .unwrap()
                    .reshape(dims)
                    .unwrap()
                    .affine(0.013, phase)
                    .unwrap()
                    .cos()
                    .unwrap()
                    .to_dtype(dt)
                    .unwrap()
            };

            let ids = Tensor::from_vec(vec![5u32; N], (N, 1), &device).unwrap();
            let positions: Vec<i32> = (0..N).map(|_| L as i32).collect();
            let us = |s: f64| s / iters as f64 * 1e6;
            let sync = || device.synchronize().unwrap();

            // ===================== Continuous Throughput path =====================
            // N paged caches over one pool, prefilled to L, with this step's +1 token reserved so the
            // gather index spans L+1 per sequence. State is held fixed across iters (re-scatter to the
            // same slots, re-gather the same index) so every iter measures the step at the same L.
            let pool = BlockPool::new(16);
            let mut pcaches: Vec<PagedKvCache> = (0..N)
                .map(|_| PagedKvCache::with_pool(pool.clone(), nl))
                .collect();
            for c in pcaches.iter_mut() {
                for layer in 0..nl {
                    c.update(
                        layer,
                        &mk(&[1, nkv, L, hd], 0.1),
                        &mk(&[1, nkv, L, hd], 0.2),
                    )
                    .unwrap();
                }
            }
            for c in pcaches.iter_mut() {
                c.reserve_step(1).unwrap();
            }

            let (mut c_embed, mut c_rope, mut c_build, mut c_iln, mut c_proj) =
                (0f64, 0f64, 0f64, 0f64, 0f64);
            let (mut c_write, mut c_gather, mut c_kernel, mut c_oproj, mut c_mlp, mut c_head) =
                (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            // Sub-task 4: split build into host-loop (Vec construction) vs from_vec (H2D copy).
            let (mut c_build_host, mut c_build_copy) = (0f64, 0f64);

            {
                let crefs: Vec<&mut PagedKvCache> = pcaches.iter_mut().collect();
                for it in 0..(warmup + iters) {
                    let rec = it >= warmup;

                    sync();
                    let t = Instant::now();
                    let mut h = model.embed(&ids).unwrap();
                    sync();
                    let t_e = Instant::now();
                    let tables = model.rope_tables(&positions, N as i32, 1).unwrap();
                    let (cos, sin) = tables.uniform();
                    sync();
                    let t_r = Instant::now();

                    // build: the per-step gather + fused-write index (host loops + H2D copies).
                    let cols = nkv * hd;
                    let mut index: Vec<u32> = Vec::new();
                    let mut wslots: Vec<u32> = Vec::new();
                    let mut cu_k = vec![0u32];
                    let mut acc = 0u32;
                    let mut max_k = 0usize;
                    for c in crefs.iter() {
                        let ts = c.token_slots();
                        index.extend_from_slice(ts);
                        acc += ts.len() as u32;
                        cu_k.push(acc);
                        max_k = max_k.max(ts.len());
                        for &slot in c.new_token_slots() {
                            for _ in 0..cols {
                                wslots.push(slot);
                            }
                        }
                    }
                    let total_new = wslots.len() / cols;
                    let t_bh = Instant::now(); // host loops done; below is the H2D copy
                    let index = Tensor::from_vec(index, (acc as usize,), &device).unwrap();
                    let write_index =
                        Tensor::from_vec(wslots, (total_new, nkv, hd), &device).unwrap();
                    sync();
                    let t_b = Instant::now();

                    for (li, layer) in model
                        .stack
                        .resident_layers()
                        .expect("resident test stack")
                        .iter()
                        .enumerate()
                    {
                        let a = match &layer.attn {
                            Attention::Gqa(a) => a,
                            Attention::Mla(_) => unreachable!("test models are GQA"),
                        };
                        sync();
                        let l0 = Instant::now();
                        let xn = rms_norm(&h, &layer.input_ln, layer.eps).unwrap();
                        sync();
                        let l1 = Instant::now();
                        let (q, k, v) = a.project(&xn, cos, sin).unwrap();
                        sync();
                        let l2 = Instant::now();
                        let k_tm = k
                            .transpose(1, 2)
                            .unwrap()
                            .contiguous()
                            .unwrap()
                            .reshape((total_new, nkv, hd))
                            .unwrap();
                        let v_tm = v
                            .transpose(1, 2)
                            .unwrap()
                            .contiguous()
                            .unwrap()
                            .reshape((total_new, nkv, hd))
                            .unwrap();
                        crefs[0]
                            .pool()
                            .borrow()
                            .scatter_write(li, &write_index, &k_tm, &v_tm)
                            .unwrap();
                        sync();
                        let l3 = Instant::now();
                        let (k_rag, v_rag) = crefs[0].pool().borrow().gather(li, &index).unwrap();
                        sync();
                        let l4 = Instant::now();
                        let out = try_flash_attn_varlen(
                            &q, &k_rag, &v_rag, &cu_k, max_k, a.scale, a.softcap,
                        )
                        .unwrap()
                        .expect("varlen-eligible");
                        sync();
                        let l5 = Instant::now();
                        let attn = a.output(&xn, &out).unwrap();
                        sync();
                        let l6 = Instant::now();
                        h = layer.combine_ffn(&h, &attn).unwrap();
                        sync();
                        let l7 = Instant::now();
                        if rec {
                            c_iln += (l1 - l0).as_secs_f64();
                            c_proj += (l2 - l1).as_secs_f64();
                            c_write += (l3 - l2).as_secs_f64();
                            c_gather += (l4 - l3).as_secs_f64();
                            c_kernel += (l5 - l4).as_secs_f64();
                            c_oproj += (l6 - l5).as_secs_f64();
                            c_mlp += (l7 - l6).as_secs_f64();
                        }
                    }
                    // The norm + lm_head phase (head) is measured cleanly in the standalone block below.
                    let last = h.narrow(1, 0, 1).unwrap().contiguous().unwrap();
                    let _logits = model.project_logits(&last).unwrap();
                    sync();
                    if rec {
                        c_embed += (t_e - t).as_secs_f64();
                        c_rope += (t_r - t_e).as_secs_f64();
                        c_build += (t_b - t_r).as_secs_f64();
                        c_build_host += (t_bh - t_r).as_secs_f64();
                        c_build_copy += (t_b - t_bh).as_secs_f64();
                    }
                }
            }

            // Norm + lm_head on a [N,1,hidden] hidden state (identical in both paths).
            {
                let hh = mk(&[N, 1, model.cfg.hidden_size as usize], 0.3);
                for it in 0..(warmup + iters) {
                    sync();
                    let t = Instant::now();
                    let _ = model.project_logits(&hh).unwrap();
                    sync();
                    if it >= warmup {
                        c_head += t.elapsed().as_secs_f64();
                    }
                }
            }

            let c_attn = c_build + c_write + c_gather + c_kernel;
            let c_total = c_embed
                + c_rope
                + c_build
                + c_iln
                + c_proj
                + c_write
                + c_gather
                + c_kernel
                + c_oproj
                + c_mlp
                + c_head;
            println!("  -- continuous Throughput per-step (sync-bracketed, sum over {nl} layers):");
            println!(
                "     embed {:6.1} | rope {:6.1} | build {:6.1} (host {:5.1}+copy {:5.1}) | \
                 iln {:6.1} | qkv-proj {:7.1} | write {:6.1} | gather {:6.1} | kernel {:7.1} | \
                 o-proj {:7.1} | mlp {:8.1} | norm+head {:6.1} | TOTAL {:8.1} us",
                us(c_embed),
                us(c_rope),
                us(c_build),
                us(c_build_host),
                us(c_build_copy),
                us(c_iln),
                us(c_proj),
                us(c_write),
                us(c_gather),
                us(c_kernel),
                us(c_oproj),
                us(c_mlp),
                us(c_head),
                us(c_total),
            );
            println!(
                "     attention (build+write+gather+kernel) {:7.1} us = {:.0}% of step",
                us(c_attn),
                100.0 * c_attn / c_total
            );

            // ===================== generate_batch decode path =====================
            // One dense [N,nkv,L,hd] cached K/V per layer (reused), catted with the step's new token
            // and attended by one masked SDPA — exactly decode_logits_masked's per-step attention.
            let k_cached = mk(&[N, nkv, L, hd], 0.4);
            let v_cached = mk(&[N, nkv, L, hd], 0.5);
            let (mut b_embed, mut b_rope, mut b_build, mut b_iln, mut b_proj) =
                (0f64, 0f64, 0f64, 0f64, 0f64);
            let (mut b_cat, mut b_kernel, mut b_oproj, mut b_mlp) = (0f64, 0f64, 0f64, 0f64);
            for it in 0..(warmup + iters) {
                let rec = it >= warmup;
                sync();
                let t = Instant::now();
                let mut h = model.embed(&ids).unwrap();
                sync();
                let t_e = Instant::now();
                let tables = model.rope_tables(&positions, N as i32, 1).unwrap();
                let (cos, sin) = tables.uniform();
                sync();
                let t_r = Instant::now();
                // build: the [N,1,1,L+1] additive decode mask (host loop + H2D + dtype cast),
                // mirroring batch::decode_mask. Uniform lengths -> every key attendable (no left-pad).
                let kt = L + 1;
                let pad_len = 0i32; // uniform lengths: no left-pad region to block
                let mut mh = Vec::with_capacity(N * kt);
                for _lane in 0..N {
                    for j in 0..kt {
                        mh.push(if (j as i32) >= pad_len {
                            0.0f32
                        } else {
                            -1e30f32
                        });
                    }
                }
                let mask = Tensor::from_vec(mh, (N, 1, 1, kt), &device)
                    .unwrap()
                    .to_dtype(dt)
                    .unwrap();
                sync();
                let t_b = Instant::now();
                for layer in model
                    .stack
                    .resident_layers()
                    .expect("resident test stack")
                    .iter()
                {
                    let a = match &layer.attn {
                        Attention::Gqa(a) => a,
                        Attention::Mla(_) => unreachable!(),
                    };
                    sync();
                    let l0 = Instant::now();
                    let xn = rms_norm(&h, &layer.input_ln, layer.eps).unwrap();
                    sync();
                    let l1 = Instant::now();
                    let (q, k, v) = a.project(&xn, cos, sin).unwrap();
                    sync();
                    let l2 = Instant::now();
                    let k_all = Tensor::cat(&[&k_cached, &k], 2).unwrap();
                    let v_all = Tensor::cat(&[&v_cached, &v], 2).unwrap();
                    let k_all = repeat_kv(&k_all, a.groups).unwrap();
                    let v_all = repeat_kv(&v_all, a.groups).unwrap();
                    sync();
                    let l3 = Instant::now();
                    let out = sdpa(
                        &q,
                        &k_all,
                        &v_all,
                        a.scale,
                        a.softcap,
                        AttnMask::Additive(&mask),
                    )
                    .unwrap();
                    sync();
                    let l4 = Instant::now();
                    let attn = a.output(&xn, &out).unwrap();
                    sync();
                    let l5 = Instant::now();
                    h = layer.combine_ffn(&h, &attn).unwrap();
                    sync();
                    let l6 = Instant::now();
                    if rec {
                        b_iln += (l1 - l0).as_secs_f64();
                        b_proj += (l2 - l1).as_secs_f64();
                        b_cat += (l3 - l2).as_secs_f64();
                        b_kernel += (l4 - l3).as_secs_f64();
                        b_oproj += (l5 - l4).as_secs_f64();
                        b_mlp += (l6 - l5).as_secs_f64();
                    }
                }
                let last = h.narrow(1, 0, 1).unwrap().contiguous().unwrap();
                let _ = model.project_logits(&last).unwrap();
                sync();
                if rec {
                    b_embed += (t_e - t).as_secs_f64();
                    b_rope += (t_r - t_e).as_secs_f64();
                    b_build += (t_b - t_r).as_secs_f64();
                }
            }
            let b_attn = b_build + b_cat + b_kernel;
            let b_total = b_embed
                + b_rope
                + b_build
                + b_iln
                + b_proj
                + b_cat
                + b_kernel
                + b_oproj
                + b_mlp
                + c_head; // norm+head identical to continuous; reuse the clean measurement
            println!("  -- generate_batch decode per-step (sync-bracketed, sum over {nl} layers):");
            println!(
                "     embed {:6.1} | rope {:6.1} | build {:6.1} | iln {:6.1} | qkv-proj {:7.1} | \
                 cat {:6.1} | sdpa {:7.1} | o-proj {:7.1} | mlp {:8.1} | norm+head {:6.1} | \
                 TOTAL {:8.1} us",
                us(b_embed),
                us(b_rope),
                us(b_build),
                us(b_iln),
                us(b_proj),
                us(b_cat),
                us(b_kernel),
                us(b_oproj),
                us(b_mlp),
                us(c_head),
                us(b_total),
            );
            println!(
                "     attention (build+cat+sdpa) {:7.1} us = {:.0}% of step",
                us(b_attn),
                100.0 * b_attn / b_total
            );
            println!(
                "  -- GAP: cont {:.1} - batch {:.1} = {:.1} us/step ({:.0}% slower); \
                 attn-core delta {:.1} us (cont {:.1} - batch {:.1})",
                us(c_total),
                us(b_total),
                us(c_total - b_total),
                100.0 * (c_total / b_total - 1.0),
                us(c_attn - b_attn),
                us(c_attn),
                us(b_attn),
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::decode_step_phase_breakdown_on_cuda");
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

        let dummy_mask = Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu).unwrap();
        assert!(matches!(
            validate_tap_mask(
                &cfg,
                TapMaskMode::CausalWithPadding,
                AttnMask::Additive(&dummy_mask)
            ),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            validate_tap_mask(
                &cfg,
                TapMaskMode::Explicit,
                AttnMask::AdditiveSliding {
                    additive: &dummy_mask,
                    window: 4
                }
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
    fn quantizes_layer_tensor_covers_chatglm3_projections() {
        for key in [
            "self_attention.query_key_value.weight",
            "self_attention.dense.weight",
            "mlp.dense_h_to_4h.weight",
            "mlp.dense_4h_to_h.weight",
        ] {
            assert!(quantizes_layer_tensor(key), "{key} should quantize");
        }
        assert!(!quantizes_layer_tensor("input_layernorm.weight"));
        assert!(!quantizes_layer_tensor("post_attention_layernorm.weight"));
    }

    #[test]
    fn resolve_candle_dtypes_preserves_compact_weights_for_f32_compute() {
        assert_eq!(
            resolve_candle_dtypes(DType::BF16, ComputePrecision::Default),
            (DType::BF16, DType::BF16)
        );
        assert_eq!(
            resolve_candle_dtypes(DType::BF16, ComputePrecision::F32),
            (DType::BF16, DType::F32)
        );
        assert_eq!(
            resolve_candle_dtypes(DType::F32, ComputePrecision::F32),
            (DType::F32, DType::F32)
        );
        assert_eq!(
            resolve_candle_dtypes(DType::F32, ComputePrecision::BF16),
            (DType::BF16, DType::BF16)
        );
        assert_eq!(
            resolve_candle_dtypes(DType::BF16, ComputePrecision::F16),
            (DType::F16, DType::F16)
        );
    }

    #[test]
    fn checkpoint_layout_and_decoder_root_cover_gemma3_qwen25vl_and_chatglm3() {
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
        assert_eq!(
            decoder_root(&gemma3_cfg, "", |k| {
                k == "language_model.model.embed_tokens.weight"
            }),
            "language_model.model"
        );
        assert_eq!(
            decoder_root(&gemma3_cfg, "", |k| {
                k == "model.language_model.embed_tokens.weight"
            }),
            "model.language_model"
        );
        assert_eq!(
            decoder_root(&gemma3_cfg, "", |k| k == "model.embed_tokens.weight"),
            "model"
        );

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
        assert_eq!(
            decoder_root(&qwen25_cfg, "", |k| k == "model.embed_tokens.weight"),
            "model"
        );
        assert_eq!(
            decoder_root(&qwen25_cfg, "", |k| {
                k == "model.language_model.embed_tokens.weight"
            }),
            "model.language_model"
        );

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
        assert_eq!(
            decoder_root(&glm3_cfg, "", |k| {
                k == "transformer.embedding.word_embeddings.weight"
            }),
            "transformer.encoder"
        );
        assert_eq!(
            decoder_root(&glm3_cfg, "", |k| k == "embedding.word_embeddings.weight"),
            "encoder"
        );
        assert!(loads_quantized(
            &glm3_cfg,
            "transformer.encoder",
            "transformer.encoder.layers.0.self_attention.query_key_value.weight"
        ));
    }

    #[test]
    fn gemma4_vision_block_ids_assigns_distinct_spans_across_boi_eoi() {
        // Two images separated by BOI(249)/EOI(251) and text tokens:
        // [bos, boi, img, img, eoi, text, boi, img, img, img, eoi]
        let ids = [2, 249, 250, 250, 251, 99, 249, 250, 250, 250, 251];
        assert_eq!(
            gemma4_vision_block_ids(&ids, 250, Some(252)),
            vec![-1, -1, 0, 0, -1, -1, -1, 1, 1, 1, -1]
        );
        // Video frames separated by BOI/EOI get separate block IDs per frame.
        let vids = [249, 252, 252, 251, 21, 249, 252, 252, 251];
        assert_eq!(
            gemma4_vision_block_ids(&vids, 250, Some(252)),
            vec![-1, 0, 0, -1, -1, -1, 1, 1, -1]
        );
    }

    #[test]
    fn gemma4_sliding_vision_mask_enforces_spans_window_and_left_padding() {
        // Row 0: [text(-1), img0(0), img0(0), sep(-1), img1(1), img1(1)] (pad=0, len=6)
        // Row 1: [text(-1), text(-1)] (pad=4, len=6), sliding_window=3
        let r0 = [-1, 0, 0, -1, 1, 1];
        let r1 = [-1, -1];
        let m =
            build_gemma4_sliding_vision_mask(&[&r0, &r1], &[0, 4], 6, 3, DType::F32, &Device::Cpu)
                .unwrap();
        let flat = m.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let at = |b: usize, q: usize, k: usize| flat[(b * 6 + q) * 6 + k];

        // Row 0 q=1 (in block 0) sees q=0,1 AND q=2 (future in same block 0), NOT sep(3) or img1(4,5).
        assert_eq!(at(0, 1, 0), 0.0);
        assert_eq!(at(0, 1, 1), 0.0);
        assert_eq!(at(0, 1, 2), 0.0);
        assert!(at(0, 1, 3) < -1e20);
        assert!(at(0, 1, 4) < -1e20);

        // Row 0 q=5 (last token, window=3) only sees kv in {3, 4, 5}, NOT kv=0,1,2.
        assert!(at(0, 5, 2) < -1e20);
        assert_eq!(at(0, 5, 3), 0.0);
        assert_eq!(at(0, 5, 4), 0.0);
        assert_eq!(at(0, 5, 5), 0.0);

        // Row 1 pad=4: q=4 sees ONLY kv=4; q=5 sees kv=4,5, NOT pad 0..4; pad q=0 sees only kv=0.
        assert_eq!(at(1, 0, 0), 0.0);
        assert!(at(1, 0, 1) < -1e20);
        assert!(at(1, 4, 3) < -1e20);
        assert_eq!(at(1, 4, 4), 0.0);
        assert!(at(1, 5, 3) < -1e20);
        assert_eq!(at(1, 5, 4), 0.0);
        assert_eq!(at(1, 5, 5), 0.0);
    }

    #[test]
    fn glimmer_w8a16_kernel_settings_describes_fixed_order_and_legacy_decode_paths() {
        let fixed = glimmer_w8a16_kernel_settings_for(GlimmerMode::CandleQ8W8A16, true)
            .expect("CandleQ8W8A16 should report kernel settings");
        assert!(fixed.fixed_order_decode);
        assert_eq!(fixed.prefill_projection, "cublas_bf16_w8a16");
        assert_eq!(fixed.decode_projection, "block_gemv_fixed_order");
        assert_eq!(fixed.decode_attention, "deterministic_in_place_kv");
        assert_eq!(fixed.qk_norm_rope, "fused_glimmer_rms_rope");
        assert!(!fixed.direct_softmax);
        assert_eq!(fixed.prefill_chunk_size, 256);
        assert_eq!(fixed.workspace_bytes, crate::device::W8A16_WORKSPACE_BYTES);

        let legacy = glimmer_w8a16_kernel_settings_for(GlimmerMode::CandleQ8W8A16, false)
            .expect("CandleQ8W8A16 legacy mode should report kernel settings");
        assert!(!legacy.fixed_order_decode);
        assert_eq!(legacy.decode_projection, "cublas");
        assert_eq!(legacy.decode_attention, "standard_decode_attention");
        assert_eq!(legacy.qk_norm_rope, "separate_rms_rope");
        assert!(!legacy.direct_softmax);

        assert!(glimmer_w8a16_kernel_settings_for(GlimmerMode::Bf16, true).is_none());
    }
}

/// Active kernel and tiling descriptor captured by the Glimmer W8A16 window diagnostic (SW-7711).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GlimmerW8A16KernelSettings {
    pub(crate) fixed_order_decode: bool,
    pub(crate) prefill_projection: &'static str,
    pub(crate) decode_projection: &'static str,
    pub(crate) decode_attention: &'static str,
    pub(crate) qk_norm_rope: &'static str,
    pub(crate) direct_softmax: bool,
    pub(crate) prefill_chunk_size: usize,
    pub(crate) workspace_bytes: usize,
}

pub(crate) fn glimmer_w8a16_kernel_settings_for(
    mode: GlimmerMode,
    fixed_order_decode: bool,
) -> Option<GlimmerW8A16KernelSettings> {
    if mode != GlimmerMode::CandleQ8W8A16 {
        return None;
    }
    Some(GlimmerW8A16KernelSettings {
        fixed_order_decode,
        prefill_projection: "cublas_bf16_w8a16",
        decode_projection: if fixed_order_decode {
            "block_gemv_fixed_order"
        } else {
            "cublas"
        },
        decode_attention: if fixed_order_decode {
            "deterministic_in_place_kv"
        } else {
            "standard_decode_attention"
        },
        qk_norm_rope: if fixed_order_decode {
            "fused_glimmer_rms_rope"
        } else {
            "separate_rms_rope"
        },
        direct_softmax: crate::primitives::attention::glimmer_text_direct_softmax(mode),
        prefill_chunk_size: 256,
        workspace_bytes: crate::device::W8A16_WORKSPACE_BYTES,
    })
}
