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
use core_llm::{CancelFlag, EncoderLoadOptions, TapCombine, TapMaskMode, TapPolicy, TapSlot};

use crate::config::{
    Architecture, BidirectionalAttention, LayerAttentionType, LayerRope, ModelConfig,
};
use crate::decode::step::{
    LogitsScope, StepModel, StepOutput, StepRequest, TreeOutput, TreeVerify,
};
use crate::device::compute_dtype;
use crate::error::{Error, Result};
use crate::models::deepstack::{
    self, add_visual_features, deepstack_fused_decoder_layers, MropePositions,
};
use crate::primitives::attention::{
    sdpa, sdpa_gqa, sdpa_gqa_causal, sliding_bidirectional_mask, AttnFormulation, AttnMask,
};
use crate::primitives::decode_cache::DecodeCache;
use crate::primitives::device_positions::{DevicePositions, DeviceRope, MAX_DEVICE_STEP_TOKENS};
use crate::primitives::kv_cache::{KvCache, KvCacheKind};
use crate::primitives::moe::{MoeRouting, SparseMoe, SwiGlu};
use crate::primitives::nn::{
    embed, gelu, rms_norm, rms_norm_residual, rms_norm_unscaled, soft_cap, swiglu,
};
use crate::primitives::projection::{
    KvProjection, Projection, ProjectionFormat, QuantSpec, WeightCensus,
};
use crate::primitives::quant::is_ggml_block_tensor;
use crate::primitives::rope::{apply_rope, rms_norm_rope, Rope};
use crate::primitives::step_kv_cache::{KvLayout, LayerKvShape, StepKvCache};
use crate::primitives::{repeat_kv, ContiguousKvCache, PagedKvCache, Weights};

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
    const PROJECTIONS: [&str; 19] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.qkv_proj.weight",
        "self_attn.q_a_proj.weight",
        "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_b_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "mlp.gate_up_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_experts.gate_proj.weight",
        "mlp.shared_experts.up_proj.weight",
        "mlp.shared_experts.down_proj.weight",
    ];
    if PROJECTIONS.contains(&suffix) {
        return true;
    }
    // `mlp.experts.{e}.{gate,up,down}_proj.weight`
    suffix
        .strip_prefix("mlp.experts.")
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
/// requested `format` must be one admission priced.
fn debug_assert_priced(key: &str, format: Option<&ProjectionFormat>) {
    debug_assert!(
        format.is_none()
            || super::split_layer_key(key)
                .is_some_and(|(_, _, suffix)| quantizes_layer_tensor(suffix)),
        "`{key}` is quantized on load but `quantizes_layer_tensor` does not price it"
    );
}

/// Whether the checkpoint nests the decoder under `model.language_model` (the Qwen3-VL wrapper,
/// and a wrapped Gemma 4, probed by `has_key`) rather than `[{prefix}.]model`.
fn vlm_nested(cfg: &ModelConfig, has_key: impl Fn(&str) -> bool) -> bool {
    cfg.architecture.is_qwen3_vl()
        || (cfg.architecture.is_gemma4() && has_key("model.language_model.embed_tokens.weight"))
}

/// The root the decoder's keys hang off (`{root}.embed_tokens.weight`, `{root}.layers.{i}.…`) —
/// `model.language_model` for a wrapped VLM, `[{prefix}.]model` otherwise. Shared by the loader
/// and load admission (sc-24140).
pub(crate) fn decoder_root(
    cfg: &ModelConfig,
    prefix: &str,
    has_key: impl Fn(&str) -> bool,
) -> String {
    if vlm_nested(cfg, has_key) {
        "model.language_model".to_string()
    } else {
        join(prefix, "model")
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
/// source lives — except a stored GGML block tensor, which [`Weights::from_dir`] keeps on the
/// host (sc-19375) so its `QTensor` is built once on the model's device.
fn load_target<'a>(w: &'a Weights, source: &'a Tensor, target: Option<&'a Device>) -> &'a Device {
    target.unwrap_or_else(|| {
        if is_ggml_block_tensor(source) && source.device().is_cpu() {
            w.device()
        } else {
            source.device()
        }
    })
}

fn projection_from_weights(
    w: &Weights,
    wkey: &str,
    with_bias: bool,
    dtype: DType,
    format: Option<&ProjectionFormat>,
    target_device: Option<&Device>,
) -> Result<Projection> {
    debug_assert_priced(wkey, format);
    let stem = wkey.strip_suffix(".weight").unwrap_or(wkey);
    let scales_key = format!("{stem}.scales");
    let target = match w.plain(wkey) {
        Some(t) => load_target(w, t, target_device),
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

    // A prepared Q4 / Q8 snapshot's stored GGML blocks (sc-19375), used exactly as stored.
    if is_ggml_block_tensor(source) {
        return Projection::load_stored_blocks(stem, source, bias, format, target);
    }
    if w.contains(&scales_key) {
        let quant = match format {
            Some(ProjectionFormat::Ggml(quant)) => *quant,
            // An MLX affine triple is already quantized; NVFP4 quantizes from a dense weight, so
            // re-packing it would mean dequantizing a lossy code into another lossy code.
            Some(ProjectionFormat::Nvfp4(_)) => {
                return Err(Error::Unsupported(format!(
                    "nvfp4: packed projection `{stem}` is an MLX affine triple; NVFP4 projections \
                     are quantized from a dense snapshot"
                )))
            }
            None => {
                return Err(Error::Config(format!(
                    "packed projection `{stem}` has affine sidecars but the model config has no quantization block"
                )))
            }
        };
        let biases_key = format!("{stem}.biases");
        Projection::load_mlx_affine_q8(
            source,
            w.require(&scales_key)?,
            w.require(&biases_key)?,
            bias,
            quant,
            target,
        )
    } else {
        // Dense (none), GGML Q4/Q8, or NVFP4 — where a shape the FP4 GEMM cannot serve stays
        // dense and is counted under `dense` by the load census (sc-24140).
        Projection::load_eligible(dense_tensor(w, wkey, dtype, Some(target))?, bias, format)
    }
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskNarrowing {
    /// Standard causal sliding window (default for decode and `CausalWithPadding` encoder taps).
    Causal,
    /// Symmetric bidirectional sliding window (no causal triangle injected).
    Bidirectional,
    /// Caller owns the complete explicit mask (do not inject a causal sliding triangle).
    Explicit,
}

/// A loaded causal decoder.
pub struct CausalLm {
    embed_tokens: Tensor,
    layers: Vec<LlamaLayer>,
    norm: Option<Tensor>,
    /// The LM head (dense, or NVFP4 under an NVFP4 load — sc-24140) and the device its weight
    /// lives on. Boxed: a projection plus a CUDA device handle would otherwise grow the provider's
    /// decoder enum past its other variant. `None` for encoder-only loads.
    lm_head: Option<Box<LmHead>>,
    /// The RoPE every layer uses on a uniform model — and Gemma 4's `sliding_attention` schedule.
    rope: Rope,
    /// Gemma 4's `full_attention` RoPE (`proportional`, its own theta and head dim); `None` for
    /// every uniform architecture, whose layers all share [`CausalLm::rope`].
    rope_full: Option<Rope>,
    cfg: ModelConfig,
    dtype: DType,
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
            w,
            prefix,
            cfg,
            format,
            compute_dtype(w.device()),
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
            w,
            prefix,
            cfg,
            format.as_ref(),
            compute_dtype(device),
            Some(device),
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
            w,
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            Some(device),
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
            w,
            prefix,
            cfg,
            format.as_ref(),
            dtype,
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
        Self::from_weights_dtype_impl(w, prefix, cfg, format.as_ref(), dtype, None, options)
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
            w,
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            Some(device),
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

    fn from_weights_dtype_impl(
        w: &Weights,
        prefix: &str,
        cfg: ModelConfig,
        format: Option<&ProjectionFormat>,
        dtype: DType,
        target_device: Option<&Device>,
        options: &EncoderLoadOptions,
    ) -> Result<Self> {
        let num_layers_to_load = options
            .resolve_num_layers(cfg.num_layers)
            .map_err(|e| Error::Config(e.to_string()))?;

        // NVFP4 also quantizes the LM head (sc-24140); a GGML format keeps it dense, as before.
        let nvfp4 = format.filter(|f| f.is_nvfp4());
        let device = target_device.cloned().unwrap_or_else(|| w.device().clone());
        // The Qwen3-VL VLM wrapper nests the decoder under `model.language_model.*` (embeddings,
        // norm, `layers.{i}.*`) with the untied `lm_head.weight` at the checkpoint root; a plain
        // `*ForCausalLM` keeps the historical `[{prefix}.]model.*` / `[{prefix}.]lm_head.weight`
        // layout. `decoder_root` carries the right stem so the per-key suffixes below are uniform.
        //
        // Gemma 4 unified ships **both** ways — `Gemma4UnifiedForConditionalGeneration` nests the
        // text decoder under `model.language_model.*`, while a text-only export (and the LTX-2.5
        // packed encoder, whose weights are re-rooted on unpack) keeps the plain `model.*` layout.
        // Probe rather than guess: the nesting is a checkpoint fact, not a config one, and picking
        // the wrong stem fails on the very first weight lookup with a key the caller never wrote.
        let (decoder_root, head_key) = if let Some(wp) = &options.weight_prefix {
            let resolve_head = |wp: &str| {
                let prefixed = join(wp, "lm_head.weight");
                if w.contains(&prefixed) {
                    return prefixed;
                }
                if let Some(stripped) = wp
                    .strip_suffix(".model.language_model")
                    .or_else(|| wp.strip_suffix(".language_model"))
                    .or_else(|| wp.strip_suffix(".model"))
                {
                    let parent_head = join(stripped, "lm_head.weight");
                    if w.contains(&parent_head) {
                        return parent_head;
                    }
                }
                if w.contains("lm_head.weight") {
                    "lm_head.weight".to_owned()
                } else {
                    prefixed
                }
            };
            let head = resolve_head(wp);
            if w.contains(&join(wp, "embed_tokens.weight")) {
                (wp.clone(), head)
            } else if w.contains(&join(wp, "model.language_model.embed_tokens.weight")) {
                (join(wp, "model.language_model"), head)
            } else {
                (join(wp, "model"), head)
            }
        } else {
            let nested = vlm_nested(&cfg, |key| w.contains(key));
            let root = decoder_root(&cfg, prefix, |key| w.contains(key));
            let head = if nested {
                "lm_head.weight".to_owned()
            } else {
                join(prefix, "lm_head.weight")
            };
            (root, head)
        };
        let p = |suffix: &str| join(&decoder_root, suffix);
        let req = |key: String| -> Result<Tensor> { dense_tensor(w, &key, dtype, target_device) };
        let proj = |key: String| -> Result<Projection> {
            projection_from_weights(w, &key, false, dtype, format, target_device)
        };
        // Like `proj`, but also loads a sibling `.bias` when present (Qwen2 attention carries q/k/v
        // bias; Llama / Qwen3 / Phi-3 do not).
        let proj_b = |key: String| -> Result<Projection> {
            projection_from_weights(w, &key, true, dtype, format, target_device)
        };
        // **Gemma-2's** norms are `(1 + weight)`; fold the +1 into the stored weight so the standard
        // `rms_norm` applies it. (Llama / Qwen3 norm weights are used verbatim — and so are
        // **Gemma 4's**: `Gemma4UnifiedRMSNorm` multiplies by the stored weight, whose initializer
        // is ones, so folding +1 in would corrupt every norm. Hence `norm_unit_offset` rather than
        // the broader `is_gemma`.)
        let norm_offset = cfg.architecture.norm_unit_offset();
        // The two things every Gemma generation shares: the sqrt(hidden) embedding scale and the
        // GeGLU (`gelu_pytorch_tanh`) MLP.
        let gemma = cfg.architecture.is_gemma();
        let norm_w = |key: String| -> Result<Tensor> {
            let t = req(key)?;
            if norm_offset {
                Ok(t.affine(1.0, 1.0)?)
            } else {
                Ok(t)
            }
        };

        let embed_tokens = req(p("embed_tokens.weight"))?;
        let norm = if options.load_final_norm {
            Some(norm_w(p("norm.weight"))?)
        } else {
            None
        };
        let lm_head = if !options.load_lm_head {
            None
        } else {
            let (head_projection, head_device) = if cfg.tie_word_embeddings {
                (
                    match w.native_projection(
                        &p("embed_tokens.weight"),
                        dtype,
                        embed_tokens.device(),
                        None,
                    )? {
                        Some(op) => op,
                        None => Projection::load_eligible(embed_tokens.clone(), None, nvfp4)?,
                    },
                    embed_tokens.device().clone(),
                )
            } else {
                let device = target_device.unwrap_or(w.tensor_device(&head_key)?);
                let projection = match w.checkpoint_projection(&head_key, dtype, device, None)? {
                    Some(p) => p,
                    None => Projection::load_eligible(req(head_key)?, None, nvfp4)?,
                };
                (projection, device.clone())
            };
            Some(Box::new(LmHead {
                device: head_device,
                projection: head_projection,
            }))
        };

        let qk_norm = cfg.has_qk_norm();
        let num_heads = cfg.num_heads as usize;
        let scale = cfg.attn_scale();
        let eps = cfg.rms_norm_eps as f64;
        let inter = cfg.intermediate_size as usize;
        // Gemma 4's scale-free per-head value norm, applied to the **raw** value projection output
        // on every layer (shared with K or not). Off for every other architecture.
        let v_norm = cfg.architecture.has_v_norm();

        let mut layers = Vec::with_capacity(num_layers_to_load);
        for i in 0..num_layers_to_load {
            let lp = |suffix: &str| join(&decoder_root, &format!("layers.{i}.{suffix}"));

            // **Per layer**, not per model: Gemma 4's two layer types disagree on head dim, KV-head
            // count, GQA group count, RoPE schedule, mask and whether K/V share a projection. Every
            // uniform architecture resolves each layer to the same descriptor built from the scalar
            // `head_dim` / `num_kv_heads` it always read, so its projections are unchanged.
            let la = cfg.layer_attention(i);
            let head_dim = la.head_dim as usize;
            let num_kv_heads = la.num_kv_heads as usize;
            let groups = la.groups(cfg.num_heads) as usize;
            // Phi-3 fuses q‖k‖v into one `qkv_proj` and gate‖up into one `gate_up_proj`; the row
            // spans the split slices below carve out (each `[out, hidden]`, so the split is along
            // axis 0).
            let qd = num_heads * head_dim;
            let kvd = num_kv_heads * head_dim;
            // Gemma 4's `num_kv_shared_layers` tail: these layers carry **no** `k_proj` / `v_proj` /
            // `k_norm` at all and attend the keys/values published by `kv_donor` — the last earlier
            // layer of their own type (never the other type's: the head dims do not even match).
            let kv_share = cfg.gemma4.as_deref().and_then(|g| {
                g.kv_donor(i).map(|donor| KvShare {
                    donor_kind: g.layer_type(donor),
                })
            });
            let stores_shared_kv = cfg.gemma4.as_deref().is_some_and(|g| g.stores_shared_kv(i));

            // Attention: Multi-head Latent Attention (DeepSeek-V2) or grouped-query attention. MLA's
            // low-rank q/kv projections are wholly distinct from GQA's q/k/v, so it is its own path.
            let attn = if cfg.architecture.is_mla() {
                Attention::Mla(MlaAttention::load(
                    w,
                    lp,
                    &cfg,
                    dtype,
                    format,
                    target_device,
                )?)
            } else {
                let q_norm = qk_norm
                    .then(|| req(lp("self_attn.q_norm.weight")))
                    .transpose()?;
                // A KV-sharing layer normalizes nothing on the key path — it has no key to project.
                let k_norm = (qk_norm && kv_share.is_none())
                    .then(|| req(lp("self_attn.k_norm.weight")))
                    .transpose()?;
                // A packed `qkv_proj` (Phi-3, no bias) is split into q/k/v, else the separate
                // `q_proj`/`k_proj`/`v_proj` are loaded directly (with q/k/v bias for Qwen2).
                // Gemma 4's `attention_k_eq_v` layers have **no** `v_proj` in the checkpoint at all:
                // the key projection feeds both, so it is loaded once and shared (see
                // [`KvProjection`] — running one weight through two projections would give the same
                // numbers at twice the matmul and twice the quantized footprint).
                let qkv = {
                    let packed = lp("self_attn.qkv_proj.weight");
                    if let Some(fused) = w.checkpoint_projection(
                        &packed,
                        dtype,
                        target_device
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
                        if w.contains(&format!("{stem}.scales")) {
                            return Err(Error::Config(format!(
                                "packed fused projection `{stem}` cannot be split safely; provide separate q_proj/k_proj/v_proj tensors"
                            )));
                        }
                        let source = w.require(&packed)?;
                        // Stored GGML blocks (a prepared tier, sc-19375) split by rows exactly
                        // like the dense weight: each row is whole blocks, so every part is the
                        // blocks its own quantization would have written.
                        let stored = is_ggml_block_tensor(source);
                        let target = load_target(w, source, target_device);
                        let qkv = match stored {
                            true => source.clone(),
                            false => req(packed.clone())?, // [qd + 2*kvd, hidden]
                        };
                        let split = |start: usize, len: usize| -> Result<Projection> {
                            let part = qkv.narrow(0, start, len)?;
                            if stored {
                                return Projection::load_stored_blocks(
                                    stem, &part, None, format, target,
                                );
                            }
                            Projection::load_eligible(part.contiguous()?, None, format)
                        };
                        QkvWeights::Separate(
                            split(0, qd)?,
                            Some(KvProjection::separate(
                                split(qd, kvd)?,
                                split(qd + kvd, kvd)?,
                            )),
                        )
                    } else {
                        let q = proj_b(lp("self_attn.q_proj.weight"))?;
                        let kv = match kv_share.is_some() {
                            true => None,
                            false => {
                                let k = proj_b(lp("self_attn.k_proj.weight"))?;
                                Some(if la.k_eq_v {
                                    KvProjection::shared(k)
                                } else {
                                    KvProjection::separate(
                                        k,
                                        proj_b(lp("self_attn.v_proj.weight"))?,
                                    )
                                })
                            }
                        };
                        QkvWeights::Separate(q, kv)
                    }
                };
                Attention::Gqa(LlamaAttention {
                    qkv,
                    o: proj_b(lp("self_attn.o_proj.weight"))?,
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
                })
            };

            // Feed-forward: a sparse Mixture-of-Experts bank or a dense MLP. DeepSeek keeps its leading
            // `first_k_dense_replace` layers dense even though the model is MoE. Gemma uses GeGLU
            // (gelu); everything else SwiGLU (silu).
            let moe_layer = cfg.moe.filter(|m| i >= m.first_k_dense_replace);
            let ffn = if let Some(moe) = moe_layer {
                let mut experts = Vec::with_capacity(moe.num_experts);
                for e in 0..moe.num_experts {
                    let ep = |s: &str| lp(&format!("mlp.experts.{e}.{s}"));
                    experts.push(SwiGlu {
                        gate: proj(ep("gate_proj.weight"))?,
                        up: proj(ep("up_proj.weight"))?,
                        down: proj(ep("down_proj.weight"))?,
                    });
                }
                // Shared expert key stem: DeepSeek packs `n_shared_experts` into `mlp.shared_experts`
                // (plural, ungated); Qwen2-MoE has a single `mlp.shared_expert` gated by a sigmoid.
                let shared_stem = if w.contains(&lp("mlp.shared_experts.gate_proj.weight")) {
                    "mlp.shared_experts"
                } else {
                    "mlp.shared_expert"
                };
                let shared_gate_key = lp("mlp.shared_expert_gate.weight");
                Ffn::Moe(SparseMoe::from_projections(
                    w.linear(&lp("mlp.gate.weight"), dtype, None)?,
                    dtype, // [num_experts, hidden]
                    experts,
                    SwiGlu {
                        gate: proj(lp(&format!("{shared_stem}.gate_proj.weight")))?,
                        up: proj(lp(&format!("{shared_stem}.up_proj.weight")))?,
                        down: proj(lp(&format!("{shared_stem}.down_proj.weight")))?,
                    },
                    if w.contains(&shared_gate_key) {
                        Some(w.linear(&shared_gate_key, dtype, None)?) // [1, hidden]
                    } else {
                        None
                    },
                    MoeRouting {
                        experts_per_tok: moe.num_experts_per_tok,
                        norm_topk_prob: moe.norm_topk_prob,
                        routed_scaling_factor: moe.routed_scaling_factor,
                    },
                )?)
            } else {
                // Dense MLP; Phi-3 fuses gate‖up into one weight, split along axis 0.
                // `use_double_wide_mlp` doubles this layer's inner width on Gemma 4's KV-sharing
                // tail (the layers that saved a K/V projection spend it on a wider MLP instead);
                // every other layer, and every other architecture, keeps `intermediate_size`.
                let inter = match cfg.gemma4.as_deref() {
                    Some(g) => g.layer_intermediate_size(i, cfg.intermediate_size) as usize,
                    None => inter,
                };
                let gate_up = {
                    let packed = lp("mlp.gate_up_proj.weight");
                    if let Some(fused) = w.checkpoint_projection(
                        &packed,
                        dtype,
                        target_device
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
                        if w.contains(&format!("{stem}.scales")) {
                            return Err(Error::Config(format!(
                                "packed fused projection `{stem}` cannot be split safely; provide separate gate_proj/up_proj tensors"
                            )));
                        }
                        let source = w.require(&packed)?;
                        // Stored GGML blocks split by rows, as for `qkv_proj` above.
                        let stored = is_ggml_block_tensor(source);
                        let target = load_target(w, source, target_device);
                        let gu = match stored {
                            true => source.clone(),
                            false => req(packed.clone())?, // [2*inter, hidden]
                        };
                        let split = |start: usize| -> Result<Projection> {
                            let part = gu.narrow(0, start, inter)?;
                            if stored {
                                return Projection::load_stored_blocks(
                                    stem, &part, None, format, target,
                                );
                            }
                            Projection::load_eligible(part.contiguous()?, None, format)
                        };
                        GateUp::Separate(split(0)?, split(inter)?)
                    } else {
                        GateUp::Separate(
                            proj(lp("mlp.gate_proj.weight"))?,
                            proj(lp("mlp.up_proj.weight"))?,
                        )
                    }
                };
                Ffn::Dense(LlamaMlp {
                    gate_up,
                    down: proj(lp("mlp.down_proj.weight"))?,
                    gelu: gemma,
                })
            };

            // Gemma-2 / GLM-4 wrap the block in a 4-norm "sandwich" (pre+post for both attn and MLP);
            // the Llama shape has only the two pre-norms. The norm key names differ per family.
            let (post_attn_key, pre_ff_key, post_ff_key) = match cfg.architecture {
                Architecture::Glm4 => (
                    "post_self_attn_layernorm",
                    "post_attention_layernorm",
                    "post_mlp_layernorm",
                ),
                // Gemma-2 (and the default fallback for the post-attention norm name).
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

            // Gemma 4's `layer_scalar`: a learned per-layer scalar that multiplies the block's
            // whole output — residual stream included — after both residual adds. Its initializer
            // is ones, which is exactly why a port that never reads it looks correct against any
            // fixture that left it at the initializer; the shared goldens set it to 0.9/1.1/... so
            // skipping it cannot pass. Only Gemma 4 has it.
            let layer_scalar = cfg
                .is_gemma4()
                .then(|| req(lp("layer_scalar")))
                .transpose()?;

            layers.push(LlamaLayer {
                input_ln: norm_w(lp("input_layernorm.weight"))?,
                post_ln: norm_w(lp(&format!("{post_attn_key}.weight")))?,
                pre_ff_ln,
                post_ff_ln,
                attn,
                ffn,
                eps,
                layer_scalar,
            });
        }

        // One RoPE per layer *type*. A uniform model has a single type, so `rope` is exactly
        // `cfg.build_rope()` as before and `rope_full` is `None`; Gemma 4 gets its `default`
        // (sliding, θ=10 000, head_dim 256) and `proportional` (full, θ=1 000 000,
        // partial_rotary_factor 0.25, head_dim 512) schedules, whose tables are not even the same
        // width.
        let (rope, rope_full) = match cfg.gemma4.as_deref() {
            Some(g) => (
                g.for_type(LayerAttentionType::Sliding).build_rope(),
                Some(g.for_type(LayerAttentionType::Full).build_rope()),
            ),
            None => (cfg.build_rope(), None),
        };
        // The per-layer device is wherever that layer's weights landed — equal to `device` for a
        // normal load, distinct blocks when the `Weights` were placed by a sharded loader.
        let layer_devices: Vec<Device> =
            layers.iter().map(|l| l.input_ln.device().clone()).collect();
        let device_rope = DeviceRope::new(&rope, &device)?;
        let device_rope_full = rope_full
            .as_ref()
            .map(|r| DeviceRope::new(r, &device))
            .transpose()?;
        let device_positions = crate::primitives::device_positions_default(&device);
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            rope_full,
            dtype,
            training_frequency_storage: None,
            device,
            layer_devices,
            quantized: format.is_some(),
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
            && self
                .lm_head
                .as_ref()
                .is_some_and(|head| matches!(head.projection, Projection::Dense(_)));
        if !head_is_embedding {
            census.record_tensor(&self.embed_tokens);
        }
        if let Some(lm_head) = &self.lm_head {
            census.projections.record(&lm_head.projection);
        }
        if let Some(norm) = &self.norm {
            census.record_tensor(norm);
        }
        for layer in &self.layers {
            layer.record(&mut census);
        }
        census
    }

    /// Number of decoder layers actually loaded (`cfg.num_layers` for a full load, or `max_layers`
    /// for a partial encoder load).
    pub fn loaded_layers(&self) -> usize {
        self.layers.len()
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

    /// The device the model lives on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// A fresh contiguous KV cache sized for this model.
    pub fn new_cache(&self) -> ContiguousKvCache {
        ContiguousKvCache::new(self.loaded_layers())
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
        let layers = (0..self.loaded_layers())
            .map(|i| {
                let device = self.layer_devices[i].clone();
                if let Some(mla) = self.cfg.mla.filter(|_| self.cfg.is_mla()) {
                    return Some(LayerKvShape {
                        kv_heads: self.cfg.num_heads.max(0) as usize,
                        key_dim: mla.q_head_dim().max(0) as usize,
                        value_dim: mla.v_head_dim.max(0) as usize,
                        device,
                    });
                }
                if self
                    .cfg
                    .gemma4
                    .as_deref()
                    .is_some_and(|g| g.is_kv_shared(i))
                {
                    return None;
                }
                let la = self.cfg.layer_attention(i);
                Some(LayerKvShape {
                    kv_heads: la.num_kv_heads.max(0) as usize,
                    key_dim: la.head_dim.max(0) as usize,
                    value_dim: la.head_dim.max(0) as usize,
                    device,
                })
            })
            .collect();
        KvLayout {
            layers,
            dtype: self.dtype,
        }
    }

    /// The widest per-token working set of this model's Mixture-of-Experts dispatch in bytes
    /// ([`SparseMoe::step_bytes_per_token`](crate::primitives::moe::SparseMoe::step_bytes_per_token)
    /// over every MoE layer; sc-24440) — `0` for a dense model. Admission prices it per token row
    /// on top of the dense step working set.
    pub fn moe_step_bytes_per_token(&self) -> u64 {
        self.layers
            .iter()
            .filter_map(|l| match &l.ffn {
                Ffn::Moe(m) => Some(m.step_bytes_per_token()),
                Ffn::Dense(_) => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// Bytes [`new_static_cache`](Self::new_static_cache) preallocates for `capacity` positions —
    /// the term admission charges for the static KV cache (E6). Saturating.
    pub fn static_kv_bytes(&self, capacity: usize) -> usize {
        self.kv_layout().static_bytes(capacity)
    }

    /// A step-seam cache whose caching layers are **preallocated** static KV buffers holding
    /// `capacity` positions (story sc-24132's cache, per layer). A `capacity` of zero is
    /// [`Error::Msg`]; one past `max_position_embeddings` is [`Error::KvCapacityExceeded`] — both
    /// refused before anything is allocated.
    pub fn new_static_cache(&self, capacity: usize) -> Result<StepKvCache> {
        let max_positions = usize::try_from(self.cfg.max_position_embeddings).unwrap_or(0);
        if max_positions > 0 && capacity > max_positions {
            return Err(Error::KvCapacityExceeded {
                requested: capacity,
                capacity: max_positions,
            });
        }
        let cache = StepKvCache::preallocated(&self.kv_layout(), capacity)?;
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
        StepKvCache::growing(&self.kv_layout())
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
        match requested.selector() {
            AttnFormulation::Gqa if self.layers.iter().all(|l| l.attn.gqa_expressible()) => {
                AttnFormulation::Gqa
            }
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
        let (b, s, _) = embeds.dims3()?;
        let _prefill = crate::primitives::prefill_scope(true);
        let h = self.step_hidden(embeds, cache)?;
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?;
        Ok(self
            .project_logits(&last_h)?
            .reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// The decoder stack over `embeds` at the cache's position (length + RoPE delta), in the
    /// cache's formulation: final hidden states `[b, s, hidden]` (pre-norm).
    fn step_hidden(&self, embeds: &Tensor, cache: &mut StepKvCache) -> Result<Tensor> {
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
            return self.run_decoder_stack_collecting(
                embeds,
                cache,
                &tables,
                AttnMask::Causal,
                None,
                AttnFormulation::Gqa,
                false,
                true,
            );
        }
        let offset = DecodeCache::len(cache) + cache.rope_delta();
        let tables = self.rope_tables_seq(s as i32, offset)?;
        let formulation = self.cache_formulation(cache);
        self.run_decoder_stack_collecting(
            embeds,
            cache,
            &tables,
            AttnMask::Causal,
            None,
            formulation,
            false,
            false,
        )
    }

    /// The engine's compute dtype for this model (bf16 on GPU, f32 on CPU) — the batched decode reads
    /// it to match its additive attention mask to the score dtype.
    pub fn compute_dtype(&self) -> DType {
        self.dtype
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
            let (cos, sin) = rope.cos_sin_at(positions, self.dtype, &self.device)?; // [1, rows*cols, hd]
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

    /// The RoPE tables for `seq_len` contiguous positions starting at `offset` — the single-sequence
    /// forward's tables, one pair per layer type.
    fn rope_tables_seq(&self, seq_len: i32, offset: i32) -> Result<RopeTables> {
        let at = |rope: &Rope| rope.cos_sin(seq_len, offset, self.dtype, &self.device);
        Ok(RopeTables {
            primary: at(&self.rope)?,
            full: self.rope_full.as_ref().map(at).transpose()?,
        })
    }

    /// Embed token ids `[batch, seq]` (u32) → `[batch, seq, hidden]`. Gemma scales the embeddings by
    /// √hidden.
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let e = __model_proof_output!(embed(&self.embed_tokens, input_ids))?;
        match self.embed_scale {
            Some(s) => Ok(e.affine(s, 0.0)?),
            None => Ok(e),
        }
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
        let s = input_embeds.dim(1)? as i32;
        // Single-sequence / uniform batch: positions [offset, offset+s) shared across the batch, with
        // an implicit bottom-right causal mask; cos/sin `[1, s, head_dim]` broadcast over the batch.
        let tables = self.rope_tables_seq(s, offset)?;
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
        let mut out = Vec::with_capacity(self.layers.len() + 1);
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
            *last = rms_norm(last, norm, self.cfg.rms_norm_eps as f64)?;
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
        let mut out = Vec::with_capacity(self.layers.len() + 1);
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
            *last = rms_norm(last, norm, self.cfg.rms_norm_eps as f64)?;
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

            for (i, layer) in self.layers.iter().enumerate().take(deepest + 1) {
                if let Some(flag) = cancel {
                    flag.check_or(|| Error::Canceled)?;
                }
                let dev = &self.layer_devices[i];
                if !cur.same_device(dev) {
                    h = h.to_device(dev)?;
                    tables_d = tables.to_device(dev)?;
                    if let Some(m) = &mask_d {
                        mask_d = Some(m.to_device(dev)?);
                    }
                    cur = dev.clone();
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
                    cache: None,
                    layer_idx: i,
                    shared_kv: &mut shared_kv,
                    formulation: self.attn_formulation,
                    additive_gqa: false,
                    step: StepAttention::Reference,
                    narrowing,
                };
                h = layer.forward(&h, cos_d, sin_d, layer_mask, &mut state)?;
                if let Some(ds) = deepstack {
                    if let Some(feat) = ds.features.get(i) {
                        h = add_visual_features(&h, ds.visual_pos_mask, feat)?;
                    }
                }
                if plan.captures_block(i) {
                    captured_blocks.insert(i, h.clone());
                }
            }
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
                state = rms_norm(&state, norm, self.cfg.rms_norm_eps as f64)?;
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
    fn last_position_logits(&self, h: &Tensor) -> Result<Tensor> {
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
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            self.dtype,
            &self.device,
        )?;
        let h0 = embeds.to_dtype(self.dtype)?;
        // The hidden state + RoPE tables follow each layer onto its device (a no-op clone for a
        // single-device model); DeepStack features are moved onto the running device by the fusion.
        let mut cur = h0.device().clone();
        let mut cos_d = cos.clone();
        let mut sin_d = sin.clone();
        // Qwen3-VL only (Gemma 4 is refused above), so no layer ever reads or writes this.
        let mut shared_kv = SharedKv::default();
        deepstack_fused_decoder_layers(
            &h0,
            visual_pos_mask,
            deepstack,
            self.layers.len(),
            |i, h| {
                let dev = &self.layer_devices[i];
                let h = if cur.same_device(dev) {
                    h.clone()
                } else {
                    cos_d = cos.to_device(dev)?;
                    sin_d = sin.to_device(dev)?;
                    cur = dev.clone();
                    h.to_device(dev)?
                };
                let mut state = LayerState {
                    cache: Some(&mut *cache),
                    layer_idx: i,
                    shared_kv: &mut shared_kv,
                    formulation,
                    additive_gqa: false,
                    step: StepAttention::Reference,
                    narrowing: MaskNarrowing::Causal,
                };
                self.layers[i].forward(&h, &cos_d, &sin_d, AttnMask::Causal, &mut state)
            },
        )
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
        let mut h = self.embed(input_ids)?;
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward_per_seq(&h, cos, sin, caches, &plan, i)?;
        }
        let last_h = h.narrow(1, s - 1, 1)?.contiguous()?; // [b, 1, hidden]
        let logits = self.project_logits(&last_h)?; // [b, 1, vocab]
        Ok(logits.reshape((b, self.cfg.vocab_size as usize))?)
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
        mut collect: Option<&mut Vec<Tensor>>,
        formulation: AttnFormulation,
        additive_gqa: bool,
        indexed: bool,
    ) -> Result<Tensor> {
        // A short cached causal step on a model whose static caches stage device positions
        // attends with the length-aware decode attention on every cache (see
        // `StepAttention::Decode`), from the cache's length before the step. A forward from an
        // empty cache (a prompt prefill, a text encoder) keeps the reference attention.
        let decode_start = (!indexed
            && cache.offset() > 0
            && formulation.selector() == AttnFormulation::Gqa
            && !additive_gqa
            && matches!(mask, AttnMask::Causal)
            && input_embeds.dim(1)? <= MAX_DEVICE_STEP_TOKENS
            && !crate::primitives::in_prefill()
            && self.device_positions_active())
        .then(|| {
            let start = u32::try_from(cache.offset())
                .map_err(|_| Error::Msg(format!("negative cache length {}", cache.offset())))?;
            Ok::<_, Error>(Tensor::new(&[start], &self.device)?)
        })
        .transpose()?;
        let step = match (indexed, &decode_start) {
            (true, _) => StepAttention::Indexed,
            (false, Some(start)) => StepAttention::Decode(start),
            (false, None) => StepAttention::Reference,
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
        let mut mask_d: Option<Tensor> = match mask {
            AttnMask::Additive(m) | AttnMask::AdditiveSliding { additive: m, .. } => {
                Some(m.clone())
            }
            _ => None,
        };
        for (i, layer) in self.layers.iter().enumerate() {
            let dev = &self.layer_devices[i];
            if !cur.same_device(dev) {
                h = h.to_device(dev)?;
                tables_d = tables.to_device(dev)?;
                if let Some(m) = &mask_d {
                    mask_d = Some(m.to_device(dev)?);
                }
                cur = dev.clone();
            }
            let layer_mask = match mask {
                AttnMask::Causal => AttnMask::Causal,
                AttnMask::None => AttnMask::None,
                AttnMask::Additive(_) => AttnMask::Additive(mask_d.as_ref().unwrap()),
                AttnMask::AdditiveSliding { window, .. } => AttnMask::AdditiveSliding {
                    additive: mask_d.as_ref().unwrap(),
                    window,
                },
                // Rebuilt per layer from `(q_len, k_len)` on whichever device the layer sits on,
                // so there is nothing to carry across the device hop.
                AttnMask::SlidingCausal { window } => AttnMask::SlidingCausal { window },
            };
            // The layer's *type* picks its RoPE table: a uniform model has one, Gemma 4 has one per
            // type. The window that narrows the mask lives on the attention itself.
            let (cos_d, sin_d) = tables_d.for_type(self.cfg.layer_type(i));
            let mut state = LayerState {
                cache: Some(&mut *cache),
                layer_idx: i,
                shared_kv: &mut shared_kv,
                formulation,
                additive_gqa,
                step,
                narrowing: MaskNarrowing::Causal,
            };
            h = layer.forward(&h, cos_d, sin_d, layer_mask, &mut state)?;
            if let Some(sink) = collect.as_deref_mut() {
                sink.push(h.clone());
            }
        }
        Ok(h)
    }

    /// Final RMSNorm + `lm_head` (+ Gemma-2 logit soft-cap) over hidden states `[batch, n, hidden]`,
    /// giving logits `[batch, n, vocab]`. `n` is `1` for the last-position forward, `seq` for the
    /// all-positions one.
    fn project_logits(&self, h: &Tensor) -> Result<Tensor> {
        let norm = self.require_norm()?;
        let lm_head = self.require_lm_head()?;
        let normed = rms_norm(h, norm, self.cfg.rms_norm_eps as f64)?;
        // When sharded, the final norm sits on the last shard but the LM head may live elsewhere
        // (tied embeddings stay on the first shard); move the small hidden state to the head's device.
        let normed = normed.to_device(&lm_head.device)?;
        let logits = lm_head.projection.forward(&normed)?;
        // Gemma-2 soft-caps the final logits.
        match self.final_softcap {
            Some(c) => Ok(soft_cap(&logits, c)?),
            None => Ok(logits),
        }
    }
}

fn is_bidirectional_all_config(cfg: &ModelConfig) -> bool {
    cfg.gemma4
        .as_deref()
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
        if let Some(reason) = self.layers.iter().find_map(|l| match &l.ffn {
            Ffn::Moe(m) => m.graph_refusal(),
            Ffn::Dense(_) => None,
        }) {
            return Err(reason);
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
        let ids = request.tokens.ids(&self.device)?;
        let embeds = self.embed(&ids)?;
        let (b, s, _) = embeds.dims3()?;
        let _prefill = crate::primitives::prefill_scope(request.prefill);
        let h = self.step_hidden(&embeds, cache)?;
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
            Some(rms_norm(&h, norm, self.cfg.rms_norm_eps as f64)?)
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
            Some(rms_norm(&h, norm, self.cfg.rms_norm_eps as f64)?)
        } else {
            None
        };
        Ok(TreeOutput {
            step: StepOutput { logits, hidden },
            mask_bytes,
        })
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
        self.layers
            .iter()
            .any(|l| matches!(&l.attn, Attention::Gqa(a) if a.sliding_window.is_some()))
            .then_some("sliding-window attention layers cannot verify a tree exactly")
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

/// The per-step plan for the continuous `Throughput` decode's **batched** paged attention (stories
/// 7453 + 7467): the single gather index over every active sequence's pooled token slots, the matching
/// fused-write slot index, and the cumulative key offsets the varlen kernel (and the eager fallback's
/// per-sequence split) read. Built once per step — block tables do not change across layers — and
/// reused by every layer's `forward_per_seq`.
struct ThroughputGather {
    /// Concatenated per-sequence token slots `[Σ lₖ]` (u32) — the one `index_select` index over the
    /// shared pool's per-layer KV tensor.
    index: Tensor,
    /// The fused-write target-slot index `[Σ s, n_kv_heads, head_dim]` (story 7467): each sequence's
    /// newly-reserved slots (in batch order) broadcast across the head/dim columns, so one
    /// [`BlockPool::scatter_write`](crate::primitives::BlockPool::scatter_write) lands this step's whole
    /// batch of new K/V in place — the write-side analogue of `index`.
    write_index: Tensor,
    /// Cumulative key offsets `[b + 1]`: sequence `i` owns gathered rows `cu_k[i] .. cu_k[i+1]`.
    cu_k: Vec<u32>,
    /// Longest cached key run (the varlen kernel's `max_k`). Only the `flash-attn` varlen path reads
    /// it; the eager fallback splits by `cu_k` and never needs it.
    #[cfg_attr(not(feature = "flash-attn"), allow(dead_code))]
    max_k: usize,
}

impl ThroughputGather {
    /// Concatenate every sequence's pooled token slots (in batch order) into the one gather index and
    /// the matching fused-write index, with the cumulative key offsets. `n_kv_heads`/`head_dim` size the
    /// write index's broadcast columns (the GQA values, uniform across the Throughput-eligible layers).
    /// The caches must already have reserved this step's positions.
    fn build(
        caches: &[&mut PagedKvCache],
        n_kv_heads: usize,
        head_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let cols = n_kv_heads * head_dim;
        let mut index: Vec<u32> = Vec::new();
        // The write index repeats each new-token slot across the `cols` head/dim columns the scatter
        // preserves (`scatter_set` needs the index shaped exactly like its source).
        let mut wslots: Vec<u32> = Vec::new();
        let mut cu_k = Vec::with_capacity(caches.len() + 1);
        cu_k.push(0u32);
        let mut acc = 0u32;
        let mut max_k = 0usize;
        for c in caches.iter() {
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
        let index = Tensor::from_vec(index, (acc as usize,), device)?;
        let write_index = Tensor::from_vec(wslots, (total_new, n_kv_heads, head_dim), device)?;
        Ok(Self {
            index,
            write_index,
            cu_k,
            max_k,
        })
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
}

impl LlamaLayer {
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
                census.projections.record(&a.o);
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
            &rms_norm(x, &self.input_ln, self.eps)?,
            cos,
            sin,
            mask,
            state,
        )?;
        self.combine_ffn(x, &attn)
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
            &rms_norm(x, &self.input_ln, self.eps)?,
            cos,
            sin,
            caches,
            gather,
            layer_idx,
        )?;
        self.combine_ffn(x, &attn)
    }

    /// The residual + MLP half shared by both forwards: the Llama pre-norm, or the Gemma-2 4-norm
    /// sandwich when `pre_ff_ln`/`post_ff_ln` are set. `x` is the block input, `attn` the attention out.
    fn combine_ffn(&self, x: &Tensor, attn: &Tensor) -> Result<Tensor> {
        let h = match (&self.pre_ff_ln, &self.post_ff_ln) {
            // Gemma-2 sandwich: post-norm the attention output and the MLP output before each add.
            (Some(pre_ff), Some(post_ff)) => {
                let attn = rms_norm(attn, &self.post_ln, self.eps)?;
                let h = x.broadcast_add(&attn)?;
                let ffn = self.ffn.forward(&rms_norm(&h, pre_ff, self.eps)?)?;
                let ffn = rms_norm(&ffn, post_ff, self.eps)?;
                h.broadcast_add(&ffn)?
            }
            // Llama pre-norm: `post_ln` is the MLP pre-norm. The residual add and the norm are one
            // fused launch on the fused path (sc-24137), bit-identical to the two ops.
            _ => {
                let (h, normed) = rms_norm_residual(x, attn, &self.post_ln, self.eps)?;
                let ffn = self.ffn.forward(&normed)?;
                h.broadcast_add(&ffn)?
            }
        };
        // Gemma 4: `hidden_states *= self.layer_scalar`, after **both** residual adds — it scales
        // the block's whole contribution, residual stream included, not just the MLP branch.
        match &self.layer_scalar {
            Some(s) => Ok(h.broadcast_mul(&s.to_dtype(h.dtype())?)?),
            None => Ok(h),
        }
    }
}

/// A layer's feed-forward network: a dense SwiGLU MLP, or a sparse Mixture-of-Experts bank (the
/// shared [`SparseMoe`] block — Qwen2-MoE, DeepSeek-V2).
enum Ffn {
    Dense(LlamaMlp),
    Moe(SparseMoe),
}

impl Ffn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Ffn::Dense(m) => m.forward(x),
            Ffn::Moe(m) => m.forward(x),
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
struct LlamaAttention {
    qkv: QkvWeights,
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
    /// Whether RoPE uses the interleaved (GPT-J) pairing (GLM-4).
    rope_interleaved: bool,
    /// `Some(w)` ⇒ this layer attends only the `w` most recent keys (Gemma 4 `sliding_attention`,
    /// or symmetric `|q - j| < w` when `bidirectional_sliding`); `None` ⇒ the full prefix.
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
}

impl LlamaAttention {
    /// Project `x` `[b, s, hidden]` into attention-layout `(q, k, v)` — `q` `[b, heads, s, head_dim]`,
    /// `k`/`v` `[b, kv_heads, s, head_dim]` — applying the qkv projections, optional Qwen3 per-head
    /// q/k RMSNorm, RoPE, and the transpose into head-major layout. The shared front half of both the
    /// masked (batched) and per-sequence attention paths; nothing here touches the cache or attends.
    fn project(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);

        // Project, then split into heads in [b, s, heads, head_dim] layout. On a shared-projection
        // layer (`attention_k_eq_v`) the key matmul runs **once** and the value path takes its raw
        // output — K and V still end up different tensors, because only K takes `k_norm` + RoPE and
        // only V takes the scale-free `v_norm`.
        let (q, raw_k, raw_v) = match &self.qkv {
            QkvWeights::Separate(q, kv) => {
                let kv = kv.as_ref().ok_or_else(|| {
                    Error::Msg("attention layer has no key/value projection to run".into())
                })?;
                let (k, v) = kv.forward(x)?;
                (q.forward(x)?, k, v)
            }
            QkvWeights::Fused(qkv) => {
                let values = qkv.forward(x)?;
                let (q, k) = (nh * hd, nkv * hd);
                (
                    values.narrow(2, 0, q)?,
                    values.narrow(2, q, k)?,
                    values.narrow(2, q + k, k)?,
                )
            }
        };
        let mut q = q.reshape((b, s, nh, hd))?;
        let mut k = raw_k.reshape((b, s, nkv, hd))?;
        let v = raw_v.reshape((b, s, nkv, hd))?;

        // Gemma 4's `v_norm`: parameterless, and on the **raw** projection output — never on the
        // k_norm'd or RoPE'd key, even when the projection is shared.
        let v = if self.v_norm {
            rms_norm_unscaled(&v, self.eps)?
        } else {
            v
        };

        // Qwen3 / Gemma 4 per-head q/k RMSNorm over the head_dim axis, then RoPE on q,k (cos/sin
        // broadcast over the head axis) — one fused launch per side on the fused path (sc-24137),
        // bit-identical to the two ops — then -> [b, heads, s, head_dim].
        q = self.norm_rope(&q, self.q_norm.as_ref(), cos, sin)?;
        k = self.norm_rope(&k, self.k_norm.as_ref(), cos, sin)?;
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
        let q = q
            .forward(x)?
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

    /// Project the attended output `[b, heads, s, head_dim]` back to `[b, s, hidden]` through `o`. The
    /// shared back half of both attention paths.
    fn output(&self, attn: &Tensor) -> Result<Tensor> {
        let (b, _nh, s, _hd) = attn.dims4()?;
        let out =
            attn.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, self.num_heads * self.head_dim))?;
        self.o.forward(&out)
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
                return self.output(&out);
            }
            None => {
                let (q, k, v) = self.project(x, cos, sin)?;
                if self.stores_shared_kv {
                    // Publish **this forward's** full-length K/V for the sharing tail, before the
                    // GQA expansion (the tail layer expands with its own group count).
                    state.shared_kv.put(self.layer_kind, (k.clone(), v.clone()));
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
            return self.output(&out);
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
        self.output(&out)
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
            return self.output(&out);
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
        self.output(&out)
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
}

impl MlaAttention {
    fn load(
        w: &Weights,
        lp: impl Fn(&str) -> String,
        cfg: &ModelConfig,
        dtype: DType,
        format: Option<&ProjectionFormat>,
        target_device: Option<&Device>,
    ) -> Result<Self> {
        let mla = cfg.mla.ok_or_else(|| {
            Error::Config("DeepSeek-V2 config missing integer `kv_lora_rank`".into())
        })?;
        let req = |key: String| -> Result<Tensor> { dense_tensor(w, &key, dtype, target_device) };
        let proj = |key: String| -> Result<Projection> {
            projection_from_weights(w, &key, false, dtype, format, target_device)
        };

        // Query: a low-rank `q_a → norm → q_b` when the model has a query LoRA, else a full `q_proj`.
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) =
            if w.contains(&lp("self_attn.q_a_proj.weight")) {
                (
                    None,
                    Some(proj(lp("self_attn.q_a_proj.weight"))?),
                    Some(req(lp("self_attn.q_a_layernorm.weight"))?),
                    Some(proj(lp("self_attn.q_b_proj.weight"))?),
                )
            } else {
                (Some(proj(lp("self_attn.q_proj.weight"))?), None, None, None)
            };

        Ok(Self {
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj: proj(lp("self_attn.kv_a_proj_with_mqa.weight"))?,
            kv_a_layernorm: req(lp("self_attn.kv_a_layernorm.weight"))?,
            kv_b_proj: proj(lp("self_attn.kv_b_proj.weight"))?,
            o_proj: proj(lp("self_attn.o_proj.weight"))?,
            num_heads: cfg.num_heads as usize,
            qk_nope_head_dim: mla.qk_nope_head_dim as usize,
            qk_rope_head_dim: mla.qk_rope_head_dim as usize,
            v_head_dim: mla.v_head_dim as usize,
            kv_lora_rank: mla.kv_lora_rank as usize,
            scale: cfg.attn_scale(),
            eps: cfg.rms_norm_eps as f64,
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
            (Some(qp), _) => qp.forward(x)?,
            (None, Some(qa)) => {
                let c = qa.forward(x)?;
                let c = rms_norm(&c, self.q_a_layernorm.as_ref().unwrap(), self.eps)?;
                self.q_b_proj.as_ref().unwrap().forward(&c)?
            }
            _ => unreachable!("MLA query has either q_proj or q_a/q_b"),
        };
        let q = q.reshape((b, s, nh, qhd))?;
        let q_nope = q.narrow(3, 0, nope)?.contiguous()?;
        let q_pe = q.narrow(3, nope, rope)?.contiguous()?;

        // Shared KV latent + the single MQA rotary key.
        let kv = self.kv_a_proj.forward(x)?; // [b, s, kv_lora_rank + rope]
        let compressed = kv.narrow(2, 0, self.kv_lora_rank)?.contiguous()?;
        let k_pe = kv
            .narrow(2, self.kv_lora_rank, rope)?
            .reshape((b, s, 1, rope))?
            .contiguous()?; // shared across heads
        let compressed = rms_norm(&compressed, &self.kv_a_layernorm, self.eps)?;
        // Up-project to per-head content keys and values: [b, s, nh, nope + vhd].
        let kv = self
            .kv_b_proj
            .forward(&compressed)?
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
        self.o_proj.forward(&out)
    }
}

/// A gated MLP: SwiGLU (`silu`) by default, or GeGLU (`gelu`, the Gemma activation) when `gelu`.
enum GateUp {
    Separate(Projection, Projection),
    Fused(Projection),
}
struct LlamaMlp {
    gate_up: GateUp,
    down: Projection,
    gelu: bool,
}

impl LlamaMlp {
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

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (g, up) = match &self.gate_up {
            GateUp::Separate(gate, up) => (gate.forward(x)?, up.forward(x)?),
            GateUp::Fused(gu) => {
                let values = gu.forward(x)?;
                let k = gu.dims().0 / 2;
                (
                    values.narrow(candle_core::D::Minus1, 0, k)?,
                    values.narrow(candle_core::D::Minus1, k, k)?,
                )
            }
        };
        // SwiGLU is one fused launch on the fused path (sc-24137), bit-identical to `silu · up`;
        // the Gemma GeGLU keeps its op chain.
        let gated = if self.gelu {
            (gelu(&g)? * up)?
        } else {
            swiglu(&g, &up)?
        };
        self.down.forward(&gated)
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

#[cfg(test)]
#[path = "llama/training_precision_tests.rs"]
mod training_precision_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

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
            for layer in &m.layers {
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

                    for (li, layer) in model.layers.iter().enumerate() {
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
                        let attn = a.output(&out).unwrap();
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
                for layer in model.layers.iter() {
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
                    let attn = a.output(&out).unwrap();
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
}
