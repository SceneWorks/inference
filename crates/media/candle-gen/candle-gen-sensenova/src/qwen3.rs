//! The NEO-Unify **dense dual-path Qwen3** backbone — the candle port of `mlx-gen-sensenova`'s
//! `qwen3.rs` (`modeling_qwen3.py`).
//!
//! Each of the 42 decoder layers carries two parallel **dense** transformer stacks: an
//! *understanding* path and a *generation* path (the `_mot_gen` weights). A forward runs on one path
//! at a time, selected by the caller — the reference's `forward_und` / `forward_gen`, which are the
//! paths T2I uses (text prefill on the understanding path, the denoise loop on the generation path).
//!
//! Per-layer attention (head_dim 128) splits each head into a **temporal** half (normed by
//! `q_norm`/`k_norm`) and a **spatial** half (normed by `q_norm_hw`/`k_norm_hw`); the spatial half
//! splits again into height + width. Three independent RoPE rotations are applied — temporal
//! (`rope_theta`), height and width (`rope_theta_hw`) — then concatenated back to 128. K/V are shared
//! GQA (8 KV heads → 32 query heads). Attention is the reference's eager path
//! (matmul → softmax → matmul) under a block-causal mask, so understanding tokens attend causally
//! while a generation image-block (tokens sharing one temporal index) attends bidirectionally within
//! the block. Everything runs at f32 (the candle port recipe — single matmul dtype).
//!
//! Only the **cached** path is wired (the T2I slice's prefill uses a fresh cache, `past == 0`, which
//! equals the full-sequence block-causal forward; the denoise loop uses the same forward use-only).
//! The non-cached `forward_und`, on-the-fly quantization, and the AdaptableLinear seam the mlx
//! provider carries are dropped — this slice is dense f32, T2I only.

use candle_gen::candle_core::{DType, Device, Result as CResult, Tensor};
use candle_gen::candle_nn::{ops, VarBuilder};
use candle_gen::gen_core::attention_budget::AttentionPlan;
use candle_gen::quant::QLinear;
use candle_gen::Result;

use crate::config::NeoChatConfig;
use crate::distill::DistillLora;
use crate::quant::{detect_linear, get_f32};
use candle_gen::attention::repeat_kv;
use candle_gen::rope::{RopeLayout, RopeMath, RopeSpec};

/// NEO-chat Qwen3's RoPE: HF half-split pairs on `[B, S, H, dim]`, full-width `[1, S, dim]` tables,
/// rotated in the activation dtype.
const QWEN3_ROPE: RopeSpec = RopeSpec::split_half(RopeLayout::Bshd).with_math(RopeMath::Native);

/// Disallowed-attention fill for the additive mask (a large finite negative, matching the candle
/// Kolors slice — avoids `-inf` propagation through the softmax kernel).
const MASK_NEG: f32 = -1e30;

/// Which transformer path a forward runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Understanding path (text prefill). The reference `forward_und`.
    Und,
    /// Image-generation path (the `_mot_gen` weights). The reference `forward_gen`.
    Gen,
}

/// Per-layer key/value cache for incremental decode. Each entry holds the already-RoPE'd keys and
/// the raw values in `[B, Hkv, S, D]` layout (kv-head count, pre-GQA-expansion).
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    seq_len: usize,
}

impl KvCache {
    /// Total cached sequence length (the `past` prefix length for the next forward).
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.seq_len
    }

    /// Drop every cached position, keeping one empty slot per layer.
    pub(crate) fn clear(&mut self) {
        self.layers.iter_mut().for_each(|slot| *slot = None);
        self.seq_len = 0;
    }

    /// The bytes the cached keys and values hold.
    pub(crate) fn live_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|(k, v)| (k.elem_count() + v.elem_count()) * k.dtype().size_in_bytes())
            .sum()
    }

    /// Persisting append (`update_cache=True`): concat the new K/V onto layer `i` and store it back.
    fn append(&mut self, i: usize, k: Tensor, v: Tensor) -> CResult<(Tensor, Tensor)> {
        let merged = match self.layers[i].take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        self.layers[i] = Some((merged.0.clone(), merged.1.clone()));
        Ok(merged)
    }

    /// Non-persisting use (`update_cache=False`): concat past + current for this forward only — the
    /// denoise-loop path (each step runs a fresh image block against the frozen text prefix).
    fn extend(&self, i: usize, k: &Tensor, v: &Tensor) -> CResult<(Tensor, Tensor)> {
        match &self.layers[i] {
            Some((pk, pv)) => Ok((Tensor::cat(&[pk, k], 2)?, Tensor::cat(&[pv, v], 2)?)),
            None => Ok((k.clone(), v.clone())),
        }
    }
}

/// Load a bias-less projection from `{prefix}` through the crate's store seam (sc-14249): packed
/// straight from the MLX triple on a q4/q8 tier, else dense at the VarBuilder's store dtype.
fn load_linear_no_bias(vb: &VarBuilder, prefix: &str) -> Result<QLinear> {
    detect_linear(vb, prefix, false)
}

/// The per-path attention weights. The projections are bias-less [`QLinear`]s (dense-bf16 or packed,
/// per tier — sc-14249); the QK-norms are dense `[head_dim/2]` f32 weight vectors.
struct AttnPath {
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    o_proj: QLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    q_norm_hw: Tensor,
    k_norm_hw: Tensor,
}

impl AttnPath {
    /// `attn_prefix` = `…layers.{i}.self_attn`, `s` = the path suffix (`""` or `"_mot_gen"`).
    fn from_weights(vb: &VarBuilder, attn_prefix: &str, s: &str) -> Result<Self> {
        Ok(Self {
            q_proj: load_linear_no_bias(vb, &format!("{attn_prefix}.q_proj{s}"))?,
            k_proj: load_linear_no_bias(vb, &format!("{attn_prefix}.k_proj{s}"))?,
            v_proj: load_linear_no_bias(vb, &format!("{attn_prefix}.v_proj{s}"))?,
            o_proj: load_linear_no_bias(vb, &format!("{attn_prefix}.o_proj{s}"))?,
            q_norm: get_f32(vb, &format!("{attn_prefix}.q_norm{s}.weight"))?,
            k_norm: get_f32(vb, &format!("{attn_prefix}.k_norm{s}.weight"))?,
            q_norm_hw: get_f32(vb, &format!("{attn_prefix}.q_norm_hw{s}.weight"))?,
            k_norm_hw: get_f32(vb, &format!("{attn_prefix}.k_norm_hw{s}.weight"))?,
        })
    }

    /// Merge the distill LoRA into the four projections. Returns the number merged (≤ 4).
    fn merge_distill_lora(
        &mut self,
        lora: &DistillLora,
        attn_prefix: &str,
        s: &str,
    ) -> Result<usize> {
        let mut n = 0;
        for (name, lin) in [
            ("q", &mut self.q_proj),
            ("k", &mut self.k_proj),
            ("v", &mut self.v_proj),
            ("o", &mut self.o_proj),
        ] {
            if let Some(m) = lora.merge_linear(lin, &format!("{attn_prefix}.{name}_proj{s}"))? {
                *lin = m;
                n += 1;
            }
        }
        Ok(n)
    }
}

struct Mlp {
    gate: QLinear,
    up: QLinear,
    down: QLinear,
}

impl Mlp {
    fn from_weights(vb: &VarBuilder, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate: load_linear_no_bias(vb, &format!("{prefix}.gate_proj"))?,
            up: load_linear_no_bias(vb, &format!("{prefix}.up_proj"))?,
            down: load_linear_no_bias(vb, &format!("{prefix}.down_proj"))?,
        })
    }

    /// `forward_upcast`, not `forward`: under a bf16 store the weight is widened to the f32
    /// activation per op, so the matmul stays f32 (sc-14249 Lever A). Inert — an `Arc` clone, byte
    /// identical to `forward` — when the store is already f32, and the packed arms delegate to
    /// `forward` unchanged (they already dequantize to the activation dtype).
    fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let gated = (ops::silu(&self.gate.forward_upcast(x)?)? * self.up.forward_upcast(x)?)?;
        self.down.forward_upcast(&gated)
    }

    /// Merge the distill LoRA into the SwiGLU's three linears. Returns the number merged (≤ 3).
    fn merge_distill_lora(&mut self, lora: &DistillLora, prefix: &str) -> Result<usize> {
        let mut n = 0;
        for (name, lin) in [
            ("gate", &mut self.gate),
            ("up", &mut self.up),
            ("down", &mut self.down),
        ] {
            if let Some(m) = lora.merge_linear(lin, &format!("{prefix}.{name}_proj"))? {
                *lin = m;
                n += 1;
            }
        }
        Ok(n)
    }
}

struct Layer {
    input_ln: Tensor,
    post_ln: Tensor,
    attn_und: AttnPath,
    mlp_und: Mlp,
    gen: Option<GenLayer>,
}

/// One generation-path decoder block. Deferred SenseNova loads construct only a bounded window of
/// these at a time; the understanding half stays resident because VQA/text prefixes need it.
struct GenLayer {
    input_ln: Tensor,
    post_ln: Tensor,
    attn: AttnPath,
    mlp_gen: Mlp,
}

impl Layer {
    fn from_weights(vb: &VarBuilder, prefix: &str, defer_gen: bool) -> Result<Self> {
        let attn = format!("{prefix}.self_attn");
        Ok(Self {
            input_ln: get_f32(vb, &format!("{prefix}.input_layernorm.weight"))?,
            post_ln: get_f32(vb, &format!("{prefix}.post_attention_layernorm.weight"))?,
            attn_und: AttnPath::from_weights(vb, &attn, "")?,
            mlp_und: Mlp::from_weights(vb, &format!("{prefix}.mlp"))?,
            gen: if defer_gen {
                None
            } else {
                Some(GenLayer::from_weights(vb, prefix)?)
            },
        })
    }
}

impl GenLayer {
    fn from_weights(vb: &VarBuilder, prefix: &str) -> Result<Self> {
        let attn = format!("{prefix}.self_attn");
        Ok(Self {
            input_ln: get_f32(vb, &format!("{prefix}.input_layernorm_mot_gen.weight"))?,
            post_ln: get_f32(
                vb,
                &format!("{prefix}.post_attention_layernorm_mot_gen.weight"),
            )?,
            attn: AttnPath::from_weights(vb, &attn, "_mot_gen")?,
            mlp_gen: Mlp::from_weights(vb, &format!("{prefix}.mlp_mot_gen"))?,
        })
    }
}

/// Re-openable generation-path layer source. The retained VarBuilder is mmap/host-backed; a CUDA
/// tensor is constructed only when a window calls [`GenLayer::from_weights`].
struct GenBlockStream {
    vb: VarBuilder<'static>,
    model_prefix: String,
    layers: usize,
    inventory: crate::memory_strategy::CheckpointInventory,
}

impl GenBlockStream {
    fn layer(&self, index: usize) -> Result<GenLayer> {
        self.inventory
            .ensure_unchanged()
            .map_err(|error| candle_gen::CandleError::Msg(error.to_string()))?;
        GenLayer::from_weights(&self.vb, &format!("{}.layers.{index}", self.model_prefix))
    }
}

/// Plain RMSNorm `weight · x / sqrt(mean(x²) + eps)` over the last dim (matches `mlx_rs::fast::rms_norm`
/// and ChatGLM/Qwen RMSNorm — NOT Gemma's `(1 + weight)`). `w` broadcasts over the leading dims.
fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> CResult<Tensor> {
    let last = x.rank() - 1;
    let mean = x.sqr()?.mean_keepdim(last)?; // [.., 1]
    let denom = (mean + eps)?.sqrt()?;
    x.broadcast_div(&denom)?.broadcast_mul(w)
}

/// RoPE cos/sin for arbitrary integer positions over `dim` rotary dims (f32), shaped `[1, S, dim]`.
/// `inv_freq[j] = theta^(-2j/dim)`, `emb = cat(freqs, freqs)`.
fn rope_cos_sin(
    positions: &[i32],
    dim: usize,
    theta: f32,
    device: &Device,
) -> CResult<(Tensor, Tensor)> {
    let half = dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / theta.powf((2 * j) as f32 / dim as f32))
        .collect();
    let s = positions.len();
    let mut emb = Vec::with_capacity(s * dim);
    for &p in positions {
        // cat(freqs, freqs): both halves carry the same `p · inv_freq`.
        for &f in &inv_freq {
            emb.push(p as f32 * f);
        }
        for &f in &inv_freq {
            emb.push(p as f32 * f);
        }
    }
    let emb = Tensor::from_vec(emb, (1, s, dim), device)?;
    Ok((emb.cos()?, emb.sin()?))
}

/// HF half-split rotary: `x·cos + rotate_half(x)·sin`, with `cos`/`sin` `[1,S,dim]` broadcast over the
/// head axis of `x` `[B,S,H,dim]`.
///
/// SW-6129: the shared [`candle_gen::rope::apply_rope`] with [`QWEN3_ROPE`] — fused on CUDA, elsewhere
/// the shared reference chain, op for op this function's former body (`rope_route_tests`).
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> CResult<Tensor> {
    candle_gen::rope::apply_rope(x, cos, sin, &QWEN3_ROPE)
}

/// The dense dual-path Qwen3 backbone: token embeddings, the decoder stack, the dual final norm, and
/// the `lm_head`. The T2I path needs no logits; the understanding path (VQA / interleave) projects
/// the final-normed hidden states through [`lm_head`](Qwen3Backbone::lm_head) to decode text.
pub struct Qwen3Backbone {
    /// The token-embedding table, kept at the **store** dtype (bf16 on a bf16 checkpoint) — at
    /// `[151936, 4096]` it is 1.24 GB bf16 / 2.5 GB f32, so widening the whole table to gather a
    /// handful of rows would give back a real slice of the sc-14249 win. [`Self::embed`] widens the
    /// gathered rows instead, which is the same arithmetic at a rounding-free cost.
    embed_tokens: Tensor,
    /// Output projection to vocab logits. The 8B-MoT ships an untied `lm_head`; a tied config reuses
    /// `embed_tokens`. Stored as a bias-less [`QLinear`] (`hidden @ W.T → [.., vocab]`); dense in
    /// every shipped tier (the packer leaves it, `lm_head`, and the norms full-precision).
    lm_head: QLinear,
    layers: Vec<Layer>,
    gen_stream: Option<GenBlockStream>,
    norm: Tensor,
    norm_gen: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f32,
    rope_theta_hw: f32,
    device: Device,
}

/// Precomputed tri-axis RoPE tables (`(cos, sin)` per temporal/H/W axis) and the additive block mask
/// for a fixed set of position indexes and cache prefix length. Invariant across the denoise steps of
/// a given cache, so the gen-path loop builds one and reuses it for every step (F-139).
pub struct RopeMask {
    cos_t: Tensor,
    sin_t: Tensor,
    cos_h: Tensor,
    sin_h: Tensor,
    cos_w: Tensor,
    sin_w: Tensor,
    mask: Tensor,
    n_tokens: usize,
}

impl Qwen3Backbone {
    /// Build from a checkpoint, `prefix` = the `language_model` namespace (e.g. `"language_model"`).
    pub fn from_weights(vb: &VarBuilder, cfg: &NeoChatConfig, prefix: &str) -> Result<Self> {
        Self::build(vb, cfg, prefix, None)
    }

    /// Build with an optional generation-path block stream. Understanding blocks, embeddings and
    /// final norms remain resident; `_mot_gen` block weights stay absent until a forward window.
    pub(crate) fn from_weights_with_deferred_gen(
        vb: &VarBuilder<'static>,
        cfg: &NeoChatConfig,
        prefix: &str,
        inventory: crate::memory_strategy::CheckpointInventory,
    ) -> Result<Self> {
        let model_prefix = format!("{prefix}.model");
        let stream = GenBlockStream {
            vb: vb.clone(),
            model_prefix,
            layers: cfg.llm.num_hidden_layers,
            inventory,
        };
        Self::build(vb, cfg, prefix, Some(stream))
    }

    fn build(
        vb: &VarBuilder,
        cfg: &NeoChatConfig,
        prefix: &str,
        gen_stream: Option<GenBlockStream>,
    ) -> Result<Self> {
        let model = format!("{prefix}.model");
        let defer_gen = gen_stream.is_some();
        let layers = (0..cfg.llm.num_hidden_layers)
            .map(|i| Layer::from_weights(vb, &format!("{model}.layers.{i}"), defer_gen))
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens = vb.get_unchecked(&format!("{model}.embed_tokens.weight"))?;
        // The 8B-MoT ships an untied `lm_head` (`{prefix}.lm_head.weight`); a tied config reuses the
        // token-embedding matrix (`hidden @ embed_tokens.T`). Either way it is a bias-less
        // projection. The tied arm wraps the store-dtype table directly — `forward_upcast` widens it
        // per call exactly as the untied arm's dense weight, so the two stay equivalent.
        let lm_head = if cfg.tie_word_embeddings {
            QLinear::from_dense(candle_gen::quant::DenseLinear::Linear(
                candle_gen::candle_nn::Linear::new(embed_tokens.clone(), None),
            ))
        } else {
            load_linear_no_bias(vb, &format!("{prefix}.lm_head"))?
        };
        Ok(Self {
            embed_tokens,
            lm_head,
            layers,
            gen_stream,
            norm: get_f32(vb, &format!("{model}.norm.weight"))?,
            norm_gen: get_f32(vb, &format!("{model}.norm_mot_gen.weight"))?,
            num_heads: cfg.llm.num_attention_heads,
            num_kv_heads: cfg.llm.num_key_value_heads,
            head_dim: cfg.llm.head_dim(),
            eps: cfg.llm.rms_norm_eps,
            rope_theta: cfg.llm.rope_theta,
            rope_theta_hw: cfg.llm.rope_theta_hw,
            device: vb.device().clone(),
        })
    }

    /// Token embedding for a single sequence: `ids` `[S]` → `[1, S, hidden]`.
    pub fn embed(&self, ids: &[i32]) -> CResult<Tensor> {
        let s = ids.len();
        let idx: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.embed_ids(&Tensor::from_vec(idx, (s,), &self.device)?)
    }

    /// [`embed`](Self::embed) of ids already on the device: a `u32` tensor of any shape holding one
    /// sequence's `S` ids (flattened) → `[1, S, hidden]`.
    pub(crate) fn embed_ids(&self, ids: &Tensor) -> CResult<Tensor> {
        let idx = ids.flatten_all()?;
        let s = idx.dim(0)?;
        // Gather at the store dtype, THEN widen the `[s, hidden]` rows — under a bf16 store this is
        // the whole embedding path's dtype boundary, and it is exact (bf16 → f32 widening loses
        // nothing). Widening the table first would allocate the full 2.5 GB f32 copy for the same
        // numbers. A no-op `Arc` clone when the store is already f32.
        let g =
            __model_proof_output!(self.embed_tokens.index_select(&idx, 0))?.to_dtype(DType::F32)?; // [s, hidden]
        let h = self.embed_tokens.dim(1)?;
        g.reshape((1, s, h))
    }

    /// Project final-normed hidden states `[.., hidden]` to vocab logits `[.., vocab]`
    /// (`hidden @ lm_head.T`). The understanding path slices the kept hidden row before calling this
    /// so the projection materializes a `[.., 1, vocab]` row, not the whole prefix.
    pub fn lm_head(&self, hidden: &Tensor) -> CResult<Tensor> {
        self.lm_head.forward_upcast(hidden)
    }

    /// Merge the 8-step distill LoRA into every layer's **generation-path** attention projections +
    /// SwiGLU (`*_mot_gen`); the understanding path is untouched. Returns the total linears merged
    /// (`7 · layers` when the LoRA carries every target).
    pub fn merge_distill_lora(&mut self, lora: &DistillLora, prefix: &str) -> Result<usize> {
        if self.gen_stream.is_some() {
            return Err(candle_gen::CandleError::Msg(
                "sensenova: a deferred generation stack cannot merge a runtime distill LoRA; use a pre-merged fast tier"
                    .into(),
            ));
        }
        let mut n = 0;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let attn = format!("{prefix}.model.layers.{i}.self_attn");
            let gen = layer.gen.as_mut().expect("eager generation layer");
            n += gen.attn.merge_distill_lora(lora, &attn, "_mot_gen")?;
            let mlp = format!("{prefix}.model.layers.{i}.mlp_mot_gen");
            n += gen.mlp_gen.merge_distill_lora(lora, &mlp)?;
        }
        Ok(n)
    }

    /// The device the backbone's tensors live on.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// A fresh empty cache (one slot per decoder layer).
    pub fn new_cache(&self) -> KvCache {
        KvCache {
            layers: (0..self.layers.len()).map(|_| None).collect(),
            seq_len: 0,
        }
    }

    /// Request-planned incremental decode. Bounded attention carries typed between-chunk
    /// cancellation; `transformer_window` applies only to [`Path::Gen`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cached_planned(
        &self,
        embeds: &Tensor,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        path: Path,
        cache: &mut KvCache,
        append: bool,
        attention: AttentionPlan<'_>,
        transformer_window: Option<usize>,
    ) -> Result<Tensor> {
        let rm = self.prepare_rope_mask(temporal, height, width, cache.len())?;
        self.forward_prepared_planned(
            embeds,
            &rm,
            path,
            cache,
            append,
            attention,
            transformer_window,
        )
    }

    /// Build the tri-axis RoPE tables + block mask for `(temporal, height, width)` at cache prefix
    /// length `past`. Hoisted so the denoise loop builds it once per cache and reuses it (F-139).
    pub fn prepare_rope_mask(
        &self,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        past: usize,
    ) -> CResult<RopeMask> {
        let dt = self.head_dim / 2;
        let dhw = self.head_dim / 4;
        let (cos_t, sin_t) = rope_cos_sin(temporal, dt, self.rope_theta, &self.device)?;
        let (cos_h, sin_h) = rope_cos_sin(height, dhw, self.rope_theta_hw, &self.device)?;
        let (cos_w, sin_w) = rope_cos_sin(width, dhw, self.rope_theta_hw, &self.device)?;
        let mask = cached_block_mask(past, temporal, &self.device)?;
        Ok(RopeMask {
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            mask,
            n_tokens: temporal.len(),
        })
    }

    /// The decoder stack over `embeds` using a prebuilt [`RopeMask`]. The `RopeMask`'s `past` must
    /// match `cache.len()` (true within a denoise run — use-only `append = false` leaves it fixed).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_planned(
        &self,
        embeds: &Tensor,
        rm: &RopeMask,
        path: Path,
        cache: &mut KvCache,
        append: bool,
        attention: AttentionPlan<'_>,
        transformer_window: Option<usize>,
    ) -> Result<Tensor> {
        let mut hidden = embeds.clone();
        match path {
            Path::Und => {
                for (i, layer) in self.layers.iter().enumerate() {
                    hidden = self.apply_layer(
                        hidden,
                        &layer.input_ln,
                        &layer.post_ln,
                        &layer.attn_und,
                        &layer.mlp_und,
                        rm,
                        cache,
                        i,
                        append,
                        attention,
                    )?;
                }
            }
            Path::Gen => {
                if let Some(stream) = &self.gen_stream {
                    let window = transformer_window.unwrap_or(stream.layers).max(1);
                    for first in (0..stream.layers).step_by(window) {
                        if attention.is_cancelled() {
                            return Err(candle_gen::CandleError::Canceled);
                        }
                        let count = window.min(stream.layers - first);
                        let materialized = (first..first + count)
                            .map(|index| stream.layer(index).map(|layer| (index, layer)))
                            .collect::<Result<Vec<_>>>()?;
                        for (i, layer) in &materialized {
                            hidden = self.apply_layer(
                                hidden,
                                &layer.input_ln,
                                &layer.post_ln,
                                &layer.attn,
                                &layer.mlp_gen,
                                rm,
                                cache,
                                *i,
                                append,
                                attention,
                            )?;
                        }
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )?;
                        drop(materialized);
                    }
                    stream
                        .inventory
                        .ensure_unchanged()
                        .map_err(candle_gen::CandleError::from)?;
                } else {
                    for (i, layer) in self.layers.iter().enumerate() {
                        let gen = layer.gen.as_ref().expect("eager generation layer");
                        hidden = self.apply_layer(
                            hidden,
                            &gen.input_ln,
                            &gen.post_ln,
                            &gen.attn,
                            &gen.mlp_gen,
                            rm,
                            cache,
                            i,
                            append,
                            attention,
                        )?;
                    }
                }
            }
        }
        if append {
            cache.seq_len += rm.n_tokens;
        }
        let final_norm = match path {
            Path::Und => &self.norm,
            Path::Gen => &self.norm_gen,
        };
        Ok(rms_norm(&hidden, final_norm, self.eps)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_layer(
        &self,
        hidden: Tensor,
        input_ln: &Tensor,
        post_ln: &Tensor,
        attn: &AttnPath,
        mlp: &Mlp,
        rm: &RopeMask,
        cache: &mut KvCache,
        layer_idx: usize,
        append: bool,
        attention: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let normed = rms_norm(&hidden, input_ln, self.eps)?;
        let attn_out =
            self.attention_cached(&normed, attn, rm, cache, layer_idx, append, attention)?;
        let hidden = (hidden + attn_out)?;
        let normed = rms_norm(&hidden, post_ln, self.eps)?;
        Ok((hidden + mlp.forward(&normed)?)?)
    }

    /// Cached attention: project the new tokens, RoPE q/k, merge with the cache, GQA-expand, attend.
    #[allow(clippy::too_many_arguments)]
    fn attention_cached(
        &self,
        x: &Tensor,
        a: &AttnPath,
        rm: &RopeMask,
        cache: &mut KvCache,
        layer_idx: usize,
        append: bool,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let hd = self.head_dim;

        // q/k: project + reshape + temporal/spatial norm + tri-axis RoPE, then to [B,H,S,D].
        // Every projection here is `forward_upcast` (sc-14249): bf16-stored weight widened to the
        // f32 activation per op, so the attention math is unchanged at half the resident weight.
        let q = self
            .qk_rope(
                &a.q_proj.forward_upcast(x)?,
                b,
                s,
                self.num_heads,
                &a.q_norm,
                &a.q_norm_hw,
                rm,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .qk_rope(
                &a.k_proj.forward_upcast(x)?,
                b,
                s,
                self.num_kv_heads,
                &a.k_norm,
                &a.k_norm_hw,
                rm,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let v = a
            .v_proj
            .forward_upcast(x)?
            .reshape((b, s, self.num_kv_heads, hd))?
            .transpose(1, 2)?
            .contiguous()?;

        // Merge with the cache (persist or use-only), then GQA-expand the full K/V.
        let (k_all, v_all) = if append {
            cache.append(layer_idx, k, v)?
        } else {
            cache.extend(layer_idx, &k, &v)?
        };
        let groups = self.num_heads / self.num_kv_heads;
        let k_all = repeat_kv(&k_all, groups)?;
        let v_all = repeat_kv(&v_all, groups)?;

        let scale = 1.0 / (hd as f64).sqrt();
        // i32-overflow guard (sc-11154 / F-081): an image-bearing VQA/interleave prefill can reach
        // ~8.2k tokens, so the `[B, H, S, past+S]` scores tensor overflows `i32::MAX` (`H·S² > 2.15e9`)
        // — candle's CUDA kernels index scores with i32 and silently corrupt the tail, yielding wrong
        // answers. Chunk over the query rows via the shared helper; the additive mask is
        // `[1,1,S_new, past+S_new]` (dim-2 == the new-query length, narrowed per chunk). Single
        // un-chunked pass (byte-identical) below budget, exact fused `softmax_last_dim` preserved.
        let out = candle_gen::sdpa_planned_bhsd(
            &q,
            &k_all,
            &v_all,
            scale,
            Some(&rm.mask),
            ops::softmax_last_dim,
            plan,
        )?; // [B,H,S,D]
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * hd))?;
        Ok(a.o_proj.forward_upcast(&out)?)
    }

    /// Project→reshape→(temporal/spatial split)→norm halves→rope(t,h,w)→concat. `proj` is the
    /// already-projected `[B, S, H·head_dim]` tensor.
    #[allow(clippy::too_many_arguments)]
    fn qk_rope(
        &self,
        proj: &Tensor,
        b: usize,
        s: usize,
        heads: usize,
        norm_t: &Tensor,
        norm_hw: &Tensor,
        rm: &RopeMask,
    ) -> CResult<Tensor> {
        let hd = self.head_dim;
        let dt = hd / 2;
        let dhw = hd / 4;
        let x = proj.reshape((b, s, heads, hd))?;
        let t = x.narrow(3, 0, dt)?.contiguous()?; // temporal half [.., 64]
        let sp = x.narrow(3, dt, dt)?.contiguous()?; // spatial half [.., 64]
        let t = rms_norm(&t, norm_t, self.eps)?;
        let hw = rms_norm(&sp, norm_hw, self.eps)?;
        let h = hw.narrow(3, 0, dhw)?.contiguous()?; // height [.., 32]
        let w = hw.narrow(3, dhw, dhw)?.contiguous()?; // width [.., 32]
        let t = apply_rope(&t, &rm.cos_t, &rm.sin_t)?;
        let h = apply_rope(&h, &rm.cos_h, &rm.sin_h)?;
        let w = apply_rope(&w, &rm.cos_w, &rm.sin_w)?;
        Tensor::cat(&[&t, &h, &w], 3)
    }
}

/// Cached additive mask `[1,1,S_new, past+S_new]` (0 / `MASK_NEG`). New query row `r` attends every
/// cached column (`j < past`), and new column `c` iff `temporal[r] == temporal[c]` (same image block
/// → bidirectional) **or** `c <= r` (causal). With `past == 0` this is the full block-causal mask.
fn cached_block_mask(past: usize, temporal: &[i32], device: &Device) -> CResult<Tensor> {
    let q = temporal.len();
    let k = past + q;
    let mut data = vec![0f32; q * k];
    for r in 0..q {
        for j in 0..k {
            let allowed = if j < past {
                true
            } else {
                let c = j - past;
                temporal[r] == temporal[c] || c <= r
            };
            if !allowed {
                data[r * k + j] = MASK_NEG;
            }
        }
    }
    Tensor::from_vec(data, (1, 1, q, k), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    #[test]
    fn cached_block_mask_text_prefix_is_causal() {
        // past=0, all-distinct temporal → plain causal mask (j <= i allowed).
        let m = cached_block_mask(0, &[0, 1, 2], &Device::Cpu)
            .unwrap()
            .reshape((3, 3))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(m[0][1], MASK_NEG); // future masked
        assert_eq!(m[1][0], 0.0); // past attended
        assert_eq!(m[2][2], 0.0); // self attended
    }

    #[test]
    fn cached_block_mask_image_block_is_bidirectional() {
        // An image block: all tokens share temporal index 5, sitting after a 1-token text prefix.
        let m = cached_block_mask(1, &[5, 5, 5], &Device::Cpu)
            .unwrap()
            .reshape((3, 4))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        // Column 0 is the cached text prefix — always attended.
        for row in &m {
            assert_eq!(row[0], 0.0);
        }
        // Within the block (cols 1..4) every token sees every other (same temporal → bidirectional).
        for row in &m {
            assert_eq!(row[1], 0.0);
            assert_eq!(row[2], 0.0);
            assert_eq!(row[3], 0.0);
        }
    }
}

#[cfg(test)]
mod rope_route_tests {
    use super::*;

    /// The pre-SW-6129 `apply_rope`, verbatim (the oracle).
    fn former(x: &Tensor, cos: &Tensor, sin: &Tensor) -> CResult<Tensor> {
        let d = x.dim(3)?;
        let half = d / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], 3)?; // rotate_half = cat(-x2, x1)
        let cos = cos.unsqueeze(2)?; // [1,S,1,dim]
        let sin = sin.unsqueeze(2)?;
        x.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?
    }
    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        v.to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The real `rope_cos_sin` tables (the temporal 64-wide part and a 32-wide spatial part).
    fn tables(s: usize, dim: usize, dt: DType, dev: &Device) -> (Tensor, Tensor) {
        let pos: Vec<i32> = (0..s as i32).map(|p| p * 3 % 17).collect();
        let (c, sn) = rope_cos_sin(&pos, dim, 1_000_000.0, dev).unwrap();
        (c.to_dtype(dt).unwrap(), sn.to_dtype(dt).unwrap())
    }

    /// SW-6129: the shared route is bit-identical to the former private chain on CPU, f32 / bf16 /
    /// f16, over the narrowed-contiguous q/k parts `qk_rope` rotates.
    #[test]
    fn shared_rope_matches_the_former_private_chain() {
        let dev = Device::Cpu;
        for dim in [64usize, 32] {
            for dt in [DType::F32, DType::BF16, DType::F16] {
                let (cos, sin) = tables(13, dim, dt, &dev);
                let x = Tensor::randn(0f32, 1.0, (2, 13, 4, dim), &dev).unwrap();
                let x = x.to_dtype(dt).unwrap();
                let got = apply_rope(&x, &cos, &sin).unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&former(&x, &cos, &sin).unwrap()),
                    "{dt:?} {dim}"
                );
            }
        }
    }

    /// CUDA bf16 smoke: the Qwen3 RoPE route takes the fused kernel, bit-identical to the shared
    /// reference (switch off) and to the former private chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _rope = ROPE_PATH.guard(Some(true));
        const CALLS: u64 = 1;
        // SenseNova-U1 (Qwen3-8B-shaped): 32 heads, the 64-wide temporal part, 4096 tokens.
        let (cos, sin) = tables(4096, 64, DType::BF16, &dev);
        let x = Tensor::randn(0f32, 1.0, (1, 4096, 32, 64), &dev).unwrap();
        let x = x.to_dtype(DType::BF16).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let on = apply_rope(&x, &cos, &sin).unwrap();
        let c = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((c.fused, c.reference_total()), (CALLS, 0), "{c}");
        ROPE_PATH.set_enabled(Some(false));
        let off = apply_rope(&x, &cos, &sin).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        assert_eq!(bits(&on), bits(&off));
        assert_eq!(bits(&on), bits(&former(&x, &cos, &sin).unwrap()));
    }
}
