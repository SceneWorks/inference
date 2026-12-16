//! The NEO-Unify **dense dual-path Qwen3** backbone (sc-3182) — port of `modeling_qwen3.py`.
//!
//! Each of the 42 decoder layers carries two parallel **dense** transformer stacks: an
//! *understanding* path and a *generation* path (the `_mot_gen` weights). A forward runs on one
//! path at a time, selected by the `image_gen_indicators` mask — the reference's `forward_und`
//! (all-understanding tokens) and `forward_gen` (all-generation tokens). Those are the paths T2I
//! generation and text/understanding actually use, and the ones validated bit-near here.
//!
//! Per-layer attention (head_dim 128) splits each head into a **temporal** half (normed by
//! `q_norm`/`k_norm`) and a **spatial** half (normed by `q_norm_hw`/`k_norm_hw`); the spatial half
//! splits again into height + width. Three independent RoPE rotations are applied — temporal
//! (`rope_theta`), height and width (`rope_theta_hw`) — then concatenated back to 128. K/V are
//! shared GQA (8 KV heads → 32 query heads). Attention is the reference's eager path
//! (matmul → f32 softmax → matmul) under a block-causal mask, so understanding tokens attend
//! causally while a generation image-block (tokens sharing one temporal index) attends
//! bidirectionally within the block.
//!
//! NOTE — the reference's *mixed*-token attention (both understanding and generation tokens in one
//! forward) references undefined locals (`query_states_h`/`key_states_h`) and never norms the
//! temporal half, so it cannot run; only the pure paths are real. Mixed-token handling (for
//! interleaved generation) is resolved in sc-3190, where the correct behaviour is defined.

use mlx_rs::fast::rms_norm;
use mlx_rs::ops::{add, concatenate_axis, matmul, split};
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::attention::{
    sdpa_budgeted_bhsd, AttentionOp, AttentionPlan, AttnInputs, AttnMask, AttnPolicy, AttnScale,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagTextShift};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::nn::{repeat_kv, swiglu};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Quant, Result};

// Shared on-device decode primitives (sc-7159): the growing-concat KV cache, the standard-RoPE
// table builder, and the half-split rotation. The bespoke dual-path / dual-theta-MRoPE / block-mask
// runtime stays local; only the leaves (cache storage, cos/sin table, rotate-half) are delegated.
// The `KvCache` trait is brought in anonymously (for `update`/`offset`) so it doesn't clash with the
// `KvCache` type alias re-exported below.
use mlx_llm::primitives::{apply_rope as mll_apply_rope, ContiguousKvCache, KvCache as _, Rope};

use crate::config::NeoChatConfig;
use crate::distill::lora_delta;

/// Map an mlx-llm primitive error onto the gen-core contract error (the shared decode primitives
/// return `mlx_llm::Result`; this crate works in `mlx_gen::Result`).
fn mll<E: std::fmt::Display>(e: E) -> Error {
    Error::Msg(e.to_string())
}

/// Re-export the shared KV cache under the crate's historical name so the AR runtime + denoise loops
/// (`runtime.rs`, `t2i.rs`) keep naming one type. The persisting `update_cache=True` append is the
/// trait's [`ContiguousKvCache::update`]; the non-persisting `update_cache=False` denoise read is
/// `extend_use_only`.
pub type KvCache = ContiguousKvCache;

/// Non-persisting cache use (`update_cache=False`): concat the cached prefix with this step's K/V for
/// this forward only, leaving the shared cache unchanged. The denoise loop runs a fresh image block
/// against the frozen text prefix every step without polluting the cache. The persisting counterpart
/// is the shared [`ContiguousKvCache::update`]. Returns the full `[B,Hkv,S_all,D]` K/V.
fn extend_use_only(
    cache: &ContiguousKvCache,
    layer: usize,
    k: &Array,
    v: &Array,
) -> Result<(Array, Array)> {
    match cache.peek(layer).map_err(mll)? {
        Some((pk, pv)) => Ok((
            concatenate_axis(&[&pk, k], 2)?,
            concatenate_axis(&[&pv, v], 2)?,
        )),
        None => Ok((k.clone(), v.clone())),
    }
}

/// Which transformer path a forward runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Understanding path (text / image input). The reference `forward_und`.
    Und,
    /// Image-generation path (the `_mot_gen` weights). The reference `forward_gen`.
    Gen,
}

/// `y = x · Wᵀ` for a stored `[out, in]` bias-less Linear.
fn matmul_t(x: &Array, w: &Array) -> Result<Array> {
    Ok(matmul(x, w.t())?)
}

fn require(w: &Weights, key: &str) -> Result<Array> {
    Ok(w.require(key)?.clone())
}

/// A bias-less Linear from a stored `[out, in]` weight, as a quantizable [`AdaptableLinear`]
/// (dense bf16 forward == the previous `matmul_t`; `quantize` swaps in a `quantized_matmul` base).
///
/// Packed-detect (Group-B, sc-8771): routed through the shared [`mlx_gen::quant::lin`], which loads
/// **packed** (Q4/Q8) when a `{base}.scales` sibling is present (a pre-quantized turnkey) and
/// **dense** otherwise. Both callers (`AttnPath` / `Mlp`) pass a full `{…}.weight` key, so strip that
/// suffix to the base the shared loader expects; every backbone projection is bias-less. A packed
/// snapshot's later `.quantize` call is a no-op on an already-quantized base, so the model loader's
/// `spec.quantize` path is left untouched.
fn linear(w: &Weights, key: &str) -> Result<AdaptableLinear> {
    let base = key
        .strip_suffix(".weight")
        .ok_or_else(|| Error::Msg(format!("sensenova: linear key must end in .weight: {key}")))?;
    crate::quant::lin(w, base, false, crate::quant::GROUP_SIZE)
}

/// The per-path attention weights (one of understanding / generation). The projections are
/// quantizable; the QK-norms stay dense (small, precision-sensitive).
struct AttnPath {
    q_proj: AdaptableLinear,
    k_proj: AdaptableLinear,
    v_proj: AdaptableLinear,
    o_proj: AdaptableLinear,
    q_norm: Array,
    k_norm: Array,
    q_norm_hw: Array,
    k_norm_hw: Array,
}

impl AttnPath {
    /// `attn_prefix` = `…layers.{i}.self_attn`, `s` = the path suffix (`""` or `"_mot_gen"`).
    fn from_weights(w: &Weights, attn_prefix: &str, s: &str) -> Result<Self> {
        Ok(Self {
            q_proj: linear(w, &format!("{attn_prefix}.q_proj{s}.weight"))?,
            k_proj: linear(w, &format!("{attn_prefix}.k_proj{s}.weight"))?,
            v_proj: linear(w, &format!("{attn_prefix}.v_proj{s}.weight"))?,
            o_proj: linear(w, &format!("{attn_prefix}.o_proj{s}.weight"))?,
            q_norm: require(w, &format!("{attn_prefix}.q_norm{s}.weight"))?,
            k_norm: require(w, &format!("{attn_prefix}.k_norm{s}.weight"))?,
            q_norm_hw: require(w, &format!("{attn_prefix}.q_norm_hw{s}.weight"))?,
            k_norm_hw: require(w, &format!("{attn_prefix}.k_norm_hw{s}.weight"))?,
        })
    }

    /// Quantize the four projections in place (Q4/Q8, group 64).
    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.q_proj.quantize(bits, None)?;
        self.k_proj.quantize(bits, None)?;
        self.v_proj.quantize(bits, None)?;
        self.o_proj.quantize(bits, None)
    }

    /// Merge the distill LoRA (sc-3192) into the four projections. `attn_prefix` =
    /// `…layers.{i}.self_attn`, `s` = the path suffix (`"_mot_gen"` — the LoRA touches only the
    /// generation path). Returns the number of projections merged (≤ 4; absent targets are skipped).
    fn merge_distill_lora(&mut self, lora: &Weights, attn_prefix: &str, s: &str) -> Result<usize> {
        let mut n = 0;
        for (proj, lin) in [
            ("q", &mut self.q_proj),
            ("k", &mut self.k_proj),
            ("v", &mut self.v_proj),
            ("o", &mut self.o_proj),
        ] {
            if let Some(delta) = lora_delta(lora, &format!("{attn_prefix}.{proj}_proj{s}"))? {
                lin.merge_dense_delta(&delta)?;
                n += 1;
            }
        }
        Ok(n)
    }
}

struct Mlp {
    gate: AdaptableLinear,
    up: AdaptableLinear,
    down: AdaptableLinear,
}

impl Mlp {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate: linear(w, &format!("{prefix}.gate_proj.weight"))?,
            up: linear(w, &format!("{prefix}.up_proj.weight"))?,
            down: linear(w, &format!("{prefix}.down_proj.weight"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let gated = swiglu(&self.gate.forward(x)?, &self.up.forward(x)?)?;
        self.down.forward(&gated)
    }

    /// Quantize the SwiGLU's three linears in place.
    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.gate.quantize(bits, None)?;
        self.up.quantize(bits, None)?;
        self.down.quantize(bits, None)
    }

    /// Merge the distill LoRA (sc-3192) into the SwiGLU's three linears. `prefix` =
    /// `…layers.{i}.mlp_mot_gen` (the LoRA touches only the generation-path MLP). Returns the number
    /// of linears merged (≤ 3).
    fn merge_distill_lora(&mut self, lora: &Weights, prefix: &str) -> Result<usize> {
        let mut n = 0;
        for (proj, lin) in [
            ("gate", &mut self.gate),
            ("up", &mut self.up),
            ("down", &mut self.down),
        ] {
            if let Some(delta) = lora_delta(lora, &format!("{prefix}.{proj}_proj"))? {
                lin.merge_dense_delta(&delta)?;
                n += 1;
            }
        }
        Ok(n)
    }
}

struct Layer {
    input_ln: Array,
    post_ln: Array,
    attn_und: AttnPath,
    mlp_und: Mlp,
    gen: Option<GenLayer>,
}

struct GenLayer {
    input_ln: Array,
    post_ln: Array,
    attn: AttnPath,
    mlp: Mlp,
}

impl Layer {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let attn = format!("{prefix}.self_attn");
        Ok(Self {
            input_ln: require(w, &format!("{prefix}.input_layernorm.weight"))?,
            post_ln: require(w, &format!("{prefix}.post_attention_layernorm.weight"))?,
            attn_und: AttnPath::from_weights(w, &attn, "")?,
            mlp_und: Mlp::from_weights(w, &format!("{prefix}.mlp"))?,
            gen: Some(GenLayer::from_weights(w, prefix)?),
        })
    }

    fn from_weights_deferred(w: &Weights, prefix: &str) -> Result<Self> {
        let attn = format!("{prefix}.self_attn");
        Ok(Self {
            input_ln: require(w, &format!("{prefix}.input_layernorm.weight"))?,
            post_ln: require(w, &format!("{prefix}.post_attention_layernorm.weight"))?,
            attn_und: AttnPath::from_weights(w, &attn, "")?,
            mlp_und: Mlp::from_weights(w, &format!("{prefix}.mlp"))?,
            gen: None,
        })
    }

    /// Quantize both paths' attention projections + SwiGLU linears in place.
    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attn_und.quantize(bits)?;
        self.mlp_und.quantize(bits)?;
        if let Some(gen) = &mut self.gen {
            gen.quantize(bits)?;
        }
        Ok(())
    }
}

impl GenLayer {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            input_ln: require(w, &format!("{prefix}.input_layernorm_mot_gen.weight"))?,
            post_ln: require(
                w,
                &format!("{prefix}.post_attention_layernorm_mot_gen.weight"),
            )?,
            attn: AttnPath::from_weights(w, &format!("{prefix}.self_attn"), "_mot_gen")?,
            mlp: Mlp::from_weights(w, &format!("{prefix}.mlp_mot_gen"))?,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attn.quantize(bits)?;
        self.mlp.quantize(bits)
    }
}

#[derive(Clone)]
struct GenBlockStream {
    artifact: crate::memory_strategy::PinnedArtifact,
    base: String,
    n_blocks: usize,
    quant: Option<Quant>,
}

impl GenBlockStream {
    fn open(&self) -> Result<Weights> {
        self.artifact.open_weights()
    }

    fn materialize(&self, view: &mut Weights, index: usize) -> Result<GenLayer> {
        if index >= self.n_blocks {
            return Err(Error::Msg(format!(
                "sensenova gen block {index} is outside the {}-block stack",
                self.n_blocks
            )));
        }
        let mut layer = GenLayer::from_weights(view, &format!("{}.{index}", self.base))?;
        // Read this block's bytes on the CPU stream now, before its quantize/forward is encoded; left
        // lazy, the window's `eval` makes Metal command buffers wait on the disk read (sc-24245).
        view.materialize_accessed()?;
        if let Some(quant) = self.quant {
            layer.quantize(quant.bits())?;
        }
        view.remove_accessed();
        Ok(layer)
    }
}

/// RoPE cos/sin for arbitrary integer positions over `dim` rotary dims (f32), shaped `[1, S, dim]`.
///
/// Delegates to the shared [`Rope::standard`] + [`Rope::cos_sin_at`] (sc-7159): `Rope::standard`'s
/// `inv_freq[j] = theta^(-2j/dim)` and `cos_sin_at`'s NeoX `cat(freqs, freqs)` layout are byte-for-
/// byte the prior hand-rolled `Qwen3RotaryEmbedding` table (a 1×1·1×half matmul reduces to the same
/// per-element products as the host scalar multiply). SenseNova's tri-axis RoPE composes three of
/// these at **two thetas** (`rope_theta` over `head_dim/2` for the temporal axis; `rope_theta_hw`
/// over `head_dim/4` for height + width) — that dual-theta / per-axis-dim construction is *not* the
/// single-theta `mrope_section` stitch [`Rope::mrope_cos_sin`] models, so the consolidation is onto
/// the per-axis `cos_sin_at` leaf, not the M-RoPE helper. The three rotations are concatenated by
/// the caller in [`Qwen3Backbone::qk_rope`].
fn rope_cos_sin(positions: &[i32], dim: usize, theta: f32) -> Result<(Array, Array)> {
    Rope::standard(dim as i32, theta)
        .cos_sin_at(positions, Dtype::Float32)
        .map_err(mll)
}

/// HF half-split rotary: `x*cos + rotate_half(x)*sin`, with `cos`/`sin` `[1,S,dim]` broadcast over
/// the head axis of `x` `[B,S,H,dim]`. Delegates to the shared NeoX [`mll_apply_rope`] (sc-7159):
/// `cos`/`sin` span the full rotary `dim` of the sub-tensor (`rd == head_dim`), so it takes the
/// half-split branch — identical to the prior hand-rolled `cat(-x2, x1)` rotation.
fn apply_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    mll_apply_rope(x, cos, sin, false).map_err(mll)
}

/// The dense dual-path Qwen3 backbone: embeddings, the decoder stack, the dual final norm, and the
/// `lm_head` (its own tensor, or the tied `embed_tokens` weight when `tie_word_embeddings`).
pub struct Qwen3Backbone {
    embed_tokens: Array,
    layers: Vec<Layer>,
    norm: Array,
    norm_gen: Array,
    lm_head: Array,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    eps: f32,
    rope_theta: f32,
    rope_theta_hw: f32,
    gen_stream: Option<GenBlockStream>,
}

/// Precomputed tri-axis RoPE tables (`(cos, sin)` per temporal/H/W axis) and the additive block
/// mask for a fixed set of position indexes and cache prefix length. These are invariant across the
/// denoise steps of a given cache (the indexes and `past` don't change in use-only mode), so the
/// gen-path denoise loops build one per cache via [`Qwen3Backbone::prepare_rope_mask`] and reuse it
/// for every step instead of rebuilding inside each `predict_v` call — the mask alone is a CPU
/// `q × (past+q)` f32 fill, ~1–5M entries at 1024² (F-139).
pub struct RopeMask {
    cos_t: Array,
    sin_t: Array,
    cos_h: Array,
    sin_h: Array,
    cos_w: Array,
    sin_w: Array,
    mask: Array,
    /// Every row shares one temporal index — one bidirectional image block, so each row sees every
    /// cached and every new column (the generation step's shape, which NAG requires).
    single_block: bool,
}

/// The negative prefix of a NAG render: the negative prompt (with the same source images) prefilled
/// on the understanding path into its own cache, with its temporal positions moved so the
/// positive image block sees it at the offsets a separate negative run would
/// ([`NagTextShift::keep_positive`]). Built once per render and read by every step and image.
pub struct NegativePrefix {
    cache: KvCache,
    layers: usize,
    positive_temporal: usize,
}

impl NegativePrefix {
    /// Prefix rows the image block reads.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.cache.offset() as usize
    }

    /// The image block's temporal index this prefix is laid out against.
    pub fn positive_temporal(&self) -> usize {
        self.positive_temporal
    }

    /// Bytes the retained keys and values hold.
    pub fn bytes(&self) -> u64 {
        self.cache.bytes()
    }

    /// Layer `index`'s retained `(keys, values)`, `[B, Hkv, S, D]`.
    pub fn layer(&self, index: usize) -> Result<Option<(Array, Array)>> {
        self.cache.peek(index).map_err(mll)
    }
}

/// NAG on a generation-path forward: the negative prefix and the resolved parameters.
#[derive(Clone, Copy)]
pub struct NagGuide<'a> {
    pub prefix: &'a NegativePrefix,
    pub config: &'a NagConfig,
}

/// The NAG layout of the image block's call: `k = [positive prefix, image block, negative prefix]`.
pub fn nag_cached_prefix_layout(
    positive_prefix: usize,
    target: usize,
    negative_prefix: usize,
) -> Result<NagLayout> {
    NagLayout::cached_prefix(positive_prefix, target, negative_prefix)
        .map_err(|error| Error::Msg(format!("sensenova NAG: {error}")))
}

/// Temporal positions of a negative prefix laid out against the positive image block: every row
/// moves by `keep_positive(positive_temporal, negative_temporal)`, where each temporal is the image
/// block index its own run would use (`max(t) + 1`). Height and width rows do not move — the image
/// block's height and width do not depend on the prefix length.
pub fn shifted_temporal(temporal: &[i32], positive_temporal: usize) -> Result<Vec<i32>> {
    let negative_temporal = temporal.iter().max().map_or(0, |max| *max as usize + 1);
    let shift = NagTextShift::keep_positive(positive_temporal, negative_temporal);
    temporal
        .iter()
        .map(|t| {
            i32::try_from(i64::from(*t) + shift).map_err(|_| {
                Error::Msg(format!(
                    "sensenova NAG: temporal position {t} shifted by {shift} overflows"
                ))
            })
        })
        .collect()
}

fn single_block(temporal: &[i32]) -> bool {
    temporal.windows(2).all(|pair| pair[0] == pair[1])
}

impl Qwen3Backbone {
    /// Build from a checkpoint, `prefix` = the `language_model` namespace (e.g. `"language_model"`).
    pub fn from_weights(w: &Weights, cfg: &NeoChatConfig, prefix: &str) -> Result<Self> {
        let model = format!("{prefix}.model");
        let layers = (0..cfg.llm.num_hidden_layers)
            .map(|i| Layer::from_weights(w, &format!("{model}.layers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens = require(w, &format!("{model}.embed_tokens.weight"))?;
        // Tied embeddings share the token-embedding matrix as the output projection (`logits =
        // hidden @ embed_tokens.T`), so no `lm_head` tensor exists in the checkpoint — matching what
        // `config`/`expected_keys` already model (F-138). The 8B-MoT ships an untied `lm_head`; this
        // branch keeps the backbone in sync with the other two layers for a tied NEO checkpoint.
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            require(w, &format!("{prefix}.lm_head.weight"))?
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm: require(w, &format!("{model}.norm.weight"))?,
            norm_gen: require(w, &format!("{model}.norm_mot_gen.weight"))?,
            lm_head,
            num_heads: cfg.llm.num_attention_heads as i32,
            num_kv_heads: cfg.llm.num_key_value_heads as i32,
            head_dim: cfg.llm.head_dim() as i32,
            eps: cfg.llm.rms_norm_eps,
            rope_theta: cfg.llm.rope_theta,
            rope_theta_hw: cfg.llm.rope_theta_hw,
            gen_stream: None,
        })
    }

    /// Build the deferred load shape: understanding weights stay resident for prefix/VQA/text
    /// work, while the generation half of every dual-path block is reopened in bounded windows only
    /// during denoise.
    pub fn from_weights_deferred(
        w: &Weights,
        cfg: &NeoChatConfig,
        prefix: &str,
        artifact: crate::memory_strategy::PinnedArtifact,
        quant: Option<Quant>,
    ) -> Result<Self> {
        let model = format!("{prefix}.model");
        let layers = (0..cfg.llm.num_hidden_layers)
            .map(|i| Layer::from_weights_deferred(w, &format!("{model}.layers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens = require(w, &format!("{model}.embed_tokens.weight"))?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            require(w, &format!("{prefix}.lm_head.weight"))?
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm: require(w, &format!("{model}.norm.weight"))?,
            norm_gen: require(w, &format!("{model}.norm_mot_gen.weight"))?,
            lm_head,
            num_heads: cfg.llm.num_attention_heads as i32,
            num_kv_heads: cfg.llm.num_key_value_heads as i32,
            head_dim: cfg.llm.head_dim() as i32,
            eps: cfg.llm.rms_norm_eps,
            rope_theta: cfg.llm.rope_theta,
            rope_theta_hw: cfg.llm.rope_theta_hw,
            gen_stream: Some(GenBlockStream {
                artifact,
                base: format!("{model}.layers"),
                n_blocks: cfg.llm.num_hidden_layers,
                quant,
            }),
        })
    }

    /// Token embedding: `input_ids` `[B,S]` int32 → `[B,S,hidden]`.
    pub fn embed(&self, input_ids: &Array) -> Result<Array> {
        let sh = input_ids.shape().to_vec();
        let flat = input_ids.reshape(&[-1])?;
        let g = self.embed_tokens.take_axis(&flat, 0)?;
        let h = self.embed_tokens.shape()[1];
        Ok(g.reshape(&[sh[0], sh[1], h])?)
    }

    /// Project final hidden states `[B,S,hidden]` → logits `[B,S,vocab]`.
    pub fn lm_head(&self, hidden: &Array) -> Result<Array> {
        matmul_t(hidden, &self.lm_head)
    }

    /// Quantize the decoder stack to Q4/Q8 (group 64) — every layer's attention projections and
    /// SwiGLU linears on **both** the understanding and generation paths (the bulk of the 8B
    /// params). The token embedding, `lm_head`, RMSNorms, and QK-norms stay dense (precision-
    /// sensitive / not Linears). Weights are bf16-native on disk, so the packing byte-matches the
    /// reference `nn.quantize`.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for layer in &mut self.layers {
            layer.quantize(bits)?;
        }
        Ok(())
    }

    /// Merge the 8-step distill LoRA (sc-3192) into every layer's **generation-path** attention
    /// projections + SwiGLU (`*_mot_gen`); the understanding path is untouched. `prefix` is the
    /// `language_model` namespace (matching [`Qwen3Backbone::from_weights`]). Must run before
    /// [`Qwen3Backbone::quantize`] (the merge seam errors on a quantized base). Returns the total
    /// number of linears merged (`7 · layers` when the LoRA carries every target).
    pub fn merge_distill_lora(&mut self, lora: &Weights, prefix: &str) -> Result<usize> {
        let mut n = 0;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let gen = layer.gen.as_mut().ok_or_else(|| {
                Error::Unsupported(
                    "sensenova: a runtime distill-LoRA merge requires resident generation blocks"
                        .to_owned(),
                )
            })?;
            let attn = format!("{prefix}.model.layers.{i}.self_attn");
            n += gen.attn.merge_distill_lora(lora, &attn, "_mot_gen")?;
            let mlp = format!("{prefix}.model.layers.{i}.mlp_mot_gen");
            n += gen.mlp.merge_distill_lora(lora, &mlp)?;
        }
        Ok(n)
    }

    /// Run the full stack on a single path. `embeds` `[B,S,hidden]`; `temporal`/`height`/`width`
    /// are the three position rows (each length `S`).
    ///
    /// PARITY ORACLE (test-only): this dense, un-cached forward is the reference the cached production
    /// path ([`Self::forward_cached`] / [`Self::forward_prepared`]) is validated against — the runtime
    /// denoise loops use the cached path, not this one. It stays `pub` only because the integration
    /// tests (`tests/backbone_parity.rs`, `tests/runtime_parity.rs`, `tests/quant_smoke.rs`) live in
    /// separate crates and need to reach it; it is not a runtime entry point.
    pub fn forward_path(
        &self,
        embeds: &Array,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        path: Path,
    ) -> Result<Array> {
        // Three RoPE bases over the head_dim split: temporal (head_dim/2), height & width
        // (head_dim/4 each).
        let dt = (self.head_dim / 2) as usize;
        let dhw = (self.head_dim / 4) as usize;
        let (cos_t, sin_t) = rope_cos_sin(temporal, dt, self.rope_theta)?;
        let (cos_h, sin_h) = rope_cos_sin(height, dhw, self.rope_theta_hw)?;
        let (cos_w, sin_w) = rope_cos_sin(width, dhw, self.rope_theta_hw)?;
        let mask = block_causal_mask(temporal)?;

        let mut hidden = embeds.clone();
        for layer in &self.layers {
            let (input_ln, post_ln, attn, mlp) = match path {
                Path::Und => (
                    &layer.input_ln,
                    &layer.post_ln,
                    &layer.attn_und,
                    &layer.mlp_und,
                ),
                Path::Gen => {
                    let gen = layer.gen.as_ref().ok_or_else(|| {
                        Error::Unsupported(
                            "sensenova: deferred generation blocks require a windowed forward"
                                .to_owned(),
                        )
                    })?;
                    (&gen.input_ln, &gen.post_ln, &gen.attn, &gen.mlp)
                }
            };
            // Attention sub-block.
            let normed = rms_norm(&hidden, input_ln, self.eps)?;
            let attn_out = self.attention(
                &normed, attn, &cos_t, &sin_t, &cos_h, &sin_h, &cos_w, &sin_w, &mask,
            )?;
            hidden = add(&hidden, &attn_out)?;
            // MLP sub-block.
            let normed = rms_norm(&hidden, post_ln, self.eps)?;
            hidden = add(&hidden, &mlp.forward(&normed)?)?;
        }

        let final_norm = match path {
            Path::Und => &self.norm,
            Path::Gen => &self.norm_gen,
        };
        Ok(rms_norm(&hidden, final_norm, self.eps)?)
    }

    /// A fresh empty cache (one slot per decoder layer). The shared growing-concat
    /// [`ContiguousKvCache`] is the byte-for-byte equivalent of the prior hand-rolled per-layer
    /// `concat`-on-the-sequence-axis cache (the deliberate O(n²) HF `DynamicCache` mirror, F-141);
    /// cached length is now tracked by [`ContiguousKvCache::offset`] rather than a separate field.
    pub fn new_cache(&self) -> KvCache {
        ContiguousKvCache::new(self.layers.len())
    }

    /// The cached counterpart of [`Qwen3Backbone::forward_path`] — the incremental-decode forward
    /// that backs the AR runtime (sc-3187) and the denoise loop (sc-3188).
    ///
    /// `embeds` `[B, S_new, hidden]` are the **new** tokens; `temporal`/`height`/`width` are their
    /// `(t,h,w)` positions (each length `S_new`). Attention runs the `S_new` queries against the
    /// `cache.offset() + S_new` cached-plus-new keys under a mask that lets every new token see all
    /// cached context (the reference's all-zero past block) and applies block-causal masking within
    /// the new tokens (same temporal index → bidirectional, else causal). When `append` is true the
    /// new K/V is persisted (text decode); when false it is used for this forward only (the
    /// `update_cache=False` denoise path). Returns the final-normed hidden states `[B, S_new,
    /// hidden]`; the caller applies [`Qwen3Backbone::lm_head`] for logits.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached(
        &self,
        embeds: &Array,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        path: Path,
        cache: &mut KvCache,
        append: bool,
    ) -> Result<Array> {
        self.forward_cached_budgeted(
            embeds,
            temporal,
            height,
            width,
            path,
            cache,
            append,
            AttentionPlan::UNBOUNDED,
        )
    }

    /// [`Self::forward_cached`] with an explicit request-scoped attention plan. This is used by
    /// every production SenseNova route, including understanding/VQA/interleave forwards; the
    /// unqualified wrapper remains for parity fixtures and callers that deliberately select the
    /// resident path.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached_budgeted(
        &self,
        embeds: &Array,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        path: Path,
        cache: &mut KvCache,
        append: bool,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        let rm = self.prepare_rope_mask(temporal, height, width, cache.offset())?;
        self.forward_prepared_budgeted(embeds, &rm, path, cache, append, attention)
    }

    /// Build the tri-axis RoPE tables + block mask for `(temporal, height, width)` position indexes
    /// at cache prefix length `past`. Hoisted out of [`Self::forward_cached`] so the denoise loops can
    /// build it once per cache and reuse it across all steps (F-139); see [`RopeMask`].
    pub fn prepare_rope_mask(
        &self,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        past: i32,
    ) -> Result<RopeMask> {
        let dt = (self.head_dim / 2) as usize;
        let dhw = (self.head_dim / 4) as usize;
        let (cos_t, sin_t) = rope_cos_sin(temporal, dt, self.rope_theta)?;
        let (cos_h, sin_h) = rope_cos_sin(height, dhw, self.rope_theta_hw)?;
        let (cos_w, sin_w) = rope_cos_sin(width, dhw, self.rope_theta_hw)?;
        let mask = cached_block_mask(past, temporal)?;
        Ok(RopeMask {
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            mask,
            single_block: single_block(temporal),
        })
    }

    /// Prefill a NAG negative prefix: `embeds` with its own `(temporal, height, width)` rows, the
    /// temporal rows moved against the positive image block at `positive_temporal`
    /// ([`shifted_temporal`]). The pass is the understanding-path prefill a separate negative run
    /// makes; no image-block row ever reaches it.
    pub fn prefill_negative_prefix(
        &self,
        embeds: &Array,
        temporal: &[i32],
        height: &[i32],
        width: &[i32],
        positive_temporal: usize,
        attention: AttentionPlan<'_>,
    ) -> Result<NegativePrefix> {
        let shifted = shifted_temporal(temporal, positive_temporal)?;
        let mut cache = self.new_cache();
        self.forward_cached_budgeted(
            embeds,
            &shifted,
            height,
            width,
            Path::Und,
            &mut cache,
            true,
            attention,
        )?;
        Ok(NegativePrefix {
            cache,
            layers: self.layers.len(),
            positive_temporal,
        })
    }

    /// The decoder stack over `embeds` using a prebuilt [`RopeMask`]. Identical to [`Self::forward_cached`]
    /// once the RoPE/mask are built; split out so the per-step builds can be hoisted (F-139). The
    /// `RopeMask`'s `past` must match `cache.offset()` — true within a denoise run (use-only `append =
    /// false` leaves the cache length fixed).
    pub fn forward_prepared(
        &self,
        embeds: &Array,
        rm: &RopeMask,
        path: Path,
        cache: &mut KvCache,
        append: bool,
    ) -> Result<Array> {
        self.forward_prepared_budgeted(embeds, rm, path, cache, append, AttentionPlan::UNBOUNDED)
    }

    /// [`Self::forward_prepared`] with an explicit shared attention plan. The production denoise
    /// paths select a bounded plan per request; the wrapper preserves resident/unbounded behavior
    /// for parity fixtures and callers without request memory.
    pub fn forward_prepared_budgeted(
        &self,
        embeds: &Array,
        rm: &RopeMask,
        path: Path,
        cache: &mut KvCache,
        append: bool,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_prepared_memory(embeds, rm, path, cache, append, attention, None, false)
    }

    /// Request-memory-aware prepared forward. On a deferred load, every generation forward uses
    /// the re-openable stream: an explicit `window` bounds it; `None` uses one all-covering window,
    /// preserving resident selection semantics while still respecting the requested load shape.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_memory(
        &self,
        embeds: &Array,
        rm: &RopeMask,
        path: Path,
        cache: &mut KvCache,
        append: bool,
        attention: AttentionPlan<'_>,
        window: Option<usize>,
        calibration_stream_fault: bool,
    ) -> Result<Array> {
        self.forward_prepared_guided(
            embeds,
            rm,
            path,
            cache,
            append,
            attention,
            window,
            calibration_stream_fault,
            None,
        )
    }

    /// [`Self::forward_prepared_memory`] with NAG on the image block: every generation layer's
    /// attention reads `nag`'s negative prefix through the shared op. Only a use-only
    /// generation-path forward of one image block is guided; anything else is refused.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_guided(
        &self,
        embeds: &Array,
        rm: &RopeMask,
        path: Path,
        cache: &mut KvCache,
        append: bool,
        attention: AttentionPlan<'_>,
        window: Option<usize>,
        calibration_stream_fault: bool,
        nag: Option<NagGuide<'_>>,
    ) -> Result<Array> {
        if let Some(nag) = nag {
            if path != Path::Gen || append || !rm.single_block {
                return Err(Error::Unsupported(
                    "sensenova NAG guides only a use-only generation-path image block".into(),
                ));
            }
            if nag.prefix.layers != self.layers.len() {
                return Err(Error::Msg(format!(
                    "sensenova NAG: negative prefix has {} layers, backbone has {}",
                    nag.prefix.layers,
                    self.layers.len()
                )));
            }
        }
        if path == Path::Gen {
            if let Some(stream) = &self.gen_stream {
                if append {
                    return Err(Error::Unsupported(
                        "sensenova: deferred generation blocks are denoise-only (append=false)"
                            .to_owned(),
                    ));
                }
                let window = window.unwrap_or(stream.n_blocks);
                let plan = mlx_gen::block_residency::BlockPlan::new(stream.n_blocks, window)?;
                let uncancellable = CancelFlag::default();
                let cancel = attention.cancel.unwrap_or(&uncancellable);
                let hidden = mlx_gen::block_residency::run_windowed(
                    &plan,
                    cancel,
                    embeds.clone(),
                    || stream.open(),
                    |mut hidden, view, range| {
                        for i in range {
                            let layer = stream.materialize(view, i)?;
                            if calibration_stream_fault && i == 0 {
                                return Err(Error::Msg(
                                    "sensenova: calibration fault after Gen block materialization"
                                        .to_owned(),
                                ));
                            }
                            hidden = self
                                .forward_gen_layer(hidden, &layer, rm, cache, i, attention, nag)?;
                        }
                        Ok(hidden)
                    },
                    |hidden: &Array| {
                        MlxExecPolicy::new().materialize(hidden)?;
                        // MLX weights are lazy: the source must remain the verified file until all
                        // tensors in this window have actually materialized, immediately before the
                        // shared runner releases the window and clears its allocator cache.
                        stream
                            .artifact
                            .ensure_unchanged()
                            .map_err(|error| Error::Msg(error.to_string()))
                    },
                )?;
                return Ok(rms_norm(&hidden, &self.norm_gen, self.eps)?);
            }
            if window.is_some() {
                return Err(Error::Unsupported(
                    "sensenova: bounded transformer residency requires DeferredMaterialization"
                        .to_owned(),
                ));
            }
        }

        let mut hidden = embeds.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            match path {
                Path::Und => {
                    let normed = rms_norm(&hidden, &layer.input_ln, self.eps)?;
                    let attn_out = self.attention_cached(
                        &normed,
                        &layer.attn_und,
                        &rm.cos_t,
                        &rm.sin_t,
                        &rm.cos_h,
                        &rm.sin_h,
                        &rm.cos_w,
                        &rm.sin_w,
                        &rm.mask,
                        cache,
                        i,
                        append,
                        attention,
                        None,
                    )?;
                    hidden = add(&hidden, &attn_out)?;
                    let normed = rms_norm(&hidden, &layer.post_ln, self.eps)?;
                    hidden = add(&hidden, &layer.mlp_und.forward(&normed)?)?;
                }
                Path::Gen => {
                    let gen = layer.gen.as_ref().ok_or_else(|| {
                        Error::Unsupported(
                            "sensenova: deferred generation blocks require the stream".to_owned(),
                        )
                    })?;
                    hidden = self.forward_gen_layer(hidden, gen, rm, cache, i, attention, nag)?;
                }
            }
        }
        // When persisting, the shared cache already advanced its sequence axis inside each layer's
        // `update` (and reports the new length via `offset()`); no separate length bookkeeping needed.

        let final_norm = match path {
            Path::Und => &self.norm,
            Path::Gen => &self.norm_gen,
        };
        Ok(rms_norm(&hidden, final_norm, self.eps)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_gen_layer(
        &self,
        mut hidden: Array,
        layer: &GenLayer,
        rm: &RopeMask,
        cache: &mut KvCache,
        index: usize,
        attention: AttentionPlan<'_>,
        nag: Option<NagGuide<'_>>,
    ) -> Result<Array> {
        let normed = rms_norm(&hidden, &layer.input_ln, self.eps)?;
        let attn_out = self.attention_cached(
            &normed,
            &layer.attn,
            &rm.cos_t,
            &rm.sin_t,
            &rm.cos_h,
            &rm.sin_h,
            &rm.cos_w,
            &rm.sin_w,
            &rm.mask,
            cache,
            index,
            false,
            attention,
            nag,
        )?;
        hidden = add(&hidden, &attn_out)?;
        let normed = rms_norm(&hidden, &layer.post_ln, self.eps)?;
        add(&hidden, &layer.mlp.forward(&normed)?).map_err(Error::from)
    }

    /// Cached attention: project the new tokens, RoPE q/k, merge with the cache, GQA-expand, attend.
    #[allow(clippy::too_many_arguments)]
    fn attention_cached(
        &self,
        x: &Array,
        a: &AttnPath,
        cos_t: &Array,
        sin_t: &Array,
        cos_h: &Array,
        sin_h: &Array,
        cos_w: &Array,
        sin_w: &Array,
        mask: &Array,
        cache: &mut KvCache,
        layer_idx: usize,
        append: bool,
        attention: AttentionPlan<'_>,
        nag: Option<NagGuide<'_>>,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        let hd = self.head_dim;

        // q/k: project + reshape + temporal/spatial norm + tri-axis RoPE, then to [B,H,S,D].
        let q = self
            .qk_rope(
                &a.q_proj.forward(x)?,
                b,
                s,
                self.num_heads,
                &a.q_norm,
                &a.q_norm_hw,
                cos_t,
                sin_t,
                cos_h,
                sin_h,
                cos_w,
                sin_w,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .qk_rope(
                &a.k_proj.forward(x)?,
                b,
                s,
                self.num_kv_heads,
                &a.k_norm,
                &a.k_norm_hw,
                cos_t,
                sin_t,
                cos_h,
                sin_h,
                cos_w,
                sin_w,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = a
            .v_proj
            .forward(x)?
            .reshape(&[b, s, self.num_kv_heads, hd])?
            .transpose_axes(&[0, 2, 1, 3])?;

        // Merge with the cache (persist or use-only), then GQA-expand the full K/V. The persisting
        // path is the shared cache's `update` (`update_cache=True`); the denoise use-only path is the
        // local `extend_use_only` adapter (the shared trait has no non-persisting read).
        let (k_all, v_all) = if append {
            cache.update(layer_idx, &k, &v).map_err(mll)?
        } else {
            extend_use_only(cache, layer_idx, &k, &v)?
        };
        let groups = self.num_heads / self.num_kv_heads;
        let scale = (hd as f32).powf(-0.5);
        if let Some(nag) = nag {
            // The image block sees every cached and every block column (`single_block`), so the
            // additive mask is all zeros and the shared op needs none.
            let (negative_k, negative_v) = nag.prefix.layer(layer_idx)?.ok_or_else(|| {
                Error::Msg(format!(
                    "sensenova NAG: negative prefix layer {layer_idx} is empty"
                ))
            })?;
            let keys = k_all.shape()[2] as usize;
            let layout = nag_cached_prefix_layout(
                keys - s as usize,
                s as usize,
                negative_k.shape()[2] as usize,
            )?;
            let k_all = mlx_gen::qkv::repeat_kv(
                &concatenate_axis(&[&k_all, &negative_k], 2)?,
                groups,
                mlx_gen::qkv::RotationAxes::HeadMajor,
            )?;
            let v_all = mlx_gen::qkv::repeat_kv(
                &concatenate_axis(&[&v_all, &negative_v], 2)?,
                groups,
                mlx_gen::qkv::RotationAxes::HeadMajor,
            )?;
            let out = mlx_gen::nag::attend(
                AttnInputs::new(&q, &k_all, &v_all).with_nag(AttnNag {
                    layout: &layout,
                    config: nag.config,
                }),
                AttnPolicy::dense()
                    .with_plan(attention)
                    .with_scale(AttnScale::Explicit(scale)),
            )?;
            let out = out
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, s, self.num_heads * hd])?;
            return a.o_proj.forward(&out);
        }
        let k_all = mlx_gen::qkv::repeat_kv(&k_all, groups, mlx_gen::qkv::RotationAxes::HeadMajor)?;
        let v_all = mlx_gen::qkv::repeat_kv(&v_all, groups, mlx_gen::qkv::RotationAxes::HeadMajor)?;

        // Preserve the historical eager kernel exactly unless rung 3 was selected. The shared MLX
        // helper uses fused SDPA even when its budget does not split, which is mathematically
        // equivalent but not byte-identical to SenseNova's reference eager softmax path.
        let out = if attention.budget.is_unbounded() {
            AttentionOp::attend_eager_precise_f32_bhsd(
                &q,
                &k_all,
                &v_all,
                scale,
                AttnMask::Additive(mask),
                None,
            )?
        } else {
            sdpa_budgeted_bhsd(&q, &k_all, &v_all, scale, Some(mask), attention)?
        };
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, self.num_heads * hd])?;
        a.o_proj.forward(&out)
    }

    /// Un-cached full-sequence attention — the [`Self::forward_path`] parity oracle's inner op (the
    /// production path uses [`Self::attention_cached`]). Only reached via `forward_path`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        x: &Array,
        a: &AttnPath,
        cos_t: &Array,
        sin_t: &Array,
        cos_h: &Array,
        sin_h: &Array,
        cos_w: &Array,
        sin_w: &Array,
        mask: &Array,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        let hd = self.head_dim;

        // q/k: project, reshape to heads, split temporal/spatial, norm each half, rope, concat.
        let q = self.qk_rope(
            &a.q_proj.forward(x)?,
            b,
            s,
            self.num_heads,
            &a.q_norm,
            &a.q_norm_hw,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
        )?;
        let k = self.qk_rope(
            &a.k_proj.forward(x)?,
            b,
            s,
            self.num_kv_heads,
            &a.k_norm,
            &a.k_norm_hw,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
        )?;
        // v: project + reshape only (no norm, no rope).
        let v = a
            .v_proj
            .forward(x)?
            .reshape(&[b, s, self.num_kv_heads, hd])?;

        // GQA expand, then [B,H,S,D].
        let groups = self.num_heads / self.num_kv_heads;
        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = repeat_kv(&k, groups)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = repeat_kv(&v, groups)?.transpose_axes(&[0, 2, 1, 3])?;

        // Eager attention (matmul → f32 softmax → matmul), matching the reference's eager path.
        let scale = (hd as f32).powf(-0.5);
        let out = AttentionOp::attend_eager_precise_f32_bhsd(
            &q,
            &k,
            &v,
            scale,
            AttnMask::Additive(mask),
            None,
        )?; // [B,H,S,D]
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, self.num_heads * hd])?;
        a.o_proj.forward(&out)
    }

    /// Project→reshape→(temporal/spatial split)→norm halves→rope(t,h,w)→concat. `proj` is the
    /// already-projected `[B, S, H*head_dim]` tensor.
    #[allow(clippy::too_many_arguments)]
    fn qk_rope(
        &self,
        proj: &Array,
        b: i32,
        s: i32,
        heads: i32,
        norm_t: &Array,
        norm_hw: &Array,
        cos_t: &Array,
        sin_t: &Array,
        cos_h: &Array,
        sin_h: &Array,
        cos_w: &Array,
        sin_w: &Array,
    ) -> Result<Array> {
        let x = proj.reshape(&[b, s, heads, self.head_dim])?;
        let halves = split(&x, 2, 3)?; // temporal | spatial, each head_dim/2
        let t = rms_norm(&halves[0], norm_t, self.eps)?;
        let hw = rms_norm(&halves[1], norm_hw, self.eps)?;
        let hw_parts = split(&hw, 2, 3)?; // height | width, each head_dim/4
        let t = apply_rope(&t, cos_t, sin_t)?;
        let h = apply_rope(&hw_parts[0], cos_h, sin_h)?;
        let w = apply_rope(&hw_parts[1], cos_w, sin_w)?;
        concatenate_axis(&[&t, &h, &w], 3).map_err(Error::from)
    }
}

/// Cached additive mask `[1,1,S_new, past+S_new]` (0 / -inf). New query row `r` attends to: every
/// cached column (`j < past` — the reference's all-zero past block), and new column `c` iff
/// `temporal[r] == temporal[c]` (same image block → bidirectional) **or** `c <= r` (causal). With
/// `past == 0` this is exactly [`block_causal_mask`].
fn cached_block_mask(past: i32, temporal: &[i32]) -> Result<Array> {
    let q = temporal.len();
    let past = past as usize;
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
                data[r * k + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, 1, q as i32, k as i32]))
}

/// Block-causal additive mask `[1,1,S,S]` (0 / -inf): token `i` attends to `j` iff
/// `temporal[i] == temporal[j]` (same image block → bidirectional) **or** `j <= i` (causal).
fn block_causal_mask(temporal: &[i32]) -> Result<Array> {
    let s = temporal.len();
    let mut data = vec![0f32; s * s];
    for i in 0..s {
        for j in 0..s {
            let allowed = temporal[i] == temporal[j] || j <= i;
            if !allowed {
                data[i * s + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, 1, s as i32, s as i32]))
}

#[cfg(test)]
mod nag_tests {
    use super::*;
    use crate::text::{image_indexes, text_indexes};

    /// Temporal rows of an edit prefix: 3 text rows, one 2x2 source-image block at temporal 3, then
    /// `text_after` text rows.
    fn edit_rows(text_after: usize) -> [Vec<i32>; 3] {
        let mut rows = [vec![0, 1, 2], vec![0; 3], vec![0; 3]];
        for (h, w) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            rows[0].push(3);
            rows[1].push(h);
            rows[2].push(w);
        }
        for t in 0..text_after as i32 {
            rows[0].push(4 + t);
            rows[1].push(0);
            rows[2].push(0);
        }
        rows
    }

    /// The negative prefix moves only its temporal rows, so every offset to the positive image block
    /// is the one a separate negative run has to its own block.
    #[test]
    fn shifted_temporal_keeps_separate_run_offsets_to_the_positive_block() {
        let negative = edit_rows(2);
        let negative_block = 6usize;
        assert_eq!(negative[0].iter().max(), Some(&5));
        for positive_block in [12usize, 6, 4] {
            let shifted = shifted_temporal(&negative[0], positive_block).unwrap();
            for (moved, own) in shifted.iter().zip(&negative[0]) {
                assert_eq!(
                    positive_block as i32 - moved,
                    negative_block as i32 - own,
                    "positive block {positive_block}"
                );
            }
        }
        assert_eq!(shifted_temporal(&negative[0], 6).unwrap(), negative[0]);
        assert!(shifted_temporal(&[0, i32::MAX - 1], usize::MAX >> 1).is_err());
    }

    #[test]
    fn nag_layout_is_positive_prefix_image_block_then_negative_prefix() {
        let layout = nag_cached_prefix_layout(11, 6, 9).unwrap();
        assert_eq!(layout.query_rows(), 6);
        assert_eq!(layout.key_rows(), 11 + 6 + 9);
        assert_eq!(layout, NagLayout::cached_prefix(11, 6, 9).unwrap());
    }

    /// NAG needs every image-block row to see every column; only one temporal block does.
    #[test]
    fn only_one_bidirectional_block_is_guided() {
        assert!(single_block(&image_indexes(2, 3, 9).0));
        assert!(single_block(&[]));
        assert!(!single_block(&[0, 1, 2]));
        assert!(!single_block(&edit_rows(0)[0]));
    }

    /// The synthetic two-layer SenseNova backbone this crate commits, with its vocabulary size.
    fn fixture() -> (Qwen3Backbone, i32) {
        let w = Weights::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/runtime_golden.safetensors"
        ))
        .unwrap();
        let m = |k: &str| w.metadata(k).unwrap().to_string();
        let llm = serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": m("hidden_size").parse::<u64>().unwrap(),
            "intermediate_size": m("intermediate_size").parse::<u64>().unwrap(),
            "num_hidden_layers": m("num_hidden_layers").parse::<u64>().unwrap(),
            "num_attention_heads": m("num_attention_heads").parse::<u64>().unwrap(),
            "num_key_value_heads": m("num_key_value_heads").parse::<u64>().unwrap(),
            "head_dim": m("head_dim").parse::<u64>().unwrap(),
            "rms_norm_eps": m("rms_norm_eps").parse::<f64>().unwrap(),
            "rope_theta": m("rope_theta").parse::<f64>().unwrap(),
            "rope_theta_hw": m("rope_theta_hw").parse::<f64>().unwrap(),
            "vocab_size": m("vocab_size").parse::<u64>().unwrap(),
            "attention_bias": false,
        });
        let v = serde_json::json!({ "model_type": "neo_chat", "tie_word_embeddings": false, "llm_config": llm, "vision_config": {} });
        let cfg = NeoChatConfig::from_config_json(&v).unwrap();
        let model = Qwen3Backbone::from_weights(&w, &cfg, "language_model").unwrap();
        (model, cfg.llm.vocab_size as i32)
    }

    fn max_abs(a: &Array, b: &Array) -> f32 {
        let diff = mlx_rs::ops::abs(mlx_rs::ops::subtract(a, b).unwrap())
            .unwrap()
            .max(None)
            .unwrap();
        MlxExecPolicy::new().materialize(&diff).unwrap();
        diff.try_item::<f32>().unwrap()
    }

    fn peak_rel(want: &Array, got: &Array) -> f32 {
        let peak = mlx_rs::ops::abs(want).unwrap().max(None).unwrap();
        MlxExecPolicy::new().materialize(&peak).unwrap();
        max_abs(want, got) / peak.try_item::<f32>().unwrap().max(1e-12)
    }

    fn bits(x: &Array) -> Vec<u32> {
        let x = x
            .as_dtype(Dtype::Float32)
            .unwrap()
            .flatten(None, None)
            .unwrap();
        MlxExecPolicy::new().materialize(&x).unwrap();
        x.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
    }

    fn guide<'a>(prefix: &'a NegativePrefix, config: &'a NagConfig) -> Option<NagGuide<'a>> {
        Some(NagGuide { prefix, config })
    }

    /// SW-7520 AC2 on the tiny backbone (the MLX twin of the Candle proof), for a text prefix and
    /// for an edit prefix carrying a source-image block (the image block always attends it, on both
    /// branches):
    ///
    /// - the negative prefix is a separate negative run's prefix: unshifted, every layer's keys and
    ///   values match that run's cache; shifted, its values still do (values carry no RoPE);
    /// - the shift is the right one: a negative prefix with the positive prefix's content, laid out
    ///   against the positive block, leaves the guided forward on the ordinary one, and the same
    ///   prefix one temporal step off moves it;
    /// - the retained prefix (built once, read by every step) agrees bit for bit with a prefix
    ///   rebuilt for each step, the positive cache is left as it was, and NAG off is the ordinary
    ///   forward bit for bit;
    /// - an inactive config, a persisting or understanding-path forward and a multi-block query are
    ///   refused.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_negative_prefix_is_the_separate_run_and_cached_agrees() {
        let (model, vocab) = fixture();
        let ids: Vec<i32> = (0..24).map(|i| (i * 7 + 3) % vocab).collect();
        let plan = AttentionPlan::UNBOUNDED;
        let embed = |token_ids: &[i32]| {
            model
                .embed(&Array::from_slice(token_ids, &[1, token_ids.len() as i32]))
                .unwrap()
        };
        let hidden = embed(&ids[..1]).shape()[2];
        let config = NagConfig {
            negative_prompt: "n".into(),
            phi: 3.0,
            tau: 2.5,
            alpha: 0.25,
        };
        let text = |len: usize| -> [Vec<i32>; 3] {
            let (t, h, w) = text_indexes(len);
            [t, h, w]
        };
        let cases = [
            ("t2i", text(16), text(11)),
            ("edit", edit_rows(9), edit_rows(4)),
        ];
        let block = |seed: f32| -> Array {
            let vals: Vec<f32> = (0..6 * hidden)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
                .collect();
            Array::from_slice(&vals, &[1, 6, hidden])
        };
        let prefill = |token_ids: &[i32], rows: &[Vec<i32>; 3], shift: i32| -> KvCache {
            let t: Vec<i32> = rows[0].iter().map(|t| t + shift).collect();
            let mut cache = model.new_cache();
            model
                .forward_cached_budgeted(
                    &embed(token_ids),
                    &t,
                    &rows[1],
                    &rows[2],
                    Path::Und,
                    &mut cache,
                    true,
                    plan,
                )
                .unwrap();
            cache
        };
        let negative_prefix = |token_ids: &[i32], rows: &[Vec<i32>; 3], positive_block: usize| {
            model
                .prefill_negative_prefix(
                    &embed(token_ids),
                    &rows[0],
                    &rows[1],
                    &rows[2],
                    positive_block,
                    plan,
                )
                .unwrap()
        };
        let block_of = |rows: &[Vec<i32>; 3]| *rows[0].iter().max().unwrap() as usize + 1;
        let forward = |positive: &mut KvCache,
                       x: &Array,
                       rm: &RopeMask,
                       nag: Option<NagGuide<'_>>| {
            let out = model
                .forward_prepared_guided(x, rm, Path::Gen, positive, false, plan, None, false, nag)
                .unwrap();
            MlxExecPolicy::new().materialize(&out).unwrap();
            out
        };

        for (case, positive_rows, negative_rows) in cases {
            let positive_ids = &ids[..positive_rows[0].len()];
            let negative_ids: Vec<i32> = ids[..negative_rows[0].len()]
                .iter()
                .rev()
                .copied()
                .collect();
            let positive_block = block_of(&positive_rows);
            let negative_block = block_of(&negative_rows);
            assert_ne!(
                positive_block, negative_block,
                "{case}: the fixture must shift"
            );
            let mut positive = prefill(positive_ids, &positive_rows, 0);
            let (bt, bh, bw) = image_indexes(2, 3, positive_block);
            let rm = model
                .prepare_rope_mask(&bt, &bh, &bw, positive.offset())
                .unwrap();

            // The prefix-only pass is the separate negative run's prefix.
            let separate = prefill(&negative_ids, &negative_rows, 0);
            let unshifted = negative_prefix(&negative_ids, &negative_rows, negative_block);
            let shifted = negative_prefix(&negative_ids, &negative_rows, positive_block);
            assert_eq!(shifted.len(), negative_rows[0].len());
            assert_eq!(shifted.positive_temporal(), positive_block);
            for layer in 0..model.layers.len() {
                let (sk, sv) = separate.peek(layer).unwrap().unwrap();
                let (uk, uv) = unshifted.layer(layer).unwrap().unwrap();
                assert_eq!(bits(&uk), bits(&sk), "{case} layer {layer}: k");
                assert_eq!(bits(&uv), bits(&sv), "{case} layer {layer}: v");
                let rel = peak_rel(&sv, &shifted.layer(layer).unwrap().unwrap().1);
                assert!(rel < 1e-4, "{case} layer {layer}: shifted v {rel}");
            }

            // The shift is the right one: the positive content as the negative prefix leaves NAG
            // on the ordinary forward; one temporal step off, it does not.
            let x = block(0.25);
            let ordinary = forward(&mut positive, &x, &rm, None);
            let delta = 3usize;
            let mut moved = prefill(positive_ids, &positive_rows, delta as i32);
            let (mt, mh, mw) = image_indexes(2, 3, positive_block + delta);
            let moved_rm = model
                .prepare_rope_mask(&mt, &mh, &mw, moved.offset())
                .unwrap();
            let moved_ordinary = forward(&mut moved, &x, &moved_rm, None);
            // Moving the whole positive run is invisible to RoPE's relative offsets.
            let rel = peak_rel(&ordinary, &moved_ordinary);
            assert!(rel < 1e-4, "{case}: moved positive run {rel}");
            let same = negative_prefix(positive_ids, &positive_rows, positive_block + delta);
            let identity = forward(&mut moved, &x, &moved_rm, guide(&same, &config));
            let rel = peak_rel(&moved_ordinary, &identity);
            assert!(rel < 1e-4, "{case}: NAG over the positive content {rel}");
            let off = negative_prefix(positive_ids, &positive_rows, positive_block + delta + 1);
            let off_by_one = forward(&mut moved, &x, &moved_rm, guide(&off, &config));
            assert!(
                peak_rel(&moved_ordinary, &off_by_one) > 1e-3,
                "{case}: a wrong shift must move the guided forward"
            );

            // A real negative guides; NAG off is the ordinary forward bit for bit; the retained
            // prefix agrees with one rebuilt for every step, and the positive cache is unchanged.
            let positive_len = positive.offset();
            for (step, seed) in [0.25f32, 1.5, 2.75].into_iter().enumerate() {
                let x = block(seed);
                let retained = forward(&mut positive, &x, &rm, guide(&shifted, &config));
                let rebuilt = negative_prefix(&negative_ids, &negative_rows, positive_block);
                assert_eq!(
                    bits(&retained),
                    bits(&forward(&mut positive, &x, &rm, guide(&rebuilt, &config))),
                    "{case} step {step}: retained vs rebuilt"
                );
                let plain = model
                    .forward_prepared_budgeted(&x, &rm, Path::Gen, &mut positive, false, plan)
                    .unwrap();
                assert_eq!(
                    bits(&plain),
                    bits(&forward(&mut positive, &x, &rm, None)),
                    "{case} step {step}: NAG off"
                );
                assert!(
                    max_abs(&plain, &retained) > 1e-4,
                    "{case} step {step}: NAG must change the block"
                );
                assert_eq!(positive.offset(), positive_len);
            }

            // Refusals.
            let inactive = NagConfig {
                phi: 0.0,
                ..config.clone()
            };
            let x = block(0.25);
            let inactive_guide = Some(NagGuide {
                prefix: &shifted,
                config: &inactive,
            });
            assert!(model
                .forward_prepared_guided(
                    &x,
                    &rm,
                    Path::Gen,
                    &mut positive,
                    false,
                    plan,
                    None,
                    false,
                    inactive_guide,
                )
                .is_err());
            for (path, append) in [(Path::Und, false), (Path::Gen, true)] {
                assert!(matches!(
                    model.forward_prepared_guided(
                        &x,
                        &rm,
                        path,
                        &mut positive,
                        append,
                        plan,
                        None,
                        false,
                        guide(&shifted, &config),
                    ),
                    Err(Error::Unsupported(_))
                ));
            }
            let text_rm = model
                .prepare_rope_mask(&[0, 1, 2, 3, 4, 5], &[0; 6], &[0; 6], positive.offset())
                .unwrap();
            assert!(matches!(
                model.forward_prepared_guided(
                    &x,
                    &text_rm,
                    Path::Gen,
                    &mut positive,
                    false,
                    plan,
                    None,
                    false,
                    guide(&shifted, &config),
                ),
                Err(Error::Unsupported(_))
            ));
            assert_eq!(positive.offset(), positive_len);
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen3::nag_tests::nag_negative_prefix_is_the_separate_run_and_cached_agrees");
    }
}
