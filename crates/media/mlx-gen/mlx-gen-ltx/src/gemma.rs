//! Gemma-3-12B-IT language-model forward — the LTX-2.3 text encoder's backbone (S1).
//!
//! Port of `mlx_vlm/models/gemma3/language.py` (`Gemma3Model`) as driven by the LTX
//! `LanguageModel` wrapper (`text_encoder.py`): 48 decoder layers, hidden 3840, 16 query / 8 KV
//! heads (GQA), head_dim 256, intermediate 15360. Key Gemma specifics:
//! - **RMSNorm uses `(1 + weight)`** (`fast.rms_norm(x, 1+w, eps)`), eps 1e-6.
//! - Token embeddings scaled by **√hidden_size** (computed in bf16, matching the reference).
//! - **Per-layer RoPE base**: local 1e4 on sliding layers `(i+1) % 6 != 0`, global 1e6 otherwise
//!   (via `fast::rope`, the same op the reference's `nn.RoPE` wraps; `rope_scaling` is in the HF
//!   config but the reference does NOT apply it, so we match by ignoring it).
//! - **q/k RMSNorm over head_dim** (256), applied post-reshape.
//! - attention scale = `query_pre_attn_scalar^-0.5` (= 256^-0.5).
//! - MLP = `down(gelu_approx(gate(x)) * up(x))`.
//! - norm-sandwich block: input_ln → attn → post_attn_ln → +res → pre_ff_ln → mlp → post_ff_ln → +res.
//!
//! Runs **bf16** to match the reference (the gemma-3-12b-it-bf16 checkpoint + bf16 activations);
//! all GEMMs have K>512 so the pmetal bf16-GEMM regime doesn't apply (and sc-2714 fixed it anyway).
//!
//! **Quant (sc-2686).** The reference `utils.apply_quantization` quantizes the LM Linears iff the
//! **Gemma snapshot's** `config.json` carries a `quantization` block (group_size/bits) — i.e. only
//! when a *quantized* Gemma snapshot (e.g. `mlx-community/gemma-3-12b-it-8bit`) is used; the default
//! `…-bf16` has no such block, so the TE stays dense. When present, each `nn.Linear` is quantized iff
//! its weights carry `.scales` **and** its output dim is divisible by 64 (the reference's class
//! predicate; every Gemma-3-12b dim is, so the skip never fires here). `embed_tokens` is dequantized
//! to a dense bf16 table at load — affine dequant is per-group, so gather-then-dequant == dequant-
//! then-gather, numerically identical to the reference's `QuantizedEmbedding`. Pass [`GemmaQuant`] to
//! [`GemmaModel::from_weights`] (`None` ⇒ the dense bf16 default).
//!
//! [`forward`](GemmaModel::forward) returns the **49 hidden states** the LTX feature extractor
//! consumes: `[embed·√d] + layers[0..46] outputs + norm(layer47 output)`. For sequence lengths
//! ≤ sliding_window (1024) the sliding mask equals the full causal+padding mask, so a single
//! additive causal+padding mask is used for all layers (only the RoPE base differs per layer).

use mlx_rs::fast::{rms_norm, rope};
use mlx_rs::nn::gelu_approximate;
use mlx_rs::ops::{add, concatenate_axis, dequantize, matmul, multiply, quantized_matmul};
use mlx_rs::{Array, Dtype};

use mlx_gen::attention::{AttentionOp, AttnMask, AttnPolicy};

use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

/// Gemma-3 text-config (the gemma-3-12b-it values).
#[derive(Clone, Copy, Debug)]
pub struct GemmaConfig {
    pub hidden_size: i32,
    pub num_layers: usize,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate: i32,
    pub rms_eps: f32,
    pub query_pre_attn_scalar: f32,
    pub rope_local_base: f32,
    pub rope_global_base: f32,
    pub sliding_window_pattern: usize,
    /// Sliding-window length for the local layers (gemma-3-12b: 1024). Only the autoregressive
    /// [`decode_logits`](GemmaModel::decode_logits) path consults it (the encoder forward runs
    /// ≤ this length).
    pub sliding_window: i32,
}

impl GemmaConfig {
    pub fn gemma_3_12b() -> Self {
        Self {
            hidden_size: 3840,
            num_layers: 48,
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 256,
            intermediate: 15360,
            rms_eps: 1e-6,
            query_pre_attn_scalar: 256.0,
            rope_local_base: 10_000.0,
            rope_global_base: 1_000_000.0,
            sliding_window_pattern: 6,
            sliding_window: 1024,
        }
    }
}

/// Quantization geometry for the Gemma backbone, read from the **Gemma snapshot's** `config.json`
/// `quantization` block (`group_size`, `bits`) — the reference `utils.apply_quantization` source.
/// `None` for the default `gemma-3-12b-it-bf16` (no block → dense bf16 TE).
#[derive(Clone, Copy, Debug)]
pub struct GemmaQuant {
    pub group: i32,
    pub bits: i32,
}

/// A Gemma projection — dense bf16 or affine-quantized. Gemma projections are **bias-free**, so the
/// `Quant` `biases` is the affine-quant zero-point (not a Linear bias). Quantized iff a quant config
/// is present *and* the weights carry `.scales` (the reference predicate; the `÷64` skip never fires
/// for Gemma-3-12b, whose every output dim is a multiple of 64).
enum GemmaLinear {
    Native(mlx_gen::adapters::AdaptableLinear),
    Dense {
        w: Array, // [out, in] bf16
    },
    Quant {
        q: Array,      // [out, in_packed] U32
        scales: Array, // [out, in/group] bf16
        biases: Array, // [out, in/group] bf16
        group: i32,
        bits: i32,
    },
}

impl GemmaLinear {
    /// Load `{key}.weight` (+ `.scales`/`.biases` when quantized) at `key`. Quantized iff `quant` is
    /// `Some` and `{key}.scales` is present.
    fn load(w: &Weights, key: &str, quant: Option<GemmaQuant>) -> Result<Self> {
        if let Some(native) = mlx_gen::quant::native_lin(w, key, false)? {
            return Ok(Self::Native(native));
        }
        let req =
            |k: &str| -> Result<&Array> { w.get(k).ok_or_else(|| Error::MissingTensor(k.into())) };
        match (quant, w.get(&format!("{key}.scales"))) {
            (Some(qz), Some(scales)) => Ok(GemmaLinear::Quant {
                q: req(&format!("{key}.weight"))?.clone(),
                scales: scales.as_dtype(Dtype::Bfloat16)?,
                biases: req(&format!("{key}.biases"))?.as_dtype(Dtype::Bfloat16)?,
                group: qz.group,
                bits: qz.bits,
            }),
            _ => Ok(GemmaLinear::Dense {
                w: req(&format!("{key}.weight"))?.as_dtype(Dtype::Bfloat16)?,
            }),
        }
    }

    /// `y = x · Wᵀ` (no bias). Dense → `matmul(x, Wᵀ)`; quant → `quantized_matmul` (transpose, fp32
    /// accumulation), bit-identical to the reference `QuantizedLinear.__call__`.
    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Native(native) => native.forward(x),
            GemmaLinear::Dense { w } => Ok(matmul(x, w.t())?),
            GemmaLinear::Quant {
                q,
                scales,
                biases,
                group,
                bits,
            } => Ok(quantized_matmul(x, q, scales, biases, true, *group, *bits)?),
        }
    }
}

struct GemmaLayer {
    input_ln: Array,     // (1 + weight)
    post_attn_ln: Array, // (1 + weight)
    pre_ff_ln: Array,    // (1 + weight)
    post_ff_ln: Array,   // (1 + weight)
    q_proj: GemmaLinear,
    k_proj: GemmaLinear,
    v_proj: GemmaLinear,
    o_proj: GemmaLinear,
    q_norm: Array, // (1 + weight), head_dim
    k_norm: Array, // (1 + weight), head_dim
    gate_proj: GemmaLinear,
    up_proj: GemmaLinear,
    down_proj: GemmaLinear,
    rope_base: f32,
    /// `true` for the sliding-window (local) layers `(i+1) % pattern != 0`; `false` for the global
    /// layers. Only consulted by the autoregressive [`decode_logits`](GemmaModel::decode_logits) path
    /// (the encoder forward runs ≤ sliding_window, so a single full-causal mask suffices there).
    is_sliding: bool,
}

/// The Gemma-3 backbone used as the LTX text encoder.
pub struct GemmaModel {
    embed: Array, // (vocab, hidden) bf16
    layers: Vec<GemmaLayer>,
    norm: Array, // (1 + weight)
    cfg: GemmaConfig,
    embed_scale: Array, // √hidden_size as a bf16 scalar
}

impl GemmaModel {
    /// Build from a `Weights` map holding the `language_model.model.*` Gemma tensors (bf16) — the LTX
    /// text-encoder snapshot layout. `quant` (the Gemma snapshot's `config.json` `quantization` block)
    /// selectively quantizes the LM Linears; `None` is the dense bf16 default.
    pub fn from_weights(w: &Weights, cfg: GemmaConfig, quant: Option<GemmaQuant>) -> Result<Self> {
        Self::from_weights_with_prefix(w, cfg, quant, "language_model.model.")
    }

    /// Like [`from_weights`](Self::from_weights) but with an explicit weight-key prefix. The LTX TE
    /// snapshot nests the Gemma under `language_model.model.`; a standalone **mlx_lm** Gemma checkpoint
    /// (e.g. the uncensored 4-bit enhancer `TheCluster/amoral-gemma-3-12B-v2-mlx-4bit`, sc-2845) nests
    /// it under plain `model.`. Same architecture/tensor names otherwise.
    pub fn from_weights_with_prefix(
        w: &Weights,
        cfg: GemmaConfig,
        quant: Option<GemmaQuant>,
        prefix: &str,
    ) -> Result<Self> {
        let p = prefix;
        let get = |key: &str| -> Result<Array> {
            w.get(key)
                .ok_or_else(|| Error::MissingTensor(key.into()))?
                .as_dtype(Dtype::Bfloat16)
                .map_err(Error::from)
        };
        // RMSNorm weight + 1.0 (Gemma scales by 1+w), kept bf16.
        let norm_w = |key: &str| -> Result<Array> {
            Ok(add(
                &get(key)?,
                &Array::from_slice(&[1.0f32], &[1]).as_dtype(Dtype::Bfloat16)?,
            )?)
        };
        let lin = |key: &str| -> Result<GemmaLinear> { GemmaLinear::load(w, key, quant) };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let b = format!("{p}layers.{i}.");
            let is_sliding = (i + 1) % cfg.sliding_window_pattern != 0;
            layers.push(GemmaLayer {
                input_ln: norm_w(&format!("{b}input_layernorm.weight"))?,
                post_attn_ln: norm_w(&format!("{b}post_attention_layernorm.weight"))?,
                pre_ff_ln: norm_w(&format!("{b}pre_feedforward_layernorm.weight"))?,
                post_ff_ln: norm_w(&format!("{b}post_feedforward_layernorm.weight"))?,
                q_proj: lin(&format!("{b}self_attn.q_proj"))?,
                k_proj: lin(&format!("{b}self_attn.k_proj"))?,
                v_proj: lin(&format!("{b}self_attn.v_proj"))?,
                o_proj: lin(&format!("{b}self_attn.o_proj"))?,
                q_norm: norm_w(&format!("{b}self_attn.q_norm.weight"))?,
                k_norm: norm_w(&format!("{b}self_attn.k_norm.weight"))?,
                gate_proj: lin(&format!("{b}mlp.gate_proj"))?,
                up_proj: lin(&format!("{b}mlp.up_proj"))?,
                down_proj: lin(&format!("{b}mlp.down_proj"))?,
                rope_base: if is_sliding {
                    cfg.rope_local_base
                } else {
                    cfg.rope_global_base
                },
                is_sliding,
            });
        }

        // Embedding scale = √hidden_size, rounded to bf16 like the reference.
        let embed_scale = Array::from_slice(&[(cfg.hidden_size as f32).sqrt()], &[1])
            .as_dtype(Dtype::Bfloat16)?;

        Ok(Self {
            embed: load_embedding(w, &format!("{p}embed_tokens"), quant)?,
            layers,
            norm: norm_w(&format!("{p}norm.weight"))?,
            cfg,
            embed_scale,
        })
    }

    /// Additive causal + left-padding mask `(1, 1, L, L)` in bf16. `valid(i,j) = j<=i && mask01[j]`.
    fn causal_padding_mask(&self, mask01: &Array, l: usize) -> Result<Array> {
        let m = mask01.as_slice::<i32>(); // (1, L)
        let neg = half_min_bf16();
        let mut data = vec![0f32; l * l];
        for i in 0..l {
            for j in 0..l {
                let valid = j <= i && m[j] != 0;
                data[i * l + j] = if valid { 0.0 } else { neg };
            }
        }
        Array::from_slice(&data, &[1, 1, l as i32, l as i32])
            .as_dtype(Dtype::Bfloat16)
            .map_err(Error::from)
    }

    fn attn(&self, layer: &GemmaLayer, x: &Array, mask: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, l) = (sh[0], sh[1]);
        let (h, kv, d) = (self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim);
        let q = layer
            .q_proj
            .forward(x)?
            .reshape(&[b, l, h, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = layer
            .k_proj
            .forward(x)?
            .reshape(&[b, l, kv, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = layer
            .v_proj
            .forward(x)?
            .reshape(&[b, l, kv, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        // q/k RMSNorm over head_dim, then RoPE (per-layer base).
        let q = rms_norm(&q, &layer.q_norm, self.cfg.rms_eps)?;
        let k = rms_norm(&k, &layer.k_norm, self.cfg.rms_eps)?;
        let q = rope(&q, d, false, Some(layer.rope_base), 1.0, 0, None)?;
        let k = rope(&k, d, false, Some(layer.rope_base), 1.0, 0, None)?;
        let scale = self.cfg.query_pre_attn_scalar.powf(-0.5);
        let out = AttentionOp::attend_bhsd(
            &q,
            &k,
            &v,
            scale,
            AttnMask::Additive(mask),
            AttnPolicy::dense(),
        )?; // GQA-aware
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, h * d])?;
        layer.o_proj.forward(&out)
    }

    fn mlp(&self, layer: &GemmaLayer, x: &Array) -> Result<Array> {
        let gate = gelu_approximate(&layer.gate_proj.forward(x)?)?;
        let up = layer.up_proj.forward(x)?;
        layer.down_proj.forward(&multiply(&gate, &up)?)
    }

    fn layer_forward(&self, layer: &GemmaLayer, x: &Array, mask: &Array) -> Result<Array> {
        let r = self.attn(
            layer,
            &rms_norm(x, &layer.input_ln, self.cfg.rms_eps)?,
            mask,
        )?;
        let h = add(x, &rms_norm(&r, &layer.post_attn_ln, self.cfg.rms_eps)?)?;
        let r = self.mlp(layer, &rms_norm(&h, &layer.pre_ff_ln, self.cfg.rms_eps)?)?;
        Ok(add(
            &h,
            &rms_norm(&r, &layer.post_ff_ln, self.cfg.rms_eps)?,
        )?)
    }

    /// Run the Gemma forward, returning the **49 hidden states** the LTX feature extractor consumes.
    /// `input_ids` and `mask01` are `(1, L)` (i32); `mask01` is 1 for valid tokens (left-padded).
    pub fn forward(&self, input_ids: &Array, mask01: &Array) -> Result<Vec<Array>> {
        let sh = input_ids.shape();
        let (b, l) = (sh[0], sh[1]);
        let ids = input_ids.reshape(&[-1])?;
        let mut h = self
            .embed
            .take_axis(&ids, 0)?
            .reshape(&[b, l, self.cfg.hidden_size])?;
        h = multiply(&h, &self.embed_scale)?;

        let mask = self.causal_padding_mask(mask01, l as usize)?;
        let mut hiddens = Vec::with_capacity(self.cfg.num_layers + 1);
        hiddens.push(h.clone()); // hidden state 0 = scaled embedding
        for (i, layer) in self.layers.iter().enumerate() {
            h = self.layer_forward(layer, &h, &mask)?;
            if i < self.cfg.num_layers - 1 {
                hiddens.push(h.clone());
            }
        }
        hiddens.push(rms_norm(&h, &self.norm, self.cfg.rms_eps)?); // final norm = 49th state
        Ok(hiddens)
    }

    // --- Autoregressive causal-LM path (sc-2845 prompt enhancement) -------------------------------
    //
    // The encoder `forward` above runs the whole prompt once, full-causal, and returns hidden states.
    // The prompt enhancer instead needs **token-by-token generation**: a KV cache, per-step logits over
    // the vocabulary (the tied-embedding LM head — Gemma-3 has `final_logit_softcapping=None`, so the
    // head is exactly `hidden·embedᵀ`), and per-layer sliding-window masking once the sequence exceeds
    // `sliding_window`. This is a faithful port of `mlx_vlm`'s Gemma-3 generate loop (no numeric-parity
    // gate — text generation is stochastic). A full K/V cache is kept for every layer; sliding layers
    // mask older-than-window keys (numerically identical to the reference `RotatingKVCache`).

    /// A fresh, empty [`GemmaKvCache`] sized to this model's layer count.
    pub fn new_cache(&self) -> GemmaKvCache {
        GemmaKvCache {
            layers: (0..self.layers.len()).map(|_| None).collect(),
        }
    }

    /// Run `input_ids` `(1, L)` at absolute start position `offset`, appending K/V to `cache`, and
    /// return the **last position's** logits `(1, vocab)` (bf16). Call once with the full prompt
    /// (`offset = 0`) to prefill, then once per generated token (`L = 1`, `offset` = current length).
    pub fn decode_logits(
        &self,
        input_ids: &Array,
        cache: &mut GemmaKvCache,
        offset: i32,
    ) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, l) = (sh[0], sh[1]);
        let ids = input_ids.reshape(&[-1])?;
        let mut h = self
            .embed
            .take_axis(&ids, 0)?
            .reshape(&[b, l, self.cfg.hidden_size])?;
        h = multiply(&h, &self.embed_scale)?;

        // Additive masks over the cache `(1,1,L,offset+L)`: full-causal for the global layers,
        // causal+window for the sliding layers. F-050: for single-token decode (`L == 1`) every
        // cached key is at a position `≤` the new token, so the full-causal mask is *entirely*
        // unmasked — passing SDPA `None` (no additive mask) is bit-identical and skips the per-token
        // host build. The sliding mask is likewise all-zeros until the cache outgrows the window, so
        // it too is `None` for the first `sliding_window` tokens; only past that is it rebuilt.
        let k_len = offset + l;
        let (full_mask, sliding_mask) = if l == 1 {
            let sliding = if k_len > self.cfg.sliding_window {
                Some(self.decode_mask(l, k_len, offset, Some(self.cfg.sliding_window))?)
            } else {
                None
            };
            (None, sliding)
        } else {
            (
                Some(self.decode_mask(l, k_len, offset, None)?),
                Some(self.decode_mask(l, k_len, offset, Some(self.cfg.sliding_window))?),
            )
        };
        for (i, layer) in self.layers.iter().enumerate() {
            let mask = if layer.is_sliding {
                sliding_mask.as_ref()
            } else {
                full_mask.as_ref()
            };
            h = self.layer_step(layer, &h, mask, cache, i, offset)?;
        }

        // LM head over the last position only (tied embeddings, post final-norm).
        let last_idx = Array::from_slice(&[l - 1], &[1]);
        let last = h
            .take_axis(&last_idx, 1)?
            .reshape(&[b, self.cfg.hidden_size])?;
        let normed = rms_norm(&last, &self.norm, self.cfg.rms_eps)?;
        matmul(&normed, self.embed.t()).map_err(Error::from)
    }

    /// One decoder layer with the K/V cache (the cached analogue of [`layer_forward`]).
    fn layer_step(
        &self,
        layer: &GemmaLayer,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut GemmaKvCache,
        layer_idx: usize,
        offset: i32,
    ) -> Result<Array> {
        let r = self.attn_step(
            layer,
            &rms_norm(x, &layer.input_ln, self.cfg.rms_eps)?,
            mask,
            cache,
            layer_idx,
            offset,
        )?;
        let h = add(x, &rms_norm(&r, &layer.post_attn_ln, self.cfg.rms_eps)?)?;
        let r = self.mlp(layer, &rms_norm(&h, &layer.pre_ff_ln, self.cfg.rms_eps)?)?;
        Ok(add(
            &h,
            &rms_norm(&r, &layer.post_ff_ln, self.cfg.rms_eps)?,
        )?)
    }

    /// Cached attention: project Q/K/V for the new tokens, q/k-norm + RoPE at `offset`, append K/V to
    /// the cache, then attend the queries over the **whole** cached K/V under `mask`.
    fn attn_step(
        &self,
        layer: &GemmaLayer,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut GemmaKvCache,
        layer_idx: usize,
        offset: i32,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, l) = (sh[0], sh[1]);
        let (h, kv, d) = (self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim);
        let q = layer
            .q_proj
            .forward(x)?
            .reshape(&[b, l, h, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = layer
            .k_proj
            .forward(x)?
            .reshape(&[b, l, kv, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = layer
            .v_proj
            .forward(x)?
            .reshape(&[b, l, kv, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = rms_norm(&q, &layer.q_norm, self.cfg.rms_eps)?;
        let k = rms_norm(&k, &layer.k_norm, self.cfg.rms_eps)?;
        let q = rope(&q, d, false, Some(layer.rope_base), 1.0, offset, None)?;
        let k = rope(&k, d, false, Some(layer.rope_base), 1.0, offset, None)?;
        let (k_all, v_all) = cache.append(layer_idx, k, v)?;
        let scale = self.cfg.query_pre_attn_scalar.powf(-0.5);
        // `None` mask → SDPA's default (no additive mask) — bit-identical to an all-zeros mask, which
        // is what the full-causal / pre-window decode case reduces to (F-050).
        let attn_mask = mask.map_or(AttnMask::None, AttnMask::Additive);
        let out =
            AttentionOp::attend_bhsd(&q, &k_all, &v_all, scale, attn_mask, AttnPolicy::dense())?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, h * d])?;
        layer.o_proj.forward(&out)
    }

    /// Additive `(1, 1, q_len, k_len)` bf16 mask for the cached decode. Query row `r` sits at absolute
    /// position `q_offset + r`; key column `j` at absolute position `j` (no padding). Valid iff causal
    /// (`j ≤ pos`) and — for a sliding layer — within the window (`pos − j < window`).
    fn decode_mask(
        &self,
        q_len: i32,
        k_len: i32,
        q_offset: i32,
        window: Option<i32>,
    ) -> Result<Array> {
        let data = causal_window_mask_values(q_len, k_len, q_offset, window, half_min_bf16());
        Array::from_slice(&data, &[1, 1, q_len, k_len])
            .as_dtype(Dtype::Bfloat16)
            .map_err(Error::from)
    }
}

/// Additive-mask values (row-major `(q_len, k_len)`): `0.0` where the query may attend, `neg` where
/// it is blocked. Query row `r` is at absolute position `q_offset + r`; key column `j` at position
/// `j`. Blocked unless causal (`j ≤ pos`) and — when `window` is set — within the sliding window
/// (`pos − j < window`). Pure (no MLX), so the masking logic is unit-testable; in particular a
/// single-query (`q_len == 1`) full-causal / within-window row is all-zeros, which is why the decode
/// path passes SDPA `None` instead of building it (F-050).
fn causal_window_mask_values(
    q_len: i32,
    k_len: i32,
    q_offset: i32,
    window: Option<i32>,
    neg: f32,
) -> Vec<f32> {
    let mut data = vec![0f32; (q_len * k_len) as usize];
    for r in 0..q_len {
        let pos = q_offset + r;
        for j in 0..k_len {
            let causal = j <= pos;
            let in_window = window.is_none_or(|w| pos - j < w);
            if !(causal && in_window) {
                data[(r * k_len + j) as usize] = neg;
            }
        }
    }
    data
}

#[cfg(test)]
mod decode_mask_tests {
    use super::causal_window_mask_values;
    const NEG: f32 = -1.0; // a sentinel "blocked" value for readable assertions

    #[test]
    fn single_query_full_causal_row_is_all_zeros() {
        // F-050: decode (q_len=1) at offset 5, k_len 6, no window → every cached key is causally
        // valid → all zeros, which is why the full-attention decode passes SDPA `None`.
        assert!(causal_window_mask_values(1, 6, 5, None, NEG)
            .iter()
            .all(|&x| x == 0.0));
    }

    #[test]
    fn single_query_within_window_is_all_zeros() {
        // k_len (6) ≤ window (8): every cached key is inside the window → all zeros → `None`.
        assert!(causal_window_mask_values(1, 6, 5, Some(8), NEG)
            .iter()
            .all(|&x| x == 0.0));
    }

    #[test]
    fn single_query_beyond_window_blocks_oldest_keys() {
        // pos=5, k_len=6, window=3 → valid iff pos-j < 3 → j ∈ {3,4,5}; j ∈ {0,1,2} blocked.
        assert_eq!(
            causal_window_mask_values(1, 6, 5, Some(3), NEG),
            vec![NEG, NEG, NEG, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn prefill_is_lower_triangular() {
        // q_len=3, offset=0, k_len=3, no window → row r attends j ≤ r.
        assert_eq!(
            causal_window_mask_values(3, 3, 0, None, NEG),
            vec![0.0, NEG, NEG, 0.0, 0.0, NEG, 0.0, 0.0, 0.0]
        );
    }
}

/// Per-layer rolling K/V cache for autoregressive decoding ([`GemmaModel::decode_logits`]). Each entry
/// holds the concatenated K and V over all positions seen so far `(1, kv_heads, seq, head_dim)`.
pub struct GemmaKvCache {
    layers: Vec<Option<(Array, Array)>>,
}

impl GemmaKvCache {
    /// Positions the cache holds — the next decode step's start position (`0` when empty). Every
    /// layer keeps the full K/V (`(1, kv_heads, seq, head_dim)`), so layer 0's length is it.
    pub fn offset(&self) -> i32 {
        self.layers
            .first()
            .and_then(Option::as_ref)
            .map_or(0, |(k, _)| k.shape()[2])
    }

    /// Append this step's `(k, v)` to layer `i`'s cache and return the full cached `(k, v)`. (mlx
    /// `Array` is a cheap handle, so the clone retained in the cache is a refcount bump, not a copy.)
    ///
    /// F-050 note: this grows the cache with `concatenate_axis` rather than a preallocate-and-slice
    /// step-buffer (the reference `RotatingKVCache` pattern). In immutable-array mlx a `slice_update`
    /// into a fixed buffer is itself a *functional* whole-buffer copy unless mlx donates the buffer
    /// in place — which it cannot here, since the cache retains the buffer reference — so it would
    /// copy the full capacity each step (worse than concat's `seq+1`), not amortize to O(1). Every
    /// KV cache in this workspace (e.g. `mlx-gen-sensenova`) uses the same concat idiom for this
    /// reason; revisit only if mlx-rs gains a guaranteed in-place buffer update.
    fn append(&mut self, i: usize, k: Array, v: Array) -> Result<(Array, Array)> {
        let merged = match self.layers[i].take() {
            Some((pk, pv)) => (
                concatenate_axis(&[&pk, &k], 2)?,
                concatenate_axis(&[&pv, &v], 2)?,
            ),
            None => (k, v),
        };
        self.layers[i] = Some((merged.0.clone(), merged.1.clone()));
        Ok(merged)
    }
}

/// Load the token-embedding table as a dense bf16 matrix. When the snapshot is quantized,
/// `embed_tokens` is a `QuantizedEmbedding`; dequantize the whole table to bf16 (per-group affine
/// dequant is row-independent, so dequant-then-gather == the reference's gather-then-dequant — and the
/// dense footprint matches the bf16-snapshot case). `None` / no `.scales` → load the bf16 table.
fn load_embedding(w: &Weights, key: &str, quant: Option<GemmaQuant>) -> Result<Array> {
    let req =
        |k: &str| -> Result<&Array> { w.get(k).ok_or_else(|| Error::MissingTensor(k.into())) };
    match (quant, w.get(&format!("{key}.scales"))) {
        (Some(qz), Some(scales)) => {
            let q = req(&format!("{key}.weight"))?;
            let biases = req(&format!("{key}.biases"))?;
            dequantize(q, scales, Some(biases), Some(qz.group), Some(qz.bits))?
                .as_dtype(Dtype::Bfloat16)
                .map_err(Error::from)
        }
        _ => req(&format!("{key}.weight"))?
            .as_dtype(Dtype::Bfloat16)
            .map_err(Error::from),
    }
}

/// bf16 smallest (most-negative) finite value, as f32 — matches `mx.finfo(bfloat16).min`.
fn half_min_bf16() -> f32 {
    // bf16 max magnitude = (2 - 2^-7) * 2^127 ≈ 3.3895314e38.
    -3.389_531_4e38
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::{abs, max as max_op, quantize, subtract};

    /// The TE-quant consumption mechanics (sc-2686): a [`GemmaLinear::Quant`] forward reproduces the
    /// explicitly-dequantized dense forward (the same packed weights both sides, fp32 accumulation).
    /// Validates the `quantized_matmul` arg order + transpose flag + output shape without needing a
    /// quantized Gemma snapshot (the e2e TE-quant gate, which does, is surfaced on the story).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn quant_linear_matches_dequantized_dense() {
        // A Gemma-shaped projection: out=64 (÷64), in=128 (2 groups of 64) — quantizable by mlx.
        let wv: Vec<f32> = (0..64 * 128).map(|i| (i as f32 * 0.01).sin()).collect();
        let w = Array::from_slice(&wv, &[64, 128])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let (q, scales, biases) = quantize(&w, 64, 8).unwrap();

        let dense = GemmaLinear::Dense {
            w: dequantize(&q, &scales, Some(&biases), Some(64), Some(8))
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap(),
        };
        let quant = GemmaLinear::Quant {
            q,
            scales: scales.as_dtype(Dtype::Float32).unwrap(),
            biases: biases.as_dtype(Dtype::Float32).unwrap(),
            group: 64,
            bits: 8,
        };

        let xv: Vec<f32> = (0..3 * 128).map(|i| (i as f32 * 0.017).cos()).collect();
        let x = Array::from_slice(&xv, &[3, 128]);
        let yd = dense.forward(&x).unwrap();
        let yq = quant.forward(&x).unwrap();
        assert_eq!(yq.shape(), &[3, 64], "x[3,128] · wᵀ[128,64]");
        let delta = abs(subtract(&yd, &yq).unwrap()).unwrap();
        let mag = abs(&yd).unwrap();
        let diff = max_op(&delta, None).unwrap().item::<f32>();
        let denom = max_op(&mag, None).unwrap().item::<f32>().max(1e-6);
        assert!(
            diff / denom < 1e-2,
            "quant forward rel {:.3e}",
            diff / denom
        );
        crate::model_inference_device::record_model_inference_device();
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED gemma::tests::quant_linear_matches_dequantized_dense"
        );
    }
}

/// sc-18763: pin exactly which Gemma hidden states [`GemmaModel::forward`] returns — the count and
/// which slot carries the final norm. The LTX caption feature extractor concatenates ALL returned
/// states (`flat_dim = hidden_size * (num_layers+1)`, `text_encoder.rs`'s `normed_hidden`); an
/// off-by-one here (dropping/duplicating a layer, or skipping/misplacing the final norm) changes
/// every downstream number by a small amount that a smoke render would not catch, exactly the
/// hazard the story called out. Synthetic tiny weights only — no real Gemma checkpoint needed.
#[cfg(test)]
pub(crate) mod hidden_state_pinning_tests {
    use super::*;
    use mlx_gen::testing::max_abs_diff_host;
    use std::collections::HashMap;

    pub(crate) fn tiny_cfg(num_layers: usize) -> GemmaConfig {
        GemmaConfig {
            hidden_size: 8,
            num_layers,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 8,
            rms_eps: 1e-6,
            query_pre_attn_scalar: 4.0,
            rope_local_base: 10_000.0,
            rope_global_base: 1_000_000.0,
            sliding_window_pattern: 6,
            sliding_window: 1024,
        }
    }

    /// Deterministic, non-degenerate (non-zero, non-uniform) fill so RMSNorm/attention behave
    /// generically rather than hitting a zero-weight special case.
    fn fill(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.037).sin() * 0.1)
            .collect()
    }

    fn put(m: &mut HashMap<String, Array>, key: &str, shape: &[i32], seed: f32) {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        m.insert(
            key.to_string(),
            Array::from_slice(&fill(n, seed), shape)
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
    }

    /// A tiny, fully-synthetic Gemma weight set (unprefixed keys — `from_weights_with_prefix(..,
    /// "")`) covering every tensor `from_weights_with_prefix` requires.
    pub(crate) fn tiny_weights(cfg: &GemmaConfig, vocab: i32, seed: f32) -> Weights {
        let mut m: HashMap<String, Array> = HashMap::new();
        put(
            &mut m,
            "embed_tokens.weight",
            &[vocab, cfg.hidden_size],
            seed,
        );
        for i in 0..cfg.num_layers {
            let b = format!("layers.{i}.");
            let s = seed + i as f32;
            put(
                &mut m,
                &format!("{b}input_layernorm.weight"),
                &[cfg.hidden_size],
                s + 1.0,
            );
            put(
                &mut m,
                &format!("{b}post_attention_layernorm.weight"),
                &[cfg.hidden_size],
                s + 2.0,
            );
            put(
                &mut m,
                &format!("{b}pre_feedforward_layernorm.weight"),
                &[cfg.hidden_size],
                s + 3.0,
            );
            put(
                &mut m,
                &format!("{b}post_feedforward_layernorm.weight"),
                &[cfg.hidden_size],
                s + 4.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.q_proj.weight"),
                &[cfg.num_heads * cfg.head_dim, cfg.hidden_size],
                s + 5.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.k_proj.weight"),
                &[cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size],
                s + 6.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.v_proj.weight"),
                &[cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size],
                s + 7.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.o_proj.weight"),
                &[cfg.hidden_size, cfg.num_heads * cfg.head_dim],
                s + 8.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.q_norm.weight"),
                &[cfg.head_dim],
                s + 9.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.k_norm.weight"),
                &[cfg.head_dim],
                s + 10.0,
            );
            put(
                &mut m,
                &format!("{b}mlp.gate_proj.weight"),
                &[cfg.intermediate, cfg.hidden_size],
                s + 11.0,
            );
            put(
                &mut m,
                &format!("{b}mlp.up_proj.weight"),
                &[cfg.intermediate, cfg.hidden_size],
                s + 12.0,
            );
            put(
                &mut m,
                &format!("{b}mlp.down_proj.weight"),
                &[cfg.hidden_size, cfg.intermediate],
                s + 13.0,
            );
        }
        put(&mut m, "norm.weight", &[cfg.hidden_size], seed + 100.0);
        Weights::from_map(m)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_returns_exactly_num_layers_plus_one_hidden_states() {
        for num_layers in [1usize, 2, 3, 5] {
            let cfg = tiny_cfg(num_layers);
            let w = tiny_weights(&cfg, 6, 0.0);
            let model = GemmaModel::from_weights_with_prefix(&w, cfg, None, "").unwrap();
            let ids = Array::from_slice(&[0i32, 1, 2], &[1, 3]);
            let mask = Array::from_slice(&[1i32, 1, 1], &[1, 3]);
            let hiddens = model.forward(&ids, &mask).unwrap();
            assert_eq!(
                hiddens.len(),
                num_layers + 1,
                "num_layers={num_layers}: the LTX feature extractor concatenates ALL returned \
                 hidden states (flat_dim = hidden_size · (num_layers+1)); an off-by-one here \
                 silently drops or duplicates a layer's contribution with no visible failure in a \
                 smoke render"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::forward_returns_exactly_num_layers_plus_one_hidden_states");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn hidden_state_zero_is_exactly_the_scaled_embedding_lookup() {
        let cfg = tiny_cfg(2);
        let w = tiny_weights(&cfg, 6, 0.0);
        let model = GemmaModel::from_weights_with_prefix(&w, cfg, None, "").unwrap();
        let ids = Array::from_slice(&[3i32, 1], &[1, 2]);
        let mask = Array::from_slice(&[1i32, 1], &[1, 2]);
        let hiddens = model.forward(&ids, &mask).unwrap();

        let embed = w
            .require("embed_tokens.weight")
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let embed_slice = embed.as_slice::<f32>();
        let hidden = cfg.hidden_size as usize;
        let scale = (cfg.hidden_size as f32).sqrt();
        let row = |id: usize| -> Vec<f32> {
            embed_slice[id * hidden..(id + 1) * hidden]
                .iter()
                .map(|v| v * scale)
                .collect()
        };
        let want: Vec<f32> = [row(3), row(1)].concat();
        let want = Array::from_slice(&want, &[1, 2, cfg.hidden_size]);
        assert!(
            max_abs_diff_host(&hiddens[0], &want) < 5e-3,
            "hidden_states[0] must be exactly the scaled embedding lookup (index 0 pinning)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::hidden_state_zero_is_exactly_the_scaled_embedding_lookup");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn only_the_last_hidden_state_carries_the_final_norm() {
        // Two models identical except `norm.weight` (the FINAL norm, applied once after the last
        // layer). If it's wired to exactly one slot (the last), perturbing it must change
        // `hiddens.last()` and MUST NOT change any earlier slot — pinning both "is the final norm
        // applied at all" and "is it applied to the right, and only the right, index".
        let cfg = tiny_cfg(2);
        let ids = Array::from_slice(&[0i32, 1], &[1, 2]);
        let mask = Array::from_slice(&[1i32, 1], &[1, 2]);

        let w_a = tiny_weights(&cfg, 6, 0.0);
        let model_a = GemmaModel::from_weights_with_prefix(&w_a, cfg, None, "").unwrap();
        let hiddens_a = model_a.forward(&ids, &mask).unwrap();

        let mut w_b_map: HashMap<String, Array> = HashMap::new();
        for k in w_a.keys() {
            w_b_map.insert(k.to_string(), w_a.get(k).unwrap().clone());
        }
        // Perturb ONLY the final norm weight, far from its original small-magnitude value.
        w_b_map.insert(
            "norm.weight".to_string(),
            Array::from_slice(&vec![9.0f32; cfg.hidden_size as usize], &[cfg.hidden_size])
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
        let w_b = Weights::from_map(w_b_map);
        let model_b = GemmaModel::from_weights_with_prefix(&w_b, cfg, None, "").unwrap();
        let hiddens_b = model_b.forward(&ids, &mask).unwrap();

        assert_eq!(hiddens_a.len(), hiddens_b.len());
        let last = hiddens_a.len() - 1;
        for i in 0..last {
            assert!(
                max_abs_diff_host(&hiddens_a[i], &hiddens_b[i]) < 1e-6,
                "perturbing the FINAL norm changed hidden_states[{i}], which is not the final index"
            );
        }
        assert!(
            max_abs_diff_host(&hiddens_a[last], &hiddens_b[last]) > 1e-3,
            "perturbing the FINAL norm must change the LAST hidden state (the final-norm slot)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::only_the_last_hidden_state_carries_the_final_norm");
    }
}
