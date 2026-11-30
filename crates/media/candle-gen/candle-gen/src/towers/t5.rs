//! Shared Candle T5 v1.1 / UMT5 encoder tower (`SW-7004`).
//!
//! Unifies:
//! - HF T5 v1.1 encoders (FLUX BFL dense & diffusers packed, Mochi masked bf16/f32, Chroma, SD3, Supra2).
//! - UMT5-XXL encoders with per-layer relative-position bias (Wan, Bernini, SCAIL-2).
//!
//! Eliminates all production `candle_transformers::models::t5` calls while preserving every
//! checkpoint storage policy (`Dense` broadcasted BFL matmul vs `PackedDetect` `AdaptLinear` +
//! `QEmbedding`), activation/gating mode (`Gated(Activation)` vs `Ungated(Activation)`), relative
//! position bias mode (`SharedLayer0` vs `PerLayer`), optional additive key-padding mask, and
//! load-dtype vs explicit-dtype activation semantics.

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{Activation, Module, VarBuilder};
use serde::Deserialize;

use crate::quant::{embedding_gs, AdaptLinear, QEmbedding, MLX_GROUP_SIZE};

/// Checkpoint-specific storage policy used within the shared T5 encoder graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T5Storage {
    /// Native dense projections using Candle's broadcasted no-bias matmul (BFL FLUX parity).
    Dense,
    /// Packed-detect projections (`AdaptLinear::linear_detect_gs`) and packed-detect embeddings.
    PackedDetect { group_size: usize },
}

impl T5Storage {
    fn linear(
        self,
        vb: &VarBuilder<'_>,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<AdaptLinear> {
        match self {
            Self::Dense => Ok(AdaptLinear::from_dense(
                candle_nn::linear_b(input, output, bias, vb.pp(name))?,
                input,
                output,
            )),
            Self::PackedDetect { group_size } => {
                AdaptLinear::linear_detect_gs(input, output, vb, name, bias, group_size)
            }
        }
    }

    fn embedding(
        self,
        vb: &VarBuilder<'_>,
        name: &str,
        vocab: usize,
        hidden: usize,
    ) -> Result<QEmbedding> {
        match self {
            Self::Dense => QEmbedding::embedding(vocab, hidden, vb.pp(name)),
            Self::PackedDetect { group_size } => embedding_gs(vb, name, vocab, hidden, group_size),
        }
    }
}

/// Whether relative-position attention bias is owned only by block 0 (T5) or per block (UMT5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelPosBiasMode {
    SharedLayer0,
    PerLayer,
}

/// Feed-forward gating and activation specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum T5FfnSpec {
    /// Gated FFN (`DenseReluDense.{wi_0, wi_1, wo}`): `wo(act(wi_0(x)) * wi_1(x))`.
    Gated(Activation),
    /// Ungated FFN (`DenseReluDense.{wi, wo}`): `wo(act(wi(x)))`.
    Ungated(Activation),
}

impl T5FfnSpec {
    /// Convert BFL's `Option<Activation>` (`Some(act)` = gated, `None` = ungated ReLU).
    pub fn from_optional_gated(gated_activation: Option<Activation>) -> Self {
        match gated_activation {
            Some(act) => Self::Gated(act),
            None => Self::Ungated(Activation::Relu),
        }
    }

    /// Parse HuggingFace T5 `feed_forward_proj` string (e.g. `"gated-gelu"`, `"relu"`,
    /// `"gated-silu"`, `"gated-gelu-pytorch-tanh"`, `"gelu"`).
    pub fn from_hf_feed_forward_proj(proj: &str) -> Result<Self> {
        let (gated, act_name) = match proj.strip_prefix("gated-") {
            Some(rest) => (true, rest),
            None => (false, proj),
        };
        let activation = match act_name {
            "relu" => Activation::Relu,
            // HF T5 `gated-gelu` / `gelu` uses tanh-approximate NewGELU (matching candle-transformers T5).
            "gelu" | "gelu_new" | "gelu-new" | "gelu_pytorch_tanh" | "gelu-pytorch-tanh" => {
                Activation::NewGelu
            }
            "silu" | "swish" => Activation::Silu,
            other => {
                return Err(candle_core::Error::Msg(format!(
                    "unsupported T5 feed_forward_proj activation `{other}` (from `{proj}`)"
                )));
            }
        };
        Ok(if gated {
            Self::Gated(activation)
        } else {
            Self::Ungated(activation)
        })
    }
}

/// Geometry and normalization configuration for the encoder-only T5 / UMT5 graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T5Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_kv: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub relative_attention_num_buckets: usize,
    pub relative_attention_max_distance: usize,
    pub layer_norm_epsilon: f64,
}

impl T5Config {
    /// Standard HF `google/t5-v1_1-xxl` (FLUX, Mochi, Chroma, SD3).
    pub fn xxl() -> Self {
        Self {
            vocab_size: 32128,
            d_model: 4096,
            d_kv: 64,
            d_ff: 10240,
            num_layers: 24,
            num_heads: 64,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            layer_norm_epsilon: 1e-6,
        }
    }

    /// Standard HF `google/umt5-xxl` (Wan, Bernini, SCAIL-2).
    pub fn umt5_xxl() -> Self {
        Self {
            vocab_size: 256384,
            d_model: 4096,
            d_kv: 64,
            d_ff: 10240,
            num_layers: 24,
            num_heads: 64,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            layer_norm_epsilon: 1e-6,
        }
    }

    /// Standard HF `google/flan-t5-base` (Supra2).
    pub fn flan_t5_base() -> Self {
        Self {
            vocab_size: 32128,
            d_model: 768,
            d_kv: 64,
            d_ff: 2048,
            num_layers: 12,
            num_heads: 12,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            layer_norm_epsilon: 1e-6,
        }
    }
}

/// Parsed HuggingFace T5 / UMT5 `config.json` specification (replaces
/// `candle_transformers::models::t5::Config` deserialization across all media callers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T5HfSpec {
    pub config: T5Config,
    pub rel_pos_bias: RelPosBiasMode,
    pub ffn: T5FfnSpec,
    pub is_decoder: bool,
}

#[derive(Deserialize)]
struct RawHfT5Config {
    vocab_size: usize,
    d_model: usize,
    d_kv: usize,
    d_ff: usize,
    num_layers: usize,
    num_heads: usize,
    #[serde(default = "default_rel_buckets")]
    relative_attention_num_buckets: usize,
    #[serde(default = "default_rel_max_distance")]
    relative_attention_max_distance: usize,
    #[serde(default = "default_ln_eps")]
    layer_norm_epsilon: f64,
    #[serde(default)]
    is_decoder: bool,
    #[serde(default = "default_ff_proj")]
    feed_forward_proj: String,
    #[serde(default)]
    model_type: Option<String>,
}

fn default_rel_buckets() -> usize {
    32
}
fn default_rel_max_distance() -> usize {
    128
}
fn default_ln_eps() -> f64 {
    1e-6
}
fn default_ff_proj() -> String {
    "relu".to_owned()
}

impl T5HfSpec {
    /// Parse a HuggingFace T5 / UMT5 `config.json` string.
    pub fn from_hf_json(json: &str) -> Result<Self> {
        let raw: RawHfT5Config = serde_json::from_str(json)
            .map_err(|e| candle_core::Error::Msg(format!("parse T5 config.json: {e}")))?;
        Self::from_raw(raw)
    }

    /// Parse a HuggingFace T5 / UMT5 `config.json` byte slice.
    pub fn from_hf_slice(bytes: &[u8]) -> Result<Self> {
        let raw: RawHfT5Config = serde_json::from_slice(bytes)
            .map_err(|e| candle_core::Error::Msg(format!("parse T5 config.json: {e}")))?;
        Self::from_raw(raw)
    }

    /// Parse from a `serde_json::Value`.
    pub fn from_hf_value(value: serde_json::Value) -> Result<Self> {
        let raw: RawHfT5Config = serde_json::from_value(value)
            .map_err(|e| candle_core::Error::Msg(format!("parse T5 config value: {e}")))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawHfT5Config) -> Result<Self> {
        let ffn = T5FfnSpec::from_hf_feed_forward_proj(&raw.feed_forward_proj)?;
        let rel_pos_bias = match raw.model_type.as_deref() {
            Some("umt5") => RelPosBiasMode::PerLayer,
            _ => RelPosBiasMode::SharedLayer0,
        };
        Ok(Self {
            config: T5Config {
                vocab_size: raw.vocab_size,
                d_model: raw.d_model,
                d_kv: raw.d_kv,
                d_ff: raw.d_ff,
                num_layers: raw.num_layers,
                num_heads: raw.num_heads,
                relative_attention_num_buckets: raw.relative_attention_num_buckets,
                relative_attention_max_distance: raw.relative_attention_max_distance,
                layer_norm_epsilon: raw.layer_norm_epsilon,
            },
            rel_pos_bias,
            ffn,
            is_decoder: raw.is_decoder,
        })
    }

    /// Extract the optional gated activation matching `T5Encoder::new_bfl`'s signature.
    pub fn gated_activation(&self) -> Option<Activation> {
        match self.ffn {
            T5FfnSpec::Gated(act) => Some(act),
            T5FfnSpec::Ungated(_) => None,
        }
    }
}

/// T5 RMSNorm (mean-of-squares in f32, cast back to input dtype, scale by `weight`).
struct T5LayerNorm {
    weight: Tensor,
    eps: f64,
}

impl T5LayerNorm {
    fn new(dim: usize, eps: f64, vb: &VarBuilder, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, &format!("{prefix}.weight"))?,
            eps,
        })
    }

    fn dtype(&self) -> DType {
        self.weight.dtype()
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let dtype = xs.dtype();
        let xs_f32 = xs.to_dtype(DType::F32)?;
        let variance = xs_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let xs = xs_f32.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let weight = if self.weight.dtype() == dtype {
            self.weight.clone()
        } else {
            self.weight.to_dtype(dtype)?
        };
        __model_proof_output!(xs.to_dtype(dtype)?.broadcast_mul(&weight))
    }
}

/// Native BFL T5 uses Candle's broadcasted no-bias matmul; packed/diffusers/Mochi/Wan use
/// `AdaptLinear::forward_upcast` (inert when dtypes match; supports bf16 weights + f32 acts).
struct T5Projection {
    linear: AdaptLinear,
    storage: T5Storage,
}

impl T5Projection {
    fn new(
        storage: T5Storage,
        vb: &VarBuilder<'_>,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        Ok(Self {
            linear: storage.linear(vb, name, input, output, false)?,
            storage,
        })
    }

    fn resident_weight_bytes(&self) -> usize {
        if let Some(l) = self.linear.dense_base() {
            l.weight().elem_count() * l.weight().dtype().size_in_bytes()
        } else {
            self.linear
                .base_qlinear()
                .map_or(0, crate::quant::QLinear::resident_weight_bytes)
        }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let T5Storage::Dense = self.storage else {
            return self.linear.forward_upcast(xs);
        };
        let dense = self
            .linear
            .dense_base()
            .ok_or_else(|| candle_core::Error::Msg("native T5 projection is not dense".into()))?;
        let weight = dense.weight().to_dtype(xs.dtype())?;
        let weight = match *xs.dims() {
            [b1, b2, _, _] => weight.broadcast_left((b1, b2))?,
            [batch, _, _] => weight.broadcast_left(batch)?,
            _ => weight,
        };
        xs.matmul(&weight.t()?)
    }
}

struct T5LayerFF {
    wi: T5Projection,
    gate: Option<T5Projection>,
    wo: T5Projection,
    activation: Activation,
    layer_norm: T5LayerNorm,
}

impl T5LayerFF {
    fn new(cfg: &T5Config, vb: &VarBuilder, storage: T5Storage, ffn: T5FfnSpec) -> Result<Self> {
        let dense = vb.pp("DenseReluDense");
        let input = |name| T5Projection::new(storage, &dense, name, cfg.d_model, cfg.d_ff);
        let (wi, gate, activation) = match ffn {
            T5FfnSpec::Gated(activation) => (input("wi_0")?, Some(input("wi_1")?), activation),
            T5FfnSpec::Ungated(activation) => (input("wi")?, None, activation),
        };
        Ok(Self {
            wi,
            gate,
            wo: T5Projection::new(storage, &dense, "wo", cfg.d_ff, cfg.d_model)?,
            activation,
            layer_norm: T5LayerNorm::new(cfg.d_model, cfg.layer_norm_epsilon, vb, "layer_norm")?,
        })
    }

    fn resident_weight_bytes(&self) -> usize {
        self.wi.resident_weight_bytes()
            + self
                .gate
                .as_ref()
                .map_or(0, T5Projection::resident_weight_bytes)
            + self.wo.resident_weight_bytes()
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let normed = self.layer_norm.forward(xs)?;
        let mut hidden = self.activation.forward(&self.wi.forward(&normed)?)?;
        if let Some(gate) = &self.gate {
            hidden = hidden.broadcast_mul(&gate.forward(&normed)?)?;
        }
        xs + self.wo.forward(&hidden)?
    }
}

struct T5Attention {
    q: T5Projection,
    k: T5Projection,
    v: T5Projection,
    o: T5Projection,
    relative_attention_bias: Option<QEmbedding>,
    n_heads: usize,
    d_kv: usize,
    inner_dim: usize,
}

impl T5Attention {
    fn new(
        has_rel_bias: bool,
        cfg: &T5Config,
        vb: &VarBuilder,
        storage: T5Storage,
    ) -> Result<Self> {
        let inner_dim = cfg.num_heads * cfg.d_kv;
        Ok(Self {
            q: T5Projection::new(storage, vb, "q", cfg.d_model, inner_dim)?,
            k: T5Projection::new(storage, vb, "k", cfg.d_model, inner_dim)?,
            v: T5Projection::new(storage, vb, "v", cfg.d_model, inner_dim)?,
            o: T5Projection::new(storage, vb, "o", inner_dim, cfg.d_model)?,
            relative_attention_bias: if has_rel_bias {
                Some(storage.embedding(
                    vb,
                    "relative_attention_bias",
                    cfg.relative_attention_num_buckets,
                    cfg.num_heads,
                )?)
            } else {
                None
            },
            n_heads: cfg.num_heads,
            d_kv: cfg.d_kv,
            inner_dim,
        })
    }

    fn resident_weight_bytes(&self) -> usize {
        self.q.resident_weight_bytes()
            + self.k.resident_weight_bytes()
            + self.v.resident_weight_bytes()
            + self.o.resident_weight_bytes()
    }

    fn compute_position_bias(&self, buckets: &Tensor, dtype: DType) -> Result<Tensor> {
        let bias = self
            .relative_attention_bias
            .as_ref()
            .ok_or_else(|| {
                candle_core::Error::Msg(
                    "t5: position bias requested on block without relative_attention_bias".into(),
                )
            })?
            .forward(buckets)?
            .permute((2, 0, 1))?
            .unsqueeze(0)?;
        if bias.dtype() == dtype {
            bias.contiguous()
        } else {
            bias.to_dtype(dtype)?.contiguous()
        }
    }

    fn forward(
        &self,
        xs: &Tensor,
        shared_bias: Option<&Tensor>,
        buckets: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b_sz, q_len) = (xs.dim(0)?, xs.dim(1)?);
        let q = self.q.forward(xs)?;
        let k = self.k.forward(xs)?;
        let v = self.v.forward(xs)?;
        let to_heads = |t: Tensor| -> Result<Tensor> {
            t.reshape((b_sz, q_len, self.n_heads, self.d_kv))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = to_heads(q)?;
        let k = to_heads(k)?;
        let v = to_heads(v)?;
        let computed_bias = match shared_bias {
            Some(_) => None,
            None => Some(self.compute_position_bias(buckets, q.dtype())?),
        };
        let position_bias = shared_bias
            .or(computed_bias.as_ref())
            .expect("either shared or per-layer bias present");
        let mask = mask.map(|m| m.to_dtype(q.dtype())).transpose()?;
        let out = candle_layers::attention::AttentionOp::attend_bhsd_rel_pos_bias(
            &q,
            &k,
            &v,
            position_bias,
            1.0,
            mask.as_ref(),
        )
        .map_err(|e| match e {
            candle_layers::CandleError::Candle(err) => err,
            other => candle_core::Error::Msg(other.to_string()),
        })?;
        let out = out
            .transpose(1, 2)?
            .reshape((b_sz, q_len, self.inner_dim))?;
        Ok((self.o.forward(&out)?, computed_bias))
    }
}

struct T5LayerSelfAttention {
    self_attention: T5Attention,
    layer_norm: T5LayerNorm,
}

impl T5LayerSelfAttention {
    fn new(
        has_rel_bias: bool,
        cfg: &T5Config,
        vb: &VarBuilder,
        storage: T5Storage,
    ) -> Result<Self> {
        Ok(Self {
            self_attention: T5Attention::new(has_rel_bias, cfg, &vb.pp("SelfAttention"), storage)?,
            layer_norm: T5LayerNorm::new(cfg.d_model, cfg.layer_norm_epsilon, vb, "layer_norm")?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        shared_bias: Option<&Tensor>,
        buckets: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let normed = self.layer_norm.forward(xs)?;
        let (ys, pb) = self
            .self_attention
            .forward(&normed, shared_bias, buckets, mask)?;
        Ok(((xs + ys)?, pb))
    }
}

struct T5Block {
    self_attn: T5LayerSelfAttention,
    ff: T5LayerFF,
}

impl T5Block {
    fn new(
        has_rel_bias: bool,
        cfg: &T5Config,
        vb: &VarBuilder,
        storage: T5Storage,
        ffn: T5FfnSpec,
    ) -> Result<Self> {
        let vb = vb.pp("layer");
        Ok(Self {
            self_attn: T5LayerSelfAttention::new(has_rel_bias, cfg, &vb.pp("0"), storage)?,
            ff: T5LayerFF::new(cfg, &vb.pp("1"), storage, ffn)?,
        })
    }

    fn resident_weight_bytes(&self) -> usize {
        self.self_attn.self_attention.resident_weight_bytes() + self.ff.resident_weight_bytes()
    }

    fn forward(
        &self,
        xs: &Tensor,
        shared_bias: Option<&Tensor>,
        buckets: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (xs, pb) = self.self_attn.forward(xs, shared_bias, buckets, mask)?;
        Ok((self.ff.forward(&xs)?, pb))
    }
}

/// Shared Candle T5 / UMT5 encoder tower.
pub struct T5Encoder {
    shared: QEmbedding,
    blocks: Vec<T5Block>,
    final_layer_norm: T5LayerNorm,
    cfg: T5Config,
    rel_pos_bias: RelPosBiasMode,
}

impl T5Encoder {
    /// Load an HF T5-v1.1 encoder (`shared`, `encoder.block.*`, `encoder.final_layer_norm`,
    /// block-0 relative bias, gated NewGELU FFN, packed-detect storage at `MLX_GROUP_SIZE`).
    pub fn new(cfg: &T5Config, vb: VarBuilder) -> Result<Self> {
        Self::load(
            cfg,
            vb,
            "shared",
            T5Storage::PackedDetect {
                group_size: MLX_GROUP_SIZE,
            },
            RelPosBiasMode::SharedLayer0,
            T5FfnSpec::Gated(Activation::NewGelu),
        )
    }

    /// Load a native dense BFL T5 encoder honoring the config's feed-forward layout (`None`
    /// selects ungated ReLU) and key fallback precedence (`shared` / `decoder.embed_tokens` /
    /// `encoder.embed_tokens`).
    pub fn new_bfl(
        cfg: &T5Config,
        vb: VarBuilder,
        gated_activation: Option<Activation>,
    ) -> Result<Self> {
        let prefix = bfl_t5_embedding_prefix(|name| vb.contains_tensor(name));
        Self::load(
            cfg,
            vb,
            prefix,
            T5Storage::Dense,
            RelPosBiasMode::SharedLayer0,
            T5FfnSpec::from_optional_gated(gated_activation),
        )
    }

    /// Load any HF T5 / UMT5 encoder directly from a parsed [`T5HfSpec`] (used by Chroma, SD3,
    /// Supra2, and FLUX). Checks `is_decoder == false`, honors `rel_pos_bias` and `ffn`, and uses
    /// `storage`.
    pub fn new_from_hf_spec(spec: &T5HfSpec, vb: VarBuilder, storage: T5Storage) -> Result<Self> {
        if spec.is_decoder {
            return Err(candle_core::Error::Msg(
                "T5 config selects a decoder, expected an encoder".into(),
            ));
        }
        let prefix = bfl_t5_embedding_prefix(|name| vb.contains_tensor(name));
        Self::load(
            &spec.config,
            vb,
            prefix,
            storage,
            spec.rel_pos_bias,
            spec.ffn,
        )
    }

    /// Load a UMT5 encoder (`google/umt5-xxl`: per-layer relative-position bias, gated NewGELU
    /// FFN, packed-detect storage at `group_size`, `"shared"` token embedding).
    pub fn new_umt5(cfg: &T5Config, vb: VarBuilder, group_size: usize) -> Result<Self> {
        Self::load(
            cfg,
            vb,
            "shared",
            T5Storage::PackedDetect { group_size },
            RelPosBiasMode::PerLayer,
            T5FfnSpec::Gated(Activation::NewGelu),
        )
    }

    fn load(
        cfg: &T5Config,
        vb: VarBuilder,
        embedding_prefix: &str,
        storage: T5Storage,
        rel_pos_bias: RelPosBiasMode,
        ffn: T5FfnSpec,
    ) -> Result<Self> {
        let shared = storage.embedding(&vb, embedding_prefix, cfg.vocab_size, cfg.d_model)?;
        let enc = vb.pp("encoder");
        let block_vb = enc.pp("block");
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let has_rel_bias = match rel_pos_bias {
                RelPosBiasMode::SharedLayer0 => i == 0,
                RelPosBiasMode::PerLayer => true,
            };
            blocks.push(T5Block::new(
                has_rel_bias,
                cfg,
                &block_vb.pp(i),
                storage,
                ffn,
            )?);
        }
        let final_layer_norm = T5LayerNorm::new(
            cfg.d_model,
            cfg.layer_norm_epsilon,
            &enc,
            "final_layer_norm",
        )?;
        Ok(Self {
            shared,
            blocks,
            final_layer_norm,
            cfg: *cfg,
            rel_pos_bias,
        })
    }

    /// Distinct retained projection weights and dense device token embedding bytes (Wan footprint
    /// accounting; excludes relative bias, norms, and host-resident packed embeddings).
    pub fn resident_weight_bytes(&self) -> usize {
        let embedding = match &self.shared {
            QEmbedding::Dense(e) => {
                e.embeddings().elem_count() * e.embeddings().dtype().size_in_bytes()
            }
            QEmbedding::Quantized { .. } => 0,
        };
        embedding
            + self
                .blocks
                .iter()
                .map(T5Block::resident_weight_bytes)
                .sum::<usize>()
    }

    /// Dtype of the loaded final layer norm weight (matches the checkpoint's load dtype).
    pub fn final_layer_norm_dtype(&self) -> DType {
        self.final_layer_norm.dtype()
    }

    /// Encode `input_ids` `[B, L]` → `[B, L, d_model]`, casting token embeddings to `out_dtype`
    /// before the encoder stack. Unmasked.
    pub fn forward(&self, input_ids: &Tensor, out_dtype: DType) -> Result<Tensor> {
        self.forward_masked(input_ids, out_dtype, None)
    }

    /// Encode `input_ids` `[B, L]` with an optional additive key-padding `mask` (broadcastable to
    /// `[B, heads, L, L]`), casting token embeddings to `out_dtype`.
    pub fn forward_masked(
        &self,
        input_ids: &Tensor,
        out_dtype: DType,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_inner(input_ids, Some(out_dtype), mask)
    }

    /// Encode `input_ids` `[B, L]` at the encoder's load dtype (no embedding dtype cast; matches
    /// UMT5 / Chroma / SD3 / Supra2 native-dtype execution).
    pub fn forward_in_load_dtype(
        &self,
        input_ids: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_inner(input_ids, None, mask)
    }

    fn forward_inner(
        &self,
        input_ids: &Tensor,
        out_dtype: Option<DType>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut hidden = self.shared.forward(input_ids)?;
        if let Some(dt) = out_dtype {
            hidden = hidden.to_dtype(dt)?;
        }
        let seq_len = hidden.dim(1)?;
        let buckets = relative_buckets(
            seq_len,
            seq_len,
            self.cfg.relative_attention_num_buckets,
            self.cfg.relative_attention_max_distance,
            hidden.device(),
        )?;
        let mut shared_bias: Option<Tensor> = None;
        for block in &self.blocks {
            let (h, computed) = block.forward(
                &hidden,
                match self.rel_pos_bias {
                    RelPosBiasMode::SharedLayer0 => shared_bias.as_ref(),
                    RelPosBiasMode::PerLayer => None,
                },
                &buckets,
                mask,
            )?;
            hidden = h;
            if self.rel_pos_bias == RelPosBiasMode::SharedLayer0 && shared_bias.is_none() {
                shared_bias = computed;
            }
        }
        self.final_layer_norm.forward(&hidden)
    }
}

/// Bidirectional T5 relative-position bucket table `[q_len, kv_len]` (u32).
pub fn relative_buckets(
    q_len: usize,
    kv_len: usize,
    num_buckets_total: usize,
    max_distance: usize,
    device: &Device,
) -> Result<Tensor> {
    let num_buckets = num_buckets_total as u32 / 2;
    let max_exact = num_buckets / 2;
    let rel: Vec<Vec<u32>> = (0..q_len as u32)
        .map(|i| {
            (0..kv_len as u32)
                .map(|j| {
                    if i < j {
                        if j - i < max_exact {
                            j - i + num_buckets
                        } else {
                            let b = f32::log(
                                (j - i) as f32 / max_exact as f32,
                                max_distance as f32 / max_exact as f32,
                            ) * (num_buckets - max_exact) as f32;
                            u32::min(
                                max_exact + num_buckets + b as u32,
                                num_buckets_total as u32 - 1,
                            )
                        }
                    } else if i - j < max_exact {
                        i - j
                    } else {
                        let b = f32::log(
                            (i - j) as f32 / max_exact as f32,
                            max_distance as f32 / max_exact as f32,
                        ) * (num_buckets - max_exact) as f32;
                        u32::min(max_exact + b as u32, num_buckets - 1)
                    }
                })
                .collect()
        })
        .collect();
    Tensor::new(rel, device)
}

pub(crate) fn bfl_t5_embedding_prefix(contains: impl Fn(&str) -> bool) -> &'static str {
    if contains("shared.weight") {
        "shared"
    } else if contains("decoder.embed_tokens")
        || (!contains("encoder.embed_tokens.weight") && contains("decoder.embed_tokens.weight"))
    {
        "decoder.embed_tokens"
    } else {
        "encoder.embed_tokens"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfl_t5_embedding_keeps_native_key_precedence_and_fallback() {
        let prefix = |present: &[&str]| bfl_t5_embedding_prefix(|name| present.contains(&name));
        assert_eq!(
            prefix(&[
                "shared.weight",
                "decoder.embed_tokens",
                "encoder.embed_tokens.weight"
            ]),
            "shared"
        );
        assert_eq!(
            prefix(&["decoder.embed_tokens", "encoder.embed_tokens.weight"]),
            "decoder.embed_tokens"
        );
        assert_eq!(
            prefix(&["decoder.embed_tokens.weight", "encoder.embed_tokens.weight"]),
            "encoder.embed_tokens"
        );
        assert_eq!(
            prefix(&["decoder.embed_tokens.weight"]),
            "decoder.embed_tokens"
        );
        assert_eq!(prefix(&[]), "encoder.embed_tokens");
    }

    #[test]
    fn hf_t5_spec_parses_gated_ungated_and_umt5_configs() {
        let xxl = T5HfSpec::from_hf_json(
            r#"{"vocab_size":32128,"d_model":4096,"d_kv":64,"d_ff":10240,"num_layers":24,"num_heads":64,"feed_forward_proj":"gated-gelu"}"#,
        )
        .unwrap();
        assert_eq!(xxl.config, T5Config::xxl());
        assert_eq!(xxl.rel_pos_bias, RelPosBiasMode::SharedLayer0);
        assert_eq!(xxl.ffn, T5FfnSpec::Gated(Activation::NewGelu));
        assert!(!xxl.is_decoder);

        let umt5 = T5HfSpec::from_hf_json(
            r#"{"model_type":"umt5","vocab_size":256384,"d_model":4096,"d_kv":64,"d_ff":10240,"num_layers":24,"num_heads":64,"feed_forward_proj":"gated-gelu"}"#,
        )
        .unwrap();
        assert_eq!(umt5.config, T5Config::umt5_xxl());
        assert_eq!(umt5.rel_pos_bias, RelPosBiasMode::PerLayer);

        let legacy = T5HfSpec::from_hf_json(
            r#"{"vocab_size":32128,"d_model":768,"d_kv":64,"d_ff":2048,"num_layers":12,"num_heads":12}"#,
        )
        .unwrap();
        assert_eq!(legacy.ffn, T5FfnSpec::Ungated(Activation::Relu));
    }
}
