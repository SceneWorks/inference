//! Shared Candle CLIP text encoder tower (`SW-7004`).
//!
//! Unifies CLIP-L (FLUX, SDXL TE1, SD3, CLIP), OpenCLIP-bigG (SDXL TE2, SD3), and CLIP-H (SAM3)
//! behind one parameterized implementation, eliminating all production
//! `candle_transformers::models::{clip, stable_diffusion::clip}` encoder calls and the duplicated
//! towers in `candle-gen-sdxl` and `candle-gen-sam3`.

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn as nn;
use candle_nn::{LayerNorm, Module, VarBuilder};

use crate::quant::{
    embedding_gs, AdaptLinear, ComponentFold, DenseLinear, QEmbedding, QLinear, MLX_GROUP_SIZE,
};
use crate::weights::Weights;

/// Default CLIP LayerNorm epsilon.
pub const CLIP_LN_EPS: f64 = 1e-5;

/// CLIP MLP activation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipActivation {
    QuickGelu,
    Gelu,
    GeluErf,
}

impl Module for ClipActivation {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QuickGelu => xs * nn::ops::sigmoid(&(xs * 1.702f64)?)?,
            Self::Gelu => xs.gelu(),
            Self::GeluErf => xs.gelu_erf(),
        }
    }
}

/// Strategy for selecting each row's EOS position when pooling `final_layer_norm(last_hidden)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EosPoolStrategy {
    /// First occurrence of the maximal token id (PyTorch / HF `argmax` semantics; parity-critical
    /// when `pad_token_id == eos_token_id`, e.g. SD3 CLIP-L).
    FirstArgmax,
    /// Candle tensor `argmax` (`input_ids.argmax(D::Minus1)` — FLUX / stock CLIP semantics).
    TensorArgmax,
}

/// Storage policy when constructing a [`ClipTextTower`] from a [`VarBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipStorage {
    /// Dense `candle_nn::Linear` + `candle_nn::Embedding` (BFL FLUX / dense HF snapshots).
    Dense,
    /// Packed-detect linears (`QLinear::linear_detect_gs`) with dense embeddings (SDXL tiers).
    PackedLinears { group_size: usize },
    /// Packed-detect linears AND packed-detect embeddings (diffusers FLUX packed tiers).
    PackedAll { group_size: usize },
}

impl ClipStorage {
    fn linear(
        self,
        vb: &VarBuilder<'_>,
        name: &str,
        in_dim: usize,
        out_dim: usize,
        bias: bool,
    ) -> Result<AdaptLinear> {
        match self {
            Self::Dense => Ok(AdaptLinear::from_dense(
                nn::linear_b(in_dim, out_dim, bias, vb.pp(name))?,
                in_dim,
                out_dim,
            )),
            Self::PackedLinears { group_size } | Self::PackedAll { group_size } => {
                AdaptLinear::linear_detect_gs(in_dim, out_dim, vb, name, bias, group_size)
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
            Self::Dense | Self::PackedLinears { .. } => {
                QEmbedding::embedding(vocab, hidden, vb.pp(name))
            }
            Self::PackedAll { group_size } => embedding_gs(vb, name, vocab, hidden, group_size),
        }
    }
}

/// Configuration for the shared Candle CLIP text tower.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub activation: ClipActivation,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub pad_with: Option<String>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f64,
}

impl ClipTextConfig {
    /// CLIP-L / ViT-L (`openai/clip-vit-large-patch14`, 77 tokens, QuickGELU).
    pub fn clip_l_77() -> Self {
        Self {
            vocab_size: 49408,
            embed_dim: 768,
            activation: ClipActivation::QuickGelu,
            intermediate_size: 3072,
            max_position_embeddings: 77,
            pad_with: None,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            projection_dim: 768,
            layer_norm_eps: CLIP_LN_EPS,
        }
    }

    /// SDXL / SD3 CLIP-L (`text_encoder/`, `pad_with = "!"`, QuickGELU).
    pub fn sdxl() -> Self {
        Self {
            pad_with: Some("!".to_string()),
            ..Self::clip_l_77()
        }
    }

    /// OpenCLIP bigG (`text_encoder_2/` for SDXL and SD3, 32 layers, 1280-wide, GELU).
    pub fn openclip_bigg_77() -> Self {
        Self {
            vocab_size: 49408,
            embed_dim: 1280,
            activation: ClipActivation::Gelu,
            intermediate_size: 5120,
            max_position_embeddings: 77,
            pad_with: Some("!".to_string()),
            num_hidden_layers: 32,
            num_attention_heads: 20,
            projection_dim: 1280,
            layer_norm_eps: CLIP_LN_EPS,
        }
    }

    /// Alias of [`Self::openclip_bigg_77`] matching SDXL naming.
    pub fn sdxl2() -> Self {
        Self::openclip_bigg_77()
    }

    /// SAM3 CLIP-H text tower (24 layers, 1024-wide, 16 heads, 32 tokens, exact GELU-erf).
    pub fn sam3_clip_h_32() -> Self {
        Self {
            vocab_size: 49408,
            embed_dim: 1024,
            activation: ClipActivation::GeluErf,
            intermediate_size: 4096,
            max_position_embeddings: 32,
            pad_with: None,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            projection_dim: 256,
            layer_norm_eps: CLIP_LN_EPS,
        }
    }
}

fn clip_layer_norm_vb(dim: usize, eps: f64, vb: &VarBuilder, prefix: &str) -> Result<LayerNorm> {
    let w = vb.get(dim, &format!("{prefix}.weight"))?;
    let b = vb.get(dim, &format!("{prefix}.bias"))?;
    Ok(LayerNorm::new(w, b, eps))
}

fn layer_norm_to_device(norm: &mut LayerNorm, device: &Device) -> Result<()> {
    let weight = norm.weight().to_device(device)?;
    let bias = norm.bias().map(|bias| bias.to_device(device)).transpose()?;
    *norm = match (norm.remove_mean(), bias) {
        (true, Some(bias)) => LayerNorm::new(weight, bias, norm.eps()),
        (true, None) => LayerNorm::new_no_bias(weight, norm.eps()),
        (false, None) => LayerNorm::rms_norm(weight, norm.eps()),
        (false, Some(_)) => unreachable!("RMSNorm cannot carry a bias"),
    };
    Ok(())
}

fn weights_tensor(
    w: &impl candle_layers::CandleWeightSource,
    key: &str,
    dtype: DType,
) -> Result<Tensor> {
    let tensor = w
        .require(key)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    if tensor.dtype() == dtype {
        return Ok(tensor);
    }
    tensor
        .to_device(&Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(tensor.device())
}

#[cfg(test)]
fn weights_linear_transposed(
    w: &impl candle_layers::CandleWeightSource,
    name: &str,
) -> Result<AdaptLinear> {
    weights_linear_transposed_dtype(w, name, DType::F32)
}

fn weights_linear_transposed_dtype(
    w: &impl candle_layers::CandleWeightSource,
    name: &str,
    dtype: DType,
) -> Result<AdaptLinear> {
    let has_bias = w.contains(&format!("{name}.bias"));
    if let Some(layer) = w
        .native_linear(name, has_bias)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?
    {
        let (out_dim, in_dim) = layer.weight_dims()?;
        return Ok(AdaptLinear::from_qlinear(
            QLinear::from_dense(DenseLinear::Linear(layer)),
            in_dim,
            out_dim,
        ));
    }
    let weight = weights_tensor(w, &format!("{name}.weight"), dtype)?;
    let (out_dim, in_dim) = weight.dims2()?;
    let bias = if has_bias {
        Some(weights_tensor(w, &format!("{name}.bias"), dtype)?)
    } else {
        None
    };
    Ok(AdaptLinear::from_qlinear(
        QLinear::from_dense(DenseLinear::Transposed {
            weight_t: weight.t()?.contiguous()?,
            bias,
        }),
        in_dim,
        out_dim,
    ))
}

fn tensor_storage_bytes(t: &Tensor) -> usize {
    t.elem_count().saturating_mul(t.dtype().size_in_bytes())
}

fn layer_norm_bytes(norm: &LayerNorm) -> usize {
    tensor_storage_bytes(norm.weight()) + norm.bias().map_or(0, tensor_storage_bytes)
}

fn qembedding_bytes(emb: &QEmbedding) -> usize {
    match emb {
        QEmbedding::Dense(e) => tensor_storage_bytes(e.embeddings()),
        QEmbedding::Quantized { .. } => emb
            .resident_storage()
            .map_or(0, |s| s.host_packed_bytes + s.device_table_bytes),
    }
}

fn adapt_linear_bytes(lin: &AdaptLinear) -> usize {
    if let Some(dense) = lin.dense_base() {
        tensor_storage_bytes(dense.weight()) + dense.bias().map_or(0, tensor_storage_bytes)
    } else {
        lin.base_qlinear().map_or(0, QLinear::resident_weight_bytes)
    }
}

fn clip_linear_forward(lin: &AdaptLinear, x: &Tensor) -> Result<Tensor> {
    if x.device().is_cpu() && x.dtype() == DType::BF16 {
        let x32 = x.to_dtype(DType::F32)?;
        let y = if let Some(q) = lin.base_qlinear() {
            q.forward_upcast(&x32)?
        } else {
            lin.forward_upcast(&x32)?
        };
        return y.to_dtype(DType::BF16);
    }
    lin.forward(x)
}

fn join_prefix(prefix: &str, leaf: &str) -> String {
    if prefix.is_empty() {
        leaf.to_owned()
    } else {
        format!("{prefix}.{leaf}")
    }
}

struct ClipEmbeddings {
    token_embedding: QEmbedding,
    position_embedding: QEmbedding,
    position_ids: Tensor,
    max_position_embeddings: usize,
}

impl ClipEmbeddings {
    fn from_vb(cfg: &ClipTextConfig, vb: &VarBuilder, storage: ClipStorage) -> Result<Self> {
        let emb = vb.pp("embeddings");
        Ok(Self {
            token_embedding: storage.embedding(
                &emb,
                "token_embedding",
                cfg.vocab_size,
                cfg.embed_dim,
            )?,
            position_embedding: storage.embedding(
                &emb,
                "position_embedding",
                cfg.max_position_embeddings,
                cfg.embed_dim,
            )?,
            position_ids: Tensor::arange(0u32, cfg.max_position_embeddings as u32, vb.device())?
                .unsqueeze(0)?,
            max_position_embeddings: cfg.max_position_embeddings,
        })
    }

    fn from_weights_dtype(w: &Weights, clip_prefix: &str, dtype: DType) -> Result<Self> {
        let tok_w = weights_tensor(
            w,
            &join_prefix(clip_prefix, "embeddings.token_embedding.weight"),
            dtype,
        )?;
        let pos_w = weights_tensor(
            w,
            &join_prefix(clip_prefix, "embeddings.position_embedding.weight"),
            dtype,
        )?;
        let hidden = tok_w.dim(1)?;
        let max_pos = pos_w.dim(0)?;
        let device = tok_w.device().clone();
        Ok(Self {
            token_embedding: QEmbedding::Dense(nn::Embedding::new(tok_w, hidden)),
            position_embedding: QEmbedding::Dense(nn::Embedding::new(pos_w, hidden)),
            position_ids: Tensor::arange(0u32, max_pos as u32, &device)?.unsqueeze(0)?,
            max_position_embeddings: max_pos,
        })
    }

    fn resident_weight_bytes(&self) -> usize {
        qembedding_bytes(&self.token_embedding) + qembedding_bytes(&self.position_embedding)
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        if let QEmbedding::Dense(e) = &self.token_embedding {
            self.token_embedding = QEmbedding::Dense(nn::Embedding::new(
                e.embeddings().to_device(device)?,
                e.hidden_size(),
            ));
        }
        if let QEmbedding::Dense(e) = &self.position_embedding {
            self.position_embedding = QEmbedding::Dense(nn::Embedding::new(
                e.embeddings().to_device(device)?,
                e.hidden_size(),
            ));
        }
        self.position_ids = self.position_ids.to_device(device)?;
        Ok(())
    }

    fn device(&self) -> Device {
        self.position_ids.device().clone()
    }

    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let seq_length = input_ids.dim(D::Minus1)?;
        if seq_length > self.max_position_embeddings {
            return Err(candle_core::Error::Msg(format!(
                "clip text: sequence length {seq_length} exceeds max_position_embeddings ({})",
                self.max_position_embeddings
            )));
        }
        let inputs_embeds = self.token_embedding.forward(input_ids)?;
        let position_ids = self.position_ids.narrow(1, 0, seq_length)?;
        let position_embedding = self.position_embedding.forward(&position_ids)?;
        inputs_embeds.broadcast_add(&position_embedding)
    }
}

struct ClipAttention {
    q_proj: AdaptLinear,
    k_proj: AdaptLinear,
    v_proj: AdaptLinear,
    out_proj: AdaptLinear,
    head_dim: usize,
    scale: f64,
    num_heads: usize,
}

impl ClipAttention {
    fn from_vb(cfg: &ClipTextConfig, vb: &VarBuilder, storage: ClipStorage) -> Result<Self> {
        let d = cfg.embed_dim;
        let head_dim = d / cfg.num_attention_heads;
        let lin = |name| storage.linear(vb, name, d, d, true);
        Ok(Self {
            q_proj: lin("q_proj")?,
            k_proj: lin("k_proj")?,
            v_proj: lin("v_proj")?,
            out_proj: lin("out_proj")?,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
            num_heads: cfg.num_attention_heads,
        })
    }

    fn from_weights_dtype(
        cfg: &ClipTextConfig,
        w: &Weights,
        prefix: &str,
        dtype: DType,
    ) -> Result<Self> {
        let head_dim = cfg.embed_dim / cfg.num_attention_heads;
        let lin = |name| weights_linear_transposed_dtype(w, &join_prefix(prefix, name), dtype);
        Ok(Self {
            q_proj: lin("q_proj")?,
            k_proj: lin("k_proj")?,
            v_proj: lin("v_proj")?,
            out_proj: lin("out_proj")?,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
            num_heads: cfg.num_attention_heads,
        })
    }

    fn shape(&self, xs: &Tensor, seq_len: usize, bsz: usize) -> Result<Tensor> {
        xs.reshape((bsz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()
    }

    fn forward(&self, xs: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let in_dtype = xs.dtype();
        let (bsz, seq_len, embed_dim) = xs.dims3()?;
        let q = (clip_linear_forward(&self.q_proj, xs)? * self.scale)?;
        let q = self.shape(&q, seq_len, bsz)?.to_dtype(DType::F32)?;
        let k = self
            .shape(&clip_linear_forward(&self.k_proj, xs)?, seq_len, bsz)?
            .to_dtype(DType::F32)?;
        let v = self
            .shape(&clip_linear_forward(&self.v_proj, xs)?, seq_len, bsz)?
            .to_dtype(DType::F32)?;
        let attn_output = candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
            &q,
            &k,
            &v,
            1.0,
            Some(attention_mask),
            |s| nn::ops::softmax(s, D::Minus1),
            crate::attention::ATTN_SCORES_BUDGET,
        )?
        .to_dtype(in_dtype)?;
        let attn_output = attn_output
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bsz, seq_len, embed_dim))?;
        clip_linear_forward(&self.out_proj, &attn_output)
    }

    fn quantize_onto(&mut self, quant: gen_core::Quant, device: &Device) -> Result<()> {
        for proj in [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.out_proj,
        ] {
            proj.quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        }
        Ok(())
    }

    fn quantize_int8_fast(&mut self, quant: gen_core::Quant) -> Result<()> {
        let fold = ComponentFold::Int8Fast {
            skip_indivisible: true,
            flatten_leading: true,
            cast_back: true,
        };
        for proj in [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.out_proj,
        ] {
            proj.quantize_component(quant, fold)?;
        }
        Ok(())
    }

    fn resident_weight_bytes(&self) -> usize {
        adapt_linear_bytes(&self.q_proj)
            + adapt_linear_bytes(&self.k_proj)
            + adapt_linear_bytes(&self.v_proj)
            + adapt_linear_bytes(&self.out_proj)
    }

    fn all_packed(&self) -> bool {
        self.q_proj.is_quantized()
            && self.k_proj.is_quantized()
            && self.v_proj.is_quantized()
            && self.out_proj.is_quantized()
    }
}

struct ClipMlp {
    fc1: AdaptLinear,
    fc2: AdaptLinear,
    activation: ClipActivation,
}

impl ClipMlp {
    fn from_vb(cfg: &ClipTextConfig, vb: &VarBuilder, storage: ClipStorage) -> Result<Self> {
        Ok(Self {
            fc1: storage.linear(vb, "fc1", cfg.embed_dim, cfg.intermediate_size, true)?,
            fc2: storage.linear(vb, "fc2", cfg.intermediate_size, cfg.embed_dim, true)?,
            activation: cfg.activation,
        })
    }

    fn from_weights_dtype(
        cfg: &ClipTextConfig,
        w: &Weights,
        prefix: &str,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            fc1: weights_linear_transposed_dtype(w, &join_prefix(prefix, "fc1"), dtype)?,
            fc2: weights_linear_transposed_dtype(w, &join_prefix(prefix, "fc2"), dtype)?,
            activation: cfg.activation,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = clip_linear_forward(&self.fc1, xs)?;
        clip_linear_forward(&self.fc2, &self.activation.forward(&xs)?)
    }

    fn quantize_onto(&mut self, quant: gen_core::Quant, device: &Device) -> Result<()> {
        self.fc1
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.fc2
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))
    }

    fn quantize_int8_fast(&mut self, quant: gen_core::Quant) -> Result<()> {
        let fold = ComponentFold::Int8Fast {
            skip_indivisible: true,
            flatten_leading: true,
            cast_back: true,
        };
        self.fc1.quantize_component(quant, fold)?;
        self.fc2.quantize_component(quant, fold)
    }

    fn resident_weight_bytes(&self) -> usize {
        adapt_linear_bytes(&self.fc1) + adapt_linear_bytes(&self.fc2)
    }

    fn all_packed(&self) -> bool {
        self.fc1.is_quantized() && self.fc2.is_quantized()
    }
}

struct ClipLayer {
    self_attn: ClipAttention,
    layer_norm1: LayerNorm,
    mlp: ClipMlp,
    layer_norm2: LayerNorm,
}

impl ClipLayer {
    fn from_vb(cfg: &ClipTextConfig, vb: &VarBuilder, storage: ClipStorage) -> Result<Self> {
        Ok(Self {
            self_attn: ClipAttention::from_vb(cfg, &vb.pp("self_attn"), storage)?,
            layer_norm1: clip_layer_norm_vb(cfg.embed_dim, cfg.layer_norm_eps, vb, "layer_norm1")?,
            mlp: ClipMlp::from_vb(cfg, &vb.pp("mlp"), storage)?,
            layer_norm2: clip_layer_norm_vb(cfg.embed_dim, cfg.layer_norm_eps, vb, "layer_norm2")?,
        })
    }

    fn from_weights_dtype(
        cfg: &ClipTextConfig,
        w: &Weights,
        prefix: &str,
        dtype: DType,
    ) -> Result<Self> {
        let ln = |name: &str| -> Result<LayerNorm> {
            Ok(LayerNorm::new(
                weights_tensor(w, &join_prefix(prefix, &format!("{name}.weight")), dtype)?,
                weights_tensor(w, &join_prefix(prefix, &format!("{name}.bias")), dtype)?,
                cfg.layer_norm_eps,
            ))
        };
        Ok(Self {
            self_attn: ClipAttention::from_weights_dtype(
                cfg,
                w,
                &join_prefix(prefix, "self_attn"),
                dtype,
            )?,
            layer_norm1: ln("layer_norm1")?,
            mlp: ClipMlp::from_weights_dtype(cfg, w, &join_prefix(prefix, "mlp"), dtype)?,
            layer_norm2: ln("layer_norm2")?,
        })
    }

    fn forward(&self, xs: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let residual = xs;
        let xs = __model_proof_output!(self.layer_norm1.forward(xs))?;
        let xs = self.self_attn.forward(&xs, attention_mask)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let ys = __model_proof_output!(self.layer_norm2.forward(&xs))?;
        let ys = self.mlp.forward(&ys)?;
        ys + residual
    }

    fn quantize_onto(&mut self, quant: gen_core::Quant, device: &Device) -> Result<()> {
        self.self_attn.quantize_onto(quant, device)?;
        self.mlp.quantize_onto(quant, device)?;
        layer_norm_to_device(&mut self.layer_norm1, device)?;
        layer_norm_to_device(&mut self.layer_norm2, device)
    }

    fn quantize_int8_fast(&mut self, quant: gen_core::Quant) -> Result<()> {
        self.self_attn.quantize_int8_fast(quant)?;
        self.mlp.quantize_int8_fast(quant)
    }

    fn all_packed(&self) -> bool {
        self.self_attn.all_packed() && self.mlp.all_packed()
    }

    fn resident_weight_bytes(&self) -> usize {
        self.self_attn.resident_weight_bytes()
            + self.mlp.resident_weight_bytes()
            + layer_norm_bytes(&self.layer_norm1)
            + layer_norm_bytes(&self.layer_norm2)
    }
}

/// Shared Candle CLIP text encoder tower.
pub struct ClipTextTower {
    embeddings: ClipEmbeddings,
    layers: Vec<ClipLayer>,
    final_layer_norm: LayerNorm,
    /// Optional per-token projection head (e.g. SAM3's 1024→256 `detector_model.text_projection`).
    per_token_projection: Option<AdaptLinear>,
}

impl std::fmt::Debug for ClipTextTower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClipTextTower")
            .field("num_layers", &self.layers.len())
            .field(
                "has_per_token_projection",
                &self.per_token_projection.is_some(),
            )
            .finish()
    }
}

impl ClipTextTower {
    /// Load from `vb` already positioned at the CLIP `text_model` prefix (`vb.pp("text_model")`).
    pub fn from_var_builder(
        cfg: &ClipTextConfig,
        vb: VarBuilder,
        storage: ClipStorage,
    ) -> Result<Self> {
        let embeddings = ClipEmbeddings::from_vb(cfg, &vb, storage)?;
        let enc = vb.pp("encoder").pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipLayer::from_vb(cfg, &enc.pp(i), storage)?);
        }
        let final_layer_norm =
            clip_layer_norm_vb(cfg.embed_dim, cfg.layer_norm_eps, &vb, "final_layer_norm")?;
        Ok(Self {
            embeddings,
            layers,
            final_layer_norm,
            per_token_projection: None,
        })
    }

    /// Load from a root CLIP `VarBuilder` (enters `vb.pp("text_model")`), matching SDXL/SD3 layout.
    pub fn from_var_builder_root(
        cfg: &ClipTextConfig,
        vb: VarBuilder,
        storage: ClipStorage,
    ) -> Result<Self> {
        Self::from_var_builder(cfg, vb.pp("text_model"), storage)
    }

    /// Load from a [`Weights`] map in F32 (used by SAM3: `clip_prefix` =
    /// `"detector_model.text_encoder.text_model"`, `proj_prefix` =
    /// `Some("detector_model.text_projection")`).
    pub fn from_weights(
        cfg: &ClipTextConfig,
        w: &Weights,
        clip_prefix: &str,
        proj_prefix: Option<&str>,
    ) -> Result<Self> {
        Self::from_weights_dtype(cfg, w, clip_prefix, proj_prefix, DType::F32)
    }

    /// Load from a [`Weights`] map coerced to `dtype` (e.g. `DType::BF16` for SAM3 OPT-24
    /// reduced-VRAM execution, or `DType::F32` for the dense F32 reference).
    pub fn from_weights_dtype(
        cfg: &ClipTextConfig,
        w: &Weights,
        clip_prefix: &str,
        proj_prefix: Option<&str>,
        dtype: DType,
    ) -> Result<Self> {
        let embeddings = ClipEmbeddings::from_weights_dtype(w, clip_prefix, dtype)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipLayer::from_weights_dtype(
                cfg,
                w,
                &join_prefix(clip_prefix, &format!("encoder.layers.{i}")),
                dtype,
            )?);
        }
        let final_layer_norm = LayerNorm::new(
            weights_tensor(
                w,
                &join_prefix(clip_prefix, "final_layer_norm.weight"),
                dtype,
            )?,
            weights_tensor(w, &join_prefix(clip_prefix, "final_layer_norm.bias"), dtype)?,
            cfg.layer_norm_eps,
        );
        let per_token_projection = proj_prefix
            .map(|p| weights_linear_transposed_dtype(w, p, dtype))
            .transpose()?;
        Ok(Self {
            embeddings,
            layers,
            final_layer_norm,
            per_token_projection,
        })
    }

    /// Resident storage bytes for this tower's embeddings, layer projections, norms, and optional
    /// per-token projection.
    pub fn resident_weight_bytes(&self) -> usize {
        self.embeddings.resident_weight_bytes()
            + self
                .layers
                .iter()
                .map(ClipLayer::resident_weight_bytes)
                .sum::<usize>()
            + layer_norm_bytes(&self.final_layer_norm)
            + self
                .per_token_projection
                .as_ref()
                .map_or(0, adapt_linear_bytes)
    }

    /// CPU-stage a fused CLIP tower, fold each projection directly onto `device`, and move dense
    /// embeddings/norms (SDXL fused-LDM path).
    pub fn quantize_onto(&mut self, quant: gen_core::Quant, device: &Device) -> Result<()> {
        self.embeddings.move_to_device(device)?;
        for layer in &mut self.layers {
            layer.quantize_onto(quant, device)?;
        }
        layer_norm_to_device(&mut self.final_layer_norm, device)?;
        if let Some(proj) = &mut self.per_token_projection {
            proj.quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        }
        Ok(())
    }

    /// Affine-quantize all layer projections (+ optional per-token projection) with Candle's int8
    /// fast fold (`in_features % 32 == 0`, SAM3 path).
    pub fn quantize_int8_fast(&mut self, quant: gen_core::Quant) -> Result<()> {
        for layer in &mut self.layers {
            layer.quantize_int8_fast(quant)?;
        }
        if let Some(proj) = &mut self.per_token_projection {
            proj.quantize_component(
                quant,
                ComponentFold::Int8Fast {
                    skip_indivisible: true,
                    flatten_leading: true,
                    cast_back: true,
                },
            )?;
        }
        Ok(())
    }

    /// Whether every encoder-layer projection loaded packed (SDXL packed-detect verification).
    pub fn all_projections_packed(&self) -> bool {
        self.layers.iter().all(ClipLayer::all_packed)
    }

    /// Build causal mask `[B, 1, L, L]` (positions `j > i` or `j > mask_after` masked to `f32::MIN`).
    pub fn causal_mask(
        bsz: usize,
        seq_len: usize,
        mask_after: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let mask: Vec<f32> = (0..seq_len)
            .flat_map(|i| {
                (0..seq_len).map(move |j| {
                    if j > i || j > mask_after {
                        f32::MIN
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        Tensor::from_slice(&mask, (seq_len, seq_len), device)?
            .broadcast_as((bsz, 1, seq_len, seq_len))
    }

    /// Build additive causal + key-padding mask `[1, 1, L, L]` (`-1e9` where `j > i` or padded).
    pub fn causal_padding_mask(
        seq_len: usize,
        attention_mask: &[i32],
        device: &Device,
    ) -> Result<Tensor> {
        let mut m = vec![0f32; seq_len * seq_len];
        for (i, row) in m.chunks_mut(seq_len).enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let padded = attention_mask.get(j).copied().unwrap_or(1) == 0;
                if j > i || padded {
                    *slot = -1.0e9;
                }
            }
        }
        Tensor::from_vec(m, (1, 1, seq_len, seq_len), device)
    }

    /// Last-hidden-state forward (`[B, L, D]` after `final_layer_norm`) with causal mask truncated
    /// after `mask_after` (`usize::MAX` for pure causal).
    pub fn forward_with_mask(&self, xs: &Tensor, mask_after: usize) -> Result<Tensor> {
        let (bsz, seq_len) = xs.dims2()?;
        let mut hidden = self.embeddings.forward(xs)?;
        let mask = Self::causal_mask(bsz, seq_len, mask_after, hidden.device())?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, &mask)?;
        }
        __model_proof_output!(self.final_layer_norm.forward(&hidden))
    }

    /// Returns `(final_layer_norm(last), hidden_states[until_layer])` (SDXL / SD3 penultimate path
    /// with `until_layer = -2`).
    pub fn forward_until_encoder_layer(
        &self,
        xs: &Tensor,
        mask_after: usize,
        until_layer: isize,
    ) -> Result<(Tensor, Tensor)> {
        let (bsz, seq_len) = xs.dims2()?;
        let mut hidden = self.embeddings.forward(xs)?;
        let mask = Self::causal_mask(bsz, seq_len, mask_after, hidden.device())?;
        let mut intermediate = hidden.clone();
        let target = if until_layer < 0 {
            self.layers.len() as isize + until_layer
        } else {
            until_layer
        } as usize;
        for (layer_id, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(&hidden, &mask)?;
            if layer_id == target {
                intermediate = hidden.clone();
            }
        }
        Ok((
            __model_proof_output!(self.final_layer_norm.forward(&hidden))?,
            intermediate,
        ))
    }

    /// Pooled `[B, D]` vector taken from `final_layer_norm(last_hidden)` at each row's EOS token
    /// (FLUX / CLIP text embedder path).
    pub fn forward_pooled(&self, input_ids: &Tensor, strategy: EosPoolStrategy) -> Result<Tensor> {
        let output = self.forward_with_mask(input_ids, usize::MAX)?;
        let (bsz, seq_len) = input_ids.dims2()?;
        let mut indices = Vec::with_capacity(bsz);
        match strategy {
            EosPoolStrategy::TensorArgmax => {
                let seq_max = input_ids.argmax(D::Minus1)?.to_dtype(DType::I64)?;
                for (b, &s) in seq_max.to_vec1::<i64>()?.iter().enumerate() {
                    indices.push(output.i((b, s as usize))?.unsqueeze(0)?);
                }
            }
            EosPoolStrategy::FirstArgmax => {
                let flat = input_ids
                    .to_dtype(DType::U32)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                for b in 0..bsz {
                    let row = &flat[b * seq_len..(b + 1) * seq_len];
                    let pos = first_argmax_u32(row);
                    indices.push(output.i((b, pos))?.unsqueeze(0)?);
                }
            }
        }
        Tensor::cat(&indices, 0)
    }

    /// Forward with explicit causal + key-padding `attention_mask` (`1` = real, `0` = pad).
    /// Applies the per-token `text_projection` when loaded (SAM3 1024→256).
    pub fn forward_with_padding_mask(
        &self,
        input_ids: &Tensor,
        attention_mask: &[i32],
    ) -> Result<Tensor> {
        let ids = input_ids.to_dtype(DType::U32)?;
        let (_b, n) = ids.dims2()?;
        let device = self.embeddings.device();
        let mut x = self.embeddings.forward(&ids)?;
        let mask = Self::causal_padding_mask(n, attention_mask, &device)?;
        for layer in &self.layers {
            x = layer.forward(&x, &mask)?;
        }
        let last_hidden_state = __model_proof_output!(self.final_layer_norm.forward(&x))?;
        match &self.per_token_projection {
            Some(proj) => clip_linear_forward(proj, &last_hidden_state),
            None => Ok(last_hidden_state),
        }
    }
}

impl Module for ClipTextTower {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_with_mask(xs, usize::MAX)
    }
}

/// Load a bias-free `text_projection` (`[projection_dim, projection_dim]`) with packed detection.
pub fn text_projection(
    vs: &VarBuilder,
    projection_dim: usize,
    group_size: usize,
) -> Result<QLinear> {
    QLinear::linear_detect_gs(
        projection_dim,
        projection_dim,
        vs,
        "text_projection",
        false,
        group_size,
    )
}

/// First maximal index in `ids` (`torch.argmax` / `np.argmax` semantics). Empty → `0`.
pub fn first_argmax_u32(ids: &[u32]) -> usize {
    let max = ids.iter().copied().max().unwrap_or(0);
    ids.iter().position(|&v| v == max).unwrap_or(0)
}

/// Backwards-compatible FLUX CLIP-L wrapper preserving [`crate::text_encoder::ClipTextEncoder`]'s
/// pooled `[B, 768]` forward contract.
pub struct ClipTextEncoder {
    tower: ClipTextTower,
}

impl ClipTextEncoder {
    /// Load packed-or-dense CLIP-L from `vb` rooted at `text_model.`.
    pub fn new(cfg: &ClipTextConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            tower: ClipTextTower::from_var_builder(
                cfg,
                vb,
                ClipStorage::PackedAll {
                    group_size: MLX_GROUP_SIZE,
                },
            )?,
        })
    }

    /// Load dense BFL CLIP-L from `vb` rooted at `text_model.`.
    pub fn new_bfl(cfg: &ClipTextConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            tower: ClipTextTower::from_var_builder(cfg, vb, ClipStorage::Dense)?,
        })
    }

    /// Pooled `[B, embed_dim]` vector at each row's argmax (EOS) token.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.tower
            .forward_pooled(input_ids, EosPoolStrategy::TensorArgmax)
    }

    /// Pooled `[B, embed_dim]` vector using first-occurrence argmax (parity-critical when
    /// `pad == eos`).
    pub fn forward_first_argmax(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.tower
            .forward_pooled(input_ids, EosPoolStrategy::FirstArgmax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_text_config_presets_match_architectures() {
        let l = ClipTextConfig::clip_l_77();
        assert_eq!(
            (l.num_hidden_layers, l.embed_dim, l.num_attention_heads),
            (12, 768, 12)
        );
        assert_eq!(l.activation, ClipActivation::QuickGelu);

        let g = ClipTextConfig::openclip_bigg_77();
        assert_eq!(
            (g.num_hidden_layers, g.embed_dim, g.num_attention_heads),
            (32, 1280, 20)
        );
        assert_eq!(g.activation, ClipActivation::Gelu);

        let sam3 = ClipTextConfig::sam3_clip_h_32();
        assert_eq!(
            (
                sam3.num_hidden_layers,
                sam3.embed_dim,
                sam3.num_attention_heads,
                sam3.max_position_embeddings
            ),
            (24, 1024, 16, 32)
        );
        assert_eq!(sam3.activation, ClipActivation::GeluErf);
    }

    #[test]
    fn first_argmax_u32_picks_first_tie() {
        assert_eq!(first_argmax_u32(&[49406, 320, 49407, 49407]), 2);
        assert_eq!(first_argmax_u32(&[5, 9, 9, 3]), 1);
        assert_eq!(first_argmax_u32(&[]), 0);
    }

    #[test]
    fn causal_padding_mask_blocks_future_and_padding() {
        let m = ClipTextTower::causal_padding_mask(3, &[1, 1, 0], &Device::Cpu).unwrap();
        let v = m.reshape(9).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], -1e9);
        assert_eq!(v[3], 0.0);
        assert_eq!(v[4], 0.0);
        assert_eq!(v[2], -1e9);
        assert_eq!(v[8], -1e9);
        assert_eq!(v[6], 0.0);
    }

    #[test]
    fn weights_linear_transposed_inspects_native_dims_without_decoding() {
        struct RefusingDenseNative {
            dims: (usize, usize),
            device: Device,
        }

        impl nn::linear::NativeLinearWeight for RefusingDenseNative {
            fn forward(&self, _x: &Tensor, _bias: Option<&Tensor>) -> Result<Tensor> {
                unreachable!("constructor-only test never runs forward")
            }

            fn dense_weight(&self) -> Result<Tensor> {
                panic!("CLIP native projection must not materialize dense_weight during load");
            }

            fn format_id(&self) -> &'static str {
                "fp8-e4m3-scalar-v1"
            }

            fn resident_bytes(&self) -> u64 {
                (self.dims.0 * self.dims.1) as u64
            }

            fn dims(&self) -> (usize, usize) {
                self.dims
            }

            fn device(&self) -> &Device {
                &self.device
            }
        }

        struct NativeClipWeightSource {
            bias: Tensor,
            resources: crate::weights::ProjectionResources,
        }

        impl candle_layers::CandleWeightSource for NativeClipWeightSource {
            fn contains(&self, key: &str) -> bool {
                key == "proj.bias"
            }

            fn require(&self, key: &str) -> candle_layers::Result<Tensor> {
                panic!("unexpected dense require for `{key}` on native CLIP projection");
            }

            fn native_linear(
                &self,
                base: &str,
                bias: bool,
            ) -> candle_layers::Result<Option<nn::Linear>> {
                assert_eq!(base, "proj");
                assert!(bias);
                Ok(Some(nn::Linear::from_native(
                    std::sync::Arc::new(RefusingDenseNative {
                        dims: (16, 8),
                        device: Device::Cpu,
                    }),
                    Some(self.bias.clone()),
                )))
            }

            fn projection_resources(&self) -> &crate::weights::ProjectionResources {
                &self.resources
            }

            fn host_packed_target(&self) -> Option<&Device> {
                None
            }

            fn int8_context(
                &self,
                _device: &Device,
            ) -> candle_layers::Result<candle_quant_kernels::Int8Context> {
                unreachable!("not used by native CLIP linear test")
            }

            fn convrot_rotation(
                &self,
                _group: usize,
                _device: &Device,
            ) -> candle_layers::Result<Tensor> {
                unreachable!("not used by native CLIP linear test")
            }
        }

        let source = NativeClipWeightSource {
            bias: Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
            resources: crate::weights::ProjectionResources::default(),
        };
        let adapted = weights_linear_transposed(&source, "proj").unwrap();
        assert_eq!(adapted.base_shape(), (16, 8));
        assert_eq!(
            adapted.base_qlinear().and_then(|q| q.native_format_id()),
            Some("fp8-e4m3-scalar-v1")
        );
    }

    #[test]
    fn resident_weight_bytes_counts_dense_var_builder_linears() {
        let cfg = ClipTextConfig {
            vocab_size: 16,
            embed_dim: 8,
            activation: ClipActivation::QuickGelu,
            intermediate_size: 16,
            max_position_embeddings: 4,
            pad_with: None,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            projection_dim: 8,
            layer_norm_eps: CLIP_LN_EPS,
        };
        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
        let tower = ClipTextTower::from_var_builder(&cfg, vb, ClipStorage::Dense).unwrap();

        let elem = DType::F32.size_in_bytes();
        let emb_bytes = (cfg.vocab_size + cfg.max_position_embeddings) * cfg.embed_dim * elem;
        let ln_bytes = 2 * cfg.embed_dim * elem;
        let attn_bytes = 4 * (cfg.embed_dim * cfg.embed_dim + cfg.embed_dim) * elem;
        let mlp_bytes = ((cfg.embed_dim * cfg.intermediate_size + cfg.intermediate_size)
            + (cfg.intermediate_size * cfg.embed_dim + cfg.embed_dim))
            * elem;
        let expected = emb_bytes + 3 * ln_bytes + attn_bytes + mlp_bytes;
        assert_eq!(tower.resident_weight_bytes(), expected);
    }
}
