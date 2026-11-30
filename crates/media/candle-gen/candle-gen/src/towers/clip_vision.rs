//! Shared Candle CLIP / OpenCLIP vision encoder tower (`SW-7004`).
//!
//! Unifies:
//! - HF `CLIPVisionModel` / `CLIPVisionModelWithProjection` (`vision_model.*`, NCHW Conv2d patch
//!   embed, separate `q_proj`/`k_proj`/`v_proj`, `pre_layrnorm`, optional `post_layernorm` +
//!   `visual_projection`), loadable from either [`Weights`] (SDXL, FLUX, CLIP, Kolors) or
//!   [`VarBuilder`] (SVD).
//! - OpenCLIP `VisionTransformer` (`patch_embedding.weight` Conv-as-Linear, `cls_embedding`,
//!   `pos_embedding`, `pre_norm`, `transformer.{i}` with fused `to_qkv`, `n_layers_used = Some(31)`
//!   for SCAIL-2).

use candle_core::{DType, IndexOp, Tensor, D};
use candle_nn::ops::{softmax, softmax_last_dim};
use candle_nn::{
    embedding, layer_norm, linear, linear_no_bias, LayerNorm, Linear, Module, VarBuilder,
};

use crate::weights::Weights;
use crate::{CandleError, Result};

/// Default CLIP LayerNorm epsilon.
pub const CLIP_VISION_LN_EPS: f64 = 1e-5;

/// Checkpoint key & projection layout for CLIP / OpenCLIP vision towers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipVisionLayout {
    /// HF `vision_model.*` layout (Conv2d patch embed, separate `q/k/v_proj`, `pre_layrnorm`).
    Hf,
    /// OpenCLIP layout (Conv-as-Linear patch embed, fused `attn.to_qkv`, `pre_norm`, `transformer.*`).
    OpenClip,
}

/// Optional pooled CLS projection head on the vision tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipVisionHead {
    /// No `post_layernorm` / `visual_projection` loaded (SDXL, Kolors, SCAIL-2).
    None,
    /// Load `post_layernorm` + bias-free `visual_projection` (`hidden → projection_dim`).
    ClsProjected { projection_dim: usize },
}

/// Configuration for the shared Candle CLIP / OpenCLIP vision tower.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipVisionConfig {
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub patch: usize,
    pub image_size: usize,
    pub num_channels: usize,
    /// MLP inner width; `None` defaults to `4 * hidden`.
    pub mlp_dim: Option<usize>,
    pub ln_eps: f64,
    /// `true` for OpenAI QuickGELU (`x·sigmoid(1.702x)`), `false` for exact erf-GELU.
    pub quick_gelu: bool,
    /// Optional cap on loaded/executed layers (`Some(31)` for SCAIL-2 `use_31_block=True`).
    pub n_layers_used: Option<usize>,
    pub layout: ClipVisionLayout,
    pub head: ClipVisionHead,
    /// Upcast Q/K/V to f32 for SDPA scores/softmax (SDXL/FLUX/CLIP/Kolors) vs native dtype (SVD).
    pub attn_f32: bool,
}

impl ClipVisionConfig {
    /// OpenCLIP ViT-H/14 (SDXL IP-Adapter-Plus, SVD body): 1280-wide, 32 layers, 16 heads, patch 14,
    /// 224px → 257 tokens, exact GELU.
    pub fn vit_h_14() -> Self {
        Self {
            hidden: 1280,
            num_layers: 32,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            mlp_dim: Some(5120),
            ln_eps: CLIP_VISION_LN_EPS,
            quick_gelu: false,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::None,
            attn_f32: true,
        }
    }

    /// OpenAI CLIP ViT-L/14 (FLUX IP-Adapter, CLIP image embedder): 1024-wide, 24 layers, 16 heads,
    /// patch 14, 224px → 257 tokens, QuickGELU.
    pub fn vit_l_14() -> Self {
        Self {
            hidden: 1024,
            num_layers: 24,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            mlp_dim: Some(4096),
            ln_eps: CLIP_VISION_LN_EPS,
            quick_gelu: true,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::None,
            attn_f32: true,
        }
    }

    /// OpenAI CLIP ViT-L/14-336 (Kolors IP-Adapter-Plus): 336px → 577 tokens, QuickGELU.
    pub fn vit_l_14_336() -> Self {
        Self {
            image_size: 336,
            ..Self::vit_l_14()
        }
    }

    /// OpenCLIP XLM-RoBERTa ViT-H/14 `use_31_block=True` (SCAIL-2): 31 of 32 layers, fused QKV.
    pub fn openclip_vit_h_14_31() -> Self {
        Self {
            hidden: 1280,
            num_layers: 32,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            mlp_dim: Some(5120),
            ln_eps: CLIP_VISION_LN_EPS,
            quick_gelu: false,
            n_layers_used: Some(31),
            layout: ClipVisionLayout::OpenClip,
            head: ClipVisionHead::None,
            attn_f32: false,
        }
    }

    /// Token count = 1 class token + `(image_size / patch)²`.
    pub fn num_positions(&self) -> usize {
        let grid = self.image_size / self.patch;
        grid * grid + 1
    }

    /// Effective MLP hidden dimension (`mlp_dim.unwrap_or(4 * hidden)`).
    pub fn effective_mlp_dim(&self) -> usize {
        self.mlp_dim.unwrap_or(self.hidden * 4)
    }

    /// Number of encoder layers loaded and executed.
    pub fn loaded_layers(&self) -> usize {
        self.n_layers_used
            .unwrap_or(self.num_layers)
            .min(self.num_layers)
    }
}

fn quick_gelu(x: &Tensor) -> Result<Tensor> {
    let s = x
        .affine(1.702, 0.0)?
        .neg()?
        .exp()?
        .affine(1.0, 1.0)?
        .recip()?;
    Ok((x * s)?)
}

fn weights_layer_norm(w: &Weights, prefix: &str, eps: f64) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        w.require(&format!("{prefix}.weight"))?,
        w.require(&format!("{prefix}.bias"))?,
        eps,
    ))
}

enum VisionQkv {
    Separate { q: Linear, k: Linear, v: Linear },
    Fused { to_qkv: Linear },
}

struct VisionLayer {
    ln1: LayerNorm,
    ln2: LayerNorm,
    qkv: VisionQkv,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
    quick_gelu: bool,
    attn_f32: bool,
}

impl VisionLayer {
    fn from_weights(w: &Weights, prefix: &str, cfg: &ClipVisionConfig) -> Result<Self> {
        let head_dim = cfg.hidden / cfg.num_heads;
        Ok(Self {
            ln1: weights_layer_norm(w, &format!("{prefix}.layer_norm1"), cfg.ln_eps)?,
            ln2: weights_layer_norm(w, &format!("{prefix}.layer_norm2"), cfg.ln_eps)?,
            qkv: VisionQkv::Separate {
                q: w.linear(&format!("{prefix}.self_attn.q_proj"), true)?,
                k: w.linear(&format!("{prefix}.self_attn.k_proj"), true)?,
                v: w.linear(&format!("{prefix}.self_attn.v_proj"), true)?,
            },
            out: w.linear(&format!("{prefix}.self_attn.out_proj"), true)?,
            fc1: w.linear(&format!("{prefix}.mlp.fc1"), true)?,
            fc2: w.linear(&format!("{prefix}.mlp.fc2"), true)?,
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
            quick_gelu: cfg.quick_gelu,
            attn_f32: cfg.attn_f32,
        })
    }

    fn from_vb(vb: VarBuilder, cfg: &ClipVisionConfig) -> Result<Self> {
        let h = cfg.hidden;
        let mlp = cfg.effective_mlp_dim();
        let head_dim = h / cfg.num_heads;
        match cfg.layout {
            ClipVisionLayout::Hf => {
                let attn = vb.pp("self_attn");
                let mlp_vb = vb.pp("mlp");
                Ok(Self {
                    ln1: layer_norm(h, cfg.ln_eps, vb.pp("layer_norm1"))?,
                    ln2: layer_norm(h, cfg.ln_eps, vb.pp("layer_norm2"))?,
                    qkv: VisionQkv::Separate {
                        q: linear(h, h, attn.pp("q_proj"))?,
                        k: linear(h, h, attn.pp("k_proj"))?,
                        v: linear(h, h, attn.pp("v_proj"))?,
                    },
                    out: linear(h, h, attn.pp("out_proj"))?,
                    fc1: linear(h, mlp, mlp_vb.pp("fc1"))?,
                    fc2: linear(mlp, h, mlp_vb.pp("fc2"))?,
                    num_heads: cfg.num_heads,
                    head_dim,
                    scale: (head_dim as f64).powf(-0.5),
                    quick_gelu: cfg.quick_gelu,
                    attn_f32: cfg.attn_f32,
                })
            }
            ClipVisionLayout::OpenClip => {
                let attn = vb.pp("attn");
                let mlp_vb = vb.pp("mlp");
                Ok(Self {
                    ln1: layer_norm(h, cfg.ln_eps, vb.pp("norm1"))?,
                    ln2: layer_norm(h, cfg.ln_eps, vb.pp("norm2"))?,
                    qkv: VisionQkv::Fused {
                        to_qkv: linear(h, 3 * h, attn.pp("to_qkv"))?,
                    },
                    out: linear(h, h, attn.pp("proj"))?,
                    fc1: linear(h, mlp, mlp_vb.pp("0"))?,
                    fc2: linear(mlp, h, mlp_vb.pp("2"))?,
                    num_heads: cfg.num_heads,
                    head_dim,
                    scale: (head_dim as f64).powf(-0.5),
                    quick_gelu: cfg.quick_gelu,
                    attn_f32: cfg.attn_f32,
                })
            }
        }
    }

    fn attention(&self, x: &Tensor) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let in_dtype = x.dtype();
        let (q, k, v) = match &self.qkv {
            VisionQkv::Separate { q, k, v } => {
                let to_heads = |t: &Tensor| -> Result<Tensor> {
                    Ok(t.reshape((b, n, self.num_heads, self.head_dim))?
                        .transpose(1, 2)?
                        .contiguous()?)
                };
                (
                    to_heads(&__model_proof_output!(q.forward(x))?)?,
                    to_heads(&__model_proof_output!(k.forward(x))?)?,
                    to_heads(&__model_proof_output!(v.forward(x))?)?,
                )
            }
            VisionQkv::Fused { to_qkv } => {
                let qkv = __model_proof_output!(to_qkv.forward(x))?.reshape((
                    b,
                    n,
                    3,
                    self.num_heads,
                    self.head_dim,
                ))?;
                let parts = qkv.chunk(3, 2)?;
                let head = |t: &Tensor| -> Result<Tensor> {
                    Ok(t.reshape((b, n, self.num_heads, self.head_dim))?
                        .transpose(1, 2)?
                        .contiguous()?)
                };
                (head(&parts[0])?, head(&parts[1])?, head(&parts[2])?)
            }
        };
        let o = if self.attn_f32 {
            let q = q.to_dtype(DType::F32)?;
            let k = k.to_dtype(DType::F32)?;
            let v = v.to_dtype(DType::F32)?;
            candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
                &q,
                &k,
                &v,
                self.scale,
                None,
                |s| softmax(s, D::Minus1),
                crate::ATTN_SCORES_BUDGET,
            )?
            .to_dtype(in_dtype)?
        } else {
            candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
                &q,
                &k,
                &v,
                self.scale,
                None,
                softmax_last_dim,
                crate::ATTN_SCORES_BUDGET,
            )?
        };
        let o = o
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n, self.num_heads * self.head_dim))?;
        __model_proof_output!(self.out.forward(&o)).map_err(Into::into)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.attention(&__model_proof_output!(self.ln1.forward(x))?)?;
        let x = (x + y)?;
        let y = __model_proof_output!(self
            .fc1
            .forward(&__model_proof_output!(self.ln2.forward(&x))?))?;
        let y = if self.quick_gelu {
            quick_gelu(&y)?
        } else {
            y.gelu_erf()?
        };
        let y = __model_proof_output!(self.fc2.forward(&y))?;
        Ok((x + y)?)
    }
}

enum PatchEmbed {
    /// HF Conv2d kernel `[hidden, channels, patch, patch]` (NCHW on-disk layout).
    HfConv2d { weight: Tensor, patch: usize },
    /// OpenCLIP Conv-as-Linear `[hidden, channels * patch * patch]`.
    OpenClipLinear { linear: Linear, patch: usize },
}

struct VisionHead {
    post_ln: LayerNorm,
    visual_projection: Linear,
}

/// Shared Candle CLIP / OpenCLIP vision tower.
pub struct ClipVisionTower {
    patch_embed: PatchEmbed,
    class_embedding: Tensor,
    position_embedding: Tensor,
    pre_ln: LayerNorm,
    layers: Vec<VisionLayer>,
    head: Option<VisionHead>,
    cfg: ClipVisionConfig,
}

impl ClipVisionTower {
    /// Load an HF CLIP vision tower (`vision_model.*` + optional `post_layernorm` /
    /// `visual_projection`) from a [`Weights`] map.
    pub fn from_weights(w: &Weights, cfg: &ClipVisionConfig) -> Result<Self> {
        let p = "vision_model";
        let n_layers = cfg.loaded_layers();
        let patch_embedding = w.require(&format!("{p}.embeddings.patch_embedding.weight"))?;
        let class_embedding = w.require(&format!("{p}.embeddings.class_embedding"))?;
        let position_embedding = w.require(&format!("{p}.embeddings.position_embedding.weight"))?;
        let pre_ln = weights_layer_norm(w, &format!("{p}.pre_layrnorm"), cfg.ln_eps)?;
        let layers = (0..n_layers)
            .map(|i| VisionLayer::from_weights(w, &format!("{p}.encoder.layers.{i}"), cfg))
            .collect::<Result<Vec<_>>>()?;
        let head = match cfg.head {
            ClipVisionHead::None => None,
            ClipVisionHead::ClsProjected { .. } => Some(VisionHead {
                post_ln: weights_layer_norm(w, &format!("{p}.post_layernorm"), cfg.ln_eps)?,
                visual_projection: w.linear("visual_projection", false)?,
            }),
        };
        Ok(Self {
            patch_embed: PatchEmbed::HfConv2d {
                weight: patch_embedding,
                patch: cfg.patch,
            },
            class_embedding,
            position_embedding,
            pre_ln,
            layers,
            head,
            cfg: cfg.clone(),
        })
    }

    /// Load an HF or OpenCLIP vision tower from a [`VarBuilder`] (SVD uses HF + `ClsProjected`;
    /// SCAIL-2 uses OpenCLIP + `n_layers_used = Some(31)`).
    pub fn from_var_builder(vb: VarBuilder, cfg: &ClipVisionConfig) -> Result<Self> {
        let n_layers = cfg.loaded_layers();
        match cfg.layout {
            ClipVisionLayout::Hf => {
                let vm = vb.pp("vision_model");
                let emb = vm.pp("embeddings");
                let patch_weight = emb.pp("patch_embedding").get(
                    (cfg.hidden, cfg.num_channels, cfg.patch, cfg.patch),
                    "weight",
                )?;
                let num_pos = cfg.num_positions();
                let class_embedding = emb.get(cfg.hidden, "class_embedding")?;
                let position_embedding =
                    embedding(num_pos, cfg.hidden, emb.pp("position_embedding"))?
                        .embeddings()
                        .clone();
                let pre_ln = layer_norm(cfg.hidden, cfg.ln_eps, vm.pp("pre_layrnorm"))?;
                let enc = vm.pp("encoder").pp("layers");
                let layers = (0..n_layers)
                    .map(|i| VisionLayer::from_vb(enc.pp(i), cfg))
                    .collect::<Result<Vec<_>>>()?;
                let head = match cfg.head {
                    ClipVisionHead::None => None,
                    ClipVisionHead::ClsProjected { projection_dim } => Some(VisionHead {
                        post_ln: layer_norm(cfg.hidden, cfg.ln_eps, vm.pp("post_layernorm"))?,
                        visual_projection: linear_no_bias(
                            cfg.hidden,
                            projection_dim,
                            vb.pp("visual_projection"),
                        )?,
                    }),
                };
                Ok(Self {
                    patch_embed: PatchEmbed::HfConv2d {
                        weight: patch_weight,
                        patch: cfg.patch,
                    },
                    class_embedding,
                    position_embedding,
                    pre_ln,
                    layers,
                    head,
                    cfg: cfg.clone(),
                })
            }
            ClipVisionLayout::OpenClip => {
                let k = cfg.num_channels * cfg.patch * cfg.patch;
                let w = vb
                    .get(
                        (cfg.hidden, cfg.num_channels, cfg.patch, cfg.patch),
                        "patch_embedding.weight",
                    )?
                    .reshape((cfg.hidden, k))?;
                let patch_linear = Linear::new(w, None);
                let num_pos = cfg.num_positions();
                let class_embedding = vb.get((1, 1, cfg.hidden), "cls_embedding")?;
                let position_embedding = vb.get((1, num_pos, cfg.hidden), "pos_embedding")?;
                let pre_ln = layer_norm(cfg.hidden, cfg.ln_eps, vb.pp("pre_norm"))?;
                let enc = vb.pp("transformer");
                let layers = (0..n_layers)
                    .map(|i| VisionLayer::from_vb(enc.pp(i), cfg))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Self {
                    patch_embed: PatchEmbed::OpenClipLinear {
                        linear: patch_linear,
                        patch: cfg.patch,
                    },
                    class_embedding,
                    position_embedding,
                    pre_ln,
                    layers,
                    head: None,
                    cfg: cfg.clone(),
                })
            }
        }
    }

    /// Compute dtype of the tower's patch-embedding weights.
    pub fn dtype(&self) -> DType {
        match &self.patch_embed {
            PatchEmbed::HfConv2d { weight, .. } => weight.dtype(),
            PatchEmbed::OpenClipLinear { linear, .. } => linear.weight().dtype(),
        }
    }

    fn embed(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let hidden = self.cfg.hidden;
        let x = match &self.patch_embed {
            PatchEmbed::HfConv2d { weight, patch } => {
                let b = pixel_values.dim(0)?;
                let patches = pixel_values.conv2d(weight, 0, *patch, 1, 1)?;
                let (_, _, gh, gw) = patches.dims4()?;
                let n_patch = gh * gw;
                let patches = patches
                    .reshape((b, hidden, n_patch))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let cls = self
                    .class_embedding
                    .reshape((1, 1, hidden))?
                    .broadcast_as((b, 1, hidden))?;
                let x = Tensor::cat(&[&cls, &patches], 1)?;
                let num_pos = self.position_embedding.dim(0)?;
                let pos = self.position_embedding.reshape((1, num_pos, hidden))?;
                x.broadcast_add(&pos)?
            }
            PatchEmbed::OpenClipLinear { linear, patch } => {
                let p = *patch;
                let (b, c, h, wd) = pixel_values.dims4()?;
                let (nh, nw) = (h / p, wd / p);
                let tokens = pixel_values
                    .reshape((b, c, nh, p, nw, p))?
                    .permute((0, 2, 4, 1, 3, 5))?
                    .contiguous()?
                    .reshape((b, nh * nw, c * p * p))?;
                let patches = __model_proof_output!(linear.forward(&tokens))?;
                let cls = self
                    .class_embedding
                    .reshape((1, 1, hidden))?
                    .broadcast_as((b, 1, hidden))?;
                let x = Tensor::cat(&[&cls, &patches], 1)?;
                x.broadcast_add(&self.position_embedding)?
            }
        };
        __model_proof_output!(self.pre_ln.forward(&x)).map_err(Into::into)
    }

    /// Penultimate hidden state `[B, num_positions, hidden]`. Runs `min(loaded_layers, num_layers - 1)`
    /// layers (so both a 32-layer HF tower and a 31-layer SCAIL-2 OpenCLIP tower stop at layer 31).
    pub fn penultimate(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let mut x = self.embed(pixel_values)?;
        let target = self.cfg.num_layers.saturating_sub(1);
        let keep = self.layers.len().min(target);
        for layer in &self.layers[..keep] {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }

    /// Last hidden state `[B, num_positions, hidden]` across all loaded layers.
    pub fn last_hidden(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let mut x = self.embed(pixel_values)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }

    /// Run the full tower → CLS token (position 0) → `post_layernorm` → `visual_projection` → f32
    /// `[B, projection_dim]`. Requires [`ClipVisionHead::ClsProjected`].
    pub fn image_embeds(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let head = self.head.as_ref().ok_or_else(|| {
            CandleError::Msg(
                "clip vision: image_embeds requires ClipVisionHead::ClsProjected".into(),
            )
        })?;
        let pixel_values = pixel_values.to_dtype(self.dtype())?;
        let last = self.last_hidden(&pixel_values)?;
        let cls = last.i((.., 0))?;
        let pooled = __model_proof_output!(head.post_ln.forward(&cls))?;
        let embeds = __model_proof_output!(head.visual_projection.forward(&pooled))?;
        Ok(embeds.to_dtype(DType::F32)?)
    }
}

/// Reject an HF CLIP vision checkpoint whose `vision_model.encoder.layers.{n}` count disagrees with
/// `cfg.num_layers`.
pub fn check_layer_count(w: &Weights, cfg: &ClipVisionConfig) -> Result<()> {
    let found = w
        .keys()
        .filter_map(|k| {
            k.strip_prefix("vision_model.encoder.layers.")
                .and_then(|r| r.split('.').next())
                .and_then(|n| n.parse::<usize>().ok())
        })
        .max()
        .map(|m| m + 1);
    match found {
        Some(n) if n == cfg.num_layers => Ok(()),
        Some(n) => Err(CandleError::Msg(format!(
            "clip vision encoder: checkpoint has {n} layers but the config expects {} (wrong \
             ViT-H/ViT-L variant?)",
            cfg.num_layers
        ))),
        None => Err(CandleError::Msg(
            "clip vision encoder: no `vision_model.encoder.layers.{n}` keys found".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_vision_config_presets_match_grid() {
        assert_eq!(ClipVisionConfig::vit_h_14().num_positions(), 257);
        assert_eq!(ClipVisionConfig::vit_l_14().num_positions(), 257);
        assert_eq!(ClipVisionConfig::vit_l_14_336().num_positions(), 577);
        let scail = ClipVisionConfig::openclip_vit_h_14_31();
        assert_eq!(scail.num_positions(), 257);
        assert_eq!(scail.loaded_layers(), 31);
        assert_eq!(scail.layout, ClipVisionLayout::OpenClip);
    }
}
