//! Shared MLX CLIP / OpenCLIP vision encoder tower (`SW-7004`).
//!
//! Unifies:
//! - HuggingFace `CLIPVisionModel` / `CLIPVisionModelWithProjection` (`vision_model.*`, NHWC
//!   Conv2d patch embed, separate `q_proj`/`k_proj`/`v_proj`, `pre_layrnorm`, optional
//!   `post_layernorm` + `visual_projection`): SDXL, SVD, FLUX, CLIP, Kolors.
//! - OpenCLIP `VisionTransformer` (`patch_embedding.weight` Conv-as-Linear over NCHW pixels,
//!   fused `to_qkv`, `pre_norm`, `n_layers_used = Some(31)` penultimate-block path): SCAIL-2.
//! - Optional iOS quantum hooks ([`ClipVisionQuantumHooks`]) for SDXL's iOS pricing/guards.

use mlx_rs::fast::layer_norm;
use mlx_rs::ops::{add, broadcast_to, concatenate_axis, split};
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::attention::{AttentionOp, AttnMask, AttnPolicy};
use crate::exec_policy::MlxExecPolicy;
use crate::nn::{conv2d, gelu_exact, gelu_quick};
use crate::quant::DEFAULT_GROUP_SIZE;
use crate::weights::{join, to_f32, Weights};
use crate::{Error, Result};
use gen_core::exec_policy::ExecPolicy as _;

/// Checkpoint key & tensor layout for CLIP / OpenCLIP vision towers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipVisionLayout {
    /// HF `vision_model.*` layout: Conv2d patch embed over NHWC pixels, separate `q/k/v_proj`,
    /// `pre_layrnorm`, `encoder.layers.{i}.{layer_norm1,layer_norm2,self_attn,mlp.{fc1,fc2}}`.
    Hf,
    /// OpenCLIP layout (SCAIL-2 `onlyvisual`): Conv2d-as-Linear patch embed over NCHW pixels,
    /// fused `attn.to_qkv`, `pre_norm`, `transformer.{i}.{norm1,norm2,attn.{to_qkv,proj},mlp.{0,2}}`.
    OpenClip,
}

/// Optional pooled CLS projection head on the vision tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipVisionHead {
    /// No `post_layernorm` / `visual_projection` head loaded (SDXL, Kolors, SCAIL-2).
    None,
    /// Load `post_layernorm` + bias-free `visual_projection` for [`ClipVisionTower::image_embeds`]
    /// (SVD, FLUX IP-Adapter, CLIP image embedder).
    ClsProjected,
}

/// Configuration for the shared MLX CLIP / OpenCLIP vision tower.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipVisionConfig {
    pub hidden: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub patch: i32,
    pub image_size: i32,
    pub num_channels: i32,
    pub ln_eps: f32,
    /// MLP activation: `true` for OpenAI QuickGELU (`x·sigmoid(1.702x)`), `false` for exact GELU.
    pub quick_gelu: bool,
    /// Optional cap on how many encoder layers to load & execute (e.g. `Some(31)` for SCAIL-2's
    /// 31/32 penultimate-block path). `None` loads all `num_layers`.
    pub n_layers_used: Option<usize>,
    pub layout: ClipVisionLayout,
    pub head: ClipVisionHead,
}

impl ClipVisionConfig {
    /// OpenCLIP ViT-H/14 (`h94/IP-Adapter`, SVD body): 1280-wide, 32 layers, 16 heads, patch 14,
    /// 224px → 257 tokens, exact GELU.
    pub fn vit_h_14() -> Self {
        Self {
            hidden: 1280,
            num_layers: 32,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            ln_eps: 1e-5,
            quick_gelu: false,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::None,
        }
    }

    /// OpenAI CLIP ViT-L/14 (`openai/clip-vit-large-patch14`): 1024-wide, 24 layers, 16 heads,
    /// patch 14, 224px → 257 tokens, QuickGELU.
    pub fn vit_l_14() -> Self {
        Self {
            hidden: 1024,
            num_layers: 24,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            ln_eps: 1e-5,
            quick_gelu: true,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::None,
        }
    }

    /// OpenAI CLIP ViT-L/14-336 (Kolors IP-Adapter-Plus): 336px → 577 tokens, QuickGELU.
    pub fn vit_l_14_336() -> Self {
        Self {
            image_size: 336,
            ..Self::vit_l_14()
        }
    }

    /// OpenCLIP XLM-RoBERTa ViT-H/14 `use_31_block=True` (SCAIL-2): 31 of 32 blocks loaded,
    /// OpenCLIP fused-QKV layout, exact GELU.
    pub fn openclip_vit_h_14_31() -> Self {
        Self {
            hidden: 1280,
            num_layers: 32,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            ln_eps: 1e-5,
            quick_gelu: false,
            n_layers_used: Some(31),
            layout: ClipVisionLayout::OpenClip,
            head: ClipVisionHead::None,
        }
    }

    /// Enable the `post_layernorm` + `visual_projection` CLS head.
    pub fn with_cls_projection(mut self) -> Self {
        self.head = ClipVisionHead::ClsProjected;
        self
    }

    /// Token count = 1 class token + `(image_size / patch)²` patches.
    pub fn num_positions(&self) -> i32 {
        let grid = self.image_size / self.patch;
        grid * grid + 1
    }

    /// Number of encoder layers materialized and executed by this config.
    pub fn loaded_layers(&self) -> usize {
        self.n_layers_used
            .unwrap_or(self.num_layers as usize)
            .min(self.num_layers as usize)
    }
}

/// Optional iOS quantum hooks invoked during [`ClipVisionTower`] forward passes.
pub trait ClipVisionQuantumHooks {
    fn open_scope(&self) -> Result<Option<crate::ios_quantum::Scope>> {
        Ok(None)
    }
    fn embed_quantum(
        &self,
        _tower: &ClipVisionTower,
        _pixel_values: &Array,
    ) -> Option<(&'static str, u64)> {
        None
    }
    fn layer_quantum(
        &self,
        _layer_idx: usize,
        _layer: &ClipVisionLayer,
        _x: &Array,
    ) -> Option<(&'static str, u64)> {
        None
    }
    fn split_layer_attn_mlp(&self) -> bool {
        false
    }
}

/// Default no-op vision quantum observer.
pub struct NoopClipVisionQuantum;
impl ClipVisionQuantumHooks for NoopClipVisionQuantum {}

enum PatchEmbed {
    /// HF Conv2d patch kernel in MLX NHWC layout `[hidden, patch, patch, channels]`.
    HfConv2d { weight: Array, patch: i32 },
    /// OpenCLIP Conv2d-as-Linear `[hidden, channels * patch * patch]` over NCHW pixels.
    OpenClipLinear { linear: AdaptableLinear, patch: i32 },
}

enum VisionQkv {
    Separate(Box<(AdaptableLinear, AdaptableLinear, AdaptableLinear)>),
    Fused { to_qkv: AdaptableLinear },
}

/// One CLIP / OpenCLIP vision transformer layer.
pub struct ClipVisionLayer {
    ln1_w: Array,
    ln1_b: Array,
    ln2_w: Array,
    ln2_b: Array,
    qkv: VisionQkv,
    out: AdaptableLinear,
    fc1: AdaptableLinear,
    fc2: AdaptableLinear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
    quick_gelu: bool,
    f32_residual: bool,
}

impl ClipVisionLayer {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &ClipVisionConfig,
        lin: &impl Fn(&Weights, &str, bool) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let head_dim = cfg.hidden / cfg.num_heads;
        match cfg.layout {
            ClipVisionLayout::Hf => {
                let g = |name: &str| w.require(&join(prefix, name)).cloned();
                Ok(Self {
                    ln1_w: g("layer_norm1.weight")?,
                    ln1_b: g("layer_norm1.bias")?,
                    ln2_w: g("layer_norm2.weight")?,
                    ln2_b: g("layer_norm2.bias")?,
                    qkv: VisionQkv::Separate(Box::new((
                        lin(w, &join(prefix, "self_attn.q_proj"), true)?,
                        lin(w, &join(prefix, "self_attn.k_proj"), true)?,
                        lin(w, &join(prefix, "self_attn.v_proj"), true)?,
                    ))),
                    out: lin(w, &join(prefix, "self_attn.out_proj"), true)?,
                    fc1: lin(w, &join(prefix, "mlp.fc1"), true)?,
                    fc2: lin(w, &join(prefix, "mlp.fc2"), true)?,
                    num_heads: cfg.num_heads,
                    head_dim,
                    scale: (head_dim as f32).powf(-0.5),
                    eps: cfg.ln_eps,
                    quick_gelu: cfg.quick_gelu,
                    f32_residual: false,
                })
            }
            ClipVisionLayout::OpenClip => {
                let g = |name: &str| to_f32(w.require(&join(prefix, name))?);
                Ok(Self {
                    ln1_w: g("norm1.weight")?,
                    ln1_b: g("norm1.bias")?,
                    ln2_w: g("norm2.weight")?,
                    ln2_b: g("norm2.bias")?,
                    qkv: VisionQkv::Fused {
                        to_qkv: lin(w, &join(prefix, "attn.to_qkv"), true)?,
                    },
                    out: lin(w, &join(prefix, "attn.proj"), true)?,
                    fc1: lin(w, &join(prefix, "mlp.0"), true)?,
                    fc2: lin(w, &join(prefix, "mlp.2"), true)?,
                    num_heads: cfg.num_heads,
                    head_dim,
                    scale: (head_dim as f32).powf(-0.5),
                    eps: cfg.ln_eps,
                    quick_gelu: cfg.quick_gelu,
                    f32_residual: true,
                })
            }
        }
    }

    pub fn ln1_w(&self) -> &Array {
        &self.ln1_w
    }
    pub fn fc1(&self) -> &AdaptableLinear {
        &self.fc1
    }
    pub fn num_heads(&self) -> i32 {
        self.num_heads
    }
    pub fn head_dim(&self) -> i32 {
        self.head_dim
    }

    /// Run this vision layer over `x` `[B, N, D]`.
    pub fn forward(
        &self,
        x: &Array,
        compute_dtype: Option<Dtype>,
        split_attn_mlp: bool,
    ) -> Result<Array> {
        let h = layer_norm(x, Some(&self.ln1_w), Some(&self.ln1_b), self.eps)?;
        let y = self.attention(&h, compute_dtype)?;
        let y = if self.f32_residual { to_f32(&y)? } else { y };
        let x = add(x, &y)?;
        if split_attn_mlp {
            MlxExecPolicy::new().materialize(&x)?;
        }

        let h = layer_norm(&x, Some(&self.ln2_w), Some(&self.ln2_b), self.eps)?;
        let h_in = match compute_dtype {
            Some(dt) => h.as_dtype(dt)?,
            None => h,
        };
        let y = self.fc1.forward(&h_in)?;
        let y = if self.quick_gelu {
            gelu_quick(&y)?
        } else {
            gelu_exact(&y)?
        };
        let y = self.fc2.forward(&y)?;
        let y = if self.f32_residual { to_f32(&y)? } else { y };
        Ok(add(&x, &y)?)
    }

    fn attention(&self, x: &Array, compute_dtype: Option<Dtype>) -> Result<Array> {
        let sh = x.shape();
        let (b, n) = (sh[0], sh[1]);
        let x_in = match compute_dtype {
            Some(dt) => x.as_dtype(dt)?,
            None => x.clone(),
        };
        let (q, k, v) = match &self.qkv {
            VisionQkv::Separate(qkv) => {
                let (q, k, v) = qkv.as_ref();
                let to_heads = |a: Array| -> Result<Array> {
                    Ok(a.reshape(&[b, n, self.num_heads, self.head_dim])?
                        .transpose_axes(&[0, 2, 1, 3])?)
                };
                (
                    to_heads(q.forward(&x_in)?)?,
                    to_heads(k.forward(&x_in)?)?,
                    to_heads(v.forward(&x_in)?)?,
                )
            }
            VisionQkv::Fused { to_qkv } => {
                let qkv =
                    to_qkv
                        .forward(&x_in)?
                        .reshape(&[b, n, 3, self.num_heads, self.head_dim])?;
                let parts = split(&qkv, 3, 2)?;
                let head = |t: &Array| -> Result<Array> {
                    Ok(t.reshape(&[b, n, self.num_heads, self.head_dim])?
                        .transpose_axes(&[0, 2, 1, 3])?)
                };
                (head(&parts[0])?, head(&parts[1])?, head(&parts[2])?)
            }
        };
        let o =
            AttentionOp::attend_bhsd(&q, &k, &v, self.scale, AttnMask::None, AttnPolicy::dense())?;
        let o =
            o.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, n, self.num_heads * self.head_dim])?;
        self.out.forward(&o)
    }
}

struct VisionHead {
    post_ln_w: Array,
    post_ln_b: Array,
    visual_projection: AdaptableLinear,
    dtype: Dtype,
}

/// Shared MLX CLIP / OpenCLIP vision tower.
pub struct ClipVisionTower {
    patch_embed: PatchEmbed,
    class_embedding: Array,
    position_embedding: Array,
    pre_ln_w: Array,
    pre_ln_b: Array,
    layers: Vec<ClipVisionLayer>,
    head: Option<VisionHead>,
    cfg: ClipVisionConfig,
    /// Optional explicit matmul compute dtype (used by OpenCLIP / SCAIL-2: f32 default or bf16).
    compute_dtype: Option<Dtype>,
}

impl ClipVisionTower {
    /// Load a vision tower using its layout's default prefix (`"vision_model"` for HF, `""` for
    /// OpenCLIP) and the shared packed-detect linear loader.
    pub fn from_weights(w: &Weights, cfg: &ClipVisionConfig) -> Result<Self> {
        let default_prefix = match cfg.layout {
            ClipVisionLayout::Hf => "vision_model",
            ClipVisionLayout::OpenClip => "",
        };
        Self::from_weights_with_prefix_and_loader(w, default_prefix, cfg, |weights, base, bias| {
            crate::quant::lin(weights, base, bias, DEFAULT_GROUP_SIZE)
        })
    }

    /// Load a vision tower with an explicit key prefix and caller-provided linear loader.
    pub fn from_weights_with_prefix_and_loader(
        w: &Weights,
        prefix: &str,
        cfg: &ClipVisionConfig,
        lin: impl Fn(&Weights, &str, bool) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let n_layers = cfg.loaded_layers();
        let (
            patch_embed,
            class_embedding,
            position_embedding,
            pre_ln_w,
            pre_ln_b,
            layers,
            compute_dtype,
        ) = match cfg.layout {
            ClipVisionLayout::Hf => {
                let patch_nchw = w.require(&join(prefix, "embeddings.patch_embedding.weight"))?;
                let patch_nhwc = patch_nchw.transpose_axes(&[0, 2, 3, 1])?;
                let class_embedding = w
                    .require(&join(prefix, "embeddings.class_embedding"))?
                    .clone();
                let position_embedding = w
                    .require(&join(prefix, "embeddings.position_embedding.weight"))?
                    .clone();
                let pre_ln_w = w.require(&join(prefix, "pre_layrnorm.weight"))?.clone();
                let pre_ln_b = w.require(&join(prefix, "pre_layrnorm.bias"))?.clone();
                let layers = (0..n_layers)
                    .map(|i| {
                        ClipVisionLayer::from_weights(
                            w,
                            &join(prefix, &format!("encoder.layers.{i}")),
                            cfg,
                            &lin,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                (
                    PatchEmbed::HfConv2d {
                        weight: patch_nhwc,
                        patch: cfg.patch,
                    },
                    class_embedding,
                    position_embedding,
                    pre_ln_w,
                    pre_ln_b,
                    layers,
                    None,
                )
            }
            ClipVisionLayout::OpenClip => {
                let pe = w.require(&join(prefix, "patch_embedding.weight"))?;
                let s = pe.shape();
                let pe = pe.reshape(&[s[0], s[1] * s[2] * s[3]])?;
                let class_embedding = to_f32(w.require(&join(prefix, "cls_embedding"))?)?;
                let position_embedding = to_f32(w.require(&join(prefix, "pos_embedding"))?)?;
                let pre_ln_w = to_f32(w.require(&join(prefix, "pre_norm.weight"))?)?;
                let pre_ln_b = to_f32(w.require(&join(prefix, "pre_norm.bias"))?)?;
                let layers = (0..n_layers)
                    .map(|i| {
                        ClipVisionLayer::from_weights(
                            w,
                            &join(prefix, &format!("transformer.{i}")),
                            cfg,
                            &lin,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                (
                    PatchEmbed::OpenClipLinear {
                        linear: AdaptableLinear::dense(pe, None),
                        patch: cfg.patch,
                    },
                    class_embedding,
                    position_embedding,
                    pre_ln_w,
                    pre_ln_b,
                    layers,
                    Some(Dtype::Float32),
                )
            }
        };

        let head = match cfg.head {
            ClipVisionHead::None => None,
            ClipVisionHead::ClsProjected => {
                let post_ln_w = w.require(&join(prefix, "post_layernorm.weight"))?.clone();
                let post_ln_b = w.require(&join(prefix, "post_layernorm.bias"))?.clone();
                let visual_projection = lin(w, "visual_projection", false)?;
                let dtype = visual_projection
                    .weight_dtype()
                    .unwrap_or_else(|| post_ln_w.dtype());
                Some(VisionHead {
                    post_ln_w,
                    post_ln_b,
                    visual_projection,
                    dtype,
                })
            }
        };

        Ok(Self {
            patch_embed,
            class_embedding,
            position_embedding,
            pre_ln_w,
            pre_ln_b,
            layers,
            head,
            cfg: cfg.clone(),
            compute_dtype,
        })
    }

    /// Override the matmul compute dtype (used by OpenCLIP / SCAIL-2: f32 default, bf16 in prod).
    pub fn set_compute_dtype(&mut self, dt: Dtype) {
        self.compute_dtype = Some(dt);
    }

    pub fn config(&self) -> &ClipVisionConfig {
        &self.cfg
    }

    pub fn layers(&self) -> &[ClipVisionLayer] {
        &self.layers
    }

    /// Borrow the HF patch conv weight `[hidden, patch, patch, channels]` when in HF layout.
    pub fn hf_patch_weight(&self) -> Option<&Array> {
        match &self.patch_embed {
            PatchEmbed::HfConv2d { weight, .. } => Some(weight),
            PatchEmbed::OpenClipLinear { .. } => None,
        }
    }

    /// Compute dtype reported by the head projection (when loaded) or pre-LN weight.
    pub fn dtype(&self) -> Dtype {
        if let Some(head) = &self.head {
            return head.dtype;
        }
        self.pre_ln_w.dtype()
    }

    /// Patch embed + prepend CLS + add learned position embedding + pre-LayerNorm.
    pub fn embed(&self, pixel_values: &Array) -> Result<Array> {
        let b = pixel_values.shape()[0];
        let hidden = self.cfg.hidden;
        let x = match &self.patch_embed {
            PatchEmbed::HfConv2d { weight, patch } => {
                let patches = conv2d(pixel_values, weight, None, *patch, 0)?;
                let grid = patches.shape()[1];
                let n_patch = grid * grid;
                let patches = patches.reshape(&[b, n_patch, hidden])?;
                let cls = broadcast_to(
                    &self.class_embedding.reshape(&[1, 1, hidden])?,
                    &[b, 1, hidden],
                )?;
                let x = concatenate_axis(&[&cls, &patches], 1)?;
                let pos = self.position_embedding.reshape(&[
                    1,
                    self.position_embedding.shape()[0],
                    hidden,
                ])?;
                add(&x, &pos)?
            }
            PatchEmbed::OpenClipLinear { linear, patch } => {
                let p = *patch;
                let h = pixel_values.shape()[2];
                let wd = pixel_values.shape()[3];
                let (nh, nw) = (h / p, wd / p);
                let tokens = pixel_values
                    .reshape(&[b, 3, nh, p, nw, p])?
                    .transpose_axes(&[0, 2, 4, 1, 3, 5])?
                    .reshape(&[b, nh * nw, 3 * p * p])?;
                let tokens = match self.compute_dtype {
                    Some(dt) => tokens.as_dtype(dt)?,
                    None => tokens,
                };
                let patches = to_f32(&linear.forward(&tokens)?)?;
                let cls = broadcast_to(
                    &self.class_embedding.reshape(&[1, 1, hidden])?,
                    &[b, 1, hidden],
                )?;
                let x = concatenate_axis(&[&cls, &patches], 1)?;
                add(&x, &self.position_embedding)?
            }
        };
        Ok(layer_norm(
            &x,
            Some(&self.pre_ln_w),
            Some(&self.pre_ln_b),
            self.cfg.ln_eps,
        )?)
    }

    /// Run all loaded layers and return `[pre_ln_out, L0_out, ..., L_{k-1}_out]`.
    pub fn hidden_states(&self, pixel_values: &Array) -> Result<Vec<Array>> {
        self.hidden_states_with_hooks(pixel_values, &NoopClipVisionQuantum)
    }

    /// [`Self::hidden_states`] with optional iOS quantum observation hooks.
    pub fn hidden_states_with_hooks(
        &self,
        pixel_values: &Array,
        hooks: &dyn ClipVisionQuantumHooks,
    ) -> Result<Vec<Array>> {
        let _quantum_scope = hooks.open_scope()?;
        let mut x = self.embed_with_hooks(pixel_values, hooks)?;
        let split_attn_mlp = hooks.split_layer_attn_mlp();
        let mut states = Vec::with_capacity(self.layers.len() + 1);
        states.push(x.clone());
        for (idx, layer) in self.layers.iter().enumerate() {
            x = self.layer_with_hooks(idx, layer, &x, hooks, split_attn_mlp)?;
            states.push(x.clone());
        }
        Ok(states)
    }

    /// Run through the penultimate layer (`num_layers - 1` layers; if `n_layers_used` already
    /// truncated to `num_layers - 1`, runs all loaded layers).
    pub fn penultimate(&self, pixel_values: &Array) -> Result<Array> {
        self.penultimate_with_hooks(pixel_values, &NoopClipVisionQuantum)
    }

    /// [`Self::penultimate`] with optional iOS quantum observation hooks.
    pub fn penultimate_with_hooks(
        &self,
        pixel_values: &Array,
        hooks: &dyn ClipVisionQuantumHooks,
    ) -> Result<Array> {
        let _quantum_scope = hooks.open_scope()?;
        let mut x = self.embed_with_hooks(pixel_values, hooks)?;
        let split_attn_mlp = hooks.split_layer_attn_mlp();
        let target = (self.cfg.num_layers as usize).saturating_sub(1);
        let keep = self.layers.len().min(target);
        for (idx, layer) in self.layers[..keep].iter().enumerate() {
            x = self.layer_with_hooks(idx, layer, &x, hooks, split_attn_mlp)?;
        }
        Ok(x)
    }

    /// Run all loaded layers and return the final encoder hidden state `[B, num_positions, hidden]`.
    pub fn last_hidden(&self, pixel_values: &Array) -> Result<Array> {
        let mut x = self.embed(pixel_values)?;
        for layer in &self.layers {
            x = layer.forward(&x, self.compute_dtype, false)?;
        }
        Ok(x)
    }

    /// Run the full tower → CLS token (position 0) → `post_layernorm` → `visual_projection` → f32
    /// `[B, projection_dim]`. Requires [`ClipVisionHead::ClsProjected`].
    pub fn image_embeds(&self, pixel_values: &Array) -> Result<Array> {
        let head = self.head.as_ref().ok_or_else(|| {
            Error::Msg("clip vision: image_embeds requires ClipVisionHead::ClsProjected".into())
        })?;
        let pixel_values = pixel_values.as_dtype(head.dtype)?;
        let last = self.last_hidden(&pixel_values)?;
        let cls = last.take_axis(Array::from_int(0), 1)?;
        let pooled = layer_norm(
            &cls,
            Some(&head.post_ln_w),
            Some(&head.post_ln_b),
            self.cfg.ln_eps,
        )?;
        let embeds = head.visual_projection.forward(&pooled)?;
        Ok(embeds.as_dtype(Dtype::Float32)?)
    }

    fn embed_with_hooks(
        &self,
        pixel_values: &Array,
        hooks: &dyn ClipVisionQuantumHooks,
    ) -> Result<Array> {
        match hooks.embed_quantum(self, pixel_values) {
            Some((label, scratch)) => {
                crate::ios_quantum::run(label, scratch, || self.embed(pixel_values))
            }
            None => self.embed(pixel_values),
        }
    }

    fn layer_with_hooks(
        &self,
        idx: usize,
        layer: &ClipVisionLayer,
        x: &Array,
        hooks: &dyn ClipVisionQuantumHooks,
        split_attn_mlp: bool,
    ) -> Result<Array> {
        match hooks.layer_quantum(idx, layer, x) {
            Some((label, scratch)) => crate::ios_quantum::run(label, scratch, || {
                layer.forward(x, self.compute_dtype, split_attn_mlp)
            }),
            None => layer.forward(x, self.compute_dtype, split_attn_mlp),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_vision_config_presets_and_positions() {
        let h = ClipVisionConfig::vit_h_14();
        assert_eq!(h.num_positions(), 257);
        assert_eq!(h.loaded_layers(), 32);
        assert!(!h.quick_gelu);
        assert_eq!(h.layout, ClipVisionLayout::Hf);

        let l = ClipVisionConfig::vit_l_14();
        assert_eq!(l.num_positions(), 257);
        assert_eq!(l.loaded_layers(), 24);
        assert!(l.quick_gelu);

        let l336 = ClipVisionConfig::vit_l_14_336();
        assert_eq!(l336.num_positions(), 577);

        let scail = ClipVisionConfig::openclip_vit_h_14_31();
        assert_eq!(scail.num_positions(), 257);
        assert_eq!(scail.loaded_layers(), 31);
        assert_eq!(scail.layout, ClipVisionLayout::OpenClip);
    }
}
