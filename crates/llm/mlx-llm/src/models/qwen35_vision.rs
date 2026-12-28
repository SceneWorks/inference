//! Qwen3.6 vision encoder (`Qwen3_5VisionModel`, `model_type` `qwen3_5_vision`) — story sc-7633.
//!
//! The Qwen-VL ViT tower the multimodal `qwen3_5` checkpoint carries under `model.visual.*`. It turns
//! preprocessed image/video patches into decoder-width embeddings the text model splices in at the
//! image-token positions (the splice + M-RoPE land in a later slice; this slice is the encoder).
//!
//! Structurally it is a SigLIP-style pre-norm ViT (see [`super::siglip`]) — 27 blocks, bias-ful
//! attention + `gelu_pytorch_tanh` MLP — with four Qwen-VL specifics:
//!
//! - **Patch embed** is a `Conv3d` over `[temporal_patch_size, patch_size, patch_size]` with kernel ==
//!   stride == the patch, i.e. a per-patch linear projection — loaded as a reshaped `[hidden, C·T·P·P]`
//!   matmul (`PatchEmbed`).
//! - **Position embedding** is a learned `num_position_embeddings` (a `side×side`) grid **bilinearly
//!   resampled** to each image's patch grid (`vision_bilinear`) — not a fixed per-index add.
//! - **2-D rotary** in attention: each patch's `(row, col)` grid position drives a NeoX rotary table
//!   (`vision_rotary`), the row half over the first `head_dim/4` frequencies and the col half over
//!   the next, doubled into the full `head_dim` (`cat(freqs, freqs)`).
//! - **Patch merger**: a per-patch LayerNorm, then `spatial_merge_size²` adjacent patches are
//!   concatenated and projected (`fc1 → GELU(exact) → fc2`) to `out_hidden_size` — this `pooler`
//!   output (one token per merged 2×2 block) is what the decoder consumes.
//!
//! Attention is per **frame** (`grid_t × grid_h·grid_w` patches): a single image is one fully
//! bidirectional block; multiple images/frames are sliced at `vision_cu_seqlens` and attended
//! independently, then concatenated in their original order.
//! Compute follows the SigLIP path — runs in the loaded weights' dtype against the f32 patches, which
//! MLX promotes to f32.

use crate::primitives::{Projection, QuantGrid, QuantSpec};
use mlx_layers::llm_projection::QuantizedLinear;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{add, concatenate_axis, multiply, split, sum_axis};
use mlx_rs::{Array, Dtype};

use crate::error::{Error, Result};
use crate::primitives::attention::BidirectionalPrecision;
#[cfg(test)]
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::nn::{gelu, gelu_fp32, gelu_tanh, layer_norm, linear, linear_addmm};
use crate::primitives::rope::apply_rope;
use crate::primitives::Weights;

/// Default LayerNorm epsilon (`nn.LayerNorm(..., eps=1e-6)`).
pub const DEFAULT_NORM_EPS: f32 = 1e-6;
/// Default vision rotary base (`Qwen3_5VisionRotaryEmbedding(theta=10000.0)`).
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;

/// Geometry of the Qwen3-VL / Qwen3.5 / Qwen3.6 vision tower (`vision_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35VisionConfig {
    pub depth: usize,
    pub hidden_size: i32,
    pub num_heads: i32,
    pub intermediate_size: i32,
    pub in_channels: i32,
    pub patch_size: i32,
    pub temporal_patch_size: i32,
    pub spatial_merge_size: i32,
    pub out_hidden_size: i32,
    pub num_position_embeddings: i32,
    pub deepstack_visual_indexes: Vec<usize>,
    /// LayerNorm epsilon (defaults to `1e-6`).
    pub norm_eps: f32,
    /// Vision 2-D RoPE base theta (defaults to `10000.0`).
    pub rope_theta: f32,
}

impl Default for Qwen35VisionConfig {
    fn default() -> Self {
        Self::qwen3_vl()
    }
}

impl Qwen35VisionConfig {
    /// Reference Qwen3-VL-8B vision geometry.
    pub fn qwen3_vl() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 4096,
            num_position_embeddings: 2304,
            deepstack_visual_indexes: vec![8, 16, 24],
            norm_eps: DEFAULT_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
        }
    }

    /// Parse from a `config.json` value, descending into the `vision_config` sub-object.
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let c = v
            .get("vision_config")
            .ok_or_else(|| Error::Config("qwen3_5 config.json missing `vision_config`".into()))?;
        let int = |k: &str| -> Option<i32> { c.get(k).and_then(|x| x.as_i64()).map(|x| x as i32) };
        let float =
            |k: &str| -> Option<f32> { c.get(k).and_then(|x| x.as_f64()).map(|x| x as f32) };
        let req = |k: &str| -> Result<i32> {
            int(k).ok_or_else(|| Error::Config(format!("qwen3_5 vision_config missing `{k}`")))
        };
        let deepstack_visual_indexes = c
            .get("deepstack_visual_indexes")
            .and_then(|x| x.as_array())
            .map(|xs| {
                xs.iter()
                    .filter_map(|x| x.as_u64().map(|x| x as usize))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            depth: req("depth")? as usize,
            hidden_size: req("hidden_size")?,
            num_heads: req("num_heads")?,
            intermediate_size: req("intermediate_size")?,
            in_channels: int("in_channels").unwrap_or(3),
            patch_size: int("patch_size").unwrap_or(16),
            temporal_patch_size: int("temporal_patch_size").unwrap_or(2),
            spatial_merge_size: int("spatial_merge_size").unwrap_or(2),
            out_hidden_size: req("out_hidden_size")?,
            num_position_embeddings: req("num_position_embeddings")?,
            deepstack_visual_indexes,
            norm_eps: float("layer_norm_eps")
                .or_else(|| float("norm_eps"))
                .unwrap_or(DEFAULT_NORM_EPS),
            rope_theta: float("rope_theta").unwrap_or(DEFAULT_ROPE_THETA),
        })
    }

    /// Per-head dimension (`hidden_size / num_heads`).
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_heads
    }

    /// Learned position grid edge (`√num_position_embeddings`).
    pub fn grid_per_side(&self) -> i32 {
        (self.num_position_embeddings as f64).sqrt() as i32
    }

    /// Flattened patch-embed input width (`C · T · P · P`).
    pub fn patch_in(&self) -> i32 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Merged-token width before the merger projection (`hidden · merge²`).
    pub fn merge_dim(&self) -> i32 {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }
}

/// The `Conv3d` patch embedding, loaded as a reshaped `[hidden, C·T·P·P]` linear (kernel == stride ==
/// patch ⇒ each patch is an independent dot product over its flattened pixels).
struct PatchEmbed {
    weight: Array,
    bias: Option<Array>,
}

impl PatchEmbed {
    /// `pixel_values` `[num_patches, C·T·P·P]` → `[num_patches, hidden]`.
    fn forward(&self, pixel_values: &Array) -> Result<Array> {
        linear(pixel_values, &self.weight, self.bias.as_ref())
    }
}

/// Load a vision projection: MLX affine packed triple (`{base}.scales` + `.biases` + `.weight`)
/// when present, else native or dense via [`Projection::from_named`].
pub(super) fn load_vision_projection(
    w: &Weights,
    base: &str,
    group_size: i32,
) -> Result<Projection> {
    let bias = w.get(&format!("{base}.bias")).cloned();
    let key = format!("{base}.weight");
    let projection = if let Some(scales) = w.get(&format!("{base}.scales")) {
        let wq = w.require(&key)?.clone();
        let biases = w.require(&format!("{base}.biases"))?.clone();
        let bits = mlx_layers::quant::packed_bits(&wq, scales, group_size)?;
        let compute = scales.dtype();
        let q = QuantizedLinear::from_stored(
            wq,
            scales.clone(),
            biases,
            group_size,
            bits,
            bias,
            compute,
        )?;
        Projection::Quantized(q)
    } else {
        Projection::from_named(w, &key, bias, None)?
    };
    projection.with_source_peft_lora(w, &key)
}

/// Quantize a dense vision projection in place at `(bits, group_size)`, casting to bf16 first to
/// match pre-quantized snapshots. Already-quantized projections are left unchanged; native
/// projections refuse re-quantization.
fn quantize_vision_projection(proj: &mut Projection, bits: i32, group_size: i32) -> Result<()> {
    match proj {
        Projection::Dense { weight, bias } => {
            let weight = weight.as_dtype(Dtype::Bfloat16)?;
            let bias = bias
                .as_ref()
                .map(|b| b.as_dtype(Dtype::Bfloat16))
                .transpose()?;
            let spec = QuantSpec {
                group_size,
                bits,
                grid: QuantGrid::Computed,
            };
            *proj = Projection::load_with_bias(weight, bias, Some(spec))?;
            Ok(())
        }
        Projection::Quantized(_) => Ok(()),
        Projection::Native(_) | Projection::Prism(_) | Projection::Adapted(_) => {
            Err(Error::Unsupported(
                "non-dense vision projection refuses re-quantization as affine Q4/Q8".into(),
            ))
        }
    }
}

/// One pre-norm transformer block: `h += attn(norm1(h)); h += mlp(norm2(h))`.
pub(super) struct VisionBlock {
    frozen_hf_bf16: bool,
    n1_w: Array,
    n1_b: Array,
    n2_w: Array,
    n2_b: Array,
    /// Fused QKV for Qwen, or Q with independent K,V for Glimmer.
    qkv: Projection,
    kv: Option<Box<[Projection; 2]>>,
    glimmer: bool,
    proj: Projection,
    fc1: Projection,
    fc2: Projection,
}

impl VisionBlock {
    pub(super) fn glimmer(w: &Weights, layer: usize) -> Result<Self> {
        let stem = |key: &str| format!("model.vision_tower.layers.{layer}.{key}");
        let proj = |key: &str| match &w.glimmer_plan {
            Some(plan) => crate::primitives::weights::glimmer_projection(
                plan,
                w,
                &format!("{}.weight", stem(key)),
            ),
            None => load_vision_projection(w, &stem(key), mlx_layers::glimmer_q8::GROUP_SIZE),
        };
        Ok(Self {
            frozen_hf_bf16: true,
            n1_w: w.require(&stem("norm1.weight"))?.clone(),
            n1_b: w.require(&stem("norm1.bias"))?.clone(),
            n2_w: w.require(&stem("norm2.weight"))?.clone(),
            n2_b: w.require(&stem("norm2.bias"))?.clone(),
            qkv: proj("attn.q_proj")?,
            kv: Some(Box::new([proj("attn.k_proj")?, proj("attn.v_proj")?])),
            glimmer: true,
            proj: proj("attn.proj")?,
            fc1: proj("mlp.fc1")?,
            fc2: proj("mlp.fc2")?,
        })
    }

    fn quantize(&mut self, bits: i32, group_size: i32) -> Result<()> {
        quantize_vision_projection(&mut self.qkv, bits, group_size)?;
        if let Some(kv) = &mut self.kv {
            for p in kv.iter_mut() {
                quantize_vision_projection(p, bits, group_size)?;
            }
        }
        quantize_vision_projection(&mut self.proj, bits, group_size)?;
        quantize_vision_projection(&mut self.fc1, bits, group_size)?;
        quantize_vision_projection(&mut self.fc2, bits, group_size)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        num_heads: i32,
        head_dim: i32,
        norm_eps: f32,
        cu_seqlens: &[i32],
        attention_scores: Option<usize>,
    ) -> Result<Array> {
        let norm = |x: &Array, w: &Array, b: &Array| {
            if self.glimmer {
                super::glimmer_vision::norm(x, w, b, norm_eps)
            } else {
                layer_norm(x, Some(w), Some(b), norm_eps)
            }
        };
        let y = norm(x, &self.n1_w, &self.n1_b)?;
        let x = add(
            x,
            &self.attn(
                &y,
                cos,
                sin,
                num_heads,
                head_dim,
                cu_seqlens,
                attention_scores,
            )?,
        )?;
        let y = norm(&x, &self.n2_w, &self.n2_b)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        if self.glimmer {
            super::glimmer_vision::probe::record("residual", &x);
            super::glimmer_vision::probe::record("norm2", &y);
        }
        Ok(add(&x, &self.mlp(&y)?)?)
    }

    fn project(&self, projection: &Projection, x: &Array) -> Result<Array> {
        if self.glimmer {
            // The learned additive bias is part of the FP32 accumulation.
            // Keep Q8 words packed and round only the biased result.
            if let Projection::Quantized(q) = projection {
                return Ok(q
                    .forward_upcast(&x.as_dtype(Dtype::Float32)?)?
                    .as_dtype(Dtype::Bfloat16)?);
            }
            projection.forward_with_dense(x, linear_addmm)
        } else {
            projection.forward(x)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        num_heads: i32,
        head_dim: i32,
        cu_seqlens: &[i32],
        attention_scores: Option<usize>,
    ) -> Result<Array> {
        let n = x.shape()[0];
        let hidden = num_heads * head_dim;
        // Fused QKV → [n, 3, heads, head_dim] → three [n, heads, head_dim].
        let qkv = self.project(&self.qkv, x)?;
        let parts = match &self.kv {
            Some(kv) => vec![
                qkv.clone(),
                self.project(&kv[0], x)?,
                self.project(&kv[1], x)?,
            ],
            None => split(&qkv.reshape(&[n, 3, num_heads, head_dim])?, 3, 1)?,
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        if self.glimmer {
            use super::glimmer_vision::probe::record;
            record("norm1", x);
            record("q", &parts[0]);
            record("k", &parts[1]);
            record("v", &parts[2]);
        }
        // RoPE expects [batch, seq, heads, head_dim]; cos/sin [1, n, head_dim] broadcast over heads.
        let q = apply_rope(
            &parts[0].reshape(&[1, n, num_heads, head_dim])?,
            cos,
            sin,
            false,
        )?;
        let k = apply_rope(
            &parts[1].reshape(&[1, n, num_heads, head_dim])?,
            cos,
            sin,
            false,
        )?;
        // HF rotates in FP32, then narrows the result back to the projection dtype.
        let (q, k) = if self.frozen_hf_bf16 {
            (q.as_dtype(qkv.dtype())?, k.as_dtype(qkv.dtype())?)
        } else {
            (q, k)
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        if self.glimmer {
            super::glimmer_vision::probe::record("q_rope", &q);
            super::glimmer_vision::probe::record("k_rope", &k);
        }
        let v = parts[2].reshape(&[1, n, num_heads, head_dim])?;
        // → [1, heads, n, head_dim] for SDPA.
        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let (scale, precision) = if self.glimmer {
            (
                (head_dim as f64).powf(-0.5) as f32,
                BidirectionalPrecision::F32PostScale,
            )
        } else {
            ((head_dim as f32).powf(-0.5), BidirectionalPrecision::Native)
        };
        let out = vision_sdpa(&q, &k, &v, scale, cu_seqlens, attention_scores, precision)?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[n, hidden])?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        if self.glimmer {
            super::glimmer_vision::probe::record("attention", &out);
        }
        self.project(&self.proj, &out)
    }

    fn mlp(&self, x: &Array) -> Result<Array> {
        let h = self.project(&self.fc1, x)?;
        let h = if self.glimmer {
            gelu_fp32(&h)?
        } else {
            gelu_tanh(
                &h,
                crate::primitives::activation::ActivationRole::VisionEncoder,
            )?
        };
        self.project(&self.fc2, &h)
    }
}

/// The `spatial_merge_size²` patch merger → `out_hidden_size` (the pooler output).
struct PatchMerger {
    norm_w: Array,
    norm_b: Array,
    fc1: Projection,
    fc2: Projection,
    merge_dim: i32,
    use_postshuffle_norm: bool,
}

impl PatchMerger {
    fn quantize(&mut self, bits: i32, group_size: i32) -> Result<()> {
        quantize_vision_projection(&mut self.fc1, bits, group_size)?;
        quantize_vision_projection(&mut self.fc2, bits, group_size)
    }

    fn forward(&self, x: &Array, norm_eps: f32) -> Result<Array> {
        let m = if self.use_postshuffle_norm {
            let grouped = x.reshape(&[-1, self.merge_dim])?;
            layer_norm(&grouped, Some(&self.norm_w), Some(&self.norm_b), norm_eps)?
        } else {
            layer_norm(x, Some(&self.norm_w), Some(&self.norm_b), norm_eps)?
                .reshape(&[-1, self.merge_dim])?
        };
        let m = gelu(&self.fc1.forward(&m)?)?; // nn.GELU() default = exact erf
        self.fc2.forward(&m)
    }
}

pub struct Qwen35VisionOutput {
    pub last_hidden_state: Array,
    pub pooler_output: Array,
    pub deepstack_features: Vec<Array>,
}

pub type Qwen3VLVisionConfig = Qwen35VisionConfig;
pub type Qwen3VLVisionOutput = Qwen35VisionOutput;
pub type Qwen3VLVisionModel = Qwen35VisionModel;

/// A loaded Qwen3-VL / Qwen3.5 / Qwen3.6 vision tower.
pub struct Qwen35VisionModel {
    frozen_hf_bf16: bool,
    patch_embed: PatchEmbed,
    pos_embed: Projection,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    deepstack_mergers: Vec<PatchMerger>,
    cfg: Qwen35VisionConfig,
    group_size: i32,
}

impl Qwen35VisionModel {
    /// Load from a checkpoint. `prefix` points at the visual tower module — `model.visual` for the
    /// `qwen3_5` / Qwen3-VL checkpoint or `visual` for diffusers layouts.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: Qwen35VisionConfig) -> Result<Self> {
        Self::from_weights_layout(
            w,
            prefix,
            cfg,
            false,
            false,
            mlx_layers::quant::DEFAULT_GROUP_SIZE,
            None,
        )
    }

    /// Load from a checkpoint using an explicit MLX quantization `group_size` for pre-quantized
    /// `{base}.scales` triples and subsequent [`Self::quantize`] calls.
    pub fn from_weights_with_group_size(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
        group_size: i32,
    ) -> Result<Self> {
        Self::from_weights_layout(w, prefix, cfg, false, false, group_size, None)
    }

    /// Load the frozen Bonsai MLX vision tower. Its Conv3d kernel is stored as
    /// `[out, temporal, height, width, channels]`, while preprocessed patches are flattened in
    /// `[channels, temporal, height, width]` order.
    pub fn from_mlx_weights(w: &Weights, prefix: &str, cfg: Qwen35VisionConfig) -> Result<Self> {
        Self::from_weights_layout(
            w,
            prefix,
            cfg,
            true,
            false,
            mlx_layers::quant::DEFAULT_GROUP_SIZE,
            None,
        )
    }

    /// Load the original SenseNova BF16 vision tower with the pinned Transformers
    /// activation casts. Stored MLX language tiers keep the same vision tensors.
    pub fn from_sensenova_weights(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
    ) -> Result<Self> {
        Self::from_hf_bf16_weights(w, prefix, cfg, None)
    }

    /// Load HF-layout Qwen-VL vision weights with the stock BF16 activation casts.
    pub fn from_hf_bf16_weights(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        Self::from_weights_layout(
            w,
            prefix,
            cfg,
            false,
            true,
            mlx_layers::quant::DEFAULT_GROUP_SIZE,
            cancel,
        )
    }

    fn from_weights_layout(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
        mlx_channels_last: bool,
        frozen_hf_bf16: bool,
        group_size: i32,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        use crate::primitives::weights::check_cancel;
        check_cancel(cancel)?;
        let p = |leaf: &str| join(prefix, leaf);
        let req = |k: String| -> Result<Array> { w.require(&k).cloned() };
        let opt = |k: String| -> Option<Array> { w.get(&k).cloned() };

        // Conv3d weight `[hidden, C, T, P, P]` → reshaped `[hidden, C·T·P·P]` linear.
        let patch_weight = req(p("patch_embed.proj.weight"))?;
        let patch_weight = if mlx_channels_last {
            patch_weight.transpose_axes(&[0, 4, 1, 2, 3])?
        } else {
            patch_weight
        };
        let patch_embed = PatchEmbed {
            weight: patch_weight.reshape(&[cfg.hidden_size, cfg.patch_in()])?,
            bias: opt(p("patch_embed.proj.bias")),
        };
        let pos_embed = Projection::from_named(w, &p("pos_embed.weight"), None, None)?;

        let blocks = (0..cfg.depth)
            .map(|i| {
                let b = |leaf: &str| p(&format!("blocks.{i}.{leaf}"));
                Ok(VisionBlock {
                    frozen_hf_bf16,
                    n1_w: req(b("norm1.weight"))?,
                    n1_b: req(b("norm1.bias"))?,
                    n2_w: req(b("norm2.weight"))?,
                    n2_b: req(b("norm2.bias"))?,
                    kv: None,
                    glimmer: false,
                    qkv: load_vision_projection(w, &b("attn.qkv"), group_size)?,
                    proj: load_vision_projection(w, &b("attn.proj"), group_size)?,
                    fc1: load_vision_projection(w, &b("mlp.linear_fc1"), group_size)?,
                    fc2: load_vision_projection(w, &b("mlp.linear_fc2"), group_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let load_merger = |stem: String, use_postshuffle_norm: bool| -> Result<PatchMerger> {
            let m = |leaf: &str| format!("{stem}.{leaf}");
            Ok(PatchMerger {
                norm_w: req(m("norm.weight"))?,
                norm_b: req(m("norm.bias"))?,
                fc1: load_vision_projection(w, &m("linear_fc1"), group_size)?,
                fc2: load_vision_projection(w, &m("linear_fc2"), group_size)?,
                merge_dim: cfg.merge_dim(),
                use_postshuffle_norm,
            })
        };

        let merger = load_merger(p("merger"), false)?;

        let deepstack_mergers = (0..cfg.deepstack_visual_indexes.len())
            .map(|i| load_merger(p(&format!("deepstack_merger_list.{i}")), true))
            .collect::<Result<Vec<_>>>()?;

        let model = Self {
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
            frozen_hf_bf16,
            cfg,
            group_size,
        };
        w.verify_accessed_gpu_view_with_cancel(cancel)?;
        // The patch kernel is the tower's one derived array (a channels-last kernel is
        // transposed into a contiguous copy); it exists before a request needs it (sc-24446).
        {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&model.patch_embed.weight)?;
        }
        check_cancel(cancel)?;
        Ok(model)
    }

    /// The tower geometry.
    pub fn config(&self) -> &Qwen35VisionConfig {
        &self.cfg
    }

    /// Quantization group size this tower was built with.
    pub fn group_size(&self) -> i32 {
        self.group_size
    }

    /// Quantize every block and merger projection in place at [`Self::group_size`]. LayerNorm,
    /// `patch_embed`, and `pos_embed` stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for b in &mut self.blocks {
            b.quantize(bits, self.group_size)?;
        }
        self.merger.quantize(bits, self.group_size)?;
        for m in &mut self.deepstack_mergers {
            m.quantize(bits, self.group_size)?;
        }
        Ok(())
    }

    /// Encode preprocessed `pixel_values` `[total_patches, C·T·P·P]` for the images described by
    /// `grid_thw` (per image `[t, h, w]` in patch units) → `[total_patches / merge², out_hidden]`,
    /// one embedding per merged `merge×merge` block, in the same merge-block order the preprocessor
    /// emits patches.
    pub fn forward(&self, pixel_values: &Array, grid_thw: &[[i32; 3]]) -> Result<Array> {
        Ok(self
            .forward_with_deepstack(pixel_values, grid_thw)?
            .pooler_output)
    }

    /// Required tensor keys of a Qwen-VL vision tower of this geometry under `prefix`.
    pub(crate) fn required_keys(prefix: &str, cfg: &Qwen35VisionConfig) -> Vec<String> {
        let mut keys = vec![
            join(prefix, "patch_embed.proj.weight"),
            join(prefix, "pos_embed.weight"),
        ];
        for block in 0..cfg.depth {
            for norm in ["norm1", "norm2"] {
                keys.push(join(prefix, &format!("blocks.{block}.{norm}.weight")));
                keys.push(join(prefix, &format!("blocks.{block}.{norm}.bias")));
            }
            for proj in ["attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"] {
                keys.push(join(prefix, &format!("blocks.{block}.{proj}.weight")));
            }
        }
        let taps = 0..cfg.deepstack_visual_indexes.len();
        for merger in std::iter::once("merger".to_owned())
            .chain(taps.map(|tap| format!("deepstack_merger_list.{tap}")))
        {
            keys.push(join(prefix, &format!("{merger}.norm.weight")));
            keys.push(join(prefix, &format!("{merger}.norm.bias")));
            keys.push(join(prefix, &format!("{merger}.linear_fc1.weight")));
            keys.push(join(prefix, &format!("{merger}.linear_fc2.weight")));
        }
        keys
    }

    pub fn forward_with_deepstack(
        &self,
        pixel_values: &Array,
        grid_thw: &[[i32; 3]],
    ) -> Result<Qwen35VisionOutput> {
        self.forward_within(
            pixel_values,
            grid_thw,
            crate::models::qwen35::qwen4::SmallPieces::vision_attn_scores_cap(),
        )
    }

    /// Like [`Self::forward_with_deepstack`], optionally capping per-tile vision attention scores
    /// to `attention_scores` (`SW-7429` / `OPT-2`).
    pub(crate) fn forward_within(
        &self,
        pixel_values: &Array,
        grid_thw: &[[i32; 3]],
        attention_scores: Option<usize>,
    ) -> Result<Qwen35VisionOutput> {
        let cfg = &self.cfg;
        let merge = cfg.spatial_merge_size;
        let head_dim = cfg.head_dim();
        let n = pixel_values.shape()[0];

        let mut hs = if self.frozen_hf_bf16 {
            self.patch_embed
                .forward(&pixel_values.as_dtype(self.patch_embed.weight.dtype())?)?
        } else {
            self.patch_embed.forward(pixel_values)?
        };
        let pos = self.position_embeds(grid_thw, n, hs.dtype())?;
        hs = add(&hs, &pos)?;

        let pos_ids = vision_position_ids(grid_thw, merge);
        let (cos, sin) = vision_rotary(&pos_ids, head_dim, cfg.rope_theta)?;
        let cu = vision_cu_seqlens(grid_thw);

        let mut deepstack_features = Vec::with_capacity(self.deepstack_mergers.len());
        for (layer_num, blk) in self.blocks.iter().enumerate() {
            hs = blk.forward(
                &hs,
                &cos,
                &sin,
                cfg.num_heads,
                head_dim,
                cfg.norm_eps,
                &cu,
                attention_scores,
            )?;
            if self.frozen_hf_bf16 || attention_scores.is_some() {
                // Release each block's attention and FFN scratch before the next block on
                // full-resolution product images or under SmallPieces bounded attention.
                {
                    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                    mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&hs)?;
                }
                if attention_scores.is_some() {
                    mlx_rs::memory::clear_cache();
                }
            }
            if let Some(tap) = cfg
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_num)
            {
                deepstack_features.push(self.deepstack_mergers[tap].forward(&hs, cfg.norm_eps)?);
            }
        }
        let pooler_output = self.merger.forward(&hs, cfg.norm_eps)?;
        Ok(Qwen35VisionOutput {
            last_hidden_state: hs,
            pooler_output,
            deepstack_features,
        })
    }

    /// Gather + bilinearly weight the learned position table for the image grid → `[total_patches,
    /// hidden]` (the `(pos_embed(indices) * weights).sum(0)` of the reference).
    fn position_embeds(&self, grid_thw: &[[i32; 3]], n: i32, dtype: Dtype) -> Result<Array> {
        let (idx, wts) = vision_bilinear(
            grid_thw,
            self.cfg.grid_per_side(),
            self.cfg.spatial_merge_size,
        );
        let idx_arr = Array::from_slice(&idx, &[4 * n]);
        let gathered = self
            .pos_embed
            .rows(&idx_arr)?
            .reshape(&[4, n, self.cfg.hidden_size])?;
        let w_arr = Array::from_slice(&wts, &[4, n, 1]);
        // The weights stay fp32 beside a bf16 table, as in the reference: rounding them moves every
        // position that falls between two grid points.
        Ok(sum_axis(multiply(&gathered, w_arr)?, 0, false)?.as_dtype(dtype)?)
    }
}

/// Per-frame cumulative sequence lengths (`get_vision_cu_seqlens`): each image contributes `t` frames
/// of `h·w` patches. Length `total_frames + 1`, starting at 0.
fn vision_cu_seqlens(grid_thw: &[[i32; 3]]) -> Vec<i32> {
    let mut cu = vec![0i32];
    let mut acc = 0;
    for &[t, h, w] in grid_thw {
        let frame = h * w;
        for _ in 0..t {
            acc += frame;
            cu.push(acc);
        }
    }
    cu
}

/// Per-patch `(row, col)` grid positions for the 2-D rotary (`get_vision_position_ids`), in
/// merge-block order (`merge×merge` adjacent patches grouped), repeated over `t` frames.
fn vision_position_ids(grid_thw: &[[i32; 3]], merge: i32) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    for &[t, h, w] in grid_thw {
        let (hm, wm) = (h / merge, w / merge);
        let mut per = Vec::with_capacity((h * w) as usize);
        for a in 0..hm {
            for c in 0..wm {
                for b in 0..merge {
                    for d in 0..merge {
                        per.push((a * merge + b, c * merge + d));
                    }
                }
            }
        }
        for _ in 0..t {
            out.extend_from_slice(&per);
        }
    }
    out
}

/// Bilinear interpolation indices/weights into the `side×side` learned position grid
/// (`get_vision_bilinear_indices_and_weights`). Returns `(indices, weights)` each laid out
/// `[corner(4)][patch]` row-major (corner-major), in merge-block order repeated over `t`.
fn vision_bilinear(grid_thw: &[[i32; 3]], side: i32, merge: i32) -> (Vec<i32>, Vec<f32>) {
    let mut idx: [Vec<i32>; 4] = [vec![], vec![], vec![], vec![]];
    let mut wts: [Vec<f32>; 4] = [vec![], vec![], vec![], vec![]];
    for &[t, h, w] in grid_thw {
        let lin = |len: i32| -> Vec<f32> {
            if len == 1 {
                vec![0.0]
            } else {
                (0..len)
                    .map(|i| (side - 1) as f32 * i as f32 / (len - 1) as f32)
                    .collect()
            }
        };
        let h_grid = lin(h);
        let w_grid = lin(w);
        // `.int()` truncates toward zero; the grid is non-negative, so this is floor.
        let h_floor: Vec<i32> = h_grid.iter().map(|&x| x as i32).collect();
        let w_floor: Vec<i32> = w_grid.iter().map(|&x| x as i32).collect();
        let h_ceil: Vec<i32> = h_floor.iter().map(|&f| (f + 1).min(side - 1)).collect();
        let w_ceil: Vec<i32> = w_floor.iter().map(|&f| (f + 1).min(side - 1)).collect();
        let h_frac: Vec<f32> = h_grid
            .iter()
            .zip(&h_floor)
            .map(|(&g, &f)| g - f as f32)
            .collect();
        let w_frac: Vec<f32> = w_grid
            .iter()
            .zip(&w_floor)
            .map(|(&g, &f)| g - f as f32)
            .collect();

        // Full row-major (h, w) corner index/weight arrays.
        let hw = (h * w) as usize;
        let mut c_idx: [Vec<i32>; 4] = [vec![0; hw], vec![0; hw], vec![0; hw], vec![0; hw]];
        let mut c_w: [Vec<f32>; 4] = [vec![0.0; hw], vec![0.0; hw], vec![0.0; hw], vec![0.0; hw]];
        for i in 0..h as usize {
            for j in 0..w as usize {
                let p = i * w as usize + j;
                let (hf, hc) = (h_floor[i] * side, h_ceil[i] * side);
                c_idx[0][p] = hf + w_floor[j];
                c_idx[1][p] = hf + w_ceil[j];
                c_idx[2][p] = hc + w_floor[j];
                c_idx[3][p] = hc + w_ceil[j];
                let (hfr, wfr) = (h_frac[i], w_frac[j]);
                c_w[0][p] = (1.0 - hfr) * (1.0 - wfr);
                c_w[1][p] = (1.0 - hfr) * wfr;
                c_w[2][p] = hfr * (1.0 - wfr);
                c_w[3][p] = hfr * wfr;
            }
        }

        // Reorder into merge-block order (same a,c,b,d transpose as the position ids), repeated `t`.
        let (hm, wm) = (h / merge, w / merge);
        let mut reorder = Vec::with_capacity(hw);
        for a in 0..hm {
            for c in 0..wm {
                for b in 0..merge {
                    for d in 0..merge {
                        reorder.push(((a * merge + b) * w + (c * merge + d)) as usize);
                    }
                }
            }
        }
        for _ in 0..t {
            for &r in &reorder {
                for corner in 0..4 {
                    idx[corner].push(c_idx[corner][r]);
                    wts[corner].push(c_w[corner][r]);
                }
            }
        }
    }
    let mut idx_flat = Vec::new();
    let mut w_flat = Vec::new();
    for corner in 0..4 {
        idx_flat.extend_from_slice(&idx[corner]);
        w_flat.extend_from_slice(&wts[corner]);
    }
    (idx_flat, w_flat)
}

/// Build the NeoX `(cos, sin)` rotary tables `[1, n, head_dim]` for the vision 2-D RoPE: each patch's
/// `(row, col)` drives the first/second `head_dim/4` frequencies, doubled into the full head
/// (`cat(freqs, freqs)`) so each rotate-half pair `(c, c + head_dim/2)` shares an angle.
fn vision_rotary(pos_ids: &[(i32, i32)], head_dim: i32, theta: f32) -> Result<(Array, Array)> {
    let half = (head_dim / 2) as usize; // the rotary sub-dim (Qwen3_5VisionRotaryEmbedding(head_dim/2))
    let nfreq = half / 2; // head_dim/4 frequencies per axis
    let inv: Vec<f32> = (0..nfreq)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / half as f32))
        .collect();
    let n = pos_ids.len();
    let mut cos = Vec::with_capacity(n * head_dim as usize);
    let mut sin = Vec::with_capacity(n * head_dim as usize);
    for &(row, col) in pos_ids {
        // First half: [row·inv ‖ col·inv] (length head_dim/2); then duplicated (cat(freqs, freqs)).
        let mut ang = Vec::with_capacity(head_dim as usize);
        for &f in &inv {
            ang.push(row as f32 * f);
        }
        for &f in &inv {
            ang.push(col as f32 * f);
        }
        ang.extend_from_within(..);
        for &a in &ang {
            cos.push(a.cos());
            sin.push(a.sin());
        }
    }
    Ok((
        Array::from_slice(&cos, &[1, n as i32, head_dim]),
        Array::from_slice(&sin, &[1, n as i32, head_dim]),
    ))
}

/// Run bidirectional attention independently for each frame. The single-frame path remains one
/// direct, maskless SDPA call (or query-tiled when `attention_scores` caps per-tile scores).
/// Multi-frame Q/K/V are range-sliced views, so auxiliary storage is linear in the number of
/// frames rather than a dense `n × n` host mask.
fn vision_sdpa(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    cu: &[i32],
    attention_scores: Option<usize>,
    precision: BidirectionalPrecision,
) -> Result<Array> {
    if cu.len() <= 2 {
        return precision.attend(q, k, v, scale, attention_scores);
    }

    let mut outputs = Vec::with_capacity(cu.len() - 1);
    for frame in cu.windows(2) {
        let (start, end) = (frame[0], frame[1]);
        let q_frame = q.try_index((.., .., start..end, ..))?;
        let k_frame = k.try_index((.., .., start..end, ..))?;
        let v_frame = v.try_index((.., .., start..end, ..))?;
        outputs.push(precision.attend(&q_frame, &k_frame, &v_frame, scale, attention_scores)?);
    }
    let refs: Vec<&Array> = outputs.iter().collect();
    Ok(concatenate_axis(&refs, 2)?)
}

/// Join a weight-key `prefix` and `leaf` with `.` (no leading dot when empty).
fn join(prefix: &str, leaf: &str) -> String {
    if prefix.is_empty() {
        leaf.to_owned()
    } else {
        format!("{prefix}.{leaf}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;
    use std::collections::{BTreeSet, HashMap};
    use std::path::{Path, PathBuf};

    fn oracle() -> serde_json::Value {
        serde_json::from_str(include_str!("testdata/qwen35_vision_oracle.json")).unwrap()
    }

    fn arr(j: &serde_json::Value, k: &str) -> Vec<f32> {
        j[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    fn arr_i32(j: &serde_json::Value, k: &str) -> Vec<i32> {
        j[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i32)
            .collect()
    }

    fn test_cfg() -> Qwen35VisionConfig {
        // Mirrors /tmp/gen_vision.py.
        Qwen35VisionConfig {
            depth: 2,
            hidden_size: 32,
            num_heads: 4,
            intermediate_size: 64,
            in_channels: 3,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 48,
            num_position_embeddings: 36,
            deepstack_visual_indexes: Vec::new(),
            norm_eps: DEFAULT_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
        }
    }

    #[test]
    fn config_geometry() {
        let cfg = test_cfg();
        assert_eq!(cfg.head_dim(), 8);
        assert_eq!(cfg.grid_per_side(), 6);
        assert_eq!(cfg.patch_in(), 24); // 3·2·2·2
        assert_eq!(cfg.merge_dim(), 128); // 32·4
    }

    /// The deterministic host helpers (`cu_seqlens`, `position_ids`, bilinear indices/weights) must
    /// reproduce the reference `vision_utils` outputs exactly — these are pure index math, the
    /// error-prone novelty of the encoder, and they drive the rotary tables and pos-embed gather.
    #[test]
    fn host_helpers_match_reference() {
        let j = oracle();
        let grid: Vec<[i32; 3]> = {
            let g = arr_i32(&j, "grid_thw");
            vec![[g[0], g[1], g[2]]]
        };

        let cu = vision_cu_seqlens(&grid);
        assert_eq!(cu, arr_i32(&j, "expect_cu"));

        let pos = vision_position_ids(&grid, 2);
        let pos_flat: Vec<i32> = pos.iter().flat_map(|&(r, c)| [r, c]).collect();
        assert_eq!(pos_flat, arr_i32(&j, "expect_pos_ids"));

        let (idx, wts) = vision_bilinear(&grid, 6, 2);
        assert_eq!(idx, arr_i32(&j, "expect_bi"));
        let exp_bw = arr(&j, "expect_bw");
        let md = wts
            .iter()
            .zip(&exp_bw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 1e-6,
            "bilinear weights vs reference: max abs diff {md}"
        );
    }

    #[test]
    fn per_frame_sdpa_matches_dense_block_diagonal_reference() {
        const NEG: f32 = -1e30;
        let (heads, n, dim) = (2, 7, 4);
        let values: Vec<f32> = (0..heads * n * dim)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let q = Array::from_slice(&values, &[1, heads, n, dim]);
        let k = Array::from_slice(
            &values.iter().map(|x| x * 0.7 + 0.1).collect::<Vec<_>>(),
            &[1, heads, n, dim],
        );
        let v = Array::from_slice(
            &values.iter().map(|x| x * -0.4 + 0.2).collect::<Vec<_>>(),
            &[1, heads, n, dim],
        );
        let cu = [0, 2, 5, 7];
        let mut dense = vec![0.0f32; (n * n) as usize];
        for i in 0..n {
            for j in 0..n {
                let same_frame = cu
                    .windows(2)
                    .any(|frame| i >= frame[0] && i < frame[1] && j >= frame[0] && j < frame[1]);
                if !same_frame {
                    dense[(i * n + j) as usize] = NEG;
                }
            }
        }
        let mask = Array::from_slice(&dense, &[1, 1, n, n]);
        let scale = (dim as f32).powf(-0.5);

        let segmented =
            vision_sdpa(&q, &k, &v, scale, &cu, None, BidirectionalPrecision::Native).unwrap();
        let reference = sdpa(&q, &k, &v, scale, AttnMask::Additive(&mask)).unwrap();
        let got = segmented.as_slice::<f32>();
        let expected = reference.as_slice::<f32>();
        let (rel, max_abs, _) = max_rel(got, expected);
        assert!(
            rel < 2e-3,
            "per-frame SDPA differs from dense block-diagonal reference: rel={rel}, max_abs={max_abs}"
        );
    }

    #[test]
    fn multi_frame_attention_has_no_quadratic_mask_allocation() {
        // A 64-frame 32×32 video has 65,536 patches; its former f32 mask would require 16 GiB.
        // cu_seqlens stays one boundary per frame, and the production attention body is pinned to
        // range views + concatenation with no host Array construction.
        let cu = vision_cu_seqlens(&[[64, 32, 32]]);
        assert_eq!(cu.len(), 65);
        assert_eq!(cu.last(), Some(&65_536));

        let source = include_str!("qwen35_vision.rs");
        let body = source
            .split("fn vision_sdpa(")
            .nth(1)
            .unwrap()
            .split("/// Join a weight-key")
            .next()
            .unwrap();
        assert!(body.contains("try_index"));
        assert!(body.contains("concatenate_axis"));
        assert!(!body.contains("Array::from_slice"));
        assert!(!body.contains("n * n"));
    }

    /// End-to-end encoder vs the reference `Qwen3_5VisionModel.forward` (patch embed → bilinear pos
    /// embed → 2-D rotary blocks → merger). Built through the real [`Qwen35VisionModel::from_weights`]
    /// loader (incl. the Conv3d→linear patch-weight reshape). Gated on **relative** error (the engine's
    /// attention-primitive convention): patches are processed `N>1` rows at a time, so every matmul runs
    /// MLX's reduced-precision (bf16-class) f32 GEMM rather than the exact `M=1` GEMV, and the small
    /// per-op error compounds over 2 blocks + the merger to a ~0.2% floor. A structural error (a wrong
    /// qkv split, rotary layout, gelu variant, or merger grouping) diverges by `O(1)` — far above this.
    /// Regenerate the fixture with `/tmp/gen_vision.py` (sc-7633).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn encoder_matches_qwen3_5_vision_reference() {
        let j = oracle();
        let cfg = test_cfg();
        let grid: Vec<[i32; 3]> = {
            let g = arr_i32(&j, "grid_thw");
            vec![[g[0], g[1], g[2]]]
        };
        let n = (grid[0][0] * grid[0][1] * grid[0][2]) as i32;

        let mut m: HashMap<String, Array> = HashMap::new();
        let put = |m: &mut HashMap<String, Array>, key: &str, k: &str, shape: &[i32]| {
            m.insert(key.to_string(), Array::from_slice(&arr(&j, k), shape));
        };
        let (h, hid, inter, out_h) = (
            cfg.num_heads,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.out_hidden_size,
        );
        let _ = h;
        // Patch embed weight stored 5-D (as in the real checkpoint) → loader reshapes it.
        put(
            &mut m,
            "model.visual.patch_embed.proj.weight",
            "patch_w",
            &[
                hid,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ],
        );
        put(
            &mut m,
            "model.visual.patch_embed.proj.bias",
            "patch_b",
            &[hid],
        );
        put(
            &mut m,
            "model.visual.pos_embed.weight",
            "pos_embed",
            &[cfg.num_position_embeddings, hid],
        );
        for i in 0..cfg.depth {
            let pre = format!("model.visual.blocks.{i}");
            put(
                &mut m,
                &format!("{pre}.norm1.weight"),
                &format!("b{i}_n1w"),
                &[hid],
            );
            put(
                &mut m,
                &format!("{pre}.norm1.bias"),
                &format!("b{i}_n1b"),
                &[hid],
            );
            put(
                &mut m,
                &format!("{pre}.norm2.weight"),
                &format!("b{i}_n2w"),
                &[hid],
            );
            put(
                &mut m,
                &format!("{pre}.norm2.bias"),
                &format!("b{i}_n2b"),
                &[hid],
            );
            put(
                &mut m,
                &format!("{pre}.attn.qkv.weight"),
                &format!("b{i}_qkv_w"),
                &[3 * hid, hid],
            );
            put(
                &mut m,
                &format!("{pre}.attn.qkv.bias"),
                &format!("b{i}_qkv_b"),
                &[3 * hid],
            );
            put(
                &mut m,
                &format!("{pre}.attn.proj.weight"),
                &format!("b{i}_proj_w"),
                &[hid, hid],
            );
            put(
                &mut m,
                &format!("{pre}.attn.proj.bias"),
                &format!("b{i}_proj_b"),
                &[hid],
            );
            put(
                &mut m,
                &format!("{pre}.mlp.linear_fc1.weight"),
                &format!("b{i}_fc1_w"),
                &[inter, hid],
            );
            put(
                &mut m,
                &format!("{pre}.mlp.linear_fc1.bias"),
                &format!("b{i}_fc1_b"),
                &[inter],
            );
            put(
                &mut m,
                &format!("{pre}.mlp.linear_fc2.weight"),
                &format!("b{i}_fc2_w"),
                &[hid, inter],
            );
            put(
                &mut m,
                &format!("{pre}.mlp.linear_fc2.bias"),
                &format!("b{i}_fc2_b"),
                &[hid],
            );
        }
        put(
            &mut m,
            "model.visual.merger.norm.weight",
            "mg_norm_w",
            &[hid],
        );
        put(&mut m, "model.visual.merger.norm.bias", "mg_norm_b", &[hid]);
        put(
            &mut m,
            "model.visual.merger.linear_fc1.weight",
            "mg_fc1_w",
            &[cfg.merge_dim(), cfg.merge_dim()],
        );
        put(
            &mut m,
            "model.visual.merger.linear_fc1.bias",
            "mg_fc1_b",
            &[cfg.merge_dim()],
        );
        put(
            &mut m,
            "model.visual.merger.linear_fc2.weight",
            "mg_fc2_w",
            &[out_h, cfg.merge_dim()],
        );
        put(
            &mut m,
            "model.visual.merger.linear_fc2.bias",
            "mg_fc2_b",
            &[out_h],
        );

        let mut mlx_map = HashMap::new();
        for (name, value) in &m {
            let target = name.replacen("model.visual", "vision_tower", 1);
            let value = if name == "model.visual.patch_embed.proj.weight" {
                value.transpose_axes(&[0, 2, 3, 4, 1]).unwrap()
            } else {
                value.clone()
            };
            mlx_map.insert(target, value);
        }

        let w = Weights::from_map(m);
        let model = Qwen35VisionModel::from_weights(&w, "model.visual", cfg.clone()).unwrap();
        let mlx_weights = Weights::from_map(mlx_map);
        let mlx_model =
            Qwen35VisionModel::from_mlx_weights(&mlx_weights, "vision_tower", cfg.clone()).unwrap();

        let pixel = Array::from_slice(&arr(&j, "pixel"), &[n, cfg.patch_in()]);
        let out = model.forward(&pixel, &grid).unwrap();
        let mlx_out = mlx_model.forward(&pixel, &grid).unwrap();
        assert_eq!(out.shape(), &[n / 4, out_h]);

        let got = out
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let mlx_got = mlx_out
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let exp = arr(&j, "expected_output");
        let max_abs = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_mag = exp.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel = max_abs / (max_mag + 1e-20);
        assert!(
            rel < 3e-3,
            "vision encoder vs reference: rel err {rel} (max|Δ| {max_abs}, max|exp| {max_mag})\n got {got:?}\n exp {exp:?}"
        );
        assert_eq!(got, mlx_got, "MLX channels-last Conv3d conversion drifted");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::qwen35_vision::tests::encoder_matches_qwen3_5_vision_reference");
    }

    fn qwen3vl_oracle() -> serde_json::Value {
        serde_json::from_str(include_str!("testdata/qwen3vl_vision_oracle.json")).unwrap()
    }

    fn qwen3vl_cfg(j: &serde_json::Value) -> Qwen35VisionConfig {
        let d = &j["dims"];
        let get = |k: &str| d[k].as_i64().unwrap() as i32;
        Qwen35VisionConfig {
            depth: get("depth") as usize,
            hidden_size: get("hidden"),
            num_heads: get("num_heads"),
            intermediate_size: get("inter"),
            in_channels: get("in_ch"),
            patch_size: get("patch"),
            temporal_patch_size: get("tpatch"),
            spatial_merge_size: get("merge"),
            out_hidden_size: get("out_hidden"),
            num_position_embeddings: get("num_pos"),
            deepstack_visual_indexes: j["deepstack_visual_indexes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect(),
            norm_eps: DEFAULT_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
        }
    }

    /// Qwen3-VL parse: the `deepstack_visual_indexes`, `layer_norm_eps`, and `rope_theta` defaults
    /// and overrides are read from `vision_config`.
    #[test]
    fn config_parses_deepstack_indexes() {
        let v = serde_json::json!({
            "vision_config": {
                "depth": 27, "hidden_size": 1152, "num_heads": 16, "intermediate_size": 4304,
                "in_channels": 3, "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
                "out_hidden_size": 4096, "num_position_embeddings": 2304,
                "deepstack_visual_indexes": [8, 16, 24]
            }
        });
        let cfg = Qwen35VisionConfig::from_json(&v).unwrap();
        assert_eq!(cfg, Qwen35VisionConfig::qwen3_vl());
        assert_eq!(cfg.deepstack_visual_indexes, vec![8, 16, 24]);
        assert_eq!(cfg.out_hidden_size, 4096);
        assert_eq!(cfg.head_dim(), 72);
        assert_eq!(cfg.norm_eps, DEFAULT_NORM_EPS);
        assert_eq!(cfg.rope_theta, DEFAULT_ROPE_THETA);

        let custom = serde_json::json!({
            "vision_config": {
                "depth": 24, "hidden_size": 1024, "num_heads": 16, "intermediate_size": 4096,
                "out_hidden_size": 2560, "num_position_embeddings": 2304,
                "layer_norm_eps": 1e-5, "rope_theta": 20000.0
            }
        });
        let custom_cfg = Qwen35VisionConfig::from_json(&custom).unwrap();
        assert_eq!(custom_cfg.norm_eps, 1e-5);
        assert_eq!(custom_cfg.rope_theta, 20_000.0);
    }

    fn qwen3vl_snapshot_dir() -> Option<PathBuf> {
        // Explicit passed-in env path — inference never self-fetches or derives a cache location
        // (epic 13657). `None` ⇒ the gated test self-skips.
        let path = PathBuf::from(std::env::var("QWEN3VL_SNAPSHOT").ok()?);
        path.exists().then_some(path)
    }

    fn qwen3vl_visual_weights(snapshot: &Path) -> Weights {
        let index_path = snapshot.join("model.safetensors.index.json");
        let index_raw = std::fs::read_to_string(&index_path).unwrap_or_else(|e| {
            panic!(
                "qwen3vl oracle: reading index {}: {e}",
                index_path.display()
            )
        });
        let index: serde_json::Value = serde_json::from_str(&index_raw).unwrap_or_else(|e| {
            panic!(
                "qwen3vl oracle: parsing index {}: {e}",
                index_path.display()
            )
        });
        let weight_map = index["weight_map"]
            .as_object()
            .expect("qwen3vl oracle: index missing `weight_map` object");
        let shards: BTreeSet<String> = weight_map
            .iter()
            .filter_map(|(k, v)| {
                k.starts_with("model.visual.")
                    .then(|| v.as_str().map(ToOwned::to_owned))
                    .flatten()
            })
            .collect();
        assert!(
            !shards.is_empty(),
            "qwen3vl oracle: no `model.visual.*` shards in index {}",
            index_path.display()
        );
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "mlx-llm::models::qwen35_vision::tests::qwen3vl_visual_weights/index",
            crate::model_input_proof::InputRole::Configuration,
            &[&index_path],
        );
        let mut tensors = HashMap::new();
        for shard in shards {
            let shard_path = snapshot.join(&shard);
            let weights = Weights::from_file(&shard_path).unwrap_or_else(|e| {
                panic!(
                    "qwen3vl oracle: loading shard {}: {e}",
                    shard_path.display()
                )
            });
            for (k, v) in weights.into_map() {
                if !k.starts_with("model.visual.") {
                    continue;
                }
                let v = v
                    .as_dtype(Dtype::Float32)
                    .unwrap_or_else(|e| panic!("qwen3vl oracle: casting `{k}` to f32: {e}"));
                tensors.insert(k, v);
            }
        }
        assert!(
            !tensors.is_empty(),
            "qwen3vl oracle: no `model.visual.*` tensors loaded from {}",
            snapshot.display()
        );
        Weights::from_map(tensors)
    }

    fn nested_arr(j: &serde_json::Value, k: &str, idx: usize) -> Vec<f32> {
        j[k].as_array().unwrap()[idx]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    fn max_rel(got: &[f32], exp: &[f32]) -> (f32, f32, f32) {
        let max_abs = got
            .iter()
            .zip(exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_mag = exp.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        (max_abs / (max_mag + 1e-20), max_abs, max_mag)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn qwen3vl_oracle_matches_hf_reference() {
        let j = qwen3vl_oracle();
        let cfg = qwen3vl_cfg(&j);
        assert_eq!(cfg.depth, 27);
        assert_eq!(cfg.hidden_size, 1152);
        assert_eq!(cfg.num_heads, 16);
        assert_eq!(cfg.head_dim(), 72);
        assert_eq!(cfg.intermediate_size, 4304);
        assert_eq!(cfg.in_channels, 3);
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.temporal_patch_size, 2);
        assert_eq!(cfg.spatial_merge_size, 2);
        assert_eq!(cfg.out_hidden_size, 4096);
        assert_eq!(cfg.num_position_embeddings, 2304);
        assert_eq!(cfg.grid_per_side(), 48);
        assert_eq!(cfg.patch_in(), 1536);
        assert_eq!(cfg.merge_dim(), 4608);
        assert_eq!(cfg.deepstack_visual_indexes, vec![8, 16, 24]);

        let grid: Vec<[i32; 3]> = {
            let g = arr_i32(&j, "grid_thw");
            vec![[g[0], g[1], g[2]]]
        };
        let n = (grid[0][0] * grid[0][1] * grid[0][2]) as i32;
        assert_eq!(n, j["dims"]["N"].as_i64().unwrap() as i32);
        assert_eq!(arr_i32(&j, "expected_output_shape"), vec![4, 4096]);
        let deepstack_shapes: Vec<Vec<i32>> = j["expected_deepstack_shapes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|shape| {
                shape
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap() as i32)
                    .collect()
            })
            .collect();
        assert_eq!(
            deepstack_shapes,
            vec![vec![4, 4096], vec![4, 4096], vec![4, 4096]]
        );

        let cu = vision_cu_seqlens(&grid);
        assert_eq!(cu, arr_i32(&j, "expect_cu"));
        let pos = vision_position_ids(&grid, cfg.spatial_merge_size);
        let pos_flat: Vec<i32> = pos.iter().flat_map(|&(r, c)| [r, c]).collect();
        assert_eq!(pos_flat, arr_i32(&j, "expect_pos_ids"));
        let (idx, wts) = vision_bilinear(&grid, cfg.grid_per_side(), cfg.spatial_merge_size);
        assert_eq!(idx, arr_i32(&j, "expect_bi"));
        let exp_bw = arr(&j, "expect_bw");
        let md = wts
            .iter()
            .zip(&exp_bw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 1e-6,
            "qwen3-vl bilinear weights vs oracle: max abs diff {md}"
        );

        let Some(snapshot) = qwen3vl_snapshot_dir() else {
            eprintln!("skipping qwen3vl real-weight oracle: cached HF snapshot unavailable");
            crate::model_inference_device::record_model_inference_prerequisite_missing("required work unavailable in qwen3vl_oracle_matches_hf_reference; see preceding skip diagnostic");
            return;
        };
        let weights = qwen3vl_visual_weights(&snapshot);
        let model = Qwen35VisionModel::from_weights(&weights, "model.visual", cfg.clone()).unwrap();
        let pixel = Array::from_slice(&arr(&j, "pixel"), &[n, cfg.patch_in()]);
        let out = model.forward_with_deepstack(&pixel, &grid).unwrap();
        assert_eq!(out.pooler_output.shape(), &[4, 4096]);
        assert_eq!(out.deepstack_features.len(), 3);

        let got = out
            .pooler_output
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let exp = arr(&j, "expected_output");
        let (rel, max_abs, max_mag) = max_rel(&got, &exp);
        assert!(
            rel < 7e-3,
            "qwen3-vl pooled output vs HF: rel err {rel} (max|Δ| {max_abs}, max|exp| {max_mag})"
        );

        for (tap, feature) in out.deepstack_features.iter().enumerate() {
            assert_eq!(feature.shape(), &[4, 4096]);
            let got = feature
                .as_dtype(Dtype::Float32)
                .unwrap()
                .as_slice::<f32>()
                .to_vec();
            let exp = nested_arr(&j, "expected_deepstack", tap);
            let (rel, max_abs, max_mag) = max_rel(&got, &exp);
            assert!(
                rel < 7e-3,
                "qwen3-vl deepstack tap {tap} vs HF: rel err {rel} (max|Δ| {max_abs}, max|exp| {max_mag})"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::qwen35_vision::tests::qwen3vl_oracle_matches_hf_reference");
    }
}
