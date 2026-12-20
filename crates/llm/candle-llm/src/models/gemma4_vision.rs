//! Gemma 4 vision tower (`model.vision_tower.*`) and multimodal projector
//! (`model.embed_vision.*`) shared by dense Gemma 4 31B and MoE Gemma 4 26B-A4B (`SW-7407` /
//! `SW-F397` E2).
//!
//! Matches `transformers` (`Gemma4ImageProcessorPil`, `Gemma4VisionModel`,
//! `Gemma4MultimodalEmbedder`):
//!
//! 1. Aspect-ratio-preserving PIL bicubic resize to fit `max_patches = budget * k^2`
//!    (`k = pooling_kernel_size = 3`, target heights/widths multiples of `k * patch_size = 48`).
//! 2. Rescale `[0, 255] -> [0, 1]` (no mean/std normalization; patch embedder shifts
//!    `2.0 * (x - 0.5)` inside model code).
//! 3. Patchify `(Hp, Wp, P, P, 3) -> [Hp * Wp, P * P * 3]` with `(x, y)` patch coordinates.
//! 4. 2D axial RoPE over `(x, y)` coordinates, unscaled attention (`scale = 1.0`) routed through
//!    [`crate::primitives::attention::sdpa`], scaled `q_norm`/`k_norm`, **unscaled** `v_norm`, and
//!    4-norm sandwich encoder blocks with GeGLU MLP (`gelu_pytorch_tanh`).
//! 5. Spatial `k x k` average pooling in F32 scaled by `sqrt(vis_hidden_size)`, F32
//!    `(x - std_bias) * std_scale` standardization, unscaled RMSNorm pre-projection, and linear
//!    projection into decoder width.

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_layers::attention::{AttnMask, MASK_NEG};
use core_llm::gemma4::{
    Gemma4SpecialTokens, Gemma4VisionConfig as CoreVisionConfig, ImageSoftTokenBudget,
};
use core_llm::vision_preprocess::resize_bicubic_u8;
use core_llm::ImageRef;

use crate::error::{Error, Result};
use crate::primitives::attention::{repeat_kv, sdpa, EAGER_ATTN_QUERY_CHUNK_SIZE};
use crate::primitives::nn::{gelu, rms_norm, rms_norm_unscaled};
use crate::primitives::projection::Projection;
use crate::primitives::rope::apply_rope;
use crate::primitives::Weights;

/// Default per-frame soft-token budget for Gemma 4 video frames (`video_processor.max_soft_tokens`).
pub const DEFAULT_VIDEO_SOFT_TOKEN_BUDGET: usize = 70;

#[cfg(test)]
pub(crate) static GEMMA4_VISION_FORWARDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Compute the aspect-ratio-preserving resized image dimensions `(target_h, target_w)` matching
/// `transformers`' `get_aspect_ratio_preserving_size` for Gemma 4.
pub fn aspect_preserving_resize_dims(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(Error::Msg(format!(
            "gemma4_vision: image dimensions must be positive, got {height}x{width}"
        )));
    }
    if patch_size == 0 || pooling_kernel_size == 0 || max_patches == 0 {
        return Err(Error::Msg(format!(
            "gemma4_vision: invalid processor geometry patch={patch_size}, pool={pooling_kernel_size}, max_patches={max_patches}"
        )));
    }
    let side_mult = pooling_kernel_size * patch_size;
    let total_px = height
        .checked_mul(width)
        .ok_or_else(|| Error::Msg("gemma4_vision: input pixel count overflow".into()))?;
    let target_px = max_patches
        .checked_mul(patch_size * patch_size)
        .ok_or_else(|| Error::Msg("gemma4_vision: target pixel count overflow".into()))?;

    let factor = (target_px as f64 / total_px as f64).sqrt();
    let ideal_h = factor * height as f64;
    let ideal_w = factor * width as f64;

    let mut target_h = (ideal_h / side_mult as f64).floor() as usize * side_mult;
    let mut target_w = (ideal_w / side_mult as f64).floor() as usize * side_mult;

    if target_h == 0 && target_w == 0 {
        return Err(Error::Msg(format!(
            "gemma4_vision: image {height}x{width} is too small or extreme-aspect to fit max_patches={max_patches} at multiple {side_mult}"
        )));
    }

    let max_side_len = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if target_h == 0 {
        target_h = side_mult;
        target_w = ((width / height) * side_mult)
            .max(side_mult)
            .min(max_side_len);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = ((height / width) * side_mult)
            .max(side_mult)
            .min(max_side_len);
    }

    if target_h * target_w > target_px {
        return Err(Error::Msg(format!(
            "gemma4_vision: computed size {target_h}x{target_w} exceeds budget {target_px} px"
        )));
    }

    Ok((target_h, target_w))
}

/// CPU-preprocessed patch batch for a single image or video frame.
#[derive(Clone, Debug)]
pub struct Gemma4ProcessedImage {
    /// Flattened patches `[num_patches, patch_size * patch_size * 3]` in `[0.0, 1.0]` range.
    pub patches: Vec<f32>,
    /// Row-major `[x, y]` grid coordinates of length `num_patches` (`x in 0..wp`, `y in 0..hp`).
    pub position_ids: Vec<[i32; 2]>,
    /// Patch grid height (`target_h / patch_size`).
    pub grid_h: usize,
    /// Patch grid width (`target_w / patch_size`).
    pub grid_w: usize,
    /// Output soft token count after `k x k` spatial pooling (`(grid_h * grid_w) / k^2`).
    pub num_soft_tokens: usize,
}

/// Validate that `budget` is allowed by both [`ImageSoftTokenBudget`] and `vcfg`.
pub fn validate_soft_token_budget(
    budget: u32,
    vcfg: &CoreVisionConfig,
) -> Result<ImageSoftTokenBudget> {
    let b = ImageSoftTokenBudget::try_new(budget).map_err(|e| Error::Config(e.to_string()))?;
    if !vcfg.supports_budget(b) {
        return Err(Error::Config(format!(
            "gemma4_vision: budget {} exceeds vision position_embedding_size={}",
            b.as_usize(),
            vcfg.position_embedding_size
        )));
    }
    Ok(b)
}

/// Resize, rescale `[0, 1]`, and patchify an RGB8 image for the Gemma 4 vision tower.
pub fn preprocess_gemma4_image(
    image: &ImageRef,
    vcfg: &CoreVisionConfig,
    budget: usize,
) -> Result<Gemma4ProcessedImage> {
    let budget_u32 = u32::try_from(budget)
        .map_err(|_| Error::Msg(format!("gemma4_vision: invalid budget {budget}")))?;
    validate_soft_token_budget(budget_u32, vcfg)?;

    let width = image.width as usize;
    let height = image.height as usize;
    let patch_size = vcfg.patch_size;
    let pool_k = vcfg.pooling_kernel_size;
    if patch_size == 0 || pool_k == 0 {
        return Err(Error::Config(
            "gemma4_vision: patch_size and pooling_kernel_size must be non-zero".into(),
        ));
    }
    let expected = width * height * 3;
    if image.pixels.len() != expected {
        return Err(Error::Msg(format!(
            "gemma4_vision: expected {expected} RGB bytes for {width}x{height}, got {}",
            image.pixels.len()
        )));
    }

    let max_patches = budget * pool_k * pool_k;
    let (target_h, target_w) =
        aspect_preserving_resize_dims(height, width, patch_size, max_patches, pool_k)?;

    let resized: Vec<f32> = if target_h == height && target_w == width {
        image.pixels.iter().map(|&b| b as f32).collect()
    } else {
        resize_bicubic_u8(&image.pixels, height, width, target_h, target_w)
            .map_err(|e| Error::Msg(format!("gemma4_vision: bicubic resize failed: {e}")))?
    };

    let grid_h = target_h / patch_size;
    let grid_w = target_w / patch_size;
    let num_patches = grid_h * grid_w;
    let k2 = pool_k * pool_k;
    if !num_patches.is_multiple_of(k2) {
        return Err(Error::Msg(format!(
            "gemma4_vision: patch count {num_patches} ({grid_h}x{grid_w}) is not divisible by {k2}"
        )));
    }
    let num_soft_tokens = num_patches / k2;

    let scale = 1.0f32 / 255.0f32;
    let mut patches = Vec::with_capacity(num_patches * patch_size * patch_size * 3);
    let mut position_ids = Vec::with_capacity(num_patches);
    for py in 0..grid_h {
        for px in 0..grid_w {
            position_ids.push([px as i32, py as i32]);
            for dy in 0..patch_size {
                let y = py * patch_size + dy;
                for dx in 0..patch_size {
                    let x = px * patch_size + dx;
                    let idx = (y * target_w + x) * 3;
                    patches.push(resized[idx] * scale);
                    patches.push(resized[idx + 1] * scale);
                    patches.push(resized[idx + 2] * scale);
                }
            }
        }
    }

    Ok(Gemma4ProcessedImage {
        patches,
        position_ids,
        grid_h,
        grid_w,
        num_soft_tokens,
    })
}

/// Optional padded variant packing `Processed` frames or images up to `max_patches` (`0.0` pixels,
/// `(-1, -1)` positions) when batching different aspect ratios into one `[B, max_patches, D]` call.
fn pack_padded_batch(
    items: &[Gemma4ProcessedImage],
    patch_elems: usize,
    max_patches: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let b = items.len();
    let mut pixels = vec![0.0f32; b * max_patches * patch_elems];
    let mut pos_ids = vec![-1i64; b * max_patches * 2];
    for (bi, item) in items.iter().enumerate() {
        let n_p = item.position_ids.len();
        if n_p > max_patches {
            return Err(Error::Msg(format!(
                "gemma4_vision: item {bi} has {n_p} patches > max_patches={max_patches}"
            )));
        }
        let px_off = bi * max_patches * patch_elems;
        pixels[px_off..px_off + n_p * patch_elems].copy_from_slice(&item.patches);
        let pos_off = bi * max_patches * 2;
        for (pi, &[x, y]) in item.position_ids.iter().enumerate() {
            pos_ids[pos_off + pi * 2] = x as i64;
            pos_ids[pos_off + pi * 2 + 1] = y as i64;
        }
    }
    let pixel_values = Tensor::from_vec(pixels, (b, max_patches, patch_elems), device)?;
    let position_ids = Tensor::from_vec(pos_ids, (b, max_patches, 2), device)?;
    Ok((pixel_values, position_ids))
}

struct VisionAttn {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm: Tensor,
    k_norm: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
}

impl VisionAttn {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &CoreVisionConfig,
        dtype: DType,
    ) -> Result<Self> {
        let q = w.linear(&format!("{prefix}.q_proj.linear.weight"), dtype, None)?;
        let k = w.linear(&format!("{prefix}.k_proj.linear.weight"), dtype, None)?;
        let v = w.linear(&format!("{prefix}.v_proj.linear.weight"), dtype, None)?;
        let o = w.linear(&format!("{prefix}.o_proj.linear.weight"), dtype, None)?;
        let q_norm = w
            .require(&format!("{prefix}.q_norm.weight"))?
            .to_dtype(dtype)?;
        let k_norm = w
            .require(&format!("{prefix}.k_norm.weight"))?
            .to_dtype(dtype)?;
        Ok(Self {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads as usize,
            num_kv_heads: cfg.num_key_value_heads as usize,
            head_dim: cfg.head_dim as usize,
            eps: cfg.rms_norm_eps as f64,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        cos_x: &Tensor,
        sin_x: &Tensor,
        cos_y: &Tensor,
        sin_y: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq_len, _) = hidden.dims3()?;
        let hd = self.head_dim;

        let q = __model_proof_output!(self.q.forward(hidden))?.reshape((
            b,
            seq_len,
            self.num_heads,
            hd,
        ))?;
        let q = rms_norm(&q, &self.q_norm, self.eps)?;
        let q = apply_2d_axial_rope(&q, cos_x, sin_x, cos_y, sin_y)?.transpose(1, 2)?;

        let k = __model_proof_output!(self.k.forward(hidden))?.reshape((
            b,
            seq_len,
            self.num_kv_heads,
            hd,
        ))?;
        let k = rms_norm(&k, &self.k_norm, self.eps)?;
        let k = apply_2d_axial_rope(&k, cos_x, sin_x, cos_y, sin_y)?.transpose(1, 2)?;

        let v = __model_proof_output!(self.v.forward(hidden))?.reshape((
            b,
            seq_len,
            self.num_kv_heads,
            hd,
        ))?;
        // Value norm in Gemma 4 vision is unscaled (`with_scale=false`).
        let v = rms_norm_unscaled(&v, self.eps)?.transpose(1, 2)?;

        let groups = self.num_heads / self.num_kv_heads;
        let k = if groups > 1 {
            repeat_kv(&k, groups)?
        } else {
            k
        };
        let v = if groups > 1 {
            repeat_kv(&v, groups)?
        } else {
            v
        };

        // Gemma 4 vision uses explicit `scaling = 1.0` (q_norm & k_norm normalize magnitude) and
        // non-causal bidirectional attention across non-padding patches.
        let attn_mask = match pad_mask {
            Some(m) => AttnMask::Additive(m),
            None => AttnMask::None,
        };
        let attn = sdpa(&q, &k, &v, 1.0, None, attn_mask)?;
        let attn =
            attn.transpose(1, 2)?
                .contiguous()?
                .reshape((b, seq_len, self.num_heads * hd))?;
        __model_proof_output!(self.o.forward(&attn))
    }
}

/// Apply 2D axial RoPE by splitting `head_dim` into `(x, y)` halves and rotating each
/// independently with NeoX `rotate_half`.
fn apply_2d_axial_rope(
    x: &Tensor,
    cos_x: &Tensor,
    sin_x: &Tensor,
    cos_y: &Tensor,
    sin_y: &Tensor,
) -> Result<Tensor> {
    let hd = x.dim(3)?;
    let half = hd / 2;
    let x_part = x.narrow(3, 0, half)?;
    let y_part = x.narrow(3, half, half)?;
    let rx = apply_rope(&x_part, cos_x, sin_x, false)?;
    let ry = apply_rope(&y_part, cos_y, sin_y, false)?;
    Ok(Tensor::cat(&[&rx, &ry], 3)?)
}

struct VisionMlp {
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl VisionMlp {
    fn from_weights(w: &Weights, prefix: &str, dtype: DType) -> Result<Self> {
        Ok(Self {
            gate: w.linear(&format!("{prefix}.gate_proj.linear.weight"), dtype, None)?,
            up: w.linear(&format!("{prefix}.up_proj.linear.weight"), dtype, None)?,
            down: w.linear(&format!("{prefix}.down_proj.linear.weight"), dtype, None)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = __model_proof_output!(self.gate.forward(x))?;
        let g = gelu(&g)?;
        let u = __model_proof_output!(self.up.forward(x))?;
        __model_proof_output!(self.down.forward(&(g * u)?))
    }
}

struct VisionBlock {
    input_ln: Tensor,
    post_attn_ln: Tensor,
    pre_ff_ln: Tensor,
    post_ff_ln: Tensor,
    attn: VisionAttn,
    mlp: VisionMlp,
    eps: f64,
}

impl VisionBlock {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &CoreVisionConfig,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            input_ln: w
                .require(&format!("{prefix}.input_layernorm.weight"))?
                .to_dtype(dtype)?,
            post_attn_ln: w
                .require(&format!("{prefix}.post_attention_layernorm.weight"))?
                .to_dtype(dtype)?,
            pre_ff_ln: w
                .require(&format!("{prefix}.pre_feedforward_layernorm.weight"))?
                .to_dtype(dtype)?,
            post_ff_ln: w
                .require(&format!("{prefix}.post_feedforward_layernorm.weight"))?
                .to_dtype(dtype)?,
            attn: VisionAttn::from_weights(w, &format!("{prefix}.self_attn"), cfg, dtype)?,
            mlp: VisionMlp::from_weights(w, &format!("{prefix}.mlp"), dtype)?,
            eps: cfg.rms_norm_eps as f64,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos_x: &Tensor,
        sin_x: &Tensor,
        cos_y: &Tensor,
        sin_y: &Tensor,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = rms_norm(x, &self.input_ln, self.eps)?;
        let a = self
            .attn
            .forward(&h, cos_x, sin_x, cos_y, sin_y, pad_mask)?;
        let x = (x + rms_norm(&a, &self.post_attn_ln, self.eps)?)?;
        let f_in = rms_norm(&x, &self.pre_ff_ln, self.eps)?;
        let f_out = self.mlp.forward(&f_in)?;
        Ok((&x + rms_norm(&f_out, &self.post_ff_ln, self.eps)?)?)
    }
}

/// Gemma 4 ViT vision encoder (`model.vision_tower.*`) and multimodal projector
/// (`model.embed_vision.*`). Shared by Gemma 4 31B and 26B-A4B.
pub struct Gemma4VisionModel {
    cfg: CoreVisionConfig,
    tokens: Gemma4SpecialTokens,
    default_image_budget: usize,
    default_video_budget: usize,
    input_proj: Projection,
    /// `[2, position_embedding_size, vis_hidden]` stored in compute dtype.
    pos_table_x: Tensor,
    pos_table_y: Tensor,
    blocks: Vec<VisionBlock>,
    /// Stored in `F32` when `cfg.standardize` is enabled.
    std_bias: Option<Tensor>,
    std_scale: Option<Tensor>,
    embedding_projection: Projection,
    inv_freq: Vec<f32>,
    dtype: DType,
    device: Device,
}

/// Estimate transient workspace bytes for encoding one image or video frame with `max_patches`
/// patches through [`Gemma4VisionModel`].
///
/// Vision self-attention routes through [`crate::primitives::attention::sdpa`], which query-tiles
/// attention at [`EAGER_ATTN_QUERY_CHUNK_SIZE`] rows, so peak score/mask/softmax workspace is
/// `heads * min(max_patches, EAGER_ATTN_QUERY_CHUNK_SIZE) * max_patches * 3 * 4` bytes rather than
/// untiled quadratic `O(max_patches^2)`.
pub fn vision_workspace_bytes(cfg: &CoreVisionConfig, max_patches: usize) -> u64 {
    if max_patches == 0 {
        return 0;
    }
    let patches = max_patches as u64;
    let hidden = cfg.hidden_size.max(0) as u64;
    let heads = cfg.num_attention_heads.max(0) as u64;
    let tile_q = patches.min(EAGER_ATTN_QUERY_CHUNK_SIZE as u64);
    let activations = patches
        .saturating_mul(hidden)
        .saturating_mul(4)
        .saturating_mul(4);
    let attn_scores = heads
        .saturating_mul(tile_q)
        .saturating_mul(patches)
        .saturating_mul(4)
        .saturating_mul(3);
    activations.saturating_add(attn_scores)
}

/// The tower pads mixed frame geometries to the full budget, while identical patch counts
/// use just their common length. Admission and tensor packing must use this same decision.
fn frame_batch_pack_len(patches: impl IntoIterator<Item = usize>, max_patches: usize) -> usize {
    let mut patches = patches.into_iter();
    let Some(first) = patches.next() else {
        return 0;
    };
    if patches.all(|count| count == first) {
        first
    } else {
        max_patches
    }
}

/// Transient vision workspace for one full padded video batch, including its batch dimension.
pub(crate) fn video_batch_workspace_bytes(
    cfg: &CoreVisionConfig,
    patch_counts: &[usize],
    max_patches: usize,
) -> u64 {
    let pack_len = frame_batch_pack_len(patch_counts.iter().copied(), max_patches);
    vision_workspace_bytes(cfg, pack_len).saturating_mul(patch_counts.len() as u64)
}

impl Gemma4VisionModel {
    /// Load `model.vision_tower.*` and `model.embed_vision.*` from `weights`.
    pub fn from_weights(
        w: &Weights,
        cfg: CoreVisionConfig,
        tokens: Gemma4SpecialTokens,
        default_image_budget: Option<usize>,
        default_video_budget: Option<usize>,
        dtype: DType,
    ) -> Result<Self> {
        if cfg.head_dim <= 0 || cfg.head_dim % 4 != 0 {
            return Err(Error::Config(format!(
                "gemma4_vision: head_dim={} must be a positive multiple of 4 for 2D axial RoPE",
                cfg.head_dim
            )));
        }

        let input_proj = w.linear(
            "model.vision_tower.patch_embedder.input_proj.weight",
            dtype,
            None,
        )?;
        let pos_table = w
            .require("model.vision_tower.patch_embedder.position_embedding_table")?
            .to_dtype(dtype)?;
        let device = pos_table.device().clone();
        let pos_table_x = pos_table.i(0)?.contiguous()?;
        let pos_table_y = pos_table.i(1)?.contiguous()?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            blocks.push(VisionBlock::from_weights(
                w,
                &format!("model.vision_tower.encoder.layers.{i}"),
                &cfg,
                dtype,
            )?);
        }

        let (std_bias, std_scale) = if cfg.standardize {
            let b = w
                .require("model.vision_tower.std_bias")?
                .to_dtype(DType::F32)?
                .to_device(&device)?;
            let s = w
                .require("model.vision_tower.std_scale")?
                .to_dtype(DType::F32)?
                .to_device(&device)?;
            (Some(b), Some(s))
        } else {
            (None, None)
        };

        let embedding_projection = w.linear(
            "model.embed_vision.embedding_projection.weight",
            dtype,
            None,
        )?;

        let spatial_dim = (cfg.head_dim / 2) as usize;
        let half_spatial = spatial_dim / 2;
        let inv_freq: Vec<f32> = (0..half_spatial)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();

        let default_image_budget =
            default_image_budget.unwrap_or(cfg.default_output_length.as_usize());
        let default_video_budget = default_video_budget.unwrap_or(DEFAULT_VIDEO_SOFT_TOKEN_BUDGET);

        Ok(Self {
            cfg,
            tokens,
            default_image_budget,
            default_video_budget,
            input_proj,
            pos_table_x,
            pos_table_y,
            blocks,
            std_bias,
            std_scale,
            embedding_projection,
            inv_freq,
            dtype,
            device,
        })
    }

    pub fn config(&self) -> &CoreVisionConfig {
        &self.cfg
    }

    pub fn tokens(&self) -> &Gemma4SpecialTokens {
        &self.tokens
    }

    pub fn default_image_budget(&self) -> usize {
        self.default_image_budget
    }

    pub fn default_video_budget(&self) -> usize {
        self.default_video_budget
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Estimate transient vision workspace bytes for a single image with `max_patches` patches.
    /// Video admission uses `video_batch_workspace_bytes` for the padded batch.
    pub fn workspace_bytes_for_patches(&self, max_patches: usize) -> u64 {
        vision_workspace_bytes(&self.cfg, max_patches)
    }

    /// Estimate transient workspace bytes for encoding images/videos up to the largest supported
    /// soft-token budget.
    pub fn max_workspace_bytes(&self) -> u64 {
        let max_patches = self
            .cfg
            .supported_budgets()
            .last()
            .map_or(self.cfg.default_output_length.as_usize(), |b| b.as_usize())
            * self.cfg.pooling_kernel_size
            * self.cfg.pooling_kernel_size;
        self.workspace_bytes_for_patches(max_patches)
    }

    /// Run ONLY the vision tower (`patch_embedder` -> `encoder` -> `pooler` -> `standardize`) on
    /// normalized patch pixels `[B, L, P*P*3]` (`[0, 1]`) and `(x, y)` coordinates `[B, L, 2]`
    /// (with `(-1, -1)` marking padding patches). Returns `[total_soft_tokens, vis_hidden]`.
    pub fn forward_tower(&self, pixel_values: &Tensor, position_ids: &Tensor) -> Result<Tensor> {
        #[cfg(test)]
        GEMMA4_VISION_FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (b, seq_len, _) = pixel_values.dims3()?;
        let (pb, pl, p2) = position_ids.dims3()?;
        if pb != b || pl != seq_len || p2 != 2 {
            return Err(Error::Msg(format!(
                "gemma4_vision: position_ids shape [{pb}, {pl}, {p2}] does not match [{b}, {seq_len}, 2]"
            )));
        }

        let pos_flat = position_ids
            .to_device(&Device::Cpu)?
            .to_dtype(DType::I64)?
            .flatten_all()?
            .to_vec1::<i64>()?;

        let n_tokens = b * seq_len;
        let mut x_u32 = Vec::with_capacity(n_tokens);
        let mut y_u32 = Vec::with_capacity(n_tokens);
        let mut x_f32 = Vec::with_capacity(n_tokens);
        let mut y_f32 = Vec::with_capacity(n_tokens);
        let mut valid_f32: Vec<f32> = Vec::with_capacity(n_tokens);
        let mut is_pad = Vec::with_capacity(n_tokens);
        let mut has_padding = false;
        let mut max_x_per_batch = vec![0i64; b];
        let mut real_count_per_batch = vec![0usize; b];

        for bi in 0..b {
            for si in 0..seq_len {
                let idx = (bi * seq_len + si) * 2;
                let px = pos_flat[idx];
                let py = pos_flat[idx + 1];
                let pad = px < 0 || py < 0;
                if pad {
                    has_padding = true;
                    x_u32.push(0);
                    y_u32.push(0);
                    x_f32.push(0.0);
                    y_f32.push(0.0);
                    valid_f32.push(0.0);
                    is_pad.push(true);
                } else {
                    max_x_per_batch[bi] = max_x_per_batch[bi].max(px);
                    real_count_per_batch[bi] += 1;
                    x_u32.push(px as u32);
                    y_u32.push(py as u32);
                    x_f32.push(px as f32);
                    y_f32.push(py as f32);
                    valid_f32.push(1.0);
                    is_pad.push(false);
                }
            }
        }

        // 1. Patch embedder: scale [0, 1] -> [-1, 1] and add 2D position table.
        let px_scaled = ((pixel_values.to_device(&self.device)?.to_dtype(DType::F32)? - 0.5)?
            * 2.0)?
            .to_dtype(self.dtype)?;
        let mut hidden = __model_proof_output!(self.input_proj.forward(&px_scaled))?;

        let x_idx = Tensor::from_vec(x_u32, (n_tokens,), &self.device)?;
        let y_idx = Tensor::from_vec(y_u32, (n_tokens,), &self.device)?;
        let pe_x = self.pos_table_x.index_select(&x_idx, 0)?;
        let pe_y = self.pos_table_y.index_select(&y_idx, 0)?;
        let vis_hidden = self.cfg.hidden_size as usize;
        let mut pos_emb = (pe_x + pe_y)?.reshape((b, seq_len, vis_hidden))?;
        let valid_mask_tensor = if has_padding {
            let vm = Tensor::from_vec(valid_f32, (b, seq_len, 1), &self.device)?;
            let vm_dtype = vm.to_dtype(self.dtype)?;
            pos_emb = pos_emb.broadcast_mul(&vm_dtype)?;
            Some((vm, vm_dtype))
        } else {
            None
        };
        hidden = (hidden + pos_emb)?;

        // 2. 2D axial RoPE cos/sin tables [B, seq_len, spatial_dim].
        let (cos_x, sin_x) = self.build_axis_rope(&x_f32, b, seq_len)?;
        let (cos_y, sin_y) = self.build_axis_rope(&y_f32, b, seq_len)?;

        // Optional additive key mask [B, 1, 1, seq_len] when padding patches exist.
        let pad_mask = if has_padding {
            let mut m = Vec::with_capacity(n_tokens);
            for &pad in &is_pad {
                m.push(if pad { MASK_NEG } else { 0.0f32 });
            }
            Some(Tensor::from_vec(m, (b, 1, 1, seq_len), &self.device)?.to_dtype(self.dtype)?)
        } else {
            None
        };

        // 3. Encoder layers.
        for block in &self.blocks {
            hidden = block.forward(&hidden, &cos_x, &sin_x, &cos_y, &sin_y, pad_mask.as_ref())?;
        }

        // 4. Spatial average pooler in F32 + sqrt(hidden_size).
        let k = self.cfg.pooling_kernel_size;
        let k2 = k * k;
        if seq_len % k2 != 0 {
            return Err(Error::Msg(format!(
                "gemma4_vision: seq_len={seq_len} is not divisible by pooling_kernel_size^2={k2}"
            )));
        }
        let output_length = seq_len / k2;

        let mut hidden_f32 = hidden.to_dtype(DType::F32)?;
        if let Some((ref vm_f32, _)) = valid_mask_tensor {
            hidden_f32 = hidden_f32.broadcast_mul(vm_f32)?;
        }

        let mut pool_weights = vec![0.0f32; b * output_length * seq_len];
        let mut keep_soft_tokens = Vec::new();
        let inv_k2 = 1.0f32 / k2 as f32;
        for bi in 0..b {
            let max_x = max_x_per_batch[bi] + 1;
            let cols_soft = (max_x as usize / k).max(1);
            let mut slot_has_real = vec![false; output_length];
            for si in 0..seq_len {
                if is_pad[bi * seq_len + si] {
                    continue;
                }
                let idx = (bi * seq_len + si) * 2;
                let gx = pos_flat[idx] as usize / k;
                let gy = pos_flat[idx + 1] as usize / k;
                let bucket = gx + cols_soft * gy;
                if bucket >= output_length {
                    return Err(Error::Msg(format!(
                        "gemma4_vision: pool bucket {bucket} >= output_length={output_length}"
                    )));
                }
                slot_has_real[bucket] = true;
                pool_weights[bi * output_length * seq_len + bucket * seq_len + si] = inv_k2;
            }
            for (slot, &valid) in slot_has_real.iter().enumerate() {
                if valid {
                    keep_soft_tokens.push((bi * output_length + slot) as u32);
                }
            }
        }
        let w_pool = Tensor::from_vec(pool_weights, (b, output_length, seq_len), &self.device)?;
        let pooled_f32 = w_pool.matmul(&hidden_f32)?;
        let root_hidden = (self.cfg.hidden_size as f64).sqrt();
        let mut flat = (pooled_f32 * root_hidden)?.reshape((b * output_length, vis_hidden))?;

        if keep_soft_tokens.len() < b * output_length {
            let n_keep = keep_soft_tokens.len();
            let idx = Tensor::from_vec(keep_soft_tokens, (n_keep,), &self.device)?;
            flat = flat.index_select(&idx, 0)?;
        }

        // 5. Standardize in F32 then cast back to compute dtype.
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            flat = flat.broadcast_sub(bias)?.broadcast_mul(scale)?;
        }
        Ok(flat.to_dtype(self.dtype)?)
    }

    fn build_axis_rope(
        &self,
        coords: &[f32],
        b: usize,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let c = Tensor::from_vec(coords.to_vec(), (b, seq_len, 1), &self.device)?;
        let inv = Tensor::from_vec(self.inv_freq.clone(), (1, 1, half), &self.device)?;
        let freqs = c.broadcast_mul(&inv)?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;
        let cos = Tensor::cat(&[&cos, &cos], 2)?.to_dtype(self.dtype)?;
        let sin = Tensor::cat(&[&sin, &sin], 2)?.to_dtype(self.dtype)?;
        Ok((cos, sin))
    }

    /// Project tower outputs (`[num_soft_tokens, vis_hidden]`) into decoder width via unscaled
    /// `embedding_pre_projection_norm` and `embedding_projection`.
    pub fn project_features(&self, vision_output: &Tensor) -> Result<Tensor> {
        let normed = rms_norm_unscaled(vision_output, self.cfg.rms_norm_eps as f64)?;
        __model_proof_output!(self.embedding_projection.forward(&normed))
    }

    /// Encode a single preprocessed image and return `(vision_output, projected)`.
    pub fn encode_preprocessed_pair(
        &self,
        proc: &Gemma4ProcessedImage,
    ) -> Result<(Tensor, Tensor)> {
        let n_p = proc.position_ids.len();
        let patch_elems = self.cfg.patch_size * self.cfg.patch_size * 3;
        let (pv, pos) =
            pack_padded_batch(std::slice::from_ref(proc), patch_elems, n_p, &self.device)?;
        let vis = self.forward_tower(&pv, &pos)?;
        let proj = self.project_features(&vis)?;
        Ok((vis, proj))
    }

    /// Encode one [`ImageRef`] under `budget` (`None` -> checkpoint default image budget) and
    /// return `(projected_features, num_soft_tokens)`.
    pub fn encode_image(
        &self,
        image: &ImageRef,
        budget: Option<ImageSoftTokenBudget>,
    ) -> Result<(Tensor, usize)> {
        let b = budget
            .map(ImageSoftTokenBudget::as_usize)
            .unwrap_or(self.default_image_budget);
        let proc = preprocess_gemma4_image(image, &self.cfg, b)?;
        let n_soft = proc.num_soft_tokens;
        let (_vis, proj) = self.encode_preprocessed_pair(&proc)?;
        Ok((proj, n_soft))
    }

    /// Encode a batch of uniformly budgeted frames (e.g. a video's frames at
    /// [`Self::default_video_budget`]) in a single batched vision-tower call, returning
    /// `(projected_features [sum(N_soft_f), text_hidden], per_frame_soft_counts)`.
    pub fn encode_frames(
        &self,
        frames: &[ImageRef],
        frame_budget: Option<ImageSoftTokenBudget>,
    ) -> Result<(Tensor, Vec<usize>)> {
        if frames.is_empty() {
            return Err(Error::Msg(
                "gemma4_vision: video must carry at least one frame".into(),
            ));
        }
        let b = frame_budget
            .map(ImageSoftTokenBudget::as_usize)
            .unwrap_or(self.default_video_budget);
        let max_patches = b * self.cfg.pooling_kernel_size * self.cfg.pooling_kernel_size;
        let patch_elems = self.cfg.patch_size * self.cfg.patch_size * 3;

        let mut processed = Vec::with_capacity(frames.len());
        let mut counts = Vec::with_capacity(frames.len());
        for fr in frames {
            let p = preprocess_gemma4_image(fr, &self.cfg, b)?;
            counts.push(p.num_soft_tokens);
            processed.push(p);
        }
        let pack_len = frame_batch_pack_len(
            processed.iter().map(|item| item.position_ids.len()),
            max_patches,
        );
        let (pv, pos) = pack_padded_batch(&processed, patch_elems, pack_len, &self.device)?;
        let vis = self.forward_tower(&pv, &pos)?;
        let proj = self.project_features(&vis)?;
        Ok((proj, counts))
    }
}

/// Concatenate non-empty `[rows, text_hidden]` feature tensors into one `[total_rows, text_hidden]`
/// buffer along axis 0.
pub fn concat_projected(parts: &[Tensor]) -> Result<Tensor> {
    match parts {
        [] => Err(Error::Msg("gemma4_vision: empty feature list".into())),
        [one] => Ok(one.clone()),
        many => {
            let refs: Vec<&Tensor> = many.iter().collect();
            Ok(Tensor::cat(&refs, 0)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_vcfg() -> CoreVisionConfig {
        CoreVisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 8,
            patch_size: 16,
            pooling_kernel_size: 3,
            position_embedding_size: 10240,
            default_output_length: ImageSoftTokenBudget::B280,
            rms_norm_eps: 1e-6,
            rope_theta: 100.0,
            rope_type: core_llm::gemma4::Gemma4VisionRopeType::Axial,
            max_position_embeddings: 0,
            standardize: true,
        }
    }

    #[test]
    fn aspect_ratio_resize_matches_reference_geometries() {
        // vision_non_square: 160x240 at budget 70 -> max_patches=630 -> 288x480 -> 18x30 patches -> 60 soft tokens
        let (th, tw) = aspect_preserving_resize_dims(160, 240, 16, 70 * 9, 3).unwrap();
        assert_eq!((th, tw), (288, 480));
        assert_eq!((th / 16) * (tw / 16) / 9, 60);

        // vision_budget_alt: 160x240 at budget 140 -> max_patches=1260 -> 432x672 -> 27x42 patches -> 126 soft tokens
        let (th, tw) = aspect_preserving_resize_dims(160, 240, 16, 140 * 9, 3).unwrap();
        assert_eq!((th, tw), (432, 672));
        assert_eq!((th / 16) * (tw / 16) / 9, 126);

        // multi_image: 48x96 -> 240x528 -> 55 soft tokens; 84x48 -> 528x288 -> 66 soft tokens
        let (th0, tw0) = aspect_preserving_resize_dims(48, 96, 16, 70 * 9, 3).unwrap();
        assert_eq!((th0 / 16) * (tw0 / 16) / 9, 55);
        let (th1, tw1) = aspect_preserving_resize_dims(84, 48, 16, 70 * 9, 3).unwrap();
        assert_eq!((th1 / 16) * (tw1 / 16) / 9, 66);

        // video frame: 48x64 -> 336x432 -> 63 soft tokens
        let (thv, twv) = aspect_preserving_resize_dims(48, 64, 16, 70 * 9, 3).unwrap();
        assert_eq!((thv, twv), (336, 432));
        assert_eq!((thv / 16) * (twv / 16) / 9, 63);
    }

    #[test]
    fn budget_validation_accepts_all_reference_budgets_and_rejects_others() {
        let vcfg = tiny_vcfg();
        for &b in &[70u32, 140, 280, 560, 1120] {
            assert_eq!(
                validate_soft_token_budget(b, &vcfg).unwrap().as_usize(),
                b as usize
            );
        }
        assert!(validate_soft_token_budget(100, &vcfg).is_err());

        // Position table too small rejects 1120 (`1120 * 9 = 10080` max patches; 9000 < 10080).
        let mut small = vcfg;
        small.position_embedding_size = 9000;
        assert!(validate_soft_token_budget(560, &small).is_ok());
        assert!(validate_soft_token_budget(1120, &small).is_err());
    }

    #[test]
    fn preprocess_patch_grid_positions_are_row_major_xy() {
        let vcfg = tiny_vcfg();
        let img = ImageRef::new(48, 48, vec![128u8; 48 * 48 * 3]).unwrap();
        let proc = preprocess_gemma4_image(&img, &vcfg, 70).unwrap();
        assert_eq!(proc.grid_h * proc.grid_w, proc.position_ids.len());
        assert_eq!(proc.position_ids[0], [0, 0]);
        assert_eq!(proc.position_ids[1], [1, 0]);
        assert_eq!(proc.position_ids[proc.grid_w], [0, 1]);
        assert_eq!(
            proc.position_ids[proc.position_ids.len() - 1],
            [(proc.grid_w - 1) as i32, (proc.grid_h - 1) as i32]
        );
        // Constant pixel 128/255 should stay near 0.50196 throughout patches.
        assert!((proc.patches[0] - (128.0 / 255.0)).abs() < 1e-3);
    }

    #[test]
    fn video_batch_workspace_covers_every_padded_frame() {
        let cfg = tiny_vcfg();
        let budget = 90;
        assert_eq!(
            video_batch_workspace_bytes(&cfg, &[36], budget),
            vision_workspace_bytes(&cfg, 36)
        );
        assert_eq!(
            video_batch_workspace_bytes(&cfg, &[36, 36, 36], budget),
            3 * vision_workspace_bytes(&cfg, 36)
        );
        assert_eq!(
            video_batch_workspace_bytes(&cfg, &[18, 36, 45], budget),
            3 * vision_workspace_bytes(&cfg, budget)
        );
        assert_eq!(video_batch_workspace_bytes(&cfg, &[], budget), 0);
    }

    #[test]
    fn workspace_bytes_for_patches_scales_with_budget_and_uses_tiled_sdpa() {
        let raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../testdata/gemma4/google_31b_config.json"
        ))
        .unwrap();
        let vcfg = core_llm::gemma4::Gemma4Descriptor::from_json(&raw)
            .unwrap()
            .unwrap()
            .vision
            .unwrap();
        let k2 = vcfg.pooling_kernel_size * vcfg.pooling_kernel_size;
        assert_eq!(k2, 9);

        assert_eq!(vision_workspace_bytes(&vcfg, 0), 0);

        let b70 = vision_workspace_bytes(&vcfg, 70 * k2);
        let b560 = vision_workspace_bytes(&vcfg, 560 * k2);
        let b1120 = vision_workspace_bytes(&vcfg, 1120 * k2);
        assert!(0 < b70 && b70 < b560 && b560 < b1120);

        // 560-budget image (5040 patches) on 31B/26B ViT: tiled SDPA scores + F32 activations
        // stay well under 1.0 GiB (vs 6.06 GiB untiled over 10,080 patches before SW-7416).
        let gib = 1u64 << 30;
        assert!(
            b560 < gib,
            "560-budget vision workspace ({:.2} GiB) must stay well under 1.0 GiB",
            b560 as f64 / gib as f64
        );
        // Must still cover both F32 Q/K/V/MLP activations and tiled F32 SDPA score/mask/softmax.
        let patches = 5040u64;
        let expected_act = patches * (vcfg.hidden_size.max(0) as u64) * 4 * 4;
        let expected_sdpa = (vcfg.num_attention_heads.max(0) as u64)
            * patches.min(EAGER_ATTN_QUERY_CHUNK_SIZE as u64)
            * patches
            * 4
            * 3;
        assert_eq!(b560, expected_act + expected_sdpa);
    }
}
