//! Gemma 4 ViT vision tower (`model_type: "gemma4_vision"`) and multimodal embedder.
//!
//! Covers dense 31B and MoE 26B-A4B `Gemma4ForConditionalGeneration` checkpoints (both load their
//! vision weights from `model.vision_tower.*` and `model.embed_vision.*`). Kept separate from
//! [`super::gemma4_mm`], which serves only the encoder-free 12B `Gemma4Unified` path.
//!
//! Pipeline:
//! 1. **Host preprocessing** (`aspect_ratio_preserving_size` → PIL-exact bicubic resize → `1/255`
//!    rescale → HWC patchify `(Hp, Wp, P, P, C) -> (Hp*Wp, P*P*C)` + 2-D `(x, y)` `position_ids`).
//! 2. **Patch embedder** (`model.vision_tower.patch_embedder.*`): `2.0 * (pixel_values - 0.5)` into
//!    `[-1, 1]`, linear projection (`input_proj.weight`), and learned 2-D lookup table
//!    (`table[0][x] + table[1][y]`).
//! 3. **Vision encoder** (`model.vision_tower.encoder.layers.{i}.*`): `num_hidden_layers` sandwich
//!    pre/post-norm blocks with 2-D axial RoPE (applied per half-head on x and y after scaled `q`/`k`
//!    RMSNorm and unscaled `v` RMSNorm), bidirectional SDPA with `scaling = 1.0`, and GeGLU MLP.
//! 4. **Spatial pooler & standardize**: `k x k` average pool in `f32`, `sqrt(hidden_size)` scale in
//!    `f32`, optional `(hidden - std_bias) * std_scale` in `f32`, cast back to working dtype.
//! 5. **Projector** (`model.embed_vision.*`): scale-free `embedding_pre_projection_norm` followed by
//!    bias-free `embedding_projection` (`Linear(vis_hidden, text_hidden)`), with no extra
//!    `sqrt(text_hidden)` multiplier.

use core_llm::gemma4::{
    Gemma4Descriptor, Gemma4VisionConfig, Gemma4VisionRopeType, ImageSoftTokenBudget,
};
use core_llm::{ImageRef, VideoRef};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{
    add, arange, concatenate_axis, cos, maximum, multiply, r#where as where_cond, sin, split,
    subtract, zeros,
};
use mlx_rs::{Array, Dtype};

use crate::error::{Error, Result};
use crate::primitives::activation::{gelu_tanh, ActivationRole};
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::nn::{linear, rms_norm, rms_norm_unscaled};
use crate::primitives::rope::apply_rope;
use crate::primitives::Weights;

const DEFAULT_VISION_PREFIX: &str = "model.vision_tower";
const DEFAULT_EMBED_VISION_PREFIX: &str = "model.embed_vision";
/// Checkpointing stride across vision encoder blocks so 27-layer / high-budget passes stay
/// bounded instead of accumulating one giant lazy graph.
pub(crate) const ENCODER_CHECKPOINT_STRIDE: usize = 2;
/// Maximum number of uniform-size video frames encoded together in one ViT batch chunk.
pub(crate) const VIDEO_FRAME_CHUNK: usize = 4;

/// Special token ids driving Gemma 4 image and video placeholder expansion & bidirectional spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4VisionTokens {
    /// `<|image>` begin-of-image token id.
    pub boi_token_id: i32,
    /// `<|image|>` image soft-token placeholder id.
    pub image_token_id: i32,
    /// `<image|>` end-of-image token id.
    pub eoi_token_id: i32,
    /// `<|video|>` video soft-token placeholder id (`None` when the checkpoint omits it).
    pub video_token_id: Option<i32>,
}

impl Gemma4VisionTokens {
    /// Extract validated vision token ids from a parsed [`Gemma4Descriptor`].
    pub fn from_descriptor(desc: &Gemma4Descriptor) -> Result<Self> {
        let boi_token_id = desc.tokens.boi_token_id.ok_or_else(|| {
            Error::Config("gemma4 vision: config missing `boi_token_id`".to_string())
        })?;
        let image_token_id = desc.tokens.image_token_id.ok_or_else(|| {
            Error::Config("gemma4 vision: config missing `image_token_id`".to_string())
        })?;
        let eoi_token_id = desc.tokens.eoi_token_id.ok_or_else(|| {
            Error::Config("gemma4 vision: config missing `eoi_token_id`".to_string())
        })?;
        Ok(Self {
            boi_token_id,
            image_token_id,
            eoi_token_id,
            video_token_id: desc.tokens.video_token_id,
        })
    }
}

/// Output geometry for a preprocessed image under a [`ImageSoftTokenBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4VisionGeometry {
    /// Resized image height in pixels (multiple of `patch_size * pooling_kernel_size`).
    pub target_height: usize,
    /// Resized image width in pixels (multiple of `patch_size * pooling_kernel_size`).
    pub target_width: usize,
    /// Raw patch grid height (`target_height / patch_size`).
    pub patches_h: usize,
    /// Raw patch grid width (`target_width / patch_size`).
    pub patches_w: usize,
    /// Pooled soft-token grid height (`patches_h / pooling_kernel_size`).
    pub soft_h: usize,
    /// Pooled soft-token grid width (`patches_w / pooling_kernel_size`).
    pub soft_w: usize,
}

impl Gemma4VisionGeometry {
    /// Total valid patches (`patches_h * patches_w`).
    pub const fn num_patches(self) -> usize {
        self.patches_h * self.patches_w
    }

    /// Total pooled output soft tokens (`soft_h * soft_w`).
    pub const fn num_soft_tokens(self) -> usize {
        self.soft_h * self.soft_w
    }
}

/// Compute the aspect-ratio-preserving `(target_height, target_width)` for Gemma 4 vision,
/// matching `transformers.models.gemma4.image_processing_gemma4.get_aspect_ratio_preserving_size`.
pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(Error::Config(format!(
            "gemma4 vision: image dimensions must be non-zero, got {height}x{width}"
        )));
    }
    if patch_size == 0 || pooling_kernel_size == 0 || max_patches == 0 {
        return Err(Error::Config(format!(
            "gemma4 vision: invalid grid config patch_size={patch_size}, \
             pooling_kernel_size={pooling_kernel_size}, max_patches={max_patches}"
        )));
    }

    let k2 = pooling_kernel_size * pooling_kernel_size;
    if max_patches < k2 {
        return Err(Error::Config(format!(
            "gemma4 vision: max_patches ({max_patches}) must be at least pooling_kernel_size^2 ({k2})"
        )));
    }

    let total_px = (height as f64) * (width as f64);
    let target_px = (max_patches as f64) * ((patch_size * patch_size) as f64);
    let factor = (target_px / total_px).sqrt();
    let side_mult = pooling_kernel_size * patch_size;

    let mut target_height =
        ((factor * height as f64 / side_mult as f64).floor() as usize) * side_mult;
    let mut target_width =
        ((factor * width as f64 / side_mult as f64).floor() as usize) * side_mult;

    if target_height == 0 && target_width == 0 {
        return Err(Error::Config(format!(
            "gemma4 vision: image [{height}x{width}] cannot round cleanly with \
             pooling_kernel_size * patch_size = {side_mult}"
        )));
    }

    let max_side_length = (max_patches / k2) * side_mult;
    if target_height == 0 {
        target_height = side_mult;
        target_width = ((width / height) * side_mult).min(max_side_length);
    } else if target_width == 0 {
        target_width = side_mult;
        target_height = ((height / width) * side_mult).min(max_side_length);
    }

    if target_height == 0
        || target_width == 0
        || (target_height as u128) * (target_width as u128)
            > (max_patches as u128) * (patch_size as u128) * (patch_size as u128)
    {
        return Err(Error::Config(format!(
            "gemma4 vision: resized [{height}x{width}] -> [{target_height}x{target_width}] \
             exceeds {max_patches} patches at patch_size={patch_size}"
        )));
    }

    Ok((target_height, target_width))
}

/// Compute resized dimensions and soft-token counts for `width x height` under `budget`.
pub fn soft_token_geometry(
    width: usize,
    height: usize,
    vcfg: &Gemma4VisionConfig,
    budget: ImageSoftTokenBudget,
) -> Result<Gemma4VisionGeometry> {
    if !vcfg.supports_budget(budget) {
        return Err(Error::Config(format!(
            "gemma4 vision: soft-token budget {budget} requires {} patches, exceeding \
             position_embedding_size ({})",
            vcfg.max_patches_for(budget),
            vcfg.position_embedding_size
        )));
    }
    let max_patches = vcfg.max_patches_for(budget);
    let (target_height, target_width) = aspect_ratio_preserving_size(
        height,
        width,
        vcfg.patch_size,
        max_patches,
        vcfg.pooling_kernel_size,
    )?;
    let patches_h = target_height / vcfg.patch_size;
    let patches_w = target_width / vcfg.patch_size;
    let soft_h = patches_h / vcfg.pooling_kernel_size;
    let soft_w = patches_w / vcfg.pooling_kernel_size;
    Ok(Gemma4VisionGeometry {
        target_height,
        target_width,
        patches_h,
        patches_w,
        soft_h,
        soft_w,
    })
}

/// Host-preprocessed patches and 2-D `(x, y)` coordinates for one image or video frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4PreprocessedPatches {
    /// Unpadded valid patches `[num_patches, patch_size * patch_size * 3]` in `[0.0, 1.0]`
    /// (HWC within each patch: `((py * patch_size + px) * 3 + c)`).
    pub pixel_values: Vec<f32>,
    /// Unpadded `(x, y)` patch coordinates `[num_patches, 2]` in row-major patch order `y * wp + x`.
    pub position_ids: Vec<[i32; 2]>,
    /// Resized + pooled grid geometry.
    pub geometry: Gemma4VisionGeometry,
    /// Elements per patch (`patch_size * patch_size * 3`).
    pub patch_elems: usize,
}

impl Gemma4PreprocessedPatches {
    /// Lift into unpadded batch-1 MLX arrays `(pixel_values [1, N, patch_elems], position_ids [1, N, 2])`.
    pub fn to_unpadded_arrays(&self) -> (Array, Array) {
        let n = self.geometry.num_patches() as i32;
        let elems = self.patch_elems as i32;
        let px = Array::from_slice(&self.pixel_values, &[1, n, elems]);
        let flat_pos: Vec<i32> = self
            .position_ids
            .iter()
            .flat_map(|&[x, y]| [x, y])
            .collect();
        let pos = Array::from_slice(&flat_pos, &[1, n, 2]);
        (px, pos)
    }

    /// Lift into right-padded batch-1 MLX arrays `[1, max_patches, ...]` matching HF processor's
    /// `-1` position padding (`0.0` pixels and `[-1, -1]` positions for tail slots).
    pub fn to_padded_arrays(&self, max_patches: usize) -> Result<(Array, Array)> {
        let n = self.geometry.num_patches();
        if max_patches < n {
            return Err(Error::Config(format!(
                "gemma4 vision: max_patches ({max_patches}) < valid patches ({n})"
            )));
        }
        let mut px = vec![0.0f32; max_patches * self.patch_elems];
        px[..self.pixel_values.len()].copy_from_slice(&self.pixel_values);
        let mut pos = vec![-1i32; max_patches * 2];
        for (i, &[x, y]) in self.position_ids.iter().enumerate() {
            pos[2 * i] = x;
            pos[2 * i + 1] = y;
        }
        Ok((
            Array::from_slice(&px, &[1, max_patches as i32, self.patch_elems as i32]),
            Array::from_slice(&pos, &[1, max_patches as i32, 2]),
        ))
    }
}

/// Preprocess a raw RGB8 buffer (`width * height * 3`) into Gemma 4 vision patches for `budget`.
///
/// Mirrors `transformers.models.gemma4.image_processing_gemma4`:
/// aspect-ratio-preserving resize -> PIL bicubic resample -> `1/255` rescale ->
/// `(Hp, Wp, P, P, C)` HWC patchify -> row-major `(x, y)` coordinates.
pub fn preprocess_gemma4_image(
    pixels: &[u8],
    width: usize,
    height: usize,
    vcfg: &Gemma4VisionConfig,
    budget: ImageSoftTokenBudget,
) -> Result<Gemma4PreprocessedPatches> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::Config("gemma4 vision: image size overflow".to_string()))?;
    if pixels.len() != expected {
        return Err(Error::Config(format!(
            "gemma4 vision: {width}x{height} RGB needs {expected} bytes, got {}",
            pixels.len()
        )));
    }

    let geometry = soft_token_geometry(width, height, vcfg, budget)?;
    let resized: Vec<f32> = if geometry.target_height == height && geometry.target_width == width {
        pixels.iter().map(|&b| b as f32).collect()
    } else {
        crate::image::resize_bicubic_u8(
            pixels,
            height,
            width,
            geometry.target_height,
            geometry.target_width,
        )
        .map_err(|e| Error::Config(e.to_string()))?
    };

    let p = vcfg.patch_size;
    let patch_elems = p * p * 3;
    let n = geometry.num_patches();
    let mut patch_values = vec![0.0f32; n * patch_elems];
    let mut position_ids = Vec::with_capacity(n);
    const RESCALE: f32 = 1.0 / 255.0;

    for pr in 0..geometry.patches_h {
        for pc in 0..geometry.patches_w {
            let patch_idx = pr * geometry.patches_w + pc;
            let dst_base = patch_idx * patch_elems;
            position_ids.push([pc as i32, pr as i32]);
            for py in 0..p {
                let row = pr * p + py;
                let src_row_base = (row * geometry.target_width + pc * p) * 3;
                let dst_row_base = dst_base + py * p * 3;
                for px in 0..p {
                    let s = src_row_base + px * 3;
                    let d = dst_row_base + px * 3;
                    patch_values[d] = resized[s] * RESCALE;
                    patch_values[d + 1] = resized[s + 1] * RESCALE;
                    patch_values[d + 2] = resized[s + 2] * RESCALE;
                }
            }
        }
    }

    Ok(Gemma4PreprocessedPatches {
        pixel_values: patch_values,
        position_ids,
        geometry,
        patch_elems,
    })
}

#[derive(Debug)]
struct VisionAttention {
    q_proj_w: Array,
    k_proj_w: Array,
    v_proj_w: Array,
    o_proj_w: Array,
    q_norm_w: Array,
    k_norm_w: Array,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    eps: f32,
}

impl VisionAttention {
    fn load_raw(w: &Weights, prefix: &str, cfg: &Gemma4VisionConfig) -> Result<Self> {
        let q_proj_w = req_linear_raw(w, &format!("{prefix}.q_proj"))?;
        let k_proj_w = req_linear_raw(w, &format!("{prefix}.k_proj"))?;
        let v_proj_w = req_linear_raw(w, &format!("{prefix}.v_proj"))?;
        let o_proj_w = req_linear_raw(w, &format!("{prefix}.o_proj"))?;
        let q_norm_w = req_raw(w, &format!("{prefix}.q_norm.weight"))?;
        let k_norm_w = req_raw(w, &format!("{prefix}.k_norm.weight"))?;

        Ok(Self {
            q_proj_w,
            k_proj_w,
            v_proj_w,
            o_proj_w,
            q_norm_w,
            k_norm_w,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            eps: cfg.rms_norm_eps,
        })
    }

    fn cast_weights(&mut self, weight_dtype: Dtype) -> Result<()> {
        for arr in [
            &mut self.q_proj_w,
            &mut self.k_proj_w,
            &mut self.v_proj_w,
            &mut self.o_proj_w,
            &mut self.q_norm_w,
            &mut self.k_norm_w,
        ] {
            *arr = cast_if_needed(arr, weight_dtype)?;
        }
        Ok(())
    }

    fn push_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([
            &self.q_proj_w,
            &self.k_proj_w,
            &self.v_proj_w,
            &self.o_proj_w,
            &self.q_norm_w,
            &self.k_norm_w,
        ]);
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &Array,
        cos_x: &Array,
        sin_x: &Array,
        cos_y: &Array,
        sin_y: &Array,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let sh = hidden.shape();
        let (b, n) = (sh[0], sh[1]);

        let q = linear(hidden, &self.q_proj_w, None)?.reshape(&[
            b,
            n,
            self.num_heads,
            self.head_dim,
        ])?;
        let q = rms_norm(&q, &self.q_norm_w, self.eps)?;
        let q = apply_axial_rope(&q, cos_x, sin_x, cos_y, sin_y)?;
        let q = q.transpose_axes(&[0, 2, 1, 3])?;

        let k = linear(hidden, &self.k_proj_w, None)?.reshape(&[
            b,
            n,
            self.num_kv_heads,
            self.head_dim,
        ])?;
        let k = rms_norm(&k, &self.k_norm_w, self.eps)?;
        let k = apply_axial_rope(&k, cos_x, sin_x, cos_y, sin_y)?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;

        let v = linear(hidden, &self.v_proj_w, None)?.reshape(&[
            b,
            n,
            self.num_kv_heads,
            self.head_dim,
        ])?;
        let v = rms_norm_unscaled(&v, self.eps)?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        // Gemma 4 vision attention sets `scaling = 1.0` because `q_norm`/`k_norm` already normalize
        // per head.
        let attn = sdpa(&q, &k, &v, 1.0, mask)?;
        let attn =
            attn.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, n, self.num_heads * self.head_dim])?;
        linear(&attn, &self.o_proj_w, None)
    }
}

#[derive(Debug)]
struct VisionBlock {
    input_ln: Array,
    post_attn_ln: Array,
    pre_ffn_ln: Array,
    post_ffn_ln: Array,
    attn: VisionAttention,
    gate_proj_w: Array,
    up_proj_w: Array,
    down_proj_w: Array,
    eps: f32,
}

impl VisionBlock {
    fn load_raw(w: &Weights, prefix: &str, cfg: &Gemma4VisionConfig) -> Result<Self> {
        let input_ln = req_raw(w, &format!("{prefix}.input_layernorm.weight"))?;
        let post_attn_ln = req_raw(w, &format!("{prefix}.post_attention_layernorm.weight"))?;
        let pre_ffn_ln = req_raw(w, &format!("{prefix}.pre_feedforward_layernorm.weight"))?;
        let post_ffn_ln = req_raw(w, &format!("{prefix}.post_feedforward_layernorm.weight"))?;
        let attn = VisionAttention::load_raw(w, &format!("{prefix}.self_attn"), cfg)?;
        let gate_proj_w = req_linear_raw(w, &format!("{prefix}.mlp.gate_proj"))?;
        let up_proj_w = req_linear_raw(w, &format!("{prefix}.mlp.up_proj"))?;
        let down_proj_w = req_linear_raw(w, &format!("{prefix}.mlp.down_proj"))?;

        Ok(Self {
            input_ln,
            post_attn_ln,
            pre_ffn_ln,
            post_ffn_ln,
            attn,
            gate_proj_w,
            up_proj_w,
            down_proj_w,
            eps: cfg.rms_norm_eps,
        })
    }

    fn cast_weights(&mut self, weight_dtype: Dtype) -> Result<()> {
        for arr in [
            &mut self.input_ln,
            &mut self.post_attn_ln,
            &mut self.pre_ffn_ln,
            &mut self.post_ffn_ln,
            &mut self.gate_proj_w,
            &mut self.up_proj_w,
            &mut self.down_proj_w,
        ] {
            *arr = cast_if_needed(arr, weight_dtype)?;
        }
        self.attn.cast_weights(weight_dtype)
    }

    fn push_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([
            &self.input_ln,
            &self.post_attn_ln,
            &self.pre_ffn_ln,
            &self.post_ffn_ln,
            &self.gate_proj_w,
            &self.up_proj_w,
            &self.down_proj_w,
        ]);
        self.attn.push_arrays(out);
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Array,
        cos_x: &Array,
        sin_x: &Array,
        cos_y: &Array,
        sin_y: &Array,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let normed = rms_norm(x, &self.input_ln, self.eps)?;
        let attn = self
            .attn
            .forward(&normed, cos_x, sin_x, cos_y, sin_y, mask)?;
        let attn = rms_norm(&attn, &self.post_attn_ln, self.eps)?;
        let h = add(x, &attn)?;

        let pre_mlp = rms_norm(&h, &self.pre_ffn_ln, self.eps)?;
        let gate = linear(&pre_mlp, &self.gate_proj_w, None)?;
        let up = linear(&pre_mlp, &self.up_proj_w, None)?;
        let act = gelu_tanh(&gate, ActivationRole::VisionEncoder)?;
        let act = if act.dtype() != up.dtype() {
            act.as_dtype(up.dtype())?
        } else {
            act
        };
        let mlp = linear(&multiply(&act, &up)?, &self.down_proj_w, None)?;
        let mlp = rms_norm(&mlp, &self.post_ffn_ln, self.eps)?;
        Ok(add(&h, &mlp)?)
    }
}

/// Gemma 4 ViT vision encoder (`model.vision_tower.*`).
#[derive(Debug)]
pub struct Gemma4VisionModel {
    cfg: Gemma4VisionConfig,
    compute_dtype: Dtype,
    input_proj_w: Array,
    pos_emb_x: Array,
    pos_emb_y: Array,
    layers: Vec<VisionBlock>,
    std_bias_f32: Option<Array>,
    std_scale_f32: Option<Array>,
    inv_freq_f32: Array,
}

impl Gemma4VisionModel {
    /// Load from `model.vision_tower.*` in native `Bfloat16` weight/compute precision.
    pub fn from_weights(w: &Weights, cfg: Gemma4VisionConfig) -> Result<Self> {
        Self::from_weights_with_dtype(
            w,
            DEFAULT_VISION_PREFIX,
            cfg,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
        )
    }

    /// Load from `prefix` (`"model.vision_tower"`) with explicit `weight_dtype` and
    /// `compute_dtype` (e.g. `Dtype::Float32` for direct float32 parity checks).
    ///
    /// Reads all raw source handles first, checks coherence via
    /// [`Weights::verify_accessed_gpu_view`] (`sc-22414` / `sc-24245`), and only then schedules
    /// derived dtype casts, 2-D table slices, and eager materialization.
    pub fn from_weights_with_dtype(
        w: &Weights,
        prefix: &str,
        cfg: Gemma4VisionConfig,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
    ) -> Result<Self> {
        validate_vision_config(&cfg)?;

        let raw_input_proj = req_raw(w, &format!("{prefix}.patch_embedder.input_proj.weight"))?;
        let raw_table = req_raw(
            w,
            &format!("{prefix}.patch_embedder.position_embedding_table"),
        )?;
        let pos_sh = raw_table.shape();
        if pos_sh.len() != 3 || pos_sh[0] != 2 || pos_sh[2] != cfg.hidden_size {
            return Err(Error::Config(format!(
                "gemma4 vision: position_embedding_table shape {:?} does not match [2, *, {}]",
                pos_sh, cfg.hidden_size
            )));
        }

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(VisionBlock::load_raw(
                w,
                &format!("{prefix}.encoder.layers.{i}"),
                &cfg,
            )?);
        }

        let (raw_std_bias, raw_std_scale) = if cfg.standardize {
            (
                Some(req_raw(w, &format!("{prefix}.std_bias"))?),
                Some(req_raw(w, &format!("{prefix}.std_scale"))?),
            )
        } else {
            (None, None)
        };

        // Read & coherence-verify all lazy safetensors sources BEFORE any GPU casts or table slicing.
        w.verify_accessed_gpu_view()?;

        let input_proj_w = cast_if_needed(&raw_input_proj, weight_dtype)?;
        let table = cast_if_needed(&raw_table, weight_dtype)?;
        let pos_emb_x = table.try_index(0)?;
        let pos_emb_y = table.try_index(1)?;
        for block in &mut layers {
            block.cast_weights(weight_dtype)?;
        }
        let std_bias_f32 = raw_std_bias
            .as_ref()
            .map(|t| cast_if_needed(t, Dtype::Float32))
            .transpose()?;
        let std_scale_f32 = raw_std_scale
            .as_ref()
            .map(|t| cast_if_needed(t, Dtype::Float32))
            .transpose()?;

        let spatial_dim = cfg.head_dim / 2;
        let inv_freq_f32 = compute_axial_inv_freq(spatial_dim, cfg.rope_theta);

        let mut to_eval: Vec<&Array> = vec![&input_proj_w, &pos_emb_x, &pos_emb_y, &inv_freq_f32];
        if let (Some(b), Some(s)) = (&std_bias_f32, &std_scale_f32) {
            to_eval.push(b);
            to_eval.push(s);
        }
        for block in &layers {
            block.push_arrays(&mut to_eval);
        }
        MlxExecPolicy::new().materialize_all(to_eval)?;

        Ok(Self {
            cfg,
            compute_dtype,
            input_proj_w,
            pos_emb_x,
            pos_emb_y,
            layers,
            std_bias_f32,
            std_scale_f32,
            inv_freq_f32,
        })
    }

    /// Loaded configuration.
    pub fn config(&self) -> &Gemma4VisionConfig {
        &self.cfg
    }

    /// Encode unpadded `[batch, patches_h * patches_w, P*P*3]` patches with `(x, y)` coordinates
    /// `[batch_or_1, patches_h * patches_w, 2]`, returning `[batch, soft_h * soft_w, hidden_size]`.
    pub fn forward_unpadded(
        &self,
        pixel_values: &Array,
        position_ids: &Array,
        patches_h: usize,
        patches_w: usize,
    ) -> Result<Array> {
        let pv_sh = pixel_values.shape();
        if pv_sh.len() != 3 {
            return Err(Error::Msg(format!(
                "gemma4 vision: expected 3D pixel_values [B, N, D], got {pv_sh:?}"
            )));
        }
        let expected_n = (patches_h * patches_w) as i32;
        if pv_sh[1] != expected_n {
            return Err(Error::Msg(format!(
                "gemma4 vision: pixel_values patch count {} != {patches_h} * {patches_w}",
                pv_sh[1]
            )));
        }
        let k = self.cfg.pooling_kernel_size;
        if !patches_h.is_multiple_of(k) || !patches_w.is_multiple_of(k) {
            return Err(Error::Config(format!(
                "gemma4 vision: grid {patches_h}x{patches_w} is not divisible by pooling_kernel_size={k}"
            )));
        }

        let pos_emb = self.lookup_position_embeddings(position_ids, None)?;
        let hidden = self.patch_embed(pixel_values, &pos_emb)?;
        let (cos_x, sin_x, cos_y, sin_y) = self.axial_cos_sin(position_ids)?;
        let encoded = self.run_encoder(hidden, &cos_x, &sin_x, &cos_y, &sin_y, AttnMask::None)?;

        let b = pv_sh[0];
        let soft_h = patches_h / k;
        let soft_w = patches_w / k;
        let pooled = if k == 1 {
            encoded.as_dtype(Dtype::Float32)?
        } else {
            encoded
                .reshape(&[
                    b,
                    soft_h as i32,
                    k as i32,
                    soft_w as i32,
                    k as i32,
                    self.cfg.hidden_size,
                ])?
                .transpose_axes(&[0, 1, 3, 2, 4, 5])?
                .reshape(&[
                    b,
                    (soft_h * soft_w) as i32,
                    (k * k) as i32,
                    self.cfg.hidden_size,
                ])?
                .as_dtype(Dtype::Float32)?
                .mean_axis(2, false)?
        };
        let scale = Array::from_f32((self.cfg.hidden_size as f32).sqrt());
        let scaled = multiply(&pooled, &scale)?;
        self.standardize_and_cast(&scaled)
    }

    /// Encode right-padded `[1, max_patches, P*P*3]` patches with `[-1, -1]` padding sentinel
    /// positions (`output_length = max_patches / k^2`), stripping padded output rows to match
    /// `transformers.Gemma4VisionModel.forward` -> `[valid_soft_tokens, hidden_size]`.
    pub fn forward_padded_single(
        &self,
        pixel_values: &Array,
        position_ids: &Array,
        output_length: usize,
    ) -> Result<Array> {
        let pv_sh = pixel_values.shape();
        if pv_sh.len() != 3 || pv_sh[0] != 1 {
            return Err(Error::Msg(format!(
                "gemma4 vision: forward_padded_single expects [1, N, D], got {pv_sh:?}"
            )));
        }
        let max_patches = pv_sh[1] as usize;
        let k = self.cfg.pooling_kernel_size;
        let k2 = k * k;
        if output_length == 0 || output_length * k2 != max_patches {
            return Err(Error::Config(format!(
                "gemma4 vision: padded patches {max_patches} != output_length ({output_length}) * {k2}"
            )));
        }

        let x = position_ids.try_index((.., .., 0))?;
        let y = position_ids.try_index((.., .., 1))?;
        let pad_x = x.lt(Array::from_int(0))?;
        let pad_y = y.lt(Array::from_int(0))?;
        let padding_pos = pad_x.logical_or(&pad_y)?; // [1, max_patches] bool

        let pos_emb = self.lookup_position_embeddings(position_ids, Some(&padding_pos))?;
        let hidden = self.patch_embed(pixel_values, &pos_emb)?;

        let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(self.compute_dtype)?;
        let zero = Array::from_f32(0.0).as_dtype(self.compute_dtype)?;
        let pad_mask =
            where_cond(&padding_pos, &neg_inf, &zero)?.reshape(&[1, 1, 1, max_patches as i32])?;

        let (cos_x, sin_x, cos_y, sin_y) = self.axial_cos_sin(position_ids)?;
        let encoded = self.run_encoder(
            hidden,
            &cos_x,
            &sin_x,
            &cos_y,
            &sin_y,
            AttnMask::Additive(&pad_mask),
        )?;

        let zero_hidden = zeros::<f32>(&[1, max_patches as i32, self.cfg.hidden_size])?
            .as_dtype(encoded.dtype())?;
        let pad_exp = padding_pos.expand_dims(2)?;
        let encoded = where_cond(&pad_exp, &zero_hidden, &encoded)?;

        let x_clamped = maximum(&x, Array::from_int(0))?;
        let y_clamped = maximum(&y, Array::from_int(0))?;
        let max_x_p1 = add(&x_clamped.max_axis(1, true)?, Array::from_int(1))?;
        let kx = x_clamped.floor_divide(Array::from_int(k as i32))?;
        let ky = y_clamped.floor_divide(Array::from_int(k as i32))?;
        let max_kx = max_x_p1.floor_divide(Array::from_int(k as i32))?;
        let kernel_idx = add(&kx, &multiply(&max_kx, &ky)?)?; // [1, max_patches]

        let idx_range =
            arange::<_, i32>(0, output_length as i32, 1)?.reshape(&[1, 1, output_length as i32])?;
        let one_hot = kernel_idx
            .expand_dims(2)?
            .eq(&idx_range)?
            .as_dtype(Dtype::Float32)?; // [1, max_patches, output_length]
        let weights = multiply(&one_hot, Array::from_f32(1.0 / (k2 as f32)))?;
        let pooled = mlx_rs::ops::matmul(
            &weights.transpose_axes(&[0, 2, 1])?,
            &encoded.as_dtype(Dtype::Float32)?,
        )?; // [1, output_length, hidden]

        let sum_w = weights
            .sum_axis(1, false)?
            .reshape(&[output_length as i32])?;
        let scale = Array::from_f32((self.cfg.hidden_size as f32).sqrt());
        let scaled = self.standardize_and_cast(&multiply(&pooled, &scale)?)?;
        let scaled = scaled.reshape(&[output_length as i32, self.cfg.hidden_size])?;

        MlxExecPolicy::new().materialize(&sum_w)?;
        let valid_indices: Vec<i32> = sum_w
            .as_slice::<f32>()
            .iter()
            .enumerate()
            .filter_map(|(i, &w_sum)| (w_sum > 0.0).then_some(i as i32))
            .collect();
        let take_idx = Array::from_slice(&valid_indices, &[valid_indices.len() as i32]);
        Ok(scaled.take_axis(&take_idx, 0)?)
    }

    fn patch_embed(&self, pixel_values: &Array, pos_emb: &Array) -> Result<Array> {
        let shifted = subtract(pixel_values, Array::from_f32(0.5))?;
        let scaled = multiply(&shifted, Array::from_f32(2.0))?;
        let px = if scaled.dtype() != self.input_proj_w.dtype() {
            scaled.as_dtype(self.input_proj_w.dtype())?
        } else {
            scaled
        };
        let hidden = linear(&px, &self.input_proj_w, None)?;
        let hidden = if hidden.dtype() != self.compute_dtype {
            hidden.as_dtype(self.compute_dtype)?
        } else {
            hidden
        };
        Ok(add(&hidden, pos_emb)?)
    }

    fn lookup_position_embeddings(
        &self,
        position_ids: &Array,
        padding: Option<&Array>,
    ) -> Result<Array> {
        let pos_sh = position_ids.shape();
        if pos_sh.len() != 3 || pos_sh[2] != 2 {
            return Err(Error::Msg(format!(
                "gemma4 vision: expected position_ids [B, N, 2], got {pos_sh:?}"
            )));
        }
        let (b, n) = (pos_sh[0], pos_sh[1]);
        let hidden = self.cfg.hidden_size;

        let x = maximum(&position_ids.try_index((.., .., 0))?, Array::from_int(0))?;
        let y = maximum(&position_ids.try_index((.., .., 1))?, Array::from_int(0))?;
        let x_emb = self
            .pos_emb_x
            .take_axis(&x.reshape(&[-1])?, 0)?
            .reshape(&[b, n, hidden])?;
        let y_emb = self
            .pos_emb_y
            .take_axis(&y.reshape(&[-1])?, 0)?
            .reshape(&[b, n, hidden])?;
        let mut emb = add(&x_emb, &y_emb)?;
        if emb.dtype() != self.compute_dtype {
            emb = emb.as_dtype(self.compute_dtype)?;
        }
        if let Some(pad) = padding {
            let zero = zeros::<f32>(&[b, n, hidden])?.as_dtype(emb.dtype())?;
            emb = where_cond(&pad.expand_dims(2)?, &zero, &emb)?;
        }
        Ok(emb)
    }

    fn axial_cos_sin(&self, position_ids: &Array) -> Result<(Array, Array, Array, Array)> {
        let x = maximum(&position_ids.try_index((.., .., 0))?, Array::from_int(0))?
            .as_dtype(Dtype::Float32)?
            .expand_dims(2)?;
        let y = maximum(&position_ids.try_index((.., .., 1))?, Array::from_int(0))?
            .as_dtype(Dtype::Float32)?
            .expand_dims(2)?;
        let freq = self.inv_freq_f32.reshape(&[1, 1, -1])?;
        let angles_x = multiply(&x, &freq)?;
        let angles_y = multiply(&y, &freq)?;

        let cx = cos(&angles_x)?;
        let sx = sin(&angles_x)?;
        let cy = cos(&angles_y)?;
        let sy = sin(&angles_y)?;

        let cos_x = concatenate_axis(&[&cx, &cx], -1)?.as_dtype(self.compute_dtype)?;
        let sin_x = concatenate_axis(&[&sx, &sx], -1)?.as_dtype(self.compute_dtype)?;
        let cos_y = concatenate_axis(&[&cy, &cy], -1)?.as_dtype(self.compute_dtype)?;
        let sin_y = concatenate_axis(&[&sy, &sy], -1)?.as_dtype(self.compute_dtype)?;
        Ok((cos_x, sin_x, cos_y, sin_y))
    }

    fn run_encoder(
        &self,
        mut h: Array,
        cos_x: &Array,
        sin_x: &Array,
        cos_y: &Array,
        sin_y: &Array,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let policy = MlxExecPolicy::new();
        for (idx, block) in self.layers.iter().enumerate() {
            h = block.forward(&h, cos_x, sin_x, cos_y, sin_y, mask)?;
            if (idx + 1).is_multiple_of(ENCODER_CHECKPOINT_STRIDE) && idx + 1 < self.layers.len() {
                policy.materialize(&h)?;
            }
        }
        Ok(h)
    }

    fn standardize_and_cast(&self, h_f32: &Array) -> Result<Array> {
        let standardized = match (&self.std_bias_f32, &self.std_scale_f32) {
            (Some(bias), Some(scale)) => multiply(&subtract(h_f32, bias)?, scale)?,
            _ => h_f32.clone(),
        };
        if standardized.dtype() != self.compute_dtype {
            Ok(standardized.as_dtype(self.compute_dtype)?)
        } else {
            Ok(standardized)
        }
    }
}

/// Multimodal projector mapping vision tower outputs into decoder hidden width
/// (`model.embed_vision.*`).
#[derive(Debug)]
pub struct Gemma4VisionEmbedder {
    projection_w: Array,
    eps: f32,
}

impl Gemma4VisionEmbedder {
    /// Load from `model.embed_vision.*` in `Bfloat16`.
    pub fn from_weights(
        w: &Weights,
        vcfg: &Gemma4VisionConfig,
        text_hidden_size: i32,
    ) -> Result<Self> {
        Self::from_weights_with_dtype(
            w,
            DEFAULT_EMBED_VISION_PREFIX,
            vcfg,
            text_hidden_size,
            Dtype::Bfloat16,
        )
    }

    /// Load from `prefix` (`"model.embed_vision"`) with explicit `weight_dtype`.
    ///
    /// Reads raw source tensor and checks coherence via [`Weights::verify_accessed_gpu_view`]
    /// before casting and materializing the derived array.
    pub fn from_weights_with_dtype(
        w: &Weights,
        prefix: &str,
        vcfg: &Gemma4VisionConfig,
        text_hidden_size: i32,
        weight_dtype: Dtype,
    ) -> Result<Self> {
        let key = format!("{prefix}.embedding_projection.weight");
        let raw_proj_w = req_raw(w, &key)?;
        let sh = raw_proj_w.shape();
        if sh != [text_hidden_size, vcfg.hidden_size] {
            return Err(Error::Config(format!(
                "gemma4 embed_vision: `{key}` shape {:?} does not match [{text_hidden_size}, {}]",
                sh, vcfg.hidden_size
            )));
        }
        w.verify_accessed_gpu_view()?;
        let projection_w = cast_if_needed(&raw_proj_w, weight_dtype)?;
        MlxExecPolicy::new().materialize(&projection_w)?;
        Ok(Self {
            projection_w,
            eps: vcfg.rms_norm_eps,
        })
    }

    /// Apply scale-free pre-projection RMSNorm followed by `embedding_projection`.
    pub fn forward(&self, vision_features: &Array) -> Result<Array> {
        let normed = rms_norm_unscaled(vision_features, self.eps)?;
        let x = if normed.dtype() != self.projection_w.dtype() {
            normed.as_dtype(self.projection_w.dtype())?
        } else {
            normed
        };
        linear(&x, &self.projection_w, None)
    }
}

/// Complete Gemma 4 vision tower + projector + token metadata loaded from one snapshot.
#[derive(Debug)]
pub struct Gemma4VisionTower {
    pub vision: Gemma4VisionModel,
    pub embed: Gemma4VisionEmbedder,
    pub tokens: Gemma4VisionTokens,
}

impl Gemma4VisionTower {
    /// True iff `w` contains both the ViT patch embedder and the vision-to-decoder projection.
    pub fn has_weights(w: &Weights) -> bool {
        w.contains("model.vision_tower.patch_embedder.input_proj.weight")
            && w.contains("model.embed_vision.embedding_projection.weight")
    }

    /// Load `vision_tower` + `embed_vision` from `w` if `has_weights(w)` and `desc.vision` is
    /// present; returns `Ok(None)` cleanly when weights are absent (preserving capability gating).
    pub fn try_from_weights(
        w: &Weights,
        desc: &Gemma4Descriptor,
        weight_dtype: Dtype,
        compute_dtype: Dtype,
    ) -> Result<Option<Self>> {
        let Some(vcfg) = desc.vision.as_ref() else {
            return Ok(None);
        };
        if !Self::has_weights(w) {
            return Ok(None);
        }
        let tokens = Gemma4VisionTokens::from_descriptor(desc)?;
        let vision = Gemma4VisionModel::from_weights_with_dtype(
            w,
            DEFAULT_VISION_PREFIX,
            vcfg.clone(),
            weight_dtype,
            compute_dtype,
        )?;
        let embed = Gemma4VisionEmbedder::from_weights_with_dtype(
            w,
            DEFAULT_EMBED_VISION_PREFIX,
            vcfg,
            desc.decoder.hidden_size,
            weight_dtype,
        )?;
        Ok(Some(Self {
            vision,
            embed,
            tokens,
        }))
    }

    /// Encode and project one RGB image under `budget` -> `(features [n_soft, text_hidden], n_soft)`.
    pub fn encode_image(
        &self,
        img: &ImageRef,
        budget: ImageSoftTokenBudget,
    ) -> Result<(Array, usize)> {
        let prep = preprocess_gemma4_image(
            &img.pixels,
            img.width as usize,
            img.height as usize,
            self.vision.config(),
            budget,
        )?;
        let (pv, pos) = prep.to_unpadded_arrays();
        let vis = self.vision.forward_unpadded(
            &pv,
            &pos,
            prep.geometry.patches_h,
            prep.geometry.patches_w,
        )?;
        let proj = self.embed.forward(&vis)?;
        let n_soft = prep.geometry.num_soft_tokens();
        let text_hidden = proj.shape()[2];
        Ok((proj.reshape(&[n_soft as i32, text_hidden])?, n_soft))
    }

    /// Encode and project a sampled video's frames under `budget`, returning
    /// `(features [num_frames * n_soft_per_frame, text_hidden], n_soft_per_frame)`.
    ///
    /// Uniform-dimension frames run in a single batched vision pass; varying-dimension frames fall
    /// back per frame seamlessly.
    pub fn encode_video(
        &self,
        video: &VideoRef,
        budget: ImageSoftTokenBudget,
    ) -> Result<(Array, usize)> {
        if video.frames.is_empty() {
            return Err(Error::Config(
                "gemma4 vision: empty video frames".to_string(),
            ));
        }
        let first = &video.frames[0];
        let same_size = video
            .frames
            .iter()
            .all(|f| f.width == first.width && f.height == first.height);

        if same_size {
            let vcfg = self.vision.config();
            let first_prep = preprocess_gemma4_image(
                &first.pixels,
                first.width as usize,
                first.height as usize,
                vcfg,
                budget,
            )?;
            let n_patches = first_prep.geometry.num_patches();
            let patch_elems = first_prep.patch_elems;
            let n_soft = first_prep.geometry.num_soft_tokens();
            let flat_pos: Vec<i32> = first_prep
                .position_ids
                .iter()
                .flat_map(|&[x, y]| [x, y])
                .collect();
            let pos = Array::from_slice(&flat_pos, &[1, n_patches as i32, 2]);
            let policy = MlxExecPolicy::new();
            let multi_chunk = video.frames.len() > VIDEO_FRAME_CHUNK;
            let mut chunks_out = Vec::with_capacity(video.frames.len().div_ceil(VIDEO_FRAME_CHUNK));

            for (chunk_idx, chunk) in video.frames.chunks(VIDEO_FRAME_CHUNK).enumerate() {
                let chunk_len = chunk.len();
                let mut chunk_pv = Vec::with_capacity(chunk_len * n_patches * patch_elems);
                if chunk_idx == 0 {
                    chunk_pv.extend_from_slice(&first_prep.pixel_values);
                }
                let start = usize::from(chunk_idx == 0);
                for frame in &chunk[start..] {
                    let prep = preprocess_gemma4_image(
                        &frame.pixels,
                        frame.width as usize,
                        frame.height as usize,
                        vcfg,
                        budget,
                    )?;
                    chunk_pv.extend_from_slice(&prep.pixel_values);
                }
                let pv = Array::from_slice(
                    &chunk_pv,
                    &[chunk_len as i32, n_patches as i32, patch_elems as i32],
                );
                let vis = self.vision.forward_unpadded(
                    &pv,
                    &pos,
                    first_prep.geometry.patches_h,
                    first_prep.geometry.patches_w,
                )?;
                let proj = self.embed.forward(&vis)?;
                let text_hidden = proj.shape()[2];
                let flat = proj.reshape(&[(chunk_len * n_soft) as i32, text_hidden])?;
                if multi_chunk {
                    // Materialize each bounded chunk before starting the next so peak transient
                    // ViT memory on 16-32 frame videos never scales across all chunks at once.
                    policy.materialize(&flat)?;
                }
                chunks_out.push(flat);
            }

            if chunks_out.len() == 1 {
                Ok((chunks_out.pop().unwrap(), n_soft))
            } else {
                let refs: Vec<&Array> = chunks_out.iter().collect();
                Ok((concatenate_axis(&refs, 0)?, n_soft))
            }
        } else {
            let mut per_frame = Vec::with_capacity(video.frames.len());
            let mut count0 = None;
            for frame in &video.frames {
                let (feat, cnt) = self.encode_image(frame, budget)?;
                match count0 {
                    Some(prev) if prev != cnt => {
                        return Err(Error::Config(format!(
                            "gemma4 vision: video frames yielded differing soft-token counts ({prev} vs {cnt})"
                        )));
                    }
                    None => count0 = Some(cnt),
                    _ => {}
                }
                per_frame.push(feat);
            }
            let refs: Vec<&Array> = per_frame.iter().collect();
            Ok((concatenate_axis(&refs, 0)?, count0.unwrap_or(0)))
        }
    }
}

fn validate_vision_config(cfg: &Gemma4VisionConfig) -> Result<()> {
    match cfg.rope_type {
        Gemma4VisionRopeType::Default | Gemma4VisionRopeType::Axial => {}
    }
    if cfg.patch_size == 0 || cfg.pooling_kernel_size == 0 {
        return Err(Error::Config(
            "gemma4 vision: patch_size and pooling_kernel_size must be > 0".to_string(),
        ));
    }
    if cfg.head_dim <= 0 || cfg.head_dim % 4 != 0 {
        return Err(Error::Config(format!(
            "gemma4 vision: head_dim ({}) must be a positive multiple of 4 for 2-D axial RoPE",
            cfg.head_dim
        )));
    }
    if cfg.num_attention_heads <= 0
        || cfg.num_key_value_heads <= 0
        || cfg.num_attention_heads % cfg.num_key_value_heads != 0
    {
        return Err(Error::Config(format!(
            "gemma4 vision: invalid GQA heads {}/{}",
            cfg.num_attention_heads, cfg.num_key_value_heads
        )));
    }
    Ok(())
}

fn compute_axial_inv_freq(spatial_dim: i32, theta: f32) -> Array {
    let half = (spatial_dim / 2) as usize;
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / theta.powf((i * 2) as f32 / spatial_dim as f32))
        .collect();
    Array::from_slice(&freqs, &[half as i32])
}

fn apply_axial_rope(
    x: &Array,
    cos_x: &Array,
    sin_x: &Array,
    cos_y: &Array,
    sin_y: &Array,
) -> Result<Array> {
    let parts = split(x, 2, 3)?;
    let rx = apply_rope(&parts[0], cos_x, sin_x, false)?;
    let ry = apply_rope(&parts[1], cos_y, sin_y, false)?;
    Ok(concatenate_axis(&[&rx, &ry], 3)?)
}

fn req_raw(w: &Weights, key: &str) -> Result<Array> {
    Ok(w.require(key)?.clone())
}

fn req_linear_raw(w: &Weights, base: &str) -> Result<Array> {
    let clipped = format!("{base}.linear.weight");
    if w.contains(&clipped) {
        req_raw(w, &clipped)
    } else {
        req_raw(w, &format!("{base}.weight"))
    }
}

fn cast_if_needed(t: &Array, dtype: Dtype) -> Result<Array> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        Ok(t.as_dtype(dtype)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tiny_31b_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/gemma4/tiny_31b")
    }

    fn tiny_31b_ref_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../testdata/gemma4/tiny_31b_reference.safetensors")
    }

    fn tiny_31b_meta_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/gemma4/tiny_31b_meta.json")
    }

    fn tiny_31b_desc() -> Gemma4Descriptor {
        let raw = std::fs::read_to_string(tiny_31b_dir().join("config.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        Gemma4Descriptor::from_json(&v)
            .unwrap()
            .expect("tiny_31b must parse as Gemma4Descriptor")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(
            a.len(),
            b.len(),
            "length mismatch: {} vs {}",
            a.len(),
            b.len()
        );
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn array_to_f32_vec(a: &Array) -> Vec<f32> {
        let f = if a.dtype() == Dtype::Float32 {
            a.clone()
        } else {
            a.as_dtype(Dtype::Float32).unwrap()
        };
        MlxExecPolicy::new().materialize(&f).unwrap();
        f.as_slice::<f32>().to_vec()
    }

    #[test]
    fn aspect_ratio_preserving_size_handles_all_budgets_and_edge_cases() {
        let desc = tiny_31b_desc();
        let vcfg = desc.vision.as_ref().unwrap();

        // tiny_31b fixture shapes against tiny_31b_meta.json
        for ((w, h, budget), (exp_h, exp_w, exp_soft)) in [
            ((240, 160, ImageSoftTokenBudget::B70), (288, 480, 60)),
            ((672, 432, ImageSoftTokenBudget::B140), (432, 672, 126)),
            ((96, 48, ImageSoftTokenBudget::B70), (240, 528, 55)),
        ] {
            let geom = soft_token_geometry(w, h, vcfg, budget).unwrap();
            assert_eq!(
                (geom.target_height, geom.target_width),
                (exp_h, exp_w),
                "{w}x{h} @ {budget}"
            );
            assert_eq!(geom.num_soft_tokens(), exp_soft, "{w}x{h} @ {budget}");
        }

        // Every supported reference budget works cleanly on a 1024x768 image and produces valid
        // patch/pooling divisibility.
        for &budget in &ImageSoftTokenBudget::SUPPORTED {
            let geom = soft_token_geometry(1024, 768, vcfg, budget).unwrap();
            assert_eq!(geom.target_height % 48, 0);
            assert_eq!(geom.target_width % 48, 0);
            assert!(geom.num_soft_tokens() <= budget.as_usize());
        }

        // Extreme wide aspect ratio clamps target_height up to side_mult (48).
        let (th, tw) = aspect_ratio_preserving_size(10, 4000, 16, 70 * 9, 3).unwrap();
        assert_eq!(th, 48);
        assert!(tw >= 48 && tw % 48 == 0 && th * tw <= 70 * 9 * 256);

        // Zero dimensions refuse cleanly.
        assert!(aspect_ratio_preserving_size(0, 100, 16, 70 * 9, 3).is_err());
        assert!(aspect_ratio_preserving_size(100, 0, 16, 70 * 9, 3).is_err());

        // Insufficient position_embedding_size refuses budgets that exceed it.
        let mut small_vcfg = vcfg.clone();
        small_vcfg.position_embedding_size = 70 * 9;
        assert!(soft_token_geometry(240, 160, &small_vcfg, ImageSoftTokenBudget::B70).is_ok());
        assert!(soft_token_geometry(240, 160, &small_vcfg, ImageSoftTokenBudget::B140).is_err());
    }

    #[test]
    fn preprocess_matches_reference_pixel_values_and_position_ids() {
        let desc = tiny_31b_desc();
        let vcfg = desc.vision.as_ref().unwrap();
        let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();

        let raw_rgb = ref_w.require("vision_non_square.raw_rgb").unwrap();
        assert_eq!(raw_rgb.shape(), &[160, 240, 3]);
        MlxExecPolicy::new().materialize(raw_rgb).unwrap();
        let raw_bytes = raw_rgb.as_slice::<u8>().to_vec();

        let prep =
            preprocess_gemma4_image(&raw_bytes, 240, 160, vcfg, ImageSoftTokenBudget::B70).unwrap();
        assert_eq!(prep.geometry.target_height, 288);
        assert_eq!(prep.geometry.target_width, 480);
        assert_eq!(prep.geometry.patches_h, 18);
        assert_eq!(prep.geometry.patches_w, 30);
        assert_eq!(prep.geometry.num_patches(), 540);
        assert_eq!(prep.geometry.num_soft_tokens(), 60);

        let exp_pv = ref_w.require("vision_non_square.pixel_values").unwrap();
        let exp_pos = ref_w
            .require("vision_non_square.image_position_ids")
            .unwrap();
        MlxExecPolicy::new()
            .materialize_all([exp_pv, exp_pos])
            .unwrap();

        let max_patches = exp_pv.shape()[1] as usize;
        assert_eq!(max_patches, vcfg.max_patches_for(ImageSoftTokenBudget::B70));
        let (got_pv, got_pos) = prep.to_padded_arrays(max_patches).unwrap();

        let got_pos_host = got_pos.as_slice::<i32>();
        let exp_pos_host: Vec<i32> = exp_pos
            .as_dtype(Dtype::Int32)
            .unwrap()
            .as_slice::<i32>()
            .to_vec();
        assert_eq!(got_pos_host, exp_pos_host.as_slice(), "image_position_ids");

        // Compare pixel values: PIL fixed-point bicubic vs torchvision antialias bicubic.
        let got_pv_host = array_to_f32_vec(&got_pv);
        let exp_pv_host = array_to_f32_vec(exp_pv);
        let diff = max_abs_diff(&got_pv_host, &exp_pv_host);
        assert!(
            diff <= 1.0 / 255.0 + 1e-6,
            "pixel_values max diff vs torchvision reference: {diff}"
        );
    }

    #[test]
    fn axial_inv_freq_matches_half_head_formula() {
        // head_dim = 8 -> spatial_dim = 4 -> 2 inverse frequencies: 100^(-0/4)=1.0, 100^(-2/4)=0.1.
        let inv = compute_axial_inv_freq(4, 100.0);
        let vals = array_to_f32_vec(&inv);
        assert_eq!(vals.len(), 2);
        assert!((vals[0] - 1.0).abs() < 1e-6);
        assert!((vals[1] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn vision_loader_verifies_accessed_gpu_view_and_derived_arrays() {
        use crate::primitives::weights::is_available;

        let desc = tiny_31b_desc();
        let cfg_val: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(tiny_31b_dir().join("config.json")).unwrap(),
        )
        .unwrap();
        let weights = Weights::from_configured_dir(&tiny_31b_dir(), &cfg_val).unwrap();
        assert!(!is_available(
            weights
                .metadata("model.vision_tower.patch_embedder.input_proj.weight")
                .unwrap()
        ));
        assert!(!is_available(
            weights
                .metadata("model.embed_vision.embedding_projection.weight")
                .unwrap()
        ));

        let tower =
            Gemma4VisionTower::try_from_weights(&weights, &desc, Dtype::Float32, Dtype::Float32)
                .unwrap()
                .expect("tiny_31b ships gemma4_vision weights");

        assert!(
            !weights.unused_keys().iter().any(|k| {
                k.starts_with("model.vision_tower.") || k.starts_with("model.embed_vision.")
            }),
            "all vision weights must be accessed: {:?}",
            weights.unused_keys()
        );
        for key in weights.keys() {
            let arr = weights.metadata(key).unwrap();
            if key.starts_with("model.vision_tower.") || key.starts_with("model.embed_vision.") {
                assert!(
                    is_available(arr),
                    "accessed vision weight `{key}` must be verified/materialized"
                );
            } else if key.starts_with("model.language_model.") {
                assert!(
                    !is_available(arr),
                    "untouched decoder weight `{key}` must remain lazy"
                );
            }
        }

        assert!(is_available(&tower.vision.input_proj_w));
        assert!(is_available(&tower.vision.pos_emb_x));
        assert!(is_available(&tower.vision.pos_emb_y));
        assert!(is_available(&tower.vision.inv_freq_f32));
        assert!(is_available(&tower.embed.projection_w));
        if let (Some(b), Some(s)) = (&tower.vision.std_bias_f32, &tower.vision.std_scale_f32) {
            assert!(is_available(b));
            assert!(is_available(s));
        }
        for block in &tower.vision.layers {
            let mut arrs = Vec::new();
            block.push_arrays(&mut arrs);
            assert!(arrs.into_iter().all(is_available));
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn vision_tower_and_projector_match_tiny_31b_reference() {
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tiny_31b_meta_path()).unwrap()).unwrap();
        assert_eq!(meta["cases"]["vision_non_square"]["num_soft_tokens"], 60);
        assert_eq!(meta["cases"]["vision_budget_alt"]["num_soft_tokens"], 126);

        let desc = tiny_31b_desc();
        let vcfg = desc.vision.as_ref().unwrap().clone();
        let weights = Weights::from_file(tiny_31b_dir().join("model.safetensors")).unwrap();
        let ref_w = Weights::from_file(tiny_31b_ref_path()).unwrap();

        // Verify exact reference tensor parity in F32 (the reference was recorded on model_f32)
        // AND verify native BF16 execution tracks tightly within BF16 rounding tolerance.
        let vision_f32 = Gemma4VisionModel::from_weights_with_dtype(
            &weights,
            DEFAULT_VISION_PREFIX,
            vcfg.clone(),
            Dtype::Float32,
            Dtype::Float32,
        )
        .unwrap();
        let embed_f32 = Gemma4VisionEmbedder::from_weights_with_dtype(
            &weights,
            DEFAULT_EMBED_VISION_PREFIX,
            &vcfg,
            desc.decoder.hidden_size,
            Dtype::Float32,
        )
        .unwrap();

        let ref_pv = ref_w.require("vision_non_square.pixel_values").unwrap();
        let ref_pos = ref_w
            .require("vision_non_square.image_position_ids")
            .unwrap();
        let ref_vis_out = ref_w.require("vision_non_square.vision_output").unwrap();
        let ref_proj = ref_w.require("vision_non_square.projected").unwrap();
        let raw_rgb = ref_w.require("vision_non_square.raw_rgb").unwrap();
        MlxExecPolicy::new()
            .materialize_all([ref_pv, ref_pos, ref_vis_out, ref_proj, raw_rgb])
            .unwrap();

        let raw_bytes = raw_rgb.as_slice::<u8>().to_vec();
        let prep = preprocess_gemma4_image(&raw_bytes, 240, 160, &vcfg, ImageSoftTokenBudget::B70)
            .unwrap();
        let (unpad_pv, unpad_pos) = prep.to_unpadded_arrays();

        // 1. Padded reference tensor through padded path == reference vision_output
        let out_padded = vision_f32
            .forward_padded_single(ref_pv, ref_pos, 70)
            .unwrap();
        assert_eq!(out_padded.shape(), &[60, 16]);
        let got_padded = array_to_f32_vec(&out_padded);
        let exp_vis = array_to_f32_vec(ref_vis_out);
        let vis_scale = exp_vis
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max)
            .max(1.0);
        let diff_padded = max_abs_diff(&got_padded, &exp_vis);
        assert!(
            diff_padded <= 3e-3 * vis_scale,
            "F32 padded vision_output max diff {diff_padded} exceeds 3e-3 * {vis_scale}"
        );

        // 2. Rust preprocessing + unpadded path == reference vision_output & projected
        let out_unpadded = vision_f32
            .forward_unpadded(
                &unpad_pv,
                &unpad_pos,
                prep.geometry.patches_h,
                prep.geometry.patches_w,
            )
            .unwrap()
            .reshape(&[60, 16])
            .unwrap();
        let diff_unpadded = max_abs_diff(&array_to_f32_vec(&out_unpadded), &exp_vis);
        assert!(
            diff_unpadded <= 3e-3 * vis_scale,
            "F32 Rust-preprocessed unpadded vision_output max diff {diff_unpadded} exceeds 3e-3 * {vis_scale}"
        );

        let proj_f32 = embed_f32.forward(&out_unpadded).unwrap();
        assert_eq!(proj_f32.shape(), &[60, 64]);
        let exp_proj = array_to_f32_vec(ref_proj);
        let proj_scale = exp_proj
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max)
            .max(1.0);
        let diff_proj = max_abs_diff(&array_to_f32_vec(&proj_f32), &exp_proj);
        assert!(
            diff_proj <= 5e-3 * proj_scale,
            "F32 projected max diff {diff_proj} exceeds 5e-3 * {proj_scale}"
        );

        // 3. Native BF16 tower (`Gemma4VisionTower`) on real `tiny_31b` BF16 weights
        let tower =
            Gemma4VisionTower::try_from_weights(&weights, &desc, Dtype::Bfloat16, Dtype::Bfloat16)
                .unwrap()
                .expect("tiny_31b vision tower must load");
        let img = ImageRef::new(240, 160, raw_bytes).unwrap();
        let (bf16_proj, n_soft) = tower.encode_image(&img, ImageSoftTokenBudget::B70).unwrap();
        assert_eq!(n_soft, 60);
        assert_eq!(bf16_proj.shape(), &[60, 64]);
        let diff_bf16 = max_abs_diff(&array_to_f32_vec(&bf16_proj), &exp_proj);
        assert!(
            diff_bf16 < 5e-2,
            "BF16 projected max diff vs F32 transformers reference: {diff_bf16}"
        );

        // 4. Alt soft-token budget (140 vs 70) matches `vision_budget_alt.projected`
        let ref_alt_proj = ref_w.require("vision_budget_alt.projected").unwrap();
        MlxExecPolicy::new().materialize(ref_alt_proj).unwrap();
        let (alt_140_f32_vis, alt_n140) = {
            let prep140 = preprocess_gemma4_image(
                &img.pixels,
                img.width as usize,
                img.height as usize,
                &vcfg,
                ImageSoftTokenBudget::B140,
            )
            .unwrap();
            let (pv140, pos140) = prep140.to_unpadded_arrays();
            let vis140 = vision_f32
                .forward_unpadded(
                    &pv140,
                    &pos140,
                    prep140.geometry.patches_h,
                    prep140.geometry.patches_w,
                )
                .unwrap()
                .reshape(&[prep140.geometry.num_soft_tokens() as i32, vcfg.hidden_size])
                .unwrap();
            (
                embed_f32.forward(&vis140).unwrap(),
                prep140.geometry.num_soft_tokens(),
            )
        };
        assert_eq!(alt_n140, 126);
        assert_eq!(alt_140_f32_vis.shape(), &[126, 64]);
        let exp_alt_proj = array_to_f32_vec(ref_alt_proj);
        let alt_proj_scale = exp_alt_proj
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max)
            .max(1.0);
        let diff_alt_f32 = max_abs_diff(&array_to_f32_vec(&alt_140_f32_vis), &exp_alt_proj);
        assert!(
            diff_alt_f32 <= 5e-3 * alt_proj_scale,
            "F32 vision_budget_alt (140) projected max diff {diff_alt_f32} exceeds 5e-3 * {alt_proj_scale}"
        );
        let (alt_bf16, bf16_n140) = tower
            .encode_image(&img, ImageSoftTokenBudget::B140)
            .unwrap();
        assert_eq!(bf16_n140, 126);
        assert_eq!(alt_bf16.shape(), &[126, 64]);
        // Use Gemma 4's BF16 parity bound (2e-2 + 1/32 = 5.125e-2 relative to tensor scale).
        let diff_alt_bf16 = max_abs_diff(&array_to_f32_vec(&alt_bf16), &exp_alt_proj);
        assert!(
            diff_alt_bf16 <= 5.2e-2 * alt_proj_scale,
            "BF16 vision_budget_alt (140) projected max diff {diff_alt_bf16} exceeds 5.2e-2 * {alt_proj_scale}"
        );

        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::gemma4_vision::tests::vision_tower_and_projector_match_tiny_31b_reference");
    }
}
