//! Canonical Qwen2.5-VL vision encoder (`Qwen2_5_VisionTransformerPretrainedModel`) for MLX.
//!
//! Single owner of the Qwen2.5-VL ViT shared across Qwen-Image-Edit and Bernini:
//! - **Patch embed**: bias-free `Conv3d` with kernel == stride == `[temporal, patch, patch]`,
//!   standardized as a folded `[hidden_size, in_channels · temporal · patch · patch]` linear
//!   projection (no 5-D `conv3d` transpose required on Hugging Face checkpoints).
//! - **`depth` blocks**: pre-norm RMSNorm (`norm_eps`, default `1e-6`) -> biased fused-QKV
//!   attention with 2-D NeoX half-split RoPE (`apply_rope_rotate_half_f32`) and O(N·w)
//!   windowed-slice SDPA (`AttentionOp::attend_windowed_cu_seqlens`) -> biased `proj`;
//!   pre-norm RMSNorm -> biased SwiGLU MLP (`gate_proj` / `up_proj` / `down_proj`).
//! - **Patch merger**: `ln_q` RMSNorm -> group `spatial_merge_size²` patches -> `mlp.{0,2}`
//!   (with fallback alias `mlp_{0,1}`) with exact erf GELU -> undo window permutation.

use std::path::Path;

use mlx_layers::attention::AttentionOp;
use mlx_layers::llm_projection::QuantizedLinear;
use mlx_layers::rope::apply_rope_rotate_half_f32;
use mlx_rs::fast::rms_norm;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{add, concatenate_axis, cos, multiply, sin, split};
use mlx_rs::{Array, Dtype};

use crate::error::{Error, Result};
use crate::primitives::nn::{gelu, linear, silu};
use crate::primitives::{Projection, QuantGrid, QuantSpec, Weights};

/// `(grid_t, grid_h, grid_w)` for one image or clip, in patch units.
pub type VisionGrid = [i32; 3];

/// Default RMSNorm epsilon (`1e-6`).
pub const DEFAULT_NORM_EPS: f32 = 1e-6;
/// Default 2-D vision RoPE base theta (`10000.0`).
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;

/// How full-attention `cu_seqlens` partitions multi-frame grids `[t, h, w]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CuSeqlensMode {
    /// One attention boundary per frame: repeats `+= h * w` `t` times (HF Qwen2.5-VL / Bernini
    /// multi-frame video).
    #[default]
    PerFrame,
    /// One attention boundary per grid entry: `+= t * h * w` (Qwen-Image-Edit fork). Identical
    /// to [`Self::PerFrame`] when `t == 1`.
    PerGridEntry,
}

/// Geometry of the Qwen2.5-VL vision tower (`vision_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen25VisionConfig {
    pub hidden_size: i32,
    pub num_heads: i32,
    pub intermediate_size: i32,
    pub depth: usize,
    pub fullatt_block_indexes: Vec<usize>,
    pub spatial_merge_size: i32,
    pub window_size: i32,
    pub patch_size: i32,
    pub temporal_patch_size: i32,
    pub in_channels: i32,
    pub out_hidden_size: i32,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub cu_seqlens_mode: CuSeqlensMode,
}

impl Default for Qwen25VisionConfig {
    /// Qwen2.5-VL-7B vision tower geometry.
    fn default() -> Self {
        Self {
            hidden_size: 1280,
            num_heads: 16,
            intermediate_size: 3420,
            depth: 32,
            fullatt_block_indexes: vec![7, 15, 23, 31],
            spatial_merge_size: 2,
            window_size: 112,
            patch_size: 14,
            temporal_patch_size: 2,
            in_channels: 3,
            out_hidden_size: 3584,
            rope_theta: DEFAULT_ROPE_THETA,
            norm_eps: DEFAULT_NORM_EPS,
            cu_seqlens_mode: CuSeqlensMode::PerFrame,
        }
    }
}

impl Qwen25VisionConfig {
    /// Parse from a `config.json` value (either the top-level config carrying `vision_config`, or
    /// the `vision_config` object itself). Handles both `in_chans` and `in_channels`.
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let vc = v.get("vision_config").unwrap_or(v);
        let d = Self::default();
        let int = |k: &str, dv: i32| -> i32 {
            vc.get(k)
                .and_then(serde_json::Value::as_i64)
                .map(|x| x as i32)
                .unwrap_or(dv)
        };
        let float = |k: &str| -> Option<f32> {
            vc.get(k)
                .and_then(serde_json::Value::as_f64)
                .map(|x| x as f32)
        };
        let fullatt = vc
            .get("fullatt_block_indexes")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect::<Vec<_>>()
            })
            .unwrap_or(d.fullatt_block_indexes);
        let hidden_size = vc
            .get("hidden_size")
            .or_else(|| vc.get("embed_dim"))
            .and_then(serde_json::Value::as_i64)
            .map(|x| x as i32)
            .unwrap_or(d.hidden_size);
        let in_channels = vc
            .get("in_chans")
            .or_else(|| vc.get("in_channels"))
            .and_then(serde_json::Value::as_i64)
            .map(|x| x as i32)
            .unwrap_or(d.in_channels);
        Ok(Self {
            hidden_size,
            num_heads: int("num_heads", d.num_heads),
            intermediate_size: int("intermediate_size", d.intermediate_size),
            depth: vc
                .get("depth")
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(d.depth),
            fullatt_block_indexes: fullatt,
            spatial_merge_size: int("spatial_merge_size", d.spatial_merge_size),
            window_size: int("window_size", d.window_size),
            patch_size: int("patch_size", d.patch_size),
            temporal_patch_size: int("temporal_patch_size", d.temporal_patch_size),
            in_channels,
            out_hidden_size: int("out_hidden_size", d.out_hidden_size),
            rope_theta: float("rope_theta").unwrap_or(d.rope_theta),
            norm_eps: float("rms_norm_eps")
                .or_else(|| float("norm_eps"))
                .unwrap_or(d.norm_eps),
            cu_seqlens_mode: d.cu_seqlens_mode,
        })
    }

    /// Read and parse a `config.json` file (descending into `vision_config` when present).
    pub fn from_config_json(path: &Path) -> Result<Self> {
        let bytes = crate::__model_input_reader!(
            std::fs::read(path),
            "crates/llm/mlx-llm/src/models/qwen25_vision.rs::from_config_json::std::fs::read",
            ArtifactInput,
            path,
            |__model_input_path| std::fs::read(__model_input_path)
        )?;
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("parse {}: {e}", path.display())))?;
        Self::from_json(&v)
    }

    /// Per-head dimension (`hidden_size / num_heads`).
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_heads
    }

    /// Vision 2-D RoPE width per token (`head_dim / 2`).
    pub fn rope_dim(&self) -> i32 {
        self.head_dim() / 2
    }

    /// `spatial_merge_size²` — patches per merged token.
    pub fn merge_unit(&self) -> i32 {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Flattened patch-embed input width (`C · T · P · P`).
    pub fn patch_in(&self) -> i32 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Merged-token width before the merger projection (`hidden_size · spatial_merge_size²`).
    pub fn merge_dim(&self) -> i32 {
        self.hidden_size * self.merge_unit()
    }

    /// Window edge in merged-token units: `window_size / spatial_merge_size / patch_size`.
    pub fn vit_merger_window_size(&self) -> i32 {
        self.window_size / self.spatial_merge_size / self.patch_size
    }
}

/// Remove consecutive duplicates (`torch.unique_consecutive`).
fn dedup_consecutive(v: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(v.len());
    for &x in v {
        if out.last() != Some(&x) {
            out.push(x);
        }
    }
    out
}

/// Compute `(window_index, cu_window_seqlens)` for Qwen2.5-VL windowed attention.
///
/// - `window_index`: a permutation over the `sum(t · (h/merge) · (w/merge))` merge-groups that
///   gathers each `vit_merger_window_size²` window contiguously (dropping padded cells).
/// - `cu_window_seqlens`: cumulative patch counts at window boundaries (consecutive-deduped).
pub fn window_index(
    grids: &[VisionGrid],
    spatial_merge_size: i32,
    window_size: i32,
    patch_size: i32,
) -> Result<(Vec<i32>, Vec<i32>)> {
    if spatial_merge_size <= 0 || patch_size <= 0 || window_size <= 0 {
        return Err(Error::Config(format!(
            "qwen25 vision: non-positive window geometry (merge={spatial_merge_size}, patch={patch_size}, window={window_size})"
        )));
    }
    let merge = spatial_merge_size;
    let merge_unit = merge * merge;
    let vmw = window_size / patch_size / merge;
    if vmw <= 0 {
        return Err(Error::Config(format!(
            "qwen25 vision: vit_merger_window_size must be positive (window={window_size}, patch={patch_size}, merge={merge})"
        )));
    }

    let mut out_idx: Vec<i32> = Vec::new();
    let mut cu_window: Vec<i32> = vec![0];
    let mut window_index_id = 0i32;

    for &[t, gh, gw] in grids {
        if t <= 0 || gh <= 0 || gw <= 0 || gh % merge != 0 || gw % merge != 0 {
            return Err(Error::Config(format!(
                "qwen25 vision: invalid grid [{t}, {gh}, {gw}] for spatial_merge_size={merge}"
            )));
        }
        let llm_h = gh / merge;
        let llm_w = gw / merge;
        let pad_h = vmw - llm_h % vmw;
        let pad_w = vmw - llm_w % vmw;
        let nwh = (llm_h + pad_h) / vmw;
        let nww = (llm_w + pad_w) / vmw;

        for ti in 0..t {
            let plane = ti * llm_h * llm_w;
            for wh in 0..nwh {
                for ww in 0..nww {
                    let mut seqlen = 0i32;
                    for r in 0..vmw {
                        for c in 0..vmw {
                            let i = wh * vmw + r;
                            let j = ww * vmw + c;
                            if i < llm_h && j < llm_w {
                                out_idx.push(window_index_id + plane + i * llm_w + j);
                                seqlen += 1;
                            }
                        }
                    }
                    let last = *cu_window.last().unwrap();
                    cu_window.push(last + seqlen * merge_unit);
                }
            }
        }
        window_index_id += t * llm_h * llm_w;
    }

    Ok((out_idx, dedup_consecutive(&cu_window)))
}

/// Validated inverse permutation (`argsort(window_index)`). Refuses malformed grids rather than
/// silently panicking or aliasing row 0 (F-024).
pub fn inverse_window_index(window_index: &[i32]) -> Result<Vec<i32>> {
    let merged = window_index.len();
    let mut reverse = vec![-1i32; merged];
    for (pos, &wi) in window_index.iter().enumerate() {
        let Ok(idx) = usize::try_from(wi) else {
            return Err(Error::Msg(format!(
                "qwen25 vision: negative window_index {wi} at position {pos}"
            )));
        };
        if idx >= merged || reverse[idx] != -1 {
            return Err(Error::Msg(format!(
                "qwen25 vision: window_index is not a valid permutation (index {idx} at position {pos}, merged={merged})"
            )));
        }
        reverse[idx] = pos as i32;
    }
    Ok(reverse)
}

/// Full-attention cumulative sequence lengths in patch units.
pub fn cu_seqlens(grids: &[VisionGrid], mode: CuSeqlensMode) -> Vec<i32> {
    let mut out = vec![0i32];
    let mut acc = 0i32;
    for &[t, h, w] in grids {
        match mode {
            CuSeqlensMode::PerFrame => {
                let frame = h * w;
                for _ in 0..t {
                    acc += frame;
                    out.push(acc);
                }
            }
            CuSeqlensMode::PerGridEntry => {
                acc += t * h * w;
                out.push(acc);
            }
        }
    }
    out
}

/// Host-side 2-D vision RoPE angle table `[seq_patches * rope_dim]` in merge-grouped order
/// (before window reorder): each row is `[h_freqs(rope_dim/2) || w_freqs(rope_dim/2)]`.
pub fn rot_pos_emb_values(
    grids: &[VisionGrid],
    spatial_merge_size: i32,
    rope_dim: i32,
    rope_theta: f32,
) -> Vec<f32> {
    let merge = spatial_merge_size;
    let half = (rope_dim / 2) as usize;
    let inv_freq: Vec<f32> = (0..half)
        .map(|k| 1.0 / rope_theta.powf((2 * k) as f32 / rope_dim as f32))
        .collect();

    let total_patches: usize = grids.iter().map(|&[t, h, w]| (t * h * w) as usize).sum();
    let mut data = Vec::with_capacity(total_patches * rope_dim as usize);
    for &[t, h, w] in grids {
        let merge_h = h / merge;
        let merge_w = w / merge;
        for _ti in 0..t {
            for a in 0..merge_h {
                for c in 0..merge_w {
                    for b in 0..merge {
                        for d in 0..merge {
                            let hpos = (a * merge + b) as f32;
                            let wpos = (c * merge + d) as f32;
                            for &f in &inv_freq {
                                data.push(hpos * f);
                            }
                            for &f in &inv_freq {
                                data.push(wpos * f);
                            }
                        }
                    }
                }
            }
        }
    }
    data
}

/// 2-D vision RoPE position table `[seq_patches, rope_dim]` as an f32 MLX [`Array`].
pub fn rot_pos_emb(
    grids: &[VisionGrid],
    spatial_merge_size: i32,
    rope_dim: i32,
    rope_theta: f32,
) -> Result<Array> {
    let seq: i32 = grids.iter().map(|&[t, h, w]| t * h * w).sum();
    let values = rot_pos_emb_values(grids, spatial_merge_size, rope_dim, rope_theta);
    Ok(Array::from_slice(&values, &[seq, rope_dim]))
}

/// Split concatenated vision embeddings `[sum_merged, out_hidden]` back into one
/// `[t·(h/merge)·(w/merge), out_hidden]` chunk per grid entry.
pub fn split_vit_features(
    embeds: &Array,
    grids: &[VisionGrid],
    spatial_merge_size: i32,
) -> Result<Vec<Array>> {
    let m2 = spatial_merge_size * spatial_merge_size;
    let sizes: Vec<i32> = grids.iter().map(|&[t, h, w]| t * h * w / m2).collect();
    if sizes.len() <= 1 {
        return Ok(vec![embeds.clone()]);
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut off = 0i32;
    for &s in &sizes {
        out.push(embeds.try_index((off..off + s, ..))?);
        off += s;
    }
    Ok(out)
}

fn load_vision_projection(w: &Weights, base: &str, group_size: i32) -> Result<Projection> {
    let bias = w.get(&format!("{base}.bias")).cloned();
    if let Some(scales) = w.get(&format!("{base}.scales")) {
        let wq = w.require(&format!("{base}.weight"))?.clone();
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
        return Ok(Projection::Quantized(q));
    }
    Projection::from_named(w, &format!("{base}.weight"), bias, None)
}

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

struct PatchEmbed {
    weight: Array,
}

impl PatchEmbed {
    fn forward(&self, pixel_values: &Array) -> Result<Array> {
        linear(pixel_values, &self.weight, None)
    }
}

struct VisionBlock {
    norm1: Array,
    norm2: Array,
    qkv: Projection,
    proj: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl VisionBlock {
    fn from_weights(w: &Weights, prefix: &str, group_size: i32) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        Ok(Self {
            norm1: w.require(&p("norm1.weight"))?.clone(),
            norm2: w.require(&p("norm2.weight"))?.clone(),
            qkv: load_vision_projection(w, &p("attn.qkv"), group_size)?,
            proj: load_vision_projection(w, &p("attn.proj"), group_size)?,
            gate: load_vision_projection(w, &p("mlp.gate_proj"), group_size)?,
            up: load_vision_projection(w, &p("mlp.up_proj"), group_size)?,
            down: load_vision_projection(w, &p("mlp.down_proj"), group_size)?,
        })
    }

    fn quantize(&mut self, bits: i32, group_size: i32) -> Result<()> {
        quantize_vision_projection(&mut self.qkv, bits, group_size)?;
        quantize_vision_projection(&mut self.proj, bits, group_size)?;
        quantize_vision_projection(&mut self.gate, bits, group_size)?;
        quantize_vision_projection(&mut self.up, bits, group_size)?;
        quantize_vision_projection(&mut self.down, bits, group_size)
    }

    fn attention(
        &self,
        x: &Array,
        cos_emb: &Array,
        sin_emb: &Array,
        cu: &[i32],
        num_heads: i32,
        head_dim: i32,
    ) -> Result<Array> {
        let seq = x.shape()[0];
        let qkv = self
            .qkv
            .forward(x)?
            .reshape(&[seq, 3, num_heads, head_dim])?;
        let parts = split(&qkv, 3, 1)?;
        let to_heads = |p: &Array| -> Result<Array> {
            Ok(p.reshape(&[seq, num_heads, head_dim])?
                .transpose_axes(&[1, 0, 2])?)
        };
        let q = apply_rope_rotate_half_f32(&to_heads(&parts[0])?, cos_emb, sin_emb)?;
        let k = apply_rope_rotate_half_f32(&to_heads(&parts[1])?, cos_emb, sin_emb)?;
        let v = to_heads(&parts[2])?;

        let scale = (head_dim as f32).powf(-0.5);
        let attn = AttentionOp::attend_windowed_cu_seqlens(&q, &k, &v, cu, scale)?;
        let out = attn
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[seq, num_heads * head_dim])?;
        self.proj.forward(&out)
    }

    fn mlp(&self, x: &Array) -> Result<Array> {
        let gated = multiply(&silu(&self.gate.forward(x)?)?, &self.up.forward(x)?)?;
        self.down.forward(&gated)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Array,
        cos_emb: &Array,
        sin_emb: &Array,
        cu: &[i32],
        num_heads: i32,
        head_dim: i32,
        norm_eps: f32,
    ) -> Result<Array> {
        let a = self.attention(
            &rms_norm(x, &self.norm1, norm_eps)?,
            cos_emb,
            sin_emb,
            cu,
            num_heads,
            head_dim,
        )?;
        let x = add(x, &a)?;
        let m = self.mlp(&rms_norm(&x, &self.norm2, norm_eps)?)?;
        Ok(add(&x, &m)?)
    }
}

struct PatchMerger {
    ln_q: Array,
    mlp0: Projection,
    mlp2: Projection,
    merge_dim: i32,
}

impl PatchMerger {
    fn from_weights(w: &Weights, prefix: &str, merge_dim: i32, group_size: i32) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        // Support HF `merger.mlp.{0,2}` natively + legacy fork alias `merger.mlp_{0,1}`.
        let (mlp0_base, mlp2_base) = if w.contains(&p("mlp.0.weight")) {
            (p("mlp.0"), p("mlp.2"))
        } else {
            (p("mlp_0"), p("mlp_1"))
        };
        Ok(Self {
            ln_q: w.require(&p("ln_q.weight"))?.clone(),
            mlp0: load_vision_projection(w, &mlp0_base, group_size)?,
            mlp2: load_vision_projection(w, &mlp2_base, group_size)?,
            merge_dim,
        })
    }

    fn quantize(&mut self, bits: i32, group_size: i32) -> Result<()> {
        quantize_vision_projection(&mut self.mlp0, bits, group_size)?;
        quantize_vision_projection(&mut self.mlp2, bits, group_size)
    }

    fn forward(&self, x: &Array, norm_eps: f32) -> Result<Array> {
        let x = rms_norm(x, &self.ln_q, norm_eps)?.reshape(&[-1, self.merge_dim])?;
        let x = gelu(&self.mlp0.forward(&x)?)?;
        self.mlp2.forward(&x)
    }
}

/// Canonical loaded Qwen2.5-VL vision tower.
pub struct Qwen25VisionModel {
    patch_embed: PatchEmbed,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    cfg: Qwen25VisionConfig,
    group_size: i32,
}

impl Qwen25VisionModel {
    /// Load from a checkpoint under `prefix` (typically `"visual"`), using the default MLX
    /// quantization group size (64).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: Qwen25VisionConfig) -> Result<Self> {
        Self::from_weights_with_group_size(w, prefix, cfg, mlx_layers::quant::DEFAULT_GROUP_SIZE)
    }

    /// Load from a checkpoint under `prefix` with an explicit MLX quantization `group_size`.
    pub fn from_weights_with_group_size(
        w: &Weights,
        prefix: &str,
        cfg: Qwen25VisionConfig,
        group_size: i32,
    ) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        // Fold Conv3d `[O, I, T, H, W]` -> `[O, I·T·H·W]` (or transpose legacy MLX channels-last
        // `[O, T, H, W, I]` fixtures back to channels-first before folding).
        let conv = w.require(&p("patch_embed.proj.weight"))?.clone();
        let conv = if conv.shape().len() == 5
            && conv.shape()
                == [
                    cfg.hidden_size,
                    cfg.temporal_patch_size,
                    cfg.patch_size,
                    cfg.patch_size,
                    cfg.in_channels,
                ]
            && cfg.in_channels != cfg.patch_size
        {
            conv.transpose_axes(&[0, 4, 1, 2, 3])?
        } else {
            conv
        };
        let patch_weight = conv.reshape(&[cfg.hidden_size, cfg.patch_in()])?;
        let patch_embed = PatchEmbed {
            weight: patch_weight,
        };

        let blocks = (0..cfg.depth)
            .map(|i| VisionBlock::from_weights(w, &p(&format!("blocks.{i}")), group_size))
            .collect::<Result<Vec<_>>>()?;
        let merger = PatchMerger::from_weights(w, &p("merger"), cfg.merge_dim(), group_size)?;

        let model = Self {
            patch_embed,
            blocks,
            merger,
            cfg,
            group_size,
        };
        w.verify_accessed_gpu_view()?;
        {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&model.patch_embed.weight)?;
        }
        Ok(model)
    }

    /// The tower geometry.
    pub fn config(&self) -> &Qwen25VisionConfig {
        &self.cfg
    }

    /// Quantization group size this tower was built with.
    pub fn group_size(&self) -> i32 {
        self.group_size
    }

    /// Quantize every block + merger projection in place at [`Self::group_size`]. RMSNorm and
    /// `patch_embed` weights stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for b in &mut self.blocks {
            b.quantize(bits, self.group_size)?;
        }
        self.merger.quantize(bits, self.group_size)
    }

    /// Encode packed patches `[sum_patches, C·T·P·P]` for `grids` (`[t, h, w]` in patch units)
    /// into `[sum_merged, out_hidden]` in the original (un-windowed) merge-unit order.
    pub fn forward(&self, pixel_values: &Array, grids: &[VisionGrid]) -> Result<Array> {
        self.forward_impl(pixel_values, grids, None)
    }

    /// Like [`Self::forward`], additionally returning per-stage intermediates (`conv_input`,
    /// `patch_embed`, `reordered`, `block0`, `blocks_all`, `merger`, `final`) for parity
    /// bisection without duplicating the forward graph.
    pub fn forward_with_capture(
        &self,
        pixel_values: &Array,
        grids: &[VisionGrid],
    ) -> Result<(Array, Vec<(&'static str, Array)>)> {
        let mut caps = Vec::new();
        let out = self.forward_impl(pixel_values, grids, Some(&mut caps))?;
        Ok((out, caps))
    }

    fn forward_impl(
        &self,
        pixel_values: &Array,
        grids: &[VisionGrid],
        mut capture: Option<&mut Vec<(&'static str, Array)>>,
    ) -> Result<Array> {
        let cfg = &self.cfg;
        let embed = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let rope_dim = cfg.rope_dim();
        let merge_unit = cfg.merge_unit();

        if let Some(caps) = capture.as_mut() {
            let n = pixel_values.shape()[0];
            let conv_in = pixel_values
                .reshape(&[
                    n,
                    cfg.in_channels,
                    cfg.temporal_patch_size,
                    cfg.patch_size,
                    cfg.patch_size,
                ])?
                .transpose_axes(&[0, 2, 3, 4, 1])?;
            caps.push(("conv_input", conv_in));
        }

        let hidden = self.patch_embed.forward(pixel_values)?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("patch_embed", hidden.clone()));
        }
        let seq = hidden.shape()[0];
        let num_groups = seq / merge_unit;

        let rope = rot_pos_emb(grids, cfg.spatial_merge_size, rope_dim, cfg.rope_theta)?;
        let (wi, cu_window) = window_index(
            grids,
            cfg.spatial_merge_size,
            cfg.window_size,
            cfg.patch_size,
        )?;
        let reverse = inverse_window_index(&wi)?;
        let cu_full = cu_seqlens(grids, cfg.cu_seqlens_mode);
        let wi_arr = Array::from_slice(&wi, &[num_groups]);

        // Window-reorder hidden + rope at the merge-group level.
        let hidden = hidden
            .reshape(&[num_groups, merge_unit, embed])?
            .take_axis(&wi_arr, 0)?
            .reshape(&[seq, embed])?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("reordered", hidden.clone()));
        }
        let rope = rope
            .reshape(&[num_groups, merge_unit, rope_dim])?
            .take_axis(&wi_arr, 0)?
            .reshape(&[seq, rope_dim])?;

        // position_embeddings = (cos(emb), sin(emb)), emb = [rope || rope] -> [seq, head_dim].
        let emb = concatenate_axis(&[&rope, &rope], 1)?;
        let cos_emb = cos(&emb)?;
        let sin_emb = sin(&emb)?;

        let mut h = hidden;
        for (i, block) in self.blocks.iter().enumerate() {
            let cu = if cfg.fullatt_block_indexes.contains(&i) {
                &cu_full
            } else {
                &cu_window
            };
            h = block.forward(
                &h,
                &cos_emb,
                &sin_emb,
                cu,
                cfg.num_heads,
                head_dim,
                cfg.norm_eps,
            )?;
            if i == 0 {
                if let Some(caps) = capture.as_mut() {
                    caps.push(("block0", h.clone()));
                }
            }
        }
        if let Some(caps) = capture.as_mut() {
            caps.push(("blocks_all", h.clone()));
        }

        let h = self.merger.forward(&h, cfg.norm_eps)?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("merger", h.clone()));
        }

        let reverse_arr = Array::from_slice(&reverse, &[num_groups]);
        let out = h.take_axis(&reverse_arr, 0)?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("final", out.clone()));
        }
        Ok(out)
    }
}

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

    #[test]
    fn config_derivations_and_json_aliases() {
        let c = Qwen25VisionConfig::default();
        assert_eq!(c.head_dim(), 80);
        assert_eq!(c.rope_dim(), 40);
        assert_eq!(c.merge_unit(), 4);
        assert_eq!(c.patch_in(), 1176);
        assert_eq!(c.merge_dim(), 5120);
        assert_eq!(c.vit_merger_window_size(), 4);

        let a = Qwen25VisionConfig::from_json(&serde_json::json!({
            "vision_config": { "in_chans": 4, "depth": 16, "fullatt_block_indexes": [3, 7] }
        }))
        .unwrap();
        assert_eq!(a.in_channels, 4);
        assert_eq!(a.depth, 16);
        assert_eq!(a.fullatt_block_indexes, vec![3, 7]);

        let b = Qwen25VisionConfig::from_json(&serde_json::json!({
            "in_channels": 5, "rms_norm_eps": 1e-5, "rope_theta": 20000.0
        }))
        .unwrap();
        assert_eq!(b.in_channels, 5);
        assert_eq!(b.norm_eps, 1e-5);
        assert_eq!(b.rope_theta, 20_000.0);
    }

    #[test]
    fn cu_seqlens_modes_distinguish_multi_frame_grids() {
        assert_eq!(
            cu_seqlens(&[[2, 4, 6], [1, 2, 2]], CuSeqlensMode::PerFrame),
            vec![0, 24, 48, 52]
        );
        assert_eq!(
            cu_seqlens(&[[2, 4, 6], [1, 2, 2]], CuSeqlensMode::PerGridEntry),
            vec![0, 48, 52]
        );
        assert_eq!(
            cu_seqlens(&[[1, 4, 6], [1, 2, 2]], CuSeqlensMode::PerFrame),
            cu_seqlens(&[[1, 4, 6], [1, 2, 2]], CuSeqlensMode::PerGridEntry)
        );
    }

    #[test]
    fn window_index_permutation_and_error_guards() {
        let (wi, cu) = window_index(&[[1, 4, 6]], 2, 112, 14).unwrap();
        let inv = inverse_window_index(&wi).unwrap();
        assert_eq!(wi.len(), 6);
        for (i, &g) in wi.iter().enumerate() {
            assert_eq!(inv[g as usize], i as i32);
        }
        assert_eq!(*cu.last().unwrap(), 24);

        // Non-divisible grid and invalid permutations refuse cleanly.
        assert!(window_index(&[[1, 5, 6]], 2, 112, 14).is_err());
        assert!(inverse_window_index(&[0, 0]).is_err());
        assert!(inverse_window_index(&[-1, 0]).is_err());
        assert!(inverse_window_index(&[0, 5]).is_err());
    }

    #[test]
    fn rope_table_and_split_vit_features_geometry() {
        let t = rot_pos_emb_values(&[[1, 2, 2]], 2, 4, 10_000.0);
        assert_eq!(t.len(), 16);
        assert!(t[..4].iter().all(|&x| x == 0.0));

        let embeds = Array::zeros::<f32>(&[10, 8]).unwrap();
        let chunks = split_vit_features(&embeds, &[[1, 4, 6], [1, 4, 4]], 2).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].shape(), &[6, 8]);
        assert_eq!(chunks[1].shape(), &[4, 8]);
    }
}
