//! Canonical Qwen2.5-VL vision encoder (`Qwen2_5_VisionTransformerPretrainedModel`) for Candle.
//!
//! Single owner of the Qwen2.5-VL ViT shared across Qwen-Image-Edit and Bernini (mirror of
//! `mlx-llm::models::qwen25_vision`):
//! - **Patch embed**: bias-free `Conv3d` with kernel == stride == `[temporal, patch, patch]`,
//!   standardized as a folded `[hidden_size, in_channels · temporal · patch · patch]` linear
//!   projection.
//! - **`depth` blocks**: pre-norm RMSNorm (`norm_eps`, default `1e-6`) -> biased fused-QKV
//!   attention with 2-D NeoX half-split RoPE (`candle_layers::rope::apply_rope`) and O(N·w)
//!   windowed-slice budgeted SDPA (`AttentionOp::attend_windowed_cu_seqlens`) -> biased `proj`;
//!   pre-norm RMSNorm -> biased SwiGLU MLP (`gate_proj` / `up_proj` / `down_proj`).
//! - **Patch merger**: `ln_q` RMSNorm -> group `spatial_merge_size²` patches -> `mlp.{0,2}`
//!   (with fallback alias `mlp_{0,1}`) with exact erf GELU -> undo window permutation.
//! - **Inferred compute dtype**: runs in the loaded weights' dtype (`F32` / `BF16` / `F64`),
//!   casting f32 inputs and rotary tables automatically so mixed-dtype forwards never fault.

use std::path::Path;

use candle_core::{DType, Tensor};
use candle_layers::attention::{
    attention_budget_from_usize, AttentionOp, AttentionPlan, ATTN_SCORES_BUDGET,
};
use candle_layers::rope::{apply_rope, RopeLayout, RopeMath, RopeSpec};
use candle_layers::stored_ggml::stored_ggml_vb;
use candle_nn::ops::softmax_last_dim;
use candle_nn::{Linear, VarBuilder};

use crate::error::{Error, Result};
use crate::primitives::nn::{gelu_erf, rms_norm, silu};
use crate::primitives::projection::Projection;
use crate::primitives::Weights;

/// `(grid_t, grid_h, grid_w)` for one image or clip, in patch units.
pub type VisionGrid = [i32; 3];

/// Default RMSNorm epsilon (`1e-6`).
pub const DEFAULT_NORM_EPS: f32 = 1e-6;
/// Default 2-D vision RoPE base theta (`10000.0`).
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;

const VISION_ROPE: RopeSpec = RopeSpec::split_half(RopeLayout::Bshd).with_math(RopeMath::Native);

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
            "crates/llm/candle-llm/src/models/qwen25_vision.rs::from_config_json::std::fs::read",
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
pub fn inverse_window_index(window_index: &[i32]) -> Result<Vec<u32>> {
    let merged = window_index.len();
    let mut reverse = vec![u32::MAX; merged];
    for (pos, &wi) in window_index.iter().enumerate() {
        let Ok(idx) = usize::try_from(wi) else {
            return Err(Error::Msg(format!(
                "qwen25 vision: negative window_index {wi} at position {pos}"
            )));
        };
        if idx >= merged || reverse[idx] != u32::MAX {
            return Err(Error::Msg(format!(
                "qwen25 vision: window_index is not a valid permutation (index {idx} at position {pos}, merged={merged})"
            )));
        }
        reverse[idx] = pos as u32;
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
/// (before window reorder). Computed in f64 before narrowing to f32 for maximum precision.
pub fn rot_pos_emb_values(
    grids: &[VisionGrid],
    spatial_merge_size: i32,
    rope_dim: i32,
    rope_theta: f32,
) -> Vec<f32> {
    let merge = spatial_merge_size;
    let half = (rope_dim / 2) as usize;
    let theta = rope_theta as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|k| 1.0 / theta.powf((2 * k) as f64 / rope_dim as f64))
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
                            let hpos = (a * merge + b) as f64;
                            let wpos = (c * merge + d) as f64;
                            for &f in &inv_freq {
                                data.push((hpos * f) as f32);
                            }
                            for &f in &inv_freq {
                                data.push((wpos * f) as f32);
                            }
                        }
                    }
                }
            }
        }
    }
    data
}

/// Split concatenated vision embeddings `[sum_merged, out_hidden]` back into one
/// `[t·(h/merge)·(w/merge), out_hidden]` chunk per grid entry.
pub fn split_vit_features(
    embeds: &Tensor,
    grids: &[VisionGrid],
    spatial_merge_size: i32,
) -> Result<Vec<Tensor>> {
    let m2 = (spatial_merge_size * spatial_merge_size) as usize;
    let sizes: Vec<usize> = grids
        .iter()
        .map(|&[t, h, w]| (t as usize) * (h as usize) * (w as usize) / m2)
        .collect();
    if sizes.len() <= 1 {
        return Ok(vec![embeds.clone()]);
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut off = 0usize;
    for &s in &sizes {
        out.push(embeds.narrow(0, off, s)?);
        off += s;
    }
    Ok(out)
}

fn vision_rope(t: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    Ok(apply_rope(&t.unsqueeze(0)?, cos, sin, &VISION_ROPE)?.squeeze(0)?)
}

fn vb_linear_bias(vb: &VarBuilder, name: &str) -> Result<Projection> {
    let lin = Linear::from_var_builder(&vb.pp(name), true)?;
    if lin.is_native() {
        Projection::from_native(lin)
    } else {
        Ok(Projection::Dense(lin))
    }
}

struct PatchEmbed(Projection);

impl PatchEmbed {
    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        __model_proof_output!(self.0.forward(pixel_values))
    }
}

struct VisionBlock {
    norm1: Tensor,
    norm2: Tensor,
    qkv: Projection,
    proj: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl VisionBlock {
    fn from_weights(w: &Weights, prefix: &str, dtype: DType) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        let req = |k: String| -> Result<Tensor> { Ok(w.require(&k)?.to_dtype(dtype)?) };
        let lin = |base: String| -> Result<Projection> {
            let bias = Some(req(format!("{base}.bias"))?);
            w.linear(&format!("{base}.weight"), dtype, bias)
        };
        Ok(Self {
            norm1: req(p("norm1.weight"))?,
            norm2: req(p("norm2.weight"))?,
            qkv: lin(p("attn.qkv"))?,
            proj: lin(p("attn.proj"))?,
            gate: lin(p("mlp.gate_proj"))?,
            up: lin(p("mlp.up_proj"))?,
            down: lin(p("mlp.down_proj"))?,
        })
    }

    fn from_var_builder(vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: vb.get_unchecked("norm1.weight")?,
            norm2: vb.get_unchecked("norm2.weight")?,
            qkv: vb_linear_bias(&vb.pp("attn"), "qkv")?,
            proj: vb_linear_bias(&vb.pp("attn"), "proj")?,
            gate: vb_linear_bias(&vb.pp("mlp"), "gate_proj")?,
            up: vb_linear_bias(&vb.pp("mlp"), "up_proj")?,
            down: vb_linear_bias(&vb.pp("mlp"), "down_proj")?,
        })
    }

    fn attention(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cu: &[usize],
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Tensor> {
        let (seq, dim) = x.dims2()?;
        let qkv =
            __model_proof_output!(self.qkv.forward(x))?.reshape((seq, 3, num_heads, head_dim))?;
        let q = qkv.narrow(1, 0, 1)?.reshape((seq, num_heads, head_dim))?;
        let k = qkv.narrow(1, 1, 1)?.reshape((seq, num_heads, head_dim))?;
        let v = qkv.narrow(1, 2, 1)?.reshape((seq, num_heads, head_dim))?;

        let q = vision_rope(&q, cos, sin)?
            .permute((1, 0, 2))?
            .contiguous()?;
        let k = vision_rope(&k, cos, sin)?
            .permute((1, 0, 2))?
            .contiguous()?;
        let v = v.permute((1, 0, 2))?.contiguous()?;

        let scale = (head_dim as f64).powf(-0.5);
        let out = AttentionOp::attend_windowed_cu_seqlens(
            &q,
            &k,
            &v,
            cu,
            scale,
            softmax_last_dim,
            AttentionPlan::budgeted(attention_budget_from_usize(ATTN_SCORES_BUDGET)),
        )?;
        let out = out.permute((1, 0, 2))?.contiguous()?.reshape((seq, dim))?;
        __model_proof_output!(self.proj.forward(&out))
    }

    fn mlp(&self, x: &Tensor) -> Result<Tensor> {
        let gate = silu(&__model_proof_output!(self.gate.forward(x))?)?;
        let up = __model_proof_output!(self.up.forward(x))?;
        __model_proof_output!(self.down.forward(&(gate * up)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cu: &[usize],
        num_heads: usize,
        head_dim: usize,
        norm_eps: f64,
    ) -> Result<Tensor> {
        let a = self.attention(
            &rms_norm(x, &self.norm1, norm_eps)?,
            cos,
            sin,
            cu,
            num_heads,
            head_dim,
        )?;
        let x = (x + a)?;
        let m = self.mlp(&rms_norm(&x, &self.norm2, norm_eps)?)?;
        Ok((&x + m)?)
    }
}

struct PatchMerger {
    ln_q: Tensor,
    mlp0: Projection,
    mlp2: Projection,
    merge_dim: usize,
}

impl PatchMerger {
    fn from_weights(w: &Weights, prefix: &str, merge_dim: usize, dtype: DType) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        let req = |k: String| -> Result<Tensor> { Ok(w.require(&k)?.to_dtype(dtype)?) };
        let (m0, m2) = if w.contains(&p("mlp.0.weight")) {
            (p("mlp.0"), p("mlp.2"))
        } else {
            (p("mlp_0"), p("mlp_1"))
        };
        let lin = |base: String| -> Result<Projection> {
            let bias = Some(req(format!("{base}.bias"))?);
            w.linear(&format!("{base}.weight"), dtype, bias)
        };
        Ok(Self {
            ln_q: req(p("ln_q.weight"))?,
            mlp0: lin(m0)?,
            mlp2: lin(m2)?,
            merge_dim,
        })
    }

    fn from_var_builder(vb: &VarBuilder, merge_dim: usize) -> Result<Self> {
        let has_mlp_dot = vb.contains_tensor("mlp.0.weight")
            || vb.contains_tensor("mlp.0.bias")
            || vb
                .pp("mlp")
                .pp("0")
                .native_linear_weight("weight")?
                .is_some();
        let (mlp0, mlp2) = if has_mlp_dot {
            let mlp = vb.pp("mlp");
            (vb_linear_bias(&mlp, "0")?, vb_linear_bias(&mlp, "2")?)
        } else {
            (vb_linear_bias(vb, "mlp_0")?, vb_linear_bias(vb, "mlp_1")?)
        };
        Ok(Self {
            ln_q: vb.get_unchecked("ln_q.weight")?,
            mlp0,
            mlp2,
            merge_dim,
        })
    }

    fn forward(&self, x: &Tensor, merged: usize, norm_eps: f64) -> Result<Tensor> {
        let x = rms_norm(x, &self.ln_q, norm_eps)?.reshape((merged, self.merge_dim))?;
        let x = gelu_erf(&__model_proof_output!(self.mlp0.forward(&x))?)?;
        __model_proof_output!(self.mlp2.forward(&x))
    }
}

/// Canonical loaded Qwen2.5-VL vision tower.
pub struct Qwen25VisionModel {
    patch_embed: PatchEmbed,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    cfg: Qwen25VisionConfig,
    dtype: DType,
}

impl Qwen25VisionModel {
    /// Load from a [`Weights`] map under `prefix` (typically `"visual"`), inferring compute dtype
    /// from the stored `patch_embed.proj.weight` (or `F32` / device default).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: Qwen25VisionConfig) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        let patch_key = p("patch_embed.proj.weight");
        let dtype = w.linear_dtype(&patch_key)?;
        let rows = cfg.hidden_size as usize;
        let cols = cfg.patch_in() as usize;
        let patch_shape = [
            rows,
            cfg.in_channels as usize,
            cfg.temporal_patch_size as usize,
            cfg.patch_size as usize,
            cfg.patch_size as usize,
        ];
        let patch_embed = PatchEmbed(
            match w.native_flattened_projection(&patch_key, &patch_shape, dtype, None)? {
                Some(op) => op,
                None => {
                    let conv = w.require(&patch_key)?.to_dtype(dtype)?;
                    Projection::load_with_bias(conv.reshape((rows, cols))?, None, None)?
                }
            },
        );
        let blocks = (0..cfg.depth)
            .map(|i| VisionBlock::from_weights(w, &p(&format!("blocks.{i}")), dtype))
            .collect::<Result<Vec<_>>>()?;
        let merger = PatchMerger::from_weights(w, &p("merger"), cfg.merge_dim() as usize, dtype)?;
        Ok(Self {
            patch_embed,
            blocks,
            merger,
            cfg,
            dtype,
        })
    }

    /// Load from a `VarBuilder` already rooted at the vision namespace (e.g. `vb.pp("visual")`),
    /// inferring compute dtype from the loaded `patch_embed.proj.weight`. Refuses unexpected
    /// packed/stored-GGML weights (sc-9415).
    pub fn from_var_builder(vb: VarBuilder, cfg: Qwen25VisionConfig) -> Result<Self> {
        if stored_ggml_vb(&vb, "blocks.0.attn.qkv")?.is_some()
            || vb.contains_tensor("blocks.0.attn.qkv.scales")
        {
            return Err(Error::Msg(
                "qwen25 vision: `blocks.0.attn.qkv` is packed/stored-GGML, but this vision loader \
                 expects dense weights (sc-9415)"
                    .into(),
            ));
        }

        let key = "patch_embed.proj.weight";
        let rows = cfg.hidden_size as usize;
        let cols = cfg.patch_in() as usize;
        let shape = [
            rows,
            cfg.in_channels as usize,
            cfg.temporal_patch_size as usize,
            cfg.patch_size as usize,
            cfg.patch_size as usize,
        ];
        let (patch_embed, dtype) =
            if let Some(op) = vb.native_linear_weight_flattened(key, &shape)? {
                let lin = Linear::from_native(op, None);
                let dt = lin.weight_dtype();
                (PatchEmbed(Projection::from_native(lin)?), dt)
            } else {
                let conv = vb.get_unchecked(key)?;
                let dt = conv.dtype();
                let proj = Projection::load_with_bias(conv.reshape((rows, cols))?, None, None)?;
                (PatchEmbed(proj), dt)
            };

        let bvb = vb.pp("blocks");
        let blocks = (0..cfg.depth)
            .map(|i| VisionBlock::from_var_builder(&bvb.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let merger = PatchMerger::from_var_builder(&vb.pp("merger"), cfg.merge_dim() as usize)?;
        Ok(Self {
            patch_embed,
            blocks,
            merger,
            cfg,
            dtype,
        })
    }

    /// The tower geometry.
    pub fn config(&self) -> &Qwen25VisionConfig {
        &self.cfg
    }

    /// The tower's active compute dtype (inferred from loaded weights).
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Encode packed patches `[sum_patches, C·T·P·P]` for `grids` (`[t, h, w]` in patch units)
    /// into `[sum_merged, out_hidden]` in the original (un-windowed) merge-unit order.
    pub fn forward(&self, pixel_values: &Tensor, grids: &[VisionGrid]) -> Result<Tensor> {
        self.forward_impl(pixel_values, grids, None)
    }

    /// Like [`Self::forward`], additionally returning per-stage intermediates (`patch_embed`,
    /// `reordered`, `block0`, `blocks_all`, `merger`, `final`) for parity bisection.
    pub fn forward_with_capture(
        &self,
        pixel_values: &Tensor,
        grids: &[VisionGrid],
    ) -> Result<(Tensor, Vec<(&'static str, Tensor)>)> {
        let mut caps = Vec::new();
        let out = self.forward_impl(pixel_values, grids, Some(&mut caps))?;
        Ok((out, caps))
    }

    fn forward_impl(
        &self,
        pixel_values: &Tensor,
        grids: &[VisionGrid],
        mut capture: Option<&mut Vec<(&'static str, Tensor)>>,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let embed = cfg.hidden_size as usize;
        let num_heads = cfg.num_heads as usize;
        let head_dim = cfg.head_dim() as usize;
        let rope_dim = cfg.rope_dim() as usize;
        let merge_unit = cfg.merge_unit() as usize;
        let norm_eps = cfg.norm_eps as f64;
        let dev = pixel_values.device();

        let (wi, cu_window_i32) = window_index(
            grids,
            cfg.spatial_merge_size,
            cfg.window_size,
            cfg.patch_size,
        )?;
        let reverse = inverse_window_index(&wi)?;
        let cu_full: Vec<usize> = cu_seqlens(grids, cfg.cu_seqlens_mode)
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let cu_window: Vec<usize> = cu_window_i32.into_iter().map(|x| x as usize).collect();

        let pixel_values = pixel_values.to_dtype(self.dtype)?;
        let hidden = self.patch_embed.forward(&pixel_values)?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("patch_embed", hidden.clone()));
        }
        let seq = hidden.dim(0)?;
        let num_groups = wi.len();

        let wi_u32: Vec<u32> = wi.iter().map(|&g| g as u32).collect();
        let wi_t = Tensor::from_vec(wi_u32, (num_groups,), dev)?;
        let hidden = hidden
            .reshape((num_groups, merge_unit, embed))?
            .index_select(&wi_t, 0)?
            .reshape((seq, embed))?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("reordered", hidden.clone()));
        }

        let rope_vals = rot_pos_emb_values(
            grids,
            cfg.spatial_merge_size,
            cfg.rope_dim(),
            cfg.rope_theta,
        );
        let rope = Tensor::from_vec(rope_vals, (seq, rope_dim), dev)?
            .reshape((num_groups, merge_unit, rope_dim))?
            .index_select(&wi_t, 0)?
            .reshape((seq, rope_dim))?;
        let emb = Tensor::cat(&[&rope, &rope], 1)?;
        let cos = emb.cos()?.to_dtype(self.dtype)?;
        let sin = emb.sin()?.to_dtype(self.dtype)?;

        let mut h = hidden;
        for (i, block) in self.blocks.iter().enumerate() {
            let cu = if cfg.fullatt_block_indexes.contains(&i) {
                &cu_full
            } else {
                &cu_window
            };
            h = block.forward(&h, &cos, &sin, cu, num_heads, head_dim, norm_eps)?;
            if i == 0 {
                if let Some(caps) = capture.as_mut() {
                    caps.push(("block0", h.clone()));
                }
            }
        }
        if let Some(caps) = capture.as_mut() {
            caps.push(("blocks_all", h.clone()));
        }

        let h = self.merger.forward(&h, num_groups, norm_eps)?;
        if let Some(caps) = capture.as_mut() {
            caps.push(("merger", h.clone()));
        }

        let rev_t = Tensor::from_vec(reverse, (num_groups,), dev)?;
        let out = h.index_select(&rev_t, 0)?;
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
    use candle_core::Device;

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
            assert_eq!(inv[g as usize], i as u32);
        }
        assert_eq!(*cu.last().unwrap(), 24);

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

        let embeds = Tensor::zeros((10, 8), DType::F32, &Device::Cpu).unwrap();
        let chunks = split_vit_features(&embeds, &[[1, 4, 6], [1, 4, 4]], 2).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].dims(), &[6, 8]);
        assert_eq!(chunks[1].dims(), &[4, 8]);
    }

    #[test]
    fn from_var_builder_preserves_native_projections_on_blocks_and_merger_aliases() {
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        use candle_core::{Device, Shape};
        use candle_layers::llm_projection::ProjectionKind;
        use candle_nn::linear::NativeLinearWeight;
        use candle_nn::var_builder::SimpleBackend;
        use candle_nn::Init;

        #[derive(Clone)]
        struct MockNative {
            dims: (usize, usize),
            calls: Arc<AtomicUsize>,
        }

        impl NativeLinearWeight for MockNative {
            fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let (rows, cols) = self.dims;
                let w = Tensor::zeros((rows, cols), DType::F32, x.device())?;
                let mut y = x.matmul(&w.t()?)?;
                if let Some(b) = bias {
                    y = y.broadcast_add(b)?;
                }
                Ok(y)
            }
            fn dense_weight(&self) -> candle_core::Result<Tensor> {
                panic!("native projection must not materialize dense_weight during forward");
            }
            fn compute_dtype(&self) -> DType {
                DType::F32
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
                &Device::Cpu
            }
        }

        struct MockBackend {
            dense: HashMap<String, Tensor>,
            native: HashMap<String, Arc<MockNative>>,
            flattened: HashMap<String, Arc<MockNative>>,
        }

        impl SimpleBackend for MockBackend {
            fn get(
                &self,
                _s: Shape,
                name: &str,
                _h: Init,
                dtype: DType,
                dev: &Device,
            ) -> candle_core::Result<Tensor> {
                self.get_unchecked(name, dtype, dev)
            }
            fn get_unchecked(
                &self,
                name: &str,
                dtype: DType,
                dev: &Device,
            ) -> candle_core::Result<Tensor> {
                assert!(
                    !self.native.contains_key(name) && !self.flattened.contains_key(name),
                    "native projection `{name}` bypassed native_linear_weight via get_unchecked"
                );
                let t = self
                    .dense
                    .get(name)
                    .ok_or_else(|| candle_core::Error::Msg(format!("missing {name}")))?;
                t.to_dtype(dtype)?.to_device(dev)
            }
            fn native_linear_weight(
                &self,
                name: &str,
                _shape: Option<(usize, usize)>,
                _dtype: DType,
                _dev: &Device,
            ) -> candle_core::Result<Option<Arc<dyn NativeLinearWeight>>> {
                Ok(self
                    .native
                    .get(name)
                    .map(|n| Arc::clone(n) as Arc<dyn NativeLinearWeight>))
            }
            fn native_linear_weight_flattened(
                &self,
                name: &str,
                _shape: &[usize],
                _dtype: DType,
                _dev: &Device,
            ) -> candle_core::Result<Option<Arc<dyn NativeLinearWeight>>> {
                Ok(self
                    .flattened
                    .get(name)
                    .map(|n| Arc::clone(n) as Arc<dyn NativeLinearWeight>))
            }
            fn contains_tensor(&self, name: &str) -> bool {
                self.dense.contains_key(name)
            }
        }

        let cfg = Qwen25VisionConfig {
            hidden_size: 4,
            num_heads: 1,
            intermediate_size: 4,
            out_hidden_size: 4,
            depth: 1,
            in_channels: 1,
            temporal_patch_size: 1,
            patch_size: 2,
            spatial_merge_size: 2,
            window_size: 4,
            fullatt_block_indexes: vec![0],
            ..Qwen25VisionConfig::default()
        };

        for use_dot_merger in [true, false] {
            let dev = Device::Cpu;
            let calls = Arc::new(AtomicUsize::new(0));
            let mut dense = HashMap::new();
            let mut native = HashMap::new();
            let mut flattened = HashMap::new();

            let mk_native = |rows: usize, cols: usize| {
                Arc::new(MockNative {
                    dims: (rows, cols),
                    calls: Arc::clone(&calls),
                })
            };

            flattened.insert("patch_embed.proj.weight".to_owned(), mk_native(4, 4));
            dense.insert(
                "blocks.0.norm1.weight".to_owned(),
                Tensor::ones((4,), DType::F32, &dev).unwrap(),
            );
            dense.insert(
                "blocks.0.norm2.weight".to_owned(),
                Tensor::ones((4,), DType::F32, &dev).unwrap(),
            );
            for (stem, rows, cols) in [
                ("blocks.0.attn.qkv", 12, 4),
                ("blocks.0.attn.proj", 4, 4),
                ("blocks.0.mlp.gate_proj", 4, 4),
                ("blocks.0.mlp.up_proj", 4, 4),
                ("blocks.0.mlp.down_proj", 4, 4),
            ] {
                native.insert(format!("{stem}.weight"), mk_native(rows, cols));
                dense.insert(
                    format!("{stem}.bias"),
                    Tensor::zeros((rows,), DType::F32, &dev).unwrap(),
                );
            }

            dense.insert(
                "merger.ln_q.weight".to_owned(),
                Tensor::ones((4,), DType::F32, &dev).unwrap(),
            );
            let (m0, m2) = if use_dot_merger {
                ("merger.mlp.0", "merger.mlp.2")
            } else {
                ("merger.mlp_0", "merger.mlp_1")
            };
            // Deliberately omit `merger.mlp.0.weight` from `dense` so `contains_tensor` is false
            // and `PatchMerger::from_var_builder` must still recognize the native `mlp.0` arm.
            native.insert(format!("{m0}.weight"), mk_native(4, 16));
            dense.insert(
                format!("{m0}.bias"),
                Tensor::zeros((4,), DType::F32, &dev).unwrap(),
            );
            native.insert(format!("{m2}.weight"), mk_native(4, 4));
            dense.insert(
                format!("{m2}.bias"),
                Tensor::zeros((4,), DType::F32, &dev).unwrap(),
            );

            let backend: Box<dyn SimpleBackend> = Box::new(MockBackend {
                dense,
                native,
                flattened,
            });
            let vb = VarBuilder::from_backend(backend, DType::F32, dev.clone());
            let model = Qwen25VisionModel::from_var_builder(vb, cfg.clone()).unwrap();

            assert_eq!(model.patch_embed.0.kind(), ProjectionKind::Fp8E4m3);
            let b = &model.blocks[0];
            assert_eq!(b.qkv.kind(), ProjectionKind::Fp8E4m3);
            assert_eq!(b.proj.kind(), ProjectionKind::Fp8E4m3);
            assert_eq!(b.gate.kind(), ProjectionKind::Fp8E4m3);
            assert_eq!(b.up.kind(), ProjectionKind::Fp8E4m3);
            assert_eq!(b.down.kind(), ProjectionKind::Fp8E4m3);
            assert_eq!(model.merger.mlp0.kind(), ProjectionKind::Fp8E4m3);
            assert_eq!(model.merger.mlp2.kind(), ProjectionKind::Fp8E4m3);

            let patches = Tensor::ones((4, 4), DType::F32, &dev).unwrap();
            let out = model.forward(&patches, &[[1, 2, 2]]).unwrap();
            assert_eq!(out.dims(), &[1, 4]);
            assert_eq!(calls.load(Ordering::Relaxed), 8);
        }
    }

    /// CUDA bf16 smoke: the vision RoPE route takes the fused kernel, bit-identical to the shared
    /// reference (switch off).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_layers::rope::ROPE_PATH;
        use candle_quant_kernels::fused_path::media_fused_policy_guard;

        let dev = crate::device::new_cuda_for_test().unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _rope = ROPE_PATH.guard(Some(true));
        let (seq, h, hd) = (1024, 16, 80);
        let half = hd / 2;
        let angles: Vec<f32> = (0..seq * half)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.031)
            .collect();
        let c_half = Tensor::from_vec(angles.iter().map(|a| a.cos()).collect(), (seq, half), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let s_half = Tensor::from_vec(angles.iter().map(|a| a.sin()).collect(), (seq, half), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let cos = Tensor::cat(&[&c_half, &c_half], 1).unwrap();
        let sin = Tensor::cat(&[&s_half, &s_half], 1).unwrap();
        let t = Tensor::randn(0f32, 1.0, (seq, h, hd), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let on = vision_rope(&t, &cos, &sin).unwrap();
        let c = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((c.fused, c.reference_total()), (1, 0), "{c}");
        ROPE_PATH.set_enabled(Some(false));
        let off = vision_rope(&t, &cos, &sin).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let on_bits: Vec<u16> = on
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<half::bf16>()
            .unwrap()
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        let off_bits: Vec<u16> = off
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<half::bf16>()
            .unwrap()
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        assert_eq!(on_bits, off_bits);
    }
}
