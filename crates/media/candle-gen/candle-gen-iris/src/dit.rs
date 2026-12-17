//! `IrisDiT` — the dual-level pixel-space diffusion transformer (`iris3b/models/dit.py` @
//! [`crate::UPSTREAM_CODE_REVISION`]): patch embed + timestep embed + layerwise text adapter →
//! hybrid dual-/single-stream trunk with shared-bias adaLN → timestep re-fusion → PiT pixel head →
//! `fold` back to an RGB velocity. No VAE.
//!
//! Every module mirrors its upstream class one-to-one under the upstream state-dict key names (and
//! the MLX twin `mlx_gen_iris::dit` op for op), so the released `model.safetensors` loads unchanged.
//! Precision: see [`crate::nn`].

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, CandleBlockStack,
    NoopBlockHooks,
};
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::ops::sigmoid;
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::gen_core::NagConfig;
use candle_gen::{CandleError as Error, Result};
use gen_core_iris as iris;
use gen_core_iris::ModelConfig;

use crate::nn::{
    add, attention, attention_nag, cat, chunk_last, key_padding_mask, modulate, mul, split_at,
    BackboneQuant, Checkpoint, Linear, Loader, RmsNorm, Rope,
};

/// `SwiGLU`: `w2(silu(w1 x) · w3 x)`, bias-free.
struct SwiGlu {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl SwiGlu {
    fn load(l: &Loader, prefix: &str) -> Result<Self> {
        Ok(Self {
            w1: l.linear(&format!("{prefix}.w1"), false)?,
            w2: l.linear(&format!("{prefix}.w2"), false)?,
            w3: l.linear(&format!("{prefix}.w3"), false)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.w1.forward(x)?.silu()?;
        self.w2.forward(&(gate * self.w3.forward(x)?)?)
    }
}

/// `SelfAttention`: fused qkv, optional per-head QK RMSNorm, optional RoPE, optional key mask.
struct SelfAttention {
    qkv: Linear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    proj: Linear,
    heads: usize,
}

impl SelfAttention {
    fn load(l: &Loader, prefix: &str, heads: usize, qk_norm: bool, eps: f32) -> Result<Self> {
        let norm = |name: &str| -> Result<Option<RmsNorm>> {
            qk_norm
                .then(|| l.norm(&format!("{prefix}.{name}"), eps))
                .transpose()
        };
        Ok(Self {
            qkv: l.linear(&format!("{prefix}.qkv"), false)?,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
            proj: l.linear(&format!("{prefix}.proj"), true)?,
            heads,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: Option<&Rope>,
        mask: Option<&Tensor>,
        compute: DType,
    ) -> Result<Tensor> {
        let (b, n, dim) = x.dims3()?;
        let head_dim = dim / self.heads;
        let qkv = self
            .qkv
            .forward(x)?
            .reshape((b, n, 3, self.heads, head_dim))?;
        let part = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(2, i, 1)?.squeeze(2)?) };
        let (mut q, mut k, v) = (part(0)?, part(1)?, part(2)?);
        if let Some(norm) = &self.q_norm {
            q = norm.forward(&q)?;
        }
        if let Some(norm) = &self.k_norm {
            k = norm.forward(&k)?;
        }
        if let Some(rope) = rope {
            q = rope.apply(&q)?;
            k = rope.apply(&k)?;
        }
        self.proj.forward(&attention(&q, &k, &v, compute, mask)?)
    }
}

/// Q/K/V projections of one stream: fused under full MHA, separate under GQA.
enum Qkv {
    Fused(Linear),
    Split {
        q: Linear,
        k: Linear,
        v: Linear,
        pack: Option<Box<candle_gen::train::projection::FrozenProjectionPack>>,
    },
}

impl Qkv {
    fn load(l: &Loader, fused: &str, q: &str, k: &str, v: &str, gqa: bool) -> Result<Self> {
        Ok(if gqa {
            Qkv::Split {
                pack: None,
                q: l.linear(q, false)?,
                k: l.linear(k, false)?,
                v: l.linear(v, false)?,
            }
        } else {
            Qkv::Fused(l.linear(fused, false)?)
        })
    }

    /// `[B, N, D]` → q `[B, N, H, hd]`, k/v `[B, N, KV, hd]`.
    fn project(
        &self,
        x: &Tensor,
        heads: usize,
        kv_heads: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, n, _) = x.dims3()?;
        match self {
            Qkv::Fused(qkv) => {
                let out = qkv.forward(x)?;
                let head_dim = out.dim(2)? / (3 * heads);
                let out = out.reshape((b, n, 3, heads, head_dim))?;
                let part = |i: usize| -> Result<Tensor> { Ok(out.narrow(2, i, 1)?.squeeze(2)?) };
                Ok((part(0)?, part(1)?, part(2)?))
            }
            Qkv::Split { q, k, v, pack } => {
                let (qo, ko, vo) = if let Some(pack) = pack {
                    candle_gen::train::profile::cohort_reuse("iris:frozen-GQA-projection-pack");
                    let mut ys = Linear::forward_frozen_group(pack, x, &[q, k, v])?.into_iter();
                    (ys.next().unwrap(), ys.next().unwrap(), ys.next().unwrap())
                } else {
                    candle_gen::train::profile::cohort_reuse(
                        "iris:separate-GQA-projection-fallback",
                    );
                    (q.forward(x)?, k.forward(x)?, v.forward(x)?)
                };
                let head_dim = qo.dim(2)? / heads;
                Ok((
                    qo.reshape((b, n, heads, head_dim))?,
                    ko.reshape((b, n, kv_heads, head_dim))?,
                    vo.reshape((b, n, kv_heads, head_dim))?,
                ))
            }
        }
    }
}

/// One stream's adaLN: the model-owned shared core output plus this block's learned bias
/// (`SharedCoreBias`), split as (shift1, scale1, gate1, shift2, scale2, gate2).
struct Modulation {
    bias: Tensor,
}

impl Modulation {
    fn chunks(&self, core_out: &Tensor) -> Result<Vec<Tensor>> {
        chunk_last(&add(core_out, &self.bias)?, 6)
    }
}

/// Text side of a dual-stream block (absent when the checkpoint dropped the final block's text path).
struct DualText {
    norm2: RmsNorm,
    proj: Linear,
    gate: Linear,
    attn_post_norm: RmsNorm,
    mlp: SwiGlu,
    mlp_post_norm: RmsNorm,
}

/// `MMDiTBlock`: separate image/text weights, text-first joint attention.
struct DualBlock {
    norm_x1: RmsNorm,
    norm_x2: RmsNorm,
    norm_y1: RmsNorm,
    qkv_x: Qkv,
    qkv_y: Qkv,
    q_norm_x: RmsNorm,
    k_norm_x: RmsNorm,
    q_norm_y: RmsNorm,
    k_norm_y: RmsNorm,
    proj_x: Linear,
    gate_x: Linear,
    attn_post_norm_x: RmsNorm,
    mlp_x: SwiGlu,
    mlp_post_norm_x: RmsNorm,
    text: Option<DualText>,
    mod_img: Modulation,
    mod_txt: Modulation,
}

/// `SingleStreamBlock`: one weight set over `cat([text, image])`.
struct SingleBlock {
    norm1: RmsNorm,
    norm2: RmsNorm,
    qkv: Qkv,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    attn_gate: Linear,
    attn_proj: Linear,
    attn_post_norm: RmsNorm,
    mlp: SwiGlu,
    mlp_post_norm: RmsNorm,
    modulation: Modulation,
    text_out: bool,
}

enum Block {
    Dual(Box<DualBlock>),
    Single(Box<SingleBlock>),
}

/// `PiTBlock` with `modulation="post"`.
struct PitBlock {
    norm1: RmsNorm,
    norm2: RmsNorm,
    adaln: Linear,
    compress: Linear,
    expand: Linear,
    attn: SelfAttention,
    fc1: Linear,
    fc2: Linear,
}

/// `LayerwiseAttentionBlock` over one token's encoder-layer states.
struct LayerBlock {
    norm1: RmsNorm,
    attn: SelfAttention,
    norm2: RmsNorm,
    mlp0: Linear,
    mlp2: Linear,
}

/// `TextAdapterBlock` (masked keys).
struct AdapterBlock {
    norm1: RmsNorm,
    attn: SelfAttention,
    norm2: RmsNorm,
    mlp: SwiGlu,
}

/// `LayerwiseTextEmbedder` (`text_adapter="lap_blocks2"`).
struct TextAdapter {
    layer_blocks: Vec<LayerBlock>,
    layer_pool: Linear,
    proj: Linear,
    blocks: Vec<AdapterBlock>,
    norm: RmsNorm,
}

/// Run-owned, bounded invariant tables shared by rebuilt training backbones and checkpoint replay.
/// Each stage retains only its current geometry; switching buckets replaces that slot, so dynamic
/// curriculum sizes cannot grow residency without bound. Keys include every frequency parameter.
#[derive(Clone, Default)]
pub struct TrainingGeometry(Arc<Mutex<GeometryTables>>);
#[derive(Default)]
struct GeometryTables {
    ropes: [Option<(Vec<u64>, Rope)>; 3],
    position: Option<(Vec<u64>, Tensor)>,
}
impl GeometryTables {
    fn resident_bytes(&self) -> u64 {
        self.ropes
            .iter()
            .flatten()
            .map(|(_, r)| (r.cos.elem_count() + r.sin.elem_count()) as u64 * 4)
            .sum::<u64>()
            + self
                .position
                .as_ref()
                .map_or(0, |(_, p)| p.elem_count() as u64 * 4)
    }
}
impl TrainingGeometry {
    pub fn resident_bytes(&self) -> u64 {
        candle_gen::lock_recover(&self.0).resident_bytes()
    }
}

/// Streamed block-stack configuration retained when [`IrisDiT`] loads under
/// `LoadShape::DeferredMaterialization` / `stream_transformer_blocks` (`SW-7439` / OPT-12).
struct StreamedIrisBlocks {
    path: PathBuf,
    prefix: String,
    quant: Option<BackboneQuant>,
    window_size: usize,
    trunk_depth: usize,
    pixel_depth: usize,
}

enum IrisBlockLoadMode {
    Resident,
    Deferred,
    Streamed(PathBuf, String, usize),
}

enum IrisBlocks {
    Resident {
        blocks: Vec<Block>,
        pixel_blocks: Vec<PitBlock>,
    },
    Streamed(StreamedIrisBlocks),
}

/// The loaded Iris backbone.
pub struct IrisDiT {
    cfg: ModelConfig,
    compute: DType,
    device: Device,
    /// Channels of `x` (`model.in_channels`, plus the depth task's extra zero channel).
    input_channels: usize,
    s_embedder: Linear,
    t_mlp0: Linear,
    t_mlp2: Linear,
    y_embedder: TextAdapter,
    y_pos_embedding: Tensor,
    core_img: Linear,
    core_txt: Option<Linear>,
    blocks: IrisBlocks,
    pixel_proj: Linear,
    final_norm: RmsNorm,
    final_linear: Linear,
    geometry: TrainingGeometry,
    training_geometry_admission: bool,
    /// Bytes the built parameters hold ([`Self::resident_weight_bytes`]).
    resident_weight_bytes: u64,
}

/// Shape of one forward's text conditioning.
pub struct TextBatch<'a> {
    /// `[B, T, L, text_dim]` selected-layer states (pad rows zero).
    pub states: &'a Tensor,
    /// `B` rows of `T` 0/1 flags.
    pub mask: &'a [Vec<i32>],
}

/// The negative caption of a NAG forward (SW-7519): one row per prompt of the batch, encoded with
/// the prompt's template.
pub struct NagText<'a> {
    pub text: TextBatch<'a>,
    pub config: &'a NagConfig,
}

/// NAG over the trunk's joint rows `[caption, image, negative caption]` (SW-7519): the image is the
/// guided target and each caption is visible only to its own branch.
#[derive(Clone)]
pub struct TrunkNag {
    layout: NagLayout,
    config: NagConfig,
    /// Rows of the positive caption; the text stream carries `[caption, negative caption]`.
    text_rows: usize,
}

impl TrunkNag {
    fn new(
        text_rows: usize,
        image_rows: usize,
        negative_rows: usize,
        config: NagConfig,
    ) -> Result<Self> {
        Ok(Self {
            layout: nag_layout(text_rows, image_rows, negative_rows)?,
            config,
            text_rows,
        })
    }

    fn attn(&self) -> AttnNag<'_> {
        AttnNag {
            layout: &self.layout,
            config: &self.config,
        }
    }
}

/// The NAG layout of the trunk's joint rows `[caption, image, negative caption]`: negative text last,
/// so each branch is one contiguous run.
pub(crate) fn nag_layout(
    text_rows: usize,
    image_rows: usize,
    negative_rows: usize,
) -> candle_gen::gen_core::Result<NagLayout> {
    NagLayout::joint([
        NagSpan::positive(text_rows),
        NagSpan::target(image_rows),
        NagSpan::negative(negative_rows),
    ])
}

/// RoPE of a text stream; under NAG it carries `[caption, negative caption]`, each from the origin.
fn rope_text(rope: &Rope, y: &Tensor, nag: Option<&TrunkNag>) -> Result<Tensor> {
    match nag {
        None => rope.apply(y),
        Some(nag) => {
            let (positive, negative) = split_at(y, 1, nag.text_rows)?;
            cat(&[&rope.apply(&positive)?, &rope.apply(&negative)?], 1)
        }
    }
}

/// Joint rows of a text and an image stream: `[text, image]`, or under NAG
/// `[caption, image, negative caption]`.
fn join_rows(text: &Tensor, image: &Tensor, nag: Option<&TrunkNag>) -> Result<Tensor> {
    match nag {
        None => cat(&[text, image], 1),
        Some(nag) => {
            let (positive, negative) = split_at(text, 1, nag.text_rows)?;
            cat(&[&positive, image, &negative], 1)
        }
    }
}

/// The inverse of [`join_rows`] for `text_rows` text rows: `(text, image)`.
fn split_rows(
    joint: &Tensor,
    text_rows: usize,
    nag: Option<&TrunkNag>,
) -> Result<(Tensor, Tensor)> {
    match nag {
        None => split_at(joint, 1, text_rows),
        Some(nag) => {
            let image_rows = joint.dim(1)? - text_rows;
            let positive = joint.narrow(1, 0, nag.text_rows)?;
            let image = joint.narrow(1, nag.text_rows, image_rows)?;
            let negative =
                joint.narrow(1, nag.text_rows + image_rows, text_rows - nag.text_rows)?;
            Ok((cat(&[&positive, &negative], 1)?, image))
        }
    }
}

impl IrisDiT {
    pub(crate) fn with_training_geometry(mut self, geometry: &TrainingGeometry) -> Self {
        self.geometry = geometry.clone();
        self.training_geometry_admission = true;
        self
    }

    #[allow(clippy::too_many_arguments)] // Exact stage plus source RoPE geometry/frequency signature.
    fn cached_rope(
        &self,
        slot: usize,
        head: usize,
        height: usize,
        width: usize,
        theta: f32,
        scale: f32,
        square: bool,
    ) -> Result<Rope> {
        if !candle_gen::train::policy::cache_enabled() {
            if self.training_geometry_admission {
                candle_gen::train::flow_match::check_preparation_memory(
                    "Iris geometry",
                    height as u64 * width as u64 * head as u64 * 4,
                    0,
                    candle_gen::train::flow_match::device_training_budget_bytes(
                        &self.device,
                        "Iris geometry",
                    ),
                )?;
            }
            return if slot == 1 {
                Rope::line_1d(head, width, theta, &self.device)
            } else {
                Rope::grid_2d_aspect(head, height, width, theta, scale, square, &self.device)
            };
        }
        let key = vec![
            head as u64,
            height as u64,
            width as u64,
            theta.to_bits() as u64,
            scale.to_bits() as u64,
            square as u64,
        ];
        let mut cache = candle_gen::lock_recover(&self.geometry.0);
        if let Some((cached, rope)) = &cache.ropes[slot] {
            if cached == &key && rope.cos.device().same_device(&self.device) {
                candle_gen::train::profile::cohort_reuse("iris:geometry-storage-hit");
                return Ok(Rope {
                    cos: rope.cos.clone(),
                    sin: rope.sin.clone(),
                });
            }
        }
        let bytes = height as u64 * width as u64 * head as u64 * 4;
        if self.training_geometry_admission {
            candle_gen::train::flow_match::check_preparation_memory(
                "Iris geometry",
                bytes,
                0,
                candle_gen::train::flow_match::device_training_budget_bytes(
                    &self.device,
                    "Iris geometry",
                ),
            )?;
        }
        let rope = if slot == 1 {
            Rope::line_1d(head, width, theta, &self.device)?
        } else {
            Rope::grid_2d_aspect(head, height, width, theta, scale, square, &self.device)?
        };
        cache.ropes[slot] = Some((
            key,
            Rope {
                cos: rope.cos.clone(),
                sin: rope.sin.clone(),
            },
        ));
        Ok(rope)
    }

    pub(crate) fn install_training_projection_packs(
        &mut self,
        packs: &std::collections::BTreeMap<
            String,
            candle_gen::train::projection::FrozenProjectionPack,
        >,
    ) {
        let set = |qkv: &mut Qkv, key: &str| {
            if let Qkv::Split { pack, .. } = qkv {
                *pack = packs.get(key).cloned().map(Box::new);
            }
        };
        if let IrisBlocks::Resident { blocks, .. } = &mut self.blocks {
            for (i, block) in blocks.iter_mut().enumerate() {
                match block {
                    Block::Dual(block) => {
                        set(&mut block.qkv_x, &format!("blocks.{i}.attn.q_proj_x"));
                        set(&mut block.qkv_y, &format!("blocks.{i}.attn.q_proj_y"));
                    }
                    Block::Single(block) => set(&mut block.qkv, &format!("blocks.{i}.q_proj")),
                }
            }
        }
    }

    /// Build from the backbone's `model.safetensors` (upstream key names) at `compute` dtype on
    /// `device`. Every source key must be consumed; a leftover or missing key is a load error.
    pub fn from_checkpoint(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::from_checkpoint_widened(w, cfg, compute, device, cfg.in_channels)
    }

    /// [`Self::from_checkpoint`] at a quantized tier (sc-26266): every projection is held as
    /// [`crate::nn::ProjectionLayout::of`] says under `quant` (`None` is the dense tier). Adapter
    /// residuals installed on the checkpoint stay forward-time terms over the packed base.
    pub fn from_checkpoint_quantized(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        device: &Device,
        quant: Option<BackboneQuant>,
    ) -> Result<Self> {
        Self::build(
            w,
            cfg,
            compute,
            device,
            cfg.in_channels,
            quant,
            IrisBlockLoadMode::Resident,
        )
    }

    /// Build a block-streamed [`IrisDiT`] that retains only the trunk front/tail and pixel head
    /// resident while streaming `blocks.*` and `pixel_blocks.*` per window through
    /// [`CandleBlockStack`] (`SW-7439` / OPT-12).
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint_streamed(
        path: &Path,
        prefix: &str,
        cfg: &ModelConfig,
        compute: DType,
        device: &Device,
        input_channels: usize,
        quant: Option<BackboneQuant>,
        window_size: usize,
    ) -> Result<Self> {
        let w = if prefix.is_empty() {
            Checkpoint::open(path, device)
        } else {
            Checkpoint::open_prefixed(path, device, prefix)
        }
        .map_err(|e| Error::Msg(format!("iris: loading {}: {e}", path.display())))?;
        Self::build(
            &w,
            cfg,
            compute,
            device,
            input_channels,
            quant,
            IrisBlockLoadMode::Streamed(path.to_path_buf(), prefix.to_owned(), window_size.max(1)),
        )
    }

    /// [`Self::from_checkpoint`] loading only the always-resident trunk (no trunk or pixel blocks),
    /// for 1-block-window streamed adapter training (`SW-7433`).
    pub fn from_checkpoint_deferred(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::build(
            w,
            cfg,
            compute,
            device,
            cfg.in_channels,
            None,
            IrisBlockLoadMode::Deferred,
        )
    }

    /// [`Self::from_checkpoint`] for a backbone whose input projections were widened to
    /// `input_channels` (`iris3b/downstream/depth.py` `_widen`: the depth task concatenates a zero
    /// channel after RGB). The output stays `model.in_channels` wide.
    pub fn from_checkpoint_widened(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        device: &Device,
        input_channels: usize,
    ) -> Result<Self> {
        Self::build(
            w,
            cfg,
            compute,
            device,
            input_channels,
            None,
            IrisBlockLoadMode::Resident,
        )
    }

    fn load_trunk_block_inner(l: &Loader<'_>, cfg: &ModelConfig, i: usize) -> Result<Block> {
        let eps = cfg.norm_eps as f32;
        let gqa = cfg.num_kv_heads.is_some_and(|kv| kv != cfg.num_heads);
        let p = |name: &str| format!("blocks.{i}.{name}");
        let text_out = cfg.final_block_text == "keep" || i + 1 < cfg.depth;
        let bias = |name: &str| -> Result<Modulation> {
            Ok(Modulation {
                bias: l.f32(&p(name))?,
            })
        };
        if i < cfg.dual_depth {
            let text = if text_out {
                Some(DualText {
                    norm2: l.norm(&p("norm_y2"), eps)?,
                    proj: l.linear(&p("attn.proj_y"), true)?,
                    gate: l.linear(&p("attn_gate_y"), false)?,
                    attn_post_norm: l.norm(&p("attn_post_norm_y"), eps)?,
                    mlp: SwiGlu::load(l, &p("mlp_y"))?,
                    mlp_post_norm: l.norm(&p("mlp_post_norm_y"), eps)?,
                })
            } else {
                None
            };
            Ok(Block::Dual(Box::new(DualBlock {
                norm_x1: l.norm(&p("norm_x1"), eps)?,
                norm_x2: l.norm(&p("norm_x2"), eps)?,
                norm_y1: l.norm(&p("norm_y1"), eps)?,
                qkv_x: Qkv::load(
                    l,
                    &p("attn.qkv_x"),
                    &p("attn.q_proj_x"),
                    &p("attn.k_proj_x"),
                    &p("attn.v_proj_x"),
                    gqa,
                )?,
                qkv_y: Qkv::load(
                    l,
                    &p("attn.qkv_y"),
                    &p("attn.q_proj_y"),
                    &p("attn.k_proj_y"),
                    &p("attn.v_proj_y"),
                    gqa,
                )?,
                q_norm_x: l.norm(&p("attn.q_norm_x"), eps)?,
                k_norm_x: l.norm(&p("attn.k_norm_x"), eps)?,
                q_norm_y: l.norm(&p("attn.q_norm_y"), eps)?,
                k_norm_y: l.norm(&p("attn.k_norm_y"), eps)?,
                proj_x: l.linear(&p("attn.proj_x"), true)?,
                gate_x: l.linear(&p("attn_gate_x"), false)?,
                attn_post_norm_x: l.norm(&p("attn_post_norm_x"), eps)?,
                mlp_x: SwiGlu::load(l, &p("mlp_x"))?,
                mlp_post_norm_x: l.norm(&p("mlp_post_norm_x"), eps)?,
                text,
                mod_img: bias("adaln_img.bias")?,
                mod_txt: bias("adaln_txt.bias")?,
            })))
        } else {
            Ok(Block::Single(Box::new(SingleBlock {
                norm1: l.norm(&p("norm1"), eps)?,
                norm2: l.norm(&p("norm2"), eps)?,
                qkv: Qkv::load(l, &p("qkv"), &p("q_proj"), &p("k_proj"), &p("v_proj"), gqa)?,
                q_norm: l.norm(&p("q_norm"), eps)?,
                k_norm: l.norm(&p("k_norm"), eps)?,
                attn_gate: l.linear(&p("attn_gate"), false)?,
                attn_proj: l.linear(&p("attn_proj"), true)?,
                attn_post_norm: l.norm(&p("attn_post_norm"), eps)?,
                mlp: SwiGlu::load(l, &p("mlp"))?,
                mlp_post_norm: l.norm(&p("mlp_post_norm"), eps)?,
                modulation: bias("adaln.bias")?,
                text_out,
            })))
        }
    }

    fn load_pixel_block_inner(l: &Loader<'_>, cfg: &ModelConfig, i: usize) -> Result<PitBlock> {
        let eps = cfg.norm_eps as f32;
        let p = |name: &str| format!("pixel_blocks.{i}.{name}");
        Ok(PitBlock {
            norm1: l.norm(&p("norm1"), eps)?,
            norm2: l.norm(&p("norm2"), eps)?,
            adaln: l.linear(&p("adaln"), true)?,
            compress: l.linear(&p("compress"), true)?,
            expand: l.linear(&p("expand"), true)?,
            attn: SelfAttention::load(l, &p("attn"), cfg.pixel.num_heads, cfg.qk_norm, eps)?,
            fc1: l.linear(&p("mlp.fc1"), true)?,
            fc2: l.linear(&p("mlp.fc2"), true)?,
        })
    }

    fn build(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        device: &Device,
        input_channels: usize,
        quant: Option<BackboneQuant>,
        block_mode: IrisBlockLoadMode,
    ) -> Result<Self> {
        let held_before = w.resident_bytes();
        let l = Loader {
            weights: w,
            compute,
            quant,
        };
        let eps = cfg.norm_eps as f32;
        let core_img = l.linear("modulation_cores.adaln_img", true)?;
        let core_txt = if cfg.dual_depth > 0 {
            Some(l.linear("modulation_cores.adaln_txt", true)?)
        } else {
            None
        };
        let mut layer_blocks = Vec::with_capacity(2);
        for i in 0..2 {
            let p = |name: &str| format!("y_embedder.layer_blocks.{i}.{name}");
            layer_blocks.push(LayerBlock {
                norm1: l.norm(&p("norm1"), eps)?,
                attn: SelfAttention::load(&l, &p("attn"), cfg.text_lap_num_heads, false, eps)?,
                norm2: l.norm(&p("norm2"), eps)?,
                mlp0: l.linear(&p("mlp.0"), true)?,
                mlp2: l.linear(&p("mlp.2"), true)?,
            });
        }
        let mut adapter_blocks = Vec::with_capacity(2);
        for i in 0..2 {
            let p = |name: &str| format!("y_embedder.refiner.blocks.{i}.{name}");
            adapter_blocks.push(AdapterBlock {
                norm1: l.norm(&p("norm1"), eps)?,
                attn: SelfAttention::load(&l, &p("attn"), cfg.num_heads, cfg.qk_norm, eps)?,
                norm2: l.norm(&p("norm2"), eps)?,
                mlp: SwiGlu::load(&l, &p("mlp"))?,
            });
        }
        let y_embedder = TextAdapter {
            layer_blocks,
            layer_pool: l.linear("y_embedder.layer_pool", true)?,
            proj: l.linear("y_embedder.refiner.proj", true)?,
            blocks: adapter_blocks,
            norm: l.norm("y_embedder.refiner.norm", eps)?,
        };

        let skip_block_key_check = !matches!(block_mode, IrisBlockLoadMode::Resident);
        let blocks = match block_mode {
            IrisBlockLoadMode::Streamed(path, prefix, window_size) => {
                IrisBlocks::Streamed(StreamedIrisBlocks {
                    path,
                    prefix,
                    quant,
                    window_size,
                    trunk_depth: cfg.depth,
                    pixel_depth: cfg.pixel.depth,
                })
            }
            IrisBlockLoadMode::Deferred => IrisBlocks::Resident {
                blocks: Vec::new(),
                pixel_blocks: Vec::new(),
            },
            IrisBlockLoadMode::Resident => {
                let mut trunk = Vec::with_capacity(cfg.depth);
                for i in 0..cfg.depth {
                    trunk.push(Self::load_trunk_block_inner(&l, cfg, i)?);
                }
                let mut pixel_blocks = Vec::with_capacity(cfg.pixel.depth);
                for i in 0..cfg.pixel.depth {
                    pixel_blocks.push(Self::load_pixel_block_inner(&l, cfg, i)?);
                }
                IrisBlocks::Resident {
                    blocks: trunk,
                    pixel_blocks,
                }
            }
        };

        let dit = Self {
            cfg: cfg.clone(),
            compute,
            device: device.clone(),
            input_channels,
            s_embedder: l.linear("s_embedder.proj", true)?,
            t_mlp0: l.linear("t_embedder.mlp.0", true)?,
            t_mlp2: l.linear("t_embedder.mlp.2", true)?,
            y_embedder,
            y_pos_embedding: l.f32("y_pos_embedding")?,
            core_img,
            core_txt,
            blocks,
            pixel_proj: l.linear("pixel_embedder.proj", true)?,
            final_norm: l.norm("final_layer.norm", eps)?,
            final_linear: l.linear("final_layer.linear", true)?,
            geometry: TrainingGeometry::default(),
            training_geometry_admission: false,
            resident_weight_bytes: w.resident_bytes() - held_before,
        };
        let unused: Vec<_> = w
            .unused_keys()
            .into_iter()
            .filter(|key| {
                !skip_block_key_check
                    || (!key.starts_with("blocks.") && !key.starts_with("pixel_blocks."))
            })
            .collect();
        if !unused.is_empty() {
            return Err(Error::Msg(format!(
                "iris: the backbone checkpoint carries {} key(s) the configured architecture does \
                 not consume (first: {}); config.yaml and model.safetensors disagree",
                unused.len(),
                unused[0]
            )));
        }
        let stray = w.unconsumed_residuals();
        if !stray.is_empty() {
            return Err(Error::Msg(format!(
                "iris: adapter target(s) {stray:?} are not projections of this backbone's graph"
            )));
        }
        let p = cfg.patch_size;
        crate::nn::expect_dims(
            "s_embedder.proj.weight",
            dit.s_embedder.logical_shape()?,
            (cfg.hidden_size, p * p * input_channels),
        )?;
        crate::nn::expect_dims(
            "pixel_embedder.proj.weight",
            dit.pixel_proj.logical_shape()?,
            (cfg.pixel.hidden_size, input_channels),
        )?;
        Ok(dit)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute
    }

    /// Bytes the loaded parameters hold — every tensor the build handed a module, at the width it
    /// is resident in (GGML blocks for a packed projection on a quantized tier), summed from the
    /// tensors as they were built. Adapter residuals are an overlay and are not counted.
    pub fn resident_weight_bytes(&self) -> u64 {
        self.resident_weight_bytes
    }

    /// Whether any projection is GGML-packed (a quantized tier).
    pub fn is_quantized(&self) -> bool {
        self.s_embedder.quant_dtype().is_some()
            || match &self.blocks {
                IrisBlocks::Resident { blocks, .. } => blocks.iter().any(|block| match block {
                    Block::Dual(b) => b.proj_x.quant_dtype().is_some(),
                    Block::Single(b) => b.attn_proj.quant_dtype().is_some(),
                }),
                IrisBlocks::Streamed(streamed) => streamed.quant.is_some(),
            }
    }

    /// Whether trunk and pixel blocks stream per window via [`CandleBlockStack`].
    pub fn is_streamed(&self) -> bool {
        matches!(self.blocks, IrisBlocks::Streamed(_))
    }

    fn block_stack_layout(&self) -> BlockStackLayout {
        let streamable = self.is_streamed();
        BlockStackLayout::new(
            "iris_3b",
            vec![
                BlockGroupLayout::new(
                    "blocks",
                    "blocks.",
                    BlockGroupKind::DoubleStream,
                    self.trunk_depth(),
                )
                .with_streamable(streamable),
                BlockGroupLayout::new(
                    "pixel_blocks",
                    "pixel_blocks.",
                    BlockGroupKind::SingleStream,
                    self.pixel_depth(),
                )
                .with_streamable(streamable),
            ],
        )
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Device of a parameter retained by the loaded backbone, for explicit residency proofs.
    #[cfg(feature = "model-inference-proof")]
    pub fn resident_device(&self) -> &Device {
        self.y_pos_embedding.device()
    }

    /// `TimestepEmbedder`: sinusoid bank (period `timestep_max_period`, 256 frequencies, cos‖sin)
    /// → Linear → SiLU → Linear. `t` is model time `[B]` f32 → `[B, 1, D]`.
    fn timestep_embedding(&self, t: &Tensor) -> Result<Tensor> {
        let freqs = iris::timestep_freqs(self.cfg.timestep_max_period);
        let n = freqs.len();
        let b = t.dim(0)?;
        let freqs = Tensor::from_vec(freqs, (1, n), &self.device)?;
        let phase = t
            .to_dtype(DType::F32)?
            .reshape((b, 1))?
            .broadcast_mul(&freqs)?;
        let emb = Tensor::cat(&[phase.cos()?, phase.sin()?], 1)?;
        let h = self.t_mlp2.forward(&self.t_mlp0.forward(&emb)?.silu()?)?;
        Ok(h.reshape((b, 1, ()))?)
    }

    /// `LayerwiseTextEmbedder.forward(y, mask)` (`y` `[B, T, L, Dt]`) → `[B, T, D]` f32.
    pub fn text_adapter(&self, text: &TextBatch) -> Result<Tensor> {
        let (b, t, layers, dt) = text.states.dims4()?;
        if text.mask.len() != b || text.mask.iter().any(|m| m.len() != t) {
            return Err(Error::Msg(format!(
                "iris: text mask must be [{b}, {t}] for states {:?}",
                text.states.dims()
            )));
        }
        let y_ad = &self.y_embedder;
        let mut y = text
            .states
            .to_dtype(DType::F32)?
            .reshape((b * t, layers, dt))?;
        for block in &y_ad.layer_blocks {
            let h = block
                .attn
                .forward(&block.norm1.forward(&y)?, None, None, self.compute)?;
            y = add(&y, &h)?;
            let m = block
                .mlp2
                .forward(&block.mlp0.forward(&block.norm2.forward(&y)?)?.silu()?)?;
            y = add(&y, &m)?;
        }
        // layer_pool: Linear(L → 1) over the layer axis.
        let pooled = y_ad
            .layer_pool
            .forward(&y.transpose(1, 2)?.contiguous()?)?
            .reshape((b, t, dt))?;
        // refiner (TransformerTextEmbedder): keys masked, every query keeps its own position.
        let key_mask = key_padding_mask(text.mask, t, &self.device)?;
        let mut y = y_ad.proj.forward(&pooled)?;
        for block in &y_ad.blocks {
            let h = block.attn.forward(
                &block.norm1.forward(&y)?,
                None,
                Some(&key_mask),
                self.compute,
            )?;
            y = add(&y, &h)?;
            y = add(&y, &block.mlp.forward(&block.norm2.forward(&y)?)?)?;
        }
        y_ad.norm.forward(&y)
    }

    /// The fixed full-resolution 2D sincos table of `PixelEmbedder` (`[H, W, hidden]` f32), cached.
    fn pixel_pos(&self, height: usize, width: usize) -> Result<Tensor> {
        let dim = self.cfg.pixel.hidden_size;
        if !candle_gen::train::policy::cache_enabled() {
            if self.training_geometry_admission {
                candle_gen::train::flow_match::check_preparation_memory(
                    "Iris position",
                    height as u64 * width as u64 * dim as u64 * 4,
                    0,
                    candle_gen::train::flow_match::device_training_budget_bytes(
                        &self.device,
                        "Iris position",
                    ),
                )?;
            }
            return Ok(Tensor::from_vec(
                iris::pixel_sincos_table(height, width, dim),
                (height, width, dim),
                &self.device,
            )?);
        }
        let key = vec![height as u64, width as u64, dim as u64];
        let mut cache = candle_gen::lock_recover(&self.geometry.0);
        if let Some((cached, table)) = &cache.position {
            if *cached == key && table.device().same_device(&self.device) {
                return Ok(table.clone());
            }
        }
        let bytes = height as u64 * width as u64 * dim as u64 * 4;
        if self.training_geometry_admission {
            candle_gen::train::flow_match::check_preparation_memory(
                "Iris position",
                bytes,
                0,
                candle_gen::train::flow_match::device_training_budget_bytes(
                    &self.device,
                    "Iris position",
                ),
            )?;
        }
        let data = iris::pixel_sincos_table(height, width, dim);
        let table = Tensor::from_vec(data, (height, width, dim), &self.device)?;
        cache.position = Some((key, table.clone()));
        Ok(table)
    }

    /// Predict the flow velocity `[B, C, H, W]` (f32) for noisy pixels `x` at model time `t` `[B]`.
    pub fn forward(&self, x: &Tensor, t: &Tensor, text: &TextBatch) -> Result<Tensor> {
        self.forward_hooked(x, t, text, &mut NoHooks)
    }

    /// [`Self::forward`] under NAG (SW-7519): the negative caption joins the trunk's text stream and
    /// every trunk attention runs the shared NAG op, guiding only the image rows. `None` is exactly
    /// [`Self::forward`].
    pub fn forward_nag(
        &self,
        x: &Tensor,
        t: &Tensor,
        text: &TextBatch,
        nag: Option<NagText<'_>>,
    ) -> Result<Tensor> {
        self.forward_inner(x, t, text, &mut NoHooks, nag)
    }

    /// [`Self::forward`] with `hooks` around every trunk and pixel block — the training forward's
    /// seam for activation-checkpointing regions and the REPA feature capture (sc-25689). With
    /// [`NoHooks`] it is exactly the inference forward.
    pub fn forward_hooked(
        &self,
        x: &Tensor,
        t: &Tensor,
        text: &TextBatch,
        hooks: &mut dyn ForwardHooks,
    ) -> Result<Tensor> {
        self.forward_inner(x, t, text, hooks, None)
    }

    fn forward_inner(
        &self,
        x: &Tensor,
        t: &Tensor,
        text: &TextBatch,
        hooks: &mut dyn ForwardHooks,
        nag: Option<NagText<'_>>,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, c, h, w) = x.dims4()?;
        let p = cfg.patch_size;
        if c != self.input_channels {
            return Err(Error::Msg(format!(
                "iris: input has {c} channels, the backbone embeds {}",
                self.input_channels
            )));
        }
        if h % p != 0 || w % p != 0 {
            return Err(Error::Msg(format!(
                "iris: input {h}x{w} is not divisible by patch_size {p}"
            )));
        }
        let (hp, wp) = (h / p, w / p);
        let n_patches = hp * wp;
        let ts = text.states.dims();
        if ts[0] != b || ts[1] != cfg.text_len {
            return Err(Error::Msg(format!(
                "iris: text states {ts:?} do not match batch {b} / text_len {}",
                cfg.text_len
            )));
        }

        // F.unfold(x, p, stride=p).transpose(1, 2): channel-major patch vectors, row-major patches.
        let patches = x
            .reshape((b, c, hp, p, wp, p))?
            .permute((0, 2, 4, 1, 3, 5))?
            .contiguous()?
            .reshape((b, n_patches, c * p * p))?;
        let mut s = self.s_embedder.forward(&patches)?;
        let t_emb = hooks.timestep(self.timestep_embedding(t)?)?;
        let cond = t_emb.silu()?;

        let y = self.text_adapter(text)?;
        let n_txt = y.dim(1)?;
        let pos = self
            .y_pos_embedding
            .reshape((1, (), cfg.hidden_size))?
            .narrow(1, 0, n_txt)?;
        let mut y = add(&y, &pos)?;
        // NAG (SW-7519): the negative caption follows the caption in the text stream.
        let trunk_nag = match nag {
            None => None,
            Some(nag) => {
                let negative = self.text_adapter(&nag.text)?;
                if negative.dims() != y.dims() {
                    return Err(Error::Msg(format!(
                        "iris: NAG negative caption {:?} does not match the caption {:?}",
                        negative.dims(),
                        y.dims()
                    )));
                }
                let negative = add(&negative, &pos)?;
                y = cat(&[&y, &negative], 1)?;
                Some(TrunkNag::new(n_txt, n_patches, n_txt, nag.config.clone())?)
            }
        };

        let head_dim = cfg.hidden_size / cfg.num_heads;
        let square = cfg.rope_aspect == "square";
        let rope_img = self.cached_rope(
            0,
            head_dim,
            hp,
            wp,
            cfg.rope_theta as f32,
            cfg.rope_scale as f32,
            square,
        )?;
        let rope_txt = self.cached_rope(
            1,
            head_dim,
            1,
            n_txt,
            cfg.text_rope_theta as f32,
            1.0,
            false,
        )?;

        let core_img = self.core_img.forward(&cond)?;
        let core_txt = self
            .core_txt
            .as_ref()
            .map(|core| core.forward(&cond))
            .transpose()?;
        let (core_img, core_txt) = hooks.trunk_conditioning(core_img, core_txt)?;
        let ctx = TrunkCtx {
            rope_img,
            rope_txt,
            heads: cfg.num_heads,
            kv_heads: cfg.num_kv_heads.unwrap_or(cfg.num_heads),
            nag: trunk_nag,
        };
        match &self.blocks {
            IrisBlocks::Resident { .. } => {
                for i in 0..self.cfg.depth {
                    (s, y) =
                        hooks.trunk_block(self, i, &ctx, &s, &y, &core_img, core_txt.as_ref())?;
                }
            }
            IrisBlocks::Streamed(streamed) => {
                let stack = CandleBlockStack::new(self.block_stack_layout())?;
                let stack_cfg =
                    BlockStackConfig::windowed(streamed.window_size).with_cancel_per_block(true);
                let cancel = candle_gen::gen_core::CancelFlag::default();
                let ((next_s, _next_y), _) = candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &stack_cfg,
                    &cancel,
                    (s, y),
                    &mut NoopBlockHooks,
                    || {
                        if streamed.prefix.is_empty() {
                            Checkpoint::open(&streamed.path, &self.device)
                        } else {
                            Checkpoint::open_prefixed(
                                &streamed.path,
                                &self.device,
                                &streamed.prefix,
                            )
                        }
                    },
                    |view, index| {
                        let loader = Loader {
                            weights: view,
                            compute: self.compute,
                            quant: streamed.quant,
                        };
                        Self::load_trunk_block_inner(&loader, cfg, index)
                    },
                    |blk, (s_state, y_state), _kv, _bctx| {
                        self.run_trunk_block_ref(
                            blk,
                            &ctx,
                            &s_state,
                            &y_state,
                            &core_img,
                            core_txt.as_ref(),
                        )
                    },
                )?;
                s = next_s;
            }
        }

        // timestep re-fused into every patch token
        let s = add(&t_emb, &s)?.silu()?;
        let s_cond = hooks.pixel_conditioning(s.reshape((b * n_patches, ()))?)?;

        // PixelEmbedder: per-pixel Linear + full-resolution sincos, grouped per patch.
        let tokens = self
            .pixel_proj
            .forward(&x.permute((0, 2, 3, 1))?.contiguous()?)?;
        let pos = self.pixel_pos(h, w)?.to_dtype(tokens.dtype())?;
        let tokens = tokens.broadcast_add(&pos)?;
        let pix = cfg.pixel.hidden_size;
        let mut pixels = tokens
            .reshape((b, hp, p, wp, p, pix))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b * n_patches, p * p, pix))?;
        let pix_head = cfg.pixel.attn_hidden_size / cfg.pixel.num_heads;
        let rope_pix = self.cached_rope(
            2,
            pix_head,
            hp,
            wp,
            cfg.rope_theta as f32,
            cfg.rope_scale as f32,
            square,
        )?;
        let pctx = PixelCtx {
            rope_pix,
            batch: b,
            n_patches,
        };
        match &self.blocks {
            IrisBlocks::Resident { .. } => {
                for i in 0..self.cfg.pixel.depth {
                    pixels = hooks.pixel_block(self, i, &pctx, &pixels, &s_cond)?;
                }
            }
            IrisBlocks::Streamed(streamed) => {
                let stack = CandleBlockStack::new(self.block_stack_layout())?;
                let stack_cfg =
                    BlockStackConfig::windowed(streamed.window_size).with_cancel_per_block(true);
                let cancel = candle_gen::gen_core::CancelFlag::default();
                let (next_pixels, _) = candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    1,
                    &stack_cfg,
                    &cancel,
                    pixels,
                    &mut NoopBlockHooks,
                    || {
                        if streamed.prefix.is_empty() {
                            Checkpoint::open(&streamed.path, &self.device)
                        } else {
                            Checkpoint::open_prefixed(
                                &streamed.path,
                                &self.device,
                                &streamed.prefix,
                            )
                        }
                    },
                    |view, index| {
                        let loader = Loader {
                            weights: view,
                            compute: self.compute,
                            quant: streamed.quant,
                        };
                        Self::load_pixel_block_inner(&loader, cfg, index)
                    },
                    |blk, state, _kv, _bctx| {
                        self.pit(
                            blk,
                            &state,
                            &s_cond,
                            &pctx.rope_pix,
                            pctx.batch,
                            pctx.n_patches,
                        )
                    },
                )?;
                pixels = next_pixels;
            }
        }
        let out = self
            .final_linear
            .forward(&self.final_norm.forward(&pixels)?)?;
        // fold: [B·L, p·p, C] → [B, C, H, W] (C = model.in_channels, whatever x carried)
        let c_out = cfg.in_channels;
        Ok(out
            .reshape((b, hp, wp, p, p, c_out))?
            .permute((0, 5, 1, 3, 2, 4))?
            .contiguous()?
            .reshape((b, c_out, h, w))?
            .to_dtype(DType::F32)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn dual(
        &self,
        blk: &DualBlock,
        x: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: &Tensor,
        rope_img: &Rope,
        rope_txt: &Rope,
        heads: usize,
        kv_heads: usize,
        nag: Option<&TrunkNag>,
    ) -> Result<(Tensor, Tensor)> {
        let mx = blk.mod_img.chunks(core_img)?;
        let my = blk.mod_txt.chunks(core_txt)?;
        let hx = blk.norm_x1.rms_modulate(x, &mx[0], &mx[1])?;
        let hy = blk.norm_y1.rms_modulate(y, &my[0], &my[1])?;
        let (qx, kx, vx) = blk.qkv_x.project(&hx, heads, kv_heads)?;
        let (qy, ky, vy) = blk.qkv_y.project(&hy, heads, kv_heads)?;
        let qx = rope_img.apply(&blk.q_norm_x.forward(&qx)?)?;
        let kx = rope_img.apply(&blk.k_norm_x.forward(&kx)?)?;
        let qy = rope_text(rope_txt, &blk.q_norm_y.forward(&qy)?, nag)?;
        let ky = rope_text(rope_txt, &blk.k_norm_y.forward(&ky)?, nag)?;
        let q = join_rows(&qy, &qx, nag)?;
        let k = join_rows(&ky, &kx, nag)?;
        let v = join_rows(&vy, &vx, nag)?;
        let out = match nag {
            None => attention(&q, &k, &v, self.compute, None)?,
            Some(nag) => attention_nag(&q, &k, &v, self.compute, nag.attn())?,
        };
        let n_txt = y.dim(1)?;
        let (out_y, out_x) = split_rows(&out, n_txt, nag)?;

        let out_x = mul(&out_x, &sigmoid(&blk.gate_x.forward(&hx)?)?)?;
        let attn_x = blk.proj_x.forward(&out_x)?;
        let mut x = add(x, &mul(&mx[2], &blk.attn_post_norm_x.forward(&attn_x)?)?)?;
        let mlp_in = blk.norm_x2.rms_modulate(&x, &mx[3], &mx[4])?;
        x = add(
            &x,
            &mul(
                &mx[5],
                &blk.mlp_post_norm_x.forward(&blk.mlp_x.forward(&mlp_in)?)?,
            )?,
        )?;
        let Some(text) = &blk.text else {
            return Ok((x, y.clone()));
        };
        let out_y = mul(&out_y, &sigmoid(&text.gate.forward(&hy)?)?)?;
        let attn_y = text.proj.forward(&out_y)?;
        let mut y = add(y, &mul(&my[2], &text.attn_post_norm.forward(&attn_y)?)?)?;
        let mlp_in = text.norm2.rms_modulate(&y, &my[3], &my[4])?;
        y = add(
            &y,
            &mul(
                &my[5],
                &text.mlp_post_norm.forward(&text.mlp.forward(&mlp_in)?)?,
            )?,
        )?;
        Ok((x, y))
    }

    #[allow(clippy::too_many_arguments)]
    fn single(
        &self,
        blk: &SingleBlock,
        x: &Tensor,
        y: &Tensor,
        core: &Tensor,
        rope_img: &Rope,
        rope_txt: &Rope,
        heads: usize,
        kv_heads: usize,
        nag: Option<&TrunkNag>,
    ) -> Result<(Tensor, Tensor)> {
        let m = blk.modulation.chunks(core)?;
        let n_txt = y.dim(1)?;
        let tokens = join_rows(y, x, nag)?;
        let h = blk.norm1.rms_modulate(&tokens, &m[0], &m[1])?;
        let (q, k, v) = blk.qkv.project(&h, heads, kv_heads)?;
        let q = blk.q_norm.forward(&q)?;
        let k = blk.k_norm.forward(&k)?;
        let (qy, qx) = split_rows(&q, n_txt, nag)?;
        let (ky, kx) = split_rows(&k, n_txt, nag)?;
        let q = join_rows(&rope_text(rope_txt, &qy, nag)?, &rope_img.apply(&qx)?, nag)?;
        let k = join_rows(&rope_text(rope_txt, &ky, nag)?, &rope_img.apply(&kx)?, nag)?;
        let mut attn = match nag {
            None => attention(&q, &k, &v, self.compute, None)?,
            Some(nag) => attention_nag(&q, &k, &v, self.compute, nag.attn())?,
        };
        let (mut h, mut tokens) = (h, tokens);
        if !blk.text_out {
            attn = split_rows(&attn, n_txt, nag)?.1;
            h = split_rows(&h, n_txt, nag)?.1;
            tokens = x.clone();
        }
        let attn = mul(&attn, &sigmoid(&blk.attn_gate.forward(&h)?)?)?;
        let attn = blk.attn_post_norm.forward(&blk.attn_proj.forward(&attn)?)?;
        let tokens = add(&tokens, &mul(&m[2], &attn)?)?;
        let mlp = blk
            .mlp
            .forward(&blk.norm2.rms_modulate(&tokens, &m[3], &m[4])?)?;
        let tokens = add(&tokens, &mul(&m[5], &blk.mlp_post_norm.forward(&mlp)?)?)?;
        if !blk.text_out {
            return Ok((tokens, y.clone()));
        }
        let (y, x) = split_rows(&tokens, n_txt, nag)?;
        Ok((x, y))
    }

    fn pit(
        &self,
        blk: &PitBlock,
        x: &Tensor,
        cond: &Tensor,
        rope: &Rope,
        batch: usize,
        n_patches: usize,
    ) -> Result<Tensor> {
        let (rows, ppp, pix) = x.dims3()?;
        let mods = blk.adaln.forward(cond)?.reshape((rows, ppp, ()))?;
        let m = chunk_last(&mods, 4)?; // post: (scale1, shift1, scale2, shift2)
                                       // global attention at patch granularity
        let compact = blk
            .compress
            .forward(&blk.norm1.forward(x)?.reshape((rows, ppp * pix))?)?;
        let attn = blk.attn.forward(
            &compact.reshape((batch, n_patches, ()))?,
            Some(rope),
            None,
            self.compute,
        )?;
        let expanded = blk
            .expand
            .forward(&attn.reshape((rows, ()))?)?
            .reshape((rows, ppp, pix))?;
        let x = add(x, &modulate(&expanded, &m[1], &m[0])?)?;
        let mlp = blk
            .fc2
            .forward(&blk.fc1.forward(&blk.norm2.forward(&x)?)?.gelu_erf()?)?;
        add(&x, &modulate(&mlp, &m[3], &m[2])?)
    }
}

// =============================================================================================
// Training seams (sc-25689): per-block hooks
// =============================================================================================

/// What a trunk block reads besides its own weights in one forward.
#[derive(Clone)]
pub struct TrunkCtx {
    rope_img: Rope,
    rope_txt: Rope,
    heads: usize,
    kv_heads: usize,
    /// NAG over the joint rows (SW-7519); `None` on every training forward.
    nag: Option<TrunkNag>,
}

/// What a PiT block reads besides its own weights in one forward.
#[derive(Clone)]
pub struct PixelCtx {
    rope_pix: Rope,
    batch: usize,
    n_patches: usize,
}

/// Hooks around the blocks and shared conditioning of [`IrisDiT::forward_hooked`]. The defaults
/// move conditioning tensors unchanged and run the backbone's own blocks: the inference forward.
pub trait ForwardHooks {
    fn timestep(&mut self, embedding: Tensor) -> Result<Tensor> {
        Ok(embedding)
    }

    fn trunk_conditioning(
        &mut self,
        image: Tensor,
        text: Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        Ok((image, text))
    }

    fn pixel_conditioning(&mut self, conditioning: Tensor) -> Result<Tensor> {
        Ok(conditioning)
    }

    #[allow(clippy::too_many_arguments)]
    fn trunk_block(
        &mut self,
        dit: &IrisDiT,
        i: usize,
        ctx: &TrunkCtx,
        s: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        dit.run_trunk_block(i, ctx, s, y, core_img, core_txt)
    }

    fn pixel_block(
        &mut self,
        dit: &IrisDiT,
        i: usize,
        ctx: &PixelCtx,
        pixels: &Tensor,
        s_cond: &Tensor,
    ) -> Result<Tensor> {
        dit.run_pixel_block(i, ctx, pixels, s_cond)
    }
}

/// The inference forward's hooks: none.
pub struct NoHooks;

impl ForwardHooks for NoHooks {}

impl IrisDiT {
    /// Trunk blocks.
    pub fn trunk_depth(&self) -> usize {
        match &self.blocks {
            IrisBlocks::Resident { blocks, .. } => blocks.len(),
            IrisBlocks::Streamed(streamed) => streamed.trunk_depth,
        }
    }

    /// PiT blocks.
    pub fn pixel_depth(&self) -> usize {
        match &self.blocks {
            IrisBlocks::Resident { pixel_blocks, .. } => pixel_blocks.len(),
            IrisBlocks::Streamed(streamed) => streamed.pixel_depth,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_block_ref(
        &self,
        blk: &Block,
        ctx: &TrunkCtx,
        s: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        match blk {
            Block::Dual(blk) => {
                let core_txt = core_txt.ok_or_else(|| {
                    Error::Msg("iris: a dual-stream block needs the text modulation core".into())
                })?;
                self.dual(
                    blk,
                    s,
                    y,
                    core_img,
                    core_txt,
                    &ctx.rope_img,
                    &ctx.rope_txt,
                    ctx.heads,
                    ctx.kv_heads,
                    ctx.nag.as_ref(),
                )
            }
            Block::Single(blk) => self.single(
                blk,
                s,
                y,
                core_img,
                &ctx.rope_img,
                &ctx.rope_txt,
                ctx.heads,
                ctx.kv_heads,
                ctx.nag.as_ref(),
            ),
        }
    }

    /// Run this backbone's trunk block `i` on `(s, y)`.
    pub fn run_trunk_block(
        &self,
        i: usize,
        ctx: &TrunkCtx,
        s: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let IrisBlocks::Resident { blocks, .. } = &self.blocks else {
            return Err(Error::Msg(
                "iris: run_trunk_block requires a resident IrisDiT".into(),
            ));
        };
        self.run_trunk_block_ref(&blocks[i], ctx, s, y, core_img, core_txt)
    }

    /// Run this backbone's PiT block `i`.
    pub fn run_pixel_block(
        &self,
        i: usize,
        ctx: &PixelCtx,
        pixels: &Tensor,
        s_cond: &Tensor,
    ) -> Result<Tensor> {
        let IrisBlocks::Resident { pixel_blocks, .. } = &self.blocks else {
            return Err(Error::Msg(
                "iris: run_pixel_block requires a resident IrisDiT".into(),
            ));
        };
        self.pit(
            &pixel_blocks[i],
            pixels,
            s_cond,
            &ctx.rope_pix,
            ctx.batch,
            ctx.n_patches,
        )
    }

    /// Load a single trunk block `i` from a 1-block [`Checkpoint`] (`SW-7433`).
    pub fn load_trunk_block(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        i: usize,
    ) -> Result<TrunkBlock> {
        let l = Loader {
            weights: w,
            compute,
            quant: None,
        };
        Ok(TrunkBlock(Self::load_trunk_block_inner(&l, cfg, i)?))
    }

    /// Load a single pixel block `i` from a 1-block [`Checkpoint`] (`SW-7433`).
    pub fn load_pixel_block(
        w: &Checkpoint,
        cfg: &ModelConfig,
        compute: DType,
        i: usize,
    ) -> Result<PixelBlock> {
        let l = Loader {
            weights: w,
            compute,
            quant: None,
        };
        Ok(PixelBlock(Self::load_pixel_block_inner(&l, cfg, i)?))
    }

    /// Run a caller-staged [`TrunkBlock`] (`SW-7433`).
    pub fn run_external_trunk_block(
        &self,
        blk: &TrunkBlock,
        ctx: &TrunkCtx,
        s: &Tensor,
        y: &Tensor,
        core_img: &Tensor,
        core_txt: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        match &blk.0 {
            Block::Dual(b) => {
                let core_txt = core_txt.ok_or_else(|| {
                    Error::Msg("iris: a dual-stream block needs the text modulation core".into())
                })?;
                self.dual(
                    b,
                    s,
                    y,
                    core_img,
                    core_txt,
                    &ctx.rope_img,
                    &ctx.rope_txt,
                    ctx.heads,
                    ctx.kv_heads,
                    ctx.nag.as_ref(),
                )
            }
            Block::Single(b) => self.single(
                b,
                s,
                y,
                core_img,
                &ctx.rope_img,
                &ctx.rope_txt,
                ctx.heads,
                ctx.kv_heads,
                ctx.nag.as_ref(),
            ),
        }
    }

    /// Run a caller-staged [`PixelBlock`] (`SW-7433`).
    pub fn run_external_pixel_block(
        &self,
        blk: &PixelBlock,
        ctx: &PixelCtx,
        pixels: &Tensor,
        s_cond: &Tensor,
    ) -> Result<Tensor> {
        self.pit(
            &blk.0,
            pixels,
            s_cond,
            &ctx.rope_pix,
            ctx.batch,
            ctx.n_patches,
        )
    }
}

/// Opaque single trunk block staged on demand during 1-block-window training (`SW-7433`).
pub struct TrunkBlock(Block);

/// Opaque single pixel block staged on demand during 1-block-window training (`SW-7433`).
pub struct PixelBlock(PitBlock);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_backbone_and_chunked_attention_parity() {
        let dev = Device::Cpu;
        let backbone_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-iris/tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&backbone_dir).unwrap();
        let weights_path = backbone_dir.join(gen_core_iris::BACKBONE_WEIGHTS_FILE);
        let ckpt = Checkpoint::open(&weights_path, &dev).unwrap();
        let resident = IrisDiT::from_checkpoint(&ckpt, &cfg.model, DType::F32, &dev).unwrap();
        let streamed = IrisDiT::from_checkpoint_streamed(
            &weights_path,
            "",
            &cfg.model,
            DType::F32,
            &dev,
            cfg.model.in_channels,
            None,
            1,
        )
        .unwrap();
        assert!(!resident.is_streamed());
        assert!(streamed.is_streamed());

        let side = cfg.model.patch_size * 2;
        let x = Tensor::randn(0f32, 0.5f32, (1, cfg.model.in_channels, side, side), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();
        let text_len = cfg.model.text_len;
        let states = Tensor::randn(
            0f32,
            0.5f32,
            (
                1,
                text_len,
                cfg.text_encoder.hidden_layers.len(),
                cfg.model.text_dim,
            ),
            &dev,
        )
        .unwrap();
        let mask = vec![vec![1i32; text_len]];
        let text = TextBatch {
            states: &states,
            mask: &mask,
        };

        let want = resident.forward(&x, &t, &text).unwrap();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let got =
            crate::nn::with_attention_budget(Some(16), &cancel, || streamed.forward(&x, &t, &text))
                .unwrap();
        let max_diff = (&want - &got)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "iris resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::tests::resident_vs_optimized_streamed_backbone_and_chunked_attention_parity");
    }

    // ── NAG (SW-7519) ─────────────────────────────────────────────────────────────────────

    fn nag_config() -> NagConfig {
        NagConfig {
            negative_prompt: "blur".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn nag_layout_keeps_each_caption_in_its_own_branch() {
        use candle_gen::gen_core::nag::NagBranch;
        let layout = nag_layout(3, 4, 3).unwrap();
        assert_eq!(layout.target_rows(), 4);
        assert_eq!(layout.query_ranges(NagBranch::Positive), vec![0..7]);
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..7]);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![3..10]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![3..10]);
        assert!(nag_layout(3, 4, 0).is_err());
    }

    #[test]
    fn joint_rows_put_the_negative_caption_last_and_split_back() {
        let dev = Device::Cpu;
        let text = Tensor::arange(0f32, 5., &dev)
            .unwrap()
            .reshape((1, 5, 1))
            .unwrap();
        let image = Tensor::arange(10f32, 13., &dev)
            .unwrap()
            .reshape((1, 3, 1))
            .unwrap();
        let nag = TrunkNag::new(3, 3, 2, nag_config()).unwrap();
        let joint = join_rows(&text, &image, Some(&nag)).unwrap();
        assert_eq!(
            joint.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [0., 1., 2., 10., 11., 12., 3., 4.]
        );
        let (t, i) = split_rows(&joint, 5, Some(&nag)).unwrap();
        assert_eq!(max_diff(&t, &text), 0.0);
        assert_eq!(max_diff(&i, &image), 0.0);
        // Without NAG the rows are the native `[text, image]`.
        let plain = join_rows(&text, &image, None).unwrap();
        assert_eq!(
            plain.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [0., 1., 2., 3., 4., 10., 11., 12.]
        );
    }

    #[test]
    fn negative_caption_rope_restarts_at_the_origin() {
        let dev = Device::Cpu;
        let rope = Rope::line_1d(8, 3, 10_000.0, &dev).unwrap();
        let caption = Tensor::randn(0f32, 1., (1, 3, 2, 8), &dev).unwrap();
        let negative = Tensor::randn(0f32, 1., (1, 3, 2, 8), &dev).unwrap();
        let nag = TrunkNag::new(3, 4, 3, nag_config()).unwrap();
        let both = cat(&[&caption, &negative], 1).unwrap();
        let roped = rope_text(&rope, &both, Some(&nag)).unwrap();
        let (p, n) = split_at(&roped, 1, 3).unwrap();
        assert_eq!(max_diff(&p, &rope.apply(&caption).unwrap()), 0.0);
        assert_eq!(max_diff(&n, &rope.apply(&negative).unwrap()), 0.0);
    }

    /// The trunk's grouped-query attention under NAG with the caption as its own negative is the
    /// ordinary attention over `[caption, image]`: the shared op sees the expanded heads and the
    /// default scale of [`attention`].
    #[test]
    fn nag_attention_with_equal_captions_is_ordinary_attention() {
        let dev = Device::Cpu;
        let (text, image, heads, kv, d) = (3, 5, 4, 2, 8);
        let draw = |rows, h| Tensor::randn(0f32, 1., (1, rows, h, d), &dev).unwrap();
        let (qt, kt, vt) = (draw(text, heads), draw(text, kv), draw(text, kv));
        let (qi, ki, vi) = (draw(image, heads), draw(image, kv), draw(image, kv));
        let ordinary = attention(
            &cat(&[&qt, &qi], 1).unwrap(),
            &cat(&[&kt, &ki], 1).unwrap(),
            &cat(&[&vt, &vi], 1).unwrap(),
            DType::F32,
            None,
        )
        .unwrap();
        let nag = TrunkNag::new(text, image, text, nag_config()).unwrap();
        let joint = |t: &Tensor, i: &Tensor| cat(&[t, i, t], 1).unwrap();
        let guided = attention_nag(
            &joint(&qt, &qi),
            &joint(&kt, &ki),
            &joint(&vt, &vi),
            DType::F32,
            nag.attn(),
        )
        .unwrap();
        assert_eq!(guided.dims(), [1, 2 * text + image, heads * d]);
        let d = max_diff(&guided.narrow(1, 0, text + image).unwrap(), &ordinary);
        assert!(d < 1e-5, "{d}");
        let d = max_diff(
            &guided.narrow(1, text + image, text).unwrap(),
            &ordinary.narrow(1, 0, text).unwrap(),
        );
        assert!(d < 1e-5, "{d}");
    }

    /// Compares each NAG trunk block with the ordinary block of each caption alone: caption rows
    /// match their own prompt, the image rows are guided.
    struct BlockRows {
        checked: usize,
        guided: bool,
    }

    impl ForwardHooks for BlockRows {
        fn trunk_block(
            &mut self,
            dit: &IrisDiT,
            i: usize,
            ctx: &TrunkCtx,
            s: &Tensor,
            y: &Tensor,
            core_img: &Tensor,
            core_txt: Option<&Tensor>,
        ) -> Result<(Tensor, Tensor)> {
            let out = dit.run_trunk_block(i, ctx, s, y, core_img, core_txt)?;
            let nag = ctx.nag.as_ref().expect("a NAG forward");
            let plain = TrunkCtx {
                nag: None,
                ..ctx.clone()
            };
            let (y_pos, y_neg) = split_at(y, 1, nag.text_rows)?;
            let (s_pos, out_pos) = dit.run_trunk_block(i, &plain, s, &y_pos, core_img, core_txt)?;
            let (_, out_neg) = dit.run_trunk_block(i, &plain, s, &y_neg, core_img, core_txt)?;
            let (got_pos, got_neg) = split_at(&out.1, 1, nag.text_rows)?;
            let (dp, dn) = (max_diff(&got_pos, &out_pos), max_diff(&got_neg, &out_neg));
            assert!(dp < 1e-4 && dn < 1e-4, "block {i} caption rows: {dp} {dn}");
            self.guided |= max_diff(&out.0, &s_pos) > 1e-4;
            self.checked += 1;
            Ok(out)
        }
    }

    /// The learned proof (SW-7519) on the tiny Iris fixture (dual and single blocks, grouped-query
    /// heads): NAG off is the ordinary forward bit for bit; the caption as its own negative reproduces
    /// it; a real negative caption moves the image while every block's caption rows equal their own
    /// prompt's ordinary block, with the final block keeping or dropping its text; and the bounded
    /// and block-streamed forwards agree with the resident one.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_image_rows_of_the_tiny_iris_dit() {
        let dev = Device::Cpu;
        let backbone_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-iris/tests/fixtures/tiny-snapshot/iris");
        let cfg = gen_core_iris::IrisConfig::from_dir(&backbone_dir).unwrap();
        let weights_path = backbone_dir.join(gen_core_iris::BACKBONE_WEIGHTS_FILE);
        let ckpt = Checkpoint::open(&weights_path, &dev).unwrap();
        let dit = IrisDiT::from_checkpoint(&ckpt, &cfg.model, DType::F32, &dev).unwrap();
        let config = nag_config();

        let side = cfg.model.patch_size * 2;
        let x = Tensor::randn(0f32, 0.5f32, (1, cfg.model.in_channels, side, side), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();
        let text_len = cfg.model.text_len;
        let layers = cfg.text_encoder.hidden_layers.len();
        let draw = || {
            Tensor::randn(
                0f32,
                0.5f32,
                (1, text_len, layers, cfg.model.text_dim),
                &dev,
            )
            .unwrap()
        };
        let (caption, negative) = (draw(), draw());
        let mut mask = vec![1i32; text_len];
        mask[text_len - 2..].fill(0);
        let mask = vec![mask];
        let text = |states| TextBatch {
            states,
            mask: &mask,
        };
        let nag = |states| {
            Some(NagText {
                text: text(states),
                config: &config,
            })
        };

        let ordinary = dit.forward(&x, &t, &text(&caption)).unwrap();
        assert_eq!(
            max_diff(
                &dit.forward_nag(&x, &t, &text(&caption), None).unwrap(),
                &ordinary
            ),
            0.0,
            "NAG off is the ordinary forward"
        );
        let same = dit
            .forward_nag(&x, &t, &text(&caption), nag(&caption))
            .unwrap();
        let d = max_diff(&same, &ordinary);
        assert!(d < 1e-4, "identical captions: {d}");
        let guided = dit
            .forward_nag(&x, &t, &text(&caption), nag(&negative))
            .unwrap();
        assert!(
            max_diff(&guided, &ordinary) > 1e-4,
            "NAG must move the image"
        );

        let mut rows = BlockRows {
            checked: 0,
            guided: false,
        };
        dit.forward_inner(&x, &t, &text(&caption), &mut rows, nag(&negative))
            .unwrap();
        assert_eq!(rows.checked, cfg.model.depth);
        assert!(rows.guided, "the image rows are guided");

        // A final block that drops its text output.
        let mut dropped = cfg.model.clone();
        dropped.final_block_text = "drop".into();
        let dit_drop = IrisDiT::from_checkpoint(&ckpt, &dropped, DType::F32, &dev).unwrap();
        let mut rows = BlockRows {
            checked: 0,
            guided: false,
        };
        dit_drop
            .forward_inner(&x, &t, &text(&caption), &mut rows, nag(&negative))
            .unwrap();
        assert_eq!(rows.checked, cfg.model.depth);
        let d = max_diff(
            &dit_drop
                .forward_nag(&x, &t, &text(&caption), nag(&caption))
                .unwrap(),
            &dit_drop.forward(&x, &t, &text(&caption)).unwrap(),
        );
        assert!(d < 1e-4, "identical captions, dropped final text: {d}");

        let cancel = candle_gen::gen_core::CancelFlag::default();
        let bounded = crate::nn::with_attention_budget(Some(16), &cancel, || {
            dit.forward_nag(&x, &t, &text(&caption), nag(&negative))
        })
        .unwrap();
        let d = max_diff(&bounded, &guided);
        assert!(d < 1e-5, "bounded NAG: {d}");
        let streamed = IrisDiT::from_checkpoint_streamed(
            &weights_path,
            "",
            &cfg.model,
            DType::F32,
            &dev,
            cfg.model.in_channels,
            None,
            1,
        )
        .unwrap();
        let d = max_diff(
            &streamed
                .forward_nag(&x, &t, &text(&caption), nag(&negative))
                .unwrap(),
            &guided,
        );
        assert!(d < 1e-5, "streamed NAG: {d}");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED dit::tests::nag_guides_only_image_rows_of_the_tiny_iris_dit"
        );
    }
}
