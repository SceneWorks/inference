//! Qwen3.6 vision encoder (`Qwen3_5VisionModel`, `model_type` `qwen3_5_vision`) — story sc-7634
//! (the candle mirror of mlx-llm sc-7698).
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
//!   output (one token per merged 2×2 block) is what the decoder consumes (no separate projector; the
//!   merger already outputs the text hidden size).
//!
//! Attention is per **frame** (`grid_t × grid_h·grid_w` patches): a single image is one fully
//! bidirectional block; multiple images/frames get a block-diagonal mask from `vision_cu_seqlens`.
//! Compute follows the SigLIP path — the bf16 checkpoint weights are promoted to **f32** on load and
//! the tower runs in f32 against the f32-preprocessed patches.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_checkpoint::MappedWeights;
use candle_core::quantized::QTensor;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use candle_layers::attention::{
    attention_budget_from_usize, AttentionOp, AttentionPlan, ATTN_SCORES_BUDGET,
};
use candle_layers::quant::{DenseLinear, PackedConfig, QLinear};
use candle_layers::stored_ggml::{
    qtensor_from_stored, stored_block_tensor, stored_ggml_mmap_geometry, stored_ggml_mmap_host,
};
use candle_nn::ops::softmax_last_dim;

use crate::error::{Error, Result};
use crate::primitives::nn::{gelu, gelu_erf, layer_norm};
use crate::primitives::projection::Projection;
use crate::primitives::rope::apply_rope;
use crate::primitives::Weights;

/// Compute precision of the Qwen3-VL / Qwen3.5 vision tower on the dense f32 path.
pub const VISION_DTYPE: DType = DType::F32;
/// Default LayerNorm epsilon (`nn.LayerNorm(..., eps=1e-6)`).
pub const DEFAULT_NORM_EPS: f32 = 1e-6;
/// Default vision rotary base (`Qwen3_5VisionRotaryEmbedding(theta=10000.0)`).
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;

#[derive(Clone, Copy)]
enum PatchWeightLayout {
    ChannelsFirst,
    MlxChannelsLast,
}

/// Geometry of the Qwen-VL vision tower (`vision_config`). Shared by Qwen3.6 (`qwen3_5`) and
/// Qwen3-VL (`qwen3_vl`); the latter additionally taps intermediate encoder layers for DeepStack.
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
    /// Encoder layer indices whose hidden states are tapped, merged, and fed into the first decoder
    /// layers (Qwen3-VL DeepStack — e.g. `[8, 16, 24]`); empty ⇒ no DeepStack (plain Qwen3.6 tower).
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

/// Lazy mmap checkpoint reader for the Qwen3-VL / Qwen3.5 vision tower. Only requested vision
/// tensors materialize, so a multi-shard VLM snapshot (e.g. MiniMax-H3's 66.7 GB 14-shard text
/// encoder where all 351 vision tensors sit in shard 14) never stages unused language shards.
pub struct Qwen35VisionWeights {
    mapped: MappedWeights,
    device: Device,
    packed: Option<PackedConfig>,
}

fn read_packed_config(dir: &Path) -> Result<Option<PackedConfig>> {
    let path = dir.join("config.json");
    let text = match crate::__model_input_reader!(
        std::fs::read_to_string(&path),
        "crates/llm/candle-llm/src/models/qwen35_vision.rs::read_packed_config::std::fs::read_to_string",
        ArtifactInput,
        &path,
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    ) {
        Ok(t) => t,
        Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(Error::Msg(format!("read {}: {e}", path.display())));
        }
    };
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Error::Config(format!("parse {} (corrupt snapshot?): {e}", path.display())))?;
    Ok(PackedConfig::from_config(&v))
}

fn sorted_safetensors(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    if files.is_empty() {
        return Err(Error::Msg(format!(
            "Qwen3-VL vision: no .safetensors files in {}",
            dir.display()
        )));
    }
    files.sort();
    Ok(files)
}

impl Qwen35VisionWeights {
    /// Open all `*.safetensors` shards in `dir` via lazy mmap (headers only; tensors load on demand).
    pub fn from_dir(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let files = sorted_safetensors(dir)?;
        Self::open(&files, dir, device)
    }

    /// Open a single `.safetensors` file via lazy mmap.
    pub fn from_file(file: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let file = file.as_ref();
        Self::open(
            &[file.to_owned()],
            file.parent().unwrap_or_else(|| Path::new(".")),
            device,
        )
    }

    fn open(files: &[PathBuf], dir: &Path, device: &Device) -> Result<Self> {
        let mapped = match Weights::checkpoint_source(files, device)? {
            Ok(source) => MappedWeights::Checkpoint(source),
            Err(plain) => MappedWeights::Plain(plain),
        };
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "candle-llm::models::qwen35_vision::Qwen35VisionWeights::open",
            crate::model_input_proof::InputRole::ModelWeights,
            files,
        );
        Ok(Self {
            mapped,
            device: device.clone(),
            packed: read_packed_config(dir)?,
        })
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn packed(&self) -> Option<PackedConfig> {
        self.packed
    }

    fn contains(&self, name: &str) -> bool {
        self.mapped.mmap().get(name).is_ok()
    }

    fn get_native(&self, name: &str) -> Result<Tensor> {
        Ok(self.mapped.mmap().load(name, &self.device)?)
    }

    fn get_f32(&self, name: &str) -> Result<Tensor> {
        Ok(self.mapped.read(name, VISION_DTYPE, &self.device)?)
    }

    fn mmap(&self) -> &MmapedSafetensors {
        self.mapped.mmap()
    }

    fn vector_len(&self, name: &str) -> Result<usize> {
        match self.mapped.mmap().get(name)?.shape() {
            [n] => Ok(*n),
            shape => Err(Error::Config(format!(
                "{name}: expected a vector, got {shape:?}"
            ))),
        }
    }

    fn vision_projection(
        &self,
        base: &str,
        bias: bool,
        shape: Option<&[usize]>,
    ) -> Result<candle_nn::Linear> {
        Ok(self
            .mapped
            .linear_shaped(base, bias, VISION_DTYPE, &self.device, shape)?)
    }
}

/// Refuse a packed or stored-GGML tensor at a loader that has no packed path (sc-14980).
fn require_dense(w: &Qwen35VisionWeights, base: &str, why: &str) -> Result<()> {
    if w.packed().is_some() && stored_ggml_mmap_geometry(w.mmap(), base).is_some() {
        return Err(Error::Msg(format!(
            "Qwen3-VL: `{base}.weight` is a stored GGML block tensor, but it is loaded by a \
             dense-only path ({why}). Reading GGML blocks as floats is silent garbage (sc-14980), \
             so this snapshot is refused rather than rendered."
        )));
    }
    if w.packed().is_some() && w.contains(&format!("{base}.scales")) {
        return Err(Error::Msg(format!(
            "Qwen3-VL: `{base}` has a `.scales` sibling in a packed component, but it is loaded by a \
             dense-only path — the MLX converter's `TE_DENSE_BY_POLICY` keeps `patch_embed.proj`, \
             `pos_embed` and every norm dense in EVERY tier ({why}). Reading its u32 codes as floats \
             is silent garbage (sc-14980), so this snapshot is refused rather than rendered."
        )));
    }
    Ok(())
}

/// Load one vision projection from a lazy mapped snapshot: stored GGML block tensor, MLX affine
/// packed triple (`{base}.scales` + `.biases` + U32 `.weight`), or dense f32.
fn mapped_vision_projection(
    w: &Qwen35VisionWeights,
    base: &str,
    bias: bool,
    shape: Option<[usize; 2]>,
) -> Result<Projection> {
    let weight_key = format!("{base}.weight");
    let scales_key = format!("{base}.scales");
    if w.packed().is_some() {
        if let Some(stored) = stored_ggml_mmap_host(w.mmap(), "Qwen3-VL vision", base)? {
            if let Some([out, inp]) = shape {
                let decoded = stored_block_tensor(&stored).map(|(_, rows, cols)| [rows, cols]);
                if decoded != Some([out, inp]) {
                    return Err(Error::Msg(format!(
                        "Qwen3-VL vision `{base}`: stored GGML blocks decode to {decoded:?}, \
                         expected [{out}, {inp}]"
                    )));
                }
            }
            let dense_bias = bias
                .then(|| w.get_f32(&format!("{base}.bias")))
                .transpose()?;
            let qt = qtensor_from_stored(&stored, w.device())?;
            let ql = QLinear::from_qtensor_dequant(Arc::new(qt), dense_bias);
            return Projection::from_qlinear(&ql);
        }
    }
    if let (Some(cfg), true) = (w.packed(), w.contains(&scales_key)) {
        let wq = w.get_native(&weight_key)?;
        if wq.dtype() != DType::U32 {
            return Err(Error::Msg(format!(
                "Qwen3-VL vision `{base}`: `{scales_key}` marks this projection packed, but \
                 `{weight_key}` loaded as {:?} rather than U32 — the packed code stream must reach \
                 the repack at its native width, and a float cast has already destroyed it",
                wq.dtype()
            )));
        }
        let scales = w.get_f32(&scales_key)?;
        let biases = w.get_f32(&format!("{base}.biases"))?;
        let dense_bias = bias
            .then(|| w.get_f32(&format!("{base}.bias")))
            .transpose()?;
        let ql = QLinear::from_packed_gs(
            &wq,
            &scales,
            &biases,
            dense_bias,
            cfg.group_size as usize,
            w.device(),
        )?;
        return Projection::from_qlinear(&ql);
    }
    let lin = w.vision_projection(base, bias, shape.as_ref().map(|s| s.as_slice()))?;
    Projection::from_qlinear(&QLinear::Dense(DenseLinear::Linear(lin)))
}

/// The `Conv3d` patch embedding, loaded as a reshaped `[hidden, C·T·P·P]` linear (kernel == stride ==
/// patch ⇒ each patch is an independent dot product over its flattened pixels).
struct PatchEmbed(Projection);

impl PatchEmbed {
    /// `pixel_values` `[num_patches, C·T·P·P]` → `[num_patches, hidden]`.
    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        __model_proof_output!(self.0.forward(pixel_values))
    }
}

/// One pre-norm transformer block: `h += attn(norm1(h)); h += mlp(norm2(h))`.
struct VisionBlock {
    n1_w: Tensor,
    n1_b: Tensor,
    n2_w: Tensor,
    n2_b: Tensor,
    qkv: Projection,
    proj: Projection,
    fc1: Projection,
    fc2: Projection,
}

impl VisionBlock {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        num_heads: usize,
        head_dim: usize,
        norm_eps: f64,
        cu_seqlens: &[usize],
        attention_scores: usize,
    ) -> Result<Tensor> {
        let y = __model_proof_output!(layer_norm(x, &self.n1_w, &self.n1_b, norm_eps))?;
        let x = x.broadcast_add(&self.attn(
            &y,
            cos,
            sin,
            num_heads,
            head_dim,
            cu_seqlens,
            attention_scores,
        )?)?;
        let y = __model_proof_output!(layer_norm(&x, &self.n2_w, &self.n2_b, norm_eps))?;
        Ok(x.broadcast_add(&self.mlp(&y)?)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        num_heads: usize,
        head_dim: usize,
        cu_seqlens: &[usize],
        attention_scores: usize,
    ) -> Result<Tensor> {
        let n = x.dim(0)?;
        let hidden = num_heads * head_dim;
        // Fused QKV → [n, 3, heads, head_dim] → three [1, n, heads, head_dim].
        let qkv = self.qkv.forward(x)?.reshape((n, 3, num_heads, head_dim))?;
        let pick = |i: usize| -> Result<Tensor> {
            Ok(qkv
                .narrow(1, i, 1)?
                .contiguous()?
                .reshape((1, n, num_heads, head_dim))?)
        };
        // RoPE expects [batch, seq, heads, head_dim]; cos/sin [1, n, head_dim] broadcast over heads.
        let q =
            apply_rope(&pick(0)?.to_dtype(DType::F32)?, cos, sin, false)?.to_dtype(x.dtype())?;
        let k =
            apply_rope(&pick(1)?.to_dtype(DType::F32)?, cos, sin, false)?.to_dtype(x.dtype())?;
        let v = pick(2)?;
        // → [heads, n, head_dim] for windowed-slice budgeted SDPA (O(N·w) memory + sc-11154
        // query-row chunking guard on high-resolution inputs).
        let q = q.transpose(1, 2)?.squeeze(0)?.contiguous()?;
        let k = k.transpose(1, 2)?.squeeze(0)?.contiguous()?;
        let v = v.transpose(1, 2)?.squeeze(0)?.contiguous()?;
        let scale = (head_dim as f64).powf(-0.5);
        let out = AttentionOp::attend_windowed_cu_seqlens(
            &q,
            &k,
            &v,
            cu_seqlens,
            scale,
            softmax_last_dim,
            AttentionPlan::budgeted(attention_budget_from_usize(attention_scores)),
        )?;
        let out = out.transpose(0, 1)?.contiguous()?.reshape((n, hidden))?;
        self.proj.forward(&out)
    }

    fn mlp(&self, x: &Tensor) -> Result<Tensor> {
        // `gelu_pytorch_tanh` — candle's `gelu` is the tanh approximation.
        let h = gelu(&self.fc1.forward(x)?)?;
        self.fc2.forward(&h)
    }
}

/// The `spatial_merge_size²` patch merger → `out_hidden_size`. The main merger (pooler output) norms
/// over `hidden` then reshapes; a DeepStack merger norms **after** the reshape, over `merge_dim`
/// (`use_postshuffle_norm` — its `norm` weights are sized `merge_dim` accordingly).
struct PatchMerger {
    norm_w: Tensor,
    norm_b: Tensor,
    fc1: Projection,
    fc2: Projection,
    merge_dim: usize,
    use_postshuffle_norm: bool,
}

impl PatchMerger {
    /// `[num_patches, hidden]` → `[num_patches / merge², out_hidden]`. With `use_postshuffle_norm`,
    /// adjacent `merge²` patches are concatenated first and the LayerNorm runs over `merge_dim`;
    /// otherwise the per-patch LayerNorm over `hidden` runs first, then the reshape.
    fn forward(&self, x: &Tensor, norm_eps: f64) -> Result<Tensor> {
        let m = if self.use_postshuffle_norm {
            let grouped = x.reshape(((), self.merge_dim))?;
            __model_proof_output!(layer_norm(&grouped, &self.norm_w, &self.norm_b, norm_eps))?
        } else {
            __model_proof_output!(layer_norm(x, &self.norm_w, &self.norm_b, norm_eps))?
                .reshape(((), self.merge_dim))?
        };
        // `nn.GELU()` default = exact erf — candle's `gelu_erf`.
        let m = gelu_erf(&self.fc1.forward(&m)?)?;
        self.fc2.forward(&m)
    }
}

/// The output of [`Qwen35VisionModel::forward_with_deepstack`]: the final per-patch hidden states,
/// the merged `pooler_output` the decoder splices in, and the per-tap DeepStack feature sets
/// (Qwen3-VL — empty for a plain Qwen3.6 tower).
pub struct Qwen35VisionOutput {
    pub last_hidden_state: Tensor,
    pub pooler_output: Tensor,
    pub deepstack_features: Vec<Tensor>,
}

pub type Qwen3VLVisionConfig = Qwen35VisionConfig;
pub type Qwen3VLVisionOutput = Qwen35VisionOutput;
pub type Qwen3VLVisionModel = Qwen35VisionModel;

/// A loaded Qwen-VL vision tower (Qwen3.6 / Qwen3-VL — identical architecture; Qwen3-VL adds the
/// DeepStack tap mergers).
pub struct Qwen35VisionModel {
    patch_embed: PatchEmbed,
    pos_embed: Tensor,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    deepstack_mergers: Vec<PatchMerger>,
    cfg: Qwen35VisionConfig,
    /// The most attention scores a block computes at once.
    attention_scores: usize,
}

impl Qwen35VisionModel {
    /// Load from a checkpoint. `prefix` points at the visual tower module — `model.visual` for the
    /// `qwen3_5` checkpoint. Weights are promoted to f32 (the SigLIP vision path).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: Qwen35VisionConfig) -> Result<Self> {
        Self::from_weights_dtype(w, prefix, cfg, DType::F32)
    }

    /// Load with explicit compute precision, including pre-resolved projection operators.
    pub fn from_weights_dtype(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
        dtype: DType,
    ) -> Result<Self> {
        Self::from_weights_layout(
            w,
            prefix,
            cfg,
            PatchWeightLayout::ChannelsFirst,
            None,
            dtype,
        )
    }

    /// Load the dense Bonsai MLX vision tower. MLX stores its Conv3d kernel channels-last as
    /// `[out, temporal, height, width, channels]`; the processor flattens patches in the upstream
    /// PyTorch `[channels, temporal, height, width]` order, so the one layout conversion happens at
    /// load time before the kernel is reshaped into a matrix.
    pub fn from_mlx_weights(w: &Weights, prefix: &str, cfg: Qwen35VisionConfig) -> Result<Self> {
        Self::from_weights_layout(
            w,
            prefix,
            cfg,
            PatchWeightLayout::MlxChannelsLast,
            None,
            DType::F32,
        )
    }

    /// Construct from a strict GGUF projector mapping. Block-quantized matrices are removed from
    /// `packed` and remain compact behind `QMatMul`; dense matrices have already been placed in
    /// `weights`. Every supplied packed key must be consumed, making an incomplete or misspelled
    /// mapping fail closed rather than silently substituting a dense path.
    pub(crate) fn from_gguf_weights(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
        packed: &mut HashMap<String, QTensor>,
    ) -> Result<Self> {
        let model = Self::from_weights_layout(
            w,
            prefix,
            cfg,
            PatchWeightLayout::ChannelsFirst,
            Some(packed),
            DType::F32,
        )?;
        if let Some(name) = packed.keys().next() {
            return Err(Error::Config(format!(
                "unused quantized vision projector tensor {name}"
            )));
        }
        Ok(model)
    }

    /// Build from a lazy-mmapped [`Qwen35VisionWeights`] set (`{prefix}.*`, e.g. `"model.visual"`
    /// or `"visual"`), supporting dense f32, MLX affine packed triples, and stored GGML block
    /// tensors while enforcing `require_dense` on `patch_embed.proj`, `pos_embed`, and every norm
    /// (`sc-14980`).
    pub fn from_mapped_weights(
        w: &Qwen35VisionWeights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
    ) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        let load_ln = |base: &str| -> Result<(Tensor, Tensor)> {
            require_dense(
                w,
                base,
                "a LayerNorm is a 1-D affine pair, not a projection",
            )?;
            Ok((
                w.get_f32(&format!("{base}.weight"))?,
                w.get_f32(&format!("{base}.bias"))?,
            ))
        };

        let patch_base = p("patch_embed.proj");
        require_dense(
            w,
            &patch_base,
            "this 5-D conv fold cannot read a packed code stream anyway, sc-9410",
        )?;
        let patch_lin = w.vision_projection(
            &patch_base,
            true,
            Some(&[
                cfg.hidden_size as usize,
                cfg.in_channels as usize,
                cfg.temporal_patch_size as usize,
                cfg.patch_size as usize,
                cfg.patch_size as usize,
            ]),
        )?;
        let patch_embed = PatchEmbed(Projection::from_qlinear(&QLinear::Dense(
            DenseLinear::Linear(patch_lin),
        ))?);

        let hidden = cfg.hidden_size as usize;
        let blocks = (0..cfg.depth)
            .map(|i| {
                let b = |leaf: &str| p(&format!("blocks.{i}.{leaf}"));
                let inner = w.vector_len(&b("mlp.linear_fc1.bias"))?;
                let (n1_w, n1_b) = load_ln(&b("norm1"))?;
                let (n2_w, n2_b) = load_ln(&b("norm2"))?;
                Ok(VisionBlock {
                    n1_w,
                    n1_b,
                    n2_w,
                    n2_b,
                    qkv: mapped_vision_projection(
                        w,
                        &b("attn.qkv"),
                        true,
                        Some([3 * hidden, hidden]),
                    )?,
                    proj: mapped_vision_projection(
                        w,
                        &b("attn.proj"),
                        true,
                        Some([hidden, hidden]),
                    )?,
                    fc1: mapped_vision_projection(
                        w,
                        &b("mlp.linear_fc1"),
                        true,
                        Some([inner, hidden]),
                    )?,
                    fc2: mapped_vision_projection(
                        w,
                        &b("mlp.linear_fc2"),
                        true,
                        Some([hidden, inner]),
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let merge_dim = cfg.merge_dim() as usize;
        let out_hidden = cfg.out_hidden_size as usize;
        let load_merger = |stem: String, use_postshuffle_norm: bool| -> Result<PatchMerger> {
            let m = |leaf: &str| format!("{stem}.{leaf}");
            let (norm_w, norm_b) = load_ln(&m("norm"))?;
            Ok(PatchMerger {
                norm_w,
                norm_b,
                fc1: mapped_vision_projection(
                    w,
                    &m("linear_fc1"),
                    true,
                    Some([merge_dim, merge_dim]),
                )?,
                fc2: mapped_vision_projection(
                    w,
                    &m("linear_fc2"),
                    true,
                    Some([out_hidden, merge_dim]),
                )?,
                merge_dim,
                use_postshuffle_norm,
            })
        };

        let merger = load_merger(p("merger"), false)?;
        let deepstack_mergers = (0..cfg.deepstack_visual_indexes.len())
            .map(|i| load_merger(p(&format!("deepstack_merger_list.{i}")), true))
            .collect::<Result<Vec<_>>>()?;

        let pos_base = p("pos_embed");
        require_dense(
            w,
            &pos_base,
            "it is an interpolated position table, read densely and never projected",
        )?;
        let pos_embed = w.get_f32(&format!("{pos_base}.weight"))?;

        Ok(Self {
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
            cfg,
            attention_scores: ATTN_SCORES_BUDGET,
        })
    }

    fn from_weights_layout(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35VisionConfig,
        patch_layout: PatchWeightLayout,
        mut packed: Option<&mut HashMap<String, QTensor>>,
        dtype: DType,
    ) -> Result<Self> {
        let p = |leaf: &str| join(prefix, leaf);
        let req = |k: String| -> Result<Tensor> { Ok(w.require(&k)?.to_dtype(dtype)?) };
        let opt = |k: String| -> Result<Option<Tensor>> {
            match w.optional(&k)? {
                Some(t) => Ok(Some(t.to_dtype(w.parameter_dtype(&k, dtype))?)),
                None => Ok(None),
            }
        };
        let mut projection = |weight_name: String, bias_name: String| -> Result<Projection> {
            let bias = opt(bias_name)?;
            if let Some(qtensor) = packed.as_deref_mut().and_then(|p| p.remove(&weight_name)) {
                Projection::load_qtensor(qtensor, bias)
            } else {
                w.linear(&weight_name, dtype, bias)
            }
        };

        // Conv3d weight `[hidden, C, T, P, P]` → reshaped `[hidden, C·T·P·P]` linear.
        let key = p("patch_embed.proj.weight");
        let bias = opt(p("patch_embed.proj.bias"))?;
        let rows = cfg.hidden_size as usize;
        let cols = cfg.patch_in() as usize;
        let patch = cfg.patch_size as usize;
        let patch_shape = [
            rows,
            cfg.in_channels as usize,
            cfg.temporal_patch_size as usize,
            patch,
            patch,
        ];
        let native = match patch_layout {
            PatchWeightLayout::ChannelsFirst if w.shape(&key) == Some(&[rows, cols][..]) => {
                w.checkpoint_projection(&key, dtype, w.tensor_device(&key)?, bias.clone())?
            }
            PatchWeightLayout::ChannelsFirst => {
                w.native_flattened_projection(&key, &patch_shape, dtype, bias.clone())?
            }
            PatchWeightLayout::MlxChannelsLast => None,
        };
        let patch_embed = PatchEmbed(match native {
            Some(op) => op,
            None => {
                let weight = req(key)?;
                let weight = match patch_layout {
                    PatchWeightLayout::ChannelsFirst => weight,
                    PatchWeightLayout::MlxChannelsLast => weight.permute((0, 4, 1, 2, 3))?,
                };
                Projection::load_with_bias(weight.reshape((rows, cols))?, bias, None)?
            }
        });
        let pos_embed = req(p("pos_embed.weight"))?;

        let blocks = (0..cfg.depth)
            .map(|i| {
                let b = |leaf: &str| p(&format!("blocks.{i}.{leaf}"));
                Ok(VisionBlock {
                    n1_w: req(b("norm1.weight"))?,
                    n1_b: req(b("norm1.bias"))?,
                    n2_w: req(b("norm2.weight"))?,
                    n2_b: req(b("norm2.bias"))?,
                    qkv: projection(b("attn.qkv.weight"), b("attn.qkv.bias"))?,
                    proj: projection(b("attn.proj.weight"), b("attn.proj.bias"))?,
                    fc1: projection(b("mlp.linear_fc1.weight"), b("mlp.linear_fc1.bias"))?,
                    fc2: projection(b("mlp.linear_fc2.weight"), b("mlp.linear_fc2.bias"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let merge_dim = cfg.merge_dim() as usize;
        let mut load_merger = |stem: String, use_postshuffle_norm: bool| -> Result<PatchMerger> {
            let m = |leaf: &str| format!("{stem}.{leaf}");
            Ok(PatchMerger {
                norm_w: req(m("norm.weight"))?,
                norm_b: req(m("norm.bias"))?,
                fc1: projection(m("linear_fc1.weight"), m("linear_fc1.bias"))?,
                fc2: projection(m("linear_fc2.weight"), m("linear_fc2.bias"))?,
                merge_dim,
                use_postshuffle_norm,
            })
        };

        let merger = load_merger(p("merger"), false)?;
        // The DeepStack tap mergers (`deepstack_merger_list.{i}`) norm post-shuffle (over merge_dim).
        let deepstack_mergers = (0..cfg.deepstack_visual_indexes.len())
            .map(|i| load_merger(p(&format!("deepstack_merger_list.{i}")), true))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
            cfg,
            attention_scores: ATTN_SCORES_BUDGET,
        })
    }

    /// The tensors of a published encoder of this geometry.
    pub fn required_keys(prefix: &str, cfg: &Qwen35VisionConfig) -> Vec<String> {
        let mut modules = vec!["patch_embed.proj".to_owned()];
        for block in 0..cfg.depth {
            modules.extend(
                [
                    "norm1",
                    "norm2",
                    "attn.qkv",
                    "attn.proj",
                    "mlp.linear_fc1",
                    "mlp.linear_fc2",
                ]
                .map(|module| format!("blocks.{block}.{module}")),
            );
        }
        let taps = 0..cfg.deepstack_visual_indexes.len();
        for merger in std::iter::once("merger".to_owned())
            .chain(taps.map(|tap| format!("deepstack_merger_list.{tap}")))
        {
            modules.extend(["norm", "linear_fc1", "linear_fc2"].map(|m| format!("{merger}.{m}")));
        }
        let mut keys = vec![join(prefix, "pos_embed.weight")];
        for module in modules {
            keys.extend(["weight", "bias"].map(|p| join(prefix, &format!("{module}.{p}"))));
        }
        keys
    }

    /// The most attention scores a block computes at once.
    pub(crate) fn attention_scores(&self) -> usize {
        self.attention_scores
    }

    /// The tower geometry.
    pub fn config(&self) -> &Qwen35VisionConfig {
        &self.cfg
    }

    #[cfg(test)]
    pub(crate) fn has_quantized_projections(&self) -> bool {
        self.blocks.iter().any(|block| {
            block.qkv.is_quantized()
                || block.proj.is_quantized()
                || block.fc1.is_quantized()
                || block.fc2.is_quantized()
        }) || self.merger.fc1.is_quantized()
            || self.merger.fc2.is_quantized()
            || self
                .deepstack_mergers
                .iter()
                .any(|merger| merger.fc1.is_quantized() || merger.fc2.is_quantized())
    }

    /// Encode preprocessed `pixel_values` `[total_patches, C·T·P·P]` for the images described by
    /// `grid_thw` (per image `[t, h, w]` in patch units) → `[total_patches / merge², out_hidden]`,
    /// one embedding per merged `merge×merge` block, in the same merge-block order the preprocessor
    /// emits patches.
    pub fn forward(&self, pixel_values: &Tensor, grid_thw: &[[i32; 3]]) -> Result<Tensor> {
        Ok(self
            .forward_with_deepstack(pixel_values, grid_thw)?
            .pooler_output)
    }

    /// Encode like [`Self::forward`] but also return the per-tap **DeepStack** feature sets
    /// (Qwen3-VL): at each `deepstack_visual_indexes` encoder layer the running hidden states are
    /// run through the corresponding DeepStack merger, yielding one `[total_patches / merge²,
    /// out_hidden]` feature set per tap (in tap order). Empty for a Qwen3.6 tower (no taps).
    pub fn forward_with_deepstack(
        &self,
        pixel_values: &Tensor,
        grid_thw: &[[i32; 3]],
    ) -> Result<Qwen35VisionOutput> {
        self.forward_within(pixel_values, grid_thw, self.attention_scores)
    }

    /// [`Self::forward_with_deepstack`], computing at most `attention_scores` attention scores at
    /// once.
    pub(crate) fn forward_within(
        &self,
        pixel_values: &Tensor,
        grid_thw: &[[i32; 3]],
        attention_scores: usize,
    ) -> Result<Qwen35VisionOutput> {
        let cfg = &self.cfg;
        let merge = cfg.spatial_merge_size;
        let head_dim = cfg.head_dim() as usize;
        let n = pixel_values.dim(0)? as i32;
        let device = pixel_values.device();

        // Patch embed + bilinearly-resampled learned position embedding.
        let mut hs = self
            .patch_embed
            .forward(&pixel_values.to_dtype(self.pos_embed.dtype())?)?;
        let pos = self.position_embeds(grid_thw, n)?.to_dtype(hs.dtype())?;
        hs = hs.broadcast_add(&pos)?;

        // 2-D rotary tables and per-frame cumulative sequence lengths.
        let pos_ids = vision_position_ids(grid_thw, merge);
        let (cos, sin) = vision_rotary(&pos_ids, cfg.head_dim(), cfg.rope_theta, device)?;
        let cu: Vec<usize> = vision_cu_seqlens(grid_thw)
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let norm_eps = cfg.norm_eps as f64;

        let mut deepstack_features = Vec::with_capacity(self.deepstack_mergers.len());
        for (layer_num, blk) in self.blocks.iter().enumerate() {
            crate::decode::cancel::check_canceled()?;
            hs = blk.forward(
                &hs,
                &cos,
                &sin,
                cfg.num_heads as usize,
                head_dim,
                norm_eps,
                &cu,
                attention_scores,
            )?;
            if let Some(tap) = cfg
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_num)
            {
                deepstack_features.push(self.deepstack_mergers[tap].forward(&hs, norm_eps)?);
            }
        }
        let pooler_output = self.merger.forward(&hs, norm_eps)?;
        Ok(Qwen35VisionOutput {
            last_hidden_state: hs,
            pooler_output,
            deepstack_features,
        })
    }

    /// Gather + bilinearly weight the learned position table for the image grid → `[total_patches,
    /// hidden]` (the `(pos_embed(indices) * weights).sum(0)` of the reference).
    fn position_embeds(&self, grid_thw: &[[i32; 3]], n: i32) -> Result<Tensor> {
        let device = self.pos_embed.device();
        let hidden = self.cfg.hidden_size as usize;
        let (idx, wts) = vision_bilinear(
            grid_thw,
            self.cfg.grid_per_side(),
            self.cfg.spatial_merge_size,
        );
        let idx_u: Vec<u32> = idx.iter().map(|&x| x as u32).collect();
        let idx_arr = Tensor::from_vec(idx_u, (4 * n as usize,), device)?;
        let gathered = self
            .pos_embed
            .index_select(&idx_arr, 0)?
            .reshape((4, n as usize, hidden))?;
        let w_arr = Tensor::from_vec(wts, (4, n as usize, 1), device)?;
        Ok(__model_proof_output!(gathered.to_dtype(DType::F32)?.broadcast_mul(&w_arr))?.sum(0)?)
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
fn vision_rotary(
    pos_ids: &[(i32, i32)],
    head_dim: i32,
    theta: f32,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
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
    let shape = (1usize, n, head_dim as usize);
    Ok((
        Tensor::from_vec(cos, shape, device)?,
        Tensor::from_vec(sin, shape, device)?,
    ))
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
    use std::collections::HashMap;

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
        // Mirrors the oracle generator (/tmp/gen_vision.py).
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

    /// End-to-end encoder vs the reference `Qwen3_5VisionModel.forward` (patch embed → bilinear pos
    /// embed → 2-D rotary blocks → merger). Built through the real [`Qwen35VisionModel::from_weights`]
    /// loader (incl. the Conv3d→linear patch-weight reshape). The same framework-independent fixture as
    /// the mlx-llm port (sc-7698); candle CPU runs the patches in exact f32, so the match is tight.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn encoder_matches_qwen3_5_vision_reference() {
        let j = oracle();
        let cfg = test_cfg();
        let grid: Vec<[i32; 3]> = {
            let g = arr_i32(&j, "grid_thw");
            vec![[g[0], g[1], g[2]]]
        };
        let n = (grid[0][0] * grid[0][1] * grid[0][2]) as usize;
        let dev = Device::Cpu;

        let mut m: HashMap<String, Tensor> = HashMap::new();
        let mut put = |key: &str, k: &str, shape: &[usize]| {
            m.insert(
                key.to_string(),
                Tensor::from_vec(arr(&j, k), shape.to_vec(), &dev).unwrap(),
            );
        };
        let (hid, inter, out_h) = (
            cfg.hidden_size as usize,
            cfg.intermediate_size as usize,
            cfg.out_hidden_size as usize,
        );
        let merge_dim = cfg.merge_dim() as usize;
        // Patch embed weight stored 5-D (as in the real checkpoint) → loader reshapes it.
        put(
            "model.visual.patch_embed.proj.weight",
            "patch_w",
            &[
                hid,
                cfg.in_channels as usize,
                cfg.temporal_patch_size as usize,
                cfg.patch_size as usize,
                cfg.patch_size as usize,
            ],
        );
        put("model.visual.patch_embed.proj.bias", "patch_b", &[hid]);
        put(
            "model.visual.pos_embed.weight",
            "pos_embed",
            &[cfg.num_position_embeddings as usize, hid],
        );
        for i in 0..cfg.depth {
            let pre = format!("model.visual.blocks.{i}");
            put(&format!("{pre}.norm1.weight"), &format!("b{i}_n1w"), &[hid]);
            put(&format!("{pre}.norm1.bias"), &format!("b{i}_n1b"), &[hid]);
            put(&format!("{pre}.norm2.weight"), &format!("b{i}_n2w"), &[hid]);
            put(&format!("{pre}.norm2.bias"), &format!("b{i}_n2b"), &[hid]);
            put(
                &format!("{pre}.attn.qkv.weight"),
                &format!("b{i}_qkv_w"),
                &[3 * hid, hid],
            );
            put(
                &format!("{pre}.attn.qkv.bias"),
                &format!("b{i}_qkv_b"),
                &[3 * hid],
            );
            put(
                &format!("{pre}.attn.proj.weight"),
                &format!("b{i}_proj_w"),
                &[hid, hid],
            );
            put(
                &format!("{pre}.attn.proj.bias"),
                &format!("b{i}_proj_b"),
                &[hid],
            );
            put(
                &format!("{pre}.mlp.linear_fc1.weight"),
                &format!("b{i}_fc1_w"),
                &[inter, hid],
            );
            put(
                &format!("{pre}.mlp.linear_fc1.bias"),
                &format!("b{i}_fc1_b"),
                &[inter],
            );
            put(
                &format!("{pre}.mlp.linear_fc2.weight"),
                &format!("b{i}_fc2_w"),
                &[hid, inter],
            );
            put(
                &format!("{pre}.mlp.linear_fc2.bias"),
                &format!("b{i}_fc2_b"),
                &[hid],
            );
        }
        put("model.visual.merger.norm.weight", "mg_norm_w", &[hid]);
        put("model.visual.merger.norm.bias", "mg_norm_b", &[hid]);
        put(
            "model.visual.merger.linear_fc1.weight",
            "mg_fc1_w",
            &[merge_dim, merge_dim],
        );
        put(
            "model.visual.merger.linear_fc1.bias",
            "mg_fc1_b",
            &[merge_dim],
        );
        put(
            "model.visual.merger.linear_fc2.weight",
            "mg_fc2_w",
            &[out_h, merge_dim],
        );
        put("model.visual.merger.linear_fc2.bias", "mg_fc2_b", &[out_h]);

        // The published Bonsai MLX artifact stores only the Conv3d kernel channels-last and uses
        // the `vision_tower.*` namespace. Build that exact alternate view from the same oracle so
        // the two native loaders must produce identical features.
        let mut mlx_map = HashMap::new();
        for (name, value) in &m {
            let target = name.replacen("model.visual", "vision_tower", 1);
            let value = if name == "model.visual.patch_embed.proj.weight" {
                value.permute((0, 2, 3, 4, 1)).unwrap()
            } else {
                value.clone()
            };
            mlx_map.insert(target, value);
        }

        let w = Weights::from_map(m, dev.clone());
        let model = Qwen35VisionModel::from_weights(&w, "model.visual", cfg.clone()).unwrap();
        let mlx_weights = Weights::from_map(mlx_map, dev.clone());
        let mlx_model =
            Qwen35VisionModel::from_mlx_weights(&mlx_weights, "vision_tower", cfg.clone()).unwrap();

        let pixel = Tensor::from_vec(arr(&j, "pixel"), (n, cfg.patch_in() as usize), &dev).unwrap();
        let out = model.forward(&pixel, &grid).unwrap();
        let mlx_out = mlx_model.forward(&pixel, &grid).unwrap();
        assert_eq!(out.dims(), &[n / 4, out_h]);

        let mlx_got = mlx_out.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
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
            "vision encoder vs reference: rel err {rel} (max|Δ| {max_abs}, max|exp| {max_mag})"
        );
        assert_eq!(got, mlx_got, "MLX Conv3d layout conversion drifted");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35_vision::tests::encoder_matches_qwen3_5_vision_reference");
    }

    fn qwen3vl_oracle() -> serde_json::Value {
        serde_json::from_str(include_str!("testdata/qwen3vl_vision_oracle.json")).unwrap()
    }

    /// The Qwen3-VL vision config (`vision_config`) parses the DeepStack tap indexes, and the
    /// deterministic host helpers (`cu_seqlens`, 2-D `position_ids`, bilinear indices/weights)
    /// reproduce the real Qwen3-VL HF reference exactly for its grid — the weightless half of the
    /// mlx-llm sc-8073 oracle (the full real-weight pooled + DeepStack parity runs through the
    /// provider e2e on CUDA). The Qwen3-VL ViT IS the Qwen3.6 tower plus DeepStack taps.
    #[test]
    fn qwen3vl_config_and_host_helpers_match_reference() {
        let j = qwen3vl_oracle();
        let cfg = Qwen35VisionConfig::from_json(&serde_json::json!({
            "vision_config": {
                "depth": 27, "hidden_size": 1152, "num_heads": 16, "intermediate_size": 4304,
                "in_channels": 3, "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
                "out_hidden_size": 4096, "num_position_embeddings": 2304,
                "deepstack_visual_indexes": [8, 16, 24]
            }
        }))
        .unwrap();
        assert_eq!(cfg.head_dim(), 72);
        assert_eq!(cfg.grid_per_side(), 48);
        assert_eq!(cfg.patch_in(), 1536);
        assert_eq!(cfg.merge_dim(), 4608);
        assert_eq!(cfg.deepstack_visual_indexes, vec![8, 16, 24]);

        let grid: Vec<[i32; 3]> = {
            let g = arr_i32(&j, "grid_thw");
            vec![[g[0], g[1], g[2]]]
        };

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

        let custom = Qwen35VisionConfig::from_json(&serde_json::json!({
            "vision_config": {
                "depth": 24, "hidden_size": 1024, "num_heads": 16, "intermediate_size": 4096,
                "out_hidden_size": 2560, "num_position_embeddings": 2304,
                "layer_norm_eps": 1e-5, "rope_theta": 20000.0
            }
        }))
        .unwrap();
        assert_eq!(custom.norm_eps, 1e-5);
        assert_eq!(custom.rope_theta, 20_000.0);
    }

    #[test]
    fn mapped_loader_require_dense_guards_refuse_packed_non_projections() {
        let dev = Device::Cpu;
        let prefix = "visual";
        let cfg = Qwen35VisionConfig {
            depth: 1,
            hidden_size: 4,
            num_heads: 2,
            intermediate_size: 4,
            in_channels: 3,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 4,
            num_position_embeddings: 4,
            deepstack_visual_indexes: vec![],
            norm_eps: DEFAULT_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
        };
        let make_dense = || -> HashMap<String, Tensor> {
            let z = |s: &[usize]| Tensor::zeros(s, DType::F32, &dev).unwrap();
            let mut m = HashMap::new();
            m.insert(
                format!("{prefix}.patch_embed.proj.weight"),
                z(&[4, 3, 2, 2, 2]),
            );
            m.insert(format!("{prefix}.patch_embed.proj.bias"), z(&[4]));
            m.insert(format!("{prefix}.pos_embed.weight"), z(&[4, 4]));
            m.insert(format!("{prefix}.blocks.0.norm1.weight"), z(&[4]));
            m.insert(format!("{prefix}.blocks.0.norm1.bias"), z(&[4]));
            m.insert(format!("{prefix}.blocks.0.norm2.weight"), z(&[4]));
            m.insert(format!("{prefix}.blocks.0.norm2.bias"), z(&[4]));
            m.insert(format!("{prefix}.blocks.0.attn.qkv.weight"), z(&[12, 4]));
            m.insert(format!("{prefix}.blocks.0.attn.qkv.bias"), z(&[12]));
            m.insert(format!("{prefix}.blocks.0.attn.proj.weight"), z(&[4, 4]));
            m.insert(format!("{prefix}.blocks.0.attn.proj.bias"), z(&[4]));
            m.insert(
                format!("{prefix}.blocks.0.mlp.linear_fc1.weight"),
                z(&[4, 4]),
            );
            m.insert(format!("{prefix}.blocks.0.mlp.linear_fc1.bias"), z(&[4]));
            m.insert(
                format!("{prefix}.blocks.0.mlp.linear_fc2.weight"),
                z(&[4, 4]),
            );
            m.insert(format!("{prefix}.blocks.0.mlp.linear_fc2.bias"), z(&[4]));
            m.insert(format!("{prefix}.merger.norm.weight"), z(&[4]));
            m.insert(format!("{prefix}.merger.norm.bias"), z(&[4]));
            m.insert(format!("{prefix}.merger.linear_fc1.weight"), z(&[16, 16]));
            m.insert(format!("{prefix}.merger.linear_fc1.bias"), z(&[16]));
            m.insert(format!("{prefix}.merger.linear_fc2.weight"), z(&[4, 16]));
            m.insert(format!("{prefix}.merger.linear_fc2.bias"), z(&[4]));
            m
        };
        let open = |map: &HashMap<String, Tensor>, packed: bool| {
            let dir = tempfile::tempdir().unwrap();
            candle_core::safetensors::save(map, dir.path().join("model.safetensors")).unwrap();
            if packed {
                std::fs::write(
                    dir.path().join("config.json"),
                    r#"{"quantization":{"bits":4,"group_size":32}}"#,
                )
                .unwrap();
            }
            let w = Qwen35VisionWeights::from_dir(dir.path(), &dev).unwrap();
            (dir, w)
        };

        // Dense unmarked control loads cleanly.
        let (_d, w) = open(&make_dense(), false);
        Qwen35VisionModel::from_mapped_weights(&w, prefix, cfg.clone()).unwrap();

        // Each dense-by-policy key is refused when a quantization marker is present.
        for key in ["patch_embed.proj", "blocks.0.norm1", "pos_embed"] {
            let mut m = make_dense();
            m.insert(
                format!("{prefix}.{key}.scales"),
                Tensor::zeros(&[4, 1], DType::F32, &dev).unwrap(),
            );
            m.insert(
                format!("{prefix}.{key}.biases"),
                Tensor::zeros(&[4, 1], DType::F32, &dev).unwrap(),
            );
            let (_d, w) = open(&m, true);
            let err = Qwen35VisionModel::from_mapped_weights(&w, prefix, cfg.clone())
                .err()
                .expect("packed dense-by-policy key must be refused");
            assert!(err.to_string().contains(key), "{err}");
            assert!(err.to_string().contains("sc-14980"), "{err}");

            // Unmarked component ignores stray `.scales` siblings.
            let (_d2, w2) = open(&m, false);
            Qwen35VisionModel::from_mapped_weights(&w2, prefix, cfg.clone()).unwrap();
        }
    }
}
