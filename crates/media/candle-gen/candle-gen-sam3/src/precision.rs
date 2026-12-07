//! Compute precision, selective quantization, and single-source memory pricing for Candle SAM3
//! (OPT-24 / SW-7451).
//!
//! ## Why BF16 + selective Q8 (avoiding `sc-6361`)
//! SAM3's PE vision ViT backbone (~445M params) produces large activations that overflow GGUF's
//! `f16` `q8_1` activation-quantization block scale (`amax / 127 -> inf -> NaN`, `sc-6361`) when
//! folded to `Q8_0`/`Q4_0` via Candle's `QMatMul`. BF16 shares F32's full 8-bit exponent range
//! (`±3.39e38`), so running the PE ViT backbone in BF16 (with F32 norms, softmax, iterative box
//! refinement, and mask post-processing) cuts weight residency ~2× and unlocks CUDA BF16 Tensor
//! Core GEMMs + FlashAttention with zero `sc-6361` overflow risk.
//!
//! For even tighter VRAM budgets (minimum-memory optimized composition), [`Sam3Precision::Bf16SelectiveQ8`]
//! keeps the `sc-6361` PE ViT vision backbone in dense BF16 while folding the CLIP-H text tower,
//! DETR detector, geometry encoder, mask head, and video tracker heads to `Q8_0` (skipping the
//! sub-block-width projections with `in_features % 32 != 0`).
//!
//! ## Single-source memory contract
//! [`estimate_sam3_memory`] and [`estimate_sam3_memory_for_device`] derive resident weight bytes
//! and peak working-set bytes directly from the shipped `facebook/sam3` layer configs
//! ([`Sam3VisionConfig`], [`Sam3TextConfig`], [`Sam3DetrConfig`], [`Sam3GeometryConfig`], and the
//! tracker architecture), so SceneWorks `person_segment_sam3_candle.rs` and admission pricing stay
//! single-source.

use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::Quant;

use crate::config::{Sam3DetrConfig, Sam3GeometryConfig, Sam3TextConfig, Sam3VisionConfig};

/// GGUF `Q8_0` block width (32 elements per block) and serialized block size (2-byte f16 scale +
/// 32 int8 weights = 34 bytes per 32 elements).
const Q8_0_BLOCK_ELEMS: u64 = 32;
const Q8_0_BLOCK_BYTES: u64 = 34;

/// Compute and weight-residency precision mode for Candle SAM3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sam3Precision {
    /// Dense F32 compute and weights (~3.4 GB video weights). Bit-exact reference baseline;
    /// recommended on CPU and Metal where native BF16 Tensor Cores are unavailable.
    F32,
    /// Dense BF16 compute and weights with F32 accumulation for sensitive norms, softmax,
    /// iterative box refinement, and mask post-processing (~1.7 GB video weights, ~2× VRAM
    /// reduction). Recommended default on CUDA (unlocks BF16 Tensor Core GEMMs and
    /// FlashAttention while avoiding `sc-6361` overflow).
    Bf16,
    /// Selective Q8 on top of BF16: keeps the `sc-6361` scale-sensitive PE ViT vision backbone
    /// dense BF16, while folding the CLIP text tower, DETR detector, geometry encoder, mask head,
    /// and tracker heads to `Q8_0` (~1.4 GB video weights, ~2.5× VRAM reduction).
    Bf16SelectiveQ8,
    /// Selective Q8 on top of F32: keeps the `sc-6361` scale-sensitive PE ViT vision backbone
    /// dense F32, while folding the text/DETR/geometry/mask/tracker heads to `Q8_0` (~2.4 GB
    /// video weights).
    F32SelectiveQ8,
}

impl Sam3Precision {
    /// Default/recommended precision for `device`:
    /// - `Device::Cuda(_)` → [`Self::Bf16`] (~2× VRAM reduction + CUDA BF16 Tensor Cores &
    ///   FlashAttention, box & mask IoU ≥ 0.998 vs F32).
    /// - `Device::Cpu` / `Device::Metal(_)` → [`Self::F32`] (clean fallback where native BF16
    ///   Tensor Cores are unsupported or emulated).
    pub fn recommended_for_device(device: &Device) -> Self {
        match device {
            Device::Cuda(_) => Self::Bf16,
            Device::Cpu | Device::Metal(_) => Self::F32,
        }
    }

    /// Minimum-memory optimized composition for `device` (skips the `sc-6361` PE ViT backbone and
    /// selectively quantizes text + detector/mask/tracker heads to `Q8_0`):
    /// - `Device::Cuda(_)` → [`Self::Bf16SelectiveQ8`]
    /// - `Device::Cpu` / `Device::Metal(_)` → [`Self::F32SelectiveQ8`]
    pub fn optimized_for_device(device: &Device) -> Self {
        match device {
            Device::Cuda(_) => Self::Bf16SelectiveQ8,
            Device::Cpu | Device::Metal(_) => Self::F32SelectiveQ8,
        }
    }

    /// Resolve a requested precision onto what `device` natively executes:
    /// - `Device::Cuda(_)` supports all four modes natively (BF16 Tensor Cores + FlashAttention +
    ///   optional selective Q8 heads).
    /// - `Device::Cpu` and `Device::Metal(_)` fall back BF16 modes to their F32 counterparts
    ///   (`Bf16 → F32`, `Bf16SelectiveQ8 → F32SelectiveQ8`) because Candle CPU lacks native BF16
    ///   GEMM (`gemm` supports F16/F32/F64) and Metal lacks native BF16 conv/Tensor-Core parity.
    ///   Callers running deterministic CPU BF16 parity proofs may still load explicit `DType::BF16`
    ///   weights via [`crate::Weights::from_file_dtype`].
    pub fn effective_for_device(self, device: &Device) -> Self {
        match device {
            Device::Cuda(_) => self,
            Device::Cpu | Device::Metal(_) => match self {
                Self::Bf16 => Self::F32,
                Self::Bf16SelectiveQ8 => Self::F32SelectiveQ8,
                Self::F32 | Self::F32SelectiveQ8 => self,
            },
        }
    }

    /// Primary activation and dense-weight compute dtype for this precision mode.
    pub const fn compute_dtype(self) -> DType {
        match self {
            Self::F32 | Self::F32SelectiveQ8 => DType::F32,
            Self::Bf16 | Self::Bf16SelectiveQ8 => DType::BF16,
        }
    }

    /// Quantization applied to non-backbone heads (CLIP text tower, DETR detector, geometry
    /// encoder, mask head, and video tracker heads). Always `None` for dense modes and
    /// `Some(Quant::Q8)` for selective-Q8 modes.
    pub const fn heads_quant(self) -> Option<Quant> {
        match self {
            Self::F32 | Self::Bf16 => None,
            Self::Bf16SelectiveQ8 | Self::F32SelectiveQ8 => Some(Quant::Q8),
        }
    }

    /// Whether this precision mode quantizes the `sc-6361` PE ViT vision backbone.
    ///
    /// Always `false`: every [`Sam3Precision`] mode keeps the PE ViT vision backbone dense
    /// (`BF16` or `F32`) so its massive activations never overflow GGUF's f16 `q8_1` block scale.
    pub const fn quantizes_vision_backbone(self) -> bool {
        false
    }

    /// Stable machine-readable label for telemetry, logging, and configuration round-trips.
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Bf16SelectiveQ8 => "bf16_selective_q8",
            Self::F32SelectiveQ8 => "f32_selective_q8",
        }
    }

    /// Parse a precision name (case-insensitive) from environment or worker config.
    ///
    /// Accepts canonical labels (`"f32"`, `"bf16"`, `"bf16_selective_q8"`, `"f32_selective_q8"`)
    /// plus short aliases (`"dense"` / `"off"` → `F32`, `"bf16_q8"` / `"selective_q8"` →
    /// `Bf16SelectiveQ8`, `"f32_q8"` → `F32SelectiveQ8`). Returns `None` for unrecognized strings
    /// so callers can fall back to [`Self::recommended_for_device`].
    pub fn parse_name(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "dense" | "off" => Some(Self::F32),
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "bf16_selective_q8" | "bf16-selective-q8" | "bf16_q8" | "bf16-q8" | "selective_q8"
            | "selective-q8" => Some(Self::Bf16SelectiveQ8),
            "f32_selective_q8" | "f32-selective-q8" | "f32_q8" | "f32-q8" => {
                Some(Self::F32SelectiveQ8)
            }
            _ => None,
        }
    }

    /// Estimate resident weights and peak device memory for `workload` under this precision mode.
    pub fn estimate_memory(self, workload: Sam3Workload) -> Sam3MemoryEstimate {
        estimate_sam3_memory(self, workload)
    }
}

/// SAM3 execution workload for peak memory estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sam3Workload {
    /// Still-image PCS or box-prompted PVS (`Sam3ImageSegmenter`).
    ImageSegment,
    /// Multi-object video PCS propagation (`Sam3VideoModel`: shared backbone + detector + tracker
    /// + bounded sliding memory bank).
    VideoTrack {
        /// Maximum simultaneous tracked objects held in the bounded sliding memory bank.
        max_tracked_objects: usize,
    },
}

impl Sam3Workload {
    /// Conservative default tracked-object count for video admission pricing.
    pub const DEFAULT_VIDEO_TRACKED_OBJECTS: usize = 4;

    /// Standard video person-segmentation workload estimate.
    pub const fn video_default() -> Self {
        Self::VideoTrack {
            max_tracked_objects: Self::DEFAULT_VIDEO_TRACKED_OBJECTS,
        }
    }
}

/// Single-source memory estimate for Candle SAM3 admission pricing and telemetry (OPT-24 / SW-7451).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sam3MemoryEstimate {
    /// Effective precision mode this estimate describes.
    pub precision: Sam3Precision,
    /// Effective compute dtype (`DType::BF16` or `DType::F32`).
    pub compute_dtype: DType,
    /// Whether non-backbone heads (text/DETR/geometry/mask/tracker) are folded to `Q8_0`.
    pub selective_q8_heads: bool,
    /// Resident device bytes for the PE ViT vision backbone (~446M params; never GGUF-quantized).
    pub vision_backbone_bytes: u64,
    /// Resident device bytes for the CLIP-H text encoder + `text_projection` (~353M params).
    pub text_encoder_bytes: u64,
    /// Resident device bytes for DETR, geometry, mask head, FPN necks, and (for video) tracker.
    pub heads_and_tracker_bytes: u64,
    /// Total resident model weight bytes
    /// (`vision_backbone_bytes + text_encoder_bytes + heads_and_tracker_bytes`).
    pub resident_weight_bytes: u64,
    /// Peak activation + attention + (for video) bounded memory-bank working set bytes.
    pub working_set_bytes: u64,
    /// Total estimated peak device memory bytes (`resident_weight_bytes + working_set_bytes`).
    pub estimated_peak_bytes: u64,
}

#[inline]
fn q8_bytes(elems: u64) -> u64 {
    elems.div_ceil(Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
}

#[inline]
fn linear_weight_bytes(in_dim: usize, out_dim: usize, elem_bytes: u64, quantize: bool) -> u64 {
    let elems = (in_dim as u64) * (out_dim as u64);
    if quantize && in_dim.is_multiple_of(Q8_0_BLOCK_ELEMS as usize) {
        q8_bytes(elems)
    } else {
        elems * elem_bytes
    }
}

#[inline]
fn linear_bytes(
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
    elem_bytes: u64,
    quantize: bool,
) -> u64 {
    let w = linear_weight_bytes(in_dim, out_dim, elem_bytes, quantize);
    let b = if has_bias {
        // Quantized projections store bias in F32; dense projections match `compute_dtype`.
        let bias_elem = if quantize && in_dim.is_multiple_of(Q8_0_BLOCK_ELEMS as usize) {
            4
        } else {
            elem_bytes
        };
        (out_dim as u64) * bias_elem
    } else {
        0
    };
    w + b
}

#[inline]
fn norm_f32_bytes(dim: usize) -> u64 {
    (dim as u64) * 2 * 4 // weight + bias in F32
}

fn vision_backbone_bytes(cfg: &Sam3VisionConfig, elem_bytes: u64) -> u64 {
    let c = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let patch = (c * cfg.num_channels * cfg.patch_size * cfg.patch_size) as u64 * elem_bytes;
    let pos = (cfg.pretrain_grid() * cfg.pretrain_grid() * c) as u64 * elem_bytes;
    let front_ln = norm_f32_bytes(c);
    let per_layer = 4 * linear_bytes(c, c, true, elem_bytes, false)
        + linear_bytes(c, inter, true, elem_bytes, false)
        + linear_bytes(inter, c, true, elem_bytes, false)
        + 2 * norm_f32_bytes(c);
    patch + pos + front_ln + (cfg.num_hidden_layers as u64) * per_layer
}

fn fpn_neck_bytes(cfg: &Sam3VisionConfig, elem_bytes: u64) -> u64 {
    let c = cfg.hidden_size as u64;
    let f = cfg.fpn_hidden_size as u64;
    // Scale 4.0: conv_transpose 1024->512 (2x2), conv_transpose 512->256 (2x2), proj1 256->256 (1x1), proj2 256->256 (3x3)
    let s4 = (c * (c / 2) * 4 + (c / 2))
        + ((c / 2) * (c / 4) * 4 + (c / 4))
        + ((c / 4) * f + f)
        + (f * f * 9 + f);
    // Scale 2.0: conv_transpose 1024->512 (2x2), proj1 512->256 (1x1), proj2 256->256 (3x3)
    let s2 = (c * (c / 2) * 4 + (c / 2)) + ((c / 2) * f + f) + (f * f * 9 + f);
    // Scale 1.0 & 0.5: proj1 1024->256 (1x1), proj2 256->256 (3x3) each
    let s1_and_s05 = 2 * ((c * f + f) + (f * f * 9 + f));
    (s4 + s2 + s1_and_s05) * elem_bytes
}

fn text_encoder_bytes(cfg: &Sam3TextConfig, elem_bytes: u64, quantize: bool) -> u64 {
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let tok_emb = (cfg.vocab_size * d) as u64 * elem_bytes;
    let pos_emb = (cfg.max_position_embeddings * d) as u64 * elem_bytes;
    let ln_elem = elem_bytes; // ClipTextTower norms match tower compute dtype
    let per_layer = 4 * linear_bytes(d, d, true, elem_bytes, quantize)
        + linear_bytes(d, inter, true, elem_bytes, quantize)
        + linear_bytes(inter, d, true, elem_bytes, quantize)
        + 4 * (d as u64) * ln_elem;
    let final_ln = 2 * (d as u64) * ln_elem;
    let proj = linear_bytes(d, cfg.projection_dim, true, elem_bytes, quantize);
    tok_emb + pos_emb + (cfg.num_hidden_layers as u64) * per_layer + final_ln + proj
}

fn detr_and_mask_heads_bytes(
    vision: &Sam3VisionConfig,
    detr: &Sam3DetrConfig,
    geo: &Sam3GeometryConfig,
    elem_bytes: u64,
    quantize: bool,
) -> u64 {
    let d = detr.hidden_size;
    let inter = detr.intermediate_size;
    let q = detr.num_queries;

    // Detector FPN neck
    let det_fpn = fpn_neck_bytes(vision, elem_bytes);

    // DETR encoder: 6 layers × (self_attn + cross_attn + FFN + 3 LNs)
    let enc_layer = 8 * linear_bytes(d, d, true, elem_bytes, quantize)
        + linear_bytes(d, inter, true, elem_bytes, quantize)
        + linear_bytes(inter, d, true, elem_bytes, quantize)
        + 3 * norm_f32_bytes(d);
    let detr_enc = (detr.num_encoder_layers as u64) * enc_layer;

    // DETR decoder: 6 layers × (self_attn + text_attn + vis_attn + FFN + 4 LNs)
    let dec_layer = 12 * linear_bytes(d, d, true, elem_bytes, quantize)
        + linear_bytes(d, inter, true, elem_bytes, quantize)
        + linear_bytes(inter, d, true, elem_bytes, quantize)
        + 4 * norm_f32_bytes(d);
    let detr_dec = (detr.num_decoder_layers as u64) * dec_layer;

    // DETR heads + embeddings + scoring (`box_head`, `presence_head`, and `box_rpb` stay dense F32
    // — ~1.1 MB total — so iterative box refinement preserves box IoU >= 0.998).
    let box_head = 2 * linear_bytes(d, d, true, 4, false) + linear_bytes(d, 4, true, 4, false);
    let presence_head = 2 * linear_bytes(d, d, true, 4, false) + linear_bytes(d, 1, true, 4, false);
    let ref_point_head = linear_bytes(512, d, true, elem_bytes, quantize)
        + linear_bytes(d, d, true, elem_bytes, quantize);
    let box_rpb = 2
        * (linear_bytes(2, d, true, 4, false)
            + linear_bytes(d, detr.num_attention_heads, true, 4, false));
    let scoring = linear_bytes(d, inter, true, elem_bytes, quantize)
        + linear_bytes(inter, d, true, elem_bytes, quantize)
        + 2 * linear_bytes(d, d, true, elem_bytes, quantize)
        + norm_f32_bytes(d);
    let detr_embeds = ((q * d + d) as u64) * elem_bytes
        + ((q * 4) as u64) * 4 // reference_points kept in F32
        + 2 * norm_f32_bytes(d);

    // Geometry encoder
    let gd = geo.hidden_size;
    let ginter = geo.intermediate_size;
    let geo_layer = 8 * linear_bytes(gd, gd, true, elem_bytes, quantize)
        + linear_bytes(gd, ginter, true, elem_bytes, quantize)
        + linear_bytes(ginter, gd, true, elem_bytes, quantize)
        + 3 * norm_f32_bytes(gd);
    let geo_conv = ((gd * gd * geo.roi_size * geo.roi_size + gd) as u64) * elem_bytes;
    let geo_head = linear_bytes(4, gd, true, elem_bytes, quantize)
        + linear_bytes(gd + 2, gd, true, elem_bytes, quantize)
        + linear_bytes(gd, gd, true, elem_bytes, quantize)
        + ((3 * gd) as u64) * elem_bytes
        + 3 * norm_f32_bytes(gd)
        + geo_conv
        + (geo.num_layers as u64) * geo_layer;

    // Mask head: 3 pixel-decoder convs (3x3 256->256) + 3 GroupNorms + 3-layer MaskEmbedder +
    // instance/semantic 1x1 convs + prompt cross-attn + LN
    let mask_convs = (3 * (d * d * 9 + d) + (d * d + d) + (d + 1)) as u64 * elem_bytes;
    let mask_head = mask_convs
        + 4 * norm_f32_bytes(d)
        + 3 * linear_bytes(d, d, true, elem_bytes, quantize)
        + 4 * linear_bytes(d, d, true, elem_bytes, quantize);

    det_fpn
        + detr_enc
        + detr_dec
        + box_head
        + presence_head
        + ref_point_head
        + box_rpb
        + scoring
        + detr_embeds
        + geo_head
        + mask_head
}

fn tracker_only_bytes(vision: &Sam3VisionConfig, elem_bytes: u64, quantize: bool) -> u64 {
    let d: usize = 256;
    let mem_c: usize = 64;

    // Tracker FPN neck + conv_s0 (256->32) + conv_s1 (256->64)
    let neck =
        fpn_neck_bytes(vision, elem_bytes) + ((d * 32 + 32 + d * 64 + 64) as u64) * elem_bytes;

    // Mask decoder: 2 two-way transformer layers (self + t2i + mlp + i2t) + final_attn + upscale convs
    // + 4 hypernets + iou_head + obj_score_head
    let two_way_layer = 4 * linear_bytes(d, d, true, elem_bytes, quantize) // self_attn
        + 2 * (3 * linear_bytes(d, 128, true, elem_bytes, quantize)
            + linear_bytes(128, d, true, elem_bytes, quantize)) // t2i & i2t downsampled attn
        + linear_bytes(d, 2048, true, elem_bytes, quantize)
        + linear_bytes(2048, d, true, elem_bytes, quantize)
        + 4 * norm_f32_bytes(d);
    let final_attn = 3 * linear_bytes(d, 128, true, elem_bytes, quantize)
        + linear_bytes(128, d, true, elem_bytes, quantize)
        + norm_f32_bytes(d);
    let upscale_convs =
        ((d * 64 * 4 + 64) + (64 * 32 * 4 + 32)) as u64 * elem_bytes + norm_f32_bytes(64);
    let hypernets = 4
        * (2 * linear_bytes(d, d, true, elem_bytes, quantize)
            + linear_bytes(d, 32, true, elem_bytes, quantize));
    let iou_and_obj = 2
        * (2 * linear_bytes(d, d, true, elem_bytes, quantize)
            + linear_bytes(d, 4, true, elem_bytes, quantize));

    // Memory attention: 4 layers (self_attn 256->256 + cross_attn 64->256 + FFN 256->2048->256 + 3 LNs)
    let mem_attn_layer = 4 * linear_bytes(d, d, true, elem_bytes, quantize)
        + linear_bytes(d, d, true, elem_bytes, quantize)
        + 2 * linear_bytes(mem_c, d, true, elem_bytes, quantize)
        + linear_bytes(d, d, true, elem_bytes, quantize)
        + linear_bytes(d, 2048, true, elem_bytes, quantize)
        + linear_bytes(2048, d, true, elem_bytes, quantize)
        + 3 * norm_f32_bytes(d);
    let mem_attn = 4 * mem_attn_layer + norm_f32_bytes(d);

    // Memory encoder: mask_downsampler convs + feature_projection + 2 CXBlocks + projection (256->64)
    let mem_enc_convs = ((4 * 9 + 4)
        + (4 * 16 * 9 + 16)
        + (16 * 64 * 9 + 64)
        + (64 * d * 9 + d)
        + (d * d + d)
        + (d * d + d)
        + 2 * (d * 49 + d)
        + (d * mem_c + mem_c)) as u64
        * elem_bytes;
    let mem_enc_cx_linears = 2
        * (linear_bytes(d, 1024, true, elem_bytes, false)
            + linear_bytes(1024, d, true, elem_bytes, false));
    let mem_enc_norms = (4 + 16 + 64 + d + 2 * d) as u64 * 2 * 4;

    // Object pointer proj (3-layer 256->256) + tpos_proj (256->64) + prompt/misc embeddings
    let pointers_and_prompts = 3 * linear_bytes(d, d, true, elem_bytes, quantize)
        + linear_bytes(d, mem_c, true, elem_bytes, quantize)
        + ((16 * d) as u64) * elem_bytes;

    neck + 2 * two_way_layer
        + final_attn
        + upscale_convs
        + hypernets
        + iou_and_obj
        + mem_attn
        + mem_enc_convs
        + mem_enc_cx_linears
        + mem_enc_norms
        + pointers_and_prompts
}

fn working_set_bytes(vision: &Sam3VisionConfig, elem_bytes: u64, workload: Sam3Workload) -> u64 {
    let grid = vision.grid() as u64; // 72
    let tokens = grid * grid; // 5184
    let c = vision.hidden_size as u64; // 1024
    let inter = vision.intermediate_size as u64; // 4736
    let fpn_c = vision.fpn_hidden_size as u64; // 256
    let fine = grid * 4; // 288

    // Peak ViT global-attention + MLP transient (residual + normed + Q/K/V + MLP intermediate)
    // plus FPN 288^2 + 144^2 + 72^2 maps + DETR/mask [1, 200, 288, 288] logits + input RGB frame.
    let vit_peak = (tokens * (4 * c + inter)) * elem_bytes;
    let fpn_maps = ((fine * fine + (fine / 2) * (fine / 2) + tokens) * fpn_c) * elem_bytes;
    let mask_logits = (200 * fine * fine) * elem_bytes;
    // F32 norm scratch + RGB input [1, 3, 1008, 1008] + post-process host/device readback buffer.
    let f32_overhead = (3 * (vision.image_size as u64) * (vision.image_size as u64)
        + tokens * c
        + fine * fine * 4)
        * 4;
    let image_ws = vit_peak + fpn_maps + mask_logits + f32_overhead;

    match workload {
        Sam3Workload::ImageSegment => image_ws,
        Sam3Workload::VideoTrack {
            max_tracked_objects,
        } => {
            // Bounded per-object memory bank (F-015): up to NUM_MASKMEM (7) + MAX_COND_FRAME_NUM (4)
            // = 11 heavy spatial entries per tracked object, each holding maskmem_features [5184, 1, 64]
            // + maskmem_pos_enc [5184, 1, 64], plus 16 object pointers [1, 256].
            let per_object_bank = (11 * 2 * tokens * 64 + 16 * 256) * elem_bytes;
            // Tracker high-res mask upsample + memory encoder 1152^2 working buffer.
            let tracker_scratch = (1152 * 1152 * 4) * 4 + (fine * fine * 64) * elem_bytes;
            image_ws + tracker_scratch + (max_tracked_objects as u64) * per_object_bank
        }
    }
}

/// Compute the single-source memory estimate for Candle SAM3 under `precision` and `workload`.
pub fn estimate_sam3_memory(
    precision: Sam3Precision,
    workload: Sam3Workload,
) -> Sam3MemoryEstimate {
    let vision = Sam3VisionConfig::sam3();
    let text = Sam3TextConfig::sam3();
    let detr = Sam3DetrConfig::sam3();
    let geo = Sam3GeometryConfig::sam3();

    let compute_dtype = precision.compute_dtype();
    let elem_bytes = compute_dtype.size_in_bytes() as u64;
    let selective_q8_heads = precision.heads_quant().is_some();

    let vision_backbone = vision_backbone_bytes(&vision, elem_bytes);
    let text_encoder = text_encoder_bytes(&text, elem_bytes, selective_q8_heads);
    let mut heads_and_tracker =
        detr_and_mask_heads_bytes(&vision, &detr, &geo, elem_bytes, selective_q8_heads);
    if matches!(workload, Sam3Workload::VideoTrack { .. }) {
        heads_and_tracker += tracker_only_bytes(&vision, elem_bytes, selective_q8_heads);
    }
    let resident_weight_bytes = vision_backbone + text_encoder + heads_and_tracker;
    let working_set = working_set_bytes(&vision, elem_bytes, workload);

    Sam3MemoryEstimate {
        precision,
        compute_dtype,
        selective_q8_heads,
        vision_backbone_bytes: vision_backbone,
        text_encoder_bytes: text_encoder,
        heads_and_tracker_bytes: heads_and_tracker,
        resident_weight_bytes,
        working_set_bytes: working_set,
        estimated_peak_bytes: resident_weight_bytes + working_set,
    }
}

/// Compute the single-source memory estimate after resolving `precision` for `device`
/// (`precision.effective_for_device(device)`), so admission pricing and runtime load stay locked
/// together on every backend (CUDA, CPU, Metal).
pub fn estimate_sam3_memory_for_device(
    precision: Sam3Precision,
    device: &Device,
    workload: Sam3Workload,
) -> Sam3MemoryEstimate {
    estimate_sam3_memory(precision.effective_for_device(device), workload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_and_optimized_precision_for_cpu() {
        let cpu = Device::Cpu;
        assert_eq!(
            Sam3Precision::recommended_for_device(&cpu),
            Sam3Precision::F32
        );
        assert_eq!(
            Sam3Precision::optimized_for_device(&cpu),
            Sam3Precision::F32SelectiveQ8
        );
        // CPU falls back BF16 requests cleanly to F32 (where native BF16 GEMM is unsupported).
        assert_eq!(
            Sam3Precision::Bf16.effective_for_device(&cpu),
            Sam3Precision::F32
        );
        assert_eq!(
            Sam3Precision::Bf16SelectiveQ8.effective_for_device(&cpu),
            Sam3Precision::F32SelectiveQ8
        );
        let est =
            estimate_sam3_memory_for_device(Sam3Precision::Bf16, &cpu, Sam3Workload::ImageSegment);
        assert_eq!(est.precision, Sam3Precision::F32);
        assert_eq!(est.compute_dtype, DType::F32);
    }

    #[test]
    fn precision_labels_and_parse_round_trip() {
        for mode in [
            Sam3Precision::F32,
            Sam3Precision::Bf16,
            Sam3Precision::Bf16SelectiveQ8,
            Sam3Precision::F32SelectiveQ8,
        ] {
            assert_eq!(Sam3Precision::parse_name(mode.label()), Some(mode));
            assert!(
                !mode.quantizes_vision_backbone(),
                "sc-6361: no Sam3Precision mode may GGUF-quantize the PE ViT vision backbone"
            );
        }
        assert_eq!(Sam3Precision::parse_name("dense"), Some(Sam3Precision::F32));
        assert_eq!(
            Sam3Precision::parse_name("selective_q8"),
            Some(Sam3Precision::Bf16SelectiveQ8)
        );
        assert_eq!(
            Sam3Precision::parse_name("BF16_Q8"),
            Some(Sam3Precision::Bf16SelectiveQ8)
        );
        assert_eq!(
            Sam3Precision::parse_name("f32-q8"),
            Some(Sam3Precision::F32SelectiveQ8)
        );
        assert_eq!(Sam3Precision::parse_name("unknown"), None);
    }

    #[test]
    fn precision_dtype_and_heads_quant_mapping() {
        assert_eq!(Sam3Precision::F32.compute_dtype(), DType::F32);
        assert_eq!(Sam3Precision::F32.heads_quant(), None);

        assert_eq!(Sam3Precision::Bf16.compute_dtype(), DType::BF16);
        assert_eq!(Sam3Precision::Bf16.heads_quant(), None);

        assert_eq!(Sam3Precision::Bf16SelectiveQ8.compute_dtype(), DType::BF16);
        assert_eq!(
            Sam3Precision::Bf16SelectiveQ8.heads_quant(),
            Some(Quant::Q8)
        );

        assert_eq!(Sam3Precision::F32SelectiveQ8.compute_dtype(), DType::F32);
        assert_eq!(Sam3Precision::F32SelectiveQ8.heads_quant(), Some(Quant::Q8));
    }

    #[test]
    fn memory_estimates_are_monotonic_and_bf16_halves_weights() {
        for workload in [Sam3Workload::ImageSegment, Sam3Workload::video_default()] {
            let f32 = estimate_sam3_memory(Sam3Precision::F32, workload);
            let f32_sq8 = estimate_sam3_memory(Sam3Precision::F32SelectiveQ8, workload);
            let bf16 = estimate_sam3_memory(Sam3Precision::Bf16, workload);
            let bf16_sq8 = estimate_sam3_memory(Sam3Precision::Bf16SelectiveQ8, workload);

            assert!(
                bf16_sq8.resident_weight_bytes < bf16.resident_weight_bytes
                    && bf16.resident_weight_bytes < f32_sq8.resident_weight_bytes
                    && f32_sq8.resident_weight_bytes < f32.resident_weight_bytes,
                "resident weight bytes must be strictly ordered for {workload:?}: \
                 bf16_sq8={} bf16={} f32_sq8={} f32={}",
                bf16_sq8.resident_weight_bytes,
                bf16.resident_weight_bytes,
                f32_sq8.resident_weight_bytes,
                f32.resident_weight_bytes,
            );
            assert!(
                bf16_sq8.estimated_peak_bytes < bf16.estimated_peak_bytes
                    && bf16.estimated_peak_bytes < f32_sq8.estimated_peak_bytes
                    && f32_sq8.estimated_peak_bytes < f32.estimated_peak_bytes,
                "estimated peak bytes must be strictly ordered for {workload:?}"
            );

            // BF16 weights should be ~0.5x of F32 weights (within 1% for F32 norms).
            let ratio = bf16.resident_weight_bytes as f64 / f32.resident_weight_bytes as f64;
            assert!(
                (0.49..=0.51).contains(&ratio),
                "BF16/F32 weight ratio {ratio:.4} outside ~0.5x for {workload:?}"
            );

            // Selective Q8 keeps the vision backbone identical to its dense twin.
            assert_eq!(
                bf16_sq8.vision_backbone_bytes, bf16.vision_backbone_bytes,
                "sc-6361: selective Q8 must leave vision backbone bytes equal to dense BF16"
            );
            assert_eq!(
                f32_sq8.vision_backbone_bytes, f32.vision_backbone_bytes,
                "sc-6361: selective Q8 must leave vision backbone bytes equal to dense F32"
            );
            assert!(
                bf16_sq8.text_encoder_bytes < bf16.text_encoder_bytes,
                "selective Q8 must shrink CLIP text encoder bytes"
            );
            assert!(
                bf16_sq8.heads_and_tracker_bytes < bf16.heads_and_tracker_bytes,
                "selective Q8 must shrink detector/mask/tracker head bytes"
            );
        }

        // VideoTrack exceeds ImageSegment and scales monotonically with tracked objects.
        let img = estimate_sam3_memory(Sam3Precision::Bf16, Sam3Workload::ImageSegment);
        let vid1 = estimate_sam3_memory(
            Sam3Precision::Bf16,
            Sam3Workload::VideoTrack {
                max_tracked_objects: 1,
            },
        );
        let vid4 = estimate_sam3_memory(Sam3Precision::Bf16, Sam3Workload::video_default());
        assert!(img.resident_weight_bytes < vid1.resident_weight_bytes);
        assert_eq!(vid1.resident_weight_bytes, vid4.resident_weight_bytes);
        assert!(vid1.working_set_bytes < vid4.working_set_bytes);

        // Sanity bounds against real facebook/sam3 checkpoint (~3.4 GB F32, ~1.7 GB BF16, ~1.4 GB BF16+Q8).
        let f32_vid = estimate_sam3_memory(Sam3Precision::F32, Sam3Workload::video_default());
        let bf16_vid = estimate_sam3_memory(Sam3Precision::Bf16, Sam3Workload::video_default());
        let sq8_vid = estimate_sam3_memory(
            Sam3Precision::Bf16SelectiveQ8,
            Sam3Workload::video_default(),
        );
        assert!(
            (3_100_000_000..=3_700_000_000).contains(&f32_vid.resident_weight_bytes),
            "F32 video weights = {}",
            f32_vid.resident_weight_bytes
        );
        assert!(
            (1_550_000_000..=1_850_000_000).contains(&bf16_vid.resident_weight_bytes),
            "BF16 video weights = {}",
            bf16_vid.resident_weight_bytes
        );
        assert!(
            (1_200_000_000..=1_550_000_000).contains(&sq8_vid.resident_weight_bytes),
            "BF16+Q8 video weights = {}",
            sq8_vid.resident_weight_bytes
        );
    }
}
