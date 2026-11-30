//! Shared 2D AutoencoderKL codec implementation on MLX (`ENG-10` / `COMP-2` / `MEM-1`).
//!
//! Covers all four shipped KL-2D autoencoding parameterizations behind [`LatentCodec`] and
//! [`LatentDecoder`]:
//! - **SD / SDXL (4-ch)**: `sdxl`, `kolors`, `instantid`, `supra2`
//! - **16-ch Diffusers / BFL (FLUX.1 lineage)**: `z-image`, `flux`, `pulid`, `chroma`, `sd3`
//! - **FLUX.2 (32-ch + 2×2 patchify + BatchNorm stats)**: `flux2`, `ideogram`, `moss-image`
//! - **FLUX.3 (`BflNative` + `quant_conv` + `nin_shortcut` + 2×2 patchify + BatchNorm stats)**: `flux3`
//!
//! Runs natively in NHWC internally and provides both native NHWC methods and NCHW trait/API
//! entry points (`LatentCodec`, `LatentDecoder`). Bounded R2 decode (`ExactGlobalNormHalo`) and
//! bounded encode live inside the codec via [`GlobalGroupNorm`], [`tiled_conv2d_3x3_nhwc`],
//! [`tiled_conv2d_3x3_nhwc_f32_accum`], and [`downsample_tiled_nhwc`].

use std::collections::BTreeMap;

use mlx_rs::ops::{add, divide, multiply, pad, sqrt, subtract};
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::array::scalar;
use crate::attention::{sdpa_budgeted_bhsd, AttentionPlan};
use crate::exec_policy::MlxExecPolicy;
use crate::ios_quantum::{element_bytes, VAE_ATTENTION_SCORE_ELEMENTS};
use crate::nn::{conv2d, group_norm, linear, linear_precise, silu, upsample_nearest};
use crate::tiling::{TilingConfig, VaeTiling};
use crate::vae_tiling::{
    downsample_tiled_nhwc, tiled_conv2d_3x3_nhwc, tiled_conv2d_3x3_nhwc_f32_accum, GlobalGroupNorm,
};
use crate::weights::Weights;
use crate::{CancelFlag, Error, LatentDecoder, Result};
use gen_core::exec_policy::ExecPolicy as _;
use gen_core::latent::{
    LatentNormalization, LatentSpace, FLUX1_LATENT_SPACE, FLUX2_PACKED_LATENT_SPACE,
    SD3_LATENT_SPACE, SDXL_LATENT_SPACE, SVD_LATENT_SPACE,
};
use gen_core::latent_codec::{
    TilingLaw, FLUX3_BATCHNORM_NORMALIZATION, KL2D_16CH_TILING_LAW, KL2D_FLUX2_TILING_LAW,
    KL2D_FLUX3_TILING_LAW, KL2D_SDXL_TILING_LAW,
};

use super::LatentCodec;

const DEFAULT_BN_EPS: f32 = 1e-4;
const PATCH_FACTOR: i32 = 2;

/// Key naming and weight storage dialect for a KL-2D checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kl2dKeyDialect {
    /// Standard diffusers `AutoencoderKL` safetensors (`conv_in.weight` in NCHW `[O, I, kH, kW]`,
    /// transposed to NHWC `[O, kH, kW, I]` on load).
    Diffusers,
    /// Pre-transposed diffusers keys matching `mlx-gen-z-image`'s `remap_vae_{decoder,encoder}`
    /// layout (weights already NHWC, `.conv.` / `.norm.` suffixes, `decoder_prefix` may be empty).
    DiffusersPreTransposed {
        decoder_prefix: String,
        encoder_prefix: String,
    },
    /// BFL native `ae.safetensors` (`down.{l}.block.{j}`, `up.{l}.block.{j}` in reverse order,
    /// `mid.{block_1,attn_1,block_2}`, `nin_shortcut`, optional `encoder.quant_conv` /
    /// `decoder.post_quant_conv`, NCHW weights transposed to NHWC on load).
    BflNative,
}

/// How an optional `quant_conv` / `post_quant_conv` 1×1 layer is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dOptionalLayer {
    Required,
    Optional,
    Disabled,
}

/// How a 1×1 `quant_conv` / `post_quant_conv` projection is constructed and executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dPointwiseOp {
    /// Load via `native_lin` or reshaped `[O, I]` [`AdaptableLinear`] (SDXL / quantized support).
    AdaptablePointwiseLinear,
    /// Reshape `[O, I, 1, 1]` → `[O, I]` and evaluate via [`linear`] (`addmm`) (FLUX.2 / FLUX.3).
    SqueezeLinear,
    /// Native 1×1 `conv2d` in NHWC (`conv2d(..., stride=1, pad=0)`).
    Conv1x1,
}

/// How a residual shortcut is applied when `in_channels != out_channels`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dShortcutOp {
    /// Diffusers `conv_shortcut` loaded as reshaped [`AdaptableLinear`] (`pointwise_linear`).
    AdaptablePointwiseLinear,
    /// BFL `nin_shortcut` reshaped `[O, I, 1, 1]` → `[O, I]` (`linear` / `addmm`).
    SqueezeLinear,
    /// Standard 1×1 `conv2d` (`conv_shortcut`).
    Conv1x1,
}

/// Mid-block attention projection layout (`to_q/to_k/to_v/to_out.0` vs `q/k/v/proj_out`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dAttentionOp {
    /// Diffusers `to_q`/`to_k`/`to_v`/`to_out.0` (`AdaptableLinear`, supporting Q4/Q8 packing).
    Linear,
    /// BFL `q`/`k`/`v`/`proj_out` `[O, I, 1, 1]` squeezed to NHWC channel Linear (`AdaptableLinear`).
    SqueezeLinear,
}

/// Activation and weight compute dtype behavior for [`AutoencoderKl2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dComputeDtype {
    /// Keep weights in checkpoint dtype; cast inputs into `weight_dtype` when `weight_dtype != F32`,
    /// and promote outputs back to `Float32` when `weight_dtype != F32` (matches MLX SDXL).
    WeightDtypeOutputF32,
    /// Keep weights and activations in their native loaded / input dtypes (matches MLX Z-Image / SD3).
    Native,
    /// Cast every loaded weight and runtime input tensor to `Float32` (matches MLX FLUX.2 / FLUX.3).
    ForceF32,
}

/// Stage traversal order (retained symmetrically for `BACK-4` parity with Candle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dUpDownOrder {
    Forward,
    Reversed,
}

/// Complete declarative configuration for constructing [`AutoencoderKl2d`].
#[derive(Clone, Debug)]
pub struct Kl2dConfig {
    pub variant_name: &'static str,
    pub in_channels: i32,
    pub out_channels: i32,
    pub latent_channels: i32,
    pub block_out_channels: Vec<i32>,
    /// Optional distinct encoder channel schedule (e.g. asymmetric FLUX.2 decoder config).
    pub encoder_block_out_channels: Option<Vec<i32>>,
    pub layers_per_block: usize,
    /// Optional explicit per-up-block `(num_resnets, add_upsample)` override (for small fixtures).
    pub up_blocks: Option<Vec<(usize, bool)>>,
    /// Optional explicit per-down-block `(num_resnets, add_downsample)` override.
    pub down_blocks: Option<Vec<(usize, bool)>>,
    pub norm_groups: i32,
    pub norm_eps: f32,
    pub scaling_factor: f32,
    pub shift_factor: f32,
    pub load_encoder: bool,
    pub load_decoder: bool,
    pub quant_conv: Kl2dOptionalLayer,
    pub post_quant_conv: Kl2dOptionalLayer,
    pub quant_conv_op: Kl2dPointwiseOp,
    pub shortcut_op: Kl2dShortcutOp,
    pub attention_op: Kl2dAttentionOp,
    /// Preserve `[B, H*W, 1, C] -> transpose([0, 2, 1, 3])` view shape used by Z-Image.
    pub attention_transpose_seq: bool,
    pub key_dialect: Kl2dKeyDialect,
    pub compute_dtype: Kl2dComputeDtype,
    pub upsample_f32_accum_on_f16: bool,
    pub patchify_2x2: bool,
    pub batch_norm_stats: bool,
    pub bn_eps: f32,
    pub dynamic_topology: bool,
    pub encode_mean_precise_supported: bool,
    pub normalization: Option<LatentNormalization>,
    pub tiling_law: &'static TilingLaw,
    pub latent_space: Option<&'static LatentSpace>,
}

impl Kl2dConfig {
    /// Standard 4-channel SDXL / Kolors / InstantID / Supra2 configuration (`norm_eps = 1e-5`).
    pub fn sdxl(scaling_factor: f32) -> Self {
        let latent_space = resolve_4ch_latent_space(scaling_factor, 0.0);
        Self {
            variant_name: "sdxl",
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![128, 256, 512, 512],
            encoder_block_out_channels: None,
            layers_per_block: 2,
            up_blocks: None,
            down_blocks: None,
            norm_groups: 32,
            norm_eps: 1e-5,
            scaling_factor,
            shift_factor: 0.0,
            load_encoder: true,
            load_decoder: true,
            quant_conv: Kl2dOptionalLayer::Required,
            post_quant_conv: Kl2dOptionalLayer::Required,
            quant_conv_op: Kl2dPointwiseOp::AdaptablePointwiseLinear,
            shortcut_op: Kl2dShortcutOp::AdaptablePointwiseLinear,
            attention_op: Kl2dAttentionOp::Linear,
            attention_transpose_seq: false,
            key_dialect: Kl2dKeyDialect::Diffusers,
            compute_dtype: Kl2dComputeDtype::WeightDtypeOutputF32,
            upsample_f32_accum_on_f16: true,
            patchify_2x2: false,
            batch_norm_stats: false,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: false,
            encode_mean_precise_supported: false,
            normalization: Some(LatentNormalization::affine(scaling_factor, 0.0)),
            tiling_law: &KL2D_SDXL_TILING_LAW,
            latent_space,
        }
    }

    /// 16-channel Z-Image / FLUX.1 / Chroma parameterization (`sf = 0.3611`, `shift = 0.1159`).
    pub fn z_image() -> Self {
        Self::kl2d_16ch("z_image", 0.3611, 0.1159)
    }

    /// 16-channel FLUX.1 / PuLID parameterization (`sf = 0.3611`, `shift = 0.1159`).
    pub fn flux1() -> Self {
        Self::kl2d_16ch("flux1", 0.3611, 0.1159)
    }

    /// 16-channel Chroma parameterization (`sf = 0.3611`, `shift = 0.1159`).
    pub fn chroma() -> Self {
        Self::kl2d_16ch("chroma", 0.3611, 0.1159)
    }

    /// 16-channel SD3 / SD3.5 parameterization (`sf = 1.5305`, `shift = 0.0609`).
    pub fn sd3() -> Self {
        Self::kl2d_16ch("sd3", 1.5305, 0.0609)
    }

    /// Shared constructor for 16-channel diffusers KL-2D VAEs.
    pub fn kl2d_16ch(variant_name: &'static str, scaling_factor: f32, shift_factor: f32) -> Self {
        Self {
            variant_name,
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: vec![128, 256, 512, 512],
            encoder_block_out_channels: None,
            layers_per_block: 2,
            up_blocks: None,
            down_blocks: None,
            norm_groups: 32,
            norm_eps: 1e-6,
            scaling_factor,
            shift_factor,
            load_encoder: false,
            load_decoder: true,
            quant_conv: Kl2dOptionalLayer::Disabled,
            post_quant_conv: Kl2dOptionalLayer::Disabled,
            quant_conv_op: Kl2dPointwiseOp::Conv1x1,
            shortcut_op: Kl2dShortcutOp::Conv1x1,
            attention_op: Kl2dAttentionOp::Linear,
            attention_transpose_seq: true,
            key_dialect: Kl2dKeyDialect::Diffusers,
            compute_dtype: Kl2dComputeDtype::Native,
            upsample_f32_accum_on_f16: false,
            patchify_2x2: false,
            batch_norm_stats: false,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: false,
            encode_mean_precise_supported: false,
            normalization: Some(LatentNormalization::affine(scaling_factor, shift_factor)),
            tiling_law: &KL2D_16CH_TILING_LAW,
            latent_space: resolve_16ch_latent_space(scaling_factor, shift_factor),
        }
    }

    /// 32-channel FLUX.2 / Ideogram / MOSS-Image configuration (`2x2` patchify + BatchNorm stats).
    pub fn flux2(load_encoder: bool, decoder_block_out_channels: [i32; 4]) -> Self {
        Self {
            variant_name: "flux2",
            in_channels: 3,
            out_channels: 3,
            latent_channels: 32,
            block_out_channels: decoder_block_out_channels.to_vec(),
            encoder_block_out_channels: Some(vec![128, 256, 512, 512]),
            layers_per_block: 2,
            up_blocks: None,
            down_blocks: None,
            norm_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            load_encoder,
            load_decoder: true,
            quant_conv: if load_encoder {
                Kl2dOptionalLayer::Required
            } else {
                Kl2dOptionalLayer::Disabled
            },
            post_quant_conv: Kl2dOptionalLayer::Required,
            quant_conv_op: Kl2dPointwiseOp::SqueezeLinear,
            shortcut_op: Kl2dShortcutOp::Conv1x1,
            attention_op: Kl2dAttentionOp::Linear,
            attention_transpose_seq: false,
            key_dialect: Kl2dKeyDialect::Diffusers,
            compute_dtype: Kl2dComputeDtype::ForceF32,
            upsample_f32_accum_on_f16: false,
            patchify_2x2: true,
            batch_norm_stats: true,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: false,
            encode_mean_precise_supported: true,
            normalization: Some(FLUX2_PACKED_LATENT_SPACE.normalization),
            tiling_law: &KL2D_FLUX2_TILING_LAW,
            latent_space: Some(&FLUX2_PACKED_LATENT_SPACE),
        }
    }

    /// FLUX.3 BFL-native dynamic autoencoder (`quant_conv` + `post_quant_conv` + `nin_shortcut` +
    /// 2×2 patchify + BatchNorm stats + ForceF32).
    pub fn flux3_dynamic() -> Self {
        Self {
            variant_name: "flux3",
            in_channels: 3,
            out_channels: 3,
            latent_channels: 32,
            block_out_channels: Vec::new(),
            encoder_block_out_channels: None,
            layers_per_block: 2,
            up_blocks: None,
            down_blocks: None,
            norm_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            load_encoder: true,
            load_decoder: true,
            quant_conv: Kl2dOptionalLayer::Required,
            post_quant_conv: Kl2dOptionalLayer::Required,
            quant_conv_op: Kl2dPointwiseOp::SqueezeLinear,
            shortcut_op: Kl2dShortcutOp::SqueezeLinear,
            attention_op: Kl2dAttentionOp::SqueezeLinear,
            attention_transpose_seq: false,
            key_dialect: Kl2dKeyDialect::BflNative,
            compute_dtype: Kl2dComputeDtype::ForceF32,
            upsample_f32_accum_on_f16: false,
            patchify_2x2: true,
            batch_norm_stats: true,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: true,
            encode_mean_precise_supported: false,
            normalization: Some(FLUX3_BATCHNORM_NORMALIZATION),
            tiling_law: &KL2D_FLUX3_TILING_LAW,
            latent_space: None,
        }
    }

    pub fn with_load_encoder(mut self, load_encoder: bool) -> Self {
        self.load_encoder = load_encoder;
        if self.variant_name == "flux2" {
            self.quant_conv = if load_encoder {
                Kl2dOptionalLayer::Required
            } else {
                Kl2dOptionalLayer::Disabled
            };
        }
        self
    }

    pub fn with_load_decoder(mut self, load_decoder: bool) -> Self {
        self.load_decoder = load_decoder;
        self
    }

    pub fn with_key_dialect(mut self, dialect: Kl2dKeyDialect) -> Self {
        self.key_dialect = dialect;
        self
    }

    pub fn with_factors(mut self, scaling_factor: f32, shift_factor: f32) -> Self {
        self.scaling_factor = scaling_factor;
        self.shift_factor = shift_factor;
        if !self.batch_norm_stats {
            self.normalization = Some(LatentNormalization::affine(scaling_factor, shift_factor));
        }
        if self.latent_channels == 16 && !self.patchify_2x2 {
            self.latent_space = resolve_16ch_latent_space(scaling_factor, shift_factor);
        } else if self.latent_channels == 4 && !self.patchify_2x2 {
            self.latent_space = resolve_4ch_latent_space(scaling_factor, shift_factor);
        }
        self
    }

    pub fn with_block_out_channels(mut self, block_out_channels: Vec<i32>) -> Self {
        self.block_out_channels = block_out_channels;
        self
    }

    pub fn with_layers_per_block(mut self, layers_per_block: usize) -> Self {
        self.layers_per_block = layers_per_block;
        self
    }

    pub fn with_up_blocks(mut self, up_blocks: Vec<(usize, bool)>) -> Self {
        self.up_blocks = Some(up_blocks);
        self
    }

    pub fn with_down_blocks(mut self, down_blocks: Vec<(usize, bool)>) -> Self {
        self.down_blocks = Some(down_blocks);
        self
    }

    pub fn with_quant_convs(
        mut self,
        quant_conv: Kl2dOptionalLayer,
        post_quant_conv: Kl2dOptionalLayer,
    ) -> Self {
        self.quant_conv = quant_conv;
        self.post_quant_conv = post_quant_conv;
        self
    }

    pub fn with_norm(mut self, norm_groups: i32, norm_eps: f32) -> Self {
        self.norm_groups = norm_groups;
        self.norm_eps = norm_eps;
        self
    }

    pub fn with_latent_channels(mut self, latent_channels: i32) -> Self {
        self.latent_channels = latent_channels;
        self
    }

    pub fn with_latent_space(mut self, latent_space: Option<&'static LatentSpace>) -> Self {
        self.latent_space = latent_space;
        self
    }

    fn effective_up_blocks(&self) -> Vec<(usize, bool)> {
        if let Some(up) = &self.up_blocks {
            return up.clone();
        }
        let n = self.block_out_channels.len();
        (0..n)
            .map(|i| (self.layers_per_block + 1, i + 1 < n))
            .collect()
    }

    fn effective_down_blocks(&self) -> Vec<(usize, bool)> {
        if let Some(down) = &self.down_blocks {
            return down.clone();
        }
        let n = self
            .encoder_block_out_channels
            .as_ref()
            .map_or(self.block_out_channels.len(), Vec::len);
        (0..n).map(|i| (self.layers_per_block, i + 1 < n)).collect()
    }
}

/// Resolve the known 4-ch [`LatentSpace`] matching `(scaling_factor, shift_factor)`.
pub fn resolve_4ch_latent_space(
    scaling_factor: f32,
    shift_factor: f32,
) -> Option<&'static LatentSpace> {
    if shift_factor != 0.0 {
        return None;
    }
    let norm = LatentNormalization::affine(scaling_factor, shift_factor);
    if norm == SDXL_LATENT_SPACE.normalization {
        Some(&SDXL_LATENT_SPACE)
    } else if norm == SVD_LATENT_SPACE.normalization {
        Some(&SVD_LATENT_SPACE)
    } else {
        None
    }
}

/// Resolve the known 16-ch [`LatentSpace`] matching `(scaling_factor, shift_factor)`.
pub fn resolve_16ch_latent_space(
    scaling_factor: f32,
    shift_factor: f32,
) -> Option<&'static LatentSpace> {
    let norm = LatentNormalization::affine(scaling_factor, shift_factor);
    if norm == FLUX1_LATENT_SPACE.normalization {
        Some(&FLUX1_LATENT_SPACE)
    } else if norm == SD3_LATENT_SPACE.normalization {
        Some(&SD3_LATENT_SPACE)
    } else {
        None
    }
}

/// Family instrumentation hooks injected into [`AutoencoderKl2d`] passes (e.g. iOS execution quanta
/// in `mlx-gen-sdxl` / `mlx-gen-z-image`, or decode trace diagnostics). Off-device / default passes
/// use [`NoopKl2dHooks`], adding zero overhead and zero allocations.
#[allow(clippy::too_many_arguments)]
pub trait Kl2dHooks {
    fn silu(&self, x: &Array) -> Result<Array> {
        silu(x)
    }

    fn on_trace_stage(&self, _label: &str, _x: &Array) -> Result<()> {
        Ok(())
    }

    fn is_ios_quantum_enabled(&self) -> bool {
        false
    }

    fn attention_plan(&self, _is_encoder: bool, _bounded: bool) -> AttentionPlan<'static> {
        AttentionPlan::UNBOUNDED
    }

    fn run_decode_in(
        &self,
        _z: &Array,
        _conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_decode_out(
        &self,
        _x: &Array,
        _conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_encode_in(
        &self,
        _x: &Array,
        _conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_encode_out(
        &self,
        _body: &Array,
        _conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_resnet(
        &self,
        _is_encoder: bool,
        _resnet: &Kl2dResnet,
        _x: &Array,
        _evaluated: bool,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_attention(
        &self,
        _is_encoder: bool,
        _attn: &Kl2dAttention,
        _x: &Array,
        _plan: AttentionPlan<'_>,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_upsample(
        &self,
        _x: &Array,
        _cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn run_downsample(
        &self,
        _x: &Array,
        _cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        build()
    }

    fn before_tiled_stage(
        &self,
        _is_encoder: bool,
        _out_shape: &[i32],
        _act_bytes: u64,
        _weight: &Array,
        _bias: Option<&Array>,
        _second_conv: bool,
        _f32_accum: bool,
    ) -> Result<()> {
        Ok(())
    }

    fn before_tiled_conv_tile(
        &self,
        _is_encoder: bool,
        _tile: &Array,
        _full_width: i32,
        _normalized: bool,
        _weight: &Array,
        _f32_accum: bool,
    ) -> Result<()> {
        Ok(())
    }

    fn finish_tiled_stage(&self, _is_encoder: bool, _out: &Array) -> Result<()> {
        Ok(())
    }

    fn downsample_tiled(
        &self,
        _x: &Array,
        weight: &Array,
        bias: &Array,
        tile: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        downsample_tiled_nhwc(_x, weight, bias, tile, cancel, "", "")
    }
}

/// Zero-overhead no-op implementation of [`Kl2dHooks`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopKl2dHooks;

impl Kl2dHooks for NoopKl2dHooks {}

/// Optional 1×1 projection (`quant_conv` / `post_quant_conv` or shortcut linear).
pub enum Kl2dPointwise {
    Adaptable(AdaptableLinear),
    Linear { weight: Array, bias: Array },
    Conv1x1 { weight: Array, bias: Array },
}

impl Kl2dPointwise {
    pub fn forward(&self, x: &Array, precise: bool) -> Result<Array> {
        match self {
            Self::Adaptable(layer) => {
                if precise {
                    let (weight, bias) = layer.dense_weight().ok_or_else(|| {
                        Error::Msg("precise VAE encoding requires dense weights".into())
                    })?;
                    linear_precise(x, weight, bias)
                } else {
                    layer.forward(x)
                }
            }
            Self::Linear { weight, bias } => {
                if precise {
                    linear_precise(x, weight, Some(bias))
                } else {
                    linear(x, weight, bias)
                }
            }
            Self::Conv1x1 { weight, bias } => conv2d(x, weight, Some(bias), 1, 0),
        }
    }

    pub fn as_adaptable(&self) -> Option<&AdaptableLinear> {
        match self {
            Self::Adaptable(layer) => Some(layer),
            _ => None,
        }
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            Self::Adaptable(layer) => out.extend(layer.base_arrays()),
            Self::Linear { weight, bias } | Self::Conv1x1 { weight, bias } => {
                out.push(weight);
                out.push(bias);
            }
        }
    }
}

/// Residual shortcut representation inside [`Kl2dResnet`].
pub enum Kl2dShortcut {
    AdaptableLinear(AdaptableLinear),
    SqueezeLinear(Array, Array),
    Conv1x1(Array, Array),
}

impl Kl2dShortcut {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::AdaptableLinear(layer) => layer.forward(x),
            Self::SqueezeLinear(w, b) => linear(x, w, b),
            Self::Conv1x1(w, b) => conv2d(x, w, Some(b), 1, 0),
        }
    }

    pub fn as_adaptable(&self) -> Option<&AdaptableLinear> {
        match self {
            Self::AdaptableLinear(layer) => Some(layer),
            _ => None,
        }
    }

    pub fn conv_weight_pair(&self) -> Option<(&Array, &Array)> {
        match self {
            Self::Conv1x1(w, b) | Self::SqueezeLinear(w, b) => Some((w, b)),
            Self::AdaptableLinear(_) => None,
        }
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            Self::AdaptableLinear(layer) => out.extend(layer.base_arrays()),
            Self::SqueezeLinear(w, b) | Self::Conv1x1(w, b) => {
                out.push(w);
                out.push(b);
            }
        }
    }
}

/// VAE ResNet block (temb-free): `GroupNorm → SiLU → Conv3×3 ×2 + optional 1×1 shortcut`.
pub struct Kl2dResnet {
    norm1_w: Array,
    norm1_b: Array,
    conv1_w: Array,
    conv1_b: Array,
    norm2_w: Array,
    norm2_b: Array,
    conv2_w: Array,
    conv2_b: Array,
    shortcut: Option<Kl2dShortcut>,
    norm_groups: i32,
    norm_eps: f32,
}

impl Kl2dResnet {
    /// Load standalone [`Kl2dResnet`] from `Weights` under `cfg`.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &Kl2dConfig,
        bfl_shortcut_name: bool,
    ) -> Result<Self> {
        let force_f32 = matches!(cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        load_resnet(w, prefix, cfg, force_f32, bfl_shortcut_name)
    }

    pub fn norm1(&self) -> (&Array, &Array) {
        (&self.norm1_w, &self.norm1_b)
    }

    pub fn norm2(&self) -> (&Array, &Array) {
        (&self.norm2_w, &self.norm2_b)
    }

    pub fn conv1(&self) -> (&Array, &Array) {
        (&self.conv1_w, &self.conv1_b)
    }

    pub fn conv2(&self) -> (&Array, &Array) {
        (&self.conv2_w, &self.conv2_b)
    }

    pub fn shortcut(&self) -> Option<&Kl2dShortcut> {
        self.shortcut.as_ref()
    }

    pub fn forward(&self, x: &Array, hooks: &dyn Kl2dHooks, evaluated: bool) -> Result<Array> {
        let policy = MlxExecPolicy::new();
        let y = group_norm(
            x,
            &self.norm1_w,
            &self.norm1_b,
            self.norm_groups,
            self.norm_eps,
        )?;
        let y = conv2d(&hooks.silu(&y)?, &self.conv1_w, Some(&self.conv1_b), 1, 1)?;
        if evaluated {
            policy.materialize(&y)?;
        }
        let y = group_norm(
            &y,
            &self.norm2_w,
            &self.norm2_b,
            self.norm_groups,
            self.norm_eps,
        )?;
        let y = conv2d(&hooks.silu(&y)?, &self.conv2_w, Some(&self.conv2_b), 1, 1)?;
        if evaluated {
            policy.materialize(&y)?;
        }
        let res = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        let out = add(&res, &y)?;
        if evaluated {
            policy.materialize(&out)?;
        }
        Ok(out)
    }

    pub fn forward_tiled(
        &self,
        x: &Array,
        tile_edge: i32,
        cancel: Option<&CancelFlag>,
        is_encoder: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        hooks.before_tiled_stage(
            is_encoder,
            x.shape(),
            element_bytes(x),
            &self.conv1_w,
            None,
            true,
            false,
        )?;
        let full_w = x.shape()[2];
        let norm1 = GlobalGroupNorm::new(
            x,
            &self.norm1_w,
            &self.norm1_b,
            self.norm_groups,
            self.norm_eps,
        )?;
        let h = tiled_conv2d_3x3_nhwc(
            x,
            &self.conv1_w,
            Some(&self.conv1_b),
            tile_edge,
            cancel,
            |tile| {
                hooks.before_tiled_conv_tile(
                    is_encoder,
                    tile,
                    full_w,
                    true,
                    &self.conv1_w,
                    false,
                )?;
                hooks.silu(&norm1.apply(tile)?)
            },
        )?;
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        if !is_encoder {
            hooks.on_trace_stage("resnet.conv1", &h)?;
        }
        let norm2 = GlobalGroupNorm::new(
            &h,
            &self.norm2_w,
            &self.norm2_b,
            self.norm_groups,
            self.norm_eps,
        )?;
        let full_w2 = h.shape()[2];
        let h = tiled_conv2d_3x3_nhwc(
            &h,
            &self.conv2_w,
            Some(&self.conv2_b),
            tile_edge,
            cancel,
            |tile| {
                hooks.before_tiled_conv_tile(
                    is_encoder,
                    tile,
                    full_w2,
                    true,
                    &self.conv2_w,
                    false,
                )?;
                hooks.silu(&norm2.apply(tile)?)
            },
        )?;
        if !is_encoder {
            hooks.on_trace_stage("resnet.conv2", &h)?;
        }
        let res = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        let out = add(&res, &h)?;
        MlxExecPolicy::new().materialize(&out)?;
        hooks.finish_tiled_stage(is_encoder, &out)?;
        Ok(out)
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([
            &self.norm1_w,
            &self.norm1_b,
            &self.conv1_w,
            &self.conv1_b,
            &self.norm2_w,
            &self.norm2_b,
            &self.conv2_w,
            &self.conv2_b,
        ]);
        if let Some(sc) = &self.shortcut {
            sc.arrays(out);
        }
    }
}

/// Mid-block single-head spatial self-attention.
pub struct Kl2dAttention {
    gn_w: Array,
    gn_b: Array,
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    out: AdaptableLinear,
    norm_groups: i32,
    norm_eps: f32,
    transpose_seq: bool,
}

impl Kl2dAttention {
    /// Load standalone [`Kl2dAttention`] from `Weights` under the given `Kl2dConfig`.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Kl2dConfig) -> Result<Self> {
        let force_f32 = matches!(cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        load_attention(w, prefix, cfg, force_f32)
    }

    pub fn gn(&self) -> (&Array, &Array) {
        (&self.gn_w, &self.gn_b)
    }

    pub fn projections(
        &self,
    ) -> (
        &AdaptableLinear,
        &AdaptableLinear,
        &AdaptableLinear,
        &AdaptableLinear,
    ) {
        (&self.q, &self.k, &self.v, &self.out)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for layer in [&mut self.q, &mut self.k, &mut self.v, &mut self.out] {
            layer.quantize(bits, None)?;
        }
        Ok(())
    }

    pub fn forward(
        &self,
        x: &Array,
        plan: AttentionPlan<'_>,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let project = |layer: &AdaptableLinear, input: &Array| -> Result<Array> {
            if precise {
                let (weight, bias) = layer.dense_weight().ok_or_else(|| {
                    Error::Msg("precise VAE encoding requires dense encoder weights".into())
                })?;
                linear_precise(input, weight, bias)
            } else {
                layer.forward(input)
            }
        };
        let sh = x.shape();
        let (b, h, w_, c) = (sh[0], sh[1], sh[2], sh[3]);
        let y = group_norm(x, &self.gn_w, &self.gn_b, self.norm_groups, self.norm_eps)?;
        let to_seq = |layer: &AdaptableLinear| -> Result<Array> {
            let p = project(layer, &y)?;
            if self.transpose_seq {
                Ok(p.reshape(&[b, h * w_, 1, c])?
                    .transpose_axes(&[0, 2, 1, 3])?)
            } else {
                Ok(p.reshape(&[b, 1, h * w_, c])?)
            }
        };
        let q = to_seq(&self.q)?;
        let k = to_seq(&self.k)?;
        let v = to_seq(&self.v)?;
        if hooks.is_ios_quantum_enabled() {
            MlxExecPolicy::new().materialize_all([&q, &k, &v])?;
        }
        let scale = (c as f32).powf(-0.5);
        let o = sdpa_budgeted_bhsd(&q, &k, &v, scale, None, plan)?;
        let o = if self.transpose_seq {
            o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, h, w_, c])?
        } else {
            o.reshape(&[b, h, w_, c])?
        };
        let o = project(&self.out, &o)?;
        Ok(add(x, &o)?)
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.gn_w);
        out.push(&self.gn_b);
        for layer in [&self.q, &self.k, &self.v, &self.out] {
            out.extend(layer.base_arrays());
        }
    }
}

/// Mid-block: `resnet0 -> attention -> resnet1`.
pub struct Kl2dMid {
    pub resnet0: Kl2dResnet,
    pub attn: Kl2dAttention,
    pub resnet1: Kl2dResnet,
}

impl Kl2dMid {
    /// Load standalone [`Kl2dMid`] from `Weights` under `cfg`.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Kl2dConfig) -> Result<Self> {
        let force_f32 = matches!(cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        load_mid(w, prefix, cfg, force_f32)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attn.quantize(bits)
    }

    pub fn forward(
        &self,
        x: &Array,
        is_encoder: bool,
        attn_plan: AttentionPlan<'_>,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let mut h = hooks.run_resnet(is_encoder, &self.resnet0, x, false, &mut || {
            self.resnet0.forward(x, hooks, false)
        })?;
        h = hooks.run_attention(is_encoder, &self.attn, &h, attn_plan, &mut || {
            self.attn.forward(&h, attn_plan, precise, hooks)
        })?;
        hooks.run_resnet(is_encoder, &self.resnet1, &h, false, &mut || {
            self.resnet1.forward(&h, hooks, false)
        })
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.resnet0.arrays(out);
        self.attn.arrays(out);
        self.resnet1.arrays(out);
    }
}

/// One encoder down-stage or decoder up-stage.
pub struct Kl2dStage {
    pub resnets: Vec<Kl2dResnet>,
    pub downsample: Option<(Array, Array)>,
    pub upsample: Option<(Array, Array)>,
}

impl Kl2dStage {
    /// Load one diffusers stage (with pre-transposed or NCHW weights) directly from `Weights`.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        num_resnets: usize,
        has_downsample: bool,
        has_upsample: bool,
        cfg: &Kl2dConfig,
    ) -> Result<Self> {
        let force_f32 = matches!(cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        let resnets = (0..num_resnets)
            .map(|j| load_resnet(w, &format!("{prefix}.resnets.{j}"), cfg, force_f32, false))
            .collect::<Result<Vec<_>>>()?;
        let downsample = if has_downsample {
            Some(load_conv_pair(
                w,
                &format!("{prefix}.downsamplers.0.conv"),
                &cfg.key_dialect,
                force_f32,
            )?)
        } else {
            None
        };
        let upsample = if has_upsample {
            Some(load_conv_pair(
                w,
                &format!("{prefix}.upsamplers.0.conv"),
                &cfg.key_dialect,
                force_f32,
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsample,
            upsample,
        })
    }

    pub fn upsamples(&self) -> bool {
        self.upsample.is_some()
    }

    pub fn downsamples(&self) -> bool {
        self.downsample.is_some()
    }

    pub fn forward_down(&self, x: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = hooks.run_resnet(true, r, &h, false, &mut || r.forward(&h, hooks, false))?;
        }
        if let Some((cw, cb)) = &self.downsample {
            h = hooks.run_downsample(&h, cw, &mut || {
                let padded = pad(&h, &[(0, 0), (0, 1), (0, 1), (0, 0)][..], None, None)?;
                conv2d(&padded, cw, Some(cb), 2, 0)
            })?;
        }
        Ok(h)
    }

    pub fn forward_up(&self, x: &Array, evaluated: bool, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let policy = MlxExecPolicy::new();
        let mut h = x.clone();
        for r in &self.resnets {
            h = hooks.run_resnet(false, r, &h, evaluated, &mut || {
                r.forward(&h, hooks, evaluated)
            })?;
        }
        if let Some((cw, cb)) = &self.upsample {
            if evaluated {
                let mut prev = Some(h);
                let probe = prev.as_ref().expect("prev present").clone();
                h = hooks.run_upsample(&probe, cw, &mut || {
                    let prev_h = prev.take().expect("run_upsample closure called once");
                    let enlarged = upsample_nearest(&prev_h, 2)?;
                    policy.materialize(&enlarged)?;
                    drop(prev_h);
                    let out = conv2d(&enlarged, cw, Some(cb), 1, 1)?;
                    policy.materialize(&out)?;
                    Ok(out)
                })?;
            } else {
                h = hooks.run_upsample(&h, cw, &mut || {
                    conv2d(&upsample_nearest(&h, 2)?, cw, Some(cb), 1, 1)
                })?;
            }
        }
        Ok(h)
    }

    pub fn forward_up_tiled(
        &self,
        x: &Array,
        tile_edge: i32,
        upsampled_tile_edge: i32,
        f32_accum_on_f16: bool,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if self.downsample.is_some() {
            return Err(Error::Msg(
                "KL-2D tiled decode cannot run an encoder/downsample block".into(),
            ));
        }
        let mut h = x.clone();
        for (index, resnet) in self.resnets.iter().enumerate() {
            h = resnet.forward_tiled(&h, tile_edge, cancel, false, hooks)?;
            hooks.on_trace_stage(&format!("resnet.{index}.out"), &h)?;
        }
        if let Some((cw, cb)) = &self.upsample {
            h = upsample_tiled_nhwc(
                &h,
                cw,
                cb,
                upsampled_tile_edge,
                f32_accum_on_f16,
                cancel,
                hooks,
            )?;
        }
        Ok(h)
    }

    pub fn forward_down_tiled(
        &self,
        x: &Array,
        edge: i32,
        down_edge: i32,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward_tiled(&h, edge, cancel, true, hooks)?;
        }
        if let Some((cw, cb)) = &self.downsample {
            h = hooks.downsample_tiled(&h, cw, cb, down_edge, cancel)?;
        }
        Ok(h)
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        for r in &self.resnets {
            r.arrays(out);
        }
        if let Some((cw, cb)) = &self.downsample {
            out.push(cw);
            out.push(cb);
        }
        if let Some((cw, cb)) = &self.upsample {
            out.push(cw);
            out.push(cb);
        }
    }
}

/// KL-2D encoder tower.
pub struct Kl2dEncoder {
    pub conv_in: (Array, Array),
    pub down_blocks: Vec<Kl2dStage>,
    pub mid: Kl2dMid,
    pub norm_out: (Array, Array),
    pub conv_out: (Array, Array),
    pub norm_groups: i32,
    pub norm_eps: f32,
}

impl Kl2dEncoder {
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.mid.attn.quantize(bits)
    }

    pub fn forward_body(&self, x: &Array, precise: bool, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let mut h = hooks.run_encode_in(x, &self.conv_in.0, &mut || {
            conv2d(x, &self.conv_in.0, Some(&self.conv_in.1), 1, 1)
        })?;
        for db in &self.down_blocks {
            h = db.forward_down(&h, hooks)?;
        }
        let attn_plan = hooks.attention_plan(true, false);
        self.mid.forward(&h, true, attn_plan, precise, hooks)
    }

    pub fn forward_body_tiled(
        &self,
        x: &Array,
        tile_px: i32,
        cancel: Option<&CancelFlag>,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let mut h = conv_3x3_tiled_nhwc(
            x,
            &self.conv_in.0,
            &self.conv_in.1,
            tile_px.max(3),
            true,
            cancel,
            hooks,
        )?;
        let mut scale = 1;
        for db in &self.down_blocks {
            let edge = ((tile_px + scale - 1) / scale).max(3);
            let next = if db.downsamples() { scale * 2 } else { scale };
            let down_edge = ((tile_px + next - 1) / next).max(1);
            h = db.forward_down_tiled(&h, edge, down_edge, cancel, hooks)?;
            scale = next;
        }
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let attn_plan = hooks.attention_plan(true, true);
        self.mid.forward(&h, true, attn_plan, precise, hooks)
    }

    pub fn forward_out(&self, body: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let h = group_norm(
            body,
            &self.norm_out.0,
            &self.norm_out.1,
            self.norm_groups,
            self.norm_eps,
        )?;
        conv2d(
            &hooks.silu(&h)?,
            &self.conv_out.0,
            Some(&self.conv_out.1),
            1,
            1,
        )
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.conv_in.0);
        out.push(&self.conv_in.1);
        for db in &self.down_blocks {
            db.arrays(out);
        }
        self.mid.arrays(out);
        out.push(&self.norm_out.0);
        out.push(&self.norm_out.1);
        out.push(&self.conv_out.0);
        out.push(&self.conv_out.1);
    }
}

/// KL-2D decoder tower.
pub struct Kl2dDecoder {
    pub conv_in: (Array, Array),
    pub mid: Kl2dMid,
    pub up_blocks: Vec<Kl2dStage>,
    pub up_order_reversed: bool,
    pub norm_out: (Array, Array),
    pub conv_out: (Array, Array),
    pub norm_groups: i32,
    pub norm_eps: f32,
    pub upsample_f32_accum_on_f16: bool,
}

impl Kl2dDecoder {
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.mid.attn.quantize(bits)
    }

    pub fn head(&self, z: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let h = hooks.run_decode_in(z, &self.conv_in.0, &mut || {
            conv2d(z, &self.conv_in.0, Some(&self.conv_in.1), 1, 1)
        })?;
        let attn_plan = hooks.attention_plan(false, false);
        self.mid.forward(&h, false, attn_plan, false, hooks)
    }

    pub fn tail(&self, head: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let mut h = head.clone();
        if self.up_order_reversed {
            for ub in self.up_blocks.iter().rev() {
                h = ub.forward_up(&h, false, hooks)?;
            }
        } else {
            for ub in &self.up_blocks {
                h = ub.forward_up(&h, false, hooks)?;
            }
        }
        hooks.run_decode_out(&h, &self.conv_out.0, &mut || {
            let x = group_norm(
                &h,
                &self.norm_out.0,
                &self.norm_out.1,
                self.norm_groups,
                self.norm_eps,
            )?;
            conv2d(
                &hooks.silu(&x)?,
                &self.conv_out.0,
                Some(&self.conv_out.1),
                1,
                1,
            )
        })
    }

    pub fn tail_evaluated(&self, head: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let policy = MlxExecPolicy::new();
        policy.materialize(head)?;
        let mut h = head.clone();
        if self.up_order_reversed {
            for ub in self.up_blocks.iter().rev() {
                h = ub.forward_up(&h, true, hooks)?;
            }
        } else {
            for ub in &self.up_blocks {
                h = ub.forward_up(&h, true, hooks)?;
            }
        }
        hooks.run_decode_out(&h, &self.conv_out.0, &mut || {
            let norm = group_norm(
                &h,
                &self.norm_out.0,
                &self.norm_out.1,
                self.norm_groups,
                self.norm_eps,
            )?;
            policy.materialize(&norm)?;
            let activated = hooks.silu(&norm)?;
            policy.materialize(&activated)?;
            drop(norm);
            let out = conv2d(&activated, &self.conv_out.0, Some(&self.conv_out.1), 1, 1)?;
            policy.materialize(&out)?;
            Ok(out)
        })
    }

    pub fn tail_tiled(
        &self,
        head: &Array,
        output_tile_edge: i32,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let tile_edge_at = |remaining_scale: i32| {
            ((output_tile_edge + remaining_scale - 1) / remaining_scale).max(3)
        };
        let mut remaining_scale = self
            .up_blocks
            .iter()
            .filter(|block| block.upsamples())
            .fold(1_i32, |scale, _| scale.saturating_mul(2));
        let mut h = head.clone();
        let stages: Vec<&Kl2dStage> = if self.up_order_reversed {
            self.up_blocks.iter().rev().collect()
        } else {
            self.up_blocks.iter().collect()
        };
        for (index, up) in stages.into_iter().enumerate() {
            hooks.on_trace_stage(&format!("up.{index}.input"), &h)?;
            let current_edge = tile_edge_at(remaining_scale);
            let next_scale = if up.upsamples() {
                (remaining_scale / 2).max(1)
            } else {
                remaining_scale
            };
            h = up.forward_up_tiled(
                &h,
                current_edge,
                tile_edge_at(next_scale),
                self.upsample_f32_accum_on_f16,
                cancel,
                hooks,
            )?;
            hooks.on_trace_stage(&format!("up.{index}.output"), &h)?;
            remaining_scale = next_scale;
        }
        if remaining_scale != 1 {
            return Err(Error::Msg(format!(
                "KL-2D tiled VAE tail ended at remaining spatial scale {remaining_scale}, expected 1"
            )));
        }
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        norm_silu_conv_3x3_tiled_nhwc(
            &h,
            &self.norm_out.0,
            &self.norm_out.1,
            &self.conv_out.0,
            &self.conv_out.1,
            self.norm_groups,
            self.norm_eps,
            output_tile_edge.max(3),
            false,
            cancel,
            hooks,
        )
    }

    pub fn forward(&self, z: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let head = self.head(z, hooks)?;
        self.tail(&head, hooks)
    }

    pub fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.conv_in.0);
        out.push(&self.conv_in.1);
        self.mid.arrays(out);
        for ub in &self.up_blocks {
            ub.arrays(out);
        }
        out.push(&self.norm_out.0);
        out.push(&self.norm_out.1);
        out.push(&self.conv_out.0);
        out.push(&self.conv_out.1);
    }
}

/// Shared 2D AutoencoderKL codec implementation (`ENG-10` / `COMP-2`).
pub struct AutoencoderKl2d {
    config: Kl2dConfig,
    encoder: Option<Kl2dEncoder>,
    decoder: Option<Kl2dDecoder>,
    quant_conv: Option<Kl2dPointwise>,
    post_quant_conv: Option<Kl2dPointwise>,
    bn_mean: Option<Array>,
    bn_std: Option<Array>,
    dtype: Dtype,
    spatial_scale: i32,
    full_res_channels: i32,
}

impl AutoencoderKl2d {
    /// Construct and validate weights under `config`.
    pub fn from_weights(w: &Weights, config: Kl2dConfig) -> Result<Self> {
        let mut config = config;
        if config.dynamic_topology {
            Self::infer_bfl_topology(w, &mut config)?;
        }

        let force_f32 = matches!(config.compute_dtype, Kl2dComputeDtype::ForceF32);
        let encoder = if config.load_encoder {
            Some(Self::load_encoder(w, &config, force_f32)?)
        } else {
            None
        };
        let decoder = if config.load_decoder {
            Some(Self::load_decoder(w, &config, force_f32)?)
        } else {
            None
        };

        let quant_key = match config.key_dialect {
            Kl2dKeyDialect::BflNative => "encoder.quant_conv",
            Kl2dKeyDialect::DiffusersPreTransposed { .. } | Kl2dKeyDialect::Diffusers => {
                "quant_conv"
            }
        };
        let post_quant_key = match config.key_dialect {
            Kl2dKeyDialect::BflNative => "decoder.post_quant_conv",
            Kl2dKeyDialect::DiffusersPreTransposed { .. } | Kl2dKeyDialect::Diffusers => {
                "post_quant_conv"
            }
        };

        let quant_conv = if config.load_encoder {
            load_optional_pointwise(
                w,
                quant_key,
                config.quant_conv,
                config.quant_conv_op,
                force_f32,
            )?
        } else {
            None
        };
        let post_quant_conv = if config.load_decoder {
            load_optional_pointwise(
                w,
                post_quant_key,
                config.post_quant_conv,
                config.quant_conv_op,
                force_f32,
            )?
        } else {
            None
        };

        let (bn_mean, bn_std) = if config.batch_norm_stats {
            let bn_mean = load_array(w, "bn.running_mean", force_f32)?;
            let bn_var = load_array(w, "bn.running_var", force_f32)?;
            let packed_ch = config.latent_channels * PATCH_FACTOR * PATCH_FACTOR;
            if bn_mean.shape() != [packed_ch] || bn_var.shape() != [packed_ch] {
                return Err(Error::Msg(format!(
                    "{}: bn.running_mean/var must have shape [{packed_ch}], got {:?} / {:?}",
                    config.variant_name,
                    bn_mean.shape(),
                    bn_var.shape()
                )));
            }
            let bn_std = sqrt(&add(&bn_var, scalar(config.bn_eps))?)?;
            (Some(bn_mean), Some(bn_std))
        } else {
            (None, None)
        };

        let dtype = decoder
            .as_ref()
            .map(|d| d.conv_in.0.dtype())
            .or_else(|| encoder.as_ref().map(|e| e.conv_in.0.dtype()))
            .unwrap_or(Dtype::Float32);

        let spatial_stages = decoder.as_ref().map_or_else(
            || {
                encoder.as_ref().map_or(0usize, |e| {
                    e.down_blocks.iter().filter(|d| d.downsamples()).count()
                })
            },
            |d| d.up_blocks.iter().filter(|u| u.upsamples()).count(),
        );
        let vae_scale = 1_i32 << spatial_stages;
        let spatial_scale = if config.patchify_2x2 {
            vae_scale * PATCH_FACTOR
        } else {
            vae_scale
        };
        let full_res_channels = decoder.as_ref().map_or(128, |d| d.conv_out.0.shape()[3]);

        Ok(Self {
            config,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            bn_mean,
            bn_std,
            dtype,
            spatial_scale,
            full_res_channels,
        })
    }

    pub fn load_decoder_only(w: &Weights, cfg: &Kl2dConfig) -> Result<Kl2dDecoder> {
        let force_f32 = matches!(cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        Self::load_decoder(w, cfg, force_f32)
    }

    pub fn load_encoder_only(w: &Weights, cfg: &Kl2dConfig) -> Result<Kl2dEncoder> {
        let force_f32 = matches!(cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        Self::load_encoder(w, cfg, force_f32)
    }

    /// Attach an encoder onto an existing codec (e.g. Z-Image `Vae::with_encoder`).
    pub fn attach_encoder(
        &mut self,
        w: &Weights,
        encoder_prefix: impl Into<String>,
        down_blocks: Vec<(usize, bool)>,
    ) -> Result<()> {
        let encoder_prefix = encoder_prefix.into();
        let mut enc_cfg = self.config.clone();
        enc_cfg.load_encoder = true;
        enc_cfg.down_blocks = Some(down_blocks);
        if let Kl2dKeyDialect::DiffusersPreTransposed {
            encoder_prefix: ref mut ep,
            ..
        } = enc_cfg.key_dialect
        {
            *ep = encoder_prefix;
        }
        let force_f32 = matches!(enc_cfg.compute_dtype, Kl2dComputeDtype::ForceF32);
        let encoder = Self::load_encoder(w, &enc_cfg, force_f32)?;
        if !matches!(enc_cfg.quant_conv, Kl2dOptionalLayer::Disabled) {
            let quant_key = match enc_cfg.key_dialect {
                Kl2dKeyDialect::BflNative => "encoder.quant_conv",
                Kl2dKeyDialect::DiffusersPreTransposed { .. } | Kl2dKeyDialect::Diffusers => {
                    "quant_conv"
                }
            };
            self.quant_conv = load_optional_pointwise(
                w,
                quant_key,
                enc_cfg.quant_conv,
                enc_cfg.quant_conv_op,
                force_f32,
            )?;
        }
        self.config = enc_cfg;
        self.encoder = Some(encoder);
        Ok(())
    }

    pub fn config(&self) -> &Kl2dConfig {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Contract latent-to-pixel spatial scale (includes 2x2 packing when `patchify_2x2` is set).
    pub fn spatial_scale(&self) -> i32 {
        self.spatial_scale
    }

    /// Conv-tower spatial scale before any 2x2 latent patchify/unpatchify (`8` for FLUX.2/FLUX.3).
    pub fn vae_spatial_scale(&self) -> i32 {
        if self.config.patchify_2x2 {
            self.spatial_scale / PATCH_FACTOR
        } else {
            self.spatial_scale
        }
    }

    pub fn decoder(&self) -> Option<&Kl2dDecoder> {
        self.decoder.as_ref()
    }

    pub fn decoder_mut(&mut self) -> Option<&mut Kl2dDecoder> {
        self.decoder.as_mut()
    }

    pub fn encoder(&self) -> Option<&Kl2dEncoder> {
        self.encoder.as_ref()
    }

    pub fn encoder_mut(&mut self) -> Option<&mut Kl2dEncoder> {
        self.encoder.as_mut()
    }

    pub fn quant_conv(&self) -> Option<&Kl2dPointwise> {
        self.quant_conv.as_ref()
    }

    pub fn post_quant_conv(&self) -> Option<&Kl2dPointwise> {
        self.post_quant_conv.as_ref()
    }

    pub fn bn_stats(&self) -> Option<(&Array, &Array)> {
        Some((self.bn_std.as_ref()?, self.bn_mean.as_ref()?))
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        if let Some(decoder) = self.decoder.as_mut() {
            decoder.quantize(bits)?;
        }
        if let Some(encoder) = self.encoder.as_mut() {
            encoder.quantize(bits)?;
        }
        Ok(())
    }

    /// Equivalent `gen_core::tiling::VaeTiling` geometry descriptor for raw unpatchified decoder
    /// latents (matches Candle `candle_gen::codecs::AutoencoderKl2d::vae_tiling_geometry`).
    pub fn vae_tiling(&self) -> VaeTiling {
        VaeTiling {
            spatial_scale: self.vae_spatial_scale(),
            temporal_scale: 1,
            causal_temporal: false,
            full_res_channels: self.full_res_channels,
        }
    }

    /// Every parameter array held by this codec (excluding derived constants unless computed as arrays).
    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::new();
        if let Some(enc) = &self.encoder {
            enc.arrays(&mut out);
        }
        if let Some(qc) = &self.quant_conv {
            qc.arrays(&mut out);
        }
        if let Some(dec) = &self.decoder {
            dec.arrays(&mut out);
        }
        if let Some(pqc) = &self.post_quant_conv {
            pqc.arrays(&mut out);
        }
        if let Some(mean) = &self.bn_mean {
            out.push(mean);
        }
        if let Some(std) = &self.bn_std {
            out.push(std);
        }
        out
    }

    /// Bring a caller tensor into the codec's compute dtype according to `config.compute_dtype`.
    pub fn to_compute(&self, x: &Array) -> Result<Array> {
        match self.config.compute_dtype {
            Kl2dComputeDtype::WeightDtypeOutputF32 => {
                if self.dtype == Dtype::Float32 || x.dtype() == self.dtype {
                    Ok(x.clone())
                } else {
                    Ok(x.as_dtype(self.dtype)?)
                }
            }
            Kl2dComputeDtype::Native => Ok(x.clone()),
            Kl2dComputeDtype::ForceF32 => {
                if x.dtype() == Dtype::Float32 {
                    Ok(x.clone())
                } else {
                    Ok(x.as_dtype(Dtype::Float32)?)
                }
            }
        }
    }

    /// Cast output back to `Float32` when `compute_dtype` demands it.
    pub fn to_output(&self, x: Array) -> Result<Array> {
        match self.config.compute_dtype {
            Kl2dComputeDtype::WeightDtypeOutputF32 if self.dtype != Dtype::Float32 => {
                Ok(x.as_dtype(Dtype::Float32)?)
            }
            _ => Ok(x),
        }
    }

    fn scale_scalar(&self, value: f32) -> Result<Array> {
        let s = scalar(value);
        match self.config.compute_dtype {
            Kl2dComputeDtype::WeightDtypeOutputF32 if self.dtype != Dtype::Float32 => {
                Ok(s.as_dtype(self.dtype)?)
            }
            _ => Ok(s),
        }
    }

    /// Undo `(scaling_factor, shift_factor)` affine normalization without touching `0.0` or `1.0`
    /// identity cases (preserving Class (a) bit-exactness across SDXL / 16-ch / FLUX.2 / FLUX.3).
    pub fn denormalize_affine(&self, latents: &Array) -> Result<Array> {
        let sf = self.config.scaling_factor;
        let sh = self.config.shift_factor;
        if sf == 1.0 && sh == 0.0 {
            return Ok(latents.clone());
        }
        let scaled = multiply(latents, self.scale_scalar(1.0 / sf)?)?;
        if sh == 0.0 {
            Ok(scaled)
        } else {
            Ok(add(&scaled, self.scale_scalar(sh)?)?)
        }
    }

    /// Apply `(mean - shift_factor) * scaling_factor` affine normalization cleanly.
    pub fn normalize_affine(&self, mean: &Array) -> Result<Array> {
        let sf = self.config.scaling_factor;
        let sh = self.config.shift_factor;
        if sf == 1.0 && sh == 0.0 {
            return Ok(mean.clone());
        }
        if sh == 0.0 {
            Ok(multiply(mean, self.scale_scalar(sf)?)?)
        } else {
            Ok(multiply(
                &subtract(mean, self.scale_scalar(sh)?)?,
                self.scale_scalar(sf)?,
            )?)
        }
    }

    /// Denormalize BatchNorm-normalized NHWC packed `[B, h, w, 4*C]` latents and unpatchify to
    /// raw `[B, 2*h, 2*w, C]` NHWC `(c, ph, pw)` order.
    pub fn unpack_flux_packed_nhwc(&self, packed: &Array) -> Result<Array> {
        let packed_ch = self.config.latent_channels * PATCH_FACTOR * PATCH_FACTOR;
        let sh = packed.shape();
        if sh.len() != 4 || sh[3] != packed_ch {
            return Err(Error::Msg(format!(
                "{}: packed latent must have NHWC [B, h, w, {packed_ch}], got {sh:?}",
                self.config.variant_name
            )));
        }
        let packed = packed.as_dtype(Dtype::Float32)?;
        let denorm = match (&self.bn_std, &self.bn_mean) {
            (Some(std), Some(mean)) => add(&multiply(&packed, std)?, mean)?,
            _ => packed,
        };
        unpatchify_nhwc_c_first(&denorm)
    }

    /// Denormalize Ideogram `(ph, pw, c)` 3-D token grid `[B, grid_h*grid_w, 4*C]` -> `[B, 2*gh, 2*gw, C]` NHWC.
    pub fn unpack_ideogram_packed_nhwc(
        &self,
        packed: &Array,
        grid_h: i32,
        grid_w: i32,
    ) -> Result<Array> {
        let packed_ch = self.config.latent_channels * PATCH_FACTOR * PATCH_FACTOR;
        let sh = packed.shape();
        if sh.len() != 3 || sh[1] != grid_h.saturating_mul(grid_w) || sh[2] != packed_ch {
            return Err(Error::Msg(format!(
                "Ideogram packed latent must have shape [B, {}, {packed_ch}], got {sh:?}",
                grid_h.saturating_mul(grid_w)
            )));
        }
        let packed = packed.as_dtype(Dtype::Float32)?;
        let denorm = match (&self.bn_std, &self.bn_mean) {
            (Some(std), Some(mean)) => {
                let std = std.reshape(&[1, 1, packed_ch])?;
                let mean = mean.reshape(&[1, 1, packed_ch])?;
                add(&multiply(&packed, &std)?, &mean)?
            }
            _ => packed,
        };
        unpatchify_nhwc_patch_first(&denorm, grid_h, grid_w)
    }

    /// Normalize NCHW patchified `[B, 4*C, h, w]` latents using `(x - bn_mean) / bn_std`.
    pub fn bn_normalize_nchw(&self, patchified: &Array) -> Result<Array> {
        let (Some(mean), Some(std)) = (&self.bn_mean, &self.bn_std) else {
            return Err(Error::Msg(format!(
                "{}: batch-norm stats are not configured on this codec",
                self.config.variant_name
            )));
        };
        let c = mean.shape()[0];
        let mean = mean.reshape(&[1, c, 1, 1])?;
        let std = std.reshape(&[1, c, 1, 1])?;
        let x = patchified.as_dtype(Dtype::Float32)?;
        Ok(divide(&subtract(&x, &mean)?, &std)?)
    }

    // ---- Raw NHWC decode / encode --------------------------------------------------------------

    /// Decode an already-normalized raw NHWC latent `[B, h, w, C_raw]` (pre-patchify when
    /// `patchify_2x2` is set; use [`Self::decode_packed_nhwc`] for packed `[B, h, w, 4*C_raw]`).
    pub fn decode_nhwc(&self, latents: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: codec was loaded without a decoder",
                self.config.variant_name
            ))
        })?;
        let latents = self.to_compute(latents)?;
        let denorm = self.denormalize_affine(&latents)?;
        let z = match &self.post_quant_conv {
            Some(pqc) => pqc.forward(&denorm, false)?,
            None => denorm,
        };
        self.to_output(decoder.forward(&z, hooks)?)
    }

    /// Untiled, evaluated dense reference decode (NHWC `[B, h, w, C_raw]` -> NHWC `[B, H, W, 3]`).
    pub fn decode_nhwc_evaluated(&self, latents: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: codec was loaded without a decoder",
                self.config.variant_name
            ))
        })?;
        let latents = self.to_compute(latents)?;
        let denorm = self.denormalize_affine(&latents)?;
        let z = match &self.post_quant_conv {
            Some(pqc) => pqc.forward(&denorm, false)?,
            None => denorm,
        };
        let head = decoder.head(&z, hooks)?;
        MlxExecPolicy::new().materialize(&head)?;
        self.to_output(decoder.tail_evaluated(&head, hooks)?)
    }

    /// Bounded/tiled R2 decode on raw NHWC `[B, h, w, C_raw]`.
    pub fn decode_nhwc_tiled(
        &self,
        latents: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        hooks.on_trace_stage("latent", latents)?;
        let sh = latents.shape();
        if sh.len() != 4 {
            return Err(Error::Msg(format!(
                "{} tiled decode expects NHWC latents [B, H, W, C], got {sh:?}",
                self.config.variant_name
            )));
        }
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: codec was loaded without a decoder",
                self.config.variant_name
            ))
        })?;
        let (hl, wl) = (sh[1], sh[2]);
        if !self.config.tiling_law.spatial.supported
            || !cfg.needs_tiling(self.vae_tiling(), 1, hl, wl)
        {
            return self.decode_nhwc(latents, hooks);
        }
        let latents = self.to_compute(latents)?;
        let denorm = self.denormalize_affine(&latents)?;
        let z = match &self.post_quant_conv {
            Some(pqc) => pqc.forward(&denorm, false)?,
            None => denorm,
        };
        let head = decoder.head(&z, hooks)?;
        hooks.on_trace_stage("head", &head)?;
        let tile_edge = cfg
            .spatial
            .as_ref()
            .ok_or_else(|| Error::Msg("tiled KL-2D decode requires spatial tiling".into()))?
            .tile_px;
        let out = decoder.tail_tiled(&head, tile_edge, cancel, hooks)?;
        hooks.on_trace_stage("output_compute", &out)?;
        let out = self.to_output(out)?;
        hooks.on_trace_stage("output_f32", &out)?;
        Ok(out)
    }

    /// Decode packed BatchNorm-normalized NHWC `[B, h, w, 4*C]` latents -> NHWC `[B, H, W, 3]`.
    pub fn decode_packed_nhwc(&self, packed: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let raw = self.unpack_flux_packed_nhwc(packed)?;
        self.decode_nhwc(&raw, hooks)
    }

    /// Bounded tiled decode for packed NHWC `[B, h, w, 4*C]` latents -> NHWC `[B, H, W, 3]`.
    pub fn decode_packed_nhwc_tiled(
        &self,
        packed: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let raw = self.unpack_flux_packed_nhwc(packed)?;
        self.decode_nhwc_tiled(&raw, cfg, cancel, hooks)
    }

    /// FLUX.3 token decode: `tokens [h*w, 4*E]` -> NHWC `[1, H, W, 3]`.
    pub fn decode_tokens_nhwc(
        &self,
        tokens: &Array,
        h: i32,
        w: i32,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let packed_ch = self.config.latent_channels * PATCH_FACTOR * PATCH_FACTOR;
        let sh = tokens.shape();
        if h <= 0 || w <= 0 || sh != [h * w, packed_ch] {
            return Err(Error::Msg(format!(
                "{}: decode expects tokens [{}, {packed_ch}] for a {h}x{w} grid, got {sh:?}",
                self.config.variant_name,
                h.max(0) * w.max(0)
            )));
        }
        let grid = tokens.reshape(&[1, h, w, packed_ch])?;
        self.decode_packed_nhwc(&grid, hooks)
    }

    /// Encode NHWC image `[B, H, W, 3]` -> deterministic NHWC normalized mean `[B, H/8, W/8, C_raw]`.
    pub fn encode_mean_nhwc(
        &self,
        image: &Array,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: codec was loaded decode-only",
                self.config.variant_name
            ))
        })?;
        let x = self.to_compute(image)?;
        let body = encoder.forward_body(&x, precise, hooks)?;
        hooks.run_encode_out(&body, &encoder.conv_out.0, &mut || {
            self.encode_out_nhwc(&body, encoder, precise, hooks)
        })
    }

    /// Bounded tiled encode on NHWC image `[B, H, W, 3]` -> deterministic NHWC mean `[B, H/8, W/8, C_raw]`.
    pub fn encode_mean_nhwc_tiled(
        &self,
        image: &Array,
        tile_px: i32,
        cancel: Option<&CancelFlag>,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let s = image.shape();
        if s.len() != 4 {
            return Err(Error::Msg(format!(
                "{} tiled encode expects NHWC image [B, H, W, C], got {s:?}",
                self.config.variant_name
            )));
        }
        if !self.config.tiling_law.spatial.supported || (s[1] <= tile_px && s[2] <= tile_px) {
            return self.encode_mean_nhwc(image, precise, hooks);
        }
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: codec was loaded decode-only",
                self.config.variant_name
            ))
        })?;
        let x = self.to_compute(image)?;
        let body = encoder.forward_body_tiled(&x, tile_px, cancel, precise, hooks)?;
        hooks.run_encode_out(&body, &encoder.conv_out.0, &mut || {
            self.encode_out_nhwc(&body, encoder, precise, hooks)
        })
    }

    /// Public helper running encoder's tail (`norm_out -> silu -> conv_out -> quant_conv -> mean`)
    /// on an already-computed mid-block NHWC output `body`.
    pub fn encode_out_nhwc(
        &self,
        body: &Array,
        encoder: &Kl2dEncoder,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let out = encoder.forward_out(body, hooks)?;
        let moments = match &self.quant_conv {
            Some(qc) => qc.forward(&out, precise)?,
            None => out,
        };
        let c = moments.shape()[3];
        if c % 2 != 0 {
            return Err(Error::Msg(format!(
                "{} encode: expected even 2*C moments channels, got {c}",
                self.config.variant_name
            )));
        }
        let half = c / 2;
        let idx = Array::from_slice(&(0..half).collect::<Vec<i32>>(), &[half]);
        let mean = moments.take_axis(&idx, 3)?;
        let normalized = self.normalize_affine(&mean)?;
        self.to_output(normalized)
    }

    /// FLUX.3 token encode: NHWC image `[1, H, W, 3]` -> `(tokens [h*w, 4*E] f32, (h, w))`.
    pub fn encode_tokens_nhwc(
        &self,
        image: &Array,
        hooks: &dyn Kl2dHooks,
    ) -> Result<(Array, (i32, i32))> {
        let sh = image.shape();
        let down_ratio = self.vae_spatial_scale() * PATCH_FACTOR;
        if sh.len() != 4
            || sh[0] != 1
            || sh[3] != self.config.in_channels
            || sh[1] <= 0
            || sh[2] <= 0
            || sh[1] % down_ratio != 0
            || sh[2] % down_ratio != 0
        {
            return Err(Error::Msg(format!(
                "{}: encode expects [1, H, W, {}] with positive multiples of {down_ratio}, got {sh:?}",
                self.config.variant_name, self.config.in_channels
            )));
        }
        let (h, w) = (sh[1] / down_ratio, sh[2] / down_ratio);
        let mean = self.encode_mean_nhwc(image, false, hooks)?;
        let packed = patchify_nhwc_c_first(&mean)?;
        let normalized = match (&self.bn_mean, &self.bn_std) {
            (Some(m), Some(s)) => divide(&subtract(&packed, m)?, s)?,
            _ => packed,
        };
        let packed_ch = self.config.latent_channels * PATCH_FACTOR * PATCH_FACTOR;
        Ok((normalized.reshape(&[h * w, packed_ch])?, (h, w)))
    }

    // ---- Canonical NCHW entry points (mirroring Candle + LatentCodec) -------------------------

    /// Decode normalized NCHW `[B, C, h, w]` latents -> RGB NCHW `[B, 3, H, W]`.
    pub fn decode_nchw(&self, latents_nchw: &Array, hooks: &dyn Kl2dHooks) -> Result<Array> {
        let nhwc = nchw_to_nhwc_tensor(latents_nchw)?;
        let out_nhwc = if self.config.patchify_2x2 {
            self.decode_packed_nhwc(&nhwc, hooks)?
        } else {
            self.decode_nhwc(&nhwc, hooks)?
        };
        nhwc_to_nchw_tensor(&out_nhwc)
    }

    /// Bounded/tiled decode on normalized NCHW `[B, C, h, w]` -> RGB NCHW `[B, 3, H, W]`.
    pub fn decode_nchw_tiled(
        &self,
        latents_nchw: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let nhwc = nchw_to_nhwc_tensor(latents_nchw)?;
        let out_nhwc = if self.config.patchify_2x2 {
            self.decode_packed_nhwc_tiled(&nhwc, cfg, cancel, hooks)?
        } else {
            self.decode_nhwc_tiled(&nhwc, cfg, cancel, hooks)?
        };
        nhwc_to_nchw_tensor(&out_nhwc)
    }

    /// Encode RGB NCHW `[B, 3, H, W]` -> normalized NCHW `[B, C, H/s, W/s]`.
    pub fn encode_mean_nchw(
        &self,
        image_nchw: &Array,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        let nhwc = nchw_to_nhwc_tensor(image_nchw)?;
        let raw_mean = self.encode_mean_nhwc(&nhwc, precise, hooks)?;
        let raw_nchw = nhwc_to_nchw_tensor(&raw_mean)?;
        if self.config.patchify_2x2 {
            let packed = patchify_nchw_c_first(&raw_nchw)?;
            if self.bn_mean.is_some() {
                self.bn_normalize_nchw(&packed)
            } else {
                Ok(packed)
            }
        } else {
            Ok(raw_nchw)
        }
    }

    /// Bounded/tiled encode on RGB NCHW `[B, 3, H, W]` -> normalized NCHW `[B, C, H/s, W/s]`.
    pub fn encode_mean_nchw_tiled(
        &self,
        image_nchw: &Array,
        tile_px: i32,
        cancel: Option<&CancelFlag>,
        precise: bool,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let nhwc = nchw_to_nhwc_tensor(image_nchw)?;
        let raw_mean = self.encode_mean_nhwc_tiled(&nhwc, tile_px, cancel, precise, hooks)?;
        let raw_nchw = nhwc_to_nchw_tensor(&raw_mean)?;
        if self.config.patchify_2x2 {
            let packed = patchify_nchw_c_first(&raw_nchw)?;
            if self.bn_mean.is_some() {
                self.bn_normalize_nchw(&packed)
            } else {
                Ok(packed)
            }
        } else {
            Ok(raw_nchw)
        }
    }

    // ---- Checkpoint loading helpers ------------------------------------------------------------

    fn infer_bfl_topology(w: &Weights, config: &mut Kl2dConfig) -> Result<()> {
        let mut levels = 0usize;
        while w
            .get(&format!("encoder.down.{levels}.block.0.conv1.weight"))
            .is_some()
        {
            levels += 1;
        }
        if levels == 0 {
            return Err(Error::MissingTensor(
                "encoder.down.0.block.0.conv1.weight".into(),
            ));
        }
        let mut num_res_blocks = 0usize;
        while w
            .get(&format!(
                "encoder.down.0.block.{num_res_blocks}.conv1.weight"
            ))
            .is_some()
        {
            num_res_blocks += 1;
        }
        if num_res_blocks == 0 {
            return Err(Error::MissingTensor(
                "encoder.down.0.block.0.conv1.weight".into(),
            ));
        }
        let mut channels = Vec::with_capacity(levels);
        for l in 0..levels {
            let w_conv1 = w.require(&format!("encoder.down.{l}.block.0.conv1.weight"))?;
            let sh = w_conv1.shape();
            if sh.len() != 4 {
                return Err(Error::Msg(format!(
                    "{}: expected rank-4 conv weight for encoder.down.{l}.block.0.conv1.weight, got {sh:?}",
                    config.variant_name
                )));
            }
            channels.push(sh[0]);
        }
        let conv_in_ch = w.require("encoder.conv_in.weight")?.shape()[0];
        if conv_in_ch % config.norm_groups != 0 {
            return Err(Error::Msg(format!(
                "{}: encoder.conv_in has {conv_in_ch} out channels, not a multiple of GroupNorm({})",
                config.variant_name, config.norm_groups
            )));
        }
        let two_e = w.require("encoder.quant_conv.weight")?.shape()[0];
        if two_e <= 0 || two_e % 2 != 0 {
            return Err(Error::Msg(format!(
                "{}: encoder.quant_conv must have even positive out channels, got {two_e}",
                config.variant_name
            )));
        }
        config.block_out_channels = channels;
        config.layers_per_block = num_res_blocks;
        config.latent_channels = two_e / 2;
        Ok(())
    }

    fn load_encoder(w: &Weights, cfg: &Kl2dConfig, force_f32: bool) -> Result<Kl2dEncoder> {
        let enc_channels = cfg
            .encoder_block_out_channels
            .as_deref()
            .unwrap_or(&cfg.block_out_channels);
        match &cfg.key_dialect {
            Kl2dKeyDialect::BflNative => {
                let levels = enc_channels.len();
                let mut down_blocks = Vec::with_capacity(levels);
                for l in 0..levels {
                    let prefix = format!("encoder.down.{l}");
                    let mut resnets = Vec::with_capacity(cfg.layers_per_block);
                    for j in 0..cfg.layers_per_block {
                        resnets.push(load_resnet(
                            w,
                            &format!("{prefix}.block.{j}"),
                            cfg,
                            force_f32,
                            true,
                        )?);
                    }
                    let downsample = if l + 1 < levels {
                        Some(load_conv_pair(
                            w,
                            &format!("{prefix}.downsample.conv"),
                            &cfg.key_dialect,
                            force_f32,
                        )?)
                    } else {
                        None
                    };
                    down_blocks.push(Kl2dStage {
                        resnets,
                        downsample,
                        upsample: None,
                    });
                }
                Ok(Kl2dEncoder {
                    conv_in: load_conv_pair(w, "encoder.conv_in", &cfg.key_dialect, force_f32)?,
                    down_blocks,
                    mid: load_mid(w, "encoder.mid", cfg, force_f32)?,
                    norm_out: (
                        load_array(w, "encoder.norm_out.weight", force_f32)?,
                        load_array(w, "encoder.norm_out.bias", force_f32)?,
                    ),
                    conv_out: load_conv_pair(w, "encoder.conv_out", &cfg.key_dialect, force_f32)?,
                    norm_groups: cfg.norm_groups,
                    norm_eps: cfg.norm_eps,
                })
            }
            Kl2dKeyDialect::Diffusers => {
                let down_specs = cfg.effective_down_blocks();
                let down_blocks = down_specs
                    .into_iter()
                    .enumerate()
                    .map(|(i, (num_resnets, has_down))| {
                        let prefix = format!("encoder.down_blocks.{i}");
                        let resnets = (0..num_resnets)
                            .map(|j| {
                                load_resnet(
                                    w,
                                    &format!("{prefix}.resnets.{j}"),
                                    cfg,
                                    force_f32,
                                    false,
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let downsample = if has_down {
                            Some(load_conv_pair(
                                w,
                                &format!("{prefix}.downsamplers.0.conv"),
                                &cfg.key_dialect,
                                force_f32,
                            )?)
                        } else {
                            None
                        };
                        Ok(Kl2dStage {
                            resnets,
                            downsample,
                            upsample: None,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Kl2dEncoder {
                    conv_in: load_conv_pair(w, "encoder.conv_in", &cfg.key_dialect, force_f32)?,
                    down_blocks,
                    mid: load_mid(w, "encoder.mid_block", cfg, force_f32)?,
                    norm_out: (
                        load_array(w, "encoder.conv_norm_out.weight", force_f32)?,
                        load_array(w, "encoder.conv_norm_out.bias", force_f32)?,
                    ),
                    conv_out: load_conv_pair(w, "encoder.conv_out", &cfg.key_dialect, force_f32)?,
                    norm_groups: cfg.norm_groups,
                    norm_eps: cfg.norm_eps,
                })
            }
            Kl2dKeyDialect::DiffusersPreTransposed { encoder_prefix, .. } => {
                let p = |s: &str| {
                    if encoder_prefix.is_empty() {
                        s.to_string()
                    } else {
                        format!("{encoder_prefix}.{s}")
                    }
                };
                let down_specs = cfg.effective_down_blocks();
                let down_blocks = down_specs
                    .into_iter()
                    .enumerate()
                    .map(|(i, (num_resnets, has_down))| {
                        let prefix = p(&format!("down_blocks.{i}"));
                        let resnets = (0..num_resnets)
                            .map(|j| {
                                load_resnet(
                                    w,
                                    &format!("{prefix}.resnets.{j}"),
                                    cfg,
                                    force_f32,
                                    false,
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let downsample = if has_down {
                            Some(load_conv_pair(
                                w,
                                &format!("{prefix}.downsamplers.0.conv"),
                                &cfg.key_dialect,
                                force_f32,
                            )?)
                        } else {
                            None
                        };
                        Ok(Kl2dStage {
                            resnets,
                            downsample,
                            upsample: None,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Kl2dEncoder {
                    conv_in: load_conv_pair(w, &p("conv_in.conv"), &cfg.key_dialect, force_f32)?,
                    down_blocks,
                    mid: load_mid(w, &p("mid_block"), cfg, force_f32)?,
                    norm_out: (
                        load_array(w, &p("conv_norm_out.norm.weight"), force_f32)?,
                        load_array(w, &p("conv_norm_out.norm.bias"), force_f32)?,
                    ),
                    conv_out: load_conv_pair(w, &p("conv_out.conv"), &cfg.key_dialect, force_f32)?,
                    norm_groups: cfg.norm_groups,
                    norm_eps: cfg.norm_eps,
                })
            }
        }
    }

    fn load_decoder(w: &Weights, cfg: &Kl2dConfig, force_f32: bool) -> Result<Kl2dDecoder> {
        match &cfg.key_dialect {
            Kl2dKeyDialect::BflNative => {
                let levels = cfg.block_out_channels.len();
                let mut up_blocks = Vec::with_capacity(levels);
                for l in 0..levels {
                    let prefix = format!("decoder.up.{l}");
                    let mut resnets = Vec::with_capacity(cfg.layers_per_block + 1);
                    for j in 0..=(cfg.layers_per_block) {
                        resnets.push(load_resnet(
                            w,
                            &format!("{prefix}.block.{j}"),
                            cfg,
                            force_f32,
                            true,
                        )?);
                    }
                    let upsample = if l != 0 {
                        Some(load_conv_pair(
                            w,
                            &format!("{prefix}.upsample.conv"),
                            &cfg.key_dialect,
                            force_f32,
                        )?)
                    } else {
                        None
                    };
                    up_blocks.push(Kl2dStage {
                        resnets,
                        downsample: None,
                        upsample,
                    });
                }
                Ok(Kl2dDecoder {
                    conv_in: load_conv_pair(w, "decoder.conv_in", &cfg.key_dialect, force_f32)?,
                    mid: load_mid(w, "decoder.mid", cfg, force_f32)?,
                    up_blocks,
                    up_order_reversed: true,
                    norm_out: (
                        load_array(w, "decoder.norm_out.weight", force_f32)?,
                        load_array(w, "decoder.norm_out.bias", force_f32)?,
                    ),
                    conv_out: load_conv_pair(w, "decoder.conv_out", &cfg.key_dialect, force_f32)?,
                    norm_groups: cfg.norm_groups,
                    norm_eps: cfg.norm_eps,
                    upsample_f32_accum_on_f16: cfg.upsample_f32_accum_on_f16,
                })
            }
            Kl2dKeyDialect::Diffusers => {
                let up_specs = cfg.effective_up_blocks();
                let up_blocks = up_specs
                    .into_iter()
                    .enumerate()
                    .map(|(i, (num_resnets, has_up))| {
                        let prefix = format!("decoder.up_blocks.{i}");
                        let resnets = (0..num_resnets)
                            .map(|j| {
                                load_resnet(
                                    w,
                                    &format!("{prefix}.resnets.{j}"),
                                    cfg,
                                    force_f32,
                                    false,
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let upsample = if has_up {
                            Some(load_conv_pair(
                                w,
                                &format!("{prefix}.upsamplers.0.conv"),
                                &cfg.key_dialect,
                                force_f32,
                            )?)
                        } else {
                            None
                        };
                        Ok(Kl2dStage {
                            resnets,
                            downsample: None,
                            upsample,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Kl2dDecoder {
                    conv_in: load_conv_pair(w, "decoder.conv_in", &cfg.key_dialect, force_f32)?,
                    mid: load_mid(w, "decoder.mid_block", cfg, force_f32)?,
                    up_blocks,
                    up_order_reversed: false,
                    norm_out: (
                        load_array(w, "decoder.conv_norm_out.weight", force_f32)?,
                        load_array(w, "decoder.conv_norm_out.bias", force_f32)?,
                    ),
                    conv_out: load_conv_pair(w, "decoder.conv_out", &cfg.key_dialect, force_f32)?,
                    norm_groups: cfg.norm_groups,
                    norm_eps: cfg.norm_eps,
                    upsample_f32_accum_on_f16: cfg.upsample_f32_accum_on_f16,
                })
            }
            Kl2dKeyDialect::DiffusersPreTransposed { decoder_prefix, .. } => {
                let p = |s: &str| {
                    if decoder_prefix.is_empty() {
                        s.to_string()
                    } else {
                        format!("{decoder_prefix}.{s}")
                    }
                };
                let up_specs = cfg.effective_up_blocks();
                let up_blocks = up_specs
                    .into_iter()
                    .enumerate()
                    .map(|(i, (num_resnets, has_up))| {
                        let prefix = p(&format!("up_blocks.{i}"));
                        let resnets = (0..num_resnets)
                            .map(|j| {
                                load_resnet(
                                    w,
                                    &format!("{prefix}.resnets.{j}"),
                                    cfg,
                                    force_f32,
                                    false,
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let upsample = if has_up {
                            Some(load_conv_pair(
                                w,
                                &format!("{prefix}.upsamplers.0.conv"),
                                &cfg.key_dialect,
                                force_f32,
                            )?)
                        } else {
                            None
                        };
                        Ok(Kl2dStage {
                            resnets,
                            downsample: None,
                            upsample,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Kl2dDecoder {
                    conv_in: load_conv_pair(w, &p("conv_in.conv"), &cfg.key_dialect, force_f32)?,
                    mid: load_mid(w, &p("mid_block"), cfg, force_f32)?,
                    up_blocks,
                    up_order_reversed: false,
                    norm_out: (
                        load_array(w, &p("conv_norm_out.norm.weight"), force_f32)?,
                        load_array(w, &p("conv_norm_out.norm.bias"), force_f32)?,
                    ),
                    conv_out: load_conv_pair(w, &p("conv_out.conv"), &cfg.key_dialect, force_f32)?,
                    norm_groups: cfg.norm_groups,
                    norm_eps: cfg.norm_eps,
                    upsample_f32_accum_on_f16: cfg.upsample_f32_accum_on_f16,
                })
            }
        }
    }

    /// Build a pure metadata snapshot summary of this loaded codec.
    pub fn metadata_summary(&self) -> BTreeMap<&'static str, usize> {
        let mut out = BTreeMap::new();
        out.insert("latent_channels", self.config.latent_channels as usize);
        out.insert("spatial_scale", self.spatial_scale as usize);
        out.insert("has_encoder", usize::from(self.encoder.is_some()));
        out.insert("has_decoder", usize::from(self.decoder.is_some()));
        out.insert("patchify_2x2", usize::from(self.config.patchify_2x2));
        out
    }
}

impl LatentCodec for AutoencoderKl2d {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.config.latent_space
    }

    fn normalization(&self) -> Option<&LatentNormalization> {
        self.config.normalization.as_ref()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.config.tiling_law
    }

    fn supports_encode(&self) -> bool {
        self.encoder.is_some()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        self.decode_nchw(latents, &NoopKl2dHooks)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.decode_nchw_tiled(latents, tiling, cancel, &NoopKl2dHooks)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        self.encode_mean_nchw(image, false, &NoopKl2dHooks)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let tile_px = tiling.spatial.as_ref().map_or(i32::MAX, |s| s.tile_px);
        self.encode_mean_nchw_tiled(image, tile_px, cancel, false, &NoopKl2dHooks)
    }
}

impl LatentDecoder for AutoencoderKl2d {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

// ---- Private loading & layout helpers ---------------------------------------------------------

fn load_array(w: &Weights, key: &str, force_f32: bool) -> Result<Array> {
    let arr = w.require(key)?;
    if force_f32 && arr.dtype() != Dtype::Float32 {
        Ok(arr.as_dtype(Dtype::Float32)?)
    } else {
        Ok(arr.clone())
    }
}

fn load_conv_w(w: &Weights, key: &str, dialect: &Kl2dKeyDialect, force_f32: bool) -> Result<Array> {
    let arr = w.require(key)?;
    let transposed = match dialect {
        Kl2dKeyDialect::DiffusersPreTransposed { .. } => arr.clone(),
        Kl2dKeyDialect::Diffusers | Kl2dKeyDialect::BflNative => {
            if arr.ndim() != 4 {
                return Err(Error::Msg(format!(
                    "{key}: expected rank-4 conv weight, got {:?}",
                    arr.shape()
                )));
            }
            arr.transpose_axes(&[0, 2, 3, 1])?
        }
    };
    if force_f32 && transposed.dtype() != Dtype::Float32 {
        Ok(transposed.as_dtype(Dtype::Float32)?)
    } else {
        Ok(transposed)
    }
}

fn load_conv_pair(
    w: &Weights,
    prefix: &str,
    dialect: &Kl2dKeyDialect,
    force_f32: bool,
) -> Result<(Array, Array)> {
    Ok((
        load_conv_w(w, &format!("{prefix}.weight"), dialect, force_f32)?,
        load_array(w, &format!("{prefix}.bias"), force_f32)?,
    ))
}

fn load_squeeze_linear(w: &Weights, base: &str, force_f32: bool) -> Result<(Array, Array)> {
    let weight_key = format!("{base}.weight");
    let cw = w.require(&weight_key)?;
    let sh = cw.shape();
    if sh.len() == 4 && (sh[2] != 1 || sh[3] != 1) {
        return Err(Error::Msg(format!(
            "{weight_key}: expected [O, I] or [O, I, 1, 1], got {sh:?}"
        )));
    }
    if sh.len() < 2 {
        return Err(Error::Msg(format!(
            "{weight_key}: expected rank >= 2, got {sh:?}"
        )));
    }
    let reshaped = cw.reshape(&[sh[0], sh[1]])?;
    let weight = if force_f32 && reshaped.dtype() != Dtype::Float32 {
        reshaped.as_dtype(Dtype::Float32)?
    } else {
        reshaped
    };
    let bias = load_array(w, &format!("{base}.bias"), force_f32)?;
    Ok((weight, bias))
}

fn load_pointwise_adaptable(w: &Weights, base: &str, force_f32: bool) -> Result<AdaptableLinear> {
    if let Some(mut native) = crate::quant::native_lin(w, base, true)? {
        if force_f32 {
            native.cast_weights(Dtype::Float32)?;
        }
        return Ok(native);
    }
    let (weight, bias) = load_squeeze_linear(w, base, force_f32)?;
    Ok(AdaptableLinear::dense(weight, Some(bias)))
}

fn load_optional_pointwise(
    w: &Weights,
    base: &str,
    mode: Kl2dOptionalLayer,
    op: Kl2dPointwiseOp,
    force_f32: bool,
) -> Result<Option<Kl2dPointwise>> {
    match mode {
        Kl2dOptionalLayer::Disabled => Ok(None),
        Kl2dOptionalLayer::Optional => {
            let has = w.get(&format!("{base}.weight")).is_some()
                || w.get(&format!("{base}.scales")).is_some()
                || w.source_projection(base)?.is_some();
            if !has {
                return Ok(None);
            }
            Ok(Some(load_pointwise(w, base, op, force_f32)?))
        }
        Kl2dOptionalLayer::Required => Ok(Some(load_pointwise(w, base, op, force_f32)?)),
    }
}

fn load_pointwise(
    w: &Weights,
    base: &str,
    op: Kl2dPointwiseOp,
    force_f32: bool,
) -> Result<Kl2dPointwise> {
    match op {
        Kl2dPointwiseOp::AdaptablePointwiseLinear => Ok(Kl2dPointwise::Adaptable(
            load_pointwise_adaptable(w, base, force_f32)?,
        )),
        Kl2dPointwiseOp::SqueezeLinear => {
            let (weight, bias) = load_squeeze_linear(w, base, force_f32)?;
            Ok(Kl2dPointwise::Linear { weight, bias })
        }
        Kl2dPointwiseOp::Conv1x1 => {
            let (weight, bias) = load_conv_pair(w, base, &Kl2dKeyDialect::Diffusers, force_f32)?;
            Ok(Kl2dPointwise::Conv1x1 { weight, bias })
        }
    }
}

fn load_resnet(
    w: &Weights,
    prefix: &str,
    cfg: &Kl2dConfig,
    force_f32: bool,
    bfl_shortcut_name: bool,
) -> Result<Kl2dResnet> {
    let shortcut_name = if bfl_shortcut_name {
        "nin_shortcut"
    } else {
        "conv_shortcut"
    };
    let shortcut_base = format!("{prefix}.{shortcut_name}");
    let has_shortcut = w.get(&format!("{shortcut_base}.weight")).is_some()
        || w.get(&format!("{shortcut_base}.scales")).is_some()
        || w.source_projection(&shortcut_base)?.is_some();
    let shortcut = if has_shortcut {
        Some(match cfg.shortcut_op {
            Kl2dShortcutOp::AdaptablePointwiseLinear => Kl2dShortcut::AdaptableLinear(
                load_pointwise_adaptable(w, &shortcut_base, force_f32)?,
            ),
            Kl2dShortcutOp::SqueezeLinear => {
                let (lw, lb) = load_squeeze_linear(w, &shortcut_base, force_f32)?;
                Kl2dShortcut::SqueezeLinear(lw, lb)
            }
            Kl2dShortcutOp::Conv1x1 => {
                let (cw, cb) = load_conv_pair(w, &shortcut_base, &cfg.key_dialect, force_f32)?;
                Kl2dShortcut::Conv1x1(cw, cb)
            }
        })
    } else {
        None
    };
    Ok(Kl2dResnet {
        norm1_w: load_array(w, &format!("{prefix}.norm1.weight"), force_f32)?,
        norm1_b: load_array(w, &format!("{prefix}.norm1.bias"), force_f32)?,
        conv1_w: load_conv_w(
            w,
            &format!("{prefix}.conv1.weight"),
            &cfg.key_dialect,
            force_f32,
        )?,
        conv1_b: load_array(w, &format!("{prefix}.conv1.bias"), force_f32)?,
        norm2_w: load_array(w, &format!("{prefix}.norm2.weight"), force_f32)?,
        norm2_b: load_array(w, &format!("{prefix}.norm2.bias"), force_f32)?,
        conv2_w: load_conv_w(
            w,
            &format!("{prefix}.conv2.weight"),
            &cfg.key_dialect,
            force_f32,
        )?,
        conv2_b: load_array(w, &format!("{prefix}.conv2.bias"), force_f32)?,
        shortcut,
        norm_groups: cfg.norm_groups,
        norm_eps: cfg.norm_eps,
    })
}

fn load_attention(
    w: &Weights,
    prefix: &str,
    cfg: &Kl2dConfig,
    force_f32: bool,
) -> Result<Kl2dAttention> {
    let (gn_name, q_name, k_name, v_name, out_name) = match cfg.key_dialect {
        Kl2dKeyDialect::BflNative => ("norm", "q", "k", "v", "proj_out"),
        Kl2dKeyDialect::Diffusers | Kl2dKeyDialect::DiffusersPreTransposed { .. } => {
            ("group_norm", "to_q", "to_k", "to_v", "to_out.0")
        }
    };
    let load_proj = |name: &str| -> Result<AdaptableLinear> {
        let path = format!("{prefix}.{name}");
        match cfg.attention_op {
            Kl2dAttentionOp::Linear => {
                let mut layer =
                    crate::quant::lin(w, &path, true, crate::quant::DEFAULT_GROUP_SIZE)?;
                if force_f32 {
                    layer.cast_weights(Dtype::Float32)?;
                }
                Ok(layer)
            }
            Kl2dAttentionOp::SqueezeLinear => load_pointwise_adaptable(w, &path, force_f32),
        }
    };
    Ok(Kl2dAttention {
        gn_w: load_array(w, &format!("{prefix}.{gn_name}.weight"), force_f32)?,
        gn_b: load_array(w, &format!("{prefix}.{gn_name}.bias"), force_f32)?,
        q: load_proj(q_name)?,
        k: load_proj(k_name)?,
        v: load_proj(v_name)?,
        out: load_proj(out_name)?,
        norm_groups: cfg.norm_groups,
        norm_eps: cfg.norm_eps,
        transpose_seq: cfg.attention_transpose_seq,
    })
}

fn load_mid(w: &Weights, prefix: &str, cfg: &Kl2dConfig, force_f32: bool) -> Result<Kl2dMid> {
    match cfg.key_dialect {
        Kl2dKeyDialect::BflNative => Ok(Kl2dMid {
            resnet0: load_resnet(w, &format!("{prefix}.block_1"), cfg, force_f32, true)?,
            attn: load_attention(w, &format!("{prefix}.attn_1"), cfg, force_f32)?,
            resnet1: load_resnet(w, &format!("{prefix}.block_2"), cfg, force_f32, true)?,
        }),
        Kl2dKeyDialect::Diffusers | Kl2dKeyDialect::DiffusersPreTransposed { .. } => Ok(Kl2dMid {
            resnet0: load_resnet(w, &format!("{prefix}.resnets.0"), cfg, force_f32, false)?,
            attn: load_attention(w, &format!("{prefix}.attentions.0"), cfg, force_f32)?,
            resnet1: load_resnet(w, &format!("{prefix}.resnets.1"), cfg, force_f32, false)?,
        }),
    }
}

/// Shared halo-tiled 3×3 NHWC convolution stage with [`Kl2dHooks`] guards.
pub fn conv_3x3_tiled_nhwc(
    x: &Array,
    weight: &Array,
    bias: &Array,
    tile_edge: i32,
    is_encoder: bool,
    cancel: Option<&CancelFlag>,
    hooks: &dyn Kl2dHooks,
) -> Result<Array> {
    if cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(Error::Canceled);
    }
    hooks.before_tiled_stage(
        is_encoder,
        x.shape(),
        element_bytes(x),
        weight,
        Some(bias),
        false,
        false,
    )?;
    let full_w = x.shape()[2];
    let out = tiled_conv2d_3x3_nhwc(x, weight, Some(bias), tile_edge, cancel, |tile| {
        hooks.before_tiled_conv_tile(is_encoder, tile, full_w, false, weight, false)?;
        Ok(tile.clone())
    })?;
    hooks.finish_tiled_stage(is_encoder, &out)?;
    Ok(out)
}

/// Shared `GlobalGroupNorm → SiLU → halo-tiled 3×3 NHWC conv` stage with [`Kl2dHooks`] guards.
#[allow(clippy::too_many_arguments)]
pub fn norm_silu_conv_3x3_tiled_nhwc(
    x: &Array,
    norm_w: &Array,
    norm_b: &Array,
    conv_w: &Array,
    conv_b: &Array,
    norm_groups: i32,
    norm_eps: f32,
    tile_edge: i32,
    is_encoder: bool,
    cancel: Option<&CancelFlag>,
    hooks: &dyn Kl2dHooks,
) -> Result<Array> {
    if cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(Error::Canceled);
    }
    hooks.before_tiled_stage(
        is_encoder,
        x.shape(),
        element_bytes(x),
        conv_w,
        None,
        false,
        false,
    )?;
    let full_w = x.shape()[2];
    let norm = GlobalGroupNorm::new(x, norm_w, norm_b, norm_groups, norm_eps)?;
    let out = tiled_conv2d_3x3_nhwc(x, conv_w, Some(conv_b), tile_edge, cancel, |tile| {
        hooks.before_tiled_conv_tile(is_encoder, tile, full_w, true, conv_w, false)?;
        hooks.silu(&norm.apply(tile)?)
    })?;
    hooks.finish_tiled_stage(is_encoder, &out)?;
    Ok(out)
}

/// Shared nearest-2× upsample + halo-tiled 3×3 NHWC convolution stage with `Kl2dHooks` guards.
pub fn upsample_tiled_nhwc(
    x: &Array,
    cw: &Array,
    cb: &Array,
    upsampled_tile_edge: i32,
    f32_accum_on_f16: bool,
    cancel: Option<&CancelFlag>,
    hooks: &dyn Kl2dHooks,
) -> Result<Array> {
    let s = x.shape();
    let up_shape = [s[0], 2 * s[1], 2 * s[2], s[3]];
    let f32_accum = f32_accum_on_f16 && x.dtype() == Dtype::Float16;
    hooks.before_tiled_stage(
        false,
        &up_shape,
        element_bytes(x),
        cw,
        Some(cb),
        false,
        f32_accum,
    )?;
    let up = upsample_nearest(x, 2)?;
    hooks.on_trace_stage("upsample.nearest", &up)?;
    let full_w = up.shape()[2];
    let out = if f32_accum {
        tiled_conv2d_3x3_nhwc_f32_accum(&up, cw, Some(cb), upsampled_tile_edge, cancel, |tile| {
            hooks.before_tiled_conv_tile(false, tile, full_w, false, cw, true)?;
            Ok(tile.clone())
        })?
    } else {
        tiled_conv2d_3x3_nhwc(&up, cw, Some(cb), upsampled_tile_edge, cancel, |tile| {
            hooks.before_tiled_conv_tile(false, tile, full_w, false, cw, false)?;
            Ok(tile.clone())
        })?
    };
    hooks.finish_tiled_stage(false, &out)?;
    Ok(out)
}

/// Canonical iOS/decode attention plan using `VAE_ATTENTION_SCORE_ELEMENTS`.
pub fn bounded_vae_attention_plan() -> AttentionPlan<'static> {
    AttentionPlan::budgeted(crate::attention::AttentionBudget::from_score_elements(
        VAE_ATTENTION_SCORE_ELEMENTS,
        true,
    ))
}

pub fn nchw_to_nhwc_tensor(x: &Array) -> Result<Array> {
    if x.ndim() != 4 {
        return Err(Error::Msg(format!(
            "expected rank-4 NCHW tensor, got shape {:?}",
            x.shape()
        )));
    }
    Ok(x.transpose_axes(&[0, 2, 3, 1])?)
}

pub fn nhwc_to_nchw_tensor(x: &Array) -> Result<Array> {
    if x.ndim() != 4 {
        return Err(Error::Msg(format!(
            "expected rank-4 NHWC tensor, got shape {:?}",
            x.shape()
        )));
    }
    Ok(x.transpose_axes(&[0, 3, 1, 2])?)
}

/// 2×2 unpatchify in NHWC (`(c, ph, pw)` order): `[B, h, w, 4*C]` → `[B, 2*h, 2*w, C]`.
pub fn unpatchify_nhwc_c_first(x: &Array) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 || sh[3] % 4 != 0 {
        return Err(Error::Msg(format!(
            "unpatchify_nhwc_c_first expects [B, h, w, 4*C], got {sh:?}"
        )));
    }
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let c4 = c / 4;
    Ok(x.reshape(&[b, h, w, c4, 2, 2])?
        .transpose_axes(&[0, 1, 4, 2, 5, 3])?
        .reshape(&[b, h * 2, w * 2, c4])?)
}

/// 2×2 patchify in NHWC (`(c, ph, pw)` order): `[B, 2*h, 2*w, C]` → `[B, h, w, 4*C]`.
pub fn patchify_nhwc_c_first(x: &Array) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 || sh[1] % 2 != 0 || sh[2] % 2 != 0 {
        return Err(Error::Msg(format!(
            "patchify_nhwc_c_first expects even spatial dims [B, 2h, 2w, C], got {sh:?}"
        )));
    }
    let (b, h2, w2, c) = (sh[0], sh[1], sh[2], sh[3]);
    let (h, w) = (h2 / 2, w2 / 2);
    Ok(x.reshape(&[b, h, 2, w, 2, c])?
        .transpose_axes(&[0, 1, 3, 5, 2, 4])?
        .reshape(&[b, h, w, c * 4])?)
}

/// Ideogram 2×2 unpatchify in patch-major `(ph, pw, c)` order: `[B, gh*gw, 4*C]` → `[B, 2*gh, 2*gw, C]`.
pub fn unpatchify_nhwc_patch_first(x: &Array, grid_h: i32, grid_w: i32) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 3 || sh[1] != grid_h.saturating_mul(grid_w) || sh[2] % 4 != 0 {
        return Err(Error::Msg(format!(
            "unpatchify_nhwc_patch_first expects [B, {}, 4*C], got {sh:?}",
            grid_h.saturating_mul(grid_w)
        )));
    }
    let channels = sh[2] / 4;
    Ok(x.reshape(&[sh[0], grid_h, grid_w, 2, 2, channels])?
        .transpose_axes(&[0, 1, 3, 2, 4, 5])?
        .reshape(&[sh[0], grid_h * 2, grid_w * 2, channels])?)
}

/// 2×2 patchify in NCHW (`c*4 + ph*2 + pw` order): `[B, C, 2*h, 2*w]` → `[B, 4*C, h, w]`.
pub fn patchify_nchw_c_first(x: &Array) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 || sh[2] % 2 != 0 || sh[3] % 2 != 0 {
        return Err(Error::Msg(format!(
            "patchify_nchw_c_first expects even spatial dims [B, C, 2h, 2w], got {sh:?}"
        )));
    }
    let (b, c, h2, w2) = (sh[0], sh[1], sh[2], sh[3]);
    let (h, w) = (h2 / 2, w2 / 2);
    Ok(x.reshape(&[b, c, h, 2, w, 2])?
        .transpose_axes(&[0, 1, 3, 5, 2, 4])?
        .reshape(&[b, c * 4, h, w])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::latent_codec::TilingQualityClass;

    #[test]
    fn presets_expose_canonical_tiling_laws_and_normalization() {
        let sdxl = Kl2dConfig::sdxl(0.13025);
        assert_eq!(sdxl.tiling_law, &KL2D_SDXL_TILING_LAW);
        assert_eq!(sdxl.latent_space, Some(&SDXL_LATENT_SPACE));
        assert_eq!(sdxl.normalization, Some(SDXL_LATENT_SPACE.normalization));
        assert_eq!(sdxl.norm_eps, 1e-5);

        let flux1 = Kl2dConfig::flux1();
        assert_eq!(flux1.tiling_law, &KL2D_16CH_TILING_LAW);
        assert_eq!(flux1.latent_space, Some(&FLUX1_LATENT_SPACE));
        assert_eq!(flux1.normalization, Some(FLUX1_LATENT_SPACE.normalization));
        assert_eq!(flux1.norm_eps, 1e-6);

        let sd3 = Kl2dConfig::sd3();
        assert_eq!(sd3.tiling_law, &KL2D_16CH_TILING_LAW);
        assert_eq!(sd3.latent_space, Some(&SD3_LATENT_SPACE));
        assert_eq!(sd3.normalization, Some(SD3_LATENT_SPACE.normalization));

        let flux2 = Kl2dConfig::flux2(false, [128, 256, 512, 512]);
        assert_eq!(flux2.tiling_law, &KL2D_FLUX2_TILING_LAW);
        assert_eq!(flux2.latent_space, Some(&FLUX2_PACKED_LATENT_SPACE));
        assert_eq!(
            flux2.normalization,
            Some(FLUX2_PACKED_LATENT_SPACE.normalization)
        );
        assert!(flux2.patchify_2x2 && flux2.batch_norm_stats);

        let flux3 = Kl2dConfig::flux3_dynamic();
        assert_eq!(flux3.tiling_law, &KL2D_FLUX3_TILING_LAW);
        assert_eq!(flux3.normalization, Some(FLUX3_BATCHNORM_NORMALIZATION));
        assert_eq!(
            flux3.tiling_law.spatial.quality_class,
            TilingQualityClass::UntiledLaunchBounded
        );
    }

    #[test]
    fn nhwc_patchify_unpatchify_and_nchw_round_trip_bit_exactly() {
        let n = 2 * 4 * 4;
        let data: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 1.5).collect();
        let nhwc = Array::from_slice(&data, &[1, 4, 4, 2]);
        let packed = patchify_nhwc_c_first(&nhwc).unwrap();
        assert_eq!(packed.shape(), &[1, 2, 2, 8]);
        let round = unpatchify_nhwc_c_first(&packed).unwrap();
        assert_eq!(round.shape(), &[1, 4, 4, 2]);
        assert_eq!(round.as_slice::<f32>(), data.as_slice());

        let nchw = nhwc_to_nchw_tensor(&nhwc).unwrap();
        assert_eq!(nchw.shape(), &[1, 2, 4, 4]);
        let packed_nchw = patchify_nchw_c_first(&nchw).unwrap();
        assert_eq!(packed_nchw.shape(), &[1, 8, 2, 2]);
    }

    #[test]
    fn spatial_scale_and_vae_tiling_distinguish_packed_vs_conv_tower_geometry() {
        use std::collections::HashMap;

        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let mut tensors = HashMap::new();
            let c = 32;
            let k3 = Array::zeros::<f32>(&[c, c, 3, 3]).unwrap();
            let k3_in = Array::zeros::<f32>(&[c, c, 3, 3]).unwrap();
            let k3_out = Array::zeros::<f32>(&[3, c, 3, 3]).unwrap();
            let k_proj = Array::zeros::<f32>(&[c, c]).unwrap();
            let b_c = Array::zeros::<f32>(&[c]).unwrap();
            let b_3 = Array::zeros::<f32>(&[3]).unwrap();

            tensors.insert("decoder.conv_in.weight".into(), k3_in.clone());
            tensors.insert("decoder.conv_in.bias".into(), b_c.clone());
            for r in ["resnets.0", "resnets.1"] {
                for n in ["norm1", "norm2"] {
                    tensors.insert(format!("decoder.mid_block.{r}.{n}.weight"), b_c.clone());
                    tensors.insert(format!("decoder.mid_block.{r}.{n}.bias"), b_c.clone());
                }
                for conv in ["conv1", "conv2"] {
                    tensors.insert(format!("decoder.mid_block.{r}.{conv}.weight"), k3.clone());
                    tensors.insert(format!("decoder.mid_block.{r}.{conv}.bias"), b_c.clone());
                }
            }
            tensors.insert(
                "decoder.mid_block.attentions.0.group_norm.weight".into(),
                b_c.clone(),
            );
            tensors.insert(
                "decoder.mid_block.attentions.0.group_norm.bias".into(),
                b_c.clone(),
            );
            for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                tensors.insert(
                    format!("decoder.mid_block.attentions.0.{proj}.weight"),
                    k_proj.clone(),
                );
                tensors.insert(
                    format!("decoder.mid_block.attentions.0.{proj}.bias"),
                    b_c.clone(),
                );
            }
            for i in 0..3 {
                tensors.insert(
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv.weight"),
                    k3.clone(),
                );
                tensors.insert(
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv.bias"),
                    b_c.clone(),
                );
            }
            tensors.insert("decoder.conv_norm_out.weight".into(), b_c.clone());
            tensors.insert("decoder.conv_norm_out.bias".into(), b_c.clone());
            tensors.insert("decoder.conv_out.weight".into(), k3_out);
            tensors.insert("decoder.conv_out.bias".into(), b_3);

            let weights = Weights::from_map(tensors);

            let mut packed_cfg = Kl2dConfig::flux2(false, [c, c, c, c]);
            packed_cfg.up_blocks = Some(vec![(0, true), (0, true), (0, true), (0, false)]);
            packed_cfg.post_quant_conv = Kl2dOptionalLayer::Disabled;
            packed_cfg.batch_norm_stats = false;
            packed_cfg.attention_op = Kl2dAttentionOp::SqueezeLinear;
            let packed = AutoencoderKl2d::from_weights(&weights, packed_cfg).unwrap();
            assert_eq!(packed.spatial_scale(), 16);
            assert_eq!(packed.vae_spatial_scale(), 8);
            assert_eq!(packed.vae_tiling().spatial_scale, 8);
            assert_eq!(packed.metadata_summary()["spatial_scale"], 16);
            assert_eq!(packed.tiling_law().spatial.spatial_scale, 16);

            let mut plain_cfg = Kl2dConfig::sdxl(0.13025);
            plain_cfg.load_encoder = false;
            plain_cfg.quant_conv = Kl2dOptionalLayer::Disabled;
            plain_cfg.block_out_channels = vec![c, c, c, c];
            plain_cfg.up_blocks = Some(vec![(0, true), (0, true), (0, true), (0, false)]);
            plain_cfg.post_quant_conv = Kl2dOptionalLayer::Disabled;
            plain_cfg.attention_op = Kl2dAttentionOp::SqueezeLinear;
            let plain = AutoencoderKl2d::from_weights(&weights, plain_cfg).unwrap();
            assert_eq!(plain.spatial_scale(), 8);
            assert_eq!(plain.vae_spatial_scale(), 8);
            assert_eq!(plain.vae_tiling().spatial_scale, 8);
            assert_eq!(plain.metadata_summary()["spatial_scale"], 8);
            assert_eq!(plain.tiling_law().spatial.spatial_scale, 8);
        });
    }
}
