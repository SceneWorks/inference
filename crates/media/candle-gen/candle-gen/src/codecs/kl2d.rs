//! Shared 2D AutoencoderKL codec implementation on Candle (`ENG-10` / `COMP-2` / `MEM-1`).
//!
//! Covers all four shipped KL-2D autoencoding parameterizations behind [`LatentCodec`] and
//! [`LatentDecoder`]:
//! - **SD / SDXL (4-ch)**: `sdxl`, `kolors`, `instantid`, `supra2`
//! - **16-ch Diffusers / BFL (FLUX.1 lineage)**: `z-image`, `flux`, `pulid`, `chroma`, `sd3`
//! - **FLUX.2 (32-ch + 2×2 patchify + BatchNorm stats)**: `flux2`, `ideogram`, `moss-image`
//! - **FLUX.3 (`BflNative` + `quant_conv` + `nin_shortcut` + 2×2 patchify + BatchNorm stats +
//!   bounded op-level launches)**: `flux3`
//!
//! Bounded R2 decode (`ExactGlobalNormHalo`) and bounded encode live inside this codec via
//! [`GlobalGroupNorm`], [`tiled_conv2d_3x3_nchw`], and [`downsample_tiled_nchw`], while
//! launch-bounded 4096² execution uses [`super::bounded`].

use std::collections::BTreeMap;

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{self as nn, Conv2dConfig, VarBuilder};

use super::{bounded, LatentCodec};
use crate::attention::{sdpa_budgeted_bhsd, sdpa_budgeted_flat, ATTN_SCORES_BUDGET};
use crate::conv::{budgeted_conv2d, BudgetedConv2d};
use crate::vae_tiling::{downsample_tiled_nchw, tiled_conv2d_3x3_nchw, GlobalGroupNorm};
use crate::{CandleError as Error, LatentDecoder, Result};
use gen_core::latent::{
    LatentNormalization, LatentSpace, FLUX1_LATENT_SPACE, FLUX2_PACKED_LATENT_SPACE,
    SD3_LATENT_SPACE, SDXL_LATENT_SPACE, SVD_LATENT_SPACE,
};
use gen_core::latent_codec::{
    TilingLaw, FLUX3_BATCHNORM_NORMALIZATION, KL2D_16CH_TILING_LAW, KL2D_FLUX2_TILING_LAW,
    KL2D_FLUX3_TILING_LAW, KL2D_SDXL_TILING_LAW,
};
use gen_core::tiling::{TilingConfig, VaeTiling};
use gen_core::CancelFlag;

const DEFAULT_BN_EPS: f64 = 1e-4;
const PATCH_FACTOR: usize = 2;

/// Key naming convention for a KL-2D checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dKeyDialect {
    /// Diffusers `AutoencoderKL` layout (`conv_in`, `mid_block`, `up_blocks.{i}`, `down_blocks.{i}`,
    /// `conv_norm_out`, `conv_shortcut`, optional top-level `quant_conv`/`post_quant_conv`).
    Diffusers,
    /// BFL native `ae.safetensors` layout (`encoder.down.{l}.block.{j}`,
    /// `decoder.up.{l}.block.{j}`, `mid.{block_1,attn_1,block_2}`, `nin_shortcut`, optional
    /// `encoder.quant_conv` / `decoder.post_quant_conv`).
    BflNative,
}

/// Optional 1×1 `quant_conv` / `post_quant_conv` loading policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dOptionalLayer {
    Required,
    Optional,
    Disabled,
}

/// Activation and weight compute dtype behavior for [`AutoencoderKl2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dComputeDtype {
    /// Keep loaded weights in `VarBuilder::dtype()` without forcing `F32`.
    Native,
    /// Convert loaded parameters and runtime inputs to `DType::F32`.
    ForceF32,
}

/// Projection op kind for mid-block self-attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dAttentionOp {
    /// Diffusers `to_q`/`to_k`/`to_v`/`to_out.0` (or `query`/`key`/`value`/`proj_attn` with
    /// `[C, C, 1, 1] -> [C, C]` fallback).
    Linear,
    /// BFL 1×1 convolution projections `q`/`k`/`v`/`proj_out`.
    Conv1x1,
}

/// Exact mid-block attention arithmetic variant preserving bit-exact `DEC-7` parity across
/// shipped Candle VAEs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kl2dAttentionVariant {
    /// SDXL mid-block: F32 upcast, `(C)^(-0.25)` pre-scale on both `q` and `k`, `sdpa_budgeted_bhsd`,
    /// `nn::ops::softmax(scores, D::Minus1)`, cast back to `in_dtype`, linear `to_out`.
    DiffusersSdxl,
    /// Standard Diffusers 16-ch / FLUX.2 mid-block: `seq = [B, HW, C]`, `(C)^(-0.5)`,
    /// `sdpa_budgeted_flat(..., softmax_last_dim)`, linear `to_out`.
    DiffusersFlat,
    /// BFL 16-ch mid-block: `1x1` conv projections, `(C)^(-0.5)`, `sdpa_budgeted_flat(...,
    /// softmax_last_dim)`.
    BflFlat,
    /// FLUX.3 launch-bounded BFL mid-block: `BoundedConv2d` 1×1 projections, `(C)^(-0.5)`,
    /// `sdpa_budgeted_bhsd(..., softmax_last_dim)`, `bounded::add`.
    BflLaunchBounded,
}

/// Complete declarative configuration for constructing [`AutoencoderKl2d`] on Candle.
#[derive(Clone, Debug)]
pub struct Kl2dConfig {
    pub variant_name: &'static str,
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub encoder_block_out_channels: Option<Vec<usize>>,
    pub layers_per_block: usize,
    pub up_blocks: Option<Vec<(usize, bool)>>,
    pub down_blocks: Option<Vec<(usize, bool)>>,
    pub norm_groups: usize,
    pub norm_eps: f64,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub load_encoder: bool,
    pub load_decoder: bool,
    pub quant_conv: Kl2dOptionalLayer,
    pub post_quant_conv: Kl2dOptionalLayer,
    pub key_dialect: Kl2dKeyDialect,
    pub compute_dtype: Kl2dComputeDtype,
    pub cast_input_to_weight_dtype: bool,
    pub attention_op: Kl2dAttentionOp,
    pub attention_variant: Kl2dAttentionVariant,
    pub op_launch_bound: Option<usize>,
    pub patchify_2x2: bool,
    pub batch_norm_stats: bool,
    pub bn_eps: f64,
    pub dynamic_topology: bool,
    pub normalization: Option<LatentNormalization>,
    pub tiling_law: &'static TilingLaw,
    pub latent_space: Option<&'static LatentSpace>,
}

impl Kl2dConfig {
    /// Standard 4-channel SDXL / Kolors / InstantID / Supra2 configuration (`norm_eps = 1e-6` on Candle).
    pub fn sdxl(scaling_factor: f64) -> Self {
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
            norm_eps: 1e-6,
            scaling_factor,
            shift_factor: 0.0,
            load_encoder: true,
            load_decoder: true,
            quant_conv: Kl2dOptionalLayer::Required,
            post_quant_conv: Kl2dOptionalLayer::Required,
            key_dialect: Kl2dKeyDialect::Diffusers,
            compute_dtype: Kl2dComputeDtype::Native,
            cast_input_to_weight_dtype: false,
            attention_op: Kl2dAttentionOp::Linear,
            attention_variant: Kl2dAttentionVariant::DiffusersSdxl,
            op_launch_bound: None,
            patchify_2x2: false,
            batch_norm_stats: false,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: false,
            normalization: Some(LatentNormalization::affine(scaling_factor as f32, 0.0)),
            tiling_law: &KL2D_SDXL_TILING_LAW,
            latent_space,
        }
    }

    /// 16-channel Z-Image Diffusers configuration (`sf = 0.3611`, `shift = 0.1159`).
    pub fn z_image() -> Self {
        Self::kl2d_16ch("z_image", 0.3611, 0.1159)
    }

    /// 16-channel FLUX.1 configuration (defaults to BFL native keys; use [`Self::with_key_dialect`]
    /// for Diffusers checkpoints).
    pub fn flux1() -> Self {
        Self::kl2d_16ch("flux1", 0.3611, 0.1159)
            .with_key_dialect(Kl2dKeyDialect::BflNative)
            .with_attention_op(Kl2dAttentionOp::Conv1x1)
            .with_attention_variant(Kl2dAttentionVariant::BflFlat)
            .with_load_encoder(true)
    }

    /// 16-channel Chroma Diffusers configuration (decode-only, optional `post_quant_conv`).
    pub fn chroma() -> Self {
        Self::kl2d_16ch("chroma", 0.3611, 0.1159)
            .with_post_quant_conv(Kl2dOptionalLayer::Optional)
            .with_cast_input_to_weight_dtype(true)
    }

    /// 16-channel SD3 / SD3.5 Diffusers configuration (`sf = 1.5305`, `shift = 0.0609`).
    pub fn sd3() -> Self {
        Self::kl2d_16ch("sd3", 1.5305, 0.0609)
    }

    /// Shared constructor for 16-channel KL-2D VAEs.
    pub fn kl2d_16ch(variant_name: &'static str, scaling_factor: f64, shift_factor: f64) -> Self {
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
            key_dialect: Kl2dKeyDialect::Diffusers,
            compute_dtype: Kl2dComputeDtype::Native,
            cast_input_to_weight_dtype: false,
            attention_op: Kl2dAttentionOp::Linear,
            attention_variant: Kl2dAttentionVariant::DiffusersFlat,
            op_launch_bound: None,
            patchify_2x2: false,
            batch_norm_stats: false,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: false,
            normalization: Some(LatentNormalization::affine(
                scaling_factor as f32,
                shift_factor as f32,
            )),
            tiling_law: &KL2D_16CH_TILING_LAW,
            latent_space: resolve_16ch_latent_space(scaling_factor, shift_factor),
        }
    }

    /// 32-channel FLUX.2 / Ideogram / MOSS-Image configuration (`2x2` patchify + BatchNorm stats).
    pub fn flux2(load_encoder: bool, decoder_block_out_channels: [usize; 4]) -> Self {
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
            key_dialect: Kl2dKeyDialect::Diffusers,
            compute_dtype: Kl2dComputeDtype::ForceF32,
            cast_input_to_weight_dtype: true,
            attention_op: Kl2dAttentionOp::Linear,
            attention_variant: Kl2dAttentionVariant::DiffusersFlat,
            op_launch_bound: None,
            patchify_2x2: true,
            batch_norm_stats: true,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: false,
            normalization: Some(FLUX2_PACKED_LATENT_SPACE.normalization),
            tiling_law: &KL2D_FLUX2_TILING_LAW,
            latent_space: Some(&FLUX2_PACKED_LATENT_SPACE),
        }
    }

    /// FLUX.3 BFL-native dynamic autoencoder (`quant_conv` + `post_quant_conv` + `nin_shortcut` +
    /// 2×2 patchify + BatchNorm stats + op-level launch bounds for 4096²).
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
            key_dialect: Kl2dKeyDialect::BflNative,
            compute_dtype: Kl2dComputeDtype::ForceF32,
            cast_input_to_weight_dtype: true,
            attention_op: Kl2dAttentionOp::Conv1x1,
            attention_variant: Kl2dAttentionVariant::BflLaunchBounded,
            op_launch_bound: Some(bounded::WORK_ELEMENTS),
            patchify_2x2: true,
            batch_norm_stats: true,
            bn_eps: DEFAULT_BN_EPS,
            dynamic_topology: true,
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

    pub fn with_attention_op(mut self, op: Kl2dAttentionOp) -> Self {
        self.attention_op = op;
        self
    }

    pub fn with_attention_variant(mut self, variant: Kl2dAttentionVariant) -> Self {
        self.attention_variant = variant;
        self
    }

    pub fn with_quant_conv(mut self, mode: Kl2dOptionalLayer) -> Self {
        self.quant_conv = mode;
        self
    }

    pub fn with_post_quant_conv(mut self, mode: Kl2dOptionalLayer) -> Self {
        self.post_quant_conv = mode;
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

    pub fn with_cast_input_to_weight_dtype(mut self, cast: bool) -> Self {
        self.cast_input_to_weight_dtype = cast;
        self
    }

    pub fn with_compute_dtype(mut self, compute_dtype: Kl2dComputeDtype) -> Self {
        self.compute_dtype = compute_dtype;
        self
    }

    pub fn with_factors(mut self, scaling_factor: f64, shift_factor: f64) -> Self {
        self.scaling_factor = scaling_factor;
        self.shift_factor = shift_factor;
        if !self.batch_norm_stats {
            self.normalization = Some(LatentNormalization::affine(
                scaling_factor as f32,
                shift_factor as f32,
            ));
        }
        if self.latent_channels == 16 && !self.patchify_2x2 {
            self.latent_space = resolve_16ch_latent_space(scaling_factor, shift_factor);
        } else if self.latent_channels == 4 && !self.patchify_2x2 {
            self.latent_space = resolve_4ch_latent_space(scaling_factor, shift_factor);
        }
        self
    }

    pub fn with_block_out_channels(mut self, block_out_channels: Vec<usize>) -> Self {
        self.block_out_channels = block_out_channels;
        self
    }

    pub fn with_encoder_block_out_channels(
        mut self,
        encoder_block_out_channels: Option<Vec<usize>>,
    ) -> Self {
        self.encoder_block_out_channels = encoder_block_out_channels;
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

    pub fn with_norm(mut self, norm_groups: usize, norm_eps: f64) -> Self {
        self.norm_groups = norm_groups;
        self.norm_eps = norm_eps;
        self
    }

    pub fn with_in_channels(mut self, in_channels: usize) -> Self {
        self.in_channels = in_channels;
        self
    }

    pub fn with_out_channels(mut self, out_channels: usize) -> Self {
        self.out_channels = out_channels;
        self
    }

    pub fn with_latent_channels(mut self, latent_channels: usize) -> Self {
        self.latent_channels = latent_channels;
        self
    }

    pub fn with_latent_space(mut self, latent_space: Option<&'static LatentSpace>) -> Self {
        self.latent_space = latent_space;
        self
    }

    pub fn with_op_launch_bound(mut self, bound: Option<usize>) -> Self {
        self.op_launch_bound = bound;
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
    scaling_factor: f64,
    shift_factor: f64,
) -> Option<&'static LatentSpace> {
    if shift_factor != 0.0 {
        return None;
    }
    let norm = LatentNormalization::affine(scaling_factor as f32, shift_factor as f32);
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
    scaling_factor: f64,
    shift_factor: f64,
) -> Option<&'static LatentSpace> {
    let norm = LatentNormalization::affine(scaling_factor as f32, shift_factor as f32);
    if norm == FLUX1_LATENT_SPACE.normalization {
        Some(&FLUX1_LATENT_SPACE)
    } else if norm == SD3_LATENT_SPACE.normalization {
        Some(&SD3_LATENT_SPACE)
    } else {
        None
    }
}

/// Family instrumentation hooks injected into [`AutoencoderKl2d`] passes (e.g. component observation
/// telemetry or request-scoped attention budget).
pub trait Kl2dHooks {
    fn observe_component(&self, _component: &str, _tensor: &Tensor) {}

    fn attention_budget(&self) -> usize {
        ATTN_SCORES_BUDGET
    }
}

/// Zero-overhead no-op implementation of [`Kl2dHooks`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopKl2dHooks;

impl Kl2dHooks for NoopKl2dHooks {}

/// Conv2d wrapper switching between standard im2col-budgeted and 4096² launch-bounded kernels.
#[derive(Clone, Debug)]
pub enum Kl2dConv {
    Budgeted(BudgetedConv2d),
    Bounded(bounded::BoundedConv2d),
}

impl Kl2dConv {
    pub fn weight(&self) -> &Tensor {
        match self {
            Self::Budgeted(c) => c.weight(),
            Self::Bounded(c) => c.weight(),
        }
    }

    pub fn bias(&self) -> Option<&Tensor> {
        match self {
            Self::Budgeted(c) => c.bias(),
            Self::Bounded(c) => c.bias(),
        }
    }

    pub fn as_bounded(&self) -> Option<&bounded::BoundedConv2d> {
        match self {
            Self::Bounded(c) => Some(c),
            Self::Budgeted(_) => None,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Budgeted(c) => Ok(c.forward(x)?),
            Self::Bounded(c) => c.forward(x),
        }
    }

    pub fn forward_downsample(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Budgeted(c) => {
                let padded = x
                    .pad_with_zeros(D::Minus1, 0, 1)?
                    .pad_with_zeros(D::Minus2, 0, 1)?;
                Ok(c.forward(&padded)?)
            }
            Self::Bounded(c) => bounded::downsample(x, c),
        }
    }
}

/// GroupNorm wrapper retaining affine weights for [`GlobalGroupNorm`] and `frozen_tensors`.
#[derive(Clone, Debug)]
pub struct Kl2dNorm {
    dense: Option<nn::GroupNorm>,
    bounded: Option<bounded::BoundedGroupNorm>,
    weight: Tensor,
    bias: Tensor,
    groups: usize,
    eps: f64,
}

impl Kl2dNorm {
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    pub fn as_bounded(&self) -> Option<&bounded::BoundedGroupNorm> {
        self.bounded.as_ref()
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(bounded) = &self.bounded {
            bounded.forward(x)
        } else if let Some(dense) = &self.dense {
            __model_proof_output!(Ok(dense.forward(x)?))
        } else {
            Err(Error::Msg("Kl2dNorm missing inner GroupNorm".into()))
        }
    }

    pub fn global(&self, x: &Tensor) -> Result<GlobalGroupNorm> {
        GlobalGroupNorm::new(x, &self.weight, &self.bias, self.groups, self.eps)
    }
}

/// VAE ResNet block: `GroupNorm -> SiLU -> Conv3x3 x2 + optional 1x1 shortcut`.
#[derive(Clone, Debug)]
pub struct Kl2dResnet {
    norm1: Kl2dNorm,
    conv1: Kl2dConv,
    norm2: Kl2dNorm,
    conv2: Kl2dConv,
    shortcut: Option<Kl2dConv>,
    output_scale_factor: f64,
    launch_bounded: bool,
}

impl Kl2dResnet {
    pub fn norm1(&self) -> &Kl2dNorm {
        &self.norm1
    }

    pub fn norm2(&self) -> &Kl2dNorm {
        &self.norm2
    }

    pub fn conv1(&self) -> &Kl2dConv {
        &self.conv1
    }

    pub fn conv2(&self) -> &Kl2dConv {
        &self.conv2
    }

    pub fn shortcut(&self) -> Option<&Kl2dConv> {
        self.shortcut.as_ref()
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.launch_bounded {
            let h = self
                .conv1
                .forward(&bounded::silu(&self.norm1.forward(x)?)?)?;
            let h = self
                .conv2
                .forward(&bounded::silu(&self.norm2.forward(&h)?)?)?;
            let res = match &self.shortcut {
                Some(sc) => sc.forward(x)?,
                None => x.clone(),
            };
            let out = bounded::add(&res, &h)?;
            if self.output_scale_factor != 1.0 {
                return Ok((out / self.output_scale_factor)?);
            }
            return Ok(out);
        }

        let res = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        let h = self
            .conv1
            .forward(&nn::ops::silu(&self.norm1.forward(x)?)?)?;
        let h = self
            .conv2
            .forward(&nn::ops::silu(&self.norm2.forward(&h)?)?)?;
        if self.output_scale_factor != 1.0 {
            Ok(((res + h)? / self.output_scale_factor)?)
        } else {
            Ok((res + h)?)
        }
    }

    pub fn forward_tiled(
        &self,
        x: &Tensor,
        tile_edge: usize,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let residual = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        let apply_silu = |t: &Tensor| -> Result<Tensor> {
            if self.launch_bounded {
                bounded::silu(t)
            } else {
                Ok(nn::ops::silu(t)?)
            }
        };
        let norm1 = self.norm1.global(x)?;
        let h = tiled_conv2d_3x3_nchw(
            x,
            tile_edge,
            cancel,
            |tile| apply_silu(&norm1.apply(tile)?),
            |tile| self.conv1.forward(tile),
        )?;
        let norm2 = self.norm2.global(&h)?;
        let h = tiled_conv2d_3x3_nchw(
            &h,
            tile_edge,
            cancel,
            |tile| apply_silu(&norm2.apply(tile)?),
            |tile| self.conv2.forward(tile),
        )?;
        let out = if self.launch_bounded {
            bounded::add(&residual, &h)?
        } else {
            (residual + h)?
        };
        if self.output_scale_factor != 1.0 {
            Ok((out / self.output_scale_factor)?)
        } else {
            Ok(out)
        }
    }

    pub fn tensors(&self, out: &mut Vec<Tensor>) {
        out.push(self.norm1.weight.clone());
        out.push(self.norm1.bias.clone());
        push_conv_tensors(&self.conv1, out);
        out.push(self.norm2.weight.clone());
        out.push(self.norm2.bias.clone());
        push_conv_tensors(&self.conv2, out);
        if let Some(sc) = &self.shortcut {
            push_conv_tensors(sc, out);
        }
    }
}

/// Attention projection wrapper supporting both Linear and Conv1x1 layouts.
#[derive(Clone, Debug)]
pub enum Kl2dAttnProj {
    Linear(nn::Linear),
    Conv1x1(Kl2dConv),
}

impl Kl2dAttnProj {
    pub fn as_linear(&self) -> Option<&nn::Linear> {
        match self {
            Self::Linear(l) => Some(l),
            Self::Conv1x1(_) => None,
        }
    }

    pub fn as_conv(&self) -> Option<&Kl2dConv> {
        match self {
            Self::Conv1x1(c) => Some(c),
            Self::Linear(_) => None,
        }
    }

    fn forward_seq(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Linear(l) => __model_proof_output!(Ok(l.forward(x)?)),
            Self::Conv1x1(_) => Err(Error::Msg(
                "Kl2dAttnProj::forward_seq called on Conv1x1 projection".into(),
            )),
        }
    }

    fn forward_nchw(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Conv1x1(c) => c.forward(x),
            Self::Linear(_) => Err(Error::Msg(
                "Kl2dAttnProj::forward_nchw called on Linear projection".into(),
            )),
        }
    }

    fn tensors(&self, out: &mut Vec<Tensor>) {
        match self {
            Self::Linear(l) => {
                out.push(l.weight().clone());
                if let Some(b) = l.bias() {
                    out.push(b.clone());
                }
            }
            Self::Conv1x1(c) => push_conv_tensors(c, out),
        }
    }
}

/// Mid-block single-head spatial self-attention.
#[derive(Clone, Debug)]
pub struct Kl2dAttention {
    norm: Kl2dNorm,
    q: Kl2dAttnProj,
    k: Kl2dAttnProj,
    v: Kl2dAttnProj,
    out: Kl2dAttnProj,
    variant: Kl2dAttentionVariant,
}

impl Kl2dAttention {
    pub fn norm(&self) -> &Kl2dNorm {
        &self.norm
    }

    pub fn projections(&self) -> (&Kl2dAttnProj, &Kl2dAttnProj, &Kl2dAttnProj, &Kl2dAttnProj) {
        (&self.q, &self.k, &self.v, &self.out)
    }

    pub fn forward(&self, x: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        match self.variant {
            Kl2dAttentionVariant::DiffusersSdxl => {
                let in_dtype = x.dtype();
                let xs = self
                    .norm
                    .forward(x)?
                    .reshape((b, c, h * w))?
                    .transpose(1, 2)?;
                let q = self
                    .q
                    .forward_seq(&xs)?
                    .reshape((b, h * w, 1, c))?
                    .transpose(1, 2)?
                    .to_dtype(DType::F32)?;
                let k = self
                    .k
                    .forward_seq(&xs)?
                    .reshape((b, h * w, 1, c))?
                    .transpose(1, 2)?
                    .to_dtype(DType::F32)?;
                let v = self
                    .v
                    .forward_seq(&xs)?
                    .reshape((b, h * w, 1, c))?
                    .transpose(1, 2)?
                    .to_dtype(DType::F32)?;
                let scale = f64::powf(c as f64, -0.25);
                let q = (q * scale)?;
                let k = (k * scale)?;
                let xs = sdpa_budgeted_bhsd(
                    &q,
                    &k,
                    &v,
                    1.0,
                    None,
                    |scores| nn::ops::softmax(scores, D::Minus1),
                    hooks.attention_budget(),
                )?;
                let xs = xs
                    .to_dtype(in_dtype)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .flatten_from(D::Minus2)?;
                let xs = self.out.forward_seq(&xs)?.t()?.reshape((b, c, h, w))?;
                Ok((xs + x)?)
            }
            Kl2dAttentionVariant::DiffusersFlat => {
                let normed = self.norm.forward(x)?;
                let seq = normed
                    .reshape((b, c, h * w))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let q = self.q.forward_seq(&seq)?;
                let k = self.k.forward_seq(&seq)?;
                let v = self.v.forward_seq(&seq)?;
                let scale = (c as f64).powf(-0.5);
                let o = sdpa_budgeted_flat(
                    &q,
                    &k,
                    &v,
                    scale,
                    nn::ops::softmax_last_dim,
                    hooks.attention_budget(),
                )?;
                let o = self
                    .out
                    .forward_seq(&o)?
                    .transpose(1, 2)?
                    .reshape((b, c, h, w))?;
                Ok((x + o)?)
            }
            Kl2dAttentionVariant::BflFlat => {
                let normed = self.norm.forward(x)?;
                let q = self.q.forward_nchw(&normed)?.flatten_from(2)?.t()?;
                let k = self.k.forward_nchw(&normed)?.flatten_from(2)?.t()?;
                let v = self.v.forward_nchw(&normed)?.flatten_from(2)?.t()?;
                let scale = 1.0 / (c as f64).sqrt();
                let o = sdpa_budgeted_flat(
                    &q,
                    &k,
                    &v,
                    scale,
                    nn::ops::softmax_last_dim,
                    hooks.attention_budget(),
                )?;
                let o = o.t()?.reshape((b, c, h, w))?;
                let o = self.out.forward_nchw(&o)?;
                Ok((o + x)?)
            }
            Kl2dAttentionVariant::BflLaunchBounded => {
                let y = self.norm.forward(x)?;
                let seq = |proj: &Kl2dAttnProj| -> Result<Tensor> {
                    Ok(proj
                        .forward_nchw(&y)?
                        .reshape((b, c, h * w))?
                        .transpose(1, 2)?
                        .unsqueeze(1)?
                        .contiguous()?)
                };
                let q = seq(&self.q)?;
                let k = seq(&self.k)?;
                let v = seq(&self.v)?;
                let scale = 1.0 / (c as f64).sqrt();
                let o = sdpa_budgeted_bhsd(
                    &q,
                    &k,
                    &v,
                    scale,
                    None,
                    nn::ops::softmax_last_dim,
                    hooks.attention_budget(),
                )?;
                let o = o
                    .squeeze(1)?
                    .transpose(1, 2)?
                    .reshape((b, c, h, w))?
                    .contiguous()?;
                bounded::add(x, &self.out.forward_nchw(&o)?)
            }
        }
    }

    pub fn tensors(&self, out: &mut Vec<Tensor>) {
        out.push(self.norm.weight.clone());
        out.push(self.norm.bias.clone());
        self.q.tensors(out);
        self.k.tensors(out);
        self.v.tensors(out);
        self.out.tensors(out);
    }
}

/// Mid-block: `resnet0 -> attention -> resnet1`.
#[derive(Clone, Debug)]
pub struct Kl2dMid {
    pub resnet0: Kl2dResnet,
    pub attn: Kl2dAttention,
    pub resnet1: Kl2dResnet,
}

impl Kl2dMid {
    pub fn forward(&self, x: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let h = self.resnet0.forward(x)?;
        let h = self.attn.forward(&h, hooks)?;
        self.resnet1.forward(&h)
    }

    pub fn tensors(&self, out: &mut Vec<Tensor>) {
        self.resnet0.tensors(out);
        self.attn.tensors(out);
        self.resnet1.tensors(out);
    }
}

/// One encoder down-stage or decoder up-stage.
#[derive(Clone, Debug)]
pub struct Kl2dStage {
    pub resnets: Vec<Kl2dResnet>,
    pub downsample: Option<Kl2dConv>,
    pub upsample: Option<Kl2dConv>,
    launch_bounded: bool,
}

impl Kl2dStage {
    pub fn upsamples(&self) -> bool {
        self.upsample.is_some()
    }

    pub fn downsamples(&self) -> bool {
        self.downsample.is_some()
    }

    fn forward_down(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h)?;
        }
        if let Some(ds) = &self.downsample {
            h = ds.forward_downsample(&h)?;
        }
        Ok(h)
    }

    fn forward_up(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h)?;
        }
        if let Some(conv) = &self.upsample {
            let (_, _, height, width) = h.dims4()?;
            let up = if self.launch_bounded {
                bounded::nearest2d(&h, 2 * height, 2 * width)?
            } else {
                h.upsample_nearest2d(2 * height, 2 * width)?
            };
            h = conv.forward(&up)?;
        }
        Ok(h)
    }

    fn forward_up_tiled(
        &self,
        x: &Tensor,
        tile_edge: usize,
        upsampled_tile_edge: usize,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        if self.downsample.is_some() {
            return Err(Error::Msg(
                "KL-2D tiled decode cannot run an encoder/downsample block".into(),
            ));
        }
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward_tiled(&h, tile_edge, cancel)?;
        }
        if let Some(conv) = &self.upsample {
            let (_, _, height, width) = h.dims4()?;
            let up = if self.launch_bounded {
                bounded::nearest2d(&h, 2 * height, 2 * width)?
            } else {
                h.upsample_nearest2d(2 * height, 2 * width)?
            };
            h = tiled_conv2d_3x3_nchw(
                &up,
                upsampled_tile_edge,
                cancel,
                |tile| Ok(tile.clone()),
                |tile| conv.forward(tile),
            )?;
        }
        Ok(h)
    }

    pub fn tensors(&self, out: &mut Vec<Tensor>) {
        for r in &self.resnets {
            r.tensors(out);
        }
        if let Some(ds) = &self.downsample {
            push_conv_tensors(ds, out);
        }
        if let Some(us) = &self.upsample {
            push_conv_tensors(us, out);
        }
    }
}

/// KL-2D encoder tower.
#[derive(Clone, Debug)]
pub struct Kl2dEncoder {
    pub conv_in: Kl2dConv,
    pub down_blocks: Vec<Kl2dStage>,
    pub mid: Kl2dMid,
    pub norm_out: Kl2dNorm,
    pub conv_out: Kl2dConv,
    launch_bounded: bool,
}

impl Kl2dEncoder {
    pub fn forward(&self, x: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x)?;
        for db in &self.down_blocks {
            h = db.forward_down(&h)?;
        }
        h = self.mid.forward(&h, hooks)?;
        let h = self.norm_out.forward(&h)?;
        let h = if self.launch_bounded {
            bounded::silu(&h)?
        } else {
            nn::ops::silu(&h)?
        };
        self.conv_out.forward(&h)
    }

    pub fn forward_tiled(
        &self,
        x: &Tensor,
        tile_px: usize,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        if self.launch_bounded {
            return self.forward(x, hooks);
        }
        let mut h = tiled_conv2d_3x3_nchw(
            x,
            tile_px.max(3),
            cancel,
            |tile| Ok(tile.clone()),
            |tile| self.conv_in.forward(tile),
        )?;
        let mut scale = 1usize;
        for db in &self.down_blocks {
            let edge = tile_px.div_ceil(scale).max(3);
            for r in &db.resnets {
                h = r.forward_tiled(&h, edge, cancel)?;
            }
            if let Some(ds) = &db.downsample {
                scale = scale.saturating_mul(2);
                let down_edge = tile_px.div_ceil(scale).max(1);
                h = downsample_tiled_nchw(&h, down_edge, cancel, |tile| ds.forward(tile))?;
            }
        }
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        h = self.mid.forward(&h, hooks)?;
        let h = nn::ops::silu(&self.norm_out.forward(&h)?)?;
        self.conv_out.forward(&h)
    }

    pub fn tensors(&self, out: &mut Vec<Tensor>) {
        push_conv_tensors(&self.conv_in, out);
        for db in &self.down_blocks {
            db.tensors(out);
        }
        self.mid.tensors(out);
        out.push(self.norm_out.weight.clone());
        out.push(self.norm_out.bias.clone());
        push_conv_tensors(&self.conv_out, out);
    }
}

/// KL-2D decoder tower.
#[derive(Clone, Debug)]
pub struct Kl2dDecoder {
    pub conv_in: Kl2dConv,
    pub mid: Kl2dMid,
    pub up_blocks: Vec<Kl2dStage>,
    pub up_order_reversed: bool,
    pub norm_out: Kl2dNorm,
    pub conv_out: Kl2dConv,
    launch_bounded: bool,
}

impl Kl2dDecoder {
    pub fn head(&self, z: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let h = self.conv_in.forward(z)?;
        self.mid.forward(&h, hooks)
    }

    pub fn tail(&self, head: &Tensor) -> Result<Tensor> {
        let mut h = head.clone();
        if self.up_order_reversed {
            for ub in self.up_blocks.iter().rev() {
                h = ub.forward_up(&h)?;
            }
        } else {
            for ub in &self.up_blocks {
                h = ub.forward_up(&h)?;
            }
        }
        let h = self.norm_out.forward(&h)?;
        let h = if self.launch_bounded {
            bounded::silu(&h)?
        } else {
            nn::ops::silu(&h)?
        };
        self.conv_out.forward(&h)
    }

    pub fn tail_tiled(
        &self,
        head: &Tensor,
        output_tile_edge: usize,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let tile_edge_at = |remaining: usize| output_tile_edge.div_ceil(remaining.max(1)).max(3);
        let mut remaining = self
            .up_blocks
            .iter()
            .filter(|block| block.upsamples())
            .fold(1usize, |scale, _| scale.saturating_mul(2));
        let mut h = head.clone();
        let stages: Vec<&Kl2dStage> = if self.up_order_reversed {
            self.up_blocks.iter().rev().collect()
        } else {
            self.up_blocks.iter().collect()
        };
        for up in stages {
            let current = tile_edge_at(remaining);
            let next = if up.upsamples() {
                (remaining / 2).max(1)
            } else {
                remaining
            };
            h = up.forward_up_tiled(&h, current, tile_edge_at(next), cancel)?;
            remaining = next;
        }
        if remaining != 1 {
            return Err(Error::Msg(format!(
                "KL-2D tiled VAE tail ended at remaining spatial scale {remaining}, expected 1"
            )));
        }
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let norm = self.norm_out.global(&h)?;
        tiled_conv2d_3x3_nchw(
            &h,
            output_tile_edge.max(3),
            cancel,
            |tile| {
                let normed = norm.apply(tile)?;
                if self.launch_bounded {
                    bounded::silu(&normed)
                } else {
                    Ok(nn::ops::silu(&normed)?)
                }
            },
            |tile| self.conv_out.forward(tile),
        )
    }

    pub fn forward(&self, z: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let head = self.head(z, hooks)?;
        self.tail(&head)
    }

    pub fn tensors(&self, out: &mut Vec<Tensor>) {
        push_conv_tensors(&self.conv_in, out);
        self.mid.tensors(out);
        for ub in &self.up_blocks {
            ub.tensors(out);
        }
        out.push(self.norm_out.weight.clone());
        out.push(self.norm_out.bias.clone());
        push_conv_tensors(&self.conv_out, out);
    }
}

/// Shared 2D AutoencoderKL codec implementation (`ENG-10` / `COMP-2`).
pub struct AutoencoderKl2d {
    config: Kl2dConfig,
    encoder: Option<Kl2dEncoder>,
    decoder: Option<Kl2dDecoder>,
    quant_conv: Option<Kl2dConv>,
    post_quant_conv: Option<Kl2dConv>,
    bn_mean: Option<Tensor>,
    bn_std: Option<Tensor>,
    dtype: DType,
    device: Device,
    spatial_scale: usize,
    full_res_channels: usize,
}

impl std::fmt::Debug for AutoencoderKl2d {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutoencoderKl2d")
            .field("variant_name", &self.config.variant_name)
            .field("dtype", &self.dtype)
            .field("spatial_scale", &self.spatial_scale)
            .field("full_res_channels", &self.full_res_channels)
            .field("has_encoder", &self.encoder.is_some())
            .field("has_decoder", &self.decoder.is_some())
            .finish_non_exhaustive()
    }
}

impl AutoencoderKl2d {
    /// Build from a [`VarBuilder`] under `config`.
    pub fn from_var_builder(vb: &VarBuilder<'_>, config: Kl2dConfig) -> Result<Self> {
        Self::load(vb, config, false)
    }

    /// Bound CUDA decoder operations while keeping the encoder's original execution path.
    pub fn from_var_builder_with_bounded_cuda_decoder(
        vb: &VarBuilder<'_>,
        config: Kl2dConfig,
    ) -> Result<Self> {
        Self::load(vb, config, vb.device().is_cuda())
    }

    fn load(vb: &VarBuilder<'_>, mut config: Kl2dConfig, bound_decoder_ops: bool) -> Result<Self> {
        if config.dynamic_topology {
            Self::infer_bfl_topology(vb, &mut config)?;
        }

        let force_f32 = matches!(config.compute_dtype, Kl2dComputeDtype::ForceF32);
        let target_dtype = if force_f32 { DType::F32 } else { vb.dtype() };
        let launch_bounded = config.op_launch_bound.is_some();
        let decoder_launch_bounded = launch_bounded || bound_decoder_ops;

        let encoder = if config.load_encoder {
            Some(Self::load_encoder(vb, &config, force_f32, launch_bounded)?)
        } else {
            None
        };
        let decoder = if config.load_decoder {
            Some(Self::load_decoder(
                vb,
                &config,
                force_f32,
                decoder_launch_bounded,
            )?)
        } else {
            None
        };

        let quant_key = match config.key_dialect {
            Kl2dKeyDialect::BflNative => "encoder.quant_conv",
            Kl2dKeyDialect::Diffusers => "quant_conv",
        };
        let post_quant_key = match config.key_dialect {
            Kl2dKeyDialect::BflNative => "decoder.post_quant_conv",
            Kl2dKeyDialect::Diffusers => "post_quant_conv",
        };

        let quant_conv = if config.load_encoder {
            let two_e = 2 * config.latent_channels;
            load_optional_conv1x1(
                vb,
                quant_key,
                two_e,
                two_e,
                config.quant_conv,
                force_f32,
                launch_bounded,
                config.dynamic_topology,
            )?
        } else {
            None
        };
        let post_quant_conv = if config.load_decoder {
            load_optional_conv1x1(
                vb,
                post_quant_key,
                config.latent_channels,
                config.latent_channels,
                config.post_quant_conv,
                force_f32,
                decoder_launch_bounded,
                config.dynamic_topology,
            )?
        } else {
            None
        };

        let (bn_mean, bn_std) = if config.batch_norm_stats {
            let packed_ch = config.latent_channels * PATCH_FACTOR * PATCH_FACTOR;
            if config.dynamic_topology {
                let bn_mean = require_unchecked(vb, "bn.running_mean")?;
                let bn_var = require_unchecked(vb, "bn.running_var")?;
                if bn_mean.dims() != [packed_ch] || bn_var.dims() != [packed_ch] {
                    return Err(Error::Msg(format!(
                        "bn.running_mean/var must be [{packed_ch}] (4·EMBED_DIM), got {:?} / {:?}",
                        bn_mean.dims(),
                        bn_var.dims()
                    )));
                }
                let bn_mean = if force_f32 && bn_mean.dtype() != DType::F32 {
                    bn_mean.to_dtype(DType::F32)?
                } else {
                    bn_mean
                };
                let bn_var = if force_f32 && bn_var.dtype() != DType::F32 {
                    bn_var.to_dtype(DType::F32)?
                } else {
                    bn_var
                };
                let bn_std = (bn_var + config.bn_eps)?.sqrt()?;
                (
                    Some(bn_mean.reshape((1, packed_ch, 1, 1))?),
                    Some(bn_std.reshape((1, packed_ch, 1, 1))?),
                )
            } else {
                let bn_mean = load_tensor(vb, "bn.running_mean", packed_ch, force_f32)?;
                let bn_var = load_tensor(vb, "bn.running_var", packed_ch, force_f32)?;
                let bn_std = (bn_var + config.bn_eps)?.sqrt()?;
                (
                    Some(bn_mean.reshape((1, packed_ch, 1, 1))?),
                    Some(bn_std.reshape((1, packed_ch, 1, 1))?),
                )
            }
        } else {
            (None, None)
        };

        let stages = config.block_out_channels.len();
        let spatial_scale = if let Some(dec) = &decoder {
            let up_count = dec.up_blocks.iter().filter(|b| b.upsamples()).count();
            let vae_scale = 1usize << up_count;
            if config.patchify_2x2 {
                vae_scale * PATCH_FACTOR
            } else {
                vae_scale
            }
        } else {
            let down_count = stages.saturating_sub(1);
            let vae_scale = 1usize << down_count;
            if config.patchify_2x2 {
                vae_scale * PATCH_FACTOR
            } else {
                vae_scale
            }
        };
        let full_res_channels = config.block_out_channels.first().copied().unwrap_or(128);

        Ok(Self {
            config,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            bn_mean,
            bn_std,
            dtype: target_dtype,
            device: vb.device().clone(),
            spatial_scale,
            full_res_channels,
        })
    }

    /// Build an encode-only [`AutoencoderKl2d`] from a [`VarBuilder`] already rooted at the
    /// encoder subtree (`conv_in`, `down_blocks`/`down`, `mid_block`/`mid`, `conv_norm_out`/`norm_out`,
    /// `conv_out`). Useful for legacy standalone encoder wrappers such as `VaeEncoder`.
    pub fn from_encoder_var_builder(
        enc_vb: &VarBuilder<'_>,
        mut config: Kl2dConfig,
    ) -> Result<Self> {
        config.load_encoder = true;
        config.load_decoder = false;
        config.quant_conv = Kl2dOptionalLayer::Disabled;
        config.post_quant_conv = Kl2dOptionalLayer::Disabled;
        let force_f32 = matches!(config.compute_dtype, Kl2dComputeDtype::ForceF32);
        let target_dtype = if force_f32 {
            DType::F32
        } else {
            enc_vb.dtype()
        };
        let launch_bounded = config.op_launch_bound.is_some();
        let encoder = Self::load_encoder_at(enc_vb, &config, force_f32, launch_bounded)?;
        let stages = config
            .encoder_block_out_channels
            .as_ref()
            .map_or(config.block_out_channels.len(), Vec::len);
        let vae_scale = 1usize << stages.saturating_sub(1);
        let spatial_scale = if config.patchify_2x2 {
            vae_scale * PATCH_FACTOR
        } else {
            vae_scale
        };
        let full_res_channels = config
            .encoder_block_out_channels
            .as_ref()
            .and_then(|v| v.first().copied())
            .or_else(|| config.block_out_channels.first().copied())
            .unwrap_or(128);
        Ok(Self {
            config,
            encoder: Some(encoder),
            decoder: None,
            quant_conv: None,
            post_quant_conv: None,
            bn_mean: None,
            bn_std: None,
            dtype: target_dtype,
            device: enc_vb.device().clone(),
            spatial_scale,
            full_res_channels,
        })
    }

    /// Borrow config metadata.
    pub fn config(&self) -> &Kl2dConfig {
        &self.config
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn encoder(&self) -> Option<&Kl2dEncoder> {
        self.encoder.as_ref()
    }

    pub fn decoder(&self) -> Option<&Kl2dDecoder> {
        self.decoder.as_ref()
    }

    pub fn quant_conv(&self) -> Option<&Kl2dConv> {
        self.quant_conv.as_ref()
    }

    pub fn post_quant_conv(&self) -> Option<&Kl2dConv> {
        self.post_quant_conv.as_ref()
    }

    /// Loaded frozen tensors (shallow handles only).
    pub fn frozen_tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        if let Some(m) = &self.bn_mean {
            out.push(m.clone());
        }
        if let Some(s) = &self.bn_std {
            out.push(s.clone());
        }
        if let Some(pqc) = &self.post_quant_conv {
            push_conv_tensors(pqc, &mut out);
        }
        if let Some(dec) = &self.decoder {
            dec.tensors(&mut out);
        }
        if let Some(qc) = &self.quant_conv {
            push_conv_tensors(qc, &mut out);
        }
        if let Some(enc) = &self.encoder {
            enc.tensors(&mut out);
        }
        out
    }

    /// BatchNorm `(bn_std, bn_mean)` `[1, 4·E, 1, 1]` when `batch_norm_stats` is enabled.
    pub fn bn_stats(&self) -> Result<(&Tensor, &Tensor)> {
        let bn_std = self.bn_std.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: bn.running_var stats not loaded",
                self.config.variant_name
            ))
        })?;
        let bn_mean = self.bn_mean.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: bn.running_mean stats not loaded",
                self.config.variant_name
            ))
        })?;
        Ok((bn_std, bn_mean))
    }

    pub fn spatial_scale(&self) -> usize {
        self.spatial_scale
    }

    pub fn vae_spatial_scale(&self) -> usize {
        if self.config.patchify_2x2 {
            self.spatial_scale / PATCH_FACTOR
        } else {
            self.spatial_scale
        }
    }

    pub fn full_res_channels(&self) -> usize {
        self.full_res_channels
    }

    /// Packed latent channel count (`4·E` when `patchify_2x2`, else `latent_channels`).
    pub fn packed_latent_channels(&self) -> usize {
        if self.config.patchify_2x2 {
            self.config.latent_channels * PATCH_FACTOR * PATCH_FACTOR
        } else {
            self.config.latent_channels
        }
    }

    /// Equivalent `gen_core::tiling::VaeTiling` geometry descriptor for spatial tiling threshold
    /// checks.
    pub fn vae_tiling_geometry(&self) -> VaeTiling {
        VaeTiling {
            spatial_scale: self.vae_spatial_scale() as i32,
            temporal_scale: 1,
            causal_temporal: false,
            full_res_channels: self.full_res_channels as i32,
        }
    }

    /// Recover unpatchified `[B, E, 2h, 2w]` raw latent from BatchNorm-normalized packed `[B, 4E, h, w]`.
    pub fn raw_latent_from_packed_nchw(&self, packed: &Tensor) -> Result<Tensor> {
        let (bn_std, bn_mean) = self.bn_stats()?;
        let packed = packed.to_dtype(self.dtype)?.to_device(bn_mean.device())?;
        let denorm = bn_denormalize_nchw(&packed, bn_std, bn_mean)?;
        unpatchify_nchw_c_first(&denorm)
    }

    fn require_decoder(&self) -> Result<&Kl2dDecoder> {
        self.decoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: decoder weights not loaded",
                self.config.variant_name
            ))
        })
    }

    fn require_encoder(&self) -> Result<&Kl2dEncoder> {
        self.encoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "{}: encoder weights not loaded",
                self.config.variant_name
            ))
        })
    }

    fn prepare_unscaled_nchw(&self, z: &Tensor) -> Result<Tensor> {
        match &self.post_quant_conv {
            Some(pqc) => pqc.forward(z),
            None => Ok(z.clone()),
        }
    }

    /// Prepare normalized NCHW sampler latent into unscaled `decoder.conv_in` input.
    fn denormalize_to_decoder_input(&self, latents: &Tensor) -> Result<Tensor> {
        let prepared = if matches!(self.config.compute_dtype, Kl2dComputeDtype::ForceF32) {
            latents.to_dtype(DType::F32)?.to_device(&self.device)?
        } else if self.config.cast_input_to_weight_dtype && latents.dtype() != self.dtype {
            latents.to_dtype(self.dtype)?
        } else {
            latents.clone()
        };

        let raw = if self.config.patchify_2x2 {
            if self.config.batch_norm_stats {
                self.raw_latent_from_packed_nchw(&prepared)?
            } else {
                unpatchify_nchw_c_first(&prepared)?
            }
        } else if self.config.scaling_factor != 1.0 || self.config.shift_factor != 0.0 {
            let scaled = if self.config.scaling_factor != 1.0 {
                (prepared / self.config.scaling_factor)?
            } else {
                prepared
            };
            if self.config.shift_factor != 0.0 {
                (scaled + self.config.shift_factor)?
            } else {
                scaled
            }
        } else {
            prepared
        };
        self.prepare_unscaled_nchw(&raw)
    }

    /// Decode an already-unscaled, unpatchified `[B, C, h, w]` NCHW latent (applies `post_quant_conv`
    /// if configured). Matches `SdxlVaeDecoder::decode` bit-exactly (`vae_decoder_parity`).
    pub fn decode_unscaled_nchw(&self, latents: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let dec = self.require_decoder()?;
        let z = self.prepare_unscaled_nchw(latents)?;
        let out = dec.forward(&z, hooks)?;
        hooks.observe_component("vae_decoder", &out);
        Ok(out)
    }

    /// Bounded decode of an already-unscaled, unpatchified `[B, C, h, w]` NCHW latent using
    /// `GlobalGroupNorm` + halo `tiled_conv2d_3x3_nchw`.
    pub fn decode_unscaled_nchw_tiled(
        &self,
        latents: &Tensor,
        output_tile_edge: usize,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let dec = self.require_decoder()?;
        let z = self.prepare_unscaled_nchw(latents)?;
        let head = dec.head(&z, hooks)?;
        let out = dec.tail_tiled(&head, output_tile_edge.max(3), cancel)?;
        hooks.observe_component("vae_decoder", &out);
        Ok(out)
    }

    /// Decode normalized sampler latents `[B, C_or_4E, h, w]` (applies unscale/BN-denorm/unpatchify
    /// and `post_quant_conv` when configured).
    pub fn decode_nchw(&self, latents: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let dec = self.require_decoder()?;
        let z = self.denormalize_to_decoder_input(latents)?;
        let out = dec.forward(&z, hooks)?;
        hooks.observe_component("vae_decoder", &out);
        Ok(out)
    }

    /// Bounded R2 decode of normalized sampler latents `[B, C_or_4E, h, w]` inside the codec.
    pub fn decode_nchw_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let dec = self.require_decoder()?;
        let z = self.denormalize_to_decoder_input(latents)?;
        let (_, _, h, w) = z.dims4()?;
        let geom = self.vae_tiling_geometry();
        let needs = tiling.needs_tiling(geom, 1, h as i32, w as i32);
        if needs {
            let tile_px = tiling
                .spatial
                .as_ref()
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "{} tiled decode requires spatial tiling config",
                        self.config.variant_name
                    ))
                })?
                .tile_px
                .max(3) as usize;
            let head = dec.head(&z, hooks)?;
            let out = dec.tail_tiled(&head, tile_px, cancel)?;
            hooks.observe_component("vae_decoder", &out);
            return Ok(out);
        }
        let out = dec.forward(&z, hooks)?;
        hooks.observe_component("vae_decoder", &out);
        Ok(out)
    }

    /// Decode an already-unpatchified NCHW latent (`post_quant_conv -> decoder`, without BN stats
    /// or unpatchify) — used by custom-pack providers such as Ideogram `(ph, pw, c)`.
    pub fn decode_unpacked_nchw(&self, latent: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let latent = if matches!(self.config.compute_dtype, Kl2dComputeDtype::ForceF32) {
            latent.to_dtype(DType::F32)?.to_device(&self.device)?
        } else {
            latent.clone()
        };
        self.decode_unscaled_nchw(&latent, hooks)
    }

    /// Bounded R2 decode of an already-unpatchified NCHW latent (`GlobalGroupNorm` + halo conv tiling).
    pub fn decode_unpacked_nchw_tiled(
        &self,
        latent: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let latent = if matches!(self.config.compute_dtype, Kl2dComputeDtype::ForceF32) {
            latent.to_dtype(DType::F32)?.to_device(&self.device)?
        } else {
            latent.clone()
        };
        let (_, _, h, w) = latent.dims4()?;
        if tiling.needs_tiling(self.vae_tiling_geometry(), 1, h as i32, w as i32) {
            let tile_px = tiling
                .spatial
                .as_ref()
                .ok_or_else(|| Error::Msg("unpacked tiled decode requires spatial tiling".into()))?
                .tile_px
                .max(3) as usize;
            return self.decode_unscaled_nchw_tiled(&latent, tile_px, cancel, hooks);
        }
        self.decode_unscaled_nchw(&latent, hooks)
    }

    /// Encode NCHW image `[B, 3, H, W]` -> raw unnormalized diagonal Gaussian moments `[B, 2*E, h, w]`.
    pub fn encode_moments_nchw(&self, image: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let enc = self.require_encoder()?;
        let image = if matches!(self.config.compute_dtype, Kl2dComputeDtype::ForceF32) {
            image.to_dtype(DType::F32)?.to_device(&self.device)?
        } else {
            image.clone()
        };
        let h = enc.forward(&image, hooks)?;
        let moments = match &self.quant_conv {
            Some(qc) => qc.forward(&h)?,
            None => h,
        };
        hooks.observe_component("vae_encoder", &moments);
        Ok(moments)
    }

    /// Bounded encode NCHW image `[B, 3, H, W]` -> raw moments `[B, 2*E, h, w]`.
    pub fn encode_moments_nchw_tiled(
        &self,
        image: &Tensor,
        tile_px: usize,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let enc = self.require_encoder()?;
        let image = if matches!(self.config.compute_dtype, Kl2dComputeDtype::ForceF32) {
            image.to_dtype(DType::F32)?.to_device(&self.device)?
        } else {
            image.clone()
        };
        let h = enc.forward_tiled(&image, tile_px, cancel, hooks)?;
        let moments = match &self.quant_conv {
            Some(qc) => qc.forward(&h)?,
            None => h,
        };
        hooks.observe_component("vae_encoder", &moments);
        Ok(moments)
    }

    /// Encode NCHW image -> `(mean, clamped_logvar)` over the unpatchified latent (`logvar` clamped
    /// to `[-30, 20]`).
    pub fn encode_dist_unpacked_nchw(
        &self,
        image: &Tensor,
        hooks: &dyn Kl2dHooks,
    ) -> Result<(Tensor, Tensor)> {
        let moments = self.encode_moments_nchw(image, hooks)?;
        let c = self.config.latent_channels;
        let mean = moments.narrow(1, 0, c)?.contiguous()?;
        let logvar = moments.narrow(1, c, c)?.clamp(-30f32, 20f32)?;
        Ok((mean, logvar))
    }

    /// Encode NCHW image -> unpatchified posterior mean `[B, E, H/vae_scale, W/vae_scale]`.
    pub fn encode_mean_unpacked_nchw(
        &self,
        image: &Tensor,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        let moments = self.encode_moments_nchw(image, hooks)?;
        let c = self.config.latent_channels;
        Ok(moments.narrow(1, 0, c)?.contiguous()?)
    }

    /// Encode NCHW image `[B, 3, H, W]` -> deterministic normalized sampler latent.
    pub fn encode_mean_nchw(&self, image: &Tensor, hooks: &dyn Kl2dHooks) -> Result<Tensor> {
        let moments = self.encode_moments_nchw(image, hooks)?;
        self.normalize_encoded_mean(moments)
    }

    /// Bounded R2 encode NCHW image `[B, 3, H, W]` -> deterministic normalized sampler latent.
    pub fn encode_mean_nchw_tiled(
        &self,
        image: &Tensor,
        tile_px: usize,
        cancel: Option<&CancelFlag>,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        let moments = self.encode_moments_nchw_tiled(image, tile_px, cancel, hooks)?;
        self.normalize_encoded_mean(moments)
    }

    fn normalize_encoded_mean(&self, moments: Tensor) -> Result<Tensor> {
        let c = self.config.latent_channels;
        let mean = moments.narrow(1, 0, c)?;
        if self.config.patchify_2x2 {
            let packed = patchify_nchw_c_first(&mean)?;
            if self.config.batch_norm_stats {
                let (bn_std, bn_mean) = self.bn_stats()?;
                return bn_normalize_nchw(&packed, bn_mean, bn_std);
            }
            return Ok(packed);
        }
        let shifted = if self.config.shift_factor != 0.0 {
            (mean - self.config.shift_factor)?
        } else {
            mean
        };
        if self.config.scaling_factor != 1.0 {
            Ok((shifted * self.config.scaling_factor)?)
        } else {
            Ok(shifted)
        }
    }

    /// FLUX.3 row-major token encode: `[1, 3, H, W]` -> `(tokens [h*w, 4*E] f32, (h, w))`.
    pub fn encode_tokens_f32(
        &self,
        image: &Tensor,
        hooks: &dyn Kl2dHooks,
    ) -> Result<(Tensor, (usize, usize))> {
        let dims = image.dims().to_vec();
        if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 {
            return Err(Error::Msg(format!(
                "{}: encode expects an image [1, 3, H, W], got {dims:?}",
                self.config.variant_name
            )));
        }
        let ratio = self.spatial_scale;
        let (height, width) = (dims[2], dims[3]);
        if height == 0
            || width == 0
            || !height.is_multiple_of(ratio)
            || !width.is_multiple_of(ratio)
        {
            return Err(Error::Msg(format!(
                "{}: width and height must be multiples of {ratio}, got {width}x{height}",
                self.config.variant_name
            )));
        }
        let (h, w) = (height / ratio, width / ratio);
        let c = self.packed_latent_channels();
        let normalized = self.encode_mean_nchw(image, hooks)?;
        let tokens = normalized
            .squeeze(0)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((h * w, c))?;
        Ok((tokens, (h, w)))
    }

    /// FLUX.3 row-major token decode: `tokens [h*w, 4*E]` -> `[1, 3, H, W]`.
    pub fn decode_tokens_f32(
        &self,
        tokens: &Tensor,
        h: usize,
        w: usize,
        hooks: &dyn Kl2dHooks,
    ) -> Result<Tensor> {
        let c = self.packed_latent_channels();
        let dims = tokens.dims().to_vec();
        if h == 0 || w == 0 || dims != [h * w, c] {
            return Err(Error::Msg(format!(
                "{}: decode expects tokens [{}, {c}] for a {h}x{w} grid, got {dims:?}",
                self.config.variant_name,
                h * w
            )));
        }
        let grid = tokens
            .to_dtype(DType::F32)?
            .to_device(&self.device)?
            .reshape((h, w, c))?
            .permute((2, 0, 1))?
            .contiguous()?
            .unsqueeze(0)?;
        let image = self.decode_nchw(&grid, hooks)?;
        let expected_h = h * self.spatial_scale;
        let expected_w = w * self.spatial_scale;
        if image.dims() != [1, 3, expected_h, expected_w] {
            return Err(Error::Msg(format!(
                "{}: decoder produced {:?}, expected [1, 3, {expected_h}, {expected_w}]",
                self.config.variant_name,
                image.dims()
            )));
        }
        Ok(image)
    }

    /// Pure metadata snapshot summary matching MLX [`AutoencoderKl2d::metadata_summary`].
    pub fn metadata_summary(&self) -> BTreeMap<&'static str, usize> {
        let mut out = BTreeMap::new();
        out.insert("latent_channels", self.config.latent_channels);
        out.insert("spatial_scale", self.spatial_scale);
        out.insert("has_encoder", usize::from(self.encoder.is_some()));
        out.insert("has_decoder", usize::from(self.decoder.is_some()));
        out.insert("patchify_2x2", usize::from(self.config.patchify_2x2));
        out
    }

    // ---- Loaders -----------------------------------------------------------------------------

    fn infer_bfl_topology(vb: &VarBuilder<'_>, cfg: &mut Kl2dConfig) -> Result<()> {
        let levels = count_levels(vb, "encoder.down")?;
        let num_res_blocks = count_blocks(vb, "encoder.down.0.block")?;
        let mut channels = Vec::with_capacity(levels);
        for level in 0..levels {
            let key = format!("encoder.down.{level}.block.0.conv1.weight");
            if !vb.contains_tensor(&key) {
                return Err(Error::Msg(format!("missing tensor: {key}")));
            }
            let w = vb.get_unchecked(&key)?;
            if w.rank() != 4 {
                return Err(Error::Msg(format!(
                    "{key}: expected rank-4 conv weight, got {:?}",
                    w.dims()
                )));
            }
            channels.push(w.dim(0)?);
            let n = count_blocks(vb, &format!("encoder.down.{level}.block"))?;
            if n != num_res_blocks {
                return Err(Error::Msg(format!(
                    "encoder.down.{level}.block has {n} resnets, level 0 has {num_res_blocks}"
                )));
            }
            if level != levels - 1 {
                let ds = format!("encoder.down.{level}.downsample.conv.weight");
                if !vb.contains_tensor(&ds) {
                    return Err(Error::Msg(format!("missing tensor: {ds}")));
                }
            } else if vb.contains_tensor(&format!("encoder.down.{level}.downsample.conv.weight")) {
                return Err(Error::Msg(format!(
                    "encoder.down.{level}.downsample present on the last level"
                )));
            }
        }
        let conv_in_w = require_unchecked(vb, "encoder.conv_in.weight")?;
        if conv_in_w.rank() != 4 {
            return Err(Error::Msg(format!(
                "encoder.conv_in.weight: expected a rank-4 conv weight, got shape {:?}",
                conv_in_w.dims()
            )));
        }
        let conv_in_ch = conv_in_w.dim(0)?;
        if !conv_in_ch.is_multiple_of(cfg.norm_groups) {
            return Err(Error::Msg(format!(
                "encoder.conv_in has {conv_in_ch} out channels, not a multiple of GroupNorm({})",
                cfg.norm_groups
            )));
        }
        let quant_w = require_unchecked(vb, "encoder.quant_conv.weight")?;
        let (two_e, qin, _, _) = quant_w.dims4()?;
        if !two_e.is_multiple_of(2) || qin != two_e {
            return Err(Error::Msg(format!(
                "encoder.quant_conv.weight must be [2E, 2E, 1, 1], got [{two_e}, {qin}, 1, 1]"
            )));
        }
        let conv_out_w = require_unchecked(vb, "encoder.conv_out.weight")?;
        let conv_out_ch = conv_out_w.dim(0)?;
        if conv_out_ch != two_e {
            return Err(Error::Msg(format!(
                "encoder.conv_out has {conv_out_ch} out channels, quant_conv expects {two_e}"
            )));
        }
        let embed_dim = two_e / 2;
        let pqc_w = require_unchecked(vb, "decoder.post_quant_conv.weight")?;
        let (dec_out, dec_in, _, _) = pqc_w.dims4()?;
        if dec_out != embed_dim || dec_in != embed_dim {
            return Err(Error::Msg(format!(
                "decoder.post_quant_conv.weight must be [E, E, 1, 1] with E = {embed_dim}, got [{dec_out}, {dec_in}, 1, 1]"
            )));
        }
        for level in 0..levels {
            let n = count_blocks(vb, &format!("decoder.up.{level}.block"))?;
            if n != num_res_blocks + 1 {
                return Err(Error::Msg(format!(
                    "decoder.up.{level}.block has {n} resnets, expected {}",
                    num_res_blocks + 1
                )));
            }
            if level == 0 && vb.contains_tensor("decoder.up.0.upsample.conv.weight") {
                return Err(Error::Msg(
                    "decoder.up.0.upsample present on level 0".into(),
                ));
            }
        }
        if vb.contains_tensor(&format!("decoder.up.{levels}.block.0.conv1.weight")) {
            return Err(Error::Msg(format!(
                "decoder has more than the encoder's {levels} levels"
            )));
        }

        cfg.latent_channels = embed_dim;
        cfg.layers_per_block = num_res_blocks;
        cfg.block_out_channels = channels;
        Ok(())
    }

    fn load_encoder(
        vb: &VarBuilder<'_>,
        cfg: &Kl2dConfig,
        force_f32: bool,
        launch_bounded: bool,
    ) -> Result<Kl2dEncoder> {
        Self::load_encoder_at(&vb.pp("encoder"), cfg, force_f32, launch_bounded)
    }

    fn load_encoder_at(
        enc_vb: &VarBuilder<'_>,
        cfg: &Kl2dConfig,
        force_f32: bool,
        launch_bounded: bool,
    ) -> Result<Kl2dEncoder> {
        let channels = cfg
            .encoder_block_out_channels
            .as_ref()
            .unwrap_or(&cfg.block_out_channels);
        let first_ch = *channels
            .first()
            .ok_or_else(|| Error::Msg(format!("{}: empty encoder channels", cfg.variant_name)))?;
        let last_ch = *channels
            .last()
            .ok_or_else(|| Error::Msg(format!("{}: empty encoder channels", cfg.variant_name)))?;
        let down_specs = cfg.effective_down_blocks();

        match cfg.key_dialect {
            Kl2dKeyDialect::BflNative => {
                let conv_in = load_conv(
                    &enc_vb.pp("conv_in"),
                    cfg.in_channels,
                    first_ch,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let mut down_blocks = Vec::with_capacity(channels.len());
                let mut prev = first_ch;
                for (level, (&out_ch, &(num_res, has_down))) in
                    channels.iter().zip(&down_specs).enumerate()
                {
                    let lvl_vb = enc_vb.pp("down").pp(level);
                    let blk_vb = lvl_vb.pp("block");
                    let mut resnets = Vec::with_capacity(num_res);
                    for j in 0..num_res {
                        let in_ch = if j == 0 { prev } else { out_ch };
                        resnets.push(load_resnet(
                            &blk_vb.pp(j),
                            in_ch,
                            out_ch,
                            cfg,
                            force_f32,
                            launch_bounded,
                            true,
                        )?);
                    }
                    let downsample = if has_down {
                        Some(load_conv(
                            &lvl_vb.pp("downsample").pp("conv"),
                            out_ch,
                            out_ch,
                            3,
                            Conv2dConfig {
                                padding: 0,
                                stride: 2,
                                ..Default::default()
                            },
                            force_f32,
                            launch_bounded,
                            cfg.dynamic_topology,
                        )?)
                    } else {
                        None
                    };
                    down_blocks.push(Kl2dStage {
                        resnets,
                        downsample,
                        upsample: None,
                        launch_bounded,
                    });
                    prev = out_ch;
                }
                let mid = load_mid(
                    &enc_vb.pp("mid"),
                    last_ch,
                    cfg,
                    force_f32,
                    launch_bounded,
                    true,
                )?;
                let norm_out = load_norm(
                    &enc_vb.pp("norm_out"),
                    last_ch,
                    cfg.norm_groups,
                    cfg.norm_eps,
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let conv_out = load_conv(
                    &enc_vb.pp("conv_out"),
                    last_ch,
                    2 * cfg.latent_channels,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                Ok(Kl2dEncoder {
                    conv_in,
                    down_blocks,
                    mid,
                    norm_out,
                    conv_out,
                    launch_bounded,
                })
            }
            Kl2dKeyDialect::Diffusers => {
                let conv_in = load_conv(
                    &enc_vb.pp("conv_in"),
                    cfg.in_channels,
                    first_ch,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let mut down_blocks = Vec::with_capacity(channels.len());
                let mut prev = first_ch;
                let db_vb = enc_vb.pp("down_blocks");
                for (i, (&out_ch, &(num_res, has_down))) in
                    channels.iter().zip(&down_specs).enumerate()
                {
                    let lvl_vb = db_vb.pp(i);
                    let res_vb = lvl_vb.pp("resnets");
                    let mut resnets = Vec::with_capacity(num_res);
                    for j in 0..num_res {
                        let in_ch = if j == 0 { prev } else { out_ch };
                        resnets.push(load_resnet(
                            &res_vb.pp(j),
                            in_ch,
                            out_ch,
                            cfg,
                            force_f32,
                            launch_bounded,
                            false,
                        )?);
                    }
                    let downsample = if has_down {
                        Some(load_conv(
                            &lvl_vb.pp("downsamplers").pp("0").pp("conv"),
                            out_ch,
                            out_ch,
                            3,
                            Conv2dConfig {
                                padding: 0,
                                stride: 2,
                                ..Default::default()
                            },
                            force_f32,
                            launch_bounded,
                            cfg.dynamic_topology,
                        )?)
                    } else {
                        None
                    };
                    down_blocks.push(Kl2dStage {
                        resnets,
                        downsample,
                        upsample: None,
                        launch_bounded,
                    });
                    prev = out_ch;
                }
                let mid = load_mid(
                    &enc_vb.pp("mid_block"),
                    last_ch,
                    cfg,
                    force_f32,
                    launch_bounded,
                    false,
                )?;
                let norm_out = load_norm(
                    &enc_vb.pp("conv_norm_out"),
                    last_ch,
                    cfg.norm_groups,
                    cfg.norm_eps,
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let conv_out = load_conv(
                    &enc_vb.pp("conv_out"),
                    last_ch,
                    2 * cfg.latent_channels,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                Ok(Kl2dEncoder {
                    conv_in,
                    down_blocks,
                    mid,
                    norm_out,
                    conv_out,
                    launch_bounded,
                })
            }
        }
    }

    fn load_decoder(
        vb: &VarBuilder<'_>,
        cfg: &Kl2dConfig,
        force_f32: bool,
        launch_bounded: bool,
    ) -> Result<Kl2dDecoder> {
        let channels = &cfg.block_out_channels;
        let first_ch = *channels
            .first()
            .ok_or_else(|| Error::Msg(format!("{}: empty decoder channels", cfg.variant_name)))?;
        let last_ch = *channels
            .last()
            .ok_or_else(|| Error::Msg(format!("{}: empty decoder channels", cfg.variant_name)))?;
        let dec_vb = vb.pp("decoder");

        match cfg.key_dialect {
            Kl2dKeyDialect::BflNative => {
                let conv_in = load_conv(
                    &dec_vb.pp("conv_in"),
                    cfg.latent_channels,
                    last_ch,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let mid = load_mid(
                    &dec_vb.pp("mid"),
                    last_ch,
                    cfg,
                    force_f32,
                    launch_bounded,
                    true,
                )?;
                let n = channels.len();
                // BFL decoder checkpoints index levels 0..n (0 = highest res, n-1 = lowest res).
                // Iterate channels from lowest res -> highest res to determine exact input channels.
                let mut up_blocks_rev = Vec::with_capacity(n);
                let mut prev = last_ch;
                for level in (0..n).rev() {
                    let out_ch = channels[level];
                    let lvl_vb = dec_vb.pp("up").pp(level);
                    let blk_vb = lvl_vb.pp("block");
                    let num_res = cfg.layers_per_block + 1;
                    let mut resnets = Vec::with_capacity(num_res);
                    for j in 0..num_res {
                        let in_ch = if j == 0 { prev } else { out_ch };
                        resnets.push(load_resnet(
                            &blk_vb.pp(j),
                            in_ch,
                            out_ch,
                            cfg,
                            force_f32,
                            launch_bounded,
                            true,
                        )?);
                    }
                    let upsample = if level != 0 {
                        Some(load_conv(
                            &lvl_vb.pp("upsample").pp("conv"),
                            out_ch,
                            out_ch,
                            3,
                            Conv2dConfig {
                                padding: 1,
                                ..Default::default()
                            },
                            force_f32,
                            launch_bounded,
                            cfg.dynamic_topology,
                        )?)
                    } else {
                        None
                    };
                    up_blocks_rev.push(Kl2dStage {
                        resnets,
                        downsample: None,
                        upsample,
                        launch_bounded,
                    });
                    prev = out_ch;
                }
                up_blocks_rev.reverse();
                let norm_out = load_norm(
                    &dec_vb.pp("norm_out"),
                    first_ch,
                    cfg.norm_groups,
                    cfg.norm_eps,
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let conv_out = load_conv(
                    &dec_vb.pp("conv_out"),
                    first_ch,
                    cfg.out_channels,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                Ok(Kl2dDecoder {
                    conv_in,
                    mid,
                    up_blocks: up_blocks_rev,
                    up_order_reversed: true,
                    norm_out,
                    conv_out,
                    launch_bounded,
                })
            }
            Kl2dKeyDialect::Diffusers => {
                let conv_in = load_conv(
                    &dec_vb.pp("conv_in"),
                    cfg.latent_channels,
                    last_ch,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let mid = load_mid(
                    &dec_vb.pp("mid_block"),
                    last_ch,
                    cfg,
                    force_f32,
                    launch_bounded,
                    false,
                )?;
                let reversed: Vec<usize> = channels.iter().copied().rev().collect();
                let up_specs = cfg.effective_up_blocks();
                let mut up_blocks = Vec::with_capacity(reversed.len());
                let up_vb = dec_vb.pp("up_blocks");
                let mut prev = last_ch;
                for (i, (&out_ch, &(num_res, has_up))) in reversed.iter().zip(&up_specs).enumerate()
                {
                    let lvl_vb = up_vb.pp(i);
                    let res_vb = lvl_vb.pp("resnets");
                    let mut resnets = Vec::with_capacity(num_res);
                    for j in 0..num_res {
                        let in_ch = if j == 0 { prev } else { out_ch };
                        resnets.push(load_resnet(
                            &res_vb.pp(j),
                            in_ch,
                            out_ch,
                            cfg,
                            force_f32,
                            launch_bounded,
                            false,
                        )?);
                    }
                    let upsample = if has_up {
                        Some(load_conv(
                            &lvl_vb.pp("upsamplers").pp("0").pp("conv"),
                            out_ch,
                            out_ch,
                            3,
                            Conv2dConfig {
                                padding: 1,
                                ..Default::default()
                            },
                            force_f32,
                            launch_bounded,
                            cfg.dynamic_topology,
                        )?)
                    } else {
                        None
                    };
                    up_blocks.push(Kl2dStage {
                        resnets,
                        downsample: None,
                        upsample,
                        launch_bounded,
                    });
                    prev = out_ch;
                }
                let norm_out = load_norm(
                    &dec_vb.pp("conv_norm_out"),
                    first_ch,
                    cfg.norm_groups,
                    cfg.norm_eps,
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                let conv_out = load_conv(
                    &dec_vb.pp("conv_out"),
                    first_ch,
                    cfg.out_channels,
                    3,
                    Conv2dConfig {
                        padding: 1,
                        ..Default::default()
                    },
                    force_f32,
                    launch_bounded,
                    cfg.dynamic_topology,
                )?;
                Ok(Kl2dDecoder {
                    conv_in,
                    mid,
                    up_blocks,
                    up_order_reversed: false,
                    norm_out,
                    conv_out,
                    launch_bounded,
                })
            }
        }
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

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        self.decode_nchw(latents, &NoopKl2dHooks)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.decode_nchw_tiled(latents, tiling, cancel, &NoopKl2dHooks)
    }

    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        self.encode_mean_nchw(image, &NoopKl2dHooks)
    }

    fn encode_tiled(
        &self,
        image: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        let tile_px = tiling
            .spatial
            .as_ref()
            .map_or(usize::MAX, |s| s.tile_px.max(1) as usize);
        self.encode_mean_nchw_tiled(image, tile_px, cancel, &NoopKl2dHooks)
    }
}

impl LatentDecoder for AutoencoderKl2d {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

// ---- Shared tensor / patchify / loader helpers ------------------------------------------------

/// BatchNorm denormalization (`packed * sqrt(var + eps) + mean`) for packed `[B, 4E, h, w]`.
pub fn bn_denormalize_nchw(packed: &Tensor, bn_std: &Tensor, bn_mean: &Tensor) -> Result<Tensor> {
    Ok(packed
        .to_dtype(bn_std.dtype())?
        .broadcast_mul(bn_std)?
        .broadcast_add(bn_mean)?)
}

/// BatchNorm normalization (`(packed - mean) / sqrt(var + eps)`) for packed `[B, 4E, h, w]`.
pub fn bn_normalize_nchw(packed: &Tensor, bn_mean: &Tensor, bn_std: &Tensor) -> Result<Tensor> {
    Ok(packed
        .to_dtype(bn_mean.dtype())?
        .broadcast_sub(bn_mean)?
        .broadcast_div(bn_std)?)
}

/// 2×2 unpatchify in NCHW (`c*4 + ph*2 + pw` order): `[B, 4*C, h, w]` -> `[B, C, 2h, 2w]`.
pub fn unpatchify_nchw_c_first(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if !c.is_multiple_of(4) {
        return Err(Error::Msg(format!(
            "unpatchify_nchw_c_first expects [B, 4*C, h, w], got [{b}, {c}, {h}, {w}]"
        )));
    }
    let c4 = c / 4;
    Ok(x.reshape((b, c4, PATCH_FACTOR, PATCH_FACTOR, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .contiguous()?
        .reshape((b, c4, h * PATCH_FACTOR, w * PATCH_FACTOR))?)
}

/// 2×2 patchify in NCHW (`c*4 + ph*2 + pw` order): `[B, C, 2h, 2w]` -> `[B, 4*C, h, w]`.
pub fn patchify_nchw_c_first(x: &Tensor) -> Result<Tensor> {
    let (b, c, h2, w2) = x.dims4()?;
    if !h2.is_multiple_of(2) || !w2.is_multiple_of(2) {
        return Err(Error::Msg(format!(
            "patchify_nchw_c_first expects even spatial dims [B, C, 2h, 2w], got [{b}, {c}, {h2}, {w2}]"
        )));
    }
    let (h, w) = (h2 / PATCH_FACTOR, w2 / PATCH_FACTOR);
    Ok(x.reshape((b, c, h, PATCH_FACTOR, w, PATCH_FACTOR))?
        .permute((0, 1, 3, 5, 2, 4))?
        .contiguous()?
        .reshape((b, c * PATCH_FACTOR * PATCH_FACTOR, h, w))?)
}

fn push_conv_tensors(conv: &Kl2dConv, out: &mut Vec<Tensor>) {
    out.push(conv.weight().clone());
    if let Some(bias) = conv.bias() {
        out.push(bias.clone());
    }
}

fn count_blocks(vb: &VarBuilder<'_>, prefix: &str) -> Result<usize> {
    let mut n = 0;
    while vb.contains_tensor(&format!("{prefix}.{n}.conv1.weight")) {
        n += 1;
    }
    if n == 0 {
        return Err(Error::Msg(format!(
            "missing tensor: {prefix}.0.conv1.weight"
        )));
    }
    Ok(n)
}

fn count_levels(vb: &VarBuilder<'_>, prefix: &str) -> Result<usize> {
    let mut n = 0;
    while vb.contains_tensor(&format!("{prefix}.{n}.block.0.conv1.weight")) {
        n += 1;
    }
    if n == 0 {
        return Err(Error::Msg(format!(
            "missing tensor: {prefix}.0.block.0.conv1.weight"
        )));
    }
    Ok(n)
}

fn full_vb_key(vb: &VarBuilder<'_>, leaf: &str) -> String {
    let prefix = vb.prefix();
    if prefix.is_empty() {
        leaf.to_string()
    } else {
        format!("{prefix}.{leaf}")
    }
}

fn require_unchecked(vb: &VarBuilder<'_>, leaf: &str) -> Result<Tensor> {
    if !vb.contains_tensor(leaf) {
        return Err(Error::Msg(format!(
            "missing tensor: {}",
            full_vb_key(vb, leaf)
        )));
    }
    Ok(vb.get_unchecked(leaf)?)
}

fn load_tensor(vb: &VarBuilder<'_>, key: &str, dim: usize, force_f32: bool) -> Result<Tensor> {
    let t = vb.get(dim, key)?;
    if force_f32 && t.dtype() != DType::F32 {
        Ok(t.to_dtype(DType::F32)?)
    } else {
        Ok(t)
    }
}

fn load_norm(
    vb: &VarBuilder<'_>,
    channels: usize,
    groups: usize,
    eps: f64,
    force_f32: bool,
    launch_bounded: bool,
    strict_unchecked: bool,
) -> Result<Kl2dNorm> {
    let (weight, bias) = if strict_unchecked {
        let w = require_unchecked(vb, "weight")?;
        let b = require_unchecked(vb, "bias")?;
        let actual_channels = w.dim(0)?;
        if !actual_channels.is_multiple_of(groups) {
            return Err(Error::Msg(format!(
                "{} normalizes {actual_channels} channels, not a multiple of GroupNorm({groups})",
                vb.prefix()
            )));
        }
        (w, b)
    } else {
        (
            vb.get_with_hints(channels, "weight", nn::Init::Const(1.))?,
            vb.get_with_hints(channels, "bias", nn::Init::Const(0.))?,
        )
    };
    let weight = if force_f32 && weight.dtype() != DType::F32 {
        weight.to_dtype(DType::F32)?
    } else {
        weight
    };
    let bias = if force_f32 && bias.dtype() != DType::F32 {
        bias.to_dtype(DType::F32)?
    } else {
        bias
    };
    if launch_bounded {
        Ok(Kl2dNorm {
            dense: None,
            bounded: Some(bounded::BoundedGroupNorm::new(
                weight.clone(),
                bias.clone(),
                channels,
                groups,
                eps,
            )?),
            weight,
            bias,
            groups,
            eps,
        })
    } else {
        let dense = nn::GroupNorm::new(weight.clone(), bias.clone(), channels, groups, eps)?;
        Ok(Kl2dNorm {
            dense: Some(dense),
            bounded: None,
            weight,
            bias,
            groups,
            eps,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn load_conv(
    vb: &VarBuilder<'_>,
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    force_f32: bool,
    launch_bounded: bool,
    strict_unchecked: bool,
) -> Result<Kl2dConv> {
    let (weight, bias) = if strict_unchecked {
        let w = require_unchecked(vb, "weight")?;
        let dims = w.dims().to_vec();
        if dims.len() != 4 || dims[2] != kernel_size || dims[3] != kernel_size {
            return Err(Error::Msg(format!(
                "{}.weight: expected {kernel_size}x{kernel_size} conv, got {dims:?}",
                vb.prefix()
            )));
        }
        let b = require_unchecked(vb, "bias")?;
        (w, Some(b))
    } else {
        let w = vb.get(
            (out_channels, in_channels, kernel_size, kernel_size),
            "weight",
        )?;
        let b = vb.get(out_channels, "bias")?;
        (w, Some(b))
    };

    let weight = if force_f32 && weight.dtype() != DType::F32 {
        weight.to_dtype(DType::F32)?
    } else {
        weight
    };
    let bias = match bias {
        Some(b) if force_f32 && b.dtype() != DType::F32 => Some(b.to_dtype(DType::F32)?),
        other => other,
    };

    if launch_bounded {
        Ok(Kl2dConv::Bounded(bounded::BoundedConv2d::new(
            weight, bias, cfg,
        )))
    } else {
        Ok(Kl2dConv::Budgeted(BudgetedConv2d::from_conv(
            nn::Conv2d::new(weight, bias, cfg),
        )))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_optional_conv1x1(
    vb: &VarBuilder<'_>,
    key: &str,
    in_channels: usize,
    out_channels: usize,
    mode: Kl2dOptionalLayer,
    force_f32: bool,
    launch_bounded: bool,
    strict_unchecked: bool,
) -> Result<Option<Kl2dConv>> {
    match mode {
        Kl2dOptionalLayer::Disabled => Ok(None),
        Kl2dOptionalLayer::Optional => {
            if !vb.contains_tensor(&format!("{key}.weight")) {
                return Ok(None);
            }
            Ok(Some(load_conv(
                &vb.pp(key),
                in_channels,
                out_channels,
                1,
                Conv2dConfig::default(),
                force_f32,
                launch_bounded,
                false,
            )?))
        }
        Kl2dOptionalLayer::Required => {
            let sub = vb.pp(key);
            if strict_unchecked {
                return Ok(Some(load_conv(
                    &sub,
                    in_channels,
                    out_channels,
                    1,
                    Conv2dConfig::default(),
                    force_f32,
                    launch_bounded,
                    true,
                )?));
            }
            if force_f32 && sub.dtype() != DType::F32 {
                let w = sub.get((out_channels, in_channels, 1, 1), "weight")?;
                let b = sub.get(out_channels, "bias")?;
                let w = w.to_dtype(DType::F32)?;
                let b = b.to_dtype(DType::F32)?;
                return Ok(Some(if launch_bounded {
                    Kl2dConv::Bounded(bounded::BoundedConv2d::new(
                        w,
                        Some(b),
                        Conv2dConfig::default(),
                    ))
                } else {
                    Kl2dConv::Budgeted(BudgetedConv2d::from_conv(nn::Conv2d::new(
                        w,
                        Some(b),
                        Conv2dConfig::default(),
                    )))
                }));
            }
            if launch_bounded {
                let w = sub.get((out_channels, in_channels, 1, 1), "weight")?;
                let b = sub.get(out_channels, "bias")?;
                Ok(Some(Kl2dConv::Bounded(bounded::BoundedConv2d::new(
                    w,
                    Some(b),
                    Conv2dConfig::default(),
                ))))
            } else {
                Ok(Some(Kl2dConv::Budgeted(budgeted_conv2d(
                    in_channels,
                    out_channels,
                    1,
                    Conv2dConfig::default(),
                    sub,
                )?)))
            }
        }
    }
}

fn load_resnet(
    vb: &VarBuilder<'_>,
    in_ch: usize,
    out_ch: usize,
    cfg: &Kl2dConfig,
    force_f32: bool,
    launch_bounded: bool,
    bfl_shortcut_name: bool,
) -> Result<Kl2dResnet> {
    let conv_cfg = Conv2dConfig {
        padding: 1,
        ..Default::default()
    };
    let shortcut_name = if bfl_shortcut_name {
        "nin_shortcut"
    } else {
        "conv_shortcut"
    };
    if cfg.dynamic_topology
        && in_ch == out_ch
        && vb.contains_tensor(&format!("{shortcut_name}.weight"))
    {
        return Err(Error::Msg(format!(
            "{}.{shortcut_name}: present although in == out == {in_ch}",
            vb.prefix()
        )));
    }
    let shortcut = if in_ch != out_ch {
        Some(load_conv(
            &vb.pp(shortcut_name),
            in_ch,
            out_ch,
            1,
            Conv2dConfig::default(),
            force_f32,
            launch_bounded,
            cfg.dynamic_topology,
        )?)
    } else {
        None
    };

    Ok(Kl2dResnet {
        norm1: load_norm(
            &vb.pp("norm1"),
            in_ch,
            cfg.norm_groups,
            cfg.norm_eps,
            force_f32,
            launch_bounded,
            cfg.dynamic_topology,
        )?,
        conv1: load_conv(
            &vb.pp("conv1"),
            in_ch,
            out_ch,
            3,
            conv_cfg,
            force_f32,
            launch_bounded,
            cfg.dynamic_topology,
        )?,
        norm2: load_norm(
            &vb.pp("norm2"),
            out_ch,
            cfg.norm_groups,
            cfg.norm_eps,
            force_f32,
            launch_bounded,
            cfg.dynamic_topology,
        )?,
        conv2: load_conv(
            &vb.pp("conv2"),
            out_ch,
            out_ch,
            3,
            conv_cfg,
            force_f32,
            launch_bounded,
            cfg.dynamic_topology,
        )?,
        shortcut,
        output_scale_factor: 1.0,
        launch_bounded,
    })
}

fn load_qkv_linear(vb: &VarBuilder<'_>, channels: usize, force_f32: bool) -> Result<nn::Linear> {
    let (weight, bias) = match vb.get((channels, channels), "weight") {
        Ok(w) => (w, vb.get(channels, "bias")?),
        Err(_) => (
            vb.get((channels, channels, 1, 1), "weight")?
                .reshape((channels, channels))?,
            vb.get(channels, "bias")?,
        ),
    };
    let weight = if force_f32 && weight.dtype() != DType::F32 {
        weight.to_dtype(DType::F32)?
    } else {
        weight
    };
    let bias = if force_f32 && bias.dtype() != DType::F32 {
        bias.to_dtype(DType::F32)?
    } else {
        bias
    };
    Ok(nn::Linear::new(weight, Some(bias)))
}

fn load_attention(
    vb: &VarBuilder<'_>,
    channels: usize,
    cfg: &Kl2dConfig,
    force_f32: bool,
    launch_bounded: bool,
) -> Result<Kl2dAttention> {
    let gn_name = match cfg.key_dialect {
        Kl2dKeyDialect::BflNative => "norm",
        Kl2dKeyDialect::Diffusers => "group_norm",
    };
    let (q_name, k_name, v_name, out_name) = match cfg.key_dialect {
        Kl2dKeyDialect::BflNative => ("q", "k", "v", "proj_out"),
        Kl2dKeyDialect::Diffusers => {
            if matches!(cfg.attention_variant, Kl2dAttentionVariant::DiffusersSdxl)
                && !vb.contains_tensor("to_q.weight")
                && vb.contains_tensor("query.weight")
            {
                ("query", "key", "value", "proj_attn")
            } else {
                ("to_q", "to_k", "to_v", "to_out.0")
            }
        }
    };
    let load_proj = |name: &str| -> Result<Kl2dAttnProj> {
        let sub = vb.pp(name);
        match cfg.attention_op {
            Kl2dAttentionOp::Linear => Ok(Kl2dAttnProj::Linear(load_qkv_linear(
                &sub, channels, force_f32,
            )?)),
            Kl2dAttentionOp::Conv1x1 => Ok(Kl2dAttnProj::Conv1x1(load_conv(
                &sub,
                channels,
                channels,
                1,
                Conv2dConfig::default(),
                force_f32,
                launch_bounded,
                cfg.dynamic_topology,
            )?)),
        }
    };

    Ok(Kl2dAttention {
        norm: load_norm(
            &vb.pp(gn_name),
            channels,
            cfg.norm_groups,
            cfg.norm_eps,
            force_f32,
            launch_bounded,
            cfg.dynamic_topology,
        )?,
        q: load_proj(q_name)?,
        k: load_proj(k_name)?,
        v: load_proj(v_name)?,
        out: load_proj(out_name)?,
        variant: cfg.attention_variant,
    })
}

fn load_mid(
    vb: &VarBuilder<'_>,
    channels: usize,
    cfg: &Kl2dConfig,
    force_f32: bool,
    launch_bounded: bool,
    bfl_names: bool,
) -> Result<Kl2dMid> {
    if bfl_names {
        Ok(Kl2dMid {
            resnet0: load_resnet(
                &vb.pp("block_1"),
                channels,
                channels,
                cfg,
                force_f32,
                launch_bounded,
                true,
            )?,
            attn: load_attention(&vb.pp("attn_1"), channels, cfg, force_f32, launch_bounded)?,
            resnet1: load_resnet(
                &vb.pp("block_2"),
                channels,
                channels,
                cfg,
                force_f32,
                launch_bounded,
                true,
            )?,
        })
    } else {
        Ok(Kl2dMid {
            resnet0: load_resnet(
                &vb.pp("resnets").pp("0"),
                channels,
                channels,
                cfg,
                force_f32,
                launch_bounded,
                false,
            )?,
            attn: load_attention(
                &vb.pp("attentions").pp("0"),
                channels,
                cfg,
                force_f32,
                launch_bounded,
            )?,
            resnet1: load_resnet(
                &vb.pp("resnets").pp("1"),
                channels,
                channels,
                cfg,
                force_f32,
                launch_bounded,
                false,
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use gen_core::latent_codec::TilingQualityClass;

    #[test]
    fn presets_expose_canonical_tiling_laws_and_normalization() {
        let sdxl = Kl2dConfig::sdxl(0.13025);
        assert_eq!(sdxl.tiling_law, &KL2D_SDXL_TILING_LAW);
        assert_eq!(sdxl.latent_space, Some(&SDXL_LATENT_SPACE));
        assert_eq!(sdxl.normalization, Some(SDXL_LATENT_SPACE.normalization));
        assert_eq!(sdxl.norm_eps, 1e-6);

        let flux1 = Kl2dConfig::flux1();
        assert_eq!(flux1.tiling_law, &KL2D_16CH_TILING_LAW);
        assert_eq!(flux1.latent_space, Some(&FLUX1_LATENT_SPACE));
        assert_eq!(flux1.normalization, Some(FLUX1_LATENT_SPACE.normalization));
        assert_eq!(flux1.key_dialect, Kl2dKeyDialect::BflNative);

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
            TilingQualityClass::ExactGlobalNormHalo
        );
    }

    #[test]
    fn nchw_patchify_unpatchify_and_bn_round_trip_bit_exactly() {
        let n = 2 * 4 * 4;
        let data: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 1.5).collect();
        let raw = Tensor::from_vec(data.clone(), (1, 2, 4, 4), &Device::Cpu).unwrap();
        let packed = patchify_nchw_c_first(&raw).unwrap();
        assert_eq!(packed.dims(), &[1, 8, 2, 2]);
        let unpatched = unpatchify_nchw_c_first(&packed).unwrap();
        assert_eq!(unpatched.dims(), &[1, 2, 4, 4]);
        assert_eq!(
            unpatched.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            data
        );

        let mean = Tensor::from_vec(vec![0.5f32; 8], (1, 8, 1, 1), &Device::Cpu).unwrap();
        let std = Tensor::from_vec(vec![2.0f32; 8], (1, 8, 1, 1), &Device::Cpu).unwrap();
        let norm = bn_normalize_nchw(&packed, &mean, &std).unwrap();
        let back = bn_denormalize_nchw(&norm, &std, &mean).unwrap();
        assert_eq!(
            back.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            packed.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    #[test]
    fn spatial_scale_and_vae_tiling_geometry_match_mlx_back4_contract() {
        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);

        let mut packed_cfg = Kl2dConfig::flux2(false, [32, 32, 32, 32]);
        packed_cfg.up_blocks = Some(vec![(0, true), (0, true), (0, true), (0, false)]);
        packed_cfg.post_quant_conv = Kl2dOptionalLayer::Disabled;
        packed_cfg.batch_norm_stats = false;
        let packed = AutoencoderKl2d::from_var_builder(&vb, packed_cfg).unwrap();
        assert_eq!(packed.spatial_scale(), 16);
        assert_eq!(packed.vae_spatial_scale(), 8);
        assert_eq!(packed.vae_tiling_geometry().spatial_scale, 8);
        assert_eq!(packed.metadata_summary()["spatial_scale"], 16);
        assert_eq!(packed.tiling_law().spatial.spatial_scale, 16);

        let mut plain_cfg = Kl2dConfig::sdxl(0.13025);
        plain_cfg.block_out_channels = vec![32, 32, 32, 32];
        plain_cfg.up_blocks = Some(vec![(0, true), (0, true), (0, true), (0, false)]);
        plain_cfg.post_quant_conv = Kl2dOptionalLayer::Disabled;
        let plain = AutoencoderKl2d::from_var_builder(&vb, plain_cfg).unwrap();
        assert_eq!(plain.spatial_scale(), 8);
        assert_eq!(plain.vae_spatial_scale(), 8);
        assert_eq!(plain.vae_tiling_geometry().spatial_scale, 8);
        assert_eq!(plain.metadata_summary()["spatial_scale"], 8);
        assert_eq!(plain.tiling_law().spatial.spatial_scale, 8);
    }
}
