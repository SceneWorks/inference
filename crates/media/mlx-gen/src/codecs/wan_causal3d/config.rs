//! Declarative configuration, key dialects, and weight-topology schemas for [`super::WanCausal3d`].

use crate::{Error, Result};
use gen_core::latent::{
    QWEN_IMAGE_2_1_Z64_MEAN, QWEN_IMAGE_2_1_Z64_STD, QWEN_WAN_Z16_MEAN, QWEN_WAN_Z16_STD,
    WAN_Z48_MEAN, WAN_Z48_STD,
};
use gen_core::latent_codec::{
    TilingLaw, QWEN_IMAGE_2_1_TILING_LAW, QWEN_IMAGE_TILING_LAW, SCAIL2_TILING_LAW,
    WAN_VAE16_TILING_LAW, WAN_VAE22_TILING_LAW,
};
use gen_core::tiling::VaeTiling;

use crate::weights::Weights;

/// Architectural variant covered by [`super::WanCausal3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WanCausal3dVariant {
    /// Wan 2.1 z16 causal-3D video VAE (spatial 8x, non-causal 4x temporal decode on MLX).
    Wan21,
    /// Wan 2.2 z48 causal-3D residual video VAE (spatial 16x with 2x2 patchify, causal 4x temporal).
    Wan22,
    /// Qwen-Image causal-3D still-image VAE (spatial 8x, singleton temporal axis, iOS quanta).
    QwenImage,
    /// Qwen-Image 2.1 RGBA still-image VAE (spatial 16x, z64, 4-channel RGBA output).
    QwenImage21,
}

/// Internal activation layout used by a [`WanCausal3dVariant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WanTensorLayout {
    /// Channels-first 5-D `[B, C, T, H, W]` (`Wan21`, `QwenImage`).
    Ncthw,
    /// Frame-major channels-last 5-D `[B, T, H, W, C]` (`Wan22`).
    Nthwc,
    /// Spatial channels-last 4-D `[B, H, W, C]` (`QwenImage21`).
    Nhwc2d,
}

impl WanTensorLayout {
    /// Temporal axis index (`2` for NCTHW, `1` for NTHWC), or `None` for 2-D `Nhwc2d`.
    pub const fn temporal_axis(self) -> Option<i32> {
        match self {
            Self::Ncthw => Some(2),
            Self::Nthwc => Some(1),
            Self::Nhwc2d => None,
        }
    }

    /// Temporal axis index for 3-D cached streaming, rejecting 2-D `Nhwc2d`.
    pub(crate) fn cached_temporal_axis(self) -> Result<i32> {
        self.temporal_axis()
            .ok_or_else(|| Error::Msg("wan_causal3d: Nhwc2d cannot be cached".into()))
    }
}

/// Checkpoint key naming convention and conv layout for [`super::WanCausal3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WanCausal3dKeyDialect {
    /// Flat MLX Wan 2.1 (`conv2`/`conv1`, `decoder.upsamples.*`, `encoder.downsamples.*`,
    /// `.residual.{0,2,3,6}`, `.shortcut`, `.resample.1`).
    WanMlxFlat,
    /// Sanitized MLX Wan 2.2 (`conv2`/`conv1`, grouped `.upsamples.{stage}.upsamples.{i}`,
    /// `.residual.layer_{0,2,3,6}`, `.head.layer_{0,2}`, `_weight`/`_bias`).
    Wan22MlxSanitized,
    /// Qwen-Image internal remapped tree (`quant_conv`/`post_quant_conv`, `decoder.up_block{0..3}`,
    /// `encoder.down_blocks.{0..10}`, `.conv3d.weight`/`.conv3d.bias`, `.norm1.weight`, `.skip_conv`).
    QwenImageInternal,
    /// Qwen-Image 2.1 diffusers NCHW 2-D keys (`quant_conv`/`post_quant_conv`,
    /// `decoder.up_blocks.{0..4}`, `encoder.down_blocks.{0..4}`, `.conv1`/`.conv2`/`.conv_shortcut`,
    /// `.gamma`, `.upsampler.resample.1`).
    QwenImage21Diffusers,
}

/// Exact channel-L2 normalization arithmetic parameters preserving `DEC-7` Class `(a)` parity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WanChannelNormSpec {
    /// Minimum norm/sum-of-squares floor.
    pub eps: f32,
    /// When true, clamp `sum(x^2)` before taking `sqrt()` (`Wan21`, `Wan22`).
    /// When false, take `sqrt(sum(x^2))` and clamp afterward (`QwenImage`, `QwenImage21`).
    pub clamp_before_sqrt: bool,
    /// Force `Float32` reduction and cast back (`Wan22`, `QwenImage21`).
    pub force_f32_reduction: bool,
    /// Cast normalized tensor back to input dtype before `gamma * sqrt(C)` (`QwenImage21`).
    pub cast_normalized_before_gamma: bool,
    /// Route through `ChannelNorm::ChannelL2` + `vae_norm_silu_pad::try_fused` (`Wan21`).
    pub use_fused_norm_silu_pad: bool,
}

/// Parametric configuration selecting one of the Wan causal 3-D VAE variants.
#[derive(Clone, Debug)]
pub struct WanCausal3dConfig {
    pub variant: WanCausal3dVariant,
    pub variant_name: &'static str,
    pub layout: WanTensorLayout,
    pub key_dialect: WanCausal3dKeyDialect,
    pub norm: WanChannelNormSpec,
    pub z_dim: usize,
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub enc_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temporal_downsample: Vec<bool>,
    pub spatial_patch_size: usize,
    pub out_channels: usize,
    pub temporal_causal_decode: bool,
    pub has_quant_convs: bool,
    pub clamp_output: bool,
    pub materialize_weights_on_load: bool,
    pub invert_std_normalization: bool,
    pub enable_ios_quanta: bool,
    pub spatial_scale: usize,
    pub latent_mean: Vec<f32>,
    pub latent_std: Vec<f32>,
    pub tiling_law: &'static TilingLaw,
    pub vae_tiling: VaeTiling,
}

impl WanCausal3dConfig {
    /// Production Wan 2.1 z16 configuration (`vae16`).
    pub fn wan21() -> Self {
        Self {
            variant: WanCausal3dVariant::Wan21,
            variant_name: "wan2_1_z16",
            layout: WanTensorLayout::Ncthw,
            key_dialect: WanCausal3dKeyDialect::WanMlxFlat,
            norm: WanChannelNormSpec {
                eps: 1e-12,
                clamp_before_sqrt: true,
                force_f32_reduction: false,
                cast_normalized_before_gamma: false,
                use_fused_norm_silu_pad: true,
            },
            z_dim: 16,
            base_dim: 96,
            decoder_base_dim: 96,
            enc_dim: 96,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true],
            spatial_patch_size: 1,
            out_channels: 3,
            temporal_causal_decode: false,
            has_quant_convs: false,
            clamp_output: true,
            materialize_weights_on_load: true,
            invert_std_normalization: true,
            enable_ios_quanta: false,
            spatial_scale: 8,
            latent_mean: QWEN_WAN_Z16_MEAN.to_vec(),
            latent_std: QWEN_WAN_Z16_STD.to_vec(),
            tiling_law: &WAN_VAE16_TILING_LAW,
            vae_tiling: VaeTiling::WAN,
        }
    }

    /// SCAIL-2 z16 configuration (4-latent-frame overlap law over the Wan 2.1 z16 architecture).
    pub fn wan21_scail2() -> Self {
        let mut cfg = Self::wan21();
        cfg.variant_name = "scail2_z16";
        cfg.tiling_law = &SCAIL2_TILING_LAW;
        cfg
    }

    /// Production Wan 2.2 TI2V-5B z48 configuration (`vae22`).
    pub fn wan22() -> Self {
        Self::wan22_with_dims(256, 160, 48, WAN_Z48_MEAN.to_vec(), WAN_Z48_STD.to_vec())
    }

    /// Wan 2.2 configuration with explicit base channel widths (e.g. narrow parity fixtures).
    pub fn wan22_with_dims(
        dec_dim: usize,
        enc_dim: usize,
        z_dim: usize,
        latent_mean: Vec<f32>,
        latent_std: Vec<f32>,
    ) -> Self {
        Self {
            variant: WanCausal3dVariant::Wan22,
            variant_name: "wan2_2_z48",
            layout: WanTensorLayout::Nthwc,
            key_dialect: WanCausal3dKeyDialect::Wan22MlxSanitized,
            norm: WanChannelNormSpec {
                eps: 1e-24,
                clamp_before_sqrt: true,
                force_f32_reduction: true,
                cast_normalized_before_gamma: false,
                use_fused_norm_silu_pad: false,
            },
            z_dim,
            base_dim: dec_dim,
            decoder_base_dim: dec_dim,
            enc_dim,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true],
            spatial_patch_size: 2,
            out_channels: 3,
            temporal_causal_decode: true,
            has_quant_convs: false,
            clamp_output: true,
            materialize_weights_on_load: true,
            invert_std_normalization: false,
            enable_ios_quanta: false,
            spatial_scale: 16,
            latent_mean,
            latent_std,
            tiling_law: &WAN_VAE22_TILING_LAW,
            vae_tiling: VaeTiling::WAN22,
        }
    }

    /// Qwen-Image / Krea / Anima z16 causal-3D still-image VAE configuration.
    pub fn qwen_image() -> Self {
        Self {
            variant: WanCausal3dVariant::QwenImage,
            variant_name: "qwen_image_z16",
            layout: WanTensorLayout::Ncthw,
            key_dialect: WanCausal3dKeyDialect::QwenImageInternal,
            norm: WanChannelNormSpec {
                eps: 1e-12,
                clamp_before_sqrt: false,
                force_f32_reduction: false,
                cast_normalized_before_gamma: false,
                use_fused_norm_silu_pad: false,
            },
            z_dim: 16,
            base_dim: 96,
            decoder_base_dim: 96,
            enc_dim: 96,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true],
            spatial_patch_size: 1,
            out_channels: 3,
            temporal_causal_decode: false,
            has_quant_convs: true,
            clamp_output: false,
            materialize_weights_on_load: false,
            invert_std_normalization: false,
            enable_ios_quanta: true,
            spatial_scale: 8,
            latent_mean: QWEN_WAN_Z16_MEAN.to_vec(),
            latent_std: QWEN_WAN_Z16_STD.to_vec(),
            tiling_law: &QWEN_IMAGE_TILING_LAW,
            vae_tiling: VaeTiling::QWEN_IMAGE,
        }
    }

    /// Qwen-Image 2.1 RGBA still-image configuration parameterized from primitive config values.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen_image_2_1(
        base_dim: usize,
        decoder_base_dim: usize,
        dim_mult: Vec<usize>,
        num_res_blocks: usize,
        temporal_downsample: Vec<bool>,
        z_dim: usize,
        scale_factor_spatial: usize,
        latent_mean: Vec<f32>,
        latent_std: Vec<f32>,
    ) -> Self {
        Self {
            variant: WanCausal3dVariant::QwenImage21,
            variant_name: "qwen_image_2_1_z64",
            layout: WanTensorLayout::Nhwc2d,
            key_dialect: WanCausal3dKeyDialect::QwenImage21Diffusers,
            norm: WanChannelNormSpec {
                eps: 1e-12,
                clamp_before_sqrt: false,
                force_f32_reduction: true,
                cast_normalized_before_gamma: true,
                use_fused_norm_silu_pad: false,
            },
            z_dim,
            base_dim,
            decoder_base_dim,
            enc_dim: base_dim,
            dim_mult,
            num_res_blocks,
            temporal_downsample,
            spatial_patch_size: 1,
            out_channels: 4,
            temporal_causal_decode: true,
            has_quant_convs: true,
            clamp_output: true,
            materialize_weights_on_load: false,
            invert_std_normalization: false,
            enable_ios_quanta: false,
            spatial_scale: scale_factor_spatial,
            latent_mean,
            latent_std,
            tiling_law: &QWEN_IMAGE_2_1_TILING_LAW,
            vae_tiling: VaeTiling::QWEN_IMAGE_2_1,
        }
    }

    /// Production Qwen-Image 2.1 z64 RGBA configuration.
    pub fn qwen_image_2_1_production() -> Self {
        Self::qwen_image_2_1(
            96,
            144,
            vec![1, 2, 4, 8, 8],
            2,
            vec![false, true, true, true],
            64,
            16,
            QWEN_IMAGE_2_1_Z64_MEAN.to_vec(),
            QWEN_IMAGE_2_1_Z64_STD.to_vec(),
        )
    }

    pub fn spatial_scale(&self) -> usize {
        self.spatial_scale
    }
}

/// One tensor consumed by the fixed Wan 2.2 z48 VAE loader topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wan22TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

/// The loader-owned decoder/encoder tensor topology for one Wan 2.2 VAE width configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wan22WeightSchema {
    pub decoder: Vec<Wan22TensorSpec>,
    pub encoder: Vec<Wan22TensorSpec>,
}

impl Wan22WeightSchema {
    pub fn tensors(&self) -> impl Iterator<Item = &Wan22TensorSpec> {
        self.decoder.iter().chain(self.encoder.iter())
    }
}

const WAN22_DIM_MULT: [usize; 4] = [1, 2, 4, 4];
const WAN22_NUM_RES_BLOCKS: usize = 2;
const WAN22_TEMPORAL_UPSAMPLE: [bool; 3] = [true, true, false];
const WAN22_TEMPORAL_DOWNSAMPLE: [bool; 3] = [false, true, true];

/// Fixed width parameters of one Wan 2.2 z48 VAE topology.
#[derive(Clone, Copy, Debug)]
pub struct Wan22Topology {
    pub dec_dim: usize,
    pub enc_dim: usize,
    pub z_dim: usize,
}

impl Wan22Topology {
    pub fn from_i32(dec_dim: i32, enc_dim: i32, z_dim: i32) -> Result<Self> {
        let positive = |label: &str, value: i32| {
            usize::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::Msg(format!("vae22: {label} must be positive, got {value}")))
        };
        Ok(Self {
            dec_dim: positive("decoder width", dec_dim)?,
            enc_dim: positive("encoder width", enc_dim)?,
            z_dim: positive("latent width", z_dim)?,
        })
    }

    pub fn production() -> Self {
        Self {
            dec_dim: 256,
            enc_dim: 160,
            z_dim: 48,
        }
    }

    pub fn decoder_stage_dims(self) -> [usize; 5] {
        [
            self.dec_dim * WAN22_DIM_MULT[3],
            self.dec_dim * WAN22_DIM_MULT[3],
            self.dec_dim * WAN22_DIM_MULT[2],
            self.dec_dim * WAN22_DIM_MULT[1],
            self.dec_dim * WAN22_DIM_MULT[0],
        ]
    }

    pub fn encoder_stage_dims(self) -> [usize; 5] {
        [
            self.enc_dim,
            self.enc_dim * WAN22_DIM_MULT[0],
            self.enc_dim * WAN22_DIM_MULT[1],
            self.enc_dim * WAN22_DIM_MULT[2],
            self.enc_dim * WAN22_DIM_MULT[3],
        ]
    }

    pub fn schema(self) -> Wan22WeightSchema {
        let mut decoder = Vec::new();
        push_conv3d(&mut decoder, "conv2", self.z_dim, self.z_dim, 1, 1, 1);

        let decoder_dims = self.decoder_stage_dims();
        let decoder_middle = decoder_dims[0];
        push_conv3d(
            &mut decoder,
            "decoder.conv1",
            decoder_middle,
            self.z_dim,
            3,
            3,
            3,
        );
        push_residual(
            &mut decoder,
            "decoder.middle.0",
            decoder_middle,
            decoder_middle,
        );
        push_attention(&mut decoder, "decoder.middle.1", decoder_middle);
        push_residual(
            &mut decoder,
            "decoder.middle.2",
            decoder_middle,
            decoder_middle,
        );
        for stage in 0..WAN22_DIM_MULT.len() {
            let input = decoder_dims[stage];
            let output = decoder_dims[stage + 1];
            let prefix = format!("decoder.upsamples.{stage}");
            for block in 0..=WAN22_NUM_RES_BLOCKS {
                push_residual(
                    &mut decoder,
                    &format!("{prefix}.upsamples.{block}"),
                    if block == 0 { input } else { output },
                    output,
                );
            }
            if stage != WAN22_DIM_MULT.len() - 1 {
                let resample = format!("{prefix}.upsamples.{}", WAN22_NUM_RES_BLOCKS + 1);
                if WAN22_TEMPORAL_UPSAMPLE.get(stage).copied().unwrap_or(false) {
                    push_conv3d(
                        &mut decoder,
                        &format!("{resample}.time_conv"),
                        output * 2,
                        output,
                        3,
                        1,
                        1,
                    );
                }
                push_conv2d(&mut decoder, &resample, "resample", output, output, 3, 3);
            }
        }
        push_head(
            &mut decoder,
            "decoder.head",
            decoder_dims[WAN22_DIM_MULT.len()],
            12,
        );

        let mut encoder = Vec::new();
        push_conv3d(
            &mut encoder,
            "conv1",
            self.z_dim * 2,
            self.z_dim * 2,
            1,
            1,
            1,
        );
        let encoder_dims = self.encoder_stage_dims();
        push_conv3d(&mut encoder, "encoder.conv1", encoder_dims[0], 12, 3, 3, 3);
        for stage in 0..WAN22_DIM_MULT.len() {
            let input = encoder_dims[stage];
            let output = encoder_dims[stage + 1];
            let prefix = format!("encoder.downsamples.{stage}");
            for block in 0..WAN22_NUM_RES_BLOCKS {
                push_residual(
                    &mut encoder,
                    &format!("{prefix}.downsamples.{block}"),
                    if block == 0 { input } else { output },
                    output,
                );
            }
            if stage < WAN22_DIM_MULT.len() - 1 {
                let resample = format!("{prefix}.downsamples.{WAN22_NUM_RES_BLOCKS}");
                push_conv2d(&mut encoder, &resample, "resample", output, output, 3, 3);
                if WAN22_TEMPORAL_DOWNSAMPLE
                    .get(stage)
                    .copied()
                    .unwrap_or(false)
                {
                    push_conv3d(
                        &mut encoder,
                        &format!("{resample}.time_conv"),
                        output,
                        output,
                        3,
                        1,
                        1,
                    );
                }
            }
        }
        let encoder_middle = encoder_dims[WAN22_DIM_MULT.len()];
        push_residual(
            &mut encoder,
            "encoder.middle.0",
            encoder_middle,
            encoder_middle,
        );
        push_attention(&mut encoder, "encoder.middle.1", encoder_middle);
        push_residual(
            &mut encoder,
            "encoder.middle.2",
            encoder_middle,
            encoder_middle,
        );
        push_head(&mut encoder, "encoder.head", encoder_middle, self.z_dim * 2);

        Wan22WeightSchema { decoder, encoder }
    }

    pub fn validate_loaded_shapes(self, weights: &Weights, include_encoder: bool) -> Result<()> {
        let schema = self.schema();
        let specs = schema.decoder.iter().chain(
            include_encoder
                .then_some(schema.encoder.iter())
                .into_iter()
                .flatten(),
        );
        for spec in specs {
            let value = weights.require(&spec.name)?;
            let expected: Vec<i32> = spec
                .shape
                .iter()
                .map(|&dimension| {
                    i32::try_from(dimension).map_err(|_| {
                        Error::Msg(format!(
                            "vae22: tensor {} dimension {dimension} exceeds MLX i32 shape range",
                            spec.name
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            if value.shape() != expected {
                return Err(Error::Msg(format!(
                    "vae22: tensor {} has shape {:?}, expected {:?}",
                    spec.name,
                    value.shape(),
                    expected
                )));
            }
        }
        Ok(())
    }
}

/// Complete production schema emitted by the Wan 2.2 TI2V-5B converter and consumed by `Wan22`.
pub fn production_wan22_weight_schema() -> Wan22WeightSchema {
    Wan22Topology::production().schema()
}

fn push_tensor(tensors: &mut Vec<Wan22TensorSpec>, name: impl Into<String>, shape: &[usize]) {
    tensors.push(Wan22TensorSpec {
        name: name.into(),
        shape: shape.to_vec(),
    });
}

fn push_conv3d(
    tensors: &mut Vec<Wan22TensorSpec>,
    prefix: &str,
    output: usize,
    input: usize,
    kt: usize,
    kh: usize,
    kw: usize,
) {
    push_tensor(
        tensors,
        format!("{prefix}.weight"),
        &[output, kt, kh, kw, input],
    );
    push_tensor(tensors, format!("{prefix}.bias"), &[output]);
}

fn push_conv2d(
    tensors: &mut Vec<Wan22TensorSpec>,
    prefix: &str,
    leaf: &str,
    output: usize,
    input: usize,
    kh: usize,
    kw: usize,
) {
    push_tensor(
        tensors,
        format!("{prefix}.{leaf}_weight"),
        &[output, kh, kw, input],
    );
    push_tensor(tensors, format!("{prefix}.{leaf}_bias"), &[output]);
}

fn push_residual(tensors: &mut Vec<Wan22TensorSpec>, prefix: &str, input: usize, output: usize) {
    push_tensor(
        tensors,
        format!("{prefix}.residual.layer_0.gamma"),
        &[input],
    );
    push_conv3d(
        tensors,
        &format!("{prefix}.residual.layer_2"),
        output,
        input,
        3,
        3,
        3,
    );
    push_tensor(
        tensors,
        format!("{prefix}.residual.layer_3.gamma"),
        &[output],
    );
    push_conv3d(
        tensors,
        &format!("{prefix}.residual.layer_6"),
        output,
        output,
        3,
        3,
        3,
    );
    if input != output {
        push_conv3d(
            tensors,
            &format!("{prefix}.shortcut"),
            output,
            input,
            1,
            1,
            1,
        );
    }
}

fn push_attention(tensors: &mut Vec<Wan22TensorSpec>, prefix: &str, channels: usize) {
    push_tensor(tensors, format!("{prefix}.norm.gamma"), &[channels]);
    push_tensor(
        tensors,
        format!("{prefix}.to_qkv_weight"),
        &[channels * 3, 1, 1, channels],
    );
    push_tensor(tensors, format!("{prefix}.to_qkv_bias"), &[channels * 3]);
    push_tensor(
        tensors,
        format!("{prefix}.proj_weight"),
        &[channels, 1, 1, channels],
    );
    push_tensor(tensors, format!("{prefix}.proj_bias"), &[channels]);
}

fn push_head(tensors: &mut Vec<Wan22TensorSpec>, prefix: &str, input: usize, output: usize) {
    push_tensor(tensors, format!("{prefix}.layer_0.gamma"), &[input]);
    push_conv3d(
        tensors,
        &format!("{prefix}.layer_2"),
        output,
        input,
        3,
        3,
        3,
    );
}
