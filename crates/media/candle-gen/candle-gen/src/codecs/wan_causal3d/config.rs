//! Declarative configuration and channel-L2 normalization specs for Candle [`super::WanCausal3d`].

use gen_core::latent::{
    QWEN_IMAGE_2_1_Z64_LATENT_SPACE, QWEN_IMAGE_2_1_Z64_MEAN, QWEN_IMAGE_2_1_Z64_STD,
    QWEN_KREA_Z16_LATENT_SPACE, QWEN_WAN_Z16_MEAN, QWEN_WAN_Z16_STD, WAN_Z16_VIDEO_LATENT_SPACE,
    WAN_Z48_LATENT_SPACE, WAN_Z48_MEAN, WAN_Z48_STD,
};
use gen_core::latent_codec::{
    TilingLaw, QWEN_IMAGE_2_1_TILING_LAW, QWEN_IMAGE_TILING_LAW, WAN_VAE16_CAUSAL_TILING_LAW,
    WAN_VAE22_TILING_LAW,
};
use gen_core::tiling::VaeTiling;
use gen_core::LatentSpace;

/// Architectural variant covered by Candle [`super::WanCausal3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WanCausal3dVariant {
    /// Wan 2.1 z16 causal-3D video VAE (spatial 8x, causal 4x streaming decode, NCTHW).
    Wan21,
    /// Wan 2.2 z48 causal-3D residual video VAE (spatial 16x via 2x2 patchify, causal 4x, NCTHW).
    Wan22,
    /// Qwen-Image 2D-folded z16 still-image VAE (spatial 8x, NCHW, depth-tap 3D weights).
    QwenImage,
    /// Qwen-Image 2.1 2D-folded RGBA still-image VAE (spatial 16x, z64, NCHW 2D weights).
    QwenImage21,
}

/// Exact channel-L2 normalization arithmetic style preserving `DEC-7` Class `(a)` parity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChanNormStyle {
    /// `Wan21`/`Wan22`: F32 reduction with `.clamp(1e-12, 1e30)` cast back to activation dtype.
    WanClamped,
    /// `QwenImage`: in-dtype `(x.sqr().sum_keepdim(1) + 1e-12).sqrt()` before broadcast div.
    QwenImageEpsilon,
    /// `QwenImage21`: pre-scaled `gamma * sqrt(C)` in F32; F32 reduction with `.maximum(1e-12)`.
    QwenImage21F32,
}

/// Parametric configuration selecting one of the Wan causal 3-D / folded-2D VAE variants on Candle.
#[derive(Clone, Debug)]
pub struct WanCausal3dConfig {
    pub variant: WanCausal3dVariant,
    pub variant_name: &'static str,
    pub norm_style: ChanNormStyle,
    pub z_dim: usize,
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temporal_downsample: Vec<bool>,
    pub spatial_patch_size: usize,
    pub conv_out_channels: usize,
    pub out_channels: usize,
    pub spatial_scale: usize,
    pub temporal_scale: usize,
    pub load_encoder: bool,
    pub load_decoder: bool,
    pub guard_dense: bool,
    pub clamp_output: bool,
    pub cast_denorm_to_weight_dtype: bool,
    pub latent_mean: Vec<f32>,
    pub latent_std: Vec<f32>,
    pub tiling_law: &'static TilingLaw,
    pub vae_tiling: VaeTiling,
    pub latent_space: Option<&'static LatentSpace>,
}

impl WanCausal3dConfig {
    /// Production Wan 2.1 z16 configuration (`WanVae16`, diffusers keys).
    pub fn wan21(load_encoder: bool) -> Self {
        Self {
            variant: WanCausal3dVariant::Wan21,
            variant_name: "wan2_1_z16",
            norm_style: ChanNormStyle::WanClamped,
            z_dim: 16,
            base_dim: 96,
            decoder_base_dim: 96,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true],
            spatial_patch_size: 1,
            conv_out_channels: 3,
            out_channels: 3,
            spatial_scale: 8,
            temporal_scale: 4,
            load_encoder,
            load_decoder: true,
            guard_dense: true,
            clamp_output: true,
            cast_denorm_to_weight_dtype: true,
            latent_mean: QWEN_WAN_Z16_MEAN.to_vec(),
            latent_std: QWEN_WAN_Z16_STD.to_vec(),
            tiling_law: &WAN_VAE16_CAUSAL_TILING_LAW,
            vae_tiling: WAN_VAE16_CAUSAL_TILING_LAW
                .to_vae_tiling()
                .expect("wan_vae16_causal has VaeTiling"),
            latent_space: Some(&WAN_Z16_VIDEO_LATENT_SPACE),
        }
    }

    /// Customize Wan 2.1 z16 structural dimensions (e.g. `Vae16Config` overrides).
    pub fn with_wan21_dims(
        mut self,
        z_dim: usize,
        base_dim: usize,
        num_res_blocks: usize,
        out_channels: usize,
    ) -> Self {
        self.z_dim = z_dim;
        self.base_dim = base_dim;
        self.decoder_base_dim = base_dim;
        self.num_res_blocks = num_res_blocks;
        self.conv_out_channels = out_channels;
        self.out_channels = out_channels;
        if z_dim != 16 || out_channels != 3 {
            self.latent_space = None;
        }
        self
    }

    /// Production Wan 2.2 TI2V-5B z48 configuration (`WanVae`, diffusers keys).
    pub fn wan22(load_encoder: bool) -> Self {
        Self {
            variant: WanCausal3dVariant::Wan22,
            variant_name: "wan2_2_z48",
            norm_style: ChanNormStyle::WanClamped,
            z_dim: 48,
            base_dim: 160,
            decoder_base_dim: 256,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true, false],
            spatial_patch_size: 2,
            conv_out_channels: 12,
            out_channels: 3,
            spatial_scale: 16,
            temporal_scale: 4,
            load_encoder,
            load_decoder: true,
            guard_dense: true,
            clamp_output: true,
            cast_denorm_to_weight_dtype: false,
            latent_mean: WAN_Z48_MEAN.to_vec(),
            latent_std: WAN_Z48_STD.to_vec(),
            tiling_law: &WAN_VAE22_TILING_LAW,
            vae_tiling: VaeTiling::WAN22,
            latent_space: Some(&WAN_Z48_LATENT_SPACE),
        }
    }

    /// Customize Wan 2.2 structural dimensions (e.g. `VaeConfig` overrides).
    pub fn with_wan22_dims(
        mut self,
        z_dim: usize,
        decoder_base_dim: usize,
        num_res_blocks: usize,
        patch_size: usize,
        conv_out_channels: usize,
        out_channels: usize,
    ) -> Self {
        self.z_dim = z_dim;
        self.decoder_base_dim = decoder_base_dim;
        self.num_res_blocks = num_res_blocks;
        self.spatial_patch_size = patch_size;
        self.conv_out_channels = conv_out_channels;
        self.out_channels = out_channels;
        if z_dim != 48 || out_channels != 3 {
            self.latent_space = None;
        }
        self
    }

    /// Qwen-Image / Krea / Anima 2D-folded z16 VAE configuration (decoder and/or encoder).
    pub fn qwen_image(load_decoder: bool, load_encoder: bool) -> Self {
        Self {
            variant: WanCausal3dVariant::QwenImage,
            variant_name: "qwen_image_z16",
            norm_style: ChanNormStyle::QwenImageEpsilon,
            z_dim: 16,
            base_dim: 96,
            decoder_base_dim: 96,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true],
            spatial_patch_size: 1,
            conv_out_channels: 3,
            out_channels: 3,
            spatial_scale: 8,
            temporal_scale: 1,
            load_encoder,
            load_decoder,
            guard_dense: false,
            clamp_output: false,
            cast_denorm_to_weight_dtype: false,
            latent_mean: QWEN_WAN_Z16_MEAN.to_vec(),
            latent_std: QWEN_WAN_Z16_STD.to_vec(),
            tiling_law: &QWEN_IMAGE_TILING_LAW,
            vae_tiling: VaeTiling::QWEN_IMAGE,
            latent_space: Some(&QWEN_KREA_Z16_LATENT_SPACE),
        }
    }

    /// Qwen-Image 2.1 2D-folded RGBA VAE configuration parameterized from checkpoint values.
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
        let production = &QWEN_IMAGE_2_1_Z64_LATENT_SPACE;
        let latent_space = (z_dim == production.channels as usize
            && scale_factor_spatial == production.spatial_compression.height as usize)
            .then_some(production);
        Self {
            variant: WanCausal3dVariant::QwenImage21,
            variant_name: "qwen_image_2_1_z64",
            norm_style: ChanNormStyle::QwenImage21F32,
            z_dim,
            base_dim,
            decoder_base_dim,
            dim_mult,
            num_res_blocks,
            temporal_downsample,
            spatial_patch_size: 1,
            conv_out_channels: 4,
            out_channels: 4,
            spatial_scale: scale_factor_spatial,
            temporal_scale: 1,
            load_encoder: true,
            load_decoder: true,
            guard_dense: false,
            clamp_output: true,
            cast_denorm_to_weight_dtype: false,
            latent_mean,
            latent_std,
            tiling_law: &QWEN_IMAGE_2_1_TILING_LAW,
            vae_tiling: VaeTiling::QWEN_IMAGE_2_1,
            latent_space,
        }
    }

    /// Production Qwen-Image 2.1 RGBA z64 configuration (`base_dim=96`, `decoder_base_dim=144`).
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
}
