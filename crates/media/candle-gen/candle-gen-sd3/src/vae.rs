//! SD3.5 16-channel VAE wiring (sc-7876 / `SW-6997` / `ENG-10`).
//!
//! SD3.5 uses a 16-channel diffusers `AutoencoderKL` (`block_out_channels = [128, 256, 512, 512]`,
//! /8 spatial, group-norm 32, `scaling_factor = 1.5305`, `shift_factor = 0.0609`), backed by shared
//! [`candle_gen::codecs::AutoencoderKl2d`] behind [`LatentCodec`] and [`LatentDecoder`].

use candle_gen::candle_core::{DType, Device, Error as CoreError, Module, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::kl2d::{
    AutoencoderKl2d, Kl2dAttentionOp, Kl2dAttentionVariant, Kl2dConfig, Kl2dKeyDialect,
    Kl2dOptionalLayer, NoopKl2dHooks,
};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::imageops::resize_lanczos_u8;
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, Image, LatentSpace};
use candle_gen::{LatentDecoder, Result};

/// SD3.5 latent channel count (the DiT `in_channels` and the VAE `latent_channels`).
pub const LATENT_CHANNELS: usize = 16;

/// SD3.5 VAE spatial downscale (image /8 per side; the `[128,256,512,512]` AutoencoderKL has 3
/// downsamplers).
pub const SPATIAL_SCALE: u32 = 8;

/// The VAE **encoder**'s dtype for the img2img / `Reference` path (sc-11784): f32.
pub const ENC_DTYPE: DType = DType::F32;

/// SD3.5 `scaling_factor` (diffusers `vae/config.json`).
pub const SCALING_FACTOR: f64 = 1.5305;

/// SD3.5 `shift_factor` (diffusers `vae/config.json`).
pub const SHIFT_FACTOR: f64 = 0.0609;

/// Diffusers 16-channel KL-2D VAE configuration (`SD3.5` / `Z-Image` layout).
#[derive(Clone, Debug)]
pub struct VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub norm_num_groups: usize,
}

impl Default for VaeConfig {
    fn default() -> Self {
        Self::z_image()
    }
}

impl VaeConfig {
    /// Base 16-ch Diffusers KL-2D preset (`Z-Image` / `FLUX.1` factors).
    pub fn z_image() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            scaling_factor: 0.3611,
            shift_factor: 0.1159,
            norm_num_groups: 32,
        }
    }

    fn to_kl2d_config(&self, load_encoder: bool, load_decoder: bool) -> Kl2dConfig {
        Kl2dConfig::sd3()
            .with_key_dialect(Kl2dKeyDialect::Diffusers)
            .with_attention_op(Kl2dAttentionOp::Linear)
            .with_attention_variant(Kl2dAttentionVariant::DiffusersFlat)
            .with_in_channels(self.in_channels)
            .with_out_channels(self.out_channels)
            .with_latent_channels(self.latent_channels)
            .with_block_out_channels(self.block_out_channels.clone())
            .with_layers_per_block(self.layers_per_block)
            .with_norm(self.norm_num_groups, 1e-6)
            .with_factors(self.scaling_factor, self.shift_factor)
            .with_quant_convs(Kl2dOptionalLayer::Disabled, Kl2dOptionalLayer::Disabled)
            .with_load_encoder(load_encoder)
            .with_load_decoder(load_decoder)
    }
}

/// SD3.5 16-channel AutoEncoderKL backed by shared [`AutoencoderKl2d`].
pub struct AutoEncoderKL {
    codec: AutoencoderKl2d,
}

impl AutoEncoderKL {
    pub fn new(cfg: &VaeConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let codec = AutoencoderKl2d::from_var_builder(&vb, cfg.to_kl2d_config(true, true))?;
        Ok(Self { codec })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Decode normalized latent `[B, 16, H/8, W/8]` -> `[B, 3, H, W]`.
    pub fn decode(&self, xs: &Tensor) -> Result<Tensor> {
        self.codec.decode_nchw(xs, &NoopKl2dHooks)
    }

    /// Bounded R2 decode using `GlobalGroupNorm` + halo-expanded 3×3 convolutions inside [`AutoencoderKl2d`].
    pub fn decode_tiled(
        &self,
        xs: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.codec
            .decode_nchw_tiled(xs, tiling, cancel, &NoopKl2dHooks)
    }
}

impl LatentCodec for AutoEncoderKL {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn normalization(&self) -> Option<&candle_gen::codecs::LatentNormalization> {
        self.codec.normalization()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        self.decode(latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.decode_tiled(latents, tiling, cancel)
    }

    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        self.codec.encode_mean_nchw(image, &NoopKl2dHooks)
    }

    fn encode_tiled(
        &self,
        image: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

impl LatentDecoder for AutoEncoderKL {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        self.decode(latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.decode_tiled(latents, tiling, cancel)
    }
}

/// Standalone f32 SD3.5 VAE encoder subtree (`encoder.*`), backed by [`AutoencoderKl2d`].
pub struct VaeEncoder {
    codec: AutoencoderKl2d,
}

impl VaeEncoder {
    pub fn new(cfg: &VaeConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let codec =
            AutoencoderKl2d::from_encoder_var_builder(&vb, cfg.to_kl2d_config(true, false))?;
        Ok(Self { codec })
    }

    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }
}

impl Module for VaeEncoder {
    fn forward(&self, xs: &Tensor) -> candle_gen::candle_core::Result<Tensor> {
        self.codec
            .encode_moments_nchw(xs, &NoopKl2dHooks)
            .map_err(|e| CoreError::Msg(e.to_string()))
    }
}

/// Build the SD3.5 [`VaeConfig`] preset — the Z-Image VAE geometry with SD3.5's scale/shift.
pub fn sd3_vae_config() -> VaeConfig {
    VaeConfig {
        scaling_factor: SCALING_FACTOR,
        shift_factor: SHIFT_FACTOR,
        ..VaeConfig::z_image()
    }
}

/// Construct the SD3.5 16-channel `AutoEncoderKL` from a diffusers `vae/` VarBuilder.
pub fn load_vae(vb: VarBuilder) -> Result<AutoEncoderKL> {
    AutoEncoderKL::new(&sd3_vae_config(), vb)
}

/// Construct the raw SD3.5 VAE **encoder** (the down path only) from a diffusers `vae/` VarBuilder
/// (sc-11784).
pub fn load_vae_encoder(vb: VarBuilder) -> Result<VaeEncoder> {
    VaeEncoder::new(&sd3_vae_config(), vb.pp("encoder"))
}

/// Preprocess a source [`Image`] into a `[1, 3, H, W]` f32 tensor in `[-1, 1]` (NCHW) at the render
/// size (sc-11784).
pub fn preprocess_reference(
    image: &Image,
    width: u32,
    height: u32,
    device: &Device,
) -> candle_gen::Result<Tensor> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    if image.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(iw, ih, 3).unwrap_or(usize::MAX)
    {
        return Err(candle_gen::CandleError::Msg(format!(
            "sd3 img2img: image buffer {} != {iw}x{ih}x3",
            image.pixels.len()
        )));
    }
    let (rw, rh) = (width as usize, height as usize);
    let resized: Vec<f32> = if (ih, iw) == (rh, rw) {
        image.pixels.iter().map(|&p| p as f32).collect()
    } else {
        resize_lanczos_u8(&image.pixels, ih, iw, rh, rw)?
    };
    let mut data = vec![0f32; 3 * rh * rw];
    for y in 0..rh {
        for x in 0..rw {
            for c in 0..3 {
                data[c * rh * rw + y * rw + x] = resized[(y * rw + x) * 3 + c] / 127.5 - 1.0;
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 3, rh, rw), device)?.to_dtype(ENC_DTYPE)?)
}

/// Deterministic VAE-encode **mean** of a preprocessed `[1, 3, H, W]` f32 image → init latent
/// `(1, 16, H/8, W/8)` at `out_dtype` (sc-11784).
pub fn encode_mean(
    encoder: &VaeEncoder,
    img: &Tensor,
    out_dtype: DType,
) -> candle_gen::Result<Tensor> {
    let moments = img.apply(encoder)?; // (1, 32, H/8, W/8) — [mean | logvar]
    let mean = moments.chunk(2, 1)?[0].clone(); // (1, 16, H/8, W/8)
    let latents = ((mean - SHIFT_FACTOR)? * SCALING_FACTOR)?;
    Ok(latents.to_dtype(out_dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sc-24114: the guard's decoder geometry is the loaded VAE's, and it tiles a 2048² decode
    /// (past the CUDA im2col u32 bound) while 1024² stays the single pass.
    #[test]
    fn native_decode_is_bounded_at_2048_and_single_pass_at_1024() {
        let cfg = sd3_vae_config();
        assert_eq!(cfg.block_out_channels, vec![128, 256, 512, 512]);
        assert_eq!(cfg.latent_channels, LATENT_CHANNELS);
        let law = candle_gen::gen_core::KL2D_16CH_TILING_LAW;
        assert!(law.supports_decode_quality_bound());
        assert_eq!(law.spatial.spatial_scale, SPATIAL_SCALE as u16);
        let latent = |px: usize| px / SPATIAL_SCALE as usize;
        let tiled = law
            .plan_decode(
                1,
                1,
                latent(2048),
                latent(2048),
                Some(&TilingConfig::spatial_only(1024, 64)),
                false,
            )
            .unwrap();
        assert!(tiled.tiled);
        let single_pass = law
            .plan_decode(
                1,
                1,
                latent(1024),
                latent(1024),
                Some(&TilingConfig::spatial_only(1024, 64)),
                false,
            )
            .unwrap();
        assert!(!single_pass.tiled);
    }

    #[test]
    fn sd3_vae_config_uses_sd35_constants() {
        let c = sd3_vae_config();
        assert_eq!(c.latent_channels, 16);
        assert_eq!(c.block_out_channels, vec![128, 256, 512, 512]);
        assert!((c.scaling_factor - 1.5305).abs() < 1e-9);
        assert!((c.shift_factor - 0.0609).abs() < 1e-9);
        assert_ne!(c.scaling_factor, VaeConfig::z_image().scaling_factor);
        assert_ne!(c.shift_factor, VaeConfig::z_image().shift_factor);
    }

    #[test]
    fn latent_geometry_constants() {
        assert_eq!(LATENT_CHANNELS, 16);
        assert_eq!(SPATIAL_SCALE, 8);
    }

    /// The VAE builds + round-trips a latent on CPU (tiny image), exercising the encode/decode
    /// direction with the SD3.5 config. Uses random weights so the structural wiring is what's
    /// validated (not pixel quality).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vae_builds_and_decodes_on_cpu() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use candle_gen::candle_nn::{VarBuilder, VarMap};

        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let vae = load_vae(vb).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, LATENT_CHANNELS, 2, 2), &dev).unwrap();
        let decoded = __model_proof_output!(vae.decode(&latent)).unwrap();
        assert_eq!(decoded.dims(), &[1, 3, 16, 16]);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::vae_builds_and_decodes_on_cpu");
    }
}
