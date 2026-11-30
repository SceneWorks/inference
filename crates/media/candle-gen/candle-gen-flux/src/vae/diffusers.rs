//! Diffusers-format FLUX.1 16-ch AutoEncoderKL, delegating to shared
//! [`candle_gen::codecs::AutoencoderKl2d`] (`SW-6997` / `ENG-10`) behind [`LatentCodec`] and
//! [`LatentDecoder`].

use candle_gen::candle_core::{Error as CoreError, Module, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::kl2d::{
    AutoencoderKl2d, Kl2dAttentionOp, Kl2dAttentionVariant, Kl2dConfig, Kl2dKeyDialect,
    Kl2dOptionalLayer, NoopKl2dHooks,
};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::LatentDecoder;

/// Diffusers 16-channel KL-2D VAE configuration (`z-image` / FLUX.1 turnkey layout).
#[derive(Debug, Clone)]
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

    fn to_kl2d_config(&self) -> Kl2dConfig {
        Kl2dConfig::flux1()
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
            .with_load_encoder(true)
            .with_load_decoder(true)
    }
}

/// Diagonal Gaussian distribution sampling (VAE reparameterization trick).
#[derive(Debug, Clone)]
pub struct DiagonalGaussian {
    sample: bool,
}

impl DiagonalGaussian {
    pub fn new(sample: bool) -> Self {
        Self { sample }
    }
}

impl Module for DiagonalGaussian {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let chunks = xs.chunk(2, 1)?;
        let mean = &chunks[0];
        let logvar = &chunks[1];

        if self.sample {
            let std = (logvar * 0.5)?.exp()?;
            mean + (std * mean.randn_like(0., 1.)?)?
        } else {
            Ok(mean.clone())
        }
    }
}

/// FLUX.1 Diffusers AutoEncoderKL backed by shared [`AutoencoderKl2d`].
pub struct AutoEncoderKL {
    codec: AutoencoderKl2d,
    reg: DiagonalGaussian,
    scale_factor: f64,
    shift_factor: f64,
}

impl AutoEncoderKL {
    pub fn new(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        let codec = AutoencoderKl2d::from_var_builder(&vb, cfg.to_kl2d_config())
            .map_err(|e| CoreError::Msg(e.to_string()))?;
        Ok(Self {
            codec,
            reg: DiagonalGaussian::new(true),
            scale_factor: cfg.scaling_factor,
            shift_factor: cfg.shift_factor,
        })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    #[allow(dead_code)]
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Stochastic encode to scaled latent `[B, latent_channels, H/8, W/8]`.
    pub fn encode(&self, xs: &Tensor) -> Result<Tensor> {
        let moments = self
            .codec
            .encode_moments_nchw(xs, &NoopKl2dHooks)
            .map_err(|e| CoreError::Msg(e.to_string()))?;
        let z = moments.apply(&self.reg)?;
        (z - self.shift_factor)? * self.scale_factor
    }

    /// Deterministic posterior-mean encode for structural control hints.
    pub fn encode_mean(&self, xs: &Tensor) -> Result<Tensor> {
        self.codec
            .encode_mean_nchw(xs, &NoopKl2dHooks)
            .map_err(|e| CoreError::Msg(e.to_string()))
    }

    /// Decode normalized latent `[B, latent_channels, H/8, W/8]` -> RGB `[B, 3, H, W]`.
    pub fn decode(&self, xs: &Tensor) -> Result<Tensor> {
        self.codec
            .decode_nchw(xs, &NoopKl2dHooks)
            .map_err(|e| CoreError::Msg(e.to_string()))
    }

    /// Bounded R2 decode of normalized latent `[B, latent_channels, H/8, W/8]`.
    pub fn decode_tiled(
        &self,
        xs: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        self.codec
            .decode_nchw_tiled(xs, tiling, cancel, &NoopKl2dHooks)
    }

    #[allow(dead_code)]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    #[allow(dead_code)]
    pub fn shift_factor(&self) -> f64 {
        self.shift_factor
    }
}

impl Module for AutoEncoderKL {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.decode(&self.encode(xs)?)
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

    fn decode(&self, latents: &Tensor) -> candle_gen::Result<Tensor> {
        self.codec.decode_nchw(latents, &NoopKl2dHooks)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        self.codec
            .decode_nchw_tiled(latents, tiling, cancel, &NoopKl2dHooks)
    }

    fn encode(&self, image: &Tensor) -> candle_gen::Result<Tensor> {
        self.codec.encode_mean_nchw(image, &NoopKl2dHooks)
    }

    fn encode_tiled(
        &self,
        image: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

impl LatentDecoder for AutoEncoderKL {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> candle_gen::Result<Tensor> {
        self.codec.decode_nchw(latents, &NoopKl2dHooks)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        self.codec
            .decode_nchw_tiled(latents, tiling, cancel, &NoopKl2dHooks)
    }
}

#[cfg(test)]
mod parity_tests {
    //! Pin the shared diffusers FLUX VAE (`AutoencoderKl2d`) to stock
    //! `candle_transformers::models::z_image::vae` (sc-11154 / SW-6997).
    use super::{AutoEncoderKL, VaeConfig};
    use candle_gen::candle_core::{DType, Device, Tensor};
    use candle_gen::candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::z_image::vae as stock;

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vendored_flux_diffusers_vae_decode_matches_stock() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let cfg = VaeConfig::z_image();
        let vendored = AutoEncoderKL::new(&cfg, vb.clone()).unwrap();
        let stock_vae = stock::AutoEncoderKL::new(&stock::VaeConfig::z_image(), vb).unwrap();

        let z = Tensor::randn(0f32, 1f32, (1, cfg.latent_channels, 8, 8), &dev).unwrap();
        let y_v = vendored.decode(&z).unwrap();
        let y_s = stock_vae.decode(&z).unwrap();
        assert_eq!(y_v.dims(), y_s.dims());
        let diff = (y_v - y_s)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-5,
            "vendored FLUX diffusers VAE decode diverged from stock by {diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::diffusers::parity_tests::vendored_flux_diffusers_vae_decode_matches_stock");
    }
}
