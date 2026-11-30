//! FLUX.1 native BFL `AutoEncoder`, delegating to shared [`candle_gen::codecs::AutoencoderKl2d`]
//! (`SW-6997` / `ENG-10`) behind [`LatentCodec`] and [`LatentDecoder`].
//!
//! Preserves the public BFL `Config`, `Encoder`, `DiagonalGaussian`, `AutoEncoder`, and parity proof
//! tests (`native::parity_tests::vendored_flux_ae_decode_matches_stock`) while routing all forward,
//! encode-mean, and R2 bounded tiled decode paths through the shared 16-ch KL-2D codec.

use candle_gen::candle_core::{Error as CoreError, Result, Tensor};
use candle_gen::candle_nn::{Module, VarBuilder};
use candle_gen::codecs::kl2d::{
    AutoencoderKl2d, Kl2dAttentionOp, Kl2dAttentionVariant, Kl2dConfig, Kl2dKeyDialect,
    Kl2dOptionalLayer, NoopKl2dHooks,
};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::LatentDecoder;

// https://github.com/black-forest-labs/flux/blob/727e3a71faf37390f318cf9434f0939653302b60/src/flux/modules/autoencoder.py#L9
#[derive(Debug, Clone)]
pub struct Config {
    pub resolution: usize,
    pub in_channels: usize,
    pub ch: usize,
    pub out_ch: usize,
    pub ch_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub z_channels: usize,
    pub scale_factor: f64,
    pub shift_factor: f64,
}

impl Config {
    // https://github.com/black-forest-labs/flux/blob/727e3a71faf37390f318cf9434f0939653302b60/src/flux/util.py#L47
    pub fn dev() -> Self {
        Self {
            resolution: 256,
            in_channels: 3,
            ch: 128,
            out_ch: 3,
            ch_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            z_channels: 16,
            scale_factor: 0.3611,
            shift_factor: 0.1159,
        }
    }

    // https://github.com/black-forest-labs/flux/blob/727e3a71faf37390f318cf9434f0939653302b60/src/flux/util.py#L79
    pub fn schnell() -> Self {
        Self {
            resolution: 256,
            in_channels: 3,
            ch: 128,
            out_ch: 3,
            ch_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            z_channels: 16,
            scale_factor: 0.3611,
            shift_factor: 0.1159,
        }
    }

    fn to_kl2d_config(&self, load_encoder: bool, load_decoder: bool) -> Kl2dConfig {
        let block_out_channels: Vec<usize> = self.ch_mult.iter().map(|&m| self.ch * m).collect();
        Kl2dConfig::flux1()
            .with_key_dialect(Kl2dKeyDialect::BflNative)
            .with_attention_op(Kl2dAttentionOp::Conv1x1)
            .with_attention_variant(Kl2dAttentionVariant::BflFlat)
            .with_in_channels(self.in_channels)
            .with_out_channels(self.out_ch)
            .with_latent_channels(self.z_channels)
            .with_block_out_channels(block_out_channels)
            .with_layers_per_block(self.num_res_blocks)
            .with_factors(self.scale_factor, self.shift_factor)
            .with_quant_convs(Kl2dOptionalLayer::Disabled, Kl2dOptionalLayer::Disabled)
            .with_load_encoder(load_encoder)
            .with_load_decoder(load_decoder)
    }
}

/// Standalone BFL FLUX encoder subtree (`conv_in`, `down.*`, `mid.*`, `norm_out`, `conv_out`),
/// backed by [`AutoencoderKl2d::from_encoder_var_builder`].
#[cfg(test)]
pub struct Encoder {
    codec: AutoencoderKl2d,
}

#[cfg(test)]
impl Encoder {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let kl_cfg = cfg.to_kl2d_config(true, false);
        let codec = AutoencoderKl2d::from_encoder_var_builder(&vb, kl_cfg)
            .map_err(|e| CoreError::Msg(e.to_string()))?;
        Ok(Self { codec })
    }
}

#[cfg(test)]
impl Module for Encoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.codec
            .encode_moments_nchw(xs, &NoopKl2dHooks)
            .map_err(|e| CoreError::Msg(e.to_string()))
    }
}

#[derive(Debug, Clone)]
pub struct DiagonalGaussian {
    sample: bool,
    chunk_dim: usize,
}

impl DiagonalGaussian {
    pub fn new(sample: bool, chunk_dim: usize) -> Result<Self> {
        Ok(Self { sample, chunk_dim })
    }
}

impl Module for DiagonalGaussian {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let chunks = xs.chunk(2, self.chunk_dim)?;
        if self.sample {
            let std = (&chunks[1] * 0.5)?.exp()?;
            &chunks[0] + (std * chunks[0].randn_like(0., 1.))?
        } else {
            Ok(chunks[0].clone())
        }
    }
}

/// BFL native 16-channel FLUX AutoEncoder backed by shared [`AutoencoderKl2d`].
pub struct AutoEncoder {
    codec: AutoencoderKl2d,
    reg: DiagonalGaussian,
    shift_factor: f64,
    scale_factor: f64,
}

impl AutoEncoder {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let kl_cfg = cfg.to_kl2d_config(true, true);
        let codec = AutoencoderKl2d::from_var_builder(&vb, kl_cfg)
            .map_err(|e| CoreError::Msg(e.to_string()))?;
        Ok(Self {
            codec,
            reg: DiagonalGaussian::new(true, 1)?,
            shift_factor: cfg.shift_factor,
            scale_factor: cfg.scale_factor,
        })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    #[allow(dead_code)]
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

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

    pub fn decode(&self, xs: &Tensor) -> Result<Tensor> {
        self.codec
            .decode_nchw(xs, &NoopKl2dHooks)
            .map_err(|e| CoreError::Msg(e.to_string()))
    }

    pub fn decode_tiled(
        &self,
        xs: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        self.codec
            .decode_nchw_tiled(xs, tiling, cancel, &NoopKl2dHooks)
    }
}

impl Module for AutoEncoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.decode(&self.encode(xs)?)
    }
}

impl LatentCodec for AutoEncoder {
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

impl LatentDecoder for AutoEncoder {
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
    //! Pin the shared BFL/native FLUX AutoEncoder (`AutoencoderKl2d`) to stock
    //! `candle_transformers::models::flux::autoencoder` (sc-11154 / SW-6997): built from the *same*
    //! `VarMap`-backed weights, dense `decode` matches stock bit-exactly below `ATTN_SCORES_BUDGET`.
    use super::{AutoEncoder, Config};
    use candle_gen::candle_core::{DType, Device, Tensor};
    use candle_gen::candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::flux::autoencoder as stock;

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vendored_flux_ae_decode_matches_stock() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let cfg = Config::dev();
        let vendored = AutoEncoder::new(&cfg, vb.clone()).unwrap();
        let stock_ae = stock::AutoEncoder::new(&stock::Config::dev(), vb).unwrap();

        let z = Tensor::randn(0f32, 1f32, (1, cfg.z_channels, 8, 8), &dev).unwrap();
        let y_v = vendored.decode(&z).unwrap();
        let y_s = stock_ae.decode(&z).unwrap();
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
            "vendored FLUX AE decode diverged from stock by {diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::native::parity_tests::vendored_flux_ae_decode_matches_stock");
    }
}
