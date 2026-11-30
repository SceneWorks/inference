//! The SDXL VAE **decoder**, delegating to shared [`candle_gen::codecs::AutoencoderKl2d`]
//! (`SW-6997` / `ENG-10`) so all 4-ch SDXL/Kolors/InstantID/Supra2 paths share one KL-2D codec
//! implementation and normalization-correct R2 bounded decode (`GlobalGroupNorm` + halo 3×3
//! convolutions).
//!
//! ## Contract preserved from `sc-19753`
//!
//! - [`SdxlVaeDecoder::decode`] and [`SdxlVaeDecoder::decode_tiled`] accept **already-unscaled**
//!   latents (`latents / scaling_factor`), keeping existing [`crate::pipeline::SdxlLatentDecoder`],
//!   [`crate::denoise::decode_image`], and `tests/vae_decoder_parity.rs` callers exact.
//! - [`SdxlVaeDecoder`] also implements [`candle_gen::codecs::LatentCodec`] (delegating to the
//!   inner [`AutoencoderKl2d`]) for callers entering through the normalized codec trait.
//! - Mid-block spatial attention inherits `crate::request_attention_budget()` via [`SdxlKl2dHooks`].

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dConfig, Kl2dHooks, Kl2dOptionalLayer};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::Result;
use candle_transformers::models::stable_diffusion::vae::AutoEncoderKLConfig;

/// Every `GroupNorm` on the SDXL VAE path uses `1e-6` (`AUTOENCODER_KL` epsilon).
const NORM_EPS: f64 = 1e-6;

/// Hooks binding request-scoped attention chunk budgets inside [`AutoencoderKl2d`] passes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SdxlKl2dHooks;

impl Kl2dHooks for SdxlKl2dHooks {
    fn attention_budget(&self) -> usize {
        crate::request_attention_budget()
    }
}

/// The SDXL VAE decode path: delegates to shared [`AutoencoderKl2d`].
pub struct SdxlVaeDecoder {
    codec: AutoencoderKl2d,
}

impl SdxlVaeDecoder {
    fn build_config(
        out_channels: usize,
        config: &AutoEncoderKLConfig,
        scaling_factor: f64,
    ) -> Kl2dConfig {
        Kl2dConfig::sdxl(scaling_factor)
            .with_load_encoder(false)
            .with_out_channels(out_channels)
            .with_latent_channels(config.latent_channels)
            .with_block_out_channels(config.block_out_channels.clone())
            .with_layers_per_block(config.layers_per_block)
            .with_norm(config.norm_num_groups, NORM_EPS)
            .with_post_quant_conv(if config.use_post_quant_conv {
                Kl2dOptionalLayer::Required
            } else {
                Kl2dOptionalLayer::Disabled
            })
    }

    /// Build from a `VarBuilder` rooted at the VAE checkpoint (unscaled codec default; see
    /// [`Self::new_with_scale`] for normalized [`LatentCodec`] entry).
    pub fn new(vs: VarBuilder, out_channels: usize, config: &AutoEncoderKLConfig) -> Result<Self> {
        Self::new_with_scale(vs, out_channels, config, 1.0)
    }

    /// Build from a `VarBuilder` with an explicit normalized-latent `scaling_factor` (e.g.
    /// `0.13025` for SDXL/Kolors/InstantID, `0.18215` for Supra2).
    pub fn new_with_scale(
        vs: VarBuilder,
        out_channels: usize,
        config: &AutoEncoderKLConfig,
        scaling_factor: f64,
    ) -> Result<Self> {
        let cfg = Self::build_config(out_channels, config, scaling_factor);
        let codec = AutoencoderKl2d::from_var_builder(&vs, cfg)?;
        Ok(Self { codec })
    }

    /// Build from a `.safetensors` VAE checkpoint at `dtype`.
    pub fn from_file(
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
        config: &AutoEncoderKLConfig,
    ) -> Result<Self> {
        Self::from_file_with_scale(path, device, dtype, config, 1.0)
    }

    /// Build from a `.safetensors` VAE checkpoint at `dtype` with explicit `scaling_factor`.
    pub fn from_file_with_scale(
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
        config: &AutoEncoderKLConfig,
        scaling_factor: f64,
    ) -> Result<Self> {
        let files = [path.to_path_buf()];
        Self::new_with_scale(
            candle_gen::mmap_var_builder(&files, dtype, device)?,
            3,
            config,
            scaling_factor,
        )
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Canonical KL-2D tiling law advertised by this codec.
    pub fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    /// Decode an already-unscaled latent `[B, latent_channels, h, w]` -> `[B, 3, H, W]`.
    pub fn decode(&self, xs: &Tensor) -> Result<Tensor> {
        self.codec.decode_unscaled_nchw(xs, &SdxlKl2dHooks)
    }

    /// Bounded R2 decode of an already-unscaled latent `[B, latent_channels, h, w]` using
    /// `GlobalGroupNorm` + halo-expanded 3×3 convolutions inside [`AutoencoderKl2d`].
    pub fn decode_tiled(
        &self,
        xs: &Tensor,
        output_tile_edge: usize,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.codec
            .decode_unscaled_nchw_tiled(xs, output_tile_edge, cancel, &SdxlKl2dHooks)
    }
}

impl LatentCodec for SdxlVaeDecoder {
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
        self.codec.decode_nchw(latents, &SdxlKl2dHooks)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.codec
            .decode_nchw_tiled(latents, tiling, cancel, &SdxlKl2dHooks)
    }
}
