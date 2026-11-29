//! Frozen SDXL VAE deterministic moments-encoder (`sc-5165` / `SW-6997`), delegating to the
//! shared [`candle_gen::codecs::AutoencoderKl2d`] implementation.
//!
//! Keeps the public [`VaeMomentsEncoder`] API (`new`, `encode_mean`) and implements
//! [`candle_gen::codecs::LatentCodec`] without duplicating encoder blocks.

use candle_gen::candle_core::Tensor;
use candle_gen::candle_nn as nn;
use candle_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dConfig, Kl2dOptionalLayer};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::Result;

use crate::vae_decoder::SdxlKl2dHooks;

/// Frozen VAE encode path yielding the deterministic posterior latent mean (scaled):
/// `mean(AutoencoderKl2d.encode(image)) * scale`.
pub struct VaeMomentsEncoder {
    codec: AutoencoderKl2d,
}

impl VaeMomentsEncoder {
    /// Build an encode-only [`AutoencoderKl2d`] from a VAE checkpoint `VarBuilder` with `scale`
    /// (`0.13025` for SDXL/Kolors/InstantID).
    pub fn new(vs: nn::VarBuilder, scale: f64) -> Result<Self> {
        let cfg = Kl2dConfig::sdxl(scale)
            .with_load_decoder(false)
            .with_post_quant_conv(Kl2dOptionalLayer::Disabled);
        let codec = AutoencoderKl2d::from_var_builder(&vs, cfg)?;
        Ok(Self { codec })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Encode a VAE-input image `[B, 3, H, W]` (RGB, `[-1, 1]`) to the scaled deterministic latent
    /// mean `[B, 4, H/8, W/8]`.
    pub fn encode_mean(&self, x: &Tensor) -> Result<Tensor> {
        self.codec.encode_mean_nchw(x, &SdxlKl2dHooks)
    }
}

impl LatentCodec for VaeMomentsEncoder {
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

    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        self.codec.encode_mean_nchw(image, &SdxlKl2dHooks)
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
        self.codec
            .encode_mean_nchw_tiled(image, tile_px, cancel, &SdxlKl2dHooks)
    }
}
