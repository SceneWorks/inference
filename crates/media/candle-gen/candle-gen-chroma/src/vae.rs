//! Chroma's **AutoencoderKL** decoder — delegates to shared [`candle_gen::codecs::AutoencoderKl2d`]
//! (`SW-6997` / `ENG-10`) behind [`LatentCodec`] and [`LatentDecoder`].
//!
//! Chroma reuses the 16-channel FLUX.1 AutoencoderKL (`scaling_factor = 0.3611`, `shift_factor =
//! 0.1159`, optional `post_quant_conv` loaded only when present) with decode-only residency and
//! normalization-correct R2 halo-conv tiling (`KL2D_16CH_TILING_LAW`).

use candle_gen::candle_core::Tensor;
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dConfig, NoopKl2dHooks};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::{LatentDecoder, Result};

/// Decoder stage channel widths. Four stages, so three x2 halvings: the x8 spatial scale the
/// memory contract publishes as an architecture axis (epic SC-22657).
pub(crate) const BLOCK_OUT: [usize; 4] = [128, 256, 512, 512];
pub(crate) const LATENT_CHANNELS: usize = 16;

/// Chroma / FLUX.1 16-channel AutoencoderKL — decode-only, backed by [`AutoencoderKl2d`].
pub struct Vae {
    codec: AutoencoderKl2d,
}

impl Vae {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let codec = AutoencoderKl2d::from_var_builder(&vb, Kl2dConfig::chroma())?;
        Ok(Self { codec })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Canonical KL-2D tiling law advertised by this codec.
    pub fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    /// Decode a 16-channel latent `[B, 16, H/8, W/8]` -> `[B, 3, H, W]`.
    pub fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        self.codec.decode_nchw(latents, &NoopKl2dHooks)
    }

    /// Bounded R2 decode of a 16-channel latent `[B, 16, H/8, W/8]` using `GlobalGroupNorm` +
    /// halo-expanded 3×3 convolutions inside [`AutoencoderKl2d`].
    pub fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.codec
            .decode_nchw_tiled(latents, tiling, cancel, &NoopKl2dHooks)
    }
}

impl LatentCodec for Vae {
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
}

impl LatentDecoder for Vae {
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
