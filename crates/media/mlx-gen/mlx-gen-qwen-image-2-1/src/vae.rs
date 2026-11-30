//! The Qwen-Image 2.1 **RGBA** autoencoder — thin facade delegating to the shared
//! [`mlx_gen::codecs::WanCausal3d`] codec (`ENG-10` / `COMP-2` / `DEC-7`).
//!
//! Preserves all Qwen-Image 2.1 public contracts:
//! - 4-channel RGBA in/out NCHW `[1, 4, 16h, 16w]` via [`QwenImage21Vae::decode_rgba`],
//!   [`QwenImage21Vae::decode_rgba_tiled`], [`QwenImage21Vae::decode_head`],
//!   [`QwenImage21Vae::decode_tail`];
//! - Trace hooks [`QwenImage21Vae::encode_moments_traced`] and
//!   [`QwenImage21Vae::decode_rgba_traced`];
//! - Trainer encoder lifetime control [`QwenImage21Vae::drop_encoder`] /
//!   [`QwenImage21Vae::has_encoder`];
//! - RGB composited [`LatentCodec`] / [`LatentDecoder`] implementations declaring
//!   [`mlx_gen::gen_core::latent_codec::QWEN_IMAGE_2_1_TILING_LAW`].

use mlx_gen::codecs::wan_causal3d::{WanCausal3d, WanCausal3dConfig};
use mlx_gen::codecs::LatentCodec;
use mlx_gen::gen_core::latent_codec::TilingLaw;
use mlx_gen::gen_core::LatentSpace;
use mlx_gen::tiling::TilingConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, LatentDecoder, Result};
use mlx_rs::{Array, Dtype};

use crate::config::VaeConfig;

/// Optional per-stage capture for parity tests: every named intermediate as NCHW f32.
pub type Trace<'a> = mlx_gen::codecs::wan_causal3d::Trace<'a>;

/// The Qwen-Image 2.1 RGBA autoencoder, backed by [`WanCausal3d`].
pub struct QwenImage21Vae {
    cfg: VaeConfig,
    codec: WanCausal3d,
}

impl QwenImage21Vae {
    fn causal_config(cfg: &VaeConfig) -> WanCausal3dConfig {
        WanCausal3dConfig::qwen_image_2_1(
            cfg.base_dim,
            cfg.decoder_base_dim,
            cfg.dim_mult.clone(),
            cfg.num_res_blocks,
            cfg.temperal_downsample.clone(),
            cfg.z_dim,
            cfg.scale_factor_spatial,
            cfg.latents_mean.clone(),
            cfg.latents_std.clone(),
        )
    }

    /// Build from diffusers-keyed weights (`encoder.…`, `decoder.…`, `quant_conv`, `post_quant_conv`).
    pub fn from_weights(w: &Weights, cfg: &VaeConfig) -> Result<Self> {
        let codec = WanCausal3d::from_weights(w, Self::causal_config(cfg))?;
        Ok(Self {
            cfg: cfg.clone(),
            codec,
        })
    }

    pub fn config(&self) -> &VaeConfig {
        &self.cfg
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// Free the encoder half (sc-24159): every encode after this is a typed error.
    pub fn drop_encoder(&mut self) {
        self.codec.drop_encoder();
    }

    /// `true` until [`Self::drop_encoder`] has run.
    pub fn has_encoder(&self) -> bool {
        self.codec.has_encoder()
    }

    /// The dtype the model computes in — its weight dtype.
    pub fn compute_dtype(&self) -> Dtype {
        self.codec.compute_dtype()
    }

    /// Encoder moments for an NCHW RGBA image in `[-1, 1]`: `[1, 2·z_dim, H/16, W/16]` (mean |
    /// logvar), f32 — `_encode` (encoder + `quant_conv`).
    pub fn encode_moments(&self, image: &Array) -> Result<Array> {
        self.codec.encode_moments(image)
    }

    /// [`Self::encode_moments`] plus every named encoder stage as NCHW f32.
    pub fn encode_moments_traced(&self, image: &Array) -> Result<(Array, Vec<(String, Array)>)> {
        self.codec.encode_moments_traced(image)
    }

    /// The posterior mode (the mean half of the moments): `[1, z_dim, H/16, W/16]`, f32, in the
    /// VAE's own latent space (not yet normalised by `latents_mean`/`latents_std`).
    pub fn encode_mode(&self, image: &Array) -> Result<Array> {
        self.codec.encode_mode(image)
    }

    /// Decode a VAE-space latent `[1, z_dim, h, w]` (already denormalised) to **RGBA** NCHW
    /// `[1, 4, 16h, 16w]` in `[-1, 1]`, f32.
    pub fn decode_rgba(&self, latents: &Array) -> Result<Array> {
        self.codec.decode_rgba(latents)
    }

    /// [`Self::decode_rgba`] plus every named decoder stage as NCHW f32.
    pub fn decode_rgba_traced(&self, latents: &Array) -> Result<(Array, Vec<(String, Array)>)> {
        self.codec.decode_rgba_traced(latents)
    }

    /// The decode **head** run once on the full latent: `post_quant_conv` → `conv_in` → mid block.
    pub fn decode_head(&self, latents: &Array) -> Result<Array> {
        self.codec.decode_head_2d(latents)
    }

    /// The decode **tail** for one (tile of the) head output: spatially local up-blocks → head.
    pub fn decode_tail(&self, head: &Array) -> Result<Array> {
        self.codec.decode_tail_2d(head)
    }

    /// **Bounded** RGBA decode for large outputs (the global head runs once; only the spatially
    /// local upsampling tail is tiled and trapezoidally blended).
    pub fn decode_rgba_tiled(
        &self,
        latents: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.codec.decode_rgba_tiled(latents, cfg, cancel)
    }

    /// The denoiser-space → VAE-space affine: `z · std + mean` (per channel, NCHW).
    pub fn denormalize(&self, latents: &Array) -> Result<Array> {
        self.codec.denormalize_latents(latents)
    }

    /// The VAE-space → denoiser-space affine: `(z − mean) / std` (per channel, NCHW).
    pub fn normalize(&self, latents: &Array) -> Result<Array> {
        self.codec.normalize_latents(latents)
    }
}

impl AsRef<WanCausal3d> for QwenImage21Vae {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for QwenImage21Vae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

impl LatentDecoder for QwenImage21Vae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        LatentDecoder::input_latent_space(&self.codec)
    }

    /// Denoiser-space latent `[1, z_dim, h, w]` → RGB NCHW `[1, 3, 16h, 16w]` in `[-1, 1]`
    /// (alpha composited over white; use [`Self::decode_rgba`] for the four-channel output).
    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(self, latents)
    }

    /// Bounded decode: [`Self::decode_rgba_tiled`] over the denormalised latent, composited to RGB.
    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}
