//! The Qwen-Image 2.1 **RGBA** autoencoder — delegated to the shared parametric [`WanCausal3d`]
//! Candle codec (`WanCausal3dVariant::QwenImage21`), preserving all RGBA/head-tail/traced/RGB
//! contracts behind [`LatentCodec`] and [`LatentDecoder`].

use candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::wan_causal3d::{WanCausal3d, WanCausal3dConfig};
use candle_gen::gen_core::latent_codec::TilingLaw;
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::{LatentCodec, LatentDecoder, Result};

use crate::config::VaeConfig;

/// The Qwen-Image 2.1 RGBA autoencoder, backed by [`WanCausal3d`].
pub struct QwenImage21Vae {
    cfg: VaeConfig,
    codec: WanCausal3d,
}

impl QwenImage21Vae {
    /// Build from diffusers-keyed weights (`encoder.…`, `decoder.…`, `quant_conv`,
    /// `post_quant_conv`).
    pub fn new(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        let codec_cfg = WanCausal3dConfig::qwen_image_2_1(
            cfg.base_dim,
            cfg.decoder_base_dim,
            cfg.dim_mult.clone(),
            cfg.num_res_blocks,
            cfg.temperal_downsample.clone(),
            cfg.z_dim,
            cfg.scale_factor_spatial,
            cfg.latents_mean.clone(),
            cfg.latents_std.clone(),
        );
        let codec = WanCausal3d::from_vb(codec_cfg, vb)?;
        Ok(Self {
            cfg: cfg.clone(),
            codec,
        })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    pub fn config(&self) -> &VaeConfig {
        &self.cfg
    }

    /// Free the encoder half (sc-24160): every encode after this is a typed error.
    pub fn drop_encoder(&mut self) {
        self.codec.drop_encoder();
    }

    /// `true` until [`Self::drop_encoder`] has run.
    pub fn has_encoder(&self) -> bool {
        self.codec.has_encoder()
    }

    /// Refuse an encode after [`Self::drop_encoder`] with the model's own message (the MLX twin's
    /// wording) rather than the shared codec's generic one.
    fn require_encoder(&self) -> Result<()> {
        if self.codec.has_encoder() {
            Ok(())
        } else {
            Err(candle_gen::gen_core::Error::Msg(
                "qwen_image_2_1 vae: the encoder was dropped (the trainer frees it once its \
                 dataset latents are cached); reload the VAE to encode"
                    .into(),
            )
            .into())
        }
    }

    /// The device the weights live on.
    pub fn device(&self) -> &Device {
        self.codec.device()
    }

    /// The dtype the model computes in — its weight dtype.
    pub fn compute_dtype(&self) -> DType {
        self.codec.dtype()
    }

    /// The dtype the decoder's outermost convolution weight is actually held at on the device.
    pub fn weight_dtype(&self) -> DType {
        self.codec
            .weight_dtype()
            .expect("QwenImage21Vae always loads decoder")
    }

    /// Encoder moments for an NCHW RGBA image in `[-1, 1]`: `[1, 2·z_dim, H/16, W/16]` (mean |
    /// logvar), f32.
    pub fn encode_moments(&self, image: &Tensor) -> Result<Tensor> {
        self.require_encoder()?;
        self.codec.encode_moments(image)
    }

    /// [`Self::encode_moments`] plus every named encoder stage as NCHW f32.
    pub fn encode_moments_traced(&self, image: &Tensor) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        self.require_encoder()?;
        self.codec.encode_moments_traced(image)
    }

    /// The posterior mode (the mean half of the moments): `[1, z_dim, H/16, W/16]`, f32.
    pub fn encode_mode(&self, image: &Tensor) -> Result<Tensor> {
        self.require_encoder()?;
        self.codec.encode_mode(image)
    }

    /// Decode a VAE-space latent `[1, z_dim, h, w]` (already denormalised) to **RGBA** NCHW.
    pub fn decode_rgba(&self, latents: &Tensor) -> Result<Tensor> {
        self.codec.decode_rgba(latents)
    }

    /// [`Self::decode_rgba`] plus every named decoder stage as NCHW f32.
    pub fn decode_rgba_traced(&self, latents: &Tensor) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        self.codec.decode_rgba_traced(latents)
    }

    /// The decode **head** run once on the full latent: `post_quant_conv` → `conv_in` → mid block.
    pub fn decode_head(&self, latents: &Tensor) -> Result<Tensor> {
        self.codec.decode_rgba_head(latents)
    }

    /// The decode **tail** for one (tile of the) head output.
    pub fn decode_tail(&self, head: &Tensor) -> Result<Tensor> {
        self.codec.decode_2d_tail(head)
    }

    /// **Bounded** RGBA decode for large outputs: global head once, tiled tail blended.
    pub fn decode_rgba_tiled(
        &self,
        latents: &Tensor,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.codec.decode_rgba_tiled(latents, cfg, cancel)
    }

    /// The denoiser-space → VAE-space affine: `z · std + mean` (per channel, NCHW).
    pub fn denormalize(&self, latents: &Tensor) -> Result<Tensor> {
        self.codec.denormalize(latents)
    }

    /// The VAE-space → denoiser-space affine: `(z − mean) / std` (per channel, NCHW).
    pub fn normalize(&self, latents: &Tensor) -> Result<Tensor> {
        self.codec.normalize(latents)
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

    /// Denoiser-space latent `[1, z_dim, h, w]` → RGB NCHW `[1, 3, 16h, 16w]` in `[-1, 1]`.
    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        LatentCodec::decode(&self.codec, latents)
    }

    /// Bounded decode: [`Self::decode_rgba_tiled`] over the denormalised latent, composited to RGB.
    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        self.require_encoder()?;
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        self.require_encoder()?;
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

impl LatentDecoder for QwenImage21Vae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    /// Denoiser-space latent `[1, z_dim, h, w]` → RGB NCHW `[1, 3, 16h, 16w]` in `[-1, 1]`
    /// (alpha composited over white; use [`Self::decode_rgba`] for the four-channel output).
    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        LatentCodec::decode(self, latents)
    }

    /// Bounded decode: [`Self::decode_rgba_tiled`] over the denormalised latent, composited to RGB.
    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}
