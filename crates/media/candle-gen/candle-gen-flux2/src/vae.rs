//! The FLUX.2 **AutoencoderKL-Flux2** — delegates to shared
//! [`candle_gen::codecs::AutoencoderKl2d`] (`SW-6997` / `ENG-10`) behind [`LatentCodec`] and
//! [`LatentDecoder`], while preserving FLUX.2's decoder-geometry config/validator, Ideogram's
//! raw-latent seam, and NCHW 2×2 patchify/BatchNorm helpers.

use candle_gen::candle_core::{DType, Error as CoreError, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::{
    bn_denormalize_nchw, patchify_nchw_c_first, unpatchify_nchw_c_first, AutoencoderKl2d,
    Kl2dConfig, LatentCodec, NoopKl2dHooks, TilingLaw,
};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::LatentDecoder;

const GN_GROUPS: usize = 32;
/// Default channel width of each encoder/decoder stage. Public so providers can inspect default geometry.
pub const BLOCK_OUT: [usize; 4] = [128, 256, 512, 512];
/// Latent channels this autoencoder produces and consumes.
pub const LATENT_CHANNELS: usize = 32;

fn to_core_error(e: candle_gen::CandleError) -> CoreError {
    match e {
        candle_gen::CandleError::Candle(inner) => inner,
        other => CoreError::Msg(other.to_string()),
    }
}

/// Decoder widths in encoder stage order (the decoder visits them in reverse).
/// The encoder remains the standard FLUX.2 `[128, 256, 512, 512]` architecture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flux2VaeDecoderConfig {
    pub block_out_channels: [usize; 4],
}

impl Default for Flux2VaeDecoderConfig {
    fn default() -> Self {
        Self {
            block_out_channels: BLOCK_OUT,
        }
    }
}

impl Flux2VaeDecoderConfig {
    /// Four stages retain FLUX.2's 8× spatial scale. Every width must support 32-group norm.
    pub fn validate(&self) -> Result<()> {
        if self
            .block_out_channels
            .iter()
            .any(|&width| width == 0 || !width.is_multiple_of(GN_GROUPS))
        {
            return Err(CoreError::Msg(
                "FLUX.2 decoder widths must be positive multiples of 32".into(),
            ));
        }
        Ok(())
    }
}

/// The FLUX.2 VAE: backed by shared [`AutoencoderKl2d`] (`SW-6997`), preserving decoded-output
/// constructors, raw unpatchified Ideogram seams, and BatchNorm stats accessors.
pub struct Flux2Vae {
    codec: AutoencoderKl2d,
}

impl Flux2Vae {
    /// Actual loaded frozen tensors, shallow handles only; callers stream bounded host chunks.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn frozen_training_tensors(&self) -> Vec<Tensor> {
        self.codec.frozen_tensors()
    }

    /// Build a **decode-only** VAE from a `vae/` VarBuilder (diffusers AutoencoderKLFlux2 keys, f32) —
    /// the txt2img path (no `encoder.*` / `quant_conv` loaded).
    pub fn new(vb: VarBuilder) -> Result<Self> {
        Self::build(vb, false, &Flux2VaeDecoderConfig::default())
    }

    /// Build the VAE **with the encoder** (training latents / img2img). Additionally loads `encoder.*`
    /// and `quant_conv`, enabling [`Self::encode`] / [`Self::encode_packed`].
    pub fn new_with_encoder(vb: VarBuilder) -> Result<Self> {
        Self::build(vb, true, &Flux2VaeDecoderConfig::default())
    }

    /// Build a decode-only VAE with explicit decoder widths, independent of the encoder.
    pub fn new_with_decoder_config(vb: VarBuilder, config: &Flux2VaeDecoderConfig) -> Result<Self> {
        Self::build(vb, false, config)
    }

    /// Build the standard encoder together with an independently configured decoder.
    pub fn new_with_encoder_and_decoder_config(
        vb: VarBuilder,
        config: &Flux2VaeDecoderConfig,
    ) -> Result<Self> {
        Self::build(vb, true, config)
    }

    /// Full-topology synthetic fixtures only. Not a request/model capability or a runtime profile.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn from_fixture_widths(
        vb: VarBuilder,
        encoder_widths: [usize; 4],
        decoder: &Flux2VaeDecoderConfig,
    ) -> Result<Self> {
        Self::build_profile(vb, true, decoder, encoder_widths)
    }

    fn build(vb: VarBuilder, with_encoder: bool, config: &Flux2VaeDecoderConfig) -> Result<Self> {
        Self::build_profile(vb, with_encoder, config, BLOCK_OUT)
    }

    // Private geometry seam for the independent source encoder oracle. Public constructors
    // retain the frozen standard encoder widths, independently of decoder configuration.
    #[cfg(test)]
    fn build_with_encoder_channels(
        vb: VarBuilder,
        with_encoder: bool,
        config: &Flux2VaeDecoderConfig,
        encoder_channels: &[usize; 4],
    ) -> Result<Self> {
        Self::build_profile(vb, with_encoder, config, *encoder_channels)
    }

    fn build_profile(
        vb: VarBuilder,
        with_encoder: bool,
        config: &Flux2VaeDecoderConfig,
        encoder_widths: [usize; 4],
    ) -> Result<Self> {
        Flux2VaeDecoderConfig {
            block_out_channels: encoder_widths,
        }
        .validate()?;
        config.validate()?;
        let kl_cfg = Kl2dConfig::flux2(with_encoder, config.block_out_channels)
            .with_encoder_block_out_channels(Some(encoder_widths.to_vec()));
        let codec = AutoencoderKl2d::from_var_builder(&vb, kl_cfg).map_err(to_core_error)?;
        Ok(Self { codec })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Recover the **raw 32-channel VAE latent** `[B, 32, 2h, 2w]` from packed transformer latents
    /// `[B, 128, h, w]` (NCHW), using this VAE's own bn stats.
    pub fn raw_latent_from_packed(&self, packed: &Tensor) -> Result<Tensor> {
        self.codec
            .raw_latent_from_packed_nchw(packed)
            .map_err(to_core_error)
    }

    /// Decode packed transformer latents `[B, 128, lat_h, lat_w]` (NCHW) → RGB image `[B, 3, H, W]`
    /// in `[-1, 1]`.
    pub fn decode_packed(&self, packed: &Tensor) -> Result<Tensor> {
        self.codec
            .decode_nchw(packed, &NoopKl2dHooks)
            .map_err(to_core_error)
    }

    /// Decode packed transformer latents with bounded R2 spatial tiling (`GlobalGroupNorm` + halo 3×3).
    pub fn decode_packed_tiled(
        &self,
        packed: &Tensor,
        tile_edge: u32,
        overlap: u32,
    ) -> Result<Tensor> {
        let cfg = TilingConfig::spatial_only(tile_edge as i32, overlap as i32);
        self.codec
            .decode_nchw_tiled(packed, &cfg, None, &NoopKl2dHooks)
            .map_err(to_core_error)
    }

    /// Encode an RGB image `[B, 3, H, W]` (NCHW, ~`[-1, 1]`) into `(mean, logvar)` over the 32-ch
    /// unpatchified latent (`logvar` clamped to `[-30, 20]`). Requires encoder weights.
    pub fn encode_dist(&self, image: &Tensor) -> Result<(Tensor, Tensor)> {
        self.codec
            .encode_dist_unpacked_nchw(image, &NoopKl2dHooks)
            .map_err(to_core_error)
    }

    /// Encode an image to the unpatchified posterior **mean** latent `[B, 32, H/8, W/8]`.
    pub fn encode(&self, image: &Tensor) -> Result<Tensor> {
        self.codec
            .encode_mean_unpacked_nchw(image, &NoopKl2dHooks)
            .map_err(to_core_error)
    }

    /// Encode an image into the **packed, bn-normalized** transformer latent grid `[B, 128, H/16, W/16]`.
    pub fn encode_packed(&self, image: &Tensor) -> Result<Tensor> {
        self.codec
            .encode_mean_nchw(image, &NoopKl2dHooks)
            .map_err(to_core_error)
    }

    /// The packed-space BatchNorm stats `(std, mean)`, each `[1, 128, 1, 1]`.
    pub fn bn_stats(&self) -> (&Tensor, &Tensor) {
        self.codec
            .bn_stats()
            .expect("Flux2Vae loaded bn_mean/bn_std")
    }

    /// Decode an already-unpatchified 32-ch latent `[B, 32, H/8, W/8]` (NCHW) → RGB `[B, 3, H, W]`
    /// without BN de-normalize or 128→32 unpatchify (used by Ideogram's `(ph, pw, c)` channel order).
    pub fn decode_latent(&self, latent: &Tensor) -> Result<Tensor> {
        self.codec
            .decode_unpacked_nchw(latent, &NoopKl2dHooks)
            .map_err(to_core_error)
    }

    /// Bounded R2 decode of an already-unpatchified raw 32-ch latent (`GlobalGroupNorm` + halo 3×3).
    pub fn decode_latent_tiled(
        &self,
        latent: &Tensor,
        tile_edge: u32,
        overlap: u32,
    ) -> Result<Tensor> {
        let cfg = TilingConfig::spatial_only(tile_edge as i32, overlap as i32);
        self.codec
            .decode_unpacked_nchw_tiled(latent, &cfg, None, &NoopKl2dHooks)
            .map_err(to_core_error)
    }
}

impl LatentCodec for Flux2Vae {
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
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Tensor) -> candle_gen::Result<Tensor> {
        LatentCodec::encode(&self.codec, image)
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

impl LatentDecoder for Flux2Vae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> candle_gen::Result<Tensor> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }
}

/// Recover the **raw 32-channel VAE latent** `[B, 32, 2h, 2w]` from packed transformer latents
/// `[B, 128, h, w]` (NCHW) and a pair of bn stats: de-normalize (`x·std + mean`, broadcast over
/// `[1, 128, 1, 1]`) then 2×2 unpatchify.
pub fn raw_latent_from_packed(
    packed: &Tensor,
    bn_std: &Tensor,
    bn_mean: &Tensor,
) -> Result<Tensor> {
    let f32_packed = packed.to_dtype(DType::F32)?;
    let denorm = bn_denormalize_nchw(&f32_packed, bn_std, bn_mean).map_err(to_core_error)?;
    unpatchify_nchw_c_first(&denorm).map_err(to_core_error)
}

#[cfg(test)]
fn unpatchify(x: &Tensor) -> Result<Tensor> {
    unpatchify_nchw_c_first(x).map_err(to_core_error)
}

/// 2×2 patchify (NCHW): `[B, 32, 2h, 2w] → [B, 128, h, w]`, the exact inverse of `unpatchify`.
pub fn patchify(x: &Tensor) -> Result<Tensor> {
    patchify_nchw_c_first(x).map_err(to_core_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    #[test]
    fn decoder_config_validates_defaults_and_rejects_invalid_widths() {
        assert_eq!(
            Flux2VaeDecoderConfig::default().block_out_channels,
            BLOCK_OUT
        );
        Flux2VaeDecoderConfig {
            block_out_channels: [96, 192, 384, 384],
        }
        .validate()
        .unwrap();
        for widths in [[0, 32, 32, 32], [16, 32, 32, 32]] {
            assert!(Flux2VaeDecoderConfig {
                block_out_channels: widths
            }
            .validate()
            .is_err());
        }
    }

    /// The 2×2 unpatchify channel/spatial order matches the fork's `c·4 + ph·2 + pw` pinning.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn decoder_config_supports_asymmetric_widths_and_preserves_defaults() {
        assert_eq!(
            Flux2VaeDecoderConfig::default().block_out_channels,
            BLOCK_OUT
        );
        Flux2VaeDecoderConfig {
            block_out_channels: [96, 192, 384, 384],
        }
        .validate()
        .unwrap();
        for widths in [[0, 32, 32, 32], [16, 32, 32, 32]] {
            assert!(Flux2VaeDecoderConfig {
                block_out_channels: widths
            }
            .validate()
            .is_err());
        }
        let config = Flux2VaeDecoderConfig {
            block_out_channels: [32, 64, 96, 96],
        };
        let vae =
            Flux2Vae::new_with_decoder_config(VarBuilder::zeros(DType::F32, &Device::Cpu), &config)
                .unwrap();
        assert!(!vae.supports_encode());
        let packed = Tensor::zeros((1, 128, 1, 1), DType::F32, &Device::Cpu).unwrap();
        let image = vae.decode_packed(&packed).unwrap();
        assert_eq!(image.dims(), &[1, 3, 16, 16]);
    }

    #[test]
    fn decoder_config_rejects_checkpoint_width_mismatch() {
        use std::collections::HashMap;
        let mut tensors = HashMap::new();
        for (key, shape) in [
            ("bn.running_mean", vec![128]),
            ("bn.running_var", vec![128]),
            ("post_quant_conv.weight", vec![32, 32, 1, 1]),
            ("post_quant_conv.bias", vec![32]),
            ("decoder.conv_in.weight", vec![512, 32, 3, 3]),
            ("decoder.conv_in.bias", vec![512]),
        ] {
            tensors.insert(
                key.into(),
                Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let config = Flux2VaeDecoderConfig {
            block_out_channels: [96, 192, 384, 384],
        };
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        let error = Flux2Vae::new_with_decoder_config(vb, &config)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("decoder.conv_in.weight"), "{error}");
        assert!(error.contains("384") && error.contains("512"), "{error}");
    }

    #[test]
    fn unpatchify_channel_spatial_order() {
        // Build [1, 8, 1, 1] where channel value = c*4+ph*2+pw for c4=2.
        let data: Vec<f32> = (0..8).map(|x| x as f32).collect();
        let x = Tensor::from_vec(data, (1, 8, 1, 1), &Device::Cpu).unwrap();
        let out = unpatchify(&x).unwrap(); // [1, 2, 2, 2]
        assert_eq!(out.dims(), &[1, 2, 2, 2]);
        let v = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // out[0, c, ph, pw] == c*4 + ph*2 + pw. Flattened over (c, ph, pw) row-major:
        // c=0: (0,0)=0,(0,1)=1,(1,0)=2,(1,1)=3 ; c=1: 4,5,6,7
        assert_eq!(v, vec![0., 1., 2., 3., 4., 5., 6., 7.]);
    }

    /// `patchify` is the exact left/right inverse of `unpatchify` (the encode/decode pack round-trip).
    #[test]
    fn patchify_inverts_unpatchify() {
        // Random [1, 32, 4, 4] latent → patchify → unpatchify should recover it bit-for-bit.
        let n = 32 * 4 * 4;
        let data: Vec<f32> = (0..n).map(|x| (x as f32) * 0.5 - 7.0).collect();
        let z = Tensor::from_vec(data.clone(), (1, 32, 4, 4), &Device::Cpu).unwrap();
        let packed = patchify(&z).unwrap();
        assert_eq!(packed.dims(), &[1, 128, 2, 2]);
        let back = unpatchify(&packed).unwrap();
        assert_eq!(back.dims(), &[1, 32, 4, 4]);
        assert_eq!(back.flatten_all().unwrap().to_vec1::<f32>().unwrap(), data);
    }
}

#[cfg(test)]
mod moss_edit_encoder_tests;
