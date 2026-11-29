//! VAE decoder assembly + `Vae` backed by shared [`mlx_gen::codecs::AutoencoderKl2d`] (`SW-6997`).

use mlx_rs::ops::{add, multiply};
use mlx_rs::Array;

#[cfg(test)]
use mlx_gen::codecs::kl2d::resolve_16ch_latent_space;
use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, AutoencoderKl2d, Kl2dConfig, Kl2dDecoder,
    Kl2dKeyDialect,
};
#[cfg(test)]
use mlx_gen::codecs::Kl2dHooks;
use mlx_gen::codecs::{LatentCodec, TilingLaw};
#[cfg(test)]
use mlx_gen::nn::conv2d;
use mlx_gen::tiling::TilingConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, LatentDecoder, Result};

use super::conv_layers::ConvLayerRef;
use super::encoder::{EncoderRef, VaeEncoderConfig};
use super::hooks::ZImageKl2dHooks;
use super::mid_block::UNetMidBlockRef;
use super::up_decoder_block::UpDecoderBlockRef;

/// The input-pixel tile edge of the bounded encode on iOS (sc-26433, as SDXL's): every
/// full-resolution encoder convolution works on at most this many pixels a side (plus its halo).
pub const IOS_ENCODE_TILE_PX: i32 = 256;

/// Per-up-block `(num_resnet_layers, add_upsample)`.
#[derive(Debug, Clone)]
pub struct VaeDecoderConfig {
    pub up_blocks: Vec<(usize, bool)>,
}

impl VaeDecoderConfig {
    /// The production Z-Image VAE decoder: 4 up-blocks of 3 resnets, upsampling on the first 3.
    pub fn default_z_image() -> Self {
        Self {
            up_blocks: vec![(3, true), (3, true), (3, true), (3, false)],
        }
    }
}

/// Borrowed view over the decoder inside `Vae`'s shared `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct DecoderRef<'a>(pub(crate) &'a Kl2dDecoder);

impl<'a> DecoderRef<'a> {
    pub fn forward(&self, latents_nchw: &Array) -> Result<Array> {
        let z = nchw_to_nhwc_tensor(latents_nchw)?;
        let out = self.0.forward(&z, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&out)
    }

    pub fn forward_pre_upsample(&self, latents_nchw: &Array) -> Result<Array> {
        let z = nchw_to_nhwc_tensor(latents_nchw)?;
        let head = self.0.head(&z, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&head)
    }

    pub fn forward_upsample_tail(&self, head_nchw: &Array) -> Result<Array> {
        let h = nchw_to_nhwc_tensor(head_nchw)?;
        let out = self.0.tail(&h, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&out)
    }

    pub fn forward_upsample_tail_tiled(
        &self,
        head_nchw: &Array,
        output_tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let h = nchw_to_nhwc_tensor(head_nchw)?;
        let out = self
            .0
            .tail_tiled(&h, output_tile_edge, cancel, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&out)
    }

    pub(crate) fn parts(
        &self,
    ) -> (
        ConvLayerRef<'a>,
        UNetMidBlockRef<'a>,
        Vec<UpDecoderBlockRef<'a>>,
        ConvLayerRef<'a>,
    ) {
        (
            ConvLayerRef(&self.0.conv_in),
            UNetMidBlockRef::new(&self.0.mid),
            self.0
                .up_blocks
                .iter()
                .map(UpDecoderBlockRef::new)
                .collect(),
            ConvLayerRef(&self.0.conv_out),
        )
    }

    #[cfg(test)]
    pub(crate) fn out_quantum(&self, h_nchw: &Array) -> Result<Array> {
        let hooks = ZImageKl2dHooks::default();
        let h = nchw_to_nhwc_tensor(h_nchw)?;
        let out = hooks.run_decode_out(&h, &self.0.conv_out.0, &mut || {
            let x = mlx_gen::nn::group_norm(
                &h,
                &self.0.norm_out.0,
                &self.0.norm_out.1,
                self.0.norm_groups,
                self.0.norm_eps,
            )?;
            conv2d(
                &mlx_gen::nn::silu(&x)?,
                &self.0.conv_out.0,
                Some(&self.0.conv_out.1),
                1,
                1,
            )
        })?;
        nhwc_to_nchw_tensor(&out)
    }
}

pub struct Decoder {
    inner: Kl2dDecoder,
}

impl Decoder {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &VaeDecoderConfig) -> Result<Self> {
        let kl_cfg = Kl2dConfig::z_image()
            .with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
                decoder_prefix: prefix.to_string(),
                encoder_prefix: String::new(),
            })
            .with_up_blocks(cfg.up_blocks.clone());
        Ok(Self {
            inner: AutoencoderKl2d::load_decoder_only(w, &kl_cfg)?,
        })
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits)
    }

    pub fn forward(&self, latents: &Array) -> Result<Array> {
        DecoderRef(&self.inner).forward(latents)
    }

    pub fn forward_pre_upsample(&self, latents: &Array) -> Result<Array> {
        DecoderRef(&self.inner).forward_pre_upsample(latents)
    }

    pub fn forward_upsample_tail(&self, head: &Array) -> Result<Array> {
        DecoderRef(&self.inner).forward_upsample_tail(head)
    }

    pub fn forward_upsample_tail_tiled(
        &self,
        head: &Array,
        output_tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        DecoderRef(&self.inner).forward_upsample_tail_tiled(head, output_tile_edge, cancel)
    }
}

/// The shared 16-ch AutoencoderKL VAE for Z-Image, FLUX.1, PuLID, Chroma, and SD3.5 (`SW-6997`).
pub struct Vae {
    codec: AutoencoderKl2d,
}

impl Vae {
    pub const SCALING_FACTOR: f32 = 0.3611;
    pub const SHIFT_FACTOR: f32 = 0.1159;

    pub fn from_weights(w: &Weights, prefix: &str, cfg: &VaeDecoderConfig) -> Result<Self> {
        Self::from_weights_with_factors(w, prefix, cfg, Self::SCALING_FACTOR, Self::SHIFT_FACTOR)
    }

    pub fn from_weights_with_factors(
        w: &Weights,
        prefix: &str,
        cfg: &VaeDecoderConfig,
        scaling_factor: f32,
        shift_factor: f32,
    ) -> Result<Self> {
        let kl_cfg = Kl2dConfig::kl2d_16ch("z_image", scaling_factor, shift_factor)
            .with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
                decoder_prefix: prefix.to_string(),
                encoder_prefix: String::new(),
            })
            .with_up_blocks(cfg.up_blocks.clone())
            .with_load_encoder(false);
        Ok(Self {
            codec: AutoencoderKl2d::from_weights(w, kl_cfg)?,
        })
    }

    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    pub fn scaling_factor(&self) -> f32 {
        self.codec.config().scaling_factor
    }

    pub fn shift_factor(&self) -> f32 {
        self.codec.config().shift_factor
    }

    /// Attach the img2img encoder loaded from `prefix`.
    pub fn with_encoder(
        mut self,
        w: &Weights,
        prefix: &str,
        cfg: &VaeEncoderConfig,
    ) -> Result<Self> {
        self.codec
            .attach_encoder(w, prefix, cfg.down_blocks.clone())?;
        Ok(self)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.codec.quantize(bits)
    }

    pub fn encode(&self, image: &Array) -> Result<Array> {
        if self.codec.encoder().is_none() {
            return Err(Error::Msg(
                "z_image VAE encoder not loaded (img2img unavailable)".into(),
            ));
        }
        let image4 = squeeze_singleton_frame(image)?;
        let (h, w) = (image4.shape()[2], image4.shape()[3]);
        if mlx_gen::ios_quantum::enabled() && (h > IOS_ENCODE_TILE_PX || w > IOS_ENCODE_TILE_PX) {
            return self.encode_tiled(&image4, IOS_ENCODE_TILE_PX, None);
        }
        self.codec
            .encode_mean_nchw(&image4, false, &ZImageKl2dHooks::for_encode_image(&image4))
    }

    pub(crate) fn encode_tiled(
        &self,
        image4: &Array,
        tile_px: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if self.codec.encoder().is_none() {
            return Err(Error::Msg(
                "z_image VAE encoder not loaded (img2img unavailable)".into(),
            ));
        }
        self.codec.encode_mean_nchw_tiled(
            image4,
            tile_px,
            cancel,
            false,
            &ZImageKl2dHooks::for_encode_image(image4),
        )
    }

    pub(crate) fn latent_mean_bytes(image4: &Array) -> u64 {
        let sh4 = image4.shape();
        3 * crate::quantum::tb(
            4,
            &[
                crate::quantum::u(sh4[0]),
                crate::quantum::u(crate::pipeline::LATENT_CHANNELS),
                crate::quantum::u(sh4[2] / 8),
                crate::quantum::u(sh4[3] / 8),
            ],
        )
    }

    #[cfg(test)]
    pub(crate) fn latent_mean(&self, h: Array) -> Result<Array> {
        if h.shape()[1] % 2 != 0 {
            return Err(Error::Msg(format!(
                "z-image vae encode: expected an even (2C: mean|logvar) channel count, got {}",
                h.shape()[1]
            )));
        }
        let c = h.shape()[1] / 2;
        let idx = Array::from_slice(&(0..c).collect::<Vec<i32>>(), &[c]);
        let mean = h.take_axis(&idx, 1)?;
        self.codec.normalize_affine(&mean)
    }

    /// `latents`: `(B, C, F, H, W)` (F squeezed) or `(B, C, H, W)` → image `(B, 3, 1, H·8, W·8)`.
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        let latents4 = squeeze_singleton_frame(latents)?;
        let decoded = self
            .codec
            .decode_nchw(&latents4, &ZImageKl2dHooks::default())?;
        restore_singleton_frame(&decoded)
    }

    pub fn decode_pre_upsample(&self, latents: &Array) -> Result<Array> {
        let latents4 = squeeze_singleton_frame(latents)?;
        let decoder = self
            .codec
            .decoder()
            .ok_or_else(|| Error::Msg("z_image VAE decoder not loaded".into()))?;
        let z_nchw = add(
            &multiply(
                &latents4,
                Array::from_slice(&[1.0 / self.scaling_factor()], &[1]),
            )?,
            Array::from_slice(&[self.shift_factor()], &[1]),
        )?;
        let z = nchw_to_nhwc_tensor(&z_nchw)?;
        let head = decoder.head(&z, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&head)
    }

    pub(crate) fn denorm_bytes(elements: u64) -> u64 {
        2 * crate::quantum::tb(4, &[elements])
    }

    #[cfg(test)]
    pub(crate) fn decode_in_quantum(&self, latents4: &Array) -> Result<Array> {
        let decoder = self
            .codec
            .decoder()
            .ok_or_else(|| Error::Msg("z_image VAE decoder not loaded".into()))?;
        let hooks = ZImageKl2dHooks::default();
        let z_nchw = add(
            &multiply(
                latents4,
                Array::from_slice(&[1.0 / self.scaling_factor()], &[1]),
            )?,
            Array::from_slice(&[self.shift_factor()], &[1]),
        )?;
        let z = nchw_to_nhwc_tensor(&z_nchw)?;
        let out = hooks.run_decode_in(&z, &decoder.conv_in.0, &mut || {
            conv2d(&z, &decoder.conv_in.0, Some(&decoder.conv_in.1), 1, 1)
        })?;
        nhwc_to_nchw_tensor(&out)
    }

    pub fn decode_tiled(
        &self,
        latents: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let latents4 = squeeze_singleton_frame(latents)?;
        let decoded =
            self.codec
                .decode_nchw_tiled(&latents4, cfg, cancel, &ZImageKl2dHooks::default())?;
        restore_singleton_frame(&decoded)
    }

    pub(crate) fn encoder(&self) -> Option<EncoderRef<'_>> {
        self.codec.encoder().map(EncoderRef)
    }

    pub fn decoder(&self) -> DecoderRef<'_> {
        DecoderRef(self.codec.decoder().expect("z-image decoder loaded"))
    }
}

fn squeeze_singleton_frame(x: &Array) -> Result<Array> {
    let sh = x.shape();
    if sh.len() == 5 {
        Ok(x.reshape(&[sh[0], sh[1], sh[3], sh[4]])?)
    } else {
        Ok(x.clone())
    }
}

fn restore_singleton_frame(x4: &Array) -> Result<Array> {
    let d = x4.shape();
    Ok(x4.reshape(&[d[0], d[1], 1, d[2], d[3]])?)
}

#[cfg(test)]
fn latent_space_for_factors(
    scaling_factor: f32,
    shift_factor: f32,
) -> Option<&'static mlx_gen::gen_core::LatentSpace> {
    resolve_16ch_latent_space(scaling_factor, shift_factor)
}

impl LatentCodec for Vae {
    fn latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
        self.codec.latent_space()
    }

    fn normalization(&self) -> Option<&mlx_gen::codecs::LatentNormalization> {
        self.codec.normalization()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        let latents4 = squeeze_singleton_frame(latents)?;
        self.codec
            .decode_nchw(&latents4, &ZImageKl2dHooks::default())
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let latents4 = squeeze_singleton_frame(latents)?;
        self.codec
            .decode_nchw_tiled(&latents4, tiling, cancel, &ZImageKl2dHooks::default())
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        Vae::encode(self, image)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let image4 = squeeze_singleton_frame(image)?;
        let tile_px = tiling
            .spatial
            .as_ref()
            .map_or(IOS_ENCODE_TILE_PX, |s| s.tile_px);
        Vae::encode_tiled(self, &image4, tile_px, cancel)
    }
}

impl LatentDecoder for Vae {
    fn input_latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
        self.codec.latent_space()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        Vae::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        Vae::decode_tiled(self, latents, tiling, cancel)
    }
}

#[cfg(test)]
mod latent_contract_tests {
    use super::*;

    #[test]
    fn shared_vae_reports_the_contract_for_its_actual_factors() {
        assert_eq!(
            latent_space_for_factors(Vae::SCALING_FACTOR, Vae::SHIFT_FACTOR),
            Some(&mlx_gen::gen_core::FLUX1_LATENT_SPACE)
        );

        let (sd3_scale, sd3_shift) = mlx_gen::gen_core::SD3_LATENT_SPACE
            .normalization
            .affine_values()
            .expect("SD3 uses affine normalization");
        assert_eq!(
            latent_space_for_factors(sd3_scale, sd3_shift),
            Some(&mlx_gen::gen_core::SD3_LATENT_SPACE)
        );
        assert!(
            mlx_gen::gen_core::latent_spaces_compatible(
                Some(&mlx_gen::gen_core::SD3_LATENT_SPACE),
                latent_space_for_factors(sd3_scale, sd3_shift),
            ),
            "SD3's denoiser output must be accepted by its native shared VAE"
        );
        assert!(
            !mlx_gen::gen_core::latent_spaces_compatible(
                Some(&mlx_gen::gen_core::FLUX1_LATENT_SPACE),
                latent_space_for_factors(sd3_scale, sd3_shift),
            ),
            "the SD3-normalized VAE must not accept Flux1/Z-Image latents"
        );
        assert_eq!(latent_space_for_factors(1.0, 0.0), None);
    }
}
