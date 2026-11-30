//! Shared backend latent codec contract and parametric autoencoder library (`ENG-10` / `COMP-2`).
//!
//! Each backend implements [`LatentCodec`] and [`AutoencoderKl2d`] once (`DEC-1(b)`), paired with
//! backend-neutral [`gen_core::TilingLaw`] and [`gen_core::LatentNormalization`] contracts (`MEM-1`)
//! so families supply declarations and hooks rather than forked encoder/decoder trees.

pub mod causal3d_kit;
pub mod kl2d;
pub mod pid_override;
pub mod singletons;
pub mod wan_causal3d;

use mlx_rs::Array;

pub use crate::decoder::{ensure_decoder_compatible, ensure_decoder_layout, LatentDecoder};
use crate::{CancelFlag, Error, Result};
pub use gen_core::latent::{
    LatentNormalization, LatentPatchLayout, LatentSpace, LatentTemporalLaw, SpatialCompression,
};
pub use gen_core::latent_codec::{
    AudioCodecDescriptor, AudioCodecKind, DecodeOverrideKind, DecodeOverrideSpec, DecodePlan,
    EncodePlan, SpatialTilingLaw, TemporalTilingLaw, TilingLaw, TilingQualityClass,
    AUDIO_BOUNDED_TILING_LAW, AUDIO_CODEC_TILING_LAW, DCAE_TILING_LAW,
    FLUX3_BATCHNORM_NORMALIZATION, H3_AUDIO_VAE_TILING_LAW, H3_IMAGE_TILING_LAW,
    H3_LEARNED_NORMALIZATION, H3_VIDEO_TILING_LAW, KL2D_16CH_TILING_LAW, KL2D_FLUX2_TILING_LAW,
    KL2D_FLUX3_TILING_LAW, KL2D_SDXL_TILING_LAW, LTX_AUDIO_VAE_TILING_LAW, LTX_DIFF_VAE_TILING_LAW,
    LTX_TILING_LAW, MOCHI_TILING_LAW, PID_DECODE_OVERRIDE_SPEC, PID_OVERRIDE_TILING_LAW,
    QWEN_IMAGE_2_1_TILING_LAW, QWEN_IMAGE_TILING_LAW, SCAIL2_TILING_LAW, SEEDVR2_TILING_LAW,
    SVD_TILING_LAW, WAN_VAE16_CAUSAL_TILING_LAW, WAN_VAE16_TILING_LAW, WAN_VAE22_TILING_LAW,
};
use gen_core::tiling::TilingConfig;
pub use kl2d::{
    conv_3x3_tiled_nhwc, norm_silu_conv_3x3_tiled_nhwc, upsample_tiled_nhwc, AutoencoderKl2d,
    Kl2dAttention, Kl2dAttentionOp, Kl2dComputeDtype, Kl2dConfig, Kl2dDecoder, Kl2dEncoder,
    Kl2dHooks, Kl2dKeyDialect, Kl2dMid, Kl2dOptionalLayer, Kl2dPointwiseOp, Kl2dResnet,
    Kl2dShortcutOp, Kl2dStage, NoopKl2dHooks,
};
pub use wan_causal3d::{
    load_selected_single_frame_decoder, production_wan22_weight_schema,
    validate_selected_single_frame_decoder, OwnedWanSingleFrameDecoder, Wan22VideoDecoder,
    WanCausal3d, WanCausal3dConfig, WanCausal3dKeyDialect, WanCausal3dVariant, WanChannelNormSpec,
    WanSingleFrameDecoder, WanTensorLayout, WanVideoDecoder,
};

/// Shared backend contract for generative latent codecs (`LatentCodec`, `ENG-10` / `COMP-2`).
///
/// Mirrors [`candle_gen::codecs::LatentCodec`] (`BACK-4`). Default tensor layout across this
/// trait boundary is NCHW `[B, C, H/s, W/s]` for latents and NCHW `[B, 3, H, W]` for RGB images,
/// matching [`LatentDecoder`]. Codecs also expose native NHWC fast paths where providers run
/// channels-last end-to-end.
pub trait LatentCodec {
    /// Latent space this codec encodes into and decodes from. `None` indicates an unadvertised /
    /// custom space (for example private test checkpoints or non-interchangeable spaces like FLUX.3).
    fn latent_space(&self) -> Option<&LatentSpace>;

    /// Latent normalization law declared by this codec.
    fn normalization(&self) -> Option<&LatentNormalization> {
        self.latent_space().map(|space| &space.normalization)
    }

    /// Tiling, halo, quality-class, and launch-bound law governing R2 execution (`MEM-1`, `MEM-4`).
    fn tiling_law(&self) -> &TilingLaw;

    /// Whether encoder weights are loaded (`encode` / `encode_tiled`).
    fn supports_encode(&self) -> bool {
        false
    }

    /// Pure R2 decode plan derived from [`Self::tiling_law`].
    fn plan_decode(
        &self,
        batch: usize,
        latent_frames: usize,
        latent_h: usize,
        latent_w: usize,
        tiling: Option<&TilingConfig>,
        overrides_supported: bool,
    ) -> Result<DecodePlan> {
        Ok(self.tiling_law().plan_decode(
            batch,
            latent_frames,
            latent_h,
            latent_w,
            tiling,
            overrides_supported,
        )?)
    }

    /// Pure R2 encode plan derived from [`Self::tiling_law`].
    fn plan_encode(
        &self,
        batch: usize,
        frames: usize,
        image_h: usize,
        image_w: usize,
        tiling: Option<&TilingConfig>,
    ) -> Result<EncodePlan> {
        Ok(self
            .tiling_law()
            .plan_encode(batch, frames, image_h, image_w, tiling)?)
    }

    /// Decode normalized sampler latents `[B, C, h, w]` to decoded RGB `[B, 3, H, W]`.
    fn decode(&self, latents: &Array) -> Result<Array>;

    /// Decode normalized sampler latents with explicit bounded R2 tiling and cancellation.
    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array>;

    /// Encode RGB `[B, 3, H, W]` into deterministic normalized sampler latents (posterior mean).
    fn encode(&self, _image: &Array) -> Result<Array> {
        Err(Error::Unsupported(
            "LatentCodec::encode is not supported on this codec".into(),
        ))
    }

    /// Encode RGB `[B, 3, H, W]` with bounded R2 tiling when supported by [`Self::tiling_law`].
    fn encode_tiled(
        &self,
        image: &Array,
        _tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        self.encode(image)
    }

    /// Decode through an explicit alternate [`LatentDecoder`] override (e.g. PiD) when provided,
    /// validating layout compatibility first, or run the native codec decode (inside `run`'s decode
    /// phase if provided).
    fn decode_with_override(
        &self,
        latents: &Array,
        tiling: Option<&TilingConfig>,
        decoder_override: Option<&dyn LatentDecoder>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        if let Some(ovr) = decoder_override {
            ensure_decoder_layout(self.latent_space(), ovr)?;
            return if let Some(cfg) = tiling {
                ovr.decode_tiled(latents, cfg, cancel)
            } else {
                ovr.decode_in_run(latents, run, cancel)
            };
        }
        match (run, tiling) {
            (Some(r), Some(cfg)) if !r.is_in_decode_phase() => {
                r.decode_phase(|| self.decode_tiled(latents, cfg, cancel))
            }
            (_, Some(cfg)) => self.decode_tiled(latents, cfg, cancel),
            (Some(r), None) if !r.is_in_decode_phase() => r.decode_phase(|| self.decode(latents)),
            (_, None) => self.decode(latents),
        }
    }
}
