//! Backend-neutral latent codec contracts, tiling laws, and bounded encode/decode plans.
//!
//! `L0` owns these pure geometry, quality-class, and normalization metadata definitions without
//! tensor dependencies. Backend media crates (`mlx-gen`, `candle-gen`) implement [`LatentCodec`]
//! over their array/tensor types using these laws and plans (`SW-6997` / `ENG-10`).

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::latent::LatentNormalization;
use crate::tiling::{TilePlan, TilingConfig, VaeTiling, MAX_WRITABLE_ELEMS};

/// Equivalence and numerical-fidelity classification for a bounded or tiled decode path.
///
/// Admission (`MEM-4` / `DEC-8`) uses this classification to decide whether a bounded execution
/// candidate remains within the family's certified equivalence class (`decode_quality.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TilingQualityClass {
    /// Pre-upsample attention/global head runs once on the full latent; every GroupNorm reduces
    /// the whole activation, and only 3x3 convolutions evaluate halo-expanded crops (`GlobalGroupNorm`).
    ExactGlobalNormHalo,
    /// Whole-tail crops are decoded independently with overlap and trapezoidally blended.
    LocalTileOverlapBlend,
    /// Single-pass activation graph with operation-level element-count launch chunking
    /// (for example FLUX.3's 4096^2 bounded launches retaining full-image GroupNorm stats).
    UntiledLaunchBounded,
    /// Only single-pass monolithic execution is defined.
    SinglePassOnly,
}

impl TilingQualityClass {
    /// Canonical lowercase key used in capability exports and diagnostics.
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::ExactGlobalNormHalo => "exact_global_norm_halo",
            Self::LocalTileOverlapBlend => "local_tile_overlap_blend",
            Self::UntiledLaunchBounded => "untiled_launch_bounded",
            Self::SinglePassOnly => "single_pass_only",
        }
    }
}

/// Decoder execution mechanism / override route associated with a latent codec declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeOverrideKind {
    /// Native VAE decoder (monolithic or tiled via the codec's [`TilingLaw`]).
    NativeCodec,
    /// Pixel-diffusion super-resolving decoder (`PidDecoder`).
    PiDPixelDiffusion,
    /// Alternate checkpoint VAE in a compatible latent space (e.g. Wan 2.1 VAE swap).
    AlternateVae,
    /// Native VAE using bounded operation-level launches without spatial crop tiling.
    OpLaunchBounded,
}

impl DecodeOverrideKind {
    /// Canonical lowercase key used in capability exports and diagnostics.
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::NativeCodec => "native_codec",
            Self::PiDPixelDiffusion => "pid_pixel_diffusion",
            Self::AlternateVae => "alternate_vae",
            Self::OpLaunchBounded => "op_launch_bounded",
        }
    }
}

/// Spatial tiling geometry and quality constraints for one codec family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SpatialTilingLaw {
    /// Whether spatial crop/halo tiling is supported cleanly by this codec.
    pub supported: bool,
    /// Spatial upsampling/downsampling factor between raw decoder latent and output pixels.
    pub spatial_scale: u16,
    /// Minimum supported output-pixel tile edge when spatial tiling is enabled.
    pub min_tile_px: u16,
    /// Maximum supported output-pixel tile edge when spatial tiling is enabled.
    pub max_tile_px: u16,
    /// Required spatial alignment granularity in output pixels (typically `spatial_scale`).
    pub tile_step_px: u16,
    /// Convolutional halo radius (in layer pixels) needed for exact halo tiling, or `0`.
    pub halo_px: u16,
    /// Minimum spatial overlap in output pixels for overlap-blended tilers (`0` for halo tiling).
    pub overlap_px: u16,
    /// Whether spatial GroupNorm statistics must remain global across the full activation.
    pub requires_global_group_norm: bool,
    /// Quality / mathematical equivalence class of bounded spatial execution.
    pub quality_class: TilingQualityClass,
}

/// Temporal tiling geometry for frame-compressed codecs (no-op for still-image codecs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TemporalTilingLaw {
    /// Whether temporal chunking is supported.
    pub supported: bool,
    /// Temporal compression factor (`1` for still images).
    pub temporal_scale: u16,
    /// Whether frame zero is handled under causal `(N-1)/t + 1` semantics.
    pub causal: bool,
    /// Minimum latent frames per temporal tile (`1` for non-temporal codecs).
    pub min_latent_frames: u16,
    /// Minimum temporal overlap in latent frames (`0` when unsupported).
    pub min_latent_overlap: u16,
    /// Quality / mathematical equivalence class for temporal chunking.
    pub quality_class: TilingQualityClass,
}

impl TemporalTilingLaw {
    /// Non-temporal (still-image or frame-independent) law.
    pub const fn none() -> Self {
        Self {
            supported: false,
            temporal_scale: 1,
            causal: false,
            min_latent_frames: 1,
            min_latent_overlap: 0,
            quality_class: TilingQualityClass::SinglePassOnly,
        }
    }

    /// Causal 3D video temporal law (ready for Wan/LTX/H3 codec registration).
    pub const fn causal(
        temporal_scale: u16,
        min_latent_frames: u16,
        min_latent_overlap: u16,
        quality_class: TilingQualityClass,
    ) -> Self {
        Self {
            supported: true,
            temporal_scale,
            causal: true,
            min_latent_frames,
            min_latent_overlap,
            quality_class,
        }
    }
}

/// Complete codec tiling law combining spatial, temporal, override, and launch-bound geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TilingLaw {
    /// Human-readable codec family identifier (e.g. `"kl2d_sdxl"`, `"kl2d_16ch"`).
    pub codec_family: &'static str,
    /// Spatial tiling law.
    pub spatial: SpatialTilingLaw,
    /// Temporal tiling law.
    pub temporal: TemporalTilingLaw,
    /// Native vs override decode posture.
    pub decode_override: DecodeOverrideKind,
    /// Widest full-resolution activation channel count used for writable-element planning.
    pub full_res_channels: u32,
    /// Maximum single-launch writable elements before op-level chunking or spatial tiling applies.
    pub max_writable_elements: u64,
}

impl TilingLaw {
    /// Standard 8x spatial KL-2D codec using global GroupNorm and halo 3x3 conv tiling.
    pub const fn kl2d_8x(codec_family: &'static str, full_res_channels: u32) -> Self {
        Self {
            codec_family,
            spatial: SpatialTilingLaw {
                supported: true,
                spatial_scale: 8,
                min_tile_px: 8,
                max_tile_px: 4096,
                tile_step_px: 8,
                halo_px: 1,
                overlap_px: 0,
                requires_global_group_norm: true,
                quality_class: TilingQualityClass::ExactGlobalNormHalo,
            },
            temporal: TemporalTilingLaw::none(),
            decode_override: DecodeOverrideKind::NativeCodec,
            full_res_channels,
            max_writable_elements: MAX_WRITABLE_ELEMS as u64,
        }
    }

    /// Full-image KL-2D codec bounded at operation level rather than cropped spatial tiles
    /// (used by FLUX.3 for up to 4096^2 output activations with exact full-image GroupNorm).
    pub const fn kl2d_op_bounded(
        codec_family: &'static str,
        full_res_channels: u32,
        max_writable_elements: u64,
    ) -> Self {
        Self {
            codec_family,
            spatial: SpatialTilingLaw {
                supported: false,
                spatial_scale: 8,
                min_tile_px: 0,
                max_tile_px: 0,
                tile_step_px: 0,
                halo_px: 0,
                overlap_px: 0,
                requires_global_group_norm: true,
                quality_class: TilingQualityClass::UntiledLaunchBounded,
            },
            temporal: TemporalTilingLaw::none(),
            decode_override: DecodeOverrideKind::OpLaunchBounded,
            full_res_channels,
            max_writable_elements,
        }
    }

    /// Spatial-temporal causal 3D codec law (for Wan / LTX / H3 integration).
    pub const fn causal_3d(
        codec_family: &'static str,
        spatial: SpatialTilingLaw,
        temporal: TemporalTilingLaw,
        full_res_channels: u32,
    ) -> Self {
        Self {
            codec_family,
            spatial,
            temporal,
            decode_override: DecodeOverrideKind::NativeCodec,
            full_res_channels,
            max_writable_elements: MAX_WRITABLE_ELEMS as u64,
        }
    }

    /// Convert to [`VaeTiling`] geometry when spatial or temporal tiling is supported.
    pub const fn to_vae_tiling(&self) -> Option<VaeTiling> {
        if !self.spatial.supported && !self.temporal.supported {
            return None;
        }
        Some(VaeTiling {
            spatial_scale: self.spatial.spatial_scale as i32,
            temporal_scale: self.temporal.temporal_scale as i32,
            causal_temporal: self.temporal.causal,
            full_res_channels: self.full_res_channels as i32,
        })
    }

    /// Whether this law exposes a bounded quality class usable for decode-quality admission (`MEM-4`).
    pub const fn supports_decode_quality_bound(&self) -> bool {
        matches!(
            self.spatial.quality_class,
            TilingQualityClass::ExactGlobalNormHalo
                | TilingQualityClass::LocalTileOverlapBlend
                | TilingQualityClass::UntiledLaunchBounded
        )
    }

    /// Validate a candidate `(quality_class, tile_px, overlap_px)` tuple against this law.
    pub fn check_quality_bound(
        &self,
        quality_class: TilingQualityClass,
        tile_px: u32,
        overlap_px: u32,
    ) -> Result<()> {
        if self.spatial.quality_class != quality_class {
            return Err(Error::Msg(format!(
                "{}: requested quality class '{}' does not match declared '{}'",
                self.codec_family,
                quality_class.as_key(),
                self.spatial.quality_class.as_key()
            )));
        }
        if !self.spatial.supported {
            return Ok(());
        }
        if tile_px == 0 || overlap_px >= tile_px {
            return Err(Error::Msg(format!(
                "{}: invalid decode tile geometry tile_px={tile_px}, overlap_px={overlap_px}",
                self.codec_family
            )));
        }
        if tile_px < u32::from(self.spatial.min_tile_px)
            || (self.spatial.max_tile_px > 0 && tile_px > u32::from(self.spatial.max_tile_px))
        {
            return Err(Error::Msg(format!(
                "{}: tile_px={tile_px} outside declared bounds [{}..={}]",
                self.codec_family, self.spatial.min_tile_px, self.spatial.max_tile_px
            )));
        }
        if matches!(quality_class, TilingQualityClass::LocalTileOverlapBlend)
            && overlap_px < u32::from(self.spatial.overlap_px)
        {
            return Err(Error::Msg(format!(
                "{}: overlap_px={overlap_px} below required minimum {}",
                self.codec_family, self.spatial.overlap_px
            )));
        }
        Ok(())
    }

    /// Plan one decode call from latent grid dimensions and an optional caller [`TilingConfig`].
    pub fn plan_decode(
        &self,
        batch: usize,
        latent_frames: usize,
        latent_h: usize,
        latent_w: usize,
        tiling: Option<&TilingConfig>,
        overrides_supported: bool,
    ) -> Result<DecodePlan> {
        if batch == 0 || latent_frames == 0 || latent_h == 0 || latent_w == 0 {
            return Err(Error::Msg(format!(
                "{}: decode shape must be positive, got [B={batch}, F={latent_frames}, H={latent_h}, W={latent_w}]",
                self.codec_family
            )));
        }
        let effective_override = if overrides_supported
            || !matches!(
                self.decode_override,
                DecodeOverrideKind::PiDPixelDiffusion | DecodeOverrideKind::AlternateVae
            ) {
            self.decode_override
        } else {
            DecodeOverrideKind::NativeCodec
        };
        if !self.spatial.supported && !self.temporal.supported {
            let out_h = latent_h.saturating_mul(self.spatial.spatial_scale.max(1) as usize);
            let out_w = latent_w.saturating_mul(self.spatial.spatial_scale.max(1) as usize);
            return Ok(DecodePlan {
                tiled: false,
                quality_class: self.spatial.quality_class,
                decode_override: effective_override,
                output_height: out_h,
                output_width: out_w,
                output_frames: latent_frames,
                tile_px: None,
                overlap_px: 0,
                halo_px: 0,
                tile_plan: None,
            });
        }

        let vae_tiling = self
            .to_vae_tiling()
            .expect("supported spatial or temporal tiling always produces VaeTiling");
        let latent_frames_i32 = i32::try_from(latent_frames).map_err(|_| {
            Error::Msg(format!(
                "{}: latent frame count {latent_frames} exceeds i32",
                self.codec_family
            ))
        })?;
        let latent_h_i32 = i32::try_from(latent_h).map_err(|_| {
            Error::Msg(format!(
                "{}: latent height {latent_h} exceeds i32",
                self.codec_family
            ))
        })?;
        let latent_w_i32 = i32::try_from(latent_w).map_err(|_| {
            Error::Msg(format!(
                "{}: latent width {latent_w} exceeds i32",
                self.codec_family
            ))
        })?;
        let requested_spatial = tiling.and_then(|cfg| cfg.spatial.as_ref());
        let needs_tiling = tiling.is_some_and(|cfg| {
            cfg.needs_tiling(vae_tiling, latent_frames_i32, latent_h_i32, latent_w_i32)
        });
        if !needs_tiling {
            let out_h = latent_h.saturating_mul(self.spatial.spatial_scale as usize);
            let out_w = latent_w.saturating_mul(self.spatial.spatial_scale as usize);
            let out_t = if self.temporal.causal {
                (latent_frames - 1) * self.temporal.temporal_scale as usize + 1
            } else {
                latent_frames * self.temporal.temporal_scale as usize
            };
            return Ok(DecodePlan {
                tiled: false,
                quality_class: self.spatial.quality_class,
                decode_override: effective_override,
                output_height: out_h,
                output_width: out_w,
                output_frames: out_t,
                tile_px: requested_spatial.map(|s| s.tile_px.max(0) as u32),
                overlap_px: requested_spatial.map_or(0, |s| s.overlap_px.max(0) as u32),
                halo_px: self.spatial.halo_px,
                tile_plan: None,
            });
        }

        let cfg = tiling.expect("needs_tiling implies Some(cfg)");
        let tile_plan = cfg.plan(vae_tiling, latent_frames_i32, latent_h_i32, latent_w_i32);
        Ok(DecodePlan {
            tiled: true,
            quality_class: self.spatial.quality_class,
            decode_override: effective_override,
            output_height: tile_plan.out_h.max(0) as usize,
            output_width: tile_plan.out_w.max(0) as usize,
            output_frames: tile_plan.out_f.max(0) as usize,
            tile_px: requested_spatial.map(|s| s.tile_px.max(0) as u32),
            overlap_px: requested_spatial.map_or(0, |s| s.overlap_px.max(0) as u32),
            halo_px: self.spatial.halo_px,
            tile_plan: Some(tile_plan),
        })
    }

    /// Plan one encode call from image/pixel dimensions and an optional caller [`TilingConfig`].
    pub fn plan_encode(
        &self,
        batch: usize,
        frames: usize,
        image_h: usize,
        image_w: usize,
        tiling: Option<&TilingConfig>,
    ) -> Result<EncodePlan> {
        let scale = self.spatial.spatial_scale.max(1) as usize;
        if batch == 0 || frames == 0 || image_h == 0 || image_w == 0 {
            return Err(Error::Msg(format!(
                "{}: encode shape must be positive, got [B={batch}, F={frames}, H={image_h}, W={image_w}]",
                self.codec_family
            )));
        }
        if !image_h.is_multiple_of(scale) || !image_w.is_multiple_of(scale) {
            return Err(Error::Msg(format!(
                "{}: encode image {image_h}x{image_w} must be a multiple of spatial scale {scale}",
                self.codec_family
            )));
        }
        let tile_px = tiling.and_then(|cfg| {
            cfg.spatial.as_ref().and_then(|sp| {
                if self.spatial.supported
                    && sp.tile_px > 0
                    && (image_h > sp.tile_px as usize || image_w > sp.tile_px as usize)
                {
                    Some(sp.tile_px as u32)
                } else {
                    None
                }
            })
        });
        Ok(EncodePlan {
            tiled: tile_px.is_some(),
            quality_class: self.spatial.quality_class,
            latent_height: image_h / scale,
            latent_width: image_w / scale,
            latent_frames: if self.temporal.causal {
                (frames - 1) / self.temporal.temporal_scale.max(1) as usize + 1
            } else {
                frames / self.temporal.temporal_scale.max(1) as usize
            },
            tile_px,
            halo_px: if tile_px.is_some() {
                self.spatial.halo_px
            } else {
                0
            },
        })
    }
}

/// Pure planned decode geometry returned by [`TilingLaw::plan_decode`].
#[derive(Clone, Debug, PartialEq)]
pub struct DecodePlan {
    pub tiled: bool,
    pub quality_class: TilingQualityClass,
    pub decode_override: DecodeOverrideKind,
    pub output_height: usize,
    pub output_width: usize,
    pub output_frames: usize,
    pub tile_px: Option<u32>,
    pub overlap_px: u32,
    pub halo_px: u16,
    pub tile_plan: Option<TilePlan>,
}

/// Pure planned encode geometry returned by [`TilingLaw::plan_encode`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EncodePlan {
    pub tiled: bool,
    pub quality_class: TilingQualityClass,
    pub latent_height: usize,
    pub latent_width: usize,
    pub latent_frames: usize,
    pub tile_px: Option<u32>,
    pub halo_px: u16,
}

/// Canonical tiling law for 4-channel SD/SDXL KL-2D VAEs (`sdxl`, `kolors`, `instantid`, `supra2`).
pub const KL2D_SDXL_TILING_LAW: TilingLaw = TilingLaw::kl2d_8x("kl2d_sdxl", 128);

/// Canonical tiling law for 16-channel KL-2D VAEs (`flux`, `z-image`, `sd3`, `chroma`, `pulid`).
pub const KL2D_16CH_TILING_LAW: TilingLaw = TilingLaw::kl2d_8x("kl2d_16ch", 128);

/// Canonical tiling law for FLUX.2 32-channel KL-2D VAEs (`flux2`, `ideogram`, `moss-image`).
/// Note that the decoder conv tree runs at 8x relative to the unpatchified 32-ch latent
/// (2x2 unpatchify maps 16x packed grids to 8x decoder latents).
pub const KL2D_FLUX2_TILING_LAW: TilingLaw = TilingLaw::kl2d_8x("kl2d_flux2", 128);

/// Canonical tiling law for FLUX.3's 8x KL-2D autoencoder (2x2 patchify + op-level launch bounds).
pub const KL2D_FLUX3_TILING_LAW: TilingLaw = TilingLaw::kl2d_op_bounded("kl2d_flux3", 256, 1 << 28);

/// Closed-world BatchNorm normalization identity for FLUX.3's packed autoencoder space.
pub const FLUX3_BATCHNORM_NORMALIZATION: LatentNormalization =
    LatentNormalization::LearnedPerChannel {
        identity: "flux3-batchnorm-v1",
    };

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl2d_tiling_laws_preserve_8x_vae_tiling_and_quality_bounds() {
        for law in [
            KL2D_SDXL_TILING_LAW,
            KL2D_16CH_TILING_LAW,
            KL2D_FLUX2_TILING_LAW,
        ] {
            let vae_tiling = law.to_vae_tiling().expect("kl2d has spatial tiling");
            assert_eq!(vae_tiling.spatial_scale, 8);
            assert_eq!(vae_tiling.temporal_scale, 1);
            assert!(!vae_tiling.causal_temporal);
            assert_eq!(vae_tiling.full_res_channels, 128);
            assert!(law.supports_decode_quality_bound());
            assert!(law
                .check_quality_bound(TilingQualityClass::ExactGlobalNormHalo, 512, 64)
                .is_ok());
            assert!(law
                .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 64)
                .is_err());

            let cfg = TilingConfig::spatial_only(512, 64);
            let dense_plan = law.plan_decode(1, 1, 64, 64, Some(&cfg), false).unwrap();
            assert!(!dense_plan.tiled);
            assert_eq!(
                (dense_plan.output_height, dense_plan.output_width),
                (512, 512)
            );

            let tiled_plan = law.plan_decode(1, 1, 128, 128, Some(&cfg), false).unwrap();
            assert!(tiled_plan.tiled);
            assert_eq!(
                (tiled_plan.output_height, tiled_plan.output_width),
                (1024, 1024)
            );
            assert!(tiled_plan.tile_plan.is_some());
        }
    }

    #[test]
    fn flux3_tiling_law_preserves_untiled_launch_bounded_contract() {
        let law = std::hint::black_box(KL2D_FLUX3_TILING_LAW);
        assert!(!law.spatial.supported);
        assert_eq!(
            law.spatial.quality_class,
            TilingQualityClass::UntiledLaunchBounded
        );
        assert_eq!(law.decode_override, DecodeOverrideKind::OpLaunchBounded);
        assert!(law.to_vae_tiling().is_none());
        let cfg = TilingConfig::spatial_only(512, 64);
        let plan = law.plan_decode(1, 1, 256, 256, Some(&cfg), false).unwrap();
        assert!(!plan.tiled);
        assert_eq!(plan.quality_class, TilingQualityClass::UntiledLaunchBounded);
        assert_eq!(plan.decode_override, DecodeOverrideKind::OpLaunchBounded);
    }

    #[test]
    fn encode_plan_validates_scale_and_switches_tiling_cleanly() {
        let cfg = TilingConfig::spatial_only(256, 0);
        let untiled = KL2D_SDXL_TILING_LAW
            .plan_encode(1, 1, 256, 256, Some(&cfg))
            .unwrap();
        assert!(!untiled.tiled);
        assert_eq!((untiled.latent_height, untiled.latent_width), (32, 32));

        let tiled = KL2D_16CH_TILING_LAW
            .plan_encode(1, 1, 512, 512, Some(&cfg))
            .unwrap();
        assert!(tiled.tiled);
        assert_eq!(tiled.tile_px, Some(256));
        assert_eq!(tiled.halo_px, 1);

        assert!(KL2D_SDXL_TILING_LAW
            .plan_encode(1, 1, 250, 256, Some(&cfg))
            .is_err());
    }
}
