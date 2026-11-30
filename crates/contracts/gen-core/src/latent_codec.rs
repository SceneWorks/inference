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
    /// Spatial upsampling/downsampling factor between contract latents and output pixels.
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
    const fn kl2d_halo_scaled(
        codec_family: &'static str,
        spatial_scale: u16,
        full_res_channels: u32,
    ) -> Self {
        Self {
            codec_family,
            spatial: SpatialTilingLaw {
                supported: true,
                spatial_scale,
                min_tile_px: spatial_scale,
                max_tile_px: 4096,
                tile_step_px: spatial_scale,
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

    const fn kl2d_op_bounded_scaled(
        codec_family: &'static str,
        spatial_scale: u16,
        full_res_channels: u32,
        max_writable_elements: u64,
    ) -> Self {
        Self {
            codec_family,
            spatial: SpatialTilingLaw {
                supported: false,
                spatial_scale,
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

    /// Standard 8x spatial KL-2D codec using global GroupNorm and halo 3x3 conv tiling.
    pub const fn kl2d_8x(codec_family: &'static str, full_res_channels: u32) -> Self {
        Self::kl2d_halo_scaled(codec_family, 8, full_res_channels)
    }

    /// Packed 16x spatial KL-2D codec (2x2 spatial packing over an 8x conv tower) using
    /// global GroupNorm and halo 3x3 conv tiling.
    pub const fn kl2d_packed_16x(codec_family: &'static str, full_res_channels: u32) -> Self {
        Self::kl2d_halo_scaled(codec_family, 16, full_res_channels)
    }

    /// Full-image 8x KL-2D codec bounded at operation level rather than cropped spatial tiles.
    pub const fn kl2d_op_bounded(
        codec_family: &'static str,
        full_res_channels: u32,
        max_writable_elements: u64,
    ) -> Self {
        Self::kl2d_op_bounded_scaled(codec_family, 8, full_res_channels, max_writable_elements)
    }

    /// Full-image 16x packed KL-2D codec bounded at operation level rather than cropped spatial tiles
    /// (used by FLUX.3 for up to 4096^2 output activations with exact full-image GroupNorm).
    pub const fn kl2d_op_bounded_16x(
        codec_family: &'static str,
        full_res_channels: u32,
        max_writable_elements: u64,
    ) -> Self {
        Self::kl2d_op_bounded_scaled(codec_family, 16, full_res_channels, max_writable_elements)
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
        if self.spatial.tile_step_px > 0
            && !tile_px.is_multiple_of(u32::from(self.spatial.tile_step_px))
        {
            return Err(Error::Msg(format!(
                "{}: tile_px={tile_px} must be a multiple of tile_step_px={}",
                self.codec_family, self.spatial.tile_step_px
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
        let effective_tiling = tiling.map(|cfg| TilingConfig {
            spatial: if self.spatial.supported {
                cfg.spatial
            } else {
                None
            },
            temporal: if self.temporal.supported {
                cfg.temporal
            } else {
                None
            },
        });
        let requested_spatial = effective_tiling
            .as_ref()
            .and_then(|cfg| cfg.spatial.as_ref());
        let needs_tiling = effective_tiling.as_ref().is_some_and(|cfg| {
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
                halo_px: if self.spatial.supported {
                    self.spatial.halo_px
                } else {
                    0
                },
                tile_plan: None,
            });
        }

        let cfg = effective_tiling
            .as_ref()
            .expect("needs_tiling implies Some(cfg)");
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
            halo_px: if self.spatial.supported {
                self.spatial.halo_px
            } else {
                0
            },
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

/// Canonical tiling law for 2x2-packed FLUX.2 32-channel KL-2D VAEs (`flux2`, `ideogram`, `moss-image`).
/// Packed contract latents have 16x pixel stride (`2x2` spatial packing over the 8x decoder conv tower).
pub const KL2D_FLUX2_TILING_LAW: TilingLaw = TilingLaw::kl2d_packed_16x("kl2d_flux2", 128);

/// Canonical tiling law for FLUX.3's 2x2-packed 8x KL-2D autoencoder (16x packed grid + op-level launch bounds).
pub const KL2D_FLUX3_TILING_LAW: TilingLaw =
    TilingLaw::kl2d_op_bounded_16x("kl2d_flux3", 256, 1 << 28);

/// Closed-world BatchNorm normalization identity for FLUX.3's packed autoencoder space.
pub const FLUX3_BATCHNORM_NORMALIZATION: LatentNormalization =
    LatentNormalization::LearnedPerChannel {
        identity: "flux3-batchnorm-v1",
    };

impl TemporalTilingLaw {
    /// Non-causal 3D / frame-preserving video or 1D audio temporal law (`SW-6999`).
    pub const fn non_causal(
        temporal_scale: u16,
        min_latent_frames: u16,
        min_latent_overlap: u16,
        quality_class: TilingQualityClass,
    ) -> Self {
        Self {
            supported: true,
            temporal_scale,
            causal: false,
            min_latent_frames,
            min_latent_overlap,
            quality_class,
        }
    }
}

impl TilingLaw {
    /// Construct a custom `TilingLaw` with an explicit [`DecodeOverrideKind`] (`SW-6999`).
    pub const fn with_override(
        codec_family: &'static str,
        spatial: SpatialTilingLaw,
        temporal: TemporalTilingLaw,
        decode_override: DecodeOverrideKind,
        full_res_channels: u32,
    ) -> Self {
        Self {
            codec_family,
            spatial,
            temporal,
            decode_override,
            full_res_channels,
            max_writable_elements: MAX_WRITABLE_ELEMS as u64,
        }
    }

    /// 1D audio waveform/spectrogram codec law with no spatial grid (`SW-6999`).
    pub const fn audio_1d(
        codec_family: &'static str,
        temporal_scale: u16,
        min_latent_frames: u16,
        min_latent_overlap: u16,
        causal: bool,
        quality_class: TilingQualityClass,
    ) -> Self {
        let temporal = if matches!(quality_class, TilingQualityClass::SinglePassOnly)
            && !causal
            && temporal_scale <= 1
            && min_latent_overlap == 0
        {
            TemporalTilingLaw::none()
        } else if causal {
            TemporalTilingLaw::causal(
                temporal_scale,
                min_latent_frames,
                min_latent_overlap,
                quality_class,
            )
        } else {
            TemporalTilingLaw::non_causal(
                temporal_scale,
                min_latent_frames,
                min_latent_overlap,
                quality_class,
            )
        };
        Self {
            codec_family,
            spatial: SpatialTilingLaw {
                supported: false,
                spatial_scale: 1,
                min_tile_px: 0,
                max_tile_px: 0,
                tile_step_px: 0,
                halo_px: 0,
                overlap_px: 0,
                requires_global_group_norm: false,
                quality_class,
            },
            temporal,
            decode_override: DecodeOverrideKind::NativeCodec,
            full_res_channels: 1,
            max_writable_elements: MAX_WRITABLE_ELEMS as u64,
        }
    }
}

/// Pure domain specification for a super-resolving / override decoder such as PiD (`SW-6999`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DecodeOverrideSpec {
    pub override_kind: DecodeOverrideKind,
    pub tile_align_px: u32,
    pub min_tile_edge_px: u32,
    pub max_tile_edge_px: u32,
    pub default_overlap_px: u32,
    pub preferred_tile_edge_px: u32,
    pub requires_render_run_s10: bool,
}

impl DecodeOverrideSpec {
    /// Whether `edge_px` lies on the legal override tile ladder.
    pub const fn is_tile_edge_candidate(&self, edge_px: u32) -> bool {
        edge_px >= self.min_tile_edge_px
            && edge_px <= self.max_tile_edge_px
            && self.tile_align_px > 0
            && edge_px % self.tile_align_px == 0
    }

    /// Whether a provider's native decode tile edges remain strictly disjoint from this override's domain.
    pub fn is_disjoint_from_native_edges(&self, native_edges: &[u32]) -> bool {
        !native_edges
            .iter()
            .any(|&edge| self.is_tile_edge_candidate(edge))
    }
}

/// Canonical PiD super-resolving pixel-diffusion S10 override specification (`SW-6999`, `sc-15775`).
pub const PID_DECODE_OVERRIDE_SPEC: DecodeOverrideSpec = DecodeOverrideSpec {
    override_kind: DecodeOverrideKind::PiDPixelDiffusion,
    tile_align_px: 512,
    min_tile_edge_px: 1024,
    max_tile_edge_px: 4096,
    default_overlap_px: 256,
    preferred_tile_edge_px: 2048,
    requires_render_run_s10: true,
};

/// LTX-2.x convolutional causal-3D VAE tiling law (`x32` spatial, `x8` causal temporal, `full_res_channels=8`).
/// Matches [`VaeTiling::LTX`]. Note the budgeted temporal selector floors at
/// [`crate::tiling::MIN_TEMPORAL_TILE_LATENT_FRAMES`] (`8`, e.g. `64/16`), while explicit LTX causal
/// tiling also clears `(24, 8)` (`3` latent frames, `1` overlap).
pub const LTX_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "ltx_causal3d",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 32,
        min_tile_px: 192,
        max_tile_px: 4096,
        tile_step_px: 32,
        halo_px: 0,
        overlap_px: 64,
        requires_global_group_norm: false,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::causal(
        8,
        crate::tiling::MIN_TEMPORAL_TILE_LATENT_FRAMES as u16,
        1,
        TilingQualityClass::LocalTileOverlapBlend,
    ),
    8,
);

/// LTX-2.5 diffusion decoder (`CausalDiffusionVAE` / `NaDiffusionDecoder`) tiling law.
/// R2 `BoundedDecode` stays disabled when `supports_diffusion_decoder == true`; tiling uses stage-4/5 halos.
pub const LTX_DIFF_VAE_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "ltx_diff_vae",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 32,
        min_tile_px: 192,
        max_tile_px: 4096,
        tile_step_px: 32,
        halo_px: 0,
        overlap_px: 32,
        requires_global_group_norm: false,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::causal(8, 2, 1, TilingQualityClass::LocalTileOverlapBlend),
    8,
);

/// LTX-2.x causal audio VAE (`x4` temporal, single-pass before BigVGAN vocoder).
pub const LTX_AUDIO_VAE_TILING_LAW: TilingLaw = TilingLaw::audio_1d(
    "ltx_audio_vae",
    4,
    1,
    0,
    true,
    TilingQualityClass::SinglePassOnly,
);

/// MiniMax-H3 video ViT VAE tiling law: fixed `256/64` spatial tiling ON by default (`M5`) + 17-frame temporal overlap.
pub const H3_VIDEO_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "minimax_h3_video_vit",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 16,
        min_tile_px: 256,
        max_tile_px: 256,
        tile_step_px: 16,
        halo_px: 0,
        overlap_px: 64,
        requires_global_group_norm: false,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::causal(4, 5, 1, TilingQualityClass::LocalTileOverlapBlend),
    24,
);

/// MiniMax-H3-Image ViT VAE tiling law: fixed `256/64` spatial tiling ON by default.
pub const H3_IMAGE_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "minimax_h3_image_vit",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 16,
        min_tile_px: 256,
        max_tile_px: 256,
        tile_step_px: 16,
        halo_px: 0,
        overlap_px: 64,
        requires_global_group_norm: false,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::none(),
    24,
);

/// MiniMax-H3 DAC/BigVGAN audio VAE tiling law (32 kHz / 40 Hz = 800 samples per latent frame).
pub const H3_AUDIO_VAE_TILING_LAW: TilingLaw = TilingLaw::audio_1d(
    "minimax_h3_audio_dac_bigvgan",
    800,
    1,
    0,
    false,
    TilingQualityClass::SinglePassOnly,
);

/// Learned 24-channel per-channel latent normalization identity for MiniMax-H3 video & image VAEs.
pub const H3_LEARNED_NORMALIZATION: LatentNormalization = LatentNormalization::LearnedPerChannel {
    identity: "minimax-h3-per-channel-v1",
};

/// Mochi 1 AsymmVAE tiling law: attention-free causal temporal chunking via [`FrameCache3d`], no spatial split.
pub const MOCHI_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "mochi_asymm_causal3d",
    SpatialTilingLaw {
        supported: false,
        spatial_scale: 8,
        min_tile_px: 0,
        max_tile_px: 0,
        tile_step_px: 0,
        halo_px: 0,
        overlap_px: 0,
        requires_global_group_norm: false,
        quality_class: TilingQualityClass::ExactGlobalNormHalo,
    },
    TemporalTilingLaw::causal(6, 1, 0, TilingQualityClass::ExactGlobalNormHalo),
    128,
);

/// SeedVR2 3D causal VAE tiling law (`x8` spatial capped at safe 1536 px single-pass edge, `x4` causal temporal).
pub const SEEDVR2_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "seedvr2_causal3d",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 8,
        min_tile_px: 256,
        max_tile_px: 1536,
        tile_step_px: 16,
        halo_px: 0,
        overlap_px: 64,
        requires_global_group_norm: true,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::causal(4, 2, 1, TilingQualityClass::LocalTileOverlapBlend),
    128,
);

/// Stable Video Diffusion temporal VAE tiling law (`x8` spatial, non-causal `1x` frame axis, `256` ch).
pub const SVD_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "svd_temporal_vae",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 8,
        min_tile_px: 256,
        max_tile_px: 4096,
        tile_step_px: 8,
        halo_px: 0,
        overlap_px: 128,
        requires_global_group_norm: true,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::non_causal(1, 1, 0, TilingQualityClass::ExactGlobalNormHalo),
    256,
);

/// SANA DC-AE f32c32 singleton tiling law: whole global-linear-attention head + tiled attention-free Res tail.
pub const DCAE_TILING_LAW: TilingLaw = TilingLaw::causal_3d(
    "sana_dc_ae",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 32,
        min_tile_px: 192,
        max_tile_px: 4096,
        tile_step_px: 32,
        halo_px: 0,
        overlap_px: 48,
        requires_global_group_norm: true,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::none(),
    128,
);

/// PiD super-resolving pixel-diffusion S10 override tiling law (`1024..=4096` step `512`, overlap `256`).
pub const PID_OVERRIDE_TILING_LAW: TilingLaw = TilingLaw::with_override(
    "pid_pixel_diffusion_s10",
    SpatialTilingLaw {
        supported: true,
        spatial_scale: 32,
        min_tile_px: 1024,
        max_tile_px: 4096,
        tile_step_px: 512,
        halo_px: 0,
        overlap_px: 256,
        requires_global_group_norm: true,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::none(),
    DecodeOverrideKind::PiDPixelDiffusion,
    256,
);

/// Default single-pass tiling law for monolithic 1D audio codecs and vocoders.
pub const AUDIO_CODEC_TILING_LAW: TilingLaw = TilingLaw::audio_1d(
    "audio_codec_single_pass",
    1,
    1,
    0,
    false,
    TilingQualityClass::SinglePassOnly,
);

/// Exact-receptive-field halo chunking law for bounded 1D audio codecs (e.g. YuE2 Oobleck, YuE xcodec).
pub const AUDIO_BOUNDED_TILING_LAW: TilingLaw = TilingLaw::audio_1d(
    "audio_codec_bounded_halo",
    1,
    1,
    16,
    false,
    TilingQualityClass::ExactGlobalNormHalo,
);

/// Classification of audio latent codecs and neural vocoders behind [`AudioCodecDescriptor`] (`SW-6999`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioCodecKind {
    OobleckVae,
    DacContinuous,
    BigVganVocoder,
    DacBigVgan,
    MelVaeBigVgan,
    Causal2dAudioVae,
    SameTransformerAe,
    HiftVocoder,
    IstftNetVocoder,
    XyTokenizer,
    MossAudioTokenizer,
    XcodecVocos,
}

/// Weights-free static metadata descriptor for one audio codec / vocoder implementation (`SW-6999`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct AudioCodecDescriptor {
    pub codec_id: &'static str,
    pub kind: AudioCodecKind,
    pub sample_rate_hz: u32,
    pub output_channels: u16,
    pub latent_channels: u16,
    pub hop_length: u32,
    pub causal: bool,
    #[serde(skip)]
    pub tiling_law: &'static TilingLaw,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl2d_tiling_laws_preserve_8x_vae_tiling_and_quality_bounds() {
        for law in [KL2D_SDXL_TILING_LAW, KL2D_16CH_TILING_LAW] {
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
    fn packed_16x_tiling_laws_plan_encode_decode_at_packed_stride() {
        assert_eq!(KL2D_FLUX2_TILING_LAW.spatial.spatial_scale, 16);
        assert_eq!(KL2D_FLUX2_TILING_LAW.spatial.min_tile_px, 16);
        assert_eq!(KL2D_FLUX2_TILING_LAW.spatial.tile_step_px, 16);
        let flux2_vae = KL2D_FLUX2_TILING_LAW
            .to_vae_tiling()
            .expect("flux2 has spatial tiling");
        assert_eq!(flux2_vae.spatial_scale, 16);
        assert_eq!(flux2_vae.full_res_channels, 128);

        let cfg = TilingConfig::spatial_only(512, 64);
        let dense = KL2D_FLUX2_TILING_LAW
            .plan_decode(1, 1, 32, 32, Some(&cfg), false)
            .unwrap();
        assert!(!dense.tiled);
        assert_eq!((dense.output_height, dense.output_width), (512, 512));

        let tiled = KL2D_FLUX2_TILING_LAW
            .plan_decode(1, 1, 64, 64, Some(&cfg), false)
            .unwrap();
        assert!(tiled.tiled);
        assert_eq!((tiled.output_height, tiled.output_width), (1024, 1024));
        assert!(tiled.tile_plan.is_some());

        let enc_flux2 = KL2D_FLUX2_TILING_LAW
            .plan_encode(1, 1, 1024, 1024, None)
            .unwrap();
        assert_eq!((enc_flux2.latent_height, enc_flux2.latent_width), (64, 64));

        assert_eq!(KL2D_FLUX3_TILING_LAW.spatial.spatial_scale, 16);
        let dec_flux3 = KL2D_FLUX3_TILING_LAW
            .plan_decode(1, 1, 64, 64, Some(&cfg), false)
            .unwrap();
        assert!(!dec_flux3.tiled);
        assert_eq!(
            (dec_flux3.output_height, dec_flux3.output_width),
            (1024, 1024)
        );
        let enc_flux3 = KL2D_FLUX3_TILING_LAW
            .plan_encode(1, 1, 1024, 1024, None)
            .unwrap();
        assert_eq!((enc_flux3.latent_height, enc_flux3.latent_width), (64, 64));
    }

    #[test]
    fn flux3_tiling_law_preserves_untiled_launch_bounded_contract() {
        let law = std::hint::black_box(KL2D_FLUX3_TILING_LAW);
        assert!(!law.spatial.supported);
        assert_eq!(law.spatial.spatial_scale, 16);
        assert_eq!(
            law.spatial.quality_class,
            TilingQualityClass::UntiledLaunchBounded
        );
        assert_eq!(law.decode_override, DecodeOverrideKind::OpLaunchBounded);
        assert!(law.to_vae_tiling().is_none());
        let cfg = TilingConfig::spatial_only(512, 64);
        let plan = law.plan_decode(1, 1, 256, 256, Some(&cfg), false).unwrap();
        assert!(!plan.tiled);
        assert_eq!((plan.output_height, plan.output_width), (4096, 4096));
        assert_eq!(plan.quality_class, TilingQualityClass::UntiledLaunchBounded);
        assert_eq!(plan.decode_override, DecodeOverrideKind::OpLaunchBounded);
    }

    #[test]
    fn check_quality_bound_rejects_misaligned_tile_step_px() {
        assert!(KL2D_SDXL_TILING_LAW
            .check_quality_bound(TilingQualityClass::ExactGlobalNormHalo, 256, 0)
            .is_ok());
        let err_8x = KL2D_SDXL_TILING_LAW
            .check_quality_bound(TilingQualityClass::ExactGlobalNormHalo, 259, 0)
            .unwrap_err()
            .to_string();
        assert!(err_8x.contains("tile_step_px=8"), "{err_8x}");

        assert!(KL2D_FLUX2_TILING_LAW
            .check_quality_bound(TilingQualityClass::ExactGlobalNormHalo, 512, 64)
            .is_ok());
        let err_16x = KL2D_FLUX2_TILING_LAW
            .check_quality_bound(TilingQualityClass::ExactGlobalNormHalo, 520, 64)
            .unwrap_err()
            .to_string();
        assert!(err_16x.contains("tile_step_px=16"), "{err_16x}");
    }

    #[test]
    fn plan_decode_masks_unsupported_spatial_and_temporal_axes() {
        // KL-2D has temporal.supported == false: caller temporal config must never trigger
        // tiling or split tile_plan.t.
        let temporal_only = TilingConfig::temporal_only(16, 4);
        let kl2d_untiled = KL2D_SDXL_TILING_LAW
            .plan_decode(1, 128, 32, 32, Some(&temporal_only), false)
            .unwrap();
        assert!(!kl2d_untiled.tiled);
        assert!(kl2d_untiled.tile_plan.is_none());

        let preset = TilingConfig::default_preset();
        let kl2d_spatial_only = KL2D_SDXL_TILING_LAW
            .plan_decode(1, 128, 128, 128, Some(&preset), false)
            .unwrap();
        assert!(kl2d_spatial_only.tiled);
        let tp = kl2d_spatial_only.tile_plan.expect("spatial tiling active");
        assert_eq!(tp.t.len(), 1);
        assert!(tp.h.len() > 1 && tp.w.len() > 1);

        // Temporal-only 3D law has spatial.supported == false: caller spatial config must
        // stay masked off even when latent spatial dimensions exceed preset tile_px.
        let temporal_only_law = TilingLaw::causal_3d(
            "causal_3d_temporal_only",
            SpatialTilingLaw {
                supported: false,
                spatial_scale: 8,
                min_tile_px: 0,
                max_tile_px: 0,
                tile_step_px: 0,
                halo_px: 0,
                overlap_px: 0,
                requires_global_group_norm: false,
                quality_class: TilingQualityClass::LocalTileOverlapBlend,
            },
            TemporalTilingLaw::causal(4, 2, 1, TilingQualityClass::LocalTileOverlapBlend),
            64,
        );
        let dense_temporal = temporal_only_law
            .plan_decode(1, 4, 128, 128, Some(&preset), false)
            .unwrap();
        assert!(!dense_temporal.tiled);
        assert_eq!(dense_temporal.tile_px, None);
        assert_eq!(dense_temporal.overlap_px, 0);
        assert!(dense_temporal.tile_plan.is_none());

        let split_temporal = temporal_only_law
            .plan_decode(1, 32, 128, 128, Some(&preset), false)
            .unwrap();
        assert!(split_temporal.tiled);
        assert_eq!(split_temporal.tile_px, None);
        assert_eq!(split_temporal.overlap_px, 0);
        let tp3d = split_temporal.tile_plan.expect("temporal tiling active");
        assert!(tp3d.t.len() > 1);
        assert_eq!((tp3d.h.len(), tp3d.w.len()), (1, 1));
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

    #[test]
    fn sw6999_causal3d_singleton_and_override_tiling_laws_match_family_contracts() {
        assert_eq!(LTX_TILING_LAW.to_vae_tiling(), Some(VaeTiling::LTX));
        assert_eq!(
            i32::from(LTX_TILING_LAW.temporal.min_latent_frames),
            crate::tiling::MIN_TEMPORAL_TILE_LATENT_FRAMES
        );
        assert!(LTX_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 64)
            .is_ok());

        let ltx_diff_vae = LTX_DIFF_VAE_TILING_LAW
            .to_vae_tiling()
            .expect("diff_vae tiling law");
        assert_eq!(ltx_diff_vae.spatial_scale, 32);
        assert_eq!(ltx_diff_vae.temporal_scale, 8);
        assert!(ltx_diff_vae.causal_temporal);

        let svd_vae = SVD_TILING_LAW.to_vae_tiling().expect("svd tiling law");
        assert_eq!(svd_vae.spatial_scale, 8);
        assert_eq!(svd_vae.temporal_scale, 1);
        assert!(!svd_vae.causal_temporal);
        assert_eq!(svd_vae.full_res_channels, 256);
        assert_eq!(svd_vae.writable_frame_cap(576, 1024), 14);

        let mochi_plan = MOCHI_TILING_LAW
            .plan_decode(1, 24, 60, 106, Some(&TilingConfig::default_preset()), false)
            .unwrap();
        assert!(mochi_plan.tiled);
        let mochi_tp = mochi_plan.tile_plan.unwrap();
        assert_eq!((mochi_tp.h.len(), mochi_tp.w.len()), (1, 1));
        assert!(mochi_tp.t.len() > 1);

        assert!(H3_VIDEO_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 256, 64)
            .is_ok());
        assert!(H3_VIDEO_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 64)
            .is_err());
        assert!(!H3_IMAGE_TILING_LAW.temporal.supported);
        assert_eq!(H3_IMAGE_TILING_LAW.spatial.spatial_scale, 16);

        assert_eq!(SEEDVR2_TILING_LAW.spatial.max_tile_px, 1536);
        assert!(SEEDVR2_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 64)
            .is_ok());

        assert!(DCAE_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 192, 48)
            .is_ok());
        assert!(DCAE_TILING_LAW.spatial.requires_global_group_norm);

        assert_eq!(
            PID_OVERRIDE_TILING_LAW.decode_override,
            DecodeOverrideKind::PiDPixelDiffusion
        );
        assert!(PID_DECODE_OVERRIDE_SPEC.is_tile_edge_candidate(2048));
        assert!(!PID_DECODE_OVERRIDE_SPEC.is_tile_edge_candidate(768));
        assert!(PID_DECODE_OVERRIDE_SPEC.is_disjoint_from_native_edges(&[768, 640, 512, 192]));
        assert!(!PID_DECODE_OVERRIDE_SPEC.is_disjoint_from_native_edges(&[2048, 768]));

        let pid_plan = PID_OVERRIDE_TILING_LAW
            .plan_decode(1, 1, 128, 128, None, true)
            .unwrap();
        assert_eq!(
            pid_plan.decode_override,
            DecodeOverrideKind::PiDPixelDiffusion
        );
        let fallback_plan = PID_OVERRIDE_TILING_LAW
            .plan_decode(1, 1, 128, 128, None, false)
            .unwrap();
        assert_eq!(
            fallback_plan.decode_override,
            DecodeOverrideKind::NativeCodec
        );

        assert!(!AUDIO_CODEC_TILING_LAW.supports_decode_quality_bound());
        assert!(AUDIO_BOUNDED_TILING_LAW.supports_decode_quality_bound());
        assert_eq!(AUDIO_BOUNDED_TILING_LAW.temporal.min_latent_overlap, 16);
        assert_eq!(H3_AUDIO_VAE_TILING_LAW.temporal.temporal_scale, 800);
        assert_eq!(LTX_AUDIO_VAE_TILING_LAW.temporal.temporal_scale, 4);
    }
}
