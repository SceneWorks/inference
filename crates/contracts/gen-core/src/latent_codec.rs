//! Backend-neutral latent codec contracts, tiling laws, and bounded encode/decode plans.
//!
//! `L0` owns these pure geometry, quality-class, and normalization metadata definitions without
//! tensor dependencies. Backend media crates (`mlx-gen`, `candle-gen`) implement `LatentCodec`
//! over their array/tensor types using these laws and plans (`SW-6997` / `ENG-10`).

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::latent::LatentNormalization;
use crate::tiling::{
    trapezoidal_mask, AxisTile, SpatialTiling, TemporalTiling, TilePlan, TilingConfig, VaeTiling,
    MAX_WRITABLE_ELEMS,
};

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

impl SpatialTilingLaw {
    /// Clamp caller spatial tiling parameters against `[min_tile_px, max_tile_px]`,
    /// `tile_step_px`, and `overlap_px` floor.
    pub fn clamp_tiling(&self, sc: SpatialTiling) -> SpatialTiling {
        let min_px = i32::from(self.min_tile_px).max(1);
        let max_px = if self.max_tile_px > 0 {
            i32::from(self.max_tile_px).max(min_px)
        } else {
            i32::MAX
        };
        let mut tile_px = sc.tile_px.clamp(min_px, max_px);
        let step = i32::from(self.tile_step_px);
        if step > 0 {
            tile_px = ((tile_px / step) * step).max(min_px);
        }
        let overlap_floor = i32::from(self.overlap_px);
        let overlap_px = if self.min_tile_px == self.max_tile_px && overlap_floor > 0 {
            overlap_floor
        } else {
            sc.overlap_px.max(overlap_floor)
        }
        .clamp(0, tile_px.saturating_sub(1));
        SpatialTiling {
            tile_px,
            overlap_px,
        }
    }
}

/// Frame-count / token-count law for a temporal codec (`SW-6999`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalFrameMapping {
    /// Uniform scale mapping: `out = f * temporal_scale` (non-causal) or
    /// `out = (f - 1) * temporal_scale + 1` (causal).
    Uniform,
    /// Piecewise-periodic clip-chunked mapping with tail token drop (MiniMax-H3 video VAE):
    /// `T == 1` maps `1 <-> 1`; multi-frame clips encode `ceil(F / clip_frames) * clip_tokens -
    /// token_drop` and decode cyclically `(first_token_frames, temporal_scale, ...)` per period
    /// (`5n + 2 <-> 17n + 5` for `clip_frames=17, token_drop=3, temporal_scale=4`).
    PiecewisePeriodic { clip_frames: u16, token_drop: u16 },
}

/// Temporal tiling geometry for frame-compressed codecs (no-op for still-image codecs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TemporalTilingLaw {
    /// Whether temporal chunking is supported.
    pub supported: bool,
    /// Temporal compression factor (`1` for still images).
    pub temporal_scale: u16,
    /// Whether frame zero is handled under causal `(N-1)/t + 1` semantics on decode.
    pub causal: bool,
    /// Whether encode uses causal `(frames - 1) / t + 1` semantics independently of decode
    /// causality (`causal`).
    pub encode_causal: bool,
    /// Minimum latent frames per temporal tile (`1` for non-temporal codecs).
    pub min_latent_frames: u16,
    /// Minimum temporal overlap in latent frames (`0` when unsupported).
    pub min_latent_overlap: u16,
    /// Quality / mathematical equivalence class for temporal chunking.
    pub quality_class: TilingQualityClass,
    /// Frame/token count mapping between decoded frames and latent temporal tokens.
    pub frame_mapping: TemporalFrameMapping,
}

impl TemporalTilingLaw {
    /// Non-temporal (still-image or frame-independent) law.
    pub const fn none() -> Self {
        Self {
            supported: false,
            temporal_scale: 1,
            causal: false,
            encode_causal: false,
            min_latent_frames: 1,
            min_latent_overlap: 0,
            quality_class: TilingQualityClass::SinglePassOnly,
            frame_mapping: TemporalFrameMapping::Uniform,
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
            encode_causal: true,
            min_latent_frames,
            min_latent_overlap,
            quality_class,
            frame_mapping: TemporalFrameMapping::Uniform,
        }
    }

    /// Piecewise-periodic causal temporal law (e.g. MiniMax-H3 `17n + 5 <-> 5n + 2` lattice).
    pub const fn piecewise_periodic(
        temporal_scale: u16,
        clip_frames: u16,
        token_drop: u16,
        min_latent_frames: u16,
        min_latent_overlap: u16,
        quality_class: TilingQualityClass,
    ) -> Self {
        Self {
            supported: true,
            temporal_scale,
            causal: true,
            encode_causal: true,
            min_latent_frames,
            min_latent_overlap,
            quality_class,
            frame_mapping: TemporalFrameMapping::PiecewisePeriodic {
                clip_frames,
                token_drop,
            },
        }
    }

    /// Decoded output frames for `latent_frames` temporal latent tokens.
    pub fn output_frames(&self, latent_frames: usize) -> usize {
        let scale = self.temporal_scale.max(1) as usize;
        match self.frame_mapping {
            TemporalFrameMapping::Uniform => {
                if self.causal {
                    latent_frames.saturating_sub(1).saturating_mul(scale) + 1
                } else {
                    latent_frames.saturating_mul(scale)
                }
            }
            TemporalFrameMapping::PiecewisePeriodic { clip_frames, .. } => {
                if latent_frames == 0 {
                    return 0;
                }
                let clip = (clip_frames as usize).max(1);
                let tokens_per_clip = clip.div_ceil(scale);
                let first_token_frames = match clip % scale {
                    0 => scale,
                    rem => rem,
                };
                let full_clips = latent_frames / tokens_per_clip;
                let rem_tokens = latent_frames % tokens_per_clip;
                let tail_frames = if rem_tokens == 0 {
                    0
                } else {
                    first_token_frames + (rem_tokens - 1) * scale
                };
                full_clips * clip + tail_frames
            }
        }
    }

    /// Encoded latent temporal tokens for `frames` input frames.
    pub fn latent_frames(&self, frames: usize) -> usize {
        let scale = self.temporal_scale.max(1) as usize;
        match self.frame_mapping {
            TemporalFrameMapping::Uniform => {
                if self.encode_causal {
                    frames.saturating_sub(1) / scale + 1
                } else {
                    frames / scale
                }
            }
            TemporalFrameMapping::PiecewisePeriodic {
                clip_frames,
                token_drop,
            } => {
                if frames <= 1 {
                    return frames;
                }
                let clip = (clip_frames as usize).max(1);
                let tokens_per_clip = clip.div_ceil(scale);
                let clips = frames.div_ceil(clip);
                (clips * tokens_per_clip).saturating_sub(token_drop as usize)
            }
        }
    }

    fn piecewise_tile_geometry(&self, tc: TemporalTiling) -> (i32, i32, i32) {
        let scale = i32::from(self.temporal_scale.max(1));
        let period = match self.frame_mapping {
            TemporalFrameMapping::PiecewisePeriodic { clip_frames, .. } => {
                (usize::from(clip_frames.max(1)).div_ceil(scale as usize)) as i32
            }
            TemporalFrameMapping::Uniform => 1,
        };
        let min_overlap = i32::from(self.min_latent_overlap).max(1);
        let min_tile = i32::from(self.min_latent_frames).max(period);
        let min_stride =
            ((min_overlap as usize + 1).div_ceil(period as usize) as i32).max(1) * period;
        let desired_overlap = (tc.overlap_frames / scale).max(min_overlap);
        let desired_tile = (tc.tile_frames / scale).max(min_tile + desired_overlap);
        let stride = ((desired_tile - desired_overlap).max(min_stride) / period).max(1) * period;
        let overlap = desired_overlap.min(stride.saturating_sub(1)).max(1);
        (stride + overlap, overlap, stride)
    }

    fn needs_tiling(&self, latent_frames: i32, tc: TemporalTiling) -> bool {
        if !self.supported {
            return false;
        }
        match self.frame_mapping {
            TemporalFrameMapping::Uniform => {
                latent_frames > tc.tile_frames / i32::from(self.temporal_scale.max(1))
            }
            TemporalFrameMapping::PiecewisePeriodic { .. } => {
                let (tile_tokens, _, _) = self.piecewise_tile_geometry(tc);
                latent_frames > tile_tokens
            }
        }
    }

    fn piecewise_temporal_tiles(
        &self,
        latent_frames: i32,
        out_f: i32,
        tc: Option<TemporalTiling>,
    ) -> Vec<AxisTile> {
        let Some(tc) = tc else {
            return vec![AxisTile {
                start: 0,
                end: latent_frames,
                out_start: 0,
                out_stop: out_f,
                mask: vec![1.0f32; out_f.max(1) as usize],
            }];
        };
        let (tile_tokens, overlap, stride) = self.piecewise_tile_geometry(tc);
        if latent_frames <= tile_tokens {
            return vec![AxisTile {
                start: 0,
                end: latent_frames,
                out_start: 0,
                out_stop: out_f,
                mask: vec![1.0f32; out_f.max(1) as usize],
            }];
        }
        let amount = ((latent_frames - overlap) as usize).div_ceil(stride as usize) as i32;
        let overlap_frames = self.output_frames(overlap as usize) as i32;
        (0..amount)
            .map(|i| {
                let start = i * stride;
                let end = if i + 1 == amount {
                    latent_frames
                } else {
                    start + tile_tokens
                };
                let out_start = self.output_frames(start as usize) as i32;
                let out_stop = self.output_frames(end as usize) as i32;
                let left = if i == 0 { 0 } else { overlap_frames };
                let right = if i + 1 == amount { 0 } else { overlap_frames };
                let mask = trapezoidal_mask(out_stop - out_start, left, right, true);
                AxisTile {
                    start,
                    end,
                    out_start,
                    out_stop,
                    mask,
                }
            })
            .collect()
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

    /// Canonical R2 quality qualification for a spatial tile selection against this `TilingLaw`
    /// (`MEM-4` / `DEC-8`).
    ///
    /// Returns [`Error::Unsupported`] on:
    /// - codecs whose [`TilingQualityClass`] is `SinglePassOnly` or that do not support spatial R2 tiling,
    /// - missing `tile_px` or `overlap_px`,
    /// - values outside `published_edges` or `published_overlaps` (when non-empty),
    /// - values failing [`Self::check_quality_bound`] (`min_tile_px..=max_tile_px`, `tile_step_px`, overlap floor).
    pub fn qualify_r2_decode_tiling(
        &self,
        published_edges: &[u32],
        published_overlaps: &[u32],
        tile_px: Option<u32>,
        overlap_px: Option<u32>,
    ) -> Result<(u32, u32)> {
        if !self.supports_decode_quality_bound() || !self.spatial.supported {
            return Err(Error::Unsupported(format!(
                "{}: codec does not support R2 spatial tiled decode (quality_class={}, spatial_supported={})",
                self.codec_family,
                self.spatial.quality_class.as_key(),
                self.spatial.supported
            )));
        }
        let tile_px = tile_px.ok_or_else(|| {
            Error::Unsupported(format!(
                "{}: R2 bounded decode requires a tile edge",
                self.codec_family
            ))
        })?;
        let overlap_px = overlap_px.ok_or_else(|| {
            Error::Unsupported(format!(
                "{}: R2 bounded decode requires a tile overlap",
                self.codec_family
            ))
        })?;
        if !published_edges.is_empty() && !published_edges.contains(&tile_px) {
            return Err(Error::Unsupported(format!(
                "{}: decode tile edge {tile_px} is outside published domain {published_edges:?}",
                self.codec_family
            )));
        }
        if !published_overlaps.is_empty() && !published_overlaps.contains(&overlap_px) {
            return Err(Error::Unsupported(format!(
                "{}: decode overlap {overlap_px} is outside published overlaps {published_overlaps:?}",
                self.codec_family
            )));
        }
        self.check_quality_bound(self.spatial.quality_class, tile_px, overlap_px)
            .map_err(|err| Error::Unsupported(err.to_string()))?;
        Ok((tile_px, overlap_px))
    }

    /// Select the largest quality-qualified R2 spatial tile edge from `candidate_edges` at
    /// `overlap_px` where `fits(edge, overlap_px)` holds (`MEM-1` / `MEM-4`).
    ///
    /// Fails closed with [`Error::Unsupported`] when `SinglePassOnly`/spatial-unsupported,
    /// when no candidates pass [`Self::check_quality_bound`], or when no qualified candidate fits.
    pub fn select_equivalent_r2_tile_edge<F>(
        &self,
        candidate_edges: &[u32],
        overlap_px: u32,
        mut fits: F,
    ) -> Result<u32>
    where
        F: FnMut(u32, u32) -> bool,
    {
        if !self.supports_decode_quality_bound() || !self.spatial.supported {
            return Err(Error::Unsupported(format!(
                "{}: cannot select R2 tile edge for non-tileable codec (quality_class={}, spatial_supported={})",
                self.codec_family,
                self.spatial.quality_class.as_key(),
                self.spatial.supported
            )));
        }
        let mut sorted = candidate_edges.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.dedup();
        let mut qualified_count = 0usize;
        let mut last_bound_err: Option<Error> = None;
        for edge in sorted {
            match self.check_quality_bound(self.spatial.quality_class, edge, overlap_px) {
                Ok(()) => {
                    qualified_count += 1;
                    if fits(edge, overlap_px) {
                        return Ok(edge);
                    }
                }
                Err(err) => {
                    last_bound_err = Some(err);
                }
            }
        }
        if qualified_count == 0 {
            return Err(Error::Unsupported(match last_bound_err {
                Some(err) => err.to_string(),
                None => format!(
                    "{}: no R2 tile candidates supplied at overlap {overlap_px}",
                    self.codec_family
                ),
            }));
        }
        Err(Error::Unsupported(format!(
            "{}: no quality-qualified R2 tile edge fits the active budget at overlap {overlap_px}",
            self.codec_family
        )))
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
                output_frames: self.temporal.output_frames(latent_frames),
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
                cfg.spatial.map(|sp| self.spatial.clamp_tiling(sp))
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
            let spatial_needs = cfg.spatial.is_some_and(|s| {
                let t = s.tile_px / vae_tiling.spatial_scale;
                latent_h_i32 > t || latent_w_i32 > t
            });
            let temporal_needs = cfg
                .temporal
                .is_some_and(|tc| self.temporal.needs_tiling(latent_frames_i32, tc));
            spatial_needs || temporal_needs
        });
        let out_t = self.temporal.output_frames(latent_frames);
        if !needs_tiling {
            let out_h = latent_h.saturating_mul(self.spatial.spatial_scale as usize);
            let out_w = latent_w.saturating_mul(self.spatial.spatial_scale as usize);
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
        let mut tile_plan = cfg.plan(vae_tiling, latent_frames_i32, latent_h_i32, latent_w_i32);
        if matches!(
            self.temporal.frame_mapping,
            TemporalFrameMapping::PiecewisePeriodic { .. }
        ) {
            let out_f = i32::try_from(out_t).map_err(|_| {
                Error::Msg(format!(
                    "{}: output frame count {out_t} exceeds i32",
                    self.codec_family
                ))
            })?;
            tile_plan.out_f = out_f;
            tile_plan.t =
                self.temporal
                    .piecewise_temporal_tiles(latent_frames_i32, out_f, cfg.temporal);
        }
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
            cfg.spatial.and_then(|sp| {
                if self.spatial.supported {
                    let clamped = self.spatial.clamp_tiling(sp);
                    if clamped.tile_px > 0
                        && (image_h > clamped.tile_px as usize
                            || image_w > clamped.tile_px as usize)
                    {
                        Some(clamped.tile_px as u32)
                    } else {
                        None
                    }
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
            latent_frames: self.temporal.latent_frames(frames),
            tile_px,
            halo_px: if tile_px.is_some() {
                self.spatial.halo_px
            } else {
                0
            },
        })
    }
}

/// Top-level helper forwarding to [`TilingLaw::qualify_r2_decode_tiling`].
pub fn qualify_r2_decode_tiling(
    law: &TilingLaw,
    published_edges: &[u32],
    published_overlaps: &[u32],
    tile_px: Option<u32>,
    overlap_px: Option<u32>,
) -> Result<(u32, u32)> {
    law.qualify_r2_decode_tiling(published_edges, published_overlaps, tile_px, overlap_px)
}

/// Top-level helper forwarding to [`TilingLaw::select_equivalent_r2_tile_edge`].
pub fn select_equivalent_r2_tile_edge<F>(
    law: &TilingLaw,
    candidate_edges: &[u32],
    overlap_px: u32,
    fits: F,
) -> Result<u32>
where
    F: FnMut(u32, u32) -> bool,
{
    law.select_equivalent_r2_tile_edge(candidate_edges, overlap_px, fits)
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

/// Canonical tiling law for FLUX.3's 2x2-packed 8x KL-2D autoencoder (16x packed grid +
/// global GroupNorm halo tiling + op-level launch bounds).
pub const KL2D_FLUX3_TILING_LAW: TilingLaw = TilingLaw {
    max_writable_elements: 1 << 28,
    ..TilingLaw::kl2d_packed_16x("kl2d_flux3", 256)
};

/// Closed-world BatchNorm normalization identity for FLUX.3's packed autoencoder space.
pub const FLUX3_BATCHNORM_NORMALIZATION: LatentNormalization =
    LatentNormalization::LearnedPerChannel {
        identity: "flux3-batchnorm-v1",
    };

impl TemporalTilingLaw {
    /// Non-causal 3D video (`T -> temporal_scale * T`) or 1D audio temporal law.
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
            encode_causal: false,
            min_latent_frames,
            min_latent_overlap,
            quality_class,
            frame_mapping: TemporalFrameMapping::Uniform,
        }
    }

    /// Override encode causality (`(frames - 1) / temporal_scale + 1`) independently of decode
    /// causality (`causal`).
    pub const fn with_encode_causal(mut self, encode_causal: bool) -> Self {
        self.encode_causal = encode_causal;
        self
    }
}

impl TilingLaw {
    /// Spatial-overlap causal/non-causal Wan-family 3D codec law (`LocalTileOverlapBlend`).
    pub const fn wan_overlap(
        codec_family: &'static str,
        spatial_scale: u16,
        temporal: TemporalTilingLaw,
        full_res_channels: u32,
    ) -> Self {
        Self::causal_3d(
            codec_family,
            SpatialTilingLaw {
                supported: true,
                spatial_scale,
                min_tile_px: spatial_scale,
                max_tile_px: 4096,
                tile_step_px: spatial_scale,
                halo_px: 0,
                overlap_px: spatial_scale,
                requires_global_group_norm: false,
                quality_class: TilingQualityClass::LocalTileOverlapBlend,
            },
            temporal,
            full_res_channels,
        )
    }
}

/// Canonical tiling law for MLX Wan 2.1 z16 VAEs (`wan`, `bernini` — 8× spatial, non-causal 4× decode / causal 4× encode, Candidate overlap).
pub const WAN_VAE16_TILING_LAW: TilingLaw = TilingLaw::wan_overlap(
    "wan_vae16",
    8,
    TemporalTilingLaw::non_causal(4, 8, 2, TilingQualityClass::LocalTileOverlapBlend)
        .with_encode_causal(true),
    96,
);

/// Canonical tiling law for Candle Wan 2.1 z16 VAEs (`wan`, `bernini`, `scail2` — 8× spatial, causal 4× temporal).
pub const WAN_VAE16_CAUSAL_TILING_LAW: TilingLaw = TilingLaw::wan_overlap(
    "wan_vae16_causal",
    8,
    TemporalTilingLaw::causal(4, 8, 2, TilingQualityClass::LocalTileOverlapBlend),
    96,
);

/// Canonical tiling law for MLX SCAIL-2 and Krea-Realtime Wan 2.1 z16 VAEs (8× spatial, non-causal 4× decode / causal 4× encode, HalfTile min overlap 4).
pub const SCAIL2_TILING_LAW: TilingLaw = TilingLaw::wan_overlap(
    "scail2_wan_vae16",
    8,
    TemporalTilingLaw::non_causal(4, 8, 4, TilingQualityClass::LocalTileOverlapBlend)
        .with_encode_causal(true),
    96,
);

/// Canonical tiling law for Wan 2.2 z48 `vae22` VAEs (16× spatial via 2×2 patchify, causal 4× temporal).
pub const WAN_VAE22_TILING_LAW: TilingLaw = TilingLaw::wan_overlap(
    "wan_vae22",
    16,
    TemporalTilingLaw::causal(4, 8, 2, TilingQualityClass::LocalTileOverlapBlend),
    64,
);

/// Canonical tiling law for Qwen-Image / Krea / Anima single-frame Wan 2.1 z16 VAEs (8× spatial, non-temporal).
pub const QWEN_IMAGE_TILING_LAW: TilingLaw =
    TilingLaw::wan_overlap("qwen_image_vae", 8, TemporalTilingLaw::none(), 96);

/// Canonical tiling law for Qwen-Image 2.1 RGBA z64 VAEs (16× spatial, 5 stages `dim_mult`, non-temporal).
pub const QWEN_IMAGE_2_1_TILING_LAW: TilingLaw =
    TilingLaw::wan_overlap("qwen_image_2_1_vae", 16, TemporalTilingLaw::none(), 144);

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
        let supported = !matches!(quality_class, TilingQualityClass::SinglePassOnly);
        let temporal = TemporalTilingLaw {
            supported,
            temporal_scale,
            causal,
            encode_causal: causal,
            min_latent_frames,
            min_latent_overlap,
            quality_class,
            frame_mapping: TemporalFrameMapping::Uniform,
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
            && edge_px.is_multiple_of(self.tile_align_px)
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
        min_tile_px: 320,
        max_tile_px: 4096,
        tile_step_px: 32,
        halo_px: 0,
        overlap_px: 160,
        requires_global_group_norm: false,
        quality_class: TilingQualityClass::LocalTileOverlapBlend,
    },
    TemporalTilingLaw::causal(8, 2, 5, TilingQualityClass::LocalTileOverlapBlend),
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

/// MiniMax-H3 video ViT VAE tiling law: fixed `256/64` spatial tiling ON by default (`M5`) + 17-frame / 5-token chunking (`token_overlap = 2`, `5n + 2 <-> 17n + 5`).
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
    TemporalTilingLaw::piecewise_periodic(
        4,
        17,
        3,
        5,
        2,
        TilingQualityClass::LocalTileOverlapBlend,
    ),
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

/// Mochi 1 AsymmVAE tiling law: attention-free causal temporal chunking via `FrameCache3d`, no spatial split.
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

/// Stable Video Diffusion temporal VAE tiling law (`x8` spatial, spatial-only `1x` frame axis, `256` ch).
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
    TemporalTilingLaw::none(),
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
        assert!(dec_flux3.tiled);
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
    fn flux3_tiling_law_supports_exact_global_norm_halo_tiling() {
        let law = std::hint::black_box(KL2D_FLUX3_TILING_LAW);
        assert!(law.spatial.supported);
        assert_eq!(law.spatial.spatial_scale, 16);
        assert_eq!(
            law.spatial.quality_class,
            TilingQualityClass::ExactGlobalNormHalo
        );
        assert_eq!(law.decode_override, DecodeOverrideKind::NativeCodec);
        assert_eq!(law.max_writable_elements, 1 << 28);
        assert!(law.to_vae_tiling().is_some());
        let cfg = TilingConfig::spatial_only(512, 64);
        let plan = law.plan_decode(1, 1, 256, 256, Some(&cfg), false).unwrap();
        assert!(plan.tiled);
        assert_eq!((plan.output_height, plan.output_width), (4096, 4096));
        assert_eq!(plan.quality_class, TilingQualityClass::ExactGlobalNormHalo);

        // Op-bounded constructor still preserves the untiled launch-bounded contract.
        let op_bounded = std::hint::black_box(TilingLaw::kl2d_op_bounded_16x(
            "kl2d_op_bounded_test",
            256,
            1 << 28,
        ));
        assert!(!op_bounded.spatial.supported);
        assert_eq!(
            op_bounded.spatial.quality_class,
            TilingQualityClass::UntiledLaunchBounded
        );
        assert_eq!(
            op_bounded.decode_override,
            DecodeOverrideKind::OpLaunchBounded
        );
        assert!(op_bounded.to_vae_tiling().is_none());
        assert_eq!(plan.decode_override, DecodeOverrideKind::NativeCodec);
        let op_plan = op_bounded
            .plan_decode(1, 1, 256, 256, Some(&cfg), false)
            .unwrap();
        assert!(!op_plan.tiled);
        assert_eq!(op_plan.decode_override, DecodeOverrideKind::OpLaunchBounded);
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
        const { assert!(!H3_IMAGE_TILING_LAW.temporal.supported) };
        assert_eq!(H3_IMAGE_TILING_LAW.spatial.spatial_scale, 16);

        assert_eq!(SEEDVR2_TILING_LAW.spatial.max_tile_px, 1536);
        assert!(SEEDVR2_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 64)
            .is_ok());

        assert!(DCAE_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 192, 48)
            .is_ok());
        const { assert!(DCAE_TILING_LAW.spatial.requires_global_group_norm) };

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

    #[test]
    fn single_pass_audio_1d_laws_never_tile_and_preserve_temporal_scale() {
        let preset = TilingConfig::default_preset();

        const { assert!(!LTX_AUDIO_VAE_TILING_LAW.temporal.supported) };
        const { assert!(!LTX_AUDIO_VAE_TILING_LAW.spatial.supported) };
        assert!(LTX_AUDIO_VAE_TILING_LAW.to_vae_tiling().is_none());
        let ltx_plan = LTX_AUDIO_VAE_TILING_LAW
            .plan_decode(1, 25, 16, 1, Some(&preset), false)
            .unwrap();
        assert!(!ltx_plan.tiled);
        assert!(ltx_plan.tile_plan.is_none());
        assert_eq!(ltx_plan.output_frames, (25 - 1) * 4 + 1);
        let ltx_enc = LTX_AUDIO_VAE_TILING_LAW
            .plan_encode(1, 97, 64, 1, Some(&preset))
            .unwrap();
        assert!(!ltx_enc.tiled);
        assert_eq!(ltx_enc.latent_frames, 25);

        const { assert!(!H3_AUDIO_VAE_TILING_LAW.temporal.supported) };
        const { assert!(!H3_AUDIO_VAE_TILING_LAW.spatial.supported) };
        assert!(H3_AUDIO_VAE_TILING_LAW.to_vae_tiling().is_none());
        let h3_plan = H3_AUDIO_VAE_TILING_LAW
            .plan_decode(1, 200, 1, 1, Some(&preset), false)
            .unwrap();
        assert!(!h3_plan.tiled);
        assert!(h3_plan.tile_plan.is_none());
        assert_eq!(h3_plan.output_frames, 200 * 800);
        let h3_enc = H3_AUDIO_VAE_TILING_LAW
            .plan_encode(1, 160_000, 1, 1, Some(&preset))
            .unwrap();
        assert!(!h3_enc.tiled);
        assert_eq!(h3_enc.latent_frames, 200);

        const { assert!(AUDIO_BOUNDED_TILING_LAW.temporal.supported) };
        const { assert!(!AUDIO_BOUNDED_TILING_LAW.spatial.supported) };
    }

    #[test]
    fn ltx_diff_vae_tiling_law_enforces_stage4_halo_bounds() {
        assert_eq!(LTX_DIFF_VAE_TILING_LAW.spatial.min_tile_px, 320);
        assert_eq!(LTX_DIFF_VAE_TILING_LAW.spatial.overlap_px, 160);
        assert_eq!(LTX_DIFF_VAE_TILING_LAW.temporal.min_latent_overlap, 5);

        // Old under-haloed values must be rejected.
        assert!(LTX_DIFF_VAE_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 192, 32)
            .is_err());
        assert!(LTX_DIFF_VAE_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 320, 32)
            .is_err());

        // Stage-4 halo floor (320 / 160) and larger aligned tiles are accepted.
        assert!(LTX_DIFF_VAE_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 320, 160)
            .is_ok());
        assert!(LTX_DIFF_VAE_TILING_LAW
            .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 160)
            .is_ok());

        let plan = LTX_DIFF_VAE_TILING_LAW
            .plan_decode(1, 16, 32, 32, Some(&TilingConfig::aggressive()), false)
            .unwrap();
        assert!(plan.tiled);
        assert_eq!(plan.tile_px, Some(320));
        assert_eq!(plan.overlap_px, 160);
    }

    #[test]
    fn h3_video_tiling_law_models_piecewise_lattice_and_clamps_spatial_tiles() {
        assert_eq!(H3_VIDEO_TILING_LAW.temporal.min_latent_frames, 5);
        assert_eq!(H3_VIDEO_TILING_LAW.temporal.min_latent_overlap, 2);
        assert_eq!(H3_VIDEO_TILING_LAW.spatial.min_tile_px, 256);
        assert_eq!(H3_VIDEO_TILING_LAW.spatial.max_tile_px, 256);

        let preset = TilingConfig::default_preset();
        let dec_untiled = H3_VIDEO_TILING_LAW
            .plan_decode(1, 102, 48, 84, None, false)
            .unwrap();
        assert!(!dec_untiled.tiled);
        assert_eq!(dec_untiled.output_frames, 345);
        assert_eq!(
            (dec_untiled.output_height, dec_untiled.output_width),
            (768, 1344)
        );

        let dec_tiled = H3_VIDEO_TILING_LAW
            .plan_decode(1, 102, 48, 84, Some(&preset), false)
            .unwrap();
        assert!(dec_tiled.tiled);
        assert_eq!(dec_tiled.output_frames, 345);
        assert_eq!(
            (dec_tiled.output_height, dec_tiled.output_width),
            (768, 1344)
        );
        assert_eq!(dec_tiled.tile_px, Some(256));
        assert_eq!(dec_tiled.overlap_px, 64);

        let tp = dec_tiled.tile_plan.expect("H3 tiled plan");
        assert_eq!(tp.out_f, 345);
        assert!(tp
            .h
            .iter()
            .chain(tp.w.iter())
            .all(|t| t.out_stop - t.out_start <= 256));
        let mut weights = vec![0.0f32; 345];
        for t in &tp.t {
            assert_eq!(t.mask.len(), (t.out_stop - t.out_start) as usize);
            for (i, &w) in t.mask.iter().enumerate() {
                weights[t.out_start as usize + i] += w;
            }
        }
        assert!(weights.iter().all(|&w| w > 1e-6));

        // Conservative 768px preset is also clamped to 256px max_tile_px.
        let dec_cons = H3_VIDEO_TILING_LAW
            .plan_decode(1, 7, 24, 24, Some(&TilingConfig::conservative()), false)
            .unwrap();
        assert!(dec_cons.tiled);
        assert_eq!(dec_cons.output_frames, 22);
        assert_eq!(dec_cons.tile_px, Some(256));

        let enc = H3_VIDEO_TILING_LAW
            .plan_encode(1, 345, 768, 1344, Some(&preset))
            .unwrap();
        assert!(enc.tiled);
        assert_eq!(enc.latent_frames, 102);
        assert_eq!(enc.tile_px, Some(256));

        let enc_keyframe = H3_VIDEO_TILING_LAW
            .plan_encode(1, 1, 768, 1344, Some(&preset))
            .unwrap();
        assert_eq!(enc_keyframe.latent_frames, 1);
        assert_eq!(enc_keyframe.tile_px, Some(256));
    }

    #[test]
    fn svd_tiling_law_never_plans_temporal_tiling() {
        const { assert!(!SVD_TILING_LAW.temporal.supported) };
        assert_eq!(SVD_TILING_LAW.temporal.temporal_scale, 1);
        assert_eq!(
            SVD_TILING_LAW.temporal.quality_class,
            TilingQualityClass::SinglePassOnly
        );

        let temporal_only = TilingConfig::temporal_only(8, 2);
        let plan_t = SVD_TILING_LAW
            .plan_decode(1, 24, 32, 32, Some(&temporal_only), false)
            .unwrap();
        assert!(!plan_t.tiled);
        assert!(plan_t.tile_plan.is_none());
        assert_eq!(plan_t.output_frames, 24);

        let preset = TilingConfig::default_preset();
        let plan_both = SVD_TILING_LAW
            .plan_decode(1, 24, 72, 128, Some(&preset), false)
            .unwrap();
        assert!(plan_both.tiled);
        assert_eq!(plan_both.output_frames, 24);
        let tp = plan_both.tile_plan.expect("SVD spatial tiling active");
        assert_eq!(tp.t.len(), 1);
        assert_eq!((tp.t[0].start, tp.t[0].end), (0, 24));
        assert!(tp.h.len() > 1 && tp.w.len() > 1);
    }
}

#[cfg(test)]
mod wan_qwen_tests {
    use super::*;

    #[test]
    fn wan_and_qwen_tiling_laws_match_vae_tiling_and_quality_bounds() {
        assert_eq!(WAN_VAE16_TILING_LAW.to_vae_tiling(), Some(VaeTiling::WAN));
        assert_eq!(SCAIL2_TILING_LAW.to_vae_tiling(), Some(VaeTiling::WAN));
        assert_eq!(WAN_VAE16_TILING_LAW.temporal.min_latent_overlap, 2);
        assert_eq!(SCAIL2_TILING_LAW.temporal.min_latent_overlap, 4);
        assert_eq!(
            WAN_VAE16_CAUSAL_TILING_LAW.to_vae_tiling(),
            Some(VaeTiling {
                spatial_scale: 8,
                temporal_scale: 4,
                causal_temporal: true,
                full_res_channels: 96,
            })
        );
        assert_eq!(WAN_VAE22_TILING_LAW.to_vae_tiling(), Some(VaeTiling::WAN22));
        assert_eq!(
            QWEN_IMAGE_TILING_LAW.to_vae_tiling(),
            Some(VaeTiling::QWEN_IMAGE)
        );
        assert_eq!(
            QWEN_IMAGE_2_1_TILING_LAW.to_vae_tiling(),
            Some(VaeTiling::QWEN_IMAGE_2_1)
        );

        for law in [
            WAN_VAE16_TILING_LAW,
            WAN_VAE16_CAUSAL_TILING_LAW,
            SCAIL2_TILING_LAW,
            WAN_VAE22_TILING_LAW,
            QWEN_IMAGE_TILING_LAW,
            QWEN_IMAGE_2_1_TILING_LAW,
        ] {
            assert!(law.supports_decode_quality_bound());
            assert!(law
                .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 64)
                .is_ok());
            assert!(law
                .check_quality_bound(TilingQualityClass::LocalTileOverlapBlend, 512, 0)
                .is_err());
            assert!(law
                .check_quality_bound(TilingQualityClass::ExactGlobalNormHalo, 512, 64)
                .is_err());
        }
    }

    #[test]
    fn wan_and_qwen_decode_plans_honor_causal_and_single_frame_frame_counts() {
        let dense_non_causal = WAN_VAE16_TILING_LAW
            .plan_decode(1, 5, 16, 16, None, false)
            .unwrap();
        assert_eq!(dense_non_causal.output_frames, 20);
        assert_eq!(
            (
                dense_non_causal.output_height,
                dense_non_causal.output_width
            ),
            (128, 128)
        );

        let dense_causal_16 = WAN_VAE16_CAUSAL_TILING_LAW
            .plan_decode(1, 5, 16, 16, None, false)
            .unwrap();
        assert_eq!(dense_causal_16.output_frames, 17);

        let dense_22 = WAN_VAE22_TILING_LAW
            .plan_decode(1, 5, 8, 8, None, false)
            .unwrap();
        assert_eq!(dense_22.output_frames, 17);
        assert_eq!((dense_22.output_height, dense_22.output_width), (128, 128));

        let qwen = QWEN_IMAGE_TILING_LAW
            .plan_decode(
                1,
                1,
                64,
                64,
                Some(&TilingConfig::spatial_only(256, 64)),
                false,
            )
            .unwrap();
        assert!(qwen.tiled);
        assert_eq!(
            (qwen.output_frames, qwen.output_height, qwen.output_width),
            (1, 512, 512)
        );

        let qwen21 = QWEN_IMAGE_2_1_TILING_LAW
            .plan_decode(
                1,
                1,
                64,
                64,
                Some(&TilingConfig::spatial_only(512, 64)),
                false,
            )
            .unwrap();
        assert!(qwen21.tiled);
        assert_eq!(
            (
                qwen21.output_frames,
                qwen21.output_height,
                qwen21.output_width
            ),
            (1, 1024, 1024)
        );
    }

    #[test]
    fn wan_vae16_and_scail2_plan_causal_encode_with_non_causal_decode() {
        for law in [WAN_VAE16_TILING_LAW, SCAIL2_TILING_LAW] {
            assert!(!law.temporal.causal);
            assert!(law.temporal.encode_causal);
            assert_eq!(law.to_vae_tiling(), Some(VaeTiling::WAN));

            let enc1 = law.plan_encode(1, 1, 64, 64, None).unwrap();
            assert_eq!(enc1.latent_frames, 1);
            assert_eq!((enc1.latent_height, enc1.latent_width), (8, 8));

            let enc5 = law.plan_encode(1, 5, 64, 64, None).unwrap();
            assert_eq!(enc5.latent_frames, 2);

            let dec1 = law.plan_decode(1, 1, 8, 8, None, false).unwrap();
            assert_eq!(dec1.output_frames, 4);

            let dec2 = law.plan_decode(1, 2, 8, 8, None, false).unwrap();
            assert_eq!(dec2.output_frames, 8);
        }

        for law in [WAN_VAE16_CAUSAL_TILING_LAW, WAN_VAE22_TILING_LAW] {
            assert!(law.temporal.causal);
            assert!(law.temporal.encode_causal);
            assert_eq!(
                law.plan_encode(1, 1, 64, 64, None).unwrap().latent_frames,
                1
            );
            assert_eq!(
                law.plan_encode(1, 5, 64, 64, None).unwrap().latent_frames,
                2
            );
            assert_eq!(
                law.plan_decode(1, 1, 8, 8, None, false)
                    .unwrap()
                    .output_frames,
                1
            );
            assert_eq!(
                law.plan_decode(1, 2, 8, 8, None, false)
                    .unwrap()
                    .output_frames,
                5
            );
        }
    }

    #[test]
    fn qualify_r2_decode_tiling_and_select_equivalent_r2_tile_edge_enforce_bounds() {
        assert_eq!(
            qualify_r2_decode_tiling(
                &KL2D_16CH_TILING_LAW,
                &[512, 384],
                &[64],
                Some(512),
                Some(64)
            )
            .unwrap(),
            (512, 64)
        );
        // Misaligned tile_step_px fails closed.
        assert!(
            qualify_r2_decode_tiling(&KL2D_FLUX2_TILING_LAW, &[], &[], Some(520), Some(64),)
                .is_err()
        );
        // SinglePassOnly / non-spatial codecs fail closed.
        assert!(
            qualify_r2_decode_tiling(&AUDIO_CODEC_TILING_LAW, &[], &[], Some(256), Some(64),)
                .is_err()
        );
        assert!(qualify_r2_decode_tiling(
            &TilingLaw::kl2d_op_bounded_16x("kl2d_op_bounded_test", 256, 1 << 28),
            &[],
            &[],
            Some(512),
            Some(64),
        )
        .is_err());
        assert_eq!(
            qualify_r2_decode_tiling(&KL2D_FLUX3_TILING_LAW, &[], &[], Some(512), Some(64),)
                .unwrap(),
            (512, 64)
        );
        // Selection picks largest quality-qualified candidate edge that fits budget.
        let picked = select_equivalent_r2_tile_edge(
            &WAN_VAE22_TILING_LAW,
            &[192, 256, 384, 512, 513, 640],
            64,
            |edge, overlap| edge <= 448 && overlap == 64,
        )
        .unwrap();
        assert_eq!(picked, 384);
        assert!(
            select_equivalent_r2_tile_edge(&WAN_VAE22_TILING_LAW, &[384], 8, |_, _| true).is_err()
        );
        assert!(select_equivalent_r2_tile_edge(&LTX_TILING_LAW, &[384], 32, |_, _| true).is_err());
    }
}
