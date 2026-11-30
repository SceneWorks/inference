//! Layout-agnostic VAE scaffolding shared between the z16 [`vae`](crate::vae) (NCTHW) and the z48
//! [`vae22`](crate::vae22) (channels-last NTHWC) Wan VAEs. Only the pieces that are genuinely
//! byte-identical across the two layouts live here; the per-file conv/norm leaves (which carry the
//! channel axis at different positions) stay with their respective modules.

#[cfg(test)]
use mlx_gen::exec_policy::MlxExecPolicy;
#[cfg(test)]
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
#[cfg(test)]
use mlx_rs::Array;

#[cfg(test)]
pub(crate) use mlx_gen::array::scalar;
#[cfg(test)]
pub(crate) fn contiguous(x: &Array) -> mlx_gen::Result<Array> {
    mlx_gen::array::contiguous(x)
}

#[cfg(test)]
pub(crate) fn materialize(x: &Array) -> mlx_gen::Result<()> {
    MlxExecPolicy::new().materialize(x)
}

#[cfg(test)]
pub(crate) use mlx_gen::codecs::wan_causal3d::{tile_decode_accumulate, validate_decoder_tiling};

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::tiling::{
        AxisTile, SpatialTiling, TemporalTiling, TilePlan, TilingConfig, VaeTiling,
    };
    use mlx_gen::CancelFlag;

    /// Two non-overlapping tiles along the temporal axis with all-ones masks and an identity decode
    /// must exactly reconstruct the input — exercising slice/mask/pad placement and accumulation for
    /// a given axis layout. Returns the round-tripped values for comparison against the input.
    fn roundtrip(denorm: &Array, axes: [i32; 3], t_full: i32) -> Vec<f32> {
        let half = t_full / 2;
        let tile = |start, out_start| AxisTile {
            start,
            end: start + half,
            out_start,
            out_stop: out_start + half,
            mask: vec![1.0; half as usize],
        };
        let unit = AxisTile {
            start: 0,
            end: 2,
            out_start: 0,
            out_stop: 2,
            mask: vec![1.0; 2],
        };
        let plan = TilePlan {
            t: vec![tile(0, 0), tile(half, half)],
            h: vec![unit.clone()],
            w: vec![unit],
            out_f: t_full,
            out_h: 2,
            out_w: 2,
        };
        let out =
            tile_decode_accumulate(denorm, &plan, axes, None, |tile| Ok(tile.clone())).unwrap();
        out.eval().unwrap();
        out.as_slice::<f32>().to_vec()
    }

    #[test]
    fn identity_roundtrip_ncthw() {
        // [1, 1, 4, 2, 2] — channel axis at 1, tiled axes [2, 3, 4].
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let denorm = Array::from_slice(&vals, &[1, 1, 4, 2, 2]);
        assert_eq!(roundtrip(&denorm, [2, 3, 4], 4), vals);
    }

    #[test]
    fn identity_roundtrip_channels_last() {
        // [1, 4, 2, 2, 1] — channel axis last, tiled axes [1, 2, 3].
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let denorm = Array::from_slice(&vals, &[1, 4, 2, 2, 1]);
        assert_eq!(roundtrip(&denorm, [1, 2, 3], 4), vals);
    }

    /// F-014: a pre-tripped [`CancelFlag`] makes the tiled decode return [`Error::Canceled`] at the
    /// first tile boundary instead of decoding every tile of a dominant-cost VAE pass.
    #[test]
    fn tile_decode_honors_pretripped_cancel() {
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let denorm = Array::from_slice(&vals, &[1, 1, 4, 2, 2]);
        let half = 2;
        let tile = |start, out_start| AxisTile {
            start,
            end: start + half,
            out_start,
            out_stop: out_start + half,
            mask: vec![1.0; half as usize],
        };
        let unit = AxisTile {
            start: 0,
            end: 2,
            out_start: 0,
            out_stop: 2,
            mask: vec![1.0; 2],
        };
        let plan = TilePlan {
            t: vec![tile(0, 0), tile(half, half)],
            h: vec![unit.clone()],
            w: vec![unit],
            out_f: 4,
            out_h: 2,
            out_w: 2,
        };
        let cancel = CancelFlag::new();
        cancel.cancel();
        let res =
            tile_decode_accumulate(&denorm, &plan, [2, 3, 4], Some(&cancel), |t| Ok(t.clone()));
        assert!(
            matches!(res, Err(mlx_gen::Error::Canceled)),
            "a pre-tripped cancel must abort the tiled decode with Error::Canceled"
        );
    }

    #[test]
    fn decoder_seam_rejects_temporal_starvation_but_keeps_spatial_only_and_single_pass() {
        let starved = TilingConfig {
            spatial: None,
            temporal: Some(TemporalTiling {
                tile_frames: 16,
                overlap_frames: 8,
            }),
        };
        assert!(validate_decoder_tiling(&starved, VaeTiling::WAN, 9).is_err());
        assert!(validate_decoder_tiling(&starved, VaeTiling::WAN, 4).is_ok());

        let safe = TilingConfig {
            spatial: None,
            temporal: Some(TemporalTiling {
                tile_frames: 32,
                overlap_frames: 16,
            }),
        };
        assert!(validate_decoder_tiling(&safe, VaeTiling::WAN, 9).is_ok());
        assert!(
            validate_decoder_tiling(&TilingConfig::spatial_only(512, 64), VaeTiling::WAN, 257,)
                .is_ok()
        );
    }

    /// Block (nearest-neighbour) upsample by `scales` along `axes` — `repeat_axis` along each. This is
    /// **tile-consistent**: upsampling a contiguous latent slice `[begin, end)` yields exactly the
    /// `[begin·s, end·s)` slab of the full upsample, with no seam, so overlapping tiles agree wherever
    /// they overlap. A correct partition-of-unity blend must therefore reconstruct the full upsample
    /// exactly — which isolates the slice/mask/pad/accumulate/normalize machinery from any real-decoder
    /// seam residual.
    fn upsample(x: &Array, axes: [i32; 3], scales: [i32; 3]) -> Array {
        let mut y = x.clone();
        for (&ax, &s) in axes.iter().zip(scales.iter()) {
            if s > 1 {
                y = Array::repeat_axis::<f32>(y, s, ax).unwrap();
            }
        }
        y
    }

    /// sc-5690 regression: when a plan tiles **two or three axes at once** (the case the production
    /// `auto` path emits for high-res long video), `tile_decode_accumulate` must still reconstruct a
    /// tile-consistent decode **exactly**. Drives the real [`TilingConfig::plan`] geometry (scaled
    /// trapezoidal masks, overlap, ragged last tiles, `out_start` placement) with a tile-consistent
    /// `upsample` decode and asserts the blended output equals the single full upsample. Covers the
    /// asymmetric shape from the bug report (temporal + one spatial axis, the other a single tile) for
    /// which the symmetric `tiling_parity` golden had no coverage.
    fn assert_combined_reconstructs(
        shape: [i32; 5],
        axes: [i32; 3],
        cfg: &TilingConfig,
        label: &str,
    ) {
        // Wan z16 (non-causal): temporal ×4, spatial ×8 — these match `upsample`'s block factors so a
        // tiled decode reconstructs the full upsample. (`axes` selects the channel-position layout;
        // the per-axis geometry is layout-independent.)
        let vae = VaeTiling::WAN;
        let scales = [vae.temporal_scale, vae.spatial_scale, vae.spatial_scale];
        let (f, h, w) = (
            shape[axes[0] as usize],
            shape[axes[1] as usize],
            shape[axes[2] as usize],
        );
        assert!(
            cfg.needs_tiling(vae, f, h, w),
            "{label}: config must actually tile [{f},{h},{w}]"
        );
        let plan = cfg.plan(vae, f, h, w);
        let n: i32 = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| (i as f32 * 0.137).sin()).collect();
        let denorm = Array::from_slice(&vals, &shape);

        let expected = upsample(&denorm, axes, scales);
        let got = tile_decode_accumulate(&denorm, &plan, axes, None, |t| {
            Ok(upsample(t, axes, scales))
        })
        .unwrap();
        got.eval().unwrap();
        assert_eq!(
            got.shape(),
            expected.shape(),
            "{label}: tiled output shape (t={} h={} w={} tiles)",
            plan.t.len(),
            plan.h.len(),
            plan.w.len()
        );
        let (g, e) = (got.as_slice::<f32>(), expected.as_slice::<f32>());
        let max = g
            .iter()
            .zip(e)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max < 1e-4,
            "{label}: combined-axis blend did not reconstruct (t={} h={} w={} tiles) max|Δ|={max:.3e}",
            plan.t.len(),
            plan.h.len(),
            plan.w.len()
        );
    }

    /// Small config that tiles a z16 latent: spatial 64 px → 8 latent / 32 px → 4 overlap; temporal
    /// 16 f → 4 latent / 8 f → 2 overlap.
    fn small_cfg() -> TilingConfig {
        TilingConfig {
            spatial: Some(SpatialTiling {
                tile_px: 64,
                overlap_px: 32,
            }),
            temporal: Some(TemporalTiling {
                tile_frames: 16,
                overlap_frames: 8,
            }),
        }
    }

    #[test]
    fn combined_axes_reconstruct_ncthw() {
        // NCTHW (z16 layout), channel axis at 1, tiled axes [2, 3, 4].
        let cfg = small_cfg();
        // The bug-report shape class: temporal tiles + ONE spatial axis tiles, the other is a single
        // tile (h = 8 latent ≤ the 8-latent tile). This asymmetric combined plan was untested.
        assert_combined_reconstructs([1, 2, 6, 8, 12], [2, 3, 4], &cfg, "asym t+w (h single)");
        assert_combined_reconstructs([1, 2, 6, 12, 8], [2, 3, 4], &cfg, "asym t+h (w single)");
        // Fully symmetric (all three axes tile).
        assert_combined_reconstructs([1, 2, 6, 12, 12], [2, 3, 4], &cfg, "symmetric t+h+w");
        // Ragged last tile on every axis (3 tiles each, last shorter).
        assert_combined_reconstructs([1, 2, 7, 13, 13], [2, 3, 4], &cfg, "ragged 3×3×3");
    }

    #[test]
    fn combined_axes_reconstruct_channels_last() {
        // Channels-last (z48 vae22 layout), channel axis last, tiled axes [1, 2, 3].
        let cfg = small_cfg();
        assert_combined_reconstructs([1, 6, 8, 12, 2], [1, 2, 3], &cfg, "cl asym t+w (h single)");
        assert_combined_reconstructs([1, 6, 12, 12, 2], [1, 2, 3], &cfg, "cl symmetric t+h+w");
        assert_combined_reconstructs([1, 7, 13, 13, 2], [1, 2, 3], &cfg, "cl ragged 3×3×3");
    }
}
