//! Shared PiD S10 `decoder_override` contract helpers for Candle (`SW-6999`, `COMP-2`).

pub use gen_core::latent_codec::{
    DecodeOverrideKind, DecodeOverrideSpec, TilingQualityClass, PID_DECODE_OVERRIDE_SPEC,
    PID_OVERRIDE_TILING_LAW,
};
use gen_core::tiling::TilingConfig;

use super::LatentCodec;
use crate::{CandleError as Error, Result};

/// Specialized super-resolving pixel-diffusion decoder override contract (`S10` `RenderRun` phase).
pub trait PidOverrideCodec: LatentCodec {
    /// Domain specification for the PiD super-resolving decoder.
    fn override_spec(&self) -> &'static DecodeOverrideSpec {
        &PID_DECODE_OVERRIDE_SPEC
    }

    /// Verify a provider's native decode tile edges remain strictly disjoint from PiD's ladder.
    fn validates_disjoint_native_edges(&self, native_edges: &[u32]) -> bool {
        self.override_spec()
            .is_disjoint_from_native_edges(native_edges)
    }
}

/// Validate an explicit PiD tile edge & overlap pair against [`PID_OVERRIDE_TILING_LAW`].
pub fn validate_pid_tile_geometry(edge_px: u32, overlap_px: u32) -> Result<()> {
    PID_OVERRIDE_TILING_LAW
        .check_quality_bound(
            TilingQualityClass::LocalTileOverlapBlend,
            edge_px,
            overlap_px,
        )
        .map_err(|e| Error::Unsupported(e.to_string()))
}

/// Extract `(tile_edge, overlap)` when a caller requests spatial tiling on the PiD override.
pub fn resolve_pid_tiling(tiling: &TilingConfig) -> Result<Option<(i32, i32)>> {
    let Some(sp) = tiling.spatial else {
        return Ok(None);
    };
    if sp.tile_px <= 0 || sp.overlap_px < 0 {
        return Err(Error::Unsupported(format!(
            "pid: invalid tiling request tile_px={}, overlap_px={}",
            sp.tile_px, sp.overlap_px
        )));
    }
    validate_pid_tile_geometry(sp.tile_px as u32, sp.overlap_px as u32)?;
    Ok(Some((sp.tile_px, sp.overlap_px)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid_tiling_validation_accepts_canonical_and_rejects_native_edges() {
        assert!(validate_pid_tile_geometry(2048, 256).is_ok());
        assert!(validate_pid_tile_geometry(1024, 256).is_ok());
        assert!(validate_pid_tile_geometry(768, 64).is_err());
        assert!(validate_pid_tile_geometry(512, 64).is_err());
        assert_eq!(
            resolve_pid_tiling(&TilingConfig::spatial_only(2048, 256)).unwrap(),
            Some((2048, 256))
        );
        assert_eq!(resolve_pid_tiling(&TilingConfig::default()).unwrap(), None);
    }
}
