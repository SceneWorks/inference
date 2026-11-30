//! Shared singleton codec helpers and descriptor re-exports for Candle (`SW-6999`, `COMP-2`).

pub use gen_core::latent_codec::{
    AudioCodecDescriptor, AudioCodecKind, AUDIO_CODEC_TILING_LAW, DCAE_TILING_LAW,
    H3_AUDIO_VAE_TILING_LAW, H3_IMAGE_TILING_LAW, H3_LEARNED_NORMALIZATION, H3_VIDEO_TILING_LAW,
    LTX_AUDIO_VAE_TILING_LAW, LTX_DIFF_VAE_TILING_LAW, LTX_TILING_LAW,
};
use gen_core::tiling::VaeTiling;

/// Build [`VaeTiling`] geometry for DC-AE's attention-free shallow `Res` tail (`SW-6999`).
///
/// The deep `EfficientVit` head runs whole on the full latent to preserve global ReLU-linear
/// attention normalizers (`DCAE_TILING_LAW.spatial.requires_global_group_norm == true`).
pub const fn dcae_tail_vae_tiling(tail_scale: i32, full_res_channels: i32) -> VaeTiling {
    VaeTiling {
        spatial_scale: tail_scale,
        temporal_scale: 1,
        causal_temporal: false,
        full_res_channels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcae_tail_geometry_matches_contract_scale_ratio() {
        let vae = dcae_tail_vae_tiling(8, 128);
        assert_eq!(vae.spatial_scale, 8);
        assert_eq!(vae.temporal_scale, 1);
        assert!(!vae.causal_temporal);
        assert_eq!(vae.full_res_channels, 128);
        const { assert!(DCAE_TILING_LAW.spatial.requires_global_group_norm) };
    }
}
