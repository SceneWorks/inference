//! # gen-core-family
//!
//! Small tensor-free per-family host policy split out of gen-core in sc-27316, each module used by
//! one model family's MLX and Candle providers: schedulers (Ideogram, Krea multiphase/schedule),
//! resolution and geometry (SeedVR2 video, SDXL LDM), keypoint and face-alignment math
//! (InstantID, face/FX), the Qwen-Image 2.1 config/reference/scheduler, and the SD3 text-encoder
//! artifact resolution and seeded-output mapping. Grouped so a change to one of them rebuilds
//! only these families, never gen-core.

/// Shared across both Krea 2 providers. The grounded edit caption includes vision context and
/// each text encoder row retains twelve Qwen3-VL hidden-state taps through fusion.
pub const KREA_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 6144,
    intermediate_size: 16384,
    text_embedding_width: 12 * 2560,
    max_text_tokens: 1024,
    max_edit_text_tokens: 8192,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// Z-Image Turbo uses a single Qwen3 embedding per caption row.
pub const Z_IMAGE_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 3840,
    intermediate_size: 10240,
    text_embedding_width: 2560,
    max_text_tokens: 512,
    max_edit_text_tokens: 512,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

pub mod bernini_plan;
pub mod face_align;
pub mod fx_program;
pub mod ideogram_4_6;
pub mod ideogram_scheduler;
pub mod instantid_kps;
pub mod krea_multiphase;
pub mod krea_schedule;
pub mod mochi;
pub mod qwen_image_2_1;
pub mod scail2;
pub mod sd3_encoder_artifacts;
pub mod sd3_request;
pub mod sdxl_ldm;
pub mod seedvr2_video;
pub mod sensenova_u1;
pub mod svd;

pub use sd3_encoder_artifacts::{
    resolve_sd3_text_encoder_artifacts, Sd3TextEncoderArtifactError, Sd3TextEncoderArtifacts,
};
pub use sd3_request::map_sd3_seeded_outputs;

/// Eager Candle nearest-even RGB8 round, including its full f32 scaled input. At
/// `where_cond` the scaled input, floor, parity, both f32 branches and result coexist
/// with the u8 tie mask. The earlier chained parity expression has the same peak.
/// `retained_bytes` is distinct, still-live caller storage on this same device.
pub fn candle_round_rgb8_live_bytes(
    rgb_elements: u64,
    retained_bytes: u64,
) -> gen_core::Result<u64> {
    let per_element = (6 * std::mem::size_of::<f32>() + std::mem::size_of::<u8>()) as u64;
    rgb_elements
        .checked_mul(per_element)
        .and_then(|n| n.checked_add(retained_bytes))
        .ok_or_else(|| {
            gen_core::Error::Unsupported("Candle RGB8 rounding footprint overflows".into())
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nag_workspace_accounts_for_channels_rows_and_overflow() {
        let w = Z_IMAGE_NAG_WORKSPACE;
        assert!(w.is_valid() && KREA_NAG_WORKSPACE.is_valid());
        let base = w.incremental_workspace_bytes(16, 16, 1, 1, 1, 0);
        assert_eq!(
            base,
            3 * 6 * 3840 * 4 + (12 * 3840 + 3 * 10240 + 2560) * 4 + 3840 * 8 * 4
        );
        assert_eq!(
            w.incremental_workspace_bytes(16, 16, 1, 1, 1, 1) - base,
            6 * 3840 * 4
        );
        assert_eq!(w.incremental_workspace_bytes(16, 16, 2, 1, 1, 0), 2 * base);
        assert_eq!(
            w.incremental_workspace_bytes(16, 16, 1, u64::MAX, 1, 0),
            u64::MAX
        );
    }

    #[test]
    fn candle_round_rgb8_prices_eager_branches_and_external_storage_once() {
        assert_eq!(candle_round_rgb8_live_bytes(30, 120).unwrap(), 870);
        assert!(candle_round_rgb8_live_bytes(u64::MAX, 0).is_err());
        assert!(candle_round_rgb8_live_bytes(1, u64::MAX - 24).is_err());
    }
}
