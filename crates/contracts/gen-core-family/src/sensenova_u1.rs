//! SenseNova-U1 host policy shared by `mlx-gen-sensenova` and `candle-gen-sensenova`: the
//! Normalized Attention Guidance (NAG) capability of the image routes.
//!
//! SenseNova-U1 is a cached-prefix model: the prompt (and, for an edit, the source images) is
//! prefilled into an understanding-path KV cache, and every denoise step runs the generated image
//! block on the generation path over `[cached prefix, image block]`. NAG prefills the negative
//! prompt, with the same source images, into its own cache once per render, and the image block
//! attends over `[positive prefix, image block, negative prefix]`
//! ([`gen_core::nag::NagLayout::cached_prefix`]).

use gen_core::{NagCapability, NagWorkspace};

/// Decoder layers of the released 8B-MoT backbone.
const LAYERS: u32 = 42;
/// Key/value width of one layer: 8 KV heads x 128.
const KV_WIDTH: u32 = 8 * 128;
/// Hidden width of the backbone.
const HIDDEN: u32 = 4096;
/// Prompt rows one branch is priced at. Chosen, not measured.
pub const NAG_MAX_TEXT_TOKENS: u32 = 1024;
/// Source images an edit route accepts.
pub const NAG_MAX_REFERENCES: u32 = 5;
/// Prefix rows of one source image: the merged grid of a 2048x2048 image (`(2048 / 32)^2`) and its
/// markers.
pub const NAG_REFERENCE_TOKENS: u32 = 64 * 64 + 16;
/// Default text guidance of `sensenova_u1_8b`.
pub const DEFAULT_GUIDANCE: f32 = 4.0;
/// Default text guidance of the distilled `sensenova_u1_8b_fast`.
pub const DEFAULT_GUIDANCE_FAST: f32 = 1.0;

/// The NAG workspace of both providers.
///
/// `text_embedding_width` is what one negative prefix row holds for the render: its embedding plus
/// its key and value in every layer (`2 x 42 x 1024`), because the negative cache is retained for
/// every step. An edit's negative prefix also holds the source-image rows.
pub const SENSENOVA_U1_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: HIDDEN,
    intermediate_size: 12_288,
    text_embedding_width: HIDDEN + 2 * LAYERS * KV_WIDTH,
    max_text_tokens: NAG_MAX_TEXT_TOKENS,
    max_edit_text_tokens: NAG_MAX_TEXT_TOKENS + NAG_MAX_REFERENCES * NAG_REFERENCE_TOKENS,
    // Every activation runs in f32 on both backends.
    activation_element_bytes: 4,
    // patch 16 x merge 2: one generated row per 32x32 pixels.
    image_patch_edge: 32,
};

/// NAG capability of `sensenova_u1_8b` (`fast == false`) or `sensenova_u1_8b_fast`. `guidance` is
/// text CFG and `true_cfg` image CFG; both are off at `1.0`.
pub const fn sensenova_u1_nag_capability(fast: bool) -> NagCapability {
    let default_guidance = if fast {
        DEFAULT_GUIDANCE_FAST
    } else {
        DEFAULT_GUIDANCE
    };
    NagCapability::new(default_guidance, 1.0).with_workspace(SENSENOVA_U1_NAG_WORKSPACE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{resolve_nag_guided, NagConfig};

    #[test]
    fn capability_is_valid_and_prices_the_retained_negative_cache() {
        for fast in [false, true] {
            let cap = sensenova_u1_nag_capability(fast);
            let workspace = cap.workspace.unwrap();
            assert!(workspace.is_valid());
            assert!(cap.guidance.is_cfg());
            let one_row = workspace.incremental_workspace_bytes(32, 32, 1, 0, 1, 0)
                - workspace.incremental_workspace_bytes(32, 32, 1, 0, 0, 0);
            assert!(one_row >= 2 * 42 * 1024 * 4);
        }
    }

    #[test]
    fn text_and_image_cfg_must_be_off() {
        let nag = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let base = sensenova_u1_nag_capability(false);
        let fast = sensenova_u1_nag_capability(true);
        let resolve = |cap: &NagCapability, guidance, true_cfg| {
            resolve_nag_guided(Some(cap), Some(&nag), guidance, true_cfg, &[], false)
        };
        // The base default (4.0) is CFG on; the distilled default (1.0) is off.
        assert!(resolve(&base, None, None).is_err());
        assert!(resolve(&base, Some(1.0), None).unwrap().is_some());
        assert!(resolve(&fast, None, None).unwrap().is_some());
        assert!(resolve(&fast, Some(1.0), Some(1.5)).is_err());
        assert!(resolve(&fast, Some(2.0), None).is_err());
    }
}
