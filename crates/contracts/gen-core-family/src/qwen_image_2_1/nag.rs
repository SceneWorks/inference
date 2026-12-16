//! Normalized Attention Guidance (NAG) capability of Qwen-Image 2.1, shared by the MLX and Candle
//! providers of `qwen_image_2_1` and `qwen_image_2_1_turbo`.
//!
//! Qwen-Image 2.1 is a cached-prefix model: the prompt and every reference image form a
//! block-causal prefix that never reads the target, so each prompt has its own prefix keys and
//! values. NAG keeps both: the target rows attend over
//! `[positive prefix, target, negative prefix]` ([`gen_core::nag::NagLayout::cached_prefix`]), and
//! the negative prefix comes from its own text pass over the negative prompt and the same
//! references. It is built once per render and held for the whole denoise loop.

use gen_core::{NagCapability, NagWorkspace};

use super::config::{DEFAULT_TRUE_CFG, MAX_REFERENCE_IMAGES, VAE_SCALE_FACTOR};

/// Blocks of the released DiT.
const DIT_BLOCKS: u32 = 32;
/// Joint width of the released DiT (32 heads x 128).
const DIT_INNER: u32 = 4096;
/// Text rows one prompt branch is priced at. Chosen, not measured; the same bound as the prefix
/// KV cache's `PREFIX_KV_CACHE_CONDITIONING_TOKENS`.
pub const NAG_MAX_TEXT_TOKENS: u32 = 1024;
/// Prefix rows one reference adds: the largest grid any aspect ratio is fitted to, the prefix KV
/// cache's `PREFIX_KV_CACHE_REFERENCE_TOKENS`.
pub const NAG_REFERENCE_TOKENS: u32 = 4920;

/// The NAG workspace of both providers.
///
/// `text_embedding_width` is what one negative prefix row holds for the render: its 4096-wide text
/// embedding plus its key and value in every block (`2 x 32 x 4096`), because the negative prefix is
/// retained for every step. An edit's negative prefix also holds the reference rows, so
/// `max_edit_text_tokens` adds [`NAG_REFERENCE_TOKENS`] per supported reference.
pub const QWEN_IMAGE_2_1_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: DIT_INNER,
    intermediate_size: 3 * DIT_INNER,
    text_embedding_width: DIT_INNER + 2 * DIT_BLOCKS * DIT_INNER,
    max_text_tokens: NAG_MAX_TEXT_TOKENS,
    max_edit_text_tokens: NAG_MAX_TEXT_TOKENS + MAX_REFERENCE_IMAGES as u32 * NAG_REFERENCE_TOKENS,
    // MLX packed tiers compute in f32; Candle computes in bf16 on a GPU and f32 on the CPU.
    activation_element_bytes: 4,
    image_patch_edge: VAE_SCALE_FACTOR,
};

/// NAG capability of both ids on both backends. CFG is `true_cfg` with `guidance` as fallback
/// (`true_cfg.or(guidance)`), off at `1.0`, which is also the default.
pub const fn qwen_image_2_1_nag_capability() -> NagCapability {
    NagCapability::new(DEFAULT_TRUE_CFG, 1.0).with_workspace(QWEN_IMAGE_2_1_NAG_WORKSPACE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{resolve_nag_guided, NagConfig};

    #[test]
    fn capability_is_valid_and_prices_the_retained_negative_prefix() {
        let cap = qwen_image_2_1_nag_capability();
        let workspace = cap.workspace.unwrap();
        assert!(workspace.is_valid());
        assert!(cap.guidance.is_cfg());
        assert_eq!(workspace.max_edit_text_tokens, 1024 + 10 * 4920);
        // One negative text row holds its embedding and 32 blocks of K and V, in f32.
        let one_row = workspace.incremental_workspace_bytes(16, 16, 1, 0, 1, 0)
            - workspace.incremental_workspace_bytes(16, 16, 1, 0, 0, 0);
        assert_eq!(
            one_row,
            6 * 4096 * 4 + (12 * 4096 + 3 * 12288 + 4096 + 2 * 32 * 4096) * 4
        );
        assert!(one_row >= 2 * 32 * 4096 * 4);
    }

    #[test]
    fn cfg_must_be_off_and_pag_refused() {
        let cap = qwen_image_2_1_nag_capability();
        let nag = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let resolve = |guidance, true_cfg, pag| {
            resolve_nag_guided(Some(&cap), Some(&nag), guidance, true_cfg, &[], pag)
        };
        assert!(resolve(None, None, false).unwrap().is_some());
        assert!(resolve(Some(1.0), Some(1.0), false).unwrap().is_some());
        assert!(resolve(None, Some(4.0), false).is_err());
        assert!(resolve(Some(4.0), None, false).is_err());
        assert!(resolve(None, None, true).is_err());
        let off = NagConfig {
            phi: 0.0,
            ..nag.clone()
        };
        assert!(
            resolve_nag_guided(Some(&cap), Some(&off), None, None, &[], false)
                .unwrap()
                .is_none()
        );
    }
}
