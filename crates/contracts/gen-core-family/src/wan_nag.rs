//! Normalized Attention Guidance (NAG) on the Wan video DiTs, shared by the MLX and Candle providers
//! of Wan 2.2 TI2V-5B, the Wan 2.2 A14B T2V/I2V pair, Wan-VACE, Wan 2.2 VACE-Fun A14B and SCAIL-2
//! (SW-7522).
//!
//! Every Wan block reads the prompt only through its text cross-attention, so NAG is the
//! cross-attention form ([`gen_core::nag::NagLayout::cross`] generalised by [`cross_layout`]): the
//! keys and values are the positive prompt's followed by the negative prompt's, and the queries are
//! the video tokens. Only generated video tokens are guided. Tokens that carry conditioning keep the
//! ordinary positive-prompt result ([`NagSpan::shared`] queries):
//!
//! | Route | Unguided query rows |
//! |---|---|
//! | TI2V-5B with a reference image or keyframes | the latent frames the clean conditioning is pinned to (first frame, last frame, any keyframe) |
//! | A14B I2V | none: the image enters by channel concatenation, every token is generated |
//! | VACE, VACE-Fun | the leading reference-image latent frames; the VACE control blocks run unguided |
//! | SCAIL-2 | the reference-character, extra-character and driving-pose tokens, and the clean history frames of a continuation window |
//!
//! Image cross-attention (SCAIL-2's CLIP `k_img`/`v_img`) is a separate unguided call added after the
//! guided text term, as the [`gen_core::nag`] table prescribes. The A14B experts each project the
//! negative prompt through their own text embedder, so the expert that runs a step always reads its
//! own negative keys.
//!
//! NAG replaces classifier-free guidance: every route declares CFG off at `guidance == 1.0`.

use gen_core::nag::{NagLayout, NagRole, NagSpan};
use gen_core::{NagCapability, NagWorkspace, Result};

/// UMT5-XXL caption rows per prompt; Wan pads every caption to this length.
pub const WAN_TEXT_TOKENS: u32 = 512;
/// UMT5-XXL hidden width.
const UMT5_WIDTH: u32 = 4096;

/// Workspace of one Wan DiT. `text_embedding_width` prices what one negative caption row holds for
/// the whole render: its projected context row plus its key and value in every block, because the
/// negative K/V is prepared once and retained across steps.
const fn workspace(dim: u32, ffn: u32, blocks: u32, pixels_per_token: u32) -> NagWorkspace {
    NagWorkspace {
        hidden_size: dim,
        intermediate_size: ffn,
        text_embedding_width: UMT5_WIDTH + dim + 2 * blocks * dim,
        max_text_tokens: WAN_TEXT_TOKENS,
        max_edit_text_tokens: WAN_TEXT_TOKENS,
        // MLX keeps f32 activations; Candle is bf16 on a GPU and f32 on the CPU.
        activation_element_bytes: 4,
        image_patch_edge: pixels_per_token,
    }
}

/// Wan 2.2 TI2V-5B: 30 blocks of width 3072, z48 VAE (16 px) with a 2x2 patch.
pub const WAN_TI2V_5B_NAG_WORKSPACE: NagWorkspace = workspace(3072, 14336, 30, 32);
/// One Wan 14B DiT (A14B expert, VACE base stack, SCAIL-2): 40 blocks of width 5120, z16 VAE (8 px)
/// with a 2x2 patch. The A14B experts never hold their negative K/V at the same time.
pub const WAN_14B_NAG_WORKSPACE: NagWorkspace = workspace(5120, 13824, 40, 16);

/// NAG on a Wan route whose request `guidance` is classifier-free guidance, off at `1.0`.
/// `default_guidance` is the route default the provider resolves when the request sets none.
pub const fn wan_nag_capability(default_guidance: f32, workspace: NagWorkspace) -> NagCapability {
    NagCapability::new(default_guidance, 1.0).with_workspace(workspace)
}

/// Query spans of a Wan video token stream: `frames` latent token frames of `frame_rows` tokens
/// each, in `(t, h, w)` order. Frames `unguided` selects carry conditioning and stay unguided;
/// the rest are guided. Adjacent frames of one role form one span.
pub fn video_query_spans(
    frames: usize,
    frame_rows: usize,
    unguided: impl Fn(usize) -> bool,
) -> Vec<NagSpan> {
    let mut spans: Vec<NagSpan> = Vec::new();
    for frame in 0..frames {
        let span = if unguided(frame) {
            NagSpan::shared(frame_rows)
        } else {
            NagSpan::target(frame_rows)
        };
        match spans.last_mut() {
            Some(last) if last.role == span.role => last.rows += frame_rows,
            _ => spans.push(span),
        }
    }
    spans
}

/// The text cross-attention layout: `queries` over the packed keys `[positive text, negative text]`.
/// Refuses a stream without a guided row.
pub fn cross_layout(queries: &[NagSpan], positive: usize, negative: usize) -> Result<NagLayout> {
    NagLayout::new(
        queries.to_vec(),
        [NagSpan::positive(positive), NagSpan::negative(negative)],
    )
}

/// SCAIL-2 packs `[extra references | reference | video | pose]` on the token axis; only the video
/// tokens are generated. The first `history_frames` video token frames of a continuation window are
/// clean history and stay unguided too.
pub fn scail2_query_spans(
    reference_rows: usize,
    video_frames: usize,
    frame_rows: usize,
    history_frames: usize,
    pose_rows: usize,
) -> Vec<NagSpan> {
    let mut spans = vec![NagSpan::shared(reference_rows)];
    spans.extend(video_query_spans(video_frames, frame_rows, |frame| {
        frame < history_frames
    }));
    spans.push(NagSpan::shared(pose_rows));
    spans
}

/// The declared query rows of the row window `start..start + len` of a stream whose rows are
/// `queries`, for a backend that runs the query path in row blocks. A window without a guided row
/// returns `None`: every row in it keeps the positive result.
pub fn cross_layout_window(
    queries: &[NagSpan],
    start: usize,
    len: usize,
    positive: usize,
    negative: usize,
) -> Result<Option<NagLayout>> {
    let end = start.saturating_add(len);
    let mut window: Vec<NagSpan> = Vec::new();
    let mut offset = 0usize;
    for span in queries {
        let lo = offset.max(start);
        let hi = offset.saturating_add(span.rows).min(end);
        if lo < hi {
            window.push(NagSpan {
                role: span.role,
                rows: hi - lo,
            });
        }
        offset = offset.saturating_add(span.rows);
    }
    if !window.iter().any(|span| span.role == NagRole::Target) {
        return Ok(None);
    }
    cross_layout(&window, positive, negative).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::nag::{NagBranch, NagOutput};
    use gen_core::{resolve_nag, NagConfig};

    #[test]
    fn workspaces_are_valid_and_price_the_retained_negative_kv() {
        for (workspace, dim, blocks) in [
            (WAN_TI2V_5B_NAG_WORKSPACE, 3072u64, 30u64),
            (WAN_14B_NAG_WORKSPACE, 5120, 40),
        ] {
            assert!(workspace.is_valid());
            let one_row = workspace.incremental_workspace_bytes(64, 64, 1, 0, 1, 0)
                - workspace.incremental_workspace_bytes(64, 64, 1, 0, 0, 0);
            assert!(
                one_row >= 2 * blocks * dim * 4,
                "negative K/V of every block"
            );
        }
        assert_eq!(WAN_TI2V_5B_NAG_WORKSPACE.image_patch_edge, 32);
        assert_eq!(WAN_14B_NAG_WORKSPACE.image_patch_edge, 16);
    }

    #[test]
    fn capability_requires_cfg_off_and_refuses_pag() {
        let cap = wan_nag_capability(5.0, WAN_TI2V_5B_NAG_WORKSPACE);
        let config = NagConfig {
            negative_prompt: "static, blurry".into(),
            ..Default::default()
        };
        let resolve = |guidance, phases: &[Option<f32>], pag| {
            resolve_nag(Some(&cap), Some(&config), guidance, phases, pag)
        };
        assert!(resolve(None, &[], false).is_err(), "route default runs CFG");
        assert!(resolve(Some(5.0), &[], false).is_err());
        assert!(resolve(Some(1.0), &[], false).unwrap().is_some());
        assert!(resolve(Some(1.0), &[Some(1.0), Some(3.0)], false).is_err());
        assert!(resolve(Some(1.0), &[], true).is_err());
        let off = NagConfig {
            alpha: 0.0,
            ..config.clone()
        };
        assert!(resolve_nag(Some(&cap), Some(&off), None, &[], false)
            .unwrap()
            .is_none());
        assert!(resolve_nag(None, Some(&config), Some(1.0), &[], false).is_err());
    }

    #[test]
    fn video_spans_leave_conditioning_frames_unguided() {
        // Five token frames of six rows, first and last pinned (first/last-frame generation).
        let spans = video_query_spans(5, 6, |frame| frame == 0 || frame == 4);
        assert_eq!(
            spans,
            vec![NagSpan::shared(6), NagSpan::target(18), NagSpan::shared(6)]
        );
        let layout = cross_layout(&spans, 512, 512).unwrap();
        assert_eq!((layout.query_rows(), layout.key_rows()), (30, 1024));
        assert_eq!(layout.target_rows(), 18);
        assert_eq!(layout.query_ranges(NagBranch::Positive), vec![0..30]);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![6..24]);
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..512]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![512..1024]);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..6),
                (NagOutput::Guided, 6..24),
                (NagOutput::Positive, 24..30),
            ]
        );
        // Text-to-video: every row guided, the plain cross layout.
        let t2v = video_query_spans(3, 4, |_| false);
        assert_eq!(
            cross_layout(&t2v, 7, 5).unwrap(),
            NagLayout::cross(12, 7, 5).unwrap()
        );
        // Nothing generated: no layout.
        assert!(cross_layout(&video_query_spans(2, 4, |_| true), 7, 5).is_err());
    }

    #[test]
    fn scail2_guides_only_generated_video_tokens() {
        // Reference rows, one clean history frame, two generated frames, pose rows.
        let spans = scail2_query_spans(8, 3, 4, 1, 6);
        assert_eq!(
            spans,
            vec![
                NagSpan::shared(8),
                NagSpan::shared(4),
                NagSpan::target(8),
                NagSpan::shared(6)
            ]
        );
        assert!(spans
            .iter()
            .all(|span| span.role != NagRole::Positive && span.role != NagRole::Negative));
        let layout = cross_layout(&spans, 512, 512).unwrap();
        assert_eq!(layout.query_rows(), 8 + 12 + 6);
        assert_eq!(layout.target_rows(), 8);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![12..20]);
    }

    #[test]
    fn query_windows_keep_their_rows_roles() {
        // [8 reference | 4 history | 8 generated | 6 pose] in row blocks of 10.
        let spans = scail2_query_spans(8, 3, 4, 1, 6);
        assert_eq!(cross_layout_window(&spans, 0, 10, 5, 3).unwrap(), None);
        let second = cross_layout_window(&spans, 10, 10, 5, 3).unwrap().unwrap();
        assert_eq!(second.query_rows(), 10);
        assert_eq!(second.query_ranges(NagBranch::Negative), vec![2..10]);
        assert_eq!(second.key_ranges(NagBranch::Negative), vec![5..8]);
        let tail = cross_layout_window(&spans, 20, 10, 5, 3).unwrap();
        assert_eq!(tail, None, "the ragged pose tail has no guided row");
        // One window over everything is the whole layout.
        assert_eq!(
            cross_layout_window(&spans, 0, 26, 5, 3).unwrap().unwrap(),
            cross_layout(&spans, 5, 3).unwrap()
        );
    }
}
