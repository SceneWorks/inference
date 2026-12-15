//! The Normalized Attention Guidance declaration of the LTX-2.x AudioVideo DiT, shared by the Candle
//! and MLX providers (SW-F405 / SW-7522).
//!
//! The LTX block attends text in two cross-attentions: the video stream's `attn2` (video context)
//! and the audio stream's `audio_attn2` (audio context). NAG guides only the video one, and only
//! the generated video rows of it:
//!
//! | Rows | Role |
//! |---|---|
//! | Generated video grid tokens (denoise mask exactly `1`) and DFR generated-keyframe slots | [`NagRole::Target`](gen_core::nag::NagRole::Target): guided |
//! | In-place first-frame / keyframe tokens (mask `< 1`), and every appended clip, reference and IC-LoRA control token | [`NagRole::Shared`](gen_core::nag::NagRole::Shared): positive result only |
//! | Audio tokens | Not part of the call: the audio text cross-attention stays positive-only |
//!
//! The keys are the positive video context followed by the negative video context, so the call is
//! [`NagLayout::new`] with the video query roles above and `[positive, negative]` keys. Only the
//! shared op splits and reduces; the providers build the layout with [`video_text_nag_layout`].
//!
//! The distilled checkpoints have no classifier-free guidance at all, so NAG is always admissible
//! there ([`ltx_distilled_nag_capability`]). The dev checkpoint's stage one is the fixed
//! CFG + STG + modality guider, which a request cannot turn off: it declares no capability and the
//! shared policy refuses NAG with a typed `Unsupported`.

use gen_core::nag::{NagLayout, NagSpan};
use gen_core::{NagCapability, NagVideoRows, NagWorkspace};

/// Extra activation geometry of NAG on the LTX-2.x video text cross-attention: the 4096-wide video
/// trunk with its 16384-wide feed-forward, the 4096-wide connector output the negative context is
/// held at, the longest prompt either backend encodes (MLX: 1024 Gemma tokens; Candle: 256), f32
/// attention, and one latent token per 32 output pixels. It prices one frame of target rows;
/// [`LTX_NAG_VIDEO_ROWS`] multiplies them by the clip's latent frames.
pub const LTX_NAG_WORKSPACE: NagWorkspace = NagWorkspace {
    hidden_size: 4096,
    intermediate_size: 16384,
    text_embedding_width: 4096,
    max_text_tokens: 1024,
    max_edit_text_tokens: 1024,
    activation_element_bytes: 4,
    image_patch_edge: 32,
};

/// The temporal row law of the LTX-2.x video stream: the causal VAE encodes the first frame alone
/// and then [`LTX_TEMPORAL_SCALE`](crate::ltx_plan::LTX_TEMPORAL_SCALE) frames per latent frame, the
/// DiT patch is one latent frame deep, and every forward carries the whole clip.
pub const LTX_NAG_VIDEO_ROWS: NagVideoRows =
    NagVideoRows::new(crate::ltx_plan::LTX_TEMPORAL_SCALE, 1);

/// NAG on a distilled LTX-2.x route: the route reads no classifier-free guidance (`guidance` is
/// refused by the shared floor), so the default is CFG off and NAG is always admissible.
pub const fn ltx_distilled_nag_capability() -> NagCapability {
    NagCapability::new(1.0, 1.0)
        .with_workspace(LTX_NAG_WORKSPACE)
        .with_video_rows(LTX_NAG_VIDEO_ROWS)
}

/// The typed refusal of NAG on the LTX-2.5 dev checkpoint, shared by both providers: its stage one
/// is the fixed four-branch CFG + STG + modality-isolation guider, which NAG cannot replace and a
/// request cannot turn off.
pub const LTX_DEV_NAG_REFUSAL: &str =
    "ltx_2_5 dev: NAG is unavailable because the dev checkpoint's fixed CFG + STG guider cannot be \
     turned off; use the distilled checkpoint for NAG";

/// Roles of the video query rows of one sample, in token order, from its per-token denoise mask,
/// the length of its generated grid (`target_tokens`, the leading rows) and the token range of its
/// generated-keyframe slots (DFR), if any.
///
/// A grid row the sampler generates outright (mask exactly `1.0`) and a generated-keyframe slot are
/// guided targets. An in-place first frame or keyframe (mask below one) and every row appended
/// after the grid as conditioning (a clip, reference, IC-LoRA control or DFR anchor token, whatever
/// its strength) is shared: it attends the positive text only and is never guided. Adjacent rows
/// of one role form one span.
pub fn video_nag_rows(
    denoise_mask: &[f32],
    target_tokens: usize,
    generated_slots: Option<std::ops::Range<usize>>,
) -> Vec<NagSpan> {
    let mut spans: Vec<NagSpan> = Vec::new();
    for (row, &value) in denoise_mask.iter().enumerate() {
        let generated = (row < target_tokens && value == 1.0)
            || generated_slots
                .as_ref()
                .is_some_and(|slots| slots.contains(&row));
        let span = if generated {
            NagSpan::target(1)
        } else {
            NagSpan::shared(1)
        };
        match spans.last_mut() {
            Some(last) if last.role == span.role => last.rows += 1,
            _ => spans.push(span),
        }
    }
    spans
}

/// [`video_nag_rows`] of a `[batch, rows]` mask read back in row-major order. Every sample must
/// declare the same roles: one layout describes every sample of a call.
pub fn video_nag_rows_batched(
    denoise_mask: &[f32],
    batch: usize,
    target_tokens: usize,
    generated_slots: Option<std::ops::Range<usize>>,
) -> gen_core::Result<Vec<NagSpan>> {
    if batch == 0 || !denoise_mask.len().is_multiple_of(batch) {
        return Err(gen_core::Error::Msg(format!(
            "ltx NAG: a {}-value denoise mask does not split into {batch} samples",
            denoise_mask.len()
        )));
    }
    let rows = denoise_mask.len() / batch;
    if target_tokens > rows {
        return Err(gen_core::Error::Msg(format!(
            "ltx NAG: {target_tokens} generated rows in a {rows}-row video stream"
        )));
    }
    let roles = |sample: &[f32]| video_nag_rows(sample, target_tokens, generated_slots.clone());
    let first = roles(&denoise_mask[..rows]);
    if denoise_mask
        .chunks_exact(rows.max(1))
        .any(|sample| roles(sample) != first)
    {
        return Err(gen_core::Error::Msg(
            "ltx NAG: the samples of one call condition different video rows".into(),
        ));
    }
    Ok(first)
}

/// The layout of one guided video text cross-attention: q = the video rows with their `rows`
/// roles, k = `[positive context, negative context]`.
pub fn video_text_nag_layout(
    rows: &[NagSpan],
    positive_text_rows: usize,
    negative_text_rows: usize,
) -> gen_core::Result<NagLayout> {
    NagLayout::new(
        rows.to_vec(),
        [
            NagSpan::positive(positive_text_rows),
            NagSpan::negative(negative_text_rows),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::nag::{NagBranch, NagOutput};

    #[test]
    fn generated_rows_are_targets_and_conditioning_rows_are_shared() {
        // Grid [first frame (strength 1) x2, partial keyframe (strength 0.4), two generated rows],
        // then an appended IC/control clip row and a DFR generated-keyframe slot row.
        let rows = video_nag_rows(&[0.0, 0.0, 0.6, 1.0, 1.0, 0.0, 1.0], 5, Some(6..7));
        assert_eq!(
            rows,
            vec![
                NagSpan::shared(3),
                NagSpan::target(2),
                NagSpan::shared(1),
                NagSpan::target(1),
            ]
        );
        let layout = video_text_nag_layout(&rows, 5, 3).unwrap();
        assert_eq!((layout.query_rows(), layout.key_rows()), (7, 8));
        assert_eq!(layout.target_rows(), 3);
        // Conditioning rows attend the positive text only and keep the positive result.
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![3..5, 6..7]);
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..5]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![5..8]);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..3),
                (NagOutput::Guided, 3..5),
                (NagOutput::Positive, 5..6),
                (NagOutput::Guided, 6..7),
            ]
        );
        // Unconditioned text-to-video guides every row.
        let t2v = video_text_nag_layout(&video_nag_rows(&[1.0; 4], 4, None), 5, 3).unwrap();
        assert_eq!(t2v, NagLayout::cross(4, 5, 3).unwrap());
        // An appended clip at strength 0 (mask 1) is still conditioning, never a target.
        assert_eq!(
            video_nag_rows(&[1.0, 1.0, 1.0], 2, None),
            vec![NagSpan::target(2), NagSpan::shared(1)]
        );
    }

    #[test]
    fn an_all_conditioning_call_and_mismatched_samples_are_refused() {
        // A call with no generated row has nothing to guide.
        let rows = video_nag_rows(&[0.0, 0.5], 2, None);
        assert!(video_text_nag_layout(&rows, 5, 3).is_err());
        let one = video_nag_rows(&[1.0], 1, None);
        assert!(video_text_nag_layout(&one, 0, 3).is_err());
        assert!(video_text_nag_layout(&one, 5, 0).is_err());

        assert_eq!(
            video_nag_rows_batched(&[0.0, 1.0, 0.0, 1.0], 2, 2, None).unwrap(),
            vec![NagSpan::shared(1), NagSpan::target(1)]
        );
        assert!(video_nag_rows_batched(&[0.0, 1.0, 1.0, 1.0], 2, 2, None).is_err());
        assert!(video_nag_rows_batched(&[1.0; 3], 2, 1, None).is_err());
        assert!(video_nag_rows_batched(&[1.0; 3], 0, 1, None).is_err());
        assert!(video_nag_rows_batched(&[1.0; 4], 2, 3, None).is_err());
    }

    #[test]
    fn the_distilled_capability_is_cfg_free_with_a_valid_workspace() {
        let capability = ltx_distilled_nag_capability();
        assert!(capability.cfg_is_off(None, None));
        assert!(!capability.cfg_is_off(Some(3.0), None));
        assert!(LTX_NAG_WORKSPACE.is_valid());
        assert_eq!(capability.workspace, Some(LTX_NAG_WORKSPACE));
        // The workspace counts every latent frame of the clip: 121 frames are 16 latent frames.
        assert_eq!(capability.video, Some(LTX_NAG_VIDEO_ROWS));
        assert_eq!(LTX_NAG_VIDEO_ROWS.guided_token_frames(121), 16);
        let one_frame = LTX_NAG_WORKSPACE.frame_target_rows(768, 512);
        assert_eq!(
            capability.incremental_workspace_bytes(768, 512, Some(121), 1, 256, 256, 0),
            Some(LTX_NAG_WORKSPACE.incremental_target_workspace_bytes(
                16 * one_frame,
                1,
                256,
                256,
                0
            ))
        );
    }
}
