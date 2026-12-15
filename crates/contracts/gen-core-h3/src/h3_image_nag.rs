//! Packed rows of a MiniMax-H3-Image request with Normalized Attention Guidance (NAG).
//!
//! An ordinary request packs `[caption | references, then RefMods | generated image]`. The negative
//! caption's own rows are appended after it, so no existing row moves.
//!
//! # Negative caption of an edit
//!
//! A native-reference edit encodes its negative prompt alone, in the text-to-image presentation,
//! and puts it behind the positive caption's vision rows ([`vision_prefix_rows`]). Both branches
//! read those rows; only the negative prompt's rows are appended. SW-7517 compared this with
//! encoding the negative prompt with the references as the positive one is, on one q4 1024x1024
//! six-step MLX edit with the same seed and negative prompt. The two images were near-identical:
//! the same composition, dog and scene. Reusing the vision rows denoised at 28.0 s per step against
//! 33.2 s (23.9 s with NAG off), encoded the negative prompt in 0.63 s against 5.45 s, and peaked at
//! the same ~15.0 GB. Reuse was kept and the full encode removed.

use gen_core::nag::{NagLayout, NagSpan, NagTextShift};
use gen_core::{Error, Result};

/// Rows of an edit caption up to the end of its last vision block: all but the prompt. `0` for a
/// caption without a vision block. An edit's negative caption shares these rows with the positive
/// one.
pub fn vision_prefix_rows<T: Copy + Into<i64>>(tags: &[T]) -> usize {
    tags.iter()
        .rposition(|&tag| tag.into() == i64::from(gen_core::h3_image::IMAGE_TAG))
        .map_or(0, |last| last + 1)
}

/// The `(t, h, w)` positions of the appended negative rows, and the roles of all packed rows.
///
/// `negative_rows` is the whole negative caption. Its first `shared_rows` rows are not appended:
/// both branches read the positive caption's rows there. `reference_rows` includes RefMod rows.
pub fn negative_rows(
    positive_rows: usize,
    negative_rows: usize,
    shared_rows: usize,
    reference_rows: usize,
    generated_rows: usize,
) -> Result<(Vec<[f64; 3]>, NagLayout)> {
    if shared_rows > positive_rows.min(negative_rows) {
        return Err(Error::Msg(format!(
            "minimax-h3-image NAG: {shared_rows} shared rows do not fit captions of \
             {positive_rows} and {negative_rows} rows"
        )));
    }
    let shift = NagTextShift::keep_positive(positive_rows, negative_rows);
    let positions = (shared_rows..negative_rows)
        .map(|row| [(row as i64 + shift) as f64, 0.0, 0.0])
        .collect();
    let layout = NagLayout::joint([
        NagSpan::shared(shared_rows),
        NagSpan::positive(positive_rows - shared_rows),
        NagSpan::shared(reference_rows),
        NagSpan::target(generated_rows),
        NagSpan::negative(negative_rows - shared_rows),
    ])?;
    Ok((positions, layout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::nag::NagBranch;

    /// The media start right after the caption (`t = caption rows`), so a row keeps its offset when
    /// its distance to that origin is the one it has in a request with the negative caption alone.
    #[test]
    fn negative_rows_keep_the_text_to_media_offsets_of_a_separate_run() {
        for (positive, negative, references) in [(9, 5, 0), (5, 5, 0), (5, 9, 0), (30, 41, 24)] {
            let (positions, layout) = negative_rows(positive, negative, 0, references, 16).unwrap();
            assert_eq!(positions.len(), negative);
            for (row, &[t, h, w]) in positions.iter().enumerate() {
                assert_eq!(t - positive as f64, row as f64 - negative as f64);
                assert_eq!([h, w], [0.0, 0.0]);
            }
            let expected = NagLayout::joint([
                NagSpan::positive(positive),
                NagSpan::shared(references),
                NagSpan::target(16),
                NagSpan::negative(negative),
            ]);
            assert_eq!(layout, expected.unwrap());
        }
    }

    #[test]
    fn reuse_shares_the_vision_prefix_and_appends_only_the_prompt() {
        // Captions of 20 vision rows, then a 7-row and a 4-row prompt.
        let (positions, layout) = negative_rows(27, 24, 20, 8, 16).unwrap();
        assert_eq!(positions, [23.0, 24.0, 25.0, 26.0].map(|t| [t, 0.0, 0.0]));
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::shared(20),
                NagSpan::positive(7),
                NagSpan::shared(8),
                NagSpan::target(16),
                NagSpan::negative(4),
            ])
            .unwrap()
        );
        assert_eq!(
            layout.key_ranges(NagBranch::Negative),
            [0..20, 27..55],
            "vision rows, then media and the negative prompt"
        );
    }

    #[test]
    fn a_negative_caption_needs_rows_of_its_own() {
        assert!(negative_rows(27, 20, 20, 8, 16).is_err());
        assert!(negative_rows(27, 0, 0, 8, 16).is_err());
        assert!(negative_rows(27, 15, 20, 8, 16).is_err());
        assert!(negative_rows(19, 24, 20, 8, 16).is_err());
    }

    #[test]
    fn the_vision_prefix_ends_at_the_last_vision_block() {
        let ids = gen_core::h3_image::VisionBlockIds {
            vision_start: 1,
            image_pad: 2,
            vision_end: 3,
        };
        let (_, tags) =
            gen_core::h3_image::edit_presentation("p", &[4, 2], ids, |_| Ok(vec![7; 3])).unwrap();
        // Two blocks of a 3-row label, the markers and the pads, then the 3-row prompt.
        assert_eq!(vision_prefix_rows(&tags), (3 + 2 + 4) + (3 + 2 + 2));
        assert_eq!(tags.len() - vision_prefix_rows(&tags), 3);
        assert_eq!(vision_prefix_rows(&[1u32, 1, 1]), 0);
    }
}
