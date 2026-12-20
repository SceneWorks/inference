//! A tokenizer-free upper bound on a caption's token count, shared by every family that prices a
//! caption's rows before (or without) running its tokenizer (SW-7522): the Krea 2 grounded edit,
//! Qwen-Image 2.1, SenseNova-U1 and the SDXL CLIP chunker.
//!
//! The bound holds for any tokenizer whose every token covers at least one byte of its normalized
//! text: a byte-level BPE (the Qwen2 / Qwen3-VL family), the CLIP BPE (byte-level merges, whitespace
//! dropped by its pre-tokenizer), and a SentencePiece model whose pieces each cover at least one
//! byte (byte fallback included). The token count is then at most the normalized text's UTF-8
//! length. Normalization is NFC (plus whitespace collapse and lowercasing for CLIP): NFC never
//! changes ASCII and grows any other UTF-8 at most threefold (UAX #15; the one lowercase mapping
//! that lengthens, `İ`, grows 2 bytes to 3), so one token per ASCII byte and three per non-ASCII
//! byte bound the encoding of the raw text.

/// Upper bound on the tokens `text` encodes to under a tokenizer that covers at least one byte of
/// its normalized text with every token (see the module docs). Every token covers at least one byte
/// of the NFC-normalized text; NFC never changes ASCII and grows any other UTF-8 at most threefold
/// (UAX #15). The bound is for the text alone: a caller whose template wraps the text in special
/// tokens (which split it from its neighbors before pre-tokenization) or adds BOS/EOS or prefix
/// tokens adds those itself.
pub fn caption_text_token_bound(text: &str) -> u64 {
    text.chars()
        .map(|c| {
            if c.is_ascii() {
                1
            } else {
                3 * c.len_utf8() as u64
            }
        })
        .fold(0, u64::saturating_add)
}

/// Bound FLUX.2-dev's expensive caption-upsample prefill to four times the ordinary 512-token
/// prompt window. The image turn, including its row separators, counts toward this same limit.
pub const FLUX2_UPSAMPLE_MAX_INPUT_TOKENS: usize = 2048;

/// Validate the actual rendered-token count before image-token expansion or learned embedding.
pub fn validate_flux2_upsample_tokens(
    text_tokens: usize,
    merged_grid: Option<(usize, usize)>,
) -> gen_core::Result<()> {
    let total = match merged_grid {
        Some((h, w)) if h > 0 && w > 0 && text_tokens > 0 => w
            .checked_add(1)
            .and_then(|row| h.checked_mul(row))
            .and_then(|image| (text_tokens - 1).checked_add(image)),
        Some(_) => None,
        None => Some(text_tokens),
    };
    if total.is_none_or(|n| n > FLUX2_UPSAMPLE_MAX_INPUT_TOKENS) {
        return Err(gen_core::Error::Msg(format!(
            "flux2 caption upsample: rendered input exceeds the {FLUX2_UPSAMPLE_MAX_INPUT_TOKENS}-token budget or has an invalid image grid"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux2_prefill_budget_includes_image_rows_and_rejects_overflow() {
        assert!(validate_flux2_upsample_tokens(2048, None).is_ok());
        assert!(validate_flux2_upsample_tokens(2049, None).is_err());
        assert!(validate_flux2_upsample_tokens(2048 - 2 * 4 + 1, Some((2, 3))).is_ok());
        assert!(validate_flux2_upsample_tokens(2048 - 2 * 4 + 2, Some((2, 3))).is_err());
        assert!(validate_flux2_upsample_tokens(10, Some((1, usize::MAX))).is_err());
        assert!(validate_flux2_upsample_tokens(10, Some((0, 2))).is_err());
    }

    #[test]
    fn ascii_counts_one_per_byte_and_other_utf8_three_per_byte() {
        assert_eq!(caption_text_token_bound("abc"), 3);
        assert_eq!(caption_text_token_bound("é"), 6);
        assert_eq!(caption_text_token_bound(""), 0);
    }
}
