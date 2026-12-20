//! Mochi's T5-XXL tokenizer. The snapshot's `tokenizer/` ships only the sentencepiece `spiece.model`
//! (no `tokenizer.json` a HF fast tokenizer can load). Load the prebuilt, shared Google T5
//! fast-tokenizer JSON from memory (`gen_core_tokenizer::vendored`).
//!
//! Mochi's `_get_t5_prompt_embeds` tokenizes with `padding="max_length"`, `max_length=256`,
//! `truncation=True`, `add_special_tokens=True`. We disable the JSON's baked-in padding and pad
//! **explicitly** to [`MAX_SEQUENCE_LENGTH`] on the right with pad id `0`. On overflow,
//! `text_encoder::tokenize` reserves the final slot for EOS `</s>` (id 1), matching diffusers while it
//! builds the corresponding 0/1 attention mask.

use candle_gen::{CandleError, Result};
use gen_core_tokenizer::vendored::T5_TOKENIZER_JSON;
use tokenizers::Tokenizer;

/// Mochi's `max_sequence_length` (`_get_t5_prompt_embeds` default).
pub use gen_core_family::mochi::MAX_SEQUENCE_LENGTH;

/// T5 `<pad>` token id.
pub const PAD_TOKEN_ID: u32 = 0;

/// T5 `</s>` token id.
pub const EOS_TOKEN_ID: u32 = 1;

/// Load the vendored T5 tokenizer with the JSON's baked-in padding **disabled** (so `encode` returns
/// natural-length ids, including the appended `</s>`; [`crate::text_encoder::tokenize`] pads to
/// [`MAX_SEQUENCE_LENGTH`] itself so it controls the attention mask).
pub fn load_tokenizer() -> Result<Tokenizer> {
    let mut tok = Tokenizer::from_bytes(T5_TOKENIZER_JSON.as_bytes())
        .map_err(|e| CandleError::Msg(format!("mochi: load vendored T5 tokenizer: {e}")))?;
    tok.with_padding(None);
    Ok(tok)
}
