//! Canonical offline fast-tokenizer assets shared by native media providers.
//!
//! These JSON bytes are identical to the original vendored MLX and Candle Anima assets;
//! T5 is also shared by both Mochi providers. Keep family padding and truncation policies
//! at their existing callers.

/// Qwen2/Qwen3 BPE tokenizer used by Anima (shared without a snapshot dependency).
pub static QWEN_TOKENIZER_JSON: &str = include_str!("../assets/qwen_tokenizer.json");

/// Google T5 SentencePiece fast tokenizer (vocabulary 32,128), used by Anima and Mochi.
pub static T5_TOKENIZER_JSON: &str = include_str!("../assets/t5_tokenizer.json");
