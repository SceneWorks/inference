//! UMT5-XXL text encoder facade backed by the shared L2 [`mlx_gen::towers::t5::T5TextEncoder`]
//! (`SW-7004`), plus the Wan `_clean_text` / `encode_text_staged` orchestration.

use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::towers::t5::{additive_mask_from_01, T5Config, T5TextEncoder};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};

use crate::config::{WanModelConfig, WanQuant};

/// The dtype-preserving, golden-bit-exact tanh-GELU re-exported for `transformer.rs`.
pub(crate) use mlx_gen::nn::gelu_tanh;

/// Additive mask fill matching the `mlx_video` reference (`mx.where(mask == 0, -3.389e38, 0.0)`).
const MASK_FILL: f32 = -3.389e38;

/// Build the tokenizer policy for the UMT5-XXL encoder.
pub fn umt5_tokenizer_config(text_len: usize) -> TokenizerConfig {
    TokenizerConfig {
        max_length: text_len,
        pad_token_id: 0,
        chat_template: ChatTemplate::None,
        pad_to_max_length: true,
    }
}

fn wan_t5_config(cfg: &WanModelConfig) -> T5Config {
    T5Config::umt5_wan_mlx(
        cfg.t5_num_layers,
        cfg.t5_num_heads,
        cfg.t5_dim_attn / cfg.t5_num_heads,
        cfg.t5_num_buckets,
    )
}

/// UMT5-XXL encoder (Wan text conditioning), delegating to the shared L2 [`T5TextEncoder`].
pub struct Umt5Encoder {
    inner: T5TextEncoder,
}

impl Umt5Encoder {
    /// **Dense** build from the converted `t5_encoder.safetensors`.
    pub fn from_weights(w: &Weights, cfg: &WanModelConfig) -> Result<Self> {
        let t5_cfg = wan_t5_config(cfg);
        let inner = T5TextEncoder::from_weights_with_config(w, "", DEFAULT_GROUP_SIZE, &t5_cfg)?;
        w.materialize_accessed()?;
        Ok(Self { inner })
    }

    /// **Quantized** build (sc-12831): pack the projection/FFN linears to `q.bits` block-by-block
    /// while draining each block's dense source keys from `w`.
    pub fn from_weights_quantized(
        w: &mut Weights,
        cfg: &WanModelConfig,
        q: WanQuant,
    ) -> Result<Self> {
        let t5_cfg = wan_t5_config(cfg);
        let inner =
            T5TextEncoder::from_weights_quantized_drained(w, "", &t5_cfg, q.bits, q.group_size)?;
        Ok(Self { inner })
    }

    /// Run the encoder over a `[1, L]` int32 id row + `[1, L]` 0/1 mask → `[1, L, dim]` f32 hidden.
    pub fn forward(&self, ids: &Array, mask: &Array) -> Result<Array> {
        let add_mask = additive_mask_from_01(mask, MASK_FILL)?;
        self.inner.forward_masked(ids, Some(&add_mask))
    }

    /// Per-stage capture for parity bisection: after token embedding, after each block, after final norm.
    pub fn forward_capture(&self, ids: &Array, mask: &Array) -> Result<Vec<Array>> {
        let add_mask = additive_mask_from_01(mask, MASK_FILL)?;
        self.inner.forward_capture(ids, Some(&add_mask))
    }

    /// Clean → tokenize → encode → drop padding. Returns `[seq_len, dim]` non-pad embeddings.
    pub fn encode(&self, tok: &TextTokenizer, prompt: &str) -> Result<Array> {
        let cleaned = clean_text(prompt);
        let out = tok.tokenize_preformatted(&cleaned)?;
        let (input_ids, attention_mask) = mlx_gen::tokenizer::to_arrays(&out);
        let seq_len: i32 = attention_mask.as_dtype(Dtype::Int32)?.sum(None)?.item();
        let add_mask = additive_mask_from_01(&attention_mask, MASK_FILL)?;
        self.inner
            .forward_with_options(&input_ids, Some(&add_mask), Some(seq_len))
    }
}

// ── `_clean_text` (loading.py) ─────────────────────────────────────────────────────────────────

const LIGATURES: &[(char, &str)] = &[
    ('\u{FB00}', "ff"),
    ('\u{FB01}', "fi"),
    ('\u{FB02}', "fl"),
    ('\u{FB03}', "ffi"),
    ('\u{FB04}', "ffl"),
    ('\u{FB05}', "\u{017F}t"),
    ('\u{FB06}', "st"),
];

fn uncurl(ch: char) -> Option<char> {
    match ch {
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' => Some('\''),
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' => Some('"'),
        _ => None,
    }
}

/// Clean a prompt exactly as the reference `_clean_text` does.
pub fn clean_text(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;

    let mut folded = String::with_capacity(text.len());
    for ch in text.chars() {
        if let Some((_, rep)) = LIGATURES.iter().find(|(c, _)| *c == ch) {
            folded.push_str(rep);
        } else if ch == '\u{3000}' || ('\u{FF00}'..='\u{FFEF}').contains(&ch) {
            folded.extend(ch.nfkc());
        } else if let Some(rep) = uncurl(ch) {
            folded.push(rep);
        } else {
            folded.push(ch);
        }
    }
    let normalized: String = folded.nfc().collect();
    let unescaped = html_unescape(&html_unescape(&normalized));
    unescaped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn html_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'&' {
            let ch_len = utf8_len(bytes[i]);
            out.push_str(&s[i..i + ch_len]);
            i += ch_len;
            continue;
        }
        if let Some(semi) = s[i..].find(';').filter(|&p| p <= 32) {
            let entity = &s[i + 1..i + semi];
            if let Some(decoded) = decode_entity(entity) {
                out.push(decoded);
                i += semi + 1;
                continue;
            }
        }
        out.push('&');
        i += 1;
    }
    out
}

fn decode_entity(entity: &str) -> Option<char> {
    if let Some(num) = entity.strip_prefix('#') {
        let code = if let Some(hex) = num.strip_prefix(['x', 'X']) {
            u32::from_str_radix(hex, 16).ok()?
        } else {
            num.parse::<u32>().ok()?
        };
        return char::from_u32(code);
    }
    Some(match entity {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => '\u{00A0}',
        "copy" => '©',
        "reg" => '®',
        "trade" => '™',
        "hellip" => '…',
        "mdash" => '—',
        "ndash" => '–',
        _ => return None,
    })
}

fn utf8_len(first: u8) -> usize {
    match first {
        b if b < 0x80 => 1,
        b if b >> 5 == 0b110 => 2,
        b if b >> 4 == 0b1110 => 3,
        _ => 4,
    }
}

/// Load the UMT5-XXL tokenizer from a `tokenizer.json` (HF `google/umt5-xxl`).
pub fn load_tokenizer(path: impl AsRef<std::path::Path>, text_len: usize) -> Result<TextTokenizer> {
    TextTokenizer::from_file(path, umt5_tokenizer_config(text_len))
        .map_err(|e| Error::Msg(format!("wan umt5 tokenizer: {e}")))
}

fn encode_text_staged(
    root: &std::path::Path,
    cfg: &WanModelConfig,
    prompt: &str,
    neg_prompt: &str,
    skip_neg: bool,
    te_quant: Option<WanQuant>,
    on_progress: &mut dyn FnMut(mlx_gen::Progress),
) -> Result<(Array, Option<Array>)> {
    let tokenizer = load_tokenizer(root.join("tokenizer.json"), cfg.text_len)?;
    let mut w = Weights::from_file(root.join("t5_encoder.safetensors"))?;
    let enc = match te_quant {
        Some(q) => Umt5Encoder::from_weights_quantized(&mut w, cfg, q)?,
        None => Umt5Encoder::from_weights(&w, cfg)?,
    };
    let (context, context_null) = mlx_gen::gen_core::with_prompt_encoding(
        on_progress,
        || -> std::result::Result<_, mlx_gen::Error> {
            let context = enc.encode(&tokenizer, prompt)?;
            let context_null = if skip_neg {
                None
            } else {
                Some(enc.encode(&tokenizer, neg_prompt)?)
            };
            let policy = MlxExecPolicy::new();
            match &context_null {
                Some(cn) => policy.materialize_all([&context, cn])?,
                None => policy.materialize(&context)?,
            }
            Ok((context, context_null))
        },
    )?;
    Ok((context, context_null))
}

#[doc(hidden)]
pub fn encode_text_staged_for_tier(
    root: &std::path::Path,
    cfg: &WanModelConfig,
    prompt: &str,
    neg_prompt: &str,
    skip_neg: bool,
    load_quant: Option<mlx_gen::Quant>,
) -> Result<(Array, Option<Array>)> {
    encode_text_staged_for_tier_with_progress(
        root,
        cfg,
        prompt,
        neg_prompt,
        skip_neg,
        load_quant,
        &mut |_| {},
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn encode_text_staged_for_tier_with_progress(
    root: &std::path::Path,
    cfg: &WanModelConfig,
    prompt: &str,
    neg_prompt: &str,
    skip_neg: bool,
    load_quant: Option<mlx_gen::Quant>,
    on_progress: &mut dyn FnMut(mlx_gen::Progress),
) -> Result<(Array, Option<Array>)> {
    encode_text_staged(
        root,
        cfg,
        prompt,
        neg_prompt,
        skip_neg,
        crate::model::effective_te_quant(cfg, load_quant),
        on_progress,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_collapses_whitespace_and_unescapes() {
        assert_eq!(
            clean_text("  a  cat\tplaying\n piano "),
            "a cat playing piano"
        );
        assert_eq!(
            clean_text("fox &amp; hound &lt;tag&gt;"),
            "fox & hound <tag>"
        );
    }

    #[test]
    fn clean_text_folds_fullwidth_punctuation() {
        assert_eq!(clean_text("色调艳丽，过曝"), "色调艳丽,过曝");
        assert_eq!(clean_text("ＡＢＣ１２３"), "ABC123");
        assert_eq!(clean_text("100％ ＃tag"), "100% #tag");
    }

    #[test]
    fn clean_text_uncurls_quotes_and_expands_ligatures() {
        assert_eq!(clean_text("“curly” ‘quotes’"), "\"curly\" 'quotes'");
        assert_eq!(clean_text("ﬁle ﬂag office"), "file flag office");
        assert_eq!(clean_text("a — b…"), "a — b…");
    }

    #[test]
    fn clean_text_handles_numeric_entities() {
        assert_eq!(clean_text("A&#38;B"), "A&B");
        assert_eq!(clean_text("&#x41;&#x42;"), "AB");
    }
}
