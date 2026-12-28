//! Host-side tokenizer: text ↔ token ids.
//!
//! A thin wrapper over the Hugging Face `tokenizers` crate (the same Rust core `transformers`
//! wraps), so a model's `tokenizer.json` reproduces its exact token ids. This is host policy and
//! lives in `core-llm` so it is shared by every backend; backends consume ids only.

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{json, Value};
use tokenizers::tokenizer::{
    Model, NormalizedString, Normalizer, OffsetType, PreTokenizedString, PreTokenizer,
};

use crate::constraint::ConstraintDecodeTable;
use crate::error::{Error, Result};
use crate::template::PromptSegment;

/// A loaded tokenizer.
#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// The only tokens that can be a reply's markers, or `None` when a marker may be spelled out of
    /// any tokens.
    structural: Option<HashSet<u32>>,
    /// Clones share them.
    remembered: Arc<Mutex<EncodedTexts>>,
}

/// Long message texts and their tokens, the last used at the end.
type EncodedTexts = Vec<(String, Arc<[u32]>)>;

/// The shortest message text whose tokens are remembered, and how much text is at most. Every turn of
/// a conversation encodes all of its messages again, and again for each earlier position its cache
/// may be kept at: 25 to 40 ms each time for 26,000 tokens.
const REMEMBERED_MIN_BYTES: usize = 4 << 10;
const REMEMBERED_BYTES: usize = 4 << 20;

/// Stateful tokenizer decoder that emits only newly stable text for each token id.
///
/// Hugging Face decoders may need a small amount of surrounding token context to resolve spaces
/// and split UTF-8 sequences. This keeps that bounded decoder state instead of re-decoding the
/// entire generated prefix after every token.
pub struct TokenizerDecodeStream {
    tokenizer: Tokenizer,
    skip_special_tokens: bool,
    all_ids: Vec<u32>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    emitted: String,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl Tokenizer {
    /// Load from a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| Error::Load(format!("tokenizer {}: {e}", path.display())))?;
        crate::__model_input_result!(
            Ok(Self {
                inner,
                structural: None,
                remembered: Arc::default(),
            }),
            "core-llm::tokenizer::Tokenizer::from_file",
            Tokenizer,
            &[path]
        )
    }

    /// Bind the verified file bytes to the same tokenizer reader used by
    /// from_file and from_file_with_markers in manual proof receipts.
    pub(crate) fn from_pinned_file(path: &Path, sha256: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        if crate::training::sha256_bytes_hex(text.as_bytes()) != sha256 {
            return Err(Error::Load(format!(
                "tokenizer {}: expected pinned SHA-256 {sha256}",
                path.display()
            )));
        }
        crate::__model_input_result!(
            Self::from_json(&text),
            "core-llm::tokenizer::Tokenizer::from_file",
            Tokenizer,
            &[path]
        )
    }

    /// Load from an in-memory `tokenizer.json` string.
    pub fn from_json(json: &str) -> Result<Self> {
        let inner: tokenizers::Tokenizer =
            serde_json::from_str(json).map_err(|e| Error::Load(format!("tokenizer json: {e}")))?;
        Ok(Self {
            inner,
            structural: None,
            remembered: Arc::default(),
        })
    }

    /// Load a `tokenizer.json` whose chat format marks structure with control tokens only, never with
    /// text that spells them. `markers` are the ones a reply is split on: decoding keeps them even
    /// when it skips special tokens.
    pub fn from_json_with_markers(json: &str, markers: &[&str]) -> Result<Self> {
        let mut document: Value =
            serde_json::from_str(json).map_err(|e| Error::Load(format!("tokenizer json: {e}")))?;
        let mut found = std::collections::HashSet::with_capacity(markers.len());
        for token in document["added_tokens"]
            .as_array_mut()
            .into_iter()
            .flatten()
        {
            if let Some(pos) = markers
                .iter()
                .position(|marker| token["content"] == *marker)
            {
                token["special"] = Value::Bool(false);
                found.insert(pos);
            }
        }
        if found.len() != markers.len() {
            return Err(Error::Load(format!(
                "tokenizer json: not all of {markers:?} are added tokens"
            )));
        }
        let mut tokenizer = Self::from_json(&document.to_string())?;
        let added = tokenizer.inner.get_added_tokens_decoder();
        tokenizer.structural = Some(added.into_keys().collect());
        Ok(tokenizer)
    }

    /// Load a `tokenizer.json` file with [`from_json_with_markers`](Self::from_json_with_markers).
    pub(crate) fn from_file_with_markers(path: &Path, markers: &[&str]) -> Result<Self> {
        let load = || -> Result<Self> {
            let text = std::fs::read_to_string(path)?;
            Self::from_json_with_markers(&text, markers)
                .map_err(|e| Error::Load(format!("tokenizer {}: {e}", path.display())))
        };
        crate::__model_input_result!(
            load(),
            "core-llm::tokenizer::Tokenizer::from_file",
            Tokenizer,
            &[path]
        )
    }

    /// Build a native Hugging Face byte-level BPE tokenizer from a stock snapshot that ships
    /// `vocab.json`, `merges.txt`, and `tokenizer_config.json`, but no serialized
    /// `tokenizer.json`.
    ///
    /// This is deliberately a host-side reconstruction of the documented tokenizer assets, not a
    /// call into Python/Transformers. Added-token flags come from `tokenizer_config.json`, so EOS
    /// and ordinary added vocabulary retain their distinct decode behavior.
    pub fn from_hf_byte_level_bpe(
        vocab_path: impl AsRef<Path>,
        merges_path: impl AsRef<Path>,
        tokenizer_config_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let vocab_path = vocab_path.as_ref();
        let merges_path = merges_path.as_ref();
        let tokenizer_config_path = tokenizer_config_path.as_ref();
        let vocab: Value = serde_json::from_str(&std::fs::read_to_string(vocab_path)?)
            .map_err(|error| Error::Load(format!("BPE vocab {}: {error}", vocab_path.display())))?;
        if !vocab.is_object() {
            return Err(Error::Load(format!(
                "BPE vocab {} is not a JSON object",
                vocab_path.display()
            )));
        }
        let merges = std::fs::read_to_string(merges_path)?;
        let merges: Vec<Value> = merges
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(|line| Value::String(line.to_owned()))
            .collect();
        let tokenizer_config: Value = serde_json::from_str(&std::fs::read_to_string(
            tokenizer_config_path,
        )?)
        .map_err(|error| {
            Error::Load(format!(
                "BPE tokenizer config {}: {error}",
                tokenizer_config_path.display()
            ))
        })?;
        let mut added_tokens = Vec::new();
        if let Some(tokens) = tokenizer_config.get("added_tokens_decoder") {
            let tokens = tokens.as_object().ok_or_else(|| {
                Error::Load(format!(
                    "BPE tokenizer config {}: added_tokens_decoder is not an object",
                    tokenizer_config_path.display()
                ))
            })?;
            for (id, token) in tokens {
                let id = id.parse::<u64>().map_err(|_| {
                    Error::Load(format!(
                        "BPE tokenizer config {}: non-numeric added-token id {id:?}",
                        tokenizer_config_path.display()
                    ))
                })?;
                let mut token = token.as_object().cloned().ok_or_else(|| {
                    Error::Load(format!(
                        "BPE tokenizer config {}: added token {id} is not an object",
                        tokenizer_config_path.display()
                    ))
                })?;
                token.insert("id".into(), Value::from(id));
                added_tokens.push(Value::Object(token));
            }
        }
        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true,
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true,
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges,
            },
        });
        crate::__model_input_result!(
            Self::from_json(&document.to_string()),
            "core-llm::tokenizer::Tokenizer::from_hf_byte_level_bpe",
            Tokenizer,
            &[vocab_path, merges_path, tokenizer_config_path]
        )
    }

    /// Encode `text` to token ids. `add_special_tokens` controls auto BOS/EOS per the tokenizer's
    /// post-processor; special-token *strings* already present in `text` always map regardless.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let _progress =
            crate::GenerationProgressScope::enter(crate::GenerationPhase::EncodingPrompt);
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| Error::Msg(format!("encode: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode the pieces of a rendered prompt, each on its own and without automatic BOS/EOS. In a
    /// piece that is not control text, a control token's spelling becomes the ordinary tokens of
    /// that text.
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<u32>> {
        let _progress =
            crate::GenerationProgressScope::enter(crate::GenerationPhase::EncodingPrompt);
        let mut ids = Vec::new();
        for segment in segments {
            if !segment.control && segment.text.len() >= REMEMBERED_MIN_BYTES {
                ids.extend_from_slice(&self.encode_message(&segment.text)?);
                continue;
            }
            let encoded = if segment.control {
                self.inner.encode(segment.text.as_str(), false)
            } else {
                self.encode_ordinary(&segment.text)
            };
            let encoded = encoded.map_err(|e| Error::Msg(format!("encode: {e}")))?;
            ids.extend_from_slice(encoded.get_ids());
        }
        Ok(ids)
    }

    /// The tokens of a long message text: those of the last time, where it was encoded before.
    fn encode_message(&self, text: &str) -> Result<Arc<[u32]>> {
        let remembered = || {
            self.remembered
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        {
            let mut texts = remembered();
            if let Some(at) = texts.iter().position(|(known, _)| known == text) {
                texts[at..].rotate_left(1);
                return Ok(texts[texts.len() - 1].1.clone());
            }
        }
        let encoded = self.encode_ordinary(text);
        let encoded = encoded.map_err(|e| Error::Msg(format!("encode: {e}")))?;
        let ids: Arc<[u32]> = encoded.get_ids().into();
        if text.len() <= REMEMBERED_BYTES {
            let mut texts = remembered();
            texts.retain(|(known, _)| known != text);
            texts.push((text.into(), ids.clone()));
            let mut bytes: usize = texts.iter().map(|(known, _)| known.len()).sum();
            while bytes > REMEMBERED_BYTES {
                bytes -= texts.remove(0).0.len();
            }
        }
        Ok(ids)
    }

    /// The tokenizer's own pipeline without the step that looks for added tokens in the text.
    fn encode_ordinary(&self, text: &str) -> tokenizers::Result<tokenizers::Encoding> {
        let mut normalized = NormalizedString::from(text);
        if let Some(normalizer) = self.inner.get_normalizer() {
            normalizer.normalize(&mut normalized)?;
        }
        let mut pieces = PreTokenizedString::from(normalized);
        if let Some(pre_tokenizer) = self.inner.get_pre_tokenizer() {
            pre_tokenizer.pre_tokenize(&mut pieces)?;
        }
        pieces.tokenize(|piece| self.inner.get_model().tokenize(piece.get()))?;
        pieces.into_encoding(None, 0, OffsetType::Byte)
    }

    /// Whether a generated token can be, or be part of, a reply's `<think>` or `<tool_call>` marker.
    /// A model that has dedicated marker tokens may also write their spelling as plain text, which
    /// is then part of the answer. `true` for every token of a tokenizer without that distinction.
    ///
    /// Pass it to [`ThinkingSegmenter::push_token`](crate::ThinkingSegmenter::push_token) and
    /// [`ToolCallSegmenter::push_token`](crate::ToolCallSegmenter::push_token).
    pub fn is_structural(&self, id: u32) -> bool {
        self.structural.as_ref().is_none_or(|ids| ids.contains(&id))
    }

    /// Whether the loaded chat format reserves dedicated tokens for reply markers.
    pub fn has_dedicated_markers(&self) -> bool {
        self.structural.is_some()
    }

    /// Decode token ids back to text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| Error::Msg(format!("decode: {e}")))
    }

    /// Start a bounded stateful decode stream for generated token ids.
    pub fn decode_stream(&self, skip_special_tokens: bool) -> TokenizerDecodeStream {
        TokenizerDecodeStream {
            tokenizer: self.clone(),
            skip_special_tokens,
            all_ids: Vec::new(),
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            emitted: String::new(),
        }
    }

    /// Total vocabulary size (including added tokens).
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Why `other` does not share this tokenizer's vocabulary — every token string (added tokens
    /// included) mapping to the same id — or `None` when it does. The draft-model compatibility
    /// test (sc-24436): a draft's token ids are verified by the target as the target's own, so
    /// equal sizes are not enough; the first differing token (in id order) is named.
    pub fn vocabulary_mismatch(&self, other: &Tokenizer) -> Option<String> {
        let ours = self.inner.get_vocab(true);
        let theirs = other.inner.get_vocab(true);
        if ours.len() != theirs.len() {
            return Some(format!(
                "vocabulary sizes differ ({} vs {} tokens)",
                ours.len(),
                theirs.len()
            ));
        }
        let mut entries: Vec<(&String, &u32)> = ours.iter().collect();
        entries.sort_by_key(|(token, id)| (**id, (*token).clone()));
        entries
            .into_iter()
            .find_map(|(token, &id)| match theirs.get(token) {
                Some(&other_id) if other_id == id => None,
                Some(&other_id) => Some(format!(
                    "token {token:?} is id {id} in one and {other_id} in the other"
                )),
                None => Some(format!(
                    "token {token:?} (id {id}) is missing from the other vocabulary"
                )),
            })
    }

    /// Build the per-vocab decode table for constrained decoding: the literal text of each token id
    /// (empty for special ids), plus the special-id set. Run once and cache — this decodes
    /// every id in the vocabulary. Delegates to [`build_constraint_decode_table`], the single
    /// decode-table policy in the workspace.
    pub fn constraint_decode_table(&self) -> ConstraintDecodeTable {
        build_constraint_decode_table(&self.inner)
    }
}

impl TokenizerDecodeStream {
    /// Decode one token id and return only the newly stable text, when any is available.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        self.all_ids.push(id);
        let delta = tokenizers::tokenizer::step_decode_stream(
            &self.tokenizer.inner,
            id,
            self.skip_special_tokens,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|e| Error::Msg(format!("decode stream: {e}")))?;
        if let Some(delta) = &delta {
            self.emitted.push_str(delta);
        }
        Ok(delta)
    }

    /// Finish with one full-prefix decode and return any stable suffix the stream retained.
    ///
    /// This preserves the previous end-of-generation behavior for EOS and split UTF-8: a trailing
    /// replacement-character run remains withheld, while all stable decoded bytes are emitted.
    pub fn finish(&mut self) -> Result<Option<String>> {
        let decoded = self
            .tokenizer
            .decode(&self.all_ids, self.skip_special_tokens)?;
        let stable = decoded.trim_end_matches(char::REPLACEMENT_CHARACTER);
        let Some(delta) = stable.strip_prefix(&self.emitted) else {
            return Err(Error::Msg(
                "decode stream: final decode rewrote emitted text".into(),
            ));
        };
        if delta.is_empty() {
            return Ok(None);
        }
        self.emitted.push_str(delta);
        Ok(Some(delta.to_owned()))
    }
}

/// Build a [`ConstraintDecodeTable`] from a raw HF [`tokenizers::Tokenizer`].
///
/// This is **the single decode-table special-token policy for the workspace** (sc-12467): only
/// added tokens flagged `special == true` (BOS/EOS/turn markers) enter `special` and get an empty
/// `pieces[id]`. Added tokens that are *not* special (ordinary vocabulary words added post-hoc)
/// are regular content — they decode to their literal text and may appear in constrained JSON
/// output like any other token. `sceneworks-gen-core`'s `TextTokenizer::constraint_decode_table`
/// delegates here; its former private copy marked *all* added tokens special (and blanked their
/// pieces), which over-masked valid content — external consumers of that crate now see this
/// (more correct) policy.
///
/// Public-dependency note: the parameter type ties this signature to the workspace's pinned
/// `tokenizers` 0.21 line (the deliberate 0.21/0.22 split is enforced by
/// `scripts/check-workspace.py`); bumping that pin is a semver-visible change here.
pub fn build_constraint_decode_table(inner: &tokenizers::Tokenizer) -> ConstraintDecodeTable {
    let vocab = inner.get_vocab_size(true) as u32;
    let special: HashSet<u32> = inner
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, tok)| tok.special)
        .map(|(id, _)| id)
        .collect();

    let pieces = (0..vocab)
        .map(|id| {
            if special.contains(&id) {
                String::new()
            } else {
                // Partial-UTF-8 byte tokens decode to U+FFFD; acceptable inside JSON strings.
                inner.decode(&[id], false).unwrap_or_default()
            }
        })
        .collect();

    ConstraintDecodeTable::new(pieces, special)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // A minimal whitespace-split WordLevel tokenizer.json — no model file needed.
    const TINY_JSON: &str = r#"{
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { "<unk>": 0, "hello": 1, "world": 2, "foo": 3 },
            "unk_token": "<unk>"
        }
    }"#;

    fn tiny() -> Tokenizer {
        Tokenizer::from_json(TINY_JSON).unwrap()
    }

    #[test]
    fn prompt_progress_is_scoped_to_actual_tokenization() {
        use crate::{GenerationPhase, GenerationProgressObserver, TextLlmRequest};
        use std::sync::{Arc, Mutex};
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let req = TextLlmRequest {
            progress: Some(GenerationProgressObserver::new(move |phase| {
                sink.lock().unwrap().push(phase)
            })),
            ..Default::default()
        };
        let tokenizer = tiny();
        let _request = req.install_progress();
        assert_eq!(tokenizer.encode("hello world", false).unwrap(), vec![1, 2]);
        assert_eq!(
            *events.lock().unwrap(),
            vec![Some(GenerationPhase::EncodingPrompt), None]
        );
        // Detokenizing continuation text must not re-label it as prompt encoding.
        assert_eq!(tokenizer.decode(&[1, 2], false).unwrap(), "hello world");
        assert_eq!(events.lock().unwrap().len(), 2);
    }

    #[test]
    fn a_vocabulary_matches_only_token_for_token() {
        let t = tiny();
        assert_eq!(t.vocabulary_mismatch(&tiny()), None);
        // Same size, one token renamed: equal sizes are not a shared vocabulary.
        let renamed = Tokenizer::from_json(&TINY_JSON.replace("\"foo\"", "\"bar\"")).unwrap();
        let why = t.vocabulary_mismatch(&renamed).unwrap();
        assert!(why.contains("\"foo\"") && why.contains("missing"), "{why}");
        // Same tokens, two ids swapped.
        let swapped = Tokenizer::from_json(
            &TINY_JSON
                .replace("\"hello\": 1", "\"hello\": 9")
                .replace("\"world\": 2", "\"hello\": 2")
                .replace("\"hello\": 9", "\"world\": 1"),
        )
        .unwrap();
        let why = t.vocabulary_mismatch(&swapped).unwrap();
        assert!(why.contains("is id 1 in one and 2 in the other"), "{why}");
        // A different size is named as such.
        let grown =
            Tokenizer::from_json(&TINY_JSON.replace("\"foo\": 3", "\"foo\": 3, \"baz\": 4"))
                .unwrap();
        let why = t.vocabulary_mismatch(&grown).unwrap();
        assert!(why.contains("4 vs 5 tokens"), "{why}");
    }

    #[test]
    fn encode_decode_round_trip() {
        let t = tiny();
        let ids = t.encode("hello world", false).unwrap();
        assert_eq!(ids, vec![1, 2]);
        let text = t.decode(&ids, false).unwrap();
        assert!(text.contains("hello") && text.contains("world"));
    }

    /// A long message text is encoded once, with the tokens a fresh tokenizer gives it, and the texts
    /// kept for that stay within their bound.
    #[test]
    fn the_tokens_of_long_message_texts_are_remembered() {
        let t = Tokenizer::from_json(ADDED_TOKENS_JSON).unwrap();
        let kept = || -> Vec<usize> {
            let texts = t.remembered.lock().unwrap();
            texts.iter().map(|(text, _)| text.len()).collect()
        };
        let long = |words: usize| "hello <eos> world ".repeat(words);
        let (first, second) = (long(300), long(301));
        let data = |text: &str| [PromptSegment::data(text)];
        let encode = |text: &str| t.encode_segments(&data(text)).unwrap();
        for text in [&first, &second, &first] {
            let fresh = Tokenizer::from_json(ADDED_TOKENS_JSON).unwrap();
            assert_eq!(encode(text), fresh.encode_segments(&data(text)).unwrap());
        }
        assert_eq!(kept(), [second.len(), first.len()], "the last used last");
        assert!(Arc::ptr_eq(
            &t.encode_message(&first).unwrap(),
            &t.clone().encode_message(&first).unwrap()
        ));

        // Short texts are not kept, nor is the same text where its control tokens count.
        let control = t.encode_segments(&[PromptSegment::control(&*first)]);
        assert_ne!(control.unwrap(), encode(&first));
        encode("hello world");
        assert_eq!(kept(), [second.len(), first.len()]);

        // Texts that fill the bound push the oldest out; one beyond it is not kept at all.
        let large = "world ".repeat(REMEMBERED_BYTES / 6 - 1000);
        encode(&large);
        assert_eq!(kept(), [first.len(), large.len()]);
        encode(&"world ".repeat(REMEMBERED_BYTES / 6 + 1));
        assert_eq!(kept(), [first.len(), large.len()]);
    }

    #[test]
    fn decode_stream_matches_full_decode_without_quadratic_prefix_storage() {
        let t = Tokenizer::from_json(ADDED_TOKENS_JSON).unwrap();
        let ids: Vec<u32> = [1, 2, 4, 3, 5].into_iter().cycle().take(5_000).collect();
        let expected = t.decode(&ids, true).unwrap();
        let mut stream = t.decode_stream(true);
        let mut actual = String::new();
        for id in ids {
            if let Some(delta) = stream.step(id).unwrap() {
                actual.push_str(&delta);
            }
        }
        if let Some(delta) = stream.finish().unwrap() {
            actual.push_str(&delta);
        }
        assert_eq!(actual, expected);
        assert!(std::str::from_utf8(actual.as_bytes()).is_ok());
        assert!(!actual.contains("<eos>"));
    }

    #[test]
    fn constraint_table_covers_vocab() {
        let t = tiny();
        let table = t.constraint_decode_table();
        assert_eq!(table.pieces.len(), t.vocab_size());
        assert_eq!(table.pieces[1], "hello");
    }

    #[test]
    fn reconstructs_stock_byte_level_bpe_without_tokenizer_json() {
        let dir = tempfile::tempdir().unwrap();
        let vocab = dir.path().join("vocab.json");
        let merges = dir.path().join("merges.txt");
        let config = dir.path().join("tokenizer_config.json");
        fs::write(&vocab, r#"{"<|endoftext|>":0,"a":1}"#).unwrap();
        fs::write(&merges, "#version: 0.2\n").unwrap();
        fs::write(
            &config,
            r#"{"added_tokens_decoder":{"0":{"content":"<|endoftext|>","lstrip":false,"normalized":false,"rstrip":false,"single_word":false,"special":true}}}"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_hf_byte_level_bpe(vocab, merges, config).unwrap();
        assert_eq!(tokenizer.vocab_size(), 2);
        assert_eq!(tokenizer.encode("<|endoftext|>", false).unwrap(), vec![0]);
        assert_eq!(tokenizer.decode(&[0], true).unwrap(), "");
    }

    #[test]
    fn decode_stream_resolves_split_utf8_and_drops_an_incomplete_tail() {
        let dir = tempfile::tempdir().unwrap();
        let vocab = dir.path().join("vocab.json");
        let merges = dir.path().join("merges.txt");
        let config = dir.path().join("tokenizer_config.json");
        fs::write(&vocab, r#"{"<|endoftext|>":0,"Ã":1,"©":2}"#).unwrap();
        fs::write(&merges, "#version: 0.2\n").unwrap();
        fs::write(
            &config,
            r#"{"added_tokens_decoder":{"0":{"content":"<|endoftext|>","lstrip":false,"normalized":false,"rstrip":false,"single_word":false,"special":true}}}"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_hf_byte_level_bpe(vocab, merges, config).unwrap();

        let mut complete = tokenizer.decode_stream(true);
        assert_eq!(complete.step(1).unwrap(), None);
        assert_eq!(complete.step(2).unwrap().as_deref(), Some("é"));
        assert_eq!(complete.finish().unwrap(), None);

        let mut incomplete = tokenizer.decode_stream(true);
        assert_eq!(incomplete.step(1).unwrap(), None);
        assert_eq!(incomplete.finish().unwrap(), None);
    }

    // Like TINY_JSON but with added tokens: id 4 is a special added token (an EOS marker), id 5 is
    // a NON-special added token (an ordinary word added to the vocab post-hoc).
    const ADDED_TOKENS_JSON: &str = r#"{
        "version": "1.0",
        "added_tokens": [
            { "id": 4, "content": "<eos>", "single_word": false, "lstrip": false,
              "rstrip": false, "normalized": false, "special": true },
            { "id": 5, "content": "wombat", "single_word": false, "lstrip": false,
              "rstrip": false, "normalized": false, "special": false }
        ],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { "<unk>": 0, "hello": 1, "world": 2, "foo": 3 },
            "unk_token": "<unk>"
        }
    }"#;

    /// Pins the workspace decode-table special-token policy (sc-12467): only `special == true`
    /// added tokens are masked; non-special added tokens keep their literal text and are usable
    /// as JSON content. (The pre-sc-12467 gen-core copy marked ALL added tokens special, which
    /// this fixture would have caught.)
    #[test]
    fn constraint_table_masks_only_special_added_tokens() {
        let t = Tokenizer::from_json(ADDED_TOKENS_JSON).unwrap();
        let table = t.constraint_decode_table();
        assert_eq!(table.pieces.len(), 6, "vocab includes both added tokens");

        // Special added token: in the special set, no decode text.
        assert!(table.special.contains(&4), "<eos> (special=true) is masked");
        assert_eq!(table.pieces[4], "", "special tokens carry no JSON content");

        // Non-special added token: NOT masked, decodes to its literal text.
        assert!(
            !table.special.contains(&5),
            "non-special added token must not be masked as special"
        );
        assert_eq!(
            table.pieces[5], "wombat",
            "non-special added token keeps its decoded text"
        );

        // Ordinary vocab tokens are untouched.
        assert!(!table.special.contains(&1));
        assert_eq!(table.pieces[1], "hello");
    }

    #[test]
    fn frozen_qwen38_tokenizer_matches_checked_in_prompt_oracle() {
        let Some(path) = std::env::var_os("QWEN38_TOKENIZER_JSON") else {
            eprintln!("skipping: set QWEN38_TOKENIZER_JSON to the frozen tokenizer.json");
            return;
        };
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let oracle: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../docs/reference/qwen38/tokenizer_oracle.json"
        )))
        .unwrap();
        assert_eq!(
            oracle["source_revision"],
            "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
        );
        assert_eq!(
            oracle["tokenizer_sha256"],
            "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
        );
        for (name, case) in oracle["cases"].as_object().unwrap() {
            let expected: Vec<u32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as u32)
                .collect();
            let actual = tokenizer
                .encode(case["text"].as_str().unwrap(), false)
                .unwrap();
            assert_eq!(actual, expected, "frozen Qwen3.8 tokenizer case {name}");
        }
    }
}
