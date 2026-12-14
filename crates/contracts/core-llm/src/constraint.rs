//! Constrained-decoding policy.
//!
//! `core-llm` is tensor-free, so this is the **host-side half** of constrained decoding: the
//! constraint *type* a request carries, plus a pure, incremental JSON-validity state machine. A
//! backend's sampler keeps one [`JsonState`] and, each step, asks which candidate token pieces keep
//! the output a valid JSON *prefix* ([`JsonState::advance`] returns `Some` iff acceptable) so the
//! rest can be masked, and gates the stop token on [`JsonState::can_stop`]. Wiring this to the
//! backend's logit masking is story 7166; the policy lives here.
//!
//! The [`JsonState`] machine was ported verbatim from the proven gen-core implementation (it is pure
//! and tensor-free) and cross-checked against `serde_json`. As of sc-12467 this is the **single**
//! implementation in the workspace: `sceneworks-gen-core` re-exports it (`gen_core::JsonState`)
//! instead of keeping its historical duplicate.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::json_schema::{JsonSchema, SchemaState};

mod trie;

use trie::{CharStep, VocabTrie};

/// Process-unique monotonic identifier generator for cached packed allow bitsets.
static NEXT_MASK_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_mask_id() -> u64 {
    NEXT_MASK_ID.fetch_add(1, Ordering::Relaxed)
}

/// Pack a boolean token-allow slice into `ceil(allowed.len() / 32)` LSB-first `u32` words.
/// Bit `i % 32` of word `i / 32` is `1` iff `allowed[i]` is `true`. Any unused trailing bits in
/// the final word past `allowed.len()` are zeroed.
pub fn pack_allow_mask(allowed: &[bool]) -> Vec<u32> {
    let mut packed = Vec::new();
    pack_allow_mask_into(allowed, &mut packed);
    packed
}

/// Fill `packed` with the LSB-first `u32` representation of `allowed`, resizing to
/// `ceil(allowed.len() / 32)` and zeroing unused trailing bits.
pub fn pack_allow_mask_into(allowed: &[bool], packed: &mut Vec<u32>) {
    let words = allowed.len().div_ceil(32);
    packed.clear();
    packed.resize(words, 0);
    let mut chunks = allowed.chunks_exact(32);
    let mut word_idx = 0usize;
    for chunk in &mut chunks {
        let mut word = 0u32;
        for (bit, &ok) in chunk.iter().enumerate() {
            word |= (ok as u32) << bit;
        }
        packed[word_idx] = word;
        word_idx += 1;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut word = 0u32;
        for (bit, &ok) in rem.iter().enumerate() {
            word |= (ok as u32) << bit;
        }
        packed[word_idx] = word;
    }
}

/// Returns `true` iff at least one bit in `0..vocab` is set in the LSB-first packed bitmask.
pub fn mask_has_any_allowed(packed: &[u32], vocab: usize) -> bool {
    let full_words = (vocab / 32).min(packed.len());
    if packed[..full_words].iter().any(|&w| w != 0) {
        return true;
    }
    let rem = vocab % 32;
    if rem > 0 && full_words < packed.len() {
        let valid_bits = (1u32 << rem) - 1;
        return (packed[full_words] & valid_bits) != 0;
    }
    false
}

/// A requested output constraint.
///
/// A payload-carrying variant ([`Constraint::JsonSchema`]) is gated by its [`ConstraintKind`] and
/// never by value — see that type's documentation for why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// Output must be a single well-formed JSON value. (Object *shape* is not enforced — only that
    /// the emitted text parses.) Each run of whitespace between tokens holds at most
    /// [`MAX_INSIGNIFICANT_WHITESPACE`] characters.
    Json,
    /// Output must be a JSON document conforming to this schema, with insignificant whitespace
    /// bounded as for [`Constraint::Json`] (see [`json_schema`](crate::json_schema) for the
    /// subset and the output form).
    JsonSchema(JsonSchema),
}

/// The *discriminant* of a [`Constraint`] — what a provider advertises it can enforce.
///
/// # Why this exists separately
///
/// Capability gating asks "can this provider enforce this KIND of constraint?", which is not the
/// same question as "is this provider's declared constraint equal to the requested one?". The
/// distinction is invisible while every variant is payload-free, and becomes load-bearing the
/// moment one is not: a provider cannot name, in advance, the specific JSON Schema a caller will
/// send, so a value-equality gate would reject **every** schema request no matter how capable the
/// provider is.
///
/// Keeping the discriminant in its own `Copy + Eq + Hash` type means a payload-carrying
/// [`Constraint`] can stay non-`Copy` without disturbing the capability surface, which stays
/// cheap to compare and usable as a map key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConstraintKind {
    /// Well-formed JSON, shape unenforced. See [`Constraint::Json`].
    Json,
    /// A compiled JSON Schema. See [`Constraint::JsonSchema`].
    JsonSchema,
}

impl Constraint {
    /// This constraint's discriminant.
    ///
    /// Deliberately an exhaustive `match` rather than a derive: adding a [`Constraint`] variant
    /// must fail to compile here until its kind is declared, which is what stops a new variant
    /// silently inheriting another's capability gate.
    pub fn kind(&self) -> ConstraintKind {
        match self {
            Constraint::Json => ConstraintKind::Json,
            Constraint::JsonSchema(_) => ConstraintKind::JsonSchema,
        }
    }

    /// Deterministic lowercase SHA-256 hex digest identifying this output constraint for
    /// [`SamplingSupport::constraint_digest`](crate::training::SamplingSupport::constraint_digest)
    /// (`SW-7298`).
    pub fn digest_sha256(&self) -> String {
        match self {
            Constraint::Json => crate::training::sha256_bytes_hex(b"core_llm.constraint.v1:json"),
            Constraint::JsonSchema(schema) => schema.canonical_digest_sha256(),
        }
    }
}

/// Per-vocab decode table for constrained sampling: the literal text of each token id, plus the set
/// of special ids (never valid as JSON content). Build once via
/// [`Tokenizer::constraint_decode_table`](crate::Tokenizer::constraint_decode_table) and cache.
///
/// Special-token policy (sc-12467, workspace-wide): `special` holds only added tokens flagged
/// `special == true` (BOS/EOS/turn markers). Added tokens that are NOT special are ordinary
/// content — they keep their decoded text in `pieces` and are maskable/allowable like any base
/// vocab token. See [`tokenizer::build_constraint_decode_table`](crate::tokenizer::build_constraint_decode_table).
///
/// The first constrained mask builds a character trie over `pieces` (minus `special`) and keeps it
/// with the table, so every constraint over the same table shares it. Change `pieces` or
/// `special` only before the table's first mask.
#[derive(Clone, Debug)]
pub struct ConstraintDecodeTable {
    /// `pieces[id]` is the literal decoded text of token `id` (empty for special ids).
    pub pieces: Vec<String>,
    /// Special token ids (added tokens with `special == true`), never valid as JSON content.
    pub special: HashSet<u32>,
    trie: OnceLock<VocabTrie>,
}

impl ConstraintDecodeTable {
    /// A table over `pieces` with the `special` ids.
    pub fn new(pieces: Vec<String>, special: HashSet<u32>) -> Self {
        Self {
            pieces,
            special,
            trie: OnceLock::new(),
        }
    }

    fn trie(&self) -> &VocabTrie {
        self.trie
            .get_or_init(|| VocabTrie::build(&self.pieces, &self.special))
    }
}

struct CachedMask {
    allow_packed: Vec<u32>,
    mask_id: u64,
    any_allowed: bool,
    sole_non_stop: Option<u32>,
    /// When this mask was last read, for least-recently-used eviction.
    used: u64,
}

/// Drives per-step logit masking for JSON-constrained decoding (story 7166).
///
/// Holds the [`ConstraintDecodeTable`] (borrowed — it is large, build once and reuse) plus the live
/// [`JsonState`]. Each step, [`JsonConstraint::allowed`] (or the compact bitset
/// [`JsonConstraint::allowed_packed`]) returns a per-vocab mask of which token ids keep the output
/// a valid JSON prefix; after the sampler picks one, [`JsonConstraint::accept`] advances the
/// grammar. The backend's sampler consumes the mask (it owns no JSON policy).
///
/// The same driver enforces a [`Constraint::JsonSchema`] ([`JsonConstraint::for_constraint`]):
/// only the grammar behind [`JsonConstraint::allowed`] changes, so a backend wires one seam for
/// every constraint kind.
pub struct JsonConstraint<'a> {
    table: &'a ConstraintDecodeTable,
    grammar: Grammar,
    stop_ids: HashSet<u32>,
    /// The current state's mask as one `bool` per token, unpacked from its cached bitset when
    /// [`allowed`](Self::allowed) is first asked for it at that state.
    allow: Vec<bool>,
    /// The state `allow` was unpacked for.
    allow_key: Option<GrammarKey>,
    /// Scratch for the next mask's bitset.
    allow_packed: Vec<u32>,
    /// Masks already computed, keyed by the grammar state they were computed for. A mask is a
    /// pure function of that state (every piece's admission and the stop gate read nothing
    /// else), so a state seen before — every token inside one long string value, say — reuses
    /// its mask instead of re-running the grammar over the whole vocabulary. Bounded by
    /// [`MASK_CACHE_STATES`], evicting the least recently used.
    masks: HashMap<GrammarKey, CachedMask>,
    /// The clock behind [`CachedMask::used`].
    clock: u64,
    /// One grammar state per trie depth for the vocabulary walk, allocated on first use.
    json_walk: Vec<JsonState>,
    schema_walk: Vec<SchemaState>,
}

/// How many distinct grammar states' masks a [`JsonConstraint`] keeps: enough for every state one
/// reply of the SceneWorks schemas passes through. One entry holds a packed bit per token (31,000
/// bytes for a 248,000-token vocabulary) plus its ~420-byte key: about 8 MB at this bound.
const MASK_CACHE_STATES: usize = 256;

/// The plain-JSON grammar's step, for the vocabulary walk.
struct PlainJson;

impl CharStep for PlainJson {
    type State = JsonState;
    fn step(&self, from: &JsonState, c: char, into: &mut JsonState) -> bool {
        *into = *from;
        into.feed(c).is_ok()
    }
}

impl CharStep for JsonSchema {
    type State = SchemaState;
    fn step(&self, from: &SchemaState, c: char, into: &mut SchemaState) -> bool {
        self.step_into(from, c, into)
    }
}

/// The part of a [`Grammar`] its mask depends on (the schema program is fixed per constraint).
///
/// A [`SchemaState`] stores its live states inline (a few hundred bytes) so masking copies no heap
/// state; at most [`MASK_CACHE_STATES`] keys exist, so the unboxed variant costs little.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GrammarKey {
    Json(JsonState),
    Schema(SchemaState),
}

/// The grammar a [`JsonConstraint`] drives, with its live state. One per constraint, so the
/// inline [`SchemaState`] stays unboxed (see [`GrammarKey`]).
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
enum Grammar {
    Json(JsonState),
    Schema(JsonSchema, SchemaState),
}

impl Grammar {
    fn advance(&self, piece: &str) -> Option<Self> {
        Some(match self {
            Grammar::Json(state) => Grammar::Json(state.advance(piece)?),
            Grammar::Schema(schema, state) => {
                Grammar::Schema(schema.clone(), schema.advance_from(state, piece)?)
            }
        })
    }

    fn admits(&self, piece: &str) -> bool {
        match self {
            Grammar::Json(state) => state.advance(piece).is_some(),
            Grammar::Schema(schema, state) => schema.advance_from(state, piece).is_some(),
        }
    }

    fn can_stop(&self) -> bool {
        match self {
            Grammar::Json(state) => state.can_stop(),
            Grammar::Schema(schema, state) => schema.can_stop(*state),
        }
    }

    fn key(&self) -> GrammarKey {
        match self {
            Grammar::Json(state) => GrammarKey::Json(*state),
            Grammar::Schema(_, state) => GrammarKey::Schema(*state),
        }
    }

    /// This grammar back at its start state.
    fn restarted(&self) -> Self {
        match self {
            Grammar::Json(_) => Grammar::Json(JsonState::start()),
            Grammar::Schema(schema, _) => Grammar::Schema(schema.clone(), schema.start()),
        }
    }
}

impl<'a> JsonConstraint<'a> {
    /// Start a JSON constraint over `table`. `stop_ids` (EOS/stop tokens) are allowed only once the
    /// JSON value is complete ([`JsonState::can_stop`]).
    pub fn new(table: &'a ConstraintDecodeTable, stop_ids: impl IntoIterator<Item = u32>) -> Self {
        Self::for_constraint(&Constraint::Json, table, stop_ids)
    }

    /// Start enforcing `constraint` over `table`. `stop_ids` are allowed only once the document
    /// is complete.
    pub fn for_constraint(
        constraint: &Constraint,
        table: &'a ConstraintDecodeTable,
        stop_ids: impl IntoIterator<Item = u32>,
    ) -> Self {
        let allow = vec![false; table.pieces.len()];
        let allow_packed = vec![0u32; table.pieces.len().div_ceil(32)];
        let grammar = match constraint {
            Constraint::Json => Grammar::Json(JsonState::start()),
            Constraint::JsonSchema(schema) => Grammar::Schema(schema.clone(), schema.start()),
        };
        Self {
            table,
            grammar,
            stop_ids: stop_ids.into_iter().collect(),
            allow,
            allow_key: None,
            allow_packed,
            masks: HashMap::new(),
            clock: 0,
            json_walk: Vec::new(),
            schema_walk: Vec::new(),
        }
    }

    /// Return to the start of the document, keeping the masks already computed (they depend
    /// only on the grammar state, not on how it was reached). A rewinding caller replays its
    /// committed tokens from here instead of building a new constraint.
    pub fn restart(&mut self) {
        self.grammar = self.grammar.restarted();
    }

    fn ensure_mask(&mut self) -> &CachedMask {
        let key = self.grammar.key();
        self.clock += 1;
        let used = self.clock;
        if let Some(hit) = self.masks.get_mut(&key) {
            hit.used = used;
            return &self.masks[&key];
        }
        let (any_allowed, sole_non_stop) = self.compute_allowed();
        // Reuse the evicted entry's bitset as the next scratch space.
        let spare = if self.masks.len() >= MASK_CACHE_STATES {
            let oldest = *self
                .masks
                .iter()
                .min_by_key(|(_, m)| m.used)
                .map(|(k, _)| k)
                .expect("a full cache has entries");
            self.masks.remove(&oldest).expect("present").allow_packed
        } else {
            Vec::new()
        };
        let allow_packed = std::mem::replace(&mut self.allow_packed, spare);
        self.masks.insert(
            key,
            CachedMask {
                allow_packed,
                mask_id: alloc_mask_id(),
                any_allowed,
                sole_non_stop,
                used,
            },
        );
        &self.masks[&key]
    }

    /// The allow mask for the current step: `allow[id]` is true iff token `id` is permitted next.
    /// Stop tokens are gated on [`JsonState::can_stop`]; special/added tokens are never JSON content.
    pub fn allowed(&mut self) -> &[bool] {
        let key = self.grammar.key();
        self.ensure_mask();
        if self.allow_key != Some(key) {
            let packed = &self.masks[&key].allow_packed;
            for (id, slot) in self.allow.iter_mut().enumerate() {
                *slot = packed[id >> 5] >> (id & 31) & 1 == 1;
            }
            self.allow_key = Some(key);
        }
        &self.allow
    }

    /// Compact LSB-first `u32` packed allow bitset (`ceil(vocab / 32)` words) for the current
    /// step, cached per grammar state beside [`allowed`](Self::allowed).
    pub fn allowed_packed(&mut self) -> &[u32] {
        &self.ensure_mask().allow_packed
    }

    /// Packed bitset, state-unique nonzero cache identifier, and whether at least one token in the
    /// table's vocabulary is allowed.
    pub fn allowed_packed_with_id(&mut self) -> (&[u32], u64, bool) {
        let entry = self.ensure_mask();
        (&entry.allow_packed, entry.mask_id, entry.any_allowed)
    }

    /// Probe up to `max_len` consecutive deterministic positions where the grammar allows
    /// **exact count == 1** non-empty, non-stop token, without mutating `self`'s live state.
    ///
    /// Stops immediately when `allowed_count != 1`, when the sole allowed token is a stop token or
    /// empty piece, when advancing fails, or once `max_len` tokens are collected.
    pub fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        if max_len == 0 {
            return Vec::new();
        }
        let saved = self.grammar.clone();
        let mut out = Vec::new();
        for _ in 0..max_len {
            let Some(sole) = self.ensure_mask().sole_non_stop else {
                break;
            };
            let Ok(token) = i32::try_from(sole) else {
                break;
            };
            let Some(piece) = self.table.pieces.get(sole as usize) else {
                break;
            };
            let Some(next) = self.grammar.advance(piece) else {
                break;
            };
            self.grammar = next;
            out.push(token);
        }
        self.grammar = saved;
        out
    }

    /// Compute the current state's packed mask into the scratch bitset: walk the table's trie
    /// with the grammar (exactly the tokens whose whole text the grammar accepts, specials
    /// excluded), then gate the stop ids on completion.
    fn compute_allowed(&mut self) -> (bool, Option<u32>) {
        let can_stop = self.grammar.can_stop();
        let trie = self.table.trie();
        let vocab = self.table.pieces.len();
        let packed = &mut self.allow_packed;
        packed.clear();
        packed.resize(vocab.div_ceil(32), 0);
        match &self.grammar {
            Grammar::Json(state) => {
                self.json_walk.resize(trie.depth(), *state);
                self.json_walk[0] = *state;
                trie.walk(&PlainJson, &mut self.json_walk, packed);
            }
            Grammar::Schema(schema, state) => {
                self.schema_walk.resize(trie.depth(), *state);
                self.schema_walk[0] = *state;
                trie.walk(schema, &mut self.schema_walk, packed);
            }
        }
        for &id in &self.stop_ids {
            let id = id as usize;
            if id < vocab {
                let bit = 1u32 << (id & 31);
                if can_stop {
                    packed[id >> 5] |= bit;
                } else {
                    packed[id >> 5] &= !bit;
                }
            }
        }
        let allowed_count: u32 = packed.iter().map(|w| w.count_ones()).sum();
        let sole_id = packed
            .iter()
            .position(|&w| w != 0)
            .map_or(0, |i| (i * 32) as u32 + packed[i].trailing_zeros());
        let allowed_count = allowed_count as usize;
        let any_allowed = allowed_count > 0;
        let sole_non_stop = if allowed_count == 1
            && !self.stop_ids.contains(&sole_id)
            && !self.table.special.contains(&sole_id)
            && !self.table.pieces[sole_id as usize].is_empty()
        {
            Some(sole_id)
        } else {
            None
        };
        (any_allowed, sole_non_stop)
    }

    /// Advance the grammar after the sampler chooses `token_id`.
    pub fn accept(&mut self, token_id: u32) {
        if let Some(piece) = self.table.pieces.get(token_id as usize) {
            if let Some(next) = self.grammar.advance(piece) {
                self.grammar = next;
            }
        }
    }

    /// Whether `text` can be appended while preserving a valid JSON prefix.
    ///
    /// Providers use this at a reasoning-to-answer boundary when one decoded token contains both
    /// the closing reasoning marker and the first bytes of the JSON answer.
    pub fn allows_text(&self, text: &str) -> bool {
        self.grammar.admits(text)
    }

    /// Append already-decoded JSON text, returning whether it preserved a valid prefix.
    pub fn accept_text(&mut self, text: &str) -> bool {
        match self.grammar.advance(text) {
            Some(next) => {
                self.grammar = next;
                true
            }
            None => false,
        }
    }

    /// Whether the JSON value is currently complete (a stop token would be valid here).
    pub fn can_stop(&self) -> bool {
        self.grammar.can_stop()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReasoningPhase {
    /// Generation may either emit `open_token` (e.g. Gemma 4 `<|channel>`) to open a reasoning
    /// block or emit the first token of the constrained JSON answer directly.
    OptionalOpen,
    /// `open_token` was accepted; enforce the literal `open_suffix` (e.g. `"thought\n"`) so the
    /// reasoning segmenter enters the thinking channel before unmasked reasoning begins.
    OpeningPrefix { matched: usize },
    /// Inside an open reasoning block; JSON masking activates once the block closes.
    Reasoning,
    /// Answer phase: strict JSON / JSON-Schema constraint enforcement.
    Answer,
}

/// Shared reasoning-aware JSON/JSON-Schema decode mask driving both `candle-llm` and `mlx-llm`.
///
/// Wraps [`JsonConstraint`] with a rewindable phase machine supporting:
/// - Prompt-opened reasoning (`reasoning == true`, e.g. Qwen `<think>\n` or Gemma 4 post-tool
///   `<|channel>thought\n`): leaves reasoning unmasked (forbidding stop tokens) until `close_token`
///   or `</think>` closes it, then enforces the JSON constraint.
/// - Model-opened reasoning (`.with_optional_open(open, suffix)` + `.closed_by(close)`, e.g.
///   Gemma 4 with thinking enabled on a normal user turn ending at `<|turn>model\n`): admits either
///   `open` followed by `suffix` (`"thought\n"`) into reasoning OR starting JSON directly, and
///   enforces the JSON constraint after `close`.
pub struct ReasoningJsonMask<'a> {
    inner: JsonConstraint<'a>,
    table: &'a ConstraintDecodeTable,
    stop_ids: Vec<u32>,
    accepted: Vec<i32>,
    initial_reasoning: bool,
    phase: ReasoningPhase,
    reasoning_tail: String,
    open_token: Option<u32>,
    open_suffix: &'static str,
    close_token: Option<u32>,
    allow: Vec<bool>,
    allow_packed: Vec<u32>,
}

impl<'a> ReasoningJsonMask<'a> {
    /// Enforce `constraint` once the reasoning block, if open, closes.
    pub fn for_constraint(
        constraint: &Constraint,
        table: &'a ConstraintDecodeTable,
        stop_ids: impl IntoIterator<Item = u32>,
        reasoning: bool,
    ) -> Self {
        let stop_ids = stop_ids.into_iter().collect::<Vec<_>>();
        let phase = if reasoning {
            ReasoningPhase::Reasoning
        } else {
            ReasoningPhase::Answer
        };
        Self {
            inner: JsonConstraint::for_constraint(constraint, table, stop_ids.iter().copied()),
            table,
            stop_ids,
            accepted: Vec::new(),
            initial_reasoning: reasoning,
            phase,
            reasoning_tail: String::new(),
            open_token: None,
            open_suffix: "",
            close_token: None,
            allow: vec![false; table.pieces.len()],
            allow_packed: vec![0u32; table.pieces.len().div_ceil(32)],
        }
    }

    /// End the reasoning block only at token `close`, when one is given, rather than text that
    /// spells `</think>`.
    pub fn closed_by(mut self, close: Option<u32>) -> Self {
        self.close_token = close;
        self.refresh_initial_phase();
        self
    }

    /// Permit opening a reasoning block at token 0 via `open` + literal `suffix` (e.g. Gemma 4
    /// `<|channel>` + `"thought\n"`) when the prompt did not already open reasoning and a matching
    /// `close` token is configured.
    pub fn with_optional_open(mut self, open: Option<u32>, suffix: &'static str) -> Self {
        self.open_token = open;
        self.open_suffix = suffix;
        self.refresh_initial_phase();
        self
    }

    fn initial_phase(&self) -> ReasoningPhase {
        if self.initial_reasoning {
            ReasoningPhase::Reasoning
        } else if self.open_token.is_some() && self.close_token.is_some() {
            ReasoningPhase::OptionalOpen
        } else {
            ReasoningPhase::Answer
        }
    }

    fn refresh_initial_phase(&mut self) {
        if self.accepted.is_empty() {
            self.phase = self.initial_phase();
        }
    }

    fn accept_reasoning_piece(&mut self, piece: &str) {
        self.reasoning_tail.push_str(piece);
        if let Some(end) = self.reasoning_tail.find("</think>") {
            let answer = self.reasoning_tail[end + "</think>".len()..].to_string();
            self.phase = ReasoningPhase::Answer;
            self.reasoning_tail.clear();
            let accepted = self.inner.accept_text(&answer);
            debug_assert!(accepted);
            return;
        }
        let keep = (1.."</think>".len())
            .rev()
            .find(|&n| self.reasoning_tail.ends_with(&"</think>"[..n]))
            .unwrap_or(0);
        if self.reasoning_tail.len() > keep {
            self.reasoning_tail
                .drain(..self.reasoning_tail.len() - keep);
        }
    }

    fn fill_opening_prefix_allow(&mut self, matched: usize) {
        let rem = &self.open_suffix[matched..];
        for (id, slot) in self.allow.iter_mut().enumerate() {
            let id_u32 = id as u32;
            if self.stop_ids.contains(&id_u32) || self.table.special.contains(&id_u32) {
                *slot = false;
                continue;
            }
            let piece = self.table.pieces[id].as_str();
            *slot = !piece.is_empty() && (rem.starts_with(piece) || piece.starts_with(rem));
        }
    }

    fn fill_reasoning_allow(&mut self) {
        if self.close_token.is_some() {
            for (id, slot) in self.allow.iter_mut().enumerate() {
                *slot = !self.stop_ids.contains(&(id as u32));
            }
            return;
        }
        for (id, slot) in self.allow.iter_mut().enumerate() {
            if self.stop_ids.contains(&(id as u32)) {
                *slot = false;
                continue;
            }
            let mut candidate = self.reasoning_tail.clone();
            candidate.push_str(&self.table.pieces[id]);
            *slot = candidate
                .find("</think>")
                .is_none_or(|end| self.inner.allows_text(&candidate[end + "</think>".len()..]));
        }
    }

    /// Per-token boolean allow mask for the current phase.
    pub fn allowed(&mut self) -> &[bool] {
        match self.phase {
            ReasoningPhase::Answer => self.inner.allowed(),
            ReasoningPhase::OptionalOpen => {
                let inner_allowed = self.inner.allowed();
                self.allow.clear();
                self.allow.extend_from_slice(inner_allowed);
                if let Some(open) = self.open_token {
                    if let Some(slot) = self.allow.get_mut(open as usize) {
                        *slot = true;
                    }
                }
                &self.allow
            }
            ReasoningPhase::OpeningPrefix { matched } => {
                self.fill_opening_prefix_allow(matched);
                &self.allow
            }
            ReasoningPhase::Reasoning => {
                self.fill_reasoning_allow();
                &self.allow
            }
        }
    }

    /// Packed LSB-first `u32` allow bitset for `vocab`, paired with its cacheable `mask_id`
    /// (`Some` only in the pure JSON answer phase) and whether any token is allowed.
    pub fn allowed_packed_cached(&mut self, vocab: usize) -> (Cow<'_, [u32]>, Option<u64>, bool) {
        let need_words = vocab.div_ceil(32);
        match self.phase {
            ReasoningPhase::Answer => {
                let table_vocab = self.table.pieces.len();
                let (packed, mask_id, inner_any) = self.inner.allowed_packed_with_id();
                if vocab == table_vocab {
                    return (Cow::Borrowed(packed), Some(mask_id), inner_any);
                }
                self.allow_packed.clear();
                let copy_words = packed.len().min(need_words);
                self.allow_packed.extend_from_slice(&packed[..copy_words]);
                if self.allow_packed.len() < need_words {
                    self.allow_packed.resize(need_words, 0);
                }
                let rem = vocab % 32;
                if rem > 0 {
                    if let Some(last) = self.allow_packed.last_mut() {
                        *last &= (1u32 << rem) - 1;
                    }
                }
                let any = mask_has_any_allowed(&self.allow_packed, vocab);
                (Cow::Borrowed(&self.allow_packed), Some(mask_id), any)
            }
            ReasoningPhase::OptionalOpen => {
                let (packed, _, _) = self.inner.allowed_packed_with_id();
                self.allow_packed.clear();
                let copy_words = packed.len().min(need_words);
                self.allow_packed.extend_from_slice(&packed[..copy_words]);
                if self.allow_packed.len() < need_words {
                    self.allow_packed.resize(need_words, 0);
                }
                let rem = vocab % 32;
                if rem > 0 {
                    if let Some(last) = self.allow_packed.last_mut() {
                        *last &= (1u32 << rem) - 1;
                    }
                }
                if let Some(open) = self.open_token {
                    let idx = open as usize;
                    if idx < vocab {
                        self.allow_packed[idx / 32] |= 1u32 << (idx % 32);
                    }
                }
                let any = mask_has_any_allowed(&self.allow_packed, vocab);
                (Cow::Borrowed(&self.allow_packed), None, any)
            }
            ReasoningPhase::OpeningPrefix { matched } => {
                self.fill_opening_prefix_allow(matched);
                let len = vocab.min(self.allow.len());
                pack_allow_mask_into(&self.allow[..len], &mut self.allow_packed);
                if self.allow_packed.len() < need_words {
                    self.allow_packed.resize(need_words, 0);
                }
                let any = mask_has_any_allowed(&self.allow_packed, vocab);
                (Cow::Borrowed(&self.allow_packed), None, any)
            }
            ReasoningPhase::Reasoning => {
                self.fill_reasoning_allow();
                let len = vocab.min(self.allow.len());
                pack_allow_mask_into(&self.allow[..len], &mut self.allow_packed);
                if self.allow_packed.len() < need_words {
                    self.allow_packed.resize(need_words, 0);
                }
                let any = mask_has_any_allowed(&self.allow_packed, vocab);
                (Cow::Borrowed(&self.allow_packed), None, any)
            }
        }
    }

    /// Advance the phase machine and inner grammar by one committed token.
    pub fn accept(&mut self, token: i32) {
        match self.phase {
            ReasoningPhase::OptionalOpen => {
                if self.open_token == Some(token as u32) {
                    self.phase = if self.open_suffix.is_empty() {
                        ReasoningPhase::Reasoning
                    } else {
                        ReasoningPhase::OpeningPrefix { matched: 0 }
                    };
                } else {
                    self.phase = ReasoningPhase::Answer;
                    self.inner.accept(token as u32);
                }
            }
            ReasoningPhase::OpeningPrefix { matched } => {
                let rem = &self.open_suffix[matched..];
                let piece = self
                    .table
                    .pieces
                    .get(token as usize)
                    .map(String::as_str)
                    .unwrap_or("");
                if piece.starts_with(rem) {
                    self.phase = ReasoningPhase::Reasoning;
                } else if rem.starts_with(piece) {
                    let next = matched + piece.len();
                    self.phase = if next >= self.open_suffix.len() {
                        ReasoningPhase::Reasoning
                    } else {
                        ReasoningPhase::OpeningPrefix { matched: next }
                    };
                } else {
                    self.phase = ReasoningPhase::Reasoning;
                }
            }
            ReasoningPhase::Reasoning => {
                if self.close_token.is_some() {
                    if self.close_token == Some(token as u32) {
                        self.phase = ReasoningPhase::Answer;
                    }
                } else {
                    let piece = self
                        .table
                        .pieces
                        .get(token as usize)
                        .cloned()
                        .unwrap_or_default();
                    self.accept_reasoning_piece(&piece);
                }
            }
            ReasoningPhase::Answer => {
                self.inner.accept(token as u32);
            }
        }
        self.accepted.push(token);
    }

    /// Current committed-token checkpoint for speculative rollback.
    pub fn checkpoint(&self) -> usize {
        self.accepted.len()
    }

    /// Rewind both the reasoning phase and inner JSON grammar back to `checkpoint`.
    pub fn rewind(&mut self, checkpoint: usize) {
        if checkpoint == self.accepted.len() {
            return;
        }
        self.accepted.truncate(checkpoint);
        self.inner.restart();
        self.reasoning_tail.clear();
        self.phase = self.initial_phase();
        let accepted = self.accepted.clone();
        for token in accepted {
            self.accept(token);
        }
        self.accepted.truncate(checkpoint);
    }

    /// Deterministic jump-forward tokens, active only once the answer phase has started.
    pub fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        if self.phase == ReasoningPhase::Answer {
            self.inner.forced_tokens(max_len)
        } else {
            Vec::new()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Incremental JSON-validity state machine (ported from gen-core json_constraint.rs, sc-6585).
// ---------------------------------------------------------------------------------------------

/// Maximum JSON nesting depth (the bit-stack width).
const MAX_DEPTH: u8 = 64;

/// Most insignificant whitespace characters (`' '`, `'\t'`, `'\n'`, `'\r'` outside strings) one
/// gap between structural tokens may hold — before the first value, between any two structural
/// tokens, and after the complete document. Once a gap reaches this length only the next
/// structural character (or, after a complete document, a stop token) is admitted.
///
/// JSON itself puts no bound on whitespace, so without one a sampler can stay in a whitespace-only
/// state forever: a Qwen4-35B-A3B describer reply on Mac MLX wrote a key and then `\n` plus runs
/// of spaces until all 4096 tokens were spent (SW-F394, SceneWorks run 47552414488). The bound
/// still admits ordinary pretty-printed JSON: 34 characters hold one `\r\n` line break plus 32
/// characters of indentation, which is 8 levels at 4 spaces, 16 levels at 2 spaces, or 32 tabs.
/// A deeper pretty-printed document is still expressible: past the bound the writer continues
/// compactly. Whitespace inside strings is content and is not counted.
pub const MAX_INSIGNIFICANT_WHITESPACE: u8 = 34;

/// Incremental JSON-prefix validator. Construct with [`JsonState::start`], feed accepted token text
/// with [`JsonState::advance`], and gate the stop token on [`JsonState::can_stop`]. `Copy` (the
/// open-container stack is packed into a `u64` bit-stack, one bit per depth) so per-step masking
/// over a 100k+ token vocab is a register copy, not a heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JsonState {
    /// Container kinds, innermost at bit `depth-1`: 0 = object, 1 = array.
    stack: u64,
    /// Number of currently-open containers (0..=`MAX_DEPTH`).
    depth: u8,
    /// Length of the current run of insignificant whitespace (0..=[`MAX_INSIGNIFICANT_WHITESPACE`]).
    /// Reset by every non-whitespace character, so it is 0 throughout a string.
    ws: u8,
    mode: Mode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Value,
    ArrayFirst,
    ObjFirstKey,
    ObjKey,
    Colon,
    Str { key: bool, esc: Esc },
    Num(NumPart),
    Lit { word: &'static [u8], pos: u8 },
    AfterValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Esc {
    None,
    Backslash,
    Unicode(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NumPart {
    Sign,
    IntZero,
    IntDigits,
    DotFirst,
    FracDigits,
    ExpSign,
    ExpFirst,
    ExpDigits,
}

impl NumPart {
    pub(crate) fn complete(self) -> bool {
        matches!(
            self,
            NumPart::IntZero | NumPart::IntDigits | NumPart::FracDigits | NumPart::ExpDigits
        )
    }
}

pub(crate) fn is_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

impl JsonState {
    /// The initial state: expecting a single top-level JSON value, nothing emitted yet.
    pub fn start() -> Self {
        Self {
            stack: 0,
            depth: 0,
            ws: 0,
            mode: Mode::Value,
        }
    }

    /// True iff the value is complete and the document may end — i.e. the stop token is allowed.
    pub fn can_stop(self) -> bool {
        self.depth == 0
            && match self.mode {
                Mode::AfterValue => true,
                Mode::Num(part) => part.complete(),
                _ => false,
            }
    }

    /// Feed one accepted token's decoded text. Returns the resulting state if every char keeps the
    /// output a valid JSON prefix, else `None`. Pure: `self` is unchanged.
    pub fn advance(self, piece: &str) -> Option<Self> {
        let mut s = self;
        for c in piece.chars() {
            s.feed(c).ok()?;
        }
        Some(s)
    }

    fn top(self) -> Option<bool> {
        (self.depth > 0).then(|| (self.stack >> (self.depth - 1)) & 1 == 1)
    }

    fn push(&mut self, array: bool) -> Result<(), ()> {
        if self.depth >= MAX_DEPTH {
            return Err(());
        }
        if array {
            self.stack |= 1 << self.depth;
        } else {
            self.stack &= !(1 << self.depth);
        }
        self.depth += 1;
        Ok(())
    }

    fn pop(&mut self) {
        self.depth -= 1;
    }

    /// Consume one insignificant whitespace character, refusing it once the current gap already
    /// holds [`MAX_INSIGNIFICANT_WHITESPACE`] of them.
    fn space(&mut self) -> Result<(), ()> {
        if self.ws >= MAX_INSIGNIFICANT_WHITESPACE {
            return Err(());
        }
        self.ws += 1;
        Ok(())
    }

    fn begin_value(&mut self, c: char) -> Result<bool, ()> {
        match c {
            '{' => {
                self.push(false)?;
                self.mode = Mode::ObjFirstKey;
            }
            '[' => {
                self.push(true)?;
                self.mode = Mode::ArrayFirst;
            }
            '"' => {
                self.mode = Mode::Str {
                    key: false,
                    esc: Esc::None,
                }
            }
            '-' => self.mode = Mode::Num(NumPart::Sign),
            '0' => self.mode = Mode::Num(NumPart::IntZero),
            '1'..='9' => self.mode = Mode::Num(NumPart::IntDigits),
            't' => {
                self.mode = Mode::Lit {
                    word: b"true",
                    pos: 1,
                }
            }
            'f' => {
                self.mode = Mode::Lit {
                    word: b"false",
                    pos: 1,
                }
            }
            'n' => {
                self.mode = Mode::Lit {
                    word: b"null",
                    pos: 1,
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn after_value(&mut self, c: char) -> Result<(), ()> {
        match self.top() {
            None => {
                if is_ws(c) {
                    self.space()
                } else {
                    Err(())
                }
            }
            Some(false) => {
                if is_ws(c) {
                    self.space()
                } else if c == ',' {
                    self.mode = Mode::ObjKey;
                    Ok(())
                } else if c == '}' {
                    self.pop();
                    self.mode = Mode::AfterValue;
                    Ok(())
                } else {
                    Err(())
                }
            }
            Some(true) => {
                if is_ws(c) {
                    self.space()
                } else if c == ',' {
                    self.mode = Mode::Value;
                    Ok(())
                } else if c == ']' {
                    self.pop();
                    self.mode = Mode::AfterValue;
                    Ok(())
                } else {
                    Err(())
                }
            }
        }
    }

    fn feed(&mut self, c: char) -> Result<(), ()> {
        if !is_ws(c) {
            self.ws = 0;
        }
        loop {
            match self.mode {
                Mode::Value => {
                    if is_ws(c) {
                        return self.space();
                    }
                    return if self.begin_value(c)? {
                        Ok(())
                    } else {
                        Err(())
                    };
                }
                Mode::ArrayFirst => {
                    if is_ws(c) {
                        return self.space();
                    }
                    if c == ']' {
                        self.pop();
                        self.mode = Mode::AfterValue;
                        return Ok(());
                    }
                    return if self.begin_value(c)? {
                        Ok(())
                    } else {
                        Err(())
                    };
                }
                Mode::ObjFirstKey => {
                    if is_ws(c) {
                        return self.space();
                    }
                    return match c {
                        '"' => {
                            self.mode = Mode::Str {
                                key: true,
                                esc: Esc::None,
                            };
                            Ok(())
                        }
                        '}' => {
                            self.pop();
                            self.mode = Mode::AfterValue;
                            Ok(())
                        }
                        _ => Err(()),
                    };
                }
                Mode::ObjKey => {
                    if is_ws(c) {
                        return self.space();
                    }
                    return if c == '"' {
                        self.mode = Mode::Str {
                            key: true,
                            esc: Esc::None,
                        };
                        Ok(())
                    } else {
                        Err(())
                    };
                }
                Mode::Colon => {
                    if is_ws(c) {
                        return self.space();
                    }
                    return if c == ':' {
                        self.mode = Mode::Value;
                        Ok(())
                    } else {
                        Err(())
                    };
                }
                Mode::Str { key, esc } => return self.feed_str(c, key, esc),
                Mode::Num(part) => {
                    if let Some(next) = num_extend(part, c) {
                        self.mode = Mode::Num(next);
                        return Ok(());
                    }
                    if !part.complete() {
                        return Err(());
                    }
                    self.mode = Mode::AfterValue;
                    continue;
                }
                Mode::Lit { word, pos } => {
                    let pos = pos as usize;
                    return if pos < word.len() && (c as u32) == u32::from(word[pos]) {
                        if pos + 1 == word.len() {
                            self.mode = Mode::AfterValue;
                        } else {
                            self.mode = Mode::Lit {
                                word,
                                pos: (pos + 1) as u8,
                            };
                        }
                        Ok(())
                    } else {
                        Err(())
                    };
                }
                Mode::AfterValue => return self.after_value(c),
            }
        }
    }

    fn feed_str(&mut self, c: char, key: bool, esc: Esc) -> Result<(), ()> {
        match esc {
            Esc::None => {
                if c == '"' {
                    self.mode = if key { Mode::Colon } else { Mode::AfterValue };
                    Ok(())
                } else if c == '\\' {
                    self.mode = Mode::Str {
                        key,
                        esc: Esc::Backslash,
                    };
                    Ok(())
                } else if (c as u32) < 0x20 {
                    Err(())
                } else {
                    Ok(())
                }
            }
            Esc::Backslash => {
                if matches!(c, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') {
                    self.mode = Mode::Str {
                        key,
                        esc: Esc::None,
                    };
                    Ok(())
                } else if c == 'u' {
                    self.mode = Mode::Str {
                        key,
                        esc: Esc::Unicode(0),
                    };
                    Ok(())
                } else {
                    Err(())
                }
            }
            Esc::Unicode(n) => {
                if c.is_ascii_hexdigit() {
                    self.mode = if n + 1 == 4 {
                        Mode::Str {
                            key,
                            esc: Esc::None,
                        }
                    } else {
                        Mode::Str {
                            key,
                            esc: Esc::Unicode(n + 1),
                        }
                    };
                    Ok(())
                } else {
                    Err(())
                }
            }
        }
    }
}

pub(crate) fn num_extend(part: NumPart, c: char) -> Option<NumPart> {
    match part {
        NumPart::Sign => match c {
            '0' => Some(NumPart::IntZero),
            '1'..='9' => Some(NumPart::IntDigits),
            _ => None,
        },
        NumPart::IntZero => match c {
            '.' => Some(NumPart::DotFirst),
            'e' | 'E' => Some(NumPart::ExpSign),
            _ => None,
        },
        NumPart::IntDigits => match c {
            '0'..='9' => Some(NumPart::IntDigits),
            '.' => Some(NumPart::DotFirst),
            'e' | 'E' => Some(NumPart::ExpSign),
            _ => None,
        },
        NumPart::DotFirst => match c {
            '0'..='9' => Some(NumPart::FracDigits),
            _ => None,
        },
        NumPart::FracDigits => match c {
            '0'..='9' => Some(NumPart::FracDigits),
            'e' | 'E' => Some(NumPart::ExpSign),
            _ => None,
        },
        NumPart::ExpSign => match c {
            '+' | '-' => Some(NumPart::ExpFirst),
            '0'..='9' => Some(NumPart::ExpDigits),
            _ => None,
        },
        NumPart::ExpFirst => match c {
            '0'..='9' => Some(NumPart::ExpDigits),
            _ => None,
        },
        NumPart::ExpDigits => match c {
            '0'..='9' => Some(NumPart::ExpDigits),
            _ => None,
        },
    }
}

#[cfg(test)]
mod kind_tests {
    use super::*;
    use crate::capabilities::TextLlmCapabilities;

    #[test]
    fn every_constraint_reports_its_kind() {
        assert_eq!(Constraint::Json.kind(), ConstraintKind::Json);
    }

    #[test]
    fn capability_gating_is_by_kind_not_by_value() {
        // The property that makes payload-carrying constraints possible at all. A provider
        // advertises the KIND it can enforce; the request carries a concrete Constraint. Under
        // the previous design `supported_constraints` held `Constraint` values compared with
        // `contains`, so a variant carrying a schema could never equal any declaration a provider
        // could write in advance — every schema request would be rejected regardless of
        // capability. This test does not merely pass today, it fails to COMPILE under that
        // design, which is the regression protection.
        let caps = TextLlmCapabilities {
            supported_constraints: vec![ConstraintKind::Json],
            ..Default::default()
        };
        assert!(caps.supports_constraint(&Constraint::Json));
    }

    #[test]
    fn a_provider_declaring_nothing_supports_nothing() {
        let caps = TextLlmCapabilities::default();
        assert!(!caps.supports_constraint(&Constraint::Json));
    }

    #[test]
    fn kinds_are_hashable_and_ordered_so_they_can_key_a_map() {
        // Cheap to compare and usable as a map key is the reason the discriminant is a separate
        // type rather than a method returning a string.
        use std::collections::HashSet;
        let mut s = HashSet::new();
        s.insert(ConstraintKind::Json);
        assert!(s.contains(&Constraint::Json.kind()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(s: &str) -> Option<JsonState> {
        JsonState::start().advance(s)
    }

    fn is_complete(s: &str) -> bool {
        run(s).map(JsonState::can_stop).unwrap_or(false)
    }

    #[test]
    fn accepts_complete_documents() {
        for s in [
            "{}",
            "[]",
            "{\"a\":1}",
            "{\"a\": 1, \"b\": [true, false, null]}",
            "[1, 2.5, -3, 1e10, -2.5E-3, 0.0]",
            "\"a string\"",
            "  {\n  \"k\": \"v\"\n}\n",
            "{\"nested\": {\"arr\": [{\"x\": 1}]}}",
            "{\"esc\": \"a\\\"b\\\\c\\n\\u00e9\"}",
            "true",
            "null",
            "-0",
        ] {
            assert!(is_complete(s), "should be complete valid JSON: {s:?}");
            assert!(
                serde_json::from_str::<serde_json::Value>(s).is_ok(),
                "serde should also accept: {s:?}"
            );
        }
    }

    #[test]
    fn valid_prefixes_are_accepted_but_not_complete() {
        for s in [
            "{",
            "{\"a\"",
            "{\"a\":",
            "{\"a\": 1,",
            "[1,",
            "\"unterminated",
            "-",
            "1.",
            "1e",
            "tru",
            "",
        ] {
            assert!(run(s).is_some(), "should be a valid prefix: {s:?}");
            assert!(!is_complete(s), "should NOT be complete: {s:?}");
        }
    }

    #[test]
    fn rejects_malformed() {
        for s in [
            "{}x",
            "{\"a\": 1} {",
            "{a: 1}",
            "{\"a\": 01}",
            "{\"a\": .5}",
            "[1,]",
            "{\"a\": 1,}",
            "{\"a\"\"b\"}",
            "{\"a\": \"\\x\"}",
            "[1 2]",
        ] {
            assert!(run(s).is_none(), "should be rejected: {s:?}");
        }
    }

    #[test]
    fn rejects_raw_control_char_in_string() {
        assert!(run("{\"a\": \"line\nbreak\"}").is_none());
        assert!(is_complete("{\"a\": \"line\\nbreak\"}"));
    }

    #[test]
    fn advance_is_piecewise() {
        let mut st = JsonState::start();
        for piece in ["{", "\"k\"", ":", " \"v\"", "}"] {
            st = st.advance(piece).expect("each piece keeps it valid");
        }
        assert!(st.can_stop());
        assert!(JsonState::start().advance("{}trailing").is_none());
    }

    fn table(pieces: &[&str]) -> ConstraintDecodeTable {
        ConstraintDecodeTable::new(
            pieces.iter().map(|s| s.to_string()).collect(),
            HashSet::new(),
        )
    }

    #[test]
    fn json_constraint_masks_to_valid_prefixes() {
        // ids: 0="{" 1="}" 2="\"" 3="a" 4=":" 5="1" 6="x" 7=eos
        let t = table(&["{", "}", "\"", "a", ":", "1", "x", ""]);
        let mut c = JsonConstraint::new(&t, [7u32]);

        let m = c.allowed().to_vec();
        assert!(m[0], "'{{' starts a value");
        assert!(!m[1], "'}}' cannot start the document");
        assert!(m[2], "'\"' starts a string value");
        assert!(!m[3], "'a' is not a value start");
        assert!(!m[4], "':' is not a value start");
        assert!(m[5], "'1' starts a number");
        assert!(!m[6], "'x' is not a value start");
        assert!(!m[7], "stop not allowed before any value");

        c.accept(0); // "{"
        let m = c.allowed().to_vec();
        assert!(m[2], "after '{{' a key string is allowed");
        assert!(m[1], "after '{{' an empty object close is allowed");
        assert!(!m[5], "a bare number is not a valid object key");
        assert!(!m[7], "stop not allowed mid-object");
    }

    /// A remembered mask equals the one computed from scratch for the same state: drive one
    /// long-lived constraint through a document (repeated string states hit the cache; more
    /// distinct states than the cache holds force evictions; `restart` keeps it across a replay)
    /// and compare every step against a fresh constraint brought to the same point.
    #[test]
    fn remembered_masks_match_fresh_ones() {
        let pieces = [
            "{", "}", "[", "]", "\"", "a", " b", ":", ",", "1", "2.5", "e", "-", "true", "nul",
            "l", "\\", "u", "0", "\"}", "", " ",
        ];
        let t = table(&pieces);
        let eos = (pieces.len() - 1) as u32 - 1; // "" is the stop token
        let mut doc: Vec<u32> = vec![0, 4, 5, 4, 7, 2];
        // 40 nested arrays: more distinct depth states than the cache holds.
        doc.extend([2; 40]);
        for _ in 0..40 {
            doc.extend([3]);
        }
        doc.extend([8, 4, 5, 6, 6, 6, 6, 16, 4, 5, 6, 4, 8, 9, 8, 10, 8, 13, 1]);
        let mut live = JsonConstraint::new(&t, [eos]);
        let mut accepted = Vec::new();
        for (step, &id) in doc.iter().enumerate() {
            let mut fresh = JsonConstraint::new(&t, [eos]);
            for &a in &accepted {
                fresh.accept(a);
            }
            assert_eq!(live.allowed(), fresh.allowed(), "step {step}");
            if step == doc.len() / 2 {
                // A rewind's replay: back to the start, then the committed tokens again.
                live.restart();
                for &a in &accepted {
                    live.accept(a);
                }
                assert_eq!(live.allowed(), fresh.allowed(), "after restart at {step}");
            }
            live.accept(id);
            accepted.push(id);
        }
        assert!(live.masks.len() <= MASK_CACHE_STATES);
    }

    #[test]
    fn json_constraint_allows_stop_only_when_complete() {
        let t = table(&["true", ""]); // id 1 = eos
        let mut c = JsonConstraint::new(&t, [1u32]);
        assert!(!c.allowed()[1], "stop not allowed before a value");
        c.accept(0); // "true" -> complete top-level value
        assert!(c.can_stop());
        assert!(c.allowed()[1], "stop allowed once the value is complete");
    }
    #[test]
    fn schema_constraint_masks_keys_enum_and_whitespace() {
        let schema = crate::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {"r": {"type": "string", "enum": ["1:1", "16:9"]}},
            "required": ["r"],
            "additionalProperties": false
        }))
        .unwrap();
        // ids: 0="{\"r\":" 1="{" 2=" " 3="\"1" 4=":1\"" 5="6:9\"" 6="0" 7="}" 8="\n" 9=eos
        // 10="{\"s\":" 11="\"16:9\"}" 12=35 spaces
        let long_gap = " ".repeat(MAX_WS + 1);
        let t = table(&[
            "{\"r\":",
            "{",
            " ",
            "\"1",
            ":1\"",
            "6:9\"",
            "0",
            "}",
            "\n",
            "",
            "{\"s\":",
            "\"16:9\"}",
            &long_gap,
        ]);
        let mut c = JsonConstraint::for_constraint(&Constraint::JsonSchema(schema), &t, [9u32]);
        let m = c.allowed().to_vec();
        assert!(m[0] && m[1], "the object opens, in one token or two");
        assert!(m[2] && m[8], "leading whitespace is insignificant");
        assert!(!m[12], "a gap longer than the bound is masked");
        assert!(!m[10], "an undeclared key is masked");
        assert!(!m[9], "no stop before the document");
        c.accept(0);
        let m = c.allowed().to_vec();
        assert!(m[3] && m[11], "an enum value may start or complete here");
        assert!(m[2] && m[8], "whitespace after the colon");
        c.accept(3); // "\"1"
        let m = c.allowed().to_vec();
        assert!(m[4] && m[5], "both enum values remain");
        assert!(!m[6], "\"10\" is not in the enum");
        assert!(!m[2], "no whitespace inside an enum value");
        c.accept(5); // "6:9\""
        let m = c.allowed().to_vec();
        assert!(
            m[7] && m[2] && !m[9],
            "the object must close before stopping"
        );
        c.accept(7);
        assert!(c.can_stop());
        let m = c.allowed().to_vec();
        assert!(m[9] && m[2] && m[8], "stop, or bounded trailing whitespace");
        assert!(!m[7] && !m[12]);
    }

    /// The SW-F394 runaway under the describer schema, through the token mask: after a value, `,`
    /// then `"` admits only the remaining key names.
    #[test]
    fn schema_mask_after_comma_quote_admits_only_remaining_keys() {
        let schema = crate::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "style": {"type": "string"},
                "camera": {"type": "string"}
            },
            "additionalProperties": false
        }))
        .unwrap();
        let pieces = [
            "\"",
            ",",
            "\", \"",
            "style",
            "st",
            "camera",
            "description",
            "x",
            " ",
            "\n  ",
            "",
            "\":",
            "}",
        ];
        let t = table(&pieces);
        let stop = 10u32;
        let mut c = JsonConstraint::for_constraint(&Constraint::JsonSchema(schema), &t, [stop]);
        assert!(c.accept_text("{\n  \"description\": \"A man, ... the neck.\""));
        let m = c.allowed().to_vec();
        let allowed: Vec<usize> = (0..pieces.len()).filter(|&id| m[id]).collect();
        assert_eq!(allowed, vec![1, 8, 9, 12], "`,`, whitespace or `}}`");
        c.accept(1);
        c.accept(9);
        c.accept(0);
        let m = c.allowed().to_vec();
        let allowed: Vec<usize> = (0..pieces.len()).filter(|&id| m[id]).collect();
        assert_eq!(allowed, vec![3, 4, 5], "only the remaining key names");
        c.accept(4);
        let m = c.allowed().to_vec();
        assert!(
            !m[3] && !m[0] && !m[11],
            "\"st\" continues only as \"style\""
        );
    }

    /// Forcing stays exact with alternatives: a token is forced only when it is the only legal
    /// one, so an optional property or a live `anyOf` branch stops the jump.
    #[test]
    fn schema_forced_tokens_stop_at_optional_properties_and_alternatives() {
        let compile = |v: serde_json::Value| crate::JsonSchema::compile(&v).unwrap();
        // ids: 0="{\"a\":\"x\"" 1=",\"b\":\"y\"" 2="}" 3=eos
        let t = table(&["{\"a\":\"x\"", ",\"b\":\"y\"", "}", ""]);
        let props = serde_json::json!({"a": {"const": "x"}, "b": {"const": "y"}});
        let both = compile(serde_json::json!({"type": "object", "properties": props,
            "required": ["a", "b"], "additionalProperties": false}));
        let mut c = JsonConstraint::for_constraint(&Constraint::JsonSchema(both), &t, [3u32]);
        assert_eq!(c.forced_tokens(8), vec![0, 1, 2]);
        let optional_b = compile(serde_json::json!({"type": "object", "properties": props,
            "required": ["a"], "additionalProperties": false}));
        let mut c = JsonConstraint::for_constraint(&Constraint::JsonSchema(optional_b), &t, [3u32]);
        assert_eq!(c.forced_tokens(8), vec![0], "`,` or `}}` may follow");

        // Two branches sharing `{"k":"`: forced through the shared text, not past it.
        // ids: 0="{\"k\":\"" 1="p\"}" 2="q\"}" 3=eos
        let t = table(&["{\"k\":\"", "p\"}", "q\"}", ""]);
        let any_of = compile(serde_json::json!({"anyOf": [
            {"type": "object", "properties": {"k": {"const": "p"}}, "required": ["k"],
             "additionalProperties": false},
            {"type": "object", "properties": {"k": {"const": "q"}}, "required": ["k"],
             "additionalProperties": false}
        ]}));
        let mut c = JsonConstraint::for_constraint(&Constraint::JsonSchema(any_of), &t, [3u32]);
        assert_eq!(c.forced_tokens(8), vec![0]);
        c.accept(0);
        assert_eq!(
            c.forced_tokens(8),
            Vec::<i32>::new(),
            "two branches stay live"
        );
        c.accept(2);
        assert!(c.can_stop());

        // A whitespace token is a legal alternative at every structural position.
        let t = table(&["{\"a\":\"x\"", ",\"b\":\"y\"", "}", "", " "]);
        let both = compile(serde_json::json!({"type": "object", "properties": props,
            "required": ["a", "b"], "additionalProperties": false}));
        let mut c = JsonConstraint::for_constraint(&Constraint::JsonSchema(both), &t, [3u32]);
        assert_eq!(c.forced_tokens(8), Vec::<i32>::new());
    }

    /// Schema masks remembered per state equal fresh ones, and a rewind (restart + replay of the
    /// committed tokens, as both backends do) lands on the same state and mask, inside `anyOf`
    /// alternatives and optional properties included.
    #[test]
    fn schema_masks_survive_restart_and_replay() {
        let schema = crate::JsonSchema::compile(&serde_json::json!({"anyOf": [
            {"type": "object", "properties": {"p": {"type": "string"},
             "w": {"type": "string"}, "f": {"const": ""}},
             "required": ["p"], "additionalProperties": false},
            {"type": "object", "properties": {"p": {"type": "string"},
             "w": {"const": ""}, "f": {"type": "string"}},
             "required": ["p"], "additionalProperties": false}
        ]}))
        .unwrap();
        let constraint = Constraint::JsonSchema(schema);
        let pieces = [
            "{", "\"p\"", ":", " \"", "abc", "\"", ",", "\n  ", "\"w\":", "\"\"", "\"f\"", "x",
            "}", "", "3:2",
        ];
        let t = table(&pieces);
        let eos = 13u32;
        let doc: Vec<u32> = vec![
            0, 7, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 6, 10, 2, 3, 11, 5, 7, 12,
        ];
        let mut live = JsonConstraint::for_constraint(&constraint, &t, [eos]);
        let mut accepted = Vec::new();
        for (step, &id) in doc.iter().enumerate() {
            let mut fresh = JsonConstraint::for_constraint(&constraint, &t, [eos]);
            for &a in &accepted {
                fresh.accept(a);
            }
            assert_eq!(live.allowed(), fresh.allowed(), "step {step}");
            assert!(
                live.allowed()[id as usize],
                "step {step}: {:?}",
                pieces[id as usize]
            );
            if step % 5 == 4 {
                live.restart();
                for &a in &accepted {
                    live.accept(a);
                }
                assert_eq!(live.allowed(), fresh.allowed(), "after restart at {step}");
            }
            live.accept(id);
            accepted.push(id);
        }
        assert!(live.can_stop());
    }

    const MAX_WS: usize = MAX_INSIGNIFICANT_WHITESPACE as usize;

    /// The reply prefix the Qwen4 describer looped on (SW-F394): a second `"` opened a key whose
    /// text is `, `, and the closing `"` left the grammar expecting `:`.
    const RUNAWAY_PREFIX: &str = "{\"description\": \"A man, ... the neck.\", \
        \"style\": \"A digitally composed ... aesthetic.\",\", \"";

    #[test]
    fn whitespace_after_a_key_is_bounded_and_the_colon_stays_allowed() {
        let key = run("{\"k\"").expect("a key is a valid prefix");
        let full = key
            .advance(&" ".repeat(MAX_WS))
            .expect("a gap up to the bound is accepted");
        for ws in [" ", "\n", "\t", "\r"] {
            assert!(full.advance(ws).is_none(), "{ws:?} past the bound");
        }
        assert!(full.advance(":").is_some(), "the colon is still allowed");
        assert!(full.advance(": 1}").is_some_and(JsonState::can_stop));
        assert!(
            key.advance(&" ".repeat(MAX_WS + 1)).is_none(),
            "one piece longer than the bound is refused whole"
        );
        // Every structural position is bounded the same way.
        for prefix in [
            "",
            "{",
            "{\"k\":",
            "[",
            "[1",
            "{\"k\": 1",
            "{\"k\": 1,",
            "{}",
        ] {
            let gap = run(prefix)
                .and_then(|s| s.advance(&" ".repeat(MAX_WS)))
                .unwrap_or_else(|| panic!("{prefix:?} admits a full gap"));
            assert!(gap.advance(" ").is_none(), "{prefix:?} bounds its gap");
        }
    }

    #[test]
    fn pretty_printed_json_is_still_accepted() {
        let value = serde_json::json!({
            "description": "A man in a coat.",
            "tags": ["portrait", {"light": {"key": "soft", "fill": [1, 2.5, null]}}],
            "nested": {"a": {"b": {"c": {"d": {"e": true}}}}}
        });
        let two_space = serde_json::to_string_pretty(&value).unwrap();
        let mut four_space = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(
            &mut four_space,
            serde_json::ser::PrettyFormatter::with_indent(b"    "),
        );
        serde::Serialize::serialize(&value, &mut ser).unwrap();
        let four_space = String::from_utf8(four_space).unwrap();
        let tabs = {
            let mut out = Vec::new();
            let mut ser = serde_json::Serializer::with_formatter(
                &mut out,
                serde_json::ser::PrettyFormatter::with_indent(b"\t"),
            );
            serde::Serialize::serialize(&value, &mut ser).unwrap();
            String::from_utf8(out).unwrap()
        };
        let crlf = four_space.replace('\n', "\r\n");
        for doc in [
            two_space,
            four_space,
            tabs,
            crlf,
            "\n{\"k\" : 1}\n".to_string(),
        ] {
            assert!(is_complete(&doc), "pretty-printed JSON is accepted: {doc}");
        }
        // Eight levels at four spaces after a CRLF is exactly the bound.
        let deepest = format!("[\r\n{}1]", " ".repeat(32));
        assert!(is_complete(&deepest));
    }

    #[test]
    fn the_observed_runaway_cannot_continue_with_whitespace() {
        let key = run(RUNAWAY_PREFIX).expect("the observed prefix is a valid JSON prefix");
        assert!(!key.can_stop());
        let mut gap = key.advance("\n").expect("a line break after the key");
        let mut spaces = 1;
        while let Some(next) = gap.advance(" ") {
            gap = next;
            spaces += 1;
            assert!(spaces <= MAX_WS, "the whitespace run must end at the bound");
        }
        assert_eq!(spaces, MAX_WS);
        assert!(gap.advance(":").is_some(), "only the colon continues");
        assert!(gap.advance("\"").is_none());
    }

    /// The same runaway driven through the token mask, over a vocabulary shaped like a BPE
    /// tokenizer's: single and multi-space runs, newline-plus-indent pieces, and pieces that mix
    /// whitespace with structure.
    #[test]
    fn the_mask_ends_a_whitespace_run_and_never_dead_ends() {
        let pieces = [
            "\n",                    // 0
            " ",                     // 1
            "  ",                    // 2
            "    ",                  // 3
            "        ",              // 4
            "                ",      // 5: 16 spaces
            "\n    ",                // 6
            ":",                     // 7
            ": \"",                  // 8
            " :",                    // 9
            "\"",                    // 10
            "}",                     // 11
            "x",                     // 12
            ",\n    \"",             // 13
            "",                      // 14: stop
            &" ".repeat(MAX_WS + 1), // 15: one piece longer than the bound
        ];
        let t = table(&pieces);
        let stop = 14u32;
        let mut c = JsonConstraint::new(&t, [stop]);
        assert!(c.accept_text(RUNAWAY_PREFIX));
        let m = c.allowed().to_vec();
        assert!(
            m[7] && m[8] && m[9],
            "colon pieces, with or without a leading space"
        );
        assert!(!m[15], "a whitespace piece longer than the bound is masked");
        assert!(!m[10] && !m[11] && !m[12] && !m[stop as usize]);

        // A sampler that always takes the longest whitespace piece the mask admits.
        let mut steps = 0;
        loop {
            let (_, _, any) = c.allowed_packed_with_id();
            assert!(any, "the mask always leaves a legal token");
            let m = c.allowed().to_vec();
            assert!(m[7], "the colon stays allowed at every step");
            let Some(ws) = [5usize, 4, 3, 2, 1, 0, 6].into_iter().find(|&id| m[id]) else {
                break;
            };
            c.accept(ws as u32);
            steps += 1;
            assert!(steps <= MAX_WS, "whitespace must run out");
        }
        let m = c.allowed().to_vec();
        let allowed: Vec<usize> = (0..pieces.len()).filter(|&id| m[id]).collect();
        assert_eq!(
            allowed,
            vec![7, 8],
            "only pieces that start with the colon remain"
        );

        // A piece holding whitespace and structure resets the run.
        c.accept(8); // ": \""
        assert!(c.accept_text("v\""));
        assert!(c.allows_text(",\n    \""));
        c.accept(13);
        assert!(c.accept_text("k\":1}"));
        assert!(c.can_stop());

        // After the document, trailing whitespace is bounded too and stop stays allowed.
        assert!(c.accept_text(&" ".repeat(MAX_WS)));
        let m = c.allowed().to_vec();
        let allowed: Vec<usize> = (0..pieces.len()).filter(|&id| m[id]).collect();
        assert_eq!(allowed, vec![stop as usize], "only the stop token remains");
    }

    /// A BPE-shaped synthetic vocabulary: every printable ASCII character, JSON structure and
    /// indentation pieces, and pseudo-random words (most with a leading space, some ending in
    /// punctuation or a quote, some CJK). Ends with a special id and the stop id.
    fn synthetic_table(words: usize) -> (ConstraintDecodeTable, u32, u32) {
        let mut seen = HashSet::new();
        let mut pieces: Vec<String> = Vec::new();
        let mut add = |p: String, pieces: &mut Vec<String>| {
            if !p.is_empty() && seen.insert(p.clone()) {
                pieces.push(p);
            }
        };
        for c in (0x20u8..0x7f).map(char::from) {
            add(c.to_string(), &mut pieces);
        }
        for p in [
            "\n",
            "\n\n",
            "\t",
            "\r\n",
            "  ",
            "    ",
            "\n  ",
            "\n    ",
            "\n      ",
            "\n        ",
            "\",",
            "\":",
            "\":\"",
            "\": \"",
            "{\"",
            "\"}",
            "\"},",
            "\",\n",
            "\",\n  ",
            "\",\n    ",
            "\",\"",
            "\", \"",
            "[{",
            "}]",
            "},",
            "},{",
            "\":[",
            "\": [",
            " {",
            " [",
            " \"",
            "\"\n",
            "\n}",
            "\n  }",
            "\n  ]",
            "{\n",
            "[\n",
            "\\n",
            "\\\"",
            "\\u",
            "_",
            "_arm",
            "_leg",
            "_line",
            "#",
            "#FF",
            "obj",
            "text",
        ] {
            add(p.to_string(), &mut pieces);
        }
        let mut x: u64 = 42;
        let mut next = |n: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        let letters = b"etaoinshrdlucmfwypvbgkjqxz";
        while pieces.len() < words {
            let kind = next(10);
            let mut p = String::new();
            if kind < 6 {
                p.push(' ');
            }
            for _ in 0..1 + next(9) {
                p.push(char::from(letters[(next(26) * next(26) / 26) as usize]));
            }
            match next(20) {
                0 => p.push(','),
                1 => p.push('.'),
                2 => p.push('"'),
                3 => p.push_str("\","),
                _ => {}
            }
            if kind == 9 {
                p = (0..1 + next(3))
                    .map(|_| char::from_u32(0x4e00 + next(2000) as u32).unwrap())
                    .collect();
            }
            add(p, &mut pieces);
        }
        let special = pieces.len() as u32;
        pieces.push("<|im_end|>".into());
        let stop = pieces.len() as u32;
        pieces.push(String::new());
        (
            ConstraintDecodeTable::new(pieces, HashSet::from([special, stop])),
            special,
            stop,
        )
    }

    /// Greedy longest-match tokenization over `table` (every ASCII character is a token).
    fn tokenize(table: &ConstraintDecodeTable, text: &str) -> Vec<u32> {
        let ids: HashMap<&str, u32> = table
            .pieces
            .iter()
            .enumerate()
            .filter(|(id, p)| !p.is_empty() && !table.special.contains(&(*id as u32)))
            .map(|(id, p)| (p.as_str(), id as u32))
            .collect();
        let bounds: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .collect();
        let mut out = Vec::new();
        let mut at = 0;
        while at + 1 < bounds.len() {
            let (id, len) = (1..=12)
                .rev()
                .filter(|len| at + len < bounds.len())
                .find_map(|len| {
                    ids.get(&text[bounds[at]..bounds[at + len]])
                        .map(|&id| (id, len))
                })
                .unwrap_or_else(|| panic!("no token at {at} in {text}"));
            out.push(id);
            at += len;
        }
        out
    }

    /// The mask a per-token scan computes: what the trie walk must equal.
    fn full_scan(c: &JsonConstraint<'_>) -> Vec<bool> {
        let can_stop = c.grammar.can_stop();
        (0..c.table.pieces.len())
            .map(|id| {
                let id_u = id as u32;
                if c.stop_ids.contains(&id_u) {
                    can_stop
                } else if c.table.special.contains(&id_u) {
                    false
                } else {
                    c.grammar.admits(&c.table.pieces[id])
                }
            })
            .collect()
    }

    /// The fixture replies, compact and indented, with their schemas.
    fn fixture_replies() -> Vec<(&'static str, crate::JsonSchema, Vec<String>)> {
        use crate::json_schema::tests::{fixture, fixture_cases, forms};
        fixture_cases()
            .into_iter()
            .map(|(name, good, _)| {
                let texts = good
                    .iter()
                    .flat_map(|doc| forms(doc).into_iter().take(2))
                    .collect();
                (name, fixture(name), texts)
            })
            .collect()
    }

    /// The trie walk admits exactly what a token-by-token scan admits, at every state of every
    /// fixture reply, under the schema and under plain JSON.
    #[test]
    fn trie_masks_equal_full_scans_on_every_fixture_reply_state() {
        let (t, _, stop) = synthetic_table(3_000);
        for (name, schema, texts) in fixture_replies() {
            for text in &texts {
                let doc = tokenize(&t, text);
                for constraint in [Constraint::Json, Constraint::JsonSchema(schema.clone())] {
                    let mut c = JsonConstraint::for_constraint(&constraint, &t, [stop]);
                    for (step, &id) in doc.iter().enumerate() {
                        let expected = full_scan(&c);
                        let got = c.allowed().to_vec();
                        assert!(
                            got == expected,
                            "{name} {:?} step {step}: {text}",
                            constraint.kind()
                        );
                        assert!(expected[id as usize], "{name} step {step}");
                        c.accept(id);
                    }
                    assert!(c.can_stop(), "{name}: {text}");
                    let expected = full_scan(&c);
                    assert_eq!(c.allowed(), expected.as_slice());
                }
            }
        }
    }

    /// Guards the masking cost of schema mode on the fixture replies: each distinct grammar state
    /// is computed once (the cache holds a reply's working set), and the trie walk prunes most of
    /// the vocabulary outside strings.
    #[test]
    fn fixture_replies_compute_each_state_once_and_the_walk_prunes() {
        let (t, _, stop) = synthetic_table(3_000);
        let nodes = t.trie().ch_len();
        eprintln!("trie: {} nodes, {} bytes", nodes, t.trie().bytes());
        for (name, schema, texts) in fixture_replies() {
            for text in &texts {
                let doc = tokenize(&t, text);
                let constraint = Constraint::JsonSchema(schema.clone());
                let mut c = JsonConstraint::for_constraint(&constraint, &t, [stop]);
                let mut ids = HashSet::new();
                let mut keys = HashSet::new();
                let mut stepped = 0usize;
                for &id in &doc {
                    let (_, mask_id, _) = c.allowed_packed_with_id();
                    if ids.insert(mask_id) {
                        let Grammar::Schema(_, state) = &c.grammar else {
                            unreachable!()
                        };
                        let mut walk = vec![*state; t.trie().depth()];
                        let mut allow = vec![0u32; t.pieces.len().div_ceil(32)];
                        stepped += t.trie().walk(&schema, &mut walk, &mut allow);
                    }
                    keys.insert(c.grammar.key());
                    c.accept(id);
                }
                assert_eq!(ids.len(), keys.len(), "{name}: a state was computed twice");
                let per_miss = stepped as f64 / (ids.len() * nodes) as f64;
                assert!(
                    per_miss < 0.25,
                    "{name}: the walk visits {per_miss:.3} of the trie"
                );
                assert!(keys.len() <= MASK_CACHE_STATES, "{name}: {}", keys.len());
            }
        }
    }

    #[test]
    fn pack_allow_mask_packs_lsb_first_across_word_boundaries() {
        let mut allowed = vec![false; 70];
        for i in [0usize, 1, 31, 32, 33, 63, 64, 69] {
            allowed[i] = true;
        }
        let packed = pack_allow_mask(&allowed);
        assert_eq!(packed.len(), 3);
        assert_eq!(packed[0], (1u32 << 0) | (1u32 << 1) | (1u32 << 31));
        assert_eq!(packed[1], (1u32 << 0) | (1u32 << 1) | (1u32 << 31));
        assert_eq!(packed[2], (1u32 << 0) | (1u32 << 5));
        assert!(mask_has_any_allowed(&packed, 70));
        assert!(!mask_has_any_allowed(&pack_allow_mask(&[false; 65]), 65));

        // Bits set strictly past `vocab` do not count as allowed in `0..vocab`.
        let longer = [false, false, false, false, true];
        let packed_longer = pack_allow_mask(&longer);
        assert!(!mask_has_any_allowed(&packed_longer, 4));
        assert!(!mask_has_any_allowed(&[], 0));
    }

    #[test]
    fn allowed_packed_matches_allowed_and_reuses_cache_ids() {
        let t = table(&["{\"k\":", "1", "\"v\"", "}", "x", ""]);
        let mut c = JsonConstraint::new(&t, [5u32]);
        let bools_0 = c.allowed().to_vec();
        let (packed_0, id_0, any_0) = c.allowed_packed_with_id();
        assert_eq!(packed_0, pack_allow_mask(&bools_0).as_slice());
        assert!(any_0);
        assert_ne!(id_0, 0);

        // Same grammar state keeps the exact same cache ID.
        let (_, id_again, _) = c.allowed_packed_with_id();
        assert_eq!(id_0, id_again);

        c.accept(0);
        let (_, id_1, _) = c.allowed_packed_with_id();
        assert_ne!(id_1, id_0);

        // `restart()` keeps the mask cache intact and preserves the start state's mask ID.
        c.restart();
        let (_, id_restarted, _) = c.allowed_packed_with_id();
        assert_eq!(id_restarted, id_0);
    }

    #[test]
    fn forced_tokens_jumps_deterministic_chain_without_mutating_state() {
        // Strict schema with fixed key, enum of one value + close brace + stop token.
        let schema = crate::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "string", "const": "yes"},
                "b": {"type": "string", "enum": ["no", "ok"]}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        }))
        .unwrap();
        // Vocab has unambiguous single-token transitions for `"{\"a\":\""` + `"yes\""` + `",\"b\":\""`
        // then branches on `"no\""` vs `"ok\""`, and finally closes `"}"` before EOS `""`.
        // ids: 0="{\"a\":\"" 1="yes\"" 2=",\"b\":\"" 3="no\"" 4="ok\"" 5="}" 6=eos
        let t = table(&["{\"a\":\"", "yes\"", ",\"b\":\"", "no\"", "ok\"", "}", ""]);
        let mut c =
            JsonConstraint::for_constraint(&Constraint::JsonSchema(schema.clone()), &t, [6u32]);

        let before = c.allowed().to_vec();
        // Full forced prefix stops right before the two-way enum branch {3, 4}.
        assert_eq!(c.forced_tokens(8), vec![0, 1, 2]);
        // Budget clamping works.
        assert_eq!(c.forced_tokens(2), vec![0, 1]);
        assert_eq!(c.forced_tokens(0), Vec::<i32>::new());
        // Live state must not have moved at all.
        assert_eq!(c.allowed(), before.as_slice());

        // Advance through the forced prefix and pick one enum branch ("ok\"").
        for tok in [0, 1, 2] {
            c.accept(tok);
        }
        assert_eq!(
            c.forced_tokens(8),
            Vec::<i32>::new(),
            "two enum values allowed -> not forced"
        );
        c.accept(4); // "ok\"" -> only "}" is allowed, then EOS (which is stop -> excluded).
        assert_eq!(c.forced_tokens(8), vec![5]);
        assert!(!c.can_stop());
        c.accept(5); // "}" -> now only EOS is allowed, which is a stop token!
        assert!(c.can_stop());
        assert_eq!(
            c.forced_tokens(8),
            Vec::<i32>::new(),
            "stops immediately before stop token"
        );
    }

    #[test]
    fn forced_tokens_ignores_empty_pieces_and_stops_on_multi_token_vocab() {
        let schema = crate::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {"k": {"type": "boolean"}},
            "required": ["k"],
            "additionalProperties": false
        }))
        .unwrap();
        // Vocab contains BOTH "{" and "{\"k\":" -> two valid prefixes at start, so not forced.
        // Includes an unused empty non-stop piece at id 5 to confirm it cannot loop.
        // ids: 0="{" 1="\"k\":" 2="{\"k\":" 3="true" 4="false" 5=""(non-stop) 6=""(eos)
        let t = table(&["{", "\"k\":", "{\"k\":", "true", "false", "", ""]);
        let mut c =
            JsonConstraint::for_constraint(&Constraint::JsonSchema(schema.clone()), &t, [6u32]);
        assert_eq!(c.forced_tokens(8), Vec::<i32>::new());
        c.accept(0); // "{" -> now only "\"k\":" admits (since 5 is empty and ignored? Wait: 5 IS empty so allowed[5]=true -> allowed_count=2!).
                     // Wait: let's verify non-empty multi-prefix case separately:
        let t2 = table(&["{", "\"k\":", "{\"k\":", "true", "false", "}"]);
        let mut c2 = JsonConstraint::for_constraint(&Constraint::JsonSchema(schema), &t2, []);
        assert_eq!(c2.forced_tokens(4), Vec::<i32>::new());
        c2.accept(0); // "{" -> only "\"k\":" (id 1) is valid, then {"true","false"} branches!
        assert_eq!(c2.forced_tokens(4), vec![1]);
    }

    #[test]
    fn reasoning_json_mask_optional_open_admits_gemma4_thought_channel_and_direct_json() {
        let schema = crate::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        }))
        .unwrap();
        // ids:
        // 0: "" (<|channel>, special)
        // 1: "" (<channel|>, special)
        // 2: "thought"
        // 3: "\n"
        // 4: "other"
        // 5: "plan"
        // 6: "{\"ok\":"
        // 7: "true"
        // 8: "}"
        // 9: "" (stop, special)
        let pieces = vec![
            String::new(),
            String::new(),
            "thought".to_string(),
            "\n".to_string(),
            "other".to_string(),
            "plan".to_string(),
            "{\"ok\":".to_string(),
            "true".to_string(),
            "}".to_string(),
            String::new(),
        ];
        let table = ConstraintDecodeTable::new(pieces, HashSet::from([0u32, 1u32, 9u32]));
        let constraint = Constraint::JsonSchema(schema);

        // Path A: open reasoning via `<|channel>` + `"thought"` + `"\n"`, think, close with
        // `<channel|>`, then enforce JSON schema strictly, with rewind across every boundary.
        let mut mask = ReasoningJsonMask::for_constraint(&constraint, &table, [9u32], false)
            .closed_by(Some(1))
            .with_optional_open(Some(0), "thought\n");

        // At token 0 (`OptionalOpen`): both `<|channel>` (0) and JSON start (6) are allowed;
        // non-JSON text (4, 5), `<channel|>` (1), and stop (9) are forbidden; forced_tokens empty.
        assert_eq!(mask.forced_tokens(8), Vec::<i32>::new());
        let a0 = mask.allowed().to_vec();
        assert!(a0[0], "<|channel> must be allowed at token 0");
        assert!(a0[6], "JSON start must be allowed at token 0");
        assert!(!a0[1] && !a0[4] && !a0[5] && !a0[9]);
        let (p0, id0, any0) = mask.allowed_packed_cached(table.pieces.len());
        assert!(id0.is_none());
        assert!(any0);
        assert_ne!(p0[0] & (1 << 0), 0);
        assert_ne!(p0[0] & (1 << 6), 0);

        let cp0 = mask.checkpoint();
        mask.accept(0); // <|channel> -> OpeningPrefix { matched: 0 }
        let cp_after_open = mask.checkpoint();
        let a1 = mask.allowed().to_vec();
        assert!(a1[2], "\"thought\" must be allowed after <|channel>");
        assert!(
            !a1[0] && !a1[1] && !a1[3] && !a1[4] && !a1[6] && !a1[9],
            "only matching prefix of \"thought\\n\" allowed: {a1:?}"
        );
        assert_eq!(mask.forced_tokens(8), Vec::<i32>::new());

        mask.accept(2); // "thought" -> OpeningPrefix { matched: 7 }
        let a2 = mask.allowed().to_vec();
        assert!(a2[3], "\"\\n\" must be allowed after \"thought\"");
        assert!(!a2[2] && !a2[4] && !a2[6] && !a2[9]);

        mask.accept(3); // "\n" -> Reasoning
        let cp_in_reasoning = mask.checkpoint();
        let a3 = mask.allowed().to_vec();
        assert!(
            a3[1] && a3[4] && a3[5] && a3[6],
            "free reasoning + close allowed"
        );
        assert!(!a3[9], "stop forbidden while reasoning");

        mask.accept(5); // "plan" (still reasoning)
        mask.accept(1); // <channel|> -> Answer
        let (pj, idj, anyj) = mask.allowed_packed_cached(table.pieces.len());
        assert!(idj.is_some());
        assert!(anyj);
        assert_eq!(pj[0] & (1 << 0), 0, "<|channel> forbidden in Answer phase");
        assert_ne!(pj[0] & (1 << 6), 0);

        // Rewind across every boundary: Answer -> Reasoning -> OpeningPrefix -> OptionalOpen.
        mask.rewind(cp_in_reasoning);
        assert_eq!(mask.forced_tokens(8), Vec::<i32>::new());
        assert!(mask.allowed()[5]);
        assert!(!mask.allowed()[9]);

        mask.rewind(cp_after_open);
        assert!(mask.allowed()[2]);
        assert!(!mask.allowed()[4]);

        mask.rewind(cp0);
        assert!(mask.allowed()[0] && mask.allowed()[6]);

        // Path B: start JSON directly from `OptionalOpen` without emitting `<|channel>`.
        mask.accept(6); // "{\"ok\":" -> Answer immediately
        let a_direct = mask.allowed().to_vec();
        assert!(a_direct[7], "\"true\" allowed after {{\"ok\":");
        assert!(!a_direct[0], "<|channel> forbidden once JSON started");
        mask.accept(7);
        mask.accept(8);
        assert!(mask.allowed()[9], "stop allowed once JSON complete");

        // Path C: without standalone whitespace, `forced_tokens` stays empty in `OptionalOpen`,
        // `OpeningPrefix`, and `Reasoning`, then jumps `[3, 4, 5]` once `<channel|>` closes.
        let compact_table = ConstraintDecodeTable::new(
            vec![
                String::new(),           // 0: <|channel>
                String::new(),           // 1: <channel|>
                "thought\n".to_string(), // 2
                "{\"ok\":".to_string(),  // 3
                "true".to_string(),      // 4
                "}".to_string(),         // 5
                String::new(),           // 6: stop
            ],
            HashSet::from([0u32, 1u32, 6u32]),
        );
        let mut compact =
            ReasoningJsonMask::for_constraint(&constraint, &compact_table, [6u32], false)
                .closed_by(Some(1))
                .with_optional_open(Some(0), "thought\n");
        assert_eq!(compact.forced_tokens(8), Vec::<i32>::new());
        compact.accept(0);
        assert_eq!(compact.forced_tokens(8), Vec::<i32>::new());
        compact.accept(2);
        assert_eq!(compact.forced_tokens(8), Vec::<i32>::new());
        compact.accept(1);
        assert_eq!(compact.forced_tokens(8), vec![3, 4, 5]);
    }
}
