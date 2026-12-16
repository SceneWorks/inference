//! JSON-Schema-constrained decoding: a compiled schema subset and its incremental state machine.
//!
//! [`JsonSchema::compile`] turns a JSON Schema into a graph of output positions, and
//! [`SchemaState`] validates emitted text against it one character at a time, the way
//! [`JsonState`](crate::JsonState) validates plain JSON. [`JsonConstraint`](crate::JsonConstraint)
//! drives either machine behind the same masking seam, so a backend that supports
//! [`Constraint::Json`](crate::Constraint::Json) supports [`Constraint::JsonSchema`](crate::Constraint::JsonSchema)
//! with no further code.
//!
//! # Output form
//!
//! Object properties appear in the schema's `properties` order; a property not listed in
//! `required` may be left out. A schema from [`JsonSchema::compile`] accepts insignificant
//! whitespace wherever JSON allows it (before and after the document, around `:` and `,`, and
//! inside `{}` / `[]`), so compact and indented output are both accepted. Each run of it is
//! bounded by [`MAX_INSIGNIFICANT_WHITESPACE`], exactly as
//! [`Constraint::Json`](crate::Constraint::Json) bounds it. A schema from
//! [`JsonSchema::compile_compact`] accepts no insignificant whitespace at all: what XGrammar emits
//! for a strict schema with `any_whitespace` off (SGLang `--constrained-json-disable-any-whitespace`).
//!
//! # Supported subset
//!
//! A schema the subset cannot express is refused at compile time, never approximated:
//!
//! - `type: "object"` with `properties`, an optional `required` list, and
//!   `additionalProperties: false`. Open objects are refused.
//! - `type: "array"` with an `items` schema and optional `minItems` / `maxItems` (at most
//!   65535). One path may nest at most [`MAX_COUNTED_ARRAYS`] arrays that need an item counter
//!   (`minItems` above 1, or any `maxItems`).
//! - `type: "string"`, optionally with `enum` / `const` (strings only) or `pattern`, and optionally
//!   `minLength` / `maxLength` (at most 65535), counted in decoded characters: an escape counts as
//!   the one character it decodes to, and a `\u` surrogate pair counts once. As in `serde_json`, a
//!   `\u` high surrogate must be followed at once by a `\u` low surrogate, and a lone low surrogate
//!   is refused. A `pattern` must be
//!   anchored (`^…$`) and use literals, `.`, classes (`[a-z]`, `[^…]`, `\d`, `\w`, `\s`), groups,
//!   `|` and the quantifiers `* + ? {n} {n,} {n,m}`, at most [`MAX_PATTERN_STATES`] NFA states. A
//!   pattern-constrained string cannot contain a character JSON must escape.
//! - `type: "number"` (JSON number syntax) and `type: "integer"` (no fraction, no exponent).
//!   `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and `multipleOf` are refused: a
//!   character-level prefix grammar cannot enforce them exactly without unrolling digit automata.
//! - `type: "boolean"`, `type: "null"`, and a `type` array such as `["string", "null"]`, which
//!   compiles as `anyOf` over one copy of the schema per listed type.
//! - `anyOf` / `oneOf` over supported subschemas, with no sibling keyword other than annotations.
//!   **`oneOf` is enforced as `anyOf`**: a document that matches more than one branch is accepted.
//!   The machine tracks every branch that still matches the text so far (a set of live states)
//!   and drops a branch as soon as the text leaves it, so branches may share a long prefix — the
//!   same keys, or a whole string value — before they diverge. The number of states one document
//!   can need at once is computed at compile time (branch counts add up through nested
//!   `anyOf`s), and a schema that could need more than [`MAX_LIVE_STATES`] is refused.
//! - `title`, `description` and `$schema` are annotations and are ignored.
//!
//! Any other keyword (`$ref`, `allOf`, `not`, `format`, `uniqueItems`, `prefixItems`, …) is
//! refused with an error naming it.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::constraint::{is_ws, num_extend, NumPart, MAX_INSIGNIFICANT_WHITESPACE};

/// Most NFA states one `pattern` may compile to (the live state set is a `u64` bit set).
pub const MAX_PATTERN_STATES: usize = 64;
/// Most values one `enum` may list (the live candidate set is a `u64` bit set).
pub const MAX_ENUM_VALUES: usize = 64;
/// Most states a [`SchemaState`] tracks at once: the live `anyOf` / `oneOf` alternatives. A schema
/// that could need more is refused at compile time, so a mask computation stays bounded.
pub const MAX_LIVE_STATES: usize = 16;
/// Most nested arrays with an item counter (`minItems` above 1, or any `maxItems`) one path may be
/// inside at once.
pub const MAX_COUNTED_ARRAYS: usize = 4;
/// Most property names one object position may choose among: the optional properties that may
/// come next plus the next required one (the live candidate set is a `u64` bit set).
pub const MAX_KEY_CHOICES: usize = 64;

/// A compiled JSON Schema (see the module docs for the subset). Cheap to clone; equality is by the
/// source schema and the whitespace form.
#[derive(Clone, Debug)]
pub struct JsonSchema {
    source: Value,
    program: Arc<Program>,
}

impl PartialEq for JsonSchema {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source && self.program.whitespace == other.program.whitespace
    }
}

impl Eq for JsonSchema {}

impl JsonSchema {
    /// Compile `schema`, or say which part of it the subset cannot express. The output may carry
    /// bounded insignificant whitespace.
    pub fn compile(schema: &Value) -> Result<Self, String> {
        Self::build(schema, true)
    }

    /// [`compile`](Self::compile) for **compact** output: no insignificant whitespace anywhere.
    pub fn compile_compact(schema: &Value) -> Result<Self, String> {
        Self::build(schema, false)
    }

    fn build(schema: &Value, whitespace: bool) -> Result<Self, String> {
        let mut c = Compiler {
            nodes: vec![Node::End],
        };
        let (root, width) = c.node(schema, "#", END, 0)?;
        if width > MAX_LIVE_STATES {
            return Err(format!(
                "schema #: a document can match {width} `anyOf`/`oneOf` alternatives at once \
                 (branch counts add up through nesting); at most {MAX_LIVE_STATES} are supported"
            ));
        }
        Ok(Self {
            source: schema.clone(),
            program: Arc::new(Program {
                nodes: c.nodes,
                root,
                whitespace,
            }),
        })
    }

    /// The schema this was compiled from.
    pub fn source(&self) -> &Value {
        &self.source
    }

    /// Whether bounded insignificant whitespace is permitted by this compiled schema.
    pub fn allows_whitespace(&self) -> bool {
        self.program.whitespace
    }

    /// Deterministic lowercase SHA-256 hex digest over this schema's canonical JSON structure and
    /// whitespace mode (`SW-7298`).
    pub fn canonical_digest_sha256(&self) -> String {
        fn canonicalize_value(value: &Value) -> Value {
            match value {
                Value::Object(map) => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    let mut out = Map::with_capacity(map.len());
                    for k in keys {
                        out.insert(k.clone(), canonicalize_value(&map[k]));
                    }
                    Value::Object(out)
                }
                Value::Array(items) => Value::Array(items.iter().map(canonicalize_value).collect()),
                other => other.clone(),
            }
        }
        let canonical = canonicalize_value(&self.source);
        let payload = serde_json::json!({
            "kind": "json_schema",
            "whitespace": self.program.whitespace,
            "source": canonical,
        });
        let bytes = serde_json::to_vec(&payload).expect("canonical json_schema serializes");
        let mut tagged = Vec::with_capacity(32 + bytes.len());
        tagged.extend_from_slice(b"core_llm.constraint.json_schema.v1\n");
        tagged.extend_from_slice(&bytes);
        crate::training::sha256_bytes_hex(&tagged)
    }

    /// The initial state: nothing emitted yet.
    pub fn start(&self) -> SchemaState {
        let mut s = SchemaState::default();
        self.program
            .enter(self.program.root, Thread::default(), &mut s);
        s.canonicalize();
        s
    }

    /// Feed `piece` from `state`: the resulting state if every character keeps the output a valid
    /// prefix of a schema-conforming document, else `None`. Pure.
    pub fn advance(&self, state: SchemaState, piece: &str) -> Option<SchemaState> {
        self.advance_from(&state, piece)
    }

    /// [`advance`](Self::advance) without copying `state` first.
    pub(crate) fn advance_from(&self, state: &SchemaState, piece: &str) -> Option<SchemaState> {
        let mut chars = piece.chars();
        let Some(first) = chars.next() else {
            return Some(*state);
        };
        // Two buffers, swapped per character: a masking pass feeds every vocabulary piece.
        let mut cur = SchemaState::default();
        let mut next = SchemaState::default();
        self.program.feed(state, first, &mut cur)?;
        for c in chars {
            next.clear();
            self.program.feed(&cur, c, &mut next)?;
            std::mem::swap(&mut cur, &mut next);
        }
        Some(cur)
    }

    /// Feed one character from `from` into `into` (emptied first); whether a state survives.
    /// The vocabulary walk's step: no copy of either state.
    pub(crate) fn step_into(&self, from: &SchemaState, c: char, into: &mut SchemaState) -> bool {
        into.clear();
        self.program.feed(from, c, into).is_some()
    }

    /// Whether the document is complete in `state` (a stop token is valid here).
    pub fn can_stop(&self, state: SchemaState) -> bool {
        state.live().iter().any(|t| self.program.accepting(t))
    }

    /// Whether `text` is, in full, a document the schema accepts.
    pub fn accepts(&self, text: &str) -> bool {
        self.advance(self.start(), text)
            .is_some_and(|s| self.can_stop(s))
    }
}

/// The live position inside a [`JsonSchema`]'s program: the set of states still consistent with
/// the text so far (more than one only inside `anyOf` / `oneOf` alternatives). `Copy`, with the
/// set stored inline and sorted, so masking a large vocabulary copies registers, not heap state.
/// Equality and hashing read only the live states, so equal sets compare and hash equal.
#[derive(Clone, Copy, Debug, Default)]
pub struct SchemaState {
    len: u8,
    /// A step produced more states than [`MAX_LIVE_STATES`]. Compile-time sizing rules this out;
    /// a state that overflows anyway is refused rather than truncated.
    overflow: bool,
    /// `threads[..len]` sorted and distinct; the rest are unused.
    threads: [Thread; MAX_LIVE_STATES],
}

impl PartialEq for SchemaState {
    fn eq(&self, other: &Self) -> bool {
        self.overflow == other.overflow && self.live() == other.live()
    }
}

impl Eq for SchemaState {}

impl std::hash::Hash for SchemaState {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.overflow.hash(h);
        self.live().hash(h);
    }
}

impl SchemaState {
    fn live(&self) -> &[Thread] {
        &self.threads[..self.len as usize]
    }

    fn push(&mut self, t: Thread) {
        if self.live().contains(&t) {
            return;
        }
        if self.len as usize == MAX_LIVE_STATES {
            self.overflow = true;
            return;
        }
        self.threads[self.len as usize] = t;
        self.len += 1;
    }

    /// Back to the empty set.
    fn clear(&mut self) {
        self.len = 0;
        self.overflow = false;
    }

    fn canonicalize(&mut self) {
        let len = self.len as usize;
        self.threads[..len].sort_unstable();
    }
}

/// One position in the program and its registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Thread {
    /// Index of the current node ([`END`] = the document is complete).
    node: u32,
    /// Characters matched inside an enum value or a key; decoded characters inside a string.
    pos: u16,
    /// Per-node phase (see the `*_` phase constants).
    sub: u8,
    /// Length of the current run of insignificant whitespace, as in [`JsonState`](crate::JsonState).
    ws: u8,
    /// Live enum or key candidates, live NFA states, a chosen key's index, or the value of a `\u`
    /// escape so far.
    set: u64,
    /// Items so far in each enclosing counted array, by nesting depth (0 outside it).
    counts: [u16; MAX_COUNTED_ARRAYS],
}

/// Node 0: the complete document, followed only by bounded whitespace.
const END: u32 = 0;

// String phases.
const STR_OPEN: u8 = 0;
const STR_BODY: u8 = 1;
const STR_ESCAPE: u8 = 2;
/// After a `\u` high surrogate: its low surrogate's `\` must follow.
const STR_PAIR_BACKSLASH: u8 = 3;
/// After a high surrogate and `\`: the `u` must follow.
const STR_PAIR_U: u8 = 4;
/// `STR_HEX + n`: inside a `\u` escape with `n` hex digits left.
const STR_HEX: u8 = 5;
/// `STR_LOW_HEX + n`: inside a high surrogate's low-surrogate `\u` escape, `n` hex digits left.
const STR_LOW_HEX: u8 = 10;
// Object phases. Phase 0 expects `{` in an object's first node and `,` / `}` after a property.
const OBJ_KEY: u8 = 1;
const OBJ_COLON: u8 = 2;
// Array phase 0 expects `[`.
const ARR_FIRST: u8 = 1;

#[derive(Debug)]
struct Program {
    nodes: Vec<Node>,
    root: u32,
    /// Whether insignificant whitespace is accepted (off for [`JsonSchema::compile_compact`]).
    whitespace: bool,
}

#[derive(Debug)]
enum Node {
    /// The complete document.
    End,
    /// One of these exact JSON texts (each a quoted string or a keyword).
    Choice { texts: Vec<Vec<char>>, next: u32 },
    /// A JSON string, quotes included, of `min..=max` decoded characters, matching `pattern`.
    Str {
        min: u16,
        max: Option<u16>,
        pattern: Option<Nfa>,
        next: u32,
    },
    /// A JSON number; `integer` refuses a fraction or an exponent.
    Number { integer: bool, next: u32 },
    /// `anyOf` / `oneOf`: entering it enters every branch.
    Split(Vec<u32>),
    /// An object position: its opening (`first`) or the point after one property. `keys` are the
    /// properties that may come next, each a quoted key text and its value's entry; `close` is
    /// where `}` leads, if no required property is still missing.
    Object {
        first: bool,
        keys: Vec<(Vec<char>, u32)>,
        close: Option<u32>,
    },
    /// An array's opening; `slot` indexes the item counter when the bounds need one.
    Array {
        item: u32,
        next: u32,
        min: u16,
        max: Option<u16>,
        slot: Option<u8>,
    },
    /// The point after one item of the array node `array`.
    ArraySep { array: u32 },
}

/// The live-candidate set for `n` candidates.
fn all(n: usize) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

/// Match `c` at `pos` against the live candidates in `set`: `Ok(index)` when it completes one,
/// `Err(set)` with the candidates still open, `None` when none continues. No candidate is a
/// proper prefix of another (each is a quoted string or a distinct keyword), so a candidate that
/// completes is the only one left.
fn choose<'a>(
    texts: impl Iterator<Item = &'a Vec<char>>,
    set: u64,
    pos: u16,
    c: char,
) -> Option<Result<usize, u64>> {
    let pos = pos as usize;
    let mut alive = 0u64;
    for (i, t) in texts.enumerate() {
        if set & (1 << i) != 0 && t.get(pos) == Some(&c) {
            if t.len() == pos + 1 {
                return Some(Ok(i));
            }
            alive |= 1 << i;
        }
    }
    (alive != 0).then_some(Err(alive))
}

const NUM_PARTS: [NumPart; 8] = [
    NumPart::Sign,
    NumPart::IntZero,
    NumPart::IntDigits,
    NumPart::DotFirst,
    NumPart::FracDigits,
    NumPart::ExpSign,
    NumPart::ExpFirst,
    NumPart::ExpDigits,
];

/// A number's phase: 0 before its first character, else `1 +` its [`NumPart`] index.
fn num_sub(part: NumPart) -> u8 {
    1 + NUM_PARTS.iter().position(|&p| p == part).unwrap_or(0) as u8
}

impl Program {
    /// Add the states `node` starts in, carrying `from`'s whitespace run and item counters.
    fn enter(&self, node: u32, from: Thread, out: &mut SchemaState) {
        match &self.nodes[node as usize] {
            Node::Split(branches) => {
                for &b in branches {
                    self.enter(b, from, out);
                }
            }
            _ => out.push(Thread {
                node,
                pos: 0,
                sub: 0,
                set: 0,
                ..from
            }),
        }
    }

    /// Enter `node` and feed it `c` (the first character past the previous value).
    fn enter_with(&self, node: u32, from: Thread, c: char, out: &mut SchemaState) {
        let mut entered = SchemaState::default();
        self.enter(node, from, &mut entered);
        out.overflow |= entered.overflow;
        for &t in entered.live() {
            self.step(t, c, out);
        }
    }

    /// One more insignificant whitespace character, refused once the run is at the bound and
    /// always in compact form.
    fn space(&self, t: Thread, out: &mut SchemaState) {
        if self.whitespace && t.ws < MAX_INSIGNIFICANT_WHITESPACE {
            out.push(Thread { ws: t.ws + 1, ..t });
        }
    }

    fn accepting(&self, t: &Thread) -> bool {
        match self.nodes[t.node as usize] {
            Node::End => true,
            Node::Number { next, .. } => {
                next == END && t.sub != 0 && NUM_PARTS[t.sub as usize - 1].complete()
            }
            _ => false,
        }
    }

    /// Feed `c` to every state of `s` into the empty `out`; `None` if no state survives.
    fn feed(&self, s: &SchemaState, c: char, out: &mut SchemaState) -> Option<()> {
        for &t in s.live() {
            self.step(t, c, out);
        }
        if out.len == 0 || out.overflow {
            return None;
        }
        out.canonicalize();
        Some(())
    }

    fn step(&self, mut t: Thread, c: char, out: &mut SchemaState) {
        let ws = is_ws(c);
        if !ws {
            t.ws = 0;
        }
        match &self.nodes[t.node as usize] {
            Node::End => {
                if ws {
                    self.space(t, out);
                }
            }
            Node::Choice { texts, next } => {
                if t.pos == 0 && ws {
                    return self.space(t, out);
                }
                let set = if t.pos == 0 { all(texts.len()) } else { t.set };
                match choose(texts.iter(), set, t.pos, c) {
                    Some(Ok(_)) => self.enter(*next, t, out),
                    Some(Err(set)) => out.push(Thread {
                        pos: t.pos.saturating_add(1),
                        set,
                        ..t
                    }),
                    None => {}
                }
            }
            Node::Str {
                min,
                max,
                pattern,
                next,
            } => self.step_str(t, c, (*min, *max, pattern.as_ref(), *next), out),
            Node::Number { integer, next } => {
                if t.sub == 0 {
                    if ws {
                        return self.space(t, out);
                    }
                    let part = match c {
                        '-' => NumPart::Sign,
                        '0' => NumPart::IntZero,
                        '1'..='9' => NumPart::IntDigits,
                        _ => return,
                    };
                    return out.push(Thread {
                        sub: num_sub(part),
                        ..t
                    });
                }
                let part = NUM_PARTS[t.sub as usize - 1];
                let grown = num_extend(part, c)
                    .filter(|p| !(*integer && matches!(p, NumPart::DotFirst | NumPart::ExpSign)));
                match grown {
                    Some(p) => out.push(Thread {
                        sub: num_sub(p),
                        ..t
                    }),
                    // The number ends here; `c` belongs to what follows it.
                    None if part.complete() => self.enter_with(*next, t, c, out),
                    None => {}
                }
            }
            Node::Split(_) => debug_assert!(false, "no state rests on a split"),
            Node::Object { first, keys, close } => match t.sub {
                0 => {
                    if ws {
                        self.space(t, out);
                    } else if *first {
                        if c == '{' {
                            out.push(Thread { sub: OBJ_KEY, ..t });
                        }
                    } else if c == ',' && !keys.is_empty() {
                        out.push(Thread { sub: OBJ_KEY, ..t });
                    } else if let (Some(close), '}') = (close, c) {
                        self.enter(*close, t, out);
                    }
                }
                OBJ_KEY => {
                    if t.pos == 0 {
                        if ws {
                            return self.space(t, out);
                        }
                        if let (true, Some(close), '}') = (*first, close, c) {
                            return self.enter(*close, t, out);
                        }
                    }
                    let set = if t.pos == 0 { all(keys.len()) } else { t.set };
                    match choose(keys.iter().map(|(k, _)| k), set, t.pos, c) {
                        Some(Ok(i)) => out.push(Thread {
                            sub: OBJ_COLON,
                            pos: 0,
                            set: i as u64,
                            ..t
                        }),
                        Some(Err(set)) => out.push(Thread {
                            pos: t.pos.saturating_add(1),
                            set,
                            ..t
                        }),
                        None => {}
                    }
                }
                _ => {
                    if ws {
                        self.space(t, out);
                    } else if c == ':' {
                        self.enter(keys[t.set as usize].1, t, out);
                    }
                }
            },
            Node::Array {
                item,
                next,
                min,
                max,
                slot,
            } => {
                if ws {
                    return self.space(t, out);
                }
                if t.sub == 0 {
                    if c == '[' {
                        out.push(Thread {
                            sub: ARR_FIRST,
                            ..t
                        });
                    }
                } else if c == ']' && *min == 0 {
                    self.enter(*next, t, out);
                } else if *max != Some(0) {
                    let mut first = t;
                    if let Some(s) = slot {
                        first.counts[*s as usize] = 1;
                    }
                    self.enter_with(*item, first, c, out);
                }
            }
            Node::ArraySep { array } => {
                let Node::Array {
                    item,
                    next,
                    min,
                    max,
                    slot,
                } = &self.nodes[*array as usize]
                else {
                    unreachable!("an array separator names its array");
                };
                if ws {
                    return self.space(t, out);
                }
                let count = slot.map_or(0, |s| t.counts[s as usize]);
                let mut moved = t;
                match c {
                    ',' => {
                        if max.is_some_and(|m| count >= m) {
                            return;
                        }
                        if let Some(s) = slot {
                            // Without a maximum only "at least `min`" matters: stop counting
                            // there, so every later item reaches the same state.
                            moved.counts[*s as usize] = if max.is_some() {
                                count.saturating_add(1)
                            } else {
                                count.saturating_add(1).min(*min)
                            };
                        }
                        self.enter(*item, moved, out);
                    }
                    ']' => {
                        if count < *min && slot.is_some() {
                            return;
                        }
                        if let Some(s) = slot {
                            moved.counts[*s as usize] = 0;
                        }
                        self.enter(*next, moved, out);
                    }
                    _ => {}
                }
            }
        }
    }

    fn step_str(
        &self,
        t: Thread,
        c: char,
        (min, max, pattern, next): (u16, Option<u16>, Option<&Nfa>, u32),
        out: &mut SchemaState,
    ) {
        // One more decoded character, refused at `max`. Without a maximum only "at least `min`"
        // matters: stop counting there, so the rest of a long string reuses one state.
        let counted = |t: Thread| -> Option<Thread> {
            match max {
                Some(m) if t.pos >= m => None,
                Some(_) => Some(Thread {
                    pos: t.pos.saturating_add(1),
                    ..t
                }),
                None => Some(Thread {
                    pos: t.pos.saturating_add(1).min(min),
                    ..t
                }),
            }
        };
        match t.sub {
            STR_OPEN => {
                if is_ws(c) {
                    self.space(t, out);
                } else if c == '"' {
                    out.push(Thread {
                        sub: STR_BODY,
                        set: pattern.map_or(0, |p| p.start),
                        ..t
                    });
                }
            }
            STR_BODY => match c {
                '"' => {
                    if t.pos >= min && pattern.is_none_or(|p| t.set & p.accept != 0) {
                        self.enter(next, t, out);
                    }
                }
                '\\' => {
                    // Every escape decodes to at least one character.
                    if pattern.is_none() && max.is_none_or(|m| t.pos < m) {
                        out.push(Thread {
                            sub: STR_ESCAPE,
                            ..t
                        });
                    }
                }
                c if (c as u32) < 0x20 => {}
                _ => {
                    let set = match pattern {
                        Some(p) => p.step(t.set, c),
                        None => 0,
                    };
                    if pattern.is_some() && set == 0 {
                        return;
                    }
                    if let Some(t) = counted(Thread { set, ..t }) {
                        out.push(t);
                    }
                }
            },
            STR_ESCAPE => match c {
                '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => {
                    if let Some(t) = counted(Thread { sub: STR_BODY, ..t }) {
                        out.push(t);
                    }
                }
                'u' => out.push(Thread {
                    sub: STR_HEX + 4,
                    set: 0,
                    ..t
                }),
                _ => {}
            },
            STR_PAIR_BACKSLASH => {
                if c == '\\' {
                    out.push(Thread {
                        sub: STR_PAIR_U,
                        ..t
                    });
                }
            }
            STR_PAIR_U => {
                if c == 'u' {
                    out.push(Thread {
                        sub: STR_LOW_HEX + 4,
                        set: 0,
                        ..t
                    });
                }
            }
            n => {
                let Some(digit) = c.to_digit(16) else {
                    return;
                };
                let low = n > STR_LOW_HEX;
                let left = n - if low { STR_LOW_HEX } else { STR_HEX } - 1;
                let set = t.set * 16 + u64::from(digit);
                // Refuse a surrogate in the wrong place as soon as its first two digits show it:
                // a low surrogate (`DC`..`DF`) only completes a pair, and a pair needs one.
                let surrogate_low = |v: u64| (0xDC..=0xDF).contains(&v);
                match (low, left) {
                    (true, 3) if set != 0xD => return,
                    (true, 2) if !surrogate_low(set) => return,
                    (false, 2) if surrogate_low(set) => return,
                    _ => {}
                }
                if left > 0 {
                    let base = if low { STR_LOW_HEX } else { STR_HEX };
                    return out.push(Thread {
                        sub: base + left,
                        set,
                        ..t
                    });
                }
                if !low && (0xD800..=0xDBFF).contains(&set) {
                    // A high surrogate: its pair is counted once, when the low half completes.
                    return out.push(Thread {
                        sub: STR_PAIR_BACKSLASH,
                        set: 0,
                        ..t
                    });
                }
                if let Some(t) = counted(Thread {
                    sub: STR_BODY,
                    set: 0,
                    ..t
                }) {
                    out.push(t);
                }
            }
        }
    }
}

const ANNOTATIONS: [&str; 3] = ["title", "description", "$schema"];

/// Keywords no number bound can be exact for in a character-level prefix grammar.
const NUMBER_BOUNDS: [&str; 5] = [
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];

fn object_of<'a>(schema: &'a Value, at: &str) -> Result<&'a Map<String, Value>, String> {
    schema
        .as_object()
        .ok_or_else(|| format!("schema {at} is not an object (boolean schemas are not supported)"))
}

fn only_keys(map: &Map<String, Value>, at: &str, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) && !ANNOTATIONS.contains(&key.as_str()) {
            return Err(format!("schema {at}: keyword `{key}` is not supported"));
        }
    }
    Ok(())
}

/// A non-negative integer keyword of at most 65535, if present.
fn bound(map: &Map<String, Value>, at: &str, key: &str) -> Result<Option<u16>, String> {
    match map.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u16::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| {
                format!("schema {at}: `{key}` must be an integer from 0 to 65535, got {v}")
            }),
    }
}

/// Text that one register position can index.
fn indexable(text: Vec<char>, at: &str) -> Result<Vec<char>, String> {
    if text.len() > usize::from(u16::MAX) {
        return Err(format!(
            "schema {at}: a value or key longer than 65535 characters"
        ));
    }
    Ok(text)
}

fn quoted(s: &str) -> Vec<char> {
    serde_json::to_string(s)
        .expect("a JSON string serializes")
        .chars()
        .collect()
}

struct Compiler {
    nodes: Vec<Node>,
}

impl Compiler {
    fn add(&mut self, node: Node) -> u32 {
        self.nodes.push(node);
        (self.nodes.len() - 1) as u32
    }

    /// Compile `schema`, continuing at `next` once its value is complete, inside `counted`
    /// counted arrays. Returns the entry node and the most states one value can need at once.
    fn node(
        &mut self,
        schema: &Value,
        at: &str,
        next: u32,
        counted: usize,
    ) -> Result<(u32, usize), String> {
        let map = object_of(schema, at)?;
        let any = map.get("anyOf");
        let one = map.get("oneOf");
        if any.is_some() || one.is_some() {
            if any.is_some() && one.is_some() {
                return Err(format!("schema {at}: both `anyOf` and `oneOf`"));
            }
            let (keyword, branches) = match (any, one) {
                (Some(b), _) => ("anyOf", b),
                (_, Some(b)) => ("oneOf", b),
                _ => unreachable!(),
            };
            only_keys(map, at, &[keyword]).map_err(|e| {
                format!("{e} beside `{keyword}`; write each branch as a complete subschema")
            })?;
            let branches = match branches {
                Value::Array(b) if !b.is_empty() => b,
                _ => {
                    return Err(format!(
                        "schema {at}: `{keyword}` must be a non-empty array"
                    ))
                }
            };
            return self.split(
                branches
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (b.clone(), format!("{at}/{keyword}/{i}"))),
                next,
                counted,
            );
        }
        only_keys(
            map,
            at,
            &[
                "type",
                "enum",
                "const",
                "pattern",
                "minLength",
                "maxLength",
                "properties",
                "required",
                "additionalProperties",
                "items",
                "minItems",
                "maxItems",
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
            ],
        )?;
        let ty = match map.get("type") {
            Some(Value::String(t)) => Some(t.as_str()),
            None => None,
            Some(Value::Array(types)) => {
                let mut seen = Vec::new();
                for t in types {
                    match t {
                        Value::String(s) if !seen.contains(&s) => seen.push(s),
                        _ => {
                            return Err(format!(
                                "schema {at}: a `type` array must list distinct type names, \
                                 got {t}"
                            ))
                        }
                    }
                }
                if seen.is_empty() {
                    return Err(format!("schema {at}: `type` is an empty array"));
                }
                // `["string", "null"]` is `anyOf` over one copy of the schema per type.
                return self.split(
                    seen.iter().map(|t| {
                        let mut one = map.clone();
                        one.insert("type".into(), Value::String((*t).clone()));
                        (Value::Object(one), format!("{at}(type {t})"))
                    }),
                    next,
                    counted,
                );
            }
            Some(other) => {
                return Err(format!(
                    "schema {at}: `type` must be a string or an array of strings, got {other}"
                ))
            }
        };
        let choices = match (map.get("enum"), map.get("const")) {
            (Some(_), Some(_)) => {
                return Err(format!("schema {at}: both `enum` and `const`"));
            }
            (Some(Value::Array(values)), None) => Some(values.clone()),
            (Some(_), None) => return Err(format!("schema {at}: `enum` must be an array")),
            (None, Some(value)) => Some(vec![value.clone()]),
            (None, None) => None,
        };
        if let Some(values) = choices {
            if !matches!(ty, None | Some("string")) {
                return Err(format!(
                    "schema {at}: `enum`/`const` is supported for strings only"
                ));
            }
            only_keys(map, at, &["type", "enum", "const"])?;
            return self.choice(&values, at, next);
        }
        let leaf = |node: Node, this: &mut Self| Ok((this.add(node), 1));
        match ty {
            Some("object") => self.object(map, at, next, counted),
            Some("array") => self.array(map, at, next, counted),
            Some("string") => {
                only_keys(map, at, &["type", "pattern", "minLength", "maxLength"])?;
                let min = bound(map, at, "minLength")?.unwrap_or(0);
                let max = bound(map, at, "maxLength")?;
                if max.is_some_and(|m| m < min) {
                    return Err(format!("schema {at}: `maxLength` is below `minLength`"));
                }
                let pattern = match map.get("pattern") {
                    None => None,
                    Some(Value::String(p)) => Some(
                        Nfa::compile(p).map_err(|e| format!("schema {at}: pattern {p:?}: {e}"))?,
                    ),
                    Some(_) => return Err(format!("schema {at}: `pattern` must be a string")),
                };
                leaf(
                    Node::Str {
                        min,
                        max,
                        pattern,
                        next,
                    },
                    self,
                )
            }
            Some(t @ ("number" | "integer")) => {
                if let Some(k) = NUMBER_BOUNDS.iter().find(|k| map.contains_key(**k)) {
                    return Err(format!(
                        "schema {at}: keyword `{k}` is not supported: the token grammar cannot \
                         bound a number exactly"
                    ));
                }
                only_keys(map, at, &["type"])?;
                leaf(
                    Node::Number {
                        integer: t == "integer",
                        next,
                    },
                    self,
                )
            }
            Some("boolean") => {
                only_keys(map, at, &["type"])?;
                leaf(
                    Node::Choice {
                        texts: vec!["true".chars().collect(), "false".chars().collect()],
                        next,
                    },
                    self,
                )
            }
            Some("null") => {
                only_keys(map, at, &["type"])?;
                leaf(
                    Node::Choice {
                        texts: vec!["null".chars().collect()],
                        next,
                    },
                    self,
                )
            }
            Some(other) => Err(format!("schema {at}: type {other:?} is not supported")),
            None => Err(format!(
                "schema {at}: no `type`, `enum`, `const`, `anyOf` or `oneOf`"
            )),
        }
    }

    /// Alternatives that all continue at `next`; their state counts add up.
    fn split(
        &mut self,
        branches: impl Iterator<Item = (Value, String)>,
        next: u32,
        counted: usize,
    ) -> Result<(u32, usize), String> {
        let mut entries = Vec::new();
        let mut width = 0;
        for (schema, at) in branches {
            let (entry, w) = self.node(&schema, &at, next, counted)?;
            entries.push(entry);
            width += w;
        }
        Ok((self.add(Node::Split(entries)), width))
    }

    fn choice(&mut self, values: &[Value], at: &str, next: u32) -> Result<(u32, usize), String> {
        if values.is_empty() || values.len() > MAX_ENUM_VALUES {
            return Err(format!(
                "schema {at}: `enum` must list 1 to {MAX_ENUM_VALUES} values, got {}",
                values.len()
            ));
        }
        let mut texts: Vec<Vec<char>> = Vec::new();
        for v in values {
            let Value::String(s) = v else {
                return Err(format!("schema {at}: `enum` value {v} is not a string"));
            };
            let text = indexable(quoted(s), at)?;
            if !texts.contains(&text) {
                texts.push(text);
            }
        }
        Ok((self.add(Node::Choice { texts, next }), 1))
    }

    fn object(
        &mut self,
        map: &Map<String, Value>,
        at: &str,
        next: u32,
        counted: usize,
    ) -> Result<(u32, usize), String> {
        only_keys(
            map,
            at,
            &["type", "properties", "required", "additionalProperties"],
        )?;
        if map.get("additionalProperties") != Some(&Value::Bool(false)) {
            return Err(format!(
                "schema {at}: an object must set `additionalProperties: false`"
            ));
        }
        let empty = Map::new();
        let properties = match map.get("properties") {
            None => &empty,
            Some(Value::Object(p)) => p,
            Some(_) => return Err(format!("schema {at}: `properties` must be an object")),
        };
        let required: Vec<&str> = match map.get("required") {
            None => Vec::new(),
            Some(Value::Array(r)) => r
                .iter()
                .map(|v| v.as_str())
                .collect::<Option<_>>()
                .ok_or_else(|| format!("schema {at}: `required` must list strings"))?,
            Some(_) => return Err(format!("schema {at}: `required` must be an array")),
        };
        if let Some(extra) = required.iter().find(|r| !properties.contains_key(**r)) {
            return Err(format!(
                "schema {at}: `required` names `{extra}`, which `properties` does not define"
            ));
        }
        // Node ids first: each value continues at the position after its property.
        let start = self.add(Node::End);
        let after: Vec<u32> = properties.keys().map(|_| self.add(Node::End)).collect();
        let mut props = Vec::new();
        let mut width = 1;
        for ((name, sub), &then) in properties.iter().zip(&after) {
            let (entry, w) = self.node(sub, &format!("{at}/properties/{name}"), then, counted)?;
            width = width.max(w);
            props.push((
                indexable(quoted(name), at)?,
                entry,
                required.contains(&name.as_str()),
            ));
        }
        // From property `from` on: every property up to and including the next required one may
        // come next, and `}` may come only when no required property is left.
        let position = |from: usize, first: bool| -> Result<Node, String> {
            let rest = &props[from..];
            let upto = rest.iter().position(|p| p.2);
            let keys: Vec<(Vec<char>, u32)> = rest[..upto.map_or(rest.len(), |r| r + 1)]
                .iter()
                .map(|(k, e, _)| (k.clone(), *e))
                .collect();
            if keys.len() > MAX_KEY_CHOICES {
                return Err(format!(
                    "schema {at}: {} properties may come next at one position; at most \
                     {MAX_KEY_CHOICES} are supported",
                    keys.len()
                ));
            }
            Ok(Node::Object {
                first,
                keys,
                close: upto.is_none().then_some(next),
            })
        };
        self.nodes[start as usize] = position(0, true)?;
        for (i, &id) in after.iter().enumerate() {
            self.nodes[id as usize] = position(i + 1, false)?;
        }
        Ok((start, width))
    }

    fn array(
        &mut self,
        map: &Map<String, Value>,
        at: &str,
        next: u32,
        counted: usize,
    ) -> Result<(u32, usize), String> {
        only_keys(map, at, &["type", "items", "minItems", "maxItems"])?;
        let items = map
            .get("items")
            .ok_or_else(|| format!("schema {at}: an array must set `items`"))?;
        let min = bound(map, at, "minItems")?.unwrap_or(0);
        let max = bound(map, at, "maxItems")?;
        if max.is_some_and(|m| m < min) {
            return Err(format!("schema {at}: `maxItems` is below `minItems`"));
        }
        let slot = if min > 1 || max.is_some() {
            if counted == MAX_COUNTED_ARRAYS {
                return Err(format!(
                    "schema {at}: more than {MAX_COUNTED_ARRAYS} nested arrays with \
                     `minItems` above 1 or a `maxItems`"
                ));
            }
            Some(counted as u8)
        } else {
            None
        };
        let array = self.add(Node::End);
        let sep = self.add(Node::ArraySep { array });
        let (item, width) = self.node(
            items,
            &format!("{at}/items"),
            sep,
            counted + usize::from(slot.is_some()),
        )?;
        self.nodes[array as usize] = Node::Array {
            item,
            next,
            min,
            max,
            slot,
        };
        Ok((array, width))
    }
}

// ---------------------------------------------------------------------------------------------
// The `pattern` subset: an anchored regular expression compiled to a Thompson NFA.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct Class {
    ranges: Vec<(char, char)>,
    negated: bool,
}

impl Class {
    fn matches(&self, c: char) -> bool {
        self.ranges.iter().any(|&(lo, hi)| lo <= c && c <= hi) != self.negated
    }
}

#[derive(Clone, Debug)]
enum Ast {
    Class(Class),
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat(Box<Ast>, u32, Option<u32>),
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
}

impl Parser<'_> {
    fn alt(&mut self) -> Result<Ast, String> {
        let mut arms = vec![self.concat()?];
        while self.chars.peek() == Some(&'|') {
            self.chars.next();
            arms.push(self.concat()?);
        }
        Ok(if arms.len() == 1 {
            arms.pop().unwrap()
        } else {
            Ast::Alt(arms)
        })
    }

    fn concat(&mut self) -> Result<Ast, String> {
        let mut items = Vec::new();
        while let Some(&c) = self.chars.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quantified(atom)?);
        }
        Ok(Ast::Concat(items))
    }

    fn quantified(&mut self, atom: Ast) -> Result<Ast, String> {
        let (min, max) = match self.chars.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.chars.next();
                let mut body = String::new();
                loop {
                    match self.chars.next() {
                        Some('}') => break,
                        Some(c) => body.push(c),
                        None => return Err("unclosed `{`".into()),
                    }
                }
                let num = |s: &str| {
                    s.parse::<u32>()
                        .map_err(|_| format!("bad repeat {{{body}}}"))
                };
                let (min, max) = match body.split_once(',') {
                    None => (num(&body)?, Some(num(&body)?)),
                    Some((lo, "")) => (num(lo)?, None),
                    Some((lo, hi)) => (num(lo)?, Some(num(hi)?)),
                };
                if max.is_some_and(|m| m < min) {
                    return Err(format!("bad repeat {{{body}}}"));
                }
                return self.after_quantifier(Ast::Repeat(Box::new(atom), min, max));
            }
            _ => return Ok(atom),
        };
        self.chars.next();
        self.after_quantifier(Ast::Repeat(Box::new(atom), min, max))
    }

    fn after_quantifier(&mut self, ast: Ast) -> Result<Ast, String> {
        match self.chars.peek() {
            Some('*' | '+' | '?' | '{') => {
                Err("stacked or lazy quantifiers are not supported".into())
            }
            _ => Ok(ast),
        }
    }

    fn atom(&mut self) -> Result<Ast, String> {
        let c = self.chars.next().ok_or("unexpected end")?;
        Ok(match c {
            '(' => {
                if self.chars.peek() == Some(&'?') {
                    return Err("group modifiers `(?…)` are not supported".into());
                }
                let inner = self.alt()?;
                if self.chars.next() != Some(')') {
                    return Err("unclosed `(`".into());
                }
                inner
            }
            '[' => Ast::Class(self.class()?),
            '.' => Ast::Class(Class {
                ranges: vec![('\n', '\n'), ('\r', '\r')],
                negated: true,
            }),
            '\\' => Ast::Class(self.escape()?),
            '^' | '$' => return Err("anchors are only supported at the ends".into()),
            '*' | '+' | '?' | '{' | '}' | ']' => {
                return Err(format!("unexpected `{c}`"));
            }
            c => Ast::Class(Class {
                ranges: vec![(c, c)],
                negated: false,
            }),
        })
    }

    fn escape(&mut self) -> Result<Class, String> {
        let c = self.chars.next().ok_or("trailing `\\`")?;
        let class = |ranges: Vec<(char, char)>, negated| Class { ranges, negated };
        Ok(match c {
            'd' => class(vec![('0', '9')], false),
            'D' => class(vec![('0', '9')], true),
            'w' => class(vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false),
            'W' => class(vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], true),
            's' => class(vec![('\t', '\r'), (' ', ' ')], false),
            'S' => class(vec![('\t', '\r'), (' ', ' ')], true),
            c if c.is_ascii_alphanumeric() => {
                return Err(format!("escape `\\{c}` is not supported"));
            }
            c => class(vec![(c, c)], false),
        })
    }

    fn class(&mut self) -> Result<Class, String> {
        let negated = self.chars.peek() == Some(&'^');
        if negated {
            self.chars.next();
        }
        let mut ranges = Vec::new();
        let mut first = true;
        loop {
            let c = self.chars.next().ok_or("unclosed `[`")?;
            let lo = match c {
                ']' if !first => break,
                '\\' => {
                    let esc = self.escape()?;
                    if esc.negated {
                        return Err("negated escapes inside `[…]` are not supported".into());
                    }
                    ranges.extend(esc.ranges);
                    first = false;
                    continue;
                }
                c => c,
            };
            first = false;
            let mut lookahead = self.chars.clone();
            if lookahead.next() == Some('-') && lookahead.peek().is_some_and(|&n| n != ']') {
                self.chars.next();
                let hi = match self.chars.next().ok_or("unclosed `[`")? {
                    '\\' => {
                        let esc = self.escape()?;
                        match esc.ranges.as_slice() {
                            [(a, b)] if a == b && !esc.negated => *a,
                            _ => return Err("a class escape cannot end a range".into()),
                        }
                    }
                    c => c,
                };
                if hi < lo {
                    return Err(format!("range {lo}-{hi} is reversed"));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Ok(Class { ranges, negated })
    }
}

#[derive(Debug)]
struct Nfa {
    /// `class[i]` with `target[i]`: the character transition out of state `i`, if any.
    class: Vec<Option<(Class, usize)>>,
    /// `closure[i]`: the states reachable from `i` by epsilon edges, `i` included.
    closure: Vec<u64>,
    start: u64,
    accept: u64,
}

struct Builder {
    class: Vec<Option<(Class, usize)>>,
    eps: Vec<Vec<usize>>,
}

impl Builder {
    fn state(&mut self) -> Result<usize, String> {
        if self.class.len() == MAX_PATTERN_STATES {
            return Err(format!(
                "compiles to more than {MAX_PATTERN_STATES} NFA states"
            ));
        }
        self.class.push(None);
        self.eps.push(Vec::new());
        Ok(self.class.len() - 1)
    }

    /// Build `ast` from `from`, returning the state it ends in.
    fn build(&mut self, ast: &Ast, from: usize) -> Result<usize, String> {
        match ast {
            Ast::Class(c) => {
                let to = self.state()?;
                self.class[from] = Some((c.clone(), to));
                Ok(to)
            }
            Ast::Concat(items) => {
                let mut at = from;
                for item in items {
                    // A state carries at most one character edge: give each item a fresh entry.
                    let entry = self.state()?;
                    self.eps[at].push(entry);
                    at = self.build(item, entry)?;
                }
                Ok(at)
            }
            Ast::Alt(arms) => {
                let end = self.state()?;
                for arm in arms {
                    let entry = self.state()?;
                    self.eps[from].push(entry);
                    let out = self.build(arm, entry)?;
                    self.eps[out].push(end);
                }
                Ok(end)
            }
            Ast::Repeat(inner, min, max) => {
                let mut at = from;
                for _ in 0..*min {
                    let entry = self.state()?;
                    self.eps[at].push(entry);
                    at = self.build(inner, entry)?;
                }
                match max {
                    None => {
                        let entry = self.state()?;
                        self.eps[at].push(entry);
                        let out = self.build(inner, entry)?;
                        let end = self.state()?;
                        self.eps[at].push(end);
                        self.eps[out].push(entry);
                        self.eps[out].push(end);
                        Ok(end)
                    }
                    Some(max) => {
                        let end = self.state()?;
                        self.eps[at].push(end);
                        for _ in *min..*max {
                            let entry = self.state()?;
                            self.eps[at].push(entry);
                            at = self.build(inner, entry)?;
                            self.eps[at].push(end);
                        }
                        Ok(end)
                    }
                }
            }
        }
    }
}

impl Nfa {
    fn compile(pattern: &str) -> Result<Self, String> {
        let body = pattern
            .strip_prefix('^')
            .and_then(|p| p.strip_suffix('$'))
            .filter(|p| !p.ends_with('\\') || p.ends_with("\\\\"))
            .ok_or("must be anchored as `^…$`")?;
        let mut parser = Parser {
            chars: body.chars().peekable(),
        };
        let ast = parser.alt()?;
        if parser.chars.next().is_some() {
            return Err("unbalanced `)`".into());
        }
        let mut b = Builder {
            class: Vec::new(),
            eps: Vec::new(),
        };
        let start = b.state()?;
        let accept = b.build(&ast, start)?;
        let n = b.class.len();
        let mut closure = vec![0u64; n];
        for (i, slot) in closure.iter_mut().enumerate() {
            let mut stack = vec![i];
            while let Some(s) = stack.pop() {
                if *slot & (1 << s) == 0 {
                    *slot |= 1 << s;
                    stack.extend(&b.eps[s]);
                }
            }
        }
        Ok(Self {
            start: closure[start],
            accept: 1 << accept,
            class: b.class,
            closure,
        })
    }

    fn step(&self, set: u64, c: char) -> u64 {
        let mut out = 0;
        let mut rest = set;
        while rest != 0 {
            let i = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            if let Some((class, to)) = &self.class[i] {
                if class.matches(c) {
                    out |= self.closure[*to];
                }
            }
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests;
