//! The JSON-constraint adapter for [`LlamaProvider`](super::LlamaProvider)'s decode (sc-27302): a
//! `core_llm::JsonConstraint` behind the engine's constraint-mask seams.

use std::borrow::Cow;

use super::*;

/// Adapts a `core_llm::JsonConstraint` to the engine's [`ConstraintMask`] decode seam.
pub(super) struct JsonMask<'a> {
    inner: JsonConstraint<'a>,
    table: &'a ConstraintDecodeTable,
    stop_ids: Vec<u32>,
    accepted: Vec<i32>,
    initial_reasoning: bool,
    reasoning: bool,
    reasoning_tail: String,
    /// The only token that ends the reasoning, when its text alone does not.
    close: Option<u32>,
    allow: Vec<bool>,
    allow_packed: Vec<u32>,
}

impl<'a> JsonMask<'a> {
    #[cfg(test)]
    pub(super) fn new(
        table: &'a ConstraintDecodeTable,
        stop_ids: impl IntoIterator<Item = u32>,
        reasoning: bool,
    ) -> Self {
        Self::for_constraint(&Constraint::Json, table, stop_ids, reasoning)
    }

    /// Enforce `constraint` (any [`Constraint`] kind) once the reasoning block, if open, closes.
    pub(super) fn for_constraint(
        constraint: &Constraint,
        table: &'a ConstraintDecodeTable,
        stop_ids: impl IntoIterator<Item = u32>,
        reasoning: bool,
    ) -> Self {
        let stop_ids = stop_ids.into_iter().collect::<Vec<_>>();
        Self {
            inner: JsonConstraint::for_constraint(constraint, table, stop_ids.iter().copied()),
            table,
            stop_ids,
            accepted: Vec::new(),
            initial_reasoning: reasoning,
            reasoning,
            reasoning_tail: String::new(),
            close: None,
            allow: vec![false; table.pieces.len()],
            allow_packed: vec![0u32; table.pieces.len().div_ceil(32)],
        }
    }

    /// Let only the token `close`, if one is given, end the reasoning, and not text that spells it.
    pub(super) fn closed_by(self, close: Option<u32>) -> Self {
        Self { close, ..self }
    }

    pub(super) fn accept_reasoning_piece(&mut self, piece: &str) {
        self.reasoning_tail.push_str(piece);
        if let Some(end) = self.reasoning_tail.find("</think>") {
            let answer = self.reasoning_tail[end + "</think>".len()..].to_string();
            self.reasoning = false;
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

    fn fill_reasoning_allow(&mut self) {
        for (id, slot) in self.allow.iter_mut().enumerate() {
            if self.stop_ids.contains(&(id as u32)) {
                *slot = false;
                continue;
            }
            if self.close.is_some() {
                *slot = true;
                continue;
            }
            let mut candidate = self.reasoning_tail.clone();
            candidate.push_str(&self.table.pieces[id]);
            *slot = candidate
                .find("</think>")
                .is_none_or(|end| self.inner.allows_text(&candidate[end + "</think>".len()..]));
        }
    }
}

impl ConstraintMask for JsonMask<'_> {
    fn allowed(&mut self) -> &[bool] {
        if !self.reasoning {
            return self.inner.allowed();
        }
        self.fill_reasoning_allow();
        &self.allow
    }

    fn allowed_packed(&mut self, vocab: usize) -> Cow<'_, [u32]> {
        self.allowed_packed_cached(vocab).0
    }

    fn allowed_packed_cached(&mut self, vocab: usize) -> (Cow<'_, [u32]>, Option<u64>, bool) {
        let need_words = vocab.div_ceil(32);
        if !self.reasoning {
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
            let any = core_llm::mask_has_any_allowed(&self.allow_packed, vocab);
            return (Cow::Borrowed(&self.allow_packed), Some(mask_id), any);
        }
        self.fill_reasoning_allow();
        let len = vocab.min(self.allow.len());
        core_llm::pack_allow_mask_into(&self.allow[..len], &mut self.allow_packed);
        if self.allow_packed.len() < need_words {
            self.allow_packed.resize(need_words, 0);
        }
        let any = core_llm::mask_has_any_allowed(&self.allow_packed, vocab);
        (Cow::Borrowed(&self.allow_packed), None, any)
    }

    fn accept(&mut self, token: i32) {
        if self.reasoning && self.close.is_some() {
            self.reasoning = self.close != Some(token as u32);
        } else if self.reasoning {
            let piece = self
                .table
                .pieces
                .get(token as usize)
                .cloned()
                .unwrap_or_default();
            self.accept_reasoning_piece(&piece);
        } else {
            self.inner.accept(token as u32);
        }
        self.accepted.push(token);
    }
}

impl RewindableConstraintMask for JsonMask<'_> {
    fn checkpoint(&self) -> usize {
        self.accepted.len()
    }

    fn rewind(&mut self, checkpoint: usize) {
        if checkpoint == self.accepted.len() {
            return;
        }
        self.accepted.truncate(checkpoint);
        // Back to the document start; the inner constraint keeps the masks it has computed.
        self.inner.restart();
        self.reasoning_tail.clear();
        self.reasoning = self.initial_reasoning;
        // Replay committed tokens to restore both the reasoning phase and JSON grammar.
        let accepted = self.accepted.clone();
        for token in accepted {
            self.accept(token);
        }
        self.accepted.truncate(checkpoint);
    }

    fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        if self.reasoning {
            Vec::new()
        } else {
            self.inner.forced_tokens(max_len)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::JsonSchema;
    use std::collections::HashSet;

    #[test]
    fn json_mask_forced_tokens_and_packed_bitset_honor_reasoning_and_rewind() {
        let schema = JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "string", "const": "yes"},
                "b": {"type": "string", "enum": ["no", "ok"]}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        }))
        .unwrap();
        let pieces = [
            "{\"a\":\"",
            "yes\"",
            ",\"b\":\"",
            "no\"",
            "ok\"",
            "}",
            "</think>",
            "",
        ];
        let table = ConstraintDecodeTable {
            pieces: pieces.iter().map(|s| (*s).to_string()).collect(),
            special: HashSet::from([7u32]),
        };

        // While reasoning is active, forced_tokens stays empty and packed bitmask tracks reasoning.
        let mut mask =
            JsonMask::for_constraint(&Constraint::JsonSchema(schema), &table, [7u32], true);
        assert_eq!(mask.forced_tokens(8), Vec::<i32>::new());
        let (packed_r, id_r, any_r) = mask.allowed_packed_cached(table.pieces.len());
        assert!(id_r.is_none());
        assert!(any_r);
        assert_eq!(packed_r[0] & (1 << 7), 0, "stop disabled while reasoning");

        // Close reasoning -> deterministic jump-forward emits [0, 1, 2] without mutating state.
        let cp_before = mask.checkpoint();
        mask.accept(6);
        assert_eq!(mask.forced_tokens(8), vec![0, 1, 2]);
        let (packed_j, id_j, any_j) = mask.allowed_packed_cached(table.pieces.len());
        assert!(id_j.is_some());
        assert!(any_j);
        assert_eq!(packed_j[0] & 1, 1);

        // Rewinding back into reasoning restores reasoning-phase empty forced_tokens cleanly.
        mask.rewind(cp_before);
        assert_eq!(mask.forced_tokens(8), Vec::<i32>::new());
    }
}
