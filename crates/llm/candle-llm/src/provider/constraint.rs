//! The JSON-constraint adapter for [`LlamaProvider`](super::LlamaProvider)'s decode (sc-27302): a
//! `core_llm::ReasoningJsonMask` behind the engine's constraint-mask seams.

use std::borrow::Cow;

use core_llm::ReasoningJsonMask;

use super::*;

/// Adapts a `core_llm::ReasoningJsonMask` to the engine's [`ConstraintMask`] decode seam.
pub(super) struct JsonMask<'a> {
    inner: ReasoningJsonMask<'a>,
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
        Self {
            inner: ReasoningJsonMask::for_constraint(constraint, table, stop_ids, reasoning),
        }
    }

    /// Let only the token `close`, if one is given, end the reasoning, and not text that spells it.
    pub(super) fn closed_by(self, close: Option<u32>) -> Self {
        Self {
            inner: self.inner.closed_by(close),
        }
    }

    /// Allow opening a reasoning block at token 0 via `open` + `suffix` (e.g. Gemma 4
    /// `<|channel>` + `"thought\n"`) before applying the JSON constraint.
    pub(super) fn with_optional_open(self, open: Option<u32>, suffix: &'static str) -> Self {
        Self {
            inner: self.inner.with_optional_open(open, suffix),
        }
    }
}

impl ConstraintMask for JsonMask<'_> {
    fn allowed(&mut self) -> &[bool] {
        self.inner.allowed()
    }

    fn allowed_packed(&mut self, vocab: usize) -> Cow<'_, [u32]> {
        self.allowed_packed_cached(vocab).0
    }

    fn allowed_packed_cached(&mut self, vocab: usize) -> (Cow<'_, [u32]>, Option<u64>, bool) {
        self.inner.allowed_packed_cached(vocab)
    }

    fn accept(&mut self, token: i32) {
        self.inner.accept(token);
    }
}

impl RewindableConstraintMask for JsonMask<'_> {
    fn checkpoint(&self) -> usize {
        self.inner.checkpoint()
    }

    fn rewind(&mut self, checkpoint: usize) {
        self.inner.rewind(checkpoint);
    }

    fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        self.inner.forced_tokens(max_len)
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
        let table = ConstraintDecodeTable::new(
            pieces.iter().map(|s| (*s).to_string()).collect(),
            HashSet::from([7u32]),
        );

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
