//! Incremental online suffix automaton for zero-latency prompt-lookup speculation (SW-7360).
//!
//! [`SuffixAutomaton`] maintains the standard linear-size (`<= 2N` states) online suffix
//! automaton over the token history (`prompt || generated`), supporting `O(1)` amortized token
//! append ([`SuffixAutomaton::push`] / [`SuffixAutomaton::extend`] /
//! [`SuffixAutomaton::sync_to`]) and `O(1)` lookup of the longest suffix that occurred strictly
//! earlier in the history ([`SuffixAutomaton::propose`]).
//!
//! Used by both native engines (`mlx-llm`, `candle-llm`) as a zero-draft-cost per-step fast path
//! ahead of `BlockDraftProposer` (DFlash2 / DSpine) on high-overlap workloads such as condense
//! and prompt editing: any suffix match of at least [`PROMPT_LOOKUP_CASCADE_MIN_MATCH`] (4)
//! tokens with available continuation tokens emits a linear speculative proposal directly without
//! running a neural draft forward pass or waiting for mid-request probe/dwell windows.

use std::collections::HashMap;

/// Minimum matched suffix length (in tokens) required to trigger the zero-latency per-step
/// prompt-lookup cascade ahead of `BlockDraft` (SW-7360 AC1).
pub const PROMPT_LOOKUP_CASCADE_MIN_MATCH: usize = 4;

/// Sentinel state index / position representing `None`.
const NONE: u32 = u32::MAX;

/// Maximum small-vector transition entries before promoting a state to a `HashMap`.
const SMALL_TRANSITION_CAP: usize = 8;

/// Bounded suffix-link hops updated per `push` to track the rightmost occurrence of recent
/// suffixes in strictly `O(1)` worst-case time per token.
const RIGHTMOST_PROPAGATION_HOPS: usize = 32;

/// Compact transition table for a suffix-automaton state.
///
/// Over natural-language token streams, >90% of SAM states have out-degree 0 or 1, so keeping
/// `Empty` and `One` inline avoids heap allocations for nearly all states while promoting high
/// out-degree states (like the root) to a `HashMap` for `O(1)` lookup.
#[derive(Clone, Debug)]
#[allow(clippy::box_collection)] // Keep `Transitions` (and `SamState`) small for the >90% Empty/One states.
enum Transitions {
    Empty,
    One(i32, u32),
    Small(Box<Vec<(i32, u32)>>),
    Map(Box<HashMap<i32, u32>>),
}

impl Transitions {
    #[inline]
    fn get(&self, token: i32) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::One(k, v) => (*k == token).then_some(*v),
            Self::Small(entries) => entries.iter().find_map(|&(k, v)| (k == token).then_some(v)),
            Self::Map(map) => map.get(&token).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, token: i32, next: u32) {
        match self {
            Self::Empty => {
                *self = Self::One(token, next);
            }
            Self::One(k, v) => {
                if *k == token {
                    *v = next;
                } else {
                    let mut entries = Vec::with_capacity(4);
                    entries.push((*k, *v));
                    entries.push((token, next));
                    *self = Self::Small(Box::new(entries));
                }
            }
            Self::Small(entries) => {
                for (k, v) in entries.iter_mut() {
                    if *k == token {
                        *v = next;
                        return;
                    }
                }
                if entries.len() < SMALL_TRANSITION_CAP {
                    entries.push((token, next));
                } else {
                    let mut map = HashMap::with_capacity(entries.len() * 2);
                    for &(k, v) in entries.iter() {
                        map.insert(k, v);
                    }
                    map.insert(token, next);
                    *self = Self::Map(Box::new(map));
                }
            }
            Self::Map(map) => {
                map.insert(token, next);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SamState {
    /// Length of the longest substring in this endpos equivalence class.
    len: u32,
    /// Suffix link (`NONE` only for the root state `0`).
    link: u32,
    /// Most recent known 0-based end index of an occurrence of this state.
    last_pos: u32,
    /// Second most recent known 0-based end index (`< last_pos`), or `NONE`.
    prev_pos: u32,
    /// Outgoing token transitions.
    transitions: Transitions,
}

/// Incremental linear-size suffix automaton over a token history for zero-latency prompt lookup.
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    tokens: Vec<i32>,
    states: Vec<SamState>,
    last: u32,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomaton {
    /// Create an empty suffix automaton.
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Create an empty suffix automaton pre-sized for `token_capacity` tokens (at most `2 * N`
    /// states).
    pub fn with_capacity(token_capacity: usize) -> Self {
        let mut states = Vec::with_capacity(token_capacity.saturating_mul(2).max(1));
        states.push(SamState {
            len: 0,
            link: NONE,
            last_pos: NONE,
            prev_pos: NONE,
            transitions: Transitions::Empty,
        });
        Self {
            tokens: Vec::with_capacity(token_capacity),
            states,
            last: 0,
        }
    }

    /// Build a suffix automaton initialized with `tokens`.
    pub fn from_tokens(tokens: &[i32]) -> Self {
        let mut sam = Self::with_capacity(tokens.len());
        sam.extend(tokens);
        sam
    }

    /// Number of tokens currently indexed.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no tokens have been indexed yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of automaton states (always `<= max(1, 2 * len)`).
    #[inline]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Append one token to the indexed history in `O(1)` amortized time.
    pub fn push(&mut self, token: i32) {
        let Ok(pos) = u32::try_from(self.tokens.len()) else {
            return;
        };
        if self.states.len() >= (u32::MAX as usize) - 2 {
            return;
        }
        self.tokens.push(token);

        let cur = self.states.len() as u32;
        let cur_len = self.states[self.last as usize].len.saturating_add(1);
        self.states.push(SamState {
            len: cur_len,
            link: NONE,
            last_pos: pos,
            prev_pos: NONE,
            transitions: Transitions::Empty,
        });

        let mut p = self.last;
        while p != NONE && self.states[p as usize].transitions.get(token).is_none() {
            self.states[p as usize].transitions.insert(token, cur);
            p = self.states[p as usize].link;
        }

        if p == NONE {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize]
                .transitions
                .get(token)
                .expect("loop terminated on existing transition");
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let cloned = {
                    let q_state = &self.states[q as usize];
                    SamState {
                        len: self.states[p as usize].len + 1,
                        link: q_state.link,
                        last_pos: q_state.last_pos,
                        prev_pos: q_state.prev_pos,
                        transitions: q_state.transitions.clone(),
                    }
                };
                self.states.push(cloned);
                while p != NONE && self.states[p as usize].transitions.get(token) == Some(q) {
                    self.states[p as usize].transitions.insert(token, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }

        // Propagate `pos` along a bounded number of suffix links so repeated suffixes track their
        // rightmost occurrence while preserving `prev_pos < pos` for strictly-earlier queries.
        let mut anc = self.states[cur as usize].link;
        let mut hops = 0usize;
        while anc != NONE && anc != 0 && hops < RIGHTMOST_PROPAGATION_HOPS {
            let st = &mut self.states[anc as usize];
            if st.last_pos != pos {
                st.prev_pos = st.last_pos;
                st.last_pos = pos;
            }
            anc = st.link;
            hops += 1;
        }

        self.last = cur;
    }

    /// Append a slice of tokens incrementally.
    pub fn extend(&mut self, tokens: &[i32]) {
        self.tokens.reserve(tokens.len());
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Synchronize the automaton with a monotonically growing `history` slice by appending only
    /// tokens past [`Self::len`]. If `history` ever diverged or shrank, rebuilds cleanly.
    pub fn sync_to(&mut self, history: &[i32]) {
        if history.len() >= self.tokens.len() && history[..self.tokens.len()] == self.tokens[..] {
            if history.len() > self.tokens.len() {
                self.extend(&history[self.tokens.len()..]);
            }
        } else {
            *self = Self::from_tokens(history);
        }
    }

    /// Append only newly committed tokens from a monotonically growing `history` slice in
    /// amortized `O(new_tokens)` time without rescanning the already-indexed prefix.
    ///
    /// Falls back to a full rebuild only if `history` shrank or its boundary token changed.
    /// In debug builds, verifies the full prefix invariant.
    pub fn extend_monotonic(&mut self, history: &[i32]) {
        let cur = self.tokens.len();
        if history.len() >= cur && (cur == 0 || history[cur - 1] == self.tokens[cur - 1]) {
            debug_assert_eq!(&history[..cur], &self.tokens[..]);
            if history.len() > cur {
                self.extend(&history[cur..]);
            }
        } else {
            *self = Self::from_tokens(history);
        }
    }

    /// Return `(match_len, continuation_start)` for the longest suffix of the indexed history that
    /// occurred strictly earlier, or `None` if no non-empty earlier occurrence exists.
    ///
    /// Guarantees `continuation_start < self.len()`, so at least one continuation token follows
    /// the matched occurrence.
    #[inline]
    pub fn longest_suffix_match(&self) -> Option<(usize, usize)> {
        if self.tokens.len() < 2 {
            return None;
        }
        let pos = (self.tokens.len() - 1) as u32;
        let link = self.states[self.last as usize].link;
        if link == NONE || link == 0 {
            return None;
        }
        let st = &self.states[link as usize];
        let match_len = st.len as usize;
        if match_len == 0 {
            return None;
        }
        let earlier = if st.last_pos < pos {
            st.last_pos
        } else if st.prev_pos < pos {
            st.prev_pos
        } else {
            return None;
        };
        let from = (earlier as usize) + 1;
        (from < self.tokens.len()).then_some((match_len, from))
    }

    /// Propose up to `max_proposal` continuation tokens if the longest strictly-earlier suffix
    /// match has length `>= min_match`. Returns `(match_len, proposal)` or `None`.
    pub fn propose_with_match_len(
        &self,
        min_match: usize,
        max_proposal: usize,
    ) -> Option<(usize, Vec<i32>)> {
        if min_match == 0 || max_proposal == 0 || self.tokens.len() <= min_match {
            return None;
        }
        let (match_len, from) = self.longest_suffix_match()?;
        if match_len < min_match {
            return None;
        }
        let end = from.saturating_add(max_proposal).min(self.tokens.len());
        (from < end).then(|| (match_len, self.tokens[from..end].to_vec()))
    }

    /// Propose up to `max_proposal` continuation tokens if the longest strictly-earlier suffix
    /// match has length `>= min_match`, else `None`.
    pub fn propose(&self, min_match: usize, max_proposal: usize) -> Option<Vec<i32>> {
        self.propose_with_match_len(min_match, max_proposal)
            .map(|(_, tokens)| tokens)
    }
}

/// Shared exponential miss-backoff state for the zero-latency prompt-lookup cascade (`SW-7360`).
///
/// Used identically by [`AdaptiveSpeculativeController`](crate::AdaptiveSpeculativeController)
/// (single-request decode) and continuous-batching `BlockDraft` slot drivers so recurring
/// non-verbatim n-grams (e.g. JSON boilerplate) back off `2 -> 4 -> 8` steps after low-acceptance
/// (`drafts >= 2 && accepted < 2`) cascade steps and reset immediately on `accepted >= 2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookupCascadeBackoff {
    cooldown: u8,
    miss_streak: u8,
}

impl LookupCascadeBackoff {
    /// Whether the cascade is currently allowed to fire (`cooldown == 0`).
    #[inline]
    pub const fn is_ready(&self) -> bool {
        self.cooldown == 0
    }

    /// Remaining non-cascade steps before the cascade may fire again.
    #[inline]
    pub const fn cooldown(&self) -> u8 {
        self.cooldown
    }

    /// Consecutive low-acceptance (`drafts >= 2 && accepted < 2`) cascade steps.
    #[inline]
    pub const fn miss_streak(&self) -> u8 {
        self.miss_streak
    }

    /// Record the verification outcome of a cascade step.
    pub fn record_cascade_outcome(&mut self, drafts: usize, accepted: usize) {
        if drafts >= 2 && accepted < 2 {
            self.miss_streak = self.miss_streak.saturating_add(1);
            self.cooldown = (2u8 << (self.miss_streak - 1).min(2)).min(8);
        } else if accepted >= 2 {
            self.miss_streak = 0;
            self.cooldown = 0;
        }
    }

    /// Advance one non-cascade step, decrementing any active cooldown by 1.
    #[inline]
    pub fn tick_non_cascade_step(&mut self) {
        self.cooldown = self.cooldown.saturating_sub(1);
    }
}

/// Shared zero-latency per-step suffix-automaton prompt-lookup cascade (`SW-7360`).
///
/// Incrementally appends newly committed tokens from `history` into `sam`, proposes up to
/// `max_drafts` continuation tokens when the trailing suffix matches an earlier span of
/// `>= PROMPT_LOOKUP_CASCADE_MIN_MATCH` tokens, truncates at the first stop token (inclusive),
/// trims to the prefix permitted by `filter_valid_prefix` (if any constraint mask is active), and
/// returns `Some(drafts)` when at least `min_drafts` valid tokens remain.
pub fn propose_lookup_cascade<F>(
    sam: &mut SuffixAutomaton,
    history: &[i32],
    max_drafts: usize,
    min_drafts: usize,
    stop_tokens: &[i32],
    filter_valid_prefix: F,
) -> Option<Vec<i32>>
where
    F: FnOnce(&[i32]) -> usize,
{
    if max_drafts == 0 || min_drafts == 0 {
        return None;
    }
    sam.extend_monotonic(history);
    let mut cand = sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, max_drafts)?;
    if let Some(stop) = cand.iter().position(|t| stop_tokens.contains(t)) {
        cand.truncate(stop + 1);
    }
    let valid_len = filter_valid_prefix(&cand).min(cand.len());
    cand.truncate(valid_len);
    (cand.len() >= min_drafts).then_some(cand)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force oracle: exact longest strictly-earlier suffix match and its rightmost end index.
    fn brute_longest_rightmost_match(tokens: &[i32]) -> Option<(usize, usize)> {
        let len = tokens.len();
        if len < 2 {
            return None;
        }
        let last = tokens[len - 1];
        let mut best_len = 0usize;
        let mut best_end = 0usize;
        for end in (0..len - 1).rev() {
            if tokens[end] != last {
                continue;
            }
            let max_possible = end + 1;
            let mut n = 1usize;
            while n < max_possible && tokens[end - n] == tokens[len - 1 - n] {
                n += 1;
            }
            if n > best_len {
                best_len = n;
                best_end = end;
            }
        }
        (best_len > 0).then_some((best_len, best_end + 1))
    }

    #[test]
    fn empty_short_and_below_min_match_return_none() {
        let mut sam = SuffixAutomaton::new();
        assert!(sam.is_empty());
        assert_eq!(sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 8), None);

        // 3-token match (< 4) must not trigger cascade.
        sam.extend(&[10, 20, 30, 40, 99, 10, 20, 30]);
        assert_eq!(sam.longest_suffix_match(), Some((3, 3)));
        assert_eq!(sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 8), None);
        assert_eq!(sam.propose(3, 8), Some(vec![40, 99, 10, 20, 30]));
        assert_eq!(sam.propose(3, 0), None);
        assert_eq!(sam.propose(0, 4), None);
    }

    #[test]
    fn triggers_at_exact_four_tokens_and_clamps_to_max_proposal() {
        let mut sam = SuffixAutomaton::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 99, 1, 2, 3]);
        assert_eq!(sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 4), None);
        sam.push(4);
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 4),
            Some(vec![5, 6, 7, 8])
        );
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 2),
            Some(vec![5, 6])
        );
    }

    #[test]
    fn prefers_rightmost_occurrence_of_repeated_match() {
        // `[1, 2, 3, 4]` appears twice before the tail: first followed by `[10, 11]`, then by
        // `[20, 21]`. The rightmost earlier occurrence must win.
        let tokens = [1, 2, 3, 4, 10, 11, 99, 1, 2, 3, 4, 20, 21, 88, 1, 2, 3, 4];
        let sam = SuffixAutomaton::from_tokens(&tokens);
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 2),
            Some(vec![20, 21])
        );
    }

    #[test]
    fn prefers_longest_suffix_over_shorter_more_recent_suffix() {
        // Earlier 6-token match `[1, 2, 3, 4, 5, 6] -> 100`, later 4-token match
        // `[3, 4, 5, 6] -> 200`. Tail ends with `[1, 2, 3, 4, 5, 6]`: longest match wins.
        let tokens = [
            1, 2, 3, 4, 5, 6, 100, 101, 77, 3, 4, 5, 6, 200, 201, 88, 1, 2, 3, 4, 5, 6,
        ];
        let sam = SuffixAutomaton::from_tokens(&tokens);
        assert_eq!(
            sam.propose_with_match_len(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 2),
            Some((6, vec![100, 101]))
        );
    }

    #[test]
    fn periodic_and_self_overlapping_tails_always_have_continuation() {
        // Constant run: `[7, 7, 7, 7, 7]` has match length 4 ending at index 3, continuation `[7]`.
        let sam_run = SuffixAutomaton::from_tokens(&[7, 7, 7, 7, 7]);
        assert_eq!(
            sam_run.propose_with_match_len(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 8),
            Some((4, vec![7]))
        );

        // Periodic `[1, 2, 3, 4, 1, 2, 3, 4]`: match length 4 ending at index 3, continuation
        // `[1, 2, 3, 4]`.
        let sam_per = SuffixAutomaton::from_tokens(&[1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(
            sam_per.propose_with_match_len(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 8),
            Some((4, vec![1, 2, 3, 4]))
        );
    }

    #[test]
    fn sync_to_handles_incremental_growth_and_reset() {
        let mut sam = SuffixAutomaton::from_tokens(&[1, 2, 3, 4, 5, 6]);
        let history = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4];
        sam.sync_to(&history);
        assert_eq!(sam.len(), history.len());
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 2),
            Some(vec![5, 6])
        );

        // Diverged history rebuilds cleanly.
        let other = [40, 41, 42, 43, 44, 45, 99, 40, 41, 42, 43];
        sam.sync_to(&other);
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 2),
            Some(vec![44, 45])
        );
    }

    #[test]
    fn differential_against_brute_force_oracle_across_random_and_repetitive_streams() {
        let mut seed = 0x5EED_7360_1234_5678u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };

        for vocab in [2i32, 4, 12, 64] {
            let mut sam = SuffixAutomaton::new();
            let mut tokens = Vec::with_capacity(240);
            for step in 0..240usize {
                let tok = if step > 30 && next_u32() % 5 == 0 {
                    // Inject verbatim copies from earlier history to exercise clones & updates.
                    tokens[(next_u32() as usize) % (step - 1)]
                } else {
                    (next_u32() as i32).rem_euclid(vocab)
                };
                tokens.push(tok);
                sam.push(tok);

                let oracle = brute_longest_rightmost_match(&tokens);
                let got = sam.longest_suffix_match();
                match (oracle, got) {
                    (None, None) => {}
                    (Some((o_len, _o_from)), Some((g_len, g_from))) => {
                        assert_eq!(
                            g_len, o_len,
                            "vocab={vocab} step={step}: match_len mismatch"
                        );
                        assert!(g_from < tokens.len(), "must have continuation");
                        let end = g_from - 1;
                        let tail_start = tokens.len() - g_len;
                        let match_start = end + 1 - g_len;
                        assert_eq!(
                            &tokens[match_start..=end],
                            &tokens[tail_start..],
                            "vocab={vocab} step={step}: matched substring mismatch"
                        );
                    }
                    other => panic!("vocab={vocab} step={step}: oracle vs sam mismatch: {other:?}"),
                }
            }
            assert!(
                sam.state_count() <= 2 * tokens.len(),
                "linear state bound violated: {} > {}",
                sam.state_count(),
                2 * tokens.len()
            );
        }
    }

    #[test]
    fn long_32k_prompt_stays_linear_size_and_finds_early_and_late_matches() {
        const PROMPT_LEN: usize = 32_768;
        // High-cardinality pseudo-random prompt so almost all transitions stay sparse except root.
        let mut prompt = Vec::with_capacity(PROMPT_LEN);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..PROMPT_LEN {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            prompt.push(((x >> 33) % 50_000) as i32);
        }
        let mut sam = SuffixAutomaton::from_tokens(&prompt);
        assert!(
            sam.state_count() <= 2 * PROMPT_LEN,
            "state count {} exceeds 2N",
            sam.state_count()
        );

        // Append a 5-token snippet from near the beginning of the 32K prompt.
        let early_slice = prompt[120..125].to_vec();
        let early_expected = prompt[125..133].to_vec();
        sam.extend(&early_slice);
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 8),
            Some(early_expected)
        );

        // Append a 5-token snippet from near the end of the 32K prompt.
        let late_slice = prompt[32_500..32_505].to_vec();
        let late_expected = prompt[32_505..32_513].to_vec();
        sam.extend(&late_slice);
        assert_eq!(
            sam.propose(PROMPT_LOOKUP_CASCADE_MIN_MATCH, 8),
            Some(late_expected)
        );
    }

    #[test]
    fn lookup_cascade_backoff_exponential_progression_and_reset() {
        let mut backoff = LookupCascadeBackoff::default();
        assert!(backoff.is_ready());
        assert_eq!(backoff.cooldown(), 0);
        assert_eq!(backoff.miss_streak(), 0);

        // Low-acceptance cascade steps back off 2 -> 4 -> 8 -> 8.
        backoff.record_cascade_outcome(4, 0);
        assert!(!backoff.is_ready());
        assert_eq!(backoff.cooldown(), 2);
        assert_eq!(backoff.miss_streak(), 1);
        backoff.tick_non_cascade_step();
        assert_eq!(backoff.cooldown(), 1);
        backoff.tick_non_cascade_step();
        assert!(backoff.is_ready());

        backoff.record_cascade_outcome(4, 1);
        assert_eq!(backoff.cooldown(), 4);
        assert_eq!(backoff.miss_streak(), 2);

        backoff.record_cascade_outcome(2, 0);
        assert_eq!(backoff.cooldown(), 8);
        assert_eq!(backoff.miss_streak(), 3);

        backoff.record_cascade_outcome(6, 0);
        assert_eq!(backoff.cooldown(), 8);
        assert_eq!(backoff.miss_streak(), 4);

        // A hit with >= 2 accepted resets both streak and cooldown immediately.
        backoff.record_cascade_outcome(6, 2);
        assert!(backoff.is_ready());
        assert_eq!(backoff.cooldown(), 0);
        assert_eq!(backoff.miss_streak(), 0);
    }

    #[test]
    fn propose_lookup_cascade_extends_monotonically_truncates_stops_and_filters() {
        let mut sam = SuffixAutomaton::from_tokens(&[10, 20, 30, 40, 50, 60, 99, 70]);
        let history = vec![10, 20, 30, 40, 50, 60, 99, 70, 10, 20, 30, 40];
        // Truncates inclusively at stop token `99`, then constraint allows first 2 tokens `[50, 60]`.
        let out = propose_lookup_cascade(&mut sam, &history, 6, 2, &[99], |cand| {
            assert_eq!(cand, &[50, 60, 99]);
            2
        });
        assert_eq!(out, Some(vec![50, 60]));
        assert_eq!(sam.len(), history.len());

        // Below `min_drafts` returns `None`.
        let none = propose_lookup_cascade(&mut sam, &history, 6, 3, &[99], |_| 2);
        assert_eq!(none, None);
    }
}
