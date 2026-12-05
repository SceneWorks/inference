//! A character trie over a vocabulary, so a mask is computed by walking the grammar along shared
//! token prefixes instead of feeding every token from the start.
//!
//! Tokens that share a prefix share that prefix's grammar steps, and a prefix the grammar refuses
//! prunes every token under it at once. At a structural position the grammar accepts only a few
//! first characters, so the walk visits a few thousand trie edges instead of every token's text;
//! inside a string almost everything is live and the walk costs at most what a full scan costs.

use std::collections::HashSet;
use std::fmt;

/// One grammar's single-character step, from a state into a caller-owned buffer.
pub(crate) trait CharStep {
    type State;
    /// Feed `c` from `from` into `into`; whether the result is still a valid prefix.
    fn step(&self, from: &Self::State, c: char, into: &mut Self::State) -> bool;
}

/// The vocabulary's non-special token texts as a character trie, laid out in preorder: node 0 is
/// the empty prefix, a node's subtree is the contiguous range `i..end[i]`, its first child is
/// `i + 1`, and each child's next sibling is that child's `end`.
#[derive(Clone)]
pub(crate) struct VocabTrie {
    /// The character on the edge into each node (`'\0'` for the root).
    ch: Vec<char>,
    end: Vec<u32>,
    /// Tokens whose text ends at node `i` are `ids[tok[i]..tok[i + 1]]`.
    tok: Vec<u32>,
    ids: Vec<u32>,
    /// The longest token, in characters: the walk's deepest node.
    max_depth: usize,
}

impl fmt::Debug for VocabTrie {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VocabTrie")
            .field("nodes", &self.ch.len())
            .field("tokens", &self.ids.len())
            .field("max_depth", &self.max_depth)
            .finish()
    }
}

impl VocabTrie {
    /// Index every token of `pieces` except the `special` ones.
    pub(crate) fn build(pieces: &[String], special: &HashSet<u32>) -> Self {
        let mut order: Vec<u32> = (0..pieces.len() as u32)
            .filter(|id| !special.contains(id))
            .collect();
        // UTF-8 byte order is code point order, so sorted texts visit the trie in preorder.
        order.sort_by(|&a, &b| pieces[a as usize].cmp(&pieces[b as usize]));
        let mut trie = Self {
            ch: vec!['\0'],
            end: vec![0],
            tok: vec![0],
            ids: Vec::with_capacity(order.len()),
            max_depth: 0,
        };
        // `path[d]` is the open node at depth `d`; `prev` the previous token's characters.
        let mut path: Vec<u32> = vec![0];
        let mut prev: Vec<char> = Vec::new();
        let mut chars: Vec<char> = Vec::new();
        for id in order {
            chars.clear();
            chars.extend(pieces[id as usize].chars());
            let shared = prev.iter().zip(&chars).take_while(|(a, b)| a == b).count();
            while path.len() > shared + 1 {
                let done = path.pop().expect("the root stays open") as usize;
                trie.end[done] = trie.ch.len() as u32;
            }
            for &c in &chars[shared..] {
                path.push(trie.ch.len() as u32);
                trie.ch.push(c);
                trie.end.push(0);
                trie.tok.push(trie.ids.len() as u32);
            }
            // A token ends at the newest node: equal texts are adjacent, and a text that is a
            // prefix of another sorts first.
            trie.ids.push(id);
            trie.max_depth = trie.max_depth.max(chars.len());
            std::mem::swap(&mut prev, &mut chars);
        }
        let nodes = trie.ch.len() as u32;
        for done in path {
            trie.end[done as usize] = nodes;
        }
        trie.tok.push(trie.ids.len() as u32);
        trie
    }

    /// Nodes in the trie, the root included.
    #[cfg(test)]
    pub(crate) fn ch_len(&self) -> usize {
        self.ch.len()
    }

    /// Bytes held by the index.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.ch.len() * 4 + self.end.len() * 4 + self.tok.len() * 4 + self.ids.len() * 4
    }

    /// How many grammar states a walk needs: one per depth.
    pub(crate) fn depth(&self) -> usize {
        self.max_depth + 1
    }

    fn tokens(&self, node: usize) -> &[u32] {
        &self.ids[self.tok[node] as usize..self.tok[node + 1] as usize]
    }

    /// Set bit `id` of the LSB-first packed `allow` for every token whose whole text the grammar
    /// accepts from `states[0]`.
    /// `states` holds at least [`depth`](Self::depth) buffers. Returns the trie edges stepped.
    pub(crate) fn walk<G: CharStep>(
        &self,
        grammar: &G,
        states: &mut [G::State],
        allow: &mut [u32],
    ) -> usize {
        for &id in self.tokens(0) {
            allow[id as usize >> 5] |= 1 << (id & 31);
        }
        self.walk_from(grammar, 0, states, allow)
    }

    fn walk_from<G: CharStep>(
        &self,
        grammar: &G,
        node: usize,
        states: &mut [G::State],
        allow: &mut [u32],
    ) -> usize {
        let (cur, rest) = states
            .split_first_mut()
            .expect("one state buffer per trie depth");
        let mut stepped = 0;
        let end = self.end[node] as usize;
        let mut child = node + 1;
        while child < end {
            stepped += 1;
            if grammar.step(cur, self.ch[child], &mut rest[0]) {
                for &id in self.tokens(child) {
                    allow[id as usize >> 5] |= 1 << (id & 31);
                }
                if self.end[child] as usize > child + 1 {
                    stepped += self.walk_from(grammar, child, rest, allow);
                }
            }
            child = self.end[child] as usize;
        }
        stepped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grammar over plain strings: accepts any prefix of one of its words.
    struct Words(Vec<&'static str>);

    impl CharStep for Words {
        type State = String;
        fn step(&self, from: &String, c: char, into: &mut String) -> bool {
            into.clear();
            into.push_str(from);
            into.push(c);
            self.0.iter().any(|w| w.starts_with(into.as_str()))
        }
    }

    #[test]
    fn the_walk_admits_exactly_the_tokens_a_full_scan_admits() {
        let pieces: Vec<String> = [
            "", "a", "ab", "abc", "abd", "b", "ab", "é", "éa", "x", "abcde", "<s>", "",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let special = HashSet::from([11u32]);
        let trie = VocabTrie::build(&pieces, &special);
        assert_eq!(trie.depth(), 6);
        let grammar = Words(vec!["abcd", "éa", "<s>"]);
        let mut states = vec![String::new(); trie.depth()];
        let mut packed = vec![0u32; pieces.len().div_ceil(32)];
        trie.walk(&grammar, &mut states, &mut packed);
        let allow: Vec<bool> = (0..pieces.len())
            .map(|id| packed[id >> 5] >> (id & 31) & 1 == 1)
            .collect();
        let full: Vec<bool> = pieces
            .iter()
            .enumerate()
            .map(|(id, p)| {
                !special.contains(&(id as u32))
                    && grammar.0.iter().any(|w| w.starts_with(p.as_str()))
            })
            .collect();
        assert_eq!(allow, full);
    }
}
