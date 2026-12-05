//! Which rows of a Qwen4 lookup table a token reads.
//!
//! Each token hashes itself with the token before it, and with the two before it, into one row per
//! head. An end-of-text token ends the context: the tokens after it hash as if nothing came before.
//! An image or video contributes the ids of its placeholder tokens.

use super::{NgramConfig, Qwen4Moe};

/// The row numbers of one table, derived from the config alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHasher {
    multipliers: Vec<i64>,
    head_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    heads_per_ngram: usize,
    end_of_text: u32,
    table_rows: u64,
}

/// The tokens the next one is hashed with, most recent first. Cloning it saves the position, for
/// example before speculative tokens that may be rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHistory(Vec<u32>);

impl NgramHasher {
    /// The hasher of the `table`-th entry of [`NgramConfig::layers`].
    pub fn new(config: &Qwen4Moe, table: usize) -> Self {
        let config = &config.ngram;
        let heads = config.rows_per_token();
        let head_sizes: Vec<i64> = primes_from(config.head_size_base)
            .skip(table * heads)
            .take(heads)
            .collect();
        let mut rows = 0;
        let head_offsets = head_sizes
            .iter()
            .map(|size| {
                let offset = rows;
                rows += size;
                offset
            })
            .collect();
        Self {
            multipliers: multipliers(config, table as u64),
            head_sizes,
            head_offsets,
            heads_per_ngram: config.heads_per_ngram,
            end_of_text: config.end_of_text,
            table_rows: (rows as u64).next_multiple_of(config.row_multiple),
        }
    }

    /// Table rows one token reads.
    pub fn rows_per_token(&self) -> usize {
        self.head_sizes.len()
    }

    /// Rows in the whole table, its padding included.
    pub fn table_rows(&self) -> u64 {
        self.table_rows
    }

    /// The hash constants as the checkpoint stores them beside the table: `layer_multipliers`,
    /// `ngram_heads_vocab_sizes` and `ngram_heads_offsets`.
    pub(super) fn constants(&self) -> [(&'static str, &[i64]); 3] {
        [
            ("layer_multipliers", &self.multipliers),
            ("ngram_heads_vocab_sizes", &self.head_sizes),
            ("ngram_heads_offsets", &self.head_offsets),
        ]
    }

    /// The history after `tokens`: what the token following them is hashed with. An empty slice
    /// starts a sequence. Only the last few tokens matter, so a tail of the sequence is enough.
    pub fn history_after(&self, tokens: &[u32]) -> NgramHistory {
        let mut history = NgramHistory(vec![self.end_of_text; self.multipliers.len() - 1]);
        let tail = tokens.len().saturating_sub(history.0.len());
        for &token in &tokens[tail..] {
            history.push(token);
        }
        history
    }

    /// The rows each of `tokens` reads, [`rows_per_token`](Self::rows_per_token) per token in head
    /// order, continuing from `history` and advancing it. Splitting a sequence over several calls
    /// yields the same rows as one call.
    pub fn rows(&self, history: &mut NgramHistory, tokens: &[u32]) -> Vec<u64> {
        let mut rows = Vec::with_capacity(tokens.len() * self.rows_per_token());
        for &token in tokens {
            let mut mixed = i64::from(token).wrapping_mul(self.multipliers[0]);
            let mut ended = false;
            for (order, (&previous, &multiplier)) in
                history.0.iter().zip(&self.multipliers[1..]).enumerate()
            {
                // Nothing at or before the latest end of text is part of this context.
                ended |= previous == self.end_of_text;
                let previous = if ended { self.end_of_text } else { previous };
                mixed ^= i64::from(previous).wrapping_mul(multiplier);
                let first = order * self.heads_per_ngram;
                for head in first..first + self.heads_per_ngram {
                    let row = mixed.rem_euclid(self.head_sizes[head]) + self.head_offsets[head];
                    rows.push(row as u64);
                }
            }
            history.push(token);
        }
        rows
    }
}

impl NgramHistory {
    fn push(&mut self, token: u32) {
        self.0.rotate_right(1);
        self.0[0] = token;
    }
}

/// One odd multiplier per n-gram position, small enough that no token id overflows its product.
fn multipliers(config: &NgramConfig, table: u64) -> Vec<i64> {
    const SEED_STEP: u64 = 10_007;
    let half_bound = (i64::MAX as u64 / config.vocab_size / 2).max(1);
    let seed = config.seed.wrapping_add(SEED_STEP.wrapping_mul(table));
    (1..=config.ngram_size as u64)
        .map(|position| {
            let mixed = splitmix64(seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(position)));
            (2 * (mixed % half_bound) + 1) as i64
        })
        .collect()
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn primes_from(start: u64) -> impl Iterator<Item = i64> {
    (start..).filter(|&n| is_prime(n)).map(|n| n as i64)
}

fn is_prime(n: u64) -> bool {
    n >= 2
        && (2..)
            .take_while(|divisor| divisor * divisor <= n)
            .all(|divisor| !n.is_multiple_of(divisor))
}
