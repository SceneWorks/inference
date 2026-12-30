//! Tekken v15 ordinary BPE. The renderer alone inserts control tokens.
//! The pinned vocabulary contains byte fragments, including invalid UTF-8.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use crate::{sha256_bytes_hex, Error, Result};
use fancy_regex::Regex;
use serde::Deserialize;

pub const SPECIAL_COUNT: u32 = 1000;
pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const TOOL_CALLS: u32 = 9;
pub const ARGS: u32 = 32;
pub const THINK: u32 = 34;
pub const END_THINK: u32 = 35;

/// Immutable and shareable across requests. Ordinary IDs are ranks plus 1,000.
pub struct Tekken {
    pattern: Regex,
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
}

#[derive(Deserialize)]
struct Asset<'a> {
    config: Config,
    #[serde(borrow)]
    vocab: Vec<Entry<'a>>,
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
}

#[derive(Deserialize)]
struct Entry<'a> {
    rank: u32,
    token_bytes: &'a str,
}

impl Tekken {
    /// Open the snapshot's tekken.json, verifying the exact file before parsing it.
    pub fn from_file(path: &Path) -> Result<Self> {
        use std::io::Read;
        let asset = super::snapshot::manifest()
            .sidecars
            .iter()
            .find(|item| item.name == "tekken.json")
            .ok_or_else(|| Error::Load("missing Tekken pin".into()))?;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take(asset.size + 1)
            .read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if sha256_bytes_hex(bytes) != super::config::TEKKEN_SHA256 {
            return Err(Error::Load("NemoChonk tekken.json SHA-256 mismatch".into()));
        }
        // The digest also covers all special IDs, image settings and model defaults.
        let asset: Asset<'_> = serde_json::from_slice(bytes)
            .map_err(|e| Error::Load(format!("Tekken vocabulary: {e}")))?;
        let mut decoder = Vec::with_capacity(asset.vocab.len());
        for entry in asset.vocab {
            if entry.rank as usize != decoder.len() {
                return Err(Error::Load("non-contiguous Tekken ranks".into()));
            }
            decoder.push(
                base64::decode(entry.token_bytes)
                    .map_err(|e| Error::Load(format!("Tekken token bytes: {e}")))?,
            );
        }
        Self::new(&asset.config.pattern, decoder)
    }

    fn new(pattern: &str, decoder: Vec<Vec<u8>>) -> Result<Self> {
        let encoder: HashMap<_, _> = decoder
            .iter()
            .enumerate()
            .map(|(rank, bytes)| (bytes.clone(), SPECIAL_COUNT + rank as u32))
            .collect();
        if encoder.len() != decoder.len()
            || !(0..=255u8).all(|b| encoder.contains_key([b].as_slice()))
        {
            return Err(Error::Load(
                "duplicate rank bytes or incomplete byte fallback".into(),
            ));
        }
        Ok(Self {
            pattern: Regex::new(pattern)
                .map_err(|e| Error::Load(format!("Tekken pattern: {e}")))?,
            encoder,
            decoder,
        })
    }

    /// Encode ordinary text verbatim. Literal special-token spellings stay ordinary.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.append(text, &mut ids)?;
        Ok(ids)
    }

    pub(super) fn append(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        let mut offset = 0;
        for piece in self.pattern.find_iter(text) {
            let piece = piece.map_err(|e| Error::InvalidRequest(format!("Tekken split: {e}")))?;
            if piece.start() != offset || piece.as_str().is_empty() {
                return Err(Error::InvalidRequest("Tekken skipped input bytes".into()));
            }
            self.encode_piece(piece.as_str().as_bytes(), ids);
            offset = piece.end();
        }
        if offset != text.len() {
            return Err(Error::InvalidRequest(
                "Tekken missed the end of the input".into(),
            ));
        }
        Ok(())
    }

    /// Merge the least-ranked adjacent pair, breaking ties to the left. Keeping a
    /// heap of candidates avoids quadratic rescans of long uninterrupted runs.
    fn encode_piece(&self, bytes: &[u8], ids: &mut Vec<u32>) {
        if let Some(&id) = self.encoder.get(bytes) {
            ids.push(id);
            return;
        }
        let n = bytes.len();
        let mut next: Vec<_> = (1..=n).collect();
        let mut previous: Vec<_> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut candidates = BinaryHeap::new();
        let enqueue = |start: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            if next[start] < n {
                let end = next[next[start]];
                if let Some(&id) = self.encoder.get(&bytes[start..end]) {
                    heap.push(Reverse((id, start, end)));
                }
            }
        };
        for start in 0..n {
            enqueue(start, &next, &mut candidates);
        }
        while let Some(Reverse((_, start, end))) = candidates.pop() {
            let middle = next[start];
            if middle >= n || next[middle] != end {
                continue; // An earlier merge invalidated this pair.
            }
            next[middle] = n;
            next[start] = end;
            if end < n {
                previous[end] = Some(start);
            }
            enqueue(start, &next, &mut candidates);
            if let Some(left) = previous[start] {
                enqueue(left, &next, &mut candidates);
            }
        }
        let mut start = 0;
        while start < n {
            ids.push(self.encoder[&bytes[start..next[start]]]);
            start = next[start];
        }
    }

    /// Bytes for a single ordinary token. A Unicode scalar may span several IDs.
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        id.checked_sub(SPECIAL_COUNT)
            .and_then(|rank| self.decoder.get(rank as usize))
            .map(Vec::as_slice)
            .ok_or_else(|| Error::InvalidRequest(format!("not an ordinary Tekken token: {id}")))
    }

    /// Construct the shared JSON mask table once at model load. An ordinary
    /// byte fragment uses the same replacement policy as the shared HF path.
    /// Structural IDs are never legal pieces of an answer's JSON document.
    pub fn constraint_decode_table(&self) -> crate::ConstraintDecodeTable {
        let mut pieces = vec![String::new(); SPECIAL_COUNT as usize];
        pieces.extend(
            self.decoder
                .iter()
                .map(|b| String::from_utf8_lossy(b).into_owned()),
        );
        crate::ConstraintDecodeTable::new(pieces, (0..SPECIAL_COUNT).collect())
    }

    /// Match Tekken's default ignore-special policy. Output structure is decoded
    /// separately by the reply parser, which checks each structural ID.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut text = String::new();
        let mut bytes = Vec::new();
        for &id in ids {
            if id < SPECIAL_COUNT {
                text.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
            } else {
                bytes.extend_from_slice(self.token_bytes(id)?);
            }
        }
        text.push_str(&String::from_utf8_lossy(&bytes));
        Ok(text)
    }
}

#[cfg(test)]
pub(super) fn byte_tokenizer() -> Tekken {
    Tekken::new(r"(?s).+", (0..=255).map(|b| vec![b]).collect()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_prioritizes_rank_then_leftmost_and_skips_stale_merges() {
        let mut bytes = byte_tokenizer().decoder;
        bytes.extend([b"aa".to_vec(), b"ab".to_vec(), b"aab".to_vec()]);
        let tok = Tekken::new(r"(?s).+", bytes).unwrap();
        assert_eq!(tok.encode("aaaaab").unwrap(), [1256, 1256, 1257]);
        assert_eq!(tok.encode("aaab").unwrap(), [1256, 1257]);
        assert_eq!(tok.encode("aaaba").unwrap(), [1256, 1257, 1097]);
        assert_eq!(tok.encode("aaa").unwrap(), [1256, 1097]);
        let text = "🚀 [THINK] </s> [INST] \u{0}";
        let ids = tok.encode(text).unwrap();
        assert!(ids.iter().all(|&id| id >= SPECIAL_COUNT));
        assert_eq!(tok.decode(&ids).unwrap(), text);
        assert!(tok.token_bytes(EOS).is_err());
        assert!(tok.decode(&[262144]).is_err());
        assert!(Tekken::from_bytes(b"{}").is_err());
    }
}
