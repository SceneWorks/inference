//! Pinned Glimmer QAT global KV. Store K then V per [batch, head,
//! token], in a U8 code buffer and a FP16 (scale, offset) buffer.
//! Both share one existing LayerSlot, including block growth and COW.
use super::{ContiguousKvCache, KV_BLOCK_TOKENS};
use crate::error::{Error, Result};
use core_llm::glimmer::{
    int4::{KV_BYTES, KV_GROUP, KV_METADATA, KV_TILE, MIN_SCALE},
    Attention, Config, Tier, HEAD_DIM, KV_HEADS, MAX_POSITION_EMBEDDINGS, NUM_LAYERS,
    SLIDING_WINDOW,
};
use mlx_layers::glimmer_int4::{decode_fractional, round_ties_even};
use mlx_rs::{
    ops::{concatenate_axis, indexing::TryIndexOp, maximum, minimum, r#where},
    Array, Dtype,
};
use std::ops::Range;

impl ContiguousKvCache {
    /// Explicit opt-in. The ordinary Glimmer cache still stores BF16 everywhere.
    pub fn glimmer_int4(config: Config) -> Result<Self> {
        if config.tier() != Tier::Int4 {
            return Err(Error::Config(
                "Glimmer Q4 KV requires the INT4 checkpoint".into(),
            ));
        }
        let windows = (0..NUM_LAYERS)
            .map(|layer| {
                config
                    .attention(layer)
                    .map(|kind| (kind == Attention::Local).then_some(SLIDING_WINDOW as i32))
                    .map_err(|e| Error::Config(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut cache = Self::with_windows(windows);
        cache.glimmer_int4 = true;
        Ok(cache)
    }

    /// Packed global layers at chosen places, for tests of a few layers.
    #[cfg(test)]
    pub(crate) fn glimmer_int4_windows(windows: Vec<Option<i32>>) -> Self {
        let mut cache = Self::with_windows(windows);
        cache.glimmer_int4 = true;
        cache
    }

    /// The key tiles decoded on this thread since the last call.
    #[cfg(test)]
    pub(crate) fn take_decoded_tiles() -> Vec<Range<usize>> {
        DECODED.take()
    }

    pub fn is_glimmer_int4(&self) -> bool {
        self.glimmer_int4
    }

    pub(super) fn glimmer_global(&self, layer: usize) -> bool {
        self.glimmer_int4 && matches!(self.windows.as_ref().and_then(|w| w.get(layer)), Some(None))
    }

    /// Resident block budget at the maximum projected position. Include
    /// provisional reaches in `positions` since rollback keeps global
    /// padding. Price provisional local rows, growth/COW and scratch separately.
    pub fn glimmer_int4_bytes(config: Config, batch: usize, positions: usize) -> Result<usize> {
        if batch == 0 || positions > MAX_POSITION_EMBEDDINGS {
            return Err(Error::Msg("invalid Glimmer KV geometry".into()));
        }
        let cache = Self::glimmer_int4(config)?;
        let block = KV_BLOCK_TOKENS as usize;
        let globals = (0..NUM_LAYERS).filter(|&i| cache.glimmer_global(i)).count();
        let positions = positions.div_ceil(block) * block;
        let local =
            (NUM_LAYERS - globals) * positions.min(SLIDING_WINDOW) * KV_HEADS * HEAD_DIM * 4;
        let global = (globals * positions).saturating_mul(KV_BYTES);
        Ok(batch.saturating_mul(local.saturating_add(global)))
    }

    pub(super) fn check_glimmer_pair(&self, layer: usize, k: &Array, v: &Array) -> Result<()> {
        let Some(slot) = self.layers.get(layer) else {
            return Err(Error::Msg("invalid Glimmer KV layer".into()));
        };
        let [batch, heads, tokens, dim] = k.shape() else {
            return Err(Error::Msg("expected rank-4 Glimmer KV".into()));
        };
        let end = slot.as_ref().map_or(0, |s| s.start + s.offset);
        if *batch <= 0
            || *tokens <= 0
            || *heads != KV_HEADS as i32
            || *dim != HEAD_DIM as i32
            || k.shape() != v.shape()
            || k.dtype() != Dtype::Bfloat16
            || v.dtype() != Dtype::Bfloat16
            || slot.as_ref().is_some_and(|s| s.keys.shape()[0] != *batch)
            || *tokens > MAX_POSITION_EMBEDDINGS as i32 - end
        {
            return Err(Error::Msg("invalid Glimmer KV operands".into()));
        }
        Ok(())
    }

    /// Append post-QK-normalization K and post-projection V. The first
    /// query already sees quantized values, even on a one-token append.
    pub fn append_glimmer_global(
        &mut self,
        layer: usize,
        normalized_k: &Array,
        projected_v: &Array,
    ) -> Result<GlimmerPackedKv> {
        if !self.glimmer_global(layer) {
            return Err(Error::Msg(format!(
                "no Glimmer INT4 global KV slot at layer {layer}"
            )));
        }
        self.check_glimmer_pair(layer, normalized_k, projected_v)?;
        let (codes, metadata) = pack(normalized_k, projected_v)?;
        let (codes, metadata) = self.append_storage(layer, &codes, &metadata)?;
        Ok(GlimmerPackedKv { codes, metadata })
    }
}

fn pack(k: &Array, v: &Array) -> Result<(Array, Array)> {
    let (batch, heads, tokens) = (k.shape()[0], k.shape()[1], k.shape()[2]);
    let x = concatenate_axis(&[k, v], 3)?
        .reshape(&[-1, KV_GROUP as i32])?
        .as_dtype(Dtype::Float32)?;
    let low = x.min_axis(1, true)?;
    let high = x.max_axis(1, true)?;
    let delta = high.subtract(&low)?;
    let zero = Array::from_f32(0.);
    let levels = Array::from_f32(15.);
    let span = r#where(&delta.gt(&zero)?, &delta, &high.abs()?)?;
    // Both FP16 round trips are part of the code selection rule.
    let scale =
        maximum(span.divide(&levels)?, Array::from_f32(MIN_SCALE))?.as_dtype(Dtype::Float16)?;
    let s = scale.as_dtype(Dtype::Float32)?;
    let offset = low.divide(&s)?.as_dtype(Dtype::Float16)?;
    let ratios = x.divide(&s)?.subtract(offset.as_dtype(Dtype::Float32)?)?;
    let q = minimum(maximum(round_ties_even(&ratios)?, zero)?, levels)?.reshape(&[-1, 2])?;
    let codes = q
        .try_index((.., 0))?
        .add(q.try_index((.., 1))?.multiply(Array::from_f32(16.))?)?
        .as_dtype(Dtype::Uint8)?;
    Ok((
        codes.reshape(&[batch, heads, tokens, HEAD_DIM as i32])?,
        concatenate_axis(&[scale, offset], 1)?.reshape(&[
            batch,
            heads,
            tokens,
            KV_METADATA as i32,
        ])?,
    ))
}

/// Live packed global rows. Drop after the step so the next append can
/// donate the block buffers. A surviving view keeps copy-on-write semantics.
pub struct GlimmerPackedKv {
    pub(super) codes: Array,
    pub(super) metadata: Array,
}

impl GlimmerPackedKv {
    pub fn positions(&self) -> usize {
        self.codes.shape()[2] as usize
    }

    /// Absolute token range. Slice before reshaping the strided view to
    /// avoid copying or dequantizing the entire history on each decode.
    pub fn decode_tile(&self, rows: Range<usize>) -> Result<(Array, Array)> {
        if rows.is_empty() || rows.end > self.positions() || rows.len() > KV_TILE {
            return Err(Error::Msg("invalid Glimmer global KV tile".into()));
        }
        #[cfg(test)]
        DECODED.with_borrow_mut(|d| d.push(rows.clone()));
        let range = rows.start as i32..rows.end as i32;
        let codes = self
            .codes
            .try_index((.., .., range.clone(), ..))?
            .reshape(&[-1, (KV_GROUP / 2) as i32])?;
        let meta = self
            .metadata
            .try_index((.., .., range, ..))?
            .reshape(&[-1, 2])?;
        let dim = HEAD_DIM as i32;
        let kv = decode_fractional(
            &codes,
            &meta.try_index((.., 0..1))?,
            &meta.try_index((.., 1..2))?,
        )?
        .reshape(&[
            self.codes.shape()[0],
            KV_HEADS as i32,
            rows.len() as i32,
            dim * 2,
        ])?;
        Ok((
            kv.try_index((.., .., .., ..dim))?,
            kv.try_index((.., .., .., dim..))?,
        ))
    }
}

#[cfg(test)]
thread_local! {
    /// The key tiles decoded on this thread.
    static DECODED: std::cell::RefCell<Vec<Range<usize>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
mod tests {
    use super::super::{
        testing::{host, on_cpu},
        KvCache, PackedAttentionMask,
    };
    use super::*;

    fn fixture() -> Config {
        let mut json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        assert!(ContiguousKvCache::glimmer_int4(Config::parse(&json).unwrap()).is_err());
        json["quantization_config"] = serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/int4_quant.json"
        ))
        .unwrap();
        Config::parse(&json).unwrap()
    }

    fn tile(n: i32, value: f32) -> Array {
        Array::from_slice(&vec![value; n as usize * 256], &[1, 2, n, 128])
            .as_dtype(Dtype::Bfloat16)
            .unwrap()
    }

    #[test]
    fn packed_rows_match_fractional_offsets_nibble_order_and_rtne() -> Result<()> {
        on_cpu(|| {
            let cfg = fixture();
            let mut cache = ContiguousKvCache::glimmer_int4(cfg)?;
            let mut k = vec![0f32; 256];
            k[..8].copy_from_slice(&[0.5, 1.5, 2.5, 3.5, 14.5, 0., 15., 0.]);
            k[32..36].copy_from_slice(&[0., 5., -1., 0.]);
            k[64..96].fill(-15.);
            k[128..].fill(30.);
            let k = Array::from_slice(&k, &[1, 2, 1, 128]).as_dtype(Dtype::Bfloat16)?;
            let v = tile(1, -45.);
            assert!(cache.update(3, &k, &v).is_err());
            assert!(cache.append_glimmer_global(2, &k, &v).is_err());
            assert!(cache
                .append_glimmer_global(3, &k, &v.as_dtype(Dtype::Float32)?)
                .is_err());
            let packed = cache.append_glimmer_global(3, &k, &v)?;
            assert_eq!(packed.positions(), 1);
            let codes = host(&packed.codes);
            assert_eq!(&codes[..4], &[32., 66., 14., 15.]);
            assert_eq!(&codes[16..18], &[242., 32.]);
            let metadata = host(&packed.metadata);
            assert_eq!(
                &metadata[..8],
                &[
                    1.,
                    0.,
                    half::f16::from_f32(0.4).to_f32(),
                    -2.5,
                    1.,
                    -15.,
                    MIN_SCALE,
                    0.
                ]
            );
            let (keys, values) = packed.decode_tile(0..1)?;
            assert_eq!(keys.dtype(), Dtype::Bfloat16);
            let keys = host(&keys);
            assert_eq!(&keys[..8], &[0., 2., 2., 4., 14., 0., 15., 0.]);
            assert_eq!(keys[32], half::bf16::from_f32(-0.2).to_f32());
            assert_eq!(&keys[64..96], &[-15.; 32]);
            assert_eq!(&keys[128..], &[30.; 128]);
            assert_eq!(host(&values), vec![-45.; 256]);
            Ok(())
        })
    }

    #[test]
    fn committed_bytes_and_global_selection_match_all_52_layers() -> Result<()> {
        on_cpu(|| {
            let cfg = fixture();
            let mut cache = ContiguousKvCache::glimmer_int4(cfg)?;
            let t = tile(1, 15.);
            for layer in 0..52 {
                if layer % 4 == 3 {
                    cache.append_glimmer_global(layer, &t, &t)?;
                } else {
                    cache.update(layer, &t, &t)?;
                }
            }
            let bytes = 39 * 256 * 1024 + 13 * 256 * 320;
            assert_eq!(cache.bytes(), bytes);
            assert!(cache.export()?.is_none());
            assert!(cache.share_live()?.is_none());
            assert_eq!(cache.retained_snapshot()?, Some((bytes, 1, 256, 2)));
            assert_eq!(
                ContiguousKvCache::glimmer_int4_bytes(cfg, 1, 1)?,
                bytes as usize
            );
            assert_eq!(
                ContiguousKvCache::glimmer_int4_bytes(cfg, 2, 2049)?,
                2 * (39 * 2048 * 1024 + 13 * 2304 * 320)
            );
            Ok(())
        })
    }

    /// Each row of a block decodes the keys of its own step. Only tiles that
    /// several rows see whole are shared.
    #[test]
    fn packed_attention_gives_each_row_of_a_block_the_keys_of_its_step() -> Result<()> {
        on_cpu(|| {
            let zeros = |heads: i32, n: i32| {
                Array::zeros::<half::bf16>(&[1, heads, n, HEAD_DIM as i32]).unwrap()
            };
            for (by_row, tiles) in [
                (true, vec![0..255, 0..256, 256..257]),
                (false, vec![0..256, 256..257]),
            ] {
                let mut cache = ContiguousKvCache::glimmer_int4(fixture())?;
                cache.append_glimmer_global(3, &zeros(2, 254), &zeros(2, 254))?;
                ContiguousKvCache::take_decoded_tiles();
                let (q, kv) = (zeros(core_llm::glimmer::NUM_HEADS as i32, 3), zeros(2, 3));
                let causal = PackedAttentionMask::Causal;
                let out = cache
                    .glimmer_attention(3, &q, &kv, &kv, causal, None, by_row, 1., false)?
                    .expect("a global layer");
                assert_eq!(out.shape(), q.shape());
                assert_eq!(
                    ContiguousKvCache::take_decoded_tiles(),
                    tiles,
                    "by_row {by_row}"
                );
            }
            Ok(())
        })
    }

    /// The largest verified block, at every count of accepted drafts, on both
    /// sides of a key tile, of a storage block and of a full local window.
    #[test]
    fn packed_tiles_roll_back_the_largest_verified_block() -> Result<()> {
        on_cpu(|| {
            // Every value is a multiple of 15 that BF16 and the codes hold exactly.
            let value = |i: i32| (15 * (i % 17 + 1)) as f32;
            let rows = |a: i32, b: i32| {
                let k = (0..2)
                    .flat_map(|_| (a..b).flat_map(|i| [value(i); HEAD_DIM]))
                    .collect::<Vec<_>>();
                Array::from_slice(&k, &[1, 2, b - a, HEAD_DIM as i32])
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap()
            };
            let most = core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH as i32 + 1;
            for cached in [9, 250, 256, 2040] {
                for committed in 1..=most {
                    let mut cache = ContiguousKvCache::glimmer_int4(fixture())?;
                    let append = |cache: &mut ContiguousKvCache, a: i32, b: i32| {
                        let (k, v) = (rows(a, b), rows(a, b).negative()?);
                        cache.update(0, &k, &v)?;
                        cache.append_glimmer_global(3, &k, &v)
                    };
                    append(&mut cache, 0, cached)?;
                    cache.begin_speculation()?;
                    append(&mut cache, cached, cached + most)?;
                    let end = cached + committed;
                    cache.truncate(end)?;
                    assert_eq!(cache.offset(), end);
                    // The next step stores another value where a rejected draft was.
                    let view = {
                        let k = tile(1, 270.);
                        let v = tile(1, -270.);
                        cache.update(0, &k, &v)?;
                        cache.append_glimmer_global(3, &k, &v)?
                    };
                    assert_eq!(view.positions() as i32, end + 1);
                    let first = (end + 1 - KV_TILE as i32).max(0);
                    let (k, v) = view.decode_tile(first as usize..end as usize + 1)?;
                    for (decoded, sign) in [(k, 1.), (v, -1.)] {
                        let decoded = host(&decoded);
                        for head in decoded.chunks_exact(decoded.len() / 2) {
                            for (row, i) in head.chunks_exact(HEAD_DIM).zip(first..) {
                                let x = if i == end { 270. } else { value(i) };
                                assert!(
                                    row.iter().all(|y| *y == sign * x),
                                    "position {i} after {committed} of {most} at {cached}"
                                );
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }

    #[test]
    fn exact_prefix_cow_rejection_and_retry_cross_block_and_window() -> Result<()> {
        on_cpu(|| {
            let mut cache = ContiguousKvCache::glimmer_int4(fixture())?;
            let write = |cache: &mut ContiguousKvCache, rows, value| -> Result<GlimmerPackedKv> {
                let k = tile(rows, value);
                let v = tile(rows, -value);
                cache.update(0, &k, &v)?;
                cache.append_glimmer_global(3, &k, &v)
            };
            let initial = write(&mut cache, 2049, 15.)?;
            assert!(initial.decode_tile(0..257).is_err());
            assert!(initial.decode_tile(2049..2050).is_err());
            assert_eq!(cache.peek(0)?.unwrap().0.shape()[2], 2048);
            assert_eq!(cache.offset(), 2049);
            assert!(cache.prefix(2048).is_err());
            let mut snapshot = cache.prefix(2049)?;
            cache.begin_speculation()?;
            let speculative = write(&mut cache, 3, 30.)?;
            assert!(cache.prefix(2052).is_err());
            cache.truncate(2049)?;
            let retry = write(&mut cache, 1, 45.)?;
            assert_eq!(retry.positions(), 2050);
            assert_eq!(cache.offset(), 2050);
            let other = write(&mut snapshot, 1, 60.)?;
            for (view, expected) in [(speculative, 30.), (retry, 45.), (other, 60.)] {
                let (k, v) = view.decode_tile(2048..2050)?;
                for (arr, sign) in [(k, 1.), (v, -1.)] {
                    let x = host(&arr);
                    for head in x.chunks_exact(256) {
                        assert_eq!([head[0], head[128]], [sign * 15., sign * expected]);
                    }
                }
            }
            cache.reset()?;
            assert!(cache.is_glimmer_int4());
            assert_eq!(cache.bytes(), 0);
            Ok(())
        })
    }
}
