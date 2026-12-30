//! Shared, unrotated keys and values. The indexer is causal in absolute
//! cache positions. Only shortlisted K/V rows are expanded across queries.

use super::super::weights::e4m3;
use super::{join, native, Block, Cache, Recorder};
use crate::primitives::{kv_cache::KvCache, nn::layer_norm_fp32};
use crate::Result;
use core_llm::{
    nemochonk::{HEAD_DIM, INDEX_HEADS, INDEX_HEAD_DIM, INDEX_TOP_K, NUM_HEADS},
    CancelFlag,
};
use mlx_rs::ops::{
    argsort_axis, concatenate_axis, ge, indexing::TryIndexOp, matmul, maximum, multiply, r#where,
    softmax_axis, sum_axis,
};
use mlx_rs::{Array, Dtype};

const D: i32 = HEAD_DIM as i32;
const H: i32 = NUM_HEADS as i32;
const P: i32 = INDEX_HEAD_DIM as i32;
const R: i32 = INDEX_HEADS as i32;
const LIMIT: i32 = INDEX_TOP_K as i32;

/// Keep at most 4M index-head scores or 16 rows of gathered KV in flight.
fn tile_size(context: i32) -> i32 {
    ((1 << 20) / context).clamp(1, 16)
}

fn positions(stop: i32) -> Result<Array> {
    Ok(Array::arange::<_, i32>(None, stop, None)?)
}

fn mask(input: &Array, invalid: &Array) -> Result<Array> {
    Ok(r#where(invalid, Array::from_f32(f32::NEG_INFINITY), input)?)
}

impl Block<'_> {
    fn index_norm(&self, x: &Array, stem: &str) -> Result<Array> {
        let scale = self.get(&format!("{stem}.weight"))?;
        let bias = self.get(&format!("{stem}.bias"))?;
        layer_norm_fp32(x, scale, bias, 1e-6)
    }

    /// Compute membership and visibility for rows [offset,offset+rows). Only
    /// the proof path asks for indices when the entire prefix still fits.
    fn choose(&self, x: &Array, keys: &Array, offset: i32) -> Result<(Array, Array)> {
        let count = x.shape()[0];
        let visible = offset + count;
        let keys = keys.try_index((..visible, ..))?;
        let normalized = self.index_norm(x, "q_input_norm")?;
        let projected = self.linear("wq_b", &normalized)?.reshape(&[count, R, P])?;
        let query = native(e4m3(&projected, P))?.as_dtype(Dtype::Float32)?;
        let factors = multiply(
            self.linear("weights_proj", x)?.as_dtype(Dtype::Float32)?,
            Array::from_f32(1. / ((R * P) as f32).sqrt()),
        )?;
        let dots = matmul(&query, &keys.as_dtype(Dtype::Float32)?.t())?;
        let rectified = maximum(dots, Array::from_f32(0.))?;
        let scores = sum_axis(multiply(rectified, factors.expand_dims(-1)?)?, 1, false)?;
        let future = causal_mask(offset, count)?;
        let ranked = mask(&scores, &future)?;
        let ids = argsort_axis(ranked.negative()?, -1)?.try_index((.., ..LIMIT.min(visible)))?;
        let invalid = ge(&ids.as_dtype(Dtype::Int32)?, end_positions(offset, count)?)?;
        Ok((ids, invalid))
    }

    pub(super) fn sparse(
        &self,
        x: &Array,
        index: usize,
        cache: &mut Cache,
        cancel: &CancelFlag,
        recorder: &mut Recorder,
    ) -> Result<Array> {
        let rows = x.shape()[0];
        let offset = cache.position as i32;
        let query = self.linear("wq", x)?.reshape(&[rows, H, D])?;
        let key = native(e4m3(&self.linear("wk", x)?, P))?;
        let value = native(e4m3(&self.linear("wv", x)?, P))?;
        let indexer = self.child("indexer");
        let index_key = indexer.index_norm(&indexer.linear("wk", x)?, "k_norm")?;
        let index_key = native(e4m3(&index_key, P))?;
        let combined = concatenate_axis(&[&key, &index_key], -1)?.reshape(&[1, 1, rows, D + P])?;
        let value = value.reshape(&[1, 1, rows, D])?;
        let (history, v) = cache.sparse.update(index, &combined, &value)?;
        let total = offset + rows;
        let keys = history.reshape(&[total, D + P])?;
        let k = keys.try_index((.., ..D))?;
        let index_keys = keys.try_index((.., D..))?;
        let v = v.reshape(&[total, D])?;
        let mut outputs = Vec::new();
        let tile = tile_size(total);
        let mut start = 0;
        while start < rows {
            native(cancel.check())?;
            let end = (start + tile).min(rows);
            let n = end - start;
            let prefix = offset + end;
            let q = query
                .try_index((start..end, .., ..))?
                .as_dtype(Dtype::Float32)?;
            let sparse = prefix > LIMIT;
            let capture = recorder.wants_indices(index, start, end);
            let selection = if sparse || capture {
                let (ids, hidden) =
                    indexer.choose(&x.try_index((start..end, ..))?, &index_keys, offset + start)?;
                if capture {
                    recorder.indices(&ids, &hidden, start, end)?;
                }
                Some((ids, hidden))
            } else {
                None
            };
            let (kt, vt, invalid) = if sparse {
                let (ids, future) = selection.expect("selected a sparse prefix");
                // take_axis preserves the query dimension, so no key chosen by
                // another token can leak into this row's membership.
                (
                    k.take_axis(&ids, 0)?.swap_axes(1, 2)?,
                    v.take_axis(&ids, 0)?,
                    future,
                )
            } else {
                // All earlier positions belong. Avoid repeated copies of the
                // same prefix and still mask future rows in the chunk.
                (
                    k.try_index((..prefix, ..))?.t(),
                    v.try_index((..prefix, ..))?,
                    causal_mask(offset + start, n)?,
                )
            };
            let scores = multiply(
                matmul(q, kt.as_dtype(Dtype::Float32)?)?,
                Array::from_f32(1. / (D as f32).sqrt()),
            )?;
            let masked = mask(&scores, &invalid.expand_dims(1)?)?;
            let probs = softmax_axis(&masked, -1, true)?.as_dtype(Dtype::Bfloat16)?;
            let mixed = matmul(&probs, &vt)?.reshape(&[n, H * D])?;
            // Release scores, gathered rows and sort workspace before the next tile.
            mixed.eval()?;
            outputs.push(mixed);
            start = end;
        }
        self.linear("wo", &join(outputs)?)
    }
}

fn end_positions(offset: i32, rows: i32) -> Result<Array> {
    Ok(Array::arange::<_, i32>(offset + 1, offset + rows + 1, None)?.reshape(&[rows, 1])?)
}

fn causal_mask(offset: i32, rows: i32) -> Result<Array> {
    Ok(ge(
        positions(offset + rows)?.expand_dims(0)?,
        end_positions(offset, rows)?,
    )?)
}

#[test]
fn score_tiles_bound_full_context_workspace() {
    for size in [1, LIMIT - 1, LIMIT, LIMIT + 1, 16384, 1 << 20] {
        let rows = tile_size(size);
        assert!((1..=16).contains(&rows));
        assert!(size * rows <= 1 << 20);
    }
}
