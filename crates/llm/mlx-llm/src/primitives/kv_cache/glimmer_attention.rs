//! Global Glimmer INT4 attention. Visit each packed key tile in absolute
//! order and merge its unnormalized probabilities into FP32 row sums.
use super::{ContiguousKvCache, GlimmerPackedKv, PackedAttentionMask};
use crate::error::{Error, Result};
use core_llm::glimmer::{int4::KV_TILE, HEAD_DIM, KV_HEADS, NUM_HEADS};
use mlx_layers::{exec_policy::MlxExecPolicy, gen_core::exec_policy::ExecPolicy as _};
use mlx_rs::{
    ops::{concatenate_axis, exp, indexing::TryIndexOp, matmul, maximum, r#where},
    Array, Dtype,
};

fn validate_mask(
    kind: PackedAttentionMask,
    mask: Option<&[i32]>,
    batch: i32,
    queries: i32,
    end: i32,
) -> Result<()> {
    match (kind, mask) {
        (PackedAttentionMask::Causal, None) => Ok(()),
        (PackedAttentionMask::Additive, Some([b, 1, q, k]))
            if (*b == batch || *b == 1) && (*q == queries || *q == 1) && *k == end =>
        {
            Ok(())
        }
        _ => Err(Error::Unsupported(
            "Glimmer global KV requires a causal or matching additive mask".into(),
        )),
    }
}

impl ContiguousKvCache {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glimmer_attention(
        &mut self,
        layer: usize,
        q: &Array,
        k: &Array,
        v: &Array,
        kind: PackedAttentionMask,
        additive: Option<&Array>,
        by_row: bool,
        scale: f32,
        shared: bool,
    ) -> Result<Option<Array>> {
        if !self.glimmer_global(layer) {
            return Ok(None);
        }
        self.check_glimmer_pair(layer, k, v)?;
        let (batch, queries) = (k.shape()[0], k.shape()[2]);
        if shared
            || (by_row && kind != PackedAttentionMask::Causal)
            || !scale.is_finite()
            || scale <= 0.
            || q.dtype() != Dtype::Bfloat16
            || q.shape() != [batch, NUM_HEADS as i32, queries, HEAD_DIM as i32]
            || additive.is_some_and(|m| !matches!(m.dtype(), Dtype::Bfloat16 | Dtype::Float32))
        {
            return Err(Error::Config(
                "invalid Glimmer global attention operands".into(),
            ));
        }
        let start = self.layers[layer].as_ref().map_or(0, |slot| slot.offset);
        validate_mask(
            kind,
            additive.map(|m| m.shape()),
            batch,
            queries,
            start + queries,
        )?;
        crate::decode::cancel::check_prefill()?;
        let rows = self.append_glimmer_global(layer, k, v)?;
        if by_row {
            rows.attend_by_row(q, start, scale)
        } else {
            rows.attend(q, start, additive, scale)
        }
        .map(Some)
    }
}

/// The running softmax of some queries, without its final division.
struct Sums {
    peak: Array,
    mass: Array,
    numerator: Array,
}

impl Sums {
    /// A left-padded query can encounter entire masked tiles before its
    /// first visible key. Keep its running maximum finite until then.
    fn new() -> Self {
        Self {
            peak: Array::from_f32(f32::MIN),
            mass: Array::from_f32(0.),
            numerator: Array::from_f32(0.),
        }
    }

    /// Add one decoded key tile. `query` is FP32 with the heads of a K/V
    /// group folded into its rows, `mask` edits its `[b, heads, n, keys]`
    /// scores.
    fn add(
        &mut self,
        query: &Array,
        (k, v): &(Array, Array),
        scale: &Array,
        mask: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<()> {
        let fp = Dtype::Float32;
        let (batch, groups, rows, d) = (
            query.shape()[0],
            query.shape()[1],
            query.shape()[2],
            query.shape()[3],
        );
        let (cols, heads) = (k.shape()[2], NUM_HEADS as i32);
        let count = rows * groups / heads;
        let kt = k.transpose_axes(&[0, 1, 3, 2])?.as_dtype(fp)?;
        let scores = matmul(query, &kt)?
            .multiply(scale)?
            .reshape(&[batch, heads, count, cols])?;
        let scores = mask(scores)?;
        let next = maximum(&self.peak, scores.max_axis(-1, true)?)?;
        let correction = exp(self.peak.subtract(&next)?)?;
        let weights = exp(scores.subtract(&next)?)?;
        self.mass = self
            .mass
            .multiply(&correction)?
            .add(weights.sum_axis(-1, true)?)?;
        let weighted = matmul(
            weights.reshape(&[batch, groups, rows, cols])?,
            v.as_dtype(fp)?,
        )?;
        self.numerator = self
            .numerator
            .multiply(&correction)?
            .add(weighted.reshape(&[batch, heads, count, d])?)?;
        self.peak = next;
        Ok(())
    }

    fn arrays(&self) -> [&Array; 3] {
        [&self.peak, &self.mass, &self.numerator]
    }

    fn finish(&self, dtype: Dtype) -> Result<Array> {
        Ok(self.numerator.divide(&self.mass)?.as_dtype(dtype)?)
    }
}

/// Queries `rows` in FP32, the heads of each K/V group folded into rows.
fn fold(q: &Array, rows: std::ops::Range<i32>) -> Result<Array> {
    let (batch, heads, d) = (q.shape()[0], q.shape()[1], q.shape()[3]);
    let groups = KV_HEADS as i32;
    let count = rows.end - rows.start;
    Ok(q.try_index((.., .., rows, ..))?
        .reshape(&[batch, groups, (heads / groups) * count, d])?
        .as_dtype(Dtype::Float32)?)
}

impl GlimmerPackedKv {
    /// Every query sees the keys up to its own position, over the key tiles
    /// and in the products of its ordinary one-row step. The rows share the
    /// decoding of a tile that they all see whole.
    fn attend_by_row(&self, q: &Array, offset: i32, scale: f32) -> Result<Array> {
        let (n, tile) = (q.shape()[2], KV_TILE as i32);
        let scale = Array::from_f32(scale);
        let queries = (0..n)
            .map(|row| fold(q, row..row + 1))
            .collect::<Result<Vec<_>>>()?;
        let mut sums = (0..n).map(|_| Sums::new()).collect::<Vec<_>>();
        for first in (0..offset + n).step_by(KV_TILE) {
            crate::decode::cancel::check_prefill()?;
            let mut whole = None;
            // The rows whose keys reach this tile.
            let from = (first - offset).max(0);
            for row in from..n {
                let end = (first + tile).min(offset + row + 1);
                let own;
                let kv = if end == first + tile {
                    if whole.is_none() {
                        whole = Some(self.decode_tile(first as usize..end as usize)?);
                    }
                    whole.as_ref().expect("a decoded tile")
                } else {
                    own = self.decode_tile(first as usize..end as usize)?;
                    &own
                };
                sums[row as usize].add(&queries[row as usize], kv, &scale, Ok)?;
            }
            // Break the lazy graph before visiting another decoded tile.
            MlxExecPolicy::new()
                .materialize_all(sums[from as usize..].iter().flat_map(Sums::arrays))?;
        }
        let rows = sums
            .iter()
            .map(|s| s.finish(q.dtype()))
            .collect::<Result<Vec<_>>>()?;
        MlxExecPolicy::new().materialize_all(&rows)?;
        Ok(concatenate_axis(&rows, 2)?)
    }

    fn attend(&self, q: &Array, offset: i32, mask: Option<&Array>, scale: f32) -> Result<Array> {
        let n = q.shape()[2];
        let scale = Array::from_f32(scale);
        let blocked = Array::from_f32(f32::NEG_INFINITY);
        let mut output = Vec::new();
        for left in (0..n).step_by(KV_TILE) {
            let right = (left + KV_TILE as i32).min(n);
            let query = fold(q, left..right)?;
            let positions = Array::arange::<i32, i32>(offset + left, offset + right, None)?
                .reshape(&[right - left, 1])?;
            let mut sums = Sums::new();
            for first in (0..offset + right).step_by(KV_TILE) {
                crate::decode::cancel::check_prefill()?;
                let end = (first + KV_TILE as i32).min(offset + right);
                let kv = self.decode_tile(first as usize..end as usize)?;
                sums.add(&query, &kv, &scale, |mut scores| {
                    if let Some(a) = mask {
                        let rows = if a.shape()[2] == 1 { 0..1 } else { left..right };
                        let a = a.try_index((.., .., rows, first..end))?;
                        scores = scores.add(a.as_dtype(Dtype::Float32)?)?;
                    }
                    if end > offset + left + 1 {
                        let keys = Array::arange::<i32, i32>(first, end, None)?;
                        scores = r#where(&positions.lt(&keys)?, &blocked, &scores)?;
                    }
                    Ok(scores)
                })?;
                // Break the lazy graph before visiting another decoded tile.
                MlxExecPolicy::new().materialize_all(sums.arrays())?;
            }
            let result = sums.finish(q.dtype())?;
            MlxExecPolicy::new().materialize_all([&result])?;
            output.push(result);
        }
        Ok(concatenate_axis(&output, 2)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn global_masks_require_absolute_key_extent_and_broadcastable_padding() {
        use PackedAttentionMask::*;
        for shape in [&[2, 1, 1, 257][..], &[1, 1, 4, 257]] {
            validate_mask(Additive, Some(shape), 2, 4, 257).unwrap();
        }
        for shape in [
            &[2, 1, 1, 256][..],
            &[2, 1, 3, 257],
            &[2, 2, 4, 257],
            &[3, 1, 4, 257],
        ] {
            assert!(validate_mask(Additive, Some(shape), 2, 4, 257).is_err());
        }
        assert!(validate_mask(Causal, Option::None, 1, 1, 1).is_ok());
        for m in [Additive, SlidingWindow(2048), PackedAttentionMask::None] {
            assert!(validate_mask(m, Option::None, 1, 1, 1).is_err());
        }
    }
}
