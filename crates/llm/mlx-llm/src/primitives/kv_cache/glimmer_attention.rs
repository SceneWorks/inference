//! Global Glimmer INT4 attention. One kernel reads the packed K/V of a decode step's rows in place, and
//! another those of a piece of a prompt. A padded batch and the CPU visit each packed key tile in absolute
//! order and merge its unnormalized probabilities into FP32 row sums.
use super::{ContiguousKvCache, GlimmerPackedKv, PackedAttentionMask};
use crate::error::{Error, Result};
use core_llm::glimmer::{int4::KV_TILE, HEAD_DIM, KV_HEADS, NUM_HEADS};
use mlx_layers::exec_policy::Unfinished;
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
        let in_place = reads_in_place(by_row, queries, additive.is_some());
        #[cfg(test)]
        IN_PLACE.with_borrow_mut(|seen| seen.push(in_place));
        // A piece of a prompt is cut by position, so every prefill of it has the same rows.
        let piece = crate::models::llama::PrefillPiece::active() && !by_row && additive.is_none();
        use mlx_layers::attention::{AttentionOp, AttnMask};
        if piece && batch == 1 && AttentionOp::has_prompt_kernel(q, AttnMask::Causal) {
            let check = || crate::decode::cancel::check_prefill().map_err(Into::into);
            let stored = [&rows.codes, &rows.metadata];
            Ok(AttentionOp::attend_prompt_q4(q, stored, scale, check)?)
        } else if in_place && mlx_layers::glimmer_attention::available() {
            rows.attend_in_place(q, start, scale, q.dtype())
        } else if by_row {
            rows.attend_by_row(q, start, scale, q.dtype())
        } else {
            rows.attend(q, start, additive, scale, q.dtype())
        }
        .map(Some)
    }
}

/// Whether the rows of this pass take the kernel that reads packed K/V in place: a block or a group, and
/// the one row of an ordinary step, whose attention must have the same bits. A piece of a prompt takes the
/// prompt kernel before this is asked, and a padded batch has a mask.
fn reads_in_place(by_row: bool, queries: i32, masked: bool) -> bool {
    by_row || (queries == 1 && !masked)
}

#[cfg(test)]
thread_local! {
    /// The [`reads_in_place`] of each global attention on this thread.
    static IN_PLACE: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn take_in_place() -> Vec<bool> {
    IN_PLACE.take()
}

/// The key tiles whose arrays may be alive at a time: at most eight, and at most the bytes that every
/// price of a packed global attention holds for them.
const TILES: usize = 8;
pub(crate) const TILE_BYTES: usize = 48 << 20;

/// The key tiles that may be unfinished while the next one is built, for `queries` queries of each of
/// `batch` sequences.
fn tiles_ahead(batch: usize, queries: usize) -> usize {
    // Two FP32 planes of scores, since most operations write into their operand, then K and V: packed,
    // in BF16 and in FP32.
    let planes = 2 * queries * NUM_HEADS * 4;
    let keys = KV_HEADS * HEAD_DIM * 2 * 7;
    let fit = TILE_BYTES / (batch * KV_TILE * (planes + keys)).max(1);
    fit.min(TILES).saturating_sub(1)
}

fn unfinished(q: &Array, queries: usize) -> Unfinished {
    let most = tiles_ahead(q.shape()[0] as usize, queries);
    Unfinished::new(mlx_layers::glimmer_int4::tiles_ahead(most))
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

/// The rows of each launch of [`GlimmerPackedKv::attend_in_place`] over `cached` keys and `queries` rows,
/// and how many of them may be unfinished: their sums stay inside [`TILE_BYTES`].
fn launches(cached: usize, queries: usize) -> (Vec<std::ops::Range<i32>>, usize) {
    use mlx_layers::glimmer_attention::{launch_rows, step_launches, ROW_BYTES};
    // The rows of a block, all of whose sums fit. Their launches have the sizes of those over BF16 K/V.
    if queries * ROW_BYTES <= TILE_BYTES {
        let parts = step_launches(cached + queries, queries);
        let most = parts.len();
        return (parts, most);
    }
    let rows = launch_rows(cached + queries, TILE_BYTES / ROW_BYTES);
    let parts = (0..queries)
        .step_by(rows)
        .map(|a| a as i32..queries.min(a + rows) as i32)
        .collect();
    (parts, TILE_BYTES / (rows * ROW_BYTES))
}

impl GlimmerPackedKv {
    /// Each row over the keys of its ordinary one-row step, in the kernel that reads them in place.
    fn attend_in_place(&self, q: &Array, offset: i32, scale: f32, dtype: Dtype) -> Result<Array> {
        let launches = launches(offset as usize, q.shape()[2] as usize);
        self.attend_parts(q, offset, scale, dtype, launches)
    }

    /// [`Self::attend_in_place`] in the given launches, at most `most` of them unfinished. If the keys do not
    /// allow one launch for all rows, each is submitted before the next check, with at most one unfinished.
    fn attend_parts(
        &self,
        q: &Array,
        offset: i32,
        scale: f32,
        dtype: Dtype,
        (parts, most): (Vec<std::ops::Range<i32>>, usize),
    ) -> Result<Array> {
        let (batch, n) = (q.shape()[0], q.shape()[2] as usize);
        let long = mlx_layers::glimmer_attention::launch_rows(offset as usize + n, n) < n;
        let mut unfinished = Unfinished::new(1);
        let mut sequences = Vec::new();
        let mut waiting = 0;
        for i in 0..batch {
            let mut rows = Vec::new();
            for part in &parts {
                crate::decode::cancel::check_prefill()?;
                if waiting == most {
                    mlx_layers::exec_policy::materialize_all(rows.iter().chain(&sequences))?;
                    waiting = 0;
                }
                let tokens = ..offset + part.end;
                let out = mlx_layers::glimmer_attention::attention(
                    &q.try_index((i..i + 1, .., part.clone(), ..))?,
                    &self.codes.try_index((i..i + 1, .., tokens, ..))?,
                    &self.metadata.try_index((i..i + 1, .., tokens, ..))?,
                    scale,
                    dtype,
                )?;
                if long {
                    unfinished.submit([&out], &out)?;
                }
                rows.push(out);
                waiting += 1;
            }
            sequences.push(concatenate_axis(&rows, 2)?);
        }
        Ok(concatenate_axis(&sequences, 0)?)
    }

    /// Every query sees the keys up to its own position, over the key tiles
    /// and in the products of its ordinary one-row step. The rows share the
    /// decoding of a tile that they all see whole.
    fn attend_by_row(&self, q: &Array, offset: i32, scale: f32, dtype: Dtype) -> Result<Array> {
        let (n, tile) = (q.shape()[2], KV_TILE as i32);
        let scale = Array::from_f32(scale);
        let queries = (0..n)
            .map(|row| fold(q, row..row + 1))
            .collect::<Result<Vec<_>>>()?;
        let mut sums = (0..n).map(|_| Sums::new()).collect::<Vec<_>>();
        let mut unfinished = unfinished(q, n as usize);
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
            let marker = sums[n as usize - 1].mass.clone();
            unfinished.submit(sums[from as usize..].iter().flat_map(Sums::arrays), &marker)?;
        }
        let rows = sums
            .iter()
            .map(|s| s.finish(dtype))
            .collect::<Result<Vec<_>>>()?;
        unfinished.submit(&rows, &rows[0])?;
        Ok(concatenate_axis(&rows, 2)?)
    }

    fn attend(
        &self,
        q: &Array,
        offset: i32,
        mask: Option<&Array>,
        scale: f32,
        dtype: Dtype,
    ) -> Result<Array> {
        let n = q.shape()[2];
        let scale = Array::from_f32(scale);
        let blocked = Array::from_f32(f32::NEG_INFINITY);
        let mut output = Vec::new();
        let mut unfinished = unfinished(q, (n as usize).min(KV_TILE));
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
                unfinished.submit(sums.arrays(), &sums.mass)?;
            }
            let result = sums.finish(dtype)?;
            unfinished.submit([&result], &result)?;
            output.push(result);
        }
        Ok(concatenate_axis(&output, 2)?)
    }
}

#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod probe;

#[cfg(test)]
mod tests {
    use super::*;

    /// A row has the kernel of its ordinary step in every shape that decoding gives it.
    #[test]
    fn decode_rows_read_packed_keys_in_place_and_prompts_do_not() {
        for (by_row, queries, masked, expected) in [
            (false, 1, false, true),
            (true, 1, false, true),
            (true, 13, false, true),
            (false, 2, false, false),
            (false, 512, false, false),
            (false, 1, true, false),
        ] {
            let what = format!("{by_row} {queries} {masked}");
            assert_eq!(reads_in_place(by_row, queries, masked), expected, "{what}");
        }
    }

    /// The launches cover the rows in order. What waits holds no more than the priced bytes.
    #[test]
    fn in_place_launches_fit_the_price_of_the_key_tiles() {
        use mlx_layers::glimmer_attention::ROW_BYTES;
        for (cached, queries, count) in [
            (0, 1, 1),
            (17_161, 13, 3),
            (17_161, 40, 2),
            ((1 << 20) - 13, 13, 4),
        ] {
            let (parts, most) = launches(cached, queries);
            assert_eq!(parts.len(), count, "{cached} {queries}");
            assert!(parts.iter().cloned().flatten().eq(0..queries as i32));
            // The first launches are the largest.
            assert!(parts.windows(2).all(|p| p[0].len() >= p[1].len()));
            let held: usize = parts.iter().take(most).map(|p| p.len()).sum();
            assert!(most >= 1 && held * ROW_BYTES <= TILE_BYTES);
        }
    }

    /// One step's tiles are small, a prompt's are not, and neither passes the priced bytes.
    #[test]
    fn unfinished_key_tiles_fit_their_price() {
        for (batch, queries, ahead) in [
            (1, 1, 7),
            (1, 13, 7),
            (1, 128, 4),
            (1, KV_TILE, 1),
            (4, 1, 7),
            (4, KV_TILE, 0),
        ] {
            assert_eq!(tiles_ahead(batch, queries), ahead, "{batch} {queries}");
        }
        // The CPU unpacks with MLX's operations and waits for every tile.
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            assert_eq!(mlx_layers::glimmer_int4::tiles_ahead(7), 0);
        });
    }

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
