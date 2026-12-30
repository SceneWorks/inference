//! Content-indexed causal MQA. Only the unrotated block-rounded rows persist.
//! Rank in bounded tiles and gather each retained row once per query (not head).
use candle_core::{DType, Result, Tensor, D};
use candle_nn::ops::softmax_last_dim;
use core_llm::nemochonk::{HEAD_DIM, INDEX_HEADS, INDEX_HEAD_DIM, INDEX_TOP_K, NUM_HEADS};

use super::{bf16, check_cancel, fp32, weights::e4m3, Weights};

#[derive(Clone)]
pub(super) struct Cache {
    index: Tensor,
    keys: Tensor,
    values: Tensor,
}

impl Cache {
    pub(super) fn resident_bytes(&self) -> u64 {
        [&self.index, &self.keys, &self.values]
            .into_iter()
            .map(super::tensor_bytes)
            .sum()
    }
}

fn append(previous: Option<&Tensor>, rows: Tensor) -> Result<Tensor> {
    match previous {
        Some(previous) => Tensor::cat(&[previous, &rows], 0),
        None => Ok(rows),
    }
}

fn layer_norm(w: &Weights, x: &Tensor, name: &str) -> Result<Tensor> {
    let y = fp32(x)?;
    let centered = y.broadcast_sub(&y.mean_keepdim(D::Minus1)?)?;
    let std = centered
        .sqr()?
        .mean_keepdim(D::Minus1)?
        .affine(1., 1e-6)?
        .sqrt()?;
    let weight = fp32(&w.get(&format!("{name}.weight"))?)?;
    let bias = fp32(&w.get(&format!("{name}.bias"))?)?;
    bf16(
        &centered
            .broadcast_div(&std)?
            .broadcast_mul(&weight)?
            .broadcast_add(&bias)?,
    )
}

fn positions(w: &Weights, x: &Tensor, path: &str) -> Result<(Tensor, Tensor, Tensor)> {
    let query_in = layer_norm(w, x, &format!("{path}.q_input_norm"))?;
    let q = w.linear(&query_in, &format!("{path}.wq_b"))?;
    let k = w.linear(x, &format!("{path}.wk"))?;
    let k = layer_norm(w, &k, &format!("{path}.k_norm"))?;
    let factors = fp32(&w.linear(x, &format!("{path}.weights_proj"))?)?
        .affine(((INDEX_HEADS * INDEX_HEAD_DIM) as f64).sqrt().recip(), 0.)?;
    let q = e4m3(&q, INDEX_HEAD_DIM)?.reshape(((), INDEX_HEAD_DIM))?;
    Ok((fp32(&q)?, e4m3(&k, INDEX_HEAD_DIM)?, factors))
}

fn mask_future(values: &Tensor, future: &Tensor) -> Result<Tensor> {
    let blocked = Tensor::full(f32::NEG_INFINITY, values.shape(), values.device())?;
    future.where_cond(&blocked, values)
}

/// The global top k must lie in the union of the top k of the prefix
/// and the new tile. The widest device sort therefore has only 2k entries.
fn select(
    q: &Tensor,
    keys: &Tensor,
    factors: &Tensor,
    cancel: &dyn Fn() -> bool,
) -> Result<(Tensor, Tensor)> {
    let n = factors.dim(0)?;
    let length = keys.dim(0)?;
    let endpoints = Tensor::arange((length - n) as u32, length as u32, q.device())?.unsqueeze(1)?;
    let mut best: Option<(Tensor, Tensor)> = None;
    for start in (0..length).step_by(INDEX_TOP_K) {
        check_cancel(cancel)?;
        let count = INDEX_TOP_K.min(length - start);
        let keys = fp32(&keys.narrow(0, start, count)?)?;
        let scores = q.matmul(&keys.t()?)?.reshape((n, INDEX_HEADS, count))?;
        let ranked = scores
            .relu()?
            .broadcast_mul(&factors.unsqueeze(2)?)?
            .sum(1)?;
        let ids = Tensor::arange(start as u32, (start + count) as u32, q.device())?
            .broadcast_as((n, count))?
            .contiguous()?;
        let ranked = mask_future(&ranked, &ids.broadcast_gt(&endpoints)?)?;
        let (ranked, ids) = match best {
            None => (ranked, ids),
            Some((prior_scores, prior_ids)) => (
                Tensor::cat(&[prior_scores, ranked], 1)?,
                Tensor::cat(&[prior_ids, ids], 1)?,
            ),
        };
        if ranked.dim(1)? > INDEX_TOP_K {
            let order = ranked
                .arg_sort_last_dim(false)?
                .narrow(1, 0, INDEX_TOP_K)?
                .contiguous()?;
            best = Some((ranked.gather(&order, 1)?, ids.gather(&order, 1)?));
        } else {
            best = Some((ranked, ids));
        }
    }
    let (_, ids) = best.ok_or_else(|| candle_core::Error::Msg("empty sparse context".into()))?;
    // Put the survivors back in chronological order before the probability
    // reduction. Future slots are invalid even if top-k retained them.
    let ids = if length > INDEX_TOP_K {
        ids.sort_last_dim(true)?.0
    } else {
        ids
    };
    let future = ids.broadcast_gt(&endpoints)?;
    Ok((ids, future))
}

fn trace_indices(ids: &Tensor, future: &Tensor) -> Result<Tensor> {
    let limit = ids.dim(1)?;
    let ids = ids.to_dtype(DType::I64)?;
    let missing = Tensor::full(-1i64, (ids.dim(0)?, INDEX_TOP_K), ids.device())?;
    let valid = future.where_cond(&missing.narrow(1, 0, limit)?.contiguous()?, &ids)?;
    if limit == INDEX_TOP_K {
        Ok(valid)
    } else {
        Tensor::cat(&[valid, missing.narrow(1, limit, INDEX_TOP_K - limit)?], 1)
    }
}

fn attend(
    query: &Tensor,
    cache: &Cache,
    ids: &Tensor,
    future: &Tensor,
    cancel: &dyn Fn() -> bool,
) -> Result<Tensor> {
    // Eight queries bound a gathered KV tile to 16 MiB in BF16, even at full
    // context. The multi-query reduction keeps a single KV row across heads.
    const TILE: usize = 8;
    let (n, count) = ids.dims2()?;
    let mut output = Vec::with_capacity(n.div_ceil(TILE));
    for start in (0..n).step_by(TILE) {
        check_cancel(cancel)?;
        let rows = TILE.min(n - start);
        let positions = ids.narrow(0, start, rows)?.flatten_all()?;
        let take = |table: &Tensor| {
            table
                .index_select(&positions, 0)?
                .reshape((rows, count, HEAD_DIM))
        };
        let q = fp32(&query.narrow(0, start, rows)?)?;
        let keys = fp32(&take(&cache.keys)?)?.transpose(1, 2)?.contiguous()?;
        let scores = q
            .matmul(&keys)?
            .affine((HEAD_DIM as f64).sqrt().recip(), 0.)?;
        let mask = future
            .narrow(0, start, rows)?
            .unsqueeze(1)?
            .broadcast_as(scores.shape())?;
        let probabilities = bf16(&softmax_last_dim(&mask_future(&scores, &mask)?)?)?;
        output.push(probabilities.matmul(&take(&cache.values)?)?);
    }
    Tensor::cat(&output, 0)?.flatten_from(1)
}

pub(super) fn forward(
    w: &Weights,
    x: &Tensor,
    path: &str,
    prior: Option<&Cache>,
    cancel: &dyn Fn() -> bool,
) -> Result<(Tensor, Tensor, Cache)> {
    let (query, index, factors) = positions(w, x, &format!("{path}.indexer"))?;
    let projected = |name: &str| w.linear(x, &format!("{path}.w{name}"));
    let cache = Cache {
        index: append(prior.map(|s| &s.index), index)?,
        keys: append(
            prior.map(|s| &s.keys),
            e4m3(&projected("k")?, INDEX_HEAD_DIM)?,
        )?,
        values: append(
            prior.map(|s| &s.values),
            e4m3(&projected("v")?, INDEX_HEAD_DIM)?,
        )?,
    };
    let (ids, future) = select(&query, &cache.index, &factors, cancel)?;
    let q = projected("q")?.reshape((x.dim(0)?, NUM_HEADS, HEAD_DIM))?;
    let attended = attend(&q, &cache, &ids, &future, cancel)?;
    let projected = w.linear(&attended, &format!("{path}.wo"))?;
    Ok((projected, trace_indices(&ids, &future)?, cache))
}
