//! What Qwen4 (`qwen4_moe`) adds to the hybrid decoder: several residual streams mixed around each
//! block, an index that picks the earlier tokens attention reads, and a hashed n-gram lookup.
//!
//! Everything follows `modeling_qwen4_moe.py` in Transformers, including which steps it computes in
//! fp32 while the weights are bf16.
use std::ops::Range;

use core_llm::qwen4::{
    NgramHasher, NgramTable, Qwen4Moe, ResidualStreams, RowBlocks, SparseAttention,
};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::{TryIndexMutOp, TryIndexOp};
use mlx_rs::ops::{
    abs, add, argsort_axis, concatenate_axis, divide, ge, matmul, maximum, mean_axis, multiply,
    r#where, sigmoid, sign, split_sections, sqrt, sum_axis, zeros_dtype,
};
use mlx_rs::{Array, Dtype};

use super::{compute, PrecisionProfile};
use crate::error::{Error, Result};
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::gated_delta::dilated_causal_depthwise_conv;
use crate::primitives::nn::rms_norm_unscaled;
use crate::primitives::projection::Projection;
use crate::primitives::rope::apply_rope;
use crate::primitives::Weights;

/// Tokens one forward of a long prompt covers. The streams are `count` times as wide as the hidden
/// state, so a prompt runs in pieces and only its cache grows with its length.
pub(crate) const PREFILL_TOKENS: i32 = 2048;

/// Queries attended together once they select their keys: each brings its own copy of the selected
/// keys and values, 4 MB per query on `Qwen/Qwen4-35B-A3B`.
pub(crate) const SPARSE_TILE: usize = 32;
/// Queries after which those copies are computed and freed.
pub(crate) const SPARSE_EVAL_TILES: usize = 4;

/// Reads the streams into one block's input and writes the block's output back to each of them
/// (the reference's `GatedResidual`).
#[derive(Debug)]
pub(super) struct StreamMixer {
    streams: i32,
    norm: Array,
    down: Projection,
    up: Projection,
    /// How strongly each stream takes the block's output. Absent from the mixer after the last
    /// layer, which only reads.
    inject: Option<Projection>,
}

impl StreamMixer {
    pub(super) fn load(
        w: &Weights,
        prefix: &str,
        streams: ResidualStreams,
        writes: bool,
        precision: PrecisionProfile,
    ) -> Result<Self> {
        Ok(Self {
            streams: streams.count as i32,
            norm: norm_weight(w, &format!("{prefix}.hc_norm"), precision)?,
            down: dense(w, &format!("{prefix}.input_mix_weight_down"))?,
            up: dense(w, &format!("{prefix}.input_mix_weight_up"))?,
            inject: writes
                .then(|| dense(w, &format!("{prefix}.block_inject_weight")))
                .transpose()?,
        })
    }

    pub(super) fn push_arrays(&self, out: &mut Vec<Array>) {
        out.push(self.norm.clone());
        for projection in [&self.down, &self.up].into_iter().chain(&self.inject) {
            projection.push_arrays(out);
        }
    }

    /// The block input `[B, S, hidden]`, and the normalized streams the write-back reads.
    pub(super) fn read(&self, x: &Array, eps: f32) -> Result<(Array, Array)> {
        let dtype = x.dtype();
        let count = Array::from_f32(self.streams as f32).as_dtype(dtype)?;
        let normed = stream_norm(x, &self.norm, self.streams, eps)?;
        let flat = normed.reshape(x.shape())?;
        let weights = divide(&self.down.forward(&flat)?, &count)?;
        let weights = PrecisionProfile::SenseNovaFrozenHf.silu(&weights)?;
        let weights = sigmoid(&self.up.forward(&weights)?)?.reshape(normed.shape())?;
        let mixed = multiply(&weights, &normed)?.as_dtype(Dtype::Float32)?;
        Ok((mean_axis(&mixed, -2, false)?.as_dtype(dtype)?, flat))
    }

    /// `x` with the block's output added to each stream.
    pub(super) fn write(&self, x: &Array, normed: &Array, output: &Array) -> Result<Array> {
        let inject = self
            .inject
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen4: the final stream mixer writes nothing".into()))?;
        let dtype = x.dtype();
        let count = Array::from_f32(self.streams as f32).as_dtype(dtype)?;
        let two = Array::from_f32(2.0).as_dtype(dtype)?;
        let weights = multiply(&two, &sigmoid(&divide(&inject.forward(normed)?, &count)?)?)?;
        let update = multiply(&output.expand_dims(-2)?, &weights.expand_dims(-1)?)?;
        Ok(add(x, &update.reshape(x.shape())?)?)
    }
}

/// RMS-normalize each stream of `x` `[B, S, streams * hidden]` on its own, in fp32. Returns
/// `[B, S, streams, hidden]`.
fn stream_norm(x: &Array, weight: &Array, streams: i32, eps: f32) -> Result<Array> {
    let sh = x.shape();
    let hidden = sh[2] / streams;
    let per_stream = x
        .reshape(&[sh[0], sh[1], streams, hidden])?
        .as_dtype(Dtype::Float32)?;
    let normed = rms_norm_unscaled(&per_stream, eps)?;
    Ok(multiply(&normed, &weight.reshape(&[streams, hidden])?)?.as_dtype(x.dtype())?)
}

fn norm_weight(w: &Weights, stem: &str, precision: PrecisionProfile) -> Result<Array> {
    let weight = w.require(&format!("{stem}.weight"))?;
    precision.norm_weight(weight.as_dtype(compute())?, false)
}

/// The small matrices Qwen4 adds stay dense in every tier.
fn dense(w: &Weights, stem: &str) -> Result<Projection> {
    Projection::load(
        w.require(&format!("{stem}.weight"))?.as_dtype(compute())?,
        None,
    )
}

/// The token lookup of one layer: rows of a table far larger than memory, chosen by hashing the
/// token with the ones before it, then gated by the streams and convolved over earlier tokens (the
/// reference's `PLELayer`).
#[derive(Debug)]
pub(super) struct Lookup {
    layer: usize,
    hasher: NgramHasher,
    table: NgramTable,
    embed_dim: i32,
    streams: i32,
    key: Projection,
    value: Projection,
    key_norm: Array,
    query_norm: Array,
    conv_norm: Array,
    /// `[streams * hidden, kernel]`
    conv: Array,
    dilation: i32,
}

impl Lookup {
    fn load(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen4Moe,
        index: usize,
        table_format: Option<RowBlocks>,
        precision: PrecisionProfile,
    ) -> Result<Self> {
        let layer = cfg.ngram.layers[index];
        let root = format!("{prefix}.layers.{layer}.ple");
        let dir = w.lookup_dir().ok_or_else(|| {
            Error::Config("qwen4: the lookup table is read from the snapshot directory, which these weights did not come from".into())
        })?;
        let core = |e: core_llm::Error| Error::Config(e.to_string());
        let conv = w
            .require(&format!("{root}.conv1d.weight"))?
            .as_dtype(compute())?;
        let width = conv.shape()[0];
        Ok(Self {
            layer,
            hasher: NgramHasher::new(cfg, index),
            table: NgramTable::open(dir, cfg, index)
                .map_err(core)?
                .rounded_to(table_format),
            embed_dim: cfg.ngram.embed_dim as i32,
            streams: cfg.residual_streams.count as i32,
            key: dense(w, &format!("{root}.key_proj"))?,
            value: dense(w, &format!("{root}.value_proj"))?,
            key_norm: norm_weight(w, &format!("{root}.norm_key"), precision)?,
            query_norm: norm_weight(w, &format!("{root}.norm_query"), precision)?,
            conv_norm: norm_weight(w, &format!("{root}.norm_conv"), precision)?,
            conv: conv.reshape(&[width, cfg.ngram.conv_kernel as i32])?,
            dilation: cfg.ngram.ngram_size as i32,
        })
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        self.key.push_arrays(out);
        self.value.push_arrays(out);
        out.extend([
            self.key_norm.clone(),
            self.query_norm.clone(),
            self.conv_norm.clone(),
            self.conv.clone(),
        ]);
    }

    /// Earlier tokens the convolution reads.
    fn history(&self) -> i32 {
        (self.conv.shape()[1] - 1) * self.dilation
    }

    /// The rows `tokens[range]` reads, `[1, S, embed_dim]`. Only those rows leave the disk.
    fn rows(&self, tokens: &[u32], range: Range<usize>) -> Result<Array> {
        let mut history = self.hasher.history_after(&tokens[..range.start]);
        let len = range.len() as i32;
        let rows = self.hasher.rows(&mut history, &tokens[range]);
        let values = self
            .table
            .read(&rows)
            .map_err(|e| Error::Msg(e.to_string()))?;
        Ok(Array::from_slice(&values, &[1, len, self.embed_dim]).as_dtype(compute())?)
    }

    fn forward(&self, x: &Array, rows: &Array, past: &mut Rows, eps: f32) -> Result<Array> {
        let sh = x.shape();
        let (s, hidden) = (sh[1], sh[2] / self.streams);
        let dtype = x.dtype();
        let per_stream = [sh[0], s, self.streams, hidden];
        let scalar = |value: f32| Array::from_f32(value).as_dtype(dtype);

        let key = stream_norm(&self.key.forward(rows)?, &self.key_norm, self.streams, eps)?;
        let query = stream_norm(x, &self.query_norm, self.streams, eps)?;
        let dot = sum_axis(&multiply(&key, &query)?.as_dtype(Dtype::Float32)?, -1, true)?
            .as_dtype(dtype)?;
        let gate = divide(&dot, &scalar((hidden as f32).sqrt())?)?;
        let gate = multiply(
            &sqrt(&maximum(&abs(&gate)?, &scalar(1e-6)?)?)?,
            &sign(&gate)?,
        )?;
        let value = self.value.forward(rows)?.expand_dims(-2)?;
        let gated = multiply(&sigmoid(&gate)?, &value)?
            .reshape(&per_stream)?
            .reshape(sh)?;

        // The convolution reads `history` earlier rows, zeros before the first token.
        let normed = stream_norm(&gated, &self.conv_norm, self.streams, eps)?.reshape(sh)?;
        let (history, start) = (self.history(), past.end());
        past.push(&normed)?;
        let window = past.slice((start - history).max(0)..start + s)?;
        let missing = history - start;
        let window = if missing > 0 {
            let zeros = zeros_dtype(&[sh[0], missing, sh[2]], dtype)?;
            concatenate_axis(&[&zeros, &window], 1)?
        } else {
            window
        };
        past.keep_from((start + s - history).max(0))?;
        Ok(add(
            &gated,
            &dilated_causal_depthwise_conv(&window, &self.conv, self.dilation)?,
        )?)
    }
}

/// The parts of a Qwen4 decoder outside its layers.
#[derive(Debug)]
pub(super) struct Streams {
    count: i32,
    lookups: Vec<Lookup>,
}

impl Streams {
    /// `table_format` is the format of the tier a load quantizes to, whose table rows it then reads.
    pub(super) fn load(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen4Moe,
        table_format: Option<RowBlocks>,
        precision: PrecisionProfile,
    ) -> Result<Self> {
        Ok(Self {
            count: cfg.residual_streams.count as i32,
            lookups: (0..cfg.ngram.layers.len())
                .map(|index| Lookup::load(w, prefix, cfg, index, table_format, precision))
                .collect::<Result<_>>()?,
        })
    }

    pub(super) fn push_arrays(&self, out: &mut Vec<Array>) {
        for lookup in &self.lookups {
            lookup.push_arrays(out);
        }
    }

    pub(super) fn new_state(&self) -> StreamState {
        StreamState {
            tokens: Vec::new(),
            lookups: self
                .lookups
                .iter()
                .map(|lookup| LookupState {
                    history: lookup.history(),
                    rows: Rows::default(),
                })
                .collect(),
        }
    }

    /// What layer `layer` reads: `x`, copied to every stream before the first layer and with the
    /// lookup added before the layers that have one.
    pub(super) fn enter_layer(
        &self,
        layer: usize,
        x: &Array,
        state: &mut StreamState,
        eps: f32,
    ) -> Result<Array> {
        let mut x = if layer == 0 {
            let copies = vec![x; self.count as usize];
            concatenate_axis(&copies, -1)?
        } else {
            x.clone()
        };
        for (lookup, past) in self.lookups.iter().zip(&mut state.lookups) {
            if lookup.layer == layer {
                let start = past.rows.end() as usize;
                let end = start + x.shape()[1] as usize;
                if x.shape()[0] != 1 || state.tokens.len() < end {
                    return Err(Error::Msg(format!(
                        "qwen4: the lookup of layer {layer} needs the token ids of one sequence up \
                         to position {end}, and has {}",
                        state.tokens.len()
                    )));
                }
                let rows = lookup.rows(&state.tokens, start..end)?;
                x = add(&x, &lookup.forward(&x, &rows, &mut past.rows, eps)?)?;
            }
        }
        Ok(x)
    }
}

/// What a Qwen4 cache holds besides the hybrid layers' own state.
#[derive(Clone, Debug)]
pub(super) struct StreamState {
    /// Every token of the sequence, image and video positions as their placeholder tokens. The
    /// hash of the next token reads the last few.
    tokens: Vec<u32>,
    lookups: Vec<LookupState>,
}

#[derive(Clone, Debug)]
struct LookupState {
    history: i32,
    /// The convolution's inputs for the tokens it still reads.
    rows: Rows,
}

impl StreamState {
    /// Record the tokens the next forwards run, `offset` positions into the sequence.
    pub(super) fn push_tokens(&mut self, offset: i32, tokens: &[i32]) -> Result<()> {
        if self.tokens.len() != offset as usize {
            return Err(Error::Msg(format!(
                "qwen4: {} token ids are recorded for a cache at position {offset}",
                self.tokens.len()
            )));
        }
        self.tokens.extend(tokens.iter().map(|&id| id as u32));
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.tokens.clear();
        for lookup in &mut self.lookups {
            lookup.rows = Rows::default();
        }
    }

    /// Keep what returning to the current position needs, until [`release`](Self::release).
    pub(super) fn hold(&mut self) {
        for lookup in &mut self.lookups {
            let from = (lookup.rows.end() - lookup.history).max(0);
            lookup.rows.hold = Some(from);
        }
    }

    pub(super) fn release(&mut self) {
        for lookup in &mut self.lookups {
            lookup.rows.hold = None;
        }
    }

    pub(super) fn can_truncate(&self, len: i32) -> bool {
        self.lookups
            .iter()
            .all(|lookup| lookup.rows.holds((len - lookup.history).max(0)))
    }

    pub(super) fn truncate(&mut self, len: i32) -> Result<()> {
        self.tokens.truncate(len as usize);
        for lookup in &mut self.lookups {
            lookup.rows.truncate(len)?;
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        let rows: usize = self.lookups.iter().map(|l| l.rows.bytes()).sum();
        rows + std::mem::size_of_val(self.tokens.as_slice())
    }

    pub(super) fn push_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend(self.lookups.iter().filter_map(|l| l.rows.rows.as_ref()));
    }
}

/// The last rows of a per-token sequence, `[1, n, width]`, addressed by absolute position.
#[derive(Clone, Debug, Default)]
struct Rows {
    start: i32,
    rows: Option<Array>,
    /// A position [`keep_from`](Self::keep_from) does not drop rows past.
    hold: Option<i32>,
}

impl Rows {
    fn end(&self) -> i32 {
        self.start + self.rows.as_ref().map_or(0, |rows| rows.shape()[1])
    }

    fn push(&mut self, rows: &Array) -> Result<()> {
        self.rows = Some(match self.rows.take() {
            Some(held) if held.shape()[1] > 0 => concatenate_axis(&[&held, rows], 1)?,
            _ => rows.clone(),
        });
        Ok(())
    }

    /// The rows at `range`, in a buffer of their own: a view would keep the forward's whole input
    /// alive.
    fn slice(&self, range: Range<i32>) -> Result<Array> {
        let rows = self
            .rows
            .as_ref()
            .filter(|_| range.start >= self.start && range.end <= self.end())
            .ok_or_else(|| {
                Error::Msg(format!(
                    "qwen4: rows {range:?} asked of {}..{}",
                    self.start,
                    self.end()
                ))
            })?;
        let index =
            Array::arange::<_, i32>(range.start - self.start, range.end - self.start, None)?;
        Ok(rows.take_axis(&index, 1)?)
    }

    fn bytes(&self) -> usize {
        self.rows.as_ref().map_or(0, Array::nbytes)
    }

    fn holds(&self, position: i32) -> bool {
        position >= self.start
    }

    /// Drop the rows before `position`, or before the held position when that is earlier.
    fn keep_from(&mut self, position: i32) -> Result<()> {
        let from = self.hold.map_or(position, |hold| hold.min(position));
        if from > self.start {
            let end = self.end();
            self.rows = if from < end {
                Some(self.slice(from..end)?)
            } else {
                None
            };
            self.start = from;
        }
        Ok(())
    }

    /// Drop the rows from `position` on.
    fn truncate(&mut self, position: i32) -> Result<()> {
        if position < self.end() {
            self.rows = if position > self.start {
                Some(self.slice(self.start..position)?)
            } else {
                None
            };
        }
        Ok(())
    }
}

/// Picks the earlier tokens each query attends to (the reference's `QSAIndexer`).
///
/// Every `group` consecutive tokens share one index key. A query scores the groups that are complete
/// when it arrives, its own token included, and attends to the best `budget` of them plus the tokens
/// of the unfinished group.
#[derive(Debug)]
pub(super) struct SparseIndex {
    projection: Projection,
    query_norm: Array,
    key_norm: Array,
    heads: i32,
    head_dim: i32,
    group: i32,
    budget: i32,
    eps: f32,
    precision: PrecisionProfile,
}

impl SparseIndex {
    pub(super) fn load(
        w: &Weights,
        prefix: &str,
        cfg: SparseAttention,
        eps: f32,
        precision: PrecisionProfile,
    ) -> Result<Self> {
        Ok(Self {
            projection: dense(w, &format!("{prefix}.index_qk_proj"))?,
            query_norm: norm_weight(w, &format!("{prefix}.q_layernorm"), precision)?,
            key_norm: norm_weight(w, &format!("{prefix}.k_layernorm"), precision)?,
            heads: cfg.heads as i32,
            head_dim: cfg.head_dim as i32,
            group: cfg.group_size as i32,
            budget: cfg.budget_groups() as i32,
            eps,
            precision,
        })
    }

    pub(super) fn push_arrays(&self, out: &mut Vec<Array>) {
        self.projection.push_arrays(out);
        out.extend([self.query_norm.clone(), self.key_norm.clone()]);
    }

    /// Attention of `queries` `[1, H, S, hd]` over the cached `keys` and `values`
    /// `[1, kv, offset + S, hd]`, each query over the tokens it selects. `x` is the attention
    /// layer's input and (`cos`, `sin`) its rotary tables.
    ///
    /// While the complete groups fit the budget this is ordinary causal attention and runs as such.
    /// Past that, each query gathers its own `budget * group + tail` keys, which needs no mask and
    /// costs the same at any context length. Only the scores grow with it: four bytes per index
    /// head and group, so 13 MB for a tile of 32 queries at 100,000 tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self,
        x: &Array,
        queries: &Array,
        keys: &Array,
        values: &Array,
        (cos, sin): (&Array, &Array),
        scale: f32,
        state: &mut IndexState,
    ) -> Result<Array> {
        let s = queries.shape()[2];
        if queries.shape()[0] != 1 {
            return Err(Error::Unsupported(
                "qwen4 sparse attention runs one sequence at a time".into(),
            ));
        }
        let offset = keys.shape()[2] - s;
        let projected = self.projection.forward(x)?;
        let parts = split_sections(&projected, &[self.heads * self.head_dim], 2)?;
        self.extend(&parts[1], cos, sin, state)?;

        // The query at position `t` has seen `t + 1` tokens. Up to `dense` of them, every complete
        // group is selected.
        let dense = ((self.budget + 1) * self.group - 1 - offset).clamp(0, s);
        let attend_dense = |rows: i32| -> Result<Array> {
            let end = offset + rows;
            let (q, k, v) = if rows == s {
                (queries.clone(), keys.clone(), values.clone())
            } else {
                (
                    queries.try_index((.., .., ..rows, ..))?,
                    keys.try_index((.., .., ..end, ..))?,
                    values.try_index((.., .., ..end, ..))?,
                )
            };
            sdpa(&q, &k, &v, scale, AttnMask::Causal)
        };
        if dense == s {
            return attend_dense(s);
        }

        let index_queries = self.precision.norm(
            &parts[0].reshape(&[1, s, self.heads, self.head_dim])?,
            &self.query_norm,
            self.eps,
        )?;
        let index_queries = apply_rope(&index_queries, cos, sin, false)?;
        let groups = state
            .groups
            .keys
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen4: the index holds no group".into()))?
            .try_index((.., ..state.groups.len, ..))?
            .as_dtype(Dtype::Float32)?;

        let mut outputs = Vec::new();
        let mut order = Vec::with_capacity((s - dense) as usize);
        if dense > 0 {
            outputs.push(attend_dense(dense)?);
        }
        // Queries with equally many tokens in their unfinished group select equally many keys.
        let mut unevaluated = 0;
        for tail in 0..self.group {
            let rows: Vec<i32> = (dense..s)
                .filter(|row| (offset + row + 1) % self.group == tail)
                .collect();
            for rows in rows.chunks(SPARSE_TILE) {
                let selected = self.select(&index_queries, &groups, rows, offset, tail)?;
                outputs.push(attend_selected(
                    queries, keys, values, &selected, rows, scale,
                )?);
                order.extend_from_slice(rows);
                unevaluated += 1;
                if unevaluated == SPARSE_EVAL_TILES {
                    MlxExecPolicy::new().materialize_all(outputs.iter())?;
                    unevaluated = 0;
                }
            }
        }
        let refs: Vec<&Array> = outputs.iter().collect();
        let joined = concatenate_axis(&refs, 2)?;
        if order.is_sorted() {
            return Ok(joined);
        }
        let mut positions: Vec<i32> = (0..s).collect();
        for (at, row) in order.iter().enumerate() {
            positions[*row as usize] = dense + at as i32;
        }
        Ok(joined.take_axis(Array::from_slice(&positions, &[s]), 2)?)
    }

    /// The cached positions each of the queries `rows` attends to, `[rows, budget * group + tail]`,
    /// `tail` being the tokens each has in its unfinished group.
    fn select(
        &self,
        queries: &Array,
        groups: &Array,
        rows: &[i32],
        offset: i32,
        tail: i32,
    ) -> Result<Array> {
        let n = rows.len() as i32;
        let complete: Vec<i32> = rows
            .iter()
            .map(|row| (offset + row + 1) / self.group)
            .collect();
        let most = *complete.last().expect("a tile has at least one query");
        let queries = queries
            .take_axis(Array::from_slice(rows, &[n]), 1)?
            .reshape(&[n, self.heads, self.head_dim])?
            .as_dtype(Dtype::Float32)?;
        let groups = groups.try_index((0, ..most, ..))?;
        let scores = sum_axis(
            &maximum(&matmul(&queries, groups.t())?, Array::from_f32(0.0))?,
            1,
            false,
        )?;
        let complete = Array::from_slice(&complete, &[n, 1]);
        let scores = if n == 1 {
            scores
        } else {
            let group = Array::arange::<_, i32>(0, most, None)?.reshape(&[1, most])?;
            r#where(
                &ge(&group, &complete)?,
                Array::from_f32(f32::NEG_INFINITY),
                &scores,
            )?
        };
        // Scores are sums of rectified products, so many are exactly zero. A full sort decides
        // between them the same way however the prompt was split.
        let best = argsort_axis(&scores.negative()?, -1)?
            .as_dtype(Dtype::Int32)?
            .try_index((.., ..self.budget))?;
        let tokens = |first: &Array, count: i32| -> Result<Array> {
            let steps = Array::arange::<_, i32>(0, count, None)?.reshape(&[1, 1, count])?;
            let first = multiply(first, Array::from_int(self.group))?.expand_dims(-1)?;
            Ok(add(&first, &steps)?.reshape(&[n, -1])?)
        };
        let selected = tokens(&best, self.group)?;
        if tail == 0 {
            return Ok(selected);
        }
        Ok(concatenate_axis(
            &[&selected, &tokens(&complete, tail)?],
            1,
        )?)
    }

    /// Add the index keys of the tokens just forwarded: the ones completing a group become that
    /// group's key, the rest wait.
    fn extend(&self, keys: &Array, cos: &Array, sin: &Array, state: &mut IndexState) -> Result<()> {
        // A group's key is rotated by its first token's tables, which may be many forwards old.
        let rows = concatenate_axis(
            &[
                keys,
                &cos.as_dtype(keys.dtype())?,
                &sin.as_dtype(keys.dtype())?,
            ],
            2,
        )?;
        state.tail.push(&rows)?;
        let done = state.groups.len;
        let complete = state.tail.end() / self.group;
        if complete > done {
            let n = complete - done;
            let rows = state
                .tail
                .slice(done * self.group..complete * self.group)?
                .reshape(&[1, n, self.group, -1])?;
            let rotary = cos.shape()[2];
            let parts = split_sections(&rows, &[self.head_dim, self.head_dim + rotary], 3)?;
            let mean = mean_axis(&parts[0].as_dtype(Dtype::Float32)?, 2, true)?;
            let key =
                self.precision
                    .norm(&mean.as_dtype(keys.dtype())?, &self.key_norm, self.eps)?;
            let first = |table: &Array| table.try_index((.., .., 0, ..));
            let key = apply_rope(&key, &first(&parts[1])?, &first(&parts[2])?, false)?;
            state.groups.push(&key.reshape(&[1, n, self.head_dim])?)?;
        }
        state.tail.keep_from(complete * self.group)
    }
}

/// Each of the queries `rows` over its own selected keys, `[1, H, rows, hd]`.
///
/// The selection differs per query but not per head, so the queries sharing a key head are the
/// sequence of one attention call and the rows its heads: no mask, no repeated keys, and at most
/// `H / kv` queries per call, which MLX serves with its single-token kernel.
fn attend_selected(
    queries: &Array,
    keys: &Array,
    values: &Array,
    selected: &Array,
    rows: &[i32],
    scale: f32,
) -> Result<Array> {
    let n = rows.len() as i32;
    let (heads, head_dim) = (queries.shape()[1], queries.shape()[3]);
    let kv_heads = keys.shape()[1];
    let count = selected.shape()[1];
    let flat = selected.reshape(&[-1])?;
    let gather = |cached: &Array| -> Result<Array> {
        Ok(cached
            .take_axis(&flat, 2)?
            .reshape(&[kv_heads, n, count, -1])?)
    };
    let q = queries
        .take_axis(Array::from_slice(rows, &[n]), 2)?
        .reshape(&[kv_heads, heads / kv_heads, n, head_dim])?
        .transpose_axes(&[0, 2, 1, 3])?;
    let out = sdpa(&q, &gather(keys)?, &gather(values)?, scale, AttnMask::None)?;
    Ok(out
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[1, heads, n, -1])?)
}

/// The index state of one attention layer.
#[derive(Clone, Debug)]
pub(super) struct IndexState {
    group: i32,
    groups: GroupKeys,
    /// Index key and rotary tables of the tokens no complete group covers yet.
    tail: Rows,
}

impl IndexState {
    pub(super) fn new(cfg: SparseAttention) -> Self {
        Self {
            group: cfg.group_size as i32,
            groups: GroupKeys::default(),
            tail: Rows::default(),
        }
    }

    pub(super) fn reset(&mut self) {
        self.groups = GroupKeys::default();
        self.tail = Rows::default();
    }

    /// Keep what returning to the current position needs, until [`release`](Self::release).
    pub(super) fn hold(&mut self) {
        self.tail.hold = Some(self.groups.len * self.group);
    }

    pub(super) fn release(&mut self) {
        self.tail.hold = None;
    }

    pub(super) fn can_truncate(&self, len: i32) -> bool {
        self.tail.holds(len / self.group * self.group)
    }

    pub(super) fn truncate(&mut self, len: i32) -> Result<()> {
        // A complete group's key depends on its own tokens only, so the earlier ones stay valid.
        self.groups.len = self.groups.len.min(len / self.group);
        self.tail.truncate(len)
    }

    pub(super) fn bytes(&self) -> usize {
        self.groups.keys.as_ref().map_or(0, Array::nbytes) + self.tail.bytes()
    }

    pub(super) fn push_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend(self.groups.keys.as_ref());
        out.extend(self.tail.rows.as_ref());
    }
}

/// Keys the buffer of [`GroupKeys`] grows by.
const GROUP_BLOCK: i32 = 256;

/// The keys of the complete groups, `[1, capacity, head_dim]` with the first `len` live. Written in
/// place between growths, as [`ContiguousKvCache`](crate::primitives::kv_cache::ContiguousKvCache)
/// does and for its reason.
#[derive(Clone, Debug, Default)]
struct GroupKeys {
    keys: Option<Array>,
    len: i32,
}

impl GroupKeys {
    fn push(&mut self, new: &Array) -> Result<()> {
        let end = self.len + new.shape()[1];
        let capacity = self.keys.as_ref().map_or(0, |keys| keys.shape()[1]);
        if end > capacity {
            let extra = (end - capacity + GROUP_BLOCK - 1) / GROUP_BLOCK * GROUP_BLOCK;
            let zeros = zeros_dtype(&[1, extra, new.shape()[2]], new.dtype())?;
            self.keys = Some(match self.keys.take() {
                Some(keys) => concatenate_axis(&[&keys, &zeros], 1)?,
                None => zeros,
            });
        }
        let keys = self.keys.as_mut().expect("the buffer was just grown");
        keys.try_index_mut((.., self.len..end, ..), new)?;
        self.len = end;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
