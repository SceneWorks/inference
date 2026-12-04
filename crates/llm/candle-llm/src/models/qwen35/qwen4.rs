//! What a Qwen4 (`qwen4_moe`) decoder adds to the Qwen3.5 hybrid: residual streams mixed around
//! every block ([`GatedResidual`]), an n-gram lookup added in front of one layer ([`Lookup`]), and
//! an index that picks the tokens each attention query reads ([`GroupIndex`]), with the per-request
//! state the last two keep ([`State`]).
//!
//! The streams travel between layers as one `[1, S, count · hidden]` tensor. Norms, reductions and
//! index scores run in f32 whatever the compute dtype is, as the reference's do.

use std::path::Path;

use candle_core::D;
use core_llm::qwen4::{NgramHasher, NgramTable, RowBlocks, SparseAttention};

use super::*;
use crate::primitives::attention::{EAGER_ATTN_QUERY_CHUNK_SIZE, MASK_NEG};
use crate::primitives::nn::{rms_norm_reference, silu};

/// Positions a prompt is run through the decoder in at a time. The streams are `count` times as
/// wide as the hidden state, so a long prompt run in one pass would hold them for all of it.
pub(crate) const PREFILL_CHUNK: usize = 4096;

/// Why a Qwen4 decoder declines a decode feature that cannot supply what it needs: it looks up
/// table rows by token id on the host before every forward.
pub(crate) const HOST_LOOKUP: &str = "qwen4_lookup_table_read_on_host";

/// An upper bound of the device bytes a request allocates when its prompt is `prompt` tokens and it
/// reaches `positions` positions, drafts included, `keep` of which a step may take back. `recurrent`
/// is what its linear layers hold, and `experts` the most the routed experts allocate for a forward
/// of that many rows. `None` on overflow.
///
/// A prompt is in the decoder one [`PREFILL_CHUNK`] at a time, and one tile of
/// [`EAGER_ATTN_QUERY_CHUNK_SIZE`] queries of one attention layer holds scores at a time, so no
/// term grows faster than the context.
pub(crate) fn request_bytes(
    cfg: &Qwen35Config,
    qwen4: &Qwen4Moe,
    dtype: DType,
    [prompt, positions, keep]: [usize; 3],
    recurrent: u64,
    experts: impl Fn(usize) -> u64,
) -> Option<u64> {
    let dim = |n: i32| n.max(0) as u64;
    let (element, wide) = (dtype.size_in_bytes() as u64, 4);
    let (hidden, heads) = (dim(cfg.hidden_size), dim(cfg.num_heads));
    let index = qwen4.sparse_attention;
    let attention_layers = (0..cfg.num_layers).filter(|&i| !cfg.is_linear(i)).count();
    let context = positions as u64;
    let groups = context / index.group_size as u64;

    // Kept between steps. One more layer's K and V, because a layer either copies them out of the
    // preallocated cache to multiply by them, or holds the old ones while its cache grows.
    let layer_kv = context
        .checked_mul(dim(cfg.num_kv_heads).checked_mul(dim(cfg.head_dim))?)?
        .checked_mul(2 * element)?;
    let kept = layer_kv
        .checked_mul(attention_layers as u64 + 1)?
        .checked_add(recurrent)?
        .checked_add(state_bytes(
            qwen4,
            cfg,
            dtype,
            attention_layers,
            positions,
            keep,
        ))?;

    // One tile. Per token: the scores, the masked scores and the weights of every head, the mask,
    // and the four f32 rows it is made of. Per group, in f32: the heads' products before and after
    // the ReLU and their sum, or the dozen rows of `select_groups`, which sorts whole rows of
    // `SORT_WIDTH`.
    let per_token = (3 * heads + 1) * element + 4 * wide;
    let per_group = (2 * index.heads as u64 + 1).max(12) * wide;
    let tile = context
        .checked_mul(per_token)?
        .checked_add((groups + SORT_WIDTH as u64).checked_mul(per_group)?)?
        .checked_mul(context.min(EAGER_ATTN_QUERY_CHUNK_SIZE as u64))?
        // One layer's group keys: the ones it adds to, and all of them in f32.
        .checked_add(groups.checked_mul(2 * index.head_dim as u64 * wide)?)?;

    // One piece: eight f32 rows per stream, which is how the shared estimate prices the one hidden
    // row per token of the other decoders, and the experts.
    let rows = prompt.max(keep).min(PREFILL_CHUNK);
    let piece = (rows as u64)
        .checked_mul(qwen4.residual_streams.count as u64 * 8 * hidden * wide)?
        .checked_add(experts(rows))?;

    // The whole prompt: a multimodal one's embeddings before and after the vision rows are put in,
    // and the final rows of every piece, then joined. And the logits a step returns.
    let whole = (prompt as u64)
        .checked_mul(4 * hidden * element)?
        .checked_add((keep as u64 + 1).checked_mul(2 * wide * dim(cfg.vocab_size))?)?;

    kept.checked_add(tile)?
        .checked_add(piece)?
        .checked_add(whole)
}

pub(super) fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("Qwen4: {what} is not supported"))
}

/// An RMS norm's multiplier: the checkpoint stores it less one.
fn norm_weight(w: &Weights, key: String, shape: &[usize]) -> Result<Tensor> {
    Ok(dense_weight(w, &key, DType::F32)?
        .affine(1.0, 1.0)?
        .reshape(shape)?)
}

/// `streams` with its last axis split into `[count, hidden]`.
fn split(streams: &Tensor, count: usize) -> Result<Tensor> {
    let (b, s, width) = streams.dims3()?;
    Ok(streams.reshape((b, s, count, width / count))?)
}

/// The gated mix of the residual streams into one hidden state (the reference's
/// `GatedResidual`): in front of every mixer and MLP, and once after the last layer.
pub(super) struct GatedResidual {
    norm: Tensor, // [count, hidden]
    down: Projection,
    up: Projection,
    /// How much of the block's output goes back into each stream. The final mix has none.
    inject: Option<Projection>,
    count: usize,
    eps: f64,
}

impl GatedResidual {
    pub(super) fn load(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen35Config,
        count: usize,
        dtype: DType,
        injects: bool,
    ) -> Result<Self> {
        let linear = |name: &str| w.linear(&format!("{prefix}.{name}.weight"), dtype, None);
        Ok(Self {
            norm: norm_weight(
                w,
                format!("{prefix}.hc_norm.weight"),
                &[count, cfg.hidden_size as usize],
            )?,
            down: linear("input_mix_weight_down")?,
            up: linear("input_mix_weight_up")?,
            inject: injects.then(|| linear("block_inject_weight")).transpose()?,
            count,
            eps: f64::from(cfg.rms_norm_eps),
        })
    }

    pub(super) fn record(&self, census: &mut WeightCensus) {
        census.record_tensor(&self.norm);
        for p in [&self.down, &self.up].into_iter().chain(&self.inject) {
            census.projections.record(p);
        }
    }

    /// The streams' mix `[1, S, hidden]`, and the normalized streams it was made from.
    fn mix_normed(&self, streams: &Tensor) -> Result<(Tensor, Tensor)> {
        let dtype = streams.dtype();
        let normed = rms_norm_reference(&split(streams, self.count)?, &self.norm, self.eps)?;
        let flat = normed.reshape(streams.shape())?;
        let gate = silu(&(self.down.forward(&flat)? / self.count as f64)?)?;
        let gate = sigmoid(&self.up.forward(&gate)?)?.reshape(normed.shape())?;
        let mixed = (gate * normed)?
            .to_dtype(DType::F32)?
            .mean(2)?
            .to_dtype(dtype)?;
        Ok((mixed, flat))
    }

    /// The mix after the last layer, which feeds the LM head directly.
    pub(super) fn mix(&self, streams: &Tensor) -> Result<Tensor> {
        Ok(self.mix_normed(streams)?.0)
    }

    /// Run `block` on the streams' mix and add its output back to every stream.
    fn around(
        &self,
        streams: &Tensor,
        block: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (mixed, normed) = self.mix_normed(streams)?;
        let inject = self
            .inject
            .as_ref()
            .ok_or_else(|| Error::Msg("Qwen4: the final mix has no block to run".into()))?;
        let injection = (sigmoid(&(inject.forward(&normed)? / self.count as f64)?)? * 2.0)?;
        let out = block(&mixed)?
            .unsqueeze(2)?
            .broadcast_mul(&injection.unsqueeze(D::Minus1)?)?;
        Ok((streams + out.reshape(streams.shape())?)?)
    }
}

/// The part of a decoder layer that a Qwen3.5 layer does not have.
pub(super) struct LayerStreams {
    attention: GatedResidual,
    mlp: GatedResidual,
    lookup: Option<Lookup>,
    /// On attention layers only.
    pub(super) index: Option<GroupIndex>,
}

impl LayerStreams {
    pub(super) fn load(
        w: &Weights,
        layer: &str,
        i: usize,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
    ) -> Result<Self> {
        let count = qwen4.residual_streams.count;
        let residual = |name: &str| {
            GatedResidual::load(w, &format!("{layer}.{name}"), cfg, count, dtype, true)
        };
        Ok(Self {
            attention: residual("attn_hyper_connection")?,
            mlp: residual("mlp_hyper_connection")?,
            lookup: qwen4
                .ngram
                .layers
                .contains(&i)
                .then(|| Lookup::load(w, &format!("{layer}.ple"), cfg, qwen4, dtype))
                .transpose()?,
            index: (!cfg.is_linear(i))
                .then(|| {
                    let prefix = format!("{layer}.self_attn.indexer");
                    GroupIndex::load(w, &prefix, cfg, qwen4.sparse_attention, dtype)
                })
                .transpose()?,
        })
    }

    pub(super) fn record(&self, census: &mut WeightCensus) {
        self.attention.record(census);
        self.mlp.record(census);
        if let Some(lookup) = &self.lookup {
            lookup.record(census);
        }
        if let Some(index) = &self.index {
            index.record(census);
        }
    }

    /// One decoder layer over the streams: the lookup, then `mixer` and `mlp`, each between a mix
    /// and a write-back. `rows` are this forward's table rows, one tensor per lookup layer left.
    pub(super) fn forward(
        &self,
        streams: &Tensor,
        rows: &mut std::vec::IntoIter<(Tensor, &mut Trail)>,
        mixer: impl FnOnce(&Tensor) -> Result<Tensor>,
        mlp: impl FnOnce(&Tensor) -> Result<Tensor>,
        keep: usize,
    ) -> Result<Tensor> {
        let streams = match &self.lookup {
            None => streams.clone(),
            Some(lookup) => {
                let (rows, tail) = rows
                    .next()
                    .ok_or_else(|| Error::Msg("Qwen4: a lookup layer has no table rows".into()))?;
                (streams + lookup.forward(streams, &rows, tail, keep)?)?
            }
        };
        let streams = self.attention.around(&streams, mixer)?;
        self.mlp.around(&streams, mlp)
    }
}

/// The n-gram lookup added to every stream (the reference's `PLELayer`): the table rows gated by
/// how well they match each stream, plus a dilated causal convolution over the gated rows.
struct Lookup {
    key: Projection,
    value: Projection,
    norm_key: Tensor,   // [count, hidden]
    norm_query: Tensor, // [count, hidden]
    norm_conv: Tensor,  // [count, hidden]
    conv: Vec<Tensor>,  // one [count · hidden] per tap, oldest first
    dilation: usize,
    count: usize,
    eps: f64,
}

impl Lookup {
    fn load(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
    ) -> Result<Self> {
        let count = qwen4.residual_streams.count;
        let hidden = cfg.hidden_size as usize;
        let taps = qwen4.ngram.conv_kernel;
        let key = |name: &str| format!("{prefix}.{name}.weight");
        let norm = |name: &str| norm_weight(w, key(name), &[count, hidden]);
        let conv = dense_weight(w, &key("conv1d"), DType::F32)?.reshape((count * hidden, taps))?;
        Ok(Self {
            key: w.linear(&key("key_proj"), dtype, None)?,
            value: w.linear(&key("value_proj"), dtype, None)?,
            norm_key: norm("norm_key")?,
            norm_query: norm("norm_query")?,
            norm_conv: norm("norm_conv")?,
            conv: (0..taps)
                .map(|tap| Ok(conv.narrow(1, tap, 1)?.squeeze(1)?.force_contiguous()?))
                .collect::<Result<_>>()?,
            dilation: qwen4.ngram.ngram_size,
            count,
            eps: f64::from(cfg.rms_norm_eps),
        })
    }

    fn record(&self, census: &mut WeightCensus) {
        census.projections.record(&self.key);
        census.projections.record(&self.value);
        for t in [&self.norm_key, &self.norm_query, &self.norm_conv]
            .into_iter()
            .chain(&self.conv)
        {
            census.record_tensor(t);
        }
    }

    /// Convolution inputs before a token that its output reads.
    fn reach(&self) -> usize {
        (self.conv.len() - 1) * self.dilation
    }

    fn forward(
        &self,
        streams: &Tensor,
        rows: &Tensor,
        tail: &mut Trail,
        keep: usize,
    ) -> Result<Tensor> {
        let dtype = streams.dtype();
        let (b, s, width) = streams.dims3()?;
        let hidden = width / self.count;
        let norm = |x: &Tensor, weight: &Tensor| {
            rms_norm_reference(&split(x, self.count)?, weight, self.eps)
        };
        let key = norm(&self.key.forward(rows)?, &self.norm_key)?;
        let query = norm(streams, &self.norm_query)?;
        let gate = ((key * query)?
            .to_dtype(DType::F32)?
            .sum_keepdim(D::Minus1)?
            .to_dtype(dtype)?
            / (hidden as f64).sqrt())?;
        let gate = (gate.abs()?.maximum(1e-6)?.sqrt()? * gate.sign()?)?;
        let value = self.value.forward(rows)?.unsqueeze(2)?;
        let gated = sigmoid(&gate)?
            .broadcast_mul(&value)?
            .reshape((b, s, width))?;
        let input = norm(&gated, &self.norm_conv)?.reshape((b, s, width))?;

        let reach = self.reach();
        let at = tail.end();
        let seen = tail.extend(&input)?;
        // Before the first token the convolution reads zeros.
        let before = at.min(reach);
        let window = seen
            .narrow(1, seen.dim(1)? - s - before, s + before)?
            .to_dtype(DType::F32)?
            .pad_with_zeros(1, reach - before, 0)?;
        let mut out = window.narrow(1, 0, s)?.broadcast_mul(&self.conv[0])?;
        for (tap, weight) in self.conv.iter().enumerate().skip(1) {
            let term = window
                .narrow(1, tap * self.dilation, s)?
                .broadcast_mul(weight)?;
            out = (out + term)?;
        }
        tail.keep_from(&seen, (at + s).saturating_sub(reach + keep))?;
        Ok((gated + silu(&out.to_dtype(dtype)?)?)?)
    }
}

/// The index that picks which groups of earlier tokens an attention query reads (the reference's
/// `QSAIndexer`).
///
/// Every `group` consecutive tokens form a group with one key. A query scores the groups that are
/// complete at its own position, its own group included once it completes it, and reads the
/// `budget` best. It also always reads the tokens after the last complete group. While no query
/// has more complete groups than the budget this is ordinary causal attention.
pub(super) struct GroupIndex {
    qk: Projection,
    q_norm: Tensor, // [head_dim]
    k_norm: Tensor, // [head_dim]
    heads: usize,
    head_dim: usize,
    group: usize,
    budget: usize,
    eps: f64,
}

impl GroupIndex {
    fn load(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen35Config,
        sparse: SparseAttention,
        dtype: DType,
    ) -> Result<Self> {
        let norm =
            |name: &str| norm_weight(w, format!("{prefix}.{name}.weight"), &[sparse.head_dim]);
        // Every round of `largest` must leave fewer values than it got.
        if sparse.budget_groups() > SORT_WIDTH / 2 {
            return Err(unsupported(&format!(
                "an attention budget of {} groups",
                sparse.budget_groups()
            )));
        }
        Ok(Self {
            qk: w.linear(&format!("{prefix}.index_qk_proj.weight"), dtype, None)?,
            q_norm: norm("q_layernorm")?,
            k_norm: norm("k_layernorm")?,
            heads: sparse.heads,
            head_dim: sparse.head_dim,
            group: sparse.group_size,
            budget: sparse.budget_groups(),
            eps: f64::from(cfg.rms_norm_eps),
        })
    }

    fn record(&self, census: &mut WeightCensus) {
        census.projections.record(&self.qk);
        census.record_tensor(&self.q_norm);
        census.record_tensor(&self.k_norm);
    }

    /// Add the tokens of `x` (the attention layer's own input, with its RoPE tables) to `state`
    /// and return what each of them may read, or `None` when that is everything before it.
    pub(super) fn select(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        state: &mut IndexState,
        keep: usize,
    ) -> Result<Option<Selection>> {
        let (b, s, _) = x.dims3()?;
        let qk = self.qk.forward(x)?;
        let first = state.recent.end();
        let keys = self.group_keys(
            &qk.narrow(D::Minus1, self.heads * self.head_dim, self.head_dim)?,
            cos,
            sin,
            state,
            keep,
        )?;
        let Some(keys) = keys.filter(|_| (first + s) / self.group > self.budget) else {
            return Ok(None);
        };
        let queries = qk
            .narrow(D::Minus1, 0, self.heads * self.head_dim)?
            .reshape((b, s, self.heads, self.head_dim))?;
        let queries = rms_norm_rope(&queries, &self.q_norm, self.eps, cos, sin, false)?;
        Ok(Some(Selection {
            queries: queries.squeeze(0)?.to_dtype(DType::F32)?,
            keys: keys.squeeze(0)?.to_dtype(DType::F32)?,
            first,
            group: self.group,
            budget: self.budget,
            dtype: x.dtype(),
        }))
    }

    /// Every complete group's key `[1, groups, head_dim]` after the new tokens `raw`.
    fn group_keys(
        &self,
        raw: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        state: &mut IndexState,
        keep: usize,
    ) -> Result<Option<Tensor>> {
        let (b, _, d) = raw.dims3()?;
        let rotary = cos.dim(D::Minus1)?;
        let have = state.groups()?;
        // A group's key is rotated by its first token's position, which may be in an earlier
        // forward.
        let rows = state
            .recent
            .extend(&Tensor::cat(&[raw, cos, sin], D::Minus1)?)?;
        let start = state.recent.start;
        let end = start + rows.dim(1)?;
        let complete = end / self.group;
        if complete > have {
            let groups = complete - have;
            let rows = rows
                .narrow(1, have * self.group - start, groups * self.group)?
                .reshape((b, groups, self.group, d + 2 * rotary))?;
            let key = rows
                .narrow(3, 0, d)?
                .to_dtype(DType::F32)?
                .mean_keepdim(2)?
                .to_dtype(raw.dtype())?;
            let table = |at: usize| -> Result<Tensor> {
                Ok(rows
                    .narrow(2, 0, 1)?
                    .narrow(3, at, rotary)?
                    .squeeze(2)?
                    .contiguous()?)
            };
            let key = rms_norm_rope(
                &key,
                &self.k_norm,
                self.eps,
                &table(d)?,
                &table(d + rotary)?,
                false,
            )?
            .squeeze(2)?;
            state.keys = Some(match &state.keys {
                Some(keys) => Tensor::cat(&[keys, &key], 1)?,
                None => key,
            });
        }
        // Keep the first token of the group that any position a rollback may return to is in.
        let oldest = end.saturating_sub(keep);
        state
            .recent
            .keep_from(&rows, oldest / self.group * self.group)?;
        Ok(state.keys.clone())
    }
}

/// What the queries of one forward may read, computed a tile of queries at a time.
pub(super) struct Selection {
    queries: Tensor, // [S, heads, head_dim] f32
    keys: Tensor,    // [groups, head_dim] f32
    /// The first query's position.
    first: usize,
    group: usize,
    budget: usize,
    dtype: DType,
}

impl Selection {
    /// Grouped-query attention of `q` `[1, H, S, D]` over the whole cache, masked to the selected
    /// tokens. No more than [`EAGER_ATTN_QUERY_CHUNK_SIZE`] queries hold a mask or scores at once.
    pub(super) fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        ordinals: &mut Ordinals,
    ) -> Result<Tensor> {
        let s = q.dim(2)?;
        let mut tiles = Vec::with_capacity(s.div_ceil(EAGER_ATTN_QUERY_CHUNK_SIZE));
        for at in (0..s).step_by(EAGER_ATTN_QUERY_CHUNK_SIZE) {
            let n = EAGER_ATTN_QUERY_CHUNK_SIZE.min(s - at);
            let tokens = self.first + at + n;
            let mask = self.mask(at, n, ordinals)?;
            tiles.push(sdpa_gqa(
                &q.narrow(2, at, n)?,
                &k.narrow(2, 0, tokens)?,
                &v.narrow(2, 0, tokens)?,
                scale,
                AttnMask::Additive(&mask),
            )?);
        }
        Ok(Tensor::cat(&tiles, 2)?)
    }

    /// The additive mask `[1, 1, n, tokens]` of queries `at..at + n`.
    fn mask(&self, at: usize, n: usize, ordinals: &mut Ordinals) -> Result<Tensor> {
        let device = self.queries.device();
        let position = |row: usize| self.first + at + row;
        let complete = |row: usize| (position(row) + 1) / self.group;
        let (shared, groups) = (complete(0), complete(n - 1));
        let tokens = position(n - 1) + 1;

        // Groups `shared..groups` complete inside this tile, so only its later queries may read
        // them, and the earlier ones read those tokens up to their own directly.
        let late = groups - shared;
        let spread = |groups: &Tensor| -> Result<Tensor> {
            let (n, g) = groups.dims2()?;
            Ok(groups
                .unsqueeze(2)?
                .broadcast_as((n, g, self.group))?
                .reshape((n, g * self.group))?)
        };
        let selected = if groups == 0 {
            None
        } else {
            let (_, heads, d) = self.queries.dims3()?;
            let mut scores = self
                .queries
                .narrow(0, at, n)?
                .reshape((n * heads, d))?
                .matmul(&self.keys.narrow(0, 0, groups)?.t()?)?
                .relu()?
                .reshape((n, heads, groups))?
                .sum(1)?;
            if late > 0 {
                let complete = (0..n)
                    .flat_map(|row| (shared..groups).map(move |g| u8::from(g < complete(row))))
                    .collect::<Vec<_>>();
                let tail = scores.narrow(1, shared, late)?;
                let tail = Tensor::from_vec(complete, (n, late), device)?
                    .where_cond(&tail, &tail.ones_like()?.neg()?)?;
                scores = match shared {
                    0 => tail,
                    _ => Tensor::cat(&[&scores.narrow(1, 0, shared)?, &tail], 1)?,
                };
            }
            Some(select_groups(&scores, self.budget, ordinals)?)
        };

        // `1` where a query reads a token: first the tokens of the groups every query may select,
        // then the block that holds an unfinished group for at least one query.
        let mut reads = Vec::with_capacity(2);
        let head = shared * self.group;
        if let Some(selected) = selected.as_ref().filter(|_| shared > 0) {
            reads.push(spread(&selected.narrow(1, 0, shared)?)?);
        }
        if tokens > head {
            let own = (0..n)
                .flat_map(|row| {
                    let own = complete(row) * self.group..position(row) + 1;
                    (head..tokens).map(move |token| f32::from(u8::from(own.contains(&token))))
                })
                .collect::<Vec<_>>();
            let mut block = Tensor::from_vec(own, (n, tokens - head), device)?;
            if let Some(selected) = selected.as_ref().filter(|_| late > 0) {
                let late = spread(&selected.narrow(1, shared, late)?)?;
                block = (block + late.pad_with_zeros(1, 0, tokens - groups * self.group)?)?;
            }
            reads.push(block);
        }
        let reads = Tensor::cat(&reads, 1)?;
        Ok(reads
            .affine(-f64::from(MASK_NEG), f64::from(MASK_NEG))?
            .to_dtype(self.dtype)?
            .reshape((1, 1, n, tokens))?)
    }
}

/// Longest row handed to the device sort: on CUDA one block sorts a row in its shared memory.
const SORT_WIDTH: usize = 4096;

/// The `k` largest values of every row of `values` `[rows, n]`, descending (`k <= n`). Wider rows
/// than [`SORT_WIDTH`] are sorted in pieces and their winners again. No value may be below `-1`.
fn largest(values: &Tensor, k: usize) -> Result<Tensor> {
    let mut values = values.clone();
    loop {
        let (rows, n) = values.dims2()?;
        if n <= SORT_WIDTH {
            let (sorted, _) = values.contiguous()?.sort_last_dim(false)?;
            return Ok(sorted.narrow(1, 0, k)?.contiguous()?);
        }
        let pieces = n.div_ceil(SORT_WIDTH);
        // CUDA cannot fill an empty tensor, so whole pieces get no padding.
        let padding = pieces * SORT_WIDTH - n;
        if padding > 0 {
            let padding = Tensor::full(-1f32, (rows, padding), values.device())?;
            values = Tensor::cat(&[&values, &padding], 1)?;
        }
        let (sorted, _) = values
            .reshape((rows * pieces, SORT_WIDTH))?
            .sort_last_dim(false)?;
        values = sorted
            .narrow(1, 0, k.min(SORT_WIDTH))?
            .contiguous()?
            .reshape((rows, pieces * k.min(SORT_WIDTH)))?;
    }
}

/// `1` for the `k` best groups of each row of `scores` `[rows, groups]` and `0` elsewhere. A score
/// below zero marks a group that the row may not select.
///
/// Scores tie often: a group whose key matches no query head scores exactly zero. The earliest
/// group wins a tie, which is what the reference's deterministic sort does. (Its default `topk`
/// leaves ties to the kernel.) Device sorts are not stable, so the last tied places are given out
/// by group number instead of by sort order.
fn select_groups(scores: &Tensor, k: usize, ordinals: &mut Ordinals) -> Result<Tensor> {
    let (_, groups) = scores.dims2()?;
    let zero = scores.zeros_like()?;
    let allowed = scores.ge(&zero)?.to_dtype(DType::F32)?;
    if groups <= k {
        return Ok(allowed);
    }
    let floor = largest(scores, k)?.narrow(1, k - 1, 1)?;
    let above = scores.broadcast_gt(&floor)?.to_dtype(DType::F32)?;
    // At least the floor itself is not above it, so at least one place is left.
    let place = (above.sum_keepdim(1)?.neg()? + (k - 1) as f64)?.to_dtype(DType::U32)?;
    let order = ordinals.descending(groups, scores.device())?;
    let order = scores
        .broadcast_eq(&floor)?
        .to_dtype(DType::F32)?
        .broadcast_mul(&order)?;
    let last = largest(&order, k)?.gather(&place, 1)?;
    let tied = order.broadcast_ge(&last)?.to_dtype(DType::F32)?;
    // A row with fewer than `k` selectable groups has its floor at `-1`.
    Ok(((above + tied)? * allowed)?)
}

/// Group numbers counted down, so that an earlier group has a larger one. Kept between steps and
/// rebuilt when the context outgrows them.
#[derive(Debug, Default)]
pub(super) struct Ordinals(Option<Tensor>);

impl Ordinals {
    /// `[groups]` positive, strictly decreasing values.
    fn descending(&mut self, groups: usize, device: &Device) -> Result<Tensor> {
        match &self.0 {
            Some(t) if t.dim(0)? >= groups => Ok(t.narrow(0, 0, groups)?),
            _ => {
                let n = groups.next_power_of_two();
                let t = Tensor::from_vec(
                    (0..n).map(|g| (n - g) as f32).collect::<Vec<_>>(),
                    n,
                    device,
                )?;
                Ok(self.0.insert(t).narrow(0, 0, groups)?)
            }
        }
    }
}

/// The newest rows `[1, n, width]` of a per-token tensor.
#[derive(Clone, Debug, Default)]
pub(super) struct Trail {
    rows: Option<Tensor>,
    /// The position of the first row kept.
    start: usize,
    end: usize,
}

impl Trail {
    /// The position after the last row.
    fn end(&self) -> usize {
        self.end
    }

    /// The kept rows followed by `new`, whose positions come next. [`keep_from`](Self::keep_from)
    /// then stores what is still needed of them.
    fn extend(&mut self, new: &Tensor) -> Result<Tensor> {
        self.end += new.dim(1)?;
        Ok(match &self.rows {
            Some(rows) => Tensor::cat(&[rows, new], 1)?,
            None => new.clone(),
        })
    }

    /// Keep the part of `all` (what [`extend`](Self::extend) returned) from position `from` on.
    fn keep_from(&mut self, all: &Tensor, from: usize) -> Result<()> {
        let from = from.clamp(self.start, self.end);
        let n = self.end - from;
        // A copy: a view would keep the whole forward's rows alive.
        self.rows = match n {
            0 => None,
            _ => Some(all.narrow(1, all.dim(1)? - n, n)?.force_contiguous()?),
        };
        self.start = from;
        Ok(())
    }

    /// Forget the rows from position `n` on. The rows kept must reach back to what the next token
    /// needs there, which the caller has checked.
    fn truncate(&mut self, n: usize) -> Result<()> {
        self.rows = match &self.rows {
            Some(rows) if n > self.start => Some(rows.narrow(1, 0, n - self.start)?),
            _ => None,
        };
        self.start = self.start.min(n);
        self.end = n;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.rows.as_ref().map_or(0, tensor_bytes)
    }
}

/// One attention layer's index: the key of every complete group, and the newest tokens' raw keys
/// and RoPE tables, from which the next group's key is made.
#[derive(Clone, Debug, Default)]
pub(super) struct IndexState {
    keys: Option<Tensor>, // [1, groups, head_dim]
    recent: Trail,        // [1, n, head_dim + 2 · rotary]
}

impl IndexState {
    fn groups(&self) -> Result<usize> {
        Ok(match &self.keys {
            Some(keys) => keys.dim(1)?,
            None => 0,
        })
    }
}

/// What a request's [`Qwen35Cache`] holds for a Qwen4 decoder beside the recurrent states and KV.
///
/// Everything here can return to any position the recurrent states can (`max_checkpoints` back),
/// so a rejected draft rewinds it exactly. A sequence's state is self-contained: one per batch
/// slot is what continuous batching would hold.
#[derive(Debug)]
pub(super) struct State {
    group: usize,
    /// How many tokens before the next one its n-grams read.
    context: usize,
    /// The convolution's reach.
    reach: usize,
    /// The newest token ids, the last one at `len`.
    recent: Vec<u32>,
    len: usize,
    /// One per lookup layer: the convolution's input rows.
    tails: Vec<Trail>,
    /// One per attention layer.
    indexes: Vec<IndexState>,
    ordinals: Ordinals,
    /// The token ids behind the embeddings of the next multimodal prompt
    /// ([`Qwen35Cache::set_prompt_ids`]).
    prompt_ids: Vec<u32>,
}

/// An upper bound of the bytes the index of one attention layer holds after `tokens` tokens when a
/// rollback may return `keep` of them ([`IndexState`], [`Ordinals`]).
pub(super) fn index_bytes(
    qwen4: &Qwen4Moe,
    cfg: &Qwen35Config,
    dtype: DType,
    tokens: usize,
    keep: usize,
) -> u64 {
    let index = qwen4.sparse_attention;
    let groups = (tokens / index.group_size) as u64;
    let recent = (index.group_size + keep) as u64;
    let rotary = cfg.head_dim.max(0) as u64;
    let elements = groups * index.head_dim as u64 + recent * (index.head_dim as u64 + 2 * rotary);
    let ordinals = groups.next_power_of_two() * DType::F32.size_in_bytes() as u64;
    elements * dtype.size_in_bytes() as u64 + ordinals
}

/// [`State::bytes`] after `tokens` tokens at most, when a rollback may return `keep` of them.
pub(super) fn state_bytes(
    qwen4: &Qwen4Moe,
    cfg: &Qwen35Config,
    dtype: DType,
    attention_layers: usize,
    tokens: usize,
    keep: usize,
) -> u64 {
    let ngram = &qwen4.ngram;
    let reach = (ngram.conv_kernel - 1) * ngram.ngram_size;
    let width = qwen4.residual_streams.count * cfg.hidden_size.max(0) as usize;
    let tails = ngram.layers.len() * (reach + keep) * width * dtype.size_in_bytes();
    tails as u64 + attention_layers as u64 * index_bytes(qwen4, cfg, dtype, tokens, keep)
}

/// The pieces of a [`State`] one forward works on.
pub(super) struct Step<'a> {
    pub(super) rows: std::vec::IntoIter<(Tensor, &'a mut Trail)>,
    pub(super) indexes: std::slice::IterMut<'a, IndexState>,
    pub(super) ordinals: &'a mut Ordinals,
    /// Positions before the newest one that a rollback may return to.
    pub(super) keep: usize,
}

impl State {
    pub(super) fn new(qwen4: &Qwen4Moe, attention_layers: usize) -> Self {
        let ngram = &qwen4.ngram;
        Self {
            group: qwen4.sparse_attention.group_size,
            context: ngram.ngram_size - 1,
            reach: (ngram.conv_kernel - 1) * ngram.ngram_size,
            recent: Vec::new(),
            len: 0,
            tails: vec![Trail::default(); ngram.layers.len()],
            indexes: vec![IndexState::default(); attention_layers],
            ordinals: Ordinals::default(),
            prompt_ids: Vec::new(),
        }
    }

    /// A copy that shares no mutable state. Tensors are never written in place, so they are shared.
    pub(super) fn snapshot(&self) -> Self {
        Self {
            recent: self.recent.clone(),
            tails: self.tails.clone(),
            indexes: self.indexes.clone(),
            ordinals: Ordinals(self.ordinals.0.clone()),
            prompt_ids: self.prompt_ids.clone(),
            ..*self
        }
    }

    pub(super) fn reset(&mut self) {
        self.recent.clear();
        self.len = 0;
        self.tails.fill_with(Trail::default);
        self.indexes.fill_with(IndexState::default);
        self.prompt_ids.clear();
    }

    /// Whether the state after `n` tokens can still be rebuilt.
    pub(super) fn can_rollback_to(&self, n: usize) -> bool {
        let kept_from = self.len - self.recent.len();
        kept_from <= n.saturating_sub(self.context)
            && self
                .tails
                .iter()
                .all(|t| t.start <= n.saturating_sub(self.reach))
            && self
                .indexes
                .iter()
                .all(|i| i.recent.start <= n / self.group * self.group)
    }

    pub(super) fn rollback_to(&mut self, n: usize) -> Result<()> {
        self.recent.truncate(self.recent.len() - (self.len - n));
        self.len = n;
        for tail in &mut self.tails {
            tail.truncate(n)?;
        }
        for index in &mut self.indexes {
            index.recent.truncate(n)?;
            index.keys = match &index.keys {
                Some(keys) if n >= self.group => Some(keys.narrow(1, 0, n / self.group)?),
                _ => None,
            };
        }
        Ok(())
    }

    /// Bytes of every tensor held.
    pub(super) fn bytes(&self) -> usize {
        let tails = self.tails.iter().map(Trail::bytes);
        let indexes = self.indexes.iter().map(|i| {
            i.recent
                .bytes()
                .saturating_add(i.keys.as_ref().map_or(0, tensor_bytes))
        });
        tails
            .chain(indexes)
            .chain(self.ordinals.0.as_ref().map(tensor_bytes))
            .fold(0, usize::saturating_add)
    }

    pub(super) fn set_prompt_ids(&mut self, ids: &[i32]) {
        self.prompt_ids = ids.iter().map(|&id| id as u32).collect();
    }

    /// The staged ids of a prompt that is run from its embeddings, `n` long.
    pub(super) fn take_prompt_ids(&mut self, n: usize) -> Result<Vec<u32>> {
        let ids = std::mem::take(&mut self.prompt_ids);
        if ids.len() != n {
            return Err(Error::Msg(format!(
                "Qwen4: {n} prompt embeddings but {} of their token ids: the lookup table is read \
                 by token id (Qwen35Cache::set_prompt_ids)",
                ids.len()
            )));
        }
        Ok(ids)
    }
}

/// The parts of a Qwen4 model outside its layers.
pub(super) struct Decoder {
    pub(super) streams: usize,
    pub(super) mixer: GatedResidual,
    tables: Vec<(NgramHasher, NgramTable)>,
}

impl Decoder {
    pub(super) fn load(
        w: &Weights,
        mixer: &str,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        // A tier quantized while it loads reads the table rows a prepared tier holds.
        let rounding = match format {
            Some(ProjectionFormat::Ggml(q)) if q.bits() == 4 => Some(RowBlocks::Q4),
            Some(ProjectionFormat::Ggml(_)) => Some(RowBlocks::Q8),
            _ => None,
        };
        let dir: &Path = w.snapshot_dir().ok_or_else(|| {
            Error::Config(
                "Qwen4: these weights were not loaded from a snapshot directory, so there is no \
                 file to read the lookup table from"
                    .into(),
            )
        })?;
        let streams = qwen4.residual_streams.count;
        Ok(Self {
            streams,
            mixer: GatedResidual::load(w, mixer, cfg, streams, dtype, false)?,
            tables: (0..qwen4.ngram.layers.len())
                .map(|table| {
                    let rows = NgramTable::open(dir, qwen4, table)
                        .map_err(|e| Error::Config(e.to_string()))?;
                    Ok((NgramHasher::new(qwen4, table), rows.rounded_to(rounding)))
                })
                .collect::<Result<_>>()?,
        })
    }

    /// Look the tokens `ids` up after the ones `state` has seen, and add them to it. The rows go
    /// to the device as one `[1, S, embed_dim]` tensor per table.
    pub(super) fn step<'a>(
        &self,
        state: &'a mut State,
        ids: &[u32],
        keep: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Step<'a>> {
        let mut rows = Vec::with_capacity(self.tables.len());
        for ((hasher, table), tail) in self.tables.iter().zip(&mut state.tails) {
            let mut history = hasher.history_after(&state.recent);
            let values = table
                .read(&hasher.rows(&mut history, ids))
                .map_err(|e| Error::Msg(e.to_string()))?;
            let width = values.len() / ids.len();
            let looked_up =
                Tensor::from_vec(values, (1, ids.len(), width), device)?.to_dtype(dtype)?;
            rows.push((looked_up, tail));
        }
        state.recent.extend_from_slice(ids);
        state.len += ids.len();
        let excess = state.recent.len().saturating_sub(state.context + keep);
        state.recent.drain(..excess);
        Ok(Step {
            rows: rows.into_iter(),
            indexes: state.indexes.iter_mut(),
            ordinals: &mut state.ordinals,
            keep,
        })
    }
}

/// The streams before the first layer: `count` copies of the embeddings.
pub(super) fn widen(embeds: &Tensor, count: usize) -> Result<Tensor> {
    Ok(embeds.repeat((1, 1, count))?)
}

#[cfg(test)]
#[path = "qwen4/tests.rs"]
mod tests;
