//! What Qwen4 (`qwen4_moe`) adds to the hybrid decoder: several residual streams mixed around each
//! block, an index that picks the earlier tokens attention reads, and a hashed n-gram lookup.
//!
//! Everything follows `modeling_qwen4_moe.py` in Transformers, including which steps it computes in
//! fp32 while the weights are bf16.
use std::cell::Cell;
use std::ops::Range;

use core_llm::qwen4::{
    NgramHasher, NgramTable, Qwen4Moe, ResidualStreams, RowBlocks, SparseAttention,
};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::{TryIndexMutOp, TryIndexOp};
use mlx_rs::ops::{
    abs, add, argsort_axis, concatenate_axis, divide, ge, matmul, maximum, mean_axis, multiply,
    r#where, sign, split, split_sections, sqrt, sum_axis, zeros_dtype,
};
use mlx_rs::{Array, Dtype};

use super::{compute, PrecisionProfile, Qwen35Config};
use crate::decode::step_profile;
use crate::error::{Error, Result};
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::decode_kernels;
use crate::primitives::gated_delta::dilated_causal_depthwise_conv;
use crate::primitives::nn::{rms_norm_unscaled, sigmoid_fp32};
use crate::primitives::projection::Projection;
use crate::primitives::rope::apply_rope;
use crate::primitives::Weights;

/// Maximum vectorized prefill width and the interval at which Qwen4 releases freed MLX buffers.
pub(crate) const PREFILL_TOKENS: i32 = 2048;

/// [`PREFILL_TOKENS`] for a request short of memory or running sequential residency
/// ([`SmallPieces`], `SW-7429` / `OPT-2`).
pub(crate) const SMALL_PREFILL_TOKENS: i32 = 512;

/// Maximum vision-attention scores computed at once under [`SmallPieces`]: 50 MB of scores
/// (matching Candle's `SMALL_ATTN_SCORES`).
pub(crate) const SMALL_ATTN_SCORES: usize = 4 * 1024 * 1024;

thread_local! {
    static SMALL_PIECES: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static SMALL_TOKENS_OVERRIDE: Cell<Option<i32>> = const { Cell::new(None) };
    #[cfg(test)]
    static SMALL_ATTN_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// While it lives, this thread prices and runs a prompt and its images in smaller pieces than
/// usual: slower, with the same result, for optimized residency or a tight memory budget.
pub(crate) struct SmallPieces {
    before: bool,
    #[cfg(test)]
    before_tokens: Option<i32>,
    #[cfg(test)]
    before_attn: Option<usize>,
}

impl SmallPieces {
    pub(crate) fn begin() -> Self {
        Self {
            before: SMALL_PIECES.replace(true),
            #[cfg(test)]
            before_tokens: SMALL_TOKENS_OVERRIDE.replace(None),
            #[cfg(test)]
            before_attn: SMALL_ATTN_OVERRIDE.replace(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn begin_with_chunk(tokens: i32) -> Self {
        Self {
            before: SMALL_PIECES.replace(true),
            before_tokens: SMALL_TOKENS_OVERRIDE.replace(Some(tokens.max(1))),
            before_attn: SMALL_ATTN_OVERRIDE.replace(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn begin_with_limits(tokens: Option<i32>, attn_scores: Option<usize>) -> Self {
        Self {
            before: SMALL_PIECES.replace(true),
            before_tokens: SMALL_TOKENS_OVERRIDE.replace(tokens.map(|t| t.max(1))),
            before_attn: SMALL_ATTN_OVERRIDE.replace(attn_scores.map(|s| s.max(1))),
        }
    }

    pub(crate) fn active() -> bool {
        SMALL_PIECES.get()
    }

    /// The active vision-attention score cap when [`SmallPieces`] is enabled, or `None` when
    /// running full-frame vision SDPA.
    pub(crate) fn vision_attn_scores_cap() -> Option<usize> {
        if !Self::active() {
            return None;
        }
        #[cfg(test)]
        if let Some(cap) = SMALL_ATTN_OVERRIDE.get() {
            return Some(cap);
        }
        Some(SMALL_ATTN_SCORES)
    }
}

impl Drop for SmallPieces {
    fn drop(&mut self) {
        SMALL_PIECES.set(self.before);
        #[cfg(test)]
        {
            SMALL_TOKENS_OVERRIDE.set(self.before_tokens);
            SMALL_ATTN_OVERRIDE.set(self.before_attn);
        }
    }
}

/// Tokens of a prompt that are in the decoder at a time on this thread.
pub(crate) fn prefill_tokens() -> i32 {
    if SmallPieces::active() {
        #[cfg(test)]
        if let Some(tokens) = SMALL_TOKENS_OVERRIDE.get() {
            return tokens;
        }
        SMALL_PREFILL_TOKENS
    } else {
        PREFILL_TOKENS
    }
}

/// Active [`SmallPieces`] prefill chunk size, or `None` when [`SmallPieces`] is inactive.
pub(crate) fn small_prefill_tokens() -> Option<i32> {
    SmallPieces::active().then(prefill_tokens)
}

/// The pieces a prompt of `s` tokens runs in, using the active [`prefill_tokens`] chunk size.
pub(crate) fn prefill_pieces(s: i32) -> impl Iterator<Item = Range<i32>> {
    prefill_pieces_with_width(s, prefill_tokens())
}

/// The pieces a prompt of `s` tokens runs in, with an explicit chunk `width`.
pub(super) fn prefill_pieces_with_width(s: i32, width: i32) -> impl Iterator<Item = Range<i32>> {
    let width = width.max(1);
    (0..s)
        .step_by(width as usize)
        .map(move |start| start..(start + width).min(s))
}

/// Before the next of those pieces: return what the finished one left in MLX's buffer cache, and stop
/// when the request is cancelled.
///
/// The cache, the scores and the selected keys of every piece are larger than the last one's, and MLX
/// reuses a freed buffer only for about its own size. Kept, they add up over a long prompt.
pub(crate) fn between_pieces() -> Result<()> {
    mlx_rs::memory::clear_cache();
    crate::decode::cancel::check_prefill()
}

/// Stop a cancelled prefill between forwards. Release freed MLX buffers every
/// [`prefill_tokens`] tokens as sparse attention's working set grows with the context.
pub(super) fn between_prefill_rows(end: i32) -> Result<()> {
    if end % prefill_tokens() == 0 {
        mlx_rs::memory::clear_cache();
    }
    crate::decode::cancel::check_prefill()
}

/// The rows of one of those pieces of `x` `[B, S, ..]`.
pub(crate) fn prefill_piece(x: &Array, piece: &Range<i32>) -> Result<Array> {
    if *piece == (0..x.shape()[1]) {
        return Ok(x.clone());
    }
    Ok(x.try_index((.., piece.clone(), ..))?)
}

/// Queries attended together once they select their keys: each brings its own copy of the selected
/// keys and values, 4 MB per query on `Qwen/Qwen4-35B-A3B`.
pub(crate) const SPARSE_TILE: usize = 32;
/// The most queries whose copies exist before they are computed and freed. Fewer do not interrupt
/// the step: a verify step's queries are a tile each.
pub(crate) const SPARSE_EVAL_QUERIES: usize = 4 * SPARSE_TILE;

/// Layers built before the GPU gets them. It runs them while the next ones are built, instead of
/// waiting until the whole step is.
const LAYERS_TO_HAND_OVER: usize = 4;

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

    pub(super) fn is_dense_dtype(&self, dtype: Dtype) -> bool {
        [&self.down, &self.up]
            .into_iter()
            .chain(&self.inject)
            .all(|p| matches!(p, Projection::Dense { weight, .. } if weight.dtype() == dtype))
    }

    /// The block input `[B, S, hidden]`, and the normalized streams the write-back reads.
    pub(super) fn read(&self, x: &Array, eps: f32) -> Result<(Array, Array)> {
        let part = step_profile::part("streams: read");
        let dtype = x.dtype();
        let normed = stream_norm(x, &self.norm, self.streams, eps)?;
        let flat = normed.reshape(x.shape())?;
        let low = forward(&self.down, &flat)?;
        let low = match decode_kernels::divided_silu(&low, self.streams)? {
            Some(low) => low,
            None => {
                let count = Array::from_f32(self.streams as f32).as_dtype(dtype)?;
                PrecisionProfile::SenseNovaFrozenHf.silu(&divide(&low, &count)?)?
            }
        };
        let gates = forward(&self.up, &low)?;
        let input = match decode_kernels::mix_streams(&gates, &flat, self.streams)? {
            Some(input) => input,
            None => {
                let gates = sigmoid_fp32(&gates)?.reshape(normed.shape())?;
                let mixed = multiply(&gates, &normed)?.as_dtype(Dtype::Float32)?;
                mean_axis(&mixed, -2, false)?.as_dtype(dtype)?
            }
        };
        step_profile::end(part, &[&input, &flat])?;
        Ok((input, flat))
    }

    /// `x` with the block's output added to each stream.
    pub(super) fn write(&self, x: &Array, normed: &Array, output: &Array) -> Result<Array> {
        let part = step_profile::part("streams: write");
        let inject = self
            .inject
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen4: the final stream mixer writes nothing".into()))?;
        let weights = forward(inject, normed)?;
        let out = match decode_kernels::write_streams(x, output, &weights)? {
            Some(out) => out,
            None => {
                let dtype = x.dtype();
                let count = Array::from_f32(self.streams as f32).as_dtype(dtype)?;
                let two = Array::from_f32(2.0).as_dtype(dtype)?;
                let weights = multiply(&two, &sigmoid_fp32(&divide(&weights, &count)?)?)?;
                let update = multiply(&output.expand_dims(-2)?, &weights.expand_dims(-1)?)?;
                add(x, &update.reshape(x.shape())?)?
            }
        };
        step_profile::end(part, &[&out])?;
        Ok(out)
    }
}

/// RMS-normalize each stream of `x` `[B, S, streams * hidden]` on its own, in fp32. Returns
/// `[B, S, streams, hidden]`.
fn stream_norm(x: &Array, weight: &Array, streams: i32, eps: f32) -> Result<Array> {
    let sh = x.shape();
    let hidden = sh[2] / streams;
    let per_stream = x.reshape(&[sh[0], sh[1], streams, hidden])?;
    let weight = weight.reshape(&[streams, hidden])?;
    if let Some(normed) = decode_kernels::rms_norm_f32(&per_stream, &weight, eps)? {
        return Ok(normed);
    }
    let normed = rms_norm_unscaled(&per_stream.as_dtype(Dtype::Float32)?, eps)?;
    Ok(multiply(&normed, &weight)?.as_dtype(x.dtype())?)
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

/// `x` through one of them.
fn forward(projection: &Projection, x: &Array) -> Result<Array> {
    projection.forward_with_dense(x, decode_kernels::linear)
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

    fn is_dense_dtype(&self, dtype: Dtype) -> bool {
        matches!(&self.key, Projection::Dense { weight, .. } if weight.dtype() == dtype)
            && matches!(&self.value, Projection::Dense { weight, .. } if weight.dtype() == dtype)
            && self.conv.dtype() == dtype
    }

    /// Earlier tokens the convolution reads.
    fn history(&self) -> i32 {
        (self.conv.shape()[1] - 1) * self.dilation
    }

    /// The rows the next `len` tokens of each sequence read, `[B, len, embed_dim]`, in one read of
    /// the table. Only those rows leave the disk.
    fn rows(&self, states: &[&mut StreamState], index: usize, len: usize) -> Result<Array> {
        let mut rows = Vec::new();
        for state in states {
            let start = state.lookups[index].rows.end() as usize;
            let Some(tokens) = state.tokens.get(..start + len) else {
                return Err(Error::Msg(format!(
                    "qwen4: the lookup of layer {} needs the token ids up to position {}, and has \
                     {}",
                    self.layer,
                    start + len,
                    state.tokens.len()
                )));
            };
            let (before, new) = tokens.split_at(start);
            let mut history = self.hasher.history_after(before);
            rows.extend(self.hasher.rows(&mut history, new));
        }
        let part = step_profile::part("table: read");
        let values = self.table.read(&rows).map_err(|e| match e {
            core_llm::Error::FileUnreadable(e) => Error::FileUnreadable(e),
            e => Error::Msg(e.to_string()),
        })?;
        drop(part);
        let shape = [states.len() as i32, len as i32, self.embed_dim];
        Ok(Array::from_slice(&values, &shape).as_dtype(compute())?)
    }

    fn forward(&self, x: &Array, rows: &Array, pasts: Vec<&mut Rows>, eps: f32) -> Result<Array> {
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
        let gated = multiply(&sigmoid_fp32(&gate)?, &value)?
            .reshape(&per_stream)?
            .reshape(sh)?;

        // The convolution reads `history` earlier rows, zeros before the first token.
        let normed = stream_norm(&gated, &self.conv_norm, self.streams, eps)?.reshape(sh)?;
        let history = self.history();
        let mut windows = Vec::with_capacity(pasts.len());
        for (normed, past) in per_sequence(&normed)?.iter().zip(pasts) {
            let start = past.end();
            past.push(normed)?;
            let window = past.slice((start - history).max(0)..start + s)?;
            let missing = history - start;
            windows.push(if missing > 0 {
                let zeros = zeros_dtype(&[1, missing, sh[2]], dtype)?;
                concatenate_axis(&[&zeros, &window], 1)?
            } else {
                window
            });
            past.keep_from((start + s - history).max(0))?;
        }
        Ok(add(
            &gated,
            &dilated_causal_depthwise_conv(&join(windows, 0)?, &self.conv, self.dilation)?,
        )?)
    }

    /// Read the disk-backed table rows for a full `[B, S]` training batch in one pass.
    pub(super) fn rows_for_batch(&self, token_rows: &[Vec<i32>], dtype: Dtype) -> Result<Array> {
        let batch = token_rows.len();
        let len = token_rows.first().map_or(0, Vec::len);
        let mut rows = Vec::with_capacity(batch * len);
        for seq in token_rows {
            if seq.len() != len {
                return Err(Error::Msg(format!(
                    "qwen4: lookup batch length mismatch ({} vs {len})",
                    seq.len()
                )));
            }
            let tokens: Vec<u32> = seq.iter().map(|&id| id as u32).collect();
            let mut history = self.hasher.history_after(&[]);
            rows.extend(self.hasher.rows(&mut history, &tokens));
        }
        let values = self.table.read(&rows).map_err(|e| match e {
            core_llm::Error::FileUnreadable(e) => Error::FileUnreadable(e),
            e => Error::Msg(e.to_string()),
        })?;
        let shape = [batch as i32, len as i32, self.embed_dim];
        Ok(Array::from_slice(&values, &shape).as_dtype(dtype)?)
    }

    /// Stateless, differentiable-in-`x` lookup forward over pre-read `rows` `[B, S, embed_dim]`
    /// starting at offset 0 (no mutable cache state and no disk I/O during backward recompute).
    pub(super) fn forward_stateless(&self, x: &Array, rows: &Array, eps: f32) -> Result<Array> {
        let sh = x.shape();
        let (b, s, hidden) = (sh[0], sh[1], sh[2] / self.streams);
        let dtype = x.dtype();
        let per_stream = [b, s, self.streams, hidden];
        let scalar = |value: f32| Array::from_f32(value).as_dtype(dtype);

        let rows_frozen = mlx_rs::stop_gradient(rows)?;
        let key = stream_norm(
            &self.key.forward(&rows_frozen)?,
            &self.key_norm,
            self.streams,
            eps,
        )?;
        let query = stream_norm(x, &self.query_norm, self.streams, eps)?;
        let dot = sum_axis(&multiply(&key, &query)?.as_dtype(Dtype::Float32)?, -1, true)?
            .as_dtype(dtype)?;
        let gate = divide(&dot, &scalar((hidden as f32).sqrt())?)?;
        let gate = multiply(
            &sqrt(&maximum(&abs(&gate)?, &scalar(1e-6)?)?)?,
            &sign(&gate)?,
        )?;
        let value = self.value.forward(&rows_frozen)?.expand_dims(-2)?;
        let gated = multiply(&sigmoid_fp32(&gate)?, &value)?
            .reshape(&per_stream)?
            .reshape(sh)?;

        let normed = stream_norm(&gated, &self.conv_norm, self.streams, eps)?.reshape(sh)?;
        let history = self.history();
        let window = if history > 0 {
            let zeros = zeros_dtype(&[b, history, sh[2]], dtype)?;
            concatenate_axis(&[&zeros, &normed], 1)?
        } else {
            normed
        };
        Ok(add(
            &gated,
            &dilated_causal_depthwise_conv(&window, &self.conv, self.dilation)?,
        )?)
    }
}

/// Each sequence of a batch on its own.
pub(super) fn per_sequence(batch: &Array) -> Result<Vec<Array>> {
    match batch.shape()[0] {
        1 => Ok(vec![batch.clone()]),
        sequences => Ok(split(batch, sequences, 0)?),
    }
}

/// `parts` as one array, joined along `axis`.
pub(super) fn join(mut parts: Vec<Array>, axis: i32) -> Result<Array> {
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Ok(concatenate_axis(&refs, axis)?)
}

/// `x` for every stream.
pub(super) fn copy_to_streams(x: &Array, count: i32) -> Result<Array> {
    let copies = vec![x; count as usize];
    Ok(concatenate_axis(&copies, -1)?)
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

    pub(super) fn is_dense_dtype(&self, dtype: Dtype) -> bool {
        self.lookups.iter().all(|l| l.is_dense_dtype(dtype))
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
    /// lookup added before the layers that have one. `states` are the batch's sequences in order.
    pub(super) fn enter_layer(
        &self,
        layer: usize,
        x: &Array,
        states: &mut [&mut StreamState],
        eps: f32,
    ) -> Result<Array> {
        if x.shape()[0] as usize != states.len() {
            return Err(Error::Msg(format!(
                "qwen4: a batch of {} with the state of {} sequences",
                x.shape()[0],
                states.len()
            )));
        }
        let mut x = if layer == 0 {
            copy_to_streams(x, self.count)?
        } else {
            // A lookup waits for the disk, so the layers before one go to the GPU too.
            let reads = self.lookups.iter().any(|lookup| lookup.layer == layer);
            if (reads || layer.is_multiple_of(LAYERS_TO_HAND_OVER))
                && !mlx_layers::is_composable_mode()
            {
                let _part = step_profile::part("hand layers to the GPU");
                MlxExecPolicy::new().async_eval([x])?;
            }
            x.clone()
        };
        for (index, lookup) in self.lookups.iter().enumerate() {
            if lookup.layer == layer {
                let rows = lookup.rows(states, index, x.shape()[1] as usize)?;
                let pasts = states
                    .iter_mut()
                    .map(|state| &mut state.lookups[index].rows)
                    .collect();
                let part = step_profile::part("table: rows into the streams");
                x = add(&x, &lookup.forward(&x, &rows, pasts, eps)?)?;
                step_profile::end(part, &[&x])?;
            }
        }
        Ok(x)
    }

    pub(super) fn count(&self) -> i32 {
        self.count
    }

    /// Pre-read all disk-backed lookup rows for a full-sequence training batch before entering
    /// autograd / checkpoint recomputation.
    pub(super) fn preload_lookup_rows(
        &self,
        token_rows: &[Vec<i32>],
        dtype: Dtype,
    ) -> Result<Vec<(usize, Array)>> {
        self.lookups
            .iter()
            .map(|lookup| Ok((lookup.layer, lookup.rows_for_batch(token_rows, dtype)?)))
            .collect()
    }

    /// Apply any preloaded lookups attached to `layer` without disk I/O or cache mutation.
    pub(super) fn apply_preloaded_lookups(
        &self,
        layer: usize,
        x: &Array,
        preloaded: &[(usize, Array)],
        eps: f32,
    ) -> Result<Array> {
        let mut out = x.clone();
        for (lookup, (pre_layer, rows)) in self.lookups.iter().zip(preloaded.iter()) {
            if lookup.layer == layer && *pre_layer == layer {
                out = add(&out, &lookup.forward_stateless(&out, rows, eps)?)?;
            }
        }
        Ok(out)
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

    /// Ask the next forwards for what [`at`](Self::at) needs at each of `positions`.
    pub(super) fn capture(&mut self, positions: &[i32]) {
        for LookupState { history, rows } in &mut self.lookups {
            rows.capture(positions.iter().map(|&p| (p - *history).max(0)..p));
        }
    }

    pub(super) fn capture_across(&mut self, end: i32) {
        for lookup in &mut self.lookups {
            lookup.rows.capture_across(end);
        }
    }

    pub(super) fn clear_capture(&mut self) {
        for lookup in &mut self.lookups {
            lookup.rows.clear_capture();
        }
    }

    /// The state after the first `len` tokens, which [`capture`](Self::capture) asked for.
    pub(super) fn at(&self, len: i32) -> Result<Self> {
        Ok(Self {
            tokens: self.tokens[..len as usize].to_vec(),
            lookups: self
                .lookups
                .iter()
                .map(|lookup| {
                    Ok(LookupState {
                        history: lookup.history,
                        rows: lookup.rows.captured((len - lookup.history).max(0)..len)?,
                    })
                })
                .collect::<Result<_>>()?,
        })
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
        for lookup in &self.lookups {
            lookup.rows.push_arrays(out);
        }
    }
}

/// The last rows of a per-token sequence, `[1, n, width]`, addressed by absolute position.
#[derive(Clone, Debug, Default)]
struct Rows {
    start: i32,
    rows: Option<Array>,
    /// A position [`keep_from`](Self::keep_from) does not drop rows past.
    hold: Option<i32>,
    /// Ranges to copy once their last row is here, for a snapshot of an earlier position.
    wanted: Vec<Range<i32>>,
    /// The ranges copied so far. A push past `capture_end` drops them, as in
    /// [`DeltaNetCache`](crate::primitives::gated_delta::DeltaNetCache::capture_across).
    copied: Vec<(Range<i32>, Option<Array>)>,
    capture_end: i32,
}

impl Rows {
    fn end(&self) -> i32 {
        self.start + self.rows.as_ref().map_or(0, |rows| rows.shape()[1])
    }

    fn push(&mut self, rows: &Array) -> Result<()> {
        if self.end() >= self.capture_end {
            self.copied.clear();
        }
        self.rows = Some(match self.rows.take() {
            Some(held) if held.shape()[1] > 0 => concatenate_axis(&[&held, rows], 1)?,
            _ => rows.clone(),
        });
        let end = self.end();
        let (here, later) = std::mem::take(&mut self.wanted)
            .into_iter()
            .partition(|range| range.end <= end);
        self.wanted = later;
        for range in here {
            let rows = match range.is_empty() {
                true => None,
                false => Some(self.slice(range.clone())?),
            };
            self.copied.push((range, rows));
        }
        Ok(())
    }

    /// Copy each of `ranges` when a later [`push`](Self::push) completes it.
    fn capture(&mut self, ranges: impl Iterator<Item = Range<i32>>) {
        let end = self.end();
        self.wanted = ranges.filter(|range| range.end > end).collect();
    }

    fn capture_across(&mut self, end: i32) {
        if !self.wanted.is_empty() {
            self.capture_end = end;
        }
    }

    fn clear_capture(&mut self) {
        self.wanted.clear();
        self.copied.clear();
        self.capture_end = 0;
    }

    /// The rows as they were when only those up to `range.end` had come and `range` was kept.
    fn captured(&self, range: Range<i32>) -> Result<Self> {
        let (_, rows) = self
            .copied
            .iter()
            .find(|(copied, _)| *copied == range)
            .ok_or_else(|| Error::Msg(format!("qwen4: rows {range:?} were not captured")))?;
        Ok(Self {
            start: range.start,
            rows: rows.clone(),
            ..Self::default()
        })
    }

    fn push_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend(&self.rows);
        out.extend(self.copied.iter().filter_map(|(_, rows)| rows.as_ref()));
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

    pub(super) fn is_dense_dtype(&self, dtype: Dtype) -> bool {
        matches!(&self.projection, Projection::Dense { weight, .. } if weight.dtype() == dtype)
    }

    /// The index queries and keys of an attention layer's input, for [`attend`](Self::attend).
    pub(super) fn project(&self, x: &Array) -> Result<Array> {
        forward(&self.projection, x)
    }

    /// Attention of `queries` `[1, H, S, hd]` over the cached `keys` and `values`
    /// `[1, kv, offset + S, hd]`, each query over the tokens it selects. `projected` is
    /// [`project`](Self::project) of the same sequence and (`cos`, `sin`) its rotary tables.
    ///
    /// While the complete groups fit the budget this is ordinary causal attention and runs as such.
    /// Past that, each query gathers its own `budget * group + tail` keys, which needs no mask and
    /// costs the same at any context length. Only the scores grow with it: four bytes per index
    /// head and group, so 13 MB for a tile of 32 queries at 100,000 tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self,
        projected: &Array,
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
        let parts = split_sections(projected, &[self.heads * self.head_dim], 2)?;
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
                unevaluated += rows.len();
                #[cfg(test)]
                tests::held::add(rows.len());
                if unevaluated + SPARSE_TILE > SPARSE_EVAL_QUERIES
                    && !mlx_layers::is_composable_mode()
                {
                    MlxExecPolicy::new().materialize_all(outputs.iter())?;
                    #[cfg(test)]
                    tests::held::evaluated();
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

    /// Stateless differentiable Qwen4 sparse attention for full-sequence training (`offset = 0`).
    ///
    /// The indexer projection and group selection indices are explicitly detached (`stop_gradient`)
    /// so sparse selection is frozen while gradients flow cleanly through selected sparse groups
    /// (`queries`, gathered `keys`, and gathered `values`) via `mlx_layers::attention::AttentionOp`.
    pub(super) fn attend_differentiable(
        &self,
        x: &Array,
        queries: &Array,
        keys: &Array,
        values: &Array,
        (cos, sin): (&Array, &Array),
        scale: f32,
    ) -> Result<Array> {
        let batch = queries.shape()[0];
        if batch == 1 {
            return self.attend_differentiable_single(x, queries, keys, values, (cos, sin), scale);
        }
        let xs = per_sequence(x)?;
        let qs = per_sequence(queries)?;
        let ks = per_sequence(keys)?;
        let vs = per_sequence(values)?;
        let mut outs = Vec::with_capacity(batch as usize);
        for i in 0..batch as usize {
            outs.push(self.attend_differentiable_single(
                &xs[i],
                &qs[i],
                &ks[i],
                &vs[i],
                (cos, sin),
                scale,
            )?);
        }
        join(outs, 0)
    }

    fn attend_differentiable_single(
        &self,
        x: &Array,
        queries: &Array,
        keys: &Array,
        values: &Array,
        (cos, sin): (&Array, &Array),
        scale: f32,
    ) -> Result<Array> {
        let s = queries.shape()[2];
        let dense = ((self.budget + 1) * self.group - 1).clamp(0, s);
        let attend_dense = |rows: i32| -> Result<Array> {
            let (q, k, v) = if rows == s {
                (queries.clone(), keys.clone(), values.clone())
            } else {
                (
                    queries.try_index((.., .., ..rows, ..))?,
                    keys.try_index((.., .., ..rows, ..))?,
                    values.try_index((.., .., ..rows, ..))?,
                )
            };
            sdpa(&q, &k, &v, scale, AttnMask::Causal)
        };
        if dense == s {
            return attend_dense(s);
        }

        // Freeze the sparse-attention indexer and group selection completely.
        let x_frozen = mlx_rs::stop_gradient(x)?;
        let projected = self.project(&x_frozen)?;
        let parts = split_sections(&projected, &[self.heads * self.head_dim], 2)?;

        let complete = s / self.group;
        if complete <= 0 {
            return attend_dense(s);
        }
        let key_rows = concatenate_axis(
            &[
                &parts[1],
                &cos.as_dtype(parts[1].dtype())?,
                &sin.as_dtype(parts[1].dtype())?,
            ],
            2,
        )?;
        let group_rows = key_rows
            .try_index((.., ..complete * self.group, ..))?
            .reshape(&[1, complete, self.group, -1])?;
        let rotary = cos.shape()[2];
        let gparts = split_sections(&group_rows, &[self.head_dim, self.head_dim + rotary], 3)?;
        let mean = mean_axis(&gparts[0].as_dtype(Dtype::Float32)?, 2, true)?;
        let group_key =
            self.precision
                .norm(&mean.as_dtype(parts[1].dtype())?, &self.key_norm, self.eps)?;
        let first = |table: &Array| table.try_index((.., .., 0, ..));
        let groups = apply_rope(&group_key, &first(&gparts[1])?, &first(&gparts[2])?, false)?
            .reshape(&[1, complete, self.head_dim])?
            .as_dtype(Dtype::Float32)?;

        let index_queries = self.precision.norm(
            &parts[0].reshape(&[1, s, self.heads, self.head_dim])?,
            &self.query_norm,
            self.eps,
        )?;
        let index_queries = apply_rope(&index_queries, cos, sin, false)?;

        let mut outputs = Vec::new();
        let mut order = Vec::with_capacity((s - dense) as usize);
        if dense > 0 {
            outputs.push(attend_dense(dense)?);
        }
        for tail in 0..self.group {
            let rows: Vec<i32> = (dense..s)
                .filter(|row| (row + 1) % self.group == tail)
                .collect();
            for rows in rows.chunks(SPARSE_TILE) {
                let selected =
                    mlx_rs::stop_gradient(&self.select(&index_queries, &groups, rows, 0, tail)?)?;
                outputs.push(attend_selected(
                    queries, keys, values, &selected, rows, scale,
                )?);
                order.extend_from_slice(rows);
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

    /// Ask the next forwards for what [`at`](Self::at) needs at each of `positions`.
    pub(super) fn capture(&mut self, positions: &[i32]) {
        let group = self.group;
        self.tail
            .capture(positions.iter().map(|&p| p / group * group..p));
    }

    pub(super) fn capture_across(&mut self, end: i32) {
        self.tail.capture_across(end);
    }

    pub(super) fn clear_capture(&mut self) {
        self.tail.clear_capture();
    }

    /// The state after the first `len` tokens, which [`capture`](Self::capture) asked for.
    pub(super) fn at(&self, len: i32) -> Result<Self> {
        let groups = len / self.group;
        Ok(Self {
            group: self.group,
            groups: self.groups.prefix(groups)?,
            tail: self.tail.captured(groups * self.group..len)?,
        })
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
        out.extend(&self.groups.keys);
        self.tail.push_arrays(out);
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
    /// The first `len` keys in a buffer of their own.
    fn prefix(&self, len: i32) -> Result<Self> {
        let keys = match &self.keys {
            Some(keys) if len > 0 => {
                Some(keys.take_axis(Array::arange::<_, i32>(0, len, None)?, 1)?)
            }
            _ => None,
        };
        Ok(Self { keys, len })
    }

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

/// An upper bound of the bytes a cache holds for `tokens` positions beside its KV and recurrent
/// states ([`StreamState`], [`IndexState`]), at `element` bytes an element, when a rollback may
/// return `keep` positions. `head`: with the MTP head's index.
pub(super) fn state_bytes(
    cfg: &Qwen35Config,
    qwen4: &Qwen4Moe,
    element: u64,
    tokens: usize,
    keep: usize,
    head: bool,
) -> Option<u64> {
    let (index, ngram) = (qwen4.sparse_attention, &qwen4.ngram);
    let block = GROUP_BLOCK as usize;
    let groups = (tokens / index.group_size).checked_next_multiple_of(block)?;
    // A token's row of the tail is its key and the `cos` and `sin` it was rotated by.
    let tail = index.group_size.checked_add(keep)?;
    let tail = tail.checked_mul(index.head_dim + 2 * cfg.rotary_dim() as usize)?;
    let layer = groups.checked_mul(index.head_dim)?.checked_add(tail)?;
    let layers = (0..cfg.num_layers).filter(|&i| !cfg.is_linear(i)).count() + usize::from(head);
    let rows = ((ngram.conv_kernel - 1) * ngram.ngram_size).checked_add(keep)?;
    let lookups = (ngram.layers.len() * cfg.stream_width()).checked_mul(rows)?;
    let elements = layers.checked_mul(layer)?.checked_add(lookups)?;
    let ids = tokens.checked_mul(std::mem::size_of::<u32>())?;
    u64::try_from(elements)
        .ok()?
        .checked_mul(element)?
        .checked_add(ids as u64)
}

/// What the MTP head has in place of a Qwen3.5 head's `fc` and final norm (the reference's
/// `MtpLayerHC`): the next token's embedding is added to each of the target's streams, and the
/// layer's streams are mixed for the LM head. The layer itself is an attention layer with its own
/// index and no lookup.
#[derive(Debug)]
pub(super) struct Head {
    embedding: Projection,
    hidden: Projection,
    embedding_norm: Array,
    hidden_norm: Array,
    pub(super) mixer: StreamMixer,
    precision: PrecisionProfile,
}

impl Head {
    pub(super) fn load(
        w: &Weights,
        streams: ResidualStreams,
        precision: PrecisionProfile,
        projection: &dyn Fn(String) -> Result<Projection>,
    ) -> Result<Self> {
        Ok(Self {
            embedding: projection("mtp.fc_embedding.weight".into())?,
            hidden: projection("mtp.fc_hidden.weight".into())?,
            embedding_norm: norm_weight(w, "mtp.pre_fc_norm_embedding", precision)?,
            hidden_norm: norm_weight(w, "mtp.pre_fc_norm_hidden", precision)?,
            mixer: StreamMixer::load(w, "mtp.hyper_connection_mixer", streams, false, precision)?,
            precision,
        })
    }

    pub(super) fn push_arrays(&self, out: &mut Vec<Array>) {
        self.embedding.push_arrays(out);
        self.hidden.push_arrays(out);
        out.extend([self.embedding_norm.clone(), self.hidden_norm.clone()]);
        self.mixer.push_arrays(out);
    }

    /// The layer's input streams for the tokens `embeds` `[B, S, hidden]`, each the one after the
    /// token its row of `streams` `[B, S, count * hidden]` belongs to.
    pub(super) fn fuse(&self, embeds: &Array, streams: &Array, eps: f32) -> Result<Array> {
        let embeds = self.precision.norm(embeds, &self.embedding_norm, eps)?;
        let embeds = self.embedding.forward(&embeds)?.expand_dims(-2)?;
        let rows = stream_norm(streams, &self.hidden_norm, self.mixer.streams, eps)?;
        let rows = self.hidden.forward(&rows)?;
        Ok(add(&rows, &embeds)?.reshape(streams.shape())?)
    }
}

#[cfg(test)]
pub(crate) mod tests;
