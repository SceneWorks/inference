//! What a Qwen4 (`qwen4_moe`) decoder adds to the Qwen3.5 hybrid: residual streams mixed around
//! every block ([`GatedResidual`]), an n-gram lookup added in front of one layer ([`Lookup`]), and
//! an index that picks the tokens each attention query reads ([`GroupIndex`]), with the per-request
//! state the last two keep ([`State`]).
//!
//! The streams travel between layers as one `[B, S, count · hidden]` tensor. Norms, reductions and
//! index scores run in f32 whatever the compute dtype is, as the reference's do.

use std::cell::Cell;
use std::path::Path;

use candle_core::D;
use core_llm::qwen4::{NgramHasher, NgramTable, RowBlocks, SparseAttention};

use super::*;
use crate::decode::step_profile::part;
use crate::primitives::attention::{EAGER_ATTN_QUERY_CHUNK_SIZE, MASK_NEG};
use crate::primitives::nn::{sigmoid_round_once, silu_round_once};

mod fixed;

pub(super) use fixed::{Fixed, Size, Visible};

/// Positions a prompt is run through the decoder in at a time. The streams are `count` times as
/// wide as the hidden state, so a long prompt run in one pass would hold them for all of it.
pub(crate) const PREFILL_CHUNK: usize = 4096;

/// [`PREFILL_CHUNK`] for a request short of memory ([`SmallPieces`]). In a published model a piece of
/// 4,096 tokens works with 1.8 GB, and one of 1,024 with a quarter of that.
pub(crate) const SMALL_PREFILL_CHUNK: usize = 1024;

/// The most vision attention scores an encoder computes at once under [`SmallPieces`]: 50 MB of
/// them where `CONSTRAINED_ATTN_SCORES_BUDGET` is 800 MB.
pub(crate) const SMALL_ATTN_SCORES: usize = 4 * 1024 * 1024;

thread_local! {
    static SMALL_PIECES: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static SMALL_CHUNK_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
    #[cfg(test)]
    static SMALL_ATTN_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// While it lives, this thread prices and runs a prompt and its images in smaller pieces than usual:
/// slower, with the same result, for a request that does not fit otherwise.
pub(crate) struct SmallPieces {
    before: bool,
    #[cfg(test)]
    before_chunk: Option<usize>,
    #[cfg(test)]
    before_attn: Option<usize>,
}

impl SmallPieces {
    pub(crate) fn begin() -> Self {
        Self {
            before: SMALL_PIECES.replace(true),
            #[cfg(test)]
            before_chunk: SMALL_CHUNK_OVERRIDE.replace(None),
            #[cfg(test)]
            before_attn: SMALL_ATTN_OVERRIDE.replace(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn begin_with_chunk(chunk: usize) -> Self {
        Self {
            before: SMALL_PIECES.replace(true),
            before_chunk: SMALL_CHUNK_OVERRIDE.replace(Some(chunk.max(1))),
            before_attn: SMALL_ATTN_OVERRIDE.replace(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn begin_with_limits(chunk: Option<usize>, attn_scores: Option<usize>) -> Self {
        Self {
            before: SMALL_PIECES.replace(true),
            before_chunk: SMALL_CHUNK_OVERRIDE.replace(chunk.map(|c| c.max(1))),
            before_attn: SMALL_ATTN_OVERRIDE.replace(attn_scores.map(|s| s.max(1))),
        }
    }

    pub(crate) fn active() -> bool {
        SMALL_PIECES.get()
    }

    pub(crate) fn attn_scores_cap(default_scores: usize) -> usize {
        if !Self::active() {
            return default_scores;
        }
        #[cfg(test)]
        if let Some(cap) = SMALL_ATTN_OVERRIDE.get() {
            return default_scores.min(cap);
        }
        default_scores.min(SMALL_ATTN_SCORES)
    }
}

impl Drop for SmallPieces {
    fn drop(&mut self) {
        SMALL_PIECES.set(self.before);
        #[cfg(test)]
        {
            SMALL_CHUNK_OVERRIDE.set(self.before_chunk);
            SMALL_ATTN_OVERRIDE.set(self.before_attn);
        }
    }
}

/// Positions of a prompt that are in the decoder at a time on this thread.
pub(crate) fn prefill_chunk() -> usize {
    if SmallPieces::active() {
        #[cfg(test)]
        if let Some(chunk) = SMALL_CHUNK_OVERRIDE.get() {
            return chunk;
        }
        SMALL_PREFILL_CHUNK
    } else {
        PREFILL_CHUNK
    }
}

/// Active [`SmallPieces`] prefill chunk size, or `None` when [`SmallPieces`] is inactive.
pub(crate) fn small_prefill_chunk() -> Option<usize> {
    SmallPieces::active().then(prefill_chunk)
}

/// An upper bound of the device bytes a request allocates when its prompt is `prompt` tokens and it
/// reaches `positions` positions, drafts included, `keep` of which a step may take back: what it
/// keeps between steps, and the most it works with at a time. `recurrent` is what its linear layers
/// hold, `head` whether the MTP head drafts, and `experts` the most the routed experts allocate for
/// a forward of that many rows. `None` on overflow.
///
/// A prompt is in the decoder one [`prefill_chunk`] at a time, and one tile of
/// [`EAGER_ATTN_QUERY_CHUNK_SIZE`] queries of one attention layer holds scores at a time, so no
/// term grows faster than the context.
pub(crate) fn request_bytes(
    cfg: &Qwen35Config,
    qwen4: &Qwen4Moe,
    dtype: DType,
    [prompt, positions, keep]: [usize; 3],
    recurrent: u64,
    head: bool,
    experts: impl Fn(usize) -> u64,
) -> Option<[u64; 2]> {
    let dim = |n: i32| n.max(0) as u64;
    let (element, wide) = (dtype.size_in_bytes() as u64, 4);
    let (hidden, heads) = (dim(cfg.hidden_size), dim(cfg.num_heads));
    let index = qwen4.sparse_attention;
    let attention_layers = (0..cfg.num_layers).filter(|&i| !cfg.is_linear(i)).count();
    let context = positions as u64;
    let groups = context / index.group_size as u64;

    // Kept between steps. The head has an attention layer of its own with its index, and while the
    // drafts are verified both as it was before them and as they left it.
    let layer_kv = context
        .checked_mul(dim(cfg.num_kv_heads).checked_mul(dim(cfg.head_dim))?)?
        .checked_mul(2 * element)?;
    let heads_kept = if head { 2 } else { 0 };
    let head_index = index_bytes(qwen4, cfg, dtype, positions, 0).checked_mul(heads_kept)?;
    let kept = layer_kv
        .checked_mul(attention_layers as u64 + heads_kept)?
        .checked_add(head_index)?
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
    let rows = prompt.max(keep).min(prefill_chunk());
    let piece = (rows as u64)
        .checked_mul(qwen4.residual_streams.count as u64 * 8 * hidden * wide)?
        .checked_add(experts(rows))?;

    // The whole prompt: a multimodal one's embeddings before and after the vision rows are put in,
    // and the final rows of every piece, then joined. The head is warmed from the streams of every
    // row, which are joined as well, or copied behind the row a reused prefix ended with. And the
    // logits a step returns.
    let streams = if head {
        2 * qwen4.residual_streams.count as u64
    } else {
        0
    };
    let whole = (prompt as u64)
        .checked_mul((4 + streams) * hidden * element)?
        .checked_add((keep as u64 + 1).checked_mul(2 * wide * dim(cfg.vocab_size))?)?;

    // One linear layer's recurrence holds, beside the cache, five f32 states at a time: the one it
    // starts from, that one transposed and decayed, the update and their sum
    // (`gated_delta::chunked`; a single token's step holds four).
    let recurrence = 5
        * dim(cfg.linear_num_value_heads)
        * dim(cfg.linear_value_head_dim)
        * dim(cfg.linear_key_head_dim)
        * wide;

    // One more layer's K and V, because a layer either copies them out of the cache to multiply by
    // them, or holds the old ones while its cache grows.
    let working = layer_kv
        .checked_add(recurrence)?
        .checked_add(tile)?
        .checked_add(piece)?
        .checked_add(whole)?;
    Some([kept, working])
}

pub(super) fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("Qwen4: {what} is not supported"))
}

/// An RMS norm's multiplier: the checkpoint stores it less one.
fn norm_weight_on(w: &Weights, key: String, shape: &[usize], device: &Device) -> Result<Tensor> {
    Ok(dense_weight(w, &key, DType::F32)?
        .to_device(device)?
        .affine(1.0, 1.0)?
        .reshape(shape)?)
}

fn dense_linear_on(w: &Weights, key: &str, dtype: DType, device: &Device) -> Result<Projection> {
    let t = dense_weight(w, key, dtype)?.to_device(device)?;
    Projection::load_as(t, None, None)
}

/// One tensor per sequence joined into a batch.
fn cat_rows(mut rows: Vec<Tensor>) -> Result<Tensor> {
    match rows.len() {
        1 => Ok(rows.remove(0)),
        _ => Ok(Tensor::cat(&rows, 0)?),
    }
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
        Self::load_on(w, prefix, cfg, count, dtype, injects, w.device())
    }

    pub(super) fn load_on(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen35Config,
        count: usize,
        dtype: DType,
        injects: bool,
        device: &Device,
    ) -> Result<Self> {
        let linear = |name: &str| {
            let key = format!("{prefix}.{name}.weight");
            if device.same_device(w.device()) {
                w.linear(&key, dtype, None)
            } else {
                dense_linear_on(w, &key, dtype, device)
            }
        };
        Ok(Self {
            norm: norm_weight_on(
                w,
                format!("{prefix}.hc_norm.weight"),
                &[count, cfg.hidden_size as usize],
                device,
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

    pub(super) fn collect_frozen_tensors(&self, out: &mut Vec<Tensor>) -> Result<()> {
        out.push(self.norm.clone());
        for p in [&self.down, &self.up].into_iter().chain(&self.inject) {
            match p {
                Projection::Dense(l) => {
                    out.push(l.weight().clone());
                    if let Some(b) = l.bias() {
                        out.push(b.clone());
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "Qwen4 training requires dense residual mixer projections, got {:?}",
                        other.kind()
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn ensure_dense_base_dtype(&self, allow_f32: bool) -> Result<()> {
        for (name, p) in [
            ("input_mix_weight_down", Some(&self.down)),
            ("input_mix_weight_up", Some(&self.up)),
            ("block_inject_weight", self.inject.as_ref()),
        ] {
            if let Some(p) = p {
                match p {
                    Projection::Dense(l) => {
                        let dt = l.weight().dtype();
                        if dt != DType::BF16 && !(allow_f32 && dt == DType::F32) {
                            return Err(Error::Unsupported(format!(
                                "native LoRA training requires dense BF16 base weights; Qwen4 residual `{name}` has dtype {dt:?}"
                            )));
                        }
                    }
                    other => {
                        return Err(Error::Unsupported(format!(
                            "native LoRA training requires dense base weights; Qwen4 residual `{name}` is {:?}",
                            other.kind()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// The streams' mix `[B, S, hidden]`, and the normalized streams it was made from.
    fn mix_normed(&self, streams: &Tensor) -> Result<(Tensor, Tensor)> {
        let _timed = part("residual mix", streams.device());
        let normed = rms_norm(&split(streams, self.count)?, &self.norm, self.eps)?;
        let flat = normed.reshape(streams.shape())?;
        let gate = stream_gate(&self.down.forward(&flat)?, self.count)?;
        let gate = self.up.forward(&gate)?.reshape(normed.shape())?;
        Ok((stream_mix(&gate, &normed)?, flat))
    }

    /// The mix after the last layer, which feeds the LM head directly.
    pub(super) fn mix(&self, streams: &Tensor) -> Result<Tensor> {
        Ok(self.mix_normed(streams)?.0)
    }

    /// Compute the block input `mixed` and write-back `inject` weights before running a block
    /// (shared by single-device [`around`](Self::around) and TP=2 layer execution).
    pub(super) fn prepare_around(&self, streams: &Tensor) -> Result<(Tensor, Tensor)> {
        let (mixed, normed) = self.mix_normed(streams)?;
        let inject = self
            .inject
            .as_ref()
            .ok_or_else(|| Error::Msg("Qwen4: the final mix has no block to run".into()))?;
        let timed = part("residual write-back", streams.device());
        let inject = inject.forward(&normed)?;
        drop(normed);
        drop(timed);
        Ok((mixed, inject))
    }

    /// Inject a completed (and, under TP=2, all-reduced) block output back into every stream.
    pub(super) fn finish_around(
        &self,
        streams: &Tensor,
        out: &Tensor,
        inject: &Tensor,
    ) -> Result<Tensor> {
        let _timed = part("residual write-back", streams.device());
        stream_inject(streams, out, inject)
    }

    /// Run `block` on the streams' mix and add its output back to every stream.
    fn around(
        &self,
        streams: &Tensor,
        block: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (mixed, inject) = self.prepare_around(streams)?;
        let out = block(&mixed)?;
        self.finish_around(streams, &out, &inject)
    }
}

/// `silu(x / count)`, one launch on CUDA.
fn stream_gate(x: &Tensor, count: usize) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(out) = fused::attempt(&[x], || {
        candle_quant_kernels::fused_decode::stream_gate(x, count)
    }) {
        return out;
    }
    #[cfg(not(feature = "cuda"))]
    fused::note_not_attempted();
    stream_gate_reference(x, count)
}

fn stream_gate_reference(x: &Tensor, count: usize) -> Result<Tensor> {
    silu_round_once(&(x / count as f64)?)
}

/// The streams `normed` `[B, S, count, hidden]`, each times the sigmoid of its `gate`, averaged to
/// `[B, S, hidden]` in f32: one launch on CUDA.
fn stream_mix(gate: &Tensor, normed: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(out) = fused::attempt(&[gate, normed], || {
        candle_quant_kernels::fused_decode::stream_mix(gate, normed)
    }) {
        return out;
    }
    #[cfg(not(feature = "cuda"))]
    fused::note_not_attempted();
    stream_mix_reference(gate, normed)
}

fn stream_mix_reference(gate: &Tensor, normed: &Tensor) -> Result<Tensor> {
    Ok((sigmoid_round_once(gate)? * normed)?
        .to_dtype(DType::F32)?
        .mean(2)?
        .to_dtype(normed.dtype())?)
}

/// `streams` `[B, S, count · hidden]` plus `block` `[B, S, hidden]` times each stream's own factor,
/// which comes from `inject` `[B, S, count]`: one launch on CUDA.
fn stream_inject(streams: &Tensor, block: &Tensor, inject: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(out) = fused::attempt(&[streams, block, inject], || {
        candle_quant_kernels::fused_decode::stream_inject(streams, block, inject)
    }) {
        return out;
    }
    #[cfg(not(feature = "cuda"))]
    fused::note_not_attempted();
    stream_inject_reference(streams, block, inject)
}

fn stream_inject_reference(streams: &Tensor, block: &Tensor, inject: &Tensor) -> Result<Tensor> {
    let count = inject.dim(D::Minus1)?;
    let injection = (sigmoid_round_once(&(inject / count as f64)?)? * 2.0)?;
    let out = block
        .unsqueeze(2)?
        .broadcast_mul(&injection.unsqueeze(D::Minus1)?)?;
    Ok((streams + out.reshape(streams.shape())?)?)
}

/// The part of a decoder layer that a Qwen3.5 layer does not have.
pub(super) struct LayerStreams {
    pub(super) attention: GatedResidual,
    pub(super) mlp: GatedResidual,
    pub(super) lookup: Option<Lookup>,
    /// On attention layers only.
    pub(super) index: Option<GroupIndex>,
}

impl LayerStreams {
    /// `lookup`: the layer reads the n-gram table. `attends`: its mixer is an attention, not a
    /// Gated DeltaNet.
    pub(super) fn load(
        w: &Weights,
        layer: &str,
        lookup: bool,
        attends: bool,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
    ) -> Result<Self> {
        Self::load_on(w, layer, lookup, attends, cfg, qwen4, dtype, w.device())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_on(
        w: &Weights,
        layer: &str,
        lookup: bool,
        attends: bool,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let count = qwen4.residual_streams.count;
        let residual = |name: &str| {
            GatedResidual::load_on(
                w,
                &format!("{layer}.{name}"),
                cfg,
                count,
                dtype,
                true,
                device,
            )
        };
        Ok(Self {
            attention: residual("attn_hyper_connection")?,
            mlp: residual("mlp_hyper_connection")?,
            lookup: lookup
                .then(|| Lookup::load_on(w, &format!("{layer}.ple"), cfg, qwen4, dtype, device))
                .transpose()?,
            index: attends
                .then(|| {
                    let prefix = format!("{layer}.self_attn.indexer");
                    GroupIndex::load_on(w, &prefix, cfg, qwen4.sparse_attention, dtype, device)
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

    pub(super) fn collect_frozen_tensors(&self, out: &mut Vec<Tensor>) -> Result<()> {
        self.attention.collect_frozen_tensors(out)?;
        self.mlp.collect_frozen_tensors(out)?;
        if let Some(lookup) = &self.lookup {
            lookup.collect_frozen_tensors(out)?;
        }
        if let Some(index) = &self.index {
            index.collect_frozen_tensors(out)?;
        }
        Ok(())
    }

    pub(super) fn ensure_dense_base_dtype(&self, allow_f32: bool) -> Result<()> {
        self.attention.ensure_dense_base_dtype(allow_f32)?;
        self.mlp.ensure_dense_base_dtype(allow_f32)?;
        if let Some(lookup) = &self.lookup {
            lookup.ensure_dense_base_dtype(allow_f32)?;
        }
        if let Some(index) = &self.index {
            index.ensure_dense_base_dtype(allow_f32)?;
        }
        Ok(())
    }

    /// One decoder layer over the streams: `lookup` if the layer has one, then `mixer` and `mlp`,
    /// each between a mix and a write-back.
    pub(super) fn forward(
        &self,
        streams: &Tensor,
        lookup: impl FnOnce(&Lookup, &Tensor) -> Result<Tensor>,
        mixer: impl FnOnce(&Tensor) -> Result<Tensor>,
        mlp: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let streams = match &self.lookup {
            None => streams.clone(),
            Some(layer) => (streams + lookup(layer, streams)?)?,
        };
        let streams = self.attention.around(&streams, mixer)?;
        self.mlp.around(&streams, mlp)
    }
}

/// The n-gram lookup added to every stream (the reference's `PLELayer`): the table rows gated by
/// how well they match each stream, plus a dilated causal convolution over the gated rows.
pub(super) struct Lookup {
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
    fn load_on(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let count = qwen4.residual_streams.count;
        let hidden = cfg.hidden_size as usize;
        let taps = qwen4.ngram.conv_kernel;
        let key = |name: &str| format!("{prefix}.{name}.weight");
        let norm = |name: &str| norm_weight_on(w, key(name), &[count, hidden], device);
        let conv = dense_weight(w, &key("conv1d"), DType::F32)?
            .to_device(device)?
            .reshape((count * hidden, taps))?;
        let linear = |name: &str| {
            let k = key(name);
            if device.same_device(w.device()) {
                w.linear(&k, dtype, None)
            } else {
                dense_linear_on(w, &k, dtype, device)
            }
        };
        Ok(Self {
            key: linear("key_proj")?,
            value: linear("value_proj")?,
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

    fn collect_frozen_tensors(&self, out: &mut Vec<Tensor>) -> Result<()> {
        for p in [&self.key, &self.value] {
            match p {
                Projection::Dense(l) => {
                    out.push(l.weight().clone());
                    if let Some(b) = l.bias() {
                        out.push(b.clone());
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "Qwen4 training requires dense lookup projections, got {:?}",
                        other.kind()
                    )));
                }
            }
        }
        for t in [&self.norm_key, &self.norm_query, &self.norm_conv]
            .into_iter()
            .chain(&self.conv)
        {
            out.push(t.clone());
        }
        Ok(())
    }

    fn ensure_dense_base_dtype(&self, allow_f32: bool) -> Result<()> {
        for (name, p) in [("ple.key_proj", &self.key), ("ple.value_proj", &self.value)] {
            match p {
                Projection::Dense(l) => {
                    let dt = l.weight().dtype();
                    if dt != DType::BF16 && !(allow_f32 && dt == DType::F32) {
                        return Err(Error::Unsupported(format!(
                            "native LoRA training requires dense BF16 base weights; Qwen4 `{name}` has dtype {dt:?}"
                        )));
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "native LoRA training requires dense base weights; Qwen4 `{name}` is {:?}",
                        other.kind()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Differentiable full-sequence forward from position 0 (no prior conv tail) using frozen
    /// pre-fetched table rows `[B, S, embed_dim]`.
    pub(super) fn forward_full(&self, streams: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let (gated, input) = self.gated(streams, rows)?;
        let window = input
            .to_dtype(DType::F32)?
            .pad_with_zeros(1, self.reach(), 0)?;
        self.convolve(&gated, &window)
    }

    /// Convolution inputs before a token that its output reads.
    fn reach(&self) -> usize {
        (self.conv.len() - 1) * self.dilation
    }

    /// One forward of the step whose table rows and convolution inputs, one per row of the batch,
    /// are next in `step`.
    pub(super) fn forward(&self, streams: &Tensor, step: &mut Step<'_>) -> Result<Tensor> {
        let _timed = part("n-gram lookup layer", streams.device());
        let (rows, mut tails) = step
            .rows
            .next()
            .ok_or_else(|| Error::Msg("Qwen4: a lookup layer has no table rows".into()))?;
        let (gated, input) = self.gated(streams, &rows)?;
        let (s, reach) = (streams.dim(1)?, self.reach());
        let windows = tails
            .iter_mut()
            .enumerate()
            .map(|(i, tail)| {
                let at = tail.end();
                let seen = tail.extend(&input.narrow(0, i, 1)?)?;
                // Before the first token the convolution reads zeros.
                let before = at.min(reach);
                let window = seen
                    .narrow(1, seen.dim(1)? - s - before, s + before)?
                    .to_dtype(DType::F32)?
                    .pad_with_zeros(1, reach - before, 0)?;
                tail.keep_from(&seen, (at + s).saturating_sub(reach + step.keep))?;
                Ok(window)
            })
            .collect::<Result<Vec<_>>>()?;
        self.convolve(&gated, &cat_rows(windows)?)
    }

    /// The table rows gated by how well they match each stream, and what the convolution reads of
    /// them, both `[B, S, count · hidden]`.
    fn gated(&self, streams: &Tensor, rows: &Tensor) -> Result<(Tensor, Tensor)> {
        let dtype = streams.dtype();
        let (b, s, width) = streams.dims3()?;
        let hidden = width / self.count;
        let norm = |x: &Tensor, weight: &Tensor| rms_norm(&split(x, self.count)?, weight, self.eps);
        let key = norm(&self.key.forward(rows)?, &self.norm_key)?;
        let query = norm(streams, &self.norm_query)?;
        let gate = ((key * query)?
            .to_dtype(DType::F32)?
            .sum_keepdim(D::Minus1)?
            .to_dtype(dtype)?
            / (hidden as f64).sqrt())?;
        let gate = (gate.abs()?.maximum(1e-6)?.sqrt()? * gate.sign()?)?;
        let value = self.value.forward(rows)?.unsqueeze(2)?;
        let gated = sigmoid_round_once(&gate)?
            .broadcast_mul(&value)?
            .reshape((b, s, width))?;
        let input = norm(&gated, &self.norm_conv)?.reshape((b, s, width))?;
        Ok((gated, input))
    }

    /// `gated` plus the convolution of its inputs, whose f32 `window` starts [`reach`](Self::reach)
    /// tokens before it.
    fn convolve(&self, gated: &Tensor, window: &Tensor) -> Result<Tensor> {
        let s = gated.dim(1)?;
        let mut out = window.narrow(1, 0, s)?.broadcast_mul(&self.conv[0])?;
        for (tap, weight) in self.conv.iter().enumerate().skip(1) {
            let term = window
                .narrow(1, tap * self.dilation, s)?
                .broadcast_mul(weight)?;
            out = (out + term)?;
        }
        Ok((gated + silu_round_once(&out.to_dtype(gated.dtype())?)?)?)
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
    fn load_on(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen35Config,
        sparse: SparseAttention,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let norm = |name: &str| {
            norm_weight_on(
                w,
                format!("{prefix}.{name}.weight"),
                &[sparse.head_dim],
                device,
            )
        };
        let qk_key = format!("{prefix}.index_qk_proj.weight");
        let qk = if device.same_device(w.device()) {
            w.linear(&qk_key, dtype, None)?
        } else {
            dense_linear_on(w, &qk_key, dtype, device)?
        };
        Ok(Self {
            qk,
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

    fn collect_frozen_tensors(&self, out: &mut Vec<Tensor>) -> Result<()> {
        match &self.qk {
            Projection::Dense(l) => {
                out.push(l.weight().clone());
                if let Some(b) = l.bias() {
                    out.push(b.clone());
                }
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "Qwen4 training requires dense indexer projection, got {:?}",
                    other.kind()
                )));
            }
        }
        out.push(self.q_norm.clone());
        out.push(self.k_norm.clone());
        Ok(())
    }

    fn ensure_dense_base_dtype(&self, allow_f32: bool) -> Result<()> {
        match &self.qk {
            Projection::Dense(l) => {
                let dt = l.weight().dtype();
                if dt != DType::BF16 && !(allow_f32 && dt == DType::F32) {
                    return Err(Error::Unsupported(format!(
                        "native LoRA training requires dense BF16 base weights; Qwen4 indexer has dtype {dt:?}"
                    )));
                }
                Ok(())
            }
            other => Err(Error::Unsupported(format!(
                "native LoRA training requires dense base weights; Qwen4 indexer is {:?}",
                other.kind()
            ))),
        }
    }

    /// Compute frozen sparse-attention selections for a full `[B, S, hidden]` sequence starting
    /// at position 0 (all indexer ops run on detached `x` so selection indices stay frozen).
    pub(super) fn select_full(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Vec<Option<Selection>>> {
        let (b, _, _) = x.dims3()?;
        let mut owned: Vec<IndexState> = vec![IndexState::default(); b];
        let mut refs: Vec<&mut IndexState> = owned.iter_mut().collect();
        self.select(&x.detach(), cos, sin, &mut refs, 0)
    }

    /// Add the tokens of `x` (the attention layer's own input, with its RoPE tables) to `states`,
    /// one per sequence of the batch, and return what each sequence's tokens may read, or `None`
    /// when that is everything before them.
    pub(super) fn select(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        states: &mut [&mut IndexState],
        keep: usize,
    ) -> Result<Vec<Option<Selection>>> {
        let _timed = part("attention group index", x.device());
        let (_, s, _) = x.dims3()?;
        let qk = self.qk.forward(x)?;
        let keys = qk.narrow(D::Minus1, self.heads * self.head_dim, self.head_dim)?;
        states
            .iter_mut()
            .enumerate()
            .map(|(i, state)| {
                let (cos, sin) = (cos.narrow(0, i, 1)?, sin.narrow(0, i, 1)?);
                let first = state.recent.end();
                let keys = self.group_keys(&keys.narrow(0, i, 1)?, &cos, &sin, state, keep)?;
                let Some(keys) = keys.filter(|_| (first + s) / self.group > self.budget) else {
                    return Ok(None);
                };
                Ok(Some(Selection {
                    queries: self.queries(&qk.narrow(0, i, 1)?, &cos, &sin)?,
                    keys: keys.squeeze(0)?.to_dtype(DType::F32)?,
                    first,
                    group: self.group,
                    budget: self.budget,
                    dtype: x.dtype(),
                }))
            })
            .collect()
    }

    /// One sequence's f32 query heads `[S, heads, head_dim]`, from what [`Self::qk`] made of it.
    fn queries(&self, qk: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let queries = qk
            .narrow(D::Minus1, 0, self.heads * self.head_dim)?
            .reshape((1, qk.dim(1)?, self.heads, self.head_dim))?;
        Ok(
            rms_norm_rope(&queries, &self.q_norm, self.eps, cos, sin, false)?
                .squeeze(0)?
                .to_dtype(DType::F32)?,
        )
    }

    /// The groups' keys `[1, groups, head_dim]`, from the raw keys and RoPE tables of their tokens
    /// `[1, groups, group, head_dim + 2 · rotary]`. A group's key is rotated by its first token's
    /// position.
    fn key(&self, rows: &Tensor) -> Result<Tensor> {
        let d = self.head_dim;
        let rotary = (rows.dim(3)? - d) / 2;
        let key = rows
            .narrow(3, 0, d)?
            .to_dtype(DType::F32)?
            .mean_keepdim(2)?
            .to_dtype(rows.dtype())?;
        let table = |at: usize| -> Result<Tensor> {
            Ok(rows
                .narrow(2, 0, 1)?
                .narrow(3, at, rotary)?
                .squeeze(2)?
                .contiguous()?)
        };
        let (cos, sin) = (table(d)?, table(d + rotary)?);
        Ok(rms_norm_rope(&key, &self.k_norm, self.eps, &cos, &sin, false)?.squeeze(2)?)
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
        let have = state.groups()?;
        // A group's first token may be in an earlier forward.
        let rows = state
            .recent
            .extend(&Tensor::cat(&[raw, cos, sin], D::Minus1)?)?;
        let start = state.recent.start;
        let end = start + rows.dim(1)?;
        let complete = end / self.group;
        if complete > have {
            let groups = complete - have;
            let key = self.key(
                &rows
                    .narrow(1, have * self.group - start, groups * self.group)?
                    .reshape((1, groups, self.group, rows.dim(2)?))?,
            )?;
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
    /// Grouped-query attention of `q` `[1, H, S, D]` over the selected tokens of the cache. A step
    /// takes them out of it. Many queries would hold too many copies, so a prompt multiplies by the
    /// whole cache and masks the rest, no more than [`EAGER_ATTN_QUERY_CHUNK_SIZE`] queries at once.
    pub(super) fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        ordinals: &mut Ordinals,
    ) -> Result<Tensor> {
        let s = q.dim(2)?;
        if let Some(reads) = self.reads(ordinals)? {
            let (k, v) = (reads.of(k)?, reads.of(v)?);
            return reads.attend(q, &k, &v, scale);
        }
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

    /// What the queries read, if they are few enough to be a step.
    pub(super) fn reads(&self, ordinals: &mut Ordinals) -> Result<Option<Reads>> {
        let (n, device) = (self.queries.dim(0)?, self.queries.device());
        if n > MAX_DEVICE_STEP_TOKENS {
            return Ok(None);
        }
        let _timed = part("attention group selection", device);
        let bound = |of: &dyn Fn(usize) -> usize| {
            let bounds = (0..n).map(|row| of(row) as f32).collect();
            Tensor::from_vec(bounds, (n, 1), device)
        };
        let own = Own::new(
            &Tensor::arange(0f32, self.group as f32, device)?,
            &bound(&|row| self.complete(row) * self.group)?,
            &bound(&|row| self.first + row + 1)?,
        )?;
        let scores = self.scores(0, n)?;
        let order = ordinals.descending(scores.dim(1)?, device)?;
        Reads::new(&scores, self.budget, &order, &own, self.dtype).map(Some)
    }

    /// How many groups are complete at the `row`th query.
    fn complete(&self, row: usize) -> usize {
        (self.first + row + 1) / self.group
    }

    /// How well queries `at..at + n` match each group that is complete at the last of them, `-1`
    /// where it is not complete at the query itself.
    fn scores(&self, at: usize, n: usize) -> Result<Tensor> {
        let (shared, groups) = (self.complete(at), self.complete(at + n - 1));
        let scores = group_scores(
            &self.queries.narrow(0, at, n)?,
            &self.keys.narrow(0, 0, groups)?,
        )?;
        let late = groups - shared;
        if late == 0 {
            return Ok(scores);
        }
        let complete = (at..at + n)
            .flat_map(|row| (shared..groups).map(move |g| u8::from(g < self.complete(row))))
            .collect::<Vec<_>>();
        let tail = scores.narrow(1, shared, late)?;
        let tail = Tensor::from_vec(complete, (n, late), scores.device())?
            .where_cond(&tail, &tail.ones_like()?.neg()?)?;
        Ok(match shared {
            0 => tail,
            _ => Tensor::cat(&[&scores.narrow(1, 0, shared)?, &tail], 1)?,
        })
    }

    /// The additive mask `[1, 1, n, tokens]` of queries `at..at + n`.
    fn mask(&self, at: usize, n: usize, ordinals: &mut Ordinals) -> Result<Tensor> {
        let device = self.queries.device();
        let _timed = part("attention group selection", device);
        let position = |row: usize| self.first + at + row;
        let complete = |row: usize| self.complete(at + row);
        let (shared, groups) = (complete(0), complete(n - 1));
        let tokens = position(n - 1) + 1;

        // Groups `shared..groups` complete inside this tile, so only its later queries may read
        // them, and the earlier ones read those tokens up to their own directly.
        let late = groups - shared;
        let selected = if groups == 0 {
            None
        } else {
            let order = ordinals.descending(groups, device)?;
            Some(select_groups(&self.scores(at, n)?, self.budget, &order)?)
        };

        // `1` where a query reads a token: first the tokens of the groups every query may select,
        // then the block that holds an unfinished group for at least one query.
        let mut reads = Vec::with_capacity(2);
        let head = shared * self.group;
        if let Some(selected) = selected.as_ref().filter(|_| shared > 0) {
            reads.push(spread(&selected.narrow(1, 0, shared)?, self.group)?);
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
                let late = spread(&selected.narrow(1, shared, late)?, self.group)?;
                block = (block + late.pad_with_zeros(1, 0, tokens - groups * self.group)?)?;
            }
            reads.push(block);
        }
        additive_mask(&Tensor::cat(&reads, 1)?, self.dtype)
    }
}

/// The tokens after the last complete group that each query of a step reads, up to its own.
pub(super) struct Own {
    /// `[group]`: `0, 1, 2, …`
    offsets: Tensor,
    /// `[n, group]`: the tokens from the first one on, and `1` for those that are read.
    tokens: Tensor,
    read: Tensor,
}

impl Own {
    /// The tokens `from..to`, both `[n, 1]`.
    fn new(offsets: &Tensor, from: &Tensor, to: &Tensor) -> Result<Self> {
        let tokens = from.broadcast_add(offsets)?;
        Ok(Self {
            offsets: offsets.clone(),
            read: tokens.broadcast_lt(to)?.to_dtype(DType::F32)?,
            tokens,
        })
    }
}

/// The tokens each query of a step reads, as many for every query wherever it is: those of `budget`
/// groups and its own.
pub(super) struct Reads {
    /// `[n · tokens]`: their positions, `0` in the places a query has no token for.
    positions: Tensor,
    /// `[n, tokens]`: additive, against those places.
    mask: Tensor,
}

impl Reads {
    /// The tokens of the `budget` best of more groups by `scores` ([`select_groups`] picks the same),
    /// and the queries' own.
    fn new(
        scores: &Tensor,
        budget: usize,
        order: &Tensor,
        own: &Own,
        dtype: DType,
    ) -> Result<Self> {
        let (n, groups) = scores.dims2()?;
        let group = own.offsets.dim(0)?;
        let top = (group * groups) as f64;
        let ranks = largest(&ranks(scores, budget, order)?, budget)?;
        let read = ranks.sign()?;
        // A rank is `groups` less the group's number, and `groups` more above the last score
        // selected.
        let past = ranks.affine(group as f64, -top)?;
        let first = ((past.relu()?.sign()? * top)? - past)?;
        let tokens = first
            .unsqueeze(2)?
            .broadcast_add(&own.offsets)?
            .reshape((n, budget * group))?;
        let tokens = Tensor::cat(&[&tokens, &own.tokens], 1)?;
        let read = Tensor::cat(&[&spread(&read, group)?, &own.read], 1)?;
        Ok(Self {
            positions: (tokens * &read)?.to_dtype(DType::U32)?.flatten_all()?,
            mask: additive_mask(&read, dtype)?.reshape(read.dims())?,
        })
    }

    /// The tokens' rows `[kv_heads, n · tokens, D]` of K or V `[1, kv_heads, len, D]`.
    pub(super) fn of(&self, kv: &Tensor) -> Result<Tensor> {
        let kv = kv.squeeze(0)?;
        if kv.is_contiguous() {
            return Ok(kv.index_select(&self.positions, 1)?);
        }
        // A static cache's view of what it holds is contiguous per head.
        let heads = (0..kv.dim(0)?)
            .map(|head| Ok(kv.narrow(0, head, 1)?.index_select(&self.positions, 1)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&heads, 0)?)
    }

    /// The same of a batch's pool, in whose `layer` the sequence's tokens are at `slots`.
    pub(super) fn of_pool(
        &self,
        pool: &BlockPool,
        layer: usize,
        slots: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (k, v) = pool.gather(layer, &slots.index_select(&self.positions, 0)?)?;
        let by_head = |t: Tensor| t.transpose(0, 1)?.contiguous();
        Ok((by_head(k)?, by_head(v)?))
    }

    /// Grouped-query attention of `q` `[1, H, n, D]` over those rows. Every query and KV head is a
    /// batch of its own.
    pub(super) fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
        let (_, heads, n, d) = q.dims4()?;
        let (kv_heads, tokens) = (k.dim(0)?, self.mask.dim(1)?);
        let (batch, shared) = (kv_heads * n, heads / kv_heads);
        let q = q
            .reshape((kv_heads, shared, n, d))?
            .transpose(1, 2)?
            .reshape((batch, shared, 1, d))?;
        let rows = |kv: &Tensor| kv.reshape((batch, 1, tokens, d));
        let mask = self
            .mask
            .broadcast_as((kv_heads, n, tokens))?
            .reshape((batch, 1, 1, tokens))?;
        let out = sdpa_gqa(&q, &rows(k)?, &rows(v)?, scale, AttnMask::Additive(&mask))?;
        Ok(out
            .reshape((kv_heads, n, shared, d))?
            .transpose(1, 2)?
            .reshape((1, heads, n, d))?)
    }
}

/// How well each query matches each group, `[S, groups]`, from its heads `[S, heads, head_dim]` and
/// the groups' keys `[groups, head_dim]`.
fn group_scores(queries: &Tensor, keys: &Tensor) -> Result<Tensor> {
    let (n, heads, d) = queries.dims3()?;
    Ok(queries
        .reshape((n * heads, d))?
        .matmul(&keys.t()?)?
        .relu()?
        .reshape((n, heads, keys.dim(0)?))?
        .sum(1)?)
}

/// A value per group `[n, groups]` as a value per token `[n, groups · group]`.
fn spread(groups: &Tensor, group: usize) -> Result<Tensor> {
    let (n, g) = groups.dims2()?;
    Ok(groups
        .unsqueeze(2)?
        .broadcast_as((n, g, group))?
        .reshape((n, g * group))?)
}

/// The additive attention mask `[1, 1, n, tokens]` of `reads`, `1` where a query reads a token and
/// `0` elsewhere.
fn additive_mask(reads: &Tensor, dtype: DType) -> Result<Tensor> {
    let (n, tokens) = reads.dims2()?;
    Ok(reads
        .affine(-f64::from(MASK_NEG), f64::from(MASK_NEG))?
        .to_dtype(dtype)?
        .reshape((1, 1, n, tokens))?)
}

/// Longest row handed to the device sort: on CUDA one block sorts a row in its shared memory.
const SORT_WIDTH: usize = 4096;

/// The `k` largest values of every row of `values` `[rows, n]`, descending (`k <= n`). Wider rows
/// than [`SORT_WIDTH`] are sorted in pieces and their winners again, or merged where a piece would
/// keep more than half of its values ([`merge_largest`]). No value may be below `-1`.
fn largest(values: &Tensor, k: usize) -> Result<Tensor> {
    if 2 * k > SORT_WIDTH && values.dim(1)? > SORT_WIDTH {
        return merge_largest(values, k);
    }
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

/// [`largest`] for a `k` above half of [`SORT_WIDTH`], where sorting pieces again would leave no
/// fewer values than it got. The pieces are sorted once and then merged in pairs, which halves their
/// number every round. A run at an even place is descending and one at an odd place ascending, so
/// each pair is a bitonic sequence that compare-and-swap steps sort without an index tensor.
fn merge_largest(values: &Tensor, k: usize) -> Result<Tensor> {
    let rows = values.dim(0)?;
    let keep = k.next_power_of_two();
    let mut runs = pad_runs(values.unsqueeze(1)?, rows, SORT_WIDTH)?;
    let half = runs.dim(1)? / 2;
    let pairs = runs.reshape((rows, half, 2, SORT_WIDTH))?;
    let sorted = |place: usize, ascending: bool| -> Result<Tensor> {
        let (sorted, _) = pairs
            .narrow(2, place, 1)?
            .reshape((rows * half, SORT_WIDTH))?
            .sort_last_dim(ascending)?;
        Ok(sorted.reshape((rows, half, 1, SORT_WIDTH))?)
    };
    runs = Tensor::cat(&[sorted(0, false)?, sorted(1, true)?], 2)?.reshape((
        rows,
        2 * half,
        SORT_WIDTH,
    ))?;
    loop {
        let len = runs.dim(2)?;
        runs = pad_runs(runs, rows, len)?;
        let pairs = runs.dim(1)? / 2;
        let merged = (2 * len).min(keep);
        if pairs == 1 {
            let run = bitonic_merge(&runs.reshape((rows, 2 * len))?, true)?;
            return Ok(run.narrow(1, 0, k)?.contiguous()?);
        }
        // Pair `2j` comes out descending and pair `2j + 1` ascending, each keeping its largest.
        let quads = runs.reshape((rows, pairs / 2, 2, 2 * len))?;
        let descending = bitonic_merge(&quads.narrow(2, 0, 1)?, true)?.narrow(3, 0, merged)?;
        let ascending =
            bitonic_merge(&quads.narrow(2, 1, 1)?, false)?.narrow(3, 2 * len - merged, merged)?;
        runs = Tensor::cat(&[descending, ascending], 2)?.reshape((rows, pairs, merged))?;
    }
}

/// `runs` `[rows, count, len]` with runs of `-1` appended to an even count, a multiple of four
/// above two, so that the pairs of every round of [`merge_largest`] pair up again. A run of `n`
/// values is first cut into runs of `len`.
fn pad_runs(runs: Tensor, rows: usize, len: usize) -> Result<Tensor> {
    let count = runs.elem_count() / rows;
    let pieces = count.div_ceil(len);
    let padded = if pieces <= 2 {
        2
    } else {
        pieces.next_multiple_of(4)
    };
    let runs = runs.reshape((rows, count))?;
    // CUDA cannot fill an empty tensor.
    let runs = match padded * len - count {
        0 => runs,
        padding => {
            let padding = Tensor::full(-1f32, (rows, padding), runs.device())?;
            Tensor::cat(&[&runs, &padding], 1)?
        }
    };
    Ok(runs.reshape((rows, padded, len))?)
}

/// Sort every bitonic last-dimension row of `rows`, whose length is a power of two: each step puts
/// the larger (`descending`) or the smaller of two values half a block apart in the block's first half.
fn bitonic_merge(rows: &Tensor, descending: bool) -> Result<Tensor> {
    let shape = rows.shape().clone();
    let width = rows.dim(D::Minus1)?;
    let lead = rows.elem_count() / width;
    let mut x = rows.reshape((lead, width))?;
    let mut half = width / 2;
    while half > 0 {
        let blocks = x.reshape((lead * width / (2 * half), 2, half))?;
        let (a, b) = (blocks.narrow(1, 0, 1)?, blocks.narrow(1, 1, 1)?);
        let (high, low) = (a.maximum(&b)?, a.minimum(&b)?);
        let halves = if descending { [high, low] } else { [low, high] };
        x = Tensor::cat(&halves, 1)?.reshape((lead, width))?;
        half /= 2;
    }
    Ok(x.reshape(shape)?)
}

/// `1` for the `k` best groups of each row of `scores` `[rows, groups]` and `0` elsewhere. A score
/// below zero marks a group that the row may not select.
fn select_groups(scores: &Tensor, k: usize, order: &Tensor) -> Result<Tensor> {
    if scores.dim(1)? <= k {
        return Ok(scores.ge(0f32)?.to_dtype(DType::F32)?);
    }
    let ranks = ranks(scores, k, order)?;
    let last = largest(&ranks, k)?.narrow(1, k - 1, 1)?.maximum(1f32)?;
    Ok(ranks.broadcast_ge(&last)?.to_dtype(DType::F32)?)
}

/// A number per group of `scores` `[rows, groups]`, whose `k` largest in a row are the row's `k` best
/// groups, for `k < groups`. It is zero for groups below the `k`th best score and for those the row may
/// not select, and no two others in a row are equal. `order` counts the groups down to one.
///
/// Scores tie often: a group whose key matches no query head scores exactly zero. The earliest
/// group wins a tie, which is what the reference's deterministic sort does. (Its default `topk`
/// leaves ties to the kernel.) Device sorts are not stable, so groups are ranked by number, those
/// above the `k`th best score before those that tie with it.
fn ranks(scores: &Tensor, k: usize, order: &Tensor) -> Result<Tensor> {
    let groups = scores.dim(1)? as f64;
    // The `k`th best score is below zero in a row with fewer than `k` selectable groups.
    let floor = largest(scores, k)?.narrow(1, k - 1, 1)?.relu()?;
    // `-1` below the floor, where no number reaches zero; `0` at it and `1` above.
    let side = scores.broadcast_sub(&floor)?.sign()?;
    Ok((side * groups)?.broadcast_add(order)?.relu()?)
}

/// Group numbers counted down to one, so that an earlier group has a larger one. Kept between steps
/// and rebuilt when the context outgrows them.
#[derive(Clone, Debug, Default)]
pub(super) struct Ordinals(Option<Tensor>);

impl Ordinals {
    fn bytes(&self) -> usize {
        self.0.as_ref().map_or(0, tensor_bytes)
    }

    /// `groups, …, 2, 1`.
    fn descending(&mut self, groups: usize, device: &Device) -> Result<Tensor> {
        let t = match self.0.take() {
            Some(t) if t.dim(0)? >= groups => t,
            _ => countdown(groups.next_power_of_two(), device)?,
        };
        last(self.0.insert(t), groups)
    }
}

/// `n, …, 2, 1`.
fn countdown(n: usize, device: &Device) -> Result<Tensor> {
    let values = (0..n).map(|i| (n - i) as f32).collect();
    Ok(Tensor::from_vec(values, n, device)?)
}

/// The last `n` values of a vector.
fn last(values: &Tensor, n: usize) -> Result<Tensor> {
    Ok(values.narrow(0, values.dim(0)? - n, n)?)
}

/// The newest rows `[1, n, width]` of a per-token tensor.
#[derive(Clone, Debug, Default)]
pub(super) struct Trail {
    rows: Option<Tensor>,
    /// The position of the first row kept.
    start: usize,
    end: usize,
    /// Spans to copy when they pass, for the prefix snapshots a prefill takes inside itself.
    spans: Vec<Span>,
}

/// The rows `from..to` of a [`Trail`], once it has been past them.
#[derive(Clone, Debug)]
struct Span {
    from: usize,
    to: usize,
    rows: Option<Tensor>,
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
        for span in &mut self.spans {
            if span.rows.is_none() && self.start <= span.from && span.to <= self.end {
                let at = span.from - self.start;
                span.rows = Some(all.narrow(1, at, span.to - span.from)?.force_contiguous()?);
            }
        }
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
        self.spans.retain(|span| span.to <= n);
        Ok(())
    }

    /// Copy the rows `from..to` when they pass ([`at`](Self::at) reads them).
    fn mark(&mut self, from: usize, to: usize) {
        if from < to {
            let rows = None;
            self.spans.push(Span { from, to, rows });
        }
    }

    /// The trail as it was at position `to`, with the rows from `from` on.
    fn at(&self, from: usize, to: usize) -> Result<Self> {
        let rows = if from == to {
            None
        } else if self.start <= from && to <= self.end {
            let rows = self.rows.as_ref().map(|rows| {
                rows.narrow(1, from - self.start, to - from)?
                    .force_contiguous()
            });
            rows.transpose()?
        } else {
            let span = self.spans.iter().find(|s| (s.from, s.to) == (from, to));
            Some(span.and_then(|s| s.rows.clone()).ok_or_else(|| {
                Error::Msg(format!("Qwen4: no state was kept for a snapshot at {to}"))
            })?)
        };
        Ok(Self {
            rows,
            start: from,
            end: to,
            spans: Vec::new(),
        })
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

    /// The index as it was after `n` tokens. Keys are only ever added, so the first ones are it.
    fn at(&self, n: usize, group: usize) -> Result<Self> {
        let keys = self.keys.as_ref().filter(|_| n >= group);
        Ok(Self {
            keys: keys
                .map(|keys| keys.narrow(1, 0, n / group)?.force_contiguous())
                .transpose()?,
            recent: self.recent.at(n / group * group, n)?,
        })
    }

    fn bytes(&self) -> usize {
        let keys = self.keys.as_ref().map_or(0, tensor_bytes);
        self.recent.bytes().saturating_add(keys)
    }
}

/// What a request's [`Qwen35Cache`] holds for a Qwen4 decoder beside the recurrent states and KV.
///
/// Everything here can return to any position the recurrent states can (`max_checkpoints` back),
/// so a rejected draft rewinds it exactly. A sequence's state is self-contained: continuous
/// batching holds one per slot. A prefix snapshot is the state cut down to what the next token
/// reads ([`State::at`]).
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
    /// The token ids of the next forward, when its caller has them on the host
    /// ([`Qwen35Cache::set_prompt_ids`]).
    staged_ids: Vec<u32>,
    /// The positions a prefix snapshot will be taken at inside the prefill under way, with the
    /// `context` ids before each once it has passed.
    marks: Vec<(usize, Option<Vec<u32>>)>,
    /// The buffers of the steps after the prompt, on a cache built with device positions.
    fixed: Option<Box<Fixed>>,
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

/// What one query of a step holds of the tokens it takes out of an attention layer's cache
/// ([`Reads`]): their K and V, and eight numbers per token they are found and masked by. `0` when a
/// sequence of `tokens` tokens has no more groups than a query reads.
pub(super) fn read_bytes(cfg: &Qwen35Config, qwen4: &Qwen4Moe, dtype: DType, tokens: usize) -> u64 {
    let index = qwen4.sparse_attention;
    let (group, budget) = (index.group_size, index.budget_groups());
    if tokens / group <= budget {
        return 0;
    }
    let kv = 2 * (cfg.num_kv_heads.max(0) * cfg.head_dim.max(0)) as usize;
    ((budget + 1) * group * (kv * dtype.size_in_bytes() + 8 * 4)) as u64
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

/// The pieces of the batch's [`State`]s that one forward works on, in layer order. Each inner
/// vector holds one entry per sequence.
pub(super) struct Step<'a> {
    /// A lookup layer's table rows `[B, S, embed_dim]`.
    pub(super) rows: std::vec::IntoIter<(Tensor, Vec<&'a mut Trail>)>,
    pub(super) indexes: std::vec::IntoIter<Vec<&'a mut IndexState>>,
    pub(super) ordinals: Vec<&'a mut Ordinals>,
    /// Positions before the newest one that a rollback may return to.
    pub(super) keep: usize,
}

/// `[sequence][layer]` as `[layer][sequence]`.
fn by_layer<T>(sequences: Vec<std::slice::IterMut<'_, T>>) -> Vec<Vec<&'_ mut T>> {
    let mut layers: Vec<Vec<&mut T>> = Vec::new();
    for sequence in sequences {
        for (at, layer) in sequence.enumerate() {
            match layers.get_mut(at) {
                Some(sequences) => sequences.push(layer),
                None => layers.push(vec![layer]),
            }
        }
    }
    layers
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
            staged_ids: Vec::new(),
            marks: Vec::new(),
            fixed: None,
        }
    }

    /// Say where inside the next prefill [`at`](Self::at) will be asked for a snapshot.
    pub(super) fn capture(&mut self, positions: &[i32]) {
        self.clear_capture();
        for &n in positions {
            let n = n.max(0) as usize;
            self.marks.push((n, None));
            for tail in &mut self.tails {
                tail.mark(n.saturating_sub(self.reach), n);
            }
            for index in &mut self.indexes {
                index.recent.mark(n / self.group * self.group, n);
            }
        }
    }

    pub(super) fn clear_capture(&mut self) {
        self.marks.clear();
        let trails = self.indexes.iter_mut().map(|i| &mut i.recent);
        for trail in self.tails.iter_mut().chain(trails) {
            trail.spans.clear();
        }
    }

    /// The state after the first `n` tokens, as copies holding only what a continuation from there
    /// reads: `n` is the current length, a position a rollback could return to, or one that was
    /// [`capture`](Self::capture)d.
    pub(super) fn at(&self, n: usize) -> Result<Self> {
        let from = n.saturating_sub(self.context);
        let kept_from = self.len - self.recent.len();
        let recent = if kept_from <= from && n <= self.len {
            self.recent[from - kept_from..n - kept_from].to_vec()
        } else {
            let mark = self.marks.iter().find(|(at, _)| *at == n);
            mark.and_then(|(_, ids)| ids.clone()).ok_or_else(|| {
                Error::Msg(format!(
                    "Qwen4: no token ids were kept for a snapshot at {n}"
                ))
            })?
        };
        let (tails, indexes) = match self.held() {
            Some(fixed) => fixed.trails(n, self.reach, n / self.group * self.group)?,
            None => {
                let tails = self.tails.iter();
                let indexes = self.indexes.iter().map(|i| i.at(n, self.group));
                (
                    tails
                        .map(|t| t.at(n.saturating_sub(self.reach), n))
                        .collect::<Result<_>>()?,
                    indexes.collect::<Result<_>>()?,
                )
            }
        };
        Ok(Self {
            recent,
            len: n,
            tails,
            indexes,
            ordinals: Ordinals::default(),
            staged_ids: Vec::new(),
            marks: Vec::new(),
            fixed: None,
            ..*self
        })
    }

    /// An independent copy that can roll back as far as this state, with buffers of its own.
    pub(super) fn try_clone(&self) -> Result<Self> {
        let (tails, indexes) = match self.held() {
            Some(fixed) => fixed.all_trails(self.len)?,
            None => (self.tails.clone(), self.indexes.clone()),
        };
        Ok(Self {
            recent: self.recent.clone(),
            tails,
            indexes,
            ordinals: self.ordinals.clone(),
            staged_ids: self.staged_ids.clone(),
            marks: self.marks.clone(),
            fixed: self
                .fixed
                .as_ref()
                .map(|f| f.like().map(Box::new))
                .transpose()?,
            ..*self
        })
    }

    /// Continue from `snapshot` ([`at`](Self::at)), in this state's own buffers.
    pub(super) fn restore(&mut self, snapshot: &Self) -> Result<()> {
        let mut fixed = self.fixed.take();
        if let Some(fixed) = &mut fixed {
            fixed.reset();
        }
        *self = Self {
            fixed,
            ..snapshot.try_clone()?
        };
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.recent.clear();
        self.len = 0;
        self.tails.fill_with(Trail::default);
        self.indexes.fill_with(IndexState::default);
        self.staged_ids.clear();
        self.marks.clear();
        if let Some(fixed) = &mut self.fixed {
            fixed.reset();
        }
    }

    /// Whether the state after `n` tokens can still be rebuilt.
    pub(super) fn can_rollback_to(&self, n: usize) -> bool {
        let kept_from = self.len - self.recent.len();
        kept_from <= n.saturating_sub(self.context)
            && match self.held() {
                Some(fixed) => fixed.can_rollback_to(n),
                None => {
                    let (reach, group) = (n.saturating_sub(self.reach), n / self.group);
                    self.tails.iter().all(|t| t.start <= reach)
                        && self
                            .indexes
                            .iter()
                            .all(|i| i.recent.start <= group * self.group)
                }
            }
    }

    pub(super) fn rollback_to(&mut self, n: usize) -> Result<()> {
        self.recent.truncate(self.recent.len() - (self.len - n));
        self.len = n;
        self.marks.retain(|(at, _)| *at <= n);
        if let Some(fixed) = self.fixed.as_mut().filter(|fixed| fixed.held()) {
            // The next step writes the rows from there on again.
            fixed.rewound();
            return Ok(());
        }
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
        let indexes = self.indexes.iter().map(IndexState::bytes);
        let fixed = self.fixed.as_ref().map_or(0, |fixed| fixed.bytes());
        tails
            .chain(indexes)
            .chain([fixed])
            .fold(self.ordinals.bytes(), usize::saturating_add)
    }

    pub(super) fn set_prompt_ids(&mut self, ids: &[i32]) {
        self.staged_ids = ids.iter().map(|&id| id as u32).collect();
    }

    /// The staged ids of a forward over `n` tokens, if there are that many.
    pub(super) fn take_staged_ids(&mut self, n: usize) -> Option<Vec<u32>> {
        Some(std::mem::take(&mut self.staged_ids)).filter(|ids| ids.len() == n)
    }

    /// Add the tokens `ids`, keeping what the next ones and a rollback by `keep` read.
    fn push(&mut self, ids: &[u32], keep: usize) {
        self.recent.extend_from_slice(ids);
        let before = self.len + ids.len() - self.recent.len();
        self.len += ids.len();
        for (at, kept) in &mut self.marks {
            let from = at.saturating_sub(self.context);
            if kept.is_none() && before <= from && *at <= self.len {
                *kept = Some(self.recent[from - before..*at - before].to_vec());
            }
        }
        let excess = self.recent.len().saturating_sub(self.context + keep);
        self.recent.drain(..excess);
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

    /// Look the tokens `ids` up after the ones `states` have seen, and add them to it: one slice
    /// of equal length per sequence. Every sequence's rows of a table are read in one call and go
    /// to the device as one `[B, S, embed_dim]` tensor.
    pub(super) fn step<'a>(
        &self,
        states: Vec<&'a mut State>,
        ids: &[&[u32]],
        keep: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Step<'a>> {
        let seen = states.iter().map(|state| &**state).collect::<Vec<_>>();
        let rows = self.table_rows(&seen, ids, dtype, device)?;
        Ok(Self::step_from_rows(states, ids, keep, rows))
    }

    /// Advance each sequence using rows already read and uploaded in prompt-sized groups.
    pub(super) fn step_from_rows<'a>(
        mut states: Vec<&'a mut State>,
        ids: &[&[u32]],
        keep: usize,
        rows: Vec<Tensor>,
    ) -> Step<'a> {
        let (mut tails, mut indexes, mut ordinals) = (Vec::new(), Vec::new(), Vec::new());
        for (state, ids) in states.drain(..).zip(ids) {
            state.push(ids, keep);
            tails.push(state.tails.iter_mut());
            indexes.push(state.indexes.iter_mut());
            ordinals.push(&mut state.ordinals);
        }
        let rows = rows.into_iter().zip(by_layer(tails)).collect::<Vec<_>>();
        Step {
            rows: rows.into_iter(),
            indexes: by_layer(indexes).into_iter(),
            ordinals,
            keep,
        }
    }
}

impl Decoder {
    /// Every table's rows `[B, S, embed_dim]` for the tokens `ids` after the ones `states` have
    /// seen.
    pub(super) fn table_rows(
        &self,
        states: &[&State],
        ids: &[&[u32]],
        dtype: DType,
        device: &Device,
    ) -> Result<Vec<Tensor>> {
        let read = |(hasher, table): &(NgramHasher, NgramTable)| {
            let wanted = states
                .iter()
                .zip(ids)
                .flat_map(|(state, ids)| hasher.rows(&mut hasher.history_after(&state.recent), ids))
                .collect::<Vec<_>>();
            let timed = part("n-gram table read from disk", device);
            let values = table.read(&wanted).map_err(|e| match e {
                core_llm::Error::FileUnreadable(e) => Error::FileUnreadable(e),
                e => Error::Msg(e.to_string()),
            })?;
            drop(timed);
            let _timed = part("n-gram rows upload", device);
            let shape = (ids.len(), ids[0].len(), ());
            Ok(Tensor::from_vec(values, shape, device)?.to_dtype(dtype)?)
        };
        self.tables.iter().map(read).collect()
    }

    /// Pre-fetch frozen n-gram table rows `[B, S, embed_dim]` for a full batch starting at
    /// position 0 (no prior sequence history).
    pub(super) fn table_rows_full(
        &self,
        qwen4: &Qwen4Moe,
        ids: &[&[u32]],
        dtype: DType,
        device: &Device,
    ) -> Result<Vec<Tensor>> {
        let empty: Vec<State> = (0..ids.len()).map(|_| State::new(qwen4, 0)).collect();
        let refs: Vec<&State> = empty.iter().collect();
        self.table_rows(&refs, ids, dtype, device)
    }
}

/// The streams before the first layer: `count` copies of the embeddings.
pub(super) fn widen(embeds: &Tensor, count: usize) -> Result<Tensor> {
    Ok(embeds.repeat((1, 1, count))?)
}

/// What the MTP head's cache holds for a Qwen4 head beside its layer's KV.
#[derive(Clone, Debug, Default)]
pub(super) struct HeadState {
    index: IndexState,
    ordinals: Ordinals,
}

impl HeadState {
    /// The head's layer looks nothing up, and a rejected draft is undone by keeping a copy of this
    /// state, not by rewinding it.
    pub(super) fn step(&mut self) -> Step<'_> {
        Step {
            rows: Vec::new().into_iter(),
            indexes: vec![vec![&mut self.index]].into_iter(),
            ordinals: vec![&mut self.ordinals],
            keep: 0,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.index.bytes().saturating_add(self.ordinals.bytes())
    }
}

/// What the MTP head has in place of a Qwen3.5 head's `fc` and final norm (the reference's
/// `MtpLayerHC`): the next token's embedding is added to each of the target's residual streams,
/// and the layer's streams are mixed for the LM head. The layer itself is an attention layer with
/// its own index and no lookup.
pub(super) struct Head {
    embedding: Projection,
    hidden: Projection,
    norm_embedding: Tensor, // [hidden]
    norm_hidden: Tensor,    // [count, hidden]
    pub(super) mixer: GatedResidual,
    count: usize,
    eps: f64,
}

impl Head {
    /// The head's tensors outside its layer.
    pub(super) const KEYS: [&'static str; 7] = [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    ];

    /// What the head's layer stores in place of a Qwen3.5 layer's two norms.
    pub(super) const LAYER_KEYS: [&'static str; 11] = [
        "attn_hyper_connection.block_inject_weight.weight",
        "attn_hyper_connection.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "self_attn.indexer.k_layernorm.weight",
        "self_attn.indexer.q_layernorm.weight",
    ];

    pub(super) fn load(
        w: &Weights,
        cfg: &Qwen35Config,
        qwen4: &Qwen4Moe,
        dtype: DType,
        projection: &dyn Fn(&str) -> Result<Projection>,
    ) -> Result<Self> {
        let count = qwen4.residual_streams.count;
        let hidden = cfg.hidden_size as usize;
        let norm = |name: &str, shape: &[usize]| {
            norm_weight_on(
                w,
                format!("mtp.pre_fc_norm_{name}.weight"),
                shape,
                w.device(),
            )
        };
        Ok(Self {
            embedding: projection("mtp.fc_embedding.weight")?,
            hidden: projection("mtp.fc_hidden.weight")?,
            norm_embedding: norm("embedding", &[hidden])?,
            norm_hidden: norm("hidden", &[count, hidden])?,
            mixer: GatedResidual::load(w, "mtp.hyper_connection_mixer", cfg, count, dtype, false)?,
            count,
            eps: f64::from(cfg.rms_norm_eps),
        })
    }

    pub(super) fn record(&self, census: &mut WeightCensus) {
        census.projections.record(&self.embedding);
        census.projections.record(&self.hidden);
        census.record_tensor(&self.norm_embedding);
        census.record_tensor(&self.norm_hidden);
        self.mixer.record(census);
    }

    /// The layer's input streams for the tokens after the ones `streams` belong to.
    pub(super) fn fuse(&self, embeds: &Tensor, streams: &Tensor) -> Result<Tensor> {
        let embeds = rms_norm(embeds, &self.norm_embedding, self.eps)?;
        let embeds = self.embedding.forward(&embeds)?.unsqueeze(2)?;
        let rows = rms_norm(&split(streams, self.count)?, &self.norm_hidden, self.eps)?;
        let rows = self.hidden.forward(&rows)?;
        Ok(rows.broadcast_add(&embeds)?.reshape(streams.shape())?)
    }
}

#[cfg(test)]
#[path = "qwen4/tests.rs"]
pub(crate) mod tests;
