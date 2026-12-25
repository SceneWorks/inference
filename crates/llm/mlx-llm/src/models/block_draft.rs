//! What every block-draft format shares on MLX (epic SW-F360: DSpine SW-7193, DFlash2 SW-7194):
//! the draft's context over the target's tapped rows, a Qwen3 draft layer's attention and MLP,
//! the group-scoped reader a priced load builds through, and [`BlockDraft`] — the format a load
//! resolved from the checkpoint's `architectures`.
//!
//! Both formats project the target's tapped rows with `fc` + `hidden_norm` into the draft's
//! **context**, whose per-layer roped keys and values the draft caches over its sliding window
//! (E5), and run a block `[anchor, mask × …]` through Qwen3 layers whose queries, keys and
//! values come from the block rows (DSpine, causal: `depth` mask rows; DFlash2: the trained
//! block's, or as DSpine when its checkpoint is causal). They differ in how a block's rows become
//! candidates and predecessor-conditioned scores: DSpine's code bridge ([`DSpineDraft`]) and DFlash2's dynamic
//! convolutions and candidate-path selector ([`DFlash2Draft`]). Either way a proposal is the same
//! `[rows, K]` candidate ids and `[rows, K, K]` score table the proposer walks.

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_layers::KernelLaunch;
use mlx_rs::fast::MetalKernel;
use mlx_rs::ops::indexing::{argmax_axis, TryIndexOp};
use mlx_rs::ops::{broadcast_to, concatenate_axis, multiply};
use mlx_rs::{Array, Dtype, Stream};

use core_llm::{
    BlockDraftConfig, BlockDraftFormat, BlockDraftHead, BlockDraftPrecision, BlockDraftRefusal,
};

use crate::error::{Error, Result};
use crate::models::{DFlash2Draft, DSpineDraft};
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::kv_cache::{window_room, KV_BLOCK_TOKENS};
use crate::primitives::nn::{rms_norm, rms_norm_vector, silu, silu_times_fp32};
use crate::primitives::projection::{Projection, QuantSpec};
use crate::primitives::rope::{apply_glimmer_rope, apply_rope, Rope};
use crate::primitives::Weights;
#[cfg(all(test, feature = "model-inference-proof"))]
use crate::provider::glimmer_draft_proof::Step;

pub(crate) fn bf16(a: &Array) -> Result<Array> {
    Ok(a.as_dtype(Dtype::Bfloat16)?)
}

pub(crate) fn f32(a: &Array) -> Result<Array> {
    Ok(a.as_dtype(Dtype::Float32)?)
}

/// Rows `start..` of a `[.., S, ..]` array along `axis`.
pub(crate) fn rows_from(a: &Array, start: i32, axis: i32) -> Result<Array> {
    let n = a.shape()[axis as usize];
    let idx = Array::arange::<i32, i32>(start, n, None)?;
    Ok(a.take_axis(&idx, axis)?)
}

/// The capacity of K/V arrays that hold `rows` context and block rows, of which `block` are the
/// block's. A step writes them into new arrays. MLX cannot reuse an array of an earlier step for a
/// larger one, so Glimmer's grow by whole blocks ([`window_room`]). Its price holds that room.
pub(crate) fn kv_room(cfg: &BlockDraftConfig, rows: i32, block: i32) -> i32 {
    match cfg.context_rows() {
        Some(keep) if glimmer_arithmetic(cfg) => {
            window_room(rows, keep as i32 + block, KV_BLOCK_TOKENS)
        }
        _ => rows,
    }
}

/// `parts` in turn along the K/V's row axis, then zeros up to `room` rows.
fn join_rows(mut parts: Vec<Array>, room: i32) -> Result<Array> {
    let rows: i32 = parts.iter().map(|p| p.shape()[2]).sum();
    if room > rows {
        let mut shape = parts[0].shape().to_vec();
        shape[2] = room - rows;
        // One zero seen `shape` times: it takes no memory of its own.
        let zero = Array::from_f32(0.0).as_dtype(parts[0].dtype())?;
        parts.push(broadcast_to(&zero, &shape)?);
    }
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    Ok(concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2)?)
}

/// A layer's context keys or values joined to the block's, with [`kv_room`].
pub(crate) fn join_block(cfg: &BlockDraftConfig, context: Array, block: Array) -> Result<Array> {
    let t = block.shape()[2];
    let room = kv_room(cfg, context.shape()[2] + t, t);
    join_rows(vec![context, block], room)
}

/// The first `rows` rows of a K/V array.
fn live_rows(a: &Array, rows: i32) -> Result<Array> {
    if a.shape()[2] == rows {
        return Ok(a.clone());
    }
    Ok(a.try_index((.., .., ..rows, ..))?)
}

/// Whether `cfg` is the official Glimmer draft's. Only that draft rotates in FP32 and rounds each
/// norm, SiLU and kernel projection once, as its reference does (SW-7690). The norm's FP32 sum
/// also has its reference's order, except for fewer than 16 rows of the hidden width.
pub(crate) fn glimmer_arithmetic(cfg: &BlockDraftConfig) -> bool {
    cfg.verifier_family == Some(core_llm::BlockDraftFamily::Glimmer)
        && cfg.head_dim == core_llm::glimmer::HEAD_DIM
        && cfg.rope_theta == core_llm::glimmer::ROPE_THETA as f32
}

/// A draft's RMS norm. MLX's BF16 kernel rounds twice, before and after the learned scale.
pub(crate) fn draft_norm(cfg: &BlockDraftConfig, x: &Array, weight: &Array) -> Result<Array> {
    if glimmer_arithmetic(cfg) {
        let y = rms_norm_vector(x, Some(&f32(weight)?), cfg.rms_norm_eps)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::step(Step::Norm(cfg.rms_norm_eps), &[x, weight], &y);
        return Ok(y);
    }
    rms_norm(x, weight, cfg.rms_norm_eps)
}

/// The pinned Glimmer draft reference rotates Q/K in FP32 before narrowing.
/// Generic draft formats retain their existing BF16 tables and rotation.
pub(crate) fn draft_rope_dtype(cfg: &BlockDraftConfig) -> Dtype {
    if glimmer_arithmetic(cfg) {
        Dtype::Float32
    } else {
        Dtype::Bfloat16
    }
}

pub(crate) fn rotate(cfg: &BlockDraftConfig, x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    if glimmer_arithmetic(cfg) {
        apply_glimmer_rope(x, cos, sin)
    } else {
        apply_rope(x, cos, sin, false)
    }
}

/// One load group's view of the weights ([`BlockDraftConfig::load_groups`]): a read outside the
/// group's tensors is an error, so the draft converts exactly what the group was priced for.
pub(crate) struct GroupReader<'a> {
    pub(crate) w: &'a Weights,
    pub(crate) tensors: &'a [String],
}

impl GroupReader<'_> {
    pub(crate) fn projection(&self, name: &str, quant: Option<QuantSpec>) -> Result<Projection> {
        let module = name.strip_suffix(".weight").unwrap_or(name);
        if let Some(matrix) = mlx_layers::MlxWeightSource::glimmer_int4_matrix(self.w, module) {
            if quant.is_some() {
                return Err(Error::Msg(
                    "cannot requantize a Glimmer draft projection".into(),
                ));
            }
            let format = matrix.format();
            for suffix in [Some(format.codes()), Some("weight_scale"), format.shift()]
                .into_iter()
                .flatten()
            {
                self.check_group(&format!("{module}.{suffix}"))?;
            }
            let p = Projection::from_named(self.w, name, None, Some(Dtype::Bfloat16))?;
            if !matches!(p, Projection::Native(_)) {
                return Err(Error::Msg(format!(
                    "Glimmer draft native projection {name} was not bound"
                )));
            }
            return Ok(p);
        }
        Projection::load(bf16(self.require(name)?)?, quant)
    }

    fn check_group(&self, name: &str) -> Result<()> {
        if !self.tensors.iter().any(|t| t == name) {
            return Err(Error::Msg(format!(
                "`{name}` is read outside its priced load group"
            )));
        }
        Ok(())
    }

    pub(crate) fn require(&self, name: &str) -> Result<&Array> {
        self.check_group(name)?;
        self.w.require(name)
    }
}

/// `p` on `x`. A proof can compare the product with its exact value.
fn product(p: &Projection, x: &Array) -> Result<Array> {
    let y = p.forward(x)?;
    #[cfg(all(test, feature = "model-inference-proof"))]
    crate::provider::glimmer_draft_proof::product(p, x, &y);
    Ok(y)
}

/// One draft decoder layer's Qwen3 attention (with q/k norms) and SwiGLU MLP.
#[derive(Debug)]
pub(crate) struct DraftLayer {
    pub(crate) q_proj: Projection,
    pub(crate) k_proj: Projection,
    pub(crate) v_proj: Projection,
    pub(crate) o_proj: Projection,
    pub(crate) q_norm: Array,
    pub(crate) k_norm: Array,
    pub(crate) gate_proj: Projection,
    pub(crate) up_proj: Projection,
    pub(crate) down_proj: Projection,
    pub(crate) input_layernorm: Array,
    pub(crate) post_attention_layernorm: Array,
}

impl DraftLayer {
    /// Layer `i` from its group (`quant`: the projections' load precision, `None`: dense BF16).
    pub(crate) fn load(r: &GroupReader<'_>, i: usize, quant: Option<QuantSpec>) -> Result<Self> {
        let proj = |s: &str| r.projection(&format!("layers.{i}.{s}"), quant);
        let vec = |s: &str| bf16(r.require(&format!("layers.{i}.{s}"))?);
        Ok(Self {
            q_proj: proj("self_attn.q_proj.weight")?,
            k_proj: proj("self_attn.k_proj.weight")?,
            v_proj: proj("self_attn.v_proj.weight")?,
            o_proj: proj("self_attn.o_proj.weight")?,
            q_norm: vec("self_attn.q_norm.weight")?,
            k_norm: vec("self_attn.k_norm.weight")?,
            gate_proj: proj("mlp.gate_proj.weight")?,
            up_proj: proj("mlp.up_proj.weight")?,
            down_proj: proj("mlp.down_proj.weight")?,
            input_layernorm: vec("input_layernorm.weight")?,
            post_attention_layernorm: vec("post_attention_layernorm.weight")?,
        })
    }

    /// The layer's arrays, projections first, in a fixed order.
    pub(crate) fn push_arrays(&self, out: &mut Vec<Array>) {
        for p in [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ] {
            p.push_arrays(out);
        }
        out.extend([
            self.q_norm.clone(),
            self.k_norm.clone(),
            self.input_layernorm.clone(),
            self.post_attention_layernorm.clone(),
        ]);
    }

    /// The block's attention output `o_proj(attn)` `[1, T, hidden]` for block rows `x`
    /// `[1, T, hidden]` roped by (`cos`, `sin`): queries, keys and values from the block rows, the
    /// block's keys and values appended to the context's `(keys, values)` of this layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend(
        &self,
        cfg: &BlockDraftConfig,
        x: &Array,
        context: Option<(Array, Array)>,
        cos: &Array,
        sin: &Array,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let t = x.shape()[1];
        let q = draft_norm(
            cfg,
            &heads(cfg, &product(&self.q_proj, x)?, cfg.num_attention_heads)?,
            &self.q_norm,
        )?;
        let k = draft_norm(
            cfg,
            &heads(cfg, &product(&self.k_proj, x)?, cfg.num_key_value_heads)?,
            &self.k_norm,
        )?;
        let v = heads(cfg, &product(&self.v_proj, x)?, cfg.num_key_value_heads)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::qk("norm", &q, &k);
        let q = rotate(cfg, &q, cos, sin)?;
        let k = rotate(cfg, &k, cos, sin)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::qk("rope", &q, &k);
        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let (k, v) = match context {
            Some((ck, cv)) => {
                let rows = ck.shape()[2] + t;
                (
                    live_rows(&join_block(cfg, ck, k)?, rows)?,
                    live_rows(&join_block(cfg, cv, v)?, rows)?,
                )
            }
            None => (k, v),
        };
        let scale = (cfg.head_dim as f32).powf(-0.5);
        let attn = sdpa(&q, &k, &v, scale, mask)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::attended([&q, &k, &v], mask, &attn);
        let attn = attn.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, t, -1])?;
        product(&self.o_proj, &attn)
    }

    /// The SwiGLU MLP over already-normalized rows.
    pub(crate) fn mlp(&self, cfg: &BlockDraftConfig, normed: &Array) -> Result<Array> {
        let gate = product(&self.gate_proj, normed)?;
        let up = product(&self.up_proj, normed)?;
        let gated = if glimmer_arithmetic(cfg) {
            silu_times_fp32(&gate, &up)?
        } else {
            multiply(&silu(&gate)?, &up)?
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::step(Step::Silu, &[&gate, &up], &gated);
        product(&self.down_proj, &gated)
    }
}

/// `[1, S, heads × head_dim]` → `[1, S, heads, head_dim]`.
pub(crate) fn heads(cfg: &BlockDraftConfig, x: &Array, heads: usize) -> Result<Array> {
    let s = x.shape();
    Ok(x.reshape(&[s[0], s[1], heads as i32, cfg.head_dim as i32])?)
}

/// The draft's context: per layer, the roped keys and the values of the target rows it has read,
/// at most [`BlockDraftConfig::context_rows`] of them (E5).
#[derive(Clone, Debug, Default)]
pub struct BlockDraftContext {
    /// Per layer, arrays with room for [`kv_room`] rows. The first `rows` are real.
    pub(crate) keys: Vec<Array>,
    pub(crate) values: Vec<Array>,
    pub(crate) rows: i32,
    /// The absolute position the next context row (and so the next block's anchor) occupies.
    pub(crate) next: i32,
}

impl BlockDraftContext {
    /// An empty context at absolute position `start` (the position of the first row it will be
    /// fed).
    pub fn new(start: i32) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            rows: 0,
            next: start,
        }
    }

    /// The absolute position of the next row — the next block's anchor.
    pub fn next_position(&self) -> i32 {
        self.next
    }

    /// Context rows held (bounded by the window).
    pub fn rows(&self) -> i32 {
        self.rows
    }

    /// Every layer's keys then values, with their room (equivalence tests compare these).
    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.keys.iter().chain(&self.values)
    }

    /// Bytes the context holds.
    pub fn bytes(&self) -> u64 {
        self.arrays().map(|a| a.nbytes() as u64).sum()
    }

    /// Resident byte footprint of this live draft context.
    pub fn resident_bytes(&self) -> u64 {
        self.bytes()
    }

    /// Layer `i`'s `(keys, values)`, `None` before the first row.
    pub(crate) fn layer(&self, i: usize) -> Result<Option<(Array, Array)>> {
        let layer = self.keys.get(i).zip(self.values.get(i));
        layer
            .map(|(k, v)| Ok((live_rows(k, self.rows)?, live_rows(v, self.rows)?)))
            .transpose()
    }
}

/// Fingerprint of a loaded block draft so a prefix-cache entry never restores draft KV across a
/// distinct draft config, precision, dtype, or weight set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDraftIdentity {
    format_tag: u8,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    sliding_window: Option<usize>,
    rope_theta_bits: u32,
    rms_norm_eps_bits: u32,
    target_layer_ids: Vec<usize>,
    block_size: usize,
    head_topk: usize,
    vocab_size: usize,
    mask_token_id: i64,
    precision_tag: Option<u8>,
    dtype_tag: &'static str,
    head_tag: u64,
    weight_digest: u64,
    official: Option<core_llm::glimmer::draft::DraftIdentity>,
}

impl std::hash::Hash for BlockDraftIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.format_tag.hash(state);
        self.hidden_size.hash(state);
        self.num_hidden_layers.hash(state);
        self.num_attention_heads.hash(state);
        self.num_key_value_heads.hash(state);
        self.head_dim.hash(state);
        self.intermediate_size.hash(state);
        self.sliding_window.hash(state);
        self.rope_theta_bits.hash(state);
        self.rms_norm_eps_bits.hash(state);
        self.target_layer_ids.hash(state);
        self.block_size.hash(state);
        self.head_topk.hash(state);
        self.vocab_size.hash(state);
        self.mask_token_id.hash(state);
        self.precision_tag.hash(state);
        self.dtype_tag.hash(state);
        self.head_tag.hash(state);
        self.weight_digest.hash(state);
        self.official.hash(state);
    }
}

impl BlockDraftIdentity {
    pub(crate) fn is_glimmer(&self) -> bool {
        self.official.is_some()
    }

    /// Synthetic distinct identity for non-inference prefix-cache isolation unit tests.
    #[cfg(test)]
    pub(crate) fn for_test(tag: u64) -> Self {
        Self {
            format_tag: 1,
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            sliding_window: Some(2048),
            rope_theta_bits: 10000.0f32.to_bits(),
            rms_norm_eps_bits: 1e-6f32.to_bits(),
            target_layer_ids: vec![0, 1],
            block_size: 8,
            head_topk: 4,
            vocab_size: 50,
            mask_token_id: 49,
            precision_tag: Some(8),
            dtype_tag: "bf16",
            head_tag: 0,
            weight_digest: tag,
            official: None,
        }
    }
}

fn fnv1a_mix(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}

fn hash_head(head: &BlockDraftHead) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    match *head {
        BlockDraftHead::DSpine {
            code_size,
            bridge_rank,
            bridge_eps,
        } => {
            fnv1a_mix(&mut h, &[1]);
            fnv1a_mix(&mut h, &(code_size as u64).to_le_bytes());
            fnv1a_mix(&mut h, &(bridge_rank as u64).to_le_bytes());
            fnv1a_mix(&mut h, &bridge_eps.to_bits().to_le_bytes());
        }
        BlockDraftHead::DFlash2 {
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            causal,
            input_embedding_scale,
            output_multiplier,
            final_logit_softcapping,
        } => {
            fnv1a_mix(&mut h, &[2, u8::from(causal)]);
            fnv1a_mix(&mut h, &(conv_kernel_size as u64).to_le_bytes());
            fnv1a_mix(&mut h, &(conv_group_size as u64).to_le_bytes());
            fnv1a_mix(&mut h, &(selector_rank as u64).to_le_bytes());
            fnv1a_mix(&mut h, &input_embedding_scale.to_bits().to_le_bytes());
            fnv1a_mix(&mut h, &output_multiplier.to_bits().to_le_bytes());
            fnv1a_mix(
                &mut h,
                &final_logit_softcapping
                    .map_or(u32::MAX, f32::to_bits)
                    .to_le_bytes(),
            );
        }
    }
    h
}

pub(crate) fn compute_block_draft_identity(
    cfg: &BlockDraftConfig,
    precision: Option<BlockDraftPrecision>,
    fc: &Projection,
    hidden_norm: &Array,
    norm: &Array,
    first_k_norm: Option<&Array>,
    extra: &[&Array],
) -> BlockDraftIdentity {
    const MAX_SAMPLE_ELEMS: i32 = 64;
    let (fc_tag, fc_arr) = match fc {
        Projection::Dense { weight, .. } => (0u8, Some(weight)),
        Projection::Quantized(q) => (1u8, Some(&q.scales)),
        Projection::Prism(_) => (2u8, None),
        Projection::Native(_) => (3u8, None),
        Projection::Adapted(_) => (4u8, None),
    };
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_mix(&mut digest, &[fc_tag]);
    let mut sources: Vec<&Array> = Vec::with_capacity(4 + extra.len());
    if let Some(a) = fc_arr {
        sources.push(a);
    }
    sources.push(hidden_norm);
    sources.push(norm);
    if let Some(k) = first_k_norm {
        sources.push(k);
    }
    sources.extend_from_slice(extra);

    let mut samples: Vec<Array> = Vec::with_capacity(sources.len());
    for arr in sources {
        fnv1a_mix(&mut digest, &(arr.shape().len() as u64).to_le_bytes());
        for &d in arr.shape() {
            fnv1a_mix(&mut digest, &(d as u64).to_le_bytes());
        }
        let total = i32::try_from(arr.size()).unwrap_or(i32::MAX);
        let take = total.min(MAX_SAMPLE_ELEMS);
        if take > 0 {
            if let (Ok(flat), Ok(idx)) =
                (arr.reshape(&[-1]), Array::arange::<i32, i32>(0, take, None))
            {
                if let Ok(sliced) = flat
                    .take_axis(&idx, 0)
                    .and_then(|s| s.as_dtype(Dtype::Float32))
                {
                    samples.push(sliced);
                }
            }
        }
    }
    if MlxExecPolicy::new().materialize_all(&samples).is_ok() {
        for sample in &samples {
            for &val in sample.as_slice::<f32>() {
                fnv1a_mix(&mut digest, &val.to_bits().to_le_bytes());
            }
        }
    }

    identity_from_config(cfg, precision, digest, None)
}

pub(crate) fn identity_from_config(
    cfg: &BlockDraftConfig,
    precision: Option<BlockDraftPrecision>,
    digest: u64,
    official: Option<core_llm::glimmer::draft::DraftIdentity>,
) -> BlockDraftIdentity {
    BlockDraftIdentity {
        format_tag: match cfg.format {
            BlockDraftFormat::DSpine => 1,
            BlockDraftFormat::DFlash2 => 2,
        },
        hidden_size: cfg.hidden_size,
        num_hidden_layers: cfg.num_hidden_layers,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        intermediate_size: cfg.intermediate_size,
        sliding_window: cfg.sliding_window,
        rope_theta_bits: cfg.rope_theta.to_bits(),
        rms_norm_eps_bits: cfg.rms_norm_eps.to_bits(),
        target_layer_ids: cfg.target_layer_ids.clone(),
        block_size: cfg.block_size,
        head_topk: cfg.head_topk,
        vocab_size: cfg.vocab_size,
        mask_token_id: cfg.mask_token_id,
        precision_tag: precision.map(|p| match p {
            BlockDraftPrecision::Q8 => 8,
            BlockDraftPrecision::Q4 => 4,
        }),
        dtype_tag: "bf16",
        head_tag: hash_head(&cfg.head),
        weight_digest: digest,
        official,
    }
}

/// Compact prefix-cache snapshot of a [`BlockDraftContext`]: contiguous per-layer roped keys
/// and values plus `next` position and [`BlockDraftIdentity`] fingerprint.
#[derive(Clone, Debug)]
pub struct BlockDraftPrefixSnapshot {
    /// Draft identity that produced this snapshot (prevents cross-model / precision collisions).
    pub identity: BlockDraftIdentity,
    /// Per-layer keys `[1, kv_heads, rows, head_dim]` (evaluated contiguous leaf arrays).
    pub keys: Vec<Array>,
    /// Per-layer values `[1, kv_heads, rows, head_dim]` (evaluated contiguous leaf arrays).
    pub values: Vec<Array>,
    /// Next sequence position past the snapshotted context (`reused_len`).
    pub next: i32,
}

impl BlockDraftPrefixSnapshot {
    /// Compact byte footprint held in the snapshot's key/value arrays.
    pub fn bytes(&self) -> u64 {
        self.keys
            .iter()
            .chain(&self.values)
            .map(|a| a.nbytes() as u64)
            .sum()
    }

    /// Context rows stored in this snapshot.
    pub fn rows(&self) -> usize {
        self.keys
            .first()
            .map_or(0, |k| k.shape()[2].max(0) as usize)
    }

    /// Target sequence offset aligned with this snapshot (`next_position == reused_len`).
    pub fn next_position(&self) -> i32 {
        self.next
    }

    /// Return a snapshot aligned to `len` (`next == len`), slicing `[0..len]` when this snapshot
    /// retains all rows from position `0` (`rows == next >= len`), or `None` when older rows
    /// inside the draft's window were already evicted before `len`.
    pub(crate) fn slice_to(&self, len: usize) -> Result<Option<Self>> {
        let next = self.next.max(0) as usize;
        if len == next {
            return Ok(Some(self.clone()));
        }
        if len == 0 || len > next {
            return Ok(None);
        }
        let rows = self.rows();
        if rows != next {
            // Sliding-window eviction already dropped rows before `next - rows`; cannot reconstruct
            // an exact full-window snapshot at an earlier prefix length.
            return Ok(None);
        }
        use mlx_layers::exec_policy::MlxExecPolicy;
        use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
        use mlx_rs::ops::indexing::TryIndexOp;
        let end = len as i32;
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut values = Vec::with_capacity(self.values.len());
        for (k, v) in self.keys.iter().zip(&self.values) {
            keys.push(k.try_index((.., .., 0..end, ..))?);
            values.push(v.try_index((.., .., 0..end, ..))?);
        }
        MlxExecPolicy::new().materialize_all(keys.iter().chain(&values))?;
        Ok(Some(Self {
            identity: self.identity.clone(),
            keys,
            values,
            next: end,
        }))
    }

    /// Synthetic snapshot for non-inference prefix-cache accounting & isolation unit tests.
    #[cfg(test)]
    pub(crate) fn dummy_for_test(
        identity: BlockDraftIdentity,
        layers: usize,
        kv_heads: usize,
        rows: usize,
        head_dim: usize,
        next: i32,
    ) -> Self {
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        if rows > 0 {
            let shape = [1, kv_heads as i32, rows as i32, head_dim as i32];
            for _ in 0..layers {
                let k = Array::zeros::<f32>(&shape)
                    .unwrap()
                    .as_dtype(Dtype::Bfloat16)
                    .expect("dummy draft k");
                let v = Array::zeros::<f32>(&shape)
                    .unwrap()
                    .as_dtype(Dtype::Bfloat16)
                    .expect("dummy draft v");
                MlxExecPolicy::new()
                    .materialize_all([&k, &v])
                    .expect("dummy materialize");
                keys.push(k);
                values.push(v);
            }
        }
        Self {
            identity,
            keys,
            values,
            next,
        }
    }
}

/// The context-writing half of a draft: `fc`, `hidden_norm` and each layer's key/value side.
pub(crate) struct ContextWriter<'a> {
    pub(crate) cfg: &'a BlockDraftConfig,
    pub(crate) rope: &'a Rope,
    pub(crate) fc: &'a Projection,
    pub(crate) hidden_norm: &'a Array,
    pub(crate) layers: Vec<&'a DraftLayer>,
}

impl ContextWriter<'_> {
    /// Append target rows `taps` `[1, n, tap_width]` — positions `ctx.next..` — to the context,
    /// then drop rows no later block can see.
    pub(crate) fn append(&self, ctx: &mut BlockDraftContext, taps: &Array) -> Result<()> {
        let cfg = self.cfg;
        let n = taps.shape()[1];
        if n == 0 {
            return Ok(());
        }
        // A row older than the window can never be seen again: feed only the last ones.
        let taps = match cfg.context_rows() {
            Some(keep) if n > keep as i32 => rows_from(taps, n - keep as i32, 1)?,
            _ => taps.clone(),
        };
        let fed = taps.shape()[1];
        let skipped = n - fed;
        let fc = product(self.fc, &bf16(&taps)?)?;
        let x = draft_norm(cfg, &fc, self.hidden_norm)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::context(&fc, &x);

        let (cos, sin) = self
            .rope
            .cos_sin(fed, ctx.next + skipped, draft_rope_dtype(cfg))?;
        let kv = cfg.num_key_value_heads;
        let mut keys = Vec::with_capacity(self.layers.len());
        let mut values = Vec::with_capacity(self.layers.len());
        // The rows of the old context that a later block can still see.
        let kept = match cfg.context_rows() {
            Some(keep) => ctx.rows().min(keep as i32 - fed),
            _ => ctx.rows(),
        };
        let rows = kept + fed;
        let room = kv_room(cfg, rows, 0);
        for (i, layer) in self.layers.iter().enumerate() {
            let k = draft_norm(
                cfg,
                &heads(cfg, &product(&layer.k_proj, &x)?, kv)?,
                &layer.k_norm,
            )?;
            let rotated = rotate(cfg, &k, &cos, &sin)?;
            let v = heads(cfg, &product(&layer.v_proj, &x)?, kv)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::context_layer(i, &k, &rotated, &v);
            let k = rotated.transpose_axes(&[0, 2, 1, 3])?;
            let v = v.transpose_axes(&[0, 2, 1, 3])?;
            if i == 0 && glimmer_arithmetic(cfg) {
                let block = cfg.block_size as i32;
                let joined = kv_room(cfg, rows + block, block);
                crate::decode::step_memory::before_draft_keys(room as u64, joined as u64)?;
            }
            let (mut k, mut v) = (vec![k], vec![v]);
            if kept > 0 {
                let old = ctx.rows() - kept..ctx.rows();
                k.insert(0, ctx.keys[i].try_index((.., .., old.clone(), ..))?);
                v.insert(0, ctx.values[i].try_index((.., .., old, ..))?);
            }
            keys.push(join_rows(k, room)?);
            values.push(join_rows(v, room)?);
        }
        ctx.keys = keys;
        ctx.values = values;
        ctx.rows = rows;
        ctx.next += n;
        Ok(())
    }
}

fn proposal_rows(shape: &[i32], n: usize) -> Result<(i32, i32)> {
    let t = *shape
        .get(1)
        .ok_or_else(|| Error::Msg("block draft: missing sequence axis in embeddings".into()))?;
    let n = i32::try_from(n)
        .ok()
        .filter(|&n| n >= 1 && n < t)
        .ok_or_else(|| Error::Msg(format!("block draft: {n} rows scored of a {t}-row block")))?;
    Ok((t, n))
}

/// A loaded block draft in the format its checkpoint's `architectures` names (E2, AC2).
#[derive(Debug)]
pub enum BlockDraft {
    /// Tencent DSpine (`DSpineDraftModel`).
    DSpine(DSpineDraft),
    /// Inco DFlash2 (`DFlash2DraftModel`).
    DFlash2(DFlash2Draft),
}

impl BlockDraft {
    /// Load the draft in `dir` at `precision` in the format `cfg` was parsed as. The caller checks
    /// the config against its target first ([`BlockDraftConfig::mismatches`]).
    pub fn load(
        dir: &std::path::Path,
        cfg: BlockDraftConfig,
        precision: BlockDraftPrecision,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        match cfg.format {
            BlockDraftFormat::DSpine => DSpineDraft::load(dir, cfg, precision).map(Self::DSpine),
            BlockDraftFormat::DFlash2 => DFlash2Draft::load(dir, cfg, precision).map(Self::DFlash2),
        }
    }

    /// Build the exact sealed BF16 or original INT4 W4A16 assistant.
    /// The normal target provider admits/qualifies this route separately.
    pub fn load_glimmer(
        draft: &core_llm::glimmer::draft::VerifiedDraft,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        DFlash2Draft::load_glimmer(draft).map(Self::DFlash2)
    }

    pub fn glimmer_identity(&self) -> Option<&core_llm::glimmer::draft::DraftIdentity> {
        match self {
            Self::DFlash2(draft) => draft.official.as_ref(),
            Self::DSpine(_) => None,
        }
    }

    /// Original source load accounting plus the shared Metal pacing allowance.
    pub fn glimmer_load_bytes(plan: &core_llm::glimmer::draft::DraftPlan) -> Option<u64> {
        if plan.backend() != core_llm::DecodeBackend::Mlx {
            return None;
        }
        plan.load_bytes()
            .checked_add(crate::primitives::weights::MATERIALIZE_PACE_SLACK_BYTES)
    }

    /// The draft's own request, which holds three copies of the context's K/V, plus the block's rows
    /// in the copy that a block joins them to, plus [`Self::glimmer_block_bytes`].
    pub fn glimmer_request_bytes(
        plan: &core_llm::glimmer::draft::DraftPlan,
        max_new_tokens: u32,
    ) -> Option<u64> {
        let (_, key) = plan.step_bytes()?;
        plan.request_bytes(max_new_tokens)?
            .checked_add(key.checked_mul(plan.config().block_size as u64)?)?
            .checked_add(Self::glimmer_block_bytes(plan, max_new_tokens)?)
    }

    /// The FP32 kernel projections of one proposed block. No prefill holds them, and they are gone
    /// before the target verifies the block. The kernels read the BF16 weight and hold only the
    /// copies of split rows, for the whole lazily built block. With them switched off, MLX widens
    /// the weight, and each norm evaluates the block so far (`rms_norm_vector`), so one widened
    /// projection is live at a time.
    pub(crate) fn glimmer_block_bytes(
        plan: &core_llm::glimmer::draft::DraftPlan,
        max_new_tokens: u32,
    ) -> Option<u64> {
        let rows = u64::from(max_new_tokens.min(plan.config().max_depth())) + 1;
        let tensors = plan.tensors();
        let shapes = tensors
            .iter()
            .filter(|(name, _)| name.ends_with(".kernel_projection.weight"))
            .map(|(_, (_, shape))| (shape[0] as u64, shape[1] as u64));
        if crate::switches::GDN_KERNEL.enabled() {
            Some(
                shapes
                    .map(|(out, input)| rows * (2 * input + 4 * out))
                    .sum(),
            )
        } else {
            shapes
                .map(|(out, input)| 4 * (out * input + rows * (input + out)))
                .max()
        }
    }

    /// The parsed config.
    pub fn config(&self) -> &BlockDraftConfig {
        match self {
            Self::DSpine(d) => d.config(),
            Self::DFlash2(d) => d.config(),
        }
    }

    /// Generic conversion precision. Exact Glimmer storage is identified by `glimmer_identity`.
    pub fn precision(&self) -> Option<BlockDraftPrecision> {
        match self {
            Self::DSpine(d) => d.precision(),
            Self::DFlash2(d) => d.precision(),
        }
    }

    /// Draft fingerprint for prefix-cache compatibility checks.
    pub fn identity(&self) -> &BlockDraftIdentity {
        match self {
            Self::DSpine(d) => d.identity(),
            Self::DFlash2(d) => d.identity(),
        }
    }

    /// Exact snapshot byte footprint for a context covering `len` positions (clamped to window).
    pub fn snapshot_bytes_for_len(&self, len: usize) -> Option<u64> {
        let cfg = self.config();
        let rows = cfg.context_rows().map_or(len, |w| len.min(w));
        (rows as u64)
            .checked_mul(2)?
            .checked_mul(cfg.num_hidden_layers as u64)?
            .checked_mul(cfg.num_key_value_heads as u64)?
            .checked_mul(cfg.head_dim as u64)?
            .checked_mul(2)
    }

    /// Copy and materialize a compact [`BlockDraftPrefixSnapshot`] holding only active context rows.
    pub fn snapshot_context(&self, ctx: &BlockDraftContext) -> Result<BlockDraftPrefixSnapshot> {
        let mut keys = Vec::with_capacity(ctx.keys.len());
        let mut values = Vec::with_capacity(ctx.values.len());
        for i in 0..ctx.keys.len() {
            if let Some((k, v)) = ctx.layer(i)? {
                keys.push(crate::primitives::contiguous(&k)?);
                values.push(crate::primitives::contiguous(&v)?);
            }
        }
        MlxExecPolicy::new().materialize_all(keys.iter().chain(&values))?;
        Ok(BlockDraftPrefixSnapshot {
            identity: self.identity().clone(),
            keys,
            values,
            next: ctx.next,
        })
    }

    /// Restore a live [`BlockDraftContext`] from a matching [`BlockDraftPrefixSnapshot`].
    pub fn restore_context(&self, snap: &BlockDraftPrefixSnapshot) -> Result<BlockDraftContext> {
        if snap.identity != *self.identity() {
            return Err(Error::Msg(
                "block draft prefix snapshot identity mismatch".into(),
            ));
        }
        if snap.keys.len() != snap.values.len() {
            return Err(Error::Msg(
                "block draft prefix snapshot has mismatched key/value layer counts".into(),
            ));
        }
        let expected_layers = self.config().num_hidden_layers;
        if !snap.keys.is_empty() && snap.keys.len() != expected_layers {
            return Err(Error::Msg(format!(
                "block draft prefix snapshot has {} layers, expected {expected_layers}",
                snap.keys.len()
            )));
        }
        let mut keys = snap.keys.clone();
        let mut values = snap.values.clone();
        if let Some(keep) = self.config().context_rows() {
            let rows = snap.rows();
            if rows > keep {
                let start = (rows - keep) as i32;
                for (k, v) in keys.iter_mut().zip(&mut values) {
                    *k = rows_from(k, start, 2)?;
                    *v = rows_from(v, start, 2)?;
                }
            }
        }
        Ok(BlockDraftContext {
            rows: keys.first().map_or(0, |k| k.shape()[2]),
            keys,
            values,
            next: snap.next,
        })
    }

    /// Whether a block row sees only the block rows before it: DSpine always, DFlash2 when its
    /// checkpoint says `is_causal` (the one for Qwen4 does. In those for Qwen3.8 every row sees the
    /// whole block, so a shorter block changes every row's output).
    pub fn causal(&self) -> bool {
        !matches!(
            self.config().head,
            BlockDraftHead::DFlash2 { causal: false, .. }
        )
    }

    /// An empty context at absolute position `start`.
    pub fn new_context(&self, start: i32) -> BlockDraftContext {
        BlockDraftContext::new(start)
    }

    /// Append target rows `taps` `[1, n, tap_width]` to the context (`ContextWriter::append`).
    pub fn append_context(&self, ctx: &mut BlockDraftContext, taps: &Array) -> Result<()> {
        match self {
            Self::DSpine(d) => d.append_context(ctx, taps),
            Self::DFlash2(d) => d.append_context(ctx, taps),
        }
    }

    /// One proposal for the block `embeds` `[1, T, hidden]` (the target's embedding of
    /// `[anchor, mask × (T - 1)]`), scoring its first `n` draft rows (`1 <= n <= T - 1`; the rest
    /// only condition a non-causal block, and a causal DSpine block scores all `T - 1`): each
    /// scored row's candidate ids, ascending, `[n, K]` i32, and their `[n, K, K]` f32 scores —
    /// row `i`'s candidates scored for each candidate sender of row `i - 1` (row 0's sender is
    /// the anchor, the same for every sender column). `head` is the target's LM head over
    /// normalized rows; `head_rows` gathers its dense rows.
    pub fn propose(
        &self,
        ctx: &BlockDraftContext,
        embeds: &Array,
        n: usize,
        anchor: i32,
        head: &dyn Fn(&Array) -> Result<Array>,
        head_rows: &dyn Fn(&Array) -> Result<Array>,
    ) -> Result<(Array, Array)> {
        let (t, n) = proposal_rows(embeds.shape(), n)?;
        match self {
            // Causal: the proposer runs only the rows it scores.
            Self::DSpine(_) if n != t - 1 => Err(Error::Msg(format!(
                "block draft: a causal draft scores its whole block ({} rows), not {n}",
                t - 1
            ))),
            Self::DSpine(d) => d.table(&d.block(ctx, embeds, anchor)?, anchor, head, head_rows),
            Self::DFlash2(d) => {
                let rows = d.block(ctx, embeds)?;
                let rows = if n == t - 1 {
                    rows
                } else {
                    rows.take_axis(&Array::arange::<i32, i32>(0, n, None)?, 0)?
                };
                d.table(&rows, anchor, head)
            }
        }
    }

    /// On-device plain-greedy linear proposal (SW-7353 AC1): walks `[n, K]` candidates and
    /// `[n, K, K]` table strictly on-device (`[1, n]` `Int32`) without synchronizing or copying
    /// candidates/table back to the host.
    pub fn propose_device(
        &self,
        ctx: &BlockDraftContext,
        embeds: &Array,
        n: usize,
        anchor: i32,
        head: &dyn Fn(&Array) -> Result<Array>,
        head_rows: &dyn Fn(&Array) -> Result<Array>,
    ) -> Result<Array> {
        let (cand, table) = self.propose(ctx, embeds, n, anchor, head, head_rows)?;
        greedy_chain_device(&cand, &table)
    }
}

/// Walk `cand` (`[n, K] Int32`, ascending per row) and `table` (`[n, K, K] Float32`) on-device
/// into the greedy linear path `[1, n] Int32`, matching host `sample_among` tie-breaking cleanly.
pub(crate) fn greedy_chain_device(cand: &Array, table: &Array) -> Result<Array> {
    let cs = cand.shape();
    let ts = table.shape();
    if cs.len() != 2 || ts.len() != 3 || ts[0] != cs[0] || ts[1] != cs[1] || ts[2] != cs[1] {
        return Err(Error::Msg(format!(
            "greedy_chain_device: mismatched shapes cand={cs:?} table={ts:?}"
        )));
    }
    let (n, k) = (cs[0], cs[1]);
    if n <= 0 || k <= 0 {
        return Ok(Array::zeros::<i32>(&[1, 0])?);
    }
    let cand_i32 = if cand.dtype() == Dtype::Int32 {
        cand.clone()
    } else {
        cand.as_dtype(Dtype::Int32)?
    };
    let table_f32 = if table.dtype() == Dtype::Float32 {
        table.clone()
    } else {
        f32(table)?
    };
    let stream = Stream::task_local_or_default();
    if crate::primitives::stream_is_gpu(&stream) {
        let cand_c = crate::primitives::contiguous(&cand_i32)?;
        let table_c = crate::primitives::contiguous(&table_f32)?;
        const SOURCE: &str = r#"
        if (thread_position_in_grid.x != 0) return;
        int sender = 0;
        for (int row = 0; row < N; row++) {
            const device float* scores = table + (row * K + sender) * K;
            int best_col = 0;
            float best_val = scores[0];
            for (int col = 1; col < K; col++) {
                float v = scores[col];
                if (v > best_val || (isnan(best_val) && !isnan(v))) {
                    best_val = v;
                    best_col = col;
                }
            }
            out[row] = cand[row * K + best_col];
            sender = best_col;
        }
"#;
        thread_local! {
            static KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
                const { std::cell::OnceCell::new() };
        }
        mlx_layers::exec_policy::prepare_retained_compilation_thread();
        let mut outputs = KERNEL.with(|cell| -> Result<Vec<Array>> {
            let kernel = cell
                .get_or_init(|| {
                    MetalKernel::with_options(
                        "sc_block_draft_greedy_chain_v1",
                        &["cand", "table"],
                        &["out"],
                        SOURCE,
                        "",
                        true,
                        false,
                    )
                    .map_err(|e| e.to_string())
                })
                .as_ref()
                .map_err(|e| Error::Msg(format!("block_draft greedy_chain kernel: {e}")))?;
            Ok(kernel
                .apply()
                .inputs([&cand_c, &table_c])
                .output_shape([1, n], Dtype::Int32)
                .template_arg("N", n)
                .template_arg("K", k)
                .launch(
                    "sc_block_draft_greedy_chain_v1",
                    &[&cand_c, &table_c],
                    [1, 1, 1],
                    [1, 1, 1],
                )?
                .run_device(&stream)?)
        })?;
        return outputs.pop().ok_or_else(|| {
            Error::Msg("block_draft greedy_chain kernel returned no output".into())
        });
    }
    greedy_chain_ops(&cand_i32, &table_f32, n)
}

pub(crate) fn greedy_chain_ops(cand: &Array, table: &Array, n: i32) -> Result<Array> {
    let mut sender = Array::from_int(0i32);
    let mut picked = Vec::with_capacity(n as usize);
    for row in 0..n {
        let row_table = table.try_index(row)?;
        let scores = row_table.take_axis(&sender.reshape(&[1])?, 0)?;
        let chosen = argmax_axis(&scores, -1, None)?
            .reshape(&[])?
            .as_dtype(Dtype::Int32)?;
        let cand_row = cand.try_index(row)?;
        let tok = cand_row.take_axis(&chosen.reshape(&[1])?, 0)?;
        picked.push(tok);
        sender = chosen;
    }
    let refs: Vec<&Array> = picked.iter().collect();
    Ok(concatenate_axis(&refs, 0)?.reshape(&[1, n])?)
}

/// Build a quantized draft-only shadow `lm_head` over a dense BF16 target head projection
/// (respecting `tie_word_embeddings`), returning `Ok(None)` if `head` is not dense/unadapted.
/// Shared by both [`crate::models::Qwen35Model`] and [`crate::models::CausalLm`] so target
/// verification remains unmodified dense BF16 (SW-7353 AC2 / SW-7413).
pub(crate) fn build_draft_shadow_lm_head(
    head: &Projection,
    precision: core_llm::BlockDraftPrecision,
) -> Result<Option<Projection>> {
    use mlx_layers::exec_policy::MlxExecPolicy;
    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
    let dense = match head {
        Projection::Dense { weight, bias } => Some((weight.clone(), bias.clone())),
        Projection::Adapted(a) if !a.is_quantized() && a.adapters().is_empty() => {
            match Projection::from_adaptable_linear(a)? {
                Projection::Dense { weight, bias } => Some((weight, bias)),
                _ => None,
            }
        }
        _ => None,
    };
    let Some((weight, bias)) = dense else {
        return Ok(None);
    };
    let shape = weight.shape();
    if shape.len() != 2 {
        return Err(Error::Config(format!(
            "draft shadow lm_head requires a rank-2 weight, got {shape:?}"
        )));
    }
    let (vocab, hidden) = (shape[0] as usize, shape[1] as usize);
    let group_size = core_llm::BLOCK_DRAFT_GROUP_SIZE as i32;
    if !hidden.is_multiple_of(group_size as usize) {
        return Err(Error::Config(format!(
            "draft shadow lm_head hidden width {hidden} is not divisible by group size {group_size}"
        )));
    }
    let bits = precision.bits() as i32;
    let chunk_rows = core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS.max(1);
    let exec = MlxExecPolicy::new();
    let proj = if vocab <= chunk_rows {
        let p = Projection::load_with_bias(
            weight,
            bias,
            Some(QuantSpec {
                group_size,
                bits,
                grid: crate::primitives::projection::QuantGrid::Computed,
            }),
        )?;
        let mut arrs = Vec::new();
        p.push_arrays(&mut arrs);
        exec.materialize_all(arrs.iter())?;
        p
    } else {
        let mut w_chunks = Vec::new();
        let mut s_chunks = Vec::new();
        let mut b_chunks = Vec::new();
        for start in (0..vocab).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(vocab);
            let slice = weight.try_index((start as i32..end as i32, ..))?;
            let q = crate::primitives::QuantizedLinear::quantize(&slice, group_size, bits, None)?;
            exec.materialize_all([&q.weight, &q.scales, &q.biases])?;
            w_chunks.push(q.weight);
            s_chunks.push(q.scales);
            b_chunks.push(q.biases);
        }
        let w_refs: Vec<&Array> = w_chunks.iter().collect();
        let s_refs: Vec<&Array> = s_chunks.iter().collect();
        let b_refs: Vec<&Array> = b_chunks.iter().collect();
        let w_all = concatenate_axis(&w_refs, 0)?;
        let s_all = concatenate_axis(&s_refs, 0)?;
        let b_all = concatenate_axis(&b_refs, 0)?;
        let spec = QuantSpec {
            group_size,
            bits,
            grid: crate::primitives::projection::QuantGrid::Computed,
        };
        let compute = s_all.dtype();
        let p = Projection::from_quantized_with_bias(w_all, s_all, b_all, bias, spec, compute)?;
        let mut arrs = Vec::new();
        p.push_arrays(&mut arrs);
        exec.materialize_all(arrs.iter())?;
        p
    };
    Ok(Some(proj))
}

#[cfg(test)]
mod proposal_geometry_tests {
    use super::proposal_rows;

    #[test]
    fn malformed_block_embeddings_refuse_before_proposal() {
        for shape in [&[][..], &[16][..]] {
            assert!(proposal_rows(shape, 1).is_err());
        }
        assert_eq!(proposal_rows(&[1, 16, 6656], 1).unwrap(), (16, 1));
        assert_eq!(proposal_rows(&[1, 16, 6656], 15).unwrap(), (16, 15));
        assert!(proposal_rows(&[1, 16, 6656], 0).is_err());
        assert!(proposal_rows(&[1, 16, 6656], 16).is_err());
        assert!(proposal_rows(&[1, 16, 6656], usize::MAX).is_err());
    }
}
