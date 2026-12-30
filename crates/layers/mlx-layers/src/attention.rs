//! Unified MLX backend `AttentionOp` (`SW-6986` / `BACK-2` / `BACK-4`).
//!
//! Single production home for MLX scaled-dot-product attention across both media (`mlx-gen*`) and
//! LLM (`mlx-llm`) engines:
//!
//! - Bounded `[B, H, Sq, D]` SDPA on [`AttnChunkAxis::QueryRows`], [`AttnChunkAxis::Heads`], and
//!   [`AttnChunkAxis::HeadsRecomputed`] (checkpointed training axis, `SW-7097`).
//! - Kernel-aware LLM prefill tiling (`vector` ≤ 8 rows, `full` 2048-row blocks, 256 MiB unfused
//!   tile fallback, sliding-window causal tiles, Gemma-2 softcap, MLA mismatched `q_hd != v_hd`).
//! - Perturbed-Attention Guidance over any contiguous span of query rows (`PagSpan`, with
//!   `PagPrefix` its trailing case; `attend_with_kernel` for family kernels, SW-F405) and
//!   Spatio-Temporal Guidance (`StgBypass`).
//! - Normalized Attention Guidance over packed prompts ([`AttnInputs::with_nag`]).
//! - Structured sparse dispatch seam (`Veda` with automatic dense fallback).
//! - Block-diagonal `cu_seqlens` vision attention (`attend_windowed_cu_seqlens`) and 3-D `[H, S, D]`
//!   attention (`attend_3d_hsd`).
//! - Specialized exact numeric modes: learnable per-head sinks (GPT-OSS), relative-position bias
//!   (T5 / UMT5), `f32`-precise eager (`precise = true`), Gemma-2 soft-cap `f32`-softmax eager,
//!   Apple M5 NAX-safe `f32` GEMV, and MOSS-Image edit `bf16`-rounded eager.
//! - Training activation-checkpoint wrapper (`attend_checkpointed`).

use std::ops::Range;

use mlx_rs::fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask};
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{
    add, broadcast_to, concatenate_axis, divide, exp, gt, logaddexp, logical_and, matmul, max_axes,
    maximum, multiply, pad, sigmoid, softmax_axis, subtract, sum_axes, tanh, which,
};
use mlx_rs::{Array, Dtype};

pub use gen_core::attention::{
    effective_scale, plan_pag_rows, validate_pag_prefix, AttentionBudget, AttentionPlan,
    AttnChunkAxis, AttnKernelPreference, AttnMaskMode, AttnPerturbation, AttnPolicy, AttnScale,
    AttnSparseMode, PagPrefixPlan, PagRows, PagSpan, CONSTRAINED_ATTN_SCORES_BUDGET,
};
pub use gen_core::nag::AttnNag;
use gen_core::runtime::CancelFlag;

use crate::{slice_axis, Error, Result};

/// Disallowed-attention fill for additive causal/sliding masks: a large finite negative avoiding
/// `-inf` propagation through softmax.
pub const MASK_NEG: f32 = -1e30;

/// Max query rows MLX serves with its single-pass *vector* SDPA kernel, and the floor of every
/// chunked prefill tile ([`prefill_tiles`]).
pub const SDPA_MAX_FUSED_QLEN: i32 = 8;

/// Alias of [`SDPA_MAX_FUSED_QLEN`] used by speculative verify depth bounds (sc-24438).
pub const MLX_SDPA_VECTOR_MAX_QLEN: i32 = SDPA_MAX_FUSED_QLEN;

/// MLX 0.32 serves `q_len <= 8` with its vector kernel only while `q_len * gqa_factor <= 32`.
pub const SDPA_VECTOR_MAX_QUERY_HEAD_ROWS: i32 = 32;

/// Maximum query rows left in one unevaluated attention graph on the row-chunk prefill path.
pub const SDPA_EVAL_GROUP_QLEN: i32 = 256;

/// Query rows per fused-full-kernel call in a long prefill (sc-20676).
pub const SDPA_PREFILL_BLOCK_QLEN: i32 = 2048;

/// Budget for one unfused LLM attention tile's transient (scores, softmax, mask copies).
pub const SDPA_UNFUSED_TILE_BUDGET_BYTES: u64 = 256 << 20;
const SDPA_UNFUSED_TILE_COPIES: u64 = 3;
const SDPA_UNFUSED_SCORE_BYTES: u64 = 4;

/// Query tiling for MOSS-Image edit BF16-rounded attention parity.
const EDIT_BF16_QUERY_ROWS: usize = 8;

/// How attention should be masked on MLX.
#[derive(Debug, Clone, Copy)]
pub enum AttnMask<'a> {
    /// No mask (fully bidirectional).
    None,
    /// Implicit bottom-right-aligned causal mask (`offset = k_len - q_len`).
    Causal,
    /// Explicit additive (or boolean) mask broadcast over the score tensor.
    Additive(&'a Array),
    /// Per-query additive mask `[.., Sq, Sk]` narrowed along query-row chunks.
    PerQueryAdditive(&'a Array),
    /// Sliding-window causal mask limited to the `window` most recent keys (inclusive).
    SlidingCausal { window: i32 },
}

impl<'a> AttnMask<'a> {
    /// Extract the underlying array for `Additive` / `PerQueryAdditive` masks.
    pub fn as_array(self) -> Option<&'a Array> {
        match self {
            AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => Some(a),
            AttnMask::None | AttnMask::Causal | AttnMask::SlidingCausal { .. } => None,
        }
    }
}

/// Complete tensor operand bundle for [`AttentionOp::attend`].
#[derive(Debug, Clone, Copy)]
pub struct AttnInputs<'a> {
    /// Query tensor (`[B, H, Sq, D]`).
    pub q: &'a Array,
    /// Key tensor (`[B, H_kv, Sk, D]`).
    pub k: &'a Array,
    /// Value tensor (`[B, H_kv, Sk, D_v]`).
    pub v: &'a Array,
    /// Masking mode and optional tensor mask.
    pub mask: AttnMask<'a>,
    /// Optional learnable per-head attention sinks `[H]` (GPT-OSS).
    pub sinks: Option<&'a Array>,
    /// Optional additive relative-position bias `[1 | B, H, Sq, Sk]` (T5 / UMT5).
    pub rel_pos_bias: Option<&'a Array>,
    /// Optional Normalized Attention Guidance over packed positive and negative rows.
    pub nag: Option<AttnNag<'a>>,
}

impl<'a> AttnInputs<'a> {
    /// Construct unmasked, dense inputs with no sinks or relative-position bias.
    pub const fn new(q: &'a Array, k: &'a Array, v: &'a Array) -> Self {
        Self {
            q,
            k,
            v,
            mask: AttnMask::None,
            sinks: None,
            rel_pos_bias: None,
            nag: None,
        }
    }

    /// Attach a mask.
    pub const fn with_mask(mut self, mask: AttnMask<'a>) -> Self {
        self.mask = mask;
        self
    }

    /// Attach learnable per-head attention sinks `[H]`.
    pub const fn with_sinks(mut self, sinks: &'a Array) -> Self {
        self.sinks = Some(sinks);
        self
    }

    /// Attach a relative-position attention bias tensor.
    pub const fn with_rel_pos_bias(mut self, rel_pos_bias: &'a Array) -> Self {
        self.rel_pos_bias = Some(rel_pos_bias);
        self
    }

    /// Declare the rows as packed positive and negative conditioning and guide the target rows (see
    /// [`gen_core::nag`]).
    pub const fn with_nag(mut self, nag: AttnNag<'a>) -> Self {
        self.nag = Some(nag);
        self
    }
}

/// Observation counters for the most recent bounded attention call (`QueryRows` / `Heads`).
pub mod chunk_probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LAST_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);
    static LAST_HEAD_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);

    /// Query-row chunks run by the most recent bounded attention call (`1` = unchunked).
    pub fn last_chunk_count() -> usize {
        LAST_CHUNK_COUNT.load(Ordering::Relaxed)
    }

    /// Head chunks run by the most recent head-bounded attention call (`1` = did not split heads).
    pub fn last_head_chunk_count() -> usize {
        LAST_HEAD_CHUNK_COUNT.load(Ordering::Relaxed)
    }

    /// Reset both counters so stale values cannot satisfy an assertion.
    pub fn reset() {
        LAST_CHUNK_COUNT.store(0, Ordering::Relaxed);
        LAST_HEAD_CHUNK_COUNT.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_chunk_count(n: usize) {
        LAST_CHUNK_COUNT.store(n, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_head_chunk_count(n: usize) {
        LAST_HEAD_CHUNK_COUNT.store(n, Ordering::Relaxed);
    }
}

/// Expand grouped-query KV heads `[B, H_kv, S, D]` -> `[B, H_kv * groups, S, D]`.
pub fn repeat_kv(x: &Array, groups: i32) -> Result<Array> {
    if groups == 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    let (b, hkv, s, hd) = (sh[0], sh[1], sh[2], sh[3]);
    let expanded = x.expand_dims(2)?;
    let broad = broadcast_to(&expanded, &[b, hkv, groups, s, hd])?;
    Ok(broad.reshape(&[b, hkv * groups, s, hd])?)
}

/// Logit soft-cap `cap * tanh(x / cap)` (Gemma-2), dtype-preserving.
pub fn soft_cap(x: &Array, cap: f32) -> Result<Array> {
    let inv = Array::from_f32(1.0 / cap).as_dtype(x.dtype())?;
    let c = Array::from_f32(cap).as_dtype(x.dtype())?;
    let capped = tanh(&multiply(x, &inv)?)?;
    Ok(multiply(&capped, &c)?)
}

/// `gqa_factor = q_heads / kv_heads` as MLX derives it.
#[inline]
pub fn gqa_factor(hq: i32, hkv: i32) -> i32 {
    (hq / hkv.max(1)).max(1)
}

/// Whether MLX 0.32's fused *full* (steel / NAX) kernel serves `q_len > 8` at these head dims.
#[inline]
pub fn fused_full_kernel_serves(q_head_dim: i32, v_head_dim: i32) -> bool {
    q_head_dim == v_head_dim && matches!(q_head_dim, 64 | 80 | 128)
}

/// Whether MLX 0.32's *vector* kernel serves `<= 8`-row chunks of this shape.
#[inline]
pub fn vector_kernel_serves(q_head_dim: i32, v_head_dim: i32, gqa: i32) -> bool {
    let head_dim = (q_head_dim == v_head_dim && matches!(q_head_dim, 64 | 96 | 128 | 256))
        || (q_head_dim == 192 && v_head_dim == 128);
    head_dim && gqa <= SDPA_VECTOR_MAX_QUERY_HEAD_ROWS
}

/// The widest speculative verify (`1 + depth` rows) served in one fused vector call (sc-24438).
#[inline]
pub fn vector_verify_rows(hq: i32, hkv: i32, qd: i32, vd: i32) -> i32 {
    let gqa = gqa_factor(hq, hkv);
    if vector_kernel_serves(qd, vd, gqa) {
        MLX_SDPA_VECTOR_MAX_QLEN.min(SDPA_VECTOR_MAX_QUERY_HEAD_ROWS / gqa)
    } else {
        SDPA_MAX_FUSED_QLEN
    }
}

// Bound one FP32 score plane to 8 MiB, except for a single wider
// query. The grouped teacher processes at most 128 queries together.
const GROUPED_SCORE_PLANE: u64 = 8 << 20;
/// A step widens K/V to a multiple of this many keys. MLX reuses a freed buffer only if it is at
/// least as large, so K/V that grow with every token would leave a buffer behind for each page.
pub const GROUPED_KEY_BLOCK: u64 = 256;
fn grouped_query_rows(heads: u64, width: u64) -> u64 {
    let row = heads.saturating_mul(width).saturating_mul(4);
    (GROUPED_SCORE_PLANE / row.max(1)).clamp(1, 128)
}

/// Query tiles `[start, end)`, in the groups that are evaluated together.
/// `by_row` makes each row its own tile, whose key slice is then exactly the
/// one an ordinary one-token step reads.
fn grouped_tiles(rows: i32, heads: u64, width: u64, by_row: bool) -> Vec<Vec<(i32, i32)>> {
    let group = grouped_query_rows(heads, width) as usize;
    (0..rows)
        .step_by(group)
        .map(|start| {
            let end = start.saturating_add(group as i32).min(rows);
            if by_row {
                (start..end).map(|row| (row, row + 1)).collect()
            } else {
                vec![(start, end)]
            }
        })
        .collect()
}

/// The K/V part of [`grouped_fp32_workspace`]: FP32 K/V and a contiguous copy, or a step's BF16 and
/// FP32 K/V over whole key blocks if those are larger.
pub fn grouped_fp32_key_bytes(width: u64, kv: u64, dim: u64) -> Option<u64> {
    let row = kv.checked_mul(dim)?;
    let blocks = width
        .div_ceil(GROUPED_KEY_BLOCK)
        .checked_mul(GROUPED_KEY_BLOCK)?;
    let copied = width.checked_mul(row)?.checked_mul(4 * 4)?;
    Some(copied.max(blocks.checked_mul(row)?.checked_mul(3 * 4)?))
}

/// Per sequence. Include mask, raw/scaled/masked scores, softmax and a
/// contiguous layout copy, plus K/V and query/result casts and layouts.
/// Round the plane budget up to a whole row for very long contexts.
pub fn grouped_fp32_workspace(rows: u64, width: u64, heads: u64, kv: u64, dim: u64) -> Option<u64> {
    let tile = rows.min(128);
    let plane = width.checked_mul(heads)?.checked_mul(4)?;
    let scores = plane.checked_mul(tile)?.min(GROUPED_SCORE_PLANE.max(plane));
    let cache = grouped_fp32_key_bytes(width, kv, dim)?;
    let queries = tile
        .checked_mul(heads)?
        .checked_mul(dim)?
        .checked_mul(4 * 4)?;
    scores
        .checked_mul(6)?
        .checked_add(cache)?
        .checked_add(queries)
}

/// Rows per unfused tile under [`SDPA_UNFUSED_TILE_BUDGET_BYTES`], floored at [`SDPA_MAX_FUSED_QLEN`].
pub fn unfused_tile_rows(heads: i32, k_len: i32) -> i32 {
    let per_row = (heads.max(1) as u64)
        * (k_len.max(1) as u64)
        * SDPA_UNFUSED_SCORE_BYTES
        * SDPA_UNFUSED_TILE_COPIES;
    let rows = SDPA_UNFUSED_TILE_BUDGET_BYTES / per_row;
    rows.clamp(SDPA_MAX_FUSED_QLEN as u64, i32::MAX as u64) as i32
}

/// The `(rows, eval_rows)` prefill tiling, or `None` for a single call.
pub fn prefill_tiles(
    q_len: i32,
    heads: i32,
    kv_heads: i32,
    q_head_dim: i32,
    v_head_dim: i32,
    k_len: i32,
) -> Option<(i32, i32)> {
    let gqa = gqa_factor(heads, kv_heads);
    if q_len <= SDPA_MAX_FUSED_QLEN {
        let rows = (SDPA_VECTOR_MAX_QUERY_HEAD_ROWS / gqa).clamp(1, SDPA_MAX_FUSED_QLEN);
        let vector_tiles = vector_kernel_serves(q_head_dim, v_head_dim, gqa) && q_len > rows;
        return vector_tiles.then_some((rows, SDPA_EVAL_GROUP_QLEN));
    }
    if fused_full_kernel_serves(q_head_dim, v_head_dim) {
        return Some((SDPA_PREFILL_BLOCK_QLEN, SDPA_PREFILL_BLOCK_QLEN));
    }
    if vector_kernel_serves(q_head_dim, v_head_dim, gqa) {
        let rows = (SDPA_VECTOR_MAX_QUERY_HEAD_ROWS / gqa).clamp(1, SDPA_MAX_FUSED_QLEN);
        return Some((rows, SDPA_EVAL_GROUP_QLEN));
    }
    let rows = unfused_tile_rows(heads, k_len);
    (rows < q_len).then_some((rows, rows))
}

/// Upper bound on the attention transient materialized by one LLM prefill tile.
pub fn prefill_attention_tile_bytes(
    prompt: u64,
    query_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    score_element_bytes: u64,
) -> Option<u64> {
    let narrow = |v: u64| i32::try_from(v).ok();
    let (heads, kv, hd) = (narrow(query_heads)?, narrow(kv_heads)?, narrow(head_dim)?);
    let q_len = i32::try_from(prompt).unwrap_or(i32::MAX);
    match prefill_tiles(q_len, heads, kv, hd, hd, q_len) {
        Some((rows, _)) if fused_full_kernel_serves(hd, hd) => prompt
            .checked_mul(prompt.min(rows as u64))?
            .checked_mul(score_element_bytes),
        tiles => {
            let rows = tiles.map_or(prompt, |(rows, _)| prompt.min(rows as u64));
            prompt
                .checked_mul(rows)?
                .checked_mul(query_heads)?
                .checked_mul(score_element_bytes)?
                .checked_mul(3)
        }
    }
}

/// Pre-sc-24442 routing table for comparison and fallback when `sdpa_kernel_routing == false`.
pub fn pre_sc24442_route(queries: &Array) -> Option<(i32, i32)> {
    let (heads, q_len, head_dim) = (queries.shape()[1], queries.shape()[2], queries.shape()[3]);
    (q_len > 8 && heads >= 2 && head_dim >= 64 && (head_dim as u32).is_power_of_two())
        .then_some((8, i32::MAX))
}

/// Resolve the active LLM SDPA tiling route respecting [`core_llm::defaults::MLX`].
pub fn sdpa_route(queries: &Array, keys: &Array, values: &Array) -> Option<(i32, i32)> {
    if !core_llm::defaults::MLX.sdpa_kernel_routing {
        return pre_sc24442_route(queries);
    }
    let (heads, q_len, head_dim) = (queries.shape()[1], queries.shape()[2], queries.shape()[3]);
    let (kv_heads, k_len, v_head_dim) = (keys.shape()[1], keys.shape()[2], values.shape()[3]);
    prefill_tiles(q_len, heads, kv_heads, head_dim, v_head_dim, k_len)
}

/// The additive causal mask `[1, 1, q_len, k_len]` (`0` keep / [`MASK_NEG`] block), bottom-right
/// aligned (`offset = k_len - q_len`).
pub fn causal_mask(q_len: i32, k_len: i32) -> Result<Array> {
    let offset = k_len - q_len;
    let mut data = vec![0f32; (q_len * k_len) as usize];
    for r in 0..q_len {
        for j in 0..k_len {
            if j > offset + r {
                data[(r * k_len + j) as usize] = MASK_NEG;
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, 1, q_len, k_len]))
}

/// The additive sliding-window causal mask `[1, 1, q_len, k_len]` (`0` keep / [`MASK_NEG`] block),
/// bottom-right aligned.
pub fn sliding_causal_mask(q_len: i32, k_len: i32, window: i32) -> Result<Array> {
    if window <= 0 {
        return Err(Error::Msg(format!(
            "sliding_causal_mask: window must be positive, got {window}"
        )));
    }
    let offset = k_len - q_len;
    let mut data = vec![0f32; (q_len * k_len) as usize];
    for r in 0..q_len {
        let pos = offset + r;
        for j in 0..k_len {
            let delta = pos - j;
            if !(0..window).contains(&delta) {
                data[(r * k_len + j) as usize] = MASK_NEG;
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, 1, q_len, k_len]))
}

/// The additive symmetric **bidirectional** sliding-window mask `[1, 1, q_len, k_len]` (`0` keep
/// / [`MASK_NEG`] block): query row `r` (aligned at `offset + r`) attends key `j` iff
/// `|(offset + r) - j| < window` (matches Gemma 4 `use_bidirectional_attention: "all"`, where
/// `window` is already the exclusive half-window bound `raw_window / 2 + 1`).
pub fn sliding_bidirectional_mask(q_len: i32, k_len: i32, window: i32) -> Result<Array> {
    if window <= 0 {
        return Err(Error::Msg(format!(
            "sliding_bidirectional_mask: window must be positive, got {window}"
        )));
    }
    let offset = k_len - q_len;
    let mut data = vec![0f32; (q_len * k_len) as usize];
    for r in 0..q_len {
        let pos = offset + r;
        for j in 0..k_len {
            if (pos - j).abs() >= window {
                data[(r * k_len + j) as usize] = MASK_NEG;
            }
        }
    }
    Ok(Array::from_slice(&data, &[1, 1, q_len, k_len]))
}

/// For sliding-window rows `[c0, c1)` after `offset` cached keys: `(first, start, end)`.
pub fn sliding_tile_keys(offset: i32, c0: i32, c1: i32, window: i32) -> (i32, i32, i32) {
    let first = offset + c0;
    (first, (first - window + 1).max(0), offset + c1)
}

/// Additive sliding-window mask tile `[1, 1, rows, keys]` built on device.
pub fn sliding_mask_tile(
    first: i32,
    rows: i32,
    key0: i32,
    keys: i32,
    window: i32,
    dtype: Dtype,
) -> Result<Array> {
    let q_pos = Array::from_slice(&(first..first + rows).collect::<Vec<i32>>(), &[rows, 1]);
    let k_pos = Array::from_slice(&(key0..key0 + keys).collect::<Vec<i32>>(), &[1, keys]);
    let causal = k_pos.le(&q_pos)?;
    let recent = k_pos.gt(&subtract(&q_pos, Array::from_int(window))?)?;
    let keep = causal.logical_and(&recent)?;
    let zero = Array::from_f32(0.0).as_dtype(dtype)?;
    let blocked = Array::from_f32(MASK_NEG).as_dtype(dtype)?;
    Ok(which(&keep, &zero, &blocked)?.reshape(&[1, 1, rows, keys])?)
}

fn range_index(start: i32, end: i32) -> Array {
    Array::from_slice(&(start..end).collect::<Vec<i32>>(), &[end - start])
}

/// Optional observation callback invoked before each fused MLX SDPA launch.
pub type FusedCallHook<'a> = &'a dyn Fn(&Array, &Array, &Array);

/// Single production MLX attention operator (`BACK-2`).
pub struct AttentionOp;

/// The launches `build` of `rows` rows, `step` at a time, joined along the rows. If there are several, each
/// has a command buffer of its own, at most one is unfinished while the next is built, and `check` can stop
/// the pass before any of them.
fn submit_parts(
    rows: i32,
    step: i32,
    check: impl Fn() -> Result<()>,
    build: impl Fn(std::ops::Range<i32>) -> Result<Array>,
) -> Result<Array> {
    let mut unfinished = crate::exec_policy::Unfinished::new(1);
    let mut parts = Vec::new();
    for first in (0..rows).step_by(step as usize) {
        check()?;
        let out = build(first..first.saturating_add(step).min(rows))?;
        if step < rows {
            unfinished.submit([&out], &out)?;
        }
        parts.push(out);
    }
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    Ok(concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2)?)
}

impl AttentionOp {
    /// Multi-query attention over a caller-bounded shortlist. Each row owns
    /// its own keys; all query heads in that row share one physical KV bank.
    /// Scores and softmax stay FP32. Only probabilities and PV round to BF16.
    /// A true entry in `future` excludes the corresponding key.
    pub fn attend_gathered_rows(
        query: &Array,
        keys_t: &Array,
        values: &Array,
        future: &Array,
        scale: f32,
    ) -> Result<Array> {
        // A common short prefix can broadcast [D, K] across query rows.
        // The sparse lane instead supplies one [D, K] matrix per row.
        let dots = matmul(
            query.as_dtype(Dtype::Float32)?,
            keys_t.as_dtype(Dtype::Float32)?,
        )?;
        let scaled = multiply(&dots, Array::from_f32(scale))?;
        let scores = which(
            future.expand_dims(1)?,
            Array::from_f32(f32::NEG_INFINITY),
            &scaled,
        )?;
        let weights = softmax_axis(&scores, -1, true)?.as_dtype(Dtype::Bfloat16)?;
        Ok(matmul(&weights, values)?)
    }

    /// Unified entry point dispatching [`AttnInputs`] under [`AttnPolicy`].
    pub fn attend(inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> Result<Array> {
        if let Some(nag) = inputs.nag {
            return crate::nag::attend(nag, inputs, policy);
        }

        if policy.perturbation != AttnPerturbation::None {
            let unperturbed = policy.with_perturbation(AttnPerturbation::None);
            return Self::attend_with_kernel(inputs, policy, |rows| {
                Self::attend(rows, unperturbed)
            });
        }
        let head_dim = inputs.q.shape().last().copied().unwrap_or(0).max(0) as usize;
        let scale = effective_scale(head_dim, policy.scale);

        if let Some(sinks) = inputs.sinks {
            let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
            return Self::attend_sinks_bhsd(
                inputs.q,
                inputs.k,
                inputs.v,
                sinks,
                scale,
                materialized.as_ref(),
            );
        }

        if let Some(bias) = inputs.rel_pos_bias {
            let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
            return Self::attend_rel_pos_bias_bhsd(
                inputs.q,
                inputs.k,
                inputs.v,
                bias,
                scale,
                materialized.as_ref(),
            );
        }

        if matches!(
            policy.chunk_axis,
            AttnChunkAxis::Heads | AttnChunkAxis::HeadsRecomputed
        ) && policy.kernel != AttnKernelPreference::Bf16RoundedEager
        {
            if policy.chunk_axis == AttnChunkAxis::HeadsRecomputed
                && matches!(
                    policy.kernel,
                    AttnKernelPreference::Differentiable
                        | AttnKernelPreference::Auto
                        | AttnKernelPreference::FusedOnly
                        | AttnKernelPreference::AutoF32Scores
                )
                && policy.softcap.is_none()
                && inputs.q.shape().len() == 4
                && inputs.v.shape().len() == 4
                && inputs.q.shape()[3] == inputs.v.shape()[3]
            {
                return Self::attend_bhsd(inputs.q, inputs.k, inputs.v, scale, inputs.mask, policy);
            }
            let (h, h_kv) =
                validate_gqa_head_counts(inputs.q, inputs.k, inputs.v, "AttentionOp::attend")?;
            let qs = inputs.q.shape();
            let (b, sq) = (qs[0], qs[2]);
            let sk = inputs.k.shape()[2];
            let (per_chunk, chunks_heads) = policy.effective_head_chunks(
                b.max(0) as u64,
                h.max(0) as u64,
                sq.max(0) as u64,
                sk.max(0) as u64,
            );
            if chunks_heads {
                return Self::attend_head_chunked(
                    inputs,
                    policy,
                    h,
                    h_kv,
                    (per_chunk.max(1) as i32).min(h),
                );
            }
            chunk_probe::record_head_chunk_count(1);
        }

        match policy.kernel {
            AttnKernelPreference::Bf16RoundedEager => {
                if !matches!(inputs.mask, AttnMask::None) {
                    return Err(Error::Unsupported(
                        "AttentionOp::attend: Bf16RoundedEager does not support attention masks"
                            .into(),
                    ));
                }
                Self::attend_bf16_rounded_bhsd(inputs.q, inputs.k, inputs.v, policy.plan.cancel)
            }
            AttnKernelPreference::EagerPreciseF32 | AttnKernelPreference::Materialized => {
                Self::attend_query_chunked_eager(inputs, scale, policy, |q_c, k_c, v_c, mask_c| {
                    Self::attend_eager_precise_f32_bhsd(
                        q_c,
                        k_c,
                        v_c,
                        scale,
                        mask_c,
                        policy.softcap,
                    )
                })
            }
            AttnKernelPreference::MaterializedF32Scores => {
                Self::attend_query_chunked_eager(inputs, scale, policy, |q_c, k_c, v_c, mask_c| {
                    Self::attend_llm_eager(q_c, k_c, v_c, scale, policy.softcap, mask_c)
                })
            }
            AttnKernelPreference::Differentiable => {
                if policy.chunk_axis == AttnChunkAxis::HeadsRecomputed {
                    Self::attend_bhsd(inputs.q, inputs.k, inputs.v, scale, inputs.mask, policy)
                } else {
                    let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
                    sdpa_unfused_bhsd(inputs.q, inputs.k, inputs.v, scale, materialized.as_ref())
                }
            }
            AttnKernelPreference::Auto
            | AttnKernelPreference::FusedOnly
            | AttnKernelPreference::AutoF32Scores => {
                if policy.softcap.is_some()
                    || (inputs.q.shape().len() == 4
                        && inputs.v.shape().len() == 4
                        && inputs.q.shape()[3] != inputs.v.shape()[3])
                {
                    return Self::attend_llm_capped(
                        inputs.q,
                        inputs.k,
                        inputs.v,
                        scale,
                        policy.softcap,
                        inputs.mask,
                    );
                }
                Self::attend_bhsd(inputs.q, inputs.k, inputs.v, scale, inputs.mask, policy)
            }
        }
    }

    /// Subdivide eager materialized kernels (`Materialized`, `EagerPreciseF32`,
    /// `MaterializedF32Scores`) along query rows whenever `policy.plan.budget` bounds the
    /// `[B, H, Sq, Sk]` score matrix (including inner head chunks where one head still exceeds
    /// the budget), matching `gen_core::attention::price_r3_attention` and Candle's materialized
    /// paths.
    fn attend_query_chunked_eager<F>(
        inputs: AttnInputs<'_>,
        _scale: f32,
        policy: AttnPolicy<'_>,
        mut run_eager: F,
    ) -> Result<Array>
    where
        F: FnMut(&Array, &Array, &Array, AttnMask<'_>) -> Result<Array>,
    {
        let budget = policy.plan.budget;
        let qs = inputs.q.shape();
        let ks = inputs.k.shape();
        if budget.is_unbounded() || qs.len() != 4 || ks.len() != 4 {
            if policy.is_cancelled() {
                return Err(Error::Canceled);
            }
            chunk_probe::record_chunk_count(1);
            return run_eager(inputs.q, inputs.k, inputs.v, inputs.mask);
        }
        let (b, h, sq) = (qs[0], qs[1], qs[2]);
        let sk = ks[2];
        if b <= 0 || h <= 0 || sq <= 1 || sk <= 0 {
            if policy.is_cancelled() {
                return Err(Error::Canceled);
            }
            chunk_probe::record_chunk_count(1);
            return run_eager(inputs.q, inputs.k, inputs.v, inputs.mask);
        }
        let rows_per_query = (b as u64)
            .saturating_mul(h as u64)
            .saturating_mul(sk as u64);
        let q_rows = (budget.query_block_rows(rows_per_query, sq as u64) as i32)
            .max(1)
            .min(sq);
        if q_rows >= sq {
            if policy.is_cancelled() {
                return Err(Error::Canceled);
            }
            chunk_probe::record_chunk_count(1);
            return run_eager(inputs.q, inputs.k, inputs.v, inputs.mask);
        }

        let mask_q_axis = inputs.mask.as_array().and_then(|m| {
            let ndim = m.shape().len();
            if ndim >= 2 && m.shape()[ndim - 2] == sq {
                Some((ndim - 2) as i32)
            } else {
                None
            }
        });
        let base_offset = sk - sq;
        let mut outs: Vec<Array> = Vec::with_capacity((sq.div_euclid(q_rows) as usize) + 1);
        let mut start = 0;
        while start < sq {
            if policy.is_cancelled() {
                return Err(Error::Canceled);
            }
            let len = q_rows.min(sq - start);
            let q_chunk = slice_axis(inputs.q, 2, start, len)?;
            let chunk_mask_storage = match inputs.mask {
                AttnMask::None => None,
                AttnMask::Causal => {
                    let mut data = vec![0f32; (len * sk) as usize];
                    for r in 0..len {
                        let limit = base_offset + start + r;
                        for j in 0..sk {
                            if j > limit {
                                data[(r * sk + j) as usize] = MASK_NEG;
                            }
                        }
                    }
                    Some(Array::from_slice(&data, &[1, 1, len, sk]))
                }
                AttnMask::SlidingCausal { window } => {
                    if window <= 0 {
                        return Err(Error::Msg(format!(
                            "sliding_causal_mask: window must be positive, got {window}"
                        )));
                    }
                    let mut data = vec![0f32; (len * sk) as usize];
                    for r in 0..len {
                        let pos = base_offset + start + r;
                        for j in 0..sk {
                            let delta = pos - j;
                            if !(0..window).contains(&delta) {
                                data[(r * sk + j) as usize] = MASK_NEG;
                            }
                        }
                    }
                    Some(Array::from_slice(&data, &[1, 1, len, sk]))
                }
                AttnMask::Additive(m) | AttnMask::PerQueryAdditive(m) => match mask_q_axis {
                    Some(axis) => Some(slice_axis(m, axis, start, len)?),
                    None => None,
                },
            };
            let chunk_mask = match (inputs.mask, chunk_mask_storage.as_ref()) {
                (AttnMask::None, _) => AttnMask::None,
                (AttnMask::Causal, Some(m)) | (AttnMask::SlidingCausal { .. }, Some(m)) => {
                    AttnMask::Additive(m)
                }
                (AttnMask::Additive(_), Some(m)) => AttnMask::Additive(m),
                (AttnMask::PerQueryAdditive(_), Some(m)) => AttnMask::PerQueryAdditive(m),
                (other, None) => other,
            };
            let out = run_eager(&q_chunk, inputs.k, inputs.v, chunk_mask)?;
            if !crate::op_mode::is_composable_mode() && budget.eval_per_chunk() {
                crate::exec_policy::materialize(&out)?;
            }
            outs.push(out);
            start += len;
        }
        chunk_probe::record_chunk_count(outs.len());
        let refs: Vec<&Array> = outs.iter().collect();
        Ok(concatenate_axis(&refs, 2)?)
    }

    /// Execute 4-D `[B, H, Sq, D]` attention partitioned across complete heads (`SW-7011` / `PAT-2`).
    ///
    /// Preserves mathematical output equivalence across independent attention heads while bounding
    /// each chunk's score and workspace peak by `per_chunk / H`, slicing only the covering KV heads
    /// per chunk for GQA, checking `policy.is_cancelled()` between head chunks, and materializing
    /// each chunk via [`crate::exec_policy::materialize`] when `eval_per_chunk` is enabled.
    fn attend_head_chunked(
        inputs: AttnInputs<'_>,
        policy: AttnPolicy<'_>,
        h: i32,
        h_kv: i32,
        per_chunk: i32,
    ) -> Result<Array> {
        let mask_head_axis = mask_head_axis_for_chunk(inputs.mask.as_array(), h)?;
        let recompute = policy.chunk_axis == AttnChunkAxis::HeadsRecomputed;
        let inner_policy = policy
            .with_chunk_axis(AttnChunkAxis::QueryRows)
            .with_head_chunked_r3(0);

        let mut outs: Vec<Array> = Vec::with_capacity(h.div_euclid(per_chunk) as usize + 1);
        let mut start = 0;
        while start < h {
            if policy.is_cancelled() {
                return Err(Error::Canceled);
            }
            let len = per_chunk.min(h - start);
            let q_chunk = slice_axis(inputs.q, 1, start, len)?;
            let (k_chunk, v_chunk) =
                slice_kv_for_head_chunk(inputs.k, inputs.v, h, h_kv, start, len)?;
            let chunk_mask_storage = match (inputs.mask.as_array(), mask_head_axis) {
                (Some(m), Some(axis)) => Some(slice_axis(m, axis, start, len)?),
                _ => None,
            };
            let chunk_mask = match (inputs.mask, chunk_mask_storage.as_ref()) {
                (AttnMask::Additive(_), Some(m)) => AttnMask::Additive(m),
                (AttnMask::PerQueryAdditive(_), Some(m)) => AttnMask::PerQueryAdditive(m),
                (other, _) => other,
            };
            let chunk_inputs = AttnInputs::new(&q_chunk, &k_chunk, &v_chunk).with_mask(chunk_mask);
            let out = Self::attend(chunk_inputs, inner_policy)?;
            if !recompute
                && !crate::op_mode::is_composable_mode()
                && policy.plan.budget.eval_per_chunk()
            {
                crate::exec_policy::materialize(&out)?;
            }
            outs.push(out);
            start += len;
        }
        chunk_probe::record_head_chunk_count(outs.len());
        let refs: Vec<&Array> = outs.iter().collect();
        Ok(concatenate_axis(&refs, 1)?)
    }

    /// Canonical 4-D `[B, H, Sq, D]` bounded SDPA path honoring [`AttnPolicy::chunk_axis`],
    /// [`AttnPolicy::plan`], `eval_per_chunk`, cancellation, and guidance perturbations.
    pub fn attend_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        policy: AttnPolicy<'_>,
    ) -> Result<Array> {
        if policy.perturbation != AttnPerturbation::None {
            let unperturbed = policy.with_perturbation(AttnPerturbation::None);
            return Self::attend_with_kernel(
                AttnInputs::new(q, k, v).with_mask(mask),
                policy,
                |rows| Self::attend_bhsd(rows.q, rows.k, rows.v, scale, rows.mask, unperturbed),
            );
        }

        match mask {
            AttnMask::Causal
                if policy.plan.budget.is_unbounded()
                    && policy.chunk_axis == AttnChunkAxis::QueryRows =>
            {
                let qs = q.shape();
                if qs.len() != 4 {
                    return Err(Error::Msg(format!(
                        "attend_bhsd expects q as [B, H, Sq, D], got {qs:?}"
                    )));
                }
                for (name, a) in [("k", k), ("v", v)] {
                    if a.shape().len() != 4 {
                        return Err(Error::Msg(format!(
                            "attend_bhsd expects {name} as [B, H, Sk, D], got {:?}",
                            a.shape()
                        )));
                    }
                }
                chunk_probe::record_chunk_count(1);
                Ok(scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    scale,
                    Some(ScaledDotProductAttentionMask::Causal),
                    None,
                )?)
            }
            AttnMask::Causal => {
                let q_len = q.shape().get(2).copied().unwrap_or(0);
                let k_len = k.shape().get(2).copied().unwrap_or(0);
                let cm = causal_mask(q_len, k_len)?.as_dtype(q.dtype())?;
                Self::attend_bhsd_array_mask(q, k, v, scale, Some(&cm), policy)
            }
            AttnMask::SlidingCausal { window } => {
                let q_len = q.shape().get(2).copied().unwrap_or(0);
                let k_len = k.shape().get(2).copied().unwrap_or(0);
                let sm = sliding_causal_mask(q_len, k_len, window)?.as_dtype(q.dtype())?;
                Self::attend_bhsd_array_mask(q, k, v, scale, Some(&sm), policy)
            }
            AttnMask::None => Self::attend_bhsd_array_mask(q, k, v, scale, None, policy),
            AttnMask::Additive(m) | AttnMask::PerQueryAdditive(m) => {
                Self::attend_bhsd_array_mask(q, k, v, scale, Some(m), policy)
            }
        }
    }

    fn attend_bhsd_array_mask(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        mask: Option<&Array>,
        policy: AttnPolicy<'_>,
    ) -> Result<Array> {
        match policy.chunk_axis {
            AttnChunkAxis::QueryRows => sdpa_budgeted_bhsd_impl(q, k, v, scale, mask, policy.plan),
            AttnChunkAxis::Heads => head_budgeted_bhsd_impl(q, k, v, scale, mask, policy, false),
            AttnChunkAxis::HeadsRecomputed => {
                head_budgeted_bhsd_impl(q, k, v, scale, mask, policy, true)
            }
        }
    }

    /// Perturbed-Attention Guidance (PAG) over 4-D `[B, H, Sq, D]` (`SW-7175`):
    ///
    /// - Leading conditioning rows `0..prefix_len` attend normally over full `k, v` (`[B, H, S, D]`).
    /// - Trailing target rows `prefix_len..S` bypass spatial self-attention directly to `v`.
    ///
    /// Accepts either full-sequence `q` (`[B, H, S, D]`) or pre-sliced prefix `q`
    /// (`[B, H, prefix_len, D]`) so callers can skip projecting `Q` on bypassed target rows. The
    /// rows are those of [`AttnPerturbation::PagPrefix`] in [`Self::attend_with_kernel`], attended
    /// by [`Self::attend_bhsd`] under `policy`.
    pub fn attend_bhsd_pag(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        prefix_len: usize,
        mask: AttnMask<'_>,
        policy: AttnPolicy<'_>,
    ) -> Result<Array> {
        Self::attend_bhsd(
            q,
            k,
            v,
            scale,
            mask,
            policy.with_perturbation(AttnPerturbation::PagPrefix { prefix_len }),
        )
    }

    /// Apply `policy.perturbation` around `kernel`, which attends the rows that are not perturbed
    /// (`SW-F405`). [`Self::attend`] is this with its own policy dispatch as the kernel; a family
    /// whose attention precision is its own (MOSS-Image's FP32 and BF16-rounded edit kernels)
    /// passes that kernel instead, and keeps every PAG row decision here.
    ///
    /// - [`AttnPerturbation::None`] runs `kernel(inputs)`.
    /// - [`AttnPerturbation::StgBypass`] returns `V`.
    /// - [`AttnPerturbation::PagPrefix`] and [`AttnPerturbation::PagSpan`] run the [`PagRows`]
    ///   of [`plan_pag_rows`]. Each attended part is one `kernel` call over its query rows (and
    ///   their rows of an additive mask or relative-position bias) against the full `K/V`;
    ///   perturbed rows take their value rows. A call with no perturbed row is one `kernel` call
    ///   over the untouched inputs, and a call with no attended row never calls `kernel`.
    ///
    /// Refuses NAG inputs (route those through [`Self::attend`]) and, for PAG, implicit causal or
    /// sliding masks.
    pub fn attend_with_kernel(
        inputs: AttnInputs<'_>,
        policy: AttnPolicy<'_>,
        mut kernel: impl FnMut(AttnInputs<'_>) -> Result<Array>,
    ) -> Result<Array> {
        if inputs.nag.is_some() {
            return Err(Error::Unsupported(
                "AttentionOp::attend_with_kernel: NAG routes through AttentionOp::attend".into(),
            ));
        }
        let rows = match policy.perturbation {
            AttnPerturbation::None => return kernel(inputs),
            AttnPerturbation::StgBypass => {
                if policy.is_cancelled() {
                    return Err(Error::Canceled);
                }
                return Ok(inputs.v.clone());
            }
            perturbation => {
                let (q, v) = (inputs.q.shape(), inputs.v.shape());
                if q.len() != 4 || v.len() != 4 {
                    return Err(Error::Msg(format!(
                        "AttentionOp: PAG expects q and v as [B, H, S, D], got {q:?} and {v:?}"
                    )));
                }
                let (query_rows, key_rows) = (q[2].max(0) as usize, v[2].max(0) as usize);
                plan_pag_rows(perturbation, query_rows, key_rows)
                    .map_err(|error| Error::Msg(error.to_string()))?
                    .expect("PAG perturbations plan their rows")
            }
        };
        Self::attend_pag_rows(inputs, policy, &rows, kernel)
    }

    /// Execute one resolved PAG row partition (see [`Self::attend_with_kernel`]).
    fn attend_pag_rows(
        inputs: AttnInputs<'_>,
        policy: AttnPolicy<'_>,
        rows: &PagRows,
        mut kernel: impl FnMut(AttnInputs<'_>) -> Result<Array>,
    ) -> Result<Array> {
        if matches!(
            inputs.mask,
            AttnMask::Causal | AttnMask::SlidingCausal { .. }
        ) {
            return Err(Error::Unsupported(
                "AttentionOp: PAG does not support implicit Causal/SlidingCausal masks".into(),
            ));
        }
        let (query_rows, key_rows) = (inputs.q.shape()[2], inputs.v.shape()[2]);
        let to_i32 = |n: usize| {
            i32::try_from(n)
                .map_err(|_| Error::Msg(format!("AttentionOp: PAG row {n} exceeds i32")))
        };
        let values = if rows.values == (0..key_rows.max(0) as usize) {
            inputs.v.clone()
        } else {
            slice_axis(
                inputs.v,
                2,
                to_i32(rows.values.start)?,
                to_i32(rows.values.len())?,
            )?
        };
        if rows.bypasses_all() {
            if policy.is_cancelled() {
                return Err(Error::Canceled);
            }
            return Ok(values);
        }
        // A call with no perturbed row is the kernel over the untouched inputs.
        if rows.attends_all(query_rows.max(0) as usize) {
            return kernel(inputs);
        }
        // A per-query operand (mask or bias) follows the query rows: `q` holds every row, or (a
        // pre-sliced `PagPrefix`, a span without its queries) only the attended ones while the
        // operand may cover every output row. `output_start` is where a part's rows sit in the
        // output: the attended rows after the span follow its values.
        let output_rows = to_i32(rows.output_rows())?;
        let query_part =
            |operand: &Array, start: i32, output_start: i32, len: i32| -> Result<Array> {
                let shape = operand.shape();
                let axis = shape.len().saturating_sub(2);
                if shape.len() < 2 {
                    return Ok(operand.clone());
                }
                match shape[axis] {
                    n if n == query_rows => slice_axis(operand, axis as i32, start, len),
                    n if n == output_rows => slice_axis(operand, axis as i32, output_start, len),
                    _ => Ok(operand.clone()),
                }
            };
        let mut attend_part =
            |part: &std::ops::Range<usize>, output_start: usize| -> Result<Array> {
                let (start, len) = (to_i32(part.start)?, to_i32(part.len())?);
                let output_start = to_i32(output_start)?;
                let q = slice_axis(inputs.q, 2, start, len)?;
                let mask = inputs
                    .mask
                    .as_array()
                    .map(|m| query_part(m, start, output_start, len))
                    .transpose()?;
                let bias = inputs
                    .rel_pos_bias
                    .map(|b| query_part(b, start, output_start, len))
                    .transpose()?;
                let mut part_inputs = AttnInputs { q: &q, ..inputs };
                part_inputs.mask = match (inputs.mask, mask.as_ref()) {
                    (AttnMask::PerQueryAdditive(_), Some(mask)) => AttnMask::PerQueryAdditive(mask),
                    (_, Some(mask)) => AttnMask::Additive(mask),
                    (other, None) => other,
                };
                part_inputs.rel_pos_bias = bias.as_ref();
                kernel(part_inputs)
            };
        let mut parts = Vec::with_capacity(3);
        if !rows.attended_before.is_empty() {
            parts.push(attend_part(&rows.attended_before, 0)?);
        }
        let mut after = None;
        if !rows.attended_after.is_empty() {
            let output_start = rows.attended_before.len() + rows.values.len();
            after = Some(attend_part(&rows.attended_after, output_start)?);
        }
        let dtype = parts
            .first()
            .or(after.as_ref())
            .map_or(values.dtype(), Array::dtype);
        parts.push(if values.dtype() == dtype {
            values
        } else {
            values.as_dtype(dtype)?
        });
        parts.extend(after);
        let refs: Vec<&Array> = parts.iter().collect();
        Ok(concatenate_axis(&refs, 2)?)
    }

    /// Training activation-checkpoint wrapper over MLX fused `scaled_dot_product_attention`.
    ///
    /// When `enabled` is `false`, dispatches directly with zero checkpoint overhead.
    pub fn attend_checkpointed(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        enabled: bool,
    ) -> Result<Array> {
        if !enabled {
            return match mask {
                AttnMask::None => Ok(scaled_dot_product_attention(q, k, v, scale, None, None)?),
                AttnMask::Causal => Ok(scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    scale,
                    Some(ScaledDotProductAttentionMask::Causal),
                    None,
                )?),
                AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => {
                    Ok(scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        scale,
                        Some(ScaledDotProductAttentionMask::Array(a)),
                        None,
                    )?)
                }
                AttnMask::SlidingCausal { window } => {
                    let q_len = q.shape()[2];
                    let k_len = k.shape()[2];
                    let sm = sliding_causal_mask(q_len, k_len, window)?.as_dtype(q.dtype())?;
                    Ok(scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        scale,
                        Some(ScaledDotProductAttentionMask::Array(&sm)),
                        None,
                    )?)
                }
            };
        }

        let is_causal = matches!(mask, AttnMask::Causal);
        let mask_array = match mask {
            AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => Some(a.clone()),
            AttnMask::SlidingCausal { window } => {
                let q_len = q.shape()[2];
                let k_len = k.shape()[2];
                Some(sliding_causal_mask(q_len, k_len, window)?.as_dtype(q.dtype())?)
            }
            AttnMask::None | AttnMask::Causal => None,
        };
        let mut checkpointed = mlx_rs::transforms::checkpoint(
            move |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                let m = if let Some(arr) = mask_array.as_ref() {
                    Some(ScaledDotProductAttentionMask::Array(arr))
                } else if is_causal {
                    Some(ScaledDotProductAttentionMask::Causal)
                } else {
                    None
                };
                Ok(vec![scaled_dot_product_attention(
                    &xs[0], &xs[1], &xs[2], scale, m, None,
                )?])
            },
        );
        let inputs = [q.clone(), k.clone(), v.clone()];
        Ok(checkpointed(&inputs)?.remove(0))
    }

    /// 3-D `[H, Sq, D]` (or `[B, Sq, D]` single-head VAE/audio) SDPA via the canonical 4-D path.
    pub fn attend_3d_hsd(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        policy: AttnPolicy<'_>,
    ) -> Result<Array> {
        let qs = q.shape();
        let ks = k.shape();
        let vs = v.shape();
        if qs.len() != 3 || ks.len() != 3 || vs.len() != 3 {
            return Err(Error::Msg(format!(
                "attend_3d_hsd expects 3-D [H, S, D] tensors, got q={qs:?}, k={ks:?}, v={vs:?}"
            )));
        }
        let q4 = q.reshape(&[1, qs[0], qs[1], qs[2]])?;
        let k4 = k.reshape(&[1, ks[0], ks[1], ks[2]])?;
        let v4 = v.reshape(&[1, vs[0], vs[1], vs[2]])?;
        let out4 = Self::attend(
            AttnInputs::new(&q4, &k4, &v4).with_mask(mask),
            policy.with_scale(AttnScale::Explicit(scale)),
        )?;
        Ok(out4.reshape(&[qs[0], qs[1], vs[2]])?)
    }

    /// Block-diagonal ("windowed") SDPA over `[heads, seq, head_dim]` keyed by cumulative window
    /// lengths `cu` (`[0, ..., seq]`, as `cu_seqlens`), preserving the exact op sequence of
    /// Qwen2.5-VL / Pixtral vision attention (`sc-27431`).
    pub fn attend_windowed_cu_seqlens(
        q: &Array,
        k: &Array,
        v: &Array,
        cu: &[i32],
        scale: f32,
    ) -> Result<Array> {
        let sh = q.shape();
        if sh.len() != 3 {
            return Err(Error::Msg(format!(
                "windowed_sdpa: expected [heads, seq, head_dim] q, got shape {sh:?}"
            )));
        }
        let (h, seq, hd) = (sh[0], sh[1], sh[2]);
        if cu.len() > 2 {
            let mut outs = Vec::with_capacity(cu.len() - 1);
            for i in 0..cu.len() - 1 {
                let (off, len) = (cu[i], cu[i + 1] - cu[i]);
                let idx = Array::from_slice(&(off..off + len).collect::<Vec<i32>>(), &[len]);
                let qc = q.take_axis(&idx, 1)?.reshape(&[1, h, len, hd])?;
                let kc = k.take_axis(&idx, 1)?.reshape(&[1, h, len, hd])?;
                let vc = v.take_axis(&idx, 1)?.reshape(&[1, h, len, hd])?;
                let o = scaled_dot_product_attention(&qc, &kc, &vc, scale, None, None)?;
                outs.push(o.reshape(&[h, len, hd])?);
            }
            let refs: Vec<&Array> = outs.iter().collect();
            Ok(concatenate_axis(&refs, 1)?)
        } else {
            let q4 = q.reshape(&[1, h, seq, hd])?;
            let k4 = k.reshape(&[1, h, seq, hd])?;
            let v4 = v.reshape(&[1, h, seq, hd])?;
            Ok(
                scaled_dot_product_attention(&q4, &k4, &v4, scale, None, None)?
                    .reshape(&[h, seq, hd])?,
            )
        }
    }

    /// Structured sparse attention dispatch seam (e.g., MiniMax-H3 VEDA).
    ///
    /// When `policy.sparse != AttnSparseMode::Dense`, invokes `sparse_fn(q, k, v, scale)`. If
    /// `sparse_fn` returns `Ok(Some(out))`, that sparse output is returned; if it returns
    /// `Ok(None)`, execution falls back automatically to dense [`AttentionOp::attend_bhsd`].
    pub fn attend_sparse(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        policy: AttnPolicy<'_>,
        sparse_fn: impl FnOnce(&Array, &Array, &Array, f32) -> Result<Option<Array>>,
    ) -> Result<Array> {
        if policy.sparse != AttnSparseMode::Dense {
            if let Some(out) = sparse_fn(q, k, v, scale)? {
                return Ok(out);
            }
        }
        Self::attend_bhsd(
            q,
            k,
            v,
            scale,
            mask,
            policy.with_sparse(AttnSparseMode::Dense),
        )
    }

    /// Attention with learnable per-head sink logits `sinks: [H]` (GPT-OSS, sc-3165).
    ///
    /// Computes `scores = (q @ k^T) * scale [+ mask]`, appends `sinks[h]` as an extra stabilized
    /// softmax column, and drops the sink mass before `@ v`.
    pub fn attend_sinks_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        sinks: &Array,
        scale: f32,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let qs = q.shape();
        if qs.len() != 4 {
            return Err(Error::Msg(format!(
                "attend_sinks_bhsd expects q as [B, H, Sq, D], got {qs:?}"
            )));
        }
        let (b, h, l) = (qs[0], qs[1], qs[2]);
        let groups = h / k.shape()[1].max(1);
        let k = repeat_kv(k, groups)?;
        let v = repeat_kv(v, groups)?;

        let mut scores = multiply(
            &matmul(q, &k.transpose_axes(&[0, 1, 3, 2])?)?,
            crate::scalar(scale),
        )?;
        if let Some(m) = mask {
            scores = add(&scores, m)?;
        }
        let sink = broadcast_to(&sinks.reshape(&[1, h, 1, 1])?, &[b, h, l, 1])?;
        let row_max = max_axes(&scores, &[-1], true)?;
        let m = maximum(&row_max, &sink)?;
        let exp_scores = subtract(&scores, &m)?.exp()?;
        let exp_sink = subtract(&sink, &m)?.exp()?;
        let denom = add(&sum_axes(&exp_scores, &[-1], true)?, &exp_sink)?;
        let probs = divide(&exp_scores, &denom)?;
        Ok(matmul(&probs, &v)?)
    }

    /// Attention with additive relative-position bias (T5 / UMT5).
    ///
    /// When `scale == 1.0`, omits the score multiply (matching T5's unscaled `Q @ K^T + bias`).
    pub fn attend_rel_pos_bias_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        rel_pos_bias: &Array,
        scale: f32,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let mut scores = matmul(q, &k.transpose_axes(&[0, 1, 3, 2])?)?;
        if scale != 1.0 {
            scores = multiply(&scores, crate::scalar(scale))?;
        }
        scores = add(&scores, rel_pos_bias)?;
        if let Some(m) = mask {
            scores = add(&scores, m)?;
        }
        let probs = softmax_axis(&scores, -1, true)?;
        Ok(matmul(&probs, v)?)
    }

    /// MOSS-Image edit BF16-rounded eager attention parity: 8-row query tiles, `f32` GEMV dots
    /// (avoiding NAX TF32), `bf16`-rounded unnormalized exponentials, `f32` numerator and
    /// normalization, cast to `bf16`, evaluated per chunk with cooperative cancellation checks.
    pub fn attend_bf16_rounded_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let check = || -> Result<()> {
            if cancel.is_some_and(CancelFlag::is_cancelled) {
                Err(Error::Canceled)
            } else {
                Ok(())
            }
        };
        check()?;
        let composable = crate::op_mode::is_composable_mode();
        let keys = k.as_dtype(Dtype::Float32)?;
        let values = v.as_dtype(Dtype::Float32)?.transpose_axes(&[0, 1, 3, 2])?;
        if !composable {
            mlx_rs::transforms::eval([&keys, &values])?;
        }
        let divisor = Array::from_slice(&[(q.shape()[3] as f32).sqrt()], &[1]);
        let rows = q.shape()[2];
        let mut outputs = Vec::new();
        for start in (0..rows).step_by(EDIT_BF16_QUERY_ROWS) {
            check()?;
            let length = (EDIT_BF16_QUERY_ROWS as i32).min(rows - start);
            let output = {
                let query = slice_axis(q, 2, start, length)?.as_dtype(Dtype::Float32)?;
                let dot = keys
                    .expand_dims(2)?
                    .matmul(&query.expand_dims(-1)?)?
                    .squeeze_axes(&[-1])?;
                let scores = divide(&dot, &divisor)?;
                let centered = subtract(&scores, scores.max_axis(-1, true)?)?;
                let exponentials = centered.exp()?;
                let denominator = exponentials.sum_axis(-1, true)?;
                let rounded = exponentials.as_dtype(Dtype::Bfloat16)?;
                let operand = rounded.as_dtype(Dtype::Float32)?;
                let numerator = values
                    .expand_dims(2)?
                    .matmul(&operand.expand_dims(-1)?)?
                    .squeeze_axes(&[-1])?;
                let normalized = divide(&numerator, &denominator)?;
                let output = normalized.as_dtype(Dtype::Bfloat16)?;
                if !composable {
                    mlx_rs::transforms::eval([&output])?;
                }
                output
            };
            outputs.push(output);
            check()?;
        }
        let refs: Vec<&Array> = outputs.iter().collect();
        let output = concatenate_axis(&refs, 2)?;
        if !composable {
            mlx_rs::transforms::eval([&output])?;
        }
        check()?;
        Ok(output)
    }

    /// Exact dense attention with a local transfer of probability mass between key groups.
    ///
    /// For the supplied queries, modify the receiver group's odds relative to the donor
    /// while keeping their combined mass, within-group proportions, and all other key
    /// probabilities fixed. The inputs are unmasked BHSD, with a single batch and matching
    /// heads and head dimensions. The caller can supply a slice of query rows. One head and
    /// one FP32 score tile are evaluated at a time, following the plan's score cap and cancel.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_partitioned_balance_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        receiver_keys: &[Range<usize>],
        donor_keys: Range<usize>,
        balance: f32,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        if balance == 1.0 {
            return Self::attend_bhsd(
                q,
                k,
                v,
                scale,
                AttnMask::None,
                AttnPolicy::dense().with_plan(plan),
            );
        }
        let [batch, heads, query_rows, dim] = q.shape() else {
            return Err(Error::Msg(
                "partitioned attention balance expects BHSD queries".into(),
            ));
        };
        let [key_batch, key_heads, key_rows, key_dim] = k.shape() else {
            return Err(Error::Msg(
                "partitioned attention balance expects BHSD keys".into(),
            ));
        };
        if *batch != 1
            || key_batch != batch
            || key_heads != heads
            || key_dim != dim
            || v.shape() != k.shape()
            || *heads <= 0
            || *query_rows <= 0
            || *key_rows <= 0
            || *dim <= 0
        {
            return Err(Error::Msg(
                "partitioned attention balance has incompatible Q/K/V shapes".into(),
            ));
        }
        let key_rows = *key_rows as usize;
        let query_rows = *query_rows as usize;
        let valid = |span: &Range<usize>| !span.is_empty() && span.end <= key_rows;
        let overlaps = |a: &Range<usize>, b: &Range<usize>| a.start < b.end && b.start < a.end;
        if receiver_keys.is_empty()
            || receiver_keys.len() > 2
            || !valid(&donor_keys)
            || receiver_keys
                .iter()
                .any(|span| !valid(span) || overlaps(span, &donor_keys))
            || receiver_keys
                .get(1)
                .is_some_and(|span| overlaps(&receiver_keys[0], span))
            || !balance.is_finite()
            || balance < 0.0
        {
            return Err(Error::Msg(
                "partitioned attention balance requires valid disjoint key groups".into(),
            ));
        }
        let budget = plan.budget;
        let score_limit = budget.max_score_elements();
        if score_limit < key_rows as u64 {
            return Err(Error::Unsupported(format!(
                "partitioned attention balance budget of {score_limit} scores cannot fit a {key_rows}-key row"
            )));
        }
        let tile_rows = budget.query_block_rows(key_rows as u64, query_rows as u64) as usize;
        let dtype = v.dtype();
        let mut head_outputs = Vec::with_capacity(*heads as usize);
        for head in 0..*heads {
            let q = slice_axis(q, 1, head, 1)?;
            let k = slice_axis(k, 1, head, 1)?
                .as_dtype(Dtype::Float32)?
                .transpose_axes(&[0, 1, 3, 2])?;
            let v = slice_axis(v, 1, head, 1)?.as_dtype(Dtype::Float32)?;
            let mut tiles = Vec::with_capacity(query_rows.div_ceil(tile_rows));
            for start in (0..query_rows).step_by(tile_rows) {
                if plan.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let count = tile_rows.min(query_rows - start);
                let query =
                    slice_axis(&q, 2, start as i32, count as i32)?.as_dtype(Dtype::Float32)?;
                let scores = multiply(&query, Array::from_f32(scale))?.matmul(&k)?;
                let tile = Self::apply_partitioned_balance(
                    &scores,
                    &v,
                    receiver_keys,
                    &donor_keys,
                    balance,
                )?
                .as_dtype(dtype)?;
                crate::exec_policy::materialize(&tile)?;
                tiles.push(tile);
            }
            let head_output = concatenate_axis(&tiles, 2)?;
            crate::exec_policy::materialize(&head_output)?;
            head_outputs.push(head_output);
        }
        let output = concatenate_axis(&head_outputs, 1)?;
        crate::exec_policy::materialize(&output)?;
        Ok(output)
    }

    /// Transfer mass between the two groups. Normalize each group's conditional weights
    /// before multiplying by its values, so positive subnormal mass does not amplify a
    /// rounded probability-weighted sum or require a reciprocal of that mass.
    fn apply_partitioned_balance(
        scores: &Array,
        values: &Array,
        receiver_keys: &[Range<usize>],
        donor_keys: &Range<usize>,
        balance: f32,
    ) -> Result<Array> {
        let subset = |range: &Range<usize>| -> Result<(Array, Array)> {
            let start = range.start as i32;
            let count = range.len() as i32;
            Ok((
                slice_axis(scores, 3, start, count)?,
                slice_axis(values, 2, start, count)?,
            ))
        };
        let (mut receiver_scores, mut receiver_values) = subset(&receiver_keys[0])?;
        if let Some(range) = receiver_keys.get(1) {
            let (extra_scores, extra_values) = subset(range)?;
            receiver_scores = concatenate_axis(&[receiver_scores, extra_scores], 3)?;
            receiver_values = concatenate_axis(&[receiver_values, extra_values], 2)?;
        }
        let (donor_scores, donor_values) = subset(donor_keys)?;
        let full_norm = scores.logsumexp_axis(-1, true)?;
        let receiver_norm = receiver_scores.logsumexp_axis(-1, true)?;
        let donor_norm = donor_scores.logsumexp_axis(-1, true)?;
        let mean_receiver = softmax_axis(&receiver_scores, -1, true)?.matmul(&receiver_values)?;
        let mean_donor = softmax_axis(&donor_scores, -1, true)?.matmul(&donor_values)?;
        let ordinary = softmax_axis(scores, -1, true)?.matmul(values)?;

        // Use the log-normalizers for odds. This retains a positive subnormal receiver share
        // even on a device that flushes exp(log_mass) to zero before applying a large balance.
        let log_odds = subtract(&receiver_norm, &donor_norm)?;
        let original_share = sigmoid(&log_odds)?;
        let shifted_share = sigmoid(&add(&log_odds, Array::from_f32(balance.ln()))?)?;
        let pool = exp(&subtract(
            &logaddexp(&receiver_norm, &donor_norm)?,
            &full_norm,
        )?)?;
        let delta = multiply(&pool, &subtract(&shifted_share, &original_share)?)?;
        let correction = multiply(&delta, &subtract(&mean_receiver, &mean_donor)?)?;
        let updated = add(&ordinary, &correction)?;

        // Round-to-nearest FP32 is zero at or below half of the smallest subnormal.
        // Above this threshold either group's share can participate without flooring.
        let log_half_min_subnormal = Array::from_f32(-150.0 * std::f32::consts::LN_2);
        let nonzero_groups = logical_and(
            &gt(
                &subtract(&receiver_norm, &full_norm)?,
                &log_half_min_subnormal,
            )?,
            &gt(&subtract(&donor_norm, &full_norm)?, &log_half_min_subnormal)?,
        )?;
        Ok(which(&nonzero_groups, &updated, &ordinary)?)
    }

    /// Native-dtype eager attention with `f32`-accumulated softmax (`softmax(..., precise = true)`),
    /// supporting GQA, MLA (`q_hd != v_hd`), optional soft-cap, and every [`AttnMask`] variant
    /// without upcasting `q`, `k`, `v`, `scores`, or `weights` to `Float32`.
    pub fn attend_eager_precise_f32_bhsd(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        softcap: Option<f32>,
    ) -> Result<Array> {
        let qs = queries.shape();
        if qs.len() != 4 || keys.shape().len() != 4 || values.shape().len() != 4 {
            return Err(Error::Msg(format!(
                "attend_eager_precise_f32_bhsd expects 4-D [B, H, S, D] operands, got q={qs:?}, k={:?}, v={:?}",
                keys.shape(),
                values.shape(),
            )));
        }
        let groups = qs[1] / keys.shape()[1].max(1);
        let k = repeat_kv(keys, groups)?;
        let v = repeat_kv(values, groups)?;
        let q_len = qs[2];
        let k_len = k.shape()[2];

        let kt = k.transpose_axes(&[0, 1, 3, 2])?;
        let scores = matmul(queries, &kt)?;
        let scale_arr = Array::from_f32(scale).as_dtype(scores.dtype())?;
        let mut scores = multiply(&scores, &scale_arr)?;
        if let Some(c) = softcap {
            scores = soft_cap(&scores, c)?;
        }
        let scores = match mask {
            AttnMask::None => scores,
            AttnMask::Causal => add(
                &scores,
                &causal_mask(q_len, k_len)?.as_dtype(scores.dtype())?,
            )?,
            AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => {
                if a.dtype() == Dtype::Bool {
                    let min = Array::from_f32(f32::MIN).as_dtype(scores.dtype())?;
                    which(a, &scores, &min)?
                } else {
                    add(&scores, &a.as_dtype(scores.dtype())?)?
                }
            }
            AttnMask::SlidingCausal { window } => add(
                &scores,
                &sliding_causal_mask(q_len, k_len, window)?.as_dtype(scores.dtype())?,
            )?,
        };
        let weights = softmax_axis(&scores, -1, true)?;
        Ok(matmul(&weights, &v)?)
    }

    /// Gemma-2 soft-capped attention matching HF eager numerics: keeps `q @ k^T * scale` and
    /// `softcap * tanh(scores / softcap)` in `q.dtype()`, upcasts only `scores + mask` to `f32`
    /// for `softmax_axis(&scores, -1, false)`, casts weights back to `q.dtype()`, and multiplies
    /// by `v` in `q.dtype()`.
    pub fn attend_softcap_f32_softmax_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        softcap: f32,
        mask: &Array,
    ) -> Result<Array> {
        let scores = multiply(
            &matmul(q, &k.transpose_axes(&[0, 1, 3, 2])?)?,
            &crate::scalar(scale).as_dtype(q.dtype())?,
        )?;
        let scores = soft_cap(&scores, softcap)?;
        let scores = add(
            &scores.as_dtype(Dtype::Float32)?,
            &mask.as_dtype(Dtype::Float32)?,
        )?;
        let attn = softmax_axis(&scores, -1, false)?.as_dtype(q.dtype())?;
        Ok(matmul(&attn, v)?)
    }

    /// Apple M5 NAX-safe `f32` GEMV attention (`expand_dims(2) @ expand_dims(-1)` +
    /// `squeeze_axes(&[-1])`, `softmax_axis(..., -1, true)`, restoring `v.dtype()`).
    ///
    /// Keeps `N = 1` per query row so Metal dispatches float-accumulating GEMV rather than NAX
    /// TF32 GEMM, and stays differentiable with zero intermediate `eval` calls.
    pub fn attend_gemv_fp32_bhsd(q: &Array, k: &Array, v: &Array, scale: f32) -> Result<Array> {
        Self::gemv_fp32_bhsd(q, k, v, scale, false, None, None)
    }

    /// Same vector products, but scale the completed QK dots before softmax.
    /// Restore the query dtype so a caller can share widened K/V across tiles.
    pub fn attend_gemv_fp32_post_scale_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
    ) -> Result<Array> {
        Self::gemv_fp32_bhsd(q, k, v, scale, true, None, None)
    }

    /// Unmasked FP32 QK and softmax with post-dot scaling. Round the normalized
    /// probabilities to the query dtype before accumulating PV in FP32.
    /// Callers can supply shared FP32 K/V planes across multiple query tiles.
    pub fn attend_bhsd_f32_scores(q: &Array, k: &Array, v: &Array, scale: f32) -> Result<Array> {
        Self::gemv_fp32_bhsd(q, k, v, scale, true, None, Some(q.dtype()))
    }

    fn gemv_fp32_bhsd(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        post_scale: bool,
        mask: Option<&Array>,
        probability_dtype: Option<Dtype>,
    ) -> Result<Array> {
        let out_dtype = if post_scale { q.dtype() } else { v.dtype() };
        let q = if q.dtype() == Dtype::Float32 {
            q.clone()
        } else {
            q.as_dtype(Dtype::Float32)?
        };
        let k = if k.dtype() == Dtype::Float32 {
            k.clone()
        } else {
            k.as_dtype(Dtype::Float32)?
        };
        let v = if v.dtype() == Dtype::Float32 {
            v.clone()
        } else {
            v.as_dtype(Dtype::Float32)?
        };
        let scale = Array::from_slice(&[scale], &[1]);
        let q = if post_scale { q } else { multiply(&q, &scale)? };
        // Broadcast over queries without expanding K/V. Both matmuls keep
        // N=1 even when the query tile contains multiple rows.
        let scores = k
            .expand_dims(2)?
            .matmul(&q.expand_dims(-1)?)?
            .squeeze_axes(&[-1])?;
        let scores = if post_scale {
            multiply(&scores, &scale)?
        } else {
            scores
        };
        let scores = match mask {
            Some(m) if m.dtype() == Dtype::Bool => {
                let min = Array::from_f32(f32::MIN);
                which(m, &scores, &min)?
            }
            Some(m) => add(&scores, m.as_dtype(Dtype::Float32)?)?,
            None => scores,
        };
        let probs = softmax_axis(&scores, -1, true)?;
        let probs = match probability_dtype {
            Some(dtype) => probs.as_dtype(dtype)?.as_dtype(Dtype::Float32)?,
            None => probs,
        };
        let out = v
            .transpose_axes(&[0, 1, 3, 2])?
            .expand_dims(2)?
            .matmul(&probs.expand_dims(-1)?)?
            .squeeze_axes(&[-1])?;
        if out_dtype == Dtype::Float32 {
            Ok(out)
        } else {
            Ok(out.as_dtype(out_dtype)?)
        }
    }

    /// Group queries by KV head, keeping each product on the strict FP32
    /// Metal GEMV path. Scaling follows the QK dot. The probability matrix
    /// stays in FP32 through the V product. Never expand KV across groups.
    /// Reuse the fused route's aligned prefix, sliding and explicit mask
    /// slices. K/V are widened once for all rows. A prefill materializes each
    /// tile before the next one to bound the scratch. A step's rows are only
    /// submitted: on an M5 Max a wait took a third of a one-row attention.
    ///
    /// The V dot sums over the key slice in blocks of 32, softmax changes kernel
    /// above 4096 keys, and the QK GEMV changes its threadgroup layout at 4096
    /// keys, so a row's rounding can depend on which slice its tile shares.
    /// `by_row` gives each query the slice of a one-token step. The rows of one
    /// group of tiles share a submission, so the GPU can run them side by side.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_grouped_fp32(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        by_row: bool,
        check: impl Fn() -> Result<()>,
    ) -> Result<Array> {
        let (h, kv) = validate_gqa_head_counts(queries, keys, values, "grouped FP32 attention")?;
        let [batch, _, rows, dim] = *queries.shape() else {
            unreachable!()
        };
        let width = keys.shape()[2];
        if batch <= 0
            || h <= 0
            || rows <= 0
            || dim <= 0
            || width < rows
            || keys.shape() != [batch, kv, width, dim]
            || values.shape() != keys.shape()
            || [queries, keys, values]
                .iter()
                .any(|a| a.dtype() != Dtype::Bfloat16)
            || mask
                .as_array()
                .is_some_and(|m| m.ndim() < 2 || m.ndim() > 4)
        {
            return Err(Error::Msg("invalid grouped FP32 attention operands".into()));
        }
        let groups = h / kv;
        let one_by_one = by_row || rows == 1;
        // Each row reads a slice of the widened block, as the rows of a verified block always have.
        let spare = match one_by_one {
            true => (width as u64).next_multiple_of(GROUPED_KEY_BLOCK) as i32 - width,
            false => 0,
        };
        let widen = |a: &Array| -> Result<Array> {
            if spare == 0 {
                return Ok(a.as_dtype(Dtype::Float32)?);
            }
            let edges = [(0, 0), (0, 0), (0, spare), (0, 0)];
            let block = pad(a, &edges, None, None)?.as_dtype(Dtype::Float32)?;
            Ok(block.try_index((.., .., ..width, ..))?)
        };
        let (keys, values) = (&widen(keys)?, &widen(values)?);
        let attend = |(start, end): (i32, i32)| -> Result<Array> {
            with_llm_tile(queries, keys, values, mask, start, end, |q, k, v, m| {
                let r = end - start;
                let n = k.shape()[2];
                let grouped = |a: &Array, d| -> Result<Array> {
                    Ok(a.reshape(&[batch, kv, groups, r, d])?
                        .transpose_axes(&[0, 1, 3, 2, 4])?
                        .reshape(&[batch, kv, r * groups, d])?)
                };
                let q = grouped(q, dim)?;
                let m = match m {
                    AttnMask::Causal if r == 1 => None,
                    AttnMask::Causal => Some(sliding_mask_tile(n - r, r, 0, n, n, Dtype::Float32)?),
                    _ => materialize_mask_bhsd(&q, k, m)?,
                };
                let mask = m
                    .as_ref()
                    .map(|m| grouped(&broadcast_to(m, &[batch, h, r, n])?, n))
                    .transpose()?;
                let y = Self::gemv_fp32_bhsd(&q, k, v, scale, true, mask.as_ref(), None)?;
                Ok(y.reshape(&[batch, kv, r, groups, dim])?
                    .transpose_axes(&[0, 1, 3, 2, 4])?
                    .reshape(&[batch, h, r, dim])?)
            })
        };
        let join = |mut rows: Vec<Array>| -> Result<Array> {
            if rows.len() == 1 {
                return Ok(rows.pop().unwrap());
            }
            Ok(concatenate_axis(&rows.iter().collect::<Vec<_>>(), 2)?)
        };
        let tiles = grouped_tiles(rows, batch as u64 * h as u64, width as u64, by_row);
        let step = one_by_one && tiles.len() == 1;
        let mut pieces = Vec::new();
        for group in tiles {
            check()?;
            let out = join(group.into_iter().map(attend).collect::<Result<_>>()?)?;
            if step {
                crate::exec_policy::async_eval([&out])?;
            } else {
                crate::exec_policy::materialize(&out)?;
            }
            pieces.push(out);
        }
        join(pieces)
    }

    /// Whether [`Self::attend_prompt`] takes its own kernel here. The CPU, a group, an explicit mask
    /// and heads of another width than 128 do not.
    pub fn has_prompt_kernel(queries: &Array, mask: AttnMask<'_>) -> bool {
        matches!(
            mask,
            AttnMask::Causal | AttnMask::SlidingCausal { window: 1.. }
        ) && crate::prompt_attention::holds(queries.shape())
            && crate::prompt_attention::available()
    }

    /// The attention of one piece of a Glimmer prompt over BF16 K/V, cut by position. Its rounding is that of
    /// [`Self::attend_grouped_fp32`]: FP32 sums on every Mac and one BF16 rounding, without
    /// widened copies. A row's bits depend on its piece, so a caller that needs the bits of a
    /// lone step takes the grouped route. It takes less memory than [`grouped_fp32_workspace`], which
    /// still prices a piece.
    ///
    /// The CPU, a group, an explicit mask and heads of another width keep the grouped route.
    pub fn attend_prompt(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        check: impl Fn() -> Result<()>,
    ) -> Result<Array> {
        if !Self::has_prompt_kernel(queries, mask) {
            return Self::attend_grouped_fp32(queries, keys, values, scale, mask, false, check);
        }
        let window = match mask {
            AttnMask::SlidingCausal { window } => window,
            _ => i32::MAX,
        };
        let stored = crate::prompt_attention::Stored::Dense([keys, values]);
        Self::prompt_launches(queries, stored, scale, window, check)
    }

    /// [`Self::attend_prompt`] over all tokens of a Glimmer cache's packed Q4 K/V: the codes and the table
    /// of [`crate::glimmer_attention::attention`]. The result is that over the unpacked K/V, bit for bit.
    pub fn attend_prompt_q4(
        queries: &Array,
        [codes, table]: [&Array; 2],
        scale: f32,
        check: impl Fn() -> Result<()>,
    ) -> Result<Array> {
        let stored = crate::prompt_attention::Stored::Packed([codes, table]);
        Self::prompt_launches(queries, stored, scale, i32::MAX, check)
    }

    fn prompt_launches(
        queries: &Array,
        stored: crate::prompt_attention::Stored<'_>,
        scale: f32,
        window: i32,
        check: impl Fn() -> Result<()>,
    ) -> Result<Array> {
        use crate::prompt_attention::Stored;
        let [first, second] = stored.arrays();
        let (&[_, _, rows, _], &[_, _, width, _]) = (queries.shape(), first.shape()) else {
            return Err("invalid prompt attention shapes".into());
        };
        if second.shape().get(2) != Some(&width) {
            return Err("invalid prompt attention shapes".into());
        }
        // The keys start with the first one that a row of the piece sees, so older keys that a cache
        // still holds cannot move the blocks of keys.
        let start = (width.saturating_sub(rows) + 1)
            .saturating_sub(window)
            .max(0);
        // A launch of whole blocks of rows repeats the bits those rows have in one launch: their first
        // key stays where it is, and they never see the keys left out after their last one.
        let step = crate::prompt_attention::launch_rows(width - start);
        submit_parts(rows, step, check, |part| {
            let seen = |a: &Array| a.try_index((.., .., start..width - (rows - part.end), ..));
            let seen = [seen(first)?, seen(second)?];
            crate::prompt_attention::attention(
                &queries.try_index((.., .., part, ..))?,
                match stored {
                    Stored::Dense(_) => Stored::Dense(seen.each_ref()),
                    Stored::Packed(_) => Stored::Packed(seen.each_ref()),
                },
                scale,
                window,
            )
        })
    }

    /// Kernel-aware LLM attention over `[B, H, Sq, D]` with native GQA and prefill tiling
    /// (sc-20676 / sc-24442).
    pub fn attend_llm(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let route = sdpa_route(queries, keys, values);
        Self::attend_llm_with_hooks(queries, keys, values, scale, mask, route, None)
    }

    /// [`Self::attend_llm`] with explicit prefill tiling `route` and an optional observation
    /// callback invoked right before each fused MLX SDPA call (used by `mlx-llm` test probes).
    pub fn attend_llm_with_hooks(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: AttnMask<'_>,
        route: Option<(i32, i32)>,
        on_fused_call: Option<FusedCallHook<'_>>,
    ) -> Result<Array> {
        let q_len = queries.shape()[2];
        match route {
            Some((rows, eval_rows)) => sdpa_tiled_prefill_impl(
                queries,
                keys,
                values,
                scale,
                mask,
                rows,
                eval_rows,
                on_fused_call,
            ),
            None => sdpa_tile_impl(queries, keys, values, scale, mask, 0, q_len, on_fused_call),
        }
    }

    /// Causal LLM attention convenience wrapper.
    pub fn attend_llm_causal(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
    ) -> Result<Array> {
        Self::attend_llm(queries, keys, values, scale, AttnMask::Causal)
    }

    /// LLM attention with optional Gemma-2 score soft-cap and MLA mismatched `q_hd != v_hd`.
    pub fn attend_llm_capped(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        softcap: Option<f32>,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let q_hd = queries.shape()[3];
        let v_hd = values.shape()[3];
        if softcap.is_none() && q_hd == v_hd {
            return Self::attend_llm(queries, keys, values, scale, mask);
        }
        Self::attend_llm_eager(queries, keys, values, scale, softcap, mask)
    }

    /// Eager `f32` LLM attention (`softmax(scale * QK^T [+ softcap] + mask) @ V`, cast back to
    /// query dtype) used when fused SDPA cannot express soft-cap or MLA mismatched head dims.
    pub fn attend_llm_eager(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        softcap: Option<f32>,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        sdpa_eager_impl(queries, keys, values, scale, softcap, mask)
    }
}

fn materialize_mask_bhsd(q: &Array, k: &Array, mask: AttnMask<'_>) -> Result<Option<Array>> {
    match mask {
        AttnMask::None => Ok(None),
        AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => Ok(Some(a.clone())),
        AttnMask::Causal => {
            if q.shape().len() < 4 || k.shape().len() < 4 {
                return Err(Error::Msg(format!(
                    "causal mask expects 4-D [B, H, S, D] operands, got q={:?}, k={:?}",
                    q.shape(),
                    k.shape()
                )));
            }
            Ok(Some(
                causal_mask(q.shape()[2], k.shape()[2])?.as_dtype(q.dtype())?,
            ))
        }
        AttnMask::SlidingCausal { window } => {
            if q.shape().len() < 4 || k.shape().len() < 4 {
                return Err(Error::Msg(format!(
                    "sliding causal mask expects 4-D [B, H, S, D] operands, got q={:?}, k={:?}",
                    q.shape(),
                    k.shape()
                )));
            }
            Ok(Some(
                sliding_causal_mask(q.shape()[2], k.shape()[2], window)?.as_dtype(q.dtype())?,
            ))
        }
    }
}

fn sdpa_budgeted_bhsd_impl(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: Option<&Array>,
    plan: AttentionPlan<'_>,
) -> Result<Array> {
    let qs = q.shape();
    if qs.len() != 4 {
        return Err(Error::Msg(format!(
            "sdpa_budgeted_bhsd expects q as [B, H, Sq, D], got {qs:?}"
        )));
    }
    for (name, a) in [("k", k), ("v", v)] {
        if a.shape().len() != 4 {
            return Err(Error::Msg(format!(
                "sdpa_budgeted_bhsd expects {name} as [B, H, Sk, D], got {:?}",
                a.shape()
            )));
        }
    }
    if let Some(m) = mask {
        if m.shape().len() < 2 {
            return Err(Error::Msg(format!(
                "sdpa_budgeted_bhsd expects a mask with a query and a key axis, got {:?}",
                m.shape()
            )));
        }
    }
    let (b, h, sq) = (qs[0], qs[1], qs[2]);
    let sk = k.shape()[2];

    let block = plan.budget.query_block(b, h, sq, sk);
    if block >= sq {
        chunk_probe::record_chunk_count(1);
        return Ok(scaled_dot_product_attention(
            q,
            k,
            v,
            scale,
            mask.map(ScaledDotProductAttentionMask::Array),
            None,
        )?);
    }

    let mut outs: Vec<Array> = Vec::with_capacity(sq.div_euclid(block) as usize + 1);
    let mut start = 0;
    while start < sq {
        if plan.is_cancelled() {
            return Err(Error::Canceled);
        }
        let len = block.min(sq - start);
        let q_chunk = slice_axis(q, 2, start, len)?;
        let chunk_mask = match mask {
            Some(m) if m.shape()[m.shape().len() - 2] == sq => {
                Some(slice_axis(m, (m.shape().len() - 2) as i32, start, len)?)
            }
            other => other.cloned(),
        };
        let out = scaled_dot_product_attention(
            &q_chunk,
            k,
            v,
            scale,
            chunk_mask
                .as_ref()
                .map(ScaledDotProductAttentionMask::Array),
            None,
        )?;
        if !crate::op_mode::is_composable_mode() && plan.budget.eval_per_chunk() {
            mlx_rs::transforms::eval([&out])?;
        }
        outs.push(out);
        start += len;
    }
    chunk_probe::record_chunk_count(outs.len());
    let refs: Vec<&Array> = outs.iter().collect();
    Ok(concatenate_axis(&refs, 2)?)
}

fn validate_gqa_head_counts(q: &Array, k: &Array, v: &Array, ctx: &str) -> Result<(i32, i32)> {
    let qs = q.shape();
    if qs.len() != 4 {
        return Err(Error::Msg(format!(
            "{ctx} expects q as [B, H, Sq, D], got {qs:?}"
        )));
    }
    for (name, a) in [("k", k), ("v", v)] {
        if a.shape().len() != 4 {
            return Err(Error::Msg(format!(
                "{ctx} expects {name} as [B, H_kv, Sk, D], got {:?}",
                a.shape()
            )));
        }
    }
    let h = qs[1];
    let h_kv = k.shape()[1];
    if h_kv <= 0 || v.shape()[1] != h_kv || h % h_kv != 0 {
        return Err(Error::Msg(format!(
            "{ctx}: incompatible grouped-query head counts q_heads={h}, k_heads={h_kv}, v_heads={}",
            v.shape()[1]
        )));
    }
    Ok((h, h_kv))
}

fn mask_head_axis_for_chunk(mask: Option<&Array>, h: i32) -> Result<Option<i32>> {
    let Some(m) = mask else {
        return Ok(None);
    };
    let ms = m.shape();
    if ms.len() < 3 {
        return Ok(None);
    }
    let axis = ms.len() - 3;
    let mh = ms[axis];
    if mh == h {
        Ok(Some(axis as i32))
    } else if mh == 1 {
        Ok(None)
    } else {
        Err(Error::Msg(format!(
            "head-chunked attention: mask head axis must be 1 or {h}, got {mh} (shape {ms:?})"
        )))
    }
}

/// Slice KV heads covering query head chunk `start..start + len`.
///
/// - When `h_kv == h`, slices `start..start + len` zero-copy.
/// - When `h_kv < h` (`groups = h / h_kv`), slices only the covering `kv_start..kv_end` KV heads,
///   expands those via [`repeat_kv`], and slices `(start % groups)..(start % groups + len)` so
///   arbitrary non-divisible `head_chunk_size` partitions work without upfront full `[B, H, Sk, D]`
///   materialization.
fn slice_kv_for_head_chunk(
    k: &Array,
    v: &Array,
    h: i32,
    h_kv: i32,
    start: i32,
    len: i32,
) -> Result<(Array, Array)> {
    if h_kv == h {
        return Ok((slice_axis(k, 1, start, len)?, slice_axis(v, 1, start, len)?));
    }
    let groups = h / h_kv;
    let kv_start = start / groups;
    let kv_end = (start + len - 1) / groups + 1;
    let kv_len = kv_end - kv_start;
    let k_cover = slice_axis(k, 1, kv_start, kv_len)?;
    let v_cover = slice_axis(v, 1, kv_start, kv_len)?;
    let k_exp = repeat_kv(&k_cover, groups)?;
    let v_exp = repeat_kv(&v_cover, groups)?;
    let offset = start % groups;
    if offset == 0 && len == kv_len * groups {
        Ok((k_exp, v_exp))
    } else {
        Ok((
            slice_axis(&k_exp, 1, offset, len)?,
            slice_axis(&v_exp, 1, offset, len)?,
        ))
    }
}

fn head_budgeted_bhsd_impl(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: Option<&Array>,
    policy: AttnPolicy<'_>,
    recompute: bool,
) -> Result<Array> {
    let plan = policy.plan;
    let (h, h_kv) = validate_gqa_head_counts(q, k, v, "sdpa_head_budgeted_bhsd")?;
    let qs = q.shape();
    let (b, sq) = (qs[0], qs[2]);
    let sk = k.shape()[2];

    let (heads_per_chunk, chunks_heads) = policy.effective_head_chunks(
        b.max(0) as u64,
        h.max(0) as u64,
        sq.max(0) as u64,
        sk.max(0) as u64,
    );
    if !chunks_heads {
        chunk_probe::record_head_chunk_count(1);
        if recompute {
            return sdpa_unfused_bhsd(q, k, v, scale, mask);
        }
        return sdpa_budgeted_bhsd_impl(q, k, v, scale, mask, plan);
    }
    let per_chunk = (heads_per_chunk.max(1) as i32).min(h);
    let mask_head_axis = mask_head_axis_for_chunk(mask, h)?;

    let mut outs: Vec<Array> = Vec::with_capacity(h.div_euclid(per_chunk) as usize + 1);
    let mut start = 0;
    while start < h {
        if plan.is_cancelled() {
            return Err(Error::Canceled);
        }
        let len = per_chunk.min(h - start);
        let q_chunk = slice_axis(q, 1, start, len)?;
        let chunk_mask = match (mask, mask_head_axis) {
            (Some(m), Some(axis)) => Some(slice_axis(m, axis, start, len)?),
            (other, _) => other.cloned(),
        };
        let out = if recompute {
            // Retain only the compact KV heads in the checkpoint inputs. Expand GQA inside
            // the existing attention checkpoint, so partial groups do not retain replicated
            // K/V tensors for every head chunk until backward.
            let groups = h / h_kv;
            let kv_start = start / groups;
            let kv_end = (start + len - 1) / groups + 1;
            let kv_len = kv_end - kv_start;
            let offset = start % groups;
            let k_cover = slice_axis(k, 1, kv_start, kv_len)?;
            let v_cover = slice_axis(v, 1, kv_start, kv_len)?;
            let mut chunk = mlx_rs::transforms::checkpoint(
                move |xs: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                    let mask = xs.get(3);
                    let (k_chunk, v_chunk) = slice_kv_for_head_chunk(
                        &xs[1],
                        &xs[2],
                        kv_len * groups,
                        kv_len,
                        offset,
                        len,
                    )
                    .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
                    Ok(vec![sdpa_unfused_bhsd(
                        &xs[0], &k_chunk, &v_chunk, scale, mask,
                    )
                    .map_err(|e| {
                        mlx_rs::error::Exception::custom(e.to_string())
                    })?])
                },
            );
            let mut inputs = vec![q_chunk, k_cover, v_cover];
            inputs.extend(chunk_mask);
            chunk(&inputs)?.remove(0)
        } else {
            let (k_chunk, v_chunk) = slice_kv_for_head_chunk(k, v, h, h_kv, start, len)?;
            sdpa_budgeted_bhsd_impl(
                &q_chunk,
                &k_chunk,
                &v_chunk,
                scale,
                chunk_mask.as_ref(),
                plan,
            )?
        };
        if !recompute && !crate::op_mode::is_composable_mode() && plan.budget.eval_per_chunk() {
            crate::exec_policy::materialize(&out)?;
        }
        outs.push(out);
        start += len;
    }
    chunk_probe::record_head_chunk_count(outs.len());
    let refs: Vec<&Array> = outs.iter().collect();
    Ok(concatenate_axis(&refs, 1)?)
}

/// MLX's own unfused SDPA (`mlx/fast.cpp` v0.32.0): `softmax(q * scale @ k^T, precise) @ v`.
fn sdpa_unfused_bhsd(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: Option<&Array>,
) -> Result<Array> {
    let (h, h_kv) = validate_gqa_head_counts(q, k, v, "sdpa_unfused_bhsd")?;
    let (k_owned, v_owned);
    let (k, v) = if h_kv == h {
        (k, v)
    } else {
        let groups = h / h_kv;
        k_owned = repeat_kv(k, groups)?;
        v_owned = repeat_kv(v, groups)?;
        (&k_owned, &v_owned)
    };
    let q = multiply(Array::from_f32(scale).as_dtype(q.dtype())?, q)?;
    let mut scores = matmul(&q, k.swap_axes(-1, -2)?)?;
    if let Some(m) = mask {
        scores = if m.dtype() == Dtype::Bool {
            let min = Array::from_f32(f32::MIN).as_dtype(scores.dtype())?;
            mlx_rs::ops::r#where(m, &scores, &min)?
        } else {
            add(&scores, m)?
        };
    }
    let probs = softmax_axis(&scores, -1, true)?;
    Ok(matmul(&probs, v)?)
}

fn sdpa_fused_impl(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: AttnMask<'_>,
    on_fused_call: Option<FusedCallHook<'_>>,
) -> Result<Array> {
    let m: Option<ScaledDotProductAttentionMask> = match mask {
        AttnMask::None => None,
        AttnMask::Causal => Some(ScaledDotProductAttentionMask::Causal),
        AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => {
            Some(ScaledDotProductAttentionMask::Array(a))
        }
        AttnMask::SlidingCausal { .. } => {
            return Err(Error::Msg(
                "sliding-window masks must be materialized by `sdpa` before dispatch (internal invariant)"
                    .into(),
            ));
        }
    };
    if let Some(cb) = on_fused_call {
        cb(queries, keys, values);
    }
    Ok(scaled_dot_product_attention(
        queries, keys, values, scale, m, None,
    )?)
}

#[allow(clippy::too_many_arguments)]
fn sdpa_tile_impl(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: AttnMask<'_>,
    c0: i32,
    c1: i32,
    on_fused_call: Option<FusedCallHook<'_>>,
) -> Result<Array> {
    with_llm_tile(queries, keys, values, mask, c0, c1, |q, k, v, m| {
        sdpa_fused_impl(q, k, v, scale, m, on_fused_call)
    })
}

fn with_llm_tile(
    queries: &Array,
    keys: &Array,
    values: &Array,
    mask: AttnMask<'_>,
    c0: i32,
    c1: i32,
    attend: impl FnOnce(&Array, &Array, &Array, AttnMask<'_>) -> Result<Array>,
) -> Result<Array> {
    let (q_len, k_len) = (queries.shape()[2], keys.shape()[2]);
    let offset = k_len - q_len;
    let whole = c0 == 0 && c1 == q_len;
    let q_tile = if whole {
        queries.clone()
    } else {
        queries.try_index((.., .., c0..c1, ..))?
    };
    let key_range = |start: i32, end: i32| -> Result<(Array, Array)> {
        if start == 0 && end == k_len {
            return Ok((keys.clone(), values.clone()));
        }
        Ok((
            keys.try_index((.., .., start..end, ..))?,
            values.try_index((.., .., start..end, ..))?,
        ))
    };
    match mask {
        AttnMask::None => attend(&q_tile, keys, values, AttnMask::None),
        AttnMask::Causal => {
            let (k, v) = key_range(0, offset + c1)?;
            attend(&q_tile, &k, &v, AttnMask::Causal)
        }
        AttnMask::SlidingCausal { window } => {
            if window <= 0 {
                return Err(Error::Msg(format!(
                    "sliding-window attention: window must be positive, got {window}"
                )));
            }
            let (first, start, end) = sliding_tile_keys(offset, c0, c1, window);
            let (k, v) = key_range(start, end)?;
            let m = sliding_mask_tile(first, c1 - c0, start, end - start, window, queries.dtype())?;
            attend(&q_tile, &k, &v, AttnMask::Additive(&m))
        }
        AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => {
            let q_axis = a.ndim() as i32 - 2;
            if !whole && a.shape()[q_axis as usize] == q_len {
                let a_tile = a.take_axis(range_index(c0, c1), q_axis)?;
                attend(&q_tile, keys, values, AttnMask::Additive(&a_tile))
            } else {
                attend(&q_tile, keys, values, AttnMask::Additive(a))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sdpa_tiled_prefill_impl(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: AttnMask<'_>,
    rows: i32,
    eval_rows: i32,
    on_fused_call: Option<FusedCallHook<'_>>,
) -> Result<Array> {
    let q_len = queries.shape()[2];
    let checkpoint = !crate::op_mode::is_composable_mode() && q_len > eval_rows;
    let mut outs: Vec<Array> =
        Vec::with_capacity(((q_len.min(eval_rows) + rows - 1) / rows) as usize);
    let mut groups = Vec::new();
    let (mut c0, mut group_start) = (0, 0);
    while c0 < q_len {
        let c1 = (c0 + rows).min(q_len);
        let out = sdpa_tile_impl(queries, keys, values, scale, mask, c0, c1, on_fused_call)?;
        outs.push(out);
        if checkpoint && (c1 - group_start >= eval_rows || c1 == q_len) {
            let refs: Vec<&Array> = outs.iter().collect();
            let group = concatenate_axis(&refs, 2)?;
            group.eval()?;
            groups.push(group);
            outs.clear();
            group_start = c1;
        }
        c0 = c1;
    }
    let refs: Vec<&Array> = if checkpoint {
        groups.iter().collect()
    } else {
        outs.iter().collect()
    };
    Ok(concatenate_axis(&refs, 2)?)
}

fn sdpa_eager_impl(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    softcap: Option<f32>,
    mask: AttnMask<'_>,
) -> Result<Array> {
    let out_dtype = queries.dtype();
    let groups = queries.shape()[1] / keys.shape()[1];
    let q = queries.as_dtype(Dtype::Float32)?;
    let k = repeat_kv(&keys.as_dtype(Dtype::Float32)?, groups)?;
    let v = repeat_kv(&values.as_dtype(Dtype::Float32)?, groups)?;
    let q_len = q.shape()[2];
    let k_len = k.shape()[2];

    let kt = k.transpose_axes(&[0, 1, 3, 2])?;
    let scores = matmul(&q, &kt)?;
    let mut scores = multiply(&scores, Array::from_f32(scale))?;
    if let Some(c) = softcap {
        scores = soft_cap(&scores, c)?;
    }
    let scores = match mask {
        AttnMask::None => scores,
        AttnMask::Causal => add(&scores, &causal_mask(q_len, k_len)?)?,
        AttnMask::Additive(a) | AttnMask::PerQueryAdditive(a) => {
            add(&scores, &a.as_dtype(Dtype::Float32)?)?
        }
        AttnMask::SlidingCausal { window } => {
            add(&scores, &sliding_causal_mask(q_len, k_len, window)?)?
        }
    };
    let last_axis = scores.ndim() as i32 - 1;
    let weights = softmax_axis(&scores, last_axis, None)?;
    let out = matmul(&weights, &v)?;
    Ok(out.as_dtype(out_dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static CHUNK_PROBE_LOCK: Mutex<()> = Mutex::new(());

    /// The CPU has no kernel for a prompt piece, and an explicit mask has none anywhere.
    #[test]
    fn prompt_pieces_keep_the_grouped_route_on_the_cpu() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let noise = |shape: &[i32]| -> Result<Array> {
                let a = mlx_rs::random::normal::<f32>(shape, None, None, None)?;
                Ok(a.as_dtype(Dtype::Bfloat16)?)
            };
            let q = noise(&[1, 32, 5, 128])?;
            let (k, v) = (noise(&[1, 2, 9, 128])?, noise(&[1, 2, 9, 128])?);
            let zeros = Array::zeros::<half::bf16>(&[1, 1, 5, 9])?;
            for mask in [
                AttnMask::Causal,
                AttnMask::SlidingCausal { window: 3 },
                AttnMask::Additive(&zeros),
            ] {
                let calls = std::cell::Cell::new(0);
                let check = || {
                    calls.set(calls.get() + 1);
                    Ok(())
                };
                let piece = AttentionOp::attend_prompt(&q, &k, &v, 0.1, mask, check)?;
                let grouped =
                    AttentionOp::attend_grouped_fp32(&q, &k, &v, 0.1, mask, false, || Ok(()))?;
                assert!(piece.array_eq(&grouped, None)?.item::<bool>());
                assert_eq!(calls.get(), 1);
            }
            Ok(())
        })
    }

    #[test]
    fn grouped_fp32_tiles_cover_live_prefix_and_bound_workspace() {
        for keys in [1, 2048, 2361, 19_210, 131_072] {
            let tile = grouped_query_rows(32, keys);
            let plane = tile * keys * 32 * 4;
            assert!((1..=128).contains(&tile));
            assert!(plane <= GROUPED_SCORE_PLANE || tile == 1);
            let bytes = grouped_fp32_workspace(2048, keys, 32, 2, 128).unwrap();
            assert!(bytes >= 6 * plane + keys * 2 * 128 * 16 + tile * 32 * 128 * 16);
            for end in [1, tile, tile + 1] {
                let offset = keys.saturating_sub(end) as i32;
                let (first, start, last) = sliding_tile_keys(offset, 0, end as i32, 2048);
                assert_eq!(first, offset);
                assert_eq!(last, offset + end as i32);
                assert_eq!(start, (first - 2047).max(0));
            }
        }
        assert!(grouped_fp32_workspace(128, u64::MAX, 32, 2, 128).is_none());
    }

    /// Absolute keys each row reads: a verified block must repeat the slices of
    /// ordinary one-token steps, inside and beyond the local window.
    #[test]
    fn grouped_fp32_verified_rows_read_their_one_token_keys() {
        let window = 2048;
        let retained = |base: i32| base.min(window - 1);
        for base in [1, 336, 2046, 2047, 4095, 17_161] {
            for rows in [2, 4] {
                let width = (retained(base) + rows) as u64;
                let groups = grouped_tiles(rows, 32, width, true);
                let most = grouped_query_rows(32, width) as usize;
                assert!(groups.iter().all(|g| (1..=most).contains(&g.len())));
                let tiles = groups.concat();
                assert_eq!(tiles, (0..rows).map(|i| (i, i + 1)).collect::<Vec<_>>());
                for (c0, c1) in tiles {
                    let origin = base - retained(base);
                    let (_, start, end) = sliding_tile_keys(retained(base), c0, c1, window);
                    let pos = base + c0;
                    let (_, one, last) = sliding_tile_keys(retained(pos), 0, 1, window);
                    let first = pos - retained(pos);
                    assert_eq!(
                        (origin + start, origin + end),
                        (first + one, first + last),
                        "base={base} row={c0}"
                    );
                }
                // Sharing one tile would show earlier rows later keys.
                assert_eq!(grouped_tiles(rows, 32, width, false), [[(0, rows)]]);
            }
        }
    }

    #[test]
    fn head_chunked_r3_policy_matches_dense_and_respects_ap3_inertness() {
        let _guard = CHUNK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let data: Vec<f32> = (0..(8 * 12 * 16))
            .map(|i| (((i * 7) % 23) as f32 - 11.0) / 13.0)
            .collect();
        let q = Array::from_slice(&data, &[1, 8, 12, 16]);
        let k = Array::from_slice(
            &data.iter().map(|v| v * 0.75 + 0.1).collect::<Vec<_>>(),
            &[1, 8, 12, 16],
        );
        let v = Array::from_slice(
            &data.iter().map(|v| v * -0.5 + 0.25).collect::<Vec<_>>(),
            &[1, 8, 12, 16],
        );

        chunk_probe::reset();
        let dense = AttentionOp::attend(AttnInputs::new(&q, &k, &v), AttnPolicy::dense()).unwrap();
        dense.eval().unwrap();
        assert_eq!(chunk_probe::last_chunk_count(), 1);
        assert_eq!(chunk_probe::last_head_chunk_count(), 0);

        chunk_probe::reset();
        let chunked = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense().with_head_chunked_r3(2),
        )
        .unwrap();
        chunked.eval().unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 4);

        let dense_vals: Vec<f32> = dense.as_slice::<f32>().to_vec();
        let chunked_vals: Vec<f32> = chunked.as_slice::<f32>().to_vec();
        assert_eq!(dense_vals.len(), chunked_vals.len());
        let max_diff = dense_vals
            .iter()
            .zip(chunked_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-5,
            "head-chunked MLX AttentionOp must preserve equivalence (max_diff={max_diff})"
        );

        // Cooperative cancellation between head chunks fails closed with Error::Canceled.
        let cancel = CancelFlag::new();
        cancel.cancel();
        let cancelled = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense()
                .with_head_chunked_r3(2)
                .with_cancel(&cancel),
        );
        assert!(matches!(cancelled, Err(Error::Canceled)));
    }

    #[test]
    fn head_chunked_gqa_non_divisible_and_masks_match_dense() {
        let _guard = CHUNK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (b, h, h_kv, sq, sk, d) = (1i32, 8i32, 2i32, 10i32, 12i32, 16i32);
        let q_data: Vec<f32> = (0..(b * h * sq * d) as usize)
            .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) / 15.0)
            .collect();
        let k_data: Vec<f32> = (0..(b * h_kv * sk * d) as usize)
            .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) / 16.0)
            .collect();
        let v_data: Vec<f32> = (0..(b * h_kv * sk * d) as usize)
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) / 17.0)
            .collect();

        let q = Array::from_slice(&q_data, &[b, h, sq, d]);
        let k = Array::from_slice(&k_data, &[b, h_kv, sk, d]);
        let v = Array::from_slice(&v_data, &[b, h_kv, sk, d]);

        let max_abs_diff = |a: &Array, c: &Array| -> f32 {
            a.eval().unwrap();
            c.eval().unwrap();
            let av = a.as_slice::<f32>();
            let cv = c.as_slice::<f32>();
            assert_eq!(av.len(), cv.len());
            av.iter()
                .zip(cv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // 1. Unmasked GQA (H=8, H_kv=2) with non-divisible head_chunk_size=3 -> 3 chunks (3+3+2).
        let dense = AttentionOp::attend(AttnInputs::new(&q, &k, &v), AttnPolicy::dense()).unwrap();
        chunk_probe::reset();
        let chunked = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense().with_head_chunked_r3(3),
        )
        .unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 3);
        let diff = max_abs_diff(&dense, &chunked);
        assert!(
            diff <= 1e-5,
            "unmasked GQA head-chunked (3) mismatch: max_diff={diff}"
        );

        // 2. Per-head additive mask [B, H, Sq, Sk].
        let per_head_mask_data: Vec<f32> = (0..(b * h * sq * sk) as usize)
            .map(|i| {
                if (i * 5 + 1) % 7 == 0 {
                    -1e4
                } else {
                    ((i % 9) as f32 - 4.0) * 0.05
                }
            })
            .collect();
        let per_head_mask = Array::from_slice(&per_head_mask_data, &[b, h, sq, sk]);
        let dense_ph = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v).with_mask(AttnMask::Additive(&per_head_mask)),
            AttnPolicy::dense(),
        )
        .unwrap();
        chunk_probe::reset();
        let chunked_ph = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v).with_mask(AttnMask::Additive(&per_head_mask)),
            AttnPolicy::dense().with_head_chunked_r3(3),
        )
        .unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 3);
        let diff_ph = max_abs_diff(&dense_ph, &chunked_ph);
        assert!(
            diff_ph <= 1e-5,
            "per-head masked GQA head-chunked (3) mismatch: max_diff={diff_ph}"
        );

        // 3. Broadcast additive mask [B, 1, Sq, Sk].
        let broadcast_mask_data: Vec<f32> = (0..(b * sq * sk) as usize)
            .map(|i| {
                if (i * 3 + 2) % 5 == 0 {
                    -1e4
                } else {
                    ((i % 7) as f32 - 3.0) * 0.05
                }
            })
            .collect();
        let broadcast_mask = Array::from_slice(&broadcast_mask_data, &[b, 1, sq, sk]);
        let dense_bc = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v).with_mask(AttnMask::Additive(&broadcast_mask)),
            AttnPolicy::dense(),
        )
        .unwrap();
        chunk_probe::reset();
        let chunked_bc = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v).with_mask(AttnMask::Additive(&broadcast_mask)),
            AttnPolicy::dense().with_head_chunked_r3(3),
        )
        .unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 3);
        let diff_bc = max_abs_diff(&dense_bc, &chunked_bc);
        assert!(
            diff_bc <= 1e-5,
            "broadcast masked GQA head-chunked (3) mismatch: max_diff={diff_bc}"
        );

        // 4. HeadsRecomputed GQA fast path (!chunks_heads) and chunked path (head_chunk_size=3).
        chunk_probe::reset();
        let recompute_fast = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense().with_chunk_axis(AttnChunkAxis::HeadsRecomputed),
        )
        .unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 1);
        assert!(max_abs_diff(&dense, &recompute_fast) <= 1e-5);

        chunk_probe::reset();
        let recompute_chunked = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense()
                .with_head_chunked_r3(3)
                .with_chunk_axis(AttnChunkAxis::HeadsRecomputed),
        )
        .unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 3);
        assert!(max_abs_diff(&dense, &recompute_chunked) <= 1e-5);

        // 5. Invalid GQA head counts fail closed (H=8, H_kv=3).
        let bad_k = Array::zeros::<f32>(&[b, 3, sk, d]).unwrap();
        let bad_v = Array::zeros::<f32>(&[b, 3, sk, d]).unwrap();
        assert!(AttentionOp::attend(
            AttnInputs::new(&q, &bad_k, &bad_v),
            AttnPolicy::dense().with_head_chunked_r3(3),
        )
        .is_err());
    }

    #[test]
    fn f32_scores_round_normalized_probabilities_before_value_product() {
        let q = Array::from_slice(&[1.0_f32], &[1, 1, 1, 1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let k = Array::from_slice(&[0.0_f32, 1.0], &[1, 1, 2, 1]);
        let v = Array::from_slice(&[-3.0_f32, 1.0], &[1, 1, 2, 1]);
        let output = AttentionOp::attend_bhsd_f32_scores(&q, &k, &v, 1.0).unwrap();
        assert_eq!(output.dtype(), Dtype::Bfloat16);
        // Softmax(0,1) rounds to [0.26953125, 0.73046875] in BF16.
        assert_eq!(
            output.as_dtype(Dtype::Float32).unwrap().item::<f32>(),
            -0.078125
        );
    }

    #[test]
    fn materialized_f32_scores_head_chunks_and_honors_cancellation() {
        let _guard = CHUNK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let data: Vec<f32> = (0..(8 * 10 * 16))
            .map(|i| (((i * 7) % 23) as f32 - 11.0) / 13.0)
            .collect();
        let q = Array::from_slice(&data, &[1, 8, 10, 16]);
        let k = Array::from_slice(
            &data.iter().map(|v| v * 0.75 + 0.1).collect::<Vec<_>>(),
            &[1, 8, 10, 16],
        );
        let v = Array::from_slice(
            &data.iter().map(|v| v * -0.5 + 0.25).collect::<Vec<_>>(),
            &[1, 8, 10, 16],
        );

        let dense = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense().with_kernel(AttnKernelPreference::MaterializedF32Scores),
        )
        .unwrap();
        dense.eval().unwrap();

        chunk_probe::reset();
        let policy = AttnPolicy::dense()
            .with_kernel(AttnKernelPreference::MaterializedF32Scores)
            .with_head_chunked_r3(2);
        assert!(policy.plan.budget.eval_per_chunk());
        let chunked = AttentionOp::attend(AttnInputs::new(&q, &k, &v), policy).unwrap();
        chunked.eval().unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 4);

        let max_diff = dense
            .as_slice::<f32>()
            .iter()
            .zip(chunked.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-5,
            "MaterializedF32Scores head-chunked mismatch (max_diff={max_diff})"
        );

        let cancel = CancelFlag::new();
        cancel.cancel();
        let cancelled =
            AttentionOp::attend(AttnInputs::new(&q, &k, &v), policy.with_cancel(&cancel));
        assert!(matches!(cancelled, Err(Error::Canceled)));
    }

    #[test]
    fn bf16_rounded_eager_pricing_agrees_with_unchunked_dispatch() {
        let _guard = CHUNK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (b, h, sq, sk, d) = (1i32, 8i32, 10i32, 12i32, 16i32);
        let q = Array::from_slice(
            &(0..(b * h * sq * d) as usize)
                .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) / 13.0)
                .collect::<Vec<_>>(),
            &[b, h, sq, d],
        );
        let k = Array::from_slice(
            &(0..(b * h * sk * d) as usize)
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) / 14.0)
                .collect::<Vec<_>>(),
            &[b, h, sk, d],
        );
        let v = Array::from_slice(
            &(0..(b * h * sk * d) as usize)
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) / 17.0)
                .collect::<Vec<_>>(),
            &[b, h, sk, d],
        );

        let shape = gen_core::attention::R3AttentionShape {
            batch: b as u64,
            heads: h as u64,
            q_len: sq as u64,
            k_len: sk as u64,
            head_dim: d as u64,
            element_bytes: 2,
        };
        let bf16_base = AttnPolicy::dense().with_kernel(AttnKernelPreference::Bf16RoundedEager);
        let bf16_head_cap = bf16_base.with_head_chunked_r3(2);

        // Pricing and planner agree with dispatch: Bf16RoundedEager never head-chunks.
        assert_eq!(
            bf16_head_cap.effective_head_chunks(b as u64, h as u64, sq as u64, sk as u64),
            (h as u64, false)
        );
        let priced =
            gen_core::attention::price_r3_attention(shape, bf16_head_cap, None, 0).unwrap();
        assert_eq!(priced.active_heads, h as u64);
        assert_eq!(priced.active_query_rows, sq as u64);
        assert_eq!(priced.num_chunks, 1);
        assert_eq!(priced.retained_score_bytes, priced.unchunked_score_bytes);
        assert!(matches!(
            gen_core::attention::price_head_chunked_r3_attention(
                shape,
                Some(2),
                bf16_base,
                None,
                0
            ),
            Err(gen_core::Error::Unsupported(_))
        ));

        // Dispatch skips head chunking and matches the unchunked Bf16RoundedEager baseline.
        let dense = AttentionOp::attend(AttnInputs::new(&q, &k, &v), bf16_base).unwrap();
        dense.eval().unwrap();
        chunk_probe::reset();
        let requested_chunked =
            AttentionOp::attend(AttnInputs::new(&q, &k, &v), bf16_head_cap).unwrap();
        requested_chunked.eval().unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 0);
        let dense_f32 = dense.as_dtype(Dtype::Float32).unwrap();
        let req_f32 = requested_chunked.as_dtype(Dtype::Float32).unwrap();
        dense_f32.eval().unwrap();
        req_f32.eval().unwrap();
        let max_diff = dense_f32
            .as_slice::<f32>()
            .iter()
            .zip(req_f32.as_slice::<f32>().iter())
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0);
    }

    #[test]
    fn mlx_eager_head_and_query_subdivision_agrees_with_r3_pricing() {
        let _guard = CHUNK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (b, h, sq, sk, d) = (1i32, 8i32, 16i32, 16i32, 8i32);
        let q = Array::from_slice(
            &(0..(b * h * sq * d) as usize)
                .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) / 13.0)
                .collect::<Vec<_>>(),
            &[b, h, sq, d],
        );
        let k = Array::from_slice(
            &(0..(b * h * sk * d) as usize)
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) / 14.0)
                .collect::<Vec<_>>(),
            &[b, h, sk, d],
        );
        let v = Array::from_slice(
            &(0..(b * h * sk * d) as usize)
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) / 17.0)
                .collect::<Vec<_>>(),
            &[b, h, sk, d],
        );
        let additive_mask = Array::from_slice(
            &(0..(b * h * sq * sk) as usize)
                .map(|i| {
                    if (i * 5 + 1) % 7 == 0 {
                        -2.0f32
                    } else {
                        0.0f32
                    }
                })
                .collect::<Vec<_>>(),
            &[b, h, sq, sk],
        );
        let shape = gen_core::attention::R3AttentionShape {
            batch: b as u64,
            heads: h as u64,
            q_len: sq as u64,
            k_len: sk as u64,
            head_dim: d as u64,
            element_bytes: 4,
        };
        // One full head is 1 * 16 * 16 = 256 score elements > 64 budget -> 8 head chunks x 4 query chunks.
        let tight_budget = AttentionBudget::from_score_elements(64, true);

        for kernel in [
            AttnKernelPreference::MaterializedF32Scores,
            AttnKernelPreference::EagerPreciseF32,
            AttnKernelPreference::Materialized,
        ] {
            let dense_policy = AttnPolicy::dense().with_kernel(kernel);
            let bounded_policy = dense_policy
                .with_budget(tight_budget)
                .with_head_chunked_r3(2);
            let priced =
                gen_core::attention::price_r3_attention(shape, bounded_policy, None, 0).unwrap();
            assert_eq!(priced.active_heads, 1);
            assert_eq!(priced.active_query_rows, 4);
            assert_eq!(priced.num_chunks, 32);

            for mask in [
                AttnMask::None,
                AttnMask::Causal,
                AttnMask::Additive(&additive_mask),
            ] {
                let dense =
                    AttentionOp::attend(AttnInputs::new(&q, &k, &v).with_mask(mask), dense_policy)
                        .unwrap();
                dense.eval().unwrap();
                chunk_probe::reset();
                let chunked = AttentionOp::attend(
                    AttnInputs::new(&q, &k, &v).with_mask(mask),
                    bounded_policy,
                )
                .unwrap();
                chunked.eval().unwrap();
                assert_eq!(chunk_probe::last_head_chunk_count(), 8);
                assert_eq!(chunk_probe::last_chunk_count(), 4);
                let max_diff = dense
                    .as_slice::<f32>()
                    .iter()
                    .zip(chunked.as_slice::<f32>().iter())
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "kernel={kernel:?} max_diff={max_diff} exceeded tolerance"
                );
            }
        }
    }
}

#[cfg(test)]
mod pag_rows_tests {
    use super::*;
    use std::cell::RefCell;

    /// `[B, 2, rows, 4]` with every element distinct per `offset`.
    fn rows(batch: i32, rows: i32, offset: f32) -> Array {
        let n = batch * 2 * rows * 4;
        let values: Vec<f32> = (0..n).map(|i| offset + i as f32).collect();
        Array::from_slice(&values, &[batch, 2, rows, 4])
    }

    fn part(a: &Array, start: i32, len: i32) -> Array {
        slice_axis(a, 2, start, len).unwrap()
    }

    /// Same shape, dtype and every value (evaluated by MLX, so views need no packing).
    fn same(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape()
            && a.dtype() == b.dtype()
            && mlx_rs::ops::array_eq(a, b, false).unwrap().item::<bool>()
    }

    /// What a fake kernel saw: query rows, key rows and the mask's query rows (if any).
    type Seen = RefCell<Vec<(i32, i32, Option<i32>)>>;

    /// The shared row partition with a fake kernel that returns its query rows `+ 1000`: no
    /// attention runs, so every output row names where it came from.
    fn run(
        q: &Array,
        kv: &Array,
        mask: Option<&Array>,
        perturbation: AttnPerturbation,
        seen: &Seen,
    ) -> Result<Array> {
        let inputs = AttnInputs::new(q, kv, kv)
            .with_mask(mask.map_or(AttnMask::None, AttnMask::PerQueryAdditive));
        AttentionOp::attend_with_kernel(
            inputs,
            AttnPolicy::dense().with_perturbation(perturbation),
            |rows| {
                seen.borrow_mut().push((
                    rows.q.shape()[2],
                    rows.k.shape()[2],
                    rows.mask.as_array().map(|m| m.shape()[2]),
                ));
                Ok(add(rows.q, Array::from_f32(1000.0))?)
            },
        )
    }

    #[test]
    fn attend_with_kernel_partitions_rows_and_splices_values_without_attention() {
        let q = rows(2, 7, 0.0);
        let kv = rows(2, 12, 5000.0);
        let seen = Seen::default();
        let marked =
            |a: &Array, start, len| part(&add(a, Array::from_f32(1000.0)).unwrap(), start, len);

        // Inner span: attended rows on both sides, each part one kernel call over every key.
        let kv7 = slice_axis(&kv, 2, 0, 7).unwrap();
        let out = run(
            &q,
            &kv7,
            None,
            AttnPerturbation::PagSpan(PagSpan::new(2, 3, 2)),
            &seen,
        )
        .unwrap();
        assert_eq!(out.shape(), &[2, 2, 7, 4]);
        assert!(same(&part(&out, 0, 2), &marked(&q, 0, 2)));
        assert!(same(&part(&out, 2, 3), &part(&kv7, 2, 3)));
        assert!(same(&part(&out, 5, 2), &marked(&q, 5, 2)));
        assert_eq!(seen.take(), [(2, 7, None), (2, 7, None)]);

        // Leading span (video-first, FLUX 3 image rows).
        let out = run(
            &q,
            &kv7,
            None,
            AttnPerturbation::PagSpan(PagSpan::leading(4)),
            &seen,
        )
        .unwrap();
        assert!(same(&part(&out, 0, 4), &part(&kv7, 0, 4)));
        assert!(same(&part(&out, 4, 3), &marked(&q, 4, 3)));
        assert_eq!(seen.take(), [(3, 7, None)]);

        // Key-only rows: queries [text 3, video 4] over keys [text 3, reference 5, video 4]; the
        // perturbed video rows take the values past the reference rows, and a per-query mask is
        // narrowed to the attended queries while a broadcast one is passed whole.
        let span = AttnPerturbation::PagSpan(PagSpan::new(3, 4, 8));
        let per_query = mlx_rs::ops::zeros::<f32>(&[2, 1, 7, 12]).unwrap();
        let broadcast = mlx_rs::ops::zeros::<f32>(&[2, 1, 1, 12]).unwrap();
        for (mask, mask_rows) in [
            (None, None),
            (Some(&per_query), Some(3)),
            (Some(&broadcast), Some(1)),
        ] {
            let out = run(&q, &kv, mask, span, &seen).unwrap();
            assert_eq!(out.shape(), &[2, 2, 7, 4]);
            assert!(same(&part(&out, 0, 3), &marked(&q, 0, 3)));
            assert!(same(&part(&out, 3, 4), &part(&kv, 8, 4)));
            assert_eq!(seen.take(), [(3, 12, mask_rows)]);
        }

        // PagPrefix keeps its contract, including a pre-sliced q and a mask over every row.
        let prefix = AttnPerturbation::PagPrefix { prefix_len: 3 };
        let full_mask = mlx_rs::ops::zeros::<f32>(&[2, 1, 12, 12]).unwrap();
        let q3 = slice_axis(&q, 2, 0, 3).unwrap();
        for (query, mask, mask_rows) in [
            (&rows(2, 12, 0.0), None, None),
            (&q3, Some(&full_mask), Some(3)),
        ] {
            let out = run(query, &kv, mask, prefix, &seen).unwrap();
            assert_eq!(out.shape(), &[2, 2, 12, 4]);
            assert!(same(&part(&out, 0, 3), &marked(query, 0, 3)));
            assert!(same(&part(&out, 3, 9), &part(&kv, 3, 9)));
            assert_eq!(seen.take(), [(3, 12, mask_rows)]);
        }

        // No attended row: the values, and the kernel never runs; cancellation is honoured.
        let out = run(
            &q,
            &kv7,
            None,
            AttnPerturbation::PagSpan(PagSpan::leading(7)),
            &seen,
        )
        .unwrap();
        assert!(same(&out, &kv7));
        let out = run(
            &q3,
            &kv,
            None,
            AttnPerturbation::PagPrefix { prefix_len: 0 },
            &seen,
        )
        .unwrap();
        assert!(same(&out, &kv));
        assert!(seen.take().is_empty());
        let cancel = CancelFlag::new();
        cancel.cancel();
        let canceled = AttentionOp::attend_with_kernel(
            AttnInputs::new(&q, &kv7, &kv7),
            AttnPolicy::dense()
                .with_cancel(&cancel)
                .with_perturbation(AttnPerturbation::PagSpan(PagSpan::leading(7))),
            |_| unreachable!("no row attends"),
        );
        assert!(matches!(canceled, Err(Error::Canceled)));

        // No perturbed row: one kernel call over the untouched inputs.
        let broadcast_q = slice_axis(&per_query, 2, 0, 1).unwrap();
        for perturbation in [
            AttnPerturbation::None,
            AttnPerturbation::PagSpan(PagSpan::new(4, 0, 9)),
            AttnPerturbation::PagPrefix { prefix_len: 12 },
        ] {
            let query = if perturbation == (AttnPerturbation::PagPrefix { prefix_len: 12 }) {
                rows(2, 12, 0.0)
            } else {
                q.clone()
            };
            let len = query.shape()[2];
            let out = run(&query, &kv, Some(&broadcast_q), perturbation, &seen).unwrap();
            assert!(same(&out, &marked(&query, 0, len)));
            assert_eq!(seen.take(), [(len, 12, Some(1))]);
        }

        // STG returns V whole.
        let out = run(&q, &kv, None, AttnPerturbation::StgBypass, &seen).unwrap();
        assert!(same(&out, &kv));
        assert!(seen.take().is_empty());
    }

    /// `[2, 1, n, 9]` additive mask whose row `r` is `r * 10_000` in every column.
    fn row_mask(n: i32) -> Array {
        let values: Vec<f32> = (0..2 * n * 9)
            .map(|i| ((i / 9) % n) as f32 * 10_000.0)
            .collect();
        Array::from_slice(&values, &[2, 1, n, 9])
    }

    /// A span without its queries (a caller that never projects the perturbed rows' `Q`): queries
    /// `[text 3, reference 2]` over keys `[text 3, target 4, reference 2]` give the output rows
    /// `[text, target values, reference]`, and a per-query operand is cut by `q` row when it has
    /// `q`'s rows and by output row when it has every output row. Twin of the Candle test.
    #[test]
    fn attend_with_kernel_takes_a_span_without_its_queries() {
        let q = rows(2, 5, 0.0);
        let kv = rows(2, 9, 5000.0);
        let seen = Seen::default();
        let span = AttnPerturbation::PagSpan(PagSpan::new(3, 4, 3).without_span_queries());
        // The fake kernel returns its query rows `+ 1000`, plus its mask rows' first column.
        let kernel = |rows: AttnInputs<'_>| -> Result<Array> {
            seen.borrow_mut().push((
                rows.q.shape()[2],
                rows.k.shape()[2],
                rows.mask.as_array().map(|m| m.shape()[2]),
            ));
            let out = add(rows.q, Array::from_f32(1000.0))?;
            Ok(match rows.mask.as_array() {
                Some(mask) => add(&out, slice_axis(mask, 3, 0, 1)?)?,
                None => out,
            })
        };
        // `q` rows `start..start + len` marked like the kernel, with mask rows `mask_start..`.
        let marked = |start: i32, len: i32, mask_start: Option<i32>| {
            let rows = add(part(&q, start, len), Array::from_f32(1000.0)).unwrap();
            match mask_start {
                Some(m) => add(
                    &rows,
                    slice_axis(&part(&row_mask(m + len), m, len), 3, 0, 1).unwrap(),
                )
                .unwrap(),
                None => rows,
            }
        };
        for (mask, before, after) in [
            (None, None, None),
            (Some(row_mask(5)), Some(0), Some(3)),
            (Some(row_mask(9)), Some(0), Some(7)),
        ] {
            let inputs = AttnInputs::new(&q, &kv, &kv).with_mask(
                mask.as_ref()
                    .map_or(AttnMask::None, AttnMask::PerQueryAdditive),
            );
            let out = AttentionOp::attend_with_kernel(
                inputs,
                AttnPolicy::dense().with_perturbation(span),
                kernel,
            )
            .unwrap();
            assert_eq!(out.shape(), &[2, 2, 9, 4]);
            assert!(same(&part(&out, 0, 3), &marked(0, 3, before)));
            assert!(same(&part(&out, 3, 4), &part(&kv, 3, 4)));
            assert!(same(&part(&out, 7, 2), &marked(3, 2, after)));
            let mask_rows = mask.as_ref().map(|_| 3);
            assert_eq!(
                seen.take(),
                [(3, 9, mask_rows), (2, 9, mask_rows.map(|_| 2))]
            );
        }

        // Without rows after it, the span is the pre-sliced trailing PagPrefix.
        let q3 = part(&q, 0, 3);
        let kv7 = part(&kv, 0, 7);
        let prefix = AttentionOp::attend_with_kernel(
            AttnInputs::new(&q3, &kv7, &kv7),
            AttnPolicy::dense().with_perturbation(AttnPerturbation::PagPrefix { prefix_len: 3 }),
            kernel,
        )
        .unwrap();
        let spanned = AttentionOp::attend_with_kernel(
            AttnInputs::new(&q3, &kv7, &kv7),
            AttnPolicy::dense().with_perturbation(span),
            kernel,
        )
        .unwrap();
        assert!(same(&prefix, &spanned));
        seen.take();

        // A span whose `query_start` lies past `q` is refused.
        let past = AttnPerturbation::PagSpan(PagSpan::new(6, 1, 0).without_span_queries());
        let err = AttentionOp::attend_with_kernel(
            AttnInputs::new(&q, &kv, &kv),
            AttnPolicy::dense().with_perturbation(past),
            kernel,
        )
        .unwrap_err();
        assert!(err.to_string().contains("PAG span"), "{err}");
        assert!(seen.take().is_empty());
    }

    #[test]
    fn attend_with_kernel_matches_the_kernel_dtype_and_refuses_unsupported_routes() {
        let q = rows(1, 5, 0.0);
        let kv = rows(1, 5, 100.0).as_dtype(Dtype::Bfloat16).unwrap();
        // A family kernel whose output dtype differs from V (FP32 accumulation): the spliced value
        // rows follow the attended rows' dtype.
        let out = AttentionOp::attend_with_kernel(
            AttnInputs::new(&q, &kv, &kv),
            AttnPolicy::dense().with_perturbation(AttnPerturbation::PagSpan(PagSpan::leading(2))),
            |rows| Ok(rows.q.clone()),
        )
        .unwrap();
        assert_eq!(out.dtype(), Dtype::Float32);
        assert!(same(
            &part(&out, 0, 2),
            &part(&kv, 0, 2).as_dtype(Dtype::Float32).unwrap()
        ));

        let span =
            AttnPolicy::dense().with_perturbation(AttnPerturbation::PagSpan(PagSpan::new(4, 2, 0)));
        let err =
            AttentionOp::attend_with_kernel(AttnInputs::new(&q, &q, &q), span, |r| Ok(r.q.clone()))
                .unwrap_err();
        assert!(err.to_string().contains("PAG span"), "{err}");
        let pag =
            AttnPolicy::dense().with_perturbation(AttnPerturbation::PagSpan(PagSpan::leading(2)));
        for mask in [AttnMask::Causal, AttnMask::SlidingCausal { window: 2 }] {
            let err = AttentionOp::attend_with_kernel(
                AttnInputs::new(&q, &q, &q).with_mask(mask),
                pag,
                |r| Ok(r.q.clone()),
            )
            .unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "{err}");
        }
        // Rows are axis 2 of `[B, H, S, D]`: a rank-3 `[N, S, D]` call (axis 2 is the head dim) is
        // refused, including a prefix equal to the head dim that would otherwise attend every row.
        let flat_q = q.reshape(&[2, 5, 4]).unwrap();
        for perturbation in [
            AttnPerturbation::PagPrefix { prefix_len: 4 },
            AttnPerturbation::PagSpan(PagSpan::leading(2)),
        ] {
            let err = AttentionOp::attend_with_kernel(
                AttnInputs::new(&flat_q, &flat_q, &flat_q),
                AttnPolicy::dense().with_perturbation(perturbation),
                |_| unreachable!("a rank-3 PAG call never reaches the kernel"),
            )
            .unwrap_err();
            assert!(err.to_string().contains("[B, H, S, D]"), "{err}");
        }
    }

    /// The private [`AttentionOp::attend_bhsd_pag`] split before SW-F405, kept verbatim as the
    /// oracle of the shared row partition that replaced it.
    fn retired_attend_bhsd_pag(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        prefix_len: usize,
        mask: AttnMask<'_>,
        policy: AttnPolicy<'_>,
    ) -> Result<Array> {
        let vs = v.shape();
        if vs.len() != 4 {
            return Err(Error::Msg(format!(
                "attend_bhsd_pag expects v as [B, H, S, D], got {vs:?}"
            )));
        }
        if matches!(mask, AttnMask::Causal | AttnMask::SlidingCausal { .. }) {
            return Err(Error::Unsupported(
                "attend_bhsd_pag does not support implicit Causal/SlidingCausal masks".into(),
            ));
        }
        let seq = vs[2].max(0) as usize;
        match validate_pag_prefix(seq, prefix_len)? {
            PagPrefixPlan::BypassAll => {
                if policy.is_cancelled() {
                    return Err(Error::Canceled);
                }
                Ok(v.clone())
            }
            PagPrefixPlan::AttendAll => AttentionOp::attend_bhsd(
                q,
                k,
                v,
                scale,
                mask,
                policy.with_perturbation(AttnPerturbation::None),
            ),
            PagPrefixPlan::Split {
                prefix_len,
                suffix_len,
            } => {
                let qs = q.shape();
                if qs.len() != 4 {
                    return Err(Error::Msg(format!(
                        "attend_bhsd_pag expects q as [B, H, Sq, D], got {qs:?}"
                    )));
                }
                let p = prefix_len as i32;
                let s_len = suffix_len as i32;
                let q_prefix = if qs[2] == vs[2] {
                    slice_axis(q, 2, 0, p)?
                } else if qs[2] == p {
                    q.clone()
                } else {
                    return Err(Error::Msg(format!(
                        "attend_bhsd_pag: q query len {} must equal seq {} or prefix_len {p}",
                        qs[2], vs[2]
                    )));
                };
                let prefix_mask_storage;
                let prefix_mask = match mask {
                    AttnMask::None => AttnMask::None,
                    AttnMask::Additive(m) | AttnMask::PerQueryAdditive(m)
                        if m.shape().len() >= 2 && m.shape()[m.shape().len() - 2] == vs[2] =>
                    {
                        prefix_mask_storage = slice_axis(m, (m.shape().len() - 2) as i32, 0, p)?;
                        AttnMask::Additive(&prefix_mask_storage)
                    }
                    AttnMask::Additive(m) | AttnMask::PerQueryAdditive(m) => AttnMask::Additive(m),
                    AttnMask::Causal | AttnMask::SlidingCausal { .. } => {
                        return Err(Error::Unsupported(
                            "attend_bhsd_pag does not support implicit Causal/SlidingCausal masks"
                                .into(),
                        ));
                    }
                };
                let out_prefix = AttentionOp::attend_bhsd(
                    &q_prefix,
                    k,
                    v,
                    scale,
                    prefix_mask,
                    policy.with_perturbation(AttnPerturbation::None),
                )?;
                let v_suffix = slice_axis(v, 2, p, s_len)?;
                Ok(concatenate_axis(&[&out_prefix, &v_suffix], 2)?)
            }
        }
    }

    /// `PagPrefix` through [`AttentionOp::attend`], [`AttentionOp::attend_bhsd`] and
    /// [`AttentionOp::attend_bhsd_pag`] is bit-identical to the retired private split: every prefix
    /// end, full and pre-sliced `q`, no, per-query and broadcast masks, unbounded and
    /// query-chunked. MLX twin of the Candle proof of the same name.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_rows_are_bit_identical_to_the_retired_pag_prefix_split() {
        let seq = 9;
        let make = |rows: i32, offset: usize| {
            let values: Vec<f32> = (0..(2 * 3 * rows * 8) as usize)
                .map(|i| (((i * 7 + offset) % 29) as f32 - 14.0) / 16.0)
                .collect();
            Array::from_slice(&values, &[2, 3, rows, 8])
        };
        let (q, k, v) = (make(seq, 1), make(seq, 5), make(seq, 11));
        let per_query = mlx_rs::ops::multiply(
            slice_axis(&make(seq, 3), 1, 0, 1)
                .unwrap()
                .reshape(&[2, 1, seq, 8])
                .unwrap(),
            Array::from_f32(0.5),
        )
        .unwrap();
        let per_query =
            concatenate_axis(&[&per_query, &slice_axis(&per_query, 3, 0, 1).unwrap()], 3).unwrap();
        let broadcast = slice_axis(&per_query, 2, 0, 1).unwrap();
        let scale = effective_scale(8, AttnScale::Default);
        for budget in [
            AttentionPlan::UNBOUNDED,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(2 * 3 * 9 * 2, false)),
        ] {
            let policy = AttnPolicy::dense().with_plan(budget);
            for prefix_len in [0, 4, seq] {
                for pre_sliced in [false, true] {
                    let query = if pre_sliced {
                        slice_axis(&q, 2, 0, prefix_len).unwrap()
                    } else {
                        q.clone()
                    };
                    for mask in [None, Some(&per_query), Some(&broadcast)] {
                        let mask = mask.map_or(AttnMask::None, AttnMask::Additive);
                        let case =
                            format!("{budget:?} prefix {prefix_len} pre-sliced {pre_sliced}");
                        let p = prefix_len as usize;
                        let retired =
                            retired_attend_bhsd_pag(&query, &k, &v, scale, p, mask, policy);
                        let perturbed =
                            policy.with_perturbation(AttnPerturbation::PagPrefix { prefix_len: p });
                        let shared = [
                            AttentionOp::attend_bhsd_pag(&query, &k, &v, scale, p, mask, policy),
                            AttentionOp::attend_bhsd(&query, &k, &v, scale, mask, perturbed),
                            AttentionOp::attend(
                                AttnInputs::new(&query, &k, &v).with_mask(mask),
                                perturbed,
                            ),
                        ];
                        match retired {
                            Ok(retired) => {
                                for shared in shared {
                                    let shared = shared.unwrap();
                                    assert_eq!(retired.shape(), shared.shape(), "{case}");
                                    assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                                    assert!(
                                        mlx_rs::ops::array_eq(&retired, &shared, false)
                                            .unwrap()
                                            .item::<bool>(),
                                        "{case}"
                                    );
                                }
                            }
                            Err(_) => assert!(shared.iter().all(Result::is_err), "{case}"),
                        }
                    }
                }
            }
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED attention::pag_rows_tests::shared_pag_rows_are_bit_identical_to_the_retired_pag_prefix_split"
        );
    }
}

#[cfg(test)]
mod prompt_tests {
    use super::*;

    #[test]
    fn a_prompt_piece_stops_between_two_launches() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let built = std::cell::RefCell::new(Vec::new());
            let run = |allowed: usize| {
                built.take();
                let check = || match built.borrow().len() < allowed {
                    true => Ok(()),
                    false => Err("cancelled".into()),
                };
                submit_parts(70, 32, check, |part| {
                    built.borrow_mut().push([part.start, part.end]);
                    Ok(Array::zeros::<f32>(&[1, 1, part.end - part.start, 2])?)
                })
            };
            assert_eq!(run(3)?.shape(), [1, 1, 70, 2]);
            assert_eq!(built.take(), [[0, 32], [32, 64], [64, 70]]);
            assert!(run(1).unwrap_err().to_string().contains("cancelled"));
            assert_eq!(built.take(), [[0, 32]]);
            Ok(())
        })
    }
}
