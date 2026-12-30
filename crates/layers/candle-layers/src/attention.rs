//! Unified Candle backend `AttentionOp` (`SW-6986` / `BACK-2` / `BACK-4`).
//!
//! Single production home for Candle scaled-dot-product attention across both media (`candle-gen*`)
//! and LLM (`candle-llm`) engines:
//!
//! - Fused-attention dispatch (FlashAttention-2, opt-in Sage INT8 `Q·Kᵀ`, opt-in Sol-Attn sparse
//!   block-routed kernel), process-wide toggles, thread-scoped overrides, autograd/training gates,
//!   and per-path diagnostic counters (`sc-26691`, `SW-6130`, `SW-6131`, `SW-6132`, `SW-6137`).
//! - i32-overflow-safe query-row-chunked materialized attention over 4-D `[B, H, Sq, D]` and 3-D
//!   flat `[N, Sq, D]` shapes (`sc-9116`, `SC-15796`, `SC-16007`), including key-padding prefix
//!   optimization (`attend_bhsd_key_prefix`).
//! - MiniMax-H3 half-dtype `f32`-score materialized fallback (`attend_bhsd_f32_scores`, `SW-7091`).
//! - Perturbed-Attention Guidance over any contiguous span of query rows (`PagSpan`, with
//!   `PagPrefix` its trailing case; `attend_with_kernel` for family kernels, SW-F405) and
//!   Spatio-Temporal Guidance (`StgBypass`).
//! - Normalized Attention Guidance over packed prompt branches (`AttnInputs::with_nag`, SW-7516).
//! - Structured sparse dispatch seam (`Veda` with automatic dense fallback).
//! - Block-diagonal `cu_seqlens` vision attention (`attend_windowed_cu_seqlens`) and 3-D `[H, S, D]`
//!   attention (`attend_3d_hsd`).
//! - Specialized exact numeric modes: GPT-OSS learnable per-head sinks (`attend_bhsd_sinks`),
//!   Gemma-2 soft-cap (`attend_bhsd_softcap`), T5/UMT5 relative-position bias
//!   (`attend_bhsd_rel_pos_bias`), MOSS-Image edit `bf16`-rounded eager
//!   (`attend_bhsd_bf16_rounded`), and the Metal `candle_nn::ops::sdpa` that
//!   [`AttnPolicy::metal_sdpa`] asks for (`attend_bhsd_metal_sdpa`).
//! - LLM attention suite: dense/causal FlashAttention-2 (`attend_llm`), ragged varlen
//!   FlashAttention-2 (`attend_llm_varlen`), zero-copy GQA folded matmul (`attend_llm_gqa`),
//!   i32-safe tiled eager attention with sliding-window / additive-sliding masks, and CUDA
//!   length-aware `decode_attention` (`attend_decode_cuda`).

use std::cell::Cell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor, D};
use candle_nn::ops::softmax_last_dim;

pub use candle_quant_kernels::decode_attention::{DecodeAttnSpec, HeldColumns};
pub use candle_quant_kernels::sage_attention::{KCentering, PvPrecision};
pub use candle_quant_kernels::sol_attention::{SolConfig, SolSelection, SOL_HEAD_DIM};
pub use gen_core::attention::{
    effective_scale, effective_scale_f64, i32_safe_query_chunk_rows, key_prefix_plan,
    plan_pag_rows, validate_pag_prefix, AttentionBudget, AttentionPlan, AttnChunkAxis,
    AttnKernelPreference, AttnMaskMode, AttnPerturbation, AttnPolicy, AttnScale, AttnSparseMode,
    KeyPrefixPlan, PagPrefixPlan, PagRows, PagSpan, CONSTRAINED_ATTN_SCORES_BUDGET,
    VIDEO_ATTENTION_SCORE_ELEMENTS,
};
pub use gen_core::nag::AttnNag;

use crate::{CandleError, Result};

/// Disallowed-attention fill for additive causal/sliding masks: a large finite negative avoiding
/// `-inf` propagation through the softmax kernel.
pub const MASK_NEG: f32 = -1e30;

/// Maximum query rows in one portable eager LLM attention tile (bounded further when `B * H * Sk`
/// requires shrinking to stay within signed 32-bit element indexing).
pub const EAGER_ATTN_QUERY_CHUNK_SIZE: usize = 256;

/// Explicit one-tile arithmetic comparison for the guarded Glimmer Q4 proof.
/// The normal packed global attention always uses the online contraction.
#[cfg(feature = "model-inference-proof")]
pub mod glimmer_q4_proof {
    use super::{Cell, Tensor};

    pub struct Tile<'a> {
        pub query: &'a Tensor,
        pub key: &'a Tensor,
        pub value: &'a Tensor,
        pub scores: &'a Tensor,
        pub weights: &'a Tensor,
        pub mass: &'a Tensor,
        pub stock: &'a Tensor,
        pub candidate: &'a Tensor,
    }

    #[derive(Clone, Copy)]
    pub(super) struct Control {
        pub normalize: bool,
        pub observe: fn() -> bool,
        pub witness: fn(Tile<'_>),
    }

    thread_local! {
        static CONTROL: Cell<Option<Control>> = const { Cell::new(None) };
    }

    pub fn run(normalize: bool, observe: fn() -> bool, witness: fn(Tile<'_>), f: impl FnOnce()) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                CONTROL.set(None);
            }
        }
        assert!(CONTROL.get().is_none());
        CONTROL.set(Some(Control {
            normalize,
            observe,
            witness,
        }));
        let _reset = Reset;
        f();
    }

    /// Whether the proof expects its tiles from every packed attention call.
    pub fn active() -> bool {
        CONTROL.get().is_some()
    }

    pub(super) fn control() -> Option<Control> {
        CONTROL.get()
    }

    #[cfg(test)]
    #[test]
    fn proof_control_is_scoped() {
        let interrupted = std::panic::catch_unwind(|| {
            run(
                true,
                || false,
                |_| {},
                || {
                    assert!(control().unwrap().normalize);
                    panic!("proof interruption");
                },
            );
        });
        assert!(interrupted.is_err());
        assert!(control().is_none());
    }
}

/// Bound the folded GQA score, mask and weight lifetime for both admission and execution.
pub fn gqa_tile_rows(batch: usize, heads: usize, keys: usize) -> usize {
    let row = batch.saturating_mul(heads).saturating_mul(keys).max(1);
    ((32 << 20) / row).clamp(1, EAGER_ATTN_QUERY_CHUNK_SIZE)
}

/// Max elements in a single attention scores tensor before query rows are chunked (sc-9116).
pub const ATTN_SCORES_BUDGET: usize = VIDEO_ATTENTION_SCORE_ELEMENTS as usize;

/// Largest `head_dim` the media fused dispatcher hands to FlashAttention-2.
pub const FLASH_MAX_HEAD_DIM: usize = 256;

/// `true` when this build compiled the FlashAttention-2 kernel in (`flash-attn` feature).
pub const FLASH_ATTN_COMPILED: bool = cfg!(feature = "flash-attn");

/// FlashAttention-2's architecture floor: sm_8.0 (Ampere).
pub const FLASH_MIN_COMPUTE_CAP: u32 = 80;

/// `true` when this build compiled the INT8 QK attention kernel in (`cuda` feature).
pub const INT8_ATTN_COMPILED: bool = cfg!(feature = "cuda");

/// The INT8 kernel's compute-capability floor (packed: `80` = sm_8.0).
pub const INT8_MIN_COMPUTE_CAP: u32 = candle_quant_kernels::sage_attention::SAGE_MIN_COMPUTE_CAP;

/// `true` when this build compiled the Sol-Attn kernel in (`cuda` feature).
pub const SOL_ATTN_COMPILED: bool = cfg!(feature = "cuda");

/// The Sol-Attn kernel's compute-capability floor (packed: `80` = sm_8.0).
pub const SOL_MIN_COMPUTE_CAP: u32 = candle_quant_kernels::sol_attention::SOL_MIN_COMPUTE_CAP;

/// Convert a legacy Candle `usize` score budget into [`AttentionBudget`] without narrowing the
/// unbounded sentinel on 32-bit targets.
pub fn attention_budget_from_usize(budget: usize) -> AttentionBudget {
    let budget = if budget == usize::MAX {
        u64::MAX
    } else {
        u64::try_from(budget).unwrap_or(u64::MAX)
    };
    AttentionBudget::from_score_elements(budget, false)
}

/// How attention should be masked on Candle.
#[derive(Debug, Clone, Copy)]
pub enum AttnMask<'a> {
    /// No mask (fully bidirectional).
    None,
    /// Bottom-right-aligned causal mask: query row `r` attends keys `0..=(k_len - q_len) + r`.
    Causal,
    /// An explicit additive mask broadcast over the score tensor (`0` keep, large-negative block).
    Additive(&'a Tensor),
    /// An explicit additive mask narrowed by a sliding causal band (Gemma 4 padded-batch sliding).
    AdditiveSliding {
        /// Caller-provided additive mask, broadcastable over `[batch, heads, q_len, k_len]`.
        additive: &'a Tensor,
        /// Number of recent keys visible to each query, including its own position.
        window: i32,
    },
    /// Sliding-window causal mask limited to the `window` most recent keys (inclusive).
    SlidingCausal {
        /// Number of most-recent keys a query may attend, inclusive of its own position.
        window: i32,
    },
}

impl<'a> AttnMask<'a> {
    /// Return the explicit additive tensor mask when `self` is [`AttnMask::Additive`].
    pub fn as_additive(self) -> Option<&'a Tensor> {
        match self {
            AttnMask::Additive(t) => Some(t),
            _ => None,
        }
    }
}

/// Complete tensor operand bundle for [`AttentionOp::attend`].
#[derive(Debug, Clone, Copy)]
pub struct AttnInputs<'a> {
    /// Query tensor (`[B, H, Sq, D]`).
    pub q: &'a Tensor,
    /// Key tensor (`[B, H_kv, Sk, D]`).
    pub k: &'a Tensor,
    /// Value tensor (`[B, H_kv, Sk, D_v]`).
    pub v: &'a Tensor,
    /// Masking mode and optional tensor mask.
    pub mask: AttnMask<'a>,
    /// Optional learnable per-head attention sinks `[H]` (GPT-OSS).
    pub sinks: Option<&'a Tensor>,
    /// Optional additive relative-position bias `[1 | B, H, Sq, Sk]` (T5 / UMT5).
    pub rel_pos_bias: Option<&'a Tensor>,
    /// Optional declaration that the rows pack a positive and a negative prompt branch.
    pub nag: Option<AttnNag<'a>>,
}

impl<'a> AttnInputs<'a> {
    /// Construct unmasked, dense inputs with no sinks or relative-position bias.
    pub const fn new(q: &'a Tensor, k: &'a Tensor, v: &'a Tensor) -> Self {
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
    pub const fn with_sinks(mut self, sinks: &'a Tensor) -> Self {
        self.sinks = Some(sinks);
        self
    }

    /// Attach a relative-position attention bias tensor.
    pub const fn with_rel_pos_bias(mut self, rel_pos_bias: &'a Tensor) -> Self {
        self.rel_pos_bias = Some(rel_pos_bias);
        self
    }

    /// Declare packed positive and negative conditioning rows for Normalized Attention Guidance.
    pub const fn with_nag(mut self, nag: AttnNag<'a>) -> Self {
        self.nag = Some(nag);
        self
    }
}

/// How grouped-query attention is computed over cached K/V (`sc-24132`, `sc-24441`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttnFormulation {
    /// Zero-copy folded GQA (`attend_llm_gqa`).
    #[default]
    Gqa,
    /// Pre-S4 arithmetic: `repeat_kv`-expanded K/V through `attend_llm`.
    Expanded,
    /// Length-aware `candle_quant_kernels::decode_attention` (report label; selector maps to `Gqa`).
    DecodeAttention,
}

impl AttnFormulation {
    /// Stable lower-case label for logs and evidence rows.
    pub fn label(&self) -> &'static str {
        match self {
            AttnFormulation::Gqa => "gqa",
            AttnFormulation::Expanded => "expanded",
            AttnFormulation::DecodeAttention => "decode_attention",
        }
    }

    /// The arithmetic selector this names (`DecodeAttention` maps to `Gqa`).
    pub fn selector(self) -> AttnFormulation {
        match self {
            AttnFormulation::DecodeAttention => AttnFormulation::Gqa,
            other => other,
        }
    }
}

/// Observation counters for the most recent bounded materialized attention call.
pub mod chunk_probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LAST_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);
    static MAX_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);
    static LAST_HEAD_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);

    /// Chunks run by the most recent bounded attention call (`1` = unchunked fast path).
    pub fn last_chunk_count() -> usize {
        LAST_CHUNK_COUNT.load(Ordering::Relaxed)
    }

    /// Largest chunk count observed since the most recent [`reset`].
    pub fn max_chunk_count() -> usize {
        MAX_CHUNK_COUNT.load(Ordering::Relaxed)
    }

    /// Head chunks run by the most recent head-bounded attention call (`1` = did not split heads).
    pub fn last_head_chunk_count() -> usize {
        LAST_HEAD_CHUNK_COUNT.load(Ordering::Relaxed)
    }

    /// Reset before a call so a stale value cannot satisfy an assertion.
    pub fn reset() {
        LAST_CHUNK_COUNT.store(0, Ordering::Relaxed);
        MAX_CHUNK_COUNT.store(0, Ordering::Relaxed);
        LAST_HEAD_CHUNK_COUNT.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_chunk_count(n: usize) {
        LAST_CHUNK_COUNT.store(n, Ordering::Relaxed);
        MAX_CHUNK_COUNT.fetch_max(n, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_head_chunk_count(n: usize) {
        LAST_HEAD_CHUNK_COUNT.store(n, Ordering::Relaxed);
    }
}

/// Repeat each KV head `groups` times consecutively along the head axis of `[B, Hkv, S, D]`.
pub fn repeat_kv(x: &Tensor, groups: usize) -> candle_core::Result<Tensor> {
    if groups == 1 {
        return Ok(x.clone());
    }
    let (b, hkv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, hkv, groups, s, d))?
        .contiguous()?
        .reshape((b, hkv * groups, s, d))
}

/// [`repeat_kv`] using `broadcast_as` with an optional materialization counter callback (used by
/// `candle-llm` to keep `note_kv_materialize` accounting exact).
pub fn repeat_kv_with_hook(
    x: &Tensor,
    groups: usize,
    on_materialize: Option<&dyn Fn()>,
) -> candle_core::Result<Tensor> {
    if groups == 1 {
        return Ok(x.clone());
    }
    if let Some(cb) = on_materialize {
        cb();
    }
    let (b, hkv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .broadcast_as((b, hkv, groups, s, d))?
        .contiguous()?
        .reshape((b, hkv * groups, s, d))
}

/// [`repeat_kv`] for the sequence-major `[B, S, Hkv, D]` layout.
pub fn repeat_kv_bshd(x: &Tensor, groups: usize) -> candle_core::Result<Tensor> {
    if groups == 1 {
        return Ok(x.clone());
    }
    let (b, s, hkv, d) = x.dims4()?;
    x.unsqueeze(3)?
        .expand((b, s, hkv, groups, d))?
        .contiguous()?
        .reshape((b, s, hkv * groups, d))
}

/// Logit soft-cap `cap * tanh(x / cap)` (Gemma-2).
pub fn soft_cap(x: &Tensor, cap: f32) -> candle_core::Result<Tensor> {
    let c = cap as f64;
    x.affine(1.0 / c, 0.0)?.tanh()?.affine(c, 0.0)
}

/// Whether `t` (`[.., rows, cols]`) can be read in place as the RHS operand of a batched matmul
/// on CPU, Metal, and CUDA (`sc-24164`).
pub fn gemm_rhs_readable(t: &Tensor) -> bool {
    let (dims, stride) = (t.dims(), t.stride());
    let rank = dims.len();
    if rank < 2 {
        return false;
    }
    let (rows, cols) = (dims[rank - 2], dims[rank - 1]);
    let (row_stride, col_stride) = (stride[rank - 2], stride[rank - 1]);
    let row_major = (col_stride == 1 || cols == 1) && (row_stride == cols || rows == 1);
    let col_major = (row_stride == 1 || rows == 1) && (col_stride == rows || cols == 1);
    let batch_collapses = match (&dims[..rank - 2], &stride[..rank - 2]) {
        ([], []) | ([_], [_]) => true,
        ([d0, d1], [s0, s1]) => *s0 == s1 * d1 || *d0 == 1 || *d1 == 1,
        _ => false,
    };
    (row_major || col_major) && batch_collapses
}

fn gemm_rhs_or_contiguous(
    t: &Tensor,
    transposed: bool,
    on_materialize: Option<&dyn Fn()>,
) -> candle_core::Result<Tensor> {
    let readable = if transposed {
        gemm_rhs_readable(&t.transpose(2, 3)?)
    } else {
        gemm_rhs_readable(t)
    };
    if readable {
        return Ok(t.clone());
    }
    if let Some(cb) = on_materialize {
        cb();
    }
    t.contiguous()
}

/// Build an additive causal mask tile `[1, 1, query_len, k_len]` (`0` keep / [`MASK_NEG`] block),
/// bottom-right aligned (`offset = k_len - total_query_len`).
pub fn causal_mask_chunk(
    query_start: usize,
    query_len: usize,
    total_query_len: usize,
    k_len: usize,
    dtype: DType,
    device: &Device,
    on_build: Option<&dyn Fn(usize)>,
) -> Result<Tensor> {
    if let Some(cb) = on_build {
        cb(query_len);
    }
    let offset = k_len.checked_sub(total_query_len).ok_or_else(|| {
        CandleError::Msg(format!(
            "causal attention needs k_len >= q_len, got {k_len} keys and {total_query_len} queries"
        ))
    })?;
    Ok(causal_mask_tile(offset + query_start, 0, query_len, k_len, device)?.to_dtype(dtype)?)
}

/// The FP32 mask `[1, 1, queries, keys]` of [`causal_mask_tile`], and with a `window` that of
/// [`sliding_causal_mask_chunk`], built by the device. A prompt over a long cache would otherwise
/// fill and upload millions of values on the host for every layer.
fn causal_band(
    (first_query, queries): (usize, usize),
    (first_key, keys): (usize, usize),
    window: Option<usize>,
    device: &Device,
) -> candle_core::Result<Tensor> {
    let shape = (1, 1, queries, keys);
    let positions = |first: usize, count: usize| {
        let at = |v: usize| u32::try_from(v).map_err(candle_core::Error::wrap);
        Tensor::arange(at(first)?, at(first + count)?, device)
    };
    let query = positions(first_query, queries)?
        .reshape((1, 1, queries, 1))?
        .broadcast_as(shape)?;
    let visible = |first: usize| {
        positions(first, keys)?
            .reshape((1, 1, 1, keys))?
            .broadcast_as(shape)
    };
    let mut blocked = visible(first_key)?.gt(&query)?;
    if let Some(window) = window {
        // A key `window` or more positions behind its query is out of sight. No key is both.
        blocked = (blocked + visible(first_key.saturating_add(window))?.le(&query)?)?;
    }
    let value = |v: f32| Tensor::new(v, device)?.broadcast_as(shape);
    blocked.where_cond(&value(MASK_NEG)?, &value(0.)?)
}

fn causal_mask_tile(
    first_query: usize,
    first_key: usize,
    query_len: usize,
    k_len: usize,
    device: &Device,
) -> Result<Tensor> {
    if device.is_cuda() {
        return Ok(causal_band(
            (first_query, query_len),
            (first_key, k_len),
            None,
            device,
        )?);
    }
    let mut data = vec![0f32; query_len * k_len];
    for r in 0..query_len {
        for j in 0..k_len {
            if first_key + j > first_query + r {
                data[r * k_len + j] = MASK_NEG;
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, query_len, k_len), device)?)
}

/// Build an additive sliding-window causal mask `[1, 1, q_len, k_len]`.
pub fn sliding_causal_mask(
    q_len: usize,
    k_len: usize,
    window: i32,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    sliding_causal_mask_chunk(0, q_len, q_len, k_len, window, dtype, device)
}

/// Build an additive symmetric **bidirectional** sliding-window mask `[1, 1, q_len, k_len]`
/// (`0` keep / [`MASK_NEG`] block): query row `r` (aligned at `offset + r`) attends key `j` iff
/// `|(offset + r) - j| < window` (matches Gemma 4 `use_bidirectional_attention: "all"`, where
/// `window` is already the exclusive half-window bound `raw_window / 2 + 1`).
pub fn sliding_bidirectional_mask(
    q_len: usize,
    k_len: usize,
    window: i32,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    if window <= 0 {
        return Err(CandleError::Msg(format!(
            "sliding_bidirectional_mask: window must be positive, got {window}"
        )));
    }
    let window = window as i64;
    let offset = k_len as i64 - q_len as i64;
    let mut data = vec![0f32; q_len * k_len];
    for r in 0..q_len {
        let pos = offset + r as i64;
        for j in 0..k_len {
            if (pos - j as i64).abs() >= window {
                data[r * k_len + j] = MASK_NEG;
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)?)
}

/// Build an additive sliding-window causal mask tile `[1, 1, query_len, k_len]`.
pub fn sliding_causal_mask_chunk(
    query_start: usize,
    query_len: usize,
    total_query_len: usize,
    k_len: usize,
    window: i32,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    if window <= 0 {
        return Err(CandleError::Msg(format!(
            "sliding_causal_mask: window must be positive, got {window}"
        )));
    }
    let offset = k_len.checked_sub(total_query_len).ok_or_else(|| {
        CandleError::Msg(format!(
            "sliding causal attention needs k_len >= q_len, got {k_len} keys and {total_query_len} queries"
        ))
    })?;
    if device.is_cuda() {
        let queries = (offset + query_start, query_len);
        let mask = causal_band(queries, (0, k_len), Some(window as usize), device)?;
        return Ok(mask.to_dtype(dtype)?);
    }
    let (offset, window) = (offset as i64, window as i64);
    let mut data = vec![0f32; query_len * k_len];
    for r in 0..query_len {
        let pos = offset + query_start as i64 + r as i64;
        for j in 0..k_len {
            let delta = pos - j as i64;
            if !(0..window).contains(&delta) {
                data[r * k_len + j] = MASK_NEG;
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, query_len, k_len), device)?.to_dtype(dtype)?)
}

fn additive_mask_chunk(
    mask: &Tensor,
    query_start: usize,
    query_len: usize,
    total_query_len: usize,
) -> Result<Tensor> {
    let dims = mask.dims();
    if dims.len() < 2 {
        return Err(CandleError::Msg(format!(
            "additive attention mask must have at least two dimensions, got {dims:?}"
        )));
    }
    let query_axis = dims.len() - 2;
    match dims[query_axis] {
        1 => Ok(mask.clone()),
        len if len == total_query_len => Ok(mask.narrow(query_axis, query_start, query_len)?),
        len => Err(CandleError::Msg(format!(
            "additive attention mask query dimension must be 1 or {total_query_len}, got {len}"
        ))),
    }
}

fn gqa_additive_tile(
    mask: &Tensor,
    query_start: usize,
    query_len: usize,
    total_query_len: usize,
    (heads, kv_heads, groups): (usize, usize, usize),
) -> Result<Tensor> {
    let (mb, mh, _mq, k_len) = mask.dims4().map_err(|_| {
        CandleError::Msg(format!(
            "sdpa_gqa: an additive mask must be [batch, heads, q_len, k_len], got {:?}",
            mask.dims()
        ))
    })?;
    let tile = additive_mask_chunk(mask, query_start, query_len, total_query_len)?;
    let rows = tile.dim(2)?;
    match mh {
        1 => Ok(tile.unsqueeze(2)?),
        mh if mh == heads => Ok(tile.reshape((mb, kv_heads, groups, rows, k_len))?),
        mh => Err(CandleError::Msg(format!(
            "sdpa_gqa: additive mask head axis must be 1 or {heads}, got {mh}"
        ))),
    }
}

// =================================================================================================
// Fused-attention dispatch: FlashAttention-2, opt-in Sage INT8, opt-in Sol-Attn, scopes & counters.
// =================================================================================================

/// Why one attention call did not take the FlashAttention-2 kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashRefusal {
    /// The build does not enable `flash-attn`.
    NotCompiled,
    /// The tensors are not on a CUDA device.
    NotCuda,
    /// The CUDA device's compute capability is below sm_8.0 or not served by the compiled fatbin.
    UnsupportedArch(Option<u32>),
    /// The tensors' device runs on its own CUDA stream. The kernel launches on stream 0, which does
    /// not synchronize with it, so a fused call would race the rest of the model.
    OwnStream,
    /// The dtype has no fused kernel (only bf16 / f16 do).
    Dtype(DType),
    /// The call carries an additive mask.
    Masked,
    /// The `head_dim` is not a multiple of 8, exceeds [`FLASH_MAX_HEAD_DIM`], or differs across Q/K/V.
    HeadDim(usize),
    /// Rank, batch, K/V shape, or head-group mismatch.
    Shape,
    /// q, k, and v do not share one dtype.
    MixedDtype,
    /// q, k, and v do not live on one device.
    MixedDevice,
    /// A stride or extent exceeds the kernel's `u32` parameter ABI.
    IndexOverflow,
    /// The process-wide toggle ([`set_flash_attention_enabled`]) is off.
    Disabled,
    /// Caller asked for the materialized path or entered [`with_materialized_attention`].
    Materialized,
    /// An operand is on the autograd tape, and the fused kernel has no backward.
    GradTracked,
}

/// One attention operand as [`flash_eligibility`] sees it: dtype, `[B, H, S, D]` dims and strides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashOperand<'a> {
    pub dtype: DType,
    pub dims: &'a [usize],
    pub strides: &'a [usize],
}

impl<'a> FlashOperand<'a> {
    /// The operand view of a real tensor.
    pub fn of(t: &'a Tensor) -> Self {
        Self {
            dtype: t.dtype(),
            dims: t.dims(),
            strides: t.stride(),
        }
    }
}

fn kernel_strides(dims: [usize; 4], strides: &[usize]) -> Option<[usize; 3]> {
    let [_, h, s, d] = dims;
    match *strides {
        [sb, sh, ss, 1] => Some([sb, ss, sh]),
        _ => {
            let hd = h.checked_mul(d)?;
            Some([s.checked_mul(hd)?, hd, d])
        }
    }
}

fn fits_kernel_abi(
    q: [usize; 4],
    k: [usize; 4],
    q_strides: &[usize],
    k_strides: &[usize],
    v_strides: &[usize],
) -> bool {
    let fits = |x: usize| u32::try_from(x).is_ok();
    let strides_fit =
        |dims, strides| kernel_strides(dims, strides).is_some_and(|s| s.into_iter().all(fits));
    let [b, h, sq, d] = q;
    let [_, kh, sk, _] = k;
    let out_batch = h.checked_mul(d).and_then(|hd| hd.checked_mul(sq));
    let rounded = |x: usize| x.checked_next_multiple_of(128);
    strides_fit(q, q_strides)
        && strides_fit(k, k_strides)
        && strides_fit(k, v_strides)
        && out_batch.is_some_and(fits)
        && rounded(sq).is_some_and(fits)
        && rounded(sk).is_some_and(fits)
        && [b, h, kh, d].into_iter().all(fits)
}

/// The kernel one call takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKernel {
    /// `candle-flash-attn` fused FA2 forward.
    Flash,
    /// Opt-in, lossy SageAttention-style INT8 `Q·Kᵀ` kernel (SW-6131).
    Int8,
    /// Opt-in, lossy Sol-Attn sparse block-routed kernel (SW-6137).
    Sol,
    /// Materialized, query-chunked path with the reason the fused kernel was refused.
    Budgeted(FlashRefusal),
}

impl AttentionKernel {
    /// Stable short name for logs.
    pub fn name(self) -> &'static str {
        match self {
            AttentionKernel::Flash => "flash_attn_v2",
            AttentionKernel::Int8 => "sage_int8_qk",
            AttentionKernel::Sol => "sol_sparse_block",
            AttentionKernel::Budgeted(_) => "budgeted_sdpa",
        }
    }

    /// Whether the call takes a fused kernel (no `[.., Sq, Sk]` scores tensor).
    pub fn is_fused(self) -> bool {
        !matches!(self, AttentionKernel::Budgeted(_))
    }
}

/// The device side of [`flash_eligibility`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashDevice {
    NotCuda,
    /// A CUDA device on its own stream ([`FlashRefusal::OwnStream`]).
    OwnStream,
    Cuda {
        compute_cap: Option<u32>,
        supported: bool,
    },
}

/// Whether FlashAttention-2 may launch on `compute_cap` given the compiled `ladder`.
pub fn flash_arch_supported(
    compute_cap: Option<u32>,
    ladder: &crate::cuda_arch::FatbinLadder,
) -> bool {
    match compute_cap {
        Some(cap) => cap >= FLASH_MIN_COMPUTE_CAP && !ladder.is_empty() && ladder.covers(cap),
        None => false,
    }
}

/// Pure FlashAttention-2 eligibility rule.
pub fn flash_eligibility(
    compiled: bool,
    device: FlashDevice,
    same_device: bool,
    q: FlashOperand<'_>,
    k: FlashOperand<'_>,
    v: FlashOperand<'_>,
    masked: bool,
) -> AttentionKernel {
    use AttentionKernel::Budgeted;
    if !compiled {
        return Budgeted(FlashRefusal::NotCompiled);
    }
    match device {
        FlashDevice::NotCuda => return Budgeted(FlashRefusal::NotCuda),
        FlashDevice::OwnStream => return Budgeted(FlashRefusal::OwnStream),
        FlashDevice::Cuda {
            compute_cap,
            supported: false,
        } => return Budgeted(FlashRefusal::UnsupportedArch(compute_cap)),
        FlashDevice::Cuda { .. } => {}
    }
    if !matches!(q.dtype, DType::BF16 | DType::F16) {
        return Budgeted(FlashRefusal::Dtype(q.dtype));
    }
    if k.dtype != q.dtype || v.dtype != q.dtype {
        return Budgeted(FlashRefusal::MixedDtype);
    }
    if !same_device {
        return Budgeted(FlashRefusal::MixedDevice);
    }
    if masked {
        return Budgeted(FlashRefusal::Masked);
    }
    let (qdims @ [qb, qh, qs, qd], kdims @ [kb, kh, ks, kd]) = match (q.dims, k.dims) {
        (&[a, b, c, d], &[e, f, g, h]) => ([a, b, c, d], [e, f, g, h]),
        _ => return Budgeted(FlashRefusal::Shape),
    };
    if v.dims.len() != 4
        || qb != kb
        || k.dims != v.dims
        || qs == 0
        || ks == 0
        || kh == 0
        || qh % kh != 0
        || [q.strides.len(), k.strides.len(), v.strides.len()] != [4; 3]
    {
        return Budgeted(FlashRefusal::Shape);
    }
    if qd != kd || qd % 8 != 0 || qd == 0 || qd > FLASH_MAX_HEAD_DIM {
        return Budgeted(FlashRefusal::HeadDim(qd));
    }
    if !fits_kernel_abi(qdims, kdims, q.strides, k.strides, v.strides) {
        return Budgeted(FlashRefusal::IndexOverflow);
    }
    AttentionKernel::Flash
}

/// [`flash_eligibility`] for real tensors in this build.
pub fn select_attention_kernel(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> AttentionKernel {
    flash_eligibility(
        FLASH_ATTN_COMPILED,
        flash_device(q.device()),
        q.device().same_device(k.device()) && q.device().same_device(v.device()),
        FlashOperand::of(q),
        FlashOperand::of(k),
        FlashOperand::of(v),
        mask.is_some(),
    )
}

/// Whether `device` is a CUDA device whose work runs on its own stream rather than on stream 0,
/// where `candle-flash-attn` launches. `candle-llm` gives a model its own stream to capture CUDA
/// graphs, and it shares these helpers with the media lane that compiles the kernel in.
fn on_own_stream(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        return !dev.cuda_stream().cu_stream().is_null();
    }
    let _ = device;
    false
}

/// Classify a real device for [`flash_eligibility`].
pub fn flash_device(device: &Device) -> FlashDevice {
    if !device.is_cuda() {
        return FlashDevice::NotCuda;
    }
    if !FLASH_ATTN_COMPILED {
        return FlashDevice::Cuda {
            compute_cap: None,
            supported: false,
        };
    }
    if on_own_stream(device) {
        return FlashDevice::OwnStream;
    }
    static LADDER: std::sync::OnceLock<crate::cuda_arch::FatbinLadder> = std::sync::OnceLock::new();
    let ladder = LADDER.get_or_init(crate::cuda_arch::FatbinLadder::flash_from_build);
    let compute_cap = crate::cuda_arch::device_compute_cap(device);
    FlashDevice::Cuda {
        compute_cap,
        supported: flash_arch_supported(compute_cap, ladder),
    }
}

/// Why a call inside [`with_int8_attention`] did not take the INT8 kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int8Refusal {
    NotCompiled,
    NotCuda,
    UnsupportedArch(Option<u32>),
    Dtype(DType),
    MixedDtypeOrDevice,
    Masked,
    HeadDim(usize),
    Shape,
    IndexOverflow,
    Compile,
}

/// The device side of [`int8_eligibility`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int8Device {
    NotCuda,
    Cuda(Option<u32>),
}

/// Classify a real device for [`int8_eligibility`].
pub fn int8_device(device: &Device) -> Int8Device {
    if device.is_cuda() {
        Int8Device::Cuda(crate::cuda_arch::device_compute_cap(device))
    } else {
        Int8Device::NotCuda
    }
}

/// Exact layout adaptation applied to operands before launching INT8 / Sol-Attn kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LossyOperandAdapt {
    pub cast_f32: bool,
    pub pad_head_dim: Option<usize>,
}

impl LossyOperandAdapt {
    pub fn is_identity(self) -> bool {
        !self.cast_f32 && self.pad_head_dim.is_none()
    }
}

/// The adaptation the INT8 kernel applies to `dtype` operands of head dim `head_dim`.
pub fn int8_operand_adapt(dtype: DType, head_dim: usize) -> LossyOperandAdapt {
    LossyOperandAdapt {
        cast_f32: dtype == DType::F32,
        pad_head_dim: match head_dim {
            1..=63 => Some(64),
            65..=127 => Some(128),
            _ => None,
        },
    }
}

/// The adaptation the Sol-Attn kernel applies to `dtype` operands of head dim `head_dim`.
pub fn sol_operand_adapt(dtype: DType, head_dim: usize) -> LossyOperandAdapt {
    LossyOperandAdapt {
        cast_f32: dtype == DType::F32,
        pad_head_dim: (1..SOL_HEAD_DIM)
            .contains(&head_dim)
            .then_some(SOL_HEAD_DIM),
    }
}

fn adapted_operand(op: FlashOperand<'_>, adapt: LossyOperandAdapt) -> (DType, Vec<usize>) {
    let dtype = if adapt.cast_f32 && op.dtype == DType::F32 {
        DType::BF16
    } else {
        op.dtype
    };
    let dims = match (adapt.pad_head_dim, op.dims) {
        (Some(pad), &[b, h, s, _]) => vec![b, h, s, pad],
        _ => op.dims.to_vec(),
    };
    (dtype, dims)
}

/// The adaptation `kernel` (INT8 or Sol-Attn) applies to one call's `q`, `k`, and `v`.
pub fn lossy_call_adapt(
    kernel: AttentionKernel,
    q: FlashOperand<'_>,
    k: FlashOperand<'_>,
    v: FlashOperand<'_>,
) -> LossyOperandAdapt {
    let width = |o: FlashOperand<'_>| o.dims.last().copied().unwrap_or(0);
    let head_dim = width(q);
    let base = match kernel {
        AttentionKernel::Int8 => int8_operand_adapt(q.dtype, head_dim),
        AttentionKernel::Sol => sol_operand_adapt(q.dtype, head_dim),
        _ => return LossyOperandAdapt::default(),
    };
    let one_width = width(k) == head_dim && width(v) == head_dim;
    let all_f32 = [q.dtype, k.dtype, v.dtype] == [DType::F32; 3];
    LossyOperandAdapt {
        cast_f32: base.cast_f32 && all_f32,
        pad_head_dim: base.pad_head_dim.filter(|_| one_width),
    }
}

pub fn lossy_adapt_for(
    kernel: AttentionKernel,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> LossyOperandAdapt {
    lossy_call_adapt(
        kernel,
        FlashOperand::of(q),
        FlashOperand::of(k),
        FlashOperand::of(v),
    )
}

fn unequal_head_width(
    q: FlashOperand<'_>,
    k: FlashOperand<'_>,
    v: FlashOperand<'_>,
) -> Option<usize> {
    let width = |o: FlashOperand<'_>| o.dims.last().copied().unwrap_or(0);
    let d = width(q);
    [width(k), width(v)].into_iter().find(|&w| w != d)
}

/// Pure INT8 eligibility rule.
pub fn int8_eligibility(
    compiled: bool,
    device: Int8Device,
    same_device: bool,
    q: FlashOperand<'_>,
    k: FlashOperand<'_>,
    v: FlashOperand<'_>,
    masked: bool,
) -> std::result::Result<(), Int8Refusal> {
    use candle_quant_kernels::sage_attention::{check_sage_attention, SageRefusal};
    if !compiled {
        return Err(Int8Refusal::NotCompiled);
    }
    match device {
        Int8Device::NotCuda => return Err(Int8Refusal::NotCuda),
        Int8Device::Cuda(cap) if cap.is_none_or(|c| c < INT8_MIN_COMPUTE_CAP) => {
            return Err(Int8Refusal::UnsupportedArch(cap))
        }
        Int8Device::Cuda(_) => {}
    }
    if !same_device {
        return Err(Int8Refusal::MixedDtypeOrDevice);
    }
    if masked {
        return Err(Int8Refusal::Masked);
    }
    if k.dtype != q.dtype || v.dtype != q.dtype {
        return Err(Int8Refusal::MixedDtypeOrDevice);
    }
    if let Some(width) = unequal_head_width(q, k, v) {
        return Err(Int8Refusal::HeadDim(width));
    }
    let adapt = lossy_call_adapt(AttentionKernel::Int8, q, k, v);
    let ((qt, qd), (kt, kd), (vt, vd)) = (
        adapted_operand(q, adapt),
        adapted_operand(k, adapt),
        adapted_operand(v, adapt),
    );
    check_sage_attention(&qd, &kd, &vd, qt, kt, vt)
        .map(|_| ())
        .map_err(|r| match r {
            SageRefusal::Dtype(d) => Int8Refusal::Dtype(d),
            SageRefusal::MixedDtype => Int8Refusal::MixedDtypeOrDevice,
            SageRefusal::HeadDim(d) => Int8Refusal::HeadDim(d),
            SageRefusal::Shape => Int8Refusal::Shape,
            SageRefusal::IndexOverflow => Int8Refusal::IndexOverflow,
        })
}

/// How an INT8-scope call runs the INT8 kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Int8AttentionConfig {
    pub k_centering: KCentering,
    pub pv: PvPrecision,
}

thread_local! {
    static INT8_SCOPE: Cell<u32> = const { Cell::new(0) };
    static INT8_CONFIG: Cell<Int8AttentionConfig> = const {
        Cell::new(Int8AttentionConfig {
            k_centering: KCentering::Adaptive,
            pv: PvPrecision::ValueDtype,
        })
    };
}

pub fn with_int8_attention<T>(f: impl FnOnce() -> T) -> T {
    let _scope = enter_int8_attention(Int8AttentionConfig::default());
    f()
}

pub fn with_int8_attention_config<T>(config: Int8AttentionConfig, f: impl FnOnce() -> T) -> T {
    let _scope = enter_int8_attention(config);
    f()
}

pub fn with_int8_attention_if<T>(on: bool, f: impl FnOnce() -> T) -> T {
    if on {
        with_int8_attention(f)
    } else {
        f()
    }
}

pub fn enter_int8_attention(config: Int8AttentionConfig) -> Int8AttentionScope {
    let previous = INT8_SCOPE.replace(INT8_SCOPE.get().saturating_add(1));
    let previous_config = INT8_CONFIG.replace(config);
    Int8AttentionScope {
        previous,
        previous_config,
        _thread_bound: std::marker::PhantomData,
    }
}

#[must_use = "the INT8 attention scope ends when this guard drops"]
pub struct Int8AttentionScope {
    previous: u32,
    previous_config: Int8AttentionConfig,
    _thread_bound: std::marker::PhantomData<*const ()>,
}

impl Drop for Int8AttentionScope {
    fn drop(&mut self) {
        INT8_SCOPE.set(self.previous);
        INT8_CONFIG.set(self.previous_config);
    }
}

pub fn in_int8_attention_scope() -> bool {
    INT8_SCOPE.get() > 0
}

pub fn int8_attention_config() -> Int8AttentionConfig {
    INT8_CONFIG.get()
}

/// Why a call inside [`with_sol_attention`] did not take the Sol-Attn kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolRouteRefusal {
    NotCompiled,
    NotCuda,
    UnsupportedArch(Option<u32>),
    Dtype(DType),
    MixedDtypeOrDevice,
    Masked,
    HeadDim(usize),
    Shape,
    CrossAttention,
    SequenceTooLong,
    IndexOverflow,
    Compile,
    Config,
}

/// Pure Sol-Attn eligibility rule.
#[allow(clippy::too_many_arguments)]
pub fn sol_eligibility(
    compiled: bool,
    device: Int8Device,
    same_device: bool,
    q: FlashOperand<'_>,
    k: FlashOperand<'_>,
    v: FlashOperand<'_>,
    masked: bool,
    config: &SolConfig,
) -> std::result::Result<(), SolRouteRefusal> {
    use candle_quant_kernels::sol_attention::{check_sol_attention, SolRefusal};
    if !compiled {
        return Err(SolRouteRefusal::NotCompiled);
    }
    match device {
        Int8Device::NotCuda => return Err(SolRouteRefusal::NotCuda),
        Int8Device::Cuda(cap) if cap.is_none_or(|c| c < SOL_MIN_COMPUTE_CAP) => {
            return Err(SolRouteRefusal::UnsupportedArch(cap))
        }
        Int8Device::Cuda(_) => {}
    }
    if config.validate().is_err() {
        return Err(SolRouteRefusal::Config);
    }
    if !same_device {
        return Err(SolRouteRefusal::MixedDtypeOrDevice);
    }
    if masked {
        return Err(SolRouteRefusal::Masked);
    }
    if k.dtype != q.dtype || v.dtype != q.dtype {
        return Err(SolRouteRefusal::MixedDtypeOrDevice);
    }
    if let Some(width) = unequal_head_width(q, k, v) {
        return Err(SolRouteRefusal::HeadDim(width));
    }
    let adapt = lossy_call_adapt(AttentionKernel::Sol, q, k, v);
    let ((qt, qd), (kt, kd), (vt, vd)) = (
        adapted_operand(q, adapt),
        adapted_operand(k, adapt),
        adapted_operand(v, adapt),
    );
    check_sol_attention(&qd, &kd, &vd, qt, kt, vt)
        .map(|_| ())
        .map_err(|r| match r {
            SolRefusal::Dtype(d) => SolRouteRefusal::Dtype(d),
            SolRefusal::MixedDtype => SolRouteRefusal::MixedDtypeOrDevice,
            SolRefusal::HeadDim(d) => SolRouteRefusal::HeadDim(d),
            SolRefusal::Shape => SolRouteRefusal::Shape,
            SolRefusal::CrossAttention => SolRouteRefusal::CrossAttention,
            SolRefusal::SequenceTooLong(_) => SolRouteRefusal::SequenceTooLong,
            SolRefusal::IndexOverflow => SolRouteRefusal::IndexOverflow,
        })
}

thread_local! {
    static SOL_SCOPE: Cell<u32> = const { Cell::new(0) };
    static SOL_CONFIG: Cell<SolConfig> = const { Cell::new(SolConfig::top_k(1.0)) };
}

pub fn with_sol_attention<T>(config: SolConfig, f: impl FnOnce() -> T) -> T {
    let _scope = enter_sol_attention(config);
    f()
}

pub fn enter_sol_attention(config: SolConfig) -> SolAttentionScope {
    let previous = SOL_SCOPE.replace(SOL_SCOPE.get().saturating_add(1));
    let previous_config = SOL_CONFIG.replace(config);
    SolAttentionScope {
        previous,
        previous_config,
        _thread_bound: std::marker::PhantomData,
    }
}

#[must_use = "the Sol-Attn scope ends when this guard drops"]
pub struct SolAttentionScope {
    previous: u32,
    previous_config: SolConfig,
    _thread_bound: std::marker::PhantomData<*const ()>,
}

impl Drop for SolAttentionScope {
    fn drop(&mut self) {
        SOL_SCOPE.set(self.previous);
        SOL_CONFIG.set(self.previous_config);
    }
}

pub fn in_sol_attention_scope() -> bool {
    SOL_SCOPE.get() > 0
}

pub fn sol_attention_config() -> SolConfig {
    SOL_CONFIG.get()
}

/// Shared job-level lossy-attention opt-ins (SW-6132).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LossyAttentionOptIns {
    pub int8: Option<Int8AttentionConfig>,
    pub sol: Option<SolConfig>,
}

impl LossyAttentionOptIns {
    pub const OFF: Self = Self {
        int8: None,
        sol: None,
    };

    pub fn any(&self) -> bool {
        self.int8.is_some() || self.sol.is_some()
    }

    pub fn validate(&self) -> std::result::Result<(), LossyAttentionRefusal> {
        match self.sol.map(|c| c.validate()) {
            Some(Err(reason)) => Err(LossyAttentionRefusal::InvalidSolConfig(reason)),
            _ => Ok(()),
        }
    }
}

/// Why a lossy-attention opt-in was refused before any attention call ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LossyAttentionRefusal {
    InvalidSolConfig(&'static str),
}

impl std::fmt::Display for LossyAttentionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LossyAttentionRefusal::InvalidSolConfig(reason) => {
                write!(f, "invalid sol_attention configuration: {reason}")
            }
        }
    }
}

impl std::error::Error for LossyAttentionRefusal {}

static LOSSY_ATTENTION_SET: AtomicBool = AtomicBool::new(false);
static LOSSY_ATTENTION: std::sync::RwLock<LossyAttentionOptIns> =
    std::sync::RwLock::new(LossyAttentionOptIns::OFF);

pub fn set_lossy_attention(
    opt_ins: LossyAttentionOptIns,
) -> std::result::Result<(), LossyAttentionRefusal> {
    opt_ins.validate()?;
    let mut slot = LOSSY_ATTENTION
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *slot = opt_ins;
    LOSSY_ATTENTION_SET.store(opt_ins.any(), Ordering::Release);
    Ok(())
}

pub fn lossy_attention() -> LossyAttentionOptIns {
    if !LOSSY_ATTENTION_SET.load(Ordering::Acquire) {
        return LossyAttentionOptIns::OFF;
    }
    *LOSSY_ATTENTION
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub fn requested_opt_ins(
    int8_scope: Option<Int8AttentionConfig>,
    sol_scope: Option<SolConfig>,
    job: LossyAttentionOptIns,
) -> LossyAttentionOptIns {
    LossyAttentionOptIns {
        int8: int8_scope.or(job.int8),
        sol: sol_scope.or(job.sol),
    }
}

pub fn requested_lossy_attention() -> LossyAttentionOptIns {
    if EXACT_SCOPE.get() {
        return LossyAttentionOptIns::OFF;
    }
    requested_opt_ins(
        in_int8_attention_scope().then(int8_attention_config),
        in_sol_attention_scope().then(sol_attention_config),
        lossy_attention(),
    )
}

static FLASH_ATTENTION_ENABLED: AtomicBool = AtomicBool::new(true);

pub fn set_flash_attention_enabled(on: bool) {
    FLASH_ATTENTION_ENABLED.store(on, Ordering::Relaxed);
}

pub fn flash_attention_enabled() -> bool {
    FLASH_ATTENTION_ENABLED.load(Ordering::Relaxed)
}

thread_local! {
    static MATERIALIZED_SCOPE: Cell<u32> = const { Cell::new(0) };
    static EXACT_SCOPE: Cell<bool> = const { Cell::new(false) };
}

/// Hide every lossy opt-in (thread scopes and the job switch) from this thread's attention calls
/// until the guard drops. FlashAttention-2 is exact and stays available.
pub(crate) fn enter_exact_attention() -> ExactAttentionScope {
    ExactAttentionScope {
        previous: EXACT_SCOPE.replace(true),
        _thread_bound: std::marker::PhantomData,
    }
}

#[must_use = "the exact-attention scope ends when this guard drops"]
pub(crate) struct ExactAttentionScope {
    previous: bool,
    _thread_bound: std::marker::PhantomData<*const ()>,
}

impl Drop for ExactAttentionScope {
    fn drop(&mut self) {
        EXACT_SCOPE.set(self.previous);
    }
}

pub fn with_materialized_attention<T>(f: impl FnOnce() -> T) -> T {
    let _scope = enter_materialized_attention();
    f()
}

pub fn enter_materialized_attention() -> MaterializedAttentionScope {
    let previous = MATERIALIZED_SCOPE.replace(MATERIALIZED_SCOPE.get().saturating_add(1));
    MaterializedAttentionScope {
        previous,
        _thread_bound: std::marker::PhantomData,
    }
}

#[must_use = "the materialized-attention scope ends when this guard drops"]
pub struct MaterializedAttentionScope {
    previous: u32,
    _thread_bound: std::marker::PhantomData<*const ()>,
}

impl Drop for MaterializedAttentionScope {
    fn drop(&mut self) {
        MATERIALIZED_SCOPE.set(self.previous);
    }
}

pub fn in_materialized_attention_scope() -> bool {
    MATERIALIZED_SCOPE.get() > 0
}

/// Per-call router inputs not derived from operand shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashGate {
    pub materialized: bool,
    pub enabled: bool,
    pub grad_tracked: bool,
}

pub fn flash_gate_refusal(gate: FlashGate, compiled: bool) -> Option<FlashRefusal> {
    if gate.materialized {
        Some(FlashRefusal::Materialized)
    } else if !compiled {
        Some(FlashRefusal::NotCompiled)
    } else if !gate.enabled {
        Some(FlashRefusal::Disabled)
    } else if gate.grad_tracked {
        Some(FlashRefusal::GradTracked)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_route(
    gate: FlashGate,
    compiled: bool,
    device: FlashDevice,
    same_device: bool,
    q: FlashOperand<'_>,
    k: FlashOperand<'_>,
    v: FlashOperand<'_>,
    masked: bool,
) -> AttentionKernel {
    match flash_gate_refusal(gate, compiled) {
        Some(refusal) => AttentionKernel::Budgeted(refusal),
        None => flash_eligibility(compiled, device, same_device, q, k, v, masked),
    }
}

/// Pure routing query for real tensors (does not increment path counters).
pub fn route_attention_kernel(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> AttentionKernel {
    route_ready(q, k, v, mask).0
}

pub fn int8_route(
    requested: bool,
    gate: FlashGate,
    eligibility: impl FnOnce() -> std::result::Result<(), Int8Refusal>,
) -> Option<std::result::Result<(), Int8Refusal>> {
    opt_in_route(requested, gate, eligibility)
}

pub fn sol_route(
    requested: bool,
    gate: FlashGate,
    eligibility: impl FnOnce() -> std::result::Result<(), SolRouteRefusal>,
) -> Option<std::result::Result<(), SolRouteRefusal>> {
    opt_in_route(requested, gate, eligibility)
}

fn opt_in_route<R>(
    requested: bool,
    gate: FlashGate,
    eligibility: impl FnOnce() -> std::result::Result<(), R>,
) -> Option<std::result::Result<(), R>> {
    (requested && !gate.materialized && !gate.grad_tracked).then(eligibility)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OptInRefusals {
    pub int8: Option<Int8Refusal>,
    pub sol: Option<SolRouteRefusal>,
}

fn route_attention(
    requested: LossyAttentionOptIns,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> (AttentionKernel, OptInRefusals) {
    let gate = FlashGate {
        materialized: in_materialized_attention_scope() || crate::op_mode::is_composable_mode(),
        enabled: flash_attention_enabled(),
        grad_tracked: q.track_op() || k.track_op() || v.track_op(),
    };
    let same_device = || q.device().same_device(k.device()) && q.device().same_device(v.device());
    let mut refusals = OptInRefusals::default();
    let sol = sol_route(requested.sol.is_some(), gate, || {
        sol_eligibility(
            SOL_ATTN_COMPILED,
            int8_device(q.device()),
            same_device(),
            FlashOperand::of(q),
            FlashOperand::of(k),
            FlashOperand::of(v),
            mask.is_some(),
            requested.sol.as_ref().expect("sol requested"),
        )
    });
    match sol {
        Some(Ok(())) => return (AttentionKernel::Sol, refusals),
        Some(Err(refusal)) => refusals.sol = Some(refusal),
        None => {}
    }
    let int8 = int8_route(requested.int8.is_some(), gate, || {
        int8_eligibility(
            INT8_ATTN_COMPILED,
            int8_device(q.device()),
            same_device(),
            FlashOperand::of(q),
            FlashOperand::of(k),
            FlashOperand::of(v),
            mask.is_some(),
        )
    });
    match int8 {
        Some(Ok(())) => return (AttentionKernel::Int8, refusals),
        Some(Err(refusal)) => refusals.int8 = Some(refusal),
        None => {}
    }
    let kernel = match flash_gate_refusal(gate, FLASH_ATTN_COMPILED) {
        Some(refusal) => AttentionKernel::Budgeted(refusal),
        None => select_attention_kernel(q, k, v, mask),
    };
    (kernel, refusals)
}

/// Which flash-eligible helper a call came through (for one-per-process GradTracked warnings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionSite {
    BudgetedBhsd = 0,
    PlannedBhsd = 1,
    BudgetedFlat = 2,
    PlannedFlat = 3,
}

const ATTENTION_SITES: usize = 4;
static GRAD_TRACKED_WARNED: [AtomicBool; ATTENTION_SITES] =
    [const { AtomicBool::new(false) }; ATTENTION_SITES];

pub fn first_grad_tracked_refusal(site: AttentionSite) -> bool {
    let flag = &GRAD_TRACKED_WARNED[site as usize];
    !flag.load(Ordering::Relaxed) && !flag.swap(true, Ordering::Relaxed)
}

/// Reset the one-per-process `GradTracked` warning latch for `site` (test helper).
pub fn reset_grad_tracked_warned(site: AttentionSite) {
    GRAD_TRACKED_WARNED[site as usize].store(false, Ordering::Relaxed);
}

#[cold]
fn warn_grad_tracked(site: AttentionSite, caller: &'static std::panic::Location<'static>) {
    tracing::warn!(
        target: "candle_gen::fused_attention",
        ?site,
        %caller,
        "attention operands are on the autograd tape outside a training scope: the call takes the \
         materialized path instead of FlashAttention-2 (counted as grad_tracked). Detach inference \
         tensors, or pin a training call with with_materialized_attention. Warned once per helper \
         kind per process."
    );
}

/// Resolved fused kernel and its configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusedKernel {
    Flash,
    Int8(Int8AttentionConfig),
    Sol(SolConfig),
}

impl FusedKernel {
    pub fn of(kernel: AttentionKernel, requested: &LossyAttentionOptIns) -> Option<Self> {
        match kernel {
            AttentionKernel::Flash => Some(FusedKernel::Flash),
            AttentionKernel::Int8 => Some(FusedKernel::Int8(requested.int8.unwrap_or_default())),
            AttentionKernel::Sol => requested.sol.map(FusedKernel::Sol),
            AttentionKernel::Budgeted(_) => None,
        }
    }
}

#[cfg(feature = "cuda")]
fn sol_kernel_ready(device: &Device) -> bool {
    match device {
        Device::Cuda(dev) => candle_quant_kernels::sol_attention::SOURCE
            .compiled(dev)
            .is_ok(),
        _ => false,
    }
}

#[cfg(not(feature = "cuda"))]
fn sol_kernel_ready(_device: &Device) -> bool {
    false
}

#[cfg(feature = "cuda")]
fn int8_kernel_ready(device: &Device) -> bool {
    match device {
        Device::Cuda(dev) => candle_quant_kernels::sage_attention::SOURCE
            .compiled(dev)
            .is_ok(),
        _ => false,
    }
}

#[cfg(not(feature = "cuda"))]
fn int8_kernel_ready(_device: &Device) -> bool {
    false
}

/// Route one call without counting, falling through if an opt-in nvrtc kernel fails to compile.
pub fn route_ready(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> (AttentionKernel, OptInRefusals, LossyAttentionOptIns) {
    let requested = requested_lossy_attention();
    let mut tried = requested;
    let mut compile = OptInRefusals::default();
    loop {
        let (kernel, mut refusals) = route_attention(tried, q, k, v, mask);
        refusals.sol = refusals.sol.or(compile.sol);
        refusals.int8 = refusals.int8.or(compile.int8);
        match kernel {
            AttentionKernel::Sol if !sol_kernel_ready(q.device()) => {
                tried.sol = None;
                compile.sol = Some(SolRouteRefusal::Compile);
            }
            AttentionKernel::Int8 if !int8_kernel_ready(q.device()) => {
                tried.int8 = None;
                compile.int8 = Some(Int8Refusal::Compile);
            }
            _ => return (kernel, refusals, requested),
        }
    }
}

/// Count one routed call, its operand adaptation, and any opt-in refusals.
pub fn record_route(
    kernel: AttentionKernel,
    refusals: OptInRefusals,
    (q, k, v): (&Tensor, &Tensor, &Tensor),
) {
    record_attention_path(kernel);
    record_lossy_adapt(lossy_adapt_for(kernel, q, k, v));
    if let Some(refusal) = refusals.int8 {
        record_int8_refusal(refusal);
    }
    if let Some(refusal) = refusals.sol {
        record_sol_refusal(refusal);
    }
}

/// Route one helper call and count it: returns the fused kernel to launch, or `None`.
#[track_caller]
pub fn take_fused(
    site: AttentionSite,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> Option<FusedKernel> {
    let (kernel, refusals, requested) = route_ready(q, k, v, mask);
    record_route(kernel, refusals, (q, k, v));
    if kernel == AttentionKernel::Budgeted(FlashRefusal::GradTracked)
        && first_grad_tracked_refusal(site)
    {
        warn_grad_tracked(site, std::panic::Location::caller());
    }
    FusedKernel::of(kernel, &requested)
}

/// Fused forward of `kernel` over `[B, H, S, D]` operands.
pub fn fused_bhsd(
    kernel: FusedKernel,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
) -> candle_core::Result<Tensor> {
    match kernel {
        FusedKernel::Flash => flash_bhsd(q, k, v, scale),
        FusedKernel::Int8(config) => {
            capture_int8_call(q, k, v, scale);
            let adapt = lossy_adapt_for(AttentionKernel::Int8, q, k, v);
            run_adapted(adapt, q, k, v, |q, k, v| int8_bhsd(q, k, v, scale, config))
        }
        FusedKernel::Sol(config) => {
            capture_int8_call(q, k, v, scale);
            let adapt = lossy_adapt_for(AttentionKernel::Sol, q, k, v);
            run_adapted(adapt, q, k, v, |q, k, v| sol_bhsd(q, k, v, scale, &config))
        }
    }
}

fn run_adapted(
    adapt: LossyOperandAdapt,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    f: impl FnOnce(&Tensor, &Tensor, &Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    if adapt.is_identity() {
        return f(q, k, v);
    }
    let d = q.dim(D::Minus1)?;
    let cast = adapt.cast_f32 && q.dtype() == DType::F32;
    let prep = |t: &Tensor| -> candle_core::Result<Tensor> {
        if adapt.pad_head_dim.is_some() && t.dim(D::Minus1)? != d {
            candle_core::bail!(
                "lossy attention: a padded call needs one head width for q, k and v"
            );
        }
        let t = if cast {
            t.to_dtype(DType::BF16)?
        } else {
            t.clone()
        };
        match adapt.pad_head_dim {
            Some(pad) if pad > d => t.pad_with_zeros(D::Minus1, 0, pad - d),
            _ => Ok(t),
        }
    };
    let out = f(&prep(q)?, &prep(k)?, &prep(v)?)?;
    let out = if adapt.pad_head_dim.is_some() {
        out.narrow(D::Minus1, 0, d)?
    } else {
        out
    };
    if cast {
        out.to_dtype(DType::F32)
    } else {
        out.contiguous()
    }
}

#[cfg(feature = "cuda")]
pub fn sol_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    config: &SolConfig,
) -> candle_core::Result<Tensor> {
    candle_quant_kernels::sol_attention::sol_attention(q, k, v, scale, config)
}

#[cfg(not(feature = "cuda"))]
pub fn sol_bhsd(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _scale: f64,
    _config: &SolConfig,
) -> candle_core::Result<Tensor> {
    candle_core::bail!("candle-layers: the Sol-Attn kernel is not compiled into this build")
}

/// Captured operands of one opt-in-routed (INT8 / Sol-Attn) call for evidence replay.
#[derive(Debug, Clone)]
pub struct CapturedAttention {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub scale: f64,
}

static INT8_CAPTURE_SKIP: AtomicU64 = AtomicU64::new(u64::MAX);
static INT8_CAPTURED: std::sync::Mutex<Option<CapturedAttention>> = std::sync::Mutex::new(None);

pub fn arm_int8_operand_capture(skip: u64) {
    if let Ok(mut slot) = INT8_CAPTURED.lock() {
        *slot = None;
    }
    INT8_CAPTURE_SKIP.store(skip, Ordering::Relaxed);
}

pub fn take_int8_operand_capture() -> Option<CapturedAttention> {
    INT8_CAPTURE_SKIP.store(u64::MAX, Ordering::Relaxed);
    INT8_CAPTURED.lock().ok().and_then(|mut slot| slot.take())
}

fn capture_int8_call(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) {
    let skip = INT8_CAPTURE_SKIP.load(Ordering::Relaxed);
    if skip == u64::MAX {
        return;
    }
    if skip > 0 {
        INT8_CAPTURE_SKIP.store(skip - 1, Ordering::Relaxed);
        return;
    }
    INT8_CAPTURE_SKIP.store(u64::MAX, Ordering::Relaxed);
    if let Ok(mut slot) = INT8_CAPTURED.lock() {
        *slot = Some(CapturedAttention {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            scale,
        });
    }
}

#[cfg(feature = "cuda")]
pub fn int8_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    config: Int8AttentionConfig,
) -> candle_core::Result<Tensor> {
    candle_quant_kernels::sage_attention::sage_attention(
        q,
        k,
        v,
        scale,
        config.k_centering,
        config.pv,
    )
}

#[cfg(not(feature = "cuda"))]
pub fn int8_bhsd(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _scale: f64,
    _config: Int8AttentionConfig,
) -> candle_core::Result<Tensor> {
    candle_core::bail!("candle-layers: the INT8 attention kernel is not compiled into this build")
}

/// Count one explicitly materialized helper call.
pub fn record_materialized_call() {
    record_attention_path(AttentionKernel::Budgeted(FlashRefusal::Materialized));
}

/// Process-wide count of shared-helper attention calls by path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttentionPathCounts {
    pub flash: u64,
    pub int8: u64,
    pub not_compiled: u64,
    pub not_cuda: u64,
    pub unsupported_arch: u64,
    pub dtype: u64,
    pub mixed_dtype_or_device: u64,
    pub masked: u64,
    pub shape: u64,
    pub head_dim: u64,
    pub index_overflow: u64,
    pub disabled: u64,
    pub grad_tracked: u64,
    pub materialized: u64,
    pub own_stream: u64,
    pub int8_refusals: Int8RefusalCounts,
    pub sol: u64,
    pub sol_refusals: SolRefusalCounts,
    pub lossy_adapted: LossyAdaptCounts,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LossyAdaptCounts {
    pub f32_cast: u64,
    pub head_pad: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolRefusalCounts {
    pub not_compiled: u64,
    pub not_cuda: u64,
    pub unsupported_arch: u64,
    pub dtype: u64,
    pub mixed_dtype_or_device: u64,
    pub masked: u64,
    pub head_dim: u64,
    pub shape: u64,
    pub cross_attention: u64,
    pub sequence_too_long: u64,
    pub index_overflow: u64,
    pub compile: u64,
    pub config: u64,
}

impl SolRefusalCounts {
    pub fn total(&self) -> u64 {
        self.not_compiled
            + self.not_cuda
            + self.unsupported_arch
            + self.dtype
            + self.mixed_dtype_or_device
            + self.masked
            + self.head_dim
            + self.shape
            + self.cross_attention
            + self.sequence_too_long
            + self.index_overflow
            + self.compile
            + self.config
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Int8RefusalCounts {
    pub not_compiled: u64,
    pub not_cuda: u64,
    pub unsupported_arch: u64,
    pub dtype: u64,
    pub mixed_dtype_or_device: u64,
    pub masked: u64,
    pub head_dim: u64,
    pub shape: u64,
    pub index_overflow: u64,
    pub compile: u64,
}

impl Int8RefusalCounts {
    pub fn total(&self) -> u64 {
        self.not_compiled
            + self.not_cuda
            + self.unsupported_arch
            + self.dtype
            + self.mixed_dtype_or_device
            + self.masked
            + self.head_dim
            + self.shape
            + self.index_overflow
            + self.compile
    }
}

impl AttentionPathCounts {
    pub fn budgeted(&self) -> u64 {
        self.not_compiled
            + self.not_cuda
            + self.unsupported_arch
            + self.dtype
            + self.mixed_dtype_or_device
            + self.masked
            + self.shape
            + self.head_dim
            + self.index_overflow
            + self.disabled
            + self.grad_tracked
            + self.materialized
            + self.own_stream
    }

    pub fn total(&self) -> u64 {
        self.flash + self.int8 + self.sol + self.budgeted()
    }

    pub fn since(&self, earlier: &Self) -> Self {
        let d = |a: u64, b: u64| a.saturating_sub(b);
        let (r, e) = (&self.int8_refusals, &earlier.int8_refusals);
        let (sr, se) = (&self.sol_refusals, &earlier.sol_refusals);
        Self {
            flash: d(self.flash, earlier.flash),
            int8: d(self.int8, earlier.int8),
            not_compiled: d(self.not_compiled, earlier.not_compiled),
            not_cuda: d(self.not_cuda, earlier.not_cuda),
            unsupported_arch: d(self.unsupported_arch, earlier.unsupported_arch),
            dtype: d(self.dtype, earlier.dtype),
            mixed_dtype_or_device: d(self.mixed_dtype_or_device, earlier.mixed_dtype_or_device),
            masked: d(self.masked, earlier.masked),
            shape: d(self.shape, earlier.shape),
            head_dim: d(self.head_dim, earlier.head_dim),
            index_overflow: d(self.index_overflow, earlier.index_overflow),
            disabled: d(self.disabled, earlier.disabled),
            grad_tracked: d(self.grad_tracked, earlier.grad_tracked),
            materialized: d(self.materialized, earlier.materialized),
            own_stream: d(self.own_stream, earlier.own_stream),
            int8_refusals: Int8RefusalCounts {
                not_compiled: d(r.not_compiled, e.not_compiled),
                not_cuda: d(r.not_cuda, e.not_cuda),
                unsupported_arch: d(r.unsupported_arch, e.unsupported_arch),
                dtype: d(r.dtype, e.dtype),
                mixed_dtype_or_device: d(r.mixed_dtype_or_device, e.mixed_dtype_or_device),
                masked: d(r.masked, e.masked),
                head_dim: d(r.head_dim, e.head_dim),
                shape: d(r.shape, e.shape),
                index_overflow: d(r.index_overflow, e.index_overflow),
                compile: d(r.compile, e.compile),
            },
            sol: d(self.sol, earlier.sol),
            sol_refusals: SolRefusalCounts {
                not_compiled: d(sr.not_compiled, se.not_compiled),
                not_cuda: d(sr.not_cuda, se.not_cuda),
                unsupported_arch: d(sr.unsupported_arch, se.unsupported_arch),
                dtype: d(sr.dtype, se.dtype),
                mixed_dtype_or_device: d(sr.mixed_dtype_or_device, se.mixed_dtype_or_device),
                masked: d(sr.masked, se.masked),
                head_dim: d(sr.head_dim, se.head_dim),
                shape: d(sr.shape, se.shape),
                cross_attention: d(sr.cross_attention, se.cross_attention),
                sequence_too_long: d(sr.sequence_too_long, se.sequence_too_long),
                index_overflow: d(sr.index_overflow, se.index_overflow),
                compile: d(sr.compile, se.compile),
                config: d(sr.config, se.config),
            },
            lossy_adapted: LossyAdaptCounts {
                f32_cast: d(self.lossy_adapted.f32_cast, earlier.lossy_adapted.f32_cast),
                head_pad: d(self.lossy_adapted.head_pad, earlier.lossy_adapted.head_pad),
            },
        }
    }
}

const PATH_SLOTS: usize = 41;
const OWN_STREAM_SLOT: usize = 40;
const LOSSY_ADAPT_SLOT: usize = 38;
const INT8_REFUSAL_SLOT: usize = 14;
const SOL_PATH_SLOT: usize = 24;
const SOL_REFUSAL_SLOT: usize = 25;

static PATH_COUNTS: [AtomicU64; PATH_SLOTS] = [const { AtomicU64::new(0) }; PATH_SLOTS];

fn record_lossy_adapt(adapt: LossyOperandAdapt) {
    if adapt.cast_f32 {
        PATH_COUNTS[LOSSY_ADAPT_SLOT].fetch_add(1, Ordering::Relaxed);
    }
    if adapt.pad_head_dim.is_some() {
        PATH_COUNTS[LOSSY_ADAPT_SLOT + 1].fetch_add(1, Ordering::Relaxed);
    }
}

fn int8_refusal_slot(refusal: Int8Refusal) -> usize {
    use Int8Refusal as R;
    INT8_REFUSAL_SLOT
        + match refusal {
            R::NotCompiled => 0,
            R::NotCuda => 1,
            R::UnsupportedArch(_) => 2,
            R::Dtype(_) => 3,
            R::MixedDtypeOrDevice => 4,
            R::Masked => 5,
            R::HeadDim(_) => 6,
            R::Shape => 7,
            R::IndexOverflow => 8,
            R::Compile => 9,
        }
}

pub fn record_int8_refusal(refusal: Int8Refusal) {
    PATH_COUNTS[int8_refusal_slot(refusal)].fetch_add(1, Ordering::Relaxed);
}

fn sol_refusal_slot(refusal: SolRouteRefusal) -> usize {
    use SolRouteRefusal as R;
    SOL_REFUSAL_SLOT
        + match refusal {
            R::NotCompiled => 0,
            R::NotCuda => 1,
            R::UnsupportedArch(_) => 2,
            R::Dtype(_) => 3,
            R::MixedDtypeOrDevice => 4,
            R::Masked => 5,
            R::HeadDim(_) => 6,
            R::Shape => 7,
            R::CrossAttention => 8,
            R::SequenceTooLong => 9,
            R::IndexOverflow => 10,
            R::Compile => 11,
            R::Config => 12,
        }
}

pub fn record_sol_refusal(refusal: SolRouteRefusal) {
    PATH_COUNTS[sol_refusal_slot(refusal)].fetch_add(1, Ordering::Relaxed);
}

fn path_slot(kernel: AttentionKernel) -> usize {
    use FlashRefusal as R;
    match kernel {
        AttentionKernel::Flash => 0,
        AttentionKernel::Int8 => 13,
        AttentionKernel::Sol => SOL_PATH_SLOT,
        AttentionKernel::Budgeted(reason) => match reason {
            R::NotCompiled => 1,
            R::NotCuda => 2,
            R::UnsupportedArch(_) => 3,
            R::Dtype(_) => 4,
            R::MixedDtype | R::MixedDevice => 5,
            R::Masked => 6,
            R::Shape => 7,
            R::HeadDim(_) => 8,
            R::IndexOverflow => 9,
            R::Disabled => 10,
            R::GradTracked => 11,
            R::Materialized => 12,
            R::OwnStream => OWN_STREAM_SLOT,
        },
    }
}

pub fn record_attention_path(kernel: AttentionKernel) {
    PATH_COUNTS[path_slot(kernel)].fetch_add(1, Ordering::Relaxed);
}

fn counts_from(read: impl Fn(&AtomicU64) -> u64) -> AttentionPathCounts {
    let c: [u64; PATH_SLOTS] = std::array::from_fn(|i| read(&PATH_COUNTS[i]));
    AttentionPathCounts {
        flash: c[0],
        not_compiled: c[1],
        not_cuda: c[2],
        unsupported_arch: c[3],
        dtype: c[4],
        mixed_dtype_or_device: c[5],
        masked: c[6],
        shape: c[7],
        head_dim: c[8],
        index_overflow: c[9],
        disabled: c[10],
        grad_tracked: c[11],
        materialized: c[12],
        own_stream: c[OWN_STREAM_SLOT],
        int8: c[13],
        int8_refusals: Int8RefusalCounts {
            not_compiled: c[14],
            not_cuda: c[15],
            unsupported_arch: c[16],
            dtype: c[17],
            mixed_dtype_or_device: c[18],
            masked: c[19],
            head_dim: c[20],
            shape: c[21],
            index_overflow: c[22],
            compile: c[23],
        },
        sol: c[24],
        sol_refusals: SolRefusalCounts {
            not_compiled: c[25],
            not_cuda: c[26],
            unsupported_arch: c[27],
            dtype: c[28],
            mixed_dtype_or_device: c[29],
            masked: c[30],
            head_dim: c[31],
            shape: c[32],
            cross_attention: c[33],
            sequence_too_long: c[34],
            index_overflow: c[35],
            compile: c[36],
            config: c[37],
        },
        lossy_adapted: LossyAdaptCounts {
            f32_cast: c[38],
            head_pad: c[39],
        },
    }
}

pub fn attention_path_counts() -> AttentionPathCounts {
    counts_from(|a| a.load(Ordering::Relaxed))
}

pub fn take_attention_path_counts() -> AttentionPathCounts {
    counts_from(|a| a.swap(0, Ordering::Relaxed))
}

/// `[N, S, D]` viewed as `[B = N, H = 1, S, D]` with no copy.
pub fn flat_as_bhsd(t: &Tensor) -> candle_core::Result<Tensor> {
    t.unsqueeze(1)
}

#[cfg(feature = "flash-attn")]
pub fn flash_bhsd(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> candle_core::Result<Tensor> {
    let unit_last = |t: &Tensor| -> candle_core::Result<Tensor> {
        let t = t.transpose(1, 2)?;
        if t.stride().last() == Some(&1) {
            Ok(t)
        } else {
            t.contiguous()
        }
    };
    let out = candle_flash_attn::flash_attn(
        &unit_last(q)?,
        &unit_last(k)?,
        &unit_last(v)?,
        scale as f32,
        false,
    )?;
    out.transpose(1, 2)?.contiguous()
}

#[cfg(not(feature = "flash-attn"))]
pub fn flash_bhsd(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _scale: f64,
) -> candle_core::Result<Tensor> {
    candle_core::bail!("candle-layers: the fused attention kernel is not compiled into this build")
}

// =================================================================================================
// Single production Candle `AttentionOp` (`BACK-2`).
// =================================================================================================

/// Optional first-order training SDPA hook (e.g. `candle-gen`'s streaming or single-owner
/// reference attention) consulted by [`AttentionOp::attend`] when
/// [`crate::op_mode::OpMode::Composable`] is active (standard softmax, no caller-supplied softmax
/// closure).
pub type TrainingSdpaHook = fn(
    &Tensor,
    &Tensor,
    &Tensor,
    f64,
    Option<&Tensor>,
    AttentionPlan<'_>,
) -> Result<Option<Tensor>>;

static TRAINING_SDPA_HOOK: std::sync::OnceLock<TrainingSdpaHook> = std::sync::OnceLock::new();

/// Register a process-wide training SDPA hook from `candle-gen` without an upward crate
/// dependency. Safe to call repeatedly; the first registration wins.
pub fn register_training_sdpa_hook(hook: TrainingSdpaHook) {
    let _ = TRAINING_SDPA_HOOK.set(hook);
}

#[inline]
fn try_training_sdpa_hook(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
    plan: AttentionPlan<'_>,
) -> Result<Option<Tensor>> {
    if !crate::op_mode::is_composable_mode() {
        return Ok(None);
    }
    match TRAINING_SDPA_HOOK.get() {
        Some(hook) => hook(q, k, v, scale, mask, plan),
        None => Ok(None),
    }
}

/// Differentiable composable softmax over the last axis (`f32` internal accumulation for half
/// dtypes, direct `candle_nn::ops::softmax` for `f32`).
#[inline]
fn composable_softmax(scores: &Tensor) -> candle_core::Result<Tensor> {
    let orig = scores.dtype();
    if orig == DType::F32 {
        candle_nn::ops::softmax(scores, D::Minus1)
    } else {
        candle_nn::ops::softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(orig)
    }
}

/// Scoped to the dedicated native Glimmer softmax diagnostic. The ordinary
/// weights always run first, on exactly the same masked scores.
#[cfg(feature = "model-inference-proof")]
pub mod gqa_diagnostic {
    use super::Tensor;
    use std::cell::Cell;

    type Probe = fn(&Tensor, &Tensor) -> Tensor;
    thread_local! {
        static PROBE: Cell<Option<Probe>> = const { Cell::new(None) };
    }

    pub fn run(probe: Probe, forward: impl FnOnce()) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                PROBE.set(None);
            }
        }
        assert!(PROBE.get().is_none());
        PROBE.set(Some(probe));
        let _reset = Reset;
        forward();
    }

    /// Whether a probe expects the weights of every attention call.
    pub fn active() -> bool {
        PROBE.get().is_some()
    }

    pub(super) fn observe(scores: &Tensor, probabilities: Tensor, composable: bool) -> Tensor {
        if let Some(probe) = PROBE.get() {
            assert!(!composable);
            probe(scores, &probabilities)
        } else {
            probabilities
        }
    }
}

#[inline]
fn select_softmax(scores: &Tensor, composable: bool) -> candle_core::Result<Tensor> {
    if composable {
        composable_softmax(scores)
    } else {
        softmax_last_dim(scores)
    }
}

struct AttentionKeyGroups {
    ordered: Vec<(Range<usize>, bool)>,
    keys: usize,
}

impl AttentionKeyGroups {
    fn new(receiver_keys: &[Range<usize>], donor_keys: Range<usize>, keys: usize) -> Result<Self> {
        let mut ordered = vec![(donor_keys, false)];
        ordered.extend(receiver_keys.iter().cloned().map(|range| (range, true)));
        ordered.sort_unstable_by_key(|(range, _)| range.start);
        if ordered.len() < 2
            || ordered
                .iter()
                .any(|(range, _)| range.is_empty() || range.end > keys)
            || ordered
                .windows(2)
                .any(|pair| pair[0].0.end > pair[1].0.start)
        {
            return Err(CandleError::Msg(
                "invalid attention balance key groups".into(),
            ));
        }
        Ok(Self { ordered, keys })
    }

    /// Multiply the receiver odds within the two groups while preserving their original combined
    /// share. Entries outside both groups pass through unchanged.
    fn redistribute(&self, probabilities: Tensor, balance: f32) -> Result<Tensor> {
        let mut receiver = None::<Tensor>;
        let mut donor = None::<Tensor>;
        for (range, is_receiver) in &self.ordered {
            let mass = probabilities
                .narrow(3, range.start, range.len())?
                .sum_keepdim(3)?;
            let group = if *is_receiver {
                &mut receiver
            } else {
                &mut donor
            };
            *group = Some(match group.take() {
                Some(prior) => (&prior + &mass)?,
                None => mass,
            });
        }
        let (receiver, donor) = receiver
            .zip(donor)
            .ok_or_else(|| CandleError::Msg("attention balance key groups are missing".into()))?;
        let active = (receiver.gt(0f32)? * donor.gt(0f32)?)?;
        let ones = receiver.ones_like()?;
        let receiver_denominator = active.where_cond(&receiver, &ones)?;
        let donor_denominator = active.where_cond(&donor, &ones)?;
        // These masses have one value per query/head. Widen only those values so the weighted
        // receiver share remains representable across the full finite f32 balance range.
        let receiver = receiver.to_dtype(DType::F64)?;
        let donor = donor.to_dtype(DType::F64)?;
        let combined = (&receiver + &donor)?;
        let weighted_receiver = (&receiver * f64::from(balance))?;
        let weighted = (&weighted_receiver + &donor)?;
        let denominator = active.where_cond(&weighted, &weighted.ones_like()?)?;
        let receiver_share =
            ((&weighted_receiver / &denominator)? * &combined)?.to_dtype(DType::F32)?;
        let donor_share = ((&donor / &denominator)? * &combined)?.to_dtype(DType::F32)?;
        let mut output = Vec::with_capacity(self.ordered.len() * 2 + 1);
        let mut start = 0;
        for (range, is_receiver) in &self.ordered {
            if start < range.start {
                output.push(probabilities.narrow(3, start, range.start - start)?);
            }
            let values = probabilities.narrow(3, range.start, range.len())?;
            let (mass, share) = if *is_receiver {
                (&receiver_denominator, &receiver_share)
            } else {
                (&donor_denominator, &donor_share)
            };
            // Normalize each element before transferring group mass. Computing share/mass
            // first overflows when a positive donor probability is subnormal at zero balance.
            let adjusted = values.broadcast_div(mass)?.broadcast_mul(share)?;
            output.push(
                active
                    .broadcast_as(values.shape())?
                    .where_cond(&adjusted, &values)?,
            );
            start = range.end;
        }
        if start < self.keys {
            output.push(probabilities.narrow(3, start, self.keys - start)?);
        }
        Ok(Tensor::cat(&output, 3)?)
    }
}

/// Single production Candle attention operator (`BACK-2`).
pub struct AttentionOp;

impl AttentionOp {
    /// Multi-query attention over a caller-bounded shortlist. Each row owns
    /// its own keys; all query heads in that row share one physical KV bank.
    /// Scores and softmax stay FP32. Only probabilities and PV round to BF16.
    /// A true entry in `future` excludes the corresponding key.
    pub fn attend_gathered_rows(
        query: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        future: &Tensor,
        scale: f64,
    ) -> candle_core::Result<Tensor> {
        let q = query.to_dtype(DType::F32)?;
        let kt = keys.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
        let scores = q.matmul(&kt)?.affine(scale, 0.)?;
        let hidden = future.unsqueeze(1)?.broadcast_as(scores.shape())?;
        let unavailable = Tensor::full(f32::NEG_INFINITY, scores.shape(), scores.device())?;
        let masked = hidden.where_cond(&unavailable, &scores)?;
        let weights = softmax_last_dim(&masked)?.to_dtype(DType::BF16)?;
        weights.matmul(values)
    }

    /// Unified entry point dispatching [`AttnInputs`] under [`AttnPolicy`].
    pub fn attend(inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> Result<Tensor> {
        if let Some(nag) = inputs.nag {
            return crate::nag::attend(nag, inputs, policy);
        }
        if policy.perturbation != AttnPerturbation::None {
            let unperturbed = policy.with_perturbation(AttnPerturbation::None);
            return Self::attend_with_kernel(inputs, policy, |rows| {
                Self::attend(rows, unperturbed)
            });
        }
        let head_dim = inputs.q.dims().last().copied().unwrap_or(0);
        let scale = effective_scale_f64(head_dim, policy.scale);
        let composable = crate::op_mode::any_composable(&[inputs.q, inputs.k, inputs.v]);

        if let Some(sinks) = inputs.sinks {
            let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
            return Self::attend_bhsd_sinks(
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
            return Self::attend_bhsd_rel_pos_bias(
                inputs.q,
                inputs.k,
                inputs.v,
                bias,
                scale,
                materialized.as_ref(),
            );
        }

        if let Some(cap) = policy.softcap {
            return Self::attend_bhsd_softcap(
                inputs.q,
                inputs.k,
                inputs.v,
                scale as f32,
                cap,
                inputs.mask,
            );
        }

        if matches!(
            policy.chunk_axis,
            AttnChunkAxis::Heads | AttnChunkAxis::HeadsRecomputed
        ) && policy.kernel != AttnKernelPreference::Bf16RoundedEager
        {
            let (b, h, sq, _d) = inputs.q.dims4()?;
            let sk = inputs.k.dim(2)?;
            let (per_chunk, chunks_heads) =
                policy.effective_head_chunks(b as u64, h as u64, sq as u64, sk as u64);
            if chunks_heads
                && !launches_heads_whole(policy, || {
                    // The generic fused-kernel probe does not describe implicit-mask LLM
                    // dispatch. Keep the requested head bound for those masks.
                    matches!(inputs.mask, AttnMask::None | AttnMask::Additive(_))
                        && (takes_metal_sdpa(inputs, policy)
                            || route_attention_kernel(
                                inputs.q,
                                inputs.k,
                                inputs.v,
                                inputs.mask.as_additive(),
                            )
                            .is_fused())
                })
            {
                return Self::attend_head_chunked(inputs, policy, (per_chunk as usize).max(1));
            }
            chunk_probe::record_head_chunk_count(1);
        }

        match policy.kernel {
            AttnKernelPreference::Bf16RoundedEager => {
                if !matches!(inputs.mask, AttnMask::None) {
                    return Err(CandleError::Unsupported(
                        "AttentionOp::attend: Bf16RoundedEager does not support attention masks"
                            .into(),
                    ));
                }
                Self::attend_bhsd_bf16_rounded(inputs.q, inputs.k, inputs.v)
            }
            AttnKernelPreference::MaterializedF32Scores => {
                if !matches!(inputs.mask, AttnMask::None) {
                    return Err(CandleError::Unsupported(
                        "AttentionOp::attend: MaterializedF32Scores does not support attention masks".into(),
                    ));
                }
                Self::attend_bhsd_f32_scores(
                    inputs.q,
                    inputs.k,
                    inputs.v,
                    scale,
                    policy.plan,
                    Some(FlashRefusal::Materialized),
                )
            }
            AttnKernelPreference::Materialized => {
                let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
                Self::attend_bhsd_materialized(
                    inputs.q,
                    inputs.k,
                    inputs.v,
                    scale,
                    materialized.as_ref(),
                    |s| select_softmax(s, composable),
                    policy.plan,
                )
            }
            AttnKernelPreference::EagerPreciseF32 => {
                let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
                Self::attend_bhsd_materialized(
                    inputs.q,
                    inputs.k,
                    inputs.v,
                    scale,
                    materialized.as_ref(),
                    |s| {
                        let orig = s.dtype();
                        select_softmax(&s.to_dtype(DType::F32)?, composable)?.to_dtype(orig)
                    },
                    policy.plan,
                )
            }
            AttnKernelPreference::Differentiable => {
                let materialized = materialize_mask_bhsd(inputs.q, inputs.k, inputs.mask)?;
                Self::attend_bhsd_materialized(
                    inputs.q,
                    inputs.k,
                    inputs.v,
                    scale,
                    materialized.as_ref(),
                    composable_softmax,
                    policy.plan,
                )
            }
            AttnKernelPreference::Auto
            | AttnKernelPreference::FusedOnly
            | AttnKernelPreference::AutoF32Scores
                if takes_metal_sdpa(inputs, policy) =>
            {
                let (b, h, sq, _d) = inputs.q.dims4()?;
                let sk = inputs.k.dim(2)?;
                let mask = inputs
                    .mask
                    .as_additive()
                    .map(|m| metal_sdpa_mask(m, inputs.q.dtype(), (b, h, sq, sk)))
                    .transpose()?;
                Ok(Self::attend_bhsd_metal_sdpa(
                    inputs.q,
                    inputs.k,
                    inputs.v,
                    mask.as_ref(),
                    false,
                    scale as f32,
                    1.0,
                )?)
            }
            AttnKernelPreference::Auto
            | AttnKernelPreference::FusedOnly
            | AttnKernelPreference::AutoF32Scores => match inputs.mask {
                AttnMask::None => {
                    if let Some(out) = try_training_sdpa_hook(
                        inputs.q,
                        inputs.k,
                        inputs.v,
                        scale,
                        None,
                        policy.plan,
                    )? {
                        return Ok(out);
                    }
                    if policy.kernel == AttnKernelPreference::AutoF32Scores
                        && inputs.q.dtype() != DType::F32
                    {
                        if let AttentionKernel::Budgeted(refusal) =
                            route_attention_kernel(inputs.q, inputs.k, inputs.v, None)
                        {
                            return Self::attend_bhsd_f32_scores(
                                inputs.q,
                                inputs.k,
                                inputs.v,
                                scale,
                                policy.plan,
                                Some(refusal),
                            );
                        }
                    }
                    Self::attend_bhsd(
                        inputs.q,
                        inputs.k,
                        inputs.v,
                        scale,
                        None,
                        |s| select_softmax(s, composable),
                        policy.plan,
                    )
                }
                AttnMask::Additive(m) => {
                    if let Some(out) = try_training_sdpa_hook(
                        inputs.q,
                        inputs.k,
                        inputs.v,
                        scale,
                        Some(m),
                        policy.plan,
                    )? {
                        return Ok(out);
                    }
                    Self::attend_bhsd(
                        inputs.q,
                        inputs.k,
                        inputs.v,
                        scale,
                        Some(m),
                        |s| select_softmax(s, composable),
                        policy.plan,
                    )
                }
                AttnMask::Causal
                | AttnMask::SlidingCausal { .. }
                | AttnMask::AdditiveSliding { .. } => {
                    let (b, h, sq, _) = inputs.q.dims4()?;
                    let sk = inputs.k.dim(2)?;
                    let rows_per_query = (b as u64)
                        .saturating_mul(h as u64)
                        .saturating_mul(sk as u64);
                    let planned_rows = policy
                        .plan
                        .budget
                        .query_block_rows(rows_per_query, sq as u64);
                    let query_chunk = EAGER_ATTN_QUERY_CHUNK_SIZE.min(planned_rows as usize);
                    Self::attend_llm_with_query_chunk(
                        inputs.q,
                        inputs.k,
                        inputs.v,
                        scale as f32,
                        None,
                        inputs.mask,
                        query_chunk,
                    )
                }
            },
        }
    }

    /// Apply `policy.perturbation` around `kernel`, which attends the rows that are not perturbed
    /// (`SW-F405`). [`Self::attend`] is this with its own policy dispatch as the kernel; a family
    /// whose attention precision is its own (MOSS-Image's fused-or-FP32 and BF16-rounded edit
    /// kernels) passes that kernel instead, and keeps every PAG row decision here.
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
        mut kernel: impl FnMut(AttnInputs<'_>) -> Result<Tensor>,
    ) -> Result<Tensor> {
        if inputs.nag.is_some() {
            return Err(CandleError::Unsupported(
                "AttentionOp::attend_with_kernel: NAG routes through AttentionOp::attend".into(),
            ));
        }
        let rows = match policy.perturbation {
            AttnPerturbation::None => return kernel(inputs),
            AttnPerturbation::StgBypass => {
                if policy.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                return Ok(inputs.v.clone());
            }
            perturbation => {
                // Rows are axis 2 of `[B, H, S, D]`; on a rank-3 `[N, S, D]` call that axis is the
                // head dim, so PAG refuses it rather than partition the wrong axis.
                if inputs.q.rank() != 4 || inputs.v.rank() != 4 {
                    return Err(CandleError::Msg(format!(
                        "AttentionOp: PAG expects q and v as [B, H, S, D], got {:?} and {:?}",
                        inputs.q.dims(),
                        inputs.v.dims()
                    )));
                }
                let (query_rows, key_rows) = (inputs.q.dim(2)?, inputs.v.dim(2)?);
                plan_pag_rows(perturbation, query_rows, key_rows)
                    .map_err(|error| CandleError::Msg(error.to_string()))?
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
        mut kernel: impl FnMut(AttnInputs<'_>) -> Result<Tensor>,
    ) -> Result<Tensor> {
        if matches!(
            inputs.mask,
            AttnMask::Causal | AttnMask::SlidingCausal { .. } | AttnMask::AdditiveSliding { .. }
        ) {
            return Err(CandleError::Unsupported(
                "AttentionOp: PAG does not support implicit Causal/SlidingCausal/AdditiveSliding masks"
                    .into(),
            ));
        }
        let (query_rows, key_rows) = (inputs.q.dim(2)?, inputs.v.dim(2)?);
        let values = if rows.values == (0..key_rows) {
            inputs.v.clone()
        } else {
            inputs.v.narrow(2, rows.values.start, rows.values.len())?
        };
        if rows.bypasses_all() {
            if policy.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            return Ok(values);
        }
        // A call with no perturbed row is the kernel over the untouched inputs.
        if rows.attends_all(query_rows) {
            return kernel(inputs);
        }
        // A per-query operand (mask or bias) follows the query rows: `q` holds every row, or (a
        // pre-sliced `PagPrefix`, a span without its queries) only the attended ones while the
        // operand may cover every output row. `output_start` is where a part's rows sit in the
        // output: the attended rows after the span follow its values.
        let output_rows = rows.output_rows();
        let query_part = |operand: &Tensor,
                          part: &std::ops::Range<usize>,
                          output_start: usize|
         -> Result<Tensor> {
            let axis = operand.rank().saturating_sub(2);
            if operand.rank() < 2 {
                return Ok(operand.clone());
            }
            match operand.dim(axis)? {
                n if n == query_rows => Ok(operand.narrow(axis, part.start, part.len())?),
                n if n == output_rows => Ok(operand.narrow(axis, output_start, part.len())?),
                _ => Ok(operand.clone()),
            }
        };
        let mut attend_part =
            |part: &std::ops::Range<usize>, output_start: usize| -> Result<Tensor> {
                let q = inputs.q.narrow(2, part.start, part.len())?;
                let mask = inputs
                    .mask
                    .as_additive()
                    .map(|m| query_part(m, part, output_start))
                    .transpose()?;
                let bias = inputs
                    .rel_pos_bias
                    .map(|b| query_part(b, part, output_start))
                    .transpose()?;
                let mut part_inputs = AttnInputs { q: &q, ..inputs };
                if let Some(mask) = mask.as_ref() {
                    part_inputs.mask = AttnMask::Additive(mask);
                }
                part_inputs.rel_pos_bias = bias.as_ref();
                kernel(part_inputs)
            };
        let mut parts = Vec::with_capacity(3);
        if !rows.attended_before.is_empty() {
            parts.push(attend_part(&rows.attended_before, 0)?);
        }
        let attended_dtype = parts.first().map(Tensor::dtype);
        let mut after = None;
        if !rows.attended_after.is_empty() {
            let output_start = rows.attended_before.len() + rows.values.len();
            after = Some(attend_part(&rows.attended_after, output_start)?);
        }
        let dtype = attended_dtype
            .or(after.as_ref().map(Tensor::dtype))
            .unwrap_or(values.dtype());
        parts.push(values.to_dtype(dtype)?);
        parts.extend(after);
        Ok(Tensor::cat(&parts, 2)?)
    }

    /// Execute 4-D `[B, H, Sq, D]` attention partitioned across complete heads (`SW-7011` / `PAT-2`).
    ///
    /// Preserves mathematical output equivalence across independent attention heads while bounding
    /// each chunk's score and workspace peak by `per_chunk / H`, slicing only the covering KV heads
    /// per chunk for GQA (avoiding eager full `[B, H, Sk, D]` expansion), and checking
    /// `policy.is_cancelled()` between head chunks.
    fn attend_head_chunked(
        inputs: AttnInputs<'_>,
        policy: AttnPolicy<'_>,
        per_chunk: usize,
    ) -> Result<Tensor> {
        let (h, h_kv) = validate_gqa_head_counts(inputs.q, inputs.k, inputs.v)?;
        let additive = match inputs.mask {
            AttnMask::Additive(tensor)
            | AttnMask::AdditiveSliding {
                additive: tensor, ..
            } => Some(tensor),
            _ => None,
        };
        let mask_head_axis = mask_head_axis_for_chunk(additive, h)?;
        let inner_policy = policy
            .with_chunk_axis(AttnChunkAxis::QueryRows)
            .with_head_chunked_r3(0);

        let mut outs = Vec::with_capacity(h.div_ceil(per_chunk));
        let mut start = 0;
        while start < h {
            if policy.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            let len = per_chunk.min(h - start);
            let q_chunk = inputs.q.narrow(1, start, len)?;
            let (k_chunk, v_chunk) =
                slice_kv_for_head_chunk(inputs.k, inputs.v, h, h_kv, start, len)?;
            let chunk_mask_tensor = match (additive, mask_head_axis) {
                (Some(m), Some(axis)) => Some(m.narrow(axis, start, len)?),
                (Some(m), None) => Some(m.clone()),
                (None, _) => None,
            };
            let mask = match (inputs.mask, chunk_mask_tensor.as_ref()) {
                (AttnMask::Additive(_), Some(m)) => AttnMask::Additive(m),
                (AttnMask::AdditiveSliding { window, .. }, Some(m)) => AttnMask::AdditiveSliding {
                    additive: m,
                    window,
                },
                (mask, _) => mask,
            };
            let chunk_inputs = AttnInputs::new(&q_chunk, &k_chunk, &v_chunk).with_mask(mask);
            outs.push(Self::attend(chunk_inputs, inner_policy)?);
            start += len;
        }
        chunk_probe::record_head_chunk_count(outs.len());
        Ok(Tensor::cat(&outs, 1)?)
    }

    /// Flash-eligible, request-planned 4-D `[B, H, Sq, D]` SDPA.
    #[track_caller]
    pub fn attend_bhsd(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        if let Some(kernel) = take_fused(AttentionSite::PlannedBhsd, q, k, v, mask) {
            if plan.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            return Ok(fused_bhsd(kernel, q, k, v, scale)?);
        }
        sdpa_bhsd_impl(q, k, v, scale, mask, softmax, plan.budget, || {
            if plan.is_cancelled() {
                Err(CandleError::Canceled)
            } else {
                Ok(())
            }
        })
    }

    /// Flash-eligible, raw-budget 4-D `[B, H, Sq, D]` SDPA returning `candle_core::Result`.
    #[track_caller]
    pub fn attend_bhsd_budgeted(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        budget: usize,
    ) -> candle_core::Result<Tensor> {
        if let Some(kernel) = take_fused(AttentionSite::BudgetedBhsd, q, k, v, mask) {
            return fused_bhsd(kernel, q, k, v, scale);
        }
        sdpa_bhsd_impl(
            q,
            k,
            v,
            scale,
            mask,
            softmax,
            attention_budget_from_usize(budget),
            || Ok::<(), candle_core::Error>(()),
        )
    }

    /// Always-materialized, request-planned 4-D `[B, H, Sq, D]` SDPA (never takes fused kernels).
    pub fn attend_bhsd_materialized(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        record_materialized_call();
        sdpa_bhsd_impl(q, k, v, scale, mask, softmax, plan.budget, || {
            if plan.is_cancelled() {
                Err(CandleError::Canceled)
            } else {
                Ok(())
            }
        })
    }

    /// Always-materialized, raw-budget 4-D `[B, H, Sq, D]` SDPA returning `candle_core::Result`.
    pub fn attend_bhsd_budgeted_materialized(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        budget: usize,
    ) -> candle_core::Result<Tensor> {
        record_materialized_call();
        sdpa_bhsd_impl(
            q,
            k,
            v,
            scale,
            mask,
            softmax,
            attention_budget_from_usize(budget),
            || Ok::<(), candle_core::Error>(()),
        )
    }

    /// [`Self::attend_bhsd`] for a key-padding additive mask with known `valid_keys` per batch row
    /// (SW-6130).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_bhsd_key_prefix(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        mask: &Tensor,
        valid_keys: &[usize],
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let (batch, _, _, _) = q.dims4()?;
        let sk = k.dim(2)?;
        let prefix = key_prefix_plan(valid_keys, batch, sk);
        match prefix {
            KeyPrefixPlan::Masked => {
                return Self::attend_bhsd(q, k, v, scale, Some(mask), softmax, plan);
            }
            KeyPrefixPlan::Unmasked => {
                return Self::attend_bhsd(q, k, v, scale, None, softmax, plan);
            }
            KeyPrefixPlan::SharedPrefix(_) | KeyPrefixPlan::PerRow => {}
        }
        let (route, refusals, requested) = route_ready(q, k, v, None);
        let Some(kernel) =
            FusedKernel::of(route, &requested).filter(|k| !matches!(k, FusedKernel::Sol(_)))
        else {
            return Self::attend_bhsd(q, k, v, scale, Some(mask), softmax, plan);
        };
        record_route(route, refusals, (q, k, v));
        if plan.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        if let KeyPrefixPlan::SharedPrefix(n) = prefix {
            return Ok(fused_bhsd(
                kernel,
                q,
                &k.narrow(2, 0, n)?,
                &v.narrow(2, 0, n)?,
                scale,
            )?);
        }
        let rows = valid_keys
            .iter()
            .enumerate()
            .map(|(row, &n)| {
                fused_bhsd(
                    kernel,
                    &q.narrow(0, row, 1)?,
                    &k.narrow(0, row, 1)?.narrow(2, 0, n)?,
                    &v.narrow(0, row, 1)?.narrow(2, 0, n)?,
                    scale,
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Tensor::cat(&rows, 0)?)
    }

    /// Flash-eligible, request-planned 3-D flat `[N, Sq, D]` SDPA.
    #[track_caller]
    pub fn attend_flat(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        if let Some((kernel, q4, k4, v4)) =
            flat_flash_operands(AttentionSite::PlannedFlat, q, k, v)?
        {
            if plan.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            return Ok(fused_bhsd(kernel, &q4, &k4, &v4, scale)?.squeeze(1)?);
        }
        sdpa_flat_impl(q, k, v, scale, softmax, plan.budget, || {
            if plan.is_cancelled() {
                Err(CandleError::Canceled)
            } else {
                Ok(())
            }
        })
    }

    /// Flash-eligible, raw-budget 3-D flat `[N, Sq, D]` SDPA returning `candle_core::Result`.
    #[track_caller]
    pub fn attend_flat_budgeted(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        budget: usize,
    ) -> candle_core::Result<Tensor> {
        if let Some((kernel, q4, k4, v4)) =
            flat_flash_operands(AttentionSite::BudgetedFlat, q, k, v)?
        {
            return fused_bhsd(kernel, &q4, &k4, &v4, scale)?.squeeze(1);
        }
        sdpa_flat_impl(
            q,
            k,
            v,
            scale,
            softmax,
            attention_budget_from_usize(budget),
            || Ok::<(), candle_core::Error>(()),
        )
    }

    /// Always-materialized, request-planned 3-D flat `[N, Sq, D]` SDPA.
    pub fn attend_flat_materialized(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        record_materialized_call();
        sdpa_flat_impl(q, k, v, scale, softmax, plan.budget, || {
            if plan.is_cancelled() {
                Err(CandleError::Canceled)
            } else {
                Ok(())
            }
        })
    }

    /// Always-materialized, raw-budget 3-D flat `[N, Sq, D]` SDPA returning `candle_core::Result`.
    pub fn attend_flat_budgeted_materialized(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        budget: usize,
    ) -> candle_core::Result<Tensor> {
        record_materialized_call();
        sdpa_flat_impl(
            q,
            k,
            v,
            scale,
            softmax,
            attention_budget_from_usize(budget),
            || Ok::<(), candle_core::Error>(()),
        )
    }

    /// Perturbed-Attention Guidance (PAG) over 4-D `[B, H, Sq, D]` (`SW-7175`):
    ///
    /// Leading conditioning rows `0..prefix_len` attend normally over full `k, v`; trailing target
    /// rows `prefix_len..S` bypass spatial self-attention directly to `v`. Accepts either full `q`
    /// (`[B, H, S, D]`) or pre-sliced prefix `q` (`[B, H, prefix_len, D]`). The rows are those of
    /// [`AttnPerturbation::PagPrefix`] in [`Self::attend_with_kernel`], attended by
    /// [`Self::attend_bhsd`] with the caller's `softmax`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_bhsd_pag(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        prefix_len: usize,
        mask: Option<&Tensor>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let inputs =
            AttnInputs::new(q, k, v).with_mask(mask.map_or(AttnMask::None, AttnMask::Additive));
        let policy = AttnPolicy::dense()
            .with_plan(plan)
            .with_perturbation(AttnPerturbation::PagPrefix { prefix_len });
        Self::attend_with_kernel(inputs, policy, |rows| {
            Self::attend_bhsd(
                rows.q,
                rows.k,
                rows.v,
                scale,
                rows.mask.as_additive(),
                &softmax,
                plan,
            )
        })
    }

    /// 3-D `[H, Sq, D]` (or `[N, Sq, D]`) SDPA via [`Self::attend_flat`].
    pub fn attend_3d_hsd(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        Self::attend_flat(q, k, v, scale, softmax, plan)
    }

    /// Block-diagonal ("windowed") SDPA over `[heads, seq, head_dim]` keyed by cumulative window
    /// lengths `cu` (`[0, ..., seq]`).
    pub fn attend_windowed_cu_seqlens(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        cu: &[usize],
        scale: f64,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let (h, seq, d) = q.dims3()?;
        if cu.len() > 2 {
            let mut outs = Vec::with_capacity(cu.len() - 1);
            for i in 0..cu.len() - 1 {
                let off = cu[i];
                let len = cu[i + 1].saturating_sub(off);
                let qc = q.narrow(1, off, len)?.unsqueeze(0)?;
                let kc = k.narrow(1, off, len)?.unsqueeze(0)?;
                let vc = v.narrow(1, off, len)?.unsqueeze(0)?;
                let o = Self::attend_bhsd(&qc, &kc, &vc, scale, None, &softmax, plan)?;
                outs.push(o.squeeze(0)?);
            }
            Ok(Tensor::cat(&outs, 1)?)
        } else {
            let q4 = q.reshape((1, h, seq, d))?;
            let k4 = k.reshape((1, h, seq, d))?;
            let v4 = v.reshape((1, h, seq, d))?;
            Ok(
                Self::attend_bhsd(&q4, &k4, &v4, scale, None, softmax, plan)?
                    .reshape((h, seq, d))?,
            )
        }
    }

    /// Structured sparse attention dispatch seam (e.g., MiniMax-H3 VEDA).
    ///
    /// When `policy.sparse != AttnSparseMode::Dense`, calls `sparse_fn(q, k, v, scale)`. If it
    /// returns `Ok(Some(out))`, returns that output; otherwise falls back automatically to dense
    /// attention honoring `policy.kernel` (including [`AttnKernelPreference::MaterializedF32Scores`]
    /// for half-dtype `f32`-score fallback parity and [`AttnKernelPreference::Materialized`]) and
    /// `policy.plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_sparse(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
        policy: AttnPolicy<'_>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        sparse_fn: impl FnOnce(&Tensor, &Tensor, &Tensor, f64) -> Result<Option<Tensor>>,
    ) -> Result<Tensor> {
        if policy.sparse != AttnSparseMode::Dense {
            if let Some(out) = sparse_fn(q, k, v, scale)? {
                return Ok(out);
            }
        }
        match policy.kernel {
            AttnKernelPreference::MaterializedF32Scores if mask.is_none() => {
                Self::attend_bhsd_f32_scores(
                    q,
                    k,
                    v,
                    scale,
                    policy.plan,
                    Some(FlashRefusal::Materialized),
                )
            }
            AttnKernelPreference::AutoF32Scores if mask.is_none() => {
                match route_attention_kernel(q, k, v, None) {
                    AttentionKernel::Budgeted(refusal) if q.dtype() != DType::F32 => {
                        Self::attend_bhsd_f32_scores(q, k, v, scale, policy.plan, Some(refusal))
                    }
                    _ => Self::attend_bhsd(q, k, v, scale, None, softmax, policy.plan),
                }
            }
            AttnKernelPreference::Materialized => {
                Self::attend_bhsd_materialized(q, k, v, scale, mask, softmax, policy.plan)
            }
            _ => Self::attend_bhsd(q, k, v, scale, mask, softmax, policy.plan),
        }
    }

    /// Half-dtype `f32`-score materialized query-chunked attention (`SW-7091`, MiniMax-H3 fallback).
    ///
    /// For `F32` operands, delegates to [`Self::attend_bhsd`] directly. For `BF16` / `F16`, keeps
    /// `q @ k^T`, `scale`, and `softmax_last_dim` in `F32` and casts only the probabilities back
    /// to `v.dtype()` for `probs @ v`, matching FlashAttention-2 and MLX fused SDPA numerics.
    pub fn attend_bhsd_f32_scores(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        plan: AttentionPlan<'_>,
        refusal_for_counting: Option<FlashRefusal>,
    ) -> Result<Tensor> {
        if q.dtype() == DType::F32 {
            let composable = crate::op_mode::any_composable(&[q, k, v]);
            if refusal_for_counting == Some(FlashRefusal::Materialized) {
                return Self::attend_bhsd_materialized(
                    q,
                    k,
                    v,
                    scale,
                    None,
                    |s| select_softmax(s, composable),
                    plan,
                );
            }
            return Self::attend_bhsd(
                q,
                k,
                v,
                scale,
                None,
                |s| select_softmax(s, composable),
                plan,
            );
        }
        if let Some(refusal) = refusal_for_counting {
            record_attention_path(AttentionKernel::Budgeted(refusal));
        }
        Self::attend_bhsd_f32_score_blocks((q, k, v), scale, plan, Ok)
    }

    /// Exact, unmasked attention over selected query rows with rebalanced key partitions.
    /// `balance` multiplies the receiver's odds within the existing receiver + donor share.
    /// Keys in neither group retain their original probabilities. Only these queries require
    /// materialized probabilities, so pass any untouched query regions to ordinary attention.
    pub fn attend_partitioned_balance_bhsd(
        (q, k, v): (&Tensor, &Tensor, &Tensor),
        scale: f64,
        receiver_keys: &[Range<usize>],
        donor_keys: Range<usize>,
        balance: f32,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        if plan.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        if balance == 1.0 {
            return Self::attend_bhsd_f32_scores(q, k, v, scale, plan, None);
        }
        if !balance.is_finite() || balance < 0.0 {
            return Err(CandleError::Msg("invalid attention balance".into()));
        }
        let (batch, heads, queries, _) = q.dims4()?;
        let keys = k.dim(2)?;
        let row = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(keys))
            .filter(|&n| n != 0 && n as u64 <= plan.budget.max_score_elements());
        if queries == 0 || row.is_none() {
            return Err(CandleError::Msg(
                "attention budget cannot fit one balanced score row".into(),
            ));
        }
        let groups = AttentionKeyGroups::new(receiver_keys, donor_keys, keys)?;
        record_materialized_call();
        Self::attend_bhsd_f32_score_blocks((q, k, v), scale, plan, |probabilities| {
            groups.redistribute(probabilities, balance)
        })
    }

    /// Inspect the native probability transform in a registered model proof, including
    /// explicitly supplied subnormal probabilities that a real softmax may underflow.
    #[cfg(feature = "model-inference-proof")]
    pub fn redistribute_partitioned_probabilities_for_proof(
        probabilities: Tensor,
        receiver_keys: &[Range<usize>],
        donor_keys: Range<usize>,
        balance: f32,
    ) -> Result<Tensor> {
        AttentionKeyGroups::new(receiver_keys, donor_keys, probabilities.dim(3)?)?
            .redistribute(probabilities, balance)
    }

    fn attend_bhsd_f32_score_blocks(
        (q, k, v): (&Tensor, &Tensor, &Tensor),
        scale: f64,
        plan: AttentionPlan<'_>,
        transform: impl Fn(Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let composable = crate::op_mode::any_composable(&[q, k, v]);
        let (b, h, sq, _) = q.dims4()?;
        let (k, v) = expand_kv_bhsd_if_grouped(q, k, v)?;
        let sk = k.dim(2)?;
        // F32 inputs keep their original strides on a no-op cast. Pack both matmul
        // operands after conversion so transposed BHSD views also reach CUDA GEMM.
        let k_t = k.transpose(2, 3)?.to_dtype(DType::F32)?.contiguous()?;
        let v = v.contiguous()?;
        Self::attend_query_blocks(sq, (b * h * sk) as u64, plan, |start, len| {
            let probs = {
                let q = q
                    .narrow(2, start, len)?
                    .to_dtype(DType::F32)?
                    .contiguous()?;
                let scores = (q.matmul(&k_t)? * scale)?;
                select_softmax(&scores, composable)?
            };
            // A key-axis partition can return a transposed concatenation. An F32
            // value stream keeps those strides through the cast, so pack before PV.
            let probs = transform(probs)?.to_dtype(v.dtype())?.contiguous()?;
            Ok(probs.matmul(&v)?)
        })
    }

    /// Run `attend(start, len)` over the query rows in the blocks `plan` allows, given the score
    /// elements one row holds, and join them along the query axis.
    fn attend_query_blocks(
        sq: usize,
        row_scores: u64,
        plan: AttentionPlan<'_>,
        attend: impl Fn(usize, usize) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let attend = |start: usize, len: usize| {
            if plan.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            attend(start, len)
        };
        let block = plan.budget.query_block_rows(row_scores, sq as u64) as usize;
        if block >= sq {
            let output = attend(0, sq)?;
            chunk_probe::record_chunk_count(1);
            return Ok(output);
        }
        let mut blocks = Vec::new();
        let mut start = 0;
        while start < sq {
            let len = block.min(sq - start);
            blocks.push(attend(start, len)?);
            start += len;
        }
        chunk_probe::record_chunk_count(blocks.len());
        Ok(Tensor::cat(&blocks, 2)?)
    }

    /// Attention with learnable per-head sink logits `sinks: [H]` (GPT-OSS, sc-5118).
    ///
    /// Appends `sinks` as an extra key column, applies `softmax_last_dim`, drops the sink column,
    /// and multiplies by `v`.
    pub fn attend_bhsd_sinks(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sinks: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, h, sq, _) = q.dims4()?;
        let kv_heads = k.dim(1)?;
        let groups = h / kv_heads.max(1);
        let k = repeat_kv(k, groups)?;
        let v = repeat_kv(v, groups)?;

        let mut scores = (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }
        let n_keys = scores.dim(D::Minus1)?;
        let sinks = sinks
            .reshape((1, h, 1, 1))?
            .broadcast_as((b, h, sq, 1))?
            .to_dtype(scores.dtype())?
            .contiguous()?;
        let composable = crate::op_mode::any_composable(&[q, &k, &v, &sinks]);
        let logits = Tensor::cat(&[&scores, &sinks], D::Minus1)?;
        let probs = select_softmax(&logits, composable)?;
        let probs = probs.narrow(D::Minus1, 0, n_keys)?;
        Ok(probs.contiguous()?.matmul(&v.contiguous()?)?)
    }

    /// Gemma-2 soft-capped attention (`c * tanh(scores / c)`).
    pub fn attend_bhsd_softcap(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        softcap: f32,
        mask: AttnMask<'_>,
    ) -> Result<Tensor> {
        Self::attend_llm(q, k, v, scale, Some(softcap), mask)
    }

    /// Attention with additive relative-position bias (T5 / UMT5).
    ///
    /// When `scale == 1.0`, omits score multiplication (matching T5's unscaled `Q @ K^T + bias`).
    pub fn attend_bhsd_rel_pos_bias(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        rel_pos_bias: &Tensor,
        scale: f64,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let composable = crate::op_mode::any_composable(&[q, k, v, rel_pos_bias]);
        let q = q.contiguous()?;
        let k_t = k.transpose(D::Minus2, D::Minus1)?.contiguous()?;
        let v = v.contiguous()?;
        let mut scores = q.matmul(&k_t)?;
        if scale != 1.0 {
            scores = (scores * scale)?;
        }
        scores = scores.broadcast_add(rel_pos_bias)?;
        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }
        let attn = select_softmax(&scores, composable)?;
        Ok(attn.matmul(&v)?)
    }

    /// MOSS-Image edit BF16-rounded eager attention parity: `f32` `Q·Kᵀ / sqrt(d)`, rounded
    /// unnormalized `bf16` exponentials for `BF16` values (exact PyTorch SDPA operand boundary),
    /// `f32` value product and normalization, cast back to `v.dtype()`.
    pub fn attend_bhsd_bf16_rounded(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        Self::attend_bhsd_bf16_rounded_planned(q, k, v, AttentionPlan::UNBOUNDED)
    }

    /// [`Self::attend_bhsd_bf16_rounded`] in the query blocks `plan` allows. Every query row is
    /// scored and normalized alone, so blocks only bound memory; the keys and values are converted
    /// once for all of them.
    pub fn attend_bhsd_bf16_rounded_planned(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let composable = crate::op_mode::any_composable(&[q, k, v]);
        let (b, h, sq, d) = q.dims4()?;
        let (k, v) = expand_kv_bhsd_if_grouped(q, k, v)?;
        let row_scores = (b * h * k.dim(2)?) as u64;
        let k_t = k.to_dtype(DType::F32)?.contiguous()?.transpose(2, 3)?;
        let values = v.to_dtype(DType::F32)?.contiguous()?;
        Self::attend_query_blocks(sq, row_scores, plan, |start, len| {
            let q = q
                .narrow(2, start, len)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            let scores = (q.matmul(&k_t)? / (d as f64).sqrt())?;
            let output = if v.dtype() == DType::BF16 {
                let exponentials = scores.broadcast_sub(&scores.max_keepdim(3)?)?.exp()?;
                let denominator = exponentials.sum_keepdim(3)?;
                exponentials
                    .to_dtype(DType::BF16)?
                    .to_dtype(DType::F32)?
                    .matmul(&values)?
                    .broadcast_div(&denominator)?
            } else {
                select_softmax(&scores, composable)?.matmul(&values)?
            };
            Ok(output.to_dtype(v.dtype())?)
        })
    }

    /// Accelerated Metal SDPA via `candle_nn::ops::sdpa` ([`AttnPolicy::metal_sdpa`]), falling
    /// back to differentiable composable attention whenever
    /// [`crate::op_mode::OpMode::Composable`] is active or any operand is gradient-tracked.
    pub fn attend_bhsd_metal_sdpa(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        do_causal: bool,
        scale: f32,
        softcapping: f32,
    ) -> candle_core::Result<Tensor> {
        if crate::op_mode::any_composable(&[q, k, v]) {
            let (_, h, q_len, _) = q.dims4()?;
            let (_, kh, k_len, _) = k.dims4()?;
            let groups = h / kh.max(1);
            let k_exp = repeat_kv(k, groups)?;
            let v_exp = repeat_kv(v, groups)?;
            let softcap = (softcapping != 1.0).then_some(softcapping);
            let combined_mask;
            let attn_mask = match (do_causal, mask) {
                (false, None) => AttnMask::None,
                (false, Some(m)) => AttnMask::Additive(m),
                (true, None) => AttnMask::Causal,
                (true, Some(m)) => {
                    let causal =
                        causal_mask_chunk(0, q_len, q_len, k_len, q.dtype(), q.device(), None)
                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    combined_mask = m.broadcast_add(&causal)?;
                    AttnMask::Additive(&combined_mask)
                }
            };
            return Self::attend_llm_eager(
                q,
                &k_exp,
                &v_exp,
                scale,
                softcap,
                attn_mask,
                EAGER_ATTN_QUERY_CHUNK_SIZE,
                None,
            )
            .map_err(|e| match e {
                CandleError::Candle(err) => err,
                other => candle_core::Error::Msg(other.to_string()),
            });
        }
        candle_nn::ops::sdpa(q, k, v, mask, do_causal, scale, softcapping)
    }

    /// LLM scaled-dot-product attention over `[B, H, Sq, D]` (K/V already GQA-expanded): tries
    /// FlashAttention-2 when `flash-attn` is compiled and eligible, else runs the i32-safe tiled
    /// eager path.
    pub fn attend_llm(
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        scale: f32,
        softcap: Option<f32>,
        mask: AttnMask<'_>,
    ) -> Result<Tensor> {
        Self::attend_llm_with_query_chunk(
            queries,
            keys,
            values,
            scale,
            softcap,
            mask,
            EAGER_ATTN_QUERY_CHUNK_SIZE,
        )
    }

    fn attend_llm_with_query_chunk(
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        scale: f32,
        softcap: Option<f32>,
        mask: AttnMask<'_>,
        query_chunk_size: usize,
    ) -> Result<Tensor> {
        if let Some(out) = Self::attend_llm_flash(queries, keys, values, scale, softcap, mask)? {
            return Ok(out);
        }
        Self::attend_llm_eager(
            queries,
            keys,
            values,
            scale,
            softcap,
            mask,
            query_chunk_size,
            None,
        )
    }

    /// Eager i32-safe tiled LLM attention (`softmax_last_dim(scale * QK^T [+ softcap] + mask) @ V`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_llm_eager(
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        scale: f32,
        softcap: Option<f32>,
        mask: AttnMask<'_>,
        query_chunk_size: usize,
        on_causal_mask_build: Option<&dyn Fn(usize)>,
    ) -> Result<Tensor> {
        let composable = crate::op_mode::any_composable(&[queries, keys, values]);
        let (b, h, q_len, _d) = queries.dims4()?;
        let k_len = keys.dim(2)?;
        let query_chunk_size = i32_safe_query_chunk_rows(b, h, k_len, query_chunk_size)?;
        let queries = queries.contiguous()?;
        let keys_t = keys.transpose(2, 3)?.contiguous()?;
        let values = values.contiguous()?;
        let mut chunks = Vec::with_capacity(q_len.div_ceil(query_chunk_size));
        for query_start in (0..q_len).step_by(query_chunk_size) {
            let query_len = query_chunk_size.min(q_len - query_start);
            let query = queries.narrow(2, query_start, query_len)?.contiguous()?;
            let mut scores = (query.matmul(&keys_t)? * scale as f64)?;
            if let Some(c) = softcap {
                scores = soft_cap(&scores, c)?;
            }
            let scores = match mask {
                AttnMask::None => scores,
                AttnMask::Causal if q_len == 1 => scores,
                AttnMask::Causal => {
                    let tile = causal_mask_chunk(
                        query_start,
                        query_len,
                        q_len,
                        k_len,
                        scores.dtype(),
                        scores.device(),
                        on_causal_mask_build,
                    )?;
                    scores.broadcast_add(&tile)?
                }
                AttnMask::Additive(additive) => {
                    let tile = additive_mask_chunk(additive, query_start, query_len, q_len)?;
                    scores.broadcast_add(&tile)?
                }
                AttnMask::SlidingCausal { window } => {
                    let tile = sliding_causal_mask_chunk(
                        query_start,
                        query_len,
                        q_len,
                        k_len,
                        window,
                        scores.dtype(),
                        scores.device(),
                    )?;
                    scores.broadcast_add(&tile)?
                }
                AttnMask::AdditiveSliding { additive, window } => {
                    let additive = additive_mask_chunk(additive, query_start, query_len, q_len)?;
                    let band = sliding_causal_mask_chunk(
                        query_start,
                        query_len,
                        q_len,
                        k_len,
                        window,
                        scores.dtype(),
                        scores.device(),
                    )?;
                    let combined = additive.broadcast_add(&band)?;
                    scores.broadcast_add(&combined)?
                }
            };
            let weights = select_softmax(&scores, composable)?;
            chunks.push(weights.matmul(&values)?);
        }
        if chunks.len() == 1 {
            Ok(chunks.pop().expect("one eager attention output chunk"))
        } else {
            Ok(Tensor::cat(&chunks.iter().collect::<Vec<_>>(), 2)?)
        }
    }

    /// Zero-copy grouped-query LLM attention (`sc-24132`, `sc-19373`): folds query head groups
    /// onto the query sequence axis to attend un-expanded K/V views in place.
    pub fn attend_llm_gqa(
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        scale: f32,
        mask: AttnMask<'_>,
        on_kv_materialize: Option<&dyn Fn()>,
        on_causal_mask_build: Option<&dyn Fn(usize)>,
    ) -> Result<Tensor> {
        Self::attend_llm_gqa_with_softmax(
            queries,
            keys,
            values,
            scale,
            mask,
            on_kv_materialize,
            on_causal_mask_build,
            softmax_last_dim,
        )
    }

    /// FP32 Glimmer decoder scores. The training tile owns an explicit
    /// attention adjoint and calls this same forward on detached operands.
    pub fn glimmer_softmax(scores: &Tensor) -> candle_core::Result<Tensor> {
        if scores.device().is_cuda() {
            candle_quant_kernels::glimmer_softmax::probabilities(scores)
        } else {
            softmax_last_dim(scores)
        }
    }

    /// Fold and tile as usual while selecting the untracked normalization.
    /// A tracked graph still requires a differentiable softmax.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_llm_gqa_with_softmax(
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        scale: f32,
        mask: AttnMask<'_>,
        on_kv_materialize: Option<&dyn Fn()>,
        on_causal_mask_build: Option<&dyn Fn(usize)>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
    ) -> Result<Tensor> {
        let composable = crate::op_mode::any_composable(&[queries, keys, values]);
        let (b, h, q_len, d) = queries.dims4()?;
        let (bk, hkv, k_len, dk) = keys.dims4()?;
        if bk != b || dk != d || values.dims() != keys.dims() || hkv == 0 || h % hkv != 0 {
            return Err(CandleError::Msg(format!(
                "sdpa_gqa_causal: queries {:?} do not group over keys {:?} / values {:?}",
                queries.dims(),
                keys.dims(),
                values.dims()
            )));
        }
        match mask {
            AttnMask::Causal | AttnMask::SlidingCausal { .. } if k_len < q_len => {
                return Err(CandleError::Msg(format!(
                    "causal attention needs k_len >= q_len, got {k_len} keys and {q_len} queries"
                )));
            }

            _ => {}
        }
        let groups = h / hkv;
        let chunk = i32_safe_query_chunk_rows(b, h, k_len, EAGER_ATTN_QUERY_CHUNK_SIZE)?;
        // Keep one score tile within 32M elements whenever a single row fits.
        // A million keys and 32 query heads still need just one row, even
        // though a 256-row prefill would exceed the device index range.
        let chunk = chunk.min(gqa_tile_rows(b, h, k_len));
        let keys_t = gemm_rhs_or_contiguous(keys, true, on_kv_materialize)?.transpose(2, 3)?;
        let values = gemm_rhs_or_contiguous(values, false, on_kv_materialize)?;
        let mut chunks = Vec::with_capacity(q_len.div_ceil(chunk));
        for query_start in (0..q_len).step_by(chunk) {
            let query_len = chunk.min(q_len - query_start);
            let query = queries
                .narrow(2, query_start, query_len)?
                .contiguous()?
                .reshape((b, hkv, groups * query_len, d))?;
            let scores = (query.matmul(&keys_t)? * scale as f64)?;
            let tile = match mask {
                AttnMask::None => None,
                AttnMask::Causal if q_len == 1 => None,
                AttnMask::Causal => Some(
                    causal_mask_chunk(
                        query_start,
                        query_len,
                        q_len,
                        k_len,
                        scores.dtype(),
                        scores.device(),
                        on_causal_mask_build,
                    )?
                    .unsqueeze(2)?,
                ),
                AttnMask::Additive(additive) => Some(gqa_additive_tile(
                    additive,
                    query_start,
                    query_len,
                    q_len,
                    (h, hkv, groups),
                )?),
                AttnMask::SlidingCausal { window } | AttnMask::AdditiveSliding { window, .. } => {
                    let band = sliding_causal_mask_chunk(
                        query_start,
                        query_len,
                        q_len,
                        k_len,
                        window,
                        scores.dtype(),
                        scores.device(),
                    )?
                    .unsqueeze(2)?;
                    Some(if let AttnMask::AdditiveSliding { additive, .. } = mask {
                        gqa_additive_tile(
                            additive,
                            query_start,
                            query_len,
                            q_len,
                            (h, hkv, groups),
                        )?
                        .broadcast_add(&band)?
                    } else {
                        band
                    })
                }
            };
            let scores = match tile {
                None => scores,
                Some(tile) => scores
                    .reshape((b, hkv, groups, query_len, k_len))?
                    .broadcast_add(&tile)?
                    .reshape((b, hkv, groups * query_len, k_len))?,
            };
            let weights = if composable {
                composable_softmax(&scores)?
            } else {
                softmax(&scores)?
            };
            #[cfg(feature = "model-inference-proof")]
            let weights = gqa_diagnostic::observe(&scores, weights, composable);
            chunks.push(weights.matmul(&values)?.reshape((b, h, query_len, d))?);
        }
        if chunks.len() == 1 {
            Ok(chunks.pop().expect("one gqa attention output chunk"))
        } else {
            Ok(Tensor::cat(&chunks.iter().collect::<Vec<_>>(), 2)?)
        }
    }

    /// Causal folded GQA over independently decoded key tiles. Both the
    /// running softmax normalizer and the value accumulator stay FP32 until
    /// the final division. Explicit masks already include padded causality.
    /// At most `rows` query rows share one product, and each tile of `width`
    /// keys is decoded once for all of them.
    pub fn attend_llm_gqa_tiled(
        queries: &Tensor,
        kv_heads: usize,
        keys: usize,
        scale: f32,
        mask: AttnMask<'_>,
        (rows, width): (usize, usize),
        mut decode: impl FnMut(std::ops::Range<usize>) -> Result<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (b, h, q, d) = queries.dims4()?;
        #[cfg(feature = "model-inference-proof")]
        let control = glimmer_q4_proof::control();
        #[cfg(feature = "model-inference-proof")]
        let normalize = control.is_some_and(|c| c.normalize);
        #[cfg(not(feature = "model-inference-proof"))]
        let normalize = false;
        #[cfg(feature = "model-inference-proof")]
        if control.is_some()
            && (b != 1 || d != 128 || kv_heads != 2 || h != 32 || width < keys || keys > 161)
        {
            return Err(CandleError::Msg(
                "Q4 short proof requires a single legal decoded tile".into(),
            ));
        }
        if b == 0
            || h == 0
            || kv_heads == 0
            || h % kv_heads != 0
            || q == 0
            || keys < q
            || rows == 0
            || width == 0
        {
            return Err(CandleError::Msg("invalid tiled causal GQA geometry".into()));
        }
        let additive = match mask {
            AttnMask::Causal => None,
            AttnMask::None if q == 1 => None,
            AttnMask::Additive(m) if m.dim(3)? == keys => Some(m),
            _ => {
                return Err(CandleError::Msg(
                    "tiled global GQA requires a causal or padded causal mask".into(),
                ))
            }
        };
        let groups = h / kv_heads;
        let chunk = rows.min(gqa_tile_rows(b, h, width));
        let mut parts = Vec::with_capacity(q.div_ceil(chunk));
        for start in (0..q).step_by(chunk) {
            let n = chunk.min(q - start);
            let query = queries
                .narrow(2, start, n)?
                .contiguous()?
                .to_dtype(DType::F32)?
                .reshape((b, kv_heads, groups * n, d))?;
            // Additive masks can select non-contiguous padded positions.
            let end = if additive.is_some() {
                keys
            } else {
                keys - q + start + n
            };
            parts.push((start, n, end, query, None::<(Tensor, Tensor, Tensor)>));
        }
        // The last part reads every key.
        for left in (0..keys).step_by(width) {
            let tile_keys = width.min(keys - left);
            let (tile_k, tile_v) = decode(left..left + tile_keys)?;
            if tile_k.dims() != [b, kv_heads, tile_keys, d] || tile_k.dims() != tile_v.dims() {
                return Err(CandleError::Msg("invalid decoded GQA tile".into()));
            }
            // FP32 K and V over the first `count` keys. Only the parts that
            // end inside this tile read fewer keys than it holds.
            let mut operands: Option<(usize, Tensor, Tensor)> = None;
            for (start, n, end, query, running) in &mut parts {
                let (start, n) = (*start, *n);
                if *end <= left {
                    continue;
                }
                let count = tile_keys.min(*end - left);
                let first = keys - q + start;
                let (_, kt, value) = match operands.take().filter(|held| held.0 == count) {
                    Some(held) => held,
                    None => {
                        let f32 =
                            |t: &Tensor| t.narrow(2, 0, count)?.contiguous()?.to_dtype(DType::F32);
                        (count, f32(&tile_k)?.transpose(2, 3)?, f32(&tile_v)?)
                    }
                };
                let mut scores = (query.matmul(&kt)? * scale as f64)?;
                // Narrow *before* casting or broadcasting a caller's mask.
                let tile = if let Some(mask) = additive {
                    Some(
                        gqa_additive_tile(
                            &mask.narrow(3, left, count)?,
                            start,
                            n,
                            q,
                            (h, kv_heads, groups),
                        )?
                        .to_dtype(DType::F32)?,
                    )
                } else if left + count > first + 1 {
                    Some(causal_mask_tile(first, left, n, count, queries.device())?.unsqueeze(2)?)
                } else {
                    None
                };
                if let Some(tile) = tile {
                    scores = scores
                        .reshape((b, kv_heads, groups, n, count))?
                        .broadcast_add(&tile)?
                        .reshape((b, kv_heads, groups * n, count))?;
                }
                // A tile can be entirely masked (e.g. leading left pads).
                // Avoid -inf - -inf; its mass is zero once a valid key arrives.
                let mut peak = scores.max_keepdim(3)?.maximum(MASK_NEG)?;
                if let Some((previous, _, _)) = &running {
                    peak = peak.maximum(previous)?;
                }
                let weights = scores.broadcast_sub(&peak)?.exp()?;
                let mut mass = weights.sum_keepdim(3)?;
                let mut sum = if normalize {
                    weights.broadcast_div(&mass)?.matmul(&value)?
                } else {
                    weights.matmul(&value)?
                };
                #[cfg(feature = "model-inference-proof")]
                if let Some(control) = control.filter(|c| !c.normalize && (c.observe)()) {
                    // Actual stock score, mask, mass and V; compare on the
                    // same input, with no change to the returned stock output.
                    let stock = sum.broadcast_div(&mass)?;
                    let candidate = weights.broadcast_div(&mass)?.matmul(&value)?;
                    (control.witness)(glimmer_q4_proof::Tile {
                        query,
                        key: &tile_k.narrow(2, 0, count)?,
                        value: &tile_v.narrow(2, 0, count)?,
                        scores: &scores,
                        weights: &weights,
                        mass: &mass,
                        stock: &stock,
                        candidate: &candidate,
                    });
                }
                if let Some((previous, denom, values)) = running.take() {
                    let adjust = (&previous - &peak)?.exp()?;
                    mass = (mass + (denom * &adjust)?)?;
                    sum = (sum + values.broadcast_mul(&adjust)?)?;
                }
                *running = Some((peak, mass, sum));
                operands = Some((count, kt, value));
            }
        }
        let mut output = Vec::with_capacity(parts.len());
        for (_, n, _, _, running) in parts {
            let (_, denom, values) =
                running.ok_or_else(|| CandleError::Msg("empty tiled GQA".into()))?;
            let normalized = if normalize {
                values
            } else {
                values.broadcast_div(&denom)?
            };
            output.push(
                normalized
                    .reshape((b, h, n, d))?
                    .to_dtype(queries.dtype())?,
            );
        }
        Ok(Tensor::cat(&output, 2)?)
    }

    /// Try FlashAttention-2 for LLM `[B, H, Sq, D]` operands (`head_dim <= 512`, multiple of 8,
    /// `F16 | BF16`, CUDA, dense or causal, no soft-cap).
    #[cfg(feature = "flash-attn")]
    pub fn attend_llm_flash(
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        scale: f32,
        softcap: Option<f32>,
        mask: AttnMask<'_>,
    ) -> Result<Option<Tensor>> {
        if crate::op_mode::any_composable(&[queries, keys, values]) || softcap.is_some() {
            return Ok(None);
        }
        let causal = match mask {
            AttnMask::None => false,
            AttnMask::Causal => true,
            AttnMask::Additive(_)
            | AttnMask::AdditiveSliding { .. }
            | AttnMask::SlidingCausal { .. } => return Ok(None),
        };
        if !queries.device().is_cuda() || on_own_stream(queries.device()) {
            return Ok(None);
        }
        match queries.dtype() {
            DType::F16 | DType::BF16 => {}
            _ => return Ok(None),
        }
        let d = queries.dim(3)?;
        if d % 8 != 0 || d > 512 || keys.dim(3)? != d || values.dim(3)? != d {
            return Ok(None);
        }
        let q = queries.transpose(1, 2)?;
        let k = keys.transpose(1, 2)?;
        let v = values.transpose(1, 2)?;
        let out = candle_flash_attn::flash_attn(&q, &k, &v, scale, causal)?;
        Ok(Some(out.transpose(1, 2)?.contiguous()?))
    }

    /// Non-`flash-attn` stub: always returns `Ok(None)` so callers fall back to eager.
    #[cfg(not(feature = "flash-attn"))]
    pub fn attend_llm_flash(
        _queries: &Tensor,
        _keys: &Tensor,
        _values: &Tensor,
        _scale: f32,
        _softcap: Option<f32>,
        _mask: AttnMask<'_>,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Batched ragged varlen FlashAttention-2 (`candle_flash_attn::flash_attn_varlen`) for
    /// continuous-batching `Throughput` decode (stories 7351 + 7453).
    #[cfg(feature = "flash-attn")]
    pub fn attend_llm_varlen(
        q: &Tensor,
        k_ragged: &Tensor,
        v_ragged: &Tensor,
        cu_k: &[u32],
        max_k: usize,
        scale: f32,
        softcap: Option<f32>,
    ) -> Result<Option<Tensor>> {
        if crate::op_mode::any_composable(&[q, k_ragged, v_ragged])
            || softcap.is_some()
            || !q.device().is_cuda()
            || on_own_stream(q.device())
        {
            return Ok(None);
        }
        match q.dtype() {
            DType::F16 | DType::BF16 => {}
            _ => return Ok(None),
        }
        let (b, h, s, d) = q.dims4()?;
        if d % 8 != 0 || d > 512 {
            return Ok(None);
        }
        debug_assert_eq!(
            cu_k.len(),
            b + 1,
            "cu_k is one cumulative offset per sequence + 1"
        );
        let device = q.device();
        let q_ragged = q.transpose(1, 2)?.contiguous()?.reshape((b * s, h, d))?;
        let cu_q: Vec<u32> = (0..=b).map(|i| (i * s) as u32).collect();
        let cu_q = Tensor::from_vec(cu_q, (b + 1,), device)?;
        let cu_k_t = Tensor::from_vec(cu_k.to_vec(), (b + 1,), device)?;
        let out = candle_flash_attn::flash_attn_varlen(
            &q_ragged, k_ragged, v_ragged, &cu_q, &cu_k_t, s, max_k, scale, true,
        )?;
        Ok(Some(
            out.reshape((b, s, h, d))?.transpose(1, 2)?.contiguous()?,
        ))
    }

    /// Non-`flash-attn` stub: always returns `Ok(None)`.
    #[cfg(not(feature = "flash-attn"))]
    pub fn attend_llm_varlen(
        _q: &Tensor,
        _k_ragged: &Tensor,
        _v_ragged: &Tensor,
        _cu_k: &[u32],
        _max_k: usize,
        _scale: f32,
        _softcap: Option<f32>,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Length-aware decode attention over preallocated static KV cache buffers
    /// (`candle_quant_kernels::decode_attention`, sc-24441).
    pub fn attend_decode_cuda(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        start: &Tensor,
        spec: DecodeAttnSpec,
    ) -> candle_core::Result<Tensor> {
        candle_quant_kernels::decode_attention(q, k, v, start, spec)
    }

    /// [`Self::attend_decode_cuda`] over K/V whose first row holds column `first`, such as the
    /// retained keys of a sliding-window cache. `start` is the column of the first query, and
    /// `pads` the left padding of each sequence of a batch. A query's bits depend only on its own
    /// visible keys, not on `first`, its padding, or the other queries and sequences of the step.
    pub fn attend_decode_from(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        start: &Tensor,
        first: usize,
        pads: Option<&Tensor>,
        spec: DecodeAttnSpec,
    ) -> candle_core::Result<Tensor> {
        candle_quant_kernels::decode_attention_from(q, k, v, start, first, pads, spec)
    }

    /// [`Self::attend_decode_from`] over the `held` columns of the cache's own BF16 buffers, a ring
    /// included, without a copy. `first` is the column of the first held row.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_decode_stored(
        q: &Tensor,
        (k, v): (&Tensor, &Tensor),
        held: HeldColumns,
        start: &Tensor,
        first: usize,
        pads: Option<&Tensor>,
        spec: DecodeAttnSpec,
    ) -> candle_core::Result<Tensor> {
        candle_quant_kernels::decode_attention_stored(q, k, v, held, start, first, pads, spec)
    }

    /// [`Self::attend_decode_stored`] over the `held` rows of a four-bit cache, `(codes, metadata)`,
    /// the first of which is column 0. A query gets the bits of the same step over the decoded
    /// BF16 rows.
    pub fn attend_decode_packed(
        q: &Tensor,
        (codes, metadata): (&Tensor, &Tensor),
        held: HeldColumns,
        start: &Tensor,
        pads: Option<&Tensor>,
        spec: DecodeAttnSpec,
    ) -> candle_core::Result<Tensor> {
        candle_quant_kernels::decode_attention_packed(q, codes, metadata, held, start, pads, spec)
    }
}

/// Whether a call whose budget asks for head chunks runs as one launch anyway. Those chunks bound a
/// score tensor that a fused kernel never builds. An explicit `head_chunk_size` is always obeyed.
pub(crate) fn launches_heads_whole(policy: AttnPolicy<'_>, fused: impl FnOnce() -> bool) -> bool {
    policy.head_chunk_size.is_none() && is_routed(policy) && fused()
}

/// Whether `policy` asks for Candle's Metal SDPA and this call can take it; see
/// [`AttnPolicy::metal_sdpa`].
pub(crate) fn takes_metal_sdpa(inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> bool {
    policy.metal_sdpa
        && is_routed(policy)
        && inputs.q.device().is_metal()
        && match inputs.mask {
            AttnMask::None => true,
            // Candle applies a mask only on its full kernel, which needs more than eight query
            // rows and no more query rows than keys. Its vector kernel drops the mask silently.
            AttnMask::Additive(_) => matches!(
                (inputs.q.dims(), inputs.k.dims()),
                ([.., rows, _], [.., keys, _]) if *rows > 8 && rows <= keys
            ),
            _ => false,
        }
}

/// The additive mask as Candle's Metal kernel reads it: in `dtype`, broadcast to `[B, H, Sq, Sk]`.
/// The kernel binds the mask buffer from its first element and takes the key axis as dense, so a
/// view that starts later or strides its keys is copied first. `contiguous()` would keep the offset.
fn metal_sdpa_mask(
    mask: &Tensor,
    dtype: DType,
    shape: (usize, usize, usize, usize),
) -> Result<Tensor> {
    let mask = mask.to_dtype(dtype)?;
    let mask = if mask.layout().start_offset() != 0 || mask.stride().last() != Some(&1) {
        mask.force_contiguous()?
    } else {
        mask
    };
    Ok(mask.broadcast_as(shape)?)
}

/// Whether `policy` lets the fused-kernel router choose the kernel.
pub(crate) fn is_routed(policy: AttnPolicy<'_>) -> bool {
    policy.softcap.is_none()
        && matches!(
            policy.kernel,
            AttnKernelPreference::Auto
                | AttnKernelPreference::FusedOnly
                | AttnKernelPreference::AutoF32Scores
        )
}

fn materialize_mask_bhsd(q: &Tensor, k: &Tensor, mask: AttnMask<'_>) -> Result<Option<Tensor>> {
    match mask {
        AttnMask::None => Ok(None),
        AttnMask::Additive(m) => Ok(Some(m.clone())),
        AttnMask::Causal => {
            let (_, _, q_len, _) = q.dims4()?;
            let (_, _, k_len, _) = k.dims4()?;
            Ok(Some(causal_mask_chunk(
                0,
                q_len,
                q_len,
                k_len,
                q.dtype(),
                q.device(),
                None,
            )?))
        }
        AttnMask::SlidingCausal { window } => {
            let (_, _, q_len, _) = q.dims4()?;
            let (_, _, k_len, _) = k.dims4()?;
            Ok(Some(sliding_causal_mask(
                q_len,
                k_len,
                window,
                q.dtype(),
                q.device(),
            )?))
        }
        AttnMask::AdditiveSliding { additive, window } => {
            let (_, _, q_len, _) = q.dims4()?;
            let (_, _, k_len, _) = k.dims4()?;
            let band =
                sliding_causal_mask(q_len, k_len, window, additive.dtype(), additive.device())?;
            Ok(Some(additive.broadcast_add(&band)?))
        }
    }
}

/// Validate grouped-query `[B, H, Sq, D]` x `[B, H_kv, Sk, D_k/v]` head counts and return
/// `(h, h_kv)`.
fn validate_gqa_head_counts(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<(usize, usize)> {
    let (_bq, h, _sq, _dq) = q.dims4()?;
    let (_bk, h_kv, _sk, _dk) = k.dims4()?;
    let (_bv, vh, _sv, _dv) = v.dims4()?;
    if h_kv == 0 || vh != h_kv || !h.is_multiple_of(h_kv) {
        return Err(CandleError::Msg(format!(
            "attention: incompatible grouped-query head counts q_heads={h}, k_heads={h_kv}, v_heads={vh}"
        )));
    }
    Ok((h, h_kv))
}

fn mask_head_axis_for_chunk(mask: Option<&Tensor>, h: usize) -> Result<Option<usize>> {
    let Some(m) = mask else {
        return Ok(None);
    };
    let dims = m.dims();
    if dims.len() < 3 {
        return Ok(None);
    }
    let axis = dims.len() - 3;
    let mh = dims[axis];
    if mh == h {
        Ok(Some(axis))
    } else if mh == 1 {
        Ok(None)
    } else {
        Err(CandleError::Msg(format!(
            "head-chunked attention: mask head axis must be 1 or {h}, got {mh} (shape {dims:?})"
        )))
    }
}

/// Slice KV heads covering query head chunk `start..start + len`.
///
/// - When `h_kv == h`, narrows `start..start + len` zero-copy.
/// - When `h_kv < h` (`groups = h / h_kv`), narrows only the covering `kv_start..kv_end` KV heads,
///   expands those via [`repeat_kv`], and narrows `(start % groups)..(start % groups + len)` so
///   arbitrary non-divisible `head_chunk_size` partitions work without upfront full `[B, H, Sk, D]`
///   materialization.
fn slice_kv_for_head_chunk(
    k: &Tensor,
    v: &Tensor,
    h: usize,
    h_kv: usize,
    start: usize,
    len: usize,
) -> Result<(Tensor, Tensor)> {
    if h_kv == h {
        return Ok((k.narrow(1, start, len)?, v.narrow(1, start, len)?));
    }
    let groups = h / h_kv;
    let kv_start = start / groups;
    let kv_end = (start + len - 1) / groups + 1;
    let kv_len = kv_end - kv_start;
    let k_cover = k.narrow(1, kv_start, kv_len)?;
    let v_cover = v.narrow(1, kv_start, kv_len)?;
    let k_exp = repeat_kv(&k_cover, groups)?;
    let v_exp = repeat_kv(&v_cover, groups)?;
    let offset = start % groups;
    if offset == 0 && len == kv_len * groups {
        Ok((k_exp, v_exp))
    } else {
        Ok((k_exp.narrow(1, offset, len)?, v_exp.narrow(1, offset, len)?))
    }
}

/// Expand grouped-query `[B, H_kv, Sk, D]` K/V operands to `[B, H_q, Sk, D]` before entering
/// materialized `q.matmul(&k_t)` paths that require equal head counts. FlashAttention and LLM
/// GQA paths handle unexpanded K/V natively and skip this helper.
fn expand_kv_bhsd_if_grouped(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> candle_core::Result<(Tensor, Tensor)> {
    let (_b, qh, _sq, _dq) = q.dims4()?;
    let (_bk, kh, _sk, _dk) = k.dims4()?;
    let (_bv, vh, _sv, _dv) = v.dims4()?;
    if kh == qh && vh == qh {
        return Ok((k.clone(), v.clone()));
    }
    if kh == 0 || vh != kh || !qh.is_multiple_of(kh) {
        candle_core::bail!(
            "attention: incompatible grouped-query head counts q_heads={qh}, k_heads={kh}, v_heads={vh}"
        );
    }
    let groups = qh / kh;
    Ok((repeat_kv(k, groups)?, repeat_kv(v, groups)?))
}

#[allow(clippy::too_many_arguments)]
fn sdpa_bhsd_impl<E>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
    softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
    budget: AttentionBudget,
    mut before_chunk: impl FnMut() -> std::result::Result<(), E>,
) -> std::result::Result<Tensor, E>
where
    E: From<candle_core::Error>,
{
    let (b, h, sq, _d) = q.dims4()?;
    let (k, v) = expand_kv_bhsd_if_grouped(q, k, v)?;
    let sk = k.dim(2)?;
    let q = q.contiguous()?;
    let k_t = k.transpose(2, 3)?.contiguous()?;
    let v = v.contiguous()?;

    let run_softmax = |scores: &Tensor| -> candle_core::Result<Tensor> {
        let probs = softmax(scores)?;
        if scores.track_op() && !probs.track_op() {
            composable_softmax(scores)
        } else {
            Ok(probs)
        }
    };

    let block = budget.query_block_rows((b * h * sk) as u64, sq as u64) as usize;
    if block >= sq {
        chunk_probe::record_chunk_count(1);
        let mut scores = (q.matmul(&k_t)? * scale)?;
        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }
        let probs = run_softmax(&scores)?;
        return Ok(probs.matmul(&v)?);
    }

    let mut blocks = Vec::new();
    let mut start = 0;
    while start < sq {
        before_chunk()?;
        let len = block.min(sq - start);
        let mut scores = (q.narrow(2, start, len)?.matmul(&k_t)? * scale)?;
        if let Some(m) = mask {
            let m = if m.dim(2)? == sq {
                m.narrow(2, start, len)?
            } else {
                m.clone()
            };
            scores = scores.broadcast_add(&m)?;
        }
        let probs = run_softmax(&scores)?;
        blocks.push(probs.matmul(&v)?);
        start += len;
    }
    chunk_probe::record_chunk_count(blocks.len());
    Ok(Tensor::cat(&blocks, 2)?)
}

#[track_caller]
fn flat_flash_operands(
    site: AttentionSite,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> candle_core::Result<Option<(FusedKernel, Tensor, Tensor, Tensor)>> {
    if q.rank() != 3 || k.rank() != 3 || v.rank() != 3 {
        record_attention_path(AttentionKernel::Budgeted(FlashRefusal::Shape));
        return Ok(None);
    }
    let (q4, k4, v4) = (flat_as_bhsd(q)?, flat_as_bhsd(k)?, flat_as_bhsd(v)?);
    Ok(take_fused(site, &q4, &k4, &v4, None).map(|kernel| (kernel, q4, k4, v4)))
}

fn sdpa_flat_impl<E>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
    budget: AttentionBudget,
    mut before_chunk: impl FnMut() -> std::result::Result<(), E>,
) -> std::result::Result<Tensor, E>
where
    E: From<candle_core::Error>,
{
    let (n, sq, _d) = q.dims3()?;
    let sk = k.dim(1)?;
    let q = q.contiguous()?;
    let k_t = k.transpose(D::Minus1, D::Minus2)?.contiguous()?;
    let v = v.contiguous()?;

    let run_softmax = |scores: &Tensor| -> candle_core::Result<Tensor> {
        let probs = softmax(scores)?;
        if scores.track_op() && !probs.track_op() {
            composable_softmax(scores)
        } else {
            Ok(probs)
        }
    };

    let block = budget.query_block_rows((n * sk) as u64, sq as u64) as usize;
    if block >= sq {
        chunk_probe::record_chunk_count(1);
        let scores = (q.matmul(&k_t)? * scale)?;
        let probs = run_softmax(&scores)?;
        return Ok(probs.matmul(&v)?);
    }

    let mut blocks = Vec::new();
    let mut start = 0;
    while start < sq {
        before_chunk()?;
        let len = block.min(sq - start);
        let scores = (q.narrow(1, start, len)?.matmul(&k_t)? * scale)?;
        let probs = run_softmax(&scores)?;
        blocks.push(probs.matmul(&v)?);
        start += len;
    }
    chunk_probe::record_chunk_count(blocks.len());
    Ok(Tensor::cat(&blocks, 1)?)
}

#[cfg(test)]
mod gqa_fallback_tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn causal_tile_uses_absolute_query_and_key_origins() -> Result<()> {
        // Crossing the key-tile boundary after a prefixed prefill. This
        // checks mask construction only, without running attention.
        let mask = causal_mask_tile(255, 256, 3, 3, &Device::Cpu)?;
        assert_eq!(
            mask.flatten_all()?.to_vec1::<f32>()?,
            [MASK_NEG, MASK_NEG, MASK_NEG, 0., MASK_NEG, MASK_NEG, 0., 0., MASK_NEG]
        );
        Ok(())
    }

    /// The mask that the device builds has the bits of the host's, on every side of the diagonal
    /// and of the window's edge.
    #[test]
    fn device_masks_repeat_the_host_masks() -> Result<()> {
        let dev = &Device::Cpu;
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            assert_eq!((t.dims4()?.0, t.dims4()?.1, t.dtype()), (1, 1, DType::F32));
            let values = t.flatten_all()?.to_vec1::<f32>()?;
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        for (query, key, queries, keys) in
            [(255, 256, 3, 3), (4, 0, 3, 7), (0, 0, 5, 5), (9, 2, 2, 4)]
        {
            assert_eq!(
                bits(&causal_band((query, queries), (key, keys), None, dev)?)?,
                bits(&causal_mask_tile(query, key, queries, keys, dev)?)?,
                "{queries} queries from {query}, {keys} keys from {key}"
            );
        }
        for (start, queries, total, keys) in [(0, 4, 4, 9), (2, 3, 6, 11), (0, 5, 5, 5)] {
            for window in [1, 3, 8, 20] {
                let first = keys - total + start;
                assert_eq!(
                    bits(&causal_band(
                        (first, queries),
                        (0, keys),
                        Some(window),
                        dev
                    )?)?,
                    bits(&sliding_causal_mask_chunk(
                        start,
                        queries,
                        total,
                        keys,
                        window as i32,
                        DType::F32,
                        dev
                    )?)?,
                    "{queries} of {total} queries, {keys} keys, window {window}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn attend_dense_cpu_fallback_handles_grouped_kv_heads() {
        let dev = Device::Cpu;
        let q = Tensor::from_vec(
            (0..(4 * 3 * 8))
                .map(|i| ((i * 7 % 29) as f32 - 14.0) / 16.0)
                .collect::<Vec<_>>(),
            (1, 4, 3, 8),
            &dev,
        )
        .unwrap();
        let k = Tensor::from_vec(
            (0..(2 * 3 * 8))
                .map(|i| ((i * 11 % 31) as f32 - 15.0) / 16.0)
                .collect::<Vec<_>>(),
            (1, 2, 3, 8),
            &dev,
        )
        .unwrap();
        let v = Tensor::from_vec(
            (0..(2 * 3 * 8))
                .map(|i| ((i * 13 % 37) as f32 - 18.0) / 16.0)
                .collect::<Vec<_>>(),
            (1, 2, 3, 8),
            &dev,
        )
        .unwrap();

        let grouped = AttentionOp::attend(AttnInputs::new(&q, &k, &v), AttnPolicy::dense())
            .expect("GQA dense CPU fallback must succeed");
        assert_eq!(grouped.dims(), &[1, 4, 3, 8]);

        let k_exp = repeat_kv(&k, 2).unwrap();
        let v_exp = repeat_kv(&v, 2).unwrap();
        let expanded =
            AttentionOp::attend(AttnInputs::new(&q, &k_exp, &v_exp), AttnPolicy::dense()).unwrap();
        let max_diff = (grouped - expanded)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(max_diff, 0.0, "GQA CPU fallback must match expanded K/V");

        // Incompatible head count (4 % 3 != 0) must return a clear error.
        let bad_k = Tensor::zeros((1, 3, 3, 8), DType::F32, &dev).unwrap();
        let bad_v = Tensor::zeros((1, 3, 3, 8), DType::F32, &dev).unwrap();
        assert!(
            AttentionOp::attend(AttnInputs::new(&q, &bad_k, &bad_v), AttnPolicy::dense()).is_err()
        );
    }

    #[test]
    fn attend_sparse_routes_veda_hit_and_materialized_f32_scores_fallback() {
        let dev = Device::Cpu;
        let q = Tensor::from_vec(
            (0..(2 * 4 * 8))
                .map(|i| ((i * 5 % 19) as f32 - 9.0) / 10.0)
                .collect::<Vec<_>>(),
            (1, 2, 4, 8),
            &dev,
        )
        .unwrap();
        let k = q.clone();
        let v = Tensor::ones((1, 2, 4, 8), DType::F32, &dev).unwrap();
        let scale = 1.0 / (8.0f64).sqrt();

        // 1. Sparse hit returns sparse_fn's output directly.
        let sentinel = Tensor::full(3.5f32, (1, 2, 4, 8), &dev).unwrap();
        let hit_policy = AttnPolicy::dense()
            .with_sparse(AttnSparseMode::Veda)
            .with_kernel(AttnKernelPreference::MaterializedF32Scores);
        let hit = AttentionOp::attend_sparse(
            &q,
            &k,
            &v,
            scale,
            None,
            hit_policy,
            candle_nn::ops::softmax_last_dim,
            |_q, _k, _v, _s| Ok(Some(sentinel.clone())),
        )
        .unwrap();
        let hit_diff = (hit - sentinel)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(hit_diff, 0.0);

        // 2. Sparse miss (`Ok(None)`) falls back through MaterializedF32Scores (`SW-7091`).
        let fallback = AttentionOp::attend_sparse(
            &q,
            &k,
            &v,
            scale,
            None,
            hit_policy,
            candle_nn::ops::softmax_last_dim,
            |_q, _k, _v, _s| Ok(None),
        )
        .unwrap();
        assert_eq!(fallback.dtype(), DType::F32);
        assert_eq!(fallback.dims(), &[1, 2, 4, 8]);
        let direct =
            AttentionOp::attend_bhsd_f32_scores(&q, &k, &v, scale, AttentionPlan::UNBOUNDED, None)
                .unwrap();
        let diff = (fallback - direct)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff, 0.0);
    }

    #[test]
    fn attend_sparse_preserves_forced_materialized_f32_scores_refusal() {
        let dev = Device::Cpu;
        let q = Tensor::from_vec(
            (0..(2 * 4 * 8))
                .map(|i| ((i * 5 % 19) as f32 - 9.0) / 10.0)
                .collect::<Vec<_>>(),
            (1, 2, 4, 8),
            &dev,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let k = q.clone();
        let v = Tensor::ones((1, 2, 4, 8), DType::F16, &dev).unwrap();
        let scale = 1.0 / (8.0f64).sqrt();

        // Explicit `MaterializedF32Scores` must record `FlashRefusal::Materialized`, never
        // `NotCuda` or `NotCompiled`, even on half-dtype CPU tensors.
        let before = attention_path_counts();
        let forced = AttentionOp::attend_sparse(
            &q,
            &k,
            &v,
            scale,
            None,
            AttnPolicy::dense().with_kernel(AttnKernelPreference::MaterializedF32Scores),
            candle_nn::ops::softmax_last_dim,
            |_q, _k, _v, _s| Ok(None),
        )
        .unwrap();
        let forced_delta = attention_path_counts().since(&before);
        assert_eq!(forced.dtype(), DType::F16);
        assert_eq!(forced_delta.materialized, 1, "{forced_delta:?}");
        assert_eq!(
            (forced_delta.not_cuda, forced_delta.not_compiled),
            (0, 0),
            "{forced_delta:?}"
        );

        // Auto-routed `AutoF32Scores` preserves the router's actual refusal (`NotCompiled` on
        // non-flash builds, `NotCuda` on flash-compiled CPU builds) rather than `Materialized`.
        let before = attention_path_counts();
        let auto = AttentionOp::attend_sparse(
            &q,
            &k,
            &v,
            scale,
            None,
            AttnPolicy::dense().with_kernel(AttnKernelPreference::AutoF32Scores),
            candle_nn::ops::softmax_last_dim,
            |_q, _k, _v, _s| Ok(None),
        )
        .unwrap();
        let auto_delta = attention_path_counts().since(&before);
        assert_eq!(auto.dtype(), DType::F16);
        assert_eq!(auto_delta.materialized, 0, "{auto_delta:?}");
        let expected_refusal = if FLASH_ATTN_COMPILED {
            auto_delta.not_cuda
        } else {
            auto_delta.not_compiled
        };
        assert_eq!(expected_refusal, 1, "{auto_delta:?}");
    }

    #[test]
    fn head_chunked_r3_policy_matches_dense_and_respects_ap3_inertness() {
        let dev = Device::Cpu;
        let data: Vec<f32> = (0..(8 * 12 * 16))
            .map(|i| (((i * 7) % 23) as f32 - 11.0) / 13.0)
            .collect();
        let q = Tensor::from_vec(data.clone(), (1, 8, 12, 16), &dev).unwrap();
        let k = Tensor::from_vec(
            data.iter().map(|v| v * 0.75 + 0.1).collect(),
            (1, 8, 12, 16),
            &dev,
        )
        .unwrap();
        let v = Tensor::from_vec(
            data.iter().map(|v| v * -0.5 + 0.25).collect(),
            (1, 8, 12, 16),
            &dev,
        )
        .unwrap();

        chunk_probe::reset();
        let dense = AttentionOp::attend(AttnInputs::new(&q, &k, &v), AttnPolicy::dense()).unwrap();
        assert_eq!(chunk_probe::last_chunk_count(), 1);
        assert_eq!(chunk_probe::last_head_chunk_count(), 0);

        chunk_probe::reset();
        let chunked = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense().with_head_chunked_r3(2),
        )
        .unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 4);

        let max_diff = (dense - chunked)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff <= 1e-5,
            "head-chunked Candle AttentionOp must preserve equivalence (max_diff={max_diff})"
        );

        // Cooperative cancellation between head chunks fails closed with CandleError::Canceled.
        let cancel = gen_core::CancelFlag::new();
        cancel.cancel();
        let cancelled = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense()
                .with_head_chunked_r3(2)
                .with_cancel(&cancel),
        );
        assert!(matches!(cancelled, Err(CandleError::Canceled)));
    }

    #[test]
    fn head_chunked_gqa_non_divisible_and_masks_match_dense() {
        let dev = Device::Cpu;
        let (b, h, h_kv, sq, sk, d) = (1usize, 8usize, 2usize, 10usize, 12usize, 16usize);
        let q = Tensor::from_vec(
            (0..(b * h * sq * d))
                .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) / 15.0)
                .collect::<Vec<_>>(),
            (b, h, sq, d),
            &dev,
        )
        .unwrap();
        let k = Tensor::from_vec(
            (0..(b * h_kv * sk * d))
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) / 16.0)
                .collect::<Vec<_>>(),
            (b, h_kv, sk, d),
            &dev,
        )
        .unwrap();
        let v = Tensor::from_vec(
            (0..(b * h_kv * sk * d))
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) / 17.0)
                .collect::<Vec<_>>(),
            (b, h_kv, sk, d),
            &dev,
        )
        .unwrap();

        let max_abs_diff = |a: &Tensor, c: &Tensor| -> f32 {
            (a - c)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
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
        let per_head_mask = Tensor::from_vec(
            (0..(b * h * sq * sk))
                .map(|i| {
                    if (i * 5 + 1) % 7 == 0 {
                        -1e4
                    } else {
                        ((i % 9) as f32 - 4.0) * 0.05
                    }
                })
                .collect::<Vec<_>>(),
            (b, h, sq, sk),
            &dev,
        )
        .unwrap();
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
        let broadcast_mask = Tensor::from_vec(
            (0..(b * sq * sk))
                .map(|i| {
                    if (i * 3 + 2) % 5 == 0 {
                        -1e4
                    } else {
                        ((i % 7) as f32 - 3.0) * 0.05
                    }
                })
                .collect::<Vec<_>>(),
            (b, 1, sq, sk),
            &dev,
        )
        .unwrap();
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

        // 4. Invalid GQA head counts fail closed (H=8, H_kv=3).
        let bad_k = Tensor::zeros((b, 3, sk, d), DType::F32, &dev).unwrap();
        let bad_v = Tensor::zeros((b, 3, sk, d), DType::F32, &dev).unwrap();
        assert!(AttentionOp::attend(
            AttnInputs::new(&q, &bad_k, &bad_v),
            AttnPolicy::dense().with_head_chunked_r3(3),
        )
        .is_err());
    }

    #[test]
    fn implicit_causal_and_sliding_masks_honor_priced_head_cap() {
        use gen_core::attention::{
            price_head_chunked_r3_attention, price_r3_attention, R3AttentionShape,
        };
        let dev = Device::Cpu;
        let (b, h, sq, sk, d) = (1usize, 8usize, 4usize, 7usize, 16usize);
        let make = |shape: (usize, usize, usize, usize), multiplier: usize| {
            let (b, h, s, d) = shape;
            Tensor::from_vec(
                (0..b * h * s * d)
                    .map(|i| (((i * multiplier) % 29) as f32 - 14.0) / 13.0)
                    .collect::<Vec<_>>(),
                shape,
                &dev,
            )
            .unwrap()
        };
        let q = make((b, h, sq, d), 7);
        let k = make((b, h, sk, d), 11);
        let v = make((b, h, sk, d), 13);
        let additive = make((b, h, sq, sk), 5);
        let shape = R3AttentionShape {
            batch: b as u64,
            heads: h as u64,
            q_len: sq as u64,
            k_len: sk as u64,
            head_dim: d as u64,
            element_bytes: 4,
        };
        for kernel in [
            AttnKernelPreference::Materialized,
            AttnKernelPreference::Auto,
        ] {
            let base = AttnPolicy::dense().with_kernel(kernel);
            let capped = base.with_head_chunked_r3(3);
            let pricing = price_head_chunked_r3_attention(shape, Some(3), base, None, 0).unwrap();
            let direct = price_r3_attention(shape, capped, None, 0).unwrap();
            assert_eq!(pricing.active_heads, 3);
            assert_eq!(pricing.active_query_rows, sq as u64);
            assert_eq!(pricing.num_chunks, 3);
            assert_eq!(pricing.active_score_elements, direct.active_score_elements);
            for mask in [
                AttnMask::Causal,
                AttnMask::SlidingCausal { window: 3 },
                AttnMask::AdditiveSliding {
                    additive: &additive,
                    window: 3,
                },
            ] {
                let inputs = AttnInputs::new(&q, &k, &v).with_mask(mask);
                let dense = AttentionOp::attend(inputs, base).unwrap();
                chunk_probe::reset();
                let chunked = AttentionOp::attend(inputs, capped).unwrap();
                assert_eq!(
                    chunk_probe::last_head_chunk_count() as u64,
                    pricing.num_chunks,
                    "{mask:?} {kernel:?}"
                );
                let diff = (&dense - &chunked)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .max(0)
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert!(diff <= 1e-5, "{mask:?} {kernel:?} changed output by {diff}");
            }
        }
    }

    #[test]
    fn bf16_rounded_eager_pricing_agrees_with_unchunked_dispatch() {
        let dev = Device::Cpu;
        let (b, h, sq, sk, d) = (1usize, 8usize, 10usize, 12usize, 16usize);
        let q = Tensor::from_vec(
            (0..(b * h * sq * d))
                .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) / 13.0)
                .collect::<Vec<_>>(),
            (b, h, sq, d),
            &dev,
        )
        .unwrap();
        let k = Tensor::from_vec(
            (0..(b * h * sk * d))
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) / 14.0)
                .collect::<Vec<_>>(),
            (b, h, sk, d),
            &dev,
        )
        .unwrap();
        let v = Tensor::from_vec(
            (0..(b * h * sk * d))
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) / 17.0)
                .collect::<Vec<_>>(),
            (b, h, sk, d),
            &dev,
        )
        .unwrap();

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
        chunk_probe::reset();
        let requested_chunked =
            AttentionOp::attend(AttnInputs::new(&q, &k, &v), bf16_head_cap).unwrap();
        assert_eq!(chunk_probe::last_head_chunk_count(), 0);
        let diff = (&dense - &requested_chunked)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff, 0.0);
    }
}

#[cfg(test)]
mod metal_sdpa_mask_tests {
    use super::*;
    use candle_core::Device;

    /// A NAG branch or a head chunk hands the Metal arm a mask view that starts past the buffer's
    /// first element, or one whose keys are strided; the kernel can read neither.
    #[test]
    fn metal_sdpa_mask_copies_views_the_kernel_cannot_read() {
        let packed = Tensor::arange(0f32, 24., &Device::Cpu)
            .unwrap()
            .reshape((1, 1, 2, 12))
            .unwrap();
        let offset = packed.narrow(3, 5, 7).unwrap();
        let strided = packed
            .transpose(2, 3)
            .unwrap()
            .contiguous()
            .unwrap()
            .transpose(2, 3)
            .unwrap();
        for (case, view) in [("offset", offset), ("strided keys", strided)] {
            let (rows, keys) = (view.dim(2).unwrap(), view.dim(3).unwrap());
            let mask = metal_sdpa_mask(&view, DType::F32, (1, 3, rows, keys)).unwrap();
            assert_eq!(mask.layout().start_offset(), 0, "{case}");
            assert_eq!(mask.stride()[3], 1, "{case}");
            let expected = view.broadcast_as((1, 3, rows, keys)).unwrap();
            assert_eq!(
                mask.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                "{case}"
            );
        }
    }
}

#[cfg(test)]
mod pag_rows_tests {
    use super::*;
    use candle_core::Device;
    use gen_core::runtime::CancelFlag;
    use std::cell::RefCell;

    /// `[B, H, rows, D]` with every element distinct per `offset`.
    fn rows(batch: usize, rows: usize, offset: f32) -> Tensor {
        let n = batch * 2 * rows * 4;
        Tensor::from_vec(
            (0..n).map(|i| offset + i as f32).collect::<Vec<_>>(),
            (batch, 2, rows, 4),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    /// What a fake kernel saw: query rows, key rows and the mask's query rows (if any).
    type Seen = RefCell<Vec<(usize, usize, Option<usize>)>>;

    /// The shared row partition with a fake kernel that returns its query rows `+ 1000`: no
    /// attention runs, so every output row names where it came from.
    fn run(
        q: &Tensor,
        kv: &Tensor,
        mask: Option<&Tensor>,
        perturbation: AttnPerturbation,
        seen: &Seen,
    ) -> Result<Tensor> {
        let inputs =
            AttnInputs::new(q, kv, kv).with_mask(mask.map_or(AttnMask::None, AttnMask::Additive));
        AttentionOp::attend_with_kernel(
            inputs,
            AttnPolicy::dense().with_perturbation(perturbation),
            |rows| {
                seen.borrow_mut().push((
                    rows.q.dim(2)?,
                    rows.k.dim(2)?,
                    rows.mask.as_additive().map(|m| m.dim(2).unwrap()),
                ));
                Ok((rows.q + 1000.0)?)
            },
        )
    }

    #[test]
    fn attend_with_kernel_partitions_rows_and_splices_values_without_attention() {
        let q = rows(2, 7, 0.0);
        let kv = rows(2, 12, 5000.0);
        let seen = Seen::default();
        let marked =
            |t: &Tensor, start, len| flat(&(t.narrow(2, start, len).unwrap() + 1000.0).unwrap());
        let value = |start, len| flat(&kv.narrow(2, start, len).unwrap());

        // Inner span: attended rows on both sides, each part one kernel call over every key.
        let kv7 = kv.narrow(2, 0, 7).unwrap();
        let out = run(
            &q,
            &kv7,
            None,
            AttnPerturbation::PagSpan(PagSpan::new(2, 3, 2)),
            &seen,
        )
        .unwrap();
        assert_eq!(out.dims(), [2, 2, 7, 4]);
        assert_eq!(flat(&out.narrow(2, 0, 2).unwrap()), marked(&q, 0, 2));
        assert_eq!(
            flat(&out.narrow(2, 2, 3).unwrap()),
            flat(&kv7.narrow(2, 2, 3).unwrap())
        );
        assert_eq!(flat(&out.narrow(2, 5, 2).unwrap()), marked(&q, 5, 2));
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
        assert_eq!(
            flat(&out.narrow(2, 0, 4).unwrap()),
            flat(&kv7.narrow(2, 0, 4).unwrap())
        );
        assert_eq!(flat(&out.narrow(2, 4, 3).unwrap()), marked(&q, 4, 3));
        assert_eq!(seen.take(), [(3, 7, None)]);

        // Key-only rows: queries [text 3, video 4] over keys [text 3, reference 5, video 4]; the
        // perturbed video rows take the values past the reference rows, and a per-query mask is
        // narrowed to the attended queries while a broadcast one is passed whole.
        let span = AttnPerturbation::PagSpan(PagSpan::new(3, 4, 8));
        let per_query = Tensor::zeros((2, 1, 7, 12), DType::F32, &Device::Cpu).unwrap();
        let broadcast = Tensor::zeros((2, 1, 1, 12), DType::F32, &Device::Cpu).unwrap();
        for (mask, mask_rows) in [
            (None, None),
            (Some(&per_query), Some(3)),
            (Some(&broadcast), Some(1)),
        ] {
            let out = run(&q, &kv, mask, span, &seen).unwrap();
            assert_eq!(out.dims(), [2, 2, 7, 4]);
            assert_eq!(flat(&out.narrow(2, 0, 3).unwrap()), marked(&q, 0, 3));
            assert_eq!(flat(&out.narrow(2, 3, 4).unwrap()), value(8, 4));
            assert_eq!(seen.take(), [(3, 12, mask_rows)]);
        }

        // PagPrefix keeps its contract, including a pre-sliced q and a mask over every row.
        let prefix = AttnPerturbation::PagPrefix { prefix_len: 3 };
        let full_mask = Tensor::zeros((2, 1, 12, 12), DType::F32, &Device::Cpu).unwrap();
        let q3 = q.narrow(2, 0, 3).unwrap();
        for (query, mask, mask_rows) in [
            (&rows(2, 12, 0.0), None, None),
            (&q3, Some(&full_mask), Some(3)),
        ] {
            let out = run(query, &kv, mask, prefix, &seen).unwrap();
            assert_eq!(out.dims(), [2, 2, 12, 4]);
            assert_eq!(flat(&out.narrow(2, 0, 3).unwrap()), marked(query, 0, 3));
            assert_eq!(flat(&out.narrow(2, 3, 9).unwrap()), value(3, 9));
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
        assert_eq!(flat(&out), flat(&kv7));
        let out = run(
            &q3,
            &kv,
            None,
            AttnPerturbation::PagPrefix { prefix_len: 0 },
            &seen,
        )
        .unwrap();
        assert_eq!(flat(&out), flat(&kv));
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
        assert!(matches!(canceled, Err(CandleError::Canceled)));

        // No perturbed row: one kernel call over the untouched inputs.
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
            let out = run(
                &query,
                &kv,
                Some(&per_query.narrow(2, 0, 1).unwrap()),
                perturbation,
                &seen,
            )
            .unwrap();
            assert_eq!(flat(&out), marked(&query, 0, query.dim(2).unwrap()));
            assert_eq!(seen.take(), [(query.dim(2).unwrap(), 12, Some(1))]);
        }

        // STG returns V whole.
        let out = run(&q, &kv, None, AttnPerturbation::StgBypass, &seen).unwrap();
        assert_eq!(flat(&out), flat(&kv));
        assert!(seen.take().is_empty());
    }

    /// `[2, 1, n, 9]` additive mask whose row `r` is `r * 10_000` in every column.
    fn row_mask(n: usize) -> Tensor {
        let values = (0..2 * n * 9).map(|i| ((i / 9) % n) as f32 * 10_000.0);
        Tensor::from_vec(values.collect::<Vec<_>>(), (2, 1, n, 9), &Device::Cpu).unwrap()
    }

    /// A span without its queries (a caller that never projects the perturbed rows' `Q`): queries
    /// `[text 3, reference 2]` over keys `[text 3, target 4, reference 2]` give the output rows
    /// `[text, target values, reference]`, and a per-query operand is cut by `q` row when it has
    /// `q`'s rows and by output row when it has every output row.
    #[test]
    fn attend_with_kernel_takes_a_span_without_its_queries() {
        let q = rows(2, 5, 0.0);
        let kv = rows(2, 9, 5000.0);
        let seen = Seen::default();
        let span = AttnPerturbation::PagSpan(PagSpan::new(3, 4, 3).without_span_queries());
        // The fake kernel returns its query rows `+ 1000`, plus its mask rows' first column.
        let kernel = |rows: AttnInputs<'_>| -> Result<Tensor> {
            seen.borrow_mut().push((
                rows.q.dim(2)?,
                rows.k.dim(2)?,
                rows.mask.as_additive().map(|m| m.dim(2).unwrap()),
            ));
            let out = (rows.q + 1000.0)?;
            Ok(match rows.mask.as_additive() {
                Some(mask) => out.broadcast_add(&mask.narrow(3, 0, 1)?)?,
                None => out,
            })
        };
        // `q` rows `start..start + len` marked like the kernel, with mask rows `mask_start..`.
        let marked = |start: usize, len: usize, mask_start: Option<usize>| {
            let rows = (q.narrow(2, start, len).unwrap() + 1000.0).unwrap();
            flat(&match mask_start {
                Some(m) => rows
                    .broadcast_add(
                        &row_mask(m + len)
                            .narrow(2, m, len)
                            .unwrap()
                            .narrow(3, 0, 1)
                            .unwrap(),
                    )
                    .unwrap(),
                None => rows,
            })
        };
        for (mask, before, after) in [
            (None, None, None),
            (Some(row_mask(5)), Some(0), Some(3)),
            (Some(row_mask(9)), Some(0), Some(7)),
        ] {
            let inputs = AttnInputs::new(&q, &kv, &kv)
                .with_mask(mask.as_ref().map_or(AttnMask::None, AttnMask::Additive));
            let out = AttentionOp::attend_with_kernel(
                inputs,
                AttnPolicy::dense().with_perturbation(span),
                kernel,
            )
            .unwrap();
            assert_eq!(out.dims(), [2, 2, 9, 4]);
            assert_eq!(flat(&out.narrow(2, 0, 3).unwrap()), marked(0, 3, before));
            assert_eq!(
                flat(&out.narrow(2, 3, 4).unwrap()),
                flat(&kv.narrow(2, 3, 4).unwrap())
            );
            assert_eq!(flat(&out.narrow(2, 7, 2).unwrap()), marked(3, 2, after));
            let mask_rows = mask.as_ref().map(|_| 3);
            assert_eq!(
                seen.take(),
                [(3, 9, mask_rows), (2, 9, mask_rows.map(|_| 2))]
            );
        }

        // Without rows after it, the span is the pre-sliced trailing PagPrefix.
        let q3 = q.narrow(2, 0, 3).unwrap();
        let kv7 = kv.narrow(2, 0, 7).unwrap();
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
        assert_eq!(flat(&prefix), flat(&spanned));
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
        let kv = rows(1, 5, 100.0).to_dtype(DType::BF16).unwrap();
        // A family kernel whose output dtype differs from V (FP32 accumulation): the spliced value
        // rows follow the attended rows' dtype.
        let out = AttentionOp::attend_with_kernel(
            AttnInputs::new(&q, &kv, &kv),
            AttnPolicy::dense().with_perturbation(AttnPerturbation::PagSpan(PagSpan::leading(2))),
            |rows| Ok(rows.q.clone()),
        )
        .unwrap();
        assert_eq!(out.dtype(), DType::F32);
        assert_eq!(
            flat(&out.narrow(2, 0, 2).unwrap()),
            flat(&kv.narrow(2, 0, 2).unwrap())
        );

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
            assert!(matches!(err, CandleError::Unsupported(_)), "{err}");
        }
        // Rows are axis 2 of `[B, H, S, D]`: a rank-3 `[N, S, D]` call (axis 2 is the head dim) is
        // refused, including a prefix equal to the head dim that would otherwise attend every row.
        let flat_q = q.squeeze(0).unwrap();
        for perturbation in [
            AttnPerturbation::PagPrefix {
                prefix_len: flat_q.dim(2).unwrap(),
            },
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
    #[allow(clippy::too_many_arguments)]
    fn retired_attend_bhsd_pag(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        prefix_len: usize,
        mask: Option<&Tensor>,
        softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let (_, _, seq, _) = v.dims4()?;
        match validate_pag_prefix(seq, prefix_len)? {
            PagPrefixPlan::BypassAll => {
                if plan.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                Ok(v.clone())
            }
            PagPrefixPlan::AttendAll => {
                AttentionOp::attend_bhsd(q, k, v, scale, mask, softmax, plan)
            }
            PagPrefixPlan::Split {
                prefix_len,
                suffix_len,
            } => {
                let (_, _, q_seq, _) = q.dims4()?;
                let q_prefix = if q_seq == seq {
                    q.narrow(2, 0, prefix_len)?
                } else if q_seq == prefix_len {
                    q.clone()
                } else {
                    return Err(CandleError::Msg(format!(
                        "attend_bhsd_pag: q query len {q_seq} must equal seq {seq} or prefix_len {prefix_len}"
                    )));
                };
                let prefix_mask = match mask {
                    Some(m) if m.rank() >= 2 && m.dim(m.rank() - 2)? == seq => {
                        Some(m.narrow(m.rank() - 2, 0, prefix_len)?)
                    }
                    other => other.cloned(),
                };
                let out_prefix = AttentionOp::attend_bhsd(
                    &q_prefix,
                    k,
                    v,
                    scale,
                    prefix_mask.as_ref(),
                    softmax,
                    plan,
                )?;
                let v_suffix = v.narrow(2, prefix_len, suffix_len)?;
                Ok(Tensor::cat(&[&out_prefix, &v_suffix], 2)?)
            }
        }
    }

    /// `PagPrefix` through [`AttentionOp::attend`] and [`AttentionOp::attend_bhsd_pag`] is
    /// bit-identical to the retired private split: every prefix end, full and pre-sliced `q`, no,
    /// per-query and broadcast masks, unbounded and query-chunked, in F32 and F64.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_rows_are_bit_identical_to_the_retired_pag_prefix_split() {
        let seq = 9;
        // The head-dim default, exact in f64 (an explicit `AttnScale` is an f32).
        let scale = effective_scale_f64(8, AttnScale::Default);
        for dtype in [DType::F32, DType::F64] {
            let make = |rows: usize, offset: usize| {
                let values: Vec<f32> = (0..2 * 3 * rows * 8)
                    .map(|i| (((i * 7 + offset) % 29) as f32 - 14.0) / 16.0)
                    .collect();
                Tensor::from_vec(values, (2, 3, rows, 8), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let (q, k, v) = (make(seq, 1), make(seq, 5), make(seq, 11));
            let per_query = (make(seq, 3)
                .narrow(1, 0, 1)
                .unwrap()
                .narrow(3, 0, 8)
                .unwrap()
                .pad_with_zeros(3, 0, 1)
                .unwrap()
                * 0.5)
                .unwrap();
            let broadcast = per_query.narrow(2, 0, 1).unwrap();
            for budget in [
                AttentionPlan::UNBOUNDED,
                AttentionPlan::budgeted(attention_budget_from_usize(2 * 3 * seq * 2)),
            ] {
                for prefix_len in [0, 4, seq] {
                    for pre_sliced in [false, true] {
                        let query = if pre_sliced {
                            q.narrow(2, 0, prefix_len).unwrap()
                        } else {
                            q.clone()
                        };
                        for mask in [None, Some(&per_query), Some(&broadcast)] {
                            let mask_dims = mask.map(Tensor::dims);
                            let case = format!(
                                "{dtype:?} {budget:?} prefix {prefix_len} pre-sliced \
                                 {pre_sliced} mask {mask_dims:?}"
                            );
                            let retired = retired_attend_bhsd_pag(
                                &query,
                                &k,
                                &v,
                                scale,
                                prefix_len,
                                mask,
                                softmax_last_dim,
                                budget,
                            );
                            let shared = __model_proof_output!(AttentionOp::attend_bhsd_pag(
                                &query,
                                &k,
                                &v,
                                scale,
                                prefix_len,
                                mask,
                                softmax_last_dim,
                                budget,
                            ));
                            let through_attend = __model_proof_output!(AttentionOp::attend(
                                AttnInputs::new(&query, &k, &v)
                                    .with_mask(mask.map_or(AttnMask::None, AttnMask::Additive)),
                                AttnPolicy::dense()
                                    .with_plan(budget)
                                    .with_perturbation(AttnPerturbation::PagPrefix { prefix_len }),
                            ));
                            match retired {
                                Ok(retired) => {
                                    let bits = |t: &Tensor| -> Vec<u64> {
                                        t.to_dtype(DType::F64)
                                            .unwrap()
                                            .flatten_all()
                                            .unwrap()
                                            .to_vec1::<f64>()
                                            .unwrap()
                                            .into_iter()
                                            .map(f64::to_bits)
                                            .collect()
                                    };
                                    for shared in [shared.unwrap(), through_attend.unwrap()] {
                                        assert_eq!(retired.dims(), shared.dims(), "{case}");
                                        assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                                        assert_eq!(bits(&retired), bits(&shared), "{case}");
                                    }
                                }
                                Err(_) => {
                                    assert!(shared.is_err(), "{case}");
                                    assert!(through_attend.is_err(), "{case}");
                                }
                            }
                        }
                    }
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED attention::pag_rows_tests::shared_pag_rows_are_bit_identical_to_the_retired_pag_prefix_split"
        );
    }
}
