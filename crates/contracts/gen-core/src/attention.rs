//! Backend-neutral, tensor-free attention policy contracts (`SW-6986` / `BACK-2` / `BACK-4`).
//!
//! Every attention operation across `mlx-layers` and `candle-layers` routes through one backend
//! `AttentionOp` governed by the pure contracts here:
//!
//! - [`AttnChunkAxis`] — how a bounded call splits its score domain (`QueryRows`, `Heads`,
//!   `HeadsRecomputed`).
//! - [`AttnMaskMode`] — mask semantics (`None`, `Causal`, `Additive`, `PerQueryAdditive`,
//!   `SlidingCausal`, `BlockDiagonal`).
//! - [`AttnSparseMode`] — dense vs structured sparse dispatch (`Dense`, `Veda`, `SolAttn`).
//! - [`AttnPerturbation`] — guidance perturbations (`None`, `PagPrefix`, `PagSpan`,
//!   `StgBypass`).
//! - [`AttnScale`] — default `head_dim^(-0.5)`, explicit scalar, or unscaled (`1.0`).
//! - [`AttnKernelPreference`] — backend kernel selection policy (`Auto`, `FusedOnly`,
//!   `Materialized`, `MaterializedF32Scores`, `Bf16RoundedEager`, `EagerPreciseF32`,
//!   `Differentiable`).
//! - [`AttnPolicy`] — `Copy` policy descriptor combining [`AttentionPlan`], chunking, masking,
//!   perturbation, sparsity, kernel preference, scale, softcap, and the i32 overflow guard.
//! - Pure host-side planning helpers: [`effective_scale`], [`effective_scale_f64`],
//!   [`validate_pag_prefix`], [`plan_pag_rows`], [`i32_safe_query_chunk_rows`], and
//!   [`key_prefix_plan`].

pub use crate::attention_budget::{
    AttentionBudget, AttentionPlan, HeadChunkPlan, CONSTRAINED_ATTN_SCORES_BUDGET,
    VIDEO_ATTENTION_SCORE_ELEMENTS,
};
use crate::error::{Error, Result};
use crate::runtime::CancelFlag;

/// Which axis a bounded attention call splits when its score budget forces a split.
///
/// The axes share a score budget ([`AttentionBudget`]) but carry different numerical and memory
/// contracts:
///
/// - [`QueryRows`](Self::QueryRows) narrows query rows; each chunk attends all `H` heads over the
///   complete keys/values. Because the GEMM `M` dimension changes, results agree to floating-point
///   reduction tolerance rather than bit identity.
/// - [`Heads`](Self::Heads) splits complete heads first and falls back to query rows inside a head
///   chunk only when a single head still exceeds the budget. While the budget admits at least one
///   whole head, `M` is untouched and reconstruction is bit-exact on MLX.
/// - [`HeadsRecomputed`](Self::HeadsRecomputed) splits complete heads under activation
///   checkpointing so backward recomputes per-chunk attention scores instead of retaining the full
///   `[B, H, Sq, Sk]` score domain (training axis, SW-7097).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AttnChunkAxis {
    /// Split query rows. Every chunk sees all `H` heads and the complete k/v.
    #[default]
    QueryRows,
    /// Split complete heads first, falling back to query rows inside a head chunk only when one
    /// head still exceeds the budget.
    Heads,
    /// [`Heads`](Self::Heads) with per-chunk activation checkpointing/recomputation in backward.
    HeadsRecomputed,
}

/// Masking semantics for an attention call (tensor-free metadata mirror of backend masks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttnMaskMode {
    /// No mask (fully bidirectional).
    #[default]
    None,
    /// Implicit bottom-right-aligned causal mask (`offset = k_len - q_len`).
    Causal,
    /// Broadcast additive mask (e.g., `[B, 1, 1, Sk]`).
    Additive,
    /// Per-query additive mask (e.g., `[B, 1 | H, Sq, Sk]`), narrowed along query chunks.
    PerQueryAdditive,
    /// Sliding-window causal mask limited to the `window` most recent keys (inclusive of the query
    /// position itself).
    SlidingCausal {
        /// Number of most recent keys visible to each query (`>= 1`).
        window: usize,
    },
    /// Block-diagonal attention partitioned by cumulative sequence lengths (`cu_seqlens`).
    BlockDiagonal,
}

/// Dense vs structured sparse attention routing mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttnSparseMode {
    /// Standard dense attention.
    #[default]
    Dense,
    /// MiniMax-H3 VEDA structured sparse attention with automatic dense fallback.
    Veda,
    /// Candle Sol-Attn sparse block-routed attention.
    SolAttn,
}

/// Attention perturbation for guidance branches (PAG / STG).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttnPerturbation {
    /// Unperturbed standard attention.
    #[default]
    None,
    /// Perturbed-Attention Guidance (PAG): rows `0..prefix_len` attend normally over full `[K, V]`,
    /// while target rows `prefix_len..seq` bypass spatial self-attention directly to `V`.
    PagPrefix {
        /// Number of leading conditioning rows that keep normal attention.
        prefix_len: usize,
    },
    /// Perturbed-Attention Guidance over one contiguous span of query rows anywhere in the call
    /// (`SW-F405`): see [`PagSpan`]. [`PagPrefix`](Self::PagPrefix) is the trailing special case.
    PagSpan(PagSpan),
    /// Spatio-Temporal Guidance (STG) identity bypass: output directly returns `V`.
    StgBypass,
}

/// One contiguous span of perturbed (PAG) query rows in an attention call (`SW-F405`).
///
/// Query row `query_start + i` (`i < len`) bypasses attention and takes value row
/// `value_start + i`. Every other query row attends normally over the full `K/V`, including key
/// rows no query is issued for (an edit's reference rows, say), which is why the value rows of the
/// span may sit at a different offset than its query rows. The span may lead, sit inside, or
/// trail the query rows; [`AttnPerturbation::PagPrefix`] is
/// [`PagSpan::trailing`] over a call whose query and key rows coincide.
///
/// A caller that skips projecting `Q` on the perturbed rows (their queries are never read) passes a
/// `q` without them: [`PagSpan::without_span_queries`]. `q` then holds the attended rows only, those
/// before the span followed by those after it, as a pre-sliced [`AttnPerturbation::PagPrefix`]
/// does for its trailing case. The output still has every row, in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PagSpan {
    /// First perturbed query row.
    pub query_start: usize,
    /// Number of perturbed query rows.
    pub len: usize,
    /// Value row taken by query row `query_start`.
    pub value_start: usize,
    /// `q` omits the span's query rows (see [`PagSpan::without_span_queries`]).
    pub omits_span_queries: bool,
}

impl PagSpan {
    /// Perturb query rows `query_start..query_start + len`, which take value rows
    /// `value_start..value_start + len`.
    pub const fn new(query_start: usize, len: usize, value_start: usize) -> Self {
        Self {
            query_start,
            len,
            value_start,
            omits_span_queries: false,
        }
    }

    /// The same span over a `q` that omits its query rows: `q` holds the `query_start` attended
    /// rows before the span, then the attended rows after it. Output row `query_start + i`
    /// (`i < len`) is still value row `value_start + i`.
    pub const fn without_span_queries(mut self) -> Self {
        self.omits_span_queries = true;
        self
    }

    /// Perturb the leading `len` rows, each taking its own value row.
    pub const fn leading(len: usize) -> Self {
        Self::new(0, len, 0)
    }

    /// Perturb rows `prefix_len..seq_len`, each taking its own value row (the
    /// [`AttnPerturbation::PagPrefix`] geometry).
    pub const fn trailing(prefix_len: usize, seq_len: usize) -> Self {
        Self::new(prefix_len, seq_len.saturating_sub(prefix_len), prefix_len)
    }
}

/// Softmax score scaling specification.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AttnScale {
    /// Standard `head_dim^(-0.5)` scaling.
    #[default]
    Default,
    /// Caller-supplied explicit scale factor.
    Explicit(f32),
    /// Unscaled (`1.0`, e.g., T5 / UMT5 relative-position attention).
    Unscaled,
}

/// Backend kernel selection preference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttnKernelPreference {
    /// Backend picks its fastest eligible exact kernel (or active opt-in lossy scope on Candle).
    #[default]
    Auto,
    /// Require or prefer a fused kernel path where supported.
    FusedOnly,
    /// Force materialized score computation (skip fused kernels; preserve caller/exact softmax).
    Materialized,
    /// Materialized query-chunked path computing scores and softmax in `f32` for half-dtype
    /// operands before rounding probabilities to value dtype (MiniMax-H3 fallback parity, SW-7091).
    /// Explicitly forces materialized execution (`FlashRefusal::Materialized`).
    MaterializedF32Scores,
    /// Prefer eligible fused kernels; when auto-routing refuses fused execution on half-dtype
    /// unmasked operands, fall back to query-chunked `f32`-score attention (`SW-7091`) while
    /// preserving the router's actual refusal attribution (`NotCuda`, `NotCompiled`, etc.).
    AutoF32Scores,
    /// MOSS-Image edit parity: `f32` dot/scale/exp with `bf16`-rounded unnormalized exponentials
    /// and `f32` value numerator / normalization.
    Bf16RoundedEager,
    /// Explicit `f32`-precise eager attention (`precise = true` softmax / `f32` accumulation).
    EagerPreciseF32,
    /// Autograd/training-compatible differentiable path (never takes non-differentiable fused
    /// inference kernels).
    Differentiable,
}

/// Complete backend-neutral execution policy for one `AttentionOp` invocation.
///
/// `Copy` so it threads through transformer and decoder forward chains with zero allocation.
#[derive(Clone, Copy, Debug)]
pub struct AttnPolicy<'a> {
    /// Memory budget and cooperative cancellation plan.
    pub plan: AttentionPlan<'a>,
    /// Axis split when `plan.budget` or `head_chunk_size` forces chunking.
    pub chunk_axis: AttnChunkAxis,
    /// Optional explicit head-partition chunk cap for `HeadChunkedAttentionFeature` (`SW-7011` /
    /// `PAT-2`). `None` leaves the call byte-for-byte inert (`AP3`).
    pub head_chunk_size: Option<u32>,
    /// Declarative mask mode (paired with backend tensor mask operand where applicable).
    pub mask_mode: AttnMaskMode,
    /// Optional guidance branch perturbation (PAG / STG).
    pub perturbation: AttnPerturbation,
    /// Dense vs structured sparse dispatch mode.
    pub sparse: AttnSparseMode,
    /// Kernel family / numeric path preference.
    pub kernel: AttnKernelPreference,
    /// Score scaling policy.
    pub scale: AttnScale,
    /// Optional Gemma-2 style logit soft-cap (`c * tanh(scores / c)`).
    pub softcap: Option<f32>,
    /// Whether materialized/eager paths enforce signed 32-bit element indexing bounds.
    pub i32_guard: bool,
    /// Ask Candle for its fused Metal SDPA kernel. Honoured on a Metal device for calls the router
    /// chooses a kernel for (`Auto`, `FusedOnly`, `AutoF32Scores`, no softcap) with no mask, or with
    /// an additive one when there are more than eight query rows and no more query rows than keys;
    /// every other call, and MLX, ignores it.
    pub metal_sdpa: bool,
}

impl AttnPolicy<'static> {
    /// Default dense, unbounded, auto-kernel policy with `i32` indexing protection enabled.
    pub const fn dense() -> Self {
        Self {
            plan: AttentionPlan::UNBOUNDED,
            chunk_axis: AttnChunkAxis::QueryRows,
            head_chunk_size: None,
            mask_mode: AttnMaskMode::None,
            perturbation: AttnPerturbation::None,
            sparse: AttnSparseMode::Dense,
            kernel: AttnKernelPreference::Auto,
            scale: AttnScale::Default,
            softcap: None,
            i32_guard: true,
            metal_sdpa: false,
        }
    }
}

impl<'a> AttnPolicy<'a> {
    /// Replace the score budget while keeping any attached cancel flag.
    pub const fn with_budget(mut self, budget: AttentionBudget) -> Self {
        self.plan.budget = budget;
        self
    }

    /// Replace both the budget and cancel flag with `plan`.
    pub const fn with_plan<'b>(self, plan: AttentionPlan<'b>) -> AttnPolicy<'b> {
        AttnPolicy {
            plan,
            chunk_axis: self.chunk_axis,
            head_chunk_size: self.head_chunk_size,
            mask_mode: self.mask_mode,
            perturbation: self.perturbation,
            sparse: self.sparse,
            kernel: self.kernel,
            scale: self.scale,
            softcap: self.softcap,
            i32_guard: self.i32_guard,
            metal_sdpa: self.metal_sdpa,
        }
    }

    /// Attach a cooperative cancel flag checked at chunk boundaries.
    pub const fn with_cancel<'b>(self, cancel: &'b CancelFlag) -> AttnPolicy<'b> {
        AttnPolicy {
            plan: AttentionPlan {
                budget: self.plan.budget,
                cancel: Some(cancel),
            },
            chunk_axis: self.chunk_axis,
            head_chunk_size: self.head_chunk_size,
            mask_mode: self.mask_mode,
            perturbation: self.perturbation,
            sparse: self.sparse,
            kernel: self.kernel,
            scale: self.scale,
            softcap: self.softcap,
            i32_guard: self.i32_guard,
            metal_sdpa: self.metal_sdpa,
        }
    }

    /// Attach an optional cooperative cancel flag.
    pub const fn with_maybe_cancel<'b>(self, cancel: Option<&'b CancelFlag>) -> AttnPolicy<'b> {
        AttnPolicy {
            plan: AttentionPlan {
                budget: self.plan.budget,
                cancel,
            },
            chunk_axis: self.chunk_axis,
            head_chunk_size: self.head_chunk_size,
            mask_mode: self.mask_mode,
            perturbation: self.perturbation,
            sparse: self.sparse,
            kernel: self.kernel,
            scale: self.scale,
            softcap: self.softcap,
            i32_guard: self.i32_guard,
            metal_sdpa: self.metal_sdpa,
        }
    }

    /// Set the bounded chunking axis.
    pub const fn with_chunk_axis(mut self, chunk_axis: AttnChunkAxis) -> Self {
        self.chunk_axis = chunk_axis;
        self
    }

    /// Enable or disable the equivalent-class head-chunked R3 attention measure (`SW-7011` / `PAT-2`).
    ///
    /// - `head_chunk_size > 0`: switches [`Self::chunk_axis`] to [`AttnChunkAxis::Heads`], caps
    ///   each attention chunk to at most `head_chunk_size` complete heads, and enables
    ///   `eval_per_chunk = true` on `self.plan.budget` so lazy backends materialize between head
    ///   chunks instead of accumulating all chunks in one graph, reducing peak score and workspace
    ///   memory by `~1 / ceil(heads / head_chunk_size)` while preserving attention output
    ///   equivalence across head partitions.
    /// - `head_chunk_size == 0`: disables the explicit head cap (`head_chunk_size = None`), leaving
    ///   the policy inert (`AP3`).
    pub const fn with_head_chunked_r3(mut self, head_chunk_size: u32) -> Self {
        if head_chunk_size == 0 {
            self.head_chunk_size = None;
        } else {
            self.chunk_axis = AttnChunkAxis::Heads;
            self.head_chunk_size = Some(head_chunk_size);
            self.plan.budget =
                AttentionBudget::from_score_elements(self.plan.budget.max_score_elements(), true);
        }
        self
    }

    /// Resolve the effective `(heads_per_chunk, chunks_heads)` decision combining
    /// `self.plan.budget` with any explicit `self.head_chunk_size` cap (`SW-7011` / `PAT-2` / `AP3`).
    ///
    /// - [`AttnKernelPreference::Bf16RoundedEager`] never head-chunks on either backend
    ///   (`mlx-layers` and `candle-layers` both exclude it from head-chunked dispatch), so it
    ///   always returns `(h, false)`.
    /// - Otherwise, when `self.head_chunk_size` is `None` or `Some(0)`, delegates verbatim to
    ///   [`AttentionBudget::head_chunks`] with zero behavioral change.
    pub const fn effective_head_chunks(&self, b: u64, h: u64, sq: u64, sk: u64) -> (u64, bool) {
        if matches!(self.kernel, AttnKernelPreference::Bf16RoundedEager) {
            return (h, false);
        }
        let budget_plan = self.plan.budget.head_chunks(b, h, sq, sk);
        let cap_u64 = match self.head_chunk_size {
            Some(cap) if cap > 0 => cap as u64,
            _ => return (budget_plan.heads_per_chunk(), budget_plan.chunks_heads()),
        };
        if h <= 1 {
            return (h, false);
        }
        if !budget_plan.chunks_heads() && cap_u64 >= h {
            return (h, false);
        }
        let mut per_chunk = budget_plan.heads_per_chunk();
        if cap_u64 < per_chunk {
            per_chunk = cap_u64;
        }
        if per_chunk == 0 {
            per_chunk = 1;
        }
        if per_chunk >= h {
            (h, false)
        } else {
            (per_chunk, true)
        }
    }

    /// Set the lazy-backend per-chunk evaluation hint on `self.plan.budget`.
    pub const fn with_eval_per_chunk(mut self, eval_per_chunk: bool) -> Self {
        self.plan.budget = AttentionBudget::from_score_elements(
            self.plan.budget.max_score_elements(),
            eval_per_chunk,
        );
        self
    }

    /// Set the declarative mask mode.
    pub const fn with_mask_mode(mut self, mask_mode: AttnMaskMode) -> Self {
        self.mask_mode = mask_mode;
        self
    }

    /// Set the guidance perturbation mode.
    pub const fn with_perturbation(mut self, perturbation: AttnPerturbation) -> Self {
        self.perturbation = perturbation;
        self
    }

    /// Set the sparse attention mode.
    pub const fn with_sparse(mut self, sparse: AttnSparseMode) -> Self {
        self.sparse = sparse;
        self
    }

    /// Set the kernel selection preference.
    pub const fn with_kernel(mut self, kernel: AttnKernelPreference) -> Self {
        self.kernel = kernel;
        self
    }

    /// Set the score scaling policy.
    pub const fn with_scale(mut self, scale: AttnScale) -> Self {
        self.scale = scale;
        self
    }

    /// Set optional Gemma-2 style score soft-cap (`c * tanh(scores / c)`).
    pub const fn with_softcap(mut self, softcap: Option<f32>) -> Self {
        self.softcap = softcap;
        self
    }

    /// Enable or disable the signed 32-bit element-index chunking guard.
    pub const fn with_i32_guard(mut self, i32_guard: bool) -> Self {
        self.i32_guard = i32_guard;
        self
    }

    /// Ask for Candle's fused Metal SDPA kernel; see [`Self::metal_sdpa`].
    pub const fn with_metal_sdpa(mut self, metal_sdpa: bool) -> Self {
        self.metal_sdpa = metal_sdpa;
        self
    }

    /// `true` when a cancel flag is attached and has been tripped.
    pub fn is_cancelled(&self) -> bool {
        self.plan.is_cancelled()
    }
}

impl Default for AttnPolicy<'static> {
    fn default() -> Self {
        Self::dense()
    }
}

/// Resolve the effective `f32` attention score scale for `head_dim` and `scale`.
///
/// - [`AttnScale::Default`] returns `head_dim^(-0.5)` (`1.0 / (head_dim as f32).sqrt()`), or
///   `1.0` if `head_dim == 0` so degenerate shapes never produce `+inf`.
/// - [`AttnScale::Explicit`] returns `s` verbatim.
/// - [`AttnScale::Unscaled`] returns `1.0`.
#[inline]
pub fn effective_scale(head_dim: usize, scale: AttnScale) -> f32 {
    match scale {
        AttnScale::Default => {
            if head_dim == 0 {
                1.0
            } else {
                1.0 / (head_dim as f32).sqrt()
            }
        }
        AttnScale::Explicit(s) => s,
        AttnScale::Unscaled => 1.0,
    }
}

/// Resolve the effective `f64` attention score scale for `head_dim` and `scale`.
#[inline]
pub fn effective_scale_f64(head_dim: usize, scale: AttnScale) -> f64 {
    match scale {
        AttnScale::Default => {
            if head_dim == 0 {
                1.0
            } else {
                1.0 / (head_dim as f64).sqrt()
            }
        }
        AttnScale::Explicit(s) => s as f64,
        AttnScale::Unscaled => 1.0,
    }
}

/// Pure execution partition for Perturbed-Attention Guidance (PAG) prefix attention (`SW-7175`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagPrefixPlan {
    /// `prefix_len == 0`: every token bypasses spatial self-attention directly to `V`.
    BypassAll,
    /// `0 < prefix_len < seq_len`: rows `0..prefix_len` attend normally over full `K/V`, and rows
    /// `prefix_len..seq_len` bypass directly to `V`.
    Split {
        prefix_len: usize,
        suffix_len: usize,
    },
    /// `prefix_len == seq_len`: every token attends normally (no target suffix to perturb).
    AttendAll,
}

/// Validate a PAG prefix boundary `prefix_len` against total sequence length `seq_len`.
pub fn validate_pag_prefix(seq_len: usize, prefix_len: usize) -> Result<PagPrefixPlan> {
    if prefix_len > seq_len {
        return Err(Error::Msg(format!(
            "pag_prefix_len {prefix_len} out of range 0..={seq_len}"
        )));
    }
    if prefix_len == 0 {
        Ok(PagPrefixPlan::BypassAll)
    } else if prefix_len == seq_len {
        Ok(PagPrefixPlan::AttendAll)
    } else {
        Ok(PagPrefixPlan::Split {
            prefix_len,
            suffix_len: seq_len - prefix_len,
        })
    }
}

/// Row partition of one PAG attention call (`SW-F405`), resolved by [`plan_pag_rows`].
///
/// The output is `[attend(q[attended_before]), v[values], attend(q[attended_after])]` along the
/// sequence axis, empty parts omitted. Attended rows attend over the full `K/V` with the caller's
/// mask rows for those queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagRows {
    /// Leading query rows that attend normally.
    pub attended_before: std::ops::Range<usize>,
    /// Value rows spliced in place of the perturbed query rows.
    pub values: std::ops::Range<usize>,
    /// Trailing query rows that attend normally.
    pub attended_after: std::ops::Range<usize>,
}

impl PagRows {
    /// Every output row is a value row: no query attends.
    pub fn bypasses_all(&self) -> bool {
        self.attended_before.is_empty() && self.attended_after.is_empty()
    }

    /// No value row is spliced and every query row attends in one call (`query_rows` total).
    pub fn attends_all(&self, query_rows: usize) -> bool {
        self.values.is_empty()
            && self.attended_after.is_empty()
            && self.attended_before == (0..query_rows)
    }

    /// Number of output rows.
    pub fn output_rows(&self) -> usize {
        self.attended_before.len() + self.values.len() + self.attended_after.len()
    }
}

/// Resolve a PAG perturbation against a call's `query_rows` and `key_rows` (`SW-F405`).
///
/// Returns `Ok(None)` for perturbations that are not PAG ([`AttnPerturbation::None`],
/// [`AttnPerturbation::StgBypass`]). [`AttnPerturbation::PagPrefix`] keeps its contract: the key
/// rows are the sequence, and `q` holds either every row or only the `prefix_len` attended rows
/// (callers that skip projecting `Q` on the bypassed rows). [`AttnPerturbation::PagSpan`] requires
/// its query rows inside `q` (or, [`PagSpan::without_span_queries`], its `query_start` inside `q`)
/// and its value rows inside `K/V`. The attended ranges index rows of `q`.
pub fn plan_pag_rows(
    perturbation: AttnPerturbation,
    query_rows: usize,
    key_rows: usize,
) -> Result<Option<PagRows>> {
    match perturbation {
        AttnPerturbation::None | AttnPerturbation::StgBypass => Ok(None),
        AttnPerturbation::PagPrefix { prefix_len } => {
            let rows = match validate_pag_prefix(key_rows, prefix_len)? {
                PagPrefixPlan::BypassAll => PagRows {
                    attended_before: 0..0,
                    values: 0..key_rows,
                    attended_after: 0..0,
                },
                PagPrefixPlan::AttendAll => PagRows {
                    attended_before: 0..query_rows,
                    values: 0..0,
                    attended_after: 0..0,
                },
                PagPrefixPlan::Split { prefix_len, .. } => {
                    if query_rows != key_rows && query_rows != prefix_len {
                        return Err(Error::Msg(format!(
                            "PAG prefix: q query len {query_rows} must equal seq {key_rows} or prefix_len {prefix_len}"
                        )));
                    }
                    PagRows {
                        attended_before: 0..prefix_len,
                        values: prefix_len..key_rows,
                        attended_after: 0..0,
                    }
                }
            };
            Ok(Some(rows))
        }
        AttnPerturbation::PagSpan(span) => {
            // Where the attended rows after the span start in `q`.
            let query_end = if span.omits_span_queries {
                Some(span.query_start)
            } else {
                span.query_start.checked_add(span.len)
            };
            let value_end = span.value_start.checked_add(span.len);
            match (query_end, value_end) {
                (Some(query_end), Some(value_end))
                    if query_end <= query_rows && value_end <= key_rows =>
                {
                    // Empty parts are `0..0`, and an empty span attends every row in one call.
                    let part =
                        |rows: std::ops::Range<usize>| if rows.is_empty() { 0..0 } else { rows };
                    Ok(Some(if span.len == 0 {
                        PagRows {
                            attended_before: 0..query_rows,
                            values: 0..0,
                            attended_after: 0..0,
                        }
                    } else {
                        PagRows {
                            attended_before: part(0..span.query_start),
                            values: span.value_start..value_end,
                            attended_after: part(query_end..query_rows),
                        }
                    }))
                }
                _ => Err(Error::Msg(format!(
                    "PAG span {span:?} out of range for {query_rows} query and {key_rows} key rows"
                ))),
            }
        }
    }
}

/// Largest query-row tile length `<= max_rows` whose `[batch, heads, tile_rows, key_len]` score
/// tensor fits within signed 32-bit element indexing (`i32::MAX`).
///
/// Rejects `max_rows == 0`, zero batch/heads/keys, `usize` overflow, or a single query row whose
/// `batch * heads * key_len` already exceeds `i32::MAX`.
pub fn i32_safe_query_chunk_rows(
    batch: usize,
    heads: usize,
    key_len: usize,
    max_rows: usize,
) -> Result<usize> {
    if max_rows == 0 {
        return Err(Error::Msg(
            "eager attention query chunk size must be positive".into(),
        ));
    }
    let elements_per_query_row = batch
        .checked_mul(heads)
        .and_then(|elements| elements.checked_mul(key_len))
        .ok_or_else(|| Error::Msg("eager attention tile size overflow".into()))?;
    if elements_per_query_row == 0 {
        return Err(Error::Msg(
            "eager attention requires non-empty batch, heads, and keys".into(),
        ));
    }
    let indexable_query_rows = (i32::MAX as usize) / elements_per_query_row;
    if indexable_query_rows == 0 {
        return Err(Error::Msg(format!(
            "eager attention cannot index one query row with batch={batch}, heads={heads}, k_len={key_len}"
        )));
    }
    Ok(max_rows.min(indexable_query_rows))
}

/// How a key-padding additive mask maps onto unmasked prefix launches (SW-6130).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyPrefixPlan {
    /// Counts do not describe this call (wrong batch, zero, or over-long prefix): retain the
    /// additive mask.
    Masked,
    /// Every key of every batch row is valid: no mask at all.
    Unmasked,
    /// Every batch row shares the same `n < sk` leading valid keys: one unmasked call over
    /// `k/v[.., ..n, ..]`.
    SharedPrefix(usize),
    /// Batch rows have distinct valid key lengths: one unmasked call per batch row over its prefix.
    PerRow,
}

/// Pure host-side decision for converting a key-padding mask into unmasked prefix views.
pub fn key_prefix_plan(valid_keys: &[usize], batch: usize, sk: usize) -> KeyPrefixPlan {
    if batch == 0 || valid_keys.len() != batch || valid_keys.iter().any(|&n| n == 0 || n > sk) {
        return KeyPrefixPlan::Masked;
    }
    match valid_keys {
        [first, rest @ ..] if rest.iter().all(|n| n == first) => {
            if *first == sk {
                KeyPrefixPlan::Unmasked
            } else {
                KeyPrefixPlan::SharedPrefix(*first)
            }
        }
        _ => KeyPrefixPlan::PerRow,
    }
}

/// Canonical H3 CUDA cuBLAS workspace policy cap (32 MiB, `SW-7009` / `M5`).
pub const H3_CUDA_CUBLAS_WORKSPACE_BYTES: u64 = 32 * 1024 * 1024;

/// 4-D `[B, H, Sq, D]` x `[B, H, Sk, D]` attention problem geometry for R3 byte pricing (`MEM-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R3AttentionShape {
    pub batch: u64,
    pub heads: u64,
    pub q_len: u64,
    pub k_len: u64,
    pub head_dim: u64,
    /// Bytes per activation element (`2` for bf16/f16, `4` for f32).
    pub element_bytes: u64,
}

/// Structural R3 bounded-attention workspace & retained score-buffer pricing owned by `AttentionOp`
/// (`SW-7009` / `MEM-1` / `M5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R3AttentionWorkspace {
    pub chunk_axis: AttnChunkAxis,
    pub sparse_mode: AttnSparseMode,
    pub kernel: AttnKernelPreference,
    pub active_heads: u64,
    pub active_query_rows: u64,
    pub num_chunks: u64,
    pub active_score_elements: u64,
    pub unchunked_score_elements: u64,
    pub score_bytes_per_element: u64,
    /// Retained score/probability workspace bytes for the active dense chunk.
    pub retained_score_bytes: u64,
    /// Score bytes that would be materialized without R3 chunking.
    pub unchunked_score_bytes: u64,
    /// Conservative dense-fallback score bytes retained when a sparse route falls back to dense.
    pub fallback_score_bytes: u64,
    /// Explicit cuBLAS / backend retained workspace policy bytes (e.g., 32 MiB on CUDA H3).
    pub cublas_workspace_bytes: u64,
    /// Total retained R3 attention workspace bytes (`retained_score_bytes + cublas_workspace_bytes`).
    pub retained_workspace_bytes: u64,
}

/// Default conservative bytes-per-score-element for a materialized attention kernel path.
///
/// - [`AttnKernelPreference::MaterializedF32Scores`]: `16` B/score (matches `h3_memory::window`
///   and `gen-core-h3::veda::workspace` CUDA dense fallback accounting: f32 score/scale + softmax
///   probability buffers).
/// - [`AttnKernelPreference::EagerPreciseF32`] / [`AttnKernelPreference::Differentiable`]: `12` B/score.
/// - Standard materialized / auto fallback: `4 * element_bytes.max(2)` (`8` B for half, `16` B for f32).
pub const fn default_score_bytes_per_element(
    kernel: AttnKernelPreference,
    element_bytes: u64,
) -> u64 {
    match kernel {
        AttnKernelPreference::MaterializedF32Scores | AttnKernelPreference::AutoF32Scores => 16,
        AttnKernelPreference::EagerPreciseF32 | AttnKernelPreference::Differentiable => 12,
        AttnKernelPreference::Auto
        | AttnKernelPreference::FusedOnly
        | AttnKernelPreference::Materialized
        | AttnKernelPreference::Bf16RoundedEager => {
            if element_bytes >= 4 {
                16
            } else {
                8
            }
        }
    }
}

/// Compute exact R3 bounded-attention chunk boundaries and retained workspace bytes for `shape`
/// under `policy` (`SW-7009` / `MEM-1`).
///
/// Pure integer checked arithmetic (no tensors, no floating-point drift):
/// - [`AttnKernelPreference::Bf16RoundedEager`]: both `mlx-layers` and `candle-layers` exclude
///   `Bf16RoundedEager` from head chunking and Candle's `attend_bhsd_bf16_rounded` materializes
///   full `[B, H, Sq, Sk]` scores across all heads and query rows, so this kernel always prices
///   its full unchunked `(shape.heads, shape.q_len)` footprint and never claims a head-chunked or
///   query-chunked memory reduction.
/// - `AttnChunkAxis::QueryRows`: splits `q_len` with [`AttentionBudget::query_block_rows`].
/// - `AttnChunkAxis::Heads` / `HeadsRecomputed`: splits complete heads first via
///   [`AttnPolicy::effective_head_chunks`], falling back to query rows inside one head chunk when
///   even a single head exceeds the budget.
/// - `AttnSparseMode::Veda` / `SolAttn`: records exact dense-fallback score bytes alongside the
///   retained workspace and `cublas_workspace_bytes` so admission always prices fallback safety.
pub fn price_r3_attention(
    shape: R3AttentionShape,
    policy: AttnPolicy<'_>,
    score_bytes_per_element: Option<u64>,
    cublas_workspace_bytes: u64,
) -> Result<R3AttentionWorkspace> {
    if shape.batch == 0
        || shape.heads == 0
        || shape.q_len == 0
        || shape.k_len == 0
        || shape.head_dim == 0
        || !matches!(shape.element_bytes, 2 | 4)
    {
        return Err(Error::Msg(
            "R3 attention pricing: batch, heads, q_len, k_len, head_dim must be > 0 and element_bytes in {2, 4}"
                .into(),
        ));
    }
    let bytes_per_score = score_bytes_per_element
        .unwrap_or_else(|| default_score_bytes_per_element(policy.kernel, shape.element_bytes));
    if bytes_per_score == 0 {
        return Err(Error::Msg(
            "R3 attention pricing: score_bytes_per_element must be > 0".into(),
        ));
    }
    let unchunked_score_elements = shape
        .batch
        .checked_mul(shape.heads)
        .and_then(|v| v.checked_mul(shape.q_len))
        .and_then(|v| v.checked_mul(shape.k_len))
        .ok_or_else(|| Error::Msg("R3 attention pricing: score element count overflow".into()))?;
    let unchunked_score_bytes = unchunked_score_elements
        .checked_mul(bytes_per_score)
        .ok_or_else(|| Error::Msg("R3 attention pricing: unchunked score bytes overflow".into()))?;

    let budget = policy.plan.budget;
    let (active_heads, active_query_rows) =
        if matches!(policy.kernel, AttnKernelPreference::Bf16RoundedEager) {
            (shape.heads, shape.q_len)
        } else {
            match policy.chunk_axis {
                AttnChunkAxis::QueryRows => {
                    let rows_per_query = shape
                        .batch
                        .checked_mul(shape.heads)
                        .and_then(|v| v.checked_mul(shape.k_len))
                        .ok_or_else(|| {
                            Error::Msg("R3 attention pricing: rows_per_query overflow".into())
                        })?;
                    let q_rows = budget.query_block_rows(rows_per_query, shape.q_len);
                    (shape.heads, q_rows)
                }
                AttnChunkAxis::Heads | AttnChunkAxis::HeadsRecomputed => {
                    let (planned_heads, _chunks_heads) = policy.effective_head_chunks(
                        shape.batch,
                        shape.heads,
                        shape.q_len,
                        shape.k_len,
                    );
                    let active_h = planned_heads.max(1);
                    let rows_per_query = shape
                        .batch
                        .checked_mul(active_h)
                        .and_then(|v| v.checked_mul(shape.k_len))
                        .ok_or_else(|| {
                            Error::Msg(
                                "R3 attention pricing: head-chunk rows_per_query overflow".into(),
                            )
                        })?;
                    let q_rows = budget.query_block_rows(rows_per_query, shape.q_len);
                    (active_h, q_rows)
                }
            }
        };

    let head_chunks = shape.heads.div_ceil(active_heads.max(1));
    let query_chunks = shape.q_len.div_ceil(active_query_rows.max(1));
    let num_chunks = head_chunks
        .checked_mul(query_chunks)
        .ok_or_else(|| Error::Msg("R3 attention pricing: chunk count overflow".into()))?;

    let active_score_elements = shape
        .batch
        .checked_mul(active_heads)
        .and_then(|v| v.checked_mul(active_query_rows))
        .and_then(|v| v.checked_mul(shape.k_len))
        .ok_or_else(|| Error::Msg("R3 attention pricing: active score elements overflow".into()))?;
    let retained_score_bytes = active_score_elements
        .checked_mul(bytes_per_score)
        .ok_or_else(|| Error::Msg("R3 attention pricing: retained score bytes overflow".into()))?;
    let fallback_score_bytes = retained_score_bytes;
    let retained_workspace_bytes = retained_score_bytes
        .checked_add(cublas_workspace_bytes)
        .ok_or_else(|| Error::Msg("R3 attention pricing: retained workspace overflow".into()))?;

    Ok(R3AttentionWorkspace {
        chunk_axis: policy.chunk_axis,
        sparse_mode: policy.sparse,
        kernel: policy.kernel,
        active_heads,
        active_query_rows,
        num_chunks,
        active_score_elements,
        unchunked_score_elements,
        score_bytes_per_element: bytes_per_score,
        retained_score_bytes,
        unchunked_score_bytes,
        fallback_score_bytes,
        cublas_workspace_bytes,
        retained_workspace_bytes,
    })
}

/// Price the equivalent-class head-chunked R3 attention measure (`HeadChunkedAttentionFeature`)
/// for `shape` (`SW-7011` / `PAT-2` / `AP3`).
///
/// - `head_chunk_size == None`: disabled fast path — returns the exact [`price_r3_attention`]
///   result under `base_policy` with zero overhead (`AP3`).
/// - `head_chunk_size == Some(0)`: fails closed with an error.
/// - `head_chunk_size == Some(k)` with `base_policy.kernel == AttnKernelPreference::Bf16RoundedEager`:
///   fails closed with [`Error::Unsupported`] because both `mlx-layers` and `candle-layers` exclude
///   `Bf16RoundedEager` from head-chunked dispatch.
/// - `head_chunk_size == Some(k)` for all other kernels: partitions heads into chunks of at most `k`
///   complete heads via [`AttnPolicy::with_head_chunked_r3`], reducing peak score/workspace bytes
///   proportionally to `active_heads / shape.heads` while still respecting any tighter
///   `base_policy.plan.budget`.
pub fn price_head_chunked_r3_attention(
    shape: R3AttentionShape,
    head_chunk_size: Option<u32>,
    base_policy: AttnPolicy<'_>,
    score_bytes_per_element: Option<u64>,
    cublas_workspace_bytes: u64,
) -> Result<R3AttentionWorkspace> {
    let policy = match head_chunk_size {
        None => base_policy,
        Some(0) => {
            return Err(Error::Msg(
                "head-chunked R3 attention pricing: head_chunk_size must be >= 1".into(),
            ));
        }
        Some(_) if matches!(base_policy.kernel, AttnKernelPreference::Bf16RoundedEager) => {
            return Err(Error::Unsupported(
                "head-chunked R3 attention pricing: AttnKernelPreference::Bf16RoundedEager does not support head chunking"
                    .into(),
            ));
        }
        Some(cap) => base_policy.with_head_chunked_r3(cap),
    };
    price_r3_attention(
        shape,
        policy,
        score_bytes_per_element,
        cublas_workspace_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_builders_preserve_and_override_every_field() {
        let cancel = CancelFlag::new();
        let default_policy = AttnPolicy::dense();
        assert!(default_policy.plan.budget.is_unbounded());
        assert!(!default_policy.is_cancelled());
        assert_eq!(default_policy.chunk_axis, AttnChunkAxis::QueryRows);
        assert_eq!(default_policy.mask_mode, AttnMaskMode::None);
        assert_eq!(default_policy.perturbation, AttnPerturbation::None);
        assert_eq!(default_policy.sparse, AttnSparseMode::Dense);
        assert_eq!(default_policy.kernel, AttnKernelPreference::Auto);
        assert_eq!(default_policy.scale, AttnScale::Default);
        assert_eq!(default_policy.softcap, None);
        assert!(default_policy.i32_guard);
        assert!(!default_policy.metal_sdpa);

        let budget = AttentionBudget::from_score_elements(32 * 1024 * 1024, false);
        let built = AttnPolicy::dense()
            .with_budget(budget)
            .with_eval_per_chunk(true)
            .with_metal_sdpa(true)
            .with_cancel(&cancel)
            .with_chunk_axis(AttnChunkAxis::HeadsRecomputed)
            .with_mask_mode(AttnMaskMode::SlidingCausal { window: 512 })
            .with_perturbation(AttnPerturbation::PagPrefix { prefix_len: 128 })
            .with_sparse(AttnSparseMode::Veda)
            .with_kernel(AttnKernelPreference::MaterializedF32Scores)
            .with_scale(AttnScale::Explicit(0.125))
            .with_softcap(Some(50.0))
            .with_i32_guard(false);

        assert_eq!(built.plan.budget.max_score_elements(), 32 * 1024 * 1024);
        assert!(built.plan.budget.eval_per_chunk());
        assert!(!built.is_cancelled());
        cancel.cancel();
        assert!(built.is_cancelled());
        assert_eq!(built.chunk_axis, AttnChunkAxis::HeadsRecomputed);
        assert_eq!(built.mask_mode, AttnMaskMode::SlidingCausal { window: 512 });
        assert_eq!(
            built.perturbation,
            AttnPerturbation::PagPrefix { prefix_len: 128 }
        );
        assert_eq!(built.sparse, AttnSparseMode::Veda);
        assert_eq!(built.kernel, AttnKernelPreference::MaterializedF32Scores);
        assert_eq!(built.scale, AttnScale::Explicit(0.125));
        assert_eq!(built.softcap, Some(50.0));
        assert!(!built.i32_guard);
        assert!(built.metal_sdpa);

        let replanned = built.with_plan(AttentionPlan::budgeted(AttentionBudget::CONSTRAINED));
        assert_eq!(
            replanned.plan.budget.max_score_elements(),
            CONSTRAINED_ATTN_SCORES_BUDGET
        );
        assert!(!replanned.is_cancelled());
        assert_eq!(replanned.softcap, Some(50.0));
        assert!(replanned.metal_sdpa);
        assert!(replanned.with_maybe_cancel(None).metal_sdpa);
    }

    #[test]
    fn effective_scale_handles_default_explicit_unscaled_and_zero_head_dim() {
        assert!((effective_scale(64, AttnScale::Default) - 0.125).abs() < 1e-7);
        assert!((effective_scale(128, AttnScale::Default) - (1.0 / 128.0f32.sqrt())).abs() < 1e-7);
        assert_eq!(effective_scale(0, AttnScale::Default), 1.0);
        assert_eq!(effective_scale(64, AttnScale::Explicit(0.25)), 0.25);
        assert_eq!(effective_scale(64, AttnScale::Unscaled), 1.0);

        assert!((effective_scale_f64(64, AttnScale::Default) - 0.125).abs() < 1e-12);
        assert_eq!(effective_scale_f64(0, AttnScale::Default), 1.0);
        assert_eq!(effective_scale_f64(64, AttnScale::Explicit(0.5)), 0.5);
        assert_eq!(effective_scale_f64(64, AttnScale::Unscaled), 1.0);
    }

    #[test]
    fn validate_pag_prefix_partitions_and_rejects_out_of_range() {
        assert_eq!(
            validate_pag_prefix(100, 0).unwrap(),
            PagPrefixPlan::BypassAll
        );
        assert_eq!(
            validate_pag_prefix(100, 100).unwrap(),
            PagPrefixPlan::AttendAll
        );
        assert_eq!(validate_pag_prefix(0, 0).unwrap(), PagPrefixPlan::BypassAll);
        assert_eq!(
            validate_pag_prefix(100, 37).unwrap(),
            PagPrefixPlan::Split {
                prefix_len: 37,
                suffix_len: 63,
            }
        );
        let err = validate_pag_prefix(100, 101).unwrap_err();
        assert!(err.to_string().contains("pag_prefix_len 101"));
    }

    #[test]
    fn plan_pag_rows_resolves_prefix_and_span_geometry() {
        let rows = |before: std::ops::Range<usize>, values, after| PagRows {
            attended_before: before,
            values,
            attended_after: after,
        };
        let plan = |p, q, k| plan_pag_rows(p, q, k).unwrap().unwrap();
        assert_eq!(plan_pag_rows(AttnPerturbation::None, 4, 4).unwrap(), None);
        assert_eq!(
            plan_pag_rows(AttnPerturbation::StgBypass, 4, 4).unwrap(),
            None
        );

        // PagPrefix: full or pre-sliced q, bypass-all and attend-all ends.
        let prefix = |prefix_len| AttnPerturbation::PagPrefix { prefix_len };
        assert_eq!(plan(prefix(3), 10, 10), rows(0..3, 3..10, 0..0));
        assert_eq!(plan(prefix(3), 3, 10), rows(0..3, 3..10, 0..0));
        assert_eq!(plan(prefix(0), 10, 10), rows(0..0, 0..10, 0..0));
        assert_eq!(plan(prefix(10), 10, 10), rows(0..10, 0..0, 0..0));
        assert!(plan(prefix(0), 10, 10).bypasses_all());
        assert!(plan(prefix(10), 10, 10).attends_all(10));
        assert!(plan_pag_rows(prefix(3), 5, 10).is_err());
        assert!(plan_pag_rows(prefix(11), 10, 10).is_err());

        // PagPrefix is the trailing span over coinciding query and key rows.
        for (p, seq) in [(0, 6), (2, 6), (6, 6)] {
            assert_eq!(
                plan(prefix(p), seq, seq),
                plan(
                    AttnPerturbation::PagSpan(PagSpan::trailing(p, seq)),
                    seq,
                    seq
                ),
            );
        }

        // Leading span (video-first rows, FLUX 3 image rows).
        let leading = plan(AttnPerturbation::PagSpan(PagSpan::leading(4)), 7, 7);
        assert_eq!(leading, rows(0..0, 0..4, 4..7));
        assert_eq!(leading.output_rows(), 7);
        // Trailing span whose value rows sit after key-only rows (an edit's reference K/V).
        let edit = plan(AttnPerturbation::PagSpan(PagSpan::new(3, 4, 8)), 7, 12);
        assert_eq!(edit, rows(0..3, 8..12, 0..0));
        // Inner span with attended rows on both sides.
        let inner = plan(AttnPerturbation::PagSpan(PagSpan::new(2, 3, 2)), 7, 7);
        assert_eq!(inner, rows(0..2, 2..5, 5..7));
        // Empty span attends every row; full span bypasses every row.
        assert!(plan(AttnPerturbation::PagSpan(PagSpan::leading(0)), 5, 5).attends_all(5));
        assert!(plan(AttnPerturbation::PagSpan(PagSpan::new(2, 0, 9)), 5, 12).attends_all(5));
        assert!(plan(AttnPerturbation::PagSpan(PagSpan::leading(5)), 5, 5).bypasses_all());

        // A `q` without the span's query rows: [text 3, reference 2] queries over keys
        // [text 3, target 4, reference 2]; the reference rows attend after the target's values.
        let omitted = AttnPerturbation::PagSpan(PagSpan::new(3, 4, 3).without_span_queries());
        let joint = plan(omitted, 5, 9);
        assert_eq!(joint, rows(0..3, 3..7, 3..5));
        assert_eq!(joint.output_rows(), 9);
        // No row after the span (the trailing pre-sliced PagPrefix), no row before it, an empty
        // span, and every row perturbed.
        assert_eq!(plan(omitted, 3, 9), rows(0..3, 3..7, 0..0));
        assert_eq!(
            plan(prefix(3), 3, 7),
            plan(
                AttnPerturbation::PagSpan(PagSpan::new(3, 4, 3).without_span_queries()),
                3,
                7
            )
        );
        let lead = AttnPerturbation::PagSpan(PagSpan::leading(4).without_span_queries());
        assert_eq!(plan(lead, 3, 7), rows(0..0, 0..4, 0..3));
        let empty = AttnPerturbation::PagSpan(PagSpan::new(2, 0, 9).without_span_queries());
        assert!(plan(empty, 5, 12).attends_all(5));
        assert!(plan(lead, 0, 4).bypasses_all());

        for bad in [
            PagSpan::new(5, 3, 0),
            PagSpan::new(0, 3, 10),
            PagSpan::new(usize::MAX, 2, 0),
            PagSpan::new(8, 1, 0).without_span_queries(),
            PagSpan::new(0, 3, 10).without_span_queries(),
        ] {
            let err = plan_pag_rows(AttnPerturbation::PagSpan(bad), 7, 12).unwrap_err();
            assert!(err.to_string().contains("PAG span"), "{err}");
        }
    }

    #[test]
    fn i32_safe_query_chunk_rows_bounds_and_validates() {
        // Fits comfortably within i32::MAX -> preserves caller max_rows.
        assert_eq!(i32_safe_query_chunk_rows(1, 32, 8192, 256).unwrap(), 256);

        // Large key_len forces shrinking below max_rows so batch * heads * rows * key_len <= i32::MAX.
        let rows = i32_safe_query_chunk_rows(2, 64, 131_072, 256).unwrap();
        let expected = (i32::MAX as usize) / (2 * 64 * 131_072);
        assert_eq!(rows, expected);
        assert!(rows < 256);
        assert!((2 * 64 * rows * 131_072) <= i32::MAX as usize);

        // Degenerate / invalid shapes fail closed.
        assert!(i32_safe_query_chunk_rows(1, 8, 16, 0).is_err());
        assert!(i32_safe_query_chunk_rows(0, 8, 16, 256).is_err());
        assert!(i32_safe_query_chunk_rows(1, 0, 16, 256).is_err());
        assert!(i32_safe_query_chunk_rows(1, 8, 0, 256).is_err());
        assert!(i32_safe_query_chunk_rows(usize::MAX, 2, 16, 256).is_err());
        // Even a single query row exceeds i32::MAX.
        assert!(i32_safe_query_chunk_rows(1, 1, (i32::MAX as usize) + 1, 256).is_err());
    }

    #[test]
    fn key_prefix_plan_classifies_all_cases() {
        assert_eq!(key_prefix_plan(&[16, 16], 2, 16), KeyPrefixPlan::Unmasked);
        assert_eq!(
            key_prefix_plan(&[10, 10], 2, 16),
            KeyPrefixPlan::SharedPrefix(10)
        );
        assert_eq!(key_prefix_plan(&[10, 14], 2, 16), KeyPrefixPlan::PerRow);
        assert_eq!(key_prefix_plan(&[10], 2, 16), KeyPrefixPlan::Masked);
        assert_eq!(key_prefix_plan(&[0, 10], 2, 16), KeyPrefixPlan::Masked);
        assert_eq!(key_prefix_plan(&[17, 10], 2, 16), KeyPrefixPlan::Masked);
        assert_eq!(key_prefix_plan(&[], 0, 16), KeyPrefixPlan::Masked);
    }

    #[test]
    fn price_r3_attention_prices_dense_chunked_head_chunked_and_veda_fallback_with_cublas_workspace(
    ) {
        let shape = R3AttentionShape {
            batch: 1,
            heads: 48,
            q_len: 4096,
            k_len: 4096,
            head_dim: 128,
            element_bytes: 2,
        };
        let dense = price_r3_attention(shape, AttnPolicy::dense(), None, 0).unwrap();
        assert_eq!(dense.active_heads, 48);
        assert_eq!(dense.active_query_rows, 4096);
        assert_eq!(dense.num_chunks, 1);
        assert_eq!(dense.retained_score_bytes, dense.unchunked_score_bytes);

        // QueryRows chunking under CONSTRAINED_ATTN_SCORES_BUDGET cuts retained score bytes sharply.
        let q_policy = AttnPolicy::dense()
            .with_budget(AttentionBudget::CONSTRAINED)
            .with_chunk_axis(AttnChunkAxis::QueryRows);
        let q_priced = price_r3_attention(shape, q_policy, None, 0).unwrap();
        assert_eq!(q_priced.active_heads, 48);
        assert!(q_priced.active_query_rows < 4096);
        assert!(q_priced.retained_score_bytes < dense.retained_score_bytes);

        // Head-axis chunking splits heads first (128 Mi -> 8 heads of 4096x4096).
        let h_policy = AttnPolicy::dense()
            .with_budget(AttentionBudget::from_score_elements(
                128 * 1024 * 1024,
                false,
            ))
            .with_chunk_axis(AttnChunkAxis::Heads);
        let h_priced = price_r3_attention(shape, h_policy, None, 0).unwrap();
        assert_eq!(h_priced.active_heads, 8);
        assert_eq!(h_priced.active_query_rows, 4096);
        assert_eq!(h_priced.num_chunks, 6);

        // H3 VEDA + MaterializedF32Scores fallback + 32 MiB cuBLAS workspace policy.
        let veda_policy = AttnPolicy::dense()
            .with_budget(AttentionBudget::from_score_elements(
                crate::veda::workspace::CUDA_DENSE_SCORE_ELEMENTS,
                false,
            ))
            .with_sparse(AttnSparseMode::Veda)
            .with_kernel(AttnKernelPreference::MaterializedF32Scores);
        let veda_priced =
            price_r3_attention(shape, veda_policy, None, H3_CUDA_CUBLAS_WORKSPACE_BYTES).unwrap();
        assert_eq!(veda_priced.score_bytes_per_element, 16);
        assert_eq!(
            veda_priced.cublas_workspace_bytes,
            H3_CUDA_CUBLAS_WORKSPACE_BYTES
        );
        assert_eq!(
            veda_priced.retained_workspace_bytes,
            veda_priced.fallback_score_bytes + H3_CUDA_CUBLAS_WORKSPACE_BYTES
        );
    }

    #[test]
    fn with_head_chunked_r3_enables_eval_per_chunk_and_effective_head_chunks_handles_some_zero() {
        let dense = AttnPolicy::dense();
        assert!(!dense.plan.budget.eval_per_chunk());

        let head_chunked = dense.with_head_chunked_r3(2);
        assert_eq!(head_chunked.chunk_axis, AttnChunkAxis::Heads);
        assert_eq!(head_chunked.head_chunk_size, Some(2));
        assert!(head_chunked.plan.budget.eval_per_chunk());
        assert!(head_chunked.plan.budget.is_unbounded());

        let cleared = head_chunked.with_head_chunked_r3(0);
        assert_eq!(cleared.head_chunk_size, None);

        // Constrained budget with `head_chunk_size: Some(0)` must fall back identically to `None`
        // rather than disabling the budget-derived head chunking plan.
        let constrained_budget = AttentionBudget::from_score_elements(128 * 1024 * 1024, false);
        let baseline = AttnPolicy::dense()
            .with_budget(constrained_budget)
            .with_chunk_axis(AttnChunkAxis::Heads);
        let mut with_zero_cap = baseline;
        with_zero_cap.head_chunk_size = Some(0);

        let expected = baseline.effective_head_chunks(1, 48, 4096, 4096);
        assert_eq!(expected, (8, true));
        assert_eq!(
            with_zero_cap.effective_head_chunks(1, 48, 4096, 4096),
            expected
        );

        // Enabling head-chunked R3 on a constrained budget preserves the score budget and sets
        // `eval_per_chunk = true`.
        let combined = baseline.with_head_chunked_r3(4);
        assert!(combined.plan.budget.eval_per_chunk());
        assert_eq!(combined.plan.budget.max_score_elements(), 128 * 1024 * 1024);
        assert_eq!(combined.effective_head_chunks(1, 48, 4096, 4096), (4, true));
    }

    #[test]
    fn bf16_rounded_eager_never_claims_chunking_reduction_and_rejects_head_chunked_r3() {
        let shape = R3AttentionShape {
            batch: 1,
            heads: 48,
            q_len: 4096,
            k_len: 4096,
            head_dim: 128,
            element_bytes: 2,
        };
        let bf16_base = AttnPolicy::dense().with_kernel(AttnKernelPreference::Bf16RoundedEager);
        let tight_budget = AttentionBudget::CONSTRAINED;

        // `effective_head_chunks` agrees 100% with mlx-layers and candle-layers: never chunks heads.
        assert_eq!(
            bf16_base.effective_head_chunks(1, 48, 4096, 4096),
            (48, false)
        );
        assert_eq!(
            bf16_base
                .with_budget(tight_budget)
                .with_head_chunked_r3(4)
                .effective_head_chunks(1, 48, 4096, 4096),
            (48, false)
        );

        // `price_r3_attention` never claims head-chunked or query-chunked reduction for
        // `Bf16RoundedEager`, regardless of chunk axis, head cap, or tight score budget.
        for policy in [
            bf16_base,
            bf16_base
                .with_budget(tight_budget)
                .with_chunk_axis(AttnChunkAxis::QueryRows),
            bf16_base
                .with_budget(tight_budget)
                .with_chunk_axis(AttnChunkAxis::Heads),
            bf16_base
                .with_budget(tight_budget)
                .with_chunk_axis(AttnChunkAxis::HeadsRecomputed),
            bf16_base.with_budget(tight_budget).with_head_chunked_r3(4),
        ] {
            let priced = price_r3_attention(shape, policy, None, 0).unwrap();
            assert_eq!(priced.kernel, AttnKernelPreference::Bf16RoundedEager);
            assert_eq!(priced.active_heads, shape.heads);
            assert_eq!(priced.active_query_rows, shape.q_len);
            assert_eq!(priced.num_chunks, 1);
            assert_eq!(
                priced.active_score_elements,
                priced.unchunked_score_elements
            );
            assert_eq!(priced.retained_score_bytes, priced.unchunked_score_bytes);
            assert_eq!(
                priced.retained_workspace_bytes,
                priced.unchunked_score_bytes
            );
        }

        // Disabled head-chunked R3 (`None`) delegates to `price_r3_attention` with full unchunked footprint.
        let unchunked = price_head_chunked_r3_attention(
            shape,
            None,
            bf16_base.with_budget(tight_budget),
            None,
            0,
        )
        .unwrap();
        assert_eq!(unchunked.active_heads, shape.heads);
        assert_eq!(unchunked.active_query_rows, shape.q_len);
        assert_eq!(unchunked.num_chunks, 1);
        assert_eq!(
            unchunked.retained_score_bytes,
            unchunked.unchunked_score_bytes
        );

        // Enabled head-chunked R3 (`Some(cap)`) fails closed with `Error::Unsupported`.
        let err = price_head_chunked_r3_attention(shape, Some(4), bf16_base, None, 0).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains("Bf16RoundedEager")),
            "expected Unsupported error for Bf16RoundedEager head chunking, got {err:?}"
        );
    }
}
