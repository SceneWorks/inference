//! Small candle neural-net helpers — the candle twins of the `mlx_gen::nn` ops the MLX MiniMax-H3
//! port uses.
//!
//! Kept composable (no fused-kernel dispatch) so the numerics match the MLX lane on CPU and CUDA
//! alike. Every norm computes in **f32** and casts back, mirroring the reference's f32 norm islands.
//! The one exception is attention ([`sdpa_planned`]): a `flash-attn` CUDA build takes the fused
//! FlashAttention-2 kernel for bf16/f16, the way MLX's fused SDPA already streams the scores
//! (sc-26691).
//!
//! The one place this crate deliberately does *not* reach for a candle built-in is
//! `alias_free::transposed_conv1d`: see that function for why every transposed convolution
//! in the audio decoder runs as zero-insert + forward `conv1d` on both backends.

use candle_gen::attention::{attend_nag, AttentionBudget, AttentionPlan, AttnInputs, AttnPolicy};
use candle_gen::candle_core::{DType, Tensor, D};
use candle_gen::candle_layers::attention::{AttentionOp, AttnPerturbation};
use candle_gen::candle_nn::ops::sigmoid;
use candle_gen::gen_core::nag::AttnNag;
use candle_gen::gen_core::CancelFlag;
use candle_gen::Result;

/// SiLU / swish: `x · sigmoid(x)`, in the input dtype.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    Ok((x * sigmoid(x)?)?)
}

/// SiLU computed in float32 and rounded **once** to `x`'s dtype — PyTorch's bf16 `F.silu`
/// numerics, which the DiT's SwiGLU (`hidden_states * F.silu(gate)`) reproduces (SW-7092).
///
/// [`silu`] rounds `sigmoid` to the input dtype and then rounds the product again. Each float32
/// temporary is dropped as soon as its consumer has run, so the peak over the bf16 [`silu`] is
/// 4 bytes per element (the widened input and the float32 result coexist; the bf16 path held a
/// bf16 sigmoid and product). At float32 both casts are identities.
pub fn silu_f32_rounded(x: &Tensor) -> Result<Tensor> {
    let wide = x.to_dtype(DType::F32)?;
    let activated = wide.silu()?;
    drop(wide);
    Ok(activated.to_dtype(x.dtype())?)
}

/// `y = x · Wᵀ` for a stored `[out, in]` weight, no bias, over the **last** axis of `x` (any
/// leading dims).
///
/// Flattens the leading dims to one matmul then restores them — candle's `Linear::forward` only
/// special-cases ranks ≤ 4, and this crate projects rank-5 NCTHW tensors through `post_quant_conv`.
pub fn linear_nb(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let in_dim = *dims.last().expect("linear_nb: x has no axes");
    let out_dim = w.dim(0)?;
    let rows = x.elem_count() / in_dim;
    let flat = x.reshape((rows, in_dim))?.contiguous()?;
    let w = w.to_dtype(x.dtype())?;
    let y = flat.matmul(&w.t()?.contiguous()?)?;
    let mut out_dims = dims;
    *out_dims.last_mut().expect("linear_nb: x has no axes") = out_dim;
    Ok(y.reshape(out_dims)?)
}

/// `y = x · Wᵀ + b` over the last axis (see [`linear_nb`]). `b` is `[out]`, upcast to `x`'s dtype.
pub fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(linear_nb(x, w)?.broadcast_add(&b.to_dtype(x.dtype())?)?)
}

/// **Weightless** RMS norm over the last axis — `x / sqrt(mean(x²) + eps)`.
///
/// This is the `qk_norm_affine = false` q/k normalization the video VAE's attention applies, and it
/// leaves **no tensor behind**: a port that skipped it would still load every published tensor and
/// pass an exhaustive key-mapping proof (`crate::config`).
///
/// Note the epsilon is INSIDE the square root, matching both the reference and MLX's
/// `mlx_rs::fast::rms_norm`. Moving it outside is a sub-1% divergence that no cross-backend
/// tolerance in this crate can resolve; only this shared formulation keeps the two lanes honest.
pub fn rms_weightless(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let ms = xf.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xf.broadcast_div(&(ms + eps)?.sqrt()?)?.to_dtype(dtype)?)
}

/// **Weighted** RMS norm over the last axis — `weight · x / sqrt(mean(x²) + eps)`.
///
/// `weight` is `[dim]`. Computed in f32, returned in `x`'s dtype.
pub fn rms_weighted(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_gen::norm::rms_norm_reference(x, weight, eps)?)
}

/// LayerNorm **with** affine parameters over the last axis (population variance) — the video
/// decoder's `norm_out`, which unlike its RMSNorms really does ship a `bias`.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_gen::norm::layer_norm(
        x,
        Some(weight),
        Some(bias),
        eps,
    )?)
}

/// Scaled-dot-product attention over `[B, H, S, D]` q/k/v, with no request cancel flag.
///
/// The video VAE decoder's attention is dense and unmasked (`causal_decoder: false`), so no mask is
/// taken. Routed through [`sdpa_planned`] with an un-flagged plan — see that function for the kernel
/// choice and the i32 budget.
pub fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    sdpa_planned(q, k, v, scale, None)
}

/// Unmasked scaled-dot-product attention over `[B, H, S, D]` q/k/v (sc-26691).
///
/// * **CUDA + `flash-attn` build + bf16/f16** — the fused FlashAttention-2 kernel
///   (the shared [`candle_gen::sdpa_planned_bhsd`], when the shared router
///   [`candle_gen::fused_attention::route_attention_kernel`] selects it — which also honours the
///   process-wide toggle). No `[B, H, Sq, Sk]` scores tensor exists, so the i32
///   hazard below does not arise; the cancel flag is checked once per call (one call = one layer).
/// * **everything else** (CPU, Metal, a non-flash build, f32) — the materialized, query-chunked
///   fallback (`sdpa_materialized`) under the shared i32-overflow-safe budget (sc-9116): with
///   `cancel` attached a tripped flag stops the next query-chunk launch and surfaces as
///   [`CandleError::Canceled`](candle_gen::CandleError::Canceled). On CUDA that check runs at
///   enqueue time; the DiT's per-layer synchronize (`dit::model`) is what keeps the host from
///   queueing more than one layer ahead of the device. For bf16/f16 operands it computes the
///   scores and the softmax in **f32**, as the fused kernel and MLX's fused SDPA do (SW-7091).
///
/// The budget matters on the fallback even at modest geometries: a real decode carries `T·H·W + 5`
/// tokens for a 16×-downsampled canvas, and that path materializes `[B, H, block, Sk]`.
/// Precomputed attention execution accounting for one dense `AttentionOp` invocation (`SW-7009`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DitAttentionAccounting {
    materialized: bool,
    query_rows: u64,
    score_elements: u64,
    sq: u64,
}

impl DitAttentionAccounting {
    pub(crate) fn record(self) -> Result<()> {
        record_attention_execution(
            self.materialized,
            if self.materialized {
                self.query_rows
            } else {
                self.sq
            },
            if self.materialized {
                self.score_elements
            } else {
                0
            },
        )
    }
}

/// Build the canonical [`AttnPolicy`](candle_gen::candle_layers::attention::AttnPolicy) for
/// MiniMax-H3 DiT attention (`SW-7009` / `BACK-2`).
///
/// Pure policy construction: does NOT validate dense `materializing_chunk_shape` upfront so a
/// sparse VEDA hit inside `AttentionOp::attend_sparse` is never blocked by a dense fallback
/// budget. Distinguishes explicit `force_materialized_attention()` (`MaterializedF32Scores` /
/// `Materialized`, recording `FlashRefusal::Materialized`) from auto-routed half-dtype fallback
/// (`AutoF32Scores`, recording the router's actual refusal such as `NotCuda` / `NotCompiled`).
pub(crate) fn dit_attention_policy<'a>(
    q: &Tensor,
    cancel: Option<&'a CancelFlag>,
) -> candle_gen::candle_layers::attention::AttnPolicy<'a> {
    let plan = attention_plan(cancel);
    let force_materialized = force_materialized_attention();
    let kernel_pref = if force_materialized {
        if q.dtype() != DType::F32 {
            candle_gen::candle_layers::attention::AttnKernelPreference::MaterializedF32Scores
        } else {
            candle_gen::candle_layers::attention::AttnKernelPreference::Materialized
        }
    } else {
        candle_gen::candle_layers::attention::AttnKernelPreference::AutoF32Scores
    };
    candle_gen::candle_layers::attention::AttnPolicy::dense()
        .with_plan(plan)
        .with_kernel(kernel_pref)
}

/// Validate dense `materializing_chunk_shape` admission and prepare dense execution accounting
/// once dense attention is actually entered (`SW-7009` / `BACK-2`).
pub(crate) fn prepare_dit_dense_accounting(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cancel: Option<&CancelFlag>,
) -> Result<DitAttentionAccounting> {
    prepare_dit_accounting(q, k, v, (q.dim(2)?, k.dim(2)?), cancel)
}

/// [`prepare_dit_dense_accounting`] of a call that reads `(sq, sk)` query and key rows of these
/// operands.
fn prepare_dit_accounting(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    (sq, sk): (usize, usize),
    cancel: Option<&CancelFlag>,
) -> Result<DitAttentionAccounting> {
    let plan = attention_plan(cancel);
    let (b, h, _, _) = q.dims4()?;
    let (query_rows, score_elements) = materializing_chunk_shape(b, h, sq, sk, plan.budget)?;
    let force_materialized = force_materialized_attention();
    let kernel = if force_materialized {
        candle_gen::AttentionKernel::Budgeted(candle_gen::FlashRefusal::Materialized)
    } else {
        candle_gen::fused_attention::route_attention_kernel(q, k, v, None)
    };
    let materialized = matches!(kernel, candle_gen::AttentionKernel::Budgeted(_));
    tracing::debug!(
        route = if materialized {
            "materialized-query-chunked"
        } else {
            kernel.name()
        },
        forced = force_materialized,
        ?kernel,
        query_rows,
        score_elements = plan.budget.max_score_elements(),
        "minimax-h3: attention route"
    );
    Ok(DitAttentionAccounting {
        materialized,
        query_rows,
        score_elements,
        sq: sq as u64,
    })
}

pub(crate) fn is_differentiable_attention() -> bool {
    differentiable_attention()
}

pub fn sdpa_planned(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    cancel: Option<&CancelFlag>,
) -> Result<Tensor> {
    if cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(candle_gen::CandleError::Canceled);
    }
    if differentiable_attention() {
        let plan = attention_plan(cancel);
        let (b, h, sq, _) = q.dims4()?;
        let sk = k.dim(2)?;
        let _ = materializing_chunk_shape(b, h, sq, sk, plan.budget)?;
        return differentiable_sdpa(q, k, v, scale, plan);
    }
    let policy = dit_attention_policy(q, cancel);
    let accounting = prepare_dit_dense_accounting(q, k, v, cancel)?;
    let out = candle_gen::candle_layers::attention::AttentionOp::attend_sparse(
        q,
        k,
        v,
        scale,
        None,
        policy,
        candle_gen::candle_nn::ops::softmax_last_dim,
        |_q, _k, _v, _scale| Ok(None),
    )?;
    accounting.record()?;
    Ok(out)
}

/// [`sdpa_planned`] at its default scale over packed prompt branches: two attention calls, each
/// priced before any work and recorded at its own size.
pub(crate) fn sdpa_planned_nag(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    nag: AttnNag<'_>,
    cancel: Option<&CancelFlag>,
) -> Result<Tensor> {
    if differentiable_attention() {
        return Err(candle_gen::CandleError::Unsupported(
            "minimax-h3: NAG cannot be combined with training".into(),
        ));
    }
    let [positive, negative] = nag.layout.branch_shapes();
    let accounting = [
        prepare_dit_accounting(q, k, v, positive, cancel)?,
        prepare_dit_accounting(q, k, v, negative, cancel)?,
    ];
    let out = attend_nag(
        "minimax_h3",
        AttnInputs::new(q, k, v).with_nag(nag),
        dit_attention_policy(q, cancel),
    )?;
    for branch in accounting {
        branch.record()?;
    }
    Ok(out)
}

/// The materialized, query-chunked attention fallback over `[B, H, S, D]` (any strides).
///
/// **f32** operands take the shared `sdpa_planned_bhsd` verbatim. **bf16/f16** operands keep the
/// scores, the `scale` and the softmax in f32 and round only the probabilities to the value dtype
/// for `probs · v` — the FlashAttention-2 kernel's numerics (f32 `S`, f32 softmax, half `P`, f32
/// GEMM accumulation), so both CUDA routes share them. MLX's fused SDPA likewise never rounds the
/// scores (SW-7091).
///
/// The half-dtype score path this replaces rounded `q·kᵀ` to bf16, rounded again on `· scale`, and
/// softmaxed those: bf16 keeps 8 mantissa bits, so a logit of 16 carries an absolute error up to
/// 1/16, a ~6% error in its probability, on every key of every layer. The CUDA DiT gate (built
/// without `flash-attn`, so on this route) measured a step-3 block-49 residual error of rel-L2
/// 2.0e-1 against the float32 diffusers reference of the published MiniMax-H3-Image DiT, twice
/// MLX's 9.9e-2 on the same inputs, with the two backends level through block 24.
///
/// Memory: `kᵀ` is held once at f32 (twice its half-dtype copy) and each query chunk is upcast on
/// its own; per score element at most 8 bytes are live (f32 scores + f32 probabilities, then f32 +
/// half probabilities), inside the 16 bytes per score `h3_memory::window` prices for this route.
fn sdpa_materialized(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    plan: AttentionPlan<'_>,
    refusal: candle_gen::FlashRefusal,
) -> Result<Tensor> {
    if q.dtype() == DType::F32 {
        // Routed (and counted) by the shared helper; f32 never takes the fused kernel.
        return candle_gen::attention::sdpa_planned_bhsd(
            q,
            k,
            v,
            scale,
            None,
            candle_gen::candle_nn::ops::softmax_last_dim,
            plan,
        );
    }
    candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_f32_scores(
        q,
        k,
        v,
        scale,
        plan,
        Some(refusal),
    )
}

/// Perturbed-Attention Guidance (PAG) over `[B, H, Sq, D]` (`SW-7175`): the shared op's
/// pre-sliced [`AttnPerturbation::PagPrefix`] owns the row partition on every route
/// ([`AttentionOp::attend_bhsd_pag`] on the fused / f32 route, [`AttentionOp::attend_with_kernel`]
/// with MiniMax-H3's own kernel otherwise), preserving SW-7091 half-dtype `f32`-score fallback,
/// `force_materialized_attention()`, `differentiable_attention()`, and `AttentionExecutionReport`.
pub(crate) fn sdpa_planned_pag(
    q_prefix: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    prefix_len: usize,
    cancel: Option<&CancelFlag>,
) -> Result<Tensor> {
    let plan = attention_plan(cancel);
    let (b, h, sq, _) = q_prefix.dims4()?;
    let sk = k.dim(2)?;
    let (query_rows, score_elements) = materializing_chunk_shape(b, h, sq, sk, plan.budget)?;
    // The prefix rows attend through `kernel`; the rows after it take their values.
    let pag = |kernel: &mut dyn FnMut(AttnInputs<'_>) -> Result<Tensor>| -> Result<Tensor> {
        AttentionOp::attend_with_kernel(
            AttnInputs::new(q_prefix, k, v),
            AttnPolicy::dense()
                .with_plan(plan)
                .with_perturbation(AttnPerturbation::PagPrefix { prefix_len }),
            kernel,
        )
    };
    if differentiable_attention() {
        return pag(&mut |rows| differentiable_sdpa(rows.q, rows.k, rows.v, scale, plan));
    }
    let force_materialized = force_materialized_attention();
    let kernel = if force_materialized {
        candle_gen::AttentionKernel::Budgeted(candle_gen::FlashRefusal::Materialized)
    } else {
        candle_gen::fused_attention::route_attention_kernel(q_prefix, k, v, None)
    };
    let materialized = matches!(kernel, candle_gen::AttentionKernel::Budgeted(_));
    let out = if let candle_gen::AttentionKernel::Budgeted(refusal) = kernel {
        if q_prefix.dtype() != DType::F32 || force_materialized {
            pag(&mut |rows| sdpa_materialized(rows.q, rows.k, rows.v, scale, plan, refusal))?
        } else {
            candle_gen::execution::policy("attention_budget", format!("{:?}", plan.budget).into());
            AttentionOp::attend_bhsd_pag(
                q_prefix,
                k,
                v,
                scale,
                prefix_len,
                None,
                candle_gen::candle_nn::ops::softmax_last_dim,
                plan,
            )?
        }
    } else {
        candle_gen::execution::policy("attention_budget", format!("{:?}", plan.budget).into());
        AttentionOp::attend_bhsd_pag(
            q_prefix,
            k,
            v,
            scale,
            prefix_len,
            None,
            candle_gen::candle_nn::ops::softmax_last_dim,
            plan,
        )?
    };
    record_attention_execution(
        materialized,
        if materialized { query_rows } else { sq as u64 },
        if materialized { score_elements } else { 0 },
    )?;
    Ok(out)
}

/// Masked TE attention always uses the shared materializing plan. Record its actual largest
/// completed query chunk only after the entire operation succeeds, just like unmasked attention.
#[allow(dead_code)]
pub(crate) fn sdpa_masked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: &Tensor,
) -> Result<Tensor> {
    let plan = attention_plan(None);
    let (b, h, sq, _) = q.dims4()?;
    let (query_rows, score_elements) = materializing_chunk_shape(b, h, sq, k.dim(2)?, plan.budget)?;
    let out = candle_gen::attention::sdpa_planned_bhsd(
        q,
        k,
        v,
        scale,
        Some(mask),
        candle_gen::candle_nn::ops::softmax_last_dim,
        plan,
    )?;
    record_attention_execution(true, query_rows, score_elements)?;
    tracing::debug!(
        route = "materialized-query-chunked",
        masked = true,
        query_rows,
        score_elements,
        budget_score_elements = plan.budget.max_score_elements(),
        "minimax-h3: completed attention route"
    );
    Ok(out)
}

/// Derive the executed chunk maximum using the same planner as shared SDPA. A ragged last
/// chunk cannot exceed the first chunk; an all-rows call reports its actual size, not the budget.
pub(crate) fn materializing_chunk_shape(
    b: usize,
    h: usize,
    sq: usize,
    sk: usize,
    budget: AttentionBudget,
) -> Result<(u64, u64)> {
    let row = b
        .checked_mul(h)
        .and_then(|v| v.checked_mul(sk))
        .ok_or_else(|| candle_gen::CandleError::Msg("H3 attention row size overflow".into()))?;
    if row == 0 || sq == 0 || row as u64 > budget.max_score_elements() {
        return Err(candle_gen::CandleError::Msg(
            "H3 minimum materializing attention row exceeds selected workspace budget".into(),
        ));
    }
    let query_rows = budget.query_block_rows(row as u64, sq as u64);
    let score_elements = query_rows
        .checked_mul(row as u64)
        .ok_or_else(|| candle_gen::CandleError::Msg("H3 attention chunk size overflow".into()))?;
    Ok((query_rows, score_elements))
}

pub(crate) fn record_attention_execution(
    materialized: bool,
    query_rows: u64,
    score_elements: u64,
) -> Result<()> {
    ATTENTION_EXECUTION.with(|r| {
        let mut current = r.borrow_mut();
        let mut next = *current;
        let counter = if materialized {
            &mut next.materialized_calls
        } else {
            &mut next.flash_calls
        };
        *counter = counter.checked_add(1).ok_or_else(|| {
            candle_gen::CandleError::Msg("H3 attention execution counter overflow".into())
        })?;
        next.maximum_query_rows = next.maximum_query_rows.max(query_rows);
        next.maximum_materialized_score_elements =
            next.maximum_materialized_score_elements.max(score_elements);
        *current = next;
        Ok(())
    })
}

/// The exact score-element allowance shared by CUDA admission, masked TE attention and FFN
/// chunking. A selected smaller allowance is honored; a larger value cannot weaken the
/// production fallback's bound. This is a byte bound, independent of measurement provenance.
pub fn attention_budget() -> AttentionBudget {
    #[cfg(test)]
    if let Some(budget) = ATTENTION_BUDGET_OVERRIDE.with(|b| b.get()) {
        return budget;
    }
    attention_budget_for_context(crate::memory_strategy::active_context().as_ref())
}

pub fn attention_budget_for_context(
    context: Option<&candle_gen::gen_core::MemoryRunContext>,
) -> AttentionBudget {
    let default = candle_gen::gen_core::veda::workspace::CUDA_DENSE_SCORE_ELEMENTS;
    let elements = context
        .and_then(|c| c.selection.parameters.attention_chunk_size)
        .map(u64::from)
        .unwrap_or(default)
        .min(default)
        .max(1);
    AttentionBudget::from_score_elements(elements, false)
}

/// Request-scoped observations; only successfully completed attention calls are counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionExecutionReport {
    pub flash_calls: u64,
    pub materialized_calls: u64,
    pub maximum_query_rows: u64,
    pub maximum_materialized_score_elements: u64,
}
thread_local! {
    static ATTENTION_EXECUTION: std::cell::RefCell<AttentionExecutionReport> = std::cell::RefCell::default();
}
pub fn reset_attention_execution_report() {
    ATTENTION_EXECUTION.with(|r| *r.borrow_mut() = Default::default());
}
pub fn attention_execution_report() -> AttentionExecutionReport {
    ATTENTION_EXECUTION.with(|r| *r.borrow())
}

thread_local! {
    static DIFFERENTIABLE_ATTENTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static COMPOSABLE_TRAINING_ATTENTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(test)]
    static ATTENTION_BUDGET_OVERRIDE: std::cell::Cell<Option<AttentionBudget>> =
        const { std::cell::Cell::new(None) };
    #[cfg(test)]
    static FORCE_MATERIALIZED_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_attention_budget<T>(budget: AttentionBudget, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<AttentionBudget>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ATTENTION_BUDGET_OVERRIDE.set(self.0);
        }
    }
    let _restore = Restore(ATTENTION_BUDGET_OVERRIDE.replace(Some(budget)));
    f()
}

#[cfg(test)]
pub(crate) fn with_force_materialized_attention<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_MATERIALIZED_OVERRIDE.set(self.0);
        }
    }
    let _restore = Restore(FORCE_MATERIALIZED_OVERRIDE.replace(Some(enabled)));
    f()
}

/// Inside [`with_differentiable_attention`], take the unbounded composable softmax attention
/// instead of the bounded owner — the reference the real-weights gate compares the owner's
/// backward with, block by block (SW-7098). Test-only.
#[cfg(test)]
pub(crate) fn with_composable_training_attention<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            COMPOSABLE_TRAINING_ATTENTION.set(self.0);
        }
    }
    let _restore = Restore(COMPOSABLE_TRAINING_ATTENTION.replace(true));
    f()
}

/// Run `f` with every DiT attention on this thread differentiable and bounded by design
/// (SW-7098): [`differentiable_sdpa`]. The fused FlashAttention kernel and `softmax_last_dim` have
/// no backward. The previous setting is restored on exit, panics included.
pub(crate) fn with_differentiable_attention<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIFFERENTIABLE_ATTENTION.set(self.0);
        }
    }
    let _restore = Restore(DIFFERENTIABLE_ATTENTION.replace(true));
    f()
}

fn differentiable_attention() -> bool {
    DIFFERENTIABLE_ATTENTION.get()
}

/// The training attention: the shared standard-softmax training SDPA
/// ([`candle_gen::fused_attention::training_sdpa_standard_bhsd`]), whose reference owner keeps only
/// q / k / v and the output in the graph and recomputes the probabilities per query tile in the
/// backward, so no call ever holds more than
/// [`candle_gen::fused_attention::TRAINING_SCORE_TILE_ELEMENTS`] scores and no block retains its
/// `[heads, S, S]` scores. The operands are taken to float32 first, so the scores and the softmax
/// stay in float32 as on the render's materialized route ([`sdpa_materialized`]).
fn differentiable_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    plan: AttentionPlan<'_>,
) -> Result<Tensor> {
    let dtype = q.dtype();
    if COMPOSABLE_TRAINING_ATTENTION.get() {
        let out = candle_gen::attention::sdpa_planned_bhsd_materialized(
            &q.to_dtype(DType::F32)?,
            &k.to_dtype(DType::F32)?,
            &v.to_dtype(DType::F32)?,
            scale,
            None,
            |s| candle_gen::candle_nn::ops::softmax(s, D::Minus1),
            plan,
        )?;
        return Ok(out.to_dtype(dtype)?);
    }
    // Inert unless a manual profiling scope is active (SW-F369). This times the forward only;
    // the owner's recomputed backward runs inside the checkpointed segment's backward span.
    // The inner `Result` keeps the owner's typed errors (a cancellation stays `Canceled`).
    let out = candle_gen::train::profile::span("attention_forward", q.device(), || {
        Ok(candle_gen::fused_attention::training_sdpa_standard_bhsd(
            &q.to_dtype(DType::F32)?,
            &k.to_dtype(DType::F32)?,
            &v.to_dtype(DType::F32)?,
            scale,
            None,
            plan,
        ))
    })??;
    Ok(out.to_dtype(dtype)?)
}

fn force_materialized_attention() -> bool {
    #[cfg(test)]
    if let Some(enabled) = FORCE_MATERIALIZED_OVERRIDE.with(|f| f.get()) {
        return enabled;
    }
    #[cfg(any(test, feature = "model-inference-proof"))]
    {
        std::env::var("SCENEWORKS_H3_ATTENTION_ROUTE").is_ok_and(|route| route == "materialized")
    }
    #[cfg(not(any(test, feature = "model-inference-proof")))]
    {
        false
    }
}

/// The bounded fallback plan carries cancellation between query chunks.
pub(crate) fn attention_plan(cancel: Option<&CancelFlag>) -> AttentionPlan<'_> {
    let plan = AttentionPlan::budgeted(attention_budget());
    match cancel {
        Some(c) => plan.with_cancel(c),
        None => plan,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    /// The PAG composition this crate carried until SW-F405 (the attended prefix through
    /// MiniMax-H3's differentiable or materialized kernel, concatenated with the value rows after
    /// it), kept verbatim as the oracle of the shared pre-sliced `PagPrefix` row partition.
    fn retired_sdpa_planned_pag(
        q_prefix: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        prefix_len: usize,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        let plan = attention_plan(cancel);
        let (b, h, sq, _) = q_prefix.dims4()?;
        let sk = k.dim(2)?;
        let (query_rows, score_elements) = materializing_chunk_shape(b, h, sq, sk, plan.budget)?;
        if differentiable_attention() {
            let out_prefix = differentiable_sdpa(q_prefix, k, v, scale, plan)?;
            let v_suffix = v.narrow(2, prefix_len, sk - prefix_len)?;
            return Ok(Tensor::cat(&[&out_prefix, &v_suffix], 2)?);
        }
        let force_materialized = force_materialized_attention();
        let kernel = if force_materialized {
            candle_gen::AttentionKernel::Budgeted(candle_gen::FlashRefusal::Materialized)
        } else {
            candle_gen::fused_attention::route_attention_kernel(q_prefix, k, v, None)
        };
        let materialized = matches!(kernel, candle_gen::AttentionKernel::Budgeted(_));
        let out = if let candle_gen::AttentionKernel::Budgeted(refusal) = kernel {
            if q_prefix.dtype() != DType::F32 || force_materialized {
                let out_prefix = sdpa_materialized(q_prefix, k, v, scale, plan, refusal)?;
                let v_suffix = v.narrow(2, prefix_len, sk - prefix_len)?;
                Tensor::cat(&[&out_prefix, &v_suffix], 2)?
            } else {
                candle_gen::execution::policy(
                    "attention_budget",
                    format!("{:?}", plan.budget).into(),
                );
                candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_pag(
                    q_prefix,
                    k,
                    v,
                    scale,
                    prefix_len,
                    None,
                    candle_gen::candle_nn::ops::softmax_last_dim,
                    plan,
                )?
            }
        } else {
            candle_gen::execution::policy("attention_budget", format!("{:?}", plan.budget).into());
            candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_pag(
                q_prefix,
                k,
                v,
                scale,
                prefix_len,
                None,
                candle_gen::candle_nn::ops::softmax_last_dim,
                plan,
            )?
        };
        record_attention_execution(
            materialized,
            if materialized { query_rows } else { sq as u64 },
            if materialized { score_elements } else { 0 },
        )?;
        Ok(out)
    }

    /// The shared row partition is bit-identical to the retired composition on every route
    /// (differentiable, composable training, forced materialized, the half-dtype `f32`-score
    /// fallback, and the unchanged `attend_bhsd_pag` route), unbounded and query-chunked, with
    /// the same attention execution report.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_prefix_is_bit_identical_to_the_retired_private_composition() {
        let dev = Device::Cpu;
        let (b, h, seq, prefix, d) = (1usize, 2usize, 9usize, 5usize, 16usize);
        let scale = 1.0 / (d as f64).sqrt();
        let bits = |t: &Tensor| -> Vec<u32> {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        type Route = fn(
            &dyn Fn() -> (Tensor, AttentionExecutionReport),
        ) -> (Tensor, AttentionExecutionReport);
        let routes: [(&str, Route); 4] = [
            ("default", |f| f()),
            ("differentiable", |f| with_differentiable_attention(f)),
            ("composable", |f| {
                with_differentiable_attention(|| with_composable_training_attention(f))
            }),
            ("materialized", |f| {
                with_force_materialized_attention(true, f)
            }),
        ];
        for dtype in [DType::F32, DType::F16] {
            let random = |s: usize| {
                Tensor::randn(0f32, 1f32, (b, h, s, d), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let (q, k, v) = (random(prefix), random(seq), random(seq));
            for budget in [None, Some(AttentionBudget::from_score_elements(40, false))] {
                for (route, run) in routes {
                    let call = |retired: bool| {
                        let body = || {
                            reset_attention_execution_report();
                            let out = if retired {
                                retired_sdpa_planned_pag(&q, &k, &v, scale, prefix, None)
                            } else {
                                __model_proof_output!(sdpa_planned_pag(
                                    &q, &k, &v, scale, prefix, None
                                ))
                            };
                            (out.unwrap(), attention_execution_report())
                        };
                        match budget {
                            Some(budget) => with_attention_budget(budget, || run(&body)),
                            None => run(&body),
                        }
                    };
                    let (retired, retired_report) = call(true);
                    let (shared, shared_report) = call(false);
                    let case = format!("{dtype:?} {budget:?} {route}");
                    assert_eq!(retired.dims(), shared.dims(), "{case}");
                    assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                    assert_eq!(bits(&retired), bits(&shared), "{case}");
                    assert_eq!(retired_report, shared_report, "{case}");
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED nn::tests::shared_pag_prefix_is_bit_identical_to_the_retired_private_composition"
        );
    }

    #[test]
    fn materializing_receipt_uses_actual_chunk_extent_and_refuses_unbounded_rows() {
        let budget = AttentionBudget::from_score_elements(50, false);
        // [B=1,H=2,Q=10,K=7]: 3-row chunks plus a one-row tail, not 50 score elements.
        assert_eq!(
            materializing_chunk_shape(1, 2, 10, 7, budget).unwrap(),
            (3, 42)
        );
        assert_eq!(
            materializing_chunk_shape(1, 2, 2, 7, budget).unwrap(),
            (2, 28)
        );
        assert!(materializing_chunk_shape(1, 8, 2, 7, budget).is_err());
        assert!(materializing_chunk_shape(usize::MAX, 2, 2, 7, budget).is_err());
        assert!(materializing_chunk_shape(1, 2, 0, 7, budget).is_err());
        assert!(materializing_chunk_shape(1, 2, 2, 0, budget).is_err());
    }

    #[test]
    fn attention_receipt_counter_overflow_does_not_partially_update_the_report() {
        reset_attention_execution_report();
        record_attention_execution(true, 3, 42).unwrap();
        record_attention_execution(false, 10, 0).unwrap();
        assert_eq!(
            attention_execution_report(),
            AttentionExecutionReport {
                flash_calls: 1,
                materialized_calls: 1,
                maximum_query_rows: 10,
                maximum_materialized_score_elements: 42,
            }
        );
        ATTENTION_EXECUTION.with(|r| r.borrow_mut().materialized_calls = u64::MAX);
        let before = attention_execution_report();
        assert!(record_attention_execution(true, 100, 1000).is_err());
        assert_eq!(attention_execution_report(), before);
        reset_attention_execution_report();
    }

    /// The request flag reaches the plan the budgeted fallback checks between query chunks.
    #[test]
    fn the_attention_plan_carries_the_request_cancel_flag() {
        let cancel = CancelFlag::new();
        assert!(!attention_plan(Some(&cancel)).is_cancelled());
        cancel.cancel();
        assert!(attention_plan(Some(&cancel)).is_cancelled());
        assert!(!attention_plan(None).is_cancelled());
    }

    /// On the CPU the dispatcher refuses the fused kernel, so `sdpa_planned` is the budgeted path
    /// verbatim — strided `[B, H, S, D]` views included (the DiT now passes transposes, not copies).
    #[test]
    fn sdpa_planned_on_cpu_is_the_budgeted_path_for_strided_views() {
        let dev = Device::Cpu;
        let bshd = |seed: f32| {
            Tensor::arange(0f32, 2.0 * 6.0 * 8.0, &dev)
                .unwrap()
                .affine(0.01, f64::from(seed))
                .unwrap()
                .sin()
                .unwrap()
                .reshape((1, 6, 2, 8))
                .unwrap()
        };
        let (q, k, v) = (bshd(0.1), bshd(0.7), bshd(1.3));
        let (qh, kh, vh) = (
            q.transpose(1, 2).unwrap(),
            k.transpose(1, 2).unwrap(),
            v.transpose(1, 2).unwrap(),
        );
        assert!(!qh.is_contiguous());
        assert!(matches!(
            candle_gen::fused_attention::select_attention_kernel(&qh, &kh, &vh, None),
            candle_gen::AttentionKernel::Budgeted(_)
        ));
        let got = sdpa_planned(&qh, &kh, &vh, 0.35, None).unwrap();
        let want = candle_gen::sdpa_budgeted_bhsd_materialized(
            &qh.contiguous().unwrap(),
            &kh.contiguous().unwrap(),
            &vh.contiguous().unwrap(),
            0.35,
            None,
            candle_gen::candle_nn::ops::softmax_last_dim,
            candle_gen::ATTN_SCORES_BUDGET,
        )
        .unwrap();
        assert_eq!(flat(&got), flat(&want));
    }

    #[test]
    fn nag_attention_is_recorded_once_per_branch_and_refuses_training_and_unbounded_rows() {
        use candle_gen::gen_core::nag::{NagLayout, NagSpan};
        let dev = Device::Cpu;
        let layout = NagLayout::joint([
            NagSpan::positive(3),
            NagSpan::shared(4),
            NagSpan::target(2),
            NagSpan::negative(2),
        ])
        .unwrap();
        let config = candle_gen::gen_core::NagConfig {
            negative_prompt: "blur".into(),
            ..Default::default()
        };
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        let wave = |step: f32| {
            let values: Vec<f32> = (0..2 * 11 * 4).map(|i| (i as f32 * step).sin()).collect();
            Tensor::from_vec(values, (1, 2, 11, 4), &dev).unwrap()
        };
        let (q, k, v) = (wave(0.37), wave(0.59), wave(0.83));
        let run = |elements: u64| {
            reset_attention_execution_report();
            let budget = AttentionBudget::from_score_elements(elements, false);
            let out = with_attention_budget(budget, || sdpa_planned_nag(&q, &k, &v, nag, None));
            (out, attention_execution_report())
        };
        // Two heads: the positive branch reads 9 keys in 18-element query rows, the negative one 8
        // keys in 16-element rows.
        let (out, report) = run(37);
        assert_eq!(
            report,
            AttentionExecutionReport {
                materialized_calls: 2,
                maximum_query_rows: 2,
                maximum_materialized_score_elements: 36,
                ..Default::default()
            }
        );
        let rows = |x: &Tensor, rows: usize| x.narrow(2, 0, rows).unwrap();
        let positive = sdpa_planned(&rows(&q, 9), &rows(&k, 9), &rows(&v, 9), 0.5, None).unwrap();
        assert_eq!(flat(&rows(&out.unwrap(), 7)), flat(&rows(&positive, 7)));

        // The budget holds a row of each branch, never of both prompts together.
        let (out, report) = run(18);
        out.unwrap();
        assert_eq!(report.maximum_materialized_score_elements, 18);
        let (out, report) = run(17);
        assert!(out.is_err());
        assert_eq!(report, AttentionExecutionReport::default());

        with_differentiable_attention(|| {
            assert!(matches!(
                run(37).0,
                Err(candle_gen::CandleError::Unsupported(_))
            ));
        });
    }

    /// SW-7091: half-dtype attention keeps its scores and softmax in f32. The CPU backend has no
    /// bf16 GEMM, so this runs f16 with logits large enough that an f16 score's rounding step
    /// moves the softmax: the old half-score route lands far from the f32
    /// computation over the same rounded operands, while this route stays at the half
    /// probabilities' own rounding — single-pass and query-chunked alike.
    #[test]
    fn half_attention_computes_its_scores_in_f32() {
        let dev = Device::Cpu;
        let bhsd = |seed: f64, gain: f64| {
            Tensor::arange(0f32, 2.0 * 9.0 * 16.0, &dev)
                .unwrap()
                .affine(0.37, seed)
                .unwrap()
                .sin()
                .unwrap()
                .affine(gain, 0.0)
                .unwrap()
                .reshape((1, 2, 9, 16))
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        let (q, k, v) = (bhsd(0.1, 6.0), bhsd(0.7, 6.0), bhsd(1.3, 1.0));
        let scale = 0.25;
        let f32_of = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
        let want = flat(
            &candle_gen::candle_nn::ops::softmax_last_dim(
                &(f32_of(&q).matmul(&f32_of(&k).t().unwrap()).unwrap() * scale).unwrap(),
            )
            .unwrap()
            .matmul(&f32_of(&v))
            .unwrap(),
        );
        let err = |got: &Tensor| {
            flat(&f32_of(got))
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        };
        let half_scores = candle_gen::attention::sdpa_planned_bhsd_materialized(
            &q,
            &k,
            &v,
            scale,
            None,
            candle_gen::candle_nn::ops::softmax_last_dim,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(1 << 20, false)),
        )
        .unwrap();
        let whole = sdpa_materialized(
            &q,
            &k,
            &v,
            scale,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(1 << 20, false)),
            candle_gen::FlashRefusal::Materialized,
        )
        .unwrap();
        // 2 heads x 9 keys = 18 elements per query row: 2-row chunks plus a one-row tail.
        let chunked = sdpa_materialized(
            &q,
            &k,
            &v,
            scale,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(36, false)),
            candle_gen::FlashRefusal::Materialized,
        )
        .unwrap();
        assert_eq!(whole.dtype(), DType::F16);
        let (old, new, chunk) = (err(&half_scores), err(&whole), err(&chunked));
        println!("max |error|: half scores {old:.3e}, f32 scores {new:.3e}, chunked {chunk:.3e}");
        assert!(
            new < 2e-3 && chunk < 2e-3,
            "f32 scores: {new:.3e} / chunked {chunk:.3e}"
        );
        assert!(
            old > 4.0 * new,
            "half scores {old:.3e} vs f32 scores {new:.3e}"
        );

        let cancel = CancelFlag::new();
        cancel.cancel();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(36, false))
            .with_cancel(&cancel);
        assert!(matches!(
            sdpa_materialized(
                &q,
                &k,
                &v,
                scale,
                plan,
                candle_gen::FlashRefusal::Materialized
            ),
            Err(candle_gen::CandleError::Canceled)
        ));
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    #[test]
    fn weightless_rms_normalizes_to_unit_mean_square() {
        let x = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 0.0], (1, 4), &Device::Cpu).unwrap();
        let y = rms_weightless(&x, 1e-5).unwrap();
        // rms = sqrt(mean(9,16,0,0)) = 2.5 -> [1.2, 1.6, 0, 0].
        let v = flat(&y);
        assert!(
            (v[0] - 1.2).abs() < 1e-4 && (v[1] - 1.6).abs() < 1e-4,
            "{v:?}"
        );
        let ms: f32 = v.iter().map(|a| a * a).sum::<f32>() / 4.0;
        assert!(
            (ms - 1.0).abs() < 1e-3,
            "mean square should be ~1, got {ms}"
        );
    }

    /// **The epsilon lives INSIDE the square root.** `x / sqrt(mean(x²) + eps)`, never
    /// `x / (sqrt(mean(x²)) + eps)`.
    ///
    /// This is the one sub-percent divergence class no tolerance in this crate can adjudicate: at
    /// the shipped `norm_eps = 1e-5` the two forms differ by ~5e-6 relative, which
    /// `tests/video_vae_parity.rs` measures at 5.9e-6 through the whole decoder — visible, but
    /// under that suite's 1e-5 bound and four orders under the cross-backend floor. Cosine, norm
    /// and checksum assertions are blind to it by construction.
    ///
    /// So it is pinned structurally instead, against a hand-computed closed form, with an epsilon
    /// large enough that the two placements are unambiguously different numbers. The second half of
    /// the test is the load-bearing one: it asserts the implementation is NOT the outside-the-root
    /// variant, which is what makes this a gate rather than a restatement.
    #[test]
    fn rms_norm_puts_epsilon_inside_the_square_root() {
        let dev = Device::Cpu;
        // mean(x²) = (9 + 16) / 4 = 6.25, so sqrt(ms) = 2.5 exactly.
        let x = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 0.0], (1, 4), &dev).unwrap();
        let eps = 0.25f64;
        let inside = 3.0 / (6.25f32 + 0.25).sqrt();
        let outside = 3.0 / (2.5f32 + 0.25);
        assert!(
            (inside - outside).abs() > 1e-2,
            "the probe must separate the two placements: {inside} vs {outside}"
        );

        for got in [
            flat(&rms_weightless(&x, eps).unwrap())[0],
            flat(&rms_weighted(&x, &Tensor::ones(4, DType::F32, &dev).unwrap(), eps).unwrap())[0],
        ] {
            assert!(
                (got - inside).abs() < 1e-6,
                "epsilon must be added to the MEAN SQUARE before the root: expected {inside}, \
                 got {got}"
            );
            assert!(
                (got - outside).abs() > 1e-2,
                "this is the outside-the-root form ({outside}); no numeric parity gate in this \
                 crate can catch that, so it has to fail here"
            );
        }
    }

    /// The same rule for the decoder's output LayerNorm: `sqrt(var + eps)`, not `sqrt(var) + eps`.
    #[test]
    fn layer_norm_puts_epsilon_inside_the_square_root() {
        let dev = Device::Cpu;
        // [1,2,3,4]: mean 2.5, population variance 1.25.
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &dev).unwrap();
        let w = Tensor::ones(4, DType::F32, &dev).unwrap();
        let b = Tensor::zeros(4, DType::F32, &dev).unwrap();
        let eps = 0.75f64;
        let inside = -1.5 / (1.25f32 + 0.75).sqrt();
        let outside = -1.5 / (1.25f32.sqrt() + 0.75);
        assert!((inside - outside).abs() > 1e-2, "{inside} vs {outside}");

        let got = flat(&layer_norm(&x, &w, &b, eps).unwrap())[0];
        assert!(
            (got - inside).abs() < 1e-6,
            "expected {inside}, got {got} (outside-the-root would be {outside})"
        );
        assert!((got - outside).abs() > 1e-2);
    }

    /// The weighted form must actually apply the weight, per channel.
    #[test]
    fn weighted_rms_applies_the_weight() {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 0.0], (1, 4), &dev).unwrap();
        let w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], 4, &dev).unwrap();
        let plain = flat(&rms_weightless(&x, 1e-5).unwrap());
        let weighted = flat(&rms_weighted(&x, &w, 1e-5).unwrap());
        assert!((weighted[0] - plain[0]).abs() < 1e-6);
        assert!((weighted[1] - plain[1] * 2.0).abs() < 1e-5);
    }

    /// LayerNorm centres AND scales — an RMSNorm would leave the mean alone.
    #[test]
    fn layer_norm_centres_and_scales() {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &dev).unwrap();
        let w = Tensor::ones(4, DType::F32, &dev).unwrap();
        let b = Tensor::zeros(4, DType::F32, &dev).unwrap();
        let y = flat(&layer_norm(&x, &w, &b, 1e-5).unwrap());
        let mean: f32 = y.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "layer norm must centre: {mean}");
        // Population variance of [1,2,3,4] is 1.25, so the first entry is (1-2.5)/sqrt(1.25).
        assert!((y[0] - (-1.5 / 1.25f32.sqrt())).abs() < 1e-4, "{y:?}");
    }

    /// `linear` handles a rank-5 input, which candle's own `Linear` does not.
    #[test]
    fn linear_projects_a_rank_five_tensor() {
        let dev = Device::Cpu;
        let x = Tensor::ones((1, 2, 3, 4, 5), DType::F32, &dev).unwrap();
        let w = Tensor::ones((7, 5), DType::F32, &dev).unwrap();
        let b = Tensor::zeros(7, DType::F32, &dev).unwrap();
        let y = linear(&x, &w, &b).unwrap();
        assert_eq!(y.dims(), &[1, 2, 3, 4, 7]);
        assert!((flat(&y)[0] - 5.0).abs() < 1e-6);
    }

    /// SW-7092: the SwiGLU's SiLU is the float32 SiLU rounded once to bf16 — element for element —
    /// and that differs from the bf16 `x · sigmoid(x)` somewhere, so the change is observable.
    #[test]
    fn the_f32_silu_rounds_once_to_bf16() {
        let v: Vec<f32> = (0..4096)
            .map(|i| 12.0 * ((i as f32 * 0.618_034 + 0.3).fract() * 2.0 - 1.0))
            .collect();
        let x = Tensor::from_vec(v, 4096, &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let got = silu_f32_rounded(&x).unwrap();
        assert_eq!(got.dtype(), DType::BF16);
        let want = x
            .to_dtype(DType::F32)
            .unwrap()
            .silu()
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let wide = |t: &Tensor| flat(&t.to_dtype(DType::F32).unwrap());
        assert_eq!(wide(&got), wide(&want));
        assert_ne!(wide(&got), wide(&silu(&x).unwrap()));
    }

    #[test]
    fn silu_is_x_times_sigmoid() {
        let x = Tensor::from_vec(vec![0.0f32, 1.0, -1.0], 3, &Device::Cpu).unwrap();
        let y = flat(&silu(&x).unwrap());
        assert!(y[0].abs() < 1e-7);
        assert!((y[1] - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
        assert!((y[2] - -1.0 / (1.0 + 1.0f32.exp())).abs() < 1e-6);
    }

    #[test]
    fn force_materialized_attention_records_materialized_refusal_through_attend_sparse() {
        use candle_gen::candle_layers::attention::{
            attention_path_counts, AttnKernelPreference, FLASH_ATTN_COMPILED,
        };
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

        // Forced materialized route must select `MaterializedF32Scores` and record
        // `FlashRefusal::Materialized` (not `NotCuda` / `NotCompiled`) through `attend_sparse`.
        with_force_materialized_attention(true, || {
            let policy = dit_attention_policy(&q, None);
            assert_eq!(policy.kernel, AttnKernelPreference::MaterializedF32Scores);
            let before = attention_path_counts();
            let out = sdpa_planned(&q, &k, &v, scale, None).unwrap();
            let delta = attention_path_counts().since(&before);
            assert_eq!(out.dtype(), DType::F16);
            assert!(delta.materialized >= 1, "{delta:?}");
            // Verify `sdpa_planned` itself did not emit a NotCuda/NotCompiled refusal:
            // re-check directly against `AttentionOp::attend_sparse` with `policy`.
            let before_direct = attention_path_counts();
            let _ = candle_gen::candle_layers::attention::AttentionOp::attend_sparse(
                &q,
                &k,
                &v,
                scale,
                None,
                policy,
                candle_gen::candle_nn::ops::softmax_last_dim,
                |_q, _k, _v, _s| Ok(None),
            )
            .unwrap();
            let direct_delta = attention_path_counts().since(&before_direct);
            assert!(direct_delta.materialized >= 1, "{direct_delta:?}");
        });

        // Unforced half-dtype route uses `AutoF32Scores` and preserves router refusal attribution.
        with_force_materialized_attention(false, || {
            let policy = dit_attention_policy(&q, None);
            assert_eq!(policy.kernel, AttnKernelPreference::AutoF32Scores);
            let before = attention_path_counts();
            let out = sdpa_planned(&q, &k, &v, scale, None).unwrap();
            let delta = attention_path_counts().since(&before);
            assert_eq!(out.dtype(), DType::F16);
            let expected = if FLASH_ATTN_COMPILED {
                delta.not_cuda
            } else {
                delta.not_compiled
            };
            assert!(expected >= 1, "{delta:?}");
        });
    }
}
