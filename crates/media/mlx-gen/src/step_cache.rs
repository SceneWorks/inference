//! Shared MLX First-Block Cache / TeaCache diffusion step-caching runtime (`SW-7444` / `OPT-17`).
//!
//! Single-owner implementation used by all multi-step MLX DiT families (`wan`, `ltx`, `flux2`,
//! `qwen-image-2-1`, `ideogram`, `sd3`, `mochi`). Zero family crates duplicate caching decisions,
//! residual accounting, CFG branch isolation, lazy-graph materialization, or telemetry recording.
//!
//! # Guarantees
//! - **OFF by default**: when `config` is `None`, [`with_step_cache`] installs no scope and
//!   [`is_active`] returns `false`, preserving the exact untouched block stack.
//! - **Exact zero-skip floor**: when `threshold == 0.0`, [`is_skipping_enabled`] is `false`,
//!   zero steps are skipped (`skipped_steps == 0`), and the uncached block stack runs verbatim
//!   with `0.0` max diff.
//! - **CFG branch isolation**: each forward call within a step receives an independent branch slot
//!   (`0` for cond / batched, `1` for uncond, etc.) so CFG branches never cross-contaminate.
//! - **MLX lazy-graph discipline**: captured residuals (`prev_r0` and `cached_tail`) are explicitly
//!   materialized via [`crate::exec_policy::materialize`] so cached arrays never hold references
//!   to streamed block weights and never defeat memory-ladder rung 4.
//! - **R4 block-streaming compatibility**: [`StepCacheBlockHooks`] returns
//!   [`BlockPreResult::SkipBlock`] for `blocks[1..]` on cache hits, skipping both weight loading
//!   and block execution.

use std::cell::RefCell;
use std::collections::BTreeMap;

use gen_core::block_stack::{
    BlockHookContext, BlockObservationTap, BlockPerturbationAction, BlockPostResult,
    BlockPreResult, BlockStackHooks, ExtraKvPayload,
};
use gen_core::{
    Error as GenError, Result as GenResult, StepCacheConfig, StepCacheDecision,
    StepCachePolicyTracker, StepCacheTelemetry, STEP_CACHE_REL_L1_EPS,
};
use mlx_rs::{ops, Array, Dtype};

use crate::{Error, Result};

/// Relative L1 distance `mean(|cur - prev|) / max(mean(|prev|), eps)` evaluated in f32.
///
/// Returns `Ok(f32::INFINITY)` on shape mismatch and `Ok(0.0)` on empty arrays.
pub fn relative_l1_distance(cur: &Array, prev: &Array) -> Result<f32> {
    if cur.shape() != prev.shape() {
        return Ok(f32::INFINITY);
    }
    if cur.size() == 0 {
        return Ok(0.0);
    }
    let cur_f32 = cur.as_dtype(Dtype::Float32)?;
    let prev_f32 = prev.as_dtype(Dtype::Float32)?;
    let diff = ops::abs(&ops::subtract(&cur_f32, &prev_f32)?)?.mean(None)?;
    let denom = ops::abs(&prev_f32)?.mean(None)?;
    crate::exec_policy::materialize_all([&diff, &denom])?;
    let diff_val = diff.item::<f32>();
    let denom_val = denom.item::<f32>().max(STEP_CACHE_REL_L1_EPS);
    Ok(diff_val / denom_val)
}

#[derive(Clone, Debug)]
enum TailResidual {
    Single(Array),
    Pair(Array, Array),
}

#[derive(Clone, Debug)]
struct BranchTensors {
    prev_r0: Array,
    prev_r0_aux: Option<Array>,
    cached_tail: Option<TailResidual>,
}

/// Pending single-stream capture token returned by [`MlxStepCache::decide_single`].
#[derive(Debug)]
pub struct PendingSingleCapture {
    branch_id: usize,
    cur_r0: Array,
}

/// Decision for a single-stream (or primary-output dual-stream) block stack after block 0.
#[derive(Debug)]
pub enum SingleStepDecision {
    /// Skip `blocks[1..]` and use the returned cached-tail-reconstructed array.
    Skip(Array),
    /// Run `blocks[1..]` and then pass the token to [`MlxStepCache::capture_single`].
    Evaluate(PendingSingleCapture),
}

/// Pending dual-output capture token returned by [`MlxStepCache::decide_pair`].
#[derive(Debug)]
pub struct PendingPairCapture {
    branch_id: usize,
    cur_r0_a: Array,
    cur_r0_b: Array,
}

/// Decision for a dual-output block stack (e.g. LTX joint audio-video) after block 0.
#[derive(Debug)]
pub enum PairStepDecision {
    /// Skip `blocks[1..]` and use the returned `(a_out, b_out)` arrays.
    Skip(Array, Array),
    /// Run `blocks[1..]` and then pass the token to [`MlxStepCache::capture_pair`].
    Evaluate(PendingPairCapture),
}

/// Per-generation MLX step-cache state machine (single-owner array storage + shared
/// [`StepCachePolicyTracker`]).
#[derive(Debug)]
pub struct MlxStepCache {
    tracker: StepCachePolicyTracker,
    branches: BTreeMap<usize, BranchTensors>,
    current_step: usize,
    total_steps: usize,
    next_auto_branch: usize,
}

impl MlxStepCache {
    /// Construct a fresh cache for one generation run.
    pub fn new(config: StepCacheConfig) -> Self {
        Self {
            tracker: StepCachePolicyTracker::new(config),
            branches: BTreeMap::new(),
            current_step: 0,
            total_steps: 0,
            next_auto_branch: 0,
        }
    }

    /// Active configuration.
    pub const fn config(&self) -> StepCacheConfig {
        self.tracker.config()
    }

    /// Whether skipping is enabled (`threshold > 0.0`).
    pub fn is_enabled(&self) -> bool {
        self.tracker.is_enabled()
    }

    /// Declare the zero-based denoise step index and total outer steps for this stage.
    pub fn begin_step(&mut self, step_index: usize, total_steps: usize) {
        self.current_step = step_index;
        self.total_steps = total_steps;
        self.next_auto_branch = 0;
    }

    /// Allocate the next per-step branch slot (e.g. `0` = cond, `1` = uncond).
    pub fn next_branch_id(&mut self) -> usize {
        let id = self.next_auto_branch;
        self.next_auto_branch = self.next_auto_branch.saturating_add(1);
        id
    }

    /// Clear cached residual arrays across all branches (e.g. on MoE expert swap or stage
    /// boundary) while preserving cumulative `skipped_steps` / `evaluated_steps` telemetry.
    pub fn reset_cache(&mut self) {
        self.branches.clear();
        self.tracker.reset_branches();
    }

    /// Record one uncached full evaluation (used when `threshold == 0.0` or `< 2` blocks).
    pub fn record_uncached_eval(&mut self) {
        self.tracker.record_uncached_eval();
    }

    /// Snapshot cumulative telemetry for this run.
    pub const fn telemetry(&self) -> StepCacheTelemetry {
        self.tracker.telemetry()
    }

    /// Decide after block 0 for a single-stream (or primary-output) residual `x_after_b0 - x_in`.
    pub fn decide_single(
        &mut self,
        branch_id: usize,
        x_in: &Array,
        x_after_b0: &Array,
    ) -> Result<SingleStepDecision> {
        let cur_r0 = ops::subtract(
            &x_after_b0.as_dtype(Dtype::Float32)?,
            &x_in.as_dtype(Dtype::Float32)?,
        )?;
        // Materialize block-0 residual immediately so we never keep block-0 weights live in a
        // lazy graph across steps (preserves R4 block streaming).
        crate::exec_policy::materialize(&cur_r0)?;

        let rel_l1 = match self.branches.get(&branch_id) {
            Some(BranchTensors {
                prev_r0,
                cached_tail: Some(TailResidual::Single(tail)),
                ..
            }) if prev_r0.shape() == cur_r0.shape() && tail.shape() == x_after_b0.shape() => {
                Some(relative_l1_distance(&cur_r0, prev_r0)?)
            }
            Some(_) => {
                self.branches.remove(&branch_id);
                self.tracker.reset_branch(branch_id);
                None
            }
            None => None,
        };

        match self.tracker.decide_after_block0(
            self.current_step,
            self.total_steps,
            branch_id,
            rel_l1,
        ) {
            StepCacheDecision::Skip => {
                let tail = match self
                    .branches
                    .get(&branch_id)
                    .and_then(|b| b.cached_tail.as_ref())
                {
                    Some(TailResidual::Single(tail)) => tail.clone(),
                    _ => {
                        return Err(Error::Msg(
                            "step_cache: internal error — Skip decided without cached tail".into(),
                        ));
                    }
                };
                if self.tracker.updates_prev_r0_on_skip() {
                    if let Some(entry) = self.branches.get_mut(&branch_id) {
                        entry.prev_r0 = cur_r0;
                    }
                }
                let out = ops::add(&x_after_b0.as_dtype(Dtype::Float32)?, &tail)?
                    .as_dtype(x_after_b0.dtype())?;
                Ok(SingleStepDecision::Skip(out))
            }
            StepCacheDecision::Evaluate => Ok(SingleStepDecision::Evaluate(PendingSingleCapture {
                branch_id,
                cur_r0,
            })),
        }
    }

    /// Capture and materialize the tail residual `x_after_tail - x_after_b0`.
    pub fn capture_single(
        &mut self,
        pending: PendingSingleCapture,
        x_after_b0: &Array,
        x_after_tail: &Array,
    ) -> Result<()> {
        let tail = ops::subtract(
            &x_after_tail.as_dtype(Dtype::Float32)?,
            &x_after_b0.as_dtype(Dtype::Float32)?,
        )?;
        // Materialize so the cached tail never retains a lazy graph referencing blocks[1..].
        crate::exec_policy::materialize(&tail)?;
        self.branches.insert(
            pending.branch_id,
            BranchTensors {
                prev_r0: pending.cur_r0,
                prev_r0_aux: None,
                cached_tail: Some(TailResidual::Single(tail)),
            },
        );
        self.tracker.mark_branch_cached(pending.branch_id);
        Ok(())
    }

    /// Decide after block 0 for a dual-output block stack (e.g. LTX audio+video `(vx, ax)`).
    pub fn decide_pair(
        &mut self,
        branch_id: usize,
        a_in: &Array,
        b_in: &Array,
        a_after_b0: &Array,
        b_after_b0: &Array,
    ) -> Result<PairStepDecision> {
        let cur_r0_a = ops::subtract(
            &a_after_b0.as_dtype(Dtype::Float32)?,
            &a_in.as_dtype(Dtype::Float32)?,
        )?;
        let cur_r0_b = ops::subtract(
            &b_after_b0.as_dtype(Dtype::Float32)?,
            &b_in.as_dtype(Dtype::Float32)?,
        )?;
        crate::exec_policy::materialize_all([&cur_r0_a, &cur_r0_b])?;

        let rel_l1 = match self.branches.get(&branch_id) {
            Some(BranchTensors {
                prev_r0,
                prev_r0_aux: Some(prev_r0_b),
                cached_tail: Some(TailResidual::Pair(tail_a, tail_b)),
            }) if prev_r0.shape() == cur_r0_a.shape()
                && prev_r0_b.shape() == cur_r0_b.shape()
                && tail_a.shape() == a_after_b0.shape()
                && tail_b.shape() == b_after_b0.shape() =>
            {
                let da = relative_l1_distance(&cur_r0_a, prev_r0)?;
                let db = relative_l1_distance(&cur_r0_b, prev_r0_b)?;
                Some(da.max(db))
            }
            Some(_) => {
                self.branches.remove(&branch_id);
                self.tracker.reset_branch(branch_id);
                None
            }
            None => None,
        };

        match self.tracker.decide_after_block0(
            self.current_step,
            self.total_steps,
            branch_id,
            rel_l1,
        ) {
            StepCacheDecision::Skip => {
                let (tail_a, tail_b) = match self
                    .branches
                    .get(&branch_id)
                    .and_then(|b| b.cached_tail.as_ref())
                {
                    Some(TailResidual::Pair(ta, tb)) => (ta.clone(), tb.clone()),
                    _ => {
                        return Err(Error::Msg(
                            "step_cache: internal error — Skip decided without cached pair tail"
                                .into(),
                        ));
                    }
                };
                if self.tracker.updates_prev_r0_on_skip() {
                    if let Some(entry) = self.branches.get_mut(&branch_id) {
                        entry.prev_r0 = cur_r0_a;
                        entry.prev_r0_aux = Some(cur_r0_b);
                    }
                }
                let out_a = ops::add(&a_after_b0.as_dtype(Dtype::Float32)?, &tail_a)?
                    .as_dtype(a_after_b0.dtype())?;
                let out_b = ops::add(&b_after_b0.as_dtype(Dtype::Float32)?, &tail_b)?
                    .as_dtype(b_after_b0.dtype())?;
                Ok(PairStepDecision::Skip(out_a, out_b))
            }
            StepCacheDecision::Evaluate => Ok(PairStepDecision::Evaluate(PendingPairCapture {
                branch_id,
                cur_r0_a,
                cur_r0_b,
            })),
        }
    }

    /// Capture and materialize the dual-output tail residuals after evaluating `blocks[1..]`.
    pub fn capture_pair(
        &mut self,
        pending: PendingPairCapture,
        a_after_b0: &Array,
        b_after_b0: &Array,
        a_after_tail: &Array,
        b_after_tail: &Array,
    ) -> Result<()> {
        let tail_a = ops::subtract(
            &a_after_tail.as_dtype(Dtype::Float32)?,
            &a_after_b0.as_dtype(Dtype::Float32)?,
        )?;
        let tail_b = ops::subtract(
            &b_after_tail.as_dtype(Dtype::Float32)?,
            &b_after_b0.as_dtype(Dtype::Float32)?,
        )?;
        crate::exec_policy::materialize_all([&tail_a, &tail_b])?;
        self.branches.insert(
            pending.branch_id,
            BranchTensors {
                prev_r0: pending.cur_r0_a,
                prev_r0_aux: Some(pending.cur_r0_b),
                cached_tail: Some(TailResidual::Pair(tail_a, tail_b)),
            },
        );
        self.tracker.mark_branch_cached(pending.branch_id);
        Ok(())
    }
}

thread_local! {
    static ACTIVE_STACK: RefCell<Vec<MlxStepCache>> = const { RefCell::new(Vec::new()) };
}

struct ScopePopGuard;
impl Drop for ScopePopGuard {
    fn drop(&mut self) {
        ACTIVE_STACK.with_borrow_mut(|stack| {
            stack.pop();
        });
    }
}

/// Run `body` under an optional request-scoped [`MlxStepCache`].
///
/// - When `config` is `None`, runs `body` directly with zero overhead and returns `(out, None)`.
/// - When `config` is `Some(cfg)`, installs a fresh attempt-local cache, records its final
///   [`StepCacheTelemetry`] into [`crate::image_execution::step_cache`] and
///   [`crate::video_execution::step_cache`], and returns `(out, Some(telemetry))`.
///   Always pops cleanly on error or panic unwind.
pub fn with_step_cache<T>(
    config: Option<StepCacheConfig>,
    body: impl FnOnce() -> T,
) -> (T, Option<StepCacheTelemetry>) {
    let Some(cfg) = config else {
        return (body(), None);
    };
    ACTIVE_STACK.with_borrow_mut(|stack| {
        stack.push(MlxStepCache::new(cfg));
    });
    let guard = ScopePopGuard;
    let out = body();
    std::mem::forget(guard);
    let telemetry = ACTIVE_STACK.with_borrow_mut(|stack| stack.pop().map(|c| c.telemetry()));
    if let Some(t) = telemetry {
        crate::image_execution::step_cache(t);
        crate::video_execution::step_cache(t);
    }
    (out, telemetry)
}

/// Returns `true` when a request-scoped [`MlxStepCache`] is active on the current thread.
#[inline]
pub fn is_active() -> bool {
    ACTIVE_STACK.with_borrow(|stack| !stack.is_empty())
}

/// Returns `true` when a cache is active AND `threshold > 0.0`.
#[inline]
pub fn is_skipping_enabled() -> bool {
    ACTIVE_STACK.with_borrow(|stack| stack.last().is_some_and(MlxStepCache::is_enabled))
}

/// Notify the active cache (if any) of the current outer denoise step index and total steps.
#[inline]
pub fn begin_step(step_index: usize, total_steps: usize) {
    ACTIVE_STACK.with_borrow_mut(|stack| {
        if let Some(cache) = stack.last_mut() {
            cache.begin_step(step_index, total_steps);
        }
    });
}

/// Reset cached arrays on the active cache (preserving cumulative telemetry counters).
#[inline]
pub fn reset_cache() {
    ACTIVE_STACK.with_borrow_mut(|stack| {
        if let Some(cache) = stack.last_mut() {
            cache.reset_cache();
        }
    });
}

/// Record one uncached full evaluation on the active cache (if any).
#[inline]
pub fn record_uncached_eval() {
    ACTIVE_STACK.with_borrow_mut(|stack| {
        if let Some(cache) = stack.last_mut() {
            cache.record_uncached_eval();
        }
    });
}

fn scoped_next_branch_id() -> usize {
    ACTIVE_STACK.with_borrow_mut(|stack| stack.last_mut().map_or(0, MlxStepCache::next_branch_id))
}

fn scoped_decide_single(
    branch_id: usize,
    x_in: &Array,
    x_after_b0: &Array,
) -> Result<SingleStepDecision> {
    ACTIVE_STACK.with_borrow_mut(|stack| match stack.last_mut() {
        Some(cache) => cache.decide_single(branch_id, x_in, x_after_b0),
        None => Err(Error::Msg(
            "step_cache: scoped_decide_single called without active scope".into(),
        )),
    })
}

fn scoped_capture_single(
    pending: PendingSingleCapture,
    x_after_b0: &Array,
    x_after_tail: &Array,
) -> Result<()> {
    ACTIVE_STACK.with_borrow_mut(|stack| match stack.last_mut() {
        Some(cache) => cache.capture_single(pending, x_after_b0, x_after_tail),
        None => Ok(()),
    })
}

fn scoped_decide_pair(
    branch_id: usize,
    a_in: &Array,
    b_in: &Array,
    a_after_b0: &Array,
    b_after_b0: &Array,
) -> Result<PairStepDecision> {
    ACTIVE_STACK.with_borrow_mut(|stack| match stack.last_mut() {
        Some(cache) => cache.decide_pair(branch_id, a_in, b_in, a_after_b0, b_after_b0),
        None => Err(Error::Msg(
            "step_cache: scoped_decide_pair called without active scope".into(),
        )),
    })
}

fn scoped_capture_pair(
    pending: PendingPairCapture,
    a_after_b0: &Array,
    b_after_b0: &Array,
    a_after_tail: &Array,
    b_after_tail: &Array,
) -> Result<()> {
    ACTIVE_STACK.with_borrow_mut(|stack| match stack.last_mut() {
        Some(cache) => {
            cache.capture_pair(pending, a_after_b0, b_after_b0, a_after_tail, b_after_tail)
        }
        None => Ok(()),
    })
}

/// Run a single-stream block stack (`block 0` + `blocks[1..]`) with active scoped step caching.
pub fn run_single_stream(
    num_blocks: usize,
    x_in: Array,
    run_block0: impl FnOnce(Array) -> Result<Array>,
    run_tail: impl FnOnce(Array) -> Result<Array>,
) -> Result<Array> {
    if !is_active() {
        let after_b0 = run_block0(x_in)?;
        return run_tail(after_b0);
    }
    if !is_skipping_enabled() || num_blocks < 2 {
        record_uncached_eval();
        let after_b0 = run_block0(x_in)?;
        return run_tail(after_b0);
    }
    let branch_id = scoped_next_branch_id();
    let x_after_b0 = run_block0(x_in.clone())?;
    match scoped_decide_single(branch_id, &x_in, &x_after_b0)? {
        SingleStepDecision::Skip(out) => Ok(out),
        SingleStepDecision::Evaluate(pending) => {
            let x_after_tail = run_tail(x_after_b0.clone())?;
            scoped_capture_single(pending, &x_after_b0, &x_after_tail)?;
            Ok(x_after_tail)
        }
    }
}

/// Run a dual-stream block stack where only the primary stream (`img` / `hs`) enters the output
/// head (e.g. SD3, Mochi, FLUX.2 `double_blocks` + `single_blocks`).
pub fn run_pair_primary(
    num_blocks: usize,
    primary_in: Array,
    aux_in: Array,
    run_block0: impl FnOnce(Array, Array) -> Result<(Array, Array)>,
    run_tail: impl FnOnce(Array, Array) -> Result<Array>,
) -> Result<Array> {
    if !is_active() {
        let (p0, a0) = run_block0(primary_in, aux_in)?;
        return run_tail(p0, a0);
    }
    if !is_skipping_enabled() || num_blocks < 2 {
        record_uncached_eval();
        let (p0, a0) = run_block0(primary_in, aux_in)?;
        return run_tail(p0, a0);
    }
    let branch_id = scoped_next_branch_id();
    let (p_after_b0, a_after_b0) = run_block0(primary_in.clone(), aux_in)?;
    match scoped_decide_single(branch_id, &primary_in, &p_after_b0)? {
        SingleStepDecision::Skip(out) => Ok(out),
        SingleStepDecision::Evaluate(pending) => {
            let p_after_tail = run_tail(p_after_b0.clone(), a_after_b0)?;
            scoped_capture_single(pending, &p_after_b0, &p_after_tail)?;
            Ok(p_after_tail)
        }
    }
}

/// [`BlockStackHooks`] adapter for single-array `Array` block stacks (resident AND R4 streamed).
pub struct StepCacheSingleBlockHooks<H> {
    inner: H,
    active: bool,
    skipping_enabled: bool,
    branch_id: usize,
    x_in: Option<Array>,
    x_after_b0: Option<Array>,
    pending: Option<PendingSingleCapture>,
    skip_remaining: bool,
}

impl<H> StepCacheSingleBlockHooks<H> {
    pub fn new(inner: H) -> Self {
        let active = is_active();
        let skipping_enabled = active && is_skipping_enabled();
        Self {
            inner,
            active,
            skipping_enabled,
            branch_id: 0,
            x_in: None,
            x_after_b0: None,
            pending: None,
            skip_remaining: false,
        }
    }
}

impl<H: BlockStackHooks<Array>> BlockStackHooks<Array> for StepCacheSingleBlockHooks<H> {
    type ExtraKv = H::ExtraKv;

    #[inline]
    fn is_inert(&self) -> bool {
        !self.active && self.inner.is_inert()
    }

    fn pre_block(
        &mut self,
        state: Array,
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPreResult<Array>> {
        if self.skip_remaining && ctx.local_index > 0 {
            return Ok(BlockPreResult::SkipBlock(state));
        }
        if self.active && ctx.local_index == 0 {
            if !self.skipping_enabled || ctx.total_blocks < 2 {
                record_uncached_eval();
            } else {
                self.branch_id = scoped_next_branch_id();
                self.x_in = Some(state.clone());
            }
        }
        self.inner.pre_block(state, ctx)
    }

    fn perturb(
        &mut self,
        ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        self.inner.perturb(ctx, policy_action)
    }

    fn extra_kv(
        &mut self,
        state: &Array,
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<Option<ExtraKvPayload<Self::ExtraKv>>> {
        self.inner.extra_kv(state, ctx)
    }

    fn handles_checkpoint(&self) -> bool {
        self.inner.handles_checkpoint()
    }

    fn checkpoint<F>(
        &mut self,
        state: Array,
        ctx: &BlockHookContext<'_>,
        run_block: F,
    ) -> GenResult<Array>
    where
        F: FnMut(Array) -> GenResult<Array>,
    {
        self.inner.checkpoint(state, ctx, run_block)
    }

    fn post_block(
        &mut self,
        state: Array,
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPostResult<Array>> {
        let state = self.inner.post_block(state, ctx)?.into_state();
        if !self.skipping_enabled || ctx.total_blocks < 2 {
            return Ok(BlockPostResult::Continue(state));
        }
        if ctx.local_index == 0 {
            if let Some(x_in) = self.x_in.take() {
                match scoped_decide_single(self.branch_id, &x_in, &state)
                    .map_err(|e| GenError::Msg(e.to_string()))?
                {
                    SingleStepDecision::Skip(out) => {
                        self.skip_remaining = true;
                        return Ok(BlockPostResult::Continue(out));
                    }
                    SingleStepDecision::Evaluate(pending) => {
                        self.pending = Some(pending);
                        self.x_after_b0 = Some(state.clone());
                    }
                }
            }
        } else if ctx.global_index + 1 == ctx.total_blocks {
            if let (Some(pending), Some(x_after_b0)) = (self.pending.take(), self.x_after_b0.take())
            {
                scoped_capture_single(pending, &x_after_b0, &state)
                    .map_err(|e| GenError::Msg(e.to_string()))?;
            }
        }
        Ok(BlockPostResult::Continue(state))
    }

    fn observe(&mut self, tap: BlockObservationTap<'_, Array>) -> GenResult<()> {
        self.inner.observe(tap)
    }

    fn on_window_open(
        &mut self,
        group_index: usize,
        range: std::ops::Range<usize>,
    ) -> GenResult<()> {
        self.inner.on_window_open(group_index, range)
    }

    fn on_window_evict(&mut self, group_index: usize, range: std::ops::Range<usize>) {
        self.inner.on_window_evict(group_index, range);
    }
}

/// [`BlockStackHooks`] adapter for dual-array `(Array, Array)` block stacks where ONLY the first
/// array feeds the output head (SD3 `(img, txt)`, Mochi `(hs, enc_stream)`).
pub struct StepCachePairFirstBlockHooks<H> {
    inner: H,
    active: bool,
    skipping_enabled: bool,
    branch_id: usize,
    x_in: Option<Array>,
    x_after_b0: Option<Array>,
    pending: Option<PendingSingleCapture>,
    skip_remaining: bool,
}

impl<H> StepCachePairFirstBlockHooks<H> {
    pub fn new(inner: H) -> Self {
        let active = is_active();
        let skipping_enabled = active && is_skipping_enabled();
        Self {
            inner,
            active,
            skipping_enabled,
            branch_id: 0,
            x_in: None,
            x_after_b0: None,
            pending: None,
            skip_remaining: false,
        }
    }
}

impl<H: BlockStackHooks<(Array, Array)>> BlockStackHooks<(Array, Array)>
    for StepCachePairFirstBlockHooks<H>
{
    type ExtraKv = H::ExtraKv;

    #[inline]
    fn is_inert(&self) -> bool {
        !self.active && self.inner.is_inert()
    }

    fn pre_block(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPreResult<(Array, Array)>> {
        if self.skip_remaining && ctx.local_index > 0 {
            return Ok(BlockPreResult::SkipBlock(state));
        }
        if self.active && ctx.local_index == 0 {
            if !self.skipping_enabled || ctx.total_blocks < 2 {
                record_uncached_eval();
            } else {
                self.branch_id = scoped_next_branch_id();
                self.x_in = Some(state.0.clone());
            }
        }
        self.inner.pre_block(state, ctx)
    }

    fn perturb(
        &mut self,
        ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        self.inner.perturb(ctx, policy_action)
    }

    fn extra_kv(
        &mut self,
        state: &(Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<Option<ExtraKvPayload<Self::ExtraKv>>> {
        self.inner.extra_kv(state, ctx)
    }

    fn handles_checkpoint(&self) -> bool {
        self.inner.handles_checkpoint()
    }

    fn checkpoint<F>(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
        run_block: F,
    ) -> GenResult<(Array, Array)>
    where
        F: FnMut((Array, Array)) -> GenResult<(Array, Array)>,
    {
        self.inner.checkpoint(state, ctx, run_block)
    }

    fn post_block(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPostResult<(Array, Array)>> {
        let (first, second) = self.inner.post_block(state, ctx)?.into_state();
        if !self.skipping_enabled || ctx.total_blocks < 2 {
            return Ok(BlockPostResult::Continue((first, second)));
        }
        if ctx.local_index == 0 {
            if let Some(x_in) = self.x_in.take() {
                match scoped_decide_single(self.branch_id, &x_in, &first)
                    .map_err(|e| GenError::Msg(e.to_string()))?
                {
                    SingleStepDecision::Skip(out) => {
                        self.skip_remaining = true;
                        return Ok(BlockPostResult::Continue((out, second)));
                    }
                    SingleStepDecision::Evaluate(pending) => {
                        self.pending = Some(pending);
                        self.x_after_b0 = Some(first.clone());
                    }
                }
            }
        } else if ctx.global_index + 1 == ctx.total_blocks {
            if let (Some(pending), Some(x_after_b0)) = (self.pending.take(), self.x_after_b0.take())
            {
                scoped_capture_single(pending, &x_after_b0, &first)
                    .map_err(|e| GenError::Msg(e.to_string()))?;
            }
        }
        Ok(BlockPostResult::Continue((first, second)))
    }

    fn observe(&mut self, tap: BlockObservationTap<'_, (Array, Array)>) -> GenResult<()> {
        self.inner.observe(tap)
    }

    fn on_window_open(
        &mut self,
        group_index: usize,
        range: std::ops::Range<usize>,
    ) -> GenResult<()> {
        self.inner.on_window_open(group_index, range)
    }

    fn on_window_evict(&mut self, group_index: usize, range: std::ops::Range<usize>) {
        self.inner.on_window_evict(group_index, range);
    }
}

/// [`BlockStackHooks`] adapter for dual-output `(Array, Array)` block stacks where BOTH arrays
/// feed output heads (LTX joint audio-video `(vx, ax)`).
pub struct StepCachePairBothBlockHooks<'a, H> {
    inner: &'a mut H,
    active: bool,
    skipping_enabled: bool,
    branch_id: usize,
    in_pair: Option<(Array, Array)>,
    after_b0_pair: Option<(Array, Array)>,
    pending: Option<PendingPairCapture>,
    skip_remaining: bool,
}

impl<'a, H> StepCachePairBothBlockHooks<'a, H> {
    pub fn new(inner: &'a mut H) -> Self {
        let active = is_active();
        let skipping_enabled = active && is_skipping_enabled();
        Self {
            inner,
            active,
            skipping_enabled,
            branch_id: 0,
            in_pair: None,
            after_b0_pair: None,
            pending: None,
            skip_remaining: false,
        }
    }
}

impl<H: BlockStackHooks<(Array, Array)>> BlockStackHooks<(Array, Array)>
    for StepCachePairBothBlockHooks<'_, H>
{
    type ExtraKv = H::ExtraKv;

    #[inline]
    fn is_inert(&self) -> bool {
        !self.active && self.inner.is_inert()
    }

    fn pre_block(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPreResult<(Array, Array)>> {
        if self.skip_remaining && ctx.local_index > 0 {
            return Ok(BlockPreResult::SkipBlock(state));
        }
        if self.active && ctx.local_index == 0 {
            if !self.skipping_enabled || ctx.total_blocks < 2 {
                record_uncached_eval();
            } else {
                self.branch_id = scoped_next_branch_id();
                self.in_pair = Some((state.0.clone(), state.1.clone()));
            }
        }
        self.inner.pre_block(state, ctx)
    }

    fn perturb(
        &mut self,
        ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        self.inner.perturb(ctx, policy_action)
    }

    fn extra_kv(
        &mut self,
        state: &(Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<Option<ExtraKvPayload<Self::ExtraKv>>> {
        self.inner.extra_kv(state, ctx)
    }

    fn handles_checkpoint(&self) -> bool {
        self.inner.handles_checkpoint()
    }

    fn checkpoint<F>(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
        run_block: F,
    ) -> GenResult<(Array, Array)>
    where
        F: FnMut((Array, Array)) -> GenResult<(Array, Array)>,
    {
        self.inner.checkpoint(state, ctx, run_block)
    }

    fn post_block(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPostResult<(Array, Array)>> {
        let (a, b) = self.inner.post_block(state, ctx)?.into_state();
        if !self.skipping_enabled || ctx.total_blocks < 2 {
            return Ok(BlockPostResult::Continue((a, b)));
        }
        if ctx.local_index == 0 {
            if let Some((a_in, b_in)) = self.in_pair.take() {
                match scoped_decide_pair(self.branch_id, &a_in, &b_in, &a, &b)
                    .map_err(|e| GenError::Msg(e.to_string()))?
                {
                    PairStepDecision::Skip(out_a, out_b) => {
                        self.skip_remaining = true;
                        return Ok(BlockPostResult::Continue((out_a, out_b)));
                    }
                    PairStepDecision::Evaluate(pending) => {
                        self.pending = Some(pending);
                        self.after_b0_pair = Some((a.clone(), b.clone()));
                    }
                }
            }
        } else if ctx.global_index + 1 == ctx.total_blocks {
            if let (Some(pending), Some((a0, b0))) =
                (self.pending.take(), self.after_b0_pair.take())
            {
                scoped_capture_pair(pending, &a0, &b0, &a, &b)
                    .map_err(|e| GenError::Msg(e.to_string()))?;
            }
        }
        Ok(BlockPostResult::Continue((a, b)))
    }

    fn observe(&mut self, tap: BlockObservationTap<'_, (Array, Array)>) -> GenResult<()> {
        self.inner.observe(tap)
    }

    fn on_window_open(
        &mut self,
        group_index: usize,
        range: std::ops::Range<usize>,
    ) -> GenResult<()> {
        self.inner.on_window_open(group_index, range)
    }

    fn on_window_evict(&mut self, group_index: usize, range: std::ops::Range<usize>) {
        self.inner.on_window_evict(group_index, range);
    }
}

/// [`BlockStackHooks`] adapter for multi-group DiTs whose leading group operates on
/// `(aux, primary)` (e.g. FLUX.2 `double_blocks` on `(txt, img)`) followed by a trailing single-
/// stream group (`single_blocks`) producing `primary_out`.
pub struct StepCacheDeferredTailPairSecondHooks<H> {
    inner: H,
    active: bool,
    skipping_enabled: bool,
    branch_id: usize,
    primary_in: Option<Array>,
    primary_after_b0: Option<Array>,
    pending: Option<PendingSingleCapture>,
    skip_remaining: bool,
}

impl<H> StepCacheDeferredTailPairSecondHooks<H> {
    pub fn new(inner: H) -> Self {
        let active = is_active();
        let skipping_enabled = active && is_skipping_enabled();
        Self {
            inner,
            active,
            skipping_enabled,
            branch_id: 0,
            primary_in: None,
            primary_after_b0: None,
            pending: None,
            skip_remaining: false,
        }
    }

    /// Returns `true` when block 0 triggered a cache hit and the caller should skip any trailing
    /// block group (e.g. `single_blocks`) and pass the returned primary array straight to the head.
    pub fn was_skipped(&self) -> bool {
        self.skip_remaining
    }

    /// Capture and materialize the combined tail residual `primary_final - primary_after_b0`.
    pub fn capture_final(&mut self, primary_final: &Array) -> Result<()> {
        if let (Some(pending), Some(after_b0)) = (self.pending.take(), self.primary_after_b0.take())
        {
            scoped_capture_single(pending, &after_b0, primary_final)?;
        }
        Ok(())
    }
}

impl<H: BlockStackHooks<(Array, Array)>> BlockStackHooks<(Array, Array)>
    for StepCacheDeferredTailPairSecondHooks<H>
{
    type ExtraKv = H::ExtraKv;

    #[inline]
    fn is_inert(&self) -> bool {
        !self.active && self.inner.is_inert()
    }

    fn pre_block(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPreResult<(Array, Array)>> {
        if self.skip_remaining && ctx.local_index > 0 {
            return Ok(BlockPreResult::SkipBlock(state));
        }
        if self.active && ctx.local_index == 0 {
            if !self.skipping_enabled || ctx.total_blocks < 2 {
                record_uncached_eval();
            } else {
                self.branch_id = scoped_next_branch_id();
                self.primary_in = Some(state.1.clone());
            }
        }
        self.inner.pre_block(state, ctx)
    }

    fn perturb(
        &mut self,
        ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        self.inner.perturb(ctx, policy_action)
    }

    fn extra_kv(
        &mut self,
        state: &(Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<Option<ExtraKvPayload<Self::ExtraKv>>> {
        self.inner.extra_kv(state, ctx)
    }

    fn handles_checkpoint(&self) -> bool {
        self.inner.handles_checkpoint()
    }

    fn checkpoint<F>(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
        run_block: F,
    ) -> GenResult<(Array, Array)>
    where
        F: FnMut((Array, Array)) -> GenResult<(Array, Array)>,
    {
        self.inner.checkpoint(state, ctx, run_block)
    }

    fn post_block(
        &mut self,
        state: (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> GenResult<BlockPostResult<(Array, Array)>> {
        let (aux, primary) = self.inner.post_block(state, ctx)?.into_state();
        if !self.skipping_enabled || ctx.total_blocks < 2 {
            return Ok(BlockPostResult::Continue((aux, primary)));
        }
        if ctx.local_index == 0 {
            if let Some(p_in) = self.primary_in.take() {
                match scoped_decide_single(self.branch_id, &p_in, &primary)
                    .map_err(|e| GenError::Msg(e.to_string()))?
                {
                    SingleStepDecision::Skip(out) => {
                        self.skip_remaining = true;
                        return Ok(BlockPostResult::Continue((aux, out)));
                    }
                    SingleStepDecision::Evaluate(pending) => {
                        self.pending = Some(pending);
                        self.primary_after_b0 = Some(primary.clone());
                    }
                }
            }
        }
        Ok(BlockPostResult::Continue((aux, primary)))
    }

    fn observe(&mut self, tap: BlockObservationTap<'_, (Array, Array)>) -> GenResult<()> {
        self.inner.observe(tap)
    }

    fn on_window_open(
        &mut self,
        group_index: usize,
        range: std::ops::Range<usize>,
    ) -> GenResult<()> {
        self.inner.on_window_open(group_index, range)
    }

    fn on_window_evict(&mut self, group_index: usize, range: std::ops::Range<usize>) {
        self.inner.on_window_evict(group_index, range);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::block_stack::{
        BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, NoopBlockHooks,
    };
    use gen_core::runtime::CancelFlag;
    use gen_core::StepCacheStrategy;

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = ops::abs(ops::subtract(a, b).unwrap()).unwrap();
        let m = ops::max(&diff, None).unwrap();
        crate::exec_policy::materialize(&m).unwrap();
        m.item::<f32>()
    }

    /// Pure arithmetic synthetic block stack (non-learned, weights-free).
    fn synthetic_single_step(
        x_in: &Array,
        step_scale: f32,
        tail_calls: &mut usize,
    ) -> Result<Array> {
        run_single_stream(
            4,
            x_in.clone(),
            |x| Ok(ops::add(&x, Array::from_f32(step_scale))?),
            |x| {
                *tail_calls += 1;
                let mut h = x;
                for block_idx in 1..4 {
                    h = ops::add(&h, Array::from_f32(0.05 * block_idx as f32))?;
                }
                Ok(h)
            },
        )
    }

    #[test]
    fn mlx_zero_threshold_and_none_match_uncached_exactly() {
        let x0 = Array::from_slice(&[1.0f32, -2.0, 0.5, 3.0], &[1, 2, 2]);
        let scales = [1.0f32, 1.01, 1.02, 1.03, 1.04, 1.05];

        let mut baseline_tail_calls = 0usize;
        let (baseline_out, baseline_tel) = with_step_cache(None, || {
            let mut x = x0.clone();
            for (step, &s) in scales.iter().enumerate() {
                begin_step(step, scales.len());
                x = synthetic_single_step(&x, s, &mut baseline_tail_calls).unwrap();
            }
            x
        });
        assert!(baseline_tel.is_none());
        assert_eq!(baseline_tail_calls, scales.len());

        let mut zero_tail_calls = 0usize;
        let (zero_out, zero_tel) =
            with_step_cache(Some(StepCacheConfig::first_block_cache(0.0)), || {
                let mut x = x0.clone();
                for (step, &s) in scales.iter().enumerate() {
                    begin_step(step, scales.len());
                    x = synthetic_single_step(&x, s, &mut zero_tail_calls).unwrap();
                }
                x
            });
        let tel = zero_tel.expect("telemetry recorded when step_cache is Some");
        assert_eq!(tel.skipped_steps, 0);
        assert_eq!(tel.evaluated_steps, scales.len() as u32);
        assert_eq!(zero_tail_calls, scales.len());
        assert_eq!(max_abs_diff(&baseline_out, &zero_out), 0.0);
    }

    #[test]
    fn mlx_positive_threshold_skips_slowly_varying_steps_and_isolates_cfg_branches() {
        let x_cond0 = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2]);
        let x_uncond0 = Array::from_slice(&[-1.0f32, 0.5, -0.5, 2.0], &[1, 2, 2]);

        let cfg = StepCacheConfig {
            threshold: 0.15,
            strategy: StepCacheStrategy::FirstBlockCache,
            first_steps_to_keep: 1,
            last_steps_to_keep: 1,
            max_consecutive_skips: 2,
        };
        let total = 6usize;
        let cond_scales = [1.0f32, 1.02, 1.03, 1.04, 1.05, 1.06];
        let uncond_scales = [1.0f32, 3.0, 0.2, 4.5, 0.1, 2.0];

        let mut cond_tail_calls = 0usize;
        let mut uncond_tail_calls = 0usize;
        let (_, telemetry) = with_step_cache(Some(cfg), || {
            let mut xc = x_cond0.clone();
            let mut xu = x_uncond0.clone();
            for step in 0..total {
                begin_step(step, total);
                xc = synthetic_single_step(&xc, cond_scales[step], &mut cond_tail_calls).unwrap();
                xu = synthetic_single_step(&xu, uncond_scales[step], &mut uncond_tail_calls)
                    .unwrap();
            }
        });
        let tel = telemetry.expect("telemetry must be present");
        assert_eq!(cond_tail_calls, 3);
        assert_eq!(uncond_tail_calls, 6);
        assert_eq!(tel.skipped_steps, 3);
        assert_eq!(tel.evaluated_steps, 9);
    }

    #[test]
    fn mlx_block_stack_hooks_skip_tail_blocks_and_record_telemetry() {
        let layout = BlockStackLayout::single_group(
            "mlx_step_cache_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4),
        );
        let stack = crate::block_stack::MlxBlockStack::new(layout).unwrap();
        let blocks = [0usize, 1, 2, 3];
        let cancel = CancelFlag::default();
        let cfg = StepCacheConfig::tea_cache(0.15);

        let mut executed_tail_blocks = 0usize;
        let (_, telemetry) = with_step_cache(Some(cfg), || {
            let mut x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2]);
            let total = 5usize;
            for step in 0..total {
                begin_step(step, total);
                let mut hooks = StepCacheSingleBlockHooks::new(NoopBlockHooks);
                let (next_x, _diag) = stack
                    .run_resident(
                        0,
                        &blocks,
                        &BlockStackConfig::resident_default(),
                        &cancel,
                        x,
                        &mut hooks,
                        |&idx, state, _kv, _ctx| {
                            if idx > 0 {
                                executed_tail_blocks += 1;
                            }
                            let delta = if idx == 0 {
                                1.0 + 0.01 * step as f32
                            } else {
                                0.1 * idx as f32
                            };
                            Ok(ops::add(&state, Array::from_f32(delta))?)
                        },
                    )
                    .unwrap();
                x = next_x;
            }
        });
        let tel = telemetry.expect("telemetry must be present");
        assert!(tel.skipped_steps > 0, "expected TeaCache to skip steps");
        assert!(
            executed_tail_blocks < 15,
            "expected tail blocks to be skipped, executed {executed_tail_blocks}"
        );
        assert_eq!(
            executed_tail_blocks,
            (tel.evaluated_steps as usize) * 3,
            "every skipped step must execute 0 tail blocks"
        );
    }

    #[test]
    fn mlx_dual_stream_pair_both_and_deferred_tail_hooks_skip_and_reset_cleanly() {
        let layout = BlockStackLayout::single_group(
            "mlx_dual_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::DoubleStream, 3),
        );
        let stack = crate::block_stack::MlxBlockStack::new(layout).unwrap();
        let blocks = [0usize, 1, 2];
        let cancel = CancelFlag::default();

        // 1. PairBoth (LTX AV style): both video and audio streams cached; reset_cache clears
        // residuals between stages while accumulating telemetry.
        let cfg = StepCacheConfig::first_block_cache(0.15);
        let mut av_tail_blocks = 0usize;
        let (_, av_tel) = with_step_cache(Some(cfg), || {
            for stage in 0..2 {
                if stage == 1 {
                    reset_cache();
                }
                let mut vx = Array::from_slice(&[1.0f32, 2.0], &[1, 2]);
                let mut ax = Array::from_slice(&[0.5f32, -1.5], &[1, 2]);
                for step in 0..5 {
                    begin_step(step, 5);
                    let mut inner = NoopBlockHooks;
                    let mut hooks = StepCachePairBothBlockHooks::new(&mut inner);
                    let ((nv, na), _) = stack
                        .run_resident(
                            0,
                            &blocks,
                            &BlockStackConfig::resident_default(),
                            &cancel,
                            (vx, ax),
                            &mut hooks,
                            |&idx, (v, a), _kv, _ctx| {
                                if idx > 0 {
                                    av_tail_blocks += 1;
                                }
                                let dv = if idx == 0 {
                                    1.0 + 0.01 * step as f32
                                } else {
                                    0.2
                                };
                                let da = if idx == 0 {
                                    0.5 + 0.005 * step as f32
                                } else {
                                    0.1
                                };
                                Ok((
                                    ops::add(&v, Array::from_f32(dv))?,
                                    ops::add(&a, Array::from_f32(da))?,
                                ))
                            },
                        )
                        .unwrap();
                    vx = nv;
                    ax = na;
                }
            }
        });
        let av_tel = av_tel.unwrap();
        assert!(
            av_tel.skipped_steps >= 4,
            "expected skips across both stages: {av_tel:?}"
        );
        assert_eq!(av_tel.total_steps(), 10);
        assert_eq!(av_tail_blocks, (av_tel.evaluated_steps as usize) * 2);

        // 2. DeferredTailPairSecond (FLUX.2 double+single style): skips double[1..] AND single_blocks.
        let mut single_group_runs = 0usize;
        let (_, flux_tel) = with_step_cache(Some(cfg), || {
            let mut img = Array::from_slice(&[2.0f32, 4.0], &[1, 2]);
            let txt = Array::from_slice(&[0.5f32, 0.5], &[1, 2]);
            for step in 0..5 {
                begin_step(step, 5);
                let mut hooks = StepCacheDeferredTailPairSecondHooks::new(NoopBlockHooks);
                let ((_t, next_img), _) = stack
                    .run_resident(
                        0,
                        &blocks,
                        &BlockStackConfig::resident_default(),
                        &cancel,
                        (txt.clone(), img),
                        &mut hooks,
                        |&idx, (t, i), _kv, _ctx| {
                            let di = if idx == 0 {
                                1.0 + 0.01 * step as f32
                            } else {
                                0.15
                            };
                            Ok((t, ops::add(&i, Array::from_f32(di))?))
                        },
                    )
                    .unwrap();
                img = if hooks.was_skipped() {
                    next_img
                } else {
                    single_group_runs += 1;
                    let final_img = ops::add(&next_img, Array::from_f32(0.25)).unwrap();
                    hooks.capture_final(&final_img).unwrap();
                    final_img
                };
            }
        });
        let flux_tel = flux_tel.unwrap();
        assert!(flux_tel.skipped_steps > 0);
        assert_eq!(single_group_runs, flux_tel.evaluated_steps as usize);
    }
}
