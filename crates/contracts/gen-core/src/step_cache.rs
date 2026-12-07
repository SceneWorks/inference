//! Explicit user-selected diffusion step caching contract (`SW-7444` / `OPT-17`).
//!
//! Supports First-Block Cache (WaveSpeed-style) and TeaCache relative-L1 residual skipping for
//! multi-step image and video DiTs.
//!
//! # Contract invariants
//! 1. **OFF by default**: [`GenerationRequest::step_cache`](crate::GenerationRequest::step_cache)
//!    defaults to `None`.
//! 2. **Explicit user opt-in ONLY**: completely separate from
//!    [`GenerationMemory`](crate::GenerationMemory), [`MemoryStrategy`](crate::MemoryStrategy),
//!    and [`RouteMemoryContractSpec`](crate::RouteMemoryContractSpec). Admission and memory
//!    strategy selection MUST NEVER auto-enable step caching.
//! 3. **Exact zero-skip floor**: `threshold == 0.0` is valid and MUST skip zero steps, reproducing
//!    exact uncached output. Negative or non-finite thresholds are rejected.
//! 4. **CFG branch isolation**: each evaluation branch (e.g. conditional vs unconditional) tracks
//!    independent cached residuals and consecutive-skip counters so branches never cross-contaminate.
//! 5. **Telemetry**: every run requested with `step_cache: Some(_)` records
//!    [`StepCacheTelemetry`] (`skipped_steps` and `evaluated_steps`) on
//!    [`GenerationReport::step_cache`](crate::GenerationReport::step_cache).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Default number of leading denoise steps always evaluated without caching.
pub const DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP: usize = 1;

/// Default number of trailing denoise steps always evaluated without caching.
pub const DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP: usize = 1;

/// Default cap on consecutive skipped steps per branch before forcing a full evaluation.
pub const DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS: usize = 2;

/// Small epsilon floor for relative-L1 denominator `max(||prev||_1, eps)`.
pub const STEP_CACHE_REL_L1_EPS: f32 = 1e-6;

const fn default_first_steps_to_keep() -> usize {
    DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP
}

const fn default_last_steps_to_keep() -> usize {
    DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP
}

const fn default_max_consecutive_skips() -> usize {
    DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS
}

/// Diffusion step-caching strategy (`SW-7444` / `OPT-17`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepCacheStrategy {
    /// First-Block Cache (WaveSpeed-style): compare the residual delta produced by block 0
    /// against the last fully evaluated step's block-0 residual for the same branch
    /// (`||cur - anchor||_1 / max(||anchor||_1, eps)`). When strictly below `threshold`,
    /// skip `blocks[1..]` and reuse the cached tail residual.
    #[default]
    FirstBlockCache,
    /// TeaCache: accumulate step-to-step relative L1 distance of block-0 residuals
    /// (`accumulated_rel_l1 += ||cur - prev||_1 / max(||prev||_1, eps)`). Skip `blocks[1..]`
    /// while `accumulated_rel_l1 < threshold`; reset the accumulator to `0.0` whenever a step is
    /// fully evaluated.
    TeaCache,
}

impl StepCacheStrategy {
    /// Canonical lowercase name matching serde serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstBlockCache => "first_block_cache",
            Self::TeaCache => "tea_cache",
        }
    }
}

/// Explicit user-selected diffusion step-caching configuration (`SW-7444` / `OPT-17`).
///
/// Output-changing speed optimization for multi-step image and video DiTs.
/// Deliberately separate from [`GenerationMemory`](crate::GenerationMemory) — admission and
/// memory strategy selectors MUST NEVER enable or modify this struct.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepCacheConfig {
    /// Relative-L1 residual delta threshold below which `blocks[1..]` may be skipped.
    ///
    /// - `0.0`: valid; skips zero steps and reproduces exact uncached output.
    /// - `> 0.0`: enables skipping when the strategy's delta criterion is strictly `< threshold`.
    /// - `< 0.0` or non-finite (`NaN`, `±Inf`): rejected by [`Self::validate`].
    #[serde(default)]
    pub threshold: f32,
    /// Caching strategy (`FirstBlockCache` or `TeaCache`).
    #[serde(default)]
    pub strategy: StepCacheStrategy,
    /// Number of leading denoise steps that always evaluate the full block stack (default: `1`).
    #[serde(default = "default_first_steps_to_keep")]
    pub first_steps_to_keep: usize,
    /// Number of trailing denoise steps that always evaluate the full block stack (default: `1`).
    #[serde(default = "default_last_steps_to_keep")]
    pub last_steps_to_keep: usize,
    /// Maximum consecutive skipped steps per branch before forcing a full evaluation (default: `2`).
    #[serde(default = "default_max_consecutive_skips")]
    pub max_consecutive_skips: usize,
}

impl Default for StepCacheConfig {
    fn default() -> Self {
        Self {
            threshold: 0.0,
            strategy: StepCacheStrategy::FirstBlockCache,
            first_steps_to_keep: DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP,
            last_steps_to_keep: DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
            max_consecutive_skips: DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS,
        }
    }
}

impl StepCacheConfig {
    /// Construct a First-Block Cache configuration with default protected-step bounds.
    pub const fn first_block_cache(threshold: f32) -> Self {
        Self {
            threshold,
            strategy: StepCacheStrategy::FirstBlockCache,
            first_steps_to_keep: DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP,
            last_steps_to_keep: DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
            max_consecutive_skips: DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS,
        }
    }

    /// Construct a TeaCache configuration with default protected-step bounds.
    pub const fn tea_cache(threshold: f32) -> Self {
        Self {
            threshold,
            strategy: StepCacheStrategy::TeaCache,
            first_steps_to_keep: DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP,
            last_steps_to_keep: DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
            max_consecutive_skips: DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS,
        }
    }

    /// Returns `true` when step skipping is active (`threshold` is finite and strictly `> 0.0`).
    ///
    /// When `false` (e.g. `threshold == 0.0`), the engine MUST skip zero steps and reproduce exact
    /// uncached output.
    pub fn is_enabled(&self) -> bool {
        self.threshold.is_finite() && self.threshold > 0.0
    }

    /// Exhaustive non-finite float check for [`crate::GenerationRequest::first_nonfinite_float`].
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        let Self {
            threshold,
            strategy: _,
            first_steps_to_keep: _,
            last_steps_to_keep: _,
            max_consecutive_skips: _,
        } = *self;
        if !threshold.is_finite() {
            return Some(("step_cache.threshold", threshold));
        }
        None
    }

    /// Validate configuration invariants. Rejects negative or non-finite thresholds; accepts `0.0`.
    pub fn validate(&self) -> Result<()> {
        if !self.threshold.is_finite() {
            return Err(Error::Msg(format!(
                "step_cache.threshold must be finite (got {})",
                self.threshold
            )));
        }
        if self.threshold < 0.0 {
            return Err(Error::Msg(format!(
                "step_cache.threshold must be >= 0.0 (got {})",
                self.threshold
            )));
        }
        Ok(())
    }
}

/// Observed diffusion step-cache execution summary (`SW-7444` / `OPT-17`).
///
/// Attached to [`GenerationReport::step_cache`](crate::GenerationReport::step_cache) whenever
/// `GenerationRequest::step_cache` was `Some(...)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StepCacheTelemetry {
    /// Strategy requested for this run.
    pub strategy: StepCacheStrategy,
    /// Configured relative-L1 threshold for this run.
    pub threshold: f32,
    /// Number of denoise forward passes where `blocks[1..]` were skipped via cache reuse.
    pub skipped_steps: u32,
    /// Number of denoise forward passes where the full block stack was evaluated.
    pub evaluated_steps: u32,
}

impl StepCacheTelemetry {
    /// Initialize zeroed telemetry for a validated `config`.
    pub const fn new(config: StepCacheConfig) -> Self {
        Self {
            strategy: config.strategy,
            threshold: config.threshold,
            skipped_steps: 0,
            evaluated_steps: 0,
        }
    }

    /// Total forward evaluations + skipped passes observed.
    pub const fn total_steps(&self) -> u32 {
        self.skipped_steps.saturating_add(self.evaluated_steps)
    }

    /// Merge another stage's telemetry counts into this summary.
    pub fn merge(&mut self, other: Self) {
        self.skipped_steps = self.skipped_steps.saturating_add(other.skipped_steps);
        self.evaluated_steps = self.evaluated_steps.saturating_add(other.evaluated_steps);
    }
}

/// Decision returned by [`StepCachePolicyTracker`] after evaluating block 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepCacheDecision {
    /// Skip `blocks[1..]` and reuse the cached tail residual for this branch.
    Skip,
    /// Evaluate `blocks[1..]` and refresh the cached tail residual for this branch.
    Evaluate,
}

#[derive(Clone, Copy, Debug, Default)]
struct BranchTrackerState {
    has_cached_tail: bool,
    consecutive_skips: usize,
    accumulated_rel_l1: f32,
}

/// Backend-neutral decision & telemetry state machine shared by `candle-gen` and `mlx-gen`.
///
/// Tensor backends (`CandleStepCache`, `MlxStepCache`) own only tensor storage (`prev_r0`,
/// `cached_tail`) and relative-L1 tensor reduction; all threshold, protected-step, consecutive-skip,
/// TeaCache accumulation, and telemetry accounting logic lives here once.
#[derive(Clone, Debug)]
pub struct StepCachePolicyTracker {
    config: StepCacheConfig,
    branches: BTreeMap<usize, BranchTrackerState>,
    skipped_steps: u32,
    evaluated_steps: u32,
}

impl StepCachePolicyTracker {
    /// Create a new policy tracker for `config`.
    pub fn new(config: StepCacheConfig) -> Self {
        Self {
            config,
            branches: BTreeMap::new(),
            skipped_steps: 0,
            evaluated_steps: 0,
        }
    }

    /// Configuration driving this tracker.
    pub const fn config(&self) -> StepCacheConfig {
        self.config
    }

    /// Whether skipping is enabled (`threshold > 0.0` and finite).
    pub fn is_enabled(&self) -> bool {
        self.config.is_enabled()
    }

    /// Whether a step index is protected from skipping by `first_steps_to_keep` or
    /// `last_steps_to_keep`.
    pub const fn is_protected_step(&self, step_index: usize, total_steps: usize) -> bool {
        if step_index < self.config.first_steps_to_keep {
            return true;
        }
        if total_steps > 0
            && self.config.last_steps_to_keep > 0
            && step_index.saturating_add(self.config.last_steps_to_keep) >= total_steps
        {
            return true;
        }
        false
    }

    /// Record a full uncached pass (used when `threshold == 0.0` or block stack has `< 2` blocks).
    pub fn record_uncached_eval(&mut self) {
        self.evaluated_steps = self.evaluated_steps.saturating_add(1);
    }

    /// Reset per-branch cache state (e.g. on MoE expert swap, stage transition, or geometry change)
    /// while preserving cumulative `skipped_steps` / `evaluated_steps` telemetry.
    pub fn reset_branches(&mut self) {
        self.branches.clear();
    }

    /// Reset a single branch's cached state (e.g. on shape mismatch).
    pub fn reset_branch(&mut self, branch_id: usize) {
        self.branches.remove(&branch_id);
    }

    /// Decide whether `blocks[1..]` may be skipped after block 0 for `(step_index, total_steps, branch_id)`.
    ///
    /// - `rel_l1`: `Some(delta)` when both `prev_r0` and `cached_tail` exist with matching shapes,
    ///   otherwise `None` (cache cold or shape changed).
    /// - Updates branch counters (`accumulated_rel_l1`, `consecutive_skips`) and telemetry
    ///   (`skipped_steps` / `evaluated_steps`) atomically.
    pub fn decide_after_block0(
        &mut self,
        step_index: usize,
        total_steps: usize,
        branch_id: usize,
        rel_l1: Option<f32>,
    ) -> StepCacheDecision {
        if !self.config.is_enabled() {
            self.evaluated_steps = self.evaluated_steps.saturating_add(1);
            return StepCacheDecision::Evaluate;
        }

        let protected = self.is_protected_step(step_index, total_steps);
        let branch = self.branches.entry(branch_id).or_default();

        let can_try_skip = !protected
            && branch.has_cached_tail
            && self.config.max_consecutive_skips > 0
            && branch.consecutive_skips < self.config.max_consecutive_skips;

        let should_skip = match (self.config.strategy, rel_l1) {
            (StepCacheStrategy::FirstBlockCache, Some(delta)) => {
                can_try_skip && delta.is_finite() && delta < self.config.threshold
            }
            (StepCacheStrategy::TeaCache, Some(delta)) => {
                if delta.is_finite() {
                    branch.accumulated_rel_l1 += delta;
                } else {
                    branch.accumulated_rel_l1 = f32::INFINITY;
                }
                can_try_skip
                    && branch.accumulated_rel_l1.is_finite()
                    && branch.accumulated_rel_l1 < self.config.threshold
            }
            (_, None) => {
                branch.accumulated_rel_l1 = 0.0;
                false
            }
        };

        if should_skip {
            branch.consecutive_skips = branch.consecutive_skips.saturating_add(1);
            self.skipped_steps = self.skipped_steps.saturating_add(1);
            StepCacheDecision::Skip
        } else {
            branch.consecutive_skips = 0;
            branch.accumulated_rel_l1 = 0.0;
            self.evaluated_steps = self.evaluated_steps.saturating_add(1);
            StepCacheDecision::Evaluate
        }
    }

    /// Mark that `branch_id` now holds a valid cached tail residual after a full evaluation.
    pub fn mark_branch_cached(&mut self, branch_id: usize) {
        let branch = self.branches.entry(branch_id).or_default();
        branch.has_cached_tail = true;
    }

    /// Whether the backend should update `prev_r0` for `branch_id` even on a skipped step.
    ///
    /// - `FirstBlockCache`: keeps `prev_r0` anchored to the last *evaluated* step (`false`),
    ///   preventing unbounded drift across consecutive skips.
    /// - `TeaCache`: updates `prev_r0` on every step (`true`) because it accumulates consecutive
    ///   step-to-step relative-L1 deltas.
    pub const fn updates_prev_r0_on_skip(&self) -> bool {
        matches!(self.config.strategy, StepCacheStrategy::TeaCache)
    }

    /// Snapshot current telemetry counters.
    pub const fn telemetry(&self) -> StepCacheTelemetry {
        StepCacheTelemetry {
            strategy: self.config.strategy,
            threshold: self.config.threshold,
            skipped_steps: self.skipped_steps,
            evaluated_steps: self.evaluated_steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Capabilities, GenerationMemory, GenerationRequest, MemoryStrategy};

    #[test]
    fn default_request_leaves_step_cache_off_and_separate_from_memory() {
        let req = GenerationRequest::default();
        assert!(req.step_cache.is_none());
        assert!(req.memory.is_none());
        assert_eq!(req.first_nonfinite_float(), None);
    }

    #[test]
    fn step_cache_config_serde_defaults_and_roundtrip() {
        let minimal: StepCacheConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(minimal, StepCacheConfig::default());
        assert_eq!(minimal.threshold, 0.0);
        assert!(!minimal.is_enabled());
        assert_eq!(minimal.strategy, StepCacheStrategy::FirstBlockCache);
        assert_eq!(
            minimal.first_steps_to_keep,
            DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP
        );
        assert_eq!(
            minimal.last_steps_to_keep,
            DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP
        );
        assert_eq!(
            minimal.max_consecutive_skips,
            DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS
        );
        minimal.validate().unwrap();

        let tea = StepCacheConfig {
            threshold: 0.15,
            strategy: StepCacheStrategy::TeaCache,
            first_steps_to_keep: 2,
            last_steps_to_keep: 1,
            max_consecutive_skips: 3,
        };
        let json = serde_json::to_string(&tea).unwrap();
        let decoded: StepCacheConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, tea);
        assert!(decoded.is_enabled());
        decoded.validate().unwrap();
    }

    #[test]
    fn validation_rejects_negative_and_nonfinite_thresholds_and_accepts_zero() {
        let caps = Capabilities {
            min_size: 256,
            max_size: 2048,
            max_count: 1,
            ..Default::default()
        };

        // threshold == 0.0 is valid (no-skip exact floor)
        let zero_req = GenerationRequest {
            step_cache: Some(StepCacheConfig::first_block_cache(0.0)),
            ..Default::default()
        };
        caps.validate_request("test_route", &zero_req).unwrap();

        // negative threshold rejected
        let neg_req = GenerationRequest {
            step_cache: Some(StepCacheConfig::first_block_cache(-0.01)),
            ..Default::default()
        };
        let err = caps.validate_request("test_route", &neg_req).unwrap_err();
        assert!(
            err.to_string().contains("step_cache.threshold"),
            "unexpected error: {err}"
        );

        // NaN and Inf rejected by both first_nonfinite_float and validate_request
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let req = GenerationRequest {
                step_cache: Some(StepCacheConfig::tea_cache(bad)),
                ..Default::default()
            };
            assert_eq!(
                req.first_nonfinite_float().map(|(k, _)| k),
                Some("step_cache.threshold")
            );
            assert!(caps.validate_request("test_route", &req).is_err());
        }
    }

    #[test]
    fn tracker_zero_threshold_never_skips() {
        let mut tracker = StepCachePolicyTracker::new(StepCacheConfig::first_block_cache(0.0));
        for step in 0..8 {
            let decision = tracker.decide_after_block0(step, 8, 0, Some(0.0));
            assert_eq!(decision, StepCacheDecision::Evaluate);
            tracker.mark_branch_cached(0);
        }
        let telemetry = tracker.telemetry();
        assert_eq!(telemetry.skipped_steps, 0);
        assert_eq!(telemetry.evaluated_steps, 8);
    }

    #[test]
    fn tracker_respects_first_last_max_skips_and_cfg_branch_isolation() {
        let cfg = StepCacheConfig {
            threshold: 0.2,
            strategy: StepCacheStrategy::FirstBlockCache,
            first_steps_to_keep: 1,
            last_steps_to_keep: 1,
            max_consecutive_skips: 2,
        };
        let mut tracker = StepCachePolicyTracker::new(cfg);
        let total = 6;

        // Step 0: protected leading step — both cond (0) and uncond (1) evaluate
        assert_eq!(
            tracker.decide_after_block0(0, total, 0, None),
            StepCacheDecision::Evaluate
        );
        tracker.mark_branch_cached(0);
        assert_eq!(
            tracker.decide_after_block0(0, total, 1, None),
            StepCacheDecision::Evaluate
        );
        tracker.mark_branch_cached(1);

        // Step 1: branch 0 small delta -> Skip; branch 1 large delta -> Evaluate (isolated!)
        assert_eq!(
            tracker.decide_after_block0(1, total, 0, Some(0.05)),
            StepCacheDecision::Skip
        );
        assert_eq!(
            tracker.decide_after_block0(1, total, 1, Some(0.50)),
            StepCacheDecision::Evaluate
        );
        tracker.mark_branch_cached(1);

        // Step 2: branch 0 second consecutive skip -> Skip; branch 1 small delta -> Skip
        assert_eq!(
            tracker.decide_after_block0(2, total, 0, Some(0.05)),
            StepCacheDecision::Skip
        );
        assert_eq!(
            tracker.decide_after_block0(2, total, 1, Some(0.05)),
            StepCacheDecision::Skip
        );

        // Step 3: branch 0 hit max_consecutive_skips=2 -> forced Evaluate; branch 1 -> Skip
        assert_eq!(
            tracker.decide_after_block0(3, total, 0, Some(0.05)),
            StepCacheDecision::Evaluate
        );
        tracker.mark_branch_cached(0);
        assert_eq!(
            tracker.decide_after_block0(3, total, 1, Some(0.05)),
            StepCacheDecision::Skip
        );

        // Step 5 (last step): protected trailing step -> both Evaluate even with 0.0 delta
        assert_eq!(
            tracker.decide_after_block0(5, total, 0, Some(0.0)),
            StepCacheDecision::Evaluate
        );
        assert_eq!(
            tracker.decide_after_block0(5, total, 1, Some(0.0)),
            StepCacheDecision::Evaluate
        );

        let t = tracker.telemetry();
        assert_eq!(t.skipped_steps, 4);
        assert_eq!(t.evaluated_steps, 6);
    }

    #[test]
    fn tracker_teacache_accumulates_relative_l1_across_skips() {
        let cfg = StepCacheConfig {
            threshold: 0.25,
            strategy: StepCacheStrategy::TeaCache,
            first_steps_to_keep: 1,
            last_steps_to_keep: 1,
            max_consecutive_skips: 5,
        };
        let mut tracker = StepCachePolicyTracker::new(cfg);
        let total = 6;

        // Step 0: prime
        assert_eq!(
            tracker.decide_after_block0(0, total, 0, None),
            StepCacheDecision::Evaluate
        );
        tracker.mark_branch_cached(0);

        // Step 1: acc = 0.10 < 0.25 -> Skip
        assert_eq!(
            tracker.decide_after_block0(1, total, 0, Some(0.10)),
            StepCacheDecision::Skip
        );
        // Step 2: acc = 0.20 < 0.25 -> Skip
        assert_eq!(
            tracker.decide_after_block0(2, total, 0, Some(0.10)),
            StepCacheDecision::Skip
        );
        // Step 3: acc = 0.30 >= 0.25 -> Evaluate & reset accumulator
        assert_eq!(
            tracker.decide_after_block0(3, total, 0, Some(0.10)),
            StepCacheDecision::Evaluate
        );
        tracker.mark_branch_cached(0);
        // Step 4: acc = 0.10 < 0.25 -> Skip again
        assert_eq!(
            tracker.decide_after_block0(4, total, 0, Some(0.10)),
            StepCacheDecision::Skip
        );
        // Step 5: protected last step -> Evaluate
        assert_eq!(
            tracker.decide_after_block0(5, total, 0, Some(0.0)),
            StepCacheDecision::Evaluate
        );

        let t = tracker.telemetry();
        assert_eq!(t.skipped_steps, 3);
        assert_eq!(t.evaluated_steps, 3);
    }

    #[test]
    fn memory_strategy_and_admission_never_auto_enable_step_cache() {
        // Every MemoryStrategy rung lives exclusively in GenerationMemory and cannot touch
        // GenerationRequest::step_cache.
        let req = GenerationRequest {
            memory: Some(GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                chunk_attention: true,
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            req.step_cache.is_none(),
            "enabling all memory strategy rungs must never enable step_cache"
        );
        // Also verify none of the MemoryStrategy variants represent step caching.
        let strategies = [
            MemoryStrategy::Resident,
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ];
        for strategy in strategies {
            assert!(
                !format!("{strategy:?}")
                    .to_ascii_lowercase()
                    .contains("cache"),
                "MemoryStrategy must not auto-select step caching: {strategy:?}"
            );
        }
    }
}
