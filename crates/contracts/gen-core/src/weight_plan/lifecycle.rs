//! 10-stage weight lifecycle hooks (`WGT-2`), truthful `LoadActivityContext` integration,
//! per-stage and batch/tensor [`CancelFlag`] checkpoints, and cancelable model-slot swap guards
//! (`WGT-5`, `PIPE-15`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::checkpoint_codec::CheckpointCodecRegistry;
use crate::load_activity::{LoadActivityContext, LoadActivityFile, LoadActivityPhase};
use crate::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use crate::weightsmeta::visible_safetensors;

use super::compile::{
    compile_weight_plan, CompiledWeightPlan, ComponentHeaderInventory, HeaderInventory,
    WeightPlanCompileTarget, WeightPlanError, WeightPlanReceipt,
};
use super::plan::{WeightPlan, WeightPlanBackend};

/// Canonical 10-stage weight lifecycle (`WGT-2`).
///
/// Every loader executing a [`super::WeightPlan`] transitions strictly in this order:
/// `Stage -> PinSeal -> Plan -> Decode -> Layout -> Quantize -> Residency -> Bind -> Adapters -> Receipt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightLifecycleStage {
    /// 1. Discover and stage lexical source locators (preserving symlink extensions; `M1`).
    Stage,
    /// 2. Acquire or validate [`crate::ArtifactSeal`] / [`crate::PreparedFilePins`].
    PinSeal,
    /// 3. Read headers only and compile the declarative [`super::WeightPlan`] (fail-closed before
    ///    any GPU payload movement).
    Plan,
    /// 4. Decode stored tensor payloads through the planned [`crate::CheckpointCodecRegistry`] rows.
    Decode,
    /// 5. Apply backend-conditional [`super::LayoutRule`] transforms (e.g. OIHW -> OHWI).
    Layout,
    /// 6. Apply load-time quantization or verify pre-quantized packed operands.
    Quantize,
    /// 7. Place tensors according to the component's residency / block-streaming policy.
    Residency,
    /// 8. Bind materialized tensors into the backend model/module graph.
    Bind,
    /// 9. Install runtime LoRA / LoKr / residual adapters.
    Adapters,
    /// 10. Emit and seal the typed [`super::WeightPlanReceipt`].
    Receipt,
}

impl WeightLifecycleStage {
    /// All 10 stages in canonical execution order.
    pub const ALL: [Self; 10] = [
        Self::Stage,
        Self::PinSeal,
        Self::Plan,
        Self::Decode,
        Self::Layout,
        Self::Quantize,
        Self::Residency,
        Self::Bind,
        Self::Adapters,
        Self::Receipt,
    ];

    /// Zero-based canonical stage ordinal (`0..10`).
    pub const fn ordinal(self) -> usize {
        match self {
            Self::Stage => 0,
            Self::PinSeal => 1,
            Self::Plan => 2,
            Self::Decode => 3,
            Self::Layout => 4,
            Self::Quantize => 5,
            Self::Residency => 6,
            Self::Bind => 7,
            Self::Adapters => 8,
            Self::Receipt => 9,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage => "stage",
            Self::PinSeal => "pin_seal",
            Self::Plan => "plan",
            Self::Decode => "decode",
            Self::Layout => "layout",
            Self::Quantize => "quantize",
            Self::Residency => "residency",
            Self::Bind => "bind",
            Self::Adapters => "adapters",
            Self::Receipt => "receipt",
        }
    }

    /// Map this lifecycle stage onto the backwards-compatible [`LoadActivityPhase`] without
    /// altering existing consumer enums (`WGT-2`).
    ///
    /// - `Stage` -> `Checking` (lexical source discovery)
    /// - `PinSeal` / `Plan` -> `Verifying` (seal/pin validation & header-only planning)
    /// - `Decode` .. `Receipt` -> `Loading` (payload decode, layout, quantize, residency, bind,
    ///   adapters, receipt)
    pub const fn load_activity_phase(self) -> LoadActivityPhase {
        match self {
            Self::Stage => LoadActivityPhase::Checking,
            Self::PinSeal | Self::Plan => LoadActivityPhase::Verifying,
            Self::Decode
            | Self::Layout
            | Self::Quantize
            | Self::Residency
            | Self::Bind
            | Self::Adapters
            | Self::Receipt => LoadActivityPhase::Loading,
        }
    }
}

/// Lifecycle transition event delivered to [`WeightLifecycleHooks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightLifecycleEvent {
    pub stage: WeightLifecycleStage,
    pub component_id: String,
    pub detail: Option<String>,
}

/// Hook callbacks observed during 10-stage weight loading (`WGT-2`).
pub trait WeightLifecycleHooks {
    fn on_stage_enter(&mut self, _event: &WeightLifecycleEvent) {}
    fn on_stage_exit(&mut self, _event: &WeightLifecycleEvent) {}
    fn on_stage_error(&mut self, _event: &WeightLifecycleEvent, _error: &str) {}
}

/// Zero-overhead default hooks implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopLifecycleHooks;

impl WeightLifecycleHooks for NoopLifecycleHooks {}

/// Recorded stage transition kind for [`RecordingLifecycleHooks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleTransitionKind {
    Enter,
    Exit,
    Error,
}

/// Test/diagnostic hook recorder capturing the exact ordered sequence of stage transitions.
#[derive(Clone, Debug, Default)]
pub struct RecordingLifecycleHooks {
    pub events: Vec<(WeightLifecycleStage, LifecycleTransitionKind, String)>,
}

impl RecordingLifecycleHooks {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stages entered, in exact execution order.
    pub fn entered_stages(&self) -> Vec<WeightLifecycleStage> {
        self.events
            .iter()
            .filter_map(|(stage, kind, _)| {
                (*kind == LifecycleTransitionKind::Enter).then_some(*stage)
            })
            .collect()
    }

    /// Stages exited cleanly, in exact execution order.
    pub fn exited_stages(&self) -> Vec<WeightLifecycleStage> {
        self.events
            .iter()
            .filter_map(|(stage, kind, _)| {
                (*kind == LifecycleTransitionKind::Exit).then_some(*stage)
            })
            .collect()
    }
}

impl WeightLifecycleHooks for RecordingLifecycleHooks {
    fn on_stage_enter(&mut self, event: &WeightLifecycleEvent) {
        self.events.push((
            event.stage,
            LifecycleTransitionKind::Enter,
            event.component_id.clone(),
        ));
    }

    fn on_stage_exit(&mut self, event: &WeightLifecycleEvent) {
        self.events.push((
            event.stage,
            LifecycleTransitionKind::Exit,
            event.component_id.clone(),
        ));
    }

    fn on_stage_error(&mut self, event: &WeightLifecycleEvent, _error: &str) {
        self.events.push((
            event.stage,
            LifecycleTransitionKind::Error,
            event.component_id.clone(),
        ));
    }
}

/// Error returned by [`WeightLifecycleDriver::run_stage`].
#[derive(Debug, thiserror::Error)]
pub enum WeightLifecycleError<E> {
    #[error("weight lifecycle cancelled at stage {stage:?} for component '{component_id}'")]
    Canceled {
        stage: WeightLifecycleStage,
        component_id: String,
    },
    #[error("weight lifecycle out-of-order stage {actual:?} for component '{component_id}': expected {expected:?}")]
    OutOfOrder {
        expected: WeightLifecycleStage,
        actual: WeightLifecycleStage,
        component_id: String,
    },
    #[error("weight lifecycle stage {stage:?} failed for component '{component_id}': {source}")]
    StageFailed {
        stage: WeightLifecycleStage,
        component_id: String,
        #[source]
        source: E,
    },
}

enum TrackerScope {
    Single(Option<LoadActivityFile>),
    ShardedLazy {
        activity: LoadActivityContext,
        shards: Vec<(PathBuf, u64)>,
        active_index: Option<usize>,
        active_scope: Option<LoadActivityFile>,
    },
}

impl TrackerScope {
    fn advance_to(&mut self, phase: LoadActivityPhase, updated: u64) {
        match self {
            Self::Single(scope) => {
                if let Some(scope) = scope.as_ref() {
                    scope.advance_to(updated);
                }
            }
            Self::ShardedLazy {
                activity,
                shards,
                active_index,
                active_scope,
            } => {
                if !activity.is_observed() || updated == 0 || shards.is_empty() {
                    return;
                }
                let mut shard_start = 0u64;
                for (idx, (shard_path, shard_size)) in shards.iter().enumerate() {
                    let shard_end = shard_start.saturating_add(*shard_size);
                    if active_index.is_some_and(|active| idx < active) {
                        shard_start = shard_end;
                        continue;
                    }
                    let shard_bytes = updated.saturating_sub(shard_start).min(*shard_size);
                    if shard_bytes == 0 && *shard_size > 0 {
                        break;
                    }
                    if *active_index != Some(idx) {
                        // Open the incoming shard scope BEFORE retiring the outgoing shard so
                        // `LoadActivityContext` transitions seamlessly without emitting a `None`
                        // flicker between consecutive shards.
                        let next_scope = activity.file_with_bytes(
                            phase,
                            shard_path,
                            Some(*shard_size),
                            shard_bytes,
                        );
                        if let Some(prev) = active_scope.replace(next_scope) {
                            prev.finish();
                        }
                        *active_index = Some(idx);
                    } else if let Some(scope) = active_scope.as_ref() {
                        scope.advance_to(shard_bytes);
                    }
                    shard_start = shard_end;
                    if updated <= shard_end {
                        break;
                    }
                }
            }
        }
    }

    fn set_checked(&mut self, checked: usize, total: Option<usize>) {
        match self {
            Self::Single(Some(scope))
            | Self::ShardedLazy {
                active_scope: Some(scope),
                ..
            } => {
                scope.checked(checked, total);
            }
            _ => {}
        }
    }

    fn finish(&mut self) {
        match self {
            Self::Single(scope) => {
                if let Some(scope) = scope.take() {
                    scope.finish();
                }
            }
            Self::ShardedLazy { active_scope, .. } => {
                if let Some(scope) = active_scope.take() {
                    scope.finish();
                }
            }
        }
    }
}

/// Reusable, truthful, monotonic load-progress and cooperative-cancellation tracker (`WGT-2`,
/// `WGT-5`).
///
/// Loaders, decode loops, and [`WeightLifecycleDriver`] advance real file counts and decoded byte
/// counts through this handle while cooperatively polling [`CancelFlag`]. Dropping the tracker —
/// whether on normal completion, error, cancellation, or unwind — finishes its active
/// [`LoadActivityFile`] scope so observers never remain stuck on an abandoned load.
pub struct LoadProgressTracker {
    component_id: String,
    path: PathBuf,
    phase: LoadActivityPhase,
    total_bytes: Option<u64>,
    total_files: Option<usize>,
    cancel: CancelFlag,
    bytes_recorded: Arc<AtomicU64>,
    files_checked: Arc<AtomicUsize>,
    scope: Mutex<TrackerScope>,
}

impl LoadProgressTracker {
    /// Start a new tracker bound to `activity` and `cancel`, resuming from `initial_bytes` so
    /// phase transitions never emit a false zero regression.
    pub fn new(
        component_id: impl Into<String>,
        path: impl AsRef<Path>,
        phase: LoadActivityPhase,
        total_bytes: Option<u64>,
        initial_bytes: u64,
        cancel: CancelFlag,
        activity: LoadActivityContext,
    ) -> Self {
        let component_id = component_id.into();
        let path = path.as_ref().to_path_buf();
        let initial = total_bytes.map_or(initial_bytes, |total| initial_bytes.min(total));
        let scope = if activity.is_observed() {
            let scoped = activity.with_components([(path.clone(), component_id.clone())]);
            Some(scoped.file_with_bytes(phase, &path, total_bytes, initial))
        } else {
            None
        };
        Self {
            component_id,
            path,
            phase,
            total_bytes,
            total_files: None,
            cancel,
            bytes_recorded: Arc::new(AtomicU64::new(initial)),
            files_checked: Arc::new(AtomicUsize::new(0)),
            scope: Mutex::new(TrackerScope::Single(scope)),
        }
    }

    /// Start a lazy per-shard tracker for `Loading` stages where the component's shard inventory is
    /// already known. Opens no `LoadActivityFile` unless the stage body explicitly advances this
    /// tracker (so already-instrumented readers like `MmapedSafetensors` or `mlx_llm::load_progress`
    /// emit directly without duplicate scopes), and distributes manually recorded bytes shard-by-shard
    /// so every shard reports its own exact `total_bytes` without billing all shards onto `shard[0]`.
    fn new_sharded_lazy(
        component_id: impl Into<String>,
        shards: &[(PathBuf, u64)],
        phase: LoadActivityPhase,
        initial_bytes: u64,
        cancel: CancelFlag,
        activity: LoadActivityContext,
    ) -> Self {
        let component_id = component_id.into();
        let path = shards
            .first()
            .map(|(p, _)| p.clone())
            .unwrap_or_else(|| PathBuf::from(&component_id));
        let total = shards
            .iter()
            .fold(0u64, |acc, (_, size)| acc.saturating_add(*size));
        let total_bytes = (total > 0).then_some(total);
        let initial = total_bytes.map_or(initial_bytes, |t| initial_bytes.min(t));
        Self {
            component_id,
            path,
            phase,
            total_bytes,
            total_files: None,
            cancel,
            bytes_recorded: Arc::new(AtomicU64::new(initial)),
            files_checked: Arc::new(AtomicUsize::new(0)),
            scope: Mutex::new(TrackerScope::ShardedLazy {
                activity,
                shards: shards.to_vec(),
                active_index: None,
                active_scope: None,
            }),
        }
    }

    /// Build a tracker against the thread-local [`LoadActivityContext::capture`].
    pub fn from_current_context(
        component_id: impl Into<String>,
        path: impl AsRef<Path>,
        phase: LoadActivityPhase,
        total_bytes: Option<u64>,
        cancel: CancelFlag,
    ) -> Self {
        Self::new(
            component_id,
            path,
            phase,
            total_bytes,
            0,
            cancel,
            LoadActivityContext::capture(),
        )
    }

    /// Update the reported checked/total file counts truthfully during `Checking` / `Verifying`
    /// phases without fabricating bytes read.
    pub fn set_file_counts(&self, checked: usize, total: Option<usize>) {
        let clamped = total.map_or(checked, |t| checked.min(t));
        self.files_checked.store(clamped, Ordering::Relaxed);
        self.scope
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_checked(clamped, total);
    }

    /// Attach known file counts (`Checking` / `Verifying` phases) without fabricating bytes read.
    pub fn with_file_counts(mut self, checked: usize, total: Option<usize>) -> Self {
        self.total_files = total;
        self.set_file_counts(checked, total);
        self
    }

    pub fn component_id(&self) -> &str {
        &self.component_id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn phase(&self) -> LoadActivityPhase {
        self.phase
    }

    pub fn total_bytes(&self) -> Option<u64> {
        self.total_bytes
    }

    pub fn bytes_recorded(&self) -> u64 {
        self.bytes_recorded.load(Ordering::Relaxed)
    }

    pub fn files_checked(&self) -> usize {
        self.files_checked.load(Ordering::Relaxed)
    }

    pub fn cancel_flag(&self) -> &CancelFlag {
        &self.cancel
    }

    /// Poll [`CancelFlag`]; if cancelled, finish the active [`LoadActivityFile`] immediately and
    /// return `Err(crate::Error::Canceled)`.
    pub fn check_cancel(&self) -> crate::Result<()> {
        self.check_cancel_or(|| crate::Error::Canceled)
    }

    /// Poll [`CancelFlag`] with a caller-chosen error constructor.
    pub fn check_cancel_or<E>(&self, err: impl FnOnce() -> E) -> std::result::Result<(), E> {
        if self.cancel.is_cancelled() {
            self.finish_in_place();
            Err(err())
        } else {
            Ok(())
        }
    }

    /// Check cancellation and monotonically record `delta` real bytes consumed/decoded.
    pub fn record_bytes(&self, delta: u64) -> crate::Result<u64> {
        self.record_bytes_or(delta, || crate::Error::Canceled)
    }

    /// Check cancellation and monotonically record `delta` real bytes with a custom error type.
    pub fn record_bytes_or<E>(
        &self,
        delta: u64,
        err: impl FnOnce() -> E,
    ) -> std::result::Result<u64, E> {
        self.check_cancel_or(err)?;
        if delta == 0 {
            return Ok(self.bytes_recorded());
        }
        let mut current = self.bytes_recorded.load(Ordering::Relaxed);
        let updated = loop {
            let next = current.saturating_add(delta);
            let clamped = self.total_bytes.map_or(next, |total| next.min(total));
            match self.bytes_recorded.compare_exchange_weak(
                current,
                clamped,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break clamped,
                Err(actual) => current = actual,
            }
        };
        if updated > current {
            self.scope
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .advance_to(self.phase, updated);
        }
        Ok(updated)
    }

    /// Check cancellation and monotonically advance cumulative bytes to at least
    /// `cumulative_bytes` (clamped to `total_bytes` when known). Backward values are ignored.
    pub fn advance_to(&self, cumulative_bytes: u64) -> crate::Result<u64> {
        self.advance_to_or(cumulative_bytes, || crate::Error::Canceled)
    }

    /// Check cancellation and monotonically advance cumulative bytes with a custom error type.
    pub fn advance_to_or<E>(
        &self,
        cumulative_bytes: u64,
        err: impl FnOnce() -> E,
    ) -> std::result::Result<u64, E> {
        self.check_cancel_or(err)?;
        let target = self
            .total_bytes
            .map_or(cumulative_bytes, |total| cumulative_bytes.min(total));
        let previous = self.bytes_recorded.fetch_max(target, Ordering::AcqRel);
        let updated = previous.max(target);
        if updated > previous {
            self.scope
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .advance_to(self.phase, updated);
        }
        Ok(updated)
    }

    /// Check cancellation and advance the checked/verified file count monotonically by 1.
    pub fn record_file_checked(&self) -> crate::Result<usize> {
        self.record_file_checked_or(|| crate::Error::Canceled)
    }

    /// Check cancellation and advance the checked/verified file count by 1 with a custom error.
    pub fn record_file_checked_or<E>(
        &self,
        err: impl FnOnce() -> E,
    ) -> std::result::Result<usize, E> {
        self.check_cancel_or(err)?;
        let mut current = self.files_checked.load(Ordering::Relaxed);
        let updated = loop {
            let next = current.saturating_add(1);
            let clamped = self.total_files.map_or(next, |total| next.min(total));
            match self.files_checked.compare_exchange_weak(
                current,
                clamped,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break clamped,
                Err(actual) => current = actual,
            }
        };
        self.scope
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_checked(updated, self.total_files);
        Ok(updated)
    }

    /// Explicitly close the [`LoadActivityFile`] scope. Idempotent.
    pub fn finish(self) {
        self.finish_in_place();
    }

    fn finish_in_place(&self) {
        self.scope
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish();
    }
}

impl Drop for LoadProgressTracker {
    fn drop(&mut self) {
        self.finish_in_place();
    }
}

/// Cooperative batch/tensor-boundary cancellation & cleanup guard (`WGT-2`, `WGT-5`).
///
/// Loaders instantiate this guard around shard/tensor/batch decode or materialization loops.
/// Each boundary calls [`Self::checkpoint`] or [`Self::checkpoint_batch`] to poll [`CancelFlag`]
/// and advance truthful byte progress. If the loop exits early (cancellation, error, or panic)
/// before [`Self::commit`], the optional abort cleanup runs automatically on drop.
pub struct BatchCancelGuard<'a> {
    cancel: &'a CancelFlag,
    tracker: Option<&'a LoadProgressTracker>,
    batches_completed: usize,
    bytes_completed: u64,
    on_abort: Option<Box<dyn FnOnce() + 'a>>,
    committed: bool,
}

impl<'a> BatchCancelGuard<'a> {
    pub fn new(cancel: &'a CancelFlag) -> Self {
        Self {
            cancel,
            tracker: None,
            batches_completed: 0,
            bytes_completed: 0,
            on_abort: None,
            committed: false,
        }
    }

    pub fn with_tracker(cancel: &'a CancelFlag, tracker: &'a LoadProgressTracker) -> Self {
        Self {
            cancel,
            tracker: Some(tracker),
            batches_completed: 0,
            bytes_completed: 0,
            on_abort: None,
            committed: false,
        }
    }

    /// Register a rollback/cleanup callback executed automatically if dropped without [`Self::commit`].
    pub fn with_cleanup(mut self, cleanup: impl FnOnce() + 'a) -> Self {
        self.on_abort = Some(Box::new(cleanup));
        self
    }

    /// Poll [`CancelFlag`] at a batch/tensor boundary.
    pub fn checkpoint(&mut self) -> crate::Result<()> {
        self.checkpoint_or(|| crate::Error::Canceled)
    }

    /// Poll [`CancelFlag`] with a caller-supplied error constructor.
    pub fn checkpoint_or<E>(&mut self, err: impl FnOnce() -> E) -> std::result::Result<(), E> {
        if let Some(tracker) = self.tracker {
            tracker.check_cancel_or(err)
        } else {
            self.cancel.check_or(err)
        }
    }

    /// Poll [`CancelFlag`] and record `batch_bytes` of completed batch/tensor work.
    pub fn checkpoint_batch(&mut self, batch_bytes: u64) -> crate::Result<()> {
        self.checkpoint_batch_or(batch_bytes, || crate::Error::Canceled)
    }

    /// Poll [`CancelFlag`] and record `batch_bytes` with a caller-supplied error constructor.
    pub fn checkpoint_batch_or<E>(
        &mut self,
        batch_bytes: u64,
        err: impl FnOnce() -> E,
    ) -> std::result::Result<(), E> {
        if let Some(tracker) = self.tracker {
            tracker.record_bytes_or(batch_bytes, err)?;
        } else {
            self.cancel.check_or(err)?;
        }
        self.batches_completed = self.batches_completed.saturating_add(1);
        self.bytes_completed = self.bytes_completed.saturating_add(batch_bytes);
        Ok(())
    }

    pub fn batches_completed(&self) -> usize {
        self.batches_completed
    }

    pub fn bytes_completed(&self) -> u64 {
        self.bytes_completed
    }

    /// Mark the batch sequence complete, disarming any abort cleanup callback.
    pub fn commit(mut self) {
        self.committed = true;
        self.on_abort = None;
    }
}

impl Drop for BatchCancelGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(cleanup) = self.on_abort.take() {
                cleanup();
            }
        }
    }
}

/// RAII rollback guard for staged component loads and model-slot swaps (`WGT-5`, `PIPE-15`).
///
/// Guarantees strict **drop-staged-before-cleanup** ordering on cancellation, error, or panic:
/// when dropped without [`Self::commit`], the staged resource `T` is dropped FIRST (returning its
/// tensors/handles/sidecars to the backend pool) and THEN `cleanup()` runs (e.g. flushing MLX's
/// Metal buffer cache or draining Candle's device stream).
pub struct SlotSwapGuard<T, F: FnOnce()> {
    staged: Option<T>,
    cleanup: Option<F>,
}

impl<F: FnOnce()> SlotSwapGuard<(), F> {
    /// Scope guard without an owned payload: executes `cleanup` on early exit unless committed.
    pub fn with_cleanup(cleanup: F) -> Self {
        Self {
            staged: Some(()),
            cleanup: Some(cleanup),
        }
    }
}

impl<T, F: FnOnce()> SlotSwapGuard<T, F> {
    /// Wrap a newly staged value together with the backend eviction/drain cleanup to run if
    /// discarded before [`Self::commit`].
    pub fn new(staged: T, cleanup: F) -> Self {
        Self {
            staged: Some(staged),
            cleanup: Some(cleanup),
        }
    }

    pub fn as_ref(&self) -> Option<&T> {
        self.staged.as_ref()
    }

    pub fn as_mut(&mut self) -> Option<&mut T> {
        self.staged.as_mut()
    }

    /// Disarm rollback cleanup and return the committed staged resource.
    pub fn commit(mut self) -> T {
        self.cleanup = None;
        self.staged.take().expect("SlotSwapGuard already consumed")
    }

    /// Explicitly drop the staged resource and run the cleanup closure immediately.
    pub fn abort(mut self) {
        drop(self.staged.take());
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }
}

impl<T, F: FnOnce()> Drop for SlotSwapGuard<T, F> {
    fn drop(&mut self) {
        // Drop staged resources BEFORE invoking backend cache flush / device synchronize.
        drop(self.staged.take());
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }
}

/// Reusable, request-safe model/expert residency slot (`WGT-5`, `PIPE-15`).
///
/// Enforces the **never-co-resident** invariant across swaps: the outgoing resident item is
/// dropped and `evict` runs **before** the incoming item is loaded. If cancellation or an error
/// occurs before, during, or immediately after loading the incoming item, any acquired value is
/// dropped, `evict` runs, and the slot is left cleanly empty (`None`) so a subsequent request
/// with a fresh [`CancelFlag`] can run immediately without poisoning.
#[derive(Debug)]
pub struct CancellableSlot<K, T> {
    active: Option<(K, T)>,
}

impl<K, T> Default for CancellableSlot<K, T> {
    fn default() -> Self {
        Self { active: None }
    }
}

impl<K, T> CancellableSlot<K, T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_none()
    }

    pub fn active_key(&self) -> Option<&K> {
        self.active.as_ref().map(|(k, _)| k)
    }

    pub fn get(&self) -> Option<&T> {
        self.active.as_ref().map(|(_, v)| v)
    }

    pub fn take(&mut self) -> Option<(K, T)> {
        self.active.take()
    }

    /// Evict the currently resident item (dropping it before running `evict`).
    pub fn clear<E>(
        &mut self,
        mut evict: impl FnMut() -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if let Some((_, outgoing)) = self.active.take() {
            drop(outgoing);
            evict()?;
        }
        Ok(())
    }

    /// Ensure the slot holds `key`, evicting any different resident item first (never co-resident)
    /// and polling `cancel` before eviction, after eviction, and immediately after loading.
    ///
    /// On cancellation or load failure, partial/incoming state is dropped, `evict` runs, and the
    /// slot is left cleanly empty (`None`) so a later request can run without poisoning.
    pub fn swap_to<E>(
        &mut self,
        key: K,
        cancel: &CancelFlag,
        mut cancel_err: impl FnMut() -> E,
        mut evict: impl FnMut() -> std::result::Result<(), E>,
        load: impl FnOnce(&K) -> std::result::Result<T, E>,
    ) -> std::result::Result<&T, E>
    where
        K: PartialEq,
    {
        cancel.check_or(&mut cancel_err)?;
        if self
            .active
            .as_ref()
            .is_none_or(|(current, _)| *current != key)
        {
            if let Some((_, outgoing)) = self.active.take() {
                drop(outgoing);
                evict()?;
            }
            cancel.check_or(&mut cancel_err)?;
            let incoming = match load(&key) {
                Ok(val) => val,
                Err(err) => {
                    let _ = evict();
                    return Err(err);
                }
            };
            if cancel.is_cancelled() {
                drop(incoming);
                let _ = evict();
                return Err(cancel_err());
            }
            self.active = Some((key, incoming));
        }
        Ok(&self.active.as_ref().expect("selected slot item").1)
    }
}

/// Enforces canonical 10-stage ordering, [`CancelFlag`] checkpoints at every stage,
/// truthful monotonic [`LoadActivityContext`] reporting, and [`WeightLifecycleHooks`] callbacks
/// (`WGT-2`, `WGT-5`).
pub struct WeightLifecycleDriver<'a> {
    component_id: String,
    activity_path: PathBuf,
    cancel: &'a CancelFlag,
    activity: LoadActivityContext,
    hooks: &'a mut dyn WeightLifecycleHooks,
    next_ordinal: usize,
    completed: Vec<WeightLifecycleStage>,
    component_files: Vec<(PathBuf, u64)>,
    files_checked: usize,
    planned_total_bytes: Option<u64>,
    bytes_loaded: u64,
}

impl<'a> WeightLifecycleDriver<'a> {
    pub fn new(
        component_id: impl Into<String>,
        activity_path: impl AsRef<Path>,
        cancel: &'a CancelFlag,
        activity: LoadActivityContext,
        hooks: &'a mut dyn WeightLifecycleHooks,
    ) -> Self {
        let component_id = component_id.into();
        let activity_path = activity_path.as_ref().to_path_buf();
        let activity = activity.with_components([(activity_path.clone(), component_id.clone())]);
        Self {
            component_id,
            activity_path,
            cancel,
            activity,
            hooks,
            next_ordinal: 0,
            completed: Vec::with_capacity(WeightLifecycleStage::ALL.len()),
            component_files: Vec::new(),
            files_checked: 0,
            planned_total_bytes: None,
            bytes_loaded: 0,
        }
    }

    /// Attach the exact selected files (and their byte sizes) for this component so `Checking` /
    /// `Verifying` report real file counts and `Loading` aggregates real component byte totals.
    pub fn with_component_files(mut self, files: impl IntoIterator<Item = (PathBuf, u64)>) -> Self {
        self.register_component_files(files);
        self
    }

    /// Register the exact selected files (and their byte sizes) for this component.
    pub fn register_component_files(&mut self, files: impl IntoIterator<Item = (PathBuf, u64)>) {
        let collected: Vec<(PathBuf, u64)> = files.into_iter().collect();
        if collected.is_empty() {
            return;
        }
        let component_bindings = collected
            .iter()
            .map(|(path, _)| (path.clone(), self.component_id.clone()));
        self.activity = self.activity.with_components(component_bindings);
        self.activity.register_files(collected.clone());
        let total: u64 = collected
            .iter()
            .fold(0u64, |acc, (_, size)| acc.saturating_add(*size));
        if self.activity_path.is_dir() {
            if let Some((first, _)) = collected.first() {
                self.activity_path = first.clone();
            }
        }
        self.component_files = collected;
        if self.planned_total_bytes.is_none() && total > 0 {
            self.planned_total_bytes = Some(total);
        }
    }

    /// Record the planned byte total (typically from [`super::CompiledComponentPlan::source_bytes`]) once
    /// header-only planning completes.
    pub fn set_planned_total_bytes(&mut self, total_bytes: u64) {
        self.planned_total_bytes = Some(total_bytes);
        if self.bytes_loaded > total_bytes {
            self.bytes_loaded = total_bytes;
        }
    }

    /// Monotonically advance the cumulative loaded byte counter for this component.
    pub fn record_loaded_bytes(&mut self, delta: u64) -> crate::Result<u64> {
        self.cancel.check()?;
        let next = self.bytes_loaded.saturating_add(delta);
        self.bytes_loaded = self
            .planned_total_bytes
            .map_or(next, |total| next.min(total));
        Ok(self.bytes_loaded)
    }

    /// Monotonically set cumulative loaded bytes to at least `cumulative_bytes`.
    pub fn advance_loaded_bytes(&mut self, cumulative_bytes: u64) -> crate::Result<u64> {
        self.cancel.check()?;
        let clamped = self
            .planned_total_bytes
            .map_or(cumulative_bytes, |total| cumulative_bytes.min(total));
        self.bytes_loaded = self.bytes_loaded.max(clamped);
        Ok(self.bytes_loaded)
    }

    pub fn bytes_loaded(&self) -> u64 {
        self.bytes_loaded
    }

    pub fn planned_total_bytes(&self) -> Option<u64> {
        self.planned_total_bytes
    }

    pub fn component_file_count(&self) -> usize {
        self.component_files.len()
    }

    /// Execute one lifecycle stage, enforcing strict canonical order (`Stage` .. `Receipt`),
    /// checking [`CancelFlag`] before and after the stage body, emitting [`LoadActivityContext`]
    /// phase activity when observed, and firing [`WeightLifecycleHooks`].
    pub fn run_stage<T, E: std::fmt::Display>(
        &mut self,
        stage: WeightLifecycleStage,
        detail: Option<&str>,
        body: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, WeightLifecycleError<E>> {
        self.run_stage_tracked(stage, detail, |_tracker| body())
    }

    /// Execute one lifecycle stage, passing a truthful, cancel-aware [`LoadProgressTracker`] to
    /// the stage body so decode/pin/plan loops can report exact file counts and byte progress and
    /// poll [`CancelFlag`] cooperatively at batch/tensor boundaries.
    pub fn run_stage_tracked<T, E: std::fmt::Display>(
        &mut self,
        stage: WeightLifecycleStage,
        detail: Option<&str>,
        body: impl FnOnce(&LoadProgressTracker) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, WeightLifecycleError<E>> {
        let expected = WeightLifecycleStage::ALL
            .get(self.next_ordinal)
            .copied()
            .unwrap_or(WeightLifecycleStage::Receipt);
        if self.next_ordinal >= WeightLifecycleStage::ALL.len() || stage != expected {
            return Err(WeightLifecycleError::OutOfOrder {
                expected,
                actual: stage,
                component_id: self.component_id.clone(),
            });
        }
        let event = WeightLifecycleEvent {
            stage,
            component_id: self.component_id.clone(),
            detail: detail.map(ToOwned::to_owned),
        };
        if self.cancel.is_cancelled() {
            self.hooks.on_stage_error(&event, "cancelled");
            return Err(WeightLifecycleError::Canceled {
                stage,
                component_id: self.component_id.clone(),
            });
        }
        self.hooks.on_stage_enter(&event);

        let phase = stage.load_activity_phase();
        let mut tracker = if phase == LoadActivityPhase::Loading && !self.component_files.is_empty()
        {
            LoadProgressTracker::new_sharded_lazy(
                self.component_id.clone(),
                &self.component_files,
                phase,
                self.bytes_loaded,
                self.cancel.clone(),
                self.activity.clone(),
            )
        } else {
            let (total_bytes, initial_bytes) = match phase {
                LoadActivityPhase::Loading => (self.planned_total_bytes, self.bytes_loaded),
                LoadActivityPhase::Checking | LoadActivityPhase::Verifying => (None, 0),
            };
            LoadProgressTracker::new(
                self.component_id.clone(),
                &self.activity_path,
                phase,
                total_bytes,
                initial_bytes,
                self.cancel.clone(),
                self.activity.clone(),
            )
        };
        if !self.component_files.is_empty()
            && matches!(
                phase,
                LoadActivityPhase::Checking | LoadActivityPhase::Verifying
            )
        {
            let total_files = self.component_files.len();
            let checked = match stage {
                WeightLifecycleStage::Stage => self.files_checked.min(total_files),
                WeightLifecycleStage::PinSeal => 0,
                WeightLifecycleStage::Plan => total_files,
                _ => self.files_checked.min(total_files),
            };
            tracker = tracker.with_file_counts(checked, Some(total_files));
        }

        let outcome = body(&tracker);
        if phase == LoadActivityPhase::Loading {
            let observed_bytes = tracker.bytes_recorded();
            let clamped = self
                .planned_total_bytes
                .map_or(observed_bytes, |total| observed_bytes.min(total));
            self.bytes_loaded = self.bytes_loaded.max(clamped);
        } else if !self.component_files.is_empty() {
            self.files_checked = self.files_checked.max(tracker.files_checked());
        }
        tracker.finish();

        match outcome {
            Ok(value) => {
                if self.cancel.is_cancelled() {
                    drop(value);
                    self.hooks.on_stage_error(&event, "cancelled");
                    return Err(WeightLifecycleError::Canceled {
                        stage,
                        component_id: self.component_id.clone(),
                    });
                }
                self.next_ordinal += 1;
                self.completed.push(stage);
                self.hooks.on_stage_exit(&event);
                Ok(value)
            }
            Err(err) => {
                self.hooks.on_stage_error(&event, &err.to_string());
                if self.cancel.is_cancelled() {
                    Err(WeightLifecycleError::Canceled {
                        stage,
                        component_id: self.component_id.clone(),
                    })
                } else {
                    Err(WeightLifecycleError::StageFailed {
                        stage,
                        component_id: self.component_id.clone(),
                        source: err,
                    })
                }
            }
        }
    }

    /// Execute one lifecycle stage with an automatic rollback cleanup closure that runs if the
    /// stage is cancelled or fails at any point (before, during, or immediately after `body`).
    pub fn run_stage_with_cleanup<T, E: std::fmt::Display>(
        &mut self,
        stage: WeightLifecycleStage,
        detail: Option<&str>,
        cleanup: impl FnOnce(),
        body: impl FnOnce(&LoadProgressTracker) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, WeightLifecycleError<E>> {
        let guard = SlotSwapGuard::with_cleanup(cleanup);
        let value = self.run_stage_tracked(stage, detail, body)?;
        guard.commit();
        Ok(value)
    }

    pub fn completed_stages(&self) -> &[WeightLifecycleStage] {
        &self.completed
    }

    pub fn is_complete(&self) -> bool {
        self.completed.len() == WeightLifecycleStage::ALL.len()
    }
}

fn map_lifecycle_err<E>(err: WeightLifecycleError<E>) -> E
where
    E: std::fmt::Display + From<crate::Error>,
{
    match err {
        WeightLifecycleError::Canceled { .. } => E::from(crate::Error::Canceled),
        WeightLifecycleError::StageFailed { source, .. } => source,
        WeightLifecycleError::OutOfOrder { .. } => E::from(crate::Error::Msg(err.to_string())),
    }
}

enum ComponentConfig<'a> {
    Discover,
    Selected(Option<&'a serde_json::Value>),
}

enum PlanInput<'a> {
    Source(&'a WeightsSource),
    DirPaths {
        dir: &'a Path,
        paths: &'a [PathBuf],
        config: ComponentConfig<'a>,
    },
}

fn discover_source_files(source: &WeightsSource) -> Vec<(PathBuf, u64)> {
    match source {
        WeightsSource::File(path) => {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            vec![(path.clone(), size)]
        }
        WeightsSource::Dir(dir) => visible_safetensors(dir)
            .unwrap_or_default()
            .into_iter()
            .map(|name| {
                let path = dir.join(name);
                let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                (path, size)
            })
            .collect(),
    }
}

fn stat_explicit_paths(paths: &[PathBuf]) -> Vec<(PathBuf, u64)> {
    paths
        .iter()
        .map(|path| {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            (path.clone(), size)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_plan_stages<E>(
    driver: &mut WeightLifecycleDriver<'_>,
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    input: PlanInput<'_>,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
) -> std::result::Result<CompiledWeightPlan, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    let discovered_files = driver
        .run_stage_tracked(
            WeightLifecycleStage::Stage,
            Some("stage_lexical_source"),
            |tracker| {
                tracker.check_cancel_or(|| E::from(crate::Error::Canceled))?;
                match input {
                    PlanInput::Source(WeightsSource::Dir(p)) if !p.is_dir() => {
                        Err(E::from(crate::Error::Msg(format!(
                            "component '{component_id}': expected directory at {}",
                            p.display()
                        ))))
                    }
                    PlanInput::Source(WeightsSource::File(p)) if !p.is_file() => {
                        Err(E::from(crate::Error::Msg(format!(
                            "component '{component_id}': expected file at {}",
                            p.display()
                        ))))
                    }
                    PlanInput::Source(source) => {
                        let discovered = discover_source_files(source);
                        if !discovered.is_empty() {
                            tracker.set_file_counts(discovered.len(), Some(discovered.len()));
                        }
                        Ok(discovered)
                    }
                    PlanInput::DirPaths { dir, paths, .. } => {
                        if !dir.is_dir() {
                            return Err(E::from(crate::Error::Msg(format!(
                                "component '{component_id}': expected directory at {}",
                                dir.display()
                            ))));
                        }
                        if paths.is_empty() {
                            return Err(E::from(crate::Error::Msg(format!(
                                "component '{component_id}': no checkpoint paths provided in {}",
                                dir.display()
                            ))));
                        }
                        for p in paths {
                            if !p.is_file() {
                                return Err(E::from(crate::Error::Msg(format!(
                                    "component '{component_id}': expected file at {}",
                                    p.display()
                                ))));
                            }
                        }
                        let discovered = stat_explicit_paths(paths);
                        tracker.set_file_counts(discovered.len(), Some(discovered.len()));
                        Ok(discovered)
                    }
                }
            },
        )
        .map_err(map_lifecycle_err)?;
    if !discovered_files.is_empty() {
        driver.register_component_files(discovered_files);
    }

    let comp_inv = driver
        .run_stage_tracked(
            WeightLifecycleStage::PinSeal,
            Some("pin_and_inspect_headers"),
            |tracker| -> std::result::Result<ComponentHeaderInventory, E> {
                tracker.check_cancel_or(|| E::from(crate::Error::Canceled))?;
                let mut on_file = |_path: &Path| {
                    tracker
                        .record_file_checked_or(|| WeightPlanError::Canceled)
                        .map(|_| ())
                };
                let inv = match input {
                    PlanInput::Source(WeightsSource::Dir(dir)) => {
                        ComponentHeaderInventory::inspect_safetensors_dir_cancelable(
                            component_id,
                            dir,
                            prepared_pins,
                            false,
                            cancel,
                            &mut on_file,
                        )
                    }
                    PlanInput::Source(WeightsSource::File(file)) => {
                        ComponentHeaderInventory::inspect_single_file_cancelable(
                            component_id,
                            file,
                            prepared_pins,
                            false,
                            cancel,
                            &mut on_file,
                        )
                    }
                    PlanInput::DirPaths {
                        paths,
                        config: ComponentConfig::Selected(config),
                        ..
                    } => ComponentHeaderInventory::inspect_selected_safetensors_paths(
                        component_id,
                        paths,
                        config,
                        prepared_pins,
                        cancel,
                        &mut on_file,
                    ),
                    PlanInput::DirPaths { dir, paths, .. } => {
                        ComponentHeaderInventory::inspect_safetensors_dir_paths_cancelable(
                            component_id,
                            dir,
                            paths,
                            prepared_pins,
                            false,
                            cancel,
                            &mut on_file,
                        )
                    }
                }
                .map_err(|err| E::from(crate::Error::from(err)))?;
                Ok(inv)
            },
        )
        .map_err(map_lifecycle_err)?;

    let inventory = HeaderInventory::new().with_component(comp_inv);
    let registry = CheckpointCodecRegistry::weight_plan_default();
    let target = WeightPlanCompileTarget::new(backend, selected_tier).with_cancel(cancel);

    let compiled = driver
        .run_stage_tracked(
            WeightLifecycleStage::Plan,
            Some("compile_weight_plan"),
            |tracker| {
                tracker.check_cancel_or(|| E::from(crate::Error::Canceled))?;
                compile_weight_plan(plan, &inventory, &registry, target)
                    .map_err(|err| E::from(crate::Error::from(err)))
            },
        )
        .map_err(map_lifecycle_err)?;

    if driver.planned_total_bytes().is_none() {
        if let Some(comp) = compiled.component(component_id) {
            if comp.source_bytes > 0 {
                driver.set_planned_total_bytes(comp.source_bytes);
            }
        }
    }
    Ok(compiled)
}

/// Compile a declarative [`WeightPlan`] for one component source purely from file headers
/// (Stages 1–3: `Stage -> PinSeal -> Plan`) before any tensor payload is mmap'd or moved to GPU.
///
/// Parameterized by [`WeightPlanBackend`] so Candle and MLX share one canonical lifecycle driver.
#[allow(clippy::too_many_arguments)]
pub fn compile_component_source(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> crate::Result<CompiledWeightPlan> {
    let activity = LoadActivityContext::capture();
    let activity_path = match source {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.as_path(),
    };
    let mut driver =
        WeightLifecycleDriver::new(component_id, activity_path, cancel, activity, hooks);
    run_plan_stages(
        &mut driver,
        backend,
        plan,
        component_id,
        PlanInput::Source(source),
        selected_tier,
        prepared_pins,
        cancel,
    )
}

/// Compile a declarative [`WeightPlan`] for an explicit list of resolved `.safetensors` files
/// inside `dir` (Stages 1–3: `Stage -> PinSeal -> Plan`) without globbing other co-located
/// `.safetensors` files in `dir`.
#[allow(clippy::too_many_arguments)]
pub fn compile_component_paths(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    paths: &[PathBuf],
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> crate::Result<CompiledWeightPlan> {
    let activity = LoadActivityContext::capture();
    let mut driver = WeightLifecycleDriver::new(component_id, dir, cancel, activity, hooks);
    run_plan_stages(
        &mut driver,
        backend,
        plan,
        component_id,
        PlanInput::DirPaths {
            dir,
            paths,
            config: ComponentConfig::Discover,
        },
        selected_tier,
        prepared_pins,
        cancel,
    )
}

/// Complete backend-parameterized 10-stage weight lifecycle driver (`Stage -> PinSeal -> Plan ->
/// Decode -> Layout -> Quantize -> Residency -> Bind -> Adapters -> Receipt`), returning the bound
/// component together with its typed [`WeightPlanReceipt`].
///
/// Fails closed during Stages 1–3 before `decode` ever runs.
#[allow(clippy::too_many_arguments)]
pub fn execute_weight_lifecycle<E, T, D, L, Q, R, B, A>(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan) -> std::result::Result<D, E>,
    layout: impl FnOnce(&CompiledWeightPlan, D) -> std::result::Result<L, E>,
    quantize: impl FnOnce(&CompiledWeightPlan, L) -> std::result::Result<Q, E>,
    residency: impl FnOnce(&CompiledWeightPlan, Q) -> std::result::Result<R, E>,
    bind: impl FnOnce(&CompiledWeightPlan, R) -> std::result::Result<B, E>,
    adapters: impl FnOnce(&CompiledWeightPlan, B) -> std::result::Result<A, E>,
    finalize: impl FnOnce(A, WeightPlanReceipt) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    execute_weight_lifecycle_tracked(
        backend,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        |compiled, _| decode(compiled),
        |compiled, d, _| layout(compiled, d),
        |compiled, l, _| quantize(compiled, l),
        |compiled, q, _| residency(compiled, q),
        |compiled, r, _| bind(compiled, r),
        |compiled, b, _| adapters(compiled, b),
        |a, receipt, _| finalize(a, receipt),
    )
}

/// Complete backend-parameterized 10-stage weight lifecycle driver over an explicit list of
/// resolved `.safetensors` files in `dir` (never globbing other co-located `.safetensors` files
/// such as overlapping shard sets, `.fp16.safetensors` copies, or LoRA sidecars).
#[allow(clippy::too_many_arguments)]
pub fn execute_weight_lifecycle_for_paths<E, T, D, L, Q, R, B, A>(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    paths: &[PathBuf],
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan) -> std::result::Result<D, E>,
    layout: impl FnOnce(&CompiledWeightPlan, D) -> std::result::Result<L, E>,
    quantize: impl FnOnce(&CompiledWeightPlan, L) -> std::result::Result<Q, E>,
    residency: impl FnOnce(&CompiledWeightPlan, Q) -> std::result::Result<R, E>,
    bind: impl FnOnce(&CompiledWeightPlan, R) -> std::result::Result<B, E>,
    adapters: impl FnOnce(&CompiledWeightPlan, B) -> std::result::Result<A, E>,
    finalize: impl FnOnce(A, WeightPlanReceipt) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    execute_weight_lifecycle_input_tracked(
        backend,
        plan,
        component_id,
        dir,
        PlanInput::DirPaths {
            dir,
            paths,
            config: ComponentConfig::Discover,
        },
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        |compiled, _| decode(compiled),
        |compiled, d, _| layout(compiled, d),
        |compiled, l, _| quantize(compiled, l),
        |compiled, q, _| residency(compiled, q),
        |compiled, r, _| bind(compiled, r),
        |compiled, b, _| adapters(compiled, b),
        |a, receipt, _| finalize(a, receipt),
    )
}

/// Run the weight lifecycle on the listed files and exact authorized component config.
/// Passing no config deliberately disables all sibling metadata discovery.
#[allow(clippy::too_many_arguments)]
pub fn execute_weight_lifecycle_for_selected_paths<E, T, D, L, Q, R, B, A>(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    paths: &[PathBuf],
    config: Option<&serde_json::Value>,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan) -> std::result::Result<D, E>,
    layout: impl FnOnce(&CompiledWeightPlan, D) -> std::result::Result<L, E>,
    quantize: impl FnOnce(&CompiledWeightPlan, L) -> std::result::Result<Q, E>,
    residency: impl FnOnce(&CompiledWeightPlan, Q) -> std::result::Result<R, E>,
    bind: impl FnOnce(&CompiledWeightPlan, R) -> std::result::Result<B, E>,
    adapters: impl FnOnce(&CompiledWeightPlan, B) -> std::result::Result<A, E>,
    finalize: impl FnOnce(A, WeightPlanReceipt) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    execute_weight_lifecycle_input_tracked(
        backend,
        plan,
        component_id,
        dir,
        PlanInput::DirPaths {
            dir,
            paths,
            config: ComponentConfig::Selected(config),
        },
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        |compiled, _| decode(compiled),
        |compiled, d, _| layout(compiled, d),
        |compiled, l, _| quantize(compiled, l),
        |compiled, q, _| residency(compiled, q),
        |compiled, r, _| bind(compiled, r),
        |compiled, b, _| adapters(compiled, b),
        |a, receipt, _| finalize(a, receipt),
    )
}

/// Tracked 10-stage weight lifecycle driver: identical to [`execute_weight_lifecycle`], handing
/// each post-plan stage its [`LoadProgressTracker`] so decode/layout/quantize loops report exact
/// monotonic byte progress and poll [`CancelFlag`] cooperatively at batch/tensor boundaries.
#[allow(clippy::too_many_arguments)]
pub fn execute_weight_lifecycle_tracked<E, T, D, L, Q, R, B, A>(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan, &LoadProgressTracker) -> std::result::Result<D, E>,
    layout: impl FnOnce(&CompiledWeightPlan, D, &LoadProgressTracker) -> std::result::Result<L, E>,
    quantize: impl FnOnce(&CompiledWeightPlan, L, &LoadProgressTracker) -> std::result::Result<Q, E>,
    residency: impl FnOnce(&CompiledWeightPlan, Q, &LoadProgressTracker) -> std::result::Result<R, E>,
    bind: impl FnOnce(&CompiledWeightPlan, R, &LoadProgressTracker) -> std::result::Result<B, E>,
    adapters: impl FnOnce(&CompiledWeightPlan, B, &LoadProgressTracker) -> std::result::Result<A, E>,
    finalize: impl FnOnce(A, WeightPlanReceipt, &LoadProgressTracker) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    let activity_path = match source {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.as_path(),
    };
    execute_weight_lifecycle_input_tracked(
        backend,
        plan,
        component_id,
        activity_path,
        PlanInput::Source(source),
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        decode,
        layout,
        quantize,
        residency,
        bind,
        adapters,
        finalize,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_weight_lifecycle_input_tracked<E, T, D, L, Q, R, B, A>(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    activity_path: &Path,
    input: PlanInput<'_>,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan, &LoadProgressTracker) -> std::result::Result<D, E>,
    layout: impl FnOnce(&CompiledWeightPlan, D, &LoadProgressTracker) -> std::result::Result<L, E>,
    quantize: impl FnOnce(&CompiledWeightPlan, L, &LoadProgressTracker) -> std::result::Result<Q, E>,
    residency: impl FnOnce(&CompiledWeightPlan, Q, &LoadProgressTracker) -> std::result::Result<R, E>,
    bind: impl FnOnce(&CompiledWeightPlan, R, &LoadProgressTracker) -> std::result::Result<B, E>,
    adapters: impl FnOnce(&CompiledWeightPlan, B, &LoadProgressTracker) -> std::result::Result<A, E>,
    finalize: impl FnOnce(A, WeightPlanReceipt, &LoadProgressTracker) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    let activity = LoadActivityContext::capture();
    let mut driver =
        WeightLifecycleDriver::new(component_id, activity_path, cancel, activity, hooks);

    let compiled = run_plan_stages(
        &mut driver,
        backend,
        plan,
        component_id,
        input,
        selected_tier,
        prepared_pins,
        cancel,
    )?;

    let decoded = driver
        .run_stage_tracked(WeightLifecycleStage::Decode, None, |tracker| {
            decode(&compiled, tracker)
        })
        .map_err(map_lifecycle_err)?;
    let laid_out = driver
        .run_stage_tracked(WeightLifecycleStage::Layout, None, |tracker| {
            layout(&compiled, decoded, tracker)
        })
        .map_err(map_lifecycle_err)?;
    let quantized = driver
        .run_stage_tracked(WeightLifecycleStage::Quantize, None, |tracker| {
            quantize(&compiled, laid_out, tracker)
        })
        .map_err(map_lifecycle_err)?;
    let placed = driver
        .run_stage_tracked(WeightLifecycleStage::Residency, None, |tracker| {
            residency(&compiled, quantized, tracker)
        })
        .map_err(map_lifecycle_err)?;
    let bound = driver
        .run_stage_tracked(WeightLifecycleStage::Bind, None, |tracker| {
            bind(&compiled, placed, tracker)
        })
        .map_err(map_lifecycle_err)?;
    let adapted = driver
        .run_stage_tracked(WeightLifecycleStage::Adapters, None, |tracker| {
            adapters(&compiled, bound, tracker)
        })
        .map_err(map_lifecycle_err)?;
    driver
        .run_stage_tracked(
            WeightLifecycleStage::Receipt,
            Some(&compiled.receipt.plan_digest_sha256),
            |tracker| finalize(adapted, compiled.receipt.clone(), tracker),
        )
        .map_err(map_lifecycle_err)
}

#[cfg(test)]
mod lifecycle_unit_tests {
    use super::*;
    use crate::load_activity::{LoadActivity, LoadActivityObserver};
    use crate::weight_plan::{
        BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyExpectation, KeyRules,
        QuantPredicate, SourceDialect, WeightExpectation,
    };
    use std::cell::{Cell, RefCell};

    fn write_safetensors_fixture(path: &Path, tensors: &[(&str, &str, Vec<usize>, usize)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in tensors {
            let end = offset + byte_len;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.resize(out.len() + offset, 0);
        std::fs::write(path, out).unwrap();
    }

    #[derive(Clone, Default)]
    struct ResourceTracker {
        live: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        cleanups: Arc<AtomicUsize>,
    }

    impl ResourceTracker {
        fn acquire(&self) -> StagedResource {
            let now = self.live.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            StagedResource {
                live: self.live.clone(),
            }
        }
        fn live(&self) -> usize {
            self.live.load(Ordering::SeqCst)
        }
        fn record_cleanup(&self) {
            self.cleanups.fetch_add(1, Ordering::SeqCst);
        }
        fn cleanups(&self) -> usize {
            self.cleanups.load(Ordering::SeqCst)
        }
    }

    struct StagedResource {
        live: Arc<AtomicUsize>,
    }

    impl Drop for StagedResource {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Tier 0 WGT-5 acceptance: cancellation at EACH of the 10 canonical `WeightLifecycleStage`
    /// stages fails closed with `Canceled`, drops all acquired partial state + runs cleanup,
    /// clears `LoadActivity`, and leaves the driver/slot ready for a clean subsequent execution.
    #[test]
    fn cancellation_at_every_one_of_ten_lifecycle_stages_cleans_up_and_recovers() {
        for cancel_stage in WeightLifecycleStage::ALL {
            for mode in ["before_stage", "during_stage"] {
                let activities = Arc::new(Mutex::new(Vec::<Option<LoadActivity>>::new()));
                let sink = activities.clone();
                let _observer = LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));

                let resources = ResourceTracker::default();
                let cancel = CancelFlag::new();
                let mut hooks = RecordingLifecycleHooks::new();
                let mut driver = WeightLifecycleDriver::new(
                    "transformer",
                    "transformer/model-00001.safetensors",
                    &cancel,
                    LoadActivityContext::capture(),
                    &mut hooks,
                )
                .with_component_files([
                    (PathBuf::from("transformer/model-00001.safetensors"), 1024),
                    (PathBuf::from("transformer/model-00002.safetensors"), 1024),
                ]);

                let mut acquired = Vec::new();
                let mut hit_err = None;
                for stage in WeightLifecycleStage::ALL {
                    if stage == cancel_stage && mode == "before_stage" {
                        cancel.cancel();
                    }
                    let res_tracker = resources.clone();
                    let cancel_ref = cancel.clone();
                    let res = driver.run_stage_with_cleanup(
                        stage,
                        Some(stage.as_str()),
                        || {
                            res_tracker.record_cleanup();
                        },
                        |tracker| {
                            let staged = res_tracker.acquire();
                            if stage == WeightLifecycleStage::Decode {
                                tracker.record_bytes(256).map_err(|e| e.to_string())?;
                            }
                            if stage == cancel_stage && mode == "during_stage" {
                                cancel_ref.cancel();
                                // Partial resource acquired inside the cancelled stage must drop.
                                drop(staged);
                                return Err("cancelled mid-stage".to_owned());
                            }
                            Ok(staged)
                        },
                    );
                    match res {
                        Ok(handle) => acquired.push(handle),
                        Err(err) => {
                            hit_err = Some(err);
                            break;
                        }
                    }
                }

                // Caller drops any earlier-stage partial handles on error.
                drop(acquired);

                match hit_err {
                    Some(WeightLifecycleError::Canceled {
                        stage,
                        component_id,
                    }) => {
                        assert_eq!(stage, cancel_stage, "mode={mode}");
                        assert_eq!(component_id, "transformer", "mode={mode}");
                    }
                    other => {
                        panic!("expected Canceled at {cancel_stage:?} ({mode}), got {other:?}")
                    }
                }
                assert_eq!(
                    resources.live(),
                    0,
                    "all acquired partial resources must drop at {cancel_stage:?} ({mode})"
                );
                assert_eq!(
                    resources.cleanups(),
                    1,
                    "cleanup callback must fire once on cancel at {cancel_stage:?} ({mode})"
                );
                assert!(
                    !driver.is_complete(),
                    "cancelled lifecycle must not mark complete at {cancel_stage:?} ({mode})"
                );
                if let Some(last) = activities.lock().unwrap().last() {
                    assert_eq!(
                        last, &None,
                        "LoadActivity must clear to None after cancel at {cancel_stage:?} ({mode})"
                    );
                }

                // Subsequent request with a fresh CancelFlag runs all 10 stages cleanly!
                let fresh_cancel = CancelFlag::new();
                let mut hooks_ok = RecordingLifecycleHooks::new();
                let mut driver_ok = WeightLifecycleDriver::new(
                    "transformer",
                    "transformer/model-00001.safetensors",
                    &fresh_cancel,
                    LoadActivityContext::capture(),
                    &mut hooks_ok,
                )
                .with_component_files([
                    (PathBuf::from("transformer/model-00001.safetensors"), 1024),
                    (PathBuf::from("transformer/model-00002.safetensors"), 1024),
                ]);
                for stage in WeightLifecycleStage::ALL {
                    let _handle = driver_ok
                        .run_stage_tracked(stage, Some(stage.as_str()), |tracker| {
                            if stage == WeightLifecycleStage::Decode {
                                tracker.record_bytes(2048).map_err(|e| e.to_string())?;
                            }
                            Ok::<_, String>(resources.acquire())
                        })
                        .expect("subsequent request must succeed cleanly");
                }
                assert!(driver_ok.is_complete());
                assert_eq!(
                    hooks_ok.entered_stages(),
                    WeightLifecycleStage::ALL.to_vec()
                );
                assert_eq!(hooks_ok.exited_stages(), WeightLifecycleStage::ALL.to_vec());
                assert_eq!(resources.live(), 0);
            }
        }
    }

    /// Tier 0 WGT-2 acceptance: truthful, generic, monotonic `LoadActivity` progress across a
    /// multi-component load (`text_encoder` + `transformer`), with real file counts, real byte
    /// totals, zero synthetic fake jumps, and zero backward regressions.
    #[test]
    fn truthful_generic_progress_is_monotonic_across_multi_component_ten_stage_loads() {
        let dir = tempfile::tempdir().unwrap();
        let te_dir = dir.path().join("text_encoder");
        let dit_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&te_dir).unwrap();
        std::fs::create_dir_all(&dit_dir).unwrap();

        write_safetensors_fixture(
            &te_dir.join("model-00001-of-00002.safetensors"),
            &[("te.w0", "BF16", vec![16, 16], 512)],
        );
        write_safetensors_fixture(
            &te_dir.join("model-00002-of-00002.safetensors"),
            &[("te.w1", "BF16", vec![16, 16], 512)],
        );
        write_safetensors_fixture(
            &dit_dir.join("model-00001-of-00002.safetensors"),
            &[("dit.w0", "BF16", vec![32, 16], 1024)],
        );
        write_safetensors_fixture(
            &dit_dir.join("model-00002-of-00002.safetensors"),
            &[("dit.w1", "BF16", vec![32, 32], 2048)],
        );

        let te_plan = WeightPlan::new(
            "multi_comp_te",
            vec![ComponentPlan {
                component_id: "text_encoder".into(),
                required: true,
                subdir: Some("text_encoder".into()),
                accepted_dialects: vec![
                    SourceDialect::Diffusers,
                    SourceDialect::ShardedSafetensors,
                ],
                key_rules: KeyRules::identity("te-v1"),
                layout_rules: Vec::new(),
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation {
                    required_keys: vec![
                        KeyExpectation::required("te.w0"),
                        KeyExpectation::required("te.w1"),
                    ],
                    ..Default::default()
                },
            }],
        );
        let dit_plan = WeightPlan::new(
            "multi_comp_dit",
            vec![ComponentPlan {
                component_id: "transformer".into(),
                required: true,
                subdir: Some("transformer".into()),
                accepted_dialects: vec![
                    SourceDialect::Diffusers,
                    SourceDialect::ShardedSafetensors,
                ],
                key_rules: KeyRules::identity("dit-v1"),
                layout_rules: Vec::new(),
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation {
                    required_keys: vec![
                        KeyExpectation::required("dit.w0"),
                        KeyExpectation::required("dit.w1"),
                    ],
                    ..Default::default()
                },
            }],
        );

        let events = Arc::new(Mutex::new(Vec::<Option<LoadActivity>>::new()));
        let sink = events.clone();
        let _observer = LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));
        let cancel = CancelFlag::new();

        for (plan, component_id, comp_dir, expected_total_bytes) in [
            (&te_plan, "text_encoder", &te_dir, 1024u64),
            (&dit_plan, "transformer", &dit_dir, 3072u64),
        ] {
            let mut hooks = RecordingLifecycleHooks::new();
            let receipt: WeightPlanReceipt =
                execute_weight_lifecycle_tracked::<crate::Error, _, _, _, _, _, _, _>(
                    WeightPlanBackend::Candle,
                    plan,
                    component_id,
                    &WeightsSource::Dir(comp_dir.clone()),
                    None,
                    None,
                    &cancel,
                    &mut hooks,
                    |compiled, tracker| {
                        let comp = compiled.component(component_id).unwrap();
                        let mut guard = BatchCancelGuard::with_tracker(&cancel, tracker);
                        for tensor in &comp.tensors {
                            guard.checkpoint_batch(tensor.source_bytes)?;
                        }
                        guard.commit();
                        Ok(())
                    },
                    |_, (), _| Ok(()),
                    |_, (), _| Ok(()),
                    |_, (), _| Ok(()),
                    |_, (), _| Ok(()),
                    |_, (), _| Ok(()),
                    |(), receipt, _| Ok(receipt),
                )
                .unwrap();
            assert_eq!(hooks.entered_stages(), WeightLifecycleStage::ALL.to_vec());
            assert_eq!(receipt.total_source_bytes, expected_total_bytes);
        }

        let observed = events.lock().unwrap();
        assert_eq!(observed.last(), Some(&None));

        for (component_label, comp_dir, expected_payload_bytes) in [
            ("text encoder", &te_dir, 1024u64),
            ("transformer", &dit_dir, 3072u64),
        ] {
            let shard0 = comp_dir.join("model-00001-of-00002.safetensors");
            let shard1 = comp_dir.join("model-00002-of-00002.safetensors");
            let shard0_len = std::fs::metadata(&shard0).unwrap().len();
            let shard1_len = std::fs::metadata(&shard1).unwrap().len();
            let expected_component_total = shard0_len + shard1_len;

            let comp_events: Vec<&LoadActivity> = observed
                .iter()
                .flatten()
                .filter(|a| a.component == component_label)
                .collect();
            assert!(
                comp_events
                    .iter()
                    .all(|a| a.total_files.is_none() || a.total_files == Some(2)),
                "{component_label} must never emit synthetic stage-count total_files (e.g. 1/10)"
            );
            assert!(
                comp_events
                    .iter()
                    .any(|a| a.phase == LoadActivityPhase::Checking && a.total_files == Some(2)),
                "{component_label} must report real Checking file count (2)"
            );
            assert!(
                comp_events.iter().any(|a| {
                    a.phase == LoadActivityPhase::Verifying
                        && a.files_checked == 1
                        && a.total_files == Some(2)
                }),
                "{component_label} must advance Verifying file count per file (1/2)"
            );
            assert!(
                comp_events.iter().any(|a| {
                    a.phase == LoadActivityPhase::Verifying
                        && a.files_checked == 2
                        && a.total_files == Some(2)
                }),
                "{component_label} must report real Verifying file count (2/2)"
            );
            let loading_events: Vec<&LoadActivity> = comp_events
                .iter()
                .copied()
                .filter(|a| a.phase == LoadActivityPhase::Loading)
                .collect();
            assert!(
                !loading_events.is_empty(),
                "{component_label} must emit Loading byte progress"
            );
            let component_bytes: Vec<u64> = loading_events
                .iter()
                .map(|a| a.component_bytes_read)
                .collect();
            assert!(
                component_bytes.windows(2).all(|w| w[0] <= w[1]),
                "{component_label} component loading bytes regressed: {component_bytes:?}"
            );
            assert_eq!(
                component_bytes.last(),
                Some(&expected_payload_bytes),
                "{component_label} component loading bytes must reach exact decoded bytes"
            );
            // Both shards must be accounted to their own paths (never billing all shards onto shard[0]).
            let distinct_files: std::collections::BTreeSet<&Path> =
                loading_events.iter().map(|a| a.file.as_path()).collect();
            assert_eq!(
                distinct_files.len(),
                2,
                "{component_label} must account multi-shard progress across both shards, got {distinct_files:?}"
            );
            for ev in &loading_events {
                let expected_file_len = if ev.file.ends_with("model-00001-of-00002.safetensors") {
                    shard0_len
                } else {
                    shard1_len
                };
                assert_eq!(
                    ev.total_bytes,
                    Some(expected_file_len),
                    "{component_label} shard total_bytes must match actual shard size"
                );
                assert!(
                    ev.bytes_read <= expected_file_len,
                    "{component_label} shard bytes_read ({}) must not overshoot shard size ({expected_file_len})",
                    ev.bytes_read
                );
                assert_eq!(
                    ev.component_total_bytes,
                    Some(expected_component_total),
                    "{component_label} component_total_bytes must equal sum of shard sizes"
                );
                assert!(
                    ev.component_bytes_read <= expected_component_total,
                    "{component_label} component_bytes_read ({}) must not overshoot component_total_bytes ({expected_component_total})",
                    ev.component_bytes_read
                );
            }
        }
    }

    #[test]
    fn pin_seal_cancels_per_file_and_omits_synthetic_stage_file_counts() {
        let dir = tempfile::tempdir().unwrap();
        let dit_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&dit_dir).unwrap();
        write_safetensors_fixture(
            &dit_dir.join("model-00001-of-00002.safetensors"),
            &[("dit.w0", "BF16", vec![16, 16], 512)],
        );
        // Deliberately corrupt shard 2: if PinSeal runs atomically before checking cancel between
        // files, it will fail with a header-parse error instead of Canceled!
        std::fs::write(
            dit_dir.join("model-00002-of-00002.safetensors"),
            b"not-a-valid-safetensors-header",
        )
        .unwrap();

        let plan = WeightPlan::new(
            "pin_seal_cancel_test",
            vec![ComponentPlan {
                component_id: "transformer".into(),
                required: true,
                subdir: Some("transformer".into()),
                accepted_dialects: vec![
                    SourceDialect::Diffusers,
                    SourceDialect::ShardedSafetensors,
                ],
                key_rules: KeyRules::identity("dit-v1"),
                layout_rules: Vec::new(),
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation::default(),
            }],
        );

        let events = Arc::new(Mutex::new(Vec::<Option<LoadActivity>>::new()));
        let sink = events.clone();
        let cancel = CancelFlag::new();
        let trigger = cancel.clone();
        let _observer = LoadActivityObserver::new(move |ev| {
            if ev.as_ref().is_some_and(|a| {
                a.phase == LoadActivityPhase::Verifying
                    && a.files_checked == 1
                    && a.total_files == Some(2)
            }) {
                trigger.cancel();
            }
            sink.lock().unwrap().push(ev);
        });

        let mut hooks = RecordingLifecycleHooks::new();
        let err = compile_component_source(
            WeightPlanBackend::Candle,
            &plan,
            "transformer",
            &WeightsSource::Dir(dit_dir),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap_err();
        assert!(
            matches!(err, crate::Error::Canceled),
            "expected per-file PinSeal cancel before corrupt shard 2, got {err}"
        );

        let observed = events.lock().unwrap();
        assert_eq!(observed.last(), Some(&None));
        assert!(
            observed
                .iter()
                .flatten()
                .all(|a| a.total_files != Some(WeightLifecycleStage::ALL.len())),
            "must never emit synthetic stage-count total_files = 10"
        );
        let verifying_counts: Vec<usize> = observed
            .iter()
            .flatten()
            .filter(|a| a.phase == LoadActivityPhase::Verifying)
            .map(|a| a.files_checked)
            .collect();
        assert!(
            verifying_counts.contains(&0) && verifying_counts.contains(&1),
            "PinSeal must start at 0/2 and advance to 1/2 after shard 1, got {verifying_counts:?}"
        );
        assert!(
            !verifying_counts.contains(&2),
            "PinSeal must abort before inspecting shard 2, got {verifying_counts:?}"
        );
    }

    #[test]
    fn decode_with_instrumented_reader_does_not_open_duplicate_scopes_or_overshoot() {
        let dir = tempfile::tempdir().unwrap();
        let dit_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&dit_dir).unwrap();
        let shard0 = dit_dir.join("model-00001-of-00002.safetensors");
        let shard1 = dit_dir.join("model-00002-of-00002.safetensors");
        write_safetensors_fixture(&shard0, &[("dit.w0", "BF16", vec![16, 16], 512)]);
        write_safetensors_fixture(&shard1, &[("dit.w1", "BF16", vec![32, 16], 1024)]);
        let shard0_len = std::fs::metadata(&shard0).unwrap().len();
        let shard1_len = std::fs::metadata(&shard1).unwrap().len();
        let total_len = shard0_len + shard1_len;

        let plan = WeightPlan::new(
            "instrumented_reader_test",
            vec![ComponentPlan {
                component_id: "transformer".into(),
                required: true,
                subdir: Some("transformer".into()),
                accepted_dialects: vec![
                    SourceDialect::Diffusers,
                    SourceDialect::ShardedSafetensors,
                ],
                key_rules: KeyRules::identity("dit-v1"),
                layout_rules: Vec::new(),
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation {
                    required_keys: vec![
                        KeyExpectation::required("dit.w0"),
                        KeyExpectation::required("dit.w1"),
                    ],
                    ..Default::default()
                },
            }],
        );

        let events = Arc::new(Mutex::new(Vec::<Option<LoadActivity>>::new()));
        let sink = events.clone();
        let _observer = LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));
        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();

        let receipt: WeightPlanReceipt =
            execute_weight_lifecycle::<crate::Error, _, _, _, _, _, _, _>(
                WeightPlanBackend::Candle,
                &plan,
                "transformer",
                &WeightsSource::Dir(dit_dir.clone()),
                None,
                None,
                &cancel,
                &mut hooks,
                |_compiled| {
                    // Already-instrumented reader consumes both shards directly without touching
                    // `LoadProgressTracker`: lifecycle driver must NOT open a competing scope.
                    let _b0 =
                        load_progress::reader::read_with_phase(&shard0, LoadActivityPhase::Loading)
                            .map_err(|e| crate::Error::Msg(e.to_string()))?;
                    let _b1 =
                        load_progress::reader::read_with_phase(&shard1, LoadActivityPhase::Loading)
                            .map_err(|e| crate::Error::Msg(e.to_string()))?;
                    Ok(())
                },
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |_, ()| Ok(()),
                |(), receipt| Ok(receipt),
            )
            .unwrap();
        assert_eq!(receipt.total_source_bytes, 1536);

        let observed = events.lock().unwrap();
        assert_eq!(observed.last(), Some(&None));
        let loading: Vec<&LoadActivity> = observed
            .iter()
            .flatten()
            .filter(|a| a.phase == LoadActivityPhase::Loading)
            .collect();
        assert!(!loading.is_empty());
        let comp_bytes: Vec<u64> = loading.iter().map(|a| a.component_bytes_read).collect();
        assert!(
            comp_bytes.windows(2).all(|w| w[0] <= w[1]),
            "component_bytes_read regressed: {comp_bytes:?}"
        );
        assert_eq!(comp_bytes.last(), Some(&total_len));
        for ev in &loading {
            let expected_len = if ev.file.ends_with("model-00001-of-00002.safetensors") {
                shard0_len
            } else {
                shard1_len
            };
            assert_eq!(ev.total_bytes, Some(expected_len));
            assert!(ev.bytes_read <= expected_len);
            assert_eq!(ev.component_total_bytes, Some(total_len));
            assert!(ev.component_bytes_read <= total_len);
        }
    }

    /// Tier 0 WGT-5 / PIPE-15 acceptance: `CancellableSlot` enforces never-co-resident
    /// drop-before-load, cleans up partial/newly-loaded state on cancellation at every swap
    /// boundary, and lets a subsequent request run cleanly on the exact same slot.
    #[test]
    fn cancellable_slot_enforces_never_co_resident_cleanup_and_subsequent_recovery() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum ExpertKey {
            High,
            Low,
        }

        let log = RefCell::new(Vec::<&'static str>::new());
        let live = Cell::new(0usize);
        let peak = Cell::new(0usize);

        struct Witness<'a> {
            tag: &'static str,
            log: &'a RefCell<Vec<&'static str>>,
            live: &'a Cell<usize>,
        }
        impl Drop for Witness<'_> {
            fn drop(&mut self) {
                self.live.set(self.live.get() - 1);
                self.log.borrow_mut().push(self.tag);
            }
        }
        let spawn = |born: &'static str, died: &'static str| -> Witness<'_> {
            let now = live.get() + 1;
            live.set(now);
            if now > peak.get() {
                peak.set(now);
            }
            log.borrow_mut().push(born);
            Witness {
                tag: died,
                log: &log,
                live: &live,
            }
        };

        let mut slot = CancellableSlot::<ExpertKey, Witness<'_>>::new();

        // Request 1: load High, then cancel right AFTER evicting High (before Low loads).
        let cancel_req1 = CancelFlag::new();
        slot.swap_to(
            ExpertKey::High,
            &cancel_req1,
            || "cancelled",
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
            |_| Ok(spawn("load-high", "drop-high")),
        )
        .unwrap();
        assert_eq!(slot.active_key(), Some(&ExpertKey::High));

        let err = slot
            .swap_to(
                ExpertKey::Low,
                &cancel_req1,
                || "cancelled",
                || {
                    log.borrow_mut().push("evict");
                    cancel_req1.cancel(); // cancel arrives during eviction of High
                    Ok(())
                },
                |_| Ok(spawn("load-low-should-not-run", "drop-low")),
            )
            .err();
        assert_eq!(err, Some("cancelled"));
        assert!(
            slot.is_empty(),
            "slot must be cleanly empty after cancelled swap"
        );
        assert_eq!(live.get(), 0);
        assert_eq!(peak.get(), 1);

        // Request 2: fresh CancelFlag; load High, then cancel right AFTER Low finishes loading.
        let cancel_req2 = CancelFlag::new();
        slot.swap_to(
            ExpertKey::High,
            &cancel_req2,
            || "cancelled",
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
            |_| Ok(spawn("load-high-2", "drop-high-2")),
        )
        .unwrap();

        let err2 = slot
            .swap_to(
                ExpertKey::Low,
                &cancel_req2,
                || "cancelled",
                || {
                    log.borrow_mut().push("evict");
                    Ok(())
                },
                |_| {
                    let w = spawn("load-low-2", "drop-low-2");
                    cancel_req2.cancel(); // cancel arrives right before commit
                    Ok(w)
                },
            )
            .err();
        assert_eq!(err2, Some("cancelled"));
        assert!(
            slot.is_empty(),
            "post-load cancel must drop newly loaded item and leave slot empty"
        );
        assert_eq!(live.get(), 0);
        assert_eq!(peak.get(), 1);

        // Request 3: fresh CancelFlag immediately runs High -> Low swap cleanly!
        let cancel_req3 = CancelFlag::new();
        slot.swap_to(
            ExpertKey::High,
            &cancel_req3,
            || "cancelled",
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
            |_| Ok(spawn("load-high-3", "drop-high-3")),
        )
        .unwrap();
        slot.swap_to(
            ExpertKey::Low,
            &cancel_req3,
            || "cancelled",
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
            |_| Ok(spawn("load-low-3", "drop-low-3")),
        )
        .unwrap();
        assert_eq!(slot.active_key(), Some(&ExpertKey::Low));
        slot.clear::<&str>(|| {
            log.borrow_mut().push("evict");
            Ok(())
        })
        .unwrap();
        assert!(slot.is_empty());
        assert_eq!(live.get(), 0);
        assert_eq!(
            peak.get(),
            1,
            "experts must never be co-resident across normal or cancelled swaps"
        );
    }

    #[test]
    fn batch_cancel_guard_runs_cleanup_on_mid_batch_cancel_and_not_on_commit() {
        let cancel = CancelFlag::new();
        let cleaned = Cell::new(false);
        let events = Arc::new(Mutex::new(Vec::<Option<LoadActivity>>::new()));
        let sink = events.clone();
        let _observer = LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));

        {
            let tracker = LoadProgressTracker::from_current_context(
                "transformer",
                "transformer/model.safetensors",
                LoadActivityPhase::Loading,
                Some(300),
                cancel.clone(),
            );
            let mut guard = BatchCancelGuard::with_tracker(&cancel, &tracker)
                .with_cleanup(|| cleaned.set(true));
            guard.checkpoint_batch(100).unwrap();
            cancel.cancel();
            let err = guard.checkpoint_batch(100).unwrap_err();
            assert!(matches!(err, crate::Error::Canceled));
            assert_eq!(guard.batches_completed(), 1);
            assert_eq!(guard.bytes_completed(), 100);
        }
        assert!(
            cleaned.get(),
            "abort cleanup must run when guard drops uncommitted"
        );
        assert_eq!(events.lock().unwrap().last(), Some(&None));

        // Subsequent committed batch does NOT run abort cleanup.
        let fresh = CancelFlag::new();
        let cleaned2 = Cell::new(false);
        {
            let tracker = LoadProgressTracker::from_current_context(
                "transformer",
                "transformer/model.safetensors",
                LoadActivityPhase::Loading,
                Some(300),
                fresh.clone(),
            );
            let mut guard = BatchCancelGuard::with_tracker(&fresh, &tracker)
                .with_cleanup(|| cleaned2.set(true));
            guard.checkpoint_batch(100).unwrap();
            guard.checkpoint_batch(200).unwrap();
            assert_eq!(guard.batches_completed(), 2);
            assert_eq!(guard.bytes_completed(), 300);
            guard.commit();
        }
        assert!(
            !cleaned2.get(),
            "committed guard must not run abort cleanup"
        );
        assert_eq!(events.lock().unwrap().last(), Some(&None));
    }
}
