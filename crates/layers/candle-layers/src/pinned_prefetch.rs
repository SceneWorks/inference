//! Shared E11 `equiv-speed-droppable` async H2D double-buffered block prefetcher with pinned host
//! memory on Candle/CUDA (`OPT-15`, `SW-7442`).
//!
//! Under `REQUIREMENTS.md` E11, double-buffered async block prefetch is a **droppable speed rung**:
//! - On CUDA when budget covers at least 2 blocks (`window_size >= 2`, `block_count >= 2`) and
//!   optimized composition is **not** active, [`PinnedBlockPrefetcher`] allocates a dedicated
//!   non-blocking CUDA H2D transfer stream (`CU_STREAM_NON_BLOCKING`) and two reusable page-locked
//!   host staging slots (`cuMemHostAlloc`), overlapping block `i+1`'s H2D copy with block `i`'s
//!   compute and synchronizing GPU-side via `CudaEvent` (`cuStreamWaitEvent`) before block `i+1`
//!   executes.
//! - When `window_size == 1`, `optimized_composition == true`, budget headroom does not cover the
//!   extra block / pinned staging, policy is [`PinnedPrefetchPolicy::Disabled`], or off-CUDA
//!   (CPU / Metal), the prefetcher stays inert with **zero** transfer streams, **zero** CUDA
//!   events, **zero** pinned host bytes, and **zero** extra device VRAM — falling back cleanly to
//!   1-block synchronous streaming.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::Device;

use crate::Result;

/// Number of ping-pong pinned host staging slots held while double-buffered prefetch is active.
pub const DOUBLE_BUFFER_SLOTS: usize = 2;

/// Initial size of a newly allocated pinned host staging slab (16 MiB).
pub const DEFAULT_INITIAL_SLAB_BYTES: usize = 16 * 1024 * 1024;

/// Geometric growth ceiling for individual pinned staging slabs (128 MiB). A single tensor larger
/// than this still receives an exact-sized slab unless `max_pinned_host_bytes` caps it.
pub const DEFAULT_MAX_SLAB_GROWTH_BYTES: usize = 128 * 1024 * 1024;

/// Byte alignment for staged tensor payloads inside a pinned slab (64-byte PCIe cacheline).
pub const PINNED_ALIGNMENT_BYTES: usize = 64;

static PINNED_PREFETCH_PROCESS_ENABLED: AtomicBool = AtomicBool::new(true);

/// Query the process-wide switch for async pinned block prefetch (defaults to `true`).
#[inline]
pub fn pinned_prefetch_enabled() -> bool {
    PINNED_PREFETCH_PROCESS_ENABLED.load(Ordering::Relaxed)
}

/// Set the process-wide switch for async pinned block prefetch, returning the previous value.
#[inline]
pub fn set_pinned_prefetch_enabled(enabled: bool) -> bool {
    PINNED_PREFETCH_PROCESS_ENABLED.swap(enabled, Ordering::Relaxed)
}

/// Caller-facing policy for E11 `equiv-speed-droppable` async H2D double-buffered block prefetch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PinnedPrefetchPolicy {
    /// Engage on CUDA when `window_size >= 2`, `block_count >= 2`, not in optimized composition,
    /// process switch permits it, and optional budgets cover +1 device block + pinned staging;
    /// fall back cleanly to synchronous streaming with zero extra bytes otherwise.
    #[default]
    Auto,
    /// Explicitly disable async prefetch (always synchronous streaming, 0 extra bytes).
    Disabled,
}

impl PinnedPrefetchPolicy {
    /// Stable lower-case label for telemetry records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Disabled => "disabled",
        }
    }

    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub const fn is_disabled(self) -> bool {
        matches!(self, Self::Disabled)
    }
}

/// Options governing [`PinnedBlockPrefetcher`] eligibility and pinned host staging limits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedPrefetchOptions {
    /// Explicit policy (`Auto` or `Disabled`).
    pub policy: PinnedPrefetchPolicy,
    /// When `true`, E11 optimized composition unconditionally excludes the droppable double-buffer
    /// rung so the 1-block-window optimized anchor stays synchronous with zero extra bytes.
    pub optimized_composition: bool,
    /// Optional per-block byte estimate used to check device headroom and pinned host budgets.
    pub max_block_bytes: Option<u64>,
    /// Optional remaining device VRAM headroom above the 1-block minimum.
    pub available_device_headroom_bytes: Option<u64>,
    /// Optional ceiling on total pinned host staging bytes across both ping-pong slots.
    pub max_pinned_host_bytes: Option<u64>,
}

impl PinnedPrefetchOptions {
    pub const fn auto() -> Self {
        Self {
            policy: PinnedPrefetchPolicy::Auto,
            optimized_composition: false,
            max_block_bytes: None,
            available_device_headroom_bytes: None,
            max_pinned_host_bytes: None,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            policy: PinnedPrefetchPolicy::Disabled,
            optimized_composition: false,
            max_block_bytes: None,
            available_device_headroom_bytes: None,
            max_pinned_host_bytes: None,
        }
    }

    /// Optimized-composition options (E11): excludes droppable prefetch with zero extra bytes.
    pub const fn optimized_composition() -> Self {
        Self {
            policy: PinnedPrefetchPolicy::Auto,
            optimized_composition: true,
            max_block_bytes: None,
            available_device_headroom_bytes: None,
            max_pinned_host_bytes: None,
        }
    }

    pub const fn with_policy(mut self, policy: PinnedPrefetchPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub const fn with_optimized_composition(mut self, optimized: bool) -> Self {
        self.optimized_composition = optimized;
        self
    }

    pub const fn with_max_block_bytes(mut self, bytes: u64) -> Self {
        self.max_block_bytes = Some(bytes);
        self
    }

    pub const fn with_available_device_headroom_bytes(mut self, bytes: u64) -> Self {
        self.available_device_headroom_bytes = Some(bytes);
        self
    }

    pub const fn with_max_pinned_host_bytes(mut self, bytes: u64) -> Self {
        self.max_pinned_host_bytes = Some(bytes);
        self
    }
}

thread_local! {
    static ACTIVE_PREFETCH_OPTIONS: RefCell<Vec<PinnedPrefetchOptions>> = const { RefCell::new(Vec::new()) };
}

struct PrefetchOptionsGuard;

impl Drop for PrefetchOptionsGuard {
    fn drop(&mut self) {
        ACTIVE_PREFETCH_OPTIONS.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

/// Run `body` with thread-scoped [`PinnedPrefetchOptions`] honored by
/// [`crate::block_stack::CandleBlockStack::run_streamed`] (e.g. enforcing E11 optimized
/// composition or disabling prefetch for A/B parity checks).
pub fn with_pinned_prefetch_options<R>(
    options: PinnedPrefetchOptions,
    body: impl FnOnce() -> R,
) -> R {
    ACTIVE_PREFETCH_OPTIONS.with(|stack| stack.borrow_mut().push(options));
    let _guard = PrefetchOptionsGuard;
    body()
}

/// Currently active thread-scoped [`PinnedPrefetchOptions`], defaulting to
/// [`PinnedPrefetchOptions::auto`].
pub fn active_pinned_prefetch_options() -> PinnedPrefetchOptions {
    ACTIVE_PREFETCH_OPTIONS.with(|stack| stack.borrow().last().copied().unwrap_or_default())
}

/// Structured reason why async double-buffered block prefetch was skipped (with 0 extra bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PinnedPrefetchSkipReason {
    /// Explicit caller opt-out (`PinnedPrefetchPolicy::Disabled`).
    ExplicitlyDisabled,
    /// Process-level prefetch switch (`set_pinned_prefetch_enabled(false)`) is off.
    ProcessSwitchDisabled,
    /// E11 optimized composition excludes droppable speed rungs (zero double-buffer overhead).
    OptimizedComposition,
    /// Window size is 1 (1-block-window budget covers only 1 block on device at a time).
    SingleBlockWindow,
    /// Group contains fewer than 2 blocks (nothing to overlap).
    SingleBlockStack,
    /// Build lacks the `cuda` feature or runtime device is CPU / Metal.
    OffCuda,
    /// CUDA context has cudarc event tracking disabled, so cross-stream ops inside `load_block`
    /// cannot safely synchronize against the dedicated transfer stream.
    EventTrackingDisabled,
    /// Available device VRAM headroom does not cover the +1 prefetched block.
    InsufficientDeviceBudget {
        required_extra_bytes: u64,
        available_headroom_bytes: u64,
    },
    /// Pinned host memory ceiling does not cover 2 staging slots for one block.
    InsufficientHostPinnedBudget {
        required_pinned_bytes: u64,
        available_pinned_bytes: u64,
    },
}

impl PinnedPrefetchSkipReason {
    /// Stable lower-case label for telemetry and diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ExplicitlyDisabled => "explicitly_disabled",
            Self::ProcessSwitchDisabled => "process_switch_disabled",
            Self::OptimizedComposition => "optimized_composition",
            Self::SingleBlockWindow => "single_block_window",
            Self::SingleBlockStack => "single_block_stack",
            Self::OffCuda => "off_cuda",
            Self::EventTrackingDisabled => "event_tracking_disabled",
            Self::InsufficientDeviceBudget { .. } => "insufficient_device_budget",
            Self::InsufficientHostPinnedBudget { .. } => "insufficient_host_pinned_budget",
        }
    }
}

/// Pure planning inputs for [`plan_pinned_prefetch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedPrefetchPlanInput {
    pub policy: PinnedPrefetchPolicy,
    pub process_switch_enabled: bool,
    pub is_cuda: bool,
    pub cuda_event_tracking: bool,
    pub optimized_composition: bool,
    pub window_size: usize,
    pub block_count: usize,
    pub max_block_bytes: Option<u64>,
    pub available_device_headroom_bytes: Option<u64>,
    pub max_pinned_host_bytes: Option<u64>,
}

impl PinnedPrefetchPlanInput {
    /// Derive planning inputs for a [`crate::block_stack::CandleBlockStack`] traversal on `device`.
    pub fn for_block_stack(
        device: &Device,
        options: &PinnedPrefetchOptions,
        window_size: usize,
        block_count: usize,
    ) -> Self {
        #[cfg(feature = "cuda")]
        let (is_cuda, cuda_event_tracking) = match device {
            Device::Cuda(cuda_dev) => (true, cuda_dev.is_event_tracking()),
            _ => (false, false),
        };
        #[cfg(not(feature = "cuda"))]
        let (is_cuda, cuda_event_tracking) = {
            let _ = device;
            (false, false)
        };
        Self {
            policy: options.policy,
            process_switch_enabled: pinned_prefetch_enabled(),
            is_cuda,
            cuda_event_tracking,
            optimized_composition: options.optimized_composition,
            window_size,
            block_count,
            max_block_bytes: options.max_block_bytes,
            available_device_headroom_bytes: options.available_device_headroom_bytes,
            max_pinned_host_bytes: options.max_pinned_host_bytes,
        }
    }
}

/// Resolved E11 eligibility & memory-charge plan for [`PinnedBlockPrefetcher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedPrefetchPlan {
    /// Whether double-buffered pinned H2D prefetch is engaged.
    pub enabled: bool,
    /// Structured skip reason when `!enabled`.
    pub skip_reason: Option<PinnedPrefetchSkipReason>,
    /// Extra concurrent device VRAM bytes charged by holding block `i+1` alongside block `i`
    /// (`0` whenever `!enabled`).
    pub extra_device_bytes: u64,
    /// Estimated pinned host staging bytes across both ping-pong slots (`0` whenever `!enabled`).
    pub pinned_host_bytes: u64,
    /// Number of active pinned staging slots (`2` when `enabled`, `0` when `!enabled`).
    pub slots: usize,
}

impl PinnedPrefetchPlan {
    const fn disabled(reason: PinnedPrefetchSkipReason) -> Self {
        Self {
            enabled: false,
            skip_reason: Some(reason),
            extra_device_bytes: 0,
            pinned_host_bytes: 0,
            slots: 0,
        }
    }

    /// Stable policy string recorded in execution telemetry.
    pub fn policy_label(&self) -> String {
        if self.enabled {
            "enabled:double_buffered_pinned_h2d".to_owned()
        } else {
            let reason = self
                .skip_reason
                .map(PinnedPrefetchSkipReason::label)
                .unwrap_or("disabled");
            format!("disabled:{reason}")
        }
    }
}

/// Pure E11 eligibility planner for async double-buffered pinned H2D block prefetch.
///
/// Guarantees **zero** extra device or host bytes whenever disabled, in optimized composition,
/// when `window_size < 2`, when `block_count < 2`, off-CUDA, or under tight device/host budgets.
pub fn plan_pinned_prefetch(input: &PinnedPrefetchPlanInput) -> PinnedPrefetchPlan {
    if input.policy.is_disabled() {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::ExplicitlyDisabled);
    }
    if !input.process_switch_enabled {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::ProcessSwitchDisabled);
    }
    if input.optimized_composition {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::OptimizedComposition);
    }
    if input.window_size < 2 {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::SingleBlockWindow);
    }
    if input.block_count < 2 {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::SingleBlockStack);
    }
    if !input.is_cuda {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::OffCuda);
    }
    if !input.cuda_event_tracking {
        return PinnedPrefetchPlan::disabled(PinnedPrefetchSkipReason::EventTrackingDisabled);
    }
    if let Some(available_device) = input.available_device_headroom_bytes {
        let required_extra = input.max_block_bytes.unwrap_or(1).max(1);
        if available_device < required_extra {
            return PinnedPrefetchPlan::disabled(
                PinnedPrefetchSkipReason::InsufficientDeviceBudget {
                    required_extra_bytes: required_extra,
                    available_headroom_bytes: available_device,
                },
            );
        }
    }
    let min_pinned_bytes = (DOUBLE_BUFFER_SLOTS * PINNED_ALIGNMENT_BYTES) as u64;
    if let Some(max_pinned) = input.max_pinned_host_bytes {
        let required_pinned = input.max_block_bytes.map_or(min_pinned_bytes, |b| {
            b.saturating_mul(DOUBLE_BUFFER_SLOTS as u64)
                .max(min_pinned_bytes)
        });
        if max_pinned < required_pinned {
            return PinnedPrefetchPlan::disabled(
                PinnedPrefetchSkipReason::InsufficientHostPinnedBudget {
                    required_pinned_bytes: required_pinned,
                    available_pinned_bytes: max_pinned,
                },
            );
        }
    }
    let extra_device_bytes = input.max_block_bytes.unwrap_or(0);
    let pinned_host_bytes = extra_device_bytes.saturating_mul(DOUBLE_BUFFER_SLOTS as u64);
    PinnedPrefetchPlan {
        enabled: true,
        skip_reason: None,
        extra_device_bytes,
        pinned_host_bytes,
        slots: DOUBLE_BUFFER_SLOTS,
    }
}

/// Observed counters from one [`PinnedBlockPrefetcher`] pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedPrefetchDiagnostics {
    /// Whether double-buffered async prefetch actually engaged.
    pub engaged: bool,
    /// Structured skip reason if `!engaged`.
    pub skip_reason: Option<PinnedPrefetchSkipReason>,
    /// Number of blocks loaded through the async prefetch seam.
    pub blocks_prefetched: u64,
    /// Number of GPU-side event waits issued on the compute stream before block compute.
    pub event_waits: u64,
    /// Total bytes copied into page-locked host staging slabs.
    pub pinned_bytes_staged: u64,
    /// Peak pinned host memory allocated across the ping-pong slots (`0` when disabled/off-CUDA).
    pub peak_pinned_host_bytes: u64,
    /// Number of H2D uploads that bypassed pinned staging (e.g. cap reached or host OOM).
    pub staging_bypasses: u64,
}

impl PinnedPrefetchDiagnostics {
    /// Stable policy string recorded in execution telemetry.
    pub fn policy_label(&self) -> String {
        if self.engaged {
            "enabled:double_buffered_pinned_h2d".to_owned()
        } else {
            let reason = self
                .skip_reason
                .map(PinnedPrefetchSkipReason::label)
                .unwrap_or("disabled");
            format!("disabled:{reason}")
        }
    }
}

/// Round `offset` up to the next multiple of power-of-two `align`.
#[cfg(any(feature = "cuda", test))]
#[inline]
pub(crate) fn align_up(offset: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    offset.checked_add(mask).map(|v| v & !mask)
}

/// Compute the byte capacity for a new pinned host staging slab, respecting geometric growth and
/// any optional per-slot byte cap. Returns `None` if `required_bytes` cannot fit within
/// `max_slot_bytes`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn compute_next_slab_capacity(
    required_bytes: usize,
    allocated_bytes: u64,
    last_slab_bytes: usize,
    max_slot_bytes: Option<u64>,
) -> Option<usize> {
    if required_bytes == 0 {
        return None;
    }
    let required_aligned = align_up(required_bytes, PINNED_ALIGNMENT_BYTES)?;
    let geometric = if last_slab_bytes == 0 {
        DEFAULT_INITIAL_SLAB_BYTES
    } else {
        last_slab_bytes
            .saturating_mul(2)
            .min(DEFAULT_MAX_SLAB_GROWTH_BYTES)
    };
    let mut cap = required_aligned.max(geometric);
    if let Some(limit) = max_slot_bytes {
        let remaining = limit.checked_sub(allocated_bytes)?;
        if (required_aligned as u64) > remaining {
            return None;
        }
        let remaining_usize = usize::try_from(remaining).unwrap_or(usize::MAX);
        cap = cap.min(remaining_usize).max(required_aligned);
    }
    Some(cap)
}

/// Abstract double-buffered block prefetch driver consumed by [`crate::block_stack::CandleBlockStack`].
///
/// Implemented by [`PinnedBlockPrefetcher`] for production CUDA execution and by deterministic
/// in-memory mock drivers in CPU unit tests so the exact production double-buffered loop is
/// exercised without requiring GPU hardware.
pub trait BlockPrefetchDriver {
    /// Opaque handle returned when a block is prefetched and passed back to [`Self::wait_ready`].
    type Token;

    /// Load/prefetch block `local_index` onto the transfer stream using `load`.
    fn prefetch_block<Block>(
        &mut self,
        local_index: usize,
        load: impl FnOnce() -> Result<Block>,
    ) -> Result<(Self::Token, Block)>;

    /// Ensure block `local_index`'s H2D transfers are visible to the compute stream before
    /// executing compute for that block (GPU-side `cuStreamWaitEvent` on CUDA).
    fn wait_ready(&mut self, token: &Self::Token, local_index: usize) -> Result<()>;

    /// Record completion of compute work using the block identified by `token` on the compute
    /// stream (GPU-side `cuEventRecord` on CUDA), immediately after block compute and observation
    /// finish and before submitting the next block's H2D prefetch.
    fn record_compute_done(&mut self, _token: &Self::Token) -> Result<()> {
        Ok(())
    }

    /// Order the transfer stream behind the recorded compute-done event (GPU-side
    /// `cuStreamWaitEvent` on CUDA) immediately before dropping `token`'s block, so async device
    /// frees queued on the transfer stream cannot reclaim weights still read by the compute stream.
    fn before_release_block(&mut self, _token: &Self::Token) -> Result<()> {
        Ok(())
    }

    /// Drain transfer-stream work on teardown before releasing staging buffers. When `poisoned` is
    /// `true`, suppresses GPU synchronization (`PIPE-15`).
    fn finish(&mut self, poisoned: bool) -> Result<()>;
}

/// A block loaded via [`PinnedBlockPrefetcher::prefetch_block`] paired with its staging slot token.
pub struct PrefetchedBlock<Block> {
    slot: usize,
    block: Block,
}

impl<Block> PrefetchedBlock<Block> {
    /// The staging slot index (`0` or `1`) backing this block's H2D transfer.
    pub const fn slot(&self) -> usize {
        self.slot
    }

    pub fn block(&self) -> &Block {
        &self.block
    }

    pub fn into_block(self) -> Block {
        self.block
    }
}

#[cfg(feature = "cuda")]
mod cuda_engine {
    use std::ffi::c_void;
    use std::sync::Arc;

    use candle_core::cuda::cudarc::driver::{sys, CudaContext, CudaEvent, CudaStream, DriverError};
    use candle_core::cuda::CudaH2dStagingSink;
    use candle_core::CudaDevice;

    use super::{
        align_up, compute_next_slab_capacity, DOUBLE_BUFFER_SLOTS, PINNED_ALIGNMENT_BYTES,
    };
    use crate::{CandleError, Result};

    fn driver_err(op: &str, err: DriverError) -> CandleError {
        CandleError::Msg(format!("pinned block prefetcher {op} failed: {err:?}"))
    }

    /// One page-locked host memory slab allocated via `cuMemHostAlloc` and freed via
    /// `cuMemFreeHost` on drop.
    struct PinnedSlab {
        ptr: *mut u8,
        capacity: usize,
        used: usize,
        context: Arc<CudaContext>,
    }

    // SAFETY: `CU_MEMHOSTALLOC_PORTABLE` pinned host allocations and `Arc<CudaContext>` are safe
    // to send across threads; `&mut self` governs all mutation of the backing memory.
    unsafe impl Send for PinnedSlab {}

    impl PinnedSlab {
        fn alloc(
            context: &Arc<CudaContext>,
            capacity: usize,
        ) -> std::result::Result<Self, DriverError> {
            context.bind_to_thread()?;
            let mut raw: *mut c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_WRITECOMBINED;
            // SAFETY: `raw` is a valid out-pointer; `capacity > 0` checked by caller; flags are
            // documented `cuMemHostAlloc` bitflags.
            unsafe { sys::cuMemHostAlloc(&mut raw, capacity, flags) }.result()?;
            if raw.is_null() {
                return Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY));
            }
            Ok(Self {
                ptr: raw.cast::<u8>(),
                capacity,
                used: 0,
                context: Arc::clone(context),
            })
        }
    }

    impl Drop for PinnedSlab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                let _ = self.context.bind_to_thread();
                // SAFETY: `self.ptr` was returned by `cuMemHostAlloc`, and `PinnedStagingSlot::drop`
                // synchronizes any in-flight H2D DMA reading from `self.slabs` before dropping them.
                let _ = unsafe { sys::cuMemFreeHost(self.ptr.cast::<c_void>()) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// One ping-pong pinned host staging slot. Uses a grow-only segmented slab arena so earlier
    /// tensors already in flight on `transfer_stream` are never invalidated when a larger block
    /// allocates an additional slab.
    struct PinnedStagingSlot {
        slabs: Vec<PinnedSlab>,
        active_slab: usize,
        h2d_done_event: CudaEvent,
        transfer_stream: Arc<CudaStream>,
        event_recorded: bool,
        dirty: bool,
        poisoned: bool,
        allocated_bytes: u64,
        max_slot_bytes: Option<u64>,
        bytes_staged: u64,
        bypasses: u64,
    }

    impl PinnedStagingSlot {
        fn new(
            context: &Arc<CudaContext>,
            transfer_stream: Arc<CudaStream>,
            max_slot_bytes: Option<u64>,
        ) -> Result<Self> {
            let h2d_done_event = context
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(|e| driver_err("cuEventCreate", e))?;
            Ok(Self {
                slabs: Vec::new(),
                active_slab: 0,
                h2d_done_event,
                transfer_stream,
                event_recorded: false,
                dirty: false,
                poisoned: false,
                allocated_bytes: 0,
                max_slot_bytes,
                bytes_staged: 0,
                bypasses: 0,
            })
        }

        /// Wait for any prior DMA reading from this slot to complete, then rewind all slabs for
        /// zero-syscall reuse on the next block.
        fn prepare_for_reuse(&mut self) -> Result<()> {
            if self.event_recorded {
                self.h2d_done_event
                    .synchronize()
                    .map_err(|e| driver_err("cuEventSynchronize(slot_reuse)", e))?;
            } else if self.dirty {
                self.transfer_stream
                    .synchronize()
                    .map_err(|e| driver_err("cuStreamSynchronize(slot_reuse)", e))?;
            }
            self.event_recorded = false;
            self.dirty = false;
            self.active_slab = 0;
            for slab in &mut self.slabs {
                slab.used = 0;
            }
            Ok(())
        }

        fn stage_bytes(
            &mut self,
            src: &[u8],
        ) -> std::result::Result<Option<*const c_void>, DriverError> {
            if src.is_empty() {
                return Ok(None);
            }
            // Fast path: bump-allocate inside an existing slab from `active_slab` onward.
            for (rel_idx, slab) in self.slabs[self.active_slab..].iter_mut().enumerate() {
                if let Some(aligned) = align_up(slab.used, PINNED_ALIGNMENT_BYTES) {
                    if let Some(end) = aligned.checked_add(src.len()) {
                        if end <= slab.capacity {
                            // SAFETY: `aligned + src.len() <= slab.capacity` and `slab.ptr` is
                            // exclusively owned until `prepare_for_reuse` / `Drop` syncs DMA.
                            let dst = unsafe { slab.ptr.add(aligned) };
                            unsafe {
                                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
                            }
                            slab.used = end;
                            self.active_slab += rel_idx;
                            self.dirty = true;
                            self.bytes_staged = self.bytes_staged.saturating_add(src.len() as u64);
                            return Ok(Some(dst.cast::<c_void>()));
                        }
                    }
                }
            }

            // Slow path: append a new pinned slab without touching any in-flight slabs.
            let last_slab_bytes = self.slabs.last().map_or(0, |s| s.capacity);
            let Some(next_cap) = compute_next_slab_capacity(
                src.len(),
                self.allocated_bytes,
                last_slab_bytes,
                self.max_slot_bytes,
            ) else {
                self.bypasses = self.bypasses.saturating_add(1);
                return Ok(None);
            };

            let mut slab = match PinnedSlab::alloc(self.transfer_stream.context(), next_cap) {
                Ok(slab) => slab,
                Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => {
                    // Graceful fallback: never OOM a render on droppable pinned host staging.
                    self.bypasses = self.bypasses.saturating_add(1);
                    return Ok(None);
                }
                Err(err) => return Err(err),
            };
            // SAFETY: `src.len() <= next_cap == slab.capacity`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), slab.ptr, src.len());
            }
            slab.used = src.len();
            let ptr = slab.ptr.cast::<c_void>();
            self.allocated_bytes = self.allocated_bytes.saturating_add(slab.capacity as u64);
            self.slabs.push(slab);
            self.active_slab = self.slabs.len() - 1;
            self.dirty = true;
            self.bytes_staged = self.bytes_staged.saturating_add(src.len() as u64);
            Ok(Some(ptr))
        }

        fn record_ready(&mut self) -> Result<()> {
            self.h2d_done_event
                .record(&self.transfer_stream)
                .map_err(|e| driver_err("cuEventRecord(h2d_done)", e))?;
            self.event_recorded = true;
            Ok(())
        }

        fn wait_compute_ready(&self, compute_stream: &CudaStream) -> Result<()> {
            if self.event_recorded {
                compute_stream
                    .wait(&self.h2d_done_event)
                    .map_err(|e| driver_err("cuStreamWaitEvent(compute_wait_h2d)", e))?;
            }
            Ok(())
        }
    }

    impl Drop for PinnedStagingSlot {
        fn drop(&mut self) {
            if self.poisoned {
                // PIPE-15: never issue CUDA driver calls (`cuCtxSetCurrent` / `cuMemFreeHost`) on
                // a poisoned context, and never unmap pinned host pages while unsynchronized DMA
                // may still be reading them; intentionally leak the slabs until process exit.
                for slab in &mut self.slabs {
                    slab.ptr = std::ptr::null_mut();
                }
                self.slabs.clear();
                return;
            }
            if self.event_recorded {
                let _ = self.h2d_done_event.synchronize();
            } else if self.dirty {
                let _ = self.transfer_stream.synchronize();
            }
            // Free every pinned slab explicitly while `h2d_done_event` and `transfer_stream` are
            // still alive and quiesced.
            self.slabs.clear();
        }
    }

    struct SlotSink<'a> {
        slot: &'a mut PinnedStagingSlot,
    }

    impl CudaH2dStagingSink for SlotSink<'_> {
        fn transfer_stream(&self) -> &Arc<CudaStream> {
            &self.slot.transfer_stream
        }

        fn stage_bytes(
            &mut self,
            src: &[u8],
        ) -> std::result::Result<Option<*const c_void>, DriverError> {
            self.slot.stage_bytes(src)
        }
    }

    /// Real CUDA double-buffered pinned H2D engine owning one non-blocking transfer stream, one
    /// compute-done ordering event, and two ping-pong [`PinnedStagingSlot`]s.
    pub(super) struct CudaPrefetchEngine {
        cuda_device: CudaDevice,
        compute_stream: Arc<CudaStream>,
        transfer_stream: Arc<CudaStream>,
        compute_done_event: CudaEvent,
        compute_done_recorded: bool,
        slots: [PinnedStagingSlot; DOUBLE_BUFFER_SLOTS],
        next_slot: usize,
    }

    impl CudaPrefetchEngine {
        pub(super) fn new(
            cuda_device: &CudaDevice,
            max_pinned_host_bytes: Option<u64>,
        ) -> Result<Self> {
            let compute_stream = cuda_device.cuda_stream();
            let context = compute_stream.context();
            let transfer_stream = context
                .new_stream()
                .map_err(|e| driver_err("cuStreamCreate(transfer_stream)", e))?;
            let compute_done_event = context
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(|e| driver_err("cuEventCreate(compute_done)", e))?;
            let per_slot_cap = max_pinned_host_bytes.map(|cap| cap / (DOUBLE_BUFFER_SLOTS as u64));
            let slot0 =
                PinnedStagingSlot::new(context, Arc::clone(&transfer_stream), per_slot_cap)?;
            let slot1 =
                PinnedStagingSlot::new(context, Arc::clone(&transfer_stream), per_slot_cap)?;
            Ok(Self {
                cuda_device: cuda_device.clone(),
                compute_stream,
                transfer_stream,
                compute_done_event,
                compute_done_recorded: false,
                slots: [slot0, slot1],
                next_slot: 0,
            })
        }

        pub(super) fn prefetch_block<Block>(
            &mut self,
            load: impl FnOnce() -> Result<Block>,
        ) -> Result<(usize, Block)> {
            let slot_idx = self.next_slot;
            self.next_slot = (self.next_slot + 1) % DOUBLE_BUFFER_SLOTS;

            let slot = &mut self.slots[slot_idx];
            slot.prepare_for_reuse()?;

            let outcome = {
                let mut sink = SlotSink { slot };
                self.cuda_device.with_async_h2d_staging(&mut sink, load)
            };

            match outcome {
                Ok(block) => {
                    self.slots[slot_idx].record_ready()?;
                    Ok((slot_idx, block))
                }
                Err(err) => {
                    // Record an event if any partial tensors were staged before the error so
                    // reuse/drop never frees a slab while DMA is still reading it.
                    if self.slots[slot_idx].dirty {
                        let _ = self.slots[slot_idx].record_ready();
                    }
                    Err(err)
                }
            }
        }

        pub(super) fn wait_slot_ready(&self, slot_idx: usize) -> Result<()> {
            self.slots[slot_idx].wait_compute_ready(&self.compute_stream)
        }

        pub(super) fn record_compute_done(&mut self) -> Result<()> {
            self.compute_done_event
                .record(&self.compute_stream)
                .map_err(|e| driver_err("cuEventRecord(compute_done)", e))?;
            self.compute_done_recorded = true;
            Ok(())
        }

        pub(super) fn before_release_block(&mut self) -> Result<()> {
            if self.compute_done_recorded {
                self.transfer_stream
                    .wait(&self.compute_done_event)
                    .map_err(|e| driver_err("cuStreamWaitEvent(transfer_wait_compute)", e))?;
                self.compute_done_recorded = false;
            }
            Ok(())
        }

        pub(super) fn finish(&mut self, poisoned: bool) -> Result<()> {
            if poisoned {
                for slot in &mut self.slots {
                    slot.poisoned = true;
                }
                self.compute_done_recorded = false;
                return Ok(());
            }
            self.transfer_stream
                .synchronize()
                .map_err(|e| driver_err("cuStreamSynchronize(teardown)", e))?;
            self.compute_done_recorded = false;
            for slot in &mut self.slots {
                slot.event_recorded = false;
                slot.dirty = false;
            }
            Ok(())
        }

        pub(super) fn totals(&self) -> (u64, u64, u64) {
            let staged = self.slots.iter().map(|s| s.bytes_staged).sum();
            let allocated = self.slots.iter().map(|s| s.allocated_bytes).sum();
            let bypasses = self.slots.iter().map(|s| s.bypasses).sum();
            (staged, allocated, bypasses)
        }
    }
}

enum PrefetchBackend {
    Sync,
    #[cfg(feature = "cuda")]
    Cuda(Box<cuda_engine::CudaPrefetchEngine>),
}

/// Shared E11 `equiv-speed-droppable` async H2D double-buffered block prefetcher (`OPT-15`,
/// `SW-7442`).
///
/// On CUDA when [`plan_pinned_prefetch`] enables double-buffering (`window_size >= 2`,
/// `block_count >= 2`, not optimized composition, budgets satisfied), holds a dedicated
/// non-blocking transfer stream and two reusable pinned host staging slots. Otherwise allocates
/// zero CUDA streams, zero events, and zero pinned host bytes.
pub struct PinnedBlockPrefetcher {
    plan: PinnedPrefetchPlan,
    backend: PrefetchBackend,
    blocks_prefetched: u64,
    event_waits: u64,
}

impl PinnedBlockPrefetcher {
    /// Construct a prefetcher for one streamed block-group traversal.
    ///
    /// Allocates CUDA transfer resources **only** when [`plan_pinned_prefetch`] enables the
    /// droppable rung; all fallback paths (`window_size == 1`, optimized composition, off-CUDA,
    /// disabled, tight budget) allocate zero streams, zero events, and zero pinned memory.
    pub fn new(
        device: &Device,
        options: &PinnedPrefetchOptions,
        window_size: usize,
        block_count: usize,
    ) -> Result<Self> {
        let input =
            PinnedPrefetchPlanInput::for_block_stack(device, options, window_size, block_count);
        let plan = plan_pinned_prefetch(&input);

        #[cfg(feature = "cuda")]
        let backend = if plan.enabled {
            if let Device::Cuda(cuda_dev) = device {
                PrefetchBackend::Cuda(Box::new(cuda_engine::CudaPrefetchEngine::new(
                    cuda_dev,
                    options.max_pinned_host_bytes,
                )?))
            } else {
                PrefetchBackend::Sync
            }
        } else {
            PrefetchBackend::Sync
        };

        #[cfg(not(feature = "cuda"))]
        let backend = PrefetchBackend::Sync;

        Ok(Self {
            plan,
            backend,
            blocks_prefetched: 0,
            event_waits: 0,
        })
    }

    /// `true` when real double-buffered CUDA async H2D prefetch is active.
    pub fn is_active(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self.backend, PrefetchBackend::Cuda(_))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Resolved E11 plan for this prefetcher.
    pub const fn plan(&self) -> &PinnedPrefetchPlan {
        &self.plan
    }

    /// Snapshot observed prefetch diagnostics.
    pub fn diagnostics(&self) -> PinnedPrefetchDiagnostics {
        #[cfg(feature = "cuda")]
        let (pinned_bytes_staged, peak_pinned_host_bytes, staging_bypasses) = match &self.backend {
            PrefetchBackend::Cuda(engine) => engine.totals(),
            PrefetchBackend::Sync => (0, 0, 0),
        };
        #[cfg(not(feature = "cuda"))]
        let (pinned_bytes_staged, peak_pinned_host_bytes, staging_bypasses) = (0, 0, 0);

        PinnedPrefetchDiagnostics {
            engaged: self.is_active(),
            skip_reason: self.plan.skip_reason,
            blocks_prefetched: self.blocks_prefetched,
            event_waits: self.event_waits,
            pinned_bytes_staged,
            peak_pinned_host_bytes,
            staging_bypasses,
        }
    }

    /// Prefetch one block using `load`. On CUDA with prefetch active, routes `load`'s H2D uploads
    /// through a pinned host staging slot onto the dedicated transfer stream and records a
    /// completion event. When inert, invokes `load` directly with zero overhead.
    pub fn prefetch_block<Block>(
        &mut self,
        load: impl FnOnce() -> Result<Block>,
    ) -> Result<PrefetchedBlock<Block>> {
        match &mut self.backend {
            PrefetchBackend::Sync => Ok(PrefetchedBlock {
                slot: 0,
                block: load()?,
            }),
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => {
                let (slot, block) = engine.prefetch_block(load)?;
                self.blocks_prefetched = self.blocks_prefetched.saturating_add(1);
                Ok(PrefetchedBlock { slot, block })
            }
        }
    }

    /// Ensure `block`'s H2D transfer is visible to the compute stream before running compute.
    pub fn wait_ready<Block>(&mut self, block: &PrefetchedBlock<Block>) -> Result<()> {
        match &self.backend {
            PrefetchBackend::Sync => {
                let _ = block;
                Ok(())
            }
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => {
                engine.wait_slot_ready(block.slot)?;
                self.event_waits = self.event_waits.saturating_add(1);
                Ok(())
            }
        }
    }

    /// Record completion of compute work for `block` on the compute stream (GPU-side
    /// `cuEventRecord` on CUDA) before submitting the next block's H2D prefetch.
    pub fn record_compute_done<Block>(&mut self, block: &PrefetchedBlock<Block>) -> Result<()> {
        let _ = block;
        match &mut self.backend {
            PrefetchBackend::Sync => Ok(()),
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => engine.record_compute_done(),
        }
    }

    /// Order the transfer stream behind the recorded compute-done event (GPU-side
    /// `cuStreamWaitEvent` on CUDA) immediately before dropping `block`.
    pub fn before_release_block<Block>(&mut self, block: &PrefetchedBlock<Block>) -> Result<()> {
        let _ = block;
        match &mut self.backend {
            PrefetchBackend::Sync => Ok(()),
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => engine.before_release_block(),
        }
    }

    /// Drain transfer-stream work on teardown. When `poisoned` is `true`, suppresses GPU sync
    /// (`PIPE-15`).
    pub fn finish(&mut self, poisoned: bool) -> Result<()> {
        match &mut self.backend {
            PrefetchBackend::Sync => {
                let _ = poisoned;
                Ok(())
            }
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => engine.finish(poisoned),
        }
    }
}

impl BlockPrefetchDriver for PinnedBlockPrefetcher {
    type Token = usize;

    fn prefetch_block<Block>(
        &mut self,
        _local_index: usize,
        load: impl FnOnce() -> Result<Block>,
    ) -> Result<(Self::Token, Block)> {
        let prefetched = PinnedBlockPrefetcher::prefetch_block(self, load)?;
        Ok((prefetched.slot, prefetched.block))
    }

    fn wait_ready(&mut self, token: &Self::Token, _local_index: usize) -> Result<()> {
        match &self.backend {
            PrefetchBackend::Sync => {
                let _ = token;
                Ok(())
            }
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => {
                engine.wait_slot_ready(*token)?;
                self.event_waits = self.event_waits.saturating_add(1);
                Ok(())
            }
        }
    }

    fn record_compute_done(&mut self, _token: &Self::Token) -> Result<()> {
        match &mut self.backend {
            PrefetchBackend::Sync => Ok(()),
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => engine.record_compute_done(),
        }
    }

    fn before_release_block(&mut self, _token: &Self::Token) -> Result<()> {
        match &mut self.backend {
            PrefetchBackend::Sync => Ok(()),
            #[cfg(feature = "cuda")]
            PrefetchBackend::Cuda(engine) => engine.before_release_block(),
        }
    }

    fn finish(&mut self, poisoned: bool) -> Result<()> {
        PinnedBlockPrefetcher::finish(self, poisoned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuda_base_input() -> PinnedPrefetchPlanInput {
        PinnedPrefetchPlanInput {
            policy: PinnedPrefetchPolicy::Auto,
            process_switch_enabled: true,
            is_cuda: true,
            cuda_event_tracking: true,
            optimized_composition: false,
            window_size: 2,
            block_count: 8,
            max_block_bytes: Some(512 * 1024 * 1024),
            available_device_headroom_bytes: Some(2 * 1024 * 1024 * 1024),
            max_pinned_host_bytes: Some(2 * 1024 * 1024 * 1024),
        }
    }

    #[test]
    fn planner_engages_on_cuda_when_budget_covers_two_blocks() {
        let input = cuda_base_input();
        let plan = plan_pinned_prefetch(&input);
        assert!(plan.enabled);
        assert_eq!(plan.skip_reason, None);
        assert_eq!(plan.slots, DOUBLE_BUFFER_SLOTS);
        assert_eq!(plan.extra_device_bytes, 512 * 1024 * 1024);
        assert_eq!(plan.pinned_host_bytes, 1024 * 1024 * 1024);
        assert_eq!(plan.policy_label(), "enabled:double_buffered_pinned_h2d");
    }

    #[test]
    fn planner_excludes_optimized_composition_with_zero_extra_bytes() {
        let mut input = cuda_base_input();
        input.optimized_composition = true;
        let plan = plan_pinned_prefetch(&input);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::OptimizedComposition)
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);
        assert_eq!(plan.slots, 0);
        assert_eq!(plan.policy_label(), "disabled:optimized_composition");
    }

    #[test]
    fn planner_falls_back_to_sync_on_single_block_window_with_zero_overhead() {
        let mut input = cuda_base_input();
        input.window_size = 1;
        let plan = plan_pinned_prefetch(&input);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::SingleBlockWindow)
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);
        assert_eq!(plan.slots, 0);
    }

    #[test]
    fn planner_respects_all_e11_skip_reasons_with_zero_bytes() {
        // Explicit disable
        let mut disabled = cuda_base_input();
        disabled.policy = PinnedPrefetchPolicy::Disabled;
        let plan = plan_pinned_prefetch(&disabled);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::ExplicitlyDisabled)
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);

        // Process switch disabled
        let mut sw = cuda_base_input();
        sw.process_switch_enabled = false;
        let plan = plan_pinned_prefetch(&sw);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::ProcessSwitchDisabled)
        );
        assert_eq!(plan.extra_device_bytes, 0);

        // Single-block stack
        let mut one_block = cuda_base_input();
        one_block.block_count = 1;
        let plan = plan_pinned_prefetch(&one_block);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::SingleBlockStack)
        );
        assert_eq!(plan.extra_device_bytes, 0);

        // Off-CUDA
        let mut off_cuda = cuda_base_input();
        off_cuda.is_cuda = false;
        let plan = plan_pinned_prefetch(&off_cuda);
        assert!(!plan.enabled);
        assert_eq!(plan.skip_reason, Some(PinnedPrefetchSkipReason::OffCuda));
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);

        // CUDA event tracking disabled
        let mut no_tracking = cuda_base_input();
        no_tracking.cuda_event_tracking = false;
        let plan = plan_pinned_prefetch(&no_tracking);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::EventTrackingDisabled)
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);
        assert_eq!(plan.policy_label(), "disabled:event_tracking_disabled");

        // Tight device VRAM headroom
        let mut tight_vram = cuda_base_input();
        tight_vram.available_device_headroom_bytes = Some(256 * 1024 * 1024);
        let plan = plan_pinned_prefetch(&tight_vram);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::InsufficientDeviceBudget {
                required_extra_bytes: 512 * 1024 * 1024,
                available_headroom_bytes: 256 * 1024 * 1024,
            })
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);

        // Tight pinned host memory cap
        let mut tight_host = cuda_base_input();
        tight_host.max_pinned_host_bytes = Some(768 * 1024 * 1024);
        let plan = plan_pinned_prefetch(&tight_host);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::InsufficientHostPinnedBudget {
                required_pinned_bytes: 1024 * 1024 * 1024,
                available_pinned_bytes: 768 * 1024 * 1024,
            })
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);
    }

    #[test]
    fn planner_rejects_zero_device_headroom_and_sub_minimum_pinned_cap_without_max_block_bytes() {
        let min_pinned = (DOUBLE_BUFFER_SLOTS * PINNED_ALIGNMENT_BYTES) as u64;

        // Zero device headroom rejected even when `max_block_bytes` is `None`.
        let mut zero_vram = cuda_base_input();
        zero_vram.max_block_bytes = None;
        zero_vram.available_device_headroom_bytes = Some(0);
        zero_vram.max_pinned_host_bytes = None;
        let plan = plan_pinned_prefetch(&zero_vram);
        assert!(!plan.enabled);
        assert_eq!(
            plan.skip_reason,
            Some(PinnedPrefetchSkipReason::InsufficientDeviceBudget {
                required_extra_bytes: 1,
                available_headroom_bytes: 0,
            })
        );
        assert_eq!(plan.extra_device_bytes, 0);
        assert_eq!(plan.pinned_host_bytes, 0);
        assert_eq!(plan.slots, 0);

        // Non-zero device headroom passes when `max_block_bytes` is `None`.
        let mut nonzero_vram = zero_vram;
        nonzero_vram.available_device_headroom_bytes = Some(1);
        assert!(plan_pinned_prefetch(&nonzero_vram).enabled);

        // Pinned host cap below `DOUBLE_BUFFER_SLOTS * PINNED_ALIGNMENT_BYTES` rejected even when
        // `max_block_bytes` is `None`.
        for cap in [0u64, min_pinned - 1] {
            let mut small_pinned = cuda_base_input();
            small_pinned.max_block_bytes = None;
            small_pinned.available_device_headroom_bytes = None;
            small_pinned.max_pinned_host_bytes = Some(cap);
            let plan = plan_pinned_prefetch(&small_pinned);
            assert!(!plan.enabled);
            assert_eq!(
                plan.skip_reason,
                Some(PinnedPrefetchSkipReason::InsufficientHostPinnedBudget {
                    required_pinned_bytes: min_pinned,
                    available_pinned_bytes: cap,
                })
            );
            assert_eq!(plan.extra_device_bytes, 0);
            assert_eq!(plan.pinned_host_bytes, 0);
            assert_eq!(plan.slots, 0);
        }

        // Exact minimum pinned host cap passes when `max_block_bytes` is `None`.
        let mut exact_min_pinned = cuda_base_input();
        exact_min_pinned.max_block_bytes = None;
        exact_min_pinned.available_device_headroom_bytes = None;
        exact_min_pinned.max_pinned_host_bytes = Some(min_pinned);
        assert!(plan_pinned_prefetch(&exact_min_pinned).enabled);
    }

    #[test]
    fn cpu_prefetcher_falls_back_cleanly_with_zero_extra_bytes() {
        let mut prefetcher =
            PinnedBlockPrefetcher::new(&Device::Cpu, &PinnedPrefetchOptions::auto(), 2, 4).unwrap();
        assert!(!prefetcher.is_active());
        assert_eq!(
            prefetcher.plan().skip_reason,
            Some(PinnedPrefetchSkipReason::OffCuda)
        );
        let prefetched = prefetcher.prefetch_block(|| Ok(42usize)).unwrap();
        prefetcher.wait_ready(&prefetched).unwrap();
        prefetcher.record_compute_done(&prefetched).unwrap();
        prefetcher.before_release_block(&prefetched).unwrap();
        assert_eq!(*prefetched.block(), 42);
        assert_eq!(prefetched.into_block(), 42);
        prefetcher.finish(false).unwrap();

        let diag = prefetcher.diagnostics();
        assert!(!diag.engaged);
        assert_eq!(diag.peak_pinned_host_bytes, 0);
        assert_eq!(diag.pinned_bytes_staged, 0);
        assert_eq!(diag.blocks_prefetched, 0);
        assert_eq!(diag.policy_label(), "disabled:off_cuda");
    }

    #[test]
    fn scoped_options_nest_and_restore_on_panic() {
        assert_eq!(
            active_pinned_prefetch_options(),
            PinnedPrefetchOptions::auto()
        );
        let nested =
            with_pinned_prefetch_options(PinnedPrefetchOptions::optimized_composition(), || {
                assert!(active_pinned_prefetch_options().optimized_composition);
                with_pinned_prefetch_options(PinnedPrefetchOptions::disabled(), || {
                    assert!(active_pinned_prefetch_options().policy.is_disabled());
                    7usize
                })
            });
        assert_eq!(nested, 7);
        assert_eq!(
            active_pinned_prefetch_options(),
            PinnedPrefetchOptions::auto()
        );

        let panicked = std::panic::catch_unwind(|| {
            with_pinned_prefetch_options(PinnedPrefetchOptions::optimized_composition(), || {
                panic!("simulated unwind");
            })
        });
        assert!(panicked.is_err());
        assert_eq!(
            active_pinned_prefetch_options(),
            PinnedPrefetchOptions::auto()
        );
    }

    #[test]
    fn slab_alignment_and_growth_respect_caps() {
        assert_eq!(align_up(0, 64), Some(0));
        assert_eq!(align_up(1, 64), Some(64));
        assert_eq!(align_up(64, 64), Some(64));
        assert_eq!(align_up(65, 64), Some(128));

        // First slab grows to DEFAULT_INITIAL_SLAB_BYTES when uncapped.
        assert_eq!(
            compute_next_slab_capacity(1024, 0, 0, None),
            Some(DEFAULT_INITIAL_SLAB_BYTES)
        );
        // Second slab doubles up to DEFAULT_MAX_SLAB_GROWTH_BYTES.
        assert_eq!(
            compute_next_slab_capacity(
                1024,
                DEFAULT_INITIAL_SLAB_BYTES as u64,
                DEFAULT_INITIAL_SLAB_BYTES,
                None
            ),
            Some(DEFAULT_INITIAL_SLAB_BYTES * 2)
        );
        // Oversized single tensor gets aligned exact size.
        let huge = DEFAULT_MAX_SLAB_GROWTH_BYTES + 128;
        assert_eq!(compute_next_slab_capacity(huge, 0, 0, None), Some(huge));
        // Capped slot clamps growth to remaining budget and returns None if exceeded.
        assert_eq!(
            compute_next_slab_capacity(4096, 0, 0, Some(8192)),
            Some(8192)
        );
        assert_eq!(
            compute_next_slab_capacity(4096, 8192, 8192, Some(8192)),
            None
        );
    }
}
