//! The shared CUDA-graph runner (epic sc-24128, story sc-24134).
//!
//! **One** graph runner in `decode/`, written over the [`StepModel`] seam and a stable-address
//! [`DecodeCache`]: [`GraphRunner`] wraps any step model, captures one CUDA graph per distinct
//! step shape (the token count `M` — `1` for a decode step, `K + 1` for a speculative verify —
//! plus the logits scope and whether hidden states are wanted) and replays it at every later
//! step of that shape. Model files carry no graph logic. A captured step is replayable at a new
//! position only when every per-step position its kernels read is **device data** (staged by
//! [`DecodeCache::stage_positions`]) and its state lives at **stable addresses** (a static KV
//! cache, and — since sc-24131 — the per-token DeltaNet checkpoint ring, whose live state is a view
//! of a preallocated slot written in place). Since sc-24441 the production decoders meet it: a
//! static cache built with device positions ([`DevicePositions`](crate::primitives::DevicePositions),
//! the CUDA default) stages the step start, the RoPE positions and the DeltaNet ring slots on the
//! device, and the dense `CausalLm` / `Qwen35Model` steps read them there (the KV write, the
//! length-aware decode attention, the ring reads and writes). What still refuses by name before
//! any capture: a Mixture-of-Experts router that reads the host (`moe_router_host_read`), a
//! ring-less hybrid cache that replaces its DeltaNet state per step (`deltanet_state_unstable`), a
//! cache or model without device positions (`positions_host_scalar`).
//!
//! ## What a captured step is
//! Stream capture records every launch, memcpy and stream-ordered allocation the step issues
//! without executing them; the instantiated graph replays them as one launch. candle at
//! `1e6aa85e` allocates every temporary through cudarc 0.19's `CudaStream::alloc`, which is
//! `cuMemAllocAsync` on a device with memory-pool support (every Blackwell part), so the step's
//! temporaries become graph memory nodes — allocated and freed inside the graph — and the
//! runner needs no pre-planned workspace. The stream must be one candle created with
//! `Device::new_cuda_with_stream`: the legacy NULL stream `Device::new_cuda` uses cannot be
//! captured, and [`select_device`](crate::device::select_device) only builds the model's own
//! stream when this runner is switched on at load time (or `CANDLE_LLM_CUDA_STREAM=own`). The
//! step's outputs are copied into preallocated staging tensors inside the capture so nothing
//! the step allocated outlives it.
//!
//! ## Layout metadata: the parameter cache
//! Every candle CUDA op whose kernel takes a layout — `index_select` (the embedding lookup),
//! reductions, `where_cond`, comparisons, gathers / scatters, any unary / binary / copy op on a
//! **non-contiguous** operand (a transpose, a broadcast, a narrow that is then made contiguous)
//! — uploads its `[dims, strides]` from a transient host `Vec` with a pageable
//! `cuMemcpyHtoDAsync`. Inside a capture the driver records that as a memcpy node that re-reads
//! the host address on every launch — an address freed the moment the op returned — so a replay
//! would copy whatever the heap holds by then into the kernel's layout buffer (the sc-24134 POC
//! finding). The workspace's vendored candle-core carries upstream's parameter cache (#3564 +
//! #3598, `crates/media/candle-gen/vendor/candle-core/VENDORED.md`): while a
//! `CudaDevice::enable_cuda_graph_htod_cache` guard is alive, each distinct parameter vector is
//! uploaded once into a device buffer that is reused, and any host<->device copy the cache does
//! not cover **fails** during capture instead of recording a broken node. The runner holds the
//! guard over a shape's eager warm-up (which fills the cache — a step's layouts depend on its
//! shape, never its position) and over its capture step. It still takes a **census** of every
//! captured graph before instantiating it ([`GraphCensus`]) and refuses one with a host-sourced
//! memcpy node ([`REASON_HOST_UPLOAD_IN_CAPTURE`]); a copy the guard refused during capture is
//! named the same way ([`REASON_HOST_UPLOAD_IN_CAPTURE`] / [`REASON_HOST_READ_IN_CAPTURE`]).
//! Outside the guard candle's eager behaviour is unchanged.
//!
//! ## A shape without a graph of its own
//! A step up to three tokens shorter than a captured one first runs on the wider graph:
//! its last token is repeated, and what came of the repeats is dropped from the outputs and the cache.
//! After 32 such steps the shape gets its own graph, and at once where the cache cannot roll back to
//! a position inside a step (one that keeps a state per step, not per token). The guarantee for a padded step is that it equals
//! an eager step of the **wide** length, bit for bit, not one of its own length. In bf16 or quantized
//! arithmetic the two can differ in the last bits, so a token nearly tied with another can come out
//! differently, as it already can where `auto` varies its depth.
//!
//! ## Verification before trust
//! A graph is only ever used after two bit-exact self-checks, at the capture step and at the
//! first replay (a *new* position): each launches the graph, rolls the cache back, runs the eager
//! step at the same position and compares every logit (and hidden) element on the device. The
//! eager step comes last, so the cache holds its state and the caller gets its outputs. Any
//! difference — a stale scalar, a reallocated temporary, an unstable state address — throws
//! the graph away and names the reason. The reference path is never changed by the runner (E2).
//!
//! ## Fallback, never failure
//! Every refusal is a **named** reason on the per-thread [`GraphTally`], reported per request
//! through [`DecodeRecord::cuda_graphs`](crate::decode::DecodeRecord::cuda_graphs) as
//! `graph: … fallback=<reason>`: the switch is off, the build has no `cuda` feature or uses
//! `flash-attn`, the model is not on a CUDA device or is on the legacy stream, the device has
//! no stream-ordered allocator, the cache or the model declares itself uncapturable
//! ([`DecodeCache::graph_support`], then [`StepModel::graph_support`]), the step shape is not
//! captured, the staging failed, the census found a host upload / host read / an allocation
//! that outlives the graph, the driver invalidated the capture, instantiation or a launch
//! failed, or a self-check could not run or disagreed with eager. A refusal drops every graph
//! the runner holds; the step rolls the cache back and runs eager, and the request continues
//! on the same device. The one case that fails the step is a cache that cannot roll back to a
//! position it restored or checkpointed earlier in the same step (`rollback_unavailable`):
//! then neither the graph's state nor the eager one can be trusted.
//!
//! ## Switch and accounting
//! `CANDLE_LLM_CUDA_GRAPHS` (`1` / `on` / `true` / `yes` enable; unset, the device's row of the
//! defaults table: [`CUDA_GRAPHS_DEFAULT`] on CUDA, off on Metal and the CPU —
//! [`cuda_graphs_default_for`]) or [`set_cuda_graphs`] at runtime; a load's own `LoadSpec::cuda_graphs`
//! overrides both for that model — its load (the stream it lands on) and every generation on it
//! ([`cuda_graphs_scope`], sc-24139). Admission prices graph memory up front with
//! [`graph_workspace_admission_bytes`] (E6); [`GraphRunner::workspace`] reports what a runner
//! holds (telemetry). A destroyed graph's memory is trimmed back from the device's graph pool.
//!
//! Without the `cuda` feature the runner is a transparent pass-through that reports
//! [`REASON_CUDA_FEATURE_OFF`].

use std::cell::{Cell, RefCell};

use candle_core::Device;
#[cfg(feature = "cuda")]
use candle_core::Tensor;

use crate::decode::step::{
    LogitsScope, StepModel, StepOutput, StepRequest, StepTokens, TreeOutput, TreeVerify,
};
use crate::error::Result;
use crate::primitives::attention::AttnFormulation;
use crate::primitives::decode_cache::DecodeCache;
use crate::primitives::switch::{ProcessSwitch, SwitchGuard};

/// Environment switch: `1` / `on` / `true` / `yes` enable the graph runner; anything else leaves
/// it off, and unset — or blank, as `CANDLE_LLM_CUDA_STREAM` reads a blank value — leaves the
/// device's default ([`cuda_graphs_default_for`]).
pub const CUDA_GRAPHS_ENV: &str = "CANDLE_LLM_CUDA_GRAPHS";

/// Maximum token shortfall (`wider - actual`) for which [`GraphRunner`] pads a shorter verify
/// step onto an already-captured wider CUDA graph without triggering eager warm-up or capture.
pub(crate) const GRAPH_PAD_TOKENS: usize = 3;

/// Minimum lookup-cascade draft count that stays inside the active verify width's CUDA-graph pad
/// window (`[active_depth - GRAPH_PAD_TOKENS, active_depth]`), preventing cold un-paddable verify
/// graph captures when `graphs_enabled` is true (SW-7360).
pub(crate) fn lookup_cascade_min_drafts(active_depth: usize, graphs_enabled: bool) -> usize {
    if graphs_enabled {
        active_depth.saturating_sub(GRAPH_PAD_TOKENS).max(1)
    } else {
        1
    }
}

/// **The Candle CUDA-graph default** (epic sc-24432 E5): whether the runner captures when neither
/// [`CUDA_GRAPHS_ENV`], [`set_cuda_graphs`] nor a load's `LoadSpec::cuda_graphs` says otherwise —
/// read from the per-backend defaults table ([`core_llm::defaults::CANDLE_CUDA`]), where the
/// value and its justification live (on, measured by the sc-24446 campaign). It is the CUDA
/// device's default; Metal and the CPU take their own rows (off: no graph runner there).
pub const CUDA_GRAPHS_DEFAULT: bool = core_llm::defaults::CANDLE_CUDA.cuda_graphs;

/// Fallback reason: the switch is off.
pub const REASON_DISABLED: &str = "disabled";
/// Fallback reason: this build has no `cuda` feature, so no graph path exists.
pub const REASON_CUDA_FEATURE_OFF: &str = "cuda_feature_off";
/// Fallback reason: the model's device is not a CUDA device.
pub const REASON_NOT_CUDA: &str = "not_cuda";
/// Fallback reason: the device has no stream-ordered allocator (`cuMemAllocAsync`), so candle's
/// per-op temporaries would be plain `cuMemAlloc` calls, which capture refuses.
pub const REASON_NO_ASYNC_ALLOC: &str = "no_async_alloc";
/// Fallback reason: cudarc's per-slice event tracking is on (a second stream exists on the
/// context); its waits on events recorded before the capture would invalidate it.
pub const REASON_EVENT_TRACKING: &str = "event_tracking";
/// Fallback reason: the model runs on the legacy NULL stream (`Device::new_cuda`), which stream
/// capture does not support — the device was selected while the switch was off, or with
/// `CANDLE_LLM_CUDA_STREAM=legacy`.
pub const REASON_LEGACY_STREAM: &str = "legacy_stream";
/// Fallback reason: a `flash-attn` build. candle-flash-attn launches its kernels on stream 0,
/// which cannot be captured and does not order against the model's own stream, so such a build
/// keeps the legacy stream and never captures.
pub const REASON_FLASH_ATTN_STREAM: &str = "flash_attn_stream";
/// Fallback reason: the step shape is not capturable (empty, or more tokens than
/// [`GraphRunner::MAX_CAPTURED_TOKENS`] — a prefill is never captured).
pub const REASON_SHAPE: &str = "shape";
/// Fallback reason: the cache could not take a step of this length back
/// ([`DecodeCache::can_take_back`]), so the self-check cannot run.
pub const REASON_ROLLBACK_UNAVAILABLE: &str = "rollback_unavailable";
/// Fallback reason: the runner could not prepare or read back a graph step — allocating or
/// filling the staging tensors (tokens, positions), the cache's replay bookkeeping, or copying
/// the staged outputs out.
pub const REASON_STAGING_FAILED: &str = "staging_failed";
/// Fallback reason: a bit-exact self-check could not run (comparing the outputs failed).
pub const REASON_SELF_CHECK_FAILED: &str = "self_check_failed";
/// Why a request's record shows no runner step with the switch on: it decoded on a reference
/// path the runner does not wrap (it serves the step-seam engine only).
pub const REASON_REFERENCE_PATH: &str = "reference_path";
/// Fallback reason: the step issued a device->host transfer this crate counts (`note_host_sync`)
/// during capture — the data it read was never computed.
pub const REASON_SYNC_IN_CAPTURE: &str = "sync_in_capture";
/// Fallback reason: the captured graph holds a memcpy node whose source is host memory — a
/// pageable upload the step made (candle's per-op `[dims, strides]` upload, a `Tensor::from_vec`)
/// whose source address is freed before any replay.
pub const REASON_HOST_UPLOAD_IN_CAPTURE: &str = "host_upload_in_capture";
/// Fallback reason: the captured graph holds a memcpy node whose destination is host memory — a
/// device->host read the step made (a `to_vec`) into a buffer that no longer exists.
pub const REASON_HOST_READ_IN_CAPTURE: &str = "host_read_in_capture";
/// Fallback reason: the capture was invalidated by the driver (the error text is logged).
pub const REASON_CAPTURE_INVALIDATED: &str = "capture_invalidated";
/// Fallback reason: the step failed during capture with an ordinary error; it is re-run eager.
pub const REASON_STEP_FAILED_IN_CAPTURE: &str = "step_failed_in_capture";
/// Fallback reason: an allocation made during the capture is not freed inside the graph — the
/// step kept a fresh tensor (a replaced state) instead of writing in place, so a replay would
/// read a stale address and the graph could not be relaunched.
pub const REASON_ALLOCATION_ESCAPED_CAPTURE: &str = "allocation_escaped_capture";
/// Fallback reason: `cuGraphInstantiate` / upload failed (typically device memory).
pub const REASON_INSTANTIATE_FAILED: &str = "instantiate_failed";
/// Fallback reason: a graph launch failed.
pub const REASON_LAUNCH_FAILED: &str = "launch_failed";
/// Fallback reason: a replay's outputs differed from the eager step's at the same position.
pub const REASON_REPLAY_MISMATCH: &str = "replay_mismatch";
/// Fallback reason: the step's outputs are not a shape the staging tensors can hold.
pub const REASON_OUTPUT_SHAPE: &str = "output_shape";
/// Fallback reason: a tree verify step (feature SW-F328). Its ancestor-only mask, its row count
/// and its per-row branch states change with every tree's shape, so it is never captured: it runs
/// eager through the runner and is counted as such, while the run's linear verify and plain steps
/// keep their graphs.
pub const REASON_TREE_VERIFY: &str = "tree_verify";

fn env_value_enables(v: &str) -> bool {
    matches!(v, "1" | "on" | "true" | "yes")
}

/// The process CUDA-graph switch, on the crate's one switch implementation, [`ProcessSwitch`]. Its
/// unset state is per device ([`cuda_graphs_default_for`]), so it is read through
/// [`ProcessSwitch::explicit`].
static SWITCH: ProcessSwitch =
    ProcessSwitch::new_blank_unset(CUDA_GRAPHS_ENV, CUDA_GRAPHS_DEFAULT, env_value_enables);

thread_local! {
    /// The thread-scoped switch ([`cuda_graphs_scope`]); `None` defers to the process switch.
    static REQUEST_POLICY: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the graph runner may capture at all (the switch; a `cuda` build on a CUDA device is
/// still required for a graph to exist). A loaded model's own policy — `LoadSpec::cuda_graphs`,
/// scoped over its load and each of its generations by [`cuda_graphs_scope`] — wins over the
/// process switch ([`set_cuda_graphs`] / [`CUDA_GRAPHS_ENV`]).
pub fn cuda_graphs_enabled() -> bool {
    cuda_graphs_default_for(crate::device::selected_device_is_cuda())
}

/// [`cuda_graphs_enabled`] for a load on a CUDA device (`cuda`) or not, without opening one (a
/// load estimate knows no more): the thread's scoped policy, else what the process asked for
/// ([`set_cuda_graphs`], else [`CUDA_GRAPHS_ENV`]), else that device's row of the defaults table —
/// [`CUDA_GRAPHS_DEFAULT`] on CUDA, off on Metal and the CPU, where no graph runner exists — and
/// off on a CUDA build that can never capture: a `flash-attn` build or
/// `CANDLE_LLM_CUDA_STREAM=legacy` (both pin the legacy stream). A default left on there would
/// only price graph memory and name a refusal on every load.
pub fn cuda_graphs_default_for(cuda: bool) -> bool {
    if let Some(enabled) = REQUEST_POLICY.with(Cell::get) {
        return enabled;
    }
    SWITCH.explicit().unwrap_or_else(|| {
        unset_default(
            cuda,
            cfg!(feature = "flash-attn"),
            crate::device::stream_env_value(),
        )
    })
}

/// The switch's unset state for a `cuda` load in a build with (`flash_attn`) or without
/// candle-flash-attn, under the raw `CANDLE_LLM_CUDA_STREAM` value `stream_env`: the device's row
/// of the defaults table unless the load is pinned to the legacy stream, which no capture runs on.
fn unset_default(cuda: bool, flash_attn: bool, stream_env: Option<&str>) -> bool {
    let legacy = matches!(
        crate::device::CudaStreamKind::parse(stream_env),
        Ok(Some(crate::device::CudaStreamKind::Legacy))
    );
    !flash_attn
        && !legacy
        && crate::device::decode_backend_for(cuda)
            .defaults()
            .cuda_graphs
}

/// Override the switch for the process: `Some(true)` / `Some(false)` force it, `None` returns to
/// the environment's setting.
pub fn set_cuda_graphs(enabled: Option<bool>) {
    SWITCH.set(enabled);
}

/// Restores the calling thread's previous scoped switch when dropped. Returned by
/// [`cuda_graphs_scope`].
#[must_use = "the graph policy only applies while the scope is alive"]
pub struct CudaGraphsScope {
    previous: Option<bool>,
}

impl Drop for CudaGraphsScope {
    fn drop(&mut self) {
        REQUEST_POLICY.with(|p| p.set(self.previous));
    }
}

/// Apply a loaded model's graph policy (`LoadSpec::cuda_graphs`, sc-24139) on the current
/// thread until the returned scope drops: `Some(true)` / `Some(false)` force the switch on / off
/// for everything done on this thread meanwhile — the device selection at load, and per request
/// admission's workspace pricing, the choice to wrap the step model and the runner's own switch
/// check — and `None` keeps the process switch. A load and its decodes run on the calling thread
/// (the tallies are thread-local for the same reason), so work on another thread is unaffected.
pub fn cuda_graphs_scope(enabled: Option<bool>) -> CudaGraphsScope {
    let previous = REQUEST_POLICY.with(|p| p.replace(enabled));
    CudaGraphsScope { previous }
}

/// Holds the process-wide switch lock; restores the switch it found when dropped. Returned by
/// [`cuda_graphs_policy_guard`].
#[doc(hidden)]
pub type CudaGraphsPolicyGuard = SwitchGuard;

/// Test seam: take the process-wide switch lock, apply `enabled` (as [`set_cuda_graphs`]) and
/// hand back a guard that restores the previous switch when dropped. Every test that flips the
/// switch — or asserts a reason the switch could change — holds one.
#[doc(hidden)]
pub fn cuda_graphs_policy_guard(enabled: Option<bool>) -> CudaGraphsPolicyGuard {
    SWITCH.guard(enabled)
}

/// Unit-test seam (sc-24140 feature-end review): hold the lock [`cuda_graphs_policy_guard`]
/// takes — the one CUDA test lock — from now until the calling test thread exits, without
/// touching the switch. A stream capture is invalidated by concurrent legacy-stream work in the
/// same process, so every unit test that opens a CUDA device — through
/// [`select_device`](crate::device::select_device) or `crate::device::new_cuda_for_test`, which
/// both call this — is serialized with every test that captures (those hold the guard). The lock
/// is re-entrant on its thread, so a guard taken before or after still works; a thread that a test
/// spawns waits forever if it opens a CUDA device while the test holds the lock, unless it calls
/// [`share_cuda_test_lock`] first. Idempotent per thread.
#[cfg(test)]
pub(crate) fn hold_cuda_test_lock() {
    CUDA_TEST_LOCK.with_borrow_mut(|held| {
        held.get_or_insert_with(|| Some(SWITCH.hold()));
    });
}

/// Unit-test seam: let the calling thread open CUDA devices under the lock that the test which
/// spawned it holds. That test must hold it until this thread is done with its devices.
#[cfg(test)]
pub(crate) fn share_cuda_test_lock() {
    CUDA_TEST_LOCK.with_borrow_mut(|held| assert!(held.replace(None).is_none()));
}

#[cfg(test)]
thread_local! {
    /// This thread's hold of the CUDA test lock, or `Some(None)` under the hold of another thread.
    static CUDA_TEST_LOCK: std::cell::RefCell<Option<Option<crate::primitives::switch::SwitchLock>>> =
        const { std::cell::RefCell::new(None) };
}

/// Unit-test probe: the CUDA test lock ([`hold_cuda_test_lock`]) if no other thread holds it,
/// without waiting.
#[cfg(test)]
pub(crate) fn try_cuda_test_lock() -> Option<crate::primitives::switch::SwitchLock> {
    SWITCH.try_hold()
}

/// Per-thread counts of graph replays vs eager step executions (monotone; take deltas with
/// [`GraphTally::since`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphTally {
    /// Graph launches that ran a step: every replay, the first-replay self-check included.
    pub replayed: u64,
    /// Eager executions of a step through the runner: fallbacks, warm-ups, prefills, and each
    /// self-check's eager step.
    pub eager: u64,
    /// Graphs that passed both self-checks (at most one per step shape).
    pub captured: u64,
    /// The eager steps that happened although a graph was wanted.
    pub fallbacks: u64,
    /// Why the most recent of them did (`None` if there was none: the runner was never asked, or
    /// every eager step was a warm-up / self-check).
    pub fallback_reason: Option<&'static str>,
}

impl GraphTally {
    /// The counts accumulated since `start` (the reason is the latest one since then).
    pub fn since(&self, start: &GraphTally) -> GraphTally {
        GraphTally {
            replayed: self.replayed.wrapping_sub(start.replayed),
            eager: self.eager.wrapping_sub(start.eager),
            captured: self.captured.wrapping_sub(start.captured),
            fallbacks: self.fallbacks.wrapping_sub(start.fallbacks),
            fallback_reason: if self.fallbacks != start.fallbacks {
                self.fallback_reason
            } else {
                None
            },
        }
    }

    /// Whether a step with these counts ran eagerly on the way to a graph — a warm-up or a self-check —
    /// so its time is not what a later step of its shape takes.
    pub(crate) fn one_time_work(&self) -> bool {
        self.eager > self.fallbacks && !super::step_profile::profiling()
    }

    /// The graph path a request's steps took (E3, sc-24441), for
    /// [`DecodeReport::graph_path`](core_llm::DecodeReport::graph_path): `captured` when a
    /// captured, verified graph served at least one step (the rest — warm-up, self-checks,
    /// prefills — ran eager), `eager` when steps went through the runner but none replayed (the
    /// fallback reason says why), `none` when no step went through the runner.
    pub fn graph_path(&self) -> &'static str {
        match (self.replayed, self.eager) {
            (0, 0) => "none",
            (0, _) => "eager",
            _ => "captured",
        }
    }

    /// Which path served the steps: `graph` (only replays), `eager` (no replay), `mixed` (both),
    /// or `none` (no step ran through the runner).
    pub fn label(&self) -> &'static str {
        match (self.replayed, self.eager) {
            (0, 0) => "none",
            (_, 0) => "graph",
            (0, _) => "eager",
            _ => "mixed",
        }
    }

    /// The telemetry line: `graph: <label> replayed=<n> eager=<n> captured=<n>` plus
    /// ` fallback=<reason>` when an eager step was a fallback.
    pub fn describe(&self) -> String {
        let mut s = format!(
            "graph: {} replayed={} eager={} captured={}",
            self.label(),
            self.replayed,
            self.eager,
            self.captured
        );
        if let Some(reason) = self.fallback_reason {
            s.push_str(" fallback=");
            s.push_str(reason);
        }
        s
    }
}

thread_local! {
    static TALLY: Cell<GraphTally> = const {
        Cell::new(GraphTally {
            replayed: 0,
            eager: 0,
            captured: 0,
            fallbacks: 0,
            fallback_reason: None,
        })
    };
    static CAPTURING: Cell<bool> = const { Cell::new(false) };
}

/// This thread's graph tally so far.
pub fn graph_tally() -> GraphTally {
    TALLY.with(Cell::get)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn note_replayed() {
    TALLY.with(|t| {
        let mut v = t.get();
        v.replayed = v.replayed.wrapping_add(1);
        t.set(v);
    });
}

pub(crate) fn note_eager(reason: Option<&'static str>) {
    TALLY.with(|t| {
        let mut v = t.get();
        v.eager = v.eager.wrapping_add(1);
        if reason.is_some() {
            v.fallbacks = v.fallbacks.wrapping_add(1);
            v.fallback_reason = reason;
        }
        t.set(v);
    });
}

#[cfg(feature = "cuda")]
fn note_captured() {
    TALLY.with(|t| {
        let mut v = t.get();
        v.captured = v.captured.wrapping_add(1);
        t.set(v);
    });
}

/// Whether the current thread is inside a stream capture. A cache's
/// [`stage_positions`](DecodeCache::stage_positions) is a no-op while this is set — the runner
/// staged them before the capture began, and a host upload inside a capture is never replayable.
pub fn capturing() -> bool {
    CAPTURING.with(Cell::get)
}

#[cfg(feature = "cuda")]
struct CaptureFlag;

#[cfg(feature = "cuda")]
impl CaptureFlag {
    fn set() -> Self {
        CAPTURING.with(|c| c.set(true));
        CaptureFlag
    }
}

#[cfg(feature = "cuda")]
impl Drop for CaptureFlag {
    fn drop(&mut self) {
        CAPTURING.with(|c| c.set(false));
    }
}

/// The device memory a runner holds for its graphs (telemetry; admission prices graph memory
/// with [`graph_workspace_admission_bytes`], E6): the staging tensors it allocated and the growth
/// of the device's graph-memory reservation across its captures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphWorkspace {
    /// Bytes of the preallocated input / output staging tensors, every captured shape.
    pub staging_bytes: usize,
    /// How much the device's graph-memory reservation (`CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT`)
    /// grew across this runner's captures. The pool is device-wide and a graph reuses what is
    /// already reserved, so this is an **approximation**: it under-reports (down to `0`) when
    /// another live graph's reservation already covers the step, and it includes whatever
    /// another thread reserved during the capture. Destroyed graphs are trimmed from the pool
    /// (`cuDeviceGraphMemTrim`), so a runner that drops its graphs gives the reservation back.
    pub graph_reserved_bytes: usize,
}

impl GraphWorkspace {
    /// `staging_bytes + graph_reserved_bytes` (saturating).
    pub fn total_bytes(&self) -> usize {
        self.staging_bytes.saturating_add(self.graph_reserved_bytes)
    }
}

/// Bytes admission charges for the CUDA graphs one request may hold (E6, story sc-24134), on the
/// same basis the request estimator prices a step (`core_llm::estimate_chunked_request_bytes`).
///
/// A graph's memory nodes are served from a device-wide graph pool the driver keeps reserved while
/// the graph lives, *beside* the stream-ordered pool the eager step uses, so each captured shape
/// costs its own copy of one step's working set: the projections, MLP intermediates and residuals
/// (`M · (3·intermediate + 8·hidden + vocab)`), the attention scores / weights over every position
/// the request can reach (`3 · M · query_heads · total_positions`), plus the runner's staging
/// tensors (ids, all-position logits, hidden rows). On the device-positions path (sc-24441) a
/// step's attention is the length-aware decode attention, whose partial-softmax workspace is sized
/// to the cache capacity — `(head_dim + 2)` f32 per query head and key chunk
/// ([`candle_quant_kernels::decode_attention_workspace_bytes`]) — so that is priced per token-row
/// too. (The vendored candle's parameter cache the captures fill is **not** a request's: it
/// outlives every request and the model itself, so a load prices it once —
/// [`graph_param_cache_load_bytes`].) The speculative engine can present
/// `max_step_tokens` token counts (`1 ..= K + 1`: the verify and every replay length) in two logits
/// scopes each, so every one is priced. A request whose steps ask for hidden rows (MTP) keeps
/// asking for them while `auto` runs it without drafts (SW-7386), so it presents no other shape.
/// `None` on overflow (the caller fails closed).
pub fn graph_workspace_admission_bytes(
    geometry: &core_llm::LlmMemoryGeometry,
    total_positions: u64,
    max_step_tokens: u32,
) -> Option<u64> {
    graph_workspace_admission_bytes_with_hidden_row(
        geometry,
        total_positions,
        max_step_tokens,
        geometry.hidden_size,
    )
}

/// [`graph_workspace_admission_bytes`] for steps whose staged hidden output is `hidden_row`
/// elements per token instead of `hidden_size`: a block draft's verify steps stage the outputs of
/// its tapped layers, `layers × hidden` per row (SW-7197). `None` on overflow.
pub fn graph_workspace_admission_bytes_with_hidden_row(
    geometry: &core_llm::LlmMemoryGeometry,
    total_positions: u64,
    max_step_tokens: u32,
    hidden_row: u64,
) -> Option<u64> {
    // Σ_{M=1}^{N} M = N (N + 1) / 2 token-rows, in two scopes.
    let n = u64::from(max_step_tokens);
    let rows = n.checked_mul(n.checked_add(1)?)? / 2;
    graph_token_row_bytes(geometry, total_positions, hidden_row)?
        .checked_mul(rows)?
        .checked_mul(2)
}

/// Bytes admission charges for the bucketed tree-verify CUDA graphs (`TREE_GRAPH_BUCKETS = [8, 16]`,
/// i.e. `9 + 17 = 26` token-rows across both buckets when `tree_rows > 8`, or `9` rows when
/// `tree_rows <= 8`). Returns `Some(0)` when `tree_rows == 0` and `None` on overflow (`SW-7354`).
pub fn graph_workspace_tree_admission_bytes(
    geometry: &core_llm::LlmMemoryGeometry,
    total_positions: u64,
    hidden_row: u64,
    tree_rows: usize,
) -> Option<u64> {
    if tree_rows == 0 {
        return Some(0);
    }
    let max_rows = tree_rows.min(core_llm::MAX_TREE_ROWS as usize);
    let mut rows = 0u64;
    for &bucket in &crate::models::qwen35::TREE_GRAPH_BUCKETS {
        let padded = u64::try_from(bucket + 1).ok()?;
        rows = rows.checked_add(padded)?;
        if max_rows <= bucket {
            break;
        }
    }
    graph_token_row_bytes(geometry, total_positions, hidden_row)?.checked_mul(rows)
}

/// One captured token-row's working set (see [`graph_workspace_admission_bytes`]), its staged
/// hidden row `hidden_row` elements wide.
fn graph_token_row_bytes(
    geometry: &core_llm::LlmMemoryGeometry,
    total_positions: u64,
    hidden_row: u64,
) -> Option<u64> {
    let e = geometry.element_bytes;
    let chunk = candle_quant_kernels::DECODE_ATTN_CHUNK as u64;
    let decode_attention = geometry
        .query_heads
        .checked_mul(total_positions.div_ceil(chunk))?
        .checked_mul(geometry.head_dim.checked_add(2)?)?
        .checked_mul(4)?;
    let per_token = geometry
        .intermediate_size
        .checked_mul(3)?
        .checked_add(geometry.hidden_size.checked_mul(8)?)?
        .checked_add(geometry.vocab_size)?
        .checked_mul(e)?
        .checked_add(
            geometry
                .query_heads
                .checked_mul(total_positions)?
                .checked_mul(e)?
                .checked_mul(3)?,
        )?
        .checked_add(decode_attention)?
        // Staging: the id, a logits row and a hidden row per token.
        .checked_add(4)?
        .checked_add(
            geometry
                .vocab_size
                .checked_add(hidden_row)?
                .checked_mul(e)?,
        )?;
    Some(per_token)
}

/// What a load charges per step shape its graph runner may capture for the vendored candle's
/// CUDA parameter cache (sc-24441, E7): the `[dims, strides]` vectors of every distinct layout a
/// shape's step uses are uploaded once, under the runner's guard, into small device buffers. A
/// decoder step has a few hundred distinct layouts at most (they repeat across layers — the cache
/// is keyed by value), each a few dozen bytes in a stream-ordered-pool allocation; 1 MiB per shape
/// covers ~2000 such entries at a 512-byte allocation granularity, which also absorbs the layout
/// variants of different verify depths. The small-upload content cache the same guard enables
/// (positions, token ids: at most 4 KiB each, a handful per warm-up) fits in the same allowance.
///
/// **Resident for the process.** The cache is a process-global map keyed by the candle device
/// (`CUDA_PARAM_CACHE` in the vendored `cuda_backend/mod.rs`) with no eviction and no public way
/// to clear it: every entry holds its device buffer — and through it the load's CUDA stream — past
/// the model's unload, and each load opens a new device, so a later load of the same model does
/// not reuse the earlier one's entries. It is therefore priced **per load**
/// ([`graph_param_cache_load_bytes`]), never per request; what earlier loads left behind is
/// already in use when a later load or request reads the device's free memory. See the vendored
/// crate's `VENDORED.md`.
pub const PARAM_CACHE_ADMISSION_BYTES: u64 = 1 << 20;

/// Device bytes a load whose decoder the graph runner wraps leaves resident in the vendored
/// candle's parameter cache (sc-24441, E7): [`PARAM_CACHE_ADMISSION_BYTES`] for every step shape
/// the runner can capture — each token count up to
/// [`MAX_DEVICE_STEP_TOKENS`](crate::primitives::MAX_DEVICE_STEP_TOKENS) (the runner's
/// [`GraphRunner::MAX_CAPTURED_TOKENS`]) in both logits scopes, and, when the load can run steps
/// that ask for hidden rows (`want_hidden`: an MTP head, native or companion), each of those again
/// with hidden rows — the runner keys a shape on `want_hidden` too (`ShapeKey`), and a
/// hidden-row step stages a hidden output the plain one does not (sc-24446).
pub fn graph_param_cache_load_bytes(want_hidden: bool) -> u64 {
    let hidden_variants = if want_hidden { 2 } else { 1 };
    crate::primitives::MAX_DEVICE_STEP_TOKENS as u64
        * 2
        * hidden_variants
        * PARAM_CACHE_ADMISSION_BYTES
}

/// What a captured graph is made of — the node census the runner takes before instantiating it,
/// and the record behind the POC findings (a real decoder step's census is in the evidence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphCensus {
    /// Every node.
    pub nodes: usize,
    /// Kernel launches.
    pub kernels: usize,
    /// Device->device memcpy nodes (`copy2d`, `slice_set`, `copy`).
    pub memcpy_device: usize,
    /// Memcpy nodes reading host memory: pageable uploads the step made.
    pub memcpy_from_host: usize,
    /// Memcpy nodes writing host memory: device->host reads the step made.
    pub memcpy_to_host: usize,
    /// Memcpy nodes targeting permanent portable pinned-host collective buffers owned by the model
    /// (e.g. TP=2 [`PinnedHost`](crate::tp::TpTransport::PinnedHost) staging). Replay-safe; does
    /// not trigger [`refusal`](Self::refusal).
    pub memcpy_pinned_collective: usize,
    /// Memset nodes (`zeros`).
    pub memsets: usize,
    /// Stream-ordered allocations (candle's temporaries).
    pub mem_allocs: usize,
    /// Stream-ordered frees.
    pub mem_frees: usize,
    /// Allocations with no free node in the graph — tensors that outlive the step.
    pub escaped_allocs: usize,
    /// Any other node kind.
    pub other: usize,
}

impl GraphCensus {
    /// Why a graph with this census must not be replayed, or `None` when it is replayable.
    pub fn refusal(&self) -> Option<&'static str> {
        if self.memcpy_from_host > 0 {
            Some(REASON_HOST_UPLOAD_IN_CAPTURE)
        } else if self.memcpy_to_host > 0 {
            Some(REASON_HOST_READ_IN_CAPTURE)
        } else if self.escaped_allocs > 0 {
            Some(REASON_ALLOCATION_ESCAPED_CAPTURE)
        } else {
            None
        }
    }

    /// One line for logs and evidence.
    pub fn describe(&self) -> String {
        let pinned = if self.memcpy_pinned_collective > 0 {
            format!(", pinned_collective={}", self.memcpy_pinned_collective)
        } else {
            String::new()
        };
        format!(
            "nodes={} kernels={} memcpy(dtod={}, htod={}, dtoh={}{pinned}) memset={} alloc={} free={} escaped={} other={}",
            self.nodes,
            self.kernels,
            self.memcpy_device,
            self.memcpy_from_host,
            self.memcpy_to_host,
            self.memsets,
            self.mem_allocs,
            self.mem_frees,
            self.escaped_allocs,
            self.other
        )
    }
}

/// Whether a captured host memcpy targeting `[ptr + x_offset, ptr + x_offset + bytes)` lies
/// completely within one of `ranges` (`[r_start, r_end)` permanent portable pinned-host collective
/// buffers owned by the model). Returns `false` for null pointers, non-zero 2D/3D plane offsets,
/// address arithmetic overflow, empty ranges, or any out-of-bounds access.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn host_ptr_in_ranges(
    ptr: *const std::ffi::c_void,
    x_offset: usize,
    y_offset: usize,
    z_offset: usize,
    bytes: usize,
    ranges: &[(usize, usize)],
) -> bool {
    if ptr.is_null() || y_offset != 0 || z_offset != 0 {
        return false;
    }
    let Some(start) = (ptr as usize).checked_add(x_offset) else {
        return false;
    };
    let Some(end) = start.checked_add(bytes) else {
        return false;
    };
    ranges
        .iter()
        .any(|&(r_start, r_end)| r_start < r_end && start >= r_start && end <= r_end)
}

/// Classify a captured CUDA memcpy node into [`GraphCensus`] counters, checking both `srcHost`
/// and `dstHost` independently (so host-to-host copies must whitelist BOTH endpoints).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn classify_memcpy_for_census(
    c: &mut GraphCensus,
    src_is_host: bool,
    src_ptr: *const std::ffi::c_void,
    src_x: usize,
    src_y: usize,
    src_z: usize,
    dst_is_host: bool,
    dst_ptr: *const std::ffi::c_void,
    dst_x: usize,
    dst_y: usize,
    dst_z: usize,
    bytes: usize,
    allowed_host_ranges: &[(usize, usize)],
) {
    match (src_is_host, dst_is_host) {
        (true, true) => {
            let src_ok =
                host_ptr_in_ranges(src_ptr, src_x, src_y, src_z, bytes, allowed_host_ranges);
            let dst_ok =
                host_ptr_in_ranges(dst_ptr, dst_x, dst_y, dst_z, bytes, allowed_host_ranges);
            if src_ok && dst_ok {
                c.memcpy_pinned_collective += 1;
            } else {
                if !src_ok {
                    c.memcpy_from_host += 1;
                }
                if !dst_ok {
                    c.memcpy_to_host += 1;
                }
            }
        }
        (true, false) => {
            if host_ptr_in_ranges(src_ptr, src_x, src_y, src_z, bytes, allowed_host_ranges) {
                c.memcpy_pinned_collective += 1;
            } else {
                c.memcpy_from_host += 1;
            }
        }
        (false, true) => {
            if host_ptr_in_ranges(dst_ptr, dst_x, dst_y, dst_z, bytes, allowed_host_ranges) {
                c.memcpy_pinned_collective += 1;
            } else {
                c.memcpy_to_host += 1;
            }
        }
        (false, false) => {
            c.memcpy_device += 1;
        }
    }
}

/// One step shape: the graph key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ShapeKey {
    tokens: usize,
    scope: LogitsScope,
    want_hidden: bool,
}

impl ShapeKey {
    fn of(request: &StepRequest<'_>) -> Result<Self> {
        Ok(Self {
            tokens: request.len()?,
            scope: request.scope,
            want_hidden: request.want_hidden,
        })
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TreeShapeKey {
    bucket: usize,
    want_hidden: bool,
}

/// The step model wrapper: replays a captured graph for a step shape it has verified, runs the
/// eager step otherwise, and records which on the per-thread [`GraphTally`]. One runner serves
/// **one** cache (the graphs are captured against that cache's buffer addresses); a cache built
/// through the runner's own [`new_cache_for`](StepModel::new_cache_for) resets it, and a step on
/// a cache with a different [`graph_identity`](DecodeCache::graph_identity) discards the graphs
/// before anything is replayed.
pub struct GraphRunner<'m, M: StepModel> {
    model: &'m M,
    inner: RefCell<Inner>,
    tree_graphs: bool,
}

#[derive(Default)]
struct Inner {
    /// The identity of the cache the linear graphs belong to.
    cache_identity: Option<usize>,
    /// The identity of the cache + tree workspace the bucketed tree graphs belong to.
    tree_cache_identity: Option<usize>,
    #[cfg(feature = "cuda")]
    cuda: cuda::State,
    /// Set once a refusal was recorded for linear graphs on this runner.
    refused: Option<&'static str>,
    /// Set once a refusal was recorded for tree graphs on this runner.
    tree_refused: Option<&'static str>,
    /// The census of the last capture attempt (for evidence and tests).
    last_census: Option<GraphCensus>,
}

/// Persistent CUDA-graph state owned across calls to [`GraphRunner::from_state`] /
/// [`GraphRunner::into_state`] by stateful step-wise drivers (such as audio AR loops) without
/// self-referential borrows. Dropping a [`GraphState`] destroys its graphs and trims the device's
/// graph-memory pool.
#[derive(Default)]
pub struct GraphState {
    inner: Inner,
}

impl std::fmt::Debug for GraphState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphState")
            .field("captured_graphs", &self.captured_graphs())
            .field("workspace", &self.workspace())
            .field("refusal", &self.refusal())
            .finish()
    }
}

impl GraphState {
    /// An empty state holding no graphs and zero workspace bytes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Device memory held by the captured graphs and staging tensors in this state.
    pub fn workspace(&self) -> GraphWorkspace {
        #[cfg(feature = "cuda")]
        {
            return self.inner.cuda.workspace();
        }
        #[allow(unreachable_code)]
        GraphWorkspace::default()
    }

    /// Number of verified graphs currently held in this state.
    pub fn captured_graphs(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            return self.inner.cuda.graphs();
        }
        #[allow(unreachable_code)]
        0
    }

    /// The reason capture stopped on this state, if it did.
    pub fn refusal(&self) -> Option<&'static str> {
        self.inner.refused
    }

    /// The census of the most recent capture attempt, if there was one.
    pub fn last_census(&self) -> Option<GraphCensus> {
        self.inner.last_census
    }

    /// Drop every captured graph and staging tensor, trimming the device graph pool.
    pub fn reset(&mut self) {
        self.inner.cache_identity = None;
        self.inner.tree_cache_identity = None;
        self.inner.refused = None;
        self.inner.tree_refused = None;
        self.inner.last_census = None;
        #[cfg(feature = "cuda")]
        self.inner.cuda.clear();
    }
}

// Compile-time guarantee: stateful `Send` audio drivers can own `GraphState` on both CPU and CUDA.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<GraphState>();
};

impl<'m, M: StepModel> GraphRunner<'m, M> {
    /// The largest step (in tokens) the runner captures: decode (`1`) and verify (`K + 1`)
    /// steps; a prompt prefill is never captured.
    pub const MAX_CAPTURED_TOKENS: usize = 16;

    /// Wrap `model`. Nothing is captured until a step of some shape has run eager once (the
    /// warm-up that compiles every kernel outside any capture) and passed its self-checks.
    pub fn new(model: &'m M) -> Self {
        Self::from_state(model, GraphState::new())
    }

    /// Wrap `model`, resuming from a persistent [`GraphState`].
    pub fn from_state(model: &'m M, state: GraphState) -> Self {
        Self {
            model,
            inner: RefCell::new(state.inner),
            tree_graphs: true,
        }
    }

    /// Extract the runner's persistent [`GraphState`] so a stateful caller can hold it across
    /// steps without borrowing the model across calls.
    pub fn into_state(self) -> GraphState {
        GraphState {
            inner: self.inner.into_inner(),
        }
    }

    /// Disable CUDA-graph capture/replay for tree verify steps (leaving linear graphs enabled)
    /// so [`REASON_TREE_VERIFY`] fallback can be tested directly.
    #[cfg(test)]
    pub(crate) fn without_tree_graphs(mut self) -> Self {
        self.tree_graphs = false;
        self
    }

    /// The wrapped model.
    pub fn model(&self) -> &'m M {
        self.model
    }

    /// The device memory this runner's graphs hold (E6).
    pub fn workspace(&self) -> GraphWorkspace {
        #[cfg(feature = "cuda")]
        {
            return self.inner.borrow().cuda.workspace();
        }
        #[allow(unreachable_code)]
        GraphWorkspace::default()
    }

    /// How many graphs this runner currently holds (one per verified step or tree bucket shape).
    pub fn captured_graphs(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            return self.inner.borrow().cuda.graphs();
        }
        #[allow(unreachable_code)]
        0
    }

    /// The reason this runner stopped trying to capture, if it did.
    pub fn refusal(&self) -> Option<&'static str> {
        self.inner.borrow().refused
    }

    /// The census of the most recent capture attempt, if there was one.
    pub fn last_census(&self) -> Option<GraphCensus> {
        self.inner.borrow().last_census
    }

    /// Drop every captured graph (the next step of each shape starts over with a warm-up).
    pub fn reset(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.cache_identity = None;
        inner.tree_cache_identity = None;
        inner.refused = None;
        inner.tree_refused = None;
        inner.last_census = None;
        #[cfg(feature = "cuda")]
        inner.cuda.clear();
    }

    /// Why this runner cannot capture on `cache` at all (checked before any capture, E5), or
    /// `None` when it can: the device and build first ([`stream_capture_refusal`]), then the cache's
    /// declaration and the model's.
    fn capability_refusal(&self, cache: &M::Cache) -> Option<&'static str> {
        if let Some(reason) = stream_capture_refusal(self.model.device()) {
            return Some(reason);
        }
        for dev in self.model.extra_graph_devices() {
            if let Some(reason) = stream_capture_refusal(dev) {
                return Some(reason);
            }
        }
        // The cache's declaration first: it names the state a cache change lifts (a
        // ring-less DeltaNet cache's replaced state, a growing KV), the gate ahead of the
        // model's own (positions).
        if let Err(reason) = cache.graph_support() {
            return Some(reason);
        }
        if let Err(reason) = self.model.graph_support() {
            return Some(reason);
        }
        None
    }
}

/// Why no step on `device` can ever be captured in this build — the device-and-build half of the
/// runner's capability check, settled before any capture and known at load (sc-24441, E3):
/// `cuda_feature_off` (a build without CUDA), `not_cuda` (a CPU or Metal device), and on CUDA
/// `flash_attn_stream` (a flash-attn build keeps every model on the legacy stream),
/// `legacy_stream` (the device runs on the legacy stream) or `no_async_alloc` (no
/// stream-ordered allocator). `None` when the device and build can capture; the decoder and its
/// cache may still refuse ([`StepModel::graph_support`]).
pub(crate) fn device_refusal(device: &Device) -> Option<&'static str> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        Some(REASON_CUDA_FEATURE_OFF)
    }
    #[cfg(feature = "cuda")]
    {
        let Device::Cuda(dev) = device else {
            return Some(REASON_NOT_CUDA);
        };
        if cfg!(feature = "flash-attn") {
            return Some(REASON_FLASH_ATTN_STREAM);
        }
        let stream = dev.cuda_stream();
        if stream.cu_stream().is_null() {
            return Some(REASON_LEGACY_STREAM);
        }
        if !stream.context().has_async_alloc() {
            return Some(REASON_NO_ASYNC_ALLOC);
        }
        None
    }
}

impl<M: StepModel> StepModel for GraphRunner<'_, M> {
    type Cache = M::Cache;

    fn single_row_target(&self) -> bool {
        self.model.single_row_target()
    }

    fn new_cache(&self) -> M::Cache {
        self.reset();
        self.model.new_cache()
    }

    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<M::Cache> {
        self.reset();
        self.model.new_cache_for(capacity, overshoot)
    }

    fn attn_formulation(&self, cache: &M::Cache) -> AttnFormulation {
        self.model.attn_formulation(cache)
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.model.graph_support()
    }

    fn device(&self) -> &Device {
        self.model.device()
    }

    fn extra_graph_devices(&self) -> &[Device] {
        self.model.extra_graph_devices()
    }

    fn graph_allowed_host_ranges(&self) -> Vec<(usize, usize)> {
        self.model.graph_allowed_host_ranges()
    }

    fn independent_extra_graph_streams(&self) -> bool {
        self.model.independent_extra_graph_streams()
    }

    fn check_collective_error(&self) -> Result<()> {
        self.model.check_collective_error()
    }

    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn stage_step(&self, cache: &mut M::Cache, tokens: &StepTokens<'_>) -> Result<()> {
        self.model.stage_step(cache, tokens)
    }

    fn forward_step(&self, cache: &mut M::Cache, request: StepRequest<'_>) -> Result<StepOutput> {
        if super::step_profile::profiling() {
            note_eager(None);
            return self.model.forward_step(cache, request);
        }
        let key = ShapeKey::of(&request)?;
        // A different cache than the graphs were captured against: never replay into it.
        {
            let mut inner = self.inner.borrow_mut();
            let identity = cache.graph_identity();
            if inner.cache_identity != Some(identity) {
                inner.cache_identity = Some(identity);
                inner.tree_cache_identity = None;
                inner.refused = None;
                inner.tree_refused = None;
                #[cfg(feature = "cuda")]
                inner.cuda.clear();
            }
        }
        if let Some(reason) = self.inner.borrow().refused {
            note_eager(Some(reason));
            return self.model.forward_step(cache, request);
        }
        if let Some(reason) = self.capability_refusal(cache) {
            self.inner.borrow_mut().refused = Some(reason);
            note_eager(Some(reason));
            return self.model.forward_step(cache, request);
        }
        if key.tokens == 0 || key.tokens > Self::MAX_CAPTURED_TOKENS {
            note_eager(Some(REASON_SHAPE));
            return self.model.forward_step(cache, request);
        }
        #[cfg(feature = "cuda")]
        {
            cuda::step(self, cache, request, key)
        }
        #[cfg(not(feature = "cuda"))]
        {
            note_eager(Some(REASON_CUDA_FEATURE_OFF));
            self.model.forward_step(cache, request)
        }
    }
    fn tree_unsupported(&self, cache: &M::Cache) -> Option<&'static str> {
        self.model.tree_unsupported(cache)
    }

    /// Bucketed CUDA-graphed tree verification on hybrid models supporting
    /// [`tree_graph_bucket`](StepModel::tree_graph_bucket); cleanly falls back to eager
    /// [`forward_tree`](StepModel::forward_tree) with [`REASON_TREE_VERIFY`] on CausalLm, CPU,
    /// disabled tree graphs, static capacity edge cases, or capture refusal, keeping linear graphs
    /// intact.
    fn forward_tree(&self, cache: &mut M::Cache, tree: &TreeVerify<'_>) -> Result<TreeOutput> {
        if !self.tree_graphs || self.capability_refusal(cache).is_some() {
            note_eager(Some(REASON_TREE_VERIFY));
            return self.model.forward_tree(cache, tree);
        }
        let Some(bucket) = self.model.tree_graph_bucket(cache, tree)? else {
            note_eager(Some(REASON_TREE_VERIFY));
            return self.model.forward_tree(cache, tree);
        };
        self.model.prepare_tree_workspace(cache, bucket)?;
        {
            let mut inner = self.inner.borrow_mut();
            let linear_id = cache.graph_identity();
            if inner.cache_identity != Some(linear_id) {
                inner.cache_identity = Some(linear_id);
                inner.refused = None;
                inner.tree_cache_identity = None;
                inner.tree_refused = None;
                #[cfg(feature = "cuda")]
                inner.cuda.clear();
            }
            let tree_id = cache.tree_graph_identity();
            if inner.tree_cache_identity != Some(tree_id) {
                inner.tree_cache_identity = Some(tree_id);
                inner.tree_refused = None;
                #[cfg(feature = "cuda")]
                inner.cuda.clear_tree();
            }
            if inner.tree_refused.is_some() {
                drop(inner);
                note_eager(Some(REASON_TREE_VERIFY));
                return self.model.forward_tree(cache, tree);
            }
        }
        #[cfg(feature = "cuda")]
        {
            cuda::tree_step(self, cache, tree, bucket)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = bucket;
            note_eager(Some(REASON_TREE_VERIFY));
            self.model.forward_tree(cache, tree)
        }
    }

    fn shared_kv(
        &self,
        cache: &M::Cache,
    ) -> Result<Option<crate::models::gemma4_assistant::Gemma4SharedKv>> {
        self.model.shared_kv(cache)
    }
}

/// **Evidence only** (sc-24134), not serving API: record one step of `model` on `cache` as a
/// CUDA graph, take its [`GraphCensus`], destroy the graph **without instantiating or launching
/// it**, and roll the cache back to where it was. Nothing runs on the device, and the declared
/// refusals ([`StepModel::graph_support`], [`DecodeCache::graph_support`]) are deliberately not
/// consulted: this is how a real decoder step's launch count and host-upload count are
/// measured. `None` when the recording itself failed (the reason is logged) — a step that frees
/// a tensor it did not allocate inside the capture does that.
///
/// **Precondition: discard `cache` (and do not decode with `model` on it) after this call.** The
/// recording replaces any state the step re-creates with graph-owned tensors that were never
/// backed by memory; the rollback drops the ones it restores, but a cache that keeps any other
/// such tensor holds an address nothing backs, and the driver errors from freeing them are only
/// drained here. Call it at the end of an evidence run on a model and cache you are done with.
/// The model's device must be on its own stream (the graph runner on at load time).
#[doc(hidden)]
#[cfg(feature = "cuda")]
pub fn census_step<M: StepModel + ?Sized>(
    model: &M,
    cache: &mut M::Cache,
    request: StepRequest<'_>,
) -> Result<Option<GraphCensus>> {
    let Device::Cuda(dev) = model.device() else {
        return Ok(None);
    };
    let base = cache.len();
    model.stage_step(cache, &request.tokens)?;
    let extra_cuda = cuda::extra_cuda_devices(model.extra_graph_devices());
    // Recorded as the runner records: under the parameter-cache guard (a warmed step finds its
    // layout parameters cached; a miss fails the recording).
    let htod = cuda::enable_htod_caches(dev, &extra_cuda);
    let recorded = cuda::capture_with_extras_mode(
        dev,
        &extra_cuda,
        model.independent_extra_graph_streams(),
        || model.forward_step(cache, request).map(|_| ()),
    );
    drop(htod);
    let allowed_host_ranges = model.graph_allowed_host_ranges();
    let census = match recorded {
        Ok((recorded, ())) => Some(recorded.census_with_allowed_host_ranges(&allowed_host_ranges)),
        Err(cuda::Abandoned(reason)) => {
            eprintln!("[cuda-graph] census: the recording was abandoned ({reason})");
            None
        }
    };
    cache.rollback_to(base)?;
    // The graph-owned tensors the rollback dropped were never mapped; their frees fail.
    let stream = dev.cuda_stream();
    if let Err(e) = stream.context().check_err() {
        eprintln!("[cuda-graph] census: drained a recorded driver error after the rollback: {e:?}");
    }
    cuda::drain_extra_errors(&extra_cuda, "census rollback");
    Ok(census)
}

/// Copy `tokens` into a `[1, n]` `u32` staging tensor in place (a host upload or a
/// device->device copy, both outside any capture).
#[cfg(feature = "cuda")]
fn stage_tokens(staging: &Tensor, tokens: &StepTokens<'_>, device: &Device) -> Result<()> {
    let ids = tokens.ids(device)?;
    staging.slice_set(&ids, 1, 0)?;
    Ok(())
}

/// Stream capture capability gate shared between [`GraphRunner`] and auxiliary draft graph runners
/// (SW-7353): returns `None` iff CUDA graphs are enabled, `device` supports stream capture, and
/// cudarc event tracking is inactive.
pub(crate) fn stream_capture_refusal(device: &Device) -> Option<&'static str> {
    if !cuda_graphs_enabled() {
        return Some(REASON_DISABLED);
    }
    if let Some(reason) = device_refusal(device) {
        return Some(reason);
    }
    #[cfg(not(feature = "cuda"))]
    {
        Some(REASON_CUDA_FEATURE_OFF)
    }
    #[cfg(feature = "cuda")]
    {
        if let Device::Cuda(dev) = device {
            if dev
                .cuda_stream()
                .context()
                .is_managing_stream_synchronization()
            {
                return Some(REASON_EVENT_TRACKING);
            }
        }
        None
    }
}

#[cfg(feature = "cuda")]
// Every `unsafe` block here carries the invariant it relies on (sc-27399, sc-27400).
#[warn(clippy::undocumented_unsafe_blocks)]
pub(crate) mod cuda {
    //! The device half: stream capture, the census, instantiation, replay and the self-checks.

    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    use candle_core::cuda_backend::cudarc::driver::{sys, CudaStream};
    use candle_core::{CudaDevice, DType, Device, Tensor};
    use candle_layers::exec_policy::CandleExecPolicy;
    use candle_layers::gen_core::exec_policy::ExecPolicy;

    use super::*;
    use crate::decode::step_profile::event;
    use crate::error::Error;
    use crate::primitives::decode_cache::tensor_bytes;
    use crate::primitives::host_sync::{host_sync_count, note_host_sync};

    fn ok(r: sys::CUresult) -> std::result::Result<(), sys::CUresult> {
        if r == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(r)
        }
    }

    /// Extract all CUDA devices from `extra` (e.g. rank 1 under TP=2).
    pub(crate) fn extra_cuda_devices(extra: &[Device]) -> Vec<CudaDevice> {
        extra
            .iter()
            .filter_map(|d| match d {
                Device::Cuda(c) => Some(c.clone()),
                _ => None,
            })
            .collect()
    }

    /// Hold `enable_cuda_graph_htod_cache` guards across primary and all extra rank devices.
    pub(crate) fn enable_htod_caches(primary: &CudaDevice, extra: &[CudaDevice]) -> impl Sized {
        let mut guards = Vec::with_capacity(1 + extra.len());
        guards.push(primary.enable_cuda_graph_htod_cache());
        for dev in extra {
            guards.push(dev.enable_cuda_graph_htod_cache());
        }
        guards
    }

    /// Drain recorded driver errors on every extra rank context after an abandoned capture.
    pub(crate) fn drain_extra_errors(extra: &[CudaDevice], after: &str) {
        for dev in extra {
            if let Err(e) = dev.cuda_stream().context().check_err() {
                eprintln!(
                    "[cuda-graph] drained a recorded driver error on extra device after `{after}`: {e:?}"
                );
            }
        }
    }

    /// Sum `reserved_graph_mem` across primary and all extra rank devices.
    pub(super) fn reserved_graph_mem_all(primary: &CudaDevice, extra: &[CudaDevice]) -> u64 {
        let mut total = reserved_graph_mem(primary).unwrap_or(0);
        for dev in extra {
            total = total.saturating_add(reserved_graph_mem(dev).unwrap_or(0));
        }
        total
    }

    /// A graph as `cuStreamEndCapture` returned it: recorded, not yet instantiated. Destroyed on
    /// drop unless [`instantiate`](Self::instantiate) took it.
    pub(crate) struct Recorded {
        graph: sys::CUgraph,
        stream: Arc<CudaStream>,
        device: CudaDevice,
        extra_devices: Vec<CudaDevice>,
        peer_graphs: Vec<(sys::CUgraph, Arc<CudaStream>)>,
    }

    impl Drop for Recorded {
        fn drop(&mut self) {
            if !self.graph.is_null() && self.stream.context().bind_to_thread().is_ok() {
                // SAFETY: `self.graph` is the non-null graph `cuStreamEndCapture` returned, owned
                // solely by this wrapper (`instantiate` nulls it when it takes ownership), and the
                // stream's context was just bound to this thread. It is destroyed exactly once.
                unsafe { sys::cuGraphDestroy(self.graph) };
            }
            for (peer_graph, peer_stream) in self.peer_graphs.drain(..) {
                if !peer_graph.is_null() && peer_stream.context().bind_to_thread().is_ok() {
                    // SAFETY: `peer_graph` is owned solely by `Recorded` and its context is bound.
                    unsafe { sys::cuGraphDestroy(peer_graph) };
                }
            }
            let _ = self.stream.context().bind_to_thread();
        }
    }

    fn accumulate_graph_census(
        graph: sys::CUgraph,
        allowed_host_ranges: &[(usize, usize)],
        c: &mut GraphCensus,
    ) {
        let mut count = 0usize;
        // SAFETY: `graph` is a live recorded graph in the currently bound context; a null node
        // array asks only for the count, which the driver writes into `count`.
        if ok(unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count) }).is_err() {
            return;
        }
        let mut nodes: Vec<sys::CUgraphNode> = vec![std::ptr::null_mut(); count];
        // SAFETY: `nodes` holds `count` writable slots and `count` tells the driver that capacity.
        if ok(unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count) }).is_err() {
            return;
        }
        nodes.truncate(count);
        c.nodes += count;
        let mut allocated: HashSet<u64> = HashSet::new();
        let mut freed: HashSet<u64> = HashSet::new();
        let mut graph_allocs = 0usize;
        let mut graph_frees = 0usize;
        for node in nodes {
            let mut kind = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            // SAFETY: `node` is a handle the driver just returned for `graph`.
            if ok(unsafe { sys::cuGraphNodeGetType(node, &mut kind) }).is_err() {
                c.other += 1;
                continue;
            }
            match kind {
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL => c.kernels += 1,
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMSET => c.memsets += 1,
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY => {
                    // The driver fills every field (the enums have no zero value, so the
                    // struct cannot be zero-initialised).
                    let mut params = std::mem::MaybeUninit::<sys::CUDA_MEMCPY3D>::uninit();
                    // SAFETY: `node` is a memcpy node of `graph` and `params` is writable storage.
                    if ok(unsafe { sys::cuGraphMemcpyNodeGetParams(node, params.as_mut_ptr()) })
                        .is_ok()
                    {
                        // SAFETY: the query returned CUDA_SUCCESS, so every field is initialized.
                        let params = unsafe { params.assume_init() };
                        let bytes = params
                            .WidthInBytes
                            .saturating_mul(params.Height.max(1))
                            .saturating_mul(params.Depth.max(1));
                        let host = sys::CUmemorytype::CU_MEMORYTYPE_HOST;
                        classify_memcpy_for_census(
                            c,
                            params.srcMemoryType == host,
                            params.srcHost,
                            params.srcXInBytes,
                            params.srcY,
                            params.srcZ,
                            params.dstMemoryType == host,
                            params.dstHost.cast_const(),
                            params.dstXInBytes,
                            params.dstY,
                            params.dstZ,
                            bytes,
                            allowed_host_ranges,
                        );
                    } else {
                        c.other += 1;
                    }
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_ALLOC => {
                    c.mem_allocs += 1;
                    graph_allocs += 1;
                    let mut params =
                        std::mem::MaybeUninit::<sys::CUDA_MEM_ALLOC_NODE_PARAMS>::uninit();
                    // SAFETY: `node` is a mem-alloc node of `graph` and `params` is writable.
                    if ok(unsafe { sys::cuGraphMemAllocNodeGetParams(node, params.as_mut_ptr()) })
                        .is_ok()
                    {
                        // SAFETY: the query returned CUDA_SUCCESS, so `params` is initialized.
                        allocated.insert(unsafe { params.assume_init() }.dptr);
                    }
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_FREE => {
                    c.mem_frees += 1;
                    graph_frees += 1;
                    let mut dptr: sys::CUdeviceptr = 0;
                    // SAFETY: `node` is a mem-free node of `graph` and `dptr` is writable.
                    if ok(unsafe { sys::cuGraphMemFreeNodeGetParams(node, &mut dptr) }).is_ok() {
                        freed.insert(dptr);
                    }
                }
                _ => c.other += 1,
            }
        }
        c.escaped_allocs += allocated
            .difference(&freed)
            .count()
            .max(graph_allocs.saturating_sub(graph_frees));
    }

    impl Recorded {
        /// Count the graph's nodes by kind (see [`GraphCensus`]).
        pub(crate) fn census(&self) -> GraphCensus {
            self.census_with_allowed_host_ranges(&[])
        }

        /// Count the graph's nodes by kind (see [`GraphCensus`]), classifying host memcpy nodes
        /// whose host pointer and byte span fall entirely within `allowed_host_ranges` as
        /// [`GraphCensus::memcpy_pinned_collective`] rather than transient host uploads/reads.
        pub(crate) fn census_with_allowed_host_ranges(
            &self,
            allowed_host_ranges: &[(usize, usize)],
        ) -> GraphCensus {
            let mut c = GraphCensus::default();
            if self.stream.context().bind_to_thread().is_ok() {
                accumulate_graph_census(self.graph, allowed_host_ranges, &mut c);
            }
            for (peer_graph, peer_stream) in &self.peer_graphs {
                if !peer_graph.is_null() && peer_stream.context().bind_to_thread().is_ok() {
                    accumulate_graph_census(*peer_graph, allowed_host_ranges, &mut c);
                }
            }
            let _ = self.stream.context().bind_to_thread();
            c
        }

        /// Instantiate (flags 0) and upload; the recorded graph is consumed either way.
        pub(crate) fn instantiate(mut self) -> std::result::Result<Graph, Abandoned> {
            let _timed = event("graph: instantiate", 0);
            if let Err(e) = self.stream.context().bind_to_thread() {
                eprintln!("[cuda-graph] instantiate bind failed: {e:?}");
                return Err(Abandoned(REASON_INSTANTIATE_FAILED));
            }
            let mut exec: sys::CUgraphExec = std::ptr::null_mut();
            // SAFETY: `self.graph` is the live recorded graph this wrapper owns and `exec` is a
            // live out-parameter; flags 0 is a valid instantiation. On failure `exec` stays null
            // and `self` still owns (and destroys) the graph.
            let instantiated =
                unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, self.graph, 0) };
            if let Err(e) = ok(instantiated) {
                eprintln!("[cuda-graph] instantiate failed: {e:?}");
                return Err(Abandoned(REASON_INSTANTIATE_FAILED));
            }
            let mut graph = Graph {
                graph: std::mem::replace(&mut self.graph, std::ptr::null_mut()),
                exec,
                stream: self.stream.clone(),
                device: self.device.clone(),
                extra_devices: std::mem::take(&mut self.extra_devices),
                peer_graphs: Vec::with_capacity(self.peer_graphs.len()),
            };
            // SAFETY: `graph.exec` was just instantiated successfully and `graph` owns it; the
            // stream is the live stream the graph was captured on. A failed upload drops `graph`,
            // which destroys the exec and the graph once.
            if let Err(e) = ok(unsafe { sys::cuGraphUpload(graph.exec, graph.stream.cu_stream()) })
            {
                eprintln!("[cuda-graph] upload failed: {e:?}");
                return Err(Abandoned(REASON_INSTANTIATE_FAILED));
            }
            while let Some((peer_graph, peer_stream)) = self.peer_graphs.pop() {
                if let Err(e) = peer_stream.context().bind_to_thread() {
                    eprintln!("[cuda-graph] peer instantiate bind failed: {e:?}");
                    self.peer_graphs.push((peer_graph, peer_stream));
                    return Err(Abandoned(REASON_INSTANTIATE_FAILED));
                }
                let mut peer_exec: sys::CUgraphExec = std::ptr::null_mut();
                // SAFETY: `peer_graph` is owned here and `peer_stream`'s context is bound.
                let peer_inst =
                    unsafe { sys::cuGraphInstantiateWithFlags(&mut peer_exec, peer_graph, 0) };
                if let Err(e) = ok(peer_inst) {
                    eprintln!("[cuda-graph] peer instantiate failed: {e:?}");
                    self.peer_graphs.push((peer_graph, peer_stream));
                    return Err(Abandoned(REASON_INSTANTIATE_FAILED));
                }
                let peer = PeerGraph {
                    graph: peer_graph,
                    exec: peer_exec,
                    stream: peer_stream,
                };
                // SAFETY: `peer.exec` was just instantiated in `peer.stream`'s context.
                let upload_res = unsafe { sys::cuGraphUpload(peer.exec, peer.stream.cu_stream()) };
                if let Err(e) = ok(upload_res) {
                    eprintln!("[cuda-graph] peer upload failed: {e:?}");
                    graph.peer_graphs.push(peer);
                    return Err(Abandoned(REASON_INSTANTIATE_FAILED));
                }
                graph.peer_graphs.push(peer);
            }
            graph.peer_graphs.reverse();
            let _ = graph.stream.context().bind_to_thread();
            Ok(graph)
        }
    }

    struct PeerGraph {
        graph: sys::CUgraph,
        exec: sys::CUgraphExec,
        stream: Arc<CudaStream>,
    }

    // SAFETY: `CUgraph` and `CUgraphExec` belong to `self.stream`'s CUDA context rather than a
    // single host thread; every access binds `self.stream.context()` first.
    unsafe impl Send for PeerGraph {}

    /// An instantiated CUDA graph on the device's stream. (cudarc's own `CudaGraph` instantiates
    /// through a flag enum with no zero value, so this wrapper drives the driver directly:
    /// `cuGraphInstantiateWithFlags(0)`, explicit upload, executable destroyed before the graph,
    /// and the device's graph-memory pool trimmed once both are gone.)
    pub(crate) struct Graph {
        graph: sys::CUgraph,
        exec: sys::CUgraphExec,
        stream: Arc<CudaStream>,
        device: CudaDevice,
        extra_devices: Vec<CudaDevice>,
        peer_graphs: Vec<PeerGraph>,
    }

    // SAFETY: `CUgraph` and `CUgraphExec` handles belong to the CUDA context of `self.stream`,
    // not to a single host thread. Every access (`launch` and `drop`) binds
    // `self.stream.context().bind_to_thread()` before touching either handle, and `Graph` holds
    // exclusive ownership of both handles.
    unsafe impl Send for Graph {}
    const _: fn() = || {
        fn assert_send<T: Send>() {}
        assert_send::<Arc<CudaStream>>();
        assert_send::<CudaDevice>();
    };

    #[cfg(test)]
    thread_local! {
        /// Test seam: fail this thread's next graph launch (the `launch_failed` fallback test).
        pub(super) static FAIL_NEXT_LAUNCH: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    impl Graph {
        /// Replay the graph on its stream (asynchronous, stream-ordered like any launch).
        pub(crate) fn launch(&self) -> std::result::Result<(), sys::CUresult> {
            #[cfg(test)]
            if FAIL_NEXT_LAUNCH.with(|f| f.replace(false)) {
                return Err(sys::CUresult::CUDA_ERROR_LAUNCH_FAILED);
            }
            self.stream.context().bind_to_thread().map_err(|e| e.0)?;
            // SAFETY: `self.exec` is the live executable this wrapper owns (destroyed only in
            // `drop`), its context was just bound to this thread, and the launch is ordered on the
            // stream it was captured on, whose staging tensors the `Captured` owner keeps alive.
            ok(unsafe { sys::cuGraphLaunch(self.exec, self.stream.cu_stream()) })?;
            if !self.peer_graphs.is_empty() {
                // Flush the primary rank's WDDM command queue immediately so peer ranks launched
                // next execute concurrently on hardware.
                // SAFETY: `self.stream` is live and its context is bound above.
                let _ = unsafe { sys::cuStreamQuery(self.stream.cu_stream()) };
                for peer in &self.peer_graphs {
                    peer.stream.context().bind_to_thread().map_err(|e| e.0)?;
                    // SAFETY: `peer.exec` is live and owned by `self`; its context is bound.
                    let peer_launch =
                        unsafe { sys::cuGraphLaunch(peer.exec, peer.stream.cu_stream()) };
                    ok(peer_launch)?;
                    // SAFETY: `peer.stream` is live and its context is bound above.
                    let _ = unsafe { sys::cuStreamQuery(peer.stream.cu_stream()) };
                }
                self.stream.context().bind_to_thread().map_err(|e| e.0)?;
            }
            Ok(())
        }
    }

    impl Drop for Graph {
        fn drop(&mut self) {
            let _timed = event("graph: free", 0);
            if self.stream.context().bind_to_thread().is_ok() {
                if !self.exec.is_null() {
                    // SAFETY: the non-null executable is owned solely by this wrapper, the context is
                    // bound to this thread above, and it is destroyed once, before its graph.
                    unsafe { sys::cuGraphExecDestroy(self.exec) };
                }
                if !self.graph.is_null() {
                    // SAFETY: the non-null graph is owned solely by this wrapper (taken from
                    // `Recorded` with `mem::replace`), with the context bound; destroyed once.
                    unsafe { sys::cuGraphDestroy(self.graph) };
                }
            }
            for peer in self.peer_graphs.drain(..) {
                if peer.stream.context().bind_to_thread().is_ok() {
                    if !peer.exec.is_null() {
                        // SAFETY: owned solely by `peer` and its context is bound.
                        unsafe { sys::cuGraphExecDestroy(peer.exec) };
                    }
                    if !peer.graph.is_null() {
                        // SAFETY: owned solely by `peer` and its context is bound.
                        unsafe { sys::cuGraphDestroy(peer.graph) };
                    }
                }
            }
            if self.stream.context().bind_to_thread().is_err() {
                return;
            }
            // Destroying a graph does not wait for its queued launches. A trim before those
            // launches finish leaves their memory reserved until another trim. Finish this
            // runner's work before trimming so the next request observes reclaimed memory,
            // keeping the loaded model resident.
            if let Err(error) =
                ExecPolicy::synchronize(&CandleExecPolicy::new(Device::Cuda(self.device.clone())))
            {
                tracing::warn!(%error, "Could not synchronize CUDA graph cleanup");
                return;
            }
            // SAFETY: the device handle comes from the stream's live context, bound above; its
            // queued launches have completed and the trim releases only unused graph memory.
            let status = unsafe { sys::cuDeviceGraphMemTrim(self.stream.context().cu_device()) };
            if status != sys::CUresult::CUDA_SUCCESS {
                tracing::warn!(?status, "Could not trim unused CUDA graph memory");
            }
            // Trim unused graph-pool memory on every extra rank device (e.g. GPU 1 under TP=2)
            // after synchronizing it so dropping a multi-GPU graph never leaks peer pool memory.
            for extra in &self.extra_devices {
                let extra_stream = extra.cuda_stream();
                if extra_stream.context().bind_to_thread().is_err() {
                    continue;
                }
                if let Err(error) =
                    ExecPolicy::synchronize(&CandleExecPolicy::new(Device::Cuda(extra.clone())))
                {
                    tracing::warn!(%error, "Could not synchronize extra CUDA device for graph cleanup");
                    continue;
                }
                // SAFETY: `extra`'s context is bound and synchronized above; trim releases only
                // unused graph memory on that device.
                let status =
                    unsafe { sys::cuDeviceGraphMemTrim(extra_stream.context().cu_device()) };
                if status != sys::CUresult::CUDA_SUCCESS {
                    tracing::warn!(
                        ?status,
                        "Could not trim unused CUDA graph memory on extra device"
                    );
                }
            }
            let _ = self.stream.context().bind_to_thread();
        }
    }

    /// What the kernels of one step shape read and write: its ids, logits and hidden rows.
    #[derive(Clone)]
    pub(super) struct Staging {
        ids: Tensor,
        logits: Tensor,
        hidden: Option<Tensor>,
    }

    impl Staging {
        /// For steps of `tokens` ids with outputs like `out`.
        fn like(out: &StepOutput, tokens: usize, device: &Device) -> Result<Self> {
            Ok(Self {
                ids: Tensor::zeros((1, tokens), DType::U32, device)?,
                logits: out.logits.zeros_like()?,
                hidden: match &out.hidden {
                    Some(h) => Some(h.zeros_like()?),
                    None => None,
                },
            })
        }

        fn bytes(&self) -> usize {
            tensor_bytes(&self.ids)
                .saturating_add(tensor_bytes(&self.logits))
                .saturating_add(self.hidden.as_ref().map_or(0, tensor_bytes))
        }
    }

    /// A captured, verified graph for one step shape.
    pub(super) struct Captured {
        graph: Graph,
        staging: Staging,
        /// Replays served so far; the first one is still verified against eager.
        replays: u64,
    }

    /// Per-shape progress: an eager warm-up seen, or a graph held.
    pub(super) enum Shape {
        /// One eager step of this shape has run (kernels compiled), whose outputs fit the staging;
        /// the next one captures.
        Warmed(Staging),
        Graph(Captured),
        /// The graph of a wider step has run this many steps of the shape.
        Padded(u32),
    }

    /// How many steps of a shape a wider one's graph runs, and how many tokens wider it may be. A
    /// token more costs a step of Qwen4 about 1.5 ms, a graph of its own 150 ms: the wider graph costs
    /// as much after a hundred steps that are one token short, and after thirty that are three.
    pub(super) const PADDED_STEPS: u32 = 32;
    const PADDED_TOKENS: usize = super::GRAPH_PAD_TOKENS;

    pub(super) struct CapturedTree {
        graph: Graph,
        logits: Tensor,
        hidden: Option<Tensor>,
        mask_bytes: usize,
        replays: u64,
    }

    impl CapturedTree {
        fn staging_bytes(&self) -> usize {
            tensor_bytes(&self.logits).saturating_add(self.hidden.as_ref().map_or(0, tensor_bytes))
        }
    }

    pub(super) enum TreeShape {
        Warmed,
        Graph(CapturedTree),
    }

    #[derive(Default)]
    pub(super) struct State {
        shapes: HashMap<ShapeKey, Shape>,
        tree_shapes: HashMap<TreeShapeKey, TreeShape>,
        graph_reserved_bytes: usize,
        /// The cache cannot roll back to a position inside a step (it keeps a state per step, not
        /// per token), so no step runs on a wider graph.
        whole_steps: bool,
    }

    impl State {
        /// Drop every graph and staging tensor (each graph trims the pool as it goes).
        pub(super) fn clear(&mut self) {
            self.shapes.clear();
            self.tree_shapes.clear();
            self.graph_reserved_bytes = 0;
            self.whole_steps = false;
        }

        pub(super) fn clear_tree(&mut self) {
            self.tree_shapes.clear();
        }

        /// The narrowest graph that can run a step of shape `key` with its last token repeated.
        fn wider(&self, key: ShapeKey) -> Option<ShapeKey> {
            if key.tokens < 2 || key.scope != LogitsScope::All || self.whole_steps {
                return None;
            }
            (key.tokens + 1..=key.tokens + PADDED_TOKENS)
                .map(|tokens| ShapeKey { tokens, ..key })
                .find(|key| matches!(self.shapes.get(key), Some(Shape::Graph(c)) if c.replays > 0))
        }

        pub(super) fn graphs(&self) -> usize {
            self.shapes
                .values()
                .filter(|s| matches!(s, Shape::Graph(_)))
                .count()
                + self
                    .tree_shapes
                    .values()
                    .filter(|s| matches!(s, TreeShape::Graph(_)))
                    .count()
        }

        pub(super) fn workspace(&self) -> GraphWorkspace {
            let linear_staging = self
                .shapes
                .values()
                .map(|s| match s {
                    Shape::Graph(Captured { staging, .. }) | Shape::Warmed(staging) => {
                        staging.bytes()
                    }
                    Shape::Padded(_) => 0,
                })
                .fold(0usize, usize::saturating_add);
            let tree_staging = self
                .tree_shapes
                .values()
                .map(|s| match s {
                    TreeShape::Graph(c) => c.staging_bytes(),
                    TreeShape::Warmed => 0,
                })
                .fold(0usize, usize::saturating_add);
            GraphWorkspace {
                staging_bytes: linear_staging.saturating_add(tree_staging),
                graph_reserved_bytes: self.graph_reserved_bytes,
            }
        }
    }

    /// `cuDeviceGetGraphMemAttribute` for `attr`, or `None` when the driver refuses.
    pub(super) fn graph_mem_attribute(
        dev: &CudaDevice,
        attr: sys::CUgraphMem_attribute,
    ) -> Option<u64> {
        let stream = dev.cuda_stream();
        let device = stream.context().cu_device();
        let mut value = 0u64;
        // SAFETY: `device` is the live device of the stream's context, and every graph-memory
        // attribute is a `cuuint64_t`, so `value` is a correctly sized, writable out-parameter.
        let result = unsafe {
            sys::cuDeviceGetGraphMemAttribute(
                device,
                attr,
                &mut value as *mut u64 as *mut std::ffi::c_void,
            )
        };
        (result == sys::CUresult::CUDA_SUCCESS).then_some(value)
    }

    pub(super) fn reserved_graph_mem(dev: &CudaDevice) -> Option<u64> {
        graph_mem_attribute(
            dev,
            sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
        )
    }

    /// Classify a driver / candle error raised inside a capture into a fallback reason. Under the
    /// parameter-cache guard candle refuses, during capture, a host upload its caches do not
    /// cover and every device->host read (the vendored candle-core's messages); those are named
    /// like the census names the recorded copies.
    pub(super) fn classify_capture_error(e: &Error) -> &'static str {
        let text = format!("{e:?}");
        if text.contains("STREAM_CAPTURE") {
            REASON_CAPTURE_INVALIDATED
        } else if text.contains("param cache miss during CUDA graph capture")
            || text.contains("CUDA graph capture cannot upload uncached host data")
            || text.contains("CUDA graph capture missing cached host data")
        {
            REASON_HOST_UPLOAD_IN_CAPTURE
        } else if text.contains("dtoh during CUDA graph capture")
            || text.contains("to_cpu_storage during CUDA graph capture")
        {
            REASON_HOST_READ_IN_CAPTURE
        } else {
            REASON_STEP_FAILED_IN_CAPTURE
        }
    }

    /// Why a capture attempt was abandoned.
    pub(crate) struct Abandoned(pub(crate) &'static str);

    /// An open stream capture on this thread. [`end`](Self::end) ends it; dropping it without
    /// that — the step panicked — ends it too and destroys whatever was recorded, so the stream
    /// never stays in capture mode. The capture flag is cleared after the capture ends.
    struct CaptureSession {
        stream: Arc<CudaStream>,
        extra_streams: Vec<Arc<CudaStream>>,
        open: bool,
        _flag: CaptureFlag,
    }

    type PeerCaptureResult = (sys::CUresult, sys::CUgraph, Arc<CudaStream>);
    type CaptureEndResult = (sys::CUresult, sys::CUgraph, Vec<PeerCaptureResult>);

    impl CaptureSession {
        fn begin(
            stream: &Arc<CudaStream>,
            extra_streams: Vec<Arc<CudaStream>>,
        ) -> std::result::Result<Self, Abandoned> {
            if let Err(e) =
                stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            {
                eprintln!("[cuda-graph] begin_capture failed: {e:?}");
                return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
            }
            let mut session = Self {
                stream: stream.clone(),
                extra_streams: Vec::with_capacity(extra_streams.len()),
                open: true,
                _flag: CaptureFlag::set(),
            };
            for extra in extra_streams {
                if let Err(e) = extra.context().bind_to_thread() {
                    eprintln!("[cuda-graph] extra begin_capture bind failed: {e:?}");
                    return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
                }
                if let Err(e) = extra
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                {
                    eprintln!("[cuda-graph] extra begin_capture failed: {e:?}");
                    return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
                }
                session.extra_streams.push(extra);
            }
            let _ = stream.context().bind_to_thread();
            Ok(session)
        }

        /// `cuStreamEndCapture`: its result and the recorded graph (null when invalidated), plus
        /// any independently captured peer-rank graphs.
        fn end(mut self) -> CaptureEndResult {
            self.open = false;
            let _ = self.stream.context().bind_to_thread();
            let mut graph: sys::CUgraph = std::ptr::null_mut();
            // SAFETY: the stream is in the thread-local capture `begin` opened on this thread
            // (`open` was true), and `graph` is a live out-parameter; ownership of the returned
            // graph passes to the caller.
            let ended = unsafe { sys::cuStreamEndCapture(self.stream.cu_stream(), &mut graph) };
            let mut peers = Vec::with_capacity(self.extra_streams.len());
            for extra in std::mem::take(&mut self.extra_streams) {
                let _ = extra.context().bind_to_thread();
                let mut peer_graph: sys::CUgraph = std::ptr::null_mut();
                // SAFETY: `extra` is in the thread-local capture `begin` opened above.
                let peer_ended =
                    unsafe { sys::cuStreamEndCapture(extra.cu_stream(), &mut peer_graph) };
                peers.push((peer_ended, peer_graph, extra));
            }
            let _ = self.stream.context().bind_to_thread();
            (ended, graph, peers)
        }
    }

    impl Drop for CaptureSession {
        fn drop(&mut self) {
            if !self.open {
                return;
            }
            for extra in self.extra_streams.drain(..) {
                let ctx = extra.context();
                if ctx.bind_to_thread().is_ok() {
                    let mut peer_graph: sys::CUgraph = std::ptr::null_mut();
                    // SAFETY: `extra` is still capturing and its context is bound.
                    unsafe { sys::cuStreamEndCapture(extra.cu_stream(), &mut peer_graph) };
                    if !peer_graph.is_null() {
                        // SAFETY: owned only here with its context bound.
                        unsafe { sys::cuGraphDestroy(peer_graph) };
                    }
                    let _ = ctx.check_err();
                }
            }
            let ctx = self.stream.context();
            if ctx.bind_to_thread().is_err() {
                return;
            }
            let mut graph: sys::CUgraph = std::ptr::null_mut();
            // SAFETY: the capture `begin` opened is still open (`open` is true) and the stream's
            // context is bound above; `graph` is a live out-parameter.
            unsafe { sys::cuStreamEndCapture(self.stream.cu_stream(), &mut graph) };
            if !graph.is_null() {
                // SAFETY: the graph the interrupted capture returned is owned only here and is
                // destroyed once, with the context bound.
                unsafe { sys::cuGraphDestroy(graph) };
            }
            // Drain what the interrupted step left recorded on cudarc's context.
            let _ = ctx.check_err();
        }
    }

    /// Capture `f` on the device's stream: begin capture, run the closure with the capture flag
    /// set, end capture. The closure's device work is **recorded, not run**. Returns the recorded
    /// graph, or the reason capture was abandoned (the capture is always ended — also when `f`
    /// panics — and cudarc's recorded error state drained, so the stream is usable afterwards).
    pub(crate) fn capture<T>(
        dev: &CudaDevice,
        f: impl FnOnce() -> Result<T>,
    ) -> std::result::Result<(Recorded, T), Abandoned> {
        capture_with_extras_mode(dev, &[], false, f)
    }

    #[allow(dead_code)]
    pub(crate) fn capture_with_extras<T>(
        dev: &CudaDevice,
        extra_devices: &[CudaDevice],
        f: impl FnOnce() -> Result<T>,
    ) -> std::result::Result<(Recorded, T), Abandoned> {
        capture_with_extras_mode(dev, extra_devices, false, f)
    }

    pub(crate) fn capture_with_extras_mode<T>(
        dev: &CudaDevice,
        extra_devices: &[CudaDevice],
        independent_extra_streams: bool,
        f: impl FnOnce() -> Result<T>,
    ) -> std::result::Result<(Recorded, T), Abandoned> {
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        let extra_streams: Vec<Arc<CudaStream>> = if independent_extra_streams {
            extra_devices.iter().map(|d| d.cuda_stream()).collect()
        } else {
            Vec::new()
        };
        let session = CaptureSession::begin(&stream, extra_streams)?;
        let syncs_before = host_sync_count();
        let outcome = f();
        // `cuStreamEndCapture` is called whatever happened: on a failed step it returns the
        // driver's invalidation error and leaves the stream in its normal state. A failing free
        // inside the capture is recorded on cudarc's context and would resurface on the next
        // call, so it is drained here.
        let (ended, graph, peer_results) = session.end();
        let mut recorded_err = ctx.check_err().err();
        for extra in extra_devices {
            if let Err(err) = extra.cuda_stream().context().check_err() {
                if recorded_err.is_none() {
                    recorded_err = Some(err);
                }
            }
        }
        let mut peer_end_err: Option<sys::CUresult> = None;
        let mut peer_null = false;
        let mut peer_graphs = Vec::with_capacity(peer_results.len());
        for (peer_ended, peer_graph, peer_stream) in peer_results {
            if peer_ended != sys::CUresult::CUDA_SUCCESS && peer_end_err.is_none() {
                peer_end_err = Some(peer_ended);
            }
            if peer_graph.is_null() {
                peer_null = true;
            }
            peer_graphs.push((peer_graph, peer_stream));
        }
        let recorded = Recorded {
            graph,
            stream: stream.clone(),
            device: dev.clone(),
            extra_devices: extra_devices.to_vec(),
            peer_graphs,
        };
        let value = match outcome {
            Ok(v) => v,
            // A step that noted a host transfer and then failed on it (the guard refuses the
            // read) is named by the transfer.
            Err(_) if host_sync_count() != syncs_before => {
                return Err(Abandoned(REASON_SYNC_IN_CAPTURE));
            }
            Err(e) => {
                let reason = classify_capture_error(&e);
                eprintln!("[cuda-graph] step failed during capture ({reason}): {e}");
                return Err(Abandoned(reason));
            }
        };
        if let Err(e) = ok(ended) {
            eprintln!("[cuda-graph] end_capture failed: {e:?} (recorded {recorded_err:?})");
            return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
        }
        if let Some(e) = peer_end_err {
            eprintln!("[cuda-graph] peer end_capture failed: {e:?} (recorded {recorded_err:?})");
            return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
        }
        if recorded.graph.is_null() || peer_null {
            return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
        }
        if let Some(e) = recorded_err {
            eprintln!("[cuda-graph] an operation failed during capture: {e:?}");
            return Err(Abandoned(REASON_CAPTURE_INVALIDATED));
        }
        if host_sync_count() != syncs_before {
            return Err(Abandoned(REASON_SYNC_IN_CAPTURE));
        }
        Ok((recorded, value))
    }

    /// Bit-exact equality of two tensors of the same shape and dtype, decided on the device with
    /// one scalar transfer (counted as a host sync — this runs only at capture / verification).
    pub(crate) fn bit_identical(a: &Tensor, b: &Tensor) -> Result<bool> {
        if a.dims() != b.dims() || a.dtype() != b.dtype() {
            return Ok(false);
        }
        let n = a.elem_count();
        // `eq` compares values; a NaN compares unequal, which is the strict answer.
        let equal = a.eq(b)?.to_dtype(DType::F32)?.sum_all()?;
        note_host_sync();
        let equal = equal.to_scalar::<f32>()?;
        Ok(equal as usize == n)
    }

    fn outputs_identical(a: &StepOutput, b: &StepOutput) -> Result<bool> {
        if !bit_identical(&a.logits, &b.logits)? {
            return Ok(false);
        }
        match (&a.hidden, &b.hidden) {
            (None, None) => Ok(true),
            (Some(x), Some(y)) => bit_identical(x, y),
            _ => Ok(false),
        }
    }

    /// Fresh copies of the staging outputs (so the caller's tensors survive the next replay).
    fn copy_outputs(logits: &Tensor, hidden: Option<&Tensor>) -> Result<StepOutput> {
        Ok(StepOutput {
            logits: logits.copy()?,
            hidden: match hidden {
                Some(h) => Some(h.copy()?),
                None => None,
            },
        })
    }

    /// Copy a step's outputs into the staging tensors in place (inside the capture, so the copy
    /// is part of the graph and the temporaries die inside it).
    fn stage_outputs(
        logits_stage: &Tensor,
        hidden_stage: Option<&Tensor>,
        out: StepOutput,
    ) -> Result<()> {
        let logits = out.logits.contiguous()?;
        if logits.dims() != logits_stage.dims() || logits.dtype() != logits_stage.dtype() {
            return Err(Error::Msg(REASON_OUTPUT_SHAPE.into()));
        }
        logits_stage.slice_set(&logits, 0, 0)?;
        match (hidden_stage, out.hidden) {
            (Some(staged), Some(hidden)) => {
                let hidden = hidden.contiguous()?;
                if hidden.dims() != staged.dims() || hidden.dtype() != staged.dtype() {
                    return Err(Error::Msg(REASON_OUTPUT_SHAPE.into()));
                }
                staged.slice_set(&hidden, 0, 0)?;
            }
            (None, None) => {}
            _ => return Err(Error::Msg(REASON_OUTPUT_SHAPE.into())),
        }
        Ok(())
    }

    /// Runner-wide refusal: record the reason and drop **every** graph and staging tensor the
    /// runner holds (a refused runner never replays again, so nothing it captured is kept).
    fn refuse<M: StepModel>(runner: &GraphRunner<'_, M>, reason: &'static str) {
        let mut inner = runner.inner.borrow_mut();
        inner.cuda.clear();
        inner.refused = Some(reason);
    }

    /// The end of every failed graph attempt: refuse with `reason`, take the cache back to `base`
    /// (the attempt may have advanced it — a recording, a launch, the replay bookkeeping) and run
    /// the eager step there. When the cache cannot return to `base` — a position it restored or
    /// checkpointed earlier in this same step — neither the graph's state nor the eager one can
    /// be trusted: the step fails with the cache's error (`rollback_unavailable`).
    fn fall_back<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        request: StepRequest<'_>,
        base: i32,
        reason: &'static str,
    ) -> Result<StepOutput> {
        refuse(runner, reason);
        restore(runner, cache, base, reason)?;
        // A rollback after a recording drops the graph-owned tensors the step made, whose
        // addresses nothing ever backed; cudarc records the failed frees on the context, where
        // they would fail the eager step's first op. Drain them (as `census_step` does).
        if let Device::Cuda(dev) = runner.model.device() {
            if let Err(e) = dev.cuda_stream().context().check_err() {
                eprintln!("[cuda-graph] drained a recorded driver error after `{reason}`: {e:?}");
            }
        }
        let extra_cuda = extra_cuda_devices(runner.model.extra_graph_devices());
        drain_extra_errors(&extra_cuda, reason);
        let out = runner.model.forward_step(cache, request)?;
        note_eager(Some(reason));
        Ok(out)
    }

    /// Roll the cache back to `base` after the runner advanced it (see [`fall_back`]); `after`
    /// names what happened, for the log.
    fn restore<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        base: i32,
        after: &str,
    ) -> Result<()> {
        cache.rollback_to(base).map_err(|e| {
            eprintln!(
                "[cuda-graph] cannot roll back to {base} after {after} ({REASON_ROLLBACK_UNAVAILABLE}): {e}"
            );
            refuse(runner, REASON_ROLLBACK_UNAVAILABLE);
            e
        })
    }

    /// The end of every self-check: take the cache back to `base`, where the graph just ran the step,
    /// and run it eagerly there. The cache keeps the eager step's state — a replay that wrote a stale
    /// position can still match eager's outputs this once — and the caller gets its outputs. The flag
    /// says whether the graph's outputs, in `graph`, are the same; the runner is refused if not.
    fn check<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        request: StepRequest<'_>,
        base: i32,
        graph: &StepOutput,
        what: &str,
    ) -> Result<(StepOutput, bool)> {
        restore(runner, cache, base, what)?;
        let timed = event("graph: eager step to compare with", 0);
        let eager = runner.model.forward_step(cache, request)?;
        drop(timed);
        let refused = self_check(graph, &eager, what);
        note_eager(refused);
        if let Some(reason) = refused {
            refuse(runner, reason);
        }
        Ok((eager, refused.is_none()))
    }

    /// Compare the graph's outputs with the eager reference: `None` when bit-identical, the
    /// fallback reason otherwise.
    fn self_check(graph: &StepOutput, eager: &StepOutput, what: &str) -> Option<&'static str> {
        let _timed = event("graph: wait and compare", 0);
        match outputs_identical(graph, eager) {
            Ok(true) => None,
            Ok(false) => {
                eprintln!("[cuda-graph] {what} disagreed with eager ({REASON_REPLAY_MISMATCH})");
                Some(REASON_REPLAY_MISMATCH)
            }
            Err(e) => {
                eprintln!(
                    "[cuda-graph] {what}: the self-check failed ({REASON_SELF_CHECK_FAILED}): {e}"
                );
                Some(REASON_SELF_CHECK_FAILED)
            }
        }
    }

    /// The runner's CUDA step: warm-up, capture (with self-check), verified replay, replay.
    pub(super) fn step<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        request: StepRequest<'_>,
        key: ShapeKey,
    ) -> Result<StepOutput> {
        let Device::Cuda(dev) = runner.model.device() else {
            note_eager(Some(REASON_NOT_CUDA));
            return runner.model.forward_step(cache, request);
        };
        let dev = dev.clone();
        let extra_cuda = extra_cuda_devices(runner.model.extra_graph_devices());
        let device = Device::Cuda(dev.clone());
        let model = runner.model;
        enum Plan {
            WarmUp,
            Capture(Staging),
            VerifyReplay,
            Replay,
            Padded(ShapeKey, u32),
        }
        let plan = {
            let inner = runner.inner.borrow();
            let padded = |steps| match inner.cuda.wider(key) {
                Some(wider) if steps < PADDED_STEPS && cache.can_take_back(wider.tokens) => {
                    Plan::Padded(wider, steps)
                }
                _ => Plan::WarmUp,
            };
            match inner.cuda.shapes.get(&key) {
                None => padded(0),
                Some(Shape::Padded(steps)) => padded(*steps),
                Some(Shape::Warmed(staging)) => Plan::Capture(staging.clone()),
                Some(Shape::Graph(c)) if c.replays == 0 => Plan::VerifyReplay,
                Some(Shape::Graph(_)) => Plan::Replay,
            }
        };
        let base = cache.len();
        if base == 0 || request.prefill {
            // A step from an empty cache, or one marked a prefill segment (a prefix-cache hit's
            // suffix, sc-24437), is a prompt prefill: never captured, so it runs plain eager —
            // outside the parameter-cache guard (the prefill builds host-side RoPE tables and
            // masks, uploads a guarded forward must not make; see `guarded_request`) and outside
            // the warm-up bookkeeping.
            let out = model.forward_step(cache, request)?;
            note_eager(None);
            return Ok(out);
        }
        let mut plan = plan;
        loop {
            // A check launches the graph before it runs the eager step.
            if matches!(plan, Plan::WarmUp) && !cache.can_take_back(key.tokens) {
                refuse(runner, REASON_ROLLBACK_UNAVAILABLE);
                note_eager(Some(REASON_ROLLBACK_UNAVAILABLE));
                return model.forward_step(cache, request);
            }
            return match plan {
                Plan::WarmUp => {
                    // The step's host data goes up first, outside the guard (see `guarded_request`).
                    let ids = request.tokens.ids(&device)?;
                    model.stage_step(cache, &request.tokens)?;
                    let request = guarded_request(&request, &ids);
                    // Under the parameter-cache guard: every layout parameter this shape's step uploads
                    // lands in the cache the capture step then reuses (see the module docs).
                    let htod = enable_htod_caches(&dev, &extra_cuda);
                    let timed = event("graph: eager step before recording", key.tokens);
                    let out = model.forward_step(cache, request)?;
                    drop(timed);
                    drop(htod);
                    match Staging::like(&out, key.tokens, &device) {
                        Ok(staging) => {
                            let mut inner = runner.inner.borrow_mut();
                            inner.cuda.shapes.insert(key, Shape::Warmed(staging));
                            note_eager(None);
                        }
                        Err(e) => {
                            eprintln!("[cuda-graph] staging the capture failed: {e}");
                            refuse(runner, REASON_STAGING_FAILED);
                            note_eager(Some(REASON_STAGING_FAILED));
                        }
                    }
                    Ok(out)
                }
                Plan::Capture(staging) => {
                    // The step's host data goes up first, outside the guard (see `guarded_request`), its
                    // tokens into the tensor the graph reads. Nothing here advances the cache.
                    let staged = stage_tokens(&staging.ids, &request.tokens, &device)
                        .and_then(|()| model.stage_step(cache, &request.tokens));
                    if let Err(e) = staged {
                        eprintln!("[cuda-graph] staging the capture failed: {e}");
                        return fall_back(runner, cache, request, base, REASON_STAGING_FAILED);
                    }
                    let request = guarded_request(&request, &staging.ids);
                    // The recording must find every layout parameter cached (a miss fails the step,
                    // never records an upload).
                    let htod = enable_htod_caches(&dev, &extra_cuda);
                    let reserved_before = reserved_graph_mem_all(&dev, &extra_cuda);
                    let timed = event("graph: record", key.tokens);
                    let captured = capture_with_extras_mode(
                        &dev,
                        &extra_cuda,
                        model.independent_extra_graph_streams(),
                        || {
                            let out = model.forward_step(cache, request.clone())?;
                            stage_outputs(&staging.logits, staging.hidden.as_ref(), out)
                        },
                    );
                    drop(timed);
                    drop(htod);
                    // From here every failure falls back through `fall_back`, which takes the cache
                    // back to the step start: the recording advanced its Rust-side state (or part of
                    // it, on a failed step), and a launch wrote its device state.
                    let recorded = match captured {
                        Ok((recorded, ())) => recorded,
                        Err(Abandoned(reason)) => {
                            return fall_back(runner, cache, request, base, reason)
                        }
                    };
                    let allowed_host_ranges = model.graph_allowed_host_ranges();
                    let census = recorded.census_with_allowed_host_ranges(&allowed_host_ranges);
                    runner.inner.borrow_mut().last_census = Some(census);
                    if let Some(reason) = census.refusal() {
                        eprintln!(
                            "[cuda-graph] refusing the captured {}-token step ({reason}): {}",
                            key.tokens,
                            census.describe()
                        );
                        drop(recorded);
                        return fall_back(runner, cache, request, base, reason);
                    }
                    let graph = match recorded.instantiate() {
                        Ok(g) => g,
                        Err(Abandoned(reason)) => {
                            return fall_back(runner, cache, request, base, reason)
                        }
                    };
                    let timed = event("graph: first launch", key.tokens);
                    if let Err(e) = graph.launch() {
                        eprintln!("[cuda-graph] first launch failed: {e:?}");
                        drop(graph);
                        return fall_back(runner, cache, request, base, REASON_LAUNCH_FAILED);
                    }
                    drop(timed);
                    let launched = StepOutput {
                        logits: staging.logits.clone(),
                        hidden: staging.hidden.clone(),
                    };
                    let what = format!("the capture check of the {}-token step", key.tokens);
                    let (eager, same) = check(runner, cache, request, base, &launched, &what)?;
                    if same {
                        let reserved_after = reserved_graph_mem_all(&dev, &extra_cuda);
                        let mut inner = runner.inner.borrow_mut();
                        inner.cuda.graph_reserved_bytes =
                            inner.cuda.graph_reserved_bytes.saturating_add(
                                reserved_after.saturating_sub(reserved_before) as usize,
                            );
                        inner.cuda.shapes.insert(
                            key,
                            Shape::Graph(Captured {
                                graph,
                                staging,
                                replays: 0,
                            }),
                        );
                    }
                    Ok(eager)
                }
                Plan::VerifyReplay => {
                    // The first replay at a *new* position is verified against eager — the check
                    // that catches a stale scalar or an unstable state address, which the capture
                    // step's own check (same inputs, same position) cannot.
                    let replayed = match replay(runner, cache, &request, key) {
                        Ok(out) => out,
                        Err(reason) => return fall_back(runner, cache, request, base, reason),
                    };
                    let what = format!("the first replay of the {}-token step", key.tokens);
                    let (eager, same) = check(runner, cache, request, base, &replayed, &what)?;
                    if same {
                        note_captured();
                        let mut inner = runner.inner.borrow_mut();
                        if let Some(Shape::Graph(c)) = inner.cuda.shapes.get_mut(&key) {
                            c.replays = 1;
                        }
                    }
                    Ok(eager)
                }
                Plan::Padded(wider, steps) => {
                    match replay_padded(runner, cache, &request, base, wider) {
                        Ok(out) => {
                            let mut inner = runner.inner.borrow_mut();
                            inner.cuda.shapes.insert(key, Shape::Padded(steps + 1));
                            Ok(out)
                        }
                        // The wider step stands, and this shape is recorded on its own from here.
                        Err(None) => {
                            restore(runner, cache, base, "a step the cache cannot cut short")?;
                            runner.inner.borrow_mut().cuda.whole_steps = true;
                            plan = Plan::WarmUp;
                            continue;
                        }
                        Err(Some(reason)) => fall_back(runner, cache, request, base, reason),
                    }
                }
                Plan::Replay => match replay(runner, cache, &request, key) {
                    Ok(out) => {
                        runner.model.check_collective_error()?;
                        if let Some(Shape::Graph(c)) =
                            runner.inner.borrow_mut().cuda.shapes.get_mut(&key)
                        {
                            c.replays = c.replays.wrapping_add(1);
                        }
                        Ok(out)
                    }
                    Err(reason) => fall_back(runner, cache, request, base, reason),
                },
            };
        }
    }

    /// The step as it runs under the parameter-cache guard: its tokens already on the device
    /// (`ids`), so nothing the guarded forward does uploads host data. (Under the guard a small
    /// upload goes through the vendored candle's per-thread content cache, whose device buffers
    /// are freed when the thread exits — on Windows after the driver has detached the thread, a
    /// failure cudarc records on the model's context and a later operation on another thread
    /// would report. The cache's positions are staged before the guard for the same reason; its
    /// `stage_positions` skips values it already staged.)
    fn guarded_request<'a>(request: &StepRequest<'_>, ids: &'a Tensor) -> StepRequest<'a> {
        StepRequest {
            tokens: StepTokens::Device(ids),
            scope: request.scope,
            want_hidden: request.want_hidden,
            prefill: request.prefill,
            snapshot_at: request.snapshot_at,
            snapshot_points: request.snapshot_points.clone(),
        }
    }

    /// One replay: stage the tokens and positions, do the cache's bookkeeping for the step,
    /// launch, and return copies of the staged outputs. `Err` names why not; the cache may have
    /// advanced (the caller falls back through [`fall_back`], which rolls it back).
    fn replay<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        request: &StepRequest<'_>,
        key: ShapeKey,
    ) -> std::result::Result<StepOutput, &'static str> {
        let inner = runner.inner.borrow();
        let Some(Shape::Graph(c)) = inner.cuda.shapes.get(&key) else {
            eprintln!(
                "[cuda-graph] no graph to launch for the {}-token step",
                key.tokens
            );
            return Err(REASON_LAUNCH_FAILED);
        };
        let staged = stage_tokens(&c.staging.ids, &request.tokens, runner.model.device())
            .and_then(|()| runner.model.stage_step(cache, &request.tokens))
            .and_then(|()| cache.replay_advance(key.tokens));
        if let Err(e) = staged {
            eprintln!("[cuda-graph] staging the replay failed: {e}");
            return Err(REASON_STAGING_FAILED);
        }
        if let Err(e) = c.graph.launch() {
            eprintln!("[cuda-graph] launch failed: {e:?}");
            return Err(REASON_LAUNCH_FAILED);
        }
        match copy_outputs(&c.staging.logits, c.staging.hidden.as_ref()) {
            Ok(out) => {
                note_replayed();
                Ok(out)
            }
            Err(e) => {
                eprintln!("[cuda-graph] copying the replay's outputs failed: {e}");
                Err(REASON_STAGING_FAILED)
            }
        }
    }

    /// [`replay`] of a step by the graph of a wider one: the last token is repeated, and what came of
    /// the repeats is left out of the outputs and taken back from the cache. `Err(None)` where the
    /// cache cannot take back part of the step; the cache then holds the whole wider step.
    fn replay_padded<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        request: &StepRequest<'_>,
        base: i32,
        wider: ShapeKey,
    ) -> std::result::Result<StepOutput, Option<&'static str>> {
        let failed = |e: Error| {
            eprintln!("[cuda-graph] padding the step failed: {e}");
            Some(REASON_STAGING_FAILED)
        };
        let (on_host, on_device);
        let (tokens, n) = match &request.tokens {
            StepTokens::Host(ids) => {
                let mut padded = ids.to_vec();
                padded.resize(wider.tokens, *ids.last().expect("a step has tokens"));
                on_host = padded;
                (StepTokens::Host(&on_host), ids.len())
            }
            StepTokens::Device(ids) => {
                let pad = || -> Result<(Tensor, usize)> {
                    let n = ids.dim(1)?;
                    let repeats = ids.narrow(1, n - 1, 1)?.repeat((1, wider.tokens - n))?;
                    Ok((Tensor::cat(&[*ids, &repeats], 1)?, n))
                };
                let (padded, n) = pad().map_err(failed)?;
                on_device = padded;
                (StepTokens::Device(&on_device), n)
            }
        };
        let padded = StepRequest {
            tokens,
            ..request.clone()
        };
        let out = replay(runner, cache, &padded, wider)?;
        match cache.rollback_to(base + n as i32) {
            Err(Error::RollbackUnavailable { .. }) => return Err(None),
            cut => cut.map_err(failed)?,
        }
        let trim = || -> Result<StepOutput> {
            Ok(StepOutput {
                logits: out.logits.narrow(1, 0, n)?,
                hidden: out.hidden.map(|rows| rows.narrow(1, 0, n)).transpose()?,
            })
        };
        trim().map_err(failed)
    }

    fn trim_tree_output(out: TreeOutput, active_rows: usize) -> Result<TreeOutput> {
        let logits = out.step.logits.narrow(1, 0, active_rows)?;
        let hidden = match out.step.hidden {
            Some(h) => Some(h.narrow(1, 0, active_rows)?),
            None => None,
        };
        Ok(TreeOutput {
            step: StepOutput { logits, hidden },
            mask_bytes: out.mask_bytes,
        })
    }

    fn refuse_tree<M: StepModel>(runner: &GraphRunner<'_, M>, reason: &'static str) {
        let mut inner = runner.inner.borrow_mut();
        inner.cuda.clear_tree();
        inner.tree_refused = Some(reason);
    }

    fn fall_back_tree<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        tree: &TreeVerify<'_>,
        base: i32,
        reason: &'static str,
    ) -> Result<TreeOutput> {
        refuse_tree(runner, reason);
        cache.abort_tree(base)?;
        if let Device::Cuda(dev) = runner.model.device() {
            if let Err(e) = dev.cuda_stream().context().check_err() {
                eprintln!(
                    "[cuda-graph] drained a recorded driver error after tree `{reason}`: {e:?}"
                );
            }
        }
        let extra_cuda = extra_cuda_devices(runner.model.extra_graph_devices());
        drain_extra_errors(&extra_cuda, reason);
        let out = runner.model.forward_tree(cache, tree)?;
        note_eager(Some(REASON_TREE_VERIFY));
        Ok(out)
    }

    fn replay_tree<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        tree: &TreeVerify<'_>,
        key: TreeShapeKey,
    ) -> std::result::Result<TreeOutput, &'static str> {
        let inner = runner.inner.borrow();
        let Some(TreeShape::Graph(c)) = inner.cuda.tree_shapes.get(&key) else {
            return Err(REASON_LAUNCH_FAILED);
        };
        if let Err(e) = runner.model.stage_tree_verify(cache, tree, key.bucket) {
            eprintln!("[cuda-graph] staging the tree replay failed: {e}");
            return Err(REASON_STAGING_FAILED);
        }
        if let Err(e) = c.graph.launch() {
            eprintln!("[cuda-graph] tree graph launch failed: {e:?}");
            return Err(REASON_LAUNCH_FAILED);
        }
        if let Err(e) = runner
            .model
            .attach_tree_replay(cache, tree, key.bucket, true)
        {
            eprintln!("[cuda-graph] attaching tree replay metadata failed: {e}");
            return Err(REASON_STAGING_FAILED);
        }
        let mask_bytes = c.mask_bytes;
        match copy_outputs(&c.logits, c.hidden.as_ref()) {
            Ok(step) => {
                note_replayed();
                Ok(TreeOutput { step, mask_bytes })
            }
            Err(e) => {
                eprintln!("[cuda-graph] copying the replayed tree outputs failed: {e}");
                Err(REASON_STAGING_FAILED)
            }
        }
    }

    /// Bucketed CUDA tree verify step: warm-up, capture + self-check, first-replay check, replay.
    pub(super) fn tree_step<M: StepModel>(
        runner: &GraphRunner<'_, M>,
        cache: &mut M::Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
    ) -> Result<TreeOutput> {
        let Device::Cuda(dev) = runner.model.device() else {
            note_eager(Some(REASON_TREE_VERIFY));
            return runner.model.forward_tree(cache, tree);
        };
        let dev = dev.clone();
        let extra_cuda = extra_cuda_devices(runner.model.extra_graph_devices());
        let model = runner.model;
        let active_rows = tree.tree.rows();
        let key = TreeShapeKey {
            bucket,
            want_hidden: tree.want_hidden,
        };
        enum Plan {
            WarmUp,
            Capture,
            VerifyReplay,
            Replay,
        }
        let plan = {
            let inner = runner.inner.borrow();
            match inner.cuda.tree_shapes.get(&key) {
                None => Plan::WarmUp,
                Some(TreeShape::Warmed) => Plan::Capture,
                Some(TreeShape::Graph(c)) if c.replays == 0 => Plan::VerifyReplay,
                Some(TreeShape::Graph(_)) => Plan::Replay,
            }
        };
        let base = cache.len();
        if base <= 0 {
            note_eager(Some(REASON_TREE_VERIFY));
            return model.forward_tree(cache, tree);
        }
        match plan {
            Plan::WarmUp => {
                model.stage_tree_verify(cache, tree, bucket)?;
                let _htod = enable_htod_caches(&dev, &extra_cuda);
                let out = model.forward_tree_bucket(cache, bucket, tree.want_hidden)?;
                model.attach_tree_replay(cache, tree, bucket, false)?;
                note_eager(None);
                runner
                    .inner
                    .borrow_mut()
                    .cuda
                    .tree_shapes
                    .insert(key, TreeShape::Warmed);
                trim_tree_output(out, active_rows)
            }
            Plan::Capture => {
                model.stage_tree_verify(cache, tree, bucket)?;
                let htod = enable_htod_caches(&dev, &extra_cuda);
                let eager_padded = model.forward_tree_bucket(cache, bucket, tree.want_hidden)?;
                cache.abort_tree(base)?;
                note_eager(None);

                let staged = (|| -> Result<(Tensor, Option<Tensor>)> {
                    let logits = eager_padded.step.logits.zeros_like()?;
                    let hidden = match &eager_padded.step.hidden {
                        Some(h) => Some(h.zeros_like()?),
                        None => None,
                    };
                    Ok((logits, hidden))
                })();
                let (logits, hidden) = match staged {
                    Ok(s) => s,
                    Err(e) => {
                        drop(htod);
                        eprintln!("[cuda-graph] staging the tree capture failed: {e}");
                        return fall_back_tree(runner, cache, tree, base, REASON_STAGING_FAILED);
                    }
                };
                let reserved_before = reserved_graph_mem_all(&dev, &extra_cuda);
                let captured = capture_with_extras_mode(
                    &dev,
                    &extra_cuda,
                    model.independent_extra_graph_streams(),
                    || {
                        let out = model.forward_tree_bucket(cache, bucket, tree.want_hidden)?;
                        stage_outputs(&logits, hidden.as_ref(), out.step)
                    },
                );
                drop(htod);
                let recorded = match captured {
                    Ok((recorded, ())) => recorded,
                    Err(Abandoned(reason)) => {
                        return fall_back_tree(runner, cache, tree, base, reason);
                    }
                };
                let allowed_host_ranges = model.graph_allowed_host_ranges();
                let census = recorded.census_with_allowed_host_ranges(&allowed_host_ranges);
                runner.inner.borrow_mut().last_census = Some(census);
                if let Some(reason) = census.refusal() {
                    eprintln!(
                        "[cuda-graph] refusing the captured {bucket}-bucket tree ({reason}): {}",
                        census.describe()
                    );
                    drop(recorded);
                    return fall_back_tree(runner, cache, tree, base, reason);
                }
                let graph = match recorded.instantiate() {
                    Ok(g) => g,
                    Err(Abandoned(reason)) => {
                        return fall_back_tree(runner, cache, tree, base, reason);
                    }
                };
                cache.abort_tree(base)?;
                if let Err(e) = graph.launch() {
                    eprintln!("[cuda-graph] first tree graph launch failed: {e:?}");
                    drop(graph);
                    return fall_back_tree(runner, cache, tree, base, REASON_LAUNCH_FAILED);
                }
                let launched = StepOutput {
                    logits: logits.clone(),
                    hidden: hidden.clone(),
                };
                let what = format!("the capture check of the {bucket}-bucket tree step");
                if let Some(reason) = self_check(&launched, &eager_padded.step, &what) {
                    drop(graph);
                    return fall_back_tree(runner, cache, tree, base, reason);
                }
                cache.abort_tree(base)?;
                model.stage_tree_verify(cache, tree, bucket)?;
                let out = model.forward_tree_bucket(cache, bucket, tree.want_hidden)?;
                model.attach_tree_replay(cache, tree, bucket, false)?;
                note_eager(None);
                let reserved_after = reserved_graph_mem_all(&dev, &extra_cuda);
                let mut inner = runner.inner.borrow_mut();
                inner.cuda.graph_reserved_bytes = inner
                    .cuda
                    .graph_reserved_bytes
                    .saturating_add(reserved_after.saturating_sub(reserved_before) as usize);
                inner.cuda.tree_shapes.insert(
                    key,
                    TreeShape::Graph(CapturedTree {
                        graph,
                        logits,
                        hidden,
                        mask_bytes: eager_padded.mask_bytes,
                        replays: 0,
                    }),
                );
                trim_tree_output(out, active_rows)
            }
            Plan::VerifyReplay => {
                model.stage_tree_verify(cache, tree, bucket)?;
                let eager_padded = model.forward_tree_bucket(cache, bucket, tree.want_hidden)?;
                cache.abort_tree(base)?;
                note_eager(None);

                let replayed_padded = match replay_tree(runner, cache, tree, key) {
                    Ok(out) => out,
                    Err(reason) => return fall_back_tree(runner, cache, tree, base, reason),
                };
                let what = format!("the first replay of the {bucket}-bucket tree step");
                if let Some(reason) = self_check(&replayed_padded.step, &eager_padded.step, &what) {
                    return fall_back_tree(runner, cache, tree, base, reason);
                }
                cache.abort_tree(base)?;
                model.stage_tree_verify(cache, tree, bucket)?;
                let out = model.forward_tree_bucket(cache, bucket, tree.want_hidden)?;
                model.attach_tree_replay(cache, tree, bucket, false)?;
                note_eager(None);
                note_captured();
                if let Some(TreeShape::Graph(c)) =
                    runner.inner.borrow_mut().cuda.tree_shapes.get_mut(&key)
                {
                    c.replays = 1;
                }
                trim_tree_output(out, active_rows)
            }
            Plan::Replay => match replay_tree(runner, cache, tree, key) {
                Ok(out) => {
                    if let Some(TreeShape::Graph(c)) =
                        runner.inner.borrow_mut().cuda.tree_shapes.get_mut(&key)
                    {
                        c.replays = c.replays.wrapping_add(1);
                    }
                    trim_tree_output(out, active_rows)
                }
                Err(reason) => fall_back_tree(runner, cache, tree, base, reason),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::step::StepOutput;
    use crate::primitives::decode_cache::CacheMemory;
    use candle_core::Tensor;
    use std::cell::Cell;

    /// A fixed-logits model whose cache is a bare counter (the step driver's own mock).
    pub(super) struct Counter {
        pub(super) device: Device,
        pub(super) steps: Cell<u64>,
        pub(super) vocab: usize,
    }

    pub(super) struct CounterCache(pub(super) i32);

    impl DecodeCache for CounterCache {
        fn len(&self) -> i32 {
            self.0
        }
        fn rollback_to(&mut self, n: i32) -> Result<()> {
            self.0 = n;
            Ok(())
        }
        fn reset(&mut self) {
            self.0 = 0;
        }
        fn memory(&self) -> CacheMemory {
            CacheMemory::default()
        }
    }

    impl StepModel for Counter {
        type Cache = CounterCache;
        fn new_cache(&self) -> CounterCache {
            CounterCache(0)
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn forward_step(
            &self,
            cache: &mut CounterCache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            self.steps.set(self.steps.get() + 1);
            cache.0 += request.len()? as i32;
            let mut row = vec![0f32; self.vocab];
            row[(cache.0 as usize) % self.vocab] = 10.0;
            let logits = Tensor::from_vec(row, (1, self.vocab), &self.device)?;
            Ok(StepOutput {
                logits: match request.scope {
                    LogitsScope::Last => logits,
                    LogitsScope::All => logits.unsqueeze(1)?,
                },
                hidden: None,
            })
        }
    }

    fn counter() -> Counter {
        Counter {
            device: Device::Cpu,
            steps: Cell::new(0),
            vocab: 4,
        }
    }

    #[test]
    fn switch_env_default_is_the_devices_row_and_runtime_override_round_trips() {
        let _guard = cuda_graphs_policy_guard(None);
        // The environment is not set in the test process: the default is the selected device's
        // row of the defaults table (CUDA's on a CUDA build, off on Metal and the CPU).
        let unset = std::env::var_os(CUDA_GRAPHS_ENV).is_none();
        let default = crate::device::decode_backend_for(crate::device::selected_device_is_cuda())
            .defaults()
            .cuda_graphs;
        let pinned_legacy = cfg!(feature = "flash-attn")
            || std::env::var(crate::device::CUDA_STREAM_ENV)
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("legacy"));
        if unset {
            assert_eq!(cuda_graphs_enabled(), default && !pinned_legacy);
            assert_eq!(
                cuda_graphs_default_for(true),
                CUDA_GRAPHS_DEFAULT && !pinned_legacy
            );
            assert!(!cuda_graphs_default_for(false));
        }
        set_cuda_graphs(Some(true));
        assert!(cuda_graphs_enabled());
        set_cuda_graphs(Some(false));
        assert!(!cuda_graphs_enabled());
        set_cuda_graphs(None);
        if unset {
            assert_eq!(cuda_graphs_enabled(), default && !pinned_legacy);
        }
    }

    /// sc-24446: a CUDA build that can never capture — candle-flash-attn, or the stream switch
    /// pinned to legacy — takes graphs off when nothing asks; any other stream setting leaves the
    /// CUDA row's default, and a host load is off whatever the stream.
    #[test]
    fn the_unset_default_is_off_where_no_capture_can_run() {
        assert_eq!(unset_default(true, false, None), CUDA_GRAPHS_DEFAULT);
        assert_eq!(unset_default(true, false, Some("")), CUDA_GRAPHS_DEFAULT);
        assert_eq!(unset_default(true, false, Some("own")), CUDA_GRAPHS_DEFAULT);
        assert!(!unset_default(true, true, None), "flash-attn build");
        assert!(
            !unset_default(true, false, Some(" LEGACY ")),
            "legacy stream"
        );
        assert!(!unset_default(false, false, Some("own")), "host load");
    }

    /// sc-24446: a blank `CANDLE_LLM_CUDA_GRAPHS=` is unset (the device's default), as a blank
    /// `CANDLE_LLM_CUDA_STREAM` is; a set value still parses.
    #[test]
    fn a_blank_graph_switch_is_unset() {
        assert_eq!(SWITCH.parse_setting(Some("")), None);
        assert_eq!(SWITCH.parse_setting(Some("  ")), None);
        assert_eq!(SWITCH.parse_setting(Some(" On ")), Some(true));
        assert_eq!(SWITCH.parse_setting(Some("0")), Some(false));
        assert_eq!(
            crate::device::CudaStreamKind::parse(Some("  ")).unwrap(),
            None
        );
    }

    #[test]
    fn a_scope_overrides_the_process_switch_on_its_thread_only() {
        let _guard = cuda_graphs_policy_guard(Some(false));
        {
            let _on = cuda_graphs_scope(Some(true));
            assert!(cuda_graphs_enabled(), "the scope's Some(true) wins");
            // Another thread sees the process switch, not this scope's policy.
            let elsewhere = std::thread::spawn(cuda_graphs_enabled).join().unwrap();
            assert!(!elsewhere);
            {
                let _inner = cuda_graphs_scope(Some(false));
                assert!(!cuda_graphs_enabled());
            }
            assert!(
                cuda_graphs_enabled(),
                "a nested scope restores the outer one"
            );
            // `None` defers to the process switch.
            let _defer = cuda_graphs_scope(None);
            assert!(!cuda_graphs_enabled());
        }
        assert!(!cuda_graphs_enabled(), "the scope is gone once dropped");
        set_cuda_graphs(Some(true));
        let _off = cuda_graphs_scope(Some(false));
        assert!(
            !cuda_graphs_enabled(),
            "Some(false) wins over a process switch that is on"
        );
    }

    #[test]
    fn the_policy_guard_restores_the_switch_it_found() {
        for found in [Some(false), Some(true), None] {
            let _outer = cuda_graphs_policy_guard(found);
            let before = (SWITCH.explicit(), cuda_graphs_enabled());
            for inner in [Some(true), Some(false)] {
                {
                    let _inner = cuda_graphs_policy_guard(inner);
                    assert_eq!(cuda_graphs_enabled(), inner.unwrap());
                }
                assert_eq!(
                    (SWITCH.explicit(), cuda_graphs_enabled()),
                    before,
                    "the guard must restore the previous policy ({found:?} under {inner:?})"
                );
            }
        }
    }

    #[test]
    fn tally_deltas_labels_and_describe() {
        let start = graph_tally();
        note_eager(None);
        note_eager(Some(REASON_SHAPE));
        let eager_only = graph_tally().since(&start);
        assert_eq!(eager_only.eager, 2);
        assert_eq!(eager_only.replayed, 0);
        assert_eq!(eager_only.label(), "eager");
        assert_eq!(eager_only.fallbacks, 1);
        assert_eq!(eager_only.fallback_reason, Some(REASON_SHAPE));
        assert_eq!(
            eager_only.describe(),
            "graph: eager replayed=0 eager=2 captured=0 fallback=shape"
        );
        note_replayed();
        let mixed = graph_tally().since(&start);
        assert_eq!(mixed.label(), "mixed");
        // The next request on the thread: its warm-up is no fallback, whatever the last one's was.
        let next = graph_tally();
        note_replayed();
        assert_eq!(graph_tally().since(&next).label(), "graph");
        note_eager(None);
        let next = graph_tally().since(&next);
        assert_eq!(
            next.describe(),
            "graph: mixed replayed=1 eager=1 captured=0"
        );
        assert_eq!(GraphTally::default().label(), "none");
        assert_eq!(
            GraphTally::default().describe(),
            "graph: none replayed=0 eager=0 captured=0"
        );
    }

    /// Every step shape the runner captures runs on the device-positions path (sc-24441): the
    /// two bounds are one number.
    #[test]
    fn captured_steps_fit_the_device_positions_bound() {
        assert_eq!(
            GraphRunner::<Counter>::MAX_CAPTURED_TOKENS,
            crate::primitives::MAX_DEVICE_STEP_TOKENS
        );
    }

    /// sc-24441 (E7): a load under the graph runner prices the parameter cache its captures
    /// leave resident — 1 MiB for each of the 16 token counts in both logits scopes, and twice
    /// that for a load whose steps can also ask for hidden rows (sc-24446: `want_hidden` is part
    /// of the shape key, so those are distinct captures).
    #[test]
    fn a_load_prices_the_parameter_cache_its_captures_leave_resident() {
        assert_eq!(PARAM_CACHE_ADMISSION_BYTES, 1 << 20);
        assert_eq!(graph_param_cache_load_bytes(false), 32 << 20);
        assert_eq!(graph_param_cache_load_bytes(true), 64 << 20);
        let shape = |want_hidden| ShapeKey {
            tokens: 1,
            scope: LogitsScope::All,
            want_hidden,
        };
        assert_ne!(
            shape(true),
            shape(false),
            "want_hidden keys a distinct capture"
        );
    }

    #[test]
    fn graph_admission_prices_every_step_shape_of_a_request() {
        let geometry = core_llm::LlmMemoryGeometry {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 8,
            layers: 4,
            element_bytes: 4,
            score_element_bytes: 4,
            hidden_size: 32,
            intermediate_size: 64,
            vocab_size: 50,
            recurrent_bytes: 0,
        };
        // The decode attention's workspace (sc-24441): 4 heads × 2 chunks (100 positions span two
        // 64-key chunks, sc-24446) × (8 + 2) f32.
        let decode_attention =
            4 * 100u64.div_ceil(candle_quant_kernels::DECODE_ATTN_CHUNK as u64) * (8 + 2) * 4;
        let per_token =
            (3 * 64 + 8 * 32 + 50) * 4 + 4 * 100 * 4 * 3 + decode_attention + 4 + (50 + 32) * 4;
        assert_eq!(
            decode_attention, 320,
            "the decode attention's workspace, literally"
        );
        assert_eq!(per_token, 7_444, "one token-row, literally");
        // A decode-only request (one 1-token shape, two scopes). The parameter cache is a load's,
        // not a request's (`graph_param_cache_load_bytes`).
        assert_eq!(
            graph_workspace_admission_bytes(&geometry, 100, 1),
            Some(2 * 7_444)
        );
        // K = 3: token counts 1..=4 → 10 token-rows per scope.
        assert_eq!(
            graph_workspace_admission_bytes(&geometry, 100, 4),
            Some(2 * 10 * 7_444)
        );
        assert_eq!(graph_workspace_admission_bytes(&geometry, 100, 0), Some(0));
        let huge = core_llm::LlmMemoryGeometry {
            vocab_size: u64::MAX,
            ..geometry
        };
        assert_eq!(graph_workspace_admission_bytes(&huge, 100, 4), None);

        // Tree graph buckets: <=8 candidates prices bucket 8 (9 rows), 9..=16 prices 8+16 (26 rows).
        assert_eq!(
            graph_workspace_tree_admission_bytes(&geometry, 100, geometry.hidden_size, 0),
            Some(0)
        );
        assert_eq!(
            graph_workspace_tree_admission_bytes(&geometry, 100, geometry.hidden_size, 8),
            Some(9 * 7_444)
        );
        assert_eq!(
            graph_workspace_tree_admission_bytes(&geometry, 100, geometry.hidden_size, 16),
            Some(26 * 7_444)
        );
        assert_eq!(
            graph_workspace_tree_admission_bytes(&huge, 100, geometry.hidden_size, 16),
            None
        );
    }

    #[test]
    fn census_refusals_are_named_in_priority_order() {
        let clean = GraphCensus {
            nodes: 3,
            kernels: 2,
            memcpy_device: 1,
            ..Default::default()
        };
        assert_eq!(clean.refusal(), None);
        let upload = GraphCensus {
            memcpy_from_host: 1,
            memcpy_to_host: 1,
            escaped_allocs: 1,
            ..Default::default()
        };
        assert_eq!(upload.refusal(), Some(REASON_HOST_UPLOAD_IN_CAPTURE));
        let read = GraphCensus {
            memcpy_to_host: 1,
            escaped_allocs: 1,
            ..Default::default()
        };
        assert_eq!(read.refusal(), Some(REASON_HOST_READ_IN_CAPTURE));
        let escaped = GraphCensus {
            escaped_allocs: 2,
            ..Default::default()
        };
        assert_eq!(escaped.refusal(), Some(REASON_ALLOCATION_ESCAPED_CAPTURE));
        assert!(escaped.describe().contains("escaped=2"));
        let workspace = GraphWorkspace {
            staging_bytes: usize::MAX,
            graph_reserved_bytes: 1,
        };
        assert_eq!(workspace.total_bytes(), usize::MAX);
    }

    #[test]
    fn host_ptr_in_ranges_validates_bounds_and_overflow() {
        let ranges = [(0x1000usize, 0x1040usize), (0x4000usize, 0x4100usize)];
        // Exact full range, interior slice, and in-bounds x_offset match.
        assert!(host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            0,
            0x40,
            &ranges
        ));
        assert!(host_ptr_in_ranges(
            0x1010 as *const std::ffi::c_void,
            0,
            0,
            0,
            0x10,
            &ranges
        ));
        assert!(host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0x30,
            0,
            0,
            0x10,
            &ranges
        ));
        assert!(host_ptr_in_ranges(
            0x40f0 as *const std::ffi::c_void,
            0,
            0,
            0,
            0x10,
            &ranges
        ));
        // Out-of-bounds (1 byte before start, 1 byte past end, x_offset overflow, non-zero y/z).
        assert!(!host_ptr_in_ranges(
            0x0fff as *const std::ffi::c_void,
            0,
            0,
            0,
            0x10,
            &ranges
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            0,
            0x41,
            &ranges
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0x31,
            0,
            0,
            0x10,
            &ranges
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0,
            1,
            0,
            0x10,
            &ranges
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            1,
            0x10,
            &ranges
        ));
        assert!(!host_ptr_in_ranges(
            0x1030 as *const std::ffi::c_void,
            0,
            0,
            0,
            0x11,
            &ranges
        ));
        assert!(!host_ptr_in_ranges(
            0x2000 as *const std::ffi::c_void,
            0,
            0,
            0,
            0x10,
            &ranges
        ));
        // Overflow, null pointer, empty ranges, and degenerate ranges rejected.
        assert!(!host_ptr_in_ranges(
            usize::MAX as *const std::ffi::c_void,
            0,
            0,
            0,
            16,
            &[(0, usize::MAX)],
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            usize::MAX,
            0,
            0,
            16,
            &[(0, usize::MAX)],
        ));
        assert!(!host_ptr_in_ranges(
            std::ptr::null(),
            0,
            0,
            0,
            0,
            &[(0, 64)]
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            0,
            16,
            &[]
        ));
        assert!(!host_ptr_in_ranges(
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            0,
            0,
            &[(0x1000, 0x1000)],
        ));

        // HtoH copies require BOTH srcHost and dstHost to fall in allowed ranges.
        let mut htoh_mixed = GraphCensus::default();
        classify_memcpy_for_census(
            &mut htoh_mixed,
            true,
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            0,
            true,
            0x9000 as *const std::ffi::c_void,
            0,
            0,
            0,
            16,
            &ranges,
        );
        assert_eq!(htoh_mixed.memcpy_pinned_collective, 0);
        assert_eq!(htoh_mixed.memcpy_from_host, 0);
        assert_eq!(htoh_mixed.memcpy_to_host, 1);
        assert_eq!(htoh_mixed.refusal(), Some(REASON_HOST_READ_IN_CAPTURE));

        let mut htoh_both_ok = GraphCensus::default();
        classify_memcpy_for_census(
            &mut htoh_both_ok,
            true,
            0x1000 as *const std::ffi::c_void,
            0,
            0,
            0,
            true,
            0x4000 as *const std::ffi::c_void,
            0x10,
            0,
            0,
            16,
            &ranges,
        );
        assert_eq!(htoh_both_ok.memcpy_pinned_collective, 1);
        assert_eq!(htoh_both_ok.refusal(), None);
    }

    #[test]
    fn census_permits_whitelisted_pinned_collective_memcpys() {
        let pinned_ok = GraphCensus {
            nodes: 10,
            kernels: 4,
            memcpy_device: 2,
            memcpy_pinned_collective: 4,
            ..Default::default()
        };
        assert_eq!(pinned_ok.refusal(), None);
        assert!(pinned_ok.describe().contains("pinned_collective=4"));

        // Non-whitelisted host uploads/reads still refuse even when pinned collectives exist.
        let bad_upload = GraphCensus {
            memcpy_pinned_collective: 4,
            memcpy_from_host: 1,
            ..Default::default()
        };
        assert_eq!(bad_upload.refusal(), Some(REASON_HOST_UPLOAD_IN_CAPTURE));

        let bad_read = GraphCensus {
            memcpy_pinned_collective: 4,
            memcpy_to_host: 1,
            ..Default::default()
        };
        assert_eq!(bad_read.refusal(), Some(REASON_HOST_READ_IN_CAPTURE));

        // Plain census without pinned collectives omits the extra field in `describe()`.
        let plain = GraphCensus {
            nodes: 2,
            kernels: 2,
            ..Default::default()
        };
        assert!(!plain.describe().contains("pinned_collective="));
    }

    /// Off (the default), and on a non-CUDA model: the runner is a pass-through that names why,
    /// once per runner, and the wrapped model sees every step.
    #[test]
    fn runner_is_a_named_pass_through_when_off_or_off_device() {
        let model = counter();
        let runner = GraphRunner::new(&model);
        let mut cache = runner.new_cache_for(8, 0).unwrap();
        {
            let _guard = cuda_graphs_policy_guard(Some(false));
            let start = graph_tally();
            let out = runner
                .forward_step(&mut cache, StepRequest::last(&[1, 2]))
                .unwrap();
            assert_eq!(out.logits.dims(), &[1, 4]);
            assert_eq!(model.steps.get(), 1);
            assert_eq!(cache.len(), 2);
            let tally = graph_tally().since(&start);
            assert_eq!(tally.eager, 1);
            assert_eq!(tally.replayed, 0);
            assert_eq!(tally.fallback_reason, Some(REASON_DISABLED));
            assert_eq!(runner.refusal(), Some(REASON_DISABLED));
            assert_eq!(runner.captured_graphs(), 0);
            assert_eq!(runner.workspace(), GraphWorkspace::default());
        }
        {
            let _guard = cuda_graphs_policy_guard(Some(true));
            // A new cache resets the runner, so the refusal is re-evaluated.
            let mut cache = runner.new_cache_for(8, 0).unwrap();
            assert_eq!(runner.refusal(), None);
            let start = graph_tally();
            runner
                .forward_step(&mut cache, StepRequest::last(&[3]))
                .unwrap();
            let expected = if cfg!(feature = "cuda") {
                REASON_NOT_CUDA
            } else {
                REASON_CUDA_FEATURE_OFF
            };
            assert_eq!(graph_tally().since(&start).fallback_reason, Some(expected));
            assert_eq!(runner.refusal(), Some(expected));
            assert_eq!(runner.vocab_size(), 4);
            assert!(runner.device().is_cpu());
            assert_eq!(runner.attn_formulation(&cache), AttnFormulation::Gqa);
            assert_eq!(runner.model().vocab, 4);
        }
    }

    /// The runner drives the token-at-a-time driver and the engine exactly like the bare model
    /// (CPU: every step is a named eager step).
    #[test]
    fn driver_and_engine_through_the_runner_match_the_bare_model() {
        use crate::decode::cancel::CancelFlag;
        use crate::decode::engine::{generate_speculative, NoProposer, SpeculativePrompt};
        use crate::decode::step::generate_step;
        use crate::decode::stream::GenerationConfig;
        let _guard = cuda_graphs_policy_guard(Some(true));
        let model = counter();
        let runner = GraphRunner::new(&model);
        let cfg = GenerationConfig {
            max_new_tokens: 6,
            seed: Some(1),
            ..Default::default()
        };
        let (bare, _) =
            generate_step(&model, &[1, 2], &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        let (wrapped, record) = generate_step(
            &runner,
            &[1, 2],
            &cfg,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(bare.tokens, wrapped.tokens);
        assert_eq!(record.cuda_graphs.eager, 6);
        assert_eq!(record.cuda_graphs.replayed, 0);
        assert!(record.cuda_graphs.fallback_reason.is_some());
        assert_eq!(record.cuda_graphs.label(), "eager");
        let run = generate_speculative(
            &runner,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&[1, 2]),
            &cfg,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(run.output.tokens, bare.tokens);
        assert_eq!(run.record.cuda_graphs.label(), "eager");
    }
}

/// The story's POC experiments (sc-24134, step 0): what candle @ `1e6aa85e` on cudarc 0.19 can
/// and cannot do inside a stream capture, plus the runner end to end on a synthetic step model
/// built from capturable ops only. They run on the CUDA lane and are the record behind the
/// module docs; each prints its finding.
#[cfg(all(test, feature = "cuda"))]
// Every `unsafe` block here carries the invariant it relies on (sc-27399, sc-27400).
#[warn(clippy::undocumented_unsafe_blocks)]
mod cuda_tests {
    use super::cuda::{bit_identical, capture, Abandoned, PADDED_STEPS};
    use super::*;
    use crate::decode::cancel::CancelFlag;
    use crate::decode::engine::{
        generate_speculative, DraftSampler, Drafts, NoProposer, Proposal, ProposeContext, Proposer,
        SpeculativePrompt,
    };
    use crate::decode::proposers::MtpProposer;
    use crate::decode::step::generate_step;
    use crate::decode::stream::GenerationConfig;
    use crate::primitives::decode_cache::CacheMemory;
    use crate::primitives::rope::rms_norm_rope;
    use candle_core::cuda_backend::cudarc::driver::sys;
    use candle_core::{DType, Device};
    use core_llm::ProposerKind;
    use std::cell::Cell;

    /// A capturable device the way a graphs-on deployment gets one: the switch on when
    /// `select_device` runs, so the model gets its own stream with cudarc's event tracking off.
    /// The returned guard keeps the switch on — and serializes the tests that capture — for
    /// the whole test; bind it first so it is dropped last.
    fn device() -> Option<(CudaGraphsPolicyGuard, Device, candle_core::CudaDevice)> {
        let guard = cuda_graphs_policy_guard(Some(true));
        match crate::device::select_device() {
            Ok(Device::Cuda(d)) if !d.cuda_stream().cu_stream().is_null() => {
                Some((guard, Device::Cuda(d.clone()), d))
            }
            Ok(Device::Cuda(_)) => {
                eprintln!(
                    "skipping: the legacy stream was selected (CANDLE_LLM_CUDA_STREAM, flash-attn)"
                );
                None
            }
            _ => {
                eprintln!("skipping: no CUDA device");
                None
            }
        }
    }

    /// The device's graph-memory reservation now.
    fn reserved(dev: &candle_core::CudaDevice) -> u64 {
        super::cuda::reserved_graph_mem(dev).expect("the graph-memory attribute")
    }

    fn greedy(max_new_tokens: usize) -> GenerationConfig {
        let mut config = GenerationConfig {
            max_new_tokens,
            seed: Some(0),
            stop_tokens: Vec::new(),
            ..Default::default()
        };
        config.sampling.temperature = 0.0;
        config
    }

    /// The device `select_device` builds with the switch on is refused by name when it cannot
    /// be captured: in a `flash-attn` build (always the legacy stream) as `flash_attn_stream`,
    /// otherwise not at all at the capability check (the own stream).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_flash_attn_build_is_refused_by_name() {
        let _guard = cuda_graphs_policy_guard(Some(true));
        let Ok(device @ Device::Cuda(_)) = crate::device::select_device() else {
            eprintln!("skipping: no CUDA device");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:2261 (a_flash_attn_build_is_refused_by_name): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let runner = GraphRunner::new(&model);
        let (_, record) = generate_step(
            &runner,
            &PROMPT,
            &greedy(4),
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        eprintln!(
            "[runner] select_device, switch on: {}",
            record.cuda_graphs.describe()
        );
        if cfg!(feature = "flash-attn") {
            assert_eq!(
                record.cuda_graphs.fallback_reason,
                Some(REASON_FLASH_ATTN_STREAM)
            );
            assert_eq!(runner.captured_graphs(), 0);
        } else {
            assert_eq!(record.cuda_graphs.fallback_reason, None);
            assert_eq!(runner.captured_graphs(), 1);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::a_flash_attn_build_is_refused_by_name");
    }

    // ---- POC experiments ----

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn poc_allocator_is_stream_ordered_and_the_stream_is_capturable() {
        let Some((_guard, _, dev)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:2295 (poc_allocator_is_stream_ordered_and_the_stream_is_capturable): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        eprintln!(
            "[poc] has_async_alloc = {} (cudarc 0.19 CudaStream::alloc -> cuMemAllocAsync); event tracking = {}",
            ctx.has_async_alloc(),
            ctx.is_managing_stream_synchronization()
        );
        assert!(ctx.has_async_alloc());
        assert!(!ctx.is_managing_stream_synchronization());
        let reserved = super::cuda::graph_mem_attribute(
            &dev,
            sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
        );
        eprintln!("[poc] graph reserved mem now = {reserved:?}");
        let (recorded, ()) =
            capture(&dev, || Ok(())).unwrap_or_else(|Abandoned(r)| panic!("empty capture: {r}"));
        assert_eq!(recorded.census().nodes, 0);
        // The legacy NULL stream (`Device::new_cuda`) refuses capture: the reason the device
        // selector builds the model on its own stream.
        let Ok(Device::Cuda(legacy)) = crate::device::new_cuda_for_test() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:2317 (poc_allocator_is_stream_ordered_and_the_stream_is_capturable): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        match capture(&legacy, || Ok(())) {
            Err(Abandoned(reason)) => {
                eprintln!("[poc] capture on the legacy NULL stream -> {reason}")
            }
            Ok(_) => panic!("the legacy stream must not be capturable"),
        }
        // The runner refuses it by name before any capture.
        let model = Synthetic::new(&Device::Cuda(legacy), None);
        let runner = GraphRunner::new(&model);
        let (out, record) = generate_step(
            &runner,
            &PROMPT,
            &greedy(4),
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(out.tokens.len(), 4);
        assert_eq!(
            record.cuda_graphs.fallback_reason,
            Some(REASON_LEGACY_STREAM)
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::poc_allocator_is_stream_ordered_and_the_stream_is_capturable");
    }

    /// The core experiment: contiguous candle ops (a cuBLAS matmul, a softmax, an affine, a
    /// fused nvrtc kernel compiled outside the capture, `slice_set`) capture, allocate their
    /// temporaries as graph memory nodes freed inside the graph, and replay bit-exactly at new
    /// inputs; adding one `index_select` puts a host-sourced memcpy node in the graph, which the
    /// census refuses before anything is launched.
    #[test]
    fn poc_contiguous_ops_replay_bit_exact_and_index_select_is_refused() {
        let Some((_guard, device, dev)) = device() else {
            return;
        };
        let (rows, n) = (4usize, 64usize);
        let w = Tensor::arange(0f32, (n * n) as f32, &device)
            .unwrap()
            .affine(0.001, -1.0)
            .unwrap()
            .cos()
            .unwrap()
            .reshape((n, n))
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let norm_w = Tensor::ones(n, DType::BF16, &device).unwrap();
        let cos = Tensor::ones((1, rows, n), DType::BF16, &device).unwrap();
        let sin = Tensor::zeros((1, rows, n), DType::BF16, &device).unwrap();
        let idx = Tensor::new(&[1u32, 2, 3, 4], &device).unwrap();
        let step = |x: &Tensor, with_gather: bool| -> Result<Tensor> {
            let y = x.matmul(&w)?;
            let y = candle_nn::ops::softmax_last_dim(&y)?.affine(2.0, 0.5)?;
            let y = y.reshape((1, rows, 1, n))?;
            let y = rms_norm_rope(&y, &norm_w, 1e-6, &cos, &sin, false)?.reshape((rows, n))?;
            if with_gather {
                Ok((y + w.index_select(&idx, 0)?)?)
            } else {
                Ok(y)
            }
        };
        let input = |phase: f32| {
            Tensor::arange(0f32, (rows * n) as f32, &device)
                .unwrap()
                .affine(0.05, phase as f64)
                .unwrap()
                .sin()
                .unwrap()
                .reshape((rows, n))
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let x_stage = Tensor::zeros((rows, n), DType::BF16, &device).unwrap();
        let out_stage = Tensor::zeros((rows, n), DType::BF16, &device).unwrap();
        x_stage.slice_set(&input(0.0), 0, 0).unwrap();
        let _ = step(&x_stage, false).unwrap(); // warm-up: compiles the fused kernel
        let (recorded, ()) = capture(&dev, || {
            let y = step(&x_stage, false)?;
            out_stage.slice_set(&y, 0, 0)?;
            Ok(())
        })
        .unwrap_or_else(|Abandoned(reason)| panic!("capture abandoned: {reason}"));
        let census = recorded.census();
        eprintln!("[poc] contiguous step census: {}", census.describe());
        assert_eq!(census.refusal(), None);
        assert!(census.kernels >= 4);
        assert!(census.mem_allocs > 0 && census.mem_allocs == census.mem_frees);
        let graph = recorded
            .instantiate()
            .unwrap_or_else(|Abandoned(reason)| panic!("instantiate: {reason}"));
        for phase in [0.7f32, 2.1] {
            let x = input(phase);
            let eager = step(&x, false).unwrap();
            x_stage.slice_set(&x, 0, 0).unwrap();
            graph.launch().unwrap();
            assert!(
                bit_identical(&out_stage, &eager).unwrap(),
                "replay at phase {phase} is not bit-identical to eager"
            );
        }
        let used = super::cuda::graph_mem_attribute(
            &dev,
            sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT,
        );
        eprintln!("[poc] contiguous step: 2 replays bit-exact; graph used mem after = {used:?}");

        // The same step plus one `index_select`: candle uploads the index layout from a host Vec.
        let (recorded, ()) = capture(&dev, || {
            let y = step(&x_stage, true)?;
            out_stage.slice_set(&y, 0, 0)?;
            Ok(())
        })
        .unwrap_or_else(|Abandoned(reason)| panic!("capture abandoned: {reason}"));
        let census = recorded.census();
        eprintln!("[poc] + index_select census: {}", census.describe());
        assert_eq!(census.refusal(), Some(REASON_HOST_UPLOAD_IN_CAPTURE));
        assert!(census.memcpy_from_host >= 1);
    }

    /// A pageable host upload (`Tensor::from_vec`) inside a capture is refused, and a
    /// device->host read (`to_vec`) is recorded as a memcpy node into a host buffer that no
    /// longer exists — the census names both before any launch.
    #[test]
    fn poc_host_traffic_inside_capture_is_named() {
        let Some((_guard, device, dev)) = device() else {
            return;
        };
        let upload = capture(&dev, || {
            let t = Tensor::from_vec(vec![1f32, 2.0, 3.0], 3, &device)?;
            let _ = t.affine(2.0, 0.0)?;
            Ok(())
        });
        let upload_reason = match upload {
            Err(Abandoned(reason)) => reason,
            Ok((recorded, ())) => recorded.census().refusal().unwrap_or("captured"),
        };
        eprintln!("[poc] pageable host->device upload inside capture -> {upload_reason}");
        assert!(
            upload_reason == REASON_HOST_UPLOAD_IN_CAPTURE
                || upload_reason == REASON_CAPTURE_INVALIDATED
        );
        let staged = Tensor::new(&[1f32, 2.0, 3.0], &device).unwrap();
        let read = capture(&dev, || {
            let doubled = staged.affine(2.0, 0.0)?;
            let _ = doubled.to_vec1::<f32>()?;
            Ok(())
        });
        let read_reason = match read {
            Err(Abandoned(reason)) => reason,
            Ok((recorded, ())) => recorded.census().refusal().unwrap_or("captured"),
        };
        eprintln!("[poc] device->host read inside capture -> {read_reason}");
        assert_eq!(read_reason, REASON_HOST_READ_IN_CAPTURE);
        // After a refused capture the stream is usable again.
        let ok = staged.affine(3.0, 0.0).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(ok, vec![3.0, 6.0, 9.0]);
    }

    /// Op-by-op capture diagnostic (evidence only): captures one candle op at a time — `POC_OP`
    /// names one of `matmul|softmax|index_select|rope|affine|slice_set|transpose|broadcast_add|
    /// sum`, unset runs them all — reports its census, and replays the ones the census accepts
    /// (bit-exact against eager).
    #[test]
    #[ignore = "evidence only: the per-op census behind the module docs (POC_OP selects one op)"]
    fn poc_single_op_census() {
        let Some((_guard, device, dev)) = device() else {
            return;
        };
        let ops: Vec<String> = match std::env::var("POC_OP") {
            Ok(op) => vec![op],
            Err(_) => [
                "matmul",
                "softmax",
                "index_select",
                "rope",
                "affine",
                "slice_set",
                "transpose",
                "broadcast_add",
                "sum",
            ]
            .map(String::from)
            .to_vec(),
        };
        let (rows, n) = (4usize, 64usize);
        let x = Tensor::arange(0f32, (rows * n) as f32, &device)
            .unwrap()
            .affine(0.05, 0.3)
            .unwrap()
            .sin()
            .unwrap()
            .reshape((rows, n))
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let w = Tensor::arange(0f32, (n * n) as f32, &device)
            .unwrap()
            .affine(0.001, -1.0)
            .unwrap()
            .cos()
            .unwrap()
            .reshape((n, n))
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let idx = Tensor::new(&[1u32, 2, 3, 4], &device).unwrap();
        let row = Tensor::ones((1, n), DType::BF16, &device).unwrap();
        let norm_w = Tensor::ones(n, DType::BF16, &device).unwrap();
        let cos = Tensor::ones((1, rows, n), DType::BF16, &device).unwrap();
        let sin = Tensor::zeros((1, rows, n), DType::BF16, &device).unwrap();
        for op in &ops {
            let step = |x: &Tensor| -> Result<Tensor> {
                Ok(match op.as_str() {
                    "matmul" => x.matmul(&w)?,
                    "softmax" => candle_nn::ops::softmax_last_dim(x)?,
                    "index_select" => w.index_select(&idx, 0)?,
                    "rope" => rms_norm_rope(
                        &x.reshape((1, rows, 1, n))?,
                        &norm_w,
                        1e-6,
                        &cos,
                        &sin,
                        false,
                    )?
                    .reshape((rows, n))?,
                    "affine" => x.affine(2.0, 1.0)?,
                    "slice_set" => x.clone(),
                    "transpose" => x.t()?.contiguous()?.t()?.contiguous()?,
                    "broadcast_add" => x.broadcast_add(&row)?,
                    "sum" => x.sum_keepdim(1)?.broadcast_as((rows, n))?.contiguous()?,
                    other => panic!("unknown POC_OP {other}"),
                })
            };
            let out_stage = Tensor::zeros((rows, n), DType::BF16, &device).unwrap();
            let eager = step(&x).unwrap();
            let (recorded, ()) = capture(&dev, || {
                let y = step(&x)?;
                out_stage.slice_set(&y, 0, 0)?;
                Ok(())
            })
            .unwrap_or_else(|Abandoned(reason)| panic!("capture abandoned: {reason}"));
            let census = recorded.census();
            eprintln!("[poc] op {op}: census {}", census.describe());
            if census.refusal().is_some() {
                continue;
            }
            let graph = recorded
                .instantiate()
                .unwrap_or_else(|Abandoned(reason)| panic!("instantiate: {reason}"));
            graph.launch().unwrap();
            let identical = bit_identical(&out_stage, &eager).unwrap();
            eprintln!("[poc] op {op}: replayed, bit-identical = {identical}");
            assert!(identical, "{op}");
        }
    }

    // ---- The runner end to end on a synthetic, capturable step model ----

    /// A recurrent step model built only from capturable ops: an `[1, n]` state at a stable
    /// address, updated in place (`slice_set`), a per-token row mixed in through cuBLAS
    /// matmuls on contiguous operands, logits through one more matmul. No positions (the
    /// state *is* the history), no gathers, no broadcasts: what candle can replay today.
    struct Synthetic {
        device: Device,
        n: usize,
        vocab: usize,
        /// `[1, n]`: the constant mix-in every token gets.
        w_in: Tensor,
        /// `[1, n]`: the row every token's id scales.
        w_id: Tensor,
        /// `[n, vocab]`.
        w_out: Tensor,
        /// Optional misbehaviour for the fallback tests.
        misbehave: Cell<Option<&'static str>>,
        steps: Cell<u64>,
    }

    struct SyntheticCache {
        state: Tensor,
        len: i32,
        /// `(position, copy of the state at that position)`, newest last.
        checkpoints: Vec<(i32, Tensor)>,
        forgetful: bool,
        support: std::result::Result<(), &'static str>,
        /// The fallback test: keep a fresh tensor from every step (an escaping allocation).
        kept: Vec<Tensor>,
        staged: Cell<u32>,
    }

    impl SyntheticCache {
        fn checkpoint(&mut self) -> Result<()> {
            if capturing() || self.forgetful {
                // A real stable-address cache writes its checkpoint into a preallocated ring
                // slot; this mock skips the copy inside a capture (the staging before it and the
                // runner's `replay_advance` take the checkpoint outside it).
                return Ok(());
            }
            if self.checkpoints.last().is_some_and(|(p, _)| *p == self.len) {
                return Ok(());
            }
            let copy = self.state.copy()?;
            self.checkpoints.push((self.len, copy));
            if self.checkpoints.len() > 8 {
                self.checkpoints.remove(0);
            }
            Ok(())
        }
    }

    impl DecodeCache for SyntheticCache {
        fn len(&self) -> i32 {
            self.len
        }
        fn rollback_to(&mut self, n: i32) -> Result<()> {
            if n == self.len {
                return Ok(());
            }
            if n > self.len || n < 0 {
                return Err(crate::error::Error::Msg(format!(
                    "rollback to {n} past {}",
                    self.len
                )));
            }
            let Some(at) = self.checkpoints.iter().rposition(|(p, _)| *p == n) else {
                return Err(crate::error::Error::RollbackUnavailable {
                    n,
                    have: self.checkpoints.iter().map(|(p, _)| *p).collect(),
                });
            };
            // Restore in place: the state's address never changes.
            let (_, saved) = &self.checkpoints[at];
            self.state.slice_set(saved, 0, 0)?;
            self.checkpoints.truncate(at + 1);
            self.len = n;
            Ok(())
        }
        fn can_take_back(&self, _: usize) -> bool {
            !self.forgetful
        }
        fn reset(&mut self) {
            self.len = 0;
            self.checkpoints.clear();
        }
        fn memory(&self) -> CacheMemory {
            CacheMemory {
                live_bytes: crate::primitives::decode_cache::tensor_bytes(&self.state),
                checkpoint_bytes: self
                    .checkpoints
                    .iter()
                    .map(|(_, t)| crate::primitives::decode_cache::tensor_bytes(t))
                    .sum(),
            }
        }
        fn graph_support(&self) -> std::result::Result<(), &'static str> {
            self.support
        }
        fn stage_positions(&mut self) -> Result<()> {
            if !capturing() {
                self.staged.set(self.staged.get() + 1);
            }
            self.checkpoint()
        }
        fn replay_advance(&mut self, n: usize) -> Result<()> {
            self.checkpoint()?;
            self.len += n as i32;
            Ok(())
        }
    }

    impl Synthetic {
        /// Longer than the runner captures, so the shape fallback is reachable.
        const MAX: usize = 32;

        fn new(device: &Device, misbehave: Option<&'static str>) -> Self {
            let (n, vocab) = (32usize, 24usize);
            let mk = |rows: usize, cols: usize, mul: f64, phase: f64| {
                Tensor::arange(0f32, (rows * cols) as f32, device)
                    .unwrap()
                    .affine(mul, phase)
                    .unwrap()
                    .sin()
                    .unwrap()
                    .reshape((rows, cols))
                    .unwrap()
            };
            Self {
                device: device.clone(),
                n,
                vocab,
                w_in: mk(1, n, 0.37, 0.1),
                w_id: mk(1, n, 0.11, 0.9).affine(0.05, 0.0).unwrap(),
                w_out: mk(n, vocab, 0.23, 0.4),
                misbehave: Cell::new(misbehave),
                steps: Cell::new(0),
            }
        }
    }

    impl StepModel for Synthetic {
        type Cache = SyntheticCache;

        fn new_cache(&self) -> SyntheticCache {
            SyntheticCache {
                state: Tensor::zeros((1, self.n), DType::F32, &self.device).unwrap(),
                len: 0,
                checkpoints: Vec::new(),
                forgetful: self.misbehave.get() == Some("forgetful"),
                support: match self.misbehave.get() {
                    Some("declared") => Err("mock_cache_declared_unstable"),
                    _ => Ok(()),
                },
                kept: Vec::new(),
                staged: Cell::new(0),
            }
        }

        fn device(&self) -> &Device {
            &self.device
        }

        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn forward_step(
            &self,
            cache: &mut SyntheticCache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            self.steps.set(self.steps.get() + 1);
            cache.stage_positions()?;
            cache.checkpoint()?;
            let m = request.len()?;
            if m == 0 || m > Self::MAX {
                return Err(crate::error::Error::Msg("synthetic: bad step size".into()));
            }
            // `[M, 1]` ids as f32 (a reshape of the contiguous `[1, M]`). Rows chain through the
            // recurrence one at a time — every row is the same op sequence a single-token step
            // runs, so an `M`-token step equals `M` single steps bit for bit (what the engine's
            // verify relies on). All operands are contiguous: no layout upload anywhere.
            let ids = request.tokens.ids(&self.device)?;
            let ids_col = ids.to_dtype(DType::F32)?.reshape((m, 1))?;
            let mix = &self.w_in; // [1, n]
            let mut prev = cache.state.clone();
            let mut rows = Vec::with_capacity(m);
            for i in 0..m {
                let token_row = __model_proof_output!(ids_col.narrow(0, i, 1)?.matmul(&self.w_id))?; // [1, n]
                let row = ((token_row + mix)? + &prev)?.tanh()?;
                rows.push(row.clone());
                prev = row;
            }
            let h = if m == 1 {
                rows[0].clone()
            } else {
                Tensor::cat(&rows.iter().collect::<Vec<_>>(), 0)? // [M, n], a copy2d per row
            };
            match self.misbehave.get() {
                Some("host_read") => {
                    // A model that reads the device during its step (a router); noted like every
                    // host transfer this crate issues.
                    crate::primitives::host_sync::note_host_sync();
                    let _ = h.to_vec2::<f32>()?;
                }
                Some("escape") => {
                    // A fresh tensor kept by the cache: an allocation the graph would own but
                    // never free. (Kept in a list, never replaced: freeing a tensor allocated
                    // *before* the capture inside it fails the step outright on this rev —
                    // `cuMemFreeAsync` returns INVALID_VALUE, named `step_failed_in_capture` —
                    // which is what the S1 hybrid cache's replaced DeltaNet state would do.)
                    cache.kept.push(h.affine(1.0, 0.0)?);
                }
                _ => {}
            }
            // A Rust-side scalar folded into a kernel argument (what a model with host-side
            // positions does): the capture bakes in the position it was recorded at, so the
            // first replay at a new position disagrees with eager.
            let h = match self.misbehave.get() {
                Some("scalar") => h.affine(1.0, f64::from(cache.len) * 0.25)?,
                _ => h,
            };
            let last = h.narrow(0, m - 1, 1)?; // contiguous row
            cache.state.slice_set(&last, 0, 0)?;
            cache.len += m as i32;
            let logits = match request.scope {
                LogitsScope::Last => __model_proof_output!(last.matmul(&self.w_out))?, // [1, vocab]
                LogitsScope::All => {
                    __model_proof_output!(h.matmul(&self.w_out))?.reshape((1, m, self.vocab))?
                }
            };
            let hidden = request
                .want_hidden
                .then(|| h.reshape((1, m, self.n)))
                .transpose()?;
            Ok(StepOutput { logits, hidden })
        }
    }

    /// Proposes `k` drafts after `cur` (host ids) from a known greedy continuation, corrupting
    /// every second one, so the engine's `K + 1`-token verify steps see both acceptances and
    /// rejections (and roll back).
    struct FixedDrafts {
        k: usize,
        vocab: i32,
        prompt_len: usize,
        continuation: Vec<i32>,
    }

    impl Proposer for FixedDrafts {
        fn kind(&self) -> ProposerKind {
            ProposerKind::PromptLookup
        }
        fn warm(&mut self, _: &[i32], _: Option<&Tensor>) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            ctx: &ProposeContext<'_>,
            _: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            let k = self.k.min(ctx.max_drafts);
            let at = ctx.history.len() - self.prompt_len;
            let drafts = (0..k)
                .map(|i| {
                    let truth = self.continuation.get(at + i).copied().unwrap_or(0);
                    if i % 2 == 1 {
                        (truth + 1) % self.vocab
                    } else {
                        truth
                    }
                })
                .collect();
            Ok(Proposal {
                drafts: Some(Drafts::Host(drafts)),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }
        fn commit(&mut self, _: i32, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
            Ok(())
        }
    }

    const PROMPT: [i32; 5] = [3, 7, 11, 2, 7];

    /// Speculation off: the runner captures the 1-token decode step, verifies it twice and
    /// replays it for the rest of the request, token-identical to the bare model.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn synthetic_decode_through_the_runner_is_token_identical_and_replays() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:2861 (synthetic_decode_through_the_runner_is_token_identical_and_replays): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let config = greedy(40);
        let (bare, _) = generate_step(
            &model,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        let runner = GraphRunner::new(&model);
        let steps_before = model.steps.get();
        let (wrapped, record) = generate_step(
            &runner,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(
            wrapped.tokens, bare.tokens,
            "graph replay diverged from eager"
        );
        assert_eq!(wrapped.tokens.len(), 40);
        let tally = record.cuda_graphs;
        eprintln!("[runner] synthetic decode: {}", tally.describe());
        assert_eq!(tally.captured, 1, "one graph for the 1-token shape");
        // Prefill (5 tokens, eager) + warm-up + the capture step and the verified first replay (each
        // compared with an eager step): 4 eager executions; the verified replay and the other 36
        // decode steps replay.
        assert_eq!(tally.eager, 4);
        assert_eq!(tally.replayed, 37);
        assert_eq!(tally.fallback_reason, None);
        assert_eq!(tally.label(), "mixed");
        assert_eq!(runner.captured_graphs(), 1);
        assert_eq!(runner.refusal(), None);
        let census = runner.last_census().unwrap();
        eprintln!(
            "[runner] synthetic 1-token step census: {}",
            census.describe()
        );
        assert_eq!(census.refusal(), None);
        // Model calls: prefill, warm-up, the capture step (the recording and the eager step) and the
        // verified replay's eager step; replays never call the model.
        let eager_calls = model.steps.get() - steps_before;
        assert_eq!(
            eager_calls,
            1 + 1 + 2 + 1,
            "eager model calls through the runner"
        );
        let workspace = runner.workspace();
        eprintln!("[runner] workspace: {workspace:?}");
        assert!(workspace.staging_bytes > 0);
        assert_eq!(
            workspace.staging_bytes,
            4 + model.vocab * 4,
            "ids [1,1] u32 + logits [1, vocab] f32"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::synthetic_decode_through_the_runner_is_token_identical_and_replays");
    }

    /// MTP-style speculation with K = 3: the engine's 4-token verify steps (all-position logits,
    /// device ids) and its rollbacks run through captured graphs, token-identical to the bare
    /// model through the same engine.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn synthetic_speculative_k3_through_the_runner_is_token_identical_and_replays() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:2933 (synthetic_speculative_k3_through_the_runner_is_token_identical_and_replays): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let config = greedy(48);
        let (greedy_run, _) = generate_step(
            &model,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        let proposer = || FixedDrafts {
            k: 3,
            vocab: 24,
            prompt_len: PROMPT.len(),
            continuation: greedy_run.tokens.clone(),
        };
        let bare = generate_speculative(
            &model,
            &mut proposer(),
            SpeculativePrompt::Tokens(&PROMPT),
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(bare.output.tokens, greedy_run.tokens);
        let runner = GraphRunner::new(&model);
        let wrapped = generate_speculative(
            &runner,
            &mut proposer(),
            SpeculativePrompt::Tokens(&PROMPT),
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(wrapped.output.tokens, bare.output.tokens);
        assert_eq!(wrapped.output.tokens.len(), 48);
        assert_eq!(wrapped.stats.proposed, bare.stats.proposed);
        assert_eq!(wrapped.stats.accepted, bare.stats.accepted);
        assert!(
            bare.stats.accepted < bare.stats.proposed,
            "the fixture must reject drafts"
        );
        assert!(bare.stats.accepted > 0, "the fixture must accept drafts");
        let tally = wrapped.record.cuda_graphs;
        eprintln!(
            "[runner] synthetic K=3: {} (verify steps {}, forwards {})",
            tally.describe(),
            wrapped.stats.verify_steps,
            wrapped.stats.forwards
        );
        assert!(tally.captured >= 1, "the 4-token verify shape is captured");
        assert!(tally.replayed > 0, "verify steps replay");
        assert_eq!(tally.fallback_reason, None);
        // The bare engine pays one sync per verify step (AC2 of S2); through the runner the two
        // bit-exact self-checks of every captured shape each cost one more, exactly, and only
        // at capture / verification time.
        assert_eq!(bare.record.host_syncs_per_verify_step(), Some(1.0));
        assert_eq!(
            wrapped.record.verify_host_syncs,
            wrapped.stats.verify_steps as u64 + 2 * tally.captured,
            "one sync per verify step plus two self-checks per captured shape"
        );
        // Speculation off through the engine equals the token-at-a-time driver.
        let plain = generate_speculative(
            &runner,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&PROMPT),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(plain.output.tokens, wrapped.output.tokens);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::synthetic_speculative_k3_through_the_runner_is_token_identical_and_replays");
    }

    /// Every fallback is named and never fails the request: a cache that declares itself
    /// unstable, one that cannot take a step back, a step that reads the device during capture, a
    /// step whose allocation escapes the graph, a step that bakes a Rust-side scalar into the capture
    /// (caught by the first replay's self-check). Each request finishes token-identical to the same
    /// model run bare, on the same device, with no graph kept.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn synthetic_misbehaviour_falls_back_with_a_named_reason() {
        let Some((_guard, _, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3027 (synthetic_misbehaviour_falls_back_with_a_named_reason): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let config = greedy(24);
        // (misbehaviour, reason, graph launches: the first-replay check's own replay)
        for (misbehaviour, expected, launches) in [
            ("declared", "mock_cache_declared_unstable", 0),
            ("forgetful", REASON_ROLLBACK_UNAVAILABLE, 0),
            ("host_read", REASON_SYNC_IN_CAPTURE, 0),
            ("escape", REASON_ALLOCATION_ESCAPED_CAPTURE, 0),
            ("scalar", REASON_REPLAY_MISMATCH, 1),
        ] {
            // A device per case: the `escape` mock cache keeps the tensor its recording made
            // outside any rollback, and freeing that never-backed address when the cache drops
            // leaves an error on the device's context for its next op.
            let device = crate::device::select_device().unwrap();
            let bare = generate_step(
                &Synthetic::new(&device, Some(misbehaviour)),
                &PROMPT,
                &config,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap()
            .0
            .tokens;
            let model = Synthetic::new(&device, Some(misbehaviour));
            let runner = GraphRunner::new(&model);
            let (out, record) = generate_step(
                &runner,
                &PROMPT,
                &config,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            eprintln!("[runner] {misbehaviour}: {}", record.cuda_graphs.describe());
            if let Some(census) = runner.last_census() {
                eprintln!("[runner] {misbehaviour} census: {}", census.describe());
            }
            assert_eq!(out.tokens, bare, "{misbehaviour}: tokens changed");
            assert_eq!(
                record.cuda_graphs.replayed, launches,
                "{misbehaviour}: graph launches"
            );
            assert_eq!(
                record.cuda_graphs.captured, 0,
                "{misbehaviour}: no graph passed both checks"
            );
            assert_eq!(
                record.cuda_graphs.fallback_reason,
                Some(expected),
                "{misbehaviour}"
            );
            assert_eq!(runner.refusal(), Some(expected));
            assert!(runner.device().is_cuda(), "the device never changes");
            assert_eq!(runner.captured_graphs(), 0);
            if misbehaviour == "escape" {
                assert!(runner.last_census().unwrap().escaped_allocs >= 1);
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::synthetic_misbehaviour_falls_back_with_a_named_reason");
    }

    /// A step longer than the runner captures (a prefill) runs eager with the named reason
    /// `shape`; it is a per-step fallback, not a refusal, so later decode steps still capture.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn oversized_steps_are_named_shape_fallbacks() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3095 (oversized_steps_are_named_shape_fallbacks): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let runner = GraphRunner::new(&model);
        let mut cache = runner.new_cache_for(64, 0).unwrap();
        let long: Vec<i32> = (0..GraphRunner::<Synthetic>::MAX_CAPTURED_TOKENS as i32 + 1)
            .map(|i| i % 20)
            .collect();
        let start = graph_tally();
        let out = runner
            .forward_step(&mut cache, StepRequest::last(&long))
            .unwrap();
        let tally = graph_tally().since(&start);
        assert_eq!(out.logits.dims(), &[1, model.vocab]);
        assert_eq!(cache.len(), long.len() as i32);
        assert_eq!(tally.fallback_reason, Some(REASON_SHAPE));
        assert_eq!((tally.eager, tally.replayed), (1, 0));
        assert_eq!(
            runner.refusal(),
            None,
            "a shape fallback does not refuse the runner"
        );
        for t in [1, 2, 3, 4] {
            runner
                .forward_step(&mut cache, StepRequest::last(&[t]))
                .unwrap();
        }
        assert_eq!(runner.captured_graphs(), 1, "decode steps still capture");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::oversized_steps_are_named_shape_fallbacks");
    }

    /// A graph launch that fails mid-request: the replay's bookkeeping is rolled back, the step
    /// runs eager with the named reason `launch_failed`, the runner drops its graph, and every
    /// step's logits and the cache length stay identical to the bare model's.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_failed_launch_rolls_back_and_falls_back_eager() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3131 (a_failed_launch_rolls_back_and_falls_back_eager): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let runner = GraphRunner::new(&model);
        let mut cache = runner.new_cache_for(64, 0).unwrap();
        let mut bare = model.new_cache();
        let start = graph_tally();
        for (i, t) in [3i32, 7, 11, 2, 7, 5, 9, 4, 8, 6].into_iter().enumerate() {
            if i == 6 {
                // Step 0 (from an empty cache) runs plain eager, 1–2 warm up and capture, 3 is the
                // verified replay, 4–5 replay.
                assert_eq!(runner.captured_graphs(), 1);
                super::cuda::FAIL_NEXT_LAUNCH.with(|f| f.set(true));
            }
            let before = graph_tally();
            let graph = runner
                .forward_step(&mut cache, StepRequest::last(&[t]))
                .unwrap();
            if i == 6 {
                assert_eq!(
                    graph_tally().since(&before).fallback_reason,
                    Some(REASON_LAUNCH_FAILED),
                    "the failing step's reason"
                );
            }
            let eager = model
                .forward_step(&mut bare, StepRequest::last(&[t]))
                .unwrap();
            assert!(
                bit_identical(&graph.logits, &eager.logits).unwrap(),
                "step {i}: logits"
            );
            assert_eq!(cache.len(), bare.len(), "step {i}: cache length");
        }
        let tally = graph_tally().since(&start);
        eprintln!("[runner] failed launch: {}", tally.describe());
        assert_eq!(
            tally.replayed, 3,
            "the verified replay and two replays before the failure"
        );
        assert_eq!(runner.refusal(), Some(REASON_LAUNCH_FAILED));
        assert_eq!(runner.captured_graphs(), 0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::a_failed_launch_rolls_back_and_falls_back_eager");
    }

    /// A runner-wide refusal drops every graph the runner holds, not only the refused shape's:
    /// a verified 1-token graph is released (with its staging) when the 2-token shape is refused.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_refusal_drops_every_captured_shape() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3180 (a_refusal_drops_every_captured_shape): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let runner = GraphRunner::new(&model);
        let mut cache = runner.new_cache_for(64, 0).unwrap();
        for t in [3, 7, 11, 2] {
            runner
                .forward_step(&mut cache, StepRequest::last(&[t]))
                .unwrap();
        }
        assert_eq!(runner.captured_graphs(), 1);
        assert!(runner.workspace().staging_bytes > 0);
        // The 2-token shape keeps a fresh tensor from every step: its capture is refused.
        model.misbehave.set(Some("escape"));
        for pair in [[1, 2], [3, 4]] {
            runner
                .forward_step(&mut cache, StepRequest::last(&pair))
                .unwrap();
        }
        assert_eq!(runner.refusal(), Some(REASON_ALLOCATION_ESCAPED_CAPTURE));
        assert_eq!(
            runner.captured_graphs(),
            0,
            "the 1-token graph is dropped too"
        );
        assert_eq!(runner.workspace(), GraphWorkspace::default());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::a_refusal_drops_every_captured_shape");
    }

    /// A step that panics inside a capture still ends it: the stream leaves capture mode, the
    /// capture flag is cleared, and the device keeps working.
    #[test]
    fn a_panic_inside_the_capture_still_ends_it() {
        let Some((_guard, device, dev)) = device() else {
            return;
        };
        let x = Tensor::new(&[1f32, 2.0, 3.0], &device).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = capture(&dev, || -> Result<()> {
                let _doubled = x.affine(2.0, 0.0)?;
                panic!("a step panics inside the capture");
            });
        }));
        assert!(panicked.is_err());
        assert!(!capturing(), "the capture flag is cleared");
        // A failed query leaves `ACTIVE`, which the assertion rejects.
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE;
        // SAFETY: the device's live stream and a live out-parameter; the query only reads state.
        let _ = unsafe { sys::cuStreamIsCapturing(dev.cuda_stream().cu_stream(), &mut status) };
        assert_eq!(
            status,
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
            "the stream left capture mode"
        );
        // And the stream runs work again.
        x.affine(3.0, 0.0).unwrap().to_vec1::<f32>().unwrap();
    }

    /// Repeated independent requests must release graph allocations even when the final launch
    /// is still queued at drop. The former destroy -> trim -> synchronize order retained this
    /// reservation, leaving the next request's admission with artificially low free VRAM.
    #[test]
    fn dropping_in_flight_graphs_releases_their_memory_between_requests() {
        let Some((_guard, device, dev)) = device() else {
            return;
        };
        device.synchronize().unwrap();
        // SAFETY: a live device with its owning stream synchronized; only idle memory is trimmed.
        unsafe { sys::cuDeviceGraphMemTrim(dev.cuda_stream().context().cu_device()) };
        let baseline = reserved(&dev);
        for _ in 0..8 {
            let (recorded, ()) = capture(&dev, || {
                // Captured allocation/free nodes plus enough work for launch to outlive the
                // host's destroy calls. No model weights and no cross-request state.
                let stream = dev.cuda_stream();
                let mut ptr = 0;
                let bytes = 256 * 1024 * 1024;
                // SAFETY: capture is active on the live stream, `ptr` receives the graph-owned
                // allocation, all writes stay inside it and precede its stream-ordered free.
                unsafe {
                    assert_eq!(
                        sys::cuMemAllocAsync(&mut ptr, bytes, stream.cu_stream()),
                        sys::CUresult::CUDA_SUCCESS
                    );
                    for _ in 0..16 {
                        assert_eq!(
                            sys::cuMemsetD8Async(ptr, 0, bytes, stream.cu_stream()),
                            sys::CUresult::CUDA_SUCCESS
                        );
                    }
                    assert_eq!(
                        sys::cuMemFreeAsync(ptr, stream.cu_stream()),
                        sys::CUresult::CUDA_SUCCESS
                    );
                }
                Ok(())
            })
            .unwrap_or_else(|reason| panic!("capture failed: {}", reason.0));
            let graph = recorded
                .instantiate()
                .unwrap_or_else(|reason| panic!("instantiate failed: {}", reason.0));
            graph.launch().unwrap();
            drop(graph);
            assert_eq!(
                reserved(&dev),
                baseline,
                "the completed request retained graph memory"
            );
        }
    }

    /// Graph memory (E6): the runner reports the reservation its capture added to a trimmed
    /// pool, and gives it back — the pool is trimmed — when it drops its graphs.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn graph_memory_is_reported_and_trimmed_when_the_graphs_go() {
        let Some((_guard, device, dev)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3241 (graph_memory_is_reported_and_trimmed_when_the_graphs_go): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        // Earlier tests' graphs are gone (each trims as it goes); start from an empty pool.
        // SAFETY: the device of the live stream's context; the trim frees only unused pool memory.
        unsafe { sys::cuDeviceGraphMemTrim(dev.cuda_stream().context().cu_device()) };
        assert_eq!(reserved(&dev), 0, "no graph memory reserved at the start");
        let model = Synthetic::new(&device, None);
        let runner = GraphRunner::new(&model);
        generate_step(
            &runner,
            &PROMPT,
            &greedy(8),
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(runner.captured_graphs(), 1);
        let workspace = runner.workspace();
        eprintln!(
            "[runner] graph memory: {workspace:?}, device reserved {}",
            reserved(&dev)
        );
        assert!(
            workspace.graph_reserved_bytes > 0,
            "the capture's reservation is reported"
        );
        assert_eq!(workspace.graph_reserved_bytes as u64, reserved(&dev));
        runner.reset();
        assert_eq!(runner.workspace(), GraphWorkspace::default());
        assert_eq!(reserved(&dev), 0, "dropping the graphs trims the pool");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::graph_memory_is_reported_and_trimmed_when_the_graphs_go");
    }

    /// The production step models the runner wraps (sc-24441): a dense Qwen3 `CausalLm`, the
    /// Qwen3.5/3.8 hybrid and its attention-only shape, each on its own stream.
    fn production_models(device: &Device) -> Vec<(&'static str, ProductionModel)> {
        use crate::models::qwen35::tests::{text_model_attention_only_on, text_model_on};
        let (w, cfg) = crate::models::llama::tests::tiny_qwen3(64, false, device);
        vec![
            (
                "qwen3 dense",
                ProductionModel::Causal(
                    crate::models::CausalLm::from_weights(&w, "", cfg).unwrap(),
                ),
            ),
            (
                "qwen35 hybrid",
                ProductionModel::Qwen35(text_model_on(device).1),
            ),
            (
                "qwen35 attention-only",
                ProductionModel::Qwen35(text_model_attention_only_on(device).1),
            ),
        ]
    }

    enum ProductionModel {
        Causal(crate::models::CausalLm),
        Qwen35(crate::models::Qwen35Model),
    }

    /// One production model through the runner vs bare (see the test below).
    fn assert_production_model_captures<M: StepModel>(what: &str, model: &M, bare_host: &M) {
        let config = greedy(24);
        let prompt = [1i32, 7, 3, 42, 9];
        assert_eq!(model.graph_support(), Ok(()), "{what}: declared capturable");
        // Graphs off: the eager step, on the device-positions path.
        let (bare, bare_record) = generate_step(
            model,
            &prompt,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(bare.tokens.len(), 24);
        assert_eq!(bare_record.report(false).graph_path, "none");
        // The pre-change path (host positions, `sdpa_gqa` attention) emits the same greedy tokens.
        let (host_path, _) = generate_step(
            bare_host,
            &prompt,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(
            host_path.tokens, bare.tokens,
            "{what}: device vs host positions"
        );
        // Graphs on.
        let runner = GraphRunner::new(model);
        let (wrapped, record) = generate_step(
            &runner,
            &prompt,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        let tally = record.cuda_graphs;
        eprintln!("[runner] {what}: {}", tally.describe());
        assert_eq!(wrapped.tokens, bare.tokens, "{what}: graphs on vs off");
        assert_eq!(tally.fallback_reason, None, "{what}");
        assert_eq!(tally.captured, 1, "{what}: the 1-token decode shape");
        assert!(tally.replayed > 0, "{what}: decode steps replay");
        assert_eq!(runner.refusal(), None);
        let census = runner.last_census().expect("a capture was recorded");
        eprintln!("[runner] {what} 1-token step census: {}", census.describe());
        assert_eq!(
            census.memcpy_from_host, 0,
            "{what}: no host upload recorded"
        );
        assert_eq!(census.refusal(), None);
        let report = record.report(true);
        assert_eq!(report.graph_path, "captured", "{what}");
        assert_eq!(report.cuda_graphs.fallback_reason, None);

        // Speculative K = 3 through the runner: verify steps of 4 tokens, accepts and rejects
        // (with the rollbacks a hybrid serves from its ring), token-identical to the bare engine.
        let proposer = || FixedDrafts {
            k: 3,
            vocab: model.vocab_size() as i32,
            prompt_len: prompt.len(),
            continuation: bare.tokens.clone(),
        };
        let spec = |m: &dyn StepModel<Cache = M::Cache>| {
            generate_speculative(
                m,
                &mut proposer(),
                SpeculativePrompt::Tokens(&prompt),
                &config,
                3,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap()
        };
        let bare_spec = spec(model);
        let runner = GraphRunner::new(model);
        let graph_spec = spec(&runner);
        let tally = graph_spec.record.cuda_graphs;
        eprintln!(
            "[runner] {what} K=3: {} (accepted {} / proposed {})",
            tally.describe(),
            graph_spec.stats.accepted,
            graph_spec.stats.proposed
        );
        assert_eq!(
            graph_spec.output.tokens, bare_spec.output.tokens,
            "{what}: K=3"
        );
        assert_eq!(bare_spec.output.tokens, bare.tokens, "{what}: greedy-exact");
        assert!(bare_spec.stats.accepted < bare_spec.stats.proposed);
        assert_eq!(tally.fallback_reason, None, "{what}: K=3");
        assert!(
            tally.captured >= 1 && tally.replayed > 0,
            "{what}: verify replays"
        );
        assert_eq!(graph_spec.record.report(true).graph_path, "captured");
    }

    /// sc-24441 AC1 + AC2: with graphs on, a dense Qwen3 (`CausalLm`) and the Qwen3.5/3.8
    /// decoder (hybrid and attention-only) declare `graph_support() == Ok`, capture their decode
    /// step (no host upload in the census — the positions are device data and the layout
    /// parameters come from the vendored candle's cache), replay it, report
    /// `graph_path = captured`, and emit greedy tokens identical to graphs off — on the step
    /// driver and through `K = 3` verify steps. Graphs off, the device-positions path emits the
    /// same greedy tokens as the pre-change host-position path.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn production_decoders_capture_and_replay_token_identical() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3416 (production_decoders_capture_and_replay_token_identical): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let hosts = production_models(&device);
        for ((what, model), (_, host)) in production_models(&device).into_iter().zip(hosts) {
            match (model, host) {
                (ProductionModel::Causal(m), ProductionModel::Causal(mut h)) => {
                    assert!(m.device_positions(), "on by default on CUDA");
                    h.set_device_positions(false);
                    assert_production_model_captures(what, &m, &h);
                }
                (ProductionModel::Qwen35(m), ProductionModel::Qwen35(mut h)) => {
                    assert!(m.device_positions(), "on by default on CUDA");
                    h.set_device_positions(false);
                    assert_production_model_captures(what, &m, &h);
                }
                _ => unreachable!(),
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::production_decoders_capture_and_replay_token_identical");
    }

    /// Qwen4's token embedding and n-gram tables are in system memory. Its steps are captured and
    /// replayed all the same, the verify steps of an MTP head's drafts too.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_qwen4_step_replays_with_its_embedding_in_system_memory() {
        use crate::models::qwen35::qwen4::tests::with_head;
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("no capturable CUDA device");
            return;
        };
        let (model, _) = with_head(&device, DType::F32, 12);
        let (mut host, _) = with_head(&device, DType::F32, 12);
        host.set_device_positions(false);
        assert_production_model_captures("qwen4", &model, &host);
        drop((model, host));

        // In bf16, as a GPU computes: the replayed steps give what the same eager steps do. After the
        // longer prompt they outgrow the 1,024 positions they work over, and the runner records them
        // again unless they read all before them on both sides.
        let long: Vec<i32> = (0..1_096).map(|i| (i * 37 + 11) % 249).collect();
        for (budget, prompt, new) in [12, 1024, 2048].into_iter().flat_map(|budget| {
            [
                (budget, &[1, 7, 3, 42, 9][..], 24),
                (budget, &long[..980], 60),
            ]
        }) {
            let (model, head) = with_head(&device, DType::BF16, budget);
            let decode = |model: &dyn StepModel<Cache = crate::models::Qwen35Cache>, k: usize| {
                let mut none = NoProposer;
                let mut mtp = MtpProposer::new(&head);
                let proposer: &mut dyn Proposer = if k == 0 { &mut none } else { &mut mtp };
                generate_speculative(
                    model,
                    proposer,
                    SpeculativePrompt::Tokens(prompt),
                    &greedy(new),
                    k,
                    &CancelFlag::new(),
                    &mut |_| {},
                    None,
                )
                .unwrap()
            };
            for drafts in [0, 3] {
                let what = format!(
                    "qwen4 bf16, {budget} tokens attended, {drafts} MTP drafts, prompt of {}",
                    prompt.len()
                );
                let eager = decode(&model, drafts);
                let graphs = decode(&GraphRunner::new(&model), drafts);
                let tally = graphs.record.cuda_graphs;
                eprintln!("[runner] {what}: {}", tally.describe());
                assert_eq!(graphs.output.tokens, eager.output.tokens, "{what}");
                // A prompt of more than 16 tokens is too long for a graph.
                let reason = (prompt.len() > 16).then_some(REASON_SHAPE);
                assert_eq!(tally.fallback_reason, reason, "{what}");
                let least = if prompt.len() > 16 && budget < 2048 {
                    2
                } else {
                    1
                };
                assert!(tally.captured >= least && tally.replayed > 0, "{what}");
            }
        }

        // Past the attention budget, 12 tokens in groups of four: every query of every step
        // leaves groups out, which moves one of its logits by at least 0.05. From position 1,009 on a
        // step works over 2,048 positions and not over 1,024, with graphs of its own.
        for dtype in [DType::F32, DType::BF16] {
            let (model, _) = with_head(&device, dtype, 12);
            for (rows, from, to, graphs) in [
                (1, 17, 64, 1),
                (4, 17, 64, 1),
                (1, 961, 1_057, 2),
                (4, 961, 1_057, 2),
            ] {
                let what = format!("qwen4 {dtype:?}, groups left out, {rows} tokens from {from}");
                let runner = GraphRunner::new(&model);
                let [mut cache, mut bare] =
                    [(); 2].map(|()| model.new_cache_for(from + 4_096, 4).unwrap());
                for cache in [&mut cache, &mut bare] {
                    let prompt = StepRequest::last(&long[..from]);
                    model.forward_step(cache, prompt).unwrap();
                }
                let start = graph_tally();
                for step in long[from..to].chunks_exact(rows) {
                    let at = bare.len();
                    let request = || StepRequest::all(step);
                    let graph = runner.forward_step(&mut cache, request()).unwrap();
                    let eager = model.forward_step(&mut bare, request()).unwrap();
                    let same = bit_identical(&graph.logits, &eager.logits).unwrap();
                    assert!(same, "{what}: logits at {at}");
                }
                let tally = graph_tally().since(&start);
                eprintln!("[runner] {what}: {}", tally.describe());
                assert_eq!(tally.fallback_reason, None, "{what}");
                assert_eq!(tally.captured, graphs, "{what}");
                // All but the one that warms up and the one that is captured, per graph.
                let eager = 2 * graphs as usize;
                assert_eq!(
                    tally.replayed as usize,
                    (to - from) / rows - eager,
                    "{what}"
                );
            }

            // A step of two or three tokens runs on the graph of four: it gives what the wider step
            // gives for them, and leaves the state behind its own last token. One of two tokens gets a
            // graph of its own after many.
            let runner = GraphRunner::new(&model);
            let [mut cache, mut bare] = [(); 2].map(|()| {
                let mut cache = model.new_cache_for(4_096, 4).unwrap();
                let prompt = StepRequest::last(&long[..17]);
                model.forward_step(&mut cache, prompt).unwrap();
                cache
            });
            for step in long[17..33].chunks_exact(4) {
                runner
                    .forward_step(&mut cache, StepRequest::all(step))
                    .unwrap();
                model
                    .forward_step(&mut bare, StepRequest::all(step))
                    .unwrap();
            }
            assert_eq!(runner.captured_graphs(), 1);
            let start = graph_tally();
            let widths = [2].repeat(PADDED_STEPS as usize).into_iter();
            for rows in widths.chain([3, 4, 3]) {
                let at = bare.len() as usize;
                let what = format!("qwen4 {dtype:?}, {rows} tokens at {at} on a graph of four");
                let step = &long[at..at + rows];
                let graph = runner
                    .forward_step(&mut cache, StepRequest::all(step))
                    .unwrap();
                let wide = [step, &[step[rows - 1]].repeat(4 - rows)].concat();
                let eager = model
                    .forward_step(&mut bare, StepRequest::all(&wide))
                    .unwrap();
                bare.rollback_to((at + rows) as i32).unwrap();
                let eager = eager.logits.narrow(1, 0, rows).unwrap();
                assert!(bit_identical(&graph.logits, &eager).unwrap(), "{what}");
                assert_eq!(cache.len(), bare.len(), "{what}");
            }
            let tally = graph_tally().since(&start);
            assert_eq!((tally.eager, tally.fallback_reason), (0, None));
            assert_eq!(tally.replayed, u64::from(PADDED_STEPS) + 3);
            let at = cache.len() as usize;
            runner
                .forward_step(&mut cache, StepRequest::all(&long[at..at + 2]))
                .unwrap();
            assert_eq!(graph_tally().since(&start).eager, 1);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::a_qwen4_step_replays_with_its_embedding_in_system_memory");
    }

    /// A request decoded through the runner on a thread that then exits leaves nothing recorded
    /// on the model's CUDA context: the guarded steps upload no host data (their tokens and
    /// positions go up before the guard, and the prompt prefill — host RoPE tables and masks —
    /// runs outside it), so no per-thread cache holds device buffers the thread's exit would
    /// free after the driver detached it (on Windows that free fails with
    /// `CUDA_ERROR_NOT_INITIALIZED`, recorded on the context for the next operation to report —
    /// what this test caught on the CUDA lane). The model keeps decoding on another thread
    /// afterwards.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_runner_thread_exit_leaves_the_models_context_clean() {
        let Some((_guard, device, dev)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3447 (a_runner_thread_exit_leaves_the_models_context_clean): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let (w, cfg) = crate::models::llama::tests::tiny_qwen3(64, false, &device);
        let model = crate::models::CausalLm::from_weights(&w, "", cfg).unwrap();
        let prompt = [1i32, 7, 3, 42, 9];
        let config = greedy(12);
        dev.cuda_stream().context().check_err().unwrap();
        let (graphs, tally) = std::thread::scope(|s| {
            s.spawn(|| {
                let runner = GraphRunner::new(&model);
                let (out, record) = generate_step(
                    &runner,
                    &prompt,
                    &config,
                    &CancelFlag::new(),
                    &mut |_| {},
                    None,
                )
                .unwrap();
                (out.tokens, record.cuda_graphs)
            })
            .join()
            .unwrap()
        });
        assert!(tally.replayed > 0, "{}", tally.describe());
        assert_eq!(
            dev.cuda_stream().context().check_err(),
            Ok(()),
            "the runner thread's exit recorded an error on the model's context"
        );
        let (eager, _) = generate_step(
            &model,
            &prompt,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(eager.tokens, graphs);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::a_runner_thread_exit_leaves_the_models_context_clean");
    }

    /// The census of warmed production steps recorded as the runner records them (under the
    /// parameter-cache guard): decode and 4-token verify steps of the hybrid on the engine's
    /// cache hold no host copy and no escaping allocation — the ring and the static KV are
    /// written in place at device-held indices.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn warmed_production_steps_record_no_host_copies() {
        use crate::models::qwen35::tests::text_model_on;
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3497 (warmed_production_steps_record_no_host_copies): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let prompt = [1i32, 7, 3, 42, 9];
        let (_cfg, hybrid) = text_model_on(&device);
        let mut cache = hybrid.new_cache_for(prompt.len() + 16, 3).unwrap();
        assert_eq!(cache.graph_support(), Ok(()));
        hybrid
            .forward_step(&mut cache, StepRequest::last(&prompt))
            .unwrap();
        // The step tokens on the device, as the runner stages them (a host upload inside a
        // recording is refused by the guard).
        let one = crate::primitives::input_ids(&[3], &device).unwrap();
        let four = crate::primitives::input_ids(&[4, 5, 6, 7], &device).unwrap();
        // Warm each shape under the guard, as the runner's warm-up does (positions staged first).
        for ids in [&one, &four] {
            cache.stage_positions().unwrap();
            let Device::Cuda(dev) = &device else {
                unreachable!()
            };
            let _htod = dev.enable_cuda_graph_htod_cache();
            hybrid
                .forward_step(&mut cache, StepRequest::all_ids(ids))
                .unwrap();
        }
        let decode = census_step(&hybrid, &mut cache, StepRequest::last_ids(&one))
            .unwrap()
            .expect("the decode step records");
        let verify = census_step(&hybrid, &mut cache, StepRequest::all_ids(&four))
            .unwrap()
            .expect("the verify step records");
        for (name, census) in [("1-token", decode), ("4-token", verify)] {
            eprintln!(
                "[runner] qwen35 hybrid {name} static step census: {}",
                census.describe()
            );
            assert_eq!(census.memcpy_from_host, 0, "{name}");
            assert_eq!(census.memcpy_to_host, 0, "{name}");
            assert_eq!(census.escaped_allocs, 0, "{name}");
            assert!(census.kernels > 0);
            assert_eq!(census.refusal(), None, "{name}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::warmed_production_steps_record_no_host_copies");
    }

    /// The vendored candle-core's parameter cache (sc-24441, #3564 + #3598): every layout-bearing
    /// op — an embedding-style `index_select`, a transposed copy, a broadcast binary op, a
    /// comparison, `where_cond`, a strided reduction, `gather` — gives bit-identical results with
    /// and without the guard (eager behaviour is unchanged by the cache), and under the guard a
    /// step built from them, warmed once, records no host upload and replays bit-exactly at new
    /// inputs.
    #[test]
    fn vendored_param_cache_keeps_eager_bits_and_makes_layout_ops_capturable() {
        let Some((_guard, device, dev)) = device() else {
            return;
        };
        let (rows, n) = (4usize, 32usize);
        let table = Tensor::arange(0f32, (64 * n) as f32, &device)
            .unwrap()
            .affine(0.01, -3.0)
            .unwrap()
            .sin()
            .unwrap()
            .reshape((64, n))
            .unwrap();
        let ids = Tensor::new(&[3u32, 17, 42, 9], &device).unwrap();
        let gather_ids = Tensor::new(&[[0u32, 5], [7, 2], [31, 30], [1, 1]], &device).unwrap();
        let step = |x: &Tensor| -> Result<Tensor> {
            let e = table.index_select(&ids, 0)?; // [rows, n]
            let t = x.t()?.contiguous()?.t()?.contiguous()?; // strided copies
            let b = t.broadcast_add(&e.narrow(0, 0, 1)?)?;
            let mask = b.ge(&e)?;
            let w = mask.where_cond(&b, &e)?;
            let r = w.t()?.sum_keepdim(1)?.t()?; // a reduction over a strided view
            let g = w.gather(&gather_ids, 1)?.sum_keepdim(1)?;
            Ok(w.broadcast_add(&r)?.broadcast_add(&g)?)
        };
        let input = |phase: f64| {
            Tensor::arange(0f32, (rows * n) as f32, &device)
                .unwrap()
                .affine(0.07, phase)
                .unwrap()
                .cos()
                .unwrap()
                .reshape((rows, n))
                .unwrap()
        };
        // Inputs are built before any guard: under it a small host upload would go through the
        // per-thread content cache (see `guarded_request`).
        let x = input(0.3);
        let plain = step(&x).unwrap();
        let guarded = {
            let _htod = dev.enable_cuda_graph_htod_cache();
            step(&x).unwrap()
        };
        assert!(
            bit_identical(&plain, &guarded).unwrap(),
            "eager bits unchanged"
        );
        let after = step(&x).unwrap();
        assert!(
            bit_identical(&plain, &after).unwrap(),
            "and after the guard"
        );

        let x_stage = Tensor::zeros((rows, n), DType::F32, &device).unwrap();
        let out_stage = Tensor::zeros((rows, n), DType::F32, &device).unwrap();
        x_stage.slice_set(&input(0.0), 0, 0).unwrap();
        let htod = dev.enable_cuda_graph_htod_cache();
        let _ = step(&x_stage).unwrap(); // warm-up: fills the parameter cache
        let (recorded, ()) = capture(&dev, || {
            let y = step(&x_stage)?;
            out_stage.slice_set(&y, 0, 0)?;
            Ok(())
        })
        .unwrap_or_else(|Abandoned(reason)| panic!("capture abandoned: {reason}"));
        drop(htod);
        let census = recorded.census();
        eprintln!("[param-cache] layout step census: {}", census.describe());
        assert_eq!(census.memcpy_from_host, 0);
        assert_eq!(census.refusal(), None);
        let graph = recorded
            .instantiate()
            .unwrap_or_else(|Abandoned(reason)| panic!("instantiate: {reason}"));
        for phase in [0.7f64, 2.1] {
            let x = input(phase);
            let eager = step(&x).unwrap();
            x_stage.slice_set(&x, 0, 0).unwrap();
            graph.launch().unwrap();
            assert!(
                bit_identical(&out_stage, &eager).unwrap(),
                "replay at phase {phase} is not bit-identical to eager"
            );
        }
        // An op whose layout the warm-up never saw fails the recording by name instead of
        // recording an upload.
        let htod = dev.enable_cuda_graph_htod_cache();
        let missed = capture(&dev, || {
            // A strided copy of a `[32, 9]` transposed view: a layout the warm-up never used.
            Ok(table.narrow(0, 0, 9)?.t()?.contiguous()?)
        });
        drop(htod);
        match missed {
            Err(Abandoned(reason)) => assert_eq!(reason, REASON_HOST_UPLOAD_IN_CAPTURE),
            Ok(_) => panic!("an uncached layout must not record"),
        }
    }

    /// What a graph replay saves per step on the synthetic model (the mechanism's win on a
    /// launch-bound step; evidence only).
    #[test]
    #[ignore = "timing evidence; needs a quiet GPU"]
    fn synthetic_replay_timing() {
        let Some((_guard, device, _)) = device() else {
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/decode/graph.rs:3649 (synthetic_replay_timing): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let model = Synthetic::new(&device, None);
        let config = greedy(2048);
        fn time<M: StepModel>(
            device: &Device,
            m: &M,
            config: &GenerationConfig,
        ) -> (std::time::Duration, Vec<i32>, GraphTally) {
            device.synchronize().unwrap();
            let started = std::time::Instant::now();
            let (out, record) =
                generate_step(m, &PROMPT, config, &CancelFlag::new(), &mut |_| {}, None).unwrap();
            device.synchronize().unwrap();
            (started.elapsed(), out.tokens, record.cuda_graphs)
        }
        let (eager_time, eager_tokens, _) = time(&device, &model, &config);
        let runner = GraphRunner::new(&model);
        let (graph_time, graph_tokens, tally) = time(&device, &runner, &config);
        assert_eq!(eager_tokens, graph_tokens);
        eprintln!(
            "[timing] synthetic 2048 steps: eager {:.1} us/step, graphs {:.1} us/step ({})",
            eager_time.as_secs_f64() * 1e6 / 2048.0,
            graph_time.as_secs_f64() * 1e6 / 2048.0,
            tally.describe()
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED decode::graph::cuda_tests::synthetic_replay_timing"
        );
    }
}
