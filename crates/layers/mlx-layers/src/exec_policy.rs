//! Apple MLX execution policy and retained compile-glue infrastructure (`SW-6987` / `BACK-3`).
//!
//! Owns:
//! - [`MlxExecPolicy`] implementing [`gen_core::exec_policy::ExecPolicy`] for `mlx_rs::Array`:
//!   `materialize`, `materialize_all`, `materialize_pending_loads` (upholding the MLX Metal GPU
//!   watchdog rule: materialize pending safetensors `Load` ops on the CPU stream before any
//!   GPU-derived view executes, never eager-read inside a block stream), `async_eval`, `synchronize`,
//!   `fuse`, `memory_scope`, `cancel_point`, `stream_scope`, and `load_activity`.
//! - Retained `mx.compile` handles ([`RetainedUnary`], [`RetainedBinary`], [`RetainedTernary`],
//!   [`RetainedSlice`]), the shared adaLN-DiT compiled-glue trio ([`DitCompileGlue`] / [`DitGlue`],
//!   preserving the ~14% Wan compile speedup), and the thread-local [`CompileGlueGuard`].

use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};

use gen_core::exec_policy::{
    CancelPoint, ExecCapabilities, ExecPolicy, FuseRegion, MemoryScope, StreamScope,
};
use gen_core::runtime::CancelFlag;
use mlx_rs::error::Exception;
use mlx_rs::ops::{abs, max, subtract};
use mlx_rs::transforms::compile::{
    compile, compile_retained, RetainedBinary as MlxRetainedBinary,
    RetainedSlice as MlxRetainedSlice, RetainedTernary as MlxRetainedTernary,
    RetainedUnary as MlxRetainedUnary,
};
use mlx_rs::{Array, Dtype, Stream};

use crate::adaln::{
    gated_impl, gated_residual_impl, gated_tanh_impl, modulate_f32_one_impl,
    modulate_matching_one_impl, scale_modulate_f32_one_impl, scale_modulate_matching_one_impl,
    scale_shift_impl,
};
use crate::mlp::{
    geglu_exact_impl, geglu_impl, gelu_exact_impl, gelu_quick_impl, gelu_tanh, gelu_tanh_ffn_impl,
    sigmoid_gate_impl, swiglu_impl,
};
use crate::rope::rope_rotate_impl;
use crate::{
    record_compile_event, record_fallback_event, record_toggle_event, retained_compilation_enabled,
    CompileDisposition, Error, Result, ToggleDisposition,
};

/// Toggle identifier for P1 retained compilation diagnostics (mirrors `mlx_gen::diagnostics`).
pub const RETAINED_COMPILATION_TOGGLE: &str = "retained_compilation";

/// Shared site names for compile-glue diagnostics (identical to legacy `mlx_gen::nn` sites so
/// existing P1/P6 receipts stay bit-for-bit compatible).
pub const SITE_GATED: &str = "mlx_gen::nn::gated";
pub const SITE_ROPE_ROTATE: &str = "mlx_gen::nn::rope_rotate";
pub const SITE_MODULATE: &str = "mlx_gen::nn::modulate";
pub const SITE_GELU_EXACT: &str = "mlx_gen::nn::gelu_exact";
pub const SITE_GELU_QUICK: &str = "mlx_gen::nn::gelu_quick";
/// Shared site names for extended OPT-16 retained-compiled epilogues (`SW-7443`).
pub const SITE_SCALE_SHIFT: &str = "mlx_gen::nn::scale_shift";
pub const SITE_SCALE_MODULATE: &str = "mlx_gen::nn::scale_modulate";
pub const SITE_GATED_TANH: &str = "mlx_gen::nn::gated_tanh";
pub const SITE_SWIGLU: &str = "mlx_gen::nn::swiglu";
pub const SITE_SIGMOID_GATE: &str = "mlx_gen::nn::sigmoid_gate";
pub const SITE_GEGLU: &str = "mlx_gen::nn::geglu";
pub const SITE_GEGLU_EXACT: &str = "mlx_gen::nn::geglu_exact";
pub const SITE_GELU_TANH: &str = "mlx_gen::nn::gelu_tanh";

#[doc(hidden)]
pub const TRACE_GATED: usize = 0;
#[doc(hidden)]
pub const TRACE_ROPE_ROTATE: usize = 1;
#[doc(hidden)]
pub const TRACE_MODULATE_MATCHING_ONE: usize = 2;
#[doc(hidden)]
pub const TRACE_MODULATE_F32_ONE: usize = 3;
#[doc(hidden)]
pub const TRACE_GELU_EXACT: usize = 4;
#[doc(hidden)]
pub const TRACE_GELU_QUICK: usize = 5;

#[doc(hidden)]
pub const TRACE_SCALE_SHIFT: usize = 0;
#[doc(hidden)]
pub const TRACE_SCALE_MODULATE_MATCHING_ONE: usize = 1;
#[doc(hidden)]
pub const TRACE_SCALE_MODULATE_F32_ONE: usize = 2;
#[doc(hidden)]
pub const TRACE_GATED_TANH: usize = 3;
#[doc(hidden)]
pub const TRACE_SWIGLU: usize = 4;
#[doc(hidden)]
pub const TRACE_SIGMOID_GATE: usize = 5;
#[doc(hidden)]
pub const TRACE_GEGLU: usize = 6;
#[doc(hidden)]
pub const TRACE_GEGLU_EXACT: usize = 7;
#[doc(hidden)]
pub const TRACE_GELU_TANH: usize = 8;

static COMPILE_TRACE_COUNTS: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];
static EXTENDED_COMPILE_TRACE_COUNTS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

#[inline(always)]
pub(crate) fn note_compile_trace(index: usize) {
    COMPILE_TRACE_COUNTS[index].fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn note_extended_compile_trace(index: usize) {
    EXTENDED_COMPILE_TRACE_COUNTS[index].fetch_add(1, Ordering::Relaxed);
}

#[doc(hidden)]
pub fn reset_compile_trace_counts() {
    for count in &COMPILE_TRACE_COUNTS {
        count.store(0, Ordering::Relaxed);
    }
    for count in &EXTENDED_COMPILE_TRACE_COUNTS {
        count.store(0, Ordering::Relaxed);
    }
}

#[doc(hidden)]
pub fn compile_trace_count(index: usize) -> usize {
    COMPILE_TRACE_COUNTS[index].load(Ordering::Relaxed)
}

#[doc(hidden)]
pub fn extended_compile_trace_count(index: usize) -> usize {
    EXTENDED_COMPILE_TRACE_COUNTS[index].load(Ordering::Relaxed)
}

#[doc(hidden)]
pub fn all_compile_trace_counts() -> [usize; 6] {
    std::array::from_fn(|i| COMPILE_TRACE_COUNTS[i].load(Ordering::Relaxed))
}

#[doc(hidden)]
pub fn all_extended_compile_trace_counts() -> [usize; 9] {
    std::array::from_fn(|i| EXTENDED_COMPILE_TRACE_COUNTS[i].load(Ordering::Relaxed))
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Concrete MLX ExecPolicy (BACK-3)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Apple MLX concrete [`ExecPolicy`] implementation.
///
/// Enforces the MLX Metal GPU watchdog rule on [`ExecPolicy::materialize_pending_loads`] (draining
/// CPU-stream safetensors `Load`s before derived GPU views) and integrates with the thread-local
/// [`CompileGlueGuard`] for [`ExecPolicy::fuse`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MlxExecPolicy {
    /// When `true`, [`ExecPolicy::memory_scope`] clears the MLX allocator cache on exit from
    /// [`MemoryScope::Phase`], [`MemoryScope::BlockWindow`], and [`MemoryScope::Request`].
    pub drain_on_scope_exit: bool,
}

impl MlxExecPolicy {
    /// Standard MLX execution policy (no automatic cache clears on scope exit).
    pub const fn new() -> Self {
        Self {
            drain_on_scope_exit: false,
        }
    }

    /// MLX execution policy that clears the MLX allocator cache when leaving major memory scopes.
    pub const fn with_scope_drain() -> Self {
        Self {
            drain_on_scope_exit: true,
        }
    }
}

/// Evaluate a single lazy MLX array synchronously.
#[inline]
pub fn materialize(array: &Array) -> Result<()> {
    array.eval()?;
    Ok(())
}

/// Evaluate a batch of lazy MLX arrays together in one graph evaluation.
#[inline]
pub fn materialize_all<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Result<()> {
    mlx_rs::transforms::eval(arrays)?;
    Ok(())
}

/// Materialize pending safetensors `Load` nodes on the CPU stream **before** evaluating GPU-derived
/// views (the MLX GPU watchdog rule, sc-24245).
///
/// Evaluating a GPU-stream cast/transpose/remap directly over an unread `Load` makes the Metal
/// command buffer wait on disk I/O, which can exceed macOS's GPU watchdog timeout
/// (`kIOGPUCommandBufferCallbackErrorTimeout`). Always complete pending loads first and never
/// eager-read inside a block stream.
#[inline]
pub fn materialize_pending_loads<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Result<()> {
    mlx_rs::transforms::eval_pending_loads(arrays)?;
    Ok(())
}

/// Schedule non-blocking asynchronous evaluation of `arrays`.
#[inline]
pub fn async_eval<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Result<()> {
    mlx_rs::transforms::async_eval(arrays)?;
    Ok(())
}

/// Submissions that a caller has not waited for, oldest first. [`Self::submit`] waits only while more
/// than `most` of them are unfinished, so the device always has the next one and their arrays stay
/// bounded.
#[derive(Debug)]
pub struct Unfinished {
    most: usize,
    submitted: VecDeque<Array>,
}

impl Unfinished {
    pub fn new(most: usize) -> Self {
        Self {
            most,
            submitted: VecDeque::with_capacity(most + 1),
        }
    }

    /// Submit `arrays` in one evaluation. `marker` is one of them. Its buffer is held until the wait for
    /// it, so pass a small one.
    pub fn submit<'a>(
        &mut self,
        arrays: impl IntoIterator<Item = &'a Array>,
        marker: &Array,
    ) -> Result<()> {
        async_eval(arrays)?;
        self.submitted.push_back(marker.clone());
        self.wait(self.most)
    }

    /// Wait for all of them.
    pub fn finish(&mut self) -> Result<()> {
        self.wait(0)
    }

    fn wait(&mut self, most: usize) -> Result<()> {
        while self.submitted.len() > most {
            // The evaluation of a submitted array waits for it and reports its error.
            self.submitted.pop_front().expect("a submission").eval()?;
        }
        Ok(())
    }
}

/// Synchronize a specific MLX stream, waiting for all queued work on it to retire.
pub fn synchronize_stream(stream: &Stream) -> Result<()> {
    // SAFETY: `mlx_synchronize` takes a valid borrowed stream handle and returns 0 on success.
    let status = unsafe { mlx_sys::mlx_synchronize(stream.as_ptr()) };
    if status != 0 {
        return Err(Error::Msg(format!(
            "mlx_synchronize failed with status {status}"
        )));
    }
    Ok(())
}

/// Synchronize the process-default MLX stream (Metal GPU on Apple Silicon).
pub fn synchronize() -> Result<()> {
    synchronize_stream(&Stream::default())
}

/// Synchronize the MLX CPU stream.
pub fn synchronize_cpu() -> Result<()> {
    synchronize_stream(&Stream::cpu())
}

impl ExecPolicy for MlxExecPolicy {
    type Tensor = Array;
    type Error = Error;

    fn capabilities(&self) -> ExecCapabilities {
        ExecCapabilities::MLX
    }

    fn materialize(&self, tensor: &Array) -> Result<()> {
        materialize(tensor)
    }

    fn materialize_all<'a>(&self, tensors: impl IntoIterator<Item = &'a Array>) -> Result<()> {
        materialize_all(tensors)
    }

    fn materialize_pending_loads<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a Array>,
    ) -> Result<()> {
        materialize_pending_loads(tensors)
    }

    fn async_eval<'a>(&self, tensors: impl IntoIterator<Item = &'a Array>) -> Result<()> {
        async_eval(tensors)
    }

    fn synchronize(&self) -> Result<()> {
        synchronize()
    }

    fn fuse<T>(&self, _region: FuseRegion, body: impl FnOnce() -> Result<T>) -> Result<T> {
        if crate::op_mode::is_composable_mode() {
            return body();
        }
        let _guard = CompileGlueGuard::enable();
        body()
    }

    fn memory_scope<T>(&self, scope: MemoryScope, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let result = body();
        if self.drain_on_scope_exit
            && matches!(
                scope,
                MemoryScope::Phase | MemoryScope::BlockWindow | MemoryScope::Request
            )
        {
            mlx_rs::memory::clear_cache();
        }
        result
    }

    fn cancel_point(&self, cancel: &CancelFlag, _point: CancelPoint) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Ok(())
    }

    fn stream_scope<T>(&self, scope: StreamScope, body: impl FnOnce() -> Result<T>) -> Result<T> {
        match scope {
            StreamScope::Cpu => {
                let res = mlx_rs::with_new_default_stream(Stream::cpu(), body);
                if matches!(
                    res,
                    Err(Error::ProviderPoisoned(_) | Error::ProcessPoisoned(_))
                ) {
                    return res;
                }
                match (res, synchronize_cpu()) {
                    (Ok(val), Ok(())) => Ok(val),
                    (Ok(_), Err(sync_err)) => Err(sync_err),
                    (Err(primary), _) => Err(primary),
                }
            }
            StreamScope::Default
            | StreamScope::Compute
            | StreamScope::Transfer
            | StreamScope::Named(_) => body(),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Retained mx.compile handles & DitCompileGlue
// ─────────────────────────────────────────────────────────────────────────────────────────────

struct RetainedSignatures {
    cache_generation: u64,
    values: HashSet<Vec<(Dtype, usize)>>,
}

impl RetainedSignatures {
    fn new() -> Self {
        Self {
            cache_generation: mlx_rs::transforms::compile::cache_generation(),
            values: HashSet::new(),
        }
    }

    fn disposition(&mut self, signature: Vec<(Dtype, usize)>) -> CompileDisposition {
        let cache_generation = mlx_rs::transforms::compile::cache_generation();
        if self.cache_generation != cache_generation {
            self.values.clear();
            self.cache_generation = cache_generation;
        }
        if self.values.insert(signature) {
            CompileDisposition::RetainedMiss
        } else {
            CompileDisposition::RetainedHit
        }
    }
}

fn record_retained(site: &'static str, disposition: CompileDisposition) {
    record_compile_event(site, disposition);
    record_toggle_event(RETAINED_COMPILATION_TOGGLE, ToggleDisposition::Applied);
}

/// A retained unary `mx.compile` handle, shape-polymorphic within each dtype/rank signature.
#[doc(hidden)]
pub struct RetainedUnary {
    compiled: Box<dyn MlxRetainedUnary>,
    signatures: RetainedSignatures,
}

impl RetainedUnary {
    #[doc(hidden)]
    pub fn new(compiled: Box<dyn MlxRetainedUnary>) -> Self {
        Self {
            compiled,
            signatures: RetainedSignatures::new(),
        }
    }

    #[doc(hidden)]
    pub fn call(&mut self, site: &'static str, x: &Array) -> std::result::Result<Array, Exception> {
        let signature = vec![(x.dtype(), x.ndim())];
        let out = self.compiled.call_mut(x)?;
        record_retained(site, self.signatures.disposition(signature));
        Ok(out)
    }
}

/// A retained two-input `mx.compile` handle, shape-polymorphic within each dtype/rank signature.
#[doc(hidden)]
pub struct RetainedBinary {
    compiled: Box<dyn MlxRetainedBinary>,
    signatures: RetainedSignatures,
}

impl RetainedBinary {
    #[doc(hidden)]
    pub fn new(compiled: Box<dyn MlxRetainedBinary>) -> Self {
        Self {
            compiled,
            signatures: RetainedSignatures::new(),
        }
    }

    #[doc(hidden)]
    pub fn call(
        &mut self,
        site: &'static str,
        args: (&Array, &Array),
    ) -> std::result::Result<Array, Exception> {
        let signature = vec![
            (args.0.dtype(), args.0.ndim()),
            (args.1.dtype(), args.1.ndim()),
        ];
        let out = self.compiled.call_mut(args)?;
        record_retained(site, self.signatures.disposition(signature));
        Ok(out)
    }
}

/// A retained three-input `mx.compile` handle, shape-polymorphic within each dtype/rank signature.
#[doc(hidden)]
pub struct RetainedTernary {
    compiled: Box<dyn MlxRetainedTernary>,
    signatures: RetainedSignatures,
}

impl RetainedTernary {
    #[doc(hidden)]
    pub fn new(compiled: Box<dyn MlxRetainedTernary>) -> Self {
        Self {
            compiled,
            signatures: RetainedSignatures::new(),
        }
    }

    #[doc(hidden)]
    pub fn call(
        &mut self,
        site: &'static str,
        args: (&Array, &Array, &Array),
    ) -> std::result::Result<Array, Exception> {
        let signature = vec![
            (args.0.dtype(), args.0.ndim()),
            (args.1.dtype(), args.1.ndim()),
            (args.2.dtype(), args.2.ndim()),
        ];
        let out = self.compiled.call_mut(args)?;
        record_retained(site, self.signatures.disposition(signature));
        Ok(out)
    }
}

/// A retained variadic `mx.compile` handle, shape-polymorphic within each dtype/rank signature.
#[doc(hidden)]
pub struct RetainedSlice {
    compiled: Box<dyn MlxRetainedSlice>,
    signatures: RetainedSignatures,
}

impl RetainedSlice {
    #[doc(hidden)]
    pub fn new(compiled: Box<dyn MlxRetainedSlice>) -> Self {
        Self {
            compiled,
            signatures: RetainedSignatures::new(),
        }
    }

    #[doc(hidden)]
    pub fn call(
        &mut self,
        site: &'static str,
        args: &[Array],
    ) -> std::result::Result<Vec<Array>, Exception> {
        let signature = args.iter().map(|arg| (arg.dtype(), arg.ndim())).collect();
        let out = self.compiled.call_mut(args)?;
        record_retained(site, self.signatures.disposition(signature));
        Ok(out)
    }
}

/// Whether retained compilation runs for this call. Defaults to `true` in production unless an
/// engine capability opt-out or toggle-free diagnostic scope overrides it.
#[doc(hidden)]
pub fn retained_compilation_requested() -> bool {
    retained_compilation_enabled()
}

/// Prime MLX's compiler-cache TLS and its native lifetime token before accessing Rust TLS that owns
/// retained handles.
#[doc(hidden)]
pub fn prepare_retained_compilation_thread() {
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
}

/// A provider's three-input compiled-glue body (its adaLN `modulate`), the shape
/// [`DitCompileGlue`] retains alongside the shared [`gated_residual_impl`] / [`gelu_tanh_ffn_impl`].
pub type TernaryGlueFn = fn((&Array, &Array, &Array)) -> std::result::Result<Array, Exception>;

/// Retained compiled handles a [`DitGlue`] owns — one per site, per thread.
#[doc(hidden)]
pub const DIT_GLUE_RETAINED_HANDLES: usize = 3;

/// The retained handles of one family's adaLN-DiT glue trio: its own `modulate`, plus the shared
/// gated residual and tanh-GELU FFN bodies.
#[doc(hidden)]
pub struct DitCompileGlue {
    modulate: RetainedTernary,
    gated: RetainedTernary,
    gelu_ffn: RetainedUnary,
}

impl DitCompileGlue {
    fn new(modulate_impl: TernaryGlueFn) -> Self {
        Self {
            modulate: RetainedTernary::new(compile_retained(modulate_impl, true)),
            gated: RetainedTernary::new(compile_retained(gated_residual_impl, true)),
            gelu_ffn: RetainedUnary::new(compile_retained(gelu_tanh_ffn_impl, true)),
        }
    }
}

/// The adaLN-DiT compiled-glue trio — `modulate`, gated residual, tanh-GELU FFN activation — with
/// retained / one-shot / eager dispatch (preserving ~14% Wan compile speedup).
pub struct DitGlue {
    modulate_site: &'static str,
    gated_site: &'static str,
    gelu_ffn_site: &'static str,
    modulate_impl: TernaryGlueFn,
    slot: &'static std::thread::LocalKey<RefCell<Option<DitCompileGlue>>>,
}

impl DitGlue {
    /// `slot` is the family's own `thread_local!` (initially `None`), which owns its retained
    /// handles.
    pub const fn new(
        sites: [&'static str; DIT_GLUE_RETAINED_HANDLES],
        modulate_impl: TernaryGlueFn,
        slot: &'static std::thread::LocalKey<RefCell<Option<DitCompileGlue>>>,
    ) -> Self {
        let [modulate_site, gated_site, gelu_ffn_site] = sites;
        Self {
            modulate_site,
            gated_site,
            gelu_ffn_site,
            modulate_impl,
            slot,
        }
    }

    fn with_retained<T>(
        &self,
        f: impl FnOnce(&mut DitCompileGlue) -> std::result::Result<T, Exception>,
    ) -> std::result::Result<T, Exception> {
        prepare_retained_compilation_thread();
        self.slot.with(|slot| {
            let mut slot = slot.borrow_mut();
            f(slot.get_or_insert_with(|| DitCompileGlue::new(self.modulate_impl)))
        })
    }

    fn ternary(
        &self,
        site: &'static str,
        body: TernaryGlueFn,
        retained: impl FnOnce(&mut DitCompileGlue) -> &mut RetainedTernary,
        args: (&Array, &Array, &Array),
    ) -> Result<Array> {
        if crate::op_mode::is_composable_mode() {
            return Ok(body(args)?);
        }
        if compile_glue() {
            if retained_compilation_requested() {
                Ok(self.with_retained(|compiled| retained(compiled).call(site, args))?)
            } else {
                record_compile_event(site, CompileDisposition::OneShot);
                Ok(compile(body, true)(args)?)
            }
        } else {
            record_fallback_event(site, "compiled_glue_disabled");
            Ok(body(args)?)
        }
    }

    /// The family's adaLN `modulate(x, scale, shift)`: one fused kernel when [`compile_glue`] is on.
    pub fn modulate(&self, x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
        self.ternary(
            self.modulate_site,
            self.modulate_impl,
            |c| &mut c.modulate,
            (x, scale, shift),
        )
    }

    /// Gated residual `x + y·gate` ([`gated_residual_impl`]): one fused kernel when
    /// [`compile_glue`] is on.
    pub fn gated(&self, x: &Array, y: &Array, gate: &Array) -> Result<Array> {
        self.ternary(
            self.gated_site,
            gated_residual_impl,
            |c| &mut c.gated,
            (x, y, gate),
        )
    }

    /// The tanh-GELU FFN activation ([`gelu_tanh_ffn_impl`]): its ~8 elementwise ops fused into one
    /// kernel when [`compile_glue`] is on; off ⇒ the eager [`gelu_tanh`], byte-for-byte the same.
    pub fn gelu_ffn(&self, x: &Array) -> Result<Array> {
        if crate::op_mode::is_composable_mode() {
            return gelu_tanh(x);
        }
        if !compile_glue() {
            record_fallback_event(self.gelu_ffn_site, "compiled_glue_disabled");
            return gelu_tanh(x);
        }
        if retained_compilation_requested() {
            Ok(self.with_retained(|compiled| compiled.gelu_ffn.call(self.gelu_ffn_site, x))?)
        } else {
            record_compile_event(self.gelu_ffn_site, CompileDisposition::OneShot);
            Ok(compile(gelu_tanh_ffn_impl, true)(x)?)
        }
    }

    /// Exercise each of this family's retained handles once for the release memory audit.
    #[doc(hidden)]
    pub fn exercise_retained_compile_inventory(&self, input: &Array) -> Result<()> {
        let output = self.with_retained(|compiled| {
            compiled
                .modulate
                .call(self.modulate_site, (input, input, input))
        })?;
        output.eval()?;
        drop(output);

        let output = self.with_retained(|compiled| {
            compiled.gated.call(self.gated_site, (input, input, input))
        })?;
        output.eval()?;
        drop(output);

        let output =
            self.with_retained(|compiled| compiled.gelu_ffn.call(self.gelu_ffn_site, input))?;
        output.eval()?;
        drop(output);
        Ok(())
    }
}

pub(crate) fn compiled_gated(
    args: (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_compile_trace(TRACE_GATED);
    gated_impl(args)
}

pub(crate) fn compiled_rope_rotate(inp: &[Array]) -> std::result::Result<Vec<Array>, Exception> {
    note_compile_trace(TRACE_ROPE_ROTATE);
    rope_rotate_impl(inp)
}

pub(crate) fn compiled_modulate_matching_one(
    args: (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_compile_trace(TRACE_MODULATE_MATCHING_ONE);
    modulate_matching_one_impl(args)
}

pub(crate) fn compiled_modulate_f32_one(
    args: (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_compile_trace(TRACE_MODULATE_F32_ONE);
    modulate_f32_one_impl(args)
}

pub(crate) fn compiled_gelu_exact(x: &Array) -> std::result::Result<Array, Exception> {
    note_compile_trace(TRACE_GELU_EXACT);
    gelu_exact_impl(x)
}

pub(crate) fn compiled_gelu_quick(x: &Array) -> std::result::Result<Array, Exception> {
    note_compile_trace(TRACE_GELU_QUICK);
    gelu_quick_impl(x)
}

pub(crate) fn compiled_scale_shift(
    args: (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_SCALE_SHIFT);
    scale_shift_impl(args)
}

pub(crate) fn compiled_scale_modulate_matching_one(
    args: (&Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_SCALE_MODULATE_MATCHING_ONE);
    scale_modulate_matching_one_impl(args)
}

pub(crate) fn compiled_scale_modulate_f32_one(
    args: (&Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_SCALE_MODULATE_F32_ONE);
    scale_modulate_f32_one_impl(args)
}

pub(crate) fn compiled_gated_tanh(
    args: (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_GATED_TANH);
    gated_tanh_impl(args)
}

pub(crate) fn compiled_swiglu(args: (&Array, &Array)) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_SWIGLU);
    swiglu_impl(args)
}

pub(crate) fn compiled_sigmoid_gate(
    args: (&Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_SIGMOID_GATE);
    sigmoid_gate_impl(args)
}

pub(crate) fn compiled_geglu(args: (&Array, &Array)) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_GEGLU);
    geglu_impl(args)
}

pub(crate) fn compiled_geglu_exact(
    args: (&Array, &Array),
) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_GEGLU_EXACT);
    geglu_exact_impl(args)
}

pub(crate) fn compiled_gelu_tanh(x: &Array) -> std::result::Result<Array, Exception> {
    note_extended_compile_trace(TRACE_GELU_TANH);
    gelu_tanh_ffn_impl(x)
}

/// The retained `mx.compile` transforms owned by the shared L1 layer (core six + OPT-16 shared
/// hot-path epilogues).
pub(crate) struct RetainedCompileGlue {
    pub(crate) gated: RetainedTernary,
    pub(crate) rope_rotate: RetainedSlice,
    pub(crate) modulate_matching_one: RetainedTernary,
    pub(crate) modulate_f32_one: RetainedTernary,
    pub(crate) gelu_exact: RetainedUnary,
    pub(crate) gelu_quick: RetainedUnary,
    pub(crate) scale_shift: RetainedTernary,
    pub(crate) scale_modulate_matching_one: RetainedBinary,
    pub(crate) scale_modulate_f32_one: RetainedBinary,
    pub(crate) gated_tanh: RetainedTernary,
    pub(crate) swiglu: RetainedBinary,
    pub(crate) sigmoid_gate: RetainedBinary,
    pub(crate) geglu: RetainedBinary,
    pub(crate) geglu_exact: RetainedBinary,
    pub(crate) gelu_tanh: RetainedUnary,
}

impl RetainedCompileGlue {
    fn new() -> Self {
        Self {
            gated: RetainedTernary::new(compile_retained(compiled_gated, true)),
            rope_rotate: RetainedSlice::new(compile_retained(compiled_rope_rotate, true)),
            modulate_matching_one: RetainedTernary::new(compile_retained(
                compiled_modulate_matching_one,
                true,
            )),
            modulate_f32_one: RetainedTernary::new(compile_retained(
                compiled_modulate_f32_one,
                true,
            )),
            gelu_exact: RetainedUnary::new(compile_retained(compiled_gelu_exact, true)),
            gelu_quick: RetainedUnary::new(compile_retained(compiled_gelu_quick, true)),
            scale_shift: RetainedTernary::new(compile_retained(compiled_scale_shift, true)),
            scale_modulate_matching_one: RetainedBinary::new(compile_retained(
                compiled_scale_modulate_matching_one,
                true,
            )),
            scale_modulate_f32_one: RetainedBinary::new(compile_retained(
                compiled_scale_modulate_f32_one,
                true,
            )),
            gated_tanh: RetainedTernary::new(compile_retained(compiled_gated_tanh, true)),
            swiglu: RetainedBinary::new(compile_retained(compiled_swiglu, true)),
            sigmoid_gate: RetainedBinary::new(compile_retained(compiled_sigmoid_gate, true)),
            geglu: RetainedBinary::new(compile_retained(compiled_geglu, true)),
            geglu_exact: RetainedBinary::new(compile_retained(compiled_geglu_exact, true)),
            gelu_tanh: RetainedUnary::new(compile_retained(compiled_gelu_tanh, true)),
        }
    }
}

thread_local! {
    static COMPILE_GLUE: Cell<bool> = const { Cell::new(false) };
    static RETAINED_COMPILE_GLUE: RefCell<Option<RetainedCompileGlue>> =
        const { RefCell::new(None) };
}

pub(crate) fn with_retained_compile_glue<T>(
    f: impl FnOnce(&mut RetainedCompileGlue) -> std::result::Result<T, Exception>,
) -> std::result::Result<T, Exception> {
    prepare_retained_compilation_thread();
    RETAINED_COMPILE_GLUE.with(|slot| {
        let mut slot = slot.borrow_mut();
        f(slot.get_or_insert_with(RetainedCompileGlue::new))
    })
}

/// Release this thread's retained handles for the shared L1 layer.
pub fn release_retained_compile_glue() {
    RETAINED_COMPILE_GLUE.with(|slot| *slot.borrow_mut() = None);
}

/// Whether this thread currently owns retained handles for the shared L1 layer.
pub fn retained_compile_glue_installed() -> bool {
    RETAINED_COMPILE_GLUE.with(|slot| slot.borrow().is_some())
}

/// Exercise every retained handle owned by the shared L1 layer once for the release memory audit.
#[doc(hidden)]
pub fn exercise_retained_compile_inventory(input: &Array) -> Result<()> {
    let output = with_retained_compile_glue(|compiled| {
        compiled.gated.call(SITE_GATED, (input, input, input))
    })?;
    output.eval()?;
    drop(output);

    let args = [input.clone(), input.clone(), input.clone(), input.clone()];
    let outputs =
        with_retained_compile_glue(|compiled| compiled.rope_rotate.call(SITE_ROPE_ROTATE, &args))?;
    mlx_rs::transforms::eval(outputs.iter())?;
    drop(outputs);
    drop(args);

    for one_matches_scale in [true, false] {
        let output = with_retained_compile_glue(|compiled| {
            let handle = if one_matches_scale {
                &mut compiled.modulate_matching_one
            } else {
                &mut compiled.modulate_f32_one
            };
            handle.call(SITE_MODULATE, (input, input, input))
        })?;
        output.eval()?;
        drop(output);
    }

    let output =
        with_retained_compile_glue(|compiled| compiled.gelu_exact.call(SITE_GELU_EXACT, input))?;
    output.eval()?;
    drop(output);

    let output =
        with_retained_compile_glue(|compiled| compiled.gelu_quick.call(SITE_GELU_QUICK, input))?;
    output.eval()?;
    drop(output);
    Ok(())
}

/// Enable/disable the compiled elementwise glue on the current thread.
pub fn set_compile_glue(on: bool) {
    COMPILE_GLUE.set(on);
}

/// Whether the compiled elementwise glue is currently enabled on the current thread (always
/// `false` while [`crate::op_mode::OpMode::Composable`] is active).
pub fn compile_glue() -> bool {
    !crate::op_mode::is_composable_mode() && COMPILE_GLUE.get()
}

/// RAII guard that enables the compiled elementwise glue for its lifetime and restores the current
/// thread's prior `COMPILE_GLUE` value on drop.
#[must_use = "dropping the guard restores the prior compile-glue setting; bind it for the render's lifetime"]
pub struct CompileGlueGuard {
    prev: bool,
}

impl CompileGlueGuard {
    /// Turn compiled glue on, remembering the prior value to restore on drop.
    pub fn enable() -> Self {
        Self {
            prev: COMPILE_GLUE.replace(true),
        }
    }
}

impl Drop for CompileGlueGuard {
    fn drop(&mut self) {
        COMPILE_GLUE.set(self.prev);
    }
}

/// Shared f32 tolerance for compiled-vs-eager elementwise-glue fast paths (4 ULP).
pub const COMPILED_GLUE_F32_ULP_TOL: f32 = 4.0 * f32::EPSILON;

/// Peak relative divergence `max|a-b| / max(max|b|, 1e-12)` between two arrays (cast to f32).
pub fn max_rel_diff(a: &Array, b: &Array) -> f32 {
    let a = a.as_dtype(Dtype::Float32).unwrap();
    let b = b.as_dtype(Dtype::Float32).unwrap();
    let num = max(abs(subtract(&a, &b).unwrap()).unwrap(), None)
        .unwrap()
        .item::<f32>();
    let den = max(abs(&b).unwrap(), None).unwrap().item::<f32>();
    num / den.max(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_scope_cpu_switches_default_stream_and_preserves_body_error() {
        let policy = MlxExecPolicy::new();
        let cpu_idx = Stream::cpu().get_index().unwrap();
        let before = mlx_rs::task_local_default_stream();
        let observed_idx = policy
            .stream_scope(StreamScope::Cpu, || {
                let active = mlx_rs::task_local_default_stream()
                    .expect("StreamScope::Cpu must install a task-local CPU stream");
                Ok(active.get_index()?)
            })
            .unwrap();
        assert_eq!(observed_idx, cpu_idx);
        assert_eq!(
            mlx_rs::task_local_default_stream().map(|s| s.get_index().unwrap()),
            before.map(|s| s.get_index().unwrap())
        );

        let err: Result<()> =
            policy.stream_scope(StreamScope::Cpu, || Err(Error::Msg("primary".into())));
        assert!(matches!(err, Err(Error::Msg(ref m)) if m == "primary"));
    }

    #[test]
    fn shared_retained_epilogues_match_eager_and_bypass_in_composable_mode() {
        use crate::adaln::{
            gated, gated_impl, gated_tanh, gated_tanh_eager, modulate, modulate_eager,
            rms_norm_modulate, rms_norm_scale_modulate, scale_modulate, scale_modulate_eager,
            scale_shift, scale_shift_eager,
        };
        use crate::mlp::{
            geglu, geglu_eager, geglu_exact, geglu_exact_eager, gelu_tanh, gelu_tanh_compiled,
            sigmoid_gate, sigmoid_gate_eager, swiglu, swiglu_eager,
        };
        use crate::norm::{rms_norm, rms_norm_unscaled};
        use crate::op_mode::{with_op_mode, OpMode};

        release_retained_compile_glue();
        reset_compile_trace_counts();

        let mk = |vals: &[f32], shape: &[i32], dt: Dtype| -> Array {
            Array::from_slice(vals, shape).as_dtype(dt).unwrap()
        };
        let vals_a = [-1.75f32, -0.5, 0.25, 1.5, 2.25, -0.125, 0.875, -1.0];
        let vals_b = [0.5f32, -0.25, 1.25, -0.75, 0.125, 0.625, -1.125, 0.375];
        let vals_c = [0.25f32, 0.75, -0.5, 0.125, -0.375, 1.0, -0.25, 0.5];
        let w_vals = [1.1f32, 0.9, 1.05, 0.95];

        for dt in [Dtype::Float32, Dtype::Bfloat16, Dtype::Float16] {
            let tol = match dt {
                Dtype::Float32 => COMPILED_GLUE_F32_ULP_TOL,
                Dtype::Float16 => 2.0e-3,
                Dtype::Bfloat16 => 2.0e-2,
                _ => unreachable!(),
            };
            let x = mk(&vals_a, &[1, 2, 4], dt);
            let s = mk(&vals_b, &[1, 2, 4], dt);
            let b = mk(&vals_c, &[1, 2, 4], dt);
            let w = mk(&w_vals, &[4], dt);

            set_compile_glue(false);
            let e_mod_t = modulate_eager(&x, &s, &b, true).unwrap();
            let e_mod_f = modulate_eager(&x, &s, &b, false).unwrap();
            let e_gated = gated_impl((&x, &s, &b)).unwrap();
            let e_ss = scale_shift_eager(&x, &s, &b).unwrap();
            let e_sm_t = scale_modulate_eager(&x, &s, true).unwrap();
            let e_sm_f = scale_modulate_eager(&x, &s, false).unwrap();
            let e_gtanh = gated_tanh_eager(&x, &s, &b).unwrap();
            let e_rm_w = modulate_eager(&rms_norm(&x, &w, 1e-6).unwrap(), &s, &b, true).unwrap();
            let e_rm_u =
                modulate_eager(&rms_norm_unscaled(&x, 1e-6).unwrap(), &s, &b, false).unwrap();
            let e_rsm = scale_modulate_eager(&rms_norm(&x, &w, 1e-6).unwrap(), &s, false).unwrap();
            let e_swiglu = swiglu_eager(&x, &b).unwrap();
            let e_siggate = sigmoid_gate_eager(&x, &s).unwrap();
            let e_geglu = geglu_eager(&x, &b).unwrap();
            let e_geglu_ex = geglu_exact_eager(&x, &b).unwrap();
            let e_gelu_t = gelu_tanh(&x).unwrap();

            let _guard = CompileGlueGuard::enable();
            let c_mod_t = modulate(&x, &s, &b, true).unwrap();
            let c_mod_f = modulate(&x, &s, &b, false).unwrap();
            let c_gated = gated(&x, &s, &b).unwrap();
            let c_ss = scale_shift(&x, &s, &b).unwrap();
            let c_sm_t = scale_modulate(&x, &s, true).unwrap();
            let c_sm_f = scale_modulate(&x, &s, false).unwrap();
            let c_gtanh = gated_tanh(&x, &s, &b).unwrap();
            let c_rm_w = rms_norm_modulate(&x, Some(&w), &s, &b, 1e-6, true).unwrap();
            let c_rm_u = rms_norm_modulate(&x, None, &s, &b, 1e-6, false).unwrap();
            let c_rsm = rms_norm_scale_modulate(&x, Some(&w), &s, 1e-6, false).unwrap();
            let c_swiglu = swiglu(&x, &b).unwrap();
            let c_siggate = sigmoid_gate(&x, &s).unwrap();
            let c_geglu = geglu(&x, &b).unwrap();
            let c_geglu_ex = geglu_exact(&x, &b).unwrap();
            let c_gelu_t = gelu_tanh_compiled(&x).unwrap();

            for (name, compiled, eager) in [
                ("modulate(true)", &c_mod_t, &e_mod_t),
                ("modulate(false)", &c_mod_f, &e_mod_f),
                ("gated", &c_gated, &e_gated),
                ("scale_shift", &c_ss, &e_ss),
                ("scale_modulate(true)", &c_sm_t, &e_sm_t),
                ("scale_modulate(false)", &c_sm_f, &e_sm_f),
                ("gated_tanh", &c_gtanh, &e_gtanh),
                ("rms_norm_modulate(weighted)", &c_rm_w, &e_rm_w),
                ("rms_norm_modulate(unscaled)", &c_rm_u, &e_rm_u),
                ("rms_norm_scale_modulate", &c_rsm, &e_rsm),
                ("swiglu", &c_swiglu, &e_swiglu),
                ("sigmoid_gate", &c_siggate, &e_siggate),
                ("geglu", &c_geglu, &e_geglu),
                ("geglu_exact", &c_geglu_ex, &e_geglu_ex),
                ("gelu_tanh_compiled", &c_gelu_t, &e_gelu_t),
            ] {
                assert_eq!(
                    compiled.dtype(),
                    eager.dtype(),
                    "{name} dtype mismatch for {dt:?}"
                );
                let diff = max_rel_diff(compiled, eager);
                assert!(
                    diff <= tol,
                    "{name} compiled vs eager rel_diff={diff} > {tol} for {dt:?}"
                );
            }
        }

        // Verify OpMode::Composable bypasses retained compiled closures completely even while
        // CompileGlueGuard is active.
        release_retained_compile_glue();
        reset_compile_trace_counts();
        let x = mk(&vals_a, &[1, 2, 4], Dtype::Float32);
        let s = mk(&vals_b, &[1, 2, 4], Dtype::Float32);
        let b = mk(&vals_c, &[1, 2, 4], Dtype::Float32);
        {
            let _guard = CompileGlueGuard::enable();
            with_op_mode(OpMode::Composable, || {
                let _ = scale_shift(&x, &s, &b).unwrap();
                let _ = scale_modulate(&x, &s, true).unwrap();
                let _ = scale_modulate(&x, &s, false).unwrap();
                let _ = gated_tanh(&x, &s, &b).unwrap();
                let _ = swiglu(&x, &b).unwrap();
                let _ = sigmoid_gate(&x, &s).unwrap();
                let _ = geglu(&x, &b).unwrap();
                let _ = geglu_exact(&x, &b).unwrap();
                let _ = gelu_tanh_compiled(&x).unwrap();
            });
        }
        assert!(
            !retained_compile_glue_installed(),
            "OpMode::Composable must never initialize retained compile handles"
        );
        assert_eq!(
            all_extended_compile_trace_counts(),
            [0; 9],
            "OpMode::Composable must never trace any extended compiled epilogue"
        );

        // Verify shapeless retained reuse: calling twice with different shapes traces only once.
        {
            let _guard = CompileGlueGuard::enable();
            let x2 = mk(&vals_a[..4], &[1, 1, 4], Dtype::Float32);
            let s2 = mk(&vals_b[..4], &[1, 1, 4], Dtype::Float32);
            let b2 = mk(&vals_c[..4], &[1, 1, 4], Dtype::Float32);
            for (xa, sa, ba) in [(&x, &s, &b), (&x2, &s2, &b2)] {
                scale_shift(xa, sa, ba).unwrap().eval().unwrap();
                scale_modulate(xa, sa, true).unwrap().eval().unwrap();
                scale_modulate(xa, sa, false).unwrap().eval().unwrap();
                gated_tanh(xa, sa, ba).unwrap().eval().unwrap();
                swiglu(xa, ba).unwrap().eval().unwrap();
                sigmoid_gate(xa, sa).unwrap().eval().unwrap();
                geglu(xa, ba).unwrap().eval().unwrap();
                geglu_exact(xa, ba).unwrap().eval().unwrap();
                gelu_tanh_compiled(xa).unwrap().eval().unwrap();
            }
        }
        assert_eq!(
            all_extended_compile_trace_counts(),
            [1; 9],
            "each extended retained epilogue must trace once per dtype/rank signature"
        );

        release_retained_compile_glue();
    }
}
