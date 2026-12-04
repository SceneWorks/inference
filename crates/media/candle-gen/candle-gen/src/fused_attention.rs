//! Fused-attention dispatch (sc-26691, SW-6130): the one decision point that routes an eligible
//! attention through the **FlashAttention-2** CUDA kernel, and everything else through the
//! materialized, query-chunked path in [`crate::attention`].
//!
//! # One dispatch point for every model (SW-6130)
//!
//! The four shared helpers — [`crate::attention::sdpa_budgeted_bhsd`],
//! [`crate::attention::sdpa_planned_bhsd`], [`crate::attention::sdpa_budgeted_flat`] and
//! [`crate::attention::sdpa_planned_flat`] — consult [`route_attention_kernel`] on every call, so
//! every provider that routes its attention through them takes the fused kernel when it can,
//! without a per-model opt-in. The rule is, in order:
//!
//! 1. the caller did not ask for the materialized path (the `*_materialized` entry points, the
//!    explicit opt-out for non-standard softmax, oracle tests and training-only code);
//! 2. the build compiled the kernel (`candle-gen/flash-attn`);
//! 3. the process-wide toggle ([`set_flash_attention_enabled`], default on) is on;
//! 4. no gradient can flow through the call: no operand is on the autograd tape
//!    ([`Tensor::track_op`]), and the thread is not inside a training scope
//!    ([`with_materialized_attention`], entered by the shared training-job and gradient-checkpoint
//!    drivers, whose detached stash forward would otherwise hide the tape from rule 4's first half);
//! 5. [`select_attention_kernel`] accepts the operands (device, arch, dtype, mask, shape, ABI).
//!
//! Each call increments exactly one process-wide counter — the fused kernel, or the reason it was
//! refused — readable through [`attention_path_counts`] / [`take_attention_path_counts`].
//!
//! ## The softmax contract
//!
//! The fused kernel computes the **plain last-axis softmax** of `q·kᵀ·scale` (in f32, with the
//! probabilities rounded to the value dtype for `P·V`). When it is taken, the caller's `softmax`
//! closure is **not called**. So the flash-eligible helpers are only correct for a closure that is
//! `softmax_last_dim`, the composable `softmax(_, D::Minus1)`, or an f32-upcast-then-cast-back
//! variant of either. Any other closure — sinks, clamps, a temperature, masking or scaling inside
//! the closure, a counting or sabotaging test wrapper — must call a `*_materialized` entry point.
//!
//! # Why this exists
//!
//! [`crate::attention`]'s budgeted path materializes the `[B, H, block, Sk]` scores tensor. That is
//! the right guard for the i32 indexing hazard, but it is the wrong *kernel* for a very long joint
//! sequence: at MiniMax-H3's ~141k-row packed sequence (56 heads, `head_dim` 128) the 1e9 budget
//! splits every layer into ~1,100 query chunks, each re-reading all of K and V, which measured at
//! ≈6+ minutes per DiT forward. FlashAttention streams the scores through on-chip memory, so no
//! `[.., Sq, Sk]` tensor exists at all and the i32 hazard the budget guards never arises.
//!
//! # Selection is pure, and the refusals are typed
//!
//! [`flash_eligibility`] is a pure function of the build, the device kind, the dtype, the shapes and
//! whether a mask is present, so every refusal is unit-testable on the CPU lane without a CUDA
//! toolkit. The kernel is taken only when **all** of these hold:
//!
//! - the build enables `candle-gen/flash-attn` (it compiles CUTLASS kernels and needs nvcc);
//! - the tensors live on a CUDA device **whose compute capability the compiled fatbin serves**:
//!   at least sm_8.0 (FlashAttention-2's floor) and covered by the vendored
//!   `vendor/candle-flash-attn` `-gencode` ladder (SASS within one major, PTX forward), read back
//!   through `build.rs` ([`crate::cuda_arch::FatbinLadder::flash_from_build`]). A cubin-only
//!   kernel with no image for the device would not error — it would leave the output unwritten —
//!   so an uncovered device always takes the budgeted path. The capability is read once per GPU
//!   ordinal and cached;
//! - the dtype is bf16 or f16 (the kernel has no f32 path — f32 callers keep their numerics), and
//!   q, k and v share it and share one device (the kernel reads all three as one element type);
//! - there is **no additive mask** — the wrapper exposes only dense / causal, and an arbitrary
//!   additive bias cannot be expressed, so a masked call keeps the budgeted path;
//! - q/k/v are rank 4, share the batch, K and V share their shape, the query heads are a multiple of
//!   the KV heads, and the common `head_dim` is a multiple of 8 and at most
//!   [`FLASH_MAX_HEAD_DIM`];
//! - every stride and extent the kernel receives fits its `u32` parameter ABI: the batch / row /
//!   head strides of the `[B, S, H, D]` views `flash_bhsd` actually hands it (the operand's own
//!   strides when its last dim is unit-stride, else those of the contiguous copy), and the
//!   contiguous output's `Sq·H·D` batch stride. candle-flash-attn's dense path converts these
//!   checked too, but refusing here keeps an oversized call on the budgeted path instead of
//!   failing it.
//!
//! # Stream ordering
//!
//! candle-flash-attn launches on CUDA stream 0 (the legacy default stream). candle-gen's devices
//! are built by `Device::new_cuda`, which uses the context's default stream, so the kernel is
//! ordered against every other op the media lane issues. A device created on its *own*
//! non-blocking stream (`Device::new_cuda_with_stream`) would NOT be ordered against it. No media
//! provider builds one, but candle-llm's graph runner does and its vision towers call the same
//! shared helpers, so such a device is refused ([`FlashRefusal::OwnStream`]) and takes the
//! materialized path.
//!
//! # Cancellation
//!
//! The fused kernel is one launch per call, so a cancel cannot land *inside* it. The planned
//! helpers check the plan's flag once before launching (returning [`crate::CandleError::Canceled`]);
//! the budgeted path keeps its between-chunk checks. Long sequences should additionally check
//! between layers, which is where a fused forward's cancel latency is bounded.
//!
//! # The opt-in INT8 QK kernel (SW-6131)
//!
//! A second fused kernel, SageAttention-style INT8 `Q·Kᵀ` attention
//! (`candle_quant_kernels::sage_attention`: Hadamard-rotated per-token INT8 Q/K, softmax-invariant
//! K centering, bf16/f16 V, f32 softmax), is **lossy**, so it is never a default (epic E2). A caller
//! opts in for a stretch of work on its own thread with [`with_int8_attention`] /
//! [`enter_int8_attention`] (Krea's `int8_attention` engine option is the one adopter). Inside that
//! scope the router tries it **first**, after the shared materialized / autograd gate (training
//! never sees it) and before FlashAttention: an eligible call (CUDA sm_80+, bf16/f16 — or f32, run
//! at bf16 — no mask, head dim up to 128 — zero-padded to 64 / 128, [`LossyOperandAdapt`] — every
//! INT8 buffer within `i32` indexing, kernel compiled) takes
//! [`AttentionKernel::Int8`]; any other call falls through to the flash rule unchanged and the reason
//! is counted in [`AttentionPathCounts::int8_refusals`]. The flash toggle does not gate it — the
//! scope is its own explicit switch. It is one-plus-quantizer launches per call, so the planned
//! helpers' single pre-launch cancel check covers it exactly as it covers flash.
//!
//! # The opt-in Sol-Attn sparse kernel (SW-6137)
//!
//! A third fused kernel, comfy-kitchen's Sol-Attn (`candle_quant_kernels::sol_attention`: 64-token
//! blocks, INT8 block routing by pooled centroid scores, exact INT8 attention over the routed
//! blocks plus one pooled term per unrouted block), changes the output by design, so it is opt-in
//! only, like INT8: [`with_sol_attention`] / [`enter_sol_attention`] with a [`SolConfig`] (Wan's
//! `sol_attention` engine option is the one adopter). Inside that scope the router offers the call
//! to it **first** (before INT8 and FlashAttention), after the same materialized / autograd gate,
//! so training never reaches it (E9). An eligible call (CUDA sm_80+, bf16/f16 — or f32, run at
//! bf16 — no mask, head dim up to 128 — zero-padded to 128, [`LossyOperandAdapt`] —
//! self-attention `Sq == Sk` with K/V shaped like Q, at most 8,192 blocks, every buffer within
//! `i32` indexing, kernel compiled) takes [`AttentionKernel::Sol`]; any other call (Wan's text
//! cross-attention, for one) falls through to the INT8 / flash rule unchanged and the reason is
//! counted in [`AttentionPathCounts::sol_refusals`]. It is a fixed sequence of launches per call,
//! so the planned helpers' single pre-launch cancel check covers it as it covers flash (E7).
//!
//! # One job-level opt-in for every model (SW-6132)
//!
//! Both lossy kernels are also one shared, job-level decision, the opt-in twin of the flash toggle:
//! [`set_lossy_attention`] with a [`LossyAttentionOptIns`] (`int8` / `sol`, each `None` = off by
//! default) applies to **every** shared-helper call in the process, so any model whose attention
//! routes through these helpers can opt in — no per-engine option needed. The product worker runs
//! one job per GPU process and sets it at job start, resetting it at job end. The routing rule is
//! unchanged: each call is still offered to Sol-Attn, then INT8, after the materialized / autograd
//! gate, and a call either cannot serve falls through to flash / budgeted with its refusal counted.
//! A thread scope (an engine option: Krea's `int8_attention`, Wan's `sol_attention`) wins over the
//! job switch for the calls inside it ([`requested_opt_ins`]). Which providers route attention
//! through the shared helpers at all, and which lossy kernels each one's attention can take, is the
//! catalog's `shared_attention_routing` (a provider that does not, or a kernel its attention can
//! never take, is refused upfront by `admit_lossy_attention`, never silently rendered exact).
//!
//! A provider that picks between a native-dtype path into these helpers and its own upcast /
//! materialized fallback by asking the router must test [`AttentionKernel::is_fused`], never
//! `== AttentionKernel::Flash`: an opted-in INT8 / Sol-Attn route is fused too, and treating it as
//! "not flash" would send the call to the fallback, losing flash without running the lossy kernel.

#[cfg(test)]
use candle_core::DType;
use candle_core::Tensor;

use crate::attention::{
    sdpa_budgeted_bhsd, sdpa_budgeted_bhsd_materialized, sdpa_planned_bhsd,
    sdpa_planned_bhsd_materialized, AttentionPlan,
};

#[cfg(test)]
use candle_layers::attention::{
    first_grad_tracked_refusal, flat_as_bhsd, lossy_adapt_for, record_route,
    reset_grad_tracked_warned, route_ready, AttentionSite, FusedKernel, OptInRefusals,
};

pub use candle_layers::attention::{
    arm_int8_operand_capture, attention_path_counts, enter_int8_attention,
    enter_materialized_attention, enter_sol_attention, flash_arch_supported,
    flash_attention_enabled, flash_device, flash_eligibility, flash_gate_refusal, flash_route,
    in_int8_attention_scope, in_materialized_attention_scope, in_sol_attention_scope,
    int8_attention_config, int8_device, int8_eligibility, int8_operand_adapt, int8_route,
    lossy_attention, lossy_call_adapt, record_attention_path, record_int8_refusal,
    record_sol_refusal, requested_lossy_attention, requested_opt_ins, route_attention_kernel,
    select_attention_kernel, set_flash_attention_enabled, set_lossy_attention,
    sol_attention_config, sol_eligibility, sol_operand_adapt, sol_route,
    take_attention_path_counts, take_int8_operand_capture, with_int8_attention,
    with_int8_attention_config, with_int8_attention_if, with_materialized_attention,
    with_sol_attention, AttentionKernel, AttentionPathCounts, CapturedAttention, FlashDevice,
    FlashGate, FlashOperand, FlashRefusal, Int8AttentionConfig, Int8AttentionScope, Int8Device,
    Int8Refusal, Int8RefusalCounts, KCentering, LossyAdaptCounts, LossyAttentionOptIns,
    LossyAttentionRefusal, LossyOperandAdapt, MaterializedAttentionScope, PvPrecision,
    SolAttentionScope, SolConfig, SolRefusalCounts, SolRouteRefusal, SolSelection,
    FLASH_ATTN_COMPILED, FLASH_MAX_HEAD_DIM, FLASH_MIN_COMPUTE_CAP, INT8_ATTN_COMPILED,
    INT8_MIN_COMPUTE_CAP, SOL_ATTN_COMPILED, SOL_HEAD_DIM, SOL_MIN_COMPUTE_CAP,
};

/// Candidate-only seam for callers owning a separate replay/tape fallback.
/// Select outside the tape fold: `Some` carries the native custom backward;
/// `None` means reference mode, unsupported input, or cached compile refusal.
/// Allocation and execution errors propagate. The caller retains its existing
/// cancellation checks and must not wrap a successful candidate in another
/// autograd owner. Standard unmasked SDPA only, with no dropout or softcap.
pub fn try_training_sdpa_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
) -> candle_core::Result<Option<Tensor>> {
    crate::training_attention::try_streaming(q, k, v, scale, mask.is_some())
}

/// First-order training SDPA. The experimental streaming candidate is explicitly
/// scoped by [`crate::training_attention::with_training_attention_mode`]. Callers
/// must supply ordinary last-axis softmax (possibly upcast to f32), with no
/// dropout, softcap or other score transform. Masks always retain the reference.
/// Cancellation is checked before launch; a native launch cannot be interrupted.
///
/// Several providers also run their *inference* attention through this entry point, so the
/// fallback is the flash-eligible [`sdpa_planned_bhsd`]: under autograd (an operand on the tape)
/// or inside a training scope ([`with_materialized_attention`]) the router refuses the fused
/// kernel, so a training step is exactly the materialized path it always was.
pub fn training_sdpa_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
    softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
    plan: AttentionPlan<'_>,
) -> crate::Result<Tensor> {
    if plan.is_cancelled() {
        return Err(crate::CandleError::Canceled);
    }
    if let Some(out) = crate::training_attention::try_streaming(q, k, v, scale, mask.is_some())? {
        return Ok(out);
    }
    if q.track_op() || k.track_op() || v.track_op() || candle_layers::op_mode::is_composable_mode()
    {
        // A real training or composable-mode call: take the materialized path directly so it
        // counts as materialized (not as a leak), never re-enters `try_training_sdpa_hook`, and
        // runs the caller's `softmax` (a non-differentiable one is replaced, see
        // [`training_sdpa_budgeted_bhsd`]).
        return sdpa_planned_bhsd_materialized(q, k, v, scale, mask, softmax, plan);
    }
    sdpa_planned_bhsd(q, k, v, scale, mask, softmax, plan)
}

/// Legacy-budget overload of [`training_sdpa_bhsd`], retaining the exact
/// composable fallback. GQA inputs must be expanded by the caller when the
/// reference requires it; the candidate itself can sum grouped KV gradients.
/// The fallback routes like [`training_sdpa_bhsd`]'s: fused only when no gradient can flow.
/// A differentiable `softmax` runs verbatim; on tracked scores one whose output is off the tape
/// (`softmax_last_dim`) is replaced by the composable standard softmax, which keeps the gradient.
pub fn training_sdpa_budgeted_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
    softmax: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
    budget: usize,
) -> candle_core::Result<Tensor> {
    if let Some(out) = crate::training_attention::try_streaming(q, k, v, scale, mask.is_some())? {
        return Ok(out);
    }
    if q.track_op() || k.track_op() || v.track_op() || candle_layers::op_mode::is_composable_mode()
    {
        return sdpa_budgeted_bhsd_materialized(q, k, v, scale, mask, softmax, budget);
    }
    sdpa_budgeted_bhsd(q, k, v, scale, mask, softmax, budget)
}

/// The most score elements one [`training_sdpa_standard_bhsd`] call's reference owner holds at
/// once, in its forward and in its backward recompute (its query tiles never exceed it, whatever
/// the caller's budget): the bound a trainer's memory estimate prices training attention at.
pub const TRAINING_SCORE_TILE_ELEMENTS: u64 =
    crate::reference_training_attention::REFERENCE_SCORE_TILE_ELEMENTS;

/// Known standard composable-softmax training contract. Reference uses a single
/// dense autograd owner instead of retaining every score intermediate per layer.
/// Arbitrary softmax callbacks must use `training_sdpa_bhsd` above. An untracked call the router would
/// fuse (an inference forward) takes the fused kernel; every other call keeps the streaming / reference
/// owners and the always-materialized [`crate::attention::sdpa_planned_bhsd_materialized`] fallback.
pub fn training_sdpa_standard_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
    plan: AttentionPlan<'_>,
) -> crate::Result<Tensor> {
    if plan.is_cancelled() {
        return Err(crate::CandleError::Canceled);
    }
    // An inference forward through this training-shaped entry point (Krea control runs its frozen
    // DiT and branch through it): when the shared router would fuse the call, do so. Under autograd
    // or a training scope the router refuses and the owners below run exactly as before.
    if route_attention_kernel(q, k, v, mask).is_fused() {
        return sdpa_planned_bhsd(
            q,
            k,
            v,
            scale,
            mask,
            |s| candle_nn::ops::softmax(s, candle_core::D::Minus1),
            plan,
        );
    }
    if let Some(out) = crate::training_attention::try_streaming(q, k, v, scale, mask.is_some())? {
        return Ok(out);
    }
    if let Some(out) = crate::reference_training_attention::try_forward(q, k, v, scale, mask, plan)?
    {
        return Ok(out);
    }
    crate::attention::sdpa_planned_bhsd_materialized(
        q,
        k,
        v,
        scale,
        mask,
        |s| candle_nn::ops::softmax(s, candle_core::D::Minus1),
        plan,
    )
}

/// The pure dims/strides of [`flat_as_bhsd`]'s view, for the routing unit tests.
#[cfg(test)]
fn flat_as_bhsd_layout(dims: [usize; 3], strides: [usize; 3]) -> ([usize; 4], [usize; 4]) {
    let [n, s, d] = dims;
    let [sn, ss, sd] = strides;
    ([n, 1, s, d], [sn, ss, ss, sd])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{AttentionBudget, ATTN_SCORES_BUDGET};
    use candle_core::Device;
    use candle_nn::ops::softmax_last_dim;

    const H3: [usize; 4] = [1, 56, 4096, 128];

    const SM120: FlashDevice = FlashDevice::Cuda {
        compute_cap: Some(120),
        supported: true,
    };

    /// Row-major strides of `dims`.
    fn contiguous(dims: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        strides
    }

    /// The eligibility of contiguous operands of one dtype on one device.
    fn elig(
        compiled: bool,
        device: FlashDevice,
        dtype: DType,
        q: &[usize],
        k: &[usize],
        v: &[usize],
        masked: bool,
    ) -> AttentionKernel {
        let (qs, ks, vs) = (contiguous(q), contiguous(k), contiguous(v));
        let op = |dims, strides| FlashOperand {
            dtype,
            dims,
            strides,
        };
        flash_eligibility(
            compiled,
            device,
            true,
            op(q, &qs),
            op(k, &ks),
            op(v, &vs),
            masked,
        )
    }

    fn pick(dtype: DType, q: &[usize], k: &[usize], masked: bool) -> AttentionKernel {
        elig(true, SM120, dtype, q, k, k, masked)
    }

    fn shipped_ladder() -> crate::cuda_arch::FatbinLadder {
        // The vendored fatbin at the SceneWorks cap=80 baseline: sm_80/90/120 SASS + compute_120.
        crate::cuda_arch::FatbinLadder::explicit_plus_baseline("90,120", "120", "80")
    }

    #[test]
    fn the_arch_guard_admits_only_devices_the_fatbin_serves() {
        let ladder = shipped_ladder();
        for cap in [80, 86, 89, 90, 120, 121, 130] {
            assert!(flash_arch_supported(Some(cap), &ladder), "sm_{cap}");
        }
        // Below FA2's floor, the datacenter-Blackwell gap (major 10), and an unreadable device.
        for cap in [Some(61), Some(75), Some(100), Some(103), None] {
            assert!(!flash_arch_supported(cap, &ladder), "{cap:?}");
        }
        // A cap=120-only build (no sm_80 rung) must not launch on Ampere.
        let native = crate::cuda_arch::FatbinLadder::explicit_plus_baseline("120", "", "120");
        assert!(!flash_arch_supported(Some(86), &native));
        assert!(flash_arch_supported(Some(120), &native));
        // An empty ladder is "unknown", which for a launch means "no".
        assert!(!flash_arch_supported(
            Some(120),
            &crate::cuda_arch::FatbinLadder::default()
        ));
    }

    #[test]
    fn an_unsupported_arch_refuses_before_any_shape_check() {
        let old = FlashDevice::Cuda {
            compute_cap: Some(75),
            supported: false,
        };
        assert_eq!(
            elig(true, old, DType::BF16, &H3, &H3, &H3, false),
            AttentionKernel::Budgeted(FlashRefusal::UnsupportedArch(Some(75)))
        );
    }

    #[test]
    fn a_device_on_its_own_stream_refuses_the_stream_zero_kernel() {
        assert_eq!(
            elig(
                true,
                FlashDevice::OwnStream,
                DType::BF16,
                &H3,
                &H3,
                &H3,
                false
            ),
            AttentionKernel::Budgeted(FlashRefusal::OwnStream)
        );
        assert_eq!(
            elig(true, SM120, DType::BF16, &H3, &H3, &H3, false),
            AttentionKernel::Flash
        );
    }

    /// The classification the rule above rests on, on real devices: `candle-llm` hands these shared
    /// helpers tensors on a stream of its own whenever CUDA graphs are on.
    #[cfg(feature = "flash-attn")]
    #[test]
    fn flash_device_tells_an_own_stream_device_from_the_legacy_one() {
        let (Ok(legacy), Ok(own)) = (Device::new_cuda(0), Device::new_cuda_with_stream(0)) else {
            eprintln!("skipped: no CUDA device");
            return;
        };
        assert!(matches!(flash_device(&legacy), FlashDevice::Cuda { .. }));
        assert_eq!(flash_device(&own), FlashDevice::OwnStream);
    }

    #[test]
    fn the_h3_dit_shape_takes_the_fused_kernel_in_bf16_and_f16() {
        assert_eq!(pick(DType::BF16, &H3, &H3, false), AttentionKernel::Flash);
        assert_eq!(pick(DType::F16, &H3, &H3, false), AttentionKernel::Flash);
        // Cross-attention: a different key length is fine.
        assert_eq!(
            pick(DType::BF16, &H3, &[1, 56, 300, 128], false),
            AttentionKernel::Flash
        );
        // Grouped-query: KV heads dividing the query heads is fine.
        assert_eq!(
            pick(DType::BF16, &H3, &[1, 8, 4096, 128], false),
            AttentionKernel::Flash
        );
        // The Qwen3-VL tower's 72 is a multiple of 8.
        let vit = [1, 16, 4032, 72];
        assert_eq!(pick(DType::BF16, &vit, &vit, false), AttentionKernel::Flash);
    }

    #[test]
    fn every_refusal_is_typed_and_ordered() {
        use AttentionKernel::Budgeted;
        let f = |compiled, cuda: bool, dtype| {
            let device = if cuda { SM120 } else { FlashDevice::NotCuda };
            elig(compiled, device, dtype, &H3, &H3, &H3, false)
        };
        assert_eq!(
            f(false, true, DType::BF16),
            Budgeted(FlashRefusal::NotCompiled)
        );
        assert_eq!(f(true, false, DType::BF16), Budgeted(FlashRefusal::NotCuda));
        assert_eq!(
            f(true, true, DType::F32),
            Budgeted(FlashRefusal::Dtype(DType::F32))
        );
        assert_eq!(
            pick(DType::BF16, &H3, &H3, true),
            Budgeted(FlashRefusal::Masked)
        );
    }

    #[test]
    fn shape_and_head_dim_guards_refuse_what_the_kernel_cannot_serve() {
        use AttentionKernel::Budgeted;
        let shape = Budgeted(FlashRefusal::Shape);
        // Rank 3 (the flat `[N, S, D]` shape) is not this dispatcher's.
        assert_eq!(pick(DType::BF16, &[56, 4096, 128], &H3, false), shape);
        // Batch mismatch.
        assert_eq!(pick(DType::BF16, &H3, &[2, 56, 4096, 128], false), shape);
        // KV heads that do not divide the query heads.
        assert_eq!(pick(DType::BF16, &H3, &[1, 5, 4096, 128], false), shape);
        // K and V disagreeing.
        assert_eq!(
            elig(
                true,
                SM120,
                DType::BF16,
                &H3,
                &H3,
                &[1, 56, 4095, 128],
                false
            ),
            shape
        );
        // Empty sequences.
        assert_eq!(pick(DType::BF16, &[1, 56, 0, 128], &H3, false), shape);
        // Head dims: not a multiple of 8, too wide, or mismatched q vs k.
        let hd = |d| Budgeted(FlashRefusal::HeadDim(d));
        assert_eq!(
            pick(DType::BF16, &[1, 56, 64, 100], &[1, 56, 64, 100], false),
            hd(100)
        );
        assert_eq!(
            pick(DType::BF16, &[1, 4, 64, 512], &[1, 4, 64, 512], false),
            hd(512)
        );
        assert_eq!(
            pick(DType::BF16, &[1, 56, 64, 128], &[1, 56, 64, 64], false),
            hd(128)
        );
    }

    #[test]
    fn q_k_v_must_share_one_dtype_and_one_device() {
        use AttentionKernel::Budgeted;
        let st = contiguous(&H3);
        let op = |dtype| FlashOperand {
            dtype,
            dims: &H3,
            strides: &st,
        };
        let (bf, f16) = (op(DType::BF16), op(DType::F16));
        assert_eq!(
            flash_eligibility(true, SM120, true, bf, bf, bf, false),
            AttentionKernel::Flash
        );
        for (k, v) in [(f16, bf), (bf, f16), (op(DType::F32), bf)] {
            assert_eq!(
                flash_eligibility(true, SM120, true, bf, k, v, false),
                Budgeted(FlashRefusal::MixedDtype)
            );
        }
        assert_eq!(
            flash_eligibility(true, SM120, false, bf, bf, bf, false),
            Budgeted(FlashRefusal::MixedDevice)
        );
    }

    #[test]
    fn strides_and_extents_beyond_the_kernels_u32_abi_refuse() {
        use AttentionKernel::Budgeted;
        let overflow = Budgeted(FlashRefusal::IndexOverflow);
        let max = u32::MAX as usize;
        let call = |q: &[usize], qs: &[usize], k: &[usize], ks: &[usize], vs: &[usize]| {
            let op = |dims, strides| FlashOperand {
                dtype: DType::BF16,
                dims,
                strides,
            };
            flash_eligibility(true, SM120, true, op(q, qs), op(k, ks), op(k, vs), false)
        };
        // The longest contiguous `[1, H, S, D]` whose `S·H·D` (the batch stride of q and of the
        // output) fits u32 takes the kernel; one more row does not.
        let (h, d) = (8usize, 128usize);
        let rows = max / (h * d);
        let fit = [1, h, rows, d];
        let st = contiguous(&fit);
        assert_eq!(call(&fit, &st, &fit, &st, &st), AttentionKernel::Flash);
        let over = [1, h, rows + 1, d];
        let so = contiguous(&over);
        assert_eq!(
            call(&over, &so, &fit, &st, &st),
            overflow,
            "q batch / output"
        );
        assert_eq!(
            call(&fit, &st, &over, &so, &so),
            overflow,
            "k/v batch stride"
        );
        // A small strided view: each oversized stride alone refuses — batch, head and sequence
        // (the `[B, S, H, D]` kernel view's row stride).
        let small = [2, 4, 16, 64];
        let ok = contiguous(&small);
        assert_eq!(call(&small, &ok, &small, &ok, &ok), AttentionKernel::Flash);
        for big in [
            [max + 1, 1024, 64, 1],
            [4096, max + 1, 64, 1],
            [4096, 1024, max + 1, 1],
        ] {
            assert_eq!(call(&small, &big, &small, &ok, &ok), overflow, "q {big:?}");
            assert_eq!(call(&small, &ok, &small, &big, &ok), overflow, "k {big:?}");
            assert_eq!(call(&small, &ok, &small, &ok, &big), overflow, "v {big:?}");
        }
        // A non-unit last stride is judged by the contiguous copy `flash_bhsd` makes, so huge
        // strides that the copy discards are fine...
        let gather = [1 << 40, 1 << 36, 1 << 33, 2];
        assert_eq!(
            call(&small, &gather, &small, &ok, &ok),
            AttentionKernel::Flash
        );
        // ...while the copy's own `S·H·D` still has to fit.
        assert_eq!(call(&over, &gather, &fit, &st, &st), overflow);
        // Strides whose rank disagrees with the dims are a shape error, not a launch.
        assert_eq!(
            call(&small, &ok[..3], &small, &ok, &ok),
            Budgeted(FlashRefusal::Shape)
        );
    }

    // -----------------------------------------------------------------------------------------
    // SW-6130 routing: pure decisions and counters. None of these runs attention (or any learned)
    // computation: they drive the pure router, record counts, or build zero-filled operands only to
    // read their layout / autograd state, and the entry-point probes fail on the operand rank before
    // a single matmul.
    // -----------------------------------------------------------------------------------------

    const OPEN: FlashGate = FlashGate {
        materialized: false,
        enabled: true,
        grad_tracked: false,
    };

    #[test]
    fn the_gate_refuses_in_rule_order() {
        let r = |materialized, enabled, grad_tracked, compiled| {
            flash_gate_refusal(
                FlashGate {
                    materialized,
                    enabled,
                    grad_tracked,
                },
                compiled,
            )
        };
        assert_eq!(r(false, true, false, true), None);
        // An explicit materialized request wins over everything, even a non-flash build.
        assert_eq!(
            r(true, false, true, false),
            Some(FlashRefusal::Materialized)
        );
        assert_eq!(
            r(false, false, true, false),
            Some(FlashRefusal::NotCompiled)
        );
        assert_eq!(r(false, false, true, true), Some(FlashRefusal::Disabled));
        assert_eq!(r(false, true, true, true), Some(FlashRefusal::GradTracked));
    }

    #[test]
    fn the_route_is_the_gate_then_the_eligibility_rule() {
        use AttentionKernel::Budgeted;
        let st = contiguous(&H3);
        let op = FlashOperand {
            dtype: DType::BF16,
            dims: &H3,
            strides: &st,
        };
        let route = |gate, masked| flash_route(gate, true, SM120, true, op, op, op, masked);
        assert_eq!(route(OPEN, false), AttentionKernel::Flash);
        // The toggle off, a materialized request and a taped operand each refuse a call that
        // would otherwise take the kernel.
        let off = FlashGate {
            enabled: false,
            ..OPEN
        };
        assert_eq!(route(off, false), Budgeted(FlashRefusal::Disabled));
        let mat = FlashGate {
            materialized: true,
            ..OPEN
        };
        assert_eq!(route(mat, false), Budgeted(FlashRefusal::Materialized));
        let taped = FlashGate {
            grad_tracked: true,
            ..OPEN
        };
        assert_eq!(route(taped, false), Budgeted(FlashRefusal::GradTracked));
        // An open gate defers to the eligibility rule: a mask still refuses.
        assert_eq!(route(OPEN, true), Budgeted(FlashRefusal::Masked));
        // A non-flash build refuses before any operand inspection.
        assert_eq!(
            flash_route(OPEN, false, SM120, true, op, op, op, false),
            Budgeted(FlashRefusal::NotCompiled)
        );
    }

    /// Every routed kernel lands in exactly one counter, the one its reason names.
    #[test]
    fn every_route_increments_exactly_its_own_counter() {
        use AttentionKernel::Budgeted;
        use FlashRefusal as R;
        type Field = fn(&AttentionPathCounts) -> u64;
        let cases: [(AttentionKernel, Field); 17] = [
            (AttentionKernel::Flash, |c| c.flash),
            (Budgeted(R::NotCompiled), |c| c.not_compiled),
            (Budgeted(R::NotCuda), |c| c.not_cuda),
            (Budgeted(R::UnsupportedArch(Some(75))), |c| {
                c.unsupported_arch
            }),
            (Budgeted(R::UnsupportedArch(None)), |c| c.unsupported_arch),
            (Budgeted(R::Dtype(DType::F32)), |c| c.dtype),
            (Budgeted(R::MixedDtype), |c| c.mixed_dtype_or_device),
            (Budgeted(R::MixedDevice), |c| c.mixed_dtype_or_device),
            (Budgeted(R::Masked), |c| c.masked),
            (Budgeted(R::Shape), |c| c.shape),
            (Budgeted(R::HeadDim(100)), |c| c.head_dim),
            (Budgeted(R::IndexOverflow), |c| c.index_overflow),
            (Budgeted(R::Disabled), |c| c.disabled),
            (Budgeted(R::GradTracked), |c| c.grad_tracked),
            (Budgeted(R::Materialized), |c| c.materialized),
            (Budgeted(R::Materialized), |c| c.materialized),
            (Budgeted(R::OwnStream), |c| c.own_stream),
        ];
        for (kernel, field) in cases {
            let before = attention_path_counts();
            record_attention_path(kernel);
            let delta = attention_path_counts().since(&before);
            assert_eq!(field(&delta), 1, "{kernel:?} missed its counter");
            assert_eq!(
                delta.total(),
                1,
                "{kernel:?} landed in more than one counter"
            );
            let budgeted = u64::from(kernel != AttentionKernel::Flash);
            assert_eq!(delta.budgeted(), budgeted, "{kernel:?}");
        }
    }

    #[test]
    fn take_drains_the_counters() {
        record_attention_path(AttentionKernel::Flash);
        record_attention_path(AttentionKernel::Budgeted(FlashRefusal::Masked));
        let drained = take_attention_path_counts();
        assert!(drained.flash >= 1 && drained.masked >= 1, "{drained:?}");
        // Serial test threads (`.cargo/config.toml`): nothing ran in between.
        assert_eq!(attention_path_counts(), AttentionPathCounts::default());
    }

    /// Zero-filled `[1, 2, 16, 8]` operands: an allocation, never an attention computation.
    fn zero_operands(dtype: DType) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
        let z = || Tensor::zeros((1, 2, 16, 8), dtype, &Device::Cpu);
        Ok((z()?, z()?, z()?))
    }

    /// What a CPU call reports once the gate is open: the build's first eligibility refusal.
    fn cpu_refusal() -> FlashRefusal {
        if FLASH_ATTN_COMPILED {
            FlashRefusal::NotCuda
        } else {
            FlashRefusal::NotCompiled
        }
    }

    #[test]
    fn the_toggle_round_trips_and_refuses_as_disabled() -> candle_core::Result<()> {
        let (q, k, v) = zero_operands(DType::BF16)?;
        assert!(flash_attention_enabled(), "the toggle defaults on");
        assert_eq!(
            route_attention_kernel(&q, &k, &v, None),
            AttentionKernel::Budgeted(cpu_refusal())
        );
        set_flash_attention_enabled(false);
        let off = route_attention_kernel(&q, &k, &v, None);
        set_flash_attention_enabled(true);
        // A non-flash build reports the missing kernel first; a flash build the switch.
        let want = if FLASH_ATTN_COMPILED {
            FlashRefusal::Disabled
        } else {
            FlashRefusal::NotCompiled
        };
        assert_eq!(off, AttentionKernel::Budgeted(want));
        assert!(flash_attention_enabled());
        Ok(())
    }

    #[test]
    fn a_training_scope_routes_materialized_and_nests() -> candle_core::Result<()> {
        let (q, k, v) = zero_operands(DType::BF16)?;
        let mat = AttentionKernel::Budgeted(FlashRefusal::Materialized);
        assert!(!in_materialized_attention_scope());
        let (outer, inner, after_inner) = with_materialized_attention(|| {
            let outer = route_attention_kernel(&q, &k, &v, None);
            let inner = with_materialized_attention(|| route_attention_kernel(&q, &k, &v, None));
            (outer, inner, in_materialized_attention_scope())
        });
        assert_eq!((outer, inner), (mat, mat));
        assert!(
            after_inner,
            "leaving the inner scope must keep the outer one"
        );
        assert!(!in_materialized_attention_scope());
        {
            let _guard = enter_materialized_attention();
            assert_eq!(route_attention_kernel(&q, &k, &v, None), mat);
        }
        assert!(
            !in_materialized_attention_scope(),
            "the guard restores on drop"
        );
        assert_eq!(
            route_attention_kernel(&q, &k, &v, None),
            AttentionKernel::Budgeted(cpu_refusal())
        );
        Ok(())
    }

    #[test]
    fn an_operand_on_the_tape_refuses_the_fused_kernel() -> candle_core::Result<()> {
        let (q, k, v) = zero_operands(DType::BF16)?;
        let taped = candle_core::Var::zeros((1, 2, 16, 8), DType::BF16, &Device::Cpu)?;
        let want = if FLASH_ATTN_COMPILED {
            FlashRefusal::GradTracked
        } else {
            FlashRefusal::NotCompiled
        };
        for (q, k, v) in [
            (taped.as_tensor(), &k, &v),
            (&q, taped.as_tensor(), &v),
            (&q, &k, taped.as_tensor()),
        ] {
            assert_eq!(
                route_attention_kernel(q, k, v, None),
                AttentionKernel::Budgeted(want)
            );
        }
        // A detached view of the same storage is off the tape again.
        assert_eq!(
            route_attention_kernel(&taped.as_tensor().detach(), &k, &v, None),
            AttentionKernel::Budgeted(cpu_refusal())
        );
        Ok(())
    }

    /// The `*_materialized` entry points count `Materialized` without consulting the router, and
    /// the flash-eligible ones count the router's reason. Rank-2 operands fail every helper at its
    /// first `dims4` / `dims3`, so no attention is computed.
    #[test]
    fn each_entry_point_counts_its_route() {
        use crate::attention::{
            sdpa_budgeted_bhsd_materialized, sdpa_budgeted_flat, sdpa_budgeted_flat_materialized,
            sdpa_planned_bhsd_materialized, sdpa_planned_flat, sdpa_planned_flat_materialized,
        };
        let bad = Tensor::zeros((4, 8), DType::F32, &Device::Cpu).unwrap();
        let sm = |s: &Tensor| softmax_last_dim(s);
        let plan = AttentionPlan::UNBOUNDED;
        let count = |f: &dyn Fn() -> bool| {
            let before = attention_path_counts();
            assert!(f(), "the probe call must fail on its operand rank");
            attention_path_counts().since(&before)
        };
        let materialized = [
            count(&|| sdpa_budgeted_bhsd_materialized(&bad, &bad, &bad, 1.0, None, sm, 8).is_err()),
            count(&|| {
                sdpa_planned_bhsd_materialized(&bad, &bad, &bad, 1.0, None, sm, plan).is_err()
            }),
            count(&|| sdpa_budgeted_flat_materialized(&bad, &bad, &bad, 1.0, sm, 8).is_err()),
            count(&|| sdpa_planned_flat_materialized(&bad, &bad, &bad, 1.0, sm, plan).is_err()),
        ];
        for delta in materialized {
            assert_eq!(delta.materialized, 1, "{delta:?}");
            assert_eq!(delta.total(), 1, "{delta:?}");
        }
        // The flash-eligible bhsd helpers route first: on the CPU the refusal is the build's.
        let routed = [
            count(&|| sdpa_budgeted_bhsd(&bad, &bad, &bad, 1.0, None, sm, 8).is_err()),
            count(&|| sdpa_planned_bhsd(&bad, &bad, &bad, 1.0, None, sm, plan).is_err()),
        ];
        for delta in routed {
            assert_eq!(delta.total(), 1, "{delta:?}");
            assert_eq!(delta.flash, 0, "{delta:?}");
            assert_eq!(delta.materialized, 0, "{delta:?}");
        }
        // The flat helpers refuse a non-rank-3 operand as a shape mismatch before any view.
        for delta in [
            count(&|| sdpa_budgeted_flat(&bad, &bad, &bad, 1.0, sm, 8).is_err()),
            count(&|| sdpa_planned_flat(&bad, &bad, &bad, 1.0, sm, plan).is_err()),
        ] {
            assert_eq!(delta.shape, 1, "{delta:?}");
            assert_eq!(delta.total(), 1, "{delta:?}");
        }
    }

    /// The flat `[N, S, D]` helpers route the free `[N, 1, S, D]` view: the pure layout map agrees
    /// with candle's own `unsqueeze` (so the router judges exactly what the kernel receives), and
    /// the kernel's view of it needs no copy.
    #[test]
    fn the_flat_layout_maps_to_n_single_head_rows_without_a_copy() -> candle_core::Result<()> {
        // SDXL's heads-into-batch self-attention at 1024² (N = B·H = 2·10, S = 4096, d = 64), and a
        // strided (sliced) operand.
        let base = Tensor::zeros((20, 4096, 64), DType::BF16, &Device::Cpu)?;
        let sliced = Tensor::zeros((20, 4096, 128), DType::BF16, &Device::Cpu)?.narrow(2, 0, 64)?;
        for t in [&base, &sliced] {
            let view = flat_as_bhsd(t)?;
            let dims: [usize; 3] = t.dims().try_into().unwrap();
            let strides: [usize; 3] = t.stride().try_into().unwrap();
            let (want_dims, want_strides) = flat_as_bhsd_layout(dims, strides);
            assert_eq!(view.dims(), want_dims);
            assert_eq!(view.stride(), want_strides);
            // The kernel's `[N, S, 1, D]` transpose keeps a unit last stride: passed through as-is.
            assert_eq!(view.transpose(1, 2)?.stride().last(), Some(&1));
        }
        let (dims, strides) = flat_as_bhsd_layout([20, 4096, 64], [4096 * 64, 64, 1]);
        let op = FlashOperand {
            dtype: DType::BF16,
            dims: &dims,
            strides: &strides,
        };
        assert_eq!(
            flash_eligibility(true, SM120, true, op, op, op, false),
            AttentionKernel::Flash
        );
        // A single-head 512-channel VAE mid block keeps the materialized path (head dim > 256).
        let (dims, strides) = flat_as_bhsd_layout([1, 16384, 512], [16384 * 512, 512, 1]);
        let vae = FlashOperand {
            dtype: DType::BF16,
            dims: &dims,
            strides: &strides,
        };
        assert_eq!(
            flash_eligibility(true, SM120, true, vae, vae, vae, false),
            AttentionKernel::Budgeted(FlashRefusal::HeadDim(512))
        );
        Ok(())
    }

    /// The inference-leak warning fires once per helper kind, then costs one relaxed load.
    #[test]
    fn the_grad_tracked_leak_warning_is_throttled_per_site() {
        // A dedicated site so other tests' routing cannot pre-arm it.
        let site = AttentionSite::PlannedFlat;
        reset_grad_tracked_warned(site);
        assert!(first_grad_tracked_refusal(site));
        assert!(!first_grad_tracked_refusal(site));
        assert!(!first_grad_tracked_refusal(site));
    }

    /// On the CPU every call refuses (`NotCuda` or `NotCompiled`), and the flash-eligible helper is
    /// then the materialized path verbatim — the same values, and the same typed cancel.
    #[test]
    fn the_cpu_path_is_the_planned_budgeted_path() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::Cpu;
        let q = Tensor::randn(0f32, 1.0, (1, 2, 16, 8), &dev)?;
        let k = Tensor::randn(0f32, 1.0, (1, 2, 16, 8), &dev)?;
        let v = Tensor::randn(0f32, 1.0, (1, 2, 16, 8), &dev)?;
        assert!(matches!(
            select_attention_kernel(&q, &k, &v, None),
            AttentionKernel::Budgeted(FlashRefusal::NotCompiled | FlashRefusal::NotCuda)
        ));
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        let got = sdpa_planned_bhsd(&q, &k, &v, 0.35, None, softmax_last_dim, plan)?;
        let want = sdpa_planned_bhsd_materialized(&q, &k, &v, 0.35, None, softmax_last_dim, plan)?;
        let d = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(d, 0.0);

        // A tripped flag on a *bounded* plan that actually chunks surfaces as `Canceled`.
        let cancel = crate::gen_core::CancelFlag::default();
        cancel.cancel();
        let tiny = AttentionPlan::budgeted(AttentionBudget::from_score_elements(64, false))
            .with_cancel(&cancel);
        let err = sdpa_planned_bhsd(&q, &k, &v, 0.35, None, softmax_last_dim, tiny).unwrap_err();
        assert!(matches!(err, crate::CandleError::Canceled), "{err:?}");
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // Inference compute — `#[ignore]`d, never part of normal CI. Run on a pinned validation GPU:
    //
    // CUDA_VISIBLE_DEVICES=<gpu> cargo test -p candle-gen --features flash-attn --lib \
    //   fused_attention::tests::cuda_ -- --ignored --nocapture --test-threads=1
    // -----------------------------------------------------------------------------------------

    /// `(max |a - b|, ‖a - b‖₂ / ‖b‖₂)` in f32.
    #[cfg(feature = "flash-attn")]
    fn errors(a: &Tensor, b: &Tensor) -> crate::Result<(f32, f32)> {
        let a = a.to_dtype(DType::F32)?;
        let b = b.to_dtype(DType::F32)?;
        let d = (&a - &b)?;
        let max = d.abs()?.max_all()?.to_scalar::<f32>()?;
        let num = d.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        let den = b.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        Ok((max, num / den.max(f32::MIN_POSITIVE)))
    }

    /// Flash vs the materialized path, through the **shared helpers themselves**, at head dims 64,
    /// 128 and 256, with and without GQA, bf16, on the 4-D and the flat helpers.
    ///
    /// The reference is the materialized path entirely in f32 (GQA expanded with `repeat_kv`).
    /// Tolerance, declared: **max |Δ| ≤ 2e-2 and rel-L2 ≤ 1e-2** against that reference. The output
    /// is a convex combination of unit-variance bf16 values (|v| ≲ 5), so rounding the output alone
    /// to bf16 (8 significant bits, a half-ULP of 2^-9 relative) costs up to ~1e-2 absolute; the
    /// kernel adds its bf16 probabilities on top. The bf16 materialized path is printed beside it
    /// as the yardstick: flash must sit at the same order, not merely under the ceiling.
    #[cfg(feature = "flash-attn")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_flash_matches_budgeted() -> crate::Result<()> {
        use crate::attention::{repeat_kv, sdpa_budgeted_flat, sdpa_planned_bhsd_materialized};
        let dev = Device::new_cuda(0)?;
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        let f32_softmax = |s: &Tensor| -> candle_core::Result<Tensor> {
            softmax_last_dim(&s.to_dtype(DType::F32)?)?.to_dtype(s.dtype())
        };
        let (mut worst_max, mut worst_rel) = (0f32, 0f32);
        // (b, q heads, kv heads, sq, sk, d)
        for (b, h, hk, sq, sk, d) in [
            (1, 8, 8, 1024, 1024, 64),
            (2, 8, 2, 333, 517, 64),
            (1, 24, 24, 1024, 1024, 128),
            (1, 32, 8, 777, 777, 128),
            (1, 8, 8, 512, 512, 256),
            (1, 8, 4, 300, 600, 256),
        ] {
            let q = Tensor::randn(0f32, 1.0, (b, h, sq, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0f32, 1.0, (b, hk, sk, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0f32, 1.0, (b, hk, sk, d), &dev)?.to_dtype(DType::BF16)?;
            assert_eq!(
                route_attention_kernel(&q, &k, &v, None),
                AttentionKernel::Flash
            );
            let scale = 1.0 / (d as f64).sqrt();
            let before = attention_path_counts();
            let fused = sdpa_planned_bhsd(&q, &k, &v, scale, None, f32_softmax, plan)?;
            assert_eq!(attention_path_counts().since(&before).flash, 1);
            let (ke, ve) = (repeat_kv(&k, h / hk)?, repeat_kv(&v, h / hk)?);
            let want = sdpa_planned_bhsd_materialized(
                &q.to_dtype(DType::F32)?,
                &ke.to_dtype(DType::F32)?,
                &ve.to_dtype(DType::F32)?,
                scale,
                None,
                softmax_last_dim,
                plan,
            )?;
            let old = sdpa_planned_bhsd_materialized(&q, &ke, &ve, scale, None, f32_softmax, plan)?;
            let (fm, fr) = errors(&fused, &want)?;
            let (bm, br) = errors(&old, &want)?;
            println!(
                "flash parity bhsd b={b} h={h} hk={hk} sq={sq} sk={sk} d={d}: flash max|Δ| {fm:.3e} \
                 rel-L2 {fr:.3e}; bf16 budgeted max|Δ| {bm:.3e} rel-L2 {br:.3e}"
            );
            worst_max = worst_max.max(fm);
            worst_rel = worst_rel.max(fr);

            // The flat helper on the same rows (heads folded into the batch, no GQA there).
            if hk == h {
                let flat = |t: &Tensor| t.reshape((b * h, t.dim(2)?, d));
                let before = attention_path_counts();
                let fused_flat = sdpa_budgeted_flat(
                    &flat(&q)?,
                    &flat(&k)?,
                    &flat(&v)?,
                    scale,
                    f32_softmax,
                    ATTN_SCORES_BUDGET,
                )?;
                assert_eq!(attention_path_counts().since(&before).flash, 1);
                let (fm, fr) = errors(&fused_flat, &flat(&want)?)?;
                println!(
                    "flash parity flat n={} s={sq} d={d}: max|Δ| {fm:.3e} rel-L2 {fr:.3e}",
                    b * h
                );
                worst_max = worst_max.max(fm);
                worst_rel = worst_rel.max(fr);
            }
        }
        println!("flash parity worst: max|Δ| {worst_max:.3e}, rel-L2 {worst_rel:.3e}");
        assert!(
            worst_max <= 2e-2,
            "flash vs f32 reference max|Δ| = {worst_max}"
        );
        assert!(
            worst_rel <= 1e-2,
            "flash vs f32 reference rel-L2 = {worst_rel}"
        );
        Ok(())
    }

    /// A masked call through the flash-eligible helper must be the materialized path exactly —
    /// the router refuses the kernel, which cannot express an additive bias. (The SW-6130 mutation
    /// check forced the kernel on this call and watched the comparison fail.)
    #[cfg(feature = "flash-attn")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_masked_calls_keep_the_materialized_path() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::new_cuda(0)?;
        let (b, h, s, d) = (1, 8, 512, 128);
        let q = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        // A key-padding mask hiding the last quarter of the keys.
        let keep: Vec<f32> = (0..s)
            .map(|i| if i < 3 * s / 4 { 0.0 } else { -1e9 })
            .collect();
        let mask = Tensor::from_vec(keep, (1, 1, 1, s), &dev)?.to_dtype(DType::BF16)?;
        let plan = AttentionPlan::UNBOUNDED;
        let scale = 1.0 / (d as f64).sqrt();
        let before = attention_path_counts();
        let got = sdpa_planned_bhsd(&q, &k, &v, scale, Some(&mask), softmax_last_dim, plan)?;
        let delta = attention_path_counts().since(&before);
        let want =
            sdpa_planned_bhsd_materialized(&q, &k, &v, scale, Some(&mask), softmax_last_dim, plan)?;
        let (max, rel) = errors(&got, &want)?;
        println!("masked parity: max|Δ| {max:.3e} rel-L2 {rel:.3e}, counts {delta:?}");
        assert_eq!(delta.masked, 1, "{delta:?}");
        assert_eq!(max, 0.0, "a masked call left the materialized path");
        Ok(())
    }

    /// SW-6130: a key-padding mask expressed as per-row valid key prefixes runs the fused kernel
    /// over each row's valid keys, and matches the masked materialized call on **every** query row
    /// (padded rows included): Lens's CFG batch, with an empty negative keeping only its image keys.
    /// Same declared tolerance as [`cuda_flash_matches_budgeted`], against the f32 masked reference.
    #[cfg(feature = "flash-attn")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_key_prefix_matches_the_masked_call() -> crate::Result<()> {
        use crate::attention::{sdpa_planned_bhsd_key_prefix, sdpa_planned_bhsd_materialized};
        let dev = Device::new_cuda(0)?;
        let (b, h, img, txt, d) = (2usize, 8usize, 1024usize, 77usize, 128usize);
        let s = img + txt;
        let valid_keys = [s, img + 31];
        let mut additive = Vec::with_capacity(b * s);
        for &n in &valid_keys {
            additive.extend((0..s).map(|i| if i < n { 0f32 } else { -1e9 }));
        }
        let mask = Tensor::from_vec(additive, (b, 1, 1, s), &dev)?;
        let q = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = 1.0 / (d as f64).sqrt();
        let plan = AttentionPlan::UNBOUNDED;
        let before = attention_path_counts();
        let fused = sdpa_planned_bhsd_key_prefix(
            &q,
            &k,
            &v,
            scale,
            &mask.to_dtype(DType::BF16)?,
            &valid_keys,
            softmax_last_dim,
            plan,
        )?;
        assert_eq!(attention_path_counts().since(&before).flash, 1);
        let f32 = |t: &Tensor| t.to_dtype(DType::F32);
        let want = sdpa_planned_bhsd_materialized(
            &f32(&q)?,
            &f32(&k)?,
            &f32(&v)?,
            scale,
            Some(&mask),
            softmax_last_dim,
            plan,
        )?;
        let old = sdpa_planned_bhsd_materialized(
            &q,
            &k,
            &v,
            scale,
            Some(&mask.to_dtype(DType::BF16)?),
            |s: &Tensor| softmax_last_dim(&s.to_dtype(DType::F32)?)?.to_dtype(s.dtype()),
            plan,
        )?;
        let (fm, fr) = errors(&fused, &want)?;
        let (bm, br) = errors(&old, &want)?;
        println!(
            "key-prefix parity b={b} h={h} s={s} valid={valid_keys:?} d={d}: fused max|d| {fm:.3e} \
             rel-L2 {fr:.3e}; bf16 masked materialized max|d| {bm:.3e} rel-L2 {br:.3e}"
        );
        assert!(
            fm <= 2e-2 && fr <= 1e-2,
            "key-prefix fused vs f32 masked: {fm} / {fr}"
        );
        Ok(())
    }

    /// The fused path never allocates the `[B, H, Sq, Sk]` scores. At S = 16384 (8 heads, d = 128,
    /// bf16) the materialized scores alone would be 4 GiB; the measured live-byte peak of the call
    /// (the stream-ordered pool's `USED_MEM_HIGH`, [`crate::cuda_mempool::MemPool`]) must stay
    /// under 1/16 of that — in practice it is the output and its transposed copy.
    #[cfg(feature = "flash-attn")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_flash_peak_memory_has_no_score_matrix() -> crate::Result<()> {
        use crate::cuda_mempool::MemPool;
        let dev = Device::new_cuda(0)?;
        let (b, h, s, d) = (1usize, 8usize, 16384usize, 128usize);
        let q = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0f32, 1.0, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = 1.0 / (d as f64).sqrt();
        dev.synchronize()?;
        let pool = MemPool::device_current(0).expect("the CUDA device's current pool");
        let baseline = pool.used().expect("pool USED");
        assert!(pool.reset_used_high_water(), "reset USED_MEM_HIGH");
        let before = attention_path_counts();
        let out = sdpa_planned_bhsd(
            &q,
            &k,
            &v,
            scale,
            None,
            softmax_last_dim,
            AttentionPlan::UNBOUNDED,
        )?;
        dev.synchronize()?;
        assert_eq!(attention_path_counts().since(&before).flash, 1);
        let peak = pool
            .used_high()
            .expect("pool USED_MEM_HIGH")
            .saturating_sub(baseline);
        let scores = (b * h * s * s * DType::BF16.size_in_bytes()) as u64;
        let operand = (b * h * s * d * DType::BF16.size_in_bytes()) as u64;
        println!(
            "flash peak at S={s}: {peak} bytes above baseline ({:.1} MiB); one operand {:.1} MiB; \
             the materialized [B,H,S,S] bf16 scores would be {scores} bytes ({:.1} MiB)",
            peak as f64 / 1048576.0,
            operand as f64 / 1048576.0,
            scores as f64 / 1048576.0
        );
        assert!(peak < scores / 16, "peak {peak} vs scores {scores}");
        assert!(peak <= 4 * operand, "peak {peak} vs operand {operand}");
        drop(out);
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // SW-6131: the opt-in INT8 QK kernel. GPU cases are `#[ignore]`d (CUDA compute):
    //
    // CUDA_VISIBLE_DEVICES=<gpu> cargo test -p candle-gen --features flash-attn --lib \
    //   fused_attention::tests::cuda_int8_ -- --ignored --nocapture --test-threads=1
    // -----------------------------------------------------------------------------------------

    /// `(cosine, rel-L2, max |Δ|)` of `a` against the reference `b`, in f32.
    #[cfg(feature = "cuda")]
    fn int8_errors(a: &Tensor, b: &Tensor) -> crate::Result<(f32, f32, f32)> {
        let a = a.to_dtype(DType::F32)?.flatten_all()?;
        let b = b.to_dtype(DType::F32)?.flatten_all()?;
        let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()?;
        let na = a.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        let nb = b.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        let d = (&a - &b)?;
        let rel = d.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? / nb.max(f32::MIN_POSITIVE);
        let max = d.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok((dot / (na * nb).max(f32::MIN_POSITIVE), rel, max))
    }

    /// The INT8 route is offered only inside the scope, only past the shared gate, and refusals
    /// fall through to the flash rule with their reason.
    #[test]
    fn int8_routes_only_inside_its_scope_and_after_the_shared_gate() {
        let ok = || Ok(());
        assert_eq!(int8_route(false, OPEN, ok), None, "not requested");
        assert_eq!(int8_route(true, OPEN, ok), Some(Ok(())));
        let mat = FlashGate {
            materialized: true,
            ..OPEN
        };
        let taped = FlashGate {
            grad_tracked: true,
            ..OPEN
        };
        // Training (a materialized scope or a taped operand) never reaches the INT8 kernel (E9),
        // and the eligibility rule is not even evaluated.
        let never = || -> Result<(), Int8Refusal> { panic!("evaluated past the gate") };
        assert_eq!(int8_route(true, mat, never), None);
        assert_eq!(int8_route(true, taped, never), None);
        // The flash toggle does not gate it: the scope is its own switch.
        let off = FlashGate {
            enabled: false,
            ..OPEN
        };
        assert_eq!(int8_route(true, off, ok), Some(Ok(())));
        let masked = || Err(Int8Refusal::Masked);
        assert_eq!(
            int8_route(true, OPEN, masked),
            Some(Err(Int8Refusal::Masked))
        );
    }

    #[test]
    fn int8_eligibility_refuses_in_order_with_typed_reasons() {
        let st = contiguous(&H3);
        let op = |dtype, dims| FlashOperand {
            dtype,
            dims,
            strides: &st,
        };
        let bf = op(DType::BF16, &H3);
        let sm120 = Int8Device::Cuda(Some(120));
        let e = |compiled, device, same, q, k, masked| {
            int8_eligibility(compiled, device, same, q, k, k, masked)
        };
        assert_eq!(e(true, sm120, true, bf, bf, false), Ok(()));
        assert_eq!(
            e(false, sm120, true, bf, bf, false),
            Err(Int8Refusal::NotCompiled)
        );
        assert_eq!(
            e(true, Int8Device::NotCuda, true, bf, bf, false),
            Err(Int8Refusal::NotCuda)
        );
        for cap in [Some(75), Some(61), None] {
            assert_eq!(
                e(true, Int8Device::Cuda(cap), true, bf, bf, false),
                Err(Int8Refusal::UnsupportedArch(cap))
            );
        }
        // sm_80 Ampere through sm_120 Blackwell all qualify (nvrtc compiles for the device).
        for cap in [80, 86, 89, 90, 100, 120] {
            assert_eq!(
                e(true, Int8Device::Cuda(Some(cap)), true, bf, bf, false),
                Ok(())
            );
        }
        assert_eq!(
            e(true, sm120, false, bf, bf, false),
            Err(Int8Refusal::MixedDtypeOrDevice)
        );
        assert_eq!(e(true, sm120, true, bf, bf, true), Err(Int8Refusal::Masked));
        // f32 runs at bf16 (cast in the shared dispatch); only a dtype with no such cast refuses.
        let f32op = op(DType::F32, &H3);
        assert_eq!(e(true, sm120, true, f32op, f32op, false), Ok(()));
        let f64op = op(DType::F64, &H3);
        assert_eq!(
            e(true, sm120, true, f64op, f64op, false),
            Err(Int8Refusal::Dtype(DType::F64))
        );
        assert_eq!(
            e(true, sm120, true, f32op, bf, false),
            Err(Int8Refusal::MixedDtypeOrDevice)
        );
        assert_eq!(
            e(true, sm120, true, bf, op(DType::F16, &H3), false),
            Err(Int8Refusal::MixedDtypeOrDevice)
        );
        // Head dims below 128 are zero-padded to 64 / 128; wider ones have no template.
        for (d, want) in [
            (40usize, Ok(())),
            (72, Ok(())),
            (96, Ok(())),
            (120, Ok(())),
            (160, Err(Int8Refusal::HeadDim(160))),
            (256, Err(Int8Refusal::HeadDim(256))),
        ] {
            let dims = [1, 8, 1024, d];
            let sd = contiguous(&dims);
            let o = FlashOperand {
                dtype: DType::BF16,
                dims: &dims,
                strides: &sd,
            };
            assert_eq!(
                int8_eligibility(true, sm120, true, o, o, o, false),
                want,
                "d={d}"
            );
        }
        let gqa_bad = [1, 5, 4096, 128];
        assert_eq!(
            e(true, sm120, true, bf, op(DType::BF16, &gqa_bad), false),
            Err(Int8Refusal::Shape)
        );
        // E6: Krea's 2048² joint sequence fits; a sequence whose INT8 Q passes i32::MAX does not.
        let krea_2048 = [1, 48, 16_640, 128];
        let k2 = op(DType::BF16, &krea_2048);
        assert_eq!(e(true, sm120, true, k2, k2, false), Ok(()));
        let huge = [1, 56, 400_000, 128];
        let hg = op(DType::BF16, &huge);
        assert_eq!(
            e(true, sm120, true, hg, hg, false),
            Err(Int8Refusal::IndexOverflow)
        );
    }

    /// The scope nests and restores, and its centering mode is the innermost one.
    #[test]
    fn the_int8_scope_nests_and_restores_its_centering() {
        assert!(!in_int8_attention_scope());
        {
            let outer = Int8AttentionConfig {
                k_centering: KCentering::Always,
                pv: PvPrecision::Int8,
            };
            let _outer = enter_int8_attention(outer);
            assert!(in_int8_attention_scope());
            assert_eq!(int8_attention_config(), outer);
            with_int8_attention(|| {
                assert_eq!(int8_attention_config(), Int8AttentionConfig::default());
                assert_eq!(
                    int8_attention_config().pv,
                    PvPrecision::ValueDtype,
                    "the accurate P.V mode is the default"
                );
            });
            assert_eq!(int8_attention_config(), outer);
            assert!(with_int8_attention_if(false, in_int8_attention_scope));
        }
        assert!(!in_int8_attention_scope());
        assert!(!with_int8_attention_if(false, in_int8_attention_scope));
        assert!(with_int8_attention_if(true, in_int8_attention_scope));
        assert!(!in_int8_attention_scope());
    }

    /// On the CPU an INT8-scope call is counted under the flash rule's refusal plus the INT8
    /// refusal `NotCuda` / `NotCompiled`, and computes the materialized path verbatim.
    #[test]
    fn a_cpu_int8_scope_call_counts_its_refusal_and_is_the_materialized_path() -> crate::Result<()>
    {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::Cpu;
        // f32: the CPU matmul has no bf16 kernel, and the device refusal comes before the dtype one.
        let q = Tensor::randn(0f32, 1.0, (1, 2, 16, 64), &dev)?;
        let plan = AttentionPlan::UNBOUNDED;
        let before = attention_path_counts();
        let got = with_int8_attention(|| {
            sdpa_planned_bhsd(&q, &q, &q, 0.125, None, softmax_last_dim, plan)
        })?;
        let delta = attention_path_counts().since(&before);
        assert_eq!(delta.total(), 1, "{delta:?}");
        assert_eq!(delta.int8, 0);
        assert_eq!(delta.int8_refusals.total(), 1, "{delta:?}");
        let refusal = if INT8_ATTN_COMPILED {
            delta.int8_refusals.not_cuda
        } else {
            delta.int8_refusals.not_compiled
        };
        assert_eq!(refusal, 1, "{delta:?}");
        let want = sdpa_planned_bhsd_materialized(&q, &q, &q, 0.125, None, softmax_last_dim, plan)?;
        let d = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        // Outside the scope there is no INT8 tally at all.
        let before = attention_path_counts();
        sdpa_planned_bhsd(&q, &q, &q, 0.125, None, softmax_last_dim, plan)?;
        assert_eq!(
            attention_path_counts().since(&before).int8_refusals.total(),
            0
        );
        Ok(())
    }

    #[test]
    fn int8_paths_and_refusals_land_in_their_own_counters() {
        use Int8Refusal as R;
        let before = attention_path_counts();
        record_attention_path(AttentionKernel::Int8);
        let delta = attention_path_counts().since(&before);
        assert_eq!((delta.int8, delta.total(), delta.budgeted()), (1, 1, 0));
        type Field = fn(&Int8RefusalCounts) -> u64;
        let cases: [(Int8Refusal, Field); 11] = [
            (R::NotCompiled, |c| c.not_compiled),
            (R::NotCuda, |c| c.not_cuda),
            (R::UnsupportedArch(Some(75)), |c| c.unsupported_arch),
            (R::UnsupportedArch(None), |c| c.unsupported_arch),
            (R::Dtype(DType::F32), |c| c.dtype),
            (R::MixedDtypeOrDevice, |c| c.mixed_dtype_or_device),
            (R::Masked, |c| c.masked),
            (R::HeadDim(256), |c| c.head_dim),
            (R::Shape, |c| c.shape),
            (R::IndexOverflow, |c| c.index_overflow),
            (R::Compile, |c| c.compile),
        ];
        for (refusal, field) in cases {
            let before = attention_path_counts();
            record_int8_refusal(refusal);
            let delta = attention_path_counts().since(&before);
            assert_eq!(field(&delta.int8_refusals), 1, "{refusal:?}");
            assert_eq!(delta.int8_refusals.total(), 1, "{refusal:?}");
            assert_eq!(delta.total(), 0, "a refusal is a side tally, not a path");
        }
        assert_eq!(AttentionKernel::Int8.name(), "sage_int8_qk");
        assert!(AttentionKernel::Int8.is_fused() && AttentionKernel::Flash.is_fused());
        assert!(!AttentionKernel::Budgeted(FlashRefusal::Masked).is_fused());
    }

    /// **SW-6131 AC1.** INT8 attention through the shared helper (inside the INT8 scope) vs the
    /// f32 materialized reference, at S = 4096 and 16384, d = 128 and 64, bf16 and f16, in both P.V
    /// modes (16-bit and comfy-kitchen's INT8), with the K-centering path off, forced on and adaptive; plus a K carrying a large shared per-channel
    /// offset (the case centering exists for), where the off/on contrast is printed.
    ///
    /// Declared criterion (the story's): **cosine ≥ 0.999** against the f32 reference on every
    /// case. rel-L2 and max|Δ| are printed for scale (INT8 QK is lossy by design).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_int8_matches_the_f32_reference() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::new_cuda(0)?;
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        let mut worst = 1f32;
        // (s, heads, kv heads, d, dtype, k offset scale)
        for (s, h, hk, d, dtype, offset) in [
            (4096usize, 24usize, 24usize, 128usize, DType::BF16, 0f32),
            (4096, 24, 24, 128, DType::BF16, 4.0),
            (4096, 24, 6, 128, DType::F16, 0.0),
            (4096, 16, 16, 64, DType::BF16, 2.0),
            (16384, 8, 8, 128, DType::BF16, 0.0),
            (16384, 8, 8, 128, DType::BF16, 4.0),
            (4096 + 77, 8, 8, 128, DType::BF16, 1.0),
        ] {
            let q = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?;
            let mut k = Tensor::randn(0f32, 1.0, (1, hk, s, d), &dev)?;
            if offset != 0.0 {
                // A per-(head, channel) offset shared by every key: softmax-invariant, but it
                // dominates every key's quantization range unless K is centered.
                let bias = (Tensor::randn(0f32, 1.0, (1, hk, 1, d), &dev)? * offset as f64)?;
                k = k.broadcast_add(&bias)?;
            }
            let v = Tensor::randn(0f32, 1.0, (1, hk, s, d), &dev)?;
            let (q, k, v) = (q.to_dtype(dtype)?, k.to_dtype(dtype)?, v.to_dtype(dtype)?);
            let scale = 1.0 / (d as f64).sqrt();
            let group = h / hk;
            let (ke, ve) = (
                crate::attention::repeat_kv(&k, group)?,
                crate::attention::repeat_kv(&v, group)?,
            );
            let f32 = |t: &Tensor| t.to_dtype(DType::F32);
            let want = sdpa_planned_bhsd_materialized(
                &f32(&q)?,
                &f32(&ke)?,
                &f32(&ve)?,
                scale,
                None,
                softmax_last_dim,
                plan,
            )?;
            for pv in [PvPrecision::ValueDtype, PvPrecision::Int8] {
                for k_centering in [KCentering::Off, KCentering::Always, KCentering::Adaptive] {
                    let before = attention_path_counts();
                    let got = {
                        let _scope = enter_int8_attention(Int8AttentionConfig { k_centering, pv });
                        sdpa_planned_bhsd(&q, &k, &v, scale, None, softmax_last_dim, plan)?
                    };
                    let delta = attention_path_counts().since(&before);
                    assert_eq!(delta.int8, 1, "{delta:?}");
                    let (cos, rel, max) = int8_errors(&got, &want)?;
                    println!(
                        "int8 parity s={s} h={h} hk={hk} d={d} {dtype:?} k-offset={offset} \
                         {pv:?} {k_centering:?}: cosine {cos:.6} rel-L2 {rel:.3e} max|d| {max:.3e}"
                    );
                    worst = worst.min(cos);
                    assert!(cos >= 0.999, "{pv:?} cosine {cos} < 0.999");
                }
            }
        }
        println!("int8 parity worst cosine: {worst:.6}");
        Ok(())
    }

    /// One opt-in lossy call through the shared planned helper, inside its scope: the output and
    /// the call's path-counter delta.
    #[cfg(feature = "cuda")]
    fn lossy_call(
        kernel: AttentionKernel,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        plan: AttentionPlan<'_>,
    ) -> crate::Result<(Tensor, AttentionPathCounts)> {
        let before = attention_path_counts();
        let out = match kernel {
            AttentionKernel::Int8 => {
                let _scope = enter_int8_attention(Int8AttentionConfig::default());
                sdpa_planned_bhsd(q, k, v, scale, None, softmax_last_dim, plan)?
            }
            AttentionKernel::Sol => {
                // Every key block routed: dense attention up to the kernel's INT8 arithmetic.
                let _scope = enter_sol_attention(SolConfig::top_k(1.0));
                sdpa_planned_bhsd(q, k, v, scale, None, softmax_last_dim, plan)?
            }
            other => panic!("not a lossy kernel: {other:?}"),
        };
        Ok((out, attention_path_counts().since(&before)))
    }

    /// PR #1530 follow-up (SW-6132): an **f32** call (FLUX.2 / LTX / SVD / Chroma attend at f32)
    /// with INT8 or Sol-Attn opted in runs the kernel at bf16 inside the shared dispatch and returns
    /// f32, counted as `lossy_adapted.f32_cast`; it matches the f32 materialized reference at the
    /// story's bar (cosine >= 0.999, S6 AC1). d=128, and d=64 (SVD's heads), where Sol-Attn also
    /// zero-pads to 128.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_lossy_f32_operands_run_at_bf16_against_the_f32_reference() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::new_cuda(0)?;
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        for (s, h, d) in [(4096usize, 8usize, 128usize), (4096, 10, 64)] {
            let q = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?;
            let k = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?;
            let v = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?;
            let scale = 1.0 / (d as f64).sqrt();
            let want =
                sdpa_planned_bhsd_materialized(&q, &k, &v, scale, None, softmax_last_dim, plan)?;
            for kernel in [AttentionKernel::Int8, AttentionKernel::Sol] {
                let (got, delta) = lossy_call(kernel, &q, &k, &v, scale, plan)?;
                let taken = if kernel == AttentionKernel::Int8 {
                    delta.int8
                } else {
                    delta.sol
                };
                assert_eq!(taken, 1, "{kernel:?} d={d}: {delta:?}");
                assert_eq!(delta.lossy_adapted.f32_cast, 1, "{delta:?}");
                let padded = kernel == AttentionKernel::Sol && d < 128;
                assert_eq!(delta.lossy_adapted.head_pad, u64::from(padded), "{delta:?}");
                assert_eq!((got.dtype(), got.dims()), (DType::F32, q.dims()));
                let (cos, rel, max) = int8_errors(&got, &want)?;
                println!(
                    "f32 through {} s={s} h={h} d={d}: cosine {cos:.6} rel-L2 {rel:.3e} \
                     max|d| {max:.3e}",
                    kernel.name()
                );
                assert!(cos >= 0.999, "{kernel:?} d={d}: cosine {cos} < 0.999");
            }
        }
        Ok(())
    }

    /// PR #1530 follow-up (SW-6132): a head dim the kernel has no template for — Boogu's 120 for
    /// both kernels, the 64 of Lens / SDXL / SD3 for Sol-Attn — is zero-padded to 128 inside the
    /// shared dispatch with the softmax scale of the ORIGINAL head dim, the output sliced back,
    /// counted as `lossy_adapted.head_pad`; it matches the f32 materialized reference at the story's
    /// bar (cosine >= 0.999), bf16 and f16.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_lossy_narrow_heads_pad_to_128_against_the_f32_reference() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::new_cuda(0)?;
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        for (s, h, d, dtype, kernels) in [
            (
                4096usize,
                8usize,
                120usize,
                DType::BF16,
                &[AttentionKernel::Int8, AttentionKernel::Sol][..],
            ),
            (
                2048,
                8,
                120,
                DType::F16,
                &[AttentionKernel::Int8, AttentionKernel::Sol][..],
            ),
            (4096, 10, 64, DType::BF16, &[AttentionKernel::Sol][..]),
        ] {
            let mk = || -> crate::Result<Tensor> {
                Ok(Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?.to_dtype(dtype)?)
            };
            let (q, k, v) = (mk()?, mk()?, mk()?);
            let scale = 1.0 / (d as f64).sqrt();
            let f32 = |t: &Tensor| t.to_dtype(DType::F32);
            let want = sdpa_planned_bhsd_materialized(
                &f32(&q)?,
                &f32(&k)?,
                &f32(&v)?,
                scale,
                None,
                softmax_last_dim,
                plan,
            )?;
            for &kernel in kernels {
                let (got, delta) = lossy_call(kernel, &q, &k, &v, scale, plan)?;
                let taken = if kernel == AttentionKernel::Int8 {
                    delta.int8
                } else {
                    delta.sol
                };
                assert_eq!(taken, 1, "{kernel:?} d={d}: {delta:?}");
                assert_eq!(
                    (delta.lossy_adapted.head_pad, delta.lossy_adapted.f32_cast),
                    (1, 0),
                    "{delta:?}"
                );
                assert_eq!((got.dtype(), got.dims()), (dtype, q.dims()));
                assert!(got.is_contiguous());
                let (cos, rel, max) = int8_errors(&got, &want)?;
                println!(
                    "d={d} padded through {} s={s} h={h} {dtype:?}: cosine {cos:.6} \
                     rel-L2 {rel:.3e} max|d| {max:.3e}",
                    kernel.name()
                );
                assert!(
                    cos >= 0.999,
                    "{kernel:?} d={d} {dtype:?}: cosine {cos} < 0.999"
                );
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // SW-6137: the opt-in Sol-Attn sparse kernel. GPU cases are `#[ignore]`d (CUDA compute):
    //
    // CUDA_VISIBLE_DEVICES=<gpu> cargo test -p candle-gen --features flash-attn --lib \
    //   fused_attention::tests::cuda_sol_ -- --ignored --nocapture --test-threads=1
    // -----------------------------------------------------------------------------------------

    /// Wan2.2 A14B 480x832x81 self-attention: 21 x 30 x 52 tokens, 40 heads x 128.
    const WAN: [usize; 4] = [1, 40, 32_760, 128];

    /// The Sol-Attn route is offered only inside its scope and only past the shared gate: training
    /// (a materialized scope or a taped operand) never reaches it, and its eligibility is not even
    /// evaluated (E9). The flash toggle does not gate it.
    #[test]
    fn sol_routes_only_inside_its_scope_and_after_the_shared_gate() {
        let ok = || Ok(());
        assert_eq!(sol_route(false, OPEN, ok), None, "not requested");
        assert_eq!(sol_route(true, OPEN, ok), Some(Ok(())));
        let never = || -> Result<(), SolRouteRefusal> { panic!("evaluated past the gate") };
        for gate in [
            FlashGate {
                materialized: true,
                ..OPEN
            },
            FlashGate {
                grad_tracked: true,
                ..OPEN
            },
        ] {
            assert_eq!(sol_route(true, gate, never), None, "{gate:?}");
        }
        let off = FlashGate {
            enabled: false,
            ..OPEN
        };
        assert_eq!(sol_route(true, off, ok), Some(Ok(())));
        let cross = || Err(SolRouteRefusal::CrossAttention);
        assert_eq!(
            sol_route(true, OPEN, cross),
            Some(Err(SolRouteRefusal::CrossAttention))
        );
    }

    /// E5: every constraint the kernels carry (cc, dtype, mask, head dim, self-attention, length,
    /// i32 indexing, configuration) refuses with its typed reason before launch.
    #[test]
    fn sol_eligibility_refuses_in_order_with_typed_reasons() {
        let st = contiguous(&WAN);
        let op = |dtype, dims| FlashOperand {
            dtype,
            dims,
            strides: &st,
        };
        let bf = op(DType::BF16, &WAN);
        let sm120 = Int8Device::Cuda(Some(120));
        let cfg = SolConfig::top_k(0.25);
        let e = |compiled, device, same, q, k, masked, cfg: &SolConfig| {
            sol_eligibility(compiled, device, same, q, k, k, masked, cfg)
        };
        assert_eq!(e(true, sm120, true, bf, bf, false, &cfg), Ok(()));
        assert_eq!(
            e(false, sm120, true, bf, bf, false, &cfg),
            Err(SolRouteRefusal::NotCompiled)
        );
        assert_eq!(
            e(true, Int8Device::NotCuda, true, bf, bf, false, &cfg),
            Err(SolRouteRefusal::NotCuda)
        );
        for cap in [Some(75), Some(61), None] {
            assert_eq!(
                e(true, Int8Device::Cuda(cap), true, bf, bf, false, &cfg),
                Err(SolRouteRefusal::UnsupportedArch(cap))
            );
        }
        for cap in [80, 86, 89, 90, 100, 120] {
            assert_eq!(
                e(true, Int8Device::Cuda(Some(cap)), true, bf, bf, false, &cfg),
                Ok(())
            );
        }
        assert_eq!(
            e(true, sm120, true, bf, bf, false, &SolConfig::top_k(1.5)),
            Err(SolRouteRefusal::Config)
        );
        assert_eq!(
            e(true, sm120, false, bf, bf, false, &cfg),
            Err(SolRouteRefusal::MixedDtypeOrDevice)
        );
        assert_eq!(
            e(true, sm120, true, bf, bf, true, &cfg),
            Err(SolRouteRefusal::Masked)
        );
        // f32 runs at bf16 (cast in the shared dispatch); only a dtype with no such cast refuses.
        let f32op = op(DType::F32, &WAN);
        assert_eq!(e(true, sm120, true, f32op, f32op, false, &cfg), Ok(()));
        let f64op = op(DType::F64, &WAN);
        assert_eq!(
            e(true, sm120, true, f64op, f64op, false, &cfg),
            Err(SolRouteRefusal::Dtype(DType::F64))
        );
        assert_eq!(
            e(true, sm120, true, bf, op(DType::F16, &WAN), false, &cfg),
            Err(SolRouteRefusal::MixedDtypeOrDevice)
        );
        // Head dims below 128 are zero-padded to 128; wider ones have no template.
        for (d, want) in [
            (64usize, Ok(())),
            (72, Ok(())),
            (120, Ok(())),
            (160, Err(SolRouteRefusal::HeadDim(160))),
            (256, Err(SolRouteRefusal::HeadDim(256))),
        ] {
            let dims = [1, 8, 1024, d];
            let sd = contiguous(&dims);
            let o = FlashOperand {
                dtype: DType::BF16,
                dims: &dims,
                strides: &sd,
            };
            assert_eq!(
                sol_eligibility(true, sm120, true, o, o, o, false, &cfg),
                want,
                "d={d}"
            );
        }
        // Wan's text cross attention: 512 keys.
        let text = [1, 40, 512, 128];
        assert_eq!(
            e(true, sm120, true, bf, op(DType::BF16, &text), false, &cfg),
            Err(SolRouteRefusal::CrossAttention)
        );
        // Grouped KV heads.
        let gqa = [1, 8, 32_760, 128];
        assert_eq!(
            e(true, sm120, true, bf, op(DType::BF16, &gqa), false, &cfg),
            Err(SolRouteRefusal::Shape)
        );
        // E6: Wan at its 1280x720x81 ceiling (75,600 tokens) fits; past 8,192 blocks defers.
        let wan_720 = [1, 40, 75_600, 128];
        let w7 = op(DType::BF16, &wan_720);
        assert_eq!(e(true, sm120, true, w7, w7, false, &cfg), Ok(()));
        let long = [1, 4, 8_192 * 64 + 1, 128];
        let lg = op(DType::BF16, &long);
        assert_eq!(
            e(true, sm120, true, lg, lg, false, &cfg),
            Err(SolRouteRefusal::SequenceTooLong)
        );
        let wide = [1, 600, 32_768, 128];
        let wd = op(DType::BF16, &wide);
        assert_eq!(
            e(true, sm120, true, wd, wd, false, &cfg),
            Err(SolRouteRefusal::IndexOverflow)
        );
    }

    /// The scope nests and restores, and its configuration is the innermost one.
    #[test]
    fn the_sol_scope_nests_and_restores_its_configuration() {
        assert!(!in_sol_attention_scope());
        {
            let outer = SolConfig::top_k(0.5);
            let _outer = enter_sol_attention(outer);
            assert!(in_sol_attention_scope());
            assert_eq!(sol_attention_config(), outer);
            let inner = SolConfig {
                sink_blocks: (0, 2),
                ..SolConfig::top_k(0.1)
            };
            with_sol_attention(inner, || assert_eq!(sol_attention_config(), inner));
            assert_eq!(sol_attention_config(), outer);
        }
        assert!(!in_sol_attention_scope());
    }

    /// On the CPU a Sol-Attn-scope call (inside an INT8 scope too) is counted under the flash rule's
    /// refusal plus both opt-in refusals, and computes the materialized path verbatim; inside a
    /// training scope it never reaches either opt-in kernel (E9: no refusal is even counted).
    #[test]
    fn a_cpu_sol_scope_call_counts_its_refusal_and_is_the_materialized_path() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::Cpu;
        let q = Tensor::randn(0f32, 1.0, (1, 2, 16, 64), &dev)?;
        let plan = AttentionPlan::UNBOUNDED;
        let before = attention_path_counts();
        let got = with_sol_attention(SolConfig::top_k(0.25), || {
            with_int8_attention(|| {
                sdpa_planned_bhsd(&q, &q, &q, 0.125, None, softmax_last_dim, plan)
            })
        })?;
        let delta = attention_path_counts().since(&before);
        assert_eq!(delta.total(), 1, "{delta:?}");
        assert_eq!((delta.sol, delta.int8), (0, 0));
        assert_eq!(delta.sol_refusals.total(), 1, "{delta:?}");
        assert_eq!(delta.int8_refusals.total(), 1, "{delta:?}");
        let refusal = if SOL_ATTN_COMPILED {
            delta.sol_refusals.not_cuda
        } else {
            delta.sol_refusals.not_compiled
        };
        assert_eq!(refusal, 1, "{delta:?}");
        let want = sdpa_planned_bhsd_materialized(&q, &q, &q, 0.125, None, softmax_last_dim, plan)?;
        let d = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        // A training scope: materialized, and the opt-in kernels are not consulted at all.
        let before = attention_path_counts();
        with_materialized_attention(|| {
            with_sol_attention(SolConfig::top_k(0.25), || {
                sdpa_planned_bhsd(&q, &q, &q, 0.125, None, softmax_last_dim, plan)
            })
        })?;
        let delta = attention_path_counts().since(&before);
        assert_eq!((delta.materialized, delta.total()), (1, 1), "{delta:?}");
        assert_eq!(delta.sol_refusals.total(), 0, "{delta:?}");
        Ok(())
    }

    #[test]
    fn sol_paths_and_refusals_land_in_their_own_counters() {
        use SolRouteRefusal as R;
        let before = attention_path_counts();
        record_attention_path(AttentionKernel::Sol);
        let delta = attention_path_counts().since(&before);
        assert_eq!((delta.sol, delta.total(), delta.budgeted()), (1, 1, 0));
        type Field = fn(&SolRefusalCounts) -> u64;
        let cases: [(SolRouteRefusal, Field); 14] = [
            (R::NotCompiled, |c| c.not_compiled),
            (R::NotCuda, |c| c.not_cuda),
            (R::UnsupportedArch(Some(75)), |c| c.unsupported_arch),
            (R::UnsupportedArch(None), |c| c.unsupported_arch),
            (R::Dtype(DType::F32), |c| c.dtype),
            (R::MixedDtypeOrDevice, |c| c.mixed_dtype_or_device),
            (R::Masked, |c| c.masked),
            (R::HeadDim(64), |c| c.head_dim),
            (R::Shape, |c| c.shape),
            (R::CrossAttention, |c| c.cross_attention),
            (R::SequenceTooLong, |c| c.sequence_too_long),
            (R::IndexOverflow, |c| c.index_overflow),
            (R::Compile, |c| c.compile),
            (R::Config, |c| c.config),
        ];
        for (refusal, field) in cases {
            let before = attention_path_counts();
            record_sol_refusal(refusal);
            let delta = attention_path_counts().since(&before);
            assert_eq!(field(&delta.sol_refusals), 1, "{refusal:?}");
            assert_eq!(delta.sol_refusals.total(), 1, "{refusal:?}");
            assert_eq!(delta.int8_refusals.total(), 0, "{refusal:?}");
            assert_eq!(delta.total(), 0, "a refusal is a side tally, not a path");
        }
        assert_eq!(AttentionKernel::Sol.name(), "sol_sparse_block");
        assert!(AttentionKernel::Sol.is_fused());
    }

    /// **SW-6137, through the shared dispatch.** Inside a Sol-Attn scope, a Wan-shaped
    /// self-attention takes the Sol-Attn kernel (counted) and is bitwise the direct kernel call;
    /// `topk_ratio = 1.0` is dense attention within the kernel's declared INT8 tolerance (cosine
    /// at least 0.999, rel-L2 under 0.016 against the f32 reference); the text cross-attention in the same
    /// scope falls through, counted as `cross_attention`; a training scope never takes it.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_sol_takes_wan_self_attention_through_the_shared_helper() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::new_cuda(0)?;
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        // A shorter Wan clip (9 latent frames at 480x832: 14,040 tokens), 8 heads.
        let (h, s, d) = (8usize, 14_040usize, 128usize);
        let mk = |t: usize, sc: f64| -> crate::Result<Tensor> {
            Ok((Tensor::randn(0f32, 1.0, (1, t, h, d), &dev)? * sc)?
                .to_dtype(DType::BF16)?
                .transpose(1, 2)?)
        };
        let (q, k, v) = (mk(s, 0.5)?, mk(s, 0.5)?, mk(s, 1.0)?);
        let scale = 1.0 / (d as f64).sqrt();
        for ratio in [0.25f32, 1.0] {
            let cfg = SolConfig::top_k(ratio);
            let before = attention_path_counts();
            let got = with_sol_attention(cfg, || {
                sdpa_planned_bhsd(&q, &k, &v, scale, None, softmax_last_dim, plan)
            })?;
            let delta = attention_path_counts().since(&before);
            assert_eq!((delta.sol, delta.total()), (1, 1), "{delta:?}");
            let direct =
                candle_quant_kernels::sol_attention::sol_attention(&q, &k, &v, scale, &cfg)?;
            let (_, _, max) = int8_errors(&got, &direct)?;
            assert_eq!(max, 0.0, "the dispatch is the kernel");
            if ratio == 1.0 {
                let f32 = |t: &Tensor| t.to_dtype(DType::F32);
                let want = sdpa_planned_bhsd_materialized(
                    &f32(&q)?,
                    &f32(&k)?,
                    &f32(&v)?,
                    scale,
                    None,
                    softmax_last_dim,
                    plan,
                )?;
                let (cos, rel, _) = int8_errors(&got, &want)?;
                println!("sol ratio 1.0 via the dispatch S={s}: cosine {cos:.6} rel-L2 {rel:.3e}");
                assert!(cos >= 0.999 && rel < 0.016, "cos {cos} rel {rel}");
            }
        }
        // The text cross attention in the same scope.
        let (tk, tv) = (mk(512, 0.5)?, mk(512, 1.0)?);
        let before = attention_path_counts();
        with_sol_attention(SolConfig::top_k(0.25), || {
            sdpa_planned_bhsd(&q, &tk, &tv, scale, None, softmax_last_dim, plan)
        })?;
        let delta = attention_path_counts().since(&before);
        assert_eq!(
            (delta.sol, delta.sol_refusals.cross_attention, delta.total()),
            (0, 1, 1),
            "{delta:?}"
        );
        // A training scope never takes it.
        let before = attention_path_counts();
        with_materialized_attention(|| {
            with_sol_attention(SolConfig::top_k(0.25), || {
                sdpa_planned_bhsd(&q, &k, &v, scale, None, softmax_last_dim, plan)
            })
        })?;
        let delta = attention_path_counts().since(&before);
        assert_eq!((delta.sol, delta.materialized), (0, 1), "{delta:?}");
        Ok(())
    }

    /// **Inference compute — `#[ignore]`d.** Wall time of one MiniMax-H3-shaped attention
    /// (B=1, 56 heads, d=128, bf16) through the fused kernel and the 1e9-budgeted path.
    /// `H3_ATTN_BENCH_SEQ` overrides the sequence length (default 40,000).
    #[cfg(feature = "flash-attn")]
    #[test]
    #[ignore = "CUDA compute benchmark: run by hand, not CI"]
    fn h3_shaped_attention_flash_vs_budgeted_timing() -> crate::Result<()> {
        use crate::attention::sdpa_planned_bhsd_materialized;
        let dev = Device::new_cuda(0)?;
        let s: usize = std::env::var("H3_ATTN_BENCH_SEQ")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40_000);
        let (h, d) = (56, 128);
        let q = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0f32, 1.0, (1, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = 1.0 / (d as f64).sqrt();
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(
            ATTN_SCORES_BUDGET,
        ));
        let time = |f: &dyn Fn() -> crate::Result<Tensor>| -> crate::Result<(f64, Tensor)> {
            let _warm = f()?;
            dev.synchronize()?;
            let t = std::time::Instant::now();
            let out = f()?;
            dev.synchronize()?;
            Ok((t.elapsed().as_secs_f64(), out))
        };
        let (tf, of) =
            time(&|| sdpa_planned_bhsd(&q, &k, &v, scale, None, softmax_last_dim, plan))?;
        let (tb, ob) = time(&|| {
            sdpa_planned_bhsd_materialized(&q, &k, &v, scale, None, softmax_last_dim, plan)
        })?;
        let diff = (of.to_dtype(DType::F32)? - ob.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        println!(
            "h3-shaped attention S={s} H={h} d={d} bf16: flash {tf:.3}s, budgeted {tb:.3}s \
             ({:.1}x), max|Δ| = {diff:.3e}",
            tb / tf
        );
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // SW-6132: the shared, job-level lossy-attention opt-ins. Pure routing / scope / validation;
    // the only tensors are zero-filled CPU operands read for their layout (no attention computed).
    // Serial test threads (`.cargo/config.toml`), so flipping the process-wide switch is safe.
    // -----------------------------------------------------------------------------------------

    /// Restores the job switch to off even when an assertion unwinds.
    struct JobSwitchReset;
    impl Drop for JobSwitchReset {
        fn drop(&mut self) {
            set_lossy_attention(LossyAttentionOptIns::OFF).unwrap();
        }
    }

    fn int8_pv8() -> Int8AttentionConfig {
        Int8AttentionConfig {
            pv: PvPrecision::Int8,
            ..Default::default()
        }
    }

    #[test]
    fn a_thread_scope_wins_over_the_job_switch_per_kernel() {
        let job = LossyAttentionOptIns {
            int8: Some(Int8AttentionConfig::default()),
            sol: Some(SolConfig::top_k(0.5)),
        };
        let off = LossyAttentionOptIns::OFF;
        assert_eq!(
            requested_opt_ins(None, None, off),
            off,
            "default: exact routing"
        );
        assert_eq!(
            requested_opt_ins(None, None, job),
            job,
            "the job switch alone"
        );
        let scoped = requested_opt_ins(Some(int8_pv8()), None, job);
        assert_eq!(
            scoped.int8,
            Some(int8_pv8()),
            "Krea's engine option wins for INT8"
        );
        assert_eq!(scoped.sol, job.sol, "and leaves the job's Sol-Attn choice");
        let wan = requested_opt_ins(None, Some(SolConfig::top_k(0.1)), off);
        assert_eq!(
            wan.sol,
            Some(SolConfig::top_k(0.1)),
            "Wan's option, no job switch"
        );
        assert_eq!(wan.int8, None);
        assert!(!off.any() && job.any() && wan.any());
    }

    #[test]
    fn the_job_switch_defaults_off_round_trips_and_refuses_an_invalid_sol_config() {
        let _reset = JobSwitchReset;
        assert_eq!(
            lossy_attention(),
            LossyAttentionOptIns::OFF,
            "off by default"
        );
        assert_eq!(requested_lossy_attention(), LossyAttentionOptIns::OFF);
        let on = LossyAttentionOptIns {
            int8: Some(int8_pv8()),
            sol: Some(SolConfig::top_k(0.25)),
        };
        set_lossy_attention(on).unwrap();
        assert_eq!(lossy_attention(), on);
        assert_eq!(requested_lossy_attention(), on);
        let seen = std::thread::spawn(requested_lossy_attention)
            .join()
            .unwrap();
        assert_eq!(seen, on, "process-wide, like the flash toggle");
        // A scope on this thread overrides it for its own calls only.
        with_int8_attention(|| {
            assert_eq!(
                requested_lossy_attention().int8,
                Some(Int8AttentionConfig::default())
            );
        });
        assert_eq!(requested_lossy_attention(), on);
        for bad in [SolConfig::top_k(0.0), SolConfig::top_k(1.5)] {
            let refused = set_lossy_attention(LossyAttentionOptIns {
                int8: None,
                sol: Some(bad),
            });
            assert!(
                matches!(&refused, Err(LossyAttentionRefusal::InvalidSolConfig(r)) if r.contains("topk_ratio")),
                "{refused:?}"
            );
            assert_eq!(lossy_attention(), on, "a refused selection changes nothing");
        }
        set_lossy_attention(LossyAttentionOptIns::OFF).unwrap();
        assert_eq!(lossy_attention(), LossyAttentionOptIns::OFF);
    }

    #[test]
    fn the_job_switch_offers_every_call_and_counts_each_refusal() -> candle_core::Result<()> {
        let (q, k, v) = zero_operands(DType::BF16)?;
        let _reset = JobSwitchReset;
        let cpu_int8 = if INT8_ATTN_COMPILED {
            Int8Refusal::NotCuda
        } else {
            Int8Refusal::NotCompiled
        };
        let cpu_sol = if SOL_ATTN_COMPILED {
            SolRouteRefusal::NotCuda
        } else {
            SolRouteRefusal::NotCompiled
        };
        // Off: no opt-in is consulted, no refusal recorded.
        let (kernel, refusals, requested) = route_ready(&q, &k, &v, None);
        assert_eq!(kernel, AttentionKernel::Budgeted(cpu_refusal()));
        assert_eq!(refusals, OptInRefusals::default());
        assert_eq!(requested, LossyAttentionOptIns::OFF);
        // On for the job: a CPU call is refused by both kernels, typed, and takes the flash rule.
        let on = LossyAttentionOptIns {
            int8: Some(int8_pv8()),
            sol: Some(SolConfig::top_k(0.25)),
        };
        set_lossy_attention(on).unwrap();
        let (kernel, refusals, requested) = route_ready(&q, &k, &v, None);
        assert_eq!(kernel, AttentionKernel::Budgeted(cpu_refusal()));
        assert_eq!(refusals.int8, Some(cpu_int8));
        assert_eq!(refusals.sol, Some(cpu_sol));
        assert_eq!(
            requested, on,
            "the launch uses the configuration the route checked"
        );
        // A training scope never reaches the opt-ins (E9).
        let (kernel, refusals, _) = with_materialized_attention(|| route_ready(&q, &k, &v, None));
        assert_eq!(
            kernel,
            AttentionKernel::Budgeted(FlashRefusal::Materialized)
        );
        assert_eq!(refusals, OptInRefusals::default());
        // A routed kernel carries the job's configuration.
        assert_eq!(
            FusedKernel::of(AttentionKernel::Int8, &requested),
            Some(FusedKernel::Int8(int8_pv8()))
        );
        assert_eq!(
            FusedKernel::of(AttentionKernel::Sol, &requested),
            Some(FusedKernel::Sol(SolConfig::top_k(0.25)))
        );
        // Counted like a scoped call: one path, one refusal per kernel.
        let before = attention_path_counts();
        let (kernel, refusals, _) = route_ready(&q, &k, &v, None);
        record_route(kernel, refusals, (&q, &k, &v));
        let delta = attention_path_counts().since(&before);
        assert_eq!(delta.total(), 1, "{delta:?}");
        assert_eq!(delta.int8_refusals.total(), 1, "{delta:?}");
        assert_eq!(delta.sol_refusals.total(), 1, "{delta:?}");
        Ok(())
    }

    /// The shared dispatch's operand adaptations for the lossy kernels (pure; no compute): f32 runs
    /// at bf16, a head dim below the kernel's template is zero-padded to it, and nothing is adapted
    /// for operands the kernel takes as they are, or for a head dim above 128.
    #[test]
    fn lossy_kernels_cast_f32_and_pad_narrow_heads_and_nothing_else() {
        let adapt = |cast_f32, pad_head_dim| LossyOperandAdapt {
            cast_f32,
            pad_head_dim,
        };
        for dtype in [DType::BF16, DType::F16] {
            assert!(int8_operand_adapt(dtype, 64).is_identity());
            assert!(int8_operand_adapt(dtype, 128).is_identity());
            assert!(sol_operand_adapt(dtype, 128).is_identity());
        }
        // Boogu (120): both kernels pad to 128. Lens / SDXL / SD3 / SVD (64): Sol-Attn pads.
        assert_eq!(
            int8_operand_adapt(DType::BF16, 120),
            adapt(false, Some(128))
        );
        assert_eq!(sol_operand_adapt(DType::BF16, 120), adapt(false, Some(128)));
        assert_eq!(sol_operand_adapt(DType::BF16, 64), adapt(false, Some(128)));
        assert_eq!(int8_operand_adapt(DType::F16, 40), adapt(false, Some(64)));
        // The f32 models (FLUX.2, LTX, SVD, ...): cast, and padded too where the head is narrow.
        assert_eq!(int8_operand_adapt(DType::F32, 128), adapt(true, None));
        assert_eq!(sol_operand_adapt(DType::F32, 128), adapt(true, None));
        assert_eq!(sol_operand_adapt(DType::F32, 64), adapt(true, Some(128)));
        // Ideogram (256), a VAE mid block (512): no template, no adaptation (refused as head dim).
        for d in [160, 256, 512] {
            assert_eq!(int8_operand_adapt(DType::BF16, d), adapt(false, None));
            assert_eq!(sol_operand_adapt(DType::BF16, d), adapt(false, None));
        }
        // Only the lossy kernels adapt; flash / budgeted calls are never touched.
        let cpu = candle_core::Device::Cpu;
        let q = Tensor::zeros((1, 2, 8, 120), DType::F32, &cpu).unwrap();
        let call = |kernel| lossy_adapt_for(kernel, &q, &q, &q);
        assert_eq!(call(AttentionKernel::Int8), adapt(true, Some(128)));
        assert_eq!(call(AttentionKernel::Sol), adapt(true, Some(128)));
        assert!(call(AttentionKernel::Flash).is_identity());
        assert!(call(AttentionKernel::Budgeted(FlashRefusal::Masked)).is_identity());
    }

    /// PR #1530 review: a call whose value width differs from Q/K (Q/K `[1,1,64,120]`, V
    /// `[1,1,64,64]`) is not paddable — each kernel has one width for all three — so both lossy
    /// rules refuse it as `head_dim` and it keeps the materialized path (which takes any value
    /// width), and the shared plan pads nothing. Equal 120-wide operands still pad to 128, and the
    /// f32 cast is unaffected by the width rule.
    #[test]
    fn an_unequal_value_width_keeps_the_fallback_and_equal_widths_still_pad() {
        let sm120 = Int8Device::Cuda(Some(120));
        let sol_cfg = SolConfig::top_k(0.25);
        static QK: [usize; 4] = [1, 1, 64, 120];
        static QK_ST: [usize; 4] = [64 * 120, 64 * 120, 120, 1];
        static V64: [usize; 4] = [1, 1, 64, 64];
        static V64_ST: [usize; 4] = [64 * 64, 64 * 64, 64, 1];
        static W128: [usize; 4] = [1, 1, 64, 128];
        static W128_ST: [usize; 4] = [64 * 128, 64 * 128, 128, 1];
        let op = |dtype, dims: &'static [usize; 4], strides: &'static [usize]| FlashOperand {
            dtype,
            dims,
            strides,
        };
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let (qk, v64, w128) = (
                op(dtype, &QK, &QK_ST),
                op(dtype, &V64, &V64_ST),
                op(dtype, &W128, &W128_ST),
            );
            // The reviewer's case: Q/K 120 wide, V 64 wide.
            assert_eq!(
                int8_eligibility(true, sm120, true, qk, qk, v64, false),
                Err(Int8Refusal::HeadDim(64)),
                "{dtype:?}"
            );
            assert_eq!(
                sol_eligibility(true, sm120, true, qk, qk, v64, false, &sol_cfg),
                Err(SolRouteRefusal::HeadDim(64)),
                "{dtype:?}"
            );
            for kernel in [AttentionKernel::Int8, AttentionKernel::Sol] {
                assert_eq!(lossy_call_adapt(kernel, qk, qk, v64).pad_head_dim, None);
            }
            // A natively served Q/K width with a narrower V, and a narrower K: refused too.
            assert_eq!(
                int8_eligibility(true, sm120, true, w128, w128, v64, false),
                Err(Int8Refusal::HeadDim(64))
            );
            assert_eq!(
                int8_eligibility(true, sm120, true, qk, v64, qk, false),
                Err(Int8Refusal::HeadDim(64))
            );
            // Equal 120-wide operands: both kernels take the call, padded to 128.
            assert_eq!(
                int8_eligibility(true, sm120, true, qk, qk, qk, false),
                Ok(())
            );
            assert_eq!(
                sol_eligibility(true, sm120, true, qk, qk, qk, false, &sol_cfg),
                Ok(())
            );
            for kernel in [AttentionKernel::Int8, AttentionKernel::Sol] {
                let plan = lossy_call_adapt(kernel, qk, qk, qk);
                assert_eq!(plan.pad_head_dim, Some(128), "{kernel:?} {dtype:?}");
                // The f32 cast follows the dtype alone.
                assert_eq!(plan.cast_f32, dtype == DType::F32, "{kernel:?} {dtype:?}");
                assert_eq!(
                    lossy_call_adapt(kernel, qk, qk, v64).cast_f32,
                    dtype == DType::F32
                );
            }
        }
        // The same plan drives the launch: real tensors of unequal widths pad nothing.
        let cpu = candle_core::Device::Cpu;
        let q = Tensor::zeros((1, 1, 64, 120), DType::BF16, &cpu).unwrap();
        let v = Tensor::zeros((1, 1, 64, 64), DType::BF16, &cpu).unwrap();
        assert!(lossy_adapt_for(AttentionKernel::Int8, &q, &q, &v).is_identity());
        assert_eq!(
            lossy_adapt_for(AttentionKernel::Sol, &q, &q, &q).pad_head_dim,
            Some(128)
        );
    }

    /// The adapted INT8 / Sol-Attn calls are counted by adaptation, beside their path.
    #[test]
    fn lossy_adaptations_land_in_their_own_counters() {
        let cpu = candle_core::Device::Cpu;
        let f32_narrow = Tensor::zeros((1, 2, 8, 64), DType::F32, &cpu).unwrap();
        let bf16_wide = Tensor::zeros((1, 2, 8, 128), DType::BF16, &cpu).unwrap();
        let before = attention_path_counts();
        let call = |t| (t, t, t);
        record_route(
            AttentionKernel::Sol,
            OptInRefusals::default(),
            call(&f32_narrow),
        );
        record_route(
            AttentionKernel::Int8,
            OptInRefusals::default(),
            call(&bf16_wide),
        );
        record_route(
            AttentionKernel::Flash,
            OptInRefusals::default(),
            call(&f32_narrow),
        );
        let delta = attention_path_counts().since(&before);
        // Paths are shared with concurrent tests (>=); only these calls adapt operands on CPU.
        assert!(
            delta.sol >= 1 && delta.int8 >= 1 && delta.flash >= 1,
            "{delta:?}"
        );
        assert_eq!(
            delta.lossy_adapted,
            LossyAdaptCounts {
                f32_cast: 1,
                head_pad: 1,
            },
            "{delta:?}"
        );
    }

    #[test]
    fn under_the_job_switch_eligible_calls_take_the_kernel_and_the_rest_are_typed_refusals() {
        // The pure router for a sm_120 device: what a CUDA job with the switch on decides.
        let sm120 = Int8Device::Cuda(Some(120));
        let op = |dims: &'static [usize; 4], st: &'static [usize]| FlashOperand {
            dtype: DType::BF16,
            dims,
            strides: st,
        };
        static WAN: [usize; 4] = [1, 40, 32_760, 128];
        static WAN_ST: [usize; 4] = [40 * 32_760 * 128, 32_760 * 128, 128, 1];
        static VAE: [usize; 4] = [1, 1, 4096, 512];
        static VAE_ST: [usize; 4] = [4096 * 512, 4096 * 512, 512, 1];
        let (dit, vae) = (op(&WAN, &WAN_ST), op(&VAE, &VAE_ST));
        let int8 = |o: FlashOperand<'_>, masked| {
            int8_route(true, OPEN, || {
                int8_eligibility(true, sm120, true, o, o, o, masked)
            })
        };
        let sol = |o: FlashOperand<'_>, masked| {
            sol_route(true, OPEN, || {
                sol_eligibility(true, sm120, true, o, o, o, masked, &SolConfig::top_k(0.25))
            })
        };
        assert_eq!(int8(dit, false), Some(Ok(())));
        assert_eq!(sol(dit, false), Some(Ok(())));
        // A masked call (text encoders) and a head-dim-512 call (VAE mid-block attention).
        assert_eq!(int8(dit, true), Some(Err(Int8Refusal::Masked)));
        assert_eq!(sol(dit, true), Some(Err(SolRouteRefusal::Masked)));
        assert_eq!(int8(vae, false), Some(Err(Int8Refusal::HeadDim(512))));
        assert_eq!(sol(vae, false), Some(Err(SolRouteRefusal::HeadDim(512))));
        // Below the sm_80 floor both are refused by arch.
        let sm75 = Int8Device::Cuda(Some(75));
        assert_eq!(
            int8_eligibility(true, sm75, true, dit, dit, dit, false),
            Err(Int8Refusal::UnsupportedArch(Some(75)))
        );
    }

    #[test]
    fn training_sdpa_bhsd_with_hook_counts_once_and_runs_caller_softmax() -> crate::Result<()> {
        use std::cell::Cell;

        crate::ensure_training_sdpa_hook();
        let dev = Device::Cpu;
        let q = candle_core::Var::zeros((1, 2, 3, 4), DType::F32, &dev)?;
        let k = candle_core::Var::zeros((1, 2, 3, 4), DType::F32, &dev)?;
        let v = candle_core::Var::zeros((1, 2, 3, 4), DType::F32, &dev)?;
        let scale = 0.5;
        let plan = AttentionPlan::UNBOUNDED;

        candle_layers::op_mode::with_op_mode(
            candle_layers::op_mode::OpMode::Composable,
            || -> crate::Result<()> {
                let calls = Cell::new(0usize);
                let _ = crate::training_attention::take_training_attention_counts();
                let out = training_sdpa_bhsd(
                    q.as_tensor(),
                    k.as_tensor(),
                    v.as_tensor(),
                    scale,
                    None,
                    |scores| {
                        calls.set(calls.get() + 1);
                        candle_nn::ops::softmax(scores, candle_core::D::Minus1)
                    },
                    plan,
                )?;
                assert_eq!(
                    crate::training_attention::take_training_attention_counts(),
                    (0, 1),
                    "training_sdpa_bhsd must not re-enter try_training_sdpa_hook"
                );
                assert_eq!(
                    calls.get(),
                    1,
                    "training_sdpa_bhsd must invoke caller's differentiable softmax closure"
                );
                assert!(out.track_op(), "tracked inputs must keep autograd tracking");

                let budgeted_calls = Cell::new(0usize);
                let _ = crate::training_attention::take_training_attention_counts();
                let out_budgeted = training_sdpa_budgeted_bhsd(
                    q.as_tensor(),
                    k.as_tensor(),
                    v.as_tensor(),
                    scale,
                    None,
                    |scores| {
                        budgeted_calls.set(budgeted_calls.get() + 1);
                        candle_nn::ops::softmax(scores, candle_core::D::Minus1)
                    },
                    usize::MAX,
                )?;
                assert_eq!(
                    crate::training_attention::take_training_attention_counts(),
                    (0, 1),
                    "training_sdpa_budgeted_bhsd must not re-enter try_training_sdpa_hook"
                );
                assert_eq!(budgeted_calls.get(), 1);
                assert!(out_budgeted.track_op());

                // Untracked tensors inside Composable mode must also avoid hook re-entry.
                let q_plain = Tensor::zeros((1, 2, 3, 4), DType::F32, &dev)?;
                let plain_calls = Cell::new(0usize);
                let _ = crate::training_attention::take_training_attention_counts();
                let _ = training_sdpa_bhsd(
                    &q_plain,
                    &q_plain,
                    &q_plain,
                    scale,
                    None,
                    |scores| {
                        plain_calls.set(plain_calls.get() + 1);
                        candle_nn::ops::softmax(scores, candle_core::D::Minus1)
                    },
                    plan,
                )?;
                assert_eq!(
                    crate::training_attention::take_training_attention_counts(),
                    (0, 1),
                    "untracked training_sdpa_bhsd in Composable mode must not re-enter hook"
                );
                assert_eq!(plain_calls.get(), 1);
                Ok(())
            },
        )
    }

    #[test]
    fn attend_bhsd_preserves_custom_softmax_even_when_training_hook_is_installed(
    ) -> crate::Result<()> {
        use candle_layers::attention::{AttentionOp, AttnInputs, AttnPolicy};
        use std::cell::Cell;

        crate::ensure_training_sdpa_hook();
        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 3usize, 4usize);
        let mk = |offset: usize| -> candle_core::Result<candle_core::Var> {
            let vals: Vec<f32> = (0..(b * h * s * d))
                .map(|i| (((i + offset) as f32) * 0.37).sin())
                .collect();
            candle_core::Var::from_tensor(&Tensor::from_vec(vals, (b, h, s, d), &dev)?)
        };
        let q = mk(1)?;
        let k = mk(17)?;
        let v = mk(31)?;
        let scale = (d as f64).powf(-0.5);
        let plan = AttentionPlan::UNBOUNDED;

        candle_layers::op_mode::with_op_mode(
            candle_layers::op_mode::OpMode::Composable,
            || -> crate::Result<()> {
                let bhsd_calls = Cell::new(0usize);
                let out_bhsd = AttentionOp::attend_bhsd(
                    q.as_tensor(),
                    k.as_tensor(),
                    v.as_tensor(),
                    scale,
                    None,
                    |scores| {
                        bhsd_calls.set(bhsd_calls.get() + 1);
                        candle_nn::ops::softmax(&(scores * 0.5)?, candle_core::D::Minus1)
                    },
                    plan,
                )?;
                assert_eq!(
                    bhsd_calls.get(),
                    1,
                    "AttentionOp::attend_bhsd must run the caller's custom softmax closure verbatim"
                );
                let expected = AttentionOp::attend_bhsd_materialized(
                    q.as_tensor(),
                    k.as_tensor(),
                    v.as_tensor(),
                    scale * 0.5,
                    None,
                    |scores| candle_nn::ops::softmax(scores, candle_core::D::Minus1),
                    plan,
                )?;
                let plain = AttentionOp::attend(
                    AttnInputs::new(q.as_tensor(), k.as_tensor(), v.as_tensor()),
                    AttnPolicy::dense().with_plan(plan),
                )?;
                let diff_expected = (&out_bhsd - &expected)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                let diff_plain = (&out_bhsd - &plain)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    diff_expected < 1e-6,
                    "attend_bhsd custom softmax diverged from expected output: {diff_expected}"
                );
                assert!(
                    diff_plain > 1e-4,
                    "attend_bhsd custom softmax was silently overridden by standard hook: {diff_plain}"
                );
                let grads = out_bhsd.sqr()?.mean_all()?.backward()?;
                assert!(
                    grads.get(q.as_tensor()).is_some()
                        && grads.get(k.as_tensor()).is_some()
                        && grads.get(v.as_tensor()).is_some(),
                    "attend_bhsd custom softmax must preserve autograd gradients"
                );

                let budgeted_calls = Cell::new(0usize);
                let out_budgeted = AttentionOp::attend_bhsd_budgeted(
                    q.as_tensor(),
                    k.as_tensor(),
                    v.as_tensor(),
                    scale,
                    None,
                    |scores| {
                        budgeted_calls.set(budgeted_calls.get() + 1);
                        candle_nn::ops::softmax(&(scores * 0.5)?, candle_core::D::Minus1)
                    },
                    usize::MAX,
                )?;
                assert_eq!(
                    budgeted_calls.get(),
                    1,
                    "AttentionOp::attend_bhsd_budgeted must run the caller's custom softmax closure verbatim"
                );
                let budgeted_diff = (&out_budgeted - &expected)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    budgeted_diff < 1e-6,
                    "attend_bhsd_budgeted custom softmax diverged: {budgeted_diff}"
                );
                let budgeted_grads = out_budgeted.sqr()?.mean_all()?.backward()?;
                assert!(
                    budgeted_grads.get(q.as_tensor()).is_some()
                        && budgeted_grads.get(k.as_tensor()).is_some()
                        && budgeted_grads.get(v.as_tensor()).is_some(),
                    "attend_bhsd_budgeted custom softmax must preserve autograd gradients"
                );

                // Standard `AttentionOp::attend` still routes through the installed training SDPA
                // hook when in Composable mode.
                let plain_grads = plain.sqr()?.mean_all()?.backward()?;
                assert!(
                    plain_grads.get(q.as_tensor()).is_some()
                        && plain_grads.get(k.as_tensor()).is_some()
                        && plain_grads.get(v.as_tensor()).is_some(),
                    "AttentionOp::attend must remain differentiable via the training SDPA hook"
                );
                Ok(())
            },
        )
    }
}
