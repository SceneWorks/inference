//! Model-agnostic neural-net primitives — the shared `nn` layer of `mlx-gen` core.
//!
//! Shared Layer Kit II primitives (`exec_policy`, `norm`, `adaln`, `mlp`, `rope`, `timestep`,
//! `patchify`) are owned by [`mlx_layers`] (`SW-6987` / `BACK-4`) and re-exported here so every
//! existing `mlx_gen::nn::*` consumer keeps identical APIs and numerics.

use mlx_rs::ops::{add, addmm, broadcast_to, pad};
use mlx_rs::Array;

use crate::{Error, Result};

/// A token-embedding table (`[vocab, hidden]`), dense or group-quantized (Q4/Q8) — re-exported from
/// [`mlx_layers::quant::TokenEmbedding`] (`SW-6955`).
pub use mlx_layers::quant::TokenEmbedding;

// Compiled-glue and retained-handle infrastructure owned by `mlx_layers::exec_policy`.
pub use mlx_layers::exec_policy::{
    compile_glue, exercise_retained_compile_inventory, max_rel_diff,
    prepare_retained_compilation_thread, release_retained_compile_glue,
    retained_compilation_requested, retained_compile_glue_installed, set_compile_glue,
    CompileGlueGuard, DitCompileGlue, DitGlue, RetainedBinary, RetainedSlice, RetainedTernary,
    RetainedUnary, TernaryGlueFn, COMPILED_GLUE_F32_ULP_TOL, DIT_GLUE_RETAINED_HANDLES,
};

// AdaLN / gated-residual primitives owned by `mlx_layers::adaln`.
pub use mlx_layers::adaln::{
    gated, gated_residual_impl, gated_tanh, gated_tanh_eager, gated_tanh_impl, modulate,
    modulate_eager, modulate_f32_one_impl, modulate_matching_one_impl, rms_norm_modulate,
    rms_norm_scale_modulate, scale_modulate, scale_modulate_eager, scale_modulate_f32_one_impl,
    scale_modulate_matching_one_impl, scale_shift, scale_shift_eager, scale_shift_impl,
};

// Activations & SwiGLU MLP owned by `mlx_layers::mlp`.
pub use mlx_layers::mlp::{
    geglu, geglu_eager, geglu_exact, geglu_exact_eager, geglu_exact_impl, geglu_impl, gelu_exact,
    gelu_quick, gelu_tanh, gelu_tanh_compiled, gelu_tanh_ffn_impl, sigmoid_gate,
    sigmoid_gate_eager, sigmoid_gate_impl, silu, swiglu, swiglu_eager, swiglu_impl, SwiGluMlp,
};

// Group normalization owned by `mlx_layers::norm`.
pub use mlx_layers::norm::group_norm;

// RoPE primitives & TextRope owned by `mlx_layers::rope`.
pub use mlx_layers::rope::{
    apply_rope_rotate_half_f32, apply_text_rope, rope_rotate, rope_rotate_eager,
    rope_sincos_from_ids, rotate_half, rotate_pairwise, TextRope,
};

// Sinusoidal timestep embedding owned by `mlx_layers::timestep`.
pub use mlx_layers::timestep::timestep_sincos;

// 2-D / 3-D convolutions owned by `mlx_layers::patchify`.
pub use mlx_layers::patchify::{conv2d_general, conv3d};

/// `y = x · Wᵀ + b` for a stored `[out, in]` weight + bias (PyTorch `nn.Linear` convention).
///
/// FUSED `addmm(bias, x, Wᵀ)` — matching MLX's own `nn.Linear` (and `AdaptableLinear`, sc-2779).
pub fn linear(x: &Array, w: &Array, b: &Array) -> Result<Array> {
    Ok(addmm(b, x, w.t(), 1.0, 1.0)?)
}

/// `y = x · Wᵀ (+ b)` that keeps full FP32 accumulation for FP32 operands on every Metal family.
pub fn linear_precise(x: &Array, w: &Array, b: Option<&Array>) -> Result<Array> {
    let y = w.matmul(&x.expand_dims(-1)?)?.squeeze_axes(&[-1])?;
    Ok(match b {
        Some(b) => add(&y, b)?,
        None => y,
    })
}

/// Affine Q4/Q8 matmul over an already-packed `[out, in]` weight, with an optional dense output
/// bias.
#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul_with_bias(
    x: &Array,
    w: &Array,
    scales: &Array,
    biases: &Array,
    output_bias: Option<&Array>,
    group_size: i32,
    bits: i32,
) -> Result<Array> {
    crate::ensure_exact_epilogue_hooks();
    mlx_layers::adapters::quantized_matmul_with_bias(
        x,
        w,
        scales,
        biases,
        output_bias,
        group_size,
        bits,
    )
}

/// 2-D conv over NHWC `x` with an mlx `[out, kH, kW, in]` weight (+ optional bias).
pub fn conv2d(x: &Array, w: &Array, b: Option<&Array>, stride: i32, padding: i32) -> Result<Array> {
    mlx_layers::patchify::conv2d(
        x,
        w,
        b,
        stride,
        padding,
        mlx_layers::patchify::ConvLayout::Nhwc,
    )
}

/// Nearest-neighbor upsample of NHWC `x` by `scale` (broadcast + reshape).
pub fn upsample_nearest(x: &Array, scale: i32) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "upsample_nearest: expected an NHWC (rank 4) tensor, got shape {sh:?}"
        )));
    }
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let x6 = x.reshape(&[b, h, 1, w, 1, c])?;
    let bc = broadcast_to(&x6, &[b, h, scale, w, scale, c])?;
    Ok(bc.reshape(&[b, h * scale, w * scale, c])?)
}

/// Grouped-query-attention key/value expansion: `[b, s, hkv, hd]` → `[b, s, hkv·groups, hd]`.
pub fn repeat_kv(x: &Array, groups: i32) -> Result<Array> {
    if groups == 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    let (b, s, hkv, hd) = (sh[0], sh[1], sh[2], sh[3]);
    let x = x.expand_dims(3)?;
    let x = broadcast_to(&x, &[b, s, hkv, groups, hd])?;
    Ok(x.reshape(&[b, s, hkv * groups, hd])?)
}

/// Additive attention mask `[b, 1, s, s]` for a causal LM.
pub fn build_mask(attention_mask: &Array, b: i32, s: i32) -> Result<Array> {
    let am = crate::array::host_i32(attention_mask)?;
    let (b, s) = (b as usize, s as usize);
    if am.len() != b * s {
        return Err(Error::Msg(format!(
            "build_mask: attention_mask has {} elements, expected b*s = {}*{} = {}",
            am.len(),
            b,
            s,
            b * s
        )));
    }
    let mut data = vec![0f32; b * s * s];
    for bi in 0..b {
        for i in 0..s {
            for j in 0..s {
                let allowed = j <= i && am[bi * s + j] == 1;
                if !allowed {
                    data[(bi * s + i) * s + j] = f32::NEG_INFINITY;
                }
            }
        }
    }
    Ok(Array::from_slice(&data, &[b as i32, 1, s as i32, s as i32]))
}

/// Partition NHWC `x` into `window`×`window` windows along H/W, zero-padding to a multiple of
/// `window`.
pub fn window_partition(x: &Array, window: i32) -> Result<(Array, (i32, i32))> {
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "window_partition: expected an NHWC (rank 4) tensor, got shape {sh:?}"
        )));
    }
    if window <= 0 {
        return Err(Error::Msg(format!(
            "window_partition: window must be > 0, got {window}"
        )));
    }
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let pad_h = (window - h % window) % window;
    let pad_w = (window - w % window) % window;
    let x = if pad_h > 0 || pad_w > 0 {
        pad(x, &[(0, 0), (0, pad_h), (0, pad_w), (0, 0)][..], None, None)?
    } else {
        x.clone()
    };
    let (hp, wp) = (h + pad_h, w + pad_w);
    let windows = x
        .reshape(&[b, hp / window, window, wp / window, window, c])?
        .transpose_axes(&[0, 1, 3, 2, 4, 5])?
        .reshape(&[-1, window, window, c])?;
    Ok((windows, (hp, wp)))
}

/// Inverse of [`window_partition`].
pub fn window_unpartition(
    windows: &Array,
    window: i32,
    pad_hw: (i32, i32),
    hw: (i32, i32),
) -> Result<Array> {
    let (hp, wp) = pad_hw;
    let (h, w) = hw;
    if window <= 0 {
        return Err(Error::Msg(format!(
            "window_unpartition: window must be > 0, got {window}"
        )));
    }
    let num_per_image = (hp * wp) / window / window;
    if num_per_image <= 0 {
        return Err(Error::Msg(format!(
            "window_unpartition: degenerate pad_hw {pad_hw:?} for window {window} (no whole windows)"
        )));
    }
    let b = windows.shape()[0] / num_per_image;
    let x = windows
        .reshape(&[b, hp / window, wp / window, window, window, -1])?
        .transpose_axes(&[0, 1, 3, 2, 4, 5])?
        .reshape(&[b, hp, wp, -1])?;
    if hp > h || wp > w {
        let rows = Array::from_slice(&(0..h).collect::<Vec<i32>>(), &[h]);
        let cols = Array::from_slice(&(0..w).collect::<Vec<i32>>(), &[w]);
        Ok(x.take_axis(&rows, 1)?.take_axis(&cols, 2)?)
    } else {
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::scalar;
    use crate::diagnostics::{self, DiagnosticCounter, ToggleDisposition, EXACT_EPILOGUES};
    use mlx_layers::exec_policy::{
        all_compile_trace_counts, compile_trace_count, reset_compile_trace_counts, SITE_GATED,
        SITE_GELU_EXACT, SITE_GELU_QUICK, SITE_MODULATE, SITE_ROPE_ROTATE, TRACE_GATED,
        TRACE_GELU_EXACT,
    };
    use mlx_layers::rope::rope_rotate_impl;
    use mlx_rs::error::Exception;
    use mlx_rs::ops::indexing::{IndexOp, IntoStrideBy};
    use mlx_rs::ops::{abs, array_eq, max, multiply, power, quantize, subtract, tanh};
    use mlx_rs::transforms::compile::compile;
    use mlx_rs::Dtype;

    const EXACT_EPILOGUE_FALLBACK_REASON: &str = "unsupported_dtype_shape_or_dispatch";

    fn exact_epilogues_enabled() -> bool {
        crate::capability::enabled(crate::capability::PipelineCapability::ExactEpilogues)
    }

    /// sc-27453: the Wan / Z-Image / Qwen-Image RoPE glue computed the imaginary part as
    /// `real·sin + imag·cos`, core [`rope_rotate`] as `imag·cos + real·sin`. IEEE addition is
    /// commutative, so the two are bit-identical — eager and compiled (no fused-multiply-add
    /// contraction reorders the products inside the fused kernel; retained handles compile the same
    /// kernel, and the runtime-macos audit counts every literal retained constructor). Pins
    /// the premise that let those crates drop their private copies.
    #[test]
    fn rope_rotate_imag_operand_order_is_bit_irrelevant() {
        fn sin_first(inp: &[Array]) -> std::result::Result<Vec<Array>, Exception> {
            let (real, imag, cos, sin) = (&inp[0], &inp[1], &inp[2], &inp[3]);
            let out_real = subtract(&multiply(real, cos)?, &multiply(imag, sin)?)?;
            let out_imag = add(&multiply(real, sin)?, &multiply(imag, cos)?)?;
            Ok(vec![out_real, out_imag])
        }
        let same = |a: &[Array], b: &[Array]| {
            a.iter()
                .zip(b)
                .all(|(x, y)| array_eq(x, y, None).unwrap().item::<bool>())
        };
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let args: Vec<Array> = (0..4u64)
                .map(|i| {
                    let key = mlx_rs::random::key(0x2745_3000 + i).unwrap();
                    mlx_rs::random::normal::<f32>(&[4, 64, 512], None, None, Some(&key))
                        .unwrap()
                        .as_dtype(dtype)
                        .unwrap()
                })
                .collect();
            assert!(same(
                &rope_rotate_impl(&args).unwrap(),
                &sin_first(&args).unwrap()
            ));
            assert!(same(
                &compile(rope_rotate_impl, true)(&args).unwrap(),
                &compile(sin_first, true)(&args).unwrap()
            ));
        }
    }

    // The retained handles are thread-local, but the trace probes behind [`COMPILE_TRACE_COUNTS`]
    // are process-global: every test that resets, asserts, or increments them must hold this lock,
    // or a concurrently scheduled sibling corrupts the exact-count assertions. Poison-tolerant so
    // one failing test doesn't cascade into the others.
    static COMPILE_TRACE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn hold_compile_trace_counts() -> std::sync::MutexGuard<'static, ()> {
        COMPILE_TRACE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // MLX keeps this source-backed runtime predicate private to its C++ Metal backend. The focused
    // NAX job links the exact pinned static library, so this test-only declaration calls the same
    // predicate used by the qmm/conv dispatchers without adding a production API solely for CI.
    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        #[link_name = "_ZN3mlx4core5metal16is_nax_availableEv"]
        fn mlx_p3_is_nax_available() -> bool;
    }

    fn patterned(shape: &[i32], cosine: bool) -> Array {
        let len = shape.iter().map(|dim| *dim as usize).product::<usize>();
        let values: Vec<f32> = (0..len)
            .map(|index| {
                let x = index as f32 * 0.013;
                if cosine {
                    x.cos()
                } else {
                    x.sin()
                }
            })
            .collect();
        Array::from_slice(&values, shape)
    }

    fn exact_receipt_count(
        report: &diagnostics::DiagnosticReport,
        operation: &'static str,
        disposition: ToggleDisposition,
        reason: Option<&'static str>,
    ) -> u64 {
        report
            .counters
            .iter()
            .find_map(|counter| match counter {
                DiagnosticCounter::ExactEpilogue {
                    operation: recorded_operation,
                    disposition: recorded_disposition,
                    reason: recorded_reason,
                    count,
                } if *recorded_operation == operation && *recorded_disposition == disposition => {
                    (*recorded_reason == reason).then_some(*count)
                }
                _ => None,
            })
            .unwrap_or(0)
    }

    fn assert_bit_exact(actual: &Array, expected: &Array, context: &str) {
        assert!(
            array_eq(actual, expected, false).unwrap().item::<bool>(),
            "P3 output diverged from the composed baseline for {context}"
        );
    }

    fn assert_exact_receipt(
        report: &diagnostics::DiagnosticReport,
        operation: &'static str,
        disposition: ToggleDisposition,
        reason: Option<&'static str>,
        count: u64,
    ) {
        assert_eq!(
            exact_receipt_count(report, operation, disposition, reason),
            count,
            "unexpected {disposition:?} receipt count for {operation} with reason {reason:?}"
        );
    }

    fn assert_no_exact_receipts(report: &diagnostics::DiagnosticReport) {
        assert!(!report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::ExactEpilogue { .. }
                | DiagnosticCounter::Toggle {
                    toggle: EXACT_EPILOGUES,
                    ..
                }
        )));
    }

    fn assert_exact_toggle(report: &diagnostics::DiagnosticReport, disposition: ToggleDisposition) {
        assert!(report.counters.contains(&DiagnosticCounter::Toggle {
            toggle: EXACT_EPILOGUES,
            disposition,
            count: 1,
        }));
    }

    fn typed_patterned(shape: &[i32], dtype: Dtype, cosine: bool) -> Array {
        patterned(shape, cosine).as_dtype(dtype).unwrap()
    }

    /// Evaluate `f` on the **pre-promotion** path: composed epilogues and one-shot compilation.
    ///
    /// sc-18316/sc-18318 made both capabilities default-on, so an unguarded call is no longer the
    /// unoptimized arm. Every parity baseline in this module has to opt out explicitly, otherwise it
    /// compares the fused path against itself and asserts nothing.
    fn composed_baseline<T>(f: impl FnOnce() -> T) -> T {
        let _epilogues = crate::capability::CapabilityOptOut::install(
            crate::capability::PipelineCapability::ExactEpilogues,
        );
        let _retained = crate::capability::CapabilityOptOut::install(
            crate::capability::PipelineCapability::RetainedCompilation,
        );
        f()
    }

    #[test]
    fn p3_nax_runtime_is_available_when_required() {
        if std::env::var_os("SCENEWORKS_REQUIRE_NAX").is_none() {
            return;
        }

        #[cfg(target_os = "macos")]
        // SAFETY: the no-argument C++ function returns a plain bool and is linked from the same
        // pinned libmlx.a that owns every exact primitive exercised by this test binary.
        assert!(
            unsafe { mlx_p3_is_nax_available() },
            "SCENEWORKS_REQUIRE_NAX requires MLX's actual runtime NAX predicate to pass"
        );

        #[cfg(not(target_os = "macos"))]
        panic!("SCENEWORKS_REQUIRE_NAX is only valid on macOS");
    }

    #[test]
    fn text_rope_offset_zero_equals_forward_and_shifts_positions() {
        // sc-6030: `forward_offset(q_len, offset)` is the autoregressive-decode companion. At
        // offset 0 it must reproduce `forward(seq_len)` exactly, and the row at (offset, s) must
        // equal `forward`'s row at absolute position `offset + s`.
        let rope = TextRope::new(8, 10_000.0);
        let (c0, s0) = rope.forward(4).unwrap();
        let (co, so) = rope.forward_offset(4, 0).unwrap();
        assert!(array_eq(&c0, &co, false).unwrap().item::<bool>());
        assert!(array_eq(&s0, &so, false).unwrap().item::<bool>());

        // forward_offset(1, 3) == row 3 of forward(8).
        let (cfull, sfull) = rope.forward(8).unwrap();
        let (c3, s3) = rope.forward_offset(1, 3).unwrap();
        let row = |a: &Array, r: i32| {
            let idx = Array::from_slice(&[r], &[1]);
            a.take_axis(&idx, 1).unwrap()
        };
        let close = |a: &Array, b: &Array| {
            max(abs(subtract(a, b).unwrap()).unwrap(), None)
                .unwrap()
                .item::<f32>()
                < 1e-6
        };
        assert!(close(&c3, &row(&cfull, 3)));
        assert!(close(&s3, &row(&sfull, 3)));
    }

    #[test]
    fn compile_glue_helpers_are_bit_exact_and_modulate_dtype_policy() {
        // F-101: the hoisted glue helpers must be bit-identical eager vs compiled (the sc-2963
        // invariant), now testable in core without weights.
        let bit_exact = |on: bool| {
            set_compile_glue(false);
            let x = Array::from_slice(&[1.0f32, -2.0, 3.0, 0.5], &[1, 1, 4]);
            let g = Array::from_slice(&[0.5f32, 0.25, -0.5, 2.0], &[1, 1, 4]);
            let y = Array::from_slice(&[2.0f32, 2.0, 2.0, 2.0], &[1, 1, 4]);
            let eager_gated = gated(&x, &g, &y).unwrap();
            let eager_mod = modulate(&x, &g, &y, false).unwrap();
            let (er, ei) = rope_rotate(&x, &g, &y, &x).unwrap();
            set_compile_glue(on);
            let c_gated = gated(&x, &g, &y).unwrap();
            let c_mod = modulate(&x, &g, &y, false).unwrap();
            let (cr, ci) = rope_rotate(&x, &g, &y, &x).unwrap();
            set_compile_glue(false);
            for (a, b) in [
                (eager_gated, c_gated),
                (eager_mod, c_mod),
                (er, cr),
                (ei, ci),
            ] {
                assert!(array_eq(&a, &b, None).unwrap().item::<bool>());
            }
        };
        bit_exact(false); // eager == eager (sanity)
        bit_exact(true); // compiled == eager (the invariant)

        // modulate dtype policy (F-101): with a bf16 `scale`, `one_matches_scale=true` keeps the
        // `1+scale` add in bf16 (coarse), while `false` promotes it to f32 — a real, different value.
        set_compile_glue(false);
        let norm = Array::from_slice(&[1.0f32], &[1]);
        // 0.003 is not representable in bf16; (1 + 0.003) rounds differently bf16 vs f32.
        let scale = Array::from_slice(&[0.003f32], &[1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let shift = Array::from_slice(&[0.0f32], &[1]);
        let bf16_one = modulate(&norm, &scale, &shift, true).unwrap();
        let f32_one = modulate(&norm, &scale, &shift, false).unwrap();
        assert_ne!(
            bf16_one.as_dtype(Dtype::Float32).unwrap().item::<f32>(),
            f32_one.as_dtype(Dtype::Float32).unwrap().item::<f32>(),
            "the dtype policy for the literal 1 must actually change the result"
        );
    }

    #[test]
    fn compile_glue_guard_scopes_and_restores() {
        // F-007: the shared RAII guard enables compiled glue for its scope and restores the PRIOR
        // value on drop. The setting is isolated to this test's thread.
        set_compile_glue(false);
        {
            let _g = CompileGlueGuard::enable();
            assert!(compile_glue(), "guard enables compiled glue for its scope");
        }
        assert!(!compile_glue(), "guard restores the prior (off) on drop");

        // Restores the *prior* value, not a hardcoded false: a prior `on` stays on after drop.
        set_compile_glue(true);
        {
            let _g = CompileGlueGuard::enable();
            assert!(compile_glue());
        }
        assert!(compile_glue(), "guard restores the prior (on) on drop");

        set_compile_glue(false); // leave this thread eager, as the reference-parity gates expect
    }

    #[test]
    fn compile_glue_setting_is_thread_local() {
        use std::sync::{Arc, Barrier};

        let barrier = Arc::new(Barrier::new(2));
        let enabled_barrier = Arc::clone(&barrier);
        let enabled = std::thread::spawn(move || {
            set_compile_glue(true);
            enabled_barrier.wait();
            assert!(compile_glue());
            enabled_barrier.wait();
            set_compile_glue(false);
        });

        let eager_barrier = Arc::clone(&barrier);
        let eager = std::thread::spawn(move || {
            set_compile_glue(false);
            eager_barrier.wait();
            assert!(
                !compile_glue(),
                "a concurrent render must not inherit another thread's compiled path"
            );
            eager_barrier.wait();
        });

        enabled.join().unwrap();
        eager.join().unwrap();
    }

    #[test]
    fn retained_compile_glue_is_bit_exact_traces_once_and_reports_hits() {
        use crate::diagnostics::{
            self, CompileDisposition, DiagnosticCounter, ToggleDisposition, RETAINED_COMPILATION,
        };
        let _counts = hold_compile_trace_counts();

        release_retained_compile_glue();
        set_compile_glue(true);

        let x = Array::from_slice(&[1.0f32, -2.0, 3.0, 0.5], &[1, 1, 4]);
        let gate = Array::from_slice(&[0.5f32, 0.25, -0.5, 2.0], &[1, 1, 4]);
        let y = Array::from_slice(&[2.0f32, 2.0, 2.0, 2.0], &[1, 1, 4]);

        // Capture the exact one-shot outputs first. sc-18316 promoted retention to a production
        // default, so the one-shot arm is now reachable only through an explicit opt-out; without it
        // these reference calls would themselves build the retained handles the assertions below
        // measure. Release the handles and reset the trace probes afterward so those assertions count
        // only retained-handle traces, not these reference calls.
        let (
            oneshot_gated,
            oneshot_rope,
            oneshot_modulate_matching,
            oneshot_modulate_f32,
            oneshot_gelu_exact,
            oneshot_gelu_quick,
        ) = {
            let _opt_out = crate::capability::CapabilityOptOut::install(
                crate::capability::PipelineCapability::RetainedCompilation,
            );
            (
                gated(&x, &gate, &y).unwrap(),
                rope_rotate(&x, &gate, &y, &x).unwrap(),
                modulate(&x, &gate, &y, true).unwrap(),
                modulate(&x, &gate, &y, false).unwrap(),
                gelu_exact(&x).unwrap(),
                gelu_quick(&x).unwrap(),
            )
        };
        release_retained_compile_glue();
        reset_compile_trace_counts();

        let scope = diagnostics::begin_request_with_toggles(
            "retained-shared-nn",
            "test",
            &[RETAINED_COMPILATION],
        )
        .unwrap();

        let gated_first = gated(&x, &gate, &y).unwrap();
        let gated_second = gated(&x, &gate, &y).unwrap();
        for retained in [&gated_first, &gated_second] {
            assert!(array_eq(retained, &oneshot_gated, None)
                .unwrap()
                .item::<bool>());
        }

        let (rope_real_first, rope_imag_first) = rope_rotate(&x, &gate, &y, &x).unwrap();
        let (rope_real_second, rope_imag_second) = rope_rotate(&x, &gate, &y, &x).unwrap();
        for ((first, second), oneshot) in [
            (rope_real_first, rope_real_second),
            (rope_imag_first, rope_imag_second),
        ]
        .into_iter()
        .zip([&oneshot_rope.0, &oneshot_rope.1])
        {
            for retained in [&first, &second] {
                assert!(array_eq(retained, oneshot, None).unwrap().item::<bool>());
            }
        }

        for (matches_scale, oneshot) in [
            (true, &oneshot_modulate_matching),
            (false, &oneshot_modulate_f32),
        ] {
            let first = modulate(&x, &gate, &y, matches_scale).unwrap();
            let second = modulate(&x, &gate, &y, matches_scale).unwrap();
            for retained in [&first, &second] {
                assert!(array_eq(retained, oneshot, None).unwrap().item::<bool>());
            }
        }

        for (activation, oneshot) in [
            (
                gelu_exact as fn(&Array) -> Result<Array>,
                &oneshot_gelu_exact,
            ),
            (gelu_quick, &oneshot_gelu_quick),
        ] {
            let first = activation(&x).unwrap();
            let second = activation(&x).unwrap();
            for retained in [&first, &second] {
                assert!(array_eq(retained, oneshot, None).unwrap().item::<bool>());
            }
        }

        let report = scope.finish();
        let compile_count = |site: &'static str, disposition| {
            report
                .counters
                .iter()
                .find_map(|counter| match counter {
                    DiagnosticCounter::Compile {
                        site: recorded_site,
                        disposition: recorded_disposition,
                        count,
                    } if *recorded_site == site && *recorded_disposition == disposition => {
                        Some(*count)
                    }
                    _ => None,
                })
                .unwrap_or(0)
        };
        for (site, misses, hits) in [
            (SITE_GATED, 1, 1),
            (SITE_ROPE_ROTATE, 1, 1),
            (SITE_MODULATE, 2, 2),
            (SITE_GELU_EXACT, 1, 1),
            (SITE_GELU_QUICK, 1, 1),
        ] {
            assert_eq!(
                compile_count(site, CompileDisposition::RetainedMiss),
                misses
            );
            assert_eq!(compile_count(site, CompileDisposition::RetainedHit), hits);
        }
        assert!(report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Toggle {
                toggle: RETAINED_COMPILATION,
                disposition: ToggleDisposition::Applied,
                count: 12,
            }
        )));
        assert!(all_compile_trace_counts().iter().all(|&count| count == 1));

        // Finishing diagnostics must not drop the retained handle. The same dtype at a new shape is
        // a shapeless-cache hit in the next request; a genuinely new dtype signature is a miss.
        let next_scope = diagnostics::begin_request_with_toggles(
            "retained-shared-nn-next-request",
            "test",
            &[RETAINED_COMPILATION],
        )
        .unwrap();
        let shape_x = Array::from_slice(&[1.0f32, 2.0], &[1, 1, 2]);
        let shape_gate = Array::from_slice(&[0.5f32, 0.25], &[1, 1, 2]);
        let shape_y = Array::from_slice(&[3.0f32, 4.0], &[1, 1, 2]);
        gated(&shape_x, &shape_gate, &shape_y)
            .unwrap()
            .eval()
            .unwrap();
        let half_x = shape_x.as_dtype(Dtype::Float16).unwrap();
        let half_gate = shape_gate.as_dtype(Dtype::Float16).unwrap();
        let half_y = shape_y.as_dtype(Dtype::Float16).unwrap();
        gated(&half_x, &half_gate, &half_y).unwrap().eval().unwrap();
        let next_report = next_scope.finish();
        assert!(next_report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Compile {
                site: SITE_GATED,
                disposition: CompileDisposition::RetainedHit,
                count: 1,
            }
        )));
        assert!(next_report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Compile {
                site: SITE_GATED,
                disposition: CompileDisposition::RetainedMiss,
                count: 1,
            }
        )));
        assert!(next_report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Toggle {
                toggle: RETAINED_COMPILATION,
                disposition: ToggleDisposition::Applied,
                count: 2,
            }
        )));
        assert_eq!(
            compile_trace_count(TRACE_GATED),
            2,
            "only the new dtype signature should retrace"
        );

        let baseline = diagnostics::begin_request("oneshot-shared-nn", "test").unwrap();
        gated(&x, &gate, &y).unwrap().eval().unwrap();
        let baseline = baseline.finish();
        assert!(baseline.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Compile {
                site: SITE_GATED,
                disposition: CompileDisposition::OneShot,
                count: 1,
            }
        )));
        assert!(!baseline.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Toggle {
                toggle: RETAINED_COMPILATION,
                disposition: ToggleDisposition::Applied,
                ..
            }
        )));

        // A one-shot compile owns an independent MLX lease. It must neither touch this retained
        // handle nor make the diagnostic signature inventory claim that the retained graph missed.
        let after_oneshot = diagnostics::begin_request_with_toggles(
            "retained-shared-nn-after-oneshot",
            "test",
            &[RETAINED_COMPILATION],
        )
        .unwrap();
        gated(&x, &gate, &y).unwrap().eval().unwrap();
        let after_oneshot = after_oneshot.finish();
        assert!(after_oneshot.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Compile {
                site: SITE_GATED,
                disposition: CompileDisposition::RetainedHit,
                count: 1,
            }
        )));

        // A real process cache clear is different: the upstream generation advances, so the next
        // retained call must fail closed as a miss even though the Rust handle remains alive.
        mlx_rs::transforms::compile::clear_cache();
        let after_cache_clear = diagnostics::begin_request_with_toggles(
            "retained-shared-nn-after-cache-clear",
            "test",
            &[RETAINED_COMPILATION],
        )
        .unwrap();
        gated(&x, &gate, &y).unwrap().eval().unwrap();
        let after_cache_clear = after_cache_clear.finish();
        assert!(after_cache_clear.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Compile {
                site: SITE_GATED,
                disposition: CompileDisposition::RetainedMiss,
                count: 1,
            }
        )));

        set_compile_glue(false);
        release_retained_compile_glue();
    }

    #[test]
    #[ignore = "serialized audit of process-global MLX active/cache counters"]
    fn retained_compile_handles_do_not_pin_request_arrays() {
        use crate::diagnostics::{self, RETAINED_COMPILATION};
        use mlx_rs::memory::{clear_cache, get_active_memory, get_cache_memory};
        use mlx_rs::ops::ones;

        set_compile_glue(false);
        release_retained_compile_glue();
        clear_cache();
        let baseline_active = get_active_memory();

        let input = ones::<f32>(&[1024, 1024]).unwrap();
        input.eval().unwrap();
        clear_cache();
        let input_active = get_active_memory();
        let request_bytes = input.nbytes();

        let scope = diagnostics::begin_request_with_toggles(
            "retained-memory-audit",
            "test",
            &[RETAINED_COMPILATION],
        )
        .unwrap();
        set_compile_glue(true);
        let output = gelu_quick(&input).unwrap();
        output.eval().unwrap();
        let _ = gelu_quick(&input).unwrap();
        let _ = scope.finish();
        drop(output);
        drop(input);
        clear_cache();

        let retained_active = get_active_memory();
        let retained_cache = get_cache_memory();
        assert!(
            retained_active.saturating_sub(baseline_active) < request_bytes / 8,
            "a retained graph must not pin a request-sized input/output allocation: baseline={baseline_active}, retained={retained_active}, request={request_bytes}"
        );
        assert_eq!(
            retained_cache, 0,
            "clear_cache must release allocator cache"
        );

        release_retained_compile_glue();
        clear_cache();
        let released_active = get_active_memory();
        let released_cache = get_cache_memory();
        assert!(released_active <= retained_active);
        assert_eq!(released_cache, 0);
        eprintln!(
            "[retained-memory] baseline_active={baseline_active} input_active={input_active} retained_active={retained_active} released_active={released_active} retained_cache={retained_cache} released_cache={released_cache} request_bytes={request_bytes}"
        );
        set_compile_glue(false);
    }

    #[test]
    fn linear_is_fused_addmm() {
        // sc-2779: the shared biased-linear helper must be a FUSED addmm. In bf16, addmm differs
        // from matmul+add (single vs double rounding), so prove fusion on bf16 inputs.
        let w = Array::from_slice(
            &(0..64 * 64)
                .map(|i| (i as f32 * 0.013).sin() * 0.05)
                .collect::<Vec<_>>(),
            &[64, 64],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let b = Array::from_slice(
            &(0..64)
                .map(|i| (i as f32 * 0.7).cos() * 0.1)
                .collect::<Vec<_>>(),
            &[64],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let x = Array::from_slice(
            &(0..4 * 64)
                .map(|i| (i as f32 * 0.031).sin() * 0.5)
                .collect::<Vec<_>>(),
            &[4, 64],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();

        let got = linear(&x, &w, &b).unwrap();
        let want = addmm(&b, &x, w.t(), 1.0, 1.0).unwrap();
        assert!(array_eq(&got, &want, false).unwrap().item::<bool>());
    }

    #[test]
    fn gelu_tanh_preserves_dtype() {
        // sc-2779: a bf16 input must stay bf16 (MLX weak-casts the constants to the input dtype),
        // and an f32 input must stay f32.
        let x32 = Array::from_slice(&[-2.0f32, -0.5, 0.0, 0.5, 1.0, 3.0], &[2, 3]);
        assert_eq!(gelu_tanh(&x32).unwrap().dtype(), Dtype::Float32);
        let xbf = x32.as_dtype(Dtype::Bfloat16).unwrap();
        assert_eq!(gelu_tanh(&xbf).unwrap().dtype(), Dtype::Bfloat16);
    }

    #[test]
    fn gelu_tanh_f32_matches_closed_form() {
        // f32 path matches the closed form computed with the f64-host √(2/π) constant, bit-exact.
        let x = Array::from_slice(&[-2.0f32, -0.5, 0.0, 0.5, 1.0, 3.0], &[2, 3]);
        let c = scalar((2.0_f64 / std::f64::consts::PI).sqrt() as f32);
        let x3 = power(&x, Array::from_int(3)).unwrap();
        let inner = multiply(
            add(&x, multiply(&x3, scalar(0.044_715)).unwrap()).unwrap(),
            &c,
        )
        .unwrap();
        let gate = add(tanh(&inner).unwrap(), scalar(1.0)).unwrap();
        let want = multiply(multiply(&x, scalar(0.5)).unwrap(), &gate).unwrap();
        assert!(array_eq(gelu_tanh(&x).unwrap(), &want, false)
            .unwrap()
            .item::<bool>());
    }

    #[test]
    fn gelu_tanh_bf16_is_close_to_f32_truth() {
        // Preserving bf16 must not mean *wrong*: the bf16 result tracks the f32 reference within
        // bf16 rounding.
        let x = Array::from_slice(&[-2.0f32, -0.5, 0.0, 0.5, 1.0, 3.0], &[2, 3]);
        let truth = gelu_tanh(&x).unwrap();
        let bf = gelu_tanh(&x.as_dtype(Dtype::Bfloat16).unwrap())
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let d = max(abs(subtract(&bf, &truth).unwrap()).unwrap(), None)
            .unwrap()
            .item::<f32>();
        assert!(d < 5e-2, "bf16 gelu_tanh diverged from f32 truth: {d}");
    }

    /// Both ways of turning P3 **off** restore the composed operation and stay silent.
    ///
    /// sc-18318 inverted this test's original premise: the *default* path is now the fused one, so
    /// what needs proving is that the two off-switches — a toggle-free benchmark variant and an
    /// explicit [`crate::capability::CapabilityOptOut`] — genuinely reinstate the pre-promotion
    /// composed expression (bit-identically) and emit no P3 receipts while doing it.
    #[test]
    fn p3_off_switches_restore_every_composed_operation_without_receipts() {
        let activation = patterned(&[3, 17, 65], false);
        let x2 = patterned(&[1, 8, 8, 16], false);
        let w2 = patterned(&[16, 3, 3, 16], true);
        let b2 = patterned(&[16], false);
        let x3 = patterned(&[1, 4, 4, 4, 16], false);
        let w3 = patterned(&[16, 3, 3, 3, 16], true);
        let b3 = patterned(&[16], false);
        let gn_x = patterned(&[2, 3, 5, 32], false);
        let gn_w = patterned(&[32], true);
        let gn_b = patterned(&[32], false);
        let qmm_x = patterned(&[32, 64], false);
        let qmm_w = patterned(&[128, 64], true);
        let qmm_bias = patterned(&[128], false);
        let (qmm_wq, qmm_scales, qmm_biases) = quantize(&qmm_w, 64, 4).unwrap();

        let expected_silu = silu(&activation).unwrap();
        let expected_gelu = gelu_tanh(&activation).unwrap();
        let expected_conv2 =
            conv2d_general(&x2, &w2, Some(&b2), (1, 1), (1, 1), (1, 1), 1).unwrap();
        let expected_conv3 = conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (1, 1, 1)).unwrap();
        let expected_group_norm = group_norm(&gn_x, &gn_w, &gn_b, 8, 1e-5).unwrap();
        let expected_qmm = quantized_matmul_with_bias(
            &qmm_x,
            &qmm_wq,
            &qmm_scales,
            &qmm_biases,
            Some(&qmm_bias),
            64,
            4,
        )
        .unwrap();

        // A toggle-free benchmark variant forces the capability off for its scope; the opt-out does
        // the same for a path that cannot run it. Both must land on the identical composed values.
        let opt_out_silu = {
            let _opt_out = crate::capability::CapabilityOptOut::install(
                crate::capability::PipelineCapability::ExactEpilogues,
            );
            silu(&activation).unwrap()
        };

        let scope = diagnostics::begin_request("p3-off-full-surface", "test").unwrap();
        let actual_silu = silu(&activation).unwrap();
        let actual_gelu = gelu_tanh(&activation).unwrap();
        let actual_conv2 = conv2d_general(&x2, &w2, Some(&b2), (1, 1), (1, 1), (1, 1), 1).unwrap();
        let actual_conv3 = conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (1, 1, 1)).unwrap();
        let actual_group_norm = group_norm(&gn_x, &gn_w, &gn_b, 8, 1e-5).unwrap();
        let actual_qmm = quantized_matmul_with_bias(
            &qmm_x,
            &qmm_wq,
            &qmm_scales,
            &qmm_biases,
            Some(&qmm_bias),
            64,
            4,
        )
        .unwrap();
        let report = scope.finish();
        assert_bit_exact(
            &opt_out_silu,
            &actual_silu,
            "opt-out versus toggle-free silu",
        );

        for (actual, expected, operation) in [
            (&actual_silu, &expected_silu, diagnostics::EXACT_SILU),
            (&actual_gelu, &expected_gelu, diagnostics::EXACT_GELU_TANH),
            (
                &actual_conv2,
                &expected_conv2,
                diagnostics::EXACT_CONV2D_BIAS,
            ),
            (
                &actual_conv3,
                &expected_conv3,
                diagnostics::EXACT_CONV3D_BIAS,
            ),
            (
                &actual_group_norm,
                &expected_group_norm,
                diagnostics::EXACT_GROUP_NORM_AFFINE,
            ),
            (
                &actual_qmm,
                &expected_qmm,
                diagnostics::EXACT_QUANTIZED_MATMUL_BIAS,
            ),
        ] {
            assert_bit_exact(actual, expected, operation);
        }
        assert_no_exact_receipts(&report);
    }

    #[test]
    fn p3_exact_activations_cover_all_supported_dtypes_and_layouts() {
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let contiguous = typed_patterned(&[3, 17, 65], dtype, false);
            let noncontiguous = contiguous.transpose_axes(&[1, 0, 2]).unwrap();
            for (layout, x) in [("contiguous", contiguous), ("noncontiguous", noncontiguous)] {
                let eager_silu = composed_baseline(|| silu(&x).unwrap());
                let eager_gelu = composed_baseline(|| gelu_tanh(&x).unwrap());
                let scope = diagnostics::begin_request_with_toggles(
                    "p3-exact-activation",
                    "test",
                    &[EXACT_EPILOGUES],
                )
                .unwrap();
                let exact_silu = silu(&x).unwrap();
                let exact_gelu = gelu_tanh(&x).unwrap();
                let report = scope.finish();

                assert_bit_exact(
                    &exact_silu,
                    &eager_silu,
                    &format!("silu {dtype:?} {layout}"),
                );
                assert_bit_exact(
                    &exact_gelu,
                    &eager_gelu,
                    &format!("gelu_tanh {dtype:?} {layout}"),
                );
                assert_exact_receipt(
                    &report,
                    diagnostics::EXACT_SILU,
                    ToggleDisposition::Applied,
                    None,
                    1,
                );
                assert_exact_receipt(
                    &report,
                    diagnostics::EXACT_GELU_TANH,
                    ToggleDisposition::Applied,
                    None,
                    1,
                );
                assert_exact_toggle(&report, ToggleDisposition::Applied);
            }
        }
    }

    #[test]
    fn p3_exact_convolution_and_group_norm_cover_supported_dispatches() {
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            // These four 2-D cases mirror the native selector's regular, odd/batched,
            // non-contiguous, and direct-general implicit-GEMM classes. On NAX hardware f16/bf16
            // exercise the matrix-unit kernels while f32 remains on the standard dispatcher.
            for (input_shape, weight_shape, noncontiguous) in [
                (&[1, 8, 8, 16][..], &[16, 3, 3, 16][..], false),
                (&[2, 9, 11, 16][..], &[16, 3, 3, 16][..], false),
                (&[2, 9, 11, 16][..], &[16, 3, 3, 16][..], true),
                (&[2, 15, 17, 5][..], &[7, 3, 3, 5][..], false),
            ] {
                let mut source_shape = input_shape.to_vec();
                if noncontiguous {
                    source_shape.swap(1, 2);
                }
                let mut x = typed_patterned(&source_shape, dtype, false);
                if noncontiguous {
                    x = x.transpose_axes(&[0, 2, 1, 3]).unwrap();
                }
                let w = typed_patterned(weight_shape, dtype, true);
                let b = typed_patterned(&[weight_shape[0]], dtype, false);
                let eager = composed_baseline(|| {
                    conv2d_general(&x, &w, Some(&b), (1, 1), (1, 1), (1, 1), 1).unwrap()
                });
                let scope = diagnostics::begin_request_with_toggles(
                    "p3-exact-conv2d",
                    "test",
                    &[EXACT_EPILOGUES],
                )
                .unwrap();
                let exact = conv2d_general(&x, &w, Some(&b), (1, 1), (1, 1), (1, 1), 1).unwrap();
                let report = scope.finish();

                assert_bit_exact(
                    &exact,
                    &eager,
                    &format!("conv2d {dtype:?} {input_shape:?} noncontiguous={noncontiguous}"),
                );
                assert_exact_receipt(
                    &report,
                    diagnostics::EXACT_CONV2D_BIAS,
                    ToggleDisposition::Applied,
                    None,
                    1,
                );
                assert_exact_toggle(&report, ToggleDisposition::Applied);
            }

            let x3 = typed_patterned(&[2, 3, 5, 7, 16], dtype, false);
            let w3 = typed_patterned(&[16, 3, 3, 3, 16], dtype, true);
            let b3 = typed_patterned(&[16], dtype, false);
            let eager3 =
                composed_baseline(|| conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (1, 1, 1)).unwrap());
            let scope = diagnostics::begin_request_with_toggles(
                "p3-exact-conv3d",
                "test",
                &[EXACT_EPILOGUES],
            )
            .unwrap();
            let exact3 = conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (1, 1, 1)).unwrap();
            let report = scope.finish();
            assert_bit_exact(&exact3, &eager3, &format!("conv3d {dtype:?}"));
            assert_exact_receipt(
                &report,
                diagnostics::EXACT_CONV3D_BIAS,
                ToggleDisposition::Applied,
                None,
                1,
            );
            assert_exact_toggle(&report, ToggleDisposition::Applied);

            // Small and large normalized axes select the single-row and looped kernels. The final
            // case proves the same exact output for a non-contiguous input view.
            let regular = typed_patterned(&[2, 3, 5, 32], dtype, false);
            let looped = typed_patterned(&[1, 67, 101, 64], dtype, false);
            let noncontiguous = typed_patterned(&[2, 4, 3, 32], dtype, false)
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap();
            for (layout, x) in [
                ("single-row", regular),
                ("looped", looped),
                ("noncontiguous", noncontiguous),
            ] {
                let channels = *x.shape().last().unwrap();
                let (weight, bias) = if layout == "noncontiguous" {
                    let weight_source = typed_patterned(&[channels * 2], dtype, true);
                    let bias_source = typed_patterned(&[channels * 2], dtype, false);
                    (
                        weight_source.index((..).stride_by(2)),
                        bias_source.index((1..).stride_by(2)),
                    )
                } else {
                    (
                        typed_patterned(&[channels], dtype, true),
                        typed_patterned(&[channels], dtype, false),
                    )
                };
                let eager = composed_baseline(|| group_norm(&x, &weight, &bias, 8, 1e-5).unwrap());
                let scope = diagnostics::begin_request_with_toggles(
                    "p3-exact-group-norm",
                    "test",
                    &[EXACT_EPILOGUES],
                )
                .unwrap();
                let exact = group_norm(&x, &weight, &bias, 8, 1e-5).unwrap();
                let report = scope.finish();

                assert_bit_exact(&exact, &eager, &format!("group_norm {dtype:?} {layout}"));
                assert_exact_receipt(
                    &report,
                    diagnostics::EXACT_GROUP_NORM_AFFINE,
                    ToggleDisposition::Applied,
                    None,
                    1,
                );
                assert_exact_toggle(&report, ToggleDisposition::Applied);
            }
        }
    }

    #[test]
    fn p3_unsupported_operations_preserve_composed_outputs_and_reasons() {
        let activation = Array::from_slice(&[-2i32, -1, 0, 1, 2], &[5]);
        let conv2_x = patterned(&[1, 8, 8, 16], false);
        let conv2_w = patterned(&[16, 3, 3, 8], true);
        let conv2_b = patterned(&[16], false);
        let conv3_x = patterned(&[1, 4, 4, 4, 5], false);
        let conv3_w = patterned(&[17, 3, 3, 3, 5], true);
        let conv3_b = patterned(&[17], false);
        let gn_x = patterned(&[2, 3, 5, 32], false);
        let gn_w = patterned(&[32], true).as_dtype(Dtype::Float16).unwrap();
        let gn_b = patterned(&[32], false);
        let qmm_x = patterned(&[1, 128], false);
        let qmm_w = patterned(&[1024, 128], true);
        let qmm_bias = patterned(&[1024], false);
        let (qmm_wq, qmm_scales, qmm_biases) = quantize(&qmm_w, 64, 4).unwrap();

        let eager_silu = composed_baseline(|| silu(&activation).unwrap());
        let eager_gelu = composed_baseline(|| gelu_tanh(&activation).unwrap());
        let eager_conv2 = composed_baseline(|| {
            conv2d_general(
                &conv2_x,
                &conv2_w,
                Some(&conv2_b),
                (1, 1),
                (1, 1),
                (1, 1),
                2,
            )
            .unwrap()
        });
        let eager_conv3 = composed_baseline(|| {
            conv3d(&conv3_x, &conv3_w, Some(&conv3_b), (1, 1, 1), (1, 1, 1)).unwrap()
        });
        let eager_group_norm =
            composed_baseline(|| group_norm(&gn_x, &gn_w, &gn_b, 8, 1e-5).unwrap());
        let eager_qmm = composed_baseline(|| {
            quantized_matmul_with_bias(
                &qmm_x,
                &qmm_wq,
                &qmm_scales,
                &qmm_biases,
                Some(&qmm_bias),
                64,
                4,
            )
            .unwrap()
        });

        let scope =
            diagnostics::begin_request_with_toggles("p3-all-fallback", "test", &[EXACT_EPILOGUES])
                .unwrap();
        let fallback_silu = silu(&activation).unwrap();
        let fallback_gelu = gelu_tanh(&activation).unwrap();
        let fallback_conv2 = conv2d_general(
            &conv2_x,
            &conv2_w,
            Some(&conv2_b),
            (1, 1),
            (1, 1),
            (1, 1),
            2,
        )
        .unwrap();
        let fallback_conv3 =
            conv3d(&conv3_x, &conv3_w, Some(&conv3_b), (1, 1, 1), (1, 1, 1)).unwrap();
        let fallback_group_norm = group_norm(&gn_x, &gn_w, &gn_b, 8, 1e-5).unwrap();
        let fallback_qmm = quantized_matmul_with_bias(
            &qmm_x,
            &qmm_wq,
            &qmm_scales,
            &qmm_biases,
            Some(&qmm_bias),
            64,
            4,
        )
        .unwrap();
        let report = scope.finish();

        for (actual, expected, operation) in [
            (&fallback_silu, &eager_silu, diagnostics::EXACT_SILU),
            (&fallback_gelu, &eager_gelu, diagnostics::EXACT_GELU_TANH),
            (
                &fallback_conv2,
                &eager_conv2,
                diagnostics::EXACT_CONV2D_BIAS,
            ),
            (
                &fallback_conv3,
                &eager_conv3,
                diagnostics::EXACT_CONV3D_BIAS,
            ),
            (
                &fallback_group_norm,
                &eager_group_norm,
                diagnostics::EXACT_GROUP_NORM_AFFINE,
            ),
            (
                &fallback_qmm,
                &eager_qmm,
                diagnostics::EXACT_QUANTIZED_MATMUL_BIAS,
            ),
        ] {
            assert_bit_exact(actual, expected, operation);
            assert_exact_receipt(
                &report,
                operation,
                ToggleDisposition::Fallback,
                Some(EXACT_EPILOGUE_FALLBACK_REASON),
                1,
            );
        }
        assert_exact_toggle(&report, ToggleDisposition::Fallback);
    }

    #[test]
    fn p3_q4_q8_bias_is_exact_across_standard_and_nax_eligible_dtypes() {
        struct Case {
            context: String,
            x: Array,
            wq: Array,
            scales: Array,
            biases: Array,
            output_bias: Array,
            group_size: i32,
            bits: i32,
            eager: Array,
        }

        const M: i32 = 512;
        const N: i32 = 1024;
        const K: i32 = 128;
        let x_f32 = patterned(&[M, K], false);
        let w_f32 = patterned(&[N, K], true);
        let output_bias_f32 = patterned(&[N], false);
        let mut cases = Vec::new();
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let x = x_f32.as_dtype(dtype).unwrap();
            let w = w_f32.as_dtype(dtype).unwrap();
            let output_bias = output_bias_f32.as_dtype(dtype).unwrap();
            for bits in [4, 8] {
                for group_size in [32, 64, 128] {
                    let (wq, scales, biases) = quantize(&w, group_size, bits).unwrap();
                    let eager = composed_baseline(|| {
                        quantized_matmul_with_bias(
                            &x,
                            &wq,
                            &scales,
                            &biases,
                            Some(&output_bias),
                            group_size,
                            bits,
                        )
                        .unwrap()
                    });
                    cases.push(Case {
                        context: format!("standard {dtype:?} Q{bits} gs{group_size}"),
                        x: x.clone(),
                        wq,
                        scales,
                        biases,
                        output_bias: output_bias.clone(),
                        group_size,
                        bits,
                        eager,
                    });
                }
            }
        }

        // One odd, batched, non-contiguous shape per standard/NAX-eligible dtype and bit width.
        // The dense bias is one-dimensional and therefore broadcasts across both leading axes.
        const ODD_M: i32 = 257;
        const ODD_N: i32 = 1001;
        let odd_x_base = patterned(&[2, K, ODD_M], false);
        let odd_w_f32 = patterned(&[ODD_N, K], true);
        let odd_output_bias_f32 = patterned(&[ODD_N], false);
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let x = odd_x_base
                .as_dtype(dtype)
                .unwrap()
                .transpose_axes(&[0, 2, 1])
                .unwrap();
            let w = odd_w_f32.as_dtype(dtype).unwrap();
            let output_bias = odd_output_bias_f32.as_dtype(dtype).unwrap();
            for bits in [4, 8] {
                for group_size in [32, 64, 128] {
                    let (wq, scales, biases) = quantize(&w, group_size, bits).unwrap();
                    let eager = composed_baseline(|| {
                        quantized_matmul_with_bias(
                            &x,
                            &wq,
                            &scales,
                            &biases,
                            Some(&output_bias),
                            group_size,
                            bits,
                        )
                        .unwrap()
                    });
                    cases.push(Case {
                        context: format!("odd {dtype:?} Q{bits} gs{group_size}"),
                        x: x.clone(),
                        wq,
                        scales,
                        biases,
                        output_bias: output_bias.clone(),
                        group_size,
                        bits,
                        eager,
                    });
                }
            }
        }

        // A broadcast leading dimension keeps each matrix's final two dimensions contiguous while
        // the full view is non-row-contiguous. This must select the batched qmm kernel using M=33,
        // not collapse the two batches into one M=66 matrix during strict admission.
        const BATCH_M: i32 = 33;
        const BATCH_N: i32 = 1001;
        let batch_x_base = patterned(&[1, BATCH_M, K], false);
        let batch_w_f32 = patterned(&[BATCH_N, K], true);
        let batch_output_bias_f32 = patterned(&[BATCH_N], false);
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let x_base = batch_x_base.as_dtype(dtype).unwrap();
            let x = broadcast_to(&x_base, &[2, BATCH_M, K]).unwrap();
            // Materialize the broadcast before classifying it as an admitted batched case. An
            // unscheduled view has only provisional contiguous flags, so strict admission must
            // conservatively check both its aggregate M=66 interpretation and its eventual
            // batched M=33 layout. The aggregate path legitimately selects split-K for gs32 and
            // would therefore be a truthful fallback rather than evidence for the batched kernel.
            mlx_rs::transforms::eval([&x]).unwrap();
            let w = batch_w_f32.as_dtype(dtype).unwrap();
            let output_bias = batch_output_bias_f32.as_dtype(dtype).unwrap();
            for bits in [4, 8] {
                for group_size in [32, 64, 128] {
                    let (wq, scales, biases) = quantize(&w, group_size, bits).unwrap();
                    let eager = composed_baseline(|| {
                        quantized_matmul_with_bias(
                            &x,
                            &wq,
                            &scales,
                            &biases,
                            Some(&output_bias),
                            group_size,
                            bits,
                        )
                        .unwrap()
                    });
                    cases.push(Case {
                        context: format!("batch {dtype:?} Q{bits} gs{group_size}"),
                        x: x.clone(),
                        wq,
                        scales,
                        biases,
                        output_bias: output_bias.clone(),
                        group_size,
                        bits,
                        eager,
                    });
                }
            }
        }

        // Small-M Q4/Q8 shapes select qmv rather than qmm. Cover all supported dtypes so every
        // standard/NAX-eligible input proves the truthful composed fallback and stable reason.
        let small_x_f32 = patterned(&[1, K], false);
        let small_w_f32 = patterned(&[N, K], true);
        let small_output_bias_f32 = patterned(&[N], false);
        let mut fallback_cases = Vec::new();
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            let x = small_x_f32.as_dtype(dtype).unwrap();
            let w = small_w_f32.as_dtype(dtype).unwrap();
            let output_bias = small_output_bias_f32.as_dtype(dtype).unwrap();
            for bits in [4, 8] {
                let (wq, scales, biases) = quantize(&w, 64, bits).unwrap();
                let eager = composed_baseline(|| {
                    quantized_matmul_with_bias(
                        &x,
                        &wq,
                        &scales,
                        &biases,
                        Some(&output_bias),
                        64,
                        bits,
                    )
                    .unwrap()
                });
                fallback_cases.push(Case {
                    context: format!("small {dtype:?} Q{bits} gs64"),
                    x: x.clone(),
                    wq,
                    scales,
                    biases,
                    output_bias: output_bias.clone(),
                    group_size: 64,
                    bits,
                    eager,
                });
            }
        }

        let scope = diagnostics::begin_request_with_toggles(
            "p3-exact-qmm-bias",
            "test",
            &[EXACT_EPILOGUES],
        )
        .unwrap();
        for case in &cases {
            let exact = quantized_matmul_with_bias(
                &case.x,
                &case.wq,
                &case.scales,
                &case.biases,
                Some(&case.output_bias),
                case.group_size,
                case.bits,
            )
            .unwrap();
            assert_bit_exact(&exact, &case.eager, &case.context);
        }
        for case in &fallback_cases {
            let fallback = quantized_matmul_with_bias(
                &case.x,
                &case.wq,
                &case.scales,
                &case.biases,
                Some(&case.output_bias),
                case.group_size,
                case.bits,
            )
            .unwrap();
            assert_bit_exact(&fallback, &case.eager, "quantized_matmul_bias fallback");
        }
        let report = scope.finish();

        assert_exact_receipt(
            &report,
            diagnostics::EXACT_QUANTIZED_MATMUL_BIAS,
            ToggleDisposition::Applied,
            None,
            cases.len() as u64,
        );
        assert_exact_receipt(
            &report,
            diagnostics::EXACT_QUANTIZED_MATMUL_BIAS,
            ToggleDisposition::Fallback,
            Some(EXACT_EPILOGUE_FALLBACK_REASON),
            fallback_cases.len() as u64,
        );
        assert_exact_toggle(&report, ToggleDisposition::Applied);
    }

    /// The P3 layout class the original suite never covered: a **channel-strided** activation.
    ///
    /// Every "noncontiguous" case in the tests above either transposes only axes the operation
    /// reduces over or leaves the channel axis innermost. `x_nchw.transpose_axes(&[0, 2, 3, 1])` —
    /// the standard VAE NCHW→NHWC view, channel stride `H·W` — is the layout a kernel that reads its
    /// input as row-contiguous gets wrong, and it was entirely untested. It is where
    /// `group_norm_affine` silently corrupted the Z-Image mid-block attention while reporting
    /// `Applied`.
    ///
    /// **Scope, stated precisely.** This covers the layout for all six operations, and the other
    /// five are bit-exact on it with no help — which is why the contiguity normalization in
    /// [`group_norm`] is confined to GroupNorm. It is *not* the discriminating test for that
    /// normalization: the corruption needs the strided view to survive unmaterialized through a
    /// larger graph (in `VaeAttention::forward` the same view feeds both the norm and the residual),
    /// and a focused call like this one materializes it first, so this passes either way. The
    /// mutation-discriminating guard is the golden-fixture parity test
    /// `mlx-gen-z-image/tests/vae_submodules.rs::vae_attention_matches_fork`, which fails by 1.4e-1
    /// the moment the normalization is removed. That scheduling dependence is also why the same
    /// defect surfaced in `mlx-gen-mochi`'s decode only under a loaded parallel test lane.
    #[test]
    fn channel_strided_group_norm_is_exact() {
        for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            // NCHW → NHWC, the layout every VAE hands its normalizations.
            let nchw = typed_patterned(&[2, 32, 5, 7], dtype, false);
            let x = nchw.transpose_axes(&[0, 2, 3, 1]).unwrap();
            let weight = typed_patterned(&[32], dtype, true);
            let bias = typed_patterned(&[32], dtype, false);

            let composed = composed_baseline(|| group_norm(&x, &weight, &bias, 8, 1e-5).unwrap());
            let scope = diagnostics::begin_request_with_toggles(
                "p3-channel-strided-group-norm",
                "test",
                &[EXACT_EPILOGUES],
            )
            .unwrap();
            let exact = group_norm(&x, &weight, &bias, 8, 1e-5).unwrap();
            let report = scope.finish();

            assert_bit_exact(
                &exact,
                &composed,
                &format!("channel-strided group_norm {dtype:?}"),
            );
            assert_exact_receipt(
                &report,
                diagnostics::EXACT_GROUP_NORM_AFFINE,
                ToggleDisposition::Applied,
                None,
                1,
            );

            // Elementwise and convolution epilogues over the same channel-strided view.
            let activation_composed =
                composed_baseline(|| (silu(&x).unwrap(), gelu_tanh(&x).unwrap()));
            assert_bit_exact(
                &silu(&x).unwrap(),
                &activation_composed.0,
                &format!("channel-strided silu {dtype:?}"),
            );
            assert_bit_exact(
                &gelu_tanh(&x).unwrap(),
                &activation_composed.1,
                &format!("channel-strided gelu_tanh {dtype:?}"),
            );

            let conv_w = typed_patterned(&[8, 3, 3, 32], dtype, true);
            let conv_b = typed_patterned(&[8], dtype, false);
            let conv_composed = composed_baseline(|| {
                conv2d_general(&x, &conv_w, Some(&conv_b), (1, 1), (1, 1), (1, 1), 1).unwrap()
            });
            assert_bit_exact(
                &conv2d_general(&x, &conv_w, Some(&conv_b), (1, 1), (1, 1), (1, 1), 1).unwrap(),
                &conv_composed,
                &format!("channel-strided conv2d {dtype:?}"),
            );

            // NCTHW → NDHWC, the video counterpart (mlx-gen-mochi's causal Conv3d decoder).
            let ncthw = typed_patterned(&[1, 32, 3, 5, 7], dtype, false);
            let x3 = ncthw.transpose_axes(&[0, 2, 3, 4, 1]).unwrap();
            let w3 = typed_patterned(&[8, 1, 3, 3, 32], dtype, true);
            let b3 = typed_patterned(&[8], dtype, false);
            let conv3_composed =
                composed_baseline(|| conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (0, 0, 0)).unwrap());
            assert_bit_exact(
                &conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (0, 0, 0)).unwrap(),
                &conv3_composed,
                &format!("channel-strided conv3d {dtype:?}"),
            );
        }
    }

    #[test]
    fn conv3d_1x1x1_sums_input_channels_with_bias() {
        // NDHWC: a single voxel with 2 input channels [1, 2].
        let x = Array::from_slice(&[1.0f32, 2.0], &[1, 1, 1, 1, 2]);
        // weight [out=1, kD=1, kH=1, kW=1, in=2] = ones -> sums over the input channels.
        let w = Array::from_slice(&[1.0f32, 1.0], &[1, 1, 1, 1, 2]);
        let bias = Array::from_slice(&[10.0f32], &[1]);
        let y = conv3d(&x, &w, Some(&bias), (1, 1, 1), (0, 0, 0)).unwrap();
        assert_eq!(y.shape(), &[1, 1, 1, 1, 1]);
        assert_eq!(y.item::<f32>(), 13.0); // 1 + 2 + bias 10
    }

    /// sc-18316 reachability, proven with **no diagnostic scope at all** — production conditions.
    ///
    /// The shipped-but-unreachable defect was that `retained_compilation_requested()` consulted a
    /// benchmark toggle, so every production render fell to `compile(f, true)(args)`: a fresh handle
    /// traced and leased *per call*, on every block of every step. That arm is directly observable
    /// here — it retraces the graph function once per call and leaves no retained handle — so this
    /// asserts the counts rather than asserting that a toggle can be flipped.
    #[test]
    fn production_default_reaches_the_retained_arm_with_no_diagnostic_scope() {
        use crate::capability::{CapabilityOptOut, PipelineCapability};
        let _counts = hold_compile_trace_counts();

        const CALLS: usize = 4;
        let x = patterned(&[2, 3, 8], false);
        let gate = patterned(&[2, 3, 8], true);
        let y = patterned(&[2, 3, 8], false);
        let reset = || {
            release_retained_compile_glue();
            reset_compile_trace_counts();
        };
        let traces = compile_trace_count;

        // The production denoise loops bind exactly this guard and install no diagnostic scope.
        let _glue = CompileGlueGuard::enable();

        // Pre-promotion arm, reachable now only through an explicit opt-out.
        reset();
        let mut one_shot = Vec::new();
        {
            let _opt_out = CapabilityOptOut::install(PipelineCapability::RetainedCompilation);
            for _ in 0..CALLS {
                one_shot.push(gated(&x, &gate, &y).unwrap());
                one_shot.push(gelu_exact(&x).unwrap());
            }
        }
        assert_eq!(
            (traces(TRACE_GATED), traces(TRACE_GELU_EXACT)),
            (CALLS, CALLS),
            "the one-shot arm re-traces every call — this is the cost sc-18316 removes"
        );
        assert!(
            !retained_compile_glue_installed(),
            "the one-shot arm must not build a retained handle"
        );

        // Production default: no scope, no opt-out.
        reset();
        let mut retained = Vec::new();
        for _ in 0..CALLS {
            retained.push(gated(&x, &gate, &y).unwrap());
            retained.push(gelu_exact(&x).unwrap());
        }
        assert_eq!(
            (traces(TRACE_GATED), traces(TRACE_GELU_EXACT)),
            (1, 1),
            "a production render must trace each retained graph once, not once per call"
        );
        assert!(
            retained_compile_glue_installed(),
            "a production render must leave the retained handles installed for reuse"
        );

        // Numeric safety: retention is pure compiled-graph reuse, so every output is bit-identical.
        for (index, (retained, one_shot)) in retained.iter().zip(&one_shot).enumerate() {
            assert_bit_exact(retained, one_shot, &format!("retained call {index}"));
        }

        reset();
        drop(_glue);
    }

    /// The same reachability, read off the receipts a production render emits.
    ///
    /// An observation scope records without overriding, so the dispositions below are the ones
    /// production produces: `RetainedMiss` once per signature, then `RetainedHit`, and **zero**
    /// `OneShot` or fallback records anywhere in the request.
    #[test]
    fn an_observed_production_request_reports_only_retained_dispositions() {
        use crate::diagnostics::CompileDisposition;

        let _counts = hold_compile_trace_counts();
        release_retained_compile_glue();
        let x = patterned(&[1, 4, 16], false);
        let gate = patterned(&[1, 4, 16], true);
        let y = patterned(&[1, 4, 16], false);

        let _glue = CompileGlueGuard::enable();
        let scope = diagnostics::begin_observed_request("nn-production-reach", "test").unwrap();
        for _ in 0..2 {
            gated(&x, &gate, &y).unwrap().eval().unwrap();
            modulate(&x, &gate, &y, true).unwrap().eval().unwrap();
            rope_rotate(&x, &gate, &y, &x).unwrap();
            gelu_exact(&x).unwrap().eval().unwrap();
            gelu_quick(&x).unwrap().eval().unwrap();
        }
        let report = scope.finish();
        drop(_glue);

        for site in [
            SITE_GATED,
            SITE_MODULATE,
            SITE_ROPE_ROTATE,
            SITE_GELU_EXACT,
            SITE_GELU_QUICK,
        ] {
            for disposition in [
                CompileDisposition::RetainedMiss,
                CompileDisposition::RetainedHit,
            ] {
                assert!(
                    report.counters.iter().any(|counter| matches!(
                        counter,
                        DiagnosticCounter::Compile {
                            site: recorded,
                            disposition: recorded_disposition,
                            count: 1,
                        } if *recorded == site && *recorded_disposition == disposition
                    )),
                    "a production request must report one {disposition:?} for {site}"
                );
            }
        }
        assert!(
            !report.counters.iter().any(|counter| matches!(
                counter,
                DiagnosticCounter::Compile {
                    disposition: CompileDisposition::OneShot,
                    ..
                } | DiagnosticCounter::Fallback { .. }
            )),
            "a production request must not reach the one-shot or eager arm"
        );
        assert!(report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Toggle {
                toggle: crate::diagnostics::RETAINED_COMPILATION,
                disposition: ToggleDisposition::Applied,
                count: 10,
            }
        )));

        release_retained_compile_glue();
    }

    /// sc-18318 reachability plus numeric safety over the whole P3 operation inventory.
    ///
    /// Every operation is driven twice under production conditions — once with the capability at its
    /// default and once through an explicit opt-out that restores the composed expression — and the
    /// two must be bit-identical. The observed receipts then prove the default run really took the
    /// native epilogue: had it taken the composed arm, `Applied` would be absent and the derived
    /// terminal receipt would read `Unavailable`.
    #[test]
    fn production_default_reaches_the_exact_epilogues_bit_exactly() {
        use crate::capability::{CapabilityOptOut, PipelineCapability};

        let activation = patterned(&[3, 17, 65], false);
        let x2 = patterned(&[1, 8, 8, 16], false);
        let w2 = patterned(&[16, 3, 3, 16], true);
        let b2 = patterned(&[16], false);
        let x3 = patterned(&[1, 4, 4, 4, 16], false);
        let w3 = patterned(&[16, 3, 3, 3, 16], true);
        let b3 = patterned(&[16], false);
        let gn_x = patterned(&[2, 3, 5, 32], false);
        let gn_w = patterned(&[32], true);
        let gn_b = patterned(&[32], false);
        let qmm_x = patterned(&[32, 64], false);
        let qmm_w = patterned(&[128, 64], true);
        let qmm_bias = patterned(&[128], false);
        let (qmm_wq, qmm_scales, qmm_biases) = quantize(&qmm_w, 64, 4).unwrap();

        let surface = || {
            vec![
                silu(&activation).unwrap(),
                gelu_tanh(&activation).unwrap(),
                conv2d_general(&x2, &w2, Some(&b2), (1, 1), (1, 1), (1, 1), 1).unwrap(),
                conv3d(&x3, &w3, Some(&b3), (1, 1, 1), (1, 1, 1)).unwrap(),
                group_norm(&gn_x, &gn_w, &gn_b, 8, 1e-5).unwrap(),
                quantized_matmul_with_bias(
                    &qmm_x,
                    &qmm_wq,
                    &qmm_scales,
                    &qmm_biases,
                    Some(&qmm_bias),
                    64,
                    4,
                )
                .unwrap(),
            ]
        };

        let composed = {
            let _opt_out = CapabilityOptOut::install(PipelineCapability::ExactEpilogues);
            assert!(!exact_epilogues_enabled());
            surface()
        };

        assert!(
            exact_epilogues_enabled(),
            "the P3 epilogues must be on by default in a production render"
        );
        let scope = diagnostics::begin_observed_request("nn-p3-production-reach", "test").unwrap();
        let fused = surface();
        let report = scope.finish();

        for (fused, composed, operation) in [
            (&fused[0], &composed[0], diagnostics::EXACT_SILU),
            (&fused[1], &composed[1], diagnostics::EXACT_GELU_TANH),
            (&fused[2], &composed[2], diagnostics::EXACT_CONV2D_BIAS),
            (&fused[3], &composed[3], diagnostics::EXACT_CONV3D_BIAS),
            (
                &fused[4],
                &composed[4],
                diagnostics::EXACT_GROUP_NORM_AFFINE,
            ),
            (
                &fused[5],
                &composed[5],
                diagnostics::EXACT_QUANTIZED_MATMUL_BIAS,
            ),
        ] {
            assert_bit_exact(fused, composed, operation);
            assert_exact_receipt(&report, operation, ToggleDisposition::Applied, None, 1);
        }
        assert_exact_toggle(&report, ToggleDisposition::Applied);
    }

    #[test]
    fn extended_retained_epilogues_report_compile_dispositions_and_bypass_in_composable_mode() {
        use crate::capability::{CapabilityOptOut, PipelineCapability};
        use crate::diagnostics::CompileDisposition;
        use mlx_layers::exec_policy::{
            SITE_GATED_TANH, SITE_GEGLU, SITE_GEGLU_EXACT, SITE_GELU_TANH, SITE_SCALE_MODULATE,
            SITE_SCALE_SHIFT, SITE_SIGMOID_GATE, SITE_SWIGLU,
        };

        let _counts = hold_compile_trace_counts();
        release_retained_compile_glue();
        let x = patterned(&[1, 4, 16], false);
        let scale = patterned(&[1, 4, 16], true);
        let shift = patterned(&[1, 4, 16], false);

        // 1. Production retained arm: 1 RetainedMiss + 1 RetainedHit per handle (scale_modulate
        //    has two handles: matching-one and f32-one, so 2 misses + 2 hits).
        {
            let _glue = CompileGlueGuard::enable();
            let scope =
                diagnostics::begin_observed_request("nn-opt16-retained-reach", "test").unwrap();
            for _ in 0..2 {
                scale_shift(&x, &scale, &shift).unwrap().eval().unwrap();
                scale_modulate(&x, &scale, true).unwrap().eval().unwrap();
                scale_modulate(&x, &scale, false).unwrap().eval().unwrap();
                gated_tanh(&x, &scale, &shift).unwrap().eval().unwrap();
                swiglu(&x, &shift).unwrap().eval().unwrap();
                sigmoid_gate(&x, &scale).unwrap().eval().unwrap();
                geglu(&x, &shift).unwrap().eval().unwrap();
                geglu_exact(&x, &shift).unwrap().eval().unwrap();
                gelu_tanh_compiled(&x).unwrap().eval().unwrap();
            }
            let report = scope.finish();
            for (site, expected) in [
                (SITE_SCALE_SHIFT, 1u64),
                (SITE_SCALE_MODULATE, 2u64),
                (SITE_GATED_TANH, 1u64),
                (SITE_SWIGLU, 1u64),
                (SITE_SIGMOID_GATE, 1u64),
                (SITE_GEGLU, 1u64),
                (SITE_GEGLU_EXACT, 1u64),
                (SITE_GELU_TANH, 1u64),
            ] {
                for disposition in [
                    CompileDisposition::RetainedMiss,
                    CompileDisposition::RetainedHit,
                ] {
                    assert!(
                        report.counters.iter().any(|c| matches!(
                            c,
                            DiagnosticCounter::Compile {
                                site: s,
                                disposition: d,
                                count,
                            } if *s == site && *d == disposition && *count == expected
                        )),
                        "expected {expected} {disposition:?} for {site}, got {:?}",
                        report.counters
                    );
                }
            }
        }

        // 2. Disabled arm (compile_glue = false): records compiled_glue_disabled fallbacks.
        {
            set_compile_glue(false);
            let scope = diagnostics::begin_observed_request("nn-opt16-disabled", "test").unwrap();
            let _ = scale_shift(&x, &scale, &shift).unwrap();
            let _ = scale_modulate(&x, &scale, true).unwrap();
            let _ = gated_tanh(&x, &scale, &shift).unwrap();
            let _ = swiglu(&x, &shift).unwrap();
            let _ = sigmoid_gate(&x, &scale).unwrap();
            let _ = geglu(&x, &shift).unwrap();
            let _ = geglu_exact(&x, &shift).unwrap();
            let _ = gelu_tanh_compiled(&x).unwrap();
            let report = scope.finish();
            for site in [
                SITE_SCALE_SHIFT,
                SITE_SCALE_MODULATE,
                SITE_GATED_TANH,
                SITE_SWIGLU,
                SITE_SIGMOID_GATE,
                SITE_GEGLU,
                SITE_GEGLU_EXACT,
                SITE_GELU_TANH,
            ] {
                assert!(
                    report.counters.iter().any(|c| matches!(
                        c,
                        DiagnosticCounter::Fallback {
                            site: s,
                            reason: "compiled_glue_disabled",
                            count: 1,
                        } if *s == site
                    )),
                    "expected disabled fallback for {site}, got {:?}",
                    report.counters
                );
            }
            assert!(
                !report
                    .counters
                    .iter()
                    .any(|c| matches!(c, DiagnosticCounter::Compile { .. })),
                "expected zero Compile counters when compile_glue is disabled, got {:?}",
                report.counters
            );
        }

        // 3. One-shot arm (RetainedCompilation opted out): records OneShot.
        {
            let _opt_out = CapabilityOptOut::install(PipelineCapability::RetainedCompilation);
            let _glue = CompileGlueGuard::enable();
            let scope = diagnostics::begin_observed_request("nn-opt16-oneshot", "test").unwrap();
            swiglu(&x, &shift).unwrap().eval().unwrap();
            gated_tanh(&x, &scale, &shift).unwrap().eval().unwrap();
            let report = scope.finish();
            for site in [SITE_SWIGLU, SITE_GATED_TANH] {
                assert!(report.counters.iter().any(|c| matches!(
                    c,
                    DiagnosticCounter::Compile {
                        site: s,
                        disposition: CompileDisposition::OneShot,
                        count: 1,
                    } if *s == site
                )));
            }
        }

        // 4. OpMode::Composable bypasses compilation with zero compile events.
        {
            let _glue = CompileGlueGuard::enable();
            let scope = diagnostics::begin_observed_request("nn-opt16-composable", "test").unwrap();
            crate::op_mode::with_op_mode(crate::OpMode::Composable, || {
                let _ = scale_shift(&x, &scale, &shift).unwrap();
                let _ = scale_modulate(&x, &scale, true).unwrap();
                let _ = gated_tanh(&x, &scale, &shift).unwrap();
                let _ = swiglu(&x, &shift).unwrap();
                let _ = sigmoid_gate(&x, &scale).unwrap();
                let _ = geglu(&x, &shift).unwrap();
                let _ = geglu_exact(&x, &shift).unwrap();
                let _ = gelu_tanh_compiled(&x).unwrap();
            });
            let report = scope.finish();
            assert!(
                !report
                    .counters
                    .iter()
                    .any(|c| matches!(c, DiagnosticCounter::Compile { .. })),
                "OpMode::Composable must emit zero compile events, got {:?}",
                report.counters
            );
        }

        release_retained_compile_glue();
    }
}
