//! Shared activations and MLP blocks for MLX (`SW-6987` / `BACK-4`).
//!
//! Matching API to `candle_layers::mlp`:
//! - Activations: [`silu`], [`gelu_tanh`], [`gelu_exact`], [`gelu_quick`], [`swiglu`], [`geglu`],
//!   [`geglu_exact`], [`soft_cap`], [`apply_activation`].
//! - Blocks: [`SwiGluMlp`], [`FeedForward`], [`GatedMlp`].

pub use gen_core::layer_kit::ActivationKind;
use mlx_rs::error::Exception;
use mlx_rs::fast::{gelu_tanh_exact, silu_exact};
use mlx_rs::ops::{add, divide, erf, multiply, power, sigmoid, tanh};
use mlx_rs::transforms::compile::compile;
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::exec_policy::{
    compile_glue, compiled_geglu, compiled_geglu_exact, compiled_gelu_exact, compiled_gelu_quick,
    compiled_gelu_tanh, compiled_sigmoid_gate, compiled_swiglu, retained_compilation_requested,
    with_retained_compile_glue, SITE_GEGLU, SITE_GEGLU_EXACT, SITE_GELU_EXACT, SITE_GELU_QUICK,
    SITE_GELU_TANH, SITE_SIGMOID_GATE, SITE_SWIGLU,
};
use crate::{
    exact_epilogues_enabled, record_compile_event, record_exact_epilogue_applied,
    record_exact_epilogue_fallback, record_fallback_event, scalar_1d, CompileDisposition, Result,
};

const EXACT_SILU: &str = "silu";
const EXACT_GELU_TANH: &str = "gelu_tanh";

/// Provider compiled-glue body: the tanh-GELU FFN activation, op-for-op the eager tail of
/// [`gelu_tanh`] (dtype-preserving, f64-host `√(2/π)`, integer-exponent `x³`).
pub fn gelu_tanh_ffn_impl(x: &Array) -> std::result::Result<Array, Exception> {
    let dt = x.dtype();
    let s = |v: f32| -> std::result::Result<Array, Exception> { scalar_1d(v).as_dtype(dt) };
    let c = (2.0_f64 / std::f64::consts::PI).sqrt() as f32;
    let x3 = power(x, Array::from_int(3))?;
    let inner = multiply(&add(x, &multiply(&x3, &s(0.044_715)?)?)?, &s(c)?)?;
    let gate = add(&tanh(&inner)?, &s(1.0)?)?;
    multiply(&multiply(x, &s(0.5)?)?, &gate)
}

pub(crate) fn gelu_exact_impl(x: &Array) -> std::result::Result<Array, Exception> {
    let dt = x.dtype();
    let inv_sqrt2 = scalar_1d(std::f64::consts::SQRT_2 as f32).as_dtype(dt)?;
    let one = scalar_1d(1.0).as_dtype(dt)?;
    let two = scalar_1d(2.0).as_dtype(dt)?;
    let inner = erf(&divide(x, &inv_sqrt2)?)?;
    let gate = add(&one, &inner)?;
    divide(&multiply(x, &gate)?, &two)
}

pub(crate) fn gelu_quick_impl(x: &Array) -> std::result::Result<Array, Exception> {
    let c = scalar_1d(1.702).as_dtype(x.dtype())?;
    multiply(x, &sigmoid(&multiply(x, &c)?)?)
}

/// Provider compiled-glue body: SwiGLU elementwise gate `(gate · sigmoid(gate)) · up`.
pub fn swiglu_impl((gate, up): (&Array, &Array)) -> std::result::Result<Array, Exception> {
    multiply(&multiply(gate, &sigmoid(gate)?)?, up)
}

/// Provider compiled-glue body: sigmoid-gated output `x · sigmoid(gate)`.
pub fn sigmoid_gate_impl((x, gate): (&Array, &Array)) -> std::result::Result<Array, Exception> {
    multiply(x, &sigmoid(gate)?)
}

/// Provider compiled-glue body: GeGLU elementwise gate `gelu_tanh(gate) · up`.
pub fn geglu_impl((gate, up): (&Array, &Array)) -> std::result::Result<Array, Exception> {
    multiply(&gelu_tanh_ffn_impl(gate)?, up)
}

/// Provider compiled-glue body: exact erf-GeGLU elementwise gate `gelu_exact(gate) · up`.
pub fn geglu_exact_impl((gate, up): (&Array, &Array)) -> std::result::Result<Array, Exception> {
    multiply(&gelu_exact_impl(gate)?, up)
}

/// SiLU / swish activation: `x · sigmoid(x)` (with P3 exact epilogue when enabled).
pub fn silu(x: &Array) -> Result<Array> {
    if exact_epilogues_enabled() {
        match silu_exact(x) {
            Ok(y) => {
                record_exact_epilogue_applied(EXACT_SILU);
                return Ok(y);
            }
            Err(_) => record_exact_epilogue_fallback(EXACT_SILU),
        }
    }
    Ok(multiply(x, &sigmoid(x)?)?)
}

/// GELU tanh approximation — `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` — dtype-preserving
/// and bit-exact to MLX-Python's `nn.GELU(approx="tanh")` (with P3 exact epilogue when enabled).
pub fn gelu_tanh(x: &Array) -> Result<Array> {
    if exact_epilogues_enabled() {
        match gelu_tanh_exact(x) {
            Ok(y) => {
                record_exact_epilogue_applied(EXACT_GELU_TANH);
                return Ok(y);
            }
            Err(_) => record_exact_epilogue_fallback(EXACT_GELU_TANH),
        }
    }
    Ok(gelu_tanh_ffn_impl(x)?)
}

/// `mlx_rs::nn::gelu_approximate` (`f32`-constant tanh-GELU used by LLM `ActivationRole` policy).
pub fn gelu_tanh_f32_approx(x: &Array) -> Result<Array> {
    Ok(mlx_rs::nn::gelu_approximate(x)?)
}

/// Exact GELU — `x · (1 + erf(x/√2)) / 2` — dtype-preserving and compiled via retained handle so
/// fp16 fused rounding matches MLX-Python's `@mx.compile nn.gelu`.
pub fn gelu_exact(x: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return Ok(gelu_exact_impl(x)?);
    }
    if retained_compilation_requested() {
        Ok(with_retained_compile_glue(|compiled| {
            compiled.gelu_exact.call(SITE_GELU_EXACT, x)
        })?)
    } else {
        record_compile_event(SITE_GELU_EXACT, CompileDisposition::OneShot);
        Ok(compile(compiled_gelu_exact, true)(x)?)
    }
}

/// Fast-approx GELU ("quick_gelu") — `x · sigmoid(1.702·x)` — dtype-preserving and compiled via
/// retained handle so fp16 fused rounding matches MLX-Python's `nn.gelu_fast_approx`.
pub fn gelu_quick(x: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return Ok(gelu_quick_impl(x)?);
    }
    if retained_compilation_requested() {
        Ok(with_retained_compile_glue(|compiled| {
            compiled.gelu_quick.call(SITE_GELU_QUICK, x)
        })?)
    } else {
        record_compile_event(SITE_GELU_QUICK, CompileDisposition::OneShot);
        Ok(compile(compiled_gelu_quick, true)(x)?)
    }
}

/// Tanh-GELU FFN activation routed through the shared retained `mx.compile` handle when
/// [`compile_glue`] is enabled (fusing the ~8 elementwise ops into one Metal kernel), falling back
/// cleanly to [`gelu_tanh`] in composable mode or when compile glue is disabled.
pub fn gelu_tanh_compiled(x: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return gelu_tanh(x);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.gelu_tanh.call(SITE_GELU_TANH, x)
            })?)
        } else {
            record_compile_event(SITE_GELU_TANH, CompileDisposition::OneShot);
            Ok(compile(compiled_gelu_tanh, true)(x)?)
        }
    } else {
        record_fallback_event(SITE_GELU_TANH, "compiled_glue_disabled");
        gelu_tanh(x)
    }
}

/// SwiGLU elementwise gate: `silu(gate) · up`. One fused Metal kernel when [`compile_glue`] is on;
/// falls back cleanly to eager `multiply(silu(gate), up)` when `is_composable_mode()` is active or
/// compile is disabled.
pub fn swiglu(gate: &Array, up: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return swiglu_eager(gate, up);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.swiglu.call(SITE_SWIGLU, (gate, up))
            })?)
        } else {
            record_compile_event(SITE_SWIGLU, CompileDisposition::OneShot);
            Ok(compile(compiled_swiglu, true)((gate, up))?)
        }
    } else {
        record_fallback_event(SITE_SWIGLU, "compiled_glue_disabled");
        swiglu_eager(gate, up)
    }
}

/// Eager SwiGLU elementwise gate `silu(gate) · up` (never routed through `mx.compile`).
pub fn swiglu_eager(gate: &Array, up: &Array) -> Result<Array> {
    Ok(multiply(&silu(gate)?, up)?)
}

/// Sigmoid-gated output: `x · sigmoid(gate)`. One fused Metal kernel when [`compile_glue`] is on;
/// falls back cleanly when `is_composable_mode()` is active or compile is disabled.
pub fn sigmoid_gate(x: &Array, gate: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return sigmoid_gate_eager(x, gate);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.sigmoid_gate.call(SITE_SIGMOID_GATE, (x, gate))
            })?)
        } else {
            record_compile_event(SITE_SIGMOID_GATE, CompileDisposition::OneShot);
            Ok(compile(compiled_sigmoid_gate, true)((x, gate))?)
        }
    } else {
        record_fallback_event(SITE_SIGMOID_GATE, "compiled_glue_disabled");
        sigmoid_gate_eager(x, gate)
    }
}

/// Eager sigmoid-gated output `x · sigmoid(gate)` (never routed through `mx.compile`).
pub fn sigmoid_gate_eager(x: &Array, gate: &Array) -> Result<Array> {
    Ok(sigmoid_gate_impl((x, gate))?)
}

/// GeGLU elementwise gate (tanh-GELU): `gelu_tanh(gate) · up`. One fused Metal kernel when
/// [`compile_glue`] is on; falls back cleanly in composable mode or when compile is disabled.
pub fn geglu(gate: &Array, up: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return geglu_eager(gate, up);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.geglu.call(SITE_GEGLU, (gate, up))
            })?)
        } else {
            record_compile_event(SITE_GEGLU, CompileDisposition::OneShot);
            Ok(compile(compiled_geglu, true)((gate, up))?)
        }
    } else {
        record_fallback_event(SITE_GEGLU, "compiled_glue_disabled");
        geglu_eager(gate, up)
    }
}

/// Eager GeGLU elementwise gate (tanh-GELU): `gelu_tanh(gate) · up`.
pub fn geglu_eager(gate: &Array, up: &Array) -> Result<Array> {
    Ok(multiply(&gelu_tanh(gate)?, up)?)
}

/// GeGLU elementwise gate (exact erf-GELU): `gelu_exact(gate) · up`. One fused Metal kernel when
/// [`compile_glue`] is on; falls back cleanly in composable mode or when compile is disabled.
pub fn geglu_exact(gate: &Array, up: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return geglu_exact_eager(gate, up);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.geglu_exact.call(SITE_GEGLU_EXACT, (gate, up))
            })?)
        } else {
            record_compile_event(SITE_GEGLU_EXACT, CompileDisposition::OneShot);
            Ok(compile(compiled_geglu_exact, true)((gate, up))?)
        }
    } else {
        record_fallback_event(SITE_GEGLU_EXACT, "compiled_glue_disabled");
        geglu_exact_eager(gate, up)
    }
}

/// Eager exact erf-GeGLU elementwise gate: `gelu_exact(gate) · up`.
pub fn geglu_exact_eager(gate: &Array, up: &Array) -> Result<Array> {
    Ok(multiply(&gelu_exact(gate)?, up)?)
}

/// Logit soft-cap `cap · tanh(x / cap)` (Gemma-2/Gemma-4), dtype-preserving.
pub fn soft_cap(x: &Array, cap: f32) -> Result<Array> {
    let inv = Array::from_f32(1.0 / cap).as_dtype(x.dtype())?;
    let c = Array::from_f32(cap).as_dtype(x.dtype())?;
    let capped = tanh(&multiply(x, &inv)?)?;
    Ok(multiply(&capped, &c)?)
}

/// Dispatch an activation function by [`ActivationKind`].
pub fn apply_activation(x: &Array, kind: ActivationKind) -> Result<Array> {
    match kind {
        ActivationKind::Silu => silu(x),
        ActivationKind::GeluTanh => gelu_tanh(x),
        ActivationKind::GeluExact => gelu_exact(x),
        ActivationKind::GeluQuick => gelu_quick(x),
    }
}

/// SwiGLU feed-forward `down(silu(gate(x)) · up(x))` over three [`AdaptableLinear`]s.
#[derive(Clone)]
pub struct SwiGluMlp {
    gate: AdaptableLinear,
    up: AdaptableLinear,
    down: AdaptableLinear,
}

impl SwiGluMlp {
    pub fn new(gate: AdaptableLinear, up: AdaptableLinear, down: AdaptableLinear) -> Self {
        Self { gate, up, down }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let gated = swiglu(&self.gate.forward(x)?, &self.up.forward(x)?)?;
        self.down.forward(&gated)
    }

    pub fn forward_upcast(&self, x: &Array) -> Result<Array> {
        let gated = swiglu(&self.gate.forward_upcast(x)?, &self.up.forward_upcast(x)?)?;
        self.down.forward_upcast(&gated)
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        for lin in [&mut self.gate, &mut self.up, &mut self.down] {
            lin.quantize(bits, group_size)?;
        }
        Ok(())
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for lin in [&mut self.gate, &mut self.up, &mut self.down] {
            lin.cast_weights(dtype)?;
        }
        Ok(())
    }

    pub fn projections(&self) -> [&AdaptableLinear; 3] {
        [&self.gate, &self.up, &self.down]
    }

    pub fn projections_mut(&mut self) -> [&mut AdaptableLinear; 3] {
        [&mut self.gate, &mut self.up, &mut self.down]
    }

    pub fn materialize_weights(&self) -> Result<()> {
        for lin in self.projections() {
            lin.materialize_weights()?;
        }
        Ok(())
    }
}

/// Two-projection feed-forward MLP: `linear2(activation(linear1(x)))`.
#[derive(Clone)]
pub struct FeedForward {
    linear1: AdaptableLinear,
    linear2: AdaptableLinear,
    activation: ActivationKind,
}

impl FeedForward {
    pub fn new(
        linear1: AdaptableLinear,
        linear2: AdaptableLinear,
        activation: ActivationKind,
    ) -> Self {
        Self {
            linear1,
            linear2,
            activation,
        }
    }

    pub fn activation(&self) -> ActivationKind {
        self.activation
    }

    pub fn linear1(&self) -> &AdaptableLinear {
        &self.linear1
    }

    pub fn linear2(&self) -> &AdaptableLinear {
        &self.linear2
    }

    pub fn linear1_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear1
    }

    pub fn linear2_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear2
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.linear1.forward(x)?;
        let h = match self.activation {
            ActivationKind::GeluTanh => gelu_tanh_compiled(&h)?,
            kind => apply_activation(&h, kind)?,
        };
        self.linear2.forward(&h)
    }

    pub fn forward_upcast(&self, x: &Array) -> Result<Array> {
        let h = self.linear1.forward_upcast(x)?;
        let h = match self.activation {
            ActivationKind::GeluTanh => gelu_tanh_compiled(&h)?,
            kind => apply_activation(&h, kind)?,
        };
        self.linear2.forward_upcast(&h)
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        self.linear1.quantize(bits, group_size)?;
        self.linear2.quantize(bits, group_size)
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear1.cast_weights(dtype)?;
        self.linear2.cast_weights(dtype)
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.linear1.materialize_weights()?;
        self.linear2.materialize_weights()
    }
}

/// Generalized gated MLP: `down(activation(gate(x)) · up(x))` supporting SiLU (SwiGLU),
/// tanh-GELU (GeGLU), exact GELU, and quick GELU.
#[derive(Clone)]
pub struct GatedMlp {
    gate: AdaptableLinear,
    up: AdaptableLinear,
    down: AdaptableLinear,
    activation: ActivationKind,
}

impl GatedMlp {
    pub fn new(
        gate: AdaptableLinear,
        up: AdaptableLinear,
        down: AdaptableLinear,
        activation: ActivationKind,
    ) -> Self {
        Self {
            gate,
            up,
            down,
            activation,
        }
    }

    pub fn swiglu(gate: AdaptableLinear, up: AdaptableLinear, down: AdaptableLinear) -> Self {
        Self::new(gate, up, down, ActivationKind::Silu)
    }

    pub fn geglu(gate: AdaptableLinear, up: AdaptableLinear, down: AdaptableLinear) -> Self {
        Self::new(gate, up, down, ActivationKind::GeluTanh)
    }

    pub fn geglu_exact(gate: AdaptableLinear, up: AdaptableLinear, down: AdaptableLinear) -> Self {
        Self::new(gate, up, down, ActivationKind::GeluExact)
    }

    pub fn activation(&self) -> ActivationKind {
        self.activation
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let g = self.gate.forward(x)?;
        let u = self.up.forward(x)?;
        let gated = match self.activation {
            ActivationKind::Silu => swiglu(&g, &u)?,
            ActivationKind::GeluTanh => geglu(&g, &u)?,
            ActivationKind::GeluExact => geglu_exact(&g, &u)?,
            ActivationKind::GeluQuick => multiply(&gelu_quick(&g)?, &u)?,
        };
        self.down.forward(&gated)
    }

    pub fn forward_upcast(&self, x: &Array) -> Result<Array> {
        let g = self.gate.forward_upcast(x)?;
        let u = self.up.forward_upcast(x)?;
        let gated = match self.activation {
            ActivationKind::Silu => swiglu(&g, &u)?,
            ActivationKind::GeluTanh => geglu(&g, &u)?,
            ActivationKind::GeluExact => geglu_exact(&g, &u)?,
            ActivationKind::GeluQuick => multiply(&gelu_quick(&g)?, &u)?,
        };
        self.down.forward_upcast(&gated)
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        for lin in [&mut self.gate, &mut self.up, &mut self.down] {
            lin.quantize(bits, group_size)?;
        }
        Ok(())
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for lin in [&mut self.gate, &mut self.up, &mut self.down] {
            lin.cast_weights(dtype)?;
        }
        Ok(())
    }

    pub fn projections(&self) -> [&AdaptableLinear; 3] {
        [&self.gate, &self.up, &self.down]
    }

    pub fn projections_mut(&mut self) -> [&mut AdaptableLinear; 3] {
        [&mut self.gate, &mut self.up, &mut self.down]
    }

    pub fn materialize_weights(&self) -> Result<()> {
        for lin in self.projections() {
            lin.materialize_weights()?;
        }
        Ok(())
    }
}
