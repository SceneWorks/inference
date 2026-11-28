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
    compiled_gelu_exact, compiled_gelu_quick, retained_compilation_requested,
    with_retained_compile_glue, SITE_GELU_EXACT, SITE_GELU_QUICK,
};
use crate::{
    exact_epilogues_enabled, record_compile_event, record_exact_epilogue_applied,
    record_exact_epilogue_fallback, scalar_1d, CompileDisposition, Result,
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

/// SwiGLU elementwise gate: `silu(gate) · up`.
pub fn swiglu(gate: &Array, up: &Array) -> Result<Array> {
    Ok(multiply(&silu(gate)?, up)?)
}

/// GeGLU elementwise gate (tanh-GELU): `gelu_tanh(gate) · up`.
pub fn geglu(gate: &Array, up: &Array) -> Result<Array> {
    Ok(multiply(&gelu_tanh(gate)?, up)?)
}

/// GeGLU elementwise gate (exact erf-GELU): `gelu_exact(gate) · up`.
pub fn geglu_exact(gate: &Array, up: &Array) -> Result<Array> {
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
        let h = apply_activation(&self.linear1.forward(x)?, self.activation)?;
        self.linear2.forward(&h)
    }

    pub fn forward_upcast(&self, x: &Array) -> Result<Array> {
        let h = apply_activation(&self.linear1.forward_upcast(x)?, self.activation)?;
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
        let g = apply_activation(&self.gate.forward(x)?, self.activation)?;
        let u = self.up.forward(x)?;
        self.down.forward(&multiply(&g, &u)?)
    }

    pub fn forward_upcast(&self, x: &Array) -> Result<Array> {
        let g = apply_activation(&self.gate.forward_upcast(x)?, self.activation)?;
        let u = self.up.forward_upcast(x)?;
        self.down.forward_upcast(&multiply(&g, &u)?)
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
