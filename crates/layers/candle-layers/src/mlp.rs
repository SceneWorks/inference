//! Shared activations and MLP blocks for Candle (`SW-6987` / `BACK-4`).
//!
//! Matching API to `mlx_layers::mlp`:
//! - Activations: [`silu`], [`gelu_tanh`], [`gelu_exact`], [`gelu_quick`], [`swiglu`], [`geglu`],
//!   [`geglu_exact`], [`soft_cap`], [`apply_activation`].
//! - Blocks: [`SwiGluMlp`], [`FeedForward`], [`GatedMlp`].

use candle_core::{Result, Tensor};
pub use gen_core::layer_kit::ActivationKind;

use crate::adapt::AdaptLinear;

/// SiLU / swish activation: `x · sigmoid(x)`.
#[inline]
pub fn silu(x: &Tensor) -> Result<Tensor> {
    candle_nn::ops::silu(x)
}

/// GELU tanh approximation (`gelu_pytorch_tanh`).
#[inline]
pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    x.gelu()
}

/// Exact (erf) GELU (`nn.GELU()` default).
#[inline]
pub fn gelu_exact(x: &Tensor) -> Result<Tensor> {
    x.gelu_erf()
}

/// Fast-approx GELU ("quick_gelu"): `x · sigmoid(1.702 · x)`.
#[inline]
pub fn gelu_quick(x: &Tensor) -> Result<Tensor> {
    let scaled = x.affine(1.702, 0.0)?;
    x.mul(&candle_nn::ops::sigmoid(&scaled)?)
}

/// SwiGLU elementwise gate: `silu(gate) · up`.
///
/// On CUDA builds with the fused decode path enabled (`crate::fused`), runs the single fused
/// NVRTC kernel (`candle_quant_kernels::fused_decode::swiglu`), falling back to `silu * up`
/// otherwise.
pub fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if crate::op_mode::any_composable(&[gate, up]) {
        crate::fused::note_reference(crate::fused::REASON_COMPOSABLE);
        return silu(gate)?.broadcast_mul(up);
    }
    #[cfg(feature = "cuda")]
    if crate::fused::try_fused() {
        if let Some(out) =
            crate::fused::outcome(candle_quant_kernels::fused_decode::swiglu(gate, up))
        {
            return out.map_err(|e| candle_core::Error::Msg(e.to_string()));
        }
    }
    #[cfg(not(feature = "cuda"))]
    crate::fused::note_not_attempted();
    silu(gate)?.broadcast_mul(up)
}

/// GeGLU elementwise gate (tanh-GELU): `gelu_tanh(gate) · up`.
#[inline]
pub fn geglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gelu_tanh(gate)?.broadcast_mul(up)
}

/// GeGLU elementwise gate (exact erf-GELU): `gelu_exact(gate) · up`.
#[inline]
pub fn geglu_exact(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gelu_exact(gate)?.broadcast_mul(up)
}

/// Logit soft-cap `cap · tanh(x / cap)` (Gemma-2 / Gemma-4).
#[inline]
pub fn soft_cap(x: &Tensor, cap: f32) -> Result<Tensor> {
    let c = cap as f64;
    x.affine(1.0 / c, 0.0)?.tanh()?.affine(c, 0.0)
}

/// Dispatch an activation function by [`ActivationKind`].
#[inline]
pub fn apply_activation(x: &Tensor, kind: ActivationKind) -> Result<Tensor> {
    match kind {
        ActivationKind::Silu => silu(x),
        ActivationKind::GeluTanh => gelu_tanh(x),
        ActivationKind::GeluExact => gelu_exact(x),
        ActivationKind::GeluQuick => gelu_quick(x),
    }
}

/// SwiGLU feed-forward `down(silu(gate(x)) · up(x))` over three [`AdaptLinear`]s.
#[derive(Clone, Debug)]
pub struct SwiGluMlp {
    gate: AdaptLinear,
    up: AdaptLinear,
    down: AdaptLinear,
}

impl SwiGluMlp {
    pub fn new(gate: AdaptLinear, up: AdaptLinear, down: AdaptLinear) -> Self {
        Self { gate, up, down }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = swiglu(&self.gate.forward(x)?, &self.up.forward(x)?)?;
        self.down.forward(&gated)
    }

    pub fn forward_upcast(&self, x: &Tensor) -> Result<Tensor> {
        let gated = swiglu(&self.gate.forward_upcast(x)?, &self.up.forward_upcast(x)?)?;
        self.down.forward_upcast(&gated)
    }

    pub fn projections(&self) -> [&AdaptLinear; 3] {
        [&self.gate, &self.up, &self.down]
    }

    pub fn projections_mut(&mut self) -> [&mut AdaptLinear; 3] {
        [&mut self.gate, &mut self.up, &mut self.down]
    }
}

/// Two-projection feed-forward MLP: `linear2(activation(linear1(x)))`.
#[derive(Clone, Debug)]
pub struct FeedForward {
    linear1: AdaptLinear,
    linear2: AdaptLinear,
    activation: ActivationKind,
}

impl FeedForward {
    pub fn new(linear1: AdaptLinear, linear2: AdaptLinear, activation: ActivationKind) -> Self {
        Self {
            linear1,
            linear2,
            activation,
        }
    }

    pub fn activation(&self) -> ActivationKind {
        self.activation
    }

    pub fn linear1(&self) -> &AdaptLinear {
        &self.linear1
    }

    pub fn linear2(&self) -> &AdaptLinear {
        &self.linear2
    }

    pub fn linear1_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear1
    }

    pub fn linear2_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear2
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = apply_activation(&self.linear1.forward(x)?, self.activation)?;
        self.linear2.forward(&h)
    }

    pub fn forward_upcast(&self, x: &Tensor) -> Result<Tensor> {
        let h = apply_activation(&self.linear1.forward_upcast(x)?, self.activation)?;
        self.linear2.forward_upcast(&h)
    }
}

/// Generalized gated MLP: `down(activation(gate(x)) · up(x))` supporting SiLU (SwiGLU),
/// tanh-GELU (GeGLU), exact GELU, and quick GELU.
#[derive(Clone, Debug)]
pub struct GatedMlp {
    gate: AdaptLinear,
    up: AdaptLinear,
    down: AdaptLinear,
    activation: ActivationKind,
}

impl GatedMlp {
    pub fn new(
        gate: AdaptLinear,
        up: AdaptLinear,
        down: AdaptLinear,
        activation: ActivationKind,
    ) -> Self {
        Self {
            gate,
            up,
            down,
            activation,
        }
    }

    pub fn swiglu(gate: AdaptLinear, up: AdaptLinear, down: AdaptLinear) -> Self {
        Self::new(gate, up, down, ActivationKind::Silu)
    }

    pub fn geglu(gate: AdaptLinear, up: AdaptLinear, down: AdaptLinear) -> Self {
        Self::new(gate, up, down, ActivationKind::GeluTanh)
    }

    pub fn geglu_exact(gate: AdaptLinear, up: AdaptLinear, down: AdaptLinear) -> Self {
        Self::new(gate, up, down, ActivationKind::GeluExact)
    }

    pub fn activation(&self) -> ActivationKind {
        self.activation
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = apply_activation(&self.gate.forward(x)?, self.activation)?;
        let u = self.up.forward(x)?;
        self.down.forward(&g.broadcast_mul(&u)?)
    }

    pub fn forward_upcast(&self, x: &Tensor) -> Result<Tensor> {
        let g = apply_activation(&self.gate.forward_upcast(x)?, self.activation)?;
        let u = self.up.forward_upcast(x)?;
        self.down.forward_upcast(&g.broadcast_mul(&u)?)
    }

    pub fn projections(&self) -> [&AdaptLinear; 3] {
        [&self.gate, &self.up, &self.down]
    }

    pub fn projections_mut(&mut self) -> [&mut AdaptLinear; 3] {
        [&mut self.gate, &mut self.up, &mut self.down]
    }
}
