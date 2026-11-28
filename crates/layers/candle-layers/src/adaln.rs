//! Shared AdaLN modulation primitives and layer blocks for Candle (`SW-6987` / `BACK-4`).
//!
//! Backed directly by `candle_quant_kernels::adaln` and `candle_quant_kernels::adaln_chain`
//! (fused CUDA kernels with bit-identical composable reference fallback), while exposing the same
//! Layer Kit II surface as `mlx_layers::adaln`: [`modulate`], [`modulate_eager`],
//! [`scale_shift`], [`gated`], [`Modulation`], [`AdaLayerNormZero`], [`AdaLayerNormContinuous`],
//! and [`AdaLayerNormSingle`].

use candle_core::{DType, Result, Tensor, D};
pub use candle_quant_kernels::adaln::{
    adaln_block_dim, adaln_norm_reference, adaln_reference, adaln_scale_only_reference,
    check_adaln, modulate, modulate_with, plan_adaln, AdaLn, AdaLnPlan, AdaLnRefusal, AdaNorm,
    OperandMeta, ParamKind, ScaleForm, ADALN_MAX_ELEMS, ADALN_PATH, ADALN_SRC,
};
pub use candle_quant_kernels::adaln_chain::{
    adaln_chain_norm_reference, adaln_chain_reference, adaln_chain_scale_only_reference,
    chain_block_dim, check_adaln_chain, plan_adaln_chain, AdaLnChain, ChainNorm, ChainPlan,
    ChainPrecision, ADALN_CHAIN_SRC,
};

use crate::adapt::AdaptLinear;
use crate::mlp::silu;

fn adaln_norm_composable(x: &Tensor, spec: &AdaLn<'_>) -> Result<Tensor> {
    if spec.norm == AdaNorm::Rms && spec.bias.is_some() {
        candle_core::bail!("adaln: a bias is a LayerNorm parameter, not an RMSNorm one");
    }
    let dtype = x.dtype();
    let xc = if spec.norm_in_f32 {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    }
    .contiguous()?;
    let n = xc.dim(D::Minus1)?;
    let weight = match spec.weight {
        Some(w) => w.clone(),
        None => Tensor::ones(n, xc.dtype(), xc.device())?,
    };
    let normed = match spec.norm {
        AdaNorm::Rms => candle_nn::ops::rms_norm_slow(&xc, &weight, spec.eps)?,
        AdaNorm::Layer => {
            let bias = match spec.bias {
                Some(b) => b.clone(),
                None => Tensor::zeros(n, xc.dtype(), xc.device())?,
            };
            candle_nn::ops::layer_norm_slow(&xc, &weight, &bias, spec.eps)?
        }
    };
    normed.to_dtype(dtype)
}

/// `norm(x) · (1 + scale) + shift` (per `spec`): dispatches the fused CUDA AdaLN kernel in
/// [`crate::op_mode::OpMode::Fused`] and differentiable composable ops in
/// [`crate::op_mode::OpMode::Composable`] (or when any operand is gradient-tracked).
pub fn adaln(x: &Tensor, spec: &AdaLn<'_>, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    if crate::op_mode::is_composable_mode() {
        return modulate_with(
            &adaln_norm_composable(x, spec)?,
            scale,
            shift,
            spec.scale_form,
        );
    }
    candle_quant_kernels::adaln::adaln(x, spec, scale, shift)
}

/// [`adaln`] for RMSNorm with an optional weight, `(1 + scale)`, norm in `x`'s dtype.
pub fn rms_adaln(
    x: &Tensor,
    weight: Option<&Tensor>,
    eps: f64,
    scale: &Tensor,
    shift: &Tensor,
) -> Result<Tensor> {
    let spec = AdaLn {
        weight,
        ..AdaLn::rms(eps)
    };
    adaln(x, &spec, scale, shift)
}

/// [`adaln`] for LayerNorm with an optional weight and bias, `(1 + scale)`, norm in `x`'s dtype.
pub fn layer_adaln(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
    scale: &Tensor,
    shift: &Tensor,
) -> Result<Tensor> {
    let spec = AdaLn {
        weight,
        bias,
        ..AdaLn::layer(eps)
    };
    adaln(x, &spec, scale, shift)
}

/// Scale-only AdaLN `norm(x) · (1 + scale)` (or `· scale`) with no shift, honoring
/// [`crate::op_mode::OpMode`].
pub fn adaln_scale_only(x: &Tensor, spec: &AdaLn<'_>, scale: &Tensor) -> Result<Tensor> {
    if crate::op_mode::is_composable_mode() {
        let normed = adaln_norm_composable(x, spec)?;
        return match spec.scale_form {
            ScaleForm::OnePlus => normed.broadcast_mul(&(scale + 1.0)?),
            ScaleForm::Direct => normed.broadcast_mul(scale),
        };
    }
    candle_quant_kernels::adaln::adaln_scale_only(x, spec, scale)
}

/// `norm(x) · (1 + scale) + shift` over the composable chain `spec`, bypassing fused CUDA
/// execution in [`crate::op_mode::OpMode::Composable`].
pub fn adaln_chain(
    x: &Tensor,
    spec: &AdaLnChain<'_>,
    scale: &Tensor,
    shift: &Tensor,
) -> Result<Tensor> {
    if crate::op_mode::is_composable_mode() {
        return adaln_chain_reference(x, spec, scale, shift);
    }
    candle_quant_kernels::adaln_chain::adaln_chain(x, spec, scale, shift)
}

/// [`adaln_chain`] without a shift, bypassing fused CUDA execution in
/// [`crate::op_mode::OpMode::Composable`].
pub fn adaln_chain_scale_only(x: &Tensor, spec: &AdaLnChain<'_>, scale: &Tensor) -> Result<Tensor> {
    if crate::op_mode::is_composable_mode() {
        return adaln_chain_scale_only_reference(x, spec, scale);
    }
    candle_quant_kernels::adaln_chain::adaln_chain_scale_only(x, spec, scale)
}

/// Composable eager adaLN affine `norm · (1 + scale) + shift` (identical to [`modulate`], matching
/// `mlx_layers::adaln::modulate_eager` for cross-backend API symmetry).
#[inline]
pub fn modulate_eager(norm: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    modulate(norm, scale, shift)
}

/// Composable adaLN-single affine `x · scale + shift` (direct scale, no `1 +`).
#[inline]
pub fn scale_shift(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    modulate_with(x, scale, shift, ScaleForm::Direct)
}

/// Gated residual `x + gate · y` (`gate` broadcastable against `y`).
#[inline]
pub fn gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    x.broadcast_add(&y.broadcast_mul(gate)?)
}

/// Conditioning-vector modulation projection: `chunk(linear(silu(emb)), chunks, -1)`.
#[derive(Clone, Debug)]
pub struct Modulation {
    linear: AdaptLinear,
    chunks: usize,
}

impl Modulation {
    pub fn new(linear: AdaptLinear, chunks: usize) -> Self {
        Self { linear, chunks }
    }

    pub fn chunks(&self) -> usize {
        self.chunks
    }

    pub fn linear(&self) -> &AdaptLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear
    }

    pub fn forward(&self, emb: &Tensor) -> Result<Vec<Tensor>> {
        if self.chunks == 0 {
            candle_core::bail!("Modulation: chunks must be >= 1");
        }
        let proj = self.linear.forward(&silu(emb)?)?;
        let last = proj.rank() - 1;
        proj.chunk(self.chunks, last)
    }
}

/// AdaLayerNorm-Zero (`FLUX` / `SD3` / `Anima` DiT block conditioning), backed by fused
/// [`layer_adaln`] on CUDA and its bit-identical composable reference elsewhere.
#[derive(Clone, Debug)]
pub struct AdaLayerNormZero {
    linear: AdaptLinear,
    eps: f64,
}

impl AdaLayerNormZero {
    pub fn new(linear: AdaptLinear, eps: f64) -> Self {
        Self { linear, eps }
    }

    pub fn linear(&self) -> &AdaptLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear
    }

    /// Double-stream 6-parameter form: returns `(normed_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`.
    pub fn forward_six(
        &self,
        hidden: &Tensor,
        emb: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let p = self.linear.forward(&silu(emb)?)?.chunk(6, 1)?;
        let modulated = layer_adaln(
            hidden,
            None,
            None,
            self.eps,
            &p[1].unsqueeze(1)?,
            &p[0].unsqueeze(1)?,
        )?;
        Ok((
            modulated,
            p[2].clone(),
            p[3].clone(),
            p[4].clone(),
            p[5].clone(),
        ))
    }

    /// Single-stream 3-parameter form: returns `(normed, gate)`.
    pub fn forward_three(&self, hidden: &Tensor, emb: &Tensor) -> Result<(Tensor, Tensor)> {
        let p = self.linear.forward(&silu(emb)?)?.chunk(3, 1)?;
        let modulated = layer_adaln(
            hidden,
            None,
            None,
            self.eps,
            &p[1].unsqueeze(1)?,
            &p[0].unsqueeze(1)?,
        )?;
        Ok((modulated, p[2].clone()))
    }
}

/// AdaLayerNorm-Continuous (output head norm: `FLUX` / `SD3` / `Qwen-Image` / `Lens`), backed by
/// fused [`layer_adaln`].
#[derive(Clone, Debug)]
pub struct AdaLayerNormContinuous {
    linear: AdaptLinear,
    eps: f64,
    scale_first: bool,
}

impl AdaLayerNormContinuous {
    pub fn new(linear: AdaptLinear, eps: f64) -> Self {
        Self {
            linear,
            eps,
            scale_first: true,
        }
    }

    pub fn with_scale_first(mut self, scale_first: bool) -> Self {
        self.scale_first = scale_first;
        self
    }

    pub fn linear(&self) -> &AdaptLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear
    }

    pub fn forward(&self, x: &Tensor, emb: &Tensor) -> Result<Tensor> {
        let p = self.linear.forward(&silu(emb)?)?.chunk(2, 1)?;
        let (scale, shift) = if self.scale_first {
            (&p[0], &p[1])
        } else {
            (&p[1], &p[0])
        };
        layer_adaln(
            x,
            None,
            None,
            self.eps,
            &scale.unsqueeze(1)?,
            &shift.unsqueeze(1)?,
        )
    }
}

/// AdaLayerNorm-Single (`PixArt` / `LTX` shared block-table modulation projection):
/// projects `embedded` through `linear(silu(embedded)) → [N, num_params * dim]`.
#[derive(Clone, Debug)]
pub struct AdaLayerNormSingle {
    linear: AdaptLinear,
    num_params: usize,
}

impl AdaLayerNormSingle {
    pub fn new(linear: AdaptLinear, num_params: usize) -> Self {
        Self { linear, num_params }
    }

    pub fn num_params(&self) -> usize {
        self.num_params
    }

    pub fn linear(&self) -> &AdaptLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear
    }

    pub fn forward(&self, embedded: &Tensor) -> Result<Tensor> {
        self.linear.forward(&silu(embedded)?)
    }

    pub fn forward_chunks(&self, embedded: &Tensor) -> Result<Vec<Tensor>> {
        if self.num_params == 0 {
            candle_core::bail!("AdaLayerNormSingle: num_params must be >= 1");
        }
        let flat = self.forward(embedded)?;
        let last = flat.rank() - 1;
        flat.chunk(self.num_params, last)
    }
}
