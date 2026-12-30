//! A token expands to three ordered rank-one corrections per head. Only
//! the first step applies decay and only the last step contributes an output.
use candle_core::{DType, Result, Tensor, D};
use candle_nn::ops::{sigmoid, silu};
use candle_quant_kernels::{gated_delta_step, GatedDeltaRing, GatedDeltaState};
use core_llm::nemochonk::{
    CONV_KERNEL_SIZE, GDP_HEADS as HEADS, GDP_KEY_DIM as KEY, GDP_VALUE_DIM as VALUE,
    HOUSEHOLDER_STEPS as STEPS,
};

use super::{bf16, fp32, rms, Weights};

#[derive(Clone)]
pub(super) struct Recurrence {
    // Keep the unfiltered projection history, not previous SiLU outputs.
    tails: [Tensor; 3],
    matrix: Tensor,
}

impl Recurrence {
    pub(super) fn resident_bytes(&self) -> u64 {
        self.tails.iter().map(super::tensor_bytes).sum::<u64>() + super::tensor_bytes(&self.matrix)
    }
}

/// A depthwise causal FIR. The shared GDN preparation rounds the sum to
/// BF16 before the nonlinearity. This checkpoint rounds after FP32 SiLU.
fn convolve(x: &Tensor, kernel: &Tensor, tail: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
    let n = x.dim(0)?;
    let history = CONV_KERNEL_SIZE - 1;
    let joined = match tail {
        Some(previous) => Tensor::cat(&[previous, x], 0)?,
        None => x.pad_with_zeros(0, history, 0)?,
    };
    let input = fp32(&joined)?;
    let next = joined.narrow(0, n, history)?.force_contiguous()?;
    let taps = fp32(kernel)?.t()?.contiguous()?;
    let term = |offset| {
        input
            .narrow(0, offset, n)?
            .broadcast_mul(&taps.narrow(0, offset, 1)?)
    };
    let mut y = term(0)?;
    for offset in 1..CONV_KERNEL_SIZE {
        y = (y + term(offset)?)?;
    }
    Ok((bf16(&silu(&y)?)?, next))
}

fn normalized(x: Tensor) -> Result<Tensor> {
    let x = fp32(&x)?;
    let denominator = x.sqr()?.sum_keepdim(D::Minus1)?.affine(1., 1e-6)?.sqrt()?;
    x.broadcast_div(&denominator)
}

fn scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: &Tensor,
    beta: &Tensor,
    previous: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let n = query.dim(0)?;
    let shape = (1, n * STEPS, HEADS, KEY);
    let q = normalized(query.reshape((n, HEADS, KEY))?)?
        .affine((KEY as f64).sqrt().recip(), 0.)?
        .unsqueeze(1)?
        .broadcast_as((n, STEPS, HEADS, KEY))?
        .contiguous()?
        .reshape(shape)?;
    let k = normalized(key.reshape((n, HEADS, STEPS, KEY))?)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(shape)?;
    let v = fp32(&value)?
        .reshape((n, HEADS, STEPS, VALUE))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((1, n * STEPS, HEADS, VALUE))?;
    let rate = sigmoid(&fp32(beta)?)?
        .reshape((n, HEADS, STEPS))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((1, n * STEPS, HEADS))?;
    let ones = Tensor::ones((n, STEPS - 1, HEADS), DType::F32, query.device())?;
    let g = Tensor::cat(&[decay.unsqueeze(1)?, ones], 1)?.reshape((1, n * STEPS, HEADS))?;

    // One final-state slot per layer. The serving kernel keeps each state
    // row live in registers, avoiding a state tensor per expanded step.
    let ring = Tensor::zeros((1, 1, HEADS, VALUE, KEY), DType::F32, query.device())?;
    let write = Tensor::zeros(n * STEPS, DType::U32, query.device())?;
    let initial = previous.map_or(GatedDeltaState::Zero, GatedDeltaState::Tensor);
    let y = gated_delta_step(
        &q,
        &k,
        &v,
        &g,
        &rate,
        initial,
        GatedDeltaRing {
            ssm: &ring,
            write: &write,
            first_write: n * STEPS - 1,
        },
    )?;
    let selected = y
        .reshape((n, STEPS, HEADS, VALUE))?
        .narrow(1, STEPS - 1, 1)?
        .squeeze(1)?;
    Ok((bf16(&selected)?, ring.squeeze(0)?))
}

pub(super) fn forward(
    w: &Weights,
    x: &Tensor,
    path: &str,
    previous: Option<&Recurrence>,
) -> Result<(Tensor, Recurrence)> {
    let project = |name: &str| w.linear(x, &format!("{path}.{name}"));
    let filter = |channel: &str, index: usize| {
        let input = project(&format!("w{channel}"))?;
        let kernel = w.get(&format!("{path}.{channel}_conv1d.weight"))?;
        convolve(&input, &kernel, previous.map(|state| &state.tails[index]))
    };
    let (q, q_tail) = filter("q", 0)?;
    let (k, k_tail) = filter("k", 1)?;
    let (v, v_tail) = filter("v", 2)?;
    let g = crate::primitives::compute_g(
        &fp32(&project("w_decay")?)?,
        &w.get(&format!("{path}.decay.A_log"))?,
        &w.get(&format!("{path}.decay.dt_bias"))?,
    )
    .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
    let (raw, matrix) = scan(
        q,
        k,
        v,
        &g,
        &project("w_beta")?,
        previous.map(|s| &s.matrix),
    )?;
    let gate = silu(&fp32(&project("wo_gate")?)?.reshape(raw.shape())?)?;
    let gated = (fp32(&raw)? * gate)?;
    let scale = w
        .get(&format!("{path}.o_norm.weight"))?
        .reshape((HEADS, VALUE))?;
    let output = rms(&gated, &scale)?.flatten_from(1)?;
    let state = Recurrence {
        tails: [q_tail, k_tail, v_tail],
        matrix,
    };
    Ok((w.linear(&output, &format!("{path}.wo"))?, state))
}
