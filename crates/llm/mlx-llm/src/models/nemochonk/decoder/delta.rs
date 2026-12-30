//! Three Householder innovations per token. The MLX gated-delta kernel already
//! implements the exact per-row FP32 recurrence. Expand time (not heads) and
//! apply decay only on the first step of each token.

use super::{cache::Recurrent, Block};
use crate::primitives::gated_delta::{
    causal_depthwise_conv, compute_g, gated_delta_chunked, gated_delta_kernel,
};
use crate::Result;
use core_llm::nemochonk::{
    CONV_KERNEL_SIZE, GDP_HEADS, GDP_KEY_DIM, GDP_VALUE_DIM, HOUSEHOLDER_STEPS,
};
use mlx_rs::nn::silu;
use mlx_rs::ops::{add, multiply, rsqrt, sigmoid, stack_axis, sum_axis, zeros_dtype};
use mlx_rs::{Array, Dtype};

const HEADS: i32 = GDP_HEADS as i32;
const K: i32 = GDP_KEY_DIM as i32;
const V: i32 = GDP_VALUE_DIM as i32;
const STEPS: i32 = HOUSEHOLDER_STEPS as i32;

fn l2(x: &Array) -> Result<Array> {
    let f = x.as_dtype(Dtype::Float32)?;
    let sum = sum_axis(multiply(&f, &f)?, -1, true)?;
    let scale = rsqrt(add(sum, Array::from_f32(1e-6))?)?;
    Ok(multiply(f, scale)?)
}

// The publisher stores each head's three innovations contiguously. The
// recurrence updates all heads at once per innovation, then advances time.
fn expand_steps(x: &Array, tokens: i32, width: i32) -> Result<Array> {
    Ok(x.reshape(&[tokens, HEADS, STEPS, width])?
        .swap_axes(1, 2)?
        .reshape(&[1, tokens * STEPS, HEADS, width])?)
}

impl Block<'_> {
    fn fir(&self, x: &Array, name: &str, prior: Option<&Array>) -> Result<(Array, Array)> {
        let projected = self
            .linear(&format!("w{name}"), x)?
            .expand_dims(0)?
            .as_dtype(Dtype::Float32)?;
        let weight = self
            .get(&format!("{name}_conv1d.weight"))?
            .as_dtype(Dtype::Float32)?;
        let empty;
        let tail = if let Some(tail) = prior {
            tail
        } else {
            empty = zeros_dtype(
                &[1, CONV_KERNEL_SIZE as i32 - 1, projected.shape()[2]],
                Dtype::Float32,
            )?;
            &empty
        };
        // Both accumulation and SiLU precede the publisher's single BF16 round.
        let (mixed, next) = causal_depthwise_conv(&projected, &weight, tail)?;
        Ok((mixed.as_dtype(Dtype::Bfloat16)?, next))
    }

    pub(super) fn gdp(&self, x: &Array, slot: &mut Option<Recurrent>) -> Result<Array> {
        let t = x.shape()[0];
        let previous = slot.as_ref();
        let (q, qt) = self.fir(x, "q", previous.map(|p| &p.q))?;
        let (k, kt) = self.fir(x, "k", previous.map(|p| &p.k))?;
        let (v, vt) = self.fir(x, "v", previous.map(|p| &p.v))?;
        let query = l2(&q.reshape(&[t, HEADS, K])?)?;
        let scaled = multiply(&query, Array::from_f32(1. / (K as f32).sqrt()))?;
        let keys = l2(&expand_steps(&k, t, K)?)?;
        let values = expand_steps(&v, t, V)?.as_dtype(Dtype::Float32)?;
        let beta = self.linear("w_beta", x)?.as_dtype(Dtype::Float32)?;
        let rate = sigmoid(&expand_steps(&beta, t, 1)?.reshape(&[1, t * STEPS, HEADS])?)?;
        let decay = compute_g(
            &self.linear("w_decay", x)?.as_dtype(Dtype::Float32)?,
            self.get("decay.A_log")?,
            self.get("decay.dt_bias")?,
        )?;
        let unit = Array::ones::<f32>(&[t, HEADS])?;
        let gates = stack_axis(&[&decay, &unit, &unit], 1)?.reshape(&[1, t * STEPS, HEADS])?;
        let queries =
            stack_axis(&[&scaled, &scaled, &scaled], 1)?.reshape(&[1, t * STEPS, HEADS, K])?;
        // In prefill the reference solves a causal block of innovations
        // together. Keep the same FP32 factorization across the three steps
        // of adjacent tokens. Decode reuses the terminal [B,H,V,K] matrix.
        let scan = if t > 1 {
            gated_delta_chunked
        } else {
            gated_delta_kernel
        };
        let (read, state) = scan(
            &queries,
            &keys,
            &values,
            &gates,
            &rate,
            previous.map(|p| &p.state),
        )?;
        let rows = Array::arange::<_, i32>(STEPS - 1, t * STEPS, STEPS)?;
        let y = read
            .take_axis(rows, 1)?
            .reshape(&[t, HEADS, V])?
            .as_dtype(Dtype::Bfloat16)?;
        let gate = self
            .linear("wo_gate", x)?
            .reshape(&[t, HEADS, V])?
            .as_dtype(Dtype::Float32)?;
        let gated = multiply(y.as_dtype(Dtype::Float32)?, silu(&gate)?)?;
        let scale = self.get("o_norm.weight")?.reshape(&[HEADS, V])?;
        let o = super::norm(&gated, &scale)?.reshape(&[t, HEADS * V])?;
        let out = self.linear("wo", &o)?;
        *slot = Some(Recurrent {
            q: qt,
            k: kt,
            v: vt,
            state,
        });
        Ok(out)
    }
}
