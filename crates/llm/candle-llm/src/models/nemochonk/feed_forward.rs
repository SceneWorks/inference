//! The routing shortcut and shared experts deliberately read different streams.
use candle_core::{Result, Tensor, D};
use candle_nn::ops::sigmoid;
use candle_quant_kernels::block_draft_kernels::top_k_ascending;
use core_llm::nemochonk::{ACTIVE_EXPERTS, ROUTED_SCALE};

use super::{bf16, fp32, mix, rms, Weights};

pub(super) struct Route {
    pub(super) logits: Tensor,
    pub(super) ids: Tensor,
    pub(super) weights: Tensor,
}

impl Route {
    pub(super) fn select(&self, samples: &Tensor) -> Result<Self> {
        Ok(Self {
            logits: super::sample_rows(&self.logits, samples)?,
            ids: super::sample_rows(&self.ids, samples)?,
            weights: super::sample_rows(&self.weights, samples)?,
        })
    }
}

pub(super) fn shortcut(w: &Weights, streams: &Tensor, path: &str) -> Result<Tensor> {
    let x = mix(
        streams,
        &w.get(&format!("{path}.shortcut_moe_reader.read_logit"))?,
    )?;
    rms(&x, &w.get(&format!("{path}.shortcut_moe_pre_norm.weight"))?)
}

pub(super) fn dense(w: &Weights, x: &Tensor, path: &str) -> Result<Tensor> {
    let up = fp32(&w.linear(x, &format!("{path}.w1"))?)?;
    let bounded = bf16(&up.affine(1. / 16., 0.)?.tanh()?.affine(16., 0.)?)?;
    w.linear(&bounded.relu()?.sqr()?, &format!("{path}.w2"))
}

fn route(w: &Weights, x: &Tensor, path: &str) -> Result<Route> {
    let gate = fp32(&w.get(&format!("{path}.gate.weight"))?)?;
    let logits = fp32(x)?.matmul(&gate.t()?)?;
    let scores = sigmoid(&logits)?;
    let rank = scores.broadcast_add(&w.get(&format!("{path}.router_biases"))?)?;

    // The shared selector breaks ties toward the smaller expert and returns
    // winners by ID. Restore stable score order over the ten selected lanes.
    // A lane's final position counts higher scores plus earlier equal scores.
    let (by_id, values) = top_k_ascending(&rank, ACTIVE_EXPERTS)?;
    let left = values.unsqueeze(2)?;
    let right = values.unsqueeze(1)?;
    let better = right.broadcast_gt(&left)?;
    let tie = right.broadcast_eq(&left)?;
    let earlier = by_id.unsqueeze(1)?.broadcast_lt(&by_id.unsqueeze(2)?)?;
    let precedes = tie.where_cond(&earlier, &better)?;
    let position = precedes
        .to_dtype(candle_core::DType::F32)?
        .sum(2)?
        .to_dtype(candle_core::DType::U32)?
        .contiguous()?;
    let ids = by_id.zeros_like()?.scatter(&position, &by_id, 1)?;
    let selected = scores.gather(&ids, 1)?;
    let normalized = selected.broadcast_div(&selected.sum_keepdim(D::Minus1)?)?;
    Ok(Route {
        logits,
        ids,
        weights: normalized.affine(ROUTED_SCALE, 0.)?,
    })
}

pub(super) fn moe(
    w: &Weights,
    path: &str,
    shortcut: &Tensor,
    normed: &Tensor,
) -> Result<(Tensor, Route)> {
    let route = route(w, shortcut, path)?;
    let latent = w.linear(shortcut, &format!("{path}.routed_expert_down_proj"))?;
    let selected = w.experts(&latent, path, &route.ids, &route.weights)?;
    let hidden = rms(
        &selected,
        &w.get(&format!("{path}.routed_expert_norm.weight"))?,
    )?;
    let routed = w.linear(&hidden, &format!("{path}.routed_expert_up_proj"))?;
    let shared = dense(w, normed, &format!("{path}.shared_experts"))?;
    Ok(((fp32(&routed)? + fp32(&shared)?)?, route))
}
