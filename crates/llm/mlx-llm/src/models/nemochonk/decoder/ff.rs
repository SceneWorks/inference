//! Dense and shared paths consume the FFN reader. Only the routed path
//! sees the shortcut copied before the mixer wrote its three residuals.

use core_llm::{
    nemochonk::{ACTIVE_EXPERTS, ROUTED_SCALE},
    CancelFlag,
};
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{add, argsort_axis, divide, matmul, maximum, multiply, sigmoid, sum_axis, tanh};
use mlx_rs::{Array, Dtype};

use super::{native, norm, Block, Recorder};
use crate::Result;

pub(crate) fn activation(x: &Array) -> Result<Array> {
    let limit = Array::from_f32(16.);
    let bounded = multiply(tanh(divide(x.as_dtype(Dtype::Float32)?, &limit)?)?, &limit)?
        .as_dtype(Dtype::Bfloat16)?;
    let positive = maximum(&bounded, Array::from_f32(0.).as_dtype(Dtype::Bfloat16)?)?;
    Ok(multiply(&positive, &positive)?)
}

pub(super) struct Routing {
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub logits: Array,
    pub ids: Array,
    pub weights: Array,
}

fn route(shortcut: &Array, gate: &Array, bias: &Array) -> Result<Routing> {
    // The learned offset only affects membership. Normalize unbiased sigmoid
    // scores in selection order. MLX argsort is stable; ties prefer lower IDs.
    let logits = matmul(
        shortcut.as_dtype(Dtype::Float32)?,
        gate.as_dtype(Dtype::Float32)?.t(),
    )?;
    let scores = sigmoid(&logits)?;
    let ranking = add(&scores, bias)?;
    let ids = argsort_axis(&ranking.negative()?, -1)?.try_index((.., ..ACTIVE_EXPERTS as i32))?;
    let selected = scores.take_along_axis(&ids, 1)?;
    let denominator = sum_axis(&selected, -1, true)?;
    let weights = multiply(
        divide(selected, denominator)?,
        Array::from_f32(ROUTED_SCALE as f32),
    )?;
    Ok(Routing {
        #[cfg(all(test, feature = "model-inference-proof"))]
        logits,
        ids,
        weights,
    })
}

impl Block<'_> {
    pub(super) fn feed_forward(&self, x: &Array, path: &str) -> Result<Array> {
        let block = self.child(path);
        let hidden = activation(&block.linear("w1", x)?)?;
        block.linear("w2", &hidden)
    }

    pub(super) fn moe(
        &self,
        shortcut: &Array,
        ffn: &Array,
        index: usize,
        recorder: &mut Recorder,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let routing = route(
            shortcut,
            self.get("gate.weight")?,
            self.get("router_biases")?,
        )?;
        recorder.moe(index, &routing)?;
        let latent = self.linear("routed_expert_down_proj", shortcut)?;
        native(cancel.check())?;
        let outputs = native(self.weights.experts(&self.path, &latent, &routing.ids))?;
        let weighted = multiply(
            routing.weights.expand_dims(-1)?,
            outputs.as_dtype(Dtype::Float32)?,
        )?;
        let combined = sum_axis(weighted, 1, false)?.as_dtype(Dtype::Bfloat16)?;
        let normed = norm(&combined, self.get("routed_expert_norm.weight")?)?;
        let routed = self.linear("routed_expert_up_proj", &normed)?;
        native(cancel.check())?;
        let shared = self.feed_forward(ffn, "shared_experts")?;
        Ok(add(
            routed.as_dtype(Dtype::Float32)?,
            shared.as_dtype(Dtype::Float32)?,
        )?)
    }
}
