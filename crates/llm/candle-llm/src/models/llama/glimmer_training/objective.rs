//! Keep each masked objective in FP32 until it reaches the common decoder
//! output. A group can share a forward, never the sampled action or its loss.
use super::*;
use glimmer_objective::{active_span, Action};
use shared::TrainingHead;

#[derive(Default)]
pub(super) struct Totals {
    pub loss: f64,
    pub kl: f64,
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

impl Trainer {
    pub(super) fn supervised_head(
        &self,
        hidden: &Tensor,
        batch: &shared::TrainingBatch,
        mask_sum: f64,
    ) -> Result<(f32, Tensor)> {
        // The caller has validated one complete, shifted causal sequence.
        // Internal gaps still mask the same targets with the same divisor.
        let mask = &batch.loss_mask[0];
        let span = active_span(mask).map_err(invalid)?;
        let (loss, cot) = shared::chunked_head_loss_and_cotangent(
            self,
            &hidden.narrow(1, span.start, span.len())?,
            &[batch.target_ids[0][span.clone()].to_vec()],
            &[mask[span.clone()].to_vec()],
            mask_sum,
        )?;
        Ok((
            loss,
            cot.pad_with_zeros(1, span.start, mask.len() - span.end)?,
        ))
    }

    pub(super) fn group_head(
        &self,
        hidden: &Tensor,
        reference: Option<&Tensor>,
        turns: &[Action<'_>],
        config: &GrpoSpec,
        denom: f64,
        totals: &mut Totals,
    ) -> Result<Tensor> {
        let first = turns
            .first()
            .ok_or_else(|| invalid("missing GRPO history"))?
            .0;
        let prefix = first.prompt_token_ids.len();
        let n = first.sampled_token_ids.len();
        let mut chunks = Vec::new();
        for offset in (0..n).step_by(shared::LOSS_LM_HEAD_CHUNK_TOKENS) {
            self.check_chunk()?;
            let len = (n - offset).min(shared::LOSS_LM_HEAD_CHUNK_TOKENS);
            let start = prefix - 1 + offset;
            let rows = |h: &Tensor| -> Result<Tensor> {
                Ok(h.narrow(1, start, len)?.contiguous()?.detach())
            };
            let base = if let Some(h) = reference {
                Some(self.project(&rows(h)?)?.reshape((len, self.vocab()))?)
            } else {
                None
            };
            let x = Var::from_tensor(&rows(hidden)?)?;
            let logits = self.project(&x)?.reshape((len, self.vocab()))?;
            let leaf = Var::from_tensor(&logits.detach())?;
            let mut sum = leaf.zeros_like()?;
            // One loss graph at a time. Sum the FP32 cotangents before
            // applying a single BF16 head VJP to the shared projection.
            for &(turn, advantage) in turns {
                self.check_chunk()?;
                let ids = &turn.sampled_token_ids[offset..offset + len];
                let support = &turn.sampling_support;
                let refs = base
                    .as_ref()
                    .map(|r| shared::reference_logprobs_for_chunk(r, ids, support))
                    .transpose()?;
                let mask: Vec<_> = turn.action_mask[prefix + offset..prefix + offset + len]
                    .iter()
                    .map(|&m| f32::from(m))
                    .collect();
                let loss = shared::candle_grpo_surrogate_and_kl_loss_tensors(
                    &leaf,
                    ids,
                    &turn.processed_logprobs[offset..offset + len],
                    refs.as_deref(),
                    &mask,
                    support,
                    advantage,
                    config.clip_eps_low,
                    config.clip_eps_high,
                    config.kl_beta,
                    denom,
                )?;
                totals.loss += f64::from(loss.total_loss.to_scalar::<f32>()?);
                totals.kl += loss.kl_sum;
                totals.numerical_guard_activations = totals
                    .numerical_guard_activations
                    .saturating_add(loss.numerical_guard_activations);
                #[cfg(test)]
                if let Some(audit) = &self.audit {
                    audit.borrow_mut().turn(
                        turn,
                        advantage,
                        config,
                        refs.as_deref()
                            .ok_or_else(|| invalid("missing audit reference"))?,
                        &loss,
                    )?;
                }
                let grad = loss.total_loss.backward()?;
                let dy = grad
                    .get(leaf.as_tensor())
                    .ok_or_else(|| invalid("disconnected GRPO logit gradient"))?;
                sum = (sum + dy.detach())?.detach();
            }
            let head = (logits * sum)?.sum_all()?.backward()?;
            chunks.push(self.chunk_gradient(&head, &x)?);
        }
        let cot = Tensor::cat(&chunks, 1)?.pad_with_zeros(1, prefix - 1, 0)?;
        shared::trim_cuda_mem_pool(hidden.device());
        Ok(cot)
    }
}
