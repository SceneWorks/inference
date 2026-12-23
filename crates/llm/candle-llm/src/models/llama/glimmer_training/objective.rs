//! Keep each masked objective in FP32 until it reaches the common decoder
//! output. A group can share a forward, never the sampled action or its loss.
use super::*;
use shared::TrainingHead;
use std::ops::Range;

fn active_span(mask: &[f32]) -> Result<Range<usize>> {
    let active = |&x: &f32| x > 0.;
    match (mask.iter().position(active), mask.iter().rposition(active)) {
        (Some(first), Some(last)) => Ok(first..last + 1),
        _ => Err(invalid("missing supervised target")),
    }
}

type Action<'a> = (&'a RolloutTurn, f64);

/// The last sampled ID is a target only. Every earlier ID is an input.
/// Keep the prefix boundary explicit and retain first occurrence order.
pub(super) fn histories<'a>(
    turns: impl Iterator<Item = Action<'a>>,
) -> Result<Vec<Vec<Action<'a>>>> {
    let mut groups = Vec::<Vec<Action<'a>>>::new();
    let mut indices = BTreeMap::new();
    for (turn, advantage) in turns {
        let prompt = &turn.prompt_token_ids;
        let samples = &turn.sampled_token_ids;
        if prompt.is_empty()
            || samples.is_empty()
            || turn.processed_logprobs.len() != samples.len()
            || turn.action_mask.len() != prompt.len() + samples.len()
            || !advantage.is_finite()
        {
            return Err(invalid("invalid GRPO action dimensions or advantage"));
        }
        let key = (prompt.as_slice(), &samples[..samples.len() - 1]);
        let index = *indices.entry(key).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[index].push((turn, advantage));
    }
    if groups.is_empty() {
        return Err(invalid("empty GRPO history"));
    }
    Ok(groups)
}

#[derive(Default)]
pub(super) struct Totals {
    pub loss: f64,
    pub kl: f64,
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
        let span = active_span(mask)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_span_keeps_internal_gaps_and_original_divisor() {
        let mask = [0., 0., 0.25, 0., 1., 0.];
        let span = active_span(&mask).unwrap();
        assert_eq!(span, 2..5);
        assert_eq!(mask[span].iter().sum::<f32>(), mask.iter().sum::<f32>());
        assert_eq!(active_span(&[1.]).unwrap(), 0..1);
        assert!(active_span(&[]).is_err());
        assert!(active_span(&[0., 0.]).is_err());
    }

    fn turn(prompt: &[u32], sampled: &[u32]) -> RolloutTurn {
        let mut mask = vec![0; prompt.len()];
        mask.resize(prompt.len() + sampled.len(), 1);
        RolloutTurn {
            turn_index: 0,
            context_epoch: 0,
            attempt_id: "attempt".into(),
            policy_version: "base".into(),
            prompt_token_ids: prompt.to_vec(),
            sampled_token_ids: sampled.to_vec(),
            processed_logprobs: vec![-1.; sampled.len()],
            sampling_support: SamplingSupport::from_sampling(&core_llm::Sampling::default(), None),
            action_mask: mask,
            tool_receipts: vec![],
            finish_reason: core_llm::FinishReason::Length,
        }
    }

    #[test]
    fn shared_teacher_forcing_preserves_every_action_and_its_own_support() {
        let a = turn(&[1, 2], &[3, 4]);
        let b = turn(&[1], &[2, 3, 4]);
        let c = turn(&[1, 2], &[5, 4]);
        let mut d = turn(&[1, 2], &[3, 9]);
        d.attempt_id = "other".into();
        d.sampling_support.temperature = 3.;
        d.processed_logprobs[1] = -2.;
        d.action_mask[2] = 0;
        let e = turn(&[9, 2], &[3, 4]);
        let actions = [(&a, 1.), (&b, 0.), (&c, -1.), (&d, -2.), (&e, 0.5)];
        let groups = histories(actions.into_iter()).unwrap();
        assert_eq!(groups.len(), 4);
        assert_eq!(groups[0], [actions[0], actions[3]]);
        assert_eq!(groups[1], [actions[1]]);
        assert_eq!(groups[2], [actions[2]]);
        assert_eq!(groups[3], [actions[4]]);
        let long = turn(&[1], &[2; shared::LOSS_LM_HEAD_CHUNK_TOKENS + 1]);
        let mut other = long.clone();
        *other.sampled_token_ids.last_mut().unwrap() = 3;
        assert_eq!(
            histories([(&long, 1.), (&other, -1.)].into_iter())
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn refuse_malformed_or_empty_history_before_projection() {
        assert!(histories(std::iter::empty()).is_err());
        for bad in [turn(&[], &[1]), turn(&[1], &[])] {
            assert!(histories([(&bad, 1.)].into_iter()).is_err());
        }
        let mut bad = turn(&[1], &[2]);
        assert!(histories([(&bad, f64::NAN)].into_iter()).is_err());
        bad.action_mask.pop();
        assert!(histories([(&bad, 1.)].into_iter()).is_err());
        bad.action_mask.push(1);
        bad.processed_logprobs.pop();
        assert!(histories([(&bad, 1.)].into_iter()).is_err());
    }
}
