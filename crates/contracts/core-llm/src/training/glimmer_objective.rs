//! Tensor-free alignment of Glimmer supervised and GRPO head inputs.
//! Callers validate the full job and bundle before planning any forward.
use super::RolloutTurn;
use std::{collections::BTreeMap, ops::Range};

/// Outer positive-weight span of one validated supervised mask. Keep internal gaps.
pub fn active_span(mask: &[f32]) -> Result<Range<usize>, &'static str> {
    let active = |&x: &f32| x > 0.;
    match (mask.iter().position(active), mask.iter().rposition(active)) {
        (Some(first), Some(last)) => Ok(first..last + 1),
        _ => Err("missing supervised target"),
    }
}

/// One validated rollout turn and its episode advantage.
pub type Action<'a> = (&'a RolloutTurn, f64);

/// The last sampled ID is a target only. Every earlier ID is an input.
/// Keep the prefix boundary explicit and retain first occurrence order.
pub fn histories<'a>(
    turns: impl Iterator<Item = Action<'a>>,
) -> Result<Vec<Vec<Action<'a>>>, &'static str> {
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
            return Err("invalid GRPO action dimensions or advantage");
        }
        let key = (prompt.as_slice(), &samples[..samples.len() - 1]);
        let index = *indices.entry(key).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[index].push((turn, advantage));
    }
    if groups.is_empty() {
        return Err("empty GRPO history");
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::SamplingSupport;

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
            sampling_support: SamplingSupport::from_sampling(&crate::Sampling::default(), None),
            action_mask: mask,
            tool_receipts: vec![],
            finish_reason: crate::FinishReason::Length,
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
        let long = turn(&[1], &[2; 129]);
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
