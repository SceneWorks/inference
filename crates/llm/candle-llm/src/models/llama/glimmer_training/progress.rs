//! Progress is staged separately from the live optimizer. A rejected,
//! cancelled or interrupted group cannot move a publishable cursor.
use super::*;

#[derive(Clone)]
pub(super) struct Progress {
    pub rng: TrainingRngCursor,
    pub policy: PolicyResumeState,
    // GrpoGroupStepRecord counts groups within this run. Only the RNG and
    // cumulative policy counters survive resume.
    groups_this_run: u32,
}

impl Progress {
    pub fn new(rng: TrainingRngCursor, policy: PolicyResumeState) -> Self {
        Self {
            rng,
            policy,
            groups_this_run: 0,
        }
    }

    pub fn stage_group(
        &self,
        job: &NativeTrainingJobSpec,
        objective: &Objective,
        expected: &PolicyIdentity,
        cancel: &TrainingCancelFlag,
        next_group: impl FnOnce(
            &PolicyIdentity,
            &mut TrainingRngCursor,
            u32,
        ) -> Result<RolloutInterchangeBundle>,
    ) -> Result<(Self, RolloutInterchangeBundle, usize, GrpoGroupEligibility)> {
        let Objective::Grpo { initial, authority } = objective else {
            return Err(invalid("expected GRPO job"));
        };
        let mut staged = self.clone();
        staged.groups_this_run = self
            .groups_this_run
            .checked_add(1)
            .ok_or_else(|| invalid("GRPO group ordinal overflow"))?;
        cancel.check("Glimmer rollout sampling")?;
        let bundle = next_group(expected, &mut staged.rng, staged.groups_this_run)?;
        cancel.check("Glimmer rollout validation")?;
        // Only the optimizer owns the step. Fresh stochastic groups must
        // consume their own seed draws, including flat-reward groups.
        if staged.rng.seed() != self.rng.seed()
            || staged.rng.step_cursor() != self.rng.step_cursor()
            || staged.rng.draw_counter() <= self.rng.draw_counter()
        {
            return Err(invalid("invalid or stale Glimmer rollout RNG cursor"));
        }
        let (valid, eligibility) = validate_grpo_job_and_bundle(job, &bundle, expected, authority)?;
        let policy = &mut staged.policy;
        match &eligibility {
            GrpoGroupEligibility::FlatReward { .. } => {
                policy.flat_reward_groups = policy
                    .flat_reward_groups
                    .checked_add(1)
                    .ok_or_else(|| invalid("GRPO flat group count overflow"))?;
            }
            GrpoGroupEligibility::Eligible { group_id, .. } => {
                let step = u32::try_from(self.rng.step_cursor())
                    .ok()
                    .and_then(|s| s.checked_add(1))
                    .ok_or_else(|| invalid("GRPO optimizer step overflow"))?;
                staged.rng.set_step_cursor(u64::from(step));
                policy.policy_version = next_grpo_policy_version(initial, step);
                policy.accepted_groups = policy
                    .accepted_groups
                    .checked_add(1)
                    .ok_or_else(|| invalid("GRPO accepted group count overflow"))?;
                policy.last_committed_group_ids = vec![group_id.clone()];
                policy.last_committed_episode_ids = bundle
                    .episodes
                    .iter()
                    .map(|ep| ep.episode_id.clone())
                    .collect();
            }
        }
        Ok((staged, bundle, valid.trainable_token_count, eligibility))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_rollout_draws_survive_flat_group_and_accepted_checkpoint_only() {
        let job: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        let mut eligible: RolloutInterchangeBundle = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/rollout.json"
        ))
        .unwrap();
        let initial = "glimmer-fixture-v1";
        let expected = current_policy(&job, 0, initial, None).unwrap();
        for ep in &mut eligible.episodes {
            ep.policy = expected.clone();
        }
        let mut flat = eligible.clone();
        for ep in &mut flat.episodes {
            ep.group_id = "flat".into();
            ep.reward.score = 1.;
        }
        let allowed = [
            flat.canonical_digest().unwrap(),
            eligible.canonical_digest().unwrap(),
        ];
        let approval: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../testdata/glimmer/training/test_authority.json"
        ))
        .unwrap();
        let permissions: DataPermissionBinding =
            serde_json::from_value(approval["permissions"].clone()).unwrap();
        let objective = Objective::Grpo {
            initial: initial.into(),
            authority: TrustedRolloutPermissionAuthority::new(move |manifest, digest| {
                Ok(
                    (manifest == approval["manifest"] && allowed.iter().any(|a| a == digest))
                        .then(|| permissions.clone()),
                )
            }),
        };
        let progress = Progress::new(
            TrainingRngCursor::new(job.seed),
            PolicyResumeState {
                policy_version: initial.into(),
                accepted_groups: 0,
                rejected_groups: 0,
                flat_reward_groups: 0,
                last_committed_group_ids: vec![],
                last_committed_episode_ids: vec![],
            },
        );
        let cancel = TrainingCancelFlag::new();
        let mut control = progress.rng.clone();
        let (progress, _, _, eligibility) = progress
            .stage_group(
                &job,
                &objective,
                &expected,
                &cancel,
                |policy, rng, ordinal| {
                    assert_eq!(policy, &expected);
                    assert_eq!(ordinal, 1);
                    for _ in &flat.episodes {
                        assert_eq!(rng.next_u64(), control.next_u64());
                    }
                    Ok(flat)
                },
            )
            .unwrap();
        assert!(matches!(
            eligibility,
            GrpoGroupEligibility::FlatReward { .. }
        ));
        assert_eq!(progress.policy.flat_reward_groups, 1);
        assert_eq!(progress.policy.accepted_groups, 0);
        assert_eq!(progress.policy.policy_version, initial);
        assert_eq!(progress.rng.state(), control.state());

        for failure in 0..6 {
            let flag = TrainingCancelFlag::new();
            let result =
                progress.stage_group(&job, &objective, &expected, &flag, |_, rng, ordinal| {
                    assert_eq!(ordinal, 2);
                    let mut bundle = eligible.clone();
                    if failure != 0 {
                        rng.next_u64();
                    }
                    match failure {
                        0 => (), // stale draw counter
                        1 => rng.set_step_cursor(1),
                        2 => flag.cancel(),
                        3 => return Err(invalid("collector failed")),
                        4 => bundle.episodes[0].reward.score = 0.5, // unapproved
                        _ => {
                            *rng = TrainingRngCursor::new(job.seed.wrapping_add(1));
                            rng.select_indices(2, 3);
                        }
                    }
                    Ok(bundle)
                });
            assert!(result.is_err(), "failure {failure}");
            assert_eq!(progress.rng.state(), control.state());
            assert_eq!(progress.policy.accepted_groups, 0);
        }

        let (committed, _, _, eligibility) = progress
            .stage_group(&job, &objective, &expected, &cancel, |_, rng, ordinal| {
                assert_eq!(ordinal, 2);
                assert_eq!(rng.select_indices(10, 3), control.select_indices(10, 3));
                Ok(eligible)
            })
            .unwrap();
        assert!(matches!(eligibility, GrpoGroupEligibility::Eligible { .. }));
        // Dropping the staged update before optimizer success leaves the old cursor intact.
        assert_eq!(progress.rng.draw_counter(), 2);
        assert_eq!(progress.groups_this_run, 1);
        control.set_step_cursor(1);
        let state = committed.rng.state();
        assert_eq!(state, control.state());
        let mut resumed = Progress::new(
            TrainingRngCursor::from_resume(&state).unwrap(),
            committed.policy,
        );
        assert_eq!(resumed.groups_this_run, 0);
        assert_eq!(
            resumed.policy.policy_version,
            next_grpo_policy_version(initial, 1)
        );
        assert_eq!(resumed.policy.flat_reward_groups, 1);
        assert_eq!(resumed.policy.accepted_groups, 1);
        assert_eq!(resumed.policy.last_committed_group_ids, ["reply-v1"]);
        assert_eq!(resumed.rng.next_u64(), control.next_u64());
    }
}
