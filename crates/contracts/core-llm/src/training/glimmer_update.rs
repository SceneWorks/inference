//! Stage an authorized, bounded set of current-policy GRPO draws before a
//! Glimmer trainer acquires device memory. Both native backends replay the
//! staged RNG transitions into their existing differentiable training path.
use super::*;
use std::collections::{HashSet, VecDeque};
use std::io::{self, Write};

/// A serial GRPO invocation produces at most one committed optimizer update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlimmerGrpoUpdateStatus {
    Committed,
    NoEligibleGroups,
    Cancelled,
}

/// A new serving PEFT and matching committed resume from the same update.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GlimmerGrpoCommit {
    pub peft: PeftExportReceipt,
    pub resume: CommittedResumeReceipt,
    pub metrics: TrainingMetricsSnapshot,
    pub policy: PolicyResumeState,
    pub rng: RngResumeState,
    pub frozen_base_digest_before: String,
    pub frozen_base_digest_after: String,
    #[serde(default)]
    pub numerical_guard_activations: GrpoNumericalGuardActivations,
}

/// The caller may start another stage only from the committed resume. Flat
/// and cancelled draws without a commit do not advance persisted RNG state.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GlimmerGrpoUpdateReport {
    pub status: GlimmerGrpoUpdateStatus,
    pub job_identity_digest: String,
    pub last_committed_step: u32,
    pub groups_drawn: u32,
    pub flat_groups: u32,
    pub commit: Option<GlimmerGrpoCommit>,
}

struct Draw {
    before: TrainingRngCursor,
    after: TrainingRngCursor,
    bundle: RolloutInterchangeBundle,
}

/// A single-use batch sealed to the active committed policy and cursor. Only
/// the validated staging function can construct it; backends still validate
/// each bundle and local permission at the point of training.
pub struct GlimmerGrpoStage {
    policy: PolicyIdentity,
    prior_step: u32,
    pending: VecDeque<Draw>,
    groups: u32,
    flat: u32,
    eligible: bool,
    cancelled: bool,
}

impl GlimmerGrpoStage {
    pub fn prior_step(&self) -> u32 {
        self.prior_step
    }
    pub fn groups_drawn(&self) -> u32 {
        self.groups
    }
    pub fn flat_groups(&self) -> u32 {
        self.flat
    }
    pub fn has_eligible_group(&self) -> bool {
        self.eligible && !self.cancelled
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Replay one previously validated draw into the normal training loop.
    /// Refuse any different restored policy, cursor, or group ordering.
    pub fn next(
        &mut self,
        policy: &PolicyIdentity,
        rng: &mut TrainingRngCursor,
        ordinal: u32,
    ) -> crate::Result<Option<RolloutInterchangeBundle>> {
        let Some(draw) = self.pending.front() else {
            return Ok(None);
        };
        if &self.policy != policy
            || &draw.before != rng
            || ordinal != self.groups - self.pending.len() as u32 + 1
        {
            return Err(invalid("Glimmer staged rollout policy, RNG or ordinal changed").into());
        }
        let draw = self.pending.pop_front().expect("checked staged draw");
        *rng = draw.after;
        Ok(Some(draw.bundle))
    }
}

struct StagedSize(u64);

impl Write for StagedSize {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len() as u64)
            .ok_or_else(|| io::Error::other("Glimmer staged rollouts exceed job memory ceiling"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn invalid(reason: &str) -> TrainingContractError {
    TrainingContractError::InvalidJobSpec {
        reason: reason.into(),
    }
}

/// Obtain fresh groups while no trainer is resident, using the existing local
/// authority. Stop at the first eligible group or at the explicit group cap.
/// A resume is revalidated here and must be revalidated again by the trainer.
pub fn stage_glimmer_grpo_update(
    job: &NativeTrainingJobSpec,
    options: &GrpoJobOptions,
    max_groups: u32,
    mut next_group: impl FnMut(
        &PolicyIdentity,
        &mut TrainingRngCursor,
        u32,
    ) -> crate::Result<Option<RolloutInterchangeBundle>>,
) -> crate::Result<GlimmerGrpoStage> {
    job.base
        .check_compatible(&TrainingBaseSpec::official_glimmer())?;
    options.validate()?;
    validate_grpo_job_spec(job)?;
    if max_groups == 0 {
        return Err(invalid("Glimmer GRPO requires a positive group cap").into());
    }
    let (mut rng, prior_step, version, adapter, mut group_ids, mut episode_ids) =
        if let Some(src) = &options.resume_from {
            let resume = read_and_validate_resume(&src.resume_dir, job)?;
            verify_resume_peft_binding(&src.peft_dir, &resume)?;
            validate_grpo_resume_invariants(&resume, job, &options.initial_policy_version)?;
            (
                TrainingRngCursor::from_resume(&resume.state.rng_state)?,
                resume.state.step,
                resume.policy_state.policy_version,
                Some(resume.state.adapter_digest),
                resume
                    .policy_state
                    .last_committed_group_ids
                    .into_iter()
                    .collect::<HashSet<_>>(),
                resume
                    .policy_state
                    .last_committed_episode_ids
                    .into_iter()
                    .collect::<HashSet<_>>(),
            )
        } else {
            (
                TrainingRngCursor::new(job.seed),
                0,
                options.initial_policy_version.trim().into(),
                None,
                HashSet::new(),
                HashSet::new(),
            )
        };
    let policy = PolicyIdentity {
        policy_version: version,
        base_family: job.base.family,
        base_model_repo: job.base.repo_id.clone(),
        base_model_revision: job.base.revision.clone(),
        base_config_sha256: job.base.config_sha256.clone(),
        adapter_digest: adapter,
        template: job.template.clone(),
    };
    let mut stage = GlimmerGrpoStage {
        policy,
        prior_step,
        pending: VecDeque::new(),
        groups: 0,
        flat: 0,
        eligible: false,
        cancelled: false,
    };
    let mut staged_size = StagedSize(job.memory_budget_bytes);
    for ordinal in 1..=max_groups {
        if options.cancel.is_cancelled() {
            stage.cancelled = true;
            break;
        }
        let before = rng.clone();
        let result = match next_group(&stage.policy, &mut rng, ordinal) {
            Err(crate::Error::Canceled) => {
                stage.cancelled = true;
                break;
            }
            Err(error) => return Err(error),
            Ok(result) => result,
        };
        if options.cancel.is_cancelled() {
            stage.cancelled = true;
            break;
        }
        let Some(bundle) = result else { break };
        if rng.seed() != before.seed()
            || rng.step_cursor() != before.step_cursor()
            || rng.draw_counter() <= before.draw_counter()
        {
            return Err(invalid("invalid or stale Glimmer rollout RNG cursor").into());
        }
        let (_, eligibility) = validate_grpo_job_and_bundle(
            job,
            &bundle,
            &stage.policy,
            &options.permission_authority,
        )?;
        let group_id = match &eligibility {
            GrpoGroupEligibility::FlatReward { group_id, .. }
            | GrpoGroupEligibility::Eligible { group_id, .. } => group_id,
        };
        if !group_ids.insert(group_id.clone())
            || bundle
                .episodes
                .iter()
                .any(|ep| !episode_ids.insert(ep.episode_id.clone()))
        {
            return Err(invalid("Glimmer GRPO received a repeated group or episode").into());
        }
        stage.groups += 1;
        stage.eligible = matches!(eligibility, GrpoGroupEligibility::Eligible { .. });
        if !stage.eligible {
            stage.flat += 1;
        }
        if options.cancel.is_cancelled() {
            stage.cancelled = true;
            break;
        }
        // Keep staged host evidence bounded by the existing job memory ceiling.
        serde_json::to_writer(&mut staged_size, &bundle)
            .map_err(|_| invalid("Glimmer staged rollouts exceed job memory ceiling"))?;
        if options.cancel.is_cancelled() {
            stage.cancelled = true;
            break;
        }
        stage.pending.push_back(Draw {
            before,
            after: rng.clone(),
            bundle,
        });
        if stage.eligible {
            break;
        }
    }
    if options.cancel.is_cancelled() {
        stage.cancelled = true;
    }
    if !stage.has_eligible_group() {
        stage.pending.clear();
    }
    Ok(stage)
}
