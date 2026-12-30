//! The controller sends only the challenge ID to the producer. Approval arrives
//! independently on its private stdout, after dispatch and witness verification.
use super::*;
use rand::{rngs::OsRng, TryRngCore};

/// Exact inner approval from the verified live producer pipe. The controller
/// owns verification of the outer receipt and witness bytes before admission.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrawApproval {
    manifest: String,
    bundle_digest: String,
    job_digest: String,
    policy: PolicyIdentity,
    permissions: DataPermissionBinding,
}

pub struct DrawRequest {
    group_id: String,
    job_id: String,
    group_size: usize,
    job_digest: String,
    policy: PolicyIdentity,
    checkpoint: Option<String>,
}

/// A single outstanding controller draw. No clone, deserialization, reset or
/// caller-chosen group. Drop this value on any process or verification failure.
pub struct DrawChallenge(Option<DrawRequest>);

impl DrawChallenge {
    /// Issue before invoking the sampler. Every retry, including across process
    /// restarts and base-policy flat draws, receives a fresh independent ID.
    pub fn issue(
        job: &NativeTrainingJobSpec,
        active: &PolicyIdentity,
        prior: Option<&CommittedPolicy>,
    ) -> Result<Self> {
        job.base
            .check_compatible(&TrainingBaseSpec::official_nemo_chonk_nano())?;
        let cfg = validate_grpo_job_spec(job)?;
        if active.base_family != job.base.family {
            return Err(invalid("foreign Nano rollout policy"));
        }
        // The live bridge pins the producer source bytes. A named synthetic
        // interchange revision is usable only for portable metadata validation.
        if normalize_sha256_ref("producer_revision", &job.producer_revision)?
            != job.producer_revision
        {
            return Err(invalid("expected the active Nano producer source digest"));
        }
        active.validate()?;
        let job_digest = job.identity_digest()?;
        if let Some(prior) = prior {
            let resume = prior.bundle();
            validate_grpo_resume_invariants(resume, job, "base")?;
            if resume.state.job_identity_digest != job_digest
                || active.adapter_digest.as_deref() != Some(&resume.state.adapter_digest)
                || active.policy_version != resume.state.policy_version
            {
                return Err(invalid(
                    "Nano dispatch requires the active job and committed policy",
                ));
            }
        } else if active.adapter_digest.is_some() || active.policy_version != "base" {
            return Err(invalid(
                "Nano optimizer requires committed state to advance beyond base",
            ));
        }
        let mut nonce = [0; 32];
        OsRng
            .try_fill_bytes(&mut nonce)
            .map_err(|_| invalid("cannot issue fresh Nano draw"))?;
        Ok(Self(Some(DrawRequest {
            group_id: sha256_bytes_hex(&nonce),
            job_id: job.job_id.clone(),
            group_size: cfg.group_size,
            job_digest,
            policy: active.clone(),
            checkpoint: prior.map(|p| p.bundle().manifest.checkpoint_digest.clone()),
        })))
    }
}

impl DrawRequest {
    pub fn group_id(&self) -> &str {
        &self.group_id
    }

    /// DevWorks derives each seed from the same job, serving version and ordered
    /// attempt as the private sampler. A retry always starts a different group.
    pub fn draw_seed(&self, index: usize) -> Result<u64> {
        if index >= self.group_size {
            return Err(invalid("draw index outside Nano group"));
        }
        let text = format!(
            "{}/{}/{}-draw-{index}",
            self.job_id, self.policy.policy_version, self.group_id
        );
        let hash = sha256_bytes_hex(text.as_bytes());
        u64::from_str_radix(&hash[..16], 16).map_err(|_| invalid("invalid Nano draw seed"))
    }
}

/// Only a live draw returns this result. A flat group carries no optimizer work.
pub struct AdmittedDraw {
    pub bundle: RolloutInterchangeBundle,
    pub validated: ValidatedRolloutBundle,
    pub eligibility: GrpoGroupEligibility,
}

/// Consume before calling the producer, including pipe failure and flat replies.
/// The callback runs the private draw and verification protocol. It returns the
/// exact bundle and independent live approval only when both children succeed.
pub fn validate_fresh_grpo_group(
    challenge: &mut DrawChallenge,
    job: &NativeTrainingJobSpec,
    active: &PolicyIdentity,
    prior: Option<&CommittedPolicy>,
    dispatch: impl FnOnce(&DrawRequest) -> Result<(RolloutInterchangeBundle, DrawApproval)>,
) -> Result<AdmittedDraw> {
    let draw = challenge
        .0
        .take()
        .ok_or_else(|| invalid("spent Nano draw"))?;
    if draw.job_id != job.job_id
        || draw.job_digest != job.identity_digest()?
        || &draw.policy != active
        || draw.checkpoint.as_deref()
            != prior.map(|p| p.bundle().manifest.checkpoint_digest.as_str())
    {
        return Err(invalid("stale Nano dispatch job, policy or checkpoint"));
    }
    let (bundle, approval) = dispatch(&draw)?;
    if approval.job_digest != draw.job_digest
        || approval.policy != draw.policy
        || approval.manifest != bundle.dataset_manifest_digest
        || approval.manifest != job.dataset_digest
        || approval.permissions != bundle.permissions
        || approval.permissions.external_use_approved
        || bundle.producer_repo != "SceneWorks/DevWorks"
    {
        return Err(invalid(
            "Nano draw approval differs from the active job, policy, checkpoint or rights",
        ));
    }
    let group = draw.group_id;
    for (i, ep) in bundle.episodes.iter().enumerate() {
        if ep.group_id != group
            || ep.episode_id != format!("{group}-episode-{i}")
            || ep.attempt_id != format!("{group}-attempt-{i}")
            || ep.retry_index as usize != i
            || ep.policy != draw.policy
            || ep.turns.len() != 1
            || ep.turns[0].attempt_id != format!("{group}-draw-{i}")
            || ep.turns[0].turn_index != 0
        {
            return Err(invalid(
                "Nano response does not match the ordered dispatch attempts",
            ));
        }
    }
    if let Some(prior) = prior {
        let state = &prior.bundle().policy_state;
        if state.last_committed_group_ids.contains(&group)
            || bundle
                .episodes
                .iter()
                .any(|ep| state.last_committed_episode_ids.contains(&ep.episode_id))
        {
            return Err(invalid("repeated committed Nano evidence"));
        }
    }
    let authority = TrustedRolloutPermissionAuthority::new(move |manifest, digest| {
        Ok(
            (manifest == approval.manifest && digest == approval.bundle_digest)
                .then(|| approval.permissions.clone()),
        )
    });
    let (validated, eligibility) = validate_grpo_job_and_bundle(job, &bundle, active, &authority)?;
    Ok(AdmittedDraw {
        bundle,
        validated,
        eligibility,
    })
}
