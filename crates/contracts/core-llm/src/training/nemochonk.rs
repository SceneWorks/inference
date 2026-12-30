//! Pinned language LoRA contract shared by the Native trainer and DevWorks.
//! Uses the publisher's mixed storage and the serving projection inventory.
//! The interchange carries text IDs only. Image placeholders need a media
//! contract and cannot be replayed without their ordered RGB evidence.
use super::*;
use crate::{adapter::nemochonk as peft, nemochonk as nano};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod oracle_tests;
mod resume;
#[cfg(test)]
mod tests;

pub use resume::CommittedPolicy;
pub(super) use resume::{check_checkpoint, check_optimizer, check_pair, check_resume_pair};

type Result<T> = std::result::Result<T, TrainingContractError>;

fn invalid(reason: impl Into<String>) -> TrainingContractError {
    TrainingContractError::InvalidJobSpec {
        reason: reason.into(),
    }
}

impl TrainingBaseSpec {
    pub fn official_nemo_chonk_nano() -> Self {
        Self {
            family: TrainingBaseFamily::NemoChonkNano,
            repo_id: nano::REPOSITORY.into(),
            revision: nano::REVISION.into(),
            config_sha256: nano::PARAMS_SHA256.into(),
            build_dtype: nano::BUILD_DTYPE.into(),
            proof_base: false,
        }
    }

    /// Bind job intent to the verifier's closed-world inventory and live file seals.
    pub fn validate_against_nemo_chonk(&self, base: &nano::snapshot::Snapshot) -> Result<()> {
        self.check_compatible(&Self::official_nemo_chonk_nano())?;
        base.ensure_unchanged()
            .map_err(|e| TrainingContractError::InvalidBaseSpec {
                reason: e.to_string(),
            })
    }
}

impl TemplateIdentity {
    /// Tekken v15 carries both vocabulary and prompt controls in one sealed file.
    pub fn official_nemo_chonk_nano() -> Self {
        Self {
            tokenizer_sha256: nano::TEKKEN_SHA256.into(),
            chat_template_sha256: nano::TEKKEN_SHA256.into(),
            renderer_id: nano::RENDERER_ID.into(),
            renderer_revision: nano::TEKKEN_SHA256.into(),
        }
    }
}

pub fn observe_nemo_chonk_policy_base(
    snapshot: &nano::snapshot::Snapshot,
) -> Option<ObservedBasePolicy> {
    let base = TrainingBaseSpec::official_nemo_chonk_nano();
    base.validate_against_nemo_chonk(snapshot).ok()?;
    Some(ObservedBasePolicy {
        base_family: base.family,
        base_model_repo: base.repo_id,
        base_model_revision: base.revision,
        base_config_sha256: base.config_sha256,
        template: Some(TemplateIdentity::official_nemo_chonk_nano()),
    })
}

/// The versioned 16-matrix pilot uses sparse query and output projections.
pub fn pilot_spec(rank: u32, alpha: f64, init_seed: u64) -> LoraTrainingSpec {
    LoraTrainingSpec {
        rank,
        alpha,
        init_seed,
        use_rslora: false,
        target_modules: peft::reference::pilot_modules(),
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
    }
}

impl LoraTrainingSpec {
    /// Use the exact serving rank/scale, physical layer and logical (unpacked)
    /// shape. Grouped experts remain one independent factor pair per expert.
    pub fn resolve_nemo_chonk_target_specs(
        &self,
    ) -> Result<Vec<ResolvedTrainingTarget<peft::Projection>>> {
        self.validate_fields(TrainingBaseFamily::NemoChonkNano)?;
        let factors =
            peft::resolve_targets(self).map_err(|e| TrainingContractError::InvalidLoraSpec {
                reason: e.to_string(),
            })?;
        Ok(factors
            .into_iter()
            .map(|r| ResolvedTrainingTarget {
                layer: r.layer,
                projection: r.projection,
                rank: r.rank,
                alpha: r.lora_alpha,
                scale: r.scale,
                in_features: r.in_features,
                out_features: r.out_features,
                num_experts: 1,
                packed_rank: r.rank as usize,
                lora_a_key: r.lora_a_key,
                lora_b_key: r.lora_b_key,
            })
            .collect())
    }
}

pub(super) fn validate_job(job: &NativeTrainingJobSpec) -> Result<()> {
    if job.template != TemplateIdentity::official_nemo_chonk_nano()
        || job.max_seq_len > nano::MAX_POSITION_EMBEDDINGS
    {
        return Err(invalid(
            "Nano job has incorrect rendering identity or context limit",
        ));
    }
    Ok(())
}

pub(super) fn validate_policy(policy: &PolicyIdentity) -> Result<()> {
    let step = policy
        .policy_version
        .strip_prefix("base-step-")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0 && policy.policy_version == next_grpo_policy_version("base", n));
    let version = match policy.adapter_digest.as_deref() {
        None => policy.policy_version == "base",
        Some(pin) => step.is_some() && normalize_sha256_ref("policy.adapter_digest", pin)? == pin,
    };
    if policy.base_model_repo != nano::REPOSITORY
        || policy.base_model_revision != nano::REVISION
        || policy.base_config_sha256 != nano::PARAMS_SHA256
        || policy.template != TemplateIdentity::official_nemo_chonk_nano()
        || !version
    {
        return Err(TrainingContractError::ConflictingPolicyIdentity {
            expected: "pinned Nano template with base or committed base-step-N".into(),
            found: policy.policy_version.clone(),
        });
    }
    Ok(())
}

fn valid_tokens(tokens: &[u32]) -> bool {
    use nano::vision::{IMAGE_BREAK_TOKEN_ID, IMAGE_END_TOKEN_ID, IMAGE_TOKEN_ID};
    // In the sealed Tekken v15 vocabulary 11 is padding, 24 and 25
    // are [AUDIO] and [BEGIN_AUDIO]. The v1 interchange is unpadded text.
    tokens.iter().all(|&id| {
        !matches!(
            id,
            IMAGE_TOKEN_ID | 11 | IMAGE_BREAK_TOKEN_ID | IMAGE_END_TOKEN_ID | 24 | 25
        ) && (id as usize) < nano::VOCAB_SIZE
    })
}

pub(super) fn validate_example(example: &SupervisedExample) -> Result<()> {
    if example.template != TemplateIdentity::official_nemo_chonk_nano()
        || example.token_ids.first() != Some(&nano::tokenizer::BOS)
        || example.loss_mask.first() != Some(&0)
        || example
            .token_ids
            .iter()
            .skip(1)
            .any(|&id| id == nano::tokenizer::BOS)
        || !valid_tokens(&example.token_ids)
    {
        return Err(TrainingContractError::InvalidSupervisedExample {
            example_id: example.example_id.clone(),
            reason: "expected a pinned Nano text example with masked BOS and no media placeholders"
                .into(),
        });
    }
    Ok(())
}

pub(super) fn validate_turn(turn: &RolloutTurn, policy: &PolicyIdentity) -> Result<()> {
    use nano::tokenizer::{BOS, EOS};
    let prompt = &turn.prompt_token_ids;
    let sampled = &turn.sampled_token_ids;
    let support = &turn.sampling_support;
    validate_grpo_sampling_support(support, turn.turn_index)?;
    if turn.policy_version != policy.policy_version
        || turn.action_mask.len() > nano::MAX_POSITION_EMBEDDINGS
        || prompt.first() != Some(&BOS)
        || prompt[1..].contains(&BOS)
        || turn.finish_reason != crate::FinishReason::Stop
        || sampled.contains(&BOS)
        || sampled.last() != Some(&EOS)
        || sampled[..sampled.len() - 1].contains(&EOS)
        || !valid_tokens(prompt)
        || !valid_tokens(sampled)
        || turn.action_mask[prompt.len()..].contains(&0)
        || support.top_k == 1
        || support.top_k > nano::VOCAB_SIZE
        || (support.support_kind == SamplingSupportKind::TopKTopPFiltered
            && support.top_k == 0
            && support.top_p == 1.)
    {
        return Err(TrainingContractError::InvalidRolloutTurn {
            turn_index: turn.turn_index,
            reason:
                "expected a complete, trainable, text-only Nano completion under the active policy"
                    .into(),
        });
    }
    Ok(())
}

pub(super) fn validate_group(
    job: &NativeTrainingJobSpec,
    bundle: &RolloutInterchangeBundle,
    cfg: &GrpoSpec,
) -> Result<()> {
    if bundle.producer_revision != job.producer_revision || bundle.episodes.len() != cfg.group_size
    {
        return Err(invalid(
            "Nano requires the declared producer and exact group size",
        ));
    }
    let mut draws = BTreeSet::new();
    let mut attempts = BTreeSet::new();
    let mut evidence = BTreeSet::new();
    let support = &bundle
        .episodes
        .first()
        .and_then(|episode| episode.turns.first())
        .ok_or_else(|| invalid("missing Nano rollout draw"))?
        .sampling_support;
    for episode in &bundle.episodes {
        if episode.episode_id.trim() != episode.episode_id
            || episode.group_id.trim() != episode.group_id
            || !attempts.insert(episode.attempt_id.trim())
            || !evidence.insert(normalize_sha256_ref(
                "reward.evidence_digest",
                &episode.reward.evidence_digest,
            )?)
        {
            return Err(invalid(
                "Nano group has ambiguous IDs or repeats an attempt or reward receipt",
            ));
        }
        for turn in &episode.turns {
            if !draws.insert(turn.attempt_id.trim()) || &turn.sampling_support != support {
                return Err(invalid(
                    "Nano group repeats an attempt or mixes sampling support",
                ));
            }
        }
    }
    Ok(())
}

/// Check admission against the current authority and the most recent committed
/// policy. The controller also consumes its out-of-band challenge on dispatch,
/// including failed draws. A flat eligible group never advances this cursor.
pub fn validate_fresh_grpo_group(
    job: &NativeTrainingJobSpec,
    bundle: &RolloutInterchangeBundle,
    expected: &PolicyIdentity,
    authority: &TrustedRolloutPermissionAuthority,
    prior: Option<&CommittedPolicy>,
) -> Result<(ValidatedRolloutBundle, GrpoGroupEligibility)> {
    job.base
        .check_compatible(&TrainingBaseSpec::official_nemo_chonk_nano())?;
    let checked = validate_grpo_job_and_bundle(job, bundle, expected, authority)?;
    if let Some(prior) = prior {
        let resume = prior.bundle();
        validate_grpo_resume_invariants(resume, job, "base")?;
        if resume.state.job_identity_digest != job.identity_digest()?
            || expected.adapter_digest.as_deref() != Some(&resume.state.adapter_digest)
            || expected.policy_version != resume.state.policy_version
            || bundle.episodes.iter().any(|episode| {
                resume
                    .policy_state
                    .last_committed_group_ids
                    .contains(&episode.group_id)
                    || resume
                        .policy_state
                        .last_committed_episode_ids
                        .contains(&episode.episode_id)
            })
        {
            return Err(invalid(
                "Nano rollout repeats committed evidence or comes from a stale policy",
            ));
        }
    } else if expected.adapter_digest.is_some() || expected.policy_version != "base" {
        return Err(invalid(
            "Nano optimizer requires committed state to advance beyond base",
        ));
    }
    Ok(checked)
}

/// Exact LoRA factor names and shapes used by exports and AdamW restart.
pub fn factor_shapes(lora: &LoraTrainingSpec) -> Result<BTreeMap<String, Vec<usize>>> {
    Ok(lora
        .resolve_nemo_chonk_target_specs()?
        .into_iter()
        .flat_map(|t| {
            [
                (t.lora_a_key, vec![t.packed_rank, t.in_features]),
                (t.lora_b_key, vec![t.out_features, t.packed_rank]),
            ]
        })
        .collect())
}
