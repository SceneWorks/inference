//! Versioned DevWorks rollout, sampler, reward, permission, and supervised dataset interchange
//! contract (`devworks.rollout_interchange.v1`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::adapter::normalize_model_id;
use crate::output::FinishReason;

use super::{
    canonical_f32_bits, canonical_f64_bits, canonical_json_sha256_ref, normalize_sha256_hex,
    normalize_sha256_ref, require_non_empty, TrainingContractError,
    ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};

/// Supported base model architecture families for native LoRA training.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingBaseFamily {
    Qwen4Moe,
    Qwen38Dense,
    Glimmer,
    #[serde(rename = "nemochonk_nano")]
    NemoChonkNano,
}

/// Dataset split provenance. `SealedFinal` is strictly refused for any training ingestion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplitKind {
    Training,
    Development,
    SealedFinal,
}

/// Target destination governing data permission admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingDestinationKind {
    LocalNativeTraining,
    ExternalTraining,
    PublicDistribution,
}

/// Explicit authorization binding attached to every rollout or supervised interchange bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataPermissionBinding {
    pub training_authorized: bool,
    pub derived_data_authorized: bool,
    pub destination: TrainingDestinationKind,
    pub external_use_approved: bool,
    pub permission_digest: String,
    pub denied_or_quarantined: bool,
}

impl DataPermissionBinding {
    /// Fail-closed validation of training data permissions.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        normalize_sha256_hex("permissions.permission_digest", &self.permission_digest)?;
        if self.denied_or_quarantined {
            return Err(TrainingContractError::PermissionDenied {
                reason: "dataset or rollout bundle is denied or quarantined".to_string(),
            });
        }
        if !self.training_authorized {
            return Err(TrainingContractError::PermissionDenied {
                reason: "training_authorized is false".to_string(),
            });
        }
        if !self.derived_data_authorized {
            return Err(TrainingContractError::PermissionDenied {
                reason: "derived_data_authorized is false".to_string(),
            });
        }
        if self.destination != TrainingDestinationKind::LocalNativeTraining
            && !self.external_use_approved
        {
            return Err(TrainingContractError::PermissionDenied {
                reason: format!(
                    "destination `{:?}` requires external_use_approved=true",
                    self.destination
                ),
            });
        }
        Ok(())
    }

    /// Canonical normalized form for deterministic digest computation.
    pub(crate) fn canonical(&self) -> Result<Self, TrainingContractError> {
        Ok(Self {
            training_authorized: self.training_authorized,
            derived_data_authorized: self.derived_data_authorized,
            destination: self.destination,
            external_use_approved: self.external_use_approved,
            permission_digest: normalize_sha256_ref(
                "permissions.permission_digest",
                &self.permission_digest,
            )?,
            denied_or_quarantined: self.denied_or_quarantined,
        })
    }
}

/// Exact tokenizer, chat template, and renderer identity binding prompts and sampled tokens.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemplateIdentity {
    pub tokenizer_sha256: String,
    pub chat_template_sha256: String,
    pub renderer_id: String,
    pub renderer_revision: String,
}

impl TemplateIdentity {
    /// Bind the upstream template and tokenizer, the effective MiniJinja source
    /// after transformations, and the conversation date used for all prefixes.
    pub fn official_glimmer(date: &str) -> Result<Self, TrainingContractError> {
        use crate::glimmer::{Chat, TEMPLATE_SHA256, TOKENIZER_SHA256};
        static NATIVE_SHA: std::sync::LazyLock<String> =
            std::sync::LazyLock::new(|| super::sha256_bytes_hex(Chat::native_source().as_bytes()));
        Chat::validate_date(date).map_err(|e| TrainingContractError::InvalidField {
            field: "glimmer.current_date".into(),
            reason: e.to_string(),
        })?;
        Ok(Self {
            tokenizer_sha256: TOKENIZER_SHA256.into(),
            chat_template_sha256: TEMPLATE_SHA256.into(),
            renderer_id: "core_llm::glimmer::Chat.v1".into(),
            renderer_revision: format!("sha256:{}@{date}", *NATIVE_SHA),
        })
    }

    /// Verify the renderer identity before returning the pinned date for replay.
    pub fn glimmer_date(&self) -> Result<&str, TrainingContractError> {
        let date = self
            .renderer_revision
            .rsplit_once('@')
            .map(|(_, d)| d)
            .unwrap_or_default();
        self.check_compatible(&Self::official_glimmer(date)?)?;
        Ok(date)
    }

    /// Validate that all hashes and renderer identifiers are well-formed.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        normalize_sha256_hex("template.tokenizer_sha256", &self.tokenizer_sha256)?;
        normalize_sha256_hex("template.chat_template_sha256", &self.chat_template_sha256)?;
        require_non_empty("template.renderer_id", &self.renderer_id)?;
        require_non_empty("template.renderer_revision", &self.renderer_revision)?;
        Ok(())
    }

    /// Verify exact compatibility with `expected`, reporting tokenizer vs chat-template conflicts
    /// distinctly.
    pub fn check_compatible(&self, expected: &Self) -> Result<(), TrainingContractError> {
        let actual_tok = normalize_sha256_hex("template.tokenizer_sha256", &self.tokenizer_sha256)?;
        let expected_tok = normalize_sha256_hex(
            "expected.template.tokenizer_sha256",
            &expected.tokenizer_sha256,
        )?;
        if actual_tok != expected_tok {
            return Err(TrainingContractError::ConflictingTokenizerIdentity {
                expected: expected_tok,
                found: actual_tok,
            });
        }

        let actual_tpl =
            normalize_sha256_hex("template.chat_template_sha256", &self.chat_template_sha256)?;
        let expected_tpl = normalize_sha256_hex(
            "expected.template.chat_template_sha256",
            &expected.chat_template_sha256,
        )?;
        if actual_tpl != expected_tpl {
            return Err(TrainingContractError::ConflictingTemplateIdentity {
                expected: format!("chat_template_sha256={expected_tpl}"),
                found: format!("chat_template_sha256={actual_tpl}"),
            });
        }

        if self.renderer_id.trim() != expected.renderer_id.trim()
            || self.renderer_revision.trim() != expected.renderer_revision.trim()
        {
            return Err(TrainingContractError::ConflictingTemplateIdentity {
                expected: format!(
                    "{}@{}",
                    expected.renderer_id.trim(),
                    expected.renderer_revision.trim()
                ),
                found: format!(
                    "{}@{}",
                    self.renderer_id.trim(),
                    self.renderer_revision.trim()
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn canonical(&self) -> Result<Self, TrainingContractError> {
        Ok(Self {
            tokenizer_sha256: normalize_sha256_hex(
                "template.tokenizer_sha256",
                &self.tokenizer_sha256,
            )?,
            chat_template_sha256: normalize_sha256_hex(
                "template.chat_template_sha256",
                &self.chat_template_sha256,
            )?,
            renderer_id: require_non_empty("template.renderer_id", &self.renderer_id)?.to_string(),
            renderer_revision: require_non_empty(
                "template.renderer_revision",
                &self.renderer_revision,
            )?
            .to_string(),
        })
    }
}

/// Exact policy identity tying sampled rollout tokens to a base checkpoint, optional adapter,
/// policy version, and tokenizer/template identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyIdentity {
    pub policy_version: String,
    pub base_family: TrainingBaseFamily,
    pub base_model_repo: String,
    pub base_model_revision: String,
    pub base_config_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_digest: Option<String>,
    pub template: TemplateIdentity,
}

impl PolicyIdentity {
    /// Validate all fields of the policy identity.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        require_non_empty("policy.policy_version", &self.policy_version)?;
        require_non_empty("policy.base_model_repo", &self.base_model_repo)?;
        require_non_empty("policy.base_model_revision", &self.base_model_revision)?;
        normalize_sha256_hex("policy.base_config_sha256", &self.base_config_sha256)?;
        if let Some(adapter) = &self.adapter_digest {
            normalize_sha256_ref("policy.adapter_digest", adapter)?;
        }
        self.template.validate()?;
        if self.base_family == TrainingBaseFamily::NemoChonkNano {
            super::nemochonk::validate_policy(self)?;
        }
        if self.base_family == TrainingBaseFamily::Glimmer {
            super::TrainingBaseSpec {
                family: self.base_family,
                repo_id: self.base_model_repo.clone(),
                revision: self.base_model_revision.clone(),
                config_sha256: self.base_config_sha256.clone(),
                build_dtype: "bf16".into(),
                proof_base: false,
            }
            .validate()?;
            self.template.glimmer_date()?;
        }
        Ok(())
    }

    /// Check exact compatibility with `expected`, surfacing distinct conflict error variants.
    pub fn check_compatible(&self, expected: &Self) -> Result<(), TrainingContractError> {
        if self.base_family == TrainingBaseFamily::NemoChonkNano
            || expected.base_family == TrainingBaseFamily::NemoChonkNano
        {
            self.validate()?;
            expected.validate()?;
        }
        let actual_repo = normalize_model_id(&self.base_model_repo);
        let expected_repo = normalize_model_id(&expected.base_model_repo);
        let actual_cfg =
            normalize_sha256_hex("policy.base_config_sha256", &self.base_config_sha256)?;
        let expected_cfg = normalize_sha256_hex(
            "expected.policy.base_config_sha256",
            &expected.base_config_sha256,
        )?;
        if self.base_family != expected.base_family
            || actual_repo != expected_repo
            || self.base_model_revision.trim() != expected.base_model_revision.trim()
            || actual_cfg != expected_cfg
        {
            return Err(TrainingContractError::ConflictingBaseIdentity {
                expected: format!(
                    "{:?}:{}@{}({})",
                    expected.base_family,
                    expected_repo,
                    expected.base_model_revision.trim(),
                    expected_cfg
                ),
                found: format!(
                    "{:?}:{}@{}({})",
                    self.base_family,
                    actual_repo,
                    self.base_model_revision.trim(),
                    actual_cfg
                ),
            });
        }

        self.template.check_compatible(&expected.template)?;

        let actual_adapter = self
            .adapter_digest
            .as_deref()
            .map(|d| normalize_sha256_ref("policy.adapter_digest", d))
            .transpose()?;
        let expected_adapter = expected
            .adapter_digest
            .as_deref()
            .map(|d| normalize_sha256_ref("expected.policy.adapter_digest", d))
            .transpose()?;
        if actual_adapter != expected_adapter {
            return Err(TrainingContractError::ConflictingAdapterDigest {
                expected: expected_adapter.unwrap_or_else(|| "none".to_string()),
                found: actual_adapter.unwrap_or_else(|| "none".to_string()),
            });
        }

        if self.policy_version.trim() != expected.policy_version.trim() {
            return Err(TrainingContractError::ConflictingPolicyIdentity {
                expected: expected.policy_version.trim().to_string(),
                found: self.policy_version.trim().to_string(),
            });
        }
        Ok(())
    }

    pub(crate) fn canonical(&self) -> Result<Self, TrainingContractError> {
        Ok(Self {
            policy_version: require_non_empty("policy.policy_version", &self.policy_version)?
                .to_string(),
            base_family: self.base_family,
            base_model_repo: normalize_model_id(&self.base_model_repo),
            base_model_revision: require_non_empty(
                "policy.base_model_revision",
                &self.base_model_revision,
            )?
            .to_string(),
            base_config_sha256: normalize_sha256_hex(
                "policy.base_config_sha256",
                &self.base_config_sha256,
            )?,
            adapter_digest: self
                .adapter_digest
                .as_deref()
                .map(|d| normalize_sha256_ref("policy.adapter_digest", d))
                .transpose()?,
            template: self.template.canonical()?,
        })
    }
}

/// Exact task, suite, grader, fixture, repository state, harness, role, and tool schema identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskIdentity {
    pub task_id: String,
    pub case_identity: String,
    pub lineage_id: String,
    pub suite_id: String,
    pub suite_revision: String,
    pub grader_digest: String,
    pub fixture_digest: String,
    pub repo_state_digest: String,
    pub harness_revision: String,
    pub role_digest: String,
    pub tool_schema_digest: String,
}

impl TaskIdentity {
    /// Validate that every task identifier is non-empty and every digest is valid SHA-256.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        require_non_empty("task.task_id", &self.task_id)?;
        require_non_empty("task.case_identity", &self.case_identity)?;
        require_non_empty("task.lineage_id", &self.lineage_id)?;
        require_non_empty("task.suite_id", &self.suite_id)?;
        require_non_empty("task.suite_revision", &self.suite_revision)?;
        normalize_sha256_hex("task.grader_digest", &self.grader_digest)?;
        normalize_sha256_hex("task.fixture_digest", &self.fixture_digest)?;
        normalize_sha256_hex("task.repo_state_digest", &self.repo_state_digest)?;
        require_non_empty("task.harness_revision", &self.harness_revision)?;
        normalize_sha256_hex("task.role_digest", &self.role_digest)?;
        normalize_sha256_hex("task.tool_schema_digest", &self.tool_schema_digest)?;
        Ok(())
    }

    pub(crate) fn canonical(&self) -> Result<Self, TrainingContractError> {
        Ok(Self {
            task_id: require_non_empty("task.task_id", &self.task_id)?.to_string(),
            case_identity: require_non_empty("task.case_identity", &self.case_identity)?
                .to_string(),
            lineage_id: require_non_empty("task.lineage_id", &self.lineage_id)?.to_string(),
            suite_id: require_non_empty("task.suite_id", &self.suite_id)?.to_string(),
            suite_revision: require_non_empty("task.suite_revision", &self.suite_revision)?
                .to_string(),
            grader_digest: normalize_sha256_ref("task.grader_digest", &self.grader_digest)?,
            fixture_digest: normalize_sha256_ref("task.fixture_digest", &self.fixture_digest)?,
            repo_state_digest: normalize_sha256_ref(
                "task.repo_state_digest",
                &self.repo_state_digest,
            )?,
            harness_revision: require_non_empty("task.harness_revision", &self.harness_revision)?
                .to_string(),
            role_digest: normalize_sha256_ref("task.role_digest", &self.role_digest)?,
            tool_schema_digest: normalize_sha256_ref(
                "task.tool_schema_digest",
                &self.tool_schema_digest,
            )?,
        })
    }
}

/// Sampling support class under which `processed_logprobs` were recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingSupportKind {
    FullSoftmax,
    TopKTopPFiltered,
    Greedy,
    Constrained,
}

/// Exact post-filter sampling support parameters matching the recorded `processed_logprobs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingSupport {
    pub support_kind: SamplingSupportKind,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub presence_penalty_generated_only: bool,
    pub repetition_penalty: f32,
    pub repetition_context: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint_digest: Option<String>,
}

impl SamplingSupport {
    /// Derive the exact [`SamplingSupport`] descriptor from a serving [`Sampling`](crate::Sampling)
    /// policy and optional constraint SHA-256 digest (`SW-7298`).
    ///
    /// - Any active constraint maps to [`SamplingSupportKind::Constrained`].
    /// - Otherwise `temperature <= 0.0` maps to [`SamplingSupportKind::Greedy`] (with `temperature`
    ///   normalized to `0.0`).
    /// - Otherwise `top_k > 0` or `top_p < 1.0` maps to [`SamplingSupportKind::TopKTopPFiltered`].
    /// - Otherwise maps to [`SamplingSupportKind::FullSoftmax`].
    ///
    /// `top_p >= 1.0` (disabled) is normalized to `1.0` to satisfy the `(0, 1]` interchange
    /// invariant.
    pub fn from_sampling(sampling: &crate::Sampling, constraint_digest: Option<String>) -> Self {
        let temperature = if sampling.temperature <= 0.0 {
            0.0
        } else {
            sampling.temperature
        };
        let top_p = if sampling.top_p >= 1.0 {
            1.0
        } else {
            sampling.top_p
        };
        let support_kind = if constraint_digest.is_some() {
            SamplingSupportKind::Constrained
        } else if temperature == 0.0 {
            SamplingSupportKind::Greedy
        } else if sampling.top_k > 0 || top_p < 1.0 {
            SamplingSupportKind::TopKTopPFiltered
        } else {
            SamplingSupportKind::FullSoftmax
        };
        Self {
            support_kind,
            temperature,
            top_p,
            top_k: sampling.top_k,
            presence_penalty: sampling.presence_penalty,
            presence_penalty_generated_only: sampling.presence_penalty_generated_only,
            repetition_penalty: sampling.repetition_penalty,
            repetition_context: sampling.repetition_context,
            constraint_digest,
        }
    }

    /// Validate numerical invariants and support-kind consistency.
    pub fn validate(&self, turn_index: u32) -> Result<(), TrainingContractError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index,
                reason: format!(
                    "sampling_support.temperature ({}) must be finite and >= 0",
                    self.temperature
                ),
            });
        }
        match self.support_kind {
            SamplingSupportKind::Greedy => {
                if self.temperature != 0.0 {
                    return Err(TrainingContractError::InvalidRolloutTurn {
                        turn_index,
                        reason: format!(
                            "greedy sampling_support requires temperature == 0.0, got {}",
                            self.temperature
                        ),
                    });
                }
            }
            SamplingSupportKind::FullSoftmax | SamplingSupportKind::TopKTopPFiltered => {
                if self.temperature <= 0.0 {
                    return Err(TrainingContractError::InvalidRolloutTurn {
                        turn_index,
                        reason: format!(
                            "{:?} sampling_support requires temperature > 0.0, got {}",
                            self.support_kind, self.temperature
                        ),
                    });
                }
            }
            SamplingSupportKind::Constrained => {
                if self.constraint_digest.is_none() {
                    return Err(TrainingContractError::InvalidRolloutTurn {
                        turn_index,
                        reason: "constrained sampling_support requires constraint_digest"
                            .to_string(),
                    });
                }
            }
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index,
                reason: format!(
                    "sampling_support.top_p ({}) must be finite and in (0, 1]",
                    self.top_p
                ),
            });
        }
        if !self.presence_penalty.is_finite() {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index,
                reason: "sampling_support.presence_penalty must be finite".to_string(),
            });
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index,
                reason: format!(
                    "sampling_support.repetition_penalty ({}) must be finite and > 0",
                    self.repetition_penalty
                ),
            });
        }
        if let Some(digest) = &self.constraint_digest {
            normalize_sha256_hex("sampling_support.constraint_digest", digest)?;
        }
        Ok(())
    }
}

/// Content-addressed reference to a tool execution receipt observed during a rollout turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolReceiptRef {
    pub call_id: String,
    pub tool_name: String,
    pub receipt_digest: String,
    pub outcome: String,
}

impl ToolReceiptRef {
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        require_non_empty("tool_receipt.call_id", &self.call_id)?;
        require_non_empty("tool_receipt.tool_name", &self.tool_name)?;
        normalize_sha256_hex("tool_receipt.receipt_digest", &self.receipt_digest)?;
        require_non_empty("tool_receipt.outcome", &self.outcome)?;
        Ok(())
    }
}

// v1 transports token IDs only. A repeated media ID represents a grid of
// frame embeddings, which a text-only training sequence cannot reconstruct.
pub(super) fn glimmer_input_error(ids: &[u32]) -> Option<&'static str> {
    use crate::glimmer::{IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VOCAB_SIZE};
    ids.iter().find_map(|&id| match id {
        IMAGE_TOKEN_ID | VIDEO_TOKEN_ID => {
            Some("unbound Glimmer media placeholder in text-only v1 training input")
        }
        id if id as usize >= VOCAB_SIZE => Some("token outside the Glimmer vocabulary"),
        _ => None,
    })
}

/// One model generation turn inside a multi-turn rollout episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RolloutTurn {
    pub turn_index: u32,
    pub context_epoch: u32,
    pub attempt_id: String,
    pub policy_version: String,
    pub prompt_token_ids: Vec<u32>,
    pub sampled_token_ids: Vec<u32>,
    pub processed_logprobs: Vec<f32>,
    pub sampling_support: SamplingSupport,
    pub action_mask: Vec<u8>,
    #[serde(default)]
    pub tool_receipts: Vec<ToolReceiptRef>,
    pub finish_reason: FinishReason,
}

impl RolloutTurn {
    pub(crate) fn validate_for_policy(
        &self,
        policy: &PolicyIdentity,
    ) -> Result<usize, TrainingContractError> {
        let active = self.validate(&policy.policy_version)?;
        if policy.base_family == TrainingBaseFamily::NemoChonkNano {
            super::nemochonk::validate_turn(self, policy)?;
        }
        if policy.base_family == TrainingBaseFamily::Glimmer {
            let invalid = |reason: &str| TrainingContractError::InvalidRolloutTurn {
                turn_index: self.turn_index,
                reason: reason.into(),
            };
            if let Some(reason) = glimmer_input_error(&self.prompt_token_ids) {
                return Err(invalid(reason));
            }
            if self.action_mask.len() > crate::glimmer::MAX_POSITION_EMBEDDINGS
                || self
                    .sampled_token_ids
                    .iter()
                    .any(|&id| id as usize >= crate::glimmer::VOCAB_SIZE)
            {
                return Err(invalid("Glimmer position or vocabulary limit exceeded"));
            }
        }
        Ok(active)
    }

    /// Validate exact token, logprob, mask, support, and policy-version invariants.
    /// Returns the number of trainable (`action_mask == 1`) tokens in this turn.
    pub fn validate(&self, expected_policy_version: &str) -> Result<usize, TrainingContractError> {
        let idx = self.turn_index;
        if self.attempt_id.trim().is_empty() {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: "attempt_id must not be empty".to_string(),
            });
        }
        let turn_policy = self.policy_version.trim();
        if turn_policy.is_empty() {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: "policy_version must not be empty".to_string(),
            });
        }
        if turn_policy != expected_policy_version.trim() {
            return Err(TrainingContractError::ConflictingPolicyIdentity {
                expected: expected_policy_version.trim().to_string(),
                found: turn_policy.to_string(),
            });
        }
        if self.prompt_token_ids.is_empty() {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: "prompt_token_ids must not be empty".to_string(),
            });
        }
        if self.sampled_token_ids.is_empty() {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: "sampled_token_ids must not be empty".to_string(),
            });
        }
        if self.sampled_token_ids.len() != self.processed_logprobs.len() {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: format!(
                    "sampled_token_ids length ({}) != processed_logprobs length ({})",
                    self.sampled_token_ids.len(),
                    self.processed_logprobs.len()
                ),
            });
        }
        let expected_mask_len = self
            .prompt_token_ids
            .len()
            .checked_add(self.sampled_token_ids.len())
            .ok_or_else(|| TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: "prompt_token_ids + sampled_token_ids length overflow".to_string(),
            })?;
        if self.action_mask.len() != expected_mask_len {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: format!(
                    "action_mask length ({}) != prompt_token_ids.len() + sampled_token_ids.len() ({expected_mask_len})",
                    self.action_mask.len()
                ),
            });
        }
        for (pos, &flag) in self.action_mask.iter().enumerate() {
            if flag != 0 && flag != 1 {
                return Err(TrainingContractError::InvalidRolloutTurn {
                    turn_index: idx,
                    reason: format!("action_mask[{pos}] = {flag} is not 0 or 1"),
                });
            }
        }
        let prompt_len = self.prompt_token_ids.len();
        if let Some((pos, _)) = self.action_mask[..prompt_len]
            .iter()
            .enumerate()
            .find(|(_, &b)| b != 0)
        {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: format!(
                    "action_mask[{pos}] == 1 inside prompt/tool prefix (0..{prompt_len}); prompt and tool output tokens must never be trainable"
                ),
            });
        }
        let trainable_tokens = self.action_mask[prompt_len..]
            .iter()
            .filter(|&&b| b == 1)
            .count();
        if trainable_tokens == 0 {
            return Err(TrainingContractError::InvalidRolloutTurn {
                turn_index: idx,
                reason: "action_mask marks zero trainable tokens in sampled_token_ids range"
                    .to_string(),
            });
        }
        for (j, &lp) in self.processed_logprobs.iter().enumerate() {
            if !lp.is_finite() || lp > 0.0 {
                return Err(TrainingContractError::InvalidRolloutTurn {
                    turn_index: idx,
                    reason: format!("processed_logprobs[{j}] = {lp} must be finite and <= 0.0"),
                });
            }
        }
        self.sampling_support.validate(idx)?;
        for receipt in &self.tool_receipts {
            receipt.validate()?;
        }
        Ok(trainable_tokens)
    }
}

/// Terminal outcome classification of a rollout episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeOutcomeKind {
    Completed,
    BudgetExhausted,
    Cancelled,
    InfrastructureFailure,
    Contaminated,
}

/// Grader-produced reward attestation for one rollout episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardRecord {
    pub score: f64,
    pub passed: bool,
    pub grader_digest: String,
    pub evidence_digest: String,
    pub reproducible: bool,
    pub outcome_kind: EpisodeOutcomeKind,
}

impl RewardRecord {
    pub fn validate(&self, expected_grader_digest: &str) -> Result<(), TrainingContractError> {
        if !self.score.is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: "reward.score".to_string(),
                reason: format!("reward score `{}` must be finite", self.score),
            });
        }
        let actual_grader = normalize_sha256_hex("reward.grader_digest", &self.grader_digest)?;
        let expected_grader = normalize_sha256_hex("task.grader_digest", expected_grader_digest)?;
        if actual_grader != expected_grader {
            return Err(TrainingContractError::InvalidField {
                field: "reward.grader_digest".to_string(),
                reason: format!(
                    "reward.grader_digest `{actual_grader}` disagrees with task.grader_digest `{expected_grader}`"
                ),
            });
        }
        normalize_sha256_hex("reward.evidence_digest", &self.evidence_digest)?;
        Ok(())
    }
}

/// One complete rollout episode with task, policy, multi-turn sampled trajectories, and reward.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RolloutEpisode {
    pub episode_id: String,
    pub attempt_id: String,
    pub group_id: String,
    pub retry_index: u32,
    pub task: TaskIdentity,
    pub policy: PolicyIdentity,
    pub turns: Vec<RolloutTurn>,
    pub reward: RewardRecord,
}

impl RolloutEpisode {
    /// Validate episode metadata, task, policy, reward, and every turn.
    /// Returns total trainable tokens across all turns in this episode.
    pub fn validate(&self) -> Result<usize, TrainingContractError> {
        require_non_empty("episode.episode_id", &self.episode_id)?;
        require_non_empty("episode.attempt_id", &self.attempt_id)?;
        require_non_empty("episode.group_id", &self.group_id)?;
        self.task.validate()?;
        self.policy.validate()?;
        self.reward.validate(&self.task.grader_digest)?;
        if self.turns.is_empty() {
            return Err(TrainingContractError::InvalidField {
                field: "episode.turns".to_string(),
                reason: format!("episode `{}` contains zero turns", self.episode_id),
            });
        }
        let mut prev_turn: Option<u32> = None;
        let mut total_trainable = 0usize;
        for turn in &self.turns {
            if let Some(prev) = prev_turn {
                if turn.turn_index <= prev {
                    return Err(TrainingContractError::InvalidRolloutTurn {
                        turn_index: turn.turn_index,
                        reason: format!(
                            "turn_index {} is not strictly greater than previous turn_index {prev}",
                            turn.turn_index
                        ),
                    });
                }
            }
            prev_turn = Some(turn.turn_index);
            let turn_trainable = turn.validate_for_policy(&self.policy)?;
            total_trainable = total_trainable.saturating_add(turn_trainable);
        }
        Ok(total_trainable)
    }
}

/// Versioned DevWorks rollout interchange bundle (`devworks.rollout_interchange.v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RolloutInterchangeBundle {
    pub schema_version: String,
    pub producer_repo: String,
    pub producer_revision: String,
    pub dataset_manifest_digest: String,
    pub fixture_digest: String,
    pub split: DatasetSplitKind,
    pub permissions: DataPermissionBinding,
    pub episodes: Vec<RolloutEpisode>,
}

/// Validated summary and canonical digest of a [`RolloutInterchangeBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedRolloutBundle {
    pub schema_version: String,
    pub producer_repo: String,
    pub producer_revision: String,
    pub dataset_manifest_digest: String,
    pub fixture_digest: String,
    pub bundle_digest: String,
    pub split: DatasetSplitKind,
    pub episode_count: usize,
    pub turn_count: usize,
    pub trainable_token_count: usize,
}

impl RolloutInterchangeBundle {
    /// Strictly validate schema version, split, declared permission fields, producer provenance,
    /// every episode and turn invariant, and optional expected policy compatibility.
    /// Training ingestion must also verify the permission claim against its trusted authority.
    pub fn validate(
        &self,
        expected_policy: Option<&PolicyIdentity>,
    ) -> Result<ValidatedRolloutBundle, TrainingContractError> {
        if self.schema_version != ROLLOUT_INTERCHANGE_SCHEMA_VERSION {
            return Err(TrainingContractError::SchemaVersionMismatch {
                expected: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                found: self.schema_version.clone(),
            });
        }
        let producer_repo = require_non_empty("producer_repo", &self.producer_repo)?;
        let producer_revision = require_non_empty("producer_revision", &self.producer_revision)?;
        let dataset_manifest_digest =
            normalize_sha256_ref("dataset_manifest_digest", &self.dataset_manifest_digest)?;
        let fixture_digest = normalize_sha256_ref("fixture_digest", &self.fixture_digest)?;

        if self.split == DatasetSplitKind::SealedFinal {
            return Err(TrainingContractError::SealedFinalSplitForbidden);
        }
        self.permissions.validate()?;

        if self.episodes.is_empty() {
            return Err(TrainingContractError::InvalidField {
                field: "episodes".to_string(),
                reason: "rollout interchange bundle must contain at least one episode".to_string(),
            });
        }

        if let Some(expected) = expected_policy {
            expected.validate()?;
        }

        let mut seen_episode_ids = BTreeSet::new();
        let mut turn_count = 0usize;
        let mut trainable_token_count = 0usize;

        for ep in &self.episodes {
            let ep_trainable = ep.validate()?;
            if !seen_episode_ids.insert(ep.episode_id.trim().to_string()) {
                return Err(TrainingContractError::InvalidField {
                    field: "episodes".to_string(),
                    reason: format!("duplicate episode_id `{}`", ep.episode_id),
                });
            }
            if let Some(expected) = expected_policy {
                ep.policy.check_compatible(expected)?;
            }
            turn_count = turn_count.saturating_add(ep.turns.len());
            trainable_token_count = trainable_token_count.saturating_add(ep_trainable);
        }

        let bundle_digest = self.canonical_digest()?;
        Ok(ValidatedRolloutBundle {
            schema_version: self.schema_version.clone(),
            producer_repo: producer_repo.to_string(),
            producer_revision: producer_revision.to_string(),
            dataset_manifest_digest,
            fixture_digest,
            bundle_digest,
            split: self.split,
            episode_count: self.episodes.len(),
            turn_count,
            trainable_token_count,
        })
    }

    /// Deterministic SHA-256 digest (`sha256:<hex>`) covering all canonicalized fields and exact
    /// float bit patterns in this rollout bundle.
    pub fn canonical_digest(&self) -> Result<String, TrainingContractError> {
        #[derive(Serialize)]
        struct CanonicalSamplingSupport {
            support_kind: SamplingSupportKind,
            temperature_bits: u32,
            top_p_bits: u32,
            top_k: usize,
            presence_penalty_bits: u32,
            presence_penalty_generated_only: bool,
            repetition_penalty_bits: u32,
            repetition_context: usize,
            constraint_digest: Option<String>,
        }

        #[derive(Serialize)]
        struct CanonicalTurn<'a> {
            turn_index: u32,
            context_epoch: u32,
            attempt_id: &'a str,
            policy_version: &'a str,
            prompt_token_ids: &'a [u32],
            sampled_token_ids: &'a [u32],
            processed_logprob_bits: Vec<u32>,
            sampling_support: CanonicalSamplingSupport,
            action_mask: &'a [u8],
            tool_receipts: Vec<(&'a str, &'a str, String, &'a str)>,
            finish_reason: FinishReason,
        }

        #[derive(Serialize)]
        struct CanonicalReward {
            score_bits: u64,
            passed: bool,
            grader_digest: String,
            evidence_digest: String,
            reproducible: bool,
            outcome_kind: EpisodeOutcomeKind,
        }

        #[derive(Serialize)]
        struct CanonicalEpisode<'a> {
            episode_id: &'a str,
            attempt_id: &'a str,
            group_id: &'a str,
            retry_index: u32,
            task: TaskIdentity,
            policy: PolicyIdentity,
            turns: Vec<CanonicalTurn<'a>>,
            reward: CanonicalReward,
        }

        #[derive(Serialize)]
        struct CanonicalBundle<'a> {
            schema_version: &'a str,
            producer_repo: &'a str,
            producer_revision: &'a str,
            dataset_manifest_digest: String,
            fixture_digest: String,
            split: DatasetSplitKind,
            permissions: DataPermissionBinding,
            episodes: Vec<CanonicalEpisode<'a>>,
        }

        let mut episodes = Vec::with_capacity(self.episodes.len());
        for ep in &self.episodes {
            let mut turns = Vec::with_capacity(ep.turns.len());
            for t in &ep.turns {
                let mut receipts = Vec::with_capacity(t.tool_receipts.len());
                for r in &t.tool_receipts {
                    receipts.push((
                        r.call_id.trim(),
                        r.tool_name.trim(),
                        normalize_sha256_ref("tool_receipt.receipt_digest", &r.receipt_digest)?,
                        r.outcome.trim(),
                    ));
                }
                let constraint_digest = t
                    .sampling_support
                    .constraint_digest
                    .as_deref()
                    .map(|d| normalize_sha256_ref("sampling_support.constraint_digest", d))
                    .transpose()?;
                turns.push(CanonicalTurn {
                    turn_index: t.turn_index,
                    context_epoch: t.context_epoch,
                    attempt_id: t.attempt_id.trim(),
                    policy_version: t.policy_version.trim(),
                    prompt_token_ids: &t.prompt_token_ids,
                    sampled_token_ids: &t.sampled_token_ids,
                    processed_logprob_bits: t
                        .processed_logprobs
                        .iter()
                        .map(|&v| canonical_f32_bits(v))
                        .collect(),
                    sampling_support: CanonicalSamplingSupport {
                        support_kind: t.sampling_support.support_kind,
                        temperature_bits: canonical_f32_bits(t.sampling_support.temperature),
                        top_p_bits: canonical_f32_bits(t.sampling_support.top_p),
                        top_k: t.sampling_support.top_k,
                        presence_penalty_bits: canonical_f32_bits(
                            t.sampling_support.presence_penalty,
                        ),
                        presence_penalty_generated_only: t
                            .sampling_support
                            .presence_penalty_generated_only,
                        repetition_penalty_bits: canonical_f32_bits(
                            t.sampling_support.repetition_penalty,
                        ),
                        repetition_context: t.sampling_support.repetition_context,
                        constraint_digest,
                    },
                    action_mask: &t.action_mask,
                    tool_receipts: receipts,
                    finish_reason: t.finish_reason,
                });
            }
            episodes.push(CanonicalEpisode {
                episode_id: ep.episode_id.trim(),
                attempt_id: ep.attempt_id.trim(),
                group_id: ep.group_id.trim(),
                retry_index: ep.retry_index,
                task: ep.task.canonical()?,
                policy: ep.policy.canonical()?,
                turns,
                reward: CanonicalReward {
                    score_bits: canonical_f64_bits(ep.reward.score),
                    passed: ep.reward.passed,
                    grader_digest: normalize_sha256_ref(
                        "reward.grader_digest",
                        &ep.reward.grader_digest,
                    )?,
                    evidence_digest: normalize_sha256_ref(
                        "reward.evidence_digest",
                        &ep.reward.evidence_digest,
                    )?,
                    reproducible: ep.reward.reproducible,
                    outcome_kind: ep.reward.outcome_kind,
                },
            });
        }

        let canonical = CanonicalBundle {
            schema_version: &self.schema_version,
            producer_repo: self.producer_repo.trim(),
            producer_revision: self.producer_revision.trim(),
            dataset_manifest_digest: normalize_sha256_ref(
                "dataset_manifest_digest",
                &self.dataset_manifest_digest,
            )?,
            fixture_digest: normalize_sha256_ref("fixture_digest", &self.fixture_digest)?,
            split: self.split,
            permissions: self.permissions.canonical()?,
            episodes,
        };
        canonical_json_sha256_ref("devworks.rollout_interchange.v1.rollout_bundle", &canonical)
    }
}

/// One tokenized, loss-masked supervised LoRA training example.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisedExample {
    pub example_id: String,
    pub task: TaskIdentity,
    pub token_ids: Vec<u32>,
    pub loss_mask: Vec<u8>,
    pub template: TemplateIdentity,
}

impl SupervisedExample {
    /// Validate supervised example invariants and return the number of loss-bearing tokens.
    pub fn validate(&self) -> Result<usize, TrainingContractError> {
        let id = self.example_id.trim();
        if id.is_empty() {
            return Err(TrainingContractError::InvalidSupervisedExample {
                example_id: self.example_id.clone(),
                reason: "example_id must not be empty".to_string(),
            });
        }
        self.task.validate()?;
        self.template.validate()?;
        if self.token_ids.len() < 2 {
            return Err(TrainingContractError::InvalidSupervisedExample {
                example_id: id.to_string(),
                reason: format!(
                    "token_ids length ({}) must be at least 2 for causal next-token loss",
                    self.token_ids.len()
                ),
            });
        }
        if self.loss_mask.len() != self.token_ids.len() {
            return Err(TrainingContractError::InvalidSupervisedExample {
                example_id: id.to_string(),
                reason: format!(
                    "loss_mask length ({}) != token_ids length ({})",
                    self.loss_mask.len(),
                    self.token_ids.len()
                ),
            });
        }
        let mut shifted_targets = 0usize;
        for (pos, &flag) in self.loss_mask.iter().enumerate() {
            if flag != 0 && flag != 1 {
                return Err(TrainingContractError::InvalidSupervisedExample {
                    example_id: id.to_string(),
                    reason: format!("loss_mask[{pos}] = {flag} is not 0 or 1"),
                });
            }
            if pos >= 1 && flag == 1 {
                shifted_targets += 1;
            }
        }
        if shifted_targets == 0 {
            return Err(TrainingContractError::InvalidSupervisedExample {
                example_id: id.to_string(),
                reason: "loss_mask[1..] marks zero trainable shifted causal targets".to_string(),
            });
        }
        Ok(shifted_targets)
    }
}

/// Versioned supervised dataset bundle sharing the same permission, split, and schema contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisedDatasetBundle {
    pub schema_version: String,
    pub producer_repo: String,
    pub producer_revision: String,
    pub dataset_manifest_digest: String,
    pub fixture_digest: String,
    pub split: DatasetSplitKind,
    pub permissions: DataPermissionBinding,
    pub examples: Vec<SupervisedExample>,
}

/// Validated summary and deterministic dataset digest of a [`SupervisedDatasetBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedSupervisedBundle {
    pub schema_version: String,
    pub producer_repo: String,
    pub producer_revision: String,
    pub dataset_manifest_digest: String,
    pub fixture_digest: String,
    pub dataset_digest: String,
    pub split: DatasetSplitKind,
    pub example_count: usize,
    pub supervised_token_count: usize,
}

impl SupervisedDatasetBundle {
    /// Validate schema version, split, permissions, every example, and optional expected template.
    pub fn validate(
        &self,
        expected_template: Option<&TemplateIdentity>,
    ) -> Result<ValidatedSupervisedBundle, TrainingContractError> {
        if self.schema_version != ROLLOUT_INTERCHANGE_SCHEMA_VERSION {
            return Err(TrainingContractError::SchemaVersionMismatch {
                expected: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                found: self.schema_version.clone(),
            });
        }
        let producer_repo = require_non_empty("producer_repo", &self.producer_repo)?;
        let producer_revision = require_non_empty("producer_revision", &self.producer_revision)?;
        let dataset_manifest_digest =
            normalize_sha256_ref("dataset_manifest_digest", &self.dataset_manifest_digest)?;
        let fixture_digest = normalize_sha256_ref("fixture_digest", &self.fixture_digest)?;

        if self.split == DatasetSplitKind::SealedFinal {
            return Err(TrainingContractError::SealedFinalSplitForbidden);
        }
        self.permissions.validate()?;

        if self.examples.is_empty() {
            return Err(TrainingContractError::InvalidField {
                field: "examples".to_string(),
                reason: "supervised dataset bundle must contain at least one example".to_string(),
            });
        }

        if let Some(expected) = expected_template {
            expected.validate()?;
        }

        let mut seen_ids = BTreeSet::new();
        let mut supervised_token_count = 0usize;
        for ex in &self.examples {
            let count = ex.validate()?;
            if !seen_ids.insert(ex.example_id.trim().to_string()) {
                return Err(TrainingContractError::InvalidSupervisedExample {
                    example_id: ex.example_id.clone(),
                    reason: "duplicate example_id".to_string(),
                });
            }
            if let Some(expected) = expected_template {
                ex.template.check_compatible(expected)?;
            }
            supervised_token_count = supervised_token_count.saturating_add(count);
        }

        let dataset_digest = self.dataset_digest()?;
        Ok(ValidatedSupervisedBundle {
            schema_version: self.schema_version.clone(),
            producer_repo: producer_repo.to_string(),
            producer_revision: producer_revision.to_string(),
            dataset_manifest_digest,
            fixture_digest,
            dataset_digest,
            split: self.split,
            example_count: self.examples.len(),
            supervised_token_count,
        })
    }

    /// Deterministic SHA-256 digest (`sha256:<hex>`) of this supervised dataset bundle.
    pub fn dataset_digest(&self) -> Result<String, TrainingContractError> {
        #[derive(Serialize)]
        struct CanonicalExample<'a> {
            example_id: &'a str,
            task: TaskIdentity,
            token_ids: &'a [u32],
            loss_mask: &'a [u8],
            template: TemplateIdentity,
        }

        #[derive(Serialize)]
        struct CanonicalDataset<'a> {
            schema_version: &'a str,
            producer_repo: &'a str,
            producer_revision: &'a str,
            dataset_manifest_digest: String,
            fixture_digest: String,
            split: DatasetSplitKind,
            permissions: DataPermissionBinding,
            examples: Vec<CanonicalExample<'a>>,
        }

        let mut examples = Vec::with_capacity(self.examples.len());
        for ex in &self.examples {
            examples.push(CanonicalExample {
                example_id: ex.example_id.trim(),
                task: ex.task.canonical()?,
                token_ids: &ex.token_ids,
                loss_mask: &ex.loss_mask,
                template: ex.template.canonical()?,
            });
        }

        let canonical = CanonicalDataset {
            schema_version: &self.schema_version,
            producer_repo: self.producer_repo.trim(),
            producer_revision: self.producer_revision.trim(),
            dataset_manifest_digest: normalize_sha256_ref(
                "dataset_manifest_digest",
                &self.dataset_manifest_digest,
            )?,
            fixture_digest: normalize_sha256_ref("fixture_digest", &self.fixture_digest)?,
            split: self.split,
            permissions: self.permissions.canonical()?,
            examples,
        };
        canonical_json_sha256_ref(
            "devworks.rollout_interchange.v1.supervised_bundle",
            &canonical,
        )
    }
}
