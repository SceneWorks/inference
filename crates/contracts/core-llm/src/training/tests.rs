use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde_json::json;

use crate::adapter::{
    validate_peft_adapter_structure, validate_qwen_peft_adapter, LlmAdapterSpec,
    QwenAdapterGeometry, QwenLoraProjection, SafetensorsDType,
};
use crate::output::FinishReason;

use super::*;

fn hex64(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn sha_ref(ch: char) -> String {
    format!("sha256:{}", hex64(ch))
}

fn sample_template() -> TemplateIdentity {
    TemplateIdentity {
        tokenizer_sha256: hex64('1'),
        chat_template_sha256: hex64('2'),
        renderer_id: "qwen4_chat".to_string(),
        renderer_revision: "rev-2026-12".to_string(),
    }
}

fn sample_task() -> TaskIdentity {
    TaskIdentity {
        task_id: "task-alpha".to_string(),
        case_identity: "case-001".to_string(),
        lineage_id: "lin-001".to_string(),
        suite_id: "suite-devworks-core".to_string(),
        suite_revision: "v1.0.0".to_string(),
        grader_digest: sha_ref('a'),
        fixture_digest: sha_ref('b'),
        repo_state_digest: sha_ref('c'),
        harness_revision: "harness-rev-42".to_string(),
        role_digest: sha_ref('d'),
        tool_schema_digest: sha_ref('e'),
    }
}

fn sample_policy(family: TrainingBaseFamily, policy_version: &str) -> PolicyIdentity {
    match family {
        TrainingBaseFamily::Glimmer => panic!("Qwen fixture helper received Glimmer"),
        TrainingBaseFamily::Qwen4Moe => PolicyIdentity {
            policy_version: policy_version.to_string(),
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_repo: QWEN4_OFFICIAL_BASE_REPO.to_string(),
            base_model_revision: QWEN4_OFFICIAL_BASE_REVISION.to_string(),
            base_config_sha256: QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
            adapter_digest: Some(sha_ref('9')),
            template: sample_template(),
        },
        TrainingBaseFamily::Qwen38Dense => PolicyIdentity {
            policy_version: policy_version.to_string(),
            base_family: TrainingBaseFamily::Qwen38Dense,
            base_model_repo: QWEN38_OFFICIAL_BASE_REPO.to_string(),
            base_model_revision: QWEN38_OFFICIAL_BASE_REVISION.to_string(),
            base_config_sha256: QWEN38_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
            adapter_digest: None,
            template: sample_template(),
        },
    }
}

fn sample_permissions() -> DataPermissionBinding {
    DataPermissionBinding {
        training_authorized: true,
        derived_data_authorized: true,
        destination: TrainingDestinationKind::LocalNativeTraining,
        external_use_approved: false,
        permission_digest: sha_ref('f'),
        denied_or_quarantined: false,
    }
}

fn sample_support() -> SamplingSupport {
    SamplingSupport {
        support_kind: SamplingSupportKind::TopKTopPFiltered,
        temperature: 0.7,
        top_p: 0.95,
        top_k: 40,
        presence_penalty: 0.0,
        presence_penalty_generated_only: true,
        repetition_penalty: 1.0,
        repetition_context: 64,
        constraint_digest: None,
    }
}

fn sample_turn(turn_index: u32, policy_version: &str) -> RolloutTurn {
    RolloutTurn {
        turn_index,
        context_epoch: 0,
        attempt_id: format!("att-{turn_index}"),
        policy_version: policy_version.to_string(),
        prompt_token_ids: vec![10, 11, 12, 13],
        sampled_token_ids: vec![20, 21, 22],
        processed_logprobs: vec![-0.4, -0.8, -0.2],
        sampling_support: sample_support(),
        action_mask: vec![0, 0, 0, 0, 1, 1, 1],
        tool_receipts: vec![ToolReceiptRef {
            call_id: format!("call-{turn_index}"),
            tool_name: "read_file".to_string(),
            receipt_digest: sha_ref('7'),
            outcome: "ok".to_string(),
        }],
        finish_reason: FinishReason::Stop,
    }
}

fn sample_episode(
    episode_id: &str,
    group_id: &str,
    family: TrainingBaseFamily,
    policy_version: &str,
    score: f64,
) -> RolloutEpisode {
    let task = sample_task();
    RolloutEpisode {
        episode_id: episode_id.to_string(),
        attempt_id: format!("ep-att-{episode_id}"),
        group_id: group_id.to_string(),
        retry_index: 0,
        policy: sample_policy(family, policy_version),
        turns: vec![
            sample_turn(0, policy_version),
            sample_turn(1, policy_version),
        ],
        reward: RewardRecord {
            score,
            passed: score > 0.5,
            grader_digest: task.grader_digest.clone(),
            evidence_digest: sha_ref('8'),
            reproducible: true,
            outcome_kind: EpisodeOutcomeKind::Completed,
        },
        task,
    }
}

fn sample_rollout_bundle(family: TrainingBaseFamily) -> RolloutInterchangeBundle {
    RolloutInterchangeBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_repo: "SceneWorks/DevWorks".to_string(),
        producer_revision: "deadbeef0123456789".to_string(),
        dataset_manifest_digest: sha_ref('3'),
        fixture_digest: sha_ref('4'),
        split: DatasetSplitKind::Training,
        permissions: sample_permissions(),
        episodes: vec![
            sample_episode("ep-1", "grp-1", family, "pol-v1", 1.0),
            sample_episode("ep-2", "grp-1", family, "pol-v1", 0.0),
        ],
    }
}

fn sample_optimizer() -> OptimizerSpec {
    OptimizerSpec {
        lr: 1e-5,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
        grad_accum_steps: 4,
    }
}

fn sample_grpo_spec() -> GrpoSpec {
    GrpoSpec {
        group_size: 4,
        clip_eps_low: 0.2,
        clip_eps_high: 0.28,
        kl_beta: 0.01,
        reward_std_eps: 1e-8,
        allow_budget_exhausted: false,
    }
}

fn sample_job_spec(family: TrainingBaseFamily) -> NativeTrainingJobSpec {
    let (base, lora) = match family {
        TrainingBaseFamily::Glimmer => panic!("Qwen fixture helper received Glimmer"),
        TrainingBaseFamily::Qwen4Moe => (
            TrainingBaseSpec::official_qwen4(),
            LoraTrainingSpec {
                rank: 8,
                alpha: 16.0,
                use_rslora: false,
                target_modules: vec![
                    "self_attn.q_proj".to_string(),
                    "self_attn.v_proj".to_string(),
                    "mlp.shared_expert.down_proj".to_string(),
                ],
                target_parameters: vec![
                    "mlp.experts.gate_up_proj".to_string(),
                    "mlp.experts.down_proj".to_string(),
                ],
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 42,
            },
        ),
        TrainingBaseFamily::Qwen38Dense => (
            TrainingBaseSpec::official_qwen38(),
            LoraTrainingSpec {
                rank: 8,
                alpha: 16.0,
                use_rslora: true,
                target_modules: vec![
                    "q_proj".to_string(),
                    "v_proj".to_string(),
                    "down_proj".to_string(),
                ],
                target_parameters: Vec::new(),
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 42,
            },
        ),
    };

    NativeTrainingJobSpec {
        schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
        job_id: "job-native-001".to_string(),
        objective: TrainingObjectiveKind::Grpo,
        base,
        lora,
        template: sample_template(),
        dataset_digest: sha_ref('5'),
        interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_revision: "devworks-rev-99".to_string(),
        optimizer: sample_optimizer(),
        grpo: Some(sample_grpo_spec()),
        seed: 2026,
        max_steps: 100,
        max_seq_len: 4096,
        memory_budget_bytes: 32 * 1024 * 1024 * 1024,
    }
}

fn sample_optimizer_safetensors_bytes() -> Vec<u8> {
    let entries = vec![
        SafetensorsWriteEntry {
            name: "adamw.m.layers.0.self_attn.q_proj.lora_A".to_string(),
            dtype: SafetensorsDType::F32,
            shape: vec![2, 4],
            bytes: vec![0u8; 2 * 4 * 4],
        },
        SafetensorsWriteEntry {
            name: "adamw.v.layers.0.self_attn.q_proj.lora_A".to_string(),
            dtype: SafetensorsDType::F32,
            shape: vec![2, 4],
            bytes: vec![0u8; 2 * 4 * 4],
        },
    ];
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "sceneworks.adamw.v1".to_string());
    encode_safetensors(&entries, &meta).unwrap()
}

fn sample_resume_input(policy_version: &str) -> ResumeWriteInput {
    ResumeWriteInput {
        step: 12,
        optimizer_step: 3,
        policy_state: PolicyResumeState {
            policy_version: policy_version.to_string(),
            accepted_groups: 10,
            rejected_groups: 1,
            flat_reward_groups: 2,
            last_committed_group_ids: vec!["grp-10".to_string()],
            last_committed_episode_ids: vec!["ep-19".to_string(), "ep-20".to_string()],
        },
        rng_state: RngResumeState {
            seed: 2026,
            step_cursor: 12,
            draw_counter: 480,
            stream_version: "philox4x32-10.v1".to_string(),
        },
        metrics: TrainingMetricsSnapshot {
            loss: 0.42,
            mean_reward: Some(0.65),
            kl_divergence: Some(0.015),
            grad_norm: 0.88,
            tokens_processed: 12_288,
        },
        optimizer_state_safetensors: sample_optimizer_safetensors_bytes(),
    }
}

fn tiny_qwen38_config_json() -> String {
    json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 4,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "attn_output_gate": true,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "full_attention_interval": 4
        }
    })
    .to_string()
}

fn tiny_qwen4_config_json() -> &'static str {
    include_str!("../../../../llm/testdata/qwen4/tiny/config.json")
}

fn build_payloads_for_targets(
    geometry: &QwenAdapterGeometry,
    targets: &BTreeSet<(usize, QwenLoraProjection)>,
    rank: u32,
    dtype: SafetensorsDType,
) -> Vec<PeftTensorPayload> {
    let mut payloads = Vec::with_capacity(targets.len());
    for &(layer, projection) in targets {
        let (out_features, in_features) = projection.projection_shape(geometry).unwrap();
        let packed_rank = (rank as usize)
            * if projection.is_expert_parameter() {
                geometry.num_experts
            } else {
                1
            };
        let elem_bytes = dtype.byte_size() as usize;
        let a_len = packed_rank * in_features * elem_bytes;
        let b_len = out_features * packed_rank * elem_bytes;
        payloads.push(PeftTensorPayload {
            layer,
            projection,
            dtype,
            rank,
            in_features,
            out_features,
            lora_a_bytes: vec![0x3c; a_len],
            lora_b_bytes: vec![0x00; b_len],
        });
    }
    payloads
}

fn list_dir_filenames(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Rollout & Supervised Interchange Validation
// ---------------------------------------------------------------------------

#[test]
fn rollout_interchange_validates_multi_turn_qwen4_and_qwen38_and_roundtrips_json() {
    for family in [
        TrainingBaseFamily::Qwen4Moe,
        TrainingBaseFamily::Qwen38Dense,
    ] {
        let bundle = sample_rollout_bundle(family);
        let wire = serde_json::to_string(&bundle).unwrap();
        let decoded: RolloutInterchangeBundle = serde_json::from_str(&wire).unwrap();
        assert_eq!(decoded, bundle);

        let expected_policy = sample_policy(family, "pol-v1");
        let validated = decoded.validate(Some(&expected_policy)).unwrap();
        assert_eq!(validated.schema_version, ROLLOUT_INTERCHANGE_SCHEMA_VERSION);
        assert_eq!(validated.episode_count, 2);
        assert_eq!(validated.turn_count, 4);
        assert_eq!(validated.trainable_token_count, 12);
        assert!(validated.bundle_digest.starts_with("sha256:"));
        assert_eq!(validated.bundle_digest, bundle.canonical_digest().unwrap());
    }
}

#[test]
fn rollout_interchange_refuses_wrong_schema_version() {
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.schema_version = "devworks.rollout_interchange.v999".to_string();
    let err = bundle.validate(None).unwrap_err();
    assert!(matches!(
        err,
        TrainingContractError::SchemaVersionMismatch { .. }
    ));
}

#[test]
fn rollout_interchange_refuses_sealed_final_split() {
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.split = DatasetSplitKind::SealedFinal;
    let err = bundle.validate(None).unwrap_err();
    assert_eq!(err, TrainingContractError::SealedFinalSplitForbidden);
}

#[test]
fn rollout_interchange_refuses_unauthorized_or_quarantined_permissions() {
    let cases = [
        {
            let mut p = sample_permissions();
            p.training_authorized = false;
            p
        },
        {
            let mut p = sample_permissions();
            p.derived_data_authorized = false;
            p
        },
        {
            let mut p = sample_permissions();
            p.denied_or_quarantined = true;
            p
        },
        {
            let mut p = sample_permissions();
            p.destination = TrainingDestinationKind::ExternalTraining;
            p.external_use_approved = false;
            p
        },
        {
            let mut p = sample_permissions();
            p.destination = TrainingDestinationKind::PublicDistribution;
            p.external_use_approved = false;
            p
        },
    ];
    for perms in cases {
        let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
        bundle.permissions = perms;
        let err = bundle.validate(None).unwrap_err();
        assert!(
            matches!(err, TrainingContractError::PermissionDenied { .. }),
            "expected PermissionDenied, got {err:?}"
        );
    }
}

#[test]
fn rollout_turn_refuses_mismatched_lengths_invalid_logprobs_and_prompt_mask_leak() {
    // Mismatched sampled_token_ids vs processed_logprobs length
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.episodes[0].turns[0].processed_logprobs.pop();
    assert!(matches!(
        bundle.validate(None).unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { turn_index: 0, .. }
    ));

    // NaN / +inf / positive logprobs
    for bad_lp in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.001] {
        let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
        bundle.episodes[0].turns[1].processed_logprobs[0] = bad_lp;
        assert!(
            matches!(
                bundle.validate(None).unwrap_err(),
                TrainingContractError::InvalidRolloutTurn { turn_index: 1, .. }
            ),
            "bad logprob {bad_lp} must be refused"
        );
    }

    // action_mask marks a prompt/tool prefix token as trainable (1)
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.episodes[0].turns[0].action_mask[2] = 1;
    let err = bundle.validate(None).unwrap_err();
    assert!(matches!(
        err,
        TrainingContractError::InvalidRolloutTurn { turn_index: 0, .. }
    ));
    assert!(err.to_string().contains("prompt/tool prefix"));

    // action_mask marks zero trainable tokens in sampled range
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.episodes[0].turns[0].action_mask = vec![0; 7];
    assert!(matches!(
        bundle.validate(None).unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { turn_index: 0, .. }
    ));

    // action_mask has non-binary byte
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.episodes[0].turns[0].action_mask[5] = 2;
    assert!(matches!(
        bundle.validate(None).unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { turn_index: 0, .. }
    ));

    // Wrong turn policy_version vs episode policy_version
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.episodes[0].turns[1].policy_version = "pol-stale".to_string();
    assert!(matches!(
        bundle.validate(None).unwrap_err(),
        TrainingContractError::ConflictingPolicyIdentity { .. }
    ));

    // Episode policy differs from expected policy
    let bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    let wrong_expected = sample_policy(TrainingBaseFamily::Qwen38Dense, "pol-v1");
    assert!(matches!(
        bundle.validate(Some(&wrong_expected)).unwrap_err(),
        TrainingContractError::ConflictingBaseIdentity { .. }
    ));
}

#[test]
fn supervised_dataset_bundle_validates_and_refuses_sealed_final_and_bad_masks() {
    let example = SupervisedExample {
        example_id: "sft-001".to_string(),
        task: sample_task(),
        token_ids: vec![1, 2, 3, 4, 5],
        loss_mask: vec![0, 0, 1, 1, 1],
        template: sample_template(),
    };
    let mut bundle = SupervisedDatasetBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_repo: "SceneWorks/DevWorks".to_string(),
        producer_revision: "rev-sft-1".to_string(),
        dataset_manifest_digest: sha_ref('a'),
        fixture_digest: sha_ref('b'),
        split: DatasetSplitKind::Training,
        permissions: sample_permissions(),
        examples: vec![example],
    };
    let validated = bundle.validate(Some(&sample_template())).unwrap();
    assert_eq!(validated.example_count, 1);
    assert_eq!(validated.supervised_token_count, 3);
    assert!(validated.dataset_digest.starts_with("sha256:"));

    let mut wrong_tpl = sample_template();
    wrong_tpl.chat_template_sha256 = hex64('9');
    assert!(matches!(
        bundle.validate(Some(&wrong_tpl)).unwrap_err(),
        TrainingContractError::ConflictingTemplateIdentity { .. }
    ));

    bundle.split = DatasetSplitKind::SealedFinal;
    assert_eq!(
        bundle.validate(None).unwrap_err(),
        TrainingContractError::SealedFinalSplitForbidden
    );
}

// ---------------------------------------------------------------------------
// 2. GRPO Group Validation & Deterministic Surrogate Math
// ---------------------------------------------------------------------------

#[test]
fn grpo_group_computes_exact_advantages_and_detects_flat_reward() {
    let eps = vec![
        sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v2", 1.0),
        sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v2", 0.0),
        sample_episode("ep-3", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v2", 1.0),
        sample_episode("ep-4", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v2", 0.0),
    ];
    let cfg = GrpoGroupConfig::default();
    let res = validate_grpo_group(&eps, "pol-v2", &cfg).unwrap();
    match res {
        GrpoGroupEligibility::Eligible {
            group_id,
            advantages,
            mean_reward,
            std_reward,
        } => {
            assert_eq!(group_id, "grp-1");
            assert!((mean_reward - 0.5).abs() < 1e-12);
            assert!((std_reward - 0.5).abs() < 1e-12);
            assert_eq!(advantages.len(), 4);
            assert!((advantages[0] - 1.0).abs() < 1e-12);
            assert!((advantages[1] + 1.0).abs() < 1e-12);
            assert!((advantages[2] - 1.0).abs() < 1e-12);
            assert!((advantages[3] + 1.0).abs() < 1e-12);
        }
        other => panic!("expected Eligible, got {other:?}"),
    }

    // Flat rewards -> FlatReward clean no-update (no NaN!)
    let flat_eps = vec![
        sample_episode(
            "ep-a",
            "grp-flat",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v2",
            1.0,
        ),
        sample_episode(
            "ep-b",
            "grp-flat",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v2",
            1.0,
        ),
    ];
    let flat = validate_grpo_group(&flat_eps, "pol-v2", &cfg).unwrap();
    assert_eq!(
        flat,
        GrpoGroupEligibility::FlatReward {
            group_id: "grp-flat".to_string(),
            mean_reward: 1.0,
        }
    );
}

#[test]
fn grpo_group_refuses_mixed_task_mixed_or_stale_policy_and_bad_outcomes() {
    let cfg = GrpoGroupConfig::default();

    // Mixed task refusal
    let mut mixed_task = vec![
        sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 1.0),
        sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 0.0),
    ];
    mixed_task[1].task.task_id = "task-beta".to_string();
    assert!(matches!(
        validate_grpo_group(&mixed_task, "pol-v1", &cfg).unwrap_err(),
        TrainingContractError::InvalidGrpoGroup { .. }
    ));

    // Stale policy refusal
    let stale = vec![
        sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 1.0),
        sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 0.0),
    ];
    assert!(matches!(
        validate_grpo_group(&stale, "pol-v2", &cfg).unwrap_err(),
        TrainingContractError::ConflictingPolicyIdentity { .. }
    ));

    // Mixed policy adapter digest refusal
    let mut mixed_adapter = vec![
        sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 1.0),
        sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 0.0),
    ];
    mixed_adapter[1].policy.adapter_digest = Some(sha_ref('0'));
    assert!(matches!(
        validate_grpo_group(&mixed_adapter, "pol-v1", &cfg).unwrap_err(),
        TrainingContractError::ConflictingAdapterDigest { .. }
    ));

    // Forbidden outcomes (Cancelled, InfrastructureFailure, Contaminated, BudgetExhausted by default)
    for bad_outcome in [
        EpisodeOutcomeKind::Cancelled,
        EpisodeOutcomeKind::InfrastructureFailure,
        EpisodeOutcomeKind::Contaminated,
        EpisodeOutcomeKind::BudgetExhausted,
    ] {
        let mut eps = vec![
            sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 1.0),
            sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 0.0),
        ];
        eps[1].reward.outcome_kind = bad_outcome;
        assert!(
            matches!(
                validate_grpo_group(&eps, "pol-v1", &cfg).unwrap_err(),
                TrainingContractError::InvalidGrpoGroup { .. }
            ),
            "outcome {bad_outcome:?} must be refused"
        );
    }

    // BudgetExhausted is allowed ONLY when explicitly enabled in config
    let mut budget_eps = vec![
        sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 1.0),
        sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 0.0),
    ];
    budget_eps[1].reward.outcome_kind = EpisodeOutcomeKind::BudgetExhausted;
    let allow_budget = GrpoGroupConfig {
        allow_budget_exhausted: true,
        ..cfg
    };
    assert!(matches!(
        validate_grpo_group(&budget_eps, "pol-v1", &allow_budget).unwrap(),
        GrpoGroupEligibility::Eligible { .. }
    ));

    // Non-reproducible reward refusal
    let mut non_repro = vec![
        sample_episode("ep-1", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 1.0),
        sample_episode("ep-2", "grp-1", TrainingBaseFamily::Qwen4Moe, "pol-v1", 0.0),
    ];
    non_repro[0].reward.reproducible = false;
    assert!(matches!(
        validate_grpo_group(&non_repro, "pol-v1", &cfg).unwrap_err(),
        TrainingContractError::InvalidGrpoGroup { .. }
    ));
}

#[test]
fn grpo_surrogate_and_kl_math_are_exact_and_respect_action_mask() {
    // Ratio == 1 when current == behavior
    let r = importance_ratio(-0.5, -0.5).unwrap();
    assert!((r - 1.0).abs() < 1e-12);

    // Positive advantage with ratio > 1 + clip_eps_high clips cleanly
    let clipped_pos = clipped_surrogate_token_objective(-0.1, -1.0, 2.0, 0.2, 0.2).unwrap();
    assert!(clipped_pos.was_clipped);
    assert!((clipped_pos.clipped_ratio - 1.2).abs() < 1e-12);
    assert!((clipped_pos.surrogate - 2.4).abs() < 1e-12);
    assert!((clipped_pos.loss + 2.4).abs() < 1e-12);

    // Negative advantage with ratio < 1 - clip_eps_low clips cleanly
    let clipped_neg = clipped_surrogate_token_objective(-2.0, -0.5, -1.5, 0.2, 0.2).unwrap();
    assert!(clipped_neg.was_clipped);
    assert!((clipped_neg.clipped_ratio - 0.8).abs() < 1e-12);
    assert!((clipped_neg.surrogate - (-1.2)).abs() < 1e-12);

    // KL is 0 at equality and strictly positive when current != ref
    assert_eq!(kl_penalty_approx(-0.7, -0.7).unwrap(), 0.0);
    assert!(kl_penalty_approx(-0.4, -0.9).unwrap() > 0.0);
    assert!(kl_penalty_approx(-0.9, -0.4).unwrap() > 0.0);

    // Sequence loss ignores mask == 0 entries (even with divergent logprobs on masked-out tokens)
    let summary = grpo_sequence_loss(
        &[-0.1, -0.5, -0.5],
        &[-5.0, -0.5, -0.5],
        Some(&[-5.0, -0.5, -0.5]),
        &[0, 1, 1],
        1.5,
        GrpoLossParams {
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_beta: 0.1,
        },
    )
    .unwrap();
    assert_eq!(summary.trainable_tokens, 2);
    assert_eq!(summary.clipped_fraction, 0.0);
    assert!((summary.mean_kl - 0.0).abs() < 1e-12);
    assert!((summary.total_loss - (-1.5)).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// 3. Native Job Specification & Identity Validation
// ---------------------------------------------------------------------------

#[test]
fn job_spec_validates_qwen4_and_qwen38_and_binds_base_into_identity_digest() {
    let qwen4_job = sample_job_spec(TrainingBaseFamily::Qwen4Moe);
    let qwen38_job = sample_job_spec(TrainingBaseFamily::Qwen38Dense);

    let id4_a = qwen4_job.identity_digest().unwrap();
    let id4_b = qwen4_job.identity_digest().unwrap();
    let id38 = qwen38_job.identity_digest().unwrap();
    assert_eq!(id4_a, id4_b);
    assert_ne!(id4_a, id38);
    assert!(id4_a.starts_with("sha256:"));
    assert!(id38.starts_with("sha256:"));

    // Non-bf16 base refused
    for bad_dtype in ["q4", "q8", "fp16", "f32"] {
        let mut bad = qwen4_job.clone();
        bad.base.build_dtype = bad_dtype.to_string();
        assert!(
            matches!(
                bad.validate().unwrap_err(),
                TrainingContractError::InvalidBaseSpec { .. }
            ),
            "dtype `{bad_dtype}` must be refused"
        );
    }

    // Objective vs GRPO spec consistency
    let mut missing_grpo = qwen4_job.clone();
    missing_grpo.grpo = None;
    assert!(matches!(
        missing_grpo.validate().unwrap_err(),
        TrainingContractError::InvalidJobSpec { .. }
    ));

    let mut sft_with_grpo = qwen4_job.clone();
    sft_with_grpo.objective = TrainingObjectiveKind::SupervisedLora;
    assert!(matches!(
        sft_with_grpo.validate().unwrap_err(),
        TrainingContractError::InvalidJobSpec { .. }
    ));
}

#[test]
fn job_spec_refuses_forbidden_targets_by_name_on_qwen4_and_qwen38() {
    let forbidden = [
        "mlp.gate",
        "self_attn.indexer.q_proj",
        "attn_hyper_connection",
        "model.language_model.ngram_embedding",
        "mtp.layers.0.self_attn.q_proj",
        "model.visual.blocks.0.attn.qkv",
        "embed_tokens",
        "lm_head",
    ];
    for family in [
        TrainingBaseFamily::Qwen4Moe,
        TrainingBaseFamily::Qwen38Dense,
    ] {
        for bad_target in forbidden {
            let mut job = sample_job_spec(family);
            job.lora.target_modules = vec![bad_target.to_string()];
            job.lora.target_parameters.clear();
            let err = job.validate().unwrap_err();
            assert!(
                matches!(
                    &err,
                    TrainingContractError::UnsupportedLoraTarget { target, .. } if target == bad_target
                ),
                "expected UnsupportedLoraTarget naming `{bad_target}`, got {err:?}"
            );
        }
    }

    // Qwen3.8 forbids fused expert target_parameters
    let mut q38_experts = sample_job_spec(TrainingBaseFamily::Qwen38Dense);
    q38_experts.lora.target_parameters = vec!["mlp.experts.down_proj".to_string()];
    assert!(matches!(
        q38_experts.validate().unwrap_err(),
        TrainingContractError::UnsupportedLoraTarget { .. }
    ));

    // Qwen4 forbids placing mlp.experts.* in target_modules instead of target_parameters
    let mut q4_wrong_bucket = sample_job_spec(TrainingBaseFamily::Qwen4Moe);
    q4_wrong_bucket.lora.target_modules = vec!["mlp.experts.down_proj".to_string()];
    q4_wrong_bucket.lora.target_parameters.clear();
    assert!(matches!(
        q4_wrong_bucket.validate().unwrap_err(),
        TrainingContractError::UnsupportedLoraTarget { .. }
    ));
}

// ---------------------------------------------------------------------------
// 4. Separated PEFT Export & Serving Adapter Validation Round-Trip
// ---------------------------------------------------------------------------

#[test]
fn peft_export_qwen38_roundtrips_through_validate_qwen_peft_adapter() {
    let tmp = tempfile::tempdir().unwrap();
    let base_dir = tmp.path().join("qwen38_base");
    fs::create_dir_all(&base_dir).unwrap();
    let cfg_path = base_dir.join("config.json");
    fs::write(&cfg_path, tiny_qwen38_config_json()).unwrap();
    let (geometry, base_cfg_sha) = QwenAdapterGeometry::from_config_path(&cfg_path).unwrap();

    let lora = LoraTrainingSpec {
        rank: 4,
        alpha: 8.0,
        use_rslora: true,
        target_modules: vec![
            "q_proj".to_string(),
            "in_proj_qkv".to_string(),
            "down_proj".to_string(),
        ],
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 7,
    };
    let targets = lora
        .resolve_targets_for_geometry(TrainingBaseFamily::Qwen38Dense, &geometry)
        .unwrap();
    let payloads = build_payloads_for_targets(&geometry, &targets, 4, SafetensorsDType::BF16);

    let peft_dir = tmp.path().join("peft_qwen38");
    let receipt = write_peft_adapter(
        &peft_dir,
        &PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen38Dense,
            base_model_name_or_path: QWEN38_OFFICIAL_BASE_REPO.to_string(),
            base_revision: Some(QWEN38_OFFICIAL_BASE_REVISION.to_string()),
            lora,
        },
        &geometry,
        &payloads,
    )
    .unwrap();

    // PEFT directory MUST contain ONLY adapter_config.json and adapter_model.safetensors
    assert_eq!(
        list_dir_filenames(&peft_dir),
        BTreeSet::from([
            "adapter_config.json".to_string(),
            "adapter_model.safetensors".to_string(),
        ])
    );

    let spec = LlmAdapterSpec::from_source(peft_dir.to_str().unwrap())
        .with_expected_digest(&receipt.adapter_digest)
        .with_expected_base_model(QWEN38_OFFICIAL_BASE_REPO)
        .with_expected_base_config_sha256(&base_cfg_sha);
    let validated = validate_qwen_peft_adapter(&cfg_path, &spec, None).unwrap();
    assert_eq!(validated.identity.adapter_digest, receipt.adapter_digest);
    assert_eq!(validated.identity.config_sha256, receipt.config_sha256);
    assert_eq!(validated.identity.weights_sha256, receipt.weights_sha256);
    assert_eq!(validated.projections.len(), targets.len());
}

#[test]
fn peft_export_qwen4_with_modules_and_expert_parameters_roundtrips_through_adapter_validator() {
    let tmp = tempfile::tempdir().unwrap();
    let base_dir = tmp.path().join("qwen4_tiny");
    fs::create_dir_all(&base_dir).unwrap();
    let cfg_path = base_dir.join("config.json");
    fs::write(&cfg_path, tiny_qwen4_config_json()).unwrap();
    let (geometry, base_cfg_sha) = QwenAdapterGeometry::from_config_path(&cfg_path).unwrap();

    // Case A: BOTH target_modules AND both target_parameters (exercises ParamWrapper base_layer)
    let lora_both = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec![
            "self_attn.q_proj".to_string(),
            "mlp.shared_expert.down_proj".to_string(),
        ],
        target_parameters: vec![
            "layers.2.mlp.experts.gate_up_proj".to_string(),
            "layers.2.mlp.experts.down_proj".to_string(),
        ],
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 11,
    };
    let targets = lora_both
        .resolve_targets_for_geometry(TrainingBaseFamily::Qwen4Moe, &geometry)
        .unwrap();
    assert_eq!(
        peft_expert_stem(2, QwenLoraProjection::MlpExpertsDownProj, &targets),
        "mlp.experts"
    );
    assert_eq!(
        peft_expert_stem(2, QwenLoraProjection::MlpExpertsGateUpProj, &targets),
        "mlp.experts.base_layer"
    );

    let payloads = build_payloads_for_targets(&geometry, &targets, 2, SafetensorsDType::BF16);
    let peft_dir = tmp.path().join("peft_qwen4_both");
    let receipt = write_peft_adapter(
        &peft_dir,
        &PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_name_or_path: QWEN4_OFFICIAL_BASE_REPO.to_string(),
            base_revision: Some(QWEN4_OFFICIAL_BASE_REVISION.to_string()),
            lora: lora_both,
        },
        &geometry,
        &payloads,
    )
    .unwrap();

    assert_eq!(
        list_dir_filenames(&peft_dir),
        BTreeSet::from([
            "adapter_config.json".to_string(),
            "adapter_model.safetensors".to_string(),
        ])
    );

    let spec = LlmAdapterSpec::from_source(peft_dir.to_str().unwrap())
        .with_expected_digest(&receipt.adapter_digest)
        .with_expected_base_model(QWEN4_OFFICIAL_BASE_REPO)
        .with_expected_base_config_sha256(&base_cfg_sha);
    let validated = validate_peft_adapter_structure(&cfg_path, &spec).unwrap();
    assert_eq!(validated.identity.adapter_digest, receipt.adapter_digest);
    assert_eq!(validated.projections.len(), targets.len());

    // Verify packed expert shapes were serialized and validated cleanly.
    let gate_up = validated
        .projections
        .iter()
        .find(|p| p.layer == 2 && p.projection == QwenLoraProjection::MlpExpertsGateUpProj)
        .unwrap();
    assert!(gate_up.lora_a_key.contains("mlp.experts.base_layer.lora_A"));
    let down = validated
        .projections
        .iter()
        .find(|p| p.layer == 2 && p.projection == QwenLoraProjection::MlpExpertsDownProj)
        .unwrap();
    assert!(down.lora_a_key.contains("mlp.experts.lora_A"));

    // Case B: gate_up_proj alone uses `mlp.experts` (not `.base_layer`)
    let lora_single_expert = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: Vec::new(),
        target_parameters: vec!["layers.1.mlp.experts.gate_up_proj".to_string()],
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 13,
    };
    let single_targets = lora_single_expert
        .resolve_targets_for_geometry(TrainingBaseFamily::Qwen4Moe, &geometry)
        .unwrap();
    assert_eq!(
        peft_expert_stem(1, QwenLoraProjection::MlpExpertsGateUpProj, &single_targets),
        "mlp.experts"
    );
    let single_payloads =
        build_payloads_for_targets(&geometry, &single_targets, 2, SafetensorsDType::BF16);
    let peft_single_dir = tmp.path().join("peft_qwen4_single_expert");
    let single_receipt = write_peft_adapter(
        &peft_single_dir,
        &PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_name_or_path: QWEN4_OFFICIAL_BASE_REPO.to_string(),
            base_revision: Some(QWEN4_OFFICIAL_BASE_REVISION.to_string()),
            lora: lora_single_expert,
        },
        &geometry,
        &single_payloads,
    )
    .unwrap();
    let single_spec = LlmAdapterSpec::from_source(peft_single_dir.to_str().unwrap())
        .with_expected_digest(&single_receipt.adapter_digest)
        .with_expected_base_model(QWEN4_OFFICIAL_BASE_REPO)
        .with_expected_base_config_sha256(&base_cfg_sha);
    let single_validated = validate_peft_adapter_structure(&cfg_path, &single_spec).unwrap();
    assert_eq!(single_validated.projections.len(), 1);
    assert!(single_validated.projections[0]
        .lora_a_key
        .contains("layers.1.mlp.experts.lora_A"));
}

#[cfg(feature = "model-inference-proof")]
#[test]
fn peft_export_qwen4_tiny_roundtrips_through_full_validate_qwen_peft_adapter_proof_route() {
    let tmp = tempfile::tempdir().unwrap();
    let base_dir = tmp.path().join("qwen4_proof_base");
    fs::create_dir_all(&base_dir).unwrap();
    let cfg_path = base_dir.join("config.json");
    fs::write(&cfg_path, tiny_qwen4_config_json()).unwrap();
    fs::write(base_dir.join("model.safetensors"), b"tiny-proof-stub").unwrap();
    let base_canon = fs::canonicalize(&base_dir).unwrap();
    crate::adapter::write_qwen4_proof_base(&base_canon, &base_canon).unwrap();
    let (geometry, base_cfg_sha) = QwenAdapterGeometry::from_config_path(&cfg_path).unwrap();

    let lora = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec!["self_attn.v_proj".to_string()],
        target_parameters: vec![
            "layers.2.mlp.experts.gate_up_proj".to_string(),
            "layers.2.mlp.experts.down_proj".to_string(),
        ],
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 19,
    };
    let targets = lora
        .resolve_targets_for_geometry(TrainingBaseFamily::Qwen4Moe, &geometry)
        .unwrap();
    let payloads = build_payloads_for_targets(&geometry, &targets, 2, SafetensorsDType::BF16);

    let peft_dir = tmp.path().join("peft_qwen4_proof");
    let receipt = write_peft_adapter(
        &peft_dir,
        &PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_name_or_path: base_canon.to_str().unwrap().to_string(),
            base_revision: None,
            lora,
        },
        &geometry,
        &payloads,
    )
    .unwrap();

    let spec = LlmAdapterSpec::from_source(peft_dir.to_str().unwrap())
        .with_expected_digest(&receipt.adapter_digest)
        .with_expected_base_model(base_canon.to_str().unwrap())
        .with_expected_base_config_sha256(&base_cfg_sha);
    let validated = validate_qwen_peft_adapter(&cfg_path, &spec, None).unwrap();
    assert_eq!(validated.identity.adapter_digest, receipt.adapter_digest);
    assert_eq!(validated.projections.len(), targets.len());
}

// ---------------------------------------------------------------------------
// 5. Committed Resume Round-Trip & Exhaustive AC2 Refusal Matrix
// ---------------------------------------------------------------------------

fn write_test_peft_and_resume(
    root: &Path,
    job_spec: &NativeTrainingJobSpec,
) -> (PeftExportReceipt, CommittedResumeReceipt) {
    let peft_dir = root.join("peft_out");
    let cfg_sha = hex64('a');
    let wts_sha = hex64('b');
    let adapter_digest = crate::adapter::canonical_adapter_digest(&cfg_sha, &wts_sha).unwrap();
    fs::create_dir_all(&peft_dir).unwrap();
    let peft_receipt = PeftExportReceipt {
        peft_dir,
        config_sha256: cfg_sha,
        weights_sha256: wts_sha,
        adapter_digest,
    };
    let resume_dir = root.join("resume_step_12");
    let resume_receipt = write_committed_resume(
        &resume_dir,
        job_spec,
        &peft_receipt,
        &sample_resume_input("pol-v3"),
    )
    .unwrap();
    (peft_receipt, resume_receipt)
}

#[test]
fn checkpoint_output_pair_requires_two_new_disjoint_paths() {
    let root = tempfile::tempdir().unwrap();
    let peft = root.path().join("peft");
    let resume = root.path().join("resume");
    ensure_new_checkpoint_dirs(&peft, &resume).unwrap();
    assert!(!peft.exists() && !resume.exists());
    assert!(ensure_new_checkpoint_dirs(&peft, &peft.join("resume")).is_err());
    std::fs::create_dir(&resume).unwrap();
    assert!(ensure_new_checkpoint_dirs(&peft, &resume).is_err());
    assert!(!peft.exists());
    std::fs::remove_dir(&resume).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.path().join("missing"), &resume).unwrap();
        assert!(ensure_new_checkpoint_dirs(&peft, &resume).is_err());
        assert!(resume.symlink_metadata().unwrap().is_symlink());
        assert!(!peft.exists());
    }
}

#[test]
fn resume_refuses_overlapping_or_nested_peft_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let job = sample_job_spec(TrainingBaseFamily::Qwen4Moe);
    let peft_dir = tmp.path().join("artifacts/peft");
    fs::create_dir_all(&peft_dir).unwrap();
    let cfg_sha = hex64('a');
    let wts_sha = hex64('b');
    let receipt = PeftExportReceipt {
        peft_dir: peft_dir.clone(),
        config_sha256: cfg_sha.clone(),
        weights_sha256: wts_sha.clone(),
        adapter_digest: crate::adapter::canonical_adapter_digest(&cfg_sha, &wts_sha).unwrap(),
    };
    let input = sample_resume_input("pol-v1");

    // Same dir
    assert!(matches!(
        write_committed_resume(&peft_dir, &job, &receipt, &input).unwrap_err(),
        TrainingContractError::OverlappingArtifactDirectories { .. }
    ));
    // Resume nested inside PEFT dir
    assert!(matches!(
        write_committed_resume(&peft_dir.join("resume"), &job, &receipt, &input).unwrap_err(),
        TrainingContractError::OverlappingArtifactDirectories { .. }
    ));
    // PEFT nested inside Resume dir
    assert!(matches!(
        write_committed_resume(&tmp.path().join("artifacts"), &job, &receipt, &input).unwrap_err(),
        TrainingContractError::OverlappingArtifactDirectories { .. }
    ));
}

#[test]
fn committed_resume_roundtrips_cleanly_and_contains_exact_expected_files() {
    let tmp = tempfile::tempdir().unwrap();
    let job = sample_job_spec(TrainingBaseFamily::Qwen4Moe);
    let (peft_receipt, resume_receipt) = write_test_peft_and_resume(tmp.path(), &job);

    assert_eq!(
        list_dir_filenames(&resume_receipt.resume_dir),
        BTreeSet::from([
            RESUME_STATE_FILENAME.to_string(),
            RESUME_OPTIMIZER_FILENAME.to_string(),
            RESUME_POLICY_FILENAME.to_string(),
            RESUME_COMPLETE_FILENAME.to_string(),
        ])
    );

    let validated = read_and_validate_resume(&resume_receipt.resume_dir, &job).unwrap();
    assert_eq!(validated.state.status, CheckpointStatus::Committed);
    assert_eq!(validated.state.step, 12);
    assert_eq!(validated.state.optimizer_step, 3);
    assert_eq!(validated.state.policy_version, "pol-v3");
    assert_eq!(validated.state.adapter_digest, peft_receipt.adapter_digest);
    assert_eq!(
        validated.manifest.checkpoint_digest,
        resume_receipt.checkpoint_digest
    );
    assert_eq!(validated.optimizer_header.tensors.len(), 2);

    // Pinned validation succeeds with matching pins
    let pinned = read_and_validate_resume_with_pins(
        &resume_receipt.resume_dir,
        &job,
        Some(&resume_receipt.checkpoint_digest),
        Some(&peft_receipt.adapter_digest),
    )
    .unwrap();
    assert_eq!(
        pinned.state.job_identity_digest,
        resume_receipt.job_identity_digest
    );
}

#[test]
fn resume_refuses_every_ac2_identity_conflict() {
    let tmp = tempfile::tempdir().unwrap();
    let job = sample_job_spec(TrainingBaseFamily::Qwen4Moe);
    let (_peft_receipt, resume_receipt) = write_test_peft_and_resume(tmp.path(), &job);
    let dir = &resume_receipt.resume_dir;

    // 1. Conflicting base model (Qwen3.8 vs Qwen4)
    let mut wrong_base = sample_job_spec(TrainingBaseFamily::Qwen38Dense);
    wrong_base.job_id = job.job_id.clone();
    wrong_base.dataset_digest = job.dataset_digest.clone();
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_base).unwrap_err(),
        TrainingContractError::ConflictingBaseIdentity { .. }
    ));

    // 2. Conflicting tokenizer SHA-256
    let mut wrong_tok = job.clone();
    wrong_tok.template.tokenizer_sha256 = hex64('f');
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_tok).unwrap_err(),
        TrainingContractError::ConflictingTokenizerIdentity { .. }
    ));

    // 3. Conflicting chat template SHA-256 & renderer revision
    let mut wrong_tpl = job.clone();
    wrong_tpl.template.chat_template_sha256 = hex64('e');
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_tpl).unwrap_err(),
        TrainingContractError::ConflictingTemplateIdentity { .. }
    ));
    let mut wrong_renderer = job.clone();
    wrong_renderer.template.renderer_revision = "rev-other".to_string();
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_renderer).unwrap_err(),
        TrainingContractError::ConflictingTemplateIdentity { .. }
    ));

    // 4. Conflicting dataset/rollout digest
    let mut wrong_dataset = job.clone();
    wrong_dataset.dataset_digest = sha_ref('6');
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_dataset).unwrap_err(),
        TrainingContractError::ConflictingDatasetIdentity { .. }
    ));

    // 5. Conflicting job_id or hyperparameter (lr / seed)
    let mut wrong_job_id = job.clone();
    wrong_job_id.job_id = "job-different".to_string();
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_job_id).unwrap_err(),
        TrainingContractError::ConflictingJobIdentity { .. }
    ));
    let mut wrong_lr = job.clone();
    wrong_lr.optimizer.lr = 2e-5;
    assert!(matches!(
        read_and_validate_resume(dir, &wrong_lr).unwrap_err(),
        TrainingContractError::ConflictingJobIdentity { .. }
    ));

    // 6. Conflicting checkpoint digest pin
    assert!(matches!(
        read_and_validate_resume_with_pins(dir, &job, Some(&sha_ref('0')), None).unwrap_err(),
        TrainingContractError::ConflictingCheckpointDigest { .. }
    ));

    // 7. Conflicting adapter digest pin
    assert!(matches!(
        read_and_validate_resume_with_pins(dir, &job, None, Some(&sha_ref('0'))).unwrap_err(),
        TrainingContractError::ConflictingAdapterDigest { .. }
    ));
}

#[test]
fn resume_refuses_partial_corrupt_uncommitted_cancelled_and_symlink_checkpoints() {
    let job = sample_job_spec(TrainingBaseFamily::Qwen4Moe);

    // A. Missing complete.json (uncommitted / partial crash)
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        fs::remove_file(receipt.resume_dir.join(RESUME_COMPLETE_FILENAME)).unwrap();
        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::IncompleteCheckpoint { .. }
        ));
    }

    // B. Missing required file (optimizer_state.safetensors deleted)
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        fs::remove_file(receipt.resume_dir.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::IncompleteCheckpoint { .. }
        ));
    }

    // C. Truncated optimizer file (size mismatch)
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        let opt_path = receipt.resume_dir.join(RESUME_OPTIMIZER_FILENAME);
        let mut bytes = fs::read(&opt_path).unwrap();
        bytes.truncate(bytes.len() / 2);
        fs::write(&opt_path, bytes).unwrap();
        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::CorruptCheckpoint { .. }
        ));
    }

    // D. Same-length bit flip in optimizer file (SHA-256 mismatch)
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        let opt_path = receipt.resume_dir.join(RESUME_OPTIMIZER_FILENAME);
        let mut bytes = fs::read(&opt_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&opt_path, bytes).unwrap();
        let err = read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err();
        assert!(matches!(
            err,
            TrainingContractError::CorruptCheckpoint { .. }
        ));
        assert!(err.to_string().contains("SHA-256 mismatch"));
    }

    // E. Tampered checkpoint_digest inside complete.json
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        let complete_path = receipt.resume_dir.join(RESUME_COMPLETE_FILENAME);
        let mut manifest: ResumeManifest =
            serde_json::from_slice(&fs::read(&complete_path).unwrap()).unwrap();
        manifest.checkpoint_digest = sha_ref('0');
        fs::write(
            &complete_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::ConflictingCheckpointDigest { .. }
        ));
    }

    // F. Unexpected extra file injected into resume bundle
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        fs::write(receipt.resume_dir.join("stray.tmp"), b"garbage").unwrap();
        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::CorruptCheckpoint { .. }
        ));
    }

    // G. Explicitly Cancelled checkpoint cannot resume
    {
        let tmp = tempfile::tempdir().unwrap();
        let peft_dir = tmp.path().join("peft_cancelled");
        fs::create_dir_all(&peft_dir).unwrap();
        let cfg_sha = hex64('a');
        let wts_sha = hex64('b');
        let peft_receipt = PeftExportReceipt {
            peft_dir,
            config_sha256: cfg_sha.clone(),
            weights_sha256: wts_sha.clone(),
            adapter_digest: crate::adapter::canonical_adapter_digest(&cfg_sha, &wts_sha).unwrap(),
        };
        let cancelled_dir = tmp.path().join("resume_cancelled");
        write_cancelled_resume(
            &cancelled_dir,
            &job,
            &peft_receipt,
            &sample_resume_input("pol-v3"),
        )
        .unwrap();
        assert!(matches!(
            read_and_validate_resume(&cancelled_dir, &job).unwrap_err(),
            TrainingContractError::NonResumableCheckpointStatus {
                status: CheckpointStatus::Cancelled,
                ..
            }
        ));
    }

    // H. Explicit `Partial` status inside an otherwise valid manifest is still refused
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        let state_path = receipt.resume_dir.join(RESUME_STATE_FILENAME);
        let mut state: ResumeState =
            serde_json::from_slice(&fs::read(&state_path).unwrap()).unwrap();
        state.status = CheckpointStatus::Partial;
        let new_state_bytes = serde_json::to_vec_pretty(&state).unwrap();
        fs::write(&state_path, &new_state_bytes).unwrap();

        let complete_path = receipt.resume_dir.join(RESUME_COMPLETE_FILENAME);
        let mut manifest: ResumeManifest =
            serde_json::from_slice(&fs::read(&complete_path).unwrap()).unwrap();
        manifest.files.insert(
            RESUME_STATE_FILENAME.to_string(),
            ManifestFileEntry {
                size_bytes: new_state_bytes.len() as u64,
                sha256: sha256_bytes_hex(&new_state_bytes),
            },
        );
        manifest.checkpoint_digest =
            compute_checkpoint_digest(&manifest.schema_version, &manifest.files).unwrap();
        fs::write(
            &complete_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::NonResumableCheckpointStatus {
                status: CheckpointStatus::Partial,
                ..
            }
        ));
    }

    // I. Symlink inside resume bundle is refused (Unix)
    #[cfg(unix)]
    {
        let tmp = tempfile::tempdir().unwrap();
        let (_, receipt) = write_test_peft_and_resume(tmp.path(), &job);
        let outside = tmp.path().join("outside_policy.json");
        let policy_path = receipt.resume_dir.join(RESUME_POLICY_FILENAME);
        fs::rename(&policy_path, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &policy_path).unwrap();
        assert!(matches!(
            read_and_validate_resume(&receipt.resume_dir, &job).unwrap_err(),
            TrainingContractError::SymlinkNotAllowed { .. }
        ));
    }
}

// ---------------------------------------------------------------------------
// 6. Review Regression Coverage (Paths, Symlinks, Pre-Commit PEFT, Overflow, Causal/Cancel)
// ---------------------------------------------------------------------------

static TEST_CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct CwdGuard {
    previous: std::path::PathBuf,
}

impl CwdGuard {
    fn enter(target: &Path) -> Self {
        let previous = std::env::current_dir().unwrap();
        std::env::set_current_dir(target).unwrap();
        Self { previous }
    }
}

impl Drop for CwdGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.previous);
    }
}

#[test]
fn empty_paths_rejected_and_single_component_relative_paths_stage_in_cwd() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg_path = tmp.path().join("config.json");
    fs::write(&cfg_path, tiny_qwen38_config_json()).unwrap();
    let (geometry, _) = QwenAdapterGeometry::from_config_path(&cfg_path).unwrap();

    let lora = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec!["q_proj".to_string()],
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 5,
    };
    let targets = lora
        .resolve_targets_for_geometry(TrainingBaseFamily::Qwen38Dense, &geometry)
        .unwrap();
    let payloads = build_payloads_for_targets(&geometry, &targets, 2, SafetensorsDType::BF16);
    let export_cfg = PeftExportConfig {
        base_family: TrainingBaseFamily::Qwen38Dense,
        base_model_name_or_path: QWEN38_OFFICIAL_BASE_REPO.to_string(),
        base_revision: Some(QWEN38_OFFICIAL_BASE_REVISION.to_string()),
        lora,
    };

    // Empty / whitespace paths refused up front
    for empty in [Path::new(""), Path::new("   ")] {
        assert!(matches!(
            write_peft_adapter(empty, &export_cfg, &geometry, &payloads).unwrap_err(),
            TrainingContractError::InvalidField { .. }
        ));
        assert!(matches!(
            ensure_disjoint_artifact_dirs(empty, Path::new("resume_rel")).unwrap_err(),
            TrainingContractError::InvalidField { .. }
        ));
        assert!(matches!(
            ensure_disjoint_artifact_dirs(Path::new("peft_rel"), empty).unwrap_err(),
            TrainingContractError::InvalidField { .. }
        ));
    }

    // Single-component relative paths stage cleanly inside cwd (`.`)
    let _lock = TEST_CWD_LOCK.lock().unwrap();
    let work = tempfile::tempdir().unwrap();
    let _cwd = CwdGuard::enter(work.path());

    let peft_receipt =
        write_peft_adapter(Path::new("rel_peft"), &export_cfg, &geometry, &payloads).unwrap();
    assert_eq!(
        list_dir_filenames(Path::new("rel_peft")),
        BTreeSet::from([
            "adapter_config.json".to_string(),
            "adapter_model.safetensors".to_string(),
        ])
    );

    let job = sample_job_spec(TrainingBaseFamily::Qwen38Dense);
    assert!(matches!(
        write_committed_resume(
            Path::new(""),
            &job,
            &peft_receipt,
            &sample_resume_input("pol-rel"),
        )
        .unwrap_err(),
        TrainingContractError::InvalidField { .. }
    ));

    let resume_receipt = write_committed_resume(
        Path::new("rel_resume"),
        &job,
        &peft_receipt,
        &sample_resume_input("pol-rel"),
    )
    .unwrap();
    let validated = read_and_validate_resume(&resume_receipt.resume_dir, &job).unwrap();
    assert_eq!(validated.state.adapter_digest, peft_receipt.adapter_digest);
}

#[cfg(unix)]
#[test]
fn disjoint_check_resolves_symlinks_and_dangling_symlinks_before_parent_traversal() {
    let tmp = tempfile::tempdir().unwrap();
    let sub = tmp.path().join("sub");
    let nested = sub.join("nested");
    let peft = sub.join("peft");
    fs::create_dir_all(&nested).unwrap();
    fs::create_dir_all(&peft).unwrap();

    // `link -> sub/nested`, so `link/../peft` traverses through the symlink target to `sub/peft`!
    let link = tmp.path().join("link");
    std::os::unix::fs::symlink(&nested, &link).unwrap();
    let disguised_resume = link.join("..").join("peft");
    assert!(matches!(
        ensure_disjoint_artifact_dirs(&peft, &disguised_resume).unwrap_err(),
        TrainingContractError::OverlappingArtifactDirectories { .. }
    ));

    // Sibling through the same symlink does NOT overlap `sub/peft`.
    let sibling_resume = link.join("..").join("resume_ok");
    ensure_disjoint_artifact_dirs(&peft, &sibling_resume).unwrap();

    // Dangling symlink pointing inside `peft` (target leaf does not exist yet) must be refused!
    let dangling = tmp.path().join("dangling_resume");
    std::os::unix::fs::symlink(peft.join("nested_future"), &dangling).unwrap();
    assert!(matches!(
        ensure_disjoint_artifact_dirs(&peft, &dangling).unwrap_err(),
        TrainingContractError::OverlappingArtifactDirectories { .. }
    ));

    // Symlink loop fails closed with Io error.
    let loop_a = tmp.path().join("loop_a");
    let loop_b = tmp.path().join("loop_b");
    std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
    std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
    assert!(matches!(
        ensure_disjoint_artifact_dirs(&peft, &loop_a).unwrap_err(),
        TrainingContractError::Io { .. }
    ));
}

#[test]
fn peft_export_trims_target_and_pattern_keys_and_rejects_unmatched_patterns_pre_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg_path = tmp.path().join("config.json");
    fs::write(&cfg_path, tiny_qwen38_config_json()).unwrap();
    let (geometry, base_cfg_sha) = QwenAdapterGeometry::from_config_path(&cfg_path).unwrap();

    // Whitespace-padded targets and pattern keys normalize cleanly.
    let mut rank_pattern = BTreeMap::new();
    rank_pattern.insert("  q_proj  ".to_string(), 4);
    let mut alpha_pattern = BTreeMap::new();
    alpha_pattern.insert(" q_proj ".to_string(), 12.0);
    let padded_lora = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec![" q_proj ".to_string()],
        target_parameters: Vec::new(),
        rank_pattern,
        alpha_pattern,
        init_seed: 9,
    };
    let targets = padded_lora
        .resolve_targets_for_geometry(TrainingBaseFamily::Qwen38Dense, &geometry)
        .unwrap();
    let payloads = build_payloads_for_targets(&geometry, &targets, 4, SafetensorsDType::BF16);
    let peft_dir = tmp.path().join("peft_trimmed");
    let receipt = write_peft_adapter(
        &peft_dir,
        &PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen38Dense,
            base_model_name_or_path: QWEN38_OFFICIAL_BASE_REPO.to_string(),
            base_revision: Some(QWEN38_OFFICIAL_BASE_REVISION.to_string()),
            lora: padded_lora,
        },
        &geometry,
        &payloads,
    )
    .unwrap();
    let spec = LlmAdapterSpec::from_source(peft_dir.to_str().unwrap())
        .with_expected_digest(&receipt.adapter_digest)
        .with_expected_base_model(QWEN38_OFFICIAL_BASE_REPO)
        .with_expected_base_config_sha256(&base_cfg_sha);
    let validated = validate_qwen_peft_adapter(&cfg_path, &spec, None).unwrap();
    assert_eq!(validated.projections[0].rank, 4);
    assert_eq!(validated.projections[0].lora_alpha, 12.0);

    // Duplicate trimmed rank_pattern keys refused.
    let mut dup_rank = BTreeMap::new();
    dup_rank.insert("q_proj".to_string(), 2);
    dup_rank.insert(" q_proj ".to_string(), 4);
    let dup_lora = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec!["q_proj".to_string()],
        target_parameters: Vec::new(),
        rank_pattern: dup_rank,
        alpha_pattern: BTreeMap::new(),
        init_seed: 9,
    };
    assert!(matches!(
        dup_lora
            .validate(TrainingBaseFamily::Qwen38Dense)
            .unwrap_err(),
        TrainingContractError::InvalidLoraSpec { .. }
    ));

    // Unmatched alpha_pattern key is caught pre-commit via `resolve_projections` and leaves no dir.
    let mut unmatched_alpha = BTreeMap::new();
    unmatched_alpha.insert("k_proj".to_string(), 16.0);
    let bad_lora = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec!["q_proj".to_string()],
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: unmatched_alpha,
        init_seed: 9,
    };
    let bad_payloads = build_payloads_for_targets(&geometry, &targets, 2, SafetensorsDType::BF16);
    let bad_dir = tmp.path().join("peft_unmatched_pattern");
    assert!(matches!(
        write_peft_adapter(
            &bad_dir,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen38Dense,
                base_model_name_or_path: QWEN38_OFFICIAL_BASE_REPO.to_string(),
                base_revision: Some(QWEN38_OFFICIAL_BASE_REVISION.to_string()),
                lora: bad_lora,
            },
            &geometry,
            &bad_payloads,
        )
        .unwrap_err(),
        TrainingContractError::PeftExportFailed { .. }
    ));
    assert!(
        !bad_dir.exists(),
        "failed pre-commit export must not leave a committed directory behind"
    );
}

#[test]
fn grpo_math_handles_extreme_reward_scales_without_overflow_and_fails_closed_on_non_finite() {
    // `[1e200, -1e200]` must NOT overflow variance or misclassify as FlatReward
    let (advs, mean, std) = compute_group_advantages(&[1e200, -1e200], 1e-8)
        .unwrap()
        .expect("extreme symmetric rewards must be eligible, not FlatReward");
    assert_eq!(mean, 0.0);
    assert!((std - 1e200).abs() <= 1e186);
    assert!((advs[0] - 1.0).abs() < 1e-12);
    assert!((advs[1] + 1.0).abs() < 1e-12);

    let cfg = GrpoGroupConfig::default();
    let extreme_eps = vec![
        sample_episode(
            "ep-x1",
            "grp-x",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v1",
            1e200,
        ),
        sample_episode(
            "ep-x2",
            "grp-x",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v1",
            -1e200,
        ),
    ];
    assert!(matches!(
        validate_grpo_group(&extreme_eps, "pol-v1", &cfg).unwrap(),
        GrpoGroupEligibility::Eligible { .. }
    ));

    // `[1e308, 1e308]` must stay finite (no sum overflow to +inf) and classify as FlatReward
    let flat_max_eps = vec![
        sample_episode(
            "ep-m1",
            "grp-m",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v1",
            1e308,
        ),
        sample_episode(
            "ep-m2",
            "grp-m",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v1",
            1e308,
        ),
    ];
    match validate_grpo_group(&flat_max_eps, "pol-v1", &cfg).unwrap() {
        GrpoGroupEligibility::FlatReward { mean_reward, .. } => {
            assert!(mean_reward.is_finite());
            assert!((mean_reward - 1e308).abs() <= 1e294);
        }
        other => panic!("expected FlatReward with finite mean_reward, got {other:?}"),
    }

    // Extreme guarded ratio * advantage overflow fails closed instead of producing inf
    assert!(matches!(
        clipped_surrogate_token_objective(-0.1, -500.0, 1e305, 0.2, 0.2).unwrap_err(),
        TrainingContractError::InvalidField { field, .. } if field == "surrogate"
    ));

    // Extreme kl_beta * mean_kl overflow in grpo_sequence_loss fails closed
    assert!(matches!(
        grpo_sequence_loss(
            &[-0.1, -0.1],
            &[-0.1, -0.1],
            Some(&[-10.0, -10.0]),
            &[1, 1],
            1.0,
            GrpoLossParams {
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 1e308,
            },
        )
        .unwrap_err(),
        TrainingContractError::InvalidField { field, .. } if field == "total_loss"
    ));
}

#[test]
fn rollout_empty_prompt_supervised_index_zero_only_and_cancelled_turn_refused() {
    // 1. Empty prompt_token_ids refused in RolloutTurn::validate
    let mut bundle = sample_rollout_bundle(TrainingBaseFamily::Qwen4Moe);
    bundle.episodes[0].turns[0].prompt_token_ids.clear();
    bundle.episodes[0].turns[0].action_mask = vec![1, 1, 1];
    let err = bundle.validate(None).unwrap_err();
    assert!(matches!(
        err,
        TrainingContractError::InvalidRolloutTurn { turn_index: 0, .. }
    ));
    assert!(err.to_string().contains("prompt_token_ids"));

    // 2. SupervisedExample with loss_mask[0] == 1 only (zero shifted targets in 1..) refused
    let zero_shifted = SupervisedExample {
        example_id: "sft-idx0-only".to_string(),
        task: sample_task(),
        token_ids: vec![10, 20, 30],
        loss_mask: vec![1, 0, 0],
        template: sample_template(),
    };
    assert!(matches!(
        zero_shifted.validate().unwrap_err(),
        TrainingContractError::InvalidSupervisedExample { .. }
    ));

    // Shifted target at index >= 1 succeeds and reports shifted target count
    let valid_shifted = SupervisedExample {
        example_id: "sft-shifted-ok".to_string(),
        task: sample_task(),
        token_ids: vec![10, 20, 30],
        loss_mask: vec![1, 1, 0],
        template: sample_template(),
    };
    assert_eq!(valid_shifted.validate().unwrap(), 1);

    // 3. Turn with finish_reason == FinishReason::Cancelled refused by validate_grpo_group
    let mut cancelled_turn_eps = vec![
        sample_episode(
            "ep-c1",
            "grp-c",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v1",
            1.0,
        ),
        sample_episode(
            "ep-c2",
            "grp-c",
            TrainingBaseFamily::Qwen4Moe,
            "pol-v1",
            0.0,
        ),
    ];
    cancelled_turn_eps[0].turns[1].finish_reason = FinishReason::Cancelled;
    let err = validate_grpo_group(&cancelled_turn_eps, "pol-v1", &GrpoGroupConfig::default())
        .unwrap_err();
    assert!(matches!(
        err,
        TrainingContractError::InvalidGrpoGroup { .. }
    ));
    assert!(err.to_string().contains("cancelled"));
}

#[test]
fn processed_logprobs_reference_matches_filtered_penalized_and_constrained_sampling() {
    use crate::{Constraint, JsonSchema, Sampling};

    let raw = vec![1.2f32, -0.5, 2.7, 0.3, 2.7, -1.8, 0.9, 1.9, -0.1, 0.4];
    let history = vec![2i32, 7, 2, 1, 0];

    // 1. Greedy (temperature == 0.0): point mass on lowest-index argmax (logprob == 0.0).
    let greedy = Sampling::greedy();
    let (tok, lp) = sample_processed_with_logprob(&raw, &[], &greedy, 0, None, || {
        panic!("greedy must not draw from RNG")
    })
    .unwrap();
    assert_eq!(
        tok, 2,
        "tie between index 2 and 4 must break to lowest index"
    );
    assert_eq!(lp, 0.0);
    let greedy_dist = processed_log_probs_f64(&raw, &[], &greedy, 0, None).unwrap();
    assert_eq!(greedy_dist[2], 0.0);
    assert!(greedy_dist[4].is_infinite() && greedy_dist[4].is_sign_negative());

    // 2. Full softmax, top-k, top-p, top-k+top-p, penalties (full & generated-only), and constraint.
    let cases: Vec<(&str, Sampling, usize, Option<Vec<bool>>)> = vec![
        (
            "full_softmax",
            Sampling {
                temperature: 0.8,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: false,
                repetition_penalty: 1.0,
                repetition_context: 0,
            },
            0,
            None,
        ),
        (
            "top_k_only",
            Sampling {
                temperature: 0.7,
                top_p: 1.0,
                top_k: 4,
                ..Sampling::default()
            },
            0,
            None,
        ),
        (
            "top_p_only",
            Sampling {
                temperature: 0.9,
                top_p: 0.75,
                top_k: 0,
                ..Sampling::default()
            },
            0,
            None,
        ),
        (
            "top_k_and_top_p",
            Sampling {
                temperature: 0.65,
                top_p: 0.85,
                top_k: 5,
                ..Sampling::default()
            },
            0,
            None,
        ),
        (
            "rep_and_presence_full_history",
            Sampling {
                temperature: 0.75,
                top_p: 0.9,
                top_k: 6,
                presence_penalty: 0.6,
                presence_penalty_generated_only: false,
                repetition_penalty: 1.25,
                repetition_context: 4,
            },
            0,
            None,
        ),
        (
            "rep_and_presence_generated_only",
            Sampling {
                temperature: 0.75,
                top_p: 0.9,
                top_k: 6,
                presence_penalty: 0.8,
                presence_penalty_generated_only: true,
                repetition_penalty: 1.2,
                repetition_context: 5,
            },
            3,
            None,
        ),
        (
            "constrained_filtered_penalized",
            Sampling {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 3,
                presence_penalty: 0.4,
                presence_penalty_generated_only: false,
                repetition_penalty: 1.15,
                repetition_context: 5,
            },
            0,
            Some(vec![
                false, true, false, true, true, false, true, true, false, false,
            ]),
        ),
    ];

    for (label, sampling, prompt_len, allowed) in cases {
        let log_probs =
            processed_log_probs_f64(&raw, &history, &sampling, prompt_len, allowed.as_deref())
                .unwrap();
        // Surviving support probabilities must sum to 1.0.
        let prob_sum: f64 = log_probs
            .iter()
            .filter(|lp| lp.is_finite())
            .map(|&lp| lp.exp())
            .sum();
        assert!(
            (prob_sum - 1.0).abs() < 1e-12,
            "{label}: surviving probabilities must sum to 1.0, got {prob_sum}"
        );
        // Every disallowed token must have -inf logprob.
        if let Some(mask) = &allowed {
            for (i, &ok) in mask.iter().enumerate() {
                if !ok {
                    assert!(
                        log_probs[i].is_infinite() && log_probs[i].is_sign_negative(),
                        "{label}: forbidden token {i} must have -inf logprob"
                    );
                }
            }
        }
        // Sweep uniforms across [0, 1) and verify sampled token + logprob match reference < 1e-6.
        for step in 0..20 {
            let u = (step as f32 + 0.37) / 20.0;
            let (tok, lp) = sample_processed_with_logprob(
                &raw,
                &history,
                &sampling,
                prompt_len,
                allowed.as_deref(),
                || u,
            )
            .unwrap();
            let ref_lp = processed_token_logprob_f64(
                &raw,
                tok,
                &history,
                &sampling,
                prompt_len,
                allowed.as_deref(),
            )
            .unwrap();
            assert!(lp.is_finite() && lp <= 0.0, "{label}: invalid logprob {lp}");
            assert!(
                (f64::from(lp) - ref_lp).abs() < 1e-6,
                "{label} u={u}: sampled logprob {lp} != ref {ref_lp}"
            );
        }
    }

    // All-false constraint mask is strictly refused.
    let err = processed_log_probs_f64(&raw, &history, &Sampling::default(), 0, Some(&[false; 10]))
        .unwrap_err();
    assert!(matches!(err, TrainingContractError::InvalidField { field, .. } if field == "allowed"));

    // SamplingSupport::from_sampling classifies Greedy, FullSoftmax, TopKTopPFiltered, Constrained.
    assert_eq!(
        SamplingSupport::from_sampling(&Sampling::greedy(), None).support_kind,
        SamplingSupportKind::Greedy
    );
    let full = Sampling {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        ..Sampling::default()
    };
    assert_eq!(
        SamplingSupport::from_sampling(&full, None).support_kind,
        SamplingSupportKind::FullSoftmax
    );
    assert_eq!(
        SamplingSupport::from_sampling(&Sampling::default(), None).support_kind,
        SamplingSupportKind::TopKTopPFiltered
    );
    let schema = JsonSchema::compile(&json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    }))
    .unwrap();
    let json_digest = Constraint::Json.digest_sha256();
    let schema_digest = Constraint::JsonSchema(schema).digest_sha256();
    assert_ne!(json_digest, schema_digest);
    let constrained_support =
        SamplingSupport::from_sampling(&Sampling::default(), Some(schema_digest));
    assert_eq!(
        constrained_support.support_kind,
        SamplingSupportKind::Constrained
    );
    constrained_support.validate(0).unwrap();
}

#[test]
fn policy_sample_trace_multiturn_context_epoch_and_refusals() {
    use crate::{PolicySampleTrace, PolicyTraceContext, Sampling};

    let expected_policy = sample_policy(TrainingBaseFamily::Qwen4Moe, "pol-v2");
    let support = SamplingSupport::from_sampling(&Sampling::default(), None);

    // Turn 0: initial user prompt -> sampled tool call tokens (EOS included).
    let turn0_trace = PolicySampleTrace {
        prompt_token_ids: vec![1, 2, 3, 4],
        sampled_token_ids: vec![10, 11, 250],
        processed_logprobs: vec![-0.42, -0.15, -0.05],
        sampling_support: support.clone(),
        action_mask: build_action_mask(4, 3),
        policy_identity: Some(expected_policy.clone()),
        trace_context: Some(PolicyTraceContext {
            policy_version: Some("pol-v2".to_string()),
            attempt_id: Some("att-0".to_string()),
            turn_index: 0,
            context_epoch: 0,
            template: None,
            tool_receipts: vec![],
        }),
        finish_reason: FinishReason::Stop,
    };
    let turn0 = turn0_trace
        .to_rollout_turn_from_context(Some(&expected_policy))
        .unwrap();
    assert_eq!(turn0.action_mask, vec![0, 0, 0, 0, 1, 1, 1]);

    // Turn 1: tool output appended into prompt (same context_epoch=0), all prior+tool tokens masked 0.
    let turn1_prompt = vec![1, 2, 3, 4, 10, 11, 250, 90, 91, 92];
    let turn1_trace = PolicySampleTrace {
        prompt_token_ids: turn1_prompt.clone(),
        sampled_token_ids: vec![20, 21],
        processed_logprobs: vec![-0.31, -0.09],
        sampling_support: support.clone(),
        action_mask: build_action_mask(turn1_prompt.len(), 2),
        policy_identity: Some(expected_policy.clone()),
        trace_context: Some(PolicyTraceContext {
            policy_version: Some("pol-v2".to_string()),
            attempt_id: Some("att-1".to_string()),
            turn_index: 1,
            context_epoch: 0,
            template: None,
            tool_receipts: vec![ToolReceiptRef {
                call_id: "call-1".to_string(),
                tool_name: "read_file".to_string(),
                receipt_digest: sha_ref('7'),
                outcome: "ok".to_string(),
            }],
        }),
        finish_reason: FinishReason::Stop,
    };
    let turn1 = turn1_trace
        .to_rollout_turn_from_context(Some(&expected_policy))
        .unwrap();
    assert!(turn1.action_mask[..turn1_prompt.len()]
        .iter()
        .all(|&b| b == 0));
    assert!(turn1.action_mask[turn1_prompt.len()..]
        .iter()
        .all(|&b| b == 1));

    // Turn 2: context compaction rewrites prompt to a shorter summary under context_epoch=1.
    let compacted_prompt = vec![1, 50, 51, 52];
    let turn2_trace = PolicySampleTrace {
        prompt_token_ids: compacted_prompt.clone(),
        sampled_token_ids: vec![30, 31, 250],
        processed_logprobs: vec![-0.5, -0.2, -0.02],
        sampling_support: support,
        action_mask: build_action_mask(compacted_prompt.len(), 3),
        policy_identity: Some(expected_policy.clone()),
        trace_context: Some(PolicyTraceContext {
            policy_version: Some("pol-v2".to_string()),
            attempt_id: Some("att-2".to_string()),
            turn_index: 2,
            context_epoch: 1,
            template: None,
            tool_receipts: vec![],
        }),
        finish_reason: FinishReason::Stop,
    };
    let turn2 = turn2_trace
        .to_rollout_turn_from_context(Some(&expected_policy))
        .unwrap();
    assert_eq!(turn2.context_epoch, 1);
    assert_eq!(turn2.action_mask, vec![0, 0, 0, 0, 1, 1, 1]);

    // Assemble into a RolloutEpisode + RolloutInterchangeBundle and validate.
    let task = sample_task();
    let episode = RolloutEpisode {
        episode_id: "ep-multi".to_string(),
        attempt_id: "ep-att-multi".to_string(),
        group_id: "grp-multi".to_string(),
        retry_index: 0,
        policy: expected_policy.clone(),
        turns: vec![turn0, turn1, turn2],
        reward: RewardRecord {
            score: 1.0,
            passed: true,
            grader_digest: task.grader_digest.clone(),
            evidence_digest: sha_ref('8'),
            reproducible: true,
            outcome_kind: EpisodeOutcomeKind::Completed,
        },
        task,
    };
    let bundle = RolloutInterchangeBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
        producer_repo: "SceneWorks/inference".to_string(),
        producer_revision: "rev-sw-7298".to_string(),
        dataset_manifest_digest: sha_ref('3'),
        fixture_digest: sha_ref('4'),
        split: DatasetSplitKind::Training,
        permissions: sample_permissions(),
        episodes: vec![episode],
    };
    let validated = bundle.validate(Some(&expected_policy)).unwrap();
    assert_eq!(validated.turn_count, 3);
    assert_eq!(validated.trainable_token_count, 8);

    // Refusal 1: missing policy_identity.
    let mut missing_policy = turn0_trace.clone();
    missing_policy.policy_identity = None;
    assert!(matches!(
        missing_policy
            .to_rollout_turn_from_context(Some(&expected_policy))
            .unwrap_err(),
        TrainingContractError::InvalidField { field, .. } if field == "policy_trace.policy_identity"
    ));

    // Refusal 2: wrong policy_version.
    let mut wrong_version = expected_policy.clone();
    wrong_version.policy_version = "pol-v999".to_string();
    assert!(matches!(
        turn0_trace
            .to_rollout_turn_from_context(Some(&wrong_version))
            .unwrap_err(),
        TrainingContractError::ConflictingPolicyIdentity { .. }
    ));

    // Refusal 3: wrong adapter_digest.
    let mut wrong_adapter = expected_policy.clone();
    wrong_adapter.adapter_digest = Some(sha_ref('0'));
    assert!(matches!(
        turn0_trace
            .to_rollout_turn_from_context(Some(&wrong_adapter))
            .unwrap_err(),
        TrainingContractError::ConflictingAdapterDigest { .. }
    ));

    // Refusal 4: wrong chat_template_sha256.
    let mut wrong_template = expected_policy.clone();
    wrong_template.template.chat_template_sha256 = hex64('f');
    assert!(matches!(
        turn0_trace
            .to_rollout_turn_from_context(Some(&wrong_template))
            .unwrap_err(),
        TrainingContractError::ConflictingTemplateIdentity { .. }
    ));

    // Refusal 5: wrong tokenizer_sha256.
    let mut wrong_tokenizer = expected_policy.clone();
    wrong_tokenizer.template.tokenizer_sha256 = hex64('e');
    assert!(matches!(
        turn0_trace
            .to_rollout_turn_from_context(Some(&wrong_tokenizer))
            .unwrap_err(),
        TrainingContractError::ConflictingTokenizerIdentity { .. }
    ));

    // Refusal 6: missing / truncated processed_logprobs observation.
    let mut missing_lp = turn0_trace.clone();
    missing_lp.processed_logprobs.pop();
    assert!(matches!(
        missing_lp
            .to_rollout_turn_from_context(Some(&expected_policy))
            .unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { .. }
    ));

    // Refusal 7: positive or NaN logprob.
    let mut positive_lp = turn0_trace.clone();
    positive_lp.processed_logprobs[0] = 0.01;
    assert!(matches!(
        positive_lp
            .to_rollout_turn_from_context(Some(&expected_policy))
            .unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { .. }
    ));
    let mut nan_lp = turn0_trace.clone();
    nan_lp.processed_logprobs[0] = f32::NAN;
    assert!(matches!(
        nan_lp
            .to_rollout_turn_from_context(Some(&expected_policy))
            .unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { .. }
    ));

    // Refusal 8: non-zero action mask on prompt/tool prefix.
    let mut bad_mask = turn0_trace.clone();
    bad_mask.action_mask[1] = 1;
    assert!(matches!(
        bad_mask
            .to_rollout_turn_from_context(Some(&expected_policy))
            .unwrap_err(),
        TrainingContractError::InvalidRolloutTurn { .. }
    ));
}

#[test]
fn observed_base_policy_refuses_conflicting_template_override() {
    use crate::{FinishReason, PolicySampleTrace, PolicyTraceContext, Sampling};

    let observed_tpl = TemplateIdentity {
        tokenizer_sha256: hex64('a'),
        chat_template_sha256: hex64('b'),
        renderer_id: "jinja_tokenizer_config".to_string(),
        renderer_revision: format!("core_llm/{}", crate::VERSION),
    };
    let base = ObservedBasePolicy {
        base_family: TrainingBaseFamily::Qwen38Dense,
        base_model_repo: QWEN38_OFFICIAL_BASE_REPO.to_string(),
        base_model_revision: QWEN38_OFFICIAL_BASE_REVISION.to_string(),
        base_config_sha256: QWEN38_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
        template: Some(observed_tpl.clone()),
    };

    // No override: uses observed template identity.
    let id_default = base
        .to_policy_identity(Some("v1"), None, None)
        .expect("observed template without override");
    assert_eq!(id_default.template, observed_tpl);

    // Identical / compatible override: succeeds and preserves observed template.
    let id_same = base
        .to_policy_identity(Some("v1"), None, Some(&observed_tpl))
        .expect("matching template override succeeds");
    assert_eq!(id_same.template, observed_tpl);

    // Mismatched chat_template_sha256, tokenizer_sha256, renderer_id, or renderer_revision:
    // MUST fail closed (`None`) instead of overwriting observed template identity.
    let mut wrong_chat = observed_tpl.clone();
    wrong_chat.chat_template_sha256 = hex64('9');
    assert!(base
        .to_policy_identity(Some("v1"), None, Some(&wrong_chat))
        .is_none());

    let mut wrong_tok = observed_tpl.clone();
    wrong_tok.tokenizer_sha256 = hex64('8');
    assert!(base
        .to_policy_identity(Some("v1"), None, Some(&wrong_tok))
        .is_none());

    let mut wrong_renderer = observed_tpl.clone();
    wrong_renderer.renderer_id = "different_renderer".to_string();
    assert!(base
        .to_policy_identity(Some("v1"), None, Some(&wrong_renderer))
        .is_none());

    // Downstream PolicySampleTrace built with the fail-closed `None` identity cannot train.
    let ctx = PolicyTraceContext {
        policy_version: Some("v1".to_string()),
        attempt_id: Some("att-mismatch".to_string()),
        turn_index: 0,
        context_epoch: 0,
        template: Some(wrong_chat),
        tool_receipts: Vec::new(),
    };
    let trace = PolicySampleTrace {
        prompt_token_ids: vec![1, 2],
        sampled_token_ids: vec![3],
        processed_logprobs: vec![-0.2],
        sampling_support: SamplingSupport::from_sampling(&Sampling::default(), None),
        action_mask: build_action_mask(2, 1),
        policy_identity: base.to_policy_identity(
            ctx.policy_version.as_deref(),
            None,
            ctx.template.as_ref(),
        ),
        finish_reason: FinishReason::Stop,
        trace_context: Some(ctx),
    };
    assert!(trace.policy_identity.is_none());
    assert!(matches!(
        trace
            .to_rollout_turn_from_context(Some(&id_default))
            .unwrap_err(),
        TrainingContractError::InvalidField { ref field, .. } if field == "policy_trace.policy_identity"
    ));
}

#[test]
fn processed_sampling_fails_closed_on_non_finite_or_all_neg_inf_allowed_logits() {
    use crate::Sampling;

    let greedy = Sampling::greedy();
    let stochastic = Sampling {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 2,
        ..Sampling::greedy()
    };
    let allowed_only_1 = [false, true];

    // Allowed token 1 is NaN -> must fail closed (never emit forbidden token 0 with logprob 0.0).
    for sampling in [&greedy, &stochastic] {
        let err_lp =
            processed_log_probs_f64(&[0.0, f32::NAN], &[], sampling, 0, Some(&allowed_only_1))
                .unwrap_err();
        assert!(matches!(
            err_lp,
            TrainingContractError::InvalidField { ref field, .. } if field == "logits"
        ));
        let err_sample = sample_processed_with_logprob(
            &[0.0, f32::NAN],
            &[],
            sampling,
            0,
            Some(&allowed_only_1),
            || 0.5,
        )
        .unwrap_err();
        assert!(matches!(
            err_sample,
            TrainingContractError::InvalidField { ref field, .. } if field == "logits"
        ));
    }

    // Allowed token 1 is +inf -> must fail closed.
    for sampling in [&greedy, &stochastic] {
        let err = sample_processed_with_logprob(
            &[0.0, f32::INFINITY],
            &[],
            sampling,
            0,
            Some(&allowed_only_1),
            || 0.5,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            TrainingContractError::InvalidField { ref field, .. } if field == "logits"
        ));
    }

    // All allowed logits are -inf -> must fail closed (never emit forbidden token 0).
    for sampling in [&greedy, &stochastic] {
        let err_lp = processed_log_probs_f64(
            &[5.0, f32::NEG_INFINITY],
            &[],
            sampling,
            0,
            Some(&allowed_only_1),
        )
        .unwrap_err();
        assert!(matches!(
            err_lp,
            TrainingContractError::InvalidField { ref field, .. } if field == "logits"
        ));
        let err_sample = sample_processed_with_logprob(
            &[5.0, f32::NEG_INFINITY],
            &[],
            sampling,
            0,
            Some(&allowed_only_1),
            || 0.5,
        )
        .unwrap_err();
        assert!(matches!(
            err_sample,
            TrainingContractError::InvalidField { ref field, .. } if field == "logits"
        ));
    }

    // Disallowed token 0 has NaN/+inf while allowed tokens 1 & 2 tie at -1.0 -> greedy tie-break
    // initializes from first allowed index (1), never forbidden 0.
    let allowed_1_2 = [false, true, true];
    let (tok, lp) = sample_processed_with_logprob(
        &[f32::NAN, -1.0, -1.0],
        &[],
        &greedy,
        0,
        Some(&allowed_1_2),
        || unreachable!("greedy must not invoke RNG"),
    )
    .unwrap();
    assert_eq!(tok, 1);
    assert_eq!(lp, 0.0);

    // One allowed token finite and another allowed token -inf -> selects the finite allowed token.
    let (tok_s, lp_s) = sample_processed_with_logprob(
        &[100.0, -10.0, f32::NEG_INFINITY],
        &[],
        &stochastic,
        0,
        Some(&allowed_1_2),
        || 0.25,
    )
    .unwrap();
    assert_eq!(tok_s, 1);
    assert_eq!(lp_s, 0.0);
}

#[test]
fn observe_snapshot_policy_base_handles_array_form_chat_template() {
    // Array-form chat_template with a named "default" entry matches JinjaChatTemplate selection.
    let dir_default = tempfile::tempdir().unwrap();
    fs::write(
        dir_default.path().join("config.json"),
        b"{\"model_type\":\"qwen3_5\"}",
    )
    .unwrap();
    fs::write(
        dir_default.path().join("tokenizer.json"),
        b"{\"version\":\"1.0\"}",
    )
    .unwrap();
    let default_tpl = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% endfor %}";
    let tok_cfg_default = serde_json::json!({
        "chat_template": [
            {"name": "rag", "template": "RAG_ONLY"},
            {"name": "default", "template": default_tpl}
        ]
    });
    fs::write(
        dir_default.path().join("tokenizer_config.json"),
        tok_cfg_default.to_string(),
    )
    .unwrap();
    let obs_default = observe_snapshot_policy_base(
        dir_default.path(),
        "local/qwen38",
        TrainingBaseFamily::Qwen38Dense,
        false,
    )
    .expect("observed policy");
    let tpl_default = obs_default.template.expect("observed template");
    assert_eq!(tpl_default.renderer_id, "jinja_tokenizer_config");
    assert_eq!(
        tpl_default.chat_template_sha256,
        sha256_bytes_hex(default_tpl.as_bytes())
    );

    // Array-form chat_template without a "default" entry falls back to the first entry, matching
    // `template::extract_chat_template`.
    let dir_first = tempfile::tempdir().unwrap();
    fs::write(
        dir_first.path().join("config.json"),
        b"{\"model_type\":\"qwen3_5\"}",
    )
    .unwrap();
    fs::write(
        dir_first.path().join("tokenizer.json"),
        b"{\"version\":\"1.0\"}",
    )
    .unwrap();
    let first_tpl = "FIRST_ENTRY_TEMPLATE";
    let tok_cfg_first = serde_json::json!({
        "chat_template": [
            {"name": "custom", "template": first_tpl},
            {"name": "other", "template": "SECOND_ENTRY"}
        ]
    });
    fs::write(
        dir_first.path().join("tokenizer_config.json"),
        tok_cfg_first.to_string(),
    )
    .unwrap();
    let obs_first = observe_snapshot_policy_base(
        dir_first.path(),
        "local/qwen38",
        TrainingBaseFamily::Qwen38Dense,
        false,
    )
    .expect("observed policy");
    let tpl_first = obs_first.template.expect("observed template");
    assert_eq!(tpl_first.renderer_id, "jinja_tokenizer_config");
    assert_eq!(
        tpl_first.chat_template_sha256,
        sha256_bytes_hex(first_tpl.as_bytes())
    );
}

#[test]
fn processed_sampling_refuses_invalid_sampling_parameters() {
    use crate::Sampling;

    let base_logits = [1.0f32, 0.5, -0.25];
    let bad_cases: [(&str, Sampling); 14] = [
        (
            "sampling.repetition_penalty",
            Sampling {
                repetition_penalty: 0.0,
                ..Sampling::default()
            },
        ),
        (
            "sampling.repetition_penalty",
            Sampling {
                repetition_penalty: -1.0,
                ..Sampling::default()
            },
        ),
        (
            "sampling.repetition_penalty",
            Sampling {
                repetition_penalty: f32::NAN,
                ..Sampling::default()
            },
        ),
        (
            "sampling.repetition_penalty",
            Sampling {
                repetition_penalty: f32::INFINITY,
                ..Sampling::default()
            },
        ),
        (
            "sampling.presence_penalty",
            Sampling {
                presence_penalty: f32::NAN,
                ..Sampling::default()
            },
        ),
        (
            "sampling.presence_penalty",
            Sampling {
                presence_penalty: f32::INFINITY,
                ..Sampling::default()
            },
        ),
        (
            "sampling.presence_penalty",
            Sampling {
                presence_penalty: f32::NEG_INFINITY,
                ..Sampling::default()
            },
        ),
        (
            "sampling.temperature",
            Sampling {
                temperature: -0.1,
                ..Sampling::default()
            },
        ),
        (
            "sampling.temperature",
            Sampling {
                temperature: f32::NAN,
                ..Sampling::default()
            },
        ),
        (
            "sampling.temperature",
            Sampling {
                temperature: f32::INFINITY,
                ..Sampling::default()
            },
        ),
        (
            "sampling.top_p",
            Sampling {
                top_p: 0.0,
                ..Sampling::default()
            },
        ),
        (
            "sampling.top_p",
            Sampling {
                top_p: -0.5,
                ..Sampling::default()
            },
        ),
        (
            "sampling.top_p",
            Sampling {
                top_p: 1.01,
                ..Sampling::default()
            },
        ),
        (
            "sampling.top_p",
            Sampling {
                top_p: f32::NAN,
                ..Sampling::default()
            },
        ),
    ];

    for (expected_field, sampling) in bad_cases {
        let mut scratch = base_logits;
        let err_apply =
            apply_penalties_and_mask(&mut scratch, &[0], &sampling, 1, None).unwrap_err();
        assert!(
            matches!(
                err_apply,
                TrainingContractError::InvalidField { ref field, .. } if field == expected_field
            ),
            "apply_penalties_and_mask expected InvalidField({expected_field}), got {err_apply:?}"
        );

        let err_lp = processed_log_probs_f64(&base_logits, &[0], &sampling, 1, None).unwrap_err();
        assert!(
            matches!(
                err_lp,
                TrainingContractError::InvalidField { ref field, .. } if field == expected_field
            ),
            "processed_log_probs_f64 expected InvalidField({expected_field}), got {err_lp:?}"
        );

        let err_sample =
            sample_processed_with_logprob(&base_logits, &[0], &sampling, 1, None, || 0.5)
                .unwrap_err();
        assert!(
            matches!(
                err_sample,
                TrainingContractError::InvalidField { ref field, .. } if field == expected_field
            ),
            "sample_processed_with_logprob expected InvalidField({expected_field}), got {err_sample:?}"
        );
    }
}

#[test]
fn committed_resume_and_serving_adapter_byte_verification_refuses_post_validation_swaps() {
    use crate::adapter::{
        read_verified_adapter_weights_bytes, validate_qwen_peft_dir_for_geometry,
    };

    let tmp = tempfile::tempdir().unwrap();
    let cfg_val: serde_json::Value = serde_json::from_str(tiny_qwen4_config_json()).unwrap();
    let geometry = QwenAdapterGeometry::from_json_value(&cfg_val).unwrap();
    let lora = LoraTrainingSpec {
        rank: 2,
        alpha: 4.0,
        use_rslora: false,
        target_modules: vec!["q_proj".to_string()],
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        init_seed: 17,
    };
    let targets = lora
        .resolve_target_specs_for_geometry(TrainingBaseFamily::Qwen4Moe, &geometry)
        .unwrap();
    let target_set: BTreeSet<(usize, QwenLoraProjection)> =
        targets.iter().map(|t| (t.layer, t.projection)).collect();
    let payloads = build_payloads_for_targets(&geometry, &target_set, 2, SafetensorsDType::BF16);
    let peft_dir = tmp.path().join("peft-step-1");
    let peft_receipt = write_peft_adapter(
        &peft_dir,
        &PeftExportConfig {
            base_family: TrainingBaseFamily::Qwen4Moe,
            base_model_name_or_path: QWEN4_OFFICIAL_BASE_REPO.to_string(),
            base_revision: Some(QWEN4_OFFICIAL_BASE_REVISION.to_string()),
            lora: lora.clone(),
        },
        &geometry,
        &payloads,
    )
    .unwrap();

    let mut shapes = BTreeMap::new();
    let mut moments = Vec::new();
    let mut masters = BTreeMap::new();
    for target in &targets {
        let a_len = target.rank as usize * target.in_features;
        let b_len = target.out_features * target.rank as usize;
        shapes.insert(
            target.lora_a_key.clone(),
            vec![target.rank as usize, target.in_features],
        );
        shapes.insert(
            target.lora_b_key.clone(),
            vec![target.out_features, target.rank as usize],
        );
        moments.push(AdamWMomentEntry {
            param_key: target.lora_a_key.clone(),
            shape: vec![target.rank as usize, target.in_features],
            m: vec![0.125; a_len],
            v: vec![0.0625; a_len],
        });
        moments.push(AdamWMomentEntry {
            param_key: target.lora_b_key.clone(),
            shape: vec![target.out_features, target.rank as usize],
            m: vec![-0.25; b_len],
            v: vec![0.03125; b_len],
        });
        masters.insert(target.lora_a_key.clone(), vec![0.01; a_len]);
        masters.insert(target.lora_b_key.clone(), vec![0.0; b_len]);
    }
    let opt_bytes =
        encode_adamw_state_with_master_params_safetensors(1, &moments, Some(&masters)).unwrap();

    let mut job = sample_job_spec(TrainingBaseFamily::Qwen4Moe);
    job.lora = lora;
    let resume_dir = tmp.path().join("resume-step-1");
    let resume_input = ResumeWriteInput {
        step: 1,
        optimizer_step: 1,
        policy_state: PolicyResumeState {
            policy_version: "pol-v0-step-1".to_string(),
            accepted_groups: 1,
            rejected_groups: 0,
            flat_reward_groups: 0,
            last_committed_group_ids: vec!["grp-1".to_string()],
            last_committed_episode_ids: vec!["ep-1".to_string()],
        },
        rng_state: RngResumeState {
            seed: job.seed,
            step_cursor: 1,
            draw_counter: 4,
            stream_version: TRAINING_RNG_STREAM_VERSION.to_string(),
        },
        metrics: TrainingMetricsSnapshot {
            loss: 0.5,
            mean_reward: Some(0.25),
            kl_divergence: Some(0.01),
            grad_norm: 0.4,
            tokens_processed: 16,
        },
        optimizer_state_safetensors: opt_bytes.clone(),
    };
    write_committed_resume(&resume_dir, &job, &peft_receipt, &resume_input).unwrap();

    // Validate committed bundle and serving adapter before any swaps.
    let bundle = read_and_validate_resume(&resume_dir, &job).unwrap();
    let validated =
        validate_qwen_peft_dir_for_geometry(&peft_dir, &geometry, &job.base.config_sha256).unwrap();

    // Untouched files pass exact-byte verification.
    assert_eq!(read_committed_optimizer_bytes(&bundle).unwrap(), opt_bytes);
    let (peft_bytes, receipt) = read_committed_peft_weights_bytes(&bundle, &peft_dir).unwrap();
    assert_eq!(receipt, peft_receipt);
    verify_committed_peft_identity(&bundle, &validated.identity).unwrap();
    assert_eq!(
        read_verified_adapter_weights_bytes(&validated).unwrap(),
        peft_bytes
    );

    // Deterministic post-validation swap: change ONLY one finite moment at identical length, step,
    // shapes, and lossless F32 masters.
    let mut swapped_moments = moments.clone();
    swapped_moments[0].m[0] += 0.25;
    let swapped_opt_bytes =
        encode_adamw_state_with_master_params_safetensors(1, &swapped_moments, Some(&masters))
            .unwrap();
    assert_eq!(swapped_opt_bytes.len(), opt_bytes.len());
    let decoded_swapped =
        decode_adamw_state_safetensors(&swapped_opt_bytes, &shapes, Some(1)).unwrap();
    assert_eq!(decoded_swapped.master_params.as_ref(), Some(&masters));

    let opt_path = resume_dir.join(RESUME_OPTIMIZER_FILENAME);
    fs::write(&opt_path, &swapped_opt_bytes).unwrap();
    assert!(matches!(
        verify_committed_optimizer_bytes(&bundle, &opt_path, &swapped_opt_bytes),
        Err(TrainingContractError::CorruptCheckpoint { .. })
    ));
    assert!(matches!(
        read_committed_optimizer_bytes(&bundle),
        Err(TrainingContractError::CorruptCheckpoint { .. })
    ));
    fs::write(&opt_path, &opt_bytes).unwrap();

    // Post-validation swap of adapter_model.safetensors fails both resume and serving consumption.
    let weights_path = peft_dir.join("adapter_model.safetensors");
    let orig_weights = fs::read(&weights_path).unwrap();
    let mut swapped_weights = orig_weights.clone();
    let last = swapped_weights.len() - 1;
    swapped_weights[last] ^= 0x01;
    fs::write(&weights_path, &swapped_weights).unwrap();
    assert!(matches!(
        read_committed_peft_weights_bytes(&bundle, &peft_dir),
        Err(TrainingContractError::ConflictingAdapterDigest { .. })
    ));
    assert!(read_verified_adapter_weights_bytes(&validated).is_err());
    fs::write(&weights_path, &orig_weights).unwrap();

    // Post-validation swap of adapter_config.json fails both resume and serving consumption.
    let config_path = peft_dir.join("adapter_config.json");
    let orig_config = fs::read(&config_path).unwrap();
    let mut swapped_config = orig_config.clone();
    swapped_config.push(b'\n');
    fs::write(&config_path, &swapped_config).unwrap();
    assert!(matches!(
        read_committed_peft_weights_bytes(&bundle, &peft_dir),
        Err(TrainingContractError::ConflictingAdapterDigest { .. })
    ));
    assert!(read_verified_adapter_weights_bytes(&validated).is_err());
    fs::write(&config_path, &orig_config).unwrap();

    // Tampered adapter identity fails both resume and serving consumption.
    let mut bad_validated = validated.clone();
    bad_validated.identity.adapter_digest = format!("sha256:{}", "0".repeat(64));
    assert!(matches!(
        verify_committed_peft_identity(&bundle, &bad_validated.identity),
        Err(TrainingContractError::ConflictingAdapterDigest { .. })
    ));
    assert!(read_verified_adapter_weights_bytes(&bad_validated).is_err());
}
