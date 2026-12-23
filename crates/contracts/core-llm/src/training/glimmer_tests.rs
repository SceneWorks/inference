//! Portable reference only. The Python oracle uses no model, tensor or accelerator.
use super::*;
use crate::adapter::SafetensorsDType;
use crate::{glimmer, PolicySampleTrace, RenderOptions, Tokenizer};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};

pub(crate) fn fixture<T: DeserializeOwned>(name: &str) -> T {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../llm/testdata/glimmer");
    serde_json::from_slice(&std::fs::read(root.join(format!("training/{name}.json"))).unwrap())
        .unwrap()
}

fn options() -> GrpoJobOptions {
    #[derive(Deserialize)]
    struct Options {
        peft_output_dir: PathBuf,
        resume_output_dir: PathBuf,
        resume_from: Option<ResumeSource>,
        checkpoint_every_steps: u32,
        export_dtype: SafetensorsDType,
        initial_policy_version: String,
    }
    #[derive(Deserialize)]
    struct Approval {
        manifest: String,
        approved: Vec<String>,
        permissions: DataPermissionBinding,
    }
    let approval: Approval = fixture("test_authority");
    let opts: Options = fixture("options");
    GrpoJobOptions {
        peft_output_dir: opts.peft_output_dir,
        resume_output_dir: opts.resume_output_dir,
        resume_from: opts.resume_from,
        checkpoint_every_steps: opts.checkpoint_every_steps,
        export_dtype: opts.export_dtype,
        initial_policy_version: opts.initial_policy_version,
        cancel: TrainingCancelFlag::new(),
        permission_authority: TrustedRolloutPermissionAuthority::new(move |manifest, bundle| {
            Ok(
                (manifest == approval.manifest && approval.approved.iter().any(|d| d == bundle))
                    .then(|| approval.permissions.clone()),
            )
        }),
    }
}

// All 202048 logits are finite. Nucleus filtering retains exactly two, even with top_k=64.
fn logits(token: u32, delta: f32) -> Vec<f32> {
    let mut row = vec![-16.; glimmer::VOCAB_SIZE];
    let (leading, other) = if token == 6304 || token == 5797 {
        (6304, 5797)
    } else {
        (token, 0)
    };
    row[leading as usize] = delta;
    row[other as usize] = 0.;
    row
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn glimmer_supervised_publisher_prompt_mask_and_f64_reference() {
    let job: NativeTrainingJobSpec = fixture("supervised_job");
    let dataset: SupervisedDatasetBundle = fixture("supervised");
    let expected: Value = fixture("expected");
    let plan = SupervisedJobPlan::build_authorized(&job, &dataset, &options().permission_authority)
        .unwrap();
    assert_eq!(plan.job_identity_digest, expected["supervised_job_digest"]);
    assert_eq!(plan.dataset.dataset_digest, job.dataset_digest);
    let oracle: Value = serde_json::from_str(include_str!(
        "../../../../llm/testdata/glimmer/chat_oracle.json"
    ))
    .unwrap();
    let prompt = &oracle["default"];
    let date = job.template.glimmer_date().unwrap();
    let rendered = glimmer::Chat::with_date(date)
        .unwrap()
        .render_structured(
            prompt["inputs"]["messages"].as_array().unwrap(),
            &RenderOptions::generation(),
            None,
            None,
        )
        .unwrap();
    assert_eq!(rendered, prompt["text"]);
    let tokenizer = Tokenizer::from_json(include_str!(
        "../../../../llm/testdata/glimmer/tokenizer_subset.json"
    ))
    .unwrap();
    let prefix = tokenizer.encode(&rendered, false).unwrap();
    let seq = &plan.sequences[0];
    assert_eq!(prefix, seq.token_ids[..prefix.len()]);
    assert_eq!(
        seq.loss_mask,
        build_action_mask(prefix.len(), seq.supervised_tokens)
    );
    let mut sum = 0.;
    for (&target, &active) in seq.token_ids[1..].iter().zip(&seq.loss_mask[1..]) {
        if active == 1 {
            // Teacher forcing uses all logits, including the tail dropped by the sampler.
            let row = logits(target, 0.25);
            let z = row.iter().map(|v| f64::from(*v).exp()).sum::<f64>();
            sum += z.ln() - f64::from(row[target as usize]);
        }
    }
    assert!(
        (sum / seq.supervised_tokens as f64 - expected["masked_ce"].as_f64().unwrap()).abs()
            < 2e-11
    );
}

#[test]
fn glimmer_grpo_processed_sampling_and_loss_match_independent_oracle() {
    let job: NativeTrainingJobSpec = fixture("grpo_job");
    let bundle: RolloutInterchangeBundle = fixture("rollout");
    let expected: Value = fixture("expected");
    let options = options();
    options.validate().unwrap();
    assert_eq!(job.identity_digest().unwrap(), expected["grpo_job_digest"]);
    let policy = &bundle.episodes[0].policy;
    assert_eq!(policy.policy_version, options.initial_policy_version);
    let (accepted, eligibility) =
        validate_grpo_job_and_bundle(&job, &bundle, policy, &options.permission_authority).unwrap();
    assert_eq!(accepted.bundle_digest, expected["rollout_digest"]);
    let GrpoGroupEligibility::Eligible { advantages, .. } = eligibility else {
        panic!("varying rewards")
    };
    assert_eq!(
        advantages,
        serde_json::from_value::<Vec<f64>>(expected["advantages"].clone()).unwrap()
    );
    let sampling = glimmer::capabilities()
        .model_sampling_defaults
        .unwrap()
        .thinking;
    let mut values = Vec::new();
    for (i, ep) in bundle.episodes.iter().enumerate() {
        let turn = &ep.turns[0];
        let mut history: Vec<i32> = turn.prompt_token_ids.iter().map(|&id| id as i32).collect();
        let mut trace = PolicySampleTrace {
            prompt_token_ids: turn.prompt_token_ids.clone(),
            sampled_token_ids: vec![],
            processed_logprobs: vec![],
            sampling_support: SamplingSupport::from_sampling(&sampling, None),
            action_mask: build_action_mask(history.len(), turn.sampled_token_ids.len()),
            policy_identity: Some(ep.policy.clone()),
            trace_context: None,
            finish_reason: turn.finish_reason,
        };
        assert_eq!(turn.sampled_token_ids.last(), Some(&glimmer::EOT));
        assert!(turn.sampled_token_ids.contains(&glimmer::EOM));
        for &id in &turn.sampled_token_ids {
            let (token, lp) = sample_processed_with_logprob(
                &logits(id, 0.25),
                &history,
                &sampling,
                turn.prompt_token_ids.len(),
                None,
                || if id == 5797 { 0.1 } else { 0.9 },
            )
            .unwrap();
            history.push(token as i32);
            trace.sampled_token_ids.push(token);
            trace.processed_logprobs.push(lp);
        }
        assert_eq!(
            &trace
                .to_rollout_turn(0, 0, &turn.attempt_id, vec![], Some(policy))
                .unwrap(),
            turn
        );
        let probabilities = |delta, key: &str| {
            let rows: Vec<_> = turn
                .sampled_token_ids
                .iter()
                .map(|&id| logits(id, delta))
                .collect();
            let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
            let result = compute_grpo_reference_token_logprobs_f64(
                &refs,
                &turn.sampled_token_ids,
                &turn.sampling_support,
            )
            .unwrap();
            for (j, &p) in result.iter().enumerate() {
                close(p, expected["reference"][i][key][j].as_f64().unwrap());
            }
            result
        };
        let old: Vec<_> = turn
            .processed_logprobs
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        values.push((
            old,
            probabilities(1., "current"),
            probabilities(-0.25, "frozen"),
            &turn.action_mask[turn.prompt_token_ids.len()..],
        ));
    }
    let turns: Vec<_> = values
        .iter()
        .zip(advantages)
        .map(
            |((old, cur, frozen, mask), advantage)| GrpoTurnReferenceInput {
                advantage,
                current_logprobs: cur,
                behavior_logprobs: old,
                ref_logprobs: Some(frozen),
                sampled_action_mask: mask,
            },
        )
        .collect();
    let loss = grpo_reference_group_loss_f64(&turns, job.grpo.as_ref().unwrap()).unwrap();
    assert_eq!(loss.trainable_tokens, accepted.trainable_token_count);
    for (key, actual) in [
        ("policy_loss", loss.policy_loss),
        ("total_loss", loss.total_loss),
        ("clipped_fraction", loss.clipped_fraction),
        ("mean_kl", loss.mean_kl),
    ] {
        close(actual, expected[key].as_f64().unwrap());
    }
}

#[test]
fn glimmer_requires_exact_trusted_data_and_current_policy() {
    let job: NativeTrainingJobSpec = fixture("grpo_job");
    let bundle: RolloutInterchangeBundle = fixture("rollout");
    let policy = &bundle.episodes[0].policy;
    let trusted = options().permission_authority;
    let missing = TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
    let sft: NativeTrainingJobSpec = fixture("supervised_job");
    let dataset: SupervisedDatasetBundle = fixture("supervised");
    assert!(SupervisedJobPlan::build(&sft, &dataset).is_err());
    assert!(validate_supervised_dataset_for_job(&sft, &dataset).is_err());
    let mut external = dataset.permissions.clone();
    external.destination = TrainingDestinationKind::ExternalTraining;
    external.external_use_approved = true;
    let foreign = TrustedRolloutPermissionAuthority::new(move |_, _| Ok(Some(external.clone())));
    for authority in [&missing, &foreign] {
        assert!(matches!(
            SupervisedJobPlan::build_authorized(&sft, &dataset, authority),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
        assert!(matches!(
            validate_grpo_job_and_bundle(&job, &bundle, policy, authority),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
    }
    let mut changed = dataset.clone();
    changed.examples[0].loss_mask[1] = 1;
    let mut relabeled = sft.clone();
    relabeled.dataset_digest = changed.dataset_digest().unwrap();
    assert!(matches!(
        SupervisedJobPlan::build_authorized(&relabeled, &changed, &trusted),
        Err(TrainingContractError::PermissionDenied { .. })
    ));
    let mut current = policy.clone();
    current.policy_version = next_grpo_policy_version(&current.policy_version, 1);
    assert!(matches!(
        validate_grpo_job_and_bundle(&job, &bundle, &current, &trusted),
        Err(TrainingContractError::ConflictingPolicyIdentity { .. })
    ));
    current = policy.clone();
    current.adapter_digest = None;
    assert!(matches!(
        validate_grpo_job_and_bundle(&job, &bundle, &current, &trusted),
        Err(TrainingContractError::ConflictingAdapterDigest { .. })
    ));
    for change in 0..13 {
        let mut bad = bundle.clone();
        let ep = &mut bad.episodes[1];
        let turn = &mut ep.turns[0];
        match change {
            0 => {
                bad.episodes.pop();
            }
            1 => ep.policy.adapter_digest = None,
            2 => ep.task.case_identity.push_str("-other"),
            3 => ep.policy.template = TemplateIdentity::official_glimmer("2026-09-03").unwrap(),
            4 => ep.policy.policy_version.push_str("-other"),
            5 => ep.reward.reproducible = false,
            6 => turn.action_mask[0] = 1,
            7 => turn.processed_logprobs[0] = 1.,
            8 => turn.sampled_token_ids[0] = glimmer::VOCAB_SIZE as u32,
            9 => turn.sampling_support.repetition_penalty = 1.1,
            10 => bad.permissions.denied_or_quarantined = true,
            11 => bad.split = DatasetSplitKind::SealedFinal,
            _ => turn.processed_logprobs.clear(),
        }
        // Assert structural refusal even before permission lookup can hide a bug.
        assert!(
            super::grpo_runtime::validate_grpo_job_and_bundle_structure(&job, &bad, policy)
                .is_err(),
            "change {change}"
        );
    }
    let mut tampered = bundle.clone();
    tampered.episodes[0].reward.score = 0.25;
    assert!(matches!(
        validate_grpo_job_and_bundle(&job, &tampered, policy, &trusted),
        Err(TrainingContractError::PermissionDenied { .. })
    ));
}

#[test]
fn glimmer_serial_grpo_stages_and_replays_the_exact_fresh_draw() {
    let job: NativeTrainingJobSpec = fixture("grpo_job");
    let adapted: RolloutInterchangeBundle = fixture("rollout");
    assert!(adapted.episodes[0].policy.adapter_digest.is_some());
    let stale = stage_glimmer_grpo_update(&job, &options(), 1, |_, rng, _| {
        rng.next_u64();
        Ok(Some(adapted.clone()))
    });
    assert!(matches!(stale, Err(crate::Error::Load(_))));

    let bundle = fresh_stage_fixture();
    let mut opts = options();
    let approval: Value = fixture("test_authority");
    let manifest = approval["manifest"].as_str().unwrap().to_owned();
    assert_eq!(bundle.dataset_manifest_digest, manifest);
    let permissions: DataPermissionBinding =
        serde_json::from_value(approval["permissions"].clone()).unwrap();
    let digest = bundle.canonical_digest().unwrap();
    opts.permission_authority = TrustedRolloutPermissionAuthority::new(move |m, d| {
        Ok((m == manifest && d == digest).then(|| permissions.clone()))
    });
    let expected = bundle.episodes[0].policy.clone();
    let mut control_rng = TrainingRngCursor::new(job.seed);
    let mut count = 0;
    let mut stage = stage_glimmer_grpo_update(&job, &opts, 3, |policy, rng, ordinal| {
        count += 1;
        assert_eq!(ordinal, 1);
        assert_eq!(policy, &expected);
        assert_eq!(rng.next_u64(), control_rng.next_u64());
        Ok(Some(bundle.clone()))
    })
    .unwrap();
    assert_eq!(count, 1);
    assert_eq!(stage.prior_step(), 0);
    assert_eq!(stage.groups_drawn(), 1);
    assert_eq!(stage.flat_groups(), 0);
    assert!(stage.has_eligible_group());
    let mut replay_rng = TrainingRngCursor::new(job.seed);
    assert!(stage.next(&expected, &mut replay_rng, 2).is_err());
    assert!(stage.next(&expected, &mut replay_rng, 1).unwrap().is_some());
    assert_eq!(replay_rng, control_rng);
    assert!(stage.is_empty());
    assert!(stage.next(&expected, &mut replay_rng, 2).unwrap().is_none());
    assert!(stage_glimmer_grpo_update(&job, &opts, 1, |_, _, _| Ok(Some(bundle.clone()))).is_err());
    let empty = stage_glimmer_grpo_update(&job, &opts, 1, |_, _, _| Ok(None)).unwrap();
    assert!(!empty.has_eligible_group());
    assert_eq!(empty.groups_drawn(), 0);
    opts.cancel.cancel();
    let stopped =
        stage_glimmer_grpo_update(&job, &opts, 1, |_, _, _| panic!("cancelled draw")).unwrap();
    assert!(stopped.is_cancelled());
    assert!(stopped.is_empty());
}

fn fresh_stage_fixture() -> RolloutInterchangeBundle {
    // The frozen oracle fixture describes an adapted policy. These portable
    // metadata tests exercise the initial, unadapted policy instead. Keep the
    // task/group/turn identities and authorize only the transformed bundle's
    // exact digest, without changing the independent adapted reference.
    let mut bundle: RolloutInterchangeBundle = fixture("rollout");
    for episode in &mut bundle.episodes {
        episode.policy.adapter_digest = None;
    }
    refresh_stage_fixture_digest(&mut bundle);
    bundle
}

fn refresh_stage_fixture_digest(bundle: &mut RolloutInterchangeBundle) {
    bundle.fixture_digest = format!(
        "sha256:{}",
        sha256_bytes_hex(&serde_json::to_vec(&bundle.episodes).unwrap())
    );
}

#[test]
fn glimmer_staging_discards_flat_and_cancelled_draws_without_a_commit() {
    let job: NativeTrainingJobSpec = fixture("grpo_job");
    let eligible = fresh_stage_fixture();
    let mut flat = eligible.clone();
    for ep in &mut flat.episodes {
        ep.reward.score = 1.;
    }
    refresh_stage_fixture_digest(&mut flat);
    let manifest = flat.dataset_manifest_digest.clone();
    let flat_digest = flat.canonical_digest().unwrap();
    let eligible_digest = eligible.canonical_digest().unwrap();
    let approval: Value = fixture("test_authority");
    assert_eq!(approval["manifest"].as_str(), Some(manifest.as_str()));
    let permissions: DataPermissionBinding =
        serde_json::from_value(approval["permissions"].clone()).unwrap();
    let mut opts = options();
    let grant_cancel = opts.cancel.clone();
    let auth_manifest = manifest.clone();
    let auth_permissions = permissions.clone();
    let auth_digest = eligible_digest.clone();
    opts.permission_authority = TrustedRolloutPermissionAuthority::new(move |m, d| {
        if m == auth_manifest && d == auth_digest {
            grant_cancel.cancel();
            Ok(Some(auth_permissions.clone()))
        } else {
            Ok(None)
        }
    });
    let cancelled = stage_glimmer_grpo_update(&job, &opts, 1, |_, rng, _| {
        rng.next_u64();
        Ok(Some(eligible.clone()))
    })
    .unwrap();
    assert!(cancelled.is_cancelled());
    assert_eq!(cancelled.groups_drawn(), 1);
    assert_eq!(cancelled.flat_groups(), 0);
    assert!(!cancelled.has_eligible_group());
    assert!(cancelled.is_empty());

    let mut opts = options();
    opts.permission_authority = TrustedRolloutPermissionAuthority::new(move |m, d| {
        Ok((m == manifest && d == flat_digest).then(|| permissions.clone()))
    });
    let capped = stage_glimmer_grpo_update(&job, &opts, 1, |_, rng, _| {
        rng.next_u64();
        Ok(Some(flat.clone()))
    })
    .unwrap();
    assert!(!capped.is_cancelled());
    assert!(!capped.has_eligible_group());
    assert_eq!(capped.groups_drawn(), 1);
    assert_eq!(capped.flat_groups(), 1);
    assert!(capped.is_empty());
    let cancelled = stage_glimmer_grpo_update(&job, &opts, 2, |_, rng, ordinal| {
        if ordinal == 1 {
            rng.next_u64();
            Ok(Some(flat.clone()))
        } else {
            opts.cancel.cancel();
            Ok(None)
        }
    })
    .unwrap();
    assert!(cancelled.is_cancelled());
    assert_eq!(cancelled.groups_drawn(), 1);
    assert_eq!(cancelled.flat_groups(), 1);
    assert!(cancelled.is_empty());
}

#[test]
fn glimmer_base_template_and_target_map_are_not_interchangeable_with_qwen() {
    let job: NativeTrainingJobSpec = fixture("grpo_job");
    let mut all = job.lora.clone();
    all.target_modules = crate::adapter::glimmer::Projection::ALL
        .iter()
        .map(|p| p.peft_suffix().into())
        .collect();
    assert_eq!(all.resolve_glimmer_target_specs().unwrap().len(), 416);
    for change in 0..10 {
        let mut bad = job.clone();
        match change {
            0 => bad.base.repo_id = glimmer::Tier::Int4.repository().into(),
            1 => bad.base.proof_base = true,
            2 => bad.base.revision = glimmer::Tier::Nvfp4.revision().into(),
            3 => bad.template.tokenizer_sha256 = bad.base.config_sha256.clone(),
            4 => bad.template.renderer_revision = "raw-jinja".into(),
            5 => bad.template.chat_template_sha256 = bad.base.config_sha256.clone(),
            6 => bad.lora.target_modules.push("q_proj".into()),
            7 => bad
                .lora
                .target_parameters
                .push("mlp.experts.down_proj".into()),
            8 => {
                bad.lora.rank_pattern.insert("unknown".into(), 2);
            }
            _ => bad.max_seq_len = glimmer::MAX_POSITION_EMBEDDINGS + 1,
        }
        assert!(bad.identity_digest().is_err(), "change {change}");
    }
}

#[test]
fn glimmer_text_interchange_refuses_unbound_media_even_when_authorized() {
    let job: NativeTrainingJobSpec = fixture("grpo_job");
    let mut sft: NativeTrainingJobSpec = fixture("supervised_job");
    for id in [glimmer::IMAGE_TOKEN_ID, glimmer::VIDEO_TOKEN_ID] {
        let mut dataset: SupervisedDatasetBundle = fixture("supervised");
        let mut rollout: RolloutInterchangeBundle = fixture("rollout");
        dataset.examples[0].token_ids[1] = id;
        sft.dataset_digest = dataset.dataset_digest().unwrap();
        for ep in &mut rollout.episodes {
            ep.turns[0].prompt_token_ids[1] = id;
        }
        let allowed = [
            sft.dataset_digest.clone(),
            rollout.canonical_digest().unwrap(),
        ];
        let approval: Value = fixture("test_authority");
        let binding: DataPermissionBinding =
            serde_json::from_value(approval["permissions"].clone()).unwrap();
        let authority = TrustedRolloutPermissionAuthority::new(move |manifest, digest| {
            Ok(
                (manifest == approval["manifest"] && allowed.iter().any(|a| a == digest))
                    .then(|| binding.clone()),
            )
        });
        assert!(
            matches!(SupervisedJobPlan::build_authorized(&sft, &dataset, &authority),
            Err(TrainingContractError::InvalidSupervisedExample {reason, ..}) if reason.contains("unbound Glimmer media"))
        );
        let ep = &rollout.episodes[0];
        assert!(
            matches!(validate_grpo_job_and_bundle(&job, &rollout, &ep.policy, &authority),
            Err(TrainingContractError::InvalidRolloutTurn {reason, ..}) if reason.contains("unbound Glimmer media"))
        );
        let turn = &ep.turns[0];
        let trace = PolicySampleTrace {
            prompt_token_ids: turn.prompt_token_ids.clone(),
            sampled_token_ids: turn.sampled_token_ids.clone(),
            processed_logprobs: turn.processed_logprobs.clone(),
            sampling_support: turn.sampling_support.clone(),
            action_mask: turn.action_mask.clone(),
            policy_identity: Some(ep.policy.clone()),
            trace_context: None,
            finish_reason: turn.finish_reason,
        };
        assert!(
            matches!(trace.to_rollout_turn(0, 0, &ep.attempt_id, vec![], Some(&ep.policy)),
            Err(TrainingContractError::InvalidRolloutTurn {reason, ..}) if reason.contains("unbound Glimmer media"))
        );
    }
}
