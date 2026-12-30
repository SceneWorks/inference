use super::*;

const JOB: &str = include_str!("../../../../../llm/testdata/nemochonk/training/job.json");
const BUNDLE: &str = include_str!("../../../../../llm/testdata/nemochonk/training/rollout.json");

fn job() -> NativeTrainingJobSpec {
    serde_json::from_str(JOB).unwrap()
}
fn bundle() -> RolloutInterchangeBundle {
    serde_json::from_str(BUNDLE).unwrap()
}

fn permission(group: &RolloutInterchangeBundle) -> TrustedRolloutPermissionAuthority {
    let manifest = group.dataset_manifest_digest.clone();
    let digest = group.canonical_digest().unwrap();
    let grant = group.permissions.clone();
    TrustedRolloutPermissionAuthority::new(move |m, h| {
        Ok((m == manifest && h == digest).then(|| grant.clone()))
    })
}

#[test]
fn portable_bridge_uses_pinned_mixed_precision_and_current_native_peft() {
    let job = job();
    assert_eq!(job.base, TrainingBaseSpec::official_nemo_chonk_nano());
    assert_eq!(job.template, TemplateIdentity::official_nemo_chonk_nano());
    let digest = job.identity_digest().unwrap();
    assert_eq!(
        digest,
        "sha256:184b7e2edbdc749daaf59719fb89d9f6c31cd472c0a1c1e276800fdd6a4d58b9"
    );
    let declared = job.lora.resolve_nemo_chonk_target_specs().unwrap();
    assert_eq!(job.lora, pilot_spec(16, 32., 20261214));
    assert_eq!(declared.len(), 16);
    let rows = bundle();
    let (verified, _) =
        validate_grpo_job_and_bundle(&job, &rows, &rows.episodes[0].policy, &permission(&rows))
            .unwrap();
    assert_eq!(verified.trainable_token_count, 4);
    assert_eq!(
        verified.bundle_digest,
        "sha256:277593c1b123d2049d09bdafea97766726a39f042ea1f2cc6015aa11e0f8f449"
    );
}

const REFERENCE: &str =
    include_str!("../../../../../llm/testdata/nemochonk/training/reference.json");

#[test]
fn sealed_reference_group_needs_its_own_approval_and_policy() {
    let job = job();
    let base = bundle();
    let reference: RolloutInterchangeBundle = serde_json::from_str(REFERENCE).unwrap();
    let current = &reference.episodes[0].policy;
    assert_eq!(
        current.adapter_digest.as_deref(),
        Some(peft::reference::DIGEST)
    );
    let (checked, _) =
        validate_grpo_job_and_bundle(&job, &reference, current, &permission(&reference)).unwrap();
    assert_eq!(
        checked.bundle_digest,
        "sha256:2fed44f5c12668f36e0f8cc966a23a400eb22f3a7342acef50f2af58c6604493"
    );
    assert!(validate_grpo_job_and_bundle(&job, &reference, current, &permission(&base)).is_err());
    assert!(validate_grpo_job_and_bundle(
        &job,
        &reference,
        &base.episodes[0].policy,
        &permission(&reference)
    )
    .is_err());
    // S6 is a serving identity proof. It supplies no matching optimizer checkpoint.
    assert!(
        validate_fresh_grpo_group(&job, &reference, current, &permission(&reference), None)
            .is_err()
    );
}

#[test]
fn no_requantized_proof_base_foreign_render_or_unresolved_target() {
    for bad in [
        "revision", "proof", "dtype", "repo", "template", "relative", "seed", "mask", "context",
        "rank", "targets",
    ] {
        let mut j = job();
        match bad {
            "revision" => j.base.revision.push('0'),
            "proof" => j.base.proof_base = true,
            "dtype" => j.base.build_dtype = "bf16".into(),
            "repo" => j.base.repo_id.make_ascii_lowercase(),
            "template" => j.template.renderer_revision.push('0'),
            "relative" => j.lora.target_modules[0] = "attention.wq".into(),
            "seed" => j.base.config_sha256.replace_range(0..1, "x"),
            "mask" => j
                .lora
                .target_parameters
                .push("layers.5.experts.0.w1".into()),
            "context" => j.max_seq_len = nano::MAX_POSITION_EMBEDDINGS + 1,
            "rank" => {
                j.lora
                    .rank_pattern
                    .insert("layers.0.attention.wq".into(), 4);
            }
            "targets" => j.lora.target_modules[0] = "layers.5.attention.wq ".into(),
            _ => unreachable!(),
        }
        assert!(j.identity_digest().is_err(), "admitted {bad}");
    }
}

#[test]
fn grant_mask_support_and_evidence_bind_each_action() {
    let job = job();
    let valid = bundle();
    let authority = permission(&valid);
    let policy = &valid.episodes[0].policy;
    validate_fresh_grpo_group(&job, &valid, policy, &authority, None).unwrap();
    for bad in [
        "policy",
        "episode",
        "attempt",
        "seed",
        "mask",
        "truncated",
        "media",
        "id",
        "regraded",
        "support",
        "greedy",
        "probability",
        "provenance",
        "permission",
        "split",
        "group",
        "empty_receipt",
        "alias",
        "draw",
        "receipt",
        "finish",
        "filtered",
    ] {
        let mut b = valid.clone();
        let ep = &mut b.episodes[1];
        let turn = &mut ep.turns[0];
        match bad {
            "policy" => ep.policy.policy_version = "base-step-1".into(),
            "episode" => ep.episode_id = valid.episodes[0].episode_id.clone(),
            "attempt" => turn.attempt_id = valid.episodes[0].turns[0].attempt_id.clone(),
            "seed" => turn.action_mask[0] = 1,
            "mask" => *turn.action_mask.last_mut().unwrap() = 0,
            "truncated" => *turn.sampled_token_ids.last_mut().unwrap() = 4500,
            "media" => turn.prompt_token_ids[1] = 10,
            "id" => turn.sampled_token_ids[0] = nano::VOCAB_SIZE as u32,
            "regraded" => ep.reward.reproducible = false,
            "support" => turn.sampling_support.temperature = 0.8,
            "greedy" => turn.sampling_support.top_k = 1,
            "probability" => turn.processed_logprobs[0] = 1.,
            "provenance" => b.producer_revision.push('x'),
            "permission" => b.permissions.derived_data_authorized = false,
            "split" => b.split = DatasetSplitKind::SealedFinal,
            "group" => {
                b.episodes.pop();
            }
            "alias" => ep.group_id.push(' '),
            "draw" => ep.attempt_id = valid.episodes[0].attempt_id.clone(),
            "receipt" => {
                ep.reward.evidence_digest = valid.episodes[0].reward.evidence_digest.clone()
            }
            "finish" => turn.finish_reason = crate::FinishReason::Cancelled,
            "filtered" => {
                turn.sampling_support.support_kind = SamplingSupportKind::TopKTopPFiltered
            }
            "empty_receipt" => ep.reward.evidence_digest = String::new(),
            _ => unreachable!(),
        }
        assert!(
            validate_grpo_job_and_bundle(&job, &b, policy, &authority).is_err(),
            "accepted {bad}"
        );
        if bad == "empty_receipt" {
            continue;
        }
        assert!(
            validate_grpo_job_and_bundle(&job, &b, policy, &permission(&b)).is_err(),
            "accepted reauthorized {bad}"
        );
    }
    let mut b = valid.clone();
    b.episodes[1].turns[0].processed_logprobs[0] -= 0.25;
    assert!(validate_grpo_job_and_bundle(&job, &b, policy, &authority).is_err());
    // Local trust binds all processed bits, independent of syntax checks.
    assert_ne!(
        valid.canonical_digest().unwrap(),
        b.canonical_digest().unwrap()
    );
    let mut filtered = valid.clone();
    for ep in &mut filtered.episodes {
        let support = &mut ep.turns[0].sampling_support;
        support.support_kind = SamplingSupportKind::TopKTopPFiltered;
        support.top_k = 8;
        support.top_p = 0.95;
    }
    assert!(validate_grpo_job_and_bundle(&job, &filtered, policy, &authority).is_err());
    validate_grpo_job_and_bundle(&job, &filtered, policy, &permission(&filtered)).unwrap();

    let mut shifted = job.clone();
    shifted.seed ^= 1;
    assert_ne!(
        job.identity_digest().unwrap(),
        shifted.identity_digest().unwrap()
    );
}

#[test]
fn supervised_plan_requires_exact_training_rights_and_masked_text() {
    let rows = bundle();
    let ep = &rows.episodes[0];
    let turn = &ep.turns[0];
    let mut dataset = SupervisedDatasetBundle {
        schema_version: rows.schema_version,
        producer_repo: rows.producer_repo,
        producer_revision: rows.producer_revision,
        dataset_manifest_digest: rows.dataset_manifest_digest,
        fixture_digest: rows.fixture_digest,
        split: rows.split,
        permissions: rows.permissions,
        examples: vec![SupervisedExample {
            example_id: ep.episode_id.clone(),
            task: ep.task.clone(),
            token_ids: [
                turn.prompt_token_ids.clone(),
                turn.sampled_token_ids.clone(),
            ]
            .concat(),
            loss_mask: turn.action_mask.clone(),
            template: ep.policy.template.clone(),
        }],
    };
    let mut j = job();
    j.objective = TrainingObjectiveKind::SupervisedLora;
    j.grpo = None;
    j.dataset_digest = dataset.dataset_digest().unwrap();
    let manifest = dataset.dataset_manifest_digest.clone();
    let digest = j.dataset_digest.clone();
    let grant = dataset.permissions.clone();
    let authority = TrustedRolloutPermissionAuthority::new(move |m, h| {
        Ok((m == manifest && h == digest).then(|| grant.clone()))
    });
    SupervisedJobPlan::build_authorized(&j, &dataset, &authority).unwrap();
    assert!(SupervisedJobPlan::build(&j, &dataset).is_err());
    j.producer_revision.push('x');
    assert!(SupervisedJobPlan::build_authorized(&j, &dataset, &authority).is_err());
    j.producer_revision = dataset.producer_revision.clone();
    dataset.examples[0].token_ids[2] += 1;
    j.dataset_digest = dataset.dataset_digest().unwrap();
    assert!(SupervisedJobPlan::build_authorized(&j, &dataset, &authority).is_err());
    let example = &mut dataset.examples[0];
    example.loss_mask[0] = 1;
    assert!(validate_example(example).is_err());
    example.loss_mask[0] = 0;
    example.token_ids[2] = nano::VOCAB_SIZE as u32;
    assert!(validate_example(example).is_err());
}

#[test]
fn checkpoint_requires_committed_pair_and_distinct_next_group() {
    let mut j = job();
    j.lora = pilot_spec(1, 1., j.seed);
    j.lora.target_modules.truncate(1);
    let t = j.lora.resolve_nemo_chonk_target_specs().unwrap().remove(0);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("peft");
    let payload = PeftTensorPayload {
        layer: t.layer,
        projection: t.projection,
        dtype: crate::adapter::SafetensorsDType::F32,
        rank: t.rank,
        in_features: t.in_features,
        out_features: t.out_features,
        lora_a_bytes: vec![0; t.in_features * 4],
        lora_b_bytes: vec![0; t.out_features * 4],
    };
    let peft = peft::write_peft_adapter(&dir, &j.lora, &[payload]).unwrap();
    let moments: Vec<_> = factor_shapes(&j.lora)
        .unwrap()
        .into_iter()
        .map(|(param_key, shape)| {
            let zeros = vec![0.; shape.iter().product()];
            AdamWMomentEntry {
                param_key,
                shape,
                m: zeros.clone(),
                v: zeros,
            }
        })
        .collect();
    let first = bundle();
    let mut input = ResumeWriteInput {
        step: 1,
        optimizer_step: 1,
        policy_state: PolicyResumeState {
            policy_version: "base-step-1".into(),
            accepted_groups: 1,
            rejected_groups: 0,
            flat_reward_groups: 0,
            last_committed_group_ids: vec![first.episodes[0].group_id.clone()],
            last_committed_episode_ids: first
                .episodes
                .iter()
                .map(|ep| ep.episode_id.clone())
                .collect(),
        },
        rng_state: RngResumeState {
            seed: j.seed,
            step_cursor: 1,
            draw_counter: 2,
            stream_version: TRAINING_RNG_STREAM_VERSION.into(),
        },
        metrics: TrainingMetricsSnapshot {
            loss: 1.,
            mean_reward: Some(0.5),
            kl_divergence: Some(0.),
            grad_norm: 0.,
            tokens_processed: 4,
        },
        optimizer_state_safetensors: encode_adamw_state_safetensors(1, &moments).unwrap(),
    };
    let open = |r: &CommittedResumeReceipt| {
        read_and_validate_resume_with_pins(
            &r.resume_dir,
            &j,
            Some(&r.checkpoint_digest),
            Some(&r.adapter_digest),
        )
    };
    let mut supervised = j.clone();
    supervised.objective = TrainingObjectiveKind::SupervisedLora;
    supervised.grpo = None;
    let mut step = input.clone();
    step.policy_state = PolicyResumeState {
        policy_version: "supervised-step-1".into(),
        accepted_groups: 0,
        rejected_groups: 0,
        flat_reward_groups: 0,
        last_committed_group_ids: vec![],
        last_committed_episode_ids: vec![],
    };
    step.metrics.mean_reward = None;
    step.metrics.kl_divergence = None;
    let sft = tmp.path().join("supervised");
    let committed = write_committed_resume(&sft, &supervised, &peft, &step).unwrap();
    let sft_prior = CommittedPolicy::open(
        &supervised,
        &ResumeSource {
            peft_dir: dir.clone(),
            resume_dir: sft,
        },
        &committed.checkpoint_digest,
        &committed.adapter_digest,
    )
    .unwrap();
    validate_supervised_resume_invariants(sft_prior.bundle(), &supervised).unwrap();
    assert!(open(&committed).is_err());

    let mut stale = input.clone();
    stale.rng_state.step_cursor = 0;
    let stale_dir = tmp.path().join("stale");
    assert!(write_committed_resume(&stale_dir, &j, &peft, &stale).is_err());
    stale = input.clone();
    stale.policy_state.last_committed_episode_ids[1] = first.episodes[0].episode_id.clone();
    assert!(write_committed_resume(&stale_dir, &j, &peft, &stale).is_err());
    assert!(!stale_dir.exists());
    let cancelled =
        write_cancelled_resume(&tmp.path().join("cancelled"), &j, &peft, &input).unwrap();
    assert!(open(&cancelled).is_err());
    let path = tmp.path().join("resume");
    let receipt = write_committed_resume(&path, &j, &peft, &input).unwrap();
    assert!(read_and_validate_resume(&path, &j).is_err());
    assert!(read_and_validate_resume_with_pins(
        &path,
        &j,
        Some(&receipt.checkpoint_digest),
        Some(peft::reference::DIGEST)
    )
    .is_err());
    let source = ResumeSource {
        peft_dir: dir.clone(),
        resume_dir: path.clone(),
    };
    let prior = CommittedPolicy::open(
        &j,
        &source,
        &receipt.checkpoint_digest,
        &receipt.adapter_digest,
    )
    .unwrap();
    assert_eq!(prior.bundle(), &open(&receipt).unwrap());
    let mut next: RolloutInterchangeBundle = serde_json::from_str(REFERENCE).unwrap();
    for ep in &mut next.episodes {
        ep.policy.adapter_digest = Some(receipt.adapter_digest.clone());
    }
    let check = |rows: &RolloutInterchangeBundle| {
        validate_fresh_grpo_group(
            &j,
            rows,
            &rows.episodes[0].policy,
            &permission(rows),
            Some(&prior),
        )
    };
    check(&next).unwrap();
    assert!(check(&first).is_err());
    next.episodes[1].episode_id = first.episodes[1].episode_id.clone();
    assert!(check(&next).is_err());
    let bad = tmp.path().join("bad");
    input.optimizer_state_safetensors = encode_adamw_state_safetensors(1, &moments[..1]).unwrap();
    assert!(write_committed_resume(&bad, &j, &peft, &input).is_err());
    let mut masters: BTreeMap<_, _> = moments
        .iter()
        .map(|m| (m.param_key.clone(), m.m.clone()))
        .collect();
    masters.values_mut().next().unwrap()[0] = 1.;
    input.optimizer_state_safetensors =
        encode_adamw_state_with_master_params_safetensors(1, &moments, Some(&masters)).unwrap();
    assert!(write_committed_resume(&bad, &j, &peft, &input).is_err());
    assert!(!bad.exists());
    std::fs::write(path.join(RESUME_OPTIMIZER_FILENAME), b"changed").unwrap();
    assert!(open(&receipt).is_err());
    assert!(verify_resume_peft_binding(&dir, prior.bundle()).is_err());
}
