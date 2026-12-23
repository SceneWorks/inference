# Glimmer 1.5 training interchange for DW-688

The bridge can pin the inference commit containing these files. This portable
fixture verifies serialization and arithmetic. Its sampled rows, reward rubric,
permission record and checkpoint metrics are synthetic. Only the prompt, token
vocabulary and adapter inputs come from the frozen publisher and PEFT fixtures.
The fixture grants no permission to train on real data.

## Wire contract

| File | Rust reader | Binding |
| --- | --- | --- |
| `supervised_job.json`, `grpo_job.json` | `NativeTrainingJobSpec` | `sceneworks.llm_lora_job.v1` |
| `supervised.json` | `SupervisedDatasetBundle` | `devworks.rollout_interchange.v1` with masked causal sequences |
| `rollout.json` | `RolloutInterchangeBundle` | Same schema with a complete scored group |
| `options.json` | Public fields of `GrpoJobOptions` | The process supplies its own cancellation flag and permission authority |
| `test_authority.json` | Test-only lookup in `training/glimmer_tests.rs` | Approved fixture manifest and exact canonical bundle digests |
| `expected.json` | Independent Python results | Job, rollout, sampled probabilities, advantages and losses |
| `checkpoint.json` | `ResumeState`, `PolicyResumeState` and file digests | `sceneworks.llm_lora_resume.v1` |

The additive wire family is `glimmer`. Qwen tags and canonical digest domains
stay unchanged. Older readers that lack the new family must reject the job.
Use `TrainingBaseSpec::official_glimmer()` and verify the actual sealed model
with `validate_against_glimmer`. Use `LoraTrainingSpec::resolve_glimmer_target_specs`
to expand the exact projection map and overrides. The job lists all eight
projection types in the independent PEFT fixture. The complete model has 416
eligible projections. An unqualified `q_proj` also matches the vision tower and
fails. Use `self_attn.q_proj` for every language layer or fully qualified names
for a subset.

## Capture and admission

1. Load the pinned BF16 base and `glimmer::load_tokenizer`. Construct
   `glimmer::Chat::for_request(req)` and use the same instance for `encode` and
   `observe_glimmer_policy_base_for_chat`. Build
   `PolicyIdentity` from the active version and the loaded adapter digest, if any.
   `TemplateIdentity::official_glimmer(date)` records the publisher template
   hash and the transformed MiniJinja source hash with the exact UTC date.
   For replay, set `PolicyTraceContext.template` to the job template. A driver
   rendering directly can construct `Chat::with_date(job.template.glimmer_date()?)`.
   Keep that date for every prefix and avoid per-render overrides.
2. Convert the native `PolicySampleTrace` with `to_rollout_turn` against an
   independently known policy. Preserve the expanded prompt, hidden reasoning,
   visible token IDs, terminating token, per-draw processed log probabilities,
   support, masks, tool receipts and context epoch. V1 transports text only.
   Media inference still captures the expanded IDs, but conversion to a training
   turn and admission of supervised sequences reject unbound image and video
   placeholders because v1 carries no frames or grids. Prompt and tool positions
   carry zero action weight. Glimmer defaults to temperature 1, top-p 0.95 and
   top-k 64. GRPO refuses unsupported constraints, penalties and greedy sampling.
3. The DevWorks driver must sample fresh attempts from the current policy on
   the same task, score them independently and supply the complete reproducible
   training group. It must authorize the exact manifest and canonical bundle
   digest through a trusted local lookup. The bundle cannot authorize itself.
   Populate `TrustedRolloutPermissionAuthority` out of band. Never load the
   test lookup as production authorization.
4. For supervised training the job's dataset digest is the full
   `SupervisedDatasetBundle::dataset_digest()`. Use `SupervisedJobPlan::build_authorized`.
   For GRPO the job pins the dataset manifest. Call `validate_grpo_job_and_bundle`
   for every group with the active policy. The authority separately checks
   `RolloutInterchangeBundle::canonical_digest()`, including sampled IDs, policy,
   rewards and permissions. A flat group skips the update.
5. Commit every successful GRPO step to distinct PEFT and resume directories.
   Use `training::peft_export::write_glimmer_peft_adapter` and `write_committed_resume`.
   Pin the checkpoint and adapter receipts, advance the active digest and use
   `next_grpo_policy_version`. Sample the next group from that updated policy.
   For resume use `read_and_validate_resume_with_pins`, the objective's resume
   invariants, `verify_resume_peft_binding` and `validate_peft_dir_for_base`.
   Restore the exact optimizer shapes and step, verify the master values against
   the PEFT payload, restore the RNG cursor and recheck data authorization.

## Reproduction

Run from the inference root with the host build slot configured. These checks
run no learned layers.

```sh
python3 crates/llm/testdata/glimmer/generate_training.py
git diff --exit-code -- crates/llm/testdata/glimmer/training
cargo test --locked -p core-llm --lib glimmer
cargo test --locked -p core-llm --lib dw475
```

The Python standard library computes the v1 digests, two-token nucleus over
202,048 finite logits, full-vocabulary masked cross-entropy, population-standardized
advantages, clipped GRPO objective and k3 KL term. It independently serializes
the PEFT config, 16 F32 factors, AdamW moments and masters, RNG, policy and
manifest. Tests require exact digests and emitted f32 log probabilities. Absolute
tolerance is 2e-11 for the full-vocabulary cross-entropy sum and 1e-12 for GRPO.

The rejection tests change the adapter or active version, mix cases, remove a
group member, leak a prompt mask, corrupt a probability, modify a reward after
approval, request an unauthorized destination, substitute another LoRA scaling
rule, cancel a checkpoint and remove the commit manifest. Real MLX and CUDA
training witnesses require fresh authorized DevWorks groups through the manual
proof workflow.
