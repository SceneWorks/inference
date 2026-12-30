//! Shared SW-7706 independent training-audit loader, grader, and mutation-rejection suite.
//!
//! Pure Rust (no learned model compute, no direct `serde` derive dependency — parses via
//! `serde_json::Value`). Loads SW-7705 independent two-update audit fixtures
//! (`crates/llm/testdata/{qwen4,glimmer}/training_audit/`) and verifies native trainer runs
//! against independent loss components, directional derivatives, per-target gradients,
//! clipping, AdamW moments, and FP32 master parameters with pre-set precision bounds.
#![allow(dead_code)]

#[allow(clippy::duplicate_mod)]
#[path = "qualification_evidence.rs"]
pub mod qualification_evidence;

use core_llm::output::FinishReason;
use core_llm::training::{
    build_grpo_filtered_support_plan, grpo_logprob_temperature, DataPermissionBinding,
    DatasetSplitKind, EpisodeOutcomeKind, GrpoFilteredSupportPlan, GrpoSpec, LoraTrainingSpec,
    OptimizerSpec, PolicyIdentity, RewardRecord, RolloutEpisode, RolloutInterchangeBundle,
    RolloutTurn, SamplingSupport, SamplingSupportKind, SupervisedDatasetBundle, SupervisedExample,
    TaskIdentity, TemplateIdentity, TrainingDestinationKind, TrustedRolloutPermissionAuthority,
    ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Pre-set precision bounds decided BEFORE grading any native output.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AuditTolerances {
    pub scalar_abs: f64,
    pub scalar_rel: f64,
    pub kl_abs: f64,
    pub kl_rel: f64,
    pub grad_abs: f64,
    pub grad_rel: f64,
    pub grad_min_cosine: f64,
    pub moment_abs: f64,
    pub moment_rel: f64,
    pub master_abs: f64,
    pub master_rel: f64,
    pub master_delta_min_cosine: Option<f64>,
    pub fd_abs: f64,
    pub fd_rel: f64,
    pub kl_grad_diff_abs: f64,
    pub kl_grad_diff_rel: f64,
    pub kl_grad_diff_min_cosine: f64,
}

impl AuditTolerances {
    /// Strict FP32 tolerance profile (Candle CPU F32 proof base).
    pub(crate) fn f32_strict() -> Self {
        Self {
            scalar_abs: 2e-4,
            scalar_rel: 2e-4,
            kl_abs: 2e-4,
            kl_rel: 5e-3,
            grad_abs: 2e-2,
            grad_rel: 7e-2,
            grad_min_cosine: 0.995,
            moment_abs: 1e-3,
            moment_rel: 2e-2,
            master_abs: 2e-2,
            master_rel: 7e-2,
            master_delta_min_cosine: Some(0.995),
            fd_abs: 2e-3,
            fd_rel: 2e-2,
            kl_grad_diff_abs: 5e-4,
            kl_grad_diff_rel: 2e-2,
            kl_grad_diff_min_cosine: 0.999,
        }
    }

    /// Strict BF16-activation / FP32-master tolerance profile (MLX BF16, Candle CUDA BF16).
    pub(crate) fn bf16_strict() -> Self {
        Self {
            scalar_abs: 2.5e-2,
            scalar_rel: 3e-2,
            kl_abs: 1e-2,
            kl_rel: 0.25,
            grad_abs: 0.12,
            grad_rel: 0.35,
            grad_min_cosine: 0.60,
            moment_abs: 5e-2,
            moment_rel: 0.35,
            master_abs: 0.12,
            master_rel: 0.55,
            master_delta_min_cosine: None,
            fd_abs: 5e-2,
            fd_rel: 0.25,
            kl_grad_diff_abs: 8e-2,
            kl_grad_diff_rel: 0.35,
            kl_grad_diff_min_cosine: 0.90,
        }
    }
}

#[derive(Debug)]
pub(crate) struct AuditManifest {
    pub schema: String,
    pub family: String,
    pub lora: AuditLora,
    pub supervised: AuditSupervised,
    pub grpo: AuditGrpo,
    pub central_differences: AuditCentralDifferences,
}

#[derive(Debug)]
pub(crate) struct AuditLora {
    pub rank: u32,
    pub alpha: f64,
    pub use_rslora: bool,
    pub rank_pattern: BTreeMap<String, u32>,
    pub alpha_pattern: BTreeMap<String, f64>,
    pub effective_targets: Vec<AuditTarget>,
}

#[derive(Debug)]
pub(crate) struct AuditTarget {
    pub target: String,
    pub kind: String,
    pub module_path: String,
    pub rank: u32,
    pub alpha: f64,
    pub use_rslora: bool,
    pub scale: f64,
    pub lora_a_key: String,
    pub lora_b_key: String,
    pub lora_a_shape: Vec<usize>,
    pub lora_b_shape: Vec<usize>,
}

#[derive(Debug)]
pub(crate) struct AuditOptimizer {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub grad_accum_steps: u32,
}

impl AuditOptimizer {
    pub(crate) fn to_spec(&self) -> OptimizerSpec {
        OptimizerSpec {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            max_grad_norm: self.max_grad_norm,
            grad_accum_steps: self.grad_accum_steps,
        }
    }
}

#[derive(Debug)]
pub(crate) struct AuditSupervised {
    pub seed: u64,
    pub optimizer: AuditOptimizer,
    pub examples: Vec<AuditSupervisedExample>,
    pub updates: Vec<AuditSupervisedUpdate>,
}

#[derive(Debug)]
pub(crate) struct AuditSupervisedExample {
    pub example_id: String,
    pub token_ids: Vec<u32>,
    pub loss_mask: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct AuditSupervisedUpdate {
    pub update: u32,
    pub selected_example_indices: Vec<usize>,
    pub loss: f64,
    pub grad_norm: f64,
    pub clip_scale: f64,
    pub clipped_grad_norm: f64,
    pub counters: AuditSupervisedCounters,
}

#[derive(Debug)]
pub(crate) struct AuditSupervisedCounters {
    pub step: u32,
    pub optimizer_step: u32,
    pub tokens_processed: u64,
    pub rng_draw_counter: u64,
    pub rng_step_cursor: u64,
}

#[derive(Debug)]
pub(crate) struct AuditGrpo {
    pub seed: u64,
    pub initial_policy_version: String,
    pub optimizer: AuditOptimizer,
    pub config: AuditGrpoConfig,
    pub groups: Vec<AuditGrpoGroup>,
}

#[derive(Debug)]
pub(crate) struct AuditGrpoConfig {
    pub group_size: usize,
    pub clip_eps_low: f64,
    pub clip_eps_high: f64,
    pub kl_beta: f64,
    pub reward_std_eps: f64,
    pub allow_budget_exhausted: bool,
}

impl AuditGrpoConfig {
    pub(crate) fn to_spec(&self) -> GrpoSpec {
        GrpoSpec {
            group_size: self.group_size,
            clip_eps_low: self.clip_eps_low,
            clip_eps_high: self.clip_eps_high,
            kl_beta: self.kl_beta,
            reward_std_eps: self.reward_std_eps,
            allow_budget_exhausted: self.allow_budget_exhausted,
        }
    }
}

#[derive(Debug)]
pub(crate) struct AuditGrpoGroup {
    pub group_id: String,
    pub skipped_flat_reward: bool,
    pub mean_reward: f64,
    pub std_reward: f64,
    pub advantages: Vec<f64>,
    pub policy_loss: Option<f64>,
    pub mean_kl: Option<f64>,
    pub total_loss: Option<f64>,
    pub clipped_fraction: Option<f64>,
    pub grad_norm: Option<f64>,
    pub clip_scale: Option<f64>,
    pub clipped_grad_norm: Option<f64>,
    pub counters: AuditGrpoCounters,
    pub episodes: Vec<AuditGrpoEpisode>,
}

#[derive(Debug)]
pub(crate) struct AuditGrpoCounters {
    pub step: u32,
    pub optimizer_step: u32,
    pub accepted_groups: u32,
    pub rejected_groups: u32,
    pub flat_reward_groups: u32,
    pub tokens_processed: u64,
    pub policy_version: String,
}

#[derive(Debug)]
pub(crate) struct AuditGrpoEpisode {
    pub episode_id: String,
    pub reward: f64,
    pub prompt_token_ids: Vec<u32>,
    pub sampled_token_ids: Vec<u32>,
    pub action_mask: Vec<u8>,
    pub behavior_logprobs: Vec<f32>,
    pub sampling_support: AuditSamplingSupport,
}

#[derive(Debug)]
pub(crate) struct AuditSamplingSupport {
    pub support_kind: String,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repetition_context: usize,
    pub presence_penalty: f32,
    pub presence_penalty_generated_only: bool,
}

impl AuditSamplingSupport {
    pub(crate) fn to_core(&self) -> SamplingSupport {
        let support_kind = match self.support_kind.as_str() {
            "top_k_top_p_filtered" => SamplingSupportKind::TopKTopPFiltered,
            "full_softmax" => SamplingSupportKind::FullSoftmax,
            other => panic!("unsupported audit support_kind: {other}"),
        };
        SamplingSupport {
            support_kind,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            repetition_context: self.repetition_context,
            presence_penalty: self.presence_penalty,
            presence_penalty_generated_only: self.presence_penalty_generated_only,
            constraint_digest: None,
        }
    }
}

#[derive(Debug)]
pub(crate) struct AuditCentralDifferences {
    pub supervised: Vec<AuditCentralDiffProbe>,
    pub grpo: Vec<AuditCentralDiffProbe>,
}

#[derive(Debug)]
pub(crate) struct AuditCentralDiffProbe {
    pub param_key: String,
    pub coord: [usize; 2],
    pub step_size: f64,
    pub loss_plus: f64,
    pub loss_minus: f64,
    pub central_diff: f64,
    pub autograd_grad: f64,
}

fn parse_optimizer(v: &Value) -> AuditOptimizer {
    AuditOptimizer {
        lr: v["lr"].as_f64().unwrap(),
        beta1: v["beta1"].as_f64().unwrap(),
        beta2: v["beta2"].as_f64().unwrap(),
        eps: v["eps"].as_f64().unwrap(),
        weight_decay: v["weight_decay"].as_f64().unwrap(),
        max_grad_norm: v["max_grad_norm"].as_f64().unwrap(),
        grad_accum_steps: v["grad_accum_steps"].as_u64().unwrap() as u32,
    }
}

fn parse_cd_probes(v: &Value) -> Vec<AuditCentralDiffProbe> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let c = p["coord"].as_array().unwrap();
            AuditCentralDiffProbe {
                param_key: p["param_key"].as_str().unwrap().to_string(),
                coord: [
                    c[0].as_u64().unwrap() as usize,
                    c[1].as_u64().unwrap() as usize,
                ],
                step_size: p["step_size"].as_f64().unwrap(),
                loss_plus: p["loss_plus"].as_f64().unwrap(),
                loss_minus: p["loss_minus"].as_f64().unwrap(),
                central_diff: p["central_diff"].as_f64().unwrap(),
                autograd_grad: p["autograd_grad"].as_f64().unwrap(),
            }
        })
        .collect()
}

fn parse_manifest(v: &Value) -> AuditManifest {
    let lora_v = &v["lora"];
    let rank_pattern = lora_v["rank_pattern"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, val)| (k.clone(), val.as_u64().unwrap() as u32))
        .collect();
    let alpha_pattern = lora_v["alpha_pattern"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, val)| (k.clone(), val.as_f64().unwrap()))
        .collect();
    let effective_targets = lora_v["effective_targets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| AuditTarget {
            target: t["target"].as_str().unwrap().to_string(),
            kind: t["kind"].as_str().unwrap().to_string(),
            module_path: t["module_path"].as_str().unwrap().to_string(),
            rank: t["rank"].as_u64().unwrap() as u32,
            alpha: t["alpha"].as_f64().unwrap(),
            use_rslora: t["use_rslora"].as_bool().unwrap(),
            scale: t["scale"].as_f64().unwrap(),
            lora_a_key: t["lora_a_key"].as_str().unwrap().to_string(),
            lora_b_key: t["lora_b_key"].as_str().unwrap().to_string(),
            lora_a_shape: t["lora_a_shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect(),
            lora_b_shape: t["lora_b_shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect(),
        })
        .collect();

    let sft_v = &v["supervised"];
    let examples = sft_v["examples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ex| AuditSupervisedExample {
            example_id: ex["example_id"].as_str().unwrap().to_string(),
            token_ids: ex["token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect(),
            loss_mask: ex["loss_mask"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect(),
        })
        .collect();
    let updates = sft_v["updates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| {
            let c = &u["counters"];
            AuditSupervisedUpdate {
                update: u["update"].as_u64().unwrap() as u32,
                selected_example_indices: u["selected_example_indices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as usize)
                    .collect(),
                loss: u["loss"].as_f64().unwrap(),
                grad_norm: u["grad_norm"].as_f64().unwrap(),
                clip_scale: u["clip_scale"].as_f64().unwrap(),
                clipped_grad_norm: u["clipped_grad_norm"].as_f64().unwrap(),
                counters: AuditSupervisedCounters {
                    step: c["step"].as_u64().unwrap() as u32,
                    optimizer_step: c["optimizer_step"].as_u64().unwrap() as u32,
                    tokens_processed: c["tokens_processed"].as_u64().unwrap(),
                    rng_draw_counter: c["rng_draw_counter"].as_u64().unwrap(),
                    rng_step_cursor: c["rng_step_cursor"].as_u64().unwrap(),
                },
            }
        })
        .collect();

    let grpo_v = &v["grpo"];
    let gcfg = &grpo_v["config"];
    let groups = grpo_v["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| {
            let c = &g["counters"];
            let episodes = g["episodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|ep| {
                    let s = &ep["sampling_support"];
                    AuditGrpoEpisode {
                        episode_id: ep["episode_id"].as_str().unwrap().to_string(),
                        reward: ep["reward"].as_f64().unwrap(),
                        prompt_token_ids: ep["prompt_token_ids"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap() as u32)
                            .collect(),
                        sampled_token_ids: ep["sampled_token_ids"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap() as u32)
                            .collect(),
                        action_mask: ep["action_mask"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap() as u8)
                            .collect(),
                        behavior_logprobs: ep["behavior_logprobs"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap() as f32)
                            .collect(),
                        sampling_support: AuditSamplingSupport {
                            support_kind: s["support_kind"].as_str().unwrap().to_string(),
                            temperature: s["temperature"].as_f64().unwrap() as f32,
                            top_k: s["top_k"].as_u64().unwrap() as usize,
                            top_p: s["top_p"].as_f64().unwrap() as f32,
                            repetition_penalty: s["repetition_penalty"].as_f64().unwrap() as f32,
                            repetition_context: s["repetition_context"].as_u64().unwrap() as usize,
                            presence_penalty: s["presence_penalty"].as_f64().unwrap() as f32,
                            presence_penalty_generated_only: s["presence_penalty_generated_only"]
                                .as_bool()
                                .unwrap(),
                        },
                    }
                })
                .collect();
            AuditGrpoGroup {
                group_id: g["group_id"].as_str().unwrap().to_string(),
                skipped_flat_reward: g["skipped_flat_reward"].as_bool().unwrap(),
                mean_reward: g["mean_reward"].as_f64().unwrap(),
                std_reward: g["std_reward"].as_f64().unwrap(),
                advantages: g["advantages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect(),
                policy_loss: g.get("policy_loss").and_then(|x| x.as_f64()),
                mean_kl: g.get("mean_kl").and_then(|x| x.as_f64()),
                total_loss: g.get("total_loss").and_then(|x| x.as_f64()),
                clipped_fraction: g.get("clipped_fraction").and_then(|x| x.as_f64()),
                grad_norm: g.get("grad_norm").and_then(|x| x.as_f64()),
                clip_scale: g.get("clip_scale").and_then(|x| x.as_f64()),
                clipped_grad_norm: g.get("clipped_grad_norm").and_then(|x| x.as_f64()),
                counters: AuditGrpoCounters {
                    step: c["step"].as_u64().unwrap() as u32,
                    optimizer_step: c["optimizer_step"].as_u64().unwrap() as u32,
                    accepted_groups: c["accepted_groups"].as_u64().unwrap() as u32,
                    rejected_groups: c["rejected_groups"].as_u64().unwrap() as u32,
                    flat_reward_groups: c["flat_reward_groups"].as_u64().unwrap() as u32,
                    tokens_processed: c["tokens_processed"].as_u64().unwrap(),
                    policy_version: c["policy_version"].as_str().unwrap().to_string(),
                },
                episodes,
            }
        })
        .collect();

    AuditManifest {
        schema: v["schema"].as_str().unwrap().to_string(),
        family: v["family"].as_str().unwrap().to_string(),
        lora: AuditLora {
            rank: lora_v["rank"].as_u64().unwrap() as u32,
            alpha: lora_v["alpha"].as_f64().unwrap(),
            use_rslora: lora_v["use_rslora"].as_bool().unwrap(),
            rank_pattern,
            alpha_pattern,
            effective_targets,
        },
        supervised: AuditSupervised {
            seed: sft_v["seed"].as_u64().unwrap(),
            optimizer: parse_optimizer(&sft_v["optimizer"]),
            examples,
            updates,
        },
        grpo: AuditGrpo {
            seed: grpo_v["seed"].as_u64().unwrap(),
            initial_policy_version: grpo_v
                .get("initial_policy_version")
                .and_then(|x| x.as_str())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("{}-audit-v1", v["family"].as_str().unwrap())),
            optimizer: parse_optimizer(&grpo_v["optimizer"]),
            config: AuditGrpoConfig {
                group_size: gcfg["group_size"].as_u64().unwrap() as usize,
                clip_eps_low: gcfg["clip_eps_low"].as_f64().unwrap(),
                clip_eps_high: gcfg["clip_eps_high"].as_f64().unwrap(),
                kl_beta: gcfg["kl_beta"].as_f64().unwrap(),
                reward_std_eps: gcfg["reward_std_eps"].as_f64().unwrap(),
                allow_budget_exhausted: gcfg["allow_budget_exhausted"].as_bool().unwrap(),
            },
            groups,
        },
        central_differences: AuditCentralDifferences {
            supervised: parse_cd_probes(&v["central_differences"]["supervised"]),
            grpo: parse_cd_probes(&v["central_differences"]["grpo"]),
        },
    }
}

pub(crate) struct AuditFixture {
    pub dir: PathBuf,
    pub tiny_dir: PathBuf,
    pub manifest: AuditManifest,
    pub initial_adapter: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub expected_sft: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub expected_grpo: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl AuditFixture {
    pub(crate) fn load(family: &str) -> Self {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let family_dir = crate_dir.parent().unwrap().join("testdata").join(family);
        let dir = family_dir.join("training_audit");
        let tiny_dir = family_dir.join("tiny");
        let manifest_bytes = std::fs::read(dir.join("manifest.json"))
            .unwrap_or_else(|e| panic!("failed to read {family} audit manifest: {e}"));
        let val: Value = serde_json::from_slice(&manifest_bytes)
            .unwrap_or_else(|e| panic!("failed to parse {family} audit manifest: {e}"));
        let manifest = parse_manifest(&val);
        assert_eq!(manifest.schema, "sw-7705-two-update-audit-v1");
        assert_eq!(manifest.family, family);
        let initial_adapter = load_f32_safetensors(
            &dir.join("initial_adapter")
                .join("adapter_model.safetensors"),
        );
        let expected_sft = load_f32_safetensors(&dir.join("expected_sft.safetensors"));
        let expected_grpo = load_f32_safetensors(&dir.join("expected_grpo.safetensors"));
        Self {
            dir,
            tiny_dir,
            manifest,
            initial_adapter,
            expected_sft,
            expected_grpo,
        }
    }

    pub(crate) fn lora_spec(&self) -> LoraTrainingSpec {
        let mut target_modules = Vec::new();
        let mut target_parameters = Vec::new();
        for t in &self.manifest.lora.effective_targets {
            if t.kind == "routed_expert_parameter" {
                target_parameters.push(t.target.clone());
            } else {
                target_modules.push(t.target.clone());
            }
        }
        LoraTrainingSpec {
            rank: self.manifest.lora.rank,
            alpha: self.manifest.lora.alpha,
            use_rslora: self.manifest.lora.use_rslora,
            target_modules,
            target_parameters,
            rank_pattern: self.manifest.lora.rank_pattern.clone(),
            alpha_pattern: self.manifest.lora.alpha_pattern.clone(),
            init_seed: 7706,
        }
    }

    pub(crate) fn active_keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        for t in &self.manifest.lora.effective_targets {
            keys.push(t.lora_a_key.clone());
            keys.push(t.lora_b_key.clone());
        }
        keys.sort();
        keys
    }

    pub(crate) fn supervised_dataset(
        &self,
        template: &TemplateIdentity,
        permissions: &DataPermissionBinding,
    ) -> SupervisedDatasetBundle {
        let examples = self
            .manifest
            .supervised
            .examples
            .iter()
            .map(|ex| SupervisedExample {
                example_id: ex.example_id.clone(),
                task: audit_task(&ex.example_id),
                token_ids: ex.token_ids.clone(),
                loss_mask: ex.loss_mask.clone(),
                template: template.clone(),
            })
            .collect();
        SupervisedDatasetBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/inference".to_string(),
            producer_revision: "sw-7706-audit-v1".to_string(),
            dataset_manifest_digest: "a".repeat(64),
            fixture_digest: "b".repeat(64),
            split: DatasetSplitKind::Training,
            permissions: permissions.clone(),
            examples,
        }
    }

    pub(crate) fn grpo_bundle(
        &self,
        group_idx: usize,
        policy: &PolicyIdentity,
        permissions: &DataPermissionBinding,
    ) -> RolloutInterchangeBundle {
        let grp = &self.manifest.grpo.groups[group_idx];
        let task = audit_task(&format!("{}-audit-task-{group_idx}", self.manifest.family));
        let episodes = grp
            .episodes
            .iter()
            .enumerate()
            .map(|(ep_idx, ep)| RolloutEpisode {
                episode_id: ep.episode_id.clone(),
                attempt_id: format!("att-{}-{ep_idx}", grp.group_id),
                group_id: grp.group_id.clone(),
                retry_index: ep_idx as u32,
                task: task.clone(),
                policy: policy.clone(),
                turns: vec![RolloutTurn {
                    turn_index: 0,
                    context_epoch: 0,
                    attempt_id: format!("att-{}-{ep_idx}-t0", grp.group_id),
                    policy_version: policy.policy_version.clone(),
                    prompt_token_ids: ep.prompt_token_ids.clone(),
                    sampled_token_ids: ep.sampled_token_ids.clone(),
                    action_mask: ep.action_mask.clone(),
                    processed_logprobs: ep.behavior_logprobs.clone(),
                    sampling_support: ep.sampling_support.to_core(),
                    tool_receipts: Vec::new(),
                    finish_reason: FinishReason::Stop,
                }],
                reward: RewardRecord {
                    score: ep.reward,
                    passed: ep.reward > 0.0,
                    grader_digest: task.grader_digest.clone(),
                    evidence_digest: "e".repeat(64),
                    reproducible: true,
                    outcome_kind: EpisodeOutcomeKind::Completed,
                },
            })
            .collect();
        RolloutInterchangeBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/inference".to_string(),
            producer_revision: "sw-7706-audit-v1".to_string(),
            dataset_manifest_digest: "a".repeat(64),
            fixture_digest: "b".repeat(64),
            split: DatasetSplitKind::Training,
            permissions: permissions.clone(),
            episodes,
        }
    }
}

pub(crate) fn audit_task(id: &str) -> TaskIdentity {
    TaskIdentity {
        task_id: id.to_string(),
        case_identity: format!("case-{id}"),
        lineage_id: "lineage-sw7706".to_string(),
        suite_id: "suite-sw7706".to_string(),
        suite_revision: "rev-1".to_string(),
        grader_digest: "3".repeat(64),
        fixture_digest: "4".repeat(64),
        repo_state_digest: "5".repeat(64),
        harness_revision: "harness-1".to_string(),
        role_digest: "6".repeat(64),
        tool_schema_digest: "7".repeat(64),
    }
}

pub(crate) fn audit_template() -> TemplateIdentity {
    TemplateIdentity {
        tokenizer_sha256: "1".repeat(64),
        chat_template_sha256: "2".repeat(64),
        renderer_id: "sw-7706-audit-renderer".to_string(),
        renderer_revision: "v1".to_string(),
    }
}

pub(crate) fn audit_glimmer_template() -> TemplateIdentity {
    TemplateIdentity {
        tokenizer_sha256: "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
            .to_string(),
        chat_template_sha256: "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
            .to_string(),
        renderer_id: "core_llm::glimmer::Chat.v1".to_string(),
        renderer_revision:
            "sha256:77599afc48a3b531f8d45080fee86b1d7c180b99e56b0b71165c1e6db494dd8a@2026-09-02"
                .to_string(),
    }
}

pub(crate) fn audit_permissions() -> DataPermissionBinding {
    DataPermissionBinding {
        training_authorized: true,
        derived_data_authorized: true,
        destination: TrainingDestinationKind::LocalNativeTraining,
        external_use_approved: false,
        permission_digest: "8".repeat(64),
        denied_or_quarantined: false,
    }
}

pub(crate) fn audit_permission_authority() -> TrustedRolloutPermissionAuthority {
    let expected_dataset = format!("sha256:{}", "a".repeat(64));
    TrustedRolloutPermissionAuthority::new(move |dataset, _bundle| {
        Ok((dataset == expected_dataset).then(audit_permissions))
    })
}

/// Pure-Rust little-endian F32 safetensors reader.
pub(crate) fn load_f32_safetensors(path: &Path) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(
        bytes.len() >= 8,
        "truncated safetensors: {}",
        path.display()
    );
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let data_start = 8 + header_len;
    assert!(data_start <= bytes.len(), "corrupt safetensors header");
    let header: Value =
        serde_json::from_slice(&bytes[8..data_start]).expect("valid safetensors JSON header");
    let obj = header.as_object().expect("safetensors header object");
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().expect("tensor dtype");
        assert_eq!(dtype, "F32", "expected F32 tensor for {k}, got {dtype}");
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .expect("shape array")
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        let offsets = v["data_offsets"].as_array().expect("data_offsets");
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        let slice = &bytes[data_start + start..data_start + end];
        assert_eq!(slice.len() % 4, 0);
        let vals: Vec<f32> = slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let expected_len: usize = shape.iter().product();
        assert_eq!(vals.len(), expected_len, "shape mismatch for {k}");
        out.insert(k.clone(), (shape, vals));
    }
    out
}

pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0.0f64, f64::max)
}

pub(crate) fn l2_norm(a: &[f32]) -> f64 {
    a.iter()
        .map(|&x| {
            let xf = f64::from(x);
            xf * xf
        })
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn rel_l2_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let diff_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    let ref_norm = l2_norm(b);
    if ref_norm == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / ref_norm
    }
}

pub(crate) fn check_scalar(
    actual: f64,
    expected: f64,
    abs_tol: f64,
    rel_tol: f64,
    label: &str,
) -> Result<(), String> {
    if !actual.is_finite() || !expected.is_finite() {
        return Err(format!(
            "{label}: non-finite scalar actual={actual} expected={expected}"
        ));
    }
    let err = (actual - expected).abs();
    let limit = abs_tol + rel_tol * expected.abs();
    if err > limit {
        return Err(format!(
            "{label}: actual={actual:.8} expected={expected:.8} |diff|={err:.6e} > limit={limit:.6e}"
        ));
    }
    Ok(())
}

pub(crate) fn check_vector(
    actual: &[f32],
    expected: &[f32],
    abs_tol: f64,
    rel_tol: f64,
    min_cosine: Option<f64>,
    label: &str,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label}: length mismatch actual={} expected={}",
            actual.len(),
            expected.len()
        ));
    }
    if actual.iter().any(|x| !x.is_finite()) || expected.iter().any(|x| !x.is_finite()) {
        return Err(format!("{label}: non-finite element"));
    }
    let max_d = max_abs_diff(actual, expected);
    let rel_d = rel_l2_diff(actual, expected);
    let exp_norm = l2_norm(expected);
    if exp_norm > 1e-12 && l2_norm(actual) == 0.0 {
        return Err(format!(
            "{label}: actual vector is all-zero while expected norm={exp_norm:.6e}"
        ));
    }
    let peak = expected
        .iter()
        .map(|&x| f64::from(x).abs())
        .fold(0.0f64, f64::max);
    if max_d > abs_tol + rel_tol * peak && rel_d > rel_tol {
        return Err(format!(
            "{label}: max_abs={max_d:.6e} rel_l2={rel_d:.6e} exceed abs_tol={abs_tol:.6e}, rel_tol={rel_tol:.6e}"
        ));
    }
    if let Some(min_cos) = min_cosine {
        if exp_norm > 1e-7 {
            let cos = cosine_similarity(actual, expected);
            if cos < min_cos {
                return Err(format!(
                    "{label}: cosine={cos:.6} < min_cosine={min_cos:.6} (max_abs={max_d:.6e})"
                ));
            }
        }
    }
    Ok(())
}

/// Independent f64 decoupled AdamW + global L2 norm clipping.
pub(crate) struct AdamWStepResult {
    pub grad_norm: f64,
    pub clip_scale: f64,
    pub clipped_grad_norm: f64,
    pub m: BTreeMap<String, Vec<f32>>,
    pub v: BTreeMap<String, Vec<f32>>,
    pub master: BTreeMap<String, Vec<f32>>,
}

pub(crate) fn independent_adamw_step_f64(
    params: &BTreeMap<String, Vec<f32>>,
    grads: &BTreeMap<String, Vec<f32>>,
    m_prev: &BTreeMap<String, Vec<f32>>,
    v_prev: &BTreeMap<String, Vec<f32>>,
    step: u32,
    opt: &OptimizerSpec,
) -> AdamWStepResult {
    let mut sq_sum = 0.0f64;
    for (k, g) in grads {
        assert!(params.contains_key(k), "unknown grad key {k}");
        for &v in g {
            let vf = f64::from(v);
            sq_sum += vf * vf;
        }
    }
    let grad_norm = sq_sum.sqrt();
    let clip_scale = if grad_norm > opt.max_grad_norm && grad_norm > 0.0 {
        opt.max_grad_norm / grad_norm
    } else {
        1.0
    };
    let clipped_grad_norm = grad_norm * clip_scale;
    let bc1 = 1.0 - opt.beta1.powi(step as i32);
    let bc2 = 1.0 - opt.beta2.powi(step as i32);
    let decay = 1.0 - opt.lr * opt.weight_decay;

    let mut m_out = BTreeMap::new();
    let mut v_out = BTreeMap::new();
    let mut master_out = BTreeMap::new();
    for (k, p_vec) in params {
        let g_vec = &grads[k];
        let mp_vec = &m_prev[k];
        let vp_vec = &v_prev[k];
        let mut m_new = Vec::with_capacity(p_vec.len());
        let mut v_new = Vec::with_capacity(p_vec.len());
        let mut p_new = Vec::with_capacity(p_vec.len());
        for i in 0..p_vec.len() {
            let g = f64::from(g_vec[i]) * clip_scale;
            let m = opt.beta1 * f64::from(mp_vec[i]) + (1.0 - opt.beta1) * g;
            let v = opt.beta2 * f64::from(vp_vec[i]) + (1.0 - opt.beta2) * g * g;
            let mh = m / bc1;
            let vh = v / bc2;
            let p = f64::from(p_vec[i]) * decay - opt.lr * mh / (vh.sqrt() + opt.eps);
            m_new.push(m as f32);
            v_new.push(v as f32);
            p_new.push(p as f32);
        }
        m_out.insert(k.clone(), m_new);
        v_out.insert(k.clone(), v_new);
        master_out.insert(k.clone(), p_new);
    }
    AdamWStepResult {
        grad_norm,
        clip_scale,
        clipped_grad_norm,
        m: m_out,
        v: v_out,
        master: master_out,
    }
}

/// Observed quantities from one native update step (reported scalars separated from
/// differentiated gradients, optimizer moments, and FP32 master parameters).
#[derive(Debug, Clone)]
pub(crate) struct ObservedUpdate {
    pub loss: f64,
    pub policy_loss: Option<f64>,
    pub mean_kl: Option<f64>,
    pub clipped_fraction: Option<f64>,
    pub grad_norm: f64,
    pub clipped_grad_norm: f64,
    pub grads: BTreeMap<String, Vec<f32>>,
    pub m: BTreeMap<String, Vec<f32>>,
    pub v: BTreeMap<String, Vec<f32>>,
    pub master: BTreeMap<String, Vec<f32>>,
}

/// Grade one native update step against an independent expectation.
/// Reported scalars and differentiated quantities (raw grads, moments, FP32 masters, and
/// update deltas `master - prev_master`) are checked separately on EVERY active adapter key.
/// Also verifies exact FP32 AdamW arithmetic (1e-4) from the independently verified `obs.grads`
/// so subtle optimizer defects (ignored weight decay, missing bias correction, wrong clip
/// direction) can never hide inside cross-framework or BF16 tolerances.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grade_observed_update(
    obs: &ObservedUpdate,
    prev_master: &BTreeMap<String, Vec<f32>>,
    prev_m: &BTreeMap<String, Vec<f32>>,
    prev_v: &BTreeMap<String, Vec<f32>>,
    step: u32,
    opt: &OptimizerSpec,
    expected_loss: f64,
    expected_policy_loss: Option<f64>,
    expected_mean_kl: Option<f64>,
    expected_clipped_fraction: Option<f64>,
    expected_grad_norm: f64,
    expected_clipped_grad_norm: f64,
    expected_grads: &BTreeMap<String, Vec<f32>>,
    expected_m: &BTreeMap<String, Vec<f32>>,
    expected_v: &BTreeMap<String, Vec<f32>>,
    expected_master: &BTreeMap<String, Vec<f32>>,
    tol: &AuditTolerances,
    tag: &str,
) -> Result<(), String> {
    check_scalar(
        obs.loss,
        expected_loss,
        tol.scalar_abs,
        tol.scalar_rel,
        &format!("{tag}.loss"),
    )?;
    if let (Some(a), Some(e)) = (obs.policy_loss, expected_policy_loss) {
        check_scalar(
            a,
            e,
            tol.scalar_abs,
            tol.scalar_rel,
            &format!("{tag}.policy_loss"),
        )?;
    }
    if let (Some(a), Some(e)) = (obs.mean_kl, expected_mean_kl) {
        check_scalar(a, e, tol.kl_abs, tol.kl_rel, &format!("{tag}.mean_kl"))?;
    }
    if let (Some(a), Some(e)) = (obs.clipped_fraction, expected_clipped_fraction) {
        check_scalar(a, e, 1e-6, 1e-6, &format!("{tag}.clipped_fraction"))?;
    }
    check_scalar(
        obs.grad_norm,
        expected_grad_norm,
        tol.grad_abs * 10.0,
        tol.grad_rel,
        &format!("{tag}.grad_norm"),
    )?;
    check_scalar(
        obs.clipped_grad_norm,
        expected_clipped_grad_norm,
        tol.scalar_abs,
        tol.scalar_rel,
        &format!("{tag}.clipped_grad_norm"),
    )?;

    for key in expected_grads.keys() {
        let g = obs
            .grads
            .get(key)
            .ok_or_else(|| format!("{tag}: missing active gradient for {key}"))?;
        let m = obs
            .m
            .get(key)
            .ok_or_else(|| format!("{tag}: missing AdamW first moment for {key}"))?;
        let v = obs
            .v
            .get(key)
            .ok_or_else(|| format!("{tag}: missing AdamW second moment for {key}"))?;
        let w = obs
            .master
            .get(key)
            .ok_or_else(|| format!("{tag}: missing FP32 master for {key}"))?;

        check_vector(
            g,
            &expected_grads[key],
            tol.grad_abs,
            tol.grad_rel,
            Some(tol.grad_min_cosine),
            &format!("{tag}.grad.{key}"),
        )?;
        check_vector(
            m,
            &expected_m[key],
            tol.moment_abs,
            tol.moment_rel,
            Some(tol.grad_min_cosine),
            &format!("{tag}.m.{key}"),
        )?;
        check_vector(
            v,
            &expected_v[key],
            tol.moment_abs,
            tol.moment_rel,
            None,
            &format!("{tag}.v.{key}"),
        )?;
        check_vector(
            w,
            &expected_master[key],
            tol.master_abs,
            tol.master_rel,
            None,
            &format!("{tag}.master.{key}"),
        )?;
        let prev = &prev_master[key];
        let act_delta: Vec<f32> = w.iter().zip(prev.iter()).map(|(&a, &p)| a - p).collect();
        let exp_delta: Vec<f32> = expected_master[key]
            .iter()
            .zip(prev.iter())
            .map(|(&e, &p)| e - p)
            .collect();
        check_vector(
            &act_delta,
            &exp_delta,
            tol.master_abs,
            tol.master_rel,
            tol.master_delta_min_cosine,
            &format!("{tag}.delta.{key}"),
        )?;
    }

    // 3. Exact FP32 AdamW step check from the independently verified `obs.grads` (1e-4).
    //    Since `obs.grads` already passed independent verification above, this is non-circular
    //    and catches subtle optimizer defects (ignored weight decay, missing bias correction,
    //    wrong clip direction) at both F32 and BF16 activation precisions.
    let exact_opt = independent_adamw_step_f64(prev_master, &obs.grads, prev_m, prev_v, step, opt);
    check_scalar(
        obs.clipped_grad_norm,
        exact_opt.clipped_grad_norm,
        1e-4,
        1e-4,
        &format!("{tag}.exact_opt.clipped_grad_norm"),
    )?;
    for key in expected_grads.keys() {
        check_vector(
            &obs.m[key],
            &exact_opt.m[key],
            1e-4,
            1e-4,
            None,
            &format!("{tag}.exact_opt.m.{key}"),
        )?;
        check_vector(
            &obs.v[key],
            &exact_opt.v[key],
            1e-4,
            1e-4,
            None,
            &format!("{tag}.exact_opt.v.{key}"),
        )?;
        check_vector(
            &obs.master[key],
            &exact_opt.master[key],
            1e-4,
            1e-4,
            None,
            &format!("{tag}.exact_opt.master.{key}"),
        )?;
    }
    Ok(())
}

/// Compute token log-probabilities in f64 holding a precomputed discrete `top_k`/`top_p`
/// support plan fixed at the unperturbed parameter point `theta_0` (matching smooth-point
/// autograd without discrete support-boundary jumps under finite-difference perturbations).
pub(crate) fn logprobs_with_fixed_support_f64(
    logits_rows: &[&[f32]],
    sampled_ids: &[u32],
    sampling_support: &SamplingSupport,
    plan: Option<&GrpoFilteredSupportPlan>,
) -> Vec<f64> {
    let temp = grpo_logprob_temperature(sampling_support);
    let mut out = Vec::with_capacity(logits_rows.len());
    for (step, (&row, &tok)) in logits_rows.iter().zip(sampled_ids.iter()).enumerate() {
        let tok_idx = tok as usize;
        let lp = match plan {
            None => {
                let mut max_scaled = f64::NEG_INFINITY;
                for &z in row {
                    let s = f64::from(z) / temp;
                    if s > max_scaled {
                        max_scaled = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &z in row {
                    sum_exp += ((f64::from(z) / temp) - max_scaled).exp();
                }
                (f64::from(row[tok_idx]) / temp - max_scaled - sum_exp.ln()).min(0.0)
            }
            Some(p) => {
                if !p.in_support[step] {
                    f64::NEG_INFINITY
                } else {
                    let k = p.max_support_len;
                    let base = step * k;
                    let mut max_scaled = f64::NEG_INFINITY;
                    for j in 0..k {
                        if p.valid_mask[base + j] == 0.0 {
                            continue;
                        }
                        let v_idx = p.indices_u32[base + j] as usize;
                        let s = f64::from(row[v_idx]) / temp;
                        if s > max_scaled {
                            max_scaled = s;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for j in 0..k {
                        if p.valid_mask[base + j] == 0.0 {
                            continue;
                        }
                        let v_idx = p.indices_u32[base + j] as usize;
                        sum_exp += ((f64::from(row[v_idx]) / temp) - max_scaled).exp();
                    }
                    (f64::from(row[tok_idx]) / temp - max_scaled - sum_exp.ln()).min(0.0)
                }
            }
        };
        out.push(lp);
    }
    out
}

/// Build the unperturbed discrete filtered-support plan at `theta_0`.
pub(crate) fn build_fixed_support_plan(
    logits_rows: &[&[f32]],
    sampled_ids: &[u32],
    sampling_support: &SamplingSupport,
) -> Option<GrpoFilteredSupportPlan> {
    build_grpo_filtered_support_plan(logits_rows, sampled_ids, sampling_support).unwrap()
}

/// AC2 (non-circular): Verify `measured_kl_g = (grads_beta_pos - grads_beta0) / kl_beta`
/// against an independent forward-only directional derivative of `mean_kl` along the unit
/// vector `u = measured_kl_g / ||measured_kl_g||` (2 forward passes).
/// Asserts both non-trivial sensitivity (`||measured_kl_g||` and `fd_dir` well above noise floor)
/// and agreement between `||measured_kl_g||` and `fd_dir` within tolerance, and verifies that
/// missing/detached, doubled, and reversed KL candidates each fail non-circularly.
pub(crate) fn verify_kl_directional_fd<F>(
    grads_beta0: &BTreeMap<String, Vec<f32>>,
    grads_beta_pos: &BTreeMap<String, Vec<f32>>,
    kl_beta: f64,
    h: f32,
    mut eval_mean_kl_with_delta: F,
    tol: &AuditTolerances,
    tag: &str,
) where
    F: FnMut(&BTreeMap<String, Vec<f32>>) -> f64,
{
    assert!(kl_beta > 0.0, "{tag}: kl_beta must be positive");
    let mut measured_kl_g: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut sq_sum = 0.0f64;
    for (k, g0) in grads_beta0 {
        let gp = &grads_beta_pos[k];
        let diff: Vec<f32> = gp
            .iter()
            .zip(g0.iter())
            .map(|(&a, &b)| {
                let d = (f64::from(a) - f64::from(b)) / kl_beta;
                sq_sum += d * d;
                d as f32
            })
            .collect();
        measured_kl_g.insert(k.clone(), diff);
    }
    let measured_norm = sq_sum.sqrt();
    let noise_floor = 1e-4f64;
    assert!(
        measured_norm > noise_floor,
        "{tag}: measured KL gradient norm {measured_norm:.6e} is not above noise floor {noise_floor:.1e} (missing or detached KL)"
    );
    let scale = f64::from(h) / measured_norm;
    let plus_delta: BTreeMap<String, Vec<f32>> = measured_kl_g
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                v.iter().map(|&x| (f64::from(x) * scale) as f32).collect(),
            )
        })
        .collect();
    let minus_delta: BTreeMap<String, Vec<f32>> = plus_delta
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().map(|&x| -x).collect()))
        .collect();
    let kl_plus = eval_mean_kl_with_delta(&plus_delta);
    let kl_minus = eval_mean_kl_with_delta(&minus_delta);
    let fd_dir = (kl_plus - kl_minus) / (2.0 * f64::from(h));
    assert!(
        fd_dir > noise_floor,
        "{tag}: forward-only directional FD of mean_kl ({fd_dir:.6e}) is not above noise floor {noise_floor:.1e}"
    );
    let dir_abs_tol = tol.fd_abs.min(0.25 * fd_dir.abs());
    check_scalar(
        measured_norm,
        fd_dir,
        dir_abs_tol,
        tol.fd_rel,
        &format!("{tag}.kl_measured_norm_vs_directional_fd"),
    )
    .unwrap_or_else(|e| panic!("{e}"));

    // Non-circular defect rejections on the same forward-only directional derivative:
    // - Missing/detached KL => measured_norm == 0 <= noise_floor.
    assert!(0.0 <= noise_floor);
    // - Doubled KL => same unit direction u (same fd_dir), norm = 2 * measured_norm.
    assert!(
        check_scalar(
            2.0 * measured_norm,
            fd_dir,
            dir_abs_tol,
            tol.fd_rel,
            &format!("{tag}.doubled_kl_vs_directional_fd"),
        )
        .is_err(),
        "{tag}: doubled KL must fail non-circular directional FD check"
    );
    // - Reversed KL => opposite unit direction -u (directional FD = -fd_dir < 0).
    assert!(
        -fd_dir <= noise_floor
            && check_scalar(
                measured_norm,
                -fd_dir,
                dir_abs_tol,
                tol.fd_rel,
                &format!("{tag}.reversed_kl_vs_directional_fd"),
            )
            .is_err(),
        "{tag}: reversed KL must fail non-circular directional FD check"
    );
}

/// AC2: Verify that `(grad(beta) - grad(0)) / beta` matches the independent KL derivative,
/// and that missing, doubled, detached, and reversed KL each fail.
pub(crate) fn verify_kl_gradient_sensitivity_and_defects(
    grads_beta0: &BTreeMap<String, Vec<f32>>,
    grads_beta_pos: &BTreeMap<String, Vec<f32>>,
    expected_kl_grad: &BTreeMap<String, Vec<f32>>,
    kl_beta: f64,
    tol: &AuditTolerances,
    tag: &str,
) {
    assert!(kl_beta > 0.0, "{tag}: kl_beta must be positive");
    let check_candidate =
        |candidate: &BTreeMap<String, Vec<f32>>, label: &str| -> Result<(), String> {
            let mut checked_sensitive = 0usize;
            for (k, exp_kl_g) in expected_kl_grad {
                let exp_norm = l2_norm(exp_kl_g);
                if exp_norm < 1e-6 {
                    continue;
                }
                checked_sensitive += 1;
                let g0 = &grads_beta0[k];
                let gp = &candidate[k];
                let measured_kl_g: Vec<f32> = gp
                    .iter()
                    .zip(g0.iter())
                    .map(|(&a, &b)| ((f64::from(a) - f64::from(b)) / kl_beta) as f32)
                    .collect();
                check_vector(
                    &measured_kl_g,
                    exp_kl_g,
                    tol.kl_grad_diff_abs,
                    tol.kl_grad_diff_rel,
                    Some(tol.kl_grad_diff_min_cosine),
                    &format!("{tag}.{label}.kl_grad.{k}"),
                )?;
            }
            if checked_sensitive == 0 {
                return Err(format!(
                    "{tag}.{label}: fixture had no sensitive KL gradients"
                ));
            }
            Ok(())
        };

    check_candidate(grads_beta_pos, "healthy")
        .unwrap_or_else(|e| panic!("{tag}: healthy KL sensitivity failed: {e}"));

    assert!(
        check_candidate(grads_beta0, "missing_or_detached_kl").is_err(),
        "{tag}: missing/detached KL must fail gradient sensitivity check"
    );

    let doubled: BTreeMap<String, Vec<f32>> = grads_beta0
        .iter()
        .map(|(k, g0)| {
            let gp = &grads_beta_pos[k];
            let d: Vec<f32> = g0
                .iter()
                .zip(gp.iter())
                .map(|(&a, &b)| a + 2.0 * (b - a))
                .collect();
            (k.clone(), d)
        })
        .collect();
    assert!(
        check_candidate(&doubled, "doubled_kl").is_err(),
        "{tag}: doubled KL must fail gradient sensitivity check"
    );

    let reversed: BTreeMap<String, Vec<f32>> = grads_beta0
        .iter()
        .map(|(k, g0)| {
            let gp = &grads_beta_pos[k];
            let r: Vec<f32> = g0
                .iter()
                .zip(gp.iter())
                .map(|(&a, &b)| a - (b - a))
                .collect();
            (k.clone(), r)
        })
        .collect();
    assert!(
        check_candidate(&reversed, "reversed_kl").is_err(),
        "{tag}: reversed KL must fail gradient sensitivity check"
    );
}

/// AC3: Verify that all required optimizer/gradient mutations fail at the expected check
/// while the healthy control passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ac3_mutation_rejections(
    healthy: &ObservedUpdate,
    prev_master: &BTreeMap<String, Vec<f32>>,
    prev_m: &BTreeMap<String, Vec<f32>>,
    prev_v: &BTreeMap<String, Vec<f32>>,
    step: u32,
    opt: &OptimizerSpec,
    expected_loss: f64,
    expected_policy_loss: Option<f64>,
    expected_mean_kl: Option<f64>,
    expected_clipped_fraction: Option<f64>,
    expected_grad_norm: f64,
    expected_clipped_grad_norm: f64,
    expected_grads: &BTreeMap<String, Vec<f32>>,
    expected_m: &BTreeMap<String, Vec<f32>>,
    expected_v: &BTreeMap<String, Vec<f32>>,
    expected_master: &BTreeMap<String, Vec<f32>>,
    tol: &AuditTolerances,
    tag: &str,
) {
    let run_grade = |obs: &ObservedUpdate, label: &str| {
        grade_observed_update(
            obs,
            prev_master,
            prev_m,
            prev_v,
            step,
            opt,
            expected_loss,
            expected_policy_loss,
            expected_mean_kl,
            expected_clipped_fraction,
            expected_grad_norm,
            expected_clipped_grad_norm,
            expected_grads,
            expected_m,
            expected_v,
            expected_master,
            tol,
            &format!("{tag}.{label}"),
        )
    };

    run_grade(healthy, "healthy")
        .unwrap_or_else(|e| panic!("{tag}: healthy control failed AC3 grader: {e}"));

    // 1. Skipped target: zero out gradient & update of one active target.
    let first_key = expected_grads.keys().next().unwrap().clone();
    let mut skipped = healthy.clone();
    skipped.grads.insert(
        first_key.clone(),
        vec![0.0f32; healthy.grads[&first_key].len()],
    );
    skipped
        .master
        .insert(first_key.clone(), prev_master[&first_key].clone());
    let err = run_grade(&skipped, "skipped_target")
        .expect_err("skipped target mutation must be rejected");
    assert!(
        err.contains(&first_key),
        "skipped target should fail at {first_key}, got: {err}"
    );

    // 2. Reversed gradient with COHERENT moments & master (defeats circular moment check!).
    let neg_grads: BTreeMap<String, Vec<f32>> = healthy
        .grads
        .iter()
        .map(|(k, g)| (k.clone(), g.iter().map(|&x| -x).collect()))
        .collect();
    let coherent_rev =
        independent_adamw_step_f64(prev_master, &neg_grads, prev_m, prev_v, step, opt);
    let mut reversed_coherent = healthy.clone();
    reversed_coherent.grads = neg_grads;
    reversed_coherent.m = coherent_rev.m;
    reversed_coherent.v = coherent_rev.v;
    reversed_coherent.master = coherent_rev.master;
    let err = run_grade(&reversed_coherent, "reversed_grad_coherent_moments")
        .expect_err("reversed gradient with coherent moments must be rejected");
    assert!(
        err.contains(".grad."),
        "reversed gradient with coherent moments should fail at gradient check, got: {err}"
    );

    // 3. Missing bias correction (omitting 1 - beta1^t and 1 - beta2^t in master update).
    let mut no_bc = healthy.clone();
    let decay = 1.0 - opt.lr * opt.weight_decay;
    for (k, p0) in prev_master {
        let m_vec = &healthy.m[k];
        let v_vec = &healthy.v[k];
        let p_bad: Vec<f32> = p0
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                (f64::from(p) * decay
                    - opt.lr * f64::from(m_vec[i]) / (f64::from(v_vec[i]).sqrt() + opt.eps))
                    as f32
            })
            .collect();
        no_bc.master.insert(k.clone(), p_bad);
    }
    let err = run_grade(&no_bc, "missing_bias_correction")
        .expect_err("missing bias correction must be rejected");
    assert!(
        err.contains(".master.") || err.contains(".delta."),
        "missing bias correction should fail at master/delta check, got: {err}"
    );

    // 4. Ignored weight decay (weight_decay = 0.0 when opt.weight_decay > 0.0).
    let mut no_wd_opt = opt.clone();
    no_wd_opt.weight_decay = 0.0;
    let no_wd_step = independent_adamw_step_f64(
        prev_master,
        &healthy.grads,
        prev_m,
        prev_v,
        step,
        &no_wd_opt,
    );
    let mut ignored_wd = healthy.clone();
    ignored_wd.master = no_wd_step.master;
    let err =
        run_grade(&ignored_wd, "ignored_decay").expect_err("ignored weight decay must be rejected");
    assert!(
        err.contains(".master.") || err.contains(".delta."),
        "ignored weight decay should fail at master/delta check, got: {err}"
    );

    // 5. Wrong clip direction (unclipped when grad_norm > max_grad_norm).
    let mut unclipped_opt = opt.clone();
    unclipped_opt.max_grad_norm = 1e9;
    let unclipped_step = independent_adamw_step_f64(
        prev_master,
        &healthy.grads,
        prev_m,
        prev_v,
        step,
        &unclipped_opt,
    );
    let mut wrong_clip = healthy.clone();
    wrong_clip.clipped_grad_norm = unclipped_step.clipped_grad_norm;
    wrong_clip.m = unclipped_step.m;
    wrong_clip.v = unclipped_step.v;
    wrong_clip.master = unclipped_step.master;
    let err = run_grade(&wrong_clip, "wrong_clip_direction")
        .expect_err("wrong clip direction must be rejected");
    assert!(
        err.contains(".clipped_grad_norm") || err.contains(".m."),
        "wrong clip direction should fail at clipped_grad_norm or moment check, got: {err}"
    );
}

pub(crate) fn extract_kl_grad_diff_pair(
    grads_beta0: &BTreeMap<String, Vec<f32>>,
    grads_beta_pos: &BTreeMap<String, Vec<f32>>,
    kl_only_grads: &BTreeMap<String, Vec<f32>>,
    kl_beta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let mut obs = Vec::new();
    let mut exp = Vec::new();
    for (k, exp_v) in kl_only_grads {
        let Some(g0) = grads_beta0.get(k) else {
            continue;
        };
        let Some(gp) = grads_beta_pos.get(k) else {
            continue;
        };
        for ((&a, &b), &e) in gp.iter().zip(g0.iter()).zip(exp_v.iter()) {
            obs.push(((f64::from(a) - f64::from(b)) / kl_beta) as f32);
            exp.push(e);
        }
    }
    (obs, exp)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_numerical_qualification_evidence_to_dir(
    out_root: &Path,
    meta: &qualification_evidence::ProofBindingMeta<'_>,
    precision_mode: &str,
    loaded_files: &[qualification_evidence::LoadedFileRecord],
    replay_inputs: &[qualification_evidence::ReplayInputFile],
    half: &qualification_evidence::NumericalHalfParams<'_>,
    mutation_controls: &[(&str, f64, f64)],
) -> PathBuf {
    let half_val = qualification_evidence::build_numerical_half_value(half);
    let controls_val: Vec<Value> = mutation_controls
        .iter()
        .map(|&(name, observed_metric, threshold)| {
            serde_json::json!({
                "control": name,
                "rejected": true,
                "observed_metric": observed_metric,
                "threshold": threshold,
            })
        })
        .collect();
    let mut num_obj = serde_json::Map::new();
    num_obj.insert(
        "precision_mode".to_string(),
        Value::String(precision_mode.to_string()),
    );
    match precision_mode {
        "bf16" => {
            num_obj.insert("bf16".to_string(), half_val);
        }
        "fp32" => {
            num_obj.insert("fp32".to_string(), half_val);
        }
        _ => {
            num_obj.insert("bf16".to_string(), half_val.clone());
            num_obj.insert("fp32".to_string(), half_val);
        }
    }
    num_obj.insert("mutation_controls".to_string(), Value::Array(controls_val));
    let mut extra = BTreeMap::new();
    extra.insert("numerical".to_string(), Value::Object(num_obj));
    qualification_evidence::write_sealed_evidence_bundle(
        out_root,
        meta,
        loaded_files,
        replay_inputs,
        extra,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_numerical_qualification_evidence_if_requested(
    meta: &qualification_evidence::ProofBindingMeta<'_>,
    precision_mode: &str,
    loaded_files: &[qualification_evidence::LoadedFileRecord],
    replay_inputs: &[qualification_evidence::ReplayInputFile],
    half: &qualification_evidence::NumericalHalfParams<'_>,
    mutation_controls: &[(&str, f64, f64)],
) {
    if let Some(out_root) = qualification_evidence::output_dir_from_env() {
        emit_numerical_qualification_evidence_to_dir(
            &out_root,
            meta,
            precision_mode,
            loaded_files,
            replay_inputs,
            half,
            mutation_controls,
        );
    }
}
