//! Shared by the two ignored, source-fixed Glimmer training bodies only.
//! The proof controller authenticates the oracle archive before and after
//! execution. The native child consumes its case description, never its answers.
use core_llm::{adapter::SafetensorsDType, training::*, PolicySampleTrace};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const SUPERVISED: &[u8] = include_bytes!("../testdata/glimmer/training/supervised.json");
const SFT: &[u8] = include_bytes!("../testdata/glimmer/training/supervised_job.json");
const GRPO: &[u8] = include_bytes!("../testdata/glimmer/training/grpo_job.json");
const CASES: &str = include_str!("../testdata/glimmer/reference_inputs.json");
/// The second input of section 10.2 of `pass_rules_v3.md`, as decimal token IDs joined by commas.
const SECOND_TOKENS: &str = "e429c24d305a8a2518050989930a34851de4247b67c9a6254f8d8342c93442ab";
const SECOND_PURPOSE: &str = "sw-7687-second-synthetic-numerical-training-input-only";
const PEFT: &[u8] = include_bytes!("../testdata/glimmer/peft/bf16/adapter_model.safetensors");

type ParentProbe = fn() -> (u64, u64, u64);

pub struct Inputs {
    pub root: PathBuf,
    pub out: PathBuf,
    pub mode: String,
    pub measure_parent: Option<ParentProbe>,
    pub available_bytes: u64,
    pub sft: NativeTrainingJobSpec,
    pub data: SupervisedDatasetBundle,
    pub authority: TrustedRolloutPermissionAuthority,
    manifest: Value,
    pub(super) context: Value,
}
pub struct Probe {
    pub sft: NativeTrainingJobSpec,
    pub grpo: NativeTrainingJobSpec,
    pub initial: BTreeMap<String, Vec<f32>>,
    pub prompt: Vec<u32>,
    pub sampled: Vec<u32>,
    pub behavior: Vec<f32>,
    pub support: SamplingSupport,
    pub advantages: Vec<f64>,
}

fn read(path: &Path) -> Vec<u8> {
    let meta = path.symlink_metadata().unwrap();
    assert!(meta.is_file() && meta.len() <= 8 << 20);
    fs::read(path).unwrap()
}

fn write(path: &Path, data: &[u8]) {
    fs::File::create_new(path).unwrap().write_all(data).unwrap();
}

fn hash(bytes: &[u8]) -> String {
    format!("sha256:{}", sha256_bytes_hex(bytes))
}

fn authority(
    grants: BTreeMap<(String, String), DataPermissionBinding>,
) -> TrustedRolloutPermissionAuthority {
    TrustedRolloutPermissionAuthority::new(move |m, d| {
        Ok(grants.get(&(m.into(), d.into())).cloned())
    })
}

fn supervised() -> (
    NativeTrainingJobSpec,
    SupervisedDatasetBundle,
    TrustedRolloutPermissionAuthority,
) {
    // Separate source grant for this exact synthetic local supervised run.
    // No permission is inferred from a test lookup or an input's own claims.
    assert_eq!(
        sha256_bytes_hex(SUPERVISED),
        "7ed3fc1c8774b1be32f379db8d47f0a9c0821bae278d28649fff0fa4ede43e0c"
    );
    let permissions = serde_json::from_value(json!({
        "training_authorized":true, "derived_data_authorized":true, "destination":"local_native_training",
        "external_use_approved":false, "denied_or_quarantined":false,
        "permission_digest":"sha256:cc11c6c4b28d7889adb2a1d3835a62d0742b223ca2ba58036f9b484e7e9c0534"
    })).unwrap();
    let grant = authority(BTreeMap::from([(
        (
            "sha256:b52fb84432ec3a98a2d1f707af056f7a17e5f3e7ab612aaecb8dd57d794ab9b2".into(),
            "sha256:abfa32d09ad9e28d46f611d839d2a13db0f4845fc737c6e8d4fb7e25dc255d2e".into(),
        ),
        permissions,
    )]));
    let job = serde_json::from_slice(SFT).unwrap();
    let data = serde_json::from_slice(SUPERVISED).unwrap();
    SupervisedJobPlan::build_authorized(&job, &data, &grant).unwrap();
    (job, data, grant)
}

/// 170 tokens of the `schema` case. The hash is fixed by the locked document.
fn second_tokens() -> Vec<u32> {
    let cases: Value = serde_json::from_str(CASES).unwrap();
    let case = cases
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "schema")
        .unwrap();
    let ids = |key: &str| serde_json::from_value::<Vec<u32>>(case[key].clone()).unwrap();
    let mut tokens = vec![200000];
    tokens.extend_from_slice(&[ids("input_ids"), ids("forced_ids")].concat()[43..212]);
    let text: Vec<_> = tokens.iter().map(u32::to_string).collect();
    assert_eq!(sha256_bytes_hex(text.join(",").as_bytes()), SECOND_TOKENS);
    tokens
}

/// The digest of the owner's recorded permission for the second input and its eight limit runs.
/// The existing grant covers only the first input, and nothing here extends it.
fn second_permission(data: &Path) -> Result<String, String> {
    let path = data.join("second_training_input_permission.json");
    let raw = fs::read(path).map_err(|_| "no recorded permission for the second training input")?;
    let record: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let covers = record["schema"] == "glimmer-second-training-input-permission-v1"
        && record["token_ids_sha256"] == SECOND_TOKENS
        && record["purpose"] == SECOND_PURPOSE
        && record["limit_seeds"] == json!([1, 2, 3, 4, 5, 6, 7, 8])
        && record.as_object().is_some_and(|fields| fields.len() == 7)
        && ["granted_by", "granted_on", "statement"].iter().all(|key| {
            record[key]
                .as_str()
                .is_some_and(|text| !text.trim().is_empty())
        });
    if !covers {
        return Err("the recorded permission does not cover the second training input".into());
    }
    Ok(hash(&raw))
}

/// The supervised job on the second input, granted only by `permission`.
fn second_supervised(
    permission: String,
) -> (
    NativeTrainingJobSpec,
    SupervisedDatasetBundle,
    TrustedRolloutPermissionAuthority,
) {
    let (mut job, mut data, _) = supervised();
    data.examples[0].token_ids = second_tokens();
    data.dataset_manifest_digest = format!("sha256:{SECOND_TOKENS}");
    data.permissions.permission_digest = permission;
    job.dataset_digest = data.dataset_digest().unwrap();
    let grant = authority(BTreeMap::from([(
        (
            data.dataset_manifest_digest.clone(),
            job.dataset_digest.clone(),
        ),
        data.permissions.clone(),
    )]));
    SupervisedJobPlan::build_authorized(&job, &data, &grant).unwrap();
    (job, data, grant)
}

fn initial() -> BTreeMap<String, Vec<f32>> {
    assert_eq!(
        sha256_bytes_hex(PEFT),
        "46128ac1725f11313fca3294189117cbb047ebb4e770960e0d748269ded555fb"
    );
    let header = core_llm::adapter::inspect_safetensors_header_bytes(PEFT).unwrap();
    let data = &PEFT[8 + header.header_len as usize..];
    header
        .tensors
        .into_iter()
        .map(|(name, item)| {
            assert_eq!(item.dtype, SafetensorsDType::F32);
            let [start, end] = item.data_offsets;
            (
                name,
                data[start as usize..end as usize]
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect(),
            )
        })
        .collect()
}

impl Inputs {
    pub fn load() -> Self {
        let env = |k: &str| std::env::var(k).unwrap();
        assert_eq!(env("GITHUB_EVENT_NAME"), "workflow_dispatch");
        assert_eq!(env("GITHUB_ACTIONS"), "true");
        let context: Value = serde_json::from_str(&env("GLIMMER_TRAINING_CONTEXT")).unwrap();
        assert_eq!(context["source"], env("GITHUB_SHA"));
        let mode = env("GLIMMER_TRAINING_MODE");
        assert!(matches!(mode.as_str(), "numerical" | "supervised" | "grpo"));
        let out = PathBuf::from(env("GLIMMER_TRAINING_OUTPUT_DIR"));
        assert!(out.read_dir().unwrap().next().is_none());
        let path = PathBuf::from(env("GLIMMER_TRAINING_REFERENCE_DIR")).join("manifest.json");
        let raw = read(&path);
        let digest = sha256_bytes_hex(&raw);
        assert_eq!(context["manifest"], digest);
        let manifest: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(manifest["contract"]["schema"], "glimmer-training-v1");
        assert_eq!(manifest["layout"].as_object().unwrap().len(), 143);
        let root = PathBuf::from(env("GLIMMER_BF16_DIR"));
        let config_path = root.join("config.json");
        let config = fs::read(&config_path).unwrap();
        let config_digest = sha256_bytes_hex(&config);
        assert_eq!(manifest["contract"]["base"]["config_sha256"], config_digest);
        core_llm::glimmer::Config::parse(&serde_json::from_slice(&config).unwrap()).unwrap();
        #[cfg(feature = "model-inference-proof")]
        {
            use core_llm::model_input_proof::{
                record_inputs, sha256_from_hex, InputIdentity, InputRole, SourceOrigin,
            };
            let input =
                InputIdentity::same_read_buffer(Some(&path), sha256_from_hex(&digest).unwrap())
                    .with_source_origin(SourceOrigin::ExternalSelected);
            record_inputs(
                "llm::test-support::glimmer_training::Inputs::load/reference",
                InputRole::Reference,
                &[input],
            );
            record_inputs(
                "llm::test-support::glimmer_training::Inputs::load/config",
                InputRole::ArtifactInput,
                &[InputIdentity::same_read_buffer(
                    Some(&config_path),
                    sha256_from_hex(&config_digest).unwrap(),
                )
                .with_source_origin(SourceOrigin::ExternalSelected)],
            );
        }
        let (sft, data, authority) = match context["pass_rules"]["input"].as_str() {
            None | Some("first") => supervised(),
            Some("second") => {
                assert_eq!(mode, "numerical");
                let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer");
                second_supervised(second_permission(&data).unwrap())
            }
            _ => panic!("unknown pass rule input"),
        };
        let available_bytes = context["available_bytes"].as_u64().unwrap();
        Self {
            root,
            out,
            mode,
            measure_parent: None,
            available_bytes,
            sft,
            data,
            authority,
            manifest,
            context,
        }
    }

    pub fn numerical(&self) -> Probe {
        assert_eq!(self.mode, "numerical");
        let mut sft = self.sft.clone();
        let mut grpo: NativeTrainingJobSpec = serde_json::from_slice(GRPO).unwrap();
        sft.optimizer.max_grad_norm = 1e-4;
        grpo.optimizer = sft.optimizer.clone();
        grpo.grpo.as_mut().unwrap().group_size = 4;
        let manifest = &self.manifest;
        // The sealed reference holds the first input. The second campaign supplies its own actions.
        let second = self.context["pass_rules"]["input"] == "second";
        let actions = if second {
            &self.context["pass_rules"]["actions"]
        } else {
            &manifest["actions"]
        };
        let sampled: Vec<u32> = serde_json::from_value(actions["sampled_ids"].clone()).unwrap();
        let behavior: Vec<f32> =
            serde_json::from_value(actions["behavior_logprobs"].clone()).unwrap();
        assert_eq!((sampled.len(), behavior.len()), (4, 4));
        assert_eq!(actions["action_mask"], json!([1, 1, 1, 1]));
        assert_eq!(
            manifest["contract"]["token_ids"] == json!(self.data.examples[0].token_ids),
            !second
        );
        assert_eq!(
            manifest["contract"]["loss_mask"],
            json!(self.data.examples[0].loss_mask)
        );
        let prompt = self.data.examples[0].token_ids[..159].to_vec();
        let support = SamplingSupport {
            support_kind: SamplingSupportKind::TopKTopPFiltered,
            temperature: 4.,
            top_k: 64,
            top_p: 0.95,
            repetition_penalty: 1.,
            presence_penalty: 0.,
            presence_penalty_generated_only: true,
            repetition_context: 0,
            constraint_digest: None,
        };
        let (advantages, _, _) = compute_group_advantages(
            &[1., 0., 1., 0.],
            grpo.grpo.as_ref().unwrap().reward_std_eps,
        )
        .unwrap()
        .unwrap();
        Probe {
            sft,
            grpo,
            initial: initial(),
            prompt,
            sampled,
            behavior,
            support,
            advantages,
        }
    }

    fn receipt(&self, details: Value) {
        let value = json!({"schema":"native-glimmer-training-v1","mode":self.mode,"details":details,
            "manifest":self.context["manifest"],"source":self.context["source"]});
        write(
            &self.out.join("receipt.json"),
            &serde_json::to_vec(&value).unwrap(),
        );
    }

    pub fn write_numerical(&self, mut rows: BTreeMap<String, Vec<f32>>) {
        assert_eq!(self.mode, "numerical");
        let mut order: Vec<_> = self.manifest["layout"]
            .as_object()
            .unwrap()
            .iter()
            .collect();
        order.sort_by_key(|(_, v)| v["offset"].as_u64().unwrap());
        let mut data = Vec::with_capacity(18_113_912);
        for (name, entry) in order {
            let dims: Vec<usize> = serde_json::from_value(entry["shape"].clone()).unwrap();
            let row = rows
                .remove(name)
                .unwrap_or_else(|| panic!("missing native output {name}"));
            assert_eq!(entry["offset"], data.len() / 4);
            assert_eq!(row.len(), dims.iter().product::<usize>());
            for x in row {
                assert!(x.is_finite());
                data.extend_from_slice(&x.to_le_bytes());
            }
        }
        assert!(rows.is_empty());
        assert_eq!(data.len(), 18_113_912);
        write(&self.out.join("native.f32le"), &data);
        self.receipt(json!({"native":sha256_bytes_hex(&data)}));
    }

    pub fn write_supervised(
        &self,
        first: &CommittedResumeReceipt,
        final_receipt: &CommittedResumeReceipt,
        uninterrupted: &CommittedResumeReceipt,
        before: &str,
        after: &str,
    ) {
        assert_eq!(self.mode, "supervised");
        assert!(!before.is_empty() && before == after);
        let one = committed(&self.sft, first, 1);
        validate_supervised_resume_invariants(&one, &self.sft).unwrap();
        let two = committed(&self.sft, final_receipt, 2);
        let control = committed(&self.sft, uninterrupted, 2);
        assert_ne!(one.state.adapter_digest, two.state.adapter_digest);
        assert_eq!(two.state, control.state);
        assert_eq!(two.policy_state, control.policy_state);
        assert_eq!(
            two.manifest.files[RESUME_OPTIMIZER_FILENAME],
            control.manifest.files[RESUME_OPTIMIZER_FILENAME]
        );
        self.receipt(
            json!({"frozen":before,"step1":one.manifest.checkpoint_digest,
            "step2":two.manifest.checkpoint_digest,"control":control.manifest.checkpoint_digest,
            "optimizer":two.manifest.files[RESUME_OPTIMIZER_FILENAME].sha256,
            "adapter":two.state.adapter_digest,"draws":two.state.rng_state.draw_counter}),
        );
    }
}

fn committed(
    job: &NativeTrainingJobSpec,
    receipt: &CommittedResumeReceipt,
    step: u32,
) -> ValidatedResumeBundle {
    assert_eq!(receipt.step, step);
    let verified = read_and_validate_resume_with_pins(
        &receipt.resume_dir,
        job,
        Some(&receipt.checkpoint_digest),
        Some(&receipt.adapter_digest),
    )
    .unwrap();
    assert_eq!(verified.state.step, step);
    assert_eq!(verified.state.optimizer_step, step);
    assert_eq!(verified.state.rng_state.step_cursor, u64::from(step));
    assert!(verified.state.metrics.grad_norm > 0.);
    verified
}

// Keep the direct-child approvals in process memory. Stage the group's seed
// from the same committed cursor the trainer will restore, then check its
// replay before handing over the corresponding, single-use rollout.
pub struct Batch {
    policy: PolicyIdentity,
    pending: VecDeque<(u64, RolloutInterchangeBundle)>,
    ordinal: u32,
}

impl Batch {
    pub fn next(
        &mut self,
        policy: &PolicyIdentity,
        rng: &mut TrainingRngCursor,
        ordinal: u32,
    ) -> Option<RolloutInterchangeBundle> {
        let (draw, bundle) = self.pending.pop_front()?;
        self.ordinal += 1;
        assert_eq!(policy, &self.policy);
        assert_eq!(self.ordinal, ordinal);
        assert_eq!(rng.next_u64(), draw);
        Some(bundle)
    }
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

fn text<'a>(value: &'a Value, k: &str) -> &'a str {
    value[k].as_str().unwrap()
}

fn file_digest(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    assert!(path.symlink_metadata().unwrap().is_file());
    let mut h = Sha256::new();
    std::io::copy(&mut fs::File::open(path).unwrap(), &mut h).unwrap();
    format!("{:x}", h.finalize())
}

fn support() -> SamplingSupport {
    SamplingSupport {
        support_kind: SamplingSupportKind::TopKTopPFiltered,
        temperature: 1.,
        top_k: 64,
        top_p: 0.95,
        repetition_penalty: 1.,
        presence_penalty: 0.,
        presence_penalty_generated_only: false,
        repetition_context: 0,
        constraint_digest: None,
    }
}

fn scope(job: &NativeTrainingJobSpec, runtime: &str) -> Value {
    let task = DevWorksGrpoTaskSpec::qwen4_json_patch_task();
    json!({"task":task.to_task_identity(),"split":"training","destination":"local_native_training",
        "rights":["resolved_prompts","sampled_tokens","tool_results","rewards","derived_artifacts"],
        "inference_only":["lookup:7=42","gray_image_112","gray_video_112x2"],
        "sampler":{"sampler_version":"core-llm-sampler-v1","support":support()},"effort":"low",
        "template":job.template,"runtime":runtime})
}

fn validate_draw(
    witness: &Value,
    bundle: &RolloutInterchangeBundle,
    policy: &PolicyIdentity,
    group: &str,
) {
    let task = DevWorksGrpoTaskSpec::qwen4_json_patch_task();
    assert_eq!(witness["task"], json!(task));
    assert_eq!(witness["continuations"], json!([]));
    assert_eq!(bundle.episodes.len(), 2);
    for key in ["samplers", "rewards"] {
        assert_eq!(witness[key].as_array().unwrap().len(), 2);
    }
    for (i, ep) in bundle.episodes.iter().enumerate() {
        let sampler = &witness["samplers"][i];
        let attempt = format!("{group}-draw-{i}");
        let seed = u64::from_str_radix(&sha256_bytes_hex(attempt.as_bytes())[..16], 16).unwrap();
        assert_eq!(sampler["seed"], seed);
        assert!(matches!(text(sampler, "path"), "reference" | "step_model"));
        let kind = text(sampler, "sampler");
        assert!(kind == "device" || kind.starts_with("host:"));
        assert_eq!(ep.episode_id, format!("{group}-episode-{i}"));
        assert_eq!(ep.attempt_id, format!("{group}-attempt-{i}"));
        assert_eq!(ep.group_id, group);
        assert_eq!(ep.retry_index as usize, i);
        assert_eq!(ep.task, task.to_task_identity());
        assert_eq!(ep.turns.len(), 1);
        assert_eq!(ep.turns[0].sampling_support, support());
        assert_eq!(ep.turns[0].attempt_id, attempt);
        assert_eq!(ep.turns[0].finish_reason, core_llm::FinishReason::Stop);
        let trace: PolicySampleTrace = serde_json::from_value(sampler["trace"].clone()).unwrap();
        assert_eq!(
            trace.to_rollout_turn_from_context(Some(policy)).unwrap(),
            ep.turns[0]
        );
        let reward = grade_devworks_episode_in_throwaway_workspace(
            &task,
            text(sampler, "answer"),
            &trace.sampled_token_ids,
        )
        .unwrap();
        assert_eq!(json!(reward), witness["rewards"][i]);
        assert_eq!(ep.reward, reward.to_reward_record());
    }
}

fn live_grant(bytes: &[u8]) -> Option<Value> {
    let parsed: Value = serde_json::from_slice(bytes).ok()?;
    let fields = parsed.as_object()?;
    // The bridge sends exactly one compact struct on its pipe. Reject
    // duplicate fields, appended output, unknown fields and partial replies.
    (fields.len() == 5
        && [
            "manifest",
            "bundle_digest",
            "job_digest",
            "policy",
            "permissions",
        ]
        .iter()
        .all(|key| fields.contains_key(*key))
        && serde_json::to_vec(&parsed).ok()? == bytes)
        .then_some(parsed)
}

#[test]
fn glimmer_training_requires_one_direct_grant() {
    let packet =
        br#"{"manifest":"m","bundle_digest":"b","job_digest":"j","policy":{},"permissions":{}}"#;
    assert!(live_grant(packet).is_some());
    assert!(live_grant(&[packet.as_slice(), packet.as_slice()].concat()).is_none());
    assert!(live_grant(&packet[1..]).is_none());
    assert!(live_grant(br#"{"manifest":"a","manifest":"m","bundle_digest":"b","job_digest":"j","policy":{},"permissions":{}}"#).is_none());
    assert!(live_grant(SUPERVISED).is_none());
}

fn staged_readback(receipt: &Value, witness: &Value) -> bool {
    let observation = &receipt["stream_observation"];
    let layers = observation["passes"]
        .as_u64()
        .and_then(|p| p.checked_mul(52));
    receipt["mode"] == "draw-staged-mlx"
        && receipt["backend"] == "mlx-llama"
        && receipt["device"]
            == json!({"backend":"mlx", "device":"metal",
            "compute_capability":null, "source":"mlx-selected-stream", "observations":2})
        && receipt["load_policy"]
            == json!({"layer_residency":"sequential", "offload_policy":"sequential",
            "prefix_cache_bytes":1u64<<30, "max_context_tokens":8192, "max_new_tokens":2048, "training_max_seq_len":4096})
        && receipt["settled_prefix_cache_bytes"]
            .as_u64()
            .is_some_and(|n| n <= 1 << 30)
        && [
            "device",
            "load_policy",
            "stream_observation",
            "settled_prefix_cache_bytes",
        ]
        .iter()
        .all(|&key| receipt[key] == witness[key])
        && observation
            .as_object()
            .is_some_and(|fields| fields.len() == 5)
        && layers.is_some_and(|n| n > 0)
        && observation["layers_per_pass"] == 52
        && observation["layers_materialized"].as_u64() == layers
        && observation["view_drains"].as_u64() == layers
        && observation["vision_encoder_loaded"] == false
}

#[test]
fn glimmer_staged_readback_requires_live_counters_and_metal() {
    let packet = json!({
        "mode":"draw-staged-mlx","backend":"mlx-llama",
        "device":{"backend":"mlx","device":"metal","source":"mlx-selected-stream",
                  "observations":2,"compute_capability":null},
        "load_policy":{"layer_residency":"sequential","offload_policy":"sequential",
            "prefix_cache_bytes":1073741824,"max_context_tokens":8192,
            "max_new_tokens":2048,"training_max_seq_len":4096},
        "settled_prefix_cache_bytes":1073741824,
        "stream_observation":{"passes":2,"layers_per_pass":52,"layers_materialized":104,
                              "view_drains":104,"vision_encoder_loaded":false}
    });
    assert!(staged_readback(&packet, &packet));
    for path in [
        "/mode",
        "/device/source",
        "/load_policy/layer_residency",
        "/load_policy/offload_policy",
        "/settled_prefix_cache_bytes",
        "/stream_observation/passes",
        "/stream_observation/layers_materialized",
        "/stream_observation/view_drains",
        "/stream_observation/vision_encoder_loaded",
    ] {
        let mut bad = packet.clone();
        *bad.pointer_mut(path).unwrap() = Value::Null;
        assert!(!staged_readback(&bad, &bad), "{path}");
    }
    let mut mismatch = packet.clone();
    mismatch["settled_prefix_cache_bytes"] = json!(1024);
    assert!(!staged_readback(&packet, &mismatch));
}

struct Published {
    source: ResumeSource,
    checkpoint: String,
    adapter: String,
}

impl Inputs {
    pub fn rms_diagnostic(&self) -> bool {
        self.context["rms_diagnostic"].as_bool() == Some(true)
    }

    pub fn fp32_diagnostic(&self) -> bool {
        self.context["fp32_diagnostic"].as_bool() == Some(true)
    }

    /// Whether this numerical run also records its math and RoPE tables.
    #[cfg(feature = "model-inference-proof")]
    pub fn pass_rules(&self) -> bool {
        self.context.get("pass_rules").is_some()
    }

    /// Section 4.2 of `pass_rules_v3.md`. The controller refuses a missing
    /// site, a dtype other than FP32 and tables that differ between halves.
    #[cfg(feature = "model-inference-proof")]
    pub fn write_math_record(&self, record: core_llm::math_record::Record) {
        assert!(self.pass_rules());
        let activations = if self.fp32_diagnostic() {
            "fp32"
        } else {
            "bf16"
        };
        write(&self.out.join("rope.f32le"), &record.rope);
        let value = math_record(activations, &record);
        write(
            &self.out.join("pass-rules.json"),
            &serde_json::to_vec(&value).unwrap(),
        );
    }

    pub fn staged(&self) -> bool {
        self.context.get("staged_grpo").is_some()
    }

    fn preflight(&self, group: &str, phase: &str, records: &mut Vec<Value>) {
        if !self.staged() {
            return;
        }
        let estimate = &self.context["staged_grpo"];
        let (baseline, parent, active) = self.measure_parent.expect("MLX parent observation")();
        let free = core_llm::available_host_memory_bytes().expect("live host memory");
        assert_eq!(self.available_bytes, 64 << 30);
        assert_eq!(estimate["max_seq_len"], 4096);
        assert!((1..=4 << 30).contains(&baseline));
        assert!(
            parent > 0
                && parent <= baseline + estimate["post_drop_allowance_bytes"].as_u64().unwrap()
        );
        assert!(active <= 128 << 20);
        let needed = estimate[format!("{phase}_bytes")].as_u64().unwrap();
        assert!(free >= needed + (8 << 30));
        // Training already budgets 4 GiB for the process. The synchronous
        // sampler child must fit alongside the entire live parent.
        let credit = if phase == "training" { 4 << 30 } else { 0 };
        assert!(needed + parent.saturating_sub(credit) <= self.available_bytes);
        records.push(
            json!({"group":group, "phase":phase, "baseline_bytes":baseline,
            "parent_bytes":parent, "active_bytes":active, "host_available_bytes":free}),
        );
    }

    fn fresh(
        &self,
        job: &NativeTrainingJobSpec,
        policy: &PolicyIdentity,
        group: &str,
        previous: Option<&Published>,
        records: &mut Vec<Value>,
    ) -> RolloutInterchangeBundle {
        let key = |k: &str| text(&self.context, k);
        let output = self.out.join(group);
        assert!(!output.try_exists().unwrap());
        let exe = Path::new(key("executable"));
        assert_eq!(file_digest(exe), key("executable_sha256"));
        let mut cmd = Command::new(exe);
        let mode = if self.staged() {
            "draw-staged-mlx"
        } else {
            "draw"
        };
        cmd.arg(mode)
            .arg(&self.root)
            .arg(&output)
            .arg(key("job_id"))
            .arg(group)
            .arg(&policy.policy_version);
        if let Some(p) = previous {
            cmd.arg(&p.source.peft_dir)
                .arg(&p.source.resume_dir)
                .arg(&p.checkpoint)
                .arg(&p.adapter);
        }
        self.preflight(group, "sampler", records);
        let mut child = cmd
            .env_remove("MODEL_INFERENCE_CASE_FQN")
            .env_remove("GLIMMER_TRAINING_CONTEXT")
            .env_remove("GLIMMER_TRAINING_REFERENCE_DIR")
            .env_remove("GLIMMER_TRAINING_OUTPUT_DIR")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(fs::File::create_new(self.out.join(format!("{group}.stderr"))).unwrap())
            .spawn()
            .unwrap();
        let mut bytes = Vec::new();
        child
            .stdout
            .take()
            .unwrap()
            .take(65537)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(child.wait().unwrap().success() && bytes.len() <= 65536);
        assert_eq!(file_digest(exe), key("executable_sha256"));
        let grant = live_grant(&bytes).expect("single canonical producer grant");
        let actual: NativeTrainingJobSpec =
            serde_json::from_slice(&read(&output.join("job.json"))).unwrap();
        let bundle: RolloutInterchangeBundle =
            serde_json::from_slice(&read(&output.join("rollout.json"))).unwrap();
        let receipt: Value = serde_json::from_slice(&read(&output.join("receipt.json"))).unwrap();
        let raw = read(&output.join("witnesses.json"));
        let witness: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(actual, *job);
        assert_eq!(
            grant,
            json!({
                "manifest":job.dataset_digest,"bundle_digest":bundle.canonical_digest().unwrap(),
                "job_digest":job.identity_digest().unwrap(),"policy":policy,
                "permissions":{"training_authorized":true,"derived_data_authorized":true,
                    "destination":"local_native_training","external_use_approved":false,"denied_or_quarantined":false,
                    "permission_digest":hash(format!("dw-688/disposable/v1/{}",job.dataset_digest).as_bytes())}
            })
        );
        assert_eq!(grant["permissions"], json!(bundle.permissions));
        for key in ["policy", "job_digest", "bundle_digest"] {
            assert_eq!(receipt[key], grant[key]);
        }
        assert_eq!(
            receipt["permission_digest"],
            grant["permissions"]["permission_digest"]
        );
        assert_eq!(receipt["dataset_manifest_digest"], grant["manifest"]);
        assert_eq!(receipt["schema_version"], "devworks.glimmer_bridge.v1");
        assert_eq!(receipt["mode"], mode);
        if self.staged() {
            assert!(staged_readback(&receipt, &witness));
        }
        assert_eq!(receipt["run_id"], key("job_id"));
        assert_eq!(receipt["backend"], key("backend"));
        assert_eq!(receipt["device"], witness["device"]);
        assert_eq!(receipt["device"]["device"], key("device"));
        assert_eq!(receipt["device"]["observations"], 2);
        assert_eq!(receipt["runtime_commit"], key("runtime"));
        assert_eq!(receipt["witness_digest"], hash(&raw));
        assert_eq!(witness["scope"], scope(job, key("runtime")));
        assert_eq!(bundle.producer_repo, "SceneWorks/DevWorks");
        assert_eq!(bundle.producer_revision, job.producer_revision);
        validate_draw(&witness, &bundle, policy, group);
        bundle
    }

    pub fn closed_loop(
        &self,
        mut train: impl FnMut(
            &NativeTrainingJobSpec,
            &GrpoJobOptions,
            &mut Batch,
        ) -> (PeftExportReceipt, CommittedResumeReceipt, String, String),
    ) {
        assert_eq!(self.mode, "grpo");
        let key = |k: &str| text(&self.context, k);
        let mut job: NativeTrainingJobSpec = serde_json::from_slice(GRPO).unwrap();
        job.job_id = format!("glimmer-{}", key("job_id"));
        job.producer_revision = format!("sha256:{}", key("producer"));
        job.max_seq_len = 4096;
        job.dataset_digest = hash(&serde_json::to_vec(&scope(&job, key("runtime"))).unwrap());
        let mut rng = TrainingRngCursor::new(job.seed);
        let mut previous: Option<Published> = None;
        let mut steps = vec![];
        for step in 1..=2 {
            let policy = PolicyIdentity {
                policy_version: next_grpo_policy_version("base", step - 1),
                base_family: job.base.family,
                base_model_repo: job.base.repo_id.clone(),
                base_model_revision: job.base.revision.clone(),
                base_config_sha256: job.base.config_sha256.clone(),
                adapter_digest: previous.as_ref().map(|p| p.adapter.clone()),
                template: job.template.clone(),
            };
            let mut batch = Batch {
                policy,
                pending: VecDeque::new(),
                ordinal: 0,
            };
            let mut grants = BTreeMap::new();
            let mut digests = vec![];
            let mut records = vec![];
            let accepted = loop {
                assert!(
                    batch.pending.len() < 8,
                    "no trainable group within the authorized draw bound"
                );
                let draw = rng.next_u64();
                let group = format!("g-{}-{}-{draw:016x}", key("job_id"), rng.draw_counter());
                let bundle =
                    self.fresh(&job, &batch.policy, &group, previous.as_ref(), &mut records);
                let digest = bundle.canonical_digest().unwrap();
                digests.push(digest.clone());
                assert!(grants
                    .insert(
                        (job.dataset_digest.clone(), digest),
                        bundle.permissions.clone()
                    )
                    .is_none());
                let (_, eligible) = validate_grpo_job_and_bundle(
                    &job,
                    &bundle,
                    &batch.policy,
                    &authority(grants.clone()),
                )
                .unwrap();
                batch.pending.push_back((draw, bundle));
                if matches!(eligible, GrpoGroupEligibility::Eligible { .. }) {
                    break group;
                }
            };
            let dir = self.out.join(format!("step-{step}"));
            fs::create_dir(&dir).unwrap();
            let options = GrpoJobOptions {
                checkpoint_every_steps: 1,
                initial_policy_version: "base".into(),
                permission_authority: authority(grants),
                peft_output_dir: dir.join("peft"),
                resume_output_dir: dir.join("resume"),
                resume_from: previous.map(|p| p.source),
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::default(),
            };
            self.preflight(&accepted, "training", &mut records);
            let (peft, resume, before, after) = train(&job, &options, &mut batch);
            assert!(batch.is_empty());
            assert!(!before.is_empty() && before == after);
            let saved = committed(&job, &resume, step);
            assert_eq!(
                verify_resume_peft_binding(&peft.peft_dir, &saved).unwrap(),
                peft
            );
            assert_ne!(
                Some(&peft.adapter_digest),
                batch.policy.adapter_digest.as_ref()
            );
            assert_eq!(
                saved.state.policy_version,
                next_grpo_policy_version("base", step)
            );
            assert_eq!(saved.policy_state.accepted_groups, u64::from(step));
            assert_eq!(
                saved.policy_state.flat_reward_groups,
                rng.draw_counter() - u64::from(step)
            );
            assert_eq!(saved.policy_state.last_committed_group_ids, vec![accepted]);
            rng.set_step_cursor(u64::from(step));
            assert_eq!(rng.state(), saved.state.rng_state);
            if step == 1 {
                validate_grpo_resume_invariants(&saved, &job, "base").unwrap();
            }
            rng = TrainingRngCursor::from_resume(&saved.state.rng_state).unwrap();
            let mut record = json!({"frozen":before,"checkpoint":resume.checkpoint_digest,"adapter":peft.adapter_digest,
                "draws":rng.draw_counter(),"flat":saved.policy_state.flat_reward_groups,"bundles":digests});
            if self.staged() {
                record["preflight"] = Value::Array(records);
            }
            steps.push(record);
            previous = Some(Published {
                source: ResumeSource {
                    peft_dir: peft.peft_dir,
                    resume_dir: resume.resume_dir,
                },
                checkpoint: resume.checkpoint_digest,
                adapter: peft.adapter_digest,
            });
        }
        self.receipt(json!({"steps":steps}));
    }
}

#[cfg(feature = "model-inference-proof")]
fn math_record(activations: &str, record: &core_llm::math_record::Record) -> Value {
    let records: Vec<_> = record
        .sites
        .iter()
        .map(|((site, kernel, dtype), count)| {
            json!({"site":site,"kernel":kernel,"dtype":dtype,"count":count})
        })
        .collect();
    json!({"schema":"glimmer-training-math-record-v1","activations":activations,
        "rope_sha256":sha256_bytes_hex(&record.rope),"records":records})
}

#[cfg(feature = "model-inference-proof")]
#[test]
fn glimmer_training_math_record_names_every_site() {
    use core_llm::math_record as math;
    math::begin();
    math::note(math::NORM, Some("kernel"), "F32");
    math::note(math::SCORES, None, "BF16");
    math::rope(|| Ok::<_, ()>([vec![1.], vec![0.]])).unwrap();
    let value = math_record("bf16", &math::finish());
    assert_eq!(
        value["records"],
        json!([{"site":"attention.scores","kernel":null,"dtype":"bf16","count":1},
            {"site":"norm","kernel":"kernel","dtype":"f32","count":1}])
    );
    assert_eq!(
        value["rope_sha256"],
        sha256_bytes_hex(&[0, 0, 128, 63, 0, 0, 0, 0])
    );
}

/// Synthetic records only. The repository holds no permission, and this test keeps it so.
#[test]
fn glimmer_second_training_input_needs_a_recorded_permission() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer");
    if !data
        .join("second_training_input_permission.json")
        .try_exists()
        .unwrap()
    {
        assert!(second_permission(&data)
            .unwrap_err()
            .contains("no recorded permission"));
    }
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("second_training_input_permission.json");
    let record = json!({"schema":"glimmer-second-training-input-permission-v1","granted_by":"test",
        "granted_on":"2000-01-01","token_ids_sha256":SECOND_TOKENS,"purpose":SECOND_PURPOSE,
        "limit_seeds":[1,2,3,4,5,6,7,8],"statement":"synthetic"});
    for (key, value) in [
        ("token_ids_sha256", json!("0".repeat(64))),
        ("limit_seeds", json!([1, 2, 3, 4, 5, 6, 7])),
        ("limit_seeds", Value::Null),
    ] {
        let mut other = record.clone();
        other[key] = value;
        fs::write(&path, other.to_string()).unwrap();
        assert!(second_permission(folder.path())
            .unwrap_err()
            .contains("does not cover"));
    }
    fs::write(&path, record.to_string()).unwrap();
    let (job, data, grant) = second_supervised(second_permission(folder.path()).unwrap());
    let (first, original, first_grant) = supervised();
    assert_eq!(data.examples[0].loss_mask, original.examples[0].loss_mask);
    assert_ne!(data.examples[0].token_ids, original.examples[0].token_ids);
    assert_ne!(job.dataset_digest, first.dataset_digest);
    // Neither grant covers the other input.
    assert!(SupervisedJobPlan::build_authorized(&job, &data, &first_grant).is_err());
    assert!(SupervisedJobPlan::build_authorized(&first, &original, &grant).is_err());
}

#[test]
fn glimmer_training_permissions_and_geometry() {
    let (job, data, _) = supervised();
    assert!(SupervisedJobPlan::build_authorized(&job, &data, &authority(BTreeMap::new())).is_err());
    assert_eq!(initial().len(), 16);
    assert_eq!(job.max_steps, 2);
}
