//! What the paired MLX proof writes to `rows/native.json`: its runtime fields, and the whole
//! result of the MLX Q8 speed probe. The model proof and the fixture test below use the same
//! functions, so the controller's Python tests read exactly the fields a run produces.
use core_llm::{DecodeReport, Usage};
use serde_json::{json, Map, Value};

/// The loaded provider as the controller must see it. Every field is always written.
pub(in crate::provider) struct Observation<'a> {
    pub build: &'a str,
    pub mode: &'a str,
    pub repo: &'a str,
    pub revision: &'a str,
    pub config_sha256: &'a str,
    pub load_required_bytes: u64,
    pub working_room_bytes: u64,
    pub peak_allocated_bytes: usize,
    pub settled_load_footprint_bytes: Option<u64>,
    pub global_kv: &'a str,
    pub activation: &'a str,
    pub layer_residency: &'a str,
    pub offload_policy: &'a str,
    pub draft_precision: Option<&'a str>,
    pub draft_sha256: Option<String>,
    pub draft_revision: Option<&'a str>,
    pub supports_lora_adapter: bool,
    pub bf16_transfer: Option<&'a str>,
    pub adapter_transfer_refusal: Option<String>,
    pub adapter_digest: Option<&'a str>,
    pub adapter_origin: Option<&'a str>,
    pub adapter_base_revision: Option<&'a str>,
}

impl Observation<'_> {
    pub fn json(&self) -> Value {
        json!({"build":self.build,"mode":self.mode,"repo":self.repo,"revision":self.revision,
            "load_required_bytes":self.load_required_bytes,"working_room_bytes":self.working_room_bytes,
            "peak_allocated_bytes":self.peak_allocated_bytes,
            "settled_load_footprint_bytes":self.settled_load_footprint_bytes,
            "config_sha256":self.config_sha256,"device":"mlx-metal","local_kv":"bf16","global_kv":self.global_kv,
            "activation":self.activation,"layer_residency":self.layer_residency,"offload_policy":self.offload_policy,
            "draft_precision":self.draft_precision,"draft_sha256":self.draft_sha256,"draft_revision":self.draft_revision,
            "supports_lora_adapter":self.supports_lora_adapter,
            "bf16_transfer":self.bf16_transfer,"adapter_transfer_refusal":self.adapter_transfer_refusal,
            "adapter_digest":self.adapter_digest,"adapter_origin":self.adapter_origin,
            "adapter_base_revision":self.adapter_base_revision})
    }
}

/// The speed probe's schedule. The controller refuses any other order or name.
pub(in crate::provider) mod speed {
    use super::*;

    /// Measured repetitions of one matrix product or draft part, after two unmeasured ones.
    pub const SAMPLES: usize = 15;
    /// Measured forwards of one arm, after one that copies the shared KV snapshot.
    pub const STEPS: usize = 12;
    pub const ROWS: [i32; 3] = [1, 2, 4];
    pub const BLOCKS: [i32; 5] = [1, 2, 4, 16, 128];
    /// The long prompt is this prefix of the frozen long case, past the 2,048-row window.
    pub const LONG: usize = 2560;
    pub const SERVED: u32 = 96;
    pub const PRODUCTS: [&str; 5] = [
        "packed_product",
        "packed_kept_tables",
        "packed_mlx_block",
        "dense_by_row",
        "dense_block",
    ];
    pub const ARMS: [&str; 6] = [
        "product",
        "kept_tables",
        "submit",
        "submit_kept_tables",
        "lazy_kept_tables",
        "split",
    ];
    pub const LONG_ARMS: [&str; 3] = ["product", "submit_kept_tables", "split"];
    pub const PROPOSALS: [usize; 2] = [1, 3];
    /// Arm, token limit and draft depth of each served request.
    pub const REQUESTS: [(&str, u32, u32); 7] = [
        ("product", 1, 0),
        ("product", SERVED, 0),
        ("product", SERVED, 1),
        ("product", SERVED, 3),
        ("submit_kept_tables", SERVED, 0),
        ("submit_kept_tables", SERVED, 1),
        ("submit_kept_tables", SERVED, 3),
    ];

    pub fn measurement(name: &str, rows: i32, ns: &[u64]) -> Value {
        json!({"name":name,"rows":rows,"ns":ns})
    }

    /// `phases` holds each phase's name, calls, input rows and nanoseconds.
    pub fn report<'a>(waits: u64, phases: impl IntoIterator<Item = (&'a str, [u64; 3])>) -> Value {
        let phases = phases
            .into_iter()
            .map(|(name, [calls, rows, ns])| {
                (name.to_owned(), json!({"calls":calls,"rows":rows,"ns":ns}))
            })
            .collect::<Map<_, _>>();
        json!({"waits":waits,"phases":phases})
    }

    pub fn prefill(arm: &str, ns: u64, report: Value) -> Value {
        json!({"arm":arm,"ns":ns,"report":report})
    }

    pub fn step(
        (arm, pass, rows): (&str, usize, i32),
        ns: &[u64],
        [compared, equal]: [usize; 2],
        report: Value,
    ) -> Value {
        json!({"arm":arm,"pass":pass,"rows":rows,"ns":ns,"compared":compared,"equal":equal,"report":report})
    }

    pub fn prompt(case: &str, tokens: usize, prefill: Vec<Value>, steps: Vec<Value>) -> Value {
        json!({"case":case,"tokens":tokens,"prefill":prefill,"steps":steps})
    }

    pub fn served(
        (arm, limit, depth): (&str, u32, u32),
        usage: &Usage,
        decode: &DecodeReport,
        elapsed_ns: u64,
        same_tokens: bool,
    ) -> Value {
        json!({"arm":arm,"limit":limit,"requested_depth":depth,
            "effective_depth":decode.draft_tokens,"prompt_tokens":usage.prompt_tokens,
            "generated_tokens":usage.generated_tokens,"elapsed_ns":elapsed_ns,
            "target_forwards":decode.target_forwards,"verify_steps":decode.verify_steps,
            "proposed_tokens":decode.proposed_tokens,"accepted_tokens":decode.accepted_tokens,
            "same_tokens":same_tokens})
    }

    pub fn generation(
        matrices: Vec<Value>,
        prompts: [Value; 2],
        draft: Vec<Value>,
        served: Vec<Value>,
    ) -> Value {
        json!({"accepted":false,"matrices":matrices,"prompts":prompts,"draft":draft,"served":served})
    }

    /// Print one finished part. The test's stdout is uploaded even when the run or its report
    /// fails later, so a measured part is never lost.
    #[cfg(feature = "model-inference-proof")]
    pub fn publish(part: &str, value: &Value) {
        println!("\nGLIMMER_SPEED_PROBE {part} {value}");
    }
}

/// The complete child record of the speed probe with invented times.
/// `scripts/tests/test_glimmer_mlx_speed_probe.py` seals the same file.
#[test]
fn the_speed_probe_record_matches_the_controller_fixture() {
    use super::glimmer_native::child_record;
    use speed::*;
    use std::cell::Cell;
    let count = Cell::new(1_000_000);
    let next = || {
        count.set(count.get() + 1);
        count.get()
    };
    let times = |n: usize| (0..n).map(|_| next()).collect::<Vec<u64>>();
    let seen = |arm: &str| {
        if arm == "split" {
            let names = ["between", "packed", "dense", "attention"];
            report(364, names.map(|name| (name, [2, 2, next()])))
        } else {
            report(364, [])
        }
    };
    let mut matrices: Vec<_> = ["empty_wait", "widen_tables"]
        .map(|name| measurement(name, 1, &times(SAMPLES)))
        .into();
    for rows in BLOCKS {
        matrices.extend(PRODUCTS.map(|name| measurement(name, rows, &times(SAMPLES))));
    }
    let prompt = |case: &str, tokens, arms: &[&str]| {
        let first = arms
            .iter()
            .map(|arm| prefill(arm, next(), seen(arm)))
            .collect();
        let mut steps = Vec::new();
        for pass in 0..2 {
            let mut order = arms.to_vec();
            if pass == 1 {
                order.reverse();
            }
            for arm in order {
                for rows in ROWS {
                    let all = (STEPS + 1) * rows as usize;
                    steps.push(step(
                        (arm, pass, rows),
                        &times(STEPS),
                        [all, all - 1],
                        seen(arm),
                    ));
                }
            }
        }
        speed::prompt(case, tokens, first, steps)
    };
    let prompts = [
        prompt("short", 156, &ARMS),
        prompt("long", LONG, &LONG_ARMS),
    ];
    let mut draft = vec![measurement("prompt_context", 156, &times(1))];
    draft.extend(ROWS.map(|rows| measurement("committed_context", rows, &times(SAMPLES))));
    draft.extend(PROPOSALS.map(|n| measurement("proposal", n as i32, &times(SAMPLES))));
    let requests = REQUESTS.map(|(arm, limit, depth)| {
        let usage = Usage {
            prompt_tokens: 176,
            generated_tokens: limit,
        };
        let decode = DecodeReport {
            draft_tokens: (depth > 0).then_some(depth),
            target_forwards: u64::from(limit),
            ..Default::default()
        };
        served((arm, limit, depth), &usage, &decode, next(), depth == 0)
    });
    let generation = generation(matrices, prompts, draft, requests.into());
    let manifest: Value = serde_json::from_str(include_str!(
        "../../../../../../release/glimmer-official-manifest.json"
    ))
    .unwrap();
    let find = |list: &str, key: &str, value: &str| {
        let rows = manifest[list].as_array().unwrap();
        rows.iter().find(|row| row[key] == value).unwrap().clone()
    };
    let base = find("builds", "build", "mlx_q8");
    let config = base["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|file| file["path"] == "config.json")
        .unwrap();
    let draft = core_llm::glimmer::draft::DraftTier::Bf16.artifact();
    let weights = draft
        .files
        .iter()
        .find(|file| file.path == "model.safetensors")
        .unwrap();
    let runtime = Observation {
        build: "mlx_q8",
        mode: "native-bf16kv",
        repo: base["repository"].as_str().unwrap(),
        revision: base["revision"].as_str().unwrap(),
        config_sha256: config["sha256"].as_str().unwrap(),
        load_required_bytes: 40 << 30,
        working_room_bytes: 8 << 30,
        peak_allocated_bytes: 45 << 30,
        settled_load_footprint_bytes: None,
        global_kv: "bf16",
        activation: "native",
        layer_residency: "resident",
        offload_policy: "resident",
        draft_precision: Some("bf16"),
        draft_sha256: Some(weights.sha256.clone()),
        draft_revision: Some(&draft.revision),
        supports_lora_adapter: false,
        bf16_transfer: None,
        adapter_transfer_refusal: None,
        adapter_digest: None,
        adapter_origin: None,
        adapter_base_revision: None,
    }
    .json();
    // The controller supplies the plan's own values for the null fields.
    let request = json!({"selection":"glimmer-draft-native"});
    let mut child = child_record(
        &json!({}),
        &request,
        "",
        &Value::Null,
        [json!({}), json!({})],
        runtime,
        generation,
    )
    .unwrap();
    for key in ["request", "plan_sha256"] {
        child[key] = Value::Null;
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/glimmer/speed_probe_record.json");
    let fixture: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert!(
        child == fixture,
        "the speed probe writes another record than {}; if that is intended, replace it with\n{child}",
        path.display()
    );
}
