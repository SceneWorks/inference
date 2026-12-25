//! What the paired MLX proof writes to `rows/native.json`: its runtime fields, and the whole
//! result of the MLX Q8 speed probe. The model proof and the fixture test below use the same
//! functions, so the controller's Python tests read exactly the fields a run produces.
use core_llm::{DecodeReport, Usage};
use serde_json::{json, Value};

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

    /// Measured repetitions of one draft part, after two unmeasured ones.
    pub const SAMPLES: usize = 15;
    /// Measured forwards of one block size, after one that copies the shared KV snapshot.
    pub const STEPS: usize = 12;
    /// A block holds the anchor and its drafts.
    pub const ROWS: [i32; 8] = [1, 2, 3, 4, 5, 7, 9, 13];
    pub const PROPOSALS: [usize; 7] = [1, 2, 3, 4, 6, 8, 12];
    /// The frozen cases and draft depths of the served requests. Depth 0 is plain decoding.
    pub const CASES: [&str; 2] = ["image", "long"];
    pub const DEPTHS: [u32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

    /// Decode steps after the long prompt: their name, their row counts in turn, and whether the
    /// request's memory check runs.
    pub const HELD: [(&str, &[i32], bool); 3] = [
        ("plain", &[1], true),
        ("changing", &ROWS, true),
        ("changing_unchecked", &ROWS, false),
    ];
    /// The tokens of one such run: as many as pass between two periodic releases.
    pub const HELD_TOKENS: i32 = 256;

    /// What MLX held beside the start of the run (`start_bytes`), at most, before any step.
    pub struct Held {
        pub keys: i32,
        pub steps: usize,
        pub elapsed_ns: u64,
        pub start_bytes: usize,
        pub most_bytes: usize,
        pub limit_bytes: u64,
        pub released: (usize, u64),
    }

    pub fn held(name: &str, held: &Held) -> Value {
        json!({"name":name,"keys":held.keys,"steps":held.steps,"elapsed_ns":held.elapsed_ns,
            "start_bytes":held.start_bytes,"most_bytes":held.most_bytes,"limit_bytes":held.limit_bytes,
            "releases":held.released.0,"release_ns":held.released.1})
    }

    /// A drafted reply after a short prompt. It is 16 tokens longer than the window, so that the
    /// last periodic release sees the draft's context full.
    pub const REPLY: [u32; 3] = [20, 2_048 + 16, 12];

    /// `start` is before the prompt. It and each sample hold what MLX holds and the process
    /// footprint. A sample is taken just before a release and starts with the tokens so far.
    pub fn footprint(
        [prompt, new, depth]: [u32; 3],
        price: u64,
        start: [u64; 2],
        [verified, accepted]: [u64; 2],
        samples: &[[u64; 3]],
    ) -> Value {
        json!({"prompt_tokens":prompt,"new_tokens":new,"depth":depth,"price_bytes":price,"start":start,
            "verify_steps":verified,"accepted_tokens":accepted,"samples":samples})
    }

    /// A step's parts are timed after these prompts, for one row and for a block.
    pub const PART_CASES: [&str; 2] = ["short", "long"];
    pub const PART_ROWS: [i32; 2] = [1, 4];
    /// How INT4 submits a step's layers: as the product does, without its wait, and all at once. The
    /// other builds have only the last way, which is their product.
    pub const ARMS: [&str; 3] = ["present", "unlimited", "whole"];

    /// Each sample holds the nanoseconds until the forward returned and until its logits were
    /// ready, those the GPU was busy, and the kernels and command buffers it ran.
    pub fn part(case: &str, keys: i32, rows: i32, arm: &str, samples: &[[u64; 5]]) -> Value {
        json!({"case":case,"keys":keys,"rows":rows,"arm":arm,"samples":samples})
    }

    pub fn measurement(name: &str, rows: i32, ns: &[u64]) -> Value {
        json!({"name":name,"rows":rows,"ns":ns})
    }

    pub fn step((pass, rows): (usize, i32), ns: &[u64], [compared, equal]: [usize; 2]) -> Value {
        json!({"pass":pass,"rows":rows,"ns":ns,"compared":compared,"equal":equal})
    }

    pub fn served(
        (case, kind, depth): (&str, &str, u32),
        usage: &Usage,
        decode: &DecodeReport,
        elapsed_ns: u64,
        same_tokens: bool,
        releases: usize,
    ) -> Value {
        json!({"case":case,"kind":kind,"requested_depth":depth,
            "effective_depth":decode.draft_tokens,"prompt_tokens":usage.prompt_tokens,
            "prefix_hit_tokens":decode.prefix_hit_tokens,
            "generated_tokens":usage.generated_tokens,"elapsed_ns":elapsed_ns,
            "target_forwards":decode.target_forwards,"verify_steps":decode.verify_steps,
            "proposed_tokens":decode.proposed_tokens,"accepted_tokens":decode.accepted_tokens,
            "same_tokens":same_tokens,"releases":releases})
    }

    pub fn generation(
        steps: Vec<Value>,
        parts: Vec<Value>,
        draft: Vec<Value>,
        kept: Vec<Value>,
        footprint: Value,
        served: Vec<Value>,
    ) -> Value {
        json!({"accepted":false,"steps":steps,"parts":parts,"draft":draft,"held":kept,"footprint":footprint,
            "served":served})
    }

    /// Print one finished part. The test's stdout is uploaded even when the run or its report
    /// fails later, so a measured part is never lost.
    #[cfg(feature = "model-inference-proof")]
    pub fn publish(part: &str, value: &Value) {
        println!("\nGLIMMER_SPEED_PROBE {part} {value}");
    }
}

/// The product probe's schedule and fields.
pub(in crate::provider) mod exact {
    use super::*;

    pub const CASES: [&str; 3] = ["short", "budget", "window"];
    pub const FOOTPRINT: [(&str, bool); 2] = [("checked", true), ("unchecked", false)];

    /// The draft's products in the order in which it computes them.
    pub fn names() -> Vec<String> {
        let mut names = vec!["fc".into()];
        for i in 0..5 {
            names.extend(["k", "v"].map(|n| format!("layer{i}_context_{n}")));
        }
        for i in 0..5 {
            let block = [
                "attn_kernel",
                "q",
                "k",
                "v",
                "o",
                "mlp_kernel",
                "gate",
                "up",
                "down",
            ];
            names.extend(block.map(|n| format!("layer{i}_{n}")));
        }
        names
    }

    /// Values that are not the exact value rounded once, and the errors' squares and sum.
    #[derive(Default)]
    pub struct Line {
        pub other: u64,
        pub squares: f64,
        pub sum: f64,
    }

    pub fn product(
        (case, name): (&str, &str),
        [ran, rows, values]: [usize; 3],
        lines: &[(&str, Line)],
    ) -> Value {
        let line = |l: &Line| json!({"other":l.other,"squares":l.squares,"sum":l.sum});
        let lines: serde_json::Map<_, _> = lines
            .iter()
            .map(|(name, l)| (name.to_string(), line(l)))
            .collect();
        json!({"case":case,"name":name,"ran":ran,"rows":rows,"values":values,"lines":lines})
    }

    /// `start` and each sample hold what MLX holds and the process footprint, in bytes.
    pub fn footprint(
        name: &str,
        start: [u64; 2],
        limit: u64,
        releases: usize,
        samples: &[[u64; 3]],
    ) -> Value {
        json!({"name":name,"start":start,"limit_bytes":limit,"releases":releases,"samples":samples})
    }

    pub fn generation(products: Vec<Value>, footprint: Vec<Value>) -> Value {
        json!({"accepted":false,"products":products,"footprint":footprint})
    }
}

/// The product probe's result with invented numbers, for the controller's test.
#[test]
fn the_product_probe_result_matches_the_controller_fixture() {
    use exact::*;
    let mut products = Vec::new();
    for case in CASES {
        for name in names() {
            let of = |other, squares| Line {
                other,
                squares,
                sum: 0.25,
            };
            let mut lines = vec![
                ("mlx", of(40, 4.)),
                ("fp32", of(10, 1.21)),
                ("once", of(0, 1.)),
            ];
            if name == "fc" || name.ends_with("_context_v") {
                lines.extend([
                    ("mlx_kept", of(20, 2.25)),
                    ("reference_kept", of(4, 1.)),
                    ("once_kept", of(0, 1.)),
                ]);
            }
            products.push(product((case, &name), [16, 16, 16_000], &lines));
        }
    }
    let samples: Vec<_> = (1..=8)
        .map(|i| [256 * i, (50 << 30) + (i << 26), (60 << 30) + (i << 26)])
        .collect();
    let runs = FOOTPRINT.map(|(name, checked)| {
        let (limit, releases) = if checked { (400 << 20, 3) } else { (0, 0) };
        footprint(name, [50 << 30, 60 << 30], limit, releases, &samples)
    });
    let made = generation(products, runs.to_vec());
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../testdata/glimmer/exact_probe_generation.json");
    let fixture: Option<Value> = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    assert!(
        Some(&made) == fixture.as_ref(),
        "the product probe writes another result than {}; if that is intended, replace it with\n{made}",
        path.display()
    );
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
    let mut steps = Vec::new();
    for pass in 0..2 {
        let mut order = ROWS;
        if pass == 1 {
            order.reverse();
        }
        for rows in order {
            let all = (STEPS + 1) * rows as usize;
            steps.push(step((pass, rows), &times(STEPS), [all, all - 1]));
        }
    }
    // The fixture is a Q8 record, whose product submits a step at once.
    let mut parts = Vec::new();
    for (case, keys) in PART_CASES.into_iter().zip([156, 17_161]) {
        for rows in PART_ROWS {
            let samples: Vec<_> = (0..STEPS)
                .map(|_| [next(), 2 * next(), next(), 900, 12])
                .collect();
            parts.push(part(case, keys, rows, ARMS[0], &samples));
        }
    }
    let mut draft = vec![measurement("prompt_context", 156, &times(1))];
    draft.extend(ROWS.map(|rows| measurement("committed_context", rows, &times(SAMPLES))));
    draft.extend(PROPOSALS.map(|n| measurement("proposal", n as i32, &times(SAMPLES))));
    let mut requests = Vec::new();
    for case in CASES {
        for depth in DEPTHS {
            for (kind, tokens) in [("fill", 1), ("first", 1), ("whole", 21)] {
                if kind == "fill" && depth > 1 {
                    continue;
                }
                let usage = Usage {
                    prompt_tokens: 176,
                    generated_tokens: tokens,
                };
                let decode = DecodeReport {
                    draft_tokens: (depth > 0).then_some(depth),
                    target_forwards: u64::from(tokens),
                    ..Default::default()
                };
                // A whole request takes 200 ms longer than the one limited to its first token.
                let elapsed = next() + if kind == "whole" { 200_000_000 } else { 0 };
                requests.push(served(
                    (case, kind, depth),
                    &usage,
                    &decode,
                    elapsed,
                    true,
                    2,
                ));
            }
        }
    }
    let kept = HELD
        .map(|(name, _, checked)| {
            let run = Held {
                keys: 17_161,
                steps: HELD_TOKENS as usize,
                elapsed_ns: next(),
                start_bytes: 50 << 30,
                most_bytes: 51 << 30,
                limit_bytes: if checked { 2 << 30 } else { 0 },
                released: if checked { (3, next()) } else { (0, 0) },
            };
            held(name, &run)
        })
        .to_vec();
    let samples: Vec<_> = (0..=8)
        .map(|i| [(256 * i).max(2), (50 << 30) + (i << 20), 51 << 30])
        .collect();
    let footprint = footprint(REPLY, 3 << 30, [49 << 30, 50 << 30], [900, 1_163], &samples);
    let generation = generation(steps, parts, draft, kept, footprint, requests);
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
