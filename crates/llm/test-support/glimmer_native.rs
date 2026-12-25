//! Shared proof-only reader/writer for the dedicated native Glimmer draft and PEFT profiles.
//! The external controller authenticates artifact coordinates, evaluates raw numerical
//! outputs and independently replays the completed owned process and reader receipts.
#![allow(dead_code)] // The two backend proof modules consume different optional components.
use super::reference::{Case, Reference};
use core_llm::{glimmer, sha256_file_hex};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, String>;

fn require(condition: bool, error: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(error.into())
    }
}

fn optional_path(name: &str) -> Result<Option<PathBuf>> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .map(|path| {
            require(path.is_absolute(), "native proof path must be absolute")?;
            Ok(path)
        })
        .transpose()
}

fn path(name: &str) -> Result<PathBuf> {
    optional_path(name)?.ok_or_else(|| format!("missing {name}"))
}

fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn hash(path: &Path) -> Result<String> {
    sha256_file_hex(path).map_err(|e| e.to_string())
}

fn check_reference(root: Option<&Path>, coordinate: &Value, binding: &Value) -> Result<()> {
    match root {
        Some(root) => {
            let receipt = read(&root.join("receipt.json"))?;
            require(
                !coordinate.is_null()
                    && ["source_sha", "run_id", "run_attempt"]
                        .iter()
                        .all(|key| receipt[*key] == coordinate[*key])
                    && binding == &hash(&root.join("receipt.json"))?
                    && receipt["manifest_sha256"] == hash(&root.join("manifest.json"))?,
                "native proof reference coordinate or content digest differs",
            )
        }
        None => require(
            coordinate.is_null() && binding.is_null(),
            "missing selected native reference",
        ),
    }
}

/// The draft fixture of one pass rule input: `(name, context end, block rows,
/// anchor)` and the tap formula. The second input is fixed by section 10.2 of
/// `pass_rules_v3.md`. The normal proof always uses the first.
pub struct DraftInput {
    pub cases: [(&'static str, usize, usize, i32); 3],
    factors: [usize; 4],
}

impl DraftInput {
    pub fn new(second: bool) -> Self {
        let (anchors, factors) = if second {
            ([1133, 6304, 200022], [19, 29, 11, 89])
        } else {
            ([2391, 51, 200008], [17, 31, 13, 97])
        };
        let [short, budget, window] = anchors;
        Self {
            cases: [
                ("short", 11, 16, short),
                ("budget", 37, 5, budget),
                ("window", 2060, 16, window),
            ],
            factors,
        }
    }

    pub fn tap(&self, row: usize, layer: usize, feature: usize) -> f32 {
        let [p, l, f, m] = self.factors;
        let code = (p * row + l * layer + f * feature + row * feature % m) % 257;
        (code as f32 - 128.) / 128.
    }
}

/// The second adapter witness prompt: case `short` without its first two tokens.
pub fn second_witness_prompt(prompt: &[u32], forced: &[u32]) -> Result<Vec<u32>> {
    let ids = prompt.get(2..).unwrap_or_default().to_vec();
    let text: Vec<_> = ids.iter().chain(forced).map(u32::to_string).collect();
    require(
        ids.len() == 154
            && core_llm::sha256_bytes_hex(text.join(",").as_bytes())
                == "49c54e490549bfe12e518477ed5a362febf495acdd65f4c610e5d4d833aaf05d",
        "the second adapter witness input changed",
    )?;
    Ok(ids)
}

/// Which pass rule input a request names. Without the field it is the first.
fn second_input(request: &Value) -> Result<bool> {
    match &request["pass_rules"] {
        Value::Null => Ok(false),
        rules => match rules["input"].as_str() {
            Some("first") => Ok(false),
            Some("second") => Ok(true),
            _ => Err("unknown pass rule input".into()),
        },
    }
}

pub struct NativeProof {
    pub plan: Value,
    pub request: Value,
    pub model_path: PathBuf,
    pub reference_path: PathBuf,
    pub bf16_reference_path: PathBuf,
    pub base_reference_path: PathBuf,
    pub draft_path: Option<PathBuf>,
    pub draft_reference_path: Option<PathBuf>,
    pub adapter_path: Option<PathBuf>,
    pub adapter_reference_path: Option<PathBuf>,
    pub adapted_bf16_reference_path: Option<PathBuf>,
    pub reference: Reference,
    /// The run uses the second pass rule input. Its rows never qualify a proof.
    pub second_input: bool,
    /// The candidate IDs at which every implementation scores the selector.
    pub candidates_path: Option<PathBuf>,
    output: PathBuf,
    plan_sha256: String,
    bindings: Value,
    inputs: RefCell<BTreeMap<String, Value>>,
    rows: RefCell<BTreeMap<String, Value>>,
}

impl NativeProof {
    pub fn output_dir(&self) -> &Path {
        &self.output
    }

    pub fn load(backend: &str, selection: &str) -> Result<Self> {
        let plan_path = path("GLIMMER_NATIVE_PLAN")?;
        let model_path = path("GLIMMER_NATIVE_MODEL")?;
        let reference_path = path("GLIMMER_NATIVE_REFERENCE")?;
        let bf16_reference_path = path("GLIMMER_NATIVE_BF16_REFERENCE")?;
        let base_reference_path = path("GLIMMER_NATIVE_BASE_REFERENCE")?;
        let draft_path = optional_path("GLIMMER_NATIVE_DRAFT")?;
        let draft_reference_path = optional_path("GLIMMER_NATIVE_DRAFT_REFERENCE")?;
        let adapter_path = optional_path("GLIMMER_NATIVE_ADAPTER")?;
        let adapter_reference_path = optional_path("GLIMMER_NATIVE_ADAPTER_REFERENCE")?;
        let adapted_bf16_reference_path = optional_path("GLIMMER_NATIVE_ADAPTED_BF16_REFERENCE")?;
        let output = path("GLIMMER_NATIVE_OUTPUT")?;
        let plan = read(&plan_path)?;
        let request = plan["request"].clone();
        let plan_sha256 = hash(&plan_path)?;
        let bindings: Value = serde_json::from_str(
            &std::env::var("GLIMMER_NATIVE_BINDINGS").map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        require(
            matches!(selection, "glimmer-draft-native" | "glimmer-adapter-native")
                && plan["schema"] == format!("{selection}-plan-v1")
                && request["selection"] == selection
                && request["backend"] == backend
                && request["source_sha"] == plan["source"]["revision"]
                && std::env::var("GLIMMER_NATIVE_PLAN_SHA256").as_deref()
                    == Ok(plan_sha256.as_str())
                && std::env::var("MODEL_INFERENCE_CASE_FQN").ok().as_deref()
                    == plan["proof"]["fqn"].as_str()
                && model_path.is_dir()
                && output.is_dir()
                && fs::read_dir(&output)
                    .map_err(|e| e.to_string())?
                    .next()
                    .is_none(),
            "wrong dedicated native proof source, backend, plan or output",
        )?;
        for (root, coordinate, key) in [
            (
                Some(bf16_reference_path.as_path()),
                "bf16_reference",
                "bf16_receipt_sha256",
            ),
            (
                Some(base_reference_path.as_path()),
                "base_reference",
                "base_receipt_sha256",
            ),
            (
                draft_reference_path.as_deref(),
                "draft_reference",
                "draft_reference_receipt_sha256",
            ),
            (
                adapter_reference_path.as_deref(),
                "adapter_reference",
                "adapter_reference_receipt_sha256",
            ),
            (
                adapted_bf16_reference_path.as_deref(),
                "adapted_bf16_reference",
                "adapted_bf16_receipt_sha256",
            ),
        ] {
            check_reference(root, &request[coordinate], &bindings[key])?;
        }
        let selected = if selection == "glimmer-draft-native" {
            draft_reference_path.as_deref()
        } else {
            adapter_reference_path.as_deref()
        };
        require(
            selected == Some(reference_path.as_path())
                && bindings["reference_receipt_sha256"]
                    == hash(&reference_path.join("receipt.json"))?,
            "wrong selected reference directory",
        )?;
        require(
            hash(&model_path.join("config.json"))?
                == plan["model"]["sha256"]["config.json"]
                    .as_str()
                    .ok_or("missing target config seal")?
                && hash(&model_path.join("tokenizer.json"))?
                    == plan["staged_model"]["sha256"]["tokenizer.json"]
                        .as_str()
                        .ok_or("missing target tokenizer seal")?,
            "wrong sealed native target config or tokenizer",
        )?;
        for (component, root, member) in [
            ("draft", draft_path.as_deref(), "config.json"),
            ("adapter", adapter_path.as_deref(), "adapter_config.json"),
        ] {
            match root {
                Some(root) => require(
                    hash(&root.join(member))?
                        == plan[component]["sha256"][member]
                            .as_str()
                            .ok_or("missing component config seal")?,
                    "wrong selected component configuration bytes",
                )?,
                None => require(
                    plan[component].is_null(),
                    "missing selected component snapshot",
                )?,
            }
        }
        let second_input = second_input(&request)?;
        let rules = optional_path("GLIMMER_NATIVE_PASS_RULES")?;
        require(
            rules.is_some() == (second_input && draft_path.is_some())
                && rules.as_deref().is_none_or(Path::is_dir),
            "a second draft input needs the candidate IDs of its own campaign",
        )?;
        let candidates_path = rules.or_else(|| draft_reference_path.clone());
        let manifest = read(&bf16_reference_path.join("manifest.json"))?;
        let entries = manifest["cases"]
            .as_array()
            .ok_or("missing independent frozen cases")?;
        let frozen: Value =
            serde_json::from_str(include_str!("../testdata/glimmer/reference_inputs.json"))
                .map_err(|e| e.to_string())?;
        let frozen = frozen.as_array().ok_or("wrong frozen Glimmer cases")?;
        require(
            entries.len() == frozen.len(),
            "wrong independent target case count",
        )?;
        let mut cases = Vec::with_capacity(frozen.len());
        for (entry, expect) in entries.iter().zip(frozen) {
            require(
                expect
                    .as_object()
                    .ok_or("bad frozen case")?
                    .iter()
                    .all(|(k, v)| entry.get(k) == Some(v)),
                "independent target input fixture changed",
            )?;
            cases.push(Case::load(
                &bf16_reference_path,
                entry,
                glimmer::VOCAB_SIZE,
                glimmer::HIDDEN_SIZE,
                false,
            )?);
        }
        Ok(Self {
            plan,
            request,
            model_path,
            reference_path,
            bf16_reference_path,
            base_reference_path,
            draft_path,
            draft_reference_path,
            adapter_path,
            adapter_reference_path,
            adapted_bf16_reference_path,
            reference: Reference { cases },
            second_input,
            candidates_path,
            output,
            plan_sha256,
            bindings,
            inputs: RefCell::new(BTreeMap::new()),
            rows: RefCell::new(BTreeMap::new()),
        })
    }

    pub fn record_inputs(
        &self,
        case: &Case,
        ids: &[u32],
        positions: &[u32],
        media: &[[usize; 2]],
    ) -> Result<()> {
        self.reference
            .case(&case.name)?
            .verify_inputs(ids, positions, media)?;
        require(
            !self.inputs.borrow().contains_key(&case.name),
            "duplicate native target input witness",
        )?;
        self.inputs.borrow_mut().insert(
            case.name.clone(),
            json!({"input_ids":ids,"position_ids":positions,"media_ranges":media}),
        );
        Ok(())
    }

    fn write(
        &self,
        name: &str,
        shape: &[usize],
        bytes: impl FnOnce(&mut BufWriter<fs::File>) -> std::io::Result<()>,
    ) -> Result<()> {
        require(
            !name.is_empty()
                && !name.contains(['/', '\\', ':'])
                && !matches!(name, "." | ".." | "native.json")
                && shape.iter().all(|n| *n > 0)
                && !self.rows.borrow().contains_key(name),
            "invalid native matrix filename or shape",
        )?;
        let path = self.output.join(name);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| e.to_string())?;
        let mut writer = BufWriter::new(file);
        bytes(&mut writer)
            .and_then(|()| writer.flush())
            .map_err(|e| e.to_string())?;
        self.rows
            .borrow_mut()
            .insert(name.into(), json!({"shape":shape,"sha256":hash(&path)?}));
        Ok(())
    }

    pub fn write_f32(&self, name: &str, shape: [usize; 2], values: &[f32]) -> Result<()> {
        require(
            name.ends_with(".f32le")
                && shape[0].checked_mul(shape[1]) == Some(values.len())
                && values.iter().all(|v| v.is_finite()),
            "wrong native f32 witness shape or value",
        )?;
        self.write(name, &shape, |writer| {
            for value in values {
                writer.write_all(&value.to_le_bytes())?;
            }
            Ok(())
        })
    }

    pub fn write_i32(&self, name: &str, shape: [usize; 2], values: &[i32]) -> Result<()> {
        require(
            name.ends_with(".i32le")
                && shape[0].checked_mul(shape[1]) == Some(values.len())
                && values
                    .iter()
                    .all(|v| (0..glimmer::VOCAB_SIZE as i32).contains(v)),
            "wrong native ID witness shape or value",
        )?;
        self.write(name, &shape, |writer| {
            for value in values {
                writer.write_all(&value.to_le_bytes())?;
            }
            Ok(())
        })
    }

    pub fn write_axes(
        &self,
        name: &str,
        senders: &[Vec<i32>],
        receivers: &[Vec<i32>],
    ) -> Result<()> {
        require(
            name.ends_with(".actual_selector_axes.json")
                && senders.len() == receivers.len()
                && senders.iter().chain(receivers).all(|row| {
                    row.len() == 16
                        && row
                            .iter()
                            .all(|&v| (0..glimmer::VOCAB_SIZE as i32).contains(&v))
                }),
            "wrong actual selector axes",
        )?;
        let raw = serde_json::to_vec(&json!({"senders":senders,"receivers":receivers}))
            .map_err(|e| e.to_string())?;
        self.write(name, &[senders.len(), 2, 16], |writer| {
            writer.write_all(&raw)
        })
    }

    pub fn finish(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.inputs.borrow().len() == self.reference.cases.len(),
            "missing native target input witness",
        )?;
        self.finish_child(runtime, generation)
    }

    /// The explicit draft diagnosis observes stock generation, not the
    /// independently teacher-forced numerical inventory of a qualification.
    /// Its controller and receipt are required to refuse release admission.
    #[allow(dead_code)]
    pub fn finish_parity(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && ((self.request["build"] == "nvfp4"
                    && self.plan["nvfp4_draft_parity"].is_object()
                    && self.plan.get("w8a16_draft_parity").is_none())
                    || (self.request["build"] == "candle_q8"
                        && self.request["mode"] == "w8a16-bf16kv"
                        && self.request["draft_tier"] == "bf16"
                        && self.plan["w8a16_draft_parity"].is_object()
                        && self.plan.get("nvfp4_draft_parity").is_none()))
                && generation["accepted"] == false
                && self.inputs.borrow().is_empty(),
            "wrong nonqualifying draft parity diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    /// The MLX Q8, BF16 or INT4 speed diagnosis publishes only wall times and counts.
    #[allow(dead_code)]
    pub fn finish_speed(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "mlx"
                && self.request["selection"] == "glimmer-draft-native"
                && ["mlx_q8", "bf16", "int4"]
                    .iter()
                    .any(|b| self.request["build"] == *b)
                && self.plan["kernel_probe"].is_object()
                && generation["accepted"] == false
                && self.inputs.borrow().is_empty()
                && self.rows.borrow().is_empty(),
            "wrong nonqualifying MLX speed diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    /// The first-block NVFP4 attention diagnosis publishes only bounded
    /// digests and scalar comparisons. Its raw rows must stay in the child.
    #[allow(dead_code)]
    pub fn finish_components(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && self.request["build"] == "nvfp4"
                && self.plan["nvfp4_draft_components"].is_object()
                && self.plan.get("nvfp4_draft_parity").is_none()
                && self.plan.get("w8a16_draft_parity").is_none()
                && generation["accepted"] == false
                && self.inputs.borrow().is_empty()
                && self.rows.borrow().is_empty(),
            "wrong nonqualifying NVFP4 draft component diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    /// The independent-body diagnostic writes the usual draft-only matrices
    /// into runner work storage. Its controller publishes only their hashes
    /// and scalar comparisons, and it cannot be used as a qualification.
    #[allow(dead_code)]
    pub fn finish_draft_body(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && self.request["build"] == "nvfp4"
                && self.request["mode"] == "mixed-nvfp4kv"
                && self.request["policy"] == "glimmer-draft-native-nvfp4-body-components-gpu1-v1"
                && self.plan["nvfp4_draft_body_components"].is_object()
                && self.plan.get("nvfp4_draft_parity").is_none()
                && self.plan.get("w8a16_draft_parity").is_none()
                && self.plan.get("nvfp4_draft_components").is_none()
                && generation == json!({"accepted":false,"cases":["short","budget","window"]})
                && self.inputs.borrow().is_empty()
                && !self.rows.borrow().is_empty(),
            "wrong nonqualifying NVFP4 draft body diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    #[allow(dead_code)]
    pub fn finish_draft_same_input(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && self.request["build"] == "nvfp4"
                && self.request["mode"] == "mixed-nvfp4kv"
                && self.request["policy"] == "glimmer-draft-native-nvfp4-same-input-gpu1-v1"
                && self.plan["nvfp4_draft_same_input"].is_object()
                && self.plan.get("nvfp4_draft_parity").is_none()
                && self.plan.get("w8a16_draft_parity").is_none()
                && self.plan.get("nvfp4_draft_components").is_none()
                && self.plan.get("nvfp4_draft_body_components").is_none()
                && generation == json!({"accepted":false,"cases":["short"],"layers":[0,1]})
                && self.inputs.borrow().is_empty()
                && !self.rows.borrow().is_empty(),
            "wrong nonqualifying NVFP4 draft same-input diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    /// The kernel probe publishes counts and times only. Its plan field and
    /// controller refuse every qualification reader.
    #[allow(dead_code)]
    pub fn finish_kernel_probe(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && self.plan["kernel_probe"].is_object()
                && generation["accepted"] == false
                && self.inputs.borrow().is_empty()
                && self.rows.borrow().is_empty(),
            "wrong nonqualifying Glimmer kernel probe",
        )?;
        self.finish_child(runtime, generation)
    }

    fn finish_child(&self, runtime: Value, generation: Value) -> Result<()> {
        let receipt = child_record(
            &self.plan,
            &self.request,
            &self.plan_sha256,
            &self.bindings,
            [json!(*self.inputs.borrow()), json!(*self.rows.borrow())],
            runtime,
            generation,
        )?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.output.join("native.json"))
            .map_err(|e| e.to_string())?;
        // The 91-token adapted trace includes all cache and per-layer hashes.
        // Omit whitespace so even fully rejected proposals fit the 8 MiB cap.
        if self.plan["w8a16_draft_parity"].is_object() && self.adapter_path.is_some() {
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, &receipt).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())
        } else {
            serde_json::to_writer_pretty(file, &receipt).map_err(|e| e.to_string())
        }
    }
}

/// The whole of `native.json`. The controller refuses any other field.
pub fn child_record(
    plan: &Value,
    request: &Value,
    plan_sha256: &str,
    bindings: &Value,
    [inputs, rows]: [Value; 2],
    runtime: Value,
    generation: Value,
) -> Result<Value> {
    let selection = request["selection"].as_str().ok_or("missing selection")?;
    Ok(json!({"schema":format!("{selection}-child-v1"),
        "request":request,"source":plan["source"],"proof":plan["proof"],"model":plan["model"],
        "plan_sha256":plan_sha256,"bindings":bindings,"inputs":inputs,"rows":rows,
        "runtime":runtime,"generation":generation}))
}

/// An unavailable explicit proposer resolves to plain decoding with the
/// shared reason. This path is exclusive to the negative control.
pub(crate) fn plain_reason<'a>(
    report: &'a core_llm::DecodeReport,
    off: &core_llm::DecodeReport,
    reason: &str,
) -> Option<&'a str> {
    if report.proposer != core_llm::ProposerKind::None
        || report.draft.is_some()
        || report.draft_tokens.is_some()
        || report.proposed_tokens != 0
        || report.accepted_tokens != 0
        || report.replay_forwards != 0
        // Compare against the same backend's actual plain target steps.
        || report.verify_steps != off.verify_steps
        || report.target_forwards != off.target_forwards
        || report.tree_verify.is_some()
        || report.speculative_demoted_at.is_some()
        || report.target_forwards == 0
    {
        return None;
    }
    report
        .fallbacks
        .iter()
        .find(|s| s.as_str() == reason)
        .map(String::as_str)
}

#[test]
fn glimmer_second_inputs_match_the_locked_document() {
    let cases: Value =
        serde_json::from_str(include_str!("../testdata/glimmer/reference_inputs.json")).unwrap();
    let short = &cases[0];
    assert_eq!(short["name"], "short");
    let ids = |key: &str| serde_json::from_value::<Vec<u32>>(short[key].clone()).unwrap();
    let (prompt, forced) = (ids("input_ids"), ids("forced_ids"));
    let second = second_witness_prompt(&prompt, &forced).unwrap();
    assert_eq!(second[0], 15651);
    assert!(second_witness_prompt(&prompt[1..], &forced).is_err());
    let (first, other) = (DraftInput::new(false), DraftInput::new(true));
    let anchors = |input: &DraftInput| input.cases.map(|case| case.3);
    assert_eq!(anchors(&first), [2391, 51, 200008]);
    assert_eq!(anchors(&other), [1133, 6304, 200022]);
    for (p, l, f) in [(0, 1, 0), (2059, 49, 6655), (12, 13, 200)] {
        let a = (17 * p + 31 * l + 13 * f + (p * f) % 97) % 257;
        let b = (19 * p + 29 * l + 11 * f + (p * f) % 89) % 257;
        assert_eq!(first.tap(p, l, f), (a as f32 - 128.) / 128.);
        assert_eq!(other.tap(p, l, f), (b as f32 - 128.) / 128.);
    }
    for (request, expected) in [
        (json!({}), Some(false)),
        (json!({"pass_rules":{"input":"first"}}), Some(false)),
        (json!({"pass_rules":{"input":"second"}}), Some(true)),
        (json!({"pass_rules":{"input":"third"}}), None),
        (json!({"pass_rules":{}}), None),
    ] {
        assert_eq!(second_input(&request).ok(), expected);
    }
}
