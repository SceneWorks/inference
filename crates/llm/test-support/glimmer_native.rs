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

    /// Bind every stock matrix before an arithmetic diagnostic can execute its
    /// alternatives. Names, file digests and exact axes are sorted by BTreeMap.
    #[allow(dead_code)]
    pub fn draft_stock_digest(&self) -> Result<String> {
        let rows = self.rows.borrow();
        require(
            rows.len() == 210,
            "wrong complete stock draft matrix inventory",
        )?;
        let mut text = String::new();
        for (name, row) in rows.iter() {
            let sha = row["sha256"].as_str().ok_or("missing stock row digest")?;
            text.push_str(&format!("{name}|{sha}|{}\n", row["shape"]));
        }
        Ok(core_llm::sha256_bytes_hex(text.as_bytes()))
    }

    #[allow(dead_code)]
    pub fn finish_draft_arithmetic(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && self.request["build"] == "nvfp4"
                && self.request["mode"] == "mixed-nvfp4kv"
                && self.request["policy"] == "glimmer-draft-native-nvfp4-arithmetic-gpu1-v1"
                && self.plan["nvfp4_draft_arithmetic"].is_object()
                && self.plan.get("nvfp4_draft_parity").is_none()
                && self.plan.get("w8a16_draft_parity").is_none()
                && self.plan.get("nvfp4_draft_components").is_none()
                && self.plan.get("nvfp4_draft_body_components").is_none()
                && self.plan.get("nvfp4_draft_same_input").is_none()
                && generation["accepted"] == false
                && self.inputs.borrow().is_empty()
                && self.rows.borrow().len() == 840,
            "wrong nonqualifying NVFP4 draft arithmetic diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    /// The rounding-sensitivity diagnostic (SW-7679) keeps its native rows for
    /// replay. Its controller refuses it as a qualification.
    #[allow(dead_code)]
    pub fn finish_draft_sensitivity(&self, runtime: Value, generation: Value) -> Result<()> {
        require(
            self.request["backend"] == "candle-cuda"
                && self.request["selection"] == "glimmer-draft-native"
                && self.plan["draft_sensitivity"].is_object()
                && self.plan["draft_sensitivity"]["draft"] == self.request["draft_tier"]
                && [
                    "nvfp4_draft_parity",
                    "w8a16_draft_parity",
                    "nvfp4_draft_components",
                    "nvfp4_draft_body_components",
                    "nvfp4_draft_same_input",
                    "nvfp4_draft_arithmetic",
                ]
                .iter()
                .all(|key| self.plan.get(*key).is_none())
                && generation["accepted"] == false
                && self.inputs.borrow().is_empty()
                && !self.rows.borrow().is_empty(),
            "wrong nonqualifying draft sensitivity diagnostic",
        )?;
        self.finish_child(runtime, generation)
    }

    fn finish_child(&self, runtime: Value, generation: Value) -> Result<()> {
        let receipt = json!({"schema":format!("{}-child-v1",self.request["selection"].as_str().ok_or("missing selection")?),
            "request":self.request,"source":self.plan["source"],"proof":self.plan["proof"],"model":self.plan["model"],
            "plan_sha256":self.plan_sha256,"bindings":self.bindings,"inputs":*self.inputs.borrow(),"rows":*self.rows.borrow(),
            "runtime":runtime,"generation":generation});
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
