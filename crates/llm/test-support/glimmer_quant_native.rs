//! Shared, proof-only input and raw-output format for native quantized Glimmer.
//! The manual controller independently authenticates both oracles and evaluates
//! the native rows against their frozen independent precision bounds.
use super::reference::{Case, Reference};
use core_llm::{glimmer, sha256_file_hex};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, String>;
const TAPS: [&str; 5] = ["tap1", "tap13", "tap25", "tap37", "tap49"];

fn path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or_else(|| format!("missing absolute {name}"))
}

fn read(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn hash(path: &Path) -> Result<String> {
    sha256_file_hex(path).map_err(|e| e.to_string())
}

fn require(condition: bool, error: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(error.into())
    }
}

fn shape(case: &Case, key: &str) -> Result<[usize; 2]> {
    let n = 1 + case.forced_ids.len();
    match key {
        "logits" => Ok([n, glimmer::VOCAB_SIZE]),
        "projection" if !case.media.is_empty() => Ok([
            case.media
                .iter()
                .flat_map(|m| &m.token_ranges)
                .map(|[a, b]| b - a)
                .sum(),
            glimmer::HIDDEN_SIZE,
        ]),
        tap if TAPS.contains(&tap) => Ok([n, glimmer::HIDDEN_SIZE]),
        _ => Err(format!("unexpected native matrix {}.{key}", case.name)),
    }
}

pub struct NativeProof {
    pub plan: Value,
    pub request: Value,
    pub model_path: PathBuf,
    pub reference: Reference,
    pub(crate) output: PathBuf,
    plan_sha256: String,
    reference_sha256: String,
    bf16_sha256: String,
    inputs: RefCell<BTreeMap<String, Value>>,
    rows: RefCell<BTreeMap<String, Value>>,
}

impl NativeProof {
    pub fn load(backend: &str) -> Result<Self> {
        let plan_path = path("GLIMMER_QUANT_NATIVE_PLAN")?;
        let model_path = path("GLIMMER_QUANT_NATIVE_MODEL")?;
        let quant_root = path("GLIMMER_QUANT_NATIVE_REFERENCE")?;
        let bf16_root = path("GLIMMER_QUANT_NATIVE_BF16_REFERENCE")?;
        let output = path("GLIMMER_QUANT_NATIVE_OUTPUT")?;
        let plan = read(&plan_path)?;
        let request = plan["request"].clone();
        let plan_sha256 = hash(&plan_path)?;
        let reference_sha256 = hash(&quant_root.join("receipt.json"))?;
        let bf16_sha256 = hash(&bf16_root.join("receipt.json"))?;
        for (key, expected) in [
            ("GLIMMER_QUANT_NATIVE_PLAN_SHA256", &plan_sha256),
            ("GLIMMER_QUANT_NATIVE_REFERENCE_SHA256", &reference_sha256),
            ("GLIMMER_QUANT_NATIVE_BF16_SHA256", &bf16_sha256),
        ] {
            require(
                std::env::var(key).as_deref() == Ok(expected.as_str()),
                "native input digest differs",
            )?;
        }
        require(
            plan["schema"] == "glimmer-quant-native-plan-v1"
                && request["selection"] == "glimmer-quant-native"
                && request["backend"] == backend
                && request["source_sha"] == plan["source"]["revision"]
                && std::env::var("MODEL_INFERENCE_CASE_FQN").ok().as_deref()
                    == plan["proof"]["fqn"].as_str()
                && model_path.is_dir()
                && output.is_dir()
                && fs::read_dir(&output)
                    .map_err(|e| e.to_string())?
                    .next()
                    .is_none(),
            "wrong native proof plan, backend or output directory",
        )?;
        if request["policy"] == "glimmer-q8-affine-mlx-cv-v1"
            || request["policy"] == "glimmer-q8-equations-mlx-cv-v1"
        {
            require(
                backend == "mlx"
                    && plan["q8_control"]["environment"]["MLX_ENABLE_TF32"] == "0"
                    && std::env::var("MLX_ENABLE_TF32").as_deref() == Ok("0"),
                "Q8 diagnostic requires FP32 Metal arithmetic from launch",
            )?;
        }
        let quant = read(&quant_root.join("receipt.json"))?;
        let bf16 = read(&bf16_root.join("receipt.json"))?;
        for (receipt, coordinate) in [
            (&quant, &request["quant_reference"]),
            (&bf16, &request["bf16_reference"]),
        ] {
            require(
                ["source_sha", "run_id", "run_attempt"]
                    .iter()
                    .all(|key| receipt[*key] == coordinate[*key]),
                "wrong reference coordinate",
            )?;
        }
        require(
            quant["request"]["build"] == request["build"]
                && quant["request"]["mode"] == request["mode"]
                && quant["request"]["bf16_reference"] == request["bf16_reference"]
                && quant["bf16_receipt_sha256"] == bf16_sha256
                && quant["model"] == plan["model"]
                && quant["manifest_sha256"] == hash(&quant_root.join("manifest.json"))?
                && bf16["manifest_sha256"] == hash(&bf16_root.join("manifest.json"))?,
            "wrong paired quantized and BF16 reference identity",
        )?;
        let quant_manifest = read(&quant_root.join("manifest.json"))?;
        let bf16_manifest = read(&bf16_root.join("manifest.json"))?;
        let frozen: Value =
            serde_json::from_str(include_str!("../testdata/glimmer/reference_inputs.json"))
                .map_err(|e| e.to_string())?;
        let frozen = frozen.as_array().ok_or("bad frozen cases")?;
        let bf16_cases = bf16_manifest["cases"]
            .as_array()
            .ok_or("missing paired reference cases")?;
        let quant_cases = quant_manifest["cases"]
            .as_array()
            .ok_or("missing quantized reference cases")?;
        require(
            frozen.len() == bf16_cases.len() && frozen.len() == quant_cases.len(),
            "wrong reference case count",
        )?;
        let mut cases = Vec::with_capacity(frozen.len());
        for ((frozen, bf16), quant) in frozen.iter().zip(bf16_cases).zip(quant_cases) {
            require(
                frozen
                    .as_object()
                    .ok_or("bad frozen case")?
                    .iter()
                    .all(|(k, v)| bf16.get(k) == Some(v) && quant.get(k) == Some(v)),
                "reference changed frozen input",
            )?;
            cases.push(Case::load(
                &bf16_root,
                bf16,
                glimmer::VOCAB_SIZE,
                glimmer::HIDDEN_SIZE,
                false,
            )?);
        }
        require(
            hash(&model_path.join("config.json"))?
                == plan["model"]["sha256"]["config.json"]
                    .as_str()
                    .ok_or("missing config digest")?,
            "model config differs",
        )?;
        Ok(Self {
            plan,
            request,
            model_path,
            reference: Reference { cases },
            output,
            plan_sha256,
            reference_sha256,
            bf16_sha256,
            inputs: RefCell::new(BTreeMap::new()),
            rows: RefCell::new(BTreeMap::new()),
        })
    }

    pub fn record_inputs(
        &self,
        case: &Case,
        observed_ids: &[u32],
        observed_positions: &[u32],
        observed_media_ranges: &[[usize; 2]],
    ) -> Result<()> {
        let frozen = self.reference.case(&case.name)?;
        frozen.verify_inputs(observed_ids, observed_positions, observed_media_ranges)?;
        require(
            !self.inputs.borrow().contains_key(&case.name),
            "duplicate native case inputs",
        )?;
        self.inputs.borrow_mut().insert(case.name.clone(), json!({"input_ids": observed_ids, "position_ids": observed_positions, "media_ranges": observed_media_ranges}));
        Ok(())
    }

    pub fn write_rows(&self, case: &Case, key: &str, values: &[f32]) -> Result<()> {
        let frozen = self.reference.case(&case.name)?;
        let dims = shape(frozen, key)?;
        require(
            values.len() == dims[0] * dims[1] && values.iter().all(|x| x.is_finite()),
            "wrong native output dimensions or nonfinite value",
        )?;
        let name = format!("{}.{key}.native.f32le", frozen.name);
        let output = self.output.join(&name);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output)
            .map_err(|e| e.to_string())?;
        let mut writer = BufWriter::new(file);
        for value in values {
            writer
                .write_all(&value.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())?;
        self.rows
            .borrow_mut()
            .insert(name, json!({"shape":dims,"sha256":hash(&output)?}));
        Ok(())
    }

    pub fn finish(&self, runtime: Value, generation: Value) -> Result<()> {
        let inputs = self.inputs.borrow();
        let rows = self.rows.borrow();
        for case in &self.reference.cases {
            require(
                inputs.contains_key(&case.name),
                "missing native case inputs",
            )?;
            for key in ["logits"]
                .into_iter()
                .chain(TAPS)
                .chain((!case.media.is_empty()).then_some("projection"))
            {
                require(
                    rows.contains_key(&format!("{}.{key}.native.f32le", case.name)),
                    "missing native matrix",
                )?;
            }
        }
        let receipt = json!({"schema":"glimmer-quant-native-child-v1", "request":self.request,
            "source":self.plan["source"], "proof":self.plan["proof"], "model":self.plan["model"],
            "plan_sha256":self.plan_sha256,"quant_reference_receipt_sha256":self.reference_sha256,
            "bf16_reference_receipt_sha256":self.bf16_sha256,"inputs":*inputs,"rows":*rows,
            "runtime": runtime, "generation":generation});
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.output.join("native.json"))
            .map_err(|e| e.to_string())?;
        serde_json::to_writer_pretty(file, &receipt).map_err(|e| e.to_string())
    }
}
