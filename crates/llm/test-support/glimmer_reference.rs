//! Reader shared by the explicit native Glimmer BF16 proof tests. The external
//! reference cannot choose its own cases, model identity, or error limits.

use core_llm::{
    glimmer, sha256_bytes_hex, sha256_file_hex, Constraint, Content, ImageRef, JsonSchema, Message,
    Role, TextLlmRequest, ToolCall, ToolSpec, VideoRef,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

/// Folder that makes a proof keep every observed matrix. A limit miss then
/// waits for `require_limits`, so one bad case does not hide the later ones.
const ROWS_DIR: &str = "GLIMMER_BF16_ROWS_DIR";
static KEPT: Mutex<Kept> = Mutex::new(Kept::new());

/// The matrices this process wrote and their deferred limit misses.
struct Kept {
    written: Vec<PathBuf>,
    misses: Vec<String>,
}

impl Kept {
    const fn new() -> Self {
        Self {
            written: Vec::new(),
            misses: Vec::new(),
        }
    }
}

type Result<T> = std::result::Result<T, String>;

fn require(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(message())
    }
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse(bytes: &[u8]) -> Result<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("reference UTF-8: {e}"))?;
    serde_json::from_str(text).map_err(|e| format!("reference JSON: {e}"))
}

fn string<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    value[field]
        .as_str()
        .ok_or_else(|| format!("missing string {field}"))
}

fn array<'a>(value: &'a Value, field: &str) -> Result<&'a [Value]> {
    value[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("missing array {field}"))
}

fn basename(name: &str) -> Result<&str> {
    let mut components = Path::new(name).components();
    require(
        matches!(components.next(), Some(Component::Normal(part)) if part == name)
            && components.next().is_none()
            && !name.contains(['\\', ':']),
        || format!("invalid reference filename {name:?}"),
    )?;
    Ok(name)
}

fn sha256_is_valid(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn check_bytes(bytes: &[u8], expected: &str, label: &str) -> Result<()> {
    require(sha256_bytes_hex(bytes) == expected, || {
        format!("{label}: SHA-256 mismatch")
    })
}

/// Fail with every limit miss that `ROWS_DIR` deferred.
pub fn require_limits() -> Result<()> {
    let misses = std::mem::take(&mut KEPT.lock().map_err(|e| e.to_string())?.misses);
    require(misses.is_empty(), || misses.join("\n"))
}

pub struct Reference {
    pub cases: Vec<Case>,
}

impl Reference {
    /// `root` is the external directory containing manifest.json and the f32le
    /// blobs. `model` is the exact snapshot used for the native test (for the
    /// tiny case it is the same directory as `root`).
    pub fn load(root: &Path, model: &Path) -> Result<Self> {
        let manifest_bytes = read(&root.join("manifest.json"))?;
        let manifest = parse(&manifest_bytes)?;
        require(manifest["schema"] == "glimmer-reference-v1", || {
            "wrong reference schema".into()
        })?;
        let tiny = manifest["model"]["repo"] == "synthetic";
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer");
        let geometry_bytes = read(&testdata.join("geometry.json"))?;
        let inputs_bytes = read(&testdata.join(if tiny {
            "reference_tiny_inputs.json"
        } else {
            "reference_inputs.json"
        }))?;
        let geometry = parse(&geometry_bytes)?;
        let sources = &manifest["sources"];
        let expected_sources = json!({
            "geometry_sha256": sha256_bytes_hex(&geometry_bytes),
            "inputs_sha256": sha256_bytes_hex(&inputs_bytes),
            "vllm": geometry["vllm"],
            "sglang": geometry["sglang"],
            "template_sha256": glimmer::TEMPLATE_SHA256,
            "tokenizer_sha256": glimmer::TOKENIZER_SHA256,
        });
        require(sources == &expected_sources, || {
            "wrong reference source identity".into()
        })?;
        let calibration = json!({"method":"fp32-vs-bf16", "max_abs_factor":2, "rmse_factor":2, "cosine_distance_factor":4});
        require(manifest["calibration"] == calibration, || {
            "missing or wrong reference calibration".into()
        })?;
        let conditions = &manifest["conditions"];
        let source_sha = string(conditions, "source_sha")?;
        require(
            conditions["dtype"] == "bfloat16"
                && conditions["device"] == "cuda:0"
                && string(conditions, "device_uuid")?.starts_with("GPU-")
                && conditions["torch"] == "2.11.0+cu130"
                && conditions["tf32"] == false
                && conditions["query_tile"] == 128
                && conditions["teacher_forced"] == true
                && source_sha.len() == 40
                && source_sha.bytes().all(|b| b.is_ascii_hexdigit()),
            || "invalid independent reference execution conditions".into(),
        )?;
        let script = testdata.join("../../../../scripts/ci/glimmer_reference_model.py");
        require(
            conditions["reference_script_sha256"]
                == sha256_file_hex(&script).map_err(|e| e.to_string())?,
            || "wrong independent reference script identity".into(),
        )?;
        let receipt_root = if tiny {
            root.parent().ok_or("missing reference receipt root")?
        } else {
            root
        };
        let receipt_sha =
            validate_receipt(receipt_root, &manifest_bytes, conditions, tiny, &testdata)?;
        let expected_inputs = parse(&inputs_bytes)?;
        let entries = array(&manifest, "cases")?;
        let expected_entries = expected_inputs.as_array().ok_or("bad frozen inputs")?;
        require(
            entries.len() == expected_entries.len() && !entries.is_empty(),
            || "wrong reference case count".into(),
        )?;
        let (vocab, hidden) = if tiny {
            (256, 96)
        } else {
            (glimmer::VOCAB_SIZE, glimmer::HIDDEN_SIZE)
        };
        let mut cases = Vec::with_capacity(entries.len());
        for (entry, frozen) in entries.iter().zip(expected_entries) {
            for (key, expected) in frozen.as_object().ok_or("bad frozen case")? {
                require(entry.get(key) == Some(expected), || {
                    format!("{}: wrong {key}", frozen["name"])
                })?;
            }
            let name = string(frozen, "name")?;
            cases.push(
                Case::load(root, entry, vocab, hidden, tiny).map_err(|e| format!("{name}: {e}"))?,
            );
        }
        // v1 stays the default. Both variables are needed to select v2.
        let _limit_files = match (
            std::env::var_os("GLIMMER_LIMITS_V2_DIR"),
            std::env::var("GLIMMER_LIMITS_V2_RECEIPT_SHA256").ok(),
        ) {
            (None, None) => vec![],
            (Some(limits), Some(sha)) => load_limits_v2(
                Path::new(&limits),
                &sha,
                &receipt_sha,
                root,
                entries,
                &mut cases,
                tiny,
            )?,
            _ => return Err("v2 limits need their directory and their receipt SHA-256".into()),
        };
        validate_model(model, &manifest["model"], tiny, &testdata)?;
        #[cfg(feature = "model-inference-proof")]
        record_reference_inputs(
            root,
            receipt_root,
            &manifest_bytes,
            &receipt_sha,
            entries,
            _limit_files,
        );
        Ok(Self { cases })
    }

    pub fn case(&self, name: &str) -> Result<&Case> {
        self.cases
            .iter()
            .find(|case| case.name == name)
            .ok_or_else(|| format!("missing reference case {name}"))
    }
}

/// Replace the one-pair limits of every loaded matrix by the limits of the
/// eight published reference variants. The artifact was accepted by the
/// producer; the caller names its receipt and the raw rows are recomputed here.
fn load_limits_v2(
    limits: &Path,
    expected_receipt: &str,
    reference_receipt: &str,
    root: &Path,
    entries: &[Value],
    cases: &mut [Case],
    tiny: bool,
) -> Result<Vec<(std::path::PathBuf, String)>> {
    let bytes = read(&limits.join("receipt.json"))?;
    check_bytes(&bytes, expected_receipt, "v2 limits receipt")?;
    let receipt = parse(&bytes)?;
    require(
        receipt["schema"] == "glimmer-reference-variants-v2"
            && receipt["accepted"] == true
            && receipt["plan"]["request"]["kind"] == "bf16"
            && receipt["references"] == json!({"bf16": reference_receipt}),
        || "v2 limits are unaccepted or bind another reference".into(),
    )?;
    let files = &receipt["files"];
    let mut used = vec![(limits.join("receipt.json"), expected_receipt.to_owned())];
    for (case, entry) in cases.iter_mut().zip(entries) {
        let name = case.name.clone();
        for (key, rows) in [
            ("logits", Some(&mut case.logits)),
            ("projection", case.projection.as_mut()),
        ] {
            let Some(rows) = rows else { continue };
            let shadow = read_rows(root, &entry[key]["fp32"], rows.shape)?;
            let primary = rows.calibrated;
            let mut worst = primary;
            for seed in 1..=8 {
                let prefix = if tiny { "tiny." } else { "" };
                let file = format!("v{seed}.{prefix}{name}.{key}.f32le");
                let sha = string(files, &file)?;
                let variant = read_rows(limits, &json!({"file": file, "sha256": sha}), rows.shape)?;
                let errors = max_row_errors(&variant, &shadow, rows.shape[1])?;
                worst = std::array::from_fn(|index| worst[index].max(errors[index]));
                used.push((limits.join(&file), sha.to_owned()));
            }
            rows.limits_v2 = Some(combine_limits(primary, worst));
        }
    }
    Ok(used)
}

/// Primary error plus the worst reference error. Cosine distances add as
/// chord lengths. Equal errors give the v1 factors 2, 2 and 4.
fn combine_limits(primary: [f64; 3], worst: [f64; 3]) -> [f64; 3] {
    [
        primary[0] + worst[0],
        primary[1] + worst[1],
        primary[2] + worst[2] + 2. * (primary[2] * worst[2]).sqrt(),
    ]
}

fn validate_receipt(
    root: &Path,
    manifest: &[u8],
    conditions: &Value,
    tiny: bool,
    testdata: &Path,
) -> Result<String> {
    let receipt_bytes = read(&root.join("receipt.json"))?;
    let receipt = parse(&receipt_bytes)?;
    let manifest_key = if tiny {
        "tiny_manifest_sha256"
    } else {
        "manifest_sha256"
    };
    let uuid = &conditions["device_uuid"];
    let device = &receipt["device"];
    let policy = &receipt["policy"];
    let claim = &receipt["supervision"]["device_claim"];
    let process = &receipt["supervision"]["process"];
    let peak = device["peak_reserved_bytes"]
        .as_u64()
        .ok_or("missing peak GPU bytes")?;
    let cap = policy["childGpuCapBytes"]
        .as_u64()
        .ok_or("missing GPU cap")?;
    let allocated = device["peak_allocated_bytes"]
        .as_u64()
        .ok_or("missing peak allocation")?;
    let resident = device["real"]["allocated_after_load_bytes"]
        .as_u64()
        .ok_or("missing resident allocation")?;
    let live = device["real"]["live_tensor_bytes"]
        .as_u64()
        .ok_or("missing live tensor bytes")?;
    let reference_files = &receipt["reference_files"];
    let checkout = testdata.join("../../../..");
    for name in [
        "scripts/ci/glimmer_reference_model.py",
        "scripts/ci/glimmer_reference.py",
        "crates/contracts/core-llm/src/glimmer/bf16.json",
        "crates/contracts/core-llm/src/glimmer/chat_template.jinja",
        "crates/llm/testdata/glimmer/geometry.json",
        "crates/llm/testdata/glimmer/reference_inputs.json",
        "crates/llm/testdata/glimmer/reference_tiny_inputs.json",
        "crates/llm/testdata/glimmer/geometry_image_patches.bin",
        "crates/llm/testdata/glimmer/geometry_video_patches.bin",
    ] {
        let hash = sha256_file_hex(&checkout.join(name)).map_err(|e| e.to_string())?;
        require(reference_files[name] == hash, || {
            format!("{name}: wrong reference provenance")
        })?;
    }
    require(
        receipt[manifest_key] == sha256_bytes_hex(manifest)
            && receipt["source_sha"] == conditions["source_sha"]
            && receipt["run_id"].as_u64().is_some_and(|n| n > 0)
            && receipt["run_attempt"].as_u64().is_some_and(|n| n > 0)
            && *uuid == "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0"
            && policy["backend"] == "windows-cuda"
            && policy["cudaDeviceUuid"] == *uuid
            && cap == 80 * 1024 * 1024 * 1024
            && device["uuid"] == *uuid
            && device["ordinal"] == 0
            && device["visible"] == 1
            && device["tiny"]["passes"] == 8
            && device["real"]["passes"] == 14
            && device["tiny"]["tensor_count"] == 124
            && device["real"]["tensor_count"] == 1436
            && claim["device_uuid"] == *uuid
            && claim["physical_index"] == 0
            && claim["lease_released"] == true
            && claim["post_execution_verified"] == true
            && process["returncode"] == 0
            && process["owned_completion"]["root_returncode"] == 0
            && process["owned_completion"]["root_pid"] == process["pid"]
            && claim["owned_execution_completion"] == process["owned_completion"]
            && live == 59_553_253_376
            && live <= resident
            && resident <= allocated
            && allocated <= peak
            && peak <= cap,
        || "reference execution receipt does not bind a successful complete run".into(),
    )?;
    Ok(sha256_bytes_hex(&receipt_bytes))
}

#[cfg(feature = "model-inference-proof")]
fn record_reference_inputs(
    root: &Path,
    receipt_root: &Path,
    manifest: &[u8],
    receipt_sha: &str,
    entries: &[Value],
    limit_files: Vec<(std::path::PathBuf, String)>,
) {
    use core_llm::model_input_proof::{
        record_inputs, sha256_from_hex, InputIdentity, InputRole, SourceOrigin,
    };

    // The validated digest for each row came from the buffer that read_rows
    // decoded. The collection also binds the exact consumed manifest/receipt.
    let mut files = vec![
        (receipt_root.join("receipt.json"), receipt_sha.to_owned()),
        (root.join("manifest.json"), sha256_bytes_hex(manifest)),
    ];
    files.extend(limit_files);
    for case in entries {
        for matrix in ["logits", "projection"] {
            if let Some(rows) = case.get(matrix) {
                for blob in [rows, &rows["fp32"]] {
                    files.push((
                        root.join(blob["file"].as_str().unwrap()),
                        blob["sha256"].as_str().unwrap().to_owned(),
                    ));
                }
            }
        }
    }
    let inputs: Vec<_> = files
        .iter()
        .map(|(path, sha)| {
            InputIdentity::same_read_buffer(
                Some(path),
                sha256_from_hex(sha).expect("validated reference digest"),
            )
            .with_source_origin(SourceOrigin::ExternalSelected)
        })
        .collect();
    record_inputs(
        "llm::test-support::glimmer_reference::Reference::load/reference",
        InputRole::Reference,
        &inputs,
    );
}

fn validate_model(model: &Path, identity: &Value, tiny: bool, testdata: &Path) -> Result<()> {
    let hashes = identity["sha256"]
        .as_object()
        .ok_or("missing model hashes")?;
    if tiny {
        require(
            hashes.len() == 2
                && hashes.contains_key("config.json")
                && hashes.contains_key("model.safetensors")
                && identity["revision"] == hashes["config.json"],
            || "wrong tiny checkpoint identity".into(),
        )?;
        let config = parse(&read(&model.join("config.json"))?)?;
        let t = &config["text_config"];
        let v = &config["vision_config"];
        require(
            t["vocab_size"] == 256
                && t["hidden_size"] == 96
                && t["intermediate_size"] == 192
                && t["head_dim"] == 16
                && t["num_hidden_layers"] == 4
                && t["num_attention_heads"] == 4
                && t["num_key_value_heads"] == 2
                && t["sliding_window"] == glimmer::SLIDING_WINDOW
                && t["max_position_embeddings"] == glimmer::MAX_POSITION_EMBEDDINGS
                && v["hidden_size"] == 32
                && v["intermediate_size"] == 64
                && v["num_attention_heads"] == 2
                && v["num_hidden_layers"] == 4
                && config["projector_hidden_size"] == 48
                && config["image_token_id"] == 254
                && config["video_token_id"] == 255,
            || "wrong tiny checkpoint config".into(),
        )?;
    } else {
        // The release manifest pins the publisher's complete checkpoint bytes.
        let official = parse(&read(
            &testdata.join("../../../../release/glimmer-official-manifest.json"),
        )?)?;
        let build = array(&official, "builds")?
            .iter()
            .find(|build| build["build"] == "bf16")
            .ok_or("official BF16 build missing")?;
        require(
            identity["repo"] == build["repository"]
                && identity["revision"] == build["revision"]
                && identity["repo"] == "meta-models/Muse-Glimmer-1.5-30B"
                && identity["revision"] == glimmer::Tier::Bf16.revision(),
            || "wrong BF16 checkpoint identity".into(),
        )?;
        let files = array(build, "files")?;
        require(hashes.len() == files.len(), || {
            "incomplete model hash set".into()
        })?;
        for file in files {
            let name = basename(string(file, "path")?)?;
            require(hashes.get(name) == Some(&file["sha256"]), || {
                format!("{name}: unpinned model hash")
            })?;
            require(
                fs::metadata(model.join(name))
                    .map_err(|e| format!("{name}: {e}"))?
                    .len()
                    == file["size"].as_u64().ok_or("missing model size")?,
                || format!("{name}: wrong model file size"),
            )?;
        }
        // The reference uses the original tokenizer and template even though
        // the runtime loads the latter from its pinned in-tree copy.
        let tokenizer =
            sha256_file_hex(&model.join("tokenizer.json")).map_err(|e| e.to_string())?;
        require(tokenizer == glimmer::TOKENIZER_SHA256, || {
            "wrong BF16 tokenizer".into()
        })?;
    }
    for (name, expected) in hashes {
        let hash = expected
            .as_str()
            .filter(|s| sha256_is_valid(s))
            .ok_or("invalid model SHA-256")?;
        let path = model.join(basename(name)?);
        let actual = sha256_file_hex(&path).map_err(|e| e.to_string())?;
        require(actual == hash, || {
            format!("{}: model SHA-256 mismatch", path.display())
        })?;
    }
    Ok(())
}

pub struct Media {
    pub kind: String,
    pub token_ranges: Vec<[usize; 2]>,
    height: u32,
    width: u32,
    seeds: Vec<u32>,
    rgb_hashes: Vec<String>,
    timestamps: Vec<f32>,
}

impl Media {
    /// Same deterministic RGB8 input as geometry_generate.py; hashes are of
    /// the original, unresized source frames.
    pub fn content(&self) -> Result<Content> {
        let mut frames = Vec::with_capacity(self.seeds.len());
        for (seed, hash) in self.seeds.iter().zip(&self.rgb_hashes) {
            let pixels = (0..self.height)
                .flat_map(|y| {
                    (0..self.width).flat_map(move |x| {
                        (0..3).map(move |c| {
                            ((17 * y
                                + 13 * x
                                + 31 * c
                                + 53 * seed
                                + (y / 3 % 2) * 103
                                + (x / 7 % 2) * 67)
                                % 256) as u8
                        })
                    })
                })
                .collect::<Vec<_>>();
            check_bytes(&pixels, hash, "source RGB")?;
            frames.push(ImageRef::new(self.width, self.height, pixels)?);
        }
        match self.kind.as_str() {
            "image" if frames.len() == 1 => Ok(Content::Image(frames.remove(0))),
            "video" => Ok(Content::Video(VideoRef::new(
                frames,
                self.timestamps.clone(),
            )?)),
            _ => Err(format!(
                "invalid reference media kind or frame count: {}",
                self.kind
            )),
        }
    }
}

pub struct Case {
    pub name: String,
    pub input_ids: Vec<u32>,
    pub position_ids: Vec<u32>,
    pub forced_ids: Vec<u32>,
    pub current_date: String,
    pub media: Vec<Media>,
    inputs: Value,
    tiny: bool,
    logits: Rows,
    projection: Option<Rows>,
    top_ids: Vec<u32>,
    margins: Vec<f64>,
}

impl Case {
    /// A frozen case with its inputs but without reference rows, for a check that needs none.
    #[allow(dead_code)]
    pub fn inputs_only(entry: &Value) -> Result<Self> {
        let (vocab, hidden) = (glimmer::VOCAB_SIZE, glimmer::HIDDEN_SIZE);
        Self::read(None, entry, vocab, hidden, false)
    }

    pub(super) fn load(
        root: &Path,
        entry: &Value,
        vocab: usize,
        hidden: usize,
        tiny: bool,
    ) -> Result<Self> {
        Self::read(Some(root), entry, vocab, hidden, tiny)
    }

    fn read(
        root: Option<&Path>,
        entry: &Value,
        vocab: usize,
        hidden: usize,
        tiny: bool,
    ) -> Result<Self> {
        let input_ids: Vec<u32> =
            serde_json::from_value(entry["input_ids"].clone()).map_err(|e| e.to_string())?;
        let forced_ids: Vec<u32> =
            serde_json::from_value(entry["forced_ids"].clone()).map_err(|e| e.to_string())?;
        let position_ids: Vec<u32> =
            serde_json::from_value(entry["position_ids"].clone()).map_err(|e| e.to_string())?;
        require(
            !input_ids.is_empty()
                && !forced_ids.is_empty()
                && input_ids
                    .iter()
                    .chain(&forced_ids)
                    .all(|&id| (id as usize) < vocab)
                && position_ids.len() == input_ids.len() + forced_ids.len()
                && position_ids
                    .iter()
                    .copied()
                    .eq(0..position_ids.len() as u32)
                && position_ids.len() <= glimmer::MAX_POSITION_EMBEDDINGS,
            || "invalid input/position IDs".into(),
        )?;
        let current_date = string(entry, "current_date")?.to_owned();
        let mut media = Vec::new();
        let mut media_tokens = 0;
        let mut end = 0;
        for item in array(entry, "media")? {
            let kind = string(item, "kind")?.to_owned();
            let placeholder = match (tiny, kind.as_str()) {
                (true, "image") => 254,
                (true, "video") => 255,
                (false, "image") => glimmer::IMAGE_TOKEN_ID,
                (false, "video") => glimmer::VIDEO_TOKEN_ID,
                _ => return Err(format!("unknown media kind {kind}")),
            };
            let [height, width]: [u32; 2] =
                serde_json::from_value(item["input_hw"].clone()).map_err(|e| e.to_string())?;
            let token_ranges: Vec<[usize; 2]> =
                serde_json::from_value(item["token_ranges"].clone()).map_err(|e| e.to_string())?;
            require(!token_ranges.is_empty(), || "missing media ranges".into())?;
            for &[first, last] in &token_ranges {
                require(
                    first >= end
                        && last > first
                        && last <= input_ids.len()
                        && input_ids[first..last].iter().all(|&id| id == placeholder),
                    || "invalid media ranges".into(),
                )?;
                end = last;
                media_tokens += last - first;
            }
            let seeds: Vec<u32> =
                serde_json::from_value(item["source_seeds"].clone()).map_err(|e| e.to_string())?;
            let rgb_hashes: Vec<String> = serde_json::from_value(item["source_rgb_sha256"].clone())
                .map_err(|e| e.to_string())?;
            let timestamps = if kind == "video" {
                serde_json::from_value(item["timestamps_seconds"].clone())
                    .map_err(|e| e.to_string())?
            } else {
                vec![]
            };
            require(!seeds.is_empty() && seeds.len() == rgb_hashes.len(), || {
                "wrong source frame count".into()
            })?;
            let item = Media {
                kind,
                token_ranges,
                height,
                width,
                seeds,
                rgb_hashes,
                timestamps,
            };
            item.content()?;
            media.push(item);
        }
        let name = string(entry, "name")?;
        let Some(root) = root else {
            return Ok(Self {
                name: name.into(),
                input_ids,
                position_ids,
                forced_ids,
                current_date,
                media,
                inputs: entry["inputs"].clone(),
                tiny,
                logits: Rows {
                    shape: [0, vocab],
                    values: Vec::new(),
                    calibrated: [0.; 3],
                    limits: [0.; 3],
                    limits_v2: None,
                },
                projection: None,
                top_ids: Vec::new(),
                margins: Vec::new(),
            });
        };
        let logits = Rows::load_named(
            root,
            &entry["logits"],
            [1 + forced_ids.len(), vocab],
            &format!("{name}.logits"),
        )?;
        let projection = if media_tokens == 0 {
            require(entry.get("projection").is_none(), || {
                "unexpected text projection".into()
            })?;
            None
        } else {
            Some(Rows::load_named(
                root,
                &entry["projection"],
                [media_tokens, hidden],
                &format!("{name}.projection"),
            )?)
        };
        let top_ids: Vec<u32> =
            serde_json::from_value(entry["top_ids"].clone()).map_err(|e| e.to_string())?;
        let margins: Vec<f64> =
            serde_json::from_value(entry["margins"].clone()).map_err(|e| e.to_string())?;
        require(
            top_ids.len() == logits.shape[0] && margins.len() == logits.shape[0],
            || "missing row top IDs or margins".into(),
        )?;
        for (row, (&id, &margin)) in logits
            .values
            .chunks_exact(vocab)
            .zip(top_ids.iter().zip(&margins))
        {
            let (expected_id, expected_margin) = top_one_and_margin(row);
            require(id == expected_id && close(margin, expected_margin), || {
                "wrong reference top ID or margin".into()
            })?;
        }
        Ok(Self {
            name: string(entry, "name")?.into(),
            input_ids,
            position_ids,
            forced_ids,
            current_date,
            media,
            inputs: entry["inputs"].clone(),
            tiny,
            logits,
            projection,
            top_ids,
            margins,
        })
    }

    /// Rebuild the actual typed request. The tiny fixture has no tokenizer and
    /// its proof drives raw token IDs directly. The real proof should construct
    /// Chat under the frozen template clock before applying this request.
    pub fn request(&self) -> Result<TextLlmRequest> {
        require(
            !self.inputs.is_null()
                && self.inputs["current_date"] == self.current_date
                && self.inputs["add_generation_prompt"] == true,
            || "missing real request inputs".into(),
        )?;
        let mut messages = Vec::new();
        let mut media = self.media.iter();
        for raw in array(&self.inputs, "messages")? {
            let role = match string(raw, "role")? {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                "system" => Role::System,
                "developer" => Role::Developer,
                other => return Err(format!("unsupported reference role {other}")),
            };
            let content = if let Some(text) = raw["content"].as_str() {
                vec![Content::text(text)]
            } else {
                let mut blocks = Vec::new();
                for part in array(raw, "content")? {
                    match string(part, "type")? {
                        "text" => blocks.push(Content::text(string(part, "text")?)),
                        kind @ ("image" | "video") => {
                            let item = media.next().ok_or("missing reference media")?;
                            require(item.kind == kind, || "wrong media order".into())?;
                            blocks.push(item.content()?);
                        }
                        kind => return Err(format!("unsupported reference block {kind}")),
                    }
                }
                blocks
            };
            let mut message = Message {
                role,
                content,
                thinking: None,
                tool_calls: Vec::new(),
            };
            if let Some(calls) = raw["tool_calls"].as_array() {
                for call in calls {
                    let function = &call["function"];
                    message.tool_calls.push(ToolCall::new(
                        string(function, "name")?,
                        function["arguments"]
                            .as_object()
                            .ok_or("missing arguments")?
                            .clone(),
                    ));
                }
            }
            messages.push(message);
        }
        require(media.next().is_none(), || "unused reference media".into())?;
        let mut request = TextLlmRequest::new(messages, self.forced_ids.len() as u32);
        request.reasoning_effort = Some(
            string(&self.inputs, "reasoning_effort")?
                .parse()
                .map_err(|e: core_llm::Error| e.to_string())?,
        );
        if let Some(tools) = self.inputs["tools"].as_array() {
            for tool in tools {
                let function = &tool["function"];
                request.tools.push(ToolSpec::new(
                    string(function, "name")?,
                    string(function, "description")?,
                    function["parameters"].clone(),
                ));
            }
        }
        if let Some(format) = self.inputs.get("response_format") {
            require(format["type"] == "json_schema", || {
                "unexpected response constraint".into()
            })?;
            request.constraint = Some(Constraint::JsonSchema(
                JsonSchema::compile(&format["json_schema"]["schema"]).map_err(|e| e.to_string())?,
            ));
        }
        Ok(request)
    }

    pub fn verify_inputs(
        &self,
        input_ids: &[u32],
        position_ids: &[u32],
        media_token_ranges: &[[usize; 2]],
    ) -> Result<()> {
        let expected_ranges: Vec<_> = self
            .media
            .iter()
            .flat_map(|m| m.token_ranges.iter().copied())
            .collect();
        require(
            input_ids == self.input_ids
                && position_ids == self.position_ids
                && media_token_ranges == expected_ranges,
            || {
                format!(
                    "{}: prompt, positions or media ranges differ from reference",
                    self.name
                )
            },
        )
    }

    pub fn verify_logits(&self, observed: &[f32]) -> Result<()> {
        let result = self
            .logits
            .decide(|limits| self.verify_logits_with(observed, limits));
        self.finish("logits", observed, result)
    }

    fn finish(&self, key: &str, observed: &[f32], result: Result<()>) -> Result<()> {
        match std::env::var_os(ROWS_DIR) {
            Some(root) => self.keep_rows(Path::new(&root), key, observed, result, &KEPT),
            None => result,
        }
    }

    fn keep_rows(
        &self,
        root: &Path,
        key: &str,
        observed: &[f32],
        result: Result<()>,
        kept: &Mutex<Kept>,
    ) -> Result<()> {
        let prefix = if self.tiny { "tiny." } else { "" };
        let path = root.join(format!("{prefix}{}.{key}.native.f32le", self.name));
        let bytes: Vec<_> = observed.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut kept = kept.lock().map_err(|e| e.to_string())?;
        if kept.written.contains(&path) {
            // The serving checks grade the projection again. Identical rows add
            // nothing to the kept ones; different rows must pass on their own.
            return if read(&path)? == bytes {
                Ok(())
            } else {
                result
            };
        }
        // A leftover matrix of another run would hide this one and its miss.
        require(!path.exists(), || {
            format!(
                "{}: left over from another run; {ROWS_DIR} must name an empty folder",
                path.display()
            )
        })?;
        fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        kept.written.push(path);
        if let Err(miss) = result {
            println!("deferred limit miss: {prefix}{miss}");
            kept.misses.push(prefix.to_owned() + &miss);
        }
        Ok(())
    }

    fn verify_logits_with(&self, observed: &[f32], limits: [f64; 3]) -> Result<()> {
        let errors = self
            .logits
            .verify(observed, limits)
            .map_err(|e| format!("{} logits: {e}", self.name))?;
        let mut stable_top_ids = 0;
        for (index, (row, (&id, &margin))) in observed
            .chunks_exact(self.logits.shape[1])
            .zip(self.top_ids.iter().zip(&self.margins))
            .enumerate()
        {
            if margin > 2.0 * limits[0] {
                stable_top_ids += 1;
                require(top_one_and_margin(row).0 == id, || {
                    format!(
                        "{} logits row {index}: changed top-1 despite reference margin {margin}",
                        self.name
                    )
                })?;
            }
        }
        println!("{} logits: {} rows, errors {:?}, limits {:?} (max_abs, rmse, cosine_distance), stable top-1 {stable_top_ids}", self.name, self.logits.shape[0], errors, limits);
        Ok(())
    }

    pub fn verify_projection(&self, observed: &[f32]) -> Result<()> {
        match &self.projection {
            Some(projection) => {
                let result = projection.decide(|limits| {
                    let errors = projection
                        .verify(observed, limits)
                        .map_err(|e| format!("{} projection: {e}", self.name))?;
                    println!("{} projection: {} rows, errors {:?}, limits {:?} (max_abs, rmse, cosine_distance)", self.name, projection.shape[0], errors, limits);
                    Ok(())
                });
                self.finish("projection", observed, result)
            }
            None => require(observed.is_empty(), || {
                format!("{}: unexpected projection", self.name)
            }),
        }
    }
}

struct Rows {
    shape: [usize; 2],
    values: Vec<f32>,
    // Maximum per-row absolute error, RMSE and cosine distance.
    calibrated: [f64; 3],
    limits: [f64; 3],
    limits_v2: Option<[f64; 3]>,
}

fn read_rows(root: &Path, blob: &Value, shape: [usize; 2]) -> Result<Vec<f32>> {
    let filename = basename(string(blob, "file")?)?;
    let bytes = read(&root.join(filename))?;
    let count = shape[0]
        .checked_mul(shape[1])
        .and_then(|n| n.checked_mul(4))
        .ok_or("row size overflow")?;
    require(bytes.len() == count, || {
        format!("{filename}: wrong byte count, expected {count}")
    })?;
    check_bytes(&bytes, string(blob, "sha256")?, filename)?;
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    require(values.iter().all(|v| v.is_finite()), || {
        format!("{filename}: nonfinite reference value")
    })?;
    Ok(values)
}

// The reference uses NumPy's pairwise reductions. Sequential f64 addition
// over 202,048 logits can accumulate enough rounding error to reject a valid
// calibration receipt, especially after subtracting the cosine from one.
#[derive(Default)]
struct CompensatedSum {
    total: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, term: f64) {
        let next = self.total + term;
        self.correction += if self.total.abs() >= term.abs() {
            (self.total - next) + term
        } else {
            (term - next) + self.total
        };
        self.total = next;
    }

    fn value(self) -> f64 {
        self.total + self.correction
    }
}

fn row_errors(expected: &[f32], observed: &[f32]) -> Result<[f64; 3]> {
    let mut maximum = 0.0f64;
    let mut squared = CompensatedSum::default();
    let mut norm_expected = CompensatedSum::default();
    let mut norm_observed = CompensatedSum::default();
    let mut dot = CompensatedSum::default();
    for (&a, &b) in expected.iter().zip(observed) {
        let (a, b) = (f64::from(a), f64::from(b));
        require(a.is_finite() && b.is_finite(), || {
            "nonfinite row value".into()
        })?;
        maximum = maximum.max((a - b).abs());
        squared.add((a - b) * (a - b));
        norm_expected.add(a * a);
        norm_observed.add(b * b);
        dot.add(a * b);
    }
    let norm_expected = norm_expected.value();
    let norm_observed = norm_observed.value();
    require(
        !expected.is_empty()
            && expected.len() == observed.len()
            && norm_expected > 0.
            && norm_observed > 0.,
        || "invalid row shape or zero norm".into(),
    )?;
    let rmse = (squared.value() / expected.len() as f64).sqrt();
    let cosine = (1.0 - dot.value() / (norm_expected * norm_observed).sqrt()).clamp(0., 2.);
    Ok([maximum, rmse, cosine])
}

fn max_row_errors(expected: &[f32], observed: &[f32], width: usize) -> Result<[f64; 3]> {
    let mut maxima = [0.0f64; 3];
    for (expected, observed) in expected
        .chunks_exact(width)
        .zip(observed.chunks_exact(width))
    {
        for (maximum, error) in maxima.iter_mut().zip(row_errors(expected, observed)?) {
            *maximum = maximum.max(error);
        }
    }
    Ok(maxima)
}

fn close(actual: f64, expected: f64) -> bool {
    actual.is_finite()
        && actual >= 0.0
        && (actual - expected).abs() <= 1e-12 * expected.abs().max(1.)
}

impl Rows {
    fn load_named(root: &Path, entry: &Value, shape: [usize; 2], stem: &str) -> Result<Self> {
        require(
            entry["file"] == format!("{stem}.bf16.f32le")
                && entry["fp32"]["file"] == format!("{stem}.fp32.f32le"),
            || format!("{stem}: wrong reference artifact identity"),
        )?;
        Self::load(root, entry, shape)
    }

    fn load(root: &Path, entry: &Value, shape: [usize; 2]) -> Result<Self> {
        require(
            entry["shape"] == json!(shape)
                && entry["dtype"] == "f32le"
                && shape.iter().all(|&n| n > 0),
            || format!("wrong reference tensor shape/dtype, expected {shape:?} f32le"),
        )?;
        let values = read_rows(root, entry, shape)?;
        let fp32 = read_rows(root, &entry["fp32"], shape)?;
        let calibrated = max_row_errors(&values, &fp32, shape[1])?;
        // The reference derives the allowances from an independent FP32/BF16
        // pair: twice the errors for L-infinity and RMSE by triangle inequality,
        // four times cosine distance (half the squared normalized chord length).
        let calculated = [calibrated[0] * 2., calibrated[1] * 2., calibrated[2] * 4.];
        let mut limits = [0.0; 3];
        for (index, field) in ["max_abs", "rmse", "cosine_distance"].iter().enumerate() {
            let reported = entry["limits"][field]
                .as_f64()
                .ok_or_else(|| format!("missing calibrated {field}"))?;
            require(close(reported, calculated[index]), || {
                format!(
                    "wrong calibrated {field}: receipt {reported}, measured {}",
                    calculated[index]
                )
            })?;
            // Do not use an inflated reported tolerance for native verification.
            limits[index] = calculated[index];
        }
        Ok(Self {
            shape,
            values,
            calibrated,
            limits,
            limits_v2: None,
        })
    }

    /// Report the v1 outcome, then let explicit v2 limits decide when loaded.
    fn decide(&self, grade: impl Fn([f64; 3]) -> Result<()>) -> Result<()> {
        let v1 = grade(self.limits);
        let Some(limits) = self.limits_v2 else {
            return v1;
        };
        let v2 = grade(limits);
        println!("reference limits: v1 {v1:?}, v2 {v2:?}");
        v2
    }

    fn verify(&self, observed: &[f32], limits: [f64; 3]) -> Result<[f64; 3]> {
        require(observed.len() == self.values.len(), || {
            format!("wrong observed row count/width, expected {:?}", self.shape)
        })?;
        let labels = ["max abs", "RMSE", "cosine distance"];
        let mut maxima = [0.0f64; 3];
        for (index, (expected, observed)) in self
            .values
            .chunks_exact(self.shape[1])
            .zip(observed.chunks_exact(self.shape[1]))
            .enumerate()
        {
            let errors = row_errors(expected, observed)?;
            for (maximum, error) in maxima.iter_mut().zip(errors) {
                *maximum = maximum.max(error);
            }
            for ((error, limit), label) in errors.iter().zip(limits).zip(labels) {
                require(*error <= limit, || {
                    format!("row {index} {label}: {error} exceeds calibrated limit {limit}")
                })?;
            }
        }
        Ok(maxima)
    }
}

fn top_one_and_margin(row: &[f32]) -> (u32, f64) {
    let mut top = (0, f32::NEG_INFINITY);
    let mut runner_up = f32::NEG_INFINITY;
    for (id, &value) in row.iter().enumerate() {
        if value > top.1 {
            runner_up = top.1;
            top = (id as u32, value);
        } else if value > runner_up {
            runner_up = value;
        }
    }
    (top.0, f64::from(top.1) - f64::from(runner_up))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(root: &Path, name: &str, values: &[f32]) -> Value {
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        fs::write(root.join(name), &bytes).unwrap();
        json!({"file":name,"sha256":sha256_bytes_hex(&bytes)})
    }

    #[test]
    fn reference_rows_verify_calibration_shape_hash_and_finiteness() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let bf16 = [1., 2., 3., -2., 3., 4.];
        let fp32 = [0.9, 2., 3., -2., 3., 4.];
        let mut entry = blob(root, "row.f32le", &bf16);
        entry["fp32"] = blob(root, "row-fp32.f32le", &fp32);
        entry["shape"] = json!([2, 3]);
        entry["dtype"] = json!("f32le");
        let errors = row_errors(&bf16[..3], &fp32[..3]).unwrap();
        entry["limits"] =
            json!({"max_abs":errors[0]*2.,"rmse":errors[1]*2.,"cosine_distance":errors[2]*4.});
        let rows = Rows::load(root, &entry, [2, 3]).unwrap();
        assert!(rows.verify(&bf16, rows.limits).is_ok());
        assert!(rows
            .verify(&[1.3, 2., 3., -2., 3., 4.], rows.limits)
            .is_err());
        assert!(rows
            .verify(&[1., 2., f32::NAN, -2., 3., 4.], rows.limits)
            .is_err());
        assert!(rows.verify(&bf16[..5], rows.limits).is_err());
        assert!(Rows::load(root, &entry, [3, 2]).is_err());
        let mut altered = entry.clone();
        altered["limits"]["max_abs"] = json!(1.);
        assert!(Rows::load(root, &altered, [2, 3]).is_err());
        altered = entry.clone();
        altered["fp32"] = blob(root, "row-bad.f32le", &[0., f32::NAN, 3., 4., 5., 6.]);
        assert!(Rows::load(root, &altered, [2, 3]).is_err());
        fs::write(root.join("row.f32le"), [0u8; 24]).unwrap();
        assert!(Rows::load(root, &entry, [2, 3]).is_err());
    }

    #[test]
    fn v2_limits_come_from_bound_variant_rows() {
        let temp = tempfile::tempdir().unwrap();
        let (root, limits) = (temp.path().join("sealed"), temp.path().join("limits"));
        fs::create_dir(&root).unwrap();
        fs::create_dir(&limits).unwrap();
        let (bf16, fp32) = ([4f32, 1., 0.], [4f32, 1.5, 0.]);
        let mut logits = blob(&root, "short.logits.bf16.f32le", &bf16);
        logits["fp32"] = blob(&root, "short.logits.fp32.f32le", &fp32);
        logits["shape"] = json!([1, 3]);
        logits["dtype"] = json!("f32le");
        let base = row_errors(&bf16, &fp32).unwrap();
        logits["limits"] =
            json!({"max_abs":base[0]*2.,"rmse":base[1]*2.,"cosine_distance":base[2]*4.});
        let load = || {
            let rows = Rows::load_named(&root, &logits, [1, 3], "short.logits").unwrap();
            vec![Case {
                name: "short".into(),
                input_ids: vec![1],
                position_ids: vec![0],
                forced_ids: vec![],
                current_date: String::new(),
                media: vec![],
                inputs: Value::Null,
                tiny: true,
                logits: rows,
                projection: None,
                top_ids: vec![0],
                margins: vec![3.],
            }]
        };
        let entries = [json!({"logits": logits.clone()})];
        let publish = |worst: [f32; 3], reference: &str, accepted: bool| {
            let mut files = serde_json::Map::new();
            for seed in 1..=8 {
                let name = format!("v{seed}.short.logits.f32le");
                let rows = if seed == 5 { worst } else { bf16 };
                files.insert(name.clone(), blob(&limits, &name, &rows)["sha256"].clone());
            }
            let receipt = serde_json::to_vec(&json!({
                "schema": "glimmer-reference-variants-v2", "accepted": accepted,
                "plan": {"request": {"kind": "bf16"}}, "references": {"bf16": reference},
                "files": files,
            }))
            .unwrap();
            fs::write(limits.join("receipt.json"), &receipt).unwrap();
            sha256_bytes_hex(&receipt)
        };
        let apply = |sha: &str, cases: &mut [Case]| {
            load_limits_v2(&limits, sha, "sealed", &root, &entries, cases, false)
        };

        // Variants equal to the primary reproduce v1 exactly.
        let mut cases = load();
        let sha = publish(bf16, "sealed", true);
        assert_eq!(apply(&sha, &mut cases).unwrap().len(), 9);
        assert_eq!(cases[0].logits.limits_v2, Some(cases[0].logits.limits));

        // One wider variant: 0.5 + 1.0 instead of 0.5 + 0.5.
        let sha = publish([4., 2.5, 0.], "sealed", true);
        let mut cases = load();
        let native = [4f32, 2.25, 0.];
        assert!(cases[0].verify_logits(&native).is_err());
        apply(&sha, &mut cases).unwrap();
        assert_eq!(cases[0].logits.limits_v2.unwrap()[0], 1.5);
        assert!(cases[0].verify_logits(&native).is_ok());
        assert!(cases[0].verify_logits(&[4., 2.75, 0.]).is_err());

        // Unbound, unaccepted, tampered or missing artifacts are refused.
        assert!(apply(&"0".repeat(64), &mut load()).is_err());
        fs::write(limits.join("v3.short.logits.f32le"), [0u8; 12]).unwrap();
        assert!(apply(&sha, &mut load()).is_err());
        fs::remove_file(limits.join("v3.short.logits.f32le")).unwrap();
        assert!(apply(&sha, &mut load()).is_err());
        let other = publish(bf16, "other", true);
        assert!(apply(&other, &mut load()).is_err());
        let rejected = publish(bf16, "sealed", false);
        assert!(apply(&rejected, &mut load()).is_err());
    }

    /// One synthetic case that accepts only its exact reference values.
    fn exact_case() -> Case {
        let rows = |values: &[f32]| Rows {
            shape: [1, 3],
            values: values.to_vec(),
            calibrated: [0.; 3],
            limits: [0.; 3],
            limits_v2: None,
        };
        Case {
            name: "short".into(),
            input_ids: vec![1],
            position_ids: vec![0],
            forced_ids: vec![],
            current_date: String::new(),
            media: vec![],
            inputs: Value::Null,
            tiny: true,
            logits: rows(&[4., 1., 0.]),
            projection: Some(rows(&[1., 2., 3.])),
            top_ids: vec![0],
            margins: vec![3.],
        }
    }

    #[test]
    fn kept_rows_defer_every_limit_miss() {
        let temp = tempfile::tempdir().unwrap();
        let case = exact_case();
        let kept = Mutex::new(Kept::new());
        let keep = |key: &str, observed: &[f32], result| {
            case.keep_rows(temp.path(), key, observed, result, &kept)
        };
        keep("projection", &[1., 2., 4.], Err("first".into())).unwrap();
        keep("logits", &[4., 2., 0.], Err("second".into())).unwrap();
        assert_eq!(kept.lock().unwrap().misses, ["tiny.first", "tiny.second"]);
        let saved = fs::read(temp.path().join("tiny.short.logits.native.f32le")).unwrap();
        assert_eq!(saved[4..8], 2f32.to_le_bytes());
        // Later observations never replace the kept rows or repeat their miss.
        keep("logits", &[4., 2., 0.], Err("again".into())).unwrap();
        keep("logits", &[4., 1., 0.], Ok(())).unwrap();
        assert!(keep("logits", &[4., 9., 0.], Err("other".into())).is_err());
        assert_eq!(kept.lock().unwrap().misses.len(), 2);
        assert_eq!(
            fs::read(temp.path().join("tiny.short.logits.native.f32le")).unwrap(),
            saved
        );
        // Another process reusing the folder is refused, even with identical rows.
        let other = Mutex::new(Kept::new());
        for result in [Ok(()), Err("hidden".into())] {
            let error = case
                .keep_rows(temp.path(), "logits", &[4., 2., 0.], result, &other)
                .unwrap_err();
            assert!(error.contains("left over from another run"), "{error}");
        }
    }

    #[test]
    fn the_rows_folder_decides_when_a_miss_fails() {
        let case = exact_case();
        if std::env::var_os(ROWS_DIR).is_some() {
            // The child below: both misses wait for the end of the proof.
            case.verify_projection(&[1., 2., 4.]).unwrap();
            case.verify_logits(&[4., 2., 0.]).unwrap();
            let misses = require_limits().unwrap_err();
            assert!(misses.contains("tiny.short projection"), "{misses}");
            assert!(misses.contains("tiny.short logits"), "{misses}");
            return;
        }
        assert!(case.verify_projection(&[1., 2., 4.]).is_err());
        assert!(case.verify_logits(&[4., 2., 0.]).is_err());
        require_limits().unwrap();
        // The variable is process-wide, so set it only for a child that runs
        // this one test. Neither process loads a model.
        let temp = tempfile::tempdir().unwrap();
        let (_, module) = module_path!().split_once("::").unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg(format!(
                "{module}::the_rows_folder_decides_when_a_miss_fails"
            ))
            .arg("--exact")
            .env(ROWS_DIR, temp.path())
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && text.contains("1 passed"),
            "{text}"
        );
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    }

    #[test]
    fn reference_row_metrics_and_ties() {
        let errors = row_errors(&[1., 0.], &[0., 1.]).unwrap();
        assert_eq!(errors, [1., 1., 1.]);
        assert_eq!(top_one_and_margin(&[-3., 1., 1.]), (1, 0.));
        assert_eq!(top_one_and_margin(&[-3., 1., 2.]), (2, 1.));
        assert!(row_errors(&[0., 0.], &[1., 1.]).is_err());
        assert!(basename("../reference.f32le").is_err());
        assert!(basename("other/reference.f32le").is_err());
        assert!(basename("other\\reference.f32le").is_err());
    }

    #[test]
    fn reference_full_width_calibration_matches_pairwise_reduction() {
        let width = glimmer::VOCAB_SIZE;
        let bf16 = [f32::from_bits(0x3e48d105), f32::from_bits(0x3ec8cc14)];
        let fp32 = [f32::from_bits(0x3e56df66), f32::from_bits(0x3ecfd2bb)];
        let delta = [
            f64::from(bf16[0]) - f64::from(fp32[0]),
            f64::from(bf16[1]) - f64::from(fp32[1]),
        ];
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let mut entry = blob(root, "full.bf16.f32le", &bf16.repeat(width / 2));
        entry["fp32"] = blob(root, "full.fp32.f32le", &fp32.repeat(width / 2));
        entry["shape"] = json!([1, width]);
        entry["dtype"] = json!("f32le");
        // NumPy's float64 cosine-distance limit for the full repeated row.
        // Uncompensated sequential addition yields 0.0003611295680490123,
        // too far away to satisfy the receipt's existing 1e-12 comparison.
        entry["limits"] = json!({
            "max_abs": 2. * delta[0].abs().max(delta[1].abs()),
            "rmse": 2. * ((delta[0] * delta[0] + delta[1] * delta[1]) / 2.).sqrt(),
            "cosine_distance": 0.00036112957743084095,
        });
        assert!(Rows::load(root, &entry, [1, width]).is_ok());
        entry["limits"]["cosine_distance"] = json!(0.00036112957743084095 + 1e-9);
        assert!(Rows::load(root, &entry, [1, width]).is_err());
    }
}
