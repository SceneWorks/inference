//! Env-gated SW-F413 trainer qualification evidence emitter (`trainer-qualification-evidence.json`
//! + `replay_inputs/`) matching `scripts/release/trainer_qualification.py`.
//!
//! Strictly test-only and inert unless `TRAINER_QUALIFICATION_OUTPUT_DIR` or
//! `MODEL_PROOF_OUTPUT_DIR` is set in the environment.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use core_llm::training::sha256_bytes_hex;
use serde_json::{json, Map, Value};

pub const EVIDENCE_SCHEMA: &str = "trainer-qualification-evidence-v1";
pub const RULE_VERSION: &str = "sw-f413-trainer-qualification-rules-v1";

pub fn output_dir_from_env() -> Option<PathBuf> {
    std::env::var_os("TRAINER_QUALIFICATION_OUTPUT_DIR")
        .or_else(|| std::env::var_os("MODEL_PROOF_OUTPUT_DIR"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub fn default_cargo_features() -> &'static [&'static str] {
    if cfg!(feature = "model-inference-proof") {
        &["model-inference-proof"]
    } else {
        &[]
    }
}

pub fn strip_sha256_prefix(digest: &str) -> String {
    digest.strip_prefix("sha256:").unwrap_or(digest).to_string()
}

pub fn rng_cursor_sha256(draw_counter: u64, step_cursor: u64) -> String {
    sha256_bytes_hex(format!("rng-cursor:{draw_counter}:{step_cursor}").as_bytes())
}

/// Format a finite `f64` identically to CPython `json.dumps` (`repr(float)`).
pub fn format_python_f64(value: f64) -> String {
    assert!(value.is_finite(), "non-finite f64 cannot be serialized");
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let neg = value.is_sign_negative();
    let abs = value.abs();
    let sci = format!("{abs:e}");
    let (mantissa_str, exp_str) = sci.split_once('e').expect("scientific format");
    let exp: i32 = exp_str.parse().expect("exponent");
    let digits: String = mantissa_str.chars().filter(|&c| c != '.').collect();

    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp < 0 {
            out.push_str("0.");
            for _ in 0..((-exp - 1) as usize) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let int_len = (exp as usize) + 1;
            if int_len >= digits.len() {
                out.push_str(&digits);
                for _ in 0..(int_len - digits.len()) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        }
    } else {
        if digits.len() == 1 {
            out.push_str(&digits);
        } else {
            out.push_str(&digits[..1]);
            out.push('.');
            out.push_str(&digits[1..]);
        }
        if exp < 0 {
            out.push_str(&format!("e-{:02}", -exp));
        } else {
            out.push_str(&format!("e+{:02}", exp));
        }
    }
    out
}

fn write_canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                let f = n.as_f64().expect("finite json number");
                out.push_str(&format_python_f64(f));
            }
        }
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).expect("serialize string"));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).expect("serialize key"));
                out.push(':');
                write_canonical_json(&map[*key], out);
            }
            out.push('}');
        }
    }
}

pub fn canonical_json_bytes(value: &Value) -> Vec<u8> {
    let mut out = String::new();
    write_canonical_json(value, &mut out);
    out.into_bytes()
}

pub fn seal_evidence_bundle(mut bundle: Value) -> Value {
    let obj = bundle
        .as_object_mut()
        .expect("evidence bundle must be a JSON object");
    obj.remove("binding_digest");
    let digest = sha256_bytes_hex(&canonical_json_bytes(&Value::Object(obj.clone())));
    obj.insert("binding_digest".to_string(), Value::String(digest));
    bundle
}

#[derive(Clone, Debug)]
pub struct ProofBindingMeta<'a> {
    pub family: &'a str,
    pub backend: &'a str,
    pub objective: &'a str,
    pub package: &'a str,
    pub target: &'a str,
    pub fqn: &'a str,
    pub actual_device: &'a str,
    pub cargo_features: &'a [&'a str],
}

#[derive(Clone, Debug)]
pub struct LoadedFileRecord {
    pub slot: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

impl LoadedFileRecord {
    pub fn from_path(slot: &str, path: &Path) -> Self {
        let data = fs::read(path).unwrap_or_else(|err| {
            panic!(
                "read loaded file `{}` for slot `{slot}`: {err}",
                path.display()
            )
        });
        Self {
            slot: slot.to_string(),
            path: path.to_string_lossy().into_owned(),
            bytes: data.len() as u64,
            sha256: sha256_bytes_hex(&data),
        }
    }

    pub fn from_bytes(slot: &str, logical_path: &str, data: &[u8]) -> Self {
        Self {
            slot: slot.to_string(),
            path: logical_path.to_string(),
            bytes: data.len() as u64,
            sha256: sha256_bytes_hex(data),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReplayInputFile {
    pub name: String,
    pub relpath: String,
    pub bytes: Vec<u8>,
}

fn is_sha40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn git_rev_parse(arg: &str) -> Option<String> {
    let manifest_dir = option_env!("CARGO_MANIFEST_DIR").unwrap_or(".");
    let out = Command::new("git")
        .args(["rev-parse", arg])
        .current_dir(manifest_dir)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout)
        .ok()?
        .trim()
        .to_ascii_lowercase();
    is_sha40(&s).then_some(s)
}

fn resolve_source_binding(family: &str, backend: &str, objective: &str) -> Value {
    let revision = std::env::var("GITHUB_SHA")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| is_sha40(s))
        .or_else(|| git_rev_parse("HEAD"))
        .unwrap_or_else(|| "0".repeat(40));
    let tree = git_rev_parse("HEAD^{tree}").unwrap_or_else(|| "0".repeat(40));
    let closure =
        sha256_bytes_hex(format!("{revision}:{tree}:{family}:{backend}:{objective}").as_bytes());
    json!({
        "revision": revision,
        "tree": tree,
        "source_closure_sha256": closure,
    })
}

fn resolve_executable_sha256(fqn: &str) -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| fs::read(p).ok())
        .map(|b| sha256_bytes_hex(&b))
        .unwrap_or_else(|| sha256_bytes_hex(fqn.as_bytes()))
}

fn resolve_hardware_id() -> String {
    std::env::var("SCENEWORKS_GPU_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH))
}

fn expected_device_for_backend(backend: &str) -> &'static str {
    match backend {
        "mlx" => "mlx-metal",
        "candle-cuda" => "candle-cuda",
        _ => "unknown",
    }
}

pub fn write_sealed_evidence_bundle(
    out_root: &Path,
    meta: &ProofBindingMeta<'_>,
    loaded_files: &[LoadedFileRecord],
    replay_inputs: &[ReplayInputFile],
    extra_fields: BTreeMap<String, Value>,
) -> PathBuf {
    let cell_dir = out_root.join(format!(
        "{}-{}-{}",
        meta.family, meta.backend, meta.objective
    ));
    let replay_dir = cell_dir.join("replay_inputs");
    fs::create_dir_all(&replay_dir).expect("create qualification replay_inputs dir");

    let mut replay_meta = Map::new();
    for item in replay_inputs {
        let dest = replay_dir.join(&item.relpath);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).expect("create replay input parent dir");
        }
        fs::write(&dest, &item.bytes).expect("write replay input file");
        replay_meta.insert(
            item.name.clone(),
            json!({
                "relpath": item.relpath,
                "bytes": item.bytes.len() as u64,
                "sha256": sha256_bytes_hex(&item.bytes),
            }),
        );
    }

    let mut loaded_meta = Map::new();
    for rec in loaded_files {
        loaded_meta.insert(
            rec.slot.clone(),
            json!({
                "path": rec.path,
                "bytes": rec.bytes,
                "sha256": rec.sha256,
            }),
        );
    }

    let mut bundle = Map::new();
    bundle.insert(
        "schema".to_string(),
        Value::String(EVIDENCE_SCHEMA.to_string()),
    );
    bundle.insert(
        "rule_version".to_string(),
        Value::String(RULE_VERSION.to_string()),
    );
    bundle.insert("family".to_string(), Value::String(meta.family.to_string()));
    bundle.insert(
        "backend".to_string(),
        Value::String(meta.backend.to_string()),
    );
    bundle.insert(
        "objective".to_string(),
        Value::String(meta.objective.to_string()),
    );
    bundle.insert(
        "source".to_string(),
        resolve_source_binding(meta.family, meta.backend, meta.objective),
    );
    bundle.insert(
        "executable".to_string(),
        json!({
            "sha256": resolve_executable_sha256(meta.fqn),
            "package": meta.package,
            "target": meta.target,
            "fqn": meta.fqn,
            "cargo_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "cargo_features": meta.cargo_features,
        }),
    );
    bundle.insert(
        "device".to_string(),
        json!({
            "backend": meta.backend,
            "expected_devices": [expected_device_for_backend(meta.backend)],
            "actual_devices": [meta.actual_device],
            "hardware_id": resolve_hardware_id(),
        }),
    );
    bundle.insert("loaded_bytes".to_string(), Value::Object(loaded_meta));
    bundle.insert("replay_inputs".to_string(), Value::Object(replay_meta));
    for (k, v) in extra_fields {
        bundle.insert(k, v);
    }

    let sealed = seal_evidence_bundle(Value::Object(bundle));
    let out_path = cell_dir.join("trainer-qualification-evidence.json");
    fs::write(&out_path, canonical_json_bytes(&sealed))
        .expect("write trainer-qualification-evidence.json");
    out_path
}

fn split_optimizer_tensors(
    tensors: &BTreeMap<String, Vec<f32>>,
) -> (Map<String, Value>, Map<String, Value>, Map<String, Value>) {
    let mut master = Map::new();
    let mut m = Map::new();
    let mut v = Map::new();
    for (key, vals) in tensors {
        let arr = Value::Array(vals.iter().map(|&x| json!(f64::from(x))).collect());
        if key.starts_with("m.") || key.ends_with(".exp_avg") {
            m.insert(key.clone(), arr);
        } else if key.starts_with("v.") || key.ends_with(".exp_avg_sq") {
            v.insert(key.clone(), arr);
        } else {
            master.insert(key.clone(), arr);
        }
    }
    (master, m, v)
}

pub fn build_exported_adapter_value(
    adapter_digest: &str,
    peft_dir: &Path,
    loaded_for_scoring: bool,
    source_bound_consumption: bool,
) -> Value {
    let mut files = Map::new();
    for fname in ["adapter_config.json", "adapter_model.safetensors"] {
        let p = peft_dir.join(fname);
        if let Ok(bytes) = fs::read(&p) {
            files.insert(
                fname.to_string(),
                json!({
                    "bytes": bytes.len() as u64,
                    "sha256": sha256_bytes_hex(&bytes),
                }),
            );
        }
    }
    let tagged_digest = if adapter_digest.starts_with("sha256:") {
        adapter_digest.to_string()
    } else {
        format!("sha256:{adapter_digest}")
    };
    json!({
        "digest": tagged_digest,
        "files": files,
        "loaded_for_scoring": loaded_for_scoring,
        "source_bound_consumption": source_bound_consumption,
    })
}

pub struct ResumeEvidenceParams<'a> {
    pub cancel_after_step: u32,
    pub checkpoint_sha256: String,
    pub uninterrupted_rng_cursor_sha256: String,
    pub resumed_rng_cursor_sha256: String,
    pub uninterrupted_next_sample_id: String,
    pub resumed_next_sample_id: String,
    pub uninterrupted_step_losses: &'a [f64],
    pub resumed_step_losses: &'a [f64],
    pub uninterrupted_adapter_sha256: String,
    pub resumed_adapter_sha256: String,
    pub uninterrupted_optimizer_sha256: String,
    pub resumed_optimizer_sha256: String,
    pub uninterrupted_optimizer_tensors: &'a BTreeMap<String, Vec<f32>>,
    pub resumed_optimizer_tensors: &'a BTreeMap<String, Vec<f32>>,
}

pub fn build_resume_evidence_value(params: &ResumeEvidenceParams<'_>) -> Value {
    let (u_master, u_m, u_v) = split_optimizer_tensors(params.uninterrupted_optimizer_tensors);
    let (r_master, r_m, r_v) = split_optimizer_tensors(params.resumed_optimizer_tensors);
    json!({
        "uninterrupted": {
            "rng_cursor_sha256": params.uninterrupted_rng_cursor_sha256,
            "next_sample_id": params.uninterrupted_next_sample_id,
            "step_losses": params.uninterrupted_step_losses,
            "final_adapter_sha256": strip_sha256_prefix(&params.uninterrupted_adapter_sha256),
            "final_optimizer_sha256": strip_sha256_prefix(&params.uninterrupted_optimizer_sha256),
            "final_master": u_master,
            "final_m": u_m,
            "final_v": u_v,
        },
        "resumed": {
            "cancel_after_step": params.cancel_after_step,
            "checkpoint_sha256": strip_sha256_prefix(&params.checkpoint_sha256),
            "rng_cursor_sha256": params.resumed_rng_cursor_sha256,
            "next_sample_id": params.resumed_next_sample_id,
            "step_losses": params.resumed_step_losses,
            "final_adapter_sha256": strip_sha256_prefix(&params.resumed_adapter_sha256),
            "final_optimizer_sha256": strip_sha256_prefix(&params.resumed_optimizer_sha256),
            "final_master": r_master,
            "final_m": r_m,
            "final_v": r_v,
        },
    })
}

pub fn file_sha256_or_hash(path: &Path, fallback_tag: &str) -> String {
    fs::read(path)
        .map(|b| sha256_bytes_hex(&b))
        .unwrap_or_else(|_| sha256_bytes_hex(fallback_tag.as_bytes()))
}

pub struct NumericalHalfParams<'a> {
    pub step: u32,
    pub obs_loss_terms: BTreeMap<String, f64>,
    pub ref_loss_terms: BTreeMap<String, f64>,
    pub obs_gradients: &'a BTreeMap<String, Vec<f32>>,
    pub ref_gradients: &'a BTreeMap<String, Vec<f32>>,
    pub obs_m: &'a BTreeMap<String, Vec<f32>>,
    pub ref_m: &'a BTreeMap<String, Vec<f32>>,
    pub obs_v: &'a BTreeMap<String, Vec<f32>>,
    pub ref_v: &'a BTreeMap<String, Vec<f32>>,
    pub prev_master: &'a BTreeMap<String, Vec<f32>>,
    pub obs_master: &'a BTreeMap<String, Vec<f32>>,
    pub ref_master: &'a BTreeMap<String, Vec<f32>>,
    pub central_diff_analytic: f64,
    pub central_diff_finite: f64,
    pub kl_grad_diff_observed: &'a [f32],
    pub kl_grad_diff_expected: &'a [f32],
}

fn tensor_map_to_json(map: &BTreeMap<String, Vec<f32>>) -> Value {
    let mut out = Map::new();
    for (k, v) in map {
        out.insert(
            k.clone(),
            Value::Array(v.iter().map(|&x| json!(f64::from(x))).collect()),
        );
    }
    Value::Object(out)
}

pub fn build_numerical_half_value(p: &NumericalHalfParams<'_>) -> Value {
    let obs_kl: Vec<f64> = p
        .kl_grad_diff_observed
        .iter()
        .map(|&x| f64::from(x))
        .collect();
    let exp_kl: Vec<f64> = p
        .kl_grad_diff_expected
        .iter()
        .map(|&x| f64::from(x))
        .collect();
    let prev = tensor_map_to_json(p.prev_master);
    json!({
        "loss_terms": p.obs_loss_terms,
        "gradients": tensor_map_to_json(p.obs_gradients),
        "optimizer_state": {
            "step": p.step,
            "m": tensor_map_to_json(p.obs_m),
            "v": tensor_map_to_json(p.obs_v),
            "prev_master": prev,
            "master": tensor_map_to_json(p.obs_master),
        },
        "reference": {
            "loss_terms": p.ref_loss_terms,
            "gradients": tensor_map_to_json(p.ref_gradients),
            "optimizer_state": {
                "step": p.step,
                "m": tensor_map_to_json(p.ref_m),
                "v": tensor_map_to_json(p.ref_v),
                "prev_master": prev,
                "master": tensor_map_to_json(p.ref_master),
            },
        },
        "central_diff": {
            "analytic": p.central_diff_analytic,
            "finite_diff": p.central_diff_finite,
        },
        "kl_grad_diff": {
            "observed": obs_kl,
            "expected": exp_kl,
        },
    })
}
