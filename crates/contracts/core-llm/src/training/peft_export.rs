//! Tensor-free PEFT 0.22 LoRA adapter writer (`adapter_config.json` + `adapter_model.safetensors`
//! ONLY) with atomic staging, fsync durability, and exact per-family layout.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::adapter::{
    canonical_adapter_digest,
    glimmer::{self, Variant},
    inspect_safetensors_header,
    peft::{Family, Geometry, Projection},
    PeftLoraConfig, QwenAdapterGeometry, QwenLoraProjection, SafetensorsDType,
};

use super::interchange::TrainingBaseFamily;
use super::job::LoraTrainingSpec;
use super::{require_non_empty, sha256_bytes_hex, TrainingContractError};

static STAGING_NONCE: AtomicU64 = AtomicU64::new(1);

/// One tensor entry to serialize into a `.safetensors` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsWriteEntry {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Encode deterministic `.safetensors` bytes in pure Rust with zero tensor-library dependencies.
pub fn encode_safetensors(
    entries: &[SafetensorsWriteEntry],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>, TrainingContractError> {
    let mut ordered: BTreeMap<&str, &SafetensorsWriteEntry> = BTreeMap::new();
    for entry in entries {
        if entry.name.trim().is_empty() || entry.name == "__metadata__" {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!("invalid safetensors tensor key `{}`", entry.name),
            });
        }
        if ordered.insert(entry.name.as_str(), entry).is_some() {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!("duplicate safetensors tensor key `{}`", entry.name),
            });
        }
    }

    let mut header_map = Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }

    let mut cursor = 0u64;
    let mut payload_total = 0usize;
    for (&name, entry) in &ordered {
        let mut elem_count = 1u64;
        for &dim in &entry.shape {
            elem_count = elem_count.checked_mul(dim as u64).ok_or_else(|| {
                TrainingContractError::PeftExportFailed {
                    reason: format!("shape element count overflow for `{name}`"),
                }
            })?;
        }
        let expected_bytes = elem_count
            .checked_mul(entry.dtype.byte_size())
            .ok_or_else(|| TrainingContractError::PeftExportFailed {
                reason: format!("byte size overflow for `{name}`"),
            })?;
        if entry.bytes.len() as u64 != expected_bytes {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!(
                    "tensor `{name}` byte length {} disagrees with shape {:?} dtype {} ({expected_bytes} bytes)",
                    entry.bytes.len(),
                    entry.shape,
                    entry.dtype.as_str()
                ),
            });
        }
        let start = cursor;
        let end = cursor.checked_add(expected_bytes).ok_or_else(|| {
            TrainingContractError::PeftExportFailed {
                reason: format!("safetensors data offset overflow for `{name}`"),
            }
        })?;
        cursor = end;
        payload_total = payload_total
            .checked_add(entry.bytes.len())
            .ok_or_else(|| TrainingContractError::PeftExportFailed {
                reason: "safetensors total payload overflow".to_string(),
            })?;

        header_map.insert(
            name.to_string(),
            json!({
                "dtype": entry.dtype.as_str(),
                "shape": entry.shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header_map)).map_err(|e| {
        TrainingContractError::PeftExportFailed {
            reason: format!("failed to serialize safetensors header: {e}"),
        }
    })?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload_total);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for entry in ordered.values() {
        out.extend_from_slice(&entry.bytes);
    }
    Ok(out)
}

/// Raw `(lora_A, lora_B)` byte payload for one resolved `(layer, projection)` target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeftTensorPayload<P = QwenLoraProjection> {
    pub layer: usize,
    pub projection: P,
    pub dtype: SafetensorsDType,
    pub rank: u32,
    pub in_features: usize,
    pub out_features: usize,
    pub lora_a_bytes: Vec<u8>,
    pub lora_b_bytes: Vec<u8>,
}

/// Metadata required to write a PEFT 0.22 LoRA directory (`adapter_config.json` +
/// `adapter_model.safetensors`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeftExportConfig {
    pub base_family: TrainingBaseFamily,
    pub base_model_name_or_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_revision: Option<String>,
    pub lora: LoraTrainingSpec,
}

/// Content-addressed receipt returned after atomically writing a PEFT adapter directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeftExportReceipt {
    pub peft_dir: PathBuf,
    pub config_sha256: String,
    pub weights_sha256: String,
    pub adapter_digest: String,
}

/// Exact PEFT 0.22 layer-relative tensor stem for `projection` on `layer`.
///
/// Mirrors `core_llm::adapter::qwen4::tensor_projection`:
/// - For non-expert projections: `projection.peft_suffix()`.
/// - For Qwen4 `MlpExpertsDownProj`: `"mlp.experts"` (always the outer `ParamWrapper`).
/// - For Qwen4 `MlpExpertsGateUpProj`: `"mlp.experts.base_layer"` when `MlpExpertsDownProj` is
///   also adapted on the same `layer`, otherwise `"mlp.experts"`.
pub fn peft_expert_stem(
    layer: usize,
    projection: QwenLoraProjection,
    targets: &BTreeSet<(usize, QwenLoraProjection)>,
) -> &'static str {
    projection.stem(layer, targets)
}

/// Exact PEFT 0.22 `(lora_A, lora_B)` safetensors keys for `(layer, projection)`.
pub fn peft_tensor_keys(
    layer: usize,
    projection: QwenLoraProjection,
    targets: &BTreeSet<(usize, QwenLoraProjection)>,
) -> (String, String) {
    tensor_keys(layer, projection, targets)
}

pub(crate) fn tensor_keys<P: Projection>(
    layer: usize,
    projection: P,
    targets: &BTreeSet<(usize, P)>,
) -> (String, String) {
    let stem = projection.stem(layer, targets);
    let prefix = projection.module_path(layer, stem);
    (
        format!("{prefix}.lora_A.weight"),
        format!("{prefix}.lora_B.weight"),
    )
}

/// Reject empty output directory paths and return the parent directory used for atomic staging,
/// falling back to `.` for single-component relative paths whose `Path::parent()` is `Some("")`
/// or `None`.
pub(crate) fn validated_output_parent<'a>(
    path: &'a Path,
    field: &str,
) -> Result<&'a Path, TrainingContractError> {
    if path.as_os_str().is_empty() || path.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(TrainingContractError::InvalidField {
            field: field.to_string(),
            reason: "output directory path must not be empty".to_string(),
        });
    }
    Ok(path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new(".")))
}

/// Atomically write a pure PEFT 0.22 adapter directory containing ONLY `adapter_config.json`
/// and `adapter_model.safetensors` (strictly zero optimizer, RNG, or resume metadata).
pub fn write_peft_adapter(
    peft_dir: &Path,
    config: &PeftExportConfig,
    geometry: &QwenAdapterGeometry,
    payloads: &[PeftTensorPayload],
) -> Result<PeftExportReceipt, TrainingContractError> {
    if config.base_family == TrainingBaseFamily::NemoChonkNano {
        return Err(TrainingContractError::PeftExportFailed {
            reason: "Nano requires adapter::nemochonk::write_peft_adapter".into(),
        });
    }
    if config.base_family == TrainingBaseFamily::Glimmer {
        return Err(TrainingContractError::PeftExportFailed {
            reason: "Glimmer requires write_glimmer_peft_adapter".into(),
        });
    }
    let base_model = require_non_empty(
        "peft_export.base_model_name_or_path",
        &config.base_model_name_or_path,
    )?;
    config.lora.validate(config.base_family)?;
    let lora = config.lora.normalized();

    let is_qwen4 = matches!(config.base_family, TrainingBaseFamily::Qwen4Moe);
    if is_qwen4 && geometry.num_experts == 0 {
        return Err(TrainingContractError::PeftExportFailed {
            reason: "Qwen4 PEFT export requires Qwen4 MoE geometry (num_experts > 0)".to_string(),
        });
    }
    if !is_qwen4 && geometry.num_experts != 0 {
        return Err(TrainingContractError::PeftExportFailed {
            reason: "Qwen3.8 PEFT export requires dense geometry (num_experts == 0)".to_string(),
        });
    }

    write_adapter(
        peft_dir,
        geometry,
        base_model,
        config.base_revision.as_deref(),
        &lora,
        payloads,
    )
}

/// Native Glimmer training is always on the pinned BF16 checkpoint.
pub fn write_glimmer_peft_adapter(
    peft_dir: &Path,
    lora: &LoraTrainingSpec,
    payloads: &[PeftTensorPayload<glimmer::Projection>],
) -> Result<PeftExportReceipt, TrainingContractError> {
    lora.validate_fields(TrainingBaseFamily::Glimmer)?;
    let tier = Variant::Bf16.origin();
    write_adapter(
        peft_dir,
        &Variant::Bf16,
        tier.repository(),
        Some(tier.revision()),
        &lora.normalized(),
        payloads,
    )
}

pub(crate) fn adapter_config(
    family: Family,
    base_model: &str,
    revision: Option<&str>,
    lora: &LoraTrainingSpec,
) -> Value {
    let mut config_obj = Map::new();
    if matches!(family, Family::Glimmer | Family::NemoChonk) {
        config_obj.insert("peft_version".into(), json!("0.22.0"));
    }
    config_obj.insert("peft_type".into(), json!("LORA"));
    config_obj.insert("task_type".into(), json!("CAUSAL_LM"));
    config_obj.insert("base_model_name_or_path".into(), json!(base_model));
    if let Some(rev) = revision.map(str::trim).filter(|s| !s.is_empty()) {
        config_obj.insert("revision".into(), json!(rev));
    }
    config_obj.insert("r".into(), json!(lora.rank));
    config_obj.insert("lora_alpha".into(), json!(lora.alpha));
    config_obj.insert("use_rslora".into(), json!(lora.use_rslora));
    config_obj.insert("bias".into(), json!("none"));
    config_obj.insert("inference_mode".into(), json!(true));
    config_obj.insert("target_modules".into(), json!(lora.target_modules));
    if !lora.target_parameters.is_empty() {
        config_obj.insert("target_parameters".into(), json!(lora.target_parameters));
    }
    if !lora.rank_pattern.is_empty() {
        config_obj.insert("rank_pattern".into(), json!(lora.rank_pattern));
    }
    if !lora.alpha_pattern.is_empty() {
        config_obj.insert("alpha_pattern".into(), json!(lora.alpha_pattern));
    }
    Value::Object(config_obj)
}

fn encode_config(config_value: &Value) -> Result<Vec<u8>, TrainingContractError> {
    serde_json::to_vec_pretty(config_value).map_err(|e| TrainingContractError::PeftExportFailed {
        reason: format!("failed to serialize adapter_config.json: {e}"),
    })
}

// A self-consistent adapter receipt can belong to a different job. Bind the
// exact native PEFT config (including overrides and scaling) to the job too.
pub(super) fn check_training_config(
    job: &super::NativeTrainingJobSpec,
    found: &str,
) -> Result<(), TrainingContractError> {
    let (family, repo, rev) = match job.base.family {
        TrainingBaseFamily::Glimmer => {
            let tier = Variant::Bf16.origin();
            (Family::Glimmer, tier.repository(), tier.revision())
        }
        TrainingBaseFamily::NemoChonkNano => (
            Family::NemoChonk,
            crate::nemochonk::REPOSITORY,
            crate::nemochonk::REVISION,
        ),
        _ => return Ok(()),
    };
    let config = adapter_config(family, repo, Some(rev), &job.lora.normalized());
    let expected = sha256_bytes_hex(&encode_config(&config)?);
    let found = super::normalize_sha256_hex("peft_config_sha256", found)?;
    if found != expected {
        return Err(TrainingContractError::ConflictingAdapterDigest { expected, found });
    }
    Ok(())
}

pub(crate) fn write_adapter<G: Geometry>(
    peft_dir: &Path,
    geometry: &G,
    base_model: &str,
    revision: Option<&str>,
    lora: &LoraTrainingSpec,
    payloads: &[PeftTensorPayload<G::Target>],
) -> Result<PeftExportReceipt, TrainingContractError> {
    let parent = validated_output_parent(peft_dir, "peft_dir")?;
    if peft_dir.exists() {
        return Err(TrainingContractError::PeftExportFailed {
            reason: format!(
                "refusing to overwrite existing PEFT directory `{}`",
                peft_dir.display()
            ),
        });
    }

    let config_value = adapter_config(geometry.family(), base_model, revision, lora);
    let peft_cfg = PeftLoraConfig::parse(&config_value, Some(geometry.family())).map_err(|e| {
        TrainingContractError::PeftExportFailed {
            reason: format!("generated adapter_config.json failed PEFT validation: {e}"),
        }
    })?;
    let declared_targets = geometry.declared_targets(&peft_cfg).map_err(|e| {
        TrainingContractError::PeftExportFailed {
            reason: format!("failed to resolve declared PEFT targets: {e}"),
        }
    })?;

    let overrides = peft_cfg
        .resolve_rank_and_alpha_for_targets(geometry.family().regex(), &declared_targets)
        .map_err(|e| TrainingContractError::PeftExportFailed {
            reason: e.to_string(),
        })?;
    let mut seen_targets = BTreeSet::new();
    let mut entries = Vec::with_capacity(payloads.len() * 2);

    for payload in payloads {
        let key = (payload.layer, payload.projection);
        if !declared_targets.contains(&key) {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!(
                    "payload target (layer {}, {}) is not in declared LoRA targets",
                    payload.layer,
                    payload.projection.peft_suffix()
                ),
            });
        }
        if !seen_targets.insert(key) {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!(
                    "duplicate payload for layer {} `{}`",
                    payload.layer,
                    payload.projection.peft_suffix()
                ),
            });
        }

        let (expected_out, expected_in) = geometry.shape(payload.projection).map_err(|e| {
            TrainingContractError::PeftExportFailed {
                reason: e.to_string(),
            }
        })?;
        if payload.in_features != expected_in || payload.out_features != expected_out {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!(
                    "payload shape ({}, {}) for layer {} `{}` disagrees with base geometry ({expected_out}, {expected_in})",
                    payload.out_features,
                    payload.in_features,
                    payload.layer,
                    payload.projection.peft_suffix()
                ),
            });
        }

        let expected_rank = overrides[&key].0;
        if payload.rank != expected_rank {
            return Err(TrainingContractError::PeftExportFailed {
                reason: format!(
                    "payload rank {} for layer {} `{}` disagrees with configured rank {expected_rank}",
                    payload.rank,
                    payload.layer,
                    payload.projection.peft_suffix()
                ),
            });
        }

        let packed_rank = (payload.rank as usize)
            .checked_mul(if payload.projection.is_expert_parameter() {
                geometry.num_experts()
            } else {
                1
            })
            .ok_or_else(|| TrainingContractError::PeftExportFailed {
                reason: "packed expert LoRA rank overflow".to_string(),
            })?;
        let (lora_a_key, lora_b_key) =
            tensor_keys(payload.layer, payload.projection, &declared_targets);

        entries.push(SafetensorsWriteEntry {
            name: lora_a_key,
            dtype: payload.dtype,
            shape: vec![packed_rank, payload.in_features],
            bytes: payload.lora_a_bytes.clone(),
        });
        entries.push(SafetensorsWriteEntry {
            name: lora_b_key,
            dtype: payload.dtype,
            shape: vec![payload.out_features, packed_rank],
            bytes: payload.lora_b_bytes.clone(),
        });
    }

    if seen_targets != declared_targets {
        let missing: Vec<String> = declared_targets
            .difference(&seen_targets)
            .map(|(l, p)| format!("layers.{l}.{}", p.peft_suffix()))
            .collect();
        return Err(TrainingContractError::PeftExportFailed {
            reason: format!(
                "incomplete PEFT payload set; missing {} target(s): {}",
                missing.len(),
                missing.join(", ")
            ),
        });
    }

    let config_bytes = encode_config(&config_value)?;
    let config_sha256 = sha256_bytes_hex(&config_bytes);
    let mut metadata = BTreeMap::new();
    metadata.insert("format".to_string(), "pt".to_string());
    if geometry.family() == Family::NemoChonk {
        metadata.extend(crate::adapter::nemochonk::binding(
            &config_sha256,
            &entries,
        )?);
    }
    let weights_bytes = encode_safetensors(&entries, &metadata)?;

    let weights_sha256 = sha256_bytes_hex(&weights_bytes);
    let adapter_digest =
        canonical_adapter_digest(&config_sha256, &weights_sha256).map_err(|e| {
            TrainingContractError::PeftExportFailed {
                reason: e.to_string(),
            }
        })?;

    fs::create_dir_all(parent).map_err(|e| TrainingContractError::Io {
        path: parent.display().to_string(),
        reason: e.to_string(),
    })?;

    let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
    let staging_dir = parent.join(format!(".peft-staging-{}-{nonce}", std::process::id()));
    fs::create_dir(&staging_dir).map_err(|e| TrainingContractError::Io {
        path: staging_dir.display().to_string(),
        reason: e.to_string(),
    })?;

    let result = (|| -> Result<(), TrainingContractError> {
        let cfg_path = staging_dir.join("adapter_config.json");
        write_and_sync_file(&cfg_path, &config_bytes)?;
        let wts_path = staging_dir.join("adapter_model.safetensors");
        write_and_sync_file(&wts_path, &weights_bytes)?;
        let header = inspect_safetensors_header(&wts_path).map_err(|e| {
            TrainingContractError::PeftExportFailed {
                reason: format!("written adapter_model.safetensors failed header check: {e}"),
            }
        })?;
        crate::adapter::resolve_projections(geometry, &peft_cfg, &header).map_err(|e| {
            TrainingContractError::PeftExportFailed {
                reason: format!("staged PEFT adapter failed projection validation: {e}"),
            }
        })?;
        sync_dir(&staging_dir)?;
        fs::rename(&staging_dir, peft_dir).map_err(|e| TrainingContractError::Io {
            path: peft_dir.display().to_string(),
            reason: e.to_string(),
        })?;
        sync_dir(parent)?;
        Ok(())
    })();

    if let Err(err) = result {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(err);
    }

    Ok(PeftExportReceipt {
        peft_dir: peft_dir.to_path_buf(),
        config_sha256,
        weights_sha256,
        adapter_digest,
    })
}

pub(crate) fn write_and_sync_file(path: &Path, bytes: &[u8]) -> Result<(), TrainingContractError> {
    let mut file = File::create(path).map_err(|e| TrainingContractError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    file.write_all(bytes)
        .map_err(|e| TrainingContractError::Io {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;
    file.sync_all().map_err(|e| TrainingContractError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    Ok(())
}

#[cfg(unix)]
pub(crate) fn sync_dir(path: &Path) -> Result<(), TrainingContractError> {
    let dir = File::open(path).map_err(|e| TrainingContractError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    dir.sync_all().map_err(|e| TrainingContractError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })
}

#[cfg(not(unix))]
pub(crate) fn sync_dir(_path: &Path) -> Result<(), TrainingContractError> {
    Ok(())
}
