//! Runtime admission for the release inventory. The binary trusts only the
//! checked-in file. Each linked run graded its own proof and was checked once,
//! before its link was recorded. The links may name different commits. Only
//! the memory link is optional. A combination without a row is refused.

use super::{
    draft::DraftTier,
    int4::Execution::{W4A16, W4A8},
    source::{Kv, Mode},
};
use crate::{
    adapter::{glimmer::Variant, peft},
    DecodeBackend, Error, Result,
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

const EVIDENCE: &str = include_str!("../../../../../release/glimmer-evidence.json");
const CAPS: [&str; 5] = [
    "image",
    "video",
    "atem",
    "continuation",
    "always_on_reasoning",
];
const MODES: &[(Variant, &str, Mode)] = &[
    (Variant::Bf16, "native-bf16kv", Mode::Bf16),
    (Variant::MlxQ8, "native-bf16kv", Mode::MlxQ8),
    (Variant::CandleQ8, "w8a16-bf16kv", Mode::CandleQ8W8A16),
    (
        Variant::Int4,
        "w4a8-q4kv",
        Mode::Int4 {
            activation: W4A8,
            kv: Kv::Int4,
        },
    ),
    (
        Variant::Int4,
        "w4a8-bf16kv",
        Mode::Int4 {
            activation: W4A8,
            kv: Kv::Bf16,
        },
    ),
    (
        Variant::Int4,
        "w4a16-q4kv",
        Mode::Int4 {
            activation: W4A16,
            kv: Kv::Int4,
        },
    ),
    (
        Variant::Int4,
        "w4a16-bf16kv",
        Mode::Int4 {
            activation: W4A16,
            kv: Kv::Bf16,
        },
    ),
    (Variant::Nvfp4, "mixed-bf16kv", Mode::Nvfp4 { kv: Kv::Bf16 }),
    (
        Variant::Nvfp4,
        "mixed-nvfp4kv",
        Mode::Nvfp4 { kv: Kv::Nvfp4 },
    ),
];

/// Whether a recorded qualification row satisfies the native-to-BF16 fidelity
/// standard or only reference parity under an approved exception.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Deserialize)]
pub enum FidelityStatus {
    #[default]
    #[serde(rename = "native-fidelity")]
    NativeFidelity,
    #[serde(rename = "reference-parity-only")]
    ReferenceParityOnly,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    backend: DecodeBackend,
    mode: Mode,
    draft: bool,
    adapter: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct QualifiedRow {
    key: Key,
    fidelity: FidelityStatus,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    backend: String,
    build: Variant,
    mode: String,
    #[serde(deserialize_with = "Option::deserialize")]
    draft: Option<DraftTier>,
    #[serde(deserialize_with = "Option::deserialize")]
    adapter_digest: Option<String>,
    #[serde(default)]
    fidelity_status: FidelityStatus,
    capabilities: Vec<String>,
    proofs: serde_json::Map<String, Value>,
}

fn hex(value: &Value, len: usize) -> bool {
    value.as_str().is_some_and(|v| {
        v.len() == len
            && v.bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    })
}

fn coordinate(link: &Value, receipt: bool, packed: bool) -> bool {
    link.as_object()
        .is_some_and(|obj| obj.len() == 5 + usize::from(receipt) + usize::from(packed))
        && ["run_id", "run_attempt", "artifact_id"]
            .iter()
            .all(|k| link[k].as_i64().is_some_and(|n| n > 0))
        && hex(&link["artifact_sha256"], 64)
        && hex(&link["source_sha"], 40)
        && (!receipt || hex(&link["receipt_sha256"], 64))
        && (!packed || link["request"].is_object())
}

fn packed_request(link: &Value, row: &Row) -> bool {
    let r = &link["request"];
    let placement = |name: &str| matches!(r[name].as_str(), Some("sequential" | "resident"));
    let policy = r["policy"].as_str().unwrap_or_default();
    let placement_ok = match row.backend.as_str() {
        "mlx" => match policy {
            "glimmer-quant-native-mlx-nax-v1" | "glimmer-quant-native-mlx-nax-cv-validation-v1" => {
                true
            }
            "glimmer-quant-native-mlx-nax-staged-v1"
            | "glimmer-quant-native-mlx-nax-cv-validation-staged-v1" => {
                row.build != Variant::MlxQ8
                    && r["layer_residency"] == "sequential"
                    && r["offload_policy"] == "sequential"
            }
            "glimmer-quant-native-mlx-nax-q8-staged-v3"
            | "glimmer-quant-native-mlx-nax-cv-validation-q8-staged-v3" => {
                row.build == Variant::MlxQ8
                    && r["layer_residency"] == "sequential"
                    && r["offload_policy"] == "sequential"
            }
            "glimmer-quant-native-mlx-nax-packed-resident-v1"
            | "glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1" => {
                row.build == Variant::Int4
                    && r["layer_residency"] == "resident"
                    && r["offload_policy"] == "resident"
            }
            "glimmer-quant-native-mlx-nax-q8-resident-v3"
            | "glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3" => {
                row.build == Variant::MlxQ8
                    && r["layer_residency"] == "resident"
                    && r["offload_policy"] == "resident"
            }
            _ => false,
        },
        "candle-cuda" => {
            matches!(
                policy,
                "glimmer-quant-native-gpu0-v1" | "glimmer-quant-native-gpu1-v1"
            ) && (r["layer_residency"] != "sequential" || r["offload_policy"] == "sequential")
        }
        _ => false,
    };
    // The step check decides these modes, so their request names no v2 limits.
    // Every other packed proof may name them, and v1 limits apply without them.
    let step_checked = row.build == Variant::Int4
        && (row.backend == "mlx" || matches!(row.mode.as_str(), "w4a8-q4kv" | "w4a8-bf16kv"));
    let limits = r.get("limits_reference");
    let limits_ok = limits.is_none_or(|v| !step_checked && coordinate(v, false, false));
    let local = r.get("materialization");
    let local_ok = local.is_none_or(|v| {
        v == "verified-local-int4-v1" && policy == "glimmer-quant-native-mlx-nax-packed-resident-v1"
    });
    // Every other field is checked by name below, so the count refuses unknown ones.
    let fields_ok = limits_ok
        && local_ok
        && r.as_object().is_some_and(|o| {
            o.len() == 11 + usize::from(limits.is_some()) + usize::from(local.is_some())
        });
    fields_ok
        && r["selection"] == "glimmer-quant-native"
        && r["download_missing"] == true
        && r["source_sha"] == link["source_sha"]
        && r["backend"] == row.backend
        && r["mode"] == row.mode
        && r["build"] == serde_json::to_value(row.build).expect("variant")
        && placement("layer_residency")
        && placement("offload_policy")
        && placement_ok
        && coordinate(&r["bf16_reference"], false, false)
        && coordinate(&r["quant_reference"], false, false)
}

impl Row {
    fn key(&self) -> Option<Key> {
        let backend = match self.backend.as_str() {
            "mlx" => DecodeBackend::Mlx,
            "candle-cuda" => DecodeBackend::CandleCuda,
            _ => return None,
        };
        let (_, _, mode) = MODES
            .iter()
            .find(|(v, name, _)| *v == self.build && *name == self.mode)?;
        let origin = DraftTier::for_target(self.build, backend).ok()?;
        if self.draft.is_some_and(|tier| tier != origin)
            || self
                .adapter_digest
                .as_deref()
                .is_some_and(|d| self.build.reference_adapter().ok() != Some(d))
        {
            return None;
        }
        let adapter = self.adapter_digest.is_some();
        let draft = self.draft.is_some();
        if self.fidelity_status == FidelityStatus::ReferenceParityOnly
            && !(backend == DecodeBackend::Mlx && self.build == Variant::MlxQ8 && adapter)
        {
            return None;
        }
        let optional = [("adapter", adapter), ("draft", draft)];
        if !self.capabilities.iter().map(String::as_str).eq(CAPS
            .into_iter()
            .chain(optional.iter().filter_map(|(k, v)| v.then_some(*k))))
            || !self.proofs.contains_key("native")
            || optional
                .iter()
                .any(|(k, v)| self.proofs.contains_key(*k) != *v)
        {
            return None;
        }
        for (kind, link) in &self.proofs {
            let packed = kind == "native" && self.build != Variant::Bf16;
            if !matches!(kind.as_str(), "native" | "adapter" | "draft" | "memory")
                || !coordinate(link, true, packed)
                || packed && !packed_request(link, self)
            {
                return None;
            }
        }
        Some(Key {
            backend,
            mode: *mode,
            draft,
            adapter,
        })
    }
}

fn parse(raw: &str) -> Option<Vec<QualifiedRow>> {
    peft::check_unique(raw).ok()?;
    let mut doc: Value = serde_json::from_str(raw).ok()?;
    if doc["schema_version"] != 1 || doc["license"] != "Apache-2.0" {
        return None;
    }
    for (key, bytes) in [
        (
            "base_manifest_sha256",
            include_str!("../../../../../release/glimmer-official-manifest.json"),
        ),
        (
            "draft_manifest_sha256",
            include_str!("../../../../../release/glimmer-draft-manifest.json"),
        ),
        (
            "supplemental_manifest_sha256",
            include_str!("../../../../../release/glimmer-supplemental-manifest.json"),
        ),
    ] {
        if doc[key] != format!("{:x}", Sha256::digest(bytes.as_bytes())) {
            return None;
        }
    }
    for (tier, variant) in [
        ("bf16", Variant::Bf16),
        ("int4", Variant::Int4),
        ("nvfp4", Variant::Nvfp4),
    ] {
        let adapter = &doc["adapters"][tier];
        let files = adapter["files"].as_array()?;
        if files.len() != 2 || adapter["digest"] != variant.reference_adapter().ok()? {
            return None;
        }
        for (file, name) in files
            .iter()
            .zip(["adapter_config.json", "adapter_model.safetensors"])
        {
            if file["path"] != format!("crates/llm/testdata/glimmer/peft/{tier}/{name}")
                || !hex(&file["sha256"], 64)
                || file["size"].as_u64().unwrap_or_default() == 0
            {
                return None;
            }
        }
        if crate::adapter::canonical_adapter_digest(
            files[0]["sha256"].as_str()?,
            files[1]["sha256"].as_str()?,
        )
        .ok()?
            != adapter["digest"]
        {
            return None;
        }
    }
    let rows: Vec<Row> = serde_json::from_value(doc.get_mut("qualifications")?.take()).ok()?;
    // A native proof counts per arithmetic mode, memory per loaded weight
    // set, and components per exact combination.
    // Reusing a paired receipt for both components is valid only on that row.
    #[derive(PartialEq)]
    enum Scope {
        Native(DecodeBackend, Mode),
        Memory(DecodeBackend, Variant, bool, bool),
        Combination(Key),
    }
    let mut artifacts = std::collections::HashMap::new();
    let mut keys = Vec::new();
    for row in &rows {
        let key = row.key()?;
        if keys.iter().any(|entry: &QualifiedRow| entry.key == key) {
            return None;
        }
        for (kind, link) in &row.proofs {
            let scope = match kind.as_str() {
                "native" => Scope::Native(key.backend, key.mode),
                "memory" => Scope::Memory(key.backend, row.build, key.draft, key.adapter),
                _ => Scope::Combination(key),
            };
            let id = link["artifact_id"].as_i64()?;
            if artifacts
                .get(&id)
                .is_some_and(|(prior, data)| prior != &scope || *data != link)
            {
                return None;
            }
            artifacts.insert(id, (scope, link));
        }
        keys.push(QualifiedRow {
            key,
            fidelity: row.fidelity_status,
        });
    }
    Some(keys)
}
static QUALIFIED: LazyLock<Option<Vec<QualifiedRow>>> = LazyLock::new(|| parse(EVIDENCE));

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingRow {
    backend: String,
    base: Value,
    reference_receipt_sha256: Value,
    proofs: serde_json::Map<String, Value>,
}

fn parse_training(raw: &str) -> Option<Vec<DecodeBackend>> {
    let serving = parse(raw)?;
    let mut doc: Value = serde_json::from_str(raw).ok()?;
    let expected_base =
        serde_json::to_value(crate::training::TrainingBaseSpec::official_glimmer()).ok()?;
    let rows: Vec<TrainingRow> =
        serde_json::from_value(doc.get_mut("training_qualifications")?.take()).ok()?;
    let mut artifact_ids = std::collections::HashSet::new();
    for row in doc["qualifications"].as_array()? {
        for proof in row["proofs"].as_object()?.values() {
            artifact_ids.insert(proof["artifact_id"].as_i64()?);
        }
    }
    let mut backends = Vec::new();
    for row in rows {
        let backend = match row.backend.as_str() {
            "mlx" => DecodeBackend::Mlx,
            "candle-cuda" => DecodeBackend::CandleCuda,
            _ => return None,
        };
        if backends.contains(&backend)
            || row.base != expected_base
            || !hex(&row.reference_receipt_sha256, 64)
            || row.proofs.len() != 3
            || !serving.iter().any(|entry| {
                entry.key
                    == Key {
                        backend,
                        mode: Mode::Bf16,
                        draft: false,
                        adapter: true,
                    }
                    && entry.fidelity == FidelityStatus::NativeFidelity
            })
            || !serving.iter().any(|entry| {
                entry.key
                    == Key {
                        backend,
                        mode: Mode::Bf16,
                        draft: false,
                        adapter: false,
                    }
                    && entry.fidelity == FidelityStatus::NativeFidelity
            })
        {
            return None;
        }
        for mode in ["numerical", "supervised", "grpo"] {
            let proof = row.proofs.get(mode)?;
            if !coordinate(proof, true, false)
                || !artifact_ids.insert(proof["artifact_id"].as_i64()?)
            {
                return None;
            }
        }
        backends.push(backend);
    }
    Some(backends)
}

static TRAINING_QUALIFIED: LazyLock<Option<Vec<DecodeBackend>>> =
    LazyLock::new(|| parse_training(EVIDENCE));

/// Admit a native supervised or GRPO Glimmer job only for an exact backend
/// whose official BF16 training qualification is recorded.
/// Proof builds use their dedicated internal test entry points.
pub fn require_training(backend: DecodeBackend) -> Result<()> {
    if TRAINING_QUALIFIED
        .as_ref()
        .is_some_and(|rows| rows.contains(&backend))
    {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "Glimmer {backend:?} BF16 training requires native qualification"
    )))
}

/// Return the recorded fidelity tier of a Glimmer combination, distinguishing
/// native-to-BF16 fidelity from reference-parity-only historical evidence.
pub fn fidelity(
    backend: DecodeBackend,
    mode: Mode,
    draft: bool,
    adapter: bool,
) -> Option<FidelityStatus> {
    let (variant, _, _) = MODES.iter().find(|(_, _, m)| *m == mode)?;
    variant.check_backend(backend).ok()?;
    let key = Key {
        backend,
        mode,
        draft,
        adapter,
    };
    if let Some(entry) = QUALIFIED
        .as_ref()
        .and_then(|rows| rows.iter().find(|entry| entry.key == key))
    {
        return Some(entry.fidelity);
    }
    (mode == Mode::Bf16 && !draft && !adapter).then_some(FidelityStatus::NativeFidelity)
}

/// Admit a combination that has at least reference-parity evidence (including
/// historical reference-parity-only rows) and return its exact fidelity tier.
pub fn require_reference_parity(
    backend: DecodeBackend,
    mode: Mode,
    draft: bool,
    adapter: bool,
) -> Result<FidelityStatus> {
    let (variant, _, _) = MODES
        .iter()
        .find(|(_, _, m)| *m == mode)
        .ok_or_else(|| Error::Unsupported(format!("invalid Glimmer mode {mode:?}")))?;
    variant.check_backend(backend)?;
    if cfg!(feature = "model-inference-proof") || (mode == Mode::Bf16 && !draft && !adapter) {
        return Ok(FidelityStatus::NativeFidelity);
    }
    let key = Key {
        backend,
        mode,
        draft,
        adapter,
    };
    let rows = QUALIFIED.as_ref().ok_or_else(|| {
        Error::Unsupported("invalid embedded Glimmer qualification evidence".into())
    })?;
    rows.iter()
        .find(|entry| entry.key == key)
        .map(|entry| entry.fidelity)
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "Glimmer {backend:?} {mode:?} draft={draft} adapter={adapter} requires native qualification"
            ))
        })
}

/// Require the exact loaded combination with native fidelity. Source
/// verification must still bind the original draft and adapter bytes.
/// BF16-origin adapters can be dynamic, QAD uses only its exact reference
/// digest. Evidence never transfers from an unadapted row or a different draft
/// configuration, and reference-parity-only rows cannot satisfy native fidelity.
pub fn require(backend: DecodeBackend, mode: Mode, draft: bool, adapter: bool) -> Result<()> {
    match require_reference_parity(backend, mode, draft, adapter)? {
        FidelityStatus::NativeFidelity => Ok(()),
        FidelityStatus::ReferenceParityOnly => Err(Error::Unsupported(format!(
            "Glimmer {backend:?} {mode:?} draft={draft} adapter={adapter} has reference-parity-only qualification and does not satisfy native BF16 fidelity"
        ))),
    }
}

/// Source validation runs without a backend. Providers must additionally call
/// require for their exact mode and combination before allocating the model.
pub(crate) fn has_adapter(variant: Variant) -> bool {
    cfg!(feature = "model-inference-proof")
        || QUALIFIED.as_ref().is_some_and(|rows| {
            rows.iter().any(|entry| {
                entry.key.adapter
                    && entry.fidelity == FidelityStatus::NativeFidelity
                    && MODES
                        .iter()
                        .any(|(v, _, m)| *v == variant && *m == entry.key.mode)
            })
        })
}

#[cfg(test)]
mod tests;
