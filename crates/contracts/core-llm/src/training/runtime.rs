//! Pure-Rust supervised LoRA training runtime contracts: cooperative cancellation,
//! deterministic resumable RNG cursor (`splitmix64-v1`), AdamW moment safetensors codec,
//! supervised dataset-vs-job validation, and checkpoint/resume directory binding (`SW-7297`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::adapter::{
    canonical_adapter_digest, inspect_safetensors_header_bytes, SafetensorsDType,
};

use super::checkpoint::{
    ensure_disjoint_artifact_dirs, write_cancelled_resume, CommittedResumeReceipt,
    ResumeWriteInput, RngResumeState, ValidatedResumeBundle,
};
use super::interchange::{DatasetSplitKind, SupervisedDatasetBundle, ValidatedSupervisedBundle};
use super::job::{NativeTrainingJobSpec, TrainingObjectiveKind};
use super::peft_export::{encode_safetensors, PeftExportReceipt, SafetensorsWriteEntry};
use super::{
    normalize_sha256_hex, normalize_sha256_ref, sha256_file_hex, TrainingBaseFamily,
    TrainingContractError, TrustedRolloutPermissionAuthority, NATIVE_RESUME_STATE_SCHEMA_VERSION,
};

/// Canonical RNG stream identifier recorded in `resume_state.json`.
pub const TRAINING_RNG_STREAM_VERSION: &str = "splitmix64-v1";

/// Prefix for AdamW first-moment tensors inside `optimizer_state.safetensors`.
pub const ADAMW_M_PREFIX: &str = "m.";

/// Prefix for AdamW second-moment tensors inside `optimizer_state.safetensors`.
pub const ADAMW_V_PREFIX: &str = "v.";

/// Prefix for lossless F32 master LoRA parameter tensors inside `optimizer_state.safetensors`.
pub const ADAMW_MASTER_PREFIX: &str = "master.";

/// Cooperative cancellation handle checked between microbatches and before optimizer commits.
#[derive(Clone, Debug, Default)]
pub struct TrainingCancelFlag {
    cancelled: Arc<AtomicBool>,
}

impl TrainingCancelFlag {
    /// Create an uncancelled flag.
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Share this job's cancellation signal with the ordinary model loader.
    /// Install it for the duration of loading via [`crate::install_load_cancel`].
    pub fn as_load_cancel(&self) -> crate::CancelFlag {
        crate::CancelFlag::from_arc(Arc::clone(&self.cancelled))
    }

    /// Signal cooperative cancellation to any running job holding a clone of this flag.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Return `true` if cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Return `Err(TrainingContractError::Cancelled { stage })` when cancelled.
    pub fn check(&self, stage: &str) -> Result<(), TrainingContractError> {
        if self.is_cancelled() {
            return Err(TrainingContractError::Cancelled {
                stage: stage.to_string(),
            });
        }
        Ok(())
    }
}

/// Deterministic stateless SplitMix64 RNG cursor backed directly by [`RngResumeState`].
///
/// Every draw depends strictly on `(seed, draw_counter)`, so resuming from any committed
/// [`RngResumeState`] yields the bit-for-bit identical sequence of draws as an uninterrupted run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingRngCursor {
    seed: u64,
    step_cursor: u64,
    draw_counter: u64,
}

impl TrainingRngCursor {
    /// Create a fresh deterministic RNG cursor at `step_cursor = 0, draw_counter = 0`.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            step_cursor: 0,
            draw_counter: 0,
        }
    }

    /// Restore an RNG cursor from a persisted [`RngResumeState`], refusing unknown stream versions.
    pub fn from_resume(state: &RngResumeState) -> Result<Self, TrainingContractError> {
        state.validate()?;
        if state.stream_version.trim() != TRAINING_RNG_STREAM_VERSION {
            return Err(TrainingContractError::InvalidField {
                field: "rng_state.stream_version".to_string(),
                reason: format!(
                    "unsupported RNG stream_version `{}` (expected `{TRAINING_RNG_STREAM_VERSION}`)",
                    state.stream_version
                ),
            });
        }
        Ok(Self {
            seed: state.seed,
            step_cursor: state.step_cursor,
            draw_counter: state.draw_counter,
        })
    }

    /// Snapshot the current cursor into a serializable [`RngResumeState`].
    pub fn state(&self) -> RngResumeState {
        RngResumeState {
            seed: self.seed,
            step_cursor: self.step_cursor,
            draw_counter: self.draw_counter,
            stream_version: TRAINING_RNG_STREAM_VERSION.to_string(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn step_cursor(&self) -> u64 {
        self.step_cursor
    }

    pub fn draw_counter(&self) -> u64 {
        self.draw_counter
    }

    /// Record the committed training step cursor (`step` after step completion).
    pub fn set_step_cursor(&mut self, step: u64) {
        self.step_cursor = step;
    }

    /// Draw the next deterministic `u64`, incrementing `draw_counter` by 1.
    pub fn next_u64(&mut self) -> u64 {
        let index = self.draw_counter;
        self.draw_counter = self.draw_counter.wrapping_add(1);
        splitmix64_at(self.seed, index)
    }

    /// Draw an unbiased uniform index in `0..upper` using rejection sampling over [`Self::next_u64`].
    ///
    /// Returns `0` when `upper == 0`. When `upper == 1`, still consumes one draw so `draw_counter`
    /// advances deterministically across dataset sizes.
    pub fn next_usize_bound(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        if upper == 1 {
            let _ = self.next_u64();
            return 0;
        }
        let bound = upper as u64;
        let zone = u64::MAX - (u64::MAX % bound);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % bound) as usize;
            }
        }
    }

    /// Draw `count` deterministic dataset indices in `0..dataset_len`, advancing `draw_counter`.
    pub fn select_indices(&mut self, dataset_len: usize, count: usize) -> Vec<usize> {
        if dataset_len == 0 || count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.next_usize_bound(dataset_len));
        }
        out
    }
}

#[inline]
fn splitmix64_at(seed: u64, draw_index: u64) -> u64 {
    let mut z = seed
        .wrapping_add(draw_index.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// First and second AdamW moments (`m`, `v`) in F32 for one LoRA parameter tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamWMomentEntry {
    pub param_key: String,
    pub shape: Vec<usize>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

/// Decoded and verified AdamW optimizer state from `optimizer_state.safetensors`, including
/// optional lossless F32 master LoRA parameters (`master.<param_key>`) when persisted alongside
/// the moments.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAdamWState {
    pub optimizer_step: u32,
    pub moments: BTreeMap<String, AdamWMomentEntry>,
    pub master_params: Option<BTreeMap<String, Vec<f32>>>,
}

/// Encode F32 AdamW first and second moments into deterministic `.safetensors` bytes.
///
/// Tensor naming convention:
/// - `m.<param_key>` (F32, exact shape)
/// - `v.<param_key>` (F32, exact shape)
///
/// Metadata records `optimizer_type = "adamw"`, `optimizer_step = "<step>"`, and
/// `schema_version = "sceneworks.llm_lora_resume.v1"`.
pub fn encode_adamw_state_safetensors(
    optimizer_step: u32,
    entries: &[AdamWMomentEntry],
) -> Result<Vec<u8>, TrainingContractError> {
    encode_adamw_state_with_master_params_safetensors(optimizer_step, entries, None)
}

/// Encode F32 AdamW first and second moments — and, when provided, lossless F32 master LoRA
/// parameters — into deterministic `optimizer_state.safetensors` bytes.
///
/// Tensor naming convention:
/// - `m.<param_key>` (F32, exact shape)
/// - `v.<param_key>` (F32, exact shape)
/// - `master.<param_key>` (F32, exact shape; present for every parameter when `master_params` is
///   `Some`, with metadata `has_master_params = "true"`)
///
/// Storing lossless F32 master weights inside the disjoint resume bundle allows serving PEFT
/// exports to use `BF16` without losing sub-BF16 F32 master precision across checkpoint resume.
pub fn encode_adamw_state_with_master_params_safetensors(
    optimizer_step: u32,
    entries: &[AdamWMomentEntry],
    master_params: Option<&BTreeMap<String, Vec<f32>>>,
) -> Result<Vec<u8>, TrainingContractError> {
    if entries.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: "optimizer_state.entries".to_string(),
            reason: "AdamW optimizer state must contain at least one parameter entry".to_string(),
        });
    }

    let mut seen_keys = BTreeSet::new();
    let per_param_tensors = if master_params.is_some() { 3 } else { 2 };
    let mut write_entries = Vec::with_capacity(entries.len() * per_param_tensors);

    for entry in entries {
        let key = entry.param_key.trim();
        if key.is_empty() || key != entry.param_key {
            return Err(TrainingContractError::InvalidField {
                field: "optimizer_state.param_key".to_string(),
                reason: format!("invalid AdamW parameter key `{}`", entry.param_key),
            });
        }
        if !seen_keys.insert(key.to_string()) {
            return Err(TrainingContractError::InvalidField {
                field: "optimizer_state.param_key".to_string(),
                reason: format!("duplicate AdamW parameter key `{key}`"),
            });
        }
        let expected_elems = checked_shape_elems(&entry.shape, key)?;
        if entry.m.len() != expected_elems {
            return Err(TrainingContractError::InvalidField {
                field: format!("{ADAMW_M_PREFIX}{key}"),
                reason: format!(
                    "first moment length {} disagrees with shape {:?} ({expected_elems} elems)",
                    entry.m.len(),
                    entry.shape
                ),
            });
        }
        if entry.v.len() != expected_elems {
            return Err(TrainingContractError::InvalidField {
                field: format!("{ADAMW_V_PREFIX}{key}"),
                reason: format!(
                    "second moment length {} disagrees with shape {:?} ({expected_elems} elems)",
                    entry.v.len(),
                    entry.shape
                ),
            });
        }

        let m_bytes = encode_finite_f32_le(&entry.m, &format!("{ADAMW_M_PREFIX}{key}"), false)?;
        let v_bytes = encode_finite_f32_le(&entry.v, &format!("{ADAMW_V_PREFIX}{key}"), true)?;

        write_entries.push(SafetensorsWriteEntry {
            name: format!("{ADAMW_M_PREFIX}{key}"),
            dtype: SafetensorsDType::F32,
            shape: entry.shape.clone(),
            bytes: m_bytes,
        });
        write_entries.push(SafetensorsWriteEntry {
            name: format!("{ADAMW_V_PREFIX}{key}"),
            dtype: SafetensorsDType::F32,
            shape: entry.shape.clone(),
            bytes: v_bytes,
        });

        if let Some(master_map) = master_params {
            let master_vals =
                master_map
                    .get(key)
                    .ok_or_else(|| TrainingContractError::InvalidField {
                        field: format!("{ADAMW_MASTER_PREFIX}{key}"),
                        reason: format!("missing F32 master parameter entry for `{key}`"),
                    })?;
            if master_vals.len() != expected_elems {
                return Err(TrainingContractError::InvalidField {
                    field: format!("{ADAMW_MASTER_PREFIX}{key}"),
                    reason: format!(
                        "master parameter length {} disagrees with shape {:?} ({expected_elems} elems)",
                        master_vals.len(),
                        entry.shape
                    ),
                });
            }
            let master_bytes =
                encode_finite_f32_le(master_vals, &format!("{ADAMW_MASTER_PREFIX}{key}"), false)?;
            write_entries.push(SafetensorsWriteEntry {
                name: format!("{ADAMW_MASTER_PREFIX}{key}"),
                dtype: SafetensorsDType::F32,
                shape: entry.shape.clone(),
                bytes: master_bytes,
            });
        }
    }

    if let Some(master_map) = master_params {
        for master_key in master_map.keys() {
            if !seen_keys.contains(master_key) {
                return Err(TrainingContractError::InvalidField {
                    field: format!("{ADAMW_MASTER_PREFIX}{master_key}"),
                    reason: format!(
                        "unexpected extra F32 master parameter key `{master_key}` without matching AdamW moments"
                    ),
                });
            }
        }
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("optimizer_type".to_string(), "adamw".to_string());
    metadata.insert("optimizer_step".to_string(), optimizer_step.to_string());
    metadata.insert(
        "schema_version".to_string(),
        NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
    );
    if master_params.is_some() {
        metadata.insert("has_master_params".to_string(), "true".to_string());
    }

    encode_safetensors(&write_entries, &metadata)
}

/// Fail-closed decoder for `optimizer_state.safetensors`.
///
/// Validates safetensors header bounds, `__metadata__` (`optimizer_type`, `schema_version`,
/// `optimizer_step`), exact F32 dtype, exact key coverage `{m.<k>, v.<k>}` (and
/// `{master.<k>}` when master parameters are recorded), exact tensor shapes, finite values, and
/// non-negative second moments (`v >= 0.0`), refusing NaN/Inf, negative `v`, missing/extra/partial
/// keys, mismatched shapes, or corrupted bytes.
pub fn decode_adamw_state_safetensors(
    bytes: &[u8],
    expected_shapes: &BTreeMap<String, Vec<usize>>,
    expected_optimizer_step: Option<u32>,
) -> Result<DecodedAdamWState, TrainingContractError> {
    if expected_shapes.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: "expected_shapes".to_string(),
            reason: "expected parameter shape table must not be empty".to_string(),
        });
    }

    let header = inspect_safetensors_header_bytes(bytes).map_err(|e| {
        TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!("invalid safetensors header: {e}"),
        }
    })?;

    match header.metadata.get("optimizer_type").map(String::as_str) {
        Some("adamw") => {}
        other => {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!(
                    "unexpected optimizer_type metadata `{other:?}` (expected `adamw`)"
                ),
            });
        }
    }
    match header.metadata.get("schema_version").map(String::as_str) {
        Some(v) if v == NATIVE_RESUME_STATE_SCHEMA_VERSION => {}
        Some(other) => {
            return Err(TrainingContractError::SchemaVersionMismatch {
                expected: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
                found: other.to_string(),
            });
        }
        None => {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: "missing `schema_version` metadata in optimizer_state.safetensors"
                    .to_string(),
            });
        }
    }
    let step_str = header.metadata.get("optimizer_step").ok_or_else(|| {
        TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: "missing `optimizer_step` metadata in optimizer_state.safetensors".to_string(),
        }
    })?;
    let optimizer_step =
        step_str
            .parse::<u32>()
            .map_err(|e| TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!("invalid `optimizer_step` metadata `{step_str}`: {e}"),
            })?;
    if let Some(expected) = expected_optimizer_step {
        if optimizer_step != expected {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!(
                    "optimizer_step metadata {optimizer_step} disagrees with resume_state optimizer_step {expected}"
                ),
            });
        }
    }

    let meta_has_master = match header.metadata.get("has_master_params").map(String::as_str) {
        Some("true") => true,
        Some("false") | None => false,
        Some(other) => {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!(
                    "invalid `has_master_params` metadata `{other}` (expected `true` or `false`)"
                ),
            });
        }
    };
    let any_master_key = header
        .tensors
        .keys()
        .any(|k| k.starts_with(ADAMW_MASTER_PREFIX));
    let expect_master_params = meta_has_master || any_master_key;

    let mut expected_tensor_keys = BTreeSet::new();
    for key in expected_shapes.keys() {
        expected_tensor_keys.insert(format!("{ADAMW_M_PREFIX}{key}"));
        expected_tensor_keys.insert(format!("{ADAMW_V_PREFIX}{key}"));
        if expect_master_params {
            expected_tensor_keys.insert(format!("{ADAMW_MASTER_PREFIX}{key}"));
        }
    }
    let actual_tensor_keys: BTreeSet<String> = header.tensors.keys().cloned().collect();
    if actual_tensor_keys != expected_tensor_keys {
        let missing: Vec<&String> = expected_tensor_keys
            .difference(&actual_tensor_keys)
            .take(5)
            .collect();
        let extra: Vec<&String> = actual_tensor_keys
            .difference(&expected_tensor_keys)
            .take(5)
            .collect();
        return Err(TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!(
                "optimizer tensor key mismatch: missing={missing:?}, extra={extra:?} (expected {} keys, found {})",
                expected_tensor_keys.len(),
                actual_tensor_keys.len()
            ),
        });
    }

    let data_base = usize::try_from(8u64 + header.header_len).map_err(|_| {
        TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: "safetensors header offset overflows usize".to_string(),
        }
    })?;
    let data_slice =
        bytes
            .get(data_base..)
            .ok_or_else(|| TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: "safetensors payload truncated before data section".to_string(),
            })?;

    let mut moments = BTreeMap::new();
    let mut master_params = if expect_master_params {
        Some(BTreeMap::new())
    } else {
        None
    };
    for (param_key, expected_shape) in expected_shapes {
        let m_key = format!("{ADAMW_M_PREFIX}{param_key}");
        let v_key = format!("{ADAMW_V_PREFIX}{param_key}");
        let m = decode_f32_tensor(&header, data_slice, &m_key, expected_shape, false)?;
        let v = decode_f32_tensor(&header, data_slice, &v_key, expected_shape, true)?;
        moments.insert(
            param_key.clone(),
            AdamWMomentEntry {
                param_key: param_key.clone(),
                shape: expected_shape.clone(),
                m,
                v,
            },
        );
        if let Some(master_map) = &mut master_params {
            let master_key = format!("{ADAMW_MASTER_PREFIX}{param_key}");
            let master_vals =
                decode_f32_tensor(&header, data_slice, &master_key, expected_shape, false)?;
            master_map.insert(param_key.clone(), master_vals);
        }
    }

    Ok(DecodedAdamWState {
        optimizer_step,
        moments,
        master_params,
    })
}

/// Verify that lossless F32 master LoRA parameter values (`master.<param_key>` in
/// `optimizer_state.safetensors`) match the serving PEFT adapter tensor (`adapter_model.safetensors`)
/// when cast to `peft_dtype`, failing closed on any mismatch or non-finite element.
pub fn verify_master_matches_peft_values(
    param_key: &str,
    master_f32: &[f32],
    peft_f32: &[f32],
    peft_dtype: SafetensorsDType,
) -> Result<(), TrainingContractError> {
    if master_f32.len() != peft_f32.len() {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!(
                "master parameter `{param_key}` length {} disagrees with PEFT tensor length {}",
                master_f32.len(),
                peft_f32.len()
            ),
        });
    }
    for (idx, (&m, &p)) in master_f32.iter().zip(peft_f32.iter()).enumerate() {
        if !m.is_finite() || !p.is_finite() {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!(
                    "non-finite value comparing master `{param_key}` ({m}) to PEFT ({p}) at index {idx}"
                ),
            });
        }
        let matches = match peft_dtype {
            SafetensorsDType::F32 => m.to_bits() == p.to_bits() || (m == 0.0 && p == 0.0),
            SafetensorsDType::BF16 => {
                let m_bf16 = half::bf16::from_f32(m);
                let p_bf16 = half::bf16::from_f32(p);
                m_bf16.to_bits() == p_bf16.to_bits()
                    || (m_bf16.to_f32() == 0.0 && p_bf16.to_f32() == 0.0)
            }
            SafetensorsDType::F16 => {
                let m_f16 = half::f16::from_f32(m);
                let p_f16 = half::f16::from_f32(p);
                m_f16.to_bits() == p_f16.to_bits()
                    || (m_f16.to_f32() == 0.0 && p_f16.to_f32() == 0.0)
            }
        };
        if !matches {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!(
                    "master parameter `{param_key}` at index {idx} ({m}) disagrees with PEFT {} value ({p})",
                    peft_dtype.as_str()
                ),
            });
        }
    }
    Ok(())
}

fn checked_shape_elems(shape: &[usize], name: &str) -> Result<usize, TrainingContractError> {
    if shape.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: name.to_string(),
            reason: "tensor shape must be non-empty".to_string(),
        });
    }
    let mut elems = 1usize;
    for &dim in shape {
        if dim == 0 {
            return Err(TrainingContractError::InvalidField {
                field: name.to_string(),
                reason: format!("tensor shape {shape:?} contains zero dimension"),
            });
        }
        elems = elems
            .checked_mul(dim)
            .ok_or_else(|| TrainingContractError::InvalidField {
                field: name.to_string(),
                reason: format!("tensor shape {shape:?} overflows usize"),
            })?;
    }
    Ok(elems)
}

fn encode_finite_f32_le(
    vals: &[f32],
    name: &str,
    require_non_negative: bool,
) -> Result<Vec<u8>, TrainingContractError> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: name.to_string(),
                reason: format!("non-finite f32 value {v} at index {idx}"),
            });
        }
        if require_non_negative && v < 0.0 {
            return Err(TrainingContractError::InvalidField {
                field: name.to_string(),
                reason: format!("negative second-moment f32 value {v} at index {idx}"),
            });
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn decode_f32_tensor(
    header: &crate::adapter::SafetensorsHeader,
    data_slice: &[u8],
    key: &str,
    expected_shape: &[usize],
    require_non_negative: bool,
) -> Result<Vec<f32>, TrainingContractError> {
    let meta = header
        .tensors
        .get(key)
        .ok_or_else(|| TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!("missing tensor `{key}`"),
        })?;
    if meta.dtype != SafetensorsDType::F32 {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!(
                "tensor `{key}` has dtype {}, expected F32",
                meta.dtype.as_str()
            ),
        });
    }
    if meta.shape.as_slice() != expected_shape {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!(
                "tensor `{key}` shape {:?} disagrees with expected shape {expected_shape:?}",
                meta.shape
            ),
        });
    }
    let start = usize::try_from(meta.data_offsets[0]).map_err(|_| {
        TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!("tensor `{key}` start offset overflows usize"),
        }
    })?;
    let end = usize::try_from(meta.data_offsets[1]).map_err(|_| {
        TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!("tensor `{key}` end offset overflows usize"),
        }
    })?;
    let raw =
        data_slice
            .get(start..end)
            .ok_or_else(|| TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!("tensor `{key}` offsets [{start}, {end}] exceed payload"),
            })?;
    if raw.len() % 4 != 0 {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: "optimizer_state.safetensors".to_string(),
            reason: format!(
                "tensor `{key}` byte length {} is not a multiple of 4",
                raw.len()
            ),
        });
    }
    let mut vals = Vec::with_capacity(raw.len() / 4);
    for (idx, chunk) in raw.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!("tensor `{key}` contains non-finite value {v} at index {idx}"),
            });
        }
        if require_non_negative && v < 0.0 {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: "optimizer_state.safetensors".to_string(),
                reason: format!(
                    "tensor `{key}` contains negative second-moment value {v} at index {idx}"
                ),
            });
        }
        vals.push(v);
    }
    Ok(vals)
}

/// Pair of committed PEFT and resume directories used to resume a training job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumeSource {
    pub peft_dir: PathBuf,
    pub resume_dir: PathBuf,
}

/// Runtime options controlling output directories, checkpoint cadence, resume source, export dtype,
/// and cooperative cancellation for a native supervised LoRA job.
#[derive(Clone, Debug)]
pub struct SupervisedJobOptions {
    /// Separated PEFT export directory (`adapter_config.json` + `adapter_model.safetensors` ONLY).
    pub peft_output_dir: PathBuf,
    /// Disjoint resume directory (`resume_state.json`, `optimizer_state.safetensors`,
    /// `policy_state.json`, `complete.json`).
    pub resume_output_dir: PathBuf,
    /// Optional committed checkpoint to resume from.
    pub resume_from: Option<ResumeSource>,
    /// When `> 0`, commit an intermediate PEFT + resume checkpoint at every multiple of this many
    /// optimizer steps (in addition to the final checkpoint at `job.max_steps`).
    pub checkpoint_every_steps: u32,
    /// Safetensors dtype for exported PEFT adapter weights (`F32` or `BF16` only).
    pub export_dtype: SafetensorsDType,
    /// Cooperative cancellation flag checked between microbatches and before parameter commits.
    pub cancel: TrainingCancelFlag,
}

impl SupervisedJobOptions {
    /// Validate directory disjointness and export dtype before any weights or state are opened.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        ensure_disjoint_artifact_dirs(&self.peft_output_dir, &self.resume_output_dir)?;
        if !matches!(
            self.export_dtype,
            SafetensorsDType::F32 | SafetensorsDType::BF16
        ) {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "supervised PEFT export_dtype must be F32 or BF16, got {}",
                    self.export_dtype.as_str()
                ),
            });
        }
        if let Some(src) = &self.resume_from {
            ensure_disjoint_artifact_dirs(&src.peft_dir, &src.resume_dir)?;
            ensure_disjoint_artifact_dirs(&src.peft_dir, &self.peft_output_dir)?;
            ensure_disjoint_artifact_dirs(&src.peft_dir, &self.resume_output_dir)?;
            ensure_disjoint_artifact_dirs(&src.resume_dir, &self.peft_output_dir)?;
            ensure_disjoint_artifact_dirs(&src.resume_dir, &self.resume_output_dir)?;
        }
        Ok(())
    }
}

/// One validated, loss-masked causal sequence admitted for supervised LoRA training.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedSupervisedSequence {
    pub example_id: String,
    pub token_ids: Vec<u32>,
    pub loss_mask: Vec<u8>,
    pub supervised_tokens: usize,
}

/// Alias for one validated supervised training sample.
pub type SupervisedTrainingSample = ValidatedSupervisedSequence;

/// Validated supervised job plan binding a [`NativeTrainingJobSpec`] and
/// [`SupervisedDatasetBundle`] together before backend execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupervisedJobPlan {
    pub job_identity_digest: String,
    pub dataset: ValidatedSupervisedBundle,
    pub sequences: Vec<ValidatedSupervisedSequence>,
    pub max_observed_seq_len: usize,
}

impl SupervisedJobPlan {
    /// Validate `job` and `dataset` together and construct an executable [`SupervisedJobPlan`].
    pub fn build(
        job: &NativeTrainingJobSpec,
        dataset: &SupervisedDatasetBundle,
    ) -> Result<Self, TrainingContractError> {
        Self::build_inner(job, dataset, None)
    }

    /// Require an independently authorized manifest and exact canonical bundle.
    /// Glimmer and Nano callers must use this entry point, including after resume.
    pub fn build_authorized(
        job: &NativeTrainingJobSpec,
        dataset: &SupervisedDatasetBundle,
        authority: &TrustedRolloutPermissionAuthority,
    ) -> Result<Self, TrainingContractError> {
        Self::build_inner(job, dataset, Some(authority))
    }

    fn build_inner(
        job: &NativeTrainingJobSpec,
        dataset: &SupervisedDatasetBundle,
        authority: Option<&TrustedRolloutPermissionAuthority>,
    ) -> Result<Self, TrainingContractError> {
        let (sequences, validated_dataset) = admit_supervised_dataset(job, dataset, authority)?;
        let job_identity_digest = job.identity_digest()?;
        let max_observed_seq_len = sequences
            .iter()
            .map(|s| s.token_ids.len())
            .max()
            .unwrap_or(0);
        Ok(Self {
            job_identity_digest,
            dataset: validated_dataset,
            sequences,
            max_observed_seq_len,
        })
    }
}

/// For Glimmer and Nano use [`SupervisedJobPlan::build_authorized`] with a trusted authority.
/// Validate a [`SupervisedDatasetBundle`] against a [`NativeTrainingJobSpec`], returning every
/// admitted sequence ready for causal next-token masked cross-entropy training.
///
/// Enforces:
/// - `job.validate()` and `job.objective == TrainingObjectiveKind::SupervisedLora`
/// - `dataset.split == DatasetSplitKind::Training` (`SealedFinal` returns
///   `SealedFinalSplitForbidden`; `Development` is refused)
/// - `dataset.validate(Some(&job.template))` (permissions authorized & not quarantined, schema
///   version, unique IDs, template match, length >= 2, binary mask with >= 1 shifted target)
/// - `dataset.dataset_digest` matches `job.dataset_digest`
/// - every sequence length `<= job.max_seq_len` (and `>= 2`)
pub fn validate_supervised_dataset_for_job(
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
) -> Result<Vec<ValidatedSupervisedSequence>, TrainingContractError> {
    Ok(admit_supervised_dataset(job, dataset, None)?.0)
}

fn admit_supervised_dataset(
    job: &NativeTrainingJobSpec,
    dataset: &SupervisedDatasetBundle,
    authority: Option<&TrustedRolloutPermissionAuthority>,
) -> Result<(Vec<ValidatedSupervisedSequence>, ValidatedSupervisedBundle), TrainingContractError> {
    job.validate()?;
    if job.objective != TrainingObjectiveKind::SupervisedLora {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: format!(
                "supervised LoRA runner requires objective `supervised_lora`, got `{:?}`",
                job.objective
            ),
        });
    }
    match dataset.split {
        DatasetSplitKind::Training => {}
        DatasetSplitKind::SealedFinal => {
            return Err(TrainingContractError::SealedFinalSplitForbidden);
        }
        DatasetSplitKind::Development => {
            return Err(TrainingContractError::PermissionDenied {
                reason: "dataset split `development` is not permitted for training; only `training` split is admitted".to_string(),
            });
        }
    }

    if job.base.family == TrainingBaseFamily::NemoChonkNano
        && job.producer_revision != dataset.producer_revision
    {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: "Nano supervised producer differs from job".into(),
        });
    }
    let validated = dataset.validate(Some(&job.template))?;
    let expected_digest = normalize_sha256_ref("job.dataset_digest", &job.dataset_digest)?;
    if validated.dataset_digest != expected_digest {
        return Err(TrainingContractError::ConflictingDatasetIdentity {
            expected: expected_digest,
            found: validated.dataset_digest,
        });
    }

    if let Some(authority) = authority {
        authority.verify(
            &validated.dataset_manifest_digest,
            &validated.dataset_digest,
            &dataset.permissions,
        )?;
    } else if matches!(
        job.base.family,
        TrainingBaseFamily::Glimmer | TrainingBaseFamily::NemoChonkNano
    ) {
        return Err(TrainingContractError::PermissionDenied {
            reason: format!(
                "{:?} requires trusted local training approval via SupervisedJobPlan::build_authorized",
                job.base.family
            ),
        });
    }

    let mut sequences = Vec::with_capacity(dataset.examples.len());
    for ex in &dataset.examples {
        let supervised_tokens = ex.validate()?;
        if job.base.family == TrainingBaseFamily::NemoChonkNano {
            super::nemochonk::validate_example(ex)?;
        }
        if job.base.family == TrainingBaseFamily::Glimmer {
            if let Some(reason) = super::interchange::glimmer_input_error(&ex.token_ids) {
                return Err(TrainingContractError::InvalidSupervisedExample {
                    example_id: ex.example_id.clone(),
                    reason: reason.into(),
                });
            }
        }
        if ex.token_ids.len() > job.max_seq_len {
            return Err(TrainingContractError::InvalidSupervisedExample {
                example_id: ex.example_id.clone(),
                reason: format!(
                    "sequence length {} exceeds job.max_seq_len {}",
                    ex.token_ids.len(),
                    job.max_seq_len
                ),
            });
        }
        sequences.push(ValidatedSupervisedSequence {
            example_id: ex.example_id.trim().to_string(),
            token_ids: ex.token_ids.clone(),
            loss_mask: ex.loss_mask.clone(),
            supervised_tokens,
        });
    }
    Ok((sequences, validated))
}

/// Terminal status of a supervised LoRA training job.
///
/// When cancellation fires before the first PEFT + resume checkpoint has been committed, no
/// partial or cancelled resume bundle is written to disk and the trainer returns
/// `Cancelled { last_committed_step: 0, cancelled_resume_dir: None }`. When at least one
/// checkpoint has been committed, the trainer records an atomic `CheckpointStatus::Cancelled`
/// marker referencing that exact last-committed snapshot under a unique sibling directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupervisedJobStatus {
    Completed,
    Cancelled {
        last_committed_step: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cancelled_resume_dir: Option<PathBuf>,
    },
}

/// Per-optimizer-step telemetry emitted by a native supervised LoRA trainer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupervisedStepRecord {
    pub step: u32,
    pub loss: f64,
    pub grad_norm: f64,
    pub clipped_grad_norm: f64,
    pub tokens: u64,
    pub rng_draw_counter: u64,
}

/// Complete audit report returned by both MLX and Candle native supervised LoRA trainers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupervisedJobReport {
    pub status: SupervisedJobStatus,
    pub job_identity_digest: String,
    pub steps_completed: u32,
    pub optimizer_steps_completed: u32,
    pub tokens_processed: u64,
    pub step_records: Vec<SupervisedStepRecord>,
    pub frozen_base_digest_before: String,
    pub frozen_base_digest_after: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peft_receipt: Option<PeftExportReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_receipt: Option<CommittedResumeReceipt>,
    pub memory_estimate_device_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_bytes: Option<u64>,
}

/// Compute disjoint `(peft_dir, resume_dir)` paths for committing step `step` of `max_steps`.
///
/// The final step (`step == max_steps`) writes directly to `(peft_output_dir, resume_output_dir)`.
/// Intermediate steps write to sibling directories (`<name>.step-000001`) so atomic no-overwrite
/// directory creation succeeds across multiple checkpoints without nesting or clobbering.
pub fn checkpoint_artifact_dirs(
    peft_output_dir: &Path,
    resume_output_dir: &Path,
    step: u32,
    max_steps: u32,
) -> Result<(PathBuf, PathBuf), TrainingContractError> {
    let (peft_dir, resume_dir) = if step == max_steps {
        (
            peft_output_dir.to_path_buf(),
            resume_output_dir.to_path_buf(),
        )
    } else {
        (
            sibling_suffixed_dir(
                peft_output_dir,
                &format!("step-{step:06}"),
                "peft_output_dir",
            )?,
            sibling_suffixed_dir(
                resume_output_dir,
                &format!("step-{step:06}"),
                "resume_output_dir",
            )?,
        )
    };
    ensure_disjoint_artifact_dirs(&peft_dir, &resume_dir)?;
    Ok((peft_dir, resume_dir))
}

/// Compute a sibling directory path for recording a `CheckpointStatus::Cancelled` marker without
/// ever overwriting an already-committed resume bundle or the final `resume_output_dir`.
pub fn cancelled_resume_dir_for(
    resume_output_dir: &Path,
    step: u32,
) -> Result<PathBuf, TrainingContractError> {
    sibling_suffixed_dir(
        resume_output_dir,
        &format!("cancelled-step-{step:06}"),
        "resume_output_dir",
    )
}

/// Atomically record a `CheckpointStatus::Cancelled` resume marker under a unique sibling
/// directory derived from `resume_output_dir` and `step`, avoiding directory collisions if a job
/// is cancelled more than once at the same `last_committed_step` against the same output path.
///
/// The first attempt uses [`cancelled_resume_dir_for`] (`<name>.cancelled-step-000001`). If that
/// sibling path already exists, subsequent attempts pick `<name>.cancelled-step-000001-2`,
/// `<name>.cancelled-step-000001-3`, etc.
pub fn write_cancelled_resume_unique(
    resume_output_dir: &Path,
    step: u32,
    job_spec: &NativeTrainingJobSpec,
    peft_receipt: &PeftExportReceipt,
    input: &ResumeWriteInput,
) -> Result<CommittedResumeReceipt, TrainingContractError> {
    const MAX_CANCELLED_DIR_ATTEMPTS: u32 = 10_000;
    for attempt in 1..=MAX_CANCELLED_DIR_ATTEMPTS {
        let candidate = if attempt == 1 {
            cancelled_resume_dir_for(resume_output_dir, step)?
        } else {
            sibling_suffixed_dir(
                resume_output_dir,
                &format!("cancelled-step-{step:06}-{attempt}"),
                "resume_output_dir",
            )?
        };
        if fs::symlink_metadata(&candidate).is_ok() {
            continue;
        }
        match write_cancelled_resume(&candidate, job_spec, peft_receipt, input) {
            Ok(receipt) => return Ok(receipt),
            Err(TrainingContractError::Io { .. }) if fs::symlink_metadata(&candidate).is_ok() => {
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    Err(TrainingContractError::Io {
        path: resume_output_dir.display().to_string(),
        reason: format!(
            "exhausted {MAX_CANCELLED_DIR_ATTEMPTS} unique cancelled resume directory suffixes for step {step}"
        ),
    })
}

/// Enforce supervised-trainer resume invariants on a validated [`ValidatedResumeBundle`]:
/// - `state.step < job.max_steps` (`InvalidJobSpec`)
/// - `state.optimizer_step == state.step` (`CorruptCheckpoint`)
/// - `state.rng_state.seed == job.seed` (`CorruptCheckpoint`)
/// - `state.rng_state.step_cursor == u64::from(state.step)` (`CorruptCheckpoint`)
pub fn validate_supervised_resume_invariants(
    bundle: &ValidatedResumeBundle,
    job: &NativeTrainingJobSpec,
) -> Result<(), TrainingContractError> {
    if bundle.state.step >= job.max_steps {
        return Err(TrainingContractError::InvalidJobSpec {
            reason: format!(
                "resume checkpoint step {} has already reached or exceeded job.max_steps {}",
                bundle.state.step, job.max_steps
            ),
        });
    }
    if bundle.state.optimizer_step != bundle.state.step {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "resume_state optimizer_step {} disagrees with step {}",
                bundle.state.optimizer_step, bundle.state.step
            ),
        });
    }
    if bundle.state.rng_state.seed != job.seed {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "resume_state rng_state.seed {} disagrees with job.seed {}",
                bundle.state.rng_state.seed, job.seed
            ),
        });
    }
    if bundle.state.rng_state.step_cursor != u64::from(bundle.state.step) {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: bundle.resume_dir.display().to_string(),
            reason: format!(
                "resume_state rng_state.step_cursor {} disagrees with step {}",
                bundle.state.rng_state.step_cursor, bundle.state.step
            ),
        });
    }
    Ok(())
}

fn sibling_suffixed_dir(
    base: &Path,
    suffix: &str,
    field: &str,
) -> Result<PathBuf, TrainingContractError> {
    let file_name = base
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| TrainingContractError::InvalidField {
            field: field.to_string(),
            reason: format!(
                "artifact directory `{}` must end in a valid UTF-8 directory name",
                base.display()
            ),
        })?;
    let parent = base.parent().unwrap_or_else(|| Path::new(""));
    Ok(parent.join(format!("{file_name}.{suffix}")))
}

/// Verify that `peft_dir` is a clean, symlink-free PEFT directory containing ONLY
/// `adapter_config.json` and `adapter_model.safetensors`, and that their streamed SHA-256 hashes
/// and canonical `adapter_digest` exactly match `bundle.state`.
pub fn verify_resume_peft_binding(
    peft_dir: &Path,
    bundle: &ValidatedResumeBundle,
) -> Result<PeftExportReceipt, TrainingContractError> {
    ensure_disjoint_artifact_dirs(peft_dir, &bundle.resume_dir)?;

    let dir_meta = fs::symlink_metadata(peft_dir).map_err(|e| {
        TrainingContractError::IncompleteCheckpoint {
            path: peft_dir.display().to_string(),
            reason: format!("resume PEFT directory missing or unreadable: {e}"),
        }
    })?;
    if dir_meta.file_type().is_symlink() {
        return Err(TrainingContractError::SymlinkNotAllowed {
            path: peft_dir.display().to_string(),
        });
    }
    if !dir_meta.is_dir() {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: peft_dir.display().to_string(),
            reason: "resume PEFT path is not a directory".to_string(),
        });
    }

    let mut present = BTreeSet::new();
    let entries = fs::read_dir(peft_dir).map_err(|e| TrainingContractError::Io {
        path: peft_dir.display().to_string(),
        reason: e.to_string(),
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| TrainingContractError::Io {
            path: peft_dir.display().to_string(),
            reason: e.to_string(),
        })?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| TrainingContractError::Io {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;
        if meta.file_type().is_symlink() {
            return Err(TrainingContractError::SymlinkNotAllowed {
                path: path.display().to_string(),
            });
        }
        if !meta.is_file() {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: path.display().to_string(),
                reason: "unexpected non-file entry inside PEFT directory".to_string(),
            });
        }
        let name = entry.file_name().into_string().map_err(|_| {
            TrainingContractError::CorruptCheckpoint {
                path: path.display().to_string(),
                reason: "non-UTF-8 filename inside PEFT directory".to_string(),
            }
        })?;
        present.insert(name);
    }

    let expected_files: BTreeSet<String> = [
        "adapter_config.json".to_string(),
        "adapter_model.safetensors".to_string(),
    ]
    .into_iter()
    .collect();
    if present != expected_files {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: peft_dir.display().to_string(),
            reason: format!(
                "PEFT directory entries {:?} must be exactly {:?}",
                present, expected_files
            ),
        });
    }

    let config_sha256 = sha256_file_hex(&peft_dir.join("adapter_config.json"))?;
    let weights_sha256 = sha256_file_hex(&peft_dir.join("adapter_model.safetensors"))?;
    let expected_cfg = normalize_sha256_hex(
        "resume_state.peft_config_sha256",
        &bundle.state.peft_config_sha256,
    )?;
    let expected_wts = normalize_sha256_hex(
        "resume_state.peft_weights_sha256",
        &bundle.state.peft_weights_sha256,
    )?;
    if config_sha256 != expected_cfg {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_cfg,
            found: config_sha256,
        });
    }
    if weights_sha256 != expected_wts {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_wts,
            found: weights_sha256,
        });
    }
    let adapter_digest =
        canonical_adapter_digest(&config_sha256, &weights_sha256).map_err(|e| {
            TrainingContractError::CorruptCheckpoint {
                path: peft_dir.display().to_string(),
                reason: e.to_string(),
            }
        })?;
    let expected_digest =
        normalize_sha256_ref("resume_state.adapter_digest", &bundle.state.adapter_digest)?;
    if adapter_digest != expected_digest {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_digest,
            found: adapter_digest,
        });
    }

    if bundle.state.base.family == TrainingBaseFamily::NemoChonkNano {
        super::nemochonk::check_resume_pair(peft_dir, bundle)?;
    }
    Ok(PeftExportReceipt {
        peft_dir: peft_dir.to_path_buf(),
        config_sha256,
        weights_sha256,
        adapter_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{QwenAdapterGeometry, QwenLayerKind, QwenLoraProjection};
    use crate::training::{
        write_committed_resume, write_peft_adapter, DataPermissionBinding, LoraTrainingSpec,
        OptimizerSpec, PeftExportConfig, PeftTensorPayload, PolicyResumeState, ResumeWriteInput,
        SupervisedExample, TaskIdentity, TemplateIdentity, TrainingBaseFamily, TrainingBaseSpec,
        TrainingDestinationKind, TrainingMetricsSnapshot, NATIVE_TRAINING_JOB_SCHEMA_VERSION,
        ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };

    fn hex_sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_template() -> TemplateIdentity {
        TemplateIdentity {
            tokenizer_sha256: hex_sha('1'),
            chat_template_sha256: hex_sha('2'),
            renderer_id: "qwen4_chat".to_string(),
            renderer_revision: "v1".to_string(),
        }
    }

    fn sample_task(id: &str) -> TaskIdentity {
        TaskIdentity {
            task_id: id.to_string(),
            case_identity: format!("case-{id}"),
            lineage_id: "lineage-1".to_string(),
            suite_id: "suite-1".to_string(),
            suite_revision: "rev-1".to_string(),
            grader_digest: hex_sha('3'),
            fixture_digest: hex_sha('4'),
            repo_state_digest: hex_sha('5'),
            harness_revision: "harness-1".to_string(),
            role_digest: hex_sha('6'),
            tool_schema_digest: hex_sha('7'),
        }
    }

    fn sample_permissions() -> DataPermissionBinding {
        DataPermissionBinding {
            training_authorized: true,
            derived_data_authorized: true,
            destination: TrainingDestinationKind::LocalNativeTraining,
            external_use_approved: false,
            permission_digest: hex_sha('8'),
            denied_or_quarantined: false,
        }
    }

    fn sample_dataset() -> SupervisedDatasetBundle {
        SupervisedDatasetBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "rev-test".to_string(),
            dataset_manifest_digest: hex_sha('a'),
            fixture_digest: hex_sha('b'),
            split: DatasetSplitKind::Training,
            permissions: sample_permissions(),
            examples: vec![
                SupervisedExample {
                    example_id: "ex-0".to_string(),
                    task: sample_task("t0"),
                    token_ids: vec![1, 2, 3, 4, 5],
                    loss_mask: vec![0, 0, 1, 1, 1],
                    template: sample_template(),
                },
                SupervisedExample {
                    example_id: "ex-1".to_string(),
                    task: sample_task("t1"),
                    token_ids: vec![6, 7, 8, 9],
                    loss_mask: vec![0, 1, 1, 1],
                    template: sample_template(),
                },
            ],
        }
    }

    fn sample_job(dataset_digest: String) -> NativeTrainingJobSpec {
        NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "job-supervised-1".to_string(),
            objective: TrainingObjectiveKind::SupervisedLora,
            base: TrainingBaseSpec::official_qwen4(),
            lora: LoraTrainingSpec {
                rank: 4,
                alpha: 8.0,
                use_rslora: false,
                target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
                target_parameters: vec![],
                rank_pattern: BTreeMap::new(),
                alpha_pattern: BTreeMap::new(),
                init_seed: 42,
            },
            template: sample_template(),
            dataset_digest,
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "rev-test".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
                grad_accum_steps: 2,
            },
            grpo: None,
            seed: 20261214,
            max_steps: 4,
            max_seq_len: 16,
            memory_budget_bytes: 16u64 << 30,
        }
    }

    #[test]
    fn cancel_flag_propagates_across_clones_and_maps_to_canceled_error() {
        let flag = TrainingCancelFlag::new();
        let clone = flag.clone();
        assert!(!flag.is_cancelled());
        flag.check("init").unwrap();

        clone.cancel();
        assert!(flag.is_cancelled());
        let err = flag.check("microbatch_1").unwrap_err();
        assert_eq!(
            err,
            TrainingContractError::Cancelled {
                stage: "microbatch_1".to_string(),
            }
        );
        let core_err: crate::Error = err.into();
        assert!(matches!(core_err, crate::Error::Canceled));
    }

    #[test]
    fn training_and_loading_share_the_same_cancel_signal() {
        let flag = TrainingCancelFlag::new();
        let loader = flag.as_load_cancel();
        assert!(Arc::ptr_eq(loader.as_arc(), &flag.cancelled));
        let _guard = crate::install_load_cancel(Some(loader));
        crate::check_load_canceled().unwrap();
        flag.cancel();
        assert!(matches!(
            crate::check_load_canceled(),
            Err(crate::Error::Canceled)
        ));
    }

    #[test]
    fn rng_cursor_resume_matches_uninterrupted_draws_exactly() {
        let mut full = TrainingRngCursor::new(987654321);
        let first_half = full.select_indices(17, 5);
        full.set_step_cursor(1);
        let checkpoint = full.state();
        assert_eq!(checkpoint.stream_version, TRAINING_RNG_STREAM_VERSION);
        assert_eq!(checkpoint.step_cursor, 1);
        assert_eq!(checkpoint.draw_counter, 5);
        let second_half_expected = full.select_indices(17, 9);
        let tail_u64_expected = (0..4).map(|_| full.next_u64()).collect::<Vec<_>>();

        let mut resumed = TrainingRngCursor::from_resume(&checkpoint).unwrap();
        assert_eq!(resumed.step_cursor(), 1);
        assert_eq!(resumed.draw_counter(), 5);
        let second_half_actual = resumed.select_indices(17, 9);
        let tail_u64_actual = (0..4).map(|_| resumed.next_u64()).collect::<Vec<_>>();

        assert_eq!(first_half.len(), 5);
        assert_eq!(second_half_actual, second_half_expected);
        assert_eq!(tail_u64_actual, tail_u64_expected);
        assert_eq!(resumed.draw_counter(), full.draw_counter());

        let bad_state = RngResumeState {
            stream_version: "pcg32-unknown".to_string(),
            ..checkpoint
        };
        assert!(matches!(
            TrainingRngCursor::from_resume(&bad_state),
            Err(TrainingContractError::InvalidField { field, .. })
                if field == "rng_state.stream_version"
        ));
    }

    #[test]
    fn adamw_state_safetensors_roundtrip_and_fail_closed_refusals() {
        let key_a = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight";
        let key_b = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight";
        let entries = vec![
            AdamWMomentEntry {
                param_key: key_a.to_string(),
                shape: vec![2, 3],
                m: vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
                v: vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            },
            AdamWMomentEntry {
                param_key: key_b.to_string(),
                shape: vec![4, 2],
                m: vec![1.0, -1.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75],
                v: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            },
        ];
        let mut expected_shapes = BTreeMap::new();
        expected_shapes.insert(key_a.to_string(), vec![2, 3]);
        expected_shapes.insert(key_b.to_string(), vec![4, 2]);

        let bytes = encode_adamw_state_safetensors(7, &entries).unwrap();
        let decoded = decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(7)).unwrap();
        assert_eq!(decoded.optimizer_step, 7);
        assert_eq!(decoded.moments[key_a], entries[0]);
        assert_eq!(decoded.moments[key_b], entries[1]);

        // Step mismatch refused.
        assert!(matches!(
            decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(8)),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Missing expected key refused.
        let mut extra_expected = expected_shapes.clone();
        extra_expected.insert("missing.weight".to_string(), vec![2, 2]);
        assert!(matches!(
            decode_adamw_state_safetensors(&bytes, &extra_expected, Some(7)),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Extra tensor in file refused.
        let mut fewer_expected = BTreeMap::new();
        fewer_expected.insert(key_a.to_string(), vec![2, 3]);
        assert!(matches!(
            decode_adamw_state_safetensors(&bytes, &fewer_expected, Some(7)),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Shape mismatch refused.
        let mut wrong_shape = expected_shapes.clone();
        wrong_shape.insert(key_a.to_string(), vec![3, 2]);
        assert!(matches!(
            decode_adamw_state_safetensors(&bytes, &wrong_shape, Some(7)),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Truncated bytes refused.
        assert!(matches!(
            decode_adamw_state_safetensors(&bytes[..bytes.len() - 4], &expected_shapes, Some(7)),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // NaN refused on encode.
        let mut nan_entries = entries.clone();
        nan_entries[0].m[2] = f32::NAN;
        assert!(matches!(
            encode_adamw_state_safetensors(7, &nan_entries),
            Err(TrainingContractError::InvalidField { .. })
        ));

        // Inf injected directly into payload refused on decode.
        let mut inf_bytes = bytes.clone();
        let last_four = inf_bytes.len() - 4;
        inf_bytes[last_four..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(matches!(
            decode_adamw_state_safetensors(&inf_bytes, &expected_shapes, Some(7)),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Negative finite second moment `v < 0.0` refused on encode (while negative `m` is valid).
        let mut neg_v_entries = entries.clone();
        neg_v_entries[0].v[1] = -1e-6;
        assert!(matches!(
            encode_adamw_state_safetensors(7, &neg_v_entries),
            Err(TrainingContractError::InvalidField { field, .. })
                if field == format!("{ADAMW_V_PREFIX}{key_a}")
        ));

        // Negative finite second moment `v < 0.0` injected directly into payload refused on decode.
        let header = inspect_safetensors_header_bytes(&bytes).unwrap();
        let data_base = usize::try_from(8u64 + header.header_len).unwrap();
        let v_key_a = format!("{ADAMW_V_PREFIX}{key_a}");
        let v_start =
            data_base + usize::try_from(header.tensors[&v_key_a].data_offsets[0]).unwrap();
        let mut neg_v_bytes = bytes.clone();
        neg_v_bytes[v_start..v_start + 4].copy_from_slice(&(-0.01f32).to_le_bytes());
        assert!(matches!(
            decode_adamw_state_safetensors(&neg_v_bytes, &expected_shapes, Some(7)),
            Err(TrainingContractError::CorruptCheckpoint { reason, .. })
                if reason.contains("negative second-moment")
        ));
    }

    #[test]
    fn adamw_state_with_master_params_roundtrips_and_verifies_peft_rounding() {
        let key_a = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight";
        let key_b = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight";
        let entries = vec![
            AdamWMomentEntry {
                param_key: key_a.to_string(),
                shape: vec![2, 3],
                m: vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
                v: vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            },
            AdamWMomentEntry {
                param_key: key_b.to_string(),
                shape: vec![4, 2],
                m: vec![1.0, -1.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75],
                v: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            },
        ];
        let mut expected_shapes = BTreeMap::new();
        expected_shapes.insert(key_a.to_string(), vec![2, 3]);
        expected_shapes.insert(key_b.to_string(), vec![4, 2]);

        // Values deliberately carry sub-BF16 F32 precision so rounding loses bits.
        let mut master = BTreeMap::new();
        master.insert(
            key_a.to_string(),
            vec![
                0.123_456_79,
                -0.000_123_45,
                0.333_333_34,
                -0.777_777_8,
                0.000_019_53,
                -0.0,
            ],
        );
        master.insert(
            key_b.to_string(),
            vec![
                0.001_234_56,
                -0.009_876_54,
                0.012_345_67,
                -0.045_678_9,
                0.098_765_43,
                -0.065_432_1,
                0.003_141_59,
                -0.002_718_28,
            ],
        );

        let bytes =
            encode_adamw_state_with_master_params_safetensors(3, &entries, Some(&master)).unwrap();
        let decoded = decode_adamw_state_safetensors(&bytes, &expected_shapes, Some(3)).unwrap();
        assert_eq!(decoded.optimizer_step, 3);
        assert_eq!(decoded.master_params, Some(master.clone()));

        // Verify BF16-rounded PEFT values match lossless F32 master values cleanly.
        let peft_bf16_a: Vec<f32> = master[key_a]
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        assert_ne!(
            peft_bf16_a, master[key_a],
            "test fixture must lose precision in BF16"
        );
        verify_master_matches_peft_values(
            key_a,
            &master[key_a],
            &peft_bf16_a,
            SafetensorsDType::BF16,
        )
        .unwrap();

        // Any divergence beyond BF16 rounding is refused fail-closed.
        let mut tampered_peft = peft_bf16_a.clone();
        tampered_peft[0] = half::bf16::from_f32(0.5).to_f32();
        assert!(matches!(
            verify_master_matches_peft_values(
                key_a,
                &master[key_a],
                &tampered_peft,
                SafetensorsDType::BF16,
            ),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));

        // Partial master coverage (missing one key) refused on encode.
        let mut partial_master = master.clone();
        partial_master.remove(key_b);
        assert!(matches!(
            encode_adamw_state_with_master_params_safetensors(3, &entries, Some(&partial_master)),
            Err(TrainingContractError::InvalidField { .. })
        ));

        // Extra master key refused on encode.
        let mut extra_master = master.clone();
        extra_master.insert("stray.weight".to_string(), vec![1.0]);
        assert!(matches!(
            encode_adamw_state_with_master_params_safetensors(3, &entries, Some(&extra_master)),
            Err(TrainingContractError::InvalidField { .. })
        ));

        // NaN in master params refused on encode.
        let mut nan_master = master.clone();
        nan_master.get_mut(key_a).unwrap()[0] = f32::NAN;
        assert!(matches!(
            encode_adamw_state_with_master_params_safetensors(3, &entries, Some(&nan_master)),
            Err(TrainingContractError::InvalidField { .. })
        ));

        // Moment-only file still decodes with `master_params == None`.
        let moment_only = encode_adamw_state_safetensors(3, &entries).unwrap();
        let decoded_legacy =
            decode_adamw_state_safetensors(&moment_only, &expected_shapes, Some(3)).unwrap();
        assert_eq!(decoded_legacy.master_params, None);
    }

    #[test]
    fn validate_supervised_dataset_for_job_enforces_all_contracts() {
        let dataset = sample_dataset();
        let digest = dataset.dataset_digest().unwrap();
        let job = sample_job(digest.clone());

        let plan = SupervisedJobPlan::build(&job, &dataset).unwrap();
        assert_eq!(plan.sequences.len(), 2);
        assert_eq!(plan.sequences[0].supervised_tokens, 3);
        assert_eq!(plan.sequences[1].supervised_tokens, 3);
        assert_eq!(plan.max_observed_seq_len, 5);

        // Non-training splits refused.
        let mut sealed = dataset.clone();
        sealed.split = DatasetSplitKind::SealedFinal;
        assert_eq!(
            validate_supervised_dataset_for_job(&job, &sealed),
            Err(TrainingContractError::SealedFinalSplitForbidden)
        );

        let mut dev = dataset.clone();
        dev.split = DatasetSplitKind::Development;
        assert!(matches!(
            validate_supervised_dataset_for_job(&job, &dev),
            Err(TrainingContractError::PermissionDenied { .. })
        ));

        // Quarantined / unauthorized permissions refused.
        let mut quarantined = dataset.clone();
        quarantined.permissions.denied_or_quarantined = true;
        assert!(matches!(
            validate_supervised_dataset_for_job(&job, &quarantined),
            Err(TrainingContractError::PermissionDenied { .. })
        ));

        let mut unauth = dataset.clone();
        unauth.permissions.training_authorized = false;
        assert!(matches!(
            validate_supervised_dataset_for_job(&job, &unauth),
            Err(TrainingContractError::PermissionDenied { .. })
        ));

        // Digest mismatch refused.
        let mut bad_digest_job = job.clone();
        bad_digest_job.dataset_digest = hex_sha('f');
        assert!(matches!(
            validate_supervised_dataset_for_job(&bad_digest_job, &dataset),
            Err(TrainingContractError::ConflictingDatasetIdentity { .. })
        ));

        // Template mismatch refused.
        let mut bad_tpl_job = job.clone();
        bad_tpl_job.template.tokenizer_sha256 = hex_sha('9');
        assert!(matches!(
            validate_supervised_dataset_for_job(&bad_tpl_job, &dataset),
            Err(TrainingContractError::ConflictingTokenizerIdentity { .. })
        ));

        // Empty loss mask refused.
        let mut empty_mask = dataset.clone();
        empty_mask.examples[0].loss_mask = vec![1, 0, 0, 0, 0];
        let empty_job = sample_job(empty_mask.dataset_digest().unwrap());
        assert!(matches!(
            validate_supervised_dataset_for_job(&empty_job, &empty_mask),
            Err(TrainingContractError::InvalidSupervisedExample { .. })
        ));

        // Sequence exceeding max_seq_len refused.
        let mut short_job = job.clone();
        short_job.max_seq_len = 4;
        assert!(matches!(
            validate_supervised_dataset_for_job(&short_job, &dataset),
            Err(TrainingContractError::InvalidSupervisedExample { .. })
        ));

        // Wrong objective refused.
        let mut grpo_job = job;
        grpo_job.objective = TrainingObjectiveKind::Grpo;
        grpo_job.grpo = Some(crate::training::GrpoSpec {
            group_size: 2,
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_beta: 0.01,
            reward_std_eps: 1e-6,
            allow_budget_exhausted: false,
        });
        assert!(matches!(
            validate_supervised_dataset_for_job(&grpo_job, &dataset),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));
    }

    #[test]
    fn artifact_dirs_and_resume_peft_binding_checks_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let peft_out = tmp.path().join("peft");
        let resume_out = tmp.path().join("resume");

        let (step1_peft, step1_resume) =
            checkpoint_artifact_dirs(&peft_out, &resume_out, 1, 3).unwrap();
        assert_eq!(step1_peft, tmp.path().join("peft.step-000001"));
        assert_eq!(step1_resume, tmp.path().join("resume.step-000001"));

        let (final_peft, final_resume) =
            checkpoint_artifact_dirs(&peft_out, &resume_out, 3, 3).unwrap();
        assert_eq!(final_peft, peft_out);
        assert_eq!(final_resume, resume_out);

        let cancelled = cancelled_resume_dir_for(&resume_out, 1).unwrap();
        assert_eq!(cancelled, tmp.path().join("resume.cancelled-step-000001"));

        // Options validation refuses overlapping dirs and F16 export.
        let bad_opts = SupervisedJobOptions {
            peft_output_dir: tmp.path().join("shared"),
            resume_output_dir: tmp.path().join("shared/resume"),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F32,
            cancel: TrainingCancelFlag::new(),
        };
        assert!(matches!(
            bad_opts.validate(),
            Err(TrainingContractError::OverlappingArtifactDirectories { .. })
        ));

        let bad_dtype = SupervisedJobOptions {
            peft_output_dir: peft_out.clone(),
            resume_output_dir: resume_out.clone(),
            resume_from: None,
            checkpoint_every_steps: 1,
            export_dtype: SafetensorsDType::F16,
            cancel: TrainingCancelFlag::new(),
        };
        assert!(matches!(
            bad_dtype.validate(),
            Err(TrainingContractError::InvalidJobSpec { .. })
        ));

        // Options validation refuses `resume_from` overlapping or nested with output directories.
        for bad_resume in [
            ResumeSource {
                peft_dir: peft_out.clone(),
                resume_dir: tmp.path().join("other-resume"),
            },
            ResumeSource {
                peft_dir: tmp.path().join("other-peft"),
                resume_dir: resume_out.clone(),
            },
            ResumeSource {
                peft_dir: resume_out.join("nested-peft"),
                resume_dir: tmp.path().join("other-resume-2"),
            },
            ResumeSource {
                peft_dir: tmp.path().join("other-peft-2"),
                resume_dir: peft_out.join("nested-resume"),
            },
        ] {
            let opts = SupervisedJobOptions {
                peft_output_dir: peft_out.clone(),
                resume_output_dir: resume_out.clone(),
                resume_from: Some(bad_resume),
                checkpoint_every_steps: 1,
                export_dtype: SafetensorsDType::F32,
                cancel: TrainingCancelFlag::new(),
            };
            assert!(matches!(
                opts.validate(),
                Err(TrainingContractError::OverlappingArtifactDirectories { .. })
            ));
        }

        // Verify PEFT binding against a real committed checkpoint.
        let geom = QwenAdapterGeometry {
            model_type: "qwen3_5_text".to_string(),
            base_name_or_path: Some("proof/qwen38".to_string()),
            num_hidden_layers: 1,
            hidden_size: 8,
            intermediate_size: 16,
            num_experts: 0,
            moe_intermediate_size: 0,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            attn_output_gate: true,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 2,
            vocab_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            layer_types: vec![QwenLayerKind::FullAttention],
        };
        let dataset = sample_dataset();
        let mut job = sample_job(dataset.dataset_digest().unwrap());
        job.base = TrainingBaseSpec {
            family: TrainingBaseFamily::Qwen38Dense,
            repo_id: "proof/qwen38".to_string(),
            revision: "rev-1".to_string(),
            config_sha256: hex_sha('c'),
            build_dtype: "bf16".to_string(),
            proof_base: true,
        };
        job.lora.target_modules = vec!["o_proj".to_string()];

        let payload = PeftTensorPayload {
            layer: 0,
            projection: QwenLoraProjection::SelfAttnOProj,
            dtype: SafetensorsDType::F32,
            rank: 4,
            in_features: 8,
            out_features: 8,
            lora_a_bytes: vec![0u8; 4 * 8 * 4],
            lora_b_bytes: vec![0u8; 8 * 4 * 4],
        };
        let peft_receipt = write_peft_adapter(
            &step1_peft,
            &PeftExportConfig {
                base_family: TrainingBaseFamily::Qwen38Dense,
                base_model_name_or_path: "proof/qwen38".to_string(),
                base_revision: Some("rev-1".to_string()),
                lora: job.lora.clone(),
            },
            &geom,
            &[payload],
        )
        .unwrap();
        let opt_bytes = encode_adamw_state_safetensors(
            1,
            &[AdamWMomentEntry {
                param_key:
                    "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight"
                        .to_string(),
                shape: vec![4, 8],
                m: vec![0.0; 32],
                v: vec![0.0; 32],
            }],
        )
        .unwrap();
        let mut rng_step1 = TrainingRngCursor::new(job.seed);
        rng_step1.set_step_cursor(1);
        let resume_input = ResumeWriteInput {
            step: 1,
            optimizer_step: 1,
            policy_state: PolicyResumeState {
                policy_version: "supervised-step-1".to_string(),
                accepted_groups: 0,
                rejected_groups: 0,
                flat_reward_groups: 0,
                last_committed_group_ids: vec![],
                last_committed_episode_ids: vec![],
            },
            rng_state: rng_step1.state(),
            metrics: TrainingMetricsSnapshot {
                loss: 1.5,
                mean_reward: None,
                kl_divergence: None,
                grad_norm: 0.4,
                tokens_processed: 6,
            },
            optimizer_state_safetensors: opt_bytes,
        };
        write_committed_resume(&step1_resume, &job, &peft_receipt, &resume_input).unwrap();

        let bundle = crate::training::read_and_validate_resume(&step1_resume, &job).unwrap();
        validate_supervised_resume_invariants(&bundle, &job).unwrap();
        let verified = verify_resume_peft_binding(&step1_peft, &bundle).unwrap();
        assert_eq!(verified.adapter_digest, peft_receipt.adapter_digest);

        // Resume invariants reject mismatched rng_state.seed and rng_state.step_cursor.
        let mut bad_seed_bundle = bundle.clone();
        bad_seed_bundle.state.rng_state.seed ^= 1;
        assert!(matches!(
            validate_supervised_resume_invariants(&bad_seed_bundle, &job),
            Err(TrainingContractError::CorruptCheckpoint { reason, .. })
                if reason.contains("rng_state.seed")
        ));
        let mut bad_cursor_bundle = bundle.clone();
        bad_cursor_bundle.state.rng_state.step_cursor = 0;
        assert!(matches!(
            validate_supervised_resume_invariants(&bad_cursor_bundle, &job),
            Err(TrainingContractError::CorruptCheckpoint { reason, .. })
                if reason.contains("rng_state.step_cursor")
        ));

        // Double cancellation at the same step against the same resume_output_dir avoids collision.
        let c1 = write_cancelled_resume_unique(&resume_out, 1, &job, &peft_receipt, &resume_input)
            .unwrap();
        let c2 = write_cancelled_resume_unique(&resume_out, 1, &job, &peft_receipt, &resume_input)
            .unwrap();
        assert_eq!(
            c1.resume_dir,
            tmp.path().join("resume.cancelled-step-000001")
        );
        assert_eq!(
            c2.resume_dir,
            tmp.path().join("resume.cancelled-step-000001-2")
        );
        assert!(matches!(
            crate::training::read_and_validate_resume(&c1.resume_dir, &job),
            Err(TrainingContractError::NonResumableCheckpointStatus { .. })
        ));
        assert!(matches!(
            crate::training::read_and_validate_resume(&c2.resume_dir, &job),
            Err(TrainingContractError::NonResumableCheckpointStatus { .. })
        ));

        // Extra stray file inside PEFT dir must be refused.
        fs::write(step1_peft.join("optimizer_state.safetensors"), b"stray").unwrap();
        assert!(matches!(
            verify_resume_peft_binding(&step1_peft, &bundle),
            Err(TrainingContractError::CorruptCheckpoint { .. })
        ));
    }
}
