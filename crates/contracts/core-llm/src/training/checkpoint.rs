//! Strictly separated atomic resume checkpoint bundle writer and fail-closed validator
//! (`sceneworks.llm_lora_resume.v1`).
//!
//! A committed resume directory holds optimizer, RNG, policy, and job identity metadata
//! strictly separate from any PEFT adapter output directory:
//! - `resume_state.json`
//! - `optimizer_state.safetensors`
//! - `policy_state.json`
//! - `complete.json` (SHA-256 manifest + `checkpoint_digest`)

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::adapter::{
    canonical_adapter_digest, inspect_safetensors_header, AdapterIdentity, SafetensorsHeader,
};

use super::interchange::TemplateIdentity;
use super::job::{NativeTrainingJobSpec, TrainingBaseSpec};
use super::peft_export::{
    sync_dir, validated_output_parent, write_and_sync_file, PeftExportReceipt,
};
use super::{
    normalize_sha256_hex, normalize_sha256_ref, require_non_empty, sha256_bytes_hex,
    sha256_file_hex, TrainingContractError, NATIVE_RESUME_STATE_SCHEMA_VERSION,
};

/// Resume state JSON file name inside a resume bundle directory.
pub const RESUME_STATE_FILENAME: &str = "resume_state.json";

/// Optimizer safetensors file name inside a resume bundle directory.
pub const RESUME_OPTIMIZER_FILENAME: &str = "optimizer_state.safetensors";

/// Policy state JSON file name inside a resume bundle directory.
pub const RESUME_POLICY_FILENAME: &str = "policy_state.json";

/// Atomic completion manifest file name inside a resume bundle directory.
pub const RESUME_COMPLETE_FILENAME: &str = "complete.json";

const REQUIRED_DATA_FILES: [&str; 3] = [
    RESUME_STATE_FILENAME,
    RESUME_OPTIMIZER_FILENAME,
    RESUME_POLICY_FILENAME,
];

const ALL_BUNDLE_FILES: [&str; 4] = [
    RESUME_STATE_FILENAME,
    RESUME_OPTIMIZER_FILENAME,
    RESUME_POLICY_FILENAME,
    RESUME_COMPLETE_FILENAME,
];

static RESUME_STAGING_NONCE: AtomicU64 = AtomicU64::new(1);

/// Lifecycle status recorded in `resume_state.json`. Only [`CheckpointStatus::Committed`] may
/// ever resume a training job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointStatus {
    Committed,
    Partial,
    Cancelled,
}

/// Deterministic RNG cursor persisted for exact resume reproducibility.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RngResumeState {
    pub seed: u64,
    pub step_cursor: u64,
    pub draw_counter: u64,
    pub stream_version: String,
}

impl RngResumeState {
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        require_non_empty("rng_state.stream_version", &self.stream_version)?;
        Ok(())
    }
}

/// Scalar training metrics captured at checkpoint commit time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingMetricsSnapshot {
    pub loss: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_reward: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_divergence: Option<f64>,
    pub grad_norm: f64,
    pub tokens_processed: u64,
}

impl TrainingMetricsSnapshot {
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        if !self.loss.is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: "metrics.loss".to_string(),
                reason: format!("must be finite, got {}", self.loss),
            });
        }
        if let Some(r) = self.mean_reward {
            if !r.is_finite() {
                return Err(TrainingContractError::InvalidField {
                    field: "metrics.mean_reward".to_string(),
                    reason: format!("must be finite, got {r}"),
                });
            }
        }
        if let Some(kl) = self.kl_divergence {
            if !kl.is_finite() || kl < 0.0 {
                return Err(TrainingContractError::InvalidField {
                    field: "metrics.kl_divergence".to_string(),
                    reason: format!("must be finite and >= 0, got {kl}"),
                });
            }
        }
        if !self.grad_norm.is_finite() || self.grad_norm < 0.0 {
            return Err(TrainingContractError::InvalidField {
                field: "metrics.grad_norm".to_string(),
                reason: format!("must be finite and >= 0, got {}", self.grad_norm),
            });
        }
        Ok(())
    }
}

/// Persisted `resume_state.json` payload inside a resume bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResumeState {
    pub schema_version: String,
    pub status: CheckpointStatus,
    pub job_identity_digest: String,
    pub base: TrainingBaseSpec,
    pub template: TemplateIdentity,
    pub dataset_digest: String,
    pub step: u32,
    pub optimizer_step: u32,
    pub policy_version: String,
    pub adapter_digest: String,
    pub peft_weights_sha256: String,
    pub peft_config_sha256: String,
    pub rng_state: RngResumeState,
    pub metrics: TrainingMetricsSnapshot,
}

/// Persisted `policy_state.json` payload tracking committed behavior policy version and group
/// accounting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyResumeState {
    pub policy_version: String,
    pub accepted_groups: u64,
    pub rejected_groups: u64,
    pub flat_reward_groups: u64,
    #[serde(default)]
    pub last_committed_group_ids: Vec<String>,
    #[serde(default)]
    pub last_committed_episode_ids: Vec<String>,
}

impl PolicyResumeState {
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        require_non_empty("policy_state.policy_version", &self.policy_version)?;
        Ok(())
    }
}

/// One file integrity record inside `complete.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFileEntry {
    pub size_bytes: u64,
    pub sha256: String,
}

/// Persisted `complete.json` manifest sealing every file in a resume bundle with SHA-256.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumeManifest {
    pub schema_version: String,
    pub checkpoint_digest: String,
    pub files: BTreeMap<String, ManifestFileEntry>,
}

/// Input payload passed to [`write_committed_resume`] or [`write_cancelled_resume`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResumeWriteInput {
    pub step: u32,
    pub optimizer_step: u32,
    pub policy_state: PolicyResumeState,
    pub rng_state: RngResumeState,
    pub metrics: TrainingMetricsSnapshot,
    pub optimizer_state_safetensors: Vec<u8>,
}

/// Receipt returned after atomically committing a resume bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedResumeReceipt {
    pub resume_dir: PathBuf,
    pub checkpoint_digest: String,
    pub job_identity_digest: String,
    pub adapter_digest: String,
    pub step: u32,
    pub optimizer_step: u32,
}

/// Fully verified resume bundle returned by [`read_and_validate_resume`].
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedResumeBundle {
    pub resume_dir: PathBuf,
    pub manifest: ResumeManifest,
    pub state: ResumeState,
    pub policy_state: PolicyResumeState,
    pub optimizer_header: SafetensorsHeader,
}

/// Compute the deterministic `checkpoint_digest` (`sha256:<hex>`) over the resume manifest's
/// schema version and sorted `(filename, size_bytes, sha256)` entries.
pub fn compute_checkpoint_digest(
    schema_version: &str,
    files: &BTreeMap<String, ManifestFileEntry>,
) -> Result<String, TrainingContractError> {
    let mut hasher = Sha256::new();
    hasher.update(format!("schema_version={schema_version}\n").as_bytes());
    for (name, entry) in files {
        let sha = normalize_sha256_hex("manifest.files.sha256", &entry.sha256)?;
        hasher.update(format!("{name} {} {sha}\n", entry.size_bytes).as_bytes());
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

const MAX_SYMLINK_EXPANSIONS: usize = 40;

enum OwnedComponent {
    Prefix(OsString),
    RootDir,
    CurDir,
    ParentDir,
    Normal(OsString),
}

fn path_to_owned_components(path: &Path) -> Vec<OwnedComponent> {
    path.components()
        .map(|comp| match comp {
            Component::Prefix(p) => OwnedComponent::Prefix(p.as_os_str().to_os_string()),
            Component::RootDir => OwnedComponent::RootDir,
            Component::CurDir => OwnedComponent::CurDir,
            Component::ParentDir => OwnedComponent::ParentDir,
            Component::Normal(seg) => OwnedComponent::Normal(seg.to_os_string()),
        })
        .collect()
}

/// Normalize a path incrementally from root so every existing or dangling symlink is expanded
/// via `fs::read_link` BEFORE any subsequent `..` (`ParentDir`) is applied, and all metadata or
/// symlink-loop errors fail closed.
fn normalize_path_for_disjoint_check(
    path: &Path,
    field: &str,
) -> Result<PathBuf, TrainingContractError> {
    if path.as_os_str().is_empty() || path.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(TrainingContractError::InvalidField {
            field: field.to_string(),
            reason: "artifact directory path must not be empty".to_string(),
        });
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| TrainingContractError::Io {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?
            .join(path)
    };

    let mut queue: VecDeque<OwnedComponent> = path_to_owned_components(&absolute).into();
    let mut resolved = PathBuf::new();
    let mut symlink_expansions = 0usize;

    while let Some(comp) = queue.pop_front() {
        match comp {
            OwnedComponent::Prefix(prefix) => {
                resolved = PathBuf::from(prefix);
            }
            OwnedComponent::RootDir => {
                let is_prefix_only = resolved.components().count() == 1
                    && matches!(resolved.components().next(), Some(Component::Prefix(_)));
                if is_prefix_only {
                    resolved.push(Component::RootDir.as_os_str());
                } else {
                    resolved = PathBuf::from(Component::RootDir.as_os_str());
                }
            }
            OwnedComponent::CurDir => {}
            OwnedComponent::ParentDir => {
                resolved.pop();
            }
            OwnedComponent::Normal(seg) => {
                resolved.push(&seg);
                match fs::symlink_metadata(&resolved) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        symlink_expansions += 1;
                        if symlink_expansions > MAX_SYMLINK_EXPANSIONS {
                            return Err(TrainingContractError::Io {
                                path: resolved.display().to_string(),
                                reason: format!(
                                    "symlink resolution exceeded {MAX_SYMLINK_EXPANSIONS} hops (possible loop)"
                                ),
                            });
                        }
                        let target =
                            fs::read_link(&resolved).map_err(|e| TrainingContractError::Io {
                                path: resolved.display().to_string(),
                                reason: e.to_string(),
                            })?;
                        resolved.pop();
                        for target_comp in path_to_owned_components(&target).into_iter().rev() {
                            queue.push_front(target_comp);
                        }
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(TrainingContractError::Io {
                            path: resolved.display().to_string(),
                            reason: e.to_string(),
                        });
                    }
                }
            }
        }
    }

    Ok(resolved)
}

/// Refuse any PEFT / resume directory pair that is identical or nested in either direction.
pub fn ensure_disjoint_artifact_dirs(
    peft_dir: &Path,
    resume_dir: &Path,
) -> Result<(), TrainingContractError> {
    let norm_peft = normalize_path_for_disjoint_check(peft_dir, "peft_dir")?;
    let norm_resume = normalize_path_for_disjoint_check(resume_dir, "resume_dir")?;
    if norm_peft == norm_resume
        || norm_resume.starts_with(&norm_peft)
        || norm_peft.starts_with(&norm_resume)
    {
        return Err(TrainingContractError::OverlappingArtifactDirectories {
            peft_dir: peft_dir.display().to_string(),
            resume_dir: resume_dir.display().to_string(),
        });
    }
    Ok(())
}

/// Preflight both output directories before publishing a PEFT/checkpoint pair.
/// Reject existing paths, including dangling symlinks, without touching them.
/// Each atomic writer still checks its own destination during publication.
pub fn ensure_new_checkpoint_dirs(
    peft_dir: &Path,
    resume_dir: &Path,
) -> Result<(), TrainingContractError> {
    ensure_disjoint_artifact_dirs(peft_dir, resume_dir)?;
    for path in [peft_dir, resume_dir] {
        let reason = match fs::symlink_metadata(path) {
            Ok(_) => "refusing to overwrite an existing checkpoint destination".into(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => error.to_string(),
        };
        return Err(TrainingContractError::Io {
            path: path.display().to_string(),
            reason,
        });
    }
    Ok(())
}

/// Atomically write a committed resume bundle (`CheckpointStatus::Committed`) strictly separate
/// from `peft_receipt.peft_dir`.
pub fn write_committed_resume(
    resume_dir: &Path,
    job_spec: &NativeTrainingJobSpec,
    peft_receipt: &PeftExportReceipt,
    input: &ResumeWriteInput,
) -> Result<CommittedResumeReceipt, TrainingContractError> {
    write_resume_bundle(
        resume_dir,
        job_spec,
        peft_receipt,
        input,
        CheckpointStatus::Committed,
    )
}

/// Atomically record an explicitly cancelled checkpoint (`CheckpointStatus::Cancelled`).
/// A cancelled checkpoint is never admitted by [`read_and_validate_resume`].
pub fn write_cancelled_resume(
    resume_dir: &Path,
    job_spec: &NativeTrainingJobSpec,
    peft_receipt: &PeftExportReceipt,
    input: &ResumeWriteInput,
) -> Result<CommittedResumeReceipt, TrainingContractError> {
    write_resume_bundle(
        resume_dir,
        job_spec,
        peft_receipt,
        input,
        CheckpointStatus::Cancelled,
    )
}

fn write_resume_bundle(
    resume_dir: &Path,
    job_spec: &NativeTrainingJobSpec,
    peft_receipt: &PeftExportReceipt,
    input: &ResumeWriteInput,
    status: CheckpointStatus,
) -> Result<CommittedResumeReceipt, TrainingContractError> {
    let parent = validated_output_parent(resume_dir, "resume_dir")?;
    ensure_disjoint_artifact_dirs(&peft_receipt.peft_dir, resume_dir)?;
    if resume_dir.exists() {
        return Err(TrainingContractError::Io {
            path: resume_dir.display().to_string(),
            reason: "refusing to overwrite existing resume directory".to_string(),
        });
    }

    let job_identity = job_spec.validated_identity()?;
    input.policy_state.validate()?;
    input.rng_state.validate()?;
    input.metrics.validate()?;

    let peft_config_sha256 =
        normalize_sha256_hex("peft_receipt.config_sha256", &peft_receipt.config_sha256)?;
    super::peft_export::check_training_config(job_spec, &peft_config_sha256)?;
    let peft_weights_sha256 =
        normalize_sha256_hex("peft_receipt.weights_sha256", &peft_receipt.weights_sha256)?;
    let expected_adapter_digest =
        canonical_adapter_digest(&peft_config_sha256, &peft_weights_sha256).map_err(|e| {
            TrainingContractError::InvalidDigest {
                field: "peft_receipt.adapter_digest".to_string(),
                value: e.to_string(),
            }
        })?;
    let provided_adapter_digest =
        normalize_sha256_ref("peft_receipt.adapter_digest", &peft_receipt.adapter_digest)?;
    if provided_adapter_digest != expected_adapter_digest {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_adapter_digest,
            found: provided_adapter_digest,
        });
    }

    let state = ResumeState {
        schema_version: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
        status,
        job_identity_digest: job_identity.job_identity_digest.clone(),
        base: job_identity.base,
        template: job_identity.template,
        dataset_digest: job_identity.dataset_digest,
        step: input.step,
        optimizer_step: input.optimizer_step,
        policy_version: input.policy_state.policy_version.trim().to_string(),
        adapter_digest: expected_adapter_digest.clone(),
        peft_weights_sha256,
        peft_config_sha256,
        rng_state: input.rng_state.clone(),
        metrics: input.metrics.clone(),
    };

    let state_bytes =
        serde_json::to_vec_pretty(&state).map_err(|e| TrainingContractError::InvalidField {
            field: RESUME_STATE_FILENAME.to_string(),
            reason: format!("failed to serialize resume_state.json: {e}"),
        })?;
    let policy_bytes = serde_json::to_vec_pretty(&input.policy_state).map_err(|e| {
        TrainingContractError::InvalidField {
            field: RESUME_POLICY_FILENAME.to_string(),
            reason: format!("failed to serialize policy_state.json: {e}"),
        }
    })?;

    let mut files = BTreeMap::new();
    files.insert(
        RESUME_STATE_FILENAME.to_string(),
        ManifestFileEntry {
            size_bytes: state_bytes.len() as u64,
            sha256: sha256_bytes_hex(&state_bytes),
        },
    );
    files.insert(
        RESUME_OPTIMIZER_FILENAME.to_string(),
        ManifestFileEntry {
            size_bytes: input.optimizer_state_safetensors.len() as u64,
            sha256: sha256_bytes_hex(&input.optimizer_state_safetensors),
        },
    );
    files.insert(
        RESUME_POLICY_FILENAME.to_string(),
        ManifestFileEntry {
            size_bytes: policy_bytes.len() as u64,
            sha256: sha256_bytes_hex(&policy_bytes),
        },
    );
    let checkpoint_digest = compute_checkpoint_digest(NATIVE_RESUME_STATE_SCHEMA_VERSION, &files)?;
    let manifest = ResumeManifest {
        schema_version: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
        checkpoint_digest: checkpoint_digest.clone(),
        files,
    };
    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest).map_err(|e| TrainingContractError::InvalidField {
            field: RESUME_COMPLETE_FILENAME.to_string(),
            reason: format!("failed to serialize complete.json: {e}"),
        })?;

    fs::create_dir_all(parent).map_err(|e| TrainingContractError::Io {
        path: parent.display().to_string(),
        reason: e.to_string(),
    })?;

    let nonce = RESUME_STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
    let staging_dir = parent.join(format!(".resume-staging-{}-{nonce}", std::process::id()));
    fs::create_dir(&staging_dir).map_err(|e| TrainingContractError::Io {
        path: staging_dir.display().to_string(),
        reason: e.to_string(),
    })?;

    let result = (|| -> Result<(), TrainingContractError> {
        let opt_path = staging_dir.join(RESUME_OPTIMIZER_FILENAME);
        write_and_sync_file(&opt_path, &input.optimizer_state_safetensors)?;
        inspect_safetensors_header(&opt_path).map_err(|e| {
            TrainingContractError::CorruptCheckpoint {
                path: opt_path.display().to_string(),
                reason: format!("optimizer_state.safetensors failed header validation: {e}"),
            }
        })?;
        write_and_sync_file(&staging_dir.join(RESUME_STATE_FILENAME), &state_bytes)?;
        write_and_sync_file(&staging_dir.join(RESUME_POLICY_FILENAME), &policy_bytes)?;
        write_and_sync_file(&staging_dir.join(RESUME_COMPLETE_FILENAME), &manifest_bytes)?;
        sync_dir(&staging_dir)?;
        fs::rename(&staging_dir, resume_dir).map_err(|e| TrainingContractError::Io {
            path: resume_dir.display().to_string(),
            reason: e.to_string(),
        })?;
        sync_dir(parent)?;
        Ok(())
    })();

    if let Err(err) = result {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(err);
    }

    Ok(CommittedResumeReceipt {
        resume_dir: resume_dir.to_path_buf(),
        checkpoint_digest,
        job_identity_digest: job_identity.job_identity_digest,
        adapter_digest: expected_adapter_digest,
        step: input.step,
        optimizer_step: input.optimizer_step,
    })
}

/// Strictly validate a resume directory against `expected_job_spec`.
///
/// Refuses missing `complete.json`, symlinks, unexpected/missing files, size or SHA-256
/// mismatches, corrupt JSON/safetensors, non-`Committed` statuses (`Partial` or `Cancelled`),
/// and any conflicting base, tokenizer, chat template, dataset, policy, job, checkpoint digest,
/// or adapter digest identity.
pub fn read_and_validate_resume(
    resume_dir: &Path,
    expected_job_spec: &NativeTrainingJobSpec,
) -> Result<ValidatedResumeBundle, TrainingContractError> {
    read_and_validate_resume_with_pins(resume_dir, expected_job_spec, None, None)
}

/// Like [`read_and_validate_resume`], additionally verifying optional pinned `checkpoint_digest`
/// and `adapter_digest` expectations.
pub fn read_and_validate_resume_with_pins(
    resume_dir: &Path,
    expected_job_spec: &NativeTrainingJobSpec,
    expected_checkpoint_digest: Option<&str>,
    expected_adapter_digest: Option<&str>,
) -> Result<ValidatedResumeBundle, TrainingContractError> {
    let expected_identity = expected_job_spec.validated_identity()?;

    let dir_meta = fs::symlink_metadata(resume_dir).map_err(|e| {
        TrainingContractError::IncompleteCheckpoint {
            path: resume_dir.display().to_string(),
            reason: format!("resume directory unreadable or missing: {e}"),
        }
    })?;
    if dir_meta.file_type().is_symlink() {
        return Err(TrainingContractError::SymlinkNotAllowed {
            path: resume_dir.display().to_string(),
        });
    }
    if !dir_meta.is_dir() {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: resume_dir.display().to_string(),
            reason: "resume path is not a directory".to_string(),
        });
    }

    let mut present_files = BTreeSet::new();
    let entries = fs::read_dir(resume_dir).map_err(|e| TrainingContractError::Io {
        path: resume_dir.display().to_string(),
        reason: e.to_string(),
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| TrainingContractError::Io {
            path: resume_dir.display().to_string(),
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
                reason: "unexpected non-file entry inside resume bundle".to_string(),
            });
        }
        let name = entry.file_name().into_string().map_err(|_| {
            TrainingContractError::CorruptCheckpoint {
                path: path.display().to_string(),
                reason: "non-UTF-8 filename inside resume bundle".to_string(),
            }
        })?;
        present_files.insert(name);
    }

    if !present_files.contains(RESUME_COMPLETE_FILENAME) {
        return Err(TrainingContractError::IncompleteCheckpoint {
            path: resume_dir.display().to_string(),
            reason: format!("missing `{RESUME_COMPLETE_FILENAME}` commit manifest"),
        });
    }

    let expected_all: BTreeSet<String> =
        ALL_BUNDLE_FILES.iter().map(|s| (*s).to_string()).collect();
    for req in &expected_all {
        if !present_files.contains(req) {
            return Err(TrainingContractError::IncompleteCheckpoint {
                path: resume_dir.display().to_string(),
                reason: format!("missing required checkpoint file `{req}`"),
            });
        }
    }
    for found in &present_files {
        if !expected_all.contains(found) {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: resume_dir.join(found).display().to_string(),
                reason: format!("unexpected file `{found}` inside resume bundle"),
            });
        }
    }

    // Parse and verify `complete.json`.
    let complete_path = resume_dir.join(RESUME_COMPLETE_FILENAME);
    let complete_raw = fs::read(&complete_path).map_err(|e| TrainingContractError::Io {
        path: complete_path.display().to_string(),
        reason: e.to_string(),
    })?;
    let manifest: ResumeManifest = serde_json::from_slice(&complete_raw).map_err(|e| {
        TrainingContractError::CorruptCheckpoint {
            path: complete_path.display().to_string(),
            reason: format!("corrupt complete.json: {e}"),
        }
    })?;

    if manifest.schema_version != NATIVE_RESUME_STATE_SCHEMA_VERSION {
        return Err(TrainingContractError::SchemaVersionMismatch {
            expected: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
            found: manifest.schema_version,
        });
    }

    let expected_manifest_keys: BTreeSet<String> = REQUIRED_DATA_FILES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let actual_manifest_keys: BTreeSet<String> = manifest.files.keys().cloned().collect();
    if actual_manifest_keys != expected_manifest_keys {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: complete_path.display().to_string(),
            reason: format!(
                "complete.json files {:?} do not match required {:?}",
                actual_manifest_keys, expected_manifest_keys
            ),
        });
    }

    let computed_digest = compute_checkpoint_digest(&manifest.schema_version, &manifest.files)?;
    let recorded_digest = normalize_sha256_ref(
        "complete.json.checkpoint_digest",
        &manifest.checkpoint_digest,
    )?;
    if recorded_digest != computed_digest {
        return Err(TrainingContractError::ConflictingCheckpointDigest {
            expected: computed_digest,
            found: recorded_digest,
        });
    }
    if let Some(pin) = expected_checkpoint_digest {
        let expected_pin = normalize_sha256_ref("expected_checkpoint_digest", pin)?;
        if recorded_digest != expected_pin {
            return Err(TrainingContractError::ConflictingCheckpointDigest {
                expected: expected_pin,
                found: recorded_digest,
            });
        }
    }

    // Verify every file's size and streamed SHA-256 against `complete.json`.
    for (name, entry) in &manifest.files {
        let file_path = resume_dir.join(name);
        let meta = fs::symlink_metadata(&file_path).map_err(|e| TrainingContractError::Io {
            path: file_path.display().to_string(),
            reason: e.to_string(),
        })?;
        if meta.file_type().is_symlink() {
            return Err(TrainingContractError::SymlinkNotAllowed {
                path: file_path.display().to_string(),
            });
        }
        if meta.len() != entry.size_bytes {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: file_path.display().to_string(),
                reason: format!(
                    "size mismatch for `{name}`: manifest declares {} bytes, file has {} bytes",
                    entry.size_bytes,
                    meta.len()
                ),
            });
        }
        let expected_sha = normalize_sha256_hex("manifest.files.sha256", &entry.sha256)?;
        let actual_sha = sha256_file_hex(&file_path)?;
        if actual_sha != expected_sha {
            return Err(TrainingContractError::CorruptCheckpoint {
                path: file_path.display().to_string(),
                reason: format!(
                    "SHA-256 mismatch for `{name}`: manifest declares `{expected_sha}`, file has `{actual_sha}`"
                ),
            });
        }
    }

    // Parse `resume_state.json`.
    let state_path = resume_dir.join(RESUME_STATE_FILENAME);
    let state_raw = fs::read(&state_path).map_err(|e| TrainingContractError::Io {
        path: state_path.display().to_string(),
        reason: e.to_string(),
    })?;
    let state: ResumeState = serde_json::from_slice(&state_raw).map_err(|e| {
        TrainingContractError::CorruptCheckpoint {
            path: state_path.display().to_string(),
            reason: format!("corrupt resume_state.json: {e}"),
        }
    })?;

    if state.schema_version != NATIVE_RESUME_STATE_SCHEMA_VERSION {
        return Err(TrainingContractError::SchemaVersionMismatch {
            expected: NATIVE_RESUME_STATE_SCHEMA_VERSION.to_string(),
            found: state.schema_version,
        });
    }
    if state.status != CheckpointStatus::Committed {
        return Err(TrainingContractError::NonResumableCheckpointStatus {
            path: resume_dir.display().to_string(),
            status: state.status,
        });
    }
    state.rng_state.validate()?;
    state.metrics.validate()?;

    // Parse `policy_state.json`.
    let policy_path = resume_dir.join(RESUME_POLICY_FILENAME);
    let policy_raw = fs::read(&policy_path).map_err(|e| TrainingContractError::Io {
        path: policy_path.display().to_string(),
        reason: e.to_string(),
    })?;
    let policy_state: PolicyResumeState = serde_json::from_slice(&policy_raw).map_err(|e| {
        TrainingContractError::CorruptCheckpoint {
            path: policy_path.display().to_string(),
            reason: format!("corrupt policy_state.json: {e}"),
        }
    })?;
    policy_state.validate()?;
    if policy_state.policy_version.trim() != state.policy_version.trim() {
        return Err(TrainingContractError::ConflictingPolicyIdentity {
            expected: state.policy_version.trim().to_string(),
            found: policy_state.policy_version.trim().to_string(),
        });
    }

    // Validate `optimizer_state.safetensors` header structure.
    let optimizer_path = resume_dir.join(RESUME_OPTIMIZER_FILENAME);
    let optimizer_header = inspect_safetensors_header(&optimizer_path).map_err(|e| {
        TrainingContractError::CorruptCheckpoint {
            path: optimizer_path.display().to_string(),
            reason: format!("invalid optimizer_state.safetensors: {e}"),
        }
    })?;

    // Check every AC2 identity binding in specificity order:
    // 1. Base model identity (family, repo, revision, config_sha256, build_dtype, proof_base)
    state.base.check_compatible(&expected_identity.base)?;
    // 2. Tokenizer & chat template identity
    state
        .template
        .check_compatible(&expected_identity.template)?;
    // 3. Dataset / rollout digest
    let actual_dataset =
        normalize_sha256_ref("resume_state.dataset_digest", &state.dataset_digest)?;
    if actual_dataset != expected_identity.dataset_digest {
        return Err(TrainingContractError::ConflictingDatasetIdentity {
            expected: expected_identity.dataset_digest,
            found: actual_dataset,
        });
    }
    // 4. Overall job identity digest (covers job_id, objective, LoRA, optimizer, GRPO, seed, caps)
    let actual_job_digest = normalize_sha256_ref(
        "resume_state.job_identity_digest",
        &state.job_identity_digest,
    )?;
    if actual_job_digest != expected_identity.job_identity_digest {
        return Err(TrainingContractError::ConflictingJobIdentity {
            expected: expected_identity.job_identity_digest,
            found: actual_job_digest,
        });
    }

    // 5. PEFT adapter digest self-consistency + optional external pin.
    super::peft_export::check_training_config(expected_job_spec, &state.peft_config_sha256)?;
    let recomputed_adapter_digest =
        canonical_adapter_digest(&state.peft_config_sha256, &state.peft_weights_sha256).map_err(
            |e| TrainingContractError::CorruptCheckpoint {
                path: state_path.display().to_string(),
                reason: format!("invalid PEFT hashes in resume_state.json: {e}"),
            },
        )?;
    let recorded_adapter_digest =
        normalize_sha256_ref("resume_state.adapter_digest", &state.adapter_digest)?;
    if recorded_adapter_digest != recomputed_adapter_digest {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: recomputed_adapter_digest,
            found: recorded_adapter_digest,
        });
    }
    if let Some(pin) = expected_adapter_digest {
        let expected_pin = normalize_sha256_ref("expected_adapter_digest", pin)?;
        if recorded_adapter_digest != expected_pin {
            return Err(TrainingContractError::ConflictingAdapterDigest {
                expected: expected_pin,
                found: recorded_adapter_digest,
            });
        }
    }

    Ok(ValidatedResumeBundle {
        resume_dir: resume_dir.to_path_buf(),
        manifest,
        state,
        policy_state,
        optimizer_header,
    })
}

fn read_non_symlink_checkpoint_bytes(path: &Path) -> Result<Vec<u8>, TrainingContractError> {
    let meta = fs::symlink_metadata(path).map_err(|e| TrainingContractError::Io {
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
            reason: "expected regular file inside committed checkpoint".to_string(),
        });
    }
    fs::read(path).map_err(|e| TrainingContractError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })
}

/// Verify that the exact `optimizer_state.safetensors` bytes about to be consumed still match
/// the size and SHA-256 recorded in `bundle.manifest`.
pub fn verify_committed_optimizer_bytes(
    bundle: &ValidatedResumeBundle,
    opt_path: &Path,
    opt_bytes: &[u8],
) -> Result<(), TrainingContractError> {
    let Some(file) = bundle.manifest.files.get(RESUME_OPTIMIZER_FILENAME) else {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: opt_path.display().to_string(),
            reason: "optimizer changed after committed resume validation".into(),
        });
    };
    let expected_sha = normalize_sha256_hex("manifest.files.sha256", &file.sha256)?;
    if file.size_bytes != opt_bytes.len() as u64 || expected_sha != sha256_bytes_hex(opt_bytes) {
        return Err(TrainingContractError::CorruptCheckpoint {
            path: opt_path.display().to_string(),
            reason: "optimizer changed after committed resume validation".into(),
        });
    }
    Ok(())
}

/// Read `optimizer_state.safetensors` from `bundle.resume_dir` (refusing symlinks) and verify
/// the exact consumed bytes against `bundle.manifest`.
pub fn read_committed_optimizer_bytes(
    bundle: &ValidatedResumeBundle,
) -> Result<Vec<u8>, TrainingContractError> {
    let opt_path = bundle.resume_dir.join(RESUME_OPTIMIZER_FILENAME);
    let opt_bytes = read_non_symlink_checkpoint_bytes(&opt_path)?;
    verify_committed_optimizer_bytes(bundle, &opt_path, &opt_bytes)?;
    Ok(opt_bytes)
}

/// Verify that a validated PEFT adapter's identity (`config_sha256`, `weights_sha256`,
/// `adapter_digest`) matches the committed resume state in `bundle.state`.
pub fn verify_committed_peft_identity(
    bundle: &ValidatedResumeBundle,
    identity: &AdapterIdentity,
) -> Result<(), TrainingContractError> {
    let expected_cfg = normalize_sha256_hex(
        "resume_state.peft_config_sha256",
        &bundle.state.peft_config_sha256,
    )?;
    let expected_wts = normalize_sha256_hex(
        "resume_state.peft_weights_sha256",
        &bundle.state.peft_weights_sha256,
    )?;
    let expected_digest =
        normalize_sha256_ref("resume_state.adapter_digest", &bundle.state.adapter_digest)?;

    let found_cfg =
        normalize_sha256_hex("adapter.identity.config_sha256", &identity.config_sha256)?;
    if found_cfg != expected_cfg {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_cfg,
            found: found_cfg,
        });
    }
    let found_wts =
        normalize_sha256_hex("adapter.identity.weights_sha256", &identity.weights_sha256)?;
    if found_wts != expected_wts {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_wts,
            found: found_wts,
        });
    }
    let found_digest =
        normalize_sha256_ref("adapter.identity.adapter_digest", &identity.adapter_digest)?;
    if found_digest != expected_digest {
        return Err(TrainingContractError::ConflictingAdapterDigest {
            expected: expected_digest,
            found: found_digest,
        });
    }
    Ok(())
}

/// Verify that exact consumed `adapter_config.json` and `adapter_model.safetensors` bytes still
/// match the hashes and canonical `adapter_digest` recorded in `bundle.state`.
pub fn verify_committed_peft_bytes(
    bundle: &ValidatedResumeBundle,
    peft_dir: &Path,
    config_bytes: &[u8],
    weights_bytes: &[u8],
) -> Result<PeftExportReceipt, TrainingContractError> {
    let config_sha256 = sha256_bytes_hex(config_bytes);
    let weights_sha256 = sha256_bytes_hex(weights_bytes);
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
    Ok(PeftExportReceipt {
        peft_dir: peft_dir.to_path_buf(),
        config_sha256,
        weights_sha256,
        adapter_digest,
    })
}

/// Read `adapter_config.json` and `adapter_model.safetensors` from `peft_dir` (refusing symlinks
/// and overlapping directories), verify the exact bytes against `bundle.state`, and return the
/// verified `adapter_model.safetensors` bytes along with the matching [`PeftExportReceipt`].
pub fn read_committed_peft_weights_bytes(
    bundle: &ValidatedResumeBundle,
    peft_dir: &Path,
) -> Result<(Vec<u8>, PeftExportReceipt), TrainingContractError> {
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
    let config_bytes = read_non_symlink_checkpoint_bytes(&peft_dir.join("adapter_config.json"))?;
    let weights_bytes =
        read_non_symlink_checkpoint_bytes(&peft_dir.join("adapter_model.safetensors"))?;
    let receipt = verify_committed_peft_bytes(bundle, peft_dir, &config_bytes, &weights_bytes)?;
    Ok((weights_bytes, receipt))
}
