//! Header-only [`WeightPlan`] compilation, codec resolution, fail-closed validation, and
//! deterministic canonical JSON [`WeightPlanReceipt`] emission (`WGT-1`, `M1`, `AP13`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::checkpoint_codec::{
    check_descriptor_dtype_agreement, resolve_comfy_quant_descriptors,
    validate_described_comfy_tensor, CheckpointCodecRegistry, StoredTensorFormat, WeightEncoding,
};
use crate::comfy_quant::{ComfyQuantDescriptor, ComfyQuantFormat};
use crate::runtime::{ArtifactSeal, CancelFlag, PreparedFilePins, Quant};
use crate::stored_ggml::{stored_ggml_header_geometry, StoredGgmlBlock, StoredGgmlWidths};
use crate::tier_integrity::{fidelity_rank, is_above_selected_tier};
use crate::weightsmeta::{
    read_safetensors_tensor_payloads, safetensors_path_quantization_metadata,
    safetensors_path_tensor_headers, visible_safetensors, Dtype, SafetensorsTensorHeader,
};

use super::plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, DialectKeyRules, KeyRule, LayoutTransform,
    PlannedQuantTier, QuantDecision, RowSplitOutput, SourceDialect, WeightPlan, WeightPlanBackend,
    WEIGHT_PLAN_SCHEMA_VERSION,
};

/// GGML quantization type recorded in a `.gguf` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufQuantType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
}

impl GgufQuantType {
    pub const fn is_k_quant(self) -> bool {
        matches!(
            self,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q8_1 => "q8_1",
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Q8K => "q8_k",
        }
    }

    pub const fn encoding(self) -> WeightEncoding {
        if self.is_k_quant() {
            WeightEncoding::GgufKQuant
        } else {
            WeightEncoding::GgufContainer
        }
    }

    pub const fn inferred_tier(self) -> Option<PlannedQuantTier> {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => None,
            Self::Q8_0 | Self::Q8_1 | Self::Q8K => Some(PlannedQuantTier::Q8),
            Self::Q2K
            | Self::Q3K
            | Self::Q4_0
            | Self::Q4_1
            | Self::Q4K
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q5K
            | Self::Q6K => Some(PlannedQuantTier::Q4),
        }
    }
}

/// Header-only descriptor of one tensor inside a `.gguf` container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufTensorHeader {
    pub name: String,
    pub quant_type: GgufQuantType,
    pub shape: Vec<usize>,
    pub data_bytes: u64,
}

/// Header-only inventory of one component's checkpoint files (`WGT-1`, `M1`).
///
/// Built purely from file headers and bounded metadata blobs — never reads tensor weight payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentHeaderInventory {
    pub component_id: String,
    pub dialect: SourceDialect,
    /// Lexical source paths (never canonicalized before format dispatch; `M1`). Not serialized
    /// into portable receipts.
    pub lexical_paths: Vec<PathBuf>,
    /// Portable SHA-256 content digests from [`ArtifactSeal`] / [`PreparedFilePins`].
    pub artifact_seals: Vec<String>,
    /// Safetensors / `.pth` tensor headers.
    pub headers: Vec<SafetensorsTensorHeader>,
    /// `.gguf` tensor headers.
    pub gguf_tensors: Vec<GgufTensorHeader>,
    /// Bounded checkpoint descriptors, attention hints, and NF4 codebooks keyed by physical name.
    pub comfy_descriptors: BTreeMap<String, Vec<u8>>,
    /// Optional safetensors `__metadata__._quantization_metadata` JSON string.
    pub quantization_metadata: Option<String>,
    /// Optional sibling `config.json` parsed JSON value (e.g. `quantization` marker for
    /// `SplitTier`).
    pub component_config: Option<serde_json::Value>,
}

impl ComponentHeaderInventory {
    /// Construct an in-memory safetensors/pth header inventory (for Tier 0 tests or callers that
    /// already extracted headers).
    pub fn from_headers(
        component_id: impl Into<String>,
        dialect: SourceDialect,
        headers: Vec<SafetensorsTensorHeader>,
    ) -> Self {
        Self {
            component_id: component_id.into(),
            dialect,
            lexical_paths: Vec::new(),
            artifact_seals: Vec::new(),
            headers,
            gguf_tensors: Vec::new(),
            comfy_descriptors: BTreeMap::new(),
            quantization_metadata: None,
            component_config: None,
        }
    }

    /// Construct an in-memory GGUF header inventory.
    pub fn from_gguf_headers(
        component_id: impl Into<String>,
        gguf_tensors: Vec<GgufTensorHeader>,
    ) -> Self {
        Self {
            component_id: component_id.into(),
            dialect: SourceDialect::Gguf,
            lexical_paths: Vec::new(),
            artifact_seals: Vec::new(),
            headers: Vec::new(),
            gguf_tensors,
            comfy_descriptors: BTreeMap::new(),
            quantization_metadata: None,
            component_config: None,
        }
    }

    pub fn with_config(mut self, config: serde_json::Value) -> Self {
        self.component_config = Some(config);
        self
    }

    /// Attach an optional sibling quantization/component config from `dir`.
    ///
    /// Checks `quantize_config.json` first (used by LTX-2.3 and Wan VACE-Fun split tiers where a
    /// sibling `config.json` may omit `quantization`), then falls back to `config.json`. Leaves
    /// `component_config` unchanged when neither file exists.
    pub fn with_optional_sibling_config(
        mut self,
        dir: &Path,
        cancel: &CancelFlag,
    ) -> Result<Self, WeightPlanError> {
        cancel.check_or(|| WeightPlanError::Canceled)?;
        let candidate = [dir.join("quantize_config.json"), dir.join("config.json")]
            .into_iter()
            .find(|p| p.is_file());
        if let Some(config_path) = candidate {
            cancel.check_or(|| WeightPlanError::Canceled)?;
            let bytes =
                std::fs::read(&config_path).map_err(|err| WeightPlanError::HeaderInspection {
                    component_id: self.component_id.clone(),
                    detail: format!("read {}: {err}", config_path.display()),
                })?;
            let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|err| {
                WeightPlanError::HeaderInspection {
                    component_id: self.component_id.clone(),
                    detail: format!("parse {}: {err}", config_path.display()),
                }
            })?;
            self.component_config = Some(value);
        }
        Ok(self)
    }

    pub fn with_comfy_descriptors(mut self, descriptors: BTreeMap<String, Vec<u8>>) -> Self {
        self.comfy_descriptors = descriptors;
        self
    }

    pub fn with_quantization_metadata(mut self, metadata: impl Into<String>) -> Self {
        self.quantization_metadata = Some(metadata.into());
        self
    }

    pub fn with_artifact_seals(mut self, seals: Vec<String>) -> Self {
        self.artifact_seals = seals;
        self
    }

    /// Inspect a component directory **header-only** without canonicalizing symlink entries (`M1`).
    ///
    /// Automatically detects [`SourceDialect::SplitTier`] when `config.json` declares a
    /// `quantization` marker (or headers contain MLX affine / stored GGML tensors),
    /// [`SourceDialect::ShardedSafetensors`] when multiple shards exist without diffusers
    /// config, or [`SourceDialect::Diffusers`] for a standard diffusers component directory.
    ///
    /// When `prepared_pins` is supplied, every matching lexical shard pin is verified unchanged
    /// before reading headers, and its portable SHA-256 digest (when sealed) is recorded.
    pub fn inspect_safetensors_dir(
        component_id: impl Into<String>,
        dir: &Path,
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
    ) -> Result<Self, WeightPlanError> {
        Self::inspect_safetensors_dir_cancelable(
            component_id,
            dir,
            prepared_pins,
            acquire_seals,
            &CancelFlag::new(),
            |_| Ok(()),
        )
    }

    /// Cancellation-aware, per-file progress counterpart of [`Self::inspect_safetensors_dir`]:
    /// polls `cancel` and invokes `on_file_checked` after each shard is pinned and header-parsed.
    pub fn inspect_safetensors_dir_cancelable(
        component_id: impl Into<String>,
        dir: &Path,
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
        cancel: &CancelFlag,
        on_file_checked: impl FnMut(&Path) -> Result<(), WeightPlanError>,
    ) -> Result<Self, WeightPlanError> {
        cancel.check_or(|| WeightPlanError::Canceled)?;
        let component_id = component_id.into();
        let shard_names =
            visible_safetensors(dir).map_err(|err| WeightPlanError::HeaderInspection {
                component_id: component_id.clone(),
                detail: format!("list {}: {err}", dir.display()),
            })?;
        if shard_names.is_empty() {
            return Err(WeightPlanError::HeaderInspection {
                component_id,
                detail: format!("no .safetensors shards found in {}", dir.display()),
            });
        }
        let lexical_paths: Vec<PathBuf> =
            shard_names.into_iter().map(|name| dir.join(name)).collect();
        Self::inspect_safetensors_dir_paths_cancelable(
            component_id,
            dir,
            &lexical_paths,
            prepared_pins,
            acquire_seals,
            cancel,
            on_file_checked,
        )
    }

    /// Inspect an explicit list of `.safetensors` paths belonging to a component directory
    /// **header-only** without globbing other co-located `.safetensors` files (e.g. overlapping
    /// shard sets, co-located `.fp16.safetensors` copies, or LoRA sidecars).
    ///
    /// Reads optional sibling `quantize_config.json` / `config.json` from `dir` and classifies the
    /// directory dialect (`SplitTier` / `ShardedSafetensors` / `Diffusers`) identically to
    /// [`Self::inspect_safetensors_dir_cancelable`].
    #[allow(clippy::too_many_arguments)]
    pub fn inspect_safetensors_dir_paths_cancelable(
        component_id: impl Into<String>,
        dir: &Path,
        paths: &[PathBuf],
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
        cancel: &CancelFlag,
        on_file_checked: impl FnMut(&Path) -> Result<(), WeightPlanError>,
    ) -> Result<Self, WeightPlanError> {
        cancel.check_or(|| WeightPlanError::Canceled)?;
        let mut inventory = Self::inspect_safetensors_paths_cancelable(
            component_id,
            SourceDialect::Diffusers,
            paths,
            prepared_pins,
            acquire_seals,
            cancel,
            on_file_checked,
        )?
        .with_optional_sibling_config(dir, cancel)?;
        inventory.classify_safetensors_dir(paths.len());
        Ok(inventory)
    }

    /// Inspect selected shards with caller-authorized configuration. No sibling is discovered.
    pub(crate) fn inspect_selected_safetensors_paths(
        component_id: &str,
        paths: &[PathBuf],
        config: Option<&serde_json::Value>,
        prepared_pins: Option<&PreparedFilePins>,
        cancel: &CancelFlag,
        on_file_checked: impl FnMut(&Path) -> Result<(), WeightPlanError>,
    ) -> Result<Self, WeightPlanError> {
        let mut inventory = Self::inspect_safetensors_paths_cancelable(
            component_id,
            SourceDialect::Diffusers,
            paths,
            prepared_pins,
            false,
            cancel,
            on_file_checked,
        )?;
        inventory.component_config = config.cloned();
        inventory.classify_safetensors_dir(paths.len());
        Ok(inventory)
    }

    fn classify_safetensors_dir(&mut self, file_count: usize) {
        let has_quant_marker = self
            .component_config
            .as_ref()
            .is_some_and(|cfg| cfg.get("quantization").is_some());
        let has_packed_headers = self.headers.iter().any(|h| {
            h.is_stored_ggml_block() || h.name.ends_with(".scales") || h.name.ends_with(".biases")
        });
        self.dialect = if has_quant_marker || has_packed_headers {
            SourceDialect::SplitTier
        } else if self.component_config.is_none() && file_count > 1 {
            SourceDialect::ShardedSafetensors
        } else {
            SourceDialect::Diffusers
        };
    }

    /// Inspect a single file **header-only**, dispatching its dialect strictly from its **lexical**
    /// file extension without calling `std::fs::canonicalize` (`M1`).
    pub fn inspect_single_file(
        component_id: impl Into<String>,
        path: &Path,
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
    ) -> Result<Self, WeightPlanError> {
        Self::inspect_single_file_cancelable(
            component_id,
            path,
            prepared_pins,
            acquire_seals,
            &CancelFlag::new(),
            |_| Ok(()),
        )
    }

    /// Cancellation-aware, per-file progress counterpart of [`Self::inspect_single_file`].
    pub fn inspect_single_file_cancelable(
        component_id: impl Into<String>,
        path: &Path,
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
        cancel: &CancelFlag,
        mut on_file_checked: impl FnMut(&Path) -> Result<(), WeightPlanError>,
    ) -> Result<Self, WeightPlanError> {
        cancel.check_or(|| WeightPlanError::Canceled)?;
        let component_id = component_id.into();
        let dialect = SourceDialect::from_lexical_file_path(path).ok_or_else(|| {
            WeightPlanError::HeaderInspection {
                component_id: component_id.clone(),
                detail: format!(
                    "cannot infer checkpoint dialect from lexical extension of {}",
                    path.display()
                ),
            }
        })?;
        match dialect {
            SourceDialect::SingleFile => {
                let mut inventory = Self::inspect_safetensors_paths_cancelable(
                    component_id,
                    SourceDialect::SingleFile,
                    &[path.to_path_buf()],
                    prepared_pins,
                    acquire_seals,
                    cancel,
                    on_file_checked,
                )?;
                let has_packed_headers = inventory.headers.iter().any(|h| {
                    h.is_stored_ggml_block()
                        || h.name.ends_with(".scales")
                        || h.name.ends_with(".biases")
                });
                if has_packed_headers {
                    if let Some(parent) = path.parent() {
                        inventory = inventory.with_optional_sibling_config(parent, cancel)?;
                    }
                }
                Ok(inventory)
            }
            SourceDialect::Gguf | SourceDialect::Pth => {
                // Verify pin/seal if requested; container header parsing is delegated to format
                // adapters or passed explicitly via `from_gguf_headers` / `from_headers`.
                let mut seals = Vec::new();
                collect_seal_for_path(
                    &component_id,
                    path,
                    prepared_pins,
                    acquire_seals,
                    &mut seals,
                )?;
                seals.sort();
                seals.dedup();
                on_file_checked(path)?;
                Ok(Self {
                    component_id,
                    dialect,
                    lexical_paths: vec![path.to_path_buf()],
                    artifact_seals: seals,
                    headers: Vec::new(),
                    gguf_tensors: Vec::new(),
                    comfy_descriptors: BTreeMap::new(),
                    quantization_metadata: None,
                    component_config: None,
                })
            }
            other => Err(WeightPlanError::HeaderInspection {
                component_id,
                detail: format!("unexpected single-file dialect {}", other.as_str()),
            }),
        }
    }

    /// Inspect an explicit list of `.safetensors` paths header-only, preserving lexical paths and
    /// reading only JSON headers + bounded `.comfy_quant` payloads (<= 64 KiB each).
    pub fn inspect_safetensors_paths(
        component_id: impl Into<String>,
        dialect: SourceDialect,
        paths: &[PathBuf],
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
    ) -> Result<Self, WeightPlanError> {
        Self::inspect_safetensors_paths_cancelable(
            component_id,
            dialect,
            paths,
            prepared_pins,
            acquire_seals,
            &CancelFlag::new(),
            |_| Ok(()),
        )
    }

    /// Cancellation-aware, per-file progress counterpart of [`Self::inspect_safetensors_paths`]:
    /// polls `cancel`, verifies/pins each shard, parses its header, and invokes `on_file_checked`
    /// before moving to the next shard.
    pub fn inspect_safetensors_paths_cancelable(
        component_id: impl Into<String>,
        dialect: SourceDialect,
        paths: &[PathBuf],
        prepared_pins: Option<&PreparedFilePins>,
        acquire_seals: bool,
        cancel: &CancelFlag,
        mut on_file_checked: impl FnMut(&Path) -> Result<(), WeightPlanError>,
    ) -> Result<Self, WeightPlanError> {
        cancel.check_or(|| WeightPlanError::Canceled)?;
        let component_id = component_id.into();
        if paths.is_empty() {
            return Err(WeightPlanError::HeaderInspection {
                component_id,
                detail: "no checkpoint paths provided".into(),
            });
        }
        let mut artifact_seals = Vec::new();
        let mut headers = Vec::new();
        let mut seen_names = BTreeSet::new();
        let mut comfy_descriptors = BTreeMap::new();
        let mut quantization_tables = Vec::new();
        for path in paths {
            cancel.check_or(|| WeightPlanError::Canceled)?;
            collect_seal_for_path(
                &component_id,
                path,
                prepared_pins,
                acquire_seals,
                &mut artifact_seals,
            )?;
            cancel.check_or(|| WeightPlanError::Canceled)?;
            let file_headers = safetensors_path_tensor_headers(path).map_err(|err| {
                WeightPlanError::HeaderInspection {
                    component_id: component_id.clone(),
                    detail: format!("read safetensors headers from {}: {err}", path.display()),
                }
            })?;
            let small_descriptor = |h: &SafetensorsTensorHeader| {
                h.name.ends_with(".comfy_quant")
                    || h.name.ends_with(".weight.quant_state.bitsandbytes__nf4")
                    || h.name.ends_with(".comfy_attention.config")
                    || (h.name.ends_with(".weight.quant_map")
                        && h.dtype == Dtype::F32
                        && h.shape == [16])
            };
            let has_descriptors = file_headers.iter().any(small_descriptor);
            for h in file_headers {
                if !seen_names.insert(h.name.clone()) {
                    return Err(WeightPlanError::HeaderInspection {
                        component_id: component_id.clone(),
                        detail: format!(
                            "duplicate physical tensor '{}' across shards in {}",
                            h.name,
                            path.display()
                        ),
                    });
                }
                headers.push(h);
            }
            if has_descriptors {
                let payloads = read_safetensors_tensor_payloads(path, small_descriptor, 65_536)
                    .map_err(|err| WeightPlanError::HeaderInspection {
                        component_id: component_id.clone(),
                        detail: format!(
                            "read checkpoint descriptors from {}: {err}",
                            path.display()
                        ),
                    })?;
                comfy_descriptors.extend(payloads);
            }
            if let Some(table) = safetensors_path_quantization_metadata(path).map_err(|err| {
                WeightPlanError::HeaderInspection {
                    component_id: component_id.clone(),
                    detail: format!("read quantization metadata from {}: {err}", path.display()),
                }
            })? {
                quantization_tables.push(table);
            }
            on_file_checked(path)?;
        }
        let quantization_metadata =
            merge_shard_quantization_metadata(&component_id, &headers, &quantization_tables)?;
        artifact_seals.sort();
        artifact_seals.dedup();
        Ok(Self {
            component_id,
            dialect,
            lexical_paths: paths.to_vec(),
            artifact_seals,
            headers,
            gguf_tensors: Vec::new(),
            comfy_descriptors,
            quantization_metadata,
            component_config: None,
        })
    }
}

/// Merge `__metadata__._quantization_metadata` declarations across every shard of a component,
/// resolving each shard table's unique state-dict prefix against the complete header set and
/// failing closed if two shards declare conflicting descriptors for the same physical layer
/// (matching `checkpoint_codec::source::ProjectionSourceHeaders::select`).
fn merge_shard_quantization_metadata(
    component_id: &str,
    headers: &[SafetensorsTensorHeader],
    tables: &[String],
) -> Result<Option<String>, WeightPlanError> {
    match tables {
        [] => Ok(None),
        [single] => Ok(Some(single.clone())),
        many => {
            let by_name: BTreeMap<&str, &SafetensorsTensorHeader> =
                headers.iter().map(|h| (h.name.as_str(), h)).collect();
            let mut merged_layers = serde_json::Map::new();
            for table in many {
                let raw_layers =
                    crate::comfy_quant::quantization_metadata_layers(table).map_err(|err| {
                        WeightPlanError::MalformedPackedSurface {
                            component_id: component_id.to_owned(),
                            physical_key: "__metadata__._quantization_metadata".into(),
                            detail: err.to_string(),
                        }
                    })?;
                let parsed =
                    crate::comfy_quant::parse_quantization_metadata(table).map_err(|err| {
                        WeightPlanError::MalformedPackedSurface {
                            component_id: component_id.to_owned(),
                            physical_key: "__metadata__._quantization_metadata".into(),
                            detail: err.to_string(),
                        }
                    })?;
                let prefix = crate::checkpoint_codec::resolve_metadata_prefix(&by_name, &parsed)
                    .map_err(|err| WeightPlanError::MalformedPackedSurface {
                        component_id: component_id.to_owned(),
                        physical_key: "__metadata__._quantization_metadata".into(),
                        detail: err.to_string(),
                    })?;
                for (layer, descriptor) in raw_layers {
                    let full_base = format!("{prefix}{layer}");
                    if let Some(previous) =
                        merged_layers.insert(full_base.clone(), descriptor.clone())
                    {
                        if previous != descriptor {
                            return Err(WeightPlanError::MalformedPackedSurface {
                                component_id: component_id.to_owned(),
                                physical_key: format!("{full_base}.weight"),
                                detail: format!(
                                    "{full_base}: conflicting _quantization_metadata declarations across shards"
                                ),
                            });
                        }
                    }
                }
            }
            Ok(Some(
                serde_json::json!({
                    "format_version": "1.0",
                    "layers": merged_layers,
                })
                .to_string(),
            ))
        }
    }
}

fn collect_seal_for_path(
    component_id: &str,
    path: &Path,
    prepared_pins: Option<&PreparedFilePins>,
    acquire_seals: bool,
    seals: &mut Vec<String>,
) -> Result<(), WeightPlanError> {
    let abs = std::path::absolute(path).map_err(|err| WeightPlanError::ArtifactSealDrift {
        component_id: component_id.to_owned(),
        detail: format!("resolve lexical path {}: {err}", path.display()),
    })?;
    if let Some(pins) = prepared_pins {
        if let Some(pin) = pins.get(&abs) {
            pin.ensure_unchanged()
                .map_err(|err| WeightPlanError::ArtifactSealDrift {
                    component_id: component_id.to_owned(),
                    detail: format!("prepared pin drifted for {}: {err}", path.display()),
                })?;
            if let Some(digest) = pin.content_sha256() {
                seals.push(hex_digest(digest));
            }
            return Ok(());
        }
        if pins.is_prepared() {
            return Err(WeightPlanError::ArtifactSealDrift {
                component_id: component_id.to_owned(),
                detail: format!(
                    "prepared file pins missing checkpoint path {}",
                    path.display()
                ),
            });
        }
    }
    if acquire_seals {
        let seal = ArtifactSeal::pin(path).map_err(|err| WeightPlanError::ArtifactSealDrift {
            component_id: component_id.to_owned(),
            detail: format!("pin {}: {err}", path.display()),
        })?;
        if let Some(digest) = seal.content_sha256() {
            seals.push(hex_digest(digest));
        }
    }
    Ok(())
}

fn hex_digest(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Complete multi-component header inventory passed to [`compile_weight_plan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeaderInventory {
    pub components: BTreeMap<String, ComponentHeaderInventory>,
}

impl HeaderInventory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_component(mut self, component: ComponentHeaderInventory) -> Self {
        self.components
            .insert(component.component_id.clone(), component);
        self
    }

    pub fn insert(&mut self, component: ComponentHeaderInventory) {
        self.components
            .insert(component.component_id.clone(), component);
    }
}

/// Target compilation parameters for [`compile_weight_plan`].
#[derive(Clone, Debug)]
pub struct WeightPlanCompileTarget<'a> {
    pub backend: WeightPlanBackend,
    pub selected_tier: Option<Quant>,
    pub cancel: Option<&'a CancelFlag>,
}

impl<'a> WeightPlanCompileTarget<'a> {
    pub const fn new(backend: WeightPlanBackend, selected_tier: Option<Quant>) -> Self {
        Self {
            backend,
            selected_tier,
            cancel: None,
        }
    }

    pub const fn with_cancel(mut self, cancel: &'a CancelFlag) -> Self {
        self.cancel = Some(cancel);
        self
    }
}

/// Concrete codec details resolved for one planned logical tensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlannedTensorCodec {
    Dense,
    MlxAffine {
        bits: usize,
        group_size: usize,
        scales_key: String,
        biases_key: String,
    },
    StoredGgml {
        block: String,
        bits: usize,
        logical_shape: Vec<usize>,
    },
    GgufKQuant {
        ggml_type: GgufQuantType,
    },
    GgufContainer {
        ggml_type: GgufQuantType,
    },
    WeightOnly {
        dialect: crate::checkpoint_codec::WeightOnlyDialect,
    },
    ComfyQuant {
        format: String,
        companions: Vec<String>,
    },
}

impl PlannedTensorCodec {
    /// Whether this planned codec carries quantized/packed weights on disk (as opposed to dense
    /// floating-point tensors, including unquantized `F32`/`F16`/`Bf16` entries inside a `.gguf`
    /// container).
    pub const fn is_quantized(&self) -> bool {
        match self {
            Self::Dense => false,
            Self::WeightOnly { .. }
            | Self::MlxAffine { .. }
            | Self::StoredGgml { .. }
            | Self::ComfyQuant { .. } => true,
            Self::GgufKQuant { ggml_type } | Self::GgufContainer { ggml_type } => {
                ggml_type.inferred_tier().is_some()
            }
        }
    }
}

/// Resolved slice/transform from physical source tensor to logical tensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedRowSlice {
    pub row_start: usize,
    pub row_len: usize,
    pub half_swap: bool,
}

/// One compiled logical tensor plan entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledTensorPlan {
    pub logical_key: String,
    pub physical_key: String,
    pub codec_id: String,
    pub encoding: WeightEncoding,
    pub codec: PlannedTensorCodec,
    pub source_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    pub row_slice: Option<PlannedRowSlice>,
    pub layout_transform: LayoutTransform,
    pub planned_dtype: String,
    pub dtype_island: Option<String>,
    pub quant_decision: QuantDecision,
    pub source_bytes: u64,
    pub planned_resident_bytes: u64,
}

/// One compiled component plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledComponentPlan {
    pub component_id: String,
    pub dialect: SourceDialect,
    pub mapping_id: String,
    pub effective_tier: PlannedQuantTier,
    pub tier_floor_exception: Option<String>,
    pub tensors: Vec<CompiledTensorPlan>,
    pub companions: Vec<String>,
    pub dropped_keys: Vec<String>,
    pub source_bytes: u64,
    pub planned_resident_bytes: u64,
}

/// Per-codec accounting row in [`ComponentReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodecReceiptRow {
    pub codec_id: String,
    pub tensor_count: usize,
    pub source_bytes: u64,
    pub planned_resident_bytes: u64,
}

/// Portable, deterministic receipt for one compiled component (`WGT-1`, `M1`, `AP13`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentReceipt {
    pub component_id: String,
    pub dialect: SourceDialect,
    pub mapping_id: String,
    pub effective_tier: PlannedQuantTier,
    pub tier_floor_exception: Option<String>,
    pub tensor_count: usize,
    pub companion_count: usize,
    pub source_bytes: u64,
    pub planned_resident_bytes: u64,
    pub layout_transforms_applied: usize,
    pub quantized_tensor_count: usize,
    pub alignment_fallback_count: usize,
    pub codecs: Vec<CodecReceiptRow>,
    pub dtype_counts: BTreeMap<String, usize>,
    pub artifact_seals: Vec<String>,
}

/// Portable, deterministic, snapshot-testable receipt emitted **before GPU payload movement**
/// (`WGT-1`, `AC1`, `M1`, `AP13`).
///
/// Contains zero worker-local filesystem paths so identical logical artifacts produce identical
/// receipts and identical [`Self::plan_digest_sha256`] across hosts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightPlanReceipt {
    pub schema_version: u32,
    pub plan_id: String,
    pub backend: WeightPlanBackend,
    pub selected_tier: PlannedQuantTier,
    pub total_source_bytes: u64,
    pub total_planned_resident_bytes: u64,
    pub components: Vec<ComponentReceipt>,
    pub plan_digest_sha256: String,
}

#[derive(Serialize)]
struct ReceiptDigestPayload<'a> {
    schema_version: u32,
    plan_id: &'a str,
    backend: WeightPlanBackend,
    selected_tier: PlannedQuantTier,
    total_source_bytes: u64,
    total_planned_resident_bytes: u64,
    components: &'a [ComponentReceipt],
}

impl WeightPlanReceipt {
    /// Construct a finalized [`WeightPlanReceipt`] with deterministic canonical SHA-256 digest
    /// from compiled or non-safetensors component receipts (`WGT-1`, `AP13`).
    pub fn from_components(
        plan_id: impl Into<String>,
        backend: WeightPlanBackend,
        selected_tier: PlannedQuantTier,
        components: Vec<ComponentReceipt>,
    ) -> Result<Self, WeightPlanError> {
        let plan_id = plan_id.into();
        let mut total_source_bytes = 0u64;
        let mut total_planned_resident_bytes = 0u64;
        for component in &components {
            total_source_bytes = total_source_bytes.saturating_add(component.source_bytes);
            total_planned_resident_bytes =
                total_planned_resident_bytes.saturating_add(component.planned_resident_bytes);
        }
        let digest_payload = ReceiptDigestPayload {
            schema_version: WEIGHT_PLAN_SCHEMA_VERSION,
            plan_id: &plan_id,
            backend,
            selected_tier,
            total_source_bytes,
            total_planned_resident_bytes,
            components: &components,
        };
        let canonical_bytes =
            serde_json::to_vec(&digest_payload).map_err(|err| WeightPlanError::Serialization {
                detail: err.to_string(),
            })?;
        let digest: [u8; 32] = Sha256::digest(&canonical_bytes).into();
        Ok(Self {
            schema_version: WEIGHT_PLAN_SCHEMA_VERSION,
            plan_id,
            backend,
            selected_tier,
            total_source_bytes,
            total_planned_resident_bytes,
            components,
            plan_digest_sha256: hex_digest(&digest),
        })
    }

    /// Deterministic, sorted-key canonical JSON suitable for Tier 0 snapshot tests.
    pub fn canonical_json(&self) -> Result<String, WeightPlanError> {
        serde_json::to_string_pretty(self).map_err(|err| WeightPlanError::Serialization {
            detail: err.to_string(),
        })
    }

    /// Compact single-line canonical JSON.
    pub fn canonical_compact_json(&self) -> Result<String, WeightPlanError> {
        serde_json::to_string(self).map_err(|err| WeightPlanError::Serialization {
            detail: err.to_string(),
        })
    }
}

/// Complete compiled weight plan + typed pre-GPU [`WeightPlanReceipt`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledWeightPlan {
    pub plan_id: String,
    pub backend: WeightPlanBackend,
    pub selected_tier: PlannedQuantTier,
    pub components: Vec<CompiledComponentPlan>,
    pub receipt: WeightPlanReceipt,
}

impl CompiledWeightPlan {
    pub fn component(&self, component_id: &str) -> Option<&CompiledComponentPlan> {
        self.components
            .iter()
            .find(|c| c.component_id == component_id)
    }
}

/// Fail-closed typed errors produced during header-only [`compile_weight_plan`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WeightPlanError {
    #[error("invalid weight plan definition: {detail}")]
    InvalidPlanDefinition { detail: String },

    #[error("header inspection failed for component '{component_id}': {detail}")]
    HeaderInspection {
        component_id: String,
        detail: String,
    },

    #[error("artifact seal drift for component '{component_id}': {detail}")]
    ArtifactSealDrift {
        component_id: String,
        detail: String,
    },

    #[error("missing required component '{component_id}' in header inventory")]
    MissingRequiredComponent { component_id: String },

    #[error(
        "component '{component_id}': dialect mismatch — detected '{}', accepted {:?}",
        detected.as_str(),
        accepted.iter().map(|d| d.as_str()).collect::<Vec<_>>()
    )]
    DialectMismatch {
        component_id: String,
        detected: SourceDialect,
        accepted: Vec<SourceDialect>,
    },

    #[error("component '{component_id}': missing required logical key '{logical_key}'")]
    MissingRequiredKey {
        component_id: String,
        logical_key: String,
    },

    #[error("component '{component_id}': missing required logical prefix '{prefix}'")]
    MissingRequiredPrefix {
        component_id: String,
        prefix: String,
    },

    #[error(
        "component '{component_id}': expected at least {expected_min} logical tensors, found {actual}"
    )]
    InsufficientTensors {
        component_id: String,
        expected_min: usize,
        actual: usize,
    },

    #[error(
        "component '{component_id}': missing indexed block {block_index} (expected prefix '{expected_prefix}')"
    )]
    MissingIndexedBlock {
        component_id: String,
        block_index: usize,
        expected_prefix: String,
    },

    #[error("component '{component_id}': unmapped physical key '{physical_key}'")]
    UnmappedPhysicalKey {
        component_id: String,
        physical_key: String,
    },

    #[error(
        "component '{component_id}': duplicate logical key '{logical_key}' mapped from both '{first_physical}' and '{second_physical}'"
    )]
    DuplicateLogicalKey {
        component_id: String,
        logical_key: String,
        first_physical: String,
        second_physical: String,
    },

    #[error(
        "component '{component_id}': tensor '{logical_key}' shape mismatch — expected {expected:?}, got {actual:?}"
    )]
    ShapeMismatch {
        component_id: String,
        logical_key: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error(
        "component '{component_id}': tensor '{logical_key}' rank mismatch — expected {expected_rank}, got {actual_rank}"
    )]
    RankMismatch {
        component_id: String,
        logical_key: String,
        expected_rank: usize,
        actual_rank: usize,
    },

    #[error(
        "component '{component_id}': tensor '{logical_key}' encoding '{}' not in allowed set {:?}",
        actual.label(),
        allowed.iter().map(|e| e.label()).collect::<Vec<_>>()
    )]
    EncodingNotAllowed {
        component_id: String,
        logical_key: String,
        actual: WeightEncoding,
        allowed: Vec<WeightEncoding>,
    },

    #[error("component '{component_id}': physical tensor '{physical_key}' has unsupported stored format '{format}'")]
    UnsupportedCodec {
        component_id: String,
        physical_key: String,
        format: String,
    },

    #[error("component '{component_id}': malformed packed surface for '{physical_key}': {detail}")]
    MalformedPackedSurface {
        component_id: String,
        physical_key: String,
        detail: String,
    },

    #[error("component '{component_id}': layout transform '{transform}' failed on '{logical_key}': {detail}")]
    LayoutTransformFailed {
        component_id: String,
        logical_key: String,
        transform: String,
        detail: String,
    },

    #[error(
        "component '{component_id}': quantization alignment refused for '{logical_key}' (in_features={in_features} not divisible by group_size={group_size})"
    )]
    QuantAlignmentRefused {
        component_id: String,
        logical_key: String,
        in_features: usize,
        group_size: usize,
    },

    #[error(
        "component '{component_id}': tier-integrity violation — effective tier '{}' sits above selected tier '{}' without a declared TierFloor exception",
        effective_tier.as_str(),
        selected_tier.as_str()
    )]
    TierIntegrityViolation {
        component_id: String,
        effective_tier: PlannedQuantTier,
        selected_tier: PlannedQuantTier,
    },

    #[error("weight plan compilation cancelled")]
    Canceled,

    #[error("weight plan serialization failed: {detail}")]
    Serialization { detail: String },
}

impl From<WeightPlanError> for crate::Error {
    fn from(err: WeightPlanError) -> Self {
        match err {
            WeightPlanError::Canceled => Self::Canceled,
            WeightPlanError::DialectMismatch { .. }
            | WeightPlanError::UnsupportedCodec { .. }
            | WeightPlanError::TierIntegrityViolation { .. } => Self::Unsupported(err.to_string()),
            other => Self::Msg(other.to_string()),
        }
    }
}

/// Compile a declarative [`WeightPlan`] purely from checkpoint headers (`HeaderInventory`),
/// verifying dialects, codecs, key mappings, layout/dtype/quant rules, tier integrity, and
/// expectations **before any GPU payload movement** (`WGT-1`, `AC1`, `M1`, `AP13`).
pub fn compile_weight_plan(
    plan: &WeightPlan,
    inventory: &HeaderInventory,
    codecs: &CheckpointCodecRegistry,
    target: WeightPlanCompileTarget<'_>,
) -> Result<CompiledWeightPlan, WeightPlanError> {
    if target.cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(WeightPlanError::Canceled);
    }
    plan.validate_definition()?;

    let selected_tier = PlannedQuantTier::from_option_quant(target.selected_tier);
    let mut compiled_components = Vec::new();
    let mut component_receipts = Vec::new();

    // Sort components by component_id for deterministic compilation & receipt ordering.
    let mut ordered_plans: Vec<&ComponentPlan> = plan.components.iter().collect();
    ordered_plans.sort_by(|a, b| a.component_id.cmp(&b.component_id));

    for comp_plan in ordered_plans {
        if target.cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(WeightPlanError::Canceled);
        }
        let Some(comp_inv) = inventory.components.get(&comp_plan.component_id) else {
            if comp_plan.required {
                return Err(WeightPlanError::MissingRequiredComponent {
                    component_id: comp_plan.component_id.clone(),
                });
            }
            continue;
        };
        let (compiled, receipt) = compile_component(
            comp_plan,
            plan,
            comp_inv,
            codecs,
            target.backend,
            selected_tier,
            target.cancel,
        )?;
        compiled_components.push(compiled);
        component_receipts.push(receipt);
    }

    let receipt = WeightPlanReceipt::from_components(
        plan.plan_id.clone(),
        target.backend,
        selected_tier,
        component_receipts,
    )?;

    Ok(CompiledWeightPlan {
        plan_id: plan.plan_id.clone(),
        backend: target.backend,
        selected_tier,
        components: compiled_components,
        receipt,
    })
}

fn compile_component(
    plan: &ComponentPlan,
    model_plan: &WeightPlan,
    inv: &ComponentHeaderInventory,
    codecs: &CheckpointCodecRegistry,
    backend: WeightPlanBackend,
    selected_tier: PlannedQuantTier,
    cancel: Option<&CancelFlag>,
) -> Result<(CompiledComponentPlan, ComponentReceipt), WeightPlanError> {
    if !plan.accepted_dialects.contains(&inv.dialect) {
        return Err(WeightPlanError::DialectMismatch {
            component_id: plan.component_id.clone(),
            detected: inv.dialect,
            accepted: plan.accepted_dialects.clone(),
        });
    }

    let dialect_rules = plan.key_rules.rules_for_dialect(inv.dialect);
    let mapping_id = if plan.key_rules.mapping_id.is_empty() {
        format!("{}-identity", plan.component_id)
    } else {
        plan.key_rules.mapping_id.clone()
    };

    let w4a8_delegation = if inv.dialect == SourceDialect::Gguf {
        crate::w4a8_int8::W4A8Delegation::default()
    } else {
        crate::w4a8_int8::delegate_projections(&inv.headers, &inv.comfy_descriptors).map_err(
            |detail| WeightPlanError::MalformedPackedSurface {
                component_id: plan.component_id.clone(),
                physical_key: ".comfy_quant".into(),
                detail,
            },
        )?
    };

    let (effective_tier, tier_floor_exception) = resolve_component_tier(
        plan,
        inv,
        &w4a8_delegation,
        selected_tier,
        model_plan.tier_integrity.enforce_strict,
    )?;

    let mut tensors = Vec::new();
    let mut companions = Vec::new();
    let mut dropped_keys = Vec::new();
    let mut logical_owners: BTreeMap<String, (String, bool)> = BTreeMap::new();

    if inv.dialect == SourceDialect::Gguf {
        compile_gguf_tensors(
            plan,
            inv,
            codecs,
            backend,
            dialect_rules,
            effective_tier,
            cancel,
            &mut tensors,
            &mut dropped_keys,
            &mut logical_owners,
        )?;
    } else {
        compile_safetensors_like(
            plan,
            model_plan
                .weight_only_components
                .get(&plan.component_id)
                .copied(),
            inv,
            &w4a8_delegation,
            codecs,
            backend,
            dialect_rules,
            effective_tier,
            cancel,
            &mut tensors,
            &mut companions,
            &mut dropped_keys,
            &mut logical_owners,
        )?;
    }

    tensors.sort_by(|a, b| a.logical_key.cmp(&b.logical_key));
    companions.sort();
    dropped_keys.sort();

    verify_expectations(plan, &tensors)?;

    // Build deterministic per-codec & dtype receipt aggregates.
    let mut codec_rows: BTreeMap<String, CodecReceiptRow> = BTreeMap::new();
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut layout_transforms_applied = 0usize;
    let mut quantized_tensor_count = 0usize;
    let mut alignment_fallback_count = 0usize;
    let mut source_bytes = 0_u64;
    let mut planned_resident_bytes = 0_u64;

    for t in &tensors {
        source_bytes = source_bytes.saturating_add(t.source_bytes);
        planned_resident_bytes = planned_resident_bytes.saturating_add(t.planned_resident_bytes);
        if t.layout_transform != LayoutTransform::Identity {
            layout_transforms_applied += 1;
        }
        match t.quant_decision {
            QuantDecision::Quantize { .. } => quantized_tensor_count += 1,
            QuantDecision::Unaligned { .. } => alignment_fallback_count += 1,
            QuantDecision::KeepDense { .. } => {
                if t.codec.is_quantized() {
                    quantized_tensor_count += 1;
                }
            }
        }
        *dtype_counts.entry(t.planned_dtype.clone()).or_insert(0) += 1;
        let row = codec_rows
            .entry(t.codec_id.clone())
            .or_insert_with(|| CodecReceiptRow {
                codec_id: t.codec_id.clone(),
                tensor_count: 0,
                source_bytes: 0,
                planned_resident_bytes: 0,
            });
        row.tensor_count += 1;
        row.source_bytes = row.source_bytes.saturating_add(t.source_bytes);
        row.planned_resident_bytes = row
            .planned_resident_bytes
            .saturating_add(t.planned_resident_bytes);
    }

    let mut artifact_seals = inv.artifact_seals.clone();
    artifact_seals.sort();
    artifact_seals.dedup();

    let receipt = ComponentReceipt {
        component_id: plan.component_id.clone(),
        dialect: inv.dialect,
        mapping_id: mapping_id.clone(),
        effective_tier,
        tier_floor_exception: tier_floor_exception.clone(),
        tensor_count: tensors.len(),
        companion_count: companions.len(),
        source_bytes,
        planned_resident_bytes,
        layout_transforms_applied,
        quantized_tensor_count,
        alignment_fallback_count,
        codecs: codec_rows.into_values().collect(),
        dtype_counts,
        artifact_seals,
    };

    let compiled = CompiledComponentPlan {
        component_id: plan.component_id.clone(),
        dialect: inv.dialect,
        mapping_id,
        effective_tier,
        tier_floor_exception,
        tensors,
        companions,
        dropped_keys,
        source_bytes,
        planned_resident_bytes,
    };

    Ok((compiled, receipt))
}

fn resolve_component_tier(
    plan: &ComponentPlan,
    inv: &ComponentHeaderInventory,
    w4a8_delegation: &crate::w4a8_int8::W4A8Delegation,
    selected_tier: PlannedQuantTier,
    enforce_tier_integrity: bool,
) -> Result<(PlannedQuantTier, Option<String>), WeightPlanError> {
    // Determine the component's requested/stored effective tier.
    // 1. Explicit override takes precedence when declared.
    // 2. Otherwise, pre-quantized artifacts carry their inferred source tier.
    // 3. Otherwise (dense source), if load-time quantization is disabled (`!quant_predicate.enabled`),
    //    the component stays Dense and MUST be checked against `TierIntegrityPolicy` / `TierFloor`.
    let mut effective = if let Some(override_tier) = plan.tier.override_tier {
        override_tier
    } else if let Some(inferred) = infer_source_tier(inv, w4a8_delegation) {
        inferred
    } else if !plan.quant_predicate.enabled {
        PlannedQuantTier::Dense
    } else {
        selected_tier
    };

    let mut exception_id = None;
    if let Some(floor) = &plan.tier.floor {
        let floor_rank = fidelity_rank(floor.minimum_tier.to_option_quant());
        let effective_rank = fidelity_rank(effective.to_option_quant());
        if effective_rank < floor_rank {
            effective = floor.minimum_tier;
        }
        if is_above_selected_tier(effective.to_option_quant(), selected_tier.to_option_quant())
            && fidelity_rank(effective.to_option_quant()) <= floor_rank
        {
            exception_id = Some(floor.exception_id.clone());
        }
    }

    if enforce_tier_integrity
        && is_above_selected_tier(effective.to_option_quant(), selected_tier.to_option_quant())
        && exception_id.is_none()
    {
        return Err(WeightPlanError::TierIntegrityViolation {
            component_id: plan.component_id.clone(),
            effective_tier: effective,
            selected_tier,
        });
    }

    Ok((effective, exception_id))
}

fn dominant_quantized_tier(
    totals: BTreeMap<PlannedQuantTier, (u64, usize)>,
) -> Option<PlannedQuantTier> {
    totals
        .into_iter()
        .max_by(
            |(tier_a, (bytes_a, count_a)), (tier_b, (bytes_b, count_b))| {
                bytes_a
                    .cmp(bytes_b)
                    .then_with(|| count_a.cmp(count_b))
                    .then_with(|| {
                        // Canonical tie-break: prefer lower-fidelity (smaller-bit) quantized tier so
                        // mixed-quant files remain completely independent of header ordering.
                        fidelity_rank(tier_b.to_option_quant())
                            .cmp(&fidelity_rank(tier_a.to_option_quant()))
                    })
            },
        )
        .map(|(tier, _)| tier)
}

fn infer_source_tier(
    inv: &ComponentHeaderInventory,
    w4a8_delegation: &crate::w4a8_int8::W4A8Delegation,
) -> Option<PlannedQuantTier> {
    if let Some(cfg) = &inv.component_config {
        if let Some(bits) = cfg
            .get("quantization")
            .and_then(|q| q.get("bits"))
            .or_else(|| cfg.get("bits"))
            .and_then(serde_json::Value::as_u64)
        {
            return match bits {
                4 => Some(PlannedQuantTier::Q4),
                8 => Some(PlannedQuantTier::Q8),
                _ => None,
            };
        }
    }
    if inv.dialect == SourceDialect::Gguf {
        let mut ordered: Vec<&GgufTensorHeader> = inv.gguf_tensors.iter().collect();
        ordered.sort_by(|a, b| a.name.cmp(&b.name));
        let mut totals: BTreeMap<PlannedQuantTier, (u64, usize)> = BTreeMap::new();
        for t in ordered {
            if let Some(tier) = t.quant_type.inferred_tier() {
                let entry = totals.entry(tier).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(t.data_bytes);
                entry.1 += 1;
            }
        }
        return dominant_quantized_tier(totals);
    }
    let mut totals: BTreeMap<PlannedQuantTier, (u64, usize)> = BTreeMap::new();
    for h in &inv.headers {
        if let Some(geom) = stored_ggml_header_geometry(h) {
            let tier = match geom.block {
                StoredGgmlBlock::Q8_0 => PlannedQuantTier::Q8,
                StoredGgmlBlock::Q4_0 | StoredGgmlBlock::Q4_1 | StoredGgmlBlock::Q4K => {
                    PlannedQuantTier::Q4
                }
            };
            let entry = totals.entry(tier).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(h.data_bytes);
            entry.1 += 1;
        }
    }
    for geom in w4a8_delegation.projections.values() {
        let entry = totals.entry(PlannedQuantTier::Q4).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(geom.resident_bytes() as u64);
        entry.1 += 1;
    }
    dominant_quantized_tier(totals)
}

#[allow(clippy::too_many_arguments)]
fn compile_gguf_tensors(
    plan: &ComponentPlan,
    inv: &ComponentHeaderInventory,
    codecs: &CheckpointCodecRegistry,
    backend: WeightPlanBackend,
    dialect_rules: Option<&DialectKeyRules>,
    effective_tier: PlannedQuantTier,
    cancel: Option<&CancelFlag>,
    tensors: &mut Vec<CompiledTensorPlan>,
    dropped_keys: &mut Vec<String>,
    logical_owners: &mut BTreeMap<String, (String, bool)>,
) -> Result<(), WeightPlanError> {
    let mut ordered: Vec<&GgufTensorHeader> = inv.gguf_tensors.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(&b.name));

    for header in ordered {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(WeightPlanError::Canceled);
        }
        let encoding = header.quant_type.encoding();
        let codec_reg =
            codecs
                .for_encoding(encoding)
                .ok_or_else(|| WeightPlanError::UnsupportedCodec {
                    component_id: plan.component_id.clone(),
                    physical_key: header.name.clone(),
                    format: encoding.label().to_owned(),
                })?;
        let planned_codec = if header.quant_type.is_k_quant() {
            PlannedTensorCodec::GgufKQuant {
                ggml_type: header.quant_type,
            }
        } else {
            PlannedTensorCodec::GgufContainer {
                ggml_type: header.quant_type,
            }
        };
        let mapped = map_physical_key(
            &plan.component_id,
            &header.name,
            &header.shape,
            dialect_rules,
            plan.expectations.allow_extra_keys,
        )?;
        match mapped {
            KeyMapOutcome::Dropped => dropped_keys.push(header.name.clone()),
            KeyMapOutcome::IgnoredOtherComponent => {}
            KeyMapOutcome::Mapped(outputs) => {
                let output_count = outputs.len() as u64;
                for (idx, out) in outputs.into_iter().enumerate() {
                    if !register_logical_owner(
                        &plan.component_id,
                        &out.logical_key,
                        &header.name,
                        out.alias_overwrite,
                        logical_owners,
                        tensors,
                    )? {
                        continue;
                    }
                    let (layout_transform, post_shape) =
                        resolve_layout(plan, backend, inv.dialect, &out.logical_key, &out.shape)?;
                    let (planned_dtype_spec, island) = plan.dtype_policy.resolve(&out.logical_key);
                    let source_bytes = if idx == 0 { header.data_bytes } else { 0 };
                    let planned_resident_bytes = header.data_bytes / output_count.max(1);
                    let quant_decision = if header.quant_type.inferred_tier().is_some() {
                        QuantDecision::KeepDense {
                            reason: "already_packed_gguf".into(),
                        }
                    } else if effective_tier != PlannedQuantTier::Dense {
                        eval_quant_decision(plan, &out.logical_key, &post_shape)?
                    } else {
                        QuantDecision::KeepDense {
                            reason: "dense_tier".into(),
                        }
                    };
                    tensors.push(CompiledTensorPlan {
                        logical_key: out.logical_key,
                        physical_key: header.name.clone(),
                        codec_id: codec_reg.codec_id.to_owned(),
                        encoding,
                        codec: planned_codec.clone(),
                        source_shape: header.shape.clone(),
                        logical_shape: post_shape,
                        row_slice: out.row_slice,
                        layout_transform,
                        planned_dtype: planned_dtype_spec.resolve_label(None).to_owned(),
                        dtype_island: island.map(ToOwned::to_owned),
                        quant_decision,
                        source_bytes,
                        planned_resident_bytes,
                    });
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComponentOwnership {
    Active,
    Dropped,
    IgnoredOtherComponent,
}

/// Pre-classify whether a physical key belongs to the active component, is explicitly dropped via
/// `DropExact`, or belongs to another component in a fused multi-component checkpoint.
fn classify_component_ownership(
    physical_key: &str,
    dialect_rules: Option<&DialectKeyRules>,
    allow_extra_keys: bool,
) -> ComponentOwnership {
    let Some(rules) = dialect_rules else {
        return ComponentOwnership::Active;
    };
    for rule in &rules.rules {
        if let KeyRule::DropExact { exact } = rule {
            if physical_key == exact {
                return ComponentOwnership::Dropped;
            }
        }
    }
    if !rules.fused_component_prefixes.is_empty() {
        let matched = rules
            .fused_component_prefixes
            .iter()
            .any(|prefix| physical_key.starts_with(prefix.as_str()));
        if !matched && (rules.ignore_other_fused_components || allow_extra_keys) {
            return ComponentOwnership::IgnoredOtherComponent;
        }
    }
    ComponentOwnership::Active
}

#[allow(clippy::too_many_arguments)]
fn compile_safetensors_like(
    plan: &ComponentPlan,
    weight_only: Option<crate::checkpoint_codec::WeightOnlyDialect>,
    inv: &ComponentHeaderInventory,
    w4a8_delegation: &crate::w4a8_int8::W4A8Delegation,
    codecs: &CheckpointCodecRegistry,
    backend: WeightPlanBackend,
    dialect_rules: Option<&DialectKeyRules>,
    effective_tier: PlannedQuantTier,
    cancel: Option<&CancelFlag>,
    tensors: &mut Vec<CompiledTensorPlan>,
    companions: &mut Vec<String>,
    dropped_keys: &mut Vec<String>,
    logical_owners: &mut BTreeMap<String, (String, bool)>,
) -> Result<(), WeightPlanError> {
    let by_name: BTreeMap<&str, &SafetensorsTensorHeader> =
        inv.headers.iter().map(|h| (h.name.as_str(), h)).collect();

    // Filter out the pre-validated native packed W4A8 (`asym_w4a8_int8`) projections before
    // ComfyUI descriptor reconciliation (matching `checkpoint_codec::plan_safetensors_delegating_w4a8`).
    // File-level `_quantization_metadata` is deliberately NOT stripped so a checkpoint declaring a
    // delegated layer twice still fails closed.
    let non_w4a8_by_name: BTreeMap<&str, &SafetensorsTensorHeader> = by_name
        .iter()
        .filter(|(name, _)| !w4a8_delegation.owns(name))
        .map(|(&k, &v)| (k, v))
        .collect();
    let non_w4a8_descriptors: BTreeMap<String, Vec<u8>> = inv
        .comfy_descriptors
        .iter()
        .filter(|(name, _)| !w4a8_delegation.owns(name))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    // Reuse `checkpoint_codec`'s shared ComfyUI descriptor reconciliation on all non-W4A8 layers:
    // - unique relative state-dict prefix resolution for `_quantization_metadata`,
    // - authoritative `.comfy_quant` blob vs `_quantization_metadata` conflict detection,
    // - standalone `into_complete()` validation (e.g. `Int8NotPerRow`).
    let comfy_descriptors: BTreeMap<String, ComfyQuantDescriptor> =
        resolve_comfy_quant_descriptors(
            &non_w4a8_by_name,
            &non_w4a8_descriptors,
            inv.quantization_metadata.as_deref(),
            false,
            false,
        )
        .map_err(|err| WeightPlanError::MalformedPackedSurface {
            component_id: plan.component_id.clone(),
            physical_key: "__metadata__._quantization_metadata".into(),
            detail: err.to_string(),
        })?;

    // Parse optional stored-GGML width contract from component `config.json`.
    let stored_ggml_widths: Option<StoredGgmlWidths> = match &inv.component_config {
        Some(cfg) => StoredGgmlWidths::from_config(cfg).map_err(|err| {
            WeightPlanError::MalformedPackedSurface {
                component_id: plan.component_id.clone(),
                physical_key: "config.json".into(),
                detail: err.to_string(),
            }
        })?,
        None => None,
    };

    // Optional MLX affine config hints (`bits`, `group_size`).
    let config_affine_bits = inv
        .component_config
        .as_ref()
        .and_then(|c| {
            c.get("quantization")
                .and_then(|q| q.get("bits"))
                .or_else(|| c.get("bits"))
        })
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let config_affine_group_size = inv
        .component_config
        .as_ref()
        .and_then(|c| c.get("quantization"))
        .and_then(|q| q.get("group_size"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());

    // Scope companion ownership strictly to tensors belonging to the active component so sibling
    // fused components' companions never leak into this component's receipt or byte totals.
    let mut packed = BTreeMap::new();
    let mut weight_only_companions = BTreeMap::new();
    if let Some(dialect) = weight_only {
        let headers = inv
            .headers
            .iter()
            .cloned()
            .map(|h| (h.name.clone(), h))
            .collect();
        if inv.quantization_metadata.is_some() {
            return Err(WeightPlanError::MalformedPackedSurface {
                component_id: plan.component_id.clone(),
                physical_key: "__metadata__._quantization_metadata".into(),
                detail: format!("conflicts with {}", dialect.id()),
            });
        }
        let logical = crate::checkpoint_codec::plan_weight_only_projections(
            dialect,
            codecs,
            &headers,
            |key| {
                matches!(
                    classify_component_ownership(
                        key,
                        dialect_rules,
                        plan.expectations.allow_extra_keys
                    ),
                    ComponentOwnership::Active
                )
            },
            |name| {
                inv.comfy_descriptors
                    .get(name)
                    .cloned()
                    .ok_or_else(|| crate::Error::Msg(format!("missing {name}")))
            },
        )
        .map_err(|e| WeightPlanError::MalformedPackedSurface {
            component_id: plan.component_id.clone(),
            physical_key: dialect.id().into(),
            detail: e.to_string(),
        })?;
        packed.extend(
            logical
                .tensors
                .into_iter()
                .map(|row| (row.physical_key.clone(), row)),
        );
        weight_only_companions.extend(
            logical
                .companions
                .into_iter()
                .map(|c| (c.physical_key.clone(), c)),
        );
    }
    let mut consumed_companions: BTreeSet<String> = BTreeSet::new();
    let mut owner_companions: BTreeMap<String, Vec<&SafetensorsTensorHeader>> = BTreeMap::new();
    for h in by_name.values() {
        if let Some(companion) = weight_only_companions.get(&h.name) {
            consumed_companions.insert(h.name.clone());
            owner_companions
                .entry(companion.owner_physical_key.clone())
                .or_default()
                .push(h);
            continue;
        }
        let Some((base, suffix)) = h.name.rsplit_once('.') else {
            continue;
        };
        let is_comfy_companion = matches!(
            suffix,
            "comfy_quant"
                | "weight_scale"
                | "weight_scale_2"
                | "input_scale"
                | "scale_weight"
                | "scale_input"
                | "weight_codebook"
                | "weight_s_channel"
                | "weight_s_rel"
        );
        let is_affine_companion = matches!(suffix, "scales" | "biases");
        if !is_comfy_companion && !is_affine_companion {
            continue;
        }
        match classify_component_ownership(
            &h.name,
            dialect_rules,
            plan.expectations.allow_extra_keys,
        ) {
            ComponentOwnership::IgnoredOtherComponent => {
                consumed_companions.insert(h.name.clone());
                continue;
            }
            ComponentOwnership::Dropped => {
                dropped_keys.push(h.name.clone());
                consumed_companions.insert(h.name.clone());
                continue;
            }
            ComponentOwnership::Active => {}
        }
        let owner = format!("{base}.weight");
        if is_comfy_companion {
            if !by_name.contains_key(owner.as_str()) {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: plan.component_id.clone(),
                    physical_key: h.name.clone(),
                    detail: format!("orphan companion tensor without owner '{owner}'"),
                });
            }
            consumed_companions.insert(h.name.clone());
            owner_companions.entry(owner).or_default().push(h);
        } else {
            let sibling_scales = format!("{base}.scales");
            let sibling_biases = format!("{base}.biases");
            if !by_name.contains_key(owner.as_str())
                || !by_name.contains_key(sibling_scales.as_str())
                || !by_name.contains_key(sibling_biases.as_str())
            {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: plan.component_id.clone(),
                    physical_key: h.name.clone(),
                    detail: format!(
                        "incomplete MLX affine triple: requires '{owner}', '{sibling_scales}', and '{sibling_biases}'"
                    ),
                });
            }
            consumed_companions.insert(h.name.clone());
            owner_companions.entry(owner).or_default().push(h);
        }
    }

    // Validate stored-GGML width overrides across the component when declared.
    if let Some(widths) = &stored_ggml_widths {
        if inv.dialect == SourceDialect::SingleFile
            && inv
                .lexical_paths
                .first()
                .and_then(|p| p.parent())
                .is_some_and(|dir| dir.join("split_model.json").is_file())
        {
            // Multi-expert split tiers (e.g. VACE-Fun) record `overrides[*].count` across all
            // experts together; validate every stored block in this single expert file against
            // `widths.admit` without requiring the full multi-expert aggregate count in one file.
            for h in &inv.headers {
                if let (Some(base), Some(geom)) = (
                    h.name.strip_suffix(".weight"),
                    stored_ggml_header_geometry(h),
                ) {
                    widths.admit(base, geom.block).map_err(|err| {
                        WeightPlanError::MalformedPackedSurface {
                            component_id: plan.component_id.clone(),
                            physical_key: h.name.clone(),
                            detail: err.to_string(),
                        }
                    })?;
                }
            }
        } else {
            widths.admit_headers(&inv.headers).map_err(|err| {
                WeightPlanError::MalformedPackedSurface {
                    component_id: plan.component_id.clone(),
                    physical_key: "config.json".into(),
                    detail: err.to_string(),
                }
            })?;
        }
    }

    for header in by_name.values() {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(WeightPlanError::Canceled);
        }
        if consumed_companions.contains(&header.name) {
            continue;
        }
        match classify_component_ownership(
            &header.name,
            dialect_rules,
            plan.expectations.allow_extra_keys,
        ) {
            ComponentOwnership::IgnoredOtherComponent => continue,
            ComponentOwnership::Dropped => {
                dropped_keys.push(header.name.clone());
                continue;
            }
            ComponentOwnership::Active => {}
        }

        if header.name.ends_with(".comfy_attention.config") {
            let payload = inv
                .comfy_descriptors
                .get(&header.name)
                .map(Vec::as_slice)
                .unwrap_or_default();
            crate::checkpoint_codec::checkpoint_execution_metadata(
                &header.name,
                &format!("{:?}", header.dtype),
                &header.shape,
                payload,
            )
            .map_err(|err| WeightPlanError::MalformedPackedSurface {
                component_id: plan.component_id.clone(),
                physical_key: header.name.clone(),
                detail: err.to_string(),
            })?;
            dropped_keys.push(header.name.clone());
            continue;
        }

        // Classify stored format & logical geometry from header + companions.
        let (encoding, codec_id, planned_codec, logical_source_shape, already_packed) =
            if let (Some(dialect), Some(row)) = (weight_only, packed.get(&header.name)) {
                (
                    row.encoding,
                    row.codec_id,
                    PlannedTensorCodec::WeightOnly { dialect },
                    row.shape.clone(),
                    true,
                )
            } else {
                classify_safetensors_header(
                    &plan.component_id,
                    header,
                    &by_name,
                    w4a8_delegation,
                    &comfy_descriptors,
                    config_affine_bits,
                    config_affine_group_size,
                    codecs,
                )?
            };

        let mapped = map_physical_key(
            &plan.component_id,
            &header.name,
            &logical_source_shape,
            dialect_rules,
            plan.expectations.allow_extra_keys,
        )?;

        match mapped {
            KeyMapOutcome::Dropped => dropped_keys.push(header.name.clone()),
            KeyMapOutcome::IgnoredOtherComponent => {}
            KeyMapOutcome::Mapped(outputs) => {
                let output_count = outputs.len() as u64;
                let (owned_comp_source_bytes, owned_comp_retained_bytes) = owner_companions
                    .get(&header.name)
                    .map(|list| {
                        let source = list
                            .iter()
                            .fold(0_u64, |acc, c| acc.saturating_add(c.data_bytes));
                        let retained = list
                            .iter()
                            .map(|c| {
                                weight_only_companions.get(&c.name).map_or_else(
                                    || {
                                        if c.name.ends_with(".comfy_quant") {
                                            0
                                        } else {
                                            c.data_bytes
                                        }
                                    },
                                    |component| component.resident_bytes,
                                )
                            })
                            .fold(0_u64, u64::saturating_add);
                        (source, retained)
                    })
                    .unwrap_or((0, 0));
                let total_packed_resident =
                    header.data_bytes.saturating_add(owned_comp_retained_bytes);
                let packed_share = total_packed_resident / output_count.max(1);
                let packed_rem = total_packed_resident % output_count.max(1);

                for (idx, out) in outputs.into_iter().enumerate() {
                    if !register_logical_owner(
                        &plan.component_id,
                        &out.logical_key,
                        &header.name,
                        out.alias_overwrite,
                        logical_owners,
                        tensors,
                    )? {
                        continue;
                    }
                    let (layout_transform, post_shape) =
                        resolve_layout(plan, backend, inv.dialect, &out.logical_key, &out.shape)?;
                    let is_integer_buffer = !already_packed
                        && matches!(
                            encoding,
                            WeightEncoding::Int64
                                | WeightEncoding::Int32
                                | WeightEncoding::Int16
                                | WeightEncoding::UInt32
                        );
                    let (planned_dtype_spec, island) = plan.dtype_policy.resolve(&out.logical_key);
                    let planned_dtype = if is_integer_buffer {
                        header.dtype.as_str().to_ascii_lowercase()
                    } else {
                        planned_dtype_spec
                            .resolve_label(Some(header.dtype))
                            .to_owned()
                    };
                    let quant_decision = if already_packed {
                        QuantDecision::KeepDense {
                            reason: "already_packed_source".into(),
                        }
                    } else if is_integer_buffer {
                        QuantDecision::KeepDense {
                            reason: "integer_buffer".into(),
                        }
                    } else if effective_tier != PlannedQuantTier::Dense {
                        eval_quant_decision(plan, &out.logical_key, &post_shape)?
                    } else {
                        QuantDecision::KeepDense {
                            reason: "dense_tier".into(),
                        }
                    };

                    let source_bytes = if idx == 0 {
                        header.data_bytes.saturating_add(owned_comp_source_bytes)
                    } else {
                        0
                    };
                    let planned_resident_bytes = if already_packed {
                        if idx == 0 {
                            packed_share.saturating_add(packed_rem)
                        } else {
                            packed_share
                        }
                    } else if is_integer_buffer {
                        if idx == 0 {
                            header.data_bytes
                        } else {
                            0
                        }
                    } else {
                        estimate_planned_bytes(
                            &post_shape,
                            planned_dtype_spec.element_bytes(Some(header.dtype)),
                            effective_tier,
                            &quant_decision,
                        )
                    };

                    tensors.push(CompiledTensorPlan {
                        logical_key: out.logical_key,
                        physical_key: header.name.clone(),
                        codec_id: codec_id.to_owned(),
                        encoding,
                        codec: planned_codec.clone(),
                        source_shape: logical_source_shape.clone(),
                        logical_shape: post_shape,
                        row_slice: out.row_slice,
                        layout_transform,
                        planned_dtype,
                        dtype_island: island.map(ToOwned::to_owned),
                        quant_decision,
                        source_bytes,
                        planned_resident_bytes,
                    });
                }
            }
        }
    }

    // Record only companions whose owner weight survived into this component's compiled tensor set.
    let surviving_owners: BTreeSet<&str> =
        tensors.iter().map(|t| t.physical_key.as_str()).collect();
    for (owner, list) in owner_companions {
        if surviving_owners.contains(owner.as_str()) {
            for c in list {
                companions.push(c.name.clone());
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn classify_safetensors_header(
    component_id: &str,
    header: &SafetensorsTensorHeader,
    by_name: &BTreeMap<&str, &SafetensorsTensorHeader>,
    w4a8_delegation: &crate::w4a8_int8::W4A8Delegation,
    comfy_descriptors: &BTreeMap<String, ComfyQuantDescriptor>,
    config_affine_bits: Option<usize>,
    config_affine_group_size: Option<usize>,
    codecs: &CheckpointCodecRegistry,
) -> Result<
    (
        WeightEncoding,
        &'static str,
        PlannedTensorCodec,
        Vec<usize>,
        bool,
    ),
    WeightPlanError,
> {
    let base = header.name.strip_suffix(".weight");

    // 0. Check delegated native W4A8 (`asym_w4a8_int8`) projection first so its packed I8 weights
    //    and four companions (`comfy_quant`, `weight_codebook`, `weight_s_channel`, `weight_s_rel`)
    //    are accounted for in the plan and routed to the backend's native W4A8 layer.
    if let Some(b) = base {
        if let Some(geom) = w4a8_delegation.geometry(b) {
            let companions = vec![
                format!("{b}.comfy_quant"),
                format!("{b}.weight_codebook"),
                format!("{b}.weight_s_channel"),
                format!("{b}.weight_s_rel"),
            ];
            return Ok((
                WeightEncoding::Int8,
                crate::w4a8_int8::CODEC_ID,
                PlannedTensorCodec::ComfyQuant {
                    format: crate::w4a8_int8::FORMAT.to_owned(),
                    companions,
                },
                vec![geom.out_features, geom.in_features],
                true,
            ));
        }
    }

    // 1. Check MLX affine triple (`{base}.weight` + `{base}.scales` + `{base}.biases`).
    if let Some(base) = base {
        let scales_key = format!("{base}.scales");
        let biases_key = format!("{base}.biases");
        if let (Some(scales), Some(biases)) = (
            by_name.get(scales_key.as_str()),
            by_name.get(biases_key.as_str()),
        ) {
            if header.dtype != Dtype::U32 || header.shape.len() != 2 {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    detail: format!(
                        "MLX affine weight must be rank-2 U32, got {:?}/{:?}",
                        header.dtype, header.shape
                    ),
                });
            }
            if scales.shape.len() != 2
                || biases.shape != scales.shape
                || scales.shape[0] != header.shape[0]
                || scales.shape[1] == 0
            {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    detail: format!(
                        "MLX affine scales/biases geometry mismatch: weight={:?}, scales={:?}, biases={:?}",
                        header.shape, scales.shape, biases.shape
                    ),
                });
            }
            let bits = config_affine_bits.unwrap_or(4);
            if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    detail: format!("unsupported MLX affine bit width {bits}"),
                });
            }
            let total_bits = header.shape[1].checked_mul(32).ok_or_else(|| {
                WeightPlanError::MalformedPackedSurface {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    detail: "MLX affine logical column count overflow".into(),
                }
            })?;
            if !total_bits.is_multiple_of(bits) {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    detail: format!(
                        "MLX affine packed width {} * 32 = {total_bits} is not divisible by bits={bits}",
                        header.shape[1]
                    ),
                });
            }
            let logical_cols = total_bits / bits;
            let inferred_group_size = logical_cols / scales.shape[1];
            let group_size = config_affine_group_size.unwrap_or(inferred_group_size);
            if group_size == 0
                || !logical_cols.is_multiple_of(group_size)
                || logical_cols / group_size != scales.shape[1]
            {
                return Err(WeightPlanError::MalformedPackedSurface {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    detail: format!(
                        "MLX affine group_size {group_size} incompatible with logical_cols={logical_cols} and scales_cols={}",
                        scales.shape[1]
                    ),
                });
            }
            let reg = codecs
                .for_encoding(WeightEncoding::MlxAffine)
                .ok_or_else(|| WeightPlanError::UnsupportedCodec {
                    component_id: component_id.to_owned(),
                    physical_key: header.name.clone(),
                    format: WeightEncoding::MlxAffine.label().to_owned(),
                })?;
            return Ok((
                WeightEncoding::MlxAffine,
                reg.codec_id,
                PlannedTensorCodec::MlxAffine {
                    bits,
                    group_size,
                    scales_key,
                    biases_key,
                },
                vec![header.shape[0], logical_cols],
                true,
            ));
        }
    }

    // 2. Check Candle-native stored GGML block (`U8 [..., rows, blocks, block_bytes]`).
    if let Some(geom) = stored_ggml_header_geometry(header) {
        let encoding = WeightEncoding::from_stored_ggml_block(geom.block);
        let reg = codecs.for_stored_ggml(geom.block).ok_or_else(|| {
            WeightPlanError::UnsupportedCodec {
                component_id: component_id.to_owned(),
                physical_key: header.name.clone(),
                format: encoding.label().to_owned(),
            }
        })?;
        let block_label = match geom.block {
            StoredGgmlBlock::Q4_0 => "q4_0",
            StoredGgmlBlock::Q4_1 => "q4_1",
            StoredGgmlBlock::Q8_0 => "q8_0",
            StoredGgmlBlock::Q4K => "q4k",
        };
        let logical_shape = vec![geom.rows, geom.cols];
        return Ok((
            encoding,
            reg.codec_id,
            PlannedTensorCodec::StoredGgml {
                block: block_label.to_owned(),
                bits: geom.block.bits(),
                logical_shape: logical_shape.clone(),
            },
            logical_shape,
            true,
        ));
    }

    // 3. Standard / ComfyUI descriptor-gated / publisher-NVFP4 safetensors format.
    let encoding = WeightEncoding::from_dtype(header.dtype).ok_or_else(|| {
        WeightPlanError::UnsupportedCodec {
            component_id: component_id.to_owned(),
            physical_key: header.name.clone(),
            format: header.dtype.as_str().to_owned(),
        }
    })?;
    let descriptor = base.and_then(|b| comfy_descriptors.get(b));
    // Publisher NVFP4 checkpoints (e.g. BFL FLUX.3 `base.nvfp4`) ship rank-2 `U8` weights paired
    // with `F8_E4M3` `.weight_scale` + `F32` `.weight_scale_2` (+ optional `F32` `.input_scale`)
    // and no `.comfy_quant` / `_quantization_metadata`. Classify them through the shared NVFP4
    // descriptor + `validate_nvfp4_geometry` path so malformed geometry still fails closed.
    let publisher_nvfp4_descriptor =
        if descriptor.is_none() && header.dtype == Dtype::U8 && header.shape.len() == 2 {
            base.and_then(|b| {
                let scale_key = format!("{b}.weight_scale");
                let scale2_key = format!("{b}.weight_scale_2");
                let scale = by_name.get(scale_key.as_str())?;
                let scale2 = by_name.get(scale2_key.as_str())?;
                (scale.dtype == Dtype::F8_E4M3 && scale2.dtype == Dtype::F32).then_some(
                    ComfyQuantDescriptor {
                        rotation_group: None,
                        format: ComfyQuantFormat::Nvfp4,
                        full_precision_matrix_mult: false,
                        orig_shape: None,
                    },
                )
            })
        } else {
            None
        };
    let effective_descriptor = descriptor.or(publisher_nvfp4_descriptor.as_ref());
    if let Some(desc) = effective_descriptor {
        check_descriptor_dtype_agreement(header, desc).map_err(|err| {
            WeightPlanError::MalformedPackedSurface {
                component_id: component_id.to_owned(),
                physical_key: header.name.clone(),
                detail: err.to_string(),
            }
        })?;
    } else if let Some(passthrough_codec_id) =
        ordinary_integer_buffer_codec_id(encoding, header, base)
    {
        return Ok((
            encoding,
            passthrough_codec_id,
            PlannedTensorCodec::Dense,
            header.shape.clone(),
            false,
        ));
    }
    let format = match effective_descriptor {
        Some(desc) => StoredTensorFormat::described(encoding, desc.format),
        None => StoredTensorFormat::undescribed(encoding),
    };
    let reg = codecs
        .for_format(format)
        .ok_or_else(|| WeightPlanError::UnsupportedCodec {
            component_id: component_id.to_owned(),
            physical_key: header.name.clone(),
            format: format.to_string(),
        })?;
    let (planned_codec, logical_shape, already_packed) = match effective_descriptor {
        Some(desc) => {
            let b = base.expect("descriptor lookup requires `.weight` suffix");
            let (_, logical_shape) = validate_described_comfy_tensor(
                header,
                b,
                desc,
                by_name,
                desc.orig_shape.as_deref(),
                false,
                false,
            )
            .map_err(|err| WeightPlanError::MalformedPackedSurface {
                component_id: component_id.to_owned(),
                physical_key: header.name.clone(),
                detail: err.to_string(),
            })?;
            let mut comp_keys = Vec::new();
            for suffix in [
                ".comfy_quant",
                ".weight_scale",
                ".weight_scale_2",
                ".input_scale",
            ] {
                let k = format!("{b}{suffix}");
                if by_name.contains_key(k.as_str()) {
                    comp_keys.push(k);
                }
            }
            (
                PlannedTensorCodec::ComfyQuant {
                    format: desc.format.to_string(),
                    companions: comp_keys,
                },
                logical_shape,
                true,
            )
        }
        None => {
            let is_fp8 = matches!(encoding, WeightEncoding::Fp8E4M3 | WeightEncoding::Fp8E5M2);
            if is_fp8 {
                let mut comp_keys = Vec::new();
                if let Some(b) = base {
                    for suffix in [
                        ".weight_scale",
                        ".scale_weight",
                        ".input_scale",
                        ".scale_input",
                    ] {
                        let k = format!("{b}{suffix}");
                        if by_name.contains_key(k.as_str()) {
                            comp_keys.push(k);
                        }
                    }
                }
                (
                    PlannedTensorCodec::ComfyQuant {
                        format: encoding.label().to_owned(),
                        companions: comp_keys,
                    },
                    header.shape.clone(),
                    true,
                )
            } else {
                (PlannedTensorCodec::Dense, header.shape.clone(), false)
            }
        }
    };

    Ok((
        encoding,
        reg.codec_id,
        planned_codec,
        logical_shape,
        already_packed,
    ))
}

/// Ordinary non-weight integer/index buffers (such as CLIP `text_model.embeddings.position_ids`
/// stored as `I64`, or `I32`/`I16` index buffers and 0-D/1-D non-`.weight` `U32` control buffers)
/// pass through preflight without requiring a quantization codec, matching
/// `checkpoint_codec::source`. Undescribed `U8`/`I8` weight matrices and 2-D `*.weight` `U32`
/// tensors still fail closed via `UnsupportedCodec`.
fn ordinary_integer_buffer_codec_id(
    encoding: WeightEncoding,
    header: &SafetensorsTensorHeader,
    base: Option<&str>,
) -> Option<&'static str> {
    match encoding {
        WeightEncoding::Int64 => Some("passthrough-int64-v1"),
        WeightEncoding::Int32 => Some("passthrough-int32-v1"),
        WeightEncoding::Int16 => Some("passthrough-int16-v1"),
        WeightEncoding::UInt32 if base.is_none() && header.shape.len() <= 1 => {
            Some("passthrough-uint32-v1")
        }
        _ => None,
    }
}

struct MappedKeyOutput {
    logical_key: String,
    shape: Vec<usize>,
    row_slice: Option<PlannedRowSlice>,
    alias_overwrite: bool,
}

enum KeyMapOutcome {
    Dropped,
    IgnoredOtherComponent,
    Mapped(Vec<MappedKeyOutput>),
}

fn map_physical_key(
    component_id: &str,
    physical_key: &str,
    source_shape: &[usize],
    dialect_rules: Option<&DialectKeyRules>,
    allow_extra_keys: bool,
) -> Result<KeyMapOutcome, WeightPlanError> {
    let Some(rules) = dialect_rules else {
        return Ok(KeyMapOutcome::Mapped(vec![MappedKeyOutput {
            logical_key: physical_key.to_owned(),
            shape: source_shape.to_vec(),
            row_slice: None,
            alias_overwrite: false,
        }]));
    };

    // Check drop rules before component prefix filtering (e.g. `"scaled_fp8"` sentinel).
    for rule in &rules.rules {
        if let KeyRule::DropExact { exact } = rule {
            if physical_key == exact {
                return Ok(KeyMapOutcome::Dropped);
            }
        }
    }

    // Fused multi-component filtering (e.g. SingleFile checkpoint carrying transformer + TE + VAE).
    let mut current = if !rules.fused_component_prefixes.is_empty() {
        let stripped = rules
            .fused_component_prefixes
            .iter()
            .find_map(|prefix| physical_key.strip_prefix(prefix.as_str()));
        match stripped {
            Some(rest) if !rest.is_empty() => rest.to_owned(),
            Some(_) => {
                return Err(WeightPlanError::UnmappedPhysicalKey {
                    component_id: component_id.to_owned(),
                    physical_key: physical_key.to_owned(),
                });
            }
            None if rules.ignore_other_fused_components => {
                return Ok(KeyMapOutcome::IgnoredOtherComponent);
            }
            None if allow_extra_keys => return Ok(KeyMapOutcome::IgnoredOtherComponent),
            None => {
                return Err(WeightPlanError::UnmappedPhysicalKey {
                    component_id: component_id.to_owned(),
                    physical_key: physical_key.to_owned(),
                });
            }
        }
    } else {
        physical_key.to_owned()
    };

    // Apply ordered deterministic key rules.
    let mut alias_overwrite = false;
    for rule in &rules.rules {
        match rule {
            KeyRule::DropExact { exact } => {
                if current == *exact {
                    return Ok(KeyMapOutcome::Dropped);
                }
            }
            KeyRule::StripPrefix { prefix } => {
                if let Some(rest) = current.strip_prefix(prefix.as_str()) {
                    current = rest.to_owned();
                }
            }
            KeyRule::ReplacePrefix { from, to } => {
                if let Some(rest) = current.strip_prefix(from.as_str()) {
                    current = format!("{to}{rest}");
                }
            }
            KeyRule::ReplaceExact { from, to } => {
                if current == *from {
                    current = to.clone();
                }
            }
            KeyRule::AliasBase {
                from,
                to,
                suffixes,
                overwrite,
            } => {
                for suffix in suffixes {
                    let expected = format!("{from}{suffix}");
                    if current == expected {
                        current = format!("{to}{suffix}");
                        if *overwrite {
                            alias_overwrite = true;
                        }
                        break;
                    }
                }
            }
            KeyRule::ReplaceSegment { from, to } => {
                if current.contains(from.as_str()) {
                    current = current.replace(from.as_str(), to.as_str());
                }
            }
            KeyRule::SplitRows { suffix, outputs } => {
                if let Some(prefix) = current.strip_suffix(suffix.as_str()) {
                    return apply_row_splits(
                        component_id,
                        physical_key,
                        prefix,
                        source_shape,
                        outputs,
                    );
                }
            }
        }
    }

    if current.is_empty() {
        return Err(WeightPlanError::UnmappedPhysicalKey {
            component_id: component_id.to_owned(),
            physical_key: physical_key.to_owned(),
        });
    }

    Ok(KeyMapOutcome::Mapped(vec![MappedKeyOutput {
        logical_key: current,
        shape: source_shape.to_vec(),
        row_slice: None,
        alias_overwrite,
    }]))
}

fn apply_row_splits(
    component_id: &str,
    physical_key: &str,
    prefix: &str,
    source_shape: &[usize],
    outputs: &[RowSplitOutput],
) -> Result<KeyMapOutcome, WeightPlanError> {
    let Some(&total_rows) = source_shape.first() else {
        return Err(WeightPlanError::RankMismatch {
            component_id: component_id.to_owned(),
            logical_key: physical_key.to_owned(),
            expected_rank: 1,
            actual_rank: 0,
        });
    };
    let mut mapped = Vec::with_capacity(outputs.len());
    let mut covered = 0usize;
    for out in outputs {
        let end = out.row_start.saturating_add(out.row_len);
        if out.row_len == 0 || end > total_rows || out.row_start != covered {
            return Err(WeightPlanError::ShapeMismatch {
                component_id: component_id.to_owned(),
                logical_key: format!("{prefix}{}", out.output_suffix),
                expected: vec![end],
                actual: source_shape.to_vec(),
            });
        }
        covered = end;
        let mut out_shape = source_shape.to_vec();
        out_shape[0] = out.row_len;
        mapped.push(MappedKeyOutput {
            logical_key: format!("{prefix}{}", out.output_suffix),
            shape: out_shape,
            row_slice: Some(PlannedRowSlice {
                row_start: out.row_start,
                row_len: out.row_len,
                half_swap: out.half_swap,
            }),
            alias_overwrite: false,
        });
    }
    if covered != total_rows {
        return Err(WeightPlanError::ShapeMismatch {
            component_id: component_id.to_owned(),
            logical_key: physical_key.to_owned(),
            expected: vec![covered],
            actual: source_shape.to_vec(),
        });
    }
    Ok(KeyMapOutcome::Mapped(mapped))
}

/// Register logical ownership for one mapped output. Returns `Ok(true)` if the caller should
/// emit this tensor into `tensors`, or `Ok(false)` if an explicit `overwrite: true` alias already
/// superseded this non-aliased physical target. Any other collision fails closed with
/// [`WeightPlanError::DuplicateLogicalKey`].
fn register_logical_owner(
    component_id: &str,
    logical_key: &str,
    physical_key: &str,
    alias_overwrite: bool,
    owners: &mut BTreeMap<String, (String, bool)>,
    tensors: &mut Vec<CompiledTensorPlan>,
) -> Result<bool, WeightPlanError> {
    if let Some((first_physical, first_is_alias)) = owners.get(logical_key).cloned() {
        if alias_overwrite && !first_is_alias {
            // Explicit alias supersedes the raw target key in the same checkpoint.
            tensors.retain(|t| t.logical_key != logical_key);
            owners.insert(logical_key.to_owned(), (physical_key.to_owned(), true));
            return Ok(true);
        }
        if !alias_overwrite && first_is_alias {
            // Earlier explicit alias already supersedes this raw target key.
            return Ok(false);
        }
        return Err(WeightPlanError::DuplicateLogicalKey {
            component_id: component_id.to_owned(),
            logical_key: logical_key.to_owned(),
            first_physical,
            second_physical: physical_key.to_owned(),
        });
    }
    owners.insert(
        logical_key.to_owned(),
        (physical_key.to_owned(), alias_overwrite),
    );
    Ok(true)
}

fn resolve_layout(
    plan: &ComponentPlan,
    backend: WeightPlanBackend,
    dialect: SourceDialect,
    logical_key: &str,
    shape: &[usize],
) -> Result<(LayoutTransform, Vec<usize>), WeightPlanError> {
    for rule in &plan.layout_rules {
        if rule.backend.is_some_and(|b| b != backend) {
            continue;
        }
        if rule.dialect.is_some_and(|d| d != dialect) {
            continue;
        }
        if rule.rank.is_some_and(|r| r != shape.len()) {
            continue;
        }
        if !rule.key_matcher.matches(logical_key) {
            continue;
        }
        let next_shape = rule.transform.apply_shape(shape).map_err(|detail| {
            WeightPlanError::LayoutTransformFailed {
                component_id: plan.component_id.clone(),
                logical_key: logical_key.to_owned(),
                transform: rule.transform.as_str().to_owned(),
                detail,
            }
        })?;
        return Ok((rule.transform, next_shape));
    }
    Ok((LayoutTransform::Identity, shape.to_vec()))
}

fn eval_quant_decision(
    plan: &ComponentPlan,
    logical_key: &str,
    logical_shape: &[usize],
) -> Result<QuantDecision, WeightPlanError> {
    let decision = plan.quant_predicate.evaluate(logical_key, logical_shape);
    if let QuantDecision::Unaligned {
        in_features,
        group_size,
        fallback: AlignmentFallback::Refuse,
    } = decision
    {
        return Err(WeightPlanError::QuantAlignmentRefused {
            component_id: plan.component_id.clone(),
            logical_key: logical_key.to_owned(),
            in_features,
            group_size,
        });
    }
    Ok(decision)
}

fn estimate_planned_bytes(
    shape: &[usize],
    dense_elem_bytes: u64,
    tier: PlannedQuantTier,
    decision: &QuantDecision,
) -> u64 {
    let elems: u64 = shape
        .iter()
        .fold(1_u64, |acc, &dim| acc.saturating_mul(dim as u64));
    match decision {
        QuantDecision::Quantize { group_size } => {
            let group_size = *group_size;
            let bits = match tier {
                PlannedQuantTier::Q4 | PlannedQuantTier::Nvfp4 => 4_u64,
                PlannedQuantTier::Q8 | PlannedQuantTier::Fp8Rowwise => 8_u64,
                PlannedQuantTier::Dense => return elems.saturating_mul(dense_elem_bytes),
            };
            let code_bytes = elems.saturating_mul(bits).div_ceil(8);
            let groups = if group_size > 0 {
                elems.div_ceil(group_size as u64)
            } else {
                0
            };
            // Scale + bias overhead (~4 B per affine group in bf16/f16).
            code_bytes.saturating_add(groups.saturating_mul(4))
        }
        QuantDecision::Unaligned {
            fallback: AlignmentFallback::PadToMultiple { multiple },
            ..
        } => {
            let multiple = *multiple;
            let mut padded = shape.to_vec();
            if let Some(last) = padded.last_mut() {
                if multiple > 0 && !last.is_multiple_of(multiple) {
                    *last = last.div_ceil(multiple) * multiple;
                }
            }
            let padded_elems: u64 = padded
                .iter()
                .fold(1_u64, |acc, &dim| acc.saturating_mul(dim as u64));
            let bits = match tier {
                PlannedQuantTier::Q4 | PlannedQuantTier::Nvfp4 => 4_u64,
                PlannedQuantTier::Q8 | PlannedQuantTier::Fp8Rowwise => 8_u64,
                PlannedQuantTier::Dense => return padded_elems.saturating_mul(dense_elem_bytes),
            };
            padded_elems.saturating_mul(bits).div_ceil(8)
        }
        QuantDecision::KeepDense { .. }
        | QuantDecision::Unaligned {
            fallback: AlignmentFallback::KeepDense | AlignmentFallback::Refuse,
            ..
        } => elems.saturating_mul(dense_elem_bytes),
    }
}

fn verify_expectations(
    plan: &ComponentPlan,
    tensors: &[CompiledTensorPlan],
) -> Result<(), WeightPlanError> {
    let exp = &plan.expectations;
    let by_logical: BTreeMap<&str, &CompiledTensorPlan> = tensors
        .iter()
        .map(|t| (t.logical_key.as_str(), t))
        .collect();

    for req in &exp.required_keys {
        let Some(found) = by_logical.get(req.logical_key.as_str()) else {
            return Err(WeightPlanError::MissingRequiredKey {
                component_id: plan.component_id.clone(),
                logical_key: req.logical_key.clone(),
            });
        };
        if let Some(expected_rank) = req.expected_rank {
            if found.logical_shape.len() != expected_rank {
                return Err(WeightPlanError::RankMismatch {
                    component_id: plan.component_id.clone(),
                    logical_key: req.logical_key.clone(),
                    expected_rank,
                    actual_rank: found.logical_shape.len(),
                });
            }
        }
        if let Some(expected_shape) = &req.expected_shape {
            if &found.logical_shape != expected_shape {
                return Err(WeightPlanError::ShapeMismatch {
                    component_id: plan.component_id.clone(),
                    logical_key: req.logical_key.clone(),
                    expected: expected_shape.clone(),
                    actual: found.logical_shape.clone(),
                });
            }
        }
        if !req.allowed_encodings.is_empty() && !req.allowed_encodings.contains(&found.encoding) {
            return Err(WeightPlanError::EncodingNotAllowed {
                component_id: plan.component_id.clone(),
                logical_key: req.logical_key.clone(),
                actual: found.encoding,
                allowed: req.allowed_encodings.clone(),
            });
        }
    }

    for prefix in &exp.required_prefixes {
        if !tensors
            .iter()
            .any(|t| t.logical_key.starts_with(prefix.as_str()))
        {
            return Err(WeightPlanError::MissingRequiredPrefix {
                component_id: plan.component_id.clone(),
                prefix: prefix.clone(),
            });
        }
    }

    if exp.require_all_indexed_blocks {
        if let BlockLayout::IndexedBlocks { prefix, count, .. } = &plan.block_layout {
            for idx in 0..*count {
                let block_prefix = format!("{prefix}{idx}.");
                if !tensors
                    .iter()
                    .any(|t| t.logical_key.starts_with(block_prefix.as_str()))
                {
                    return Err(WeightPlanError::MissingIndexedBlock {
                        component_id: plan.component_id.clone(),
                        block_index: idx,
                        expected_prefix: block_prefix,
                    });
                }
            }
        }
    }

    if tensors.len() < exp.min_tensor_count {
        return Err(WeightPlanError::InsufficientTensors {
            component_id: plan.component_id.clone(),
            expected_min: exp.min_tensor_count,
            actual: tensors.len(),
        });
    }

    Ok(())
}
