//! Canonical adapter routing, data-driven alias tables, install-policy enforcement, and
//! deterministic ordered-fold contracts (`WGT-3`, `WGT-4`, `REG-1`, `DEC-13`, `SW-6994`).
//!
//! # Architecture
//!
//! Adapters form one backend-neutral layer over canonical weight names derived from [`WeightPlan`]
//! and [`KeyRules`]:
//! 1. **Alias tables are pure data ([`AdapterAliasTable`]).** PEFT/diffusers prefixes, Kohya
//!    flattened keys (reusing [`crate::weightsmeta::kohya_table`]), BFL/ComfyUI fused row-slices
//!    (derivable from [`LogicalTransformDeclaration`] or [`KeyRule::SplitRows`]), and family
//!    native→canonical maps live in serializable rules instead of bespoke per-family string code.
//! 2. **Install policy is declared per route ([`AdapterInstallPolicy`]).** Dense Candle routes keep
//!    `FusedMerge` as the default for AP13 class (a) parity; switching arbitrarily is class (c).
//!    [`resolve_adapter_install_policy`] switches to `ForwardResidual` **only** when an active
//!    Feature needs runtime scales (e.g. per-phase `pass_scales`) **and** the route declares
//!    `supports_residual_switch`, recording [`InstallPolicySwitch::SwitchedToResidualForRuntimeScales`]
//!    in the compiled [`AdapterInstallPlan`]. Merge-only routes refuse runtime scales structurally
//!    with [`AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute`] (`DEC-13`).
//! 3. **Non-commutative adapters (`DoRA` / `BoRA`) use deterministic ordered fold
//!    ([`OrderedAdapterFold`]).** [`AdapterWeightKind`] classifies `Lora`, `Lokr`, `Loha`,
//!    `DiffPatch`, `Dora`, and `Bora` from checkpoint headers/keys without breaking wire
//!    compatibility on [`AdapterKind`] (`XL-3` / `XL-4`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::checkpoint_codec::LogicalTransformDeclaration;
use crate::route::{AdapterInstallPolicy, AdapterSurface};
use crate::runtime::{AdapterKind, AdapterSpec, ExpertAdapterOrder, MoeExpert};
use crate::weight_plan::{ComponentPlan, KeyMatcher, KeyRule, KeyRules, SourceDialect, WeightPlan};
use crate::weightsmeta as wmeta;
use crate::Error;

pub mod families;

#[cfg(test)]
mod tests;

// -------------------------------------------------------------------------------------------------
// Adapter weight kinds, commutativity, and header/key classification (`WGT-3`, `XL-4`)
// -------------------------------------------------------------------------------------------------

/// Full adapter weight/math classification detected from checkpoint headers and tensor keys,
/// keeping the wire-facing [`AdapterKind`] (`Lora` / `Lokr`) backwards-compatible (`XL-4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterWeightKind {
    /// Low-Rank Adaptation (`W + s * (B @ A)`).
    Lora,
    /// Kronecker-product Low-Rank Adaptation (`W + s * kron(W1, W2)`).
    Lokr,
    /// Hadamard-product Low-Rank Adaptation (`W + s * ((W1a @ W1b) ⊙ (W2a @ W2b))`).
    Loha,
    /// Full-rank weight/bias diff patch (`W + s * diff`, `b + s * diff_b`).
    DiffPatch,
    /// Weight-Decomposed Low-Rank Adaptation (`m * (W + s * (B @ A)) / (||W + s * (B @ A)||_row + eps)`).
    /// Non-commutative: must fold sequentially in deterministic order.
    Dora,
    /// Block/Orthogonal Rank-Adapted multiplicative composition (`R_block(s) @ W`).
    /// Non-commutative: must fold sequentially in deterministic order.
    Bora,
}

impl AdapterWeightKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::Lokr => "lokr",
            Self::Loha => "loha",
            Self::DiffPatch => "diff_patch",
            Self::Dora => "dora",
            Self::Bora => "bora",
        }
    }

    /// Algebraic commutativity of folding multiple adapters of this kind onto the same base weight.
    pub const fn commutativity(self) -> AdapterCommutativity {
        match self {
            Self::Lora | Self::Lokr | Self::Loha | Self::DiffPatch => {
                AdapterCommutativity::CommutativeAdditive
            }
            Self::Dora | Self::Bora => AdapterCommutativity::NonCommutativeOrdered,
        }
    }

    pub const fn is_non_commutative(self) -> bool {
        matches!(
            self.commutativity(),
            AdapterCommutativity::NonCommutativeOrdered
        )
    }

    pub const fn from_declared_kind(kind: AdapterKind) -> Self {
        match kind {
            AdapterKind::Lora => Self::Lora,
            AdapterKind::Lokr => Self::Lokr,
        }
    }
}

/// Whether adapters of a given [`AdapterWeightKind`] commute under linear superposition (`W + Δ1 + Δ2`)
/// or require strict sequential ordered fold (`fold(fold(W, A), B) != fold(fold(W, B), A)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterCommutativity {
    CommutativeAdditive,
    NonCommutativeOrdered,
}

/// Factor role parsed from a single adapter tensor key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdapterFactorRole {
    /// LoRA / DoRA down projection (`lora_A`, `lora_down`).
    Down,
    /// LoRA / DoRA up projection (`lora_B`, `lora_up`).
    Up,
    /// Per-target `.alpha` scalar tensor.
    Alpha,
    /// DoRA output-channel magnitude vector (`lora_magnitude_vector` / `dora_scale`).
    DoraMagnitude,
    /// BoRA block/orthogonal matrix (`bora_block`, `bora_q`, `bora_weight`).
    BoraBlock,
    /// BoRA optional down factor (`bora_a`).
    BoraA,
    /// BoRA optional up factor (`bora_b`).
    BoraB,
    /// BoRA optional per-target scalar (`bora_scale`).
    BoraScale,
    /// LoKr Kronecker factor (`lokr_w1`, `lokr_w1_a`, `lokr_w1_b`, `lokr_w2`, `lokr_w2_a`, `lokr_w2_b`, `lokr_t2`).
    LokrFactor(&'static str),
    /// LoHa Hadamard factor (`hada_w1_a`, `hada_w1_b`, `hada_w2_a`, `hada_w2_b`, `hada_t1`, `hada_t2`).
    LohaFactor(&'static str),
    /// ComfyUI / lightx2v full-rank weight diff (`.diff`).
    DiffWeight,
    /// ComfyUI / lightx2v full-rank bias diff (`.diff_b`).
    DiffBias,
}

/// Recognized LoRA/DoRA/BoRA/LoKr/LoHa/diff-patch factor suffixes, longest-first per family so
/// specific suffixes (e.g. `.lora_A.default.weight`, `.lokr_w1_a`, `.diff_b`) win over shorter ones.
const ADAPTER_SUFFIX_TABLE: &[(&str, AdapterFactorRole)] = &[
    // DoRA magnitude vector spellings (PEFT & LyCORIS).
    (
        ".lora_magnitude_vector.default.weight",
        AdapterFactorRole::DoraMagnitude,
    ),
    (
        ".lora_magnitude_vector.default",
        AdapterFactorRole::DoraMagnitude,
    ),
    (
        ".lora_magnitude_vector.weight",
        AdapterFactorRole::DoraMagnitude,
    ),
    (".lora_magnitude_vector", AdapterFactorRole::DoraMagnitude),
    (".dora_scale.weight", AdapterFactorRole::DoraMagnitude),
    (".dora_scale", AdapterFactorRole::DoraMagnitude),
    // BoRA block/orthogonal factor spellings.
    (".bora_block.default.weight", AdapterFactorRole::BoraBlock),
    (".bora_block.weight", AdapterFactorRole::BoraBlock),
    (".bora_block", AdapterFactorRole::BoraBlock),
    (".bora_q.weight", AdapterFactorRole::BoraBlock),
    (".bora_q", AdapterFactorRole::BoraBlock),
    (".bora_weight", AdapterFactorRole::BoraBlock),
    (".bora_a.weight", AdapterFactorRole::BoraA),
    (".bora_a", AdapterFactorRole::BoraA),
    (".bora_b.weight", AdapterFactorRole::BoraB),
    (".bora_b", AdapterFactorRole::BoraB),
    (".bora_scale", AdapterFactorRole::BoraScale),
    // PEFT / kohya LoRA factor spellings.
    (".lora_A.default.weight", AdapterFactorRole::Down),
    (".lora_B.default.weight", AdapterFactorRole::Up),
    (".lora_down.default.weight", AdapterFactorRole::Down),
    (".lora_up.default.weight", AdapterFactorRole::Up),
    (".lora_A.weight", AdapterFactorRole::Down),
    (".lora_B.weight", AdapterFactorRole::Up),
    (".lora_down.weight", AdapterFactorRole::Down),
    (".lora_up.weight", AdapterFactorRole::Up),
    (".lora_down", AdapterFactorRole::Down),
    (".lora_up", AdapterFactorRole::Up),
    // LoKr Kronecker factors (longest-first).
    (".lokr_w1_a", AdapterFactorRole::LokrFactor("lokr_w1_a")),
    (".lokr_w1_b", AdapterFactorRole::LokrFactor("lokr_w1_b")),
    (".lokr_w1", AdapterFactorRole::LokrFactor("lokr_w1")),
    (".lokr_w2_a", AdapterFactorRole::LokrFactor("lokr_w2_a")),
    (".lokr_w2_b", AdapterFactorRole::LokrFactor("lokr_w2_b")),
    (".lokr_w2", AdapterFactorRole::LokrFactor("lokr_w2")),
    (".lokr_t2", AdapterFactorRole::LokrFactor("lokr_t2")),
    // LoHa Hadamard factors.
    (".hada_w1_a", AdapterFactorRole::LohaFactor("hada_w1_a")),
    (".hada_w1_b", AdapterFactorRole::LohaFactor("hada_w1_b")),
    (".hada_w2_a", AdapterFactorRole::LohaFactor("hada_w2_a")),
    (".hada_w2_b", AdapterFactorRole::LohaFactor("hada_w2_b")),
    (".hada_t1", AdapterFactorRole::LohaFactor("hada_t1")),
    (".hada_t2", AdapterFactorRole::LohaFactor("hada_t2")),
    // Diff-patch full-rank weight/bias deltas (`.diff_b` before `.diff`).
    (".diff_b", AdapterFactorRole::DiffBias),
    (".diff", AdapterFactorRole::DiffWeight),
    // Shared per-target `.alpha` scalar.
    (".alpha", AdapterFactorRole::Alpha),
];

/// Split one adapter tensor key into `(raw_module_stem, AdapterFactorRole)` without touching any
/// tensor payloads.
pub fn split_adapter_key(key: &str) -> Option<(&str, AdapterFactorRole)> {
    for &(suffix, role) in ADAPTER_SUFFIX_TABLE {
        if let Some(stem) = key.strip_suffix(suffix) {
            return Some((stem, role));
        }
    }
    None
}

/// `true` if any key carries a DoRA magnitude vector (`*.lora_magnitude_vector*` / `*.dora_scale*`).
pub fn keys_contain_dora<'a>(mut keys: impl Iterator<Item = &'a str>) -> bool {
    keys.any(|k| {
        k.contains(".lora_magnitude_vector")
            || k.ends_with(".dora_scale")
            || k.ends_with(".dora_scale.weight")
    })
}

/// `true` if any key carries a BoRA orthogonal/block factor (`*.bora_*`).
pub fn keys_contain_bora<'a>(mut keys: impl Iterator<Item = &'a str>) -> bool {
    keys.any(|k| {
        k.contains(".bora_block")
            || k.contains(".bora_q")
            || k.contains(".bora_a")
            || k.contains(".bora_b")
            || k.ends_with(".bora_weight")
            || k.ends_with(".bora_scale")
    })
}

/// `true` if any key carries a ComfyUI/lightx2v diff-patch suffix (`.diff` / `.diff_b`).
pub fn keys_contain_diff_patch<'a>(mut keys: impl Iterator<Item = &'a str>) -> bool {
    keys.any(|k| k.ends_with(".diff") || k.ends_with(".diff_b"))
}

/// Classify all [`AdapterWeightKind`] families present in one adapter header/key set.
/// Useful for mixed files (e.g. lightx2v files carrying both `.diff` and LoRA keys).
pub fn classify_adapter_weight_kinds<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    metadata: Option<&BTreeMap<String, String>>,
    declared: AdapterKind,
) -> BTreeSet<AdapterWeightKind> {
    let keys: Vec<&str> = keys.into_iter().collect();
    let mut kinds = BTreeSet::new();

    let meta_str = |k: &str| metadata.and_then(|m| m.get(k)).map(String::as_str);
    let network_type = meta_str("networkType")
        .or_else(|| meta_str("network_type"))
        .map(str::trim);
    let use_dora_meta = meta_str("use_dora").is_some_and(|v| v.eq_ignore_ascii_case("true"))
        || meta_str(wmeta::LORA_ADAPTER_METADATA_KEY)
            .and_then(|blob| serde_json::from_str::<serde_json::Value>(blob).ok())
            .and_then(|v| v.get("use_dora").and_then(|b| b.as_bool()))
            .unwrap_or(false);

    let has_dora = use_dora_meta
        || network_type.is_some_and(|t| t.eq_ignore_ascii_case("dora"))
        || keys_contain_dora(keys.iter().copied());
    let has_bora = network_type
        .is_some_and(|t| t.eq_ignore_ascii_case("bora") || t.eq_ignore_ascii_case("boft"))
        || keys_contain_bora(keys.iter().copied());
    let has_lokr =
        wmeta::is_lokr_network_type(network_type) || wmeta::keys_contain_lokr(keys.iter().copied());
    let has_loha = wmeta::keys_contain_loha(keys.iter().copied());
    let has_diff = keys_contain_diff_patch(keys.iter().copied());
    let has_lora_factors = keys.iter().any(|k| {
        matches!(
            split_adapter_key(k),
            Some((_, AdapterFactorRole::Down | AdapterFactorRole::Up))
        )
    });

    if has_dora {
        kinds.insert(AdapterWeightKind::Dora);
    }
    if has_bora {
        kinds.insert(AdapterWeightKind::Bora);
    }
    if has_lokr {
        kinds.insert(AdapterWeightKind::Lokr);
    }
    if has_loha {
        kinds.insert(AdapterWeightKind::Loha);
    }
    if has_diff {
        kinds.insert(AdapterWeightKind::DiffPatch);
    }
    if has_lora_factors && !has_dora {
        kinds.insert(AdapterWeightKind::Lora);
    }
    if kinds.is_empty() {
        kinds.insert(AdapterWeightKind::from_declared_kind(declared));
    }
    kinds
}

/// Primary [`AdapterWeightKind`] for one adapter checkpoint header/key set.
/// Non-commutative kinds (`Dora`, `Bora`) take precedence over plain `Lora` when their
/// discriminating keys/metadata are present so an ordered fold is never accidentally treated as
/// commutative additive LoRA.
pub fn classify_adapter_weight_kind<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    metadata: Option<&BTreeMap<String, String>>,
    declared: AdapterKind,
) -> AdapterWeightKind {
    let kinds = classify_adapter_weight_kinds(keys, metadata, declared);
    for priority in [
        AdapterWeightKind::Dora,
        AdapterWeightKind::Bora,
        AdapterWeightKind::Lokr,
        AdapterWeightKind::Loha,
        AdapterWeightKind::Lora,
        AdapterWeightKind::DiffPatch,
    ] {
        if kinds.contains(&priority) {
            return priority;
        }
    }
    AdapterWeightKind::from_declared_kind(declared)
}

// -------------------------------------------------------------------------------------------------
// Typed errors (`WGT-3`, `DEC-13`)
// -------------------------------------------------------------------------------------------------

/// Structural adapter routing, alias-table, and install-policy errors (`WGT-3`, `DEC-13`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum AdapterRoutingError {
    /// Route declares `AdapterInstallPolicy::Unsupported` (or neither LoRA nor LoKr supported).
    AdaptersUnsupportedOnRoute { route_id: String },
    /// `DEC-13` structural refusal: an active Feature requested runtime scales (e.g. per-phase
    /// `pass_scales`), but the route is merge-only (`supports_residual_switch == false`).
    RuntimeScalesUnsupportedOnMergeOnlyRoute {
        route_id: String,
        default_policy: AdapterInstallPolicy,
        reason: String,
    },
    /// `DEC-13` structural refusal: a non-commutative adapter (`DoRA` / `BoRA`) was combined with
    /// runtime/per-phase scales (`ForwardResidual` / `needs_runtime_scales`), which cannot execute
    /// as an additive per-pass residual.
    NonCommutativeRuntimeScalesUnsupported {
        route_id: String,
        weight_kind: AdapterWeightKind,
        reason: String,
    },
    /// Invalid or malformed ordered-fold request.
    InvalidOrderedFold { detail: String },
    /// Invalid declarative alias table or canonical routing definition.
    InvalidAliasRule { detail: String },
    /// Fused row-slice bounds failed validation against tensor rows.
    RowSliceError { detail: String },
}

impl fmt::Display for AdapterRoutingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AdaptersUnsupportedOnRoute { route_id } => {
                write!(f, "route '{route_id}' does not support runtime adapters")
            }
            Self::RuntimeScalesUnsupportedOnMergeOnlyRoute {
                route_id,
                default_policy,
                reason,
            } => write!(
                f,
                "DEC-13: route '{route_id}' is merge-only ({default_policy:?}) and cannot honor \
                 runtime/per-phase adapter scales: {reason}"
            ),
            Self::NonCommutativeRuntimeScalesUnsupported {
                route_id,
                weight_kind,
                reason,
            } => write!(
                f,
                "DEC-13: route '{route_id}' cannot combine non-commutative {weight_kind:?} \
                 adapter with runtime/per-phase scales: {reason}"
            ),
            Self::InvalidOrderedFold { detail } => {
                write!(f, "invalid ordered adapter fold: {detail}")
            }
            Self::InvalidAliasRule { detail } => {
                write!(f, "invalid adapter alias rule: {detail}")
            }
            Self::RowSliceError { detail } => {
                write!(f, "adapter row-slice error: {detail}")
            }
        }
    }
}

impl std::error::Error for AdapterRoutingError {}

impl From<AdapterRoutingError> for Error {
    fn from(err: AdapterRoutingError) -> Self {
        match err {
            AdapterRoutingError::AdaptersUnsupportedOnRoute { .. }
            | AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute { .. }
            | AdapterRoutingError::NonCommutativeRuntimeScalesUnsupported { .. } => {
                Error::Unsupported(err.to_string())
            }
            AdapterRoutingError::InvalidOrderedFold { .. }
            | AdapterRoutingError::InvalidAliasRule { .. }
            | AdapterRoutingError::RowSliceError { .. } => Error::Msg(err.to_string()),
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Pure-data row slices, canonical surfaces, and alias tables (`WGT-3`)
// -------------------------------------------------------------------------------------------------

/// Backend-neutral row-slice descriptor over a fused adapter factor or delta along axis 0.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AdapterRowSlice {
    /// Take chunk `index` of `count` equal axis-0 chunks (errors if `rows % count != 0`).
    EqualChunk { count: usize, index: usize },
    /// Take chunk `index` of `count` equal axis-0 chunks iff `rows % count == 0`, else keep whole
    /// tensor (matches BFL shared-vs-split `down` factor convention).
    EqualChunkIfDivisible { count: usize, index: usize },
    /// Explicit `[row_start .. row_start + row_len)` slice (mirrors `LogicalTransformOutput::rows`
    /// and `KeyRule::SplitRows`).
    Range { row_start: usize, row_len: usize },
    /// Partition axis 0 into explicit `dims`, selecting slice `index` (e.g. FLUX.1 single-block
    /// `[DIM, DIM, DIM, 4*DIM]`).
    Dims { dims: Vec<usize>, index: usize },
}

impl AdapterRowSlice {
    /// Validate static invariants of this row-slice descriptor.
    pub fn validate(&self, context: &str) -> Result<(), AdapterRoutingError> {
        match self {
            Self::EqualChunk { count, index } | Self::EqualChunkIfDivisible { count, index } => {
                if *count == 0 || *index >= *count {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!(
                            "{context}: invalid chunk slice (count={count}, index={index})"
                        ),
                    });
                }
            }
            Self::Range { row_len, .. } => {
                if *row_len == 0 {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!("{context}: row_len must be > 0"),
                    });
                }
            }
            Self::Dims { dims, index } => {
                if dims.is_empty() || *index >= dims.len() || dims.contains(&0) {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!(
                            "{context}: invalid dims slice (dims={dims:?}, index={index})"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Compute the `[start, len)` row bounds for a tensor with `total_rows` rows.
    /// Returns `Ok(None)` only for [`Self::EqualChunkIfDivisible`] when `total_rows % count != 0`,
    /// signalling that the caller should keep the whole tensor unsliced.
    pub fn resolve_bounds(
        &self,
        total_rows: usize,
    ) -> Result<Option<(usize, usize)>, AdapterRoutingError> {
        self.validate("resolve_bounds")?;
        match self {
            Self::EqualChunk { count, index } => {
                if !total_rows.is_multiple_of(*count) {
                    return Err(AdapterRoutingError::RowSliceError {
                        detail: format!(
                            "EqualChunk(count={count}, index={index}): rows ({total_rows}) not divisible by {count}"
                        ),
                    });
                }
                let chunk = total_rows / *count;
                Ok(Some((index * chunk, chunk)))
            }
            Self::EqualChunkIfDivisible { count, index } => {
                if !total_rows.is_multiple_of(*count) {
                    return Ok(None);
                }
                let chunk = total_rows / *count;
                Ok(Some((index * chunk, chunk)))
            }
            Self::Range { row_start, row_len } => {
                let end = row_start.checked_add(*row_len).ok_or_else(|| {
                    AdapterRoutingError::RowSliceError {
                        detail: format!(
                            "Range(start={row_start}, len={row_len}): row offset overflow"
                        ),
                    }
                })?;
                if end > total_rows {
                    return Err(AdapterRoutingError::RowSliceError {
                        detail: format!(
                            "Range(start={row_start}, len={row_len}) exceeds total rows ({total_rows})"
                        ),
                    });
                }
                Ok(Some((*row_start, *row_len)))
            }
            Self::Dims { dims, index } => {
                let total_expected: usize = dims.iter().sum();
                if total_expected > total_rows {
                    return Err(AdapterRoutingError::RowSliceError {
                        detail: format!(
                            "Dims({dims:?}, index={index}): sum ({total_expected}) exceeds total rows ({total_rows})"
                        ),
                    });
                }
                let start: usize = dims[..*index].iter().sum();
                Ok(Some((start, dims[*index])))
            }
        }
    }
}

/// One canonical adaptable target derived from a [`WeightPlan`] module name (`WGT-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalAdapterTarget {
    /// Canonical dotted module path without `.weight` (e.g. `"transformer_blocks.0.attn.to_q"`).
    pub canonical_module: String,
    /// Canonical weight key (typically `"{canonical_module}.weight"`).
    pub canonical_weight_key: String,
    /// Owning component id inside [`WeightPlan`] (e.g. `"transformer"`, `"unet"`).
    pub component_id: String,
    /// Whether this target admits 4-D conv adapters in addition to 2-D linear projections.
    #[serde(default)]
    pub allows_conv: bool,
}

impl CanonicalAdapterTarget {
    pub fn linear(component_id: impl Into<String>, canonical_module: impl Into<String>) -> Self {
        let canonical_module = canonical_module.into();
        let canonical_weight_key = format!("{canonical_module}.weight");
        Self {
            canonical_module,
            canonical_weight_key,
            component_id: component_id.into(),
            allows_conv: false,
        }
    }

    pub fn conv_or_linear(
        component_id: impl Into<String>,
        canonical_module: impl Into<String>,
    ) -> Self {
        let mut target = Self::linear(component_id, canonical_module);
        target.allows_conv = true;
        target
    }
}

/// Canonical set of adaptable modules for one component, derivable directly from [`WeightPlan`]
/// logical weight keys and [`LogicalTransformDeclaration`] outputs (`WGT-3`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalAdapterSurface {
    pub surface_id: String,
    pub component_id: String,
    pub targets: Vec<CanonicalAdapterTarget>,
}

impl CanonicalAdapterSurface {
    /// Build a [`CanonicalAdapterSurface`] from canonical module paths (without `.weight`).
    pub fn from_module_paths<I, S>(
        surface_id: impl Into<String>,
        component_id: impl Into<String>,
        paths: I,
        allows_conv: bool,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let component_id = component_id.into();
        let mut seen = BTreeSet::new();
        let mut targets = Vec::new();
        for p in paths {
            let module = p.into();
            if seen.insert(module.clone()) {
                let target = if allows_conv {
                    CanonicalAdapterTarget::conv_or_linear(component_id.clone(), module)
                } else {
                    CanonicalAdapterTarget::linear(component_id.clone(), module)
                };
                targets.push(target);
            }
        }
        Self {
            surface_id: surface_id.into(),
            component_id,
            targets,
        }
    }

    /// Build a [`CanonicalAdapterSurface`] from logical weight keys (taking keys ending in
    /// `.weight` and stripping the `.weight` suffix).
    pub fn from_logical_keys<'a>(
        surface_id: impl Into<String>,
        component_id: impl Into<String>,
        logical_weight_keys: impl IntoIterator<Item = &'a str>,
        allows_conv: bool,
    ) -> Self {
        let modules = logical_weight_keys
            .into_iter()
            .filter_map(|k| k.strip_suffix(".weight").map(str::to_string));
        Self::from_module_paths(surface_id, component_id, modules, allows_conv)
    }

    /// Derive a [`CanonicalAdapterSurface`] from a [`WeightPlan`] component's canonical logical
    /// weight keys (filtering out excluded norm/bias keys when desired, or using all `.weight` keys
    /// belonging to the component).
    pub fn from_weight_plan<'a>(
        plan: &WeightPlan,
        component_id: &str,
        logical_weight_keys: impl IntoIterator<Item = &'a str>,
        allows_conv: bool,
    ) -> Result<Self, AdapterRoutingError> {
        let component =
            plan.component(component_id)
                .ok_or_else(|| AdapterRoutingError::InvalidAliasRule {
                    detail: format!(
                        "weight plan '{}' has no component '{component_id}'",
                        plan.plan_id
                    ),
                })?;
        Ok(Self::from_component_plan(
            component,
            logical_weight_keys,
            allows_conv,
        ))
    }

    /// Derive a [`CanonicalAdapterSurface`] from one [`ComponentPlan`] and its canonical logical
    /// weight keys.
    pub fn from_component_plan<'a>(
        component: &ComponentPlan,
        logical_weight_keys: impl IntoIterator<Item = &'a str>,
        allows_conv: bool,
    ) -> Self {
        let surface_id = format!(
            "{}:{}",
            component.key_rules.mapping_id, component.component_id
        );
        Self::from_logical_keys(
            surface_id,
            component.component_id.clone(),
            logical_weight_keys,
            allows_conv,
        )
    }

    /// Derive canonical targets directly from a [`LogicalTransformDeclaration`] (such as a fused
    /// QKV weight declaration splitting into `to_q`, `to_k`, `to_v`).
    pub fn from_logical_transform(
        surface_id: impl Into<String>,
        component_id: impl Into<String>,
        decl: &LogicalTransformDeclaration,
        allows_conv: bool,
    ) -> Self {
        let keys = decl.outputs.iter().map(|o| o.logical_key.as_str());
        Self::from_logical_keys(surface_id, component_id, keys, allows_conv)
    }

    /// Canonical module paths (without `.weight`) in declaration order.
    pub fn canonical_modules(&self) -> Vec<String> {
        self.targets
            .iter()
            .map(|t| t.canonical_module.clone())
            .collect()
    }

    /// Build the Kohya `flattened_stem -> canonical_dotted_module` lookup reusing
    /// [`crate::weightsmeta::kohya_table`].
    pub fn kohya_lookup(&self) -> BTreeMap<String, String> {
        let paths = self.canonical_modules();
        wmeta::kohya_table(&paths)
    }

    /// Check whether `canonical_module` is present in this surface.
    pub fn contains_module(&self, canonical_module: &str) -> bool {
        self.targets
            .iter()
            .any(|t| t.canonical_module == canonical_module)
    }

    /// Look up one canonical target by module name.
    pub fn target(&self, canonical_module: &str) -> Option<&CanonicalAdapterTarget> {
        self.targets
            .iter()
            .find(|t| t.canonical_module == canonical_module)
    }
}

/// One output target produced by a fused adapter alias rule (`WGT-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedAdapterOutput {
    /// Canonical target module path (may contain `{i}` when inside
    /// [`AdapterAliasRule::IndexedBlockAlias`]).
    pub target_module: String,
    /// Optional row-slice for the up factor / reconstructed full delta along axis 0.
    #[serde(default)]
    pub up_slice: Option<AdapterRowSlice>,
    /// Optional row-slice for the down factor along axis 0.
    #[serde(default)]
    pub down_slice: Option<AdapterRowSlice>,
    /// Whether to swap the two halves of the output's leading axis after slicing (e.g. MiniMax-H3
    /// ComfyUI `mlp.fc1` `[gate|value]` ↔ `[value|gate]`).
    #[serde(default)]
    pub half_swap: bool,
    /// Optional alpha divisor when un-fusing block-diagonal factors (e.g. `Some(3)` for MiniMax-H3
    /// ComfyUI `attn.qkv_proj`).
    #[serde(default)]
    pub alpha_divisor: Option<usize>,
}

impl FusedAdapterOutput {
    pub fn rename(target_module: impl Into<String>) -> Self {
        Self {
            target_module: target_module.into(),
            up_slice: None,
            down_slice: None,
            half_swap: false,
            alpha_divisor: None,
        }
    }

    pub fn sliced(
        target_module: impl Into<String>,
        up_slice: AdapterRowSlice,
        down_slice: Option<AdapterRowSlice>,
    ) -> Self {
        Self {
            target_module: target_module.into(),
            up_slice: Some(up_slice),
            down_slice,
            half_swap: false,
            alpha_divisor: None,
        }
    }

    pub fn with_half_swap(mut self) -> Self {
        self.half_swap = true;
        self
    }

    pub fn with_alpha_divisor(mut self, divisor: usize) -> Self {
        self.alpha_divisor = Some(divisor);
        self
    }
}

/// One pure-data alias rule inside [`AdapterAliasTable`] (`WGT-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AdapterAliasRule {
    /// Strip a leading prefix from the stem when present.
    StripPrefix { prefix: String },
    /// Mark keys matching `matcher` as foreign (e.g. bundled text-encoder adapters on a DiT route).
    RejectForeign { matcher: KeyMatcher },
    /// Replace an exact module stem (e.g. `"first"` → `"img_in"`, `"final_layer.linear"` → `"proj_out"`).
    ReplaceExact { from: String, to: String },
    /// Replace a leading prefix (e.g. `"blocks."` → `"transformer_blocks."`).
    ReplacePrefix { from: String, to: String },
    /// Replace every occurrence of a substring segment inside the stem (e.g. `".self_attn."` → `".attn1."`).
    ReplaceSegment { from: String, to: String },
    /// Replace a trailing suffix (e.g. `".to_out.0"` → `".to_out"`, `".ffn.0"` → `".ffn.net.0.proj"`).
    ReplaceSuffix { from: String, to: String },
    /// Resolve a Kohya-flattened stem (`{prefix}{flattened}`) against the canonical surface's
    /// [`wmeta::kohya_table`], optionally also translating SDXL original-SD/A1111 stems via
    /// [`wmeta::resolve_kohya_stem`].
    KohyaFlattened {
        prefix: String,
        #[serde(default)]
        allow_original_sd_sdxl: bool,
    },
    /// Map one exact fused source stem to one or more canonical targets with optional row slices.
    FusedRowSplit {
        source_stem: String,
        outputs: Vec<FusedAdapterOutput>,
    },
    /// Parameterized indexed-block rename/split template. `source_template` must contain `{i}`
    /// once, matching any non-empty ASCII decimal block index and substituting `{i}` into each
    /// output's `target_module`.
    IndexedBlockAlias {
        source_template: String,
        outputs: Vec<FusedAdapterOutput>,
    },
    /// Reuse a [`WeightPlan`] component's [`KeyRule`] list directly on adapter stems (appending
    /// `.weight`, applying the `KeyRule`s including `SplitRows`, and stripping `.weight`).
    FromWeightPlanKeyRules {
        #[serde(default)]
        dialect: Option<SourceDialect>,
        rules: Vec<KeyRule>,
    },
}

impl AdapterAliasRule {
    /// Build a [`Self::FusedRowSplit`] rule directly from a [`LogicalTransformDeclaration`].
    pub fn from_logical_transform(
        source_stem: impl Into<String>,
        decl: &LogicalTransformDeclaration,
    ) -> Result<Self, AdapterRoutingError> {
        if decl.outputs.is_empty() {
            return Err(AdapterRoutingError::InvalidAliasRule {
                detail: "LogicalTransformDeclaration has no outputs".into(),
            });
        }
        let mut outputs = Vec::with_capacity(decl.outputs.len());
        for out in &decl.outputs {
            let target_module = out
                .logical_key
                .strip_suffix(".weight")
                .unwrap_or(&out.logical_key)
                .to_string();
            let up_slice = out.rows.map(|r| AdapterRowSlice::Range {
                row_start: r.start,
                row_len: r.len,
            });
            outputs.push(FusedAdapterOutput {
                target_module,
                up_slice,
                down_slice: None,
                half_swap: out.half_swap,
                alpha_divisor: None,
            });
        }
        Ok(Self::FusedRowSplit {
            source_stem: source_stem.into(),
            outputs,
        })
    }

    /// Validate static invariants of this rule.
    pub fn validate(&self, context: &str) -> Result<(), AdapterRoutingError> {
        match self {
            Self::StripPrefix { prefix } => {
                if prefix.is_empty() {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!("{context}: StripPrefix prefix must not be empty"),
                    });
                }
            }
            Self::RejectForeign { matcher } => {
                matcher
                    .validate(context)
                    .map_err(|e| AdapterRoutingError::InvalidAliasRule {
                        detail: format!("{context}: {e}"),
                    })?;
            }
            Self::ReplaceExact { from, to }
            | Self::ReplacePrefix { from, to }
            | Self::ReplaceSegment { from, to }
            | Self::ReplaceSuffix { from, to } => {
                if from.is_empty() || to.is_empty() {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!("{context}: replace from/to must not be empty"),
                    });
                }
            }
            Self::KohyaFlattened { prefix, .. } => {
                if prefix.is_empty() {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!("{context}: KohyaFlattened prefix must not be empty"),
                    });
                }
            }
            Self::FusedRowSplit {
                source_stem,
                outputs,
            } => {
                if source_stem.is_empty() || outputs.is_empty() {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!(
                            "{context}: FusedRowSplit requires non-empty source_stem and outputs"
                        ),
                    });
                }
                for (idx, out) in outputs.iter().enumerate() {
                    if out.target_module.is_empty() {
                        return Err(AdapterRoutingError::InvalidAliasRule {
                            detail: format!("{context}.outputs[{idx}]: empty target_module"),
                        });
                    }
                    if let Some(s) = &out.up_slice {
                        s.validate(&format!("{context}.outputs[{idx}].up_slice"))?;
                    }
                    if let Some(s) = &out.down_slice {
                        s.validate(&format!("{context}.outputs[{idx}].down_slice"))?;
                    }
                }
            }
            Self::IndexedBlockAlias {
                source_template,
                outputs,
            } => {
                let count = source_template.matches("{i}").count();
                if count != 1 || outputs.is_empty() {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!(
                            "{context}: IndexedBlockAlias source_template {source_template:?} \
                             must contain '{{i}}' exactly once and declare at least one output"
                        ),
                    });
                }
                for (idx, out) in outputs.iter().enumerate() {
                    if out.target_module.is_empty() {
                        return Err(AdapterRoutingError::InvalidAliasRule {
                            detail: format!("{context}.outputs[{idx}]: empty target_module"),
                        });
                    }
                    if let Some(s) = &out.up_slice {
                        s.validate(&format!("{context}.outputs[{idx}].up_slice"))?;
                    }
                    if let Some(s) = &out.down_slice {
                        s.validate(&format!("{context}.outputs[{idx}].down_slice"))?;
                    }
                }
            }
            Self::FromWeightPlanKeyRules { rules, .. } => {
                if rules.is_empty() {
                    return Err(AdapterRoutingError::InvalidAliasRule {
                        detail: format!(
                            "{context}: FromWeightPlanKeyRules rules must not be empty"
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// One resolved canonical destination for an adapter source key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedAdapterTarget {
    pub canonical_module: String,
    pub canonical_weight_key: String,
    #[serde(default)]
    pub up_slice: Option<AdapterRowSlice>,
    #[serde(default)]
    pub down_slice: Option<AdapterRowSlice>,
    #[serde(default)]
    pub half_swap: bool,
    #[serde(default)]
    pub alpha_divisor: Option<usize>,
}

impl ResolvedAdapterTarget {
    pub fn direct(canonical_module: impl Into<String>) -> Self {
        let canonical_module = canonical_module.into();
        let canonical_weight_key = format!("{canonical_module}.weight");
        Self {
            canonical_module,
            canonical_weight_key,
            up_slice: None,
            down_slice: None,
            half_swap: false,
            alpha_divisor: None,
        }
    }

    fn from_fused_output(out: &FusedAdapterOutput, block_index: Option<&str>) -> Self {
        let canonical_module = match block_index {
            Some(idx) => out.target_module.replace("{i}", idx),
            None => out.target_module.clone(),
        };
        let canonical_weight_key = format!("{canonical_module}.weight");
        Self {
            canonical_module,
            canonical_weight_key,
            up_slice: out.up_slice.clone(),
            down_slice: out.down_slice.clone(),
            half_swap: out.half_swap,
            alpha_divisor: out.alpha_divisor,
        }
    }
}

/// Outcome of resolving one adapter module stem through an [`AdapterAliasTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterResolution {
    /// Explicitly rejected as belonging to a foreign component (e.g. text encoder on a DiT route).
    Foreign,
    /// Resolved to one (rename/direct) or multiple (fused row-slice) canonical targets.
    Matched(Vec<ResolvedAdapterTarget>),
    /// Did not resolve to any canonical target (e.g. unknown kohya flattened stem).
    Unmatched,
}

impl AdapterResolution {
    pub fn targets(&self) -> Option<&[ResolvedAdapterTarget]> {
        match self {
            Self::Matched(v) => Some(v.as_slice()),
            Self::Foreign | Self::Unmatched => None,
        }
    }

    pub fn single_module(&self) -> Option<&str> {
        match self {
            Self::Matched(v)
                if v.len() == 1 && v[0].up_slice.is_none() && v[0].down_slice.is_none() =>
            {
                Some(v[0].canonical_module.as_str())
            }
            _ => None,
        }
    }
}

/// Pure-data alias table mapping external adapter naming dialects (PEFT, Diffusers, Kohya, BFL,
/// ComfyUI, family-native) onto canonical [`WeightPlan`] module names (`WGT-3`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterAliasTable {
    pub table_id: String,
    /// Namespace prefixes stripped before rule evaluation, tried in declaration order
    /// (longest-first).
    #[serde(default)]
    pub strip_prefixes: Vec<String>,
    /// Foreign-component matchers rejected up front (e.g. `lora_te`, `text_encoder`).
    #[serde(default)]
    pub reject_foreign: Vec<KeyMatcher>,
    /// Deterministic ordered rewrite / fused-split / kohya rules.
    #[serde(default)]
    pub rules: Vec<AdapterAliasRule>,
}

impl AdapterAliasTable {
    pub fn new(table_id: impl Into<String>) -> Self {
        Self {
            table_id: table_id.into(),
            strip_prefixes: Vec::new(),
            reject_foreign: Vec::new(),
            rules: Vec::new(),
        }
    }

    pub fn with_strip_prefixes<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.strip_prefixes = prefixes.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_reject_foreign(mut self, matchers: Vec<KeyMatcher>) -> Self {
        self.reject_foreign = matchers;
        self
    }

    pub fn with_rules(mut self, rules: Vec<AdapterAliasRule>) -> Self {
        self.rules = rules;
        self
    }

    /// Derive a base [`AdapterAliasTable`] directly from a [`WeightPlan`] component's [`KeyRules`].
    pub fn from_weight_plan_key_rules(
        table_id: impl Into<String>,
        key_rules: &KeyRules,
        strip_prefixes: Vec<String>,
    ) -> Self {
        let mut rules = Vec::new();
        for dialect_rules in &key_rules.dialect_rules {
            if !dialect_rules.rules.is_empty() {
                rules.push(AdapterAliasRule::FromWeightPlanKeyRules {
                    dialect: dialect_rules.dialect,
                    rules: dialect_rules.rules.clone(),
                });
            }
        }
        Self {
            table_id: table_id.into(),
            strip_prefixes,
            reject_foreign: Vec::new(),
            rules,
        }
    }

    /// Validate all structural invariants of this alias table (Tier 0).
    pub fn validate(&self) -> Result<(), AdapterRoutingError> {
        if self.table_id.trim().is_empty() {
            return Err(AdapterRoutingError::InvalidAliasRule {
                detail: "AdapterAliasTable::table_id must not be empty".into(),
            });
        }
        for (idx, p) in self.strip_prefixes.iter().enumerate() {
            if p.is_empty() {
                return Err(AdapterRoutingError::InvalidAliasRule {
                    detail: format!(
                        "{}.strip_prefixes[{idx}]: empty prefix (omit instead of adding \"\")",
                        self.table_id
                    ),
                });
            }
        }
        for (idx, m) in self.reject_foreign.iter().enumerate() {
            m.validate(&format!("{}.reject_foreign[{idx}]", self.table_id))
                .map_err(|e| AdapterRoutingError::InvalidAliasRule {
                    detail: e.to_string(),
                })?;
        }
        for (idx, r) in self.rules.iter().enumerate() {
            r.validate(&format!("{}.rules[{idx}]", self.table_id))?;
        }
        Ok(())
    }

    /// Resolve a raw adapter module stem (factor suffix already stripped) through this table.
    pub fn resolve_stem(
        &self,
        raw_stem: &str,
        kohya_lookup: &BTreeMap<String, String>,
    ) -> AdapterResolution {
        if raw_stem.is_empty() {
            return AdapterResolution::Unmatched;
        }
        if self.reject_foreign.iter().any(|m| m.matches(raw_stem)) {
            return AdapterResolution::Foreign;
        }

        let mut current = strip_first_prefix(raw_stem, &self.strip_prefixes).to_string();
        if self.reject_foreign.iter().any(|m| m.matches(&current)) {
            return AdapterResolution::Foreign;
        }

        let mut unmatched_kohya_prefix = false;

        for rule in &self.rules {
            match rule {
                AdapterAliasRule::StripPrefix { prefix } => {
                    if let Some(rest) = current.strip_prefix(prefix.as_str()) {
                        current = rest.to_string();
                    }
                }
                AdapterAliasRule::RejectForeign { matcher } => {
                    if matcher.matches(&current) {
                        return AdapterResolution::Foreign;
                    }
                }
                AdapterAliasRule::ReplaceExact { from, to } => {
                    if current == *from {
                        current = to.clone();
                    }
                }
                AdapterAliasRule::ReplacePrefix { from, to } => {
                    if let Some(rest) = current.strip_prefix(from.as_str()) {
                        current = format!("{to}{rest}");
                    }
                }
                AdapterAliasRule::ReplaceSegment { from, to } => {
                    if current.contains(from.as_str()) {
                        current = current.replace(from.as_str(), to.as_str());
                    }
                }
                AdapterAliasRule::ReplaceSuffix { from, to } => {
                    if let Some(head) = current.strip_suffix(from.as_str()) {
                        current = format!("{head}{to}");
                    }
                }
                AdapterAliasRule::KohyaFlattened {
                    prefix,
                    allow_original_sd_sdxl,
                } => {
                    if let Some(flat) = current.strip_prefix(prefix.as_str()) {
                        let resolved = if *allow_original_sd_sdxl {
                            wmeta::resolve_kohya_stem(flat, kohya_lookup)
                        } else {
                            kohya_lookup.get(flat).cloned()
                        };
                        match resolved {
                            Some(dotted) => {
                                // A Kohya stem can name a fused logical weight (e.g. SDXL's
                                // GEGLU projection). Its explicit dotted alias defines the same
                                // row split as the PEFT spelling.
                                if let Some(outputs) = self.rules.iter().find_map(|rule| match rule
                                {
                                    AdapterAliasRule::FusedRowSplit {
                                        source_stem,
                                        outputs,
                                    } if source_stem == &dotted => Some(outputs),
                                    _ => None,
                                }) {
                                    return AdapterResolution::Matched(
                                        outputs
                                            .iter()
                                            .map(|o| {
                                                ResolvedAdapterTarget::from_fused_output(o, None)
                                            })
                                            .collect(),
                                    );
                                }
                                return AdapterResolution::Matched(vec![
                                    ResolvedAdapterTarget::direct(dotted),
                                ]);
                            }
                            None => {
                                // Remember that a Kohya prefix matched but had no hit; a later
                                // KohyaFlattened or IndexedBlockAlias rule may still claim it,
                                // otherwise we fail closed as Unmatched rather than leaking a
                                // raw flattened stem as a dotted module path.
                                unmatched_kohya_prefix = true;
                            }
                        }
                    }
                }
                AdapterAliasRule::FusedRowSplit {
                    source_stem,
                    outputs,
                } => {
                    if current == *source_stem {
                        return AdapterResolution::Matched(
                            outputs
                                .iter()
                                .map(|o| ResolvedAdapterTarget::from_fused_output(o, None))
                                .collect(),
                        );
                    }
                }
                AdapterAliasRule::IndexedBlockAlias {
                    source_template,
                    outputs,
                } => {
                    if let Some(block_index) = match_indexed_template(source_template, &current) {
                        return AdapterResolution::Matched(
                            outputs
                                .iter()
                                .map(|o| {
                                    ResolvedAdapterTarget::from_fused_output(o, Some(block_index))
                                })
                                .collect(),
                        );
                    }
                }
                AdapterAliasRule::FromWeightPlanKeyRules { rules, .. } => {
                    match apply_weight_plan_key_rules_to_stem(&current, rules) {
                        WeightPlanStemOutcome::Dropped => return AdapterResolution::Foreign,
                        WeightPlanStemOutcome::Split(targets) => {
                            return AdapterResolution::Matched(targets);
                        }
                        WeightPlanStemOutcome::Rewritten(next) => {
                            current = next;
                        }
                    }
                }
            }
        }

        if unmatched_kohya_prefix || current.is_empty() {
            AdapterResolution::Unmatched
        } else {
            AdapterResolution::Matched(vec![ResolvedAdapterTarget::direct(current)])
        }
    }

    /// Split a full adapter tensor key (e.g. `"lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight"`)
    /// into its [`AdapterFactorRole`] and resolved canonical target(s).
    pub fn resolve_key(
        &self,
        full_key: &str,
        kohya_lookup: &BTreeMap<String, String>,
    ) -> Option<(AdapterFactorRole, AdapterResolution)> {
        let (stem, role) = split_adapter_key(full_key)?;
        Some((role, self.resolve_stem(stem, kohya_lookup)))
    }
}

fn strip_first_prefix<'a>(stem: &'a str, prefixes: &[String]) -> &'a str {
    for prefix in prefixes {
        if let Some(rest) = stem.strip_prefix(prefix.as_str()) {
            return rest;
        }
    }
    stem
}

fn match_indexed_template<'a>(template: &str, candidate: &'a str) -> Option<&'a str> {
    let (before, after) = template.split_once("{i}")?;
    if candidate.len() < before.len() + after.len() {
        return None;
    }
    if !candidate.starts_with(before) || !candidate.ends_with(after) {
        return None;
    }
    let middle = &candidate[before.len()..candidate.len() - after.len()];
    if middle.is_empty() || !middle.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(middle)
}

enum WeightPlanStemOutcome {
    Dropped,
    Split(Vec<ResolvedAdapterTarget>),
    Rewritten(String),
}

fn apply_weight_plan_key_rules_to_stem(stem: &str, rules: &[KeyRule]) -> WeightPlanStemOutcome {
    let mut key = format!("{stem}.weight");
    for rule in rules {
        match rule {
            KeyRule::DropExact { exact } => {
                if key == *exact || stem == *exact {
                    return WeightPlanStemOutcome::Dropped;
                }
            }
            KeyRule::StripPrefix { prefix } => {
                if let Some(rest) = key.strip_prefix(prefix.as_str()) {
                    key = rest.to_string();
                }
            }
            KeyRule::ReplacePrefix { from, to } => {
                if let Some(rest) = key.strip_prefix(from.as_str()) {
                    key = format!("{to}{rest}");
                }
            }
            KeyRule::ReplaceExact { from, to } => {
                if key == *from {
                    key = to.clone();
                }
            }
            KeyRule::AliasBase {
                from, to, suffixes, ..
            } => {
                for suf in suffixes {
                    if key == format!("{from}{suf}") {
                        key = format!("{to}{suf}");
                        break;
                    }
                }
            }
            KeyRule::ReplaceSegment { from, to } => {
                if key.contains(from.as_str()) {
                    key = key.replace(from.as_str(), to.as_str());
                }
            }
            KeyRule::SplitRows { suffix, outputs } => {
                if let Some(head) = key.strip_suffix(suffix.as_str()) {
                    let targets = outputs
                        .iter()
                        .map(|o| {
                            let full = format!("{head}{}", o.output_suffix);
                            let module = full.strip_suffix(".weight").unwrap_or(&full).to_string();
                            ResolvedAdapterTarget {
                                canonical_weight_key: format!("{module}.weight"),
                                canonical_module: module,
                                up_slice: Some(AdapterRowSlice::Range {
                                    row_start: o.row_start,
                                    row_len: o.row_len,
                                }),
                                down_slice: None,
                                half_swap: o.half_swap,
                                alpha_divisor: None,
                            }
                        })
                        .collect();
                    return WeightPlanStemOutcome::Split(targets);
                }
            }
        }
    }
    let out_stem = key.strip_suffix(".weight").unwrap_or(&key).to_string();
    WeightPlanStemOutcome::Rewritten(out_stem)
}

// -------------------------------------------------------------------------------------------------
// Shared CanonicalAdapterRouter (used identically by MLX and Candle)
// -------------------------------------------------------------------------------------------------

/// Backend-neutral canonical adapter router binding one [`CanonicalAdapterSurface`] (and its
/// derived Kohya table) together with one [`AdapterAliasTable`]. Both `mlx-layers`/`mlx-gen` and
/// `candle-layers`/`candle-gen` route adapter keys through this single implementation (`WGT-3`).
#[derive(Clone, Debug)]
pub struct CanonicalAdapterRouter {
    surface: CanonicalAdapterSurface,
    alias_table: AdapterAliasTable,
    kohya_lookup: BTreeMap<String, String>,
    strict_surface: bool,
}

impl CanonicalAdapterRouter {
    /// Construct a router bound to a concrete [`CanonicalAdapterSurface`] (e.g. derived from a
    /// loaded host's canonical module paths or a [`WeightPlan`] component's logical keys).
    /// When `strict_surface` is `true`, targets not present in `surface` return
    /// [`AdapterResolution::Unmatched`].
    pub fn new(
        surface: CanonicalAdapterSurface,
        alias_table: AdapterAliasTable,
        strict_surface: bool,
    ) -> Self {
        let kohya_lookup = surface.kohya_lookup();
        Self {
            surface,
            alias_table,
            kohya_lookup,
            strict_surface,
        }
    }

    /// Construct a router with an open surface (normalizes and expands aliases without requiring a
    /// pre-enumerated module list; Kohya lookup can still be supplied via `kohya_lookup`).
    pub fn from_alias_table(
        alias_table: AdapterAliasTable,
        kohya_lookup: BTreeMap<String, String>,
    ) -> Self {
        Self {
            surface: CanonicalAdapterSurface::default(),
            alias_table,
            kohya_lookup,
            strict_surface: false,
        }
    }

    pub fn surface(&self) -> &CanonicalAdapterSurface {
        &self.surface
    }

    pub fn alias_table(&self) -> &AdapterAliasTable {
        &self.alias_table
    }

    pub fn kohya_lookup(&self) -> &BTreeMap<String, String> {
        &self.kohya_lookup
    }

    /// Resolve a raw module stem to canonical target(s), optionally filtering against `surface`.
    pub fn resolve_stem(&self, raw_stem: &str) -> AdapterResolution {
        let resolved = self.alias_table.resolve_stem(raw_stem, &self.kohya_lookup);
        if !self.strict_surface {
            return resolved;
        }
        match resolved {
            AdapterResolution::Matched(targets) => {
                let filtered: Vec<_> = targets
                    .into_iter()
                    .filter(|t| self.surface.contains_module(&t.canonical_module))
                    .collect();
                if filtered.is_empty() {
                    AdapterResolution::Unmatched
                } else {
                    AdapterResolution::Matched(filtered)
                }
            }
            other => other,
        }
    }

    /// Resolve a full adapter tensor key (with factor suffix) to `(role, AdapterResolution)`.
    pub fn resolve_key(&self, full_key: &str) -> Option<(AdapterFactorRole, AdapterResolution)> {
        let (stem, role) = split_adapter_key(full_key)?;
        Some((role, self.resolve_stem(stem)))
    }
}

// -------------------------------------------------------------------------------------------------
// RouteStructure.adapters.routing metadata (`REG-1`, `WGT-3`)
// -------------------------------------------------------------------------------------------------

fn default_true() -> bool {
    true
}

/// Canonical adapter routing metadata attached to [`AdapterSurface::routing`] (`#[serde(skip)]`,
/// leaving `sga.capabilities/2` wire schema byte-identical) (`REG-1`, `WGT-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalAdapterRouting {
    /// Stable routing declaration id (e.g. `"flux1-mlx"`, `"sdxl-candle"`).
    pub routing_id: String,
    /// Owning component id inside `RouteStructure.weight_plan.plan` (e.g. `"transformer"`, `"unet"`).
    pub target_component: String,
    /// Canonical module prefixes adapted on this route (e.g. `["transformer_blocks.", "single_transformer_blocks."]`).
    #[serde(default)]
    pub canonical_prefixes: Vec<String>,
    /// Data-driven alias table for this route.
    pub alias_table: AdapterAliasTable,
    /// Whether this route can structurally switch from `FusedMerge` / `BaseDenoiserOnly` to
    /// `ForwardResidual` when an active Feature requests runtime scales (`WGT-3`).
    /// `false` on merge-only routes ⇒ requesting runtime scales fails closed with `DEC-13`
    /// [`AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute`].
    pub supports_residual_switch: bool,
    /// Whether this route supports deterministic ordered fold (`OrderedAdapterFold`) for
    /// non-commutative adapters (`DoRA` / `BoRA`).
    #[serde(default = "default_true")]
    pub supports_ordered_fold: bool,
    /// Optional declared MoE expert application order (e.g. `Some(ExpertAdapterOrder::SharedFirst)`).
    #[serde(default)]
    pub expert_order: Option<ExpertAdapterOrder>,
}

impl CanonicalAdapterRouting {
    pub fn new(
        routing_id: impl Into<String>,
        target_component: impl Into<String>,
        alias_table: AdapterAliasTable,
        supports_residual_switch: bool,
    ) -> Self {
        Self {
            routing_id: routing_id.into(),
            target_component: target_component.into(),
            canonical_prefixes: Vec::new(),
            alias_table,
            supports_residual_switch,
            supports_ordered_fold: true,
            expert_order: None,
        }
    }

    pub fn with_canonical_prefixes<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.canonical_prefixes = prefixes.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_expert_order(mut self, order: ExpertAdapterOrder) -> Self {
        self.expert_order = Some(order);
        self
    }

    pub fn with_ordered_fold(mut self, supports: bool) -> Self {
        self.supports_ordered_fold = supports;
        self
    }

    /// Validate structural invariants of this routing declaration (Tier 0 conformance).
    pub fn validate(&self) -> Result<(), AdapterRoutingError> {
        if self.routing_id.trim().is_empty() {
            return Err(AdapterRoutingError::InvalidAliasRule {
                detail: "CanonicalAdapterRouting::routing_id must not be empty".into(),
            });
        }
        if self.target_component.trim().is_empty() {
            return Err(AdapterRoutingError::InvalidAliasRule {
                detail: format!(
                    "CanonicalAdapterRouting '{}': target_component must not be empty",
                    self.routing_id
                ),
            });
        }
        for (idx, p) in self.canonical_prefixes.iter().enumerate() {
            if p.trim().is_empty() {
                return Err(AdapterRoutingError::InvalidAliasRule {
                    detail: format!(
                        "CanonicalAdapterRouting '{}': canonical_prefixes[{idx}] must not be empty",
                        self.routing_id
                    ),
                });
            }
        }
        self.alias_table.validate()
    }
}

// -------------------------------------------------------------------------------------------------
// Install policy enforcement & deterministic OrderedAdapterFold (`WGT-3`, `DEC-13`)
// -------------------------------------------------------------------------------------------------

/// Whether adapter installation kept the route's default policy or explicitly switched to
/// `ForwardResidual` because an active Feature requested runtime scales (`WGT-3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstallPolicySwitch {
    /// Kept the route's declared default policy (preserves AP13 class (a) parity).
    PreservedRouteDefault,
    /// Switched from dense `FusedMerge` / `BaseDenoiserOnly` to `ForwardResidual` ONLY because
    /// an active Feature requires runtime/per-phase scales (result-changing; recorded in receipt).
    SwitchedToResidualForRuntimeScales,
}

/// One adapter entry submitted to [`resolve_adapter_install_policy`].
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterInstallEntry {
    /// Original 0-based slot in `LoadSpec::adapters` so reports stay correlated after MoE ordering.
    pub request_slot: usize,
    /// Stable human-readable label (e.g. filename or path display).
    pub label: String,
    /// Detected weight/math kind (`Lora`, `Lokr`, `Loha`, `DiffPatch`, `Dora`, `Bora`).
    pub weight_kind: AdapterWeightKind,
    /// Uniform scalar strength.
    pub scale: f32,
    /// Optional per-pass runtime scales (e.g. LTX `[stage1, stage2]`).
    pub pass_scales: Option<Vec<f32>>,
    /// Optional Wan MoE expert targeting.
    pub moe_expert: Option<MoeExpert>,
}

/// Request handed to [`resolve_adapter_install_policy`].
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterInstallRequest {
    pub route_id: String,
    pub entries: Vec<AdapterInstallEntry>,
    /// Explicitly true when an active Feature requires runtime scales (also inferred true whenever
    /// any entry carries non-empty `pass_scales`).
    pub needs_runtime_scales: bool,
    /// Optional MoE expert being assembled (`Some(High)` / `Some(Low)` on Wan A14B).
    pub moe_expert: Option<MoeExpert>,
    /// Optional MoE application order override (defaults to `routing.expert_order` or `Request`).
    pub expert_order: Option<ExpertAdapterOrder>,
}

impl AdapterInstallRequest {
    /// Build an [`AdapterInstallRequest`] from `LoadSpec::adapters` and detected
    /// [`AdapterWeightKind`]s (falling back to [`AdapterWeightKind::from_declared_kind`] if
    /// `detected_kinds` is shorter or empty).
    pub fn from_specs(
        route_id: impl Into<String>,
        specs: &[AdapterSpec],
        detected_kinds: &[AdapterWeightKind],
        feature_needs_runtime_scales: bool,
    ) -> Self {
        let entries = specs
            .iter()
            .enumerate()
            .map(|(slot, spec)| {
                let weight_kind = detected_kinds
                    .get(slot)
                    .copied()
                    .unwrap_or_else(|| AdapterWeightKind::from_declared_kind(spec.kind));
                AdapterInstallEntry {
                    request_slot: slot,
                    label: spec.path.display().to_string(),
                    weight_kind,
                    scale: spec.scale,
                    pass_scales: spec.pass_scales.clone(),
                    moe_expert: spec.moe_expert,
                }
            })
            .collect();
        Self {
            route_id: route_id.into(),
            entries,
            needs_runtime_scales: feature_needs_runtime_scales,
            moe_expert: None,
            expert_order: None,
        }
    }

    pub fn with_moe_expert(mut self, expert: MoeExpert, order: ExpertAdapterOrder) -> Self {
        self.moe_expert = Some(expert);
        self.expert_order = Some(order);
        self
    }

    /// True if either the caller's active Feature or any entry's `pass_scales` requires runtime
    /// scales.
    pub fn effective_needs_runtime_scales(&self) -> bool {
        self.needs_runtime_scales
            || self
                .entries
                .iter()
                .any(|e| e.pass_scales.as_ref().is_some_and(|ps| !ps.is_empty()))
    }
}

/// One step in a deterministic [`OrderedAdapterFold`] plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderedAdapterStep {
    /// Deterministic 0-based execution index.
    pub execution_index: usize,
    /// Original 0-based request slot in `LoadSpec::adapters`.
    pub request_slot: usize,
    pub label: String,
    pub weight_kind: AdapterWeightKind,
    pub commutativity: AdapterCommutativity,
    pub scale: f32,
    pub has_pass_scales: bool,
}

/// Deterministic ordered fold plan (`WGT-3`). When `requires_strict_order` is `true` (one or more
/// `DoRA` / `BoRA` steps), executors MUST apply steps strictly in `execution_index` order without
/// commuting or batch-fusing across non-commutative boundaries.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OrderedAdapterFold {
    pub steps: Vec<OrderedAdapterStep>,
    pub requires_strict_order: bool,
}

/// Compiled adapter installation plan and receipt record (`WGT-3`, `DEC-13`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdapterInstallPlan {
    pub route_id: String,
    pub declared_policy: AdapterInstallPolicy,
    pub effective_policy: AdapterInstallPolicy,
    pub policy_switch: InstallPolicySwitch,
    /// Present only when `policy_switch == InstallPolicySwitch::SwitchedToResidualForRuntimeScales`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_switch_reason: Option<String>,
    pub ordered_fold: OrderedAdapterFold,
}

/// Resolve the effective [`AdapterInstallPolicy`], runtime-scale switch/refusal, and deterministic
/// [`OrderedAdapterFold`] for one route and request (`WGT-3`, `DEC-13`).
pub fn resolve_adapter_install_policy(
    surface: &AdapterSurface,
    request: &AdapterInstallRequest,
) -> Result<AdapterInstallPlan, AdapterRoutingError> {
    let needs_runtime_scales = request.effective_needs_runtime_scales();
    if request.entries.is_empty() && !needs_runtime_scales {
        return Ok(AdapterInstallPlan {
            route_id: request.route_id.clone(),
            declared_policy: surface.install_policy,
            effective_policy: surface.install_policy,
            policy_switch: InstallPolicySwitch::PreservedRouteDefault,
            policy_switch_reason: None,
            ordered_fold: OrderedAdapterFold::default(),
        });
    }

    if surface.install_policy == AdapterInstallPolicy::Unsupported
        || (!surface.supports_lora && !surface.supports_lokr)
    {
        return Err(AdapterRoutingError::AdaptersUnsupportedOnRoute {
            route_id: request.route_id.clone(),
        });
    }

    let (effective_policy, policy_switch, policy_switch_reason) = if needs_runtime_scales {
        match surface.install_policy {
            AdapterInstallPolicy::ForwardResidual => (
                AdapterInstallPolicy::ForwardResidual,
                InstallPolicySwitch::PreservedRouteDefault,
                None,
            ),
            AdapterInstallPolicy::FusedMerge | AdapterInstallPolicy::BaseDenoiserOnly => {
                if surface.supports_residual_switch() {
                    (
                        AdapterInstallPolicy::ForwardResidual,
                        InstallPolicySwitch::SwitchedToResidualForRuntimeScales,
                        Some(format!(
                            "route '{}' switched from {:?} to ForwardResidual because an active \
                             feature requires runtime/per-phase adapter scales (result-changing; \
                             WGT-3)",
                            request.route_id, surface.install_policy
                        )),
                    )
                } else {
                    return Err(
                        AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute {
                            route_id: request.route_id.clone(),
                            default_policy: surface.install_policy,
                            reason: "route does not declare a residual-capable switch \
                                     (supports_residual_switch = false); dense merge-only weights \
                                     cannot vary adapter strength per phase"
                                .into(),
                        },
                    );
                }
            }
            AdapterInstallPolicy::Unsupported => {
                return Err(AdapterRoutingError::AdaptersUnsupportedOnRoute {
                    route_id: request.route_id.clone(),
                });
            }
        }
    } else {
        // AP13 class (a): preserve the route's default install policy when no runtime-scale
        // Feature is active. Never arbitrarily switch dense FusedMerge to ForwardResidual.
        (
            surface.install_policy,
            InstallPolicySwitch::PreservedRouteDefault,
            None,
        )
    };

    // Build deterministic execution order honoring optional MoE expert filter & order.
    let order = request
        .expert_order
        .or_else(|| surface.routing.as_ref().and_then(|r| r.expert_order))
        .unwrap_or(ExpertAdapterOrder::Request);

    let ordered_entries: Vec<&AdapterInstallEntry> = match request.moe_expert {
        None => request.entries.iter().collect(),
        Some(expert) => match order {
            ExpertAdapterOrder::Request => request
                .entries
                .iter()
                .filter(|e| e.moe_expert.is_none() || e.moe_expert == Some(expert))
                .collect(),
            ExpertAdapterOrder::SharedFirst => request
                .entries
                .iter()
                .filter(|e| e.moe_expert.is_none())
                .chain(
                    request
                        .entries
                        .iter()
                        .filter(|e| e.moe_expert == Some(expert)),
                )
                .collect(),
        },
    };

    let mut steps = Vec::with_capacity(ordered_entries.len());
    let mut requires_strict_order = false;
    for (exec_idx, entry) in ordered_entries.into_iter().enumerate() {
        let commutativity = entry.weight_kind.commutativity();
        if commutativity == AdapterCommutativity::NonCommutativeOrdered {
            requires_strict_order = true;
            if needs_runtime_scales {
                return Err(
                    AdapterRoutingError::NonCommutativeRuntimeScalesUnsupported {
                        route_id: request.route_id.clone(),
                        weight_kind: entry.weight_kind,
                        reason: "weight-space multiplicative folds (DoRA/BoRA) cannot execute as \
                                 forward-time additive per-pass residuals"
                            .into(),
                    },
                );
            }
            if let Some(routing) = &surface.routing {
                if !routing.supports_ordered_fold {
                    return Err(AdapterRoutingError::InvalidOrderedFold {
                        detail: format!(
                            "route '{}' does not support non-commutative {:?} ordered fold",
                            request.route_id, entry.weight_kind
                        ),
                    });
                }
            }
        }
        steps.push(OrderedAdapterStep {
            execution_index: exec_idx,
            request_slot: entry.request_slot,
            label: entry.label.clone(),
            weight_kind: entry.weight_kind,
            commutativity,
            scale: entry.scale,
            has_pass_scales: entry.pass_scales.as_ref().is_some_and(|ps| !ps.is_empty()),
        });
    }

    Ok(AdapterInstallPlan {
        route_id: request.route_id.clone(),
        declared_policy: surface.install_policy,
        effective_policy,
        policy_switch,
        policy_switch_reason,
        ordered_fold: OrderedAdapterFold {
            steps,
            requires_strict_order,
        },
    })
}
