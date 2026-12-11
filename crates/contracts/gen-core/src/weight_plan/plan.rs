//! Declarative [`WeightPlan`] and [`ComponentPlan`] schema (`WGT-1`, `REG-1`).

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::checkpoint_codec::WeightEncoding;
use crate::runtime::Quant;
use crate::weightsmeta::Dtype;

use super::WeightPlanError;

/// Current canonical schema version emitted in [`WeightPlan`] and [`super::WeightPlanReceipt`].
pub const WEIGHT_PLAN_SCHEMA_VERSION: u32 = 1;

/// Execution backend target for backend-conditional layout and dtype rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightPlanBackend {
    Mlx,
    Candle,
}

impl WeightPlanBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Candle => "candle",
        }
    }
}

/// Checkpoint storage dialect accepted by a [`ComponentPlan`] (`WGT-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceDialect {
    /// SceneWorks pre-quantized split-tier directory (MLX affine `U32`+`.scales`+`.biases` or
    /// Candle stored-GGML `U8` blocks accompanied by `config.json` quantization metadata).
    SplitTier,
    /// Single-file checkpoint (`.safetensors`), including ComfyUI separate-component or fused
    /// checkpoints with optional `.comfy_quant` / `_quantization_metadata`.
    SingleFile,
    /// `.gguf` container carrying ggml block-quantized and K-quant tensors.
    Gguf,
    /// Hugging Face diffusers multi-component snapshot directory (`transformer/`, `vae/`, etc.).
    Diffusers,
    /// PyTorch `.pth` / `.pt` / `.bin` archive.
    Pth,
    /// Sharded safetensors (`model-00001-of-NNNNN.safetensors`, optional index JSON).
    ShardedSafetensors,
}

impl SourceDialect {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SplitTier => "split_tier",
            Self::SingleFile => "single_file",
            Self::Gguf => "gguf",
            Self::Diffusers => "diffusers",
            Self::Pth => "pth",
            Self::ShardedSafetensors => "sharded_safetensors",
        }
    }

    /// Infer a single-file dialect from a **lexical** path's extension without ever calling
    /// `std::fs::canonicalize` (`M1`: preserves symlink-extension dispatch on Hugging Face blob
    /// caches where canonical targets are extensionless SHA-256 blobs).
    pub fn from_lexical_file_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "safetensors" => Some(Self::SingleFile),
            "gguf" => Some(Self::Gguf),
            "pth" | "pt" | "bin" => Some(Self::Pth),
            _ => None,
        }
    }
}

/// Pure, serializable matcher over logical or physical tensor keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KeyMatcher {
    Any,
    Exact { value: String },
    Prefix { value: String },
    Suffix { value: String },
    Contains { value: String },
    Regex { pattern: String },
    All { matchers: Vec<KeyMatcher> },
    AnyOf { matchers: Vec<KeyMatcher> },
}

impl KeyMatcher {
    pub fn exact(value: impl Into<String>) -> Self {
        Self::Exact {
            value: value.into(),
        }
    }

    pub fn prefix(value: impl Into<String>) -> Self {
        Self::Prefix {
            value: value.into(),
        }
    }

    pub fn suffix(value: impl Into<String>) -> Self {
        Self::Suffix {
            value: value.into(),
        }
    }

    pub fn contains(value: impl Into<String>) -> Self {
        Self::Contains {
            value: value.into(),
        }
    }

    pub fn regex(pattern: impl Into<String>) -> Self {
        Self::Regex {
            pattern: pattern.into(),
        }
    }

    pub fn validate(&self, context: &str) -> Result<(), WeightPlanError> {
        match self {
            Self::Any => Ok(()),
            Self::Exact { value }
            | Self::Prefix { value }
            | Self::Suffix { value }
            | Self::Contains { value } => {
                if value.is_empty() {
                    return Err(WeightPlanError::InvalidPlanDefinition {
                        detail: format!("{context}: key matcher value must not be empty"),
                    });
                }
                Ok(())
            }
            Self::Regex { pattern } => {
                regex::Regex::new(pattern).map_err(|err| {
                    WeightPlanError::InvalidPlanDefinition {
                        detail: format!("{context}: invalid regex {pattern:?}: {err}"),
                    }
                })?;
                Ok(())
            }
            Self::All { matchers } | Self::AnyOf { matchers } => {
                if matchers.is_empty() {
                    return Err(WeightPlanError::InvalidPlanDefinition {
                        detail: format!("{context}: composite key matcher must not be empty"),
                    });
                }
                for m in matchers {
                    m.validate(context)?;
                }
                Ok(())
            }
        }
    }

    pub fn matches(&self, key: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Exact { value } => key == value,
            Self::Prefix { value } => key.starts_with(value.as_str()),
            Self::Suffix { value } => key.ends_with(value.as_str()),
            Self::Contains { value } => key.contains(value.as_str()),
            Self::Regex { pattern } => regex::Regex::new(pattern)
                .map(|re| re.is_match(key))
                .unwrap_or(false),
            Self::All { matchers } => matchers.iter().all(|m| m.matches(key)),
            Self::AnyOf { matchers } => matchers.iter().any(|m| m.matches(key)),
        }
    }
}

/// One output slice produced by a [`KeyRule::SplitRows`] rule (e.g. fused QKV → Q/K/V).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowSplitOutput {
    /// Replacement suffix for the split output (e.g. `".attention.to_q.weight"`).
    pub output_suffix: String,
    /// Starting row along axis 0.
    pub row_start: usize,
    /// Row length along axis 0.
    pub row_len: usize,
    /// Whether to swap the two halves of the output's leading axis after slicing.
    #[serde(default)]
    pub half_swap: bool,
}

/// One deterministic physical-key → logical-key rewrite rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum KeyRule {
    /// Strip a leading prefix when present (first matching prefix in sequence).
    StripPrefix { prefix: String },
    /// Replace a leading prefix with a new prefix.
    ReplacePrefix { from: String, to: String },
    /// Replace an exact key with another exact key.
    ReplaceExact { from: String, to: String },
    /// Alias a base parameter name across a set of suffixes (e.g. `[".weight", ".bias",
    /// ".scales", ".biases"]`), rewriting `{from}{suffix}` -> `{to}{suffix}`.
    /// When `overwrite` is `true`, an existing target key in the same file is deterministically
    /// superseded by the aliased source (matching MLX's `Weights::alias` semantics).
    AliasBase {
        from: String,
        to: String,
        suffixes: Vec<String>,
        #[serde(default)]
        overwrite: bool,
    },
    /// Replace every occurrence of a substring segment inside the key.
    ReplaceSegment { from: String, to: String },
    /// Split one fused physical weight along leading axis 0 into multiple logical outputs.
    SplitRows {
        suffix: String,
        outputs: Vec<RowSplitOutput>,
    },
    /// Explicitly drop a non-weight sentinel key (e.g. `"scaled_fp8"`).
    DropExact { exact: String },
}

/// Dialect-scoped key-mapping rules for one [`ComponentPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialectKeyRules {
    /// Which dialect(s) this rule set applies to (`None` = default fallback for all dialects).
    pub dialect: Option<SourceDialect>,
    /// Ordered rules applied deterministically to each physical key.
    pub rules: Vec<KeyRule>,
    /// Optional component prefixes that select tensors belonging to this component inside a fused
    /// single-file checkpoint (empty = every non-dropped key belongs to this component).
    #[serde(default)]
    pub fused_component_prefixes: Vec<String>,
    /// When `true`, keys that do not match any `fused_component_prefixes` are ignored as belonging
    /// to sibling components in the same fused checkpoint.
    #[serde(default)]
    pub ignore_other_fused_components: bool,
}

/// Complete physical → logical key rules for a [`ComponentPlan`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRules {
    /// Stable mapping identifier recorded in receipts.
    pub mapping_id: String,
    /// Ordered dialect-specific (and optional default `dialect: None`) rule tables.
    pub dialect_rules: Vec<DialectKeyRules>,
}

impl KeyRules {
    pub fn identity(mapping_id: impl Into<String>) -> Self {
        Self {
            mapping_id: mapping_id.into(),
            dialect_rules: Vec::new(),
        }
    }

    /// Select the rule set for `dialect`, falling back to a `dialect: None` default if present.
    pub fn rules_for_dialect(&self, dialect: SourceDialect) -> Option<&DialectKeyRules> {
        self.dialect_rules
            .iter()
            .find(|r| r.dialect == Some(dialect))
            .or_else(|| self.dialect_rules.iter().find(|r| r.dialect.is_none()))
    }
}

/// Structural tensor layout transform applied after decode (`WGT-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutTransform {
    /// Preserve stored axis order.
    Identity,
    /// PyTorch/Candle Conv2d `[O, I, H, W]` → MLX Conv2d `[O, H, W, I]`.
    OihwToOhwi,
    /// MLX Conv2d `[O, H, W, I]` → PyTorch/Candle Conv2d `[O, I, H, W]`.
    OhwiToOihw,
    /// PyTorch/Candle Conv3d `[O, I, D, H, W]` → MLX Conv3d `[O, D, H, W, I]`.
    OidhwToOdhwi,
    /// Reshape `[O, I, 1, 1]` 1×1 conv projection to `[O, I]` linear matrix.
    ReshapeMatrixFromConv1x1,
    /// Transpose a 2-D `[rows, cols]` matrix to `[cols, rows]`.
    Transpose2d,
    /// Exchange the two halves of axis 0 (AdaLN shift/scale convention swap).
    HalfSwapLeadingAxis,
}

impl LayoutTransform {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::OihwToOhwi => "oihw_to_ohwi",
            Self::OhwiToOihw => "ohwi_to_oihw",
            Self::OidhwToOdhwi => "oidhw_to_odhwi",
            Self::ReshapeMatrixFromConv1x1 => "reshape_matrix_from_conv1x1",
            Self::Transpose2d => "transpose_2d",
            Self::HalfSwapLeadingAxis => "half_swap_leading_axis",
        }
    }

    /// Compute the post-transform shape from a logical pre-transform shape, failing closed on rank
    /// mismatch or invalid geometry.
    pub fn apply_shape(self, shape: &[usize]) -> Result<Vec<usize>, String> {
        match self {
            Self::Identity => Ok(shape.to_vec()),
            Self::OihwToOhwi => match shape {
                [o, i, h, w] => Ok(vec![*o, *h, *w, *i]),
                _ => Err(format!("oihw_to_ohwi requires rank 4, got {shape:?}")),
            },
            Self::OhwiToOihw => match shape {
                [o, h, w, i] => Ok(vec![*o, *i, *h, *w]),
                _ => Err(format!("ohwi_to_oihw requires rank 4, got {shape:?}")),
            },
            Self::OidhwToOdhwi => match shape {
                [o, i, d, h, w] => Ok(vec![*o, *d, *h, *w, *i]),
                _ => Err(format!("oidhw_to_odhwi requires rank 5, got {shape:?}")),
            },
            Self::ReshapeMatrixFromConv1x1 => match shape {
                [o, i, 1, 1] | [o, i] => Ok(vec![*o, *i]),
                _ => Err(format!(
                    "reshape_matrix_from_conv1x1 requires [O, I, 1, 1] or [O, I], got {shape:?}"
                )),
            },
            Self::Transpose2d => match shape {
                [r, c] => Ok(vec![*c, *r]),
                _ => Err(format!("transpose_2d requires rank 2, got {shape:?}")),
            },
            Self::HalfSwapLeadingAxis => {
                let Some(&rows) = shape.first() else {
                    return Err("half_swap_leading_axis requires rank >= 1".into());
                };
                if !rows.is_multiple_of(2) {
                    return Err(format!(
                        "half_swap_leading_axis requires even leading axis, got {rows}"
                    ));
                }
                Ok(shape.to_vec())
            }
        }
    }
}

/// Backend-conditional tensor layout rule (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutRule {
    pub rule_id: String,
    /// `None` applies on every backend; `Some(b)` applies only when compiling for backend `b`.
    pub backend: Option<WeightPlanBackend>,
    /// Optional dialect filter (`None` applies to every dialect).
    #[serde(default)]
    pub dialect: Option<SourceDialect>,
    /// Logical-key matcher.
    pub key_matcher: KeyMatcher,
    /// Optional rank constraint (e.g. `Some(4)` for Conv2d weights).
    pub rank: Option<usize>,
    /// Transform applied when matched.
    pub transform: LayoutTransform,
}

/// Planned dense/compute floating-point dtype policy (`WGT-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannedDtype {
    Bf16,
    F16,
    F32,
    PreserveSource,
}

impl PlannedDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::PreserveSource => "preserve_source",
        }
    }

    /// Resolve a concrete dtype label given the source safetensors dtype.
    pub fn resolve_label(self, source_dtype: Option<Dtype>) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::PreserveSource => match source_dtype {
                Some(Dtype::BF16) => "bf16",
                Some(Dtype::F16) => "f16",
                Some(Dtype::F32) => "f32",
                Some(Dtype::F64) => "f64",
                _ => "bf16",
            },
        }
    }

    pub fn element_bytes(self, source_dtype: Option<Dtype>) -> u64 {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::PreserveSource => match source_dtype {
                Some(d) => d.size() as u64,
                None => 2,
            },
        }
    }
}

/// Precision island overriding [`DtypePolicy::default_dtype`] for matched keys (e.g. norms,
/// timestep embeddings, or output projections kept in F32).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DtypeIsland {
    pub island_id: String,
    pub matcher: KeyMatcher,
    pub dtype: PlannedDtype,
}

/// Component dtype policy with ordered first-match precision islands (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DtypePolicy {
    pub default_dtype: PlannedDtype,
    #[serde(default)]
    pub islands: Vec<DtypeIsland>,
}

impl Default for DtypePolicy {
    fn default() -> Self {
        Self {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        }
    }
}

impl DtypePolicy {
    pub fn resolve(&self, logical_key: &str) -> (PlannedDtype, Option<&str>) {
        for island in &self.islands {
            if island.matcher.matches(logical_key) {
                return (island.dtype, Some(island.island_id.as_str()));
            }
        }
        (self.default_dtype, None)
    }
}

/// What to do when a quantizable linear's input dimension is not divisible by `group_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum AlignmentFallback {
    /// Keep the unaligned tensor dense rather than padding or failing.
    KeepDense,
    /// Fail closed at plan-compile time.
    Refuse,
    /// Pad the contraction axis to a multiple of `multiple` during quantization.
    PadToMultiple { multiple: usize },
}

/// Declarative per-component quantization predicate and alignment fallback (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantPredicate {
    /// Whether this component participates in load-time quantization at all.
    pub enabled: bool,
    /// Logical keys eligible for quantization (e.g. suffix `.weight`).
    pub quantizable: KeyMatcher,
    /// Logical keys explicitly excluded from quantization (norms, biases, heads, convs).
    #[serde(default)]
    pub excluded: Vec<KeyMatcher>,
    /// Minimum tensor rank required for quantization (typically 2).
    pub min_rank: usize,
    /// Quantization group size (e.g. 64 for MLX affine, 32 for GGML Q4_0/Q4_1/Q8_0).
    pub group_size: usize,
    /// Policy when `in_features % group_size != 0`.
    pub alignment_fallback: AlignmentFallback,
}

impl QuantPredicate {
    /// A disabled predicate (component stays dense regardless of target tier).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            quantizable: KeyMatcher::Any,
            excluded: Vec::new(),
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        }
    }

    /// Evaluate whether `logical_key` with `logical_shape` should be quantized, kept dense, or
    /// hit alignment fallback.
    pub fn evaluate(&self, logical_key: &str, logical_shape: &[usize]) -> QuantDecision {
        if !self.enabled {
            return QuantDecision::KeepDense {
                reason: "quantization_disabled".into(),
            };
        }
        if logical_shape.len() < self.min_rank {
            return QuantDecision::KeepDense {
                reason: "below_min_rank".into(),
            };
        }
        if !self.quantizable.matches(logical_key) {
            return QuantDecision::KeepDense {
                reason: "not_selected".into(),
            };
        }
        if self.excluded.iter().any(|m| m.matches(logical_key)) {
            return QuantDecision::KeepDense {
                reason: "excluded".into(),
            };
        }
        let in_features = *logical_shape.last().unwrap_or(&0);
        if self.group_size > 0 && !in_features.is_multiple_of(self.group_size) {
            return QuantDecision::Unaligned {
                in_features,
                group_size: self.group_size,
                fallback: self.alignment_fallback,
            };
        }
        QuantDecision::Quantize {
            group_size: self.group_size,
        }
    }
}

/// Outcome of evaluating [`QuantPredicate`] on one tensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum QuantDecision {
    Quantize {
        group_size: usize,
    },
    KeepDense {
        reason: String,
    },
    Unaligned {
        in_features: usize,
        group_size: usize,
        fallback: AlignmentFallback,
    },
}

/// Serializable quantization tier mirroring [`crate::runtime::Quant`] (`None` = dense).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannedQuantTier {
    Dense,
    Q4,
    Q8,
    Nvfp4,
    Fp8Rowwise,
}

impl PlannedQuantTier {
    pub const fn from_option_quant(quant: Option<Quant>) -> Self {
        match quant {
            None => Self::Dense,
            Some(Quant::Q4) => Self::Q4,
            Some(Quant::Q8) => Self::Q8,
            Some(Quant::Nvfp4) => Self::Nvfp4,
            Some(Quant::Fp8Rowwise) => Self::Fp8Rowwise,
        }
    }

    pub const fn to_option_quant(self) -> Option<Quant> {
        match self {
            Self::Dense => None,
            Self::Q4 => Some(Quant::Q4),
            Self::Q8 => Some(Quant::Q8),
            Self::Nvfp4 => Some(Quant::Nvfp4),
            Self::Fp8Rowwise => Some(Quant::Fp8Rowwise),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Q4 => "q4",
            Self::Q8 => "q8",
            Self::Nvfp4 => "nvfp4",
            Self::Fp8Rowwise => "fp8_rowwise",
        }
    }
}

/// Declared, measured precision floor permitting a component to sit above the user's selected
/// quant tier under [`crate::tier_integrity`] (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierFloor {
    /// Minimum permitted tier for this component (e.g. `PlannedQuantTier::Q8` for a control branch
    /// under a `Q4` base, or `PlannedQuantTier::Dense` for a sensitive VAE).
    pub minimum_tier: PlannedQuantTier,
    /// Stable exception identifier recorded in the compiled receipt.
    pub exception_id: String,
    /// Human-readable basis for the precision floor.
    pub rationale: String,
}

/// Per-component quantization tier policy (`WGT-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentTier {
    /// Explicit component tier override, or `None` to follow the plan's selected target tier.
    pub override_tier: Option<PlannedQuantTier>,
    /// Optional declared precision floor / tier-integrity exception.
    pub floor: Option<TierFloor>,
}

impl ComponentTier {
    /// Follow the user's selected tier with no above-tier exception.
    pub fn follow_selected() -> Self {
        Self::default()
    }

    /// Pin this component to a minimum precision floor with an explicit measured exception.
    pub fn with_floor(
        minimum_tier: PlannedQuantTier,
        exception_id: impl Into<String>,
        rationale: impl Into<String>,
    ) -> Self {
        Self {
            override_tier: None,
            floor: Some(TierFloor {
                minimum_tier,
                exception_id: exception_id.into(),
                rationale: rationale.into(),
            }),
        }
    }

    /// Pin this component to the dense precision floor with an explicit documented exception.
    pub fn dense_only(exception_id: impl Into<String>, rationale: impl Into<String>) -> Self {
        Self::with_floor(PlannedQuantTier::Dense, exception_id, rationale)
    }
}

/// Plan-wide tier-integrity enforcement policy backed by [`crate::tier_integrity`] (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierIntegrityPolicy {
    /// When `true` (default), any component whose resolved tier sits strictly above the selected
    /// tier (per [`crate::tier_integrity::is_above_selected_tier`]) without a matching declared
    /// [`TierFloor`] fails closed at compile time.
    pub enforce_strict: bool,
}

impl Default for TierIntegrityPolicy {
    fn default() -> Self {
        Self {
            enforce_strict: true,
        }
    }
}

/// Block structure of a component for streaming/windowed residency (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BlockLayout {
    /// Loaded as one monolithic component without indexed block windows.
    Monolithic,
    /// Repeating indexed block stack (`{prefix}{0..count}.*`), optionally block-streamable.
    IndexedBlocks {
        prefix: String,
        count: usize,
        streamable: bool,
    },
    /// Named logical tensor groups (e.g. `["encoder", "decoder"]`).
    NamedGroups { groups: Vec<String> },
}

/// Expected key/shape/encoding invariant verified header-only before GPU payload movement (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyExpectation {
    pub logical_key: String,
    #[serde(default)]
    pub expected_shape: Option<Vec<usize>>,
    #[serde(default)]
    pub expected_rank: Option<usize>,
    #[serde(default)]
    pub allowed_encodings: Vec<WeightEncoding>,
}

impl KeyExpectation {
    pub fn required(logical_key: impl Into<String>) -> Self {
        Self {
            logical_key: logical_key.into(),
            expected_shape: None,
            expected_rank: None,
            allowed_encodings: Vec::new(),
        }
    }

    pub fn with_shape(mut self, shape: Vec<usize>) -> Self {
        self.expected_shape = Some(shape);
        self
    }

    pub fn with_rank(mut self, rank: usize) -> Self {
        self.expected_rank = Some(rank);
        self
    }

    pub fn with_encodings(mut self, encodings: Vec<WeightEncoding>) -> Self {
        self.allowed_encodings = encodings;
        self
    }
}

/// Header-only expectations for one [`ComponentPlan`] (`WGT-1`, `AC1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightExpectation {
    /// Logical keys that MUST be present after key mapping.
    #[serde(default)]
    pub required_keys: Vec<KeyExpectation>,
    /// Logical key prefixes that must match at least one planned tensor.
    #[serde(default)]
    pub required_prefixes: Vec<String>,
    /// Minimum number of logical weight tensors expected for this component.
    #[serde(default)]
    pub min_tensor_count: usize,
    /// When `false`, any physical key that fails to map (or is not accounted for by a known
    /// companion/drop rule) fails closed.
    #[serde(default)]
    pub allow_extra_keys: bool,
    /// When `true` and [`BlockLayout::IndexedBlocks`] is declared, every block index `0..count`
    /// must have at least one mapped tensor present in the headers.
    #[serde(default)]
    pub require_all_indexed_blocks: bool,
}

/// Declarative specification of one model component inside a [`WeightPlan`] (`WGT-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentPlan {
    pub component_id: String,
    pub required: bool,
    #[serde(default)]
    pub subdir: Option<String>,
    pub accepted_dialects: Vec<SourceDialect>,
    pub key_rules: KeyRules,
    #[serde(default)]
    pub layout_rules: Vec<LayoutRule>,
    pub dtype_policy: DtypePolicy,
    pub quant_predicate: QuantPredicate,
    pub tier: ComponentTier,
    pub block_layout: BlockLayout,
    pub expectations: WeightExpectation,
}

/// Complete declarative weight plan for a model route (`WGT-1`, `REG-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightPlan {
    pub plan_id: String,
    pub schema_version: u32,
    pub components: Vec<ComponentPlan>,
    pub tier_integrity: TierIntegrityPolicy,
    /// Explicit publisher dialect for components with weights and unquantized activations.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub weight_only_components:
        std::collections::BTreeMap<String, crate::checkpoint_codec::WeightOnlyDialect>,
}

impl WeightPlan {
    pub fn new(plan_id: impl Into<String>, components: Vec<ComponentPlan>) -> Self {
        Self {
            plan_id: plan_id.into(),
            schema_version: WEIGHT_PLAN_SCHEMA_VERSION,
            components,
            tier_integrity: TierIntegrityPolicy::default(),
            weight_only_components: Default::default(),
        }
    }

    pub fn component(&self, component_id: &str) -> Option<&ComponentPlan> {
        self.components
            .iter()
            .find(|c| c.component_id == component_id)
    }

    /// Validate structural invariants of the declarative plan itself (Tier 0 conformance).
    pub fn validate_definition(&self) -> Result<(), WeightPlanError> {
        if self.plan_id.trim().is_empty() {
            return Err(WeightPlanError::InvalidPlanDefinition {
                detail: "plan_id must not be empty".into(),
            });
        }
        if self.schema_version != WEIGHT_PLAN_SCHEMA_VERSION {
            return Err(WeightPlanError::InvalidPlanDefinition {
                detail: format!(
                    "unsupported weight plan schema_version {}; expected {WEIGHT_PLAN_SCHEMA_VERSION}",
                    self.schema_version
                ),
            });
        }
        if self.components.is_empty() {
            return Err(WeightPlanError::InvalidPlanDefinition {
                detail: format!("weight plan '{}' declares no components", self.plan_id),
            });
        }
        let mut seen_ids = BTreeSet::new();
        for comp in &self.components {
            if comp.component_id.trim().is_empty() {
                return Err(WeightPlanError::InvalidPlanDefinition {
                    detail: format!("weight plan '{}' has empty component_id", self.plan_id),
                });
            }
            if !seen_ids.insert(comp.component_id.as_str()) {
                return Err(WeightPlanError::InvalidPlanDefinition {
                    detail: format!(
                        "weight plan '{}' declares duplicate component_id '{}'",
                        self.plan_id, comp.component_id
                    ),
                });
            }
            if comp.accepted_dialects.is_empty() {
                return Err(WeightPlanError::InvalidPlanDefinition {
                    detail: format!(
                        "component '{}' must accept at least one SourceDialect",
                        comp.component_id
                    ),
                });
            }
            if comp.quant_predicate.enabled && comp.quant_predicate.group_size == 0 {
                return Err(WeightPlanError::InvalidPlanDefinition {
                    detail: format!(
                        "component '{}' enables quantization with group_size 0",
                        comp.component_id
                    ),
                });
            }
            if let AlignmentFallback::PadToMultiple { multiple: 0 } =
                comp.quant_predicate.alignment_fallback
            {
                return Err(WeightPlanError::InvalidPlanDefinition {
                    detail: format!(
                        "component '{}' declares PadToMultiple with multiple 0",
                        comp.component_id
                    ),
                });
            }
            comp.quant_predicate.quantizable.validate(&format!(
                "{}.quant_predicate.quantizable",
                comp.component_id
            ))?;
            for (idx, ex) in comp.quant_predicate.excluded.iter().enumerate() {
                ex.validate(&format!(
                    "{}.quant_predicate.excluded[{idx}]",
                    comp.component_id
                ))?;
            }
            for rule in &comp.layout_rules {
                rule.key_matcher.validate(&format!(
                    "{}.layout_rules.{}",
                    comp.component_id, rule.rule_id
                ))?;
            }
            for island in &comp.dtype_policy.islands {
                island.matcher.validate(&format!(
                    "{}.dtype_policy.islands.{}",
                    comp.component_id, island.island_id
                ))?;
            }
            if let Some(floor) = &comp.tier.floor {
                if floor.exception_id.trim().is_empty() || floor.rationale.trim().is_empty() {
                    return Err(WeightPlanError::InvalidPlanDefinition {
                        detail: format!(
                            "component '{}' tier floor must declare non-empty exception_id and rationale",
                            comp.component_id
                        ),
                    });
                }
            }
            if let BlockLayout::IndexedBlocks { prefix, count, .. } = &comp.block_layout {
                if prefix.is_empty() || *count == 0 {
                    return Err(WeightPlanError::InvalidPlanDefinition {
                        detail: format!(
                            "component '{}' IndexedBlocks requires non-empty prefix and count > 0",
                            comp.component_id
                        ),
                    });
                }
            }
        }
        for id in self.weight_only_components.keys() {
            if !seen_ids.contains(id.as_str()) {
                return Err(WeightPlanError::InvalidPlanDefinition {
                    detail: format!("weight-only source references undeclared component '{id}'"),
                });
            }
        }
        Ok(())
    }
}
