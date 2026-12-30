//! Native LoRA training job specification, serving-target validation, and
//! deterministic job identity digests (`sceneworks.llm_lora_job.v1`).

use std::collections::{BTreeMap, BTreeSet};

use crate::adapter::{
    glimmer::{Projection as GlimmerProjection, Variant},
    peft::{Geometry, Projection},
};
use serde::{Deserialize, Serialize};

use crate::adapter::{normalize_model_id, PeftLoraConfig, QwenAdapterGeometry, QwenLoraProjection};

use super::interchange::{TemplateIdentity, TrainingBaseFamily};
use super::{
    canonical_f64_bits, canonical_json_sha256_ref, normalize_sha256_hex, normalize_sha256_ref,
    require_non_empty, TrainingContractError, NATIVE_TRAINING_JOB_SCHEMA_VERSION,
    QWEN38_OFFICIAL_BASE_CONFIG_SHA256, QWEN38_OFFICIAL_BASE_REPO, QWEN38_OFFICIAL_BASE_REVISION,
    QWEN4_OFFICIAL_BASE_CONFIG_SHA256, QWEN4_OFFICIAL_BASE_REPO, QWEN4_OFFICIAL_BASE_REVISION,
    ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
};

/// Training objective supported by native LoRA jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingObjectiveKind {
    SupervisedLora,
    Grpo,
}

/// Exact publisher base checkpoint bound to a native training job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingBaseSpec {
    pub family: TrainingBaseFamily,
    pub repo_id: String,
    pub revision: String,
    pub config_sha256: String,
    /// Publisher storage precision, including Nano mixed-precision storage.
    pub build_dtype: String,
    /// Explicit opt-in for small synthetic proof bases during backend/contract proofs.
    /// Official production jobs keep `proof_base = false` and pin exact official repo/revision/config.
    #[serde(default)]
    pub proof_base: bool,
}

impl TrainingBaseSpec {
    /// Construct the pinned official `Qwen/Qwen4-35B-A3B` bf16 base spec.
    pub fn official_qwen4() -> Self {
        Self {
            family: TrainingBaseFamily::Qwen4Moe,
            repo_id: QWEN4_OFFICIAL_BASE_REPO.to_string(),
            revision: QWEN4_OFFICIAL_BASE_REVISION.to_string(),
            config_sha256: QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
            build_dtype: "bf16".to_string(),
            proof_base: false,
        }
    }

    /// Construct the pinned official `Qwen/Qwen3.8-27B` bf16 base spec.
    pub fn official_qwen38() -> Self {
        Self {
            family: TrainingBaseFamily::Qwen38Dense,
            repo_id: QWEN38_OFFICIAL_BASE_REPO.to_string(),
            revision: QWEN38_OFFICIAL_BASE_REVISION.to_string(),
            config_sha256: QWEN38_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
            build_dtype: "bf16".to_string(),
            proof_base: false,
        }
    }

    /// Exact Glimmer 1.5 BF16 source, also used by the serving verifier.
    pub fn official_glimmer() -> Self {
        let tier = crate::glimmer::Tier::Bf16;
        Self {
            family: TrainingBaseFamily::Glimmer,
            repo_id: tier.repository().into(),
            revision: tier.revision().into(),
            config_sha256: super::sha256_bytes_hex(include_bytes!("../glimmer/config.json")),
            build_dtype: "bf16".into(),
            proof_base: false,
        }
    }

    /// Validate the family-specific build, non-empty identifiers, SHA-256 format, and official
    /// Qwen4 / Qwen3.8 pins when `proof_base == false`.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        if self.family != TrainingBaseFamily::NemoChonkNano && self.build_dtype.trim() != "bf16" {
            return Err(TrainingContractError::InvalidBaseSpec {
                reason: format!(
                    "native LoRA training requires a `bf16` base, got build_dtype `{}`",
                    self.build_dtype
                ),
            });
        }
        let repo = require_non_empty("base.repo_id", &self.repo_id)?;
        let rev = require_non_empty("base.revision", &self.revision)?;
        let cfg_sha = normalize_sha256_hex("base.config_sha256", &self.config_sha256)?;

        if !self.proof_base
            || matches!(
                self.family,
                TrainingBaseFamily::Glimmer | TrainingBaseFamily::NemoChonkNano
            )
        {
            let (expected_repo, expected_rev, expected_cfg) = match self.family {
                TrainingBaseFamily::NemoChonkNano => {
                    return self.check_compatible(&Self::official_nemo_chonk_nano())
                }
                TrainingBaseFamily::Glimmer => {
                    return self.check_compatible(&Self::official_glimmer())
                }
                TrainingBaseFamily::Qwen4Moe => (
                    QWEN4_OFFICIAL_BASE_REPO,
                    QWEN4_OFFICIAL_BASE_REVISION,
                    QWEN4_OFFICIAL_BASE_CONFIG_SHA256,
                ),
                TrainingBaseFamily::Qwen38Dense => (
                    QWEN38_OFFICIAL_BASE_REPO,
                    QWEN38_OFFICIAL_BASE_REVISION,
                    QWEN38_OFFICIAL_BASE_CONFIG_SHA256,
                ),
            };
            if normalize_model_id(repo) != normalize_model_id(expected_repo) {
                return Err(TrainingContractError::InvalidBaseSpec {
                    reason: format!(
                        "{:?} base repo `{repo}` does not match pinned official `{expected_repo}` (set proof_base=true only for synthetic proof bases)",
                        self.family
                    ),
                });
            }
            if rev != expected_rev {
                return Err(TrainingContractError::InvalidBaseSpec {
                    reason: format!(
                        "{:?} base revision `{rev}` does not match pinned official `{expected_rev}`",
                        self.family
                    ),
                });
            }
            if cfg_sha != expected_cfg {
                return Err(TrainingContractError::InvalidBaseSpec {
                    reason: format!(
                        "{:?} base config_sha256 `{cfg_sha}` does not match pinned official `{expected_cfg}`",
                        self.family
                    ),
                });
            }
        }
        Ok(())
    }

    /// Confirm the actual sealed model is the requested, unquantized Glimmer base.
    pub fn validate_against_glimmer(
        &self,
        base: &crate::adapter::glimmer::Base,
    ) -> Result<(), TrainingContractError> {
        self.check_compatible(&Self::official_glimmer())?;
        if base.variant() != Variant::Bf16
            || base.repository() != crate::glimmer::Tier::Bf16.repository()
            || base.revision() != self.revision.trim()
            || base.config_sha256()
                != normalize_sha256_hex("base.config_sha256", &self.config_sha256)?
        {
            return Err(TrainingContractError::InvalidBaseSpec {
                reason: "expected the exact Glimmer BF16 training checkpoint".into(),
            });
        }
        base.ensure_unchanged()
            .map_err(|e| TrainingContractError::InvalidBaseSpec {
                reason: e.to_string(),
            })
    }

    /// Cross-check this base spec against a loaded `config.json` geometry and its SHA-256.
    pub fn validate_against_geometry(
        &self,
        geometry: &QwenAdapterGeometry,
        actual_config_sha256: &str,
    ) -> Result<(), TrainingContractError> {
        self.validate()?;
        let expected_sha = normalize_sha256_hex("base.config_sha256", &self.config_sha256)?;
        let actual_sha = normalize_sha256_hex("actual_config_sha256", actual_config_sha256)?;
        if actual_sha != expected_sha {
            return Err(TrainingContractError::ConflictingBaseIdentity {
                expected: expected_sha,
                found: actual_sha,
            });
        }
        match self.family {
            TrainingBaseFamily::NemoChonkNano => {
                return Err(TrainingContractError::InvalidBaseSpec {
                    reason: "Nano requires a verified publisher snapshot".into(),
                })
            }
            TrainingBaseFamily::Glimmer => {
                return Err(TrainingContractError::InvalidBaseSpec {
                    reason: "Glimmer requires a verified BF16 base, not Qwen geometry".into(),
                })
            }
            TrainingBaseFamily::Qwen4Moe => {
                if geometry.num_experts == 0 || geometry.model_type != "qwen4_moe_text" {
                    return Err(TrainingContractError::ConflictingBaseIdentity {
                        expected: "qwen4_moe_text (num_experts > 0)".to_string(),
                        found: format!(
                            "{} (num_experts={})",
                            geometry.model_type, geometry.num_experts
                        ),
                    });
                }
            }
            TrainingBaseFamily::Qwen38Dense => {
                if geometry.num_experts != 0
                    || !matches!(geometry.model_type.as_str(), "qwen3_5_text" | "qwen3_5")
                {
                    return Err(TrainingContractError::ConflictingBaseIdentity {
                        expected: "qwen3_5_text / qwen3_5 (num_experts == 0)".to_string(),
                        found: format!(
                            "{} (num_experts={})",
                            geometry.model_type, geometry.num_experts
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Compare two base specs for exact identity equality.
    pub fn check_compatible(&self, expected: &Self) -> Result<(), TrainingContractError> {
        if self.family == TrainingBaseFamily::NemoChonkNano
            || expected.family == TrainingBaseFamily::NemoChonkNano
        {
            if self != &Self::official_nemo_chonk_nano() || self != expected {
                return Err(TrainingContractError::InvalidBaseSpec {
                    reason: "expected the exact official Nano checkpoint".into(),
                });
            }
            return Ok(());
        }
        let actual = self.canonical()?;
        let exp = expected.canonical()?;
        if actual != exp {
            return Err(TrainingContractError::ConflictingBaseIdentity {
                expected: format!(
                    "{:?}:{}@{}({}, dtype={}, proof={})",
                    exp.family,
                    exp.repo_id,
                    exp.revision,
                    exp.config_sha256,
                    exp.build_dtype,
                    exp.proof_base
                ),
                found: format!(
                    "{:?}:{}@{}({}, dtype={}, proof={})",
                    actual.family,
                    actual.repo_id,
                    actual.revision,
                    actual.config_sha256,
                    actual.build_dtype,
                    actual.proof_base
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn canonical(&self) -> Result<Self, TrainingContractError> {
        if self.family == TrainingBaseFamily::NemoChonkNano {
            self.validate()?;
            return Ok(self.clone());
        }
        Ok(Self {
            family: self.family,
            repo_id: normalize_model_id(&self.repo_id),
            revision: require_non_empty("base.revision", &self.revision)?.to_string(),
            config_sha256: normalize_sha256_hex("base.config_sha256", &self.config_sha256)?,
            build_dtype: self.build_dtype.trim().to_string(),
            proof_base: self.proof_base,
        })
    }
}

/// LoRA architecture and target configuration validated against `core_llm::adapter` serving rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraTrainingSpec {
    pub rank: u32,
    pub alpha: f64,
    pub use_rslora: bool,
    #[serde(default)]
    pub target_modules: Vec<String>,
    #[serde(default)]
    pub target_parameters: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rank_pattern: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub alpha_pattern: BTreeMap<String, f64>,
    pub init_seed: u64,
}

impl LoraTrainingSpec {
    /// Validate rank, alpha, patterns, and every declared `target_modules` / `target_parameters`
    /// entry against the serving contract for `family`.
    pub fn validate(&self, family: TrainingBaseFamily) -> Result<(), TrainingContractError> {
        if family == TrainingBaseFamily::NemoChonkNano {
            self.resolve_nemo_chonk_target_specs().map(|_| ())
        } else if family == TrainingBaseFamily::Glimmer {
            self.resolve_glimmer_target_specs().map(|_| ())
        } else {
            self.validate_fields(family)
        }
    }

    pub(super) fn validate_fields(
        &self,
        family: TrainingBaseFamily,
    ) -> Result<(), TrainingContractError> {
        if self.rank == 0 {
            return Err(TrainingContractError::InvalidLoraSpec {
                reason: "lora.rank must be >= 1".to_string(),
            });
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(TrainingContractError::InvalidLoraSpec {
                reason: format!("lora.alpha ({}) must be finite and > 0", self.alpha),
            });
        }
        if self.target_modules.is_empty() && self.target_parameters.is_empty() {
            return Err(TrainingContractError::InvalidLoraSpec {
                reason: "at least one entry in target_modules or target_parameters is required"
                    .to_string(),
            });
        }

        let mut seen_rank_keys = BTreeSet::new();
        for (k, &r) in &self.rank_pattern {
            let trimmed = k.trim();
            if trimmed.is_empty() || r == 0 {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: format!("invalid rank_pattern entry `{k}` = {r}"),
                });
            }
            if !seen_rank_keys.insert(trimmed.to_string()) {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: format!("duplicate rank_pattern key `{trimmed}` after trimming"),
                });
            }
        }
        let mut seen_alpha_keys = BTreeSet::new();
        for (k, &a) in &self.alpha_pattern {
            let trimmed = k.trim();
            if trimmed.is_empty() || !a.is_finite() || a <= 0.0 {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: format!("invalid alpha_pattern entry `{k}` = {a}"),
                });
            }
            if !seen_alpha_keys.insert(trimmed.to_string()) {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: format!("duplicate alpha_pattern key `{trimmed}` after trimming"),
                });
            }
        }

        let mut seen_modules = BTreeSet::new();
        for raw in &self.target_modules {
            let name = raw.trim();
            if name.is_empty() {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: "target_modules contains an empty entry".to_string(),
                });
            }
            if !seen_modules.insert(name.to_string()) {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: format!("duplicate target_modules entry `{name}`"),
                });
            }
            validate_module_target_name(family, name)?;
        }

        match family {
            TrainingBaseFamily::NemoChonkNano
            | TrainingBaseFamily::Glimmer
            | TrainingBaseFamily::Qwen38Dense => {
                if let Some(first) = self.target_parameters.first() {
                    return Err(TrainingContractError::UnsupportedLoraTarget {
                        family,
                        target: first.clone(),
                        reason: format!(
                            "{family:?} does not support fused expert target_parameters"
                        ),
                    });
                }
            }
            TrainingBaseFamily::Qwen4Moe => {
                let mut seen_params = BTreeSet::new();
                for raw in &self.target_parameters {
                    let name = raw.trim();
                    if name.is_empty() {
                        return Err(TrainingContractError::InvalidLoraSpec {
                            reason: "target_parameters contains an empty entry".to_string(),
                        });
                    }
                    if !seen_params.insert(name.to_string()) {
                        return Err(TrainingContractError::InvalidLoraSpec {
                            reason: format!("duplicate target_parameters entry `{name}`"),
                        });
                    }
                    validate_qwen4_parameter_target_name(name)?;
                }
            }
        }
        Ok(())
    }

    /// Return a copy with trimmed `target_modules`, `target_parameters`, `rank_pattern`, and
    /// `alpha_pattern` keys.
    pub(crate) fn normalized(&self) -> Self {
        Self {
            rank: self.rank,
            alpha: self.alpha,
            use_rslora: self.use_rslora,
            target_modules: self
                .target_modules
                .iter()
                .map(|s| s.trim().to_string())
                .collect(),
            target_parameters: self
                .target_parameters
                .iter()
                .map(|s| s.trim().to_string())
                .collect(),
            rank_pattern: self
                .rank_pattern
                .iter()
                .map(|(k, &v)| (k.trim().to_string(), v))
                .collect(),
            alpha_pattern: self
                .alpha_pattern
                .iter()
                .map(|(k, &v)| (k.trim().to_string(), v))
                .collect(),
            init_seed: self.init_seed,
        }
    }
}

/// One resolved `(layer, projection)` training target with canonical PEFT 0.22 keys,
/// per-target `rank`/`alpha`/`scale`, and exact projection shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedTrainingTarget<P = QwenLoraProjection> {
    pub layer: usize,
    pub projection: P,
    pub rank: u32,
    pub alpha: f64,
    pub scale: f64,
    pub in_features: usize,
    pub out_features: usize,
    pub num_experts: usize,
    pub packed_rank: usize,
    pub lora_a_key: String,
    pub lora_b_key: String,
}

impl LoraTrainingSpec {
    /// Resolve the pinned BF16 training map with the same PEFT 0.22 config,
    /// matching rules, shapes and keys as serving and export.
    pub fn resolve_glimmer_target_specs(
        &self,
    ) -> Result<Vec<ResolvedTrainingTarget<GlimmerProjection>>, TrainingContractError> {
        let tier = Variant::Bf16.origin();
        self.resolve_specs(
            TrainingBaseFamily::Glimmer,
            &Variant::Bf16,
            tier.repository(),
            Some(tier.revision()),
        )
    }

    /// Resolve exact `(layer, QwenLoraProjection)` pairs using the exact same serving target
    /// resolution logic as `core_llm::adapter`, including `rank_pattern` and `alpha_pattern`
    /// validation.
    pub fn resolve_targets_for_geometry(
        &self,
        family: TrainingBaseFamily,
        geometry: &QwenAdapterGeometry,
    ) -> Result<BTreeSet<(usize, QwenLoraProjection)>, TrainingContractError> {
        let specs = self.resolve_target_specs_for_geometry(family, geometry)?;
        Ok(specs.into_iter().map(|s| (s.layer, s.projection)).collect())
    }

    /// Resolve every `(layer, QwenLoraProjection)` target together with its exact serving/PEFT 0.22
    /// `rank`, `alpha`, `scale`, shapes, and canonical PEFT tensor keys, refusing any unmatched
    /// `rank_pattern` or `alpha_pattern` keys up front.
    pub fn resolve_target_specs_for_geometry(
        &self,
        family: TrainingBaseFamily,
        geometry: &QwenAdapterGeometry,
    ) -> Result<Vec<ResolvedTrainingTarget>, TrainingContractError> {
        let repo = match family {
            TrainingBaseFamily::NemoChonkNano => {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: "Nano requires resolve_nemo_chonk_target_specs".into(),
                })
            }
            TrainingBaseFamily::Glimmer => {
                return Err(TrainingContractError::InvalidLoraSpec {
                    reason: "Glimmer requires resolve_glimmer_target_specs".into(),
                })
            }
            TrainingBaseFamily::Qwen4Moe => QWEN4_OFFICIAL_BASE_REPO,
            TrainingBaseFamily::Qwen38Dense => QWEN38_OFFICIAL_BASE_REPO,
        };
        let is_qwen4 = matches!(family, TrainingBaseFamily::Qwen4Moe);
        if is_qwen4 && geometry.num_experts == 0 {
            return Err(TrainingContractError::InvalidLoraSpec {
                reason:
                    "Qwen4 LoRA target resolution requires Qwen4 MoE geometry (num_experts > 0)"
                        .to_string(),
            });
        }
        if !is_qwen4 && geometry.num_experts != 0 {
            return Err(TrainingContractError::InvalidLoraSpec {
                reason: "Qwen3.8 LoRA target resolution requires dense geometry (num_experts == 0)"
                    .to_string(),
            });
        }
        self.resolve_specs(family, geometry, repo, None)
    }

    fn resolve_specs<G: Geometry>(
        &self,
        family: TrainingBaseFamily,
        geometry: &G,
        repo: &str,
        revision: Option<&str>,
    ) -> Result<Vec<ResolvedTrainingTarget<G::Target>>, TrainingContractError> {
        self.validate_fields(family)?;
        let normalized = self.normalized();
        let config =
            super::peft_export::adapter_config(geometry.family(), repo, revision, &normalized);
        let cfg = PeftLoraConfig::parse(&config, Some(geometry.family())).map_err(|e| {
            TrainingContractError::InvalidLoraSpec {
                reason: e.to_string(),
            }
        })?;
        let declared = geometry.declared_targets(&cfg).map_err(|e| {
            TrainingContractError::UnsupportedLoraTarget {
                family,
                target: format!(
                    "{:?}/{:?}",
                    normalized.target_modules, normalized.target_parameters
                ),
                reason: e.to_string(),
            }
        })?;
        let rank_alpha = cfg
            .resolve_rank_and_alpha_for_targets(geometry.family().regex(), &declared)
            .map_err(|e| TrainingContractError::InvalidLoraSpec {
                reason: e.to_string(),
            })?;

        let mut out = Vec::with_capacity(declared.len());
        for &(layer, projection) in &declared {
            let (rank, alpha) = rank_alpha[&(layer, projection)];
            let scale = crate::adapter::lora_scale(alpha, rank, cfg.use_rslora);
            let (out_features, in_features) =
                geometry
                    .shape(projection)
                    .map_err(|e| TrainingContractError::InvalidLoraSpec {
                        reason: e.to_string(),
                    })?;
            let num_experts = if projection.is_expert_parameter() {
                geometry.num_experts()
            } else {
                1
            };
            let packed_rank = (rank as usize).checked_mul(num_experts).ok_or_else(|| {
                TrainingContractError::InvalidLoraSpec {
                    reason: "packed LoRA rank overflow".to_string(),
                }
            })?;
            let (lora_a_key, lora_b_key) =
                super::peft_export::tensor_keys(layer, projection, &declared);
            out.push(ResolvedTrainingTarget {
                layer,
                projection,
                rank,
                alpha,
                scale,
                in_features,
                out_features,
                num_experts,
                packed_rank,
                lora_a_key,
                lora_b_key,
            });
        }
        Ok(out)
    }
}

/// Explain explicitly why well-known non-LoRA architectural modules are refused by name.
fn forbidden_target_reason(name: &str) -> Option<&'static str> {
    if name == "mlp.gate"
        || name.ends_with(".mlp.gate")
        || name == "gate"
        || name.ends_with(".router")
    {
        return Some("MoE router (`mlp.gate`) is not an admitted LoRA target");
    }
    if name.contains("indexer") {
        return Some("Qwen4 sparse attention indexer is not an admitted LoRA target");
    }
    if name.contains("hyper_connection") {
        return Some(
            "Qwen4 residual stream mixer (`*_hyper_connection`) is not an admitted LoRA target",
        );
    }
    if name.contains("ngram_embedding") || name.contains("ple_") {
        return Some(
            "Qwen4 n-gram lookup table (`ngram_embedding`) is not an admitted LoRA target",
        );
    }
    if name.starts_with("mtp.") || name.contains(".mtp.") || name == "mtp" {
        return Some("MTP head (`mtp.*`) is not an admitted LoRA target");
    }
    if name.starts_with("model.visual") || name.starts_with("visual.") || name.contains(".visual.")
    {
        return Some("vision tower (`model.visual.*`) is not an admitted LoRA target");
    }
    if name.contains("embed_tokens") || name.contains("lm_head") {
        return Some("token embedding / lm_head weights are not admitted LoRA targets");
    }
    None
}

/// Strip an optional valid layer prefix (`[model.[language_model.]]layers.<digits>.`) from a
/// Qwen4 target name, returning the layer-relative module/parameter suffix.
fn strip_optional_layer_prefix(name: &str) -> Option<&str> {
    let rest = name
        .strip_prefix("model.language_model.layers.")
        .or_else(|| name.strip_prefix("model.layers."))
        .or_else(|| name.strip_prefix("layers."))?;
    let (digits, suffix) = rest.split_once('.')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(suffix)
}

fn validate_module_target_name(
    family: TrainingBaseFamily,
    name: &str,
) -> Result<(), TrainingContractError> {
    if let Some(reason) = forbidden_target_reason(name) {
        return Err(TrainingContractError::UnsupportedLoraTarget {
            family,
            target: name.to_string(),
            reason: reason.to_string(),
        });
    }
    match family {
        // Resolve these families against each publisher’s complete module tree.
        TrainingBaseFamily::Glimmer | TrainingBaseFamily::NemoChonkNano => Ok(()),
        TrainingBaseFamily::Qwen38Dense => {
            if QwenLoraProjection::from_target_name(name).is_none() {
                return Err(TrainingContractError::UnsupportedLoraTarget {
                    family,
                    target: name.to_string(),
                    reason: "not in Qwen3.8 dense serving LoRA projection set (`QwenLoraProjection::ALL`)"
                        .to_string(),
                });
            }
            Ok(())
        }
        TrainingBaseFamily::Qwen4Moe => {
            if name.contains("mlp.experts") {
                return Err(TrainingContractError::UnsupportedLoraTarget {
                    family,
                    target: name.to_string(),
                    reason: "Qwen4 fused expert weights must be declared under `target_parameters`, not `target_modules`"
                        .to_string(),
                });
            }
            let suffix = strip_optional_layer_prefix(name).unwrap_or(name);
            let allowed = QwenLoraProjection::QWEN4
                .into_iter()
                .filter(|p| !p.is_expert_parameter())
                .any(|p| p.peft_suffix() == suffix || p.short_name() == name);
            if !allowed {
                return Err(TrainingContractError::UnsupportedLoraTarget {
                    family,
                    target: name.to_string(),
                    reason: "not in Qwen4 serving LoRA module projection set (`QwenLoraProjection::QWEN4`)"
                        .to_string(),
                });
            }
            Ok(())
        }
    }
}

fn validate_qwen4_parameter_target_name(name: &str) -> Result<(), TrainingContractError> {
    let family = TrainingBaseFamily::Qwen4Moe;
    if let Some(reason) = forbidden_target_reason(name) {
        return Err(TrainingContractError::UnsupportedLoraTarget {
            family,
            target: name.to_string(),
            reason: reason.to_string(),
        });
    }
    let suffix = strip_optional_layer_prefix(name).unwrap_or(name);
    let allowed = QwenLoraProjection::QWEN4
        .into_iter()
        .filter(|p| p.is_expert_parameter())
        .any(|p| p.peft_suffix() == suffix);
    if !allowed {
        return Err(TrainingContractError::UnsupportedLoraTarget {
            family,
            target: name.to_string(),
            reason: "Qwen4 `target_parameters` only admits `mlp.experts.gate_up_proj` and `mlp.experts.down_proj` (optionally layer-qualified)"
                .to_string(),
        });
    }
    Ok(())
}

/// AdamW optimizer hyperparameters bound into the job identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizerSpec {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub grad_accum_steps: u32,
}

impl OptimizerSpec {
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!("optimizer.lr ({}) must be finite and > 0", self.lr),
            });
        }
        if !self.beta1.is_finite() || self.beta1 < 0.0 || self.beta1 >= 1.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!("optimizer.beta1 ({}) must be in [0, 1)", self.beta1),
            });
        }
        if !self.beta2.is_finite() || self.beta2 < 0.0 || self.beta2 >= 1.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!("optimizer.beta2 ({}) must be in [0, 1)", self.beta2),
            });
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!("optimizer.eps ({}) must be finite and > 0", self.eps),
            });
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "optimizer.weight_decay ({}) must be finite and >= 0",
                    self.weight_decay
                ),
            });
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "optimizer.max_grad_norm ({}) must be finite and > 0",
                    self.max_grad_norm
                ),
            });
        }
        if self.grad_accum_steps == 0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: "optimizer.grad_accum_steps must be >= 1".to_string(),
            });
        }
        Ok(())
    }
}

/// GRPO objective hyperparameters (required for `Grpo`, forbidden for `SupervisedLora`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrpoSpec {
    pub group_size: usize,
    pub clip_eps_low: f64,
    pub clip_eps_high: f64,
    pub kl_beta: f64,
    pub reward_std_eps: f64,
    #[serde(default)]
    pub allow_budget_exhausted: bool,
}

impl GrpoSpec {
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        if self.group_size < 2 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!("grpo.group_size ({}) must be >= 2", self.group_size),
            });
        }
        if !self.clip_eps_low.is_finite() || self.clip_eps_low <= 0.0 || self.clip_eps_low >= 1.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "grpo.clip_eps_low ({}) must be finite and in (0, 1)",
                    self.clip_eps_low
                ),
            });
        }
        if !self.clip_eps_high.is_finite() || self.clip_eps_high <= 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "grpo.clip_eps_high ({}) must be finite and > 0",
                    self.clip_eps_high
                ),
            });
        }
        if !self.kl_beta.is_finite() || self.kl_beta < 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!("grpo.kl_beta ({}) must be finite and >= 0", self.kl_beta),
            });
        }
        if !self.reward_std_eps.is_finite() || self.reward_std_eps <= 0.0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: format!(
                    "grpo.reward_std_eps ({}) must be finite and > 0",
                    self.reward_std_eps
                ),
            });
        }
        Ok(())
    }
}

/// Complete native LoRA training job specification (`sceneworks.llm_lora_job.v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeTrainingJobSpec {
    pub schema_version: String,
    pub job_id: String,
    pub objective: TrainingObjectiveKind,
    pub base: TrainingBaseSpec,
    pub lora: LoraTrainingSpec,
    pub template: TemplateIdentity,
    pub dataset_digest: String,
    pub interchange_schema_version: String,
    pub producer_revision: String,
    pub optimizer: OptimizerSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grpo: Option<GrpoSpec>,
    pub seed: u64,
    pub max_steps: u32,
    pub max_seq_len: usize,
    pub memory_budget_bytes: u64,
}

/// Canonical validated identity derived from a [`NativeTrainingJobSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeTrainingJobIdentity {
    pub job_id: String,
    pub job_identity_digest: String,
    pub objective: TrainingObjectiveKind,
    pub base: TrainingBaseSpec,
    pub template: TemplateIdentity,
    pub dataset_digest: String,
}

impl NativeTrainingJobSpec {
    /// Fail-closed validation of the entire training job specification.
    pub fn validate(&self) -> Result<(), TrainingContractError> {
        if self.schema_version != NATIVE_TRAINING_JOB_SCHEMA_VERSION {
            return Err(TrainingContractError::SchemaVersionMismatch {
                expected: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
                found: self.schema_version.clone(),
            });
        }
        require_non_empty("job_id", &self.job_id)?;
        self.base.validate()?;
        self.lora.validate(self.base.family)?;
        self.template.validate()?;
        if self.base.family == TrainingBaseFamily::NemoChonkNano {
            super::nemochonk::validate_job(self)?;
        }
        if self.base.family == TrainingBaseFamily::Glimmer {
            self.template.glimmer_date()?;
            if self.max_seq_len > crate::glimmer::MAX_POSITION_EMBEDDINGS {
                return Err(TrainingContractError::InvalidJobSpec {
                    reason: "max_seq_len exceeds Glimmer position limit".into(),
                });
            }
        }
        normalize_sha256_hex("dataset_digest", &self.dataset_digest)?;
        if self.interchange_schema_version != ROLLOUT_INTERCHANGE_SCHEMA_VERSION {
            return Err(TrainingContractError::SchemaVersionMismatch {
                expected: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
                found: self.interchange_schema_version.clone(),
            });
        }
        require_non_empty("producer_revision", &self.producer_revision)?;
        self.optimizer.validate()?;

        match (self.objective, &self.grpo) {
            (TrainingObjectiveKind::Grpo, Some(grpo)) => grpo.validate()?,
            (TrainingObjectiveKind::Grpo, None) => {
                return Err(TrainingContractError::InvalidJobSpec {
                    reason: "GRPO objective requires `grpo` specification".to_string(),
                });
            }
            (TrainingObjectiveKind::SupervisedLora, Some(_)) => {
                return Err(TrainingContractError::InvalidJobSpec {
                    reason: "SupervisedLora objective forbids `grpo` specification".to_string(),
                });
            }
            (TrainingObjectiveKind::SupervisedLora, None) => {}
        }

        if self.max_steps == 0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: "max_steps must be >= 1".to_string(),
            });
        }
        if self.max_seq_len < 2 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: "max_seq_len must be >= 2".to_string(),
            });
        }
        if self.memory_budget_bytes == 0 {
            return Err(TrainingContractError::InvalidJobSpec {
                reason: "memory_budget_bytes must be > 0".to_string(),
            });
        }
        Ok(())
    }

    /// Compute the deterministic `sha256:<hex>` identity digest over the canonicalized job spec
    /// using exact IEEE-754 float bit encodings.
    pub fn identity_digest(&self) -> Result<String, TrainingContractError> {
        self.validate()?;

        #[derive(Serialize)]
        struct CanonicalLora {
            rank: u32,
            alpha_bits: u64,
            use_rslora: bool,
            target_modules: Vec<String>,
            target_parameters: Vec<String>,
            rank_pattern: BTreeMap<String, u32>,
            alpha_pattern_bits: BTreeMap<String, u64>,
            init_seed: u64,
        }

        #[derive(Serialize)]
        struct CanonicalOptimizer {
            lr_bits: u64,
            beta1_bits: u64,
            beta2_bits: u64,
            eps_bits: u64,
            weight_decay_bits: u64,
            max_grad_norm_bits: u64,
            grad_accum_steps: u32,
        }

        #[derive(Serialize)]
        struct CanonicalGrpo {
            group_size: usize,
            clip_eps_low_bits: u64,
            clip_eps_high_bits: u64,
            kl_beta_bits: u64,
            reward_std_eps_bits: u64,
            allow_budget_exhausted: bool,
        }

        #[derive(Serialize)]
        struct CanonicalJob<'a> {
            schema_version: &'a str,
            job_id: &'a str,
            objective: TrainingObjectiveKind,
            base: TrainingBaseSpec,
            lora: CanonicalLora,
            template: TemplateIdentity,
            dataset_digest: String,
            interchange_schema_version: &'a str,
            producer_revision: &'a str,
            optimizer: CanonicalOptimizer,
            grpo: Option<CanonicalGrpo>,
            seed: u64,
            max_steps: u32,
            max_seq_len: usize,
            memory_budget_bytes: u64,
        }

        // v1 hashes lowercase repository IDs. Keep publisher spelling on
        // the wire and in checkpoint state for strict Nano identity checks.
        let mut base = self.base.canonical()?;
        if base.family == TrainingBaseFamily::NemoChonkNano {
            base.repo_id.make_ascii_lowercase();
        }
        let canonical = CanonicalJob {
            schema_version: &self.schema_version,
            job_id: self.job_id.trim(),
            objective: self.objective,
            base,
            lora: CanonicalLora {
                rank: self.lora.rank,
                alpha_bits: canonical_f64_bits(self.lora.alpha),
                use_rslora: self.lora.use_rslora,
                target_modules: self
                    .lora
                    .target_modules
                    .iter()
                    .map(|s| s.trim().to_string())
                    .collect(),
                target_parameters: self
                    .lora
                    .target_parameters
                    .iter()
                    .map(|s| s.trim().to_string())
                    .collect(),
                rank_pattern: self
                    .lora
                    .rank_pattern
                    .iter()
                    .map(|(k, &v)| (k.trim().to_string(), v))
                    .collect(),
                alpha_pattern_bits: self
                    .lora
                    .alpha_pattern
                    .iter()
                    .map(|(k, &v)| (k.trim().to_string(), canonical_f64_bits(v)))
                    .collect(),
                init_seed: self.lora.init_seed,
            },
            template: self.template.canonical()?,
            dataset_digest: normalize_sha256_ref("dataset_digest", &self.dataset_digest)?,
            interchange_schema_version: &self.interchange_schema_version,
            producer_revision: self.producer_revision.trim(),
            optimizer: CanonicalOptimizer {
                lr_bits: canonical_f64_bits(self.optimizer.lr),
                beta1_bits: canonical_f64_bits(self.optimizer.beta1),
                beta2_bits: canonical_f64_bits(self.optimizer.beta2),
                eps_bits: canonical_f64_bits(self.optimizer.eps),
                weight_decay_bits: canonical_f64_bits(self.optimizer.weight_decay),
                max_grad_norm_bits: canonical_f64_bits(self.optimizer.max_grad_norm),
                grad_accum_steps: self.optimizer.grad_accum_steps,
            },
            grpo: self.grpo.as_ref().map(|g| CanonicalGrpo {
                group_size: g.group_size,
                clip_eps_low_bits: canonical_f64_bits(g.clip_eps_low),
                clip_eps_high_bits: canonical_f64_bits(g.clip_eps_high),
                kl_beta_bits: canonical_f64_bits(g.kl_beta),
                reward_std_eps_bits: canonical_f64_bits(g.reward_std_eps),
                allow_budget_exhausted: g.allow_budget_exhausted,
            }),
            seed: self.seed,
            max_steps: self.max_steps,
            max_seq_len: self.max_seq_len,
            memory_budget_bytes: self.memory_budget_bytes,
        };
        canonical_json_sha256_ref("sceneworks.llm_lora_job.v1.identity", &canonical)
    }

    /// Validate this job specification and return its canonical [`NativeTrainingJobIdentity`].
    pub fn validated_identity(&self) -> Result<NativeTrainingJobIdentity, TrainingContractError> {
        let job_identity_digest = self.identity_digest()?;
        Ok(NativeTrainingJobIdentity {
            job_id: self.job_id.trim().to_string(),
            job_identity_digest,
            objective: self.objective,
            base: self.base.canonical()?,
            template: self.template.canonical()?,
            dataset_digest: normalize_sha256_ref("dataset_digest", &self.dataset_digest)?,
        })
    }
}
