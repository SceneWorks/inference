//! Tensor-free PEFT LoRA adapter validation for dense Qwen3.5 / Qwen3.8 and the
//! official Qwen4 MoE and Muse Glimmer 1.5 snapshots.
//!
//! Both backends (`mlx-llm` and `candle-llm`) call this module before any native allocation so
//! invalid PEFT configurations, unsupported tuning flags, base provenance, geometry
//! mismatches, partial layer mappings, unmapped weights, and digest mismatches are rejected
//! identically on host metadata and safetensors headers alone.

pub mod glimmer;
pub(crate) mod peft;
pub(crate) mod qwen4;
use peft::{Family, Geometry, Projection};
#[cfg(feature = "model-inference-proof")]
pub use qwen4::write_qwen4_proof_base;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::request::{LoadSpec, Quantize};

/// Upper bound on an `adapter_model.safetensors` JSON header (64 MiB).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Canonical base model identifier for the pinned official Qwen3.8-27B compatibility fixture.
pub const QWEN38_PI_BASE_MODEL_ID: &str = "Qwen/Qwen3.8-27B";

/// Immutable HuggingFace repository revision for the pinned Qwen3.8-27B dense base.
pub const QWEN38_PI_BASE_REVISION: &str = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0";

/// SHA-256 of `config.json` in the pinned HuggingFace `Qwen/Qwen3.8-27B` snapshot
/// (`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, exact upstream bytes without trailing newline).
pub const QWEN38_PI_BASE_CONFIG_SHA256: &str =
    "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab";

/// Independent Apache-2.0 Pi compatibility adapter repository.
pub const QWEN38_PI_ADAPTER_REPOSITORY: &str = "harness-hub/Qwen3.8-27B-pi-adapted";

/// Immutable HuggingFace revision for the pinned Pi compatibility adapter.
pub const QWEN38_PI_ADAPTER_REVISION: &str = "e2cfb6e6300c344aa9d5dca5201fd0a90ec114d7";

/// SHA-256 of the pinned Pi adapter `adapter_config.json`.
pub const QWEN38_PI_ADAPTER_CONFIG_SHA256: &str =
    "bf046ce17e9cfb0651b1f64f0d1cf9d312c140aaaf03c2e8a3a35e846cd307db";

/// SHA-256 (LFS oid) of the pinned Pi adapter `adapter_model.safetensors`.
pub const QWEN38_PI_ADAPTER_WEIGHTS_SHA256: &str =
    "869b2a089882c0dac4683993f11081bd70edc30b32c64a988c688d6ac26b792a";

const STREAM_HASH_CHUNK_BYTES: usize = 256 * 1024;

/// Backend-neutral reference to an external PEFT LoRA adapter artifact attached at load time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmAdapterSpec {
    /// Local path to a PEFT adapter directory (holding `adapter_config.json` and
    /// `adapter_model.safetensors`) or to an adapter `.safetensors` file with sibling
    /// `adapter_config.json`.
    pub source: String,
    /// Optional expected canonical adapter digest (`sha256:<hex>` or 64-hex) computed over
    /// `(config_sha256, weights_sha256)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<String>,
    /// Optional expected `base_model_name_or_path` declared in `adapter_config.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_base_model: Option<String>,
    /// Optional expected SHA-256 hex digest of the dense base snapshot's `config.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_base_config_sha256: Option<String>,
}

impl LlmAdapterSpec {
    /// Construct an adapter load request from a local directory or `.safetensors` path.
    pub fn from_source(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            expected_digest: None,
            expected_base_model: None,
            expected_base_config_sha256: None,
        }
    }

    /// Require the loaded adapter's canonical `(config_sha256, weights_sha256)` digest to match.
    pub fn with_expected_digest(mut self, digest: impl Into<String>) -> Self {
        self.expected_digest = Some(digest.into());
        self
    }

    /// Require the adapter's `base_model_name_or_path` to match after normalization.
    pub fn with_expected_base_model(mut self, base_model: impl Into<String>) -> Self {
        self.expected_base_model = Some(base_model.into());
        self
    }

    /// Require the base checkpoint's `config.json` SHA-256 digest to match.
    pub fn with_expected_base_config_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.expected_base_config_sha256 = Some(sha256.into());
        self
    }
}

/// Supported floating-point element dtypes for PEFT LoRA adapter matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SafetensorsDType {
    F32,
    BF16,
    F16,
}

impl SafetensorsDType {
    /// Canonical safetensors dtype spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
        }
    }

    /// Bytes occupied per scalar element.
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::BF16 | Self::F16 => 2,
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            other => Err(Error::Unsupported(format!(
                "unsupported safetensors adapter tensor dtype `{other}`; expected F32, BF16, or F16"
            ))),
        }
    }
}

/// Metadata for one tensor parsed from a safetensors header without reading tensor payload bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetensorsTensorMeta {
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

impl SafetensorsTensorMeta {
    /// Byte length of the tensor payload in the safetensors data section.
    pub fn payload_bytes(&self) -> u64 {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }
}

/// Header-only representation of a `.safetensors` file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetensorsHeader {
    pub header_len: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorsTensorMeta>,
}

/// Layer mixer family in a Qwen hybrid text decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenLayerKind {
    LinearAttention,
    FullAttention,
}

/// Linear projections and fused expert parameters eligible for decoder LoRA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenLoraProjection {
    SelfAttnQProj,
    SelfAttnKProj,
    SelfAttnVProj,
    SelfAttnOProj,
    LinearAttnInProjQkv,
    LinearAttnInProjZ,
    LinearAttnInProjA,
    LinearAttnInProjB,
    LinearAttnOutProj,
    MlpGateProj,
    MlpUpProj,
    MlpDownProj,
    MlpSharedExpertGateProj,
    MlpSharedExpertUpProj,
    MlpSharedExpertDownProj,
    MlpExpertsGateUpProj,
    MlpExpertsDownProj,
}

impl QwenLoraProjection {
    /// Canonical list of dense Qwen3.5 / Qwen3.8 projections.
    pub const ALL: [Self; 12] = [
        Self::SelfAttnQProj,
        Self::SelfAttnKProj,
        Self::SelfAttnVProj,
        Self::SelfAttnOProj,
        Self::LinearAttnInProjQkv,
        Self::LinearAttnInProjZ,
        Self::LinearAttnInProjA,
        Self::LinearAttnInProjB,
        Self::LinearAttnOutProj,
        Self::MlpGateProj,
        Self::MlpUpProj,
        Self::MlpDownProj,
    ];

    /// Layer kind restriction (`None` for dense MLP projections present in every decoder layer).
    pub const fn required_layer_kind(self) -> Option<QwenLayerKind> {
        match self {
            Self::SelfAttnQProj
            | Self::SelfAttnKProj
            | Self::SelfAttnVProj
            | Self::SelfAttnOProj => Some(QwenLayerKind::FullAttention),
            Self::LinearAttnInProjQkv
            | Self::LinearAttnInProjZ
            | Self::LinearAttnInProjA
            | Self::LinearAttnInProjB
            | Self::LinearAttnOutProj => Some(QwenLayerKind::LinearAttention),
            Self::MlpGateProj
            | Self::MlpUpProj
            | Self::MlpDownProj
            | Self::MlpSharedExpertGateProj
            | Self::MlpSharedExpertUpProj
            | Self::MlpSharedExpertDownProj
            | Self::MlpExpertsGateUpProj
            | Self::MlpExpertsDownProj => None,
        }
    }

    /// Whether this projection exists on a layer of `kind`.
    pub const fn applies_to(self, kind: QwenLayerKind) -> bool {
        match self.required_layer_kind() {
            Some(QwenLayerKind::FullAttention) => matches!(kind, QwenLayerKind::FullAttention),
            Some(QwenLayerKind::LinearAttention) => matches!(kind, QwenLayerKind::LinearAttention),
            None => true,
        }
    }

    /// Exact layer-relative PEFT module suffix (`self_attn.q_proj`, `linear_attn.in_proj_qkv`, `mlp.gate_proj`, ...).
    pub const fn peft_suffix(self) -> &'static str {
        match self {
            Self::SelfAttnQProj => "self_attn.q_proj",
            Self::SelfAttnKProj => "self_attn.k_proj",
            Self::SelfAttnVProj => "self_attn.v_proj",
            Self::SelfAttnOProj => "self_attn.o_proj",
            Self::LinearAttnInProjQkv => "linear_attn.in_proj_qkv",
            Self::LinearAttnInProjZ => "linear_attn.in_proj_z",
            Self::LinearAttnInProjA => "linear_attn.in_proj_a",
            Self::LinearAttnInProjB => "linear_attn.in_proj_b",
            Self::LinearAttnOutProj => "linear_attn.out_proj",
            Self::MlpGateProj => "mlp.gate_proj",
            Self::MlpUpProj => "mlp.up_proj",
            Self::MlpDownProj => "mlp.down_proj",
            Self::MlpSharedExpertGateProj => "mlp.shared_expert.gate_proj",
            Self::MlpSharedExpertUpProj => "mlp.shared_expert.up_proj",
            Self::MlpSharedExpertDownProj => "mlp.shared_expert.down_proj",
            Self::MlpExpertsGateUpProj => "mlp.experts.gate_up_proj",
            Self::MlpExpertsDownProj => "mlp.experts.down_proj",
        }
    }

    /// Exact short leaf module name used by PEFT `target_modules` (`q_proj`, `in_proj_qkv`, `gate_proj`, ...).
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::SelfAttnQProj => "q_proj",
            Self::SelfAttnKProj => "k_proj",
            Self::SelfAttnVProj => "v_proj",
            Self::SelfAttnOProj => "o_proj",
            Self::LinearAttnInProjQkv => "in_proj_qkv",
            Self::LinearAttnInProjZ => "in_proj_z",
            Self::LinearAttnInProjA => "in_proj_a",
            Self::LinearAttnInProjB => "in_proj_b",
            Self::LinearAttnOutProj => "out_proj",
            Self::MlpGateProj | Self::MlpSharedExpertGateProj => "gate_proj",
            Self::MlpUpProj | Self::MlpSharedExpertUpProj => "up_proj",
            Self::MlpDownProj | Self::MlpSharedExpertDownProj | Self::MlpExpertsDownProj => {
                "down_proj"
            }
            Self::MlpExpertsGateUpProj => "gate_up_proj",
        }
    }

    /// Resolve a PEFT `target_modules` entry (short leaf name or layer-relative suffix).
    pub fn from_target_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        Self::ALL
            .into_iter()
            .find(|proj| proj.short_name() == trimmed || proj.peft_suffix() == trimmed)
    }

    /// Resolve a layer-relative module suffix (such as `self_attn.q_proj`) strictly.
    pub fn from_peft_suffix(suffix: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|proj| proj.peft_suffix() == suffix)
    }

    /// Exact `(out_features, in_features)` matrix dimensions in `geometry`.
    pub fn projection_shape(self, geometry: &QwenAdapterGeometry) -> Result<(usize, usize)> {
        let hidden = geometry.hidden_size;
        let inter = geometry.intermediate_size;
        let attn_out = geometry
            .num_attention_heads
            .checked_mul(geometry.head_dim)
            .ok_or_else(|| {
                Error::Load("qwen adapter geometry overflow on num_attention_heads".into())
            })?;
        let q_out = if geometry.attn_output_gate {
            attn_out
                .checked_mul(2)
                .ok_or_else(|| Error::Load("qwen adapter geometry overflow on q_proj".into()))?
        } else {
            attn_out
        };
        let kv_out = geometry
            .num_key_value_heads
            .checked_mul(geometry.head_dim)
            .ok_or_else(|| Error::Load("qwen adapter geometry overflow on kv_proj".into()))?;
        let key_dim = geometry
            .linear_num_key_heads
            .checked_mul(geometry.linear_key_head_dim)
            .ok_or_else(|| Error::Load("qwen adapter geometry overflow on key_dim".into()))?;
        let value_dim = geometry
            .linear_num_value_heads
            .checked_mul(geometry.linear_value_head_dim)
            .ok_or_else(|| Error::Load("qwen adapter geometry overflow on value_dim".into()))?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|k2| k2.checked_add(value_dim))
            .ok_or_else(|| Error::Load("qwen adapter geometry overflow on conv_dim".into()))?;

        Ok(match self {
            Self::SelfAttnQProj => (q_out, hidden),
            Self::SelfAttnKProj | Self::SelfAttnVProj => (kv_out, hidden),
            Self::SelfAttnOProj => (hidden, attn_out),
            Self::LinearAttnInProjQkv => (conv_dim, hidden),
            Self::LinearAttnInProjZ => (value_dim, hidden),
            Self::LinearAttnInProjA | Self::LinearAttnInProjB => {
                (geometry.linear_num_value_heads, hidden)
            }
            Self::LinearAttnOutProj => (hidden, value_dim),
            Self::MlpGateProj
            | Self::MlpUpProj
            | Self::MlpSharedExpertGateProj
            | Self::MlpSharedExpertUpProj => (inter, hidden),
            Self::MlpDownProj | Self::MlpSharedExpertDownProj => (hidden, inter),
            Self::MlpExpertsDownProj => (hidden, geometry.moe_intermediate_size),
            Self::MlpExpertsGateUpProj => (
                geometry
                    .moe_intermediate_size
                    .checked_mul(2)
                    .ok_or_else(|| Error::Load("Qwen4 gate_up_proj width overflow".into()))?,
                hidden,
            ),
        })
    }
}

/// Decoder adapter geometry parsed from a Qwen base snapshot `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QwenAdapterGeometry {
    pub model_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_name_or_path: Option<String>,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    /// Dense MLP or shared expert intermediate width.
    pub intermediate_size: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub num_experts: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub moe_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub layer_types: Vec<QwenLayerKind>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl QwenAdapterGeometry {
    /// Parse and validate a Qwen decoder `config.json` string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(raw)
            .map_err(|e| Error::Load(format!("base config.json is not valid JSON: {e}")))?;
        Self::from_json_value(&value)
    }

    /// Stream-hash and parse a supported Qwen base `config.json`, returning `(geometry, sha256_hex)`.
    pub fn from_config_path(path: &Path) -> Result<(Self, String)> {
        if !path.is_file() {
            return Err(Error::Load(format!(
                "base config.json does not exist at `{}`",
                path.display()
            )));
        }
        let sha256 = stream_sha256_hex(path)?;
        let raw = std::fs::read_to_string(path).map_err(|e| {
            Error::Load(format!(
                "failed to read base config `{}`: {e}",
                path.display()
            ))
        })?;
        let geometry = Self::from_json_str(&raw)?;
        Ok((geometry, sha256))
    }

    /// Parse and validate a dense Qwen3.5/Qwen3.8 `config.json` value (supports both VLM-wrapped
    /// `Qwen3_5ForConditionalGeneration` with nested `text_config` and flat `qwen3_5_text` configs).
    pub fn from_json_value(root: &Value) -> Result<Self> {
        let root_obj = root
            .as_object()
            .ok_or_else(|| Error::Load("base config.json root must be a JSON object".into()))?;
        let root_model_type = root_obj
            .get("model_type")
            .and_then(Value::as_str)
            .map(str::trim);
        if root_model_type == Some("prism_hadamard_qwen35") {
            return Err(Error::Unsupported(
                "LoRA adapter requires an unquantized dense Qwen3.8/Qwen3.5 base; Prism/packed checkpoints are unsupported".into(),
            ));
        }

        let text = match root_obj.get("text_config") {
            Some(Value::Object(nested)) => nested,
            Some(Value::Null) | None => root_obj,
            Some(_) => {
                return Err(Error::Load(
                    "base config.json `text_config` must be a JSON object".into(),
                ))
            }
        };

        let is_qwen4 = root_model_type == Some("qwen4_moe")
            && text.get("model_type").and_then(Value::as_str) == Some("qwen4_moe_text");
        if is_qwen4 {
            crate::qwen4::Qwen4Moe::from_config(root).map_err(Error::Load)?;
        }
        for (scope, obj) in [("config.json", root_obj), ("text_config", text)] {
            for quant_key in [
                "quantization_config",
                "quantization",
                "compression_config",
                "quant_method",
            ] {
                if !is_qwen4 && obj.get(quant_key).is_some_and(|v| !v.is_null()) {
                    return Err(Error::Unsupported(format!(
                        "LoRA adapter requires a dense unquantized base checkpoint, but `{scope}.{quant_key}` is set"
                    )));
                }
            }
        }

        let effective_model_type = text
            .get("model_type")
            .and_then(Value::as_str)
            .or(root_model_type)
            .map(str::trim)
            .unwrap_or("");
        if !is_qwen4
            && (effective_model_type == "qwen3_5_moe"
                || text.get("num_experts").is_some_and(|v| !v.is_null()))
        {
            return Err(Error::Unsupported(
                "LoRA adapter contract supports dense Qwen3.5/Qwen3.8 decoders only; sparse MoE bases are unsupported".into(),
            ));
        }

        let arch_matches = root_obj
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|arches| {
                arches.iter().any(|v| {
                    matches!(
                        v.as_str(),
                        Some("Qwen3_5ForConditionalGeneration" | "Qwen3_5ForCausalLM")
                    )
                })
            });
        let model_type_matches = matches!(effective_model_type, "qwen3_5_text" | "qwen3_5");
        if !is_qwen4
            && (!model_type_matches || (root_obj.get("architectures").is_some() && !arch_matches))
        {
            return Err(Error::Load(format!(
                "base config.json is not a dense Qwen3.5/Qwen3.8 checkpoint (model_type=`{effective_model_type}`)"
            )));
        }

        let req_usize = |key: &str| -> Result<usize> {
            let val = text.get(key).and_then(Value::as_u64).ok_or_else(|| {
                Error::Load(format!("base config.json missing positive integer `{key}`"))
            })?;
            let val = usize::try_from(val)
                .map_err(|_| Error::Load(format!("base config.json `{key}` overflows usize")))?;
            if val == 0 {
                return Err(Error::Load(format!(
                    "base config.json `{key}` must be strictly positive"
                )));
            }
            Ok(val)
        };
        let opt_usize = |key: &str| -> Result<Option<usize>> {
            match text.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => {
                    let raw = v.as_u64().ok_or_else(|| {
                        Error::Load(format!(
                            "base config.json `{key}` must be a positive integer"
                        ))
                    })?;
                    let val = usize::try_from(raw).map_err(|_| {
                        Error::Load(format!("base config.json `{key}` overflows usize"))
                    })?;
                    if val == 0 {
                        return Err(Error::Load(format!(
                            "base config.json `{key}` must be strictly positive"
                        )));
                    }
                    Ok(Some(val))
                }
            }
        };

        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let hidden_size = req_usize("hidden_size")?;
        let (intermediate_size, num_experts, moe_intermediate_size) = if is_qwen4 {
            (
                req_usize("shared_expert_intermediate_size")?,
                req_usize("num_experts")?,
                req_usize("moe_intermediate_size")?,
            )
        } else {
            (req_usize("intermediate_size")?, 0, 0)
        };
        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = opt_usize("num_key_value_heads")?.unwrap_or(num_attention_heads);
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(Error::Load(format!(
                "base config.json num_attention_heads ({num_attention_heads}) is not divisible by num_key_value_heads ({num_key_value_heads})"
            )));
        }
        let head_dim = opt_usize("head_dim")?.unwrap_or(hidden_size / num_attention_heads);
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(Error::Load(format!(
                "base config.json head_dim ({head_dim}) must be a positive even integer"
            )));
        }

        let linear_num_key_heads = req_usize("linear_num_key_heads")?;
        let linear_num_value_heads = req_usize("linear_num_value_heads")?;
        if !linear_num_value_heads.is_multiple_of(linear_num_key_heads) {
            return Err(Error::Load(format!(
                "base config.json linear_num_value_heads ({linear_num_value_heads}) is not divisible by linear_num_key_heads ({linear_num_key_heads})"
            )));
        }
        let linear_key_head_dim = req_usize("linear_key_head_dim")?;
        let linear_value_head_dim = req_usize("linear_value_head_dim")?;
        let linear_conv_kernel_dim = opt_usize("linear_conv_kernel_dim")?.unwrap_or(4);
        let vocab_size = req_usize("vocab_size")?;

        let attn_output_gate = match text.get("attn_output_gate") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => {
                return Err(Error::Load(
                    "base config.json `attn_output_gate` must be boolean".into(),
                ))
            }
        };

        let full_attention_interval = opt_usize("full_attention_interval")?.unwrap_or(4);
        let layer_types = match text.get("layer_types") {
            None | Some(Value::Null) => (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(full_attention_interval) {
                        QwenLayerKind::FullAttention
                    } else {
                        QwenLayerKind::LinearAttention
                    }
                })
                .collect(),
            Some(Value::Array(items)) => {
                if items.len() != num_hidden_layers {
                    return Err(Error::Load(format!(
                        "base config.json `layer_types` length {} does not match `num_hidden_layers` {}",
                        items.len(),
                        num_hidden_layers
                    )));
                }
                items
                    .iter()
                    .enumerate()
                    .map(|(i, v)| match v.as_str() {
                        Some("linear_attention") => Ok(QwenLayerKind::LinearAttention),
                        Some("full_attention") => Ok(QwenLayerKind::FullAttention),
                        Some(other) => Err(Error::Load(format!(
                            "base config.json `layer_types[{i}]` has unsupported value `{other}`"
                        ))),
                        None => Err(Error::Load(format!(
                            "base config.json `layer_types[{i}]` must be a string"
                        ))),
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Some(_) => {
                return Err(Error::Load(
                    "base config.json `layer_types` must be an array of layer type names".into(),
                ))
            }
        };

        let opt_f64 = |obj: &serde_json::Map<String, Value>, key: &str| -> Result<Option<f64>> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => {
                    let num = v.as_f64().ok_or_else(|| {
                        Error::Load(format!("base config.json `{key}` must be a number"))
                    })?;
                    if !num.is_finite() || num <= 0.0 {
                        return Err(Error::Load(format!(
                            "base config.json `{key}` must be finite and positive"
                        )));
                    }
                    Ok(Some(num))
                }
            }
        };
        let rope_params = text.get("rope_parameters").and_then(Value::as_object);
        let rope_f64 = |key: &str| -> Result<Option<f64>> {
            if let Some(rp) = rope_params {
                if let Some(val) = opt_f64(rp, key)? {
                    return Ok(Some(val));
                }
            }
            opt_f64(text, key)
        };

        let rms_norm_eps = opt_f64(text, "rms_norm_eps")?.unwrap_or(1e-6);
        let rope_theta = rope_f64("rope_theta")?.unwrap_or(10_000_000.0);
        let partial_rotary_factor = rope_f64("partial_rotary_factor")?.unwrap_or(0.25);
        if partial_rotary_factor > 1.0 {
            return Err(Error::Load(format!(
                "base config.json `partial_rotary_factor` ({partial_rotary_factor}) must be in (0, 1]"
            )));
        }

        let base_name_or_path = text
            .get("_name_or_path")
            .and_then(Value::as_str)
            .or_else(|| root_obj.get("_name_or_path").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        Ok(Self {
            model_type: effective_model_type.to_string(),
            base_name_or_path,
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            num_experts,
            moe_intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            partial_rotary_factor,
            layer_types,
        })
    }

    /// Effective rotated dimensions under partial RoPE (`(head_dim * partial_rotary_factor).round() & !1`).
    pub fn rotary_dim(&self) -> usize {
        let rd = (self.head_dim as f64 * self.partial_rotary_factor).round() as usize;
        rd & !1usize
    }
}

/// Parsed and strictly validated HuggingFace PEFT `adapter_config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeftLoraConfig {
    pub peft_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_type: Option<String>,
    pub base_model_name_or_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub r: u32,
    pub lora_alpha: f64,
    pub use_rslora: bool,
    pub bias: String,
    pub target_modules: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_parameters: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_module_regex: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rank_pattern: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub alpha_pattern: BTreeMap<String, f64>,
    // Preserve PEFT first-match order for Qwen4 and Glimmer without changing the dense wire representation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rank_pattern_order: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    alpha_pattern_order: Vec<String>,
}

impl PeftLoraConfig {
    /// Parse and validate `adapter_config.json` from string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        Self::parse_raw(raw, None)
    }

    fn parse_raw(raw: &str, family: Option<Family>) -> Result<Self> {
        let value: Value = serde_json::from_str(raw)
            .map_err(|e| Error::Load(format!("adapter_config.json is not valid JSON: {e}")))?;
        if family == Some(Family::Glimmer) || glimmer::origin(&value).is_some() {
            peft::check_unique(raw)?;
        }
        Self::parse(&value, family)
    }

    /// Hash and validate the same bytes of an `adapter_config.json` file, returning `(config, sha256_hex)`.
    pub fn from_config_path(path: &Path) -> Result<(Self, String)> {
        Self::read_config(path, None)
    }

    fn read_config(path: &Path, family: Option<Family>) -> Result<(Self, String)> {
        if !path.is_file() {
            return Err(Error::Load(format!(
                "adapter_config.json does not exist at `{}`",
                path.display()
            )));
        }
        let raw = std::fs::read_to_string(path).map_err(|e| {
            Error::Load(format!(
                "failed to read adapter_config.json `{}`: {e}",
                path.display()
            ))
        })?;
        let sha256 = format!("{:x}", Sha256::digest(raw.as_bytes()));
        let cfg = Self::parse_raw(&raw, family)?;
        Ok((cfg, sha256))
    }

    /// Default scaling factor applied to `(lora_B @ lora_A)`: `lora_alpha / r` (or
    /// `lora_alpha / sqrt(r)` when `use_rslora == true`).
    pub fn default_scale(&self) -> f64 {
        lora_scale(self.lora_alpha, self.r, self.use_rslora)
    }

    /// Parse and fail-closed validate all supported vs unsupported PEFT fields.
    pub fn from_json_value(root: &Value) -> Result<Self> {
        Self::parse(root, None)
    }

    /// Resolve `(rank, lora_alpha)` for every `(layer, projection)` in `declared_targets` using the
    /// exact serving / PEFT 0.22 pattern-matching rules (Qwen4 and Glimmer regex + first-match order; Qwen3.8
    /// longest-match + ambiguity refusal) and reject empty target sets or any unmatched
    /// `rank_pattern` or `alpha_pattern` keys.
    pub(crate) fn resolve_rank_and_alpha_for_targets<P: Projection>(
        &self,
        use_regex: bool,
        declared_targets: &BTreeSet<(usize, P)>,
    ) -> Result<BTreeMap<(usize, P), (u32, f64)>> {
        self.resolve_overrides(use_regex, declared_targets, |layer, proj| {
            Ok(peft::module_path(layer, proj.peft_suffix()))
        })
    }

    // Serving matches the exact path from the tensor pair, including legacy
    // Qwen aliases. Training/export use the canonical unwrapped module path.
    fn resolve_overrides<P: Projection>(
        &self,
        use_regex: bool,
        declared_targets: &BTreeSet<(usize, P)>,
        module_path: impl Fn(usize, P) -> Result<String>,
    ) -> Result<BTreeMap<(usize, P), (u32, f64)>> {
        if declared_targets.is_empty() {
            return Err(Error::Load(
                "adapter resolved zero target projections across base decoder layers".into(),
            ));
        }
        let rank_rules = if use_regex {
            peft::patterns(&self.rank_pattern_order)?
        } else {
            Vec::new()
        };
        let alpha_rules = if use_regex {
            peft::patterns(&self.alpha_pattern_order)?
        } else {
            Vec::new()
        };
        let mut matched_rank_patterns = BTreeSet::new();
        let mut matched_alpha_patterns = BTreeSet::new();
        let mut out = BTreeMap::new();

        for &(layer, proj) in declared_targets {
            let full_module = module_path(layer, proj)?;
            let rank = if use_regex {
                peft::pattern_override(
                    &rank_rules,
                    &self.rank_pattern,
                    &full_module,
                    &mut matched_rank_patterns,
                )
            } else {
                Self::resolve_pattern_override(
                    &self.rank_pattern,
                    "rank_pattern",
                    &full_module,
                    layer,
                    proj,
                    &mut matched_rank_patterns,
                )?
            }
            .unwrap_or(self.r);

            let alpha = if use_regex {
                peft::pattern_override(
                    &alpha_rules,
                    &self.alpha_pattern,
                    &full_module,
                    &mut matched_alpha_patterns,
                )
            } else {
                Self::resolve_pattern_override(
                    &self.alpha_pattern,
                    "alpha_pattern",
                    &full_module,
                    layer,
                    proj,
                    &mut matched_alpha_patterns,
                )?
            }
            .unwrap_or(self.lora_alpha);

            out.insert((layer, proj), (rank, alpha));
        }

        for key in self.rank_pattern.keys() {
            if !matched_rank_patterns.contains(key) {
                return Err(Error::Load(format!(
                    "adapter_config.json `rank_pattern` key `{key}` matched no resolved projection"
                )));
            }
        }
        for key in self.alpha_pattern.keys() {
            if !matched_alpha_patterns.contains(key) {
                return Err(Error::Load(format!(
                    "adapter_config.json `alpha_pattern` key `{key}` matched no resolved projection"
                )));
            }
        }
        Ok(out)
    }

    pub(crate) fn parse(root: &Value, family: Option<Family>) -> Result<Self> {
        let obj = root
            .as_object()
            .ok_or_else(|| Error::Load("adapter_config.json must be a JSON object".into()))?;

        let peft_type = obj
            .get("peft_type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Error::Load("adapter_config.json missing string `peft_type`".into()))?;
        if peft_type != "LORA" {
            return Err(Error::Unsupported(format!(
                "unsupported `peft_type` `{peft_type}`; only `LORA` is supported"
            )));
        }

        let task_type = match obj.get("task_type") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let t = s.trim();
                if t != "CAUSAL_LM" {
                    return Err(Error::Unsupported(format!(
                        "unsupported PEFT `task_type` `{t}`; only `CAUSAL_LM` or null is supported"
                    )));
                }
                Some(t.to_string())
            }
            Some(_) => {
                return Err(Error::Load(
                    "adapter_config.json `task_type` must be a string or null".into(),
                ))
            }
        };

        let base_model_name_or_path = obj
            .get("base_model_name_or_path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::Load(
                    "adapter_config.json missing non-empty `base_model_name_or_path`".into(),
                )
            })?
            .to_string();

        let r_u64 = obj.get("r").and_then(Value::as_u64).ok_or_else(|| {
            Error::Load("adapter_config.json missing positive integer `r`".into())
        })?;
        let r = u32::try_from(r_u64)
            .map_err(|_| Error::Load("adapter_config.json `r` exceeds u32::MAX".into()))?;
        if r == 0 {
            return Err(Error::Load(
                "adapter_config.json LoRA rank `r` must be >= 1".into(),
            ));
        }

        let lora_alpha = obj
            .get("lora_alpha")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                Error::Load("adapter_config.json missing numeric `lora_alpha`".into())
            })?;
        if !lora_alpha.is_finite() || lora_alpha <= 0.0 {
            return Err(Error::Load(format!(
                "adapter_config.json `lora_alpha` ({lora_alpha}) must be finite and > 0"
            )));
        }

        let check_bool = |key: &str, allow_true: bool| -> Result<bool> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(false),
                Some(Value::Bool(flag)) => {
                    if *flag && !allow_true {
                        return Err(Error::Unsupported(format!(
                            "unsupported PEFT adapter flag `{key}=true`"
                        )));
                    }
                    Ok(*flag)
                }
                Some(_) => Err(Error::Load(format!(
                    "adapter_config.json `{key}` must be boolean or null"
                ))),
            }
        };

        let use_rslora = check_bool("use_rslora", true)?;
        let _ = check_bool("use_dora", false)?;
        let _ = check_bool("use_qalora", false)?;
        let _ = check_bool("fan_in_fan_out", false)?;
        let _ = check_bool("lora_bias", false)?;
        let _ = check_bool("use_bdlora", false)?;
        let _ = check_bool("ensure_weight_tying", false)?;

        let bias = match obj.get("bias") {
            None | Some(Value::Null) => "none".to_string(),
            Some(Value::String(s)) => {
                let b = s.trim();
                if b != "none" {
                    return Err(Error::Unsupported(format!(
                        "unsupported PEFT `bias` `{b}`; only `none` is supported"
                    )));
                }
                b.to_string()
            }
            Some(_) => {
                return Err(Error::Load(
                    "adapter_config.json `bias` must be a string or null".into(),
                ))
            }
        };

        let reject_non_empty_list_or_value = |key: &str, allow_empty_array: bool| -> Result<()> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(()),
                Some(Value::Array(items)) if allow_empty_array && items.is_empty() => Ok(()),
                Some(_) => Err(Error::Unsupported(format!(
                    "unsupported PEFT adapter field `{key}` must be null{}",
                    if allow_empty_array { " or empty" } else { "" }
                ))),
            }
        };

        reject_non_empty_list_or_value("modules_to_save", true)?;
        reject_non_empty_list_or_value("exclude_modules", true)?;
        let origin = glimmer::origin(root);
        let family = family.unwrap_or_else(|| {
            if origin.is_some() {
                Family::Glimmer
            } else {
                Family::qwen(base_model_name_or_path == qwen4::BASE_MODEL)
            }
        });
        let revision = if family == Family::Glimmer {
            Some(glimmer::validate_config(root)?.revision().to_owned())
        } else {
            if origin.is_some() {
                return Err(Error::Load(
                    "Glimmer adapter requires a Glimmer base".into(),
                ));
            }
            None
        };
        let is_qwen4 = family == Family::Qwen4;
        let target_parameters = if is_qwen4 {
            peft::target_names(obj.get("target_parameters"), "target_parameters")?
        } else {
            reject_non_empty_list_or_value("target_parameters", true)?;
            Vec::new()
        };
        if is_qwen4 && base_model_name_or_path == qwen4::BASE_MODEL {
            if let Some(revision) = obj.get("revision").filter(|v| !v.is_null()) {
                if revision.as_str() != Some(qwen4::BASE_REVISION) {
                    return Err(Error::Load(format!(
                        "adapter base revision {revision} differs from {}",
                        qwen4::BASE_REVISION
                    )));
                }
            }
        }
        reject_non_empty_list_or_value("trainable_token_indices", true)?;
        reject_non_empty_list_or_value("layers_to_transform", false)?;
        reject_non_empty_list_or_value("layers_pattern", false)?;
        reject_non_empty_list_or_value("layer_replication", false)?;
        reject_non_empty_list_or_value("alora_invocation_tokens", false)?;

        for cfg_key in [
            "arrow_config",
            "corda_config",
            "eva_config",
            "kasa_config",
            "lora_ga_config",
            "monteclora_config",
            "velora_config",
            "megatron_config",
        ] {
            if obj.get(cfg_key).is_some_and(|v| !v.is_null()) {
                return Err(Error::Unsupported(format!(
                    "unsupported PEFT variant configuration `{cfg_key}`"
                )));
            }
        }

        match obj.get("loftq_config") {
            None | Some(Value::Null) => {}
            Some(Value::Object(map)) if map.is_empty() => {}
            Some(_) => {
                return Err(Error::Unsupported(
                    "unsupported PEFT `loftq_config` (LoftQ re-quantization is unsupported)".into(),
                ))
            }
        }

        // Reject initialization methods that alter base weights (e.g. PiSSA, OLoRA) or otherwise
        // rely on unsupported initialization metadata.
        match obj.get("init_lora_weights") {
            None | Some(Value::Null) | Some(Value::Bool(_)) => {}
            Some(Value::String(s)) => {
                let normalized = s.trim().to_ascii_lowercase();
                if !matches!(normalized.as_str(), "gaussian" | "orthogonal") {
                    return Err(Error::Unsupported(format!(
                        "unsupported PEFT `init_lora_weights` `{}` (only boolean, null, `gaussian`, and `orthogonal` are supported; base-modifying initializers like PiSSA/OLoRA are unsupported)",
                        s.trim()
                    )));
                }
            }
            Some(other) => {
                return Err(Error::Unsupported(format!(
                    "unsupported PEFT `init_lora_weights` value `{other}`; expected boolean, null, `gaussian`, or `orthogonal`"
                )))
            }
        }

        // Fail closed on any future/unknown `use_* = true` or non-empty `*_config` structural flag.
        const KNOWN_ALLOWED_CONFIG_KEYS: &[&str] = &["runtime_config", "loftq_config"];
        for (key, value) in obj {
            if key.starts_with("use_") && key != "use_rslora" && value == &Value::Bool(true) {
                return Err(Error::Unsupported(format!(
                    "unsupported PEFT adapter flag `{key}=true`"
                )));
            }
            if key.ends_with("_config")
                && !KNOWN_ALLOWED_CONFIG_KEYS.contains(&key.as_str())
                && !value.is_null()
                && !matches!(value, Value::Object(m) if m.is_empty())
            {
                return Err(Error::Unsupported(format!(
                    "unsupported PEFT variant configuration `{key}`"
                )));
            }
        }

        let mut target_module_regex = None;
        let target_modules = match obj.get("target_modules") {
            Some(Value::String(pattern)) if family.regex() => {
                target_module_regex = Some(pattern.clone());
                Vec::new()
            }
            value if family.regex() => {
                let names = peft::target_names(value, "target_modules")?;
                if names.is_empty() && target_parameters.is_empty() {
                    return Err(Error::Load("adapter_config.json declares no target_modules or target_parameters".into()));
                }
                names
            }
            Some(Value::Array(items)) if !items.is_empty() => {
                let mut seen = BTreeSet::new();
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            Error::Load(
                                "adapter_config.json `target_modules` entries must be non-empty strings"
                                    .into(),
                            )
                        })?;
                    let proj = QwenLoraProjection::from_target_name(s).ok_or_else(|| {
                        Error::Unsupported(format!(
                            "unsupported target module `{s}` in `adapter_config.json`; only dense Qwen3.5/Qwen3.8 decoder linear projections are supported"
                        ))
                    })?;
                    let canonical = proj.short_name().to_string();
                    if seen.insert(canonical.clone()) {
                        out.push(canonical);
                    }
                }
                out
            }
            Some(Value::Array(_)) | None | Some(Value::Null) => {
                return Err(Error::Load(
                    "adapter_config.json `target_modules` must be a non-empty array".into(),
                ))
            }
            Some(other) => {
                return Err(Error::Unsupported(format!(
                    "unsupported `target_modules` value `{other}`; expected explicit array of decoder linear projections"
                )))
            }
        };

        let rank_pattern = match obj.get("rank_pattern") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(Value::Object(map)) => {
                let mut parsed = BTreeMap::new();
                for (k, v) in map {
                    let key = k.trim();
                    if key.is_empty() {
                        return Err(Error::Load(
                            "adapter_config.json `rank_pattern` contains an empty key".into(),
                        ));
                    }
                    let rank_u64 = v.as_u64().ok_or_else(|| {
                        Error::Load(format!(
                            "adapter_config.json `rank_pattern[{key}]` must be a positive integer"
                        ))
                    })?;
                    let rank = u32::try_from(rank_u64).map_err(|_| {
                        Error::Load(format!(
                            "adapter_config.json `rank_pattern[{key}]` exceeds u32::MAX"
                        ))
                    })?;
                    if rank == 0 {
                        return Err(Error::Load(format!(
                            "adapter_config.json `rank_pattern[{key}]` must be >= 1"
                        )));
                    }
                    parsed.insert(key.to_string(), rank);
                }
                parsed
            }
            Some(_) => {
                return Err(Error::Load(
                    "adapter_config.json `rank_pattern` must be an object or null".into(),
                ))
            }
        };

        let alpha_pattern = match obj.get("alpha_pattern") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(Value::Object(map)) => {
                let mut parsed = BTreeMap::new();
                for (k, v) in map {
                    let key = k.trim();
                    if key.is_empty() {
                        return Err(Error::Load(
                            "adapter_config.json `alpha_pattern` contains an empty key".into(),
                        ));
                    }
                    let alpha = v.as_f64().ok_or_else(|| {
                        Error::Load(format!(
                            "adapter_config.json `alpha_pattern[{key}]` must be a number"
                        ))
                    })?;
                    if !alpha.is_finite() || alpha <= 0.0 {
                        return Err(Error::Load(format!(
                            "adapter_config.json `alpha_pattern[{key}]` ({alpha}) must be finite and > 0"
                        )));
                    }
                    parsed.insert(key.to_string(), alpha);
                }
                parsed
            }
            Some(_) => {
                return Err(Error::Load(
                    "adapter_config.json `alpha_pattern` must be an object or null".into(),
                ))
            }
        };

        let pattern_order = |field: &str| -> Vec<String> {
            if family.regex() {
                obj.get(field)
                    .and_then(Value::as_object)
                    .into_iter()
                    .flat_map(|m| m.keys().cloned())
                    .collect()
            } else {
                Vec::new()
            }
        };
        let cfg = Self {
            rank_pattern_order: pattern_order("rank_pattern"),
            alpha_pattern_order: pattern_order("alpha_pattern"),
            peft_type: peft_type.to_string(),
            task_type,
            base_model_name_or_path,
            revision,
            r,
            lora_alpha,
            use_rslora,
            bias,
            target_modules,
            target_parameters,
            target_module_regex,
            rank_pattern,
            alpha_pattern,
        };
        if family == Family::Glimmer && root["init_lora_weights"] == "orthogonal" {
            glimmer::validate_orthogonal_ranks(&cfg)?;
        }
        Ok(cfg)
    }

    fn resolve_pattern_override<T: Copy, P: Projection>(
        pattern: &BTreeMap<String, T>,
        pattern_name: &str,
        full_module: &str,
        layer: usize,
        proj: P,
        matched_keys: &mut BTreeSet<String>,
    ) -> Result<Option<T>> {
        if pattern.is_empty() {
            return Ok(None);
        }
        let layer_suffix = format!("layers.{layer}.{}", proj.peft_suffix());
        let suffix = proj.peft_suffix();
        let short = proj.short_name();
        let mut matches: Vec<(&str, usize, T)> = Vec::new();
        for (pat, &val) in pattern {
            let matches_candidate = full_module == pat
                || layer_suffix == *pat
                || suffix == pat
                || short == pat
                || full_module
                    .strip_suffix(pat.as_str())
                    .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('.'));
            if matches_candidate {
                matches.push((pat.as_str(), pat.len(), val));
            }
        }
        if matches.is_empty() {
            return Ok(None);
        }
        matches.sort_by_key(|(_, len, _)| std::cmp::Reverse(*len));
        let top_len = matches[0].1;
        let top: Vec<(&str, T)> = matches
            .iter()
            .take_while(|(_, len, _)| *len == top_len)
            .map(|(pat, _, v)| (*pat, *v))
            .collect();
        if top.len() > 1 {
            return Err(Error::Load(format!(
                "ambiguous `{pattern_name}` match for `{full_module}`: {} vs {}",
                top[0].0, top[1].0
            )));
        }
        matched_keys.insert(top[0].0.to_string());
        Ok(Some(top[0].1))
    }
}

/// Compute LoRA scaling factor from `(lora_alpha, rank, use_rslora)`.
pub fn lora_scale(lora_alpha: f64, rank: u32, use_rslora: bool) -> f64 {
    if use_rslora {
        lora_alpha / (rank as f64).sqrt()
    } else {
        lora_alpha / (rank as f64)
    }
}

/// Canonical PEFT adapter digest binding `adapter_config.json` and `adapter_model.safetensors`.
pub fn canonical_adapter_digest(config_sha256: &str, weights_sha256: &str) -> Result<String> {
    let cfg = normalize_sha256_hex(config_sha256, "adapter config sha256")?;
    let wts = normalize_sha256_hex(weights_sha256, "adapter weights sha256")?;
    let mut hasher = Sha256::new();
    hasher.update(format!(
        "adapter_config.json={cfg}\nadapter_model.safetensors={wts}\n"
    ));
    let digest = format!("{:x}", hasher.finalize());
    Ok(format!("sha256:{digest}"))
}

/// Normalize a HuggingFace repo id or model identifier for base-model comparison.
pub fn normalize_model_id(name: &str) -> String {
    name.trim().trim_end_matches('/').to_ascii_lowercase()
}

/// One validated, layer-resolved PEFT LoRA `(lora_A, lora_B)` pair ready for backend loading.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResolvedLoraProjection<P = QwenLoraProjection> {
    pub layer: usize,
    pub projection: P,
    pub lora_a_key: String,
    pub lora_b_key: String,
    pub dtype: SafetensorsDType,
    pub rank: u32,
    pub lora_alpha: f64,
    pub scale: f64,
    pub in_features: usize,
    pub out_features: usize,
}

impl<P: PartialEq> PartialEq for ResolvedLoraProjection<P> {
    fn eq(&self, other: &Self) -> bool {
        self.layer == other.layer
            && self.projection == other.projection
            && self.lora_a_key == other.lora_a_key
            && self.lora_b_key == other.lora_b_key
            && self.dtype == other.dtype
            && self.rank == other.rank
            && self.lora_alpha.to_bits() == other.lora_alpha.to_bits()
            && self.scale.to_bits() == other.scale.to_bits()
            && self.in_features == other.in_features
            && self.out_features == other.out_features
    }
}

impl<P: Eq> Eq for ResolvedLoraProjection<P> {}

/// Immutable identity and provenance metadata recorded for a validated PEFT LoRA adapter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterIdentity {
    pub adapter_digest: String,
    pub config_sha256: String,
    pub weights_sha256: String,
    pub base_config_sha256: String,
    pub base_model_name_or_path: String,
    pub peft_type: String,
    pub default_rank: u32,
    pub default_lora_alpha: f64,
    pub use_rslora: bool,
    pub default_scale: f64,
    pub target_modules: Vec<String>,
    pub mapped_projection_count: usize,
    pub tensor_count: usize,
    pub adapter_weight_bytes: u64,
}

impl PartialEq for AdapterIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.adapter_digest == other.adapter_digest
            && self.config_sha256 == other.config_sha256
            && self.weights_sha256 == other.weights_sha256
            && self.base_config_sha256 == other.base_config_sha256
            && self.base_model_name_or_path == other.base_model_name_or_path
            && self.peft_type == other.peft_type
            && self.default_rank == other.default_rank
            && self.default_lora_alpha.to_bits() == other.default_lora_alpha.to_bits()
            && self.use_rslora == other.use_rslora
            && self.default_scale.to_bits() == other.default_scale.to_bits()
            && self.target_modules == other.target_modules
            && self.mapped_projection_count == other.mapped_projection_count
            && self.tensor_count == other.tensor_count
            && self.adapter_weight_bytes == other.adapter_weight_bytes
    }
}

impl Eq for AdapterIdentity {}

/// Complete validated decoder LoRA adapter contract produced prior to native allocation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValidatedLlmAdapter<G = QwenAdapterGeometry, P = QwenLoraProjection> {
    pub identity: AdapterIdentity,
    pub weights_path: PathBuf,
    pub config_path: PathBuf,
    pub geometry: G,
    pub projections: Vec<ResolvedLoraProjection<P>>,
}

fn read_non_symlink_adapter_bytes(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| {
        Error::Load(format!(
            "adapter file `{}` is missing or unreadable: {e}",
            path.display()
        ))
    })?;
    if meta.file_type().is_symlink() {
        return Err(Error::Load(format!(
            "adapter file `{}` must not be a symlink",
            path.display()
        )));
    }
    if !meta.is_file() {
        return Err(Error::Load(format!(
            "adapter path `{}` is not a regular file",
            path.display()
        )));
    }
    std::fs::read(path).map_err(|e| {
        Error::Load(format!(
            "failed to read adapter file `{}`: {e}",
            path.display()
        ))
    })
}

/// Read `validated.weights_path` into memory while verifying that neither `config_path` nor
/// `weights_path` is a symlink and that the exact consumed bytes still match
/// `validated.identity.{config_sha256, weights_sha256, adapter_digest}`.
pub fn read_verified_adapter_weights_bytes<G, P>(
    validated: &ValidatedLlmAdapter<G, P>,
) -> Result<Vec<u8>> {
    let config_bytes = read_non_symlink_adapter_bytes(&validated.config_path)?;
    let actual_config_sha = format!("{:x}", Sha256::digest(&config_bytes));
    let expected_config_sha =
        normalize_sha256_hex(&validated.identity.config_sha256, "identity.config_sha256")?;
    if actual_config_sha != expected_config_sha {
        return Err(Error::Load(format!(
            "adapter config `{}` changed after validation: expected SHA-256 `{expected_config_sha}`, got `{actual_config_sha}`",
            validated.config_path.display()
        )));
    }

    let weights_bytes = read_non_symlink_adapter_bytes(&validated.weights_path)?;
    let actual_weights_sha = format!("{:x}", Sha256::digest(&weights_bytes));
    let expected_weights_sha = normalize_sha256_hex(
        &validated.identity.weights_sha256,
        "identity.weights_sha256",
    )?;
    if actual_weights_sha != expected_weights_sha {
        return Err(Error::Load(format!(
            "adapter weights `{}` changed after validation: expected SHA-256 `{expected_weights_sha}`, got `{actual_weights_sha}`",
            validated.weights_path.display()
        )));
    }

    let actual_digest = canonical_adapter_digest(&actual_config_sha, &actual_weights_sha)?;
    let expected_digest = normalize_sha256_ref(
        &validated.identity.adapter_digest,
        "identity.adapter_digest",
    )?;
    if actual_digest != expected_digest {
        return Err(Error::Load(format!(
            "adapter digest mismatch at consumption: expected `{expected_digest}`, got `{actual_digest}`"
        )));
    }

    Ok(weights_bytes)
}

/// Inspect ONLY the binary header and tensor table of a `.safetensors` file without reading
/// tensor payload bytes into memory.
pub fn inspect_safetensors_header(path: &Path) -> Result<SafetensorsHeader> {
    inspect_header(path, false)
}

fn inspect_header(path: &Path, strict: bool) -> Result<SafetensorsHeader> {
    if !path.is_file() {
        return Err(Error::Load(format!(
            "adapter safetensors file does not exist at `{}`",
            path.display()
        )));
    }
    let file = File::open(path).map_err(|e| {
        Error::Load(format!(
            "failed to open safetensors header `{}`: {e}",
            path.display()
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            Error::Load(format!(
                "failed to stat safetensors `{}`: {e}",
                path.display()
            ))
        })?
        .len();
    if file_len < 8 {
        return Err(Error::Load(format!(
            "safetensors file `{}` is truncated ({file_len} bytes)",
            path.display()
        )));
    }
    let mut reader = BufReader::new(file);
    let mut len_buf = [0u8; 8];
    reader.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(Error::Load(format!(
            "safetensors `{}` header length {header_len} exceeds 1..={MAX_SAFETENSORS_HEADER_BYTES} bytes",
            path.display()
        )));
    }
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| Error::Load("safetensors header offset overflow".into()))?;
    if header_end > file_len {
        return Err(Error::Load(format!(
            "safetensors `{}` header ends at {header_end}, beyond file size {file_len}",
            path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    reader.read_exact(&mut header_bytes)?;
    parse_safetensors_header_json(
        &path.display().to_string(),
        header_len,
        file_len,
        &header_bytes,
        strict,
    )
}

/// Inspect the binary header and tensor table of an in-memory `.safetensors` byte buffer.
pub fn inspect_safetensors_header_bytes(bytes: &[u8]) -> Result<SafetensorsHeader> {
    let file_len = bytes.len() as u64;
    if file_len < 8 {
        return Err(Error::Load(format!(
            "safetensors buffer is truncated ({file_len} bytes)"
        )));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8-byte length prefix"));
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(Error::Load(format!(
            "safetensors buffer header length {header_len} exceeds 1..={MAX_SAFETENSORS_HEADER_BYTES} bytes"
        )));
    }
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| Error::Load("safetensors header offset overflow".into()))?;
    if header_end > file_len {
        return Err(Error::Load(format!(
            "safetensors buffer header ends at {header_end}, beyond buffer size {file_len}"
        )));
    }
    let header_bytes = &bytes[8..header_end as usize];
    parse_safetensors_header_json("<memory>", header_len, file_len, header_bytes, false)
}

fn parse_safetensors_header_json(
    label: &str,
    header_len: u64,
    file_len: u64,
    header_bytes: &[u8],
    strict: bool,
) -> Result<SafetensorsHeader> {
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| Error::Load("safetensors header offset overflow".into()))?;
    let header_text = std::str::from_utf8(header_bytes)
        .map_err(|e| Error::Load(format!("safetensors `{label}` header is not UTF-8: {e}")))?;
    if strict {
        peft::check_unique(header_text)?;
    }
    let root: Value = serde_json::from_str(header_text).map_err(|e| {
        Error::Load(format!(
            "safetensors `{label}` header is not valid JSON: {e}"
        ))
    })?;
    let obj = root.as_object().ok_or_else(|| {
        Error::Load(format!(
            "safetensors `{label}` header root must be a JSON object"
        ))
    })?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut intervals: Vec<(u64, u64, String)> = Vec::new();
    let data_len = file_len - header_end;

    for (key, value) in obj {
        if key == "__metadata__" {
            let meta_obj = value.as_object().ok_or_else(|| {
                Error::Load(format!(
                    "safetensors `{label}` `__metadata__` entry must be a JSON object"
                ))
            })?;
            for (mk, mv) in meta_obj {
                let s = mv.as_str().ok_or_else(|| {
                    Error::Load(format!(
                        "safetensors `{label}` `__metadata__.{mk}` must be a string"
                    ))
                })?;
                metadata.insert(mk.clone(), s.to_string());
            }
            continue;
        }

        let entry = value.as_object().ok_or_else(|| {
            Error::Load(format!(
                "safetensors `{label}` tensor `{key}` entry must be an object"
            ))
        })?;
        let dtype_str = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| {
            Error::Load(format!(
                "safetensors `{label}` tensor `{key}` missing `dtype`"
            ))
        })?;
        let dtype = SafetensorsDType::parse(dtype_str)?;

        let shape_arr = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Error::Load(format!(
                    "safetensors `{label}` tensor `{key}` missing `shape`"
                ))
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elem_count = 1u64;
        for dim_val in shape_arr {
            let dim_u64 = dim_val.as_u64().ok_or_else(|| {
                Error::Load(format!(
                    "safetensors `{label}` tensor `{key}` has invalid shape dimension"
                ))
            })?;
            let dim = usize::try_from(dim_u64).map_err(|_| {
                Error::Load(format!(
                    "safetensors `{label}` tensor `{key}` dimension overflows usize"
                ))
            })?;
            elem_count = elem_count.checked_mul(dim_u64).ok_or_else(|| {
                Error::Load(format!(
                    "safetensors `{label}` tensor `{key}` element count overflows u64"
                ))
            })?;
            shape.push(dim);
        }

        let offsets_arr = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                Error::Load(format!(
                    "safetensors `{label}` tensor `{key}` missing 2-element `data_offsets`"
                ))
            })?;
        let start = offsets_arr[0].as_u64().ok_or_else(|| {
            Error::Load(format!(
                "safetensors `{label}` tensor `{key}` invalid start offset"
            ))
        })?;
        let end = offsets_arr[1].as_u64().ok_or_else(|| {
            Error::Load(format!(
                "safetensors `{label}` tensor `{key}` invalid end offset"
            ))
        })?;
        if start > end || end > data_len {
            return Err(Error::Load(format!(
                "safetensors `{label}` tensor `{key}` offsets [{start}, {end}] fall outside data section of size {data_len}"
            )));
        }
        let expected_bytes = elem_count.checked_mul(dtype.byte_size()).ok_or_else(|| {
            Error::Load(format!(
                "safetensors `{label}` tensor `{key}` byte size overflows u64"
            ))
        })?;
        if end - start != expected_bytes {
            return Err(Error::Load(format!(
                "safetensors `{label}` tensor `{key}` offset span {} disagrees with shape {shape:?} dtype {} ({expected_bytes} bytes)",
                end - start,
                dtype.as_str()
            )));
        }

        intervals.push((start, end, key.clone()));
        tensors.insert(
            key.clone(),
            SafetensorsTensorMeta {
                dtype,
                shape,
                data_offsets: [start, end],
            },
        );
    }

    intervals.sort_by_key(|(start, end, _)| (*start, *end));
    let mut cursor = 0u64;
    for (start, end, key) in intervals {
        if strict && start > cursor {
            return Err(Error::Load(format!("safetensors gap before {key}")));
        }
        if start < cursor {
            return Err(Error::Load(format!(
                "safetensors `{label}` tensor `{key}` overlaps earlier byte range (start={start} < {cursor})"
            )));
        }
        cursor = end;
    }

    if strict && cursor != data_len {
        return Err(Error::Load("safetensors contains trailing payload".into()));
    }
    Ok(SafetensorsHeader {
        header_len,
        file_len,
        metadata,
        tensors,
    })
}

/// Resolve `(adapter_config.json, adapter_model.safetensors)` paths from an [`LlmAdapterSpec`].
pub fn resolve_adapter_paths(spec: &LlmAdapterSpec) -> Result<(PathBuf, PathBuf)> {
    let source = spec.source.trim();
    if source.is_empty() {
        return Err(Error::Load("adapter source path must not be empty".into()));
    }
    let path = Path::new(source);
    let (config_path, weights_path) = if path.is_dir() {
        (
            path.join("adapter_config.json"),
            path.join("adapter_model.safetensors"),
        )
    } else if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            return Err(Error::Load(format!(
                "adapter source `{}` must be a PEFT directory or `.safetensors` file",
                path.display()
            )));
        }
        let parent = path.parent().ok_or_else(|| {
            Error::Load(format!(
                "adapter file `{}` has no parent directory for sibling `adapter_config.json`",
                path.display()
            ))
        })?;
        (parent.join("adapter_config.json"), path.to_path_buf())
    } else {
        return Err(Error::Load(format!(
            "adapter source `{}` does not exist",
            path.display()
        )));
    };

    if !config_path.is_file() {
        return Err(Error::Load(format!(
            "missing `adapter_config.json` at `{}`",
            config_path.display()
        )));
    }
    if !weights_path.is_file() {
        return Err(Error::Load(format!(
            "missing `adapter_model.safetensors` at `{}`",
            weights_path.display()
        )));
    }
    Ok((config_path, weights_path))
}

/// Resolve the dense base checkpoint `config.json` from `LoadSpec::source`.
pub fn resolve_base_config_path(base_source: &str) -> Result<PathBuf> {
    let trimmed = base_source.trim();
    if trimmed.is_empty() {
        return Err(Error::Load("base model source must not be empty".into()));
    }
    resolve_base_config_path_for(Path::new(trimmed))
}

pub(crate) fn resolve_base_config_path_for(path: &Path) -> Result<PathBuf> {
    if path.as_os_str().is_empty() || path.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(Error::Load("base model source must not be empty".into()));
    }
    if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
        return Err(Error::Unsupported(
            "LoRA adapter requires a dense safetensors base snapshot directory with `config.json`; single-file GGUF bases are unsupported"
                .into(),
        ));
    }
    let config_path = if path.is_dir() {
        path.join("config.json")
    } else if path.file_name().and_then(|n| n.to_str()) == Some("config.json") && path.is_file() {
        path.to_path_buf()
    } else {
        return Err(Error::Load(format!(
            "base model source `{}` does not point to a snapshot directory with `config.json`",
            path.display()
        )));
    };
    if !config_path.is_file() {
        return Err(Error::Load(format!(
            "base snapshot `{}` is missing `config.json`",
            path.display()
        )));
    }
    Ok(config_path)
}

/// Convenience helper for backends loading via [`LoadSpec`]. Returns `Ok(None)` when no adapter
/// was requested; otherwise refuses load-time quantization and validates the full PEFT contract
/// prior to any tensor allocation.
pub fn validate_qwen_adapter_load(load_spec: &LoadSpec) -> Result<Option<ValidatedLlmAdapter>> {
    let Some(adapter_spec) = load_spec.adapter.as_ref() else {
        return Ok(None);
    };
    if let Some(flag) = &load_spec.cancel {
        flag.check()?;
    }
    reject_quantized_adapter_load(load_spec.quantize)?;
    let base_config_path = resolve_base_config_path_for(load_spec.source_path())?;
    validate_adapter(&base_config_path, adapter_spec, Some(load_spec)).map(Some)
}

/// Refuse any load-time quantization when a LoRA adapter is attached.
pub fn reject_quantized_adapter_load(quantize: Option<Quantize>) -> Result<()> {
    if let Some(q) = quantize {
        return Err(Error::Unsupported(format!(
            "LoRA adapters require a dense unquantized base load (LoadSpec::quantize={q:?} is unsupported)"
        )));
    }
    Ok(())
}

/// Validate a PEFT LoRA adapter against its supported base snapshot using only
/// streamed SHA-256 hashes and the safetensors header (zero tensor payload allocations).
pub fn validate_qwen_peft_adapter(
    base_config_path: &Path,
    adapter_spec: &LlmAdapterSpec,
    load_quantize: Option<Quantize>,
) -> Result<ValidatedLlmAdapter> {
    reject_quantized_adapter_load(load_quantize)?;
    validate_adapter(base_config_path, adapter_spec, None)
}

/// Validate a pure PEFT 0.22 LoRA directory (`adapter_config.json` + `adapter_model.safetensors`)
/// directly against an already-known [`QwenAdapterGeometry`] and base `config.json` SHA-256
/// (used when resuming native LoRA training onto an in-memory `Qwen35Model`).
pub fn validate_qwen_peft_dir_for_geometry(
    peft_dir: &Path,
    geometry: &QwenAdapterGeometry,
    base_config_sha256: &str,
) -> Result<ValidatedLlmAdapter> {
    let base_sha = normalize_sha256_hex(base_config_sha256, "base_config_sha256")?;
    let spec = LlmAdapterSpec::from_source(peft_dir.to_string_lossy().into_owned());
    let (config_path, weights_path) = resolve_adapter_paths(&spec)?;
    let (peft_cfg, config_sha256) =
        PeftLoraConfig::read_config(&config_path, Some(geometry.family()))?;
    let weights_sha256 = stream_sha256_hex(&weights_path)?;
    let adapter_digest = canonical_adapter_digest(&config_sha256, &weights_sha256)?;
    let header = inspect_safetensors_header(&weights_path)?;
    let (projections, adapter_weight_bytes) = resolve_projections(geometry, &peft_cfg, &header)?;
    let default_scale = lora_scale(peft_cfg.lora_alpha, peft_cfg.r, peft_cfg.use_rslora);
    let mapped_projection_count = projections.len();
    Ok(ValidatedLlmAdapter {
        identity: AdapterIdentity {
            adapter_digest,
            config_sha256,
            weights_sha256,
            base_config_sha256: base_sha,
            base_model_name_or_path: peft_cfg.base_model_name_or_path,
            peft_type: peft_cfg.peft_type,
            default_rank: peft_cfg.r,
            default_lora_alpha: peft_cfg.lora_alpha,
            use_rslora: peft_cfg.use_rslora,
            default_scale,
            target_modules: peft_cfg
                .target_modules
                .into_iter()
                .chain(peft_cfg.target_module_regex)
                .chain(peft_cfg.target_parameters)
                .collect(),
            mapped_projection_count,
            tensor_count: header.tensors.len(),
            adapter_weight_bytes,
        },
        weights_path,
        config_path,
        geometry: geometry.clone(),
        projections,
    })
}

/// Validate PEFT config, safetensors header, projection mapping, shapes, and digests against
/// `base_config_path` geometry without requiring the full official Hub weight shard tree on disk.
/// Used by crate-internal contract verification of synthetic/tiny proof adapters; serving loads
/// always go through [`validate_qwen_peft_adapter`] / [`validate_qwen_adapter_load`].
#[cfg(test)]
pub(crate) fn validate_peft_adapter_structure(
    base_config_path: &Path,
    adapter_spec: &LlmAdapterSpec,
) -> Result<ValidatedLlmAdapter> {
    validate_adapter_inner(base_config_path, adapter_spec, None, false)
}

fn validate_adapter(
    base_config_path: &Path,
    adapter_spec: &LlmAdapterSpec,
    load: Option<&LoadSpec>,
) -> Result<ValidatedLlmAdapter> {
    validate_adapter_inner(base_config_path, adapter_spec, load, true)
}

fn validate_adapter_inner(
    base_config_path: &Path,
    adapter_spec: &LlmAdapterSpec,
    load: Option<&LoadSpec>,
    verify_base_weights: bool,
) -> Result<ValidatedLlmAdapter> {
    let (geometry, base_config_sha256) = QwenAdapterGeometry::from_config_path(base_config_path)?;
    validate_against_geometry(
        geometry,
        base_config_sha256,
        adapter_spec,
        load,
        |geometry, peft_cfg, base_config_sha256| {
            if geometry.num_experts != 0 {
                if verify_base_weights {
                    qwen4::verify_base(
                        base_config_path,
                        base_config_sha256,
                        adapter_spec,
                        peft_cfg,
                        load,
                    )?;
                }
            } else if peft_cfg.base_model_name_or_path == qwen4::BASE_MODEL {
                return Err(Error::Load(format!(
                    "adapter names {} but base config model_type is {}",
                    qwen4::BASE_MODEL,
                    geometry.model_type
                )));
            }
            Ok(())
        },
    )
}

/// Shared weightless PEFT checks. The full load also verifies the tensor header,
/// data digest and declared logical projections before binding.
fn adapter_metadata<G: Geometry>(
    geometry: &G,
    base_config_sha256: &str,
    adapter_spec: &LlmAdapterSpec,
) -> Result<(PathBuf, PathBuf, PeftLoraConfig, String)> {
    if let Some(expected_base_sha) = adapter_spec.expected_base_config_sha256.as_deref() {
        let normalized_expected =
            normalize_sha256_hex(expected_base_sha, "expected_base_config_sha256")?;
        if normalized_expected != base_config_sha256 {
            return Err(Error::Load(format!(
                "base config.json SHA-256 mismatch: expected `{normalized_expected}`, got `{base_config_sha256}`"
            )));
        }
    }

    let (config_path, weights_path) = resolve_adapter_paths(adapter_spec)?;
    let (peft_cfg, config_sha256) =
        PeftLoraConfig::read_config(&config_path, Some(geometry.family()))?;

    if let Some(expected_model) = adapter_spec.expected_base_model.as_deref() {
        let expected_trimmed = expected_model.trim();
        if expected_trimmed.is_empty() {
            return Err(Error::Load(
                "adapter `expected_base_model` must not be empty when specified".into(),
            ));
        }
        let matches = normalize_model_id(&peft_cfg.base_model_name_or_path)
            == normalize_model_id(expected_trimmed);
        #[cfg(feature = "model-inference-proof")]
        let matches = matches
            || (geometry.family() == Family::Qwen4
                && qwen4::same_local_base(&peft_cfg.base_model_name_or_path, expected_trimmed));
        if !matches {
            return Err(Error::Load(format!(
                "adapter `base_model_name_or_path` mismatch: expected `{}`, got `{}`",
                expected_trimmed, peft_cfg.base_model_name_or_path
            )));
        }
    } else if let Some(config_model_name) = geometry.base_name() {
        if looks_like_hf_repo_id(config_model_name)
            && normalize_model_id(config_model_name)
                != normalize_model_id(&peft_cfg.base_model_name_or_path)
        {
            return Err(Error::Load(format!(
                "adapter `base_model_name_or_path` (`{}`) disagrees with base config `_name_or_path` (`{config_model_name}`)",
                peft_cfg.base_model_name_or_path
            )));
        }
    }

    Ok((config_path, weights_path, peft_cfg, config_sha256))
}

fn validate_against_geometry<G: Geometry>(
    geometry: G,
    base_config_sha256: String,
    adapter_spec: &LlmAdapterSpec,
    load: Option<&LoadSpec>,
    verify_base: impl FnOnce(&G, &PeftLoraConfig, &str) -> Result<()>,
) -> Result<ValidatedLlmAdapter<G, G::Target>> {
    let (config_path, weights_path, peft_cfg, config_sha256) =
        adapter_metadata(&geometry, &base_config_sha256, adapter_spec)?;
    let header = inspect_header(&weights_path, geometry.family() == Family::Glimmer)?;
    let (projections, total_weight_bytes) = resolve_projections(&geometry, &peft_cfg, &header)?;
    verify_base(&geometry, &peft_cfg, &base_config_sha256)?;
    let weights_sha256 = verified_digest(&weights_path, load)?;
    let adapter_digest = canonical_adapter_digest(&config_sha256, &weights_sha256)?;

    if let Some(expected_digest) = adapter_spec.expected_digest.as_deref() {
        let normalized_expected = normalize_sha256_ref(expected_digest, "expected_digest")?;
        if normalized_expected != adapter_digest {
            return Err(Error::Load(format!(
                "adapter digest mismatch: expected `{normalized_expected}`, got `{adapter_digest}`"
            )));
        }
    }

    let identity = AdapterIdentity {
        adapter_digest,
        config_sha256,
        weights_sha256,
        base_config_sha256,
        base_model_name_or_path: peft_cfg.base_model_name_or_path,
        peft_type: peft_cfg.peft_type,
        default_rank: peft_cfg.r,
        default_lora_alpha: peft_cfg.lora_alpha,
        use_rslora: peft_cfg.use_rslora,
        default_scale: lora_scale(peft_cfg.lora_alpha, peft_cfg.r, peft_cfg.use_rslora),
        target_modules: peft_cfg
            .target_modules
            .into_iter()
            .chain(peft_cfg.target_module_regex)
            .chain(peft_cfg.target_parameters)
            .collect(),
        mapped_projection_count: projections.len(),
        tensor_count: header.tensors.len(),
        adapter_weight_bytes: total_weight_bytes,
    };

    Ok(ValidatedLlmAdapter {
        identity,
        weights_path,
        config_path,
        geometry,
        projections,
    })
}

/// Use a caller-proven content pin if it still resolves to the same file, otherwise
/// acquire a cancellable, memoized content digest (upgrading identity-only seals).
fn verified_digest(path: &Path, load: Option<&LoadSpec>) -> Result<String> {
    verified_seal(path, load)?.require_content_sha256_hex()
}

pub(crate) fn verified_seal(path: &Path, load: Option<&LoadSpec>) -> Result<crate::SourceSeal> {
    let cancel = load.and_then(|s| s.cancel.as_ref());
    if let Some(flag) = cancel {
        flag.check()?;
    }
    let pinned = load
        .and_then(|s| s.prepared_pins.as_ref())
        .and_then(|pins| pins.get(&std::path::absolute(path).ok()?));
    if let Some(seal) = pinned {
        seal.ensure_unchanged()?;
        if seal.loader_path() != std::path::absolute(path)? {
            return Err(Error::Load(format!(
                "mismatched prepared seal for {}",
                path.display()
            )));
        }
        if seal.content_sha256().is_some() {
            return Ok(seal.clone());
        }
    }
    crate::seal::SourceSeal::pin_content(path, cancel)
}

pub(crate) fn resolve_projections<G: Geometry>(
    geometry: &G,
    peft_cfg: &PeftLoraConfig,
    header: &SafetensorsHeader,
) -> Result<(Vec<ResolvedLoraProjection<G::Target>>, u64)> {
    if geometry.family() == Family::Glimmer
        && header.metadata.get("format").is_some_and(|f| f != "pt")
    {
        return Err(Error::Unsupported(
            "Glimmer adapter requires PyTorch tensor layout".into(),
        ));
    }
    let declared_targets = geometry.declared_targets(peft_cfg)?;
    if header.tensors.is_empty() {
        return Err(Error::Load(
            "adapter safetensors contains no tensors".into(),
        ));
    }

    let mut pairs: BTreeMap<(usize, G::Target), PartialPair> = BTreeMap::new();
    let mut total_weight_bytes = 0u64;

    for (key, meta) in &header.tensors {
        let parsed = parse_peft_tensor_key(key, geometry, &declared_targets)?;
        if !declared_targets.contains(&(parsed.layer, parsed.projection)) {
            return Err(Error::Load(format!(
                "adapter tensor `{key}` targets `{}` which is absent from `adapter_config.json` target_modules ({:?})",
                parsed.projection.short_name(),
                peft_cfg.target_modules
            )));
        }

        total_weight_bytes = total_weight_bytes
            .checked_add(meta.payload_bytes())
            .ok_or_else(|| Error::Load("adapter tensor byte size overflow".into()))?;

        let entry = pairs.entry((parsed.layer, parsed.projection)).or_default();
        match parsed.role {
            LoraRole::A => {
                if let Some((prev_key, _)) = &entry.a {
                    return Err(Error::Load(format!(
                        "duplicate lora_A tensor for layer {} `{}`: `{prev_key}` and `{key}`",
                        parsed.layer,
                        parsed.projection.peft_suffix()
                    )));
                }
                entry.a = Some((key.clone(), meta));
            }
            LoraRole::B => {
                if let Some((prev_key, _)) = &entry.b {
                    return Err(Error::Load(format!(
                        "duplicate lora_B tensor for layer {} `{}`: `{prev_key}` and `{key}`",
                        parsed.layer,
                        parsed.projection.peft_suffix()
                    )));
                }
                entry.b = Some((key.clone(), meta));
            }
        }
        match &entry.module_path {
            Some(existing) if existing != &parsed.full_module_path => {
                return Err(Error::Load(format!(
                    "mismatched module prefix between lora_A and lora_B for layer {} `{}`: `{existing}` vs `{}` (tensor `{key}`)",
                    parsed.layer,
                    parsed.projection.peft_suffix(),
                    parsed.full_module_path
                )));
            }
            None => entry.module_path = Some(parsed.full_module_path),
            Some(_) => {}
        }
        match entry.suffix_variant {
            Some(existing) if existing != parsed.suffix_variant => {
                return Err(Error::Load(format!(
                    "mismatched adapter suffix variant between lora_A and lora_B for layer {} `{}`: `{}` vs `{}` (tensor `{key}`)",
                    parsed.layer,
                    parsed.projection.peft_suffix(),
                    existing.as_str(),
                    parsed.suffix_variant.as_str()
                )));
            }
            None => entry.suffix_variant = Some(parsed.suffix_variant),
            Some(_) => {}
        }
    }

    // Resolve against every declared target. A missing module must not let
    // a partial adapter silently reduce its configured coverage.
    let overrides = peft_cfg.resolve_overrides(
        geometry.family().regex(),
        &declared_targets,
        |layer, proj| {
            pairs
                .get(&(layer, proj))
                .and_then(|p| p.module_path.clone())
                .ok_or_else(|| {
                    Error::Load(format!(
            "incomplete LoRA adapter mapping: missing `(lora_A, lora_B)` tensors for layer {} `{}`",
            layer,proj.peft_suffix()))
                })
        },
    )?;
    let mut projections = Vec::with_capacity(pairs.len());
    for ((layer, proj), (rank, lora_alpha)) in overrides {
        let partial = &pairs[&(layer, proj)];
        let (lora_a_key, a_meta) = partial.a.as_ref().ok_or_else(|| {
            Error::Load(format!(
                "orphan lora_B without lora_A for layer {} `{}`",
                layer,
                proj.peft_suffix()
            ))
        })?;
        let (lora_b_key, b_meta) = partial.b.as_ref().ok_or_else(|| {
            Error::Load(format!(
                "orphan lora_A without lora_B for layer {} `{}`",
                layer,
                proj.peft_suffix()
            ))
        })?;
        if a_meta.dtype != b_meta.dtype {
            return Err(Error::Load(format!(
                "dtype mismatch between `{lora_a_key}` ({}) and `{lora_b_key}` ({})",
                a_meta.dtype.as_str(),
                b_meta.dtype.as_str()
            )));
        }

        let (out_features, in_features) = geometry.shape(proj)?;
        let packed_rank = (rank as usize)
            .checked_mul(if proj.is_expert_parameter() {
                geometry.num_experts()
            } else {
                1
            })
            .ok_or_else(|| Error::Load(format!("adapter rank overflow on `{lora_a_key}`")))?;
        let expected_a = [packed_rank, in_features];
        let expected_b = [out_features, packed_rank];
        if a_meta.shape.as_slice() != expected_a {
            return Err(Error::Load(format!(
                "shape mismatch on `{lora_a_key}`: expected `{expected_a:?}`, got `{:?}`",
                a_meta.shape
            )));
        }
        if b_meta.shape.as_slice() != expected_b {
            return Err(Error::Load(format!(
                "shape mismatch on `{lora_b_key}`: expected `{expected_b:?}`, got `{:?}`",
                b_meta.shape
            )));
        }

        projections.push(ResolvedLoraProjection {
            layer,
            projection: proj,
            lora_a_key: lora_a_key.clone(),
            lora_b_key: lora_b_key.clone(),
            dtype: a_meta.dtype,
            rank,
            lora_alpha,
            scale: lora_scale(lora_alpha, rank, peft_cfg.use_rslora),
            in_features,
            out_features,
        });
    }

    Ok((projections, total_weight_bytes))
}

#[derive(Default)]
struct PartialPair<'a> {
    a: Option<(String, &'a SafetensorsTensorMeta)>,
    b: Option<(String, &'a SafetensorsTensorMeta)>,
    module_path: Option<String>,
    suffix_variant: Option<LoraSuffixVariant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraRole {
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraSuffixVariant {
    Weight,
    DefaultWeight,
}

impl LoraSuffixVariant {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Weight => ".weight",
            Self::DefaultWeight => ".default.weight",
        }
    }
}

struct ParsedPeftKey<P> {
    layer: usize,
    projection: P,
    role: LoraRole,
    suffix_variant: LoraSuffixVariant,
    full_module_path: String,
}

fn parse_peft_tensor_key<G: Geometry>(
    key: &str,
    geometry: &G,
    targets: &BTreeSet<(usize, G::Target)>,
) -> Result<ParsedPeftKey<G::Target>> {
    const PREFIXES: &[&str] = &[
        "base_model.model.model.language_model.layers.",
        "base_model.model.model.layers.",
        "model.language_model.layers.",
        "model.layers.",
    ];

    let after_layers = PREFIXES
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .ok_or_else(|| {
            Error::Load(format!(
                "unmapped/unsupported adapter tensor key `{key}` (unexpected PEFT layer prefix)"
            ))
        })?;

    let (layer_str, remainder) = after_layers.split_once('.').ok_or_else(|| {
        Error::Load(format!(
            "malformed adapter tensor key `{key}` (missing layer separator)"
        ))
    })?;
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::Load(format!(
            "malformed adapter tensor layer index in `{key}`"
        )));
    }
    let layer: usize = layer_str.parse().map_err(|_| {
        Error::Load(format!(
            "adapter tensor `{key}` layer index overflows usize"
        ))
    })?;

    let (stem, role, suffix_variant, full_suffix) = if let Some(s) =
        remainder.strip_suffix(".lora_A.weight")
    {
        (s, LoraRole::A, LoraSuffixVariant::Weight, ".lora_A.weight")
    } else if let Some(s) = remainder.strip_suffix(".lora_A.default.weight") {
        (
            s,
            LoraRole::A,
            LoraSuffixVariant::DefaultWeight,
            ".lora_A.default.weight",
        )
    } else if let Some(s) = remainder.strip_suffix(".lora_B.weight") {
        (s, LoraRole::B, LoraSuffixVariant::Weight, ".lora_B.weight")
    } else if let Some(s) = remainder.strip_suffix(".lora_B.default.weight") {
        (
            s,
            LoraRole::B,
            LoraSuffixVariant::DefaultWeight,
            ".lora_B.default.weight",
        )
    } else {
        return Err(Error::Load(format!(
                "unmapped/unsupported adapter tensor key `{key}` (expected `.lora_A[.default].weight` or `.lora_B[.default].weight`)"
            )));
    };

    let projection = geometry.tensor_projection(key, stem, layer, targets)?;

    let module = key.strip_suffix(full_suffix).unwrap_or(key);
    // PEFT resolves rank/alpha patterns against the parameter name before wrapping
    // the expert module. Its saved weight key omits that parameter name.
    let full_module_path = if projection.is_expert_parameter() {
        format!(
            "{}.{}",
            module.strip_suffix(".base_layer").unwrap_or(module),
            projection.short_name()
        )
    } else {
        module.to_string()
    };

    Ok(ParsedPeftKey {
        layer,
        projection,
        role,
        suffix_variant,
        full_module_path,
    })
}

fn looks_like_hf_repo_id(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('.')
        || trimmed.contains('\\')
        || trimmed.contains(':')
    {
        return false;
    }
    let mut parts = trimmed.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some(owner), Some(repo), None) if !owner.is_empty() && !repo.is_empty()
    )
}

fn normalize_sha256_hex(raw: &str, field: &str) -> Result<String> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Load(format!(
            "invalid {field} `{raw}`; expected 64-character SHA-256 hex digest"
        )));
    }
    Ok(hex.to_ascii_lowercase())
}

fn normalize_sha256_ref(raw: &str, field: &str) -> Result<String> {
    Ok(format!("sha256:{}", normalize_sha256_hex(raw, field)?))
}

pub(crate) fn stream_sha256_hex(path: &Path) -> Result<String> {
    let file = File::open(path).map_err(|e| {
        Error::Load(format!(
            "failed to open `{}` for SHA-256 digest: {e}",
            path.display()
        ))
    })?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_HASH_CHUNK_BYTES];
    loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const QWEN38_CONFIG_TEXT: &str = include_str!("../../../../docs/reference/qwen38/config.json");

    fn pi_adapter_config_json(base_model: &str) -> String {
        serde_json::json!({
            "alpha_pattern": {},
            "auto_mapping": null,
            "base_model_name_or_path": base_model,
            "bias": "none",
            "corda_config": null,
            "eva_config": null,
            "exclude_modules": null,
            "fan_in_fan_out": false,
            "inference_mode": true,
            "init_lora_weights": true,
            "layer_replication": null,
            "layers_pattern": null,
            "layers_to_transform": null,
            "loftq_config": {},
            "lora_alpha": 64,
            "lora_bias": false,
            "lora_dropout": 0.0,
            "megatron_config": null,
            "megatron_core": "megatron.core",
            "modules_to_save": null,
            "peft_type": "LORA",
            "peft_version": "0.18.0",
            "qalora_group_size": 16,
            "r": 32,
            "rank_pattern": {},
            "revision": null,
            "target_modules": [
                "k_proj",
                "o_proj",
                "gate_proj",
                "v_proj",
                "up_proj",
                "down_proj",
                "q_proj"
            ],
            "target_parameters": null,
            "task_type": "CAUSAL_LM",
            "trainable_token_indices": null,
            "use_bdlora": false,
            "use_dora": false,
            "use_qalora": false,
            "use_rslora": false
        })
        .to_string()
    }

    fn mark_sparse_for_test(path: &Path) {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("fsutil")
                .args(["sparse", "setflag"])
                .arg(path)
                .stdin(std::process::Stdio::null())
                .output();
        }
        #[cfg(not(windows))]
        {
            let _ = path;
        }
    }

    fn write_synthetic_safetensors(
        path: &Path,
        entries: &[(&str, &str, Vec<usize>, u64)],
        sparse_data_bytes: Option<u64>,
    ) -> Result<()> {
        let mut header_map = serde_json::Map::new();
        let mut cursor = 0u64;
        for (name, dtype, shape, elem_bytes) in entries {
            let elems: u64 = shape.iter().fold(1u64, |acc, &d| acc * d as u64);
            let nbytes = elems * elem_bytes;
            let end = cursor + nbytes;
            header_map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [cursor, end],
                }),
            );
            cursor = end;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
        let total_data = sparse_data_bytes.unwrap_or(cursor);
        let mut f = File::create(path)?;
        mark_sparse_for_test(path);
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&header_bytes)?;
        if total_data > 0 {
            f.set_len(8 + header_bytes.len() as u64 + total_data)?;
        }
        Ok(())
    }

    fn build_pi_tensor_specs(rank: usize) -> Vec<(String, &'static str, Vec<usize>, u64)> {
        let mut specs = Vec::with_capacity(512);
        for layer in 0..64 {
            let mlp = [
                ("mlp.gate_proj", 17408usize, 5120usize),
                ("mlp.up_proj", 17408usize, 5120usize),
                ("mlp.down_proj", 5120usize, 17408usize),
            ];
            for (suffix, out_f, in_f) in mlp {
                let prefix =
                    format!("base_model.model.model.language_model.layers.{layer}.{suffix}");
                specs.push((
                    format!("{prefix}.lora_A.weight"),
                    "F32",
                    vec![rank, in_f],
                    4,
                ));
                specs.push((
                    format!("{prefix}.lora_B.weight"),
                    "F32",
                    vec![out_f, rank],
                    4,
                ));
            }
            if (layer + 1) % 4 == 0 {
                let attn = [
                    ("self_attn.q_proj", 12288usize, 5120usize),
                    ("self_attn.k_proj", 1024usize, 5120usize),
                    ("self_attn.v_proj", 1024usize, 5120usize),
                    ("self_attn.o_proj", 5120usize, 6144usize),
                ];
                for (suffix, out_f, in_f) in attn {
                    let prefix =
                        format!("base_model.model.model.language_model.layers.{layer}.{suffix}");
                    specs.push((
                        format!("{prefix}.lora_A.weight"),
                        "F32",
                        vec![rank, in_f],
                        4,
                    ));
                    specs.push((
                        format!("{prefix}.lora_B.weight"),
                        "F32",
                        vec![out_f, rank],
                        4,
                    ));
                }
            }
        }
        specs
    }

    fn micro_base_config(layers: usize, interval: usize) -> Value {
        serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "num_hidden_layers": layers,
                "full_attention_interval": interval,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "attn_output_gate": true,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.5
                }
            }
        })
    }

    #[test]
    fn validates_synthetic_pi_layout_against_official_qwen38_config() {
        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().join("base");
        let adapter_dir = dir.path().join("adapter");
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::create_dir_all(&adapter_dir).unwrap();

        let base_cfg_path = base_dir.join("config.json");
        std::fs::write(&base_cfg_path, QWEN38_CONFIG_TEXT.trim_end_matches('\n')).unwrap();
        let base_sha = stream_sha256_hex(&base_cfg_path).unwrap();
        assert_eq!(base_sha, QWEN38_PI_BASE_CONFIG_SHA256);

        let adapter_cfg_path = adapter_dir.join("adapter_config.json");
        let adapter_weights_path = adapter_dir.join("adapter_model.safetensors");
        std::fs::write(
            &adapter_cfg_path,
            pi_adapter_config_json(QWEN38_PI_BASE_MODEL_ID),
        )
        .unwrap();

        let owned_specs = build_pi_tensor_specs(32);
        assert_eq!(owned_specs.len(), 512);
        let borrowed: Vec<(&str, &str, Vec<usize>, u64)> = owned_specs
            .iter()
            .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), *b))
            .collect();
        // Use sparse file sizing so the 512-tensor header and offset check mirrors the exact
        // 637,610,624-byte layout without allocating/writing 600+ MiB of zeros in tests.
        write_synthetic_safetensors(&adapter_weights_path, &borrowed, None).unwrap();

        let expected_cfg_sha = stream_sha256_hex(&adapter_cfg_path).unwrap();
        let expected_wts_sha = stream_sha256_hex(&adapter_weights_path).unwrap();
        let expected_digest =
            canonical_adapter_digest(&expected_cfg_sha, &expected_wts_sha).unwrap();

        let spec = LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref())
            .with_expected_base_model(QWEN38_PI_BASE_MODEL_ID)
            .with_expected_base_config_sha256(QWEN38_PI_BASE_CONFIG_SHA256)
            .with_expected_digest(&expected_digest);
        let load_spec =
            LoadSpec::dense(base_dir.to_string_lossy().as_ref()).with_adapter_spec(spec);

        let validated = validate_qwen_adapter_load(&load_spec).unwrap().unwrap();
        assert_eq!(validated.identity.mapped_projection_count, 256);
        assert_eq!(validated.identity.tensor_count, 512);
        assert_eq!(validated.identity.default_rank, 32);
        assert_eq!(validated.identity.default_lora_alpha, 64.0);
        assert_eq!(validated.identity.default_scale, 2.0);
        assert!(!validated.identity.use_rslora);
        assert_eq!(
            validated.identity.base_config_sha256,
            QWEN38_PI_BASE_CONFIG_SHA256
        );
        assert_eq!(validated.identity.adapter_digest, expected_digest);
        // Deterministic `(layer, projection)` ordering checks:
        assert_eq!(validated.projections[0].layer, 0);
        assert_eq!(
            validated.projections[0].projection,
            QwenLoraProjection::MlpGateProj
        );
        let q3 = validated
            .projections
            .iter()
            .find(|p| p.layer == 3 && p.projection == QwenLoraProjection::SelfAttnQProj)
            .unwrap();
        assert_eq!((q3.out_features, q3.in_features), (12288, 5120));
        assert_eq!(q3.scale, 2.0);
        assert_eq!(
            validated.identity.adapter_weight_bytes,
            (64 * 3 * (32 * 5120 + 17408 * 32)
                + 16 * (32 * 5120
                    + 12288 * 32
                    + 2 * (32 * 5120 + 1024 * 32)
                    + 32 * 6144
                    + 5120 * 32)) as u64
                * 4
        );
        assert_eq!(validated.identity.adapter_weight_bytes, 637_534_208);
    }

    #[test]
    fn validates_linear_attention_targets_rslora_and_flat_config_with_default_suffix() {
        let dir = tempfile::tempdir().unwrap();
        let mut flat_cfg = micro_base_config(4, 4)["text_config"].clone();
        flat_cfg["architectures"] = serde_json::json!(["Qwen3_5ForCausalLM"]);
        let base_cfg_path = dir.path().join("base_config.json");
        std::fs::write(&base_cfg_path, flat_cfg.to_string()).unwrap();

        let adapter_dir = dir.path().join("adapter");
        std::fs::create_dir_all(&adapter_dir).unwrap();
        let adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": "custom/qwen38-micro",
            "r": 4,
            "lora_alpha": 8.0,
            "use_rslora": true,
            "bias": "none",
            "target_modules": [
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "out_proj",
                "gate_proj"
            ],
            "rank_pattern": {"layers.0.linear_attn.in_proj_a": 2},
            "alpha_pattern": {"in_proj_a": 4.0}
        });
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            adapter_cfg.to_string(),
        )
        .unwrap();

        // Linear layers 0, 1, 2 get the 5 linear_attn projections; all 4 layers get gate_proj.
        let mut specs = Vec::new();
        for layer in 0..4 {
            let prefix = format!("model.layers.{layer}.mlp.gate_proj");
            specs.push((
                format!("{prefix}.lora_A.default.weight"),
                "BF16",
                vec![4, 16],
                2,
            ));
            specs.push((
                format!("{prefix}.lora_B.default.weight"),
                "BF16",
                vec![32, 4],
                2,
            ));
            if layer < 3 {
                for (name, out_f, in_f, rank) in [
                    ("linear_attn.in_proj_qkv", 32usize, 16usize, 4usize),
                    ("linear_attn.in_proj_z", 16, 16, 4),
                    (
                        "linear_attn.in_proj_a",
                        4,
                        16,
                        if layer == 0 { 2 } else { 4 },
                    ),
                    ("linear_attn.in_proj_b", 4, 16, 4),
                    ("linear_attn.out_proj", 16, 16, 4),
                ] {
                    let p = format!("model.layers.{layer}.{name}");
                    specs.push((format!("{p}.lora_A.weight"), "F16", vec![rank, in_f], 2));
                    specs.push((format!("{p}.lora_B.weight"), "F16", vec![out_f, rank], 2));
                }
            }
        }
        let borrowed: Vec<(&str, &str, Vec<usize>, u64)> = specs
            .iter()
            .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), *b))
            .collect();
        write_synthetic_safetensors(
            &adapter_dir.join("adapter_model.safetensors"),
            &borrowed,
            None,
        )
        .unwrap();

        let validated = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap();
        assert_eq!(validated.identity.mapped_projection_count, 3 * 5 + 4);
        assert_eq!(validated.identity.default_scale, 8.0 / 4.0f64.sqrt());
        let l0_a = validated
            .projections
            .iter()
            .find(|p| p.layer == 0 && p.projection == QwenLoraProjection::LinearAttnInProjA)
            .unwrap();
        assert_eq!(l0_a.rank, 2);
        assert_eq!(l0_a.lora_alpha, 4.0);
        assert!((l0_a.scale - 4.0 / 2.0f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn rejects_unsupported_peft_flags_and_configs_before_allocation() {
        for (mut patch_name, patch) in [
            ("wrong_peft_type", serde_json::json!({"peft_type": "IA3"})),
            (
                "wrong_task_type",
                serde_json::json!({"task_type": "SEQ_2_SEQ_LM"}),
            ),
            ("zero_rank", serde_json::json!({"r": 0})),
            ("zero_alpha", serde_json::json!({"lora_alpha": 0})),
            ("neg_alpha", serde_json::json!({"lora_alpha": -1.5})),
            ("use_dora", serde_json::json!({"use_dora": true})),
            ("use_qalora", serde_json::json!({"use_qalora": true})),
            (
                "fan_in_fan_out",
                serde_json::json!({"fan_in_fan_out": true}),
            ),
            ("lora_bias", serde_json::json!({"lora_bias": true})),
            ("bias_all", serde_json::json!({"bias": "all"})),
            (
                "modules_to_save",
                serde_json::json!({"modules_to_save": ["lm_head"]}),
            ),
            (
                "layers_to_transform",
                serde_json::json!({"layers_to_transform": [0, 1]}),
            ),
            (
                "layers_pattern",
                serde_json::json!({"layers_pattern": "layers"}),
            ),
            (
                "layer_replication",
                serde_json::json!({"layer_replication": [[0, 2]]}),
            ),
            (
                "target_parameters",
                serde_json::json!({"target_parameters": ["gate_up_proj"]}),
            ),
            (
                "trainable_token_indices",
                serde_json::json!({"trainable_token_indices": [1]}),
            ),
            (
                "alora_invocation_tokens",
                serde_json::json!({"alora_invocation_tokens": [10]}),
            ),
            (
                "arrow_config",
                serde_json::json!({"arrow_config": {"top_k": 2}}),
            ),
            (
                "corda_config",
                serde_json::json!({"corda_config": {"mode": "ipm"}}),
            ),
            (
                "eva_config",
                serde_json::json!({"eva_config": {"rho": 2.0}}),
            ),
            (
                "kasa_config",
                serde_json::json!({"kasa_config": {"rank": 4}}),
            ),
            (
                "lora_ga_config",
                serde_json::json!({"lora_ga_config": {"iters": 1}}),
            ),
            (
                "monteclora_config",
                serde_json::json!({"monteclora_config": {"n": 2}}),
            ),
            (
                "velora_config",
                serde_json::json!({"velora_config": {"subspace": 2}}),
            ),
            ("use_bdlora", serde_json::json!({"use_bdlora": true})),
            (
                "loftq_config",
                serde_json::json!({"loftq_config": {"loftq_bits": 4}}),
            ),
            (
                "ensure_weight_tying",
                serde_json::json!({"ensure_weight_tying": true}),
            ),
            (
                "empty_target_modules",
                serde_json::json!({"target_modules": []}),
            ),
            (
                "unknown_target_module",
                serde_json::json!({"target_modules": ["lm_head"]}),
            ),
        ] {
            let mut val: Value =
                serde_json::from_str(&pi_adapter_config_json(QWEN38_PI_BASE_MODEL_ID)).unwrap();
            let dst = val.as_object_mut().unwrap();
            for (k, v) in patch.as_object().unwrap() {
                dst.insert(k.clone(), v.clone());
            }
            let err = PeftLoraConfig::from_json_value(&val)
                .expect_err(&format!("case `{patch_name}` must be rejected"));
            let _ = &mut patch_name;
            assert!(!err.to_string().is_empty());
        }
    }

    #[test]
    fn validates_and_rejects_init_lora_weights_modes() {
        let base_cfg: Value =
            serde_json::from_str(&pi_adapter_config_json(QWEN38_PI_BASE_MODEL_ID)).unwrap();

        for valid_init in [
            Value::Null,
            Value::Bool(true),
            Value::Bool(false),
            Value::String("gaussian".into()),
            Value::String("orthogonal".into()),
        ] {
            let mut val = base_cfg.clone();
            val.as_object_mut()
                .unwrap()
                .insert("init_lora_weights".into(), valid_init.clone());
            PeftLoraConfig::from_json_value(&val)
                .unwrap_or_else(|e| panic!("valid init_lora_weights {valid_init} failed: {e}"));
        }

        for unsupported_init in [
            Value::String("pissa".into()),
            Value::String("pissa_niter_4".into()),
            Value::String("olora".into()),
            Value::String("loftq".into()),
            Value::String("eva".into()),
            Value::String("corda".into()),
            Value::String("unknown".into()),
            serde_json::json!(42),
        ] {
            let mut val = base_cfg.clone();
            val.as_object_mut()
                .unwrap()
                .insert("init_lora_weights".into(), unsupported_init.clone());
            let err = PeftLoraConfig::from_json_value(&val).expect_err(&format!(
                "unsupported init_lora_weights {unsupported_init} must fail"
            ));
            assert!(
                matches!(err, Error::Unsupported(_)),
                "expected Error::Unsupported for {unsupported_init}, got {err:?}"
            );
        }
    }

    #[test]
    fn rejects_mismatched_base_quantized_bases_and_corrupt_or_incomplete_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().join("base");
        let adapter_dir = dir.path().join("adapter");
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::create_dir_all(&adapter_dir).unwrap();

        let base_cfg = micro_base_config(2, 2);
        let base_cfg_path = base_dir.join("config.json");
        std::fs::write(&base_cfg_path, base_cfg.to_string()).unwrap();

        let cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": "Qwen/Qwen3.8-27B",
            "r": 2,
            "lora_alpha": 4,
            "use_rslora": false,
            "bias": "none",
            "target_modules": ["gate_proj"]
        });
        let adapter_cfg_path = adapter_dir.join("adapter_config.json");
        let adapter_wt_path = adapter_dir.join("adapter_model.safetensors");
        std::fs::write(&adapter_cfg_path, cfg.to_string()).unwrap();

        let valid_pair = vec![
            (
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight",
                "F32",
                vec![2, 16],
                4u64,
            ),
            (
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight",
                "F32",
                vec![32, 2],
                4u64,
            ),
            (
                "base_model.model.model.language_model.layers.1.mlp.gate_proj.lora_A.weight",
                "F32",
                vec![2, 16],
                4u64,
            ),
            (
                "base_model.model.model.language_model.layers.1.mlp.gate_proj.lora_B.weight",
                "F32",
                vec![32, 2],
                4u64,
            ),
        ];
        write_synthetic_safetensors(&adapter_wt_path, &valid_pair, None).unwrap();

        // 1. LoadSpec::quantize must fail closed.
        let q_spec = LoadSpec::dense(base_dir.to_string_lossy().as_ref())
            .with_adapter(adapter_dir.to_string_lossy().as_ref());
        let mut q4 = q_spec.clone();
        q4.quantize = Some(Quantize::Q4);
        assert!(matches!(
            validate_qwen_adapter_load(&q4),
            Err(Error::Unsupported(msg)) if msg.contains("dense unquantized")
        ));

        // 2. Mismatched expected_base_model / expected_base_config_sha256 / expected_digest fail.
        let spec = LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref())
            .with_expected_base_model("Qwen/Wrong-Model");
        assert!(validate_qwen_peft_adapter(&base_cfg_path, &spec, None).is_err());

        let spec = LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref())
            .with_expected_base_config_sha256("0".repeat(64));
        assert!(validate_qwen_peft_adapter(&base_cfg_path, &spec, None).is_err());

        let spec = LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref())
            .with_expected_digest(format!("sha256:{}", "f".repeat(64)));
        assert!(validate_qwen_peft_adapter(&base_cfg_path, &spec, None).is_err());

        // 3. Quantized / compressed base config.json is refused (root and nested text_config).
        for (scope_nested, key, val) in [
            (false, "quantization_config", serde_json::json!({"bits": 4})),
            (
                false,
                "compression_config",
                serde_json::json!({"format": "nvfp4"}),
            ),
            (false, "quant_method", serde_json::json!("awq")),
            (
                true,
                "compression_config",
                serde_json::json!({"format": "fp8"}),
            ),
            (true, "quant_method", serde_json::json!("gptq")),
        ] {
            let quant_base_path = dir.path().join("quant_config.json");
            let mut quant_cfg = base_cfg.clone();
            if scope_nested {
                quant_cfg["text_config"][key] = val;
            } else {
                quant_cfg[key] = val;
            }
            std::fs::write(&quant_base_path, quant_cfg.to_string()).unwrap();
            assert!(
                matches!(
                    validate_qwen_peft_adapter(
                        &quant_base_path,
                        &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
                        None
                    ),
                    Err(Error::Unsupported(ref msg)) if msg.contains(key)
                ),
                "expected Error::Unsupported mentioning `{key}` (nested={scope_nested})"
            );
        }

        // 4. Partial adaptation (missing layer 1) is rejected.
        write_synthetic_safetensors(&adapter_wt_path, &valid_pair[..2], None).unwrap();
        let err = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("incomplete"), "{err}");

        // 5. Orphan lora_A without lora_B is rejected.
        write_synthetic_safetensors(&adapter_wt_path, &valid_pair[..3], None).unwrap();
        let err = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("orphan"), "{err}");

        // 6. Shape mismatch is rejected.
        let mut bad_shape = valid_pair.clone();
        bad_shape[0].2 = vec![2, 999];
        write_synthetic_safetensors(&adapter_wt_path, &bad_shape, None).unwrap();
        let err = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("shape mismatch"), "{err}");

        // 7. Extra unmapped tensor key is rejected.
        let mut extra = valid_pair.clone();
        extra.push(("model.embed_tokens.lora_A.weight", "F32", vec![2, 16], 4));
        write_synthetic_safetensors(&adapter_wt_path, &extra, None).unwrap();
        assert!(validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None
        )
        .is_err());

        // 8. Unsupported dtype (I8) is rejected.
        let mut bad_dtype = valid_pair.clone();
        bad_dtype[0].1 = "I8";
        bad_dtype[0].3 = 1;
        write_synthetic_safetensors(&adapter_wt_path, &bad_dtype, None).unwrap();
        assert!(matches!(
            validate_qwen_peft_adapter(
                &base_cfg_path,
                &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
                None
            ),
            Err(Error::Unsupported(msg)) if msg.contains("dtype")
        ));

        // 9. Wrong mixer layer (self_attn on LinearAttention layer 0) is rejected.
        let wrong_mixer = vec![
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                "F32",
                vec![2, 16],
                4u64,
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                "F32",
                vec![16, 2],
                4u64,
            ),
        ];
        write_synthetic_safetensors(&adapter_wt_path, &wrong_mixer, None).unwrap();
        let q_cfg = serde_json::json!({
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen3.8-27B",
            "r": 2,
            "lora_alpha": 4,
            "bias": "none",
            "target_modules": ["q_proj"]
        });
        std::fs::write(&adapter_cfg_path, q_cfg.to_string()).unwrap();
        let err = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mixer"), "{err}");

        // 10. Truncated safetensors payload beyond EOF is rejected before allocation.
        write_synthetic_safetensors(&adapter_wt_path, &valid_pair, Some(4)).unwrap();
        assert!(inspect_safetensors_header(&adapter_wt_path).is_err());

        // 11. Mixed-prefix A/B pairs and mismatched suffix variants (.default.weight vs .weight) fail closed.
        std::fs::write(&adapter_cfg_path, cfg.to_string()).unwrap();
        let mixed_prefix = vec![
            (
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight",
                "F32",
                vec![2, 16],
                4u64,
            ),
            (
                "model.layers.0.mlp.gate_proj.lora_B.weight",
                "F32",
                vec![32, 2],
                4u64,
            ),
            valid_pair[2].clone(),
            valid_pair[3].clone(),
        ];
        write_synthetic_safetensors(&adapter_wt_path, &mixed_prefix, None).unwrap();
        let err = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("mismatched module prefix"),
            "{err}"
        );

        let mixed_suffix = vec![
            (
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.default.weight",
                "F32",
                vec![2, 16],
                4u64,
            ),
            (
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight",
                "F32",
                vec![32, 2],
                4u64,
            ),
            valid_pair[2].clone(),
            valid_pair[3].clone(),
        ];
        write_synthetic_safetensors(&adapter_wt_path, &mixed_suffix, None).unwrap();
        let err = validate_qwen_peft_adapter(
            &base_cfg_path,
            &LlmAdapterSpec::from_source(adapter_dir.to_string_lossy().as_ref()),
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("mismatched adapter suffix variant"),
            "{err}"
        );
    }

    #[test]
    fn committed_compatibility_fixture_and_micro_reference_agree_with_contract() {
        let fixture_raw = include_str!("../../../../release/qwen38-lora-fixture.json");
        let fixture: Value = serde_json::from_str(fixture_raw).unwrap();
        assert_eq!(fixture["kind"], "qwen38-lora-compatibility-fixture");
        assert_eq!(fixture["base_model"]["repository"], QWEN38_PI_BASE_MODEL_ID);
        assert_eq!(fixture["base_model"]["revision"], QWEN38_PI_BASE_REVISION);
        assert_eq!(
            fixture["base_model"]["config_sha256"],
            QWEN38_PI_BASE_CONFIG_SHA256
        );
        assert_eq!(
            fixture["adapter"]["repository"],
            QWEN38_PI_ADAPTER_REPOSITORY
        );
        assert_eq!(fixture["adapter"]["revision"], QWEN38_PI_ADAPTER_REVISION);
        assert_eq!(
            fixture["adapter"]["files"]["adapter_config.json"]["sha256"],
            QWEN38_PI_ADAPTER_CONFIG_SHA256
        );
        assert_eq!(
            fixture["adapter"]["files"]["adapter_model.safetensors"]["sha256"],
            QWEN38_PI_ADAPTER_WEIGHTS_SHA256
        );
        let fixture_files = fixture["adapter"]["files"]
            .as_object()
            .expect("adapter.files must be an object");
        for (fname, meta) in fixture_files {
            let oid = meta["git_oid"]
                .as_str()
                .unwrap_or_else(|| panic!("missing git_oid for {fname}"));
            assert_eq!(
                oid.len(),
                40,
                "git_oid for {fname} must be 40 hex chars, got `{oid}`"
            );
            assert!(
                oid.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "git_oid for {fname} must be lowercase hex, got `{oid}`"
            );
        }

        let expected_pi_digest = canonical_adapter_digest(
            QWEN38_PI_ADAPTER_CONFIG_SHA256,
            QWEN38_PI_ADAPTER_WEIGHTS_SHA256,
        )
        .unwrap();
        assert_eq!(fixture["adapter"]["adapter_digest"], expected_pi_digest);

        let base_cfg_sha = {
            let mut hasher = Sha256::new();
            hasher.update(QWEN38_CONFIG_TEXT.trim_end_matches('\n').as_bytes());
            format!("{:x}", hasher.finalize())
        };
        assert_eq!(base_cfg_sha, QWEN38_PI_BASE_CONFIG_SHA256);
        let ref_cfg_sha = {
            let mut hasher = Sha256::new();
            hasher.update(QWEN38_CONFIG_TEXT.as_bytes());
            format!("{:x}", hasher.finalize())
        };
        assert_eq!(
            fixture["base_model"]["reference_config_sha256"],
            ref_cfg_sha
        );

        let peft_fixture_cfg =
            PeftLoraConfig::from_json_value(&fixture["adapter"]["peft_config"]).unwrap();
        assert_eq!(peft_fixture_cfg.r, 32);
        assert_eq!(peft_fixture_cfg.lora_alpha, 64.0);
        assert_eq!(peft_fixture_cfg.default_scale(), 2.0);
        assert!(!peft_fixture_cfg.use_rslora);

        let models_toml = include_str!("../../../../release/real-weight-models.toml");
        assert!(models_toml.contains("key = \"pi-qwen38-27b-adapter\""));
        assert!(models_toml.contains(QWEN38_PI_ADAPTER_REPOSITORY));
        assert!(models_toml.contains(QWEN38_PI_ADAPTER_REVISION));

        let licenses_raw =
            include_str!("../../../../release/model-weight-licenses-qwen38-lora.json");
        let licenses: Value = serde_json::from_str(licenses_raw).unwrap();
        assert_eq!(licenses["schema_version"], 3);
        assert_eq!(licenses["components"].as_array().unwrap().len(), 2);

        // Validate micro-reference base geometry and both reference LoRA cases through the contract.
        let micro_raw = include_str!("../../../../release/qwen38-lora-micro-reference.json");
        let micro: Value = serde_json::from_str(micro_raw).unwrap();
        let micro_geom = QwenAdapterGeometry::from_json_value(&micro["config"]).unwrap();
        assert_eq!(micro_geom.num_hidden_layers, 2);
        assert_eq!(micro_geom.rotary_dim(), 2);

        let dir = tempfile::tempdir().unwrap();
        let base_cfg_path = dir.path().join("config.json");
        std::fs::write(
            &base_cfg_path,
            serde_json::to_string(&micro["config"]).unwrap(),
        )
        .unwrap();

        for case_name in ["pi_style_lora", "all_projections_rslora"] {
            let case = &micro["adapters"][case_name];
            let case_dir = dir.path().join(case_name);
            std::fs::create_dir_all(&case_dir).unwrap();
            let acfg_path = case_dir.join("adapter_config.json");
            let awt_path = case_dir.join("adapter_model.safetensors");
            std::fs::write(
                &acfg_path,
                serde_json::to_string(&case["adapter_config"]).unwrap(),
            )
            .unwrap();

            let mut specs = Vec::new();
            for (k, tensor_val) in case["tensors"].as_object().unwrap() {
                let rows = tensor_val.as_array().unwrap();
                let cols = rows[0].as_array().unwrap().len();
                specs.push((k.as_str(), "F32", vec![rows.len(), cols], 4u64));
            }
            write_synthetic_safetensors(&awt_path, &specs, None).unwrap();

            let validated = validate_qwen_peft_adapter(
                &base_cfg_path,
                &LlmAdapterSpec::from_source(case_dir.to_string_lossy().as_ref()),
                None,
            )
            .unwrap();
            let resolved_rows = case["resolved"].as_array().unwrap();
            assert_eq!(validated.projections.len(), resolved_rows.len());
            for expected_row in resolved_rows {
                let target_layer = expected_row["layer"].as_u64().unwrap() as usize;
                let target_suffix = expected_row["suffix"].as_str().unwrap();
                let actual = validated
                    .projections
                    .iter()
                    .find(|p| {
                        p.layer == target_layer && p.projection.peft_suffix() == target_suffix
                    })
                    .expect("projection present in validated contract");
                assert_eq!(actual.rank, expected_row["rank"].as_u64().unwrap() as u32);
                assert_eq!(
                    actual.scale.to_bits(),
                    expected_row["scale"].as_f64().unwrap().to_bits()
                );
                assert_eq!(
                    actual.in_features,
                    expected_row["in_features"].as_u64().unwrap() as usize
                );
                assert_eq!(
                    actual.out_features,
                    expected_row["out_features"].as_u64().unwrap() as usize
                );
            }
        }
    }

    #[test]
    fn validate_qwen_adapter_load_routes_through_weights_source_when_source_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("model.gguf");
        std::fs::write(&gguf, b"gguf").unwrap();
        let gguf_spec = LoadSpec {
            weights_source: Some(crate::WeightsSource::File(gguf)),
            adapter: Some(LlmAdapterSpec::from_source(
                dir.path().to_string_lossy().as_ref(),
            )),
            ..LoadSpec::default()
        };
        assert!(gguf_spec.source.is_empty());
        let err = validate_qwen_adapter_load(&gguf_spec).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains("single-file GGUF")),
            "weights_source GGUF should hit GGUF refusal rather than empty-source error: {err}"
        );

        let base_dir = dir.path().join("base");
        std::fs::create_dir(&base_dir).unwrap();
        std::fs::write(
            base_dir.join("config.json"),
            r#"{"model_type":"llama","hidden_size":16}"#,
        )
        .unwrap();
        let dir_spec = LoadSpec {
            weights_source: Some(crate::WeightsSource::Dir(base_dir)),
            adapter: Some(LlmAdapterSpec::from_source(
                dir.path().to_string_lossy().as_ref(),
            )),
            ..LoadSpec::default()
        };
        assert!(dir_spec.source.is_empty());
        let err = validate_qwen_adapter_load(&dir_spec).unwrap_err();
        assert!(
            !err.to_string().contains("must not be empty"),
            "weights_source Dir should resolve base config.json rather than empty-source error: {err}"
        );
    }
}
