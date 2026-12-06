//! Gemma 4 dense (`google/gemma-4-31B-it`, `huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2`)
//! and Mixture-of-Experts (`google/gemma-4-26B-A4B-it`,
//! `huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated`) model descriptor and chat format.
//!
//! Tensor-free contract types shared by both `mlx-llm` and `candle-llm`:
//! - [`ImageSoftTokenBudget`]: the soft-token budgets accepted per image (and video frame) by the
//!   reference Gemma 4 image processor (`70`, `140`, `280`, `560`, `1120`).
//! - [`Gemma4Descriptor`]: parses Hugging Face `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM`
//!   configurations (`model_type: "gemma4"`), carrying decoder geometry, optional `enable_moe_block`
//!   expert settings ([`Gemma4MoeConfig`]), optional `gemma4_vision` tower settings
//!   ([`Gemma4VisionConfig`]), and special token ids — refusing unsupported values by name.
//! - [`Gemma4ChatTemplate`]: renders Gemma 4's canonical chat format as control vs data
//!   [`PromptSegment`](crate::template::PromptSegment)s so control-token strings in caller text
//!   encode as ordinary text.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::model_config::{
    parse_gemma4_rope_layer, BidirectionalAttention, Gemma4Config, LayerAttention,
    LayerAttentionType, ModelConfigError, RopeType,
};
use crate::tokenizer::Tokenizer;

pub mod chat;
#[cfg(test)]
mod tests;

pub use chat::Gemma4ChatTemplate;

/// Control tokens a Gemma 4 reply is split on: thinking channel delimiters (`<|channel>`,
/// `<channel|>`), tool-call delimiters (`<|tool_call>`, `<tool_call|>`), and the tool-call
/// string delimiter (`<|"|>`).
///
/// Published `tokenizer.json` files flag all of these as `special: true`, which would cause
/// `decode(..., true)` to strip them and lose channel / tool structure.
pub const REPLY_MARKERS: [&str; 5] = [
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
];

/// Load a Gemma 4 snapshot's `tokenizer.json`, preserving [`REPLY_MARKERS`] when skipping special
/// tokens and marking every `added_tokens` entry as structural so ordinary BPE text that spells a
/// marker cannot close thinking or hijack tool-call segmentation.
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file_with_markers(&dir.join("tokenizer.json"), &REPLY_MARKERS)
}

/// Soft-token budgets supported per image by the reference Gemma 4 image processor
/// (`transformers.models.gemma4.image_processing_gemma4._SUPPORTED_SOFT_TOKENS`).
pub const SUPPORTED_IMAGE_SOFT_TOKEN_BUDGETS: [u32; 5] = [70, 140, 280, 560, 1120];

/// Soft-token budget per image (or video frame) for Gemma 4 vision preprocessing.
///
/// The reference `Gemma4ImageProcessor` / `Gemma4VideoProcessor` accept strictly `(70, 140, 280,
/// 560, 1120)` soft tokens (`max_soft_tokens`). Constructing from any other count fails at the
/// contract boundary rather than silently rounding or truncating patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageSoftTokenBudget(u32);

impl ImageSoftTokenBudget {
    /// Minimum supported budget (`70` soft tokens — also the default per video frame).
    pub const B70: Self = Self(70);
    /// `140` soft tokens per image.
    pub const B140: Self = Self(140);
    /// `280` soft tokens per image (default for 31B and 26B-A4B).
    pub const B280: Self = Self(280);
    /// `560` soft tokens per image.
    pub const B560: Self = Self(560);
    /// Maximum supported budget (`1120` soft tokens per image).
    pub const B1120: Self = Self(1120);

    /// Every budget accepted by the reference processor, ascending.
    pub const SUPPORTED: [Self; 5] = [Self::B70, Self::B140, Self::B280, Self::B560, Self::B1120];
    /// Default image budget (`280`).
    pub const DEFAULT_IMAGE: Self = Self::B280;
    /// Default per-frame video budget (`70`).
    pub const DEFAULT_VIDEO_FRAME: Self = Self::B70;

    /// Validate a soft-token budget against [`SUPPORTED_IMAGE_SOFT_TOKEN_BUDGETS`].
    pub fn try_new(tokens: u32) -> Result<Self> {
        if SUPPORTED_IMAGE_SOFT_TOKEN_BUDGETS.contains(&tokens) {
            Ok(Self(tokens))
        } else {
            Err(Error::InvalidRequest(format!(
                "unsupported image_soft_token_budget `{tokens}`; expected one of 70, 140, 280, 560, 1120"
            )))
        }
    }

    /// Raw soft-token count (`70`, `140`, `280`, `560`, or `1120`).
    pub const fn tokens(self) -> u32 {
        self.0
    }

    /// Raw soft-token count as `usize`.
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl Default for ImageSoftTokenBudget {
    fn default() -> Self {
        Self::DEFAULT_IMAGE
    }
}

impl fmt::Display for ImageSoftTokenBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl TryFrom<u32> for ImageSoftTokenBudget {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self> {
        Self::try_new(value)
    }
}

impl TryFrom<usize> for ImageSoftTokenBudget {
    type Error = Error;

    fn try_from(value: usize) -> Result<Self> {
        let value = u32::try_from(value).map_err(|_| {
            Error::InvalidRequest(format!(
                "unsupported image_soft_token_budget `{value}`; expected one of 70, 140, 280, 560, 1120"
            ))
        })?;
        Self::try_new(value)
    }
}

impl FromStr for ImageSoftTokenBudget {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let tokens = s.trim().parse::<u32>().map_err(|_| {
            Error::InvalidRequest(format!(
                "unsupported image_soft_token_budget `{s}`; expected one of 70, 140, 280, 560, 1120"
            ))
        })?;
        Self::try_new(tokens)
    }
}

impl Serialize for ImageSoftTokenBudget {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ImageSoftTokenBudget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let tokens = u32::deserialize(deserializer)?;
        Self::try_new(tokens).map_err(serde::de::Error::custom)
    }
}

/// Mixture-of-Experts settings for Gemma 4 checkpoints with `enable_moe_block: true`
/// (`google/gemma-4-26B-A4B-it`, `huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated`).
///
/// Unlike Qwen2-MoE or DeepSeek-V2, Gemma 4 runs these routed experts in parallel with the dense
/// residual MLP block inside each decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4MoeConfig {
    /// Total number of routed experts (`num_experts`).
    pub num_experts: usize,
    /// Number of routed experts selected per token (`top_k_experts`).
    pub top_k_experts: usize,
    /// Inner width of each expert's gated MLP (`moe_intermediate_size`).
    pub moe_intermediate_size: i32,
}

/// Vision RoPE variant named by `vision_config.rope_parameters.rope_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4VisionRopeType {
    /// `"default"` — present in the published 31B and 26B-A4B configs (`rope_theta: 100.0`).
    Default,
    /// `"axial"` — default spelling in `transformers.Gemma4VisionConfig`.
    Axial,
}

/// Vision tower (`model_type: "gemma4_vision"`) configuration for `Gemma4ForConditionalGeneration`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4VisionConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub default_output_length: ImageSoftTokenBudget,
    pub rms_norm_eps: f32,
    pub rope_type: Gemma4VisionRopeType,
    pub rope_theta: f32,
    pub max_position_embeddings: i32,
    pub standardize: bool,
}

impl Gemma4VisionConfig {
    /// Pixel span of one pooled vision output token (`patch_size * pooling_kernel_size`).
    pub const fn patch_pixels(&self) -> usize {
        self.patch_size.saturating_mul(self.pooling_kernel_size)
    }

    /// Maximum raw input patches required for `budget` pooled output soft tokens.
    pub const fn max_patches_for(&self, budget: ImageSoftTokenBudget) -> usize {
        budget.as_usize().saturating_mul(
            self.pooling_kernel_size
                .saturating_mul(self.pooling_kernel_size),
        )
    }

    /// Whether the positional embedding table (`position_embedding_size`) accommodates `budget`.
    pub const fn supports_budget(&self, budget: ImageSoftTokenBudget) -> bool {
        self.max_patches_for(budget) <= self.position_embedding_size
    }

    /// Every reference soft-token budget this vision tower supports, ascending.
    pub fn supported_budgets(&self) -> Vec<ImageSoftTokenBudget> {
        ImageSoftTokenBudget::SUPPORTED
            .into_iter()
            .filter(|&b| self.supports_budget(b))
            .collect()
    }
}

/// Special token ids declared by a Gemma 4 checkpoint (`config.json` root and `text_config`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4SpecialTokens {
    pub bos_token_id: Option<i32>,
    pub eos_token_ids: Vec<i32>,
    pub pad_token_id: Option<i32>,
    pub boi_token_id: Option<i32>,
    pub image_token_id: Option<i32>,
    pub eoi_token_id: Option<i32>,
    pub video_token_id: Option<i32>,
    pub boa_token_id: Option<i32>,
    pub audio_token_id: Option<i32>,
    pub eoa_token_index: Option<i32>,
}

/// Language decoder geometry of a `model_type: "gemma4"` / `"gemma4_text"` checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4DecoderConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub vocab_size: i32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: i32,
    pub tie_word_embeddings: bool,
    pub final_logit_softcapping: Option<f32>,
    pub layer_types: Vec<LayerAttentionType>,
    pub sliding: LayerAttention,
    pub full: LayerAttention,
    pub bidirectional: Option<BidirectionalAttention>,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
}

/// Unified descriptor parsed from a `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM`
/// `config.json` (covering both dense 31B and MoE 26B-A4B across Google and huihui-ai releases).
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Descriptor {
    pub decoder: Gemma4DecoderConfig,
    pub moe: Option<Gemma4MoeConfig>,
    pub vision: Option<Gemma4VisionConfig>,
    pub tokens: Gemma4SpecialTokens,
}

impl Gemma4Descriptor {
    /// Parse a Gemma 4 `config.json` (`model_type: "gemma4"` / `"gemma4_text"`, or
    /// `architectures` starting with `"Gemma4"` other than `"Gemma4Unified"`).
    ///
    /// Returns `Ok(None)` for unrelated architectures (including `gemma4_unified`, which keeps its
    /// own unified parser). Refuses any unsupported Gemma 4 field value by name.
    pub fn from_json(top: &Value) -> std::result::Result<Option<Self>, ModelConfigError> {
        if !is_gemma4_family(top) {
            return Ok(None);
        }
        parse_descriptor(top).map(Some)
    }

    /// Build the [`Gemma4Config`] layer-attention + MoE + vision bundle stored on backend
    /// `ModelConfig::gemma4`.
    pub fn to_gemma4_config(&self) -> Gemma4Config {
        Gemma4Config {
            layer_types: self.decoder.layer_types.clone(),
            sliding: self.decoder.sliding,
            full: self.decoder.full,
            bidirectional: self.decoder.bidirectional,
            num_kv_shared_layers: self.decoder.num_kv_shared_layers,
            use_double_wide_mlp: self.decoder.use_double_wide_mlp,
            moe: self.moe,
            vision: self.vision.clone(),
        }
    }
}

fn is_gemma4_family(top: &Value) -> bool {
    let text = top.get("text_config");
    let has_unified = |cfg: &Value| {
        cfg.get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| {
                let s = s.to_lowercase();
                s.contains("gemma4_unified") || s.contains("gemma4unified")
            })
            || cfg
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().filter_map(Value::as_str).any(|s| {
                        let s = s.to_lowercase();
                        s.contains("gemma4_unified") || s.contains("gemma4unified")
                    })
                })
    };
    if has_unified(top) || text.is_some_and(has_unified) {
        return false;
    }

    let names_gemma4 = |cfg: &Value| {
        cfg.get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| {
                s.eq_ignore_ascii_case("gemma4") || s.eq_ignore_ascii_case("gemma4_text")
            })
            || cfg
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|s| s.to_lowercase().contains("gemma4"))
                })
    };
    names_gemma4(top) || text.is_some_and(names_gemma4)
}

fn unsupported(field: &str, value: &Value, reason: &str) -> ModelConfigError {
    ModelConfigError::Unsupported(format!(
        "gemma4: unsupported `{field}` = {value} ({reason})"
    ))
}

fn missing(field: &str) -> ModelConfigError {
    ModelConfigError::Config(format!("gemma4: config.json missing `{field}`"))
}

fn pos_i32(
    obj: &Value,
    field: &str,
    prefix: &str,
) -> std::result::Result<Option<i32>, ModelConfigError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let qualified = qualified_name(prefix, field);
    let n = val
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| unsupported(&qualified, val, "expected a positive integer"))?;
    Ok(Some(n))
}

fn req_pos_i32(
    obj: &Value,
    field: &str,
    prefix: &str,
) -> std::result::Result<i32, ModelConfigError> {
    let qualified = qualified_name(prefix, field);
    pos_i32(obj, field, prefix)?.ok_or_else(|| missing(&qualified))
}

fn nonneg_i32(
    obj: &Value,
    field: &str,
    prefix: &str,
) -> std::result::Result<Option<i32>, ModelConfigError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let qualified = qualified_name(prefix, field);
    let n = val
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|&n| n >= 0)
        .ok_or_else(|| unsupported(&qualified, val, "expected a non-negative integer"))?;
    Ok(Some(n))
}

fn pos_f32(
    obj: &Value,
    field: &str,
    prefix: &str,
) -> std::result::Result<Option<f32>, ModelConfigError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let qualified = qualified_name(prefix, field);
    let f = val
        .as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or_else(|| unsupported(&qualified, val, "expected a positive finite number"))?;
    Ok(Some(f))
}

fn bool_opt(
    obj: &Value,
    field: &str,
    default: bool,
    prefix: &str,
) -> std::result::Result<bool, ModelConfigError> {
    let Some(val) = obj.get(field) else {
        return Ok(default);
    };
    if val.is_null() {
        return Ok(default);
    }
    let qualified = qualified_name(prefix, field);
    val.as_bool()
        .ok_or_else(|| unsupported(&qualified, val, "expected a boolean"))
}

fn assert_activation(obj: &Value, prefix: &str) -> std::result::Result<(), ModelConfigError> {
    for key in ["hidden_activation", "hidden_act"] {
        if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
            let qualified = qualified_name(prefix, key);
            if val.as_str() != Some("gelu_pytorch_tanh") {
                return Err(unsupported(
                    &qualified,
                    val,
                    "Gemma 4 uses `\"gelu_pytorch_tanh\"`",
                ));
            }
        }
    }
    Ok(())
}

fn qualified_name(prefix: &str, field: &str) -> String {
    if prefix.is_empty() {
        field.to_string()
    } else {
        format!("{prefix}.{field}")
    }
}

fn parse_descriptor(top: &Value) -> std::result::Result<Gemma4Descriptor, ModelConfigError> {
    if let Some(tc) = top.get("text_config").filter(|v| !v.is_null()) {
        if !tc.is_object() {
            return Err(unsupported("text_config", tc, "expected a JSON object"));
        }
    }
    let has_text_config = top.get("text_config").is_some_and(Value::is_object);
    let text = top
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(top);
    let text_prefix = if has_text_config { "text_config" } else { "" };

    if has_text_config {
        if let Some(mt) = top.get("model_type").filter(|v| !v.is_null()) {
            if mt.as_str() != Some("gemma4") {
                return Err(unsupported(
                    "model_type",
                    mt,
                    "expected `\"gemma4\"` for a VLM wrapper with `text_config`",
                ));
            }
        }
        if let Some(mt) = text.get("model_type").filter(|v| !v.is_null()) {
            if mt.as_str() != Some("gemma4_text") {
                return Err(unsupported(
                    "text_config.model_type",
                    mt,
                    "expected `\"gemma4_text\"`",
                ));
            }
        }
    } else if let Some(mt) = text.get("model_type").filter(|v| !v.is_null()) {
        if !matches!(mt.as_str(), Some("gemma4" | "gemma4_text")) {
            return Err(unsupported(
                "model_type",
                mt,
                "expected `\"gemma4\"` or `\"gemma4_text\"`",
            ));
        }
    }

    if let Some(audio) = top
        .get("audio_config")
        .filter(|v| !v.is_null())
        .or_else(|| text.get("audio_config").filter(|v| !v.is_null()))
    {
        return Err(unsupported(
            "audio_config",
            audio,
            "`gemma4_audio` conformer is not supported",
        ));
    }

    assert_activation(text, text_prefix)?;
    if bool_opt(text, "attention_bias", false, text_prefix)? {
        return Err(unsupported(
            &qualified_name(text_prefix, "attention_bias"),
            &text["attention_bias"],
            "Gemma 4 attention projections carry no bias",
        ));
    }
    if let Some(softcap) = text.get("attn_logit_softcapping").filter(|v| !v.is_null()) {
        return Err(unsupported(
            &qualified_name(text_prefix, "attn_logit_softcapping"),
            softcap,
            "Gemma 4 does not use attention logit soft-capping",
        ));
    }

    if let Some(ple) = text
        .get("hidden_size_per_layer_input")
        .filter(|v| !v.is_null())
    {
        let qualified = qualified_name(text_prefix, "hidden_size_per_layer_input");
        if ple.as_i64() != Some(0) {
            return Err(unsupported(
                &qualified,
                ple,
                "per-layer input embeddings (`hidden_size_per_layer_input != 0`) are not supported",
            ));
        }
    }

    let hidden_size = req_pos_i32(text, "hidden_size", text_prefix)?;
    let intermediate_size = req_pos_i32(text, "intermediate_size", text_prefix)?;
    let num_layers_i32 = req_pos_i32(text, "num_hidden_layers", text_prefix)?;
    let num_layers = num_layers_i32 as usize;
    let num_attention_heads = req_pos_i32(text, "num_attention_heads", text_prefix)?;
    let vocab_size = req_pos_i32(text, "vocab_size", text_prefix)?;

    let num_kv_heads = match pos_i32(text, "num_key_value_heads", text_prefix)? {
        Some(kv) => {
            if num_attention_heads % kv != 0 {
                return Err(unsupported(
                    &qualified_name(text_prefix, "num_key_value_heads"),
                    &text["num_key_value_heads"],
                    &format!("must divide num_attention_heads ({num_attention_heads})"),
                ));
            }
            kv
        }
        None => num_attention_heads,
    };

    let head_dim = match pos_i32(text, "head_dim", text_prefix)? {
        Some(hd) => {
            if hd % 2 != 0 {
                return Err(unsupported(
                    &qualified_name(text_prefix, "head_dim"),
                    &text["head_dim"],
                    "must be even for RoPE",
                ));
            }
            hd
        }
        None => {
            if hidden_size % num_attention_heads != 0 {
                return Err(unsupported(
                    &qualified_name(text_prefix, "hidden_size"),
                    &text["hidden_size"],
                    &format!("must be divisible by num_attention_heads ({num_attention_heads}) when `head_dim` is absent"),
                ));
            }
            let hd = hidden_size / num_attention_heads;
            if hd % 2 != 0 {
                return Err(unsupported(
                    &qualified_name(text_prefix, "head_dim"),
                    &Value::from(hd),
                    "derived head_dim must be even for RoPE",
                ));
            }
            hd
        }
    };

    let rms_norm_eps = pos_f32(text, "rms_norm_eps", text_prefix)?.unwrap_or(1e-6);
    let max_position_embeddings =
        pos_i32(text, "max_position_embeddings", text_prefix)?.unwrap_or(0);
    let tie_word_embeddings = match text.get("tie_word_embeddings").filter(|v| !v.is_null()) {
        Some(v) => v.as_bool().ok_or_else(|| {
            unsupported(
                &qualified_name(text_prefix, "tie_word_embeddings"),
                v,
                "expected a boolean",
            )
        })?,
        None => bool_opt(top, "tie_word_embeddings", true, "")?,
    };
    let final_logit_softcapping = pos_f32(text, "final_logit_softcapping", text_prefix)?;

    let bidirectional = match text.get("use_bidirectional_attention") {
        None => Some(BidirectionalAttention::Vision),
        Some(Value::Null) => None,
        Some(val) => match val.as_str() {
            Some("vision") => Some(BidirectionalAttention::Vision),
            Some("all") => Some(BidirectionalAttention::All),
            _ => {
                return Err(unsupported(
                    &qualified_name(text_prefix, "use_bidirectional_attention"),
                    val,
                    "expected `\"vision\"`, `\"all\"`, or null",
                ))
            }
        },
    };
    let raw_window = pos_i32(text, "sliding_window", text_prefix)?.unwrap_or(1024);
    let sliding_window = if bidirectional == Some(BidirectionalAttention::All) {
        raw_window / 2 + 1
    } else {
        raw_window
    };

    let k_eq_v = bool_opt(text, "attention_k_eq_v", false, text_prefix)?;
    let global_head_dim = pos_i32(text, "global_head_dim", text_prefix)?.unwrap_or(512);
    if global_head_dim % 2 != 0 {
        return Err(unsupported(
            &qualified_name(text_prefix, "global_head_dim"),
            &text["global_head_dim"],
            "must be even for RoPE",
        ));
    }
    let global_kv_heads = match pos_i32(text, "num_global_key_value_heads", text_prefix)? {
        Some(kv) => {
            if num_attention_heads % kv != 0 {
                return Err(unsupported(
                    &qualified_name(text_prefix, "num_global_key_value_heads"),
                    &text["num_global_key_value_heads"],
                    &format!("must divide num_attention_heads ({num_attention_heads})"),
                ));
            }
            if k_eq_v {
                kv
            } else {
                num_kv_heads
            }
        }
        None => num_kv_heads,
    };

    let layer_types = parse_text_layer_types(text, num_layers, text_prefix)?;
    let num_kv_shared_layers = match nonneg_i32(text, "num_kv_shared_layers", text_prefix)? {
        None => 0,
        Some(n) => {
            let n = n as usize;
            if n >= num_layers {
                return Err(unsupported(
                    &qualified_name(text_prefix, "num_kv_shared_layers"),
                    &text["num_kv_shared_layers"],
                    &format!(
                        "must be less than num_hidden_layers ({num_layers}) so donor layers exist"
                    ),
                ));
            }
            if n > 0 && n < num_layers {
                let first_shared = num_layers - n;
                for &tail_kind in &layer_types[first_shared..] {
                    if !layer_types[..first_shared].contains(&tail_kind) {
                        return Err(unsupported(
                            &qualified_name(text_prefix, "num_kv_shared_layers"),
                            &text["num_kv_shared_layers"],
                            &format!(
                                "no pre-sharing donor layer has attention type `{}`",
                                tail_kind.as_str()
                            ),
                        ));
                    }
                }
            }
            n
        }
    };
    let use_double_wide_mlp = bool_opt(text, "use_double_wide_mlp", false, text_prefix)?;

    if let Some(rp) = text.get("rope_parameters").filter(|v| !v.is_null()) {
        let Some(obj) = rp.as_object() else {
            return Err(unsupported(
                &qualified_name(text_prefix, "rope_parameters"),
                rp,
                "expected an object keyed by `sliding_attention` / `full_attention`",
            ));
        };
        for key in obj.keys() {
            if key != "sliding_attention" && key != "full_attention" {
                return Err(unsupported(
                    &qualified_name(text_prefix, &format!("rope_parameters.{key}")),
                    &obj[key],
                    "expected `sliding_attention` or `full_attention`",
                ));
            }
        }
    }
    let (sliding_rope, sliding_theta, sliding_partial, sliding_factor) = parse_gemma4_rope_layer(
        text,
        LayerAttentionType::Sliding,
        10_000.0,
        RopeType::Default,
        1.0,
        true,
    )?;
    let (full_rope, full_theta, full_partial, full_factor) = parse_gemma4_rope_layer(
        text,
        LayerAttentionType::Full,
        1_000_000.0,
        RopeType::Proportional,
        0.25,
        true,
    )?;

    let moe = parse_moe(text, text_prefix)?;
    let vision = parse_vision(top)?;
    let tokens = parse_special_tokens(top, text, vision.is_some())?;

    Ok(Gemma4Descriptor {
        decoder: Gemma4DecoderConfig {
            hidden_size,
            intermediate_size,
            num_hidden_layers: num_layers,
            num_attention_heads,
            vocab_size,
            rms_norm_eps,
            max_position_embeddings,
            tie_word_embeddings,
            final_logit_softcapping,
            layer_types,
            sliding: LayerAttention {
                head_dim,
                num_kv_heads,
                rope_type: sliding_rope,
                rope_theta: sliding_theta,
                partial_rotary_factor: sliding_partial,
                rope_factor: sliding_factor,
                sliding_window: Some(sliding_window),
                k_eq_v: false,
            },
            full: LayerAttention {
                head_dim: global_head_dim,
                num_kv_heads: global_kv_heads,
                rope_type: full_rope,
                rope_theta: full_theta,
                partial_rotary_factor: full_partial,
                rope_factor: full_factor,
                sliding_window: None,
                k_eq_v,
            },
            bidirectional,
            num_kv_shared_layers,
            use_double_wide_mlp,
        },
        moe,
        vision,
        tokens,
    })
}

fn parse_text_layer_types(
    text: &Value,
    num_layers: usize,
    prefix: &str,
) -> std::result::Result<Vec<LayerAttentionType>, ModelConfigError> {
    let Some(explicit) = text.get("layer_types").filter(|v| !v.is_null()) else {
        return Ok(Gemma4Config::resolve_layer_types(num_layers, None));
    };
    let qualified = qualified_name(prefix, "layer_types");
    let arr = explicit
        .as_array()
        .ok_or_else(|| unsupported(&qualified, explicit, "expected an array of layer types"))?;
    if arr.len() != num_layers {
        return Err(unsupported(
            &qualified,
            &Value::from(arr.len()),
            &format!("expected {num_layers} entries matching num_hidden_layers"),
        ));
    }
    let mut out = Vec::with_capacity(num_layers);
    for (i, item) in arr.iter().enumerate() {
        let Some(kind) = item.as_str().and_then(LayerAttentionType::parse) else {
            return Err(unsupported(
                &format!("{qualified}[{i}]"),
                item,
                "expected `\"sliding_attention\"` or `\"full_attention\"`",
            ));
        };
        out.push(kind);
    }
    if let Some(last) = out.last_mut() {
        *last = LayerAttentionType::Full;
    }
    Ok(out)
}

fn parse_moe(
    text: &Value,
    prefix: &str,
) -> std::result::Result<Option<Gemma4MoeConfig>, ModelConfigError> {
    if let Some(tok) = text.get("num_experts_per_tok").filter(|v| !v.is_null()) {
        return Err(unsupported(
            &qualified_name(prefix, "num_experts_per_tok"),
            tok,
            "Gemma 4 MoE uses `top_k_experts`, not `num_experts_per_tok`",
        ));
    }
    let enable = bool_opt(text, "enable_moe_block", false, prefix)?;
    if !enable {
        for key in [
            "num_experts",
            "top_k_experts",
            "moe_intermediate_size",
            "expert_intermediate_size",
        ] {
            if let Some(val) = text.get(key).filter(|v| !v.is_null()) {
                return Err(unsupported(
                    &qualified_name(prefix, key),
                    val,
                    "expert parameters must be null when `enable_moe_block` is false",
                ));
            }
        }
        return Ok(None);
    }
    if let Some(val) = text
        .get("expert_intermediate_size")
        .filter(|v| !v.is_null())
    {
        return Err(unsupported(
            &qualified_name(prefix, "expert_intermediate_size"),
            val,
            "Gemma 4 MoE uses `moe_intermediate_size` when `enable_moe_block` is true",
        ));
    }
    let num_experts = req_pos_i32(text, "num_experts", prefix)? as usize;
    let top_k_experts = req_pos_i32(text, "top_k_experts", prefix)? as usize;
    if top_k_experts > num_experts {
        return Err(unsupported(
            &qualified_name(prefix, "top_k_experts"),
            &text["top_k_experts"],
            &format!("exceeds num_experts ({num_experts})"),
        ));
    }
    let moe_intermediate_size = req_pos_i32(text, "moe_intermediate_size", prefix)?;
    Ok(Some(Gemma4MoeConfig {
        num_experts,
        top_k_experts,
        moe_intermediate_size,
    }))
}

fn parse_budget_field(
    obj: &Value,
    field: &str,
    prefix: &str,
) -> std::result::Result<Option<ImageSoftTokenBudget>, ModelConfigError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let qualified = qualified_name(prefix, field);
    let raw = val
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| unsupported(&qualified, val, "expected one of 70, 140, 280, 560, 1120"))?;
    ImageSoftTokenBudget::try_new(raw)
        .map(Some)
        .map_err(|_| unsupported(&qualified, val, "expected one of 70, 140, 280, 560, 1120"))
}

fn parse_vision(top: &Value) -> std::result::Result<Option<Gemma4VisionConfig>, ModelConfigError> {
    let Some(vc) = top.get("vision_config").filter(|v| !v.is_null()) else {
        if let Some(orphan) = top
            .get("vision_soft_tokens_per_image")
            .filter(|v| !v.is_null())
        {
            return Err(unsupported(
                "vision_soft_tokens_per_image",
                orphan,
                "`vision_soft_tokens_per_image` requires a non-null `vision_config`",
            ));
        }
        return Ok(None);
    };
    if !vc.is_object() {
        return Err(unsupported("vision_config", vc, "expected a JSON object"));
    }
    let prefix = "vision_config";
    match vc.get("model_type").and_then(Value::as_str) {
        Some("gemma4_vision") => {}
        Some(_) => {
            return Err(unsupported(
                "vision_config.model_type",
                &vc["model_type"],
                "expected `\"gemma4_vision\"`",
            ))
        }
        None => return Err(missing("vision_config.model_type")),
    }
    assert_activation(vc, prefix)?;
    if bool_opt(vc, "attention_bias", false, prefix)? {
        return Err(unsupported(
            "vision_config.attention_bias",
            &vc["attention_bias"],
            "gemma4_vision attention has no bias",
        ));
    }
    if bool_opt(vc, "use_clipped_linears", false, prefix)? {
        return Err(unsupported(
            "vision_config.use_clipped_linears",
            &vc["use_clipped_linears"],
            "clipped vision linear layers are not supported",
        ));
    }
    let standardize = bool_opt(vc, "standardize", false, prefix)?;

    let hidden_size = req_pos_i32(vc, "hidden_size", prefix)?;
    let intermediate_size = req_pos_i32(vc, "intermediate_size", prefix)?;
    let num_hidden_layers = req_pos_i32(vc, "num_hidden_layers", prefix)? as usize;
    let num_attention_heads = req_pos_i32(vc, "num_attention_heads", prefix)?;
    let num_key_value_heads = match pos_i32(vc, "num_key_value_heads", prefix)? {
        Some(kv) => {
            if num_attention_heads % kv != 0 {
                return Err(unsupported(
                    "vision_config.num_key_value_heads",
                    &vc["num_key_value_heads"],
                    &format!(
                        "must divide vision_config.num_attention_heads ({num_attention_heads})"
                    ),
                ));
            }
            kv
        }
        None => num_attention_heads,
    };
    let head_dim = req_pos_i32(vc, "head_dim", prefix)?;
    if head_dim % 2 != 0 {
        return Err(unsupported(
            "vision_config.head_dim",
            &vc["head_dim"],
            "must be even for 2D RoPE",
        ));
    }
    if let Some(ghd) = pos_i32(vc, "global_head_dim", prefix)? {
        if ghd != head_dim {
            return Err(unsupported(
                "vision_config.global_head_dim",
                &vc["global_head_dim"],
                &format!("must equal vision_config.head_dim ({head_dim})"),
            ));
        }
    }
    let patch_size = req_pos_i32(vc, "patch_size", prefix)? as usize;
    let pooling_kernel_size = req_pos_i32(vc, "pooling_kernel_size", prefix)? as usize;
    let position_embedding_size = req_pos_i32(vc, "position_embedding_size", prefix)? as usize;

    let from_vision = parse_budget_field(vc, "default_output_length", prefix)?;
    let from_top = parse_budget_field(top, "vision_soft_tokens_per_image", "")?;
    if let (Some(a), Some(b)) = (from_vision, from_top) {
        if a != b {
            return Err(unsupported(
                "vision_soft_tokens_per_image",
                &top["vision_soft_tokens_per_image"],
                &format!("disagrees with vision_config.default_output_length ({a})"),
            ));
        }
    }
    let default_output_length = from_vision
        .or(from_top)
        .unwrap_or(ImageSoftTokenBudget::DEFAULT_IMAGE);
    let pooled_patches = pooling_kernel_size
        .checked_mul(pooling_kernel_size)
        .and_then(|kk| default_output_length.as_usize().checked_mul(kk));
    let patch_span = patch_size.checked_mul(pooling_kernel_size);
    let (Some(required_patches), Some(_)) = (pooled_patches, patch_span) else {
        return Err(unsupported(
            "vision_config.pooling_kernel_size",
            &vc["pooling_kernel_size"],
            "overflows vision patch geometry calculations",
        ));
    };
    if required_patches > position_embedding_size {
        return Err(unsupported(
            "vision_config.position_embedding_size",
            &vc["position_embedding_size"],
            &format!(
                "must hold at least {required_patches} patches for default_output_length {default_output_length} and pooling_kernel_size {pooling_kernel_size}"
            ),
        ));
    }

    let rms_norm_eps = pos_f32(vc, "rms_norm_eps", prefix)?.unwrap_or(1e-6);
    let max_position_embeddings =
        pos_i32(vc, "max_position_embeddings", prefix)?.unwrap_or(131_072);
    let (rope_type, rope_theta) = parse_vision_rope(vc)?;

    Ok(Some(Gemma4VisionConfig {
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        patch_size,
        pooling_kernel_size,
        position_embedding_size,
        default_output_length,
        rms_norm_eps,
        rope_type,
        rope_theta,
        max_position_embeddings,
        standardize,
    }))
}

fn parse_vision_rope(
    vc: &Value,
) -> std::result::Result<(Gemma4VisionRopeType, f32), ModelConfigError> {
    let Some(rp) = vc.get("rope_parameters").filter(|v| !v.is_null()) else {
        return Ok((Gemma4VisionRopeType::Default, 100.0));
    };
    let Some(obj) = rp.as_object() else {
        return Err(unsupported(
            "vision_config.rope_parameters",
            rp,
            "expected a JSON object",
        ));
    };
    for (key, val) in obj {
        if !matches!(
            key.as_str(),
            "rope_type" | "rope_theta" | "factor" | "partial_rotary_factor"
        ) {
            return Err(unsupported(
                &format!("vision_config.rope_parameters.{key}"),
                val,
                "unsupported vision RoPE parameter",
            ));
        }
    }
    let rope_type = match rp.get("rope_type").filter(|v| !v.is_null()) {
        None => Gemma4VisionRopeType::Default,
        Some(val) => match val.as_str() {
            Some("default") => Gemma4VisionRopeType::Default,
            Some("axial") => Gemma4VisionRopeType::Axial,
            _ => {
                return Err(unsupported(
                    "vision_config.rope_parameters.rope_type",
                    val,
                    "expected `\"default\"` or `\"axial\"`",
                ))
            }
        },
    };
    let rope_theta = pos_f32(rp, "rope_theta", "vision_config.rope_parameters")?.unwrap_or(100.0);
    if let Some(factor) = pos_f32(rp, "factor", "vision_config.rope_parameters")? {
        if factor != 1.0 {
            return Err(unsupported(
                "vision_config.rope_parameters.factor",
                &rp["factor"],
                "vision 2D RoPE does not support factor scaling",
            ));
        }
    }
    if let Some(partial) = pos_f32(rp, "partial_rotary_factor", "vision_config.rope_parameters")? {
        if partial != 1.0 {
            return Err(unsupported(
                "vision_config.rope_parameters.partial_rotary_factor",
                &rp["partial_rotary_factor"],
                "vision 2D RoPE rotates all head dimensions",
            ));
        }
    }
    Ok((rope_type, rope_theta))
}

fn parse_eos_token_ids(
    top: &Value,
    text: &Value,
) -> std::result::Result<Vec<i32>, ModelConfigError> {
    let source = top
        .get("eos_token_id")
        .filter(|v| !v.is_null())
        .or_else(|| text.get("eos_token_id").filter(|v| !v.is_null()));
    let Some(val) = source else {
        return Ok(Vec::new());
    };
    match val {
        Value::Number(n) => {
            let id = n
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .filter(|&x| x >= 0)
                .ok_or_else(|| {
                    unsupported("eos_token_id", val, "expected non-negative token id")
                })?;
            Ok(vec![id])
        }
        Value::Array(arr) => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let id = item
                    .as_i64()
                    .and_then(|x| i32::try_from(x).ok())
                    .filter(|&x| x >= 0)
                    .ok_or_else(|| {
                        unsupported("eos_token_id", val, "expected non-negative token ids")
                    })?;
                ids.push(id);
            }
            if ids.is_empty() {
                return Err(unsupported("eos_token_id", val, "must not be empty"));
            }
            Ok(ids)
        }
        _ => Err(unsupported(
            "eos_token_id",
            val,
            "expected int or array of ints",
        )),
    }
}

fn parse_special_tokens(
    top: &Value,
    text: &Value,
    require_vision_tokens: bool,
) -> std::result::Result<Gemma4SpecialTokens, ModelConfigError> {
    let req_vis = |key: &str| -> std::result::Result<Option<i32>, ModelConfigError> {
        let val = nonneg_i32(top, key, "")?;
        if require_vision_tokens && val.is_none() {
            return Err(missing(key));
        }
        Ok(val)
    };
    Ok(Gemma4SpecialTokens {
        bos_token_id: nonneg_i32(top, "bos_token_id", "")?.or(nonneg_i32(
            text,
            "bos_token_id",
            "",
        )?),
        eos_token_ids: parse_eos_token_ids(top, text)?,
        pad_token_id: nonneg_i32(top, "pad_token_id", "")?.or(nonneg_i32(
            text,
            "pad_token_id",
            "",
        )?),
        boi_token_id: req_vis("boi_token_id")?,
        image_token_id: req_vis("image_token_id")?,
        eoi_token_id: req_vis("eoi_token_id")?,
        video_token_id: req_vis("video_token_id")?,
        boa_token_id: nonneg_i32(top, "boa_token_id", "")?,
        audio_token_id: nonneg_i32(top, "audio_token_id", "")?,
        eoa_token_index: nonneg_i32(top, "eoa_token_index", "")?,
    })
}
