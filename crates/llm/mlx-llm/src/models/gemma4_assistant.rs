//! Google Gemma 4 assistant draft model (`Gemma4AssistantForCausalLM`, SW-7411).
//!
//! Matches HuggingFace `transformers`' `Gemma4AssistantForCausalLM` forward pass and KV-sharing
//! contract:
//! - Input combines `[target_embed(last_token_id) * sqrt(backbone_hidden_size), last_hidden_state]`
//!   projected through `pre_projection` into the draft hidden width (`2 * backbone_hidden -> H`).
//! - The assistant holds **no self KV cache**. Every decoder layer attends over the target's shared
//!   `(K, V)` cache entries from the last non-KV-shared `sliding_attention` and `full_attention`
//!   layers, queried at constant `position_ids` across the `K` speculative draft steps.
//! - Attention queries pass through `q_norm` before rotary embedding (`default` RoPE on sliding
//!   layers, `proportional` RoPE on full layers) with `scale = 1.0`. Sliding-attention layers keep
//!   at most `sliding_window + 1` trailing valid keys (`abs(q_pos - kv_pos) <= sliding_window`).
//! - Output applies final RMSNorm followed by `post_projection` (next step's `last_hidden_state`)
//!   and the untied or tied `lm_head` (or centroid-routed `Gemma4AssistantMaskedEmbedder` when
//!   `use_ordered_embeddings == true`), without logit softcapping when `final_logit_softcapping`
//!   is absent.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use mlx_layers::MlxWeightSource as _;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{add, argpartition_axis, concatenate_axis, matmul, multiply, subtract, zeros};
use mlx_rs::{Array, Dtype};
use serde::Deserialize;

use core_llm::ComputePrecision;

use crate::config::{LayerAttentionType, ModelConfig};
use crate::error::{Error, Result};
use crate::models::llama::resolve_mlx_dtypes;
use crate::primitives::activation::{gelu_tanh, ActivationRole};
use crate::primitives::attention::{sdpa, AttnMask};
use crate::primitives::nn::{rms_norm, soft_cap};
use crate::primitives::projection::Projection;
use crate::primitives::rope::{apply_rope, Rope};
use crate::primitives::Weights;

/// Default speculative depth when `generation_config.json` does not set `num_assistant_tokens`.
pub const DEFAULT_NUM_ASSISTANT_TOKENS: usize = 6;

pub(crate) const MASK_NEG_VALUE: f32 = -1e30;
const MASK_NEG: f32 = MASK_NEG_VALUE;

fn default_num_centroids() -> usize {
    2048
}

fn default_centroid_top_k() -> usize {
    32
}

fn default_true() -> bool {
    true
}

fn default_vocab_size() -> usize {
    262_144
}

fn default_draft_hidden_size() -> i32 {
    1024
}

fn default_intermediate_size() -> i32 {
    8192
}

fn default_num_hidden_layers() -> usize {
    4
}

fn default_head_dim() -> i32 {
    256
}

fn default_global_head_dim() -> i32 {
    512
}

fn default_num_attention_heads() -> i32 {
    8
}

fn default_num_key_value_heads() -> i32 {
    4
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_max_position_embeddings() -> usize {
    262_144
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_partial_rotary_factor() -> f32 {
    1.0
}

fn default_rope_factor() -> f32 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct Gemma4AssistantRopeEntry {
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_rope_factor")]
    pub factor: f32,
}

impl Default for Gemma4AssistantRopeEntry {
    fn default() -> Self {
        Self {
            rope_type: None,
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            factor: default_rope_factor(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Gemma4AssistantRopeParameters {
    #[serde(default)]
    pub sliding_attention: Option<Gemma4AssistantRopeEntry>,
    #[serde(default)]
    pub full_attention: Option<Gemma4AssistantRopeEntry>,
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub factor: Option<f32>,
}

/// Nested `text_config` section of a `Gemma4AssistantForCausalLM` snapshot.
#[derive(Clone, Debug, Deserialize)]
pub struct Gemma4AssistantTextConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_draft_hidden_size")]
    pub hidden_size: i32,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: i32,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub attention_k_eq_v: bool,
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    #[serde(default = "default_global_head_dim")]
    pub global_head_dim: i32,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: i32,
    #[serde(default)]
    pub num_global_key_value_heads: Option<i32>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub hidden_activation: Option<String>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub rope_parameters: Option<Gemma4AssistantRopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub hidden_size_per_layer_input: Option<usize>,
    #[serde(default)]
    pub vocab_size_per_layer_input: Option<usize>,
    #[serde(default)]
    pub enable_moe_block: Option<bool>,
    #[serde(default)]
    pub use_double_wide_mlp: Option<bool>,
}

/// Top-level `config.json` for `Gemma4AssistantForCausalLM`.
#[derive(Clone, Debug, Deserialize)]
pub struct Gemma4AssistantConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    pub backbone_hidden_size: usize,
    #[serde(default = "default_num_centroids")]
    pub num_centroids: usize,
    #[serde(default = "default_centroid_top_k")]
    pub centroid_intermediate_top_k: usize,
    #[serde(default)]
    pub use_ordered_embeddings: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub text_config: Gemma4AssistantTextConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssistantLayerKind {
    Sliding,
    Full,
}

#[derive(Clone, Debug, Deserialize)]
struct AssistantProbeHeader {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: Option<String>,
}

/// Inspect `config.json` in `dir` without reading weights. Returns `true` when the snapshot
/// declares `model_type == "gemma4_assistant"` or `Gemma4AssistantForCausalLM`.
pub fn is_gemma4_assistant_dir(dir: &Path) -> bool {
    let path = dir.join("config.json");
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let Ok(hdr) = serde_json::from_slice::<AssistantProbeHeader>(&bytes) else {
        return false;
    };
    hdr.model_type.as_deref() == Some("gemma4_assistant")
        || hdr
            .architectures
            .iter()
            .any(|a| a == "Gemma4AssistantForCausalLM")
}

/// Read `num_assistant_tokens` from `generation_config.json` if present (`None` when absent or
/// zero).
pub fn read_num_assistant_tokens(dir: &Path) -> Option<usize> {
    #[derive(Deserialize)]
    struct GenCfg {
        #[serde(default)]
        num_assistant_tokens: Option<usize>,
    }
    let bytes = fs::read(dir.join("generation_config.json")).ok()?;
    let parsed: GenCfg = serde_json::from_slice(&bytes).ok()?;
    parsed.num_assistant_tokens.filter(|&n| n > 0)
}

impl Gemma4AssistantConfig {
    /// Load and validate `config.json` from `dir` without reading weight tensors.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let json = fs::read_to_string(&path).map_err(|e| {
            Error::Config(format!(
                "gemma4_assistant: failed to read {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json(&json)
    }

    /// Parse and validate `config.json` content.
    pub fn from_json(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json)
            .map_err(|e| Error::Config(format!("gemma4_assistant: invalid config.json: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Enforce `Gemma4AssistantForCausalLM` invariants before building or loading weights.
    pub fn validate(&self) -> Result<()> {
        if !self.architectures.is_empty()
            && !self
                .architectures
                .iter()
                .any(|a| a == "Gemma4AssistantForCausalLM")
        {
            return Err(Error::Config(format!(
                "gemma4_assistant: unexpected architectures {:?}",
                self.architectures
            )));
        }
        if let Some(mt) = self.model_type.as_deref() {
            if mt != "gemma4_assistant" {
                return Err(Error::Config(format!(
                    "gemma4_assistant: unexpected model_type {mt:?}"
                )));
            }
        }
        if self.backbone_hidden_size == 0 {
            return Err(Error::Config(
                "gemma4_assistant: backbone_hidden_size must be positive".into(),
            ));
        }
        let t = &self.text_config;
        if t.vocab_size == 0 || t.hidden_size <= 0 || t.intermediate_size <= 0 {
            return Err(Error::Config(
                "gemma4_assistant: text_config dimensions must be positive".into(),
            ));
        }
        if t.num_hidden_layers == 0 {
            return Err(Error::Config(
                "gemma4_assistant: num_hidden_layers must be positive".into(),
            ));
        }
        if t.num_kv_shared_layers != t.num_hidden_layers {
            return Err(Error::Config(format!(
                "gemma4_assistant requires num_kv_shared_layers ({}) == num_hidden_layers ({})",
                t.num_kv_shared_layers, t.num_hidden_layers
            )));
        }
        if t.hidden_size_per_layer_input.unwrap_or(0) != 0 {
            return Err(Error::Config(
                "gemma4_assistant does not support hidden_size_per_layer_input != 0".into(),
            ));
        }
        if t.vocab_size_per_layer_input.unwrap_or(0) != 0 {
            return Err(Error::Config(
                "gemma4_assistant does not support vocab_size_per_layer_input != 0".into(),
            ));
        }
        if t.enable_moe_block.unwrap_or(false) {
            return Err(Error::Config(
                "gemma4_assistant does not support enable_moe_block = true".into(),
            ));
        }
        if t.use_double_wide_mlp.unwrap_or(false) {
            return Err(Error::Config(
                "gemma4_assistant does not support use_double_wide_mlp = true".into(),
            ));
        }
        if t.num_attention_heads <= 0
            || t.num_key_value_heads <= 0
            || t.head_dim <= 0
            || t.global_head_dim <= 0
            || self.global_kv_heads() <= 0
        {
            return Err(Error::Config(
                "gemma4_assistant: head counts and head dims must be positive".into(),
            ));
        }
        if t.num_attention_heads % t.num_key_value_heads != 0
            || t.num_attention_heads % self.global_kv_heads() != 0
        {
            return Err(Error::Config(
                "gemma4_assistant: num_attention_heads must be divisible by KV head counts".into(),
            ));
        }
        if let Some(act) = t.hidden_activation.as_deref() {
            if !matches!(act, "gelu_pytorch_tanh" | "gelu_new" | "gelu") {
                return Err(Error::Config(format!(
                    "gemma4_assistant: unsupported hidden_activation {act:?}"
                )));
            }
        }
        let _ = self.resolved_layer_types()?;
        if self.use_ordered_embeddings
            && (self.num_centroids == 0
                || !t.vocab_size.is_multiple_of(self.num_centroids)
                || self.centroid_intermediate_top_k == 0
                || self.centroid_intermediate_top_k > self.num_centroids)
        {
            return Err(Error::Config(format!(
                "gemma4_assistant ordered embeddings invalid: vocab_size={}, num_centroids={}, top_k={}",
                t.vocab_size, self.num_centroids, self.centroid_intermediate_top_k
            )));
        }
        Ok(())
    }

    fn effective_tied_word_embeddings(&self) -> bool {
        self.text_config
            .tie_word_embeddings
            .unwrap_or(self.tie_word_embeddings)
    }

    pub fn global_kv_heads(&self) -> i32 {
        self.text_config
            .num_global_key_value_heads
            .unwrap_or(self.text_config.num_key_value_heads)
    }

    pub fn sliding_window(&self) -> usize {
        self.text_config.sliding_window.unwrap_or(1024)
    }

    fn resolved_layer_types(&self) -> Result<Vec<AssistantLayerKind>> {
        let n = self.text_config.num_hidden_layers;
        match &self.text_config.layer_types {
            Some(types) => {
                if types.len() != n {
                    return Err(Error::Config(format!(
                        "gemma4_assistant: layer_types length {} != num_hidden_layers {n}",
                        types.len()
                    )));
                }
                types
                    .iter()
                    .enumerate()
                    .map(|(i, s)| match s.as_str() {
                        "sliding_attention" => Ok(AssistantLayerKind::Sliding),
                        "full_attention" => Ok(AssistantLayerKind::Full),
                        other => Err(Error::Config(format!(
                            "gemma4_assistant: unknown layer_types[{i}] = {other:?}"
                        ))),
                    })
                    .collect()
            }
            None => Ok((0..n)
                .map(|i| {
                    if i + 1 == n {
                        AssistantLayerKind::Full
                    } else {
                        AssistantLayerKind::Sliding
                    }
                })
                .collect()),
        }
    }

    fn rope_entry_for(&self, kind: AssistantLayerKind) -> Gemma4AssistantRopeEntry {
        let rp = self.text_config.rope_parameters.as_ref();
        let specific = match (kind, rp) {
            (AssistantLayerKind::Sliding, Some(r)) => r.sliding_attention.as_ref(),
            (AssistantLayerKind::Full, Some(r)) => r.full_attention.as_ref(),
            _ => None,
        };
        if let Some(entry) = specific {
            return entry.clone();
        }
        Gemma4AssistantRopeEntry {
            rope_type: rp.and_then(|r| r.rope_type.clone()),
            rope_theta: rp
                .and_then(|r| r.rope_theta)
                .or(self.text_config.rope_theta)
                .unwrap_or(match kind {
                    AssistantLayerKind::Sliding => 10_000.0,
                    AssistantLayerKind::Full => 1_000_000.0,
                }),
            partial_rotary_factor: rp.and_then(|r| r.partial_rotary_factor).unwrap_or(1.0),
            factor: rp.and_then(|r| r.factor).unwrap_or(1.0),
        }
    }

    fn build_rope(&self, kind: AssistantLayerKind, head_dim: i32) -> Result<Rope> {
        let e = self.rope_entry_for(kind);
        match e.rope_type.as_deref() {
            None | Some("default") => Ok(Rope::standard(head_dim, e.rope_theta)),
            Some("proportional") => Ok(Rope::proportional(
                head_dim,
                e.rope_theta,
                e.partial_rotary_factor,
                e.factor,
            )),
            Some(other) => Err(Error::Config(format!(
                "gemma4_assistant: unsupported rope_type {other:?}"
            ))),
        }
    }

    /// Check architectural & shared-KV geometry compatibility against a loaded target
    /// [`ModelConfig`] (and optional tokenizer vocabulary length) without touching any weights.
    /// Returns `None` when compatible, or a descriptive refusal message listing all mismatches.
    pub fn target_mismatches(
        &self,
        target: &ModelConfig,
        tokenizer_vocab: Option<usize>,
    ) -> Option<String> {
        let mut reasons = Vec::new();
        let Some(g4) = target.gemma4.as_ref() else {
            return Some(format!(
                "gemma4_assistant targets Gemma 4 models only (got {:?})",
                target.architecture
            ));
        };
        if self.backbone_hidden_size != target.hidden_size as usize {
            reasons.push(format!(
                "backbone_hidden_size {} != target hidden_size {}",
                self.backbone_hidden_size, target.hidden_size
            ));
        }
        if self.text_config.vocab_size != target.vocab_size as usize {
            reasons.push(format!(
                "assistant vocab_size {} != target vocab_size {}",
                self.text_config.vocab_size, target.vocab_size
            ));
        }
        if let Some(tok_v) = tokenizer_vocab {
            if tok_v > self.text_config.vocab_size {
                reasons.push(format!(
                    "target tokenizer vocab {tok_v} exceeds assistant vocab_size {}",
                    self.text_config.vocab_size
                ));
            }
        }

        let first = g4.first_kv_shared_layer().unwrap_or(target.num_layers);
        let mut sliding_idx = None;
        let mut full_idx = None;
        for i in 0..first {
            match g4.layer_type(i) {
                LayerAttentionType::Sliding => sliding_idx = Some(i),
                LayerAttentionType::Full => full_idx = Some(i),
            }
        }

        if let Ok(kinds) = self.resolved_layer_types() {
            if kinds.contains(&AssistantLayerKind::Sliding) {
                match sliding_idx {
                    None => reasons.push(
                        "target Gemma 4 model has no non-shared sliding_attention KV layer"
                            .to_string(),
                    ),
                    Some(idx) => {
                        let la = target.layer_attention(idx);
                        if la.num_kv_heads != self.text_config.num_key_value_heads {
                            reasons.push(format!(
                                "sliding num_key_value_heads {} != target layer {idx} ({})",
                                self.text_config.num_key_value_heads, la.num_kv_heads
                            ));
                        }
                        if la.head_dim != self.text_config.head_dim {
                            reasons.push(format!(
                                "sliding head_dim {} != target layer {idx} ({})",
                                self.text_config.head_dim, la.head_dim
                            ));
                        }
                    }
                }
            }
            if kinds.contains(&AssistantLayerKind::Full) {
                match full_idx {
                    None => reasons.push(
                        "target Gemma 4 model has no non-shared full_attention KV layer"
                            .to_string(),
                    ),
                    Some(idx) => {
                        let la = target.layer_attention(idx);
                        let g_kv = self.global_kv_heads();
                        if la.num_kv_heads != g_kv {
                            reasons.push(format!(
                                "full num_global_key_value_heads {g_kv} != target layer {idx} ({})",
                                la.num_kv_heads
                            ));
                        }
                        if la.head_dim != self.text_config.global_head_dim {
                            reasons.push(format!(
                                "full global_head_dim {} != target layer {idx} ({})",
                                self.text_config.global_head_dim, la.head_dim
                            ));
                        }
                    }
                }
            }
        }
        (!reasons.is_empty()).then(|| reasons.join("; "))
    }

    /// Estimate resident GPU weight + step activation bytes from `config.json` and safetensors
    /// headers alone (never allocates tensor buffers).
    pub fn required_bytes_for_dir(dir: &Path) -> Result<u64> {
        let cfg = Self::from_dir(dir)?;
        let header_bytes = safetensors_resident_bf16_bytes(dir)?;
        // Small transient workspace for step projection + norms + logits `[1, vocab]`.
        let step_ws = (cfg.text_config.vocab_size as u64)
            .saturating_mul(4)
            .saturating_add((cfg.backbone_hidden_size as u64).saturating_mul(64))
            .saturating_add((cfg.text_config.intermediate_size as u64).saturating_mul(64));
        Ok(header_bytes.saturating_add(step_ws))
    }
}

/// Inspect safetensors JSON headers under `dir` (single-file or sharded) to sum GPU-resident bytes
/// after BF16 weight conversion without reading tensor payloads.
fn safetensors_resident_bf16_bytes(dir: &Path) -> Result<u64> {
    let shards = resolve_safetensors_shards(dir)?;
    #[derive(Deserialize)]
    struct TensorMeta {
        dtype: String,
        shape: Vec<u64>,
    }
    let mut total: u64 = 0;
    for shard in shards {
        let mut f = File::open(&shard).map_err(|e| {
            Error::Config(format!(
                "gemma4_assistant: failed to open {}: {e}",
                shard.display()
            ))
        })?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| {
            Error::Config(format!(
                "gemma4_assistant: truncated header in {}: {e}",
                shard.display()
            ))
        })?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > 128 * 1024 * 1024 {
            return Err(Error::Config(format!(
                "gemma4_assistant: implausible safetensors header length {header_len} in {}",
                shard.display()
            )));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        f.read_exact(&mut header_bytes).map_err(|e| {
            Error::Config(format!(
                "gemma4_assistant: failed reading header in {}: {e}",
                shard.display()
            ))
        })?;
        let map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
            .map_err(|e| {
                Error::Config(format!(
                    "gemma4_assistant: invalid safetensors JSON in {}: {e}",
                    shard.display()
                ))
            })?;
        for (k, v) in map {
            if k == "__metadata__" {
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(v).map_err(|e| {
                Error::Config(format!(
                    "gemma4_assistant: invalid tensor header {k} in {}: {e}",
                    shard.display()
                ))
            })?;
            let elems = meta
                .shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| Error::Config(format!("gemma4_assistant: tensor {k} overflow")))?;
            let elem_bytes = match meta.dtype.as_str() {
                "I8" | "U8" | "BOOL" => 1,
                "F16" | "BF16" | "I16" | "U16" => 2,
                "I64" | "U64" | "I32" | "U32" => 4, // I64 token_ordering casts to Int32
                _ => 2,                             // Float weights load as BF16
            };
            total = total.saturating_add(elems.saturating_mul(elem_bytes));
        }
    }
    Ok(total)
}

fn resolve_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.exists() {
        #[derive(Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let bytes = fs::read(&idx_path).map_err(|e| {
            Error::Config(format!(
                "gemma4_assistant: failed to read {}: {e}",
                idx_path.display()
            ))
        })?;
        let idx: Index = serde_json::from_slice(&bytes).map_err(|e| {
            Error::Config(format!(
                "gemma4_assistant: invalid index {}: {e}",
                idx_path.display()
            ))
        })?;
        let unique: BTreeSet<String> = idx.weight_map.into_values().collect();
        if unique.is_empty() {
            return Err(Error::Config(
                "gemma4_assistant: model.safetensors.index.json has empty weight_map".into(),
            ));
        }
        return Ok(unique.into_iter().map(|s| dir.join(s)).collect());
    }
    Err(Error::Config(format!(
        "gemma4_assistant: no model.safetensors or model.safetensors.index.json in {}",
        dir.display()
    )))
}

/// Optional centroid-routed vocabulary head (`masked_embedding`, `use_ordered_embeddings: true`).
#[derive(Debug)]
pub struct Gemma4AssistantMaskedEmbedder {
    centroids: Projection,
    /// `[num_centroids, vocab_size / num_centroids]` canonical token ids (`Int32`).
    canonical_positions: Array,
    num_centroids: usize,
    top_k: usize,
    vocab_size: usize,
    vocab_per_centroid: usize,
    hidden_size: i32,
    upcast: bool,
}

impl Gemma4AssistantMaskedEmbedder {
    /// Compute ordered centroid-masked vocabulary logits `[B, L, vocab_size]` from
    /// `hidden_states` (`[B, L, hidden_size]`) and tied `lm_head_weight` (`[vocab_size, hidden_size]`).
    pub fn forward(&self, hidden_states: &Array, lm_head_weight: &Array) -> Result<Array> {
        let sh = hidden_states.shape();
        if sh.len() != 3 {
            return Err(Error::Msg(format!(
                "Gemma4AssistantMaskedEmbedder expects [B, L, D], got {sh:?}"
            )));
        }
        let (b, l) = (sh[0], sh[1]);
        let centroid_logits = if self.upcast {
            self.centroids.forward_upcast(hidden_states)?
        } else {
            self.centroids.forward(hidden_states)?
        };
        let top_k =
            i32::try_from(self.top_k).map_err(|_| Error::Config("top_k overflow".into()))?;
        let num_c = i32::try_from(self.num_centroids)
            .map_err(|_| Error::Config("num_centroids overflow".into()))?;
        let top_k_indices = if self.top_k == self.num_centroids {
            let row = Array::arange::<i32, i32>(0, num_c, None)?;
            mlx_rs::ops::broadcast_to(&row.reshape(&[1, 1, num_c])?, &[b, l, num_c])?
        } else {
            let kth = num_c - top_k;
            let part = argpartition_axis(&centroid_logits, kth, -1)?;
            let slice_idx = Array::arange::<i32, i32>(kth, num_c, None)?;
            part.take_axis(&slice_idx, 2)?
        };
        let flat_centroids = top_k_indices.reshape(&[-1])?;
        let selected_canonical = self.canonical_positions.take_axis(&flat_centroids, 0)?;
        let selected_flat = selected_canonical.reshape(&[-1])?;
        let cand_k = top_k
            * i32::try_from(self.vocab_per_centroid)
                .map_err(|_| Error::Config("vocab_per_centroid overflow".into()))?;
        let gathered = lm_head_weight.take_axis(&selected_flat, 0)?;
        let mut selected_embeds = gathered.reshape(&[b, l, cand_k, self.hidden_size])?;
        if selected_embeds.dtype() != hidden_states.dtype() {
            selected_embeds = selected_embeds.as_dtype(hidden_states.dtype())?;
        }
        let q = hidden_states.reshape(&[b, l, 1, self.hidden_size])?;
        let k_t = selected_embeds.transpose_axes(&[0, 1, 3, 2])?;
        let selected_logits = matmul(&q, &k_t)?.reshape(&[b, l, cand_k])?;
        let min_val = selected_logits.min(None)?;
        let one = Array::from_f32(1.0).as_dtype(selected_logits.dtype())?;
        let mask_val = subtract(&min_val, &one)?;
        let vocab_i32 = i32::try_from(self.vocab_size)
            .map_err(|_| Error::Config("vocab_size overflow".into()))?;
        let base_zeros = zeros::<f32>(&[b, l, vocab_i32])?.as_dtype(selected_logits.dtype())?;
        let output = add(&base_zeros, &mask_val)?;
        let scatter_idx = selected_canonical.reshape(&[b, l, cand_k])?;
        Ok(output.put_along_axis(&scatter_idx, &selected_logits, -1)?)
    }
}

#[derive(Debug)]
struct Gemma4AssistantLayer {
    kind: AssistantLayerKind,
    num_heads: i32,
    head_dim: i32,
    rms_norm_eps: f32,
    sliding_window: Option<usize>,
    upcast: bool,
    input_layernorm: Array,
    post_attention_layernorm: Array,
    pre_feedforward_layernorm: Array,
    post_feedforward_layernorm: Array,
    layer_scalar: Array,
    q_proj: Projection,
    q_norm: Array,
    o_proj: Projection,
    gate_proj: Projection,
    up_proj: Projection,
    down_proj: Projection,
}

impl Gemma4AssistantLayer {
    fn proj(&self, p: &Projection, x: &Array) -> Result<Array> {
        if self.upcast {
            p.forward_upcast(x)
        } else {
            p.forward(x)
        }
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        out.push(self.input_layernorm.clone());
        out.push(self.post_attention_layernorm.clone());
        out.push(self.pre_feedforward_layernorm.clone());
        out.push(self.post_feedforward_layernorm.clone());
        out.push(self.layer_scalar.clone());
        out.push(self.q_norm.clone());
        self.q_proj.push_arrays(out);
        self.o_proj.push_arrays(out);
        self.gate_proj.push_arrays(out);
        self.up_proj.push_arrays(out);
        self.down_proj.push_arrays(out);
    }

    fn resident_nbytes(&self) -> usize {
        let mut arrays = Vec::with_capacity(11);
        self.push_arrays(&mut arrays);
        arrays.iter().map(|a| a.nbytes()).sum()
    }

    fn forward(
        &self,
        h: &Array,
        cos: &Array,
        sin: &Array,
        shared_k: &Array,
        shared_v: &Array,
        mask: AttnMask<'_>,
    ) -> Result<Array> {
        let sh = h.shape();
        let (b, s) = (sh[0], sh[1]);
        let normed = rms_norm(h, &self.input_layernorm, self.rms_norm_eps)?;

        let raw_q = self.proj(&self.q_proj, &normed)?;
        let q = raw_q.reshape(&[b, s, self.num_heads, self.head_dim])?;
        let q = rms_norm(&q, &self.q_norm, self.rms_norm_eps)?;
        let q = apply_rope(&q, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;

        let (k_view, v_view);
        let (k_src, v_src) = match (self.sliding_window, mask) {
            (Some(w), AttnMask::None) => {
                let kv_len = shared_k.shape()[2];
                let keep = i32::try_from(w + 1).unwrap_or(kv_len);
                if kv_len > keep {
                    let start = kv_len - keep;
                    k_view = shared_k.try_index((.., .., start..kv_len, ..))?;
                    v_view = shared_v.try_index((.., .., start..kv_len, ..))?;
                    (&k_view, &v_view)
                } else {
                    (shared_k, shared_v)
                }
            }
            _ => (shared_k, shared_v),
        };

        let attn = sdpa(&q, k_src, v_src, 1.0, mask)?;
        let merged =
            attn.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, s, self.num_heads * self.head_dim])?;
        let attn_out = self.proj(&self.o_proj, &merged)?;
        let post_attn = rms_norm(&attn_out, &self.post_attention_layernorm, self.rms_norm_eps)?;
        let resid = add(h, &post_attn)?;

        let ff_in = rms_norm(&resid, &self.pre_feedforward_layernorm, self.rms_norm_eps)?;
        let gate = gelu_tanh(
            &self.proj(&self.gate_proj, &ff_in)?,
            ActivationRole::LlmDecode,
        )?;
        let up = self.proj(&self.up_proj, &ff_in)?;
        let mlp = self.proj(&self.down_proj, &multiply(&gate, &up)?)?;
        let post_mlp = rms_norm(&mlp, &self.post_feedforward_layernorm, self.rms_norm_eps)?;
        let block = add(&resid, &post_mlp)?;
        Ok(multiply(&block, &self.layer_scalar)?)
    }
}

/// Target's post-normed, post-RoPE shared K/V pairs passed into every assistant draft forward.
#[derive(Clone, Copy)]
pub struct Gemma4AssistantSharedKv<'a> {
    /// Last non-shared `sliding_attention` layer's `(K, V)` (`[B, n_kv_sliding, kv_len, head_dim]`).
    pub sliding: Option<(&'a Array, &'a Array)>,
    /// Last non-shared `full_attention` layer's `(K, V)` (`[B, n_kv_full, kv_len, global_head_dim]`).
    pub full: Option<(&'a Array, &'a Array)>,
}

/// Loaded Google Gemma 4 assistant draft decoder (`Gemma4AssistantForCausalLM`).
#[derive(Debug)]
pub struct Gemma4AssistantDraft {
    cfg: Gemma4AssistantConfig,
    pre_projection: Projection,
    post_projection: Projection,
    layers: Vec<Gemma4AssistantLayer>,
    norm: Array,
    lm_head: Projection,
    lm_head_weight: Option<Array>,
    masked_embedding: Option<Gemma4AssistantMaskedEmbedder>,
    sliding_rope: Rope,
    full_rope: Rope,
    compute_dtype: Dtype,
    upcast: bool,
}

impl Gemma4AssistantDraft {
    /// Load `Gemma4AssistantDraft` in default BF16 production precision.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_dir_with(dir, ComputePrecision::Default)
    }

    /// Load `Gemma4AssistantDraft` from `dir` using `precision`.
    pub fn from_dir_with(dir: &Path, precision: ComputePrecision) -> Result<Self> {
        let cfg = Gemma4AssistantConfig::from_dir(dir)?;
        let mut weights = Weights::from_dir(dir)?;
        Self::from_weights(cfg, &mut weights, precision)
    }

    /// Load `Gemma4AssistantDraft` from already-opened [`Weights`].
    pub fn from_weights(
        cfg: Gemma4AssistantConfig,
        w: &mut Weights,
        precision: ComputePrecision,
    ) -> Result<Self> {
        cfg.validate()?;
        let (weight_dtype, compute_dtype) = resolve_mlx_dtypes(precision);
        let upcast = matches!(precision, ComputePrecision::F32);
        let t = &cfg.text_config;

        let req = |key: &str| w.require(key);
        let cast_if_needed = |a: &Array, target: Dtype| -> Result<Array> {
            if a.dtype() == target {
                Ok(a.clone())
            } else {
                Ok(a.as_dtype(target)?)
            }
        };
        let req_compute = |key: &str| -> Result<Array> { cast_if_needed(req(key)?, compute_dtype) };
        let req_weight = |key: &str| -> Result<Array> { cast_if_needed(req(key)?, weight_dtype) };
        let dense_proj = |key: &str| -> Result<Projection> {
            Projection::load_with_bias(req_weight(key)?, None, None)
        };

        let pre_projection = dense_proj("pre_projection.weight")?;
        let post_projection = dense_proj("post_projection.weight")?;
        let norm = req_compute("model.norm.weight")?;

        let tied = cfg.effective_tied_word_embeddings();
        let head_key = if tied && w.peek("lm_head.weight").is_none() {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let head_w = req_weight(head_key)?;
        let lm_head = Projection::load_with_bias(head_w.clone(), None, None)?;

        let mut group0 = Vec::new();
        pre_projection.push_arrays(&mut group0);
        post_projection.push_arrays(&mut group0);
        group0.push(norm.clone());
        lm_head.push_arrays(&mut group0);

        let (lm_head_weight, masked_embedding) = if cfg.use_ordered_embeddings {
            let centroids = dense_proj("masked_embedding.centroids.weight")?;
            let ordering_raw = req("masked_embedding.token_ordering")?;
            let ordering_i32 = if ordering_raw.dtype() == Dtype::Int32 {
                ordering_raw.clone()
            } else {
                ordering_raw.as_dtype(Dtype::Int32)?
            };
            let vocab_per_centroid = t.vocab_size / cfg.num_centroids;
            let num_c = i32::try_from(cfg.num_centroids)
                .map_err(|_| Error::Config("num_centroids overflow".into()))?;
            let vpc_i32 = i32::try_from(vocab_per_centroid)
                .map_err(|_| Error::Config("vocab_per_centroid overflow".into()))?;
            let canonical_positions = ordering_i32.reshape(&[num_c, vpc_i32])?;
            centroids.push_arrays(&mut group0);
            group0.push(canonical_positions.clone());
            (
                Some(head_w),
                Some(Gemma4AssistantMaskedEmbedder {
                    centroids,
                    canonical_positions,
                    num_centroids: cfg.num_centroids,
                    top_k: cfg.centroid_intermediate_top_k,
                    vocab_size: t.vocab_size,
                    vocab_per_centroid,
                    hidden_size: t.hidden_size,
                    upcast,
                }),
            )
        } else {
            (None, None)
        };

        let layer_kinds = cfg.resolved_layer_types()?;
        let mut layers = Vec::with_capacity(layer_kinds.len());
        let mut groups = vec![group0];

        for (i, kind) in layer_kinds.into_iter().enumerate() {
            let lp = |s: &str| format!("model.layers.{i}.{s}");
            let head_dim = match kind {
                AssistantLayerKind::Sliding => t.head_dim,
                AssistantLayerKind::Full => t.global_head_dim,
            };
            let layer = Gemma4AssistantLayer {
                kind,
                num_heads: t.num_attention_heads,
                head_dim,
                rms_norm_eps: t.rms_norm_eps,
                sliding_window: (kind == AssistantLayerKind::Sliding)
                    .then_some(cfg.sliding_window()),
                upcast,
                input_layernorm: req_compute(&lp("input_layernorm.weight"))?,
                post_attention_layernorm: req_compute(&lp("post_attention_layernorm.weight"))?,
                pre_feedforward_layernorm: req_compute(&lp("pre_feedforward_layernorm.weight"))?,
                post_feedforward_layernorm: req_compute(&lp("post_feedforward_layernorm.weight"))?,
                layer_scalar: req_compute(&lp("layer_scalar"))?,
                q_proj: dense_proj(&lp("self_attn.q_proj.weight"))?,
                q_norm: req_compute(&lp("self_attn.q_norm.weight"))?,
                o_proj: dense_proj(&lp("self_attn.o_proj.weight"))?,
                gate_proj: dense_proj(&lp("mlp.gate_proj.weight"))?,
                up_proj: dense_proj(&lp("mlp.up_proj.weight"))?,
                down_proj: dense_proj(&lp("mlp.down_proj.weight"))?,
            };
            let mut g = Vec::with_capacity(11);
            layer.push_arrays(&mut g);
            groups.push(g);
            layers.push(layer);
        }

        w.materialize_groups(&groups)?;

        let sliding_rope = cfg.build_rope(AssistantLayerKind::Sliding, t.head_dim)?;
        let full_rope = cfg.build_rope(AssistantLayerKind::Full, t.global_head_dim)?;

        Ok(Self {
            cfg,
            pre_projection,
            post_projection,
            layers,
            norm,
            lm_head,
            lm_head_weight,
            masked_embedding,
            sliding_rope,
            full_rope,
            compute_dtype,
            upcast,
        })
    }

    pub fn config(&self) -> &Gemma4AssistantConfig {
        &self.cfg
    }

    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    pub fn backbone_hidden_size(&self) -> usize {
        self.cfg.backbone_hidden_size
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.text_config.vocab_size
    }

    /// Resident GPU weight bytes currently held by this loaded assistant.
    pub fn resident_nbytes(&self) -> usize {
        let mut arrays = Vec::new();
        self.pre_projection.push_arrays(&mut arrays);
        self.post_projection.push_arrays(&mut arrays);
        arrays.push(self.norm.clone());
        self.lm_head.push_arrays(&mut arrays);
        if let Some(me) = &self.masked_embedding {
            me.centroids.push_arrays(&mut arrays);
            arrays.push(me.canonical_positions.clone());
        }
        let non_layer: usize = arrays.iter().map(|a| a.nbytes()).sum();
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(Gemma4AssistantLayer::resident_nbytes)
            .sum();
        non_layer + layer_bytes
    }

    /// Transient activation + draft-logit bytes added per request (assistant has no self KV cache).
    pub fn request_bytes(&self, draft_steps: usize) -> Option<u64> {
        let t = &self.cfg.text_config;
        let vocab = u64::try_from(t.vocab_size).ok()?;
        let hidden = u64::try_from(t.hidden_size).ok()?;
        let inter = u64::try_from(t.intermediate_size).ok()?;
        let backbone = u64::try_from(self.cfg.backbone_hidden_size).ok()?;
        let steps = u64::try_from(draft_steps.max(1)).ok()?;
        let logits_bytes = vocab.checked_mul(4)?.checked_mul(steps.min(2))?;
        let act_bytes = backbone
            .checked_mul(16)?
            .checked_add(hidden.checked_mul(16)?)?
            .checked_add(inter.checked_mul(8)?)?;
        logits_bytes.checked_add(act_bytes)
    }

    /// Apply only the vocabulary head (`ordered_head` when configured, otherwise dense `lm_head`)
    /// to pre-normalized assistant hidden states `[B, L, draft_hidden]`.
    pub fn apply_lm_head(&self, normed_hidden: &Array) -> Result<Array> {
        let logits = match (&self.masked_embedding, &self.lm_head_weight) {
            (Some(ordered), Some(weight)) => ordered.forward(normed_hidden, weight)?,
            _ => {
                if self.upcast {
                    self.lm_head.forward_upcast(normed_hidden)?
                } else {
                    self.lm_head.forward(normed_hidden)?
                }
            }
        };
        match self.cfg.text_config.final_logit_softcapping {
            Some(c) => soft_cap(&logits.as_dtype(Dtype::Float32)?, c),
            None => Ok(logits),
        }
    }

    /// Build `[B, 1, 1, kv_len]` `(full_mask, sliding_mask)` for left-padded sequences whose valid
    /// rightmost spans have length `valid_lens[b]`.
    pub fn build_left_padded_masks(
        &self,
        valid_lens: &[usize],
        kv_len: usize,
    ) -> Result<(Array, Array)> {
        let b = valid_lens.len();
        if b == 0 || kv_len == 0 {
            return Err(Error::Msg(
                "build_left_padded_masks: batch size and kv_len must be positive".into(),
            ));
        }
        let window = self.cfg.sliding_window();
        let mut full_data = vec![MASK_NEG; b * kv_len];
        let mut sliding_data = vec![MASK_NEG; b * kv_len];
        for (row, &vlen) in valid_lens.iter().enumerate() {
            if vlen > kv_len {
                return Err(Error::Msg(format!(
                    "build_left_padded_masks: valid_len {vlen} > kv_len {kv_len}"
                )));
            }
            let pad = kv_len - vlen;
            let row_off = row * kv_len;
            for j in pad..kv_len {
                full_data[row_off + j] = 0.0;
                if kv_len - 1 - j <= window {
                    sliding_data[row_off + j] = 0.0;
                }
            }
        }
        let full = Array::from_slice(&full_data, &[b as i32, 1, 1, kv_len as i32])
            .as_dtype(self.compute_dtype)?;
        let sliding = Array::from_slice(&sliding_data, &[b as i32, 1, 1, kv_len as i32])
            .as_dtype(self.compute_dtype)?;
        Ok((full, sliding))
    }

    /// Build `[B, 1, 1, kv_len]` `(full_mask, sliding_mask)` for batched speculative decode where
    /// rejected draft columns may leave holes marked `None` in `valid_kv_positions[b]`.
    pub fn build_masked_positions_masks(
        &self,
        valid_kv_positions: &[Vec<Option<i32>>],
        cur_positions: &[i32],
    ) -> Result<(Array, Array)> {
        let b = valid_kv_positions.len();
        if b == 0 || b != cur_positions.len() {
            return Err(Error::Msg(
                "build_masked_positions_masks: mismatched batch sizes".into(),
            ));
        }
        let kv_len = valid_kv_positions[0].len();
        if kv_len == 0 {
            return Err(Error::Msg(
                "build_masked_positions_masks: kv_len must be positive".into(),
            ));
        }
        let window = self.cfg.sliding_window() as i32;
        let mut full_data = vec![MASK_NEG; b * kv_len];
        let mut sliding_data = vec![MASK_NEG; b * kv_len];
        for (row, cols) in valid_kv_positions.iter().enumerate() {
            if cols.len() != kv_len {
                return Err(Error::Msg(format!(
                    "build_masked_positions_masks: row {row} len {} != {kv_len}",
                    cols.len()
                )));
            }
            let row_off = row * kv_len;
            let last_key_pos = cur_positions[row] - 1;
            for (j, pos_opt) in cols.iter().enumerate() {
                if let Some(p) = *pos_opt {
                    full_data[row_off + j] = 0.0;
                    if last_key_pos - p <= window {
                        sliding_data[row_off + j] = 0.0;
                    }
                }
            }
        }
        let full = Array::from_slice(&full_data, &[b as i32, 1, 1, kv_len as i32])
            .as_dtype(self.compute_dtype)?;
        let sliding = Array::from_slice(&sliding_data, &[b as i32, 1, 1, kv_len as i32])
            .as_dtype(self.compute_dtype)?;
        Ok((full, sliding))
    }

    fn rope_grid(&self, rope: &Rope, positions: &[i32]) -> Result<(Array, Array)> {
        let b = i32::try_from(positions.len())
            .map_err(|_| Error::Msg("gemma4_assistant: batch overflows i32".into()))?;
        let (cos, sin) = rope.cos_sin_at(positions, self.compute_dtype)?;
        let d = rope.dim();
        Ok((cos.reshape(&[b, 1, d])?, sin.reshape(&[b, 1, d])?))
    }

    /// Run one assistant step over pre-scaled target token embeddings `token_embeds`
    /// (`[B, 1, backbone_hidden]`) and `last_hidden_state` (`[B, 1, backbone_hidden]`) at constant
    /// per-sequence `position_ids` (`len == B`), attending over the target's `shared_kv`.
    ///
    /// Returns `(logits: [B, vocab], next_hidden: [B, 1, backbone_hidden])`.
    pub fn step_forward(
        &self,
        token_embeds: &Array,
        last_hidden_state: &Array,
        position_ids: &[i32],
        shared_kv: Gemma4AssistantSharedKv<'_>,
        full_mask: AttnMask<'_>,
        sliding_mask: AttnMask<'_>,
    ) -> Result<(Array, Array)> {
        let te_sh = token_embeds.shape();
        let lh_sh = last_hidden_state.shape();
        let b = te_sh[0];
        let expected_h = i32::try_from(self.cfg.backbone_hidden_size)
            .map_err(|_| Error::Config("backbone_hidden_size overflow".into()))?;
        if te_sh != [b, 1, expected_h] || lh_sh != [b, 1, expected_h] {
            return Err(Error::Msg(format!(
                "gemma4_assistant step_forward expects [B, 1, {expected_h}] inputs, got {:?} and {:?}",
                te_sh, lh_sh
            )));
        }
        if position_ids.len() != b as usize {
            return Err(Error::Msg(format!(
                "gemma4_assistant step_forward: {} position_ids for batch {b}",
                position_ids.len()
            )));
        }
        let te = if token_embeds.dtype() != self.compute_dtype {
            token_embeds.as_dtype(self.compute_dtype)?
        } else {
            token_embeds.clone()
        };
        let lh = if last_hidden_state.dtype() != self.compute_dtype {
            last_hidden_state.as_dtype(self.compute_dtype)?
        } else {
            last_hidden_state.clone()
        };
        let concat_in = concatenate_axis(&[&te, &lh], 2)?;
        let mut h = if self.upcast {
            self.pre_projection.forward_upcast(&concat_in)?
        } else {
            self.pre_projection.forward(&concat_in)?
        };

        let needs_sliding = self
            .layers
            .iter()
            .any(|l| l.kind == AssistantLayerKind::Sliding);
        let needs_full = self
            .layers
            .iter()
            .any(|l| l.kind == AssistantLayerKind::Full);

        let sliding_rope = needs_sliding
            .then(|| self.rope_grid(&self.sliding_rope, position_ids))
            .transpose()?;
        let full_rope = needs_full
            .then(|| self.rope_grid(&self.full_rope, position_ids))
            .transpose()?;

        for layer in &self.layers {
            let ((cos, sin), (sk, sv), mask) = match layer.kind {
                AssistantLayerKind::Sliding => {
                    let (cos, sin) = sliding_rope
                        .as_ref()
                        .ok_or_else(|| Error::Msg("missing sliding rope".into()))?;
                    let (k, v) = shared_kv.sliding.ok_or_else(|| {
                        Error::Msg("gemma4_assistant: missing shared sliding KV states".into())
                    })?;
                    (
                        (cos, sin),
                        (k, v),
                        match sliding_mask {
                            AttnMask::Causal => AttnMask::None,
                            other => other,
                        },
                    )
                }
                AssistantLayerKind::Full => {
                    let (cos, sin) = full_rope
                        .as_ref()
                        .ok_or_else(|| Error::Msg("missing full rope".into()))?;
                    let (k, v) = shared_kv.full.ok_or_else(|| {
                        Error::Msg("gemma4_assistant: missing shared full KV states".into())
                    })?;
                    (
                        (cos, sin),
                        (k, v),
                        match full_mask {
                            AttnMask::Causal => AttnMask::None,
                            other => other,
                        },
                    )
                }
            };
            h = layer.forward(&h, cos, sin, sk, sv, mask)?;
        }

        let normed = rms_norm(&h, &self.norm, self.cfg.text_config.rms_norm_eps)?;
        let next_hidden = if self.upcast {
            self.post_projection.forward_upcast(&normed)?
        } else {
            self.post_projection.forward(&normed)?
        };
        let logits_3d = self.apply_lm_head(&normed)?;
        let vocab_i32 = i32::try_from(self.cfg.text_config.vocab_size)
            .map_err(|_| Error::Config("vocab_size overflow".into()))?;
        Ok((logits_3d.reshape(&[b, vocab_i32])?, next_hidden))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn testdata_path(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../testdata/gemma4")
            .join(rel)
    }

    #[test]
    fn parses_real_and_tiny_assistant_configs_uniformly() {
        for name in [
            "google_31b_assistant_config.json",
            "google_26b_assistant_config.json",
            "tiny_31b_assistant/config.json",
            "tiny_26b_assistant/config.json",
        ] {
            let p = testdata_path(name);
            let raw = fs::read_to_string(&p).expect(name);
            let cfg = Gemma4AssistantConfig::from_json(&raw).expect(name);
            assert_eq!(cfg.text_config.num_hidden_layers, 4);
            assert_eq!(cfg.text_config.num_kv_shared_layers, 4);
        }
        assert!(is_gemma4_assistant_dir(&testdata_path(
            "tiny_31b_assistant"
        )));
        assert!(is_gemma4_assistant_dir(&testdata_path(
            "tiny_26b_assistant"
        )));
        assert!(!is_gemma4_assistant_dir(&testdata_path("tiny_31b")));
        assert_eq!(
            read_num_assistant_tokens(&testdata_path("tiny_31b_assistant")),
            Some(4)
        );
    }

    fn model_cfg_from(rel: &str) -> ModelConfig {
        let val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(testdata_path(rel)).unwrap()).unwrap();
        ModelConfig::from_json(&val).unwrap()
    }

    #[test]
    fn checks_target_compatibility_without_brand_bias_and_refuses_mismatches() {
        let tiny_31b_asst =
            Gemma4AssistantConfig::from_dir(&testdata_path("tiny_31b_assistant")).unwrap();
        let tiny_31b_target = model_cfg_from("tiny_31b/config.json");
        assert_eq!(
            tiny_31b_asst.target_mismatches(&tiny_31b_target, Some(256)),
            None
        );

        let tiny_26b_asst =
            Gemma4AssistantConfig::from_dir(&testdata_path("tiny_26b_assistant")).unwrap();
        let tiny_26b_target = model_cfg_from("tiny_26b_moe/config.json");
        assert_eq!(
            tiny_26b_asst.target_mismatches(&tiny_26b_target, Some(256)),
            None
        );

        // Google assistant must match real 31B and 26B configs equivalently regardless of repo name (E9).
        let g31_asst = Gemma4AssistantConfig::from_json(
            &fs::read_to_string(testdata_path("google_31b_assistant_config.json")).unwrap(),
        )
        .unwrap();
        let g31_target = model_cfg_from("google_31b_config.json");
        assert_eq!(g31_asst.target_mismatches(&g31_target, Some(262_144)), None);

        let g26_asst = Gemma4AssistantConfig::from_json(
            &fs::read_to_string(testdata_path("google_26b_assistant_config.json")).unwrap(),
        )
        .unwrap();
        let g26_target = model_cfg_from("google_26b_config.json");
        assert_eq!(g26_asst.target_mismatches(&g26_target, Some(262_144)), None);

        // Cross-tier mismatch (26B assistant on 31B target) refuses clearly by hidden size.
        let cross = g26_asst
            .target_mismatches(&g31_target, Some(262_144))
            .unwrap();
        assert!(cross.contains("backbone_hidden_size"), "{cross}");

        // Non-Gemma4 target refuses clearly.
        let mut non_g4 = tiny_31b_target.clone();
        non_g4.gemma4 = None;
        let err = tiny_31b_asst.target_mismatches(&non_g4, Some(256)).unwrap();
        assert!(err.contains("Gemma 4"), "{err}");

        // Unsupported config flags refuse before weight loading.
        let mut bad_moe = tiny_31b_asst.clone();
        bad_moe.text_config.enable_moe_block = Some(true);
        assert!(bad_moe.validate().is_err());

        let mut bad_kv_shared = tiny_31b_asst.clone();
        bad_kv_shared.text_config.num_kv_shared_layers = 2;
        assert!(bad_kv_shared.validate().is_err());
    }

    #[test]
    fn required_bytes_reads_headers_deterministically() {
        let b31 =
            Gemma4AssistantConfig::required_bytes_for_dir(&testdata_path("tiny_31b_assistant"))
                .unwrap();
        let b26 =
            Gemma4AssistantConfig::required_bytes_for_dir(&testdata_path("tiny_26b_assistant"))
                .unwrap();
        assert!(b31 > 0 && b26 > 0);
    }
}
