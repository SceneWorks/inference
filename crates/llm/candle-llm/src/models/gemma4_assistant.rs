//! Google's KV-sharing speculative assistant draft for Gemma 4 (`Gemma4AssistantForCausalLM`,
//! SW-7412 / feature SW-F397).
//!
//! Unlike standard autoregressive drafts (`CausalLm`) or block drafts (`DFlash2Draft`), Google's
//! Gemma 4 assistant has **zero K/V projections or self KV cache**: every assistant layer projects
//! only queries and cross-attends (`scaling = 1.0`) directly to two donor KV tensors captured from
//! the target decoder — the last `sliding_attention` layer and the last `full_attention` layer.
//!
//! At each speculative step `k`:
//! 1. Concatenate the target's scaled token embedding (`target_embed(last_token_id)`, already scaled
//!    by `√backbone_hidden_size`) first with `last_hidden_state` (`backbone_hidden_size`) second
//!    into `[B, 1, 2 * backbone_hidden_size]`.
//! 2. Project through `pre_projection`, run the 4 KV-shared decoder layers keeping `position_ids`
//!    constant at `current_seq_len` across all `K` draft steps, apply `model.norm`, project to logits
//!    via tied `lm_head` (or optional ordered centroid head, without `final_logit_softcapping`), and
//!    project hidden states via `post_projection` as the next step's `last_hidden_state`.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor, D};
use core_llm::{DecodeBackend, Error as CoreError, LoadSpec, Result as CoreResult};
use serde_json::Value;

use crate::config::{Gemma4Config, LayerAttentionType, ModelConfig};
use crate::device::compute_dtype;
use crate::error::{Error, Result};
use crate::models::llama::CausalLm;
use crate::primitives::attention::{sdpa_gqa, AttnMask, MASK_NEG};
use crate::primitives::nn::{gelu, rms_norm};
use crate::primitives::projection::Projection;
use crate::primitives::rope::{rms_norm_rope, Rope};
use crate::primitives::Weights;
use crate::provider::{LoadMemoryEstimate, SPECULATIVE_MAX_DEPTH};

/// Per-layer RoPE schedule parsed from `rope_parameters.{sliding,full}_attention`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AssistantRope {
    Default {
        theta: f32,
    },
    Proportional {
        theta: f32,
        partial_rotary_factor: f32,
        factor: f32,
    },
}

/// Model type discriminator for Google Gemma 4 assistant checkpoints.
pub const GEMMA4_ASSISTANT_MODEL_TYPE: &str = "gemma4_assistant";
/// Architecture class name for Google Gemma 4 assistant checkpoints.
pub const GEMMA4_ASSISTANT_ARCHITECTURE: &str = "Gemma4AssistantForCausalLM";

/// Donor K/V tensors captured from the target Gemma 4 decoder for a forward step of
/// [`Gemma4Assistant`].
#[derive(Clone, Debug)]
pub struct Gemma4SharedKv {
    /// Post-`k_norm`, post-RoPE keys from the target's last sliding-attention layer
    /// (`[B, num_sliding_kv_heads, kv_len, sliding_head_dim]`).
    pub sliding_k: Tensor,
    /// Post-`v_norm` values from the target's last sliding-attention layer
    /// (`[B, num_sliding_kv_heads, kv_len, sliding_head_dim]`).
    pub sliding_v: Tensor,
    /// Post-`k_norm`, post-RoPE keys from the target's last full-attention layer
    /// (`[B, num_full_kv_heads, kv_len, full_head_dim]`).
    pub full_k: Tensor,
    /// Post-`v_norm` values from the target's last full-attention layer
    /// (`[B, num_full_kv_heads, kv_len, full_head_dim]`).
    pub full_v: Tensor,
}

impl Gemma4SharedKv {
    /// Validate batch consistency and move tensors to `device` / `dtype` only when needed.
    pub fn to_device_dtype(&self, device: &Device, dtype: DType) -> Result<Self> {
        let conv = |t: &Tensor| -> Result<Tensor> {
            let t = if t.device().same_device(device) {
                t.clone()
            } else {
                t.to_device(device)?
            };
            let t = if t.dtype() == dtype {
                t
            } else {
                t.to_dtype(dtype)?
            };
            if t.is_contiguous() {
                Ok(t)
            } else {
                Ok(t.contiguous()?)
            }
        };
        Ok(Self {
            sliding_k: conv(&self.sliding_k)?,
            sliding_v: conv(&self.sliding_v)?,
            full_k: conv(&self.full_k)?,
            full_v: conv(&self.full_v)?,
        })
    }

    /// Filter active batch lanes cleanly (used when batch requests retire mid-decode).
    pub fn retain_lanes(&self, keep: &[usize]) -> Result<Self> {
        let idx: Vec<u32> = keep.iter().map(|&i| i as u32).collect();
        let dev = self.sliding_k.device();
        let index = Tensor::from_vec(idx, keep.len(), dev)?;
        Ok(Self {
            sliding_k: self.sliding_k.contiguous()?.index_select(&index, 0)?,
            sliding_v: self.sliding_v.contiguous()?.index_select(&index, 0)?,
            full_k: self.full_k.contiguous()?.index_select(&index, 0)?,
            full_v: self.full_v.contiguous()?.index_select(&index, 0)?,
        })
    }
}

/// Output of one forward pass of [`Gemma4Assistant`].
#[derive(Debug)]
pub struct Gemma4AssistantStepOutput {
    /// Vocabulary logits `[B, q_len, vocab_size]` (no `final_logit_softcapping`).
    pub logits: Tensor,
    /// Projected target hidden state `[B, q_len, backbone_hidden_size]` fed into step `t + 1`.
    pub last_hidden_state: Tensor,
    /// Output of `pre_projection` `[B, q_len, hidden_size]` (retained for parity verification).
    pub pre_projected: Tensor,
}

/// Target Gemma 4 model variant for `speculative: auto` assistant draft preference lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4TargetKind {
    Dense31B,
    Moe26B,
    Other,
}

impl Gemma4TargetKind {
    pub fn from_config(cfg: &ModelConfig) -> Self {
        if !cfg.is_gemma4() {
            return Self::Other;
        }
        if cfg.gemma4_moe().is_some() {
            Self::Moe26B
        } else {
            Self::Dense31B
        }
    }
}

/// One row of the `speculative: auto` assistant-draft decision table (`SW-7412`, E6/AC2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoAssistantDraftDecision {
    pub backend: DecodeBackend,
    pub target: Gemma4TargetKind,
    pub tier: &'static str,
    pub prefer: bool,
    pub reason: &'static str,
}

/// Measured/admitted `speculative: auto` preference for Google Gemma 4 assistant drafts on Candle.
/// Future `SW-7413` DFlash2 block-draft entries rank above `DraftModel` in `resolve_auto_candidates`
/// when `auto_prefers_block_draft` is set; when an assistant draft is installed alongside a Gemma 4
/// target on these backend/model/tier combinations, `speculative: auto` enables it cleanly.
pub const AUTO_ASSISTANT_DRAFT_DECISIONS: &[AutoAssistantDraftDecision] = &[
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Dense31B,
        tier: "bf16",
        prefer: true,
        reason: "SW-7416 AT3 CUDA (run 47725828253): assistant-31b 42.8 tok/s (2.12x vs plain 20.2)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Dense31B,
        tier: "q8",
        prefer: true,
        reason: "SW-7416 AT3 CUDA (run 47724507351): assistant-31b 52.5 tok/s (1.82x vs plain 28.9)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Dense31B,
        tier: "q4",
        prefer: true,
        reason: "SW-7416 AT3 CUDA (run 47722813402): assistant-31b 55.9 tok/s (auto 59.3, 1.14x vs plain 52.0)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Dense31B,
        tier: "nvfp4",
        prefer: true,
        reason: "SW-7412 Google 31B KV-shared assistant on NVFP4 target",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Moe26B,
        tier: "bf16",
        prefer: false,
        reason: "SW-7416 AT3 CUDA (run 47725836263): plain 46.1 tok/s beats speculative (auto w/ prompt_lookup 32.7, 0.71x)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Moe26B,
        tier: "q8",
        prefer: false,
        reason: "SW-7416 AT3 CUDA (run 47724515295): plain 113.5 tok/s beats assistant 92.4 (0.81x) and prompt_lookup 96.0 (0.85x)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Moe26B,
        tier: "q4",
        prefer: false,
        reason: "SW-7416 AT3 CUDA (run 47723324902): plain 131.0 tok/s beats assistant 81.7 (0.62x) and prompt_lookup 65.7 (0.50x)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCuda,
        target: Gemma4TargetKind::Moe26B,
        tier: "nvfp4",
        prefer: false,
        reason: "SW-7416 AT3 CUDA (runs 47723324902/47724515295/47725836263): plain decode beats speculative on CUDA 26B-A4B MoE",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCpu,
        target: Gemma4TargetKind::Dense31B,
        tier: "f32",
        prefer: true,
        reason: "SW-7412 Candle CPU assistant draft (31B)",
    },
    AutoAssistantDraftDecision {
        backend: DecodeBackend::CandleCpu,
        target: Gemma4TargetKind::Moe26B,
        tier: "f32",
        prefer: true,
        reason: "SW-7412 Candle CPU assistant draft (26B-A4B MoE)",
    },
];

/// Whether `speculative: auto` prefers a resident Gemma 4 assistant draft for `backend`,
/// `target_cfg`, and resident target `tier`.
pub fn auto_prefers_gemma4_assistant(
    backend: DecodeBackend,
    target_cfg: &ModelConfig,
    tier: Option<&str>,
) -> bool {
    let target = Gemma4TargetKind::from_config(target_cfg);
    if target == Gemma4TargetKind::Other {
        return false;
    }
    if let Some(tier) = tier {
        if let Some(row) = AUTO_ASSISTANT_DRAFT_DECISIONS
            .iter()
            .find(|r| r.backend == backend && r.target == target && r.tier == tier)
        {
            return row.prefer;
        }
    }
    // SW-7416 AT3 CUDA (runs 47723324902/47724515295/47725836263): plain decode beats speculative
    // on every CUDA Gemma 4 26B-A4B MoE tier, so never prefer the assistant under `auto` even if
    // `tier` is unknown/omitted.
    if backend == DecodeBackend::CandleCuda && target == Gemma4TargetKind::Moe26B {
        return false;
    }
    matches!(
        backend,
        DecodeBackend::CandleCuda | DecodeBackend::CandleCpu
    )
}

/// Returns `true` iff `dir/config.json` describes a `Gemma4AssistantForCausalLM` checkpoint.
pub fn is_gemma4_assistant_dir(dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
        return false;
    };
    is_gemma4_assistant_json(&v)
}

/// Returns `true` iff parsed `config.json` describes `Gemma4AssistantForCausalLM`.
pub fn is_gemma4_assistant_json(v: &Value) -> bool {
    v.get("model_type").and_then(Value::as_str) == Some(GEMMA4_ASSISTANT_MODEL_TYPE)
        || v.get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|a| {
                a.iter()
                    .any(|x| x.as_str() == Some(GEMMA4_ASSISTANT_ARCHITECTURE))
            })
}

/// Parsed and validated configuration for `Gemma4AssistantForCausalLM`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4AssistantConfig {
    pub backbone_hidden_size: usize,
    pub num_centroids: usize,
    pub centroid_intermediate_top_k: usize,
    pub use_ordered_embeddings: bool,
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_kv_shared_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f64,
    pub attention_k_eq_v: bool,
    pub final_logit_softcapping: Option<f32>,
    pub max_position_embeddings: Option<usize>,
    pub layer_types: Vec<LayerAttentionType>,
    pub rope_sliding: AssistantRope,
    pub rope_full: AssistantRope,
    pub default_num_assistant_tokens: Option<u32>,
}

impl Gemma4AssistantConfig {
    /// Load and validate `config.json` (and optional `generation_config.json`) in `dir`.
    pub fn from_dir(dir: &Path) -> CoreResult<Self> {
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| {
            CoreError::Load(format!(
                "gemma4_assistant: failed to read {}: {e}",
                cfg_path.display()
            ))
        })?;
        let cfg_json: Value = serde_json::from_slice(&cfg_bytes).map_err(|e| {
            CoreError::Load(format!(
                "gemma4_assistant: invalid JSON in {}: {e}",
                cfg_path.display()
            ))
        })?;
        let gen_json = std::fs::read(dir.join("generation_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok());
        Self::from_json(&cfg_json, gen_json.as_ref())
    }

    /// Parse and validate `config.json` and optional `generation_config.json`.
    pub fn from_json(v: &Value, generation_config: Option<&Value>) -> CoreResult<Self> {
        let model_type = v.get("model_type").and_then(Value::as_str);
        if model_type != Some(GEMMA4_ASSISTANT_MODEL_TYPE) {
            return Err(CoreError::Load(format!(
                "gemma4_assistant: expected `model_type: \"gemma4_assistant\"`, got {model_type:?}"
            )));
        }
        let has_arch = v
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|a| {
                a.iter()
                    .any(|x| x.as_str() == Some(GEMMA4_ASSISTANT_ARCHITECTURE))
            });
        if !has_arch {
            return Err(CoreError::Load(
                "gemma4_assistant: `architectures` must contain `Gemma4AssistantForCausalLM`"
                    .into(),
            ));
        }

        let backbone_hidden_size = req_usize(v, "backbone_hidden_size")?;
        if backbone_hidden_size == 0 {
            return Err(CoreError::Load(
                "gemma4_assistant: `backbone_hidden_size` must be > 0".into(),
            ));
        }
        let use_ordered_embeddings = v
            .get("use_ordered_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let num_centroids = v
            .get("num_centroids")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let centroid_intermediate_top_k = v
            .get("centroid_intermediate_top_k")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let tc = v.get("text_config").unwrap_or(v);
        let vocab_size = req_usize(tc, "vocab_size")?;
        let hidden_size = req_usize(tc, "hidden_size")?;
        let intermediate_size = req_usize(tc, "intermediate_size")?;
        let num_hidden_layers = req_usize(tc, "num_hidden_layers")?;
        let num_kv_shared_layers = tc
            .get("num_kv_shared_layers")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(num_hidden_layers);
        let num_attention_heads = req_usize(tc, "num_attention_heads")?;
        let num_key_value_heads = req_usize(tc, "num_key_value_heads")?;
        let num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(num_key_value_heads);
        let head_dim = req_usize(tc, "head_dim")?;
        let global_head_dim = tc
            .get("global_head_dim")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(head_dim);
        let sliding_window = req_usize(tc, "sliding_window")?;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6);
        let attention_k_eq_v = tc
            .get("attention_k_eq_v")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let final_logit_softcapping = tc
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .map(|x| x as f32);
        let max_position_embeddings = tc
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .filter(|&x| x > 0);

        if let Some(act) = tc.get("hidden_activation").and_then(Value::as_str) {
            if act != "gelu_pytorch_tanh" {
                return Err(CoreError::Load(format!(
                    "gemma4_assistant: unsupported `hidden_activation` {act:?} (expected `gelu_pytorch_tanh`)"
                )));
            }
        }
        if vocab_size == 0
            || hidden_size == 0
            || intermediate_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || num_key_value_heads == 0
            || num_global_key_value_heads == 0
            || head_dim == 0
            || global_head_dim == 0
            || sliding_window == 0
            || !rms_norm_eps.is_finite()
            || rms_norm_eps <= 0.0
        {
            return Err(CoreError::Load(
                "gemma4_assistant: all model dimensions and `rms_norm_eps` must be finite positive numbers"
                    .into(),
            ));
        }
        if num_kv_shared_layers != num_hidden_layers {
            return Err(CoreError::Load(format!(
                "gemma4_assistant: expected all {num_hidden_layers} layers to share target KV (`num_kv_shared_layers={num_kv_shared_layers}`)"
            )));
        }
        if num_attention_heads % num_key_value_heads != 0
            || num_attention_heads % num_global_key_value_heads != 0
        {
            return Err(CoreError::Load(format!(
                "gemma4_assistant: `num_attention_heads` ({num_attention_heads}) must be divisible by `num_key_value_heads` ({num_key_value_heads}) and `num_global_key_value_heads` ({num_global_key_value_heads})"
            )));
        }
        if use_ordered_embeddings
            && (num_centroids == 0
                || centroid_intermediate_top_k == 0
                || centroid_intermediate_top_k > num_centroids
                || vocab_size % num_centroids != 0)
        {
            return Err(CoreError::Load(format!(
                "gemma4_assistant: invalid ordered embedding geometry (vocab={vocab_size}, centroids={num_centroids}, top_k={centroid_intermediate_top_k})"
            )));
        }

        let raw_types = tc
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                CoreError::Load("gemma4_assistant: missing `text_config.layer_types`".into())
            })?;
        let mut layer_types = Vec::with_capacity(raw_types.len());
        for entry in raw_types {
            match entry.as_str() {
                Some("sliding_attention") => layer_types.push(LayerAttentionType::Sliding),
                Some("full_attention") => layer_types.push(LayerAttentionType::Full),
                other => {
                    return Err(CoreError::Load(format!(
                        "gemma4_assistant: unsupported layer type {other:?}"
                    )));
                }
            }
        }
        if layer_types.len() != num_hidden_layers {
            return Err(CoreError::Load(format!(
                "gemma4_assistant: `layer_types` length {} does not match `num_hidden_layers` {num_hidden_layers}",
                layer_types.len()
            )));
        }

        let (rope_sliding, rope_full) = parse_assistant_ropes(tc)?;

        let default_num_assistant_tokens = generation_config
            .and_then(|g| g.get("num_assistant_tokens"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(SPECULATIVE_MAX_DEPTH));

        Ok(Self {
            backbone_hidden_size,
            num_centroids,
            centroid_intermediate_top_k,
            use_ordered_embeddings,
            tie_word_embeddings,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_kv_shared_layers,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            sliding_window,
            rms_norm_eps,
            attention_k_eq_v,
            final_logit_softcapping,
            max_position_embeddings,
            layer_types,
            rope_sliding,
            rope_full,
            default_num_assistant_tokens,
        })
    }

    /// Context window limit (`0` indicates unbounded / governed by target).
    pub fn context_window(&self) -> usize {
        self.max_position_embeddings.unwrap_or(0)
    }

    /// Verify geometry compatibility against a loaded Gemma 4 target model (`E9`: provider/repo agnostic).
    pub fn validate_target_compatibility(
        &self,
        target: &CausalLm,
        tokenizer_vocab: usize,
    ) -> std::result::Result<(), String> {
        let tcfg = target.config();
        let Some(g4) = tcfg.gemma4.as_deref() else {
            return Err("gemma4_assistant: target model is not a Gemma 4 causal decoder".into());
        };
        let t_hidden = usize::try_from(tcfg.hidden_size).unwrap_or(0);
        if self.backbone_hidden_size != t_hidden {
            return Err(format!(
                "gemma4_assistant: backbone_hidden_size {} does not match target hidden_size {t_hidden}",
                self.backbone_hidden_size
            ));
        }
        let t_vocab = usize::try_from(tcfg.vocab_size).unwrap_or(0);
        if self.vocab_size != t_vocab {
            return Err(format!(
                "gemma4_assistant: vocab_size {} does not match target vocab_size {t_vocab}",
                self.vocab_size
            ));
        }
        if tokenizer_vocab != t_vocab {
            return Err(format!(
                "gemma4_assistant: target tokenizer vocab {tokenizer_vocab} does not match model vocab_size {t_vocab}"
            ));
        }
        let Some((sliding_donor, full_donor)) = gemma4_shared_kv_donor_layers(g4) else {
            return Err(
                "gemma4_assistant: target model lacks both caching sliding_attention and full_attention layers"
                    .into(),
            );
        };
        let t_sliding = tcfg.layer_attention(sliding_donor);
        if t_sliding.num_kv_heads as usize != self.num_key_value_heads
            || t_sliding.head_dim as usize != self.head_dim
        {
            return Err(format!(
                "gemma4_assistant: sliding donor geometry ({}, {}) != assistant ({}, {})",
                t_sliding.num_kv_heads, t_sliding.head_dim, self.num_key_value_heads, self.head_dim
            ));
        }
        let t_full = tcfg.layer_attention(full_donor);
        if t_full.num_kv_heads as usize != self.num_global_key_value_heads
            || t_full.head_dim as usize != self.global_head_dim
        {
            return Err(format!(
                "gemma4_assistant: full donor geometry ({}, {}) != assistant ({}, {})",
                t_full.num_kv_heads,
                t_full.head_dim,
                self.num_global_key_value_heads,
                self.global_head_dim
            ));
        }
        Ok(())
    }

    pub fn rope_sliding(&self) -> Rope {
        build_layer_rope(&self.rope_sliding, self.head_dim as i32)
    }

    pub fn rope_full(&self) -> Rope {
        build_layer_rope(&self.rope_full, self.global_head_dim as i32)
    }
}

/// Donor `(sliding_layer, full_layer)` indices for Gemma 4 shared KV capture.
pub fn gemma4_shared_kv_donor_layers(g4: &Gemma4Config) -> Option<(usize, usize)> {
    let sliding = (0..g4.layer_types.len())
        .rfind(|&i| !g4.is_kv_shared(i) && g4.layer_types[i] == LayerAttentionType::Sliding)?;
    let full = (0..g4.layer_types.len())
        .rfind(|&i| !g4.is_kv_shared(i) && g4.layer_types[i] == LayerAttentionType::Full)?;
    Some((sliding, full))
}

fn req_usize(v: &Value, key: &str) -> CoreResult<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| CoreError::Load(format!("gemma4_assistant: missing integer `{key}`")))
}

fn parse_assistant_ropes(tc: &Value) -> CoreResult<(AssistantRope, AssistantRope)> {
    let default_sliding = AssistantRope::Default { theta: 10_000.0 };
    let default_full = AssistantRope::Proportional {
        theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        factor: 1.0,
    };
    let Some(rp) = tc.get("rope_parameters").and_then(Value::as_object) else {
        return Ok((default_sliding, default_full));
    };
    let sliding = match rp.get("sliding_attention") {
        Some(obj) => parse_one_rope(obj, "sliding_attention")?,
        None => default_sliding,
    };
    let full = match rp.get("full_attention") {
        Some(obj) => parse_one_rope(obj, "full_attention")?,
        None => default_full,
    };
    Ok((sliding, full))
}

fn parse_one_rope(v: &Value, name: &str) -> CoreResult<AssistantRope> {
    let obj = v.as_object().ok_or_else(|| {
        CoreError::Load(format!(
            "gemma4_assistant: `rope_parameters.{name}` must be an object"
        ))
    })?;
    let rope_type = obj
        .get("rope_type")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let theta = obj
        .get("rope_theta")
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(10_000.0);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(CoreError::Load(format!(
            "gemma4_assistant: invalid `rope_theta` {theta} in `rope_parameters.{name}`"
        )));
    }
    match rope_type {
        "default" => {
            if obj.contains_key("factor") {
                return Err(CoreError::Load(format!(
                    "gemma4_assistant: `factor` is invalid on default RoPE schedule `{name}`"
                )));
            }
            Ok(AssistantRope::Default { theta })
        }
        "proportional" => {
            let partial_rotary_factor = obj
                .get("partial_rotary_factor")
                .and_then(Value::as_f64)
                .map(|x| x as f32)
                .unwrap_or(0.25);
            let factor = obj
                .get("factor")
                .and_then(Value::as_f64)
                .map(|x| x as f32)
                .unwrap_or(1.0);
            if !partial_rotary_factor.is_finite()
                || partial_rotary_factor <= 0.0
                || partial_rotary_factor > 1.0
                || !factor.is_finite()
                || factor <= 0.0
            {
                return Err(CoreError::Load(format!(
                    "gemma4_assistant: invalid proportional RoPE parameters in `{name}`"
                )));
            }
            Ok(AssistantRope::Proportional {
                theta,
                partial_rotary_factor,
                factor,
            })
        }
        other => Err(CoreError::Load(format!(
            "gemma4_assistant: unsupported `rope_type` {other:?} in `rope_parameters.{name}`"
        ))),
    }
}

fn build_layer_rope(lr: &AssistantRope, head_dim: i32) -> Rope {
    match *lr {
        AssistantRope::Default { theta } => Rope::standard(head_dim, theta),
        AssistantRope::Proportional {
            theta,
            partial_rotary_factor,
            factor,
        } => Rope::proportional(head_dim, theta, partial_rotary_factor, factor),
    }
}

/// Price memory requirements of a `Gemma4AssistantForCausalLM` draft without reading tensor data.
pub fn gemma4_assistant_load_memory_estimate(
    spec: &LoadSpec,
    cuda: bool,
    device: Option<&Device>,
) -> Option<CoreResult<LoadMemoryEstimate>> {
    let dir = spec.source_path();
    if !is_gemma4_assistant_dir(dir) {
        return None;
    }
    Some((|| {
        let _cfg = Gemma4AssistantConfig::from_dir(dir)?;
        let shards = safetensor_shards(dir)?;
        let payload = core_llm::checkpoint_payload_bytes(dir)?;
        let target_elem_bytes = if cuda {
            2u64
        } else {
            device.map_or(4u64, |d| compute_dtype(d).size_in_bytes() as u64)
        };
        let mut device_bytes = 0u64;
        let mut host_staging = 0u64;
        for shard in &shards {
            let file_bytes = std::fs::metadata(shard)
                .map_err(|e| CoreError::Load(format!("{}: {e}", shard.display())))?
                .len();
            let header = read_safetensors_header(shard)?;
            host_staging = host_staging.max(file_bytes);
            if let Some(map) = header.as_object() {
                for (name, entry) in map {
                    if name == "__metadata__" {
                        continue;
                    }
                    let elems = entry
                        .get("shape")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_u64)
                                .fold(1u64, u64::saturating_mul)
                        })
                        .unwrap_or(0);
                    let elem_size = if name.ends_with("token_ordering") {
                        4u64
                    } else {
                        target_elem_bytes
                    };
                    device_bytes = device_bytes.saturating_add(elems.saturating_mul(elem_size));
                }
            }
        }
        let host_required = if cuda {
            host_staging.min(payload).max(4 * 1024 * 1024)
        } else {
            device_bytes
        };
        Ok(LoadMemoryEstimate {
            payload_bytes: payload,
            host_required_bytes: host_required,
            device_required_bytes: cuda.then_some(device_bytes),
            prefix_cache_bytes: 0,
            source_bytes: 0,
            cast_copy_bytes: 0,
            quantized_copy_bytes: 0,
            graph_param_cache_bytes: 0,
        })
    })())
}

/// Request-level dynamic memory overhead for a `Gemma4Assistant` draft step of batch size 1.
/// The assistant holds no KV cache; only `[1, 2 * backbone]` / `[1, hidden]` / `[1, vocab]` step
/// activations and the single temporary soft-vocab logit buffer exist during a draft step.
pub fn gemma4_assistant_request_bytes(assistant: &Gemma4Assistant) -> Option<u64> {
    let elem = assistant.dtype.size_in_bytes() as u64;
    let b = assistant.cfg.backbone_hidden_size as u64;
    let h = assistant.cfg.hidden_size as u64;
    let i = assistant.cfg.intermediate_size as u64;
    let v = assistant.cfg.vocab_size as u64;
    let step_bytes = (2u64
        .saturating_mul(b)
        .saturating_add(4 * h)
        .saturating_add(3 * i)
        .saturating_add(v))
    .saturating_mul(elem);
    Some(step_bytes)
}

fn safetensor_shards(dir: &Path) -> CoreResult<Vec<std::path::PathBuf>> {
    let mut shards: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| CoreError::Load(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(CoreError::Load(format!(
            "gemma4_assistant: no .safetensors files in {}",
            dir.display()
        )));
    }
    Ok(shards)
}

fn read_safetensors_header(path: &Path) -> CoreResult<Value> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| CoreError::Load(format!("{}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| CoreError::Load(format!("{}: {e}", path.display())))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(CoreError::Load(format!(
            "gemma4_assistant: invalid safetensors header length {header_len} in {}",
            path.display()
        )));
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| CoreError::Load(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&header_bytes)
        .map_err(|e| CoreError::Load(format!("{}: invalid header JSON: {e}", path.display())))
}

/// Optional ordered-centroid vocabulary head (`Gemma4AssistantMaskedEmbedder`).
pub struct Gemma4AssistantMaskedEmbedder {
    centroids: Projection,
    canonical_positions_per_cluster: Tensor,
    num_centroids: usize,
    vocab_size: usize,
    vocab_size_per_centroid: usize,
    top_k: usize,
    hidden_size: usize,
}

impl Gemma4AssistantMaskedEmbedder {
    /// Construct from explicit tensors (used both during checkpoint load and `ordered_head` parity).
    #[allow(clippy::too_many_arguments)]
    pub fn from_tensors(
        centroids_weight: Tensor,
        token_ordering: &Tensor,
        num_centroids: usize,
        top_k: usize,
        vocab_size: usize,
        hidden_size: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if num_centroids == 0 || !vocab_size.is_multiple_of(num_centroids) {
            return Err(Error::Config(format!(
                "ordered_head: vocab_size {vocab_size} must be divisible by num_centroids {num_centroids}"
            )));
        }
        if top_k == 0 || top_k > num_centroids {
            return Err(Error::Config(format!(
                "ordered_head: centroid_intermediate_top_k {top_k} must be in 1..={num_centroids}"
            )));
        }
        let cw = if centroids_weight.device().same_device(device) {
            centroids_weight
        } else {
            centroids_weight.to_device(device)?
        };
        let cw = if cw.dtype() == dtype {
            cw
        } else {
            cw.to_dtype(dtype)?
        };
        let centroids = Projection::load(cw, None)?;

        let ordering_u32 = tensor_to_u32_vec(token_ordering)?;
        if ordering_u32.len() != vocab_size {
            return Err(Error::Config(format!(
                "ordered_head: token_ordering len {} != vocab_size {vocab_size}",
                ordering_u32.len()
            )));
        }
        let vocab_size_per_centroid = vocab_size / num_centroids;
        let canonical_positions_per_cluster = Tensor::from_vec(
            ordering_u32,
            (num_centroids, vocab_size_per_centroid),
            device,
        )?;
        Ok(Self {
            centroids,
            canonical_positions_per_cluster,
            num_centroids,
            vocab_size,
            vocab_size_per_centroid,
            top_k,
            hidden_size,
        })
    }

    /// Cluster logits `[B, L, num_centroids]`, top-`K` cluster indices `[B, L, top_k]`,
    /// selected canonical vocabulary indices `[B, L, top_k, vocab_per_centroid]`, and masked
    /// full-vocab logits `[B, L, vocab_size]`.
    pub fn forward_detailed(
        &self,
        hidden_states: &Tensor,
        lm_head_weight: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (batch, seq_len, hidden) = hidden_states.dims3()?;
        if hidden != self.hidden_size {
            return Err(Error::Msg(format!(
                "ordered_head: hidden dim {hidden} != configured {}",
                self.hidden_size
            )));
        }
        let centroid_logits = self.centroids.forward(hidden_states)?;
        let top_k_indices = centroid_logits
            .to_dtype(DType::F32)?
            .arg_sort_last_dim(false)?
            .narrow(D::Minus1, 0, self.top_k)?
            .contiguous()?;

        let flat_topk = top_k_indices.reshape((batch * seq_len * self.top_k,))?;
        let selected_canonical = self
            .canonical_positions_per_cluster
            .index_select(&flat_topk, 0)?
            .reshape((batch, seq_len, self.top_k, self.vocab_size_per_centroid))?;

        let active_k = self.top_k * self.vocab_size_per_centroid;
        let selected_flat = selected_canonical.reshape((batch * seq_len * active_k,))?;
        let selected_embeddings = lm_head_weight.index_select(&selected_flat, 0)?.reshape((
            batch,
            seq_len,
            active_k,
            self.hidden_size,
        ))?;

        let h_q = hidden_states.unsqueeze(D::Minus2)?; // [B, L, 1, D]
        let selected_logits = h_q
            .matmul(&selected_embeddings.transpose(D::Minus2, D::Minus1)?)?
            .squeeze(D::Minus2)?; // [B, L, active_k]

        let min_val = selected_logits
            .to_dtype(DType::F32)?
            .min_all()?
            .to_scalar::<f32>()?;
        let mask_value = min_val - 1.0f32;
        let output = Tensor::full(
            mask_value,
            (batch, seq_len, self.vocab_size),
            hidden_states.device(),
        )?
        .to_dtype(selected_logits.dtype())?;
        let scatter_idx = selected_canonical.reshape((batch, seq_len, active_k))?;
        output.scatter_set(&scatter_idx, &selected_logits, D::Minus1)?;

        Ok((centroid_logits, top_k_indices, selected_canonical, output))
    }

    /// Masked vocabulary logits `[B, L, vocab_size]`.
    pub fn forward(&self, hidden_states: &Tensor, lm_head_weight: &Tensor) -> Result<Tensor> {
        let (_, _, _, logits) = self.forward_detailed(hidden_states, lm_head_weight)?;
        Ok(logits)
    }

    pub fn num_centroids(&self) -> usize {
        self.num_centroids
    }
}

fn tensor_to_u32_vec(t: &Tensor) -> Result<Vec<u32>> {
    let flat = t.to_device(&Device::Cpu)?.flatten_all()?;
    match flat.dtype() {
        DType::U32 => Ok(flat.to_vec1::<u32>()?),
        DType::I64 => {
            let v = flat.to_vec1::<i64>()?;
            v.into_iter()
                .map(|x| {
                    u32::try_from(x).map_err(|_| {
                        Error::Config(format!("negative or out-of-range ordering index {x}"))
                    })
                })
                .collect()
        }
        DType::I32 => {
            let v = flat.to_vec1::<i32>()?;
            v.into_iter()
                .map(|x| {
                    u32::try_from(x).map_err(|_| {
                        Error::Config(format!("negative or out-of-range ordering index {x}"))
                    })
                })
                .collect()
        }
        other => Err(Error::Config(format!(
            "ordered_head: expected integer token_ordering tensor, got {other:?}"
        ))),
    }
}

struct AssistantLayer {
    input_layernorm: Tensor,
    post_attention_layernorm: Tensor,
    pre_feedforward_layernorm: Tensor,
    post_feedforward_layernorm: Tensor,
    layer_scalar: Tensor,
    q_proj: Projection,
    q_norm: Tensor,
    o_proj: Projection,
    gate_proj: Projection,
    up_proj: Projection,
    down_proj: Projection,
    layer_type: LayerAttentionType,
    num_heads: usize,
    head_dim: usize,
}

impl AssistantLayer {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        shared_k: &Tensor,
        shared_v: &Tensor,
        mask: AttnMask<'_>,
        eps: f64,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let normed_in = rms_norm(x, &self.input_layernorm, eps)?;
        let q = self
            .q_proj
            .forward(&normed_in)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let q = rms_norm_rope(&q, &self.q_norm, eps, cos, sin, false)?
            .transpose(1, 2)?
            .contiguous()?;

        // Attention scaling = 1.0 (Gemma 4 + Gemma4Assistant), routed through `AttentionOp`.
        let attn = sdpa_gqa(&q, shared_k, shared_v, 1.0, mask)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        let attn = self.o_proj.forward(&attn)?;
        let attn = rms_norm(&attn, &self.post_attention_layernorm, eps)?;
        let h = x.broadcast_add(&attn)?;

        let ffn_in = rms_norm(&h, &self.pre_feedforward_layernorm, eps)?;
        let gate = gelu(&self.gate_proj.forward(&ffn_in)?)?;
        let up = self.up_proj.forward(&ffn_in)?;
        let ffn = self.down_proj.forward(&gate.mul(&up)?)?;
        let ffn = rms_norm(&ffn, &self.post_feedforward_layernorm, eps)?;
        let out = h.broadcast_add(&ffn)?;
        Ok(out.broadcast_mul(&self.layer_scalar)?)
    }
}

/// Loaded `Gemma4AssistantForCausalLM` draft decoder.
pub struct Gemma4Assistant {
    cfg: Gemma4AssistantConfig,
    dtype: DType,
    device: Device,
    embed_tokens: Tensor,
    lm_head: Projection,
    norm: Tensor,
    pre_projection: Projection,
    post_projection: Projection,
    masked_embedding: Option<Gemma4AssistantMaskedEmbedder>,
    layers: Vec<AssistantLayer>,
    rope_sliding: Rope,
    rope_full: Rope,
}

impl Gemma4Assistant {
    /// Load a `Gemma4AssistantForCausalLM` checkpoint directory onto `device`.
    pub fn load_dir(dir: &Path, device: &Device) -> Result<Self> {
        let cfg = Gemma4AssistantConfig::from_dir(dir).map_err(|e| Error::Config(e.to_string()))?;
        let weights = Weights::from_dir_with_cancel(dir, device, None)?;
        Self::from_weights(cfg, &weights, device)
    }

    /// Build from an in-memory map (used by tests or synthetic fixtures).
    pub fn from_map(
        cfg: Gemma4AssistantConfig,
        tensors: HashMap<String, Tensor>,
        device: &Device,
    ) -> Result<Self> {
        let weights = Weights::from_map(tensors, device.clone());
        Self::from_weights(cfg, &weights, device)
    }

    /// Construct from already-mapped `Weights` onto `device` in `compute_dtype(device)`.
    pub fn from_weights(cfg: Gemma4AssistantConfig, w: &Weights, device: &Device) -> Result<Self> {
        let dtype = compute_dtype(device);
        let load_dense = |key: &str| -> Result<Tensor> {
            let t = w.require(key)?;
            let t = if t.device().same_device(device) {
                t.clone()
            } else {
                t.to_device(device)?
            };
            if t.dtype() == dtype {
                Ok(t)
            } else {
                Ok(t.to_dtype(dtype)?)
            }
        };
        let load_proj =
            |key: &str| -> Result<Projection> { Projection::load(load_dense(key)?, None) };

        let embed_tokens = load_dense("model.embed_tokens.weight")?;
        let lm_head = if w.shape("lm_head.weight").is_some() {
            load_proj("lm_head.weight")?
        } else {
            // Shallow refcounted clone shares storage on device when tied.
            Projection::load(embed_tokens.clone(), None)?
        };
        let norm = load_dense("model.norm.weight")?;
        let pre_projection = load_proj("pre_projection.weight")?;
        let post_projection = load_proj("post_projection.weight")?;

        let masked_embedding = if cfg.use_ordered_embeddings {
            let centroids = load_dense("masked_embedding.centroids.weight")?;
            let ordering = w.require("masked_embedding.token_ordering")?;
            Some(Gemma4AssistantMaskedEmbedder::from_tensors(
                centroids,
                ordering,
                cfg.num_centroids,
                cfg.centroid_intermediate_top_k,
                cfg.vocab_size,
                cfg.hidden_size,
                dtype,
                device,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, &layer_type) in cfg.layer_types.iter().enumerate() {
            let p = |suffix: &str| format!("model.layers.{i}.{suffix}");
            let head_dim = match layer_type {
                LayerAttentionType::Sliding => cfg.head_dim,
                LayerAttentionType::Full => cfg.global_head_dim,
            };
            layers.push(AssistantLayer {
                input_layernorm: load_dense(&p("input_layernorm.weight"))?,
                post_attention_layernorm: load_dense(&p("post_attention_layernorm.weight"))?,
                pre_feedforward_layernorm: load_dense(&p("pre_feedforward_layernorm.weight"))?,
                post_feedforward_layernorm: load_dense(&p("post_feedforward_layernorm.weight"))?,
                layer_scalar: load_dense(&p("layer_scalar"))?,
                q_proj: load_proj(&p("self_attn.q_proj.weight"))?,
                q_norm: load_dense(&p("self_attn.q_norm.weight"))?,
                o_proj: load_proj(&p("self_attn.o_proj.weight"))?,
                gate_proj: load_proj(&p("mlp.gate_proj.weight"))?,
                up_proj: load_proj(&p("mlp.up_proj.weight"))?,
                down_proj: load_proj(&p("mlp.down_proj.weight"))?,
                layer_type,
                num_heads: cfg.num_attention_heads,
                head_dim,
            });
        }

        let rope_sliding = cfg.rope_sliding();
        let rope_full = cfg.rope_full();

        Ok(Self {
            cfg,
            dtype,
            device: device.clone(),
            embed_tokens,
            lm_head,
            norm,
            pre_projection,
            post_projection,
            masked_embedding,
            layers,
            rope_sliding,
            rope_full,
        })
    }

    pub fn config(&self) -> &Gemma4AssistantConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Build `[B, 1, 2 * backbone_hidden_size]` inputs from target token embeddings (first) and
    /// `last_hidden_state` (second), matching `Gemma4AssistantCandidateGenerator`.
    pub fn concat_step_inputs(token_embeds: &Tensor, last_hidden_state: &Tensor) -> Result<Tensor> {
        let lhs = if last_hidden_state.dtype() == token_embeds.dtype() {
            last_hidden_state.clone()
        } else {
            last_hidden_state.to_dtype(token_embeds.dtype())?
        };
        let lhs = if lhs.device().same_device(token_embeds.device()) {
            lhs
        } else {
            lhs.to_device(token_embeds.device())?
        };
        Ok(Tensor::cat(&[token_embeds, &lhs], D::Minus1)?)
    }

    /// Build `[B, 1, kv_len]` additive attention masks `(full_mask, sliding_mask)` for a batch
    /// step (`q_len = 1`) matching `Gemma4AssistantForCausalLM::create_attention_masks`.
    ///
    /// * `valid`: optional `[B * kv_len]` validity grid (e.g. left-padding or heterogeneous gap slots).
    /// * `col_rope_pos`: optional `[B * kv_len]` logical token positions per KV column (when provided,
    ///   `seq_lens` must be provided and sliding distance uses `(seq_lens[b] - 1) - col_rope_pos`).
    pub fn build_attention_masks(
        &self,
        batch: usize,
        full_kv_len: usize,
        sliding_kv_len: usize,
        valid: Option<&[bool]>,
        col_rope_pos: Option<(&[i32], &[i32])>,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let full_mask = match valid {
            None => None,
            Some(mask) => {
                if mask.len() != batch * full_kv_len {
                    return Err(Error::Msg(format!(
                        "gemma4_assistant: attention mask len {} != {batch} * {full_kv_len}",
                        mask.len()
                    )));
                }
                if mask.iter().all(|&v| v) {
                    None
                } else {
                    let vals: Vec<f32> = mask
                        .iter()
                        .map(|&v| if v { 0.0 } else { MASK_NEG })
                        .collect();
                    Some(
                        Tensor::from_vec(vals, (batch, 1, 1, full_kv_len), &self.device)?
                            .to_dtype(self.dtype)?,
                    )
                }
            }
        };

        let needs_swa = valid.is_some_and(|v| v.iter().any(|&x| !x))
            || sliding_kv_len > self.cfg.sliding_window + 1;
        let sliding_mask = if !needs_swa {
            None
        } else {
            let mut vals = vec![0.0f32; batch * sliding_kv_len];
            let offset = full_kv_len.saturating_sub(sliding_kv_len);
            let win = self.cfg.sliding_window as i64;
            for b in 0..batch {
                for j in 0..sliding_kv_len {
                    let full_col = offset + j;
                    let is_valid = valid.is_none_or(|m| m[b * full_kv_len + full_col]);
                    let in_window = match col_rope_pos {
                        Some((col_pos, cur_lens)) => {
                            let last_pos = i64::from(cur_lens[b]) - 1;
                            let p = i64::from(col_pos[b * full_kv_len + full_col]);
                            p >= 0 && (last_pos - p).abs() <= win
                        }
                        None => (sliding_kv_len - 1 - j) as i64 <= win,
                    };
                    if !(is_valid && in_window) {
                        vals[b * sliding_kv_len + j] = MASK_NEG;
                    }
                }
            }
            Some(
                Tensor::from_vec(vals, (batch, 1, 1, sliding_kv_len), &self.device)?
                    .to_dtype(self.dtype)?,
            )
        };
        Ok((full_mask, sliding_mask))
    }

    /// Run one assistant forward step from `[B, q_len, 2 * backbone_hidden_size]` embeddings,
    /// `positions` (`len == B * q_len`), and optional `[B * kv_len]` validity mask.
    pub fn forward_step_embeds(
        &self,
        inputs_embeds: &Tensor,
        positions: &[i32],
        shared_kv: &Gemma4SharedKv,
        valid_mask: Option<&[bool]>,
    ) -> Result<Gemma4AssistantStepOutput> {
        let (b, q_len, _) = inputs_embeds.dims3()?;
        if q_len != 1 {
            return Err(Error::Msg(format!(
                "gemma4_assistant: forward_step_embeds expects q_len == 1, got {q_len}"
            )));
        }
        let full_kv_len = shared_kv.full_k.dim(2)?;
        let sliding_kv_len = shared_kv.sliding_k.dim(2)?;
        let (full_mask, sliding_mask) =
            self.build_attention_masks(b, full_kv_len, sliding_kv_len, valid_mask, None)?;
        self.forward_step_embeds_with_masks(
            inputs_embeds,
            positions,
            shared_kv,
            full_mask.as_ref(),
            sliding_mask.as_ref(),
        )
    }

    /// Run one assistant forward step using explicit caller-constructed masks (used by batched
    /// speculative decoding with intra-sequence gap slots).
    pub fn forward_step_embeds_with_masks(
        &self,
        inputs_embeds: &Tensor,
        positions: &[i32],
        shared_kv: &Gemma4SharedKv,
        full_mask: Option<&Tensor>,
        sliding_mask: Option<&Tensor>,
    ) -> Result<Gemma4AssistantStepOutput> {
        let (b, s, width) = inputs_embeds.dims3()?;
        if width != 2 * self.cfg.backbone_hidden_size {
            return Err(Error::Msg(format!(
                "gemma4_assistant: input embed width {width} != {}",
                2 * self.cfg.backbone_hidden_size
            )));
        }
        if positions.len() != b * s {
            return Err(Error::Msg(format!(
                "gemma4_assistant: {} positions for {b}x{s} batch",
                positions.len()
            )));
        }

        let embeds = if inputs_embeds.device().same_device(&self.device) {
            inputs_embeds.clone()
        } else {
            inputs_embeds.to_device(&self.device)?
        };
        let embeds = if embeds.dtype() == self.dtype {
            embeds
        } else {
            embeds.to_dtype(self.dtype)?
        };
        let kv = shared_kv.to_device_dtype(&self.device, self.dtype)?;

        let pre_projected = self.pre_projection.forward(&embeds)?;
        let mut h = pre_projected.clone();

        let (cos_s, sin_s) = self
            .rope_sliding
            .cos_sin_at(positions, self.dtype, &self.device)?;
        let (cos_s, sin_s) = (
            cos_s.reshape((b, s, cos_s.dim(D::Minus1)?))?,
            sin_s.reshape((b, s, sin_s.dim(D::Minus1)?))?,
        );
        let (cos_f, sin_f) = self
            .rope_full
            .cos_sin_at(positions, self.dtype, &self.device)?;
        let (cos_f, sin_f) = (
            cos_f.reshape((b, s, cos_f.dim(D::Minus1)?))?,
            sin_f.reshape((b, s, sin_f.dim(D::Minus1)?))?,
        );

        let full_attn_mask = match full_mask {
            Some(m) => AttnMask::Additive(m),
            None => AttnMask::None,
        };
        let sliding_attn_mask = match sliding_mask {
            Some(m) => AttnMask::Additive(m),
            None => AttnMask::None,
        };

        for layer in &self.layers {
            h = match layer.layer_type {
                LayerAttentionType::Sliding => layer.forward(
                    &h,
                    &cos_s,
                    &sin_s,
                    &kv.sliding_k,
                    &kv.sliding_v,
                    sliding_attn_mask,
                    self.cfg.rms_norm_eps,
                )?,
                LayerAttentionType::Full => layer.forward(
                    &h,
                    &cos_f,
                    &sin_f,
                    &kv.full_k,
                    &kv.full_v,
                    full_attn_mask,
                    self.cfg.rms_norm_eps,
                )?,
            };
        }

        let normed = rms_norm(&h, &self.norm, self.cfg.rms_norm_eps)?;
        let last_hidden_state = self.post_projection.forward(&normed)?;
        let mut logits = if let Some(me) = &self.masked_embedding {
            me.forward(&normed, &self.embed_tokens)?
        } else {
            self.lm_head.forward(&normed)?
        };
        if let Some(cap) = self.cfg.final_logit_softcapping {
            if cap > 0.0 {
                logits = crate::primitives::nn::soft_cap(&logits, cap)?;
            }
        }

        Ok(Gemma4AssistantStepOutput {
            logits,
            last_hidden_state,
            pre_projected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gemma4_testdata_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/gemma4")
    }

    fn tiny_31b_assistant_dir() -> std::path::PathBuf {
        gemma4_testdata_dir().join("tiny_31b_assistant")
    }

    fn google_31b_cfg() -> Value {
        serde_json::from_str(include_str!(
            "../../../testdata/gemma4/google_31b_assistant_config.json"
        ))
        .unwrap()
    }

    fn google_26b_cfg() -> Value {
        serde_json::from_str(include_str!(
            "../../../testdata/gemma4/google_26b_assistant_config.json"
        ))
        .unwrap()
    }

    fn tiny_31b_cfg() -> Value {
        serde_json::from_str(include_str!(
            "../../../testdata/gemma4/tiny_31b_assistant/config.json"
        ))
        .unwrap()
    }

    fn tiny_26b_cfg() -> Value {
        serde_json::from_str(include_str!(
            "../../../testdata/gemma4/tiny_26b_assistant/config.json"
        ))
        .unwrap()
    }

    #[test]
    fn gemma4_assistant_parses_google_and_tiny_configs() {
        for (raw, expected_backbone) in [
            (google_31b_cfg(), 5376usize),
            (google_26b_cfg(), 2816usize),
            (tiny_31b_cfg(), 64usize),
            (tiny_26b_cfg(), 64usize),
        ] {
            let cfg = Gemma4AssistantConfig::from_json(&raw, None).unwrap();
            assert_eq!(cfg.backbone_hidden_size, expected_backbone);
            assert_eq!(cfg.num_hidden_layers, 4);
            assert_eq!(
                cfg.layer_types,
                vec![
                    LayerAttentionType::Sliding,
                    LayerAttentionType::Sliding,
                    LayerAttentionType::Sliding,
                    LayerAttentionType::Full,
                ]
            );
            assert!(!cfg.use_ordered_embeddings);
            assert!(cfg.final_logit_softcapping.is_none());
        }
        let dir = tiny_31b_assistant_dir();
        assert!(is_gemma4_assistant_dir(&dir));
        let cfg = Gemma4AssistantConfig::from_dir(&dir).unwrap();
        assert_eq!(cfg.default_num_assistant_tokens, Some(4));
        assert!(!is_gemma4_assistant_dir(
            &gemma4_testdata_dir().join("tiny_31b")
        ));
    }

    #[test]
    fn gemma4_assistant_refuses_malformed_configs() {
        let mut wrong_type = google_31b_cfg();
        wrong_type["model_type"] = Value::String("gemma4".into());
        assert!(Gemma4AssistantConfig::from_json(&wrong_type, None).is_err());

        let mut wrong_arch = google_31b_cfg();
        wrong_arch["architectures"] = serde_json::json!(["LlamaForCausalLM"]);
        assert!(Gemma4AssistantConfig::from_json(&wrong_arch, None).is_err());

        let mut bad_layers = google_31b_cfg();
        bad_layers["text_config"]["layer_types"] = serde_json::json!(["sliding_attention"]);
        assert!(Gemma4AssistantConfig::from_json(&bad_layers, None).is_err());

        let mut bad_centroids = google_31b_cfg();
        bad_centroids["use_ordered_embeddings"] = Value::Bool(true);
        bad_centroids["num_centroids"] = serde_json::json!(7);
        assert!(Gemma4AssistantConfig::from_json(&bad_centroids, None).is_err());
    }

    #[test]
    fn auto_preference_table_covers_both_targets_on_cuda_and_cpu() {
        let g31_raw: Value = serde_json::from_str(include_str!(
            "../../../testdata/gemma4/tiny_31b/config.json"
        ))
        .unwrap();
        let g26_raw: Value = serde_json::from_str(include_str!(
            "../../../testdata/gemma4/tiny_26b_moe/config.json"
        ))
        .unwrap();
        let g31 = ModelConfig::from_json(&g31_raw).unwrap();
        let g26 = ModelConfig::from_json(&g26_raw).unwrap();

        // SW-7416 AT3 CUDA calibration: 31B dense prefers assistant across bf16/q8/q4/nvfp4,
        // while 26B-A4B MoE stays plain on CUDA across every tier (including None).
        for tier in [
            Some("bf16"),
            Some("q8"),
            Some("q4"),
            Some("nvfp4"),
            Some("f32"),
            None,
        ] {
            assert!(
                auto_prefers_gemma4_assistant(DecodeBackend::CandleCuda, &g31, tier),
                "CUDA 31B should prefer assistant at tier {tier:?}"
            );
            assert!(
                !auto_prefers_gemma4_assistant(DecodeBackend::CandleCuda, &g26, tier),
                "CUDA 26B-A4B MoE must not prefer assistant at tier {tier:?}"
            );
        }
        for tier in [
            Some("bf16"),
            Some("q8"),
            Some("q4"),
            Some("nvfp4"),
            Some("f32"),
            None,
        ] {
            assert!(auto_prefers_gemma4_assistant(
                DecodeBackend::CandleCpu,
                &g31,
                tier
            ));
            assert!(auto_prefers_gemma4_assistant(
                DecodeBackend::CandleCpu,
                &g26,
                tier
            ));
        }
    }
}
