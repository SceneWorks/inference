//! Pure-CPU reference processed-sampling distribution math and snapshot policy-identity
//! observation shared by MLX, Candle, and RL rollout validators (`SW-7298`).
//!
//! Both `mlx-llm` and `candle-llm` route policy-trace sampling through this single mathematical
//! definition so that:
//! - Constraint masking, CTRL repetition penalty, presence penalty (full or generated-only),
//!   temperature scaling, top-k, and top-p nucleus filtering execute in one identical order.
//! - The sampled token ID and its recorded `processed_logprob = ln P_processed(token_id)` are
//!   computed from the exact same post-filter distribution.
//! - Greedy decoding (`temperature <= 0.0`) selects the deterministic lowest-index argmax with
//!   `processed_logprob = 0.0` (`ln 1.0`) under [`SamplingSupportKind::Greedy`](super::SamplingSupportKind::Greedy)
//!   (or [`SamplingSupportKind::Constrained`](super::SamplingSupportKind::Constrained) when a
//!   constraint mask is active).
//! - Stochastic decoding (`temperature > 0.0`) draws by index-order inverse CDF over the surviving
//!   positive-weight support and records exact `ln P_processed(chosen)` accumulated in `f64`.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::path::Path;

use crate::request::Sampling;

use super::interchange::{PolicyIdentity, TemplateIdentity, TrainingBaseFamily};
use super::{
    sha256_bytes_hex, sha256_file_hex, TrainingContractError, QWEN38_OFFICIAL_BASE_CONFIG_SHA256,
    QWEN38_OFFICIAL_BASE_REPO, QWEN38_OFFICIAL_BASE_REVISION, QWEN4_OFFICIAL_BASE_CONFIG_SHA256,
    QWEN4_OFFICIAL_BASE_REPO, QWEN4_OFFICIAL_BASE_REVISION,
};

/// Build the per-token training action mask for one rollout turn:
/// `0` on every prompt / context / tool-output token (`0..prompt_len`), and `1` on every
/// policy-sampled token (`prompt_len..prompt_len + sampled_len`).
pub fn build_action_mask(prompt_len: usize, sampled_len: usize) -> Vec<u8> {
    let mut mask = Vec::with_capacity(prompt_len.saturating_add(sampled_len));
    mask.resize(prompt_len, 0u8);
    mask.resize(prompt_len.saturating_add(sampled_len), 1u8);
    mask
}

/// Validate sampling hyperparameters before applying penalties or constructing a processed
/// distribution.
fn validate_sampling_params(sampling: &Sampling) -> Result<(), TrainingContractError> {
    if !sampling.repetition_penalty.is_finite() || sampling.repetition_penalty <= 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "sampling.repetition_penalty".to_string(),
            reason: format!(
                "repetition_penalty must be finite and > 0.0, got {}",
                sampling.repetition_penalty
            ),
        });
    }
    if !sampling.presence_penalty.is_finite() {
        return Err(TrainingContractError::InvalidField {
            field: "sampling.presence_penalty".to_string(),
            reason: format!(
                "presence_penalty must be finite, got {}",
                sampling.presence_penalty
            ),
        });
    }
    if !sampling.temperature.is_finite() || sampling.temperature < 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "sampling.temperature".to_string(),
            reason: format!(
                "temperature must be finite and >= 0.0, got {}",
                sampling.temperature
            ),
        });
    }
    if !sampling.top_p.is_finite() || sampling.top_p <= 0.0 || sampling.top_p > 1.0 {
        return Err(TrainingContractError::InvalidField {
            field: "sampling.top_p".to_string(),
            reason: format!("top_p must be finite in (0.0, 1.0], got {}", sampling.top_p),
        });
    }
    Ok(())
}

/// Apply constraint mask, CTRL repetition penalty, and presence penalty to a mutable `f32` logits
/// row in place — the exact pre-temperature shaping order shared by MLX and Candle:
///
/// 1. Constraint allow mask (`false` / out-of-range -> `-inf`, refusing an all-false mask).
/// 2. CTRL/HF repetition penalty (distinct token IDs in the trailing `repetition_context` window;
///    negative logits multiplied, non-negative logits divided).
/// 3. Additive presence penalty (distinct token IDs in `history[start..]`, where `start` is
///    `prompt_len.min(history.len())` when `presence_penalty_generated_only` is true, else `0`).
pub fn apply_penalties_and_mask(
    logits: &mut [f32],
    history: &[i32],
    sampling: &Sampling,
    prompt_len: usize,
    allowed: Option<&[bool]>,
) -> Result<(), TrainingContractError> {
    validate_sampling_params(sampling)?;
    if logits.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: "logits".to_string(),
            reason: "logits row must not be empty".to_string(),
        });
    }
    if let Some(mask) = allowed {
        if !mask.iter().take(logits.len()).any(|&a| a) {
            return Err(TrainingContractError::InvalidField {
                field: "allowed".to_string(),
                reason: format!(
                    "constraint mask allows zero tokens in vocabulary of size {}",
                    logits.len()
                ),
            });
        }
        for (i, val) in logits.iter_mut().enumerate() {
            if i >= mask.len() || !mask[i] {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    if sampling.repetition_penalty != 1.0 && sampling.repetition_context > 0 {
        let start = history.len().saturating_sub(sampling.repetition_context);
        let mut penalized = HashSet::with_capacity(history.len() - start);
        for &tok in history[start..].iter().filter(|&&t| penalized.insert(t)) {
            if let Some(slot) = usize::try_from(tok).ok().and_then(|i| logits.get_mut(i)) {
                *slot = if *slot < 0.0 {
                    *slot * sampling.repetition_penalty
                } else {
                    *slot / sampling.repetition_penalty
                };
            }
        }
    }

    if sampling.presence_penalty != 0.0 {
        let start = if sampling.presence_penalty_generated_only {
            prompt_len.min(history.len())
        } else {
            0
        };
        let mut seen = HashSet::with_capacity(history.len().saturating_sub(start));
        for &tok in &history[start..] {
            if seen.insert(tok) {
                if let Some(slot) = usize::try_from(tok).ok().and_then(|i| logits.get_mut(i)) {
                    *slot -= sampling.presence_penalty;
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn is_token_allowed(index: usize, allowed: Option<&[bool]>) -> bool {
    match allowed {
        Some(mask) => mask.get(index).copied().unwrap_or(false),
        None => true,
    }
}

/// Validate allowed logits and return `(argmax_index, max_value)` over finite allowed tokens.
///
/// Fails closed with [`TrainingContractError::InvalidField`] if any allowed logit is `NaN` or
/// `+inf`, or if all allowed logits are `-inf` (leaving zero finite candidates). Initializes
/// tie-breaking from the first finite allowed token rather than unconditional index `0`.
fn validate_allowed_logits_and_argmax(
    v: &[f32],
    allowed: Option<&[bool]>,
) -> Result<(usize, f32), TrainingContractError> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &x) in v.iter().enumerate() {
        if !is_token_allowed(i, allowed) {
            continue;
        }
        if x.is_nan() || x == f32::INFINITY {
            return Err(TrainingContractError::InvalidField {
                field: "logits".to_string(),
                reason: format!("allowed token {i} has non-finite logit ({x})"),
            });
        }
        if x.is_finite() && best.is_none_or(|(_, best_val)| x > best_val) {
            best = Some((i, x));
        }
    }
    best.ok_or_else(|| TrainingContractError::InvalidField {
        field: "logits".to_string(),
        reason: "all allowed logits are -inf (no finite candidate tokens)".to_string(),
    })
}

/// Whether a positive temperature has no finite non-zero `f32` reciprocal.
fn degenerate_temperature(temperature: f32) -> bool {
    if temperature <= 0.0 {
        return false;
    }
    let inv_t = 1.0f32 / temperature;
    !inv_t.is_finite() || inv_t == 0.0
}

/// Descending by weight, ascending by token index on ties.
fn weight_desc_index_asc_f64(a: (usize, f64), b: (usize, f64)) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

enum ProcessedSupport {
    /// Deterministic point mass on a single token (`ln P = 0.0`).
    PointMass(usize),
    /// Positive-weight surviving support sorted ascending by token ID: `(token_id, weight, log_prob)`
    /// with `sum_w = sum(weight) > 0`.
    Categorical {
        entries: Vec<(usize, f64, f64)>,
        sum_w: f64,
    },
}

fn build_processed_support(
    raw_logits: &[f32],
    history: &[i32],
    sampling: &Sampling,
    prompt_len: usize,
    allowed: Option<&[bool]>,
) -> Result<ProcessedSupport, TrainingContractError> {
    validate_sampling_params(sampling)?;
    let mut v = raw_logits.to_vec();
    apply_penalties_and_mask(&mut v, history, sampling, prompt_len, allowed)?;

    let (argmax_idx, max) = validate_allowed_logits_and_argmax(&v, allowed)?;

    if sampling.temperature <= 0.0 || degenerate_temperature(sampling.temperature) {
        return Ok(ProcessedSupport::PointMass(argmax_idx));
    }

    let max_f64 = f64::from(max);
    let temp_f64 = f64::from(sampling.temperature);

    let mut weights: Vec<(usize, f64)> = v
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if is_token_allowed(i, allowed) && x.is_finite() {
                let scaled = (f64::from(x) - max_f64) / temp_f64;
                (i, scaled.exp())
            } else {
                (i, 0.0)
            }
        })
        .collect();

    // Top-k filtering: keep the k highest-weight tokens (descending weight, ties to lower index).
    if sampling.top_k > 0 && sampling.top_k < weights.len() {
        weights
            .select_nth_unstable_by(sampling.top_k - 1, |a, b| weight_desc_index_asc_f64(*a, *b));
        weights.truncate(sampling.top_k);
    }

    // Top-p nucleus filtering: keep the smallest prefix of descending-weight tokens whose
    // cumulative mass reaches `top_p * total`, always keeping at least one token.
    if sampling.top_p < 1.0 {
        weights.sort_unstable_by(|a, b| weight_desc_index_asc_f64(*a, *b));
        let total: f64 = weights.iter().map(|x| x.1).sum();
        let threshold = f64::from(sampling.top_p) * total;
        let mut cum = 0.0f64;
        let mut keep_len = 0usize;
        for &(_, w) in &weights {
            cum += w;
            keep_len += 1;
            if cum >= threshold {
                break;
            }
        }
        weights.truncate(keep_len.max(1));
    }

    // Drop zero-weight / masked entries so impossible tokens are never in the positive support.
    weights.retain(|&(_, w)| w > 0.0 && w.is_finite());
    if weights.is_empty() {
        return Err(TrainingContractError::InvalidField {
            field: "logits".to_string(),
            reason: "processed sampling support collapsed to zero positive-weight tokens"
                .to_string(),
        });
    }

    // Index order for deterministic inverse-CDF draw matching MLX and Candle device/host samplers.
    weights.sort_unstable_by_key(|x| x.0);
    let sum_w: f64 = weights.iter().map(|x| x.1).sum();
    if !(sum_w > 0.0 && sum_w.is_finite()) {
        return Err(TrainingContractError::InvalidField {
            field: "logits".to_string(),
            reason: format!("processed sampling support has invalid normalizer ({sum_w})"),
        });
    }
    let log_z = sum_w.ln();

    let entries = weights
        .into_iter()
        .map(|(idx, w)| {
            let scaled = (f64::from(v[idx]) - max_f64) / temp_f64;
            let lp = (scaled - log_z).min(0.0);
            let lp = if lp == 0.0 { 0.0 } else { lp };
            (idx, w, lp)
        })
        .collect();

    Ok(ProcessedSupport::Categorical { entries, sum_w })
}

/// Compute the full vector of exact `f64` processed log-probabilities `ln P_processed(i)` over
/// `0..raw_logits.len()` after constraint mask, repetition penalty, presence penalty, temperature,
/// top-k, and top-p filtering (`-inf` for tokens outside the filtered sampling support).
pub fn processed_log_probs_f64(
    raw_logits: &[f32],
    history: &[i32],
    sampling: &Sampling,
    prompt_len: usize,
    allowed: Option<&[bool]>,
) -> Result<Vec<f64>, TrainingContractError> {
    let support = build_processed_support(raw_logits, history, sampling, prompt_len, allowed)?;
    let mut out = vec![f64::NEG_INFINITY; raw_logits.len()];
    match support {
        ProcessedSupport::PointMass(idx) => {
            out[idx] = 0.0;
        }
        ProcessedSupport::Categorical { entries, .. } => {
            for (idx, _, lp) in entries {
                out[idx] = lp;
            }
        }
    }
    Ok(out)
}

/// Compute the exact reference `f64` processed log-probability `ln P_processed(token_id)` for one
/// sampled token ID. Returns an error if `token_id` is out of range or has zero probability
/// (`-inf` log-probability) under the processed sampling support.
pub fn processed_token_logprob_f64(
    raw_logits: &[f32],
    token_id: u32,
    history: &[i32],
    sampling: &Sampling,
    prompt_len: usize,
    allowed: Option<&[bool]>,
) -> Result<f64, TrainingContractError> {
    let idx = token_id as usize;
    if idx >= raw_logits.len() {
        return Err(TrainingContractError::InvalidField {
            field: "token_id".to_string(),
            reason: format!(
                "token_id {token_id} out of range for vocab size {}",
                raw_logits.len()
            ),
        });
    }
    let log_probs = processed_log_probs_f64(raw_logits, history, sampling, prompt_len, allowed)?;
    let lp = log_probs[idx];
    if !lp.is_finite() || lp > 0.0 {
        return Err(TrainingContractError::InvalidField {
            field: "processed_logprob".to_string(),
            reason: format!(
                "token_id {token_id} has zero probability / non-finite logprob ({lp}) under processed support"
            ),
        });
    }
    Ok(lp)
}

/// Draw `(sampled_token_id, processed_logprob)` from the exact processed sampling distribution
/// (constraint mask -> repetition penalty -> presence penalty -> temperature -> top-k -> top-p).
///
/// - Greedy (`sampling.temperature <= 0.0`) does **not** invoke `uniform` and returns
///   `(argmax, 0.0)`.
/// - Stochastic (`sampling.temperature > 0.0`) always invokes `uniform` exactly once (preserving
///   seeded RNG stream alignment even on degenerate rows) and draws by index-order inverse CDF
///   over the positive-weight surviving support.
/// - The returned `processed_logprob` is guaranteed finite and `<= 0.0`, computed from the exact
///   same processed distribution that produced `sampled_token_id`.
pub fn sample_processed_with_logprob(
    raw_logits: &[f32],
    history: &[i32],
    sampling: &Sampling,
    prompt_len: usize,
    allowed: Option<&[bool]>,
    uniform: impl FnOnce() -> f32,
) -> Result<(u32, f32), TrainingContractError> {
    let support = build_processed_support(raw_logits, history, sampling, prompt_len, allowed)?;
    if sampling.temperature <= 0.0 {
        let idx = match support {
            ProcessedSupport::PointMass(idx) => idx,
            ProcessedSupport::Categorical { entries, .. } => entries[0].0,
        };
        return Ok((idx as u32, 0.0));
    }

    let u = uniform();
    match support {
        ProcessedSupport::PointMass(idx) => Ok((idx as u32, 0.0)),
        ProcessedSupport::Categorical { entries, sum_w } => {
            let clamped_u = if u.is_finite() {
                u.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let target = f64::from(clamped_u) * sum_w;
            let mut running = 0.0f64;
            let mut chosen = *entries.last().expect("non-empty positive support");
            for &entry in &entries {
                running += entry.1;
                if running > target {
                    chosen = entry;
                    break;
                }
            }
            let lp_f32 = (chosen.2 as f32).min(0.0);
            let lp_f32 = if lp_f32 == 0.0 { 0.0 } else { lp_f32 };
            Ok((chosen.0 as u32, lp_f32))
        }
    }
}

/// Provider-observed base checkpoint and template provenance recorded at snapshot load time
/// (`SW-7298`). Combined with the active adapter digest and policy version during trace capture to
/// form a complete [`PolicyIdentity`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedBasePolicy {
    pub base_family: TrainingBaseFamily,
    pub base_model_repo: String,
    pub base_model_revision: String,
    pub base_config_sha256: String,
    pub template: Option<TemplateIdentity>,
}

impl ObservedBasePolicy {
    /// Materialize a validated [`PolicyIdentity`] for one generation turn using this observed base
    /// checkpoint identity, the currently active adapter digest (if any), and optional caller
    /// `policy_version` / `template_override`.
    ///
    /// Never allows a caller-supplied `template_override` to overwrite an observed template
    /// identity: when both `self.template` and `template_override` are `Some`, they must pass
    /// [`TemplateIdentity::check_compatible`] or this method fails closed (`None`). Also returns
    /// `None` if template identity is unavailable or if the resulting [`PolicyIdentity`] fails
    /// validation.
    pub fn to_policy_identity(
        &self,
        policy_version: Option<&str>,
        adapter_digest: Option<&str>,
        template_override: Option<&TemplateIdentity>,
    ) -> Option<PolicyIdentity> {
        let template = match (&self.template, template_override) {
            (Some(observed), Some(override_tpl)) => {
                observed.check_compatible(override_tpl).ok()?;
                observed.clone()
            }
            (Some(observed), None) => observed.clone(),
            (None, Some(override_tpl)) => override_tpl.clone(),
            (None, None) => return None,
        };
        let policy_version = policy_version
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| default_policy_version(adapter_digest));
        let identity = PolicyIdentity {
            policy_version,
            base_family: self.base_family,
            base_model_repo: self.base_model_repo.clone(),
            base_model_revision: self.base_model_revision.clone(),
            base_config_sha256: self.base_config_sha256.clone(),
            adapter_digest: adapter_digest.map(str::to_string),
            template,
        };
        identity.validate().ok()?;
        Some(identity)
    }
}

/// Whether a checkpoint's parsed `config.json` declares a persisted quantization block
/// (`quantization` or `quantization_config` at root or under `text_config`).
pub fn config_has_persisted_quantization(cfg: &serde_json::Value) -> bool {
    cfg.get("quantization").is_some_and(|v| !v.is_null())
        || cfg.get("quantization_config").is_some_and(|v| !v.is_null())
        || cfg
            .pointer("/text_config/quantization")
            .is_some_and(|v| !v.is_null())
        || cfg
            .pointer("/text_config/quantization_config")
            .is_some_and(|v| !v.is_null())
}

/// Whether a checkpoint safetensors tensor key indicates persisted quantization scales, biases,
/// or packed quantization metadata (MLX affine, ModelOpt FP8/NVFP4, Comfy/GGML quantization).
pub fn tensor_key_indicates_quantization(key: &str) -> bool {
    key.ends_with(".scales")
        || key.ends_with(".biases")
        || key.ends_with(".weight_scale")
        || key.ends_with(".weight_scale_inv")
        || key.ends_with(".weight_scale_2")
        || key.ends_with(".input_scale")
        || key.ends_with(".comfy_quant")
}

/// Deterministic fallback policy version label when `PolicyTraceContext::policy_version` is unset.
pub fn default_policy_version(adapter_digest: Option<&str>) -> String {
    match adapter_digest.map(str::trim).filter(|s| !s.is_empty()) {
        Some(digest) => format!("adapter:{digest}"),
        None => "base".to_string(),
    }
}

/// Derive provider-observed [`ObservedBasePolicy`] metadata from a loaded checkpoint directory.
///
/// Computes exact SHA-256 digests of `config.json`, the active tokenizer JSON, and the active chat
/// template renderer without re-reading model weights. Returns `None` if `config.json` cannot be
/// hashed.
pub fn observe_snapshot_policy_base(
    dir: &Path,
    source: &str,
    base_family: TrainingBaseFamily,
    is_qwen4: bool,
) -> Option<ObservedBasePolicy> {
    let base_config_sha256 = sha256_file_hex(&dir.join("config.json")).ok()?;

    let (base_model_repo, base_model_revision) =
        if base_config_sha256 == QWEN4_OFFICIAL_BASE_CONFIG_SHA256 {
            (
                QWEN4_OFFICIAL_BASE_REPO.to_string(),
                QWEN4_OFFICIAL_BASE_REVISION.to_string(),
            )
        } else if base_config_sha256 == QWEN38_OFFICIAL_BASE_CONFIG_SHA256 {
            (
                QWEN38_OFFICIAL_BASE_REPO.to_string(),
                QWEN38_OFFICIAL_BASE_REVISION.to_string(),
            )
        } else if let Some((repo, rev)) = parse_hf_snapshot_repo_and_revision(dir) {
            (repo, rev)
        } else {
            let repo = source.trim();
            let repo = if !repo.is_empty() {
                repo.to_string()
            } else {
                dir.file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("local/model")
                    .to_string()
            };
            let rev = format!("config:{}", &base_config_sha256[..16]);
            (repo, rev)
        };

    let tokenizer_path = if is_qwen4 {
        let root = dir.join("tokenizer.json");
        if root.is_file() {
            root
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        }
    } else {
        dir.join("tokenizer.json")
    };

    let template = sha256_file_hex(&tokenizer_path)
        .ok()
        .map(|tokenizer_sha256| {
            let (chat_template_sha256, renderer_id) = observe_chat_template_identity(dir, is_qwen4);
            TemplateIdentity {
                tokenizer_sha256,
                chat_template_sha256,
                renderer_id: renderer_id.to_string(),
                renderer_revision: format!("core_llm/{}", crate::VERSION),
            }
        });

    Some(ObservedBasePolicy {
        base_family,
        base_model_repo,
        base_model_revision,
        base_config_sha256,
        template,
    })
}

fn observe_chat_template_identity(dir: &Path, is_qwen4: bool) -> (String, &'static str) {
    if is_qwen4 {
        return (
            sha256_bytes_hex(b"core_llm.builtin_chat_template.qwen4.v1"),
            "qwen4_chat",
        );
    }
    let sidecar = dir.join("chat_template.jinja");
    if let Ok(text) = std::fs::read_to_string(&sidecar) {
        if !text.trim().is_empty() {
            return (sha256_bytes_hex(text.as_bytes()), "jinja_sidecar");
        }
    }
    let tok_cfg = dir.join("tokenizer_config.json");
    if let Ok(raw) = std::fs::read_to_string(&tok_cfg) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(tpl) = crate::template::extract_chat_template(&val) {
                if !tpl.trim().is_empty() {
                    return (sha256_bytes_hex(tpl.as_bytes()), "jinja_tokenizer_config");
                }
            }
        }
    }
    (
        sha256_bytes_hex(b"core_llm.builtin_chat_template.llama3.v1"),
        "llama3_chat",
    )
}

/// Extract `(org/repo, revision)` from a standard HuggingFace hub cache path
/// `.../models--<org>--<repo>/snapshots/<revision>`.
fn parse_hf_snapshot_repo_and_revision(dir: &Path) -> Option<(String, String)> {
    let rev = dir.file_name()?.to_str()?.trim();
    if rev.is_empty() {
        return None;
    }
    let snapshots_dir = dir.parent()?;
    if snapshots_dir.file_name()?.to_str()? != "snapshots" {
        return None;
    }
    let model_dir = snapshots_dir.parent()?.file_name()?.to_str()?;
    let rest = model_dir.strip_prefix("models--")?;
    let (org, repo) = rest.split_once("--")?;
    if org.is_empty() || repo.is_empty() {
        return None;
    }
    Some((format!("{org}/{repo}"), rev.to_string()))
}
