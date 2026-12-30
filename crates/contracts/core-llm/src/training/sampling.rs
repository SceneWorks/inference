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

use super::grpo::{grpo_support_requires_filtering, validate_grpo_sampling_support};
use super::interchange::{PolicyIdentity, SamplingSupport, TemplateIdentity, TrainingBaseFamily};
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

/// Precomputed padded gather plan for differentiable `TopKTopPFiltered` GRPO log-probabilities
/// over `num_rows` logit rows.
///
/// Every row `i` gathers its exact kept vocabulary indices matching [`processed_log_probs_f64`]
/// and [`sample_processed_with_logprob`] bit-for-bit without ever inserting filtered-out tokens
/// into the support. Rows where `sampled_ids[i]` falls outside the kept top-k/top-p support have
/// `in_support[i] == false` (zero probability / `-inf` log-probability) and point `target_slots[i]`
/// at a safe dummy slot `0` so masked-out rows never introduce `-inf` / `NaN` into differentiable
/// graphs while required zero-support actions are refused explicitly. Rows shorter than
/// `max_support_len` are padded with a valid duplicate index and `valid_mask = 0.0` so `-inf`
/// never enters the differentiable `log_softmax` graph.
#[derive(Clone, Debug, PartialEq)]
pub struct GrpoFilteredSupportPlan {
    /// Number of logit rows (`N`).
    pub num_rows: usize,
    /// Padded support width (`K_max >= 1`).
    pub max_support_len: usize,
    /// Flattened `[N, K_max]` vocabulary token indices (`u32`, guaranteed `< vocab_size`).
    pub indices_u32: Vec<u32>,
    /// Flattened `[N, K_max]` vocabulary token indices (`i32`, guaranteed in `0..vocab_size`).
    pub indices_i32: Vec<i32>,
    /// Flattened `[N, K_max]` validity mask (`1.0` for kept tokens, `0.0` for padding).
    pub valid_mask: Vec<f32>,
    /// Length-`N` slot index in `0..K_max` identifying `sampled_ids[i]` inside row `i`'s gathered
    /// slice when `in_support[i]` is `true`, or safe dummy slot `0` when `in_support[i]` is `false`.
    pub target_slots_u32: Vec<u32>,
    /// Length-`N` slot index in `0..K_max` as `i32` for MLX `take_along_axis`.
    pub target_slots_i32: Vec<i32>,
    /// Length-`N` exact support membership: `true` iff `sampled_ids[i]` survived the top-k / top-p
    /// filter for row `i`, `false` iff the filter assigned it zero probability (`-inf` logprob).
    pub in_support: Vec<bool>,
}

/// Build the exact padded gather plan for a GRPO-admitted [`SamplingSupport`].
///
/// - Validates `support` via [`validate_grpo_sampling_support`].
/// - Returns `Ok(None)` when no top-k / top-p truncation applies (`FullSoftmax` or
///   `top_k == 0 && top_p >= 1.0`) so callers take the direct full-vocabulary `log_softmax` path.
/// - Returns `Ok(Some(plan))` for `TopKTopPFiltered`, reproducing the exact kept support of
///   [`sample_processed_with_logprob`] / [`processed_log_probs_f64`] for every row.
pub fn build_grpo_filtered_support_plan(
    logits_rows: &[&[f32]],
    sampled_ids: &[u32],
    support: &SamplingSupport,
) -> Result<Option<GrpoFilteredSupportPlan>, TrainingContractError> {
    validate_grpo_sampling_support(support, 0)?;
    if logits_rows.is_empty() || logits_rows.len() != sampled_ids.len() {
        return Err(TrainingContractError::InvalidField {
            field: "grpo_filtered_support_plan".to_string(),
            reason: format!(
                "non-empty matching lengths required (logits_rows={}, sampled_ids={})",
                logits_rows.len(),
                sampled_ids.len()
            ),
        });
    }
    if !grpo_support_requires_filtering(support) {
        return Ok(None);
    }

    let sampling = Sampling {
        temperature: support.temperature,
        top_p: support.top_p,
        top_k: support.top_k,
        repetition_penalty: 1.0,
        repetition_context: 0,
        presence_penalty: 0.0,
        presence_penalty_generated_only: true,
    };

    let num_rows = logits_rows.len();
    let mut row_kept: Vec<Vec<usize>> = Vec::with_capacity(num_rows);
    let mut target_slots: Vec<usize> = Vec::with_capacity(num_rows);
    let mut in_support: Vec<bool> = Vec::with_capacity(num_rows);
    let mut max_support_len = 0usize;

    for (step, (&row, &tok)) in logits_rows.iter().zip(sampled_ids.iter()).enumerate() {
        if row.is_empty() {
            return Err(TrainingContractError::InvalidField {
                field: format!("logits_rows[{step}]"),
                reason: "logits row must not be empty".to_string(),
            });
        }
        let tok_idx = tok as usize;
        if tok_idx >= row.len() {
            return Err(TrainingContractError::InvalidField {
                field: format!("sampled_ids[{step}]"),
                reason: format!("token id {tok} out of range for vocab size {}", row.len()),
            });
        }
        if !row[tok_idx].is_finite() {
            return Err(TrainingContractError::InvalidField {
                field: format!("logits_rows[{step}][{tok_idx}]"),
                reason: format!("non-finite target logit `{}`", row[tok_idx]),
            });
        }

        let processed = build_processed_support(row, &[], &sampling, 0, None)?;
        let kept: Vec<usize> = match processed {
            ProcessedSupport::PointMass(idx) => vec![idx],
            ProcessedSupport::Categorical { entries, .. } => {
                entries.into_iter().map(|(idx, _, _)| idx).collect()
            }
        };

        let (slot, is_in_support) = match kept.binary_search(&tok_idx) {
            Ok(pos) => (pos, true),
            Err(_) => (0usize, false),
        };
        max_support_len = max_support_len.max(kept.len());
        row_kept.push(kept);
        target_slots.push(slot);
        in_support.push(is_in_support);
    }

    let total_elems = num_rows * max_support_len;
    let mut indices_u32 = Vec::with_capacity(total_elems);
    let mut indices_i32 = Vec::with_capacity(total_elems);
    let mut valid_mask = Vec::with_capacity(total_elems);
    let mut target_slots_u32 = Vec::with_capacity(num_rows);
    let mut target_slots_i32 = Vec::with_capacity(num_rows);

    for (kept, slot) in row_kept.into_iter().zip(target_slots) {
        let pad_idx = kept[0];
        let pad_u32 = u32::try_from(pad_idx).map_err(|_| TrainingContractError::InvalidField {
            field: "grpo_filtered_support_plan.indices".to_string(),
            reason: format!("token index {pad_idx} exceeds u32::MAX"),
        })?;
        let pad_i32 = i32::try_from(pad_idx).map_err(|_| TrainingContractError::InvalidField {
            field: "grpo_filtered_support_plan.indices".to_string(),
            reason: format!("token index {pad_idx} exceeds i32::MAX"),
        })?;
        for &idx in &kept {
            let idx_u32 = u32::try_from(idx).map_err(|_| TrainingContractError::InvalidField {
                field: "grpo_filtered_support_plan.indices".to_string(),
                reason: format!("token index {idx} exceeds u32::MAX"),
            })?;
            let idx_i32 = i32::try_from(idx).map_err(|_| TrainingContractError::InvalidField {
                field: "grpo_filtered_support_plan.indices".to_string(),
                reason: format!("token index {idx} exceeds i32::MAX"),
            })?;
            indices_u32.push(idx_u32);
            indices_i32.push(idx_i32);
            valid_mask.push(1.0f32);
        }
        for _ in kept.len()..max_support_len {
            indices_u32.push(pad_u32);
            indices_i32.push(pad_i32);
            valid_mask.push(0.0f32);
        }
        target_slots_u32.push(u32::try_from(slot).map_err(|_| {
            TrainingContractError::InvalidField {
                field: "grpo_filtered_support_plan.target_slots".to_string(),
                reason: format!("target slot {slot} exceeds u32::MAX"),
            }
        })?);
        target_slots_i32.push(i32::try_from(slot).map_err(|_| {
            TrainingContractError::InvalidField {
                field: "grpo_filtered_support_plan.target_slots".to_string(),
                reason: format!("target slot {slot} exceeds i32::MAX"),
            }
        })?);
    }

    Ok(Some(GrpoFilteredSupportPlan {
        num_rows,
        max_support_len,
        indices_u32,
        indices_i32,
        valid_mask,
        target_slots_u32,
        target_slots_i32,
        in_support,
    }))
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

/// Observe a sealed BF16 model with the current UTC conversation date.
/// For generation, pass the actual renderer to [`observe_glimmer_policy_base_for_chat`].
pub fn observe_glimmer_policy_base(
    base: &crate::adapter::glimmer::Base,
) -> Option<ObservedBasePolicy> {
    observe_glimmer_policy_base_for_chat(base, &crate::glimmer::Chat::new())
}

/// The native renderer embeds the pinned publisher template. Providers load
/// the vocabulary through [`crate::glimmer::load_tokenizer`], which checks the
/// exact bytes it parses. Q8 inherits a BF16 origin but is a different policy.
pub fn observe_glimmer_policy_base_for_chat(
    base: &crate::adapter::glimmer::Base,
    chat: &crate::glimmer::Chat,
) -> Option<ObservedBasePolicy> {
    super::TrainingBaseSpec::official_glimmer()
        .validate_against_glimmer(base)
        .ok()?;
    let observed = ObservedBasePolicy {
        base_family: TrainingBaseFamily::Glimmer,
        base_model_repo: base.repository().into(),
        base_model_revision: base.revision().into(),
        base_config_sha256: base.config_sha256().into(),
        template: Some(TemplateIdentity::official_glimmer(chat.date()).ok()?),
    };
    Some(observed)
}

/// Derive provider-observed [`ObservedBasePolicy`] metadata from a loaded checkpoint directory.
///
/// Computes exact SHA-256 digests of `config.json`, the active tokenizer JSON, and the active chat
/// template renderer without re-reading model weights. Returns `None` if `config.json` cannot be
/// hashed.
///
/// Provenance is bound strictly to the loaded checkpoint path: official pinned base identities
/// (`QWEN4_OFFICIAL_BASE_REPO@QWEN4_OFFICIAL_BASE_REVISION` or
/// `QWEN38_OFFICIAL_BASE_REPO@QWEN38_OFFICIAL_BASE_REVISION`) are only assigned when BOTH the
/// resolved HuggingFace hub snapshot layout (`models--<org>--<repo>/snapshots/<rev>`) AND the
/// `config.json` SHA-256 match the pinned official base for `base_family`. A matching
/// `config.json` hash alone never promotes a different repository, a different snapshot revision,
/// or an unattested local directory to official base provenance.
pub fn observe_snapshot_policy_base(
    dir: &Path,
    source: &str,
    base_family: TrainingBaseFamily,
    is_qwen4: bool,
) -> Option<ObservedBasePolicy> {
    if base_family == TrainingBaseFamily::Glimmer {
        return None;
    }
    let base_config_sha256 = sha256_file_hex(&dir.join("config.json")).ok()?;
    Some(observe_snapshot_policy_base_with_config_sha256(
        dir,
        source,
        base_family,
        is_qwen4,
        base_config_sha256,
    ))
}

fn observe_snapshot_policy_base_with_config_sha256(
    dir: &Path,
    source: &str,
    base_family: TrainingBaseFamily,
    is_qwen4: bool,
    base_config_sha256: String,
) -> ObservedBasePolicy {
    let (base_model_repo, base_model_revision) =
        resolve_snapshot_policy_identity(dir, source, base_family, &base_config_sha256);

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

    ObservedBasePolicy {
        base_family,
        base_model_repo,
        base_model_revision,
        base_config_sha256,
        template,
    }
}

fn resolve_snapshot_policy_identity(
    dir: &Path,
    source: &str,
    base_family: TrainingBaseFamily,
    base_config_sha256: &str,
) -> (String, String) {
    if let Some((repo, rev)) = parse_hf_snapshot_repo_and_revision(dir) {
        let repo_norm = crate::adapter::normalize_model_id(&repo);
        if base_family == TrainingBaseFamily::Qwen4Moe
            && repo_norm == crate::adapter::normalize_model_id(QWEN4_OFFICIAL_BASE_REPO)
            && rev == QWEN4_OFFICIAL_BASE_REVISION
            && base_config_sha256 == QWEN4_OFFICIAL_BASE_CONFIG_SHA256
        {
            return (
                QWEN4_OFFICIAL_BASE_REPO.to_string(),
                QWEN4_OFFICIAL_BASE_REVISION.to_string(),
            );
        }
        if base_family == TrainingBaseFamily::Qwen38Dense
            && repo_norm == crate::adapter::normalize_model_id(QWEN38_OFFICIAL_BASE_REPO)
            && rev == QWEN38_OFFICIAL_BASE_REVISION
            && base_config_sha256 == QWEN38_OFFICIAL_BASE_CONFIG_SHA256
        {
            return (
                QWEN38_OFFICIAL_BASE_REPO.to_string(),
                QWEN38_OFFICIAL_BASE_REVISION.to_string(),
            );
        }
        return (repo, rev);
    }

    // Local directory without HuggingFace hub snapshot provenance: never claim an official
    // pinned repository or revision, even if `config.json` bytes match an official base.
    let raw_repo = source.trim();
    let candidate_repo = if !raw_repo.is_empty() {
        raw_repo.to_string()
    } else {
        dir.file_name()
            .and_then(|n| n.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("local/model")
            .to_string()
    };
    let candidate_norm = crate::adapter::normalize_model_id(&candidate_repo);
    let claims_official_repo = candidate_norm
        == crate::adapter::normalize_model_id(QWEN4_OFFICIAL_BASE_REPO)
        || candidate_norm == crate::adapter::normalize_model_id(QWEN38_OFFICIAL_BASE_REPO);
    let repo = if claims_official_repo {
        let dir_label = dir
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("unattested");
        format!("local:{dir_label}")
    } else {
        candidate_repo
    };
    let prefix_len = base_config_sha256.len().min(16);
    let rev = format!("local-unattested:{}", &base_config_sha256[..prefix_len]);
    (repo, rev)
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
/// `.../models--<org>--<repo>/snapshots/<revision>` using either POSIX (`/`) or Windows (`\`)
/// path separators. Canonicalizes existing paths first so a symlink cannot spoof an official
/// snapshot directory while aliases pointing into a real hub cache still resolve.
fn parse_hf_snapshot_repo_and_revision(dir: &Path) -> Option<(String, String)> {
    let effective = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    parse_hf_snapshot_repo_and_revision_str(effective.to_str()?)
}

fn parse_hf_snapshot_repo_and_revision_str(raw: &str) -> Option<(String, String)> {
    let mut parts: Vec<&str> = raw
        .split(['/', '\\'])
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    if parts.len() < 3 {
        return None;
    }
    let rev = parts.pop()?.trim();
    let snapshots = parts.pop()?;
    let model_dir = parts.pop()?;
    if rev.is_empty() || rev == ".." || snapshots != "snapshots" || model_dir == ".." {
        return None;
    }
    let rest = model_dir.strip_prefix("models--")?;
    let (org, repo) = rest.split_once("--")?;
    if org.is_empty() || repo.is_empty() {
        return None;
    }
    Some((format!("{org}/{repo}"), rev.to_string()))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::*;
    use crate::training::grpo_runtime::validate_grpo_job_and_bundle_structure;
    use crate::training::{
        DataPermissionBinding, DatasetSplitKind, EpisodeOutcomeKind, GrpoSpec, LoraTrainingSpec,
        NativeTrainingJobSpec, OptimizerSpec, RewardRecord, RolloutEpisode,
        RolloutInterchangeBundle, RolloutTurn, SamplingSupport, SamplingSupportKind, TaskIdentity,
        TrainingBaseSpec, TrainingDestinationKind, TrainingObjectiveKind,
        NATIVE_TRAINING_JOB_SCHEMA_VERSION, ROLLOUT_INTERCHANGE_SCHEMA_VERSION,
    };
    use crate::FinishReason;

    fn make_official_qwen4_grpo_job(template: TemplateIdentity) -> NativeTrainingJobSpec {
        let sha_a = "a".repeat(64);
        NativeTrainingJobSpec {
            schema_version: NATIVE_TRAINING_JOB_SCHEMA_VERSION.to_string(),
            job_id: "test-official-qwen4-provenance".to_string(),
            objective: TrainingObjectiveKind::Grpo,
            base: TrainingBaseSpec::official_qwen4(),
            lora: LoraTrainingSpec {
                rank: 8,
                alpha: 16.0,
                use_rslora: false,
                target_modules: vec!["q_proj".to_string()],
                target_parameters: Vec::new(),
                rank_pattern: Default::default(),
                alpha_pattern: Default::default(),
                init_seed: 42,
            },
            template,
            dataset_digest: sha_a,
            interchange_schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_revision: "test-rev".to_string(),
            optimizer: OptimizerSpec {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
                grad_accum_steps: 1,
            },
            grpo: Some(GrpoSpec {
                group_size: 2,
                clip_eps_low: 0.2,
                clip_eps_high: 0.2,
                kl_beta: 0.01,
                reward_std_eps: 1e-8,
                allow_budget_exhausted: false,
            }),
            seed: 7,
            max_steps: 2,
            max_seq_len: 64,
            memory_budget_bytes: 16u64 << 30,
        }
    }

    fn make_rollout_bundle(policy: &PolicyIdentity) -> RolloutInterchangeBundle {
        let sha_a = "a".repeat(64);
        let sha_b = "b".repeat(64);
        let sha_c = "c".repeat(64);
        let make_ep = |idx: u32, score: f64| RolloutEpisode {
            episode_id: format!("ep-{idx}"),
            group_id: "grp-prov".to_string(),
            attempt_id: format!("att-{idx}"),
            retry_index: 0,
            policy: policy.clone(),
            task: TaskIdentity {
                task_id: "task-1".to_string(),
                suite_id: "suite-1".to_string(),
                suite_revision: "1".to_string(),
                case_identity: "case-1".to_string(),
                lineage_id: "lin-1".to_string(),
                repo_state_digest: sha_b.clone(),
                role_digest: sha_b.clone(),
                tool_schema_digest: sha_b.clone(),
                grader_digest: sha_c.clone(),
                fixture_digest: sha_b.clone(),
                harness_revision: "harness-1".to_string(),
            },
            turns: vec![RolloutTurn {
                turn_index: 0,
                attempt_id: format!("att-{idx}-t0"),
                context_epoch: 0,
                policy_version: policy.policy_version.clone(),
                prompt_token_ids: vec![1, 2, 3],
                sampled_token_ids: vec![4, 5],
                action_mask: vec![0, 0, 0, 1, 1],
                processed_logprobs: vec![-0.25, -0.5],
                sampling_support: SamplingSupport {
                    support_kind: SamplingSupportKind::TopKTopPFiltered,
                    temperature: 0.8,
                    top_k: 40,
                    top_p: 0.95,
                    repetition_penalty: 1.0,
                    repetition_context: 0,
                    presence_penalty: 0.0,
                    presence_penalty_generated_only: true,
                    constraint_digest: None,
                },
                finish_reason: FinishReason::Stop,
                tool_receipts: Vec::new(),
            }],
            reward: RewardRecord {
                score,
                passed: score > 0.5,
                outcome_kind: EpisodeOutcomeKind::Completed,
                reproducible: true,
                grader_digest: sha_c.clone(),
                evidence_digest: sha_b.clone(),
            },
        };
        RolloutInterchangeBundle {
            schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.to_string(),
            producer_repo: "SceneWorks/DevWorks".to_string(),
            producer_revision: "test-rev".to_string(),
            dataset_manifest_digest: sha_a,
            fixture_digest: sha_b.clone(),
            split: DatasetSplitKind::Training,
            permissions: DataPermissionBinding {
                destination: TrainingDestinationKind::LocalNativeTraining,
                training_authorized: true,
                derived_data_authorized: true,
                denied_or_quarantined: false,
                external_use_approved: false,
                permission_digest: sha_b.clone(),
            },
            episodes: vec![make_ep(0, 0.0), make_ep(1, 1.0)],
        }
    }

    #[test]
    fn official_hf_posix_and_windows_snapshot_paths_resolve_to_official_identity() {
        let posix_qwen4 = Path::new(
            "/cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920",
        );
        let win_qwen4 = Path::new(
            r"E:\huggingface\hub\models--Qwen--Qwen4-35B-A3B\snapshots\849378c8db0d4537b7c6731738147378729d8920",
        );
        for path in [posix_qwen4, win_qwen4] {
            let (repo, rev) = resolve_snapshot_policy_identity(
                path,
                QWEN4_OFFICIAL_BASE_REPO,
                TrainingBaseFamily::Qwen4Moe,
                QWEN4_OFFICIAL_BASE_CONFIG_SHA256,
            );
            assert_eq!(repo, QWEN4_OFFICIAL_BASE_REPO);
            assert_eq!(rev, QWEN4_OFFICIAL_BASE_REVISION);
        }

        let posix_qwen38_str = format!(
            "/cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/{QWEN38_OFFICIAL_BASE_REVISION}"
        );
        let win_qwen38_str = format!(
            r"E:\huggingface\hub\models--Qwen--Qwen3.8-27B\snapshots\{QWEN38_OFFICIAL_BASE_REVISION}"
        );
        for path_str in [&posix_qwen38_str, &win_qwen38_str] {
            let (repo, rev) = resolve_snapshot_policy_identity(
                Path::new(path_str),
                QWEN38_OFFICIAL_BASE_REPO,
                TrainingBaseFamily::Qwen38Dense,
                QWEN38_OFFICIAL_BASE_CONFIG_SHA256,
            );
            assert_eq!(repo, QWEN38_OFFICIAL_BASE_REPO);
            assert_eq!(rev, QWEN38_OFFICIAL_BASE_REVISION);
        }
    }

    #[test]
    fn different_snapshot_revision_with_unchanged_official_config_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let other_rev = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef";
        let snap_dir = tmp
            .path()
            .join("hub")
            .join("models--Qwen--Qwen4-35B-A3B")
            .join("snapshots")
            .join(other_rev);
        fs::create_dir_all(&snap_dir).unwrap();
        fs::write(snap_dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();

        // Simulate unchanged official `config.json` bytes at a different snapshot revision.
        let observed = observe_snapshot_policy_base_with_config_sha256(
            &snap_dir,
            QWEN4_OFFICIAL_BASE_REPO,
            TrainingBaseFamily::Qwen4Moe,
            true,
            QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
        );
        assert_eq!(observed.base_model_repo, QWEN4_OFFICIAL_BASE_REPO);
        assert_eq!(observed.base_model_revision, other_rev);
        assert_ne!(observed.base_model_revision, QWEN4_OFFICIAL_BASE_REVISION);

        let policy = observed
            .to_policy_identity(Some("pol-v0"), None, None)
            .expect("valid policy identity");
        let job = make_official_qwen4_grpo_job(policy.template.clone());
        let bundle = make_rollout_bundle(&policy);
        let res = validate_grpo_job_and_bundle_structure(&job, &bundle, &policy);
        assert!(
            matches!(res, Err(TrainingContractError::ConflictingBaseIdentity { .. })),
            "different snapshot revision with identical official config.json must be refused, got {res:?}"
        );
    }

    #[test]
    fn different_hf_repo_with_unchanged_official_config_preserves_actual_repo_and_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let snap_dir = tmp
            .path()
            .join("hub")
            .join("models--OtherOrg--Qwen4-Finetune")
            .join("snapshots")
            .join(QWEN4_OFFICIAL_BASE_REVISION);
        fs::create_dir_all(&snap_dir).unwrap();
        fs::write(snap_dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();

        let observed = observe_snapshot_policy_base_with_config_sha256(
            &snap_dir,
            "OtherOrg/Qwen4-Finetune",
            TrainingBaseFamily::Qwen4Moe,
            true,
            QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
        );
        assert_eq!(observed.base_model_repo, "OtherOrg/Qwen4-Finetune");
        assert_ne!(observed.base_model_repo, QWEN4_OFFICIAL_BASE_REPO);
        assert_eq!(observed.base_model_revision, QWEN4_OFFICIAL_BASE_REVISION);

        let policy = observed
            .to_policy_identity(Some("pol-v0"), None, None)
            .expect("valid policy identity");
        let job = make_official_qwen4_grpo_job(policy.template.clone());
        let bundle = make_rollout_bundle(&policy);
        let res = validate_grpo_job_and_bundle_structure(&job, &bundle, &policy);
        assert!(
            matches!(
                res,
                Err(TrainingContractError::ConflictingBaseIdentity { .. })
            ),
            "different HF repo with identical official config.json must be refused, got {res:?}"
        );
    }

    #[test]
    fn arbitrary_local_dir_with_unchanged_official_config_never_claims_official_provenance() {
        let tmp = tempfile::tempdir().unwrap();
        let local_dir = tmp.path().join("my-unquantized-finetune");
        fs::create_dir_all(&local_dir).unwrap();
        fs::write(local_dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();

        // Even if caller passes official repo name as `source`, an arbitrary local directory
        // without HF snapshot provenance must NEVER claim official repo or revision.
        for source in [
            local_dir.to_string_lossy().as_ref(),
            QWEN4_OFFICIAL_BASE_REPO,
        ] {
            let observed = observe_snapshot_policy_base_with_config_sha256(
                &local_dir,
                source,
                TrainingBaseFamily::Qwen4Moe,
                true,
                QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
            );
            assert_ne!(observed.base_model_repo, QWEN4_OFFICIAL_BASE_REPO);
            assert_ne!(observed.base_model_revision, QWEN4_OFFICIAL_BASE_REVISION);
            assert!(
                observed
                    .base_model_revision
                    .starts_with("local-unattested:"),
                "unexpected revision: {}",
                observed.base_model_revision
            );

            let policy = observed
                .to_policy_identity(Some("pol-v0"), None, None)
                .expect("valid policy identity");
            let job = make_official_qwen4_grpo_job(policy.template.clone());
            let bundle = make_rollout_bundle(&policy);
            let res = validate_grpo_job_and_bundle_structure(&job, &bundle, &policy);
            assert!(
                matches!(res, Err(TrainingContractError::ConflictingBaseIdentity { .. })),
                "arbitrary local dir with official config.json must be refused against official job, got {res:?}"
            );
        }

        // Official HF cache directory on disk with official config SHA-256 DOES match official job.
        let official_dir = tmp
            .path()
            .join("hub")
            .join("models--Qwen--Qwen4-35B-A3B")
            .join("snapshots")
            .join(QWEN4_OFFICIAL_BASE_REVISION);
        fs::create_dir_all(&official_dir).unwrap();
        fs::write(
            official_dir.join("tokenizer.json"),
            b"{\"version\":\"1.0\"}",
        )
        .unwrap();
        let official_obs = observe_snapshot_policy_base_with_config_sha256(
            &official_dir,
            QWEN4_OFFICIAL_BASE_REPO,
            TrainingBaseFamily::Qwen4Moe,
            true,
            QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
        );
        let official_pol = official_obs
            .to_policy_identity(Some("pol-v0"), None, None)
            .expect("valid official policy identity");
        let job = make_official_qwen4_grpo_job(official_pol.template.clone());
        let bundle = make_rollout_bundle(&official_pol);
        validate_grpo_job_and_bundle_structure(&job, &bundle, &official_pol)
            .expect("real official HF snapshot path + official config SHA-256 must pass");
    }

    #[cfg(unix)]
    #[test]
    fn symlink_spoofing_official_hf_path_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let real_finetune = tmp.path().join("unattested-finetune");
        fs::create_dir_all(&real_finetune).unwrap();
        fs::write(
            real_finetune.join("tokenizer.json"),
            b"{\"version\":\"1.0\"}",
        )
        .unwrap();

        let spoof_parent = tmp
            .path()
            .join("spoof")
            .join("models--Qwen--Qwen4-35B-A3B")
            .join("snapshots");
        fs::create_dir_all(&spoof_parent).unwrap();
        let spoof_link = spoof_parent.join(QWEN4_OFFICIAL_BASE_REVISION);
        std::os::unix::fs::symlink(&real_finetune, &spoof_link).unwrap();

        let observed = observe_snapshot_policy_base_with_config_sha256(
            &spoof_link,
            QWEN4_OFFICIAL_BASE_REPO,
            TrainingBaseFamily::Qwen4Moe,
            true,
            QWEN4_OFFICIAL_BASE_CONFIG_SHA256.to_string(),
        );
        assert_ne!(observed.base_model_repo, QWEN4_OFFICIAL_BASE_REPO);
        assert_ne!(observed.base_model_revision, QWEN4_OFFICIAL_BASE_REVISION);
    }
}
