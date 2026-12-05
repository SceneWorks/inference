//! Versioned, checked whole-job work accounting and pre-allocation limits (`SW-7046` / `ENG-16`:
//! `§6.15`, `M10`, `FEAT-2`, `PIPE-2`, `HOOK-4`, `OPT-6`, `ADM-3`).
//!
//! Pure Rust with zero GPU or OS dependencies so SceneWorks browser WASM, HTTP, MCP, and worker
//! preflight call the exact same validator and emit identical typed [`WholeJobWorkIssueCode`]
//! refusals before allocating schedule/pass/slice vectors or loading weights.
//!
//! # `WholeJobWorkLimits::v1()` Provenance Audit (Shipping Native Preservation)
//!
//! Every cap in [`WholeJobWorkLimits::v1`] was audited against all shipping `sga.capabilities/2`
//! exports (`macos-mlx`, `candle-cuda`, `candle-cpu`, `ios-media`) and SceneWorks product specs so
//! no existing native image, hires.fix, video, or audio job is rejected:
//!
//! | Dimension | v1 Cap | Highest Shipping Native Demand | Provenance |
//! | --- | ---: | ---: | --- |
//! | `max_authored_passes` | `16` | `1` native (`8` legacy `sc-20414`) | Exceeds `sc-20414` `MAX_DENOISE_PASSES` while bounding user chain fan-out |
//! | `max_total_passes_per_sample` | `32` | `4` (`ltx_2_5` spatial + 2 temporal upsample rounds) | Covers 16 authored passes + nested native stages (hires.fix / upsample / refiner) |
//! | `max_expanded_passes` | `256` | `64` (`moss_image_*` / `supra2_img` `count=64`, 1 pass) | Preserves `count=64` native batches and `8 × 17` chained + hires.fix |
//! | `max_executed_outer_steps` | `16_384` | `8_800` (`kolors` `count=8 × 1100` steps) | Preserves `kolors` max steps, `moss_image` `64 × 200`, `moss_sfx_v2` `1000`, `sa3` `500` |
//! | `max_solver_evaluations` | `65_536` | `52_800` (`kolors` `8 × 1100 × Heun(2) × PAG(3)`) | Preserves `kolors` worst-case, `sa3` `500 × rk4(4) × CFG(2) = 4_000`, `moss_image` |
//! | `max_endpoint_evaluations` | `1_024` | `16` (`count=8` with `low_res_start` + `hires_fix`) | Covers every legal expanded pass chain (`<= 256` boundaries) + intra-pass endpoints |
//! | `max_retained_output_bytes` | `4 GiB` (`4_294_967_296`) | `3.12 GiB` (`minimax_h3` `481f × 2016×1152×3`), `2.82 GiB` (`ltx` `1025f × 1280×768×3`), `2.00 GiB` (`flux3`/`krea` `8 × 4096² × 16B` HDR f32), `440 MiB` (`moss_tts_realtime` `2400s @ 24kHz stereo f32`) | Distinct from peak simultaneous working-set admission (`MEM-3`) |

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::chained_passes::{
    ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode, ResolvedChainedDenoisePlan,
    DEFAULT_PASS_DENOISE,
};
use crate::feature::{ComposedRenderPlan, PhaseTransitionAction};
use crate::generator::{Capabilities, GenerationRequest, OutputChannels};
use crate::guidance::GuidanceOperator;
use crate::sampling::Solver;
use crate::{Error, Modality, Result};

/// Current schema version of [`WholeJobWorkLimits`], [`WholeJobWorkRefusal`], and
/// [`WholeJobWorkAccounting`] (`§6.15`, `OPT-6`).
pub const WHOLE_JOB_LIMITS_VERSION: u32 = 1;

/// Hard upper ceiling on ComfyUI fresh-schedule expansion `⌊steps / denoise⌋` for a single pass.
///
/// Guards `resolve_fresh_pass_schedule` against pathological tiny `denoise` (e.g. `1e-30`) that
/// would otherwise saturate `as usize` to `usize::MAX` and OOM-abort when allocating the full
/// schedule vector, while comfortably preserving every real partial-denoise schedule (e.g.
/// `1100 / 0.01 = 110_000`).
pub const MAX_FRESH_SCHEDULE_STEPS: u64 = 1_000_000;

/// Versioned whole-job work and retained-output caps (`§6.15`, `ADM-3`, `OPT-6`).
///
/// All caps in [`WholeJobWorkLimits::v1`] sit strictly below `2^53 - 1` so JSON serialization is
/// exact across Rust and JavaScript/WASM consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeJobWorkLimits {
    /// Contract version (`WHOLE_JOB_LIMITS_VERSION == 1`).
    pub version: u32,
    /// Maximum number of user-authored denoise passes in a chain.
    pub max_authored_passes: u64,
    /// Maximum total passes per sample (authored + nested native passes such as hires.fix,
    /// spatial/temporal upsample, or refiner stages).
    pub max_total_passes_per_sample: u64,
    /// Maximum expanded passes across the whole job (`sample_count * total_passes_per_sample`).
    pub max_expanded_passes: u64,
    /// Maximum executed outer denoise steps across the whole job
    /// (`sample_count * sum(executed_steps per pass)`).
    pub max_executed_outer_steps: u64,
    /// Maximum total solver/denoiser evaluations across the whole job:
    /// `sample_count * sum(step_evals + endpoint_evals + conditional_region_max_evals) + job_wide_evaluations + job_wide_endpoint_evaluations`.
    pub max_solver_evaluations: u64,
    /// Maximum endpoint / boundary clean-estimate evaluations across the whole job:
    /// `sample_count * sum(per_sample_endpoint_evals) + job_wide_endpoint_evaluations`.
    pub max_endpoint_evaluations: u64,
    /// Maximum retained final + explicitly retained intermediate output bytes across the whole job.
    /// Distinct from peak simultaneous working-set admission (`MEM-3`).
    pub max_retained_output_bytes: u64,
}

impl WholeJobWorkLimits {
    /// Canonical version-1 whole-job work caps (`§6.15`).
    #[must_use]
    pub const fn v1() -> Self {
        Self {
            version: WHOLE_JOB_LIMITS_VERSION,
            max_authored_passes: 16,
            max_total_passes_per_sample: 32,
            max_expanded_passes: 256,
            max_executed_outer_steps: 16_384,
            max_solver_evaluations: 65_536,
            max_endpoint_evaluations: 1_024,
            max_retained_output_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
        }
    }

    /// Validate that this limits table carries a supported schema version (`OPT-6`).
    pub fn validate_version(&self) -> Result<()> {
        if self.version != WHOLE_JOB_LIMITS_VERSION {
            return Err(Error::Unsupported(format!(
                "unsupported WholeJobWorkLimits version {} (expected {})",
                self.version, WHOLE_JOB_LIMITS_VERSION
            )));
        }
        Ok(())
    }
}

impl Default for WholeJobWorkLimits {
    fn default() -> Self {
        Self::v1()
    }
}

/// Stable, machine-readable refusal codes emitted by whole-job work validation (`§6.15`, `M10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WholeJobWorkIssueCode {
    /// Checked unsigned integer arithmetic overflowed (or a non-finite/negative float could not
    /// be converted safely) while computing expanded whole-job work or retained output bytes.
    WholeJobWorkOverflow,
    /// Authored pass count exceeded `WholeJobWorkLimits::max_authored_passes`.
    WholeJobAuthoredPassesExceeded,
    /// Total per-sample passes (authored + nested native) exceeded
    /// `WholeJobWorkLimits::max_total_passes_per_sample`.
    WholeJobTotalPassesExceeded,
    /// Expanded passes (`sample_count * total_passes_per_sample`) exceeded
    /// `WholeJobWorkLimits::max_expanded_passes`.
    WholeJobExpandedPassesExceeded,
    /// Total executed outer steps exceeded `WholeJobWorkLimits::max_executed_outer_steps`.
    WholeJobExecutedStepsExceeded,
    /// Total solver/model evaluations exceeded `WholeJobWorkLimits::max_solver_evaluations`.
    WholeJobSolverEvaluationsExceeded,
    /// Total endpoint / boundary evaluations exceeded `WholeJobWorkLimits::max_endpoint_evaluations`.
    WholeJobEndpointEvaluationsExceeded,
    /// Total retained final + intermediate output bytes exceeded
    /// `WholeJobWorkLimits::max_retained_output_bytes`.
    WholeJobRetainedOutputBytesExceeded,
}

impl WholeJobWorkIssueCode {
    /// Stable snake_case wire string matching serde serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WholeJobWorkOverflow => "whole_job_work_overflow",
            Self::WholeJobAuthoredPassesExceeded => "whole_job_authored_passes_exceeded",
            Self::WholeJobTotalPassesExceeded => "whole_job_total_passes_exceeded",
            Self::WholeJobExpandedPassesExceeded => "whole_job_expanded_passes_exceeded",
            Self::WholeJobExecutedStepsExceeded => "whole_job_executed_steps_exceeded",
            Self::WholeJobSolverEvaluationsExceeded => "whole_job_solver_evaluations_exceeded",
            Self::WholeJobEndpointEvaluationsExceeded => "whole_job_endpoint_evaluations_exceeded",
            Self::WholeJobRetainedOutputBytesExceeded => "whole_job_retained_output_bytes_exceeded",
        }
    }
}

impl fmt::Display for WholeJobWorkIssueCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed, structured pre-allocation refusal produced when whole-job expanded work overflows or
/// exceeds [`WholeJobWorkLimits`] (`§6.15`, `M10`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeJobWorkRefusal {
    /// Version of [`WholeJobWorkLimits`] enforced.
    pub version: u32,
    /// Stable machine-readable refusal code.
    pub code: WholeJobWorkIssueCode,
    /// Specific work or byte dimension that overflowed or exceeded its cap.
    pub dimension: String,
    /// Computed total when finite/non-overflowing; `None` on arithmetic overflow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual: Option<u64>,
    /// Enforced cap for `dimension`.
    pub limit: u64,
    /// Human-readable diagnostic explanation.
    pub detail: String,
}

impl WholeJobWorkRefusal {
    /// Construct an arithmetic-overflow refusal (`actual: None`).
    #[must_use]
    pub fn overflow(
        limits: &WholeJobWorkLimits,
        dimension: impl Into<String>,
        limit: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            version: limits.version,
            code: WholeJobWorkIssueCode::WholeJobWorkOverflow,
            dimension: dimension.into(),
            actual: None,
            limit,
            detail: detail.into(),
        }
    }

    /// Construct a cap-exceeded refusal (`actual: Some(actual)`).
    #[must_use]
    pub fn exceeded(
        limits: &WholeJobWorkLimits,
        code: WholeJobWorkIssueCode,
        dimension: impl Into<String>,
        actual: u64,
        limit: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            version: limits.version,
            code,
            dimension: dimension.into(),
            actual: Some(actual),
            limit,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for WholeJobWorkRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.actual {
            Some(actual) => write!(
                f,
                "{} ({} = {} exceeds limit {}): {}",
                self.code, self.dimension, actual, self.limit, self.detail
            ),
            None => write!(
                f,
                "{} ({} overflow, limit {}): {}",
                self.code, self.dimension, self.limit, self.detail
            ),
        }
    }
}

impl std::error::Error for WholeJobWorkRefusal {}

/// Per-pass work descriptor consumed by [`validate_whole_job_work`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassWorkSpec {
    /// `false` for user-authored / primary passes; `true` for nested native passes such as
    /// `hires_fix`, spatial/temporal upsample stages, or native refiner stages.
    #[serde(default)]
    pub is_nested_native: bool,
    /// Executed outer denoise steps in this pass.
    pub executed_steps: u64,
    /// Total denoiser evaluations per outer step (`solver_stages * guidance_multiplier`).
    pub evals_per_step: u64,
    /// Per-sample endpoint / boundary clean-estimate evaluations required by this pass.
    #[serde(default)]
    pub endpoint_evaluations: u64,
    /// Worst-case extra evaluations from conditional regions / regional prompting in this pass.
    #[serde(default)]
    pub conditional_region_max_evals: u64,
    /// Per-sample explicitly retained intermediate artifact bytes produced by this pass.
    #[serde(default)]
    pub retained_intermediate_bytes: u64,
    /// Optional exact precomputed per-pass step evaluations (used when a single pass contains
    /// multiple phases with heterogeneous guidance multipliers, e.g. `krea_multiphase`). When
    /// `None`, [`validate_whole_job_work`] computes `executed_steps * evals_per_step`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_step_evaluations: Option<u64>,
}

impl PassWorkSpec {
    /// Construct an authored pass work descriptor with `executed_steps` and `evals_per_step`.
    #[must_use]
    pub const fn authored(executed_steps: u64, evals_per_step: u64) -> Self {
        Self {
            is_nested_native: false,
            executed_steps,
            evals_per_step,
            endpoint_evaluations: 0,
            conditional_region_max_evals: 0,
            retained_intermediate_bytes: 0,
            explicit_step_evaluations: None,
        }
    }

    /// Construct a nested native pass work descriptor (e.g. `hires_fix` or upsample stage).
    #[must_use]
    pub const fn nested_native(executed_steps: u64, evals_per_step: u64) -> Self {
        Self {
            is_nested_native: true,
            executed_steps,
            evals_per_step,
            endpoint_evaluations: 0,
            conditional_region_max_evals: 0,
            retained_intermediate_bytes: 0,
            explicit_step_evaluations: None,
        }
    }

    #[must_use]
    pub const fn with_endpoint_evaluations(mut self, endpoint_evaluations: u64) -> Self {
        self.endpoint_evaluations = endpoint_evaluations;
        self
    }

    #[must_use]
    pub const fn with_conditional_region_max_evals(
        mut self,
        conditional_region_max_evals: u64,
    ) -> Self {
        self.conditional_region_max_evals = conditional_region_max_evals;
        self
    }

    #[must_use]
    pub const fn with_retained_intermediate_bytes(
        mut self,
        retained_intermediate_bytes: u64,
    ) -> Self {
        self.retained_intermediate_bytes = retained_intermediate_bytes;
        self
    }

    /// Override `executed_steps * evals_per_step` with an exact precomputed per-pass step
    /// evaluation total (for heterogeneous multi-phase passes).
    #[must_use]
    pub const fn with_explicit_step_evaluations(mut self, step_evaluations: u64) -> Self {
        self.explicit_step_evaluations = Some(step_evaluations);
        self
    }
}

/// Complete checked input to [`validate_whole_job_work`] (`§6.15`).
///
/// [`Default`] sets `sample_count: 1` because [`validate_whole_job_work`] explicitly refuses
/// `sample_count == 0` so a zero sample count cannot silently zero out per-sample caps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeJobWorkInput {
    /// Number of independent samples generated by the job (`prompt_batch.len().max(1) * count`).
    /// Must be `>= 1`.
    pub sample_count: u64,
    /// Number of user-authored passes per sample (checked in O(1) before inspecting `passes`).
    pub authored_passes: u64,
    /// Number of nested native passes per sample (e.g. `hires_fix`, upsample stages).
    pub nested_native_passes: u64,
    /// Per-sample pass work descriptors (covering authored + nested native passes).
    pub passes: Vec<PassWorkSpec>,
    /// Job-wide non-per-sample solver/model evaluations (e.g. shared refiner/conditioner evals).
    pub job_wide_evaluations: u64,
    /// Job-wide endpoint evaluations (counted in both `endpoint_evaluations` and
    /// `solver_evaluations`).
    pub job_wide_endpoint_evaluations: u64,
    /// Retained final output bytes for one sample.
    pub per_sample_final_output_bytes: u64,
    /// Job-wide explicitly retained output bytes (e.g. contact sheets, shared retained artifacts).
    pub job_wide_retained_output_bytes: u64,
}

impl Default for WholeJobWorkInput {
    fn default() -> Self {
        Self {
            sample_count: 1,
            authored_passes: 0,
            nested_native_passes: 0,
            passes: Vec::new(),
            job_wide_evaluations: 0,
            job_wide_endpoint_evaluations: 0,
            per_sample_final_output_bytes: 0,
            job_wide_retained_output_bytes: 0,
        }
    }
}

impl WholeJobWorkInput {
    /// Build a [`WholeJobWorkInput`] from a pass list, automatically tallying `authored_passes`
    /// and `nested_native_passes`.
    #[must_use]
    pub fn from_passes(
        sample_count: u64,
        passes: Vec<PassWorkSpec>,
        per_sample_final_output_bytes: u64,
    ) -> Self {
        let mut authored_passes = 0u64;
        let mut nested_native_passes = 0u64;
        for pass in &passes {
            if pass.is_nested_native {
                nested_native_passes += 1;
            } else {
                authored_passes += 1;
            }
        }
        Self {
            sample_count,
            authored_passes,
            nested_native_passes,
            passes,
            job_wide_evaluations: 0,
            job_wide_endpoint_evaluations: 0,
            per_sample_final_output_bytes,
            job_wide_retained_output_bytes: 0,
        }
    }
}

/// Exact checked whole-job work totals returned on successful admission (`§6.15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeJobWorkAccounting {
    pub version: u32,
    pub sample_count: u64,
    pub authored_passes: u64,
    pub nested_native_passes: u64,
    pub total_passes_per_sample: u64,
    pub expanded_passes: u64,
    pub executed_outer_steps: u64,
    pub solver_evaluations: u64,
    pub endpoint_evaluations: u64,
    pub retained_output_bytes: u64,
}

// =================================================================================================
// Shared Solver, Guidance, Schedule & Output-Byte Accounting Helpers
// =================================================================================================

/// Exact denoiser sub-evaluations per outer step for a canonical or route-registered solver name.
///
/// Delegates to [`Solver::stages_per_step`] for the curated solver vocabulary and covers shipping
/// non-curated aliases (including 4-stage `"rk4"` on Stable Audio 3 and 2-stage `"dpmpp_2s*"` /
/// `"heunpp2"` / `"midpoint"`).
#[must_use]
pub fn solver_stages_per_step(sampler: &str) -> u64 {
    if let Some(solver) = Solver::from_name(sampler) {
        return u64::from(solver.stages_per_step());
    }
    match sampler.trim().to_ascii_lowercase().as_str() {
        "rk4" => 4,
        "heun" | "heunpp2" | "dpmpp_sde" | "dpmpp_2s" | "dpmpp_2s_ancestral" | "midpoint" => 2,
        _ => 1,
    }
}

/// Nominal guidance branch multiplier for a [`GuidanceOperator`] when guidance is active.
#[must_use]
pub const fn guidance_operator_eval_multiplier(op: GuidanceOperator) -> u64 {
    match op {
        GuidanceOperator::Pag => 3,
        GuidanceOperator::PlainCfg
        | GuidanceOperator::CfgRescale
        | GuidanceOperator::QwenChannelL2NormRescale
        | GuidanceOperator::BooguResidualCfgNegated
        | GuidanceOperator::Apg
        | GuidanceOperator::CfgPp
        | GuidanceOperator::CfgZeroStar => 2,
    }
}

/// Effective guidance evaluation multiplier for one pass given route guidance support, guidance
/// scale, explicit [`GuidanceOperator`], and PAG activation.
///
/// - Routes without a guidance axis always evaluate `1` branch.
/// - `GuidanceOperator::CfgPp` always evaluates `2` branches (CFG++ operates at scales `<= 1.0`).
/// - PAG evaluates `3` branches when CFG is also active (`scale > 1.0` or omitted) and `2` when
///   only cond + perturbed-attention run (`scale <= 1.0`).
/// - Standard CFG / CFG-rescale / APG evaluate `2` branches when `scale > 1.0` or omitted, and
///   `1` when `scale <= 1.0`.
#[must_use]
pub fn guidance_eval_multiplier(
    supports_guidance: bool,
    guidance_scale: Option<f32>,
    guidance_operator: Option<GuidanceOperator>,
    pag_active: bool,
) -> u64 {
    if !supports_guidance {
        return 1;
    }
    let cfg_active = guidance_scale.is_none_or(|g| g > 1.0);
    if pag_active || matches!(guidance_operator, Some(GuidanceOperator::Pag)) {
        return if cfg_active { 3 } else { 2 };
    }
    match guidance_operator {
        Some(GuidanceOperator::CfgPp) => 2,
        Some(_) | None => {
            if cfg_active {
                2
            } else {
                1
            }
        }
    }
}

/// Effective guidance evaluation multiplier from request-level string/method knobs, including
/// optional dual-branch `image_guidance` (`> 1.0` adds one reference-uncond branch).
#[must_use]
pub fn guidance_method_eval_multiplier(
    supports_guidance: bool,
    guidance_scale: Option<f32>,
    guidance_method: Option<&str>,
    pag_active: bool,
    image_guidance: Option<f32>,
) -> u64 {
    let op = guidance_method.and_then(|method| match method {
        "cfg" | "plain_cfg" => Some(GuidanceOperator::PlainCfg),
        "cfg_rescale" => Some(GuidanceOperator::CfgRescale),
        "apg" => Some(GuidanceOperator::Apg),
        "cfg_pp" => Some(GuidanceOperator::CfgPp),
        "pag" => Some(GuidanceOperator::Pag),
        "cfg_zero_star" => Some(GuidanceOperator::CfgZeroStar),
        _ => None,
    });
    let base = guidance_eval_multiplier(supports_guidance, guidance_scale, op, pag_active);
    if supports_guidance && image_guidance.is_some_and(|ig| ig > 1.0) {
        base + 1
    } else {
        base
    }
}

/// Checked `solver_stages_per_step(sampler) * guidance_multiplier`.
pub fn checked_evals_per_step(
    sampler: &str,
    guidance_multiplier: u64,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<u64, WholeJobWorkRefusal> {
    let stages = solver_stages_per_step(sampler);
    stages.checked_mul(guidance_multiplier).ok_or_else(|| {
        WholeJobWorkRefusal::overflow(
            limits,
            "solver_evaluations",
            limits.max_solver_evaluations,
            format!(
                "evals_per_step overflow for sampler '{sampler}' ({stages} * {guidance_multiplier})"
            ),
        )
    })
}

/// Checked ComfyUI fresh-schedule step count `⌊steps / denoise⌋` (`DEC-4`, `§6.15`).
///
/// Refuses non-finite / out-of-range `denoise`, integer overflow, and pathological expansions
/// above [`MAX_FRESH_SCHEDULE_STEPS`] BEFORE any caller allocates a schedule `Vec<f32>`.
pub fn checked_denoise_pass_schedule_steps(
    steps: u32,
    denoise: f32,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<usize, WholeJobWorkRefusal> {
    if steps == 0 || !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "executed_outer_steps",
            limits.max_executed_outer_steps,
            format!("invalid schedule parameters steps={steps}, denoise={denoise}"),
        ));
    }
    let steps_u64 = u64::from(steps);
    let expanded_u64 = if denoise > 0.9999 {
        steps_u64
    } else {
        // Match `denoise_pass_schedule_steps` f32 ratio while checking bounds in f64 before cast.
        let ratio_f32 = (steps as f32) / denoise;
        if !ratio_f32.is_finite()
            || ratio_f32 < 0.0
            || f64::from(ratio_f32) > (MAX_FRESH_SCHEDULE_STEPS as f64)
        {
            return Err(WholeJobWorkRefusal::overflow(
                limits,
                "schedule_steps",
                MAX_FRESH_SCHEDULE_STEPS,
                format!(
                    "fresh schedule expansion steps={steps} / denoise={denoise} overflows or exceeds schedule cap {MAX_FRESH_SCHEDULE_STEPS}"
                ),
            ));
        }
        (ratio_f32 as u64).max(steps_u64)
    };
    if expanded_u64 > MAX_FRESH_SCHEDULE_STEPS {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "schedule_steps",
            MAX_FRESH_SCHEDULE_STEPS,
            format!(
                "fresh schedule expansion {expanded_u64} exceeds schedule cap {MAX_FRESH_SCHEDULE_STEPS}"
            ),
        ));
    }
    usize::try_from(expanded_u64).map_err(|_| {
        WholeJobWorkRefusal::overflow(
            limits,
            "schedule_steps",
            MAX_FRESH_SCHEDULE_STEPS,
            format!("fresh schedule expansion {expanded_u64} exceeds platform usize"),
        )
    })
}

/// Checked retained byte size of one rendered image (`width * height * channels * bytes_per_channel`).
///
/// SDR uses 1 byte/channel (`u8`); HDR uses 4 bytes/channel (`f32` upper bound).
pub fn checked_image_output_bytes(
    width: u32,
    height: u32,
    channels: OutputChannels,
    hdr: bool,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<u64, WholeJobWorkRefusal> {
    let ch: u64 = match channels {
        OutputChannels::Rgb => 3,
        OutputChannels::Rgba => 4,
    };
    let bpc: u64 = if hdr { 4 } else { 1 };
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(ch))
        .and_then(|b| b.checked_mul(bpc))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!("image output byte calculation overflowed for {width}x{height} ({ch}ch, {bpc}B/ch)"),
            )
        })
}

/// Checked retained byte size of one rendered video clip
/// (`width * height * frames * channels * bytes_per_channel`).
pub fn checked_video_output_bytes(
    width: u32,
    height: u32,
    frames: u32,
    channels: OutputChannels,
    hdr: bool,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<u64, WholeJobWorkRefusal> {
    let per_frame = checked_image_output_bytes(width, height, channels, hdr, limits)?;
    per_frame
        .checked_mul(u64::from(frames.max(1)))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "video output byte calculation overflowed for {width}x{height} x {} frame(s)",
                    frames.max(1)
                ),
            )
        })
}

/// Checked retained byte size of one rendered PCM audio clip
/// (`ceil(duration_secs * sample_rate) * audio_channels * bytes_per_sample`).
///
/// Refuses non-finite, negative, or overflowing `duration_secs` with
/// [`WholeJobWorkIssueCode::WholeJobWorkOverflow`] instead of truncating float-to-int.
pub fn checked_audio_output_bytes(
    duration_secs: f32,
    sample_rate: u32,
    audio_channels: u32,
    bytes_per_sample: u64,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<u64, WholeJobWorkRefusal> {
    if !duration_secs.is_finite() || duration_secs < 0.0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "retained_output_bytes",
            limits.max_retained_output_bytes,
            format!("non-finite or negative audio duration {duration_secs}s"),
        ));
    }
    let samples_f64 = (f64::from(duration_secs) * f64::from(sample_rate)).ceil();
    // 2^53 - 1 is the exact integer precision boundary for IEEE-754 f64.
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_991.0;
    if !samples_f64.is_finite() || !(0.0..=MAX_EXACT_F64_INT).contains(&samples_f64) {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "retained_output_bytes",
            limits.max_retained_output_bytes,
            format!(
                "audio sample count overflowed for duration={duration_secs}s @ {sample_rate}Hz"
            ),
        ));
    }
    let samples = samples_f64 as u64;
    samples
        .checked_mul(u64::from(audio_channels))
        .and_then(|s| s.checked_mul(bytes_per_sample))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "audio output byte calculation overflowed for {samples} samples x {audio_channels}ch x {bytes_per_sample}B"
                ),
            )
        })
}

// =================================================================================================
// Core Checked Whole-Job Work Validator (`§6.15`, `M10`)
// =================================================================================================

/// Validate expanded whole-job work and retained output bytes using checked unsigned integer
/// arithmetic ONLY (`§6.15`, `M10`).
///
/// Enforces O(1) `sample_count >= 1` and pass-count checks BEFORE iterating `input.passes`,
/// tallies actual authored and nested native entries from `input.passes` so declared counts cannot
/// under-report `max_authored_passes`, refuses every arithmetic overflow (and `sample_count == 0`)
/// with [`WholeJobWorkIssueCode::WholeJobWorkOverflow`], and refuses every cap breach with its
/// exact typed [`WholeJobWorkIssueCode`].
pub fn validate_whole_job_work(
    input: &WholeJobWorkInput,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<WholeJobWorkAccounting, WholeJobWorkRefusal> {
    // 1. O(1) sample-count and pass-count checks BEFORE iterating `input.passes`.
    if input.sample_count == 0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "sample_count",
            limits.max_expanded_passes,
            "sample_count must be >= 1 (0 would zero out per-sample work and retained-output caps)",
        ));
    }

    if input.authored_passes > limits.max_authored_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
            "authored_passes",
            input.authored_passes,
            limits.max_authored_passes,
            format!(
                "authored passes {} exceeds cap {}",
                input.authored_passes, limits.max_authored_passes
            ),
        ));
    }

    let total_passes_per_sample = input
        .authored_passes
        .checked_add(input.nested_native_passes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "total_passes_per_sample",
                limits.max_total_passes_per_sample,
                format!(
                    "total passes per sample overflowed ({} + {})",
                    input.authored_passes, input.nested_native_passes
                ),
            )
        })?;
    if total_passes_per_sample > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            total_passes_per_sample,
            limits.max_total_passes_per_sample,
            format!(
                "total passes per sample {total_passes_per_sample} (authored {} + nested native {}) exceeds cap {}",
                input.authored_passes,
                input.nested_native_passes,
                limits.max_total_passes_per_sample
            ),
        ));
    }

    // Also guard against a caller passing a `passes` slice longer than declared totals.
    let actual_pass_entries = input.passes.len() as u64;
    if actual_pass_entries > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            actual_pass_entries,
            limits.max_total_passes_per_sample,
            format!(
                "pass descriptor count {actual_pass_entries} exceeds total_passes_per_sample cap {}",
                limits.max_total_passes_per_sample
            ),
        ));
    }

    // Tally actual authored / nested-native entries from the bounded `input.passes` slice so a
    // caller cannot under-declare `authored_passes: 0` with >cap authored entries.
    let mut actual_authored_entries = 0u64;
    let mut actual_nested_entries = 0u64;
    for pass in &input.passes {
        if pass.is_nested_native {
            actual_nested_entries += 1;
        } else {
            actual_authored_entries += 1;
        }
    }
    let effective_authored_passes = input.authored_passes.max(actual_authored_entries);
    if effective_authored_passes > limits.max_authored_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
            "authored_passes",
            effective_authored_passes,
            limits.max_authored_passes,
            format!(
                "authored passes {effective_authored_passes} (declared {}, actual pass entries {actual_authored_entries}) exceeds cap {}",
                input.authored_passes, limits.max_authored_passes
            ),
        ));
    }
    let effective_nested_native_passes = input.nested_native_passes.max(actual_nested_entries);
    let effective_total_passes_per_sample = effective_authored_passes
        .checked_add(effective_nested_native_passes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "total_passes_per_sample",
                limits.max_total_passes_per_sample,
                format!(
                    "total passes per sample overflowed ({effective_authored_passes} + {effective_nested_native_passes})"
                ),
            )
        })?
        .max(actual_pass_entries);
    if effective_total_passes_per_sample > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            effective_total_passes_per_sample,
            limits.max_total_passes_per_sample,
            format!(
                "total passes per sample {effective_total_passes_per_sample} (authored {effective_authored_passes} + nested native {effective_nested_native_passes}) exceeds cap {}",
                limits.max_total_passes_per_sample
            ),
        ));
    }

    let expanded_passes = input
        .sample_count
        .checked_mul(effective_total_passes_per_sample)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "expanded_passes",
                limits.max_expanded_passes,
                format!(
                    "expanded passes overflowed (sample_count={} * total_passes_per_sample={})",
                    input.sample_count, effective_total_passes_per_sample
                ),
            )
        })?;
    if expanded_passes > limits.max_expanded_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded,
            "expanded_passes",
            expanded_passes,
            limits.max_expanded_passes,
            format!(
                "expanded passes {expanded_passes} ({} samples * {effective_total_passes_per_sample} passes/sample) exceeds cap {}",
                input.sample_count, limits.max_expanded_passes
            ),
        ));
    }

    // 2. Bounded O(passes) checked accumulation across per-sample passes.
    let mut per_sample_steps = 0u64;
    let mut per_sample_evals = 0u64;
    let mut per_sample_endpoint_evals = 0u64;
    let mut per_sample_retained_intermediate_bytes = 0u64;

    for (idx, pass) in input.passes.iter().enumerate() {
        per_sample_steps = per_sample_steps
            .checked_add(pass.executed_steps)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "executed_outer_steps",
                    limits.max_executed_outer_steps,
                    format!(
                        "per-sample executed_outer_steps overflowed at pass {idx} (+{})",
                        pass.executed_steps
                    ),
                )
            })?;

        let pass_step_evals = match pass.explicit_step_evaluations {
            Some(explicit) => explicit,
            None => pass
                .executed_steps
                .checked_mul(pass.evals_per_step)
                .ok_or_else(|| {
                    WholeJobWorkRefusal::overflow(
                        limits,
                        "solver_evaluations",
                        limits.max_solver_evaluations,
                        format!(
                            "pass {idx} step evaluations overflowed ({} steps * {} evals/step)",
                            pass.executed_steps, pass.evals_per_step
                        ),
                    )
                })?,
        };

        let pass_total_evals = pass_step_evals
            .checked_add(pass.endpoint_evaluations)
            .and_then(|v| v.checked_add(pass.conditional_region_max_evals))
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "solver_evaluations",
                    limits.max_solver_evaluations,
                    format!(
                        "pass {idx} total evaluations overflowed (step_evals={pass_step_evals}, endpoint_evals={}, conditional_region_max_evals={})",
                        pass.endpoint_evaluations, pass.conditional_region_max_evals
                    ),
                )
            })?;

        per_sample_evals = per_sample_evals
            .checked_add(pass_total_evals)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "solver_evaluations",
                    limits.max_solver_evaluations,
                    format!(
                        "per-sample solver_evaluations overflowed at pass {idx} (+{pass_total_evals})"
                    ),
                )
            })?;

        per_sample_endpoint_evals = per_sample_endpoint_evals
            .checked_add(pass.endpoint_evaluations)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "endpoint_evaluations",
                    limits.max_endpoint_evaluations,
                    format!(
                        "per-sample endpoint_evaluations overflowed at pass {idx} (+{})",
                        pass.endpoint_evaluations
                    ),
                )
            })?;

        per_sample_retained_intermediate_bytes = per_sample_retained_intermediate_bytes
            .checked_add(pass.retained_intermediate_bytes)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "retained_output_bytes",
                    limits.max_retained_output_bytes,
                    format!(
                        "per-sample retained intermediate bytes overflowed at pass {idx} (+{})",
                        pass.retained_intermediate_bytes
                    ),
                )
            })?;
    }

    // 3. Whole-job checked multiplications and cap enforcement.
    let executed_outer_steps = input
        .sample_count
        .checked_mul(per_sample_steps)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "executed_outer_steps",
                limits.max_executed_outer_steps,
                format!(
                    "executed_outer_steps overflowed (sample_count={} * per_sample_steps={per_sample_steps})",
                    input.sample_count
                ),
            )
        })?;
    if executed_outer_steps > limits.max_executed_outer_steps {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded,
            "executed_outer_steps",
            executed_outer_steps,
            limits.max_executed_outer_steps,
            format!(
                "executed outer steps {executed_outer_steps} ({} samples * {per_sample_steps} steps/sample) exceeds cap {}",
                input.sample_count, limits.max_executed_outer_steps
            ),
        ));
    }

    let solver_evaluations = input
        .sample_count
        .checked_mul(per_sample_evals)
        .and_then(|v| v.checked_add(input.job_wide_evaluations))
        .and_then(|v| v.checked_add(input.job_wide_endpoint_evaluations))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "solver_evaluations",
                limits.max_solver_evaluations,
                format!(
                    "solver_evaluations overflowed (sample_count={} * per_sample_evals={per_sample_evals} + job_wide={} + job_wide_endpoint={})",
                    input.sample_count,
                    input.job_wide_evaluations,
                    input.job_wide_endpoint_evaluations
                ),
            )
        })?;
    if solver_evaluations > limits.max_solver_evaluations {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded,
            "solver_evaluations",
            solver_evaluations,
            limits.max_solver_evaluations,
            format!(
                "solver evaluations {solver_evaluations} exceeds cap {}",
                limits.max_solver_evaluations
            ),
        ));
    }

    let endpoint_evaluations = input
        .sample_count
        .checked_mul(per_sample_endpoint_evals)
        .and_then(|v| v.checked_add(input.job_wide_endpoint_evaluations))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "endpoint_evaluations",
                limits.max_endpoint_evaluations,
                format!(
                    "endpoint_evaluations overflowed (sample_count={} * per_sample_endpoint_evals={per_sample_endpoint_evals} + job_wide_endpoint={})",
                    input.sample_count, input.job_wide_endpoint_evaluations
                ),
            )
        })?;
    if endpoint_evaluations > limits.max_endpoint_evaluations {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded,
            "endpoint_evaluations",
            endpoint_evaluations,
            limits.max_endpoint_evaluations,
            format!(
                "endpoint evaluations {endpoint_evaluations} exceeds cap {}",
                limits.max_endpoint_evaluations
            ),
        ));
    }

    let per_sample_retained_bytes = input
        .per_sample_final_output_bytes
        .checked_add(per_sample_retained_intermediate_bytes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "per-sample retained output bytes overflowed (final={} + intermediate={per_sample_retained_intermediate_bytes})",
                    input.per_sample_final_output_bytes
                ),
            )
        })?;
    let retained_output_bytes = input
        .sample_count
        .checked_mul(per_sample_retained_bytes)
        .and_then(|v| v.checked_add(input.job_wide_retained_output_bytes))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "retained_output_bytes overflowed (sample_count={} * per_sample_retained={per_sample_retained_bytes} + job_wide={})",
                    input.sample_count, input.job_wide_retained_output_bytes
                ),
            )
        })?;
    if retained_output_bytes > limits.max_retained_output_bytes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded,
            "retained_output_bytes",
            retained_output_bytes,
            limits.max_retained_output_bytes,
            format!(
                "retained output bytes {retained_output_bytes} exceeds cap {}",
                limits.max_retained_output_bytes
            ),
        ));
    }

    Ok(WholeJobWorkAccounting {
        version: limits.version,
        sample_count: input.sample_count,
        authored_passes: effective_authored_passes,
        nested_native_passes: effective_nested_native_passes,
        total_passes_per_sample: effective_total_passes_per_sample,
        expanded_passes,
        executed_outer_steps,
        solver_evaluations,
        endpoint_evaluations,
        retained_output_bytes,
    })
}

// =================================================================================================
// Pre-Allocation Spec, Plan, ComposedPlan & Request Validators
// =================================================================================================

/// O(1) checked effective sample count (`prompt_batch.len().max(1) * count.max(1)`).
fn checked_effective_sample_count(
    prompt_batch_len: u64,
    count: u32,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<u64, WholeJobWorkRefusal> {
    let batch_len = prompt_batch_len.max(1);
    let count_u64 = u64::from(count.max(1));
    batch_len.checked_mul(count_u64).ok_or_else(|| {
        WholeJobWorkRefusal::overflow(
            limits,
            "expanded_passes",
            limits.max_expanded_passes,
            format!(
                "effective sample_count overflowed (prompt_batch.len()={batch_len} * count={count_u64})"
            ),
        )
    })
}

/// O(1) pre-allocation pass-count and expanded-pass guard shared by all whole-job validators.
fn precheck_pass_counts(
    sample_count: u64,
    authored_passes: u64,
    nested_native_passes: u64,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<(u64, u64), WholeJobWorkRefusal> {
    if sample_count == 0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "sample_count",
            limits.max_expanded_passes,
            "sample_count must be >= 1 (0 would zero out per-sample work and retained-output caps)",
        ));
    }
    if authored_passes > limits.max_authored_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
            "authored_passes",
            authored_passes,
            limits.max_authored_passes,
            format!(
                "authored passes {authored_passes} exceeds cap {}",
                limits.max_authored_passes
            ),
        ));
    }
    let total_passes = authored_passes
        .checked_add(nested_native_passes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "total_passes_per_sample",
                limits.max_total_passes_per_sample,
                format!(
                    "total passes per sample overflowed ({authored_passes} + {nested_native_passes})"
                ),
            )
        })?;
    if total_passes > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            total_passes,
            limits.max_total_passes_per_sample,
            format!(
                "total passes per sample {total_passes} (authored {authored_passes} + nested native {nested_native_passes}) exceeds cap {}",
                limits.max_total_passes_per_sample
            ),
        ));
    }
    let expanded_passes = sample_count.checked_mul(total_passes).ok_or_else(|| {
        WholeJobWorkRefusal::overflow(
            limits,
            "expanded_passes",
            limits.max_expanded_passes,
            format!(
                "expanded passes overflowed (sample_count={sample_count} * total_passes_per_sample={total_passes})"
            ),
        )
    })?;
    if expanded_passes > limits.max_expanded_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded,
            "expanded_passes",
            expanded_passes,
            limits.max_expanded_passes,
            format!(
                "expanded passes {expanded_passes} ({sample_count} samples * {total_passes} passes/sample) exceeds cap {}",
                limits.max_expanded_passes
            ),
        ));
    }
    Ok((total_passes, expanded_passes))
}

/// Pre-allocation validation of a [`ChainedDenoisePassesSpec`] BEFORE allocating any schedule,
/// pass, or slice vectors (`§6.15`).
///
/// Enforces O(1) pass-count checks first so huge pass lists fail immediately with zero allocations.
#[allow(clippy::too_many_arguments)]
pub fn validate_chained_denoise_spec_work(
    spec: &ChainedDenoisePassesSpec,
    sample_count: u64,
    request_steps: Option<u32>,
    request_sampler: Option<&str>,
    request_guidance: Option<f32>,
    default_steps: u32,
    default_sampler: &str,
    default_guidance: Option<f32>,
    supports_guidance: bool,
    pag_active: bool,
    initial_geometry: Option<(u32, u32)>,
    output_channels: OutputChannels,
    hdr: bool,
    frames: u32,
    nested_native_passes: &[PassWorkSpec],
    limits: &WholeJobWorkLimits,
) -> std::result::Result<WholeJobWorkAccounting, WholeJobWorkRefusal> {
    let authored_passes = spec.passes.len() as u64;
    let nested_passes = nested_native_passes.len() as u64;
    let sample_count_u64 = sample_count.max(1);

    // O(1) pass-count & expanded-pass pre-check BEFORE allocating `Vec<PassWorkSpec>`!
    let (total_passes, _) =
        precheck_pass_counts(sample_count_u64, authored_passes, nested_passes, limits)?;

    // Bounded allocation (<= max_total_passes_per_sample).
    let pass_capacity = usize::try_from(total_passes).map_err(|_| {
        WholeJobWorkRefusal::overflow(
            limits,
            "total_passes_per_sample",
            limits.max_total_passes_per_sample,
            format!("total passes per sample {total_passes} exceeds platform usize"),
        )
    })?;
    let mut pass_specs = Vec::with_capacity(pass_capacity);
    let mut current_geom = initial_geometry;
    let mut current_frames = u64::from(frames.max(1));

    for (idx, entry) in spec.passes.iter().enumerate() {
        let steps = entry.steps.or(request_steps).unwrap_or(default_steps);
        let sampler = entry
            .sampler
            .as_deref()
            .or(request_sampler)
            .unwrap_or(default_sampler);
        let guidance = entry.guidance.or(request_guidance).or(default_guidance);
        let guidance_mult = guidance_eval_multiplier(
            supports_guidance,
            guidance,
            entry.guidance_operator,
            pag_active,
        );
        let evals_per_step = checked_evals_per_step(sampler, guidance_mult, limits)?;

        // Update tracked geometry and temporal frame count through PixelRoundTrip / LatentResample
        // with checked arithmetic.
        let transition_in = entry.resolved_transition(idx);
        current_geom = match transition_in {
            ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => Some((width, height)),
            ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor,
                temporal_factor,
            } => {
                let temporal_u64 = u64::from(temporal_factor.max(1));
                current_frames = current_frames.checked_mul(temporal_u64).ok_or_else(|| {
                    WholeJobWorkRefusal::overflow(
                        limits,
                        "retained_output_bytes",
                        limits.max_retained_output_bytes,
                        format!(
                            "pass {idx} LatentResample temporal_factor frame overflow ({current_frames} * {temporal_factor})"
                        ),
                    )
                })?;
                match current_geom {
                    Some((w, h)) => {
                        let next_w =
                            w.checked_mul(u32::from(spatial_factor.0)).ok_or_else(|| {
                                WholeJobWorkRefusal::overflow(
                                    limits,
                                    "retained_output_bytes",
                                    limits.max_retained_output_bytes,
                                    format!(
                                        "pass {idx} LatentResample width overflow ({w} * {})",
                                        spatial_factor.0
                                    ),
                                )
                            })?;
                        let next_h =
                            h.checked_mul(u32::from(spatial_factor.1)).ok_or_else(|| {
                                WholeJobWorkRefusal::overflow(
                                    limits,
                                    "retained_output_bytes",
                                    limits.max_retained_output_bytes,
                                    format!(
                                        "pass {idx} LatentResample height overflow ({h} * {})",
                                        spatial_factor.1
                                    ),
                                )
                            })?;
                        Some((next_w, next_h))
                    }
                    None => None,
                }
            }
            _ => current_geom,
        };

        // If the NEXT pass requires a clean estimate, charge its EstimateSource boundary evals
        // (1 for EndpointEvaluation, 0 for PreviousEvaluation).
        let endpoint_evals = spec
            .passes
            .get(idx + 1)
            .filter(|next| next.resolved_transition(idx + 1).requires_clean_estimate())
            .map_or(0u64, |next| {
                u64::from(
                    next.estimate_source
                        .unwrap_or_default()
                        .boundary_evaluations(),
                )
            });

        pass_specs.push(
            PassWorkSpec::authored(u64::from(steps), evals_per_step)
                .with_endpoint_evaluations(endpoint_evals),
        );
    }

    pass_specs.extend_from_slice(nested_native_passes);

    let per_sample_final_output_bytes = match current_geom {
        Some((w, h)) if w > 0 && h > 0 => {
            let per_frame = checked_image_output_bytes(w, h, output_channels, hdr, limits)?;
            per_frame.checked_mul(current_frames).ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "retained_output_bytes",
                    limits.max_retained_output_bytes,
                    format!(
                        "video output byte calculation overflowed for {w}x{h} x {current_frames} frame(s)"
                    ),
                )
            })?
        }
        _ => 0,
    };

    let input = WholeJobWorkInput {
        sample_count: sample_count_u64,
        authored_passes,
        nested_native_passes: nested_passes,
        passes: pass_specs,
        job_wide_evaluations: 0,
        job_wide_endpoint_evaluations: 0,
        per_sample_final_output_bytes,
        job_wide_retained_output_bytes: 0,
    };
    let accounting = validate_whole_job_work(&input, limits)?;

    // After whole-job totals pass, also guard fresh ComfyUI `steps / denoise` schedule expansion
    // so tiny `denoise` (e.g. `1e-30`) refuses with `WholeJobWorkOverflow` before schedule alloc.
    for entry in &spec.passes {
        let steps = entry.steps.or(request_steps).unwrap_or(default_steps);
        let denoise = entry.denoise.unwrap_or(DEFAULT_PASS_DENOISE);
        if steps > 0 && denoise.is_finite() && denoise > 0.0 && denoise <= 1.0 {
            let _ = checked_denoise_pass_schedule_steps(steps, denoise, limits)?;
        }
    }

    Ok(accounting)
}

/// Defense-in-depth whole-job work validation over a [`ResolvedChainedDenoisePlan`] BEFORE
/// allocating compiled pass/slice vectors (`§6.15`).
pub fn validate_resolved_chained_plan_work(
    plan: &ResolvedChainedDenoisePlan,
    sample_count: u32,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<WholeJobWorkAccounting, WholeJobWorkRefusal> {
    let authored_passes = plan.passes.len() as u64;
    let sample_count_u64 = u64::from(sample_count.max(1));

    // O(1) pass-count & expanded-pass guard before any allocation.
    let _ = precheck_pass_counts(sample_count_u64, authored_passes, 0, limits)?;

    let mut pass_specs = Vec::with_capacity(plan.passes.len());
    let mut final_geom = None;
    for (idx, pass) in plan.passes.iter().enumerate() {
        let supports_guidance = pass.guidance.is_some() || pass.guidance_operator.is_some();
        let guidance_mult = guidance_eval_multiplier(
            supports_guidance,
            pass.guidance,
            pass.guidance_operator,
            false,
        );
        let evals_per_step = checked_evals_per_step(&pass.sampler, guidance_mult, limits)?;
        let endpoint_evals = plan
            .passes
            .get(idx + 1)
            .filter(|next| next.transition_in.requires_clean_estimate())
            .map_or(0u64, |next| {
                u64::from(
                    next.estimate_source
                        .unwrap_or_default()
                        .boundary_evaluations(),
                )
            });
        if pass.geometry.is_some() {
            final_geom = pass.geometry;
        }
        pass_specs.push(
            PassWorkSpec::authored(pass.executed_steps as u64, evals_per_step)
                .with_endpoint_evaluations(endpoint_evals),
        );
    }

    let per_sample_final_output_bytes = match final_geom {
        Some((w, h)) if w > 0 && h > 0 => {
            checked_image_output_bytes(w, h, OutputChannels::Rgb, false, limits)?
        }
        _ => 0,
    };

    let input = WholeJobWorkInput {
        sample_count: sample_count_u64,
        authored_passes,
        nested_native_passes: 0,
        passes: pass_specs,
        job_wide_evaluations: 0,
        job_wide_endpoint_evaluations: 0,
        per_sample_final_output_bytes,
        job_wide_retained_output_bytes: 0,
    };
    validate_whole_job_work(&input, limits)
}

/// Defense-in-depth whole-job work validation over a [`ComposedRenderPlan`] (including composed
/// user chains, `hires_fix` nested passes, `low_res_start` intra-pass endpoint evaluations, and
/// `pag_active` multipliers) BEFORE compiling slices (`§6.15`).
pub fn validate_composed_render_plan_work(
    plan: &ComposedRenderPlan,
    sample_count: u32,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<WholeJobWorkAccounting, WholeJobWorkRefusal> {
    let total_passes = plan.passes.len() as u64;
    let sample_count_u64 = u64::from(sample_count.max(1));

    // O(1) pass-count & expanded-pass guard before any allocation.
    let _ = precheck_pass_counts(sample_count_u64, 0, total_passes, limits)?;

    let mut pass_specs = Vec::with_capacity(plan.passes.len());
    let mut authored_passes = 0u64;
    let mut nested_native_passes = 0u64;
    let mut final_geom: Option<(u32, u32)> = None;

    for (idx, pass) in plan.passes.iter().enumerate() {
        let is_nested = pass.pass_role == "hires_fix" || pass.produced_reference.is_some();
        if is_nested {
            nested_native_passes += 1;
        } else {
            authored_passes += 1;
        }

        let supports_guidance = pass.base_guidance > 1.0
            || pass.guidance_operator.is_some()
            || pass.pag_active
            || pass.phases.iter().any(|ph| ph.guidance > 1.0);
        let phase_step_sum: usize = pass
            .phases
            .iter()
            .map(|ph| ph.end_step.saturating_sub(ph.first_step))
            .sum();
        let (evals_per_step, explicit_step_evals) = if !pass.phases.is_empty()
            && phase_step_sum == pass.executed_steps
        {
            let mut total_evals = 0u64;
            for (phase_idx, ph) in pass.phases.iter().enumerate() {
                let ph_steps = ph.end_step.saturating_sub(ph.first_step) as u64;
                let ph_mult = guidance_eval_multiplier(
                    supports_guidance,
                    Some(ph.guidance),
                    pass.guidance_operator,
                    pass.pag_active,
                );
                let ph_eps = checked_evals_per_step(&pass.sampler, ph_mult, limits)?;
                let ph_evals = ph_steps.checked_mul(ph_eps).ok_or_else(|| {
                        WholeJobWorkRefusal::overflow(
                            limits,
                            "solver_evaluations",
                            limits.max_solver_evaluations,
                            format!(
                                "pass {idx} phase {phase_idx} evaluations overflowed ({ph_steps} * {ph_eps})"
                            ),
                        )
                    })?;
                total_evals = total_evals.checked_add(ph_evals).ok_or_else(|| {
                    WholeJobWorkRefusal::overflow(
                        limits,
                        "solver_evaluations",
                        limits.max_solver_evaluations,
                        format!("pass {idx} phase evaluation sum overflowed"),
                    )
                })?;
            }
            (0u64, Some(total_evals))
        } else {
            let guidance_mult = guidance_eval_multiplier(
                supports_guidance,
                Some(pass.base_guidance),
                pass.guidance_operator,
                pass.pag_active,
            );
            (
                checked_evals_per_step(&pass.sampler, guidance_mult, limits)?,
                None,
            )
        };

        // Count intra-pass clean-estimate transitions (e.g. `low_res_start`) + inter-pass clean
        // estimate boundaries (honoring `EstimateSource::boundary_evaluations`).
        let intra_pass_endpoints = pass
            .transitions
            .iter()
            .flat_map(|t| t.actions.iter())
            .filter(|a| {
                matches!(
                    a,
                    PhaseTransitionAction::CleanEstimateSpatialResizeRenoise { .. }
                )
            })
            .count() as u64;
        let next_endpoints = plan
            .passes
            .get(idx + 1)
            .filter(|next| {
                next.transition_in
                    .as_ref()
                    .is_none_or(ChainedDenoiseTransitionMode::requires_clean_estimate)
            })
            .map_or(0u64, |next| {
                u64::from(
                    next.estimate_source
                        .unwrap_or_default()
                        .boundary_evaluations(),
                )
            });
        let endpoint_evals = intra_pass_endpoints
            .checked_add(next_endpoints)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "endpoint_evaluations",
                    limits.max_endpoint_evaluations,
                    format!("pass {idx} endpoint evaluation count overflowed"),
                )
            })?;

        if pass.target_width > 0 && pass.target_height > 0 {
            final_geom = Some((pass.target_width, pass.target_height));
        }

        let mut spec = if is_nested {
            PassWorkSpec::nested_native(pass.executed_steps as u64, evals_per_step)
        } else {
            PassWorkSpec::authored(pass.executed_steps as u64, evals_per_step)
        }
        .with_endpoint_evaluations(endpoint_evals);
        if let Some(step_evals) = explicit_step_evals {
            spec = spec.with_explicit_step_evaluations(step_evals);
        }
        pass_specs.push(spec);
    }

    let per_sample_final_output_bytes = match final_geom {
        Some((w, h)) => checked_image_output_bytes(w, h, OutputChannels::Rgb, false, limits)?,
        None => 0,
    };

    let input = WholeJobWorkInput {
        sample_count: sample_count_u64,
        authored_passes,
        nested_native_passes,
        passes: pass_specs,
        job_wide_evaluations: 0,
        job_wide_endpoint_evaluations: 0,
        per_sample_final_output_bytes,
        job_wide_retained_output_bytes: 0,
    };
    validate_whole_job_work(&input, limits)
}

/// Validate whole-job expanded work for ANY [`GenerationRequest`] + [`Capabilities`] pair
/// (native single-pass, `phases`, `low_res_start`, `chained_denoise_passes`, image, video, or
/// audio) against `limits` (`§6.15`).
///
/// Callable from `Capabilities::validate_request`, worker preflight, HTTP, MCP, and WASM without
/// loading weights or allocating schedule/slice vectors.
#[allow(clippy::too_many_arguments)]
pub fn validate_request_whole_job_work(
    id: &str,
    caps: &Capabilities,
    req: &GenerationRequest,
    modality: Modality,
    default_steps: u32,
    default_sampler: &str,
    nested_native_passes: &[PassWorkSpec],
    limits: &WholeJobWorkLimits,
) -> Result<WholeJobWorkAccounting> {
    limits.validate_version()?;

    let effective_sample_count =
        checked_effective_sample_count(req.prompt_batch.len() as u64, req.count, limits).map_err(
            |mut refusal| {
                refusal.detail = format!("{id}: {}", refusal.detail);
                Error::WholeJobWorkRefused(refusal)
            },
        )?;
    let pag_active = req
        .effective_pag()
        .map_err(|err| Error::Msg(format!("{id}: {err}")))?
        .is_some_and(|p| p.scale > 0.0);
    let hdr = req.hdr.is_some();
    let default_sampler_effective = if !default_sampler.is_empty() {
        default_sampler
    } else {
        caps.samplers.first().copied().unwrap_or("euler")
    };
    let req_sampler = req.sampler.as_deref();
    let frames = if modality == Modality::Video {
        req.frames.unwrap_or(1).max(1)
    } else {
        1
    };

    // Chained denoise passes path: O(1) pass-count check before any allocation.
    if let Some(spec) = &req.features.chained_denoise_passes {
        let initial_geom = match modality {
            Modality::Audio | Modality::Vector => None,
            _ => (req.width > 0 && req.height > 0).then_some((req.width, req.height)),
        };
        let mut accounting = validate_chained_denoise_spec_work(
            spec,
            effective_sample_count,
            req.steps,
            req_sampler,
            req.guidance,
            default_steps.max(1),
            default_sampler_effective,
            None,
            caps.supports_guidance,
            pag_active,
            initial_geom,
            req.output_channels,
            hdr,
            frames,
            nested_native_passes,
            limits,
        )
        .map_err(|mut refusal| {
            refusal.detail = format!("{id}: {}", refusal.detail);
            Error::WholeJobWorkRefused(refusal)
        })?;

        // Account for `low_res_start` intra-pass endpoint evaluation on pass 0 when composed,
        // honoring `EstimateSource::boundary_evaluations()` (0 for `PreviousEvaluation`).
        if let Some(lrs) = &req.features.low_res_start {
            let lrs_per_sample = u64::from(lrs.estimate_source.boundary_evaluations());
            if lrs_per_sample > 0 {
                let lrs_endpoints = effective_sample_count
                    .checked_mul(lrs_per_sample)
                    .ok_or_else(|| {
                        Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                            limits,
                            "endpoint_evaluations",
                            limits.max_endpoint_evaluations,
                            format!("{id}: low_res_start endpoint evaluations overflowed"),
                        ))
                    })?;
                let total_endpoints = accounting
                    .endpoint_evaluations
                    .checked_add(lrs_endpoints)
                    .ok_or_else(|| {
                        Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                            limits,
                            "endpoint_evaluations",
                            limits.max_endpoint_evaluations,
                            format!("{id}: low_res_start endpoint evaluations overflowed"),
                        ))
                    })?;
                if total_endpoints > limits.max_endpoint_evaluations {
                    return Err(Error::WholeJobWorkRefused(WholeJobWorkRefusal::exceeded(
                        limits,
                        WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded,
                        "endpoint_evaluations",
                        total_endpoints,
                        limits.max_endpoint_evaluations,
                        format!(
                            "{id}: endpoint evaluations {total_endpoints} (including low_res_start) exceeds cap {}",
                            limits.max_endpoint_evaluations
                        ),
                    )));
                }
                let total_evals = accounting
                    .solver_evaluations
                    .checked_add(lrs_endpoints)
                    .ok_or_else(|| {
                        Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                            limits,
                            "solver_evaluations",
                            limits.max_solver_evaluations,
                            format!("{id}: low_res_start solver evaluations overflowed"),
                        ))
                    })?;
                if total_evals > limits.max_solver_evaluations {
                    return Err(Error::WholeJobWorkRefused(WholeJobWorkRefusal::exceeded(
                        limits,
                        WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded,
                        "solver_evaluations",
                        total_evals,
                        limits.max_solver_evaluations,
                        format!(
                            "{id}: solver evaluations {total_evals} (including low_res_start) exceeds cap {}",
                            limits.max_solver_evaluations
                        ),
                    )));
                }
                accounting.endpoint_evaluations = total_endpoints;
                accounting.solver_evaluations = total_evals;
            }
        }

        // Audio retained output bytes check when audio modality uses chained passes.
        if modality == Modality::Audio {
            let audio_bytes =
                estimate_request_audio_output_bytes(caps, req, limits).map_err(|mut r| {
                    r.detail = format!("{id}: {}", r.detail);
                    Error::WholeJobWorkRefused(r)
                })?;
            let total_retained = effective_sample_count
                .checked_mul(audio_bytes)
                .and_then(|v| v.checked_add(accounting.retained_output_bytes))
                .ok_or_else(|| {
                    Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                        limits,
                        "retained_output_bytes",
                        limits.max_retained_output_bytes,
                        format!("{id}: audio retained output bytes overflowed"),
                    ))
                })?;
            if total_retained > limits.max_retained_output_bytes {
                return Err(Error::WholeJobWorkRefused(WholeJobWorkRefusal::exceeded(
                    limits,
                    WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded,
                    "retained_output_bytes",
                    total_retained,
                    limits.max_retained_output_bytes,
                    format!(
                        "{id}: audio retained output bytes {total_retained} exceeds cap {}",
                        limits.max_retained_output_bytes
                    ),
                )));
            }
            accounting.retained_output_bytes = total_retained;
        }

        return Ok(accounting);
    }

    // Native single-pass or multi-phase (`krea_multiphase`) path.
    // O(1) pass-count & expanded-pass pre-check BEFORE allocating `Vec<PassWorkSpec>`.
    let nested_passes_count = nested_native_passes.len() as u64;
    let (total_passes, _) =
        precheck_pass_counts(effective_sample_count, 1, nested_passes_count, limits).map_err(
            |mut refusal| {
                refusal.detail = format!("{id}: {}", refusal.detail);
                Error::WholeJobWorkRefused(refusal)
            },
        )?;
    let pass_capacity = usize::try_from(total_passes).map_err(|_| {
        Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
            limits,
            "total_passes_per_sample",
            limits.max_total_passes_per_sample,
            format!("{id}: total passes per sample {total_passes} exceeds platform usize"),
        ))
    })?;

    let sampler = req_sampler.unwrap_or(default_sampler_effective);
    let (base_steps, evals_per_step, explicit_step_evals) = if let Some(phases) =
        &req.features.phases
    {
        if phases.is_empty() {
            return Err(Error::Msg(format!(
                "{id}: phases must contain at least one phase"
            )));
        }
        let mut total_phase_steps = 0u64;
        let mut total_phase_evals = 0u64;
        for (phase_idx, phase) in phases.iter().enumerate() {
            let phase_steps = u64::from(phase.steps);
            total_phase_steps = total_phase_steps.checked_add(phase_steps).ok_or_else(|| {
                Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                    limits,
                    "executed_outer_steps",
                    limits.max_executed_outer_steps,
                    format!("{id}: multi-phase step sum overflowed at phase {phase_idx}"),
                ))
            })?;
            let phase_guidance_mult = guidance_method_eval_multiplier(
                caps.supports_guidance,
                phase.guidance.or(req.guidance),
                req.guidance_method.as_deref(),
                pag_active,
                req.image_guidance,
            );
            let phase_evals_per_step = checked_evals_per_step(sampler, phase_guidance_mult, limits)
                .map_err(|mut r| {
                    r.detail = format!("{id}: {}", r.detail);
                    Error::WholeJobWorkRefused(r)
                })?;
            let phase_evals =
                    phase_steps
                        .checked_mul(phase_evals_per_step)
                        .ok_or_else(|| {
                            Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                                limits,
                                "solver_evaluations",
                                limits.max_solver_evaluations,
                                format!(
                                    "{id}: multi-phase evaluations overflowed at phase {phase_idx} ({phase_steps} * {phase_evals_per_step})"
                                ),
                            ))
                        })?;
            total_phase_evals = total_phase_evals.checked_add(phase_evals).ok_or_else(|| {
                Error::WholeJobWorkRefused(WholeJobWorkRefusal::overflow(
                    limits,
                    "solver_evaluations",
                    limits.max_solver_evaluations,
                    format!("{id}: multi-phase evaluation sum overflowed at phase {phase_idx}"),
                ))
            })?;
        }
        (total_phase_steps, 0u64, Some(total_phase_evals))
    } else {
        let base_steps = u64::from(req.steps.unwrap_or(default_steps));
        let guidance_mult = guidance_method_eval_multiplier(
            caps.supports_guidance,
            req.guidance,
            req.guidance_method.as_deref(),
            pag_active,
            req.image_guidance,
        );
        let evals_per_step =
            checked_evals_per_step(sampler, guidance_mult, limits).map_err(|mut r| {
                r.detail = format!("{id}: {}", r.detail);
                Error::WholeJobWorkRefused(r)
            })?;
        (base_steps, evals_per_step, None)
    };

    let lrs_endpoint = req.features.low_res_start.as_ref().map_or(0u64, |lrs| {
        u64::from(lrs.estimate_source.boundary_evaluations())
    });

    let mut passes = Vec::with_capacity(pass_capacity);
    let mut authored =
        PassWorkSpec::authored(base_steps, evals_per_step).with_endpoint_evaluations(lrs_endpoint);
    if let Some(step_evals) = explicit_step_evals {
        authored = authored.with_explicit_step_evaluations(step_evals);
    }
    passes.push(authored);
    passes.extend_from_slice(nested_native_passes);

    let per_sample_final_output_bytes = match modality {
        Modality::Audio => estimate_request_audio_output_bytes(caps, req, limits),
        Modality::Vector => Ok(0),
        Modality::Video => {
            if req.width > 0 && req.height > 0 {
                checked_video_output_bytes(
                    req.width,
                    req.height,
                    frames,
                    req.output_channels,
                    hdr,
                    limits,
                )
            } else {
                Ok(0)
            }
        }
        Modality::Image | Modality::Both => {
            if req.width > 0 && req.height > 0 {
                checked_image_output_bytes(req.width, req.height, req.output_channels, hdr, limits)
            } else {
                Ok(0)
            }
        }
    }
    .map_err(|mut r| {
        r.detail = format!("{id}: {}", r.detail);
        Error::WholeJobWorkRefused(r)
    })?;

    let input = WholeJobWorkInput {
        sample_count: effective_sample_count,
        authored_passes: 1,
        nested_native_passes: nested_passes_count,
        passes,
        job_wide_evaluations: 0,
        job_wide_endpoint_evaluations: 0,
        per_sample_final_output_bytes,
        job_wide_retained_output_bytes: 0,
    };

    validate_whole_job_work(&input, limits).map_err(|mut refusal| {
        refusal.detail = format!("{id}: {}", refusal.detail);
        Error::WholeJobWorkRefused(refusal)
    })
}

fn estimate_request_audio_output_bytes(
    caps: &Capabilities,
    req: &GenerationRequest,
    limits: &WholeJobWorkLimits,
) -> std::result::Result<u64, WholeJobWorkRefusal> {
    let duration_secs = req
        .audio
        .as_ref()
        .and_then(|a| a.target_duration)
        .or(req.duration)
        .or(caps.max_audio_duration_secs)
        .unwrap_or(0.0);
    if duration_secs == 0.0 {
        return Ok(0);
    }
    let sample_rate = caps
        .audio_sample_rates
        .iter()
        .copied()
        .max()
        .unwrap_or(48_000);
    // Stereo f32 PCM upper bound (2 channels × 4 bytes/sample).
    checked_audio_output_bytes(duration_secs, sample_rate, 2, 4, limits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chained_passes::{
        resolve_chained_denoise_plan_with_limits, ChainedDenoisePassDefaults,
        ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
    };
    use crate::generator::{AudioParams, GenerationPhase, HdrRequest};
    use crate::{HdrColorSpace, HdrFrameSink, LowResStartSpec, PagConfig};

    /// Exact M10 witness (`§6.15`):
    /// - `3 sequential samples × 2 passes × (2 steps × 3 evals) = 36` -> `Ok(accounting)`
    /// - `+1` job-wide evaluation (`37`) -> `Err(WholeJobSolverEvaluationsExceeded { actual: Some(37), limit: 36 })`
    /// - `+1` per-sample endpoint evaluation (`39`) -> `Err(WholeJobSolverEvaluationsExceeded { actual: Some(39), limit: 36 })`
    /// - Independent `max_endpoint_evaluations` enforcement
    #[test]
    fn m10_witness_exact_eval_accounting_and_boundaries() {
        let limits = WholeJobWorkLimits {
            max_solver_evaluations: 36,
            ..WholeJobWorkLimits::v1()
        };

        // 3 sequential samples × 2 passes × (2 steps × 3 evals) = 36 -> Ok
        let base_input = WholeJobWorkInput::from_passes(
            3,
            vec![PassWorkSpec::authored(2, 3), PassWorkSpec::authored(2, 3)],
            1024,
        );
        let ok = validate_whole_job_work(&base_input, &limits).expect("exact cap 36 must pass");
        assert_eq!(ok.sample_count, 3);
        assert_eq!(ok.authored_passes, 2);
        assert_eq!(ok.nested_native_passes, 0);
        assert_eq!(ok.total_passes_per_sample, 2);
        assert_eq!(ok.expanded_passes, 6);
        assert_eq!(ok.executed_outer_steps, 12);
        assert_eq!(ok.solver_evaluations, 36);
        assert_eq!(ok.endpoint_evaluations, 0);
        assert_eq!(ok.retained_output_bytes, 3072);

        // +1 job-wide evaluation -> 37 -> refused
        let mut plus_job_wide = base_input.clone();
        plus_job_wide.job_wide_evaluations = 1;
        let err_37 = validate_whole_job_work(&plus_job_wide, &limits)
            .expect_err("37 evals must refuse against cap 36");
        assert_eq!(
            err_37.code,
            WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded
        );
        assert_eq!(err_37.actual, Some(37));
        assert_eq!(err_37.limit, 36);

        // +1 per-sample endpoint evaluation -> 36 + 3*1 = 39 -> refused
        let mut plus_endpoint = base_input;
        plus_endpoint.passes[0].endpoint_evaluations = 1;
        let err_39 = validate_whole_job_work(&plus_endpoint, &limits)
            .expect_err("39 evals (36 + 3*1 endpoint) must refuse against cap 36");
        assert_eq!(
            err_39.code,
            WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded
        );
        assert_eq!(err_39.actual, Some(39));
        assert_eq!(err_39.limit, 36);

        // Independent `max_endpoint_evaluations` check (solver cap raised above 39, endpoint cap = 2).
        let endpoint_limits = WholeJobWorkLimits {
            max_solver_evaluations: 100,
            max_endpoint_evaluations: 2,
            ..WholeJobWorkLimits::v1()
        };
        let err_ep = validate_whole_job_work(&plus_endpoint, &endpoint_limits)
            .expect_err("3 endpoint evals must refuse against endpoint cap 2");
        assert_eq!(
            err_ep.code,
            WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded
        );
        assert_eq!(err_ep.actual, Some(3));
        assert_eq!(err_ep.limit, 2);
    }

    #[test]
    fn retained_output_bytes_enforces_exact_cap_and_intermediate_bytes() {
        let limits = WholeJobWorkLimits {
            max_retained_output_bytes: 10_000,
            ..WholeJobWorkLimits::v1()
        };

        // 2 samples × (4000 final + 1000 intermediate) = 10_000 -> Ok
        let exact = WholeJobWorkInput::from_passes(
            2,
            vec![PassWorkSpec::authored(4, 1).with_retained_intermediate_bytes(1_000)],
            4_000,
        );
        let ok = validate_whole_job_work(&exact, &limits).expect("exact retained byte cap passes");
        assert_eq!(ok.retained_output_bytes, 10_000);

        // +1 job-wide byte -> 10_001 -> refused
        let mut over = exact;
        over.job_wide_retained_output_bytes = 1;
        let err = validate_whole_job_work(&over, &limits)
            .expect_err("limit + 1 retained bytes must refuse");
        assert_eq!(
            err.code,
            WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded
        );
        assert_eq!(err.actual, Some(10_001));
        assert_eq!(err.limit, 10_000);
    }

    #[test]
    fn overflowing_unsigned_products_refuse_without_panic_or_wrapping() {
        let limits = WholeJobWorkLimits::v1();

        // 1. sample_count * total_passes_per_sample overflow
        let overflow_expanded = WholeJobWorkInput {
            sample_count: u64::MAX,
            authored_passes: 2,
            nested_native_passes: 0,
            passes: vec![PassWorkSpec::authored(1, 1), PassWorkSpec::authored(1, 1)],
            ..Default::default()
        };
        let err = validate_whole_job_work(&overflow_expanded, &limits).unwrap_err();
        assert_eq!(err.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);
        assert_eq!(err.actual, None);
        assert_eq!(err.dimension, "expanded_passes");

        // 2. executed_steps * evals_per_step overflow
        let overflow_step_evals =
            WholeJobWorkInput::from_passes(1, vec![PassWorkSpec::authored(u64::MAX / 2, 4)], 0);
        let err = validate_whole_job_work(&overflow_step_evals, &limits).unwrap_err();
        assert_eq!(err.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);
        assert_eq!(err.actual, None);
        assert_eq!(err.dimension, "solver_evaluations");

        // 3. authored + nested_native pass sum overflow
        let overflow_total_passes = WholeJobWorkInput {
            sample_count: 1,
            authored_passes: 1,
            nested_native_passes: u64::MAX,
            passes: Vec::new(),
            ..Default::default()
        };
        let err = validate_whole_job_work(&overflow_total_passes, &limits).unwrap_err();
        assert_eq!(err.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);
        assert_eq!(err.dimension, "total_passes_per_sample");

        // 4. retained_output_bytes multiplication overflow
        let overflow_bytes =
            WholeJobWorkInput::from_passes(2, vec![PassWorkSpec::authored(1, 1)], u64::MAX);
        let err = validate_whole_job_work(&overflow_bytes, &limits).unwrap_err();
        assert_eq!(err.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);
        assert_eq!(err.dimension, "retained_output_bytes");

        // 5. Image / video / audio output byte helpers refuse overflow & non-finite floats
        let err_img =
            checked_image_output_bytes(u32::MAX, u32::MAX, OutputChannels::Rgba, true, &limits)
                .unwrap_err();
        assert_eq!(err_img.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);

        let err_vid = checked_video_output_bytes(
            65_536,
            65_536,
            u32::MAX,
            OutputChannels::Rgba,
            true,
            &limits,
        )
        .unwrap_err();
        assert_eq!(err_vid.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);

        let err_audio_nan =
            checked_audio_output_bytes(f32::NAN, 48_000, 2, 4, &limits).unwrap_err();
        assert_eq!(
            err_audio_nan.code,
            WholeJobWorkIssueCode::WholeJobWorkOverflow
        );
        let err_audio_inf =
            checked_audio_output_bytes(f32::INFINITY, 48_000, 2, 4, &limits).unwrap_err();
        assert_eq!(
            err_audio_inf.code,
            WholeJobWorkIssueCode::WholeJobWorkOverflow
        );
        let err_audio_neg = checked_audio_output_bytes(-1.0, 48_000, 2, 4, &limits).unwrap_err();
        assert_eq!(
            err_audio_neg.code,
            WholeJobWorkIssueCode::WholeJobWorkOverflow
        );
        let err_audio_huge =
            checked_audio_output_bytes(f32::MAX, 48_000, 2, 4, &limits).unwrap_err();
        assert_eq!(
            err_audio_huge.code,
            WholeJobWorkIssueCode::WholeJobWorkOverflow
        );

        // 6. Fresh-schedule tiny denoise refuses BEFORE schedule allocation
        let err_sched = checked_denoise_pass_schedule_steps(10, 1e-30, &limits).unwrap_err();
        assert_eq!(err_sched.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);
    }

    #[test]
    fn nested_native_passes_are_counted_in_all_dimensions() {
        let limits = WholeJobWorkLimits {
            max_authored_passes: 2,
            max_total_passes_per_sample: 3,
            max_expanded_passes: 6,
            max_executed_outer_steps: 40,
            max_solver_evaluations: 100,
            max_endpoint_evaluations: 4,
            max_retained_output_bytes: 20_000,
            ..WholeJobWorkLimits::v1()
        };

        // 2 samples × (2 authored + 1 nested hires_fix) = 6 expanded passes
        // steps: (6 + 4 + 10) * 2 = 40
        // evals: (6*2 + 1 + 4*2 + 1 + 10*2) * 2 = 42 * 2 = 84
        // endpoints: (1 + 1) * 2 = 4
        let input = WholeJobWorkInput::from_passes(
            2,
            vec![
                PassWorkSpec::authored(6, 2).with_endpoint_evaluations(1),
                PassWorkSpec::authored(4, 2)
                    .with_endpoint_evaluations(1)
                    .with_retained_intermediate_bytes(1_000),
                PassWorkSpec::nested_native(10, 2),
            ],
            9_000,
        );
        let acc = validate_whole_job_work(&input, &limits).expect("exact nested budget passes");
        assert_eq!(acc.authored_passes, 2);
        assert_eq!(acc.nested_native_passes, 1);
        assert_eq!(acc.total_passes_per_sample, 3);
        assert_eq!(acc.expanded_passes, 6);
        assert_eq!(acc.executed_outer_steps, 40);
        assert_eq!(acc.solver_evaluations, 84);
        assert_eq!(acc.endpoint_evaluations, 4);
        assert_eq!(acc.retained_output_bytes, 20_000);

        // Adding one more nested native pass breaches max_total_passes_per_sample (4 > 3)
        let mut too_many_nested = input;
        too_many_nested
            .passes
            .push(PassWorkSpec::nested_native(1, 1));
        too_many_nested.nested_native_passes += 1;
        let err = validate_whole_job_work(&too_many_nested, &limits).unwrap_err();
        assert_eq!(err.code, WholeJobWorkIssueCode::WholeJobTotalPassesExceeded);
        assert_eq!(err.actual, Some(4));
        assert_eq!(err.limit, 3);
    }

    #[test]
    fn pre_allocation_refuses_huge_requests_before_building_any_schedules() {
        let limits = WholeJobWorkLimits::v1();
        let defaults = ChainedDenoisePassDefaults::new(20, "euler", "normal")
            .with_geometry(1024, 1024)
            .with_guidance(5.0);

        // 1. steps = u32::MAX refuses with zero schedule builder invocations
        let mut schedule_calls = 0usize;
        let huge_steps =
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(u32::MAX, 1.0)]);
        let err = resolve_chained_denoise_plan_with_limits(
            "test",
            &huge_steps,
            42,
            0,
            1,
            None,
            None,
            None,
            None,
            &defaults,
            &limits,
            |_, _, _| {
                schedule_calls += 1;
                Ok(vec![1.0, 0.0])
            },
        )
        .unwrap_err();
        assert_eq!(
            schedule_calls, 0,
            "schedule builder must NEVER be called when steps exceed whole-job cap"
        );
        assert_eq!(
            err.whole_job_work_refusal().unwrap().code,
            WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded
        );

        // 2. count = u32::MAX refuses with zero schedule builder invocations
        let normal_spec =
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(10, 1.0)]);
        let err = resolve_chained_denoise_plan_with_limits(
            "test",
            &normal_spec,
            42,
            0,
            u32::MAX,
            None,
            None,
            None,
            None,
            &defaults,
            &limits,
            |_, _, _| {
                schedule_calls += 1;
                Ok(vec![1.0, 0.0])
            },
        )
        .unwrap_err();
        assert_eq!(schedule_calls, 0);
        assert_eq!(
            err.whole_job_work_refusal().unwrap().code,
            WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded
        );

        // 3. passes.len() > max_authored_passes refuses in O(1) with zero schedule calls
        let too_many_passes = ChainedDenoisePassesSpec::new(
            (0..=limits.max_authored_passes)
                .map(|_| ChainedDenoisePassEntry::new(4, 1.0))
                .collect(),
        );
        let err = resolve_chained_denoise_plan_with_limits(
            "test",
            &too_many_passes,
            42,
            0,
            1,
            None,
            None,
            None,
            None,
            &defaults,
            &limits,
            |_, _, _| {
                schedule_calls += 1;
                Ok(vec![1.0, 0.0])
            },
        )
        .unwrap_err();
        assert_eq!(schedule_calls, 0);
        assert_eq!(
            err.whole_job_work_refusal().unwrap().code,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded
        );

        // 4. Pathological tiny denoise = 1e-30 refuses BEFORE build_full_schedule allocates
        let tiny_denoise =
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(10, 1e-30)]);
        let err = resolve_chained_denoise_plan_with_limits(
            "test",
            &tiny_denoise,
            42,
            0,
            1,
            None,
            None,
            None,
            None,
            &defaults,
            &limits,
            |_, _, _| {
                schedule_calls += 1;
                Ok(vec![1.0, 0.0])
            },
        )
        .unwrap_err();
        assert_eq!(schedule_calls, 0);
        assert_eq!(
            err.whole_job_work_refusal().unwrap().code,
            WholeJobWorkIssueCode::WholeJobWorkOverflow
        );
    }

    /// Native preservation suite (`SW-7046` AC1): every representative maximum-spec shipping
    /// native job across image, hires.fix, low_res_start, krea_multiphase, video (Wan, LTX, H3),
    /// and audio (ACE-Step, Stable Audio 3, MOSS-SFX, MOSS-TTS) is accepted by
    /// `WholeJobWorkLimits::v1()`.
    #[test]
    fn v1_limits_preserve_all_shipping_native_cohorts() {
        let limits = WholeJobWorkLimits::v1();

        let base_caps = |supports_guidance: bool| Capabilities {
            max_count: 64,
            max_size: 4096,
            supports_guidance,
            samplers: vec!["euler", "heun", "dpmpp_2m", "rk4", "pingpong"],
            ..Capabilities::default()
        };

        // 1. Max shipping image: flux3_klein / krea_2 (8 × 4096×4096 RGBA HDR f32, 52 steps, CFG)
        let mut flux3_hdr = GenerationRequest {
            width: 4096,
            height: 4096,
            count: 8,
            steps: Some(52),
            guidance: Some(4.5),
            output_channels: OutputChannels::Rgba,
            hdr: Some(HdrRequest::new(
                HdrColorSpace::SrgbLinear,
                HdrFrameSink::default(),
            )),
            ..GenerationRequest::default()
        };
        let acc = validate_request_whole_job_work(
            "flux3_klein",
            &base_caps(true),
            &flux3_hdr,
            Modality::Image,
            50,
            "euler",
            &[],
            &limits,
        )
        .expect("flux3_klein max HDR batch must pass v1");
        assert_eq!(acc.retained_output_bytes, 8 * 4096 * 4096 * 4 * 4);

        // 2. Kolors worst-case: 8 samples × 1100 steps × Heun (2) × PAG (3) = 52_800 evals
        let mut kolors_req = GenerationRequest {
            width: 2048,
            height: 2048,
            count: 8,
            steps: Some(1100),
            guidance: Some(7.5),
            sampler: Some("heun".into()),
            ..GenerationRequest::default()
        };
        kolors_req.features.pag = Some(PagConfig {
            scale: 3.0,
            ..Default::default()
        });
        let acc = validate_request_whole_job_work(
            "kolors",
            &base_caps(true),
            &kolors_req,
            Modality::Image,
            50,
            "heun",
            &[],
            &limits,
        )
        .expect("kolors max 1100 steps Heun+PAG × 8 must pass v1");
        assert_eq!(acc.executed_outer_steps, 8_800);
        assert_eq!(acc.solver_evaluations, 52_800);

        // 3. MOSS-Image max count=64 batch
        let moss_req = GenerationRequest {
            width: 1024,
            height: 1024,
            count: 64,
            steps: Some(50),
            guidance: Some(5.0),
            ..GenerationRequest::default()
        };
        validate_request_whole_job_work(
            "moss_image_base",
            &base_caps(true),
            &moss_req,
            Modality::Image,
            50,
            "euler",
            &[],
            &limits,
        )
        .expect("moss_image count=64 must pass v1");

        // 4. Image + low_res_start + hires_fix nested pass (8 samples)
        flux3_hdr.width = 2048;
        flux3_hdr.height = 2048;
        flux3_hdr.hdr = None;
        flux3_hdr.output_channels = OutputChannels::Rgb;
        flux3_hdr.features.low_res_start = Some(LowResStartSpec::new(4, Some(0.5)));
        let hires_nested = [PassWorkSpec::nested_native(20, 2).with_endpoint_evaluations(1)];
        validate_request_whole_job_work(
            "sdxl_hires_lrs",
            &base_caps(true),
            &flux3_hdr,
            Modality::Image,
            30,
            "dpmpp_2m",
            &hires_nested,
            &limits,
        )
        .expect("image + low_res_start + hires_fix must pass v1");

        // 5. krea_multiphase (3 phases totaling 52 steps × 8 samples)
        let mut krea_req = GenerationRequest {
            width: 2048,
            height: 2048,
            count: 8,
            ..GenerationRequest::default()
        };
        krea_req.features.phases = Some(vec![
            GenerationPhase {
                steps: 20,
                guidance: Some(5.0),
                adapters: Vec::new(),
            },
            GenerationPhase {
                steps: 20,
                guidance: Some(3.5),
                adapters: Vec::new(),
            },
            GenerationPhase {
                steps: 12,
                guidance: Some(1.0),
                adapters: Vec::new(),
            },
        ]);
        validate_request_whole_job_work(
            "krea_2_raw",
            &base_caps(true),
            &krea_req,
            Modality::Image,
            52,
            "euler",
            &[],
            &limits,
        )
        .expect("krea_multiphase must pass v1");

        // 6. Wan 2.2 video (1280×720, 121 frames, 50 steps, 2 expert stages)
        let wan_req = GenerationRequest {
            width: 1280,
            height: 720,
            count: 1,
            steps: Some(50),
            guidance: Some(5.0),
            frames: Some(121),
            ..GenerationRequest::default()
        };
        validate_request_whole_job_work(
            "wan2_2_t2v_14b",
            &base_caps(true),
            &wan_req,
            Modality::Video,
            40,
            "uni_pc",
            &[PassWorkSpec::nested_native(20, 2)],
            &limits,
        )
        .expect("wan2_2 video must pass v1");

        // 7. LTX 2.5 video (1280×768, 1025 frames, 30 base + 3 nested upsample stages)
        let ltx_req = GenerationRequest {
            width: 1280,
            height: 768,
            count: 1,
            steps: Some(30),
            guidance: Some(3.5),
            frames: Some(1025),
            ..GenerationRequest::default()
        };
        let ltx_nested = [
            PassWorkSpec::nested_native(8, 2).with_endpoint_evaluations(1),
            PassWorkSpec::nested_native(8, 2).with_endpoint_evaluations(1),
            PassWorkSpec::nested_native(8, 2).with_endpoint_evaluations(1),
        ];
        validate_request_whole_job_work(
            "ltx_2_5",
            &base_caps(true),
            &ltx_req,
            Modality::Video,
            30,
            "euler",
            &ltx_nested,
            &limits,
        )
        .expect("ltx_2_5 max 1025 frames + spatial/temporal upsample must pass v1");

        // 8. MiniMax-H3 video (2016×1152, 481 frames, 200 steps, CFG)
        let h3_req = GenerationRequest {
            width: 2016,
            height: 1152,
            count: 1,
            steps: Some(200),
            guidance: Some(5.0),
            frames: Some(481),
            ..GenerationRequest::default()
        };
        validate_request_whole_job_work(
            "minimax_h3",
            &base_caps(true),
            &h3_req,
            Modality::Video,
            50,
            "euler",
            &[],
            &limits,
        )
        .expect("minimax_h3 max 481f 2016x1152 @ 200 steps must pass v1");

        // 9. ACE-Step v1.5 turbo audio (600s @ 48kHz, 200 steps)
        let mut audio_caps = base_caps(true);
        audio_caps.max_count = 1;
        audio_caps.max_size = 0;
        audio_caps.max_audio_duration_secs = Some(600.0);
        audio_caps.audio_sample_rates = vec![48_000];
        let acestep_req = GenerationRequest {
            width: 0,
            height: 0,
            count: 1,
            steps: Some(200),
            guidance: Some(7.0),
            audio: Some(AudioParams {
                target_duration: Some(600.0),
                ..AudioParams::default()
            }),
            ..GenerationRequest::default()
        };
        validate_request_whole_job_work(
            "acestep_v15_turbo",
            &audio_caps,
            &acestep_req,
            Modality::Audio,
            8,
            "euler",
            &[],
            &limits,
        )
        .expect("acestep_v15_turbo 600s must pass v1");

        // 10. Stable Audio 3 medium base (380s @ 44.1kHz, 500 steps, rk4 (4 stages) + CFG (2))
        let mut sa3_caps = audio_caps;
        sa3_caps.max_audio_duration_secs = Some(380.0);
        sa3_caps.audio_sample_rates = vec![44_100];
        let sa3_req = GenerationRequest {
            width: 0,
            height: 0,
            count: 1,
            steps: Some(500),
            guidance: Some(7.0),
            sampler: Some("rk4".into()),
            audio: Some(AudioParams {
                target_duration: Some(380.0),
                ..AudioParams::default()
            }),
            ..GenerationRequest::default()
        };
        let acc = validate_request_whole_job_work(
            "stable_audio_3_medium_base",
            &sa3_caps,
            &sa3_req,
            Modality::Audio,
            50,
            "rk4",
            &[],
            &limits,
        )
        .expect("stable_audio_3 500 steps rk4 + CFG must pass v1");
        assert_eq!(acc.solver_evaluations, 4_000);
    }

    #[test]
    fn solver_and_guidance_eval_helpers_cover_curated_and_shipping_variants() {
        assert_eq!(solver_stages_per_step("euler"), 1);
        assert_eq!(solver_stages_per_step("dpmpp_2m"), 1);
        assert_eq!(solver_stages_per_step("uni_pc"), 1);
        assert_eq!(solver_stages_per_step("pingpong"), 1);
        assert_eq!(solver_stages_per_step("heun"), 2);
        assert_eq!(solver_stages_per_step("dpmpp_sde"), 2);
        assert_eq!(solver_stages_per_step("dpmpp_2s"), 2);
        assert_eq!(solver_stages_per_step("rk4"), 4);

        assert_eq!(guidance_eval_multiplier(false, Some(7.5), None, true), 1);
        assert_eq!(guidance_eval_multiplier(true, Some(1.0), None, false), 1);
        assert_eq!(guidance_eval_multiplier(true, Some(5.0), None, false), 2);
        assert_eq!(
            guidance_eval_multiplier(true, Some(0.6), Some(GuidanceOperator::CfgPp), false),
            2
        );
        assert_eq!(
            guidance_eval_multiplier(true, Some(5.0), Some(GuidanceOperator::Pag), false),
            3
        );
        assert_eq!(guidance_eval_multiplier(true, Some(1.0), None, true), 2);
    }

    #[test]
    fn issue_codes_and_limits_serde_roundtrip_and_deny_unknown_fields() {
        let codes = [
            (
                WholeJobWorkIssueCode::WholeJobWorkOverflow,
                "whole_job_work_overflow",
            ),
            (
                WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
                "whole_job_authored_passes_exceeded",
            ),
            (
                WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
                "whole_job_total_passes_exceeded",
            ),
            (
                WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded,
                "whole_job_expanded_passes_exceeded",
            ),
            (
                WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded,
                "whole_job_executed_steps_exceeded",
            ),
            (
                WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded,
                "whole_job_solver_evaluations_exceeded",
            ),
            (
                WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded,
                "whole_job_endpoint_evaluations_exceeded",
            ),
            (
                WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded,
                "whole_job_retained_output_bytes_exceeded",
            ),
        ];
        for (code, wire) in codes {
            assert_eq!(code.as_str(), wire);
            let serialized = serde_json::to_string(&code).unwrap();
            assert_eq!(serialized, format!("\"{wire}\""));
            let parsed: WholeJobWorkIssueCode = serde_json::from_str(&serialized).unwrap();
            assert_eq!(parsed, code);
        }

        let v1 = WholeJobWorkLimits::v1();
        let json = serde_json::to_string(&v1).unwrap();
        let reparsed: WholeJobWorkLimits = serde_json::from_str(&json).unwrap();
        assert_eq!(reparsed, v1);

        let unknown_field = format!("{},\"extra\":1}}", &json[..json.len() - 1]);
        assert!(serde_json::from_str::<WholeJobWorkLimits>(&unknown_field).is_err());

        let bad_version = WholeJobWorkLimits { version: 99, ..v1 };
        assert!(matches!(
            bad_version.validate_version(),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn sample_count_zero_and_underdeclared_authored_passes_are_refused() {
        let limits = WholeJobWorkLimits::v1();

        // Default WholeJobWorkInput has sample_count == 1 and validates cleanly.
        let default_input = WholeJobWorkInput::default();
        assert_eq!(default_input.sample_count, 1);
        let ok = validate_whole_job_work(&default_input, &limits)
            .expect("WholeJobWorkInput::default() must be valid");
        assert_eq!(ok.sample_count, 1);

        // Explicit sample_count == 0 must be refused (never silently zero per-sample caps).
        let zero_samples = WholeJobWorkInput {
            sample_count: 0,
            authored_passes: 1,
            passes: vec![PassWorkSpec::authored(1_000_000, 100)],
            per_sample_final_output_bytes: 100 * 1024 * 1024 * 1024,
            ..WholeJobWorkInput::default()
        };
        let err = validate_whole_job_work(&zero_samples, &limits)
            .expect_err("sample_count == 0 must refuse");
        assert_eq!(err.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);
        assert_eq!(err.dimension, "sample_count");

        // authored_passes: 0 with 20 PassWorkSpec::authored entries cannot bypass max_authored_passes (16).
        let underdeclared = WholeJobWorkInput {
            sample_count: 1,
            authored_passes: 0,
            nested_native_passes: 0,
            passes: vec![PassWorkSpec::authored(1, 1); 20],
            ..WholeJobWorkInput::default()
        };
        let err = validate_whole_job_work(&underdeclared, &limits)
            .expect_err("20 authored PassWorkSpec entries must exceed max_authored_passes=16");
        assert_eq!(
            err.code,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded
        );
        assert_eq!(err.actual, Some(20));
        assert_eq!(err.limit, 16);

        // Under-declared authored_passes: 0 with 3 legal authored entries reports accurate accounting.
        let legal_underdeclared = WholeJobWorkInput {
            sample_count: 1,
            authored_passes: 0,
            nested_native_passes: 0,
            passes: vec![PassWorkSpec::authored(2, 1); 3],
            ..WholeJobWorkInput::default()
        };
        let acc = validate_whole_job_work(&legal_underdeclared, &limits).unwrap();
        assert_eq!(acc.authored_passes, 3);
        assert_eq!(acc.nested_native_passes, 0);
        assert_eq!(acc.total_passes_per_sample, 3);
    }

    #[test]
    fn non_chained_oversized_nested_native_passes_refuses_before_allocation() {
        let caps = Capabilities {
            max_count: 8,
            max_size: 2048,
            supports_guidance: true,
            samplers: vec!["euler"],
            ..Capabilities::default()
        };
        let req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            steps: Some(4),
            ..GenerationRequest::default()
        };
        let limits = WholeJobWorkLimits {
            max_total_passes_per_sample: 4,
            ..WholeJobWorkLimits::v1()
        };
        // 1 authored + 4 nested = 5 > max_total_passes_per_sample (4)
        let nested = vec![PassWorkSpec::nested_native(2, 1); 4];
        let err = validate_request_whole_job_work(
            "test",
            &caps,
            &req,
            Modality::Image,
            4,
            "euler",
            &nested,
            &limits,
        )
        .unwrap_err();
        let refusal = err.whole_job_work_refusal().unwrap();
        assert_eq!(
            refusal.code,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded
        );
        assert_eq!(refusal.actual, Some(5));
        assert_eq!(refusal.limit, 4);
    }

    #[test]
    fn accounting_accuracy_prompt_batch_pag_temporal_estimate_source_and_phases() {
        use crate::feature::EstimateSource;
        use crate::moss_image::MossImageOptions;
        use crate::MossImageExtension;

        let limits = WholeJobWorkLimits::v1();
        let caps = Capabilities {
            max_count: 64,
            max_size: 4096,
            supports_guidance: true,
            supports_phases: true,
            supports_prompt_batch: true,
            samplers: vec!["euler"],
            ..Capabilities::default()
        };

        // (a) prompt_batch multiplies passes, steps, evals, and retained output bytes.
        let batch_req = GenerationRequest {
            prompt_batch: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            width: 512,
            height: 512,
            count: 2,
            steps: Some(10),
            guidance: Some(5.0),
            ..GenerationRequest::default()
        };
        let acc = validate_request_whole_job_work(
            "moss",
            &caps,
            &batch_req,
            Modality::Image,
            10,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc.sample_count, 8);
        assert_eq!(acc.expanded_passes, 8);
        assert_eq!(acc.executed_outer_steps, 80);
        assert_eq!(acc.solver_evaluations, 160);
        assert_eq!(acc.retained_output_bytes, 8 * 512 * 512 * 3);

        // Overflow in checked_effective_sample_count refuses with WholeJobWorkOverflow.
        let ovf = checked_effective_sample_count(u64::MAX, 2, &limits).unwrap_err();
        assert_eq!(ovf.code, WholeJobWorkIssueCode::WholeJobWorkOverflow);

        // (b) pag_active counts MOSS-Image PAG at 3x and does NOT overcount PagConfig { scale: 0.0 }.
        let mut moss_pag_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            steps: Some(10),
            guidance: Some(5.0),
            ..GenerationRequest::default()
        };
        moss_pag_req.extensions.moss_image = Some(MossImageExtension {
            options: Some(MossImageOptions {
                pag: Some(PagConfig {
                    scale: 3.0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        });
        let acc_moss_pag = validate_request_whole_job_work(
            "moss",
            &caps,
            &moss_pag_req,
            Modality::Image,
            10,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc_moss_pag.solver_evaluations, 30);

        let mut zero_pag_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            steps: Some(10),
            guidance: Some(5.0),
            ..GenerationRequest::default()
        };
        zero_pag_req.features.pag = Some(PagConfig {
            scale: 0.0,
            ..Default::default()
        });
        let acc_zero_pag = validate_request_whole_job_work(
            "moss",
            &caps,
            &zero_pag_req,
            Modality::Image,
            10,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(
            acc_zero_pag.solver_evaluations, 20,
            "PagConfig with scale=0.0 must not be overcounted as 3x"
        );

        // (c) LatentResample.temporal_factor multiplies video frames across passes and refuses overflow.
        let mut temporal_pass1 = ChainedDenoisePassEntry::new(4, 0.5);
        temporal_pass1.transition = Some(ChainedDenoiseTransitionMode::LatentResample {
            spatial_factor: (1, 1),
            temporal_factor: 2,
        });
        let mut temporal_pass2 = ChainedDenoisePassEntry::new(4, 0.5);
        temporal_pass2.transition = Some(ChainedDenoiseTransitionMode::LatentResample {
            spatial_factor: (1, 1),
            temporal_factor: 3,
        });
        let mut video_temporal_req = GenerationRequest {
            width: 64,
            height: 64,
            frames: Some(10),
            count: 1,
            guidance: Some(1.0),
            ..GenerationRequest::default()
        };
        video_temporal_req.features.chained_denoise_passes =
            Some(ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(4, 1.0),
                temporal_pass1,
                temporal_pass2,
            ]));
        let acc_temporal = validate_request_whole_job_work(
            "vid",
            &caps,
            &video_temporal_req,
            Modality::Video,
            4,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        // 10 * 2 * 3 = 60 frames × 64×64×3 bytes
        assert_eq!(acc_temporal.retained_output_bytes, 60 * 64 * 64 * 3);

        // Overflowing temporal_factor chain refuses with WholeJobWorkOverflow.
        let mut ovf_passes = vec![ChainedDenoisePassEntry::new(1, 1.0)];
        for _ in 0..5 {
            let mut p = ChainedDenoisePassEntry::new(1, 0.5);
            p.transition = Some(ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor: (1, 1),
                temporal_factor: u16::MAX,
            });
            ovf_passes.push(p);
        }
        let mut ovf_temporal_req = GenerationRequest {
            width: 64,
            height: 64,
            frames: Some(100),
            count: 1,
            guidance: Some(1.0),
            ..GenerationRequest::default()
        };
        ovf_temporal_req.features.chained_denoise_passes =
            Some(ChainedDenoisePassesSpec::new(ovf_passes));
        let err_ovf = validate_request_whole_job_work(
            "vid",
            &caps,
            &ovf_temporal_req,
            Modality::Video,
            1,
            "euler",
            &[],
            &limits,
        )
        .unwrap_err();
        assert_eq!(
            err_ovf.whole_job_work_refusal().unwrap().code,
            WholeJobWorkIssueCode::WholeJobWorkOverflow
        );

        // (d) EstimateSource::PreviousEvaluation charges 0 endpoint evals for chained transitions
        //     and low_res_start, whereas EndpointEvaluation charges 1 each.
        let mut prev_pass1 = ChainedDenoisePassEntry::new(4, 0.5);
        prev_pass1.transition = Some(ChainedDenoiseTransitionMode::Renoise);
        prev_pass1.estimate_source = Some(EstimateSource::PreviousEvaluation);
        let mut prev_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 2,
            guidance: Some(1.0),
            ..GenerationRequest::default()
        };
        prev_req.features.chained_denoise_passes = Some(ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            prev_pass1,
        ]));
        prev_req.features.low_res_start = Some(
            LowResStartSpec::new(2, Some(0.5))
                .with_estimate_source(EstimateSource::PreviousEvaluation),
        );
        let acc_prev = validate_request_whole_job_work(
            "test",
            &caps,
            &prev_req,
            Modality::Image,
            4,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc_prev.endpoint_evaluations, 0);
        assert_eq!(acc_prev.solver_evaluations, 2 * (4 + 4));

        // Same request with EndpointEvaluation charges 2 endpoint evals/sample (lrs + chained boundary).
        let mut ep_req = prev_req.clone();
        ep_req
            .features
            .chained_denoise_passes
            .as_mut()
            .unwrap()
            .passes[1]
            .estimate_source = Some(EstimateSource::EndpointEvaluation);
        ep_req.features.low_res_start = Some(
            LowResStartSpec::new(2, Some(0.5))
                .with_estimate_source(EstimateSource::EndpointEvaluation),
        );
        let acc_ep = validate_request_whole_job_work(
            "test",
            &caps,
            &ep_req,
            Modality::Image,
            4,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc_ep.endpoint_evaluations, 4);
        assert_eq!(acc_ep.solver_evaluations, 2 * (4 + 4) + 4);

        // Non-chained low_res_start with PreviousEvaluation also charges 0 endpoints.
        let mut non_chained_prev_lrs = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            steps: Some(8),
            guidance: Some(1.0),
            ..GenerationRequest::default()
        };
        non_chained_prev_lrs.features.low_res_start = Some(
            LowResStartSpec::new(2, Some(0.5))
                .with_estimate_source(EstimateSource::PreviousEvaluation),
        );
        let acc_nc_prev = validate_request_whole_job_work(
            "test",
            &caps,
            &non_chained_prev_lrs,
            Modality::Image,
            8,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc_nc_prev.endpoint_evaluations, 0);
        assert_eq!(acc_nc_prev.solver_evaluations, 8);

        // (e) Multi-phase `phases`: exact per-phase evals (no max-with-default-2 overcount), and
        //     empty `Some(vec![])` refuses cleanly consistent with `capabilities.rs`.
        let mut all_cfg_off_phases = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            guidance: None, // request default would imply CFG=2x if phases weren't inspected individually
            ..GenerationRequest::default()
        };
        all_cfg_off_phases.features.phases = Some(vec![
            GenerationPhase {
                steps: 10,
                guidance: Some(1.0),
                adapters: Vec::new(),
            },
            GenerationPhase {
                steps: 15,
                guidance: Some(1.0),
                adapters: Vec::new(),
            },
        ]);
        let acc_off = validate_request_whole_job_work(
            "krea",
            &caps,
            &all_cfg_off_phases,
            Modality::Image,
            25,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc_off.executed_outer_steps, 25);
        assert_eq!(
            acc_off.solver_evaluations, 25,
            "all phases with guidance=1.0 must charge 1x, not default 2x"
        );

        let mut mixed_phases = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            guidance: None,
            ..GenerationRequest::default()
        };
        mixed_phases.features.phases = Some(vec![
            GenerationPhase {
                steps: 20,
                guidance: Some(5.0), // 20 * 2 = 40
                adapters: Vec::new(),
            },
            GenerationPhase {
                steps: 12,
                guidance: Some(1.0), // 12 * 1 = 12
                adapters: Vec::new(),
            },
        ]);
        let acc_mixed = validate_request_whole_job_work(
            "krea",
            &caps,
            &mixed_phases,
            Modality::Image,
            32,
            "euler",
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(acc_mixed.executed_outer_steps, 32);
        assert_eq!(acc_mixed.solver_evaluations, 52);

        let mut empty_phases = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            ..GenerationRequest::default()
        };
        empty_phases.features.phases = Some(Vec::new());
        let err_empty = validate_request_whole_job_work(
            "krea",
            &caps,
            &empty_phases,
            Modality::Image,
            10,
            "euler",
            &[],
            &limits,
        )
        .unwrap_err();
        assert!(matches!(err_empty, Error::Msg(_)), "{err_empty:?}");
        assert!(
            err_empty.to_string().contains("at least one phase"),
            "{err_empty}"
        );
    }
}
