//! Versioned user-configurable chained denoise passes compiled into the shared pass runner
//! (`SW-7045` / `ENG-16`: `FEAT-2`, `PIPE-2..4`, `HOOK-1..5`, `OPT-6`, `ADM-3`, `DEC-3`, `DEC-4`,
//! `DEC-19`).
//!
//! # Architecture & `sc-20414` Compatibility Disposition (`DEC-4`)
//!
//! This module replaces the abandoned `feature/sc-20414` ad-hoc executor (`execute_denoise_plan`)
//! and hand-written `advanced.denoisePasses` JSON parser with a versioned, tensor-free Shared
//! Generation Architecture (SGA) contract that compiles user-authored pass chains through
//! [`crate::ChainedDenoisePassesFeature`] into [`ComposedRenderPlan`] and [`SliceSpec`] sequences
//! driven by [`run_driver_slices`] / [`FamilyDriver`].
//!
//! Every legacy `sc-20414` symbol, field, and invariant receives an explicit, machine-readable
//! disposition in [`SC20414_COMPATIBILITY_DISPOSITION`]:
//! - **Reused semantics**: ComfyUI fresh-per-pass schedule math ([`denoise_pass_schedule_steps`],
//!   [`terminal_pass_segment`], `denoise ∈ (0.0, 1.0]`, `steps ≥ 1`), domain-separated deterministic
//!   salts ([`DENOISE_PASS_SEED_SALT`], [`DENOISE_PASS_RENOISE_SALT`]), decimal-stringified `u64`
//!   seeds in persisted plans (`OPT-6`), and mutual exclusion with `phases` (`krea_multiphase`).
//! - **Mapped to versioned fields**: `steps`, `sampler`, `scheduler`, `denoise`, `guidance`, and
//!   `adapters` (empty = keep load-time stack; non-empty = per-pass weight overrides) live on
//!   [`ChainedDenoisePassEntry`] inside versioned [`ChainedDenoisePassesSpec`] (`version == 1`).
//! - **Superseded by SGA contracts**: user-visible progress uses monotone job-wide **outer steps**
//!   (`DEC-19`) rather than model evaluations; pass boundaries carry explicit typed
//!   [`ChainedDenoiseTransitionMode`] + [`BoundaryState`] guards (refusing noisy `XSigma` entry
//!   into re-noise to prevent double-noising); solver-history rules are explicit
//!   ([`ChainedDenoiseHistoryPolicy`]); applicability is computed structurally from
//!   [`crate::FeatureRouteStructure`] (`HOOK-4`); whole-job checked work/byte caps live in
//!   [`crate::WholeJobWorkLimits::v1`] (`§6.15`, `SW-7046`) rather than an unversioned
//!   `MAX_DENOISE_PASSES` constant.
//! - **Declined legacy surfaces**: the old `execute_denoise_plan` / `DenoisePassHost` loop and
//!   hand-written `advanced.denoisePasses` JSON parser are intentionally NOT imported.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::driver::{
    run_driver_slices, DriverHistoryPolicy, DriverRunState, FamilyDriver, SliceSpec,
    SliceTransition, StepHooks,
};
use crate::feature::{BoundaryState, ComposedPassPlan, ComposedRenderPlan, EstimateSource};
use crate::guidance::GuidanceOperator;
use crate::multistream::{
    ResolvedSchedule, ScheduleSource, ScheduleSourceKind, StreamBoundarySemantics,
    StreamBundleSpec, StreamId, StreamTransition, StreamTransitionKind, TransitionBoundaryGuard,
};
use crate::sampling::{LatentOps, ModelSampling, PredictionType};
use crate::{CancelFlag, Error, PhaseAdapter, Progress, RenderRun, Result};

// =================================================================================================
// Constants & Domain-Separated Salts (DEC-4: preserved from sc-20414)
// =================================================================================================

/// Canonical feature identifier for user-configurable chained denoise passes (`FEAT-2`, `HOOK-2`).
pub const CHAINED_DENOISE_PASSES_FEATURE_ID: &str = "chained_denoise_passes";

/// Current version of [`ChainedDenoisePassesSpec`] and [`ResolvedChainedDenoisePlan`] (`OPT-6`).
///
/// Unknown versions (`0`, `>= 2`) are refused with a typed [`Error::Unsupported`] rather than
/// silently reinterpreting seed derivation, schedule math, or transition semantics.
pub const CHAINED_DENOISE_PASSES_SCHEMA_VERSION: u32 = 1;

/// Default `denoise` fraction when an authored pass omits `denoise`: full trajectory (`1.0`).
pub const DEFAULT_PASS_DENOISE: f32 = 1.0;

/// Golden-ratio 64-bit domain-separation salt (`⌊2⁶⁴ / φ⌋`) preserved verbatim from `sc-20414`
/// (`DEC-4`) for deriving pass seeds away from adjacent passes.
pub const DENOISE_PASS_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// SHA-256 IV fractional-`√2` 64-bit salt preserved verbatim from `sc-20414` (`DEC-4`) for
/// separating between-pass re-noise draws from stochastic solver per-step draws.
pub const DENOISE_PASS_RENOISE_SALT: u64 = 0x6A09_E667_F3BC_C908;

/// SHA-256 IV fractional-`√3` 64-bit salt for separating multi-sample (`sample_index > 0`)
/// pass-seed coordinates without altering `sample_index == 0` bit-exact `sc-20414` identity.
pub const DENOISE_PASS_SAMPLE_SALT: u64 = 0xBB67_AE85_84CA_A73B;

/// Version identifier of the recorded `sc-20414` compatibility disposition table (`DEC-4`).
pub const SC20414_DISPOSITION_VERSION: u32 = 1;

// =================================================================================================
// Explicit `sc-20414` Compatibility Disposition (`DEC-4`)
// =================================================================================================

/// Classification of how each legacy `sc-20414` symbol or rule maps onto SGA (`DEC-4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sc20414DispositionKind {
    /// Mathematical rule or constant reused directly with preserved semantics.
    ReusedSemantics,
    /// Legacy request field mapped onto a typed field of versioned [`ChainedDenoisePassesSpec`].
    MappedToVersionedField,
    /// Legacy mechanism superseded by a broader SGA runner/feature/validation contract.
    SupersededByRunnerContract,
    /// Legacy executor or hand-written wire contract explicitly declined and NOT imported.
    DeclinedLegacySurface,
}

/// One auditable row in [`SC20414_COMPATIBILITY_DISPOSITION`] (`DEC-4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Sc20414DispositionEntry {
    /// Legacy symbol, constant, field, or invariant name from `feature/sc-20414`.
    pub legacy_symbol: &'static str,
    /// Source file/surface in `feature/sc-20414` (`34222b1de`).
    pub legacy_surface: &'static str,
    /// Disposition outcome under `DEC-4`.
    pub disposition: Sc20414DispositionKind,
    /// Target SGA type, function, or contract owning the replacement behavior.
    pub sga_target: &'static str,
    /// Concise rationale for the disposition.
    pub rationale: &'static str,
}

/// Complete, testable `sc-20414` compatibility disposition table (`DEC-4`, `FEAT-2`).
///
/// Every legacy control, constant, schedule rule, seed salt, and runtime surface from
/// `origin/feature/sc-20414-advanced-multi-pass-sampling` (`34222b1de`) is explicitly accounted
/// for here so no silent drift or accidental legacy import can occur.
pub const SC20414_COMPATIBILITY_DISPOSITION: &[Sc20414DispositionEntry] = &[
    Sc20414DispositionEntry {
        legacy_symbol: "DENOISE_PASS_SEED_SALT",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "gen_core::chained_passes::DENOISE_PASS_SEED_SALT",
        rationale: "Preserves 0x9E37_79B9_7F4A_7C15 splitmix64 pass-seed domain separation; pass 0 sample 0 keeps base_seed unchanged.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DENOISE_PASS_RENOISE_SALT",
        legacy_surface: "gen-core/src/sampling/pass_executor.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "gen_core::chained_passes::DENOISE_PASS_RENOISE_SALT",
        rationale: "Preserves 0x6A09_E667_F3BC_C908 dedicated boundary re-noise seed domain, isolated from solver per-step draws.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "denoise_pass_schedule_steps",
        legacy_surface: "gen-core/src/sampling/pass_executor.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "gen_core::chained_passes::denoise_pass_schedule_steps",
        rationale: "Preserves ComfyUI KSampler fresh-per-pass expansion in f32: denoise > 0.9999 => steps, else floor(steps / denoise).max(steps).",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "terminal_pass_segment",
        legacy_surface: "gen-core/src/sampling/pass_executor.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "gen_core::chained_passes::terminal_pass_segment",
        rationale: "Preserves keeping the terminal (steps + 1).min(sigmas.len()) nodes of each pass's fresh schedule.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DEFAULT_PASS_DENOISE",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "gen_core::chained_passes::DEFAULT_PASS_DENOISE",
        rationale: "Absent per-pass denoise defaults to 1.0 (full fresh trajectory).",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePass::steps",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::MappedToVersionedField,
        sga_target: "ChainedDenoisePassEntry::steps",
        rationale: "Optional u32 >= 1 per pass; None inherits request then route default.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePass::sampler",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::MappedToVersionedField,
        sga_target: "ChainedDenoisePassEntry::sampler",
        rationale: "Optional canonical sampler id per pass; None inherits request then route default.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePass::scheduler",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::MappedToVersionedField,
        sga_target: "ChainedDenoisePassEntry::scheduler",
        rationale: "Optional canonical scheduler id per pass; None inherits request then route default.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePass::denoise",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::MappedToVersionedField,
        sga_target: "ChainedDenoisePassEntry::denoise",
        rationale: "Optional finite f32 in (0.0, 1.0] per pass; 0.0 and out-of-range values are refused.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePass::guidance",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::MappedToVersionedField,
        sga_target: "ChainedDenoisePassEntry::guidance",
        rationale: "Optional finite f32 per pass; refused on routes without a guidance axis.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePass::adapters",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::MappedToVersionedField,
        sga_target: "ChainedDenoisePassEntry::adapters",
        rationale: "Preserves pass-override semantics (empty = keep load-time stack, non-empty = override named indices; duplicates refused).",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "ResolvedDenoisePlan::seed_strings",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "ResolvedChainedDenoisePlan / ChainedDenoisePassReport decimal u64 strings",
        rationale: "Persisted full-range u64 seeds serialize as decimal strings so JS JSON.parse never silently truncates seeds > 2^53 (OPT-6).",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePassIssue::MutuallyExclusiveWithPhases",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::ReusedSemantics,
        sga_target: "ChainedDenoisePassesFeature::relations (conflicts_with krea_multiphase / phases)",
        rationale: "Krea global-sliced phases and fresh-per-pass chained passes remain mutually exclusive.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "MAX_DENOISE_PASSES",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::SupersededByRunnerContract,
        sga_target: "gen_core::work_limits::WholeJobWorkLimits::v1() (§6.15)",
        rationale: "Unversioned hard-coded pass count cap is superseded by versioned, checked whole-job expanded work and retained-byte limits (WholeJobWorkLimits::v1).",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "DenoisePassSurface / Capabilities::supports_denoise_passes",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::SupersededByRunnerContract,
        sga_target: "FeatureRegistry::standard() + ChainedDenoisePassesFeature HOOK-4 structural applicability",
        rationale: "Hand-declared boolean and surface tables are superseded by structural HOOK-4 applicability computed from FeatureRouteStructure.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "Progress::Step by total_model_evals",
        legacy_surface: "gen-core/src/sampling/pass_executor.rs",
        disposition: Sc20414DispositionKind::SupersededByRunnerContract,
        sga_target: "DEC-19 monotone job-wide outer-step progress in ChainedPassRunnerPlan",
        rationale: "DEC-19 standardizes user-visible progress on monotone outer steps while keeping internal model evaluations in execution reports.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "unconditional_renoise_after_pass_0",
        legacy_surface: "gen-core/src/sampling/pass_executor.rs",
        disposition: Sc20414DispositionKind::SupersededByRunnerContract,
        sga_target: "ChainedDenoiseTransitionMode + BoundaryState::CleanEstimate guard (PIPE-4)",
        rationale: "Always re-noising pass > 0 is superseded by explicit typed transitions and BoundaryState guards refusing noisy XSigma re-noise.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "execute_denoise_plan / DenoisePassHost",
        legacy_surface: "gen-core/src/sampling/pass_executor.rs",
        disposition: Sc20414DispositionKind::DeclinedLegacySurface,
        sga_target: "ComposedRenderPlan + ChainedPassRunnerPlan + run_driver_slices / FamilyDriver",
        rationale: "Legacy pass-only executor is not imported (no geometry/phases/shared combine); runner invariants are carried into the shared SGA pass runner.",
    },
    Sc20414DispositionEntry {
        legacy_symbol: "advanced.denoisePasses / denoise_passes_from_json",
        legacy_surface: "gen-core/src/denoise_passes.rs",
        disposition: Sc20414DispositionKind::DeclinedLegacySurface,
        sga_target: "FeatureParams::chained_denoise_passes + versioned ChainedDenoisePassesSpec (OPT-6)",
        rationale: "Hand-written untyped wire JSON parser is not imported; versioned serde schema and shared OptionSpec own serialization and upgrades.",
    },
];

/// Look up a legacy `sc-20414` symbol in [`SC20414_COMPATIBILITY_DISPOSITION`].
#[must_use]
pub fn sc20414_disposition_by_symbol(symbol: &str) -> Option<&'static Sc20414DispositionEntry> {
    SC20414_COMPATIBILITY_DISPOSITION
        .iter()
        .find(|entry| entry.legacy_symbol == symbol)
}

// =================================================================================================
// ComfyUI Fresh-Per-Pass Schedule Math & Domain-Separated Seed Helpers (DEC-3, DEC-4, PIPE-3/4)
// =================================================================================================

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Step count a pass's **full fresh schedule** is built for — ComfyUI `KSampler` denoise semantics
/// preserved from `sc-20414` (`DEC-4`, `PIPE-4`):
/// - `denoise > 0.9999` builds the schedule for `steps` directly;
/// - partial `denoise ∈ (0.0, 1.0]` builds the schedule for `⌊steps / denoise⌋` (in `f32`) total
///   steps, and [`terminal_pass_segment`] retains the terminal `steps + 1` nodes.
#[must_use]
pub fn denoise_pass_schedule_steps(steps: u32, denoise: f32) -> usize {
    let steps = steps.max(1) as usize;
    if denoise > 0.9999 {
        return steps;
    }
    ((steps as f32 / denoise.max(f32::MIN_POSITIVE)) as usize).max(steps)
}

/// Terminal `(steps + 1)`-node segment of a pass's full fresh schedule — the segment the pass
/// executes (`DEC-4`, `PIPE-4`).
///
/// If a re-striding scheduler returns fewer than `steps + 1` nodes, the entire schedule is
/// returned without panicking.
#[must_use]
pub fn terminal_pass_segment(sigmas: &[f32], steps: u32) -> &[f32] {
    let keep = (steps.max(1) as usize + 1).min(sigmas.len());
    &sigmas[sigmas.len() - keep..]
}

fn resample_descending_sigmas(base_sigmas: &[f32], schedule_steps: usize) -> Vec<f32> {
    let steps = schedule_steps.max(1);
    let m = base_sigmas.len().saturating_sub(1);
    if m == 0 {
        return base_sigmas.to_vec();
    }
    if steps == m {
        return base_sigmas.to_vec();
    }
    let mut out = Vec::with_capacity(steps + 1);
    for j in 0..=steps {
        if j == 0 {
            out.push(base_sigmas[0]);
        } else if j == steps {
            out.push(base_sigmas[m]);
        } else {
            let pos = (j as f64) * (m as f64) / (steps as f64);
            let lo = (pos.floor() as usize).min(m - 1);
            let hi = (lo + 1).min(m);
            let frac = pos - (lo as f64);
            let s = (1.0 - frac) * f64::from(base_sigmas[lo]) + frac * f64::from(base_sigmas[hi]);
            out.push(s as f32);
        }
    }
    out
}

/// Build a pass's full fresh sigma schedule while preserving the request/route scheduler and
/// flow shift whenever an authored pass omits `scheduler` (`SW-7051`, `PIPE-4`).
pub fn build_inherited_pass_schedule(
    plan: &crate::RenderPlan,
    ms: &dyn ModelSampling,
    base_sigmas: &[f32],
    explicit_pass_scheduler: bool,
    sched_name: &str,
    schedule_steps: usize,
) -> Result<Vec<f32>> {
    use crate::sampling::{schedule_sigmas, FlowModelSampling, Scheduler, TimestepConvention};

    let schedule_steps = schedule_steps.max(1);
    let base_steps = base_sigmas.len().saturating_sub(1);

    if !explicit_pass_scheduler && base_sigmas.len() >= 2 && schedule_steps == base_steps {
        return Ok(base_sigmas.to_vec());
    }

    if let Some(sched) = Scheduler::from_name(sched_name) {
        if ms.prediction() == PredictionType::Flow {
            if let Some(shift) = plan.scheduler_shift() {
                if !shift.is_finite() || shift <= 0.0 {
                    return Err(Error::Unsupported(format!(
                        "{}: scheduler_shift must be finite and > 0, got {shift}",
                        plan.provider_id()
                    )));
                }
                let shifted = FlowModelSampling::with_shift(TimestepConvention::Sigma, shift.ln());
                return Ok(schedule_sigmas(sched, &shifted, schedule_steps));
            }
        }
        return Ok(schedule_sigmas(sched, ms, schedule_steps));
    }

    if base_sigmas.len() >= 2 && schedule_steps == base_steps {
        return Ok(base_sigmas.to_vec());
    }
    if ms.prediction() == PredictionType::Flow {
        if let Some(shift) = plan.scheduler_shift() {
            if !shift.is_finite() || shift <= 0.0 {
                return Err(Error::Unsupported(format!(
                    "{}: scheduler_shift must be finite and > 0, got {shift}",
                    plan.provider_id()
                )));
            }
            let shifted = FlowModelSampling::with_shift(TimestepConvention::Sigma, shift.ln());
            return Ok(schedule_sigmas(Scheduler::Normal, &shifted, schedule_steps));
        }
    }
    if base_sigmas.len() >= 3 {
        return Ok(resample_descending_sigmas(base_sigmas, schedule_steps));
    }
    Ok(schedule_sigmas(Scheduler::Normal, ms, schedule_steps))
}

/// Resolve the effective starting sigma for pass 0 of a [`crate::RenderPlan`] (`SW-7051`).
///
/// - When `chained_denoise_passes` is inactive (`None`), returns `base_sigmas[0]` verbatim so
///   single-pass renders stay bit-identical.
/// - When `chained_denoise_passes` is active, compiles pass 0's fresh schedule using
///   [`build_inherited_pass_schedule`] and returns its entry sigma (`terminal_pass_segment[0]`),
///   so callers initializing txt2img (`noise * sigma`) or img2img (`clean + noise * sigma` /
///   `(1 - sigma) * clean + sigma * noise`) start at pass 0's exact compiled entry sigma even
///   when pass 0 specifies `denoise < 1.0`.
pub fn effective_chained_start_sigma(
    plan: &crate::RenderPlan,
    ms: &dyn ModelSampling,
    base_sigmas: &[f32],
) -> Result<f32> {
    let base_entry = base_sigmas.first().copied().unwrap_or(0.0);
    let Some(spec) = plan.chained_denoise_passes() else {
        return Ok(base_entry);
    };
    let Some(pass0) = spec.passes.first() else {
        return Ok(base_entry);
    };
    let default_steps = u32::try_from(plan.executed_steps()).unwrap_or(1).max(1);
    let steps = pass0.steps.unwrap_or(default_steps).max(1);
    let denoise = pass0.denoise.unwrap_or(DEFAULT_PASS_DENOISE);
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(Error::Unsupported(format!(
            "{}: pass 0 denoise {denoise} must be finite in (0.0, 1.0]",
            plan.provider_id()
        )));
    }
    let explicit_sched = pass0.scheduler.is_some();
    let sched_name = pass0
        .scheduler
        .as_deref()
        .or_else(|| plan.scheduler())
        .unwrap_or("native");
    let schedule_steps = denoise_pass_schedule_steps(steps, denoise);
    let full = build_inherited_pass_schedule(
        plan,
        ms,
        base_sigmas,
        explicit_sched,
        sched_name,
        schedule_steps,
    )?;
    let segment = terminal_pass_segment(&full, steps);
    Ok(segment.first().copied().unwrap_or(base_entry))
}

/// Deterministic pass seed derived from `(job_seed, pass_index)` (`sc-20414` identity):
/// - `pass_index == 0` returns `job_seed` unchanged (bit-exact single-pass identity);
/// - `pass_index > 0` mixes [`DENOISE_PASS_SEED_SALT`] and finalizes via `splitmix64`.
#[inline]
#[must_use]
pub const fn denoise_pass_seed(job_seed: u64, pass_index: usize) -> u64 {
    if pass_index == 0 {
        return job_seed;
    }
    splitmix64(job_seed.wrapping_add(DENOISE_PASS_SEED_SALT.wrapping_mul(pass_index as u64)))
}

/// Deterministic boundary re-noise seed derived from `pass_seed` using [`DENOISE_PASS_RENOISE_SALT`]
/// (`sc-20414` identity). Distinct from `pass_seed` and solver per-step subkeys.
#[inline]
#[must_use]
pub const fn denoise_pass_renoise_seed(pass_seed: u64) -> u64 {
    splitmix64(pass_seed ^ DENOISE_PASS_RENOISE_SALT)
}

/// Absolute domain-separated pass seed over `(base_seed, sample_index, pass_index, policy)`
/// (`PIPE-3`, `PIPE-11`).
///
/// Guarantees:
/// - No accidental local-index restart across passes or samples.
/// - For `AbsoluteDomainSeparated` with `sample_index == 0`, matches [`denoise_pass_seed`]
///   bit-identically (`pass 0 => base_seed`).
/// - For `sample_index > 0` and `pass_index > 0`, mixes [`DENOISE_PASS_SAMPLE_SALT`] so
///   `(base_seed=0, sample=1, pass=1)` never collides with `(base_seed=1, sample=0, pass=1)`.
#[inline]
#[must_use]
pub const fn chained_pass_seed(
    base_seed: u64,
    sample_index: u32,
    pass_index: usize,
    policy: ChainedDenoiseSeedPolicy,
) -> u64 {
    match policy {
        ChainedDenoiseSeedPolicy::Explicit { seed } => seed,
        ChainedDenoiseSeedPolicy::LegacyPassSeed => {
            let sample_seed = base_seed.wrapping_add(sample_index as u64);
            denoise_pass_seed(sample_seed, pass_index)
        }
        ChainedDenoiseSeedPolicy::AbsoluteDomainSeparated => {
            let sample_seed = base_seed.wrapping_add(sample_index as u64);
            if pass_index == 0 {
                sample_seed
            } else {
                let mixed = sample_seed
                    .wrapping_add(DENOISE_PASS_SEED_SALT.wrapping_mul(pass_index as u64))
                    ^ DENOISE_PASS_SAMPLE_SALT.wrapping_mul(sample_index as u64);
                splitmix64(mixed)
            }
        }
    }
}

/// Stream-scoped boundary re-noise seed (`PIPE-4`, `PIPE-11`).
///
/// When `stream` is `None` (the standard single-stream path), returns
/// [`denoise_pass_renoise_seed`]`(pass_seed)` verbatim. When `stream` is `Some(stream_id)`,
/// domain-separates per stream via SHA-256 over `(pass_seed, DENOISE_PASS_RENOISE_SALT, stream_id)`
/// so concurrent streams (e.g., video + audio) never draw identical re-noise tensors.
#[must_use]
pub fn chained_pass_renoise_seed(pass_seed: u64, stream: Option<&StreamId>) -> u64 {
    let Some(stream) = stream else {
        return denoise_pass_renoise_seed(pass_seed);
    };
    let mut hasher = Sha256::new();
    hasher.update(b"chained_denoise_pass_renoise_stream_v1");
    hasher.update([0u8]);
    hasher.update(pass_seed.to_le_bytes());
    hasher.update(DENOISE_PASS_RENOISE_SALT.to_le_bytes());
    hasher.update(stream.as_str().as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(bytes)
}

// =================================================================================================
// Versioned Request Schema (`OPT-6`, `FEAT-2`, `PIPE-2..4`)
// =================================================================================================

/// Explicit transition entering a chained denoise pass (`PIPE-4`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChainedDenoiseTransitionMode {
    /// Initial entry at pass 0 consuming the request's initial latent verbatim.
    Start,
    /// Contiguous continuation from the prior pass's noisy state (`BoundaryState::XSigma`)
    /// without re-noising.
    Continue,
    /// Latent-space re-noise from a clean estimate (`BoundaryState::CleanEstimate` ONLY;
    /// refuses `BoundaryState::XSigma` to prevent double-noising). Default for `pass_index > 0`.
    #[default]
    Renoise,
    /// Latent-space spatial/temporal resample from `BoundaryState::CleanEstimate`, followed by
    /// re-noise at the next pass's entry sigma.
    LatentResample {
        spatial_factor: (u16, u16),
        temporal_factor: u16,
    },
    /// Pixel-space decode -> resize -> encode round trip from `BoundaryState::CleanEstimate`
    /// (e.g., Hires.fix composition).
    PixelRoundTrip { width: u32, height: u32 },
    /// Explicit route-owned boundary transition (`BoundaryState::RouteSpecific`).
    RouteSupplied { route_key: String },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ChainedDenoiseTransitionModeWire {
    Start {},
    Continue {},
    Renoise {},
    LatentResample {
        spatial_factor: (u16, u16),
        temporal_factor: u16,
    },
    PixelRoundTrip {
        width: u32,
        height: u32,
    },
    RouteSupplied {
        route_key: String,
    },
}

impl<'de> Deserialize<'de> for ChainedDenoiseTransitionMode {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(
            match ChainedDenoiseTransitionModeWire::deserialize(deserializer)? {
                ChainedDenoiseTransitionModeWire::Start {} => Self::Start,
                ChainedDenoiseTransitionModeWire::Continue {} => Self::Continue,
                ChainedDenoiseTransitionModeWire::Renoise {} => Self::Renoise,
                ChainedDenoiseTransitionModeWire::LatentResample {
                    spatial_factor,
                    temporal_factor,
                } => Self::LatentResample {
                    spatial_factor,
                    temporal_factor,
                },
                ChainedDenoiseTransitionModeWire::PixelRoundTrip { width, height } => {
                    Self::PixelRoundTrip { width, height }
                }
                ChainedDenoiseTransitionModeWire::RouteSupplied { route_key } => {
                    Self::RouteSupplied { route_key }
                }
            },
        )
    }
}

impl ChainedDenoiseTransitionMode {
    /// Convert to the corresponding [`SliceTransition`] for [`FamilyDriver`] execution.
    #[must_use]
    pub const fn to_slice_transition(&self) -> SliceTransition {
        match self {
            Self::Start => SliceTransition::Start,
            Self::Continue => SliceTransition::Continue,
            Self::Renoise | Self::RouteSupplied { .. } => SliceTransition::Renoise,
            Self::LatentResample { .. } | Self::PixelRoundTrip { .. } => SliceTransition::Resample,
        }
    }

    /// Required [`StreamBoundarySemantics`] entering this transition (`PIPE-4`).
    #[must_use]
    pub const fn required_entry_semantics(&self) -> StreamBoundarySemantics {
        match self {
            Self::Start | Self::Continue => StreamBoundarySemantics::NoisyXSigma,
            Self::Renoise | Self::LatentResample { .. } | Self::PixelRoundTrip { .. } => {
                StreamBoundarySemantics::CleanEstimate
            }
            Self::RouteSupplied { .. } => StreamBoundarySemantics::RouteSpecific,
        }
    }

    /// Whether this transition requires a clean `x0` estimate at the departing pass boundary.
    #[must_use]
    pub const fn requires_clean_estimate(&self) -> bool {
        matches!(
            self,
            Self::Renoise | Self::LatentResample { .. } | Self::PixelRoundTrip { .. }
        )
    }

    /// Whether this transition changes latent geometry or re-noises the latent (making
    /// `DriverHistoryPolicy::Reset` mandatory per `PIPE-3`).
    #[must_use]
    pub const fn forces_history_reset(&self) -> bool {
        !matches!(self, Self::Continue)
    }

    /// Build the corresponding [`StreamTransitionKind`] for multi-stream boundary guards (`PIPE-4`).
    pub fn to_stream_transition_kind(
        &self,
        entry_sigma: f32,
        pixel_round_trip_workspace_bytes: u64,
    ) -> Result<StreamTransitionKind> {
        match self {
            Self::Start | Self::Continue => Ok(StreamTransitionKind::Continue),
            Self::Renoise => Ok(StreamTransitionKind::Renoise { sigma: entry_sigma }),
            Self::LatentResample {
                spatial_factor,
                temporal_factor,
            } => Ok(StreamTransitionKind::Composed(vec![
                StreamTransitionKind::LatentResample {
                    upsampler: None,
                    spatial_factor: *spatial_factor,
                    temporal_factor: *temporal_factor,
                },
                StreamTransitionKind::Renoise { sigma: entry_sigma },
            ])),
            Self::PixelRoundTrip { .. } => Ok(StreamTransitionKind::Composed(vec![
                StreamTransitionKind::PixelRoundTrip {
                    decoder_name: "route_latent_decoder".to_owned(),
                    encoder_name: "route_latent_encoder".to_owned(),
                    workspace_bytes: pixel_round_trip_workspace_bytes.max(1),
                },
                StreamTransitionKind::Renoise { sigma: entry_sigma },
            ])),
            Self::RouteSupplied { route_key } => Ok(StreamTransitionKind::RouteSupplied {
                route_key: route_key.clone(),
            }),
        }
    }

    /// Validate structural parameters of this transition mode without clamping.
    pub fn validate(&self, context: &str, pass_index: usize) -> Result<()> {
        if pass_index == 0 && matches!(self, Self::Continue) {
            return Err(Error::Unsupported(format!(
                "{context}: pass 0 cannot use Continue transition (no preceding pass)"
            )));
        }
        match self {
            Self::Start => {
                if pass_index > 0 {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {pass_index} cannot use Start transition (Start is reserved for pass 0)"
                    )));
                }
            }
            Self::Continue | Self::Renoise => {}
            Self::LatentResample {
                spatial_factor,
                temporal_factor,
            } => {
                if spatial_factor.0 == 0 || spatial_factor.1 == 0 || *temporal_factor == 0 {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {pass_index} LatentResample factors spatial={spatial_factor:?} temporal={temporal_factor} must be non-zero"
                    )));
                }
            }
            Self::PixelRoundTrip { width, height } => {
                if *width == 0 || *height == 0 {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {pass_index} PixelRoundTrip dimensions {width}x{height} must be non-zero"
                    )));
                }
            }
            Self::RouteSupplied { route_key } => {
                if route_key.trim().is_empty() {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {pass_index} RouteSupplied transition requires non-empty route_key"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Explicit pass-boundary seed derivation policy (`PIPE-3`, `PIPE-11`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChainedDenoiseSeedPolicy {
    /// Absolute domain-separated `(base_seed, sample_index, pass_index)` derivation preserving
    /// `DENOISE_PASS_SEED_SALT` and `DENOISE_PASS_RENOISE_SALT`.
    #[default]
    AbsoluteDomainSeparated,
    /// Direct `sc-20414` `denoise_pass_seed(base_seed.wrapping_add(sample_index), pass_index)`.
    LegacyPassSeed,
    /// Explicit pinned seed for deterministic replay or recipe override (serialized as a decimal
    /// string for JS-safe `> 2^53` precision).
    Explicit {
        #[serde(with = "u64_decimal_string")]
        seed: u64,
    },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ChainedDenoiseSeedPolicyWire {
    AbsoluteDomainSeparated {},
    LegacyPassSeed {},
    Explicit {
        #[serde(with = "u64_decimal_string")]
        seed: u64,
    },
}

impl<'de> Deserialize<'de> for ChainedDenoiseSeedPolicy {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(
            match ChainedDenoiseSeedPolicyWire::deserialize(deserializer)? {
                ChainedDenoiseSeedPolicyWire::AbsoluteDomainSeparated {} => {
                    Self::AbsoluteDomainSeparated
                }
                ChainedDenoiseSeedPolicyWire::LegacyPassSeed {} => Self::LegacyPassSeed,
                ChainedDenoiseSeedPolicyWire::Explicit { seed } => Self::Explicit { seed },
            },
        )
    }
}

/// Explicit solver-history rule entering a chained denoise pass (`PIPE-3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ChainedDenoiseHistoryPolicy {
    /// Clear multistep solver history before executing this pass (never implicitly resets RNG).
    #[default]
    Reset,
    /// Carry multistep solver history across a `Continue` boundary ONLY when geometry, solver
    /// variant, sampling convention, and schedule continuation are all compatible.
    Carry,
}

impl ChainedDenoiseHistoryPolicy {
    #[must_use]
    pub const fn to_driver_history_policy(self) -> DriverHistoryPolicy {
        match self {
            Self::Reset => DriverHistoryPolicy::Reset,
            Self::Carry => DriverHistoryPolicy::Carry,
        }
    }
}

/// One authored pass inside a versioned [`ChainedDenoisePassesSpec`] (`FEAT-2`, `OPT-6`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainedDenoisePassEntry {
    /// Optional stable pass role identifier (defaults to `"user_pass_{index}"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_role: Option<String>,
    /// Denoise steps for this pass alone (`>= 1`). `None` inherits request then model default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Canonical sampler id for this pass. `None` inherits request then model default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Canonical scheduler id for this pass. `None` inherits request then model default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    /// ComfyUI fresh-schedule entry fraction in `(0.0, 1.0]` (`None => 1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denoise: Option<f32>,
    /// Optional guidance scale override for this pass (must be finite).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f32>,
    /// Optional per-pass guidance operator override (`PIPE-8`, `PAT-1` seam).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance_operator: Option<GuidanceOperator>,
    /// Pass-local adapter weight overrides (`sc-20414` semantics: empty leaves the load-time
    /// stack untouched; non-empty overrides weights for the named adapter indices).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adapters: Vec<PhaseAdapter>,
    /// Explicit transition mode entering this pass (`None => Start` for pass 0, `Renoise` for
    /// pass `> 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<ChainedDenoiseTransitionMode>,
    /// Clean-estimate provenance when the entering transition consumes `BoundaryState::CleanEstimate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_source: Option<EstimateSource>,
    /// Explicit solver-history rule entering this pass (`None => Reset`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<ChainedDenoiseHistoryPolicy>,
    /// Explicit seed derivation policy for this pass (`None => AbsoluteDomainSeparated`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_policy: Option<ChainedDenoiseSeedPolicy>,
    /// Explicit target streams for multi-stream transitions (empty = primary/all pass streams).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_streams: Vec<StreamId>,
}

impl ChainedDenoisePassEntry {
    /// Convenience constructor for a pass with explicit `steps` and `denoise`.
    #[must_use]
    pub fn new(steps: u32, denoise: f32) -> Self {
        Self {
            steps: Some(steps),
            denoise: Some(denoise),
            ..Default::default()
        }
    }

    /// Return the first non-finite float inside this pass entry, if any.
    #[must_use]
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        if let Some(d) = self.denoise {
            if !d.is_finite() {
                return Some(("chained_denoise_passes.denoise", d));
            }
        }
        if let Some(g) = self.guidance {
            if !g.is_finite() {
                return Some(("chained_denoise_passes.guidance", g));
            }
        }
        for pa in &self.adapters {
            if let Some(w) = pa.weight {
                if !w.is_finite() {
                    return Some(("chained_denoise_passes.adapter.weight", w));
                }
            }
        }
        None
    }

    /// Resolved transition entering `pass_index`.
    #[must_use]
    pub fn resolved_transition(&self, pass_index: usize) -> ChainedDenoiseTransitionMode {
        self.transition.clone().unwrap_or(if pass_index == 0 {
            ChainedDenoiseTransitionMode::Start
        } else {
            ChainedDenoiseTransitionMode::Renoise
        })
    }

    /// Resolved pass role identifier.
    #[must_use]
    pub fn resolved_role(&self, pass_index: usize) -> String {
        self.pass_role
            .clone()
            .unwrap_or_else(|| format!("user_pass_{pass_index}"))
    }
}

/// Versioned request specification for user-configurable chained denoise passes
/// (`SW-7045`, `FEAT-2`, `OPT-6`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainedDenoisePassesSpec {
    /// Contract schema version (`CHAINED_DENOISE_PASSES_SCHEMA_VERSION == 1`).
    pub version: u32,
    /// Ordered, non-empty list of authored passes.
    pub passes: Vec<ChainedDenoisePassEntry>,
}

impl ChainedDenoisePassesSpec {
    /// Current contract schema version (`1`).
    pub const VERSION: u32 = CHAINED_DENOISE_PASSES_SCHEMA_VERSION;

    /// Construct a version-1 [`ChainedDenoisePassesSpec`].
    #[must_use]
    pub fn new(passes: Vec<ChainedDenoisePassEntry>) -> Self {
        Self {
            version: Self::VERSION,
            passes,
        }
    }

    /// Override the contract version (for negative version-refusal tests).
    #[must_use]
    pub const fn with_version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    /// Exhaustive non-finite float check across every authored pass.
    #[must_use]
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        self.passes
            .iter()
            .find_map(ChainedDenoisePassEntry::first_nonfinite_float)
    }

    /// Structural validation of schema version, non-empty passes, per-pass step/denoise/guidance/
    /// adapter/transition fields, unique pass roles, and basic history/transition consistency.
    ///
    /// Deliberately does NOT impose an unversioned pass-count cap — checked whole-job expanded
    /// work and retained-byte limits belong to `SW-7046` (`§6.15`).
    pub fn validate_structure(&self, context: &str) -> Result<()> {
        if self.version != Self::VERSION {
            return Err(Error::Unsupported(format!(
                "{context}: chained_denoise_passes version {} is unsupported (expected {})",
                self.version,
                Self::VERSION
            )));
        }
        if self.passes.is_empty() {
            return Err(Error::Unsupported(format!(
                "{context}: chained_denoise_passes must contain at least one pass (omit the feature for a standard single-pass run)"
            )));
        }

        let mut seen_roles = BTreeSet::new();
        for (index, pass) in self.passes.iter().enumerate() {
            let role = pass.resolved_role(index);
            if role.trim().is_empty() {
                return Err(Error::Unsupported(format!(
                    "{context}: pass {index} pass_role must not be empty"
                )));
            }
            if !seen_roles.insert(role.clone()) {
                return Err(Error::Unsupported(format!(
                    "{context}: duplicate pass_role '{role}' at pass {index}"
                )));
            }
            if let Some(steps) = pass.steps {
                if steps == 0 {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} steps must be >= 1"
                    )));
                }
            }
            if let Some(denoise) = pass.denoise {
                if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} denoise {denoise} must be finite and in (0.0, 1.0]"
                    )));
                }
            }
            if let Some(guidance) = pass.guidance {
                if !guidance.is_finite() {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} guidance {guidance} must be finite"
                    )));
                }
            }
            if let Some(ref sampler) = pass.sampler {
                if sampler.trim().is_empty() {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} sampler must not be empty"
                    )));
                }
            }
            if let Some(ref scheduler) = pass.scheduler {
                if scheduler.trim().is_empty() {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} scheduler must not be empty"
                    )));
                }
            }
            let mut seen_adapters = BTreeSet::new();
            for entry in &pass.adapters {
                if !seen_adapters.insert(entry.adapter) {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} overrides adapter index {} more than once",
                        entry.adapter
                    )));
                }
                if let Some(w) = entry.weight {
                    if !w.is_finite() {
                        return Err(Error::Unsupported(format!(
                            "{context}: pass {index} adapter {} weight {w} must be finite",
                            entry.adapter
                        )));
                    }
                }
            }
            let transition = pass.resolved_transition(index);
            transition.validate(context, index)?;
            let history = pass.history.unwrap_or(ChainedDenoiseHistoryPolicy::Reset);
            if history == ChainedDenoiseHistoryPolicy::Carry {
                if index == 0 {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass 0 cannot use history=carry (no preceding pass)"
                    )));
                }
                if transition.forces_history_reset() {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} cannot carry solver history across {:?} transition (history=reset is mandatory across any re-noise or geometry change)",
                        transition
                    )));
                }
            }
            let mut seen_streams = BTreeSet::new();
            for stream in &pass.target_streams {
                if !seen_streams.insert(stream.clone()) {
                    return Err(Error::Unsupported(format!(
                        "{context}: pass {index} lists duplicate target stream '{stream}'"
                    )));
                }
            }
        }

        Ok(())
    }
}

// =================================================================================================
// Fresh Schedule Resolution, Solver-History Validation, and Persisted Resolved Plan (`OPT-6`)
// =================================================================================================

/// Route/request defaults for the `pass -> request -> route` resolution ladder (`DEC-4`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainedDenoisePassDefaults {
    pub steps: u32,
    pub sampler: String,
    pub scheduler: String,
    pub guidance: Option<f32>,
    pub geometry: Option<(u32, u32)>,
    pub prediction: PredictionType,
}

impl ChainedDenoisePassDefaults {
    #[must_use]
    pub fn new(steps: u32, sampler: impl Into<String>, scheduler: impl Into<String>) -> Self {
        Self {
            steps,
            sampler: sampler.into(),
            scheduler: scheduler.into(),
            guidance: None,
            geometry: None,
            prediction: PredictionType::Flow,
        }
    }

    #[must_use]
    pub const fn with_guidance(mut self, guidance: f32) -> Self {
        self.guidance = Some(guidance);
        self
    }

    #[must_use]
    pub const fn with_geometry(mut self, width: u32, height: u32) -> Self {
        self.geometry = Some((width, height));
        self
    }

    #[must_use]
    pub const fn with_prediction(mut self, prediction: PredictionType) -> Self {
        self.prediction = prediction;
        self
    }
}

/// Output of resolving one pass's fresh schedule via ComfyUI `steps`/`denoise` math (`DEC-3`, `PIPE-4`).
#[derive(Clone, Debug, PartialEq)]
pub struct FreshPassScheduleResolution {
    pub schedule: ResolvedSchedule,
    pub schedule_steps: usize,
    pub full_schedule_len: usize,
}

/// Resolve one pass into an immutable [`ResolvedSchedule`] with
/// [`ScheduleSourceKind::FreshPerPass`] using ComfyUI `denoise` expansion (`DEC-3`, `DEC-4`).
pub fn resolve_fresh_pass_schedule(
    pass_index: usize,
    steps: u32,
    denoise: f32,
    scheduler_id: &str,
    mut build_full_schedule: impl FnMut(usize, &str, usize) -> Result<Vec<f32>>,
) -> Result<FreshPassScheduleResolution> {
    if steps == 0 {
        return Err(Error::Unsupported(format!(
            "chained pass {pass_index}: steps must be >= 1"
        )));
    }
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(Error::Unsupported(format!(
            "chained pass {pass_index}: denoise {denoise} must be finite and in (0.0, 1.0]"
        )));
    }
    let schedule_steps = crate::work_limits::checked_denoise_pass_schedule_steps(
        steps,
        denoise,
        &crate::work_limits::WholeJobWorkLimits::v1(),
    )?;
    let full_sigmas = build_full_schedule(pass_index, scheduler_id, schedule_steps)?;
    if full_sigmas.len() < 2 {
        return Err(Error::Unsupported(format!(
            "chained pass {pass_index}: scheduler '{scheduler_id}' produced degenerate schedule with {} node(s)",
            full_sigmas.len()
        )));
    }
    let segment = terminal_pass_segment(&full_sigmas, steps).to_vec();
    let table_id = format!("chained_pass_{pass_index}_{scheduler_id}");
    let schedule = ScheduleSource::FreshPerPass {
        table_id,
        sigmas: segment,
    }
    .resolve()?;
    Ok(FreshPassScheduleResolution {
        schedule,
        schedule_steps,
        full_schedule_len: full_sigmas.len(),
    })
}

/// Sampling convention identity used to verify solver-history `Carry` compatibility (`PIPE-3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassSamplingConvention {
    Flow,
    Eps,
    VPrediction,
}

impl From<PredictionType> for PassSamplingConvention {
    fn from(value: PredictionType) -> Self {
        match value {
            PredictionType::Flow => Self::Flow,
            PredictionType::Eps => Self::Eps,
            PredictionType::V => Self::VPrediction,
        }
    }
}

/// Enforce explicit `PIPE-3` solver-history rules across an adjacent `(prev -> next)` pass pair.
///
/// - `Reset` is always valid (and never resets RNG coordinates).
/// - `Carry` is permitted ONLY across a `Continue` transition with identical geometry, identical
///   solver variant, identical sampling convention, and a compatible schedule continuation
///   (`prev.terminal_sigma() > 0.0` and `next.entry_sigma() <= prev.terminal_sigma() + 1e-6`).
/// - Any incompatible `Carry` refuses with a typed [`Error::Unsupported`].
#[allow(clippy::too_many_arguments)]
pub fn validate_pass_history_compatibility(
    context: &str,
    pass_index: usize,
    transition: &ChainedDenoiseTransitionMode,
    requested_history: ChainedDenoiseHistoryPolicy,
    prev_geometry: Option<(u32, u32)>,
    next_geometry: Option<(u32, u32)>,
    prev_sampler: &str,
    next_sampler: &str,
    prev_convention: PassSamplingConvention,
    next_convention: PassSamplingConvention,
    prev_terminal_sigma: f32,
    next_entry_sigma: f32,
) -> Result<DriverHistoryPolicy> {
    if pass_index > 0
        && *transition == ChainedDenoiseTransitionMode::Continue
        && (!prev_terminal_sigma.is_finite()
            || !next_entry_sigma.is_finite()
            || prev_terminal_sigma <= 0.0
            || (next_entry_sigma - prev_terminal_sigma).abs() > 1e-6)
    {
        return Err(Error::Unsupported(format!(
            "{context}: pass {pass_index} refuses Continue transition across incompatible schedule continuation (prev_terminal_sigma={prev_terminal_sigma}, next_entry_sigma={next_entry_sigma})"
        )));
    }
    if requested_history == ChainedDenoiseHistoryPolicy::Reset {
        return Ok(DriverHistoryPolicy::Reset);
    }
    if pass_index == 0 {
        return Err(Error::Unsupported(format!(
            "{context}: pass 0 cannot carry solver history (no prior pass)"
        )));
    }
    if transition.forces_history_reset() {
        return Err(Error::Unsupported(format!(
            "{context}: pass {pass_index} refuses history=carry across {:?} transition (Reset is mandatory across any re-noise or geometry change)",
            transition
        )));
    }
    if prev_geometry != next_geometry {
        return Err(Error::Unsupported(format!(
            "{context}: pass {pass_index} refuses history=carry across geometry change {prev_geometry:?} -> {next_geometry:?}"
        )));
    }
    if prev_sampler != next_sampler {
        return Err(Error::Unsupported(format!(
            "{context}: pass {pass_index} refuses history=carry across solver change '{prev_sampler}' -> '{next_sampler}'"
        )));
    }
    if prev_convention != next_convention {
        return Err(Error::Unsupported(format!(
            "{context}: pass {pass_index} refuses history=carry across sampling convention change {prev_convention:?} -> {next_convention:?}"
        )));
    }
    if !prev_terminal_sigma.is_finite()
        || !next_entry_sigma.is_finite()
        || prev_terminal_sigma <= 0.0
        || next_entry_sigma > prev_terminal_sigma + 1e-6
    {
        return Err(Error::Unsupported(format!(
            "{context}: pass {pass_index} refuses history=carry across incompatible schedule continuation (prev_terminal_sigma={prev_terminal_sigma}, next_entry_sigma={next_entry_sigma})"
        )));
    }
    Ok(DriverHistoryPolicy::Carry)
}

mod u64_decimal_string {
    use serde::{de, Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(value: &u64, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<u64, D::Error>
    where
        D: Deserializer<'de>,
    {
        let text = String::deserialize(deserializer)?;
        text.parse::<u64>()
            .map_err(|err| de::Error::custom(format!("expected decimal u64 string: {err}")))
    }
}

/// One fully resolved pass in a [`ResolvedChainedDenoisePlan`] (`PIPE-2..4`, `OPT-6`).
///
/// Full-range `u64` seeds (`pass_seed`, `renoise_seed`) serialize as decimal strings to prevent
/// silent `> 2^53` rounding in JavaScript readers (`sc-20414` disposition).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedChainedDenoisePass {
    pub pass_index: usize,
    pub pass_role: String,
    pub steps: u32,
    pub schedule_steps: usize,
    pub full_schedule_len: usize,
    pub executed_steps: usize,
    /// Job-wide 0-based outer-step offset where this pass begins (`DEC-19`).
    pub outer_step_offset: usize,
    pub sampler: String,
    pub scheduler: String,
    pub denoise: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance_operator: Option<GuidanceOperator>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adapters: Vec<PhaseAdapter>,
    pub schedule: ResolvedSchedule,
    pub transition_in: ChainedDenoiseTransitionMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_source: Option<EstimateSource>,
    pub history_policy: DriverHistoryPolicy,
    pub seed_policy: ChainedDenoiseSeedPolicy,
    /// Deterministic pass seed (serialized as a decimal string for JS-safe replay).
    #[serde(with = "u64_decimal_string")]
    pub pass_seed: u64,
    /// Dedicated boundary re-noise seed (serialized as a decimal string for JS-safe replay).
    #[serde(with = "u64_decimal_string")]
    pub renoise_seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<(u32, u32)>,
    pub sampling_convention: PassSamplingConvention,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_streams: Vec<StreamId>,
}

/// Versioned, self-describing resolved plan for a user-authored chained denoise recipe
/// (`SW-7045`, `FEAT-2`, `OPT-6`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedChainedDenoisePlan {
    pub version: u32,
    pub sc20414_disposition_version: u32,
    /// Base request seed (serialized as a decimal string for JS-safe replay).
    #[serde(with = "u64_decimal_string")]
    pub base_seed: u64,
    pub sample_index: u32,
    pub total_executed_outer_steps: usize,
    pub passes: Vec<ResolvedChainedDenoisePass>,
}

impl ResolvedChainedDenoisePlan {
    /// Number of resolved passes in this chain.
    #[must_use]
    pub fn pass_count(&self) -> usize {
        self.passes.len()
    }

    /// Checked sum of executed outer steps across all passes (clean seam for `SW-7046` work caps).
    pub fn checked_total_executed_steps(&self) -> Result<u64> {
        let mut total = 0u64;
        for pass in &self.passes {
            total = total
                .checked_add(pass.executed_steps as u64)
                .ok_or_else(|| Error::Unsupported("chained denoise total steps overflow".into()))?;
        }
        Ok(total)
    }

    /// Validate all structural, schedule, offset, finiteness, transition/history, and
    /// [`crate::WholeJobWorkLimits::v1`] invariants of a [`ResolvedChainedDenoisePlan`] (used when
    /// loading persisted plans from JSON).
    pub fn validate(&self) -> Result<()> {
        self.validate_with_limits(1, &crate::work_limits::WholeJobWorkLimits::v1())
    }

    /// Validate all structural, schedule, offset, finiteness, transition/history, and whole-job
    /// work limits invariants of a [`ResolvedChainedDenoisePlan`] against `limits` (`§6.15`).
    pub fn validate_with_limits(
        &self,
        sample_count: u32,
        limits: &crate::work_limits::WholeJobWorkLimits,
    ) -> Result<()> {
        limits.validate_version()?;
        if self.version != CHAINED_DENOISE_PASSES_SCHEMA_VERSION {
            return Err(Error::Unsupported(format!(
                "unsupported ResolvedChainedDenoisePlan version {} (expected {})",
                self.version, CHAINED_DENOISE_PASSES_SCHEMA_VERSION
            )));
        }
        if self.sc20414_disposition_version != SC20414_DISPOSITION_VERSION {
            return Err(Error::Unsupported(format!(
                "unsupported ResolvedChainedDenoisePlan sc20414_disposition_version {} (expected {})",
                self.sc20414_disposition_version, SC20414_DISPOSITION_VERSION
            )));
        }
        if self.passes.is_empty() {
            return Err(Error::Unsupported(
                "ResolvedChainedDenoisePlan must contain at least one pass".into(),
            ));
        }
        crate::work_limits::validate_resolved_chained_plan_work(self, sample_count, limits)?;

        let mut seen_roles = BTreeSet::new();
        let mut expected_offset = 0usize;
        for (idx, pass) in self.passes.iter().enumerate() {
            if pass.pass_index != idx {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} has non-contiguous pass_index {}",
                    pass.pass_index
                )));
            }
            if pass.pass_role.trim().is_empty() {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} pass_role must not be empty"
                )));
            }
            if !seen_roles.insert(pass.pass_role.as_str()) {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan duplicate pass_role '{}' at pass {idx}",
                    pass.pass_role
                )));
            }
            if pass.steps == 0 {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} steps must be >= 1"
                )));
            }
            if pass.schedule_steps == 0 {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} schedule_steps must be >= 1"
                )));
            }
            if pass.full_schedule_len < 2 {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} full_schedule_len must be >= 2"
                )));
            }
            if !pass.denoise.is_finite() || pass.denoise <= 0.0 || pass.denoise > 1.0 {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} denoise {} must be finite and in (0.0, 1.0]",
                    pass.denoise
                )));
            }
            if pass.sampler.trim().is_empty() {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} sampler must not be empty"
                )));
            }
            if pass.scheduler.trim().is_empty() {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} scheduler must not be empty"
                )));
            }
            if let Some(g) = pass.guidance {
                if !g.is_finite() {
                    return Err(Error::Unsupported(format!(
                        "ResolvedChainedDenoisePlan pass {idx} guidance {g} must be finite"
                    )));
                }
            }
            let mut seen_adapters = BTreeSet::new();
            for entry in &pass.adapters {
                if !seen_adapters.insert(entry.adapter) {
                    return Err(Error::Unsupported(format!(
                        "ResolvedChainedDenoisePlan pass {idx} overrides adapter index {} more than once",
                        entry.adapter
                    )));
                }
                if let Some(w) = entry.weight {
                    if !w.is_finite() {
                        return Err(Error::Unsupported(format!(
                            "ResolvedChainedDenoisePlan pass {idx} adapter {} weight {w} must be finite",
                            entry.adapter
                        )));
                    }
                }
            }
            if let Some((w, h)) = pass.geometry {
                if w == 0 || h == 0 {
                    return Err(Error::Unsupported(format!(
                        "ResolvedChainedDenoisePlan pass {idx} geometry {w}x{h} must be non-zero"
                    )));
                }
            }
            let mut seen_streams = BTreeSet::new();
            for stream in &pass.target_streams {
                if !seen_streams.insert(stream) {
                    return Err(Error::Unsupported(format!(
                        "ResolvedChainedDenoisePlan pass {idx} lists duplicate target stream '{stream}'"
                    )));
                }
            }

            // Re-validate the persisted sigma schedule BEFORE calling entry_sigma/terminal_sigma
            // so empty, short, NaN, negative, zero-active, or non-monotone sigmas fail closed.
            let validated_schedule = ResolvedSchedule::new(
                pass.schedule.table_id.clone(),
                pass.schedule.source_kind,
                pass.schedule.sigmas().to_vec(),
            )?;
            let schedule_steps_actual = validated_schedule.num_steps();
            if pass.executed_steps == 0 || pass.executed_steps != schedule_steps_actual {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} executed_steps {} does not match schedule step count {}",
                    pass.executed_steps, schedule_steps_actual
                )));
            }
            if pass.outer_step_offset != expected_offset {
                return Err(Error::Unsupported(format!(
                    "ResolvedChainedDenoisePlan pass {idx} outer_step_offset {} does not match expected {}",
                    pass.outer_step_offset, expected_offset
                )));
            }
            expected_offset = expected_offset
                .checked_add(pass.executed_steps)
                .ok_or_else(|| {
                    Error::Unsupported("ResolvedChainedDenoisePlan outer steps overflow".into())
                })?;

            pass.transition_in
                .validate("ResolvedChainedDenoisePlan", idx)?;
            let requested_history = match pass.history_policy {
                DriverHistoryPolicy::Reset => ChainedDenoiseHistoryPolicy::Reset,
                DriverHistoryPolicy::Carry => ChainedDenoiseHistoryPolicy::Carry,
            };
            if idx == 0 {
                validate_pass_history_compatibility(
                    "ResolvedChainedDenoisePlan",
                    0,
                    &pass.transition_in,
                    requested_history,
                    None,
                    pass.geometry,
                    &pass.sampler,
                    &pass.sampler,
                    pass.sampling_convention,
                    pass.sampling_convention,
                    0.0,
                    validated_schedule.entry_sigma(),
                )?;
            } else {
                let prev = &self.passes[idx - 1];
                validate_pass_history_compatibility(
                    "ResolvedChainedDenoisePlan",
                    idx,
                    &pass.transition_in,
                    requested_history,
                    prev.geometry,
                    pass.geometry,
                    &prev.sampler,
                    &pass.sampler,
                    prev.sampling_convention,
                    pass.sampling_convention,
                    prev.schedule.terminal_sigma(),
                    validated_schedule.entry_sigma(),
                )?;
            }
        }

        if self.total_executed_outer_steps != expected_offset {
            return Err(Error::Unsupported(format!(
                "ResolvedChainedDenoisePlan total_executed_outer_steps {} does not match sum of pass steps {}",
                self.total_executed_outer_steps, expected_offset
            )));
        }

        Ok(())
    }

    /// Deserialize a persisted [`ResolvedChainedDenoisePlan`] JSON payload, refusing unknown
    /// schema versions, unknown fields, bare-number seeds, and malformed schedules/offsets/history
    /// invariants (`OPT-6`).
    pub fn from_json_str(json: &str) -> Result<Self> {
        let parsed: Self = serde_json::from_str(json).map_err(|err| {
            Error::Unsupported(format!("invalid ResolvedChainedDenoisePlan JSON: {err}"))
        })?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Map a `(pass_index, pass_local_outer_step)` pair to monotone job-wide [`Progress::Step`]
    /// (`1..=total_executed_outer_steps`, `DEC-19`).
    #[must_use]
    pub fn job_progress(&self, pass_index: usize, pass_local_outer_step: usize) -> Progress {
        let offset = self
            .passes
            .get(pass_index)
            .map_or(0, |p| p.outer_step_offset);
        let total = self.total_executed_outer_steps.max(1);
        let current = (offset + pass_local_outer_step + 1).min(total);
        Progress::Step {
            current: current as u32,
            total: total as u32,
        }
    }
}

/// Resolve a versioned [`ChainedDenoisePassesSpec`] into an immutable [`ResolvedChainedDenoisePlan`],
/// enforcing [`crate::WholeJobWorkLimits::v1`] BEFORE allocating pass/schedule vectors, compiling
/// each pass into [`ScheduleSourceKind::FreshPerPass`], deriving absolute domain-separated seeds,
/// and validating solver-history & transition compatibility (`PIPE-2..4`, `§6.15`, `DEC-3`, `DEC-4`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_chained_denoise_plan(
    context: &str,
    spec: &ChainedDenoisePassesSpec,
    base_seed: u64,
    sample_index: u32,
    request_steps: Option<u32>,
    request_sampler: Option<&str>,
    request_scheduler: Option<&str>,
    request_guidance: Option<f32>,
    defaults: &ChainedDenoisePassDefaults,
    build_full_schedule: impl FnMut(usize, &str, usize) -> Result<Vec<f32>>,
) -> Result<ResolvedChainedDenoisePlan> {
    resolve_chained_denoise_plan_with_limits(
        context,
        spec,
        base_seed,
        sample_index,
        1,
        request_steps,
        request_sampler,
        request_scheduler,
        request_guidance,
        defaults,
        &crate::work_limits::WholeJobWorkLimits::v1(),
        build_full_schedule,
    )
}

/// Resolve a versioned [`ChainedDenoisePassesSpec`] against explicit `sample_count` and
/// [`crate::WholeJobWorkLimits`] BEFORE allocating pass/schedule vectors (`§6.15`, `M10`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_chained_denoise_plan_with_limits(
    context: &str,
    spec: &ChainedDenoisePassesSpec,
    base_seed: u64,
    sample_index: u32,
    sample_count: u32,
    request_steps: Option<u32>,
    request_sampler: Option<&str>,
    request_scheduler: Option<&str>,
    request_guidance: Option<f32>,
    defaults: &ChainedDenoisePassDefaults,
    limits: &crate::work_limits::WholeJobWorkLimits,
    mut build_full_schedule: impl FnMut(usize, &str, usize) -> Result<Vec<f32>>,
) -> Result<ResolvedChainedDenoisePlan> {
    limits.validate_version()?;
    if spec.version != ChainedDenoisePassesSpec::VERSION {
        return Err(Error::Unsupported(format!(
            "{context}: chained_denoise_passes version {} is unsupported (expected {})",
            spec.version,
            ChainedDenoisePassesSpec::VERSION
        )));
    }
    if spec.passes.is_empty() {
        return Err(Error::Unsupported(format!(
            "{context}: chained_denoise_passes must contain at least one pass (omit the feature for a standard single-pass run)"
        )));
    }

    // Pre-allocation whole-job work validation BEFORE allocating BTreeSets or schedule vectors!
    let max_authored_usize = usize::try_from(limits.max_authored_passes).unwrap_or(usize::MAX);
    let supports_guidance = request_guidance.is_some()
        || defaults.guidance.is_some()
        || spec
            .passes
            .iter()
            .take(max_authored_usize)
            .any(|p| p.guidance.is_some() || p.guidance_operator.is_some());
    crate::work_limits::validate_chained_denoise_spec_work(
        spec,
        u64::from(sample_count.max(1)),
        request_steps,
        request_sampler,
        request_guidance,
        defaults.steps,
        &defaults.sampler,
        defaults.guidance,
        supports_guidance,
        false,
        defaults.geometry,
        crate::generator::OutputChannels::Rgb,
        false,
        1,
        &[],
        limits,
    )
    .map_err(|mut refusal| {
        refusal.detail = format!("{context}: {}", refusal.detail);
        Error::WholeJobWorkRefused(refusal)
    })?;

    spec.validate_structure(context)?;
    let convention = PassSamplingConvention::from(defaults.prediction);

    let mut passes: Vec<ResolvedChainedDenoisePass> = Vec::with_capacity(spec.passes.len());
    let mut outer_step_offset = 0usize;

    for (index, entry) in spec.passes.iter().enumerate() {
        let steps = entry.steps.or(request_steps).unwrap_or(defaults.steps);
        if steps == 0 {
            return Err(Error::Unsupported(format!(
                "{context}: pass {index} resolved steps must be >= 1"
            )));
        }
        let denoise = entry.denoise.unwrap_or(DEFAULT_PASS_DENOISE);
        let sampler = entry
            .sampler
            .clone()
            .or_else(|| request_sampler.map(str::to_owned))
            .unwrap_or_else(|| defaults.sampler.clone());
        let scheduler = entry
            .scheduler
            .clone()
            .or_else(|| request_scheduler.map(str::to_owned))
            .unwrap_or_else(|| defaults.scheduler.clone());
        let guidance = entry.guidance.or(request_guidance).or(defaults.guidance);
        if let Some(g) = guidance {
            if !g.is_finite() {
                return Err(Error::Unsupported(format!(
                    "{context}: pass {index} resolved guidance {g} must be finite"
                )));
            }
        }

        let transition_in = entry.resolved_transition(index);
        let estimate_source = if transition_in.requires_clean_estimate() {
            Some(entry.estimate_source.unwrap_or_default())
        } else {
            entry.estimate_source
        };
        let prev_geometry = passes.last().and_then(|p| p.geometry).or(defaults.geometry);
        let geometry = match &transition_in {
            ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                Some((*width, *height))
            }
            ChainedDenoiseTransitionMode::LatentResample { spatial_factor, .. } => {
                match prev_geometry {
                    Some((w, h)) => {
                        let next_w =
                            w.checked_mul(u32::from(spatial_factor.0)).ok_or_else(|| {
                                Error::Unsupported(format!(
                                    "{context}: pass {index} LatentResample width overflow ({w} * {})",
                                    spatial_factor.0
                                ))
                            })?;
                        let next_h =
                            h.checked_mul(u32::from(spatial_factor.1)).ok_or_else(|| {
                                Error::Unsupported(format!(
                                    "{context}: pass {index} LatentResample height overflow ({h} * {})",
                                    spatial_factor.1
                                ))
                            })?;
                        Some((next_w, next_h))
                    }
                    None => None,
                }
            }
            _ => prev_geometry,
        };

        let fresh = resolve_fresh_pass_schedule(
            index,
            steps,
            denoise,
            &scheduler,
            &mut build_full_schedule,
        )?;
        let executed_steps = fresh.schedule.num_steps();

        let requested_history = entry.history.unwrap_or(ChainedDenoiseHistoryPolicy::Reset);
        let history_policy = if let Some(prev) = passes.last() {
            validate_pass_history_compatibility(
                context,
                index,
                &transition_in,
                requested_history,
                prev.geometry,
                geometry,
                &prev.sampler,
                &sampler,
                prev.sampling_convention,
                convention,
                prev.schedule.terminal_sigma(),
                fresh.schedule.entry_sigma(),
            )?
        } else {
            validate_pass_history_compatibility(
                context,
                0,
                &transition_in,
                requested_history,
                None,
                geometry,
                &sampler,
                &sampler,
                convention,
                convention,
                0.0,
                fresh.schedule.entry_sigma(),
            )?
        };

        let seed_policy = entry.seed_policy.unwrap_or_default();
        let pass_seed = chained_pass_seed(base_seed, sample_index, index, seed_policy);
        let renoise_seed = denoise_pass_renoise_seed(pass_seed);

        passes.push(ResolvedChainedDenoisePass {
            pass_index: index,
            pass_role: entry.resolved_role(index),
            steps,
            schedule_steps: fresh.schedule_steps,
            full_schedule_len: fresh.full_schedule_len,
            executed_steps,
            outer_step_offset,
            sampler,
            scheduler,
            denoise,
            guidance,
            guidance_operator: entry.guidance_operator,
            adapters: entry.adapters.clone(),
            schedule: fresh.schedule,
            transition_in,
            estimate_source,
            history_policy,
            seed_policy,
            pass_seed,
            renoise_seed,
            geometry,
            sampling_convention: convention,
            target_streams: entry.target_streams.clone(),
        });

        outer_step_offset = outer_step_offset
            .checked_add(executed_steps)
            .ok_or_else(|| Error::Unsupported(format!("{context}: total outer steps overflow")))?;
    }

    Ok(ResolvedChainedDenoisePlan {
        version: spec.version,
        sc20414_disposition_version: SC20414_DISPOSITION_VERSION,
        base_seed,
        sample_index,
        total_executed_outer_steps: outer_step_offset,
        passes,
    })
}

// =================================================================================================
// Boundary-State Re-noise & Noise-Law Guards (`PIPE-4`)
// =================================================================================================

/// Apply a pass-boundary transition to a typed [`BoundaryState`] over any [`LatentOps`] backend
/// (`PIPE-4`).
///
/// Enforces:
/// - `Start`: accepts `BoundaryState::XSigma` verbatim (zero re-noise on pass 0).
/// - `Continue`: accepts ONLY `BoundaryState::XSigma` verbatim (refuses `CleanEstimate` /
///   `RouteSpecific`).
/// - `Renoise`: accepts ONLY `BoundaryState::CleanEstimate` (refuses `BoundaryState::XSigma` and
///   `BoundaryState::RouteSpecific` to prevent double-noising!), draws independent Gaussian noise
///   from [`chained_pass_renoise_seed`], and blends through [`ModelSampling::noise_scaling_coeffs`]
///   (`(1 - σ)·x0 + σ·ε` for Flow; `x0 + σ·ε` for VE/EDM).
/// - `RouteSupplied`: requires `BoundaryState::RouteSpecific` and passes it through.
/// - `LatentResample` / `PixelRoundTrip`: require a clean estimate and caller-supplied spatial/codec
///   transform (refused here if invoked without a resampler).
pub fn apply_chained_pass_boundary_transition<L: LatentOps>(
    ops: &L,
    ms: &dyn ModelSampling,
    transition: &ChainedDenoiseTransitionMode,
    state: BoundaryState<L::Latent>,
    entry_sigma: f32,
    pass_seed: u64,
    stream: Option<&StreamId>,
) -> Result<BoundaryState<L::Latent>> {
    match transition {
        ChainedDenoiseTransitionMode::Start => match state {
            BoundaryState::XSigma(latent) => Ok(BoundaryState::XSigma(latent)),
            other => Err(Error::Unsupported(format!(
                "chained pass Start transition requires BoundaryState::XSigma, got {}",
                boundary_state_label(&other)
            ))),
        },
        ChainedDenoiseTransitionMode::Continue => match state {
            BoundaryState::XSigma(latent) => Ok(BoundaryState::XSigma(latent)),
            other => Err(Error::Unsupported(format!(
                "chained pass Continue transition requires BoundaryState::XSigma, got {}",
                boundary_state_label(&other)
            ))),
        },
        ChainedDenoiseTransitionMode::Renoise => {
            if !entry_sigma.is_finite() || entry_sigma <= 0.0 {
                return Err(Error::Unsupported(format!(
                    "chained pass Renoise transition requires finite entry_sigma > 0, got {entry_sigma}"
                )));
            }
            let (x0, _source) = state.into_clean_estimate().map_err(|_| {
                Error::Unsupported(
                    "chained pass Renoise transition requires BoundaryState::CleanEstimate; refused noisy BoundaryState::XSigma or route state to prevent double-noising".into(),
                )
            })?;
            let renoise_seed = chained_pass_renoise_seed(pass_seed, stream);
            let noise = ops.randn_like(&x0, renoise_seed, 0)?;
            let (k_noise, k_x0) = ms.noise_scaling_coeffs(entry_sigma);
            let noised = ops.axpy(k_x0, &x0, k_noise, &noise)?;
            Ok(BoundaryState::XSigma(noised))
        }
        ChainedDenoiseTransitionMode::RouteSupplied { route_key } => match state {
            BoundaryState::RouteSpecific { label, state } => {
                Ok(BoundaryState::RouteSpecific { label, state })
            }
            other => Err(Error::Unsupported(format!(
                "chained pass RouteSupplied('{route_key}') requires BoundaryState::RouteSpecific, got {}",
                boundary_state_label(&other)
            ))),
        },
        ChainedDenoiseTransitionMode::LatentResample { .. } => {
            let _ = state.into_clean_estimate().map_err(|_| {
                Error::Unsupported(
                    "chained pass LatentResample requires BoundaryState::CleanEstimate (refused noisy XSigma)".into(),
                )
            })?;
            Err(Error::Unsupported(
                "chained pass LatentResample requires a spatial/temporal resample callback at the pass boundary".into(),
            ))
        }
        ChainedDenoiseTransitionMode::PixelRoundTrip { .. } => {
            let _ = state.into_clean_estimate().map_err(|_| {
                Error::Unsupported(
                    "chained pass PixelRoundTrip requires BoundaryState::CleanEstimate (refused noisy XSigma)".into(),
                )
            })?;
            Err(Error::Unsupported(
                "chained pass PixelRoundTrip requires runner-owned intermediate Decode -> resize -> Encode stages".into(),
            ))
        }
    }
}

/// Apply any [`ChainedDenoiseTransitionMode`] (including spatial [`ChainedDenoiseTransitionMode::LatentResample`]
/// and codec [`ChainedDenoiseTransitionMode::PixelRoundTrip`]) over any [`LatentOps`] backend
/// (`SW-7047`, `PIPE-4`).
///
/// Enforces:
/// - `Start`, `Continue`, `Renoise`, `RouteSupplied`: delegates verbatim to
///   [`apply_chained_pass_boundary_transition`].
/// - `LatentResample { spatial_factor, temporal_factor }`: requires `BoundaryState::CleanEstimate`
///   (refuses noisy `XSigma` to prevent double-noising), invokes `resample`, and then applies
///   [`ChainedDenoiseTransitionMode::Renoise`] via [`ModelSampling::noise_scaling_coeffs`] and
///   [`chained_pass_renoise_seed`].
/// - `PixelRoundTrip { width, height }`: requires `BoundaryState::CleanEstimate` (refuses noisy
///   `XSigma`), invokes `pixel_round_trip` (shared VAE decode -> resize -> VAE re-encode), and then
///   applies [`ChainedDenoiseTransitionMode::Renoise`] at `entry_sigma`.
#[allow(clippy::too_many_arguments)]
pub fn apply_chained_pass_boundary_transition_with<L: LatentOps>(
    ops: &L,
    ms: &dyn ModelSampling,
    transition: &ChainedDenoiseTransitionMode,
    state: BoundaryState<L::Latent>,
    entry_sigma: f32,
    pass_seed: u64,
    stream: Option<&StreamId>,
    resample: impl FnOnce(L::Latent, (u16, u16), u16) -> Result<L::Latent>,
    pixel_round_trip: impl FnOnce(L::Latent, u32, u32) -> Result<L::Latent>,
) -> Result<BoundaryState<L::Latent>> {
    match transition {
        ChainedDenoiseTransitionMode::LatentResample {
            spatial_factor,
            temporal_factor,
        } => {
            if spatial_factor.0 == 0 || spatial_factor.1 == 0 || *temporal_factor == 0 {
                return Err(Error::Unsupported(format!(
                    "chained pass LatentResample requires non-zero factors, got spatial={spatial_factor:?} temporal={temporal_factor}"
                )));
            }
            if !entry_sigma.is_finite() || entry_sigma <= 0.0 {
                return Err(Error::Unsupported(format!(
                    "chained pass LatentResample requires finite entry_sigma > 0, got {entry_sigma}"
                )));
            }
            let (x0, source) = state.into_clean_estimate().map_err(|_| {
                Error::Unsupported(
                    "chained pass LatentResample requires BoundaryState::CleanEstimate (refused noisy XSigma)".into(),
                )
            })?;
            let resampled = resample(x0, *spatial_factor, *temporal_factor)?;
            apply_chained_pass_boundary_transition(
                ops,
                ms,
                &ChainedDenoiseTransitionMode::Renoise,
                BoundaryState::CleanEstimate {
                    latent: resampled,
                    source,
                },
                entry_sigma,
                pass_seed,
                stream,
            )
        }
        ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
            if *width == 0 || *height == 0 {
                return Err(Error::Unsupported(format!(
                    "chained pass PixelRoundTrip requires non-zero dimensions, got {width}x{height}"
                )));
            }
            if !entry_sigma.is_finite() || entry_sigma <= 0.0 {
                return Err(Error::Unsupported(format!(
                    "chained pass PixelRoundTrip requires finite entry_sigma > 0, got {entry_sigma}"
                )));
            }
            let (x0, source) = state.into_clean_estimate().map_err(|_| {
                Error::Unsupported(
                    "chained pass PixelRoundTrip requires BoundaryState::CleanEstimate (refused noisy XSigma)".into(),
                )
            })?;
            let reencoded = pixel_round_trip(x0, *width, *height)?;
            apply_chained_pass_boundary_transition(
                ops,
                ms,
                &ChainedDenoiseTransitionMode::Renoise,
                BoundaryState::CleanEstimate {
                    latent: reencoded,
                    source,
                },
                entry_sigma,
                pass_seed,
                stream,
            )
        }
        _ => apply_chained_pass_boundary_transition(
            ops,
            ms,
            transition,
            state,
            entry_sigma,
            pass_seed,
            stream,
        ),
    }
}

/// Validate a multi-stream pass boundary against a [`StreamBundleSpec`] using [`StreamTransition`]
/// and [`TransitionBoundaryGuard`] (`PIPE-4`).
///
/// Streams omitted from `target_streams` remain explicitly untouched.
pub fn validate_chained_pass_stream_boundary<L>(
    pass: &ResolvedChainedDenoisePass,
    bundle: &StreamBundleSpec,
    stream_states: &[(StreamId, &BoundaryState<L>)],
) -> Result<StreamTransition> {
    let targets = if pass.target_streams.is_empty() {
        bundle.stream_ids()
    } else {
        pass.target_streams.clone()
    };
    let kind = pass
        .transition_in
        .to_stream_transition_kind(pass.schedule.entry_sigma(), 1)?;
    let transition = StreamTransition::new(
        format!("chained_pass_{}_entry", pass.pass_index),
        targets,
        kind,
    )?;
    transition.validate_against_bundle(bundle)?;
    transition.validate_boundary_states(stream_states)?;
    Ok(transition)
}

/// Apply a stream-targeted transition through [`TransitionBoundaryGuard`] for one stream (`PIPE-4`).
pub fn apply_guarded_stream_transition<L, Out>(
    stream: StreamId,
    state: BoundaryState<L>,
    transition: &StreamTransition,
    op: impl FnOnce(BoundaryState<L>) -> Result<BoundaryState<Out>>,
) -> Result<BoundaryState<Out>> {
    TransitionBoundaryGuard::new(stream, state).apply(transition, op)
}

fn boundary_state_label<T>(state: &BoundaryState<T>) -> &'static str {
    match state {
        BoundaryState::XSigma(_) => "BoundaryState::XSigma",
        BoundaryState::CleanEstimate { .. } => "BoundaryState::CleanEstimate",
        BoundaryState::RouteSpecific { .. } => "BoundaryState::RouteSpecific",
    }
}

// =================================================================================================
// Pass-Runner Compilation (`SliceSpec` + `run_driver_slices`) & Persisted Execution Report
// =================================================================================================

/// Compiled pass ready to be executed by [`run_driver_slices`] (`PIPE-2..4`, `PIPE-7`, `DEC-19`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledChainedPass {
    pub pass_index: usize,
    pub pass_role: String,
    pub schedule: ResolvedSchedule,
    pub outer_step_offset: usize,
    pub executed_steps: usize,
    pub sampler: String,
    pub scheduler: String,
    pub denoise: f32,
    pub guidance: Option<f32>,
    pub guidance_operator: Option<GuidanceOperator>,
    pub adapters: Vec<PhaseAdapter>,
    pub transition_in: ChainedDenoiseTransitionMode,
    pub estimate_source: Option<EstimateSource>,
    /// Effective [`EstimateSource`] for exiting this pass at an inter-pass boundary (compiled from
    /// the next pass's `estimate_source` when the next pass requires a clean estimate, `SW-7047`).
    pub exit_estimate_source: Option<EstimateSource>,
    pub history_policy: DriverHistoryPolicy,
    pub seed_policy: ChainedDenoiseSeedPolicy,
    pub pass_seed: u64,
    pub renoise_seed: u64,
    pub geometry: Option<(u32, u32)>,
    /// Packed image spatial pixel stride (`vae_spatial_scale * patch_size`; `None` for audio).
    pub pixel_stride: Option<u32>,
    /// Optional explicit VAE spatial compression scale (`8`, `16`, `32`, ...).
    pub vae_spatial_scale: Option<u32>,
    /// Optional explicit latent spatial patch factor (`2` for 2x2-packed, `1` for unpacked).
    pub patch_size: Option<u32>,
    /// Optional minimum legal spatial dimension for `low_res_start` transitions.
    pub min_dim: Option<u32>,
    pub produced_reference: Option<crate::ProducedReference>,
    pub intra_pass_transitions: Vec<crate::ComposedPhaseTransition>,
    pub slices: Vec<SliceSpec>,
}

impl CompiledChainedPass {
    /// Effective [`EstimateSource`] for the boundary leaving `phase` when
    /// `request_boundary_estimate` is true (`SW-7047`).
    ///
    /// - Inter-pass exit (the last slice of this pass): uses `self.exit_estimate_source` (derived
    ///   from `next_pass.estimate_source`), defaulting to [`EstimateSource::EndpointEvaluation`].
    /// - Intra-pass exit (e.g., `low_res_start` phase 0 -> phase 1 inside pass 0): uses the
    ///   intra-pass `self.estimate_source`, defaulting to [`EstimateSource::EndpointEvaluation`].
    #[must_use]
    pub fn boundary_estimate_source_for_phase(&self, phase: usize) -> EstimateSource {
        let is_last_slice = self.slices.last().is_none_or(|last| last.phase == phase);
        if is_last_slice {
            self.exit_estimate_source
                .unwrap_or(EstimateSource::EndpointEvaluation)
        } else {
            self.estimate_source
                .unwrap_or(EstimateSource::EndpointEvaluation)
        }
    }

    /// Resolve `(patch_size, vae_spatial_scale)` for 2D/packed latent spatial transitions from
    /// propagated pass geometry rather than hardcoded constants (`SW-7047`).
    #[must_use]
    pub fn resolved_packed_geometry(&self) -> (usize, usize) {
        let patch_size = self
            .patch_size
            .unwrap_or_else(|| match self.pixel_stride {
                Some(stride) if stride >= 16 && stride.is_multiple_of(2) => 2,
                Some(_) => 1,
                None => 2,
            })
            .max(1) as usize;
        let vae_spatial_scale = self
            .vae_spatial_scale
            .unwrap_or_else(|| match self.pixel_stride {
                Some(stride) => (stride / (patch_size as u32)).max(1),
                None => 8,
            })
            .max(1) as usize;
        (patch_size, vae_spatial_scale)
    }

    /// Resolve legal spatial quantum (`pixel_stride`) for `low_res_start` transitions.
    #[must_use]
    pub fn resolved_legal_quantum(&self) -> u32 {
        self.pixel_stride.filter(|&s| s > 0).unwrap_or_else(|| {
            let (p, v) = self.resolved_packed_geometry();
            (p * v) as u32
        })
    }

    /// Resolve minimum legal spatial dimension for `low_res_start` transitions.
    #[must_use]
    pub fn resolved_min_dim(&self, low_width: u32, low_height: u32) -> u32 {
        let quantum = self.resolved_legal_quantum().max(1);
        self.min_dim
            .filter(|&m| m > 0)
            .unwrap_or_else(|| low_width.min(low_height).min(256).max(quantum))
    }
}

/// Complete compiled pass-runner plan over a chain of passes (`SW-7045`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainedPassRunnerPlan {
    pub version: u32,
    pub base_seed: u64,
    pub sample_index: u32,
    pub total_executed_outer_steps: usize,
    pub passes: Vec<CompiledChainedPass>,
}

impl ChainedPassRunnerPlan {
    /// Compile a [`ResolvedChainedDenoisePlan`] into ordered [`CompiledChainedPass`] entries with
    /// [`SliceSpec`] sequences consumable by [`run_driver_slices`], validating whole-job work
    /// limits BEFORE allocating pass/slice vectors (`§6.15`).
    pub fn compile_from_resolved(plan: &ResolvedChainedDenoisePlan) -> Result<Self> {
        Self::compile_from_resolved_with_limits(
            plan,
            1,
            &crate::work_limits::WholeJobWorkLimits::v1(),
        )
    }

    /// Defense-in-depth compilation of [`ResolvedChainedDenoisePlan`] against explicit
    /// `sample_count` and [`crate::WholeJobWorkLimits`] BEFORE allocating pass/slice vectors.
    pub fn compile_from_resolved_with_limits(
        plan: &ResolvedChainedDenoisePlan,
        sample_count: u32,
        limits: &crate::work_limits::WholeJobWorkLimits,
    ) -> Result<Self> {
        limits.validate_version()?;
        if plan.passes.is_empty() {
            return Err(Error::Unsupported(
                "ChainedPassRunnerPlan requires at least one pass".into(),
            ));
        }
        crate::work_limits::validate_resolved_chained_plan_work(plan, sample_count, limits)?;
        let mut compiled = Vec::with_capacity(plan.passes.len());
        let last_idx = plan.passes.len() - 1;
        for (idx, pass) in plan.passes.iter().enumerate() {
            let next_needs_clean =
                idx < last_idx && plan.passes[idx + 1].transition_in.requires_clean_estimate();
            let exit_estimate_source =
                next_needs_clean.then(|| plan.passes[idx + 1].estimate_source.unwrap_or_default());
            let slice = SliceSpec {
                pass: pass.pass_index,
                phase: 0,
                span: 0..pass.executed_steps,
                transition: if idx == 0 {
                    SliceTransition::Start
                } else {
                    match pass.transition_in {
                        ChainedDenoiseTransitionMode::Continue => SliceTransition::Continue,
                        ChainedDenoiseTransitionMode::Renoise
                        | ChainedDenoiseTransitionMode::RouteSupplied { .. } => {
                            // After the runner applies the boundary re-noise to produce XSigma,
                            // the pass's fresh schedule begins a new trajectory at step 0.
                            SliceTransition::Start
                        }
                        ChainedDenoiseTransitionMode::LatentResample { .. }
                        | ChainedDenoiseTransitionMode::PixelRoundTrip { .. } => {
                            SliceTransition::Start
                        }
                        ChainedDenoiseTransitionMode::Start => SliceTransition::Start,
                    }
                },
                history: pass.history_policy,
                geometry: pass.geometry,
                request_boundary_estimate: next_needs_clean,
            };
            compiled.push(CompiledChainedPass {
                pass_index: pass.pass_index,
                pass_role: pass.pass_role.clone(),
                schedule: pass.schedule.clone(),
                outer_step_offset: pass.outer_step_offset,
                executed_steps: pass.executed_steps,
                sampler: pass.sampler.clone(),
                scheduler: pass.scheduler.clone(),
                denoise: pass.denoise,
                guidance: pass.guidance,
                guidance_operator: pass.guidance_operator,
                adapters: pass.adapters.clone(),
                transition_in: pass.transition_in.clone(),
                estimate_source: pass.estimate_source,
                exit_estimate_source,
                history_policy: pass.history_policy,
                seed_policy: pass.seed_policy,
                pass_seed: pass.pass_seed,
                renoise_seed: pass.renoise_seed,
                geometry: pass.geometry,
                pixel_stride: None,
                vae_spatial_scale: None,
                patch_size: None,
                min_dim: None,
                produced_reference: None,
                intra_pass_transitions: Vec::new(),
                slices: vec![slice],
            });
        }
        Ok(Self {
            version: plan.version,
            base_seed: plan.base_seed,
            sample_index: plan.sample_index,
            total_executed_outer_steps: plan.total_executed_outer_steps,
            passes: compiled,
        })
    }

    /// Compile a composed [`ComposedRenderPlan`] (including multi-phase pass 0 such as
    /// `low_res_start` + user chain + `hires_fix`) into a [`ChainedPassRunnerPlan`] whose every
    /// pass and phase carries exact [`SliceSpec`]s for [`run_driver_slices`], validating whole-job
    /// work limits BEFORE allocating pass/slice vectors (`§6.15`).
    pub fn compile_from_composed(
        plan: &ComposedRenderPlan,
        base_seed: u64,
        sample_index: u32,
    ) -> Result<Self> {
        Self::compile_from_composed_with_limits(
            plan,
            base_seed,
            sample_index,
            plan.sample_count.max(1),
            &crate::work_limits::WholeJobWorkLimits::v1(),
        )
    }

    /// Defense-in-depth compilation of [`ComposedRenderPlan`] against explicit `sample_count` and
    /// [`crate::WholeJobWorkLimits`] BEFORE allocating pass/slice vectors (`§6.15`).
    pub fn compile_from_composed_with_limits(
        plan: &ComposedRenderPlan,
        base_seed: u64,
        sample_index: u32,
        sample_count: u32,
        limits: &crate::work_limits::WholeJobWorkLimits,
    ) -> Result<Self> {
        limits.validate_version()?;
        if plan.passes.is_empty() {
            return Err(Error::Unsupported(
                "ComposedRenderPlan must contain at least one pass".into(),
            ));
        }
        crate::work_limits::validate_composed_render_plan_work(plan, sample_count, limits)?;
        let mut compiled = Vec::with_capacity(plan.passes.len());
        let mut outer_step_offset = 0usize;
        let last_pass_idx = plan.passes.len() - 1;

        for (idx, pass) in plan.passes.iter().enumerate() {
            let schedule = ResolvedSchedule::new(
                format!("composed_pass_{}_{}", pass.pass_index, pass.pass_role),
                pass.schedule_source,
                pass.sigmas.clone(),
            )?;
            let transition_in = pass.transition_in.clone().unwrap_or(if idx == 0 {
                ChainedDenoiseTransitionMode::Start
            } else if pass.produced_reference.is_some() {
                ChainedDenoiseTransitionMode::PixelRoundTrip {
                    width: pass.target_width,
                    height: pass.target_height,
                }
            } else {
                ChainedDenoiseTransitionMode::Renoise
            });
            let next_needs_clean = idx < last_pass_idx
                && plan.passes[idx + 1]
                    .transition_in
                    .as_ref()
                    .is_none_or(ChainedDenoiseTransitionMode::requires_clean_estimate);
            let exit_estimate_source =
                next_needs_clean.then(|| plan.passes[idx + 1].estimate_source.unwrap_or_default());

            let seed_policy = pass.seed_policy.unwrap_or_default();
            let pass_seed =
                chained_pass_seed(base_seed, sample_index, pass.pass_index, seed_policy);
            let renoise_seed = denoise_pass_renoise_seed(pass_seed);
            let slices = compile_composed_pass_slices(pass, idx, &transition_in, next_needs_clean);
            let pixel_stride = (pass.pixel_stride > 0).then_some(pass.pixel_stride);
            let patch_size =
                pixel_stride.map(|s| if s >= 16 && s.is_multiple_of(2) { 2 } else { 1 });
            let vae_spatial_scale = pixel_stride.zip(patch_size).map(|(s, p)| (s / p).max(1));

            compiled.push(CompiledChainedPass {
                pass_index: pass.pass_index,
                pass_role: pass.pass_role.clone(),
                schedule,
                outer_step_offset,
                executed_steps: pass.executed_steps,
                sampler: pass.sampler.clone(),
                scheduler: pass
                    .scheduler
                    .clone()
                    .unwrap_or_else(|| "normal".to_owned()),
                denoise: pass.denoise,
                guidance: Some(pass.base_guidance),
                guidance_operator: pass.guidance_operator,
                adapters: pass
                    .phases
                    .first()
                    .map(|p| {
                        p.active_adapters
                            .iter()
                            .map(|&(adapter, bits)| PhaseAdapter {
                                adapter,
                                weight: bits.map(f32::from_bits),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
                transition_in,
                estimate_source: pass.estimate_source,
                exit_estimate_source,
                history_policy: pass.history_policy,
                seed_policy,
                pass_seed,
                renoise_seed,
                geometry: (pass.target_width > 0 && pass.target_height > 0)
                    .then_some((pass.target_width, pass.target_height)),
                pixel_stride,
                vae_spatial_scale,
                patch_size,
                min_dim: None,
                produced_reference: pass.produced_reference,
                intra_pass_transitions: pass.transitions.clone(),
                slices,
            });
            outer_step_offset = outer_step_offset
                .checked_add(pass.executed_steps)
                .ok_or_else(|| Error::Unsupported("composed total outer steps overflow".into()))?;
        }

        Ok(Self {
            version: CHAINED_DENOISE_PASSES_SCHEMA_VERSION,
            base_seed,
            sample_index,
            total_executed_outer_steps: outer_step_offset,
            passes: compiled,
        })
    }
}

fn compile_composed_pass_slices(
    pass: &ComposedPassPlan,
    pass_ordinal: usize,
    transition_in: &ChainedDenoiseTransitionMode,
    next_needs_clean: bool,
) -> Vec<SliceSpec> {
    let last_phase = pass.phases.len().saturating_sub(1);
    pass.phases
        .iter()
        .enumerate()
        .map(|(phase_idx, phase)| {
            let has_geom_change = phase_idx > 0
                && (phase.width != pass.phases[phase_idx - 1].width
                    || phase.height != pass.phases[phase_idx - 1].height);
            let next_phase_geom_change = phase_idx < last_phase
                && (pass.phases[phase_idx + 1].width != phase.width
                    || pass.phases[phase_idx + 1].height != phase.height);
            let transition = if phase_idx == 0 {
                if pass_ordinal > 0 && *transition_in == ChainedDenoiseTransitionMode::Continue {
                    SliceTransition::Continue
                } else {
                    SliceTransition::Start
                }
            } else if has_geom_change {
                SliceTransition::Resample
            } else {
                SliceTransition::Continue
            };
            let history = if phase_idx == 0 {
                pass.history_policy
            } else if has_geom_change {
                DriverHistoryPolicy::Reset
            } else {
                DriverHistoryPolicy::Carry
            };
            SliceSpec {
                pass: pass.pass_index,
                phase: phase.phase_index,
                span: phase.first_step..phase.end_step,
                transition,
                history,
                geometry: (phase.width > 0 && phase.height > 0)
                    .then_some((phase.width, phase.height)),
                request_boundary_estimate: next_phase_geom_change
                    || (phase_idx == last_phase && next_needs_clean),
            }
        })
        .collect()
}

/// Persisted execution receipt for one executed pass in a chain (`OPT-6`, `DEC-19`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainedDenoisePassReport {
    pub pass_index: usize,
    pub pass_role: String,
    pub schedule_source: ScheduleSourceKind,
    pub executed_steps: usize,
    pub outer_step_offset: usize,
    pub internal_evaluations: u64,
    pub boundary_evaluations: u64,
    pub sampler: String,
    pub scheduler: String,
    pub denoise: f32,
    pub transition_in: ChainedDenoiseTransitionMode,
    pub history_policy: DriverHistoryPolicy,
    pub history_resets_after_pass: u32,
    pub stochastic_draw_index_after_pass: u64,
    #[serde(with = "u64_decimal_string")]
    pub pass_seed: u64,
    #[serde(with = "u64_decimal_string")]
    pub renoise_seed: u64,
}

/// Complete persisted execution receipt returned by [`execute_chained_pass_plan`] (`OPT-6`, `DEC-19`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainedDenoiseExecutionReport {
    pub recipe_id: String,
    pub version: u32,
    pub sc20414_disposition_version: u32,
    #[serde(with = "u64_decimal_string")]
    pub base_seed: u64,
    pub sample_index: u32,
    pub total_executed_outer_steps: usize,
    pub total_internal_evaluations: u64,
    pub total_boundary_evaluations: u64,
    pub passes: Vec<ChainedDenoisePassReport>,
}

/// Pass lifecycle and boundary hooks supplied to [`execute_chained_pass_plan`] (`PIPE-3`, `PIPE-4`,
/// `PIPE-15`).
pub trait ChainedPassRunnerHooks<L> {
    /// Construct or borrow the [`FamilyDriver`] for `pass`.
    fn driver_for_pass<'a>(
        &'a mut self,
        pass: &CompiledChainedPass,
    ) -> Result<&'a dyn FamilyDriver<L>>;

    /// Apply pass-local state (adapter scales, guidance override) before `pass` runs.
    /// If this fails, [`Self::end_pass`] is STILL invoked so partial state is reverted (`PIPE-15`).
    fn begin_pass(&mut self, _pass: &CompiledChainedPass) -> Result<()> {
        Ok(())
    }

    /// Revert pass-local state after `pass` completes, errors, or cancels (`PIPE-15`).
    fn end_pass(&mut self, _pass: &CompiledChainedPass) -> Result<()> {
        Ok(())
    }

    /// Execute the typed inter-pass boundary transition from `prev_pass` into `next_pass`
    /// (`PIPE-4`).
    fn transition_between_passes(
        &mut self,
        prev_pass: &CompiledChainedPass,
        next_pass: &CompiledChainedPass,
        state: BoundaryState<L>,
    ) -> Result<BoundaryState<L>>;

    /// Optional intra-pass phase boundary hook (e.g. `low_res_start` boundary inside pass 0).
    fn transition_within_pass(
        &mut self,
        _pass: &CompiledChainedPass,
        _slice_idx: usize,
        state: BoundaryState<L>,
        _run_state: &mut DriverRunState,
    ) -> Result<BoundaryState<L>> {
        Ok(state)
    }
}

/// Execute a compiled [`ChainedPassRunnerPlan`] through [`run_driver_slices`] (`SW-7045`).
///
/// Enforces every preserved `sc-20414` and SGA runner invariant:
/// - **Monotone job-wide outer-step progress (`DEC-19`)**: emits `Progress::Step { current: 1..=N,
///   total: N }` where `N = plan.total_executed_outer_steps` (never restarts per pass and never
///   invents outer steps from corrector/boundary sub-evaluations).
/// - **Typed cancellation**: checks `cancel` at every pass boundary and inside every driver slice.
/// - **Request-local cleanup (`PIPE-15`)**: `end_pass` ALWAYS runs even when `begin_pass`,
///   `run_driver_slices`, or cancellation fails; primary error is never masked.
/// - **Explicit solver history (`PIPE-3`)**: `Reset` clears solver history without resetting
///   `DriverRunState::stochastic_draw_index`; `Carry` preserves history only across compatible
///   `Continue` boundaries.
#[allow(clippy::too_many_arguments)]
pub fn execute_chained_pass_plan<L, H: ChainedPassRunnerHooks<L>>(
    plan: &ChainedPassRunnerPlan,
    initial_state: BoundaryState<L>,
    hooks: &mut H,
    cancel: &CancelFlag,
    runs: &[&RenderRun<'_, '_>],
    run_state: &mut DriverRunState,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(BoundaryState<L>, ChainedDenoiseExecutionReport)> {
    run_state.assert_owner_thread()?;
    if plan.passes.is_empty() {
        return Err(Error::Unsupported(
            "execute_chained_pass_plan requires at least one compiled pass".into(),
        ));
    }
    if !runs.is_empty() && runs.len() != plan.passes.len() {
        return Err(Error::Unsupported(format!(
            "execute_chained_pass_plan expected 0 or {} RenderRun(s) matching compiled passes, got {}",
            plan.passes.len(),
            runs.len()
        )));
    }

    let job_total_steps = plan.total_executed_outer_steps.max(1);
    let mut current_state = initial_state;
    let mut pass_reports = Vec::with_capacity(plan.passes.len());

    for (idx, pass) in plan.passes.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        if idx > 0 {
            let prev_pass = &plan.passes[idx - 1];
            // Enforce explicit inter-pass boundary transition (`PIPE-4`).
            current_state = hooks.transition_between_passes(prev_pass, pass, current_state)?;

            // Each pass starts at pass-local outer step 0; clear previous pass's span end while
            // preserving `run_state.history` for `Carry` and `last_geometry` for geometry checks.
            run_state.last_span_end = None;

            // Enforce explicit solver-history rule without resetting RNG coordinates (`PIPE-3`).
            match pass.history_policy {
                DriverHistoryPolicy::Reset => {
                    // When slice 0 enters via `Continue` / `Renoise` / `Resample`,
                    // `DriverRunState::enter_slice` unconditionally performs the single reset
                    // (and `DriverSupport::validate_slice` checks `reset_history` first). For
                    // `SliceTransition::Start`, reset once here so `enter_slice` sees `None`
                    // and never double-counts `history_resets`.
                    let slice0_owns_reset = pass.slices.first().is_some_and(|s| {
                        matches!(
                            s.transition,
                            SliceTransition::Continue
                                | SliceTransition::Renoise
                                | SliceTransition::Resample
                        )
                    });
                    if !slice0_owns_reset {
                        run_state.reset_history();
                    }
                }
                DriverHistoryPolicy::Carry => {
                    if pass.transition_in != ChainedDenoiseTransitionMode::Continue {
                        return Err(Error::Unsupported(format!(
                            "chained pass {}: cannot Carry solver history across {:?}",
                            pass.pass_index, pass.transition_in
                        )));
                    }
                }
            }
        }

        if let Err(err) = hooks.begin_pass(pass) {
            let _ = hooks.end_pass(pass);
            return Err(err);
        }

        let evals_before = run_state.internal_evaluations;
        let boundary_evals_before = run_state.boundary_evaluations;
        let offset = pass.outer_step_offset;
        let pass_run = runs.get(idx).copied();

        // Lift pass-local outer steps into monotone job-wide outer-step progress (`DEC-19`).
        let mut remapped_progress = |p: Progress| match p {
            Progress::Step { current, .. } => {
                let job_current = (offset + current as usize).min(job_total_steps);
                on_progress(Progress::Step {
                    current: job_current as u32,
                    total: job_total_steps as u32,
                });
            }
            other => on_progress(other),
        };
        let mut step_hooks = StepHooks::new(&mut remapped_progress);

        let pass_result = (|| -> Result<BoundaryState<L>> {
            let last_slice_idx = pass.slices.len().saturating_sub(1);
            let mut state = current_state;
            let mut prev_transition_produced_xsigma = false;
            for (slice_idx, slice) in pass.slices.iter().enumerate() {
                let mut effective_slice = slice.clone();
                if prev_transition_produced_xsigma
                    && matches!(
                        effective_slice.transition,
                        SliceTransition::Resample | SliceTransition::Renoise
                    )
                    && matches!(state, BoundaryState::XSigma(_))
                {
                    // `transition_within_pass` already consumed `BoundaryState::CleanEstimate`
                    // (e.g. `low_res_start` unpack -> resize -> repack -> re-noise) and produced
                    // the re-noised `BoundaryState::XSigma` for the next slice. Reset solver
                    // history once without touching RNG coordinates (`PIPE-3`) and enter the slice
                    // as a fresh `SliceTransition::Start` at `effective_slice.span`.
                    run_state.reset_history();
                    effective_slice.transition = SliceTransition::Start;
                }
                prev_transition_produced_xsigma = false;

                let driver = hooks.driver_for_pass(pass)?;
                let out = run_driver_slices(
                    driver,
                    std::iter::once(effective_slice),
                    state,
                    pass.executed_steps,
                    pass.pass_seed,
                    cancel,
                    pass_run,
                    run_state,
                    &mut step_hooks,
                    |_slice_idx, out, _st| Ok(out),
                )?;
                state = if slice_idx < last_slice_idx {
                    if cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let departing_clean = matches!(out, BoundaryState::CleanEstimate { .. });
                    let transitioned =
                        hooks.transition_within_pass(pass, slice_idx, out, run_state)?;
                    prev_transition_produced_xsigma =
                        departing_clean && matches!(transitioned, BoundaryState::XSigma(_));
                    transitioned
                } else {
                    out
                };
            }
            Ok(state)
        })();

        // Request-local cleanup ALWAYS runs; primary error takes precedence (`PIPE-15`).
        let end_res = hooks.end_pass(pass);
        current_state = pass_result?;
        end_res?;

        pass_reports.push(ChainedDenoisePassReport {
            pass_index: pass.pass_index,
            pass_role: pass.pass_role.clone(),
            schedule_source: pass.schedule.source_kind,
            executed_steps: pass.executed_steps,
            outer_step_offset: pass.outer_step_offset,
            internal_evaluations: run_state.internal_evaluations.saturating_sub(evals_before),
            boundary_evaluations: run_state
                .boundary_evaluations
                .saturating_sub(boundary_evals_before),
            sampler: pass.sampler.clone(),
            scheduler: pass.scheduler.clone(),
            denoise: pass.denoise,
            transition_in: pass.transition_in.clone(),
            history_policy: pass.history_policy,
            history_resets_after_pass: run_state.history_resets,
            stochastic_draw_index_after_pass: run_state.stochastic_draw_index,
            pass_seed: pass.pass_seed,
            renoise_seed: pass.renoise_seed,
        });
    }

    let report = ChainedDenoiseExecutionReport {
        recipe_id: CHAINED_DENOISE_PASSES_FEATURE_ID.to_owned(),
        version: plan.version,
        sc20414_disposition_version: SC20414_DISPOSITION_VERSION,
        base_seed: plan.base_seed,
        sample_index: plan.sample_index,
        total_executed_outer_steps: plan.total_executed_outer_steps,
        total_internal_evaluations: run_state.internal_evaluations,
        total_boundary_evaluations: run_state.boundary_evaluations,
        passes: pass_reports,
    };

    Ok((current_state, report))
}

impl fmt::Display for ChainedDenoiseHistoryPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reset => f.write_str("reset"),
            Self::Carry => f.write_str("carry"),
        }
    }
}

// =================================================================================================
// Tier-0 Conformance & Unit Tests (zero weights, zero GPU compute)
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{
        DriverEvaluationKind, DriverRefusalReasons, DriverStepInfo, DriverSupport, SliceInput,
    };
    use crate::multistream::{StreamGeometry, StreamLatentDescriptor, StreamSpec};
    use crate::sampling::{
        build_flow_sigmas, compute_mu, image_seq_len, AlphaSchedule, CpuLatentOps,
        DiscreteModelSampling, EdmModelSampling, FlowModelSampling, TimestepConvention,
    };

    fn flow_schedule(
        _pass_index: usize,
        _scheduler: &str,
        schedule_steps: usize,
    ) -> Result<Vec<f32>> {
        Ok(build_flow_sigmas(
            schedule_steps,
            compute_mu(image_seq_len(512, 512), schedule_steps),
        ))
    }

    /// Weights-free synthetic [`FamilyDriver`] recording every step, seed, history state,
    /// stochastic draw coordinate, and optional fault injection.
    struct MockChainDriver {
        support: DriverSupport,
        sigmas: Vec<f32>,
        fail_at_step: Option<usize>,
        draws_per_step: u64,
    }

    impl MockChainDriver {
        fn new(sigmas: Vec<f32>, carry_history: bool) -> Self {
            Self {
                support: DriverSupport {
                    driver_id: "mock_chain_driver",
                    arbitrary_slice: true,
                    carry_history,
                    reset_history: true,
                    renoise_from_clean: true,
                    geometry_change: true,
                    read_only_boundary_estimate: true,
                    previous_estimate_capture: true,
                    uses_global_rng: false,
                    refusal_reasons: DriverRefusalReasons::default(),
                },
                sigmas,
                fail_at_step: None,
                draws_per_step: 1,
            }
        }
    }

    impl FamilyDriver<Vec<f32>> for MockChainDriver {
        fn support(&self) -> &DriverSupport {
            &self.support
        }

        fn run_slice(
            &self,
            input: SliceInput<'_, Vec<f32>>,
            state: &mut DriverRunState,
            hooks: &mut StepHooks<'_, Vec<f32>>,
        ) -> Result<BoundaryState<Vec<f32>>> {
            self.support.validate_slice(&input, state)?;
            state.enter_slice(&input)?;

            let mut x = match input.state {
                BoundaryState::XSigma(v) => v,
                BoundaryState::CleanEstimate { latent, .. } => latent,
                BoundaryState::RouteSpecific { state, .. } => state,
            };

            let mut carried_sum: f32 = state.history_ref::<f32>().copied().unwrap_or(0.0);

            for step in input.span.clone() {
                if input.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                if self.fail_at_step == Some(step) {
                    return Err(Error::Msg(format!("mock driver fault at step {step}")));
                }
                let sigma = self.sigmas[step];
                let next_sigma = self.sigmas[step + 1];
                let info = DriverStepInfo {
                    pass: input.pass,
                    phase: input.phase,
                    outer_step: step,
                    total_outer_steps: input.total_steps,
                    eval_in_step: 0,
                    kind: DriverEvaluationKind::Trajectory,
                    sigma,
                    next_sigma,
                };
                state.record_evaluation(DriverEvaluationKind::Trajectory);
                for _ in 0..self.draws_per_step {
                    let _draw = state.next_draw_index();
                }
                // Deterministic linear step combining sigma, seed bit, and carried history.
                let seed_bias = ((input.seed & 0xFF) as f32) * 1e-3;
                for v in &mut x {
                    *v = *v * (1.0 - 0.1 * (sigma - next_sigma)) + seed_bias + 0.01 * carried_sum;
                }
                carried_sum += sigma;
                state.record_outer_step(step);
                hooks.emit_progress(&info);
            }

            state.set_history(carried_sum);
            state.finish_slice(input.span.end);

            if input.request_boundary_estimate {
                // Read-only boundary clean estimate: does NOT emit progress or advance draws.
                state.record_evaluation(DriverEvaluationKind::BoundaryEstimate);
                Ok(BoundaryState::CleanEstimate {
                    latent: x,
                    source: EstimateSource::EndpointEvaluation,
                })
            } else {
                Ok(BoundaryState::XSigma(x))
            }
        }
    }

    struct MockChainHooks {
        drivers: Vec<MockChainDriver>,
        ms: FlowModelSampling,
        log: Vec<String>,
        fail_begin_pass: Option<usize>,
        force_noisy_into_renoise: bool,
    }

    impl ChainedPassRunnerHooks<Vec<f32>> for MockChainHooks {
        fn driver_for_pass<'a>(
            &'a mut self,
            pass: &CompiledChainedPass,
        ) -> Result<&'a dyn FamilyDriver<Vec<f32>>> {
            Ok(&self.drivers[pass.pass_index])
        }

        fn begin_pass(&mut self, pass: &CompiledChainedPass) -> Result<()> {
            self.log.push(format!("begin[{}]", pass.pass_index));
            if self.fail_begin_pass == Some(pass.pass_index) {
                return Err(Error::Msg(format!(
                    "begin fault on pass {}",
                    pass.pass_index
                )));
            }
            Ok(())
        }

        fn end_pass(&mut self, pass: &CompiledChainedPass) -> Result<()> {
            self.log.push(format!("end[{}]", pass.pass_index));
            Ok(())
        }

        fn transition_between_passes(
            &mut self,
            _prev_pass: &CompiledChainedPass,
            next_pass: &CompiledChainedPass,
            state: BoundaryState<Vec<f32>>,
        ) -> Result<BoundaryState<Vec<f32>>> {
            self.log
                .push(format!("transition[{}]", next_pass.pass_index));
            let state = if self.force_noisy_into_renoise {
                match state {
                    BoundaryState::CleanEstimate { latent, .. } => BoundaryState::XSigma(latent),
                    other => other,
                }
            } else {
                state
            };
            apply_chained_pass_boundary_transition(
                &CpuLatentOps,
                &self.ms,
                &next_pass.transition_in,
                state,
                next_pass.schedule.entry_sigma(),
                next_pass.pass_seed,
                None,
            )
        }
    }

    #[test]
    fn sc20414_compatibility_disposition_covers_all_legacy_symbols_and_declines_old_executor() {
        // Every critical legacy symbol is explicitly recorded.
        for sym in [
            "DENOISE_PASS_SEED_SALT",
            "DENOISE_PASS_RENOISE_SALT",
            "denoise_pass_schedule_steps",
            "terminal_pass_segment",
            "DEFAULT_PASS_DENOISE",
            "DenoisePass::steps",
            "DenoisePass::sampler",
            "DenoisePass::scheduler",
            "DenoisePass::denoise",
            "DenoisePass::guidance",
            "DenoisePass::adapters",
            "DenoisePassIssue::MutuallyExclusiveWithPhases",
            "MAX_DENOISE_PASSES",
            "execute_denoise_plan / DenoisePassHost",
            "advanced.denoisePasses / denoise_passes_from_json",
            "Progress::Step by total_model_evals",
            "unconditional_renoise_after_pass_0",
        ] {
            let entry = sc20414_disposition_by_symbol(sym)
                .unwrap_or_else(|| panic!("missing sc-20414 disposition entry for {sym}"));
            assert!(!entry.sga_target.is_empty());
            assert!(!entry.rationale.is_empty());
        }
        assert_eq!(
            sc20414_disposition_by_symbol("execute_denoise_plan / DenoisePassHost")
                .unwrap()
                .disposition,
            Sc20414DispositionKind::DeclinedLegacySurface
        );
        assert_eq!(
            sc20414_disposition_by_symbol("advanced.denoisePasses / denoise_passes_from_json")
                .unwrap()
                .disposition,
            Sc20414DispositionKind::DeclinedLegacySurface
        );
    }

    #[test]
    fn comfy_fresh_schedule_math_and_domain_separated_salts_match_sc20414() {
        assert_eq!(denoise_pass_schedule_steps(4, 1.0), 4);
        assert_eq!(denoise_pass_schedule_steps(4, 0.5), 8);
        assert_eq!(denoise_pass_schedule_steps(10, 0.3), 33);
        assert_eq!(denoise_pass_schedule_steps(1, 0.05), 20);
        assert_eq!(denoise_pass_schedule_steps(2, 0.4), 5);

        let sigmas: Vec<f32> = (0..=8).map(|i| 1.0 - i as f32 / 8.0).collect();
        let seg = terminal_pass_segment(&sigmas, 4);
        assert_eq!(seg, &sigmas[4..]);
        assert_eq!(seg.len(), 5);
        assert_eq!(*seg.last().unwrap(), 0.0);

        let short = [0.6_f32, 0.3, 0.0];
        assert_eq!(terminal_pass_segment(&short, 10), &short);

        // Pass 0 sample 0 preserves exact job seed; pass > 0 uses DENOISE_PASS_SEED_SALT.
        assert_eq!(denoise_pass_seed(42, 0), 42);
        assert_eq!(
            chained_pass_seed(42, 0, 0, ChainedDenoiseSeedPolicy::AbsoluteDomainSeparated),
            42
        );
        assert_eq!(
            chained_pass_seed(42, 0, 1, ChainedDenoiseSeedPolicy::AbsoluteDomainSeparated),
            denoise_pass_seed(42, 1)
        );
        assert_eq!(
            chained_pass_seed(42, 0, 2, ChainedDenoiseSeedPolicy::AbsoluteDomainSeparated),
            denoise_pass_seed(42, 2)
        );

        // Multi-sample absolute separation prevents (base=0, sample=1, pass=1) == (base=1, sample=0, pass=1).
        let s_a = chained_pass_seed(0, 1, 1, ChainedDenoiseSeedPolicy::AbsoluteDomainSeparated);
        let s_b = chained_pass_seed(1, 0, 1, ChainedDenoiseSeedPolicy::AbsoluteDomainSeparated);
        assert_ne!(s_a, s_b);

        // Re-noise domain salt separates re-noise from pass seed and across streams.
        let r0 = denoise_pass_renoise_seed(42);
        assert_ne!(r0, 42);
        assert_eq!(chained_pass_renoise_seed(42, None), r0);
        let r_vid = chained_pass_renoise_seed(42, Some(&StreamId::Video));
        let r_aud = chained_pass_renoise_seed(42, Some(&StreamId::Audio));
        assert_ne!(r_vid, r_aud);
        assert_ne!(r_vid, r0);
    }

    #[test]
    fn renoise_transition_refuses_noisy_xsigma_and_distinguishes_flow_vs_ve_edm() {
        let ops = CpuLatentOps;
        let flow = FlowModelSampling::new(TimestepConvention::Sigma);
        let edm = EdmModelSampling::svd();
        let sdxl = DiscreteModelSampling::sdxl(&AlphaSchedule::scaled_linear(1000, 0.00085, 0.012));

        let x = vec![1.5_f32, -0.75, 0.25, 2.0];
        let sigma = 0.4_f32;
        let seed = 12345_u64;

        // PIPE-4: Renoise MUST refuse noisy XSigma to prevent double-noising.
        let err = apply_chained_pass_boundary_transition(
            &ops,
            &flow,
            &ChainedDenoiseTransitionMode::Renoise,
            BoundaryState::XSigma(x.clone()),
            sigma,
            seed,
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("CleanEstimate"),
            "expected CleanEstimate refusal, got: {err}"
        );

        // CleanEstimate succeeds for Flow, EDM, and SDXL Discrete with distinct scaling laws.
        let flow_out = apply_chained_pass_boundary_transition(
            &ops,
            &flow,
            &ChainedDenoiseTransitionMode::Renoise,
            BoundaryState::CleanEstimate {
                latent: x.clone(),
                source: EstimateSource::EndpointEvaluation,
            },
            sigma,
            seed,
            None,
        )
        .unwrap();
        let edm_out = apply_chained_pass_boundary_transition(
            &ops,
            &edm,
            &ChainedDenoiseTransitionMode::Renoise,
            BoundaryState::CleanEstimate {
                latent: x.clone(),
                source: EstimateSource::EndpointEvaluation,
            },
            sigma,
            seed,
            None,
        )
        .unwrap();
        let sdxl_out = apply_chained_pass_boundary_transition(
            &ops,
            &sdxl,
            &ChainedDenoiseTransitionMode::Renoise,
            BoundaryState::CleanEstimate {
                latent: x.clone(),
                source: EstimateSource::EndpointEvaluation,
            },
            sigma,
            seed,
            None,
        )
        .unwrap();

        let eps = ops
            .randn_like(&x, denoise_pass_renoise_seed(seed), 0)
            .unwrap();
        let expected_flow: Vec<f32> = x
            .iter()
            .zip(&eps)
            .map(|(&x0, &e)| (1.0 - sigma) * x0 + sigma * e)
            .collect();
        let expected_ve: Vec<f32> = x.iter().zip(&eps).map(|(&x0, &e)| x0 + sigma * e).collect();

        assert_eq!(flow_out, BoundaryState::XSigma(expected_flow.clone()));
        assert_eq!(edm_out, BoundaryState::XSigma(expected_ve.clone()));
        assert_eq!(sdxl_out, BoundaryState::XSigma(expected_ve.clone()));
        assert_ne!(
            expected_flow, expected_ve,
            "Flow and VE/EDM noise scaling laws must differ for non-zero x0"
        );
    }

    #[test]
    fn explicit_solver_history_rules_refuse_incompatible_carry_and_accept_compatible_continue() {
        // Carry across Renoise -> refused.
        let err = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Renoise,
            ChainedDenoiseHistoryPolicy::Carry,
            Some((512, 512)),
            Some((512, 512)),
            "dpmpp_2m",
            "dpmpp_2m",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Flow,
            0.4,
            0.4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("Reset is mandatory"));

        // Carry across geometry change -> refused.
        let err = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Continue,
            ChainedDenoiseHistoryPolicy::Carry,
            Some((512, 512)),
            Some((1024, 1024)),
            "dpmpp_2m",
            "dpmpp_2m",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Flow,
            0.4,
            0.4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("geometry change"));

        // Carry across solver change -> refused.
        let err = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Continue,
            ChainedDenoiseHistoryPolicy::Carry,
            Some((512, 512)),
            Some((512, 512)),
            "dpmpp_2m",
            "uni_pc",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Flow,
            0.4,
            0.4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("solver change"));

        // Carry across sampling convention change -> refused.
        let err = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Continue,
            ChainedDenoiseHistoryPolicy::Carry,
            Some((512, 512)),
            Some((512, 512)),
            "dpmpp_2m",
            "dpmpp_2m",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Eps,
            0.4,
            0.4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("sampling convention change"));

        // Carry across schedule reset (prev_terminal == 0.0 or next_entry > prev_terminal) -> refused.
        let err = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Continue,
            ChainedDenoiseHistoryPolicy::Carry,
            Some((512, 512)),
            Some((512, 512)),
            "dpmpp_2m",
            "dpmpp_2m",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Flow,
            0.0,
            0.5,
        )
        .unwrap_err();
        assert!(err.to_string().contains("schedule continuation"));

        // Continue + Reset across discontinuous 0.0 -> 1.0 boundary must also be refused
        // (resetting solver history cannot repair evaluating a clean latent as fully noised).
        let err = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Continue,
            ChainedDenoiseHistoryPolicy::Reset,
            Some((512, 512)),
            Some((512, 512)),
            "euler",
            "euler",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Flow,
            0.0,
            1.0,
        )
        .unwrap_err();
        assert!(err.to_string().contains("schedule continuation"));

        // Compatible Continue + same geometry + same solver + same convention + monotone sigma -> Carry!
        let ok = validate_pass_history_compatibility(
            "test",
            1,
            &ChainedDenoiseTransitionMode::Continue,
            ChainedDenoiseHistoryPolicy::Carry,
            Some((512, 512)),
            Some((512, 512)),
            "dpmpp_2m",
            "dpmpp_2m",
            PassSamplingConvention::Flow,
            PassSamplingConvention::Flow,
            0.5,
            0.5,
        )
        .unwrap();
        assert_eq!(ok, DriverHistoryPolicy::Carry);
    }

    #[test]
    fn resolved_plan_persists_u64_seeds_as_decimal_strings_and_rejects_unknown_version() {
        let spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry::new(3, 0.5),
        ]);
        let defaults = ChainedDenoisePassDefaults::new(8, "euler", "normal")
            .with_guidance(3.5)
            .with_geometry(1024, 1024);
        // Full-range u64 above 2^53.
        let base_seed = (1u64 << 55) + 123456789;
        let plan = resolve_chained_denoise_plan(
            "test_route",
            &spec,
            base_seed,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            flow_schedule,
        )
        .unwrap();
        assert_eq!(plan.total_executed_outer_steps, 7);
        assert_eq!(
            plan.passes[0].schedule.source_kind,
            ScheduleSourceKind::FreshPerPass
        );
        assert_eq!(
            plan.passes[1].schedule.source_kind,
            ScheduleSourceKind::FreshPerPass
        );
        assert_eq!(plan.passes[1].schedule_steps, 6); // int(3 / 0.5)
        assert_eq!(plan.passes[1].outer_step_offset, 4);

        let json_val = serde_json::to_value(&plan).unwrap();
        assert!(json_val["base_seed"].is_string());
        assert_eq!(json_val["base_seed"], base_seed.to_string());
        assert!(json_val["passes"][0]["pass_seed"].is_string());
        assert!(json_val["passes"][1]["renoise_seed"].is_string());

        let json_str = serde_json::to_string(&plan).unwrap();
        let roundtripped = ResolvedChainedDenoisePlan::from_json_str(&json_str).unwrap();
        assert_eq!(roundtripped, plan);

        // Unknown higher version is refused with typed error (OPT-6).
        let mut bad_ver = json_val.clone();
        bad_ver["version"] = serde_json::json!(99);
        let err = ResolvedChainedDenoisePlan::from_json_str(&bad_ver.to_string()).unwrap_err();
        assert!(err.to_string().contains("version 99"));

        // Bare JSON number for seed is refused (protects JS > 2^53 precision).
        let mut bad_seed = json_val;
        bad_seed["base_seed"] = serde_json::json!(42);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&bad_seed.to_string()).is_err());
    }

    #[test]
    fn pass_runner_enforces_monotone_outer_progress_history_reset_rng_continuity_cancel_and_cleanup(
    ) {
        let spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry::new(3, 0.5),
        ]);
        let defaults =
            ChainedDenoisePassDefaults::new(8, "euler", "normal").with_geometry(512, 512);
        let resolved = resolve_chained_denoise_plan(
            "test_route",
            &spec,
            77,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            flow_schedule,
        )
        .unwrap();
        let runner_plan = ChainedPassRunnerPlan::compile_from_resolved(&resolved).unwrap();

        let drivers = runner_plan
            .passes
            .iter()
            .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
            .collect();
        let mut hooks = MockChainHooks {
            drivers,
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            log: Vec::new(),
            fail_begin_pass: None,
            force_noisy_into_renoise: false,
        };
        let cancel = CancelFlag::new();
        let mut run_state = DriverRunState::new();
        let mut progress = Vec::new();
        let (final_state, report) = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![0.5, -0.25, 1.0, 0.1]),
            &mut hooks,
            &cancel,
            &[],
            &mut run_state,
            &mut |p| progress.push(p),
        )
        .unwrap();

        assert!(matches!(final_state, BoundaryState::XSigma(_)));
        // DEC-19: monotone job-wide outer-step progress 1..=7 (NOT restarted per pass, NOT 8 with boundary eval).
        let expected_progress: Vec<Progress> = (1..=7)
            .map(|c| Progress::Step {
                current: c,
                total: 7,
            })
            .collect();
        assert_eq!(progress, expected_progress);
        assert_eq!(report.total_executed_outer_steps, 7);
        assert_eq!(report.total_boundary_evaluations, 1);
        assert_eq!(report.total_internal_evaluations, 8); // 4 + 1 boundary + 3
                                                          // PIPE-3: resetting solver history between pass 0 and pass 1 did NOT reset stochastic_draw_index!
        assert_eq!(report.passes[0].stochastic_draw_index_after_pass, 4);
        assert_eq!(report.passes[1].stochastic_draw_index_after_pass, 7);
        assert_eq!(report.passes[0].history_resets_after_pass, 0);
        assert_eq!(report.passes[1].history_resets_after_pass, 1);
        assert_eq!(
            hooks.log,
            vec!["begin[0]", "end[0]", "transition[1]", "begin[1]", "end[1]"]
        );

        // PIPE-4: forcing noisy XSigma into Renoise boundary refuses cleanly.
        let mut bad_hooks = MockChainHooks {
            drivers: runner_plan
                .passes
                .iter()
                .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
                .collect(),
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            log: Vec::new(),
            fail_begin_pass: None,
            force_noisy_into_renoise: true,
        };
        let mut st = DriverRunState::new();
        let err = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![0.5, -0.25, 1.0, 0.1]),
            &mut bad_hooks,
            &cancel,
            &[],
            &mut st,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("CleanEstimate"));

        // PIPE-15: failed begin_pass still invokes end_pass and preserves primary error.
        let mut fail_begin_hooks = MockChainHooks {
            drivers: runner_plan
                .passes
                .iter()
                .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
                .collect(),
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            log: Vec::new(),
            fail_begin_pass: Some(1),
            force_noisy_into_renoise: false,
        };
        let mut st2 = DriverRunState::new();
        let err = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![0.5, -0.25, 1.0, 0.1]),
            &mut fail_begin_hooks,
            &cancel,
            &[],
            &mut st2,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("begin fault on pass 1"));
        assert_eq!(
            fail_begin_hooks.log,
            vec!["begin[0]", "end[0]", "transition[1]", "begin[1]", "end[1]"]
        );

        // Mid-chain cancellation surfaces Error::Canceled and still runs end_pass cleanup.
        let mid_cancel = CancelFlag::new();
        let mut cancel_hooks = MockChainHooks {
            drivers: runner_plan
                .passes
                .iter()
                .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
                .collect(),
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            log: Vec::new(),
            fail_begin_pass: None,
            force_noisy_into_renoise: false,
        };
        let mut st3 = DriverRunState::new();
        let err = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![0.5, -0.25, 1.0, 0.1]),
            &mut cancel_hooks,
            &mid_cancel,
            &[],
            &mut st3,
            &mut |p| {
                if let Progress::Step { current: 5, .. } = p {
                    mid_cancel.cancel();
                }
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Canceled));
        assert_eq!(
            cancel_hooks.log,
            vec!["begin[0]", "end[0]", "transition[1]", "begin[1]", "end[1]"]
        );
    }

    #[test]
    fn multi_stream_boundary_guard_targets_named_streams_and_refuses_unknown_or_noisy() {
        let video_spec = StreamSpec {
            id: StreamId::Video,
            latent_space: StreamLatentDescriptor {
                channels: 16,
                spatial_compression: (8, 8),
                temporal_scale: 4,
                patch_layout: "unpacked".into(),
                normalization: "identity".into(),
            },
            geometry: StreamGeometry::VideoGrid {
                width: 512,
                height: 512,
                latent_frames: 5,
                latent_height: 64,
                latent_width: 64,
                channels: 16,
            },
            token_time_policy: crate::multistream::PerTokenTimePolicy::Uniform,
        };
        let audio_spec = StreamSpec {
            id: StreamId::Audio,
            latent_space: StreamLatentDescriptor::audio(8, 16, "identity"),
            geometry: StreamGeometry::AudioGrid {
                audio_frames: 64,
                mel_bins: 16,
                channels: 8,
                duration_millis: 2000,
            },
            token_time_policy: crate::multistream::PerTokenTimePolicy::Uniform,
        };
        let bundle = StreamBundleSpec::new("av_bundle", vec![video_spec, audio_spec]).unwrap();

        let mut pass1 = ChainedDenoisePassEntry::new(3, 0.5);
        pass1.target_streams = vec![StreamId::Video]; // Audio explicitly untouched!
        let spec = ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(4, 1.0), pass1]);
        let resolved = resolve_chained_denoise_plan(
            "av_route",
            &spec,
            9,
            0,
            None,
            None,
            None,
            None,
            &ChainedDenoisePassDefaults::new(4, "euler", "normal"),
            flow_schedule,
        )
        .unwrap();

        let vid_clean = BoundaryState::CleanEstimate {
            latent: vec![1.0_f32],
            source: EstimateSource::EndpointEvaluation,
        };
        let aud_noisy = BoundaryState::XSigma(vec![2.0_f32]);

        // Valid: targeted Video is CleanEstimate; untargeted Audio stays untouched even if XSigma!
        let tr = validate_chained_pass_stream_boundary(
            &resolved.passes[1],
            &bundle,
            &[(StreamId::Video, &vid_clean), (StreamId::Audio, &aud_noisy)],
        )
        .unwrap();
        assert_eq!(tr.targets, vec![StreamId::Video]);

        // Invalid: targeted Video supplied as noisy XSigma refuses!
        let vid_noisy = BoundaryState::XSigma(vec![1.0_f32]);
        assert!(validate_chained_pass_stream_boundary(
            &resolved.passes[1],
            &bundle,
            &[(StreamId::Video, &vid_noisy), (StreamId::Audio, &aud_noisy)],
        )
        .is_err());

        // Invalid: targeting a stream absent from bundle refuses!
        let mut bad_pass = resolved.passes[1].clone();
        bad_pass.target_streams = vec![StreamId::Named("depth".into())];
        assert!(validate_chained_pass_stream_boundary(
            &bad_pass,
            &bundle,
            &[(StreamId::Video, &vid_clean), (StreamId::Audio, &aud_noisy)],
        )
        .is_err());
    }

    #[test]
    fn continue_carry_and_continue_reset_execute_accurately_for_resolved_and_composed_plans() {
        // Two contiguous half-schedules: pass 0 runs 1.0 -> 0.5 (2 steps), pass 1 continues 0.5 -> 0.0 (2 steps).
        let split_schedules =
            |pass_index: usize, _sched: &str, _steps: usize| -> Result<Vec<f32>> {
                Ok(match pass_index {
                    0 => vec![1.0, 0.75, 0.5],
                    _ => vec![0.5, 0.25, 0.0],
                })
            };

        let make_spec = |history: ChainedDenoiseHistoryPolicy| {
            let mut pass1 = ChainedDenoisePassEntry::new(2, 1.0);
            pass1.transition = Some(ChainedDenoiseTransitionMode::Continue);
            pass1.history = Some(history);
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(2, 1.0), pass1])
        };

        let defaults =
            ChainedDenoisePassDefaults::new(2, "dpmpp_2m", "normal").with_geometry(512, 512);

        // 1. Continue + Carry via compile_from_resolved: succeeds when carry_history=true,
        //    preserves solver history across passes, and fails when carry_history=false.
        let carry_resolved = resolve_chained_denoise_plan(
            "test_route",
            &make_spec(ChainedDenoiseHistoryPolicy::Carry),
            101,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            split_schedules,
        )
        .unwrap();
        let carry_runner = ChainedPassRunnerPlan::compile_from_resolved(&carry_resolved).unwrap();
        assert_eq!(
            carry_runner.passes[1].slices[0].transition,
            SliceTransition::Continue
        );

        let run_with = |plan: &ChainedPassRunnerPlan, carry_history: bool| {
            let mut hooks = MockChainHooks {
                drivers: plan
                    .passes
                    .iter()
                    .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), carry_history))
                    .collect(),
                ms: FlowModelSampling::new(TimestepConvention::Sigma),
                log: Vec::new(),
                fail_begin_pass: None,
                force_noisy_into_renoise: false,
            };
            let cancel = CancelFlag::new();
            let mut state = DriverRunState::new();
            execute_chained_pass_plan(
                plan,
                BoundaryState::XSigma(vec![1.0, 2.0]),
                &mut hooks,
                &cancel,
                &[],
                &mut state,
                &mut |_| {},
            )
        };

        let (carry_out, carry_report) = run_with(&carry_runner, true).unwrap();
        assert_eq!(carry_report.passes[0].history_resets_after_pass, 0);
        assert_eq!(carry_report.passes[1].history_resets_after_pass, 0);
        assert_eq!(carry_report.passes[0].stochastic_draw_index_after_pass, 2);
        assert_eq!(carry_report.passes[1].stochastic_draw_index_after_pass, 4);

        let err = run_with(&carry_runner, false).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
        assert!(
            err.to_string().contains("carrying numerical history"),
            "{err}"
        );

        // 2. Continue + Reset via compile_from_resolved: exact history_resets == 1 (no double-count!),
        //    RNG draws remain continuous (4), and output differs from Carry because carried_sum resets.
        let reset_resolved = resolve_chained_denoise_plan(
            "test_route",
            &make_spec(ChainedDenoiseHistoryPolicy::Reset),
            101,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            split_schedules,
        )
        .unwrap();
        let reset_runner = ChainedPassRunnerPlan::compile_from_resolved(&reset_resolved).unwrap();
        let (reset_out, reset_report) = run_with(&reset_runner, true).unwrap();
        assert_eq!(reset_report.passes[0].history_resets_after_pass, 0);
        assert_eq!(
            reset_report.passes[1].history_resets_after_pass, 1,
            "Continue + Reset must count exactly 1 history reset, never double-counted"
        );
        assert_eq!(reset_report.passes[1].stochastic_draw_index_after_pass, 4);
        assert_ne!(
            carry_out, reset_out,
            "Carry must propagate pass 0 history into pass 1 while Reset clears it"
        );

        // 3. Continue + Carry via compile_from_composed MUST emit SliceTransition::Continue on
        //    pass 1 phase 0 and enforce DriverSupport::carry_history identically.
        let mut p0 = ComposedPassPlan::single_phase(
            0,
            512,
            512,
            16,
            64,
            "dpmpp_2m",
            3.5,
            vec![1.0, 0.75, 0.5],
            None,
        )
        .unwrap();
        p0.transition_in = Some(ChainedDenoiseTransitionMode::Start);
        let mut p1 = ComposedPassPlan::single_phase(
            1,
            512,
            512,
            16,
            64,
            "dpmpp_2m",
            3.5,
            vec![0.5, 0.25, 0.0],
            None,
        )
        .unwrap();
        p1.transition_in = Some(ChainedDenoiseTransitionMode::Continue);
        p1.history_policy = DriverHistoryPolicy::Carry;
        let composed = ComposedRenderPlan {
            route_id: "test_route".into(),
            backend: "mock".into(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: vec![CHAINED_DENOISE_PASSES_FEATURE_ID.into()],
            passes: vec![p0, p1],
        };
        let composed_runner =
            ChainedPassRunnerPlan::compile_from_composed(&composed, 101, 0).unwrap();
        assert_eq!(
            composed_runner.passes[1].slices[0].transition,
            SliceTransition::Continue
        );
        let (composed_out, composed_report) = run_with(&composed_runner, true).unwrap();
        assert_eq!(composed_out, carry_out);
        assert_eq!(composed_report.passes[1].history_resets_after_pass, 0);

        let err = run_with(&composed_runner, false).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
        assert!(
            err.to_string().contains("carrying numerical history"),
            "{err}"
        );
    }

    #[test]
    fn transition_within_pass_executes_between_low_res_start_slices_and_transforms_state() {
        // Pass 0 has 2 slices via low_res_start: 512x512 steps 0..2 -> 1024x1024 steps 2..4.
        // Pass 1 is a user Renoise pass at 1024x1024 steps 0..2.
        let mut pass0 = ComposedPassPlan::single_phase(
            0,
            1024,
            1024,
            16,
            64,
            "euler",
            3.5,
            vec![1.0, 0.75, 0.5, 0.25, 0.0],
            None,
        )
        .unwrap();
        pass0
            .insert_boundary_action(
                2,
                crate::PhaseTransitionAction::CleanEstimateSpatialResizeRenoise {
                    scale_bits: 0.5_f32.to_bits(),
                    from_width: 512,
                    from_height: 512,
                    to_width: 1024,
                    to_height: 1024,
                },
            )
            .unwrap();
        pass0.transition_in = Some(ChainedDenoiseTransitionMode::Start);

        let mut pass1 = ComposedPassPlan::single_phase(
            1,
            1024,
            1024,
            16,
            64,
            "euler",
            3.5,
            vec![0.5, 0.25, 0.0],
            None,
        )
        .unwrap();
        pass1.transition_in = Some(ChainedDenoiseTransitionMode::Renoise);

        let composed = ComposedRenderPlan {
            route_id: "low_res_chain".into(),
            backend: "mock".into(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: vec![
                CHAINED_DENOISE_PASSES_FEATURE_ID.into(),
                "low_res_start".into(),
            ],
            passes: vec![pass0, pass1],
        };
        let runner_plan = ChainedPassRunnerPlan::compile_from_composed(&composed, 55, 0).unwrap();
        assert_eq!(runner_plan.passes[0].slices.len(), 2);
        assert_eq!(runner_plan.passes[0].slices[0].geometry, Some((512, 512)));
        assert!(runner_plan.passes[0].slices[0].request_boundary_estimate);
        assert_eq!(runner_plan.passes[0].slices[1].geometry, Some((1024, 1024)));
        assert_eq!(
            runner_plan.passes[0].slices[1].transition,
            SliceTransition::Resample
        );

        struct IntraPassHooks {
            drivers: Vec<MockChainDriver>,
            ms: FlowModelSampling,
            intra_calls: Vec<(usize, usize, usize)>,
        }

        impl ChainedPassRunnerHooks<Vec<f32>> for IntraPassHooks {
            fn driver_for_pass<'a>(
                &'a mut self,
                pass: &CompiledChainedPass,
            ) -> Result<&'a dyn FamilyDriver<Vec<f32>>> {
                Ok(&self.drivers[pass.pass_index])
            }

            fn transition_between_passes(
                &mut self,
                _prev_pass: &CompiledChainedPass,
                next_pass: &CompiledChainedPass,
                state: BoundaryState<Vec<f32>>,
            ) -> Result<BoundaryState<Vec<f32>>> {
                apply_chained_pass_boundary_transition(
                    &CpuLatentOps,
                    &self.ms,
                    &next_pass.transition_in,
                    state,
                    next_pass.schedule.entry_sigma(),
                    next_pass.pass_seed,
                    None,
                )
            }

            fn transition_within_pass(
                &mut self,
                pass: &CompiledChainedPass,
                slice_idx: usize,
                state: BoundaryState<Vec<f32>>,
                _run_state: &mut DriverRunState,
            ) -> Result<BoundaryState<Vec<f32>>> {
                let (latent, source) = state.into_clean_estimate().map_err(|_| {
                    Error::Unsupported("expected CleanEstimate at low_res_start boundary".into())
                })?;
                self.intra_calls
                    .push((pass.pass_index, slice_idx, latent.len()));
                // Simulate 512x512 -> 1024x1024 upsample by doubling latent length & tagging values.
                let mut upsampled = Vec::with_capacity(latent.len() * 2);
                for v in latent {
                    upsampled.push(v + 10.0);
                    upsampled.push(v + 10.0);
                }
                Ok(BoundaryState::CleanEstimate {
                    latent: upsampled,
                    source,
                })
            }
        }

        let mut hooks = IntraPassHooks {
            drivers: runner_plan
                .passes
                .iter()
                .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
                .collect(),
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            intra_calls: Vec::new(),
        };
        let cancel = CancelFlag::new();
        let mut run_state = DriverRunState::new();
        let (final_state, report) = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![1.0, 2.0]),
            &mut hooks,
            &cancel,
            &[],
            &mut run_state,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(
            hooks.intra_calls,
            vec![(0, 0, 2)],
            "transition_within_pass must run once between pass 0 slice 0 and slice 1"
        );
        let BoundaryState::XSigma(out_vec) = final_state else {
            panic!("expected final XSigma state");
        };
        assert_eq!(
            out_vec.len(),
            4,
            "transformed upsampled latent from transition_within_pass must flow into slice 1 and pass 1"
        );
        assert_eq!(report.total_executed_outer_steps, 6);
        assert_eq!(report.total_boundary_evaluations, 2); // slice 0->1 and pass 0->1
    }

    #[test]
    fn execute_chained_pass_plan_instruments_per_pass_render_runs_and_refuses_mismatch() {
        struct RecordingObserver {
            events: Vec<(bool, crate::MemoryPhase, usize, usize)>,
        }
        impl crate::PhaseObserver for RecordingObserver {
            fn on_enter_phase(
                &mut self,
                phase: crate::MemoryPhase,
                identity: &crate::render::RenderPhaseIdentity,
            ) -> Result<()> {
                self.events
                    .push((true, phase, identity.pass, identity.phase));
                Ok(())
            }
            fn on_leave_phase(&mut self, phase: crate::MemoryPhase) -> Result<()> {
                self.events.push((false, phase, 0, 0));
                Ok(())
            }
        }

        let spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(2, 1.0),
            ChainedDenoisePassEntry::new(2, 0.5),
        ]);
        let defaults =
            ChainedDenoisePassDefaults::new(2, "euler", "normal").with_geometry(512, 512);
        let resolved = resolve_chained_denoise_plan(
            "test_route",
            &spec,
            19,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            flow_schedule,
        )
        .unwrap();
        let runner_plan = ChainedPassRunnerPlan::compile_from_resolved(&resolved).unwrap();

        let desc = crate::ModelDescriptor {
            id: "chain_render_run_fixture",
            backend: "mock",
            family: "test",
            modality: crate::Modality::Image,
            capabilities: crate::Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        let req = crate::GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            ..Default::default()
        };
        let plan0 = crate::RenderPlan::base_image(
            &desc,
            &req,
            crate::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: runner_plan.passes[0].schedule.sigmas().to_vec(),
                executed_steps: 2,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let plan1 = crate::RenderPlan::base_image(
            &desc,
            &req,
            crate::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: runner_plan.passes[1].schedule.sigmas().to_vec(),
                executed_steps: 2,
                capture_sigma: 0.0,
            },
        )
        .unwrap();

        let mut obs0 = RecordingObserver { events: Vec::new() };
        let mut obs1 = RecordingObserver { events: Vec::new() };
        let run0 = RenderRun::with_phase_observer(&plan0, &req.cancel, Some(&mut obs0));
        let run1 = RenderRun::with_phase_observer(&plan1, &req.cancel, Some(&mut obs1));
        run0.encode(|| Ok::<_, Error>(())).unwrap();
        run0.begin_rendering().unwrap();
        run1.encode(|| Ok::<_, Error>(())).unwrap();
        run1.begin_rendering().unwrap();

        // Mismatched runs slice length (1 run for 2 passes) refuses cleanly before mutating state.
        let mut hooks_mismatch = MockChainHooks {
            drivers: runner_plan
                .passes
                .iter()
                .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
                .collect(),
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            log: Vec::new(),
            fail_begin_pass: None,
            force_noisy_into_renoise: false,
        };
        let mut st_bad = DriverRunState::new();
        let err = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![0.5, 0.5]),
            &mut hooks_mismatch,
            &req.cancel,
            &[&run0],
            &mut st_bad,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
        assert!(
            err.to_string().contains("expected 0 or 2 RenderRun"),
            "{err}"
        );

        // Providing one RenderRun per pass instruments both passes cleanly without phase mismatch.
        let mut hooks = MockChainHooks {
            drivers: runner_plan
                .passes
                .iter()
                .map(|p| MockChainDriver::new(p.schedule.sigmas().to_vec(), true))
                .collect(),
            ms: FlowModelSampling::new(TimestepConvention::Sigma),
            log: Vec::new(),
            fail_begin_pass: None,
            force_noisy_into_renoise: false,
        };
        let mut st = DriverRunState::new();
        let (_out, report) = execute_chained_pass_plan(
            &runner_plan,
            BoundaryState::XSigma(vec![0.5, 0.5]),
            &mut hooks,
            &req.cancel,
            &[&run0, &run1],
            &mut st,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(report.total_executed_outer_steps, 4);
        drop((run0, run1));
        assert!(
            obs0.events.iter().any(|&(enter, phase, _, phase_idx)| enter
                && phase == crate::MemoryPhase::Denoise
                && phase_idx == 0),
            "pass 0 RenderRun observer must see Denoise phase 0 entry"
        );
        assert!(
            obs1.events.iter().any(|&(enter, phase, _, phase_idx)| enter
                && phase == crate::MemoryPhase::Denoise
                && phase_idx == 0),
            "pass 1 RenderRun observer must see Denoise phase 0 entry"
        );
    }

    #[test]
    fn explicit_seed_policy_serializes_as_decimal_string_and_refuses_bare_number() {
        let big_seed: u64 = (1u64 << 55) + 7;
        let policy = ChainedDenoiseSeedPolicy::Explicit { seed: big_seed };
        let val = serde_json::to_value(policy).unwrap();
        assert_eq!(val["kind"], "explicit");
        assert!(val["seed"].is_string());
        assert_eq!(val["seed"], big_seed.to_string());

        let roundtripped: ChainedDenoiseSeedPolicy = serde_json::from_value(val).unwrap();
        assert_eq!(roundtripped, policy);

        // Bare JSON number must be refused so > 2^53 seeds cannot silently round in JS.
        let bare = serde_json::json!({ "kind": "explicit", "seed": big_seed });
        assert!(serde_json::from_value::<ChainedDenoiseSeedPolicy>(bare).is_err());
    }

    #[test]
    fn versioned_wire_types_deny_unknown_fields_and_from_json_validates_persisted_plan() {
        // Unknown fields fail closed across wire structs & enums + PhaseAdapter.
        assert!(serde_json::from_str::<ChainedDenoisePassesSpec>(
            r#"{"version":1,"passes":[{"steps":4}],"extra":true}"#
        )
        .is_err());
        assert!(
            serde_json::from_str::<ChainedDenoisePassEntry>(r#"{"steps":4,"unknown_knob":1}"#)
                .is_err()
        );
        assert!(serde_json::from_str::<ChainedDenoiseTransitionMode>(
            r#"{"kind":"renoise","extra":1}"#
        )
        .is_err());
        assert!(serde_json::from_str::<ChainedDenoiseTransitionMode>(
            r#"{"kind":"pixel_round_trip","width":512,"height":512,"extra":1}"#
        )
        .is_err());
        assert!(serde_json::from_str::<ChainedDenoiseSeedPolicy>(
            r#"{"kind":"absolute_domain_separated","extra":1}"#
        )
        .is_err());
        assert!(serde_json::from_str::<ChainedDenoiseSeedPolicy>(
            r#"{"kind":"explicit","seed":"42","extra":1}"#
        )
        .is_err());
        assert!(serde_json::from_str::<PhaseAdapter>(
            r#"{"adapter":0,"weight":0.5,"unexpected":"x"}"#
        )
        .is_err());

        // Build a valid persisted plan and mutate each invariant to prove from_json_str fails closed.
        let spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(3, 1.0),
            ChainedDenoisePassEntry::new(2, 0.5),
        ]);
        let defaults =
            ChainedDenoisePassDefaults::new(4, "euler", "normal").with_geometry(512, 512);
        let plan = resolve_chained_denoise_plan(
            "test_route",
            &spec,
            123,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            flow_schedule,
        )
        .unwrap();
        let valid_val = serde_json::to_value(&plan).unwrap();

        // Unknown top-level / pass-level field.
        let mut extra_top = valid_val.clone();
        extra_top["extra_field"] = serde_json::json!(1);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&extra_top.to_string()).is_err());

        let mut extra_pass = valid_val.clone();
        extra_pass["passes"][0]["extra_field"] = serde_json::json!(1);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&extra_pass.to_string()).is_err());

        // Empty sigmas (would panic in entry_sigma() if unvalidated).
        let mut empty_sigmas = valid_val.clone();
        empty_sigmas["passes"][0]["schedule"]["sigmas"] = serde_json::json!([]);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&empty_sigmas.to_string()).is_err());

        // Non-monotone sigmas.
        let mut bad_mono = valid_val.clone();
        bad_mono["passes"][0]["schedule"]["sigmas"] = serde_json::json!([0.5, 0.9, 0.2, 0.0]);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&bad_mono.to_string()).is_err());

        // Bad sc20414_disposition_version.
        let mut bad_disp = valid_val.clone();
        bad_disp["sc20414_disposition_version"] = serde_json::json!(99);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&bad_disp.to_string()).is_err());

        // Bad outer_step_offset.
        let mut bad_offset = valid_val.clone();
        bad_offset["passes"][1]["outer_step_offset"] = serde_json::json!(999);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&bad_offset.to_string()).is_err());

        // Bad total_executed_outer_steps.
        let mut bad_total = valid_val.clone();
        bad_total["total_executed_outer_steps"] = serde_json::json!(999);
        assert!(ResolvedChainedDenoisePlan::from_json_str(&bad_total.to_string()).is_err());

        // Carry-after-Renoise in persisted JSON.
        let mut carry_after_renoise = valid_val.clone();
        carry_after_renoise["passes"][1]["history_policy"] = serde_json::json!("carry");
        assert!(
            ResolvedChainedDenoisePlan::from_json_str(&carry_after_renoise.to_string()).is_err()
        );

        // NaN in persisted JSON / in-memory plan.
        let mut nan_plan = plan.clone();
        nan_plan.passes[0].guidance = Some(f32::NAN);
        assert!(nan_plan.validate().is_err());
        assert!(ResolvedChainedDenoisePlan::from_json_str(
            &valid_val
                .to_string()
                .replace("\"denoise\":1.0", "\"denoise\":NaN")
        )
        .is_err());

        // Report structs also deny unknown fields.
        let report = ChainedDenoiseExecutionReport {
            recipe_id: CHAINED_DENOISE_PASSES_FEATURE_ID.into(),
            version: CHAINED_DENOISE_PASSES_SCHEMA_VERSION,
            sc20414_disposition_version: SC20414_DISPOSITION_VERSION,
            base_seed: 1,
            sample_index: 0,
            total_executed_outer_steps: 1,
            total_internal_evaluations: 1,
            total_boundary_evaluations: 0,
            passes: vec![ChainedDenoisePassReport {
                pass_index: 0,
                pass_role: "user_pass_0".into(),
                schedule_source: ScheduleSourceKind::FreshPerPass,
                executed_steps: 1,
                outer_step_offset: 0,
                internal_evaluations: 1,
                boundary_evaluations: 0,
                sampler: "euler".into(),
                scheduler: "normal".into(),
                denoise: 1.0,
                transition_in: ChainedDenoiseTransitionMode::Start,
                history_policy: DriverHistoryPolicy::Reset,
                history_resets_after_pass: 0,
                stochastic_draw_index_after_pass: 1,
                pass_seed: 1,
                renoise_seed: 2,
            }],
        };
        let mut rep_val = serde_json::to_value(&report).unwrap();
        rep_val["unexpected"] = serde_json::json!(true);
        assert!(serde_json::from_value::<ChainedDenoiseExecutionReport>(rep_val).is_err());
        let mut pass_rep_val = serde_json::to_value(&report.passes[0]).unwrap();
        pass_rep_val["unexpected"] = serde_json::json!(true);
        assert!(serde_json::from_value::<ChainedDenoisePassReport>(pass_rep_val).is_err());
    }

    #[test]
    fn chained_latent_resample_uses_previous_pass_geometry_and_checks_overflow() {
        let mut pass1 = ChainedDenoisePassEntry::new(2, 0.5);
        pass1.transition = Some(ChainedDenoiseTransitionMode::PixelRoundTrip {
            width: 1024,
            height: 1024,
        });
        let mut pass2 = ChainedDenoisePassEntry::new(2, 0.5);
        pass2.transition = Some(ChainedDenoiseTransitionMode::LatentResample {
            spatial_factor: (2, 2),
            temporal_factor: 1,
        });
        let spec =
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(2, 1.0), pass1, pass2]);
        let defaults =
            ChainedDenoisePassDefaults::new(2, "euler", "normal").with_geometry(512, 512);
        let resolved = resolve_chained_denoise_plan(
            "test_route",
            &spec,
            42,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            flow_schedule,
        )
        .unwrap();
        assert_eq!(resolved.passes[0].geometry, Some((512, 512)));
        assert_eq!(resolved.passes[1].geometry, Some((1024, 1024)));
        assert_eq!(
            resolved.passes[2].geometry,
            Some((2048, 2048)),
            "LatentResample must multiply prior pass geometry (1024x1024 -> 2048x2048)"
        );

        // Overflow refuses pre-allocation with typed WholeJobWorkOverflow instead of wrapping/panicking.
        let mut overflow_pass = ChainedDenoisePassEntry::new(2, 0.5);
        overflow_pass.transition = Some(ChainedDenoiseTransitionMode::LatentResample {
            spatial_factor: (2, 1),
            temporal_factor: 1,
        });
        let overflow_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(2, 1.0),
            overflow_pass,
        ]);
        let huge_defaults =
            ChainedDenoisePassDefaults::new(2, "euler", "normal").with_geometry(u32::MAX, 512);
        let err = resolve_chained_denoise_plan(
            "test_route",
            &overflow_spec,
            42,
            0,
            None,
            None,
            None,
            None,
            &huge_defaults,
            flow_schedule,
        )
        .unwrap_err();
        assert_eq!(
            err.whole_job_work_refusal().unwrap().code,
            crate::WholeJobWorkIssueCode::WholeJobWorkOverflow
        );
        assert!(err.to_string().contains("overflow"), "{err}");
    }

    #[test]
    fn validate_chained_pass_stream_boundary_preserves_unclamped_ve_edm_sigma() {
        let video_spec = StreamSpec {
            id: StreamId::Video,
            latent_space: StreamLatentDescriptor {
                channels: 4,
                spatial_compression: (8, 8),
                temporal_scale: 1,
                patch_layout: "unpacked".into(),
                normalization: "identity".into(),
            },
            geometry: StreamGeometry::VideoGrid {
                width: 512,
                height: 512,
                latent_frames: 1,
                latent_height: 64,
                latent_width: 64,
                channels: 4,
            },
            token_time_policy: crate::multistream::PerTokenTimePolicy::Uniform,
        };
        let bundle = StreamBundleSpec::new("sdxl_ve", vec![video_spec]).unwrap();

        let spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(2, 1.0),
            ChainedDenoisePassEntry::new(2, 1.0),
        ]);
        let defaults = ChainedDenoisePassDefaults::new(2, "euler", "karras")
            .with_prediction(PredictionType::Eps);
        let resolved = resolve_chained_denoise_plan(
            "sdxl_ve_route",
            &spec,
            7,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            |_pass, _sched, _steps| Ok(vec![14.6, 5.0, 0.0]),
        )
        .unwrap();

        let clean = BoundaryState::CleanEstimate {
            latent: vec![1.0_f32],
            source: EstimateSource::EndpointEvaluation,
        };
        let tr = validate_chained_pass_stream_boundary(
            &resolved.passes[1],
            &bundle,
            &[(StreamId::Video, &clean)],
        )
        .unwrap();
        assert_eq!(tr.kind, StreamTransitionKind::Renoise { sigma: 14.6 });
    }

    #[test]
    fn sw7046_compile_defense_in_depth_and_sc20414_disposition_points_to_v1_limits() {
        let entry = sc20414_disposition_by_symbol("MAX_DENOISE_PASSES").unwrap();
        assert!(
            entry.sga_target.contains("WholeJobWorkLimits::v1"),
            "MAX_DENOISE_PASSES disposition should reference WholeJobWorkLimits::v1, got {}",
            entry.sga_target
        );

        let spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry::new(4, 0.5),
        ]);
        let defaults = ChainedDenoisePassDefaults::new(4, "euler", "normal").with_guidance(5.0);
        let resolved = resolve_chained_denoise_plan(
            "test_route",
            &spec,
            11,
            0,
            None,
            None,
            None,
            None,
            &defaults,
            flow_schedule,
        )
        .unwrap();

        // Defense-in-depth in compile_from_resolved_with_limits refuses over-cap plan before slice alloc.
        let tight = crate::WholeJobWorkLimits {
            max_executed_outer_steps: 7,
            ..crate::WholeJobWorkLimits::v1()
        };
        let err = ChainedPassRunnerPlan::compile_from_resolved_with_limits(&resolved, 1, &tight)
            .unwrap_err();
        assert_eq!(
            err.whole_job_work_refusal().unwrap().code,
            crate::WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded
        );
    }

    #[test]
    fn sw7047_boundary_transition_with_guards_clean_estimate_and_scales_flow_vs_ve() {
        use crate::sampling::{
            CpuLatentOps, EdmModelSampling, FlowModelSampling, PredictionType, TimestepConvention,
        };

        let ops = CpuLatentOps;
        let flow = FlowModelSampling::new(TimestepConvention::Sigma);
        let edm = EdmModelSampling::new(PredictionType::V, 0.002, 700.0, 1.0);

        let clean = BoundaryState::CleanEstimate {
            latent: vec![2.0_f32; 4],
            source: EstimateSource::EndpointEvaluation,
        };
        let noisy = BoundaryState::XSigma(vec![2.0_f32; 4]);

        // CleanEstimate guard refuses noisy XSigma on Renoise, LatentResample, and PixelRoundTrip.
        for mode in [
            ChainedDenoiseTransitionMode::Renoise,
            ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor: (2, 2),
                temporal_factor: 1,
            },
            ChainedDenoiseTransitionMode::PixelRoundTrip {
                width: 1024,
                height: 1024,
            },
        ] {
            let err = apply_chained_pass_boundary_transition_with(
                &ops,
                &flow,
                &mode,
                noisy.clone(),
                0.5,
                42,
                None,
                |lat, _, _| Ok(lat),
                |lat, _, _| Ok(lat),
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("CleanEstimate"),
                "mode {mode:?} should refuse noisy XSigma: {err}"
            );
        }

        // Flow vs VE/VP noise scaling produce distinct formulas for the same pass seed & sigma.
        let flow_out = apply_chained_pass_boundary_transition_with(
            &ops,
            &flow,
            &ChainedDenoiseTransitionMode::Renoise,
            clean.clone(),
            0.5,
            42,
            None,
            |lat, _, _| Ok(lat),
            |lat, _, _| Ok(lat),
        )
        .unwrap();
        let edm_out = apply_chained_pass_boundary_transition_with(
            &ops,
            &edm,
            &ChainedDenoiseTransitionMode::Renoise,
            clean.clone(),
            0.5,
            42,
            None,
            |lat, _, _| Ok(lat),
            |lat, _, _| Ok(lat),
        )
        .unwrap();
        let (BoundaryState::XSigma(f_vals), BoundaryState::XSigma(v_vals)) = (flow_out, edm_out)
        else {
            panic!("Renoise must emit XSigma");
        };
        assert_ne!(f_vals, v_vals, "Flow and VE/EDM scaling must differ");

        // LatentResample and PixelRoundTrip invoke their callbacks before re-noising.
        let mut resampled = false;
        let out_lr = apply_chained_pass_boundary_transition_with(
            &ops,
            &flow,
            &ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor: (2, 2),
                temporal_factor: 1,
            },
            clean.clone(),
            0.4,
            99,
            None,
            |lat, sf, tf| {
                resampled = true;
                assert_eq!(sf, (2, 2));
                assert_eq!(tf, 1);
                Ok(lat.into_iter().map(|v| v * 0.5).collect())
            },
            |_, _, _| panic!("pixel_round_trip must not be called for LatentResample"),
        )
        .unwrap();
        assert!(resampled);
        assert!(matches!(out_lr, BoundaryState::XSigma(_)));

        let mut pixel_rt = false;
        let out_pr = apply_chained_pass_boundary_transition_with(
            &ops,
            &flow,
            &ChainedDenoiseTransitionMode::PixelRoundTrip {
                width: 1024,
                height: 768,
            },
            clean,
            0.35,
            100,
            None,
            |_, _, _| panic!("resample must not be called for PixelRoundTrip"),
            |lat, w, h| {
                pixel_rt = true;
                assert_eq!((w, h), (1024, 768));
                Ok(lat)
            },
        )
        .unwrap();
        assert!(pixel_rt);
        assert!(matches!(out_pr, BoundaryState::XSigma(_)));

        // Continue passes XSigma through untouched.
        let cont = apply_chained_pass_boundary_transition_with(
            &ops,
            &flow,
            &ChainedDenoiseTransitionMode::Continue,
            noisy.clone(),
            0.5,
            42,
            None,
            |_, _, _| panic!("resample unused"),
            |_, _, _| panic!("pixel_round_trip unused"),
        )
        .unwrap();
        assert_eq!(cont, noisy);
    }
}
