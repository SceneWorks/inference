//! Projection of backend-aware [`super::IosPricing`] windows onto `gen-core`'s unified
//! [`crate::gen_core::RequestLiveSetPlan`] (`MEM-6` / `SW-7015`).

use std::collections::BTreeMap;

use crate::gen_core::{
    ComponentLifetimes, MemoryBudgetDomain, MemoryGeometry, MemoryPhase, PhaseOperationLiveSet,
    PricedAllocation, RequestLiveSetPlan, ResidencyPhaseKind, Result, StreamPhaseGeometry,
};

use super::{IosPhase, IosPricing, IosWindowPrice};

/// Map [`IosPhase`] onto `gen-core`'s [`MemoryPhase`] and deterministic `pass_index` ordering.
pub const fn ios_phase_to_memory_phase(phase: IosPhase) -> (MemoryPhase, usize) {
    match phase {
        IosPhase::Load => (MemoryPhase::Conditioning, 0),
        IosPhase::Conditioning => (MemoryPhase::Conditioning, 1),
        IosPhase::Encode => (MemoryPhase::Conditioning, 2),
        IosPhase::Denoise => (MemoryPhase::Denoise, 3),
        IosPhase::Decode => (MemoryPhase::Decode, 4),
    }
}

/// Recover [`IosPhase`] from the `pass_index` recorded by [`project_ios_pricing_to_live_set_plan`],
/// falling back to `MemoryPhase`.
pub const fn ios_phase_from_pass(phase: MemoryPhase, pass_index: usize) -> IosPhase {
    match (phase, pass_index) {
        (MemoryPhase::Conditioning, 0) => IosPhase::Load,
        (MemoryPhase::Conditioning, 1) => IosPhase::Conditioning,
        (MemoryPhase::Conditioning, 2) => IosPhase::Encode,
        (MemoryPhase::Denoise, _) => IosPhase::Denoise,
        (MemoryPhase::Decode, _) => IosPhase::Decode,
        (MemoryPhase::Conditioning, _) => IosPhase::Conditioning,
    }
}

/// Map [`IosPhase`] onto `gen-core`'s [`ResidencyPhaseKind`] for [`ComponentLifetimes`] queries.
pub const fn ios_phase_to_residency_phase(phase: IosPhase) -> ResidencyPhaseKind {
    match phase {
        IosPhase::Load | IosPhase::Conditioning => ResidencyPhaseKind::PromptEncode,
        IosPhase::Encode => ResidencyPhaseKind::ConditioningEncode,
        IosPhase::Denoise => ResidencyPhaseKind::Denoise,
        IosPhase::Decode => ResidencyPhaseKind::Decode,
    }
}

/// Project an [`IosPricing`] receipt into a canonical [`RequestLiveSetPlan`] in
/// [`MemoryBudgetDomain::UnifiedMemory`], attributing resident weights through declared
/// [`ComponentLifetimes`] (when supplied) while preserving exact byte-for-byte window and phase
/// peaks (`plan.unified_peak_bytes() == pricing.peak_bytes()`).
pub fn project_ios_pricing_to_live_set_plan(
    pricing: &IosPricing,
    provider_id: &str,
    geometry: MemoryGeometry,
    lifetimes: Option<&ComponentLifetimes>,
) -> Result<RequestLiveSetPlan> {
    let stream_geo = StreamPhaseGeometry::image(
        provider_id,
        geometry.width,
        geometry.height,
        geometry.batch.max(1),
    );
    let mut operations = Vec::new();
    let emit_window = |idx: usize,
                       phase: IosPhase,
                       class: Option<&str>,
                       label: &str,
                       resident_bytes: u64,
                       held_bytes: u64,
                       scratch_bytes: u64,
                       ops: &mut Vec<PhaseOperationLiveSet>| {
        let (memory_phase, pass_index) = ios_phase_to_memory_phase(phase);
        let live_id = lifetimes
            .map(|lt| lt.components_live_in_phase(ios_phase_to_residency_phase(phase)))
            .and_then(|mut ids| {
                if ids.is_empty() {
                    None
                } else {
                    Some(ids.remove(0))
                }
            })
            .unwrap_or_else(|| format!("ios:{}:resident", phase.as_key()));
        let operation_id = class
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("ios:{}:{provider_id}:{idx}:{label}", phase.as_key()));
        let resident_weights = vec![PricedAllocation::new(
            format!("{live_id}:w{idx}"),
            MemoryBudgetDomain::UnifiedMemory,
            resident_bytes,
        )];
        let retained_state = if held_bytes > 0 {
            vec![PricedAllocation::new(
                format!("ios:{}:held:w{idx}", phase.as_key()),
                MemoryBudgetDomain::UnifiedMemory,
                held_bytes,
            )]
        } else {
            Vec::new()
        };
        let concurrent_stream_activations = if scratch_bytes > 0 {
            vec![PricedAllocation::new(
                format!("ios:{}:scratch:{label}:w{idx}", phase.as_key()),
                MemoryBudgetDomain::UnifiedMemory,
                scratch_bytes,
            )]
        } else {
            Vec::new()
        };
        ops.push(PhaseOperationLiveSet {
            operation_id,
            phase: memory_phase,
            pass_index,
            phase_index: idx,
            stream_geometries: vec![stream_geo.clone()],
            resident_weights,
            resident_overlays: Vec::new(),
            concurrent_stream_activations,
            joint_workspaces: Vec::new(),
            retained_state,
            evidence_peak: None,
        });
    };

    if pricing.windows.is_empty() {
        for (idx, p) in pricing.phases.iter().enumerate() {
            emit_window(
                idx,
                p.phase,
                None,
                &p.binding,
                p.resident_bytes,
                0,
                p.scratch_bytes,
                &mut operations,
            );
        }
    } else {
        for (idx, w) in pricing.windows.iter().enumerate() {
            let IosWindowPrice {
                phase,
                class,
                label,
                resident_bytes,
                held_bytes,
                scratch_bytes,
                ..
            } = w;
            emit_window(
                idx,
                *phase,
                class.as_deref(),
                label,
                *resident_bytes,
                *held_bytes,
                *scratch_bytes,
                &mut operations,
            );
        }
        // When a provider explicitly collapses multiple non-coincident windows into a conservative
        // phase envelope (e.g. `resident = max(R_i)`, `scratch = max(S_i)` > `max(R_i + S_i)`),
        // preserve both every coincident window AND that conservative phase envelope so plan peaks
        // and phase pressures match the declared `IosPricing` envelope byte-for-byte.
        for p in &pricing.phases {
            let max_window_peak = pricing
                .windows
                .iter()
                .filter(|w| w.phase == p.phase)
                .map(IosWindowPrice::logical_peak_bytes)
                .max();
            if max_window_peak.is_none_or(|w_peak| p.peak_bytes() > w_peak) {
                let idx = operations.len();
                emit_window(
                    idx,
                    p.phase,
                    None,
                    &format!("phase_envelope:{}", p.binding),
                    p.resident_bytes,
                    0,
                    p.scratch_bytes,
                    &mut operations,
                );
            }
        }
    }

    Ok(RequestLiveSetPlan {
        operations,
        transitions: Vec::new(),
    })
}

/// Extract per-[`IosPhase`] peak pressure directly from a projected [`RequestLiveSetPlan`],
/// validating that every active [`IosPhase`] is accounted for and zero-pressure phases remain
/// refused identically to `engineering::pressure`.
pub fn ios_phase_pressures_from_plan(
    pricing: &IosPricing,
    plan: &RequestLiveSetPlan,
) -> std::result::Result<BTreeMap<IosPhase, u64>, String> {
    let mut max_by_phase: BTreeMap<IosPhase, u64> = BTreeMap::new();
    for op in &plan.operations {
        let ios_phase = ios_phase_from_pass(op.phase, op.pass_index);
        let peak = op
            .operation_peak_bytes(MemoryBudgetDomain::UnifiedMemory)
            .map_err(|e| e.to_string())?;
        max_by_phase
            .entry(ios_phase)
            .and_modify(|existing| *existing = (*existing).max(peak))
            .or_insert(peak);
    }
    let mut out = BTreeMap::new();
    for phase in IosPhase::ALL {
        let phase_count = pricing.phases.iter().filter(|p| p.phase == phase).count();
        if phase_count > 1 {
            return Err("engineering estimate has duplicate phase summaries".into());
        }
        if phase_count == 0 {
            if pricing.absent_phases.contains_key(&phase) {
                continue;
            }
            return Err(format!(
                "engineering estimate has an unaccounted {} phase",
                phase.as_key()
            ));
        }
        match max_by_phase.get(&phase).copied() {
            Some(bytes) if bytes > 0 => {
                out.insert(phase, bytes);
            }
            Some(_) => return Err("invalid/overflowing phase pressure".into()),
            None => {
                return Err(format!(
                    "engineering estimate has an unaccounted {} phase",
                    phase.as_key()
                ))
            }
        }
    }
    Ok(out)
}
