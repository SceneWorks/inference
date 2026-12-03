//! Shared request/phase envelope pricing from family [`super::IosQuantumProgram`] declarations
//! directly into `gen-core`'s [`crate::gen_core::RequestLiveSetPlan`] (`MEM-6` / `SW-7015`).

use std::collections::BTreeMap;

use crate::gen_core::{
    partition_ios_phase_weights, sum_deduplicated_live_bytes, ComponentLifetimes,
    EvidencePeakBasis, MemoryBudgetDomain, MemoryGeometry, MemoryPhase, MemoryProviderContract,
    PhaseOperationLiveSet, PricedAllocation, RequestLiveSetPlan, ResidencyPhaseKind, Result,
    StreamPhaseGeometry,
};

use super::{IosPhase, IosPricing, IosQuantumProgram};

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

/// Recover [`IosPhase`] from the `pass_index` recorded by [`build_request_live_set_plan`],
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

/// Assemble the compatibility/native-bounder [`IosPricing`] summary from a family-declared
/// [`IosQuantumProgram`]. Family crates emit [`IosQuantumProgram`] and never assemble [`IosPricing`]
/// directly (`MEM-6`).
pub fn assemble_ios_pricing(program: &IosQuantumProgram) -> IosPricing {
    let mut pricing = IosPricing::default();
    for window in &program.windows {
        pricing.take_window(window.to_window_price());
    }
    for (phase, cons) in &program.conservative_phases {
        if let Some(entry) = pricing.phases.iter_mut().find(|p| p.phase == *phase) {
            entry.resident_bytes = cons.resident_bytes;
            entry.scratch_bytes = cons.scratch_bytes;
            entry.binding = cons.binding.clone();
        } else {
            pricing.phases.push(super::IosPhasePrice {
                phase: *phase,
                resident_bytes: cons.resident_bytes,
                scratch_bytes: cons.scratch_bytes,
                binding: cons.binding.clone(),
            });
            pricing.phases.sort_by_key(|p| p.phase);
        }
    }
    pricing.absent_phases = program.absent_phases.clone();
    pricing
}

/// Distribute `structural_bytes` across every component declared live in `phase`, using
/// `contract.asset_facts` proportions when available and positive, otherwise splitting cleanly
/// across all live component IDs (never dumping 100% onto `ids.remove(0)`).
fn allocate_phase_resident_weights(
    phase: IosPhase,
    structural_bytes: u64,
    contract: Option<&MemoryProviderContract>,
    lifetimes: &ComponentLifetimes,
    window_index: usize,
) -> Vec<PricedAllocation> {
    if phase == IosPhase::Load {
        return if structural_bytes > 0 {
            vec![PricedAllocation::new(
                format!("ios:load:resident:w{window_index}"),
                MemoryBudgetDomain::UnifiedMemory,
                structural_bytes,
            )]
        } else {
            Vec::new()
        };
    }

    let residency_phase = ios_phase_to_residency_phase(phase);
    let ids = lifetimes.components_live_in_phase(residency_phase);
    if ids.is_empty() {
        return if structural_bytes > 0 {
            vec![PricedAllocation::new(
                format!("ios:{}:resident:w{window_index}", phase.as_key()),
                MemoryBudgetDomain::UnifiedMemory,
                structural_bytes,
            )]
        } else {
            Vec::new()
        };
    }

    if structural_bytes == 0 {
        return ids
            .into_iter()
            .map(|id| {
                PricedAllocation::new(
                    format!("{id}:w{window_index}"),
                    MemoryBudgetDomain::UnifiedMemory,
                    0,
                )
            })
            .collect();
    }

    let weighted = contract.map(|c| partition_ios_phase_weights(c, lifetimes, residency_phase));
    if let Some(allocs) = weighted {
        let total: u64 = allocs.iter().map(|a| a.bytes).sum();
        if total > 0 && allocs.len() == ids.len() {
            let mut scaled_sum = 0_u64;
            let mut out: Vec<PricedAllocation> = allocs
                .into_iter()
                .map(|alloc| {
                    let bytes = ((alloc.bytes as u128).saturating_mul(structural_bytes as u128)
                        / total as u128) as u64;
                    scaled_sum = scaled_sum.saturating_add(bytes);
                    PricedAllocation::new(
                        format!("{}:w{window_index}", alloc.id),
                        MemoryBudgetDomain::UnifiedMemory,
                        bytes,
                    )
                })
                .collect();
            if scaled_sum < structural_bytes {
                let rem = structural_bytes - scaled_sum;
                // Spread remainder 1 byte at a time across non-zero slots (or first slots).
                let n = out.len() as u64;
                if rem <= n {
                    for slot in out.iter_mut().take(rem as usize) {
                        slot.bytes = slot.bytes.saturating_add(1);
                    }
                } else if let Some(first) = out.first_mut() {
                    first.bytes = first.bytes.saturating_add(rem);
                }
            }
            return out;
        }
    }

    // Equal integer partition when asset_facts does not differentiate the live IDs.
    let count = ids.len() as u64;
    let q = structural_bytes / count;
    let r = structural_bytes % count;
    ids.into_iter()
        .enumerate()
        .map(|(i, id)| {
            let bytes = q + u64::from((i as u64) < r);
            PricedAllocation::new(
                format!("{id}:w{window_index}"),
                MemoryBudgetDomain::UnifiedMemory,
                bytes,
            )
        })
        .collect()
}

/// Conservative zero-allocation upper bound on the heap bytes owned by a [`RequestLiveSetPlan`]
/// built from `program`, billed BEFORE allocating operation vectors or strings during guarded iOS
/// admission (`MEM-6` / `SW-7015`).
pub fn estimate_request_live_set_plan_bytes(
    program: &IosQuantumProgram,
    provider_id: &str,
    contract: Option<&MemoryProviderContract>,
    lifetimes: &ComponentLifetimes,
) -> u64 {
    let op_count = if program.windows.is_empty() {
        program.conservative_phases.len()
    } else {
        program.windows.len()
    };
    let max_live_components = lifetimes
        .edges
        .len()
        .max(contract.map_or(1, |c| c.resident_components().len()))
        .max(1);
    let max_component_id_len = lifetimes
        .edges
        .iter()
        .map(|edge| edge.component_id.len())
        .chain(
            contract
                .into_iter()
                .flat_map(|c| c.resident_components().iter().map(|rc| rc.id.len())),
        )
        .max()
        .unwrap_or(24);
    let phase_op_size = std::mem::size_of::<PhaseOperationLiveSet>() as u64;
    let stream_geo_size = (std::mem::size_of::<StreamPhaseGeometry>() + provider_id.len()) as u64;
    let priced_alloc_size = std::mem::size_of::<PricedAllocation>() as u64;
    let resident_weight_bytes_per_op = (max_live_components as u64).saturating_mul(
        priced_alloc_size
            .saturating_add(max_component_id_len as u64)
            .saturating_add(24),
    );
    let mut total = (op_count as u64).saturating_mul(phase_op_size);
    let mut add_op = |op_id_len: usize, has_held: bool, scratch_label_len: Option<usize>| {
        total = total
            .saturating_add(op_id_len as u64)
            .saturating_add(stream_geo_size)
            .saturating_add(resident_weight_bytes_per_op);
        if has_held {
            total = total.saturating_add(priced_alloc_size).saturating_add(40);
        }
        if let Some(label_len) = scratch_label_len {
            total = total
                .saturating_add(priced_alloc_size)
                .saturating_add(40)
                .saturating_add(label_len as u64);
        }
    };
    if program.windows.is_empty() {
        for (phase, cons) in &program.conservative_phases {
            let op_id_len = 24 + phase.as_key().len() + provider_id.len() + cons.binding.len();
            add_op(
                op_id_len,
                false,
                (cons.scratch_bytes > 0).then_some(cons.binding.len()),
            );
        }
    } else {
        for w in &program.windows {
            let op_id_len = w.class.as_ref().map_or_else(
                || 24 + w.phase.as_key().len() + provider_id.len() + w.label.len(),
                String::len,
            );
            add_op(
                op_id_len,
                w.held_bytes > 0,
                (w.scratch_bytes > 0).then_some(w.label.len()),
            );
        }
        for (phase, cons) in &program.conservative_phases {
            let extra_id_len = 32 + phase.as_key().len() + cons.binding.len();
            total = total
                .saturating_add(priced_alloc_size)
                .saturating_add(extra_id_len as u64);
        }
    }
    total
}

/// Build a canonical [`RequestLiveSetPlan`] in [`MemoryBudgetDomain::UnifiedMemory`] directly from
/// a family-declared [`IosQuantumProgram`], [`MemoryProviderContract`], [`ComponentLifetimes`], and
/// actual request [`MemoryGeometry`] (`MEM-6` / `SW-7015`).
pub fn build_request_live_set_plan(
    program: &IosQuantumProgram,
    provider_id: &str,
    contract: Option<&MemoryProviderContract>,
    lifetimes: &ComponentLifetimes,
    geometry: MemoryGeometry,
) -> Result<RequestLiveSetPlan> {
    build_request_live_set_plan_with_capacity(
        program,
        provider_id,
        contract,
        lifetimes,
        geometry,
        None,
    )
}

/// Guarded variant of [`build_request_live_set_plan`] that checks the estimated plan heap
/// footprint against `check_capacity` BEFORE allocating operation vectors or strings (`MEM-6` /
/// `SW-7015`).
pub fn build_request_live_set_plan_with_capacity(
    program: &IosQuantumProgram,
    provider_id: &str,
    contract: Option<&MemoryProviderContract>,
    lifetimes: &ComponentLifetimes,
    geometry: MemoryGeometry,
    check_capacity: Option<&mut dyn FnMut(u64) -> Result<()>>,
) -> Result<RequestLiveSetPlan> {
    if let Some(check) = check_capacity {
        let estimated =
            estimate_request_live_set_plan_bytes(program, provider_id, contract, lifetimes);
        check(estimated)?;
    }
    let op_capacity = if program.windows.is_empty() {
        program.conservative_phases.len()
    } else {
        program.windows.len()
    };
    let mut operations: Vec<PhaseOperationLiveSet> = Vec::new();
    operations.try_reserve_exact(op_capacity).map_err(|_| {
        crate::gen_core::Error::Msg(format!(
            "{provider_id}: failed to reserve RequestLiveSetPlan operations ({op_capacity} entries)"
        ))
    })?;
    let stream_geo = StreamPhaseGeometry::image(
        provider_id,
        geometry.width,
        geometry.height,
        geometry.batch.max(1),
    );

    let push_op = |idx: usize,
                   phase: IosPhase,
                   operation_id: String,
                   structural_bytes: u64,
                   held_bytes: u64,
                   scratch_bytes: u64,
                   label: &str,
                   ops: &mut Vec<PhaseOperationLiveSet>| {
        let (memory_phase, pass_index) = ios_phase_to_memory_phase(phase);
        let resident_weights =
            allocate_phase_resident_weights(phase, structural_bytes, contract, lifetimes, idx);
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

    if program.windows.is_empty() {
        for (idx, (phase, cons)) in program.conservative_phases.iter().enumerate() {
            push_op(
                idx,
                *phase,
                format!(
                    "ios:{}:{provider_id}:{idx}:{}",
                    phase.as_key(),
                    cons.binding
                ),
                cons.resident_bytes,
                0,
                cons.scratch_bytes,
                &cons.binding,
                &mut operations,
            );
        }
    } else {
        for (idx, w) in program.windows.iter().enumerate() {
            let operation_id = w.class.clone().unwrap_or_else(|| {
                format!("ios:{}:{provider_id}:{idx}:{}", w.phase.as_key(), w.label)
            });
            push_op(
                idx,
                w.phase,
                operation_id,
                w.structural_bytes,
                w.held_bytes,
                w.scratch_bytes,
                &w.label,
                &mut operations,
            );
        }

        // Where a provider declares a conservative independent-maxima phase summary whose peak
        // exceeds any single coincident window in that phase, attach that conservative peak
        // directly to the phase's binding largest-scratch real operation (no synthetic op).
        for (phase, cons) in &program.conservative_phases {
            let cons_peak = cons.resident_bytes.saturating_add(cons.scratch_bytes);
            let max_window_peak = program
                .windows
                .iter()
                .filter(|w| w.phase == *phase)
                .map(|w| w.logical_peak_bytes())
                .max();
            if max_window_peak.is_none_or(|w_peak| cons_peak > w_peak) {
                let target_idx = program
                    .windows
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.phase == *phase)
                    .max_by_key(|(_, w)| (w.label == cons.binding, w.scratch_bytes))
                    .map(|(i, _)| i);
                if let Some(idx) = target_idx {
                    let op = &mut operations[idx];
                    let retained_sum = sum_deduplicated_live_bytes(
                        MemoryBudgetDomain::UnifiedMemory,
                        &op.retained_state,
                    )?;
                    if cons_peak >= retained_sum {
                        op.evidence_peak = Some((
                            MemoryBudgetDomain::UnifiedMemory,
                            cons_peak - retained_sum,
                            EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
                        ));
                    }
                }
            }
        }
    }

    Ok(RequestLiveSetPlan {
        operations,
        transitions: Vec::new(),
    })
}

/// Extract per-[`IosPhase`] peak pressure directly from a [`RequestLiveSetPlan`], validating that
/// every active [`IosPhase`] is accounted for and zero-pressure or contradictory absent phases
/// fail closed (`SW-7015`, `MEM-6`).
pub fn ios_phase_pressures_from_plan(
    plan: &RequestLiveSetPlan,
    absent_phases: &BTreeMap<IosPhase, String>,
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
        let active_peak = max_by_phase.get(&phase).copied();
        let is_absent = absent_phases.contains_key(&phase);
        match (active_peak, is_absent) {
            (Some(_), true) => {
                return Err(format!(
                    "engineering estimate has both active operations and an absent mark for {} phase",
                    phase.as_key()
                ));
            }
            (None, true) => continue,
            (None, false) => {
                return Err(format!(
                    "engineering estimate has an unaccounted {} phase",
                    phase.as_key()
                ));
            }
            (Some(bytes), false) if bytes > 0 => {
                out.insert(phase, bytes);
            }
            (Some(_), false) => return Err("invalid/overflowing phase pressure".into()),
        }
    }
    Ok(out)
}
