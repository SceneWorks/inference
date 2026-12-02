//! Per-registration and per-behavior-fixture checks the registry suites run.

use super::*;

#[cfg(test)]
pub(super) fn check_memory_registration(
    registration: &MemoryRegistration,
    route_record: Option<&gen_core::RouteRecord>,
    behavior: Option<&MemoryBehaviorRegistration>,
    spec: &LoadSpec,
    errors: &mut Vec<String>,
) {
    check_memory_registration_with_route(registration, route_record, behavior, spec, errors);
}

fn resolve_contract_for_registration(
    registration: &MemoryRegistration,
    route_record: Option<&gen_core::RouteRecord>,
    spec: &LoadSpec,
    errors: &mut Vec<String>,
) -> Option<(LoadSpec, MemoryProviderContract)> {
    let build_contract = |probe: &LoadSpec| -> gen_core::Result<MemoryProviderContract> {
        if let Some(route) = route_record.filter(|r| r.structure.memory_contract.is_some()) {
            route.weights_free_memory_contract(probe)
        } else {
            (registration.contract)(probe)
        }
    };
    let mut alternate_spec = None;
    let contract = match build_contract(spec) {
        Ok(contract)
            if spec.load_shape == gen_core::LoadShape::EagerMaterialization
                && contract.load_shape != gen_core::LoadShape::DeferredMaterialization
                && matches!(
                    contract
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .map(|capability| &capability.support),
                    Some(MemoryStrategySupport::Implemented)
                ) =>
        {
            let mut deferred = spec.clone();
            deferred.load_shape = gen_core::LoadShape::DeferredMaterialization;
            match build_contract(&deferred) {
                Ok(deferred_contract)
                    if deferred_contract.load_shape
                        == gen_core::LoadShape::DeferredMaterialization =>
                {
                    alternate_spec = Some(deferred);
                    deferred_contract
                }
                _ => contract,
            }
        }
        Ok(contract) => contract,
        Err(primary_error) => {
            let mut alternate = spec.clone();
            alternate.load_shape = match spec.load_shape {
                gen_core::LoadShape::EagerMaterialization => {
                    gen_core::LoadShape::DeferredMaterialization
                }
                gen_core::LoadShape::DeferredMaterialization => {
                    gen_core::LoadShape::EagerMaterialization
                }
            };
            match build_contract(&alternate) {
                Ok(contract) => {
                    alternate_spec = Some(alternate);
                    contract
                }
                Err(alternate_error) => {
                    errors.push(format!(
                        "{}: weights-free contract construction failed for both {:?} ({primary_error}) and {:?} ({alternate_error})",
                        registration.provider_id,
                        spec.load_shape,
                        alternate.load_shape,
                    ));
                    return None;
                }
            }
        }
    };
    let resolved_spec = alternate_spec.unwrap_or_else(|| spec.clone());
    if contract.provider_id != registration.provider_id {
        errors.push(format!(
            "{}: registration returned contract for {:?}",
            registration.provider_id, contract.provider_id
        ));
    }
    if let Err(contract_errors) = check_memory_strategy_contract(&contract) {
        errors.extend(
            contract_errors
                .into_iter()
                .map(|error| format!("{}: {error}", registration.provider_id)),
        );
        return None;
    }
    Some((resolved_spec, contract))
}

fn check_pid_decode_route_matrix(
    registration: &MemoryRegistration,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    decode_contexts: &[MemoryRunContext],
    errors: &mut Vec<String>,
) {
    let Some(routes) = contract.pid_decode_routes.as_ref() else {
        return;
    };
    let mut edges = routes.native.tile_edges.clone();
    edges.extend_from_slice(&routes.pid.tile_edges);
    edges.sort_unstable();
    edges.dedup();
    let mut overlaps = vec![routes.native.tile_overlap, routes.pid.tile_overlap];
    overlaps.sort_unstable();
    overlaps.dedup();

    for use_pid in [false, true] {
        let Some(base_context) = decode_contexts
            .iter()
            .find(|context| context.use_pid == use_pid)
        else {
            errors.push(format!(
                "{}: decode-route conformance lacks a provider-owned {} context",
                registration.provider_id,
                if use_pid { "PiD" } else { "native" }
            ));
            continue;
        };
        let target = if use_pid { &routes.pid } else { &routes.native };
        let route_name = if use_pid { "PiD" } else { "native" };
        for &edge in &edges {
            for &overlap in &overlaps {
                let expected_accept =
                    target.tile_edges.contains(&edge) && overlap == target.tile_overlap;
                let context = decode_probe_context(base_context, edge, overlap);
                let decision = (registration.safety_check)(spec, contract, &context);
                let conforms = matches!(
                    (expected_accept, &decision),
                    (true, MemorySafetyDecision::Accept)
                        | (false, MemorySafetyDecision::Reject { .. })
                );
                if !conforms {
                    errors.push(format!(
                        "{}: safety_check must {} edge {edge} + overlap {overlap} on {route_name} route, got {decision:?}",
                        registration.provider_id,
                        if expected_accept { "accept" } else { "reject" }
                    ));
                }
            }
        }
    }
}

fn check_fixture_safety_gates(
    registration: &MemoryRegistration,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    fixture: &gen_core::MemoryBehaviorFixture,
    errors: &mut Vec<String>,
) -> bool {
    let fixture_spec = fixture.load_spec.as_ref().unwrap_or(spec);
    if fixture.context.selection.strategy != strategy {
        errors.push(format!(
            "{}: {strategy:?} fixture selected {:?}",
            registration.provider_id, fixture.context.selection.strategy
        ));
        return false;
    }
    if fixture.context.predicted_peak_bytes == 0
        || fixture.context.predicted_peak_bytes == u64::MAX
        || fixture.context.budget.total_bytes == u64::MAX
        || !fixture
            .context
            .budget
            .fits(fixture.context.predicted_peak_bytes)
    {
        errors.push(format!(
            "{}: {strategy:?} fixture must declare a finite fitting budget and non-zero peak",
            registration.provider_id
        ));
        return false;
    }
    let decision = (registration.safety_check)(fixture_spec, contract, &fixture.context);
    if !matches!(decision, MemorySafetyDecision::Accept) {
        errors.push(format!(
            "{}: implemented {strategy:?} rejects its provider-owned valid context: {decision:?}",
            registration.provider_id
        ));
        return false;
    }

    let mut mutated_abi = fixture.context.clone();
    mutated_abi.calibration_abi = mutated_abi.calibration_abi.wrapping_add(1);
    if matches!(
        (registration.safety_check)(fixture_spec, contract, &mutated_abi),
        MemorySafetyDecision::Accept
    ) {
        errors.push(format!(
            "{}: {strategy:?} safety check is blind to mutated calibration ABI",
            registration.provider_id
        ));
    }
    let mut mutated_fingerprint = fixture.context.clone();
    mutated_fingerprint
        .calibration_fingerprint
        .push_str("-mutated");
    if matches!(
        (registration.safety_check)(fixture_spec, contract, &mutated_fingerprint),
        MemorySafetyDecision::Accept
    ) {
        errors.push(format!(
            "{}: {strategy:?} safety check is blind to mutated calibration fingerprint",
            registration.provider_id
        ));
    }
    let mut mutated_shape = fixture.context.clone();
    mutated_shape.load_shape = match mutated_shape.load_shape {
        gen_core::LoadShape::EagerMaterialization => gen_core::LoadShape::DeferredMaterialization,
        gen_core::LoadShape::DeferredMaterialization => gen_core::LoadShape::EagerMaterialization,
    };
    if matches!(
        (registration.safety_check)(fixture_spec, contract, &mutated_shape),
        MemorySafetyDecision::Accept
    ) {
        errors.push(format!(
            "{}: {strategy:?} safety check is blind to mutated materialization load shape",
            registration.provider_id
        ));
    }

    let mut unauthorized = fixture.context.clone();
    unauthorized.optimization_authority = gen_core::MemoryOptimizationAuthority::Resident;
    if matches!(
        (registration.safety_check)(fixture_spec, contract, &unauthorized),
        MemorySafetyDecision::Accept
    ) {
        errors.push(format!(
            "{}: {strategy:?} safety check accepts optimized execution without authority",
            registration.provider_id
        ));
    }

    let mut tier = fixture.context.clone();
    tier.selection.tier.precision = match tier.selection.tier.precision {
        Precision::Bf16 => Precision::Fp32,
        _ => Precision::Bf16,
    };
    if matches!(
        (registration.safety_check)(fixture_spec, contract, &tier),
        MemorySafetyDecision::Accept
    ) {
        errors.push(format!(
            "{}: {strategy:?} safety check is blind to a numeric-tier mutation",
            registration.provider_id
        ));
    }

    let mut over_budget = fixture.context.clone();
    over_budget.predicted_peak_bytes = u64::MAX;
    over_budget.budget = MemoryBudget {
        total_bytes: 1024,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    if matches!(
        (registration.safety_check)(fixture_spec, contract, &over_budget),
        MemorySafetyDecision::Accept
    ) {
        errors.push(format!(
            "{}: {strategy:?} safety check is blind to an impossible budget",
            registration.provider_id
        ));
    }
    true
}

fn collect_fixtures_for_strategy(
    provider_id: &str,
    valid_fixtures: fn(
        &LoadSpec,
        &MemoryProviderContract,
        MemoryStrategy,
    ) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>>,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    errors: &mut Vec<String>,
) -> Vec<gen_core::MemoryBehaviorFixture> {
    let fixtures = match valid_fixtures(spec, contract, strategy) {
        Ok(fixtures) if !fixtures.is_empty() => fixtures,
        Ok(_) => {
            errors.push(format!(
                "{provider_id}: implemented {strategy:?} has no provider-owned valid context"
            ));
            return Vec::new();
        }
        Err(error) => {
            errors.push(format!(
                "{provider_id}: valid {strategy:?} behavior fixture failed: {error}"
            ));
            return Vec::new();
        }
    };
    let needs_both_routes = contract.pid_decode_routes.is_some()
        && contract.engages(strategy, MemoryStrategy::BoundedDecode);
    if needs_both_routes {
        for use_pid in [false, true] {
            if !fixtures
                .iter()
                .any(|fixture| fixture.context.use_pid == use_pid)
            {
                errors.push(format!(
                    "{provider_id}: implemented {strategy:?} lacks a provider-owned {} route fixture",
                    if use_pid { "PiD" } else { "native" }
                ));
            }
        }
    }
    fixtures
}

pub(super) fn check_memory_registration_with_route(
    registration: &MemoryRegistration,
    route_record: Option<&gen_core::RouteRecord>,
    behavior: Option<&MemoryBehaviorRegistration>,
    spec: &LoadSpec,
    errors: &mut Vec<String>,
) {
    let Some((resolved_spec, contract)) =
        resolve_contract_for_registration(registration, route_record, spec, errors)
    else {
        return;
    };
    let spec = &resolved_spec;

    let optimized = contract
        .strategies
        .iter()
        .filter(|capability| {
            capability.strategy.is_optimized()
                && matches!(capability.support, MemoryStrategySupport::Implemented)
        })
        .map(|capability| capability.strategy)
        .collect::<Vec<_>>();
    if !optimized.is_empty() && behavior.is_none() {
        errors.push(format!(
            "{}: optimized registration lacks a weights-free behavior seam",
            registration.provider_id
        ));
        return;
    }
    if let Some(behavior) = behavior {
        for strategy in optimized {
            check_behavior(registration, behavior, spec, &contract, strategy, errors);
        }
    }

    if contract.pid_decode_routes.is_none() {
        return;
    }
    let Some(behavior) = behavior else {
        errors.push(format!(
            "{}: decode-route conformance needs provider-owned behavior fixtures",
            registration.provider_id
        ));
        return;
    };
    let decode_contexts =
        match (behavior.valid_fixtures)(spec, &contract, MemoryStrategy::BoundedDecode) {
            Ok(fixtures) => fixtures
                .into_iter()
                .map(|fixture| fixture.context)
                .collect::<Vec<_>>(),
            Err(error) => {
                errors.push(format!(
                    "{}: decode-route conformance could not build provider-owned contexts: {error}",
                    registration.provider_id
                ));
                return;
            }
        };
    check_pid_decode_route_matrix(registration, spec, &contract, &decode_contexts, errors);
}

/// Weights-free conformance checks for a migrated [`MemoryExecutionRegistration`] (`SW-7014`).
pub fn check_memory_execution_registration(
    registration: &MemoryRegistration,
    route_record: Option<&gen_core::RouteRecord>,
    execution_reg: Option<&MemoryExecutionRegistration>,
    spec: &LoadSpec,
    errors: &mut Vec<String>,
) {
    let Some((resolved_spec, contract)) =
        resolve_contract_for_registration(registration, route_record, spec, errors)
    else {
        return;
    };
    let spec = &resolved_spec;

    let optimized = contract
        .strategies
        .iter()
        .filter(|capability| {
            capability.strategy.is_optimized()
                && matches!(capability.support, MemoryStrategySupport::Implemented)
        })
        .map(|capability| capability.strategy)
        .collect::<Vec<_>>();
    if !optimized.is_empty() && execution_reg.is_none() {
        errors.push(format!(
            "{}: optimized registration lacks a weights-free execution seam",
            registration.provider_id
        ));
        return;
    }
    if let Some(execution_reg) = execution_reg {
        for strategy in optimized {
            let fixtures = collect_fixtures_for_strategy(
                registration.provider_id,
                execution_reg.valid_fixtures,
                spec,
                &contract,
                strategy,
                errors,
            );
            for fixture in fixtures {
                check_memory_execution_fixture(
                    registration,
                    execution_reg,
                    spec,
                    &contract,
                    strategy,
                    fixture,
                    errors,
                );
            }
        }
    }

    if contract.pid_decode_routes.is_none() {
        return;
    }
    let Some(execution_reg) = execution_reg else {
        errors.push(format!(
            "{}: decode-route conformance needs provider-owned execution fixtures",
            registration.provider_id
        ));
        return;
    };
    let decode_contexts =
        match (execution_reg.valid_fixtures)(spec, &contract, MemoryStrategy::BoundedDecode) {
            Ok(fixtures) => fixtures
                .into_iter()
                .map(|fixture| fixture.context)
                .collect::<Vec<_>>(),
            Err(error) => {
                errors.push(format!(
                    "{}: decode-route conformance could not build provider-owned contexts: {error}",
                    registration.provider_id
                ));
                return;
            }
        };
    check_pid_decode_route_matrix(registration, spec, &contract, &decode_contexts, errors);
}

pub(super) fn check_behavior(
    registration: &MemoryRegistration,
    behavior: &MemoryBehaviorRegistration,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    errors: &mut Vec<String>,
) {
    let fixtures = collect_fixtures_for_strategy(
        registration.provider_id,
        behavior.valid_fixtures,
        spec,
        contract,
        strategy,
        errors,
    );
    for fixture in fixtures {
        check_behavior_fixture(
            registration,
            behavior,
            spec,
            contract,
            strategy,
            fixture,
            errors,
        );
    }
}

pub(super) fn check_behavior_fixture(
    registration: &MemoryRegistration,
    behavior: &MemoryBehaviorRegistration,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    mut fixture: gen_core::MemoryBehaviorFixture,
    errors: &mut Vec<String>,
) {
    if !check_fixture_safety_gates(registration, spec, contract, strategy, &fixture, errors) {
        return;
    }
    let fixture_spec = fixture.load_spec.as_ref().unwrap_or(spec);

    let expected_memory = contract.generation_memory(&fixture.context.selection);
    let mut scope = match (behavior.begin_request)(fixture_spec, contract, &fixture.context) {
        Ok(Some(scope)) => scope,
        Ok(None) => {
            errors.push(format!(
                "{}: implemented {strategy:?} begin_request returned no scope",
                registration.provider_id
            ));
            return;
        }
        Err(error) => {
            errors.push(format!(
                "{}: implemented {strategy:?} begin_request rejected valid context: {error}",
                registration.provider_id
            ));
            return;
        }
    };
    if let Err(error) = scope.configure_request(&mut fixture.request) {
        errors.push(format!(
            "{}: {strategy:?} configure_request failed: {error}",
            registration.provider_id
        ));
        return;
    }
    if fixture.request.memory != expected_memory {
        errors.push(format!(
            "{}: {strategy:?} configured {:?}, expected canonical {:?}",
            registration.provider_id, fixture.request.memory, expected_memory
        ));
    }
    let expected_attention_chunk = contract
        .engages(strategy, MemoryStrategy::BoundedAttention)
        .then_some(fixture.context.selection.parameters.attention_chunk_size)
        .flatten();
    let configured_attention_chunk = fixture
        .request
        .memory
        .and_then(|memory| memory.attention_chunk_size);
    if configured_attention_chunk != expected_attention_chunk {
        errors.push(format!(
            "{}: {strategy:?} configured attention chunk {:?}, expected engaged carrier {:?}",
            registration.provider_id, configured_attention_chunk, expected_attention_chunk
        ));
    }
    if let Err(error) = scope.enter_phase(MemoryPhase::Denoise) {
        errors.push(format!(
            "{}: {strategy:?} enter_phase rejected valid scope: {error}",
            registration.provider_id
        ));
    }
    if contract.engages(strategy, MemoryStrategy::BoundedDecode) {
        let parameters = fixture.context.selection.parameters;
        if let (Some(edge), Some(overlap)) =
            (parameters.decode_tile_edge, parameters.decode_overlap)
        {
            if let Err(error) = scope.configure_decode(edge, overlap, fixture.context.geometry) {
                errors.push(format!(
                    "{}: {strategy:?} configure_decode rejected declared parameters: {error}",
                    registration.provider_id
                ));
            }
        }
    }
    if contract.engages(strategy, MemoryStrategy::BoundedAttention) {
        if let Some(chunk) = fixture.context.selection.parameters.attention_chunk_size {
            if let Err(error) = scope.configure_attention(chunk) {
                errors.push(format!(
                    "{}: {strategy:?} configure_attention rejected declared parameter: {error}",
                    registration.provider_id
                ));
            }
        }
    }
    if contract.engages(strategy, MemoryStrategy::BoundedTransformerResidency) {
        if let Some(window) = fixture.context.selection.parameters.transformer_window_size {
            if let Err(error) = scope.materialize_transformer_window(0, window) {
                errors.push(format!(
                    "{}: {strategy:?} transformer window rejected declared parameter: {error}",
                    registration.provider_id
                ));
            }
        }
    }
    if let Err(error) = scope.leave_phase(MemoryPhase::Denoise) {
        errors.push(format!(
            "{}: {strategy:?} leave_phase rejected valid scope: {error}",
            registration.provider_id
        ));
    }
    if let Err(error) = scope.finish(MemoryRunOutcome::Complete) {
        errors.push(format!(
            "{}: {strategy:?} first finish failed: {error}",
            registration.provider_id
        ));
        return;
    }
    if scope.finish(MemoryRunOutcome::Complete).is_ok() {
        errors.push(format!(
            "{}: {strategy:?} second finish succeeded",
            registration.provider_id
        ));
    }
    for (hook, result) in [
        ("enter_phase", scope.enter_phase(MemoryPhase::Denoise)),
        ("leave_phase", scope.leave_phase(MemoryPhase::Denoise)),
        (
            "configure_decode",
            scope.configure_decode(1, 0, fixture.context.geometry),
        ),
        ("configure_attention", scope.configure_attention(1)),
        (
            "materialize_transformer_window",
            scope.materialize_transformer_window(0, 1),
        ),
    ] {
        if result.is_ok() {
            errors.push(format!(
                "{}: {strategy:?} {hook} succeeded after finish",
                registration.provider_id
            ));
        }
    }
}

/// Weights-free behavioral check for one fixture of a [`MemoryExecutionRegistration`] (`SW-7014`).
pub fn check_memory_execution_fixture(
    registration: &MemoryRegistration,
    execution_reg: &MemoryExecutionRegistration,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    mut fixture: gen_core::MemoryBehaviorFixture,
    errors: &mut Vec<String>,
) {
    if !check_fixture_safety_gates(registration, spec, contract, strategy, &fixture, errors) {
        return;
    }
    let fixture_spec = fixture.load_spec.as_ref().unwrap_or(spec);
    let expected_memory = contract.generation_memory(&fixture.context.selection);
    let mut handle =
        match (execution_reg.prepare_execution)(fixture_spec, contract, &fixture.context) {
            Ok(Some(handle)) => handle,
            Ok(None) => {
                errors.push(format!(
                    "{}: implemented {strategy:?} prepare_execution returned no handle",
                    registration.provider_id
                ));
                return;
            }
            Err(error) => {
                errors.push(format!(
                "{}: implemented {strategy:?} prepare_execution rejected valid context: {error}",
                registration.provider_id
            ));
                return;
            }
        };

    let mut plain_request = fixture.request.clone();
    if let Err(error) = handle.apply_to_request(&mut plain_request) {
        errors.push(format!(
            "{}: {strategy:?} apply_to_request failed: {error}",
            registration.provider_id
        ));
        return;
    }
    if plain_request.memory != expected_memory {
        errors.push(format!(
            "{}: {strategy:?} applied {:?}, expected canonical {:?}",
            registration.provider_id, plain_request.memory, expected_memory
        ));
    }
    let expected_attention_chunk = contract
        .engages(strategy, MemoryStrategy::BoundedAttention)
        .then_some(fixture.context.selection.parameters.attention_chunk_size)
        .flatten();
    let configured_attention_chunk = plain_request
        .memory
        .and_then(|memory| memory.attention_chunk_size);
    if configured_attention_chunk != expected_attention_chunk {
        errors.push(format!(
            "{}: {strategy:?} configured attention chunk {:?}, expected engaged carrier {:?}",
            registration.provider_id, configured_attention_chunk, expected_attention_chunk
        ));
    }

    // Prove independent `execution_domains` and fault fields survive `apply_to_request` intact.
    if let Ok(cadence) = GraphEvalCadence::new(2) {
        if let Ok(chunk) = FfnChunk::new(4) {
            let mut domain_request = fixture.request.clone();
            domain_request.memory = Some(GenerationMemory {
                graph_eval_cadence: Some(cadence),
                ffn_chunk: Some(chunk),
                cfg_batching: Some(CfgBatching::Sequential),
                prefix_kv_cache: Some(PrefixKvCacheMode::Cached),
                ..Default::default()
            });
            if let Err(error) = handle.apply_to_request(&mut domain_request) {
                errors.push(format!(
                    "{}: {strategy:?} apply_to_request with execution_domains failed: {error}",
                    registration.provider_id
                ));
            } else if let Some(merged) = domain_request.memory {
                if merged.graph_eval_cadence != Some(cadence)
                    || merged.ffn_chunk != Some(chunk)
                    || merged.cfg_batching != Some(CfgBatching::Sequential)
                    || merged.prefix_kv_cache != Some(PrefixKvCacheMode::Cached)
                {
                    errors.push(format!(
                        "{}: {strategy:?} apply_to_request overwrote independent execution_domains: {merged:?}",
                        registration.provider_id
                    ));
                }
                if let Err(error) = handle.validate_admitted_request(&domain_request) {
                    errors.push(format!(
                        "{}: {strategy:?} validate_admitted_request rejected merged request: {error}",
                        registration.provider_id
                    ));
                }
            }
        }
    }

    {
        let phase_identity = RenderPhaseIdentity {
            pass: 0,
            phase: 0,
            geometry: fixture.context.geometry,
        };
        let mut observer = handle.execution().observer();
        if let Err(error) = observer.on_enter_phase(MemoryPhase::Denoise, &phase_identity) {
            errors.push(format!(
                "{}: {strategy:?} observer.on_enter_phase rejected valid execution: {error}",
                registration.provider_id
            ));
        }
        if contract.engages(strategy, MemoryStrategy::BoundedDecode) {
            let parameters = fixture.context.selection.parameters;
            if let (Some(edge), Some(overlap)) =
                (parameters.decode_tile_edge, parameters.decode_overlap)
            {
                if let Err(error) =
                    observer.on_configure_decode(edge, overlap, fixture.context.geometry)
                {
                    errors.push(format!(
                        "{}: {strategy:?} observer.on_configure_decode rejected declared parameters: {error}",
                        registration.provider_id
                    ));
                }
            }
        }
        if contract.engages(strategy, MemoryStrategy::BoundedAttention) {
            if let Some(chunk) = fixture.context.selection.parameters.attention_chunk_size {
                if let Err(error) = observer.on_configure_attention(chunk) {
                    errors.push(format!(
                        "{}: {strategy:?} observer.on_configure_attention rejected declared parameter: {error}",
                        registration.provider_id
                    ));
                }
            }
        }
        if contract.engages(strategy, MemoryStrategy::BoundedTransformerResidency) {
            if let Some(window) = fixture.context.selection.parameters.transformer_window_size {
                if let Err(error) = observer.on_materialize_transformer_window(0, window) {
                    errors.push(format!(
                        "{}: {strategy:?} observer.on_materialize_transformer_window rejected declared parameter: {error}",
                        registration.provider_id
                    ));
                }
            }
        }
        if let Err(error) = observer.on_leave_phase(MemoryPhase::Denoise) {
            errors.push(format!(
                "{}: {strategy:?} observer.on_leave_phase rejected valid execution: {error}",
                registration.provider_id
            ));
        }
        if observer.recorded_render_phases() != &[(MemoryPhase::Denoise, phase_identity)] {
            errors.push(format!(
                "{}: {strategy:?} observer failed to record phase identity",
                registration.provider_id
            ));
        }
    }

    if let Err(error) = handle.finish(MemoryRunOutcome::Complete) {
        errors.push(format!(
            "{}: {strategy:?} first handle.finish failed: {error}",
            registration.provider_id
        ));
        return;
    }
    if handle.finish(MemoryRunOutcome::Complete).is_ok() {
        errors.push(format!(
            "{}: {strategy:?} second handle.finish succeeded",
            registration.provider_id
        ));
    }
    if handle.apply_to_request(&mut fixture.request).is_ok() {
        errors.push(format!(
            "{}: {strategy:?} apply_to_request succeeded after finish",
            registration.provider_id
        ));
    }
    if handle.validate_admitted_request(&fixture.request).is_ok() {
        errors.push(format!(
            "{}: {strategy:?} validate_admitted_request succeeded after finish",
            registration.provider_id
        ));
    }
}

pub(super) fn decode_probe_context(
    base: &MemoryRunContext,
    edge: u32,
    overlap: u32,
) -> MemoryRunContext {
    let mut context = base.clone();
    context.selection.strategy = MemoryStrategy::BoundedDecode;
    context.selection.parameters = MemoryStrategyParameters {
        decode_tile_edge: Some(edge),
        decode_overlap: Some(overlap),
        ..Default::default()
    };
    context
}
