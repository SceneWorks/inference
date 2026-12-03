//! The providers' counted iOS pricing and quantum-phase attribution, by provider id: the
//! architecture facts the anchor law ([`crate::anchor`]) scales a measured anchor by.
//!
//! Every registered iOS provider has an entry (`every_registered_provider_is_priced`). A provider
//! without one would still be admitted at its anchors' OWN keys (an exact measurement needs no
//! scaling), but nothing of it would be derivable: every other configuration refuses `no_evidence`.

use mlx_gen::ios_pricing::{
    IosCertifiedBounder, IosExecutionFacts, IosPhase, IosPricingRequest, IosQuantumPhase,
    IosQuantumProgram, IosQuantumProgramBuilder,
};

pub(crate) fn route_lifetimes(
    registry: &crate::ProviderRegistry,
    provider: &str,
) -> mlx_gen::gen_core::ComponentLifetimes {
    registry
        .route_record(provider)
        .map(|record| {
            mlx_gen::gen_core::ComponentLifetimes::from_residency_surface(
                &record.structure.residency,
            )
        })
        .unwrap_or_default()
}

pub(crate) fn build_program_live_set_plan(
    registry: &crate::ProviderRegistry,
    provider: &str,
    spec: &mlx_gen::LoadSpec,
    geometry: mlx_gen::gen_core::MemoryGeometry,
    program: &IosQuantumProgram,
) -> mlx_gen::Result<mlx_gen::gen_core::RequestLiveSetPlan> {
    build_program_live_set_plan_with_capacity(registry, provider, spec, geometry, program, None)
}

pub(crate) fn build_program_live_set_plan_with_capacity(
    registry: &crate::ProviderRegistry,
    provider: &str,
    spec: &mlx_gen::LoadSpec,
    geometry: mlx_gen::gen_core::MemoryGeometry,
    program: &IosQuantumProgram,
    capacity: Option<&mut dyn FnMut(u64) -> mlx_gen::Result<()>>,
) -> mlx_gen::Result<mlx_gen::gen_core::RequestLiveSetPlan> {
    let contract = registry
        .memory_strategy_contract(provider, spec)
        .map_err(|error| mlx_gen::Error::Unsupported(error.to_string()))?;
    let lifetimes = route_lifetimes(registry, provider);
    match capacity {
        Some(next) => mlx_gen::ios_pricing::with_core_source_capacity(next, |core_next| {
            mlx_gen::ios_pricing::build_request_live_set_plan_with_capacity(
                program,
                provider,
                contract.as_ref(),
                &lifetimes,
                geometry,
                Some(core_next),
            )
            .map_err(|error| mlx_gen::Error::Unsupported(error.to_string()))
        }),
        None => mlx_gen::ios_pricing::build_request_live_set_plan(
            program,
            provider,
            contract.as_ref(),
            &lifetimes,
            geometry,
        )
        .map_err(|error| mlx_gen::Error::Unsupported(error.to_string())),
    }
}

/// Price one iOS request directly from the family [`IosQuantumProgram`],
/// [`mlx_gen::gen_core::MemoryProviderContract`],
/// [`mlx_gen::gen_core::ComponentLifetimes`], and actual [`mlx_gen::gen_core::MemoryGeometry`] into a canonical
/// [`mlx_gen::gen_core::RequestLiveSetPlan`] in
/// [`mlx_gen::gen_core::MemoryBudgetDomain::UnifiedMemory`] (`MEM-6` / `SW-7015`).
pub fn price_request_live_set_plan(
    registry: &crate::ProviderRegistry,
    request: &IosPricingRequest<'_>,
) -> mlx_gen::Result<(IosQuantumProgram, mlx_gen::gen_core::RequestLiveSetPlan)> {
    let Some((pricer, _)) = provider_pricing(request.provider) else {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{}: no counted iOS pricing",
            request.provider
        )));
    };
    let program = pricer(request)?;
    let plan = build_program_live_set_plan(
        registry,
        request.provider,
        request.spec,
        request.geometry,
        &program,
    )?;
    Ok((program, plan))
}

type Pricing = (IosQuantumProgramBuilder, IosQuantumPhase);

#[cfg(test)]
thread_local! {
    /// `Some(p)`: every provider priced by `p` (or by nothing, for `Some(None)`).
    static TEST_PRICING: std::cell::Cell<Option<Option<Pricing>>> =
        const { std::cell::Cell::new(None) };
}

/// Run `body` with every provider priced by `pricing` — `None`: no provider priced (crate tests
/// only).
#[cfg(test)]
pub(crate) fn with_test_pricing<T>(pricing: Option<Pricing>, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<Option<Pricing>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_PRICING.with(|slot| slot.set(self.0));
        }
    }
    let _restore = Restore(TEST_PRICING.with(|slot| slot.replace(Some(pricing))));
    body()
}

/// SDXL's default (proven-only) source bounder: the full-window native ledger. Each request
/// window's delta is the request's own cumulative native upper over the LARGER of its CPU- and
/// Metal-stream source graphs, so both stream families are covered, but only the
/// iOS-quantum-scope graph it prices. A payload-free catalog anchor resolves from its recorded
/// recipe token, typed roles and RECORDED `SamplingSourceFacts` (the same facts its token-replay
/// pricing consumed). No premise: certificates are fully source-proved in the native domain.
fn sdxl_certified_bounder(
    anchor_request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    anchor_pricing: &mlx_gen::ios_pricing::IosPricing,
    request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    request_pricing: &mlx_gen::ios_pricing::IosPricing,
    execution: &IosExecutionFacts,
) -> mlx_gen::Result<mlx_gen::ios_pricing::IosCertifiedBounds> {
    certified_scope(crate::sdxl::SDXL_ID, execution)?;
    let replay = match anchor_request.replay {
        None => None,
        Some(replay) => Some(mlx_gen_sdxl::quantum_pricing::SdxlReplay {
            token: replay.token,
            true_reference_count: replay.true_reference_count as usize,
            mask_count: replay.mask_count as usize,
            control_count: replay.control_count as usize,
            source: match replay.source {
                None => None,
                Some(source) => Some(
                    source
                        .0
                        .downcast_ref::<mlx_gen_sdxl::sampling::SamplingSourceFacts>()
                        .ok_or_else(|| {
                            mlx_gen::Error::Unsupported(
                                "SDXL anchor replay source facts are not SamplingSourceFacts"
                                    .into(),
                            )
                        })?,
                ),
            },
        }),
    };
    mlx_gen_sdxl::quantum_pricing::ios_bounder_with_replay(
        anchor_request.pricing,
        replay,
        anchor_pricing,
        request.pricing,
        request_pricing,
    )
    .map(mlx_gen::ios_pricing::IosCertifiedBounds::proven)
}

/// The SDXL Metal-capture-retirement premise id (named platform premise, unapproved by default).
pub(crate) fn sdxl_retirement_premise_id() -> &'static str {
    mlx_gen_sdxl::quantum_pricing::SdxlRetirementPremise::MetalSynchronizeRetirement.id()
}

/// SDXL's PREMISE-MODE bounder, registered and selected ONLY when admission policy approves the
/// exact [`sdxl_retirement_premise_id`]. Its source result maps into premise-carrying certified
/// bounds without reinterpretation, so the premise is also re-checked by the policy and recorded
/// with the admission. It needs an actual-request anchor (the premise arm resolves no replay).
fn sdxl_premise_bounder(
    anchor_request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    anchor_pricing: &mlx_gen::ios_pricing::IosPricing,
    request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    request_pricing: &mlx_gen::ios_pricing::IosPricing,
    execution: &IosExecutionFacts,
) -> mlx_gen::Result<mlx_gen::ios_pricing::IosCertifiedBounds> {
    certified_scope(crate::sdxl::SDXL_ID, execution)?;
    mlx_gen_sdxl::quantum_pricing::ios_bounder_with_premise(
        mlx_gen_sdxl::quantum_pricing::SdxlRetirementPremise::MetalSynchronizeRetirement,
        anchor_request.pricing,
        anchor_pricing,
        request.pricing,
        request_pricing,
    )
    .map(sdxl_premised)
}

/// Map a premise-dependent SDXL result into certified bounds carrying exactly its premise.
fn sdxl_premised(
    premised: mlx_gen_sdxl::quantum_pricing::SdxlPremisedBounds,
) -> mlx_gen::ios_pricing::IosCertifiedBounds {
    mlx_gen::ios_pricing::IosCertifiedBounds {
        bounds: premised.bounds,
        premises: vec![mlx_gen::ios_pricing::IosCertificatePremise {
            id: premised.premise.into(),
            statement: "SDXL Metal command-buffer captures (completed-handler-held input, sibling \
                        and encoder-temporary Data) are retired once mlx_synchronize \
                        (waitUntilCompleted) returns; a named platform premise, NOT source-proved"
                .into(),
        }],
        host: mlx_gen::ios_pricing::IosHostGrowth::Undeclared,
    }
}

/// Iris's canonical source bounder (212a6d6) takes no execution facts. Its certificates are each
/// request's own cumulative native upper over the LARGER of its CPU- and Metal-stream source
/// graphs, so both stream families are covered; only the iOS-quantum-scope graph it prices is.
/// Restoration returns no certificate, so the law refuses it with its exact coverage reason.
fn iris_certified_bounder(
    anchor_request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    anchor_pricing: &mlx_gen::ios_pricing::IosPricing,
    request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    request_pricing: &mlx_gen::ios_pricing::IosPricing,
    execution: &IosExecutionFacts,
) -> mlx_gen::Result<mlx_gen::ios_pricing::IosCertifiedBounds> {
    certified_scope(request.pricing.provider, execution)?;
    // A payload-free catalog anchor resolves from its recorded token, exactly as its token-replay
    // pricing did. Iris tasks take no reference/mask/control roles; a replay carrying any is not
    // an Iris anchor and refuses rather than being reinterpreted.
    let replay = match anchor_request.replay {
        None => None,
        Some(replay) => {
            if (
                replay.true_reference_count,
                replay.mask_count,
                replay.control_count,
            ) != (0, 0, 0)
            {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "{}: Iris anchor replay carries conditioning roles the task does not take",
                    anchor_request.pricing.provider
                )));
            }
            if replay.source.is_some() {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "{}: Iris anchor replay carries foreign provider source facts",
                    anchor_request.pricing.provider
                )));
            }
            Some(crate::sampling::IrisAnchorReplay::parse(
                anchor_request.pricing.provider,
                replay.token,
            )?)
        }
    };
    let bounds = mlx_gen_iris::quantum_pricing::ios_bounder_with_replay(
        anchor_request.pricing,
        replay
            .as_ref()
            .map(crate::sampling::IrisAnchorReplay::as_replay),
        anchor_pricing,
        request.pricing,
        request_pricing,
    )?;
    let analysis = mlx_gen_iris::quantum_pricing::host_analysis_without_facts(
        request.pricing,
        execution.callback_host,
    )?;
    Ok(iris_host_claim(bounds, (&analysis, None)))
}

pub(crate) fn iris_certified_bounder_with_source_capacity(
    anchor_request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    anchor_pricing: &mlx_gen::ios_pricing::IosPricing,
    request: &mlx_gen::ios_pricing::IosBoundRequest<'_>,
    request_pricing: &mlx_gen::ios_pricing::IosPricing,
    execution: &IosExecutionFacts,
    next: &mut dyn FnMut(u64) -> mlx_gen::Result<()>,
) -> mlx_gen::Result<mlx_gen::ios_pricing::IosCertifiedBounds> {
    certified_scope(request.pricing.provider, execution)?;
    // A payload-free catalog anchor resolves from its recorded token, exactly as its token-replay
    // pricing did. Iris tasks take no reference/mask/control roles; a replay carrying any is not
    // an Iris anchor and refuses rather than being reinterpreted.
    let replay = match anchor_request.replay {
        None => None,
        Some(replay) => {
            if (
                replay.true_reference_count,
                replay.mask_count,
                replay.control_count,
            ) != (0, 0, 0)
            {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "{}: Iris anchor replay carries conditioning roles the task does not take",
                    anchor_request.pricing.provider
                )));
            }
            if replay.source.is_some() {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "{}: Iris anchor replay carries foreign provider source facts",
                    anchor_request.pricing.provider
                )));
            }
            mlx_gen_iris::quantum_pricing::check_replay_source_capacity_for_provider(
                anchor_request.pricing.provider,
                replay.token,
                next,
            )?;
            Some(crate::sampling::IrisAnchorReplay::parse(
                anchor_request.pricing.provider,
                replay.token,
            )?)
        }
    };
    let analysis = mlx_gen_iris::quantum_pricing::ios_bounder_with_replay_analysis(
        anchor_request.pricing,
        replay
            .as_ref()
            .map(crate::sampling::IrisAnchorReplay::as_replay),
        anchor_pricing,
        request.pricing,
        request_pricing,
        next,
    )?;
    let request_host = analysis.request.with_callback(execution.callback_host)?;
    let anchor_host = analysis.anchor;
    Ok(iris_host_claim(
        analysis.bounds,
        (&request_host, Some(&anchor_host)),
    ))
}

/// Every Iris task has request-scoped host allocations outside the MLX counter, so its claim is
/// never Undeclared. A finite upper (host bytes, requested worker-stack bytes) is Declared AND
/// carries the unapproved Rust toolchain requested-layout premise it rests on, so admission
/// refuses it unless that exact premise is approved; an unproved term is the exact named gap.
enum IrisHostClaim<'a> {
    Complete(mlx_gen::Result<(u64, u64)>),
    Incomplete(
        &'a mlx_gen_iris::quantum_pricing::IrisHostAnalysis,
        Option<&'a mlx_gen_iris::quantum_pricing::IrisHostAnalysis>,
    ),
}
impl From<mlx_gen::Result<(u64, u64)>> for IrisHostClaim<'_> {
    fn from(value: mlx_gen::Result<(u64, u64)>) -> Self {
        Self::Complete(value)
    }
}
impl<'a>
    From<(
        &'a mlx_gen_iris::quantum_pricing::IrisHostAnalysis,
        Option<&'a mlx_gen_iris::quantum_pricing::IrisHostAnalysis>,
    )> for IrisHostClaim<'a>
{
    fn from(
        value: (
            &'a mlx_gen_iris::quantum_pricing::IrisHostAnalysis,
            Option<&'a mlx_gen_iris::quantum_pricing::IrisHostAnalysis>,
        ),
    ) -> Self {
        Self::Incomplete(value.0, value.1)
    }
}

fn iris_host_claim<'a>(
    bounds: Vec<mlx_gen::ios_pricing::IosWindowBound>,
    host: impl Into<IrisHostClaim<'a>>,
) -> mlx_gen::ios_pricing::IosCertifiedBounds {
    let host = match host.into() {
        IrisHostClaim::Complete(result) => result,
        IrisHostClaim::Incomplete(request, anchor) => {
            let reason = match anchor {
                None => request.refusal().to_string(),
                Some(anchor) => format!(
                    "{}; anchor_incomplete=[{}]",
                    request.refusal(),
                    anchor.refusal()
                ),
            };
            return mlx_gen::ios_pricing::IosCertifiedBounds {
                host: mlx_gen::ios_pricing::IosHostGrowth::Unproved(reason),
                ..mlx_gen::ios_pricing::IosCertifiedBounds::proven(bounds)
            };
        }
    };
    match host {
        Ok((host_bytes, stacks)) => {
            let mut certified = mlx_gen::ios_pricing::IosCertifiedBounds::proven_with_host(
                bounds, host_bytes, stacks,
            );
            certified
                .premises
                .push(mlx_gen::ios_pricing::rust_toolchain_layout_premise());
            certified
        }
        Err(gap) => mlx_gen::ios_pricing::IosCertifiedBounds {
            host: mlx_gen::ios_pricing::IosHostGrowth::Unproved(gap.to_string()),
            ..mlx_gen::ios_pricing::IosCertifiedBounds::proven(bounds)
        },
    }
}

/// Z-Image certifies BOTH MLX stream families (its CPU lowering and its source-derived Metal
/// lowering, sc-26270 Metal law table), but only the iOS-quantum-scope graph its pricing prices.
fn certified_scope(provider: &str, execution: &IosExecutionFacts) -> mlx_gen::Result<()> {
    if !execution.ios_quantum_scope {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{provider}: certificates price the iOS-quantum-scope graph; an unscoped execution is not certified"
        )));
    }
    Ok(())
}

/// A provider's exact gate over the stated execution facts, checked before any anchor/request
/// repricing so an uncertifiable execution refuses without opening sources.
pub type ExecutionGate = fn(&str, &IosExecutionFacts) -> mlx_gen::Result<()>;

/// The registered source-owned transfer bounder of a provider, if it exposes one, with the gate of
/// the executions its source authority covers. Providers without one (Anima) are admitted
/// only at their anchors' own keys. Never selects a premise-mode bounder.
pub fn provider_bounder(provider: &str) -> Option<(IosCertifiedBounder, ExecutionGate)> {
    provider_bounder_under(provider, |_| false).map(|selected| (selected.0, selected.1))
}

/// [`provider_bounder`] under an admission policy: a provider's premise-mode bounder is selected
/// ONLY when `approves` holds for its exact premise id (returned as the third element);
/// otherwise its proven bounder is returned and the third element is `None`.
pub fn provider_bounder_under(
    provider: &str,
    approves: impl Fn(&str) -> bool,
) -> Option<(IosCertifiedBounder, ExecutionGate, Option<&'static str>)> {
    #[cfg(test)]
    if let Some(bounder) = TEST_BOUNDER.with(std::cell::Cell::get) {
        return bounder.map(|(bounder, gate)| (bounder, gate, None));
    }
    if provider == crate::sdxl::SDXL_ID && approves(sdxl_retirement_premise_id()) {
        return Some((
            sdxl_premise_bounder,
            certified_scope,
            Some(sdxl_retirement_premise_id()),
        ));
    }
    provider_proven_bounder(provider).map(|(bounder, gate)| (bounder, gate, None))
}

fn provider_proven_bounder(provider: &str) -> Option<(IosCertifiedBounder, ExecutionGate)> {
    match provider {
        crate::sdxl::SDXL_ID => Some((sdxl_certified_bounder, certified_scope)),
        "sana_1600m" | "sana_sprint_1600m" => Some((
            mlx_gen_sana::quantum_pricing::ios_certified_bounder,
            certified_scope,
        )),
        "iris_3b" | crate::ios_admission::IRIS_RESTORE_ID | crate::ios_admission::IRIS_DEPTH_ID => {
            Some((iris_certified_bounder, certified_scope))
        }
        id if crate::zimage::is_z_image(id) => Some((
            mlx_gen_z_image::quantum_pricing::ios_certified_bounder,
            certified_scope,
        )),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    /// `Some(b)`: every provider bounded by `b` (or by nothing, for `Some(None)`).
    static TEST_BOUNDER: std::cell::Cell<Option<Option<(IosCertifiedBounder, ExecutionGate)>>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a crate test installed a synthetic pricing (crate tests only).
#[cfg(test)]
pub(crate) fn test_pricing_active() -> bool {
    TEST_PRICING.with(std::cell::Cell::get).is_some()
}

/// Run `body` with every provider bounded by `bounder` (crate tests only).
#[cfg(test)]
pub(crate) fn with_test_bounder<T>(
    bounder: Option<(IosCertifiedBounder, ExecutionGate)>,
    body: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<Option<(IosCertifiedBounder, ExecutionGate)>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_BOUNDER.with(|slot| slot.set(self.0));
        }
    }
    let _restore = Restore(TEST_BOUNDER.with(|slot| slot.replace(Some(bounder))));
    body()
}

/// `(pricing, quantum-label → phase)` of a registered iOS provider.
pub fn provider_pricing(provider: &str) -> Option<Pricing> {
    #[cfg(test)]
    if let Some(pricing) = TEST_PRICING.with(std::cell::Cell::get) {
        return pricing;
    }
    match provider {
        "sana_1600m" | "sana_sprint_1600m" => Some((
            mlx_gen_sana::quantum_pricing::quantum_program,
            mlx_gen_sana::quantum_pricing::ios_quantum_phase,
        )),
        crate::anima::ANIMA_TURBO_ID => Some((
            mlx_gen_anima::quantum_pricing::quantum_program,
            mlx_gen_anima::quantum_pricing::ios_quantum_phase,
        )),
        "iris_3b" | crate::ios_admission::IRIS_RESTORE_ID | crate::ios_admission::IRIS_DEPTH_ID => {
            Some((
                mlx_gen_iris::quantum_pricing::quantum_program,
                mlx_gen_iris::quantum_pricing::ios_quantum_phase,
            ))
        }
        crate::sdxl::SDXL_ID => Some((
            mlx_gen_sdxl::quantum_pricing::quantum_program,
            mlx_gen_sdxl::quantum_pricing::ios_quantum_phase,
        )),
        id if crate::zimage::is_z_image(id) => Some((
            mlx_gen_z_image::quantum_pricing::quantum_program,
            mlx_gen_z_image::quantum_pricing::ios_quantum_phase,
        )),
        _ => None,
    }
}

/// Accepted component-additivity domains `(provider, resolved allocation class, tier, mode)`. A
/// factory/input graph name alone is NOT a whole-phase residue or mode-additivity proof. No
/// corrected literal-endpoint sampling domain has completed that proof in sc-26270 yet.
const PROVEN_ADDITIVE_DOMAINS: &[(&str, &str, &str, &str)] = &[];

/// Conservative compatibility when no sampling context is available.
pub fn anchor_variant(provider: &str, mode: &str, tier: &str) -> String {
    anchor_variant_for_sampling(provider, mode, tier, None)
}

/// Collapse a mode into its text family only in an accepted per-class matched-epoch/whole-phase
/// proof domain. Unproved modes stay expressible as distinct two-endpoint families.
pub fn anchor_variant_for_sampling(
    provider: &str,
    mode: &str,
    tier: &str,
    class: Option<&str>,
) -> String {
    let proved =
        class.is_some_and(|class| PROVEN_ADDITIVE_DOMAINS.contains(&(provider, class, tier, mode)));
    if mode == "text_to_image" || proved {
        "base".into()
    } else {
        mode.into()
    }
}

/// Recover TRUE Reference roles from the existing AGGREGATE image-carrier geometry, only in
/// the current validated Reference/Mask/Control domain. This is integer role partitioning, not
/// memory-credit subtraction. Other carrier kinds require their own source classification.
pub(crate) fn reference_role_count(
    aggregate: u32,
    masks: u32,
    controls: u32,
) -> mlx_gen::gen_core::Result<u32> {
    let non_references = masks.checked_add(controls).ok_or_else(|| {
        mlx_gen::gen_core::Error::Unsupported(
            "conditioning role counts overflow aggregate geometry".into(),
        )
    })?;
    aggregate.checked_sub(non_references).ok_or_else(|| {
        mlx_gen::gen_core::Error::Unsupported(
            "conditioning role counts exceed aggregate geometry".into(),
        )
    })
}

/// Source role graph shared by evidence and campaign grouping. `mode` is the actual validated
/// work_mode (including configured IP selection), not a caller's preferred label. Counts remain
/// exact in binding/pricing; they are NOT measurement-grid axes. Current provider source scope:
/// - SDXL model::generate resolves its single reference BEFORE uses_ip_reference selects IP;
///   model::resolve_reference/resolve_mask reject a second init/mask, including the existing IP
///   route. This does NOT establish a universal single-image IP capability rule.
/// - SANA model::resolve_reference accepts one init; Z generation/control use the shared
///   mlx_gen::img2img::resolve_reference single-init producer.
/// - Anima/Iris generation descriptors leave conditioning empty; restoration/depth are separate
///   typed tasks, not fabricated generation references.
///
/// Future/unknown multi-reference mechanisms remain unclassified/open, not declared unsupported.
/// MultiControlNet's actual branch topology is separately sealed by the configured overlay digest
/// (SDXL model::resolve_control + generate's loaded-count validation), so cardinality must not be
/// guessed additive from this presence partition. No transfer/allocation/physical proof is granted.
pub fn anchor_variant_for_roles(
    provider: &str,
    mode: &str,
    tier: &str,
    class: Option<&str>,
    aggregate_references: u32,
    masks: u32,
    controls: u32,
) -> Result<String, String> {
    let references = reference_role_count(aggregate_references, masks, controls)
        .map_err(|error| error.to_string())?;
    if crate::zimage::is_z_image(provider) {
        mlx_gen_z_image::quantum_pricing::validate_pricing_roles(
            provider,
            aggregate_references,
            references,
            masks,
            controls,
        )
        .map_err(|error| error.to_string())?;
    }
    if references > 1 || masks > 1 {
        return Err("anchor role graph needs an explicit source classification for multiple init references/masks".into());
    }
    if matches!(mode, "restoration" | "depth") {
        if references != 0 || masks != 0 || controls != 0 {
            return Err("task anchor must not invent generation conditioning roles".into());
        }
        return Ok(mode.into());
    }
    let role_mode = if controls != 0 {
        "control"
    } else if masks != 0 {
        "edit"
    } else if mode == "ip_adapter" {
        "ip_adapter"
    } else if references != 0 {
        "image_to_image"
    } else {
        // Preserve unknown task modes, rather than relabeling them as empty text generation.
        match mode {
            "text" | "text_to_image" | "prompt_batch" => "text_to_image",
            "reference" | "image_to_image" | "mask" | "edit" | "control" => {
                return Err("anchor mode has no matching actual conditioning role".into());
            }
            other => other,
        }
    };
    if role_mode == "ip_adapter" && references == 0 {
        return Err("IP anchor has no actual image reference".into());
    }
    let variant = anchor_variant_for_sampling(provider, role_mode, tier, class);
    if controls == 0 && masks == 0 {
        return Ok(variant);
    }
    let branches = if controls > 1 {
        "multi"
    } else if controls == 1 {
        "single"
    } else {
        "none"
    };
    Ok(format!(
        "{variant}/roles-{branches}-init{}-mask{}",
        u8::from(references != 0),
        u8::from(masks != 0)
    ))
}

/// Without a class-specific proof, these non-text modes must not inherit text evidence.
pub fn non_additive_modes(provider: &str, tier: &str) -> Vec<&'static str> {
    [
        "image_to_image",
        "edit",
        "control",
        "ip_adapter",
        "restoration",
        "depth",
    ]
    .into_iter()
    .filter(|mode| anchor_variant(provider, mode, tier) != "base")
    .collect()
}

/// The phase a quantum label of `provider` runs in.
pub fn quantum_phase(provider: &str, label: &str) -> Option<IosPhase> {
    provider_pricing(provider).and_then(|(_, phase)| phase(label))
}

#[cfg(test)]
mod tests {
    /// Public live/replay guard protocol only. Empty metadata directories stop Facts construction
    /// BEFORE Model/Array construction, even when a role guard is deliberately mutated later.
    /// Reaching that exact reader error is not a successful numeric price or native memory proof.
    fn public_role_boundaries_without_tensors() {
        use mlx_gen::gen_core::{
            GenerationMemory, MemoryGeometry, MemoryMode, MemoryNumericTier, MemorySelection,
            MemoryStrategy,
        };
        use mlx_gen::ios_pricing::IosPricingRequest;
        use mlx_gen::{Conditioning, ControlKind, GenerationRequest, Image, WeightsSource};
        let image = || Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path().join("empty-model");
        let control = scratch.path().join("empty-control");
        std::fs::create_dir(&root).unwrap();
        std::fs::create_dir(root.join("transformer")).unwrap();
        std::fs::create_dir(&control).unwrap();
        let control_source = WeightsSource::Dir(control);
        let z_spec = crate::zimage::z_image_turbo_load_spec(
            WeightsSource::Dir(root.clone()),
            Some(control_source.clone()),
        );
        let execution = GenerationMemory::default();
        let selection = MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: MemoryNumericTier {
                precision: z_spec.precision,
                quant: z_spec.quantize,
                component_precision_floors: &[],
            },
        };
        let mode = MemoryMode::Other("control".into());
        let provider = crate::zimage::Z_IMAGE_TURBO_CONTROL_ID;
        let reader_error = format!("iOS pricing: no .safetensors under {control_source:?}");
        let role_error = format!("{provider}: invalid Z-Image pricing conditioning-role partition");
        let mut families = Vec::new();
        for has_reference in [false, true] {
            let mut carrier = GenerationRequest {
                prompt: "role boundary".into(),
                conditioning: vec![Conditioning::Control {
                    image: image(),
                    kind: ControlKind::Pose,
                    scale: Some(0.75),
                }],
                ..Default::default()
            };
            if has_reference {
                carrier.conditioning.push(Conditioning::Reference {
                    image: image(),
                    strength: Some(0.6),
                });
            }
            let refs = u32::from(has_reference);
            let aggregate = carrier.memory_reference_count();
            assert_eq!(aggregate, 1 + refs);
            let actual_mode = crate::work_mode(
                provider,
                &z_spec,
                &crate::IosWork::Generate(carrier.clone()),
            );
            assert!(actual_mode.is_ok(), "valid actual Z carrier must classify");
            assert_eq!(actual_mode.unwrap().as_key(), "control");
            let family =
                super::anchor_variant_for_roles(provider, "control", "bf16", None, aggregate, 0, 1);
            assert!(family.is_ok(), "valid explicit Z role family must classify");
            families.push(family.unwrap());
            let sampling = crate::sampling::resolve(provider, &carrier).unwrap();
            let live = IosPricingRequest {
                provider,
                spec: &z_spec,
                mode: &mode,
                geometry: MemoryGeometry {
                    width: carrier.width,
                    height: carrier.height,
                    batch: 1,
                    frames: 1,
                    reference_count: aggregate,
                },
                selection: &selection,
                execution: &execution,
                generation: Some(&carrier),
                transform: None,
                depth: None,
                token_window: 0,
            };
            let replay = IosPricingRequest {
                generation: None,
                ..live
            };
            assert!(matches!(mlx_gen_z_image::quantum_pricing::quantum_program(&live), Err(mlx_gen::Error::Msg(reason)) if reason == reader_error),
                "valid live Z role partition must reach the metadata reader, not fabricate a numeric price");
            assert!(
                matches!(mlx_gen_z_image::quantum_pricing::quantum_program_with_token(&replay, sampling.token(), 1, refs, 0, 1), Err(mlx_gen::Error::Msg(reason)) if reason == reader_error),
                "valid scalar Z token roles must reach the same metadata reader"
            );
            assert!(
                matches!(crate::sampling::price_metadata(&replay, sampling.token(), 0, 1, None), Err(mlx_gen::Error::Msg(reason)) if reason == reader_error),
                "catalog replay must pass true References, not aggregate image count"
            );
            let bad_live = IosPricingRequest {
                geometry: MemoryGeometry {
                    reference_count: aggregate + 1,
                    ..live.geometry
                },
                ..live
            };
            let bad_replay = IosPricingRequest {
                generation: None,
                ..bad_live
            };
            assert!(
                matches!(mlx_gen_z_image::quantum_pricing::quantum_program(&bad_live), Err(mlx_gen::Error::Unsupported(reason)) if reason == role_error),
                "live Z aggregate mismatch must fail before metadata/model work"
            );
            assert!(
                matches!(mlx_gen_z_image::quantum_pricing::quantum_program_with_token(&bad_replay, sampling.token(), 1, refs, 0, 1), Err(mlx_gen::Error::Unsupported(reason)) if reason == role_error),
                "token Z aggregate mismatch must use the same role guard"
            );
        }
        assert_ne!(
            families[0], families[1],
            "Control-only and Control+Reference are distinct actual families"
        );
        let duplicate = GenerationRequest {
            prompt: "duplicate control".into(),
            conditioning: vec![
                Conditioning::Control {
                    image: image(),
                    kind: ControlKind::Pose,
                    scale: Some(1.0),
                },
                Conditioning::Control {
                    image: image(),
                    kind: ControlKind::Canny,
                    scale: Some(1.0),
                },
            ],
            ..Default::default()
        };
        assert_eq!(duplicate.memory_reference_count(), 2);
        assert!(
            crate::work_mode(
                provider,
                &z_spec,
                &crate::IosWork::Generate(duplicate.clone())
            )
            .is_err(),
            "two Controls are not Control+Reference"
        );
        assert!(
            super::anchor_variant_for_roles(provider, "control", "bf16", None, 2, 0, 2).is_err()
        );
        assert!(
            super::anchor_variant_for_roles(provider, "control", "bf16", None, 2, 1, 1).is_err()
        );
        let token = crate::sampling::resolve(provider, &duplicate).unwrap();
        let duplicate_req = IosPricingRequest {
            provider,
            spec: &z_spec,
            mode: &mode,
            geometry: MemoryGeometry {
                width: duplicate.width,
                height: duplicate.height,
                batch: 1,
                frames: 1,
                reference_count: 2,
            },
            selection: &selection,
            execution: &execution,
            generation: Some(&duplicate),
            transform: None,
            depth: None,
            token_window: 0,
        };
        assert!(
            matches!(mlx_gen_z_image::quantum_pricing::quantum_program(&duplicate_req), Err(mlx_gen::Error::Unsupported(reason)) if reason == role_error)
        );
        let replay = IosPricingRequest {
            generation: None,
            ..duplicate_req
        };
        assert!(
            matches!(crate::sampling::price_metadata(&replay, token.token(), 0, 2, None), Err(mlx_gen::Error::Unsupported(reason)) if reason == role_error)
        );
        let base = crate::zimage::Z_IMAGE_TURBO_ID;
        for (p, aggregate, refs, masks, controls) in [
            (base, 0, 0, 0, 0),
            (base, 1, 1, 0, 0),
            (provider, 1, 0, 0, 1),
            (provider, 2, 1, 0, 1),
        ] {
            assert!(
                mlx_gen_z_image::quantum_pricing::validate_pricing_roles(
                    p, aggregate, refs, masks, controls
                )
                .is_ok(),
                "actual supported Z role partition must pass the pure provider rule"
            );
        }
        for (p, aggregate, refs, masks, controls) in [
            (base, 1, 0, 0, 1),
            (base, 2, 2, 0, 0),
            (provider, 2, 0, 0, 2),
            (provider, 2, 0, 1, 1),
            ("unknown-z-provider", 0, 0, 0, 0),
        ] {
            assert!(
                mlx_gen_z_image::quantum_pricing::validate_pricing_roles(
                    p, aggregate, refs, masks, controls
                )
                .is_err(),
                "unknown providers or unsupported Z role partitions must not acquire a family"
            );
        }
        let mut base_spec = z_spec.clone();
        base_spec.control = None;
        let unknown = GenerationRequest {
            prompt: "unknown zero-image role".into(),
            conditioning: vec![Conditioning::ConversationHistory { turns: Vec::new() }],
            ..Default::default()
        };
        assert_eq!(unknown.memory_reference_count(), 0);
        assert!(
            crate::work_mode(base, &base_spec, &crate::IosWork::Generate(unknown.clone())).is_err(),
            "a zero-image unknown kind must not become empty text work"
        );
        let text_mode = MemoryMode::TextToImage;
        let unknown_req = IosPricingRequest {
            provider: base,
            spec: &base_spec,
            mode: &text_mode,
            geometry: MemoryGeometry {
                reference_count: 0,
                ..duplicate_req.geometry
            },
            generation: Some(&unknown),
            ..duplicate_req
        };
        assert!(
            matches!(mlx_gen_z_image::quantum_pricing::quantum_program(&unknown_req),
            Err(mlx_gen::Error::Unsupported(reason)) if reason == "Z-Image pricing: unsupported conditioning kind")
        );
        let mut sdxl_carrier = duplicate.clone();
        sdxl_carrier.conditioning.pop();
        let sdxl_spec = crate::sdxl::sdxl_load_spec("sdxl", WeightsSource::Dir(root)).unwrap();
        let sdxl_live = IosPricingRequest {
            provider: "sdxl",
            spec: &sdxl_spec,
            mode: &mode,
            geometry: MemoryGeometry {
                reference_count: 0,
                ..duplicate_req.geometry
            },
            generation: Some(&sdxl_carrier),
            ..duplicate_req
        };
        assert!(
            matches!(mlx_gen_sdxl::quantum_pricing::quantum_program(&sdxl_live), Err(mlx_gen::Error::Unsupported(reason)) if reason == "sdxl pricing generation and admitted aggregate image counts differ")
        );
        let recipe = mlx_gen_sdxl::sampling::SamplingRecipe::from_request(&sdxl_carrier).unwrap();
        let sdxl_replay = IosPricingRequest {
            generation: None,
            ..sdxl_live
        };
        assert!(
            matches!(mlx_gen_sdxl::quantum_pricing::quantum_program_with_recipe(&sdxl_replay, &recipe,
            mlx_gen_sdxl::sampling::SamplingWorkFacts { reference_count: 0, mask_count: 0, control_count: 1 , reference_image: None}),
            Err(mlx_gen::Error::Unsupported(reason)) if reason == "sdxl captured recipe and geometry aggregate image counts differ")
        );
        let sdxl_valid_roles = IosPricingRequest {
            geometry: MemoryGeometry {
                reference_count: 1,
                ..sdxl_replay.geometry
            },
            ..sdxl_replay
        };
        let mut source_budget = mlx_gen_sdxl::sampling::SourceRequestBudget::bounded(
            crate::source_work::capture_requested_bytes(
                mlx_gen_sdxl::sampling::SamplingSourceView::from_request(&sdxl_carrier),
            )
            .unwrap(),
        );
        let actual_source =
            crate::SdxlWorkBinding::capture(&sdxl_carrier, &mut source_budget).unwrap();
        assert!(matches!(crate::sampling::price_metadata(&sdxl_valid_roles, &recipe.canonical_token(), 0, 1, actual_source.facts()),
            Err(mlx_gen::Error::Unsupported(reason)) if reason == "sdxl pricing Control conditioning count differs from loaded branches"),
            "valid scalar roles must reach the actual SDXL load-count guard; this is not a successful numeric price");
    }

    #[test]
    fn role_aliases_share_but_control_init_mask_and_ip_graphs_do_not() {
        public_role_boundaries_without_tensors();
        let role = |mode, refs: u32, masks: u32, controls: u32| {
            // Fixture arguments are TRUE roles; the existing wire receives their aggregate.
            let aggregate = refs
                .checked_add(masks)
                .and_then(|count| count.checked_add(controls))
                .unwrap();
            let variant = super::anchor_variant_for_roles(
                "sdxl",
                mode,
                "q4",
                Some("same-real-factory"),
                aggregate,
                masks,
                controls,
            );
            assert!(variant.is_ok(), "valid source role fixture must classify");
            variant.unwrap()
        };
        assert_eq!(role("reference", 1, 0, 0), role("image_to_image", 1, 0, 0));
        assert_eq!(role("text", 0, 0, 0), role("text_to_image", 0, 0, 0));
        let control = role("control", 0, 0, 1);
        let init = role("control", 1, 0, 1);
        let mask = role("edit", 1, 1, 0);
        assert_ne!(control, init);
        assert_ne!(
            init,
            role("image_to_image", 1, 0, 0),
            "active Control must not become plain init"
        );
        assert_ne!(
            control,
            role("control", 0, 0, 2),
            "configured multi-Control is a distinct source graph"
        );
        assert_ne!(init, mask);
        assert_ne!(role("image_to_image", 1, 0, 0), role("ip_adapter", 1, 0, 0));
        assert_ne!(
            super::anchor_variant_for_roles(
                crate::ios_admission::IRIS_RESTORE_ID,
                "restoration",
                "q4",
                None,
                0,
                0,
                0
            )
            .unwrap(),
            super::anchor_variant_for_roles(
                crate::ios_admission::IRIS_DEPTH_ID,
                "depth",
                "q4",
                None,
                0,
                0,
                0
            )
            .unwrap(),
        );

        // Real configured SDXL role selection, without loading a model or constructing an Array.
        use mlx_gen::{Conditioning, GenerationRequest, Image, WeightsSource};
        let image = || Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let mut spec =
            crate::sdxl::sdxl_load_spec("sdxl", WeightsSource::Dir("metadata-only".into()))
                .unwrap();
        spec.ip_adapter = Some(WeightsSource::File("metadata-only-ip".into()));
        let mut request = GenerationRequest {
            prompt: "role fixture".into(),
            strength: Some(0.9),
            conditioning: vec![Conditioning::Reference {
                image: image(),
                strength: Some(0.4),
            }],
            ..Default::default()
        };
        let actual_mode = |request: GenerationRequest, spec: &mlx_gen::LoadSpec| {
            crate::work_mode("sdxl", spec, &crate::IosWork::Generate(request))
        };
        assert_eq!(
            actual_mode(request.clone(), &spec).unwrap().as_key(),
            "ip_adapter"
        );
        request.sampler = Some("lcm".into());
        // The role predicate excludes IP, but the ACTUAL resolver currently refuses accel+Ref
        // before dispatch. Preserve that typed policy, not a fabricated accepted INIT family.
        assert!(!mlx_gen_sdxl::model::uses_ip_reference(
            true, true, false, 0, true
        ));
        let rejected = actual_mode(request.clone(), &spec);
        assert!(
            rejected.is_err(),
            "actual early acceleration+Reference gate must not be bypassed"
        );
        let rejected = rejected.unwrap_err();
        // Native sampling::invalid returns Msg, not Unsupported. Preserve its exact typed
        // failure/context across the bridge rather than relabeling it as missing evidence.
        assert!(matches!(rejected,
            crate::AdmissionError::Failed(mlx_gen::gen_core::Error::Msg(reason))
            if reason == "sdxl sampling: the \"lcm\" acceleration sampler is txt2img-only (no img2img reference) in this build"
        ));
        request.sampler = None;
        request
            .conditioning
            .push(Conditioning::Mask { image: image() });
        assert!(!mlx_gen_sdxl::model::uses_ip_reference(
            true, true, true, 0, false
        ));
        assert_eq!(
            actual_mode(request.clone(), &spec).unwrap().as_key(),
            "edit"
        );
        request.conditioning.pop();
        spec.control = Some(WeightsSource::File("metadata-only-control".into()));
        request.conditioning.push(Conditioning::Control {
            image: image(),
            kind: mlx_gen::ControlKind::Other("tile".into()),
            scale: Some(0.75),
        });
        assert_eq!(
            actual_mode(request.clone(), &spec).unwrap().as_key(),
            "control"
        );
        assert!(!mlx_gen_sdxl::model::uses_ip_reference(
            true, true, false, 1, false
        ));
        request.control_scale = Some(0.0);
        let recipe = mlx_gen_sdxl::sampling::SamplingRecipe::from_request(&request).unwrap();
        let token = recipe.canonical_token();
        request.control_scale = Some(99.0); // ignored by actual SDXL; per-Control scale stays owned.
        assert_eq!(
            token,
            mlx_gen_sdxl::sampling::SamplingRecipe::from_request(&request)
                .unwrap()
                .canonical_token()
        );
        recipe.apply_to(&mut request).unwrap();
        assert_eq!(request.strength, Some(0.9));
        assert!(
            matches!(&request.conditioning[0], Conditioning::Reference { strength: Some(value), .. } if *value == 0.4)
        );
        assert!(
            matches!(&request.conditioning[1], Conditioning::Control { scale: Some(value), .. } if *value == 0.75)
        );
        let resolved = mlx_gen_sdxl::sampling::ResolvedSampling::resolve(&request).unwrap();
        assert_eq!(resolved.effective_init_strength(true, false), Some(0.4));
    }

    #[test]
    fn unclassified_cardinality_never_becomes_a_raw_count_measurement_grid() {
        assert_eq!(super::reference_role_count(1, 0, 1).unwrap(), 0);
        assert_eq!(super::reference_role_count(2, 0, 1).unwrap(), 1);
        assert_eq!(super::reference_role_count(2, 1, 0).unwrap(), 1);
        assert!(super::reference_role_count(0, 0, 1).is_err());
        assert!(super::reference_role_count(u32::MAX, u32::MAX, 1).is_err());
        for (references, masks) in [(2, 0), (u32::MAX, 0), (3, 2)] {
            assert!(super::anchor_variant_for_roles(
                "sdxl", "edit", "q4", None, references, masks, 0,
            )
            .is_err());
        }
        assert!(
            super::anchor_variant_for_roles("sdxl", "ip_adapter", "q4", None, 0, 0, 0).is_err()
        );
        assert!(
            super::anchor_variant_for_roles("iris_3b_depth", "depth", "q4", None, 1, 0, 0).is_err()
        );
    }

    #[test]
    fn an_unproved_sampling_class_never_claims_component_additivity() {
        for mode in ["image_to_image", "edit", "control", "ip_adapter"] {
            assert_eq!(
                super::anchor_variant_for_sampling(
                    "sdxl",
                    mode,
                    "q4",
                    Some("unproved-factory-class")
                ),
                mode
            );
            assert_eq!(super::anchor_variant("sdxl", mode, "q4"), mode);
        }
        assert_eq!(
            super::anchor_variant_for_sampling(
                "sdxl",
                "text_to_image",
                "q4",
                Some("unproved-factory-class")
            ),
            "base"
        );
        assert!(super::non_additive_modes("sdxl", "q4").contains(&"image_to_image"));
    }

    #[test]
    fn every_registered_provider_is_priced() {
        let registry = crate::provider_registry().unwrap();
        for registration in registry.memory_strategy_registrations() {
            assert!(
                super::provider_pricing(registration.provider_id).is_some(),
                "{} has no counted iOS pricing",
                registration.provider_id
            );
        }
    }
}

/// HOST INTEGRATION CHECK over real snapshot HEADERS (no tensor payload, no graph, no device): the
/// catalog builds each provider's fully optimized candidate exactly as admission does
/// (`build_candidate` at the deepest implemented rung's cheapest selection) and prices it through
/// this dispatch — the request shape the anchor law hands the providers' pricing. Prints the
/// whole-run counted peak + the 512 MiB formula reserve against 6142 MiB at 512/768/1024.
/// `IOS_PRICING_SNAPSHOTS=<dir>` holds `<route>/<tier>/` snapshot directories (symlinks allowed);
/// a missing one is skipped. Run with `--ignored --nocapture`.
#[cfg(test)]
mod host_integration {
    use crate::ios_admission::{build_candidate, IosWork};
    use mlx_gen::gen_core::{
        GenerationRequest, MemoryNumericTier, MemoryStrategy, MemoryStrategySupport, Precision,
        Quant, WeightsSource,
    };
    use mlx_gen::ios_pricing::IosPricingRequest;

    #[test]
    #[ignore = "reads provisioned snapshot headers (IOS_PRICING_SNAPSHOTS)"]
    fn fully_optimized_candidates_price_through_the_catalog_dispatch() {
        let Some(root) = std::env::var_os("IOS_PRICING_SNAPSHOTS").map(std::path::PathBuf::from)
        else {
            println!("IOS_PRICING_SNAPSHOTS unset: nothing to price");
            return;
        };
        let registry = crate::provider_registry().unwrap();
        const MIB: u64 = 1 << 20;
        println!(
            "| provider | route | tier | edge | rung / selection | priced peak + 512 MiB | binding phase | vs 6142 |"
        );
        println!("|---|---|---|---:|---|---:|---|---|");
        let mut checked = 0;
        for (provider, route) in [
            ("sana_1600m", "sana_1600m"),
            ("sana_sprint_1600m", "sana_sprint_1600m"),
            ("z_image_turbo", "z_image_turbo"),
            ("sdxl", "sdxl"),
            ("sdxl", "realvisxl"),
            ("sdxl", "illustrious_xl_v2"),
        ] {
            for (tier, quant) in [
                ("q4", Some(Quant::Q4)),
                ("q8", Some(Quant::Q8)),
                ("bf16", None),
            ] {
                let dir = root.join(route).join(tier);
                if !dir.is_dir() {
                    continue;
                }
                let source = WeightsSource::Dir(dir);
                let mut spec = match provider {
                    "sdxl" => crate::sdxl::sdxl_load_spec(route, source).unwrap(),
                    id if crate::zimage::is_z_image(id) => {
                        crate::zimage::z_image_turbo_load_spec(source, None)
                    }
                    _ => crate::sana_load_spec(source),
                };
                spec.precision = Precision::Bf16;
                spec.quantize = quant;
                let contract = registry
                    .memory_strategy_contract(provider, &spec)
                    .unwrap()
                    .unwrap();
                let numeric = MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant,
                    component_precision_floors: &[],
                };
                let (strategy, selection) = MemoryStrategy::ALL
                    .into_iter()
                    .rev()
                    .filter(|s| {
                        contract.capability(*s).is_some_and(|c| {
                            matches!(c.support, MemoryStrategySupport::Implemented)
                        })
                    })
                    .find_map(|s| {
                        let space = contract.selection_space(s, numeric, false).ok()?;
                        space.last().copied().map(|sel| (s, sel))
                    })
                    .unwrap();
                for edge in [512u32, 768, 1024] {
                    let work = IosWork::Generate(GenerationRequest {
                        prompt: "A red ceramic teapot on a wooden table in daylight".into(),
                        width: edge,
                        height: edge,
                        count: 1,
                        ..Default::default()
                    });
                    let c = build_candidate(
                        &registry,
                        provider,
                        spec.clone(),
                        Some(selection),
                        strategy,
                        work,
                    )
                    .unwrap_or_else(|e| panic!("{provider}/{route}/{tier}/{edge}: {e}"));
                    let window = crate::ios_admission::token_window(&c).unwrap();
                    let req = IosPricingRequest {
                        provider,
                        spec: &c.spec,
                        mode: &c.context.mode,
                        geometry: c.context.geometry,
                        selection: &c.context.selection,
                        execution: &c.execution,
                        token_window: window,
                        generation: match &c.work {
                            IosWork::Generate(request) => Some(request),
                            _ => None,
                        },
                        transform: match &c.work {
                            IosWork::Restore(request) => Some(request),
                            _ => None,
                        },
                        depth: match &c.work {
                            IosWork::Depth(request) => Some(request),
                            _ => None,
                        },
                    };
                    let (program, plan) = super::price_request_live_set_plan(&registry, &req)
                        .unwrap_or_else(|e| panic!("{provider}/{route}/{tier}/{edge}: {e}"));
                    let priced = mlx_gen::ios_pricing::assemble_ios_pricing(&program);
                    let worst = priced.phases.iter().max_by_key(|p| p.peak_bytes()).unwrap();
                    let total = plan.unified_peak_bytes().unwrap()
                        + mlx_gen::ios_quantum::PROCESS_RESERVE_BYTES;
                    println!(
                        "| {provider} | {route} | {tier} | {edge} | {:?} {:?} | {} | {} ({}) | {} |",
                        strategy,
                        selection.parameters,
                        total.div_ceil(MIB),
                        worst.phase.as_key(),
                        worst.binding,
                        if total <= 6142 * MIB { "fits" } else { "OVER" }
                    );
                    assert!(
                        total <= 6142 * MIB,
                        "{provider}/{route}/{tier}/{edge} does not fit"
                    );
                    checked += 1;
                }
            }
        }
        println!("{checked} fully optimized cells priced through the catalog dispatch");
    }

    /// HOST: the REAL Sana catalog callback receives explicit execution facts.
    /// An analysis resource stop precedes snapshot access and cannot be replaced
    /// by a test-only bounder or an invented private step cap.
    #[test]
    fn sana_catalog_bounder_propagates_scope_and_analysis_budget() {
        use mlx_gen::gen_core::{
            GenerationMemory, GenerationRequest, MemoryGeometry, MemoryMode, MemorySelection,
            MemoryStrategy,
        };
        use mlx_gen::ios_pricing::{
            IosBoundRequest, IosExecutionFacts, IosExecutionStream, IosPricing, IosPricingRequest,
        };
        let spec = mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir(
            "/absent/sana-native-budget-must-refuse-before-source".into(),
        ));
        let selection = MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: mlx_gen::request_scope::loaded_tier(&spec),
        };
        let execution = GenerationMemory::default();
        let mode = MemoryMode::TextToImage;
        let generation = GenerationRequest {
            steps: Some(u32::MAX),
            ..Default::default()
        };
        for provider in ["sana_1600m", "sana_sprint_1600m"] {
            let (bounder, gate, premise) = super::provider_bounder_under(provider, |_| true)
                .expect("both served Sana providers expose their production source callback");
            assert!(
                premise.is_none(),
                "native Sana must not enable an unapproved retirement premise"
            );
            let req = IosPricingRequest {
                provider,
                spec: &spec,
                mode: &mode,
                geometry: MemoryGeometry {
                    width: generation.width,
                    height: generation.height,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                },
                selection: &selection,
                execution: &execution,
                token_window: 0,
                generation: Some(&generation),
                transform: None,
                depth: None,
            };
            let side = IosBoundRequest {
                pricing: &req,
                replay: None,
            };
            let mut facts = IosExecutionFacts {
                native_retirement: mlx_gen::ios_pricing::IosNativeRetirementExecution::Ordinary,
                stream: IosExecutionStream::Metal,
                ios_quantum_scope: false,
                analysis_budget_bytes: 0,
                callback_host: None,
            };
            assert!(gate(provider, &facts).is_err());
            assert!(matches!(bounder(&side, &IosPricing::default(), &side,
                &IosPricing::default(), &facts), Err(mlx_gen::Error::Unsupported(reason))
                if reason.contains("outside the iOS quantum")));
            facts.ios_quantum_scope = true;
            gate(provider, &facts).unwrap();
            assert!(
                matches!(bounder(&side, &IosPricing::default(), &side,
                &IosPricing::default(), &facts), Err(mlx_gen::Error::Unsupported(reason))
                if reason.contains("explicit host byte budget")),
                "{provider}: actual callback lost the caller's budget"
            );
            // The callback must use the REAL generation carrier, not trust a
            // smaller geometry or missing role supplied beside it.
            let mut wrong_geometry = generation.clone();
            wrong_geometry.width += 32;
            let mut wrong_roles = generation.clone();
            wrong_roles
                .conditioning
                .push(mlx_gen::Conditioning::Reference {
                    image: mlx_gen::Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0; 3],
                    },
                    strength: None,
                });
            let mut wrong_memory = generation.clone();
            wrong_memory.memory = Some(GenerationMemory {
                tile_vae_decode: true,
                ..Default::default()
            });
            for (changed, reason_part) in [
                (&wrong_geometry, "geometry/count"),
                (&wrong_roles, "reference role"),
                (&wrong_memory, "memory levers"),
            ] {
                let bad_req = IosPricingRequest {
                    generation: Some(changed),
                    ..req
                };
                let bad_side = IosBoundRequest {
                    pricing: &bad_req,
                    replay: None,
                };
                assert!(
                    matches!(bounder(&side, &IosPricing::default(), &bad_side,
                    &IosPricing::default(), &facts), Err(mlx_gen::Error::Unsupported(reason))
                    if reason.contains(reason_part)),
                    "{provider}: actual transport mismatch {reason_part} was not rejected"
                );
            }
        }
    }

    /// HOST: an Iris anchor replay is parsed only under its own task's recipe prefix, and one
    /// carrying conditioning roles an Iris task never takes refuses exactly, before any source is
    /// opened or the replay is reinterpreted (no files exist under this spec).
    #[test]
    fn iris_anchor_replay_resolves_only_its_own_token_and_no_roles() {
        use crate::sampling::IrisAnchorReplay;
        use mlx_gen::gen_core::{
            GenerationMemory, MemoryGeometry, MemoryMode, MemorySelection, MemoryStrategy,
        };
        use mlx_gen::ios_pricing::{
            IosBoundRequest, IosExecutionFacts, IosExecutionStream, IosPricing, IosPricingRequest,
            IosReplay,
        };
        use mlx_gen::LoadSpec;
        for (provider, foreign) in [
            ("iris_3b", "iris-depth1-00"),
            (crate::ios_admission::IRIS_DEPTH_ID, "iris1-00"),
            (crate::ios_admission::IRIS_RESTORE_ID, "iris-depth1-00"),
        ] {
            assert!(
                IrisAnchorReplay::parse(provider, foreign).is_err(),
                "{provider}"
            );
        }
        assert!(IrisAnchorReplay::parse("sana_1600m", "iris1-00").is_err());

        let scratch = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(mlx_gen::WeightsSource::Dir(scratch.path().join("absent")));
        let selection = MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: mlx_gen::request_scope::loaded_tier(&spec),
        };
        let execution = GenerationMemory::default();
        let mode = MemoryMode::TextToImage;
        let req = IosPricingRequest {
            provider: "iris_3b",
            spec: &spec,
            mode: &mode,
            geometry: MemoryGeometry {
                width: 32,
                height: 16,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            selection: &selection,
            execution: &execution,
            generation: None,
            transform: None,
            depth: None,
            token_window: 0,
        };
        let facts = IosExecutionFacts {
            native_retirement: mlx_gen::ios_pricing::IosNativeRetirementExecution::Ordinary,
            stream: IosExecutionStream::Metal,
            ios_quantum_scope: true,
            analysis_budget_bytes: 1 << 20,
            callback_host: Some(mlx_gen::ios_pricing::IosCallbackHost::NonAllocating),
        };
        let request = IosBoundRequest {
            pricing: &req,
            replay: None,
        };
        for roles in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
            let anchor = IosBoundRequest {
                pricing: &req,
                replay: Some(IosReplay {
                    token: "iris1-00",
                    true_reference_count: roles.0,
                    mask_count: roles.1,
                    control_count: roles.2,
                    source: None,
                }),
            };
            match super::iris_certified_bounder(
                &anchor,
                &IosPricing::default(),
                &request,
                &IosPricing::default(),
                &facts,
            ) {
                Err(mlx_gen::Error::Unsupported(reason)) => assert_eq!(
                    reason,
                    "iris_3b: Iris anchor replay carries conditioning roles the task does not take"
                ),
                other => panic!("{roles:?}: {other:?}"),
            }
        }
    }

    /// HOST: recorded anchor source facts reach a provider bounder only under their own type:
    /// SDXL refuses foreign-typed facts and Iris (which records none) refuses any, each exactly
    /// and before any source is opened (no files exist under this spec).
    #[test]
    fn anchor_replay_source_facts_reach_only_their_own_provider_type() {
        use mlx_gen::gen_core::{
            GenerationMemory, MemoryGeometry, MemoryMode, MemorySelection, MemoryStrategy,
        };
        use mlx_gen::ios_pricing::{
            IosBoundRequest, IosExecutionFacts, IosExecutionStream, IosPricing, IosPricingRequest,
            IosReplay, IosReplaySource,
        };
        use mlx_gen::LoadSpec;
        let scratch = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(mlx_gen::WeightsSource::Dir(scratch.path().join("absent")));
        let selection = MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: mlx_gen::request_scope::loaded_tier(&spec),
        };
        let execution = GenerationMemory::default();
        let mode = MemoryMode::TextToImage;
        let foreign: u32 = 7;
        let facts = IosExecutionFacts {
            native_retirement: mlx_gen::ios_pricing::IosNativeRetirementExecution::Ordinary,
            stream: IosExecutionStream::Cpu,
            ios_quantum_scope: true,
            analysis_budget_bytes: 1 << 20,
            callback_host: Some(mlx_gen::ios_pricing::IosCallbackHost::NonAllocating),
        };
        let cases: [(&str, mlx_gen::ios_pricing::IosCertifiedBounder, &str); 2] = [
            (
                crate::sdxl::SDXL_ID,
                super::sdxl_certified_bounder,
                "SDXL anchor replay source facts are not SamplingSourceFacts",
            ),
            (
                "iris_3b",
                super::iris_certified_bounder,
                "iris_3b: Iris anchor replay carries foreign provider source facts",
            ),
        ];
        for (provider, bounder, refusal) in cases {
            let req = IosPricingRequest {
                provider,
                spec: &spec,
                mode: &mode,
                geometry: MemoryGeometry {
                    width: 32,
                    height: 16,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                },
                selection: &selection,
                execution: &execution,
                generation: None,
                transform: None,
                depth: None,
                token_window: 0,
            };
            let anchor = IosBoundRequest {
                pricing: &req,
                replay: Some(IosReplay {
                    token: "unparsed",
                    true_reference_count: 0,
                    mask_count: 0,
                    control_count: 0,
                    source: Some(IosReplaySource(&foreign)),
                }),
            };
            let request = IosBoundRequest {
                pricing: &req,
                replay: None,
            };
            match bounder(
                &anchor,
                &IosPricing::default(),
                &request,
                &IosPricing::default(),
                &facts,
            ) {
                Err(mlx_gen::Error::Unsupported(reason)) => assert_eq!(reason, refusal),
                other => panic!("{provider}: {other:?}"),
            }
        }
    }

    /// HOST: SDXL's premise-mode bounder is selected ONLY for the exact approved premise id
    /// (never by default, never for a near-miss id, never for another provider), and its source
    /// result maps into certified bounds carrying exactly that premise with no host claim.
    #[test]
    fn sdxl_premise_mode_is_selected_only_by_its_exact_approved_id() {
        let id = super::sdxl_retirement_premise_id();
        assert_eq!(
            id,
            mlx_gen_sdxl::quantum_pricing::SdxlRetirementPremise::MetalSynchronizeRetirement.id()
        );
        let selected = |provider: &str, approves: &dyn Fn(&str) -> bool| {
            super::provider_bounder_under(provider, approves).map(|(_, _, premise)| premise)
        };
        assert_eq!(selected(crate::sdxl::SDXL_ID, &|_| false), Some(None));
        assert_eq!(
            selected(crate::sdxl::SDXL_ID, &|candidate| candidate == id),
            Some(Some(id))
        );
        let near_miss = format!("{id}-v2");
        assert_eq!(
            selected(crate::sdxl::SDXL_ID, &|candidate| candidate == near_miss),
            Some(None)
        );
        let proven_only = mlx_gen_sdxl::quantum_pricing::SdxlRetirementPremise::ProvenOnly.id();
        assert_eq!(
            selected(crate::sdxl::SDXL_ID, &|candidate| candidate == proven_only),
            Some(None)
        );
        assert_eq!(selected("iris_3b", &|_| true), Some(None));
        assert!(super::provider_bounder(crate::sdxl::SDXL_ID).is_some());
        let mapped = super::sdxl_premised(mlx_gen_sdxl::quantum_pricing::SdxlPremisedBounds {
            premise: id,
            bounds: Vec::new(),
        });
        assert_eq!(mapped.premises.len(), 1);
        assert_eq!(mapped.premises[0].id, id);
        assert_eq!(mapped.host, mlx_gen::ios_pricing::IosHostGrowth::Undeclared);
    }

    /// HOST: an Iris host claim is never treated as source-proven: a finite upper is Declared
    /// WITH the unapproved Rust toolchain requested-layout premise (so the default policy refuses
    /// it), and an unproved term stays the exact named gap with no premise added.
    #[test]
    fn iris_host_claims_carry_the_toolchain_premise_or_stay_unproved() {
        use mlx_gen::ios_pricing::{
            IosAnchorCandidate, IosHostGrowth, IosHostGrowthBound, IosMemoryCoordinate,
            IosMemoryDomain, IosWindowBound, RUST_TOOLCHAIN_LAYOUT_PREMISE_ID,
        };
        let bounds = vec![IosWindowBound::Transfer {
            domain: IosMemoryDomain::NativeAllocatorGrowth,
            coordinate: IosMemoryCoordinate::BeforeModelLoad,
            request_class: "r".into(),
            anchor_candidates: vec![IosAnchorCandidate {
                anchor_class: "a".into(),
                delta_growth_upper: 1,
                physical_anchor_lower_bound: None,
                witnesses: Vec::new(),
            }],
        }];
        let declared = super::iris_host_claim(bounds.clone(), Ok((10, 20)));
        assert_eq!(
            declared.host,
            IosHostGrowth::Declared(vec![IosHostGrowthBound {
                request_class: "r".into(),
                growth_upper: 10,
                os_stack_request_bytes: 20,
            }])
        );
        assert_eq!(declared.premises.len(), 1);
        assert_eq!(declared.premises[0].id, RUST_TOOLCHAIN_LAYOUT_PREMISE_ID);
        let unproved =
            super::iris_host_claim(bounds, Err(mlx_gen::Error::Unsupported("named gap".into())));
        assert!(unproved.premises.is_empty());
        assert!(
            matches!(unproved.host, IosHostGrowth::Unproved(ref reason) if reason.contains("named gap"))
        );
    }
}

#[cfg(test)]
mod m9_parity_tests {
    use crate::ios_admission::{
        build_candidate, token_window, IosWork, IRIS_DEPTH_ID, IRIS_RESTORE_ID,
    };
    use mlx_gen::gen_core::{
        admit_ios_request_live_set_plan, bind_ios_process_growth_envelope, GenerationRequest,
        Image, IosPlanAdmissionInput, IosProcessMemoryReading, LoadSpec, MemoryBudgetDomain,
        MemoryStrategy, TransformRequest, WeightsSource, IOS_APP_MEMORY_CAP_BYTES,
        IOS_APP_MEMORY_CAP_MIB,
    };
    use mlx_gen::ios_pricing::{
        assemble_ios_pricing, ios_phase_pressures_from_plan, IosPhase, IosPricingRequest,
        IosQuantumProgram,
    };
    use std::path::Path;

    const MIB: u64 = 1 << 20;

    fn write_sparse_headers(
        path: &Path,
        dtype: &str,
        elem_bytes: usize,
        headers: impl IntoIterator<Item = (String, Vec<usize>)>,
    ) {
        use std::io::Write;
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut map = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape) in headers {
            let bytes = shape.iter().product::<usize>() * elem_bytes;
            assert!(map
                .insert(
                    name,
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]})
                )
                .is_none());
            offset += bytes;
        }
        let header = serde_json::to_vec(&map).unwrap();
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.set_len((8 + header.len() + offset) as u64).unwrap();
    }

    fn write_sparse_bf16_headers(
        path: &Path,
        headers: impl IntoIterator<Item = (String, Vec<usize>)>,
    ) {
        write_sparse_headers(path, "BF16", 2, headers);
    }

    fn write_sdxl_headers(root: &Path) {
        crate::sdxl::tests::populate(root);
        let push_clip = |out: &mut Vec<(String, Vec<usize>)>,
                         cfg: mlx_gen_sdxl::config::ClipTextConfig| {
            let d = cfg.model_dims as usize;
            let mlp = d * 4;
            out.push((
                "text_model.embeddings.token_embedding.weight".into(),
                vec![cfg.vocab_size as usize, d],
            ));
            out.push((
                "text_model.embeddings.position_embedding.weight".into(),
                vec![cfg.max_length as usize, d],
            ));
            for i in 0..cfg.num_layers {
                let p = format!("text_model.encoder.layers.{i}");
                for ln in ["layer_norm1", "layer_norm2"] {
                    out.push((format!("{p}.{ln}.weight"), vec![d]));
                    out.push((format!("{p}.{ln}.bias"), vec![d]));
                }
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    out.push((format!("{p}.self_attn.{proj}.weight"), vec![d, d]));
                    out.push((format!("{p}.self_attn.{proj}.bias"), vec![d]));
                }
                out.push((format!("{p}.mlp.fc1.weight"), vec![mlp, d]));
                out.push((format!("{p}.mlp.fc1.bias"), vec![mlp]));
                out.push((format!("{p}.mlp.fc2.weight"), vec![d, mlp]));
                out.push((format!("{p}.mlp.fc2.bias"), vec![d]));
            }
            out.push(("text_model.final_layer_norm.weight".into(), vec![d]));
            out.push(("text_model.final_layer_norm.bias".into(), vec![d]));
            if let Some(proj) = cfg.projection_dim {
                out.push(("text_projection.weight".into(), vec![proj as usize, d]));
            }
        };
        let mut te1 = Vec::new();
        push_clip(&mut te1, mlx_gen_sdxl::config::ClipTextConfig::sdxl_te1());
        write_sparse_headers(&root.join("text_encoder/model.safetensors"), "F16", 2, te1);

        let mut te2 = Vec::new();
        push_clip(&mut te2, mlx_gen_sdxl::config::ClipTextConfig::sdxl_te2());
        write_sparse_headers(
            &root.join("text_encoder_2/model.safetensors"),
            "F16",
            2,
            te2,
        );

        let push_resnet = |out: &mut Vec<(String, Vec<usize>)>,
                           p: &str,
                           in_c: usize,
                           out_c: usize,
                           temb: Option<usize>| {
            out.push((format!("{p}.norm1.weight"), vec![in_c]));
            out.push((format!("{p}.norm1.bias"), vec![in_c]));
            out.push((format!("{p}.conv1.weight"), vec![out_c, in_c, 3, 3]));
            out.push((format!("{p}.conv1.bias"), vec![out_c]));
            if let Some(td) = temb {
                out.push((format!("{p}.time_emb_proj.weight"), vec![out_c, td]));
                out.push((format!("{p}.time_emb_proj.bias"), vec![out_c]));
            }
            out.push((format!("{p}.norm2.weight"), vec![out_c]));
            out.push((format!("{p}.norm2.bias"), vec![out_c]));
            out.push((format!("{p}.conv2.weight"), vec![out_c, out_c, 3, 3]));
            out.push((format!("{p}.conv2.bias"), vec![out_c]));
            if in_c != out_c {
                out.push((format!("{p}.conv_shortcut.weight"), vec![out_c, in_c, 1, 1]));
                out.push((format!("{p}.conv_shortcut.bias"), vec![out_c]));
            }
        };
        let push_transformer =
            |out: &mut Vec<(String, Vec<usize>)>, p: &str, ch: usize, layers: i32, ctx: usize| {
                out.push((format!("{p}.norm.weight"), vec![ch]));
                out.push((format!("{p}.norm.bias"), vec![ch]));
                out.push((format!("{p}.proj_in.weight"), vec![ch, ch]));
                out.push((format!("{p}.proj_in.bias"), vec![ch]));
                for l in 0..layers {
                    let b = format!("{p}.transformer_blocks.{l}");
                    for n in ["norm1", "norm2", "norm3"] {
                        out.push((format!("{b}.{n}.weight"), vec![ch]));
                        out.push((format!("{b}.{n}.bias"), vec![ch]));
                    }
                    for a in ["attn1", "attn2"] {
                        let kv = if a == "attn2" { ctx } else { ch };
                        out.push((format!("{b}.{a}.to_q.weight"), vec![ch, ch]));
                        out.push((format!("{b}.{a}.to_k.weight"), vec![ch, kv]));
                        out.push((format!("{b}.{a}.to_v.weight"), vec![ch, kv]));
                        out.push((format!("{b}.{a}.to_out.0.weight"), vec![ch, ch]));
                        out.push((format!("{b}.{a}.to_out.0.bias"), vec![ch]));
                    }
                    out.push((format!("{b}.ff.net.0.proj.weight"), vec![8 * ch, ch]));
                    out.push((format!("{b}.ff.net.0.proj.bias"), vec![8 * ch]));
                    out.push((format!("{b}.ff.net.2.weight"), vec![ch, 4 * ch]));
                    out.push((format!("{b}.ff.net.2.bias"), vec![ch]));
                }
                out.push((format!("{p}.proj_out.weight"), vec![ch, ch]));
                out.push((format!("{p}.proj_out.bias"), vec![ch]));
            };

        let ucfg = mlx_gen_sdxl::config::UNetConfig::sdxl_base();
        let temb = ucfg.time_embed_dim() as usize;
        let add_in = ucfg.projection_class_embeddings_input_dim.unwrap_or(2816) as usize;
        let c0 = ucfg.block_out_channels[0] as usize;
        let ctx = ucfg.cross_attention_dim[0] as usize;
        let mut unet = vec![
            (
                "conv_in.weight".into(),
                vec![c0, ucfg.in_channels as usize, 3, 3],
            ),
            ("conv_in.bias".into(), vec![c0]),
            ("time_embedding.linear_1.weight".into(), vec![temb, c0]),
            ("time_embedding.linear_1.bias".into(), vec![temb]),
            ("time_embedding.linear_2.weight".into(), vec![temb, temb]),
            ("time_embedding.linear_2.bias".into(), vec![temb]),
            ("add_embedding.linear_1.weight".into(), vec![temb, add_in]),
            ("add_embedding.linear_1.bias".into(), vec![temb]),
            ("add_embedding.linear_2.weight".into(), vec![temb, temb]),
            ("add_embedding.linear_2.bias".into(), vec![temb]),
        ];
        let n_u = ucfg.num_blocks();
        let mut skips = vec![c0];
        let mut cur = c0;
        for i in 0..n_u {
            let out_c = ucfg.block_out_channels[i] as usize;
            let has_attn = ucfg.down_block_types[i].contains("CrossAttn");
            for r in 0..ucfg.layers_per_block[i] {
                push_resnet(
                    &mut unet,
                    &format!("down_blocks.{i}.resnets.{r}"),
                    cur,
                    out_c,
                    Some(temb),
                );
                cur = out_c;
                if has_attn {
                    push_transformer(
                        &mut unet,
                        &format!("down_blocks.{i}.attentions.{r}"),
                        out_c,
                        ucfg.transformer_layers_per_block[i],
                        ctx,
                    );
                }
                skips.push(out_c);
            }
            if i < n_u - 1 {
                unet.push((
                    format!("down_blocks.{i}.downsamplers.0.conv.weight"),
                    vec![out_c, out_c, 3, 3],
                ));
                unet.push((
                    format!("down_blocks.{i}.downsamplers.0.conv.bias"),
                    vec![out_c],
                ));
                skips.push(out_c);
            }
        }
        push_resnet(&mut unet, "mid_block.resnets.0", cur, cur, Some(temb));
        push_transformer(
            &mut unet,
            "mid_block.attentions.0",
            cur,
            *ucfg.transformer_layers_per_block.last().unwrap(),
            ctx,
        );
        push_resnet(&mut unet, "mid_block.resnets.1", cur, cur, Some(temb));
        for k in 0..n_u {
            let ci = n_u - 1 - k;
            let out_c = ucfg.block_out_channels[ci] as usize;
            let has_attn = ucfg.up_block_types[ci].contains("CrossAttn");
            for r in 0..ucfg.layers_per_block[ci] + 1 {
                let skip = skips.pop().unwrap();
                push_resnet(
                    &mut unet,
                    &format!("up_blocks.{k}.resnets.{r}"),
                    cur + skip,
                    out_c,
                    Some(temb),
                );
                cur = out_c;
                if has_attn {
                    push_transformer(
                        &mut unet,
                        &format!("up_blocks.{k}.attentions.{r}"),
                        out_c,
                        ucfg.transformer_layers_per_block[ci],
                        ctx,
                    );
                }
            }
            if ci > 0 {
                unet.push((
                    format!("up_blocks.{k}.upsamplers.0.conv.weight"),
                    vec![out_c, out_c, 3, 3],
                ));
                unet.push((format!("up_blocks.{k}.upsamplers.0.conv.bias"), vec![out_c]));
            }
        }
        assert!(skips.is_empty());
        unet.push(("conv_norm_out.weight".into(), vec![cur]));
        unet.push(("conv_norm_out.bias".into(), vec![cur]));
        unet.push((
            "conv_out.weight".into(),
            vec![ucfg.out_channels as usize, cur, 3, 3],
        ));
        unet.push(("conv_out.bias".into(), vec![ucfg.out_channels as usize]));
        write_sparse_headers(
            &root.join("unet/diffusion_pytorch_model.safetensors"),
            "F16",
            2,
            unet,
        );

        let vcfg = mlx_gen_sdxl::config::VaeConfig::sdxl_base();
        let vc0 = vcfg.block_out_channels[0] as usize;
        let v_last = *vcfg.block_out_channels.last().unwrap() as usize;
        let n_v = vcfg.block_out_channels.len();
        let push_vae_attn = |out: &mut Vec<(String, Vec<usize>)>, p: &str, ch: usize| {
            out.push((format!("{p}.group_norm.weight"), vec![ch]));
            out.push((format!("{p}.group_norm.bias"), vec![ch]));
            for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                out.push((format!("{p}.{proj}.weight"), vec![ch, ch]));
                out.push((format!("{p}.{proj}.bias"), vec![ch]));
            }
        };
        let mut vae = vec![
            (
                "encoder.conv_in.weight".into(),
                vec![vc0, vcfg.in_channels as usize, 3, 3],
            ),
            ("encoder.conv_in.bias".into(), vec![vc0]),
        ];
        let mut vcur = vc0;
        for i in 0..n_v {
            let out_c = vcfg.block_out_channels[i] as usize;
            for r in 0..vcfg.layers_per_block {
                push_resnet(
                    &mut vae,
                    &format!("encoder.down_blocks.{i}.resnets.{r}"),
                    vcur,
                    out_c,
                    None,
                );
                vcur = out_c;
            }
            if i < n_v - 1 {
                vae.push((
                    format!("encoder.down_blocks.{i}.downsamplers.0.conv.weight"),
                    vec![out_c, out_c, 3, 3],
                ));
                vae.push((
                    format!("encoder.down_blocks.{i}.downsamplers.0.conv.bias"),
                    vec![out_c],
                ));
            }
        }
        push_resnet(
            &mut vae,
            "encoder.mid_block.resnets.0",
            v_last,
            v_last,
            None,
        );
        push_vae_attn(&mut vae, "encoder.mid_block.attentions.0", v_last);
        push_resnet(
            &mut vae,
            "encoder.mid_block.resnets.1",
            v_last,
            v_last,
            None,
        );
        vae.push(("encoder.conv_norm_out.weight".into(), vec![v_last]));
        vae.push(("encoder.conv_norm_out.bias".into(), vec![v_last]));
        vae.push((
            "encoder.conv_out.weight".into(),
            vec![vcfg.latent_channels_out as usize, v_last, 3, 3],
        ));
        vae.push((
            "encoder.conv_out.bias".into(),
            vec![vcfg.latent_channels_out as usize],
        ));
        vae.push((
            "quant_conv.weight".into(),
            vec![
                vcfg.latent_channels_out as usize,
                vcfg.latent_channels_out as usize,
                1,
                1,
            ],
        ));
        vae.push((
            "quant_conv.bias".into(),
            vec![vcfg.latent_channels_out as usize],
        ));
        vae.push((
            "post_quant_conv.weight".into(),
            vec![
                vcfg.latent_channels_in as usize,
                vcfg.latent_channels_in as usize,
                1,
                1,
            ],
        ));
        vae.push((
            "post_quant_conv.bias".into(),
            vec![vcfg.latent_channels_in as usize],
        ));
        vae.push((
            "decoder.conv_in.weight".into(),
            vec![v_last, vcfg.latent_channels_in as usize, 3, 3],
        ));
        vae.push(("decoder.conv_in.bias".into(), vec![v_last]));
        push_resnet(
            &mut vae,
            "decoder.mid_block.resnets.0",
            v_last,
            v_last,
            None,
        );
        push_vae_attn(&mut vae, "decoder.mid_block.attentions.0", v_last);
        push_resnet(
            &mut vae,
            "decoder.mid_block.resnets.1",
            v_last,
            v_last,
            None,
        );
        vcur = v_last;
        for i in 0..n_v {
            let out_c = vcfg.block_out_channels[n_v - 1 - i] as usize;
            for r in 0..vcfg.layers_per_block + 1 {
                push_resnet(
                    &mut vae,
                    &format!("decoder.up_blocks.{i}.resnets.{r}"),
                    vcur,
                    out_c,
                    None,
                );
                vcur = out_c;
            }
            if i < n_v - 1 {
                vae.push((
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv.weight"),
                    vec![out_c, out_c, 3, 3],
                ));
                vae.push((
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv.bias"),
                    vec![out_c],
                ));
            }
        }
        vae.push(("decoder.conv_norm_out.weight".into(), vec![vc0]));
        vae.push(("decoder.conv_norm_out.bias".into(), vec![vc0]));
        vae.push((
            "decoder.conv_out.weight".into(),
            vec![vcfg.out_channels as usize, vc0, 3, 3],
        ));
        vae.push((
            "decoder.conv_out.bias".into(),
            vec![vcfg.out_channels as usize],
        ));
        write_sparse_headers(
            &root.join("vae/diffusion_pytorch_model.safetensors"),
            "F32",
            4,
            vae,
        );
    }

    fn write_sana_headers(root: &Path) -> LoadSpec {
        let gemma_layers = mlx_gen_sana::Gemma2Config::gemma_2_2b().num_layers;
        let trunk_layers = mlx_gen_sana::SanaTransformerConfig::sana_1600m().num_layers;
        let mut te_headers = vec![("model.embed_tokens.weight".to_string(), vec![8, 8])];
        for i in 0..gemma_layers {
            for l in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                te_headers.push((format!("model.layers.{i}.{l}.weight"), vec![8, 8]));
            }
        }
        write_sparse_bf16_headers(
            &root.join("text_encoder/gemma-2-2b-it.safetensors"),
            te_headers,
        );

        let mut trunk_headers = vec![
            ("patch_embed.proj.weight".to_string(), vec![8, 8]),
            ("proj_out.weight".into(), vec![8, 8]),
            ("caption_projection.linear_1.weight".into(), vec![8, 8]),
            ("caption_projection.linear_2.weight".into(), vec![8, 8]),
            ("time_embed.linear.weight".into(), vec![8, 8]),
            (
                "time_embed.emb.timestep_embedder.linear_1.weight".into(),
                vec![8, 8],
            ),
            (
                "time_embed.emb.timestep_embedder.linear_2.weight".into(),
                vec![8, 8],
            ),
            (
                "time_embed.timestep_embedder.linear_1.weight".into(),
                vec![8, 8],
            ),
            (
                "time_embed.timestep_embedder.linear_2.weight".into(),
                vec![8, 8],
            ),
            (
                "time_embed.guidance_embedder.linear_1.weight".into(),
                vec![8, 8],
            ),
            (
                "time_embed.guidance_embedder.linear_2.weight".into(),
                vec![8, 8],
            ),
        ];
        for i in 0..trunk_layers {
            for leaf in [
                "ff.conv_inverted",
                "ff.conv_depth",
                "ff.conv_point",
                "attn2.to_q",
                "attn2.to_k",
                "attn2.to_v",
                "attn2.to_out.0",
                "attn1.to_q",
                "attn1.to_k",
                "attn1.to_v",
                "attn1.to_out.0",
            ] {
                trunk_headers.push((format!("transformer_blocks.{i}.{leaf}.weight"), vec![8, 8]));
            }
        }
        write_sparse_bf16_headers(&root.join("transformer/a.safetensors"), trunk_headers);
        write_sparse_bf16_headers(
            &root.join("vae/a.safetensors"),
            [
                ("decoder.conv.weight".to_string(), vec![8, 8]),
                ("encoder.conv.weight".to_string(), vec![8, 8]),
            ],
        );
        std::fs::write(
            root.join("text_encoder/tokenizer.json"),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../contracts/gen-core/tests/fixtures/tiny_gemma3_tokenizer.json"
            )),
        )
        .unwrap();
        crate::sana_load_spec(WeightsSource::Dir(root.to_owned()))
    }

    fn write_anima_headers(root: &Path) -> LoadSpec {
        let dit_cfg = mlx_gen_anima::config::DitConfig::anima();
        let cond_cfg = mlx_gen_anima::config::ConditionerConfig::anima();
        let qwen_cfg = mlx_gen_anima::config::Qwen3Config::anima();

        let hidden = dit_cfg.hidden_size();
        let adaln = dit_cfg.adaln_lora_dim;
        let ctx = dit_cfg.text_embed_dim;
        let head = dit_cfg.attention_head_dim;
        let ff = (hidden as f32 * dit_cfg.mlp_ratio) as usize;
        let (pt, ph, pw) = dit_cfg.patch_size;
        let patch_in = dit_cfg.patch_in_channels() * pt * ph * pw;
        let patch_out = pt * ph * pw * dit_cfg.out_channels;

        let mut dit_headers: Vec<(String, Vec<usize>)> = Vec::new();
        for i in 0..dit_cfg.num_layers {
            let b = format!("net.blocks.{i}");
            for attn in ["self_attn", "cross_attn"] {
                let kv_in = if attn == "cross_attn" { ctx } else { hidden };
                dit_headers.push((format!("{b}.{attn}.q_proj.weight"), vec![hidden, hidden]));
                dit_headers.push((format!("{b}.{attn}.k_proj.weight"), vec![hidden, kv_in]));
                dit_headers.push((format!("{b}.{attn}.v_proj.weight"), vec![hidden, kv_in]));
                dit_headers.push((
                    format!("{b}.{attn}.output_proj.weight"),
                    vec![hidden, hidden],
                ));
                dit_headers.push((format!("{b}.{attn}.q_norm.weight"), vec![head]));
                dit_headers.push((format!("{b}.{attn}.k_norm.weight"), vec![head]));
            }
            dit_headers.push((format!("{b}.mlp.layer1.weight"), vec![ff, hidden]));
            dit_headers.push((format!("{b}.mlp.layer2.weight"), vec![hidden, ff]));
            for norm in [
                "adaln_modulation_self_attn",
                "adaln_modulation_cross_attn",
                "adaln_modulation_mlp",
            ] {
                dit_headers.push((format!("{b}.{norm}.1.weight"), vec![adaln, hidden]));
                dit_headers.push((format!("{b}.{norm}.2.weight"), vec![3 * hidden, adaln]));
            }
        }
        dit_headers.push((
            "net.x_embedder.proj.1.weight".into(),
            vec![hidden, patch_in],
        ));
        dit_headers.push((
            "net.t_embedder.1.linear_1.weight".into(),
            vec![hidden, hidden],
        ));
        dit_headers.push((
            "net.t_embedder.1.linear_2.weight".into(),
            vec![3 * hidden, hidden],
        ));
        dit_headers.push(("net.t_embedding_norm.weight".into(), vec![hidden]));
        dit_headers.push((
            "net.final_layer.adaln_modulation.1.weight".into(),
            vec![adaln, hidden],
        ));
        dit_headers.push((
            "net.final_layer.adaln_modulation.2.weight".into(),
            vec![2 * hidden, adaln],
        ));
        dit_headers.push((
            "net.final_layer.linear.weight".into(),
            vec![patch_out, hidden],
        ));

        let d = cond_cfg.model_dim;
        let src = cond_cfg.source_dim;
        let chd = cond_cfg.head_dim();
        let cff = (cond_cfg.mlp_ratio * d as f32).round() as usize;
        let p = "net.llm_adapter";
        dit_headers.push((
            format!("{p}.embed.weight"),
            vec![cond_cfg.target_vocab_size, d],
        ));
        for i in 0..cond_cfg.num_layers {
            let b = format!("{p}.blocks.{i}");
            for (attn, kv_in) in [("self_attn", d), ("cross_attn", src)] {
                dit_headers.push((format!("{b}.{attn}.q_proj.weight"), vec![d, d]));
                dit_headers.push((format!("{b}.{attn}.k_proj.weight"), vec![d, kv_in]));
                dit_headers.push((format!("{b}.{attn}.v_proj.weight"), vec![d, kv_in]));
                dit_headers.push((format!("{b}.{attn}.o_proj.weight"), vec![d, d]));
                dit_headers.push((format!("{b}.{attn}.q_norm.weight"), vec![chd]));
                dit_headers.push((format!("{b}.{attn}.k_norm.weight"), vec![chd]));
            }
            for norm in ["norm_self_attn", "norm_cross_attn", "norm_mlp"] {
                dit_headers.push((format!("{b}.{norm}.weight"), vec![d]));
            }
            dit_headers.push((format!("{b}.mlp.0.weight"), vec![cff, d]));
            dit_headers.push((format!("{b}.mlp.0.bias"), vec![cff]));
            dit_headers.push((format!("{b}.mlp.2.weight"), vec![d, cff]));
            dit_headers.push((format!("{b}.mlp.2.bias"), vec![d]));
        }
        dit_headers.push((format!("{p}.out_proj.weight"), vec![cond_cfg.target_dim, d]));
        dit_headers.push((format!("{p}.out_proj.bias"), vec![cond_cfg.target_dim]));
        dit_headers.push((format!("{p}.norm.weight"), vec![cond_cfg.target_dim]));
        write_sparse_bf16_headers(
            &root
                .join("split_files/diffusion_models")
                .join(mlx_gen_anima::config::Variant::Turbo.dit_filename()),
            dit_headers,
        );

        let h = qwen_cfg.hidden_size as usize;
        let inter = h * 3;
        let qd = (qwen_cfg.n_heads * qwen_cfg.head_dim) as usize;
        let kvd = (qwen_cfg.n_kv_heads * qwen_cfg.head_dim) as usize;
        let mut te_headers = vec![(
            "model.embed_tokens.weight".to_string(),
            vec![qwen_cfg.vocab_size as usize, h],
        )];
        for i in 0..qwen_cfg.n_layers {
            let b = format!("model.layers.{i}");
            te_headers.push((format!("{b}.input_layernorm.weight"), vec![h]));
            te_headers.push((format!("{b}.post_attention_layernorm.weight"), vec![h]));
            te_headers.push((format!("{b}.self_attn.q_proj.weight"), vec![qd, h]));
            te_headers.push((format!("{b}.self_attn.k_proj.weight"), vec![kvd, h]));
            te_headers.push((format!("{b}.self_attn.v_proj.weight"), vec![kvd, h]));
            te_headers.push((format!("{b}.self_attn.o_proj.weight"), vec![h, qd]));
            te_headers.push((
                format!("{b}.self_attn.q_norm.weight"),
                vec![qwen_cfg.head_dim as usize],
            ));
            te_headers.push((
                format!("{b}.self_attn.k_norm.weight"),
                vec![qwen_cfg.head_dim as usize],
            ));
            te_headers.push((format!("{b}.mlp.gate_proj.weight"), vec![inter, h]));
            te_headers.push((format!("{b}.mlp.up_proj.weight"), vec![inter, h]));
            te_headers.push((format!("{b}.mlp.down_proj.weight"), vec![h, inter]));
        }
        te_headers.push(("model.norm.weight".into(), vec![h]));
        write_sparse_bf16_headers(
            &root.join("split_files/text_encoders/qwen_3_06b_base.safetensors"),
            te_headers,
        );

        let (d1, d2, d4) = (96usize, 192, 384);
        let mut vae_headers: Vec<(String, Vec<usize>)> = Vec::new();
        let push_res = |out: &mut Vec<(String, Vec<usize>)>, p: String, i: usize, o: usize| {
            out.push((format!("{p}.residual.0.gamma"), vec![i, 1, 1, 1]));
            out.push((format!("{p}.residual.2.weight"), vec![o, i, 3, 3, 3]));
            out.push((format!("{p}.residual.2.bias"), vec![o]));
            out.push((format!("{p}.residual.3.gamma"), vec![o, 1, 1, 1]));
            out.push((format!("{p}.residual.6.weight"), vec![o, o, 3, 3, 3]));
            out.push((format!("{p}.residual.6.bias"), vec![o]));
            if i != o {
                out.push((format!("{p}.shortcut.weight"), vec![o, i, 1, 1, 1]));
                out.push((format!("{p}.shortcut.bias"), vec![o]));
            }
        };
        for side in ["encoder", "decoder"] {
            push_res(&mut vae_headers, format!("{side}.middle.0"), d4, d4);
            push_res(&mut vae_headers, format!("{side}.middle.2"), d4, d4);
            vae_headers.push((format!("{side}.middle.1.norm.gamma"), vec![d4, 1, 1]));
            vae_headers.push((
                format!("{side}.middle.1.to_qkv.weight"),
                vec![3 * d4, d4, 1, 1],
            ));
            vae_headers.push((format!("{side}.middle.1.to_qkv.bias"), vec![3 * d4]));
            vae_headers.push((format!("{side}.middle.1.proj.weight"), vec![d4, d4, 1, 1]));
            vae_headers.push((format!("{side}.middle.1.proj.bias"), vec![d4]));
        }
        push_res(&mut vae_headers, "encoder.downsamples.0".into(), d1, d1);
        push_res(&mut vae_headers, "encoder.downsamples.1".into(), d1, d1);
        push_res(&mut vae_headers, "encoder.downsamples.3".into(), d1, d2);
        push_res(&mut vae_headers, "encoder.downsamples.4".into(), d2, d2);
        push_res(&mut vae_headers, "encoder.downsamples.6".into(), d2, d4);
        push_res(&mut vae_headers, "encoder.downsamples.7".into(), d4, d4);
        push_res(&mut vae_headers, "encoder.downsamples.9".into(), d4, d4);
        push_res(&mut vae_headers, "encoder.downsamples.10".into(), d4, d4);
        for (i, (a, b)) in [
            (0, (d4, d4)),
            (1, (d4, d4)),
            (2, (d4, d4)),
            (4, (d2, d4)),
            (5, (d4, d4)),
            (6, (d4, d4)),
            (8, (d2, d2)),
            (9, (d2, d2)),
            (10, (d2, d2)),
            (12, (d1, d1)),
            (13, (d1, d1)),
            (14, (d1, d1)),
        ] {
            push_res(&mut vae_headers, format!("decoder.upsamples.{i}"), a, b);
        }
        vae_headers.push(("encoder.conv1.weight".into(), vec![d1, 3, 3, 3, 3]));
        vae_headers.push(("encoder.conv1.bias".into(), vec![d1]));
        for (i, ch, time) in [(2, d1, false), (5, d2, true), (8, d4, true)] {
            vae_headers.push((
                format!("encoder.downsamples.{i}.resample.1.weight"),
                vec![ch, ch, 3, 3],
            ));
            vae_headers.push((format!("encoder.downsamples.{i}.resample.1.bias"), vec![ch]));
            if time {
                vae_headers.push((
                    format!("encoder.downsamples.{i}.time_conv.weight"),
                    vec![ch, ch, 3, 1, 1],
                ));
                vae_headers.push((format!("encoder.downsamples.{i}.time_conv.bias"), vec![ch]));
            }
        }
        vae_headers.push(("encoder.head.0.gamma".into(), vec![d4, 1, 1, 1]));
        vae_headers.push(("encoder.head.2.weight".into(), vec![32, d4, 3, 3, 3]));
        vae_headers.push(("encoder.head.2.bias".into(), vec![32]));
        vae_headers.push(("conv1.weight".into(), vec![32, 32, 1, 1, 1]));
        vae_headers.push(("conv1.bias".into(), vec![32]));
        vae_headers.push(("conv2.weight".into(), vec![16, 16, 1, 1, 1]));
        vae_headers.push(("conv2.bias".into(), vec![16]));
        vae_headers.push(("decoder.conv1.weight".into(), vec![d4, 16, 3, 3, 3]));
        vae_headers.push(("decoder.conv1.bias".into(), vec![d4]));
        for (i, out, inp, time) in [(3, d2, d4, true), (7, d2, d4, true), (11, d1, d2, false)] {
            vae_headers.push((
                format!("decoder.upsamples.{i}.resample.1.weight"),
                vec![out, inp, 3, 3],
            ));
            vae_headers.push((format!("decoder.upsamples.{i}.resample.1.bias"), vec![out]));
            if time {
                vae_headers.push((
                    format!("decoder.upsamples.{i}.time_conv.weight"),
                    vec![2 * inp, inp, 3, 1, 1],
                ));
                vae_headers.push((
                    format!("decoder.upsamples.{i}.time_conv.bias"),
                    vec![2 * inp],
                ));
            }
        }
        vae_headers.push(("decoder.head.0.gamma".into(), vec![d1, 1, 1, 1]));
        vae_headers.push(("decoder.head.2.weight".into(), vec![3, d1, 3, 3, 3]));
        vae_headers.push(("decoder.head.2.bias".into(), vec![3]));
        write_sparse_bf16_headers(
            &root.join("split_files/vae/qwen_image_vae.safetensors"),
            vae_headers,
        );
        crate::anima_turbo_load_spec(WeightsSource::Dir(root.to_owned()))
    }

    fn legacy_incremental_admits(
        required_bytes: u64,
        now: IosProcessMemoryReading,
        at_admission: IosProcessMemoryReading,
        cap_bytes: u64,
    ) -> bool {
        let realized = match (now.footprint_bytes, at_admission.footprint_bytes) {
            (Some(current), Some(admitted)) => current.saturating_sub(admitted),
            _ => match (at_admission.available_bytes, now.available_bytes) {
                (Some(then), Some(current)) => then.saturating_sub(current),
                _ => 0,
            },
        };
        let remaining = required_bytes.saturating_sub(realized);
        let held = now
            .footprint_bytes
            .or_else(|| {
                at_admission
                    .footprint_bytes
                    .map(|f| f.saturating_add(realized))
            })
            .unwrap_or(0);
        let Some(projected) = held.checked_add(remaining) else {
            return false;
        };
        projected <= cap_bytes && now.available_bytes.is_none_or(|avail| remaining <= avail)
    }

    fn price_candidate(
        registry: &crate::ProviderRegistry,
        c: &crate::IosCandidate,
    ) -> (IosQuantumProgram, mlx_gen::gen_core::RequestLiveSetPlan) {
        let window = token_window(c).unwrap();
        let req = IosPricingRequest {
            provider: &c.provider,
            spec: &c.spec,
            mode: &c.context.mode,
            geometry: c.context.geometry,
            selection: &c.context.selection,
            execution: &c.execution,
            token_window: window,
            generation: match &c.work {
                IosWork::Generate(r) => Some(r),
                _ => None,
            },
            transform: match &c.work {
                IosWork::Restore(r) => Some(r),
                _ => None,
            },
            depth: match &c.work {
                IosWork::Depth(r) => Some(r),
                _ => None,
            },
        };
        super::price_request_live_set_plan(registry, &req)
            .unwrap_or_else(|e| panic!("price_request_live_set_plan({}): {e}", c.provider))
    }

    /// M9 + E3 + MEM-6: compare legacy vs plan-based pricing, cold/resident/falling-headroom
    /// incremental capacity decisions, and absolute cap across all 7 iOS families (9 routes).
    #[test]
    fn seven_route_plan_bytes_and_incremental_decisions_match_pre_edit_baseline() {
        let registry = crate::provider_registry().unwrap();
        let sana_dir = tempfile::tempdir().unwrap();
        let sdxl_dir = tempfile::tempdir().unwrap();
        let anima_dir = tempfile::tempdir().unwrap();
        let z_dir = tempfile::tempdir().unwrap();

        let sana_spec = write_sana_headers(sana_dir.path());
        write_sdxl_headers(sdxl_dir.path());
        let anima_spec = write_anima_headers(anima_dir.path());
        let z_control_path = z_dir.path().join("control.safetensors");
        crate::ios_admission::write_z_image_public_fixture(z_dir.path(), &z_control_path);
        let z_control = WeightsSource::File(z_control_path);

        let iris_fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../mlx-gen-iris/tests/fixtures");
        let mut iris_spec =
            LoadSpec::new(WeightsSource::Dir(iris_fixtures.join("tiny-snapshot/iris")));
        iris_spec.components.insert(
            "text_encoder".into(),
            WeightsSource::Dir(iris_fixtures.join("tiny-snapshot/text_encoder")),
        );
        let iris_restore_spec = LoadSpec::new(WeightsSource::Dir(
            iris_fixtures.join("tiny-snapshot/upscaler"),
        ));
        let iris_depth_spec = LoadSpec::new(WeightsSource::Dir(iris_fixtures.join("tiny-depth")));

        let gen = |edge| {
            IosWork::Generate(GenerationRequest {
                prompt: "m9 parity".into(),
                width: edge,
                height: edge,
                count: 1,
                ..Default::default()
            })
        };
        let img = |edge| Image {
            width: edge,
            height: edge,
            pixels: vec![0; (edge * edge * 3) as usize],
        };

        let sana_base = build_candidate(
            &registry,
            "sana_1600m",
            sana_spec.clone(),
            None,
            MemoryStrategy::BoundedDecode,
            gen(512),
        )
        .unwrap();
        let sana_sprint = build_candidate(
            &registry,
            "sana_sprint_1600m",
            sana_spec,
            None,
            MemoryStrategy::BoundedDecode,
            gen(512),
        )
        .unwrap();
        let sdxl_cand = crate::sdxl::tests::candidate(
            &registry,
            sdxl_dir.path(),
            "sdxl",
            512,
            None,
            "text_to_image",
        );
        let anima_cand = build_candidate(
            &registry,
            crate::ANIMA_TURBO_ID,
            crate::anima_turbo_load_spec(anima_spec.weights.clone()),
            None,
            MemoryStrategy::BoundedTransformerResidency,
            gen(512),
        )
        .unwrap();
        let mut z_base_spec = crate::zimage::z_image_turbo_load_spec(
            WeightsSource::Dir(z_dir.path().to_owned()),
            None,
        );
        z_base_spec.quantize = Some(mlx_gen::gen_core::Quant::Q8);
        let z_base = build_candidate(
            &registry,
            crate::zimage::Z_IMAGE_TURBO_ID,
            z_base_spec,
            None,
            MemoryStrategy::BoundedTransformerResidency,
            crate::zimage::tests::work("text", 512),
        )
        .unwrap();
        let mut z_ctrl_spec = crate::zimage::z_image_turbo_load_spec(
            WeightsSource::Dir(z_dir.path().to_owned()),
            Some(z_control),
        );
        z_ctrl_spec.quantize = Some(mlx_gen::gen_core::Quant::Q8);
        let z_ctrl = build_candidate(
            &registry,
            crate::zimage::Z_IMAGE_TURBO_CONTROL_ID,
            z_ctrl_spec,
            None,
            MemoryStrategy::BoundedTransformerResidency,
            crate::zimage::tests::work("control", 512),
        )
        .unwrap();
        let iris_gen = build_candidate(
            &registry,
            "iris_3b",
            crate::configured_load_form(
                &registry,
                "iris_3b",
                &iris_spec,
                MemoryStrategy::BoundedTransformerResidency,
            )
            .unwrap(),
            None,
            MemoryStrategy::BoundedTransformerResidency,
            gen(32),
        )
        .unwrap();
        let iris_restore = build_candidate(
            &registry,
            IRIS_RESTORE_ID,
            crate::configured_load_form(
                &registry,
                IRIS_RESTORE_ID,
                &iris_restore_spec,
                MemoryStrategy::BoundedTransformerResidency,
            )
            .unwrap(),
            None,
            MemoryStrategy::BoundedTransformerResidency,
            IosWork::Restore(TransformRequest {
                image: img(32),
                ..Default::default()
            }),
        )
        .unwrap();
        let iris_depth = build_candidate(
            &registry,
            IRIS_DEPTH_ID,
            crate::configured_load_form(
                &registry,
                IRIS_DEPTH_ID,
                &iris_depth_spec,
                MemoryStrategy::BoundedTransformerResidency,
            )
            .unwrap(),
            None,
            MemoryStrategy::BoundedTransformerResidency,
            IosWork::Depth(gen_core_iris::depth::DepthRequest {
                image: img(32),
                ..Default::default()
            }),
        )
        .unwrap();

        let routes = [
            ("sana_1600m", &sana_base, None),
            ("sana_sprint_1600m", &sana_sprint, None),
            ("sdxl", &sdxl_cand, None),
            ("anima_turbo", &anima_cand, None),
            ("z_image_turbo", &z_base, None),
            ("z_image_turbo_control", &z_ctrl, None),
            ("iris_3b", &iris_gen, None),
            (
                "iris_3b_restore",
                &iris_restore,
                Some((1_875_944_u64, 89_usize)),
            ),
            ("iris_3b_depth", &iris_depth, Some((944_656, 34))),
        ];

        for (label, candidate, expected_baseline) in routes {
            let (program, plan) = price_candidate(&registry, candidate);
            let pricing = assemble_ios_pricing(&program);
            let plan_peak = plan.unified_peak_bytes().unwrap();
            assert_eq!(
                plan_peak,
                pricing.peak_bytes(),
                "{label}: RequestLiveSetPlan peak diverges from IosQuantumProgram peak"
            );
            if let Some((expected_peak, expected_windows)) = expected_baseline {
                assert_eq!(
                    plan_peak, expected_peak,
                    "{label}: pre-edit peak byte baseline mismatch"
                );
                assert_eq!(
                    program.windows.len(),
                    expected_windows,
                    "{label}: pre-edit window count mismatch"
                );
                assert!(
                    plan.operations.len() >= expected_windows,
                    "{label}: RequestLiveSetPlan operation count smaller than window count"
                );
            }
            let pressures = ios_phase_pressures_from_plan(&plan, &program.absent_phases).unwrap();
            for p in &pricing.phases {
                assert_eq!(
                    pressures.get(&p.phase).copied(),
                    Some(p.peak_bytes()),
                    "{label}: phase {:?} pressure mismatch",
                    p.phase
                );
            }
            let unified = plan
                .price_domain(MemoryBudgetDomain::UnifiedMemory)
                .unwrap();
            assert_eq!(unified.request_peak_bytes, plan_peak);

            let contract = registry
                .memory_strategy_contract(&candidate.provider, &candidate.spec)
                .unwrap()
                .unwrap();
            let lifetimes = super::route_lifetimes(&registry, &candidate.provider);
            let margin = 32 * MIB;
            let required = plan_peak + margin;
            let resident_delta = (plan_peak / 3).max(1);

            let run_new =
                |now: IosProcessMemoryReading, at_adm: IosProcessMemoryReading, cap_bytes: u64| {
                    admit_ios_request_live_set_plan(IosPlanAdmissionInput {
                        contract: &contract,
                        lifetimes: &lifetimes,
                        selection: &candidate.context.selection,
                        plan: &plan,
                        margin_bytes: margin,
                        now,
                        at_admission: at_adm,
                        cap_bytes,
                    })
                };

            let baseline = 100 * MIB;
            let effective_cap = IOS_APP_MEMORY_CAP_BYTES.max(baseline + required + MIB);
            let cold_adm = IosProcessMemoryReading {
                footprint_bytes: Some(baseline),
                available_bytes: Some(required),
            };
            let cold_under = IosProcessMemoryReading {
                footprint_bytes: Some(baseline),
                available_bytes: Some(required - 1),
            };
            let warm_fit = IosProcessMemoryReading {
                footprint_bytes: Some(baseline + resident_delta),
                available_bytes: Some(required - resident_delta),
            };
            let warm_under = IosProcessMemoryReading {
                footprint_bytes: Some(baseline + resident_delta),
                available_bytes: Some(required - resident_delta - 1),
            };
            let falling_refuse = IosProcessMemoryReading {
                footprint_bytes: Some(baseline),
                available_bytes: Some(required - 1),
            };
            let unrelated_resident_base = IosProcessMemoryReading {
                footprint_bytes: Some(baseline + 2_000 * MIB),
                available_bytes: Some(required - 1),
            };
            let cap_fit = IosProcessMemoryReading {
                footprint_bytes: Some(effective_cap - required),
                available_bytes: Some(required),
            };
            let cap_over = IosProcessMemoryReading {
                footprint_bytes: Some(effective_cap - required + 1),
                available_bytes: Some(required),
            };

            let mut scenarios = vec![
                ("cold_fit", cold_adm, cold_adm, effective_cap, true),
                (
                    "cold_1b_under",
                    cold_under,
                    cold_under,
                    effective_cap,
                    false,
                ),
                ("warm_resident_fit", warm_fit, cold_adm, effective_cap, true),
                (
                    "warm_resident_1b_under",
                    warm_under,
                    cold_adm,
                    effective_cap,
                    false,
                ),
                (
                    "falling_headroom_no_growth",
                    falling_refuse,
                    cold_adm,
                    effective_cap,
                    false,
                ),
                (
                    "unrelated_preexisting_footprint",
                    unrelated_resident_base,
                    unrelated_resident_base,
                    effective_cap,
                    false,
                ),
                ("cap_exact_fit", cap_fit, cap_fit, effective_cap, true),
                ("cap_1b_over", cap_over, cap_over, effective_cap, false),
            ];
            if baseline + required > IOS_APP_MEMORY_CAP_BYTES {
                scenarios.push((
                    "exceeds_ios_app_cap_6144mib",
                    cold_adm,
                    cold_adm,
                    IOS_APP_MEMORY_CAP_BYTES,
                    false,
                ));
            }
            for (name, now, at_adm, cap, expected_fit) in scenarios {
                let old_fit = legacy_incremental_admits(required, now, at_adm, cap);
                let new_res = run_new(now, at_adm, cap);
                assert_eq!(
                    old_fit, expected_fit,
                    "{label}/{name}: legacy decision unexpected"
                );
                assert_eq!(
                    new_res.is_ok(),
                    old_fit,
                    "{label}/{name}: new decision diverged from legacy: {new_res:?}"
                );
                if let Ok(receipt) = new_res {
                    assert_eq!(receipt.plan_peak_bytes, plan_peak);
                    assert_eq!(receipt.demand_bytes, plan_peak);
                    assert_eq!(receipt.capacity.required_bytes, required);
                }
            }
        }
    }

    #[test]
    fn m9_600mib_200mib_realized_witness_and_cap_exact_boundaries() {
        assert_eq!(IOS_APP_MEMORY_CAP_MIB, 6144);
        assert_eq!(IOS_APP_MEMORY_CAP_BYTES, 6_442_450_944);
        assert_eq!(
            mlx_gen::ios_quantum::PROCESS_RESERVE_BYTES,
            mlx_gen::gen_core::IOS_PROCESS_RESERVE_BYTES
        );

        let registry = crate::provider_registry().unwrap();
        let sana_dir = tempfile::tempdir().unwrap();
        let sana_spec = write_sana_headers(sana_dir.path());
        let cand = build_candidate(
            &registry,
            "sana_1600m",
            sana_spec,
            None,
            MemoryStrategy::BoundedDecode,
            IosWork::Generate(GenerationRequest {
                prompt: "m9".into(),
                width: 512,
                height: 512,
                count: 1,
                ..Default::default()
            }),
        )
        .unwrap();
        let (_, mut plan) = price_candidate(&registry, &cand);
        let contract = registry
            .memory_strategy_contract(&cand.provider, &cand.spec)
            .unwrap()
            .unwrap();
        let lifetimes = super::route_lifetimes(&registry, &cand.provider);

        let required = 600 * MIB;
        bind_ios_process_growth_envelope(&mut plan, required).unwrap();
        let cold = IosProcessMemoryReading {
            footprint_bytes: Some(100 * MIB),
            available_bytes: Some(600 * MIB),
        };
        let eval = |now: IosProcessMemoryReading, at_adm: IosProcessMemoryReading| {
            admit_ios_request_live_set_plan(IosPlanAdmissionInput {
                contract: &contract,
                lifetimes: &lifetimes,
                selection: &cand.context.selection,
                plan: &plan,
                margin_bytes: 0,
                now,
                at_admission: at_adm,
                cap_bytes: IOS_APP_MEMORY_CAP_BYTES,
            })
        };

        // Cold requires full 600 MiB.
        assert!(eval(cold, cold).is_ok());
        assert!(eval(
            IosProcessMemoryReading {
                footprint_bytes: Some(100 * MIB),
                available_bytes: Some(600 * MIB - 1),
            },
            cold,
        )
        .is_err());

        // 200 MiB realized -> 400 MiB remaining fits at 400 MiB, refuses at 400 MiB - 1 B and 399 MiB.
        let fit = eval(
            IosProcessMemoryReading {
                footprint_bytes: Some(300 * MIB),
                available_bytes: Some(400 * MIB),
            },
            cold,
        )
        .unwrap();
        assert_eq!(fit.capacity.realized_bytes, 200 * MIB);
        assert_eq!(fit.capacity.remaining_bytes, 400 * MIB);
        assert!(eval(
            IosProcessMemoryReading {
                footprint_bytes: Some(300 * MIB),
                available_bytes: Some(400 * MIB - 1),
            },
            cold,
        )
        .is_err());
        assert!(eval(
            IosProcessMemoryReading {
                footprint_bytes: Some(300 * MIB),
                available_bytes: Some(399 * MIB),
            },
            cold,
        )
        .is_err());
    }

    #[test]
    fn shared_quantum_phase_attribution_and_sana_retirement_hooks_stay_wired() {
        assert_eq!(
            super::quantum_phase("sana_1600m", mlx_gen::sampler::SAMPLER_STEP_QUANTUM),
            Some(IosPhase::Denoise)
        );
        assert_eq!(
            super::quantum_phase("anima_turbo", mlx_gen::sampler::SAMPLER_STEP_QUANTUM),
            Some(IosPhase::Denoise)
        );
        assert_eq!(
            super::quantum_phase("z_image_turbo", mlx_gen::sampler::SAMPLER_STEP_QUANTUM),
            Some(IosPhase::Denoise)
        );
        assert_eq!(
            super::quantum_phase("sana_1600m", "DC-AE block"),
            Some(IosPhase::Decode)
        );
        assert_eq!(
            super::quantum_phase("sdxl", "SDXL UNet resnet"),
            Some(IosPhase::Denoise)
        );
    }
}
