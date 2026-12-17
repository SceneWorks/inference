//! Weights-free Tier 0 conformance checks for primary [`RouteRecord`] declarations (`REG-2`, `AP5`).

use crate::feature::Pass0ConditioningRequirement;
use crate::generator::{ConditioningKind, Modality, SizeFloor};
use crate::registry::model_descriptor_errors;
use crate::{Error, Result};

use super::types::{
    AdapterInstallPolicy, ModelBinding, PreviewSupport, RenderPlanScope, RouteRecord,
};

fn is_registry_ident(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '.' | '/')
        })
}

/// Verify all Tier 0 weights-free invariants on a [`RouteRecord`], returning one message per
/// violation (empty = conformant).
///
/// Covers:
/// - route identity and every computed [`crate::ModelDescriptor`] invariant,
/// - exact parity between `compute_descriptor()` and any attached static `descriptor` fn pointer,
/// - [`crate::RouteDefaults`] coherence against [`crate::ProductLimits`] and declared menus,
/// - [`ModelBinding`] (`FamilyModel` / `FamilyDriver` / `NonDiffusion`) behavioural consistency
///   (`DriverSupport`, `geometry_change`, `boundary`, `pag`, modality compatibility),
/// - [`crate::AdapterSurface`] install-policy consistency,
/// - [`crate::PreviewSupport`], [`crate::ConditioningSurface`], [`crate::AudioSurface`],
///   [`crate::ResidencySurface`], and [`crate::RouteBindings`] `provider_id` consistency.
pub fn route_record_conformance_errors(record: &RouteRecord) -> Vec<String> {
    let mut errs = Vec::new();
    let ctx = format!("route '{}'", record.route_id);

    // 1. Computed descriptor conformance (identity, bounds, menus, conditioning, latent space, PAG).
    let computed = record.compute_descriptor();
    errs.extend(model_descriptor_errors(&computed));

    // 2. Static descriptor fn parity (prevents drift between RouteRecord and exported descriptor fns).
    if let Some(gen) = record.bindings.generator {
        let static_desc = (gen.descriptor)();
        if static_desc != computed {
            errs.push(format!(
                "{ctx}: generator binding descriptor() diverges from RouteRecord::compute_descriptor()"
            ));
        }
    }
    if let Some(feature) = record.bindings.feature_route {
        let mut static_desc = (feature.descriptor)();
        static_desc.id = record.route_id;
        if static_desc != computed {
            errs.push(format!(
                "{ctx}: feature-route binding descriptor() diverges from RouteRecord::compute_descriptor()"
            ));
        }
    }

    // 3. ModelBinding behavioural declarations (`DriverSupport`, geometry change, boundary, PAG).
    let s = &record.structure;
    match &s.denoiser {
        ModelBinding::FamilyModel(spec) => {
            if !is_registry_ident(spec.model_id) {
                errs.push(format!(
                    "{ctx}: FamilyModel model_id {:?} is not a valid registry identifier",
                    spec.model_id
                ));
            }
            if spec.supports_geometry_change && !spec.supports_renoise_from_clean {
                errs.push(format!(
                    "{ctx}: FamilyModel declares supports_geometry_change without supports_renoise_from_clean (PIPE-4 requires clean-estimate re-noising across geometry changes)"
                ));
            }
            if matches!(record.modality, Modality::Audio | Modality::Vector) {
                if spec.supports_geometry_change {
                    errs.push(format!(
                        "{ctx}: {:?} route cannot declare supports_geometry_change",
                        record.modality
                    ));
                }
                if spec.supports_multiphase_denoise {
                    errs.push(format!(
                        "{ctx}: {:?} route cannot declare supports_multiphase_denoise",
                        record.modality
                    ));
                }
                if spec.pag.is_some() {
                    errs.push(format!(
                        "{ctx}: {:?} route cannot declare PAG capability",
                        record.modality
                    ));
                }
            }
        }
        ModelBinding::FamilyDriver(spec) => {
            let support = &spec.support;
            if !is_registry_ident(support.driver_id) {
                errs.push(format!(
                    "{ctx}: FamilyDriver driver_id {:?} is not a valid registry identifier",
                    support.driver_id
                ));
            }
            if support.carry_history && !support.arbitrary_slice {
                errs.push(format!(
                    "{ctx}: FamilyDriver '{}' declares carry_history without arbitrary_slice",
                    support.driver_id
                ));
            }
            if support.geometry_change && !support.renoise_from_clean {
                errs.push(format!(
                    "{ctx}: FamilyDriver '{}' declares geometry_change without renoise_from_clean",
                    support.driver_id
                ));
            }
            let reasons = &support.refusal_reasons;
            for (name, msg) in [
                ("arbitrary_slice", reasons.arbitrary_slice),
                ("carry_history", reasons.carry_history),
                ("reset_history", reasons.reset_history),
                ("renoise_from_clean", reasons.renoise_from_clean),
                ("geometry_change", reasons.geometry_change),
                (
                    "read_only_boundary_estimate",
                    reasons.read_only_boundary_estimate,
                ),
            ] {
                if msg.trim().is_empty() {
                    errs.push(format!(
                        "{ctx}: FamilyDriver '{}' refusal_reasons.{name} must not be empty",
                        support.driver_id
                    ));
                }
            }
            if matches!(record.modality, Modality::Audio | Modality::Vector) {
                if support.geometry_change {
                    errs.push(format!(
                        "{ctx}: {:?} route cannot declare DriverSupport::geometry_change",
                        record.modality
                    ));
                }
                if spec.pag.is_some() {
                    errs.push(format!(
                        "{ctx}: {:?} route cannot declare PAG capability",
                        record.modality
                    ));
                }
            }
        }
        ModelBinding::NonDiffusion { architecture } => {
            if !is_registry_ident(architecture) {
                errs.push(format!(
                    "{ctx}: NonDiffusion architecture {:?} is not a valid registry identifier",
                    architecture
                ));
            }
        }
    }

    // 4. Adapter surface & install policy consistency (`REG-1`, `WGT-3`).
    let has_adapter_surface = s.adapters.supports_lora || s.adapters.supports_lokr;
    if has_adapter_surface && s.adapters.install_policy == AdapterInstallPolicy::Unsupported {
        errs.push(format!(
            "{ctx}: declares supports_lora/supports_lokr but adapter install_policy is Unsupported"
        ));
    }
    if !has_adapter_surface && s.adapters.install_policy != AdapterInstallPolicy::Unsupported {
        errs.push(format!(
            "{ctx}: declares adapter install_policy {:?} while neither LoRA nor LoKr is supported",
            s.adapters.install_policy
        ));
    }
    if let Some(routing) = &s.adapters.routing {
        if !has_adapter_surface {
            errs.push(format!(
                "{ctx}: declares adapters.routing '{}' while neither LoRA nor LoKr is supported",
                routing.routing_id
            ));
        }
        if let Err(err) = routing.validate() {
            errs.push(format!("{ctx}: adapters.routing invalid: {err}"));
        }
        if s.adapters.install_policy == AdapterInstallPolicy::Unsupported
            && routing.supports_residual_switch
        {
            errs.push(format!(
                "{ctx}: adapters.routing declares supports_residual_switch on an Unsupported route"
            ));
        }
        if s.adapters.install_policy != AdapterInstallPolicy::BaseDenoiserOnly
            && !s.weight_plan.requires_identity_overlay
        {
            if let Some(plan) = &s.weight_plan.plan {
                match plan.component(&routing.target_component) {
                    None => {
                        errs.push(format!(
                            "{ctx}: adapters.routing target_component '{}' is not declared in weight_plan.plan '{}'",
                            routing.target_component, plan.plan_id
                        ));
                    }
                    Some(component) => {
                        let empty_kohya = std::collections::BTreeMap::new();
                        for exp in &component.expectations.required_keys {
                            let Some(stem) = exp.logical_key.strip_suffix(".weight") else {
                                continue;
                            };
                            let resolved = routing.alias_table.resolve_stem(stem, &empty_kohya);
                            if resolved.single_module() != Some(stem) {
                                errs.push(format!(
                                    "{ctx}: adapters.routing alias_table '{}' is not idempotent on \
                                     weight_plan '{}' component '{}' canonical stem '{}' \
                                     (resolved to {:?})",
                                    routing.alias_table.table_id,
                                    plan.plan_id,
                                    routing.target_component,
                                    stem,
                                    resolved,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Preview policy consistency.
    if matches!(record.modality, Modality::Audio | Modality::Vector)
        && s.output.preview != PreviewSupport::Unsupported
    {
        errs.push(format!(
            "{ctx}: {:?} route cannot advertise preview {:?}",
            record.modality, s.output.preview
        ));
    }

    // 6. Conditioning surface & pass-0 consistency.
    match s.conditioning.pass0_requirement {
        Pass0ConditioningRequirement::NoiseStartSupported => {}
        Pass0ConditioningRequirement::RequiresControl => {
            if !s.conditioning.kinds.contains(&ConditioningKind::Control) {
                errs.push(format!(
                    "{ctx}: pass0_requirement is RequiresControl but ConditioningKind::Control is not in conditioning.kinds"
                ));
            }
        }
        Pass0ConditioningRequirement::RequiresReference => {
            let has_ref = s.conditioning.kinds.iter().any(|k| {
                matches!(
                    k,
                    ConditioningKind::Reference
                        | ConditioningKind::ReferenceRgba
                        | ConditioningKind::MultiReference
                        | ConditioningKind::ReduxRefs
                )
            });
            if !has_ref {
                errs.push(format!(
                    "{ctx}: pass0_requirement is RequiresReference but no reference ConditioningKind is declared"
                ));
            }
        }
        Pass0ConditioningRequirement::RequiresEdit => {}
    }
    if s.conditioning.control_kinds.is_some()
        && !s.conditioning.kinds.contains(&ConditioningKind::Control)
    {
        errs.push(format!(
            "{ctx}: declares control_kinds without ConditioningKind::Control in conditioning.kinds"
        ));
    }

    // 7. Defaults within ProductLimits and declared surfaces.
    let defaults = &record.defaults;
    if let Some(steps) = defaults.steps {
        if steps == 0 {
            errs.push(format!("{ctx}: defaults.steps must be >= 1, got 0"));
        } else if !record.limits.supported_steps.admits(steps) {
            errs.push(format!(
                "{ctx}: defaults.steps ({steps}) is outside limits.supported_steps ({:?})",
                record.limits.supported_steps
            ));
        }
    }
    if let Some(guidance) = defaults.guidance {
        if !guidance.is_finite() {
            errs.push(format!(
                "{ctx}: defaults.guidance ({guidance}) must be finite"
            ));
        }
        if !s.sampling.supports_guidance {
            errs.push(format!(
                "{ctx}: declares defaults.guidance ({guidance}) while sampling.supports_guidance is false"
            ));
        }
    }
    if let Some(shift) = defaults.shift {
        if !shift.is_finite() {
            errs.push(format!("{ctx}: defaults.shift ({shift}) must be finite"));
        }
    }
    if let Some(strength) = defaults.strength {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            errs.push(format!(
                "{ctx}: defaults.strength ({strength}) must be finite and within 0.0..=1.0"
            ));
        }
    }
    if let Some(sampler) = defaults.sampler {
        if sampler.is_empty() || sampler.chars().any(char::is_whitespace) {
            errs.push(format!(
                "{ctx}: defaults.sampler {sampler:?} is empty or contains whitespace"
            ));
        } else if !s.sampling.samplers.is_empty() && !s.sampling.samplers.contains(&sampler) {
            errs.push(format!(
                "{ctx}: defaults.sampler {sampler:?} is not in declared sampling.samplers"
            ));
        }
    }
    if let Some(schedule) = defaults.schedule {
        if schedule.is_empty() || schedule.chars().any(char::is_whitespace) {
            errs.push(format!(
                "{ctx}: defaults.schedule {schedule:?} is empty or contains whitespace"
            ));
        } else if !s.sampling.schedulers.is_empty() && !s.sampling.schedulers.contains(&schedule) {
            errs.push(format!(
                "{ctx}: defaults.schedule {schedule:?} is not in declared sampling.schedulers"
            ));
        }
    }
    if let Some((w, h)) = defaults.dimensions {
        if matches!(record.modality, Modality::Audio | Modality::Vector) {
            errs.push(format!(
                "{ctx}: {:?} route should not declare spatial defaults.dimensions ({w}x{h})",
                record.modality
            ));
        } else {
            if w < record.limits.min_size
                || w > record.limits.max_size
                || h < record.limits.min_size
                || h > record.limits.max_size
            {
                errs.push(format!(
                    "{ctx}: defaults.dimensions ({w}x{h}) outside limits.min_size..=max_size ({}..={})",
                    record.limits.min_size, record.limits.max_size
                ));
            }
            if let Some(multiple) = record.limits.size_floor.explicit_size_multiple() {
                if multiple > 0 && (!w.is_multiple_of(multiple) || !h.is_multiple_of(multiple)) {
                    errs.push(format!(
                        "{ctx}: defaults.dimensions ({w}x{h}) are not multiples of size_floor multiple {multiple}"
                    ));
                }
                if let SizeFloor::RangeCheckedOnGridArea { max_cells, .. } =
                    record.limits.size_floor
                {
                    if let (Some(cw), Some(ch)) = (w.checked_div(multiple), h.checked_div(multiple))
                    {
                        let cells = u64::from(cw) * u64::from(ch);
                        if cells > u64::from(max_cells) {
                            errs.push(format!(
                                "{ctx}: defaults.dimensions ({w}x{h}) exceed size_floor max_cells ({max_cells})"
                            ));
                        }
                    }
                }
            }
        }
    }
    if let Some(voice) = defaults.audio_voice {
        if voice.is_empty() || voice.chars().any(char::is_whitespace) {
            errs.push(format!(
                "{ctx}: defaults.audio_voice {voice:?} is empty or contains whitespace"
            ));
        } else if !s.audio.voices.is_empty() && !s.audio.voices.contains(&voice) {
            errs.push(format!(
                "{ctx}: defaults.audio_voice {voice:?} is not in declared audio.voices"
            ));
        }
    }
    if let Some(sr) = defaults.audio_sample_rate {
        if sr == 0 {
            errs.push(format!("{ctx}: defaults.audio_sample_rate must be > 0"));
        } else if !s.audio.sample_rates.is_empty() && !s.audio.sample_rates.contains(&sr) {
            errs.push(format!(
                "{ctx}: defaults.audio_sample_rate ({sr}) is not in declared audio.sample_rates"
            ));
        }
    }
    if let Some(lang) = defaults.audio_language {
        if lang.is_empty() || lang.chars().any(char::is_whitespace) {
            errs.push(format!(
                "{ctx}: defaults.audio_language {lang:?} is empty or contains whitespace"
            ));
        } else if !s.audio.languages.is_empty() && !s.audio.languages.contains(&lang) {
            errs.push(format!(
                "{ctx}: defaults.audio_language {lang:?} is not in declared audio.languages"
            ));
        }
    }

    // 8. Audio & limit consistency.
    if let Some(max_dur) = record.limits.max_audio_duration_secs {
        if !max_dur.is_finite() || max_dur <= 0.0 {
            errs.push(format!(
                "{ctx}: limits.max_audio_duration_secs ({max_dur}) must be finite and > 0"
            ));
        }
    }
    if s.audio.max_speakers.is_some() && !s.audio.supports_multi_speaker {
        errs.push(format!(
            "{ctx}: declares audio.max_speakers while audio.supports_multi_speaker is false"
        ));
    }
    if (s.audio.supports_song_plan_only || s.audio.supports_song_cover)
        && !s.audio.supports_symbolic_song
    {
        errs.push(format!(
            "{ctx}: declares song_plan_only/song_cover while audio.supports_symbolic_song is false"
        ));
    }

    // 9. Residency lifetime graph consistency.
    for (idx, node) in s.residency.lifetime_graph.iter().enumerate() {
        if node.components.is_empty() {
            errs.push(format!(
                "{ctx}: residency.lifetime_graph[{idx}] ({:?}) has no components",
                node.phase
            ));
        }
        for comp in &node.components {
            if comp.is_empty() || comp.chars().any(char::is_whitespace) {
                errs.push(format!(
                    "{ctx}: residency.lifetime_graph[{idx}] has empty or whitespace component {comp:?}"
                ));
            }
        }
    }

    // 10. RouteBindings provider_id and render-plan scope consistency.
    if record.bindings.render_plan_scope == RenderPlanScope::MultiphaseOnly {
        if record.bindings.render_plan.is_none() {
            errs.push(format!(
                "{ctx}: render_plan_scope is MultiphaseOnly but no render_plan compiler is attached"
            ));
        }
        if !s.denoiser.supports_multiphase_denoise() {
            errs.push(format!(
                "{ctx}: render_plan_scope is MultiphaseOnly but denoiser does not declare supports_multiphase_denoise"
            ));
        }
    }
    if let Some(vp) = record.bindings.video_plan {
        if vp.provider_id != record.route_id {
            errs.push(format!(
                "{ctx}: video_plan provider_id '{}' does not match route_id",
                vp.provider_id
            ));
        }
    }
    if let Some((Some(pid), _, _)) = record.bindings.memory.contract {
        if pid != record.route_id {
            errs.push(format!(
                "{ctx}: memory contract provider_id '{pid}' does not match route_id"
            ));
        }
    }
    if let Some((Some(pid), _, _)) = record.bindings.memory.execution {
        if pid != record.route_id {
            errs.push(format!(
                "{ctx}: memory execution provider_id '{pid}' does not match route_id"
            ));
        }
    }
    if let Some(anchor) = record.bindings.activation_memory {
        if anchor.bytes_1024 == 0 {
            errs.push(format!(
                "{ctx}: activation_memory anchor is zero — omit unmeasured routes"
            ));
        }
    }
    if let Some(variants) = record.bindings.checkpoint_variants {
        errs.extend(checkpoint_variant_errors(record, &variants, &ctx));
    }
    if let Some(codec_id) = s.latent_codec.codec_id {
        if s.latent_codec.tiling_law.is_none() {
            errs.push(format!(
                "{ctx}: declares latent_codec.codec_id {codec_id:?} without latent_codec.tiling_law (ENG-10 / COMP-2)"
            ));
        }
    }

    // 11. Declarative WeightPlan conformance (`WGT-1`, `REG-1`).
    if let Some(plan) = &s.weight_plan.plan {
        if let Err(err) = plan.validate_definition() {
            errs.push(format!("{ctx}: weight_plan.plan invalid: {err}"));
        }
    }

    // 12. Declarative memory-contract surface conformance (`SW-7013` / `ENG-13`).
    if let Some(mem) = &s.memory_contract {
        match mem.backend {
            super::memory_derive::RouteMemoryBackendSpec::MlxMetal { .. }
            | super::memory_derive::RouteMemoryBackendSpec::MlxMetalDeferredMmap { .. } => {
                if record.backend != "mlx" {
                    errs.push(format!(
                        "{ctx}: structure.memory_contract backend MlxMetal disagrees with route backend {:?}",
                        record.backend
                    ));
                }
                match mem.architecture {
                    super::memory_derive::RouteMemoryArchitectureSpec::Static(arch)
                    | super::memory_derive::RouteMemoryArchitectureSpec::StaticDynamicWidth {
                        facts: arch,
                        ..
                    } => {
                        let facts = arch.to_facts();
                        for axis in facts.zero_valued_axes() {
                            errs.push(format!(
                                "{ctx}: static architecture axis {axis} must not be Some(0)"
                            ));
                        }
                        if !mem.resident_only && !facts.has_declared_architecture_axis() {
                            errs.push(format!(
                                "{ctx}: MLX memory_contract must declare at least one architecture axis"
                            ));
                        }
                    }
                    super::memory_derive::RouteMemoryArchitectureSpec::SnapshotGated => {
                        if !mem.resident_only {
                            errs.push(format!(
                                "{ctx}: MLX memory_contract must use RouteMemoryArchitectureSpec::Static preset axes"
                            ));
                        }
                    }
                }
            }
            super::memory_derive::RouteMemoryBackendSpec::CandleCuda { .. } => {
                if record.backend != "candle" {
                    errs.push(format!(
                        "{ctx}: structure.memory_contract backend CandleCuda disagrees with route backend {:?}",
                        record.backend
                    ));
                }
                if !matches!(
                    mem.architecture,
                    super::memory_derive::RouteMemoryArchitectureSpec::SnapshotGated
                ) {
                    errs.push(format!(
                        "{ctx}: Candle memory_contract must use SnapshotGated architecture facts (never static id inference)"
                    ));
                }
            }
        }

        if let super::memory_derive::RouteCodecMemorySpec::TilingSupported {
            tile_edges,
            overlaps,
            ..
        } = mem.codec
        {
            if s.latent_codec.tiling_law.is_some() && (tile_edges.is_empty() || overlaps.is_empty())
            {
                errs.push(format!(
                    "{ctx}: RouteCodecMemorySpec::TilingSupported must declare non-empty tile_edges and overlaps"
                ));
            }
        }
        if matches!(
            mem.staged_residency,
            super::memory_derive::RouteStagedResidencyMode::FromResidencySurface
        ) && mem.resident_only
            && (s.residency.supports_sequential_offload
                || s.residency.unconditionally_engages_staged_residency)
        {
            errs.push(format!(
                "{ctx}: resident-only memory_contract cannot use FromResidencySurface with sequential/unconditional staging enabled"
            ));
        }
        match record.derive_memory_contract_surfaces() {
            Ok(surfaces) => {
                if !mem.resident_only && surfaces.is_empty() {
                    errs.push(format!(
                        "{ctx}: non-resident-only memory_contract derives zero contract surfaces"
                    ));
                }
                for surface in surfaces {
                    for err in surface.contract.conformance_errors() {
                        errs.push(format!(
                            "{ctx}: derived weights-free contract [{}] is malformed: {err}",
                            surface.selector.id()
                        ));
                    }
                }
            }
            Err(err) => {
                errs.push(format!(
                    "{ctx}: derive_memory_contract_surfaces() failed: {err}"
                ));
            }
        }
    }

    errs
}

/// Tier 0 checks of a route's declared [`super::types::RouteCheckpointVariants`]: a valid axis, at
/// least two uniquely named variants, a declared default, and every variant descriptor a conformant
/// descriptor of this same route (identity, family, backend, modality).
fn checkpoint_variant_errors(
    record: &RouteRecord,
    variants: &super::types::RouteCheckpointVariants,
    ctx: &str,
) -> Vec<String> {
    let mut errs = Vec::new();
    if !is_registry_ident(variants.axis) {
        errs.push(format!(
            "{ctx}: checkpoint variant axis {:?} is not a valid registry identifier",
            variants.axis
        ));
    }
    if variants.variants.len() < 2 {
        errs.push(format!(
            "{ctx}: checkpoint variant axis '{}' must declare at least two variants",
            variants.axis
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for variant in variants.variants {
        let vctx = format!("{ctx}: checkpoint variant '{}'", variant.id);
        if !is_registry_ident(variant.id) {
            errs.push(format!("{vctx} is not a valid registry identifier"));
        }
        if !seen.insert(variant.id) {
            errs.push(format!("{vctx} is declared twice"));
        }
        let descriptor = (variant.descriptor)();
        if descriptor.id != record.route_id
            || descriptor.family != record.family
            || descriptor.backend != record.backend
            || descriptor.modality != record.modality
        {
            errs.push(format!(
                "{vctx} descriptor ({}, {}, {}, {:?}) is not a descriptor of this route",
                descriptor.id, descriptor.family, descriptor.backend, descriptor.modality
            ));
        }
        errs.extend(
            model_descriptor_errors(&descriptor)
                .into_iter()
                .map(|err| format!("{vctx}: {err}")),
        );
    }
    if !seen.contains(variants.default) {
        errs.push(format!(
            "{ctx}: checkpoint variant default '{}' is not a declared variant",
            variants.default
        ));
    }
    errs
}

/// Fail-closed Tier 0 conformance gate for one [`RouteRecord`].
pub fn verify_route_conformance(record: &RouteRecord) -> Result<()> {
    let errs = route_record_conformance_errors(record);
    if errs.is_empty() {
        Ok(())
    } else {
        Err(Error::Msg(format!(
            "route '{}' failed Tier 0 conformance ({} violation(s)): {}",
            record.route_id,
            errs.len(),
            errs.join("; ")
        )))
    }
}
