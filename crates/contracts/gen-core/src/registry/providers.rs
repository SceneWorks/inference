//! The built, immutable `ProviderRegistry` and its resolve-by-id surface.

use std::collections::BTreeMap;

use super::*;

/// An immutable, explicit catalog of generative-media providers.
///
/// Generator descriptors and route records are precomputed and indexed by id once at
/// [`ProviderRegistryBuilder::build`] time (`AP18`), avoiding repeated descriptor allocations and
/// linear scans on lookup.
pub struct ProviderRegistry {
    pub(super) route_records: Box<[crate::RouteRecord]>,
    pub(super) route_record_index: BTreeMap<&'static str, usize>,
    pub(super) generators: Box<[ModelRegistration]>,
    pub(super) generator_descriptors: Box<[ModelDescriptor]>,
    pub(super) generator_index: BTreeMap<&'static str, usize>,
    pub(super) render_plans: Box<[crate::RenderPlanRegistration]>,
    pub(super) render_plan_index: BTreeMap<&'static str, usize>,
    pub(super) video_plans: Box<[crate::VideoPlanRegistration]>,
    pub(super) video_plan_index: BTreeMap<&'static str, usize>,
    pub(super) feature_routes: Box<[FeatureRouteRegistration]>,
    pub(super) feature_route_index: BTreeMap<&'static str, usize>,
    pub(super) checkpoint_adapters: Box<[CheckpointAdapterRegistration]>,
    pub(super) checkpoint_codecs: CheckpointCodecRegistry,
    pub(super) imported_models: Box<[ImportedModelRegistration]>,
    pub(super) encoder_contract_routes: Box<[EncoderContractRouteRegistration]>,
    pub(super) encoder_contract_route_index: BTreeMap<&'static str, usize>,
    pub(super) memory_strategy: Box<[MemoryRegistration]>,
    pub(super) memory_strategy_index: BTreeMap<&'static str, usize>,
    pub(super) memory_execution: Box<[MemoryExecutionRegistration]>,
    pub(super) memory_execution_index: BTreeMap<&'static str, usize>,
    pub(super) activation_memory: Box<[ActivationMemoryRegistration]>,
    pub(super) activation_memory_index: BTreeMap<&'static str, usize>,
    pub(super) reference_workspace: Box<[ReferenceWorkspaceRegistration]>,
    pub(super) reference_workspace_index: BTreeMap<&'static str, usize>,
    pub(super) composed_memory_strategy_ids: Box<[&'static str]>,
    pub(super) transforms: Box<[TransformRegistration]>,
    pub(super) transform_index: BTreeMap<&'static str, usize>,
    pub(super) audio_transforms: Box<[AudioTransformRegistration]>,
    pub(super) audio_transform_index: BTreeMap<&'static str, usize>,
    pub(super) trainers: Box<[TrainerRegistration]>,
    pub(super) trainer_index: BTreeMap<&'static str, usize>,
    pub(super) captioners: Box<[CaptionerRegistration]>,
    pub(super) captioner_index: BTreeMap<&'static str, usize>,
    pub(super) transcribers: Box<[TranscriberRegistration]>,
    pub(super) transcriber_index: BTreeMap<&'static str, usize>,
    pub(super) image_embedders: Box<[ImageEmbedderRegistration]>,
    pub(super) image_embedder_index: BTreeMap<&'static str, usize>,
    pub(super) text_embedders: Box<[TextEmbedderRegistration]>,
    pub(super) text_embedder_index: BTreeMap<&'static str, usize>,
    pub(super) voice_embedders: Box<[VoiceEmbedderRegistration]>,
    pub(super) voice_embedder_index: BTreeMap<&'static str, usize>,
    pub(super) audio_embedders: Box<[AudioEmbedderRegistration]>,
    pub(super) audio_embedder_index: BTreeMap<&'static str, usize>,
    pub(super) refmod_extractors: Box<[RefModExtractorRegistration]>,
    pub(super) refmod_extractor_index: BTreeMap<&'static str, usize>,
    pub(super) rejected_quants: Box<[(Quant, &'static str)]>,
}

macro_rules! explicit_registry_kind {
    (
        $iter:ident, $load:ident, $field:ident, $index:ident, $registration:ty,
        $kind:literal, $trait:ty $(, $wrap:path)?
    ) => {
        pub fn $iter(&self) -> impl ExactSizeIterator<Item = &$registration> {
            self.$field.iter()
        }

        pub fn $load(&self, id: &str, spec: &LoadSpec) -> Result<Box<$trait>> {
            let registration = self
                .$index
                .get(id)
                .map(|&idx| &self.$field[idx])
                .ok_or_else(|| {
                    Error::Msg(format!(
                        concat!("no ", $kind, " registered for id '{id}'"),
                        id = id
                    ))
                })?;
            self.ensure_quant_supported(id, spec, $kind)?;
            let _activity = spec.load_activity_context().install();
            let load = || spec.read_prepared_files_unchanged(|| (registration.load)(spec));
            explicit_registry_kind!(@load spec, load $(, $wrap)?)
        }
    };
    (@load $spec:ident, $load:ident, $wrap:path) => { $wrap($spec, $load) };
    (@load $spec:ident, $load:ident) => { $load() };
}

fn load_with_receipts(
    spec: &LoadSpec,
    load: impl FnOnce() -> Result<Box<dyn Generator>>,
) -> Result<Box<dyn Generator>> {
    let scope = crate::CheckpointReceiptScope::for_load(spec)?;
    let inner = scope.with(load)?;
    Ok(Box::new(crate::generator::ReceiptGenerator {
        inner,
        scope,
    }))
}

impl ProviderRegistry {
    /// Every primary [`crate::RouteRecord`] registered through
    /// [`ProviderRegistryBuilder::register_route`], in registration order.
    pub fn route_records(&self) -> &[crate::RouteRecord] {
        &self.route_records
    }

    /// Look up one registered [`crate::RouteRecord`] by `route_id` in `O(log N)` without
    /// allocation (`AP18`).
    pub fn route_record(&self, id: &str) -> Option<&crate::RouteRecord> {
        self.route_record_index
            .get(id)
            .map(|&idx| &self.route_records[idx])
    }

    /// Every cached generator [`ModelDescriptor`] in registration order (`AP18`).
    pub fn generator_descriptors(&self) -> &[ModelDescriptor] {
        &self.generator_descriptors
    }

    /// Look up a cached generator [`ModelDescriptor`] by `id` in `O(log N)` without re-allocating
    /// `descriptor()` (`AP18`).
    pub fn generator_descriptor(&self, id: &str) -> Option<&ModelDescriptor> {
        self.generator_index
            .get(id)
            .map(|&idx| &self.generator_descriptors[idx])
    }

    /// Run Tier 0 conformance checks across every registered [`crate::RouteRecord`] (`REG-2`).
    pub fn route_conformance_errors(&self) -> Vec<String> {
        let mut errs = Vec::new();
        for route in &self.route_records {
            errs.extend(crate::route_record_conformance_errors(route));
        }
        errs
    }

    /// Look up the pre-load [`crate::RenderPlanRegistration`] for `id`, when registered.
    pub fn render_plan_registration(&self, id: &str) -> Option<&crate::RenderPlanRegistration> {
        self.render_plan_index
            .get(id)
            .map(|&idx| &self.render_plans[idx])
    }

    /// Whether a pre-load [`crate::VideoPlanRegistration`] is registered for `id`.
    pub fn has_video_plan(&self, id: &str) -> bool {
        self.video_plan_index.contains_key(id)
    }

    /// Quantization tiers explicitly refused by this registry (tier and refusal reason).
    pub fn rejected_quants(&self) -> &[(Quant, &'static str)] {
        &self.rejected_quants
    }

    /// Every registered conditioned or platform-composed feature route in this catalog.
    pub fn feature_route_registrations(
        &self,
    ) -> impl ExactSizeIterator<Item = &FeatureRouteRegistration> {
        self.feature_routes.iter()
    }

    /// Compute structural Feature applicability for `descriptor` in this registry, including any
    /// conditioned sub-routes bound to `descriptor.id` (`HOOK-4`).
    ///
    /// When a route is registered via [`ProviderRegistryBuilder::register_route`], structural
    /// applicability is derived directly from its primary [`crate::RouteRecord`] declaration.
    pub fn generator_feature_applicability(
        &self,
        descriptor: &ModelDescriptor,
    ) -> std::collections::BTreeMap<String, crate::FeatureApplicability> {
        let registry = crate::FeatureRegistry::standard();
        let route = if let Some(record) = self.route_record(descriptor.id) {
            crate::FeatureRouteStructure::from_route_record(record)
        } else {
            crate::FeatureRouteStructure::from_descriptor_and_plan(
                descriptor,
                self.render_plan_registration(descriptor.id),
            )
        };
        let mut features = registry.evaluate_route(&route);

        for child in self
            .feature_routes
            .iter()
            .filter(|r| r.parent_provider_id == Some(descriptor.id))
        {
            let child_route = if let Some(record) = self.route_record(child.route_id) {
                crate::FeatureRouteStructure::from_route_record(record)
            } else {
                let mut child_desc = (child.descriptor)();
                child_desc.id = child.route_id;
                crate::FeatureRouteStructure::from_descriptor_and_plan(
                    &child_desc,
                    child.render_plan.as_ref(),
                )
            };
            let child_features = registry.evaluate_route(&child_route);
            for (feature_id, child_app) in child_features {
                if let Some(parent_app) = features.get_mut(&feature_id) {
                    parent_app
                        .conditioned_routes
                        .insert(child.route_id.to_string(), child_app);
                }
            }
        }
        features
    }

    /// Compute structural Feature applicability for every registered generator, route record, and
    /// conditioned feature route in this catalog, keyed by `route_id -> feature_id -> FeatureApplicability`.
    pub fn all_route_feature_applicability(
        &self,
    ) -> std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, crate::FeatureApplicability>,
    > {
        let registry = crate::FeatureRegistry::standard();
        let mut all = std::collections::BTreeMap::new();
        for descriptor in &self.generator_descriptors {
            all.insert(
                descriptor.id.to_string(),
                self.generator_feature_applicability(descriptor),
            );
        }
        for feature_route in &self.feature_routes {
            all.entry(feature_route.route_id.to_string())
                .or_insert_with(|| {
                    let route = if let Some(record) = self.route_record(feature_route.route_id) {
                        crate::FeatureRouteStructure::from_route_record(record)
                    } else {
                        let mut descriptor = (feature_route.descriptor)();
                        descriptor.id = feature_route.route_id;
                        crate::FeatureRouteStructure::from_descriptor_and_plan(
                            &descriptor,
                            feature_route.render_plan.as_ref(),
                        )
                    };
                    registry.evaluate_route(&route)
                });
        }
        for record in &self.route_records {
            all.entry(record.route_id.to_string())
                .or_insert_with(|| registry.evaluate_route_record(record));
        }
        all
    }

    /// Compute structural Feature applicability for a specific `route_id` (ordinary generator,
    /// registered route record, or conditioned feature route).
    pub fn route_feature_applicability(
        &self,
        route_id: &str,
    ) -> Option<std::collections::BTreeMap<String, crate::FeatureApplicability>> {
        if let Some(descriptor) = self.generator_descriptor(route_id) {
            return Some(self.generator_feature_applicability(descriptor));
        }
        if let Some(record) = self.route_record(route_id) {
            return Some(crate::FeatureRegistry::standard().evaluate_route_record(record));
        }
        let feature_route = self
            .feature_route_index
            .get(route_id)
            .map(|&idx| &self.feature_routes[idx])?;
        let mut descriptor = (feature_route.descriptor)();
        descriptor.id = feature_route.route_id;
        let route = crate::FeatureRouteStructure::from_descriptor_and_plan(
            &descriptor,
            feature_route.render_plan.as_ref(),
        );
        Some(crate::FeatureRegistry::standard().evaluate_route(&route))
    }

    /// Resolve the weights-free [`crate::FeatureRouteStructure`] for registered route `id`.
    pub fn feature_route_structure(&self, id: &str) -> Option<crate::FeatureRouteStructure> {
        if let Some(record) = self.route_record(id) {
            return Some(crate::FeatureRouteStructure::from_route_record(record));
        }
        let feature_route = self
            .feature_route_index
            .get(id)
            .map(|&idx| &self.feature_routes[idx])?;
        let mut descriptor = (feature_route.descriptor)();
        descriptor.id = feature_route.route_id;
        Some(crate::FeatureRouteStructure::from_descriptor_and_plan(
            &descriptor,
            feature_route.render_plan.as_ref(),
        ))
    }

    /// Price a compiled [`crate::RenderPlan`] for registered route `id`, automatically invoking
    /// whole-chain pricing ([`crate::price_composed_chained_plan`]) when `chained_denoise_passes`
    /// is active (`SW-7047`, `ADM-3`).
    pub fn price_render_plan(
        &self,
        id: &str,
        plan: &crate::RenderPlan,
        request: &crate::GenerationRequest,
        profile: &crate::ChainedPlanPricingProfile,
    ) -> Result<crate::ChainedPlanLiveSetPricing> {
        let route = self.feature_route_structure(id).ok_or_else(|| {
            Error::Unsupported(format!(
                "route '{id}' has no registered FeatureRouteStructure for render-plan pricing"
            ))
        })?;
        plan.price_live_set(&route, request, profile)
    }

    /// Admit a compiled [`crate::RenderPlan`] for registered route `id` against `budget` using
    /// whole-chain pricing and equivalent-only rung selection ([`crate::admit_composed_chained_plan`],
    /// `SW-7047`, `ADM-3`, `DEC-8`).
    #[allow(clippy::too_many_arguments)]
    pub fn admit_render_plan<F>(
        &self,
        id: &str,
        spec: Option<&LoadSpec>,
        plan: &crate::RenderPlan,
        request: &crate::GenerationRequest,
        profile: &crate::ChainedPlanPricingProfile,
        budget: crate::MemoryBudget,
        limits: &crate::WholeJobWorkLimits,
        build_equivalent_invocation: F,
    ) -> Result<crate::ChainedPlanAdmissionReceipt>
    where
        F: FnMut(&crate::DiscoveredEquivalentMeasure) -> Option<(crate::FeatureInvocation, String)>,
    {
        let route = self.feature_route_structure(id).ok_or_else(|| {
            Error::Unsupported(format!(
                "route '{id}' has no registered FeatureRouteStructure for render-plan admission"
            ))
        })?;
        let contract = match spec {
            Some(spec) => self.weights_free_memory_contract(id, spec)?,
            None => None,
        };
        plan.admit_live_set(
            &route,
            request,
            profile,
            budget,
            contract.as_ref(),
            limits,
            build_equivalent_invocation,
        )
    }

    /// Compile before calling the provider factory. Unmigrated routes have no plan.
    pub fn compile_render_plan(
        &self,
        id: &str,
        spec: &LoadSpec,
        request: &crate::GenerationRequest,
    ) -> Result<Option<crate::RenderPlan>> {
        let Some(planner) = self.render_plan_registration(id) else {
            return Ok(None);
        };
        self.ensure_quant_supported(id, spec, "generator")?;
        Ok((planner.compile)(spec, request)?.map(|plan| plan.bind_load(spec)))
    }

    /// Resolve physical video execution and decode windows with the provider's metadata-only compiler.
    pub fn compile_video_plan(
        &self,
        id: &str,
        spec: &LoadSpec,
        request: &crate::GenerationRequest,
    ) -> Result<Option<crate::VideoRenderPlan>> {
        let Some(registration) = self
            .video_plan_index
            .get(id)
            .map(|&idx| &self.video_plans[idx])
        else {
            return Ok(None);
        };
        self.ensure_quant_supported(id, spec, "generator")?;
        let backend = self
            .generator_descriptor(id)
            .expect("registered video plan has an owning generator")
            .backend;
        crate::VideoRenderPlan::compile(registration, backend, spec, request)
    }

    /// Compile an ordered multi-pass request (Hires.fix: a base pass, then a pass whose reference
    /// is the base output resized to its declared size) before calling the provider factory. Each
    /// pass goes through the provider's own single-pass compiler, so every pass is refused or
    /// accepted before load exactly as a single-pass request would be.
    pub fn compile_multi_pass_render_plan(
        &self,
        id: &str,
        spec: &LoadSpec,
        passes: &[crate::PlannedPassRequest<'_>],
    ) -> Result<Option<crate::MultiPassRenderPlan>> {
        crate::MultiPassRenderPlan::compile(passes, |request| {
            self.compile_render_plan(id, spec, request)
        })
    }

    /// Every validated portable family checkpoint adapter in this platform catalog.
    pub fn checkpoint_adapters(
        &self,
    ) -> impl ExactSizeIterator<Item = &CheckpointAdapterRegistration> {
        self.checkpoint_adapters.iter()
    }

    /// The validated codec table this platform catalog registered (engine-level, registered once).
    pub fn checkpoint_codecs(&self) -> &CheckpointCodecRegistry {
        &self.checkpoint_codecs
    }

    /// Check that two platform catalogs agree on the stable family/adapter-id mapping and portable
    /// checkpoint metadata, and collectively bind every backend and operation they actually ship.
    ///
    /// A family that declares only MLX eligibility is allowed to be absent from a Candle catalog
    /// (and vice versa). A family eligible for both must be present in both platform catalogs and
    /// retain at least one real binding for each backend. Per-platform provider ids and operation
    /// subsets remain intentionally asymmetric.
    pub fn checkpoint_adapter_catalog_conformance_errors(&self, other: &Self) -> Vec<String> {
        fn catalog_backends(
            registry: &ProviderRegistry,
        ) -> std::collections::BTreeSet<CheckpointBackend> {
            registry
                .generators
                .iter()
                .filter_map(|registration| match (registration.descriptor)().backend {
                    "mlx" => Some(CheckpointBackend::Mlx),
                    "candle" => Some(CheckpointBackend::Candle),
                    _ => None,
                })
                .collect()
        }

        fn ordered_pair<'a>(left: &'a str, right: &'a str) -> (&'a str, &'a str) {
            if left <= right {
                (left, right)
            } else {
                (right, left)
            }
        }

        let self_backends = catalog_backends(self);
        let other_backends = catalog_backends(other);
        let catalog_backends: std::collections::BTreeSet<_> =
            self_backends.union(&other_backends).copied().collect();
        let self_adapters_by_id: std::collections::BTreeMap<_, _> = self
            .checkpoint_adapters
            .iter()
            .map(|adapter| (adapter.adapter_id, adapter))
            .collect();
        let other_adapters_by_id: std::collections::BTreeMap<_, _> = other
            .checkpoint_adapters
            .iter()
            .map(|adapter| (adapter.adapter_id, adapter))
            .collect();
        let adapter_ids: std::collections::BTreeSet<_> = self_adapters_by_id
            .keys()
            .chain(other_adapters_by_id.keys())
            .copied()
            .collect();
        let self_adapters_by_family: std::collections::BTreeMap<_, _> = self
            .checkpoint_adapters
            .iter()
            .map(|adapter| (adapter.family, adapter))
            .collect();
        let other_adapters_by_family: std::collections::BTreeMap<_, _> = other
            .checkpoint_adapters
            .iter()
            .map(|adapter| (adapter.family, adapter))
            .collect();
        let families: std::collections::BTreeSet<_> = self_adapters_by_family
            .keys()
            .chain(other_adapters_by_family.keys())
            .copied()
            .collect();
        let self_adapters_by_compatibility_family: std::collections::BTreeMap<_, _> = self
            .checkpoint_adapters
            .iter()
            .map(|adapter| (adapter.compatibility_projection.family, adapter))
            .collect();
        let other_adapters_by_compatibility_family: std::collections::BTreeMap<_, _> = other
            .checkpoint_adapters
            .iter()
            .map(|adapter| (adapter.compatibility_projection.family, adapter))
            .collect();
        let compatibility_families: std::collections::BTreeSet<_> =
            self_adapters_by_compatibility_family
                .keys()
                .chain(other_adapters_by_compatibility_family.keys())
                .copied()
                .collect();
        let mut errors = Vec::new();

        for compatibility_family in compatibility_families {
            let left = self_adapters_by_compatibility_family
                .get(compatibility_family)
                .copied();
            let right = other_adapters_by_compatibility_family
                .get(compatibility_family)
                .copied();
            if let (Some(left), Some(right)) = (left, right) {
                if left.family != right.family && left.adapter_id != right.adapter_id {
                    let (first, second) =
                        if (left.family, left.adapter_id) <= (right.family, right.adapter_id) {
                            (left, right)
                        } else {
                            (right, left)
                        };
                    errors.push(format!(
                        "checkpoint-adapter compatibility family '{compatibility_family}' maps to different portable authorities '{}' (id '{}') and '{}' (id '{}') across catalogs",
                        first.family, first.adapter_id, second.family, second.adapter_id
                    ));
                }
            }
        }

        for adapter_id in adapter_ids {
            let left = self_adapters_by_id.get(adapter_id).copied();
            let right = other_adapters_by_id.get(adapter_id).copied();
            if let (Some(left), Some(right)) = (left, right) {
                if left.family != right.family {
                    let (first_family, second_family) = ordered_pair(left.family, right.family);
                    errors.push(format!(
                        "checkpoint-adapter id '{adapter_id}' maps to different families '{}' and '{}' across catalogs",
                        first_family, second_family
                    ));
                }
            }
        }

        for family in families {
            let left = self_adapters_by_family.get(family).copied();
            let right = other_adapters_by_family.get(family).copied();
            let authority = left.or(right).expect("family came from one catalog");

            match (left, right) {
                (Some(left), Some(right)) if left.adapter_id != right.adapter_id => {
                    let (first_id, second_id) = ordered_pair(left.adapter_id, right.adapter_id);
                    errors.push(format!(
                        "checkpoint-adapter family '{family}' maps to different adapter ids '{}' and '{}' across catalogs",
                        first_id, second_id
                    ));
                    continue;
                }
                (Some(left), Some(right)) if !left.has_same_portable_metadata(right) => {
                    errors.push(format!(
                        "checkpoint-adapter family '{family}' (id '{}') portable metadata differs across catalogs",
                        left.adapter_id
                    ));
                    continue;
                }
                (Some(left), None)
                    if other_adapters_by_id
                        .get(left.adapter_id)
                        .is_some_and(|right| right.family != family) =>
                {
                    continue;
                }
                (None, Some(right))
                    if self_adapters_by_id
                        .get(right.adapter_id)
                        .is_some_and(|left| left.family != family) =>
                {
                    continue;
                }
                (Some(_), None)
                    if authority
                        .eligible_backends
                        .iter()
                        .any(|backend| other_backends.contains(backend)) =>
                {
                    errors.push(format!(
                        "checkpoint-adapter family '{family}' (id '{}') is missing from a catalog that ships an eligible backend",
                        authority.adapter_id
                    ));
                }
                (None, Some(_))
                    if authority
                        .eligible_backends
                        .iter()
                        .any(|backend| self_backends.contains(backend)) =>
                {
                    errors.push(format!(
                        "checkpoint-adapter family '{family}' (id '{}') is missing from a catalog that ships an eligible backend",
                        authority.adapter_id
                    ));
                }
                _ => {}
            }

            for backend in authority
                .eligible_backends
                .iter()
                .copied()
                .filter(|backend| catalog_backends.contains(backend))
            {
                let bound = left
                    .into_iter()
                    .chain(right)
                    .flat_map(|adapter| adapter.backend_bindings)
                    .any(|binding| binding.backend == backend);
                if !bound {
                    errors.push(format!(
                        "checkpoint-adapter family '{family}' (id '{}') has no binding for shipped eligible backend '{}'",
                        authority.adapter_id,
                        backend.descriptor_label()
                    ));
                }
            }

            for operation in authority.operations {
                let bound = left
                    .into_iter()
                    .chain(right)
                    .flat_map(|adapter| adapter.backend_bindings)
                    .any(|binding| binding.operation == *operation);
                if !bound {
                    errors.push(format!(
                        "checkpoint-adapter family '{family}' (id '{}') operation {:?} has no binding across eligible catalogs",
                        authority.adapter_id, operation
                    ));
                }
            }
        }

        errors
    }

    /// Resolve the encoder contract for an ordinary generator or an explicitly registered bespoke
    /// route. Unknown routes, and ordinary generators that do not support substitution, return
    /// `None`; aliases are validated at registry construction and cannot target another alias or a
    /// provider without a contract.
    pub fn provider_encoder_contract(&self, id: &str) -> Option<crate::EncoderContract> {
        if let Some(descriptor) = self.generator_descriptor(id) {
            return descriptor.encoder_contract;
        }
        let provider_id = self
            .encoder_contract_route_index
            .get(id)
            .map(|&idx| self.encoder_contract_routes[idx].provider_id)?;
        self.generator_descriptor(provider_id)?.encoder_contract
    }

    /// Every provider-owned bespoke route participating in encoder-contract lookup.
    pub fn encoder_contract_routes(
        &self,
    ) -> impl ExactSizeIterator<Item = &EncoderContractRouteRegistration> {
        self.encoder_contract_routes.iter()
    }

    /// Compatibility projection of every adapter-owned imported route in this platform catalog.
    ///
    /// New code consumes [`Self::checkpoint_adapters`]. Existing SceneWorks consumers can continue
    /// using this view until their family migration moves them to persisted import plans.
    pub fn imported_models(&self) -> impl ExactSizeIterator<Item = &ImportedModelRegistration> {
        self.imported_models.iter()
    }

    /// Resolve an exact imported source shape and operation to the descriptor of the generator that
    /// will actually load it. Missing is an explicit unsupported answer.
    ///
    /// A route whose binding declares `inherit_adapters = false` has `supports_lora`/`supports_lokr`
    /// **withdrawn** from the descriptor returned here. That withdrawal is *advertisement only* —
    /// this function admits nothing and refuses nothing. Turning it into a typed refusal is the job
    /// of the **provider-build seam gate**: every provider's `build(spec, descriptor)` calls
    /// [`crate::reject_unsupported_adapters`] with the descriptor it was handed (see
    /// `candle_gen_krea`'s `build`), which is the single gate for the sc-21483 / epic-11037-E6
    /// silent-un-adapted-render class. There is deliberately no second, registry-side wrapper: a
    /// guard that no load route calls is indistinguishable from no guard at all, so a consumer that
    /// resolves a descriptor here is responsible for passing *that* descriptor — not the provider's
    /// own — into the build seam.
    pub fn imported_model_descriptor(
        &self,
        family: &str,
        source: ImportedModelSource,
        operation: ImportedModelOperation,
    ) -> Option<ModelDescriptor> {
        self.imported_model_descriptor_as(family, source, operation, None)
    }

    /// [`Self::imported_model_descriptor`] for the provider the caller names: the route's own, or one
    /// of the alternates its adapter declares
    /// ([`CheckpointLoaderReuseRegistration::alternate_provider_ids`]). `None` is the route's own;
    /// any other id resolves nothing.
    pub fn imported_model_descriptor_as(
        &self,
        family: &str,
        source: ImportedModelSource,
        operation: ImportedModelOperation,
        provider_id: Option<&str>,
    ) -> Option<ModelDescriptor> {
        let route = self.imported_models.iter().find(|route| {
            route.family == family && route.source == source && route.operation == operation
        })?;
        let provider_id = match provider_id {
            None => route.provider_id,
            Some(id) if id == route.provider_id => route.provider_id,
            Some(id) => self
                .checkpoint_adapters
                .iter()
                .filter(|adapter| adapter.compatibility_projection.family == family)
                .filter_map(|adapter| adapter.loader_reuse)
                .flat_map(|reuse| reuse.alternate_provider_ids)
                .find(|alternate| **alternate == id)?,
        };
        let mut descriptor = self.generator_descriptor(provider_id)?.clone();
        if !route.inherit_adapters {
            descriptor.capabilities.supports_lora = false;
            descriptor.capabilities.supports_lokr = false;
        }
        if let Some(required_components) = route.required_components {
            descriptor.required_components = required_components;
        }
        Some(descriptor)
    }

    /// Load an imported component through its registered ordinary provider.
    pub fn load_imported(
        &self,
        family: &str,
        source: ImportedModelSource,
        operation: ImportedModelOperation,
        spec: &LoadSpec,
    ) -> Result<Box<dyn Generator>> {
        self.load_imported_as(family, source, operation, None, spec)
    }

    /// [`Self::load_imported`] through the provider the caller names (see
    /// [`Self::imported_model_descriptor_as`]).
    pub fn load_imported_as(
        &self,
        family: &str,
        source: ImportedModelSource,
        operation: ImportedModelOperation,
        provider_id: Option<&str>,
        spec: &LoadSpec,
    ) -> Result<Box<dyn Generator>> {
        let adapter = self
            .checkpoint_adapters
            .iter()
            .find(|adapter| {
                adapter.family == family || adapter.compatibility_projection.family == family
            })
            .ok_or_else(|| Error::Unsupported(format!("no checkpoint adapter for {family}")))?;
        if let Some(reuse) = adapter.loader_reuse {
            let replacement = spec
                .checkpoint_component(reuse.component_role)
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "{family}: missing imported {} replacement",
                        reuse.component_role
                    ))
                })?;
            let shape_matches = matches!(
                (source, replacement),
                (ImportedModelSource::TransformerFile, WeightsSource::File(_))
                    | (
                        ImportedModelSource::TransformerDirectory,
                        WeightsSource::Dir(_)
                    )
            );
            if !shape_matches
                || !matches!(spec.weights, WeightsSource::Dir(_))
                || spec.components.keys().any(|key| {
                    key.starts_with("checkpoint-")
                        && key != &format!("checkpoint-{}", reuse.component_role)
                })
            {
                return Err(Error::Unsupported(format!(
                    "{family}: imported component shape does not match registered loader reuse"
                )));
            }
        } else if spec
            .components
            .keys()
            .any(|key| key.starts_with("checkpoint-"))
        {
            return Err(Error::Unsupported(format!(
                "{family}: this loader does not declare component replacement"
            )));
        }
        let descriptor = self
            .imported_model_descriptor_as(
                adapter.compatibility_projection.family,
                source,
                operation,
                provider_id,
            )
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "no imported provider{} for {family}/{source:?}/{operation:?}",
                    provider_id.map(|id| format!(" {id:?}")).unwrap_or_default()
                ))
            })?;
        crate::reject_unsupported_adapters(
            descriptor.id,
            &descriptor.capabilities,
            spec.adapters.len(),
        )?;
        self.load(descriptor.id, spec)
    }

    /// Provider-owned warm 1024² activation transient for `id`.
    /// `Ok(None)` is the compatibility-safe unmeasured state, including for a known platform-composed
    /// memory route with no standalone generator registration; genuinely unknown ids remain errors.
    pub fn activation_memory_bytes_1024(&self, id: &str) -> Result<Option<u64>> {
        let has_generator = self.generator_index.contains_key(id);
        let is_composed_route = self.composed_memory_strategy_ids.contains(&id);
        if !has_generator && !is_composed_route {
            return Err(Error::Msg(format!("no generator registered for id '{id}'")));
        }
        Ok(self
            .activation_memory_index
            .get(id)
            .map(|&idx| self.activation_memory[idx].anchor.bytes_1024))
    }

    /// Provider-owned PRE-FIT bytes of a request's reference work for generator `id` on `spec`.
    /// `facts == None` (no references) is `Ok(Some(0))` for a registered provider, so decisions
    /// without references are unchanged; an unregistered provider is `Ok(None)` (unpriced); an
    /// unknown id is an error.
    pub fn reference_workspace_bytes(
        &self,
        id: &str,
        spec: &LoadSpec,
        facts: Option<&crate::MemoryReferenceResourceFacts>,
    ) -> Result<Option<u64>> {
        if !self.generator_index.contains_key(id) {
            return Err(Error::Msg(format!("no generator registered for id '{id}'")));
        }
        let Some(registration) = self
            .reference_workspace_index
            .get(id)
            .map(|&idx| &self.reference_workspace[idx])
        else {
            return Ok(None);
        };
        match facts {
            None => Ok(Some(0)),
            Some(facts) => (registration.reference_workspace_bytes)(spec, facts).map(Some),
        }
    }

    /// Every adopted memory-strategy registration in this explicit catalog.
    pub fn memory_strategy_registrations(
        &self,
    ) -> impl ExactSizeIterator<Item = &MemoryRegistration> {
        self.memory_strategy.iter()
    }

    /// Construct every route-derived, weights-free contract witness without opening weights.
    ///
    /// Coverage is fail-closed: each memory-strategy registration must resolve to a registered
    /// [`crate::RouteRecord`] declaring `structure.memory_contract`. Every declaration must publish a
    /// non-empty unique selector set and construct a contract for the paired provider id.
    /// `resident_only` declarations are checked across the same axes to confirm all non-resident
    /// strategies remain [`MemoryStrategySupport::Missing`] and omitted from the returned
    /// optimized-surface inventory.
    pub fn memory_contract_surfaces(&self) -> Result<Vec<MemoryContractSurface>> {
        let mut out = Vec::new();
        for registration in &self.memory_strategy {
            let Some(route) = self
                .route_record(registration.provider_id)
                .filter(|route| route.structure.memory_contract.is_some())
            else {
                return Err(Error::Msg(format!(
                    "memory-strategy registration '{}' has no RouteRecord declaring structure.memory_contract",
                    registration.provider_id
                )));
            };
            let mem = route.structure.memory_contract.as_ref().expect("checked");
            let surface_specs = mem.surface_universe.surface_specs();
            let is_resident_only = mem.resident_only;
            if surface_specs.is_empty() {
                return Err(Error::Msg(format!(
                    "memory-contract route '{}' publishes no surface selectors",
                    registration.provider_id
                )));
            }
            let mut selectors = std::collections::BTreeSet::new();
            for surface in surface_specs {
                if !surface.selector.matches_spec(&surface.spec) {
                    return Err(Error::Msg(format!(
                        "memory-contract route '{}' selector '{}' does not match its LoadSpec",
                        registration.provider_id,
                        surface.selector.id()
                    )));
                }
                if !selectors.insert(surface.selector.id()) {
                    return Err(Error::Msg(format!(
                        "memory-contract route '{}' repeats surface selector '{}'",
                        registration.provider_id,
                        surface.selector.id()
                    )));
                }
                let contract = route
                    .derive_memory_contract(
                        &surface.spec,
                        crate::RouteMemoryDerivationMode::WeightsFree {
                            resolved_tier: Some(surface.selector.tier),
                        },
                    )
                    .map_err(|error| {
                        Error::Msg(format!(
                            "memory-contract route '{}' failed surface '{}': {error}",
                            registration.provider_id,
                            surface.selector.id()
                        ))
                    })?;
                if contract.provider_id != registration.provider_id {
                    return Err(Error::Msg(format!(
                        "memory-contract route '{}' surface '{}' returned contract for '{}'",
                        registration.provider_id,
                        surface.selector.id(),
                        contract.provider_id
                    )));
                }
                if is_resident_only {
                    let optimized = contract.strategies.iter().find(|capability| {
                        capability.strategy != MemoryStrategy::Resident
                            && capability.support != MemoryStrategySupport::Missing
                    });
                    if let Some(capability) = optimized {
                        return Err(Error::Msg(format!(
                            "resident-only memory-contract route '{}' surface '{}' exposes {:?} as {:?}",
                            registration.provider_id,
                            surface.selector.id(),
                            capability.strategy,
                            capability.support
                        )));
                    }
                    let errors = contract.conformance_errors();
                    if !errors.is_empty() {
                        return Err(Error::Msg(format!(
                            "resident-only memory-contract route '{}' surface '{}' is malformed: {}",
                            registration.provider_id,
                            surface.selector.id(),
                            errors.join("; ")
                        )));
                    }
                    continue;
                }
                out.push(MemoryContractSurface {
                    selector: surface.selector,
                    spec: surface.spec,
                    contract,
                    composed: self
                        .composed_memory_strategy_ids
                        .contains(&registration.provider_id),
                });
            }
        }
        Ok(out)
    }

    pub fn memory_execution_registrations(
        &self,
    ) -> impl ExactSizeIterator<Item = &MemoryExecutionRegistration> {
        self.memory_execution.iter()
    }

    pub fn memory_execution_registration(&self, id: &str) -> Option<&MemoryExecutionRegistration> {
        self.memory_execution_index
            .get(id)
            .map(|&idx| &self.memory_execution[idx])
    }

    /// Reject a [`LoadSpec`] whose requested quant tier this platform's backend does not implement,
    /// as declared by [`ProviderRegistryBuilder::reject_quant`], or whose YuE2 AR mode a different
    /// provider would silently ignore.
    ///
    /// The single boundary every registry-routed load of every provider kind passes through, so one
    /// check covers the whole catalog — the composition root states the platform's tier support once
    /// instead of each provider re-deriving it. Runs *after* id resolution so an unknown id still
    /// reports as an unknown id.
    pub(super) fn ensure_quant_supported(
        &self,
        id: &str,
        spec: &LoadSpec,
        kind: &str,
    ) -> Result<()> {
        let supports_ar_load_controls = kind == "generator"
            && self
                .generator_descriptor(id)
                .is_some_and(|descriptor| descriptor.capabilities.supports_ar_load_controls);
        if spec.yue2_ar_mode != crate::Yue2ArMode::Native && !supports_ar_load_controls {
            return Err(Error::Unsupported(format!(
                "the YuE2 AR mode {:?} cannot be used by provider '{id}'",
                spec.yue2_ar_mode
            )));
        }
        if spec.yue2_compute_policy != crate::Yue2ComputePolicy::Legacy
            && !supports_ar_load_controls
        {
            return Err(Error::Unsupported(format!(
                "the YuE2 compute policy {:?} cannot be used by provider '{id}'",
                spec.yue2_compute_policy
            )));
        }
        let Some(quant) = spec.quantize else {
            return Ok(());
        };
        match self.rejected_quants.iter().find(|(q, _)| *q == quant) {
            Some((_, reason)) => Err(Error::Unsupported(format!(
                "quant tier {quant:?} is not implemented by this runtime's backend \
                 (requested for '{id}'): {reason}. Refusing to load rather than silently \
                 serving a different tier's numerics."
            ))),
            None => {
                // A NEW packed float format never inherits affine Q8 support. Reuse
                // the descriptor's exact typed list as the one opt-in source; no
                // parallel builder allow-list or model-id exception exists.
                if quant == Quant::Fp8Rowwise
                    && (kind != "generator"
                        || !self.generator_descriptor(id).is_some_and(|descriptor| {
                            descriptor.capabilities.supported_quants.contains(&quant)
                        }))
                {
                    return Err(Error::Unsupported(format!("provider '{id}' does not advertise the exact fp8r packed format (it is not Q8); install/convert a compatible artifact and select a supported native tier")));
                }
                Ok(())
            }
        }
    }

    explicit_registry_kind!(
        generators,
        load,
        generators,
        generator_index,
        ModelRegistration,
        "generator",
        dyn Generator,
        load_with_receipts
    );
    explicit_registry_kind!(
        transforms,
        load_transform,
        transforms,
        transform_index,
        TransformRegistration,
        "transform",
        dyn Transform,
        super::media_receipts::load_transform
    );
    explicit_registry_kind!(
        audio_transforms,
        load_audio_transform,
        audio_transforms,
        audio_transform_index,
        AudioTransformRegistration,
        "audio transform",
        dyn AudioTransform,
        super::media_receipts::load_audio_transform
    );
    explicit_registry_kind!(
        trainers,
        load_trainer,
        trainers,
        trainer_index,
        TrainerRegistration,
        "trainer",
        dyn Trainer
    );
    explicit_registry_kind!(
        captioners,
        load_captioner,
        captioners,
        captioner_index,
        CaptionerRegistration,
        "captioner",
        dyn Captioner,
        super::media_receipts::load_captioner
    );
    explicit_registry_kind!(
        transcribers,
        load_transcriber,
        transcribers,
        transcriber_index,
        TranscriberRegistration,
        "transcriber",
        dyn Transcriber,
        super::media_receipts::load_transcriber
    );
    explicit_registry_kind!(
        image_embedders,
        load_image_embedder,
        image_embedders,
        image_embedder_index,
        ImageEmbedderRegistration,
        "image embedder",
        dyn ImageEmbedder,
        super::media_receipts::load_image_embedder
    );
    explicit_registry_kind!(
        text_embedders,
        load_text_embedder,
        text_embedders,
        text_embedder_index,
        TextEmbedderRegistration,
        "text embedder",
        dyn TextEmbedder,
        super::media_receipts::load_text_embedder
    );
    explicit_registry_kind!(
        voice_embedders,
        load_voice_embedder,
        voice_embedders,
        voice_embedder_index,
        VoiceEmbedderRegistration,
        "voice embedder",
        dyn VoiceEmbedder,
        super::media_receipts::load_voice_embedder
    );
    explicit_registry_kind!(
        audio_embedders,
        load_audio_embedder,
        audio_embedders,
        audio_embedder_index,
        AudioEmbedderRegistration,
        "audio embedder",
        dyn AudioEmbedder,
        super::media_receipts::load_audio_embedder
    );
    explicit_registry_kind!(
        refmod_extractors,
        load_refmod_extractor,
        refmod_extractors,
        refmod_extractor_index,
        RefModExtractorRegistration,
        "refmod extractor",
        dyn crate::refmod::RefModExtractor,
        super::media_receipts::load_refmod_extractor
    );

    /// Return the provider-owned on-disk component footprint for generator `id`, when declared.
    ///
    /// The lookup is scoped to this explicit runtime catalog. `Ok(None)` means the provider does not
    /// declare a split; unknown ids and provider accounting failures remain errors so consumers can
    /// deliberately choose whether to fail open.
    pub fn footprint(&self, id: &str, spec: &LoadSpec) -> Result<Option<PerComponentBytes>> {
        let registration = self
            .generator_index
            .get(id)
            .map(|&idx| &self.generators[idx])
            .ok_or_else(|| Error::Msg(format!("no generator registered for id '{id}'")))?;
        if spec.quantize == Some(Quant::Fp8Rowwise) {
            self.ensure_quant_supported(id, spec, "generator")?;
        }
        match registration.footprint {
            Some(footprint) => spec
                .read_prepared_files_unchanged(|| footprint(spec))
                .map(Some),
            None => Ok(None),
        }
    }

    /// Return the provider-owned memory-strategy contract for `id`, when adopted.
    ///
    /// `Ok(None)` is the compatibility-safe resident-only/unverified state. Unknown provider ids
    /// remain errors; a malformed adopted contract also fails instead of being silently trusted.
    pub fn memory_strategy_contract(
        &self,
        id: &str,
        spec: &LoadSpec,
    ) -> Result<Option<MemoryProviderContract>> {
        let has_generator = self.generator_index.contains_key(id);
        let is_composed_route = self.composed_memory_strategy_ids.contains(&id);
        if !has_generator && !is_composed_route {
            return Err(Error::Msg(format!("no generator registered for id '{id}'")));
        }
        if spec.quantize == Some(Quant::Fp8Rowwise) {
            self.ensure_quant_supported(id, spec, "generator")?;
        }
        let Some(registration) = self
            .memory_strategy_index
            .get(id)
            .map(|&idx| &self.memory_strategy[idx])
        else {
            return Ok(None);
        };
        let contract = spec.read_prepared_files_unchanged(|| (registration.contract)(spec))?;
        let errors = contract.conformance_errors();
        if !errors.is_empty() {
            return Err(Error::Msg(format!(
                "memory-strategy contract '{id}' is malformed: {}",
                errors.join("; ")
            )));
        }
        Ok(Some(contract))
    }

    /// Derive a weights-free memory contract directly from the registered [`crate::RouteRecord`] for
    /// `id` when it declares `structure.memory_contract` (`SW-7013` / `ENG-13`).
    pub fn weights_free_memory_contract(
        &self,
        id: &str,
        spec: &LoadSpec,
    ) -> Result<Option<MemoryProviderContract>> {
        let has_generator = self.generator_index.contains_key(id);
        let is_composed_route = self.composed_memory_strategy_ids.contains(&id);
        if !has_generator && !is_composed_route {
            return Err(Error::Msg(format!("no generator registered for id '{id}'")));
        }
        if spec.quantize == Some(Quant::Fp8Rowwise) {
            self.ensure_quant_supported(id, spec, "generator")?;
        }
        let Some(route) = self
            .route_record(id)
            .filter(|r| r.structure.memory_contract.is_some())
        else {
            return Ok(None);
        };
        let contract = route.weights_free_memory_contract(spec)?;
        let errors = contract.conformance_errors();
        if !errors.is_empty() {
            return Err(Error::Msg(format!(
                "weights-free derived memory contract '{id}' is malformed: {}",
                errors.join("; ")
            )));
        }
        Ok(Some(contract))
    }

    /// Derive a production memory contract directly from the registered [`crate::RouteRecord`] for `id`
    /// when it declares `structure.memory_contract`, invoking attached runtime hooks (`SW-7013`).
    pub fn memory_contract_for_route(
        &self,
        id: &str,
        spec: &LoadSpec,
    ) -> Result<Option<MemoryProviderContract>> {
        let has_generator = self.generator_index.contains_key(id);
        let is_composed_route = self.composed_memory_strategy_ids.contains(&id);
        if !has_generator && !is_composed_route {
            return Err(Error::Msg(format!("no generator registered for id '{id}'")));
        }
        if spec.quantize == Some(Quant::Fp8Rowwise) {
            self.ensure_quant_supported(id, spec, "generator")?;
        }
        let Some(route) = self
            .route_record(id)
            .filter(|r| r.structure.memory_contract.is_some())
        else {
            return Ok(None);
        };
        let contract =
            spec.read_prepared_files_unchanged(|| route.memory_contract_for_route(spec))?;
        let errors = contract.conformance_errors();
        if !errors.is_empty() {
            return Err(Error::Msg(format!(
                "route-derived memory contract '{id}' is malformed: {}",
                errors.join("; ")
            )));
        }
        Ok(Some(contract))
    }

    /// Run the weights-free descriptor and route conformance sweep over this explicit catalog.
    pub fn descriptor_conformance_errors(&self) -> Vec<String> {
        let mut errs = descriptor_conformance_errors_for(
            &self.generators,
            &self.transforms,
            &self.audio_transforms,
            &self.trainers,
            &self.captioners,
            &self.transcribers,
            &self.image_embedders,
            &self.text_embedders,
            &self.voice_embedders,
            &self.audio_embedders,
            &self.refmod_extractors,
        );
        for route in &self.route_records {
            for err in crate::route_record_conformance_errors(route) {
                if !errs.contains(&err) {
                    errs.push(err);
                }
            }
        }
        errs
    }
}

// ---------------------------------------------------------------------------------------------
// Descriptor-level conformance sweep (sc-9098, F-009)
// ---------------------------------------------------------------------------------------------
