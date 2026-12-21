//! Tier 0 `PAT-2` conformance suite: one-change equivalent rung adoption (`SW-7011` / `ENG-12`).
//!
//! Verifies:
//! - `HeadChunkedAttentionFeature` registers as `FeatureClass::Equivalent` on `AttentionOp`,
//!   applies structurally on every `AttentionOp`-backed route, and flips off when the shared-layer
//!   precondition is removed (`HOOK-4`).
//! - `price_head_chunked_r3_attention` strictly reduces peak attention score/workspace bytes as
//!   `head_chunk_size` decreases, fails closed on `0`, preserves `AP3` inertness when disabled,
//!   and bridges cleanly into existing `MemoryStrategy::BoundedAttention` / `MemoryProviderContract`
//!   admission (`select_equivalent_r3_admission`).
//! - Dynamic `PAT-2` one-change adoption: adding a brand-new synthetic `FeatureSpec` with
//!   `FeatureClass::Equivalent` and an `EquivalentMemoryMeasureSpec` to a `FeatureRegistry` causes
//!   `discover_equivalent_feature_measures`, `select_equivalent_feature_admission`, and
//!   `ExportedFeatureApplicabilityV2` to adopt, price, and select it across every route using that
//!   shared layer with ZERO edits to route, family, or admission code, while unconditionally
//!   excluding `Recipe` and `Diagnostic` specs (`MEM-4` / `DEC-8`).

use gen_core::attention::{
    price_head_chunked_r3_attention, price_r3_attention, AttentionBudget, AttnChunkAxis,
    AttnKernelPreference, AttnPolicy, R3AttentionShape, H3_CUDA_CUBLAS_WORKSPACE_BYTES,
};
use gen_core::export::ExportedFeatureApplicabilityV2;
use gen_core::feature::{
    ComposedHeadChunkedAttentionConfig, ComposedPassPlan, ComposedRenderPlan,
    EquivalentMemoryMeasureSpec, FeatureClass, FeatureHookBinding, FeatureInapplicabilityCode,
    FeatureInapplicabilityReason, FeatureInvocation, FeatureMemoryEffect, FeatureParameterDomain,
    FeatureParameterSchema, FeatureParameterSpec, FeatureParameters, FeatureRegistry,
    FeatureRelations, FeatureRouteStructure, FeatureSpec, HeadChunkedAttentionFeature, HookPoint,
    HookTiming, Pass0ConditioningRequirement, TransitionResidency,
};
use gen_core::memory_strategy::{
    discover_equivalent_feature_measures, price_head_chunked_r3_candidate,
    qualify_r3_attention_candidate, select_equivalent_feature_admission,
    select_equivalent_r3_admission, EquivalentR3Candidate, MemoryBackendRealization, MemoryBudget,
    MemoryParameterRanges, MemoryProviderContract, MemoryStrategy, MemoryStrategySupport,
    R3AdmissionRefusal,
};
use gen_core::{
    BoundedAttentionFeature, BoundedDecodeFeature, Error, Modality, RenderStage, Result,
    KL2D_16CH_TILING_LAW,
};

fn attention_backed_route(route_id: &str, modality: Modality) -> FeatureRouteStructure {
    FeatureRouteStructure {
        route_id: route_id.to_string(),
        family: "test_transformer_family".to_string(),
        backend: "mlx".to_string(),
        modality,
        is_diffusion_route: modality != Modality::Vector,
        has_render_plan: true,
        has_packed_image_trajectory: modality == Modality::Image,
        supports_spatial_unpack_repack: modality == Modality::Image,
        supports_clean_estimate_renoise_transition: modality == Modality::Image,
        pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
        supports_multiphase_denoise: false,
        supports_produced_reference_multipass: false,
        supports_expert_switching: false,
        supports_pag: true,
        supports_nag: false,
        supports_guidance: true,
        default_executed_steps: Some(20),
        pixel_stride: Some(16),
        token_width: Some(64),
        min_size: Some(256),
        tiling_law: Some(KL2D_16CH_TILING_LAW),
        supports_bounded_attention: true,
        streamable_block_count: Some(32),
        block_residency_windows: None,
        block_residency_unavailable_reason: None,
        block_residency_conditions: Vec::new(),
        conditioning_modules: Vec::new(),
    }
}

fn base_plan(route: &FeatureRouteStructure) -> ComposedRenderPlan {
    let pass = ComposedPassPlan::single_phase(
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
    .expect("valid base pass plan");
    ComposedRenderPlan {
        route_id: route.route_id.clone(),
        backend: route.backend.clone(),
        sample_count: 1,
        request_has_phases: false,
        pass0_has_conditioning: false,
        resolved_feature_order: Vec::new(),
        passes: vec![pass],
    }
}

fn exact_budget(total_bytes: u64) -> MemoryBudget {
    MemoryBudget {
        total_bytes,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    }
}

fn r3_enabled_contract_with_sizes(
    provider_id: &str,
    attention_chunk_sizes: Vec<u32>,
) -> MemoryProviderContract {
    let mut contract = MemoryProviderContract::compatibility_default(
        provider_id,
        MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract.lifecycle.attention_chunking = true;
    let cap = contract
        .strategies
        .iter_mut()
        .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
        .expect("compatibility_default declares BoundedAttention");
    cap.support = MemoryStrategySupport::Implemented;
    cap.parameters = MemoryParameterRanges {
        attention_chunk_sizes,
        ..Default::default()
    };
    assert_eq!(
        contract.conformance_errors(),
        Vec::<String>::new(),
        "test contract must satisfy MemoryProviderContract static conformance"
    );
    contract
}

fn r3_enabled_contract(provider_id: &str) -> MemoryProviderContract {
    r3_enabled_contract_with_sizes(
        provider_id,
        vec![256 * 1024 * 1024, 128 * 1024 * 1024, 64 * 1024 * 1024],
    )
}

#[test]
fn head_chunked_attention_registers_as_equivalent_and_flips_structurally_hook4() {
    let registry = FeatureRegistry::standard();
    assert_eq!(
        registry.specs().len(),
        14,
        "standard FeatureRegistry must contain 14 specs after HeadChunkedAttentionFeature, ChainedDenoisePassesFeature, CfgZeroStarFeature, and NagFeature adoption"
    );

    let spec = registry
        .get(HeadChunkedAttentionFeature::ID)
        .expect("head_chunked_attention must be registered in FeatureRegistry::standard()");
    assert_eq!(spec.id(), "head_chunked_attention");
    assert_eq!(spec.version(), 1);
    assert_eq!(spec.class(), FeatureClass::Equivalent);

    let bindings = spec.hook_bindings();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].hook_point, HookPoint::AttentionBlock);
    assert_eq!(bindings[0].stage, RenderStage::Denoise);
    assert_eq!(bindings[0].timing, HookTiming::Observe);
    assert!(!bindings[0].result_changing);

    let relations = spec.relations();
    assert!(relations.conflicts_with_features.is_empty());
    assert!(relations.conflicts_with_axes.is_empty());
    assert_eq!(relations.requires_capabilities, vec!["attention_op"]);

    let measure = spec
        .equivalent_memory_measure()
        .expect("head_chunked_attention must declare an EquivalentMemoryMeasureSpec");
    assert_eq!(measure.strategy, MemoryStrategy::BoundedAttention);
    assert_eq!(measure.shared_layer, "AttentionOp");
    assert!(!measure.quality_bound.is_empty());
    assert!(!measure.memory_reduction_law.is_empty());
    assert!(measure.reduces_activation_or_residency_peak);

    // Applies structurally on every AttentionOp-backed route across modalities.
    for (route_id, modality) in [
        ("flux_image_route", Modality::Image),
        ("wan_video_route", Modality::Video),
        ("h3_both_route", Modality::Both),
    ] {
        let route = attention_backed_route(route_id, modality);
        let app = spec.applicability(&route);
        assert!(
            app.applicable,
            "{route_id} must adopt head_chunked_attention"
        );
        assert!(app.reasons.is_empty());
        assert_eq!(app.class, FeatureClass::Equivalent);

        let exported = ExportedFeatureApplicabilityV2::from_feature_applicability(&app);
        assert_eq!(exported.feature_id, "head_chunked_attention");
        assert_eq!(exported.class, "equivalent");
        assert!(exported.applicable);
        assert_eq!(exported.hook_points, vec!["attention_block"]);
    }

    // HOOK-4: removing the AttentionOp structural precondition flips applicability immediately.
    let mut non_attention_route = attention_backed_route("non_attention_route", Modality::Audio);
    non_attention_route.supports_bounded_attention = false;
    let flipped = spec.applicability(&non_attention_route);
    assert!(!flipped.applicable);
    assert!(flipped
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingBoundedAttentionSupport));

    // Composition wires head_chunked_attention cleanly and rejects invalid parameters fail-closed.
    let route = attention_backed_route("compose_route", Modality::Image);
    let composed = registry
        .compose(
            &route,
            base_plan(&route),
            &[
                FeatureInvocation {
                    feature_id: HeadChunkedAttentionFeature::ID.to_string(),
                    parameters: FeatureParameters::HeadChunkedAttention { head_chunk_size: 4 },
                },
                FeatureInvocation {
                    feature_id: BoundedAttentionFeature::ID.to_string(),
                    parameters: FeatureParameters::BoundedAttention {
                        max_score_elements: 64 * 1024 * 1024,
                        chunk_axis: AttnChunkAxis::Heads,
                    },
                },
            ],
        )
        .expect("head_chunked_attention must compose conflict-free with bounded_attention");
    assert_eq!(
        composed.passes[0].head_chunked_attention,
        Some(ComposedHeadChunkedAttentionConfig { head_chunk_size: 4 })
    );

    // Disabled composition leaves head_chunked_attention None (`AP3`).
    let uncomposed = registry
        .compose(&route, base_plan(&route), &[])
        .expect("empty feature set composes");
    assert_eq!(uncomposed.passes[0].head_chunked_attention, None);

    // Invalid head_chunk_size fails closed.
    for invalid in [0u32, 257u32] {
        assert!(registry
            .compose(
                &route,
                base_plan(&route),
                &[FeatureInvocation {
                    feature_id: HeadChunkedAttentionFeature::ID.to_string(),
                    parameters: FeatureParameters::HeadChunkedAttention {
                        head_chunk_size: invalid,
                    },
                }],
            )
            .is_err());
    }
}

#[test]
fn price_head_chunked_r3_attention_reduces_workspace_and_bridges_existing_r3_admission() {
    let shape = R3AttentionShape {
        batch: 1,
        heads: 48,
        q_len: 4096,
        k_len: 4096,
        head_dim: 128,
        element_bytes: 2,
    };
    let base_policy = AttnPolicy::dense().with_kernel(AttnKernelPreference::MaterializedF32Scores);

    // AP3: disabled (`None`) is byte-for-byte identical to `price_r3_attention`.
    let baseline = price_r3_attention(shape, base_policy, None, H3_CUDA_CUBLAS_WORKSPACE_BYTES)
        .expect("dense pricing");
    let disabled = price_head_chunked_r3_attention(
        shape,
        None,
        base_policy,
        None,
        H3_CUDA_CUBLAS_WORKSPACE_BYTES,
    )
    .expect("disabled head-chunked pricing");
    assert_eq!(disabled, baseline);
    assert_eq!(disabled.active_heads, 48);
    assert_eq!(disabled.num_chunks, 1);

    // Invalid `Some(0)` fails closed.
    assert!(price_head_chunked_r3_attention(shape, Some(0), base_policy, None, 0).is_err());

    // Monotonic strict reduction across decreasing head chunk sizes.
    let mut prev_score_bytes = baseline.retained_score_bytes;
    let mut prev_workspace_bytes = baseline.retained_workspace_bytes;
    for &(chunk_size, expected_chunks) in &[(24u32, 2u64), (12, 4), (8, 6), (4, 12), (1, 48)] {
        let priced = price_head_chunked_r3_attention(
            shape,
            Some(chunk_size),
            base_policy,
            None,
            H3_CUDA_CUBLAS_WORKSPACE_BYTES,
        )
        .expect("head-chunked pricing");
        assert_eq!(priced.chunk_axis, AttnChunkAxis::Heads);
        assert_eq!(priced.active_heads, u64::from(chunk_size));
        assert_eq!(priced.num_chunks, expected_chunks);
        assert_eq!(
            priced.retained_score_bytes,
            baseline.unchunked_score_bytes / expected_chunks
        );
        assert!(priced.retained_score_bytes < prev_score_bytes);
        assert!(priced.retained_workspace_bytes < prev_workspace_bytes);
        assert_eq!(
            priced.retained_workspace_bytes,
            priced.retained_score_bytes + H3_CUDA_CUBLAS_WORKSPACE_BYTES
        );
        prev_score_bytes = priced.retained_score_bytes;
        prev_workspace_bytes = priced.retained_workspace_bytes;
    }

    // Bridge directly into existing `select_equivalent_r3_admission` + `MemoryProviderContract`
    // with ZERO changes to SceneWorks admission.
    let non_attn_bytes = 8 * 1024 * 1024 * 1024u64;
    let cand_16 = price_head_chunked_r3_candidate(
        "head_chunk_16",
        non_attn_bytes,
        shape,
        16,
        base_policy,
        None,
        H3_CUDA_CUBLAS_WORKSPACE_BYTES,
    )
    .unwrap();
    let cand_4 = price_head_chunked_r3_candidate(
        "head_chunk_4",
        non_attn_bytes,
        shape,
        4,
        base_policy,
        None,
        H3_CUDA_CUBLAS_WORKSPACE_BYTES,
    )
    .unwrap();
    let cand_3 = price_head_chunked_r3_candidate(
        "head_chunk_3",
        non_attn_bytes,
        shape,
        3,
        base_policy,
        None,
        H3_CUDA_CUBLAS_WORKSPACE_BYTES,
    )
    .unwrap();
    assert!(cand_3.incremental_peak_bytes < cand_4.incremental_peak_bytes);
    assert!(cand_4.incremental_peak_bytes < cand_16.incremental_peak_bytes);

    let contract = r3_enabled_contract("demo_dit_route");
    let tight_budget = exact_budget(cand_4.incremental_peak_bytes);
    let r3_candidates = [cand_16.clone(), cand_4.clone()];
    let admitted = select_equivalent_r3_admission(tight_budget, Some(&contract), &r3_candidates)
        .expect("existing R3 admission must select head-chunked candidate");
    assert_eq!(admitted.id, "head_chunk_4");
    assert_eq!(admitted.chunk_axis, AttnChunkAxis::Heads);

    // Against a realistic validated 64 Mi-capped contract, shape-derived head-chunk candidates
    // (`cand_3` = 48 Mi, `cand_4` = 64 Mi) qualify because `max_score_elements <= max_published`,
    // while `cand_16` (256 Mi > 64 Mi) and a non-published `QueryRows` size (48 Mi) are rejected.
    let contract_64m = r3_enabled_contract_with_sizes("demo_dit_64m", vec![64 * 1024 * 1024]);
    assert!(qualify_r3_attention_candidate(Some(&contract_64m), &cand_3).is_ok());
    assert!(qualify_r3_attention_candidate(Some(&contract_64m), &cand_4).is_ok());
    assert!(matches!(
        qualify_r3_attention_candidate(Some(&contract_64m), &cand_16),
        Err(R3AdmissionRefusal::InvalidAttentionBudget { .. })
    ));
    let query_rows_48m = EquivalentR3Candidate::equivalent(
        "query_rows_48m",
        cand_3.max_score_elements,
        AttnChunkAxis::QueryRows,
        cand_3.incremental_peak_bytes,
    );
    assert!(matches!(
        qualify_r3_attention_candidate(Some(&contract_64m), &query_rows_48m),
        Err(R3AdmissionRefusal::InvalidAttentionBudget { .. })
    ));
    let r3_candidates_64m = [cand_16, cand_4.clone(), cand_3.clone()];
    let admitted_3 = select_equivalent_r3_admission(
        exact_budget(cand_3.incremental_peak_bytes),
        Some(&contract_64m),
        &r3_candidates_64m,
    )
    .expect("validated 64 Mi contract must admit 48 Mi head-chunked candidate");
    assert_eq!(admitted_3.id, "head_chunk_3");

    // Budget tightened by 1 byte fails closed rather than silently mutating quant tier or recipe.
    let too_tight = exact_budget(cand_4.incremental_peak_bytes - 1);
    assert!(select_equivalent_r3_admission(too_tight, Some(&contract), &[cand_4]).is_err());

    // Respects tighter AttentionBudget alongside head_chunk_size.
    let dual_policy = AttnPolicy::dense().with_budget(AttentionBudget::CONSTRAINED);
    let dual = price_head_chunked_r3_attention(shape, Some(16), dual_policy, None, 0).unwrap();
    assert!(dual.active_heads <= 16);
    assert!(dual.active_score_elements <= AttentionBudget::CONSTRAINED.max_score_elements());

    // `Bf16RoundedEager` is excluded from head chunking on both backends, so candidate pricing
    // fails closed with `Error::Unsupported` rather than claiming a head-chunked reduction.
    let bf16_policy = AttnPolicy::dense()
        .with_kernel(gen_core::attention::AttnKernelPreference::Bf16RoundedEager);
    let bf16_err = price_head_chunked_r3_candidate(
        "bf16_head_chunk_4",
        non_attn_bytes,
        shape,
        4,
        bf16_policy,
        None,
        H3_CUDA_CUBLAS_WORKSPACE_BYTES,
    )
    .unwrap_err();
    assert!(matches!(bf16_err, gen_core::Error::Unsupported(_)));
}

/// Synthetic PAT-2 proof: a brand-new shared-layer `FeatureSpec` registered ONLY in the
/// `FeatureRegistry` (zero edits to routes, families, or admission).
struct SyntheticSharedRungFeature;

impl FeatureSpec for SyntheticSharedRungFeature {
    fn id(&self) -> &'static str {
        "synthetic_shared_rung"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Equivalent
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: vec![FeatureParameterSpec {
                name: "partition_factor",
                required: true,
                domain: FeatureParameterDomain::IntegerRange {
                    min: 2,
                    max: 16,
                    default: Some(4),
                    allowed_values: None,
                },
                description: "Synthetic shared-layer partition factor",
            }],
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations {
            requires_capabilities: vec!["attention_op"],
            ..Default::default()
        }
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Observe,
            pass_scope: None,
            result_changing: false,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn equivalent_memory_measure(&self) -> Option<EquivalentMemoryMeasureSpec> {
        Some(EquivalentMemoryMeasureSpec {
            strategy: MemoryStrategy::BoundedAttention,
            shared_layer: "AttentionOp",
            quality_bound: "synthetic_bit_exact_partition_equivalence",
            memory_reduction_law: "peak_attention_score_scaled_by_1_over_partition_factor",
            reduces_activation_or_residency_peak: true,
        })
    }

    fn inapplicability_reasons(
        &self,
        route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        if route.supports_attention_op() {
            Vec::new()
        } else {
            vec![FeatureInapplicabilityReason {
                code: FeatureInapplicabilityCode::MissingBoundedAttentionSupport,
                message: format!("route '{}' lacks AttentionOp", route.route_id),
            }]
        }
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> Result<()> {
        Ok(())
    }
}

/// A `FeatureClass::Recipe` feature that maliciously advertises an `EquivalentMemoryMeasureSpec`
/// to prove `MEM-4` / `DEC-8` unconditionally excludes non-equivalent features from admission.
struct SyntheticRecipeAttemptFeature;

impl FeatureSpec for SyntheticRecipeAttemptFeature {
    fn id(&self) -> &'static str {
        "synthetic_recipe_shortcut"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Recipe
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: Vec::new(),
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations::default()
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Observe,
            pass_scope: None,
            result_changing: true,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn equivalent_memory_measure(&self) -> Option<EquivalentMemoryMeasureSpec> {
        // Even if a Recipe buggily returns Some(...), admission MUST exclude it per MEM-4.
        Some(EquivalentMemoryMeasureSpec {
            strategy: MemoryStrategy::BoundedAttention,
            shared_layer: "AttentionOp",
            quality_bound: "invalid_recipe_claim",
            memory_reduction_law: "cuts_memory_by_99_percent_by_changing_output",
            reduces_activation_or_residency_peak: true,
        })
    }

    fn inapplicability_reasons(
        &self,
        _route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        Vec::new()
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> Result<()> {
        Err(Error::Unsupported("not invoked in test".into()))
    }
}

/// A `FeatureClass::Diagnostic` feature that also must never be selected by admission (`MEM-4`).
struct SyntheticDiagnosticAttemptFeature;

impl FeatureSpec for SyntheticDiagnosticAttemptFeature {
    fn id(&self) -> &'static str {
        "synthetic_diag_probe"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Diagnostic
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: Vec::new(),
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations::default()
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Observe,
            pass_scope: None,
            result_changing: false,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn equivalent_memory_measure(&self) -> Option<EquivalentMemoryMeasureSpec> {
        Some(EquivalentMemoryMeasureSpec {
            strategy: MemoryStrategy::BoundedAttention,
            shared_layer: "AttentionOp",
            quality_bound: "diagnostic",
            memory_reduction_law: "none",
            reduces_activation_or_residency_peak: true,
        })
    }

    fn inapplicability_reasons(
        &self,
        _route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        Vec::new()
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> Result<()> {
        Ok(())
    }
}

#[test]
fn pat2_dynamic_one_change_adoption_for_synthetic_shared_rung_and_mem4_enforcement() {
    let registry_a = FeatureRegistry::with_specs(vec![
        Box::new(BoundedDecodeFeature),
        Box::new(BoundedAttentionFeature),
        Box::new(HeadChunkedAttentionFeature),
        Box::new(SyntheticSharedRungFeature),
        Box::new(SyntheticRecipeAttemptFeature),
        Box::new(SyntheticDiagnosticAttemptFeature),
    ])
    .expect("synthetic PAT-2 registry builds");

    // Reversed registration order proves registration-order invariance.
    let registry_b = FeatureRegistry::with_specs(vec![
        Box::new(SyntheticDiagnosticAttemptFeature),
        Box::new(SyntheticRecipeAttemptFeature),
        Box::new(SyntheticSharedRungFeature),
        Box::new(HeadChunkedAttentionFeature),
        Box::new(BoundedAttentionFeature),
        Box::new(BoundedDecodeFeature),
    ])
    .expect("reversed synthetic PAT-2 registry builds");

    let route = attention_backed_route("any_attention_route", Modality::Image);
    let contract = r3_enabled_contract("any_attention_route");

    // 1. Structural discovery & export automatically adopt `synthetic_shared_rung` while excluding
    //    `Recipe` and `Diagnostic`.
    let discovered_a = discover_equivalent_feature_measures(&registry_a, &route);
    let discovered_b = discover_equivalent_feature_measures(&registry_b, &route);
    assert_eq!(discovered_a, discovered_b);

    let discovered_ids: Vec<&str> = discovered_a.iter().map(|d| d.feature_id).collect();
    assert!(discovered_ids.contains(&"synthetic_shared_rung"));
    assert!(discovered_ids.contains(&"head_chunked_attention"));
    assert!(discovered_ids.contains(&"bounded_attention"));
    assert!(discovered_ids.contains(&"bounded_decode"));
    assert!(!discovered_ids.contains(&"synthetic_recipe_shortcut"));
    assert!(!discovered_ids.contains(&"synthetic_diag_probe"));

    let exported_map = registry_a.evaluate_route(&route);
    let exported_synth = ExportedFeatureApplicabilityV2::from_feature_applicability(
        &exported_map["synthetic_shared_rung"],
    );
    assert_eq!(exported_synth.feature_id, "synthetic_shared_rung");
    assert_eq!(exported_synth.class, "equivalent");
    assert!(exported_synth.applicable);

    // 2. Admission dynamically prices and selects `synthetic_shared_rung` when it is the
    //    minimal sufficient equivalent measure that fits the budget, with ZERO admission edits.
    let baseline_peak = 16_000_000_000u64;
    let budget = exact_budget(10_000_000_000);
    let pricer = |entry: &gen_core::DiscoveredEquivalentMeasure,
                  base: u64|
     -> Option<(u64, String)> {
        // Note: `synthetic_recipe_shortcut` and `synthetic_diag_probe` must NEVER reach the pricer!
        assert_eq!(entry.feature_class, FeatureClass::Equivalent);
        match entry.feature_id {
            "bounded_attention" => Some((base - 2_000_000_000, "max_score=64Mi".into())),
            "head_chunked_attention" => Some((base - 4_000_000_000, "head_chunk_size=8".into())),
            "synthetic_shared_rung" => Some((base - 6_500_000_000, "partition_factor=4".into())),
            _ => None,
        }
    };

    let decision_a = select_equivalent_feature_admission(
        &registry_a,
        &route,
        budget,
        baseline_peak,
        Some(&contract),
        pricer,
    )
    .expect("admission must dynamically select synthetic_shared_rung");
    let decision_b = select_equivalent_feature_admission(
        &registry_b,
        &route,
        budget,
        baseline_peak,
        Some(&contract),
        pricer,
    )
    .expect("reversed registry must select identically");
    assert_eq!(decision_a, decision_b);

    let chosen = decision_a.selected.as_ref().expect("measure selected");
    assert_eq!(chosen.feature_id, "synthetic_shared_rung");
    assert_eq!(chosen.shared_layer, "AttentionOp");
    assert_eq!(chosen.strategy, MemoryStrategy::BoundedAttention);
    assert_eq!(chosen.priced_peak_bytes, 9_500_000_000);
    assert_eq!(chosen.bytes_saved, 6_500_000_000);
    assert_eq!(
        decision_a.bridged_strategy,
        MemoryStrategy::BoundedAttention
    );
    assert_eq!(
        decision_a.skipped_non_equivalent_features,
        vec!["synthetic_diag_probe", "synthetic_recipe_shortcut"]
    );

    // 3. AP3 inertness: when baseline already fits, no measure is activated.
    let ample_decision = select_equivalent_feature_admission(
        &registry_a,
        &route,
        exact_budget(baseline_peak),
        baseline_peak,
        Some(&contract),
        pricer,
    )
    .expect("baseline fit succeeds");
    assert!(ample_decision.selected.is_none());
    assert_eq!(ample_decision.bridged_strategy, MemoryStrategy::Resident);

    // 4. MEM-4 fail-closed refusal: when no Equivalent measure fits, admission refuses cleanly
    //    and never falls back to Recipe or Diagnostic.
    let refusal = select_equivalent_feature_admission(
        &registry_a,
        &route,
        exact_budget(9_000_000_000),
        baseline_peak,
        Some(&contract),
        pricer,
    )
    .expect_err("tight budget must fail closed");
    match refusal {
        gen_core::EquivalentFeatureAdmissionRefusal::InsufficientEquivalentMeasures {
            lowest_equivalent_peak_bytes,
            skipped_non_equivalent_features,
            ..
        } => {
            assert_eq!(lowest_equivalent_peak_bytes, Some(9_500_000_000));
            assert_eq!(
                skipped_non_equivalent_features,
                vec!["synthetic_diag_probe", "synthetic_recipe_shortcut"]
            );
        }
    }

    // 5. HOOK-4 structural flip: removing the AttentionOp precondition removes all AttentionOp
    //    measures (including `synthetic_shared_rung` and `head_chunked_attention`) immediately.
    let mut non_attn_route = route.clone();
    non_attn_route.supports_bounded_attention = false;
    let non_attn_discovered = discover_equivalent_feature_measures(&registry_a, &non_attn_route);
    assert!(non_attn_discovered
        .iter()
        .all(|d| d.measure.shared_layer != "AttentionOp"));
    assert!(select_equivalent_feature_admission(
        &registry_a,
        &non_attn_route,
        budget,
        baseline_peak,
        Some(&contract),
        pricer,
    )
    .is_err());
}
