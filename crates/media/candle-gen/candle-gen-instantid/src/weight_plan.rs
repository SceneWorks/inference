//! Declarative [`WeightPlan`] for InstantID (`candle-gen-instantid`, `SW-6993`, `WGT-1`, `REG-1`).
//!
//! Composes the SDXL fp16 backbone with IdentityNet ControlNet and the InstantID face Resampler /
//! IP-Adapter (accepting both `.safetensors` `SingleFile` and PyTorch `.bin`/`.pth` `Pth`).

use candle_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, CompiledWeightPlan, ComponentPlan, ComponentTier, DtypeIsland,
    DtypePolicy, KeyMatcher, KeyRules, PlannedDtype, PlannedQuantTier, QuantPredicate,
    SourceDialect, WeightExpectation, WeightLifecycleHooks, WeightPlan,
};
use candle_gen::gen_core::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use candle_gen::Result;

pub fn instantid_ip_adapter_component_plan() -> ComponentPlan {
    ComponentPlan {
        component_id: "ip_adapter".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Pth,
            SourceDialect::Diffusers,
        ],
        key_rules: KeyRules::identity("instantid-ip-adapter-candle-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F16,
            islands: vec![DtypeIsland {
                island_id: "instantid-fp16".into(),
                matcher: KeyMatcher::Any,
                dtype: PlannedDtype::F16,
            }],
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "instantid-ip-adapter-dense-floor",
            "InstantID face Resampler and IP-Adapter K/V projections stay dense in f16",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// InstantID's packed CLIP towers and load-time ControlNet folds quantize the selected Linear
/// weights. Norms, embeddings, convolution kernels, biases and the identity IP bundle stay dense.
fn packed_projection_plan(mut component: ComponentPlan, targets: KeyMatcher) -> ComponentPlan {
    component.tier = ComponentTier::follow_selected();
    component.quant_predicate = QuantPredicate {
        enabled: true,
        quantizable: targets,
        excluded: vec![KeyMatcher::contains("norm")],
        min_rank: 2,
        group_size: candle_gen::quant::QUANT_BLOCK,
        alignment_fallback: AlignmentFallback::KeepDense,
    };
    component
}

/// Full declarative [`WeightPlan`] for `instantid` (`REG-1`).
pub fn instantid_weight_plan() -> WeightPlan {
    let clip_projections = KeyMatcher::All {
        matchers: vec![
            KeyMatcher::suffix(".weight"),
            KeyMatcher::AnyOf {
                matchers: vec![
                    KeyMatcher::prefix("text_model.encoder.layers."),
                    KeyMatcher::exact("text_projection.weight"),
                ],
            },
        ],
    };
    let control_projections = KeyMatcher::AnyOf {
        matchers: [
            ".linear_1.weight",
            ".linear_2.weight",
            ".time_emb_proj.weight",
            ".to_q.weight",
            ".to_k.weight",
            ".to_v.weight",
            ".to_out.0.weight",
            ".ff.net.0.proj.weight",
            ".ff.net.2.weight",
            ".proj_in.weight",
            ".proj_out.weight",
        ]
        .into_iter()
        .map(KeyMatcher::suffix)
        .collect(),
    };
    WeightPlan::new(
        "instantid_candle",
        vec![
            candle_gen_sdxl::weight_plan::sdxl_unet_component_plan(),
            packed_projection_plan(
                candle_gen_sdxl::weight_plan::sdxl_clip_l_component_plan(),
                clip_projections.clone(),
            ),
            packed_projection_plan(
                candle_gen_sdxl::weight_plan::sdxl_clip_bigg_component_plan(),
                clip_projections,
            ),
            candle_gen_sdxl::weight_plan::sdxl_vae_component_plan(),
            packed_projection_plan(
                candle_gen_sdxl::weight_plan::sdxl_controlnet_component_plan(),
                control_projections,
            ),
            instantid_ip_adapter_component_plan(),
        ],
    )
}

pub fn ip_adapter_load_plan() -> WeightPlan {
    WeightPlan::new(
        "instantid_ip_adapter_candle",
        vec![instantid_ip_adapter_component_plan()],
    )
}

pub fn compile_instantid_component(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    candle_gen::weight_plan::compile_candle_component_source(
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use candle_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanBackend,
        WeightPlanCompileTarget,
    };
    use candle_gen::gen_core::weightsmeta::{Dtype, SafetensorsTensorHeader};

    #[test]
    fn instantid_route_carries_valid_weight_plan_and_accepts_single_file_and_pth() {
        let reg = crate::provider_registry().unwrap();
        for route in reg.route_records() {
            let plan = route.structure.weight_plan.plan.as_ref().unwrap();
            plan.validate_definition().unwrap();
            candle_gen::gen_core::verify_route_conformance(route).unwrap();
        }
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "ip_adapter",
            SourceDialect::SingleFile,
            vec![SafetensorsTensorHeader {
                name: "image_proj.proj.weight".into(),
                dtype: Dtype::F16,
                shape: vec![64, 64],
                data_bytes: 64 * 64 * 2,
            }],
        ));
        let compiled = compile_weight_plan(
            &ip_adapter_load_plan(),
            &inv,
            &CheckpointCodecRegistry::weight_plan_default(),
            WeightPlanCompileTarget::new(WeightPlanBackend::Candle, Some(Quant::Q4)),
        )
        .unwrap();
        assert_eq!(
            compiled.receipt.components[0]
                .tier_floor_exception
                .as_deref(),
            Some("instantid-ip-adapter-dense-floor")
        );
        // .bin (Pth) is accepted in the declarative plan.
        assert!(instantid_ip_adapter_component_plan()
            .accepted_dialects
            .contains(&SourceDialect::Pth));
    }
}
