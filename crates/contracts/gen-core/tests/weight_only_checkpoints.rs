//! Synthetic tensors reproducing the pinned publisher's wire layouts. No model or accelerator.
use gen_core::checkpoint_codec::{
    plan_weight_only_projections, LogicalWeightPlan, Nf4SourceDtype, TensorCodecSpec,
    WeightOnlyDialect,
};
use gen_core::weightsmeta::{
    read_safetensors_tensor_payloads, safetensors_path_tensor_headers, SafetensorsTensorHeader,
};
use std::collections::BTreeMap;
use std::path::Path;

fn fixture(
    file: &str,
    dialect: WeightOnlyDialect,
    change: impl FnOnce(&mut BTreeMap<String, SafetensorsTensorHeader>, &mut BTreeMap<String, Vec<u8>>),
) -> gen_core::Result<LogicalWeightPlan> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/weight_only")
        .join(file);
    let mut headers = safetensors_path_tensor_headers(&path)?
        .into_iter()
        .map(|h| (h.name.clone(), h))
        .collect();
    let mut payloads = read_safetensors_tensor_payloads(
        &path,
        |h| h.name.contains(".quant_state.") || h.name.ends_with(".quant_map"),
        4096,
    )?;
    change(&mut headers, &mut payloads);
    plan_weight_only_projections(
        dialect,
        &gen_core::checkpoint_codec::CheckpointCodecRegistry::new(
            gen_core::checkpoint_codec::CANDLE_CHECKPOINT_CODECS
                .iter()
                .copied(),
        )
        .unwrap(),
        &headers,
        |k| !k.starts_with("publisher."),
        |name| {
            payloads
                .remove(name)
                .ok_or_else(|| gen_core::Error::Msg(format!("missing {name}")))
        },
    )
}

#[test]
fn explicit_fp8_plan_keeps_row_scales_and_dense_islands() {
    let plan = fixture(
        "fp8-rowwise.safetensors",
        WeightOnlyDialect::RowScaledE4m3,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(plan.tensors.len(), 1);
    assert_eq!(plan.tensors[0].shape, [3, 8]);
    assert_eq!(plan.tensors[0].codec_id, "fp8-e4m3-rowwise-w8a16-v1");
    assert_eq!(plan.companions[0].resident_bytes, 12);
    assert_eq!(plan.source_bytes, 36);
    assert!(fixture(
        "fp8-rowwise.safetensors",
        WeightOnlyDialect::BitsAndBytesNf4,
        |_, _| {}
    )
    .is_err());
    assert!(fixture(
        "fp8-rowwise.safetensors",
        WeightOnlyDialect::RowScaledE4m3,
        |h, _| {
            h.remove("adaln_proj.weight_scale");
        }
    )
    .is_err());
    assert!(fixture(
        "fp8-rowwise.safetensors",
        WeightOnlyDialect::RowScaledE4m3,
        |h, _| {
            let mut desc = h["publisher.comfy_quant"].clone();
            desc.name = "adaln_proj.comfy_quant".into();
            h.insert(desc.name.clone(), desc);
        }
    )
    .is_err());
}
#[test]
fn nf4_geometry_and_bytes_come_from_the_four_validated_tensors() {
    let plan = fixture(
        "nf4-block64.safetensors",
        WeightOnlyDialect::BitsAndBytesNf4,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(plan.tensors[0].shape, [3, 128]);
    assert!(matches!(
        plan.tensors[0].codec,
        TensorCodecSpec::WeightOnly {
            nf4_source: Some(Nf4SourceDtype::Bf16),
            ..
        }
    ));
    assert_eq!(plan.tensors[0].residency.resident_bytes, 192);
    assert_eq!(
        plan.companions
            .iter()
            .map(|c| c.resident_bytes)
            .sum::<u64>(),
        24 + 64
    );
    assert_eq!(plan.source_bytes, 358);
    for suffix in [".absmax", ".quant_map", ".quant_state.bitsandbytes__nf4"] {
        assert!(fixture(
            "nf4-block64.safetensors",
            WeightOnlyDialect::BitsAndBytesNf4,
            |h, _| {
                h.remove(&format!("adaln_proj.weight{suffix}"));
            }
        )
        .is_err());
    }
    assert!(fixture(
        "nf4-block64.safetensors",
        WeightOnlyDialect::BitsAndBytesNf4,
        |_, p| {
            p.get_mut("adaln_proj.weight.quant_map").unwrap()[0] ^= 1;
        }
    )
    .is_err());
    assert!(fixture(
        "nf4-block64.safetensors",
        WeightOnlyDialect::RowScaledE4m3,
        |_, _| {}
    )
    .is_err());
}

#[test]
fn component_lifecycle_prices_logical_nf4_shape_and_retains_the_table() {
    use gen_core::weight_plan::*;
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/weight_only/nf4-block64.safetensors");
    let component = ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: None,
        accepted_dialects: vec![SourceDialect::SingleFile],
        key_rules: KeyRules::identity("test"),
        layout_rules: vec![],
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("adaln_proj.weight").with_shape(vec![3, 128])
            ],
            ..Default::default()
        },
    };
    let mut plan = WeightPlan::new("test", vec![component]);
    plan.weight_only_components
        .insert("transformer".into(), WeightOnlyDialect::BitsAndBytesNf4);
    let inventory = ComponentHeaderInventory::inspect_safetensors_paths(
        "transformer",
        SourceDialect::SingleFile,
        &[file],
        None,
        false,
    )
    .unwrap();
    let compiled = compile_weight_plan(
        &plan,
        &HeaderInventory::new().with_component(inventory),
        &gen_core::checkpoint_codec::CheckpointCodecRegistry::weight_plan_default(),
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, None),
    )
    .unwrap();
    let tensor = &compiled.components[0].tensors[0];
    assert_eq!(tensor.codec_id, "bitsandbytes-nf4-block64-v1");
    assert_eq!(tensor.logical_shape, [3, 128]);
    assert_eq!(tensor.source_bytes, 358);
    assert_eq!(tensor.planned_resident_bytes, 280);
}
