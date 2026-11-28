//! Candle checkpoint [`CompiledComponentPlan`] → [`SourceView`] translation (`SW-6992`, `WGT-1`).
//!
//! The 10-stage weight lifecycle driver itself lives once in
//! [`gen_core::weight_plan::execute_weight_lifecycle`] (with Candle wrappers in
//! `candle_layers::weight_plan`); this module provides the Candle-checkpoint-specific
//! [`SourceView`] projection used by [`crate::remapped_var_builder`].

use std::collections::BTreeMap;

use gen_core::weight_plan::{CompiledComponentPlan, LayoutTransform, WeightPlanError};

use crate::SourceView;

/// Project a compiled [`CompiledComponentPlan`] onto [`crate::SourceView`] entries
/// keyed by physical safetensors tensor name, ready for [`crate::remapped_var_builder`].
pub fn compiled_component_to_source_views(
    component: &CompiledComponentPlan,
) -> Result<BTreeMap<String, Vec<SourceView>>, WeightPlanError> {
    let mut views: BTreeMap<String, Vec<SourceView>> = BTreeMap::new();
    for t in &component.tensors {
        let view = if let Some(slice) = &t.row_slice {
            SourceView::Rows {
                name: t.logical_key.clone(),
                first: slice.row_start,
                rows: slice.row_len,
            }
        } else if t.layout_transform == LayoutTransform::ReshapeMatrixFromConv1x1 {
            if t.logical_shape.len() != 2 {
                return Err(WeightPlanError::LayoutTransformFailed {
                    component_id: component.component_id.clone(),
                    logical_key: t.logical_key.clone(),
                    transform: t.layout_transform.as_str().to_owned(),
                    detail: format!(
                        "expected rank-2 logical shape after ReshapeMatrixFromConv1x1, got {:?}",
                        t.logical_shape
                    ),
                });
            }
            SourceView::Matrix {
                name: t.logical_key.clone(),
                rows: t.logical_shape[0],
                cols: t.logical_shape[1],
            }
        } else {
            SourceView::Whole(t.logical_key.clone())
        };
        views.entry(t.physical_key.clone()).or_default().push(view);
    }
    Ok(views)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use gen_core::runtime::{CancelFlag, WeightsSource};
    use gen_core::weight_plan::{
        compile_component_source, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules,
        DtypePolicy, KeyExpectation, KeyRule, KeyRules, QuantPredicate, RecordingLifecycleHooks,
        RowSplitOutput, SourceDialect, WeightExpectation, WeightLifecycleStage, WeightPlan,
        WeightPlanBackend,
    };

    use super::*;

    fn write_fixture(path: &Path, tensors: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)]) {
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .map(|(name, dtype, shape, data)| {
                (
                    (*name).to_owned(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
                )
            })
            .collect();
        safetensors::tensor::serialize_to_file(views, None, path).unwrap();
    }

    #[test]
    fn candle_checkpoint_driver_compiles_fused_qkv_into_source_views_and_refuses_dialect_mismatch()
    {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("dit.safetensors");
        write_fixture(
            &file,
            &[(
                "layers.0.attention.qkv.weight",
                safetensors::Dtype::BF16,
                vec![12, 4],
                vec![0u8; 12 * 4 * 2],
            )],
        );

        let plan = WeightPlan::new(
            "candle_ckpt_test",
            vec![ComponentPlan {
                component_id: "transformer".into(),
                required: true,
                subdir: None,
                accepted_dialects: vec![SourceDialect::SingleFile],
                key_rules: KeyRules {
                    mapping_id: "candle-qkv-v1".into(),
                    dialect_rules: vec![DialectKeyRules {
                        dialect: Some(SourceDialect::SingleFile),
                        rules: vec![KeyRule::SplitRows {
                            suffix: ".attention.qkv.weight".into(),
                            outputs: vec![
                                RowSplitOutput {
                                    output_suffix: ".attention.to_q.weight".into(),
                                    row_start: 0,
                                    row_len: 4,
                                    half_swap: false,
                                },
                                RowSplitOutput {
                                    output_suffix: ".attention.to_k.weight".into(),
                                    row_start: 4,
                                    row_len: 4,
                                    half_swap: false,
                                },
                                RowSplitOutput {
                                    output_suffix: ".attention.to_v.weight".into(),
                                    row_start: 8,
                                    row_len: 4,
                                    half_swap: false,
                                },
                            ],
                        }],
                        fused_component_prefixes: Vec::new(),
                        ignore_other_fused_components: false,
                    }],
                },
                layout_rules: Vec::new(),
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation {
                    required_keys: vec![
                        KeyExpectation::required("layers.0.attention.to_q.weight"),
                        KeyExpectation::required("layers.0.attention.to_k.weight"),
                        KeyExpectation::required("layers.0.attention.to_v.weight"),
                    ],
                    ..Default::default()
                },
            }],
        );

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let compiled = compile_component_source(
            WeightPlanBackend::Candle,
            &plan,
            "transformer",
            &WeightsSource::File(file),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap();
        assert_eq!(
            hooks.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );
        let views =
            compiled_component_to_source_views(compiled.component("transformer").unwrap()).unwrap();
        assert_eq!(views["layers.0.attention.qkv.weight"].len(), 3);

        // Passing a directory (Diffusers dialect) against a SingleFile-only plan refuses closed.
        let mut hooks_bad = RecordingLifecycleHooks::new();
        let err = compile_component_source(
            WeightPlanBackend::Candle,
            &plan,
            "transformer",
            &WeightsSource::Dir(dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut hooks_bad,
        )
        .unwrap_err();
        assert!(matches!(err, gen_core::Error::Unsupported(_)));
    }
}
