//! Candle checkpoint declarative [`WeightPlan`] compilation, [`SourceView`] translation, and
//! 10-stage lifecycle execution (`SW-6992`, `WGT-1`, `WGT-2`, `M1`).

use std::collections::BTreeMap;
use std::path::Path;

use gen_core::checkpoint_codec::CheckpointCodecRegistry;
use gen_core::load_activity::LoadActivityContext;
use gen_core::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use gen_core::weight_plan::{
    compile_weight_plan, CompiledComponentPlan, CompiledWeightPlan, ComponentHeaderInventory,
    HeaderInventory, LayoutTransform, WeightLifecycleDriver, WeightLifecycleError,
    WeightLifecycleHooks, WeightLifecycleStage, WeightPlan, WeightPlanBackend,
    WeightPlanCompileTarget, WeightPlanError, WeightPlanReceipt,
};

use crate::SourceView;

/// Compile a declarative [`WeightPlan`] for one Candle component purely from file headers
/// (Stages 1–3: `Stage -> PinSeal -> Plan`) before any tensor is mmap'd or moved to GPU.
pub fn compile_candle_component_source(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> gen_core::Result<CompiledWeightPlan> {
    let activity = LoadActivityContext::capture();
    let activity_path = match source {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.as_path(),
    };
    let mut driver =
        WeightLifecycleDriver::new(component_id, activity_path, cancel, activity, hooks);

    let staged = driver
        .run_stage(
            WeightLifecycleStage::Stage,
            Some("stage_lexical_source"),
            || match source {
                WeightsSource::Dir(p) if !p.is_dir() => Err(gen_core::Error::Msg(format!(
                    "component '{component_id}': expected directory at {}",
                    p.display()
                ))),
                WeightsSource::File(p) if !p.is_file() => Err(gen_core::Error::Msg(format!(
                    "component '{component_id}': expected file at {}",
                    p.display()
                ))),
                _ => Ok(source.clone()),
            },
        )
        .map_err(map_lifecycle_error)?;

    let comp_inv = driver
        .run_stage(
            WeightLifecycleStage::PinSeal,
            Some("pin_and_inspect_headers"),
            || {
                match &staged {
                    WeightsSource::Dir(dir) => ComponentHeaderInventory::inspect_safetensors_dir(
                        component_id,
                        dir,
                        prepared_pins,
                        false,
                    ),
                    WeightsSource::File(file) => ComponentHeaderInventory::inspect_single_file(
                        component_id,
                        file,
                        prepared_pins,
                        false,
                    ),
                }
                .map_err(gen_core::Error::from)
            },
        )
        .map_err(map_lifecycle_error)?;

    let inventory = HeaderInventory::new().with_component(comp_inv);
    let registry = CheckpointCodecRegistry::weight_plan_default();
    let target =
        WeightPlanCompileTarget::new(WeightPlanBackend::Candle, selected_tier).with_cancel(cancel);

    driver
        .run_stage(
            WeightLifecycleStage::Plan,
            Some("compile_weight_plan"),
            || {
                compile_weight_plan(plan, &inventory, &registry, target)
                    .map_err(gen_core::Error::from)
            },
        )
        .map_err(map_lifecycle_error)
}

/// Complete 10-stage Candle checkpoint lifecycle driver (`Stage -> PinSeal -> Plan -> Decode ->
/// Layout -> Quantize -> Residency -> Bind -> Adapters -> Receipt`).
#[allow(clippy::too_many_arguments)]
pub fn execute_candle_checkpoint_lifecycle<T, D, L, Q, R, B, A>(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan) -> gen_core::Result<D>,
    layout: impl FnOnce(&CompiledWeightPlan, D) -> gen_core::Result<L>,
    quantize: impl FnOnce(&CompiledWeightPlan, L) -> gen_core::Result<Q>,
    residency: impl FnOnce(&CompiledWeightPlan, Q) -> gen_core::Result<R>,
    bind: impl FnOnce(&CompiledWeightPlan, R) -> gen_core::Result<B>,
    adapters: impl FnOnce(&CompiledWeightPlan, B) -> gen_core::Result<A>,
    finalize: impl FnOnce(A, WeightPlanReceipt) -> gen_core::Result<T>,
) -> gen_core::Result<T> {
    let activity = LoadActivityContext::capture();
    let activity_path = match source {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.as_path(),
    };
    let mut driver =
        WeightLifecycleDriver::new(component_id, activity_path, cancel, activity, hooks);

    let staged = driver
        .run_stage(
            WeightLifecycleStage::Stage,
            Some("stage_lexical_source"),
            || match source {
                WeightsSource::Dir(p) if !p.is_dir() => Err(gen_core::Error::Msg(format!(
                    "component '{component_id}': expected directory at {}",
                    p.display()
                ))),
                WeightsSource::File(p) if !p.is_file() => Err(gen_core::Error::Msg(format!(
                    "component '{component_id}': expected file at {}",
                    p.display()
                ))),
                _ => Ok(source.clone()),
            },
        )
        .map_err(map_lifecycle_error)?;

    let comp_inv = driver
        .run_stage(
            WeightLifecycleStage::PinSeal,
            Some("pin_and_inspect_headers"),
            || {
                match &staged {
                    WeightsSource::Dir(dir) => ComponentHeaderInventory::inspect_safetensors_dir(
                        component_id,
                        dir,
                        prepared_pins,
                        false,
                    ),
                    WeightsSource::File(file) => ComponentHeaderInventory::inspect_single_file(
                        component_id,
                        file,
                        prepared_pins,
                        false,
                    ),
                }
                .map_err(gen_core::Error::from)
            },
        )
        .map_err(map_lifecycle_error)?;

    let compiled = driver
        .run_stage(
            WeightLifecycleStage::Plan,
            Some("compile_weight_plan"),
            || {
                let inventory = HeaderInventory::new().with_component(comp_inv);
                let registry = CheckpointCodecRegistry::weight_plan_default();
                let target = WeightPlanCompileTarget::new(WeightPlanBackend::Candle, selected_tier)
                    .with_cancel(cancel);
                compile_weight_plan(plan, &inventory, &registry, target)
                    .map_err(gen_core::Error::from)
            },
        )
        .map_err(map_lifecycle_error)?;

    let decoded = driver
        .run_stage(WeightLifecycleStage::Decode, None, || decode(&compiled))
        .map_err(map_lifecycle_error)?;
    let laid_out = driver
        .run_stage(WeightLifecycleStage::Layout, None, || {
            layout(&compiled, decoded)
        })
        .map_err(map_lifecycle_error)?;
    let quantized = driver
        .run_stage(WeightLifecycleStage::Quantize, None, || {
            quantize(&compiled, laid_out)
        })
        .map_err(map_lifecycle_error)?;
    let placed = driver
        .run_stage(WeightLifecycleStage::Residency, None, || {
            residency(&compiled, quantized)
        })
        .map_err(map_lifecycle_error)?;
    let bound = driver
        .run_stage(WeightLifecycleStage::Bind, None, || bind(&compiled, placed))
        .map_err(map_lifecycle_error)?;
    let adapted = driver
        .run_stage(WeightLifecycleStage::Adapters, None, || {
            adapters(&compiled, bound)
        })
        .map_err(map_lifecycle_error)?;
    driver
        .run_stage(
            WeightLifecycleStage::Receipt,
            Some(&compiled.receipt.plan_digest_sha256),
            || finalize(adapted, compiled.receipt.clone()),
        )
        .map_err(map_lifecycle_error)
}

/// Project a compiled [`CompiledComponentPlan`] onto [`candle_checkpoint::SourceView`] entries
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

/// Convenience wrapper for compiling a single Candle component directory header-only.
pub fn compile_candle_dir(
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    selected_tier: Option<Quant>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> gen_core::Result<CompiledWeightPlan> {
    compile_candle_component_source(
        plan,
        component_id,
        &WeightsSource::Dir(dir.to_path_buf()),
        selected_tier,
        None,
        cancel,
        hooks,
    )
}

fn map_lifecycle_error(err: WeightLifecycleError<gen_core::Error>) -> gen_core::Error {
    match err {
        WeightLifecycleError::Canceled { .. } => gen_core::Error::Canceled,
        WeightLifecycleError::StageFailed { source, .. } => source,
        WeightLifecycleError::OutOfOrder { .. } => gen_core::Error::Msg(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::weight_plan::{
        BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypePolicy, KeyExpectation,
        KeyRule, KeyRules, QuantPredicate, RecordingLifecycleHooks, RowSplitOutput, SourceDialect,
        WeightExpectation,
    };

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
        let compiled = compile_candle_component_source(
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
        let err = compile_candle_dir(
            &plan,
            "transformer",
            dir.path(),
            None,
            &cancel,
            &mut hooks_bad,
        )
        .unwrap_err();
        assert!(matches!(err, gen_core::Error::Unsupported(_)));
    }
}
