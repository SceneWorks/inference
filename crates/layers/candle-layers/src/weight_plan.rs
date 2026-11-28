//! L1 Candle declarative [`WeightPlan`] driver and tensor layout transforms (`SW-6992`, `WGT-1`,
//! `WGT-2`, `M1`).

use std::path::Path;

use candle_core::Tensor;
use gen_core::checkpoint_codec::CheckpointCodecRegistry;
use gen_core::load_activity::LoadActivityContext;
use gen_core::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use gen_core::weight_plan::{
    compile_weight_plan, CompiledWeightPlan, ComponentHeaderInventory, HeaderInventory,
    LayoutTransform, WeightLifecycleDriver, WeightLifecycleError, WeightLifecycleHooks,
    WeightLifecycleStage, WeightPlan, WeightPlanBackend, WeightPlanCompileTarget,
    WeightPlanReceipt,
};

use crate::{CandleError, Result};

/// Apply a planned [`LayoutTransform`] to a Candle [`Tensor`] during Stage 5 (`Layout`).
pub fn apply_candle_layout_transform(
    tensor: &Tensor,
    transform: LayoutTransform,
) -> Result<Tensor> {
    match transform {
        LayoutTransform::Identity => Ok(tensor.clone()),
        LayoutTransform::OihwToOhwi => Ok(tensor.permute((0, 2, 3, 1))?.contiguous()?),
        LayoutTransform::OhwiToOihw => Ok(tensor.permute((0, 3, 1, 2))?.contiguous()?),
        LayoutTransform::OidhwToOdhwi => Ok(tensor.permute((0, 2, 3, 4, 1))?.contiguous()?),
        LayoutTransform::ReshapeMatrixFromConv1x1 => match tensor.dims() {
            [o, i, 1, 1] | [o, i] => Ok(tensor.reshape((*o, *i))?),
            other => Err(CandleError::Msg(format!(
                "reshape_matrix_from_conv1x1 expected [O, I, 1, 1] or [O, I], got {other:?}"
            ))),
        },
        LayoutTransform::Transpose2d => Ok(tensor.transpose(0, 1)?.contiguous()?),
        LayoutTransform::HalfSwapLeadingAxis => {
            let rows = *tensor.dims().first().ok_or_else(|| {
                CandleError::Msg("half_swap_leading_axis requires rank >= 1".into())
            })?;
            if !rows.is_multiple_of(2) {
                return Err(CandleError::Msg(format!(
                    "half_swap_leading_axis requires even leading axis, got {rows}"
                )));
            }
            let half = rows / 2;
            let first = tensor.narrow(0, 0, half)?;
            let second = tensor.narrow(0, half, half)?;
            Ok(Tensor::cat(&[&second, &first], 0)?)
        }
    }
}

fn map_lifecycle_error(err: WeightLifecycleError<CandleError>) -> CandleError {
    match err {
        WeightLifecycleError::Canceled { .. } => CandleError::Canceled,
        WeightLifecycleError::StageFailed { source, .. } => source,
        WeightLifecycleError::OutOfOrder { .. } => CandleError::Msg(err.to_string()),
    }
}

/// Compile a declarative [`WeightPlan`] for one Candle component purely from file headers
/// (Stages 1–3: `Stage -> PinSeal -> Plan`) before any tensor payload is moved to GPU.
pub fn compile_candle_component_source(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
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
                WeightsSource::Dir(p) if !p.is_dir() => Err(CandleError::Msg(format!(
                    "component '{component_id}': expected directory at {}",
                    p.display()
                ))),
                WeightsSource::File(p) if !p.is_file() => Err(CandleError::Msg(format!(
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
                .map_err(|err| CandleError::from(gen_core::Error::from(err)))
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
                    .map_err(|err| CandleError::from(gen_core::Error::from(err)))
            },
        )
        .map_err(map_lifecycle_error)
}

/// Complete 10-stage Candle weight lifecycle driver (`Stage -> PinSeal -> Plan -> Decode -> Layout
/// -> Quantize -> Residency -> Bind -> Adapters -> Receipt`).
#[allow(clippy::too_many_arguments)]
pub fn execute_candle_weight_lifecycle<T, D, L, Q, R, B, A>(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan) -> Result<D>,
    layout: impl FnOnce(&CompiledWeightPlan, D) -> Result<L>,
    quantize: impl FnOnce(&CompiledWeightPlan, L) -> Result<Q>,
    residency: impl FnOnce(&CompiledWeightPlan, Q) -> Result<R>,
    bind: impl FnOnce(&CompiledWeightPlan, R) -> Result<B>,
    adapters: impl FnOnce(&CompiledWeightPlan, B) -> Result<A>,
    finalize: impl FnOnce(A, WeightPlanReceipt) -> Result<T>,
) -> Result<T> {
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
                WeightsSource::Dir(p) if !p.is_dir() => Err(CandleError::Msg(format!(
                    "component '{component_id}': expected directory at {}",
                    p.display()
                ))),
                WeightsSource::File(p) if !p.is_file() => Err(CandleError::Msg(format!(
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
                .map_err(|err| CandleError::from(gen_core::Error::from(err)))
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
                    .map_err(|err| CandleError::from(gen_core::Error::from(err)))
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

/// Convenience wrapper for compiling a single Candle component directory header-only.
pub fn compile_candle_dir(
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    selected_tier: Option<Quant>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::weight_plan::{
        BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyExpectation, KeyRules,
        QuantPredicate, RecordingLifecycleHooks, SourceDialect, WeightExpectation,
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
    fn candle_layers_driver_executes_ten_stages_and_refuses_before_decode() {
        let dir = tempfile::tempdir().unwrap();
        write_fixture(
            &dir.path().join("model.safetensors"),
            &[(
                "layers.0.proj.weight",
                safetensors::Dtype::U8,
                vec![64, 2, 20],
                vec![0u8; 64 * 2 * 20],
            )],
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();

        let plan = WeightPlan::new(
            "candle_layers_test",
            vec![ComponentPlan {
                component_id: "transformer".into(),
                required: true,
                subdir: Some("transformer".into()),
                accepted_dialects: vec![SourceDialect::SplitTier],
                key_rules: KeyRules::identity("dit-candle-v1"),
                layout_rules: Vec::new(),
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation {
                    required_keys: vec![KeyExpectation::required("layers.0.proj.weight")],
                    ..Default::default()
                },
            }],
        );

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let receipt = execute_candle_weight_lifecycle(
            &plan,
            "transformer",
            &WeightsSource::Dir(dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut hooks,
            |compiled| {
                assert_eq!(
                    compiled.component("transformer").unwrap().tensors[0].codec_id,
                    "stored-ggml-q4-1-v1"
                );
                Ok(())
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, receipt| Ok(receipt),
        )
        .unwrap();
        assert_eq!(hooks.entered_stages(), WeightLifecycleStage::ALL.to_vec());
        assert_eq!(receipt.backend, WeightPlanBackend::Candle);
        assert_eq!(
            receipt.components[0].codecs[0].codec_id,
            "stored-ggml-q4-1-v1"
        );
    }
}
