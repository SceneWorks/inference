//! L1 Candle declarative [`WeightPlan`] thin typed wrappers and tensor layout transforms
//! (`SW-6992`, `WGT-1`, `WGT-2`, `M1`).
//!
//! Delegates the 10-stage weight lifecycle directly to the single backend-parameterized driver in
//! [`gen_core::weight_plan`].

use std::path::{Path, PathBuf};

use candle_core::Tensor;
use gen_core::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use gen_core::weight_plan::{
    compile_component_source, execute_weight_lifecycle, execute_weight_lifecycle_for_paths,
    execute_weight_lifecycle_tracked, CompiledWeightPlan, LayoutTransform, WeightLifecycleHooks,
    WeightPlan, WeightPlanBackend, WeightPlanReceipt,
};
pub use gen_core::weight_plan::{
    BatchCancelGuard, CancellableSlot, LoadProgressTracker, SlotSwapGuard,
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
    compile_component_source(
        WeightPlanBackend::Candle,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
    .map_err(CandleError::from)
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
    execute_weight_lifecycle(
        WeightPlanBackend::Candle,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        decode,
        layout,
        quantize,
        residency,
        bind,
        adapters,
        finalize,
    )
}

/// Complete 10-stage Candle weight lifecycle driver over an explicit list of resolved
/// `.safetensors` files in `dir`, never globbing co-located duplicate/fp16/sidecar `.safetensors`.
#[allow(clippy::too_many_arguments)]
pub fn execute_candle_weight_lifecycle_for_paths<T, D, L, Q, R, B, A>(
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    paths: &[PathBuf],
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
    execute_weight_lifecycle_for_paths(
        WeightPlanBackend::Candle,
        plan,
        component_id,
        dir,
        paths,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        decode,
        layout,
        quantize,
        residency,
        bind,
        adapters,
        finalize,
    )
}

/// Complete tracked 10-stage Candle weight lifecycle driver (`WGT-2`, `WGT-5`): hands each
/// post-plan stage its [`LoadProgressTracker`] so decode/layout/quantize loops report exact
/// monotonic byte progress and poll [`CancelFlag`] cooperatively at batch/tensor boundaries.
#[allow(clippy::too_many_arguments)]
pub fn execute_candle_weight_lifecycle_tracked<T, D, L, Q, R, B, A>(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan, &LoadProgressTracker) -> Result<D>,
    layout: impl FnOnce(&CompiledWeightPlan, D, &LoadProgressTracker) -> Result<L>,
    quantize: impl FnOnce(&CompiledWeightPlan, L, &LoadProgressTracker) -> Result<Q>,
    residency: impl FnOnce(&CompiledWeightPlan, Q, &LoadProgressTracker) -> Result<R>,
    bind: impl FnOnce(&CompiledWeightPlan, R, &LoadProgressTracker) -> Result<B>,
    adapters: impl FnOnce(&CompiledWeightPlan, B, &LoadProgressTracker) -> Result<A>,
    finalize: impl FnOnce(A, WeightPlanReceipt, &LoadProgressTracker) -> Result<T>,
) -> Result<T> {
    execute_weight_lifecycle_tracked(
        WeightPlanBackend::Candle,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
        decode,
        layout,
        quantize,
        residency,
        bind,
        adapters,
        finalize,
    )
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
        WeightLifecycleStage,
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

        // Missing required key MUST refuse at Stage 3 (Plan) before Decode ever runs.
        let bad_dir = tempfile::tempdir().unwrap();
        write_fixture(
            &bad_dir.path().join("model.safetensors"),
            &[(
                "layers.0.other.weight",
                safetensors::Dtype::U8,
                vec![64, 2, 20],
                vec![0u8; 64 * 2 * 20],
            )],
        );
        std::fs::write(
            bad_dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();
        let mut decode_called = false;
        let mut hooks_bad = RecordingLifecycleHooks::new();
        let err = execute_candle_weight_lifecycle(
            &plan,
            "transformer",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut hooks_bad,
            |_| {
                decode_called = true;
                Ok(())
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, _| Ok(()),
            |_, receipt| Ok(receipt),
        )
        .unwrap_err();
        assert!(
            !decode_called,
            "Decode must never run after Plan stage refusal"
        );
        assert!(
            err.to_string().contains("layers.0.proj.weight"),
            "unexpected error: {err}"
        );
        assert_eq!(
            hooks_bad.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );
    }

    #[test]
    fn candle_tracked_lifecycle_reports_truthful_progress_and_recovers_after_mid_decode_cancel() {
        use std::sync::{Arc, Mutex};
        let dir = tempfile::tempdir().unwrap();
        let bytes_per_tensor = 64 * 2 * 20;
        write_fixture(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "layers.0.proj.weight",
                    safetensors::Dtype::U8,
                    vec![64, 2, 20],
                    vec![0u8; bytes_per_tensor],
                ),
                (
                    "layers.1.proj.weight",
                    safetensors::Dtype::U8,
                    vec![64, 2, 20],
                    vec![0u8; bytes_per_tensor],
                ),
            ],
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"quantization":{"bits":4,"storage":"ggml"}}"#,
        )
        .unwrap();

        let plan = WeightPlan::new(
            "candle_tracked_cancel_test",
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
                    required_keys: vec![
                        KeyExpectation::required("layers.0.proj.weight"),
                        KeyExpectation::required("layers.1.proj.weight"),
                    ],
                    ..Default::default()
                },
            }],
        );

        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let _observer =
            gen_core::LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));

        // First request cancels mid-Decode after tensor 0; partial state cleanup runs and activity clears.
        let cancel = CancelFlag::new();
        let cleaned = std::cell::Cell::new(false);
        let mut hooks_cancel = RecordingLifecycleHooks::new();
        let err = execute_candle_weight_lifecycle_tracked(
            &plan,
            "transformer",
            &WeightsSource::Dir(dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &cancel,
            &mut hooks_cancel,
            |compiled, tracker| {
                let mut guard = BatchCancelGuard::with_tracker(&cancel, tracker)
                    .with_cleanup(|| cleaned.set(true));
                for (idx, tensor) in compiled
                    .component("transformer")
                    .unwrap()
                    .tensors
                    .iter()
                    .enumerate()
                {
                    if idx == 1 {
                        cancel.cancel();
                    }
                    guard.checkpoint_batch_or(tensor.source_bytes, || CandleError::Canceled)?;
                }
                guard.commit();
                Ok(())
            },
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |(), receipt, _| Ok(receipt),
        )
        .unwrap_err();
        assert!(
            matches!(err, CandleError::Canceled),
            "expected CandleError::Canceled, got {err}"
        );
        assert!(cleaned.get(), "partial decode cleanup must run on cancel");
        assert_eq!(events.lock().unwrap().last(), Some(&None));

        // Second request with a fresh CancelFlag completes cleanly with monotonic progress.
        let fresh = CancelFlag::new();
        let mut hooks_ok = RecordingLifecycleHooks::new();
        let receipt = execute_candle_weight_lifecycle_tracked(
            &plan,
            "transformer",
            &WeightsSource::Dir(dir.path().to_path_buf()),
            Some(Quant::Q4),
            None,
            &fresh,
            &mut hooks_ok,
            |compiled, tracker| {
                let mut guard = BatchCancelGuard::with_tracker(&fresh, tracker);
                for tensor in &compiled.component("transformer").unwrap().tensors {
                    guard.checkpoint_batch_or(tensor.source_bytes, || CandleError::Canceled)?;
                }
                guard.commit();
                Ok(())
            },
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |_, (), _| Ok(()),
            |(), receipt, _| Ok(receipt),
        )
        .unwrap();
        assert_eq!(
            hooks_ok.entered_stages(),
            WeightLifecycleStage::ALL.to_vec()
        );
        assert_eq!(receipt.total_source_bytes, (bytes_per_tensor * 2) as u64);
        assert_eq!(events.lock().unwrap().last(), Some(&None));
    }
}
