//! L1 MLX declarative [`WeightPlan`] thin typed wrappers and array layout transforms
//! (`SW-6992`, `WGT-1`, `WGT-2`, `M1`).
//!
//! Delegates the 10-stage weight lifecycle directly to the single backend-parameterized driver in
//! [`gen_core::weight_plan`].

use std::path::Path;

use gen_core::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};
use gen_core::weight_plan::{
    compile_component_source, execute_weight_lifecycle, CompiledWeightPlan, LayoutTransform,
    WeightLifecycleError, WeightLifecycleHooks, WeightPlan, WeightPlanBackend, WeightPlanError,
    WeightPlanReceipt,
};

use crate::{Error, Result};

/// Map a [`WeightPlanError`] into [`crate::Error`], preserving cooperative cancellation and
/// typed refusals.
pub fn map_plan_error(err: WeightPlanError) -> Error {
    Error::from(gen_core::Error::from(err))
}

/// Map a [`WeightLifecycleError<Error>`] into [`crate::Error`].
pub fn map_lifecycle_error(err: WeightLifecycleError<Error>) -> Error {
    match err {
        WeightLifecycleError::Canceled { .. } => Error::Canceled,
        WeightLifecycleError::StageFailed { source, .. } => source,
        WeightLifecycleError::OutOfOrder { .. } => Error::Msg(err.to_string()),
    }
}

/// Header-only MLX compilation for one component source (directory or single file).
///
/// Runs Stages 1–3 (`Stage -> PinSeal -> Plan`) via [`gen_core::weight_plan::compile_component_source`]
/// without allocating any MLX array or moving any GPU payload, failing closed on missing keys,
/// dialect mismatch, unsupported codecs, pin drift, or tier-integrity violations.
pub fn compile_mlx_component_source(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    compile_component_source(
        WeightPlanBackend::Mlx,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
    .map_err(Error::from)
}

/// Complete 10-stage MLX weight lifecycle driver (`Stage -> PinSeal -> Plan -> Decode -> Layout ->
/// Quantize -> Residency -> Bind -> Adapters -> Receipt`) returning the bound component together
/// with its typed [`WeightPlanReceipt`].
#[allow(clippy::too_many_arguments)]
pub fn execute_mlx_weight_lifecycle<T, D, L, Q, R, B, A>(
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
        WeightPlanBackend::Mlx,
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

/// Apply a planned [`LayoutTransform`] to an MLX [`mlx_rs::Array`] during Stage 5 (`Layout`).
pub fn apply_mlx_layout_transform(
    array: &mlx_rs::Array,
    transform: LayoutTransform,
) -> Result<mlx_rs::Array> {
    match transform {
        LayoutTransform::Identity => Ok(array.clone()),
        LayoutTransform::OihwToOhwi => Ok(array.transpose_axes(&[0, 2, 3, 1])?),
        LayoutTransform::OhwiToOihw => Ok(array.transpose_axes(&[0, 3, 1, 2])?),
        LayoutTransform::OidhwToOdhwi => Ok(array.transpose_axes(&[0, 2, 3, 4, 1])?),
        LayoutTransform::ReshapeMatrixFromConv1x1 => {
            let shape = array.shape();
            match shape {
                [o, i, 1, 1] | [o, i] => Ok(array.reshape(&[*o, *i])?),
                other => Err(Error::Msg(format!(
                    "reshape_matrix_from_conv1x1 expected [O, I, 1, 1] or [O, I], got {other:?}"
                ))),
            }
        }
        LayoutTransform::Transpose2d => Ok(array.transpose_axes(&[1, 0])?),
        LayoutTransform::HalfSwapLeadingAxis => {
            let rows = *array
                .shape()
                .first()
                .ok_or_else(|| Error::Msg("half_swap_leading_axis requires rank >= 1".into()))?;
            if rows % 2 != 0 {
                return Err(Error::Msg(format!(
                    "half_swap_leading_axis requires even leading axis, got {rows}"
                )));
            }
            let half = rows / 2;
            let first = crate::slice_axis(array, 0, 0, half)?;
            let second = crate::slice_axis(array, 0, half, half)?;
            Ok(mlx_rs::ops::concatenate_axis(&[&second, &first], 0)?)
        }
    }
}

/// Convenience helper: compile a single component directory on MLX without prepared pins.
pub fn compile_mlx_dir(
    plan: &WeightPlan,
    component_id: &str,
    dir: &Path,
    selected_tier: Option<Quant>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    compile_mlx_component_source(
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
        BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyExpectation, KeyMatcher,
        KeyRules, LayoutRule, QuantPredicate, RecordingLifecycleHooks, SourceDialect,
        WeightExpectation, WeightLifecycleStage,
    };

    fn write_fixture(path: &Path, tensors: &[(&str, &str, Vec<usize>, usize)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in tensors {
            let end = offset + byte_len;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.resize(out.len() + offset, 0);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn mlx_driver_compiles_headers_records_receipt_and_refuses_missing_key_before_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        write_fixture(
            &shard,
            &[(
                "conv_in.weight",
                "BF16",
                vec![8, 4, 3, 3],
                8 * 4 * 3 * 3 * 2,
            )],
        );

        let plan = WeightPlan::new(
            "mlx_driver_test",
            vec![ComponentPlan {
                component_id: "vae".into(),
                required: true,
                subdir: Some("vae".into()),
                accepted_dialects: vec![SourceDialect::Diffusers],
                key_rules: KeyRules::identity("vae-mlx-v1"),
                layout_rules: vec![LayoutRule {
                    rule_id: "conv2d-ohwi".into(),
                    backend: Some(WeightPlanBackend::Mlx),
                    dialect: None,
                    key_matcher: KeyMatcher::suffix(".weight"),
                    rank: Some(4),
                    transform: LayoutTransform::OihwToOhwi,
                }],
                dtype_policy: DtypePolicy::default(),
                quant_predicate: QuantPredicate::disabled(),
                tier: ComponentTier::follow_selected(),
                block_layout: BlockLayout::Monolithic,
                expectations: WeightExpectation {
                    required_keys: vec![KeyExpectation::required("conv_in.weight").with_rank(4)],
                    ..Default::default()
                },
            }],
        );

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let receipt = execute_mlx_weight_lifecycle(
            &plan,
            "vae",
            &WeightsSource::Dir(dir.path().to_path_buf()),
            None,
            None,
            &cancel,
            &mut hooks,
            |compiled| {
                assert_eq!(
                    compiled.component("vae").unwrap().tensors[0].layout_transform,
                    LayoutTransform::OihwToOhwi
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
        assert_eq!(receipt.backend, WeightPlanBackend::Mlx);
        assert_eq!(receipt.components[0].layout_transforms_applied, 1);

        // Missing required key refuses at Plan stage before Decode ever runs.
        let bad_dir = tempfile::tempdir().unwrap();
        write_fixture(
            &bad_dir.path().join("model.safetensors"),
            &[("other.weight", "BF16", vec![4, 4], 32)],
        );
        let mut decode_called = false;
        let mut hooks_bad = RecordingLifecycleHooks::new();
        let err = execute_mlx_weight_lifecycle(
            &plan,
            "vae",
            &WeightsSource::Dir(bad_dir.path().to_path_buf()),
            None,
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
        assert!(!decode_called, "Decode must never run after Plan refusal");
        assert!(err.to_string().contains("conv_in.weight"));
        assert_eq!(
            hooks_bad.entered_stages(),
            vec![
                WeightLifecycleStage::Stage,
                WeightLifecycleStage::PinSeal,
                WeightLifecycleStage::Plan,
            ]
        );
    }
}
