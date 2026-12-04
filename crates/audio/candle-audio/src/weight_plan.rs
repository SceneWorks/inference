//! Shared declarative [`WeightPlan`] and 10-stage [`WeightLifecycleDriver`] helpers for the Candle
//! audio lane (`SW-7018`, `E1`, `WGT-1`, `WGT-2`).
//!
//! Delegates safetensors header-only planning and 10-stage execution directly to
//! [`gen_core::weight_plan`] / [`candle_layers::weight_plan`], and provides a matching 10-stage
//! [`WeightLifecycleDriver`] wrapper for Torch `.pth`/`.pt`/`.bin` checkpoints when a safetensors
//! export is not present beside the archive.

use std::path::{Path, PathBuf};

pub use candle_layers::weight_plan::{
    apply_candle_layout_transform, BatchCancelGuard, CancellableSlot, LoadProgressTracker,
    SlotSwapGuard,
};
pub use gen_core::weight_plan::{
    compile_component_source, execute_weight_lifecycle, execute_weight_lifecycle_for_paths,
    execute_weight_lifecycle_tracked, BlockLayout, CompiledWeightPlan, ComponentPlan,
    ComponentReceipt, ComponentTier, DtypeIsland, DtypePolicy, KeyExpectation, KeyMatcher, KeyRule,
    KeyRules, LayoutRule, LayoutTransform, NoopLifecycleHooks, PlannedDtype, PlannedQuantTier,
    QuantPredicate, RecordingLifecycleHooks, SourceDialect, WeightExpectation,
    WeightLifecycleDriver, WeightLifecycleError, WeightLifecycleHooks, WeightLifecycleStage,
    WeightPlan, WeightPlanBackend, WeightPlanReceipt,
};

use gen_core::load_activity::LoadActivityContext;
use gen_core::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};

use crate::{AudioError, Result};

/// Build a canonical Candle audio [`ComponentPlan`] with standard safetensors/Torch dialects,
/// dense or tier-following quantization policy, and declarative key/layout rules (`SW-7018`).
#[allow(clippy::too_many_arguments)]
pub fn audio_component_plan(
    component_id: impl Into<String>,
    required: bool,
    subdir: Option<&str>,
    mapping_id: impl Into<String>,
    dtype: PlannedDtype,
    tier: ComponentTier,
    block_layout: BlockLayout,
    required_prefixes: &[&str],
) -> ComponentPlan {
    let component_id = component_id.into();
    ComponentPlan {
        component_id,
        required,
        subdir: subdir.map(str::to_owned),
        accepted_dialects: vec![
            SourceDialect::SingleFile,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SplitTier,
        ],
        key_rules: KeyRules::identity(mapping_id),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: dtype,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier,
        block_layout,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: required_prefixes.iter().map(|p| (*p).to_owned()).collect(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

fn single_component_plan(plan: &WeightPlan, component_id: &str) -> Result<WeightPlan> {
    plan.validate_definition()
        .map_err(|e| AudioError::Msg(e.to_string()))?;
    let component = plan.component(component_id).cloned().ok_or_else(|| {
        AudioError::Msg(format!(
            "weight plan '{}' does not declare component '{component_id}'",
            plan.plan_id
        ))
    })?;
    let mut scoped = WeightPlan::new(plan.plan_id.clone(), vec![component]);
    scoped.tier_integrity = plan.tier_integrity.clone();
    Ok(scoped)
}

/// Compile one Candle audio [`ComponentPlan`] purely from safetensors headers (Stages 1–3:
/// `Stage -> PinSeal -> Plan`) before any tensor payload is decoded or moved to GPU.
pub fn compile_audio_component_source(
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> Result<CompiledWeightPlan> {
    let scoped = single_component_plan(plan, component_id)?;
    compile_component_source(
        WeightPlanBackend::Candle,
        &scoped,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
        hooks,
    )
    .map_err(AudioError::from)
}

/// Complete 10-stage Candle audio weight lifecycle driver over a [`WeightsSource`].
#[allow(clippy::too_many_arguments)]
pub fn execute_audio_weight_lifecycle<T, D, L, Q, R, B, A>(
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
    let scoped = single_component_plan(plan, component_id)?;
    execute_weight_lifecycle(
        WeightPlanBackend::Candle,
        &scoped,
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

/// Complete 10-stage Candle audio weight lifecycle driver over an explicit list of resolved
/// `.safetensors` files in `dir`.
#[allow(clippy::too_many_arguments)]
pub fn execute_audio_weight_lifecycle_for_paths<T, D, L, Q, R, B, A>(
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
    let scoped = single_component_plan(plan, component_id)?;
    execute_weight_lifecycle_for_paths(
        WeightPlanBackend::Candle,
        &scoped,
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

/// Complete tracked 10-stage Candle audio weight lifecycle driver with [`LoadProgressTracker`].
#[allow(clippy::too_many_arguments)]
pub fn execute_audio_weight_lifecycle_tracked<T, D, L, Q, R, B, A>(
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
    let scoped = single_component_plan(plan, component_id)?;
    execute_weight_lifecycle_tracked(
        WeightPlanBackend::Candle,
        &scoped,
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

fn unwrap_lifecycle_error(err: WeightLifecycleError<AudioError>) -> AudioError {
    match err {
        WeightLifecycleError::Canceled { .. } => AudioError::Canceled,
        WeightLifecycleError::StageFailed { source, .. } => source,
        other => AudioError::Msg(other.to_string()),
    }
}

/// Drive all 10 [`WeightLifecycleStage`]s via [`WeightLifecycleDriver`] for non-safetensors Torch
/// checkpoint files (`.pth`, `.pt`, `.bin`), validating the declarative [`WeightPlan`] and file
/// existence before `Decode` runs and producing a [`WeightPlanReceipt`] (`SW-7018`).
pub fn execute_audio_pth_weight_lifecycle<T>(
    plan: &WeightPlan,
    component_id: &str,
    paths: &[PathBuf],
    selected_tier: Option<Quant>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    load: impl FnOnce() -> Result<T>,
) -> Result<(T, WeightPlanReceipt)> {
    let activity_path = paths
        .first()
        .map(PathBuf::as_path)
        .unwrap_or_else(|| Path::new(""));
    let mut driver = WeightLifecycleDriver::new(
        component_id,
        activity_path,
        cancel,
        LoadActivityContext::capture(),
        hooks,
    );

    let file_bytes: u64 = driver
        .run_stage(
            WeightLifecycleStage::Stage,
            Some("stage_torch_files"),
            || {
                if paths.is_empty() {
                    return Err(AudioError::Msg(format!(
                        "weight plan '{}' component '{component_id}' has no checkpoint paths",
                        plan.plan_id
                    )));
                }
                let mut total = 0u64;
                for p in paths {
                    let meta = std::fs::metadata(p).map_err(|e| {
                        AudioError::Msg(format!(
                            "weight plan '{}' component '{component_id}' missing file {}: {e}",
                            plan.plan_id,
                            p.display()
                        ))
                    })?;
                    total = total.saturating_add(meta.len());
                }
                Ok(total)
            },
        )
        .map_err(unwrap_lifecycle_error)?;

    driver
        .run_stage(
            WeightLifecycleStage::PinSeal,
            Some("validate_plan_definition"),
            || {
                plan.validate_definition()
                    .map_err(|e| AudioError::Msg(e.to_string()))?;
                if plan.component(component_id).is_none() {
                    return Err(AudioError::Msg(format!(
                        "weight plan '{}' does not declare component '{component_id}'",
                        plan.plan_id
                    )));
                }
                Ok(())
            },
        )
        .map_err(unwrap_lifecycle_error)?;

    let component_receipt = driver
        .run_stage(
            WeightLifecycleStage::Plan,
            Some("plan_torch_component"),
            || {
                let component = plan.component(component_id).ok_or_else(|| {
                    AudioError::Msg(format!(
                        "weight plan '{}' does not declare component '{component_id}'",
                        plan.plan_id
                    ))
                })?;
                Ok(ComponentReceipt {
                    component_id: component_id.to_owned(),
                    dialect: SourceDialect::SingleFile,
                    mapping_id: component.key_rules.mapping_id.clone(),
                    effective_tier: PlannedQuantTier::from_option_quant(selected_tier),
                    tier_floor_exception: component
                        .tier
                        .floor
                        .as_ref()
                        .map(|floor| floor.exception_id.clone()),
                    tensor_count: 0,
                    companion_count: 0,
                    source_bytes: file_bytes,
                    planned_resident_bytes: file_bytes,
                    layout_transforms_applied: 0,
                    quantized_tensor_count: 0,
                    alignment_fallback_count: 0,
                    codecs: Vec::new(),
                    dtype_counts: std::collections::BTreeMap::new(),
                    artifact_seals: Vec::new(),
                })
            },
        )
        .map_err(unwrap_lifecycle_error)?;

    let value = driver
        .run_stage(
            WeightLifecycleStage::Decode,
            Some("decode_torch_checkpoint"),
            load,
        )
        .map_err(unwrap_lifecycle_error)?;
    let value = driver
        .run_stage(WeightLifecycleStage::Layout, None, || Ok(value))
        .map_err(unwrap_lifecycle_error)?;
    let value = driver
        .run_stage(WeightLifecycleStage::Quantize, None, || Ok(value))
        .map_err(unwrap_lifecycle_error)?;
    let value = driver
        .run_stage(WeightLifecycleStage::Residency, None, || Ok(value))
        .map_err(unwrap_lifecycle_error)?;
    let value = driver
        .run_stage(WeightLifecycleStage::Bind, None, || Ok(value))
        .map_err(unwrap_lifecycle_error)?;
    let value = driver
        .run_stage(WeightLifecycleStage::Adapters, None, || Ok(value))
        .map_err(unwrap_lifecycle_error)?;
    let receipt = driver
        .run_stage(WeightLifecycleStage::Receipt, None, || {
            WeightPlanReceipt::from_components(
                plan.plan_id.clone(),
                WeightPlanBackend::Candle,
                PlannedQuantTier::from_option_quant(selected_tier),
                vec![component_receipt],
            )
            .map_err(|e| AudioError::Msg(e.to_string()))
        })
        .map_err(unwrap_lifecycle_error)?;

    Ok((value, receipt))
}

/// Unified 10-stage audio checkpoint lifecycle helper: executes header-only [`WeightPlan`]
/// compilation + 10-stage lifecycle when every resolved path is `.safetensors`, or drives
/// [`WeightLifecycleDriver`] across all 10 stages for Torch `.pth`/`.pt`/`.bin` checkpoints.
pub fn execute_audio_checkpoint_lifecycle<T>(
    plan: &WeightPlan,
    component_id: &str,
    paths: &[PathBuf],
    selected_tier: Option<Quant>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    load: impl FnOnce() -> Result<T>,
) -> Result<(T, WeightPlanReceipt)> {
    let all_safetensors =
        !paths.is_empty() && paths.iter().all(|p| crate::weights::is_safetensors(p));
    if all_safetensors {
        let dir = paths[0].parent().unwrap_or_else(|| Path::new("."));
        execute_audio_weight_lifecycle_for_paths(
            plan,
            component_id,
            dir,
            paths,
            selected_tier,
            None,
            cancel,
            hooks,
            |_compiled| load(),
            |_compiled, value| Ok(value),
            |_compiled, value| Ok(value),
            |_compiled, value| Ok(value),
            |_compiled, value| Ok(value),
            |_compiled, value| Ok(value),
            |value, receipt| Ok((value, receipt)),
        )
    } else {
        execute_audio_pth_weight_lifecycle(
            plan,
            component_id,
            paths,
            selected_tier,
            cancel,
            hooks,
            load,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};
    use std::collections::HashMap;

    #[test]
    fn audio_checkpoint_lifecycle_emits_receipt_for_safetensors_and_refuses_before_decode() {
        let dir = tempfile::tempdir().unwrap();
        let st = dir.path().join("model.safetensors");
        let w = Tensor::zeros((2, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        candle_core::safetensors::save(&HashMap::from([("encoder.proj.weight", w)]), &st).unwrap();

        let plan = WeightPlan::new(
            "audio_test_plan",
            vec![audio_component_plan(
                "encoder",
                true,
                None,
                "audio-test-encoder-v1",
                PlannedDtype::F32,
                ComponentTier::dense_only("audio-test-dense", "dense f32 audio fixture"),
                BlockLayout::Monolithic,
                &["encoder."],
            )],
        );
        plan.validate_definition().unwrap();

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let (loaded, receipt) = execute_audio_checkpoint_lifecycle(
            &plan,
            "encoder",
            std::slice::from_ref(&st),
            None,
            &cancel,
            &mut hooks,
            || Ok(42usize),
        )
        .unwrap();
        assert_eq!(loaded, 42);
        assert_eq!(hooks.entered_stages(), WeightLifecycleStage::ALL.to_vec());
        assert_eq!(receipt.backend, WeightPlanBackend::Candle);
        assert_eq!(receipt.components.len(), 1);
        assert_eq!(receipt.components[0].tensor_count, 1);
        assert!(!receipt.plan_digest_sha256.is_empty());

        // Wrong prefix must fail at Stage 3 (Plan) before Decode runs.
        let bad_st = dir.path().join("bad.safetensors");
        let w2 = Tensor::zeros((2, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
        candle_core::safetensors::save(&HashMap::from([("other.weight", w2)]), &bad_st).unwrap();
        let mut decode_ran = false;
        let mut hooks_bad = RecordingLifecycleHooks::new();
        let err = execute_audio_checkpoint_lifecycle(
            &plan,
            "encoder",
            std::slice::from_ref(&bad_st),
            None,
            &cancel,
            &mut hooks_bad,
            || {
                decode_ran = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(!decode_ran, "Decode must not run after Plan refusal");
        assert!(err.to_string().contains("encoder."), "{err}");
    }

    #[test]
    fn audio_pth_lifecycle_runs_all_ten_stages_and_refuses_missing_file_before_decode() {
        let dir = tempfile::tempdir().unwrap();
        let pth = dir.path().join("model.pth");
        std::fs::write(&pth, b"stub-torch-archive").unwrap();

        let plan = WeightPlan::new(
            "audio_pth_plan",
            vec![audio_component_plan(
                "vocoder",
                true,
                None,
                "audio-pth-vocoder-v1",
                PlannedDtype::F32,
                ComponentTier::dense_only("audio-pth-dense", "dense f32 pth fixture"),
                BlockLayout::Monolithic,
                &[],
            )],
        );

        let cancel = CancelFlag::new();
        let mut hooks = RecordingLifecycleHooks::new();
        let (val, receipt) = execute_audio_checkpoint_lifecycle(
            &plan,
            "vocoder",
            std::slice::from_ref(&pth),
            None,
            &cancel,
            &mut hooks,
            || Ok("loaded"),
        )
        .unwrap();
        assert_eq!(val, "loaded");
        assert_eq!(hooks.entered_stages(), WeightLifecycleStage::ALL.to_vec());
        assert_eq!(receipt.total_source_bytes, 18);

        let missing = dir.path().join("missing.pth");
        let mut decode_ran = false;
        let mut hooks_missing = RecordingLifecycleHooks::new();
        let err = execute_audio_checkpoint_lifecycle(
            &plan,
            "vocoder",
            std::slice::from_ref(&missing),
            None,
            &cancel,
            &mut hooks_missing,
            || {
                decode_ran = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(!decode_ran);
        assert!(err.to_string().contains("missing file"), "{err}");
    }
}
