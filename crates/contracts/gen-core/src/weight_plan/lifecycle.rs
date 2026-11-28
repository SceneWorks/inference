//! 10-stage weight lifecycle hooks (`WGT-2`), `LoadActivityContext` integration, and per-stage
//! [`CancelFlag`] checkpoints.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::checkpoint_codec::CheckpointCodecRegistry;
use crate::load_activity::{LoadActivityContext, LoadActivityPhase};
use crate::runtime::{CancelFlag, PreparedFilePins, Quant, WeightsSource};

use super::compile::{
    compile_weight_plan, CompiledWeightPlan, ComponentHeaderInventory, HeaderInventory,
    WeightPlanCompileTarget, WeightPlanReceipt,
};
use super::plan::{WeightPlan, WeightPlanBackend};

/// Canonical 10-stage weight lifecycle (`WGT-2`).
///
/// Every loader executing a [`super::WeightPlan`] transitions strictly in this order:
/// `Stage -> PinSeal -> Plan -> Decode -> Layout -> Quantize -> Residency -> Bind -> Adapters -> Receipt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightLifecycleStage {
    /// 1. Discover and stage lexical source locators (preserving symlink extensions; `M1`).
    Stage,
    /// 2. Acquire or validate [`crate::ArtifactSeal`] / [`crate::PreparedFilePins`].
    PinSeal,
    /// 3. Read headers only and compile the declarative [`super::WeightPlan`] (fail-closed before
    ///    any GPU payload movement).
    Plan,
    /// 4. Decode stored tensor payloads through the planned [`crate::CheckpointCodecRegistry`] rows.
    Decode,
    /// 5. Apply backend-conditional [`super::LayoutRule`] transforms (e.g. OIHW -> OHWI).
    Layout,
    /// 6. Apply load-time quantization or verify pre-quantized packed operands.
    Quantize,
    /// 7. Place tensors according to the component's residency / block-streaming policy.
    Residency,
    /// 8. Bind materialized tensors into the backend model/module graph.
    Bind,
    /// 9. Install runtime LoRA / LoKr / residual adapters.
    Adapters,
    /// 10. Emit and seal the typed [`super::WeightPlanReceipt`].
    Receipt,
}

impl WeightLifecycleStage {
    /// All 10 stages in canonical execution order.
    pub const ALL: [Self; 10] = [
        Self::Stage,
        Self::PinSeal,
        Self::Plan,
        Self::Decode,
        Self::Layout,
        Self::Quantize,
        Self::Residency,
        Self::Bind,
        Self::Adapters,
        Self::Receipt,
    ];

    /// Zero-based canonical stage ordinal (`0..10`).
    pub const fn ordinal(self) -> usize {
        match self {
            Self::Stage => 0,
            Self::PinSeal => 1,
            Self::Plan => 2,
            Self::Decode => 3,
            Self::Layout => 4,
            Self::Quantize => 5,
            Self::Residency => 6,
            Self::Bind => 7,
            Self::Adapters => 8,
            Self::Receipt => 9,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage => "stage",
            Self::PinSeal => "pin_seal",
            Self::Plan => "plan",
            Self::Decode => "decode",
            Self::Layout => "layout",
            Self::Quantize => "quantize",
            Self::Residency => "residency",
            Self::Bind => "bind",
            Self::Adapters => "adapters",
            Self::Receipt => "receipt",
        }
    }

    /// Map this lifecycle stage onto the backwards-compatible [`LoadActivityPhase`] without
    /// altering existing consumer enums.
    pub const fn load_activity_phase(self) -> LoadActivityPhase {
        match self {
            Self::Stage | Self::Plan => LoadActivityPhase::Checking,
            Self::PinSeal | Self::Receipt => LoadActivityPhase::Verifying,
            Self::Decode
            | Self::Layout
            | Self::Quantize
            | Self::Residency
            | Self::Bind
            | Self::Adapters => LoadActivityPhase::Loading,
        }
    }
}

/// Lifecycle transition event delivered to [`WeightLifecycleHooks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightLifecycleEvent {
    pub stage: WeightLifecycleStage,
    pub component_id: String,
    pub detail: Option<String>,
}

/// Hook callbacks observed during 10-stage weight loading (`WGT-2`).
pub trait WeightLifecycleHooks {
    fn on_stage_enter(&mut self, _event: &WeightLifecycleEvent) {}
    fn on_stage_exit(&mut self, _event: &WeightLifecycleEvent) {}
    fn on_stage_error(&mut self, _event: &WeightLifecycleEvent, _error: &str) {}
}

/// Zero-overhead default hooks implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopLifecycleHooks;

impl WeightLifecycleHooks for NoopLifecycleHooks {}

/// Recorded stage transition kind for [`RecordingLifecycleHooks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleTransitionKind {
    Enter,
    Exit,
    Error,
}

/// Test/diagnostic hook recorder capturing the exact ordered sequence of stage transitions.
#[derive(Clone, Debug, Default)]
pub struct RecordingLifecycleHooks {
    pub events: Vec<(WeightLifecycleStage, LifecycleTransitionKind, String)>,
}

impl RecordingLifecycleHooks {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stages entered, in exact execution order.
    pub fn entered_stages(&self) -> Vec<WeightLifecycleStage> {
        self.events
            .iter()
            .filter_map(|(stage, kind, _)| {
                (*kind == LifecycleTransitionKind::Enter).then_some(*stage)
            })
            .collect()
    }

    /// Stages exited cleanly, in exact execution order.
    pub fn exited_stages(&self) -> Vec<WeightLifecycleStage> {
        self.events
            .iter()
            .filter_map(|(stage, kind, _)| {
                (*kind == LifecycleTransitionKind::Exit).then_some(*stage)
            })
            .collect()
    }
}

impl WeightLifecycleHooks for RecordingLifecycleHooks {
    fn on_stage_enter(&mut self, event: &WeightLifecycleEvent) {
        self.events.push((
            event.stage,
            LifecycleTransitionKind::Enter,
            event.component_id.clone(),
        ));
    }

    fn on_stage_exit(&mut self, event: &WeightLifecycleEvent) {
        self.events.push((
            event.stage,
            LifecycleTransitionKind::Exit,
            event.component_id.clone(),
        ));
    }

    fn on_stage_error(&mut self, event: &WeightLifecycleEvent, _error: &str) {
        self.events.push((
            event.stage,
            LifecycleTransitionKind::Error,
            event.component_id.clone(),
        ));
    }
}

/// Error returned by [`WeightLifecycleDriver::run_stage`].
#[derive(Debug, thiserror::Error)]
pub enum WeightLifecycleError<E> {
    #[error("weight lifecycle cancelled at stage {stage:?} for component '{component_id}'")]
    Canceled {
        stage: WeightLifecycleStage,
        component_id: String,
    },
    #[error("weight lifecycle out-of-order stage {actual:?} for component '{component_id}': expected {expected:?}")]
    OutOfOrder {
        expected: WeightLifecycleStage,
        actual: WeightLifecycleStage,
        component_id: String,
    },
    #[error("weight lifecycle stage {stage:?} failed for component '{component_id}': {source}")]
    StageFailed {
        stage: WeightLifecycleStage,
        component_id: String,
        #[source]
        source: E,
    },
}

/// Enforces canonical 10-stage ordering, [`CancelFlag`] checkpoints at every stage,
/// [`LoadActivityContext`] reporting, and [`WeightLifecycleHooks`] callbacks (`WGT-2`).
pub struct WeightLifecycleDriver<'a> {
    component_id: String,
    activity_path: PathBuf,
    cancel: &'a CancelFlag,
    activity: LoadActivityContext,
    hooks: &'a mut dyn WeightLifecycleHooks,
    next_ordinal: usize,
    completed: Vec<WeightLifecycleStage>,
}

impl<'a> WeightLifecycleDriver<'a> {
    pub fn new(
        component_id: impl Into<String>,
        activity_path: impl AsRef<Path>,
        cancel: &'a CancelFlag,
        activity: LoadActivityContext,
        hooks: &'a mut dyn WeightLifecycleHooks,
    ) -> Self {
        Self {
            component_id: component_id.into(),
            activity_path: activity_path.as_ref().to_path_buf(),
            cancel,
            activity,
            hooks,
            next_ordinal: 0,
            completed: Vec::with_capacity(WeightLifecycleStage::ALL.len()),
        }
    }

    /// Execute one lifecycle stage, enforcing strict canonical order (`Stage` .. `Receipt`),
    /// checking [`CancelFlag`] before and after the stage body, emitting [`LoadActivityContext`]
    /// phase activity when observed, and firing [`WeightLifecycleHooks`].
    pub fn run_stage<T, E: std::fmt::Display>(
        &mut self,
        stage: WeightLifecycleStage,
        detail: Option<&str>,
        body: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, WeightLifecycleError<E>> {
        let expected = WeightLifecycleStage::ALL
            .get(self.next_ordinal)
            .copied()
            .unwrap_or(WeightLifecycleStage::Receipt);
        if self.next_ordinal >= WeightLifecycleStage::ALL.len() || stage != expected {
            return Err(WeightLifecycleError::OutOfOrder {
                expected,
                actual: stage,
                component_id: self.component_id.clone(),
            });
        }
        let event = WeightLifecycleEvent {
            stage,
            component_id: self.component_id.clone(),
            detail: detail.map(ToOwned::to_owned),
        };
        if self.cancel.is_cancelled() {
            self.hooks.on_stage_error(&event, "cancelled");
            return Err(WeightLifecycleError::Canceled {
                stage,
                component_id: self.component_id.clone(),
            });
        }
        self.hooks.on_stage_enter(&event);
        let scope = if self.activity.is_observed() {
            let scope = self
                .activity
                .file(stage.load_activity_phase(), &self.activity_path, None);
            scope.checked(stage.ordinal() + 1, Some(WeightLifecycleStage::ALL.len()));
            Some(scope)
        } else {
            None
        };
        let outcome = body();
        if let Some(scope) = scope {
            scope.finish();
        }
        match outcome {
            Ok(value) => {
                if self.cancel.is_cancelled() {
                    self.hooks.on_stage_error(&event, "cancelled");
                    return Err(WeightLifecycleError::Canceled {
                        stage,
                        component_id: self.component_id.clone(),
                    });
                }
                self.next_ordinal += 1;
                self.completed.push(stage);
                self.hooks.on_stage_exit(&event);
                Ok(value)
            }
            Err(err) => {
                self.hooks.on_stage_error(&event, &err.to_string());
                Err(WeightLifecycleError::StageFailed {
                    stage,
                    component_id: self.component_id.clone(),
                    source: err,
                })
            }
        }
    }

    pub fn completed_stages(&self) -> &[WeightLifecycleStage] {
        &self.completed
    }

    pub fn is_complete(&self) -> bool {
        self.completed.len() == WeightLifecycleStage::ALL.len()
    }
}

fn map_lifecycle_err<E>(err: WeightLifecycleError<E>) -> E
where
    E: std::fmt::Display + From<crate::Error>,
{
    match err {
        WeightLifecycleError::Canceled { .. } => E::from(crate::Error::Canceled),
        WeightLifecycleError::StageFailed { source, .. } => source,
        WeightLifecycleError::OutOfOrder { .. } => E::from(crate::Error::Msg(err.to_string())),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_plan_stages<E>(
    driver: &mut WeightLifecycleDriver<'_>,
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
) -> std::result::Result<CompiledWeightPlan, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    let staged = driver
        .run_stage(
            WeightLifecycleStage::Stage,
            Some("stage_lexical_source"),
            || match source {
                WeightsSource::Dir(p) if !p.is_dir() => Err(E::from(crate::Error::Msg(format!(
                    "component '{component_id}': expected directory at {}",
                    p.display()
                )))),
                WeightsSource::File(p) if !p.is_file() => Err(E::from(crate::Error::Msg(format!(
                    "component '{component_id}': expected file at {}",
                    p.display()
                )))),
                _ => Ok(source.clone()),
            },
        )
        .map_err(map_lifecycle_err)?;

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
                .map_err(|err| E::from(crate::Error::from(err)))
            },
        )
        .map_err(map_lifecycle_err)?;

    let inventory = HeaderInventory::new().with_component(comp_inv);
    let registry = CheckpointCodecRegistry::weight_plan_default();
    let target = WeightPlanCompileTarget::new(backend, selected_tier).with_cancel(cancel);

    driver
        .run_stage(
            WeightLifecycleStage::Plan,
            Some("compile_weight_plan"),
            || {
                compile_weight_plan(plan, &inventory, &registry, target)
                    .map_err(|err| E::from(crate::Error::from(err)))
            },
        )
        .map_err(map_lifecycle_err)
}

/// Compile a declarative [`WeightPlan`] for one component source purely from file headers
/// (Stages 1–3: `Stage -> PinSeal -> Plan`) before any tensor payload is mmap'd or moved to GPU.
///
/// Parameterized by [`WeightPlanBackend`] so Candle and MLX share one canonical lifecycle driver.
#[allow(clippy::too_many_arguments)]
pub fn compile_component_source(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
) -> crate::Result<CompiledWeightPlan> {
    let activity = LoadActivityContext::capture();
    let activity_path = match source {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.as_path(),
    };
    let mut driver =
        WeightLifecycleDriver::new(component_id, activity_path, cancel, activity, hooks);
    run_plan_stages(
        &mut driver,
        backend,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
    )
}

/// Complete backend-parameterized 10-stage weight lifecycle driver (`Stage -> PinSeal -> Plan ->
/// Decode -> Layout -> Quantize -> Residency -> Bind -> Adapters -> Receipt`), returning the bound
/// component together with its typed [`WeightPlanReceipt`].
///
/// Fails closed during Stages 1–3 before `decode` ever runs.
#[allow(clippy::too_many_arguments)]
pub fn execute_weight_lifecycle<E, T, D, L, Q, R, B, A>(
    backend: WeightPlanBackend,
    plan: &WeightPlan,
    component_id: &str,
    source: &WeightsSource,
    selected_tier: Option<Quant>,
    prepared_pins: Option<&PreparedFilePins>,
    cancel: &CancelFlag,
    hooks: &mut dyn WeightLifecycleHooks,
    decode: impl FnOnce(&CompiledWeightPlan) -> std::result::Result<D, E>,
    layout: impl FnOnce(&CompiledWeightPlan, D) -> std::result::Result<L, E>,
    quantize: impl FnOnce(&CompiledWeightPlan, L) -> std::result::Result<Q, E>,
    residency: impl FnOnce(&CompiledWeightPlan, Q) -> std::result::Result<R, E>,
    bind: impl FnOnce(&CompiledWeightPlan, R) -> std::result::Result<B, E>,
    adapters: impl FnOnce(&CompiledWeightPlan, B) -> std::result::Result<A, E>,
    finalize: impl FnOnce(A, WeightPlanReceipt) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: std::fmt::Display + From<crate::Error>,
{
    let activity = LoadActivityContext::capture();
    let activity_path = match source {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.as_path(),
    };
    let mut driver =
        WeightLifecycleDriver::new(component_id, activity_path, cancel, activity, hooks);

    let compiled = run_plan_stages(
        &mut driver,
        backend,
        plan,
        component_id,
        source,
        selected_tier,
        prepared_pins,
        cancel,
    )?;

    let decoded = driver
        .run_stage(WeightLifecycleStage::Decode, None, || decode(&compiled))
        .map_err(map_lifecycle_err)?;
    let laid_out = driver
        .run_stage(WeightLifecycleStage::Layout, None, || {
            layout(&compiled, decoded)
        })
        .map_err(map_lifecycle_err)?;
    let quantized = driver
        .run_stage(WeightLifecycleStage::Quantize, None, || {
            quantize(&compiled, laid_out)
        })
        .map_err(map_lifecycle_err)?;
    let placed = driver
        .run_stage(WeightLifecycleStage::Residency, None, || {
            residency(&compiled, quantized)
        })
        .map_err(map_lifecycle_err)?;
    let bound = driver
        .run_stage(WeightLifecycleStage::Bind, None, || bind(&compiled, placed))
        .map_err(map_lifecycle_err)?;
    let adapted = driver
        .run_stage(WeightLifecycleStage::Adapters, None, || {
            adapters(&compiled, bound)
        })
        .map_err(map_lifecycle_err)?;
    driver
        .run_stage(
            WeightLifecycleStage::Receipt,
            Some(&compiled.receipt.plan_digest_sha256),
            || finalize(adapted, compiled.receipt.clone()),
        )
        .map_err(map_lifecycle_err)
}
