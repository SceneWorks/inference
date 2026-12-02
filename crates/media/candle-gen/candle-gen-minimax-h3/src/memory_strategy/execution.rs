//! Request-owned CUDA execution policy. Dropping a failed request restores the thread state.

use super::*;
use candle_gen::candle_core::Device;
use candle_gen::gen_core::{MemoryRequestScope, MemoryRunHandle};
use candle_gen::request_scope::{
    CandleExecutionPlan, CandleRequestScopeConfig, CandleRequestScopeCore,
};
use std::cell::RefCell;

thread_local! {
    static ACTIVE: RefCell<Option<MemoryRunContext>> = const { RefCell::new(None) };
}

pub(crate) fn active_context() -> Option<MemoryRunContext> {
    ACTIVE.with(|active| active.borrow().clone())
}

struct ActiveH3ContextGuard {
    active: bool,
}

impl ActiveH3ContextGuard {
    fn install(
        provider_id: &str,
        context: &MemoryRunContext,
    ) -> candle_gen::gen_core::Result<Self> {
        ACTIVE.with(|active| {
            if active.borrow().is_some() {
                return Err(candle_gen::gen_core::Error::Unsupported(format!(
                    "{provider_id}: a memory request is already active on this thread"
                )));
            }
            crate::nn::reset_attention_execution_report();
            *active.borrow_mut() = Some(context.clone());
            Ok(Self { active: true })
        })
    }

    fn clear(&mut self) {
        if self.active {
            let routes = crate::nn::attention_execution_report();
            let context = active_context();
            tracing::info!(event = "h3_attention_execution", flash_calls=routes.flash_calls,
                materialized_calls=routes.materialized_calls, maximum_query_rows=routes.maximum_query_rows,
                maximum_materialized_score_elements=routes.maximum_materialized_score_elements,
                attention_chunk_size=?context.as_ref().and_then(|c|c.selection.parameters.attention_chunk_size),
                transformer_window=?context.as_ref().and_then(|c|c.selection.parameters.transformer_window_size),
                transformer_component=?context.as_ref().and_then(|c|c.selection.parameters.transformer_window_component),
                "Observed completed H3 attention routes");
            ACTIVE.with(|active| active.borrow_mut().take());
            self.active = false;
        }
    }
}

impl Drop for ActiveH3ContextGuard {
    fn drop(&mut self) {
        self.clear();
    }
}

pub fn begin_request(
    contract: &MemoryProviderContract,
    device: Device,
    context: &MemoryRunContext,
) -> candle_gen::gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    candle_gen::request_scope::admit(super::safety_check_loaded(contract, context))?;
    if active_context().is_some() {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "minimax_h3: a memory request is already active on this thread".into(),
        ));
    }
    let mut config = CandleRequestScopeConfig::new(
        MODEL_ID,
        device,
        context.geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        crate::dit::MiniMaxH3DitConfig::default().num_layers,
        |_pid, edge, overlap| super::routes::validate_decode(edge, overlap),
    )?;
    config.default_frames = context.geometry.frames;
    config.attention_chunk_size = context.selection.parameters.attention_chunk_size;
    config.transformer_window = context.selection.parameters.transformer_window_size;
    Ok(Some(activate(config, context)))
}

pub(crate) fn prepare_execution(
    contract: &MemoryProviderContract,
    device: Device,
    context: &MemoryRunContext,
) -> candle_gen::gen_core::Result<Option<MemoryRunHandle<'static>>> {
    candle_gen::request_scope::admit(super::safety_check_loaded(contract, context))?;
    let sync_device = device.clone();
    let mut plan = CandleExecutionPlan::from_contract(MODEL_ID, device, contract, context)?
        .with_default_frames(context.geometry.frames)
        .with_transformer_blocks(crate::dit::MiniMaxH3DitConfig::default().num_layers)?;
    plan.execution = plan
        .execution
        .with_attention_chunk_size(context.selection.parameters.attention_chunk_size)
        .with_transformer_window(context.selection.parameters.transformer_window_size);
    Ok(Some(activate_execution(
        MODEL_ID,
        sync_device,
        plan,
        context,
    )?))
}

/// Install `context` as this thread's selected H3 memory policy for the life of the returned
/// scope — the attention budget (`crate::nn::attention_budget`) reads it — and observe the
/// completed attention routes on exit. Shared by H3 video and MiniMax-H3-Image (SW-7095); the
/// caller has already admitted the context.
pub(crate) fn activate(
    config: CandleRequestScopeConfig,
    context: &MemoryRunContext,
) -> Box<dyn MemoryRequestScope> {
    let device = config.device.clone();
    let provider_id = config.provider_id;
    let guard = ActiveH3ContextGuard::install(provider_id, context)
        .expect("activate caller must verify no active thread-local H3 memory request");
    let mut active_guard = Some(guard);
    Box::new(CandleRequestScopeCore::with_outcome_cleanup(
        config,
        move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
            )
            .map_err(candle_gen::gen_core::Error::from);
            if let Some(mut guard) = active_guard.take() {
                guard.clear();
            }
            sync
        },
    ))
}

/// Execution-plan sibling of [`activate`], binding `ACTIVE` to the returned [`MemoryRunHandle`]
/// so both `finish` and early `Drop` emit attention route telemetry and restore thread state.
pub(crate) fn activate_execution(
    provider_id: &str,
    device: Device,
    plan: CandleExecutionPlan,
    context: &MemoryRunContext,
) -> candle_gen::gen_core::Result<MemoryRunHandle<'static>> {
    let guard = ActiveH3ContextGuard::install(provider_id, context)?;
    let mut active_guard = Some(guard);
    Ok(plan.into_handle_with_action(move |_| {
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
        )
        .map_err(candle_gen::gen_core::Error::from);
        if let Some(mut guard) = active_guard.take() {
            guard.clear();
        }
        sync
    }))
}
