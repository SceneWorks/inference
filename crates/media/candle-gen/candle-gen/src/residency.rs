//! Candle adapter for gen-core's backend-neutral request-scoped residency state machine.
//!
//! The shared core owns warm-cache transitions and the image text→heavy phase order. Candle supplies
//! only the mandatory post-encode device synchronization; its allocator intentionally has no MLX-like
//! cache flush. The separate three-component video driver remains here because its phase bodies and
//! cancellation/progress policy are owned by those video pipelines.

use candle_core::Device;
use gen_core::{CancelFlag, Progress};

use crate::{CandleError, Result};

/// Candle release behavior for the shared residency driver.
pub struct CandleResidencyRuntime;

impl gen_core::ResidencyRuntime for CandleResidencyRuntime {
    type Error = CandleError;

    fn is_process_poisoned(error: &Self::Error) -> bool {
        matches!(error, CandleError::ProcessPoisoned(_))
    }

    fn suppresses_cleanup(error: &Self::Error) -> bool {
        matches!(
            error,
            CandleError::ProviderPoisoned(_) | CandleError::ProcessPoisoned(_)
        )
    }

    fn after_component_drop() {}
}

/// The one shared residency implementation, specialized only by Candle cleanup behavior.
pub type Residency<Text, Heavy> = gen_core::Residency<Text, Heavy, CandleResidencyRuntime>;

/// Stage driver executing R1 transitions declared by [`ComponentLifetimes`] (`SW-7014`).
pub type ResidencyStageDriver<'a, Text, Heavy> =
    gen_core::ResidencyStageDriver<'a, Text, Heavy, CandleResidencyRuntime>;

pub use gen_core::{
    ComponentLifetimeEdge, ComponentLifetimes, ComponentResidencyPolicy, StagedHeavy,
};

/// Return a typed cancellation error when the request flag is tripped.
pub fn check_cancel(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(CandleError::Canceled)
    } else {
        Ok(())
    }
}

/// Compatibility entry point for video/bespoke callers that do not retain a [`Residency`].
/// The phase order itself is the same gen-core driver used by both backend aliases.
pub fn run_sequential<Text, Heavy, Encoded, Out>(
    cancel: &CancelFlag,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
    load_text: impl FnOnce() -> Result<Text>,
    encode: impl FnOnce(&Text) -> Result<Encoded>,
    load_heavy: impl FnOnce() -> Result<Heavy>,
    render: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> Result<Out>,
) -> Result<Out> {
    run_sequential_with_sync(
        cancel,
        on_progress,
        load_text,
        encode,
        || Ok(device.synchronize()?),
        load_heavy,
        |heavy, encoded, on_progress| {
            let result = render(heavy, encoded, on_progress);
            synchronize_result(device, result)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sequential_with_sync<Text, Heavy, Encoded, Out>(
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    load_text: impl FnOnce() -> Result<Text>,
    encode: impl FnOnce(&Text) -> Result<Encoded>,
    sync_text_boundary: impl FnOnce() -> Result<()>,
    load_heavy: impl FnOnce() -> Result<Heavy>,
    render: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> Result<Out>,
) -> Result<Out> {
    gen_core::residency::run_two_phase::<CandleResidencyRuntime, _, _, _, _>(
        cancel,
        on_progress,
        load_text,
        encode,
        |_| sync_text_boundary(),
        load_heavy,
        render,
    )
}

/// Synchronize queued device work before the component borrowed by `result`'s producer is dropped.
/// Preserve the phase body's primary error when both the work and synchronization fail.
pub fn synchronize_result<T>(device: &Device, result: Result<T>) -> Result<T> {
    synchronize_result_with(result, || device.synchronize().map_err(CandleError::from))
}

fn synchronize_result_with<T>(result: Result<T>, sync: impl FnOnce() -> Result<()>) -> Result<T> {
    if matches!(
        &result,
        Err(CandleError::ProviderPoisoned(_) | CandleError::ProcessPoisoned(_))
    ) {
        return result;
    }
    finish_synchronized_phase(result, sync())
}

fn run_three_stage_phase<P, State, Out>(
    state: &mut State,
    load: impl FnOnce(&mut State) -> Result<P>,
    use_phase: impl FnOnce(&P, &mut State) -> Result<Out>,
    sync: &mut impl FnMut() -> Result<()>,
) -> Result<Out> {
    let phase = match load(state) {
        Ok(phase) => phase,
        Err(primary) => return synchronize_result_with(Err(primary), sync),
    };
    let used = use_phase(&phase, state);
    if matches!(&used, Err(CandleError::ProcessPoisoned(_))) {
        std::mem::forget(phase);
        return used;
    }
    synchronize_result_with(used, sync)
}

/// Drive a video-specific three-component lifecycle while keeping at most one component resident.
#[allow(clippy::too_many_arguments)]
pub fn run_three_stage_sequential<A, B, C, State, Out>(
    state: &mut State,
    load_a: impl FnOnce(&mut State) -> Result<A>,
    use_a: impl FnOnce(&A, &mut State) -> Result<()>,
    load_b: impl FnOnce(&mut State) -> Result<B>,
    use_b: impl FnOnce(&B, &mut State) -> Result<()>,
    load_c: impl FnOnce(&mut State) -> Result<C>,
    use_c: impl FnOnce(&C, &mut State) -> Result<Out>,
    mut sync: impl FnMut() -> Result<()>,
) -> Result<Out> {
    run_three_stage_phase(state, load_a, use_a, &mut sync)?;
    run_three_stage_phase(state, load_b, use_b, &mut sync)?;
    run_three_stage_phase(state, load_c, use_c, &mut sync)
}

fn finish_synchronized_phase<T>(used: Result<T>, synced: Result<()>) -> Result<T> {
    match used {
        Err(primary) => Err(primary),
        Ok(value) => {
            synced?;
            Ok(value)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::LoadPhase;
    use std::cell::RefCell;

    #[test]
    fn process_poison_skips_sync_but_ordinary_results_still_sync() {
        let calls = std::cell::Cell::new(0);
        let sync = || {
            calls.set(calls.get() + 1);
            Ok(())
        };
        let provider_poisoned: Result<()> =
            Err(CandleError::ProviderPoisoned("stale rope cache".into()));
        assert!(matches!(
            synchronize_result_with(provider_poisoned, sync),
            Err(CandleError::ProviderPoisoned(ref detail)) if detail == "stale rope cache"
        ));
        assert_eq!(calls.get(), 0);
        let poisoned: Result<()> = Err(CandleError::ProcessPoisoned("device lost".into()));
        assert!(matches!(
            synchronize_result_with(poisoned, sync),
            Err(CandleError::ProcessPoisoned(ref detail)) if detail == "device lost"
        ));
        assert_eq!(calls.get(), 0);
        assert!(matches!(
            synchronize_result_with::<()>(Err(CandleError::Msg("ordinary".into())), sync),
            Err(CandleError::Msg(_))
        ));
        assert_eq!(calls.get(), 1);
        assert!(synchronize_result_with(Ok(()), sync).is_ok());
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn provider_poisoned_suppresses_device_sync_without_misclassifying_as_process_poisoned() {
        use gen_core::ResidencyRuntime;

        let provider = CandleError::ProviderPoisoned("stale rope cache".into());
        assert!(!CandleResidencyRuntime::is_process_poisoned(&provider));
        assert!(CandleResidencyRuntime::suppresses_cleanup(&provider));
        let process = CandleError::ProcessPoisoned("cuda context lost".into());
        assert!(CandleResidencyRuntime::is_process_poisoned(&process));
        assert!(CandleResidencyRuntime::suppresses_cleanup(&process));
        assert!(!CandleResidencyRuntime::suppresses_cleanup(
            &CandleError::Msg("ordinary".into())
        ));

        let log = RefCell::new(Vec::new());
        let result: Result<()> = run_sequential_with_sync(
            &CancelFlag::new(),
            &mut |_| {},
            || {
                Ok(Witness {
                    name: "drop-text",
                    log: &log,
                })
            },
            |_| {
                log.borrow_mut().push("encode-provider-poisoned");
                Err::<u8, _>(CandleError::ProviderPoisoned("provider wedged".into()))
            },
            || {
                log.borrow_mut().push("sync");
                Ok(())
            },
            || {
                log.borrow_mut().push("load-heavy");
                Ok(())
            },
            |_, _, _| Ok(()),
        );
        assert!(
            matches!(result, Err(CandleError::ProviderPoisoned(ref message)) if message == "provider wedged")
        );
        assert_eq!(*log.borrow(), vec!["encode-provider-poisoned", "drop-text"]);

        let warm_sync_calls = std::cell::Cell::new(0);
        let warm_residency = Residency::<u8, u8>::request_scoped(|_| Ok(2), |_, _| Ok(3));
        let warm_driver = warm_residency
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(gen_core::StagedWeightSchedule::TwoStage),
                false,
                false,
            )
            .unwrap();
        let warm_result: Result<()> = warm_driver.run_two_phase(
            &CancelFlag::new(),
            false,
            &mut |_| {},
            |_| Err::<u8, _>(CandleError::ProviderPoisoned("warm encode wedged".into())),
            |_| {
                warm_sync_calls.set(warm_sync_calls.get() + 1);
                Ok(())
            },
            |_, _, _| Ok(()),
        );
        assert!(
            matches!(warm_result, Err(CandleError::ProviderPoisoned(ref message)) if message == "warm encode wedged")
        );
        assert_eq!(warm_sync_calls.get(), 0);
    }

    struct Witness<'a> {
        name: &'static str,
        log: &'a RefCell<Vec<&'static str>>,
    }
    impl Drop for Witness<'_> {
        fn drop(&mut self) {
            self.log.borrow_mut().push(self.name);
        }
    }

    #[test]
    fn shared_two_phase_driver_syncs_and_drops_before_heavy_load() {
        let log = RefCell::new(Vec::new());
        let mut phases = Vec::new();
        let output = run_sequential(
            &CancelFlag::new(),
            &Device::Cpu,
            &mut |progress| {
                if let Progress::Loading(phase) = progress {
                    phases.push(phase);
                }
            },
            || {
                Ok(Witness {
                    name: "drop-text",
                    log: &log,
                })
            },
            |_| {
                log.borrow_mut().push("encode");
                Ok(2u8)
            },
            || {
                log.borrow_mut().push("load-heavy");
                Ok(3u8)
            },
            |_, encoded, _| {
                log.borrow_mut().push("render");
                Ok(encoded + 1)
            },
        )
        .unwrap();

        assert_eq!(output, 3);
        assert_eq!(
            phases,
            vec![
                LoadPhase::TextEncoder,
                LoadPhase::EncodingPrompt,
                LoadPhase::Renderer
            ]
        );
        assert_eq!(
            *log.borrow(),
            vec!["encode", "drop-text", "load-heavy", "render"]
        );
    }

    #[test]
    fn encode_error_synchronizes_before_text_drop_and_skips_heavy_load() {
        let log = RefCell::new(Vec::new());
        let result: Result<()> = run_sequential_with_sync(
            &CancelFlag::new(),
            &mut |_| {},
            || {
                Ok(Witness {
                    name: "drop-text",
                    log: &log,
                })
            },
            |_| {
                log.borrow_mut().push("encode-error");
                Err::<u8, _>(CandleError::Msg("encode failed".into()))
            },
            || {
                log.borrow_mut().push("sync");
                Ok(())
            },
            || {
                log.borrow_mut().push("load-heavy");
                Ok(())
            },
            |_, _, _| Ok(()),
        );
        assert!(matches!(result, Err(CandleError::Msg(ref message)) if message == "encode failed"));
        assert_eq!(*log.borrow(), vec!["encode-error", "sync", "drop-text"]);
    }

    #[test]
    fn request_selection_stages_a_previously_warm_candle_residency() {
        let loads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let text_loads = std::sync::Arc::clone(&loads);
        let heavy_loads = std::sync::Arc::clone(&loads);
        let residency = Residency::request_scoped(
            move |_| {
                crate::lock_recover(&text_loads).push("text");
                Ok(2u8)
            },
            move |_, _| {
                crate::lock_recover(&heavy_loads).push("heavy");
                Ok(3u8)
            },
        );
        let run = |stage| {
            let driver = residency.stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(gen_core::StagedWeightSchedule::TwoStage),
                stage,
                false,
            )?;
            driver.run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |text| Ok(*text),
                |_| Ok(Device::Cpu.synchronize()?),
                |heavy, encoded, _| Ok(*heavy + encoded),
            )
        };

        assert_eq!(run(false).unwrap(), 5);
        assert_eq!(run(true).unwrap(), 5);
        assert_eq!(
            *crate::lock_recover(&loads),
            vec!["text", "heavy", "text", "heavy"]
        );
        assert!(residency.with_resident_parts(|_, _| ()).unwrap().is_none());
    }

    #[test]
    fn three_stage_driver_keeps_video_phases_disjoint() {
        let log = RefCell::new(Vec::new());
        let mut state = ();
        let output = run_three_stage_sequential(
            &mut state,
            |_| {
                Ok(Witness {
                    name: "drop-a",
                    log: &log,
                })
            },
            |_, _| {
                log.borrow_mut().push("use-a");
                Ok(())
            },
            |_| {
                Ok(Witness {
                    name: "drop-b",
                    log: &log,
                })
            },
            |_, _| {
                log.borrow_mut().push("use-b");
                Ok(())
            },
            |_| {
                Ok(Witness {
                    name: "drop-c",
                    log: &log,
                })
            },
            |_, _| {
                log.borrow_mut().push("use-c");
                Ok(7)
            },
            || {
                log.borrow_mut().push("sync");
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(output, 7);
        assert_eq!(
            *log.borrow(),
            vec!["use-a", "sync", "drop-a", "use-b", "sync", "drop-b", "use-c", "sync", "drop-c"]
        );
    }
    #[test]
    fn endpoint_denoise_failure_syncs_before_drop_and_never_loads_decode() {
        let log = RefCell::new(Vec::new());
        let result: Result<()> = run_three_stage_sequential(
            &mut (),
            |_| {
                Ok(Witness {
                    name: "drop-text",
                    log: &log,
                })
            },
            |_, _| {
                log.borrow_mut().push("encode");
                Ok(())
            },
            |_| {
                Ok(Witness {
                    name: "drop-unet",
                    log: &log,
                })
            },
            |_, _| {
                log.borrow_mut().push("denoise-error");
                Err(CandleError::Canceled)
            },
            |_| {
                log.borrow_mut().push("load-decode");
                Ok(())
            },
            |_, _| Ok(()),
            || {
                log.borrow_mut().push("sync");
                Ok(())
            },
        );
        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(
            *log.borrow(),
            [
                "encode",
                "sync",
                "drop-text",
                "denoise-error",
                "sync",
                "drop-unet"
            ]
        );
    }

    #[test]
    fn endpoint_primary_failure_survives_cleanup_failure() {
        let log = RefCell::new(Vec::new());
        let result: Result<()> = run_three_stage_sequential(
            &mut (),
            |_| {
                Ok(Witness {
                    name: "drop-text",
                    log: &log,
                })
            },
            |_, _| Err(CandleError::Canceled),
            |_| {
                panic!("denoise must not load after canceled encode");
                #[allow(unreachable_code)]
                Ok(())
            },
            |_, _| Ok(()),
            |_| {
                panic!("decode must not load after canceled encode");
                #[allow(unreachable_code)]
                Ok(())
            },
            |_, _| Ok(()),
            || Err(CandleError::Msg("sync failed".into())),
        );
        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(*log.borrow(), ["drop-text"]);
    }
}
