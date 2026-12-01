//! The encoder a loaded [`RefModExtractor`](super::RefModExtractor) keeps resident across
//! `extract` calls (SW-6061).
//!
//! A batch of compatible RefMod jobs holds one extractor and runs every item through it, so the
//! VAE encode half must load once and stay resident until the extractor is dropped — not reload
//! per call. [`ResidentEncoder`] owns that state machine for both engines; the engines supply only
//! the load, the encode and their device-memory release (`cleanup`), and run that release
//! themselves after [`ResidentEncoder::release`] hands the encoder back for dropping.
//!
//! The rules, each covered by this module's tests:
//!
//! * the first [`ResidentEncoder::run`] loads; later runs reuse the same encoder;
//! * a failed load leaves the slot empty, so the next run loads again from a clean state;
//! * a request-local error (cancellation included) keeps the encoder resident: encoding only
//!   borrows it, so the next run sees exactly the encoder the failed one did;
//! * a poisoned error (`PIPE-15`) evicts it — dropped for [`ErrorClass::ProviderPoisoned`],
//!   leaked without running its destructor for [`ErrorClass::ProcessPoisoned`] — so a later run
//!   reloads rather than reusing state the failure may have implicated;
//! * a panic inside a run drops the encoder during unwind, and the next run reloads;
//! * every run ends with the caller's `cleanup` — after a success, a request-local error, a failed
//!   load or a panic (after the encoder has dropped) — but never after a poisoned error;
//! * [`ResidentEncoder::release`] (and dropping the [`ResidentEncoder`]) releases it;
//! * [`ResidentEncoder::is_resident`] never blocks, and [`ResidentEncoder::release`] called while a
//!   run is in progress (from its own progress callback) takes nothing instead of deadlocking.
//!
//! A run's `load` and `work` must not start another [`ResidentEncoder::run`] on the same
//! encoder (for an extractor: a progress callback must not call `extract`): runs are serialized on
//! one lock, so a nested run on the same thread deadlocks.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use crate::{ErrorClass, Result};

/// One lazily loaded encoder, kept between calls on `&self` and released on demand or on drop.
///
/// No `Send`/`Sync` bound on `V`, matching [`RefModExtractor`](super::RefModExtractor): an MLX
/// encoder holds non-`Send` arrays.
#[derive(Debug)]
pub struct ResidentEncoder<V> {
    slot: Mutex<Option<V>>,
    /// Whether an encoder is loaded — in the slot, or held by a run in progress. Kept beside the
    /// lock so [`Self::is_resident`] never waits on (or re-enters) it.
    resident: AtomicBool,
    loads: AtomicUsize,
}

/// Runs a run's `cleanup` when the run ends, however it ends — including a panic, after the
/// encoder the run held has dropped — unless the run disarmed it for a poisoned error.
struct RunEnd<'a, F: FnOnce()> {
    resident: &'a AtomicBool,
    cleanup: Option<F>,
    finished: bool,
}

impl<F: FnOnce()> RunEnd<'_, F> {
    /// The run ended in `error`: a poisoned class suppresses the cleanup (`PIPE-15`).
    fn failed(&mut self, error: &crate::Error) {
        self.finished = true;
        if !error.allows_gpu_cleanup() {
            self.cleanup = None;
        }
    }
}

impl<F: FnOnce()> Drop for RunEnd<'_, F> {
    fn drop(&mut self) {
        if !self.finished {
            // Unwinding: the encoder the run held has already dropped.
            self.resident.store(false, Ordering::Release);
        }
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }
}

impl<V> Default for ResidentEncoder<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> ResidentEncoder<V> {
    /// An empty slot; nothing is loaded until the first [`Self::run`].
    pub const fn new() -> Self {
        Self {
            slot: Mutex::new(None),
            resident: AtomicBool::new(false),
            loads: AtomicUsize::new(0),
        }
    }

    /// The slot, recovered after a panic in an earlier run. A panicking run has already dropped
    /// the encoder it took out of the slot (see [`Self::run`]), so the recovered slot is empty.
    fn lock(&self) -> MutexGuard<'_, Option<V>> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `work` against the resident encoder, loading it with `load` first when none is
    /// resident, then `cleanup` (the backend's device-memory release for the run's transient
    /// buffers). `ctx` is handed to whichever of `load` and `work` runs, so both can report
    /// progress through one callback.
    ///
    /// `cleanup` runs once the lock is released, whenever the run ends — success, a request-local
    /// error, a failed load, or a panic (after the encoder has dropped) — and never after a
    /// poisoned error. It must not panic: during an unwind that aborts the process.
    ///
    /// Runs are serialized: a second caller waits for the first to finish rather than loading a
    /// second encoder. `load` and `work` must not start a nested run (see the module docs).
    pub fn run<C: ?Sized, T>(
        &self,
        ctx: &mut C,
        load: impl FnOnce(&mut C) -> Result<V>,
        work: impl FnOnce(&V, &mut C) -> Result<T>,
        cleanup: impl FnOnce(),
    ) -> Result<T> {
        // Declared first so it drops last: after the encoder (on unwind) and after the lock.
        let mut end = RunEnd {
            resident: &self.resident,
            cleanup: Some(cleanup),
            finished: false,
        };
        let mut slot = self.lock();
        // Taken out for the run: if `work` panics, the encoder drops during unwind and the slot is
        // left empty instead of holding state the panic interrupted.
        let encoder = match slot.take() {
            Some(encoder) => encoder,
            None => match load(ctx) {
                Ok(encoder) => {
                    self.loads.fetch_add(1, Ordering::Relaxed);
                    self.resident.store(true, Ordering::Release);
                    encoder
                }
                Err(error) => {
                    end.failed(&error);
                    return Err(error);
                }
            },
        };
        let result = work(&encoder, ctx);
        end.finished = true;
        match &result {
            Ok(_) => *slot = Some(encoder),
            Err(error) => {
                end.failed(error);
                match error.error_class() {
                    ErrorClass::RequestLocal => *slot = Some(encoder),
                    ErrorClass::ProviderPoisoned => {
                        self.resident.store(false, Ordering::Release);
                        drop(encoder);
                    }
                    ErrorClass::ProcessPoisoned => {
                        self.resident.store(false, Ordering::Release);
                        std::mem::forget(encoder);
                    }
                }
            }
        }
        result
    }

    /// Take the resident encoder out, if any, for the caller to drop before releasing device
    /// memory. The next [`Self::run`] loads again.
    ///
    /// **Busy:** while a run is in progress (a progress callback calling this) nothing is taken
    /// and this returns `None`; the run keeps the encoder resident. It never blocks on a run.
    pub fn release(&self) -> Option<V> {
        let mut slot = match self.slot.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        let taken = slot.take();
        self.resident.store(false, Ordering::Release);
        taken
    }

    /// Whether an encoder is loaded now — in the slot, or held by a run in progress. Never blocks,
    /// so a run's own progress callback may call it.
    pub fn is_resident(&self) -> bool {
        self.resident.load(Ordering::Acquire)
    }

    /// How many times [`Self::run`] has loaded an encoder (successful loads only).
    pub fn loads(&self) -> usize {
        self.loads.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// An encoder that logs its own drop.
    struct Counted {
        id: usize,
        log: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.log.borrow_mut().push("drop");
        }
    }

    /// Loads [`Counted`] encoders and records drops and cleanups in one ordered log.
    struct Probe {
        log: Rc<RefCell<Vec<&'static str>>>,
        load_calls: usize,
    }

    impl Probe {
        fn new() -> Self {
            Self {
                log: Rc::new(RefCell::new(Vec::new())),
                load_calls: 0,
            }
        }

        fn load(&mut self) -> Result<Counted> {
            self.load_calls += 1;
            Ok(Counted {
                id: self.load_calls,
                log: self.log.clone(),
            })
        }

        fn count(&self, event: &str) -> usize {
            self.log.borrow().iter().filter(|e| **e == event).count()
        }

        /// A `cleanup` that logs itself.
        fn cleanup(&self) -> impl FnOnce() {
            let log = self.log.clone();
            move || log.borrow_mut().push("cleanup")
        }
    }

    fn encode(encoder: &Counted, _: &mut Probe) -> Result<usize> {
        Ok(encoder.id)
    }

    fn run_ok(resident: &ResidentEncoder<Counted>, probe: &mut Probe) -> usize {
        let cleanup = probe.cleanup();
        resident.run(probe, Probe::load, encode, cleanup).unwrap()
    }

    #[test]
    fn three_runs_load_once_reuse_the_same_encoder_and_clean_up_after_each() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        assert!(!resident.is_resident());
        for _ in 0..3 {
            assert_eq!(run_ok(&resident, &mut probe), 1);
        }
        assert_eq!(probe.load_calls, 1);
        assert_eq!(resident.loads(), 1);
        assert!(resident.is_resident());
        assert_eq!(
            *probe.log.borrow(),
            ["cleanup"; 3],
            "no drop while resident"
        );
    }

    #[test]
    fn release_and_drop_release_the_encoder_and_the_next_run_reloads() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        run_ok(&resident, &mut probe);
        drop(resident.release());
        assert_eq!(probe.count("drop"), 1);
        assert!(!resident.is_resident());
        assert!(resident.release().is_none(), "release is idempotent");
        assert_eq!(run_ok(&resident, &mut probe), 2);
        assert_eq!(resident.loads(), 2);
        drop(resident);
        assert_eq!(
            probe.count("drop"),
            2,
            "dropping the holder drops the encoder"
        );
    }

    #[test]
    fn a_failed_load_leaves_the_slot_empty_cleans_up_and_the_next_run_loads_cleanly() {
        let resident: ResidentEncoder<Counted> = ResidentEncoder::new();
        let mut probe = Probe::new();
        let cleanup = probe.cleanup();
        let e = resident
            .run(
                &mut probe,
                |_| Err(Error::Msg("no vae".into())),
                encode,
                cleanup,
            )
            .unwrap_err();
        assert!(e.to_string().contains("no vae"), "{e}");
        assert!(!resident.is_resident());
        assert_eq!(resident.loads(), 0);
        assert_eq!(probe.count("cleanup"), 1, "a failed load still cleans up");
        assert_eq!(run_ok(&resident, &mut probe), 1);
        assert_eq!(resident.loads(), 1);
    }

    #[test]
    fn cancellation_and_request_local_errors_keep_the_encoder_resident() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        for error in [Error::Canceled, Error::Msg("bad source".into())] {
            let cleanup = probe.cleanup();
            let r: Result<usize> =
                resident.run(&mut probe, Probe::load, move |_, _| Err(error), cleanup);
            assert!(r.is_err());
            assert!(resident.is_resident());
        }
        assert_eq!(run_ok(&resident, &mut probe), 1);
        assert_eq!(resident.loads(), 1);
        assert_eq!(*probe.log.borrow(), ["cleanup"; 3]);
    }

    #[test]
    fn poisoned_errors_evict_the_encoder_skip_cleanup_and_the_process_class_skips_its_destructor() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        let cleanup = probe.cleanup();
        let r: Result<()> = resident.run(
            &mut probe,
            Probe::load,
            |_, _| Err(Error::ProviderPoisoned("wedged".into())),
            cleanup,
        );
        assert!(r.is_err());
        assert!(!resident.is_resident());
        assert_eq!(
            *probe.log.borrow(),
            ["drop"],
            "provider poison drops, no cleanup"
        );

        let cleanup = probe.cleanup();
        let r: Result<()> = resident.run(
            &mut probe,
            Probe::load,
            |_, _| Err(Error::ProcessPoisoned("device lost".into())),
            cleanup,
        );
        assert!(r.is_err());
        assert!(!resident.is_resident());
        assert_eq!(
            *probe.log.borrow(),
            ["drop"],
            "process poison never runs the destructor or the cleanup"
        );

        let cleanup = probe.cleanup();
        let r: Result<usize> = resident.run(
            &mut probe,
            |_| Err(Error::ProcessPoisoned("device lost".into())),
            encode,
            cleanup,
        );
        assert!(r.is_err());
        assert_eq!(
            probe.count("cleanup"),
            0,
            "a poisoned load skips cleanup too"
        );
        assert_eq!(run_ok(&resident, &mut probe), 3);
    }

    #[test]
    fn a_panicking_run_drops_the_encoder_then_cleans_up_and_the_next_run_reloads() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        run_ok(&resident, &mut probe);
        probe.log.borrow_mut().clear();
        let cleanup = probe.cleanup();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> =
                resident.run(&mut probe, Probe::load, |_, _| panic!("encode"), cleanup);
        }));
        assert!(panicked.is_err());
        assert_eq!(
            *probe.log.borrow(),
            ["drop", "cleanup"],
            "the backend release runs after the encoder drops during unwind"
        );
        assert!(!resident.is_resident());
        assert_eq!(run_ok(&resident, &mut probe), 2);
    }

    /// A progress callback that queries or releases the encoder mid-run must not deadlock: the
    /// query never locks and a release while busy takes nothing.
    #[test]
    fn callbacks_that_query_or_release_mid_run_do_not_deadlock() {
        let resident = ResidentEncoder::new();
        let seen = Cell::new((true, true));
        let mut probe = Probe::new();
        let r = resident.run(
            &mut probe,
            |p| {
                seen.set((resident.is_resident(), resident.release().is_some()));
                p.load()
            },
            |encoder, _| {
                assert!(resident.is_resident(), "held by the run");
                assert!(resident.release().is_none(), "busy: a run holds it");
                Ok(encoder.id)
            },
            || {},
        );
        assert_eq!(r.unwrap(), 1);
        assert_eq!(
            seen.get(),
            (false, false),
            "nothing loaded yet while loading"
        );
        assert!(resident.is_resident(), "the busy release took nothing");
        assert!(resident.release().is_some(), "idle again: release takes it");
    }
}
