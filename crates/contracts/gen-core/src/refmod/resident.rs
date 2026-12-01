//! The encoder a loaded [`RefModExtractor`](super::RefModExtractor) keeps resident across
//! `extract` calls (SW-6061).
//!
//! A batch of compatible RefMod jobs holds one extractor and runs every item through it, so the
//! VAE encode half must load once and stay resident until the extractor is dropped — not reload
//! per call. [`ResidentEncoder`] owns that state machine for both engines; the engines supply only
//! the load and the encode, and run their device-memory release after [`ResidentEncoder::release`]
//! hands the encoder back for dropping.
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
//! * [`ResidentEncoder::release`] (and dropping the [`ResidentEncoder`]) releases it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::{ErrorClass, Result};

/// One lazily loaded encoder, kept between calls on `&self` and released on demand or on drop.
///
/// No `Send`/`Sync` bound on `V`, matching [`RefModExtractor`](super::RefModExtractor): an MLX
/// encoder holds non-`Send` arrays.
#[derive(Debug)]
pub struct ResidentEncoder<V> {
    slot: Mutex<Option<V>>,
    loads: AtomicUsize,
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
            loads: AtomicUsize::new(0),
        }
    }

    /// The slot, recovered after a panic in an earlier run. A panicking run has already dropped
    /// the encoder it took out of the slot (see [`Self::run`]), so the recovered slot is empty.
    fn lock(&self) -> MutexGuard<'_, Option<V>> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `work` against the resident encoder, loading it with `load` first when none is
    /// resident. `ctx` is handed to whichever of the two runs, so both can report progress through
    /// one callback.
    ///
    /// Runs are serialized: a second caller waits for the first to finish rather than loading a
    /// second encoder.
    pub fn run<C: ?Sized, T>(
        &self,
        ctx: &mut C,
        load: impl FnOnce(&mut C) -> Result<V>,
        work: impl FnOnce(&V, &mut C) -> Result<T>,
    ) -> Result<T> {
        let mut slot = self.lock();
        // Taken out for the run: if `work` panics, the encoder drops during unwind and the slot is
        // left empty instead of holding state the panic interrupted.
        let encoder = match slot.take() {
            Some(encoder) => encoder,
            None => {
                let encoder = load(ctx)?;
                self.loads.fetch_add(1, Ordering::Relaxed);
                encoder
            }
        };
        let result = work(&encoder, ctx);
        match result.as_ref().err().map(crate::Error::error_class) {
            None | Some(ErrorClass::RequestLocal) => *slot = Some(encoder),
            Some(ErrorClass::ProviderPoisoned) => drop(encoder),
            Some(ErrorClass::ProcessPoisoned) => std::mem::forget(encoder),
        }
        result
    }

    /// Take the resident encoder out, if any, for the caller to drop before releasing device
    /// memory. The next [`Self::run`] loads again.
    pub fn release(&self) -> Option<V> {
        self.lock().take()
    }

    /// Whether an encoder is resident now.
    pub fn is_resident(&self) -> bool {
        self.lock().is_some()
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
    use std::cell::Cell;
    use std::rc::Rc;

    /// An encoder that counts its own drops.
    struct Counted {
        id: usize,
        drops: Rc<Cell<usize>>,
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    struct Probe {
        drops: Rc<Cell<usize>>,
        load_calls: usize,
    }

    impl Probe {
        fn new() -> Self {
            Self {
                drops: Rc::new(Cell::new(0)),
                load_calls: 0,
            }
        }

        fn load(&mut self) -> Result<Counted> {
            self.load_calls += 1;
            Ok(Counted {
                id: self.load_calls,
                drops: self.drops.clone(),
            })
        }
    }

    fn encode(encoder: &Counted, _: &mut Probe) -> Result<usize> {
        Ok(encoder.id)
    }

    #[test]
    fn three_runs_load_once_and_reuse_the_same_encoder() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        assert!(!resident.is_resident());
        for _ in 0..3 {
            assert_eq!(resident.run(&mut probe, Probe::load, encode).unwrap(), 1);
        }
        assert_eq!(probe.load_calls, 1);
        assert_eq!(resident.loads(), 1);
        assert!(resident.is_resident());
        assert_eq!(probe.drops.get(), 0, "nothing released while resident");
    }

    #[test]
    fn release_and_drop_release_the_encoder_and_the_next_run_reloads() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        resident.run(&mut probe, Probe::load, encode).unwrap();
        drop(resident.release());
        assert_eq!(probe.drops.get(), 1);
        assert!(!resident.is_resident());
        assert!(resident.release().is_none(), "release is idempotent");
        assert_eq!(resident.run(&mut probe, Probe::load, encode).unwrap(), 2);
        assert_eq!(resident.loads(), 2);
        drop(resident);
        assert_eq!(
            probe.drops.get(),
            2,
            "dropping the holder drops the encoder"
        );
    }

    #[test]
    fn a_failed_load_leaves_the_slot_empty_and_the_next_run_loads_cleanly() {
        let resident: ResidentEncoder<Counted> = ResidentEncoder::new();
        let mut probe = Probe::new();
        let e = resident
            .run(&mut probe, |_| Err(Error::Msg("no vae".into())), encode)
            .unwrap_err();
        assert!(e.to_string().contains("no vae"), "{e}");
        assert!(!resident.is_resident());
        assert_eq!(resident.loads(), 0);
        assert_eq!(resident.run(&mut probe, Probe::load, encode).unwrap(), 1);
        assert_eq!(resident.loads(), 1);
    }

    #[test]
    fn cancellation_and_request_local_errors_keep_the_encoder_resident() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        for error in [Error::Canceled, Error::Msg("bad source".into())] {
            let r: Result<usize> = resident.run(&mut probe, Probe::load, move |_, _| Err(error));
            assert!(r.is_err());
            assert!(resident.is_resident());
        }
        assert_eq!(resident.run(&mut probe, Probe::load, encode).unwrap(), 1);
        assert_eq!(resident.loads(), 1);
        assert_eq!(probe.drops.get(), 0);
    }

    #[test]
    fn poisoned_errors_evict_the_encoder_and_the_process_class_skips_its_destructor() {
        let resident = ResidentEncoder::new();
        let mut probe = Probe::new();
        let r: Result<()> = resident.run(&mut probe, Probe::load, |_, _| {
            Err(Error::ProviderPoisoned("wedged".into()))
        });
        assert!(r.is_err());
        assert!(!resident.is_resident());
        assert_eq!(probe.drops.get(), 1, "provider poison drops the encoder");

        let r: Result<()> = resident.run(&mut probe, Probe::load, |_, _| {
            Err(Error::ProcessPoisoned("device lost".into()))
        });
        assert!(r.is_err());
        assert!(!resident.is_resident());
        assert_eq!(
            probe.drops.get(),
            1,
            "process poison never runs the destructor"
        );
        assert_eq!(resident.run(&mut probe, Probe::load, encode).unwrap(), 3);
    }

    #[test]
    fn a_panicking_run_drops_the_encoder_and_the_next_run_reloads() {
        let resident = ResidentEncoder::new();
        let drops = Rc::new(Cell::new(0));
        let mut probe = Probe {
            drops: drops.clone(),
            load_calls: 0,
        };
        resident.run(&mut probe, Probe::load, encode).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = resident.run(&mut probe, Probe::load, |_, _| panic!("encode"));
        }));
        assert!(panicked.is_err());
        assert_eq!(drops.get(), 1);
        assert!(!resident.is_resident());
        assert_eq!(resident.run(&mut probe, Probe::load, encode).unwrap(), 2);
    }
}
