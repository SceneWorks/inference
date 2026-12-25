//! Cooperative cancellation.
//!
//! Re-exported from the backend-neutral contract crate so the engine and the contract share a
//! single cancellation type — a provider can hand a request's `CancelFlag` straight to the decode
//! loop with no bridging.

pub use core_llm::CancelFlag;

use std::cell::RefCell;

use crate::error::{Error, Result};

thread_local! {
    static PREFILL_CANCEL: RefCell<Option<CancelFlag>> = const { RefCell::new(None) };
}

/// Until the returned guard drops, a prompt this thread prefills in pieces stops between two of
/// them once `flag` is set ([`check_prefill`]).
#[must_use]
pub(crate) fn watch_prefill(flag: &CancelFlag) -> impl Drop {
    struct Restore(Option<CancelFlag>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL_CANCEL.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    Restore(PREFILL_CANCEL.with(|c| c.borrow_mut().replace(flag.clone())))
}

/// [`Error::Canceled`] once the request this thread prefills for is cancelled.
pub(crate) fn check_prefill() -> Result<()> {
    #[cfg(test)]
    waits::note();
    let cancelled = PREFILL_CANCEL.with(|c| c.borrow().as_ref().is_some_and(|f| f.is_cancelled()));
    if cancelled {
        return Err(Error::Canceled);
    }
    Ok(())
}

/// Let a component staged during prefill use the same cancellation checks
/// as a resident load, including per-shard reads and GPU verification batches.
pub(crate) fn prefill_load() -> Result<Option<core_llm::LoadCancelGuard>> {
    check_prefill()?;
    core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
    let request = PREFILL_CANCEL.with(|c| c.borrow().clone());
    Ok(request.map(|flag| core_llm::install_load_cancel(Some(flag))))
}

/// The longest time between two checks of a prefill, which is how long a cancelled one can go on.
#[cfg(test)]
pub(crate) mod waits {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    thread_local! {
        static LAST: Cell<Option<(Instant, Duration)>> = const { Cell::new(None) };
    }

    pub(super) fn note() {
        if let Some((last, longest)) = LAST.get() {
            LAST.set(Some((Instant::now(), longest.max(last.elapsed()))));
        }
    }

    #[cfg(feature = "model-inference-proof")]
    pub(crate) fn longest<T>(f: impl FnOnce() -> T) -> (T, Duration) {
        LAST.set(Some((Instant::now(), Duration::ZERO)));
        let out = f();
        note();
        let (_, longest) = LAST.take().expect("the clock runs");
        (out, longest)
    }
}
