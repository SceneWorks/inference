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
    if tick() {
        return Err(Error::Canceled);
    }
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

#[cfg(test)]
thread_local! {
    static CHECKS_LEFT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Whether the check that asks is past the ones that [`cancelled_after`] allows.
#[cfg(test)]
fn tick() -> bool {
    let left = CHECKS_LEFT.get().map(|n| n.saturating_sub(1));
    CHECKS_LEFT.set(left);
    left == Some(0)
}

/// Run `f` as if its request were cancelled after `checks` checks of this thread. Returns whether one of
/// them saw it.
#[cfg(test)]
pub(crate) fn cancelled_after<T>(checks: usize, f: impl FnOnce() -> T) -> (T, bool) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            CHECKS_LEFT.set(None);
        }
    }
    let _clear = Clear;
    // One more than allowed, so that zero is left only after a check has seen the cancellation.
    CHECKS_LEFT.set(Some(checks + 1));
    let out = f();
    (out, CHECKS_LEFT.get() == Some(0))
}
