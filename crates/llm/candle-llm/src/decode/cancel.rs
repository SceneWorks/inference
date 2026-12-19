//! Cooperative cancellation.
//!
//! Re-exported from the backend-neutral contract crate so the engine and the contract share a single
//! cancellation type — a provider can hand a request's `CancelFlag` straight to the decode loop with
//! no bridging.

use std::cell::RefCell;

pub use core_llm::CancelFlag;

use crate::{Error, Result};

thread_local! {
    static PREFILLING: RefCell<Option<CancelFlag>> = const { RefCell::new(None) };
}

/// Restores the thread's previous flag when dropped ([`cancel_scope`]).
#[must_use = "the flag only applies while the scope is alive"]
pub(crate) struct CancelScope {
    previous: Option<CancelFlag>,
}

/// Make `cancel` the flag that a forward running a long prompt in pieces stops for
/// ([`check_canceled`]), for what the current thread runs until the returned scope drops.
pub(crate) fn cancel_scope(cancel: &CancelFlag) -> CancelScope {
    CancelScope {
        previous: PREFILLING.replace(Some(cancel.clone())),
    }
}

impl Drop for CancelScope {
    fn drop(&mut self) {
        PREFILLING.set(self.previous.take());
    }
}

/// Run a composed multimodal forward with cancellation checks at native chunk and layer boundaries.
pub fn with_cancel_scope<T>(cancel: &CancelFlag, forward: impl FnOnce() -> Result<T>) -> Result<T> {
    let _scope = cancel_scope(cancel);
    check_canceled()?;
    forward()
}

/// The active prefill request, for a layer runner that accepts an explicit cancellation flag.
pub(crate) fn current_cancel() -> Option<CancelFlag> {
    PREFILLING.with_borrow(Clone::clone)
}

/// [`Error::Canceled`] once the request this thread runs is canceled. Only for the places between
/// two pieces of one forward: a forward that fails leaves its cache unfinished, and a decode step,
/// which is one piece, ends a canceled request with what it generated.
pub(crate) fn check_canceled() -> Result<()> {
    PREFILLING.with_borrow(|flag| match flag {
        Some(flag) => flag.check_or(|| Error::Canceled),
        None => Ok(()),
    })
}
