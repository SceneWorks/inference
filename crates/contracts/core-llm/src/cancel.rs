//! Cooperative cancellation.
//!
//! Cancellation rides *in-band* on the request ([`TextLlmRequest::cancel`](crate::TextLlmRequest))
//! rather than as a separate argument. The contract: a provider handed an already-cancelled request
//! must return [`Error::Canceled`](crate::Error::Canceled) **before** running inference; a cancel
//! that trips mid-stream stops promptly, and a text LLM that has already emitted tokens may return
//! a partial [`TextLlmOutput`](crate::TextLlmOutput) marked
//! [`FinishReason::Cancelled`](crate::FinishReason::Cancelled).

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A cheap, clonable, thread-safe cancellation flag shared between a caller and a provider.
#[derive(Clone, Default, Debug)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    /// A fresh, un-cancelled flag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adopt a caller-owned flag. Media-to-LLM pre-generation stages share the same atomic
    /// rather than forwarding cancellation only when a streamed token arrives (sc-26238).
    /// This lets an engine observe a cancel during prefill as well as during decoding.
    pub fn from_arc(flag: Arc<AtomicBool>) -> Self {
        Self(flag)
    }

    /// The underlying atomic token, so a caller can bridge or share the same flag with another
    /// contract (such as `gen_core::CancelFlag`) without a forwarding hop. The inverse of
    /// [`from_arc`](Self::from_arc).
    pub fn as_arc(&self) -> &Arc<AtomicBool> {
        &self.0
    }

    /// Request cancellation.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    /// Return `Err(crate::Error::Canceled)` when cancellation has been requested, or `Ok(())`.
    #[inline]
    pub fn check(&self) -> crate::Result<()> {
        if self.is_cancelled() {
            Err(crate::Error::Canceled)
        } else {
            Ok(())
        }
    }

    /// Return `Err(err())` when cancellation has been requested, or `Ok(())`.
    #[inline]
    pub fn check_or<E>(&self, err: impl FnOnce() -> E) -> std::result::Result<(), E> {
        if self.is_cancelled() {
            Err(err())
        } else {
            Ok(())
        }
    }

    /// Clear the flag for reuse.
    pub fn reset(&self) {
        self.0.store(false, Ordering::SeqCst);
    }

    /// Share this cancellation token with an LLM request or load spec (zero allocation, same
    /// atomic). Retained for source compatibility with callers migrating from the former
    /// `gen_core::CancelFlag` wrapper, which is now this same type.
    pub fn to_llm(&self) -> Self {
        self.clone()
    }
}

impl From<&CancelFlag> for CancelFlag {
    fn from(flag: &CancelFlag) -> Self {
        flag.clone()
    }
}

thread_local! {
    static ACTIVE_LOAD_CANCEL: RefCell<Option<CancelFlag>> = const { RefCell::new(None) };
}

/// Thread-bound installation guard for load-time cooperative cancellation (`XL-2` axis 1).
///
/// Installing `None` isolates a nested load from any enclosing request's flag; dropping restores
/// the previous flag even during unwinding.
#[must_use]
pub struct LoadCancelGuard {
    previous: Option<CancelFlag>,
    _thread_bound: PhantomData<Rc<()>>,
}

impl Drop for LoadCancelGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        ACTIVE_LOAD_CANCEL.with(|slot| {
            slot.replace(previous);
        });
    }
}

/// Install an optional [`CancelFlag`] for synchronous weight-loading work on the current thread.
pub fn install_load_cancel(cancel: Option<CancelFlag>) -> LoadCancelGuard {
    let previous = ACTIVE_LOAD_CANCEL.with(|slot| slot.replace(cancel));
    LoadCancelGuard {
        previous,
        _thread_bound: PhantomData,
    }
}

/// Return the currently installed thread-local load cancellation flag, if any.
pub fn active_load_cancel() -> Option<CancelFlag> {
    ACTIVE_LOAD_CANCEL.with(|slot| slot.borrow().clone())
}

/// Return `Err(crate::Error::Canceled)` when the currently installed load cancellation flag is set.
#[inline]
pub fn check_load_canceled() -> crate::Result<()> {
    ACTIVE_LOAD_CANCEL.with(|slot| {
        if let Some(flag) = slot.borrow().as_ref() {
            flag.check()
        } else {
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adopted_atomic_is_shared_before_any_stream_event() {
        let atomic = Arc::new(AtomicBool::new(false));
        let flag = CancelFlag::from_arc(atomic.clone());
        assert!(Arc::ptr_eq(flag.as_arc(), &atomic));
        assert!(flag.check().is_ok());
        atomic.store(true, Ordering::SeqCst);
        assert!(flag.is_cancelled());
        assert!(matches!(flag.check(), Err(crate::Error::Canceled)));
        assert_eq!(flag.check_or(|| "stopped"), Err("stopped"));
        flag.reset();
        assert!(!atomic.load(Ordering::SeqCst));
        assert!(flag.check().is_ok());
        flag.cancel();
        assert!(atomic.load(Ordering::SeqCst));
        assert!(matches!(flag.check(), Err(crate::Error::Canceled)));
    }

    #[test]
    fn clones_share_state() {
        let a = CancelFlag::new();
        let b = a.clone();
        assert!(!a.is_cancelled());
        b.cancel();
        assert!(a.is_cancelled());
        a.reset();
        assert!(!b.is_cancelled());
    }
}
