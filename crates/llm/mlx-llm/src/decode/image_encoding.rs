//! **Evidence only**: when a request's pictures are encoded. A request reports that as a part of its
//! prompt ([`core_llm::GenerationPhase::Prefilling`]), and a tool that measures what each takes has to
//! tell them apart.

use std::cell::Cell;

thread_local! {
    static OBSERVER: Cell<Option<fn(bool)>> = const { Cell::new(None) };
}

/// Call `observer` on this thread with `true` before a request's pictures are encoded, and with `false`
/// after. Qwen4 has computed them by then; another family computes them with the prompt.
pub fn observe(observer: Option<fn(bool)>) {
    OBSERVER.set(observer);
}

/// The encoding lasts until the returned value is dropped.
#[must_use]
pub(crate) fn begin() -> impl Drop {
    struct Encoding;
    impl Drop for Encoding {
        fn drop(&mut self) {
            tell(false);
        }
    }
    tell(true);
    Encoding
}

fn tell(running: bool) {
    if let Some(observer) = OBSERVER.get() {
        observer(running);
    }
}
