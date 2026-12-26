//! The contract error type.
//!
//! Backend-neutral: it names no tensor library. The `Canceled` and `Unsupported` variants are kept
//! typed deliberately so consumers (and the conformance suite) can distinguish cancellation and a
//! capability gap from a generic failure — do not stringify those into [`Error::Msg`].

use std::path::{Path, PathBuf};

use thiserror::Error;

/// Exact, backend-neutral evidence for a request that ended because memory was short: admission
/// refused it before native allocation, or, with [`mid_request`](Self::mid_request), an allocation
/// failed after admission.
///
/// Candle returns the second kind for Glimmer with streamed layers when CUDA has no memory for an
/// allocation. The client has received nothing if that happens in the prefill. If it happens while
/// decoding, tokens may already have been sent, and a repeated request sends them again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestResourceExhausted {
    /// Actual prompt tokens after template rendering and visual expansion.
    pub prompt_tokens: usize,
    /// Requested generation budget.
    pub max_new_tokens: u32,
    /// Provider-advertised architectural context limit.
    pub max_context_tokens: usize,
    /// Checked native workspace estimate for this request.
    pub required_bytes: u64,
    /// Fresh observed capacity after applying the operational cap. With `mid_request` it is read
    /// after the failure and may exceed `required_bytes`: free memory can be in pieces that are too
    /// small, and other work can have returned memory since.
    pub available_bytes: u64,
    /// Whether a device allocation failed after admission. Any other limit, a full K/V cache at a
    /// decode step too, has `false`.
    pub mid_request: bool,
}

/// What a request shows whose memory ran out while it was running. It names no figures: the memory
/// that is free after the failure does not explain it.
const MID_REQUEST: &str = "the device ran out of memory while the request was running, after its memory estimate had been accepted; try again, close other programs that use the device, or reduce prompt/media length or max_new_tokens";

impl std::fmt::Display for RequestResourceExhausted {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.mid_request {
            return formatter.write_str(MID_REQUEST);
        }
        write!(
            formatter,
            "request requires an estimated {} bytes of native workspace but only {} bytes are available; reduce prompt/media length or max_new_tokens",
            self.required_bytes, self.available_bytes
        )
    }
}

/// A file of the loaded model that a request could not read: the drive holding it went away, or the
/// file was truncated, replaced or damaged after the model loaded (SW-7389). The request that needed
/// it ends with this error; the process and the other models it holds keep running, and a consumer
/// can tell the user which file to repair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileUnreadable {
    /// The file that could not be read.
    pub path: PathBuf,
    /// What the operating system reported. A file that ends early is
    /// [`UnexpectedEof`](std::io::ErrorKind::UnexpectedEof).
    pub kind: std::io::ErrorKind,
    /// Why, in words.
    pub reason: String,
}

impl FileUnreadable {
    /// Reading `path` failed with `error`.
    pub fn new(path: &Path, error: &std::io::Error) -> Self {
        let kind = error.kind();
        let reason = match kind {
            std::io::ErrorKind::UnexpectedEof => {
                "the file ends before the data the model reads from it; it was truncated or \
                 replaced after the model loaded"
                    .to_owned()
            }
            _ => error.to_string(),
        };
        Self {
            path: path.to_owned(),
            kind,
            reason,
        }
    }
}

impl FileUnreadable {
    /// `path` no longer names the file the model opened: it was removed, or replaced by another.
    pub fn removed(path: &Path) -> Self {
        Self {
            path: path.to_owned(),
            kind: std::io::ErrorKind::NotFound,
            reason: "the file was removed or replaced after the model loaded".to_owned(),
        }
    }
}

impl std::fmt::Display for FileUnreadable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "cannot read {}: {}",
            self.path.display(),
            self.reason
        )
    }
}

impl std::error::Error for FileUnreadable {}

/// A failed model load could not synchronize its actual native device or streams.
/// The embedding host must treat that device as unverified before reuse.
///
/// Returned through [`Error::Backend`]. Use [`Error::load_retirement_failure`] to inspect it.
#[derive(Debug, Error)]
#[error("model load failed: {load}; load device synchronization also failed: {synchronization}")]
pub struct LoadRetirementFailed {
    /// The primary load error, including any typed cancellation or admission refusal.
    #[source]
    pub load: Error,
    /// The first error returned while synchronizing the load device or streams.
    pub synchronization: Error,
}

/// Errors surfaced across the contract.
#[derive(Debug, Error)]
pub enum Error {
    /// A backend (tensor engine, transport, …) operation failed. Boxed so the contract names no
    /// concrete backend type.
    #[error("backend error: {0}")]
    Backend(Box<dyn std::error::Error + Send + Sync + 'static>),

    /// The model could not be loaded (missing file, bad checkpoint, unreadable config).
    #[error("model load error: {0}")]
    Load(String),

    /// The request was invalid for this provider (out-of-bounds knob, unsupported field, …).
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// An architecturally valid request exceeded the measured preallocation memory budget, or the
    /// memory ran out while it was running ([`RequestResourceExhausted::mid_request`]).
    #[error("{prefix}{0}", prefix = if .0.mid_request { "" } else { "invalid request: " })]
    RequestResourceExhausted(RequestResourceExhausted),

    /// A requested capability is genuinely unsupported (keep typed; do not stringify).
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Generation was cancelled before any output (keep typed; do not stringify).
    #[error("cancelled")]
    Canceled,

    /// Filesystem / IO failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// A file of the loaded model became unreadable while a request ran (keep typed; do not
    /// stringify): the request fails, the process does not.
    #[error("model file unreadable: {0}")]
    FileUnreadable(#[from] FileUnreadable),

    /// Anything else, with a human-readable message.
    #[error("{0}")]
    Msg(String),
}

/// Contract result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Run the native part of a load, synchronizing on failure after its partial tensors have dropped.
/// Keep the original error if synchronization succeeds. Successful loads need no extra barrier.
/// The fence also runs during a panic, when there is no result to carry its error.
pub fn with_load_failure_fence<T>(
    synchronize: impl FnOnce() -> Result<()>,
    load: impl FnOnce() -> Result<T>,
) -> Result<T> {
    struct Fence<F: FnOnce() -> Result<()>>(Option<F>);

    impl<F: FnOnce() -> Result<()>> Drop for Fence<F> {
        fn drop(&mut self) {
            if let Some(synchronize) = self.0.take() {
                if let Err(error) = synchronize() {
                    eprintln!("native load panicked and synchronization failed: {error}");
                }
            }
        }
    }

    let mut fence = Fence(Some(synchronize));
    let result = load();
    let synchronize = fence.0.take().expect("the load still owns its fence");
    result.map_err(|load| match synchronize() {
        Ok(()) => load,
        Err(synchronization) => Error::backend(LoadRetirementFailed {
            load,
            synchronization,
        }),
    })
}

impl Error {
    /// Return the two typed causes when synchronizing a failed native load also failed.
    pub fn load_retirement_failure(&self) -> Option<&LoadRetirementFailed> {
        match self {
            Self::Backend(error) => error.downcast_ref(),
            _ => None,
        }
    }

    /// Box a concrete backend error into [`Error::Backend`].
    pub fn backend<E: std::error::Error + Send + Sync + 'static>(e: E) -> Self {
        Error::Backend(Box::new(e))
    }
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error::Msg(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Error::Msg(s.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{with_load_failure_fence, Error, RequestResourceExhausted};
    use std::cell::Cell;

    struct PartialTensors<'a>(&'a Cell<bool>);
    impl Drop for PartialTensors<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    #[test]
    fn successful_load_does_not_run_the_failure_fence() {
        let result = with_load_failure_fence(|| panic!("successful load synchronized"), || Ok(42));
        assert!(matches!(result, Ok(42)));
    }

    #[test]
    fn healthy_load_failure_fence_preserves_original_typed_errors() {
        for load in [
            Error::Load("bad checkpoint".into()),
            Error::Canceled,
            crate::admit_load_memory(2, 1).unwrap_err(),
        ] {
            let original = std::mem::discriminant(&load);
            let message = load.to_string();
            let called = Cell::new(false);
            let error = with_load_failure_fence(
                || {
                    assert!(!called.replace(true), "device synchronized again");
                    Ok(())
                },
                || Err::<(), _>(load),
            )
            .unwrap_err();
            assert!(called.get());
            assert!(error.load_retirement_failure().is_none());
            assert_eq!(std::mem::discriminant(&error), original);
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn failed_load_fence_retains_both_errors_after_partial_tensors_drop() {
        for load in [Error::Load("bad checkpoint".into()), Error::Canceled] {
            let original = std::mem::discriminant(&load);
            let message = load.to_string();
            let dropped = Cell::new(false);
            let called = Cell::new(false);
            let error = with_load_failure_fence(
                || {
                    assert!(dropped.get(), "partial tensors still held");
                    assert!(!called.replace(true), "device synchronized again");
                    Err(Error::Io(std::io::Error::other("device lost")))
                },
                || {
                    let _partial = PartialTensors(&dropped);
                    Err::<(), _>(load)
                },
            )
            .unwrap_err();
            assert!(called.get());
            assert!(matches!(error, Error::Backend(_)));
            let failure = error.load_retirement_failure().unwrap();
            assert_eq!(
                std::error::Error::source(failure).unwrap().to_string(),
                message
            );
            assert_eq!(std::mem::discriminant(&failure.load), original);
            assert!(
                matches!(&failure.synchronization, Error::Io(e) if e.to_string() == "device lost")
            );
        }
    }

    #[test]
    fn a_shortage_of_an_admitted_request_is_not_called_invalid() {
        for available_bytes in [1, 100] {
            let refused = RequestResourceExhausted {
                prompt_tokens: 80,
                max_new_tokens: 16,
                max_context_tokens: 128,
                required_bytes: 50,
                available_bytes,
                mid_request: false,
            };
            let text = Error::RequestResourceExhausted(refused).to_string();
            assert!(text.starts_with("invalid request: request requires an estimated 50 bytes"));
            let short = RequestResourceExhausted {
                mid_request: true,
                ..refused
            };
            let text = Error::RequestResourceExhausted(short).to_string();
            assert!(text.starts_with("the device ran out of memory while the request was running"));
            // No figures, which could contradict it.
            assert!(!text.contains(|c: char| c.is_ascii_digit()), "{text}");
        }
    }

    #[test]
    fn panicking_load_fences_after_partial_drop_and_preserves_the_panic() {
        let dropped = Cell::new(false);
        let called = Cell::new(false);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_load_failure_fence::<()>(
                || {
                    assert!(dropped.get(), "partial tensors still held");
                    assert!(!called.replace(true), "device synchronized again");
                    Err(Error::Msg("injected synchronization failure".into()))
                },
                || {
                    let _partial = PartialTensors(&dropped);
                    panic!("original load panic");
                },
            )
        }))
        .unwrap_err();
        assert!(called.get());
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"original load panic"));
    }
}
