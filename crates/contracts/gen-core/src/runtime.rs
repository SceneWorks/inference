//! Shared load/exec types used by both [`Generator`](crate::generator::Generator) and
//! [`Transform`](crate::transform::Transform): where weights come from, quantization +
//! precision knobs, adapter specs, cooperative cancellation, and progress events.

#[cfg(test)]
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(test)]
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
#[cfg(test)]
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

#[cfg(test)]
use sha2::{Digest, Sha256};

#[cfg(target_vendor = "apple")]
#[path = "runtime_clone.rs"]
mod bounded_clone_laws;

/// Current-thread full-content hash count for regression tests that must prove a path does not
/// acquire an [`ArtifactSeal`]. This is test instrumentation only and is not artifact identity.
#[cfg(test)]
pub(crate) fn test_full_hash_work_count() -> usize {
    core_llm::seal::test_full_hash_work_count()
}

use crate::memory_strategy::{
    MemoryBackend, MemoryDecodeGeometryPolicy, MemoryDecodeQualityRuntimeIdentity,
    MemoryNumericTier,
};

mod source;
pub use source::*;

mod produced;
pub use produced::*;
mod seal;
pub use seal::*;

mod quant;
pub use quant::*;

mod load_spec;
pub use load_spec::*;

mod adapters;
pub use adapters::*;

mod sinks;
pub use sinks::*;

#[cfg(test)]
mod tests;
