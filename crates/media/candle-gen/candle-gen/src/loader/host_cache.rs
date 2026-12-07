//! Opt-in, generator-owned source buffers for phase-staged models. Cached bytes are anonymous
//! host allocations, not file mappings or device tensors. Shared loaders and tensor conversion
//! remain unchanged; a cache hit only substitutes the immutable backing bytes.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use crate::gen_core::{CancelFlag, LoadActivityContext, LoadActivityPhase, ResolvedFileIdentity};
use candle_core::safetensors::MmapedSafetensors;

const READ_CHUNK: usize = 8 << 20;
const HOST_RESERVE: u64 = 4 << 30;

type Buffer = Arc<Vec<u8>>;

struct Entry {
    identity: ResolvedFileIdentity,
    bytes: Buffer,
}

#[derive(Default)]
struct State {
    entries: HashMap<PathBuf, Entry>,
    bytes: u64,
}

/// A bounded checkpoint cache. Clones share ownership; dropping the final owner releases RAM.
/// Providers enter a request scope only for paths that should retain host weights. Other loads
/// continue to use mmap. The limit bounds retained source bytes independently of GPU admission.
#[derive(Clone)]
pub struct HostWeightCache {
    state: Arc<Mutex<State>>,
    limit: u64,
}

impl HostWeightCache {
    pub fn new(byte_limit: u64) -> Self {
        Self {
            state: Arc::default(),
            limit: byte_limit,
        }
    }

    pub fn clear(&self) {
        *crate::lock_recover(&self.state) = State::default();
    }

    /// Install this cache only on the calling generation thread. Nested scopes restore their
    /// predecessor even after errors or unwinding; no process-global model lifetime is introduced.
    pub fn enter(&self, cancel: &CancelFlag) -> HostWeightScope {
        let previous = ACTIVE.with(|active| active.replace(Some((self.clone(), cancel.clone()))));
        HostWeightScope {
            previous,
            _thread: PhantomData,
        }
    }

    #[cfg(test)]
    fn buffer_with_available(
        &self,
        path: &Path,
        cancel: &CancelFlag,
        available: impl FnMut() -> Option<u64>,
    ) -> candle_core::Result<Option<Buffer>> {
        self.buffers_with_available(&[path], cancel, available)
            .map(|buffers| buffers.map(|mut buffers| buffers.remove(0)))
    }

    fn buffers_with_available<P: AsRef<Path>>(
        &self,
        paths: &[P],
        cancel: &CancelFlag,
        mut available: impl FnMut() -> Option<u64>,
    ) -> candle_core::Result<Option<Vec<Buffer>>> {
        cancel.check_or(|| candle_core::Error::Msg("host weight cache load cancelled".into()))?;
        let sources = paths
            .iter()
            .map(|path| {
                let path = path.as_ref().to_owned();
                ResolvedFileIdentity::capture(&path).map(|identity| (path, identity))
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        let mut state = crate::lock_recover(&self.state);
        let mut missing = HashSet::new();
        let mut required = 0u64;
        for (path, identity) in &sources {
            if state
                .entries
                .get(path)
                .is_some_and(|entry| entry.identity != *identity)
            {
                let old = state.entries.remove(path).expect("the stale entry exists");
                state.bytes = state.bytes.saturating_sub(old.bytes.len() as u64);
            }
            if !state.entries.contains_key(path) && missing.insert(path.clone()) {
                let Some(total) = required.checked_add(identity.fingerprint.size) else {
                    return Ok(None);
                };
                required = total;
            }
        }
        // Admission covers the complete shard set. A prefix must not consume the budget if the
        // shared loader will have to mmap the whole component anyway.
        if required > self.limit.saturating_sub(state.bytes)
            || (required > 0
                && available().is_none_or(|free| required.saturating_add(HOST_RESERVE) > free))
        {
            tracing::debug!(
                event = "host_weight_cache_bypass",
                bytes = required,
                cached_bytes = state.bytes
            );
            return Ok(None);
        }
        // Publish new buffers together only after every shard has loaded. If RAM availability
        // changes, allocation fails, or a read is cancelled, dropping `pending` rolls back the
        // population while preserving entries already serving other loads.
        let mut pending: HashMap<PathBuf, Entry> = HashMap::new();
        let mut buffers = Vec::with_capacity(paths.len());
        let mut remaining = required;
        for (path, identity) in sources {
            cancel
                .check_or(|| candle_core::Error::Msg("host weight cache load cancelled".into()))?;
            if let Some(entry) = state.entries.get(&path).or_else(|| pending.get(&path)) {
                tracing::debug!(event = "host_weight_cache_hit", bytes = entry.bytes.len());
                buffers.push(entry.bytes.clone());
                continue;
            }
            if available().is_none_or(|free| remaining.saturating_add(HOST_RESERVE) > free) {
                return Ok(None);
            }
            let Some(bytes) = read_source(&path, &identity, cancel)? else {
                return Ok(None);
            };
            remaining -= identity.fingerprint.size;
            buffers.push(bytes.clone());
            pending.insert(path, Entry { identity, bytes });
        }
        for (path, entry) in pending {
            let size = entry.bytes.len() as u64;
            state.bytes += size;
            state.entries.insert(path, entry);
            tracing::info!(
                event = "host_weight_cache_populated",
                bytes = size,
                cached_bytes = state.bytes
            );
        }
        Ok(Some(buffers))
    }
}

fn read_source(
    path: &Path,
    identity: &ResolvedFileIdentity,
    cancel: &CancelFlag,
) -> candle_core::Result<Option<Buffer>> {
    let size = identity.fingerprint.size;
    let len = usize::try_from(size).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(len).is_err() {
        return Ok(None);
    }
    let mut file = std::fs::File::open(path)?;
    let context = LoadActivityContext::capture();
    context.register_files([(path.to_owned(), size)]);
    context.reset_file(path);
    let progress = context.file_with_bytes(LoadActivityPhase::Loading, path, Some(size), 0);
    while bytes.len() < len {
        cancel.check_or(|| candle_core::Error::Msg("host weight cache load cancelled".into()))?;
        let start = bytes.len();
        let end = start.saturating_add(READ_CHUNK).min(len);
        bytes.resize(end, 0);
        file.read_exact(&mut bytes[start..])?;
        progress.update(end as u64);
    }
    cancel.check_or(|| candle_core::Error::Msg("host weight cache load cancelled".into()))?;
    if ResolvedFileIdentity::capture(path)? != *identity {
        candle_core::bail!("checkpoint changed while filling the host weight cache")
    }
    // Validate before publishing. A corrupt/partial file must never become a warm hit.
    let bytes = Arc::new(bytes);
    MmapedSafetensors::from_shared_buffers([Ok(bytes.clone())])?;
    Ok(Some(bytes))
}

thread_local! {
    static ACTIVE: RefCell<Option<(HostWeightCache, CancelFlag)>> = const { RefCell::new(None) };
}

/// A thread-bound scope; it cannot be moved to another thread and restore the wrong TLS slot.
pub struct HostWeightScope {
    previous: Option<(HostWeightCache, CancelFlag)>,
    _thread: PhantomData<Rc<()>>,
}
impl Drop for HostWeightScope {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.replace(self.previous.take()));
    }
}

pub(super) fn load_active<P: AsRef<Path>>(
    files: &[P],
) -> candle_core::Result<Option<MmapedSafetensors>> {
    let active = ACTIVE.with(|active| active.borrow().clone());
    let Some((cache, cancel)) = active else {
        return Ok(None);
    };
    let Some(buffers) = cache.buffers_with_available(
        files,
        &cancel,
        crate::gen_core::core_llm::available_host_memory_bytes,
    )?
    else {
        return Ok(None);
    };
    let mut source = MmapedSafetensors::from_shared_buffers(buffers.into_iter().map(Ok))?;
    source.bind_source_paths(
        &files
            .iter()
            .map(|p| p.as_ref().to_owned())
            .collect::<Vec<_>>(),
    );
    source.track_buffer_reads();
    Ok(Some(source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn fixture(path: &Path, value: f32) {
        candle_core::safetensors::save(
            &HashMap::from([("w", Tensor::new(&[value], &Device::Cpu).unwrap())]),
            path,
        )
        .unwrap();
    }
    fn read(cache: &HostWeightCache, path: &Path) -> Option<Buffer> {
        cache
            .buffer_with_available(path, &CancelFlag::new(), || Some(u64::MAX))
            .unwrap()
    }

    #[test]
    fn reuses_all_phase_buffers_and_releases_them_with_the_generator_owner() {
        let temp = tempfile::tempdir().unwrap();
        let cache = HostWeightCache::new(1 << 20);
        let mut sources = Vec::new();
        for component in ["conditioner", "dit", "decoder"] {
            let path = temp.path().join(component);
            fixture(&path, 1.25);
            let first = read(&cache, &path).unwrap();
            assert!(Arc::ptr_eq(&first, &read(&cache, &path).unwrap()));
            let source = MmapedSafetensors::from_shared_buffers([Ok(first.clone())]).unwrap();
            assert_eq!(
                source
                    .load("w", &Device::Cpu)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                [1.25]
            );
            sources.push(Arc::downgrade(&first));
        }
        drop(cache);
        assert!(sources.iter().all(|source| source.upgrade().is_none()));
    }

    #[test]
    fn shared_backing_survives_owner_eviction_and_reports_warm_transfer_progress() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("weights");
        fixture(&path, 1.25);
        let cache = HostWeightCache::new(1 << 20);
        let buffer = read(&cache, &path).unwrap();
        let weak = Arc::downgrade(&buffer);
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let _observer = crate::gen_core::LoadActivityObserver::new(move |event| {
            crate::lock_recover(&sink).push(event);
        });
        let scope = cache.enter(&CancelFlag::new());
        let source = load_active(&[&path]).unwrap().unwrap();
        drop(scope);
        drop(buffer);
        drop(cache);
        assert!(
            weak.upgrade().is_some(),
            "the phase owns its shared backing"
        );
        assert_eq!(
            source
                .load("w", &Device::Cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [1.25]
        );
        assert!(crate::lock_recover(&events)
            .iter()
            .flatten()
            .any(|event| event.bytes_read >= 4));
        drop(source);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn changed_source_replaces_old_bytes_and_failed_reads_are_not_cached() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("weights");
        let replacement = temp.path().join("replacement");
        let cache = HostWeightCache::new(1 << 20);
        fixture(&path, 1.0);
        let first = read(&cache, &path).unwrap();
        fixture(&replacement, 2.0);
        std::fs::remove_file(&path).unwrap();
        std::fs::rename(&replacement, &path).unwrap();
        let second = read(&cache, &path).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        let source = MmapedSafetensors::from_shared_buffers([Ok(second)]).unwrap();
        assert_eq!(
            source
                .load("w", &Device::Cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [2.0]
        );
        std::fs::write(&path, b"corrupt").unwrap();
        assert!(cache
            .buffer_with_available(&path, &CancelFlag::new(), || Some(u64::MAX))
            .is_err());
        assert!(crate::lock_recover(&cache.state).entries.is_empty());
    }

    #[test]
    fn budgets_and_cancelled_reads_fall_back_without_retaining_partial_buffers() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("weights");
        fixture(&path, 1.0);
        assert!(read(&HostWeightCache::new(1), &path).is_none());
        let cache = HostWeightCache::new(1 << 20);
        assert!(cache
            .buffer_with_available(&path, &CancelFlag::new(), || Some(HOST_RESERVE))
            .unwrap()
            .is_none());
        let cancel = CancelFlag::new();
        cancel.cancel();
        assert!(cache
            .buffer_with_available(&path, &cancel, || Some(u64::MAX))
            .is_err());
        assert!(crate::lock_recover(&cache.state).entries.is_empty());
        let during_read = CancelFlag::new();
        assert!(cache
            .buffer_with_available(&path, &during_read, || {
                during_read.cancel();
                Some(u64::MAX)
            })
            .is_err());
        assert!(crate::lock_recover(&cache.state).entries.is_empty());
        assert!(
            read(&cache, &path).is_some(),
            "a cancelled population can retry"
        );
    }

    #[test]
    fn a_component_that_only_fits_shard_by_shard_retains_no_unused_prefix() {
        let temp = tempfile::tempdir().unwrap();
        let a = temp.path().join("a");
        let b = temp.path().join("b");
        let later = temp.path().join("later");
        for path in [&a, &b, &later] {
            fixture(path, 1.0);
        }
        let one_shard = std::fs::metadata(&a).unwrap().len();
        let cache = HostWeightCache::new(one_shard);
        assert!(cache
            .buffers_with_available(&[&a, &b], &CancelFlag::new(), || Some(u64::MAX))
            .unwrap()
            .is_none());
        assert!(crate::lock_recover(&cache.state).entries.is_empty());
        assert_eq!(crate::lock_recover(&cache.state).bytes, 0);
        assert!(
            read(&cache, &later).is_some(),
            "the rejected component leaves room for a later one"
        );

        let cache = HostWeightCache::new(2 * one_shard);
        assert!(cache
            .buffers_with_available(&[&a, &b], &CancelFlag::new(), || Some(
                HOST_RESERVE + one_shard
            ))
            .unwrap()
            .is_none());
        assert!(crate::lock_recover(&cache.state).entries.is_empty());
    }

    #[test]
    fn shrinking_headroom_rolls_back_population_and_preserves_existing_entries() {
        let temp = tempfile::tempdir().unwrap();
        let existing = temp.path().join("existing");
        let a = temp.path().join("a");
        let b = temp.path().join("b");
        for path in [&existing, &a, &b] {
            fixture(path, 1.0);
        }
        let cache = HostWeightCache::new(1 << 20);
        let retained = read(&cache, &existing).unwrap();
        let mut probes = 0;
        assert!(cache
            .buffers_with_available(&[&a, &b], &CancelFlag::new(), || {
                probes += 1;
                Some(if probes < 3 { u64::MAX } else { HOST_RESERVE })
            })
            .unwrap()
            .is_none());
        assert_eq!(probes, 3, "headroom shrank after the first shard loaded");
        let state = crate::lock_recover(&cache.state);
        assert_eq!(state.entries.len(), 1);
        assert!(Arc::ptr_eq(&retained, &state.entries[&existing].bytes));
        assert_eq!(state.bytes, retained.len() as u64);
        assert!(!state.entries.contains_key(&a));
        assert!(!state.entries.contains_key(&b));
        drop(state);
        assert!(cache
            .buffers_with_available(&[&a, &b], &CancelFlag::new(), || Some(u64::MAX))
            .unwrap()
            .is_some());
    }

    #[test]
    fn multi_shard_loads_share_payloads_and_enforce_duplicate_keys() {
        let temp = tempfile::tempdir().unwrap();
        let a = temp.path().join("a");
        let b = temp.path().join("b");
        fixture(&a, 1.0);
        candle_core::safetensors::save(
            &HashMap::from([("other", Tensor::new(&[2.0f32], &Device::Cpu).unwrap())]),
            &b,
        )
        .unwrap();
        let cache = HostWeightCache::new(1 << 20);
        let first = read(&cache, &a).unwrap();
        let second = read(&cache, &b).unwrap();
        let _scope = cache.enter(&CancelFlag::new());
        for _ in 0..2 {
            let weights = crate::Weights::from_files_filtered(
                &[&a, &b],
                &Device::Cpu,
                candle_core::DType::F32,
                &[""],
            )
            .unwrap();
            assert_eq!(
                weights.require("w").unwrap().to_vec1::<f32>().unwrap(),
                [1.0]
            );
            assert_eq!(
                weights.require("other").unwrap().to_vec1::<f32>().unwrap(),
                [2.0]
            );
        }
        assert!(Arc::ptr_eq(&first, &read(&cache, &a).unwrap()));
        assert!(Arc::ptr_eq(&second, &read(&cache, &b).unwrap()));
        assert!(
            crate::Weights::from_files(&[&a, &a], &Device::Cpu, candle_core::DType::F32).is_err()
        );
    }

    #[test]
    fn shared_loaders_keep_stored_precision_and_scope_isolation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("weights");
        let cpu = Device::Cpu;
        candle_core::safetensors::save(
            &HashMap::from([
                (
                    "projection.weight",
                    Tensor::new(&[0.5f32], &cpu)
                        .unwrap()
                        .to_dtype(candle_core::DType::BF16)
                        .unwrap(),
                ),
                ("head.weight", Tensor::new(&[1.0001f32], &cpu).unwrap()),
            ]),
            &path,
        )
        .unwrap();
        let cache = HostWeightCache::new(1 << 20);
        // Seed through an injected budget, then the real shared loaders hit the same buffers.
        let buffer = read(&cache, &path).unwrap();
        assert!(load_active(&[&path]).unwrap().is_none());
        {
            let _scope = cache.enter(&CancelFlag::new());
            let weights = crate::Weights::from_files_native_int8(&[&path], &cpu).unwrap();
            assert_eq!(
                weights.require("projection.weight").unwrap().dtype(),
                candle_core::DType::BF16
            );
            assert_eq!(
                weights
                    .require("head.weight")
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                [1.0001]
            );
            let weights = crate::Weights::from_files_filtered_host_packed(
                &[&path],
                &cpu,
                candle_core::DType::BF16,
                &["projection."],
            )
            .unwrap();
            assert!(!weights.contains("head.weight"));
            let other = HostWeightCache::new(0);
            {
                let _nested = other.enter(&CancelFlag::new());
                assert!(load_active(&[&path]).unwrap().is_none());
            }
            assert!(load_active(&[&path]).unwrap().is_some());
            assert!(Arc::ptr_eq(&buffer, &read(&cache, &path).unwrap()));
        }
        assert!(load_active(&[&path]).unwrap().is_none());
        cache.clear();
        assert!(crate::lock_recover(&cache.state).entries.is_empty());
    }
}
