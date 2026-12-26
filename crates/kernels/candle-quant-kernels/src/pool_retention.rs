//! When a device's memory pool keeps freed memory across device waits, when it reuses freed memory
//! without regard to how far the GPU is, and how much memory that leaves for others. `cuda_mempool` applies both to the CUDA driver, and the tests to a stand-in.
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Driver-free bytes and the idle part of what the pool holds, given as `(held, in use)`. `None`
/// when the counters contradict each other.
pub(crate) fn usable_bytes(driver_free: u64, total: u64, pool: Option<(u64, u64)>) -> Option<u64> {
    let (held, used) = pool.unwrap_or((0, 0));
    let free_and_held = driver_free.checked_add(held)?;
    if used > held || free_and_held > total {
        return None;
    }
    Some(free_and_held - used)
}

/// The driver calls that a scope makes on one device's pool.
pub(crate) trait Pool {
    fn device(&self) -> usize;
    fn threshold(&self) -> Option<u64>;
    fn set_threshold(&self, bytes: u64) -> bool;
    /// Wait for the device, so that memory freed before now can go back to the driver.
    fn synchronize(&self) -> bool;
    /// Whether the driver took the call.
    fn trim(&self) -> bool;
    /// Whether the pool looks for frees that the GPU has already reached.
    fn opportunistic(&self) -> Option<bool>;
    fn set_opportunistic(&self, on: bool) -> bool;
}

/// Hand back the memory that earlier work freed. A wait has to come first, because the driver keeps
/// memory whose last use it has not seen end. `false` when either call fails.
pub(crate) fn release_idle(pool: &impl Pool) -> bool {
    let waited = pool.synchronize();
    pool.trim() && waited
}

/// [`release_idle`], but trim only while no scope in `open` keeps the memory of this device: a request
/// that is running counts on it. `false` when nothing was handed back.
pub(crate) fn release_unkept(pool: &impl Pool, open: &Open) -> bool {
    let waited = pool.synchronize();
    // Locked until after the trim, so that no scope opens in between.
    let scopes = open.lock().unwrap_or_else(|e| e.into_inner());
    !scopes.contains_key(&pool.device()) && pool.trim() && waited
}

/// The open scopes of each device: how many, and the threshold that the first one found.
pub(crate) type Open = Mutex<BTreeMap<usize, (usize, u64)>>;

pub(crate) struct Retention<P: Pool> {
    pool: P,
    open: &'static Open,
    poisoned: bool,
}

impl<P: Pool> Retention<P> {
    /// `None`, with nothing changed, when the driver refuses.
    pub(crate) fn begin(pool: P, open: &'static Open) -> Option<Self> {
        let mut scopes = open.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((count, _)) = scopes.get_mut(&pool.device()) {
            *count += 1;
        } else {
            let found = pool.threshold()?;
            // Hand back what earlier phases freed, or the scope would hold their pages as well.
            if !pool.synchronize() || !pool.set_threshold(u64::MAX) {
                return None;
            }
            scopes.insert(pool.device(), (1, found));
        }
        drop(scopes);
        Some(Self {
            pool,
            open,
            poisoned: false,
        })
    }

    /// End the scope after a poison error: the threshold is restored, but nothing waits on the
    /// device (`PIPE-15`).
    pub(crate) fn abandon(mut self) {
        self.poisoned = true;
    }
}

impl<P: Pool> Drop for Retention<P> {
    fn drop(&mut self) {
        if !self.poisoned {
            // Frees are ordered by stream, and scopes can use different ones. Each waits for its
            // own while it still counts, so that the last one can hand everything back.
            self.pool.synchronize();
        }
        let mut scopes = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let Some((count, found)) = scopes.get_mut(&self.pool.device()) else {
            return;
        };
        *count -= 1;
        if *count > 0 {
            return;
        }
        let found = *found;
        scopes.remove(&self.pool.device());
        self.pool.set_threshold(found);
        if found == 0 && !self.poisoned {
            self.pool.trim();
        }
    }
}

/// The open scopes of each device without opportunistic reuse: how many, and whether the first one
/// found it on.
pub(crate) type OpenOrdered = Mutex<BTreeMap<usize, (usize, bool)>>;

pub(crate) struct Ordered<P: Pool> {
    pool: P,
    open: &'static OpenOrdered,
}

impl<P: Pool> Ordered<P> {
    /// `None`, with nothing changed, when the driver refuses.
    pub(crate) fn begin(pool: P, open: &'static OpenOrdered) -> Option<Self> {
        let mut scopes = open.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((count, _)) = scopes.get_mut(&pool.device()) {
            *count += 1;
        } else {
            let found = pool.opportunistic()?;
            if !pool.set_opportunistic(false) {
                return None;
            }
            scopes.insert(pool.device(), (1, found));
        }
        drop(scopes);
        Some(Self { pool, open })
    }
}

impl<P: Pool> Drop for Ordered<P> {
    fn drop(&mut self) {
        let mut scopes = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let Some((count, found)) = scopes.get_mut(&self.pool.device()) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            self.pool.set_opportunistic(*found);
            scopes.remove(&self.pool.device());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};

    #[derive(Default)]
    struct State {
        threshold: u64,
        /// Bytes freed on each stream since its last wait, which nothing can hand back yet.
        pending: [u64; 2],
        /// Bytes freed before that and still in the pool.
        idle: u64,
        waits: usize,
        trims: usize,
        opportunistic: bool,
        refuse: bool,
    }

    #[derive(Clone, Default)]
    struct Fake {
        state: Arc<Mutex<State>>,
        stream: usize,
    }

    impl Fake {
        fn free(&self, bytes: u64) {
            self.state.lock().unwrap().pending[self.stream] += bytes;
        }

        /// What the driver does at a device wait. Returns the bytes still held.
        fn wait(&self) -> u64 {
            self.synchronize();
            self.state.lock().unwrap().idle
        }

        /// The state before any scope: nothing held, and nothing kept at the next wait.
        fn released(&self) -> bool {
            let state = self.state.lock().unwrap();
            (state.threshold, state.pending, state.idle) == (0, [0, 0], 0)
        }
    }

    impl Pool for Fake {
        fn device(&self) -> usize {
            0
        }
        fn threshold(&self) -> Option<u64> {
            Some(self.state.lock().unwrap().threshold)
        }
        fn set_threshold(&self, bytes: u64) -> bool {
            let mut state = self.state.lock().unwrap();
            if !state.refuse {
                state.threshold = bytes;
            }
            !state.refuse
        }
        fn synchronize(&self) -> bool {
            let mut state = self.state.lock().unwrap();
            state.waits += 1;
            let freed = std::mem::take(&mut state.pending[self.stream]);
            state.idle = (state.idle + freed).min(state.threshold);
            true
        }
        fn trim(&self) -> bool {
            let mut state = self.state.lock().unwrap();
            if state.refuse {
                return false;
            }
            state.trims += 1;
            state.idle = 0;
            true
        }
        fn opportunistic(&self) -> Option<bool> {
            Some(self.state.lock().unwrap().opportunistic)
        }
        fn set_opportunistic(&self, on: bool) -> bool {
            let mut state = self.state.lock().unwrap();
            if !state.refuse {
                state.opportunistic = on;
            }
            !state.refuse
        }
    }

    #[test]
    fn opportunistic_reuse_returns_with_the_last_scope() {
        for found in [true, false] {
            let fake = Fake::default();
            fake.set_opportunistic(found);
            let open: &'static OpenOrdered = Box::leak(Box::default());
            let begin = || Ordered::begin(fake.clone(), open);
            // The first opened ends first, and one that panics ends too.
            let (first, last) = (begin().unwrap(), begin().unwrap());
            let panicked = std::panic::catch_unwind(|| {
                let _scope = begin();
                panic!("request");
            });
            assert!(panicked.is_err());
            drop(first);
            assert_eq!(fake.opportunistic(), Some(false), "one is still open");
            drop(last);
            assert_eq!(fake.opportunistic(), Some(found));
            // The next scope reads the setting afresh.
            fake.set_opportunistic(!found);
            drop(begin().unwrap());
            assert_eq!(fake.opportunistic(), Some(!found));

            fake.state.lock().unwrap().refuse = true;
            assert!(begin().is_none());
            assert!(open.lock().unwrap().is_empty());
            assert_eq!(fake.opportunistic(), Some(!found));
        }
    }

    fn open() -> &'static Open {
        Box::leak(Box::default())
    }

    /// A request that frees 7 bytes and then ends in one of the ways in which requests end.
    fn request(fake: &Fake, open: &'static Open, end: &str) -> Result<(), &'static str> {
        let _kept = Retention::begin(fake.clone(), open);
        fake.free(7);
        assert_eq!(fake.wait(), 7, "{end}: kept until the end");
        match end {
            "error" => Err("device")?,
            // A cancelled request and one whose reader has gone return early.
            "cancelled" => return Ok(()),
            "panic" => panic!("callback"),
            _ => {}
        }
        fake.free(1);
        Ok(())
    }

    #[test]
    fn every_end_of_a_request_hands_the_memory_back() {
        for end in ["normal", "error", "cancelled", "panic"] {
            let (fake, open) = (Fake::default(), open());
            fake.free(5);
            let result = std::panic::catch_unwind(|| request(&fake, open, end));
            assert_eq!(result.is_err(), end == "panic");
            assert!(fake.released(), "{end}");
            // The driver only tries to release at a wait.
            assert_eq!(fake.state.lock().unwrap().trims, 1, "{end}");
            assert!(open.lock().unwrap().is_empty(), "{end}");
        }
    }

    /// Requests on several threads, and the lanes of a group that shrinks, end in any order.
    #[test]
    fn the_last_of_several_requests_hands_the_memory_back() {
        let (fake, open) = (Fake::default(), open());
        let mut requests: Vec<_> = (0..3)
            .map(|_| {
                let (fake, (end, ended)) = (fake.clone(), mpsc::channel::<()>());
                let (ready, started) = mpsc::channel();
                let thread = std::thread::spawn(move || {
                    let _kept = Retention::begin(fake, open).unwrap();
                    ready.send(()).unwrap();
                    ended.recv().unwrap();
                });
                started.recv().unwrap();
                (end, thread)
            })
            .collect();
        fake.free(7);
        // The first opened ends first, then the last, then the middle one.
        for (at, left) in [(0, 2), (1, 1), (0, 0)] {
            let (end, thread) = requests.remove(at);
            end.send(()).unwrap();
            thread.join().unwrap();
            if left > 0 {
                assert_eq!(fake.wait(), 7, "{left} left");
            }
        }
        assert!(fake.released());
        // The next request starts afresh.
        request(&fake, open, "normal").unwrap();
        assert!(fake.released());
    }

    /// A language model and a media model use different streams of one device.
    #[test]
    fn a_scope_waits_for_its_own_stream() {
        for poisoned in [false, true] {
            let (first, open) = (Fake::default(), open());
            let second = Fake {
                stream: 1,
                ..first.clone()
            };
            let scopes = [&first, &second].map(|f| Retention::begin(f.clone(), open).unwrap());
            first.free(7);
            second.free(3);
            let [ends_first, ends_last] = scopes;
            if poisoned {
                ends_first.abandon();
            } else {
                drop(ends_first);
            }
            let idle = first.state.lock().unwrap().idle;
            assert_eq!(idle, if poisoned { 0 } else { 7 });
            drop(ends_last);
            assert_eq!(first.released(), !poisoned);
        }
    }

    /// Inside a scope too, where a wait alone keeps what was freed.
    #[test]
    fn idle_memory_goes_back_only_after_a_wait() {
        let (fake, open) = (Fake::default(), open());
        let kept = Retention::begin(fake.clone(), open).unwrap();
        fake.free(7);
        assert!(release_idle(&fake));
        let state = fake.state.lock().unwrap();
        assert_eq!((state.pending, state.idle), ([0, 0], 0));
        drop(state);
        fake.state.lock().unwrap().refuse = true;
        assert!(!release_idle(&fake), "the driver refused the trim");
        drop(kept);
    }

    /// Admission hands idle memory back, but not that of a request that is running.
    #[test]
    fn idle_memory_stays_while_a_scope_keeps_it() {
        let (fake, open) = (Fake::default(), open());
        fake.set_threshold(9);
        fake.free(7);
        assert!(release_unkept(&fake, open));
        assert_eq!(fake.state.lock().unwrap().idle, 0);

        let kept = Retention::begin(fake.clone(), open).unwrap();
        fake.free(5);
        assert!(!release_unkept(&fake, open));
        let state = |fake: &Fake| {
            let state = fake.state.lock().unwrap();
            (state.pending, state.idle)
        };
        assert_eq!(state(&fake), ([0, 0], 5));
        drop(kept);
        assert!(release_unkept(&fake, open));
        assert_eq!(fake.state.lock().unwrap().idle, 0);
    }

    #[test]
    fn usable_memory_counts_the_idle_part_of_the_pool() {
        assert_eq!(usable_bytes(4, 16, None), Some(4));
        // Nothing is free for the driver, and 40 of the 100 held bytes are idle.
        assert_eq!(usable_bytes(0, 100, Some((100, 60))), Some(40));
        assert_eq!(usable_bytes(4, 16, Some((3, 1))), Some(6));
        assert_eq!(usable_bytes(4, 16, Some((3, 3))), Some(4));
        for (free, total, pool) in [
            (9, 8, None),
            (0, 8, Some((7, 8))),
            (0, 8, Some((9, 0))),
            (1, 8, Some((8, 0))),
            (u64::MAX, u64::MAX, Some((1, 1))),
        ] {
            assert_eq!(usable_bytes(free, total, pool), None);
        }
    }

    #[test]
    fn a_scope_restores_what_it_found_and_a_refusal_changes_nothing() {
        let (fake, open) = (Fake::default(), open());
        fake.set_threshold(9);
        fake.free(20);
        let kept = Retention::begin(fake.clone(), open).unwrap();
        assert_eq!(fake.wait(), 9, "what was free before does not stay");
        fake.free(20);
        drop(kept);
        assert_eq!((fake.threshold(), fake.wait()), (Some(9), 9));

        let kept = Retention::begin(fake.clone(), open).unwrap();
        let waits = fake.state.lock().unwrap().waits;
        kept.abandon();
        assert_eq!(fake.threshold(), Some(9));
        assert_eq!(
            fake.state.lock().unwrap().waits,
            waits,
            "no wait after poison"
        );
        let poisoned = Fake::default();
        Retention::begin(poisoned.clone(), open).unwrap().abandon();
        assert_eq!(poisoned.state.lock().unwrap().trims, 0, "nor a trim");

        fake.state.lock().unwrap().refuse = true;
        assert!(Retention::begin(fake.clone(), open).is_none());
        assert!(open.lock().unwrap().is_empty());
        assert_eq!(fake.threshold(), Some(9));
    }
}
