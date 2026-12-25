//! Proof-only phase clock for the Glimmer kernel probe (SW-7682). Nothing
//! here runs unless the ignored native proof opens a capture on this thread.
//!
//! A split capture synchronizes the device at every phase change and charges
//! the elapsed time to the innermost open phase. An unsplit capture waits for
//! the device only around the prefill and each decode step, so it shows what
//! the extra synchronization costs.
use candle_core::Device;
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Remaining,
    Projections,
    Attention,
    KvTiles,
    Head,
    DraftForward,
    DraftContext,
    Readback,
}

const NAMES: [&str; 8] = [
    "remaining",
    "base_projections",
    "attention",
    "kv_tiles",
    "lm_head",
    "draft_forward",
    "draft_context",
    "readback",
];

/// Which work of a decode step runs as it did before SW-7689 joined the launches of Q and K and
/// read K and V in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    /// Separate launches for Q and K, and copies of K and V.
    Before,
    /// One launch each for Q and K, and copies of K and V.
    OneLaunch,
    /// Separate launches for Q and K, and K and V in place.
    InPlace,
    After,
}

impl Work {
    pub(crate) const ALL: [Self; 4] = [Self::Before, Self::OneLaunch, Self::InPlace, Self::After];

    pub(crate) fn name(self) -> &'static str {
        ["before", "one_launch", "in_place", "after"][self as usize]
    }
}

struct Clock {
    device: Device,
    split: bool,
    /// The work of the prompt and then of each decode step of [`capture_work`].
    work: Vec<Work>,
    /// Layers of the open step that normalized and rotated Q and K one operation at a time.
    separate_qk: usize,
    /// Layers of the open step that copied K and V.
    copied_kv: usize,
    open: bool,
    started: Instant,
    last: Instant,
    stack: Vec<Phase>,
    spent: [Duration; NAMES.len()],
    tiles: usize,
    draft_rows: usize,
    prefill: Option<Value>,
    steps: Vec<Value>,
}

thread_local! {
    static POOL_RELEASED: Cell<bool> = const { Cell::new(false) };
    static ACTIVE: RefCell<Option<Clock>> = const { RefCell::new(None) };
}

impl Clock {
    fn begin(&mut self) {
        assert!(!self.open && self.stack.is_empty());
        self.device.synchronize().unwrap();
        self.spent = Default::default();
        self.tiles = 0;
        self.draft_rows = 0;
        self.separate_qk = 0;
        self.copied_kv = 0;
        self.open = true;
        self.started = Instant::now();
        self.last = self.started;
    }

    fn charge(&mut self) {
        if self.split {
            self.device.synchronize().unwrap();
            let now = Instant::now();
            let phase = self.stack.last().copied().unwrap_or(Phase::Remaining);
            self.spent[phase as usize] += now - self.last;
            self.last = now;
        }
    }

    fn end(&mut self) -> Value {
        assert!(self.open && self.stack.is_empty());
        self.charge();
        self.device.synchronize().unwrap();
        let total = self.started.elapsed().as_nanos() as u64;
        self.open = false;
        let phases = self.split.then(|| {
            NAMES
                .iter()
                .zip(self.spent)
                .map(|(name, spent)| ((*name).to_owned(), json!(spent.as_nanos() as u64)))
                .collect::<serde_json::Map<_, _>>()
        });
        json!({"total_ns":total,"tiles":self.tiles,"phases":phases})
    }
}

/// Run a request whose freed memory goes back to the driver at every wait, as it did before.
pub(crate) fn release_pool<T>(run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            POOL_RELEASED.set(false);
        }
    }
    let _reset = Reset;
    POOL_RELEASED.set(true);
    run()
}

thread_local! {
    static WAIT_AFTER_TILES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Until the returned value drops, a streamed pass waits for the device after every tile.
#[cfg(feature = "cuda")]
pub(crate) fn wait_after_tiles() -> impl Drop {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WAIT_AFTER_TILES.set(false);
        }
    }
    WAIT_AFTER_TILES.set(true);
    Reset
}

#[cfg(feature = "cuda")]
pub(crate) fn waits_after_tiles() -> bool {
    WAIT_AFTER_TILES.get()
}

pub(crate) fn after_tile(device: &Device) -> crate::Result<()> {
    if WAIT_AFTER_TILES.get() {
        device.synchronize()?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn pool_released() -> bool {
    POOL_RELEASED.get()
}

fn with(f: impl FnOnce(&mut Clock)) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(clock) = active.as_mut() {
            f(clock);
        }
    });
}

/// Time one request: from here to its first token, then every decode step.
pub(crate) fn capture<T>(device: &Device, split: bool, run: impl FnOnce() -> T) -> (T, Value) {
    record(device, split, Vec::new(), run)
}

/// An unsplit [`capture`] whose prompt and decode steps do the `work` of their place.
pub(crate) fn capture_work<T>(
    device: &Device,
    work: Vec<Work>,
    run: impl FnOnce() -> T,
) -> (T, Value) {
    record(device, false, work, run)
}

/// The work of the open prompt or decode step.
fn work() -> Work {
    ACTIVE.with_borrow(|active| {
        let step = active
            .as_ref()
            .filter(|clock| clock.open)
            .and_then(|clock| {
                let at = clock.prefill.as_ref().map_or(0, |_| 1 + clock.steps.len());
                clock.work.get(at).copied()
            });
        step.unwrap_or(Work::After)
    })
}

pub(crate) fn separates_qk() -> bool {
    matches!(work(), Work::Before | Work::InPlace)
}

/// A layer did the separate operations on Q and K.
pub(crate) fn note_separate_qk() {
    with(|clock| clock.separate_qk += 1);
}

/// Whether this layer copies K and V before a decode step's attention.
pub(crate) fn copies_kv() -> bool {
    let copies = matches!(work(), Work::Before | Work::OneLaunch);
    if copies {
        with(|clock| clock.copied_kv += 1);
    }
    copies
}

fn record<T>(device: &Device, split: bool, work: Vec<Work>, run: impl FnOnce() -> T) -> (T, Value) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    let _reset = Reset;
    let now = Instant::now();
    let mut clock = Clock {
        device: device.clone(),
        split,
        work,
        separate_qk: 0,
        copied_kv: 0,
        open: false,
        started: now,
        last: now,
        stack: Vec::new(),
        spent: Default::default(),
        tiles: 0,
        draft_rows: 0,
        prefill: None,
        steps: Vec::new(),
    };
    clock.begin();
    assert!(ACTIVE.replace(Some(clock)).is_none());
    let value = run();
    let clock = ACTIVE.take().unwrap();
    assert!(!clock.open && clock.stack.is_empty());
    let prefill = clock.prefill.expect("the request reached its first token");
    (
        value,
        json!({"split":split,"prefill":prefill,"steps":clock.steps}),
    )
}

pub(crate) fn first_token() {
    with(|clock| {
        assert!(clock.prefill.is_none());
        clock.prefill = Some(clock.end());
    });
}

pub(crate) fn step_start() {
    with(Clock::begin);
}

pub(crate) fn step_end(rows: usize, accepted: usize) {
    with(|clock| {
        let mut step = clock.end();
        step["rows"] = json!(rows);
        step["accepted"] = json!(accepted);
        step["draft_rows"] = json!(clock.draft_rows);
        if let Some(work) = clock.work.get(1 + clock.steps.len()) {
            step["work"] = json!(work.name());
            step["separate_qk"] = json!(clock.separate_qk);
            step["copied_kv"] = json!(clock.copied_kv);
        }
        clock.steps.push(step);
    });
}

/// The rows of the block this step's draft forward runs.
pub(crate) fn draft_block(rows: usize) {
    with(|clock| clock.draft_rows = rows);
}

pub(crate) struct Scope(bool);

/// Open `phase` until the returned value drops. The draft forward and context
/// update stay whole: a target head or projection inside them is draft work.
pub(crate) fn scope(phase: Phase) -> Scope {
    let mut opened = false;
    with(|clock| {
        if !clock.open
            || matches!(
                clock.stack.last(),
                Some(Phase::DraftForward | Phase::DraftContext)
            )
        {
            return;
        }
        if phase == Phase::KvTiles {
            clock.tiles += 1;
        }
        clock.charge();
        clock.stack.push(phase);
        opened = true;
    });
    Scope(opened)
}

impl Drop for Scope {
    fn drop(&mut self) {
        // The capture itself is discarded while a failed proof unwinds.
        if self.0 && !std::thread::panicking() {
            with(|clock| {
                clock.charge();
                clock.stack.pop().unwrap();
            });
        }
    }
}

#[test]
fn glimmer_phase_clock_charges_the_innermost_phase_and_keeps_draft_work_whole() {
    let pause = || std::thread::sleep(Duration::from_millis(2));
    for split in [true, false] {
        drop(scope(Phase::Head));
        let ((), clock) = capture(&Device::Cpu, split, || {
            {
                let _attention = scope(Phase::Attention);
                let _tile = scope(Phase::KvTiles);
                pause();
            }
            first_token();
            // Between steps nothing is charged.
            drop(scope(Phase::KvTiles));
            step_start();
            {
                let _draft = scope(Phase::DraftForward);
                draft_block(16);
                let _head = scope(Phase::Head);
                pause();
            }
            step_end(4, 2);
            step_start();
            step_end(1, 0);
        });
        assert_eq!(clock["prefill"]["tiles"], 1);
        let step = &clock["steps"][0];
        assert_eq!(
            (&step["rows"], &step["accepted"], &step["tiles"]),
            (&json!(4), &json!(2), &json!(0))
        );
        assert_eq!(step["draft_rows"], 16);
        assert_eq!(clock["steps"][1]["draft_rows"], 0);
        assert_eq!(step["phases"].is_object(), split);
        if split {
            assert!(clock["prefill"]["phases"]["kv_tiles"].as_u64() > Some(0));
            assert!(step["phases"]["draft_forward"].as_u64() > Some(0));
            assert_eq!(step["phases"]["lm_head"], 0);
        }
    }
    assert!(ACTIVE.with_borrow(Option::is_none));
}

#[test]
fn glimmer_work_applies_to_its_own_step() {
    let flags = || (separates_qk(), copies_kv());
    assert_eq!(flags(), (false, false));
    let ((), clock) = capture_work(&Device::Cpu, Work::ALL.to_vec(), || {
        assert_eq!(flags(), (true, true), "the prompt");
        first_token();
        for expected in [(false, true), (true, false), (false, false), (false, false)] {
            assert_eq!(flags(), (false, false), "between steps");
            step_start();
            assert_eq!(flags(), expected);
            if expected.0 {
                note_separate_qk();
            }
            step_end(1, 0);
        }
    });
    assert_eq!(flags(), (false, false));
    let steps = clock["steps"].as_array().unwrap();
    for (step, (name, separate, copied)) in
        steps
            .iter()
            .zip([("one_launch", 0, 1), ("in_place", 1, 0), ("after", 0, 0)])
    {
        assert_eq!(
            (&step["work"], &step["separate_qk"], &step["copied_kv"]),
            (&json!(name), &json!(separate), &json!(copied))
        );
    }
    assert!(steps[3].get("work").is_none());
}
