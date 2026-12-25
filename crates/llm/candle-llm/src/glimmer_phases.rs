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

type After = Box<dyn Fn() -> Value>;

struct Clock {
    device: Device,
    split: bool,
    /// The decode steps of [`capture_steps`] that use the earlier arithmetic.
    earlier: Vec<bool>,
    /// What [`capture_steps`] reads after each step, outside its time.
    after: Option<After>,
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
    record(device, split, (Vec::new(), None), run)
}

/// An unsplit [`capture`] whose decode steps use the arithmetic before SW-7689 where `earlier`
/// says so. `after` runs when a step has ended.
pub(crate) fn capture_steps<T>(
    device: &Device,
    earlier: Vec<bool>,
    after: Option<After>,
    run: impl FnOnce() -> T,
) -> (T, Value) {
    record(device, false, (earlier, after), run)
}

/// Whether the open decode step uses the earlier arithmetic.
pub(crate) fn earlier_step() -> bool {
    ACTIVE.with_borrow(|active| {
        active.as_ref().is_some_and(|clock| {
            clock.open
                && clock.prefill.is_some()
                && clock.earlier.get(clock.steps.len()) == Some(&true)
        })
    })
}

fn record<T>(
    device: &Device,
    split: bool,
    (earlier, after): (Vec<bool>, Option<After>),
    run: impl FnOnce() -> T,
) -> (T, Value) {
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
        earlier,
        after,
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
        if let Some(earlier) = clock.earlier.get(clock.steps.len()) {
            step["earlier"] = json!(earlier);
            step["gpu"] = json!(clock.after.as_ref().map(|read| read()));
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
fn glimmer_earlier_steps_apply_to_their_own_decode_step() {
    let read = std::rc::Rc::new(Cell::new(0));
    let count = read.clone();
    let after = move || {
        count.set(count.get() + 1);
        json!(count.get())
    };
    let plan = vec![true, false, true];
    assert!(!earlier_step());
    let ((), clock) = capture_steps(&Device::Cpu, plan.clone(), Some(Box::new(after)), || {
        assert!(!earlier_step(), "prefill");
        first_token();
        for &earlier in plan.iter().chain(&[false]) {
            assert!(!earlier_step(), "between steps");
            step_start();
            assert_eq!(earlier_step(), earlier);
            step_end(1, 0);
        }
    });
    assert!(!earlier_step());
    assert_eq!(read.get(), 3);
    let steps = clock["steps"].as_array().unwrap();
    for (index, (step, earlier)) in steps.iter().zip(&plan).enumerate() {
        assert_eq!(
            (&step["earlier"], &step["gpu"]),
            (&json!(earlier), &json!(index + 1))
        );
    }
    assert!(steps[3].get("earlier").is_none());
    let ((), clock) = capture_steps(&Device::Cpu, plan, None, || {
        first_token();
        step_start();
        step_end(1, 0);
    });
    assert_eq!(clock["steps"][0]["gpu"], Value::Null);
}
