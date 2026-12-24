//! Proof-only phase clock for the Glimmer kernel probe (SW-7682). Nothing
//! here runs unless the ignored native proof opens a capture on this thread.
//!
//! A split capture synchronizes the device at every phase change and charges
//! the elapsed time to the innermost open phase. An unsplit capture waits for
//! the device only around the prefill and each decode step, so it shows what
//! the extra synchronization costs. A device capture also waits only there, and
//! reads the time of each phase from events in the device's own queue.
use candle_core::{DType, Device, Tensor};
use candle_quant_kernels::decode_attention::{self, GroupTileLimit};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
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

/// What a capture measures inside a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Timing {
    Whole,
    /// The device's time of each phase, without a wait.
    Device,
    /// The host's time of each phase, with a wait at every change.
    Split,
}

/// A point in the device's queue, or in the host's time on a CPU.
enum Mark {
    Host(Instant),
    #[cfg(feature = "cuda")]
    Device(candle_core::cuda::cudarc::driver::CudaEvent),
}

impl Mark {
    fn new(device: &Device) -> Self {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda) => {
                use candle_core::cuda::cudarc::driver::sys::CUevent_flags;
                let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
                Mark::Device(cuda.cuda_stream().record_event(flags).unwrap())
            }
            _ => Mark::Host(Instant::now()),
        }
    }

    fn until(&self, end: &Self) -> Duration {
        match (self, end) {
            (Mark::Host(start), Mark::Host(end)) => *end - *start,
            #[cfg(feature = "cuda")]
            (Mark::Device(start), Mark::Device(end)) => {
                Duration::from_secs_f64(f64::from(start.elapsed_ms(end).unwrap()) / 1e3)
            }
            #[cfg(feature = "cuda")]
            _ => unreachable!("marks of one device"),
        }
    }
}

/// The same work after every step. Its time shows the speed the device runs at: a matrix
/// product follows the compute clock, and a large copy the memory clock.
struct References {
    matrix: Tensor,
    bytes: Tensor,
}

impl References {
    fn new(device: &Device) -> Self {
        // A CPU runs only the clock's own tests.
        let (side, bytes) = if device.is_cuda() {
            (4096, 512 << 20)
        } else {
            (1, 1)
        };
        Self {
            matrix: Tensor::ones((side, side), DType::F32, device).unwrap(),
            bytes: Tensor::zeros(bytes, DType::U8, device).unwrap(),
        }
    }

    /// The first product follows the step's wait and is not timed.
    fn time(&self, device: &Device) -> Value {
        let product = || self.matrix.matmul(&self.matrix).unwrap();
        let mut held = vec![product()];
        let start = Mark::new(device);
        held.push(product());
        let multiplied = Mark::new(device);
        held.push(self.bytes.copy().unwrap());
        let copied = Mark::new(device);
        device.synchronize().unwrap();
        json!({"compute_ns":start.until(&multiplied).as_nanos() as u64,
            "copy_ns":multiplied.until(&copied).as_nanos() as u64})
    }
}

/// The arithmetic of one timed decode step, for the comparison of routes in one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// The cuBLAS products and one-row attention of one-token steps before SW-7689.
    Earlier,
    /// That attention between the present products.
    EarlierAttention,
    /// The present step, whose attention blocks serve at most this many query heads.
    Tile(usize),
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

struct Clock {
    device: Device,
    timing: Timing,
    references: Option<References>,
    /// Every phase that ended in an open device capture, with the mark at its end.
    marks: Vec<(Phase, Mark)>,
    /// The route of each decode step, or none for the present one.
    routes: Vec<Route>,
    open: bool,
    started: Instant,
    last: Instant,
    stack: Vec<Phase>,
    spent: [Duration; NAMES.len()],
    /// Time inside [`Phase::Readback`]. Without a split, the first readback waits for all
    /// the work the step has queued, so a short wait means the host was the slower side.
    waited: Duration,
    /// Attentions whose tile the step's route bounded.
    tile_limits: usize,
    tiles: usize,
    draft_rows: usize,
    prefill: Option<Value>,
    steps: Vec<Value>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Clock>> = const { RefCell::new(None) };
}

impl Clock {
    fn begin(&mut self) {
        assert!(!self.open && self.stack.is_empty());
        self.device.synchronize().unwrap();
        self.spent = Default::default();
        self.waited = Duration::ZERO;
        self.tile_limits = 0;
        self.tiles = 0;
        self.draft_rows = 0;
        self.open = true;
        self.marks.clear();
        if self.timing == Timing::Device {
            self.marks.push((Phase::Remaining, Mark::new(&self.device)));
        }
        self.started = Instant::now();
        self.last = self.started;
    }

    fn charge(&mut self) {
        let phase = self.stack.last().copied().unwrap_or(Phase::Remaining);
        match self.timing {
            Timing::Whole => {}
            Timing::Device => self.marks.push((phase, Mark::new(&self.device))),
            Timing::Split => {
                self.device.synchronize().unwrap();
                let now = Instant::now();
                self.spent[phase as usize] += now - self.last;
                self.last = now;
            }
        }
    }

    fn end(&mut self) -> Value {
        assert!(self.open && self.stack.is_empty());
        self.charge();
        self.device.synchronize().unwrap();
        let total = self.started.elapsed().as_nanos() as u64;
        self.open = false;
        for pair in self.marks.windows(2) {
            self.spent[pair[1].0 as usize] += pair[0].1.until(&pair[1].1);
        }
        let phases = |timing| {
            (self.timing == timing).then(|| {
                NAMES
                    .iter()
                    .zip(self.spent)
                    .map(|(name, spent)| ((*name).to_owned(), json!(spent.as_nanos() as u64)))
                    .collect::<serde_json::Map<_, _>>()
            })
        };
        json!({"total_ns":total,"tiles":self.tiles,"phases":phases(Timing::Split),
            "device_phases":phases(Timing::Device)})
    }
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
    let timing = if split { Timing::Split } else { Timing::Whole };
    capture_routes(device, timing, &[], run)
}

/// [`capture`] with the decode steps on `routes`, in order.
pub(crate) fn capture_routes<T>(
    device: &Device,
    timing: Timing,
    routes: &[Route],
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
        timing,
        references: (timing == Timing::Device).then(|| References::new(device)),
        marks: Vec::new(),
        routes: routes.to_vec(),
        open: false,
        started: now,
        last: now,
        stack: Vec::new(),
        spent: Default::default(),
        waited: Duration::ZERO,
        tile_limits: 0,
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
        json!({"split":timing == Timing::Split,"device":timing == Timing::Device,
            "prefill":prefill,"steps":clock.steps}),
    )
}

pub(crate) fn first_token() {
    with(|clock| {
        assert!(clock.prefill.is_none());
        clock.prefill = Some(clock.end());
    });
}

/// The route of the open decode step. The prefill and all untimed work keep the present one.
pub(crate) fn route() -> Option<Route> {
    ACTIVE.with_borrow(|active| {
        let clock = active.as_ref()?;
        if !clock.open || clock.prefill.is_none() {
            return None;
        }
        clock.routes.get(clock.steps.len()).copied()
    })
}

/// Bound the attention tile of the open step's route until the returned value drops.
pub(crate) fn limit_group_tile() -> Option<GroupTileLimit> {
    match route() {
        Some(Route::Tile(heads)) => {
            with(|clock| clock.tile_limits += 1);
            Some(decode_attention::limit_group_tile(heads))
        }
        _ => None,
    }
}

pub(crate) fn step_start() {
    with(Clock::begin);
}

pub(crate) fn step_end(rows: usize, accepted: usize) {
    with(|clock| {
        let waited = clock.waited.as_nanos() as u64;
        let mut step = clock.end();
        step["readback_wait_ns"] = json!(waited);
        step["rows"] = json!(rows);
        step["accepted"] = json!(accepted);
        step["draft_rows"] = json!(clock.draft_rows);
        step["tile_limits"] = json!(clock.tile_limits);
        let references = clock.references.as_ref();
        step["references"] = json!(references.map(|r| r.time(&clock.device)));
        clock.steps.push(step);
    });
}

/// The rows of the block this step's draft forward runs.
pub(crate) fn draft_block(rows: usize) {
    with(|clock| clock.draft_rows = rows);
}

pub(crate) struct Scope(bool, Option<Instant>);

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
    Scope(
        opened,
        (opened && phase == Phase::Readback).then(Instant::now),
    )
}

impl Drop for Scope {
    fn drop(&mut self) {
        // The capture itself is discarded while a failed proof unwinds.
        if self.0 && !std::thread::panicking() {
            with(|clock| {
                if let Some(started) = self.1 {
                    clock.waited += started.elapsed();
                }
                clock.charge();
                clock.stack.pop().unwrap();
            });
        }
    }
}

#[test]
fn glimmer_phase_clock_charges_the_innermost_phase_and_keeps_draft_work_whole() {
    let pause = || std::thread::sleep(Duration::from_millis(2));
    for timing in [Timing::Split, Timing::Device, Timing::Whole] {
        drop(scope(Phase::Head));
        let ((), clock) = capture_routes(&Device::Cpu, timing, &[], || {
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
            {
                let _wait = scope(Phase::Readback);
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
        assert!(step["readback_wait_ns"].as_u64() >= Some(2_000_000));
        assert_eq!(clock["steps"][1]["readback_wait_ns"], 0);
        assert_eq!(step["references"].is_object(), timing == Timing::Device);
        for (field, own) in [("phases", Timing::Split), ("device_phases", Timing::Device)] {
            assert_eq!(step[field].is_object(), timing == own);
            if timing == own {
                let spent = |clock: &Value, name| clock[field][name].as_u64().unwrap();
                assert!(spent(&clock["prefill"], "kv_tiles") >= 2_000_000);
                assert!(spent(step, "draft_forward") >= 2_000_000);
                assert!(spent(step, "readback") >= 2_000_000);
                assert_eq!(spent(step, "lm_head"), 0);
            }
        }
    }
    assert!(ACTIVE.with_borrow(Option::is_none));
}

#[test]
fn glimmer_routes_apply_to_their_own_decode_step() {
    let tile = || {
        let _limit = limit_group_tile();
        decode_attention::group_tile(16, 128, 128)
    };
    let routes = [Route::Tile(2), Route::Earlier, Route::Tile(4)];
    assert_eq!(route(), None);
    let ((), clock) = capture_routes(&Device::Cpu, Timing::Whole, &routes, || {
        assert_eq!((route(), tile()), (None, 8), "prefill");
        first_token();
        for (expected, heads) in routes.iter().zip([2, 8, 4]) {
            assert_eq!(route(), None, "between steps");
            step_start();
            assert_eq!((route(), tile()), (Some(*expected), heads));
            step_end(1, 0);
        }
        step_start();
        assert_eq!((route(), tile()), (None, 8), "past the routes");
        step_end(1, 0);
    });
    assert_eq!((route(), tile()), (None, 8));
    let steps = clock["steps"].as_array().unwrap();
    let limits: Vec<_> = steps.iter().map(|s| &s["tile_limits"]).collect();
    assert_eq!(limits, [1, 0, 1, 0]);
}
