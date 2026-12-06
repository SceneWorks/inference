//! **Evidence only**: where the time of a decode step goes (SW-7395).
//!
//! A measurement tool brackets a request with [`start`] and [`finish`] on the thread that runs it.
//! The recording begins with the first forward of a few tokens, so the prompt is not in it. MLX is
//! lazy, and a part is timed in one of two ways: [`StepTiming::Host`] takes the host's time in it,
//! which is building the graph, handing it to the GPU, or waiting; [`StepTiming::Device`] also
//! evaluates the part's outputs before it ends. Off, a part costs one thread-local read.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::{AddAssign, Sub};
use std::time::{Duration, Instant};

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::Array;

use crate::error::Result;

/// Forwards of more tokens are prompt pieces, not decode steps.
const MAX_STEP_TOKENS: i32 = 16;

/// What the time of a part is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepTiming {
    /// The host's, with the steps as they always run.
    Host,
    /// Until the device has computed the part's outputs, starting from computed inputs.
    Device,
}

/// What the process has given the GPU so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuWork {
    pub kernels: u64,
    pub command_buffers: u64,
    /// The time the GPU spent on the finished command buffers.
    pub busy: Duration,
}

impl Sub for GpuWork {
    type Output = Self;
    fn sub(self, earlier: Self) -> Self {
        Self {
            kernels: self.kernels - earlier.kernels,
            command_buffers: self.command_buffers - earlier.command_buffers,
            busy: self.busy.saturating_sub(earlier.busy),
        }
    }
}

impl AddAssign for GpuWork {
    fn add_assign(&mut self, other: Self) {
        self.kernels += other.kernels;
        self.command_buffers += other.command_buffers;
        self.busy += other.busy;
    }
}

/// Reads [`GpuWork`]. It waits for the command buffers given to the GPU so far when asked to.
pub type GpuCounter = fn(wait: bool) -> GpuWork;

/// One part's own work, without that of the parts inside it.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartProfile {
    pub time: Duration,
    /// Only with [`StepTiming::Device`]: otherwise work is handed over in other parts than it is
    /// described in.
    pub gpu: GpuWork,
    pub runs: u64,
}

/// The decode steps between [`start`] and [`finish`].
#[derive(Clone, Debug, Default)]
pub struct StepProfile {
    /// Forwards of the target model.
    pub steps: u64,
    /// From the first step's start to [`finish`].
    pub wall: Duration,
    /// The work handed over in that time.
    pub gpu: GpuWork,
    pub parts: BTreeMap<&'static str, PartProfile>,
}

struct Recorder {
    timing: StepTiming,
    counter: GpuCounter,
    /// The first step's start.
    began: Option<(Instant, GpuWork)>,
    steps: u64,
    parts: BTreeMap<&'static str, PartProfile>,
    /// The work of the parts inside each open part, outermost first.
    open: Vec<(Duration, GpuWork)>,
}

impl Recorder {
    fn counted(&self) -> GpuWork {
        match self.timing {
            StepTiming::Host => GpuWork::default(),
            StepTiming::Device => (self.counter)(true),
        }
    }
}

thread_local! {
    /// Whether a step has begun since [`start`].
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// Profile the decode steps this thread runs from here on.
pub fn start(timing: StepTiming, counter: GpuCounter) {
    RECORDER.set(Some(Recorder {
        timing,
        counter,
        began: None,
        steps: 0,
        parts: BTreeMap::new(),
        open: Vec::new(),
    }));
}

/// Stop profiling and return what was recorded.
pub fn finish() -> StepProfile {
    RECORDING.set(false);
    let Some(r) = RECORDER.take() else {
        return StepProfile::default();
    };
    let Some((started, before)) = r.began else {
        return StepProfile::default();
    };
    StepProfile {
        steps: r.steps,
        wall: started.elapsed(),
        gpu: (r.counter)(true) - before,
        parts: r.parts,
    }
}

/// A forward of `tokens` tokens through the target model begins.
pub(crate) fn step(tokens: i32) {
    RECORDER.with_borrow_mut(|r| {
        let Some(r) = r.as_mut() else { return };
        if tokens > MAX_STEP_TOKENS {
            return;
        }
        if r.began.is_none() {
            r.began = Some((Instant::now(), (r.counter)(true)));
            RECORDING.set(true);
        }
        r.steps += 1;
    });
}

/// Times a part of a step until it is dropped.
pub(crate) struct Part {
    name: &'static str,
    before: GpuWork,
    started: Instant,
}

/// Time `name` until the returned value is dropped or [`end`]ed, when a step has begun.
#[inline]
pub(crate) fn part(name: &'static str) -> Option<Part> {
    RECORDING.get().then(|| {
        RECORDER.with_borrow_mut(|r| {
            let r = r.as_mut().expect("recording between start and finish");
            r.open.push(Default::default());
            Part {
                name,
                before: r.counted(),
                started: Instant::now(),
            }
        })
    })
}

#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod outputs {
    use super::*;

    type Named = (&'static str, Vec<Array>);
    thread_local!(static OUTPUTS: RefCell<Option<Vec<Named>>> = const { RefCell::new(None) });

    pub(crate) fn note(name: &'static str, arrays: &[&Array]) {
        OUTPUTS.with_borrow_mut(|out| {
            if let Some(out) = out {
                out.push((name, arrays.iter().map(|a| (*a).clone()).collect()));
            }
        });
    }

    /// Record the same kernel outputs the existing phase profiler evaluates, for one decoder layer.
    pub(crate) fn capture<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, Vec<Named>)> {
        start(StepTiming::Host, |_| GpuWork::default());
        step(1);
        OUTPUTS.set(Some(Vec::new()));
        let result = f();
        let out = OUTPUTS.take().expect("scoped output capture");
        finish();
        Ok((result?, out))
    }
}

/// End `part`, whose results are `outputs`.
#[inline]
pub(crate) fn end(part: Option<Part>, outputs: &[&Array]) -> Result<()> {
    #[cfg(all(test, feature = "model-inference-proof"))]
    if let Some(part) = &part {
        outputs::note(part.name, outputs);
    }
    if part.is_some() {
        let timing = RECORDER.with_borrow(|r| r.as_ref().map(|r| r.timing));
        if timing == Some(StepTiming::Device) {
            MlxExecPolicy::new().materialize_all(outputs.iter().copied())?;
        }
    }
    Ok(())
}

impl Drop for Part {
    fn drop(&mut self) {
        let time = self.started.elapsed();
        RECORDER.with_borrow_mut(|r| {
            let Some(r) = r.as_mut() else { return };
            let gpu = r.counted() - self.before;
            let (time_inside, gpu_inside) = r.open.pop().unwrap_or_default();
            if let Some(outer) = r.open.last_mut() {
                outer.0 += time;
                outer.1 += gpu;
            }
            let part = r.parts.entry(self.name).or_default();
            part.time += time.saturating_sub(time_inside);
            part.gpu += gpu - gpu_inside;
            part.runs += 1;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local!(static KERNELS: Cell<u64> = const { Cell::new(0) });

    /// A GPU that has run one more kernel whenever it is asked.
    fn counter(_wait: bool) -> GpuWork {
        KERNELS.set(KERNELS.get() + 1);
        GpuWork {
            kernels: KERNELS.get(),
            ..GpuWork::default()
        }
    }

    #[test]
    fn parts_are_recorded_from_the_first_decode_step_on() {
        assert!(part("outside").is_none());
        start(StepTiming::Device, counter);
        step(MAX_STEP_TOKENS + 1);
        assert!(part("prompt").is_none());
        for _ in 0..2 {
            step(1);
            let outer = part("outer");
            for _ in 0..3 {
                end(part("inner"), &[]).unwrap();
            }
            drop(outer);
        }
        let profile = finish();
        assert!(part("after").is_none());
        assert_eq!(profile.steps, 2);
        assert_eq!(profile.parts.len(), 2);
        let (outer, inner) = (profile.parts["outer"], profile.parts["inner"]);
        assert_eq!((outer.runs, inner.runs), (2, 6));
        // A part's kernels are those between its two reads without the ones inside it: one per
        // inner part, and four per outer part for the gaps between its three inner ones.
        assert_eq!((outer.gpu.kernels, inner.gpu.kernels), (8, 6));
        assert_eq!(finish().steps, 0);
    }
}
