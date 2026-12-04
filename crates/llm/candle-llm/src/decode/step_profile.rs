//! **Evidence only**: where the time of a decode step goes (SW-F394).
//!
//! A measurement tool brackets requests with [`start`] and [`finish`] on the thread that runs them.
//! In between, every decode or verify step runs eagerly and
//! its parts are timed, either as the host issues them ([`StepTiming::Issue`]) or with the device
//! drained around each part ([`StepTiming::Device`]). Where the two totals are about equal, the host
//! is the limit and the device waits for it. Off, a part costs one thread-local read.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use candle_core::Device;

/// Steps longer than this are prompt pieces, not decode steps.
const MAX_STEP_TOKENS: usize = 16;

/// What the time of a part is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepTiming {
    /// The host's time to issue it; the device is never waited for beyond what the step does.
    Issue,
    /// Until the device has finished it, starting from an idle device.
    Device,
}

/// The decode steps between [`start`] and [`finish`].
#[derive(Clone, Debug, Default)]
pub struct StepProfile {
    pub steps: u64,
    /// From a step's start to its end, summed.
    pub in_steps: Duration,
    /// From a step's end to the next one's start, summed: sampling, waiting for the token, and the
    /// host's work on it.
    pub between_steps: Duration,
    /// Each part's time without the parts inside it, and how often it ran.
    pub parts: BTreeMap<&'static str, (Duration, u64)>,
}

struct Recorder {
    timing: StepTiming,
    profile: StepProfile,
    /// The time spent in the parts inside each open part, outermost first.
    open: Vec<Duration>,
    last_end: Option<Instant>,
}

thread_local! {
    static PROFILING: Cell<bool> = const { Cell::new(false) };
    static IN_STEP: Cell<bool> = const { Cell::new(false) };
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// Profile the decode steps this thread runs from here on.
pub fn start(timing: StepTiming) {
    RECORDER.with_borrow_mut(|r| {
        *r = Some(Recorder {
            timing,
            profile: StepProfile::default(),
            open: Vec::new(),
            last_end: None,
        })
    });
    PROFILING.set(true);
}

/// Stop profiling and return what was recorded.
pub fn finish() -> StepProfile {
    PROFILING.set(false);
    RECORDER.take().map(|r| r.profile).unwrap_or_default()
}

/// Whether this thread's steps are profiled, which a captured graph would hide.
pub(crate) fn profiling() -> bool {
    PROFILING.get()
}

/// Times a part of a step until it is dropped.
pub(crate) struct Part<'a> {
    name: &'static str,
    device: &'a Device,
    started: Instant,
    step: bool,
}

/// Time `name` until the returned value is dropped, when the thread is inside a profiled step.
#[inline]
pub(crate) fn part<'a>(name: &'static str, device: &'a Device) -> Option<Part<'a>> {
    IN_STEP.get().then(|| open(name, device, false))
}

/// [`part`] for the whole forward pass of `tokens` tokens.
pub(crate) fn step(tokens: usize, device: &Device) -> Option<Part<'_>> {
    if !PROFILING.get() || IN_STEP.get() || tokens > MAX_STEP_TOKENS {
        return None;
    }
    IN_STEP.set(true);
    Some(open("rest of the step", device, true))
}

fn open<'a>(name: &'static str, device: &'a Device, step: bool) -> Part<'a> {
    RECORDER.with_borrow_mut(|r| {
        let r = r
            .as_mut()
            .expect("a part is timed between start and finish");
        drain(r.timing, device);
        let started = Instant::now();
        if step {
            r.profile.between_steps += r.last_end.map_or(Duration::ZERO, |end| started - end);
        }
        r.open.push(Duration::ZERO);
        Part {
            name,
            device,
            started,
            step,
        }
    })
}

impl Drop for Part<'_> {
    fn drop(&mut self) {
        if self.step {
            IN_STEP.set(false);
        }
        RECORDER.with_borrow_mut(|r| {
            let Some(r) = r.as_mut() else { return };
            drain(r.timing, self.device);
            let ended = Instant::now();
            let time = ended - self.started;
            let inside = r.open.pop().unwrap_or_default();
            match r.open.last_mut() {
                Some(outer) => *outer += time,
                None => {
                    r.profile.steps += 1;
                    r.profile.in_steps += time;
                    r.last_end = Some(ended);
                }
            }
            let (total, runs) = r.profile.parts.entry(self.name).or_default();
            *total += time.saturating_sub(inside);
            *runs += 1;
        });
    }
}

/// A failed wait is the device's next error to report, not this measurement's.
fn drain(timing: StepTiming, device: &Device) {
    use candle_layers::exec_policy::CandleExecPolicy;
    use candle_layers::gen_core::exec_policy::ExecPolicy;
    if timing == StepTiming::Device {
        let _ = ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_timed_inside_decode_steps_only() {
        let device = Device::Cpu;
        assert!(part("outside", &device).is_none());
        start(StepTiming::Device);
        assert!(profiling());
        assert!(step(MAX_STEP_TOKENS + 1, &device).is_none());
        assert!(part("prompt", &device).is_none());
        for _ in 0..2 {
            let _step = step(1, &device);
            let outer = part("outer", &device);
            for _ in 0..3 {
                let _inner = part("inner", &device);
            }
            drop(outer);
        }
        let profile = finish();
        assert!(!profiling() && step(1, &device).is_none());
        assert_eq!(profile.steps, 2);
        let runs = |name| profile.parts[name].1;
        assert_eq!(
            (runs("outer"), runs("inner"), runs("rest of the step")),
            (2, 6, 2)
        );
        assert_eq!(profile.parts.len(), 3);
        // The parts' own times add up to the steps' time.
        let total: Duration = profile.parts.values().map(|(time, _)| *time).sum();
        assert_eq!(total, profile.in_steps);
    }
}
