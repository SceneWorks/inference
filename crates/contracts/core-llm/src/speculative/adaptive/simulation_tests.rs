//! `auto`'s speed against its choices, over seeded synthetic acceptance patterns (SW-7386): the
//! controller decides from the same step observations an engine feeds it, and each step costs what
//! the recorded campaigns measured (the break-even constants in `speculative.rs`). No clock runs.

use super::*;
use crate::Speculative;

/// Tokens per request.
const TOKENS: u64 = 600;
/// Seeded requests per pattern.
const SEEDS: u64 = 200;
/// One plain step, in nanoseconds.
const PLAIN_NS: f64 = 10_000_000.0;

/// A verify step's cost in plain steps, by draft count: recorded points, straight lines between.
type Cost = &'static [(u32, f64)];
const MTP_CHEAP: Cost = &[(0, 1.0), (1, 1.275), (3, 1.60), (7, 2.15)];
const MTP_DEAR: Cost = &[(0, 1.0), (1, 1.28), (3, 1.71), (7, 2.17)];
const LOOKUP: Cost = &[(0, 1.0), (1, 1.15), (3, 1.28), (7, 1.5)];
/// Bonsai's 2-bit weights under CUDA graphs.
const LOOKUP_DEAR: Cost = &[(0, 1.0), (1, 1.9), (4, 2.3), (7, 2.7)];

fn cost(points: Cost, drafts: u32) -> f64 {
    points
        .windows(2)
        .find(|w| (w[0].0..=w[1].0).contains(&drafts))
        .map(|w| {
            let along = f64::from(drafts - w[0].0) / f64::from(w[1].0 - w[0].0);
            w[0].1 + (w[1].1 - w[0].1) * along
        })
        .expect("a recorded draft count")
}

/// How a step's drafts are accepted: each in turn with a probability, until the first rejection.
#[derive(Clone, Copy, Debug)]
enum Pattern {
    /// The same probability every step.
    Independent(f64),
    /// Each step is predictable (0.95) with probability `share`, else hardly (0.05); it stays what
    /// it was with probability `stay`.
    Bursty { share: f64, stay: f64 },
    /// Every other step accepts its first two drafts, the rest none.
    Alternating,
    /// Every step accepts exactly its first draft.
    FirstOnly,
    /// Predictable for the first `0` steps, never after.
    Until(u64),
}

struct Rng(u64);

impl Rng {
    /// Uniform in `0..1` (SplitMix64).
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    proposer: ProposerKind,
    /// `auto`'s starting depth and its bound.
    depth: u32,
    max_depth: u32,
    pattern: Pattern,
    cost: Cost,
    timed: bool,
}

/// One request: plain steps per token (lower is faster), and the controller's report when `auto`
/// (`fixed` is `None`) chose the depths.
fn run(case: Case, fixed: Option<u32>, seed: u64) -> (f64, Option<AdaptiveSpeculativeReport>) {
    let Case {
        proposer,
        depth,
        max_depth,
        ..
    } = case;
    let mut ctrl = AdaptiveSpeculativeController::for_request(
        Speculative::Auto,
        AutoSpeculativePlan::single(proposer, depth, max_depth),
        vec![proposer, ProposerKind::None],
        PlainDecode::Candle,
        case.timed,
        max_depth,
        proposer,
        depth,
        None,
    );
    let mut rng = Rng(seed);
    let (mut spent, mut tokens, mut step) = (0.0, 1u64, 0u64);
    let mut predictable = match case.pattern {
        Pattern::Bursty { share, .. } => rng.next() < share,
        _ => false,
    };
    while tokens < TOKENS {
        let drafts = fixed.unwrap_or_else(|| ctrl.next_step().depth);
        let mut accepted = 0;
        if drafts > 0 {
            let p = match case.pattern {
                Pattern::Independent(p) => p,
                Pattern::Bursty { share, stay } => {
                    if rng.next() >= stay {
                        predictable = rng.next() < share;
                    }
                    if predictable {
                        0.95
                    } else {
                        0.05
                    }
                }
                Pattern::Alternating | Pattern::FirstOnly => 0.0,
                Pattern::Until(steps) => f64::from(u8::from(step < steps)),
            };
            while accepted < drafts && rng.next() < p {
                accepted += 1;
            }
            match case.pattern {
                Pattern::Alternating if step % 2 == 1 => accepted = drafts.min(2),
                Pattern::FirstOnly => accepted = 1,
                _ => {}
            }
            step += 1;
        }
        // Up to 4 % more or less than the recorded cost, as a host's timings spread.
        let ratio = cost(case.cost, drafts) * (0.96 + 0.08 * rng.next());
        spent += ratio;
        tokens += u64::from(accepted) + 1;
        if fixed.is_none() {
            ctrl.observe_step(AdaptiveStepInput {
                accepted: accepted as usize,
                drafts: drafts as usize,
                committed: accepted as usize + 1,
                generated_tokens: tokens,
                cost: StepCost::from_total((ratio * PLAIN_NS) as u64),
                lookup_peek_len: 0,
            });
        }
    }
    (
        spent / (tokens - 1) as f64,
        fixed.is_none().then(|| ctrl.report()),
    )
}

/// Mean speed over the seeds, in plain decoding's.
fn speed(case: Case, fixed: Option<u32>) -> f64 {
    let total: f64 = (0..SEEDS).map(|seed| run(case, fixed, seed).0).sum();
    SEEDS as f64 / total
}

fn mtp(name: &'static str, pattern: Pattern, cost: Cost) -> Case {
    Case {
        name,
        proposer: ProposerKind::Mtp,
        depth: 3,
        max_depth: 7,
        pattern,
        cost,
        timed: true,
    }
}

fn lookup(name: &'static str, pattern: Pattern, cost: Cost) -> Case {
    Case {
        proposer: ProposerKind::PromptLookup,
        depth: 4,
        ..mtp(name, pattern, cost)
    }
}

/// The patterns `auto` gave its gain away on, and their neighbours.
#[test]
fn auto_keeps_up_with_plain_decoding_and_with_its_starting_depth() {
    let bursty = |share| Pattern::Bursty { share, stay: 0.0 };
    let untimed = |case| Case {
        timed: false,
        ..case
    };
    for case in [
        mtp("mtp, independent", Pattern::Independent(0.55), MTP_CHEAP),
        mtp(
            "mtp, independent, dear",
            Pattern::Independent(0.55),
            MTP_DEAR,
        ),
        mtp("mtp, mostly right", Pattern::Independent(0.9), MTP_CHEAP),
        mtp("mtp, mostly wrong", Pattern::Independent(0.1), MTP_CHEAP),
        mtp("mtp, bursty", bursty(0.342), MTP_CHEAP),
        mtp("mtp, bursty, dear", bursty(0.342), MTP_DEAR),
        mtp("mtp, bursty, more accepted", bursty(0.438), MTP_CHEAP),
        mtp("mtp, alternating", Pattern::Alternating, MTP_DEAR),
        lookup("lookup, 15 % match", bursty(0.15), LOOKUP),
        lookup("lookup, 25 % match", bursty(0.25), LOOKUP),
        lookup("lookup, 3 % match", bursty(0.03), LOOKUP),
        lookup("lookup, dear", bursty(0.15), LOOKUP_DEAR),
        untimed(lookup("untimed, 15 % match", bursty(0.15), LOOKUP)),
        untimed(lookup("untimed, 25 % match", bursty(0.25), LOOKUP)),
        untimed(lookup("untimed, 3 % match", bursty(0.03), LOOKUP)),
    ] {
        let auto = speed(case, None);
        let fixed = speed(case, Some(case.depth));
        println!(
            "{}: auto {auto:.3}, depth {} {fixed:.3}",
            case.name, case.depth
        );
        assert!(
            auto >= 0.95 * fixed.max(1.0),
            "{}: auto {auto:.3}, depth {} {fixed:.3}, plain 1",
            case.name,
            case.depth
        );
    }
}

/// What SW-7237 added: a request leaves its starting depth for one that measures faster.
#[test]
fn auto_moves_to_the_depth_that_measures_faster() {
    for (case, margin) in [
        (mtp("first draft only", Pattern::FirstOnly, MTP_DEAR), 1.25),
        (mtp("two of three", Pattern::Alternating, MTP_DEAR), 1.1),
        (mtp("deeper", Pattern::Independent(0.9), MTP_CHEAP), 1.05),
    ] {
        let (auto, fixed) = (speed(case, None), speed(case, Some(case.depth)));
        assert!(
            auto > margin * fixed,
            "{}: {auto:.3}, {fixed:.3}",
            case.name
        );
    }
}

/// A proposer that loses is given up in its first windows, one that stops gaining in the first
/// window that shows it.
#[test]
fn a_losing_proposer_is_still_demoted_early() {
    let window = u64::from(ACCEPTANCE_PROBE_VERIFIES);
    for (case, by) in [
        (mtp("never right", Pattern::Until(0), MTP_CHEAP), window),
        (
            lookup("never right", Pattern::Until(0), LOOKUP_DEAR),
            window,
        ),
        (mtp("late", Pattern::Until(window), MTP_CHEAP), 2 * window),
        (
            mtp("hardly right", Pattern::Independent(0.1), MTP_CHEAP),
            4 * window,
        ),
        (
            lookup("dear", Pattern::Independent(0.2), LOOKUP_DEAR),
            4 * window,
        ),
    ] {
        for seed in 0..SEEDS {
            let report = run(case, None, seed).1.unwrap();
            let last = report.events.last().unwrap();
            assert_eq!(
                last.kind,
                AdaptiveEventKind::FallbackToPlain,
                "{}",
                case.name
            );
            assert!(
                last.verify_step <= by,
                "{}, {seed}: {:?}",
                case.name,
                report.events
            );
        }
    }
}
