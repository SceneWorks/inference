//! `auto`'s speed against its choices, over seeded synthetic acceptance patterns (SW-7386): the
//! controller decides from the same step observations an engine feeds it, and each step costs what
//! the recorded campaigns measured (the break-even constants in `speculative.rs`). No clock runs.

use super::*;
use crate::Speculative;

/// Tokens per request, where a case says nothing else.
const TOKENS: u64 = 600;
/// Seeded requests per pattern.
const SEEDS: u64 = 100;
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
    /// By token, whatever the steps: runs of 0.95 and of 0.05, each of this many tokens on average.
    Runs(u32),
    /// By token: 0.05 for this many, 0.95 from there on.
    LateFrom(u64),
    /// By token: 0.95 for this many, 0.1 from there on.
    EarlyTo(u64),
}

impl Pattern {
    /// Whether each token of the reply is one its draft would have got right, where the pattern
    /// says so by token.
    fn text(self, tokens: u64, rng: &mut Rng) -> Option<Vec<bool>> {
        let mut predictable = match self {
            Pattern::Runs(_) => rng.next() < 0.5,
            Pattern::LateFrom(_) => false,
            Pattern::EarlyTo(_) => true,
            _ => return None,
        };
        let right = (0..tokens + 16).map(|at| {
            match self {
                Pattern::Runs(mean) => predictable ^= rng.next() < 1.0 / f64::from(mean),
                Pattern::LateFrom(from) => predictable = at >= from,
                Pattern::EarlyTo(to) => predictable = at < to,
                _ => {}
            }
            let rarely = if matches!(self, Pattern::EarlyTo(_)) {
                0.1
            } else {
                0.05
            };
            rng.next() < if predictable { 0.95 } else { rarely }
        });
        Some(right.collect())
    }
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
    tokens: u64,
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
    let text = case.pattern.text(case.tokens, &mut rng);
    let mut predictable = match case.pattern {
        Pattern::Bursty { share, .. } => rng.next() < share,
        _ => false,
    };
    // What a step of `drafts` drafts accepts, were one made after `tokens` tokens.
    let mut accept = |drafts: u32, tokens: u64, rng: &mut Rng| {
        if let Some(text) = &text {
            let drafted = &text[tokens as usize..][..drafts as usize];
            return drafted.iter().take_while(|&&right| right).count() as u32;
        }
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
            Pattern::Until(steps) => f64::from(u8::from(step < steps)),
            _ => 0.0,
        };
        step += 1;
        match case.pattern {
            Pattern::Alternating => drafts.min(if step % 2 == 0 { 2 } else { 0 }),
            Pattern::FirstOnly => 1,
            _ => (0..drafts).take_while(|_| rng.next() < p).count() as u32,
        }
    };
    // Lookup's step that a paused request only imagines: its tokens, and where it ends.
    let mut guess = None;
    while tokens < case.tokens {
        let plan = ctrl.next_step();
        let drafts = fixed.unwrap_or(plan.depth);
        let accepted = if drafts > 0 {
            accept(drafts, tokens, &mut rng)
        } else {
            0
        };
        // Up to 4 % more or less than the recorded cost, as a host's timings spread.
        let ratio = cost(case.cost, drafts) * (0.96 + 0.08 * rng.next());
        spent += ratio;
        if fixed.is_some() {
            tokens += u64::from(accepted) + 1;
            continue;
        }
        if plan.paused && ctrl.can_resume_lookup() && guess.is_none() {
            let committed = 1 + u64::from(accept(depth, tokens, &mut rng));
            guess = Some((committed, tokens + committed));
        }
        tokens += u64::from(accepted) + 1;
        ctrl.observe_step(AdaptiveStepInput {
            accepted: accepted as usize,
            drafts: drafts as usize,
            committed: accepted as usize + 1,
            generated_tokens: tokens,
            cost: StepCost::from_total((ratio * PLAIN_NS) as u64),
            lookup_peek_len: 0,
        });
        if plan.paused {
            if let Some((committed, _)) = guess.take_if(|(_, end)| *end == tokens) {
                ctrl.observe_guess(committed as usize, depth as usize, tokens);
            }
            ctrl.observe_wait(tokens);
        } else {
            guess = None;
        }
    }
    (
        spent / (tokens - 1) as f64,
        fixed.is_none().then(|| ctrl.report()),
    )
}

/// Mean speed over the seeds, in plain decoding's.
fn speed(case: Case, fixed: Option<u32>) -> f64 {
    // A long reply says as much as several short ones.
    let seeds = SEEDS.min(30_000 / case.tokens);
    let total: f64 = (0..seeds).map(|seed| run(case, fixed, seed).0).sum();
    seeds as f64 / total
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
        tokens: TOKENS,
    }
}

fn lookup(name: &'static str, pattern: Pattern, cost: Cost) -> Case {
    Case {
        proposer: ProposerKind::PromptLookup,
        depth: 4,
        ..mtp(name, pattern, cost)
    }
}

fn block_draft(pattern: Pattern) -> Case {
    Case {
        proposer: ProposerKind::BlockDraft,
        depth: 8,
        max_depth: 8,
        ..mtp("block draft", pattern, DFLASH)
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
            let paused = report
                .events
                .iter()
                .find(|e| e.kind == AdaptiveEventKind::FallbackToPlain);
            assert!(
                paused.is_some_and(|e| e.verify_step <= by),
                "{}, {seed}: {:?}",
                case.name,
                report.events
            );
        }
    }
}

/// DFlash2 at its depth of 8.
const DFLASH: Cost = &[(0, 1.0), (1, 1.3), (3, 1.5), (8, 1.9)];

/// Replies whose predictable text comes in runs, or only late, keep up with the better of plain
/// decoding and the fixed depth too: a paused request drafts again (SW-7386).
#[test]
fn auto_keeps_up_where_predictable_text_comes_in_runs() {
    // What a reply of 256 tokens cannot make up for. A proposer that loses is found out after three
    // warm-up and twelve timed steps, which is 4 to 8 % of so short a reply, and tries again.
    let floor = |tokens: u64, pattern: Pattern, name: &str| match (tokens, pattern, name) {
        (256, Pattern::Independent(_), "block draft") => 0.92,
        (256, Pattern::Independent(_), "mtp, dear" | "lookup, dear") => 0.93,
        (256, Pattern::Independent(_), "mtp") => 0.94,
        (256, Pattern::Runs(5 | 10), "lookup, dear") => 0.93,
        _ => 0.95,
    };
    for tokens in [256, 600, 2000] {
        for pattern in [
            Pattern::Runs(5),
            Pattern::Runs(10),
            Pattern::Runs(20),
            Pattern::Runs(40),
            Pattern::Runs(60),
            Pattern::LateFrom(60),
            Pattern::LateFrom(130),
            Pattern::EarlyTo(150),
            Pattern::Independent(0.05),
        ] {
            for case in [
                mtp("mtp", pattern, MTP_CHEAP),
                mtp("mtp, dear", pattern, MTP_DEAR),
                block_draft(pattern),
                lookup("lookup", pattern, LOOKUP),
                lookup("lookup, dear", pattern, LOOKUP_DEAR),
            ] {
                let case = Case { tokens, ..case };
                let (auto, fixed) = (speed(case, None), speed(case, Some(case.depth)));
                let share = auto / fixed.max(1.0);
                println!(
                    "{tokens} {pattern:?} {}: auto {auto:.3}, depth {} {fixed:.3}, {share:.3}",
                    case.name, case.depth
                );
                assert!(
                    share >= floor(tokens, pattern, case.name),
                    "{tokens} {pattern:?} {}: auto {auto:.3}, depth {} {fixed:.3}, plain 1",
                    case.name,
                    case.depth
                );
            }
        }
    }
}

/// A proposer that was right for a while and then no more is paused within four windows' worth of
/// tokens, mostly: its good start does not keep it.
#[test]
fn a_proposer_that_stops_gaining_is_paused_soon() {
    let case = block_draft(Pattern::EarlyTo(150));
    let mut paused: Vec<u64> = (0..SEEDS)
        .map(|seed| {
            let report = run(case, None, seed).1.unwrap();
            let pause = |e: &&AdaptiveSpeculativeEvent| {
                e.kind == AdaptiveEventKind::FallbackToPlain && e.token_offset > 150
            };
            report.events.iter().find(pause).unwrap().token_offset - 150
        })
        .collect();
    paused.sort_unstable();
    assert!(paused[paused.len() / 2] <= 64, "{paused:?}");
}
