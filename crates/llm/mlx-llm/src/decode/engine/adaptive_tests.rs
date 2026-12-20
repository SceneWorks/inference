//! Pure-mock adaptive speculative engine tests for MLX (feature SW-F357, story SW-7237).
//!
//! Zero learned model weights or NN `.forward()` calls — exercises [`generate_speculative`]
//! with a deterministic mock [`SpeculativeTarget`], mock [`Proposer`], and fake [`DecodeClock`]
//! to verify:
//! - AC1: Cost-aware depth adaptation within advertised/provisioned bounds, bounded mid-request
//!   proposer switching (`Mtp <-> PromptLookup -> Plain`), catch-up continuity, pipelined plain
//!   handoff on a pause, drafting again after it, and anti-oscillation.
//! - AC2: Exact greedy parity and exact stochastic acceptance through rejection, penalties,
//!   rewindable constraints, stop tokens, caller stop, cancellation, and prefix-cache resume.
//! - AC3: Structured [`AdaptiveSpeculativeReport`] telemetry for adaptive runs, stayed-plain runs,
//!   and authoritative explicit `Off` / `{proposer, depth}` requests.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use core_llm::{
    with_decode_clock, AdaptiveEventKind, AutoCandidate, AutoSpeculativePlan, DecodeClock,
    ProposerKind, Speculative, SpeculativeProposer,
};
use mlx_rs::Array;

use super::*;
use crate::primitives::sampler::SamplingParams;

#[derive(Default)]
struct FakeClock(Cell<Duration>);

impl FakeClock {
    fn advance(&self, delta: Duration) {
        self.0.set(self.0.get() + delta);
    }

    /// The deterministic sum of scripted advances; never reads a host clock.
    fn scripted_ns(&self) -> u64 {
        self.0.get().as_nanos() as u64
    }
}

impl DecodeClock for FakeClock {
    fn now(&self) -> Duration {
        self.0.get()
    }
}

struct MockCache {
    len: i32,
}

struct MockRollback {
    provisioned_width: usize,
    armed: bool,
}

impl CacheRollback<MockCache> for MockRollback {
    fn label(&self) -> &'static str {
        "truncate"
    }

    fn begin(&mut self, _cache: &mut MockCache) -> Result<()> {
        self.armed = true;
        Ok(())
    }

    fn recover(&mut self, cache: &mut MockCache, keep: i32) -> Result<Rollback> {
        assert!(
            keep >= 0 && keep <= cache.len,
            "invalid rollback {keep} > {}",
            cache.len
        );
        assert!(
            (cache.len - keep) as usize <= self.provisioned_width + 1,
            "rollback exceeded provisioned width {}",
            self.provisioned_width
        );
        cache.len = keep;
        self.armed = false;
        Ok(Rollback::Direct)
    }
}

/// Pure-mock [`SpeculativeTarget`] emitting deterministic multi-logit rows (`[1, n, vocab]`) and
/// position-indexed hidden rows (`[1, n, 1]`) with zero learned model layers.
struct ScriptedTarget {
    vocab: usize,
    prompt_len: usize,
    sequence: Vec<i32>,
    clock: Rc<FakeClock>,
    plain_step: Duration,
    verify_extra_per_draft: Duration,
    expensive_after_step: Option<usize>,
    expensive_verify: Duration,
    cancel_on_forward: Option<(u64, CancelFlag)>,
    forwards: Cell<u64>,
    last_provisioned_width: Cell<usize>,
    supports_tree: bool,
    tree_forwards: Cell<u64>,
    /// Each forward's tokens, and the thread's read-backs before it.
    forwarded: RefCell<Vec<(usize, u64)>>,
    /// The position and the first token of each forward over drafts.
    anchors: RefCell<Vec<(usize, i32)>>,
}

impl ScriptedTarget {
    fn new(vocab: usize, prompt_len: usize, sequence: Vec<i32>, clock: Rc<FakeClock>) -> Self {
        Self {
            vocab,
            prompt_len,
            sequence,
            clock,
            plain_step: Duration::from_millis(10),
            verify_extra_per_draft: Duration::from_micros(600),
            expensive_after_step: None,
            expensive_verify: Duration::from_millis(24),
            cancel_on_forward: None,
            forwards: Cell::new(0),
            last_provisioned_width: Cell::new(0),
            supports_tree: false,
            tree_forwards: Cell::new(0),
            forwarded: RefCell::new(Vec::new()),
            anchors: RefCell::new(Vec::new()),
        }
    }

    fn target_token(&self, step_idx: usize) -> i32 {
        self.sequence
            .get(step_idx)
            .copied()
            .unwrap_or(((step_idx + 1) % self.vocab) as i32)
    }

    fn logits_for_position(&self, cache_pos: usize) -> Vec<f32> {
        let mut row = vec![-2.0f32; self.vocab];
        let step_idx = cache_pos.saturating_sub(self.prompt_len.saturating_sub(1));
        let top = (self.target_token(step_idx) as usize) % self.vocab;
        row[top] = 4.5;
        row[(top + 1) % self.vocab] = 3.2;
        row[(top + 2) % self.vocab] = 2.6;
        row[(top + 3) % self.vocab] = 1.9;
        row
    }
}

impl SpeculativeTarget for ScriptedTarget {
    type Cache = MockCache;
    type Rollback = MockRollback;

    fn new_cache(&self) -> MockCache {
        MockCache { len: 0 }
    }

    fn cache_len(&self, cache: &MockCache) -> i32 {
        cache.len
    }

    fn rollback(&self, width: usize) -> MockRollback {
        self.last_provisioned_width.set(width);
        MockRollback {
            provisioned_width: width,
            armed: false,
        }
    }

    fn forward(
        &self,
        cache: &mut MockCache,
        ids: &Array,
        _rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        let call = self.forwards.get() + 1;
        self.forwards.set(call);
        let n = ids.shape()[1] as usize;
        let reads = crate::primitives::sampler::host_transfers().reads;
        self.forwarded.borrow_mut().push((n, reads));
        let start = cache.len as usize;
        let is_prefill = start == 0 && n == self.prompt_len;
        if !is_prefill && n > 1 {
            MlxExecPolicy::new().materialize(ids)?;
            self.anchors.borrow_mut().push((start, ids.as_slice()[0]));
            let provisioned = self.last_provisioned_width.get();
            if provisioned > 0 {
                assert!(
                    n - 1 <= provisioned,
                    "verify drafts {} exceeded provisioned width {}",
                    n - 1,
                    provisioned
                );
            }
            let step_idx = start.saturating_sub(self.prompt_len);
            let cost = if self
                .expensive_after_step
                .is_some_and(|threshold| step_idx >= threshold)
            {
                self.expensive_verify
            } else {
                self.plain_step + self.verify_extra_per_draft * (n as u32 - 1)
            };
            self.clock.advance(cost);
        } else if !is_prefill {
            self.clock.advance(self.plain_step);
        }
        cache.len += n as i32;
        if let Some((trip_at, flag)) = &self.cancel_on_forward {
            if call == *trip_at {
                flag.cancel();
            }
        }
        let mut rows = Vec::with_capacity(n * self.vocab);
        for i in 0..n {
            rows.extend_from_slice(&self.logits_for_position(start + i));
        }
        let logits = match scope {
            LogitsScope::All => Array::from_slice(&rows, &[1, n as i32, self.vocab as i32]),
            LogitsScope::Last => {
                let last = &rows[(n - 1) * self.vocab..];
                Array::from_slice(last, &[1, self.vocab as i32])
            }
        };
        let hidden = if want_hidden {
            let h: Vec<f32> = (0..n).map(|i| (start + i) as f32).collect();
            Some(Array::from_slice(&h, &[1, n as i32, 1]))
        } else {
            None
        };
        Ok(TargetOutput { logits, hidden })
    }

    fn attention_label(&self) -> &'static str {
        "mock"
    }

    fn tree_unsupported(&self, _cache: &MockCache) -> Option<String> {
        if self.supports_tree {
            None
        } else {
            Some("this target verifies only linear proposals".into())
        }
    }

    fn forward_tree(
        &self,
        _cache: &mut MockCache,
        _inputs: &TreeInputs,
        _want_hidden: bool,
    ) -> Result<TargetOutput> {
        self.tree_forwards.set(self.tree_forwards.get() + 1);
        Err(Error::Msg(
            "unexpected forward_tree on non-tree-building primary".into(),
        ))
    }
}

struct MockPrimaryProposer {
    kind: ProposerKind,
    vocab: usize,
    prompt_len: usize,
    sequence: Vec<i32>,
    clock: Rc<FakeClock>,
    propose_cost: Duration,
    catch_up_cost: Duration,
    commit_cost: Duration,
    accurate_ranges: Vec<std::ops::Range<usize>>,
    emit_stochastic_dists: bool,
    propose_depths: Vec<usize>,
    catch_up_calls: Vec<(Vec<i32>, Option<usize>, i32)>,
    commits: usize,
}

impl MockPrimaryProposer {
    fn new(
        kind: ProposerKind,
        vocab: usize,
        prompt_len: usize,
        sequence: Vec<i32>,
        clock: Rc<FakeClock>,
        propose_cost: Duration,
        accurate_ranges: Vec<std::ops::Range<usize>>,
    ) -> Self {
        Self {
            kind,
            vocab,
            prompt_len,
            sequence,
            clock,
            propose_cost,
            catch_up_cost: Duration::ZERO,
            commit_cost: Duration::ZERO,
            accurate_ranges,
            emit_stochastic_dists: false,
            propose_depths: Vec::new(),
            catch_up_calls: Vec::new(),
            commits: 0,
        }
    }

    fn is_accurate(&self, step_idx: usize) -> bool {
        self.accurate_ranges.iter().any(|r| r.contains(&step_idx))
    }
}

impl Proposer<ScriptedTarget> for MockPrimaryProposer {
    fn kind(&self) -> ProposerKind {
        self.kind
    }

    fn wants_hidden(&self) -> bool {
        matches!(self.kind, ProposerKind::Mtp | ProposerKind::BlockDraft)
    }

    fn warm(
        &mut self,
        _target: &ScriptedTarget,
        _prompt: &[i32],
        _prompt_hidden: Option<&Array>,
    ) -> Result<Option<Array>> {
        Ok(None)
    }

    fn propose(
        &mut self,
        _target: &ScriptedTarget,
        ctx: &ProposeContext<'_>,
        _sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        self.propose_depths.push(ctx.max_drafts);
        self.clock.advance(self.propose_cost);
        let at = ctx.history.len().saturating_sub(self.prompt_len);
        let mut drafts = Vec::with_capacity(ctx.max_drafts);
        let mut dists = Vec::new();
        for i in 0..ctx.max_drafts {
            let step = at + i;
            let expected = self
                .sequence
                .get(step)
                .copied()
                .unwrap_or(((step + 1) % self.vocab) as i32);
            let tok = if self.is_accurate(step) {
                expected
            } else {
                ((expected as usize + 5) % self.vocab) as i32
            };
            drafts.push(tok);
            if self.emit_stochastic_dists {
                let alt = ((tok as usize + 1) % self.vocab) as i32;
                dists.push(vec![(tok, 0.7), (alt, 0.3)]);
            }
        }
        Ok(Proposal {
            drafts: Drafts::Host(drafts),
            dists,
            ..Proposal::default()
        })
    }

    fn commit(
        &mut self,
        _target: &ScriptedTarget,
        _cur: i32,
        _accepted: &[i32],
        _kept_hidden: Option<&Array>,
        _position: i32,
    ) -> Result<()> {
        self.clock.advance(self.commit_cost);
        self.commits += 1;
        Ok(())
    }

    fn catch_up(
        &mut self,
        _target: &ScriptedTarget,
        tokens: &[i32],
        preceding_hidden: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        let rows = preceding_hidden.map(|h| h.shape()[1] as usize);
        if let Some(h) = preceding_hidden {
            MlxExecPolicy::new().materialize(h)?;
            let vals: Vec<f32> = h.as_slice::<f32>().to_vec();
            for (i, &val) in vals.iter().enumerate() {
                assert_eq!(
                    val as i32,
                    position - 1 + i as i32,
                    "catch_up hidden row mismatch at offset {i}"
                );
            }
        }
        self.clock.advance(self.catch_up_cost);
        self.catch_up_calls.push((tokens.to_vec(), rows, position));
        Ok(())
    }
}

struct ForbidMask {
    allow: Vec<bool>,
    accepted: Vec<i32>,
    rewinds: usize,
}

impl ForbidMask {
    fn new(vocab: usize, forbidden: &[usize]) -> Self {
        let mut allow = vec![true; vocab];
        for &f in forbidden {
            allow[f] = false;
        }
        Self {
            allow,
            accepted: Vec::new(),
            rewinds: 0,
        }
    }
}

impl ConstraintMask for ForbidMask {
    fn allowed(&mut self) -> &[bool] {
        &self.allow
    }

    fn accept(&mut self, token: i32) {
        self.accepted.push(token);
    }
}

impl RewindableConstraintMask for ForbidMask {
    fn checkpoint(&self) -> usize {
        self.accepted.len()
    }

    fn rewind(&mut self, checkpoint: usize) {
        self.rewinds += 1;
        self.accepted.truncate(checkpoint);
    }
}

fn greedy_config(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        sampling: SamplingParams::default(),
        seed: Some(42),
        stop_tokens: Vec::new(),
    }
}

fn mtp_and_lookup_plan(recommended: u32, max_depth: u32) -> AutoSpeculativePlan {
    AutoSpeculativePlan {
        candidates: vec![
            AutoCandidate {
                proposer: ProposerKind::Mtp,
                recommended_depth: recommended,
                max_depth,
            },
            AutoCandidate {
                proposer: ProposerKind::PromptLookup,
                recommended_depth: 4,
                max_depth: 6,
            },
            AutoCandidate::plain(),
        ],
        fallbacks: Vec::new(),
    }
}

#[test]
fn adaptive_resizes_depth_switches_proposers_and_hands_off_to_pipelined_plain() {
    let vocab = 128;
    let prompt: Vec<i32> = (10..26).collect();
    let mut seq = Vec::new();
    // Phase 1 (0..75): open-ended non-repeating; MTP accurate -> depth grows 2 -> 3+.
    for i in 0..75 {
        seq.push(30 + (i % 90));
    }
    // Phase 2 (75..155): repeated prompt spans; MTP lags on verbatim spans while prompt_lookup
    // wins bounded probe.
    for i in 0..80 {
        seq.push(prompt[i % prompt.len()]);
    }
    // Phase 3 (155..215): open-ended non-repeating; prompt_lookup dries up, MTP catches up & wins back.
    for i in 0..60 {
        seq.push(30 + ((i * 7 + 13) % 90));
    }
    // Phase 4 (215..300): non-repeating tokens where MTP stops matching on expensive verify ->
    // demotes to pipelined plain!
    for i in 0..85 {
        seq.push((i * 17 + i * i) % 120);
    }

    let config = greedy_config(seq.len());
    let plain_clock = Rc::new(FakeClock::default());
    let plain_target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), plain_clock);
    let expected = generate_speculative(
        &plain_target,
        &mut NoProposer,
        SpeculativePrompt::Tokens(&prompt),
        &config,
        0,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            pipelining: Pipelining::Off,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(expected.output.tokens, seq);

    let clock = Rc::new(FakeClock::default());
    let mut target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    target.expensive_after_step = Some(215);
    target.expensive_verify = Duration::from_millis(24);
    let mut proposer = MockPrimaryProposer::new(
        ProposerKind::Mtp,
        vocab,
        prompt.len(),
        seq.clone(),
        clock.clone(),
        Duration::from_millis(8),
        vec![0..75, 155..215],
    );

    let run = with_decode_clock(Some(clock.clone()), || {
        generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            2,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                pipelining: Pipelining::Auto,
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(mtp_and_lookup_plan(2, 5)),
                provisioned_max_depth: Some(6),
                ..Default::default()
            },
        )
    })
    .unwrap();

    assert_eq!(run.output.tokens, expected.output.tokens);
    assert_eq!(run.output.finish_reason, FinishReason::MaxTokens);
    assert!(
        proposer
            .propose_depths
            .iter()
            .all(|&d| (1..=5).contains(&d)),
        "depths stayed in 1..=5: {:?}",
        proposer.propose_depths
    );
    assert!(
        proposer.propose_depths.iter().any(|&d| d > 2),
        "expected depth growth above 2: {:?}",
        proposer.propose_depths
    );
    assert!(
        proposer.catch_up_calls.len() >= 2,
        "expected catch-up after plain probe and PromptLookup switch-back: {:?}",
        proposer.catch_up_calls
    );
    assert!(
        run.stats.pipelined > 0,
        "demotion under Pipelining::Auto must hand off to pipelined plain decode"
    );

    let adaptive = run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("DecodeReport must carry adaptive_speculative telemetry");
    assert!(adaptive.adaptive);
    assert_eq!(adaptive.initial_proposer, ProposerKind::Mtp);
    assert_eq!(adaptive.initial_depth, 2);
    assert!(adaptive.depth_changes >= 1);
    assert!(adaptive.proposer_switches >= 2);
    assert!(adaptive.events.iter().any(|e| matches!(
        e.kind,
        AdaptiveEventKind::DepthIncreased | AdaptiveEventKind::DepthDecreased
    )));
    assert!(adaptive.events.iter().any(|e| {
        e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::PromptLookup
    }));
    assert!(adaptive.events.iter().any(|e| {
        e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::Mtp
    }));
    assert!(adaptive
        .events
        .iter()
        .any(|e| e.kind == AdaptiveEventKind::FallbackToPlain));
    assert_eq!(adaptive.final_proposer, ProposerKind::None);
    assert_eq!(adaptive.final_depth, 0);
    assert!(run.report.speculative_demoted_at.is_some());
    assert!(run.report.speculative_monitor.is_some_and(|m| m.demoted));

    let cost = adaptive.cost.as_ref().expect("timed cost summary present");
    assert!(cost.proposal_ns > 0);
    assert!(cost.verify_ns > 0);
    assert!(cost.total_ns > 0);
    assert_eq!(
        cost.committed_tokens,
        (seq.len() - 1) as u64,
        "cost must include every measured decode token after prefill, including the pipelined tail"
    );
    assert_eq!(
        cost.total_ns,
        clock.scripted_ns(),
        "all fake-clock decode work must be charged once"
    );
    assert!(cost.ms_per_committed_token().is_some_and(|ms| ms > 0.0));
}

#[test]
fn initial_off_pipelining_measures_every_plain_step_and_drains_discarded_work() {
    let prompt = [1, 2, 3, 4];
    let seq: Vec<i32> = (10..30).collect();
    for stop in [None, Some(18)] {
        let clock = Rc::new(FakeClock::default());
        let target = ScriptedTarget::new(64, prompt.len(), seq.clone(), clock.clone());
        let mut config = greedy_config(seq.len());
        config.stop_tokens.extend(stop);
        let run = with_decode_clock(Some(clock.clone()), || {
            generate_speculative(
                &target,
                &mut NoProposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                0,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    pipelining: Pipelining::Auto,
                    speculative_mode: Speculative::Off,
                    ..Default::default()
                },
            )
        })
        .unwrap();
        assert!(run.stats.pipelined > 0);
        let report = run.report.adaptive_speculative.as_ref().unwrap();
        assert_eq!(report.final_proposer, ProposerKind::None);
        let cost = report
            .cost
            .as_ref()
            .expect("plain pipelined decode has timed cost");
        let committed = match stop {
            None => {
                assert_eq!(run.output.tokens, seq);
                assert_eq!(run.stats.discarded, 0);
                seq.len() - 1
            }
            Some(stop) => {
                let stop_index = seq.iter().position(|&token| token == stop).unwrap();
                assert_eq!(run.output.tokens, seq[..stop_index]);
                assert_eq!(run.stats.discarded, 1);
                // The examined stop token counts as committed work in the ordinary step
                // accounting. The speculative look-ahead after it adds no committed token.
                stop_index
            }
        };
        let forwards = committed + run.stats.discarded;
        assert_eq!(cost.committed_tokens, committed as u64);
        assert_eq!(cost.verify_ns, (forwards as u64) * 10_000_000);
        assert_eq!(cost.total_ns, clock.scripted_ns());
        assert_eq!(cost.total_ns, cost.verify_ns);
        assert_eq!(cost.host_syncs, forwards as u64);
        assert_eq!(
            cost.ms_per_committed_token().unwrap(),
            10.0 * forwards as f64 / committed as f64
        );
    }
}

#[test]
fn adaptive_preserves_greedy_and_stochastic_semantics_through_penalties_constraints_stops_cancel_and_prefilled(
) {
    let vocab = 32;
    let prompt: Vec<i32> = (0..10).collect();
    let mut seq = Vec::new();
    for i in 0..24 {
        seq.push(((i * 3 + 11) % vocab) as i32);
    }
    for i in 0..24 {
        seq.push(prompt[i % prompt.len()]);
    }
    for i in 0..16 {
        seq.push(((i * 5 + 13) % vocab) as i32);
    }

    let run_pair = |config: &GenerationConfig,
                    forbidden: Option<&[usize]>,
                    stop_after_tokens: Option<usize>,
                    cancel_at_forward: Option<u64>,
                    prefilled: bool| {
        let ref_clock = Rc::new(FakeClock::default());
        let mut ref_target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), ref_clock);
        let ref_cancel = CancelFlag::new();
        if let Some(trip) = cancel_at_forward {
            ref_target.cancel_on_forward = Some((trip, ref_cancel.clone()));
        }
        let mut ref_mask = forbidden.map(|f| ForbidMask::new(vocab, f));
        let ref_emitted = RefCell::new(0usize);
        let ref_stop = || stop_after_tokens.is_some_and(|n| *ref_emitted.borrow() >= n);
        let mut ref_cache = ref_target.new_cache();
        let ref_run = if prefilled {
            let prefill = ref_target
                .forward(
                    &mut ref_cache,
                    &input_ids(&prompt),
                    0,
                    LogitsScope::Last,
                    false,
                )
                .unwrap();
            generate_speculative(
                &ref_target,
                &mut NoProposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut ref_cache,
                    logits: prefill.logits,
                    hidden: None,
                    history: &prompt,
                    position_delta: 0,
                },
                config,
                0,
                &ref_cancel,
                &mut |ev| {
                    if matches!(ev, StreamEvent::Token { .. }) {
                        *ref_emitted.borrow_mut() += 1;
                    }
                },
                EngineOptions {
                    constraint: ref_mask
                        .as_mut()
                        .map(|m| m as &mut dyn RewindableConstraintMask),
                    pipelining: Pipelining::Off,
                    ..Default::default()
                },
            )
            .unwrap()
        } else {
            generate_speculative(
                &ref_target,
                &mut NoProposer,
                SpeculativePrompt::Tokens(&prompt),
                config,
                0,
                &ref_cancel,
                &mut |ev| {
                    if matches!(ev, StreamEvent::Token { .. }) {
                        *ref_emitted.borrow_mut() += 1;
                    }
                },
                EngineOptions {
                    constraint: ref_mask
                        .as_mut()
                        .map(|m| m as &mut dyn RewindableConstraintMask),
                    should_stop: stop_after_tokens.map(|_| &ref_stop as &dyn Fn() -> bool),
                    pipelining: Pipelining::Off,
                    ..Default::default()
                },
            )
            .unwrap()
        };

        let clock = Rc::new(FakeClock::default());
        let mut target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
        let cancel = CancelFlag::new();
        if let Some(trip) = cancel_at_forward {
            target.cancel_on_forward = Some((trip, cancel.clone()));
        }
        let mut proposer = MockPrimaryProposer::new(
            ProposerKind::Mtp,
            vocab,
            prompt.len(),
            seq.clone(),
            clock.clone(),
            Duration::from_millis(4),
            vec![0..18, 24..48],
        );
        proposer.emit_stochastic_dists = config.sampling.temperature > 0.0;
        let mut mask = forbidden.map(|f| ForbidMask::new(vocab, f));
        let emitted = RefCell::new(0usize);
        let stop_fn = || stop_after_tokens.is_some_and(|n| *emitted.borrow() >= n);
        let mut cache = target.new_cache();
        let adaptive_run = with_decode_clock(Some(clock), || {
            if prefilled {
                let prefill = target
                    .forward(&mut cache, &input_ids(&prompt), 0, LogitsScope::Last, true)
                    .unwrap();
                generate_speculative(
                    &target,
                    &mut proposer,
                    SpeculativePrompt::Prefilled {
                        cache: &mut cache,
                        logits: prefill.logits,
                        hidden: prefill.hidden,
                        history: &prompt,
                        position_delta: 0,
                    },
                    config,
                    2,
                    &cancel,
                    &mut |ev| {
                        if matches!(ev, StreamEvent::Token { .. }) {
                            *emitted.borrow_mut() += 1;
                        }
                    },
                    EngineOptions {
                        constraint: mask
                            .as_mut()
                            .map(|m| m as &mut dyn RewindableConstraintMask),
                        pipelining: Pipelining::Off,
                        speculative_mode: Speculative::Auto,
                        adaptive_plan: Some(mtp_and_lookup_plan(2, 4)),
                        provisioned_max_depth: Some(6),
                        ..Default::default()
                    },
                )
            } else {
                generate_speculative(
                    &target,
                    &mut proposer,
                    SpeculativePrompt::Tokens(&prompt),
                    config,
                    2,
                    &cancel,
                    &mut |ev| {
                        if matches!(ev, StreamEvent::Token { .. }) {
                            *emitted.borrow_mut() += 1;
                        }
                    },
                    EngineOptions {
                        constraint: mask
                            .as_mut()
                            .map(|m| m as &mut dyn RewindableConstraintMask),
                        should_stop: stop_after_tokens.map(|_| &stop_fn as &dyn Fn() -> bool),
                        pipelining: Pipelining::Auto,
                        speculative_mode: Speculative::Auto,
                        adaptive_plan: Some(mtp_and_lookup_plan(2, 4)),
                        provisioned_max_depth: Some(6),
                        ..Default::default()
                    },
                )
            }
        })
        .unwrap();

        (ref_run, ref_mask, adaptive_run, mask)
    };

    // Case A: Greedy + repetition & presence penalties.
    let mut pen = greedy_config(48);
    pen.sampling.repetition_penalty = 1.4;
    pen.sampling.repetition_context = 12;
    pen.sampling.presence_penalty = 0.6;
    let (r, _, a, _) = run_pair(&pen, None, None, None, false);
    assert_eq!(
        a.output.tokens, r.output.tokens,
        "greedy + penalties parity"
    );
    assert_eq!(a.output.finish_reason, r.output.finish_reason);

    // Case B: Greedy + rewindable constraint mask.
    let forbidden = [0usize, 1, 11, 14, 17];
    let (r, rm, a, am) = run_pair(&greedy_config(48), Some(&forbidden), None, None, false);
    assert_eq!(
        a.output.tokens, r.output.tokens,
        "greedy + constraint parity"
    );
    assert_eq!(am.as_ref().unwrap().accepted, a.output.tokens);
    assert_eq!(rm.as_ref().unwrap().accepted, r.output.tokens);
    assert!(a
        .output
        .tokens
        .iter()
        .all(|&t| !forbidden.contains(&(t as usize))));

    // Case C: Greedy + stop token.
    let mut with_stop = greedy_config(48);
    with_stop.stop_tokens = vec![seq[27]];
    let (r, _, a, _) = run_pair(&with_stop, None, None, None, false);
    assert_eq!(
        a.output.tokens, r.output.tokens,
        "greedy + stop_token parity"
    );
    assert_eq!(a.output.finish_reason, FinishReason::StopToken);
    assert_eq!(r.output.finish_reason, FinishReason::StopToken);

    // Case D: Greedy + caller `should_stop`.
    let (r, _, a, _) = run_pair(&greedy_config(48), None, Some(21), None, false);
    assert_eq!(
        a.output.tokens, r.output.tokens,
        "greedy + should_stop parity"
    );
    assert_eq!(a.output.finish_reason, FinishReason::Stopped);
    assert_eq!(a.output.tokens.len(), 21);

    // Case E: Greedy + mid-run cancellation.
    let (_, _, a, _) = run_pair(&greedy_config(48), None, None, Some(7), false);
    assert_eq!(a.output.finish_reason, FinishReason::Cancelled);
    assert!(a.output.tokens.len() < 48);

    // Case F: Greedy + Prefilled (prefix-cache resume).
    let (r, _, a, _) = run_pair(&greedy_config(48), None, None, None, true);
    assert_eq!(
        a.output.tokens, r.output.tokens,
        "prefilled prefix-resume parity"
    );
    assert_eq!(a.output.finish_reason, FinishReason::MaxTokens);

    // Case G: Stochastic sampling + penalties + rewindable constraint.
    let mut stoch = greedy_config(48);
    stoch.sampling.temperature = 0.8;
    stoch.sampling.top_p = 0.9;
    stoch.sampling.top_k = 6;
    stoch.sampling.repetition_penalty = 1.25;
    stoch.sampling.repetition_context = 10;
    stoch.sampling.presence_penalty = 0.3;
    let (_, _, a_stoch, am_stoch) = run_pair(&stoch, Some(&forbidden), None, None, false);
    assert_eq!(a_stoch.output.finish_reason, FinishReason::MaxTokens);
    assert_eq!(a_stoch.output.tokens.len(), 48);
    assert!(
        a_stoch
            .output
            .tokens
            .iter()
            .all(|&t| (0..vocab as i32).contains(&t) && !forbidden.contains(&(t as usize))),
        "stochastic run emitted forbidden or out-of-range token"
    );
    assert_eq!(
        am_stoch.as_ref().unwrap().accepted,
        a_stoch.output.tokens,
        "constraint accepted trail must match emitted stochastic tokens exactly"
    );
    assert!(a_stoch.report.adaptive_speculative.is_some());
}

#[test]
fn explicit_off_and_explicit_proposer_are_authoritative_and_auto_stayed_plain_reports_reason() {
    let vocab = 32;
    let prompt: Vec<i32> = (0..8).collect();
    let seq: Vec<i32> = (8..48).map(|x| x % vocab as i32).collect();
    let config = greedy_config(36);

    // 1) Explicit Off.
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    let off = with_decode_clock(Some(clock), || {
        generate_speculative(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Off,
                plain_reason: Some("speculative: disabled by request".into()),
                ..Default::default()
            },
        )
    })
    .unwrap();
    let off_adaptive = off
        .report
        .adaptive_speculative
        .expect("Off emits AdaptiveSpeculativeReport");
    assert!(!off_adaptive.adaptive);
    assert_eq!(off_adaptive.initial_proposer, ProposerKind::None);
    assert_eq!(off_adaptive.final_proposer, ProposerKind::None);
    assert_eq!(off_adaptive.depth_changes, 0);
    assert_eq!(off_adaptive.proposer_switches, 0);
    assert_eq!(
        off_adaptive.plain_reason.as_deref(),
        Some("speculative: disabled by request")
    );

    // 2) Explicit Proposer { PromptLookup, depth: 3 } with 0% accuracy & expensive verify.
    let clock = Rc::new(FakeClock::default());
    let mut target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    target.expensive_after_step = Some(0);
    target.expensive_verify = Duration::from_millis(25);
    let mut wrong = MockPrimaryProposer::new(
        ProposerKind::PromptLookup,
        vocab,
        prompt.len(),
        seq.clone(),
        clock.clone(),
        Duration::from_millis(5),
        vec![],
    );
    let explicit = with_decode_clock(Some(clock), || {
        generate_speculative(
            &target,
            &mut wrong,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                pipelining: Pipelining::Auto,
                speculative_mode: Speculative::proposer(SpeculativeProposer::PromptLookup, 3),
                ..Default::default()
            },
        )
    })
    .unwrap();
    assert_eq!(explicit.output.tokens, seq[..36]);
    assert_eq!(explicit.report.speculative_demoted_at, None);
    let exp_adaptive = explicit
        .report
        .adaptive_speculative
        .expect("explicit proposer emits AdaptiveSpeculativeReport");
    assert!(!exp_adaptive.adaptive);
    assert_eq!(exp_adaptive.initial_proposer, ProposerKind::PromptLookup);
    assert_eq!(exp_adaptive.final_proposer, ProposerKind::PromptLookup);
    assert_eq!(exp_adaptive.initial_depth, 3);
    assert_eq!(exp_adaptive.final_depth, 3);
    assert_eq!(exp_adaptive.depth_changes, 0);
    assert_eq!(exp_adaptive.proposer_switches, 0);
    assert!(wrong.propose_depths.iter().take(30).all(|&d| d == 3));

    // 3) Auto with no eligible speculative proposer: stays plain with StayedPlain event + reason.
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    let plain_plan = AutoSpeculativePlan {
        candidates: vec![AutoCandidate::plain()],
        fallbacks: vec!["speculative: no eligible proposer advertised".into()],
    };
    let stayed = with_decode_clock(Some(clock), || {
        generate_speculative(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(plain_plan),
                plain_reason: Some("speculative: no eligible proposer advertised".into()),
                ..Default::default()
            },
        )
    })
    .unwrap();
    let stayed_adaptive = stayed
        .report
        .adaptive_speculative
        .expect("Auto stayed-plain emits AdaptiveSpeculativeReport");
    assert!(stayed_adaptive.adaptive);
    assert_eq!(stayed_adaptive.final_proposer, ProposerKind::None);
    assert_eq!(stayed_adaptive.final_depth, 0);
    assert!(stayed_adaptive
        .events
        .iter()
        .any(|e| e.kind == AdaptiveEventKind::StayedPlain));
    assert_eq!(
        stayed_adaptive.plain_reason.as_deref(),
        Some("speculative: no eligible proposer advertised")
    );
}

#[test]
fn adaptive_switch_to_prompt_lookup_runs_linear_when_primary_does_not_build_trees_under_tree_rows()
{
    let vocab = 128;
    // Prompt contains a repeated prefix (`10, 11, 12`) with two distinct continuations
    // (`13, 14, 15` and `20, 21, 22`) so `NgramProposer::propose_tree` would build a branching
    // tree if called, while linear `propose` stays within provisioned `k`.
    let prompt: Vec<i32> = vec![
        10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 20, 21, 22, 23, 24, 10, 11, 12, 13, 14, 15,
    ];
    let mut seq = Vec::new();
    for i in 0..32 {
        seq.push(40 + (i % 70));
    }
    let repeated_branch = [
        10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 20, 21, 22, 23, 24,
    ];
    for i in 0..96 {
        seq.push(repeated_branch[i % repeated_branch.len()]);
    }
    let config = greedy_config(seq.len());

    for primary_kind in [ProposerKind::Mtp, ProposerKind::DraftModel] {
        let clock = Rc::new(FakeClock::default());
        let mut target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
        target.supports_tree = true;
        let mut proposer = MockPrimaryProposer::new(
            primary_kind,
            vocab,
            prompt.len(),
            seq.clone(),
            clock.clone(),
            Duration::from_millis(8),
            std::iter::once(0..32).collect(),
        );
        let plan = AutoSpeculativePlan {
            candidates: vec![
                AutoCandidate {
                    proposer: primary_kind,
                    recommended_depth: 2,
                    max_depth: 4,
                },
                AutoCandidate {
                    proposer: ProposerKind::PromptLookup,
                    recommended_depth: 4,
                    max_depth: 6,
                },
                AutoCandidate::plain(),
            ],
            fallbacks: Vec::new(),
        };

        let run = with_decode_clock(Some(clock), || {
            generate_speculative(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                2,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    pipelining: Pipelining::Auto,
                    speculative_mode: Speculative::Auto,
                    tree_rows: 16,
                    adaptive_plan: Some(plan),
                    provisioned_max_depth: Some(6),
                    ..Default::default()
                },
            )
        })
        .unwrap();

        assert_eq!(
            run.output.tokens, seq,
            "exact token parity for primary {:?}",
            primary_kind
        );
        assert_eq!(
            target.tree_forwards.get(),
            0,
            "non-tree primary {:?} must never call forward_tree after switching to PromptLookup",
            primary_kind
        );
        assert_eq!(
            run.stats.tree.as_ref().map(|t| t.tree_passes),
            Some(0),
            "every verify pass must remain linear for {:?}",
            primary_kind
        );
        let adaptive = run
            .report
            .adaptive_speculative
            .expect("adaptive report present");
        assert!(
            adaptive.events.iter().any(|e| {
                e.kind == AdaptiveEventKind::ProposerSwitched
                    && e.to_proposer == ProposerKind::PromptLookup
            }),
            "expected switch from {:?} to PromptLookup: {:?}",
            primary_kind,
            adaptive.events
        );
    }
}

#[test]
fn adaptive_charges_mtp_catch_up_to_switch_cost_and_summary() {
    let vocab = 128;
    let prompt: Vec<i32> = (10..26).collect();
    let mut seq = Vec::new();
    // Phase 1 (0..45): open-ended; MTP warms depth 2.
    for i in 0..45 {
        seq.push(30 + (i % 90));
    }
    // Phase 2 (45..125): repeated prompt spans; MTP misses while PromptLookup wins probe and
    // buffers tokens for MTP catch-up.
    for i in 0..80 {
        seq.push(prompt[i % prompt.len()]);
    }
    // Phase 3 (125..195): open-ended; PromptLookup dries up and triggers MTP switch-back probe.
    for i in 0..70 {
        seq.push(30 + ((i * 7 + 13) % 90));
    }
    let config = greedy_config(seq.len());

    #[derive(Clone, Copy)]
    enum CatchUpTier {
        Zero,
        Small,
        Expensive,
    }

    let run_tier = |tier: CatchUpTier| {
        let clock = Rc::new(FakeClock::default());
        let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
        let mut proposer = MockPrimaryProposer::new(
            ProposerKind::Mtp,
            vocab,
            prompt.len(),
            seq.clone(),
            clock.clone(),
            Duration::from_millis(6),
            vec![0..45, 125..195],
        );
        proposer.catch_up_cost = match tier {
            CatchUpTier::Zero => Duration::ZERO,
            CatchUpTier::Small => Duration::from_millis(5),
            CatchUpTier::Expensive => Duration::from_millis(250),
        };
        let run = with_decode_clock(Some(clock), || {
            generate_speculative(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                2,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    pipelining: Pipelining::Auto,
                    speculative_mode: Speculative::Auto,
                    adaptive_plan: Some(mtp_and_lookup_plan(2, 5)),
                    provisioned_max_depth: Some(6),
                    ..Default::default()
                },
            )
        })
        .unwrap();
        assert_eq!(run.output.tokens, seq);
        (run, proposer.catch_up_calls.len() as u64)
    };

    let (zero_run, zero_catchups) = run_tier(CatchUpTier::Zero);
    let (small_run, small_catchups) = run_tier(CatchUpTier::Small);
    let (dear_run, dear_catchups) = run_tier(CatchUpTier::Expensive);

    assert!(zero_catchups >= 2, "expected plain + switch-back catch-up");
    assert_eq!(small_catchups, zero_catchups);
    assert!(dear_catchups >= 2, "expected plain + switch-back catch-up");

    let zero_adaptive = zero_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let small_adaptive = small_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let dear_adaptive = dear_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");

    // Cheap catch-up still switches back to MTP.
    assert!(small_adaptive.events.iter().any(|e| {
        e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::Mtp
    }));
    // Exact nanosecond accounting: every 5 ms catch-up appears in both `proposal_ns` and
    // `total_ns` (which feed `AdaptiveCostSummary::proposal_ms` and `total_ms`).
    let zero_cost = zero_adaptive.cost.expect("zero cost summary");
    let small_cost = small_adaptive.cost.expect("small cost summary");
    assert_eq!(
        small_cost.proposal_ns - zero_cost.proposal_ns,
        small_catchups * 5_000_000
    );
    assert_eq!(
        small_cost.total_ns - zero_cost.total_ns,
        small_catchups * 5_000_000
    );

    // Expensive catch-up is charged into both AdaptiveCostSummary and the switch-back probe,
    // causing the probe to revert rather than switching to MTP at a net loss.
    let dear_cost = dear_adaptive.cost.expect("dear cost summary");
    assert!(
        dear_cost.proposal_ns >= dear_catchups * 250_000_000,
        "catch-up work must be included in proposal_ns: {:?}",
        dear_cost
    );
    assert!(
        dear_cost.total_ns >= dear_cost.proposal_ns,
        "catch-up work must be included in total_ns: {:?}",
        dear_cost
    );
    assert!(
        dear_adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProbeReverted
                && e.from_proposer == ProposerKind::Mtp
                && e.to_proposer == ProposerKind::PromptLookup
                && e.reason.contains("catch-up")
        }),
        "expensive catch-up must revert the MTP switch-back probe: {:?}",
        dear_adaptive.events
    );
    assert!(
        !dear_adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::Mtp
        }),
        "expensive catch-up must not commit a switch back to MTP: {:?}",
        dear_adaptive.events
    );
}

#[test]
fn adaptive_charges_draft_model_catch_up_to_switch_cost_and_summary() {
    use crate::decode::proposers::DraftModelProposer;

    struct ScriptedDraft {
        vocab: usize,
        prompt_len: usize,
        sequence: Vec<i32>,
        clock: Rc<FakeClock>,
        step_cost: Duration,
        replay_cost: Duration,
        accurate_ranges: Vec<std::ops::Range<usize>>,
        replay_lens: RefCell<Vec<usize>>,
    }

    impl ScriptedDraft {
        fn is_accurate(&self, step_idx: usize) -> bool {
            self.accurate_ranges.iter().any(|r| r.contains(&step_idx))
        }

        fn draft_token(&self, step_idx: usize) -> i32 {
            let expected = self
                .sequence
                .get(step_idx)
                .copied()
                .unwrap_or(((step_idx + 1) % self.vocab) as i32);
            if self.is_accurate(step_idx) {
                expected
            } else {
                ((expected as usize + 5) % self.vocab) as i32
            }
        }
    }

    impl SpeculativeTarget for ScriptedDraft {
        type Cache = MockCache;
        type Rollback = MockRollback;

        fn new_cache(&self) -> MockCache {
            MockCache { len: 0 }
        }

        fn cache_len(&self, cache: &MockCache) -> i32 {
            cache.len
        }

        fn rollback(&self, width: usize) -> MockRollback {
            MockRollback {
                provisioned_width: width,
                armed: false,
            }
        }

        fn forward(
            &self,
            cache: &mut MockCache,
            ids: &Array,
            _rope_offset: i32,
            _scope: LogitsScope,
            _want_hidden: bool,
        ) -> Result<TargetOutput> {
            let n = ids.shape()[1] as usize;
            let start = cache.len as usize;
            let is_prefill = start == 0 && n == self.prompt_len;
            if !is_prefill {
                // Plain-probe catch-up feeds the 2 probed tokens right after prefill; switch-back
                // catch-up replays the >2 inactive tokens accumulated during PromptLookup.
                if (start == self.prompt_len && n == 2) || n > 2 {
                    self.replay_lens.borrow_mut().push(n);
                    self.clock.advance(self.replay_cost);
                } else {
                    self.clock.advance(self.step_cost);
                }
            }
            cache.len += n as i32;
            let last_pos = start + n - 1;
            let step_idx = last_pos.saturating_sub(self.prompt_len.saturating_sub(1));
            let mut row = vec![-2.0f32; self.vocab];
            row[(self.draft_token(step_idx) as usize) % self.vocab] = 4.5;
            Ok(TargetOutput {
                logits: Array::from_slice(&row, &[1, self.vocab as i32]),
                hidden: None,
            })
        }

        fn attention_label(&self) -> &'static str {
            "mock"
        }
    }

    let vocab = 128;
    let prompt: Vec<i32> = (10..26).collect();
    let mut seq = Vec::new();
    // Phase 1 (0..45): open-ended; DraftModel matches accurately.
    for i in 0..45 {
        seq.push(30 + (i % 90));
    }
    // Phase 2 (45..125): repeated prompt spans; DraftModel misses while PromptLookup wins probe
    // and accumulates an inactive backlog for DraftModel catch-up.
    for i in 0..80 {
        seq.push(prompt[i % prompt.len()]);
    }
    // Phase 3 (125..195): open-ended; PromptLookup dries up and triggers DraftModel switch-back
    // probe whose catch-up replay runs inside `Proposer::catch_up` (`switch_overhead_ns`).
    for i in 0..70 {
        seq.push(30 + ((i * 7 + 13) % 90));
    }
    let config = greedy_config(seq.len());
    let plan = AutoSpeculativePlan {
        candidates: vec![
            AutoCandidate {
                proposer: ProposerKind::DraftModel,
                recommended_depth: 2,
                max_depth: 5,
            },
            AutoCandidate {
                proposer: ProposerKind::PromptLookup,
                recommended_depth: 4,
                max_depth: 6,
            },
            AutoCandidate::plain(),
        ],
        fallbacks: Vec::new(),
    };

    #[derive(Clone, Copy)]
    enum CatchUpTier {
        Zero,
        Small,
        Expensive,
    }

    let run_tier = |tier: CatchUpTier| {
        let clock = Rc::new(FakeClock::default());
        let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
        let draft = ScriptedDraft {
            vocab,
            prompt_len: prompt.len(),
            sequence: seq.clone(),
            clock: clock.clone(),
            step_cost: Duration::from_millis(3),
            replay_cost: match tier {
                CatchUpTier::Zero => Duration::ZERO,
                CatchUpTier::Small => Duration::from_millis(5),
                CatchUpTier::Expensive => Duration::from_millis(250),
            },
            accurate_ranges: vec![0..45, 125..195],
            replay_lens: RefCell::new(Vec::new()),
        };
        let mut proposer = DraftModelProposer::new(&draft, 6);
        let run = with_decode_clock(Some(clock), || {
            generate_speculative(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                2,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    pipelining: Pipelining::Auto,
                    speculative_mode: Speculative::Auto,
                    adaptive_plan: Some(plan.clone()),
                    provisioned_max_depth: Some(6),
                    ..Default::default()
                },
            )
        })
        .unwrap();
        assert_eq!(run.output.tokens, seq);
        let replays = draft.replay_lens.borrow().clone();
        (run, replays)
    };

    let (zero_run, zero_replays) = run_tier(CatchUpTier::Zero);
    let (small_run, small_replays) = run_tier(CatchUpTier::Small);
    let (dear_run, dear_replays) = run_tier(CatchUpTier::Expensive);

    assert!(
        zero_replays.len() >= 2 && zero_replays.iter().any(|&n| n > 2),
        "expected plain probe and switch-back replay catch-ups: {zero_replays:?}"
    );
    assert_eq!(small_replays, zero_replays);
    assert!(
        dear_replays.len() >= 2 && dear_replays.iter().any(|&n| n > 2),
        "expected plain probe and switch-back replay catch-ups: {dear_replays:?}"
    );

    let zero_adaptive = zero_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let small_adaptive = small_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let dear_adaptive = dear_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");

    // Cheap catch-up still switches back to DraftModel.
    assert!(
        small_adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProposerSwitched
                && e.to_proposer == ProposerKind::DraftModel
        }),
        "expected cheap catch-up to switch back to DraftModel: {:?}",
        small_adaptive.events
    );
    let zero_cost = zero_adaptive.cost.expect("zero cost summary");
    let small_cost = small_adaptive.cost.expect("small cost summary");
    let small_count = small_replays.len() as u64;
    assert_eq!(
        small_cost.proposal_ns - zero_cost.proposal_ns,
        small_count * 5_000_000
    );
    assert_eq!(
        small_cost.total_ns - zero_cost.total_ns,
        small_count * 5_000_000
    );

    // Expensive catch-up is charged to switch_overhead_ns (not filtered out as a host stall by
    // Stretch::of), causing the switch-back probe to revert rather than switching at a net loss.
    let dear_cost = dear_adaptive.cost.expect("dear cost summary");
    let dear_count = dear_replays.len() as u64;
    assert!(
        dear_cost.proposal_ns >= dear_count * 250_000_000,
        "draft catch-up work must be included in proposal_ns: {:?}",
        dear_cost
    );
    assert!(
        dear_cost.total_ns >= dear_cost.proposal_ns,
        "draft catch-up work must be included in total_ns: {:?}",
        dear_cost
    );
    assert!(
        dear_adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProbeReverted
                && e.from_proposer == ProposerKind::DraftModel
                && e.to_proposer == ProposerKind::PromptLookup
                && e.reason.contains("catch-up")
        }),
        "expensive draft catch-up must revert the DraftModel switch-back probe: {:?}",
        dear_adaptive.events
    );
    assert!(
        !dear_adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProposerSwitched
                && e.to_proposer == ProposerKind::DraftModel
        }),
        "expensive draft catch-up must not commit a switch back to DraftModel: {:?}",
        dear_adaptive.events
    );
}

#[test]
fn phase_timings_record_verify_decide_commit_and_pipelined_without_model_weights() {
    fn phase_nanos(report: &core_llm::DecodeReport) -> Option<(u128, u128, u128)> {
        report.phase_timings.map(|p| {
            (
                p.target_verify.as_nanos(),
                p.decide_host.as_nanos(),
                p.commit.as_nanos(),
            )
        })
    }

    let vocab = 16;
    let prompt = vec![1, 2, 3, 4];
    let seq: Vec<i32> = (0..16).map(|i| ((i + 5) % vocab) as i32).collect();

    // 1. Speculative linear run records target_verify and proposer commit timings under FakeClock.
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    let mut proposer = MockPrimaryProposer::new(
        ProposerKind::Mtp,
        vocab,
        prompt.len(),
        seq.clone(),
        clock.clone(),
        Duration::new(0, 1_000_000),
        std::iter::once(0..16).collect(),
    );
    proposer.commit_cost = Duration::new(0, 500_000);
    let config = GenerationConfig {
        max_new_tokens: 9,
        sampling: SamplingParams::default(),
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let spec_run = with_decode_clock(Some(clock.clone()), || {
        generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            2,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::proposer(SpeculativeProposer::Mtp, 2),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    let (verify_ns, _, commit_ns) =
        phase_nanos(&spec_run.report).expect("phase_timings must be recorded when clocked");
    assert!(verify_ns > 0, "{:?}", spec_run.report.phase_timings);
    assert_eq!(
        commit_ns,
        (proposer.commits as u128) * 500_000,
        "{:?}",
        spec_run.report.phase_timings
    );
    assert_eq!(spec_run.report.sampler_path(), "device");

    // 2. Sampled + constrained production shape (temperature=0.4, top_p=0.9) records host path.
    let sampled_config = GenerationConfig {
        max_new_tokens: 6,
        sampling: SamplingParams {
            temperature: 0.4,
            top_p: 0.9,
            ..Default::default()
        },
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let mut mask = ForbidMask::new(vocab, &[15]);
    let sampled_run = with_decode_clock(Some(clock.clone()), || {
        generate_speculative(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &sampled_config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                constraint: Some(&mut mask),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    let (s_verify_ns, _, _) = phase_nanos(&sampled_run.report).expect("sampled phase_timings");
    assert!(s_verify_ns > 0);
    assert!(
        sampled_run.report.sampler_path().starts_with("device")
            || sampled_run.report.sampler_path().starts_with("host")
    );

    // 3. Pipelined plain run records target_verify without inventing draft_time.
    let pipe_run = with_decode_clock(Some(clock), || {
        generate_speculative(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
    })
    .unwrap();
    let (p_verify_ns, _, _) = phase_nanos(&pipe_run.report).expect("pipelined phase_timings");
    assert!(p_verify_ns > 0);
    assert_eq!(pipe_run.report.draft_time, None);

    // 4. Untimed run leaves phase_timings as None.
    let untimed = with_decode_clock(None, || {
        generate_speculative(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions::default(),
        )
    })
    .unwrap();
    assert_eq!(phase_nanos(&untimed.report), None);
}

#[test]
fn adaptive_tree_sizing_updates_budget_on_mlx_engine() {
    use core_llm::DraftTree;

    struct TreeMockCache(i32);

    struct TreeMockRollback;
    impl CacheRollback<TreeMockCache> for TreeMockRollback {
        fn label(&self) -> &'static str {
            "truncate"
        }
        fn begin(&mut self, _cache: &mut TreeMockCache) -> Result<()> {
            Ok(())
        }
        fn recover(&mut self, cache: &mut TreeMockCache, keep: i32) -> Result<Rollback> {
            cache.0 = keep;
            Ok(Rollback::Direct)
        }
    }

    struct TreeMockTarget {
        vocab: usize,
        prompt_len: usize,
        sequence: Vec<i32>,
        clock: Rc<FakeClock>,
    }

    impl TreeMockTarget {
        fn logits_row(&self, cache_pos: usize) -> Vec<f32> {
            let mut row = vec![-2.0f32; self.vocab];
            let step_idx = cache_pos.saturating_sub(self.prompt_len.saturating_sub(1));
            let tok = self
                .sequence
                .get(step_idx)
                .copied()
                .unwrap_or(((step_idx + 1) % self.vocab) as i32);
            row[(tok as usize) % self.vocab] = 5.0;
            row
        }
    }

    impl SpeculativeTarget for TreeMockTarget {
        type Cache = TreeMockCache;
        type Rollback = TreeMockRollback;

        fn new_cache(&self) -> TreeMockCache {
            TreeMockCache(0)
        }
        fn cache_len(&self, cache: &TreeMockCache) -> i32 {
            cache.0
        }
        fn rollback(&self, _width: usize) -> TreeMockRollback {
            TreeMockRollback
        }
        fn forward(
            &self,
            cache: &mut TreeMockCache,
            ids: &Array,
            _rope_offset: i32,
            scope: LogitsScope,
            want_hidden: bool,
        ) -> Result<TargetOutput> {
            let n = ids.shape()[1] as usize;
            let start = cache.0 as usize;
            if start > 0 {
                self.clock.advance(Duration::from_millis(10));
            }
            cache.0 += n as i32;
            let mut rows = Vec::with_capacity(n * self.vocab);
            for i in 0..n {
                rows.extend_from_slice(&self.logits_row(start + i));
            }
            let logits = match scope {
                LogitsScope::All => Array::from_slice(&rows, &[1, n as i32, self.vocab as i32]),
                LogitsScope::Last => {
                    Array::from_slice(&rows[(n - 1) * self.vocab..], &[1, self.vocab as i32])
                }
            };
            let hidden = want_hidden.then(|| Array::zeros::<f32>(&[1, n as i32, 1]).unwrap());
            Ok(TargetOutput { logits, hidden })
        }
        fn attention_label(&self) -> &'static str {
            "mock"
        }
        fn tree_unsupported(&self, _cache: &TreeMockCache) -> Option<String> {
            None
        }
        fn forward_tree(
            &self,
            cache: &mut TreeMockCache,
            inputs: &TreeInputs,
            want_hidden: bool,
        ) -> Result<TargetOutput> {
            let rows = inputs.ids.shape()[1] as usize;
            let depths: Vec<usize> = inputs
                .positions
                .iter()
                .map(|&p| (p - inputs.positions[0]).max(0) as usize)
                .collect();
            let start = cache.0 as usize;
            // Passing gain (< 10ms/tok plain baseline) but high verify overhead at 16 rows
            // so `maybe_adapt_tree_rows` downsizes cleanly from 16 to 8 without demoting to plain.
            let cost_ms = if rows > 9 { 18 } else { 11 };
            self.clock.advance(Duration::from_millis(cost_ms));
            cache.0 += rows as i32;
            let mut flat = Vec::with_capacity(rows * self.vocab);
            for depth in depths {
                flat.extend_from_slice(&self.logits_row(start + depth));
            }
            let logits = Array::from_slice(&flat, &[1, rows as i32, self.vocab as i32]);
            let hidden = want_hidden.then(|| Array::zeros::<f32>(&[1, rows as i32, 1]).unwrap());
            Ok(TargetOutput { logits, hidden })
        }
        fn commit_tree(&self, cache: &mut TreeMockCache, base: i32, path: &[usize]) -> Result<()> {
            cache.0 = base + path.len() as i32;
            Ok(())
        }
        fn abort_tree(&self, cache: &mut TreeMockCache, base: i32) -> Result<()> {
            cache.0 = base;
            Ok(())
        }
    }

    struct TreeMockProposer {
        vocab: usize,
        prompt_len: usize,
        sequence: Vec<i32>,
        clock: Rc<FakeClock>,
        max_rows_seen: Vec<usize>,
    }

    impl Proposer<TreeMockTarget> for TreeMockProposer {
        fn kind(&self) -> ProposerKind {
            ProposerKind::BlockDraft
        }
        fn wants_hidden(&self) -> bool {
            true
        }
        fn warm(
            &mut self,
            _target: &TreeMockTarget,
            _prompt: &[i32],
            _prompt_hidden: Option<&Array>,
        ) -> Result<Option<Array>> {
            Ok(None)
        }
        fn propose(
            &mut self,
            _target: &TreeMockTarget,
            ctx: &ProposeContext<'_>,
            _sampler: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            self.max_rows_seen.push(ctx.max_rows);
            self.clock.advance(Duration::from_micros(500));
            let at = ctx.history.len().saturating_sub(self.prompt_len);
            let tok = self
                .sequence
                .get(at)
                .copied()
                .unwrap_or(((at + 1) % self.vocab) as i32);
            Ok(Proposal {
                drafts: Drafts::Host(vec![tok]),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }
        fn propose_tree(
            &mut self,
            _target: &TreeMockTarget,
            ctx: &ProposeContext<'_>,
            _sampler: &mut DraftSampler<'_, '_>,
        ) -> Result<DraftTree> {
            self.max_rows_seen.push(ctx.max_rows);
            self.clock.advance(Duration::from_micros(500));
            let at = ctx.history.len().saturating_sub(self.prompt_len);
            let target_tok = |offset: usize| {
                self.sequence
                    .get(at + offset)
                    .copied()
                    .unwrap_or(((at + offset + 1) % self.vocab) as i32)
            };
            let mut tree = DraftTree::new();
            let first = target_tok(0);
            let root_child = tree
                .push(0, first, None)
                .map_err(|e| Error::Msg(e.to_string()))?;
            // Second draft on depth 2 is rejected (`+1`), plus sibling branches to fill `max_rows`
            // so only 1 token is accepted across wide trees.
            let _ = tree
                .push(root_child, (target_tok(1) + 1) % self.vocab as i32, None)
                .map_err(|e| Error::Msg(e.to_string()))?;
            while tree.len() < ctx.max_rows {
                let tok = ((at + tree.len() + 2) % self.vocab) as i32;
                let parent = if tree.len().is_multiple_of(2) {
                    0
                } else {
                    root_child
                };
                let _ = tree
                    .push(parent, tok, None)
                    .map_err(|e| Error::Msg(e.to_string()))?;
            }
            Ok(tree)
        }
        fn commit(
            &mut self,
            _target: &TreeMockTarget,
            _cur: i32,
            _accepted: &[i32],
            _kept_hidden: Option<&Array>,
            _position: i32,
        ) -> Result<()> {
            Ok(())
        }
    }

    let vocab = 16;
    let prompt = vec![1, 2, 3, 4];
    let seq: Vec<i32> = (0..160).map(|i| ((i + 5) % vocab) as i32).collect();
    let clock = Rc::new(FakeClock::default());
    let target = TreeMockTarget {
        vocab,
        prompt_len: prompt.len(),
        sequence: seq.clone(),
        clock: clock.clone(),
    };
    let mut proposer = TreeMockProposer {
        vocab,
        prompt_len: prompt.len(),
        sequence: seq,
        clock: clock.clone(),
        max_rows_seen: Vec::new(),
    };
    let config = GenerationConfig {
        max_new_tokens: 120,
        sampling: SamplingParams::default(),
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let run = with_decode_clock(Some(clock), || {
        generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                tree_rows: 16,
                adaptive_plan: Some(AutoSpeculativePlan {
                    candidates: vec![
                        AutoCandidate {
                            proposer: ProposerKind::BlockDraft,
                            recommended_depth: 5,
                            max_depth: 5,
                        },
                        AutoCandidate::plain(),
                    ],
                    fallbacks: Vec::new(),
                }),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    let adaptive = run.report.adaptive_speculative.expect("adaptive report");
    assert!(
        proposer.max_rows_seen.iter().all(|&r| r <= 16),
        "tree budget must never exceed provisioned 16: {:?}",
        proposer.max_rows_seen
    );
    assert!(
        proposer.max_rows_seen.contains(&16) && proposer.max_rows_seen.contains(&8),
        "expected adaptive tree sizing to step down from 16 to 8: {:?}",
        proposer.max_rows_seen
    );
    assert!(
        adaptive.events.iter().any(|e| matches!(
            e.kind,
            AdaptiveEventKind::TreeDecreased | AdaptiveEventKind::TreeDisabled
        )),
        "expected TreeDecreased/TreeDisabled adaptive event: {:?}",
        adaptive.events
    );
}

/// A proposer with state of `kind` (`Mtp` or `BlockDraft`) that panics when the engine lets that
/// state fall behind or feeds a token twice, and drafts right tokens only inside `right`.
struct StatefulProposer {
    kind: ProposerKind,
    vocab: usize,
    prompt_len: usize,
    expected: Vec<i32>,
    right: Vec<std::ops::Range<usize>>,
    /// The tokens whose positions the state holds.
    fed: Vec<i32>,
    proposed: bool,
    /// The generated length at each proposal, and the number of accepted drafts of its step.
    steps: Vec<(usize, usize)>,
    /// The most tokens one hand-over carried.
    largest: usize,
}

impl StatefulProposer {
    fn feed(&mut self, tokens: &[i32], rows: Option<&Array>, first_row: i32) -> Result<()> {
        let rows = rows.expect("hidden rows");
        MlxExecPolicy::new().materialize(rows)?;
        let rows = rows.as_slice::<f32>();
        let expected: Vec<f32> = (0..tokens.len())
            .map(|i| (first_row + i as i32) as f32)
            .collect();
        assert_eq!(rows, &expected[..], "each token comes with its row");
        self.fed.extend_from_slice(tokens);
        self.largest = self.largest.max(tokens.len());
        Ok(())
    }
}

impl Proposer<ScriptedTarget> for StatefulProposer {
    fn kind(&self) -> ProposerKind {
        self.kind
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn warm(
        &mut self,
        _: &ScriptedTarget,
        prompt: &[i32],
        _: Option<&Array>,
    ) -> Result<Option<Array>> {
        self.fed = prompt.to_vec();
        Ok(None)
    }

    fn propose(
        &mut self,
        _: &ScriptedTarget,
        ctx: &ProposeContext<'_>,
        _: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        assert_eq!(
            self.fed,
            ctx.history[..ctx.position as usize],
            "the state holds every token before the anchor"
        );
        self.proposed = true;
        let at = ctx.history.len() - self.prompt_len;
        self.steps.push((at, 0));
        let drafts: Vec<i32> = (at..at + ctx.max_drafts)
            .map(|i| {
                let token = self.expected.get(i).copied().unwrap_or(0);
                let wrong = !self.right.iter().any(|r| r.contains(&i));
                (token + i32::from(wrong)) % self.vocab as i32
            })
            .collect();
        Ok(Proposal {
            drafts: match self.kind {
                // As the real ones do: the engine puts them after the token it has on the device.
                ProposerKind::BlockDraft => Drafts::Device(input_ids(&drafts)),
                _ => Drafts::Host(drafts),
            },
            ..Proposal::default()
        })
    }

    fn commit(
        &mut self,
        _: &ScriptedTarget,
        cur: i32,
        accepted: &[i32],
        rows: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        let proposed = std::mem::take(&mut self.proposed);
        if proposed {
            self.steps.last_mut().unwrap().1 = accepted.len();
        }
        let tokens: Vec<i32> = [&[cur], accepted].concat();
        if self.kind == ProposerKind::BlockDraft {
            assert_eq!(position - 1, self.fed.len() as i32);
            self.feed(&tokens, rows, position - 1)?;
        } else if proposed {
            self.fed.extend_from_slice(&tokens);
        }
        Ok(())
    }

    fn catch_up(
        &mut self,
        _: &ScriptedTarget,
        tokens: &[i32],
        rows: Option<&Array>,
        position: i32,
    ) -> Result<()> {
        assert_eq!(self.kind, ProposerKind::Mtp);
        assert_eq!(position, self.fed.len() as i32);
        self.feed(tokens, rows, position - 1)
    }
}

/// A draft model that knows the target's text: right inside `right`, and panicking on a token
/// that is neither the text's next one nor a draft following the token it was fed before.
struct TextDraft {
    vocab: usize,
    text: Vec<i32>,
    prompt_len: usize,
    right: Vec<std::ops::Range<usize>>,
    /// Where the last forward ended.
    drafted_to: Cell<usize>,
    /// The longest replay.
    largest: Cell<usize>,
}

impl SpeculativeTarget for TextDraft {
    type Cache = MockCache;
    type Rollback = MockRollback;

    fn new_cache(&self) -> MockCache {
        MockCache { len: 0 }
    }

    fn cache_len(&self, cache: &MockCache) -> i32 {
        cache.len
    }

    fn rollback(&self, width: usize) -> MockRollback {
        MockRollback {
            provisioned_width: width,
            armed: false,
        }
    }

    fn forward(
        &self,
        cache: &mut MockCache,
        ids: &Array,
        _: i32,
        _: LogitsScope,
        _: bool,
    ) -> Result<TargetOutput> {
        let start = cache.len as usize;
        let tokens = read_i32_array(ids)?;
        let end = start + tokens.len();
        let text = self.text.get(start..end);
        assert!(
            text == Some(&tokens[..]) || (tokens.len() == 1 && self.drafted_to.get() == start),
            "position {start} is fed {tokens:?}, the text holds {text:?}"
        );
        if start > 0 {
            self.largest.set(self.largest.get().max(tokens.len()));
        }
        cache.len = end as i32;
        let next = self.text.get(end).copied().unwrap_or(0);
        let at = end - self.prompt_len;
        let wrong = !self.right.iter().any(|r| r.contains(&at));
        self.drafted_to.set(end);
        let mut row = vec![-2.0f32; self.vocab];
        row[(next + i32::from(wrong)) as usize % self.vocab] = 4.5;
        Ok(TargetOutput {
            logits: Array::from_slice(&row, &[1, self.vocab as i32]),
            hidden: None,
        })
    }

    fn attention_label(&self) -> &'static str {
        "mock"
    }
}

/// SW-7386: a proposer that stops working is paused, tried again and kept once it works, and the
/// output is the plain loop's throughout: with a rejected draft just before the pause, on a reused
/// prefix, and under a JSON constraint whose forced tokens jump ahead. The plain stretches of an
/// unconstrained run stay pipelined, with one read-back per token. The proposer's state is
/// current at every proposal, the engine hands it the paused stretch in bounded pieces, and the
/// report ends with the proposer drafting.
#[test]
fn a_paused_proposer_drafts_again_with_the_plain_output() {
    let keys: Vec<String> = (0..60).map(|i| format!("k{i}")).collect();
    let json = core_llm::Constraint::JsonSchema(
        core_llm::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": keys
                .iter()
                .map(|key| (key.clone(), serde_json::json!({"type": "string"})))
                .collect::<serde_json::Map<_, _>>(),
            "required": keys,
            "additionalProperties": false
        }))
        .unwrap(),
    );
    let table = core_llm::ConstraintDecodeTable::new(
        ('a'..='i')
            .map(|letter| letter.to_string())
            .chain(["\",", "{", "\"}", ""].map(str::to_string))
            .chain(keys.iter().map(|key| format!("\"{key}\":\"")))
            .collect(),
        std::collections::HashSet::from([12u32]),
    );
    for kind in [
        ProposerKind::Mtp,
        ProposerKind::BlockDraft,
        ProposerKind::DraftModel,
    ] {
        // Where the text repeats the prompt: the last time, inside the pause.
        let in_text = std::slice::from_ref(&(60..140));
        let in_pause = [60..140, 200..280];
        for (prefilled, constrained, repeats) in [
            (false, false, &[][..]),
            (true, false, &[]),
            (false, true, &[]),
            (true, true, &[]),
            (false, false, in_text),
            (false, false, &in_pause),
        ] {
            let lookup = !repeats.is_empty();
            let case = format!("{kind:?}, {prefilled}, {constrained}, {repeats:?}");
            let right = [0..60, if lookup { 300 } else { 260 }..460];
            let vocab = if constrained { table.pieces.len() } else { 512 };
            // Text that never repeats, or pseudo-random wishes the constraint turns into JSON; for
            // lookup stretches that repeat the prompt, and between them one that only starts to.
            let sequence: Vec<i32> = (0..460u32)
                .map(|i| match i {
                    _ if constrained => (i.wrapping_mul(2_654_435_761) >> 16) % 12,
                    _ if repeats.iter().any(|r| r.contains(&i)) => i % 10,
                    140..300 if lookup && i % 2 == 0 => 0,
                    _ => 20 + i,
                })
                .map(|token| token as i32)
                .collect();
            let prompt: Vec<i32> = (0..10).collect();
            let mask = || crate::decode::engine::tests::RewindableJson::new(&json, &table, 12);
            let clock = Rc::new(FakeClock::default());
            let mut target = ScriptedTarget::new(vocab, prompt.len(), sequence, clock.clone());
            // So dear that a failed try is followed by a wait longer than one hand-over.
            target.verify_extra_per_draft = Duration::from_millis(8);
            fn decode<P: Proposer<ScriptedTarget>>(
                target: &ScriptedTarget,
                proposer: &mut P,
                prompt: &[i32],
                prefilled: bool,
                mask: Option<&mut dyn RewindableConstraintMask>,
                plan: Option<AutoSpeculativePlan>,
            ) -> SpeculativeRun {
                let mut cache = target.new_cache();
                let start = if prefilled {
                    let ids = input_ids(prompt);
                    let out = target
                        .forward(&mut cache, &ids, 0, LogitsScope::Last, true)
                        .unwrap();
                    SpeculativePrompt::Prefilled {
                        cache: &mut cache,
                        logits: out.logits,
                        hidden: out.hidden,
                        history: prompt,
                        position_delta: 0,
                    }
                } else {
                    SpeculativePrompt::Tokens(prompt)
                };
                target.forwarded.borrow_mut().clear();
                target.anchors.borrow_mut().clear();
                with_decode_clock(Some(target.clock.clone()), || {
                    generate_speculative(
                        target,
                        proposer,
                        start,
                        &greedy_config(target.sequence.len()),
                        if plan.is_some() { 3 } else { 0 },
                        &CancelFlag::new(),
                        &mut |_| {},
                        EngineOptions {
                            constraint: mask,
                            speculative_mode: Speculative::Auto,
                            adaptive_plan: plan,
                            provisioned_max_depth: Some(3),
                            ..Default::default()
                        },
                    )
                })
                .unwrap()
            }
            macro_rules! decode {
                ($proposer:expr, $plan:expr) => {{
                    let mut mask = constrained.then(mask);
                    decode(
                        &target,
                        $proposer,
                        &prompt,
                        prefilled,
                        mask.as_mut()
                            .map(|m| m as &mut dyn RewindableConstraintMask),
                        $plan,
                    )
                }};
            }
            let plain = decode!(&mut NoProposer, None).output.tokens;
            let mut plan = mtp_and_lookup_plan(3, 3);
            plan.candidates[0].proposer = kind;
            plan.candidates[1].recommended_depth = 3;
            plan.candidates[1].max_depth = 3;
            if !lookup {
                plan.candidates.remove(1);
            }
            let (run, largest) = if kind == ProposerKind::DraftModel {
                let draft = TextDraft {
                    vocab,
                    text: [&prompt[..], &plain[..]].concat(),
                    prompt_len: prompt.len(),
                    right: right.to_vec(),
                    drafted_to: Cell::new(0),
                    largest: Cell::new(0),
                };
                let mut proposer = crate::decode::proposers::DraftModelProposer::new(&draft, 3);
                (decode!(&mut proposer, Some(plan)), draft.largest.get())
            } else {
                let mut proposer = StatefulProposer {
                    kind,
                    vocab,
                    prompt_len: prompt.len(),
                    expected: plain.clone(),
                    right: right.to_vec(),
                    fed: Vec::new(),
                    proposed: false,
                    steps: Vec::new(),
                    largest: 0,
                };
                let run = decode!(&mut proposer, Some(plan));
                // The step before the first gap in the proposals had its drafts rejected.
                let gap = proposer
                    .steps
                    .windows(2)
                    .find(|w| w[1].0 > w[0].0 + w[0].1 + 8)
                    .unwrap_or_else(|| panic!("{case}: no pause in {:?}", proposer.steps));
                assert!(lookup || gap[0].1 == 0, "{case}");
                (run, proposer.largest)
            };
            assert_eq!(run.output.tokens, plain, "{case}");
            assert_eq!(run.stats.forwards, 1 + run.stats.verify_steps, "{case}");
            for &(at, token) in target.anchors.borrow().iter() {
                assert_eq!(token, plain[at - prompt.len()], "{case}: drafts after {at}");
            }
            // A draft model takes longer pieces, so its one is the whole wait.
            let most = match kind {
                ProposerKind::DraftModel => MAX_DRAFT_CATCHUP_TOKENS,
                _ => MAX_MTP_CATCHUP_TOKENS + 8,
            };
            assert!(
                repeats.len() > 1 || (MAX_MTP_CATCHUP_TOKENS..most).contains(&largest),
                "{case}: {largest} tokens handed over at once"
            );
            let forwarded = target.forwarded.borrow();
            let single = forwarded.iter().filter(|&&(n, _)| n == 1).count();
            let probe = core_llm::PLAIN_PROBE_MAX_STEPS as usize;
            if constrained {
                assert_eq!(run.stats.pipelined, 0, "{case}");
            } else {
                // Each stretch starts with one step that nothing is enqueued ahead of, and a lookup
                // that finds nothing to draft takes some more.
                let alone = single - probe - run.stats.pipelined;
                assert!((1..8).contains(&alone) || lookup, "{case}: {alone}");
                assert!(run.stats.pipelined > 100, "{case}: {:?}", run.stats);
                for pair in forwarded.windows(2) {
                    assert!(
                        pair[1].1 - pair[0].1 <= 1 || pair[0].0 > 1 || pair[1].0 > 1,
                        "{case}: more than one read-back between plain steps: {forwarded:?}"
                    );
                }
            }
            let report = &run.report;
            assert_eq!(report.speculative_demoted_at, None, "{case}");
            assert!(!report.speculative_monitor.unwrap().demoted, "{case}");
            let adaptive = report.adaptive_speculative.as_ref().unwrap();
            assert_eq!(adaptive.final_proposer, kind, "{case}");
            assert_eq!(
                lookup,
                adaptive
                    .events
                    .iter()
                    .any(|e| e.to_proposer == ProposerKind::PromptLookup)
                    || adaptive.lookup_cascade_steps > 0,
                "{case}"
            );
            assert!(
                adaptive
                    .events
                    .iter()
                    .any(|e| e.kind == AdaptiveEventKind::FallbackToPlain),
                "{case}: no pause in {:?}",
                adaptive.events
            );
            let resumed: Vec<_> = adaptive
                .events
                .iter()
                .filter(|e| {
                    e.kind == AdaptiveEventKind::ProposerSwitched
                        && e.from_proposer == ProposerKind::None
                })
                .map(|e| e.to_proposer)
                .collect();
            // Lookup ends a pause before the proposer whose state the pause left behind does.
            let expected = match repeats.len() {
                2 => vec![ProposerKind::PromptLookup, kind],
                _ => vec![kind],
            };
            assert_eq!(resumed, expected, "{case}: {:?}", adaptive.events);
        }
    }
}

/// SW-7386: prompt lookup costs nothing to compare with the text while it is paused, so it drafts
/// again soon after the text starts to repeat the prompt.
#[test]
fn a_paused_lookup_drafts_again_once_the_text_repeats() {
    let prompt: Vec<i32> = (10..26).collect();
    // Every third token starts a match the next token breaks, then the prompt repeats.
    let mut sequence: Vec<i32> = (0..120)
        .map(|i| if i % 3 == 0 { 10 } else { 100 + i })
        .collect();
    let repeats_at = sequence.len();
    sequence.extend((0..120).map(|i| prompt[i % prompt.len()]));
    let clock = Rc::new(FakeClock::default());
    let mut target = ScriptedTarget::new(256, prompt.len(), sequence.clone(), clock.clone());
    target.verify_extra_per_draft = Duration::from_millis(2);
    let run = with_decode_clock(Some(clock), || {
        generate_speculative(
            &target,
            &mut crate::decode::proposers::NgramProposer::default(),
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(sequence.len()),
            4,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(AutoSpeculativePlan {
                    candidates: vec![
                        AutoCandidate {
                            proposer: ProposerKind::PromptLookup,
                            recommended_depth: 4,
                            max_depth: 6,
                        },
                        AutoCandidate::plain(),
                    ],
                    fallbacks: Vec::new(),
                }),
                provisioned_max_depth: Some(6),
                ..Default::default()
            },
        )
    })
    .unwrap();
    assert_eq!(run.output.tokens, sequence);
    let report = &run.report;
    assert_eq!(report.speculative_demoted_at, None);
    let adaptive = report.adaptive_speculative.as_ref().unwrap();
    let at = |kind: AdaptiveEventKind| {
        let event = adaptive.events.iter().find(|e| e.kind == kind);
        event.unwrap_or_else(|| panic!("no {kind:?} in {:?}", adaptive.events))
    };
    let paused = at(AdaptiveEventKind::FallbackToPlain).token_offset as usize;
    let resumed = at(AdaptiveEventKind::ProposerSwitched).token_offset as usize;
    assert!(paused < 60, "paused at {paused}");
    assert!(
        (repeats_at..repeats_at + 40).contains(&resumed),
        "resumed at {resumed}"
    );
    assert!(
        run.stats.verify_steps < sequence.len() - 60,
        "{:?}",
        run.stats
    );
}

/// SW-7360 AC1: zero-latency per-step suffix-automaton lookup cascade ahead of `BlockDraft`
/// triggers immediately on prompt/history matches >= 4 tokens with 0 ms draft forward cost,
/// skips matches < 4 tokens, falls straight through to `BlockDraft` on misses, keeps
/// `BlockDraft`'s hidden-row context 100% synced without rollback/catch-up, and matches plain
/// greedy decoding token-for-token.
#[test]
fn lookup_cascade_triggers_immediately_ahead_of_block_draft_and_falls_through_on_misses() {
    // Prompt carries a 24-token reference block `[10..34]` followed by separator `[99, 98, 97]`.
    let mut prompt: Vec<i32> = (10..34).collect();
    prompt.extend([99, 98, 97]);

    // Target sequence:
    // 1. First 3 tokens `[10, 11, 12]` match only 3 tokens (< 4) -> must NOT trigger cascade;
    //    then `[13..34]` continues the prompt verbatim (>= 4 match) -> cascade fires immediately!
    // 2. Novel non-repeating span `[100..118]` -> cascade misses -> falls straight through to
    //    `BlockDraft` (`propose()` runs!).
    // 3. Second verbatim span `[14..34]` -> cascade fires immediately again!
    let mut sequence = Vec::new();
    sequence.extend(10..34); // 24 tokens (verbatim prompt copy)
    sequence.extend(100..118); // 18 novel tokens (cascade miss -> BlockDraft)
    sequence.extend(14..34); // 20 tokens (verbatim prompt copy -> cascade hit)

    let vocab = 256;
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), sequence.clone(), clock.clone());

    let plain = generate_speculative(
        &target,
        &mut NoProposer,
        SpeculativePrompt::Tokens(&prompt),
        &greedy_config(sequence.len()),
        0,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            speculative_mode: Speculative::Off,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(plain.output.tokens, sequence);

    let plan = AutoSpeculativePlan {
        candidates: vec![
            AutoCandidate {
                proposer: ProposerKind::BlockDraft,
                recommended_depth: 6,
                max_depth: 6,
            },
            AutoCandidate {
                proposer: ProposerKind::PromptLookup,
                recommended_depth: 4,
                max_depth: 6,
            },
            AutoCandidate::plain(),
        ],
        fallbacks: Vec::new(),
    };

    // Untimed run: no initial plain probe, so cascade triggers immediately on the very first step
    // once history ends with a 4-token prompt match.
    let mut proposer = StatefulProposer {
        kind: ProposerKind::BlockDraft,
        vocab,
        prompt_len: prompt.len(),
        expected: sequence.clone(),
        right: std::iter::once(0..sequence.len()).collect(),
        fed: Vec::new(),
        proposed: false,
        steps: Vec::new(),
        largest: 0,
    };
    let run = with_decode_clock(None, || {
        generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(sequence.len()),
            6,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(plan.clone()),
                provisioned_max_depth: Some(6),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();

    assert_eq!(run.output.tokens, plain.output.tokens);
    let adaptive = run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    assert!(
        adaptive.lookup_cascade_steps >= 4,
        "expected immediate lookup cascade steps on verbatim spans: {adaptive:?}"
    );
    assert!(
        adaptive.lookup_cascade_accepted >= 16,
        "expected cascade accepted tokens: {adaptive:?}"
    );
    assert!(
        !proposer.steps.is_empty(),
        "expected BlockDraft fallback on misses / <4-token matches"
    );
    assert!(
        (proposer.steps.len() as u64) < run.report.verify_steps,
        "BlockDraft propose() must be bypassed on cascade steps (proposes={}, verifies={})",
        proposer.steps.len(),
        run.report.verify_steps
    );
    assert!(
        adaptive
            .events
            .iter()
            .all(|e| e.to_proposer != ProposerKind::PromptLookup),
        "zero-latency cascade should not need a mid-request probe/switch to PromptLookup: {:?}",
        adaptive.events
    );
    assert_eq!(adaptive.final_proposer, ProposerKind::BlockDraft);
    // Verify <4-token matches alone never trigger the cascade.
    let short_prompt = vec![10, 11, 12, 50, 51, 52];
    let short_seq = vec![10, 11, 12, 60, 61, 62, 10, 11, 12, 70, 71, 72];
    let short_target =
        ScriptedTarget::new(vocab, short_prompt.len(), short_seq.clone(), clock.clone());
    let mut short_prop = MockPrimaryProposer::new(
        ProposerKind::BlockDraft,
        vocab,
        short_prompt.len(),
        short_seq.clone(),
        clock,
        Duration::from_millis(2),
        std::iter::once(0..short_seq.len()).collect(),
    );
    let short_run = with_decode_clock(None, || {
        generate_speculative(
            &short_target,
            &mut short_prop,
            SpeculativePrompt::Tokens(&short_prompt),
            &greedy_config(short_seq.len()),
            4,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(plan),
                provisioned_max_depth: Some(4),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    assert_eq!(short_run.output.tokens, short_seq);
    let short_adaptive = short_run.report.adaptive_speculative.unwrap();
    assert_eq!(
        short_adaptive.lookup_cascade_steps, 0,
        "matches < 4 tokens must not trigger lookup cascade"
    );
    assert!(!short_prop.propose_depths.is_empty());
}

/// SW-7360 AC2 / E1: greedy + JSON-constrained, sampled + JSON-constrained, partial rollback,
/// constraint-mismatch fallthrough, and stop-token boundary parity under lookup cascade on MLX.
#[test]
fn lookup_cascade_greedy_and_sampled_constrained_json_stop_and_rollback_parity() {
    // Token vocabulary for a compact JSON schema `{"a": "<string>", "b": "<string>"}`:
    // 0: "{", 1: "\"a\":\"", 2: "x", 3: "y", 4: "z", 5: "w",
    // 6: "\",\"b\":\"", 7: "\"}", 8: "<eos>" (stop token)
    let json = core_llm::Constraint::JsonSchema(
        core_llm::JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        }))
        .unwrap(),
    );
    let table = core_llm::ConstraintDecodeTable::new(
        vec![
            "{".into(),
            "\"a\":\"".into(),
            "x".into(),
            "y".into(),
            "z".into(),
            "w".into(),
            "\",\"b\":\"".into(),
            "\"}".into(),
            String::new(),
        ],
        std::collections::HashSet::from([8u32]),
    );
    let vocab = table.pieces.len();
    let stop_tok = 8i32;

    // Prompt embeds:
    // - A 4-token match `[2, 3, 4, 5]` followed by `[2, 3, 4, 5, 2, 3]` (valid inside string),
    // - AND a 4-token match `[4, 5, 2, 3]` followed by `[0, 1]` (INVALID inside JSON string ->
    //   constraint filter must truncate to 0 valid tokens, rewind, and fall through to BlockDraft),
    // - AND a 4-token match `[5, 2, 3, 4]` followed by `[7, 8, 2, 3]` (contains stop token 8 ->
    //   must truncate at stop token 8 and stop cleanly!).
    let prompt = vec![
        2, 3, 4, 5, 2, 3, 4, 5, 2, 3, // repeating string body
        0, 1, // separator
        5, 2, 3, 4, 7, 8, 2, 3, // stop-ending pattern
    ];
    // Target emits a valid JSON object that hits the repeating span, diverges (triggering
    // rollback), continues through `"b"`, and terminates at `"\"}` + `<eos>`.
    let sequence = vec![
        0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 2, // diverges from prompt's `3` -> rollback!
        6, 5, 2, 3, 4, 7, 8, // hits stop-ending cascade and finishes on stop token 8!
    ];
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), sequence.clone(), clock.clone());
    let plan = AutoSpeculativePlan {
        candidates: vec![
            AutoCandidate {
                proposer: ProposerKind::BlockDraft,
                recommended_depth: 5,
                max_depth: 5,
            },
            AutoCandidate {
                proposer: ProposerKind::PromptLookup,
                recommended_depth: 4,
                max_depth: 5,
            },
            AutoCandidate::plain(),
        ],
        fallbacks: Vec::new(),
    };
    let make_mask =
        || crate::decode::engine::tests::RewindableJson::new(&json, &table, stop_tok as u32);

    // 1. Greedy + JSON constraint + stop token + partial rollback parity.
    let greedy_cfg = GenerationConfig {
        max_new_tokens: 32,
        sampling: SamplingParams::default(),
        seed: Some(0),
        stop_tokens: vec![stop_tok],
    };
    let mut plain_mask = make_mask();
    let plain_run = generate_speculative(
        &target,
        &mut NoProposer,
        SpeculativePrompt::Tokens(&prompt),
        &greedy_cfg,
        0,
        &CancelFlag::new(),
        &mut |_| {},
        EngineOptions {
            constraint: Some(&mut plain_mask),
            speculative_mode: Speculative::Off,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(plain_run.output.finish_reason, FinishReason::StopToken);

    let mut cascade_mask = make_mask();
    let mut proposer = StatefulProposer {
        kind: ProposerKind::BlockDraft,
        vocab,
        prompt_len: prompt.len(),
        expected: sequence.clone(),
        right: std::iter::once(0..sequence.len()).collect(),
        fed: Vec::new(),
        proposed: false,
        steps: Vec::new(),
        largest: 0,
    };
    let cascade_run = with_decode_clock(None, || {
        generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_cfg,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                constraint: Some(&mut cascade_mask),
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(plan.clone()),
                provisioned_max_depth: Some(5),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    assert_eq!(cascade_run.output.tokens, plain_run.output.tokens);
    assert_eq!(cascade_run.output.finish_reason, FinishReason::StopToken);
    assert_eq!(
        cascade_run.committed_cache_len,
        plain_run.committed_cache_len
    );
    let adaptive = cascade_run.report.adaptive_speculative.unwrap();
    assert!(
        adaptive.lookup_cascade_steps > 0,
        "expected lookup cascade to fire on constrained JSON span: {adaptive:?}"
    );
    let text: String = cascade_run
        .output
        .tokens
        .iter()
        .map(|&t| table.pieces[t as usize].as_str())
        .collect();
    let parsed: serde_json::Value = serde_json::from_str(&text).expect("valid JSON output");
    assert!(parsed["a"].is_string() && parsed["b"].is_string());

    // 2. Sampled (temperature > 0) + JSON constraint + stop token parity across seeds.
    let mut sampled_cascade_steps = 0u64;
    for seed in 1u64..=8 {
        let sampled_cfg = GenerationConfig {
            max_new_tokens: 24,
            sampling: SamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                ..SamplingParams::default()
            },
            seed: Some(seed),
            stop_tokens: vec![stop_tok],
        };
        let mut smask = make_mask();
        let mut sprop = MockPrimaryProposer::new(
            ProposerKind::BlockDraft,
            vocab,
            prompt.len(),
            sequence.clone(),
            clock.clone(),
            Duration::from_millis(1),
            std::iter::once(0..sequence.len()).collect(),
        );
        sprop.emit_stochastic_dists = true;
        let srun = with_decode_clock(None, || {
            generate_speculative(
                &target,
                &mut sprop,
                SpeculativePrompt::Tokens(&prompt),
                &sampled_cfg,
                5,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    constraint: Some(&mut smask),
                    speculative_mode: Speculative::Auto,
                    adaptive_plan: Some(plan.clone()),
                    provisioned_max_depth: Some(5),
                    ..EngineOptions::default()
                },
            )
        })
        .unwrap();
        assert!(!srun.output.tokens.contains(&stop_tok));
        let stext: String = srun
            .output
            .tokens
            .iter()
            .map(|&t| table.pieces[t as usize].as_str())
            .collect();
        if srun.output.finish_reason == FinishReason::StopToken {
            let v: serde_json::Value = serde_json::from_str(&stext)
                .expect("sampled constrained output must be valid JSON");
            assert!(v["a"].is_string() && v["b"].is_string());
        }
        sampled_cascade_steps += srun
            .report
            .adaptive_speculative
            .as_ref()
            .unwrap()
            .lookup_cascade_steps;
    }
    assert!(
        sampled_cascade_steps > 0,
        "expected cascade activity across sampled JSON runs"
    );

    // 2b. Exact stochastic distribution check under lookup cascade: when history ends with a
    //     4-token match whose continuation is `[2, 3, 4, 5]`, point-mass rejection sampling must
    //     preserve the exact target distribution (never distorting probabilities toward the
    //     looked-up token when the target prefers another token).
    let dist_prompt = vec![2, 3, 4, 5, 2, 3, 4, 5, 0, 2, 3, 4]; // pushing first=5 completes `[2,3,4,5]`!
                                                                // Position 0 (first token) strongly prefers 5 -> completes 4-token match `[2,3,4,5]`.
                                                                // Position 1 strongly prefers 4 (NOT the looked-up continuation 2!) -> cascade proposes 2,
                                                                // rejection sampling rejects 2 and resamples ~4 with high probability.
    let dist_seq = vec![5, 4, 4, 4];
    let dist_target =
        ScriptedTarget::new(vocab, dist_prompt.len(), dist_seq.clone(), clock.clone());
    let mut plain_tok1_is_4 = 0usize;
    let mut cascade_tok1_is_4 = 0usize;
    let mut cascade_fired = 0usize;
    for seed in 0u64..40 {
        let cfg = GenerationConfig {
            max_new_tokens: 4,
            sampling: SamplingParams {
                temperature: 0.9,
                ..SamplingParams::default()
            },
            seed: Some(100 + seed),
            stop_tokens: vec![stop_tok],
        };
        let p_run = generate_speculative(
            &dist_target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&dist_prompt),
            &cfg,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Off,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        if p_run.output.tokens.get(1) == Some(&4) {
            plain_tok1_is_4 += 1;
        }
        let mut prop = MockPrimaryProposer::new(
            ProposerKind::BlockDraft,
            vocab,
            dist_prompt.len(),
            dist_seq.clone(),
            clock.clone(),
            Duration::from_millis(1),
            std::iter::once(0..dist_seq.len()).collect(),
        );
        let c_run = with_decode_clock(None, || {
            generate_speculative(
                &dist_target,
                &mut prop,
                SpeculativePrompt::Tokens(&dist_prompt),
                &cfg,
                4,
                &CancelFlag::new(),
                &mut |_| {},
                EngineOptions {
                    speculative_mode: Speculative::Auto,
                    adaptive_plan: Some(plan.clone()),
                    provisioned_max_depth: Some(4),
                    ..EngineOptions::default()
                },
            )
        })
        .unwrap();
        if c_run.output.tokens.get(1) == Some(&4) {
            cascade_tok1_is_4 += 1;
        }
        if c_run
            .report
            .adaptive_speculative
            .as_ref()
            .unwrap()
            .lookup_cascade_steps
            > 0
        {
            cascade_fired += 1;
        }
    }
    assert!(
        cascade_fired >= 25,
        "expected cascade to fire whenever first token == 5: {cascade_fired}/40"
    );
    assert!(
        cascade_tok1_is_4 >= 20 && (plain_tok1_is_4 as isize - cascade_tok1_is_4 as isize).abs() <= 10,
        "rejection sampling must preserve target distribution (plain={plain_tok1_is_4}/40, cascade={cascade_tok1_is_4}/40)"
    );

    // 3. Direct helper check: constraint rejects invalid continuation, rewinds cleanly, and
    //    returns `None` so engine falls straight through to BlockDraftProposer.
    let mut sam = core_llm::SuffixAutomaton::from_tokens(&[2, 3, 4, 5, 0, 1, 9, 2, 3, 4, 5]);
    let mut m = make_mask();
    m.accept(0); // "{"
    m.accept(1); // "\"a\":\"" -> inside string, token 0 ("{") is valid? No, wait: "{" IS a valid char in JSON string!
                 // Use Forbid-style rejection: advance to `{"a":"x","b":"x"}` where ONLY stop token 8 is allowed.
    m.accept(2); // "x"
    m.accept(6); // "\",\"b\":\""
    m.accept(2); // "x"
    m.accept(7); // "\"}" -> now only EOS (8) is allowed; token 0 ("{") is forbidden!
    let cp_before = m.checkpoint();
    let res = propose_lookup_cascade(
        &mut sam,
        &[2, 3, 4, 5, 0, 1, 9, 2, 3, 4, 5],
        4,
        1,
        &[stop_tok],
        Some(&mut m),
    );
    assert_eq!(
        res, None,
        "invalid constrained continuation must fall through"
    );
    assert_eq!(
        m.checkpoint(),
        cp_before,
        "constraint must be rewound on miss"
    );
}

/// SW-7360 step-0 fast path: on a timed `Auto` run (`probing_plain() == true`), a >= 4-token
/// prompt match fires the zero-latency lookup cascade immediately on step 0 (bypassing the 7-step
/// plain-probe tax) while keeping `BlockDraft`'s hidden-row state 100% synced, and non-matching
/// steps still calibrate `plain_ns` so `BlockDraft` takes over on novel tokens.
#[test]
fn lookup_cascade_fires_during_probing_plain_while_misses_calibrate_plain_ns() {
    let mut prompt: Vec<i32> = (10..42).collect();
    prompt.extend([99, 98, 97, 10, 11, 12]);

    let vocab = 256;
    let plan = AutoSpeculativePlan {
        candidates: vec![
            AutoCandidate {
                proposer: ProposerKind::BlockDraft,
                recommended_depth: 6,
                max_depth: 6,
            },
            AutoCandidate {
                proposer: ProposerKind::PromptLookup,
                recommended_depth: 4,
                max_depth: 6,
            },
            AutoCandidate::plain(),
        ],
        fallbacks: Vec::new(),
    };

    // 1. Pure verbatim prompt copy on a timed run: first token `13` completes the 4-token match
    //    `[10, 11, 12, 13]` immediately, so every decode step runs via lookup cascade and finishes
    //    well below `PLAIN_PROBE_MAX_STEPS` (7) without running any plain-probe or BlockDraft step.
    let pure_copy: Vec<i32> = (13..38).collect(); // 25 tokens
    let clock = Rc::new(FakeClock::default());
    let copy_target = ScriptedTarget::new(vocab, prompt.len(), pure_copy.clone(), clock.clone());
    let mut copy_proposer = StatefulProposer {
        kind: ProposerKind::BlockDraft,
        vocab,
        prompt_len: prompt.len(),
        expected: pure_copy.clone(),
        right: std::iter::once(0..pure_copy.len()).collect(),
        fed: Vec::new(),
        proposed: false,
        steps: Vec::new(),
        largest: 0,
    };
    let copy_run = with_decode_clock(Some(clock.clone()), || {
        generate_speculative(
            &copy_target,
            &mut copy_proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(pure_copy.len()),
            6,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(plan.clone()),
                provisioned_max_depth: Some(6),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    assert_eq!(copy_run.output.tokens, pure_copy);
    let copy_adaptive = copy_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    assert!(
        copy_adaptive.lookup_cascade_steps >= 3,
        "cascade must fire immediately during probing_plain(): {copy_adaptive:?}"
    );
    assert!(
        copy_adaptive.lookup_cascade_accepted >= 18,
        "cascade must accept verbatim prefix tokens immediately: {copy_adaptive:?}"
    );
    assert!(
        copy_run.report.verify_steps < u64::from(core_llm::PLAIN_PROBE_MAX_STEPS),
        "pure verbatim copy must bypass the 7-step plain probe (verify_steps={})",
        copy_run.report.verify_steps
    );
    assert!(
        copy_proposer.steps.is_empty(),
        "BlockDraft should not be invoked when cascade covers the whole copy"
    );

    // 2. Verbatim prefix followed by novel tokens on a timed run: cascade serves the verbatim
    //    prefix during probing_plain(), then novel steps calibrate plain_ns, and BlockDraft takes
    //    over seamlessly with 100% synced hidden-row context.
    let mut mixed = Vec::new();
    mixed.extend(13..35); // 22 verbatim tokens -> immediate cascade during probing_plain
    mixed.extend(100..136); // 36 novel tokens -> plain_probe calibration, then BlockDraft
    let clock2 = Rc::new(FakeClock::default());
    let mixed_target = ScriptedTarget::new(vocab, prompt.len(), mixed.clone(), clock2.clone());
    let mut mixed_proposer = StatefulProposer {
        kind: ProposerKind::BlockDraft,
        vocab,
        prompt_len: prompt.len(),
        expected: mixed.clone(),
        right: std::iter::once(0..mixed.len()).collect(),
        fed: Vec::new(),
        proposed: false,
        steps: Vec::new(),
        largest: 0,
    };
    let mixed_run = with_decode_clock(Some(clock2), || {
        generate_speculative(
            &mixed_target,
            &mut mixed_proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(mixed.len()),
            6,
            &CancelFlag::new(),
            &mut |_| {},
            EngineOptions {
                speculative_mode: Speculative::Auto,
                adaptive_plan: Some(plan),
                provisioned_max_depth: Some(6),
                ..EngineOptions::default()
            },
        )
    })
    .unwrap();
    assert_eq!(mixed_run.output.tokens, mixed);
    let mixed_adaptive = mixed_run
        .report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    assert!(
        mixed_adaptive.lookup_cascade_steps >= 3,
        "cascade must fire on verbatim prefix during probing_plain(): {mixed_adaptive:?}"
    );
    assert!(
        !mixed_proposer.steps.is_empty(),
        "non-matching novel steps must finish plain_probe and hand off to BlockDraft"
    );
    assert_eq!(mixed_adaptive.final_proposer, ProposerKind::BlockDraft);
}
