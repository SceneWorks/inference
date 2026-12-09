//! Pure-mock adaptive speculative engine tests (feature SW-F357, story SW-7237).
//!
//! Zero learned model weights or NN `.forward()` calls — exercises [`generate_speculative_adaptive`]
//! with a deterministic mock [`StepModel`], mock [`Proposer`], and [`StepClock`] to verify:
//! - AC1: Cost-aware depth adaptation within advertised/provisioned bounds, bounded mid-request
//!   proposer switching (`Mtp <-> PromptLookup -> Plain`), catch-up continuity, and anti-oscillation.
//! - AC2: Exact greedy parity and exact stochastic acceptance through rejection, penalties,
//!   rewindable constraints, stop tokens, caller stop, cancellation, and prefix-cache resume.
//! - AC3: Structured [`AdaptiveSpeculativeReport`] telemetry for adaptive runs, stayed-plain runs,
//!   and authoritative explicit `Off` / `{proposer, depth}` requests.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use candle_core::{Device, Tensor};
use core_llm::{
    with_decode_clock, AdaptiveEventKind, AutoCandidate, AutoSpeculativePlan, DecodeClock,
    ProposerKind, Speculative, SpeculativeProposer, PLAIN_PROBE_MAX_STEPS,
};

use super::*;
use crate::decode::StepOutput;
use crate::primitives::decode_cache::CacheMemory;
use crate::primitives::sampler::SamplingParams;

#[derive(Default)]
struct FakeClock(Cell<Duration>);

impl FakeClock {
    fn advance(&self, delta: Duration) {
        self.0.set(self.0.get() + delta);
    }
}

impl DecodeClock for FakeClock {
    fn now(&self) -> Duration {
        self.0.get()
    }
}

struct MockCache {
    len: i32,
    capacity: usize,
    provisioned_overshoot: usize,
}

impl DecodeCache for MockCache {
    fn len(&self) -> i32 {
        self.len
    }

    fn rollback_to(&mut self, n: i32) -> Result<()> {
        assert!(
            n >= 0 && n <= self.len,
            "invalid rollback {n} > {}",
            self.len
        );
        self.len = n;
        Ok(())
    }

    fn reset(&mut self) {
        self.len = 0;
    }

    fn memory(&self) -> CacheMemory {
        CacheMemory::default()
    }
}

/// Deterministic mock target: for each cache position `p`, emits a full logit vector with a sharp
/// peak at `token_at(p)` plus deterministic secondary logits so penalties, constraints, and
/// stochastic sampling all have rich competing candidates.
struct ScriptedTarget {
    vocab: usize,
    prompt_len: usize,
    sequence: Vec<i32>,
    clock: Rc<FakeClock>,
    plain_step: Duration,
    verify_extra_per_draft: Duration,
    expensive_after_step: Option<usize>,
    expensive_verify: Duration,
    /// Says what a graph runner would of a step, and adds to its time.
    graph_step: fn(usize) -> Duration,
    cancel_on_forward: Option<(u64, CancelFlag)>,
    forwards: Cell<u64>,
    supports_tree: bool,
    tree_forwards: Cell<u64>,
    step_shapes: RefCell<Vec<(usize, bool)>>,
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
            expensive_verify: Duration::from_millis(22),
            graph_step: |_| Duration::ZERO,
            cancel_on_forward: None,
            forwards: Cell::new(0),
            supports_tree: false,
            tree_forwards: Cell::new(0),
            step_shapes: RefCell::new(Vec::new()),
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

impl StepModel for ScriptedTarget {
    type Cache = MockCache;

    fn new_cache(&self) -> MockCache {
        MockCache {
            len: 0,
            capacity: 0,
            provisioned_overshoot: 0,
        }
    }

    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<MockCache> {
        Ok(MockCache {
            len: 0,
            capacity,
            provisioned_overshoot: overshoot,
        })
    }

    fn tree_unsupported(&self, _cache: &MockCache) -> Option<&'static str> {
        if self.supports_tree {
            None
        } else {
            Some(crate::decode::step::TREE_MODEL_UNSUPPORTED)
        }
    }

    fn forward_tree(
        &self,
        _cache: &mut MockCache,
        _tree: &TreeVerify<'_>,
    ) -> Result<crate::decode::step::TreeOutput> {
        self.tree_forwards.set(self.tree_forwards.get() + 1);
        Err(Error::Msg(
            "unexpected forward_tree on non-tree-building primary".into(),
        ))
    }

    fn device(&self) -> &Device {
        static CPU: Device = Device::Cpu;
        &CPU
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn forward_step(&self, cache: &mut MockCache, request: StepRequest<'_>) -> Result<StepOutput> {
        let call = self.forwards.get() + 1;
        self.forwards.set(call);
        let n = request.len()?;
        let start = cache.len as usize;
        if cache.capacity > 0 {
            let max_len = cache.capacity + cache.provisioned_overshoot;
            assert!(
                start + n <= max_len,
                "kv capacity exceeded: {} + {} > {} (cap={}, overshoot={})",
                start,
                n,
                max_len,
                cache.capacity,
                cache.provisioned_overshoot
            );
        }
        if !request.prefill {
            let step = self.step_shapes.borrow().len();
            self.step_shapes.borrow_mut().push((n, request.want_hidden));
            self.clock.advance((self.graph_step)(step));
        }
        if !request.prefill && n > 1 {
            if cache.provisioned_overshoot > 0 {
                assert!(
                    n - 1 <= cache.provisioned_overshoot,
                    "verify drafts {} exceeded provisioned overshoot {}",
                    n - 1,
                    cache.provisioned_overshoot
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
        } else if !request.prefill {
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
        let all = Tensor::from_vec(rows, (1, n, self.vocab), &Device::Cpu)?;
        let logits = match request.scope {
            LogitsScope::All => all,
            LogitsScope::Last => all.narrow(1, n - 1, 1)?.reshape((1, self.vocab))?,
        };
        let hidden = if request.want_hidden {
            let h: Vec<f32> = (0..n).map(|i| (start + i) as f32).collect();
            Some(Tensor::from_vec(h, (1, n, 1), &Device::Cpu)?)
        } else {
            None
        };
        Ok(StepOutput { logits, hidden })
    }
}

/// Mock primary GPU proposer (e.g. `Mtp`) with controllable proposal cost, per-step match
/// schedule, optional stochastic proposal distributions, and catch-up / depth telemetry.
struct MockPrimaryProposer {
    kind: ProposerKind,
    vocab: usize,
    prompt_len: usize,
    sequence: Vec<i32>,
    clock: Rc<FakeClock>,
    propose_cost: Duration,
    catch_up_cost: Duration,
    commit_cost: Duration,
    /// Steps where this proposer predicts `sequence` accurately; outside these ranges it emits
    /// wrong tokens so rejection / shrinking / demotion are exercised.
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

impl Proposer for MockPrimaryProposer {
    fn kind(&self) -> ProposerKind {
        self.kind
    }

    fn wants_hidden(&self) -> bool {
        matches!(self.kind, ProposerKind::Mtp | ProposerKind::BlockDraft)
    }

    fn warm(&mut self, _prompt: &[i32], _hidden: Option<&Tensor>) -> Result<()> {
        Ok(())
    }

    fn propose(
        &mut self,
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
            drafts: Some(Drafts::Host(drafts)),
            dists,
            ..Proposal::default()
        })
    }

    fn commit(
        &mut self,
        _cur: i32,
        _accepted: &[i32],
        _hidden: Option<&Tensor>,
        _position: i32,
    ) -> Result<()> {
        self.clock.advance(self.commit_cost);
        self.commits += 1;
        Ok(())
    }

    fn catch_up(
        &mut self,
        tokens: &[i32],
        preceding_hidden: Option<&Tensor>,
        position: i32,
    ) -> Result<()> {
        let rows = preceding_hidden.map(|h| h.dim(1)).transpose()?;
        if let Some(h) = preceding_hidden {
            let vals: Vec<f32> = h.flatten_all()?.to_vec1()?;
            // Each preceding hidden row belongs to the position immediately before each caught-up token.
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
fn adaptive_resizes_depth_and_switches_between_primary_prompt_lookup_and_plain() {
    let vocab = 128;
    // Unique 16-token prompt so repeated copies trigger strong n-gram lookup matches.
    let prompt: Vec<i32> = (10..26).collect();
    let mut seq = Vec::new();
    // Phase 1 (0..75): open-ended non-repeating tokens; MTP accurate -> completes 16-step window
    // and grows depth 2 -> 3+ within max_depth = 5.
    for i in 0..75 {
        seq.push(30 + (i % 90));
    }
    // Phase 2 (75..155): repeated prompt spans; MTP lags on verbatim spans while prompt_lookup
    // matches with 0ms proposal cost -> bounded probe switches MTP -> PromptLookup!
    for i in 0..80 {
        seq.push(prompt[i % prompt.len()]);
    }
    // Phase 3 (155..215): returns to non-repeating open-ended tokens; PromptLookup dries up,
    // MTP is caught up cleanly and switches back PromptLookup -> MTP!
    for i in 0..60 {
        seq.push(30 + ((i * 7 + 13) % 90));
    }
    // Phase 4 (215..300): non-repeating tokens where MTP stops matching on expensive verify ->
    // shrinks depth & demotes to Plain.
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
        None,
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

    let run = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            2,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(mtp_and_lookup_plan(2, 5)),
                provisioned_max_depth: Some(6),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();

    // Token-for-token exact match with plain decode.
    assert_eq!(run.output.tokens, expected.output.tokens);
    assert_eq!(run.output.finish_reason, FinishReason::MaxTokens);

    // Every depth used by primary stayed strictly within advertised max_depth = 5.
    assert!(
        proposer
            .propose_depths
            .iter()
            .all(|&d| (1..=5).contains(&d)),
        "depths must stay in 1..=5: {:?}",
        proposer.propose_depths
    );
    assert!(
        proposer.propose_depths.iter().any(|&d| d > 2),
        "high-acceptance open-ended phase should grow depth above 2: {:?}",
        proposer.propose_depths
    );
    // Catch-up ran both after the initial plain probe and when switching back from PromptLookup -> MTP.
    assert!(
        proposer.catch_up_calls.len() >= 2,
        "expected catch-up after plain probe and after PromptLookup switch-back: {:?}",
        proposer.catch_up_calls
    );

    let report = run.record.report(false);
    let adaptive = report
        .adaptive_speculative
        .as_ref()
        .expect("DecodeReport must carry adaptive_speculative telemetry");
    assert!(adaptive.adaptive);
    assert_eq!(adaptive.initial_proposer, ProposerKind::Mtp);
    assert_eq!(adaptive.initial_depth, 2);
    assert!(
        adaptive.depth_changes >= 1,
        "expected depth adaptation: {adaptive:?}"
    );
    assert!(
        adaptive.proposer_switches >= 2,
        "expected MTP -> PromptLookup -> MTP / Plain switches: {adaptive:?}"
    );
    assert!(
        adaptive.events.iter().any(|e| matches!(
            e.kind,
            AdaptiveEventKind::DepthIncreased | AdaptiveEventKind::DepthDecreased
        )),
        "expected depth change event: {:?}",
        adaptive.events
    );
    assert!(
        adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProposerSwitched
                && e.to_proposer == ProposerKind::PromptLookup
        }),
        "expected switch to PromptLookup on repeated context: {:?}",
        adaptive.events
    );
    assert!(
        adaptive.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::Mtp
        }),
        "expected switch back to Mtp on open-ended phase: {:?}",
        adaptive.events
    );
    assert!(
        adaptive
            .events
            .iter()
            .any(|e| e.kind == AdaptiveEventKind::FallbackToPlain),
        "expected fallback to plain on losing phase: {:?}",
        adaptive.events
    );
    assert_eq!(adaptive.final_proposer, ProposerKind::None);
    assert_eq!(adaptive.final_depth, 0);
    assert!(report.speculative_demoted_at.is_some());
    assert!(report.speculative_monitor.is_some_and(|m| m.demoted));

    let cost = adaptive.cost.as_ref().expect("timed cost summary present");
    assert!(cost.proposal_ns > 0);
    assert!(cost.verify_ns > 0);
    assert!(cost.total_ns > 0);
    assert!(cost.host_syncs > 0);
    assert!(cost.ms_per_committed_token().is_some_and(|ms| ms > 0.0));
}

#[test]
fn adaptive_preserves_greedy_and_stochastic_semantics_through_penalties_constraints_stops_cancel_and_prefilled(
) {
    let vocab = 32;
    let prompt: Vec<i32> = (0..10).collect();
    // Mix open-ended and repeated prompt tokens so both depth resize and switching are exercised.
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
        // 1) Plain reference run.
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
                .forward_step(&mut ref_cache, StepRequest::last(&prompt).as_prefill())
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
                    warm_proposer: false,
                },
                config,
                0,
                &ref_cancel,
                &mut |ev| {
                    if matches!(ev, StreamEvent::Token { .. }) {
                        *ref_emitted.borrow_mut() += 1;
                    }
                },
                ref_mask
                    .as_mut()
                    .map(|m| m as &mut dyn RewindableConstraintMask),
            )
            .unwrap()
        } else {
            generate_speculative_with(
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
                ref_mask
                    .as_mut()
                    .map(|m| m as &mut dyn RewindableConstraintMask),
                stop_after_tokens.map(|_| &ref_stop as &dyn Fn() -> bool),
                None,
            )
            .unwrap()
        };

        // 2) Adaptive run with mixed accurate/wrong proposals so rejections & rollbacks happen.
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
        let mut cache = target
            .new_cache_for(prompt.len() + config.max_new_tokens + 6, 6)
            .unwrap();
        let adaptive_run = with_decode_clock(Some(clock), || {
            if prefilled {
                let prefill = target
                    .forward_step(
                        &mut cache,
                        StepRequest::last(&prompt).as_prefill().with_hidden(true),
                    )
                    .unwrap();
                generate_speculative_adaptive(
                    &target,
                    &mut proposer,
                    SpeculativePrompt::Prefilled {
                        cache: &mut cache,
                        logits: prefill.logits,
                        hidden: prefill.hidden,
                        history: &prompt,
                        position_delta: 0,
                        warm_proposer: true,
                    },
                    config,
                    2,
                    &cancel,
                    &mut |ev| {
                        if matches!(ev, StreamEvent::Token { .. }) {
                            *emitted.borrow_mut() += 1;
                        }
                    },
                    mask.as_mut()
                        .map(|m| m as &mut dyn RewindableConstraintMask),
                    None,
                    None,
                    Speculative::Auto,
                    0,
                    AdaptiveEngineConfig {
                        adaptive_plan: Some(mtp_and_lookup_plan(2, 4)),
                        provisioned_max_depth: Some(6),
                        plain_reason: None,
                        plain_start: 0,
                    },
                )
            } else {
                generate_speculative_adaptive(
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
                    mask.as_mut()
                        .map(|m| m as &mut dyn RewindableConstraintMask),
                    stop_after_tokens.map(|_| &stop_fn as &dyn Fn() -> bool),
                    None,
                    Speculative::Auto,
                    0,
                    AdaptiveEngineConfig {
                        adaptive_plan: Some(mtp_and_lookup_plan(2, 4)),
                        provisioned_max_depth: Some(6),
                        plain_reason: None,
                        plain_start: 0,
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

    // Case G: Stochastic sampling + penalties + rewindable constraint + stop token.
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
    assert!(
        a_stoch.record.report(false).adaptive_speculative.is_some(),
        "stochastic adaptive run must emit adaptive telemetry"
    );
}

#[test]
fn explicit_off_and_explicit_proposer_are_authoritative_and_auto_stayed_plain_reports_reason() {
    let vocab = 32;
    let prompt: Vec<i32> = (0..8).collect();
    let seq: Vec<i32> = (8..48).map(|x| x % vocab as i32).collect();
    let config = greedy_config(36);

    // 1) Explicit Off: non-adaptive, 0 depth, plain reason recorded.
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    let off = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Off,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: None,
                provisioned_max_depth: None,
                plain_reason: Some("speculative: disabled by request".into()),
                plain_start: 0,
            },
        )
    })
    .unwrap();
    let off_adaptive = off
        .record
        .report(false)
        .adaptive_speculative
        .expect("Off still emits AdaptiveSpeculativeReport");
    assert!(!off_adaptive.adaptive);
    assert_eq!(off_adaptive.initial_proposer, ProposerKind::None);
    assert_eq!(off_adaptive.final_proposer, ProposerKind::None);
    assert_eq!(off_adaptive.depth_changes, 0);
    assert_eq!(off_adaptive.proposer_switches, 0);
    assert_eq!(
        off_adaptive.plain_reason.as_deref(),
        Some("speculative: disabled by request")
    );

    // 2) Explicit Proposer { PromptLookup, depth: 3 } with 0% accuracy & expensive verify:
    //    never resizes, never switches, never demotes.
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
        vec![], // 0% accuracy!
    );
    let explicit = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &target,
            &mut wrong,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::proposer(SpeculativeProposer::PromptLookup, 3),
            0,
            AdaptiveEngineConfig::default(),
        )
    })
    .unwrap();
    assert_eq!(explicit.output.tokens, seq[..36]);
    assert_eq!(explicit.record.speculative_demoted_at, None);
    let exp_adaptive = explicit
        .record
        .report(false)
        .adaptive_speculative
        .expect("explicit proposer emits AdaptiveSpeculativeReport");
    assert!(!exp_adaptive.adaptive);
    assert_eq!(exp_adaptive.initial_proposer, ProposerKind::PromptLookup);
    assert_eq!(exp_adaptive.final_proposer, ProposerKind::PromptLookup);
    assert_eq!(exp_adaptive.initial_depth, 3);
    assert_eq!(exp_adaptive.final_depth, 3);
    assert_eq!(exp_adaptive.depth_changes, 0);
    assert_eq!(exp_adaptive.proposer_switches, 0);
    // Every step except the budget-clamped tail proposed at exact depth 3.
    assert!(wrong.propose_depths.iter().take(30).all(|&d| d == 3));

    // 3) Auto with no eligible speculative proposer: stays plain with StayedPlain event + reason.
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    let plain_plan = AutoSpeculativePlan {
        candidates: vec![AutoCandidate::plain()],
        fallbacks: vec!["speculative: no eligible proposer advertised".into()],
    };
    let stayed = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plain_plan),
                provisioned_max_depth: None,
                plain_reason: Some("speculative: no eligible proposer advertised".into()),
                plain_start: 0,
            },
        )
    })
    .unwrap();
    let stayed_adaptive = stayed
        .record
        .report(false)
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
    // Phase 1: open-ended non-repeating tokens under primary (`Mtp` / `DraftModel`).
    for i in 0..32 {
        seq.push(40 + (i % 70));
    }
    // Phase 2: repeated branching-prefix prompt spans so adaptive probes & switches to PromptLookup.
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
            generate_speculative_adaptive(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                Speculative::Auto,
                16,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(plan),
                    provisioned_max_depth: Some(6),
                    plain_reason: None,
                    plain_start: 0,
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
            .record
            .report(false)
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

/// A request that starts plain takes steps of one token, and drafts from then on as it would have: the
/// proposer is handed what it missed.
#[test]
fn a_request_starts_plain_for_as_long_as_it_is_told() {
    let prompt: Vec<i32> = (10..26).collect();
    let seq: Vec<i32> = (0..120).map(|i| 30 + i).collect();
    for (plain_start, drafting) in [(0, true), (40, true), (200, false)] {
        let clock = Rc::new(FakeClock::default());
        let target = ScriptedTarget::new(256, prompt.len(), seq.clone(), clock.clone());
        let mut proposer = MockPrimaryProposer::new(
            ProposerKind::Mtp,
            256,
            prompt.len(),
            seq.clone(),
            clock.clone(),
            Duration::from_millis(1),
            std::iter::once(0..seq.len()).collect(),
        );
        let run = with_decode_clock(Some(clock), || {
            generate_speculative_adaptive(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &greedy_config(seq.len()),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                Speculative::Auto,
                0,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(mtp_and_lookup_plan(2, 4)),
                    provisioned_max_depth: Some(6),
                    plain_reason: None,
                    plain_start,
                },
            )
        })
        .unwrap();
        assert_eq!(run.output.tokens, seq);
        let shapes = target.step_shapes.borrow();
        let plain = shapes.iter().take_while(|s| s.0 == 1).count();
        let expected = match plain_start {
            0 => PLAIN_PROBE_MAX_STEPS as usize,
            n => seq.len().min(n as usize + 1) - 1,
        };
        assert_eq!(plain, expected, "{plain_start}: {:?}", *shapes);
        assert_eq!(!proposer.propose_depths.is_empty(), drafting);
        if drafting {
            let missed = proposer.catch_up_calls.iter().map(|call| call.0.len());
            assert_eq!(missed.sum::<usize>(), plain);
        }
        let report = run.record.report(false);
        assert_eq!(report.speculative_demoted_at, None);
        let adaptive = report.adaptive_speculative.unwrap();
        assert_eq!(adaptive.plain_reason.is_none(), drafting, "{adaptive:?}");
    }
}

/// A step on which the graph runner also ran eagerly, long after its shape's first steps, is left out
/// of what the shape costs. One that fell back to eager is not: that is how the request goes on.
#[test]
fn a_step_that_records_a_graph_is_not_timed() {
    use crate::decode::graph::{note_eager, REASON_SHAPE};
    /// The third window of sixteen begins here, after the plain probe.
    const LATE: usize = PLAIN_PROBE_MAX_STEPS as usize + 32;
    let recording: fn(usize) -> Duration = |step| {
        if !(LATE..LATE + 3).contains(&step) {
            return Duration::ZERO;
        }
        note_eager(None);
        Duration::from_millis(30)
    };
    let refused: fn(usize) -> Duration = |_| {
        note_eager(Some(REASON_SHAPE));
        Duration::ZERO
    };
    let prompt: Vec<i32> = (10..26).collect();
    let seq: Vec<i32> = (0..154).map(|i| 30 + i).collect();
    for (graph_step, timed_steps) in [(recording, 13), (refused, 16)] {
        let clock = Rc::new(FakeClock::default());
        let mut target = ScriptedTarget::new(256, prompt.len(), seq.clone(), clock.clone());
        target.graph_step = graph_step;
        let mut proposer = MockPrimaryProposer::new(
            ProposerKind::Mtp,
            256,
            prompt.len(),
            seq.clone(),
            clock.clone(),
            Duration::from_millis(1),
            std::iter::once(0..seq.len()).collect(),
        );
        let run = with_decode_clock(Some(clock), || {
            generate_speculative_adaptive(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &greedy_config(seq.len()),
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                Speculative::Auto,
                0,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(AutoSpeculativePlan::single(ProposerKind::Mtp, 2, 2)),
                    provisioned_max_depth: Some(2),
                    plain_reason: None,
                    plain_start: 0,
                },
            )
        })
        .unwrap();
        let judged = run.record.report(false).speculative_monitor.unwrap();
        assert_eq!((judged.window, judged.timed_steps), (3, timed_steps));
        // A step takes 10 ms, 0.6 for each of two drafts and 1 to draft them.
        assert_eq!(judged.timed_ns, u64::from(timed_steps) * 12_200_000);
    }
}

#[test]
fn adaptive_keeps_want_hidden_and_hands_over_a_long_lookup_phase_in_pieces() {
    let vocab = 256;
    let prompt: Vec<i32> = (10..26).collect();
    let mut seq = Vec::new();
    // Phase 1: open-ended tokens under MTP.
    for i in 0..24 {
        seq.push(30 + (i % 60));
    }
    // Phase 2: long repeated prompt span (> MAX_MTP_CATCHUP_TOKENS) so adaptive switches to
    // PromptLookup and the engine hands the MTP head its backlog before the phase ends.
    for i in 0..(MAX_MTP_CATCHUP_TOKENS + 80) {
        seq.push(prompt[i % prompt.len()]);
    }
    // Phase 3: each `10` matches prompt `10 -> 11, 12, 13, 14`, but the next token is a unique
    // mismatch (`100 + i`), so PromptLookup gets 0 accepted drafts on expensive verifies and
    // pauses.
    let demote_start = seq.len();
    for i in 0..60 {
        seq.push(10);
        seq.push(100 + i);
    }

    let config = greedy_config(seq.len());
    let clock = Rc::new(FakeClock::default());
    let mut target = ScriptedTarget::new(vocab, prompt.len(), seq.clone(), clock.clone());
    target.expensive_after_step = Some(demote_start);
    target.expensive_verify = Duration::from_millis(24);
    let mut proposer = MockPrimaryProposer::new(
        ProposerKind::Mtp,
        vocab,
        prompt.len(),
        seq.clone(),
        clock.clone(),
        Duration::from_millis(8),
        std::iter::once(0..24).collect(),
    );

    let run = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            2,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(mtp_and_lookup_plan(2, 4)),
                provisioned_max_depth: Some(6),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();

    assert_eq!(run.output.tokens, seq);
    let adaptive = run
        .record
        .report(false)
        .adaptive_speculative
        .expect("adaptive report present");
    assert!(adaptive.events.iter().any(|e| {
        e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::PromptLookup
    }));
    assert!(adaptive
        .events
        .iter()
        .any(|e| e.kind == AdaptiveEventKind::FallbackToPlain));

    let shapes = target.step_shapes.borrow();
    assert!(
        shapes.iter().all(|&(_, want_hidden)| want_hidden),
        "every step on an MTP route has the shapes admission prices: {:?}",
        *shapes
    );
    let pieces: Vec<usize> = proposer
        .catch_up_calls
        .iter()
        .map(|(tokens, ..)| tokens.len())
        .collect();
    assert!(
        pieces.iter().any(|&n| n >= MAX_MTP_CATCHUP_TOKENS)
            && pieces.iter().all(|&n| n < MAX_MTP_CATCHUP_TOKENS + 7),
        "{pieces:?}"
    );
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
            generate_speculative_adaptive(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                Speculative::Auto,
                0,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(mtp_and_lookup_plan(2, 5)),
                    provisioned_max_depth: Some(6),
                    plain_reason: None,
                    plain_start: 0,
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

    let zero_report = zero_run.record.report(false);
    let small_report = small_run.record.report(false);
    let dear_report = dear_run.record.report(false);
    let zero_adaptive = zero_report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let small_adaptive = small_report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let dear_adaptive = dear_report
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

    impl StepModel for ScriptedDraft {
        type Cache = MockCache;

        fn new_cache(&self) -> MockCache {
            MockCache {
                len: 0,
                capacity: 0,
                provisioned_overshoot: 0,
            }
        }

        fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<MockCache> {
            Ok(MockCache {
                len: 0,
                capacity,
                provisioned_overshoot: overshoot,
            })
        }

        fn device(&self) -> &Device {
            static CPU: Device = Device::Cpu;
            &CPU
        }

        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn forward_step(
            &self,
            cache: &mut MockCache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            let n = request.len()?;
            let start = cache.len as usize;
            if !request.prefill {
                if n > 1 {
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
            let logits = Tensor::from_vec(row, (1, self.vocab), &Device::Cpu)?;
            Ok(StepOutput {
                logits,
                hidden: None,
            })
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
            step_cost: Duration::from_millis(2),
            replay_cost: match tier {
                CatchUpTier::Zero => Duration::ZERO,
                CatchUpTier::Small => Duration::from_millis(5),
                CatchUpTier::Expensive => Duration::from_millis(250),
            },
            accurate_ranges: vec![0..45, 125..195],
            replay_lens: RefCell::new(Vec::new()),
        };
        let mut proposer =
            DraftModelProposer::new(&draft, prompt.len() + config.max_new_tokens + 8, 6);
        let run = with_decode_clock(Some(clock), || {
            generate_speculative_adaptive(
                &target,
                &mut proposer,
                SpeculativePrompt::Tokens(&prompt),
                &config,
                2,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                Speculative::Auto,
                0,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(plan.clone()),
                    provisioned_max_depth: Some(6),
                    plain_reason: None,
                    plain_start: 0,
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

    let zero_report = zero_run.record.report(false);
    let small_report = small_run.record.report(false);
    let dear_report = dear_run.record.report(false);
    let zero_adaptive = zero_report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let small_adaptive = small_report
        .adaptive_speculative
        .as_ref()
        .expect("adaptive report");
    let dear_adaptive = dear_report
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
fn phase_timings_record_verify_decide_commit_and_sampler_path_without_model_weights() {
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

    // 1. Speculative run with FakeClock records target_verify and commit timings on DecodeRecord + DecodeReport.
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
        generate_speculative_monitored(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            2,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::proposer(SpeculativeProposer::Mtp, 2),
            0,
        )
    })
    .unwrap();
    let spec_report = spec_run.record.report(false);
    let (verify_ns, _, commit_ns) =
        phase_nanos(&spec_report).expect("phase_timings must be recorded when clocked");
    assert!(verify_ns > 0, "{:?}", spec_report.phase_timings);
    assert_eq!(
        commit_ns,
        (proposer.commits as u128) * 500_000,
        "{:?}",
        spec_report.phase_timings
    );
    assert_eq!(spec_report.sampler_path(), "device");

    // 2. Production sampled + constrained shape (temperature=0.4, top_p=0.9) records host sampler path.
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
        generate_speculative_monitored(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &sampled_config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut mask),
            None,
            None,
            Speculative::Off,
            0,
        )
    })
    .unwrap();
    let sampled_report = sampled_run.record.report(false);
    let (s_verify_ns, _, _) = phase_nanos(&sampled_report).expect("sampled phase_timings");
    assert!(s_verify_ns > 0);
    assert!(sampled_report.sampler_path().starts_with("host:"));
    assert_eq!(sampled_report.draft_time, None);

    // 3. Untimed run leaves phase_timings as None.
    let untimed = with_decode_clock(None, || {
        generate_speculative_monitored(
            &target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Off,
            0,
        )
    })
    .unwrap();
    assert_eq!(phase_nanos(&untimed.record.report(false)), None);
}

/// SW-7354 AC3: pure-mock test verifying [`AdaptiveSpeculativeController`] adaptively scales tree
/// row budgets (`16 -> 8`) on the Candle engine loop without learned model inference.
#[test]
fn adaptive_tree_sizing_updates_budget_on_candle_engine() {
    use core_llm::DraftTree;

    struct TreeMockCache(i32);

    impl DecodeCache for TreeMockCache {
        fn len(&self) -> i32 {
            self.0
        }

        fn rollback_to(&mut self, n: i32) -> Result<()> {
            self.0 = n;
            Ok(())
        }

        fn reset(&mut self) {
            self.0 = 0;
        }

        fn memory(&self) -> CacheMemory {
            CacheMemory::default()
        }

        fn tree_unsupported(&self) -> Option<&'static str> {
            None
        }

        fn commit_tree(&mut self, base: i32, path: &[usize]) -> Result<()> {
            self.0 = base + path.len() as i32;
            Ok(())
        }

        fn abort_tree(&mut self, base: i32) -> Result<()> {
            self.0 = base;
            Ok(())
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

    impl StepModel for TreeMockTarget {
        type Cache = TreeMockCache;

        fn new_cache(&self) -> TreeMockCache {
            TreeMockCache(0)
        }

        fn new_cache_for(&self, _capacity: usize, _overshoot: usize) -> Result<TreeMockCache> {
            Ok(TreeMockCache(0))
        }

        fn device(&self) -> &Device {
            static CPU: Device = Device::Cpu;
            &CPU
        }

        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn tree_unsupported(&self, _cache: &TreeMockCache) -> Option<&'static str> {
            None
        }

        fn forward_step(
            &self,
            cache: &mut TreeMockCache,
            request: StepRequest<'_>,
        ) -> Result<crate::decode::StepOutput> {
            let n = request.len()?;
            let start = cache.0 as usize;
            if start > 0 {
                self.clock.advance(Duration::from_millis(10));
            }
            cache.0 += n as i32;
            let mut rows = Vec::with_capacity(n * self.vocab);
            for i in 0..n {
                rows.extend_from_slice(&self.logits_row(start + i));
            }
            let all = Tensor::from_vec(rows, (1, n, self.vocab), &Device::Cpu)?;
            let logits = match request.scope {
                crate::decode::LogitsScope::All => all,
                crate::decode::LogitsScope::Last => {
                    all.narrow(1, n - 1, 1)?.reshape((1, self.vocab))?
                }
            };
            let hidden = request
                .want_hidden
                .then(|| Tensor::zeros((1, n, 1), candle_core::DType::F32, &Device::Cpu))
                .transpose()?;
            Ok(crate::decode::StepOutput { logits, hidden })
        }

        fn forward_tree(
            &self,
            cache: &mut TreeMockCache,
            tree: &crate::decode::TreeVerify<'_>,
        ) -> Result<crate::decode::step::TreeOutput> {
            let rows = tree.tree.rows();
            let base = cache.0 as usize;
            let cost_ms = if rows > 9 { 18 } else { 11 };
            self.clock.advance(Duration::from_millis(cost_ms));
            cache.0 += rows as i32;
            let mut data = Vec::with_capacity(rows * self.vocab);
            let depths = tree.tree.depths();
            for depth in depths {
                data.extend_from_slice(&self.logits_row(base + depth as usize));
            }
            let logits = Tensor::from_vec(data, (1, rows, self.vocab), &Device::Cpu)?;
            let hidden = tree
                .want_hidden
                .then(|| Tensor::zeros((1, rows, 1), candle_core::DType::F32, &Device::Cpu))
                .transpose()?;
            Ok(crate::decode::step::TreeOutput {
                step: crate::decode::StepOutput { logits, hidden },
                mask_bytes: rows * 64,
            })
        }
    }

    struct TreeProposer {
        vocab: usize,
        prompt_len: usize,
        sequence: Vec<i32>,
        clock: Rc<FakeClock>,
        max_rows_seen: Vec<usize>,
    }

    impl Proposer for TreeProposer {
        fn kind(&self) -> ProposerKind {
            ProposerKind::BlockDraft
        }

        fn wants_hidden(&self) -> bool {
            true
        }

        fn warm(&mut self, _prompt: &[i32], _hidden: Option<&Tensor>) -> Result<()> {
            Ok(())
        }

        fn propose(
            &mut self,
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
                drafts: Some(Drafts::Host(vec![tok])),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }

        fn propose_tree(
            &mut self,
            ctx: &ProposeContext<'_>,
            _sampler: &mut DraftSampler<'_, '_>,
        ) -> Result<Option<DraftTree>> {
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
            Ok(Some(tree))
        }

        fn commit(&mut self, _: i32, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
            Ok(())
        }
    }

    let vocab = 16usize;
    let prompt = vec![1i32, 2, 3, 4];
    let sequence: Vec<i32> = (0..160).map(|i| ((i + 5) % vocab) as i32).collect();
    let clock = Rc::new(FakeClock::default());
    let target = TreeMockTarget {
        vocab,
        prompt_len: prompt.len(),
        sequence: sequence.clone(),
        clock: clock.clone(),
    };
    let mut proposer = TreeProposer {
        vocab,
        prompt_len: prompt.len(),
        sequence,
        clock: clock.clone(),
        max_rows_seen: Vec::new(),
    };
    let plan = AutoSpeculativePlan {
        candidates: vec![
            AutoCandidate {
                proposer: ProposerKind::BlockDraft,
                recommended_depth: 5,
                max_depth: 5,
            },
            AutoCandidate::plain(),
        ],
        fallbacks: Vec::new(),
    };
    let config = GenerationConfig {
        max_new_tokens: 120,
        sampling: SamplingParams::default(),
        seed: Some(0),
        stop_tokens: Vec::new(),
    };
    let run = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &config,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            16,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plan),
                provisioned_max_depth: Some(5),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();
    assert!(!proposer.max_rows_seen.is_empty());
    assert!(
        proposer.max_rows_seen.iter().all(|&r| r <= 16),
        "all proposed trees must stay <= 16: {:?}",
        proposer.max_rows_seen
    );
    assert!(
        proposer.max_rows_seen.contains(&16) && proposer.max_rows_seen.contains(&8),
        "expected adaptive tree budget 16 -> 8 transition, saw {:?}",
        proposer.max_rows_seen
    );
    let adaptive = run
        .record
        .adaptive_speculative
        .expect("adaptive speculative telemetry recorded");
    assert!(
        adaptive.events.iter().any(|e| matches!(
            e.kind,
            AdaptiveEventKind::TreeDecreased | AdaptiveEventKind::TreeDisabled
        )),
        "expected TreeDecreased/TreeDisabled adaptive event, got {:?}",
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
    fn feed(&mut self, tokens: &[i32], rows: Option<&Tensor>, first_row: i32) -> Result<()> {
        let rows: Vec<f32> = rows.expect("hidden rows").flatten_all()?.to_vec1()?;
        let expected: Vec<f32> = (0..tokens.len())
            .map(|i| (first_row + i as i32) as f32)
            .collect();
        assert_eq!(rows, expected, "each token comes with its row");
        self.fed.extend_from_slice(tokens);
        self.largest = self.largest.max(tokens.len());
        Ok(())
    }
}

impl Proposer for StatefulProposer {
    fn kind(&self) -> ProposerKind {
        self.kind
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn warm(&mut self, prompt: &[i32], _: Option<&Tensor>) -> Result<()> {
        self.fed = prompt.to_vec();
        Ok(())
    }

    fn propose(
        &mut self,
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
        let drafts = (at..at + ctx.max_drafts)
            .map(|i| {
                let token = self.expected.get(i).copied().unwrap_or(0);
                let wrong = !self.right.iter().any(|r| r.contains(&i));
                (token + i32::from(wrong)) % self.vocab as i32
            })
            .collect();
        Ok(Proposal {
            drafts: Some(Drafts::Host(drafts)),
            dists: Vec::new(),
            ..Proposal::default()
        })
    }

    fn commit(
        &mut self,
        cur: i32,
        accepted: &[i32],
        rows: Option<&Tensor>,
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

    fn catch_up(&mut self, tokens: &[i32], rows: Option<&Tensor>, position: i32) -> Result<()> {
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
    /// Where the last single-token forward ended.
    drafted_to: Cell<usize>,
    /// The longest replay.
    largest: Cell<usize>,
}

impl StepModel for TextDraft {
    type Cache = MockCache;

    fn new_cache(&self) -> MockCache {
        MockCache {
            len: 0,
            capacity: 0,
            provisioned_overshoot: 0,
        }
    }

    fn device(&self) -> &Device {
        static CPU: Device = Device::Cpu;
        &CPU
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn forward_step(&self, cache: &mut MockCache, request: StepRequest<'_>) -> Result<StepOutput> {
        let start = cache.len as usize;
        let tokens: Vec<i32> = request
            .tokens
            .ids(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<u32>()?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let end = start + tokens.len();
        let text = self.text.get(start..end);
        assert!(
            text == Some(&tokens[..]) || (tokens.len() == 1 && self.drafted_to.get() == start),
            "position {start} is fed {tokens:?}, the text holds {text:?}"
        );
        if !request.prefill {
            self.largest.set(self.largest.get().max(tokens.len()));
        }
        cache.len = end as i32;
        let next = self.text.get(end).copied().unwrap_or(0);
        let at = end - self.prompt_len;
        let wrong = !self.right.iter().any(|r| r.contains(&at));
        self.drafted_to.set(if tokens.len() == 1 { end } else { 0 });
        let mut row = vec![-2.0f32; self.vocab];
        row[(next + i32::from(wrong)) as usize % self.vocab] = 4.5;
        Ok(StepOutput {
            logits: Tensor::from_vec(row, (1, self.vocab), &Device::Cpu)?,
            hidden: None,
        })
    }
}

/// SW-7386: a proposer that stops working is paused, tried again and kept once it works, and the
/// output is the plain loop's throughout: with a rejected draft just before the pause, on a reused
/// prefix, and under a JSON constraint whose forced tokens jump ahead. The proposer's state is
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
            let config = greedy_config(sequence.len());
            let mask = || crate::decode::engine::tests::RewindableJson::new(&json, &table, 12);
            let clock = Rc::new(FakeClock::default());
            let mut target = ScriptedTarget::new(vocab, prompt.len(), sequence, clock.clone());
            // So dear that a failed try is followed by a wait longer than one hand-over.
            target.verify_extra_per_draft = Duration::from_millis(8);
            let decode = |proposer: &mut dyn Proposer, plan: Option<AutoSpeculativePlan>| {
                let mut mask = constrained.then(mask);
                let mut cache = target.new_cache();
                let start = if prefilled {
                    let out = target
                        .forward_step(
                            &mut cache,
                            StepRequest::last(&prompt).as_prefill().with_hidden(true),
                        )
                        .unwrap();
                    SpeculativePrompt::Prefilled {
                        cache: &mut cache,
                        logits: out.logits,
                        hidden: out.hidden,
                        history: &prompt,
                        position_delta: 0,
                        warm_proposer: true,
                    }
                } else {
                    SpeculativePrompt::Tokens(&prompt)
                };
                let drafts = if plan.is_some() { 3 } else { 0 };
                with_decode_clock(Some(clock.clone()), || {
                    generate_speculative_adaptive(
                        &target,
                        proposer,
                        start,
                        &config,
                        drafts,
                        &CancelFlag::new(),
                        &mut |_| {},
                        mask.as_mut()
                            .map(|m| m as &mut dyn RewindableConstraintMask),
                        None,
                        None,
                        Speculative::Auto,
                        0,
                        AdaptiveEngineConfig {
                            adaptive_plan: plan,
                            provisioned_max_depth: Some(3),
                            plain_reason: None,
                            plain_start: 0,
                        },
                    )
                })
                .unwrap()
            };
            let plain = decode(&mut NoProposer, None).output.tokens;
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
                let mut proposer = crate::decode::proposers::DraftModelProposer::new(
                    &draft,
                    prompt.len() + plain.len(),
                    3,
                );
                (decode(&mut proposer, Some(plan)), draft.largest.get())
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
                let run = decode(&mut proposer, Some(plan));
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
            // A draft model takes longer pieces, so its one is the whole wait.
            let most = match kind {
                ProposerKind::DraftModel => MAX_DRAFT_CATCHUP_TOKENS,
                _ => MAX_MTP_CATCHUP_TOKENS + 8,
            };
            assert!(
                repeats.len() > 1 || (MAX_MTP_CATCHUP_TOKENS..most).contains(&largest),
                "{case}: {largest} tokens handed over at once"
            );
            let report = run.record.report(false);
            assert_eq!(report.speculative_demoted_at, None, "{case}");
            assert!(!report.speculative_monitor.unwrap().demoted, "{case}");
            let adaptive = report.adaptive_speculative.unwrap();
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
        generate_speculative_adaptive(
            &target,
            &mut crate::decode::proposers::NgramProposer::default(),
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(sequence.len()),
            4,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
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
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();
    assert_eq!(run.output.tokens, sequence);
    let report = run.record.report(false);
    assert_eq!(report.speculative_demoted_at, None);
    let adaptive = report.adaptive_speculative.unwrap();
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
    let mut prompt: Vec<i32> = (10..34).collect();
    prompt.extend([99, 98, 97]);

    let mut sequence = Vec::new();
    sequence.extend(10..34); // verbatim prompt copy
    sequence.extend(100..118); // novel span (cascade miss -> BlockDraft)
    sequence.extend(14..34); // verbatim prompt copy (cascade hit)

    let vocab = 256;
    let clock = Rc::new(FakeClock::default());
    let target = ScriptedTarget::new(vocab, prompt.len(), sequence.clone(), clock.clone());

    let plain = generate_speculative_adaptive(
        &target,
        &mut NoProposer,
        SpeculativePrompt::Tokens(&prompt),
        &greedy_config(sequence.len()),
        0,
        &CancelFlag::new(),
        &mut |_| {},
        None,
        None,
        None,
        Speculative::Off,
        0,
        AdaptiveEngineConfig::default(),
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
        generate_speculative_adaptive(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(sequence.len()),
            6,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plan.clone()),
                provisioned_max_depth: Some(6),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();

    assert_eq!(run.output.tokens, plain.output.tokens);
    let adaptive = run
        .record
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
        (proposer.steps.len() as u64) < run.record.verify_steps,
        "BlockDraft propose() must be bypassed on cascade steps (proposes={}, verifies={})",
        proposer.steps.len(),
        run.record.verify_steps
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
        generate_speculative_adaptive(
            &short_target,
            &mut short_prop,
            SpeculativePrompt::Tokens(&short_prompt),
            &greedy_config(short_seq.len()),
            4,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plan),
                provisioned_max_depth: Some(4),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();
    assert_eq!(short_run.output.tokens, short_seq);
    let short_adaptive = short_run.record.adaptive_speculative.unwrap();
    assert_eq!(
        short_adaptive.lookup_cascade_steps, 0,
        "matches < 4 tokens must not trigger lookup cascade"
    );
    assert!(!short_prop.propose_depths.is_empty());
}

/// SW-7360 AC2 / E1: greedy + JSON-constrained, sampled + JSON-constrained, partial rollback,
/// constraint-mismatch fallthrough, and stop-token boundary parity under lookup cascade on Candle.
#[test]
fn lookup_cascade_greedy_and_sampled_constrained_json_stop_and_rollback_parity() {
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

    let prompt = vec![
        2, 3, 4, 5, 2, 3, 4, 5, 2, 3, // repeating string body
        0, 1, // separator
        5, 2, 3, 4, 7, 8, 2, 3, // stop-ending pattern
    ];
    let sequence = vec![
        0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 2, // diverges -> rollback!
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
    let plain_run = generate_speculative_adaptive(
        &target,
        &mut NoProposer,
        SpeculativePrompt::Tokens(&prompt),
        &greedy_cfg,
        0,
        &CancelFlag::new(),
        &mut |_| {},
        Some(&mut plain_mask),
        None,
        None,
        Speculative::Off,
        0,
        AdaptiveEngineConfig::default(),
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
        generate_speculative_adaptive(
            &target,
            &mut proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_cfg,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut cascade_mask),
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plan.clone()),
                provisioned_max_depth: Some(5),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();
    assert_eq!(cascade_run.output.tokens, plain_run.output.tokens);
    assert_eq!(cascade_run.output.finish_reason, FinishReason::StopToken);
    let adaptive = cascade_run.record.adaptive_speculative.unwrap();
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
            generate_speculative_adaptive(
                &target,
                &mut sprop,
                SpeculativePrompt::Tokens(&prompt),
                &sampled_cfg,
                5,
                &CancelFlag::new(),
                &mut |_| {},
                Some(&mut smask),
                None,
                None,
                Speculative::Auto,
                0,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(plan.clone()),
                    provisioned_max_depth: Some(5),
                    plain_reason: None,
                    plain_start: 0,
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
            .record
            .adaptive_speculative
            .as_ref()
            .unwrap()
            .lookup_cascade_steps;
    }
    assert!(
        sampled_cascade_steps > 0,
        "expected cascade activity across sampled JSON runs"
    );

    // 2b. Exact stochastic distribution check under lookup cascade.
    let dist_prompt = vec![2, 3, 4, 5, 2, 3, 4, 5, 0, 2, 3, 4];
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
        let p_run = generate_speculative_adaptive(
            &dist_target,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&dist_prompt),
            &cfg,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Off,
            0,
            AdaptiveEngineConfig::default(),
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
            generate_speculative_adaptive(
                &dist_target,
                &mut prop,
                SpeculativePrompt::Tokens(&dist_prompt),
                &cfg,
                4,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                Speculative::Auto,
                0,
                AdaptiveEngineConfig {
                    adaptive_plan: Some(plan.clone()),
                    provisioned_max_depth: Some(4),
                    plain_reason: None,
                    plain_start: 0,
                },
            )
        })
        .unwrap();
        if c_run.output.tokens.get(1) == Some(&4) {
            cascade_tok1_is_4 += 1;
        }
        if c_run
            .record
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
    m.accept(0);
    m.accept(1);
    m.accept(2);
    m.accept(6);
    m.accept(2);
    m.accept(7); // only EOS (8) allowed now; token 0 ("{") is forbidden.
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

/// SW-7360: Candle/CUDA graph shape discipline — when CUDA graphs are enabled, lookup cascade
/// proposals must fit inside the active verify width's pad window (`[k - 3, k]`) so variable-width
/// lookup hits never thrash cold verify graph captures; shorter matches fall through cleanly to
/// `BlockDraftProposer`.
#[test]
fn lookup_cascade_respects_cuda_graph_pad_window() {
    use crate::decode::graph::lookup_cascade_min_drafts;

    // Graphs disabled: any >= 1 continuation token is accepted.
    for depth in 1..=8 {
        assert_eq!(lookup_cascade_min_drafts(depth, false), 1);
    }
    // Graphs enabled: enforce `[depth - 3, depth]` pad window.
    assert_eq!(lookup_cascade_min_drafts(1, true), 1);
    assert_eq!(lookup_cascade_min_drafts(3, true), 1);
    assert_eq!(lookup_cascade_min_drafts(4, true), 1);
    assert_eq!(lookup_cascade_min_drafts(5, true), 2);
    assert_eq!(lookup_cascade_min_drafts(6, true), 3);
    assert_eq!(lookup_cascade_min_drafts(7, true), 4); // DFlash2 width 8 pads widths 5..=8
    assert_eq!(lookup_cascade_min_drafts(8, true), 5); // DSpine width 9 pads widths 6..=9

    // A 4-token match with only 2 available continuation tokens is accepted when `min_drafts == 1`
    // (graphs off) but skipped when `min_drafts == 4` (graphs on at depth 7).
    let history = [10, 11, 12, 13, 99, 98, 10, 11, 12, 13];
    // Wait: continuation after index 3 is `[99, 98, 10, 11, 12, 13]` (6 tokens).
    // Construct a history where the rightmost match is near the tail with only 2 continuation
    // tokens: `[10, 11, 12, 13, 50, 51]` -> repeat `[10, 11, 12, 13]` after only 2 tokens:
    // `[..., 10, 11, 12, 13, 50, 51]` has length 6; suffix `[10, 11, 12, 13]` ends at index 9 ->
    // `from = 4`, available = 6 tokens. Instead use period-2 repeat `[1, 2, 1, 2, 1, 2]`:
    // match length 4 (`[1, 2, 1, 2]`), earlier end index 3, `from = 4`, available = 2 (`[1, 2]`).
    let short_avail = [1, 2, 1, 2, 1, 2];
    let mut sam = core_llm::SuffixAutomaton::from_tokens(&short_avail);
    assert_eq!(
        propose_lookup_cascade(&mut sam, &short_avail, 7, 1, &[], None),
        Some(vec![1, 2])
    );
    assert_eq!(
        propose_lookup_cascade(
            &mut sam,
            &short_avail,
            7,
            lookup_cascade_min_drafts(7, true),
            &[],
            None,
        ),
        None,
        "2-token continuation at depth 7 with CUDA graphs on must fall through to BlockDraft"
    );

    // 6-token continuation fits well inside `[4, 7]` and triggers cleanly!
    let mut sam2 = core_llm::SuffixAutomaton::from_tokens(&history);
    assert_eq!(
        propose_lookup_cascade(
            &mut sam2,
            &history,
            7,
            lookup_cascade_min_drafts(7, true),
            &[],
            None,
        ),
        Some(vec![99, 98, 10, 11, 12, 13])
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
    let copy_run = with_decode_clock(Some(clock), || {
        generate_speculative_adaptive(
            &copy_target,
            &mut copy_proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(pure_copy.len()),
            6,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plan.clone()),
                provisioned_max_depth: Some(6),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();
    assert_eq!(copy_run.output.tokens, pure_copy);
    let copy_adaptive = copy_run
        .record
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
        copy_run.record.verify_steps < u64::from(core_llm::PLAIN_PROBE_MAX_STEPS),
        "pure verbatim copy must bypass the 7-step plain probe (verify_steps={})",
        copy_run.record.verify_steps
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
        generate_speculative_adaptive(
            &mixed_target,
            &mut mixed_proposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_config(mixed.len()),
            6,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            None,
            Speculative::Auto,
            0,
            AdaptiveEngineConfig {
                adaptive_plan: Some(plan),
                provisioned_max_depth: Some(6),
                plain_reason: None,
                plain_start: 0,
            },
        )
    })
    .unwrap();
    assert_eq!(mixed_run.output.tokens, mixed);
    let mixed_adaptive = mixed_run
        .record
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
